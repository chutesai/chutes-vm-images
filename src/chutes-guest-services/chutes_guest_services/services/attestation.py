import asyncio
import base64
import hashlib
import json
import logging
import os
import shutil
from typing import Optional

from fastapi import Header, HTTPException, Query, status
from fastapi.responses import ORJSONResponse
from loguru import logger

from chutes_guest_services.benchmark import run_cpu_benchmark
from chutes_guest_services.config import AttestationServiceConfig
from chutes_guest_services.exceptions import AttestationException, NvmlException
from chutes_guest_services.models import DeviceInfo

# The NVIDIA providers are imported inside the GPU-only handlers: CPU images do not ship pynvml.
from chutes_guest_services.providers.base import (
    compute_cert_pubkey_hash,
    detect_tee_type,
    get_quote_provider,
    run_bounded_subprocess,
    usable_vtpm_quote,
    vtpm_qualifying_data,
)
from chutes_guest_services.providers.tdx import TdxQuoteProvider
from chutes_guest_services.responses import (
    AttestationResponse,
    CpuAttestationResponse,
    CpuBenchmarkResult,
)
from chutes_guest_services.server import WebServer
from chutes_guest_common.report_data_tags import PUBLIC_QUOTE_TAG, report_data_nonce

# GCE vTPM measured-boot quoter (go-tpm-tools); present only in GCP SNP images.
_VTPM_QUOTE_BIN = os.getenv("CHUTES_VTPM_QUOTE_BIN", "/usr/local/bin/chutes-vtpm-quote")
_TDX_CCEL_EVENT_LOG = "/sys/firmware/acpi/tables/data/CCEL"
# The GCE vTPM's TCG2 event log -- the events behind every quoted PCR --
# served for the capture's replay and carried in the public /vtpm/quote. Bounded like the CCEL.
_VTPM_EVENT_LOG = "/sys/kernel/security/tpm0/binary_bios_measurements"
# The one refusal text of the owner-token gate,
# identical to chutes_agent.owner_evidence.OWNER_TOKEN_REFUSED (a CPU image cannot import that).
_OWNER_TOKEN_REFUSED = "this route requires the current placement owner's token"
_MAX_CCEL_BYTES = 16 * 1024 * 1024
_TDX_PLATFORM_FILES = {
    "table_loader": "/sys/firmware/qemu_fw_cfg/by_name/etc/table-loader/raw",
    "acpi_rsdp": "/sys/firmware/qemu_fw_cfg/by_name/etc/acpi/rsdp/raw",
    "acpi_tables": "/sys/firmware/qemu_fw_cfg/by_name/etc/acpi/tables/raw",
    "smbios_tables": "/sys/firmware/qemu_fw_cfg/by_name/etc/smbios/smbios-tables/raw",
    "dmi_tables": "/sys/firmware/dmi/tables/DMI",
}
_MAX_PLATFORM_FILE_BYTES = 2 * 1024 * 1024
# Every quote route validates its nonce as a canonical 32-byte lowercase hex value (422 otherwise).
NONCE_PATTERN = r"^[a-f0-9]{64}$"
# Guest-local routes bind the caller's raw nonce or list GPUs: served only on a GPU image's Unix
# socket; 404 on network listeners and on every CPU image (config.public_routes_only).
GUEST_LOCAL_ROUTES = frozenset({"/attest", "/devices", "/nvtrust/evidence"})
# The Retry-After of a 503 for a vTPM quoter that failed.
VTPM_RETRY_AFTER_SECONDS = 5
# The quoter's one run is bounded like the agent's attempts; past it the quoter is
# killed and reaped and the route answers 503 (nginx's proxy_read_timeout is 120 s).
VTPM_QUOTE_TIMEOUT_SECONDS = 10.0


class VtpmQuoteUnavailable(Exception):
    """The image's vTPM quoter is present but failed on this request (the message names how)."""


def _vtpm_unavailable(exc: VtpmQuoteUnavailable) -> HTTPException:
    """A quoter that failed: a retryable 503, never the 404 of an image without a vTPM."""
    logger.warning(
        f"GCE vTPM quote unavailable (503, Retry-After {VTPM_RETRY_AFTER_SECONDS}s): {exc}"
    )
    return HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail="GCE vTPM quote is temporarily unavailable; retry",
        headers={"Retry-After": str(VTPM_RETRY_AFTER_SECONDS)},
    )


async def _gen_vtpm_quote(nonce: str) -> Optional[dict]:
    """Run the GCE vTPM quoter for ``nonce`` -> {ak_cert, quote_msg, quote_sig, pcrs}, or None.

    The qualifying data is sha256(nonce || cert_pubkey_hash), the channel binding the SNP report
    carries, so the quote cannot be relayed beside another TLS identity. None only when this TEE
    has no vTPM quoter (no binary or no ``/dev/tpm0``). With both present every failure (non-zero
    exit, unusable output, spawn or certificate error, ``VTPM_QUOTE_TIMEOUT_SECONDS``) raises
    ``VtpmQuoteUnavailable``, answered with a retryable 503, never as "no vTPM".
    """
    if not (os.path.exists(_VTPM_QUOTE_BIN) or shutil.which(_VTPM_QUOTE_BIN)):
        return None
    if not os.path.exists("/dev/tpm0"):
        # A quoter without /dev/tpm0 answers as "no vTPM", logged so a capture records which
        # branch answered.
        logger.warning(
            "GCE vTPM quoter is present but /dev/tpm0 is absent; answering as no vTPM"
        )
        return None
    try:
        qualifying_data = vtpm_qualifying_data(nonce, compute_cert_pubkey_hash())
        returncode, out, err = await run_bounded_subprocess(
            [_VTPM_QUOTE_BIN, "--nonce", qualifying_data], VTPM_QUOTE_TIMEOUT_SECONDS
        )
        if returncode != 0:
            raise VtpmQuoteUnavailable(
                f"the vTPM quoter exited {returncode}: "
                f"{err.decode(errors='replace').strip()[:160]}"
            )
        try:
            return usable_vtpm_quote(json.loads(out.decode()))
        except ValueError as exc:
            raise VtpmQuoteUnavailable(
                f"the vTPM quoter's output is unusable: {exc}"
            ) from exc
    except VtpmQuoteUnavailable:
        raise
    except Exception as exc:  # noqa: BLE001 - a present quoter failed
        raise VtpmQuoteUnavailable(
            f"vTPM quote generation failed: {type(exc).__name__}: {exc}"
        ) from exc


def _read_vtpm_event_log() -> bytes:
    """The GCE vTPM event log's bytes.

    ``OSError`` when absent or unreadable (no GCE vTPM: bare metal, a GPU guest, a TDX image),
    ``ValueError`` when empty or over ``_MAX_CCEL_BYTES``.
    """
    with open(_VTPM_EVENT_LOG, "rb") as infile:
        event_log = infile.read(_MAX_CCEL_BYTES + 1)
    if not event_log or len(event_log) > _MAX_CCEL_BYTES:
        raise ValueError("GCE vTPM event log is empty or exceeds the size limit")
    return event_log


def _normalize_gpu_ids(gpu_ids: Optional[list[str]]) -> Optional[list[str]]:
    """Expand comma-separated values so both repeated and CSV params work."""
    if not gpu_ids:
        return None

    normalized: list[str] = []
    for raw_value in gpu_ids:
        if not raw_value:
            continue
        normalized.extend(
            [value.strip() for value in raw_value.split(",") if value and value.strip()]
        )

    return normalized or None


def _owner_token_refused() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=_OWNER_TOKEN_REFUSED,
        headers={"WWW-Authenticate": "Bearer"},
    )


class AttestationServer(WebServer):
    """The attestation service's routes."""

    config: AttestationServiceConfig

    def __init__(self, config: AttestationServiceConfig):
        super().__init__(config)
        self.config = config
        self._install_public_routes_guard()

    def _install_public_routes_guard(self) -> None:
        """Withhold the guest-local routes from a network listener (``PUBLIC_ROUTES_ONLY``)."""
        if not self.config.restrict_to_public_routes:
            return
        logger.info(
            "network listener: serving owner/verifier routes only; "
            f"{sorted(GUEST_LOCAL_ROUTES)} answer 404 here"
        )

        @self.app.middleware("http")
        async def public_routes_only(request, call_next):
            if request.url.path.rstrip("/") in GUEST_LOCAL_ROUTES:
                return ORJSONResponse(status_code=404, content={"detail": "Not Found"})
            return await call_next(request)

    def _setup_routes(self):
        """Setup web routes."""
        self.app.add_api_route("/health", self.ping, methods=["GET"])
        self.app.add_api_route("/attest", self.attest, methods=["GET"])
        self.app.add_api_route("/devices", self.get_device_info, methods=["GET"])
        self.app.add_api_route("/tdx/quote", self.get_quote, methods=["GET"])
        self.app.add_api_route(
            "/tdx/event-log", self.get_tdx_event_log, methods=["GET"]
        )
        self.app.add_api_route("/snp/report", self.get_snp_report, methods=["GET"])
        self.app.add_api_route(
            "/snp/cert-chain", self.get_snp_cert_chain, methods=["GET"]
        )
        self.app.add_api_route("/vtpm/quote", self.get_vtpm_quote, methods=["GET"])
        self.app.add_api_route(
            "/vtpm/event-log", self.get_vtpm_event_log, methods=["GET"]
        )
        self.app.add_api_route(
            "/runtime-events/event-log", self.get_runtime_event_log, methods=["GET"]
        )
        self.app.add_api_route(
            "/nvtrust/evidence", self.get_nvtrust_evidence, methods=["GET"]
        )
        self.app.add_api_route("/gpu/owner-evidence", self.get_gpu_owner_evidence, methods=["GET"])

    async def get_gpu_owner_evidence(
        self,
        nonce: str = Query(..., pattern=r"^[a-f0-9]{64}$"),
        authorization: str = Header(default=""),
    ):
        """The owner document, only for the current placement owner's provisioning token.

        Every token refusal is 401 with a Bearer challenge and one constant body (a tokenless
        request before any import); availability failures are 503.
        """

        if not authorization.startswith("Bearer "):
            raise _owner_token_refused()
        try:
            from chutes_agent.owner_evidence import (
                OwnerEvidenceUnauthorized,
                owner_evidence,
            )
        except ImportError as exc:
            raise HTTPException(
                status_code=503, detail="current GPU owner evidence is unavailable"
            ) from exc
        try:
            return await owner_evidence(nonce, authorization=authorization)
        except OwnerEvidenceUnauthorized:
            raise _owner_token_refused() from None
        except (OSError, ValueError, RuntimeError, TimeoutError) as exc:
            raise HTTPException(
                status_code=503, detail="current GPU owner evidence is unavailable"
            ) from exc

    async def ping(self):
        return "pong"

    async def get_tdx_event_log(self):
        """Return the public TCG2 CCEL event log for independent RTMR replay."""

        try:
            with open(_TDX_CCEL_EVENT_LOG, "rb") as infile:
                event_log = infile.read(_MAX_CCEL_BYTES + 1)
        except OSError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="TDX CCEL event log is unavailable",
            ) from exc
        if not event_log or len(event_log) > _MAX_CCEL_BYTES:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="TDX CCEL event log is empty or exceeds the size limit",
            )
        platform_files = {}
        for name, path in _TDX_PLATFORM_FILES.items():
            try:
                with open(path, "rb") as infile:
                    payload = infile.read(_MAX_PLATFORM_FILE_BYTES + 1)
            except OSError:
                # GCP TDX has no QEMU fw_cfg files: return those that exist; the verifier requires
                # the full set on bare metal.
                continue
            if not payload or len(payload) > _MAX_PLATFORM_FILE_BYTES:
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail=f"TDX {name} data is empty or exceeds the size limit",
                )
            platform_files[name] = {
                "data": base64.b64encode(payload).decode("ascii"),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        return {
            "event_log": base64.b64encode(event_log).decode("ascii"),
            "sha256": hashlib.sha256(event_log).hexdigest(),
            "platform_files": platform_files,
        }

    async def get_runtime_event_log(self):
        """The runtime event log (chutes-runtime-events/v1) as the agent last wrote it; 404 on an
        image without runtime events or before the agent started. Read without the writers' lock:
        a direct verifier matches a prefix of it to its quote (the log may hold later events)."""
        from chutes_guest_common import runtime_event_log, runtime_events

        try:
            if not runtime_event_log.capability():
                raise OSError("no runtime events on this image")
            with open(runtime_event_log.STATE_DIR / runtime_event_log.LOG_NAME, "rb") as infile:
                raw = infile.read(runtime_events.MAX_LOG_BYTES + 1)
            document = json.loads(raw)
        except (OSError, ValueError, runtime_event_log.RegisterError) as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="the runtime event log is unavailable",
            ) from exc
        if len(raw) > runtime_events.MAX_LOG_BYTES or not isinstance(document, dict):
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="the runtime event log is malformed or exceeds the size limit",
            )
        return document

    async def get_vtpm_event_log(self):
        """Return the GCE vTPM's TCG2 event log for an independent replay of the quoted PCRs; 404
        when it is absent or unreadable (no GCE vTPM), 500 when it is empty or over the bound."""

        try:
            event_log = _read_vtpm_event_log()
        except OSError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="GCE vTPM event log is unavailable",
            ) from exc
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="GCE vTPM event log is empty or exceeds the size limit",
            ) from exc
        return {
            "event_log": base64.b64encode(event_log).decode("ascii"),
            "sha256": hashlib.sha256(event_log).hexdigest(),
        }

    async def attest(
        self,
        nonce: str = Query(
            ..., pattern=NONCE_PATTERN, description="Nonce to include in the quote"
        ),
        gpu_ids: Optional[list[str]] = Query(
            None,
            description="List of GPU IDs to use.  If not provided gets evidence for all devices.",
        ),
    ):
        try:
            if self.config.cpu_only:
                return await self._attest_cpu(nonce)

            from chutes_guest_services.providers.nvtrust import NvEvidenceProvider

            gpu_ids = _normalize_gpu_ids(gpu_ids)
            tdx_provider = TdxQuoteProvider()
            with NvEvidenceProvider() as nvtrust_provider:
                quote_content = await tdx_provider.get_quote(nonce)
                nvtrust_evidence = await nvtrust_provider.get_evidence(
                    self.config.hostname, nonce, gpu_ids
                )

            return AttestationResponse(
                tdx_quote=base64.b64encode(quote_content).decode("utf-8"),
                snp_report=None,
                tee_type="tdx",
                nvtrust_evidence=nvtrust_evidence,
            )

        except VtpmQuoteUnavailable as e:
            # Never a 200 without the vTPM quote of a quoter that failed.
            raise _vtpm_unavailable(e) from None
        except AttestationException as e:
            logger.error(f"Error generating attestation evidence: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e)
            )
        except Exception as e:
            logger.error(
                f"Unexpected exception encountered generating attestation data: {e}"
            )
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Unexpected exception encountered generating attestation data.",
            )

    async def _attest_cpu(self, nonce: str) -> CpuAttestationResponse:
        """CPU-only attestation (``cpu_only``): the TDX quote (``tdx_quote``) or SEV-SNP report
        (``snp_report``) plus the CPU benchmark; ``nvtrust_evidence`` is null."""
        tee_type = detect_tee_type() or "tdx"
        provider = get_quote_provider(tee_type)
        quote_content = await provider.get_quote(nonce)
        quote_b64 = base64.b64encode(quote_content).decode("utf-8")
        # SEV-SNP on GCP returns the VCEK->ASK->ARK chain inline (auxblob); forward it so the
        # validator/client can verify without an AMD KDS fetch. None on bare-metal/TDX.
        cert_chain = getattr(provider, "last_cert_chain", None)

        is_snp = tee_type in ("sev-snp", "snp", "amd-snp")
        # GCP SNP image identity: a GCE vTPM quote bound to the same nonce (None on bare-metal/TDX;
        # a quoter that fails raises VtpmQuoteUnavailable -> 503 in attest()).
        vtpm_quote = await _gen_vtpm_quote(nonce) if is_snp else None

        # The benchmark is CPU-bound (~1-3s); run it off the event loop so the service stays responsive.
        benchmark = await asyncio.to_thread(run_cpu_benchmark)

        return CpuAttestationResponse(
            tdx_quote=None if is_snp else quote_b64,
            snp_report=quote_b64 if is_snp else None,
            snp_cert_chain=(
                base64.b64encode(cert_chain).decode("utf-8")
                if (is_snp and cert_chain)
                else None
            ),
            vtpm_quote=vtpm_quote,
            tee_type="sev-snp" if is_snp else "tdx",
            nvtrust_evidence=None,
            benchmark=CpuBenchmarkResult.model_validate(benchmark),
        )

    async def get_device_info(
        self,
        gpu_ids: Optional[list[str]] = Query(
            None,
            description="List of GPU IDs to use.  If not provided gets all devices.",
        ),
    ) -> list[DeviceInfo]:
        try:
            from chutes_guest_services.providers.gpu import GpuDeviceProvider

            gpu_ids = _normalize_gpu_ids(gpu_ids)
            gpu_provider = GpuDeviceProvider()
            device_info = gpu_provider.get_device_info(gpu_ids)

            return device_info
        except NvmlException as e:
            logger.error(f"Exception getting device info: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to get device info.",
            )
        except Exception as e:
            logger.error(f"Unexpected exception encountered getting device info: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Unexpected exception encountered getting device info.",
            )

    async def get_quote(
        self,
        nonce: str = Query(
            ..., pattern=NONCE_PATTERN, description="Nonce to include in the quote"
        ),
    ):
        """Network-reachable TDX quote: report_data[0:32] = sha256(public-quote tag || nonce)."""
        try:
            provider = TdxQuoteProvider()
            quote_content = await provider.get_quote(nonce, tag=PUBLIC_QUOTE_TAG)

            return base64.b64encode(quote_content).decode("utf-8")
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Unexpected error generating TDX quote:{e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Unexpected error generating TDX quote.",
            )

    async def get_snp_report(
        self,
        nonce: str = Query(
            ...,
            pattern=NONCE_PATTERN,
            description="Nonce to include in the SEV-SNP report",
        ),
    ):
        """Return a base64-encoded AMD SEV-SNP attestation report; report_data[0:32] =
        sha256(public-quote tag || nonce). The GCP cert chain is at /snp/cert-chain.
        """
        try:
            from chutes_guest_services.providers.snp import SnpQuoteProvider

            provider = SnpQuoteProvider()
            report_content = await provider.get_quote(nonce, tag=PUBLIC_QUOTE_TAG)
            return base64.b64encode(report_content).decode("utf-8")
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Unexpected error generating SEV-SNP report:{e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Unexpected error generating SEV-SNP report.",
            )

    async def get_vtpm_quote(
        self,
        nonce: str = Query(
            ..., pattern=NONCE_PATTERN, description="Hex nonce to bind into the quote"
        ),
    ):
        """Return a GCE vTPM measured-boot quote (GCP SEV-SNP image identity); 404 without a vTPM,
        503 with ``Retry-After`` while the quoter fails.

        The qualifying data is sha256(slot || cert_pubkey_hash), where the slot is
        sha256(public-quote tag || nonce). Returns {ak_cert, quote_msg, quote_sig, pcrs, event_log,
        event_log_sha256}; both log keys are null when the event log cannot be read (the quote is
        still returned).
        """
        try:
            quote = await _gen_vtpm_quote(report_data_nonce("public-quote", nonce))
        except VtpmQuoteUnavailable as exc:
            raise _vtpm_unavailable(exc) from None
        if quote is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="No GCE vTPM quote available on this instance.",
            )
        try:
            event_log: Optional[bytes] = _read_vtpm_event_log()
        except (OSError, ValueError):
            event_log = None
        return {
            **quote,
            "event_log": (
                None
                if event_log is None
                else base64.b64encode(event_log).decode("ascii")
            ),
            "event_log_sha256": (
                None if event_log is None else hashlib.sha256(event_log).hexdigest()
            ),
        }

    async def get_snp_cert_chain(
        self,
        nonce: str = Query(
            ...,
            pattern=NONCE_PATTERN,
            description="Nonce (a fresh report is generated to source the chain)",
        ),
    ):
        """Return the base64 SEV-SNP VCEK->ASK->ARK cert chain (GHCB cert table / auxblob).

        Present on GCP SEV-SNP; an empty string on bare metal, where the verifier fetches the VCEK
        from AMD KDS. The report it comes with is discarded (generated under the public-quote tag).
        """
        try:
            from chutes_guest_services.providers.snp import SnpQuoteProvider

            provider = SnpQuoteProvider()
            await provider.get_quote(nonce, tag=PUBLIC_QUOTE_TAG)
            chain = getattr(provider, "last_cert_chain", None)
            return base64.b64encode(chain).decode("utf-8") if chain else ""
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Unexpected error fetching SEV-SNP cert chain:{e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Unexpected error fetching SEV-SNP cert chain.",
            )

    async def get_nvtrust_evidence(
        self,
        name: str = Query(
            None, description="Name of the node to include in the evidence"
        ),
        nonce: str = Query(None, description="Nonce to include in the evidence"),
        gpu_ids: Optional[list[str]] = Query(
            None,
            description="List of GPU IDs to use.  If not provided gets evidence for all devices.",
        ),
    ):
        try:
            from chutes_guest_services.providers.nvtrust import NvEvidenceProvider

            gpu_ids = _normalize_gpu_ids(gpu_ids)
            with NvEvidenceProvider() as provider:
                evidence = await provider.get_evidence(name, nonce, gpu_ids)

            return evidence
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Unexpected error gathering GPU evidence:{e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Unexpected error gathering GPU evidence.",
            )


def run():
    """Main entry point."""
    try:
        config = AttestationServiceConfig()

        if config.debug:
            logging.getLogger().setLevel(logging.DEBUG)
            logger.debug("Debug mode enabled")
            logger.debug("Configuration: %s", config.export_json())

        if not config.tls_cert_path or not config.tls_key_path:
            logger.warning("TLS certificates not configured, running in insecure mode")

        server = AttestationServer(config)
        server.run()

    except Exception as e:
        logger.exception("Failed to start Attestation service: %s", e)
        raise


if __name__ == "__main__":
    run()
