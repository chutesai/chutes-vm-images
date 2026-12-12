"""Shared in-guest quote provider over the Linux configfs-tsm interface, and TEE auto-detection.

Intel TDX and AMD SEV-SNP expose the same ``configfs-tsm`` report interface and the same
``report_data`` binding (nonce || sha256(cert pubkey)); subclasses set the expected ``provider``
(and TDX adds a vsock-QGS fallback for hosts without configfs-tsm).
"""

import asyncio
import base64
import hashlib
import os
import re
import subprocess  # nosec B404
import uuid

from loguru import logger
from chutes_guest_common import report_data_tags

from chutes_guest_services.exceptions import AttestationException

# Kernel configfs-tsm report interface for in-guest quote generation. Present on cloud-managed
# TDX VMs and on SEV-SNP guests (sev-guest + tsm modules); the SNP guest's request goes to the PSP
# encrypted with a guest key, so no host quoting service takes part.
CONFIGFS_TSM_REPORT_DIR = "/sys/kernel/config/tsm/report"
SERVER_CERT = "/etc/attestation-service/certs/server.crt"

# report_data is exactly 64 bytes (128 hex chars) for both TDX and SEV-SNP.
REPORT_DATA_BYTES = 64

# Value reported by <report>/provider for each TEE.
TSM_PROVIDER_TDX = "tdx_guest"
TSM_PROVIDER_SNP = "sev_guest"

# Guest device nodes used for TEE auto-detection.
DEV_TDX_GUEST = "/dev/tdx_guest"
DEV_SEV_GUEST = "/dev/sev-guest"

_LOWER_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _decode_lower_sha256(value: str, label: str) -> bytes:
    """Decode one canonical lowercase SHA-256/nonce value."""

    if not isinstance(value, str) or _LOWER_SHA256_RE.fullmatch(value) is None:
        raise ValueError(f"{label} must be exactly 64 lowercase hexadecimal characters")
    return bytes.fromhex(value)


def compute_cert_pubkey_hash(cert_path: str = SERVER_CERT) -> str:
    """SHA-256 hex of the certificate's public key (DER SPKI) -- the cert hash bound into evidence.

    The same construction as the Chutes validator and the user-side verifier:
        openssl x509 -pubkey -noout | openssl pkey -pubin -outform der | sha256sum
    """
    pubkey_result = subprocess.run(  # nosec B603 B607
        ["openssl", "x509", "-in", cert_path, "-pubkey", "-noout"],
        capture_output=True,
        check=True,
        text=True,
    )
    der_result = subprocess.run(  # nosec B603 B607
        ["openssl", "pkey", "-pubin", "-outform", "der"],
        input=pubkey_result.stdout.encode("utf-8"),
        capture_output=True,
        check=True,
        text=False,
    )
    return hashlib.sha256(der_result.stdout).hexdigest()


def vtpm_qualifying_data(nonce: str, cert_pubkey_hash: str) -> str:
    """Qualifying data (extraData) for the GCE vTPM quote: sha256(nonce || cert_pubkey_hash), hex,
    over the raw bytes; it binds the same TLS identity as the SNP report, so the quote cannot be
    relayed beside another report.
    """
    nonce_bytes = _decode_lower_sha256(nonce, "nonce")
    cert_hash_bytes = _decode_lower_sha256(
        cert_pubkey_hash, "certificate public-key hash"
    )
    return hashlib.sha256(nonce_bytes + cert_hash_bytes).hexdigest()


# The fields of the GCE vTPM quoter's output that a
# verifier needs, and their shapes.
VTPM_QUOTE_FIELDS = ("ak_cert", "quote_msg", "quote_sig", "pcrs")
_VTPM_PCR_INDEX_RE = re.compile(r"^(?:[0-9]|[12][0-9]|3[01])$")
_VTPM_PCR_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def usable_vtpm_quote(document) -> dict:
    """The quoter's output reduced to ``VTPM_QUOTE_FIELDS``, or ``ValueError`` naming why it carries
    no usable quote. Checks shape only (non-empty base64 fields, PCR 0-31 -> 64 hex); verifying the
    quote is the verifier's job."""
    if not isinstance(document, dict):
        raise ValueError("the output is not a JSON object")
    missing = [field for field in VTPM_QUOTE_FIELDS if field not in document]
    if missing:
        raise ValueError(f"the output lacks {', '.join(missing)}")
    for field in ("ak_cert", "quote_msg", "quote_sig"):
        value = document[field]
        if not isinstance(value, str) or not value:
            raise ValueError(f"{field} is not a non-empty string")
        try:
            decoded = base64.b64decode(value, validate=True)
        except ValueError:
            raise ValueError(f"{field} is not base64") from None
        if not decoded:
            raise ValueError(f"{field} is empty")
    pcrs = document["pcrs"]
    if not isinstance(pcrs, dict) or not pcrs:
        raise ValueError("pcrs is not a non-empty map")
    for index, value in pcrs.items():
        if not isinstance(index, str) or _VTPM_PCR_INDEX_RE.fullmatch(index) is None:
            raise ValueError(f"pcrs has an invalid PCR index {index!r:.20}")
        if not isinstance(value, str) or _VTPM_PCR_SHA256_RE.fullmatch(value) is None:
            raise ValueError(f"PCR {index} is not a SHA-256 value")
    return {field: document[field] for field in VTPM_QUOTE_FIELDS}


# How long a child killed at its time bound may take to exit before the caller stops waiting (the
# event loop's child watcher still reaps it).
QUOTER_REAP_SECONDS = 5.0


async def _kill_and_reap(proc, name: str) -> None:
    if proc.returncode is None:
        try:
            proc.kill()
        except ProcessLookupError:
            pass
    try:
        await asyncio.wait_for(proc.wait(), QUOTER_REAP_SECONDS)
    except TimeoutError:
        logger.warning(
            f"{name} pid {proc.pid} has not exited {QUOTER_REAP_SECONDS:g} s after SIGKILL"
        )


async def run_bounded_subprocess(
    argv: list[str], timeout_seconds: float, *, input: bytes | None = None
) -> tuple[int, bytes, bytes]:
    """Run ``argv`` to completion within ``timeout_seconds``; return its exit status, stdout and
    stderr (``input``, when given, goes to stdin).

    At the bound (``TimeoutError``) or on cancellation the child is killed with SIGKILL and reaped
    (at most ``QUOTER_REAP_SECONDS``) before the exception propagates, so no abandoned quoter keeps
    using the TPM.
    """
    name = os.path.basename(argv[0])
    proc = None
    try:
        async with asyncio.timeout(timeout_seconds):
            proc = await asyncio.create_subprocess_exec(
                *argv,
                stdin=asyncio.subprocess.PIPE if input is not None else None,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            out, err = await proc.communicate(input)
    except TimeoutError:
        if proc is not None:
            await _kill_and_reap(proc, name)
        raise TimeoutError(
            f"{name} did not finish within {timeout_seconds:g} s and was killed"
        ) from None
    except BaseException:
        if proc is not None:
            await _kill_and_reap(proc, name)
        raise
    return proc.returncode, out, err


async def _bounded_openssl(
    argv: list[str], timeout_seconds: float, *, input: bytes | None = None
) -> bytes:
    returncode, out, err = await run_bounded_subprocess(
        argv, timeout_seconds, input=input
    )
    if returncode != 0:
        raise subprocess.CalledProcessError(returncode, argv, output=out, stderr=err)
    return out


async def compute_cert_pubkey_hash_bounded(
    cert_path: str, timeout_seconds: float
) -> str:
    """``compute_cert_pubkey_hash`` for a caller on an event loop: the same two ``openssl``
    children through ``run_bounded_subprocess``, together bounded by ``timeout_seconds``. A failing
    child raises ``subprocess.CalledProcessError``.
    """
    try:
        async with asyncio.timeout(timeout_seconds):
            pubkey = await _bounded_openssl(
                ["openssl", "x509", "-in", cert_path, "-pubkey", "-noout"],
                timeout_seconds,
            )
            der = await _bounded_openssl(
                ["openssl", "pkey", "-pubin", "-outform", "der"],
                timeout_seconds,
                input=pubkey,
            )
    except TimeoutError:
        raise TimeoutError(
            f"the certificate's public-key hash did not finish within {timeout_seconds:g} s; "
            "its openssl child was killed"
        ) from None
    return hashlib.sha256(der).hexdigest()


def tagged_report_data_slot(tag: bytes, nonce: str) -> str:
    """``report_data[0:32]`` for a registered domain tag: ``sha256(tag || nonce)`` as hex.

    Only a tag registered in :mod:`chutes_guest_common.report_data_tags` is accepted, so a quote
    route can never bind caller-chosen bytes under an unregistered purpose.
    """
    for protocol in report_data_tags.PROTOCOLS:
        if report_data_tags.tag(protocol) == tag:
            return report_data_tags.report_data_nonce(protocol, nonce)
    raise ValueError("report_data tag is not registered in the domain-tag table")


class ConfigfsTsmQuoteProvider:
    """Base configfs-tsm quote provider. Subclasses set ``EXPECTED_PROVIDER`` / ``TEE_NAME``."""

    EXPECTED_PROVIDER: str = ""
    TEE_NAME: str = "TEE"
    _EXC = AttestationException
    # Set by _generate_quote_configfs to the extended-report aux data (GHCB cert table) when the
    # hypervisor provides it (SEV-SNP on GCP); None on bare-metal (validator fetches from KDS).
    last_cert_chain = None

    def _get_cert_hash(self, cert_path: str = SERVER_CERT) -> str:
        """SHA-256 of the server certificate's public key (DER SPKI). Binds the quote to the cert."""
        try:
            cert_hash = compute_cert_pubkey_hash(cert_path)
            logger.debug(f"Computed cert hash: {cert_hash}")
            return cert_hash
        except subprocess.CalledProcessError as e:
            logger.error(f"Failed to compute cert hash: {e}")
            raise self._EXC(f"Failed to compute certificate hash: {e}")
        except Exception as e:
            logger.error(f"Unexpected error computing cert hash: {e}")
            raise self._EXC(f"Unexpected error computing certificate hash: {e}")

    def _build_report_data(
        self, nonce: str, cert_path: str = SERVER_CERT, *, tag: bytes | None = None
    ) -> str:
        """Build the 128 hex-char (64-byte) report_data: slot || sha256(server cert pubkey).

        ``tag=None`` keeps the raw ``nonce`` as the slot (guest-local ``/attest`` and in-guest
        callers that derive their own tagged slot). The public routes pass
        ``report_data_tags.PUBLIC_QUOTE_TAG``, binding ``sha256(tag || nonce)``.
        """
        cert_hash = self._get_cert_hash(cert_path)
        try:
            slot = nonce if tag is None else tagged_report_data_slot(tag, nonce)
            nonce_bytes = _decode_lower_sha256(slot, "nonce")
            cert_hash_bytes = _decode_lower_sha256(
                cert_hash, "certificate public-key hash"
            )
        except ValueError as exc:
            raise self._EXC(str(exc)) from exc
        report_data = (nonce_bytes + cert_hash_bytes).hex()
        logger.debug(
            f"Report data: nonce({len(nonce)}) + cert_hash({len(cert_hash)}) = {len(report_data)} chars"
        )
        return report_data

    @staticmethod
    def _configfs_tsm_available() -> bool:
        """Return True when the kernel configfs-tsm report interface is present."""
        return os.path.isdir(CONFIGFS_TSM_REPORT_DIR)

    async def get_quote(
        self, nonce: str, cert_path: str = SERVER_CERT, *, tag: bytes | None = None
    ) -> bytes:
        """Generate evidence via configfs-tsm with the slot + cert hash bound into report_data."""
        report_data = self._build_report_data(nonce, cert_path, tag=tag)
        if self._configfs_tsm_available():
            logger.debug(
                f"Generating {self.TEE_NAME} evidence via configfs-tsm backend"
            )
            return await asyncio.to_thread(self._generate_quote_configfs, report_data)
        raise self._EXC(
            f"No {self.TEE_NAME} quote backend available: the configfs-tsm interface "
            f"({CONFIGFS_TSM_REPORT_DIR}) is not present."
        )

    def _generate_quote_configfs(self, report_data: str) -> bytes:
        """Generate evidence through configfs-tsm: a fresh report group, ``inblob`` = report_data,
        ``outblob`` = the evidence, ``provider`` must match, then ``rmdir``. Needs root;
        blocking."""
        inblob = bytes.fromhex(report_data)
        if len(inblob) != REPORT_DATA_BYTES:
            raise self._EXC(
                f"{self.TEE_NAME} report data must decode to {REPORT_DATA_BYTES} bytes, "
                f"got {len(inblob)}"
            )

        report_dir = os.path.join(CONFIGFS_TSM_REPORT_DIR, f"chutes-guest-{uuid.uuid4().hex}")
        try:
            os.mkdir(report_dir)
        except PermissionError as e:
            raise self._EXC(
                f"Permission denied creating configfs-tsm report group {report_dir}; "
                f"{self.TEE_NAME} quote generation via configfs-tsm requires root."
            ) from e
        except OSError as e:
            raise self._EXC(
                f"Failed to create configfs-tsm report group {report_dir}: {e}"
            ) from e

        try:
            with open(os.path.join(report_dir, "inblob"), "wb") as fp:
                fp.write(inblob)

            try:
                with open(os.path.join(report_dir, "outblob"), "rb") as fp:
                    quote = fp.read()
            except PermissionError as e:
                raise self._EXC(
                    "Permission denied reading configfs-tsm outblob; reading the "
                    f"{self.TEE_NAME} quote requires root."
                ) from e

            provider = self._read_configfs_provider(report_dir)
            if provider != self.EXPECTED_PROVIDER:
                raise self._EXC(
                    f"Unexpected configfs-tsm provider {provider!r}; "
                    f"expected {self.EXPECTED_PROVIDER!r} for {self.TEE_NAME}"
                )

            if not quote:
                raise self._EXC(f"configfs-tsm returned an empty {self.TEE_NAME} quote")

            # The GHCB cert table (VCEK->ASK->ARK) the hypervisor provides on GCP SEV-SNP; empty on
            # bare metal. Stashed so the agent can forward it.
            self.last_cert_chain = None
            aux_path = os.path.join(report_dir, "auxblob")
            if os.path.exists(aux_path):
                try:
                    with open(aux_path, "rb") as fp:
                        aux = fp.read()
                    self.last_cert_chain = aux or None
                except OSError:
                    pass

            logger.info(
                f"Successfully generated {self.TEE_NAME} evidence via configfs-tsm"
            )
            return quote
        finally:
            # configfs releases the report when the group directory is removed; the attribute
            # files cannot be unlinked individually, so rmdir on the group is the teardown.
            try:
                os.rmdir(report_dir)
            except OSError as e:
                logger.warning(
                    f"Failed to remove configfs-tsm report group {report_dir}: {e}"
                )

    def _read_configfs_provider(self, report_dir: str) -> str:
        """Read and return the ``provider`` attribute of a configfs-tsm report."""
        try:
            with open(os.path.join(report_dir, "provider"), "r") as fp:
                return fp.read().strip()
        except PermissionError as e:
            raise self._EXC(
                "Permission denied reading configfs-tsm provider; configfs-tsm requires root."
            ) from e


def _probe_configfs_provider() -> str | None:
    """Create a throwaway configfs-tsm report (zero report_data) and read its provider string."""
    if not os.path.isdir(CONFIGFS_TSM_REPORT_DIR):
        return None
    report_dir = os.path.join(
        CONFIGFS_TSM_REPORT_DIR, f"chutes-guest-detect-{uuid.uuid4().hex}"
    )
    try:
        os.mkdir(report_dir)
    except OSError:
        return None
    try:
        with open(os.path.join(report_dir, "provider"), "r") as fp:
            return fp.read().strip()
    except OSError:
        return None
    finally:
        try:
            os.rmdir(report_dir)
        except OSError:
            pass


def detect_tee_type() -> str | None:
    """Detect the TEE provider of the current guest: "tdx", "sev-snp", or None.

    Order: explicit ``CHUTES_TEE_TYPE`` override -> guest device nodes (/dev/sev-guest,
    /dev/tdx_guest) -> configfs-tsm provider probe. Returns None when no TEE is detected.
    """
    env = os.getenv("CHUTES_TEE_TYPE")
    if env:
        return env.strip().lower()
    if os.path.exists(DEV_SEV_GUEST):
        return "sev-snp"
    if os.path.exists(DEV_TDX_GUEST):
        return "tdx"
    provider = _probe_configfs_provider()
    if provider == TSM_PROVIDER_SNP:
        return "sev-snp"
    if provider == TSM_PROVIDER_TDX:
        return "tdx"
    return None


def get_quote_provider(tee_type: str | None = None):
    """Return the quote provider for the detected (or given) TEE: SnpQuoteProvider / TdxQuoteProvider."""
    from chutes_guest_services.providers.snp import SnpQuoteProvider
    from chutes_guest_services.providers.tdx import TdxQuoteProvider

    resolved = (tee_type or detect_tee_type() or "tdx").strip().lower()
    if resolved in ("sev-snp", "snp", "amd-snp"):
        return SnpQuoteProvider()
    return TdxQuoteProvider()
