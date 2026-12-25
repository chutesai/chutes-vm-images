"""Self-registration: attest and check in to the Chutes validator over an outbound request.

  1. GET /servers/cpu/nonce           -> single-use attestation nonce
  2. get_quote_provider().get_quote   -> TDX quote or SEV-SNP report; report_data binds the nonce,
                                         the quote commitment and the certificate SPKI hash
  3. run_cpu_benchmark()              -> CPU benchmark result
  4. the attested key signs the registration-signature document with the quote commitment
  5. POST /servers/cpu/register over mTLS with the certificate bound into the quote
"""

import asyncio
import base64
import hashlib
import json
import os
import re
import shutil
import ssl
from contextlib import nullcontext
from datetime import datetime
from typing import Any, Dict, Optional
from urllib.parse import quote as urlquote

import httpx
from chutes_agent.config import AgentConfig
from chutes_agent.runtime_events_agent import request_log
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, padding, rsa
from loguru import logger
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from chutes_guest_common.report_data_tags import report_data_nonce
from chutes_guest_common.runtime_event_log import frozen_log
from substrateinterface import Keypair

from chutes_guest_services.benchmark import run_cpu_benchmark
from chutes_guest_services.providers.base import (
    compute_cert_pubkey_hash,
    compute_cert_pubkey_hash_bounded,
    detect_tee_type,
    get_quote_provider,
    run_bounded_subprocess,
    usable_vtpm_quote,
    vtpm_qualifying_data,
)

GPU_RUNTIME_SESSION_VERSION_HEADER = "X-Chutes-GPU-Runtime-Session-Version"
GPU_RUNTIME_SESSION_VERSION_V1 = 1
GPU_RUNTIME_SESSION_VERSION_V2 = 2
GPU_MINER_RUNTIME_PURPOSES_V1 = [
    "cache",
    "gpu-infra",
    "instances",
    "launch",
    "miner",
    "nodes",
    "registry",
    "sockets",
]
GPU_MINER_RUNTIME_PURPOSES_V2 = [
    "cache",
    "gpu-decommission",
    "gpu-infra",
    "instances",
    "launch",
    "miner",
    "nodes",
    "registry",
    "sockets",
]
# The agent requests session version 2 and parses a version-1 or version-2 answer, each
# against its exact purpose set.
GPU_MINER_RUNTIME_PURPOSES = GPU_MINER_RUNTIME_PURPOSES_V2


def gpu_runtime_session_purposes(
    management_mode: str,
    version: int,
) -> list[str]:
    if type(version) is not int or version not in {
        GPU_RUNTIME_SESSION_VERSION_V1,
        GPU_RUNTIME_SESSION_VERSION_V2,
    }:
        raise ValueError("unsupported GPU runtime session version")
    if management_mode == "platform":
        return ["registry"]
    if management_mode == "miner":
        return list(
            GPU_MINER_RUNTIME_PURPOSES_V1
            if version == GPU_RUNTIME_SESSION_VERSION_V1
            else GPU_MINER_RUNTIME_PURPOSES_V2
        )
    raise ValueError("unsupported GPU runtime session management mode")


CPU_REGISTER_PURPOSE = "cpu_register"
# Model A enrollment state (chutes-provision reads at most 4096 bytes) and, in its own file, the
# validator-signed Model A identity token, which the agent only carries to the custody authority.
MODEL_A_STATE_PATH = "/run/chutes-agent/model-a-registration.json"
MODEL_A_IDENTITY_TOKEN_PATH = "/run/chutes-agent/model-a-identity.jws"
MAX_MODEL_A_IDENTITY_BYTES = 8192
_MODEL_A_IDENTITY_TOKEN = re.compile(r"[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+")


def model_a_identity_token(value: Any) -> Optional[str]:
    """``value`` when it is a compact JWS of at most 8192 bytes, else None."""
    if (
        isinstance(value, str)
        and len(value) <= MAX_MODEL_A_IDENTITY_BYTES
        and _MODEL_A_IDENTITY_TOKEN.fullmatch(value)
    ):
        return value
    return None


def _write_private(path: str, data: bytes) -> None:
    """Atomically replace ``path`` with ``data`` (0600, fsynced)."""
    from pathlib import Path

    target = Path(path)
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    temporary = target.with_suffix(".tmp")
    fd = os.open(temporary, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as output:
        output.write(data)
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary, target)


def save_model_a_enrollment(
    identity: Dict[str, Any],
    registration_response: Dict[str, Any],
    *,
    state_path: Optional[str] = None,
    token_path: Optional[str] = None,
) -> None:
    """Persist a verified Model-A enrollment. The identity token (GCP TDX only) is settled first in
    its own file, so the state stays within chutes-provision's read bound and never pairs with an
    earlier token; a malformed or absent token leaves no token file."""
    state_path = state_path or MODEL_A_STATE_PATH
    token_path = token_path or MODEL_A_IDENTITY_TOKEN_PATH
    state = dict(identity)
    token = model_a_identity_token(state.pop("model_a_identity", None))
    if token is None:
        try:
            os.unlink(token_path)
        except FileNotFoundError:
            pass
    else:
        _write_private(token_path, token.encode("ascii"))
    _write_private(
        state_path,
        json.dumps({**state, "registration_response": registration_response}).encode(),
    )


def read_model_a_identity_token(path: Optional[str] = None) -> Optional[str]:
    """The saved Model-A identity token (bounded read), or None when there is none."""
    try:
        with open(path or MODEL_A_IDENTITY_TOKEN_PATH, "rb") as handle:
            raw = handle.read(MAX_MODEL_A_IDENTITY_BYTES + 1)
        return model_a_identity_token(raw.decode("ascii"))
    except (OSError, UnicodeDecodeError):
        return None


class ModelBRegistrationRejected(RuntimeError):
    """A one-use Model-B launch reservation cannot be retried or restored."""


class CpuRegistrationResponse(BaseModel):
    """Exact successful validator response accepted before consuming local launch authority."""

    model_config = ConfigDict(extra="forbid")

    server_id: str = Field(..., min_length=1)
    owner_hotkey: str = Field(..., min_length=1)
    measurement_version: str = Field(..., min_length=1)
    measurement_name: str = Field(..., min_length=1)
    measurement_config_fingerprint: str = Field(..., pattern=r"^[0-9a-f]{64}$")
    trust_set_fingerprint: str = Field(..., pattern=r"^[0-9a-f]{64}$")
    revocation_status: Dict[str, str]
    benchmark_score: float = Field(..., ge=0, allow_inf_nan=False)
    verified_at: str
    status: str = Field(..., pattern=r"^registered$")
    luks_quote_nonce: Optional[str] = Field(None, pattern=r"^[0-9a-f]{64}$")
    # The validator returns the reservation's image digest and
    # release id for Model-B claims v1-v3; BYOVM (claims v4) and Model-A responses carry neither.
    image_sha256: Optional[str] = Field(None, pattern=r"^[0-9a-f]{64}$")
    release_id: Optional[str] = Field(None, min_length=1, max_length=128)

    @field_validator("verified_at")
    @classmethod
    def validate_verified_at(cls, value: str) -> str:
        try:
            parsed = datetime.fromisoformat(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("verified_at must be an ISO-8601 timestamp") from exc
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise ValueError("verified_at must include a timezone")
        return value

    @field_validator("revocation_status")
    @classmethod
    def validate_revocation_status(cls, value: Dict[str, str]) -> Dict[str, str]:
        if any(not key for key in value):
            raise ValueError("revocation status keys must be non-empty")
        return value


def _validate_cpu_registration_response(
    payload: Any,
    config: AgentConfig,
    server_id: str,
    owner_hotkey: Optional[str],
) -> Dict[str, Any]:
    try:
        response = CpuRegistrationResponse.model_validate(payload)
    except ValidationError as exc:
        raise RuntimeError(
            "validator returned an invalid CPU registration response"
        ) from exc
    if response.server_id != server_id:
        raise RuntimeError("CPU registration response changed the server identity")
    if owner_hotkey is not None and response.owner_hotkey != owner_hotkey:
        raise RuntimeError("CPU registration response changed the owner identity")
    launch_profile_id = getattr(config, "launch_profile_id", None)
    if launch_profile_id is not None and response.measurement_name != launch_profile_id:
        raise RuntimeError("CPU registration response changed the launch profile")
    running_image_version = getattr(config, "running_image_version", None)
    if (
        running_image_version is not None
        and response.measurement_version != running_image_version
        and not response.measurement_version.startswith(f"{running_image_version}-")
    ):
        raise RuntimeError("CPU registration response changed the image version")
    if (response.luks_quote_nonce is not None) != bool(config.storage_role):
        raise RuntimeError(
            "CPU registration response has the wrong storage capability shape"
        )
    _validate_running_image_identity(response, config)
    return response.model_dump(mode="json")


def _validate_running_image_identity(
    response: CpuRegistrationResponse, config: AgentConfig
) -> None:
    """A release-bound Model-B guest (``CHUTES_RUNNING_RELEASE_ID`` set) requires the validator's
    image identity in the response, so its runtime statement never uses host-asserted values. Other
    guests (BYOVM, Model A) compare only the values present on both sides.
    """
    running_release_id = getattr(config, "running_release_id", None)
    running_image_sha256 = getattr(config, "running_image_sha256", None)
    if running_release_id is not None:
        if response.release_id is None or response.image_sha256 is None:
            raise RuntimeError(
                "CPU registration response lacks the running image identity"
            )
        if (
            response.release_id != running_release_id
            or response.image_sha256 != running_image_sha256
        ):
            raise RuntimeError(
                "CPU registration response changed the running image identity"
            )
        return
    for returned, configured in (
        (response.release_id, running_release_id),
        (response.image_sha256, running_image_sha256),
    ):
        if returned is not None and configured is not None and returned != configured:
            raise RuntimeError(
                "CPU registration response changed the running image identity"
            )


def _segment(server_id: str) -> str:
    """The server id as one quoted URL path segment of a validator request."""
    return urlquote(server_id, safe="")


def canonical_json_bytes(value: Dict[str, Any]) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")


def reservation_bound_attestation_nonce(
    nonce: str, quote_commitment: Optional[Dict[str, Any]]
) -> str:
    """The registration slot of the report_data tag table:
    ``report_data_nonce("registration", nonce, sha256(canonical(commitment)))``.

    A falsy commitment returns the raw nonce unchanged.
    """
    if not quote_commitment:
        return nonce
    return report_data_nonce(
        "registration",
        nonce,
        hashlib.sha256(canonical_json_bytes(quote_commitment)).hexdigest(),
    )


# GCE vTPM quoter, present only on GCP SEV-SNP images: it supplies the image identity (PCR4, 7,
# 8 and 9) the SNP report cannot carry on GCP.
_VTPM_QUOTE_BIN = os.getenv("CHUTES_VTPM_QUOTE_BIN", "/usr/local/bin/chutes-vtpm-quote")
# A present quoter that fails is retried locally, like the AK read.
_VTPM_QUOTE_ATTEMPTS = 3
_VTPM_QUOTE_RETRY_SECONDS = 2.0
# Each attempt is capped and its child killed and reaped; the whole collection ends within 40 s,
# inside re-attestation's 120 s attempt cap and a runtime statement's 110 s.
_VTPM_QUOTE_ATTEMPT_SECONDS = 10.0
_VTPM_QUOTE_TOTAL_SECONDS = 35.0


async def _vtpm_quote_attempt(nonce: str, cert_path: str) -> tuple[int, bytes, bytes]:
    """One quote attempt (certificate binding, then the quoter) within
    ``_VTPM_QUOTE_ATTEMPT_SECONDS``; at the bound or on cancellation the running child is killed."""
    bound = _VTPM_QUOTE_ATTEMPT_SECONDS
    try:
        async with asyncio.timeout(bound):
            cert_hash = await compute_cert_pubkey_hash_bounded(cert_path, bound)
            return await run_bounded_subprocess(
                [_VTPM_QUOTE_BIN, "--nonce", vtpm_qualifying_data(nonce, cert_hash)],
                bound,
            )
    except TimeoutError:
        raise TimeoutError(
            f"the attempt (certificate binding and quoter) did not finish within {bound:g} s; "
            "its running child was killed"
        ) from None


async def _maybe_vtpm_quote(
    tee_type: str, nonce: str, cert_path: str
) -> Optional[Dict[str, Any]]:
    """A GCE vTPM quote over sha256(nonce || cert_pubkey_hash), tying it to the same TLS identity as
    the SNP report; None unless this is a GCP SEV-SNP guest with the quoter.

    Failures are retried locally within the bounds above, then raised before anything is sent.
    """
    if tee_type not in ("sev-snp", "snp", "amd-snp"):
        return None
    if not (os.path.exists(_VTPM_QUOTE_BIN) or shutil.which(_VTPM_QUOTE_BIN)):
        return None
    if not os.path.exists(_VTPM_DEVICE):
        # Answered as "no vTPM", and logged so the record shows which branch answered.
        logger.warning(
            f"GCE vTPM quoter is present but {_VTPM_DEVICE} is absent; no vTPM quote"
        )
        return None
    failure = "not attempted"
    try:
        async with asyncio.timeout(_VTPM_QUOTE_TOTAL_SECONDS):
            for attempt in range(1, _VTPM_QUOTE_ATTEMPTS + 1):
                failure = f"attempt {attempt} did not finish"
                try:
                    returncode, out, err = await _vtpm_quote_attempt(nonce, cert_path)
                    if returncode != 0:
                        failure = (
                            f"exit {returncode}: "
                            f"{err.decode(errors='replace').strip()[:160]}"
                        )
                    else:
                        # Keep only what the validator needs (it fetches the AK CA intermediate
                        # from the AK AIA), and only when it is a quote.
                        try:
                            return usable_vtpm_quote(json.loads(out.decode()))
                        except ValueError as exc:
                            failure = f"unusable output: {exc}"
                except Exception as exc:  # noqa: BLE001 - a present quoter failed now
                    failure = f"{type(exc).__name__}: {exc}"
                logger.warning(
                    f"GCE vTPM quote failed ({attempt}/{_VTPM_QUOTE_ATTEMPTS}): {failure}"
                )
                if attempt < _VTPM_QUOTE_ATTEMPTS:
                    await asyncio.sleep(_VTPM_QUOTE_RETRY_SECONDS)
    except TimeoutError:
        failure = (
            f"no quote within {_VTPM_QUOTE_TOTAL_SECONDS:g} s (last failure: {failure})"
        )
        logger.warning(f"GCE vTPM quote failed: {failure}")
    raise RuntimeError(f"GCE vTPM quote unavailable on a GCP SEV-SNP image: {failure}")


# The GCE AK certificate a GCP SEV-SNP Model-A guest binds into its v2 instance quote
# commitment (sha256 of the AK leaf DER), read before any registration request.
_VTPM_DEVICE = "/dev/tpm0"
_AK_CERT_ATTEMPTS = 3
_AK_CERT_RETRY_SECONDS = 2.0


async def _maybe_ak_cert_sha256(tee_type: str) -> Optional[str]:
    """sha256 of the GCE AK certificate DER, or None without a GCE vTPM (TDX, bare-metal SEV-SNP).

    On GCP SEV-SNP a failed read is retried within the quote bounds, then raised before any request:
    an enrollment without the field would spend the one-use voucher.
    """
    if tee_type not in ("sev-snp", "snp", "amd-snp"):
        return None
    if not (
        os.path.exists(_VTPM_DEVICE)
        and (os.path.exists(_VTPM_QUOTE_BIN) or shutil.which(_VTPM_QUOTE_BIN))
    ):
        return None
    failure = "not attempted"
    try:
        async with asyncio.timeout(_VTPM_QUOTE_TOTAL_SECONDS):
            for attempt in range(1, _AK_CERT_ATTEMPTS + 1):
                failure = f"attempt {attempt} did not finish"
                try:
                    returncode, out, err = await run_bounded_subprocess(
                        [_VTPM_QUOTE_BIN, "--print-ak-cert"],
                        _VTPM_QUOTE_ATTEMPT_SECONDS,
                    )
                    if returncode != 0:
                        failure = (
                            f"exit {returncode}: {err.decode(errors='replace')[:160]}"
                        )
                    else:
                        der = base64.b64decode(out.strip(), validate=True)
                        if der:
                            return hashlib.sha256(der).hexdigest()
                        failure = "the quoter printed no AK certificate"
                except (OSError, ValueError) as exc:  # TimeoutError is an OSError
                    failure = f"{type(exc).__name__}: {exc}"
                logger.warning(
                    f"GCE AK certificate read failed ({attempt}/{_AK_CERT_ATTEMPTS}): {failure}"
                )
                if attempt < _AK_CERT_ATTEMPTS:
                    await asyncio.sleep(_AK_CERT_RETRY_SECONDS)
    except TimeoutError:
        failure = (
            f"no AK certificate within {_VTPM_QUOTE_TOTAL_SECONDS:g} s "
            f"(last failure: {failure})"
        )
        logger.warning(f"GCE AK certificate read failed: {failure}")
    raise RuntimeError(
        f"GCE AK certificate unavailable on a GCP SEV-SNP image: {failure}"
    )


def _read_file(path: str) -> str:
    with open(path) as fp:
        return fp.read()


def _block_device_gb(device: str) -> Optional[int]:
    """Total size (GB) of a block device, read WITHOUT mounting (seek-to-end). None if unavailable."""
    try:
        fd = os.open(device, os.O_RDONLY)
        try:
            size = os.lseek(fd, 0, os.SEEK_END)
        finally:
            os.close(fd)
        return int(size // (1024**3)) or None
    except OSError:
        return None


def _write_luks_quote_nonce(config: AgentConfig, nonce: str) -> None:
    """Hand the storage guest's luks_quote_nonce to chutes-storage-data-setup via a tmpfs file."""
    path = config.luks_quote_nonce_file
    os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
    with open(path, "w") as fp:
        fp.write(nonce)
    os.chmod(path, 0o600)
    logger.info(
        f"Wrote storage luks_quote_nonce to {path} for chutes-storage-data-setup."
    )


def _actual_gpu_uuids() -> list[str]:
    import pynvml

    pynvml.nvmlInit()
    try:
        values = []
        for index in range(pynvml.nvmlDeviceGetCount()):
            raw = pynvml.nvmlDeviceGetUUID(pynvml.nvmlDeviceGetHandleByIndex(index))
            value = raw.decode() if isinstance(raw, bytes) else str(raw)
            if value.startswith("GPU-"):
                value = f"GPU-{value[4:].lower()}"
            values.append(value)
        return sorted(values)
    finally:
        pynvml.nvmlShutdown()


def _actual_gpu_inventory() -> list[tuple[str, str]]:
    """(guest PCI BDF, UUID) for every visible NVIDIA device, sorted by BDF; per-workload
    registration checks each device's position against the slot the signed claims imply.
    """

    import pynvml
    from chutes_agent.gpu_devices import canonical_bdf

    pynvml.nvmlInit()
    try:
        pairs = []
        for index in range(pynvml.nvmlDeviceGetCount()):
            handle = pynvml.nvmlDeviceGetHandleByIndex(index)
            raw = pynvml.nvmlDeviceGetUUID(handle)
            value = raw.decode() if isinstance(raw, bytes) else str(raw)
            if value.startswith("GPU-"):
                value = f"GPU-{value[4:].lower()}"
            bus = pynvml.nvmlDeviceGetPciInfo(handle).busId
            bus_value = bus.decode() if isinstance(bus, bytes) else str(bus)
            pairs.append((canonical_bdf(bus_value), value))
        return sorted(pairs)
    finally:
        pynvml.nvmlShutdown()


async def _gpu_evidence(
    server_id: str,
    nonce: str,
    gpu_uuids: list[str],
) -> list[Dict[str, Any]]:
    from chutes_guest_services.providers.nvtrust import NvEvidenceProvider

    from chutes_agent.prod_compat import (
        AGENT_EVIDENCE_QUEUE_TIMEOUT_SECONDS,
        shared_evidence_gate,
    )

    # The agent's one evidence slot, shared with the prod-compat surfaces.
    async with shared_evidence_gate().slot(AGENT_EVIDENCE_QUEUE_TIMEOUT_SECONDS):
        with NvEvidenceProvider() as provider:
            raw = await provider.get_evidence(server_id, nonce, gpu_uuids)
    value = json.loads(raw)
    if not isinstance(value, list) or len(value) != len(gpu_uuids):
        raise RuntimeError("NVTrust evidence does not cover the exact GPU UUID set")
    return value


async def _gpu_fabric_evidence(
    server_id: str,
    nonce: str,
    gpu_uuids: list[str],
    nvswitch_count: int,
) -> tuple[list[Dict[str, Any]], list[Dict[str, Any]]]:
    """One protected-pcie fabric run under ``nonce``: (GPU items, NVSwitch items).

    The collector runs the GPU and switch rounds on one SDK singleton under the same nonce; the
    GPU items come back in the caller's exact UUID order, the switch items exactly ``nvswitch_count``.
    """

    from chutes_guest_services.providers.nvtrust import NvEvidenceProvider, fabric_evidence_items

    from chutes_agent.prod_compat import (
        AGENT_EVIDENCE_QUEUE_TIMEOUT_SECONDS,
        shared_evidence_gate,
    )

    async with shared_evidence_gate().slot(AGENT_EVIDENCE_QUEUE_TIMEOUT_SECONDS):
        with NvEvidenceProvider() as provider:
            raw = await provider.get_evidence(
                server_id,
                nonce,
                gpu_uuids,
                multi_gpu_mode="protected-pcie",
                nvswitch_count=nvswitch_count,
            )
    gpus, switches = fabric_evidence_items(raw, "protected-pcie")
    if len(gpus) != len(gpu_uuids) or len(switches) != nvswitch_count:
        raise RuntimeError(
            "NVTrust fabric evidence does not cover the exact GPU and NVSwitch sets"
        )
    return gpus, switches


def _build_verify(config: AgentConfig):
    """One TLS context for validator trust and the attestation-bound client identity.

    ``httpx`` 0.28 does not reliably present a ``cert=(cert, key)`` tuple during client auth.
    """
    context = (
        ssl.create_default_context(cafile=config.ca_path)
        if config.ca_path
        else ssl.create_default_context()
    )
    context.load_cert_chain(certfile=config.cert_path, keyfile=config.key_path)
    return context


async def register_once(
    config: AgentConfig, keypair: Optional[Keypair], server_id: str
) -> Dict[str, Any]:
    """Run a single attest + self-register round-trip. Raises on any failure."""
    model_b = config.launch_reservation is not None
    gpu_registration = getattr(config, "compute_type", "cpu") == "gpu"
    if gpu_registration:
        if not model_b or keypair is not None:
            raise RuntimeError(
                "GPU guest registration requires exactly one Model-B reservation"
            )
        from chutes_agent.gpu_registration_v2 import (
            _is_workload_claims,
            register_gpu_v2,
        )

        # The workload lineage takes its TEE from the measured source manifest, never from
        # detect_tee_type() (whose CHUTES_TEE_TYPE override comes first); V1 is TDX only.
        if _is_workload_claims(config.gpu_reservation_claims):
            from chutes_agent.gpu_boot_gate import measured_gpu_tee_type

            tee_type = measured_gpu_tee_type()
        else:
            if detect_tee_type() != "tdx":
                raise RuntimeError("GPU reservation registration requires Intel TDX")
            tee_type = "tdx"
        return await register_gpu_v2(config, server_id, tee_type=tee_type)

    # CPU Model B registers with its launch reservation; Model A with a platform voucher.
    model_a = not model_b and bool(config.instance_voucher)
    if not model_b and not model_a:
        raise RuntimeError(
            "CPU registration requires a Model-B reservation or platform Model-A voucher"
        )
    if keypair is not None:
        raise RuntimeError("CPU guests must not receive reusable miner keys")
    hotkey = keypair.ss58_address if keypair is not None else None
    server_name = config.server_name or server_id
    cert_hash = compute_cert_pubkey_hash(config.cert_path)
    role = "storage" if config.storage_role else "compute"
    api_url = config.api_url
    if not api_url:
        raise RuntimeError("CHUTES_API_URL is required for CPU self-registration")
    tee_type = detect_tee_type() or "tdx"
    # A GCP SEV-SNP Model-A guest commits to its GCE AK; the certificate is read before
    # any request, so a failed read never costs a nonce or sends a registration without it.
    ak_cert_sha256 = await _maybe_ak_cert_sha256(tee_type) if model_a else None
    async with httpx.AsyncClient(
        base_url=api_url,
        verify=_build_verify(config),
        timeout=60.0,
    ) as client:
        # 1. Attestation nonce.
        nonce_path = "/servers/cpu/nonce"
        resp = await client.get(nonce_path)
        resp.raise_for_status()
        nonce = resp.json()["nonce"]
        logger.info(f"Obtained CPU registration nonce {nonce[:8]}...")
        quote_commitment = None
        if model_b:
            quote_commitment = {
                "schema": "chutes.td-quote-commitment",
                "version": 1,
                "reservation_sha256": config.reservation_sha256,
                "launch_nonce": config.launch_nonce,
                "attested_spki_sha256": cert_hash,
                "release_target_sha256": config.release_target_sha256,
                "boot_generation": config.boot_generation,
            }
        elif model_a:
            # Version 2: the key is omitted when absent, as the validator serialises it, in
            # both the commitment digest and the signature document.
            quote_commitment = {
                "schema": "chutes.instance-quote-commitment",
                "version": 2,
                "server_id": server_id,
                "voucher_sha256": hashlib.sha256(
                    config.instance_voucher.encode("ascii")
                ).hexdigest(),
                "attested_spki_sha256": cert_hash,
            }
            if ak_cert_sha256 is not None:
                quote_commitment["ak_cert_sha256"] = ak_cert_sha256
        quote_nonce = reservation_bound_attestation_nonce(nonce, quote_commitment)

        # 2. Attestation evidence; report_data binds the nonce and the certificate public key.
        provider = get_quote_provider(tee_type)
        # Runtime events: the log replays exactly to the register in these quotes.
        async with frozen_log() as runtime_events:
            quote_bytes = await provider.get_quote(quote_nonce, cert_path=config.cert_path)
            # GCP SEV-SNP returns the VCEK->ASK->ARK chain inline (auxblob); None on bare metal
            # and TDX.
            cert_chain = getattr(provider, "last_cert_chain", None)
            # GCP SEV-SNP image identity: a GCE vTPM quote bound to the same nonce.
            vtpm_quote = await _maybe_vtpm_quote(tee_type, quote_nonce, config.cert_path)
        quote_b64 = base64.b64encode(quote_bytes).decode("utf-8")
        runtime_events = request_log(runtime_events)
        logger.info(
            f"Generated {tee_type} attestation evidence ({len(quote_bytes)} bytes"
            f"{', +cert chain' if cert_chain else ''}{', +vTPM quote' if vtpm_quote else ''})"
        )

        # 3. CPU benchmark (CPU-bound; run off the event loop).
        benchmark = await asyncio.to_thread(run_cpu_benchmark)

        # 4. Both models prove possession of the quote-bound guest serving key.
        headers = {"X-Chutes-Nonce": nonce}
        td_signature = None
        if model_b or model_a:
            signature_document = {
                "schema": "chutes.td-registration-signature" if model_b else "chutes.instance-registration-signature",
                "version": 1,
                "server_id": server_id,
                "request_nonce": nonce,
                "tee_type": tee_type,
                "storage_role": config.storage_role,
                "quote_commitment": quote_commitment,
            }
            with open(config.key_path, "rb") as private_key_file:
                private_key = serialization.load_pem_private_key(
                    private_key_file.read(), password=None
                )
            signing_bytes = canonical_json_bytes(signature_document)
            if isinstance(private_key, rsa.RSAPrivateKey):
                raw_signature = private_key.sign(
                    signing_bytes, padding.PKCS1v15(), hashes.SHA256()
                )
            elif isinstance(private_key, ec.EllipticCurvePrivateKey):
                raw_signature = private_key.sign(
                    signing_bytes, ec.ECDSA(hashes.SHA256())
                )
            else:
                raise RuntimeError("unsupported attested serving private key type")
            td_signature = base64.b64encode(raw_signature).decode("ascii")
        # Without an mTLS-terminating ingress, forward the client cert so the validator can bind
        # report_data to it; an ingress overwrites this header.
        if config.send_client_cert_header:
            headers["X-Client-Cert"] = urlquote(_read_file(config.cert_path))

        body: Dict[str, Any] = {
            "server_id": server_id,
            "quote": quote_b64,
        }
        body.update({"name": server_name, "tee_type": tee_type, "benchmark": benchmark})
        if model_b:
            body.update(
                {
                    "launch_reservation": config.launch_reservation,
                    "quote_commitment": quote_commitment,
                    "td_signature": td_signature,
                }
            )
        elif model_a:
            body.update({"instance_voucher": config.instance_voucher,
                "instance_quote_commitment": quote_commitment, "td_signature": td_signature})
        # Model B: the DNAT'd external host and ports the validator advertises instead of :8000.
        if config.external_host:
            body["external_host"] = config.external_host
        if config.external_ports:
            body["external_ports"] = config.external_ports
        if cert_chain:
            body["snp_cert_chain"] = base64.b64encode(cert_chain).decode("utf-8")
        if vtpm_quote:
            body["vtpm_quote"] = vtpm_quote
        if runtime_events is not None:
            body["runtime_events"] = runtime_events
        # Reach info for `chutes ssh/connect <id>`; discovery only, the owner verifies the quote.
        if config.tee_endpoints:
            body["endpoints"] = config.tee_endpoints

        # A storage guest registers its role and persistent-disk size.
        if config.storage_role:
            body["storage_role"] = True
            disk_total_gb = _block_device_gb(config.storage_data_device)
            if disk_total_gb:
                body["disk_total_gb"] = disk_total_gb

        # 5. Submit the self-registration.
        resp = await client.post("/servers/cpu/register", json=body, headers=headers)
        if (model_b or model_a) and 400 <= resp.status_code < 500:
            raise ModelBRegistrationRejected(
                f"validator rejected one-use guest enrollment ({resp.status_code})"
            )
        resp.raise_for_status()
        result = _validate_cpu_registration_response(
            resp.json(),
            config,
            server_id,
            hotkey,
        )
        if model_a:
            identity_response = await client.get(f"/servers/model-a/{_segment(server_id)}/identity", headers=headers)
            identity_response.raise_for_status()
            identity = identity_response.json()
            if identity.get("server_id") != server_id or identity.get("attested_spki_sha256") != cert_hash or type(identity.get("enrollment_generation")) is not int:
                raise RuntimeError("Model-A enrollment identity response is invalid")
            config.enrollment_generation = identity["enrollment_generation"]
            config.model_a_enrolled = True
            save_model_a_enrollment(identity, result)
            config.instance_voucher = None
        logger.success(
            f"CPU server self-registered: server_id={server_id} version={result.get('measurement_version')}"
        )
        # Never restore or replay a consumed Model-B launch capability.
        config.launch_reservation = None
        # chutes-storage-data-setup attests with this nonce for the persistent data-volume key.
        if config.storage_role and result.get("luks_quote_nonce"):
            _write_luks_quote_nonce(config, result["luks_quote_nonce"])
        return result


async def runtime_reattest_once(
    config: AgentConfig,
    server_id: str,
    *,
    submission_lock: asyncio.Lock | None = None,
) -> Dict[str, Any]:
    """Refresh attestation; optionally serialize publication with dependent validator requests.

    The validator marks attestation pending while it verifies a quote, so a caller with dependent
    requests passes their lock as ``submission_lock``; it is held from the submission through the
    response, never during quote generation.
    """

    if config.launch_reservation is not None:
        raise RuntimeError(
            "runtime re-attestation starts only after launch registration"
        )
    api_url = config.api_url
    if not api_url:
        raise RuntimeError("CHUTES_API_URL is required for runtime re-attestation")
    gpu_runtime = config.compute_type == "gpu"
    local_gpu = None
    if gpu_runtime:
        # Local checks (GPU inventory and CC posture) run before any network call.
        from chutes_agent.gpu_cc_state import check_local_gpu_state

        local_gpu = await asyncio.to_thread(check_local_gpu_state, config)
    tee_type = detect_tee_type() or "tdx"
    headers: Dict[str, str] = {}
    if config.send_client_cert_header:
        headers["X-Client-Cert"] = urlquote(_read_file(config.cert_path))
    async with httpx.AsyncClient(
        base_url=api_url,
        verify=_build_verify(config),
        timeout=60.0,
    ) as client:
        response = await client.get(f"/servers/{_segment(server_id)}/nonce", headers=headers)
        response.raise_for_status()
        nonce_response = response.json()
        nonce = nonce_response["nonce"]
        # runtime-gpu binds the nonce-context commitment, runtime-cpu the nonce alone; the NVIDIA
        # evidence and the vTPM quote use the same slot.
        if gpu_runtime:
            context_sha256 = nonce_response.get("context_sha256")
            if not isinstance(context_sha256, str) or not re.fullmatch(
                r"[0-9a-f]{64}", context_sha256
            ):
                raise RuntimeError(
                    "GPU runtime nonce omitted its exact reservation context commitment"
                )
            evidence_nonce = report_data_nonce("runtime-gpu", nonce, context_sha256)
        else:
            evidence_nonce = report_data_nonce("runtime-cpu", nonce)
        provider = get_quote_provider(tee_type)
        # Runtime events: the log replays exactly to the register in these quotes.
        async with frozen_log() as runtime_events:
            quote_bytes = await provider.get_quote(
                evidence_nonce, cert_path=config.cert_path
            )
            cert_chain = getattr(provider, "last_cert_chain", None)
            vtpm_quote = await _maybe_vtpm_quote(
                tee_type, evidence_nonce, config.cert_path
            )
        body: Dict[str, Any] = {
            "quote": base64.b64encode(quote_bytes).decode("ascii"),
            "tee_type": tee_type,
        }
        runtime_events = request_log(runtime_events)
        if runtime_events is not None:
            body["runtime_events"] = runtime_events
        if gpu_runtime:
            from chutes_agent.gpu_cc_state import wire_document

            gpu_uuids = list(local_gpu.gpu_uuids)
            if local_gpu.multi_gpu_mode == "protected-pcie":
                # GPUs and switches from ONE fabric run under the runtime evidence nonce.
                (
                    body["gpu_evidence"],
                    body["nvswitch_evidence"],
                ) = await _gpu_fabric_evidence(
                    server_id,
                    evidence_nonce,
                    gpu_uuids,
                    local_gpu.nvswitch_count,
                )
            else:
                body["gpu_evidence"] = await _gpu_evidence(
                    server_id,
                    evidence_nonce,
                    gpu_uuids,
                )
            body["gpu_cc_state"] = wire_document(local_gpu.state)
        if cert_chain:
            body["snp_cert_chain"] = base64.b64encode(cert_chain).decode("ascii")
        if vtpm_quote:
            body["vtpm_quote"] = vtpm_quote
        async with submission_lock if submission_lock is not None else nullcontext():
            response = await client.post(
                f"/servers/{_segment(server_id)}/attestation",
                json=body,
                headers={**headers, "X-Chutes-Nonce": nonce},
            )
            response.raise_for_status()
            result = response.json()
            if config.storage_role and result.get("luks_quote_nonce"):
                _write_luks_quote_nonce(config, result["luks_quote_nonce"])
            return result


async def refresh_gpu_runtime_session(
    config: AgentConfig,
    server_id: str,
) -> Dict[str, Any]:
    """Refresh the short-lived GPU session using the current attested mTLS key."""

    if config.compute_type != "gpu" or config.management_mode not in {
        "miner",
        "platform",
    }:
        raise RuntimeError("GPU runtime session refresh requires an exact GPU mode")
    api_url = config.api_url
    if not api_url:
        raise RuntimeError("CHUTES_API_URL is required for GPU session refresh")
    headers: Dict[str, str] = {}
    if config.send_client_cert_header:
        headers["X-Client-Cert"] = urlquote(_read_file(config.cert_path))
    if config.management_mode == "miner":
        headers[GPU_RUNTIME_SESSION_VERSION_HEADER] = str(
            GPU_RUNTIME_SESSION_VERSION_V2
        )
    async with httpx.AsyncClient(
        base_url=api_url,
        verify=_build_verify(config),
        timeout=60.0,
    ) as client:
        response = await client.post(
            f"/servers/gpu/{_segment(server_id)}/session",
            headers=headers,
        )
        response.raise_for_status()
        result = response.json()
    required_v1 = {
        "server_id",
        "owner_hotkey",
        "runtime_session",
        "runtime_session_expires_at",
        "allowed_purposes",
    }
    required_v2 = {*required_v1, "session_version"}
    expires_at = (
        result.get("runtime_session_expires_at") if isinstance(result, dict) else None
    )
    parsed_expires_at = None
    if isinstance(expires_at, str):
        try:
            parsed_expires_at = datetime.fromisoformat(
                expires_at.replace("Z", "+00:00")
            )
        except ValueError:
            pass
    result_keys = set(result) if isinstance(result, dict) else set()
    session_version = (
        result.get("session_version", GPU_RUNTIME_SESSION_VERSION_V1)
        if isinstance(result, dict)
        else None
    )
    expected_purposes = None
    if type(session_version) is int:
        try:
            expected_purposes = gpu_runtime_session_purposes(
                config.management_mode,
                session_version,
            )
        except ValueError:
            pass
    if (
        not isinstance(result, dict)
        or frozenset(result_keys)
        not in {
            frozenset(required_v1),
            frozenset(required_v2),
        }
        or (
            result_keys == required_v1
            and session_version != GPU_RUNTIME_SESSION_VERSION_V1
        )
        or (
            result_keys == required_v2
            and session_version != GPU_RUNTIME_SESSION_VERSION_V2
        )
        or result["server_id"] != server_id
        or expected_purposes is None
        or result["allowed_purposes"] != expected_purposes
        or not isinstance(result["owner_hotkey"], str)
        or not result["owner_hotkey"].strip()
        or not isinstance(result["runtime_session"], str)
        or not result["runtime_session"].strip()
        or not isinstance(expires_at, str)
        or not expires_at.strip()
        or parsed_expires_at is None
        or parsed_expires_at.tzinfo is None
        or parsed_expires_at.utcoffset() is None
        or parsed_expires_at <= datetime.now(parsed_expires_at.tzinfo)
    ):
        raise RuntimeError("validator returned a malformed GPU runtime session")
    return result
