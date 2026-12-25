"""Fresh local GPU evidence on the owner's attested channel, gated by the owner's token.

Every owner-facing request must carry the current placement owner's provisioning token
(``Authorization: Bearer <JWS>``), checked with chutes-provision's primitives, the placement fence
and the listener certificate before any collection slot or NVML call is spent. A refusal is
``OwnerEvidenceUnauthorized`` (401, one constant text). The validator-commanded statement producer
calls ``_collect(nonce)`` without an owner comparison.

The ``chutes.gpu-owner-evidence.v1`` document carries the required ``nvswitch_evidence``: the switch
items of the same fabric run for a protected-pcie record, ``[]`` otherwise.
"""

import asyncio
import hashlib
import json
import os
import re
import stat

from chutes_guest_common.wg_peer_state import (
    PeerState,
    placement_rejection,
    valid_placement_binding,
)

PEER_STATE = "/run/chutes-wg/peers.json"
CLAIMS_PATH = "/run/chutes-gpu/verified-claims.json"
CERT_PATH = "/etc/attestation-service/certs/server.crt"
PROVISION_PUBLIC_KEY_PATH = "/etc/chutes-provision/validator.pub"
OWNER_TOKEN_REFUSED = "this route requires the current placement owner's token"
_AUTHORITY_UNAVAILABLE = "GPU owner authority is unavailable"
_BEARER = re.compile(r"Bearer ([A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+)")
_MAX_TOKEN_BYTES = 8192
_LIMIT = asyncio.Semaphore(2)


class OwnerEvidenceUnauthorized(Exception):
    """The request does not carry the current placement owner's token (401 at every route).

    Not a ``ValueError``/``RuntimeError``/``OSError``, so no existing ``except`` tuple turns a refusal
    into a 400, 409 or 503. Its only text is ``OWNER_TOKEN_REFUSED``.
    """

    def __init__(self) -> None:
        super().__init__(OWNER_TOKEN_REFUSED)


def _read_claims():
    from chutes_agent.gpu_workload_claims import parse_exact_signed_workload_gpu_claims
    descriptor = os.open(CLAIMS_PATH, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    try:
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1 or metadata.st_size > 1048576:
            raise RuntimeError("verified GPU claims file is invalid")
        raw = os.read(descriptor, 1048577)
        if len(raw) > 1048576:
            raise RuntimeError("verified GPU claims exceed their limit")
    finally:
        os.close(descriptor)
    return parse_exact_signed_workload_gpu_claims(json.loads(raw)).claims.model_dump(mode="json", by_alias=True)


def _binding():
    state = PeerState(PEER_STATE)
    with state.lock():
        current = state.load()
        binding = current.get("placement_binding")
        if not current["interface_ready"] or not valid_placement_binding(binding):
            raise RuntimeError("current GPU owner placement is unavailable")
        return binding


def _bearer_token(authorization) -> str:
    """The compact JWS of an exact ``Bearer <token>`` header (<= 8192 bytes), else refused."""

    match = _BEARER.fullmatch(authorization) if isinstance(authorization, str) else None
    if match is None or len(match.group(1)) > _MAX_TOKEN_BYTES:
        raise OwnerEvidenceUnauthorized()
    return match.group(1)


def _read_regular(path, limit) -> bytes:
    """chutes-provision's bounded read: one regular, singly linked file of at most ``limit``."""

    descriptor = os.open(
        path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
    )
    try:
        metadata = os.fstat(descriptor)
        if (
            not stat.S_ISREG(metadata.st_mode)
            or metadata.st_nlink != 1
            or metadata.st_size > limit
        ):
            raise ValueError("invalid local identity file")
        value = os.read(descriptor, limit + 1)
        if len(value) > limit:
            raise ValueError("local identity file exceeds its limit")
        return value
    finally:
        os.close(descriptor)


def _cert_spki_sha256(cert_path) -> str:
    """Lowercase sha256 of the listener certificate's DER SPKI, computed in process."""

    from cryptography import x509
    from cryptography.hazmat.primitives import serialization

    certificate = x509.load_pem_x509_certificate(_read_regular(cert_path, 65536))
    spki = certificate.public_key().public_bytes(
        serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo
    )
    return hashlib.sha256(spki).hexdigest()


def _measured_server_id() -> str:
    """The measured boot's server id (never a request input); unreadable -> no verdict."""

    try:
        return _read_claims()["server_id"]
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        raise RuntimeError(_AUTHORITY_UNAVAILABLE) from exc


def require_owner_token(
    authorization, *, server_id, cert_path=None, validator_pubkey_path=None
) -> dict:
    """Admit only the current placement owner's provisioning token and return its binding.
    Synchronous (it takes the peer-map lock). Token refusals raise ``OwnerEvidenceUnauthorized``; an
    unreadable key or certificate raises ``RuntimeError``.
    """

    token = _bearer_token(authorization)
    from chutes_provision.token import (
        _LEEWAY_SECONDS,
        TokenError,
        verify_provision_token,
    )
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ec

    try:
        pem = _read_regular(
            validator_pubkey_path or PROVISION_PUBLIC_KEY_PATH, 16384
        ).decode("ascii")
        key = serialization.load_pem_public_key(pem.encode("ascii"))
        if not isinstance(key, ec.EllipticCurvePublicKey) or not isinstance(
            key.curve, ec.SECP256R1
        ):
            raise ValueError("the validator key is not an EC P-256 public key")
    except (OSError, ValueError, TypeError) as exc:
        raise RuntimeError(_AUTHORITY_UNAVAILABLE) from exc
    try:
        claims = verify_provision_token(token, pem, server_id, consume=False)
    except TokenError:
        raise OwnerEvidenceUnauthorized() from None
    except (ValueError, TypeError) as exc:
        raise RuntimeError(_AUTHORITY_UNAVAILABLE) from exc
    binding = claims.get("placement_binding")
    # An SSH-only gateway token (``overlay: "ssh"``) reaches /provision/status and /wg/peer only.
    if (
        claims.get("scope") != "workload_owner"
        or claims.get("overlay") is not None
        or not valid_placement_binding(binding)
    ):
        raise OwnerEvidenceUnauthorized()
    state = PeerState(PEER_STATE)
    with state.lock():
        current = state.load()
        if (
            placement_rejection(claims, current, _LEEWAY_SECONDS) is not None
            or current.get("placement_binding") != binding
        ):
            raise OwnerEvidenceUnauthorized()
    try:
        spki = _cert_spki_sha256(cert_path or CERT_PATH)
    except (OSError, ValueError, TypeError) as exc:
        raise RuntimeError(_AUTHORITY_UNAVAILABLE) from exc
    if binding["cert_spki_sha256"] != spki:
        raise OwnerEvidenceUnauthorized()
    return binding


async def owner_evidence(
    nonce, *, authorization, cert_path=None, validator_pubkey_path=None
):
    """The owner document, only for the current placement owner. Header, nonce, server id and token
    are checked before the capacity check, so an unauthenticated request never holds a collection slot.
    """

    _bearer_token(authorization)
    if not isinstance(nonce, str) or not re.fullmatch(r"[a-f0-9]{64}", nonce):
        raise ValueError("owner nonce must be 32 bytes of lowercase hex")
    server_id = await asyncio.to_thread(_measured_server_id)
    token_binding = await asyncio.to_thread(
        require_owner_token,
        authorization,
        server_id=server_id,
        cert_path=cert_path,
        validator_pubkey_path=validator_pubkey_path,
    )
    if _LIMIT.locked():
        raise RuntimeError("GPU owner evidence capacity is busy")
    async with _LIMIT:
        return await asyncio.wait_for(
            _collect(
                nonce, cert_path=cert_path or CERT_PATH, token_binding=token_binding
            ),
            timeout=110,
        )


def _measured_fabric(claims) -> tuple:
    """(multi_gpu_mode, nvswitch_count) of the measured artifact record for the claims."""

    from chutes_agent import gpu_cc_state

    return gpu_cc_state.measured_fabric_posture(
        claims, gpu_cc_state.load_artifact_source()
    )


async def _collect(nonce, *, cert_path=CERT_PATH, token_binding=None):
    """Collect the owner document; a given ``token_binding`` must equal the stamped binding.

    ``None`` compares no owner: reserved for the in-process statement producer.
    """

    from chutes_guest_services.providers.base import compute_cert_pubkey_hash

    claims = await asyncio.to_thread(_read_claims)
    before = await asyncio.to_thread(_binding)
    if token_binding is not None and before != token_binding:
        raise OwnerEvidenceUnauthorized()
    digest = compute_cert_pubkey_hash(cert_path).lower()
    if (
        before["server_id"] != claims["server_id"]
        or before["lease_id"] != claims["lease_id"]
        or before["lease_generation"] != claims["lease_generation"]
        or before["host_boot_generation"] != claims["host_boot_generation"]
        or before["process_incarnation"] != claims["process_incarnation"]
        or before["cert_spki_sha256"] != digest
    ):
        raise RuntimeError("GPU owner placement differs from the verified boot")
    if claims.get("workload_kind") == "owner_vm":
        expected = {
            "schema": "chutes.vm-placement.v2",
            "compute_type": "gpu",
            "vm_id": claims["vm_workload_id"],
            "artifact_id": claims["vm_artifact_id"],
            "launch_generation": claims["vm_launch_generation"],
            "mount_declarations_sha256": claims["mount_declarations_sha256"],
        }
        if any(before.get(key) != value for key, value in expected.items()):
            raise RuntimeError(
                "GPU owner placement differs from the signed owner intent"
            )
    document = await evidence_document(claims, before, nonce)
    if await asyncio.to_thread(_binding) != before:
        raise RuntimeError("GPU owner placement changed while collecting evidence")
    return document


async def evidence_document(claims, binding, nonce) -> dict:
    """The owner document of one placement: fresh evidence of exactly the claimed devices, under a nonce
    made of the caller's and the listener's TLS key (the binding's). The caller admits the request.
    """

    from chutes_agent.gpu_workload_claims import expected_guest_device_view
    from chutes_agent.registration import (
        _actual_gpu_inventory,
        _gpu_evidence,
        _gpu_fabric_evidence,
    )

    devices = expected_guest_device_view(claims)
    actual = await asyncio.to_thread(_actual_gpu_inventory)
    if actual != [(item["guest_pci_slot"], item["gpu_uuid"]) for item in devices]:
        raise RuntimeError(
            "current GPU inventory differs from the measured launch shape"
        )
    gpu_nonce = hashlib.sha256(
        b"chutes-gpu-owner-v1\0"
        + bytes.fromhex(nonce)
        + bytes.fromhex(binding["cert_spki_sha256"])
    ).hexdigest()
    # GPUs and switches from ONE fabric run under gpu_nonce for a
    # protected-pcie record; every other placement collects GPU-only and serves [].
    multi_gpu_mode, nvswitch_count = await asyncio.to_thread(_measured_fabric, claims)
    if multi_gpu_mode == "protected-pcie":
        evidence, nvswitch_evidence = await _gpu_fabric_evidence(
            claims["server_id"], gpu_nonce, claims["gpu_uuids"], nvswitch_count
        )
    else:
        evidence = await _gpu_evidence(
            claims["server_id"], gpu_nonce, claims["gpu_uuids"]
        )
        nvswitch_evidence = []
    return {
        "schema": "chutes.gpu-owner-evidence.v1",
        "nonce": nonce,
        "gpu_nonce": gpu_nonce,
        "placement_binding": binding,
        "gpu": {
            "count": len(claims["gpu_uuids"]),
            "identifiers": sorted(set(claims["gpu_identifiers"])),
            "profile_id": claims["profile_id"],
            "profile_contract_sha256": claims["profile_contract_sha256"],
            "shape_id": claims["shape_id"],
            "guest_pci_slots": claims["expected_guest_pci_slots"],
            "management_mode": "platform",
            "trust_mode": "td-native",
        },
        "gpu_uuids": claims["gpu_uuids"],
        "evidence": evidence,
        "nvswitch_evidence": nvswitch_evidence,
    }
