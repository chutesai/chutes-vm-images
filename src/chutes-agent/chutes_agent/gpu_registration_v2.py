"""Durable GPU Registration V2 guest client.

The client persists the exact nonce request and signed registration request
before sending them.  A lost HTTP response therefore replays the same validator
nonce/attempt instead of consuming a second nonce or regenerating evidence.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import re
import secrets
import tempfile
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import quote as urlquote

import httpx
from chutes_agent.config import AgentConfig
from chutes_agent.gpu_workload_claims import (
    LEGACY_CLAIMS_SCHEMA,
    OWNER_WORKLOAD_CLAIMS_SCHEMA,
    WORKLOAD_CLAIMS_SCHEMA,
    WORKLOAD_CLAIMS_SCHEMAS,
)
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, padding, rsa

from chutes_guest_services.providers.base import compute_cert_pubkey_hash, get_quote_provider

NONCE_SCHEMA = "chutes.gpu-registration-nonce.v2"
REQUEST_SCHEMA = "chutes.gpu-registration-request.v2"
RESPONSE_SCHEMA = "chutes.gpu-registration-response.v2"
RESPONSE_SCHEMA_V3 = "chutes.gpu-registration-response.v3"
RESPONSE_VERSION_V3 = 3
QUOTE_COMMITMENT_SCHEMA = "chutes.gpu-quote-commitment"
QUOTE_COMMITMENT_VERSION_V1 = 1
QUOTE_COMMITMENT_VERSION_V2 = 2
QUOTE_COMMITMENT_VERSION_V3 = 3
VERSION = 2
CLIENT_STATE_SCHEMA = "chutes.gpu-registration-client-state"
# Version 4 serves both flows without a discriminator: the measured claims select the flow, the
# ``reservation_id`` slot carries the lease id, and the request bindings refuse the other flow's state.
CLIENT_STATE_VERSION = 4
INITIAL_OPERATION = "initial"
REKEY_OPERATION = "rekey"
_OPERATIONS = frozenset({INITIAL_OPERATION, REKEY_OPERATION})
_NONCE_PATHS = {
    INITIAL_OPERATION: "/servers/gpu/registration/nonces",
    REKEY_OPERATION: "/servers/gpu/registration/rekey/nonces",
}
MAX_REQUEST_GENERATION = 1024
MAX_FAILURE_BACKOFF_SECONDS = 60
TERMINAL_NONCE_DETAIL = (
    "GPU registration nonce generation is terminal; advance request_generation "
    "without reusing its audit row."
)
EXPIRED_NONCE_DETAIL = "GPU registration nonce is invalid or expired."
REKEY_REQUIRED_CODE = "gpu_registration_rekey_required"
REPLAY_EXPIRED_CODE = "gpu_registration_replay_expired"
_RETRYABLE_FAILURE_CODES = frozenset({"gpu_registration_verification_failed"})
_TERMINAL_FAILURE_CODES = frozenset(
    {
        "gpu_registration_lineage_ended",
        "gpu_registration_nonce_revoked",
        "gpu_legacy_hotplug_custody_mismatch",
        "gpu_legacy_hotplug_failed",
        "gpu_registration_generation_superseded",
    }
)
_FAILURE_CODES = _RETRYABLE_FAILURE_CODES | _TERMINAL_FAILURE_CODES
# The per-workload V3 failure enum omits the two gpu_legacy_hotplug_* codes.
_FAILURE_CODES_V3 = frozenset(
    {
        "gpu_registration_verification_failed",
        "gpu_registration_lineage_ended",
        "gpu_registration_nonce_revoked",
        "gpu_registration_generation_superseded",
    }
)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_GPU_UUID_RE = re.compile(
    r"^GPU-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"
)


class GpuRegistrationV2Error(RuntimeError):
    pass


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def canonical_json_bytes(value: Any) -> bytes:
    try:
        return json.dumps(
            value,
            ensure_ascii=True,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("ascii")
    except (TypeError, ValueError, UnicodeEncodeError) as exc:
        raise GpuRegistrationV2Error(
            "GPU registration value is not canonical JSON"
        ) from exc


def _atomic_private_json(path: str, document: dict[str, Any]) -> None:
    target = os.path.abspath(path)
    directory = os.path.dirname(target)
    os.makedirs(directory, mode=0o700, exist_ok=True)
    os.chmod(directory, 0o700)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{os.path.basename(target)}.",
        dir=directory,
    )
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(canonical_json_bytes(document) + b"\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
        directory_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


def registration_client_request_id(
    reservation_id: str,
    server_id: str,
    attested_spki_sha256: str,
    request_generation: int,
) -> str:
    """Return the validator-canonical, reboot-stable nonce-request identity."""

    spki_sha256 = attested_spki_sha256.lower()
    if (
        not reservation_id
        or not server_id
        or not _is_strict_int(request_generation)
        or not 1 <= request_generation <= MAX_REQUEST_GENERATION
        or not re.fullmatch(r"[0-9a-f]{64}", spki_sha256)
    ):
        raise GpuRegistrationV2Error(
            "GPU registration nonce request identity is incomplete"
        )
    binding = {
        "schema": "chutes.gpu-registration-nonce-request-id.v1",
        "version": 1,
        "reservation_id": reservation_id,
        "server_id": server_id,
        "attested_spki_sha256": spki_sha256,
        "request_generation": request_generation,
    }
    digest = hashlib.sha256(canonical_json_bytes(binding)).hexdigest()
    return f"gpu-registration-v2-{digest}"


def _is_workload_claims(claims: Any) -> bool:
    """Schema dispatch: per-workload claims select the lease-backed flow."""

    return isinstance(claims, dict) and claims.get("schema") in WORKLOAD_CLAIMS_SCHEMAS


def _claims_lineage_id(claims: dict[str, Any]) -> Any:
    """The identity in the wire ``reservation_id`` slot: the lease id for per-workload claims (as the
    validator issues their nonces), the ``reservation_id`` for V1 claims."""

    if claims.get("schema") in WORKLOAD_CLAIMS_SCHEMAS:
        return claims["lease_id"]
    return claims["reservation_id"]


def _new_client_state(
    config: AgentConfig,
    server_id: str,
    attested_spki_sha256: str,
    request_generation: int,
    *,
    operation: str = INITIAL_OPERATION,
    retry_not_before: str | None = None,
) -> dict[str, Any]:
    claims = config.gpu_reservation_claims
    if not isinstance(claims, dict):
        raise GpuRegistrationV2Error("GPU registration has no verified claims")
    if operation not in _OPERATIONS:
        raise GpuRegistrationV2Error("GPU registration operation is invalid")
    lineage_id = _claims_lineage_id(claims)
    client_request_id = registration_client_request_id(
        lineage_id,
        server_id,
        attested_spki_sha256,
        request_generation,
    )
    state = {
        "schema": CLIENT_STATE_SCHEMA,
        "version": CLIENT_STATE_VERSION,
        "operation": operation,
        "client_request_id": client_request_id,
        "request_generation": request_generation,
        "server_id": server_id,
        "reservation_id": lineage_id,
        "claims_sha256": config.reservation_sha256,
        "stage": "nonce_request",
        "nonce_response": None,
        "request": None,
        "attempt_id": None,
        "status_url": None,
        "retry_not_before": retry_not_before,
    }
    _atomic_private_json(config.gpu_registration_attempt_path, state)
    return state


def _next_client_state(
    config: AgentConfig,
    server_id: str,
    attested_spki_sha256: str,
    state: dict[str, Any],
    *,
    operation: str | None = None,
    retry_after_seconds: int | None = None,
) -> dict[str, Any]:
    next_generation = state["request_generation"] + 1
    if next_generation > MAX_REQUEST_GENERATION:
        raise GpuRegistrationV2Error(
            "GPU registration exhausted bounded nonce request generations"
        )
    retry_not_before = None
    if retry_after_seconds is not None:
        if (
            not isinstance(retry_after_seconds, int)
            or isinstance(retry_after_seconds, bool)
            or not 1 <= retry_after_seconds <= MAX_FAILURE_BACKOFF_SECONDS
        ):
            raise GpuRegistrationV2Error("GPU registration retry delay is invalid")
        retry_not_before = (
            (datetime.now(timezone.utc) + timedelta(seconds=retry_after_seconds))
            .isoformat()
            .replace("+00:00", "Z")
        )
    return _new_client_state(
        config,
        server_id,
        attested_spki_sha256,
        next_generation,
        operation=operation or state.get("operation", INITIAL_OPERATION),
        retry_not_before=retry_not_before,
    )


def _switch_client_operation(
    config: AgentConfig,
    server_id: str,
    attested_spki_sha256: str,
    state: dict[str, Any],
    operation: str,
) -> dict[str, Any]:
    """Persist an endpoint switch without changing request identity/generation."""

    if state["stage"] != "nonce_request":
        raise GpuRegistrationV2Error(
            "GPU registration operation changed after nonce issuance"
        )
    return _new_client_state(
        config,
        server_id,
        attested_spki_sha256,
        state["request_generation"],
        operation=operation,
        retry_not_before=state["retry_not_before"],
    )


def _failure_retry_delay_seconds(request_generation: int) -> int:
    cap = min(MAX_FAILURE_BACKOFF_SECONDS, 2 ** min(request_generation, 6))
    floor = max(1, cap // 2)
    return floor + secrets.randbelow(cap - floor + 1)


async def _wait_for_retry_not_before(
    config: AgentConfig,
    state: dict[str, Any],
) -> None:
    value = state.get("retry_not_before")
    if value is None:
        return
    retry_at = _parse_timestamp(value, "retry_not_before")
    delay = max(0.0, (retry_at - datetime.now(timezone.utc)).total_seconds())
    if delay:
        await asyncio.sleep(delay)
    state["retry_not_before"] = None
    _atomic_private_json(config.gpu_registration_attempt_path, state)


def _is_cc_state_document(value: Any) -> bool:
    """The signed ``chutes.gpu-guest-cc-state`` v1 shape (the validator checks the posture)."""

    from chutes_agent.gpu_cc_state import GUEST_CC_STATE_SCHEMA, WIRE_KEYS

    return (
        isinstance(value, dict)
        and set(value) == set(WIRE_KEYS)
        and value.get("schema") == GUEST_CC_STATE_SCHEMA
        and _is_strict_int(value.get("version"))
        and value.get("version") == 1
        and isinstance(value.get("nvswitches"), list)
    )


def _validate_saved_request(
    config: AgentConfig,
    server_id: str,
    nonce_response: dict[str, Any],
    request: Any,
) -> dict[str, Any]:
    required = {
        "schema",
        "version",
        "nonce_id",
        "nonce",
        "server_id",
        "quote",
        "gpu_evidence",
        "gpu_uuids",
        "launch_reservation",
        "quote_commitment",
        "td_signature",
        # The signed guest CC state is required in every request.
        "gpu_cc_state",
    }
    optional = {"external_host", "external_ports", "endpoints"}
    commitment = request.get("quote_commitment") if isinstance(request, dict) else None
    if (
        not isinstance(request, dict)
        or not required.issubset(request)
        or not set(request).issubset(required | optional)
        or request.get("schema") != REQUEST_SCHEMA
        or not _is_strict_int(request.get("version"))
        or request.get("version") != VERSION
        or request.get("nonce_id") != nonce_response["nonce_id"]
        or request.get("nonce") != nonce_response["nonce"]
        or request.get("server_id") != server_id
        or request.get("launch_reservation") != config.launch_reservation
        or request.get("gpu_uuids") != config.assigned_gpu_uuids
        or not isinstance(request.get("quote"), str)
        or not request["quote"]
        or not isinstance(request.get("gpu_evidence"), list)
        or not request["gpu_evidence"]
        or not isinstance(request.get("td_signature"), str)
        or not request["td_signature"]
        or not _is_cc_state_document(request.get("gpu_cc_state"))
        or not isinstance(commitment, dict)
        or commitment.get("schema") != "chutes.gpu-quote-commitment"
        or not _is_strict_int(commitment.get("version"))
        or commitment.get("version") != 1
        or commitment.get("reservation_sha256") != config.reservation_sha256
        or commitment.get("claims") != config.gpu_reservation_claims
    ):
        raise GpuRegistrationV2Error(
            "durable GPU registration request is non-canonical"
        )
    return request


def build_quote_commitment(
    version: Any,
    *,
    reservation_sha256: Any,
    release_target_sha256: Any,
    launch_nonce: Any,
    attested_spki_sha256: Any,
    claims: Any,
) -> dict[str, Any]:
    """Quote commitment of ``version``: 2 binds per-workload claims, 1 binds V1 reservation claims;
    each accepts only its own claims schema."""

    if type(version) is not int or version not in (
        QUOTE_COMMITMENT_VERSION_V1,
        QUOTE_COMMITMENT_VERSION_V2,
        QUOTE_COMMITMENT_VERSION_V3,
    ):
        raise GpuRegistrationV2Error("GPU quote commitment version is unsupported")
    if any(
        not isinstance(item, str) or not item
        for item in (
            reservation_sha256,
            release_target_sha256,
            launch_nonce,
            attested_spki_sha256,
        )
    ):
        raise GpuRegistrationV2Error("GPU quote commitment identity is incomplete")
    if not isinstance(claims, dict):
        raise GpuRegistrationV2Error("GPU quote commitment claims must be an object")
    expected_schema = (
        OWNER_WORKLOAD_CLAIMS_SCHEMA
        if version == QUOTE_COMMITMENT_VERSION_V3
        else (
            WORKLOAD_CLAIMS_SCHEMA
            if version == QUOTE_COMMITMENT_VERSION_V2
            else LEGACY_CLAIMS_SCHEMA
        )
    )
    if claims.get("schema") != expected_schema:
        raise GpuRegistrationV2Error(
            "GPU quote commitment claims schema differs from its version"
        )
    if version in {QUOTE_COMMITMENT_VERSION_V2, QUOTE_COMMITMENT_VERSION_V3}:
        if (
            claims.get("release_target_sha256") != release_target_sha256
            or claims.get("launch_nonce") != launch_nonce
        ):
            raise GpuRegistrationV2Error(
                "GPU quote commitment differs from its workload claims"
            )
        if (
            hashlib.sha256(canonical_json_bytes(claims)).hexdigest()
            != reservation_sha256
        ):
            raise GpuRegistrationV2Error(
                "GPU quote commitment reservation digest is not the canonical claims"
            )
    return {
        "schema": QUOTE_COMMITMENT_SCHEMA,
        "version": version,
        "reservation_sha256": reservation_sha256,
        "release_target_sha256": release_target_sha256,
        "launch_nonce": launch_nonce,
        "attested_spki_sha256": attested_spki_sha256,
        "claims": claims,
    }


def quote_commitment_report_data(commitment: dict[str, Any]) -> str:
    """The quote report_data binding: canonical sha256 of the exact commitment."""

    return hashlib.sha256(canonical_json_bytes(commitment)).hexdigest()


def _validate_saved_workload_request(
    config: AgentConfig,
    server_id: str,
    nonce_response: dict[str, Any],
    request: Any,
) -> dict[str, Any]:
    """The V1 durable-request check, except the embedded commitment must be the exact version-2
    per-workload commitment."""

    required = {
        "schema",
        "version",
        "nonce_id",
        "nonce",
        "server_id",
        "quote",
        "gpu_evidence",
        "gpu_uuids",
        "launch_reservation",
        "quote_commitment",
        "td_signature",
        # The signed guest CC state is required in every request.
        "gpu_cc_state",
    }
    optional = {"external_host", "external_ports", "endpoints"}
    commitment = request.get("quote_commitment") if isinstance(request, dict) else None
    claims = commitment.get("claims") if isinstance(commitment, dict) else None
    # Switch evidence exactly for a protected-pcie placement, whose claims
    # carry the NVSwitch guest slots; the count is theirs.
    switch_slots = (config.gpu_reservation_claims or {}).get(
        "expected_guest_nvswitch_slots"
    ) or []
    if switch_slots:
        required = required | {"nvswitch_evidence"}
    switch_evidence = (
        request.get("nvswitch_evidence") if isinstance(request, dict) else None
    )
    if (
        switch_slots
        and (
            not isinstance(switch_evidence, list)
            or len(switch_evidence) != len(switch_slots)
            or not all(isinstance(item, dict) for item in switch_evidence)
        )
    ) or not _is_cc_state_document(
        request.get("gpu_cc_state") if isinstance(request, dict) else None
    ):
        raise GpuRegistrationV2Error(
            "durable GPU workload registration request is non-canonical"
        )
    if (
        not isinstance(request, dict)
        or not required.issubset(request)
        or not set(request).issubset(required | optional)
        or request.get("schema") != REQUEST_SCHEMA
        or not _is_strict_int(request.get("version"))
        or request.get("version") != VERSION
        or request.get("nonce_id") != nonce_response["nonce_id"]
        or request.get("nonce") != nonce_response["nonce"]
        or request.get("server_id") != server_id
        or request.get("launch_reservation") != config.launch_reservation
        or request.get("gpu_uuids") != config.assigned_gpu_uuids
        or not isinstance(request.get("quote"), str)
        or not request["quote"]
        or not isinstance(request.get("gpu_evidence"), list)
        or not request["gpu_evidence"]
        or not isinstance(request.get("td_signature"), str)
        or not request["td_signature"]
        or not isinstance(commitment, dict)
        or commitment.get("schema") != QUOTE_COMMITMENT_SCHEMA
        or not _is_strict_int(commitment.get("version"))
        or commitment.get("version")
        != (
            QUOTE_COMMITMENT_VERSION_V3
            if (config.gpu_reservation_claims or {}).get("schema")
            == OWNER_WORKLOAD_CLAIMS_SCHEMA
            else QUOTE_COMMITMENT_VERSION_V2
        )
        or commitment.get("reservation_sha256") != config.reservation_sha256
        or not isinstance(claims, dict)
        or claims.get("schema") not in WORKLOAD_CLAIMS_SCHEMAS
        or claims != config.gpu_reservation_claims
        or commitment.get("release_target_sha256")
        != claims.get("release_target_sha256")
        or commitment.get("launch_nonce") != claims.get("launch_nonce")
    ):
        raise GpuRegistrationV2Error(
            "durable GPU workload registration request is non-canonical"
        )
    return request


def _load_client_state(
    config: AgentConfig,
    server_id: str,
    attested_spki_sha256: str,
) -> dict[str, Any]:
    try:
        with open(config.gpu_registration_attempt_path, encoding="ascii") as handle:
            state = json.load(handle)
    except FileNotFoundError:
        return _new_client_state(
            config,
            server_id,
            attested_spki_sha256,
            1,
        )
    except (OSError, ValueError, UnicodeError) as exc:
        raise GpuRegistrationV2Error(
            "GPU registration client state is unreadable"
        ) from exc
    v3_fields = {
        "schema",
        "version",
        "client_request_id",
        "request_generation",
        "server_id",
        "reservation_id",
        "claims_sha256",
        "stage",
        "nonce_response",
        "request",
        "attempt_id",
        "status_url",
        "retry_not_before",
    }
    fields = v3_fields | {"operation"}
    migrated_v3 = (
        isinstance(state, dict)
        and set(state) == v3_fields
        and _is_strict_int(state.get("version"))
        and state.get("version") == 3
    )
    if migrated_v3:
        state = {
            **state,
            "version": CLIENT_STATE_VERSION,
            "operation": INITIAL_OPERATION,
        }
    claims = config.gpu_reservation_claims
    request_generation = (
        state.get("request_generation") if isinstance(state, dict) else None
    )
    expected_client_request_id = None
    if isinstance(claims, dict) and isinstance(request_generation, int):
        expected_client_request_id = registration_client_request_id(
            _claims_lineage_id(claims),
            server_id,
            attested_spki_sha256,
            request_generation,
        )
    if (
        not isinstance(state, dict)
        or set(state) != fields
        or state.get("schema") != CLIENT_STATE_SCHEMA
        or not _is_strict_int(state.get("version"))
        or state.get("version") != CLIENT_STATE_VERSION
        or state.get("operation") not in _OPERATIONS
        or state.get("server_id") != server_id
        or not isinstance(claims, dict)
        or not isinstance(request_generation, int)
        or isinstance(request_generation, bool)
        or not 1 <= request_generation <= MAX_REQUEST_GENERATION
        or state.get("client_request_id") != expected_client_request_id
        or state.get("reservation_id") != _claims_lineage_id(claims)
        or state.get("claims_sha256") != config.reservation_sha256
        or state.get("stage")
        not in {"nonce_request", "nonce_issued", "request_ready", "processing"}
    ):
        raise GpuRegistrationV2Error(
            "GPU registration client state differs from launch lineage"
        )
    validate_saved_request = (
        _validate_saved_workload_request
        if _is_workload_claims(claims)
        else _validate_saved_request
    )
    stage = state["stage"]
    nonce_response = state["nonce_response"]
    request = state["request"]
    attempt_id = state["attempt_id"]
    status_url = state["status_url"]
    retry_not_before = state["retry_not_before"]
    if retry_not_before is not None:
        _parse_timestamp(retry_not_before, "retry_not_before")
    if stage == "nonce_request":
        if any(
            item is not None
            for item in (nonce_response, request, attempt_id, status_url)
        ):
            raise GpuRegistrationV2Error(
                "GPU nonce-request state has later-stage values"
            )
        if migrated_v3:
            _atomic_private_json(config.gpu_registration_attempt_path, state)
        return state
    if retry_not_before is not None:
        raise GpuRegistrationV2Error(
            "GPU registration retry delay survived nonce issuance"
        )
    nonce_response = _parse_nonce(
        nonce_response,
        state["client_request_id"],
        request_generation,
    )
    if nonce_response["reservation_id"] != state["reservation_id"]:
        raise GpuRegistrationV2Error("durable GPU nonce names another reservation")
    claimed_attempt_id = nonce_response.get("claimed_attempt_id")
    if stage == "nonce_issued":
        if (
            claimed_attempt_id is not None
            or request is not None
            or attempt_id is not None
            or status_url is not None
        ):
            raise GpuRegistrationV2Error(
                "GPU nonce-issued state has later-stage values"
            )
        if migrated_v3:
            _atomic_private_json(config.gpu_registration_attempt_path, state)
        return state
    if stage == "request_ready":
        validate_saved_request(config, server_id, nonce_response, request)
        if (
            claimed_attempt_id is not None
            or attempt_id is not None
            or status_url is not None
        ):
            raise GpuRegistrationV2Error(
                "GPU request-ready state has an attempt identity"
            )
        if migrated_v3:
            _atomic_private_json(config.gpu_registration_attempt_path, state)
        return state
    if (
        not isinstance(attempt_id, str)
        or not attempt_id
        or status_url != f"/servers/gpu/registration/attempts/{attempt_id}"
    ):
        raise GpuRegistrationV2Error(
            "GPU processing state has invalid attempt identity"
        )
    if request is None:
        if (
            claimed_attempt_id != attempt_id
            or nonce_response.get("status_url") != status_url
        ):
            raise GpuRegistrationV2Error(
                "GPU discovered-attempt state differs from its nonce"
            )
    else:
        if claimed_attempt_id is not None:
            raise GpuRegistrationV2Error(
                "GPU submitted-attempt state has a discovered-attempt nonce"
            )
        validate_saved_request(config, server_id, nonce_response, request)
    if migrated_v3:
        _atomic_private_json(config.gpu_registration_attempt_path, state)
    return state


def clear_client_state(config: AgentConfig) -> None:
    """Remove response-loss state only after completion was persisted elsewhere."""

    path = os.path.abspath(config.gpu_registration_attempt_path)
    try:
        os.unlink(path)
    except FileNotFoundError:
        return
    directory_fd = os.open(os.path.dirname(path), os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def _parse_nonce(
    value: Any,
    client_request_id: str,
    request_generation: int,
) -> dict[str, Any]:
    base_fields = {
        "schema",
        "version",
        "client_request_id",
        "request_generation",
        "nonce_id",
        "reservation_id",
        "nonce",
        "expires_at",
    }
    claimed_fields = {"claimed_attempt_id", "status_url"}
    value_fields = set(value) if isinstance(value, dict) else set()
    has_claimed_attempt = value_fields == base_fields | claimed_fields
    if (
        not isinstance(value, dict)
        or (
            value_fields != base_fields and value_fields != base_fields | claimed_fields
        )
        or value.get("schema") != NONCE_SCHEMA
        or not _is_strict_int(value.get("version"))
        or value.get("version") != VERSION
        or value.get("client_request_id") != client_request_id
        or not _is_strict_int(value.get("request_generation"))
        or value.get("request_generation") != request_generation
        or not isinstance(value.get("nonce_id"), str)
        or not value["nonce_id"]
        or not isinstance(value.get("reservation_id"), str)
        or not value["reservation_id"]
        or not re.fullmatch(r"[0-9a-f]{64}", value.get("nonce", ""))
        or not isinstance(value.get("expires_at"), str)
        or not value["expires_at"]
        or (
            has_claimed_attempt
            and (
                not isinstance(value.get("claimed_attempt_id"), str)
                or not value["claimed_attempt_id"]
                or value.get("status_url") != "/servers/gpu/registration/attempts/"
                f"{value['claimed_attempt_id']}"
            )
        )
    ):
        raise GpuRegistrationV2Error("validator returned a non-canonical GPU V2 nonce")
    _parse_timestamp(value["expires_at"], "nonce expires_at")
    return value


def _parse_timestamp(value: Any, field: str) -> datetime:
    if not isinstance(value, str) or not value:
        raise GpuRegistrationV2Error(f"GPU registration {field} is invalid")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise GpuRegistrationV2Error(f"GPU registration {field} is invalid") from exc
    if parsed.tzinfo is None:
        raise GpuRegistrationV2Error(f"GPU registration {field} has no timezone")
    return parsed


def _validate_completed_response(value: dict[str, Any]) -> None:
    nonempty_strings = {
        "server_id",
        "owner_hotkey",
        "reservation_id",
        "allocation_group_id",
        "process_incarnation",
        "measurement_version",
        "measurement_name",
        "registration_id",
        "attestation_id",
        "runtime_session",
    }
    if (
        any(
            not isinstance(value.get(name), str) or not value[name]
            for name in nonempty_strings
        )
        or any(
            not _SHA256_RE.fullmatch(value.get(name, ""))
            for name in (
                "claims_sha256",
                "measurement_config_fingerprint",
                "trust_set_fingerprint",
            )
        )
        or not isinstance(value.get("allocation_group_generation"), int)
        or isinstance(value["allocation_group_generation"], bool)
        or value["allocation_group_generation"] < 1
        or value.get("management_mode") not in {"platform", "miner"}
        or value.get("status") != "registered"
    ):
        raise GpuRegistrationV2Error("validator returned an invalid completed response")
    gpu_uuids = value.get("gpu_uuids")
    gpu_identifiers = value.get("gpu_identifiers")
    if (
        not isinstance(gpu_uuids, list)
        or not gpu_uuids
        or gpu_uuids != sorted(set(gpu_uuids))
        or any(
            not isinstance(item, str) or not _GPU_UUID_RE.fullmatch(item)
            for item in gpu_uuids
        )
        or not isinstance(gpu_identifiers, list)
        or len(gpu_identifiers) != len(gpu_uuids)
        or any(not isinstance(item, str) or not item for item in gpu_identifiers)
    ):
        raise GpuRegistrationV2Error("validator returned an invalid completed response")
    verified_at = _parse_timestamp(value.get("verified_at"), "verified_at")
    runtime_expires_at = _parse_timestamp(
        value.get("runtime_session_expires_at"),
        "runtime_session_expires_at",
    )
    replay_until = _parse_timestamp(
        value.get("registration_replay_until"),
        "registration_replay_until",
    )
    if runtime_expires_at <= verified_at or replay_until <= verified_at:
        raise GpuRegistrationV2Error(
            "validator returned expired completed registration authority"
        )


def _validate_completed_response_v3(value: dict[str, Any]) -> None:
    nonempty_strings = {
        "server_id",
        "owner_hotkey",
        "lease_id",
        "process_incarnation",
        "measurement_version",
        "measurement_name",
        "registration_id",
        "attestation_id",
        "runtime_session",
    }
    isolation_unit_ids = value.get("isolation_unit_ids")
    if (
        any(
            not isinstance(value.get(name), str) or not value[name]
            for name in nonempty_strings
        )
        or any(
            not _SHA256_RE.fullmatch(value.get(name, ""))
            for name in (
                "claims_sha256",
                "measurement_config_fingerprint",
                "trust_set_fingerprint",
            )
        )
        or not _is_strict_int(value.get("lease_generation"))
        or value["lease_generation"] < 1
        or not isinstance(isolation_unit_ids, list)
        or not isolation_unit_ids
        or isolation_unit_ids != sorted(set(isolation_unit_ids))
        or any(
            not isinstance(item, str) or not _SHA256_RE.fullmatch(item)
            for item in isolation_unit_ids
        )
        or value.get("management_mode") != "platform"
        or value.get("status") != "registered"
    ):
        raise GpuRegistrationV2Error(
            "validator returned an invalid V3 completed response"
        )
    gpu_uuids = value.get("gpu_uuids")
    gpu_identifiers = value.get("gpu_identifiers")
    if (
        not isinstance(gpu_uuids, list)
        or not gpu_uuids
        or gpu_uuids != sorted(set(gpu_uuids))
        or any(
            not isinstance(item, str) or not _GPU_UUID_RE.fullmatch(item)
            for item in gpu_uuids
        )
        or not isinstance(gpu_identifiers, list)
        or len(gpu_identifiers) != len(gpu_uuids)
        or any(not isinstance(item, str) or not item for item in gpu_identifiers)
    ):
        raise GpuRegistrationV2Error(
            "validator returned an invalid V3 completed response"
        )
    verified_at = _parse_timestamp(value.get("verified_at"), "verified_at")
    runtime_expires_at = _parse_timestamp(
        value.get("runtime_session_expires_at"),
        "runtime_session_expires_at",
    )
    replay_until = _parse_timestamp(
        value.get("registration_replay_until"),
        "registration_replay_until",
    )
    if runtime_expires_at <= verified_at or replay_until <= verified_at:
        raise GpuRegistrationV2Error(
            "validator returned expired completed registration authority"
        )


_COMMON_RESPONSE_FIELDS = frozenset(
    {"schema", "version", "attempt_id", "state", "status_url"}
)
_PROCESSING_RESPONSE_FIELDS = _COMMON_RESPONSE_FIELDS | {"retry_after_seconds"}
_FAILED_RESPONSE_FIELDS = _COMMON_RESPONSE_FIELDS | {
    "failure_code",
    "failure_detail",
}
_COMPLETED_RESPONSE_FIELDS = _COMMON_RESPONSE_FIELDS | {
    "server_id",
    "owner_hotkey",
    "reservation_id",
    "claims_sha256",
    "allocation_group_id",
    "allocation_group_generation",
    "process_incarnation",
    "gpu_uuids",
    "gpu_identifiers",
    "management_mode",
    "measurement_version",
    "measurement_name",
    "measurement_config_fingerprint",
    "trust_set_fingerprint",
    "registration_id",
    "attestation_id",
    "verified_at",
    "runtime_session",
    "runtime_session_expires_at",
    "status",
    "registration_replay_until",
}
# Per-workload V3 responses carry the lease lineage and none of the allocation-group fields.
_PROCESSING_RESPONSE_FIELDS_V3 = _COMMON_RESPONSE_FIELDS | {"retry_after_seconds"}
_FAILED_RESPONSE_FIELDS_V3 = _COMMON_RESPONSE_FIELDS | {
    "failure_code",
    "failure_detail",
}
_COMPLETED_RESPONSE_FIELDS_V3 = _COMMON_RESPONSE_FIELDS | {
    "server_id",
    "owner_hotkey",
    "lease_id",
    "lease_generation",
    "isolation_unit_ids",
    "claims_sha256",
    "process_incarnation",
    "gpu_uuids",
    "gpu_identifiers",
    "management_mode",
    "measurement_version",
    "measurement_name",
    "measurement_config_fingerprint",
    "trust_set_fingerprint",
    "registration_id",
    "attestation_id",
    "verified_at",
    "runtime_session",
    "runtime_session_expires_at",
    "status",
    "registration_replay_until",
}


def parse_response(value: Any) -> dict[str, Any]:
    """Validate known V2 fields and return their stable projection.

    Additive response fields are ignored, so the validator can add fields to V2.
    Unknown versions/states and any missing or malformed known field fail closed.
    """

    if (
        not isinstance(value, dict)
        or value.get("schema") != RESPONSE_SCHEMA
        or not _is_strict_int(value.get("version"))
        or value.get("version") != VERSION
        or not isinstance(value.get("attempt_id"), str)
        or not value["attempt_id"]
        or not isinstance(value.get("status_url"), str)
        or value["status_url"]
        != f"/servers/gpu/registration/attempts/{value['attempt_id']}"
    ):
        raise GpuRegistrationV2Error(
            "validator returned a non-canonical GPU V2 response"
        )
    state = value.get("state")
    if state == "processing":
        if (
            not _PROCESSING_RESPONSE_FIELDS.issubset(value)
            or not isinstance(value.get("retry_after_seconds"), int)
            or isinstance(value["retry_after_seconds"], bool)
            or not 1 <= value["retry_after_seconds"] <= 300
        ):
            raise GpuRegistrationV2Error(
                "validator returned an invalid processing response"
            )
        known_fields = _PROCESSING_RESPONSE_FIELDS
    elif state == "failed":
        if (
            not _FAILED_RESPONSE_FIELDS.issubset(value)
            or not isinstance(value.get("failure_code"), str)
            or value["failure_code"] not in _FAILURE_CODES
            or not isinstance(value.get("failure_detail"), str)
            or not value["failure_detail"]
        ):
            raise GpuRegistrationV2Error(
                "validator returned an invalid failed response"
            )
        known_fields = _FAILED_RESPONSE_FIELDS
    elif state == "completed":
        if not _COMPLETED_RESPONSE_FIELDS.issubset(value):
            raise GpuRegistrationV2Error(
                "validator returned an invalid completed response"
            )
        _validate_completed_response(value)
        known_fields = _COMPLETED_RESPONSE_FIELDS
    else:
        raise GpuRegistrationV2Error(
            "validator returned an unknown GPU registration state"
        )
    return {name: value[name] for name in sorted(known_fields)}


def parse_response_v3(value: Any) -> dict[str, Any]:
    """Validate a per-workload V3 response. Unlike V2, only the exact key set is accepted, so
    allocation-group fields fail closed; V2 and unknown versions or states are refused."""

    if (
        not isinstance(value, dict)
        or value.get("schema") != RESPONSE_SCHEMA_V3
        or not _is_strict_int(value.get("version"))
        or value.get("version") != RESPONSE_VERSION_V3
        or not isinstance(value.get("attempt_id"), str)
        or not value["attempt_id"]
        or not isinstance(value.get("status_url"), str)
        or value["status_url"]
        != f"/servers/gpu/registration/attempts/{value['attempt_id']}"
    ):
        raise GpuRegistrationV2Error(
            "validator returned a non-canonical GPU V3 response"
        )
    state = value.get("state")
    if state == "processing":
        if (
            set(value) != _PROCESSING_RESPONSE_FIELDS_V3
            or not _is_strict_int(value.get("retry_after_seconds"))
            or not 1 <= value["retry_after_seconds"] <= 300
        ):
            raise GpuRegistrationV2Error(
                "validator returned an invalid V3 processing response"
            )
        known_fields = _PROCESSING_RESPONSE_FIELDS_V3
    elif state == "failed":
        if (
            set(value) != _FAILED_RESPONSE_FIELDS_V3
            or value.get("failure_code") not in _FAILURE_CODES_V3
            or not isinstance(value.get("failure_detail"), str)
            or not value["failure_detail"]
        ):
            raise GpuRegistrationV2Error(
                "validator returned an invalid V3 failed response"
            )
        known_fields = _FAILED_RESPONSE_FIELDS_V3
    elif state == "completed":
        if set(value) != _COMPLETED_RESPONSE_FIELDS_V3:
            raise GpuRegistrationV2Error(
                "validator returned an invalid V3 completed response"
            )
        _validate_completed_response_v3(value)
        known_fields = _COMPLETED_RESPONSE_FIELDS_V3
    else:
        raise GpuRegistrationV2Error(
            "validator returned an unknown GPU registration state"
        )
    return {name: value[name] for name in sorted(known_fields)}


def _validate_completed_lineage(
    config: AgentConfig,
    server_id: str,
    response: dict[str, Any],
) -> dict[str, Any]:
    claims = config.gpu_reservation_claims
    if not isinstance(claims, dict):
        raise GpuRegistrationV2Error("completed GPU registration has no launch lineage")
    expected = {
        "server_id": server_id,
        "owner_hotkey": claims.get("owner_hotkey"),
        "reservation_id": claims.get("reservation_id"),
        "claims_sha256": config.reservation_sha256,
        "allocation_group_id": claims.get("allocation_group_id"),
        "allocation_group_generation": claims.get("allocation_group_generation"),
        "process_incarnation": claims.get("process_incarnation"),
        "gpu_uuids": config.assigned_gpu_uuids,
        "gpu_identifiers": config.assigned_gpu_identifiers,
        "management_mode": claims.get("management_mode"),
    }
    if any(response.get(name) != value for name, value in expected.items()):
        raise GpuRegistrationV2Error(
            "completed GPU registration differs from exact launch lineage"
        )
    return response


def _validate_completed_workload_lineage(
    config: AgentConfig,
    server_id: str,
    response: dict[str, Any],
) -> dict[str, Any]:
    """The per-workload sibling of :func:`_validate_completed_lineage`: a completed V3 response must
    carry the configured claims' exact lease lineage."""

    claims = config.gpu_reservation_claims
    if not isinstance(claims, dict):
        raise GpuRegistrationV2Error("completed GPU registration has no launch lineage")
    expected = {
        "server_id": server_id,
        "lease_id": claims.get("lease_id"),
        "lease_generation": claims.get("lease_generation"),
        "isolation_unit_ids": claims.get("isolation_unit_ids"),
        "claims_sha256": config.reservation_sha256,
        "process_incarnation": claims.get("process_incarnation"),
        "gpu_uuids": config.assigned_gpu_uuids,
        "gpu_identifiers": config.assigned_gpu_identifiers,
        "management_mode": claims.get("management_mode"),
    }
    if any(response.get(name) != value for name, value in expected.items()):
        raise GpuRegistrationV2Error(
            "completed GPU registration differs from exact lease lineage"
        )
    return response


def _sign(config: AgentConfig, unsigned: dict[str, Any]) -> str:
    with open(config.key_path, "rb") as private_key_file:
        private_key = serialization.load_pem_private_key(
            private_key_file.read(), password=None
        )
    signing_bytes = canonical_json_bytes(unsigned)
    if isinstance(private_key, rsa.RSAPrivateKey):
        raw_signature = private_key.sign(
            signing_bytes,
            padding.PKCS1v15(),
            hashes.SHA256(),
        )
    elif isinstance(private_key, ec.EllipticCurvePrivateKey):
        raw_signature = private_key.sign(
            signing_bytes,
            ec.ECDSA(hashes.SHA256()),
        )
    else:
        raise GpuRegistrationV2Error("unsupported attested serving private key type")
    return base64.b64encode(raw_signature).decode("ascii")


def _is_terminal_nonce_generation(response: httpx.Response) -> bool:
    if response.status_code != 409:
        return False
    try:
        document = response.json()
    except (TypeError, ValueError):
        return False
    return document == {"detail": TERMINAL_NONCE_DETAIL}


def _is_expired_unclaimed_nonce(response: httpx.Response) -> bool:
    if response.status_code != 401:
        return False
    try:
        document = response.json()
    except (TypeError, ValueError):
        return False
    return document == {"detail": EXPIRED_NONCE_DETAIL}


def _structured_error_code(response: httpx.Response) -> str | None:
    try:
        document = response.json()
    except (TypeError, ValueError):
        return None
    if (
        not isinstance(document, dict)
        or set(document) != {"detail"}
        or not isinstance(document["detail"], dict)
        or set(document["detail"]) != {"code"}
        or not isinstance(document["detail"]["code"], str)
    ):
        return None
    return document["detail"]["code"]


def _processing_retry_seconds(
    response: httpx.Response,
    result: dict[str, Any],
) -> int:
    delay = result["retry_after_seconds"]
    headers = getattr(response, "headers", None)
    header = headers.get("Retry-After") if headers is not None else None
    if header is None:
        return delay
    if not isinstance(header, str) or not header.isascii() or not header.isdigit():
        raise GpuRegistrationV2Error("GPU registration Retry-After is invalid")
    header_delay = int(header)
    if not 1 <= header_delay <= 300:
        raise GpuRegistrationV2Error("GPU registration Retry-After is invalid")
    return max(delay, header_delay)


async def _required_cc_state(config: AgentConfig):
    """``gpu_cc_state.require_measured_cc_state`` off the event loop, as a registration error."""

    from chutes_agent.gpu_cc_state import GpuCcStateError, require_measured_cc_state

    try:
        return await asyncio.to_thread(require_measured_cc_state, config)
    except GpuCcStateError as exc:
        raise GpuRegistrationV2Error(
            f"GPU confidential-compute state deviates from the measured posture: {exc}"
        ) from exc


async def set_gpus_ready_after_registration() -> None:
    """Mark the GPUs ready for client requests, only after a completed, validated registration (or
    a same-boot recovery's re-attestation). Any failure raises: a GPU not marked ready must not serve."""

    from chutes_agent.gpu_cc_state import GpuCcStateError, set_gpus_ready_state

    try:
        await asyncio.to_thread(set_gpus_ready_state)
    except GpuCcStateError as exc:
        raise GpuRegistrationV2Error(
            f"the GPUs ready state could not be set: {exc}"
        ) from exc


async def register_gpu_v2(
    config: AgentConfig,
    server_id: str,
    *,
    tee_type: str = "tdx",
) -> dict[str, Any]:
    """Complete one durable V2 attempt, polling the same attempt on response loss. Per-workload claims
    use the version-2 commitment and V3 responses; V1 claims use version 1 and V2 responses."""

    # Import after registration.py is initialized; this keeps CPU registration
    # independent and avoids duplicating the measured evidence implementation.
    from chutes_agent.gpu_cc_state import wire_document

    if tee_type not in {"tdx", "sev-snp"}:
        raise GpuRegistrationV2Error(f"unsupported GPU registration TEE {tee_type!r}")
    from chutes_agent.registration import (
        _actual_gpu_inventory,
        _actual_gpu_uuids,
        _build_verify,
        _gpu_evidence,
        _gpu_fabric_evidence,
        _read_file,
        reservation_bound_attestation_nonce,
    )

    if not config.api_url:
        raise GpuRegistrationV2Error(
            "CHUTES_API_URL is required for GPU self-registration"
        )
    # A CC-state deviation raises before any request, so it consumes no nonce generation.
    await _required_cc_state(config)
    workload = _is_workload_claims(config.gpu_reservation_claims)
    parse_flow_response = parse_response_v3 if workload else parse_response
    cert_hash = compute_cert_pubkey_hash(config.cert_path).lower()
    state = _load_client_state(config, server_id, cert_hash)
    headers: dict[str, str] = {}
    if config.send_client_cert_header:
        headers["X-Client-Cert"] = urlquote(_read_file(config.cert_path))
    async with httpx.AsyncClient(
        base_url=config.api_url,
        verify=_build_verify(config),
        timeout=60.0,
    ) as client:
        while True:
            await _wait_for_retry_not_before(config, state)
            nonce_response = state.get("nonce_response")
            if nonce_response is None:
                nonce_request = {
                    "schema": NONCE_SCHEMA,
                    "version": VERSION,
                    "client_request_id": state["client_request_id"],
                    "request_generation": state["request_generation"],
                    "launch_reservation": config.launch_reservation,
                    "claims_sha256": config.reservation_sha256,
                    "server_id": server_id,
                }
                response = await client.post(
                    _NONCE_PATHS[state["operation"]],
                    json=nonce_request,
                    headers=headers,
                )
                if _is_terminal_nonce_generation(response):
                    state = _next_client_state(
                        config,
                        server_id,
                        cert_hash,
                        state,
                    )
                    continue
                if response.status_code == 410:
                    code = _structured_error_code(response)
                    # A per-workload guest lives as long as its workload, so a rekey demand fails closed.
                    if (
                        code == REKEY_REQUIRED_CODE
                        and not workload
                        and state["operation"] == INITIAL_OPERATION
                    ):
                        state = _switch_client_operation(
                            config,
                            server_id,
                            cert_hash,
                            state,
                            REKEY_OPERATION,
                        )
                        continue
                    raise GpuRegistrationV2Error(
                        "validator returned an unknown GPU V2 nonce 410"
                    )
                response.raise_for_status()
                nonce_response = _parse_nonce(
                    response.json(),
                    state["client_request_id"],
                    state["request_generation"],
                )
                if nonce_response["reservation_id"] != state["reservation_id"]:
                    raise GpuRegistrationV2Error(
                        "GPU V2 nonce names another reservation"
                    )
                state["nonce_response"] = nonce_response
                if nonce_response.get("claimed_attempt_id") is None:
                    state["stage"] = "nonce_issued"
                else:
                    state["attempt_id"] = nonce_response["claimed_attempt_id"]
                    state["status_url"] = nonce_response["status_url"]
                    state["stage"] = "processing"
                _atomic_private_json(config.gpu_registration_attempt_path, state)
            else:
                nonce_response = _parse_nonce(
                    nonce_response,
                    state["client_request_id"],
                    state["request_generation"],
                )

            request = state.get("request")
            if request is None and state.get("attempt_id") is None:
                quote_commitment = build_quote_commitment(
                    (
                        QUOTE_COMMITMENT_VERSION_V3
                        if (config.gpu_reservation_claims or {}).get("schema")
                        == OWNER_WORKLOAD_CLAIMS_SCHEMA
                        else (
                            QUOTE_COMMITMENT_VERSION_V2
                            if workload
                            else QUOTE_COMMITMENT_VERSION_V1
                        )
                    ),
                    reservation_sha256=config.reservation_sha256,
                    release_target_sha256=config.release_target_sha256,
                    launch_nonce=config.launch_nonce,
                    attested_spki_sha256=cert_hash,
                    claims=config.gpu_reservation_claims,
                )
                quote_nonce = reservation_bound_attestation_nonce(
                    nonce_response["nonce"], quote_commitment
                )
                # On SEV-SNP the configfs-TSM report goes into the same ``quote`` field.
                quote_bytes = await get_quote_provider(tee_type).get_quote(
                    quote_nonce,
                    cert_path=config.cert_path,
                )
                actual_gpu_uuids = await asyncio.to_thread(_actual_gpu_uuids)
                if actual_gpu_uuids != config.assigned_gpu_uuids:
                    raise GpuRegistrationV2Error(
                        "in-guest GPU UUID inventory differs from the reservation"
                    )
                if workload:
                    # A second positional check after the boot gate's: each guest slot must carry the
                    # UUID the signed claims pair with it.
                    from chutes_agent.gpu_workload_claims import (
                        expected_guest_device_view,
                    )

                    try:
                        expected_view = expected_guest_device_view(
                            config.gpu_reservation_claims or {}
                        )
                    except ValueError as exc:
                        raise GpuRegistrationV2Error(
                            f"workload claims guest slot plan is invalid: {exc}"
                        ) from exc
                    actual_inventory = await asyncio.to_thread(_actual_gpu_inventory)
                    if actual_inventory != [
                        (item["guest_pci_slot"], item["gpu_uuid"])
                        for item in expected_view
                    ]:
                        raise GpuRegistrationV2Error(
                            "in-guest GPU guest-slot/UUID inventory differs "
                            "from the workload claims"
                        )
                # Re-read the CC state before every evidence collection; it is signed into the request.
                measured = await _required_cc_state(config)
                nvswitch_evidence = None
                if measured.multi_gpu_mode == "protected-pcie":
                    # GPUs and switches from ONE fabric run under the quote nonce.
                    gpu_evidence, nvswitch_evidence = await _gpu_fabric_evidence(
                        server_id,
                        quote_nonce,
                        actual_gpu_uuids,
                        measured.nvswitch_count,
                    )
                else:
                    gpu_evidence = await _gpu_evidence(
                        server_id,
                        quote_nonce,
                        actual_gpu_uuids,
                    )
                unsigned: dict[str, Any] = {
                    "schema": REQUEST_SCHEMA,
                    "version": VERSION,
                    "nonce_id": nonce_response["nonce_id"],
                    "nonce": nonce_response["nonce"],
                    "server_id": server_id,
                    "quote": base64.b64encode(quote_bytes).decode("ascii"),
                    "gpu_evidence": gpu_evidence,
                    "gpu_uuids": actual_gpu_uuids,
                    "launch_reservation": config.launch_reservation,
                    "quote_commitment": quote_commitment,
                    "gpu_cc_state": wire_document(measured.state),
                }
                if nvswitch_evidence is not None:
                    unsigned["nvswitch_evidence"] = nvswitch_evidence
                if config.external_host:
                    unsigned["external_host"] = config.external_host
                if config.external_ports:
                    unsigned["external_ports"] = config.external_ports
                if config.tee_endpoints:
                    unsigned["endpoints"] = config.tee_endpoints
                request = {**unsigned, "td_signature": _sign(config, unsigned)}
                state["request"] = request
                state["stage"] = "request_ready"
                _atomic_private_json(config.gpu_registration_attempt_path, state)

            while True:
                if state.get("attempt_id") and state.get("status_url"):
                    response = await client.get(state["status_url"], headers=headers)
                else:
                    response = await client.post(
                        "/servers/gpu/registration/attempts",
                        json=request,
                        headers=headers,
                    )
                if state.get("attempt_id") is None and _is_expired_unclaimed_nonce(
                    response
                ):
                    state = _next_client_state(
                        config,
                        server_id,
                        cert_hash,
                        state,
                    )
                    break
                if response.status_code == 410:
                    code = _structured_error_code(response)
                    if code == REPLAY_EXPIRED_CODE:
                        state = _next_client_state(
                            config,
                            server_id,
                            cert_hash,
                            state,
                            operation=INITIAL_OPERATION,
                        )
                        break
                    raise GpuRegistrationV2Error(
                        "validator returned an unknown GPU V2 attempt 410"
                    )
                if response.status_code == 409:
                    raise GpuRegistrationV2Error(
                        "validator rejected conflicting GPU V2 registration"
                    )
                response.raise_for_status()
                result = parse_flow_response(response.json())
                if result["attempt_id"] != (
                    state.get("attempt_id") or result["attempt_id"]
                ):
                    raise GpuRegistrationV2Error(
                        "GPU V2 status response changed attempt identity"
                    )
                if result["state"] == "failed":
                    # The V3 parser already limited the code to _FAILURE_CODES_V3.
                    failure_code = result["failure_code"]
                    if failure_code in _TERMINAL_FAILURE_CODES:
                        raise GpuRegistrationV2Error(
                            "validator terminally failed GPU V2 registration: "
                            f"{failure_code}"
                        )
                    if failure_code not in _RETRYABLE_FAILURE_CODES:
                        raise GpuRegistrationV2Error(
                            "validator returned an unknown GPU V2 failure code"
                        )
                    state = _next_client_state(
                        config,
                        server_id,
                        cert_hash,
                        state,
                        retry_after_seconds=_failure_retry_delay_seconds(
                            state["request_generation"]
                        ),
                    )
                    break
                state["attempt_id"] = result["attempt_id"]
                state["status_url"] = result["status_url"]
                if result["state"] == "processing":
                    state["stage"] = "processing"
                    _atomic_private_json(
                        config.gpu_registration_attempt_path,
                        state,
                    )
                    await asyncio.sleep(_processing_retry_seconds(response, result))
                    continue
                if workload:
                    _validate_completed_workload_lineage(config, server_id, result)
                else:
                    _validate_completed_lineage(config, server_id, result)
                # GPUs accept requests only now, before the caller persists the response or notifies
                # systemd; a failure raises and the unit powers the guest off.
                await set_gpus_ready_after_registration()
                config.launch_reservation = None
                return result
