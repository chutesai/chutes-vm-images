"""Shared reservation-consuming GPU registrar for platform and miner modes."""

from __future__ import annotations

import asyncio
import json
import os
import stat
import subprocess  # nosec B404
import tempfile
import time
from pathlib import Path
from typing import Any

import httpx
from chutes_agent.config import AgentConfig
from chutes_agent.identity import resolve_server_id, resolve_socket_url
from chutes_agent.measured_validator import require_measured_validator
from chutes_agent.registration import (
    GPU_RUNTIME_SESSION_VERSION_V1,
    gpu_runtime_session_purposes,
    refresh_gpu_runtime_session,
    register_once,
    runtime_reattest_once,
)
from chutes_agent.service import _require_pinned_validator
from loguru import logger


class GpuRegistrarError(RuntimeError):
    pass


GPU_CREDENTIAL_GID = 2000
_PUBLIC_REGISTRATION_FIELDS = {
    "schema",
    "version",
    "attempt_id",
    "state",
    "status_url",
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
    "status",
    "registration_replay_until",
}
# The completed V3 key set minus the two runtime-session credentials: the persisted public document
# never carries a credential.
_PUBLIC_WORKLOAD_REGISTRATION_FIELDS = {
    "schema",
    "version",
    "attempt_id",
    "state",
    "status_url",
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
    "status",
    "registration_replay_until",
}


def require_single_validator(config: AgentConfig, socket_url: str | None) -> None:
    if (
        config.api_url != config.measured_validator_api_url
        or socket_url != config.measured_validator_socket_url
        or not config.validator_ss58
        or not config.validator_registry
    ):
        raise GpuRegistrarError(
            "runtime validator endpoints differ from the measured single-validator identity"
        )


def _atomic_write(
    path: Path,
    payload: bytes,
    mode: int,
    *,
    credential_group: bool = False,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        os.fchmod(descriptor, mode)
        if credential_group:
            os.fchown(descriptor, -1, GPU_CREDENTIAL_GID)
            temporary_stat = os.fstat(descriptor)
            if (
                stat.S_IMODE(temporary_stat.st_mode) != mode
                or temporary_stat.st_gid != GPU_CREDENTIAL_GID
            ):
                raise GpuRegistrarError(
                    "private GPU credential ownership or mode is invalid"
                )
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        if credential_group:
            persisted_stat = path.lstat()
            if (
                not stat.S_ISREG(persisted_stat.st_mode)
                or stat.S_IMODE(persisted_stat.st_mode) != mode
                or persisted_stat.st_gid != GPU_CREDENTIAL_GID
            ):
                raise GpuRegistrarError(
                    "persisted private GPU credential ownership or mode is invalid"
                )
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


def _prepare_credential_directory(path: Path) -> None:
    """Create a directory readable only by root and the measured tdx group."""

    path.mkdir(parents=True, exist_ok=True, mode=0o750)
    if path.is_symlink():
        raise GpuRegistrarError("private GPU credential directory is a symlink")
    os.chown(path, -1, GPU_CREDENTIAL_GID)
    # This exact directory mode is the credential-reader trust boundary.
    os.chmod(path, 0o750)  # nosec B103
    directory_stat = path.lstat()
    if (
        not stat.S_ISDIR(directory_stat.st_mode)
        or stat.S_IMODE(directory_stat.st_mode) != 0o750
        or directory_stat.st_gid != GPU_CREDENTIAL_GID
    ):
        raise GpuRegistrarError(
            "private GPU credential directory ownership or mode is invalid"
        )


def _persist_registry_tls(config: AgentConfig) -> None:
    directory = Path(config.gpu_registry_tls_dir)
    _prepare_credential_directory(directory)
    for source_name, destination_name in (
        (config.cert_path, "server.crt"),
        (config.key_path, "server.key"),
    ):
        source = Path(source_name)
        if not source.is_file() or source.is_symlink():
            raise GpuRegistrarError("attested registry TLS source is invalid")
        destination = directory / destination_name
        _atomic_write(
            destination,
            source.read_bytes(),
            0o440,
            credential_group=True,
        )


def _session_environment(
    config: AgentConfig,
    registration: dict[str, Any],
) -> bytes:
    if registration.get("management_mode") != "miner":
        return b""
    required = {
        "owner_hotkey",
        "runtime_session",
        "runtime_session_expires_at",
    }
    if any(
        not isinstance(registration.get(key), str) or not registration[key]
        for key in required
    ):
        raise GpuRegistrarError("miner registration returned no scoped runtime session")
    values = {
        "CHUTES_ATTESTED_SESSION": registration["runtime_session"],
        "CHUTES_GPU_SERVER_ID": registration["server_id"],
        "CHUTES_VALIDATORS_FILE": config.gpu_runtime_session_json_path,
        "MINER_OWNER_SS58": registration["owner_hotkey"],
    }
    return "".join(f"{key}={values[key]}\n" for key in sorted(values)).encode("ascii")


def _session_document(
    config: AgentConfig,
    registration: dict[str, Any],
    *,
    session_version: int = GPU_RUNTIME_SESSION_VERSION_V1,
) -> bytes:
    socket_url = resolve_socket_url(config)
    if (
        not config.api_url
        or not socket_url
        or not config.validator_ss58
        or not config.validator_registry
    ):
        raise GpuRegistrarError("measured single-validator identity is incomplete")
    document = {
        "schema": "chutes.gpu-miner-session",
        "version": session_version,
        "server_id": registration["server_id"],
        "owner_hotkey": registration["owner_hotkey"],
        "gpu_uuids": registration["gpu_uuids"],
        "gpu_identifiers": registration["gpu_identifiers"],
        "runtime_session": registration["runtime_session"],
        "runtime_session_expires_at": registration["runtime_session_expires_at"],
        "allowed_purposes": gpu_runtime_session_purposes(
            registration["management_mode"],
            session_version,
        ),
        "validator": {
            "hotkey": config.validator_ss58,
            "registry": config.validator_registry,
            "api": config.api_url,
            "socket": socket_url,
        },
    }
    return (
        json.dumps(
            document,
            ensure_ascii=True,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("ascii")
        + b"\n"
    )


def load_persisted_registration(
    config: AgentConfig,
    server_id: str,
) -> dict[str, Any] | None:
    """Load exact same-boot authority without replaying launch registration."""

    path = Path(config.gpu_registration_state_path)
    if path.is_symlink():
        raise GpuRegistrarError("persisted GPU registration state is a symlink")
    try:
        document = json.loads(path.read_text(encoding="ascii"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError, UnicodeError) as exc:
        raise GpuRegistrarError(
            "persisted GPU registration state is unreadable"
        ) from exc
    session_path = Path(config.gpu_runtime_session_json_path)
    if session_path.is_symlink():
        raise GpuRegistrarError("persisted GPU runtime session is a symlink")
    try:
        session = json.loads(session_path.read_text(encoding="ascii"))
    except (OSError, ValueError, UnicodeError) as exc:
        raise GpuRegistrarError(
            "persisted GPU registration has no readable private runtime session"
        ) from exc
    session_version = session.get("version") if isinstance(session, dict) else None
    management_mode = (
        document.get("management_mode") if isinstance(document, dict) else None
    )
    expected_purposes = None
    if isinstance(management_mode, str) and type(session_version) is int:
        try:
            expected_purposes = gpu_runtime_session_purposes(
                management_mode,
                session_version,
            )
        except ValueError:
            pass
    # The exact key set selects the lineage; a mix fails closed.
    document_fields = set(document) if isinstance(document, dict) else None
    workload: bool | None = None
    if document_fields == _PUBLIC_REGISTRATION_FIELDS:
        workload = False
    elif document_fields == _PUBLIC_WORKLOAD_REGISTRATION_FIELDS:
        workload = True
    if (
        not isinstance(document, dict)
        or workload is None
        or not isinstance(session, dict)
        or set(session)
        != {
            "schema",
            "version",
            "server_id",
            "owner_hotkey",
            "gpu_uuids",
            "gpu_identifiers",
            "runtime_session",
            "runtime_session_expires_at",
            "allowed_purposes",
            "validator",
        }
        or session.get("schema") != "chutes.gpu-miner-session"
        or type(session_version) is not int
        or session.get("server_id") != document.get("server_id")
        or session.get("owner_hotkey") != document.get("owner_hotkey")
        or session.get("gpu_uuids") != document.get("gpu_uuids")
        or session.get("gpu_identifiers") != document.get("gpu_identifiers")
        or expected_purposes is None
        or session.get("allowed_purposes") != expected_purposes
        or session.get("validator")
        != {
            "hotkey": config.validator_ss58,
            "registry": config.validator_registry,
            "api": config.api_url,
            "socket": resolve_socket_url(config),
        }
    ):
        raise GpuRegistrarError(
            "persisted public registration and private runtime session differ"
        )

    from chutes_agent.gpu_registration_v2 import (
        GpuRegistrationV2Error,
        _validate_completed_lineage,
        _validate_completed_workload_lineage,
        parse_response,
        parse_response_v3,
    )

    parse = parse_response_v3 if workload else parse_response
    validate_lineage = (
        _validate_completed_workload_lineage
        if workload
        else _validate_completed_lineage
    )
    try:
        registration = parse(
            {
                **document,
                "runtime_session": session.get("runtime_session"),
                "runtime_session_expires_at": session.get("runtime_session_expires_at"),
            }
        )
        return validate_lineage(config, server_id, registration)
    except GpuRegistrationV2Error as exc:
        raise GpuRegistrarError(
            "persisted GPU registration differs from the exact launch lineage"
        ) from exc


def _apply_runtime_session(
    registration: dict[str, Any],
    session: dict[str, Any],
) -> dict[str, Any]:
    if session.get("owner_hotkey") != registration.get("owner_hotkey"):
        raise GpuRegistrarError("GPU runtime session changed registration ownership")
    session_version = session.get(
        "session_version",
        GPU_RUNTIME_SESSION_VERSION_V1,
    )
    management_mode = registration.get("management_mode")
    if not isinstance(management_mode, str) or type(session_version) is not int:
        raise GpuRegistrarError("GPU runtime session version is unsupported")
    try:
        expected_purposes = gpu_runtime_session_purposes(
            management_mode,
            session_version,
        )
    except ValueError as exc:
        raise GpuRegistrarError("GPU runtime session version is unsupported") from exc
    if session.get("allowed_purposes") != expected_purposes:
        raise GpuRegistrarError("GPU runtime session purposes changed contract version")
    return {
        **registration,
        "runtime_session": session["runtime_session"],
        "runtime_session_expires_at": session["runtime_session_expires_at"],
        "_runtime_session_version": session_version,
    }


def persist_registration(
    config: AgentConfig,
    registration: dict[str, Any],
) -> None:
    from chutes_agent.gpu_registration_v2 import (
        RESPONSE_SCHEMA,
        RESPONSE_SCHEMA_V3,
        GpuRegistrationV2Error,
        parse_response,
        parse_response_v3,
    )

    session_version = registration.get(
        "_runtime_session_version",
        GPU_RUNTIME_SESSION_VERSION_V1,
    )
    registration = {
        key: value
        for key, value in registration.items()
        if key != "_runtime_session_version"
    }
    # The response schema selects the parser; any other fails before a credential is written.
    if registration.get("schema") == RESPONSE_SCHEMA:
        parse = parse_response
        public_fields = _PUBLIC_REGISTRATION_FIELDS
    elif registration.get("schema") == RESPONSE_SCHEMA_V3:
        parse = parse_response_v3
        public_fields = _PUBLIC_WORKLOAD_REGISTRATION_FIELDS
    else:
        raise GpuRegistrarError("validator returned a non-canonical GPU registration")
    try:
        registration = parse(registration)
    except GpuRegistrationV2Error as exc:
        raise GpuRegistrarError(
            "validator returned a non-canonical GPU registration"
        ) from exc
    if registration.get("state") != "completed":
        raise GpuRegistrarError("validator returned a non-canonical GPU registration")
    public_registration = {name: registration[name] for name in sorted(public_fields)}
    session_json_path = Path(config.gpu_runtime_session_json_path)
    _prepare_credential_directory(session_json_path.parent)
    _atomic_write(
        session_json_path,
        _session_document(
            config,
            registration,
            session_version=session_version,
        ),
        0o640,
        credential_group=True,
    )
    if registration["management_mode"] == "miner":
        _persist_registry_tls(config)
        session_env_path = Path(config.gpu_runtime_session_env_path)
        if session_env_path.parent != session_json_path.parent:
            _prepare_credential_directory(session_env_path.parent)
        _atomic_write(
            session_env_path,
            _session_environment(config, registration),
            0o640,
            credential_group=True,
        )
    # The public document is the commit marker: publish it only after every credential is durable.
    _atomic_write(
        Path(config.gpu_registration_state_path),
        json.dumps(
            public_registration,
            ensure_ascii=True,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("ascii")
        + b"\n",
        0o644,
    )


# Answers that carry no verdict on this guest (the validator's GPU verifier was unreachable). Every
# other status, every 4xx above all, is a verdict and stays fatal.
RUNTIME_NO_VERDICT_STATUSES = frozenset({502, 503, 504})
RUNTIME_OUTAGE_BACKOFF_SECONDS = (30.0, 60.0)


def _monotonic() -> float:
    return time.monotonic()


async def _outage_backoff_sleep(delay: float) -> None:
    await asyncio.sleep(delay)


def runtime_refresh_is_no_verdict(exc: BaseException) -> bool:
    """True only for a transport failure or a 502/503/504 answer from the validator."""
    if isinstance(exc, httpx.TransportError):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in RUNTIME_NO_VERDICT_STATUSES
    return False


def _describe_no_verdict(exc: BaseException) -> str:
    if isinstance(exc, httpx.HTTPStatusError):
        return f"HTTP {exc.response.status_code} from {exc.request.url.path}"
    return f"{type(exc).__name__}: {exc}"


async def runtime_refresh_within_grace(config: AgentConfig, server_id: str) -> dict:
    """Re-attest and refresh the runtime session. A no-verdict failure (transport error,
    502/503/504) is retried (30 s, then 60 s) within ``gpu_runtime_outage_grace_seconds``; any
    other failure raises at once.
    """
    grace = float(config.gpu_runtime_outage_grace_seconds)
    started = _monotonic()
    attempt = 0
    while True:
        try:
            await runtime_reattest_once(config, server_id)
            return await refresh_gpu_runtime_session(config, server_id)
        except (httpx.TransportError, httpx.HTTPStatusError) as exc:
            if not runtime_refresh_is_no_verdict(exc):
                raise
            attempt += 1
            delay = RUNTIME_OUTAGE_BACKOFF_SECONDS[
                min(attempt, len(RUNTIME_OUTAGE_BACKOFF_SECONDS)) - 1
            ]
            elapsed = _monotonic() - started
            if elapsed + delay > grace:
                logger.error(
                    f"runtime re-attestation: validator gave no verdict for {elapsed:.0f}s "
                    f"({attempt} attempts, grace {grace:.0f}s); {_describe_no_verdict(exc)}"
                )
                raise
            logger.warning(
                f"runtime re-attestation: validator gave no verdict "
                f"({_describe_no_verdict(exc)}); attempt {attempt} failed after "
                f"{elapsed:.0f}s, retrying in {delay:.0f}s within a {grace:.0f}s grace"
            )
            await _outage_backoff_sleep(delay)


async def _set_gpus_ready_after_recovery() -> None:
    """The recovery path's GPUs-ready set; a failure ends the unit."""

    from chutes_agent.gpu_registration_v2 import (
        GpuRegistrationV2Error,
        set_gpus_ready_after_registration,
    )

    try:
        await set_gpus_ready_after_registration()
    except GpuRegistrationV2Error as exc:
        raise GpuRegistrarError(str(exc)) from exc


async def run() -> None:
    config = AgentConfig()
    if config.compute_type != "gpu" or config.management_mode not in {
        "platform",
        "miner",
    }:
        raise GpuRegistrarError("GPU registrar requires the verified GPU mode")
    # Both origins come from the measured agent.env, never from host input.
    require_measured_validator(config, gpu=True)
    config.api_url = config.measured_validator_api_url
    config.socket_url = config.measured_validator_socket_url
    socket_url = config.socket_url
    require_single_validator(config, socket_url)
    _require_pinned_validator(config, socket_url)
    server_id = resolve_server_id(config)
    registration = load_persisted_registration(config, server_id)
    reused_registration = registration is not None
    if registration is None:
        registration = await register_once(config, None, server_id)
    else:
        # `/run` is boot-volatile, so this can only be current-key, same-boot
        # recovery. Re-attest before trusting or refreshing its scoped session.
        config.launch_reservation = None
        session = await runtime_refresh_within_grace(config, server_id)
        registration = _apply_runtime_session(registration, session)
        # GPUs are marked ready only after this re-attestation, before systemd is notified.
        await _set_gpus_ready_after_recovery()
    persist_registration(config, registration)
    from chutes_agent.gpu_registration_v2 import clear_client_state

    clear_client_state(config)
    subprocess.run(["systemd-notify", "--ready"], check=True)  # nosec B603 B607
    logger.success(
        f"GPU reservation {'recovered' if reused_registration else 'registered'} "
        f"online: server_id={server_id} mode={config.management_mode}"
    )
    # The first exception of either task ends run(); the unit fails and the guest powers off.
    tasks = [
        asyncio.create_task(reattest_loop(config, server_id, registration)),
        asyncio.create_task(local_guard_loop(config, registration)),
    ]
    try:
        await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def reattest_loop(
    config: AgentConfig, server_id: str, registration: dict[str, Any]
) -> None:
    """Re-attest and refresh the runtime session every ``min(reattest interval, 300)`` s."""

    while True:
        await asyncio.sleep(min(config.reattest_interval_seconds, 300))
        session = await runtime_refresh_within_grace(config, server_id)
        registration = _apply_runtime_session(registration, session)
        persist_registration(config, registration)


async def local_guard_loop(config: AgentConfig, registration: dict[str, Any]) -> None:
    """The network-free local GPU guard: every ``gpu_local_guard_interval_seconds`` it runs
    ``gpu_cc_state.local_guard_check`` (GPU inventory against the claims, CC state against the
    measured posture). A deviation raises ``GpuRegistrarError``, ending ``run()`` within one interval.
    """

    from chutes_agent.gpu_cc_state import GpuCcStateError, local_guard_check

    interval = config.gpu_local_guard_interval_seconds
    while True:
        await asyncio.sleep(interval)
        try:
            await asyncio.to_thread(local_guard_check, config, registration)
        except GpuCcStateError as exc:
            raise GpuRegistrarError(f"local GPU guard: {exc}") from exc


def main() -> None:
    asyncio.run(run())


if __name__ == "__main__":
    main()
