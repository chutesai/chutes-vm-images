"""Measured guest confidential-compute state: reader, per-mode posture, ready state, local guard.

The measured record's ``multi_gpu_mode`` selects the posture (``EXPECTED_POSTURES``): protected-pcie
also needs ``nvswitch_count`` switches at raw NSCQ TNVL ``LOCKED``, nvle needs every claimed GPU's
NVLink encryption on (kept guest-local). ``nvmlSystemGetConfComputeSettings`` leaves its struct
zeroed on failure, which reads as a compliant ``NONE``, so the reader checks its return code and
cross-checks the state call. Every failure is a ``GpuCcStateError`` naming the raw value. The reads
are synchronous; async callers use ``asyncio.to_thread``.
"""

from __future__ import annotations

import asyncio
import contextlib
import ctypes
import importlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from chutes_agent.gpu_workload_claims import WORKLOAD_CLAIMS_SCHEMAS

GUEST_CC_STATE_SCHEMA = "chutes.gpu-guest-cc-state"
GUEST_CC_STATE_VERSION = 1
MULTI_GPU_MODES = ("none", "protected-pcie", "nvle")
MAX_NVSWITCHES = 64
NSCQ_TNVL_LOCKED = 3
NVLE_ENABLED = 1
UNKNOWN = "unknown"
ARTIFACT_SOURCE_PATH = Path("/etc/chutes-gpu/artifact-source.json")

# NVML integer -> wire vocabulary (pynvml NVML_CC_* constants); any other integer is "unknown".
VOCABULARIES: dict[str, dict[int, str]] = {
    "environment": {0: "unavailable", 1: "sim", 2: "prod"},
    "cc_feature": {0: "disabled", 1: "enabled"},
    "dev_tools_mode": {0: "off", 1: "on"},
    "multi_gpu_mode": {0: "none", 1: "protected-pcie", 2: "nvle"},
    "gpus_ready_state": {0: "not-ready", 1: "ready"},
}
# The raw NSCQ TNVL enum (the NVIDIA attestation SDK's sw/nscq/pynscq.py): carried as integers;
# only LOCKED is admitted.
NSCQ_TNVL_STATES = {
    -1: "unknown",
    0: "disabled",
    1: "enabled",
    2: "failure",
    3: "locked",
}

EXPECTED_POSTURES: dict[str, dict[str, str]] = {
    "none": {
        "environment": "prod",
        "cc_feature": "enabled",
        "dev_tools_mode": "off",
        "multi_gpu_mode": "none",
    },
    "protected-pcie": {
        "environment": "prod",
        "cc_feature": "disabled",
        "dev_tools_mode": "off",
        "multi_gpu_mode": "protected-pcie",
    },
    "nvle": {
        "environment": "prod",
        "cc_feature": "enabled",
        "dev_tools_mode": "off",
        "multi_gpu_mode": "nvle",
    },
}
WIRE_KEYS = (
    "schema",
    "version",
    "environment",
    "cc_feature",
    "dev_tools_mode",
    "multi_gpu_mode",
    "gpus_ready_state",
    "nvswitches",
)


class GpuCcStateError(RuntimeError):
    """The guest's GPU confidential-compute state could not be read or deviates."""


@dataclass(frozen=True)
class GuestCcState:
    environment: str
    cc_feature: str
    dev_tools_mode: str
    multi_gpu_mode: str
    gpus_ready_state: str
    # [{"uuid", "tnvl_status"}] sorted by uuid, the raw NSCQ integers; () unless protected-pcie.
    nvswitches: tuple[Mapping[str, Any], ...] = ()
    # Guest-local, never in wire_document: claimed GPU UUID -> raw isNvleEnabled (nvle only).
    nvle: Optional[Mapping[str, Any]] = None
    # Guest-local: wire key -> the raw NVML integer behind the word, for refusal messages.
    raw: Mapping[str, Any] = field(default_factory=dict)


def _word(key: str, value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, int):
        return UNKNOWN
    return VOCABULARIES[key].get(value, UNKNOWN)


def _mode_and_count(multi_gpu_mode: Any, nvswitch_count: Any) -> tuple[str, int]:
    if multi_gpu_mode not in MULTI_GPU_MODES:
        raise GpuCcStateError(f"unknown measured multi-GPU mode {multi_gpu_mode!r}")
    if isinstance(nvswitch_count, bool) or not isinstance(nvswitch_count, int):
        raise GpuCcStateError(
            f"measured NVSwitch count {nvswitch_count!r} is not an integer"
        )
    if multi_gpu_mode == "protected-pcie":
        if not 1 <= nvswitch_count <= MAX_NVSWITCHES:
            raise GpuCcStateError(
                f"a protected-pcie record needs 1..{MAX_NVSWITCHES} NVSwitches, "
                f"not {nvswitch_count}"
            )
    elif nvswitch_count != 0:
        raise GpuCcStateError(
            f"a {multi_gpu_mode} record carries no NVSwitch, not {nvswitch_count}"
        )
    return multi_gpu_mode, nvswitch_count


def _canonical_uuid(value: Any) -> str:
    text = value.decode() if isinstance(value, bytes) else str(value)
    return f"GPU-{text[4:].lower()}" if text.startswith("GPU-") else text


def _claimed_uuids(gpu_uuids: Any) -> list[str]:
    if isinstance(gpu_uuids, (str, bytes)) or not isinstance(gpu_uuids, Sequence):
        raise GpuCcStateError("the claimed GPU UUIDs must be a list")
    claimed = [_canonical_uuid(uuid) for uuid in gpu_uuids]
    if len(set(claimed)) != len(claimed):
        raise GpuCcStateError("the claimed GPU UUIDs are not distinct")
    return claimed


def _shutdown(nvml: Any) -> None:
    # A shutdown failure changes no verdict: the read (or the set) already decided it.
    with contextlib.suppress(Exception):
        nvml.nvmlShutdown()


def _provider_nvswitch_state(expected_count: int) -> list[dict]:
    """The raw TNVL states through the measured reader (the agent venv has no NVIDIA SDK)."""

    from chutes_guest_services.providers.nvtrust import NvEvidenceProvider

    return asyncio.run(NvEvidenceProvider().get_nvswitch_state(expected_count))


def _read_nvml(
    nvml: Any, mode: str, claimed: list[str]
) -> tuple[dict[str, Any], Optional[dict[str, Any]]]:
    try:
        state = nvml.nvmlSystemGetConfComputeState()
        settings = nvml.c_nvmlSystemConfComputeSettings_v1_t()
        returned = nvml.nvmlSystemGetConfComputeSettings(ctypes.byref(settings))
        success = nvml.NVML_SUCCESS
    except Exception as exc:  # noqa: BLE001 - NVMLError, AttributeError: fail closed
        raise GpuCcStateError(
            f"NVML confidential-compute read failed: {exc!r}"
        ) from exc
    if returned != success:
        raise GpuCcStateError(f"nvmlSystemGetConfComputeSettings returned {returned!r}")
    checked = (state.environment, state.ccFeature, state.devToolsMode)
    filled = (settings.environment, settings.ccFeature, settings.devToolsMode)
    if filled != checked:
        raise GpuCcStateError(
            "nvmlSystemGetConfComputeSettings (environment, ccFeature, devToolsMode) "
            f"{filled} disagrees with nvmlSystemGetConfComputeState {checked}"
        )
    try:
        ready = nvml.nvmlSystemGetConfComputeGpusReadyState()
    except Exception as exc:  # noqa: BLE001 - fail closed
        raise GpuCcStateError(f"NVML GPUs ready-state read failed: {exc!r}") from exc
    raw = {
        "environment": state.environment,
        "cc_feature": state.ccFeature,
        "dev_tools_mode": state.devToolsMode,
        "multi_gpu_mode": settings.multiGpuMode,
        "gpus_ready_state": ready,
    }
    if mode != "nvle":
        # none and protected-pcie make no NVLink-info call at all.
        return raw, None
    nvle: dict[str, Any] = {}
    for uuid in claimed:
        try:
            handle = nvml.nvmlDeviceGetHandleByUUID(uuid)
            info = nvml.c_nvmlNvLinkInfo_v1_t()
            nvml.nvmlDeviceGetNvLinkInfo(handle, ctypes.byref(info))
        except Exception as exc:  # noqa: BLE001 - NOT_SUPPORTED, version, binding
            raise GpuCcStateError(
                f"GPU {uuid} NVLink-encryption read failed: {exc!r}"
            ) from exc
        nvle[uuid] = info.isNvleEnabled
    return raw, nvle


def read_guest_cc_state(
    *,
    multi_gpu_mode: str,
    nvswitch_count: int,
    gpu_uuids: Sequence[str],
    nvml: Any = None,
    nvswitch_reader: Optional[Callable[[int], list]] = None,
) -> GuestCcState:
    """Read the NVML CC state (+ NSCQ for protected-pcie, + per-GPU NVLE for nvle) for the claimed
    ``gpu_uuids``; fail closed."""

    mode, count = _mode_and_count(multi_gpu_mode, nvswitch_count)
    claimed = _claimed_uuids(gpu_uuids)
    if mode == "nvle" and not claimed:
        raise GpuCcStateError("an nvle read needs the claimed GPU UUIDs")
    try:
        nvml = nvml if nvml is not None else importlib.import_module("pynvml")
        nvml.nvmlInit()
    except Exception as exc:  # noqa: BLE001 - fail closed
        raise GpuCcStateError(f"NVML init failed: {exc!r}") from exc
    try:
        raw, nvle = _read_nvml(nvml, mode, claimed)
    finally:
        _shutdown(nvml)
    nvswitches: tuple[Mapping[str, Any], ...] = ()
    if mode == "protected-pcie":
        reader = nvswitch_reader or _provider_nvswitch_state
        try:
            nvswitches = tuple(
                sorted(
                    (
                        {"uuid": item["uuid"], "tnvl_status": item["tnvl_status"]}
                        for item in reader(count)
                    ),
                    key=lambda item: str(item["uuid"]),
                )
            )
        except Exception as exc:  # noqa: BLE001 - a reader failure is fail-closed
            raise GpuCcStateError(f"NVSwitch state read failed: {exc!r}") from exc
    return GuestCcState(
        environment=_word("environment", raw["environment"]),
        cc_feature=_word("cc_feature", raw["cc_feature"]),
        dev_tools_mode=_word("dev_tools_mode", raw["dev_tools_mode"]),
        multi_gpu_mode=_word("multi_gpu_mode", raw["multi_gpu_mode"]),
        gpus_ready_state=_word("gpus_ready_state", raw["gpus_ready_state"]),
        nvswitches=nvswitches,
        nvle=nvle,
        raw=raw,
    )


def require_expected_cc_state(
    state: GuestCcState,
    *,
    multi_gpu_mode: str,
    nvswitch_count: int,
    gpu_uuids: Sequence[str],
) -> None:
    """Raise ``GpuCcStateError`` naming the first deviation from the measured mode's posture."""

    mode, count = _mode_and_count(multi_gpu_mode, nvswitch_count)
    for key, expected in EXPECTED_POSTURES[mode].items():
        actual = getattr(state, key)
        if actual != expected:
            raw = f" (NVML {state.raw[key]!r})" if key in state.raw else ""
            raise GpuCcStateError(
                f"GPU {key} is {actual!r}{raw}; the measured {mode} posture requires "
                f"{expected!r}"
            )
    if state.gpus_ready_state not in VOCABULARIES["gpus_ready_state"].values():
        raw = state.raw.get("gpus_ready_state")
        raise GpuCcStateError(
            f"GPU gpus_ready_state is {state.gpus_ready_state!r} (NVML {raw!r})"
        )
    switches = list(state.nvswitches)
    if mode != "protected-pcie":
        if switches:
            raise GpuCcStateError(
                f"the measured {mode} posture has no NVSwitch; {len(switches)} were read"
            )
    else:
        uuids = [item.get("uuid") for item in switches]
        if len(switches) != count:
            raise GpuCcStateError(
                f"{len(switches)} NVSwitch state(s) for a {count}-switch protected-pcie record"
            )
        if len(set(uuids)) != len(uuids) or not all(
            isinstance(uuid, str) and uuid for uuid in uuids
        ):
            raise GpuCcStateError(f"NVSwitch uuids {uuids} are not distinct")
        for item in switches:
            status = item.get("tnvl_status")
            if type(status) is not int or status != NSCQ_TNVL_LOCKED:
                raise GpuCcStateError(
                    f"NVSwitch {item.get('uuid')} TNVL status is {status!r}, "
                    f"not {NSCQ_TNVL_LOCKED} (LOCKED)"
                )
    if mode == "nvle":
        claimed = _claimed_uuids(gpu_uuids)
        observed = dict(state.nvle or {})
        if not claimed or set(observed) != set(claimed):
            raise GpuCcStateError(
                f"the NVLink-encryption state covers {sorted(observed)}, "
                f"not exactly the claimed GPUs {sorted(claimed)}"
            )
        for uuid in claimed:
            value = observed[uuid]
            if type(value) is not int or value != NVLE_ENABLED:
                raise GpuCcStateError(
                    f"GPU {uuid} NVLink encryption isNvleEnabled is {value!r}, "
                    f"not {NVLE_ENABLED}"
                )


def wire_document(state: GuestCcState) -> dict[str, Any]:
    """``chutes.gpu-guest-cc-state`` v1 (guest-signed); the per-GPU NVLE map stays guest-local."""

    return {
        "schema": GUEST_CC_STATE_SCHEMA,
        "version": GUEST_CC_STATE_VERSION,
        "environment": state.environment,
        "cc_feature": state.cc_feature,
        "dev_tools_mode": state.dev_tools_mode,
        "multi_gpu_mode": state.multi_gpu_mode,
        "gpus_ready_state": state.gpus_ready_state,
        "nvswitches": [
            {"uuid": item["uuid"], "tnvl_status": item["tnvl_status"]}
            for item in state.nvswitches
        ],
    }


def set_gpus_ready_state(nvml: Any = None) -> None:
    """Accept client requests on the GPUs, only after a completed registration. The set is read back;
    any failure raises."""

    try:
        nvml = nvml if nvml is not None else importlib.import_module("pynvml")
        nvml.nvmlInit()
    except Exception as exc:  # noqa: BLE001 - fail closed
        raise GpuCcStateError(f"NVML init failed: {exc!r}") from exc
    try:
        accepting = nvml.NVML_CC_ACCEPTING_CLIENT_REQUESTS_TRUE
        nvml.nvmlSystemSetConfComputeGpusReadyState(accepting)
        ready = nvml.nvmlSystemGetConfComputeGpusReadyState()
    except Exception as exc:  # noqa: BLE001 - fail closed
        raise GpuCcStateError(f"setting the GPUs ready state failed: {exc!r}") from exc
    finally:
        _shutdown(nvml)
    if ready != accepting:
        raise GpuCcStateError(f"the GPUs ready state reads {ready!r} after the set")


def load_artifact_source(path: Optional[Path] = None) -> dict[str, Any]:
    """The measured artifact source of this image."""

    try:
        source = json.loads((path or ARTIFACT_SOURCE_PATH).read_text(encoding="ascii"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise GpuCcStateError(
            f"measured artifact source is unavailable: {exc!r}"
        ) from exc
    if not isinstance(source, dict):
        raise GpuCcStateError("measured artifact source is not an object")
    return source


def measured_fabric_posture(
    claims: Mapping[str, Any], source: Mapping[str, Any]
) -> tuple[str, int]:
    """(multi_gpu_mode, nvswitch_count) of the measured v3 record for the claims' profile."""

    key = (
        "profile_id"
        if claims.get("schema") in WORKLOAD_CLAIMS_SCHEMAS
        else "gpu_profile_id"
    )
    profiles = source.get("profiles")
    record = profiles.get(claims.get(key)) if isinstance(profiles, Mapping) else None
    if not isinstance(record, Mapping) or record.get("status") != "active":
        raise GpuCcStateError(
            f"GPU profile {claims.get(key)!r} has no active measured artifact record"
        )
    return _mode_and_count(record.get("multi_gpu_mode"), record.get("nvswitch_count"))


@dataclass(frozen=True)
class MeasuredCcState:
    """A required reading: the state, the measured record's mode/count and the claimed UUIDs."""

    state: GuestCcState
    multi_gpu_mode: str
    nvswitch_count: int
    gpu_uuids: tuple[str, ...]


def _config_claims(config: Any) -> Mapping[str, Any]:
    try:
        claims = config.gpu_reservation_claims
    except (AttributeError, ValueError) as exc:
        raise GpuCcStateError(f"GPU launch claims are invalid: {exc}") from exc
    if not isinstance(claims, Mapping):
        raise GpuCcStateError("GPU launch claims are unavailable")
    return claims


def _claims_gpu_uuids(claims: Mapping[str, Any]) -> list[str]:
    gpu_uuids = sorted(_claimed_uuids(claims.get("gpu_uuids") or []))
    if not gpu_uuids:
        raise GpuCcStateError("the GPU launch claims name no GPUs")
    return gpu_uuids


def _check_inventory(
    claims: Mapping[str, Any],
    gpu_uuids: list[str],
    inventory_reader: Optional[Callable[[], list]],
    uuid_reader: Optional[Callable[[], list]],
) -> None:
    try:
        if claims.get("schema") in WORKLOAD_CLAIMS_SCHEMAS:
            from chutes_agent.gpu_workload_claims import expected_guest_device_view

            if inventory_reader is None:
                from chutes_agent.registration import _actual_gpu_inventory

                inventory_reader = _actual_gpu_inventory
            expected = [
                (item["guest_pci_slot"], item["gpu_uuid"])
                for item in expected_guest_device_view(dict(claims))
            ]
            if [tuple(item) for item in inventory_reader()] != expected:
                raise GpuCcStateError(
                    "visible GPU guest-slot/UUID inventory differs from the signed claims"
                )
        else:
            if uuid_reader is None:
                from chutes_agent.registration import _actual_gpu_uuids

                uuid_reader = _actual_gpu_uuids
            if list(uuid_reader()) != gpu_uuids:
                raise GpuCcStateError(
                    "visible GPU UUID inventory differs from the claims"
                )
    except GpuCcStateError:
        raise
    except Exception as exc:  # noqa: BLE001 - an unreadable inventory is fail-closed
        raise GpuCcStateError(f"GPU inventory read failed: {exc!r}") from exc


def _required_reading(
    claims: Mapping[str, Any],
    source: Mapping[str, Any],
    nvml: Any,
    nvswitch_reader: Optional[Callable[[int], list]],
) -> MeasuredCcState:
    mode, count = measured_fabric_posture(claims, source)
    gpu_uuids = _claims_gpu_uuids(claims)
    state = read_guest_cc_state(
        multi_gpu_mode=mode,
        nvswitch_count=count,
        gpu_uuids=gpu_uuids,
        nvml=nvml,
        nvswitch_reader=nvswitch_reader,
    )
    require_expected_cc_state(
        state, multi_gpu_mode=mode, nvswitch_count=count, gpu_uuids=gpu_uuids
    )
    return MeasuredCcState(state, mode, count, tuple(gpu_uuids))


def require_measured_cc_state(
    config: Any,
    *,
    source: Optional[Mapping[str, Any]] = None,
    nvml: Any = None,
    nvswitch_reader: Optional[Callable[[int], list]] = None,
) -> MeasuredCcState:
    """Read the CC state for the claims in ``config`` and require the measured record's posture."""

    claims = _config_claims(config)
    return _required_reading(
        claims,
        source if source is not None else load_artifact_source(),
        nvml,
        nvswitch_reader,
    )


def check_local_gpu_state(
    config: Any,
    *,
    source: Optional[Mapping[str, Any]] = None,
    nvml: Any = None,
    nvswitch_reader: Optional[Callable[[int], list]] = None,
    inventory_reader: Optional[Callable[[], list]] = None,
    uuid_reader: Optional[Callable[[], list]] = None,
) -> MeasuredCcState:
    """The network-free local checks: the visible GPU inventory must equal the signed claims (the
    ``(guest slot, UUID)`` view for per-workload claims), then the CC state must hold the posture."""

    claims = _config_claims(config)
    source = source if source is not None else load_artifact_source()
    measured_fabric_posture(claims, source)
    _check_inventory(claims, _claims_gpu_uuids(claims), inventory_reader, uuid_reader)
    return _required_reading(claims, source, nvml, nvswitch_reader)


def local_guard_check(
    config: Any,
    registration: Mapping[str, Any],
    *,
    source: Optional[Mapping[str, Any]] = None,
    nvml: Any = None,
    nvswitch_reader: Optional[Callable[[int], list]] = None,
    inventory_reader: Optional[Callable[[], list]] = None,
    uuid_reader: Optional[Callable[[], list]] = None,
) -> GuestCcState:
    """The registrar's guard tick: the persisted ``registration`` must name the claimed
    GPUs, then ``check_local_gpu_state``. Any deviation raises ``GpuCcStateError``."""

    gpu_uuids = _claims_gpu_uuids(_config_claims(config))
    registered = registration.get("gpu_uuids")
    if not isinstance(registered, list):
        raise GpuCcStateError("the persisted registration names no GPUs")
    if sorted(_claimed_uuids(registered)) != gpu_uuids:
        raise GpuCcStateError(
            "the persisted registration names other GPUs than the claims"
        )
    return check_local_gpu_state(
        config,
        source=source,
        nvml=nvml,
        nvswitch_reader=nvswitch_reader,
        inventory_reader=inventory_reader,
        uuid_reader=uuid_reader,
    ).state
