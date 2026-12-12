"""The measured guest CC-state module.

Every vector of ``tests/fixtures/gpu_guest_cc_state_v1.json`` runs through the real reader over a
fake ``pynvml`` (the real binding's structs, so the ``ctypes.byref`` pointers are type-checked) and
a fake ``chutes-nvswitch-state`` reader. No test touches a GPU, NVML, NSCQ or the network.
"""

from __future__ import annotations

import asyncio
import ctypes
import importlib.util
import json
import re
import types
from pathlib import Path
from typing import Any

import httpx
import pynvml
import pytest
from chutes_agent import gpu_cc_state
from chutes_agent.gpu_cc_state import (
    GpuCcStateError,
    GuestCcState,
    local_guard_check,
    measured_fabric_posture,
    read_guest_cc_state,
    require_expected_cc_state,
    set_gpus_ready_state,
    wire_document,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES = REPO_ROOT / "tests" / "fixtures"
FIXTURE = json.loads((FIXTURES / "gpu_guest_cc_state_v1.json").read_text())
VECTORS = {vector["name"]: vector for vector in FIXTURE["vectors"]}
READER_VECTORS = [vector for vector in FIXTURE["vectors"] if vector["nvml"]]
DOCUMENT_VECTORS = [vector for vector in FIXTURE["vectors"] if not vector["nvml"]]
CARG_OBJECT = type(ctypes.byref(ctypes.c_int()))
NVML_ERRORS = {
    "NOT_SUPPORTED": pynvml.NVML_ERROR_NOT_SUPPORTED,
    "ARGUMENT_VERSION_MISMATCH": pynvml.NVML_ERROR_ARGUMENT_VERSION_MISMATCH,
    "NOT_FOUND": pynvml.NVML_ERROR_NOT_FOUND,
}
NVML_ERROR_NAMES = {
    "NOT_SUPPORTED": "NVMLError_NotSupported",
    "ARGUMENT_VERSION_MISMATCH": "NVMLError_ArgumentVersionMismatch",
    "NOT_FOUND": "NVMLError_NotFound",
}
NVLE_GPUS = VECTORS["nvle-compliant"]["claimed_gpu_uuids"]
PPCIE_GPUS = VECTORS["protected-pcie-compliant"]["claimed_gpu_uuids"]
SWITCHES = [
    item["uuid"] for item in VECTORS["protected-pcie-compliant"]["nscq"]["nvswitches"]
]


def fake_nvml(spec: dict[str, Any], calls: list) -> types.ModuleType:
    """A module-shaped fake ``pynvml`` answering ``spec`` and recording every call.

    The fake never asserts inside a call (the reader turns every exception into a refusal); it
    records what it received and the tests assert on the record.
    """

    module = types.ModuleType("pynvml")
    module.NVML_SUCCESS = pynvml.NVML_SUCCESS
    module.NVML_CC_ACCEPTING_CLIENT_REQUESTS_TRUE = (
        pynvml.NVML_CC_ACCEPTING_CLIENT_REQUESTS_TRUE
    )
    module.c_nvmlSystemConfComputeSettings_v1_t = (
        pynvml.c_nvmlSystemConfComputeSettings_v1_t
    )
    links = spec.get("nvlink_info") or {}

    def init():
        calls.append(("nvmlInit",))

    def shutdown():
        calls.append(("nvmlShutdown",))

    def get_state():
        calls.append(("nvmlSystemGetConfComputeState",))
        return pynvml.c_nvmlConfComputeSystemState_t(**spec["state"])

    def get_settings(pointer):
        struct = getattr(pointer, "_obj", None)
        calls.append(
            (
                "nvmlSystemGetConfComputeSettings",
                type(pointer).__name__,
                type(struct).__name__,
                getattr(struct, "version", None),
            )
        )
        if spec["settings"] is not None and isinstance(pointer, CARG_OBJECT):
            for name, value in spec["settings"].items():
                setattr(struct, name, value)
        return spec["settings_return"]

    def get_ready():
        calls.append(("nvmlSystemGetConfComputeGpusReadyState",))
        return spec["gpus_ready_state"]

    def handle_by_uuid(uuid):
        calls.append(("nvmlDeviceGetHandleByUUID", uuid))
        answer = links.get(uuid)
        answer = answer() if callable(answer) else answer
        if answer is None or "handle_error" in answer:
            raise pynvml.NVMLError(
                NVML_ERRORS[(answer or {}).get("handle_error", "NOT_FOUND")]
            )
        return ("handle", uuid)

    def nvlink_info(handle, pointer):
        struct = getattr(pointer, "_obj", None)
        calls.append(
            (
                "nvmlDeviceGetNvLinkInfo",
                handle[1],
                type(pointer).__name__,
                type(struct).__name__,
                getattr(struct, "version", None),
            )
        )
        answer = links[handle[1]]
        answer = answer() if callable(answer) else answer
        if "error" in answer:
            raise pynvml.NVMLError(NVML_ERRORS[answer["error"]])
        struct.isNvleEnabled = answer["isNvleEnabled"]
        return pynvml.NVML_SUCCESS

    def set_ready(state):
        calls.append(("nvmlSystemSetConfComputeGpusReadyState", state))
        spec["gpus_ready_state"] = state

    module.nvmlInit = init
    module.nvmlShutdown = shutdown
    module.nvmlSystemGetConfComputeState = get_state
    module.nvmlSystemGetConfComputeSettings = get_settings
    module.nvmlSystemGetConfComputeGpusReadyState = get_ready
    module.nvmlSystemSetConfComputeGpusReadyState = set_ready
    module.nvmlDeviceGetHandleByUUID = handle_by_uuid
    if spec.get("binding", "13.580") != "12.550":
        # A 12.550-like binding carries neither the struct nor the function.
        module.c_nvmlNvLinkInfo_v1_t = pynvml.c_nvmlNvLinkInfo_v1_t
        module.nvmlDeviceGetNvLinkInfo = nvlink_info
    return module


def fake_switch_reader(nscq: dict[str, Any] | None, reads: list):
    def reader(expected_count):
        reads.append(expected_count)
        if nscq is None:
            raise AssertionError("the switch reader runs only for protected-pcie")
        if "error" in nscq:
            raise RuntimeError(nscq["error"])
        return [dict(item) for item in nscq["nvswitches"]]

    return reader


def _record(vector: dict[str, Any]) -> dict[str, Any]:
    return FIXTURE["records"][vector["record"]]


def _read(vector: dict[str, Any], calls: list, reads: list) -> GuestCcState:
    record = _record(vector)
    return read_guest_cc_state(
        multi_gpu_mode=record["multi_gpu_mode"],
        nvswitch_count=record["nvswitch_count"],
        gpu_uuids=vector["claimed_gpu_uuids"],
        nvml=fake_nvml(json.loads(json.dumps(vector["nvml"])), calls),
        nvswitch_reader=fake_switch_reader(vector["nscq"], reads),
    )


def _require(vector: dict[str, Any], state: GuestCcState) -> None:
    record = _record(vector)
    require_expected_cc_state(
        state,
        multi_gpu_mode=record["multi_gpu_mode"],
        nvswitch_count=record["nvswitch_count"],
        gpu_uuids=vector["claimed_gpu_uuids"],
    )


def _assert_names_the_deviation(message: str, deviation: dict[str, Any]) -> None:
    if "gpu" in deviation:
        assert deviation["gpu"] in message
        if "isNvleEnabled" in deviation:
            assert f"isNvleEnabled is {deviation['isNvleEnabled']}" in message
        if "error" in deviation:
            assert NVML_ERROR_NAMES[deviation["error"]] in message
        if "binding" in deviation:
            assert "AttributeError" in message
    elif "nvswitch" in deviation:
        assert deviation["nvswitch"] in message
        assert f"TNVL status is {deviation['tnvl_status']}" in message
    elif "call" in deviation:
        assert deviation["call"] in message
        if "return" in deviation:
            assert f"returned {deviation['return']}" in message
        if "field" in deviation:
            assert deviation["field"] in message
    elif deviation["key"] == "nvswitches":
        assert "NVSwitch" in message
        if "count" in deviation:
            assert str(deviation["count"]) in message
        if "duplicate" in deviation:
            assert deviation["duplicate"] in message
    elif deviation["key"] == "nvle":
        assert "NVLink-encryption state covers" in message
        assert all(uuid in message for uuid in deviation["missing"])
    else:
        assert deviation["key"] in message
        assert f"(NVML {deviation['nvml']})" in message


def _nvlink_calls(calls: list) -> list:
    return [call for call in calls if call[0] == "nvmlDeviceGetNvLinkInfo"]


# --- the fixture vectors through the real reader -------------------------------------------


@pytest.mark.parametrize("vector", READER_VECTORS, ids=lambda vector: vector["name"])
def test_every_reader_vector(vector):
    calls, reads = [], []
    if vector["outcome"] == "refused-read":
        with pytest.raises(GpuCcStateError) as refused:
            _read(vector, calls, reads)
        _assert_names_the_deviation(str(refused.value), vector["deviation"])
    else:
        state = _read(vector, calls, reads)
        assert wire_document(state) == vector["document"]
        if vector["outcome"] == "accepted":
            _require(vector, state)
        else:
            with pytest.raises(GpuCcStateError) as refused:
                _require(vector, state)
            _assert_names_the_deviation(str(refused.value), vector["deviation"])
    # One NVML session per read: init first, shutdown last, whatever the outcome.
    assert calls[0] == ("nvmlInit",)
    assert calls.count(("nvmlInit",)) == calls.count(("nvmlShutdown",)) == 1
    nvml_calls = [call for call in calls if call[0] != "nvmlShutdown"]
    assert calls.index(("nvmlShutdown",)) == len(nvml_calls)
    # The switch reader runs exactly for a protected-pcie record, with its count.
    if vector["record"] == "protected-pcie":
        assert reads == [_record(vector)["nvswitch_count"]]
    else:
        assert reads == []
        # None makes zero NVLink-info calls; nvle reads the claimed GPUs only.
        if vector["record"] == "none":
            assert _nvlink_calls(calls) == []


@pytest.mark.parametrize("vector", DOCUMENT_VECTORS, ids=lambda vector: vector["name"])
def test_every_document_only_vector_is_refused(vector):
    document = vector["document"]
    state = GuestCcState(
        environment=document["environment"],
        cc_feature=document["cc_feature"],
        dev_tools_mode=document["dev_tools_mode"],
        multi_gpu_mode=document["multi_gpu_mode"],
        gpus_ready_state=document["gpus_ready_state"],
        nvswitches=tuple(document["nvswitches"]),
        nvle=vector["nvle"],
    )
    assert wire_document(state) == document
    with pytest.raises(GpuCcStateError) as refused:
        _require(vector, state)
    _assert_names_the_deviation(str(refused.value), vector["deviation"])


def test_the_fixture_covers_the_per_mode_and_nvle_vectors():
    names = set(VECTORS)
    # The per-mode deviations and the nvle deviations.
    assert {
        "protected-pcie-compliant",
        "protected-pcie-three-switches",
        "protected-pcie-duplicate-switch-uuid",
        "protected-pcie-cc-feature-enabled",
        "none-with-a-switch",
        "nvle-compliant",
        "nvle-multi-gpu-mode-none",
        "nvle-multi-gpu-mode-protected-pcie",
        "nvle-cc-feature-disabled",
        "nvle-dev-tools-on",
        "nvle-with-switches",
        "none-settings-nonzero-return-zeroed-struct",
        "none-settings-state-disagreement",
    } <= names
    assert {
        VECTORS[f"protected-pcie-switch-tnvl-{word}"]["deviation"]["tnvl_status"]
        for word in ("unknown", "disabled", "enabled", "failure")
    } == {-1, 0, 1, 2}
    assert set(FIXTURE["document"]["keys"]) == set(gpu_cc_state.WIRE_KEYS)
    for vector in FIXTURE["vectors"]:
        if vector["document"] is not None:
            # The NVLE state is never part of the wire document's key set.
            assert set(vector["document"]) == set(FIXTURE["document"]["keys"])


def test_the_producer_reproduces_the_committed_fixture():
    spec = importlib.util.spec_from_file_location(
        "cc_state_test_fixture_producer",
        FIXTURES / "regenerate_gpu_guest_cc_state_fixture.py",
    )
    producer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(producer)
    fixture = producer.build_fixture()
    producer.self_check(fixture)
    assert (
        producer.render(fixture)
        == (FIXTURES / "gpu_guest_cc_state_v1.json").read_bytes()
    )


# --- the reader's NVML discipline ----------------------------------------------------------


def test_the_settings_call_gets_a_pointer_to_the_versioned_v1_struct():
    calls = []
    _read(VECTORS["none-compliant"], calls, [])
    (settings_call,) = [
        call for call in calls if call[0] == "nvmlSystemGetConfComputeSettings"
    ]
    assert settings_call[1:] == (
        "CArgObject",
        "c_nvmlSystemConfComputeSettings_v1_t",
        0x1000014,
    )


def test_a_zeroed_settings_struct_never_reads_as_the_compliant_none_mode():
    """The pinned wrapper returns the raw code; a failed fill stays all-zero."""

    vector = VECTORS["none-settings-nonzero-return-zeroed-struct"]
    assert vector["nvml"]["settings"] is None
    for code in (pynvml.NVML_ERROR_ARGUMENT_VERSION_MISMATCH, 1, -1):
        spec = json.loads(json.dumps(vector["nvml"]))
        spec["settings_return"] = code
        with pytest.raises(GpuCcStateError, match="returned"):
            read_guest_cc_state(
                multi_gpu_mode="none",
                nvswitch_count=0,
                gpu_uuids=vector["claimed_gpu_uuids"],
                nvml=fake_nvml(spec, []),
            )


def test_nvle_reads_each_claimed_gpu_through_a_pointer_to_a_versioned_struct():
    """``ctypes.byref`` of ``c_nvmlNvLinkInfo_v1_t`` version 0x1000008 per GPU."""

    calls = []
    vector = VECTORS["nvle-compliant"]
    state = _read(vector, calls, [])
    _require(vector, state)
    assert _nvlink_calls(calls) == [
        (
            "nvmlDeviceGetNvLinkInfo",
            uuid,
            "CArgObject",
            "c_nvmlNvLinkInfo_v1_t",
            0x1000008,
        )
        for uuid in NVLE_GPUS
    ]
    assert dict(state.nvle) == {uuid: 1 for uuid in NVLE_GPUS}
    document = wire_document(state)
    assert document == vector["document"]
    assert set(document) == set(gpu_cc_state.WIRE_KEYS)  # no NVLE key


@pytest.mark.parametrize("vector_name", ["none-compliant", "protected-pcie-compliant"])
def test_none_and_protected_pcie_make_zero_nvlink_info_calls(vector_name):
    """Only an nvle record reads NVLink information."""

    calls = []
    state = _read(VECTORS[vector_name], calls, [])
    assert _nvlink_calls(calls) == []
    assert not [call for call in calls if call[0] == "nvmlDeviceGetHandleByUUID"]
    assert state.nvle is None


def test_an_nvml_init_failure_refuses_without_any_read():
    calls = []
    nvml = fake_nvml(json.loads(json.dumps(VECTORS["none-compliant"]["nvml"])), calls)

    def broken_init():
        calls.append(("nvmlInit",))
        raise pynvml.NVMLError(pynvml.NVML_ERROR_DRIVER_NOT_LOADED)

    nvml.nvmlInit = broken_init
    with pytest.raises(GpuCcStateError, match="NVML init failed"):
        read_guest_cc_state(
            multi_gpu_mode="none", nvswitch_count=0, gpu_uuids=[], nvml=nvml
        )
    assert calls == [("nvmlInit",)]


def test_a_failing_checked_state_call_refuses_and_still_shuts_nvml_down():
    calls = []
    nvml = fake_nvml(json.loads(json.dumps(VECTORS["none-compliant"]["nvml"])), calls)

    def broken_state():
        calls.append(("nvmlSystemGetConfComputeState",))
        raise pynvml.NVMLError(pynvml.NVML_ERROR_NOT_SUPPORTED)

    nvml.nvmlSystemGetConfComputeState = broken_state
    with pytest.raises(GpuCcStateError, match="NVMLError_NotSupported"):
        read_guest_cc_state(
            multi_gpu_mode="none", nvswitch_count=0, gpu_uuids=[], nvml=nvml
        )
    assert calls[-1] == ("nvmlShutdown",)


@pytest.mark.parametrize(
    ("mode", "count"),
    [
        ("protected-pcie", 0),
        ("protected-pcie", 65),
        ("protected-pcie", True),
        ("none", 4),
        ("nvle", 2),
        ("ppcie", 0),
        (None, 0),
        ("none", "0"),
    ],
)
def test_the_measured_mode_and_count_are_checked_before_nvml(mode, count):
    calls = []
    with pytest.raises(GpuCcStateError):
        read_guest_cc_state(
            multi_gpu_mode=mode,
            nvswitch_count=count,
            gpu_uuids=NVLE_GPUS,
            nvml=fake_nvml(
                json.loads(json.dumps(VECTORS["none-compliant"]["nvml"])), calls
            ),
        )
    assert calls == []


@pytest.mark.parametrize(
    "gpu_uuids", [[], [NVLE_GPUS[0], NVLE_GPUS[0]], "GPU-not-a-list"]
)
def test_an_nvle_read_needs_the_distinct_claimed_uuids(gpu_uuids):
    calls = []
    with pytest.raises(GpuCcStateError):
        read_guest_cc_state(
            multi_gpu_mode="nvle",
            nvswitch_count=0,
            gpu_uuids=gpu_uuids,
            nvml=fake_nvml(
                json.loads(json.dumps(VECTORS["nvle-compliant"]["nvml"])), calls
            ),
        )
    assert calls == []


def _nvle_state(nvle) -> GuestCcState:
    return GuestCcState(
        environment="prod",
        cc_feature="enabled",
        dev_tools_mode="off",
        multi_gpu_mode="nvle",
        gpus_ready_state="not-ready",
        nvle=nvle,
    )


@pytest.mark.parametrize(
    ("nvle", "claimed"),
    [
        (None, NVLE_GPUS),
        ({}, NVLE_GPUS),
        ({uuid: 1 for uuid in NVLE_GPUS[:7]}, NVLE_GPUS),
        ({uuid: 1 for uuid in NVLE_GPUS}, NVLE_GPUS[:7]),
        ({uuid: 1 for uuid in NVLE_GPUS}, []),
        ({**{uuid: 1 for uuid in NVLE_GPUS}, NVLE_GPUS[2]: True}, NVLE_GPUS),
        ({**{uuid: 1 for uuid in NVLE_GPUS}, NVLE_GPUS[2]: "1"}, NVLE_GPUS),
    ],
    ids=["no-map", "empty", "partial", "extra", "no-claims", "bool", "string"],
)
def test_require_refuses_an_empty_partial_or_foreign_nvle_map(nvle, claimed):
    """The posture takes the claimed UUID set, never the map alone."""

    with pytest.raises(GpuCcStateError):
        require_expected_cc_state(
            _nvle_state(nvle),
            multi_gpu_mode="nvle",
            nvswitch_count=0,
            gpu_uuids=claimed,
        )


def test_require_takes_the_claimed_uuids_in_any_order_and_case():
    require_expected_cc_state(
        _nvle_state({uuid: 1 for uuid in NVLE_GPUS}),
        multi_gpu_mode="nvle",
        nvswitch_count=0,
        gpu_uuids=[f"GPU-{uuid[4:].upper()}" for uuid in reversed(NVLE_GPUS)],
    )


def test_the_switch_list_is_sorted_by_uuid_and_carries_the_raw_statuses():
    vector = VECTORS["protected-pcie-compliant"]
    shuffled = {
        "nvswitches": list(reversed(vector["nscq"]["nvswitches"])),
    }
    reads = []
    state = read_guest_cc_state(
        multi_gpu_mode="protected-pcie",
        nvswitch_count=4,
        gpu_uuids=PPCIE_GPUS,
        nvml=fake_nvml(json.loads(json.dumps(vector["nvml"])), []),
        nvswitch_reader=fake_switch_reader(shuffled, reads),
    )
    assert wire_document(state)["nvswitches"] == vector["document"]["nvswitches"]
    assert [item["uuid"] for item in state.nvswitches] == sorted(SWITCHES)
    assert reads == [4]


@pytest.mark.parametrize("status", [True, "3", 3.0, None])
def test_a_non_integer_switch_status_is_refused(status):
    switches = [{"uuid": uuid, "tnvl_status": 3} for uuid in SWITCHES]
    switches[2]["tnvl_status"] = status
    state = GuestCcState(
        environment="prod",
        cc_feature="disabled",
        dev_tools_mode="off",
        multi_gpu_mode="protected-pcie",
        gpus_ready_state="ready",
        nvswitches=tuple(switches),
    )
    with pytest.raises(GpuCcStateError, match="not 3"):
        require_expected_cc_state(
            state, multi_gpu_mode="protected-pcie", nvswitch_count=4, gpu_uuids=[]
        )


def test_the_default_switch_reader_is_the_measured_provider(monkeypatch):
    """protected-pcie reads NSCQ through ``NvEvidenceProvider.get_nvswitch_state``."""

    from chutes_guest_services.exceptions import NvTrustException
    from chutes_guest_services.providers import nvtrust

    vector = VECTORS["protected-pcie-compliant"]
    requested = []

    async def fake_state(self, expected_count):
        requested.append(expected_count)
        return [dict(item) for item in vector["nscq"]["nvswitches"]]

    monkeypatch.setattr(nvtrust.NvEvidenceProvider, "get_nvswitch_state", fake_state)
    state = read_guest_cc_state(
        multi_gpu_mode="protected-pcie",
        nvswitch_count=4,
        gpu_uuids=PPCIE_GPUS,
        nvml=fake_nvml(json.loads(json.dumps(vector["nvml"])), []),
    )
    assert requested == [4]
    assert wire_document(state) == vector["document"]

    async def failing_state(self, expected_count):
        raise NvTrustException("Unexpected error reading NVSwitch state.")

    monkeypatch.setattr(nvtrust.NvEvidenceProvider, "get_nvswitch_state", failing_state)
    with pytest.raises(GpuCcStateError, match="NVSwitch state read failed"):
        read_guest_cc_state(
            multi_gpu_mode="protected-pcie",
            nvswitch_count=4,
            gpu_uuids=PPCIE_GPUS,
            nvml=fake_nvml(json.loads(json.dumps(vector["nvml"])), []),
        )


def test_the_vocabulary_is_the_nvml_bindings_constant_map():
    """``pynvml.py:977-1006``; the fixture carries the same map for the Chutes validator's model."""

    assert gpu_cc_state.VOCABULARIES == {
        "environment": {
            pynvml.NVML_CC_SYSTEM_ENVIRONMENT_UNAVAILABLE: "unavailable",
            pynvml.NVML_CC_SYSTEM_ENVIRONMENT_SIM: "sim",
            pynvml.NVML_CC_SYSTEM_ENVIRONMENT_PROD: "prod",
        },
        "cc_feature": {
            pynvml.NVML_CC_SYSTEM_FEATURE_DISABLED: "disabled",
            pynvml.NVML_CC_SYSTEM_FEATURE_ENABLED: "enabled",
        },
        "dev_tools_mode": {
            pynvml.NVML_CC_SYSTEM_DEVTOOLS_MODE_OFF: "off",
            pynvml.NVML_CC_SYSTEM_DEVTOOLS_MODE_ON: "on",
        },
        "multi_gpu_mode": {
            pynvml.NVML_CC_SYSTEM_MULTIGPU_NONE: "none",
            pynvml.NVML_CC_SYSTEM_MULTIGPU_PROTECTED_PCIE: "protected-pcie",
            pynvml.NVML_CC_SYSTEM_MULTIGPU_NVLE: "nvle",
        },
        "gpus_ready_state": {
            pynvml.NVML_CC_ACCEPTING_CLIENT_REQUESTS_FALSE: "not-ready",
            pynvml.NVML_CC_ACCEPTING_CLIENT_REQUESTS_TRUE: "ready",
        },
    }
    assert FIXTURE["nvml_values"] == {
        key: {str(number): word for number, word in table.items()}
        for key, table in gpu_cc_state.VOCABULARIES.items()
    }
    assert gpu_cc_state.NSCQ_TNVL_LOCKED == FIXTURE["admitted_tnvl_status"] == 3


def test_wire_document_has_exactly_the_v1_keys():
    state = _read(VECTORS["protected-pcie-compliant"], [], [])
    document = wire_document(state)
    assert tuple(document) == gpu_cc_state.WIRE_KEYS
    assert document["schema"] == "chutes.gpu-guest-cc-state"
    assert document["version"] == 1
    assert all(set(item) == {"uuid", "tnvl_status"} for item in document["nvswitches"])


# --- ready state --------------------------------------------------------------


def _ready_nvml(calls, ready_after=None):
    spec = json.loads(json.dumps(VECTORS["none-compliant"]["nvml"]))
    nvml = fake_nvml(spec, calls)
    if ready_after is not None:

        def stuck(state):
            calls.append(("nvmlSystemSetConfComputeGpusReadyState", state))
            spec["gpus_ready_state"] = ready_after

        nvml.nvmlSystemSetConfComputeGpusReadyState = stuck
    return nvml


def test_set_gpus_ready_state_accepts_client_requests_under_one_session():
    calls = []
    set_gpus_ready_state(_ready_nvml(calls))
    assert calls == [
        ("nvmlInit",),
        ("nvmlSystemSetConfComputeGpusReadyState", 1),
        ("nvmlSystemGetConfComputeGpusReadyState",),
        ("nvmlShutdown",),
    ]


def test_a_ready_state_that_does_not_read_back_is_fatal():
    calls = []
    with pytest.raises(GpuCcStateError, match="reads 0"):
        set_gpus_ready_state(_ready_nvml(calls, ready_after=0))
    assert calls[-1] == ("nvmlShutdown",)


def test_a_failing_ready_set_is_fatal_and_shuts_nvml_down():
    calls = []
    nvml = _ready_nvml(calls)

    def refused(state):
        calls.append(("nvmlSystemSetConfComputeGpusReadyState", state))
        raise pynvml.NVMLError(pynvml.NVML_ERROR_NO_PERMISSION)

    nvml.nvmlSystemSetConfComputeGpusReadyState = refused
    with pytest.raises(GpuCcStateError, match="ready state failed"):
        set_gpus_ready_state(nvml)
    assert calls[-1] == ("nvmlShutdown",)


def test_an_nvml_init_failure_never_sets_the_ready_state():
    calls = []
    nvml = _ready_nvml(calls)

    def broken_init():
        calls.append(("nvmlInit",))
        raise pynvml.NVMLError(pynvml.NVML_ERROR_UNINITIALIZED)

    nvml.nvmlInit = broken_init
    with pytest.raises(GpuCcStateError):
        set_gpus_ready_state(nvml)
    assert calls == [("nvmlInit",)]


# --- measured record and local guard ------------------------------------------

WORKLOAD_SCHEMA = "chutes.gpu-workload-launch-claims.v1"
NVLE_BDFS = [
    f"0000:{bus:02x}:00.0" for bus in (0x18, 0x2A, 0x3A, 0x5D, 0x9A, 0xAB, 0xBA, 0xDB)
]
GUEST_SLOTS = [
    "0000:81:00.0",
    "0000:82:00.0",
    "0000:83:00.0",
    "0000:84:00.0",
    "0000:a1:00.0",
    "0000:a2:00.0",
    "0000:a3:00.0",
    "0000:a4:00.0",
]


def _source(mode="nvle", count=0, status="active", profile="b200-8gpu"):
    return {
        "profiles": {
            profile: {
                "status": status,
                "multi_gpu_mode": mode,
                "nvswitch_count": count,
                "expected_gpu_identifiers": ["b200"],
            }
        }
    }


def _workload_claims(gpu_uuids=NVLE_GPUS, profile="b200-8gpu"):
    return {
        "schema": WORKLOAD_SCHEMA,
        "profile_id": profile,
        "gpu_uuids": list(gpu_uuids),
        "gpu_bdfs": list(NVLE_BDFS[: len(gpu_uuids)]),
        "expected_guest_pci_slots": list(GUEST_SLOTS[: len(gpu_uuids)]),
    }


def _config(claims):
    return types.SimpleNamespace(gpu_reservation_claims=claims)


def _inventory(claims):
    return [
        (slot, uuid)
        for slot, uuid in zip(claims["expected_guest_pci_slots"], claims["gpu_uuids"])
    ]


def test_the_record_comes_from_the_claims_profile_in_both_lineages():
    assert measured_fabric_posture(_workload_claims(), _source()) == ("nvle", 0)
    v1_claims = {"schema": "chutes.gpu-launch-reservation", "gpu_profile_id": "b200-8gpu"}
    assert measured_fabric_posture(v1_claims, _source()) == ("nvle", 0)
    # A V1 claim never selects a record through a workload key, and vice versa.
    with pytest.raises(GpuCcStateError):
        measured_fabric_posture(
            {"schema": "chutes.gpu-launch-reservation", "profile_id": "b200-8gpu"},
            _source(),
        )
    with pytest.raises(GpuCcStateError):
        measured_fabric_posture(
            {"schema": WORKLOAD_SCHEMA, "gpu_profile_id": "b200-8gpu"}, _source()
        )


@pytest.mark.parametrize(
    "source",
    [
        _source(status="inactive"),
        _source(mode="ppcie"),
        _source(mode="protected-pcie", count=0),
        _source(mode="none", count=2),
        {"profiles": {}},
        {"profiles": []},
        {},
    ],
)
def test_a_missing_inactive_or_invalid_record_is_refused(source):
    with pytest.raises(GpuCcStateError):
        measured_fabric_posture(_workload_claims(), source)


def test_the_guard_passes_a_compliant_nvle_td_without_the_network(monkeypatch):
    claims = _workload_claims()
    calls = []
    state = local_guard_check(
        _config(claims),
        {"gpu_uuids": list(NVLE_GPUS)},
        source=_source(),
        nvml=fake_nvml(
            json.loads(json.dumps(VECTORS["nvle-compliant"]["nvml"])), calls
        ),
        inventory_reader=lambda: _inventory(claims),
    )
    assert wire_document(state) == VECTORS["nvle-compliant"]["document"]
    assert len(_nvlink_calls(calls)) == len(NVLE_GPUS)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda pairs: pairs[:-1],
        lambda pairs: pairs
        + [("0000:a5:00.0", "GPU-ffffffff-0000-4000-8000-000000000000")],
        lambda pairs: [(pairs[1][0], pairs[0][1]), (pairs[0][0], pairs[1][1])]
        + pairs[2:],
        lambda pairs: [(pairs[0][0], "GPU-ffffffff-0000-4000-8000-000000000000")]
        + pairs[1:],
    ],
    ids=["missing", "extra", "swapped", "foreign"],
)
def test_the_guard_refuses_a_changed_inventory_before_any_cc_read(mutate):
    claims = _workload_claims()
    calls = []
    with pytest.raises(GpuCcStateError, match="inventory"):
        local_guard_check(
            _config(claims),
            {"gpu_uuids": list(NVLE_GPUS)},
            source=_source(),
            nvml=fake_nvml(
                json.loads(json.dumps(VECTORS["nvle-compliant"]["nvml"])), calls
            ),
            inventory_reader=lambda: mutate(_inventory(claims)),
        )
    assert calls == []


def test_the_v1_guard_compares_the_assigned_uuids():
    claims = {
        "schema": "chutes.gpu-launch-reservation",
        "gpu_profile_id": "rtxpro6000",
        "gpu_uuids": VECTORS["none-compliant"]["claimed_gpu_uuids"],
    }
    source = _source(mode="none", profile="rtxpro6000")
    registration = {"gpu_uuids": list(claims["gpu_uuids"])}
    nvml_spec = VECTORS["none-compliant"]["nvml"]
    state = local_guard_check(
        _config(claims),
        registration,
        source=source,
        nvml=fake_nvml(json.loads(json.dumps(nvml_spec)), []),
        uuid_reader=lambda: list(claims["gpu_uuids"]),
    )
    assert state.multi_gpu_mode == "none"
    with pytest.raises(GpuCcStateError, match="inventory"):
        local_guard_check(
            _config(claims),
            registration,
            source=source,
            nvml=fake_nvml(json.loads(json.dumps(nvml_spec)), []),
            uuid_reader=lambda: ["GPU-ffffffff-0000-4000-8000-000000000000"],
        )


def test_the_guard_refuses_a_registration_naming_other_gpus():
    claims = _workload_claims()
    for registration in ({"gpu_uuids": NVLE_GPUS[:7]}, {}, {"gpu_uuids": "x"}):
        with pytest.raises(GpuCcStateError):
            local_guard_check(
                _config(claims),
                registration,
                source=_source(),
                inventory_reader=lambda: _inventory(claims),
            )


def test_the_guard_refuses_unreadable_claims_and_source(monkeypatch, tmp_path):
    class BrokenConfig:
        @property
        def gpu_reservation_claims(self):
            raise ValueError("GPU reservation claims are not canonical base64 JSON")

    with pytest.raises(GpuCcStateError, match="claims are invalid"):
        local_guard_check(BrokenConfig(), {"gpu_uuids": NVLE_GPUS}, source=_source())
    with pytest.raises(GpuCcStateError, match="unavailable"):
        local_guard_check(_config(None), {"gpu_uuids": NVLE_GPUS}, source=_source())
    monkeypatch.setattr(gpu_cc_state, "ARTIFACT_SOURCE_PATH", tmp_path / "absent.json")
    with pytest.raises(GpuCcStateError, match="artifact source is unavailable"):
        local_guard_check(_config(_workload_claims()), {"gpu_uuids": NVLE_GPUS})
    (tmp_path / "source.json").write_text(json.dumps(_source()), encoding="ascii")
    monkeypatch.setattr(gpu_cc_state, "ARTIFACT_SOURCE_PATH", tmp_path / "source.json")
    claims = _workload_claims()
    state = local_guard_check(
        _config(claims),
        {"gpu_uuids": NVLE_GPUS},
        nvml=fake_nvml(json.loads(json.dumps(VECTORS["nvle-compliant"]["nvml"])), []),
        inventory_reader=lambda: _inventory(claims),
    )
    assert state.multi_gpu_mode == "nvle"


class _FakeClock:
    def __init__(self):
        self.now = 0.0

    async def sleep(self, seconds):
        self.now += seconds
        await asyncio.sleep(0)


async def _guard_ticks(
    clock: _FakeClock, check, interval: float = 60.0, max_ticks: int = 5
):
    """The shape of the registrar's guard loop: tick, then the local check.

    Bounded, so a guard that never refuses fails the test instead of hanging it.
    """

    for _tick in range(max_ticks):
        await clock.sleep(interval)
        await asyncio.to_thread(check)
    raise AssertionError(f"the guard never refused within {max_ticks} ticks")


@pytest.fixture
def no_network(monkeypatch):
    opened = []

    def refuse(self, *args, **kwargs):
        opened.append(type(self).__name__)
        raise AssertionError("the local guard never opens an HTTP client")

    monkeypatch.setattr(httpx.AsyncClient, "__init__", refuse)
    monkeypatch.setattr(httpx.Client, "__init__", refuse)
    return opened


def test_the_guard_raises_within_one_tick_when_a_switch_leaves_locked(no_network):
    """A PPCIe switch leaving TNVL 3 at t=90 fails the guard at the t=120 tick."""

    clock = _FakeClock()
    claims = _workload_claims(PPCIE_GPUS, profile="h200-8gpu")
    source = _source(mode="protected-pcie", count=4, profile="h200-8gpu")
    vector = VECTORS["protected-pcie-compliant"]

    def switch_reader(expected_count):
        statuses = [3, 3, 3, 3] if clock.now < 90 else [3, 3, 1, 3]
        return [
            {"uuid": uuid, "tnvl_status": status}
            for uuid, status in zip(SWITCHES, statuses)
        ]

    def check():
        local_guard_check(
            _config(claims),
            {"gpu_uuids": list(PPCIE_GPUS)},
            source=source,
            nvml=fake_nvml(json.loads(json.dumps(vector["nvml"])), []),
            nvswitch_reader=switch_reader,
            inventory_reader=lambda: _inventory(claims),
        )

    with pytest.raises(
        GpuCcStateError, match=f"NVSwitch {SWITCHES[2]} TNVL status is 1"
    ):
        asyncio.run(_guard_ticks(clock, check))
    assert clock.now == 120
    assert no_network == []


def test_the_guard_raises_within_one_tick_when_a_gpu_drops_nvle(no_network):
    """One GPU's isNvleEnabled dropping to 0 at t=90 fails the t=120 tick."""

    clock = _FakeClock()
    claims = _workload_claims()
    spec = json.loads(json.dumps(VECTORS["nvle-compliant"]["nvml"]))
    spec["nvlink_info"][NVLE_GPUS[3]] = lambda: {
        "isNvleEnabled": 1 if clock.now < 90 else 0
    }

    def check():
        local_guard_check(
            _config(claims),
            {"gpu_uuids": list(NVLE_GPUS)},
            source=_source(),
            nvml=fake_nvml(spec, []),
            inventory_reader=lambda: _inventory(claims),
        )

    with pytest.raises(GpuCcStateError, match=f"GPU {NVLE_GPUS[3]} NVLink encryption"):
        asyncio.run(_guard_ticks(clock, check))
    assert clock.now == 120
    assert no_network == []


# --- measured image and lock ---------------------------------------------------------------


def test_the_guest_lock_pins_an_nvml_binding_with_the_nvlink_info_api():
    """The guest virtualenv's ``src/poetry.lock`` (the one the measured image installs) pins
    ``nvidia-ml-py`` >= 13.580.82, the lowest version verified to carry
    ``NVML_CC_SYSTEM_MULTIGPU_NVLE``, ``c_nvmlNvLinkInfo_v1_t`` and ``nvmlDeviceGetNvLinkInfo``; a
    missing lock or entry fails."""

    lock = REPO_ROOT / "src/poetry.lock"
    assert lock.is_file(), "the guest src/poetry.lock is missing"
    blocks = lock.read_text(encoding="utf-8").split("[[package]]")
    versions = [
        re.search(r'^version = "([^"]+)"$', block, re.MULTILINE).group(1)
        for block in blocks
        if re.search(r'^name = "nvidia-ml-py"$', block, re.MULTILINE)
    ]
    assert len(versions) == 1, "the guest lock pins no (or more than one) nvidia-ml-py"
    assert tuple(int(part) for part in versions[0].split(".")[:3]) >= (13, 580, 82)
    install = (
        REPO_ROOT / "ansible/guest/roles/guest-services/tasks/install-guest-services.yml"
    ).read_text(encoding="utf-8")
    # The pip install lives in install-guest-runtime.yml, which install-guest-services.yml
    # includes (unless the pinned-runtime play already ran it).
    runtime = (
        REPO_ROOT / "ansible/guest/roles/guest-services/tasks/install-guest-runtime.yml"
    ).read_text(encoding="utf-8")
    assert "include_tasks: install-guest-runtime.yml" in install
    assert "- poetry.lock" in install
    assert "--require-hashes" in runtime


def test_the_module_imports_nothing_that_imports_it_back():
    """``GpuCcStateError`` lives here so ``gpu_devices`` can import it (no cycle)."""

    source = (REPO_ROOT / "src/chutes-agent/chutes_agent/gpu_cc_state.py").read_text(
        encoding="utf-8"
    )
    assert not re.search(
        r"^from chutes_agent\.gpu_devices import", source, re.MULTILINE
    )
    assert not re.search(
        r"^from chutes_agent\.registration import", source, re.MULTILINE
    )
