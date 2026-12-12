"""The measured guest side of HGX sub-baseboard tenancy.

The build-time artifact source writes each profile's effective mode (``none`` for ``spt``, ``nvle``
for ``partitioned``) and never the tenancy itself; the boot gate's ``none``-record rule refuses a
claimed GPU that is not PCIe-only but reports its NVLink fabric registration complete. Synthetic
inputs only.
"""

from __future__ import annotations

import copy
import ctypes
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for _path in (REPO_ROOT / "host-tools" / "scripts",):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from chutes.guest import gpu_tdx_profiles as loader  # noqa: E402
from chutes_agent import gpu_cc_state, gpu_devices  # noqa: E402
from chutes_agent.gpu_devices import (  # noqa: E402
    GpuDeviceGateError,
    parse_nvidia_inventory,
    validate_devices,
)

FIXTURES = REPO_ROOT / "tests" / "fixtures"
VECTORS = FIXTURES / "gpu_fabric_tenancy_vectors_v1.json"


def _script(name: str, module: str):
    spec = importlib.util.spec_from_file_location(
        module, REPO_ROOT / "guest-tools" / "scripts" / name
    )
    loaded = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(loaded)
    return loaded


artifact_source = _script("gpu-artifact-source.py", "fabric_tenancy_test_artifact_source")


def _render(contract_path: Path, tmp_path: Path) -> dict:
    build_inputs = tmp_path / "build-inputs.json"
    build_inputs.write_bytes(b"{}\n")
    manifest = tmp_path / "source-manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "schema": "chutes.gpu-source-manifest",
                "source_identity": "1.14.0",
                "build_inputs_sha256": hashlib.sha256(b"{}\n").hexdigest(),
                "launch_public_key_id": "a" * 64,
                "launch_public_key_epoch": 1,
            }
        )
    )
    return artifact_source.render(
        contract_path,
        manifest,
        build_inputs,
        source_identity="1.14.0",
        nvidia_driver_version="595.71.05",
        nvidia_container_toolkit_version="1.19.1-1",
        debug_console=False,
        serial_journal=False,
    )


def _record(status: str, mode: str, identifier: str) -> dict:
    return {
        "status": status,
        "multi_gpu_mode": mode,
        "nvswitch_count": 4 if mode == "protected-pcie" else 0,
        "expected_gpu_identifiers": [identifier],
    }


def test_the_committed_contract_records_carry_the_effective_tenancy_modes(tmp_path):
    document = _render(loader.PLATFORM_PROFILE_PATH, tmp_path)
    assert document["version"] == 3 and document["tee_type"] == "tdx"
    assert document["profiles"] == {
        "b200-8gpu": _record("inactive", "nvle", "b200"),
        "b300-8gpu": _record("inactive", "nvle", "b300"),
        "h200-8gpu": _record("inactive", "protected-pcie", "h200"),
        "rtxpro6000-8gpu": _record("inactive", "none", "rtxpro6000"),
        "rtxpro6000se-8gpu-008": _record("active", "none", "rtxpro6000"),
        # Spt -> none, partitioned -> nvle; the tenancy itself is not recorded.
        "b200-8gpu-part": _record("inactive", "nvle", "b200"),
        "b200-8gpu-spt": _record("inactive", "none", "b200"),
        "b300-8gpu-part": _record("inactive", "nvle", "b300"),
        "b300-8gpu-spt": _record("inactive", "none", "b300"),
        "h200-8gpu-spt": _record("inactive", "none", "h200"),
    }
    assert all(
        "fabric_tenancy" not in record for record in document["profiles"].values()
    )


def test_every_valid_tenancy_vector_records_its_effective_mode(tmp_path):
    vectors = json.loads(VECTORS.read_bytes())
    by_id: dict[str, dict] = {}
    for vector in vectors["profiles"]:
        if vector["valid"]:
            by_id.setdefault(vector["profile"]["profile_id"], vector)
    contract = {
        "schema": "chutes.gpu-platform-profile-contract.v1",
        "version": 1,
        "profiles": sorted(
            (copy.deepcopy(vector["profile"]) for vector in by_id.values()),
            key=lambda item: item["profile_id"],
        ),
        "unsupported_profiles": [],
    }
    path = tmp_path / "contract.json"
    path.write_bytes(loader.canonical_profile_bytes(contract))
    document = _render(path, tmp_path)
    for profile_id, vector in by_id.items():
        profile = vector["profile"]
        mode = vector["effective_multi_gpu_mode"]
        assert document["profiles"][profile_id] == {
            "status": profile["status"],
            "multi_gpu_mode": mode,
            "nvswitch_count": (
                profile["nvswitch_count"] if mode == "protected-pcie" else 0
            ),
            "expected_gpu_identifiers": [profile["gpu_identifier"]],
        }, profile_id
        if profile.get("fabric_tenancy") == "spt":
            assert document["profiles"][profile_id]["multi_gpu_mode"] == "none"


def test_the_artifact_source_refuses_a_tenancy_it_cannot_read(tmp_path):
    for value, message in (
        ("shared", "spt or partitioned"),
        ("exclusive", "spt or partitioned"),
    ):
        profile = {
            "profile_id": "b200-8gpu",
            "model": "NVIDIA B200",
            "gpu_identifier": "b200",
            "status": "inactive",
            "pcie_only": False,
            "fabric_manager_required": True,
            "fabric_tenancy": value,
            "candidate_gpu_counts": [8],
            "shapes": [],
        }
        with pytest.raises(ValueError, match=message):
            artifact_source.effective_multi_gpu_mode(profile)
    # A SEV-SNP document's profile never carries a tenancy.
    snp = json.loads(
        (
            REPO_ROOT
            / "host-tools/scripts/chutes/guest/gpu-platform-launch-profiles.sev-snp.json"
        ).read_bytes()
    )
    for profile in snp["profiles"]:
        profile["fabric_tenancy"] = "spt"
    path = tmp_path / "snp.json"
    path.write_bytes(loader.canonical_profile_bytes(snp))
    with pytest.raises(ValueError, match="no fabric tenancy"):
        _render(path, tmp_path)


# --- The none-record fabric rule -----------------------------

UUIDS = [f"GPU-00000000-0000-0000-0000-{index:012x}" for index in range(1, 3)]
BDFS = [f"0000:{index:02x}:00.0" for index in range(1, 3)]
MODELS = {
    "h200": "NVIDIA H200",
    "b200": "NVIDIA B200",
    "b300": "NVIDIA B300 SXM6 AC",
    "unknown": "NVIDIA Hypothetical X1",
    "rtxpro6000": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
}


def _gate_inputs(identifier: str, *, mode: str = "none"):
    inventory = parse_nvidia_inventory(
        "\n".join(
            f"{bdf}, {uuid}, 595.71.05, {MODELS[identifier]}"
            for bdf, uuid in zip(BDFS, UUIDS, strict=True)
        )
    )
    expected = "x1" if identifier == "unknown" else identifier
    claims = {
        "gpu_bdfs": BDFS,
        "gpu_uuids": UUIDS,
        "gpu_identifiers": [expected, expected],
        "gpu_profile_id": "tenancy-test",
    }
    source = {
        "nvidia_driver_version": "595.71.05",
        "profiles": {
            "tenancy-test": {
                "status": "active",
                "multi_gpu_mode": mode,
                "nvswitch_count": 4 if mode == "protected-pcie" else 0,
                "expected_gpu_identifiers": [expected],
            }
        },
    }
    return claims, source, inventory


@pytest.mark.parametrize("identifier", ["h200", "b200", "b300", "unknown"])
@pytest.mark.parametrize("status", ["Success", "NVML_SUCCESS", "success"])
def test_a_registered_fabric_on_a_non_pcie_only_gpu_refuses_a_none_record(
    identifier, status
):
    claims, source, inventory = _gate_inputs(identifier)
    fabric = {UUIDS[0]: ("N/A", "N/A"), UUIDS[1]: ("Completed", status)}
    with pytest.raises(GpuDeviceGateError) as refused:
        validate_devices(claims, source, inventory, fabric, fabric_manager_active=False)
    message = str(refused.value)
    assert UUIDS[1] in message and "'Completed'" in message and repr(status) in message


@pytest.mark.parametrize("identifier", ["h200", "b200", "b300", "unknown"])
@pytest.mark.parametrize(
    "value",
    [
        ("N/A", "N/A"),
        ("Not Supported", "N/A"),
        ("In Progress", "N/A"),
        ("Completed", "NVML_ERROR_UNKNOWN"),
        ("Completed", "Insufficient Resources"),
    ],
)
def test_every_other_fabric_value_passes(identifier, value):
    claims, source, inventory = _gate_inputs(identifier)
    validate_devices(
        claims,
        source,
        inventory,
        {uuid: value for uuid in UUIDS},
        fabric_manager_active=False,
    )


def test_the_pcie_only_rtx_pro_6000_never_reaches_the_rule():
    claims, source, inventory = _gate_inputs("rtxpro6000")
    for fabric in ({}, {uuid: ("Completed", "Success") for uuid in UUIDS}):
        validate_devices(claims, source, inventory, fabric, fabric_manager_active=False)


def _workload_gate_inputs(identifier: str):
    """An ``spt`` guest's per-workload claims: signed-claims schema, guest slot map, profile_id."""

    from chutes_agent.gpu_workload_claims import WORKLOAD_CLAIMS_SCHEMA

    expected = "x1" if identifier == "unknown" else identifier
    inventory = parse_nvidia_inventory(
        f"0000:81:00.0, {UUIDS[0]}, 595.71.05, {MODELS[identifier]}"
    )
    claims = {
        "schema": WORKLOAD_CLAIMS_SCHEMA,
        # Physical host BDFs; the guest sees the shape's slot plan (never host BDFs).
        "gpu_bdfs": ["0000:17:00.0"],
        "gpu_uuids": [UUIDS[0]],
        "expected_guest_pci_slots": ["0000:81:00.0"],
        "gpu_identifiers": [expected],
        "profile_id": "tenancy-test-1gpu",
    }
    source = {
        "nvidia_driver_version": "595.71.05",
        "profiles": {
            "tenancy-test-1gpu": {
                "status": "active",
                "multi_gpu_mode": "none",
                "nvswitch_count": 0,
                "expected_gpu_identifiers": [expected],
            }
        },
    }
    return claims, source, inventory


@pytest.mark.parametrize("identifier", ["h200", "b200", "b300", "unknown"])
def test_the_rule_holds_on_the_per_workload_lineage_of_an_spt_tile(identifier):
    """The rule holds through per-workload claims: it sits after the lineage dispatch, so an
    ``spt`` TD's per-workload claims reach it as the V1 reservation claims do.
    """

    claims, source, inventory = _workload_gate_inputs(identifier)
    completed = {UUIDS[0]: ("Completed", "Success")}
    with pytest.raises(GpuDeviceGateError) as refused:
        validate_devices(
            claims, source, inventory, completed, fabric_manager_active=False
        )
    assert UUIDS[0] in str(refused.value) and "'Completed'" in str(refused.value)
    validate_devices(
        claims,
        source,
        inventory,
        {UUIDS[0]: ("N/A", "N/A")},
        fabric_manager_active=False,
    )


def test_the_per_workload_lineage_exempts_the_pcie_only_rtx_pro_6000():
    claims, source, inventory = _workload_gate_inputs("rtxpro6000")
    validate_devices(
        claims,
        source,
        inventory,
        {UUIDS[0]: ("Completed", "Success")},
        fabric_manager_active=False,
    )


@pytest.mark.parametrize("identifier", ["h200", "b200"])
def test_nvle_and_protected_pcie_records_keep_their_rules(identifier):
    completed = {uuid: ("Completed", "Success") for uuid in UUIDS}
    claims, source, inventory = _gate_inputs(identifier, mode="nvle")
    validate_devices(claims, source, inventory, completed, fabric_manager_active=False)
    with pytest.raises(GpuDeviceGateError, match="fabric is not ready"):
        validate_devices(claims, source, inventory, {}, fabric_manager_active=False)
    claims, source, inventory = _gate_inputs(identifier, mode="protected-pcie")
    validate_devices(claims, source, inventory, completed, fabric_manager_active=True)
    with pytest.raises(GpuDeviceGateError, match="fabric is not ready"):
        validate_devices(claims, source, inventory, {}, fabric_manager_active=True)


class _Settings(ctypes.Structure):
    _fields_ = [
        ("environment", ctypes.c_uint),
        ("ccFeature", ctypes.c_uint),
        ("devToolsMode", ctypes.c_uint),
        ("multiGpuMode", ctypes.c_uint),
    ]


class _RecordingNvml:
    """Every NVML attribute the reader touches, recorded in order."""

    NVML_SUCCESS = 0

    def __init__(self):
        self.calls: list[str] = []

    def __getattr__(self, name):
        raise AssertionError(f"unexpected NVML call {name}")

    def nvmlInit(self):
        self.calls.append("nvmlInit")

    def nvmlShutdown(self):
        self.calls.append("nvmlShutdown")

    def nvmlSystemGetConfComputeState(self):
        self.calls.append("nvmlSystemGetConfComputeState")
        return SimpleNamespace(environment=1, ccFeature=1, devToolsMode=0)

    def c_nvmlSystemConfComputeSettings_v1_t(self):
        self.calls.append("c_nvmlSystemConfComputeSettings_v1_t")
        return _Settings()

    def nvmlSystemGetConfComputeSettings(self, settings_ref):
        self.calls.append("nvmlSystemGetConfComputeSettings")
        settings = settings_ref._obj
        settings.environment, settings.ccFeature, settings.devToolsMode = 1, 1, 0
        return 0

    def nvmlSystemGetConfComputeGpusReadyState(self):
        self.calls.append("nvmlSystemGetConfComputeGpusReadyState")
        return 0


def test_a_none_record_makes_no_new_nvml_or_nvidia_smi_call(monkeypatch):
    # The rule reuses the stage gpu.fabric read: validate_devices runs no command at all.
    def forbidden(*_args, **_kwargs):
        raise AssertionError("validate_devices must run no command")

    monkeypatch.setattr(gpu_devices, "_run", forbidden)
    monkeypatch.setattr(gpu_devices.subprocess, "run", forbidden)
    claims, source, inventory = _gate_inputs("h200")
    validate_devices(
        claims,
        source,
        inventory,
        {uuid: ("N/A", "N/A") for uuid in UUIDS},
        fabric_manager_active=False,
    )
    # The reader for a none record (an spt record's mode) makes no
    # NVLink-info or per-device call, only the system CC reads.
    nvml = _RecordingNvml()
    gpu_cc_state.read_guest_cc_state(
        multi_gpu_mode="none", nvswitch_count=0, gpu_uuids=UUIDS, nvml=nvml
    )
    assert nvml.calls == [
        "nvmlInit",
        "nvmlSystemGetConfComputeState",
        "c_nvmlSystemConfComputeSettings_v1_t",
        "nvmlSystemGetConfComputeSettings",
        "nvmlSystemGetConfComputeGpusReadyState",
        "nvmlShutdown",
    ]


def test_the_pcie_only_identifiers_are_the_committed_contracts():
    document = json.loads(loader.PLATFORM_PROFILE_PATH.read_bytes())
    committed = {
        profile["gpu_identifier"]
        for profile in document["profiles"]
        if profile.get("pcie_only") is True
    }
    assert committed, "the committed contract has no pcie_only profile"
    assert gpu_devices.PCIE_ONLY_GPU_IDENTIFIERS == committed
