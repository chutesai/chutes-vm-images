"""The shipped platform profile contract and its fail-closed loader."""

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest
from chutes.guest.gpu_tdx_profiles import (
    MANAGEMENT_MODES,
    PLATFORM_MANAGEMENT_MODES,
    PLATFORM_PROFILE_PATH,
    canonical_profile_bytes,
    effective_multi_gpu_mode,
    load_gpu_platform_profile_contract,
    load_gpu_tdx_launch_contract,
    platform_guest_numa_layout,
    platform_guest_pci_slot_map,
    platform_numa_layouts,
    platform_shape_id,
)

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests/fixtures/gpu_platform_profile_contract_v1.json"
# The wire fixture's digest.
FIXTURE_SHA256 = "7e8020befa88990afe9c19dfb0b37e77e9c3603a515a7dfc5298e7299bb279f2"


def _write_contract(tmp_path, document, name="contract.json"):
    path = tmp_path / name
    path.write_bytes(canonical_profile_bytes(document))
    return path


# The shipped GPU platform contract. For an HGX H200 host with 128 threads and 2 TiB it admits the
# protected-pcie TDX profile ``h200-8gpu`` (one 8-GPU shape) and the single-GPU profile
# ``h200-8gpu-spt`` (one GPU per TD, one shape per half of the board), and keeps the
# generic RTX, the RTX PRO 6000 TDX profile ``rtxpro6000se-8gpu-008`` (inactive), B200, the nvle B300
# and the other four fabric-tenancy identities inactive; no profile is listed unsupported. The wire
# fixture keeps its own bytes.
SHIPPED_CONTRACT_SHA256 = (
    "8b5763136a39dd5efce1a3b09a06597b27f54cac820fb313133aea929e1f6ff5"
)
ACTIVE_PROFILE_ID = "h200-8gpu"
# One host image serves both: eight GPUs in one TD, or one GPU per TD.
ACTIVE_PROFILE_IDS = ("h200-8gpu", "h200-8gpu-spt")
# The contract as it shipped while ``rtxpro6000se-8gpu-008`` was the active profile (its two 1-GPU
# shapes), byte-frozen: the RTX PRO 6000 TDX tests below read that profile from this copy.
RTXPRO_1GPU_CONTRACT = (
    ROOT / "tests/fixtures/gpu_platform_profile_contract_rtxpro_1gpu_v1.json"
)
RTXPRO_1GPU_CONTRACT_SHA256 = (
    "fe0ec67a01657959044a11597883da8ebfcda63d81cdc074050bd37b33ed3e96"
)
# The RTX PRO 6000 TDX profile offers only its two 1-GPU (SPT) shapes. NVIDIA's R595 matrix
# lists the RTX PRO 6000 Blackwell Server Edition for single-GPU passthrough only, and its
# 595.71.05 driver reports the NVLE multi-GPU mode for any CVM holding more than one CC-enabled
# GB202 GPU, which posture ``none`` refuses. The profile's 22 multi-GPU layouts exist only in
# this test-local contract copy (never installed, never a release input): the NUMA-split
# builder serves multi-GPU layouts, so the tests that check it on them keep their values.
MULTI_GPU_CONTRACT = (
    ROOT / "tests/fixtures/gpu_platform_profile_contract_retired_multi_gpu_v1.json"
)
MULTI_GPU_CONTRACT_SHA256 = (
    "f8c7903c722b20c087fa8ab7704c05c99cb9a611519c5f82add59734ce9b296f"
)
RTXPRO_TDX_PROFILE_ID = "rtxpro6000se-8gpu-008"
RTXPRO_TDX_1GPU_SHAPE_IDS = (
    "rtxpro6000se-8gpu-008-1gpu-n0",
    "rtxpro6000se-8gpu-008-1gpu-n1",
)


def _rtxpro_1gpu_contract():
    """The byte-frozen contract whose active profile is the RTX PRO 6000 TDX profile."""

    raw = RTXPRO_1GPU_CONTRACT.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == RTXPRO_1GPU_CONTRACT_SHA256
    return load_gpu_platform_profile_contract(RTXPRO_1GPU_CONTRACT)


def _multi_gpu_rtxpro_tdx_profile():
    """The RTX PRO 6000 TDX profile with all 24 layouts, from the test-local copy."""

    raw = MULTI_GPU_CONTRACT.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == MULTI_GPU_CONTRACT_SHA256
    profile = load_gpu_platform_profile_contract(MULTI_GPU_CONTRACT).by_id(
        RTXPRO_TDX_PROFILE_ID
    )
    assert len(profile.shapes) == 24
    return profile


def test_shipped_platform_contract_posture_is_pinned():
    shipped = PLATFORM_PROFILE_PATH.read_bytes()
    assert hashlib.sha256(shipped).hexdigest() == SHIPPED_CONTRACT_SHA256
    # The wire fixture is byte-frozen and differs from the shipped contract.
    assert hashlib.sha256(FIXTURE.read_bytes()).hexdigest() == FIXTURE_SHA256
    assert shipped != FIXTURE.read_bytes()
    # The multi-GPU contract is a test-local copy, never the shipped bytes.
    multi_gpu = MULTI_GPU_CONTRACT.read_bytes()
    assert hashlib.sha256(multi_gpu).hexdigest() == MULTI_GPU_CONTRACT_SHA256
    assert shipped != multi_gpu
    contract = load_gpu_platform_profile_contract()
    assert contract.canonical_bytes == shipped
    assert contract.digest_sha256 == SHIPPED_CONTRACT_SHA256
    statuses = {profile.profile_id: profile.status for profile in contract.profiles}
    assert statuses == {
        profile_id: "active" if profile_id in ACTIVE_PROFILE_IDS else "inactive"
        for profile_id in (
            "b200-8gpu",
            "b200-8gpu-part",
            "b200-8gpu-spt",
            "b300-8gpu",
            "b300-8gpu-part",
            "b300-8gpu-spt",
            "h200-8gpu",
            "h200-8gpu-spt",
            "rtxpro6000-8gpu",
            "rtxpro6000se-8gpu-008",
        )
    }
    # The inactive RTX PRO 6000 TDX profile keeps its identity, with no shape.
    inactive = next(
        profile
        for profile in contract.profiles
        if profile.profile_id == RTXPRO_TDX_PROFILE_ID
    )
    assert inactive.shapes == ()
    with pytest.raises(ValueError, match="inactive"):
        contract.by_id(RTXPRO_TDX_PROFILE_ID)
    # The RTX PRO 6000 copy differs from the shipped contract.
    assert RTXPRO_1GPU_CONTRACT.read_bytes() != shipped
    assert _rtxpro_1gpu_contract().by_id(RTXPRO_TDX_PROFILE_ID).status == "active"
    # The inactive generic profile keeps its structural data but can never
    # admit: profile lookup and every shape lookup fail closed.
    with pytest.raises(ValueError, match="inactive"):
        contract.by_id("rtxpro6000-8gpu")
    generic = next(
        profile
        for profile in contract.profiles
        if profile.profile_id == "rtxpro6000-8gpu"
    )
    # The inactive identity ships shapeless: the loader forbids inactive profiles
    # from carrying admitted shapes, so no measured value exists under it.
    assert generic.shapes == ()
    with pytest.raises(ValueError, match="inactive"):
        generic.shape_for("rtxpro6000-8gpu-1gpu-n0")


def test_platform_contract_exposes_shapes_with_derived_per_shape_fw_cfg():
    contract = load_gpu_platform_profile_contract(FIXTURE)
    rtx = contract.by_id("rtxpro6000-8gpu")
    assert rtx.management_modes == PLATFORM_MANAGEMENT_MODES == ("platform",)
    assert rtx.fabric_manager_required is False
    assert rtx.pcie_only is True
    # One shape per admitted (GPU count, host-node layout) on the 4+4 host.
    assert [shape.gpu_count for shape in rtx.shapes] == [
        1,
        1,
        2,
        2,
        2,
        4,
        4,
        4,
        4,
        4,
        8,
    ]
    assert [shape.shape_id for shape in rtx.shapes] == [
        platform_shape_id("rtxpro6000-8gpu", layout)
        for count in (1, 2, 4, 8)
        for layout in platform_numa_layouts(count, (4, 4))
    ]
    two = rtx.shape_for("rtxpro6000-8gpu-2gpu-n01")
    assert two.gpu_count == 2
    assert two.vcpus == 28
    assert two.memory_mib == 229376
    assert two.scratch_gb == 700
    assert two.mmio64_mib == 262144
    assert two.gpu_numa_nodes == (0, 1)
    assert two.guest_pci_slot_map == ("0000:81:00.0", "0000:a1:00.0")
    assert two.guest_pci_slot_map == platform_guest_pci_slot_map((0, 1))
    assert rtx.shape_for_layout([0, 1]) is two
    assert rtx.shape_for("rtxpro6000-8gpu-2gpu-n00").guest_pci_slot_map == (
        "0000:81:00.0",
        "0000:82:00.0",
    )
    assert two.fw_cfg == (
        "name=opt/ovmf/X-PciMmio64Mb1,string=131072",
        "name=opt/ovmf/X-PciMmio64Mb2,string=131072",
    )
    assert two.measurement_name == "gpu-platform-tdx-1.12.0-rtxpro6000-8gpu-2gpu-n01"

    b200 = contract.by_id("b200-8gpu")
    assert b200.fabric_manager_required is True
    assert b200.pcie_only is False
    (eight,) = b200.shapes
    assert eight.shape_id == "b200-8gpu-8gpu-n00001111"
    assert eight.fw_cfg == tuple(
        f"name=opt/ovmf/X-PciMmio64Mb{index},string=262144" for index in range(1, 9)
    )
    assert eight.guest_pci_slot_map == platform_guest_pci_slot_map([0] * 4 + [1] * 4)


def test_rtxpro_tdx_shapes_carry_the_per_gpu_application_budget():
    from chutes.guest.native_resource_candidate import legacy_application_budget

    profile = _rtxpro_1gpu_contract().by_id("rtxpro6000se-8gpu-008")
    for shape in profile.shapes:
        expected = legacy_application_budget(
            guest_vcpus=112,
            guest_memory_bytes=896 * 1024**3,
            total_gpus=8,
            gpu_vram_bytes=96 * 1024**3,
            workload_gpu_count=shape.gpu_count,
            seedless=True,
        )
        assert (
            shape.document["application_cpu_millis"]
            == expected["application_cpu_millis"]
        )
        assert (
            shape.document["application_memory_bytes"]
            == expected["application_memory_bytes"]
        )
        assert shape.document["cache_bytes"] == 500 * 1024**3
        assert shape.scratch_gb == max(2048, 350 * shape.gpu_count)
        assert shape.vcpus == 14 * shape.gpu_count
        assert shape.memory_mib == 114688 * shape.gpu_count


# The H200 host the active profile is sized for: an HGX H200 board (four GPUs on each of two host
# NUMA nodes, four NVSwitches), 2 x 64 threads and 2048 GiB installed, of which MemTotal keeps at
# least 2000 GiB, and one 3.84 TB data disk (3576 GiB). The L0's slot budget keeps 4 threads and
# 8 GiB for the L0 and 4 vCPUs and 8 GiB (plus 4 GiB of QEMU overhead) for the storage TD, and charges
# each GPU TD 4 GiB of QEMU overhead beside its memory. The storage TD's disk is its 40 GiB scratch
# and a 1000 GiB data volume, of which three quarters hold model images.
H200_HOST_THREADS = 128
H200_HOST_MEMORY_GIB = 2000
H200_DATA_DISK_GIB = 3576
H200_L0_RESERVE = (4, 8)
H200_STORAGE_TD = (4, 8 + 4, 40 + 1000)
H200_TD_OVERHEAD_GIB = 4
# The per-GPU unit (one TD per GPU, all eight at once) and the whole-board TD; the native
# application budget of every shape is the whole-board worker's per-GPU share.
H200_UNIT = (14, 224 * 1024)
H200_BOARD = (120, 8 * 224 * 1024)
H200_SWITCH_SLOTS = tuple(f"0000:c{index}:00.0" for index in range(1, 5))


def test_the_active_h200_shapes_fit_the_host_budget():
    from chutes.guest.native_resource_candidate import legacy_application_budget

    profile = load_gpu_platform_profile_contract().by_id(ACTIVE_PROFILE_ID)
    assert profile.gpu_identifier == "h200"
    whole_board = effective_multi_gpu_mode(profile) == "protected-pcie"
    count = 8 if whole_board else 1
    concurrent = 1 if whole_board else 8
    assert profile.candidate_gpu_counts == (count,)
    assert [shape.shape_id for shape in profile.shapes] == [
        platform_shape_id(profile.profile_id, layout)
        for layout in platform_numa_layouts(count, (4, 4))
    ]
    for shape in profile.shapes:
        assert shape.gpu_count == count
        assert (shape.vcpus, shape.memory_mib) == (
            H200_BOARD if whole_board else H200_UNIT
        )
        assert shape.mmio64_mib == 262144 * count
        assert shape.fw_cfg == tuple(
            f"name=opt/ovmf/X-PciMmio64Mb{index},string=262144"
            for index in range(1, count + 1)
        )
        assert shape.guest_pci_slot_map == platform_guest_pci_slot_map(
            shape.gpu_numa_nodes
        )
        assert shape.guest_nvswitch_slot_map == (
            H200_SWITCH_SLOTS if whole_board else ()
        )
        assert shape.measurement_name == f"gpu-platform-tdx-1.14.0-{shape.shape_id}"
        expected = legacy_application_budget(
            guest_vcpus=H200_BOARD[0],
            guest_memory_bytes=H200_BOARD[1] * 1024**2,
            total_gpus=8,
            gpu_vram_bytes=141 * 1024**3,
            workload_gpu_count=count,
            seedless=True,
        )
        for key in ("application_cpu_millis", "application_memory_bytes"):
            assert shape.document[key] == expected[key]
        assert (shape.scratch_gb, shape.document["cache_bytes"]) == (
            (2048, 1536 * 1024**3) if whole_board else (384, 200 * 1024**3)
        )
        # Every concurrent TD fits the host's vCPU, memory and data-disk budgets.
        assert (
            concurrent * shape.vcpus + H200_L0_RESERVE[0] + H200_STORAGE_TD[0]
            <= H200_HOST_THREADS
        )
        assert (
            concurrent * (shape.memory_mib // 1024 + H200_TD_OVERHEAD_GIB)
            + H200_L0_RESERVE[1]
            + H200_STORAGE_TD[1]
            <= H200_HOST_MEMORY_GIB
        )
        assert concurrent * shape.scratch_gb + H200_STORAGE_TD[2] <= H200_DATA_DISK_GIB


def test_platform_numa_plan_primitives_are_exact_and_fail_closed():
    assert platform_guest_pci_slot_map([0]) == ("0000:81:00.0",)
    assert platform_guest_pci_slot_map([1]) == ("0000:a1:00.0",)
    assert platform_guest_pci_slot_map([0, 0, 0, 0, 1, 1, 1, 1]) == (
        "0000:81:00.0",
        "0000:82:00.0",
        "0000:83:00.0",
        "0000:84:00.0",
        "0000:a1:00.0",
        "0000:a2:00.0",
        "0000:a3:00.0",
        "0000:a4:00.0",
    )
    assert platform_guest_numa_layout(
        ["0000:81:00.0", "0000:82:00.0", "0000:a1:00.0"]
    ) == (
        0,
        0,
        1,
    )
    assert platform_numa_layouts(2, (4, 4)) == ((0, 0), (0, 1), (1, 1))
    assert platform_numa_layouts(8, (4, 4)) == ((0, 0, 0, 0, 1, 1, 1, 1),)
    assert platform_numa_layouts(5, (4, 4)) == (
        (0, 0, 0, 0, 1),
        (0, 0, 0, 1, 1),
        (0, 0, 1, 1, 1),
        (0, 1, 1, 1, 1),
    )
    assert platform_shape_id("p", [0, 0, 1]) == "p-3gpu-n001"
    for bad_map in (
        ["0000:01:00.0"],  # a flat root-port slot
        ["0000:82:00.0"],  # skipped rank
        ["0000:a1:00.0", "0000:81:00.0"],  # decreasing node order
        ["0000:c1:00.0"],  # bus beyond the second expander
        ["0000:81:01.0"],  # not device 0 function 0
        [],
    ):
        with pytest.raises(ValueError):
            platform_guest_numa_layout(bad_map)
    for bad_layout in ([], [1, 0], [2], [True], [0] * 32):
        with pytest.raises(ValueError):
            platform_guest_pci_slot_map(bad_layout)


def test_exact_count_admission_never_rounds_to_another_shape():
    rtx = load_gpu_platform_profile_contract(FIXTURE).by_id("rtxpro6000-8gpu")
    with pytest.raises(ValueError, match="never rounded"):
        rtx.shape_for("rtxpro6000-8gpu-3gpu-n000")
    with pytest.raises(ValueError, match="never rounded"):
        rtx.shape_for_layout([0, 0, 0])
    # A published count on an unpublished layout is not admitted either.
    with pytest.raises(ValueError, match="never rounded"):
        rtx.shape_for_layout([1, 1, 1, 1, 1])


def test_the_rtxpro_tdx_profile_admits_only_its_two_1gpu_shapes():
    contract = _rtxpro_1gpu_contract()
    inactive = [
        profile for profile in contract.profiles if profile.status == "inactive"
    ]
    assert [profile.profile_id for profile in inactive] == [
        "b200-8gpu",
        "b200-8gpu-part",
        "b200-8gpu-spt",
        "b300-8gpu",
        "b300-8gpu-part",
        "b300-8gpu-spt",
        "h200-8gpu",
        "h200-8gpu-spt",
        "rtxpro6000-8gpu",
    ]
    entry = contract.by_id("rtxpro6000se-8gpu-008")
    assert entry.fabric_manager_required is False
    assert entry.pcie_only is True
    # The 1-GPU count only, at both of its layouts on the profile's 4+4 host (one GPU on
    # either host node).
    assert entry.candidate_gpu_counts == (1,)
    expected_layouts = list(platform_numa_layouts(1, (4, 4)))
    assert expected_layouts == [(0,), (1,)]
    assert len(entry.shapes) == len(expected_layouts) == 2
    assert [shape.gpu_numa_nodes for shape in entry.shapes] == expected_layouts
    assert [shape.shape_id for shape in entry.shapes] == [
        platform_shape_id("rtxpro6000se-8gpu-008", layout)
        for layout in expected_layouts
    ]
    assert tuple(shape.shape_id for shape in entry.shapes) == RTXPRO_TDX_1GPU_SHAPE_IDS
    for shape in entry.shapes:
        count = shape.gpu_count
        assert count == 1
        assert shape.vcpus == 14 * count
        assert shape.memory_mib == 114688 * count
        assert shape.scratch_gb == max(2048, 350 * count)
        assert shape.mmio64_mib == 131072 * count
        assert shape.guest_pci_slot_map == platform_guest_pci_slot_map(
            shape.gpu_numa_nodes
        )
        assert shape.measurement_name == f"gpu-platform-tdx-1.12.0-{shape.shape_id}"
    assert set(entry.document) == {
        "profile_id",
        "model",
        "gpu_identifier",
        "status",
        "pcie_only",
        "fabric_manager_required",
        "candidate_gpu_counts",
        "shapes",
    }
    assert entry.shape_for("rtxpro6000se-8gpu-008-1gpu-n0").guest_pci_slot_map == (
        "0000:81:00.0",
    )
    assert entry.shape_for_layout([1]).shape_id == "rtxpro6000se-8gpu-008-1gpu-n1"
    # Every multi-GPU layout is refused, never rounded.
    for count in range(2, 9):
        for layout in platform_numa_layouts(count, (4, 4)):
            with pytest.raises(ValueError, match="never rounded"):
                entry.shape_for_layout(layout)
            with pytest.raises(ValueError, match="never rounded"):
                entry.shape_for(platform_shape_id("rtxpro6000se-8gpu-008", layout))


def test_rtxpro_tdx_restriction_keeps_its_1gpu_shapes_byte_for_byte():
    """The RTX PRO 6000 1-GPU contract differs from the multi-GPU copy only in the RTX PRO 6000 TDX
    profile's candidate counts and its 22 multi-GPU shapes.

    Every other profile, every top-level key and both 1-GPU shapes are equal to the copy's,
    value for value.
    """

    shipped = json.loads(RTXPRO_1GPU_CONTRACT.read_bytes())
    multi_gpu_raw = MULTI_GPU_CONTRACT.read_bytes()
    assert hashlib.sha256(multi_gpu_raw).hexdigest() == MULTI_GPU_CONTRACT_SHA256
    multi_gpu = json.loads(multi_gpu_raw)
    assert {key: value for key, value in shipped.items() if key != "profiles"} == {
        key: value for key, value in multi_gpu.items() if key != "profiles"
    }
    before = {item["profile_id"]: item for item in multi_gpu["profiles"]}
    after = {item["profile_id"]: item for item in shipped["profiles"]}
    assert list(after) == list(before)
    for profile_id, profile in before.items():
        if profile_id != RTXPRO_TDX_PROFILE_ID:
            assert after[profile_id] == profile, profile_id
    old, new = before[RTXPRO_TDX_PROFILE_ID], after[RTXPRO_TDX_PROFILE_ID]
    unchanged = set(old) - {"candidate_gpu_counts", "shapes"}
    assert set(new) == set(old)
    assert {key: new[key] for key in unchanged} == {key: old[key] for key in unchanged}
    assert old["candidate_gpu_counts"] == list(range(1, 9))
    assert new["candidate_gpu_counts"] == [1]
    assert new["shapes"] == [
        shape for shape in old["shapes"] if shape["gpu_count"] == 1
    ]
    assert [shape["shape_id"] for shape in new["shapes"]] == list(
        RTXPRO_TDX_1GPU_SHAPE_IDS
    )
    assert len(old["shapes"]) - len(new["shapes"]) == 22
    assert _multi_gpu_rtxpro_tdx_profile().status == "active"


def test_platform_contract_ships_zero_rendered_measurement_identities():
    """A contract-level "active" status renders no measurement identity: no measurement name the
    platform contract declares is in a committed measurement manifest.
    """

    contract = load_gpu_platform_profile_contract()
    declared = {
        shape.measurement_name
        for profile in contract.profiles
        for shape in profile.shapes
    }
    assert declared, "the platform contract must declare measurement names"
    committed_manifests = [
        *(ROOT / "ansible/guest/roles/rtmr3-measure/files").glob("*.json"),
        *(ROOT / "guest-tools/build-inputs").glob("*.json"),
    ]
    assert committed_manifests
    for manifest in committed_manifests:
        raw = manifest.read_text()
        for name in sorted(declared):
            assert name not in raw, (
                f"{manifest.name} renders {name}: platform measurement "
                "identities may only appear via deliberate "
                "hardware qualification"
            )


def test_b300_profile_is_inactive_and_admits_no_shapes():
    # b300-8gpu ships inactive (zero shapes); activating it is a contract change.
    # No profile is listed unsupported.
    contract = load_gpu_platform_profile_contract()
    assert contract.unsupported_profiles == ()
    assert contract.document["unsupported_profiles"] == []
    with pytest.raises(ValueError, match="b300-8gpu is inactive"):
        contract.by_id("b300-8gpu")
    b300 = next(
        profile for profile in contract.profiles if profile.profile_id == "b300-8gpu"
    )
    assert b300.document == {
        "candidate_gpu_counts": [8],
        "fabric_manager_required": True,
        "gpu_identifier": "b300",
        "model": "NVIDIA B300",
        "pcie_only": False,
        "profile_id": "b300-8gpu",
        "shapes": [],
        "status": "inactive",
    }
    assert b300.shapes == ()
    assert (b300.multi_gpu_mode, b300.nvswitch_count) == (None, None)
    assert effective_multi_gpu_mode(b300) == "nvle"
    with pytest.raises(ValueError, match="unknown GPU platform profile"):
        contract.by_id("h100-8gpu")
    # h200-8gpu keeps its fabric identity (its shape: test_the_h200_shapes_fit_the_host_budget).
    h200 = next(
        profile for profile in contract.profiles if profile.profile_id == "h200-8gpu"
    )
    assert (h200.multi_gpu_mode, h200.nvswitch_count) == ("protected-pcie", 4)
    assert (h200.pcie_only, h200.fabric_manager_required) == (False, False)
    assert h200.candidate_gpu_counts == (8,)


def test_platform_loader_rejects_noncanonical_bytes_and_documents(tmp_path):
    document = json.loads(FIXTURE.read_bytes())

    pretty = tmp_path / "pretty.json"
    pretty.write_bytes(json.dumps(document, indent=2, sort_keys=True).encode() + b"\n")
    with pytest.raises(ValueError, match="canonical compact bytes"):
        load_gpu_platform_profile_contract(pretty)

    wrong_schema = {**document, "schema": "chutes.gpu-tdx-launch-profiles"}
    with pytest.raises(ValueError, match="unsupported GPU platform"):
        load_gpu_platform_profile_contract(
            _write_contract(tmp_path, wrong_schema, "schema.json")
        )

    extra_key = {**document, "extra": 1}
    with pytest.raises(ValueError, match="exactly"):
        load_gpu_platform_profile_contract(
            _write_contract(tmp_path, extra_key, "extra.json")
        )


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (
            lambda profile: profile.update(
                {"pcie_only": True, "fabric_manager_required": True}
            ),
            "PCIe-only",
        ),
        (lambda profile: profile.update({"status": "inactive"}), "inactive"),
        (lambda profile: profile["shapes"].clear(), "active and requires"),
        (
            lambda profile: profile["shapes"][0].update({"mmio64_mib": 100}),
            "per-GPU BAR aperture",
        ),
        (
            lambda profile: profile["shapes"][0].update(
                {"guest_pci_slot_map": ["0000:01:00.0"] * 8}
            ),
            "deterministic NUMA/PXB plan",
        ),
        (
            lambda profile: profile["shapes"][0].update(
                {
                    "shape_id": "b200-8gpu-8gpu",
                    "measurement_name": "gpu-platform-tdx-1.12.0-b200-8gpu-8gpu",
                }
            ),
            "spell its GPU count and node layout",
        ),
        (
            lambda profile: profile["shapes"][0].update({"vcpus": 175}),
            "split evenly",
        ),
        (
            lambda profile: profile["shapes"][0].update(
                {"measurement_name": "gpu-baremetal-tdx-1.12.0-b200-8gpu-platform"}
            ),
            "platform identity",
        ),
    ],
)
def test_platform_loader_rejects_mutated_profiles(tmp_path, mutate, message):
    document = json.loads(FIXTURE.read_bytes())
    mutate(document["profiles"][0])
    with pytest.raises(ValueError, match=message):
        load_gpu_platform_profile_contract(_write_contract(tmp_path, document))


def test_the_whole_fabric_contract_stays_separate_from_the_platform_contract():
    whole_fabric = load_gpu_tdx_launch_contract()
    assert MANAGEMENT_MODES == ("platform", "miner")
    assert whole_fabric.document["allocation_policy"] == "whole-fabric"
    assert [profile.profile_id for profile in whole_fabric.profiles] == [
        "b200-8gpu",
        "b200-xeon6-8gpu-qemu10-2-numa",
        "b200-xeon6-8gpu-qemu10-1-flat",
    ]
    assert all(
        profile.require_whole_fabric(8) is None for profile in whole_fabric.profiles
    )
    # The platform contract never leaks into the whole-fabric loader or vice versa.
    platform = load_gpu_platform_profile_contract()
    assert platform.document["schema"] != whole_fabric.document["schema"]
    assert "require_whole_fabric" not in dir(platform.profiles[0])


def _profile_renderer():
    path = ROOT / "guest-tools/scripts/render-gpu-platform-contract.py"
    spec = importlib.util.spec_from_file_location("gpu_platform_renderer", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_profile_renderer_preserves_native_allocation_for_expanded_layouts(tmp_path):
    document = json.loads(FIXTURE.read_bytes())
    profile = document["profiles"][1]
    shape = next(item for item in profile["shapes"] if item["gpu_count"] == 2)
    allocation = {
        "application_cpu_millis": 8000,
        "application_memory_bytes": 192 * 1024**3,
        "cache_bytes": 500 * 1024**3,
    }
    shape.update(allocation)
    profile["shapes"] = [shape]
    rendered = _profile_renderer().render(document, (4, 4))
    path = tmp_path / "native.json"
    path.write_bytes(rendered)
    admitted = load_gpu_platform_profile_contract(path).by_id(profile["profile_id"])
    assert len(admitted.shapes) == 3
    for expanded in admitted.shapes:
        assert {key: expanded.document[key] for key in allocation} == allocation
    assert _profile_renderer().render(json.loads(rendered), (4, 4)) == rendered


def test_profile_renderer_preserves_the_wire_fixture_bytes():
    assert (
        _profile_renderer().render(json.loads(FIXTURE.read_bytes()), (4, 4))
        == FIXTURE.read_bytes()
    )


def test_profile_renderer_rejects_partial_native_allocation():
    document = json.loads(FIXTURE.read_bytes())
    document["profiles"][1]["shapes"][0]["application_cpu_millis"] = 4000
    with pytest.raises(ValueError, match="native application allocation is incomplete"):
        _profile_renderer().render(document, (4, 4))


def test_profile_renderer_rejects_disagreeing_native_allocations():
    document = json.loads(FIXTURE.read_bytes())
    for index, shape in enumerate(document["profiles"][1]["shapes"][:2]):
        shape.update(
            application_cpu_millis=4000,
            application_memory_bytes=96 * 1024**3,
            cache_bytes=(100 + index) * 1024**3,
        )
    with pytest.raises(ValueError, match="1-GPU shapes disagree on sizing"):
        _profile_renderer().render(document, (4, 4))
