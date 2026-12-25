"""The offline ACPI/SMBIOS dump of a TDX platform shape runs QEMU's ``max`` CPU as GenuineIntel.

Under TCG ``max`` defaults to AuthenticAMD. For an AMD vCPU whose highest guest address reaches the
HyperTransport hole at 0xFD00000000 (on q35 from about 978 GiB of guest RAM), QEMU moves the RAM
above 4 GiB to 1 TiB. The SRAT memory ranges and the SMBIOS type 19 ranges then differ from a TD's,
and RTMR0 measures both.
"""

import importlib.util
from pathlib import Path

import pytest
from chutes.guest.gpu_launch import (
    PLATFORM_QEMU_CPU,
    PLATFORM_QEMU_PREDICTOR_CPU,
    PLATFORM_QEMU_PREDICTOR_DUMP_CPU,
    GpuLaunchIdentity,
    GpuLaunchPaths,
    build_live_platform_gpu_qemu_argv,
    build_measurement_platform_gpu_qemu_shape,
)
from chutes.guest.gpu_tdx_profiles import load_gpu_platform_profile_contract
from chutes.guest.tdx_profiles import load_tdx_launch_contract

from tests.host.test_gpu_platform_profiles import MULTI_GPU_CONTRACT

PRODUCER = (
    Path(__file__).resolve().parents[2]
    / "tests/fixtures/regenerate_gpu_platform_measurement_golden.py"
)

NODE_BDFS = {
    0: [f"0000:{index:02x}:00.0" for index in range(0x01, 0x09)],
    1: [f"0000:{index:02x}:00.0" for index in range(0x41, 0x49)],
}


def _tdx_shapes(contract_path):
    contract = (
        load_gpu_platform_profile_contract()
        if contract_path is None
        else load_gpu_platform_profile_contract(contract_path)
    )
    return [
        (profile, shape)
        for profile in contract.profiles
        if profile.status == "active" and profile.tee_type == "tdx"
        for shape in profile.shapes
    ]


def _arguments(profile, shape):
    nodes = {0: iter(NODE_BDFS[0]), 1: iter(NODE_BDFS[1])}
    switch_count = len(shape.guest_nvswitch_slot_map)
    return {
        "profile": profile,
        "shape_id": shape.shape_id,
        "gpu_bdfs": [next(nodes[node]) for node in shape.gpu_numa_nodes],
        "gpu_numa_nodes": list(shape.gpu_numa_nodes),
        "expected_guest_pci_slots": list(shape.guest_pci_slot_map),
        "machine_type": load_tdx_launch_contract().machine_type,
        "paths": GpuLaunchPaths(
            image="/output/root.raw",
            config="/output/config.raw",
            scratch="/output/scratch.raw",
            gpu_infra=None,
            kernel="/output/vmlinuz",
            initrd="/output/initrd",
            cmdline="management_mode=platform",
            firmware="/output/OVMF.inteltdx.fd",
        ),
        "identity": GpuLaunchIdentity(
            process_name="gpu-measure-test",
            pidfile="/output/qemu.pid",
            logfile="/output/qemu.log",
            guest_cid=109,
            mac="52:54:00:12:34:56",
            tap="measurement",
        ),
        "nvswitch_bdfs": [
            f"0000:c{index:x}:00.0" for index in range(1, switch_count + 1)
        ],
        "expected_guest_nvswitch_slots": list(shape.guest_nvswitch_slot_map),
    }


@pytest.mark.parametrize(
    "contract_path",
    [None, MULTI_GPU_CONTRACT],
    ids=["committed", "multi-gpu"],
)
def test_every_tdx_platform_dump_runs_max_as_genuine_intel_and_the_live_cpu_stays(
    contract_path,
):
    shapes = _tdx_shapes(contract_path)
    assert shapes
    for profile, shape in shapes:
        _assert_dump_and_live_cpu(profile, shape)


def _assert_dump_and_live_cpu(profile, shape):
    arguments = _arguments(profile, shape)
    sections = build_measurement_platform_gpu_qemu_shape(**arguments)
    argv = build_live_platform_gpu_qemu_argv(
        qemu_binary="/opt/qemu/qemu-system-x86_64", **arguments
    )
    assert sections["accel"] == "tcg"
    assert sections["cpu"] == PLATFORM_QEMU_PREDICTOR_DUMP_CPU
    assert argv[argv.index("-cpu") + 1] == PLATFORM_QEMU_CPU == "host,-avx10"


def test_the_dump_cpu_is_the_pinned_predictor_cpu_as_genuine_intel():
    # The L0 launch artifacts and the launch contract pin the predictor CPU itself.
    assert PLATFORM_QEMU_PREDICTOR_CPU == "max,phys-bits=46"
    assert PLATFORM_QEMU_PREDICTOR_DUMP_CPU == "max,phys-bits=46,vendor=GenuineIntel"


def test_the_8gpu_shapes_past_the_amd_ram_move_dump_as_genuine_intel(tmp_path):
    # The committed 8-GPU H200 shape and the golden producer's 8-GPU templates (the B200 fixture shape
    # and the B300 candidate) have at least 978 GiB of RAM, where an AMD dump moves the RAM above
    # 4 GiB to 1 TiB.
    spec = importlib.util.spec_from_file_location(
        "predictor_cpu_golden_producer", PRODUCER
    )
    producer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(producer)
    entries = [
        (profile, shape)
        for profile, shape in producer.committed_entries()
        + producer.template_entries(tmp_path)
        if shape.gpu_count == 8
    ]
    assert {profile.profile_id for profile, _shape in entries} == {
        "b200-8gpu",
        "b300-8gpu",
        "h200-8gpu",
    }
    for profile, shape in entries:
        assert shape.memory_mib >= 978 * 1024
        _assert_dump_and_live_cpu(profile, shape)
