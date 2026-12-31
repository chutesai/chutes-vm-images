"""Large-profile predictor/live topology parity from one pure builder."""

from dataclasses import replace

import pytest
from chutes.guest.gpu_launch import (
    GpuLaunchIdentity,
    GpuLaunchPaths,
    build_live_gpu_qemu_argv,
    build_measurement_gpu_qemu_shape,
)
from chutes.guest.gpu_tdx_profiles import load_gpu_tdx_launch_contract
from chutes.guest.isolation import tap_of


def _inputs(profile, mode):
    bdfs = [f"0000:{index:02x}:00.0" for index in range(1, 9)]
    nodes = profile.document["topology"]["gpu_numa_nodes"] or [0] * 8
    paths = GpuLaunchPaths(
        image="/output/root.raw",
        config="/output/config.raw",
        scratch="/output/scratch.raw",
        gpu_infra="/output/gpu-infra.raw" if mode == "miner" else None,
        kernel="/output/vmlinuz",
        initrd="/output/initrd",
        cmdline=f"root=/dev/mapper/verity-root ro management_mode={mode}",
        firmware="/output/OVMF.inteltdx.fd",
    )
    identity = GpuLaunchIdentity(
        process_name="gpu-test",
        pidfile="/output/qemu.pid",
        logfile="/output/qemu.log",
        guest_cid=109,
        mac="52:54:00:12:34:56",
        tap="vmtaptest",
    )
    return bdfs, nodes, paths, identity


@pytest.mark.parametrize("mode", ["platform", "miner"])
def test_272_vcpu_multi_terabyte_profile_has_predictor_live_device_parity(mode):
    profile = load_gpu_tdx_launch_contract().by_id("b200-xeon6-8gpu-qemu10-2-numa")
    bdfs, nodes, paths, identity = _inputs(profile, mode)

    live = build_live_gpu_qemu_argv(
        qemu_binary="/opt/qemu/qemu-system-x86_64",
        profile=profile,
        management_mode=mode,
        gpu_bdfs=bdfs,
        gpu_numa_nodes=nodes,
        paths=paths,
        identity=identity,
    )
    predicted = build_measurement_gpu_qemu_shape(
        profile=profile,
        management_mode=mode,
        gpu_bdfs=bdfs,
        gpu_numa_nodes=nodes,
        paths=paths,
        identity=identity,
    )
    live_devices = [value for key, value in zip(live, live[1:]) if key == "-device"]

    assert profile.vcpus == 272
    assert profile.memory_mib == 3022848
    assert live[live.index("-smp") + 1] == profile.smp
    assert live[live.index("-m") + 1] == f"{profile.memory_mib}M"
    assert live_devices == predicted["devices"]
    assert [value for key, value in zip(live, live[1:]) if key == "-fw_cfg"] == (
        predicted["fw_cfg"]
    )
    assert sum("drive=virtio-disk0" in item for item in live_devices) == 1
    assert ("drive=virtio-gpu-infra" in " ".join(live_devices)) is (mode == "miner")
    assert live.index("iommufd,id=iommufd0") < next(
        index
        for index, item in enumerate(live)
        if isinstance(item, str) and item.startswith("vfio-pci,host=")
    )


def test_gpu_builder_rejects_unsupported_b300_and_mode_attachment_mismatch():
    contract = load_gpu_tdx_launch_contract()
    with pytest.raises(ValueError, match="uncharacterized"):
        contract.by_id("b300-8gpu")

    profile = contract.by_id("b200-8gpu")
    bdfs, nodes, paths, identity = _inputs(profile, "platform")
    with pytest.raises(ValueError, match="gpu-infra"):
        build_live_gpu_qemu_argv(
            qemu_binary="/opt/qemu/qemu-system-x86_64",
            profile=profile,
            management_mode="miner",
            gpu_bdfs=bdfs,
            gpu_numa_nodes=nodes,
            paths=paths,
            identity=identity,
        )


def test_qmp_sockets_are_live_only_and_do_not_change_measurement_shape():
    profile = load_gpu_tdx_launch_contract().by_id("b200-8gpu")
    bdfs, nodes, paths, identity = _inputs(profile, "miner")
    with_qmp = replace(
        identity,
        qmp_socket="/run/chutes/tds/tdx-td-gpu-test.qmp",
        qmp_events_socket="/run/chutes/tds/tdx-td-gpu-test.events.qmp",
    )
    live = build_live_gpu_qemu_argv(
        qemu_binary="/opt/qemu/qemu-system-x86_64",
        profile=profile,
        management_mode="miner",
        gpu_bdfs=bdfs,
        gpu_numa_nodes=nodes,
        paths=paths,
        identity=with_qmp,
    )
    assert [value for key, value in zip(live, live[1:]) if key == "-qmp"] == [
        "unix:/run/chutes/tds/tdx-td-gpu-test.qmp,server=on,wait=off",
        "unix:/run/chutes/tds/tdx-td-gpu-test.events.qmp,server=on,wait=off",
    ]
    assert build_measurement_gpu_qemu_shape(
        profile=profile,
        management_mode="miner",
        gpu_bdfs=bdfs,
        gpu_numa_nodes=nodes,
        paths=paths,
        identity=with_qmp,
    ) == build_measurement_gpu_qemu_shape(
        profile=profile,
        management_mode="miner",
        gpu_bdfs=bdfs,
        gpu_numa_nodes=nodes,
        paths=paths,
        identity=identity,
    )


@pytest.mark.parametrize("mode", ["platform", "miner"])
def test_the_whole_fabric_path_starts_no_guest(mode):
    profile = load_gpu_tdx_launch_contract().by_id("b200-8gpu")
    bdfs, nodes, paths, identity = _inputs(profile, mode)
    live = build_live_gpu_qemu_argv(
        qemu_binary="/opt/qemu/qemu-system-x86_64",
        profile=profile,
        management_mode=mode,
        gpu_bdfs=bdfs,
        gpu_numa_nodes=nodes,
        paths=paths,
        identity=identity,
    )
    with pytest.raises(ValueError, match="serves all virtual devices itself"):
        tap_of(live)
