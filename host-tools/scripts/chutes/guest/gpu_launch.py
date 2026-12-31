"""Deterministic direct-boot GPU QEMU topology construction (TDX and SEV-SNP).

Two launch paths: the whole-fabric GPU path (``build_gpu_qemu_sections``,
``build_live_gpu_qemu_argv``) and the per-workload platform path
(``build_platform_gpu_qemu_sections``, ``build_live_platform_gpu_qemu_argv``), which realizes one
signed shape: NUMA/PXB under TDX, flat under SEV-SNP. Computed guest slots must equal the shape's
slot maps before any QEMU action. The host launcher and the host agent's pre-launch argv check
build from the same persisted assignment, so the recorded argv sha256 and the launched argv match.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from chutes.guest.gpu_tdx_profiles import (
    MANAGEMENT_MODES,
    PLATFORM_FLAT_ROOT_SLOT,
    PLATFORM_HOST_NUMA_NODES,
    PLATFORM_NVSWITCH_PXB_BUS,
    PLATFORM_NVSWITCH_PXB_ROOT_SLOT,
    PLATFORM_PXB_ROOT_SLOT_START,
    GpuPlatformProfile,
    GpuPlatformShape,
    GpuTdxLaunchProfile,
    platform_flat_guest_pci_slot_map,
    platform_guest_nvswitch_slot_map,
    platform_guest_pci_slot_map,
    platform_pxb_bus_number,
)
from chutes.guest.machine import BOARD_GLOBALS, machine_option
from chutes.guest.isolation import asks_for_quotes, guest_user_args, tap_netdev
from chutes.guest.qemu import (
    QEMU_SANDBOX_OPTION,
    qmp_socket_args,
    serial_sink,
    snp_guest_object,
)
from chutes.guest.tdx_profiles import load_tdx_launch_contract

# QEMU CPU of every TDX platform shape; each launch passes its own machine type.
PLATFORM_QEMU_CPU = "host,-avx10"
# The predictor CPU the L0 launch artifacts and the launch contract pin.
PLATFORM_QEMU_PREDICTOR_CPU = "max,phys-bits=46"
# The CPU of a TDX shape's offline ACPI/SMBIOS dump. Under TCG, QEMU's "max" CPU defaults to
# AuthenticAMD. For an AMD vCPU whose highest guest address reaches the HyperTransport hole at
# 0xFD00000000, QEMU moves the RAM above 4 GiB to 1 TiB. On q35 that highest address is the end of
# the RAM above 4 GiB plus the 32 GiB 64-bit PCI hole, so this happens from about 978 GiB of guest
# RAM. It moves the SRAT memory ranges and the SMBIOS type 19 ranges, and RTMR0 measures both. A
# TD's vCPU is always GenuineIntel, so the dump names that vendor. Below that size the vendor
# changes neither table.
PLATFORM_QEMU_PREDICTOR_DUMP_CPU = f"{PLATFORM_QEMU_PREDICTOR_CPU},vendor=GenuineIntel"
# The SEV-SNP GPU guest's CPU (the signed provenance's ``cpu``, never derived from the host) and
# its ``sev-snp-guest`` policy.
PLATFORM_SNP_QEMU_CPU = "EPYC-v4,phys-bits=48"
# Equal to the SEV-SNP launch contract's predictor_cpu. TCG leaves CPUID 0x80000008 EAX[23:16]
# zero unless guest-phys-bits is set, KVM sets it, and OVMF's MemDetect reads it.
PLATFORM_SNP_QEMU_PREDICTOR_CPU = "EPYC-v4,phys-bits=48,guest-phys-bits=48"
PLATFORM_SNP_POLICY = 0x30000
# TDX sections carry no tee_object key (their bytes are pinned), so the assembler adds this one,
# with the socket file of the host's Quote Generation Service (QGS). Only QEMU asks there; the
# service has no listener that a guest could reach.
TDX_GUEST_OBJECT = (
    '{"qom-type":"tdx-guest","id":"tdx","quote-generation-socket":'
    '{"type":"unix","path":"/var/run/tdx-qgs/qgs.socket"}}'
)
# Platform root ports number from where the whole-fabric plan starts.
PLATFORM_ROOT_PORT_START = 16
_PLATFORM_MACHINE_TYPE_RE = re.compile(r"^pc-q35-[0-9]+\.[0-9]+$")
_HOST_BDF_RE = re.compile(r"^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$")
_PLATFORM_VFIO_DEVICE_RE = re.compile(
    r"^vfio-pci,host=(?P<host>[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]),"
    r"bus=(?P<bus>rp[1-9][0-9]*),addr=(?P<addr>0x[0-9a-f]+(?:\.0x[0-7])?),"
    r"iommufd=iommufd0$"
)
PLATFORM_NUMA_DISTANCE = 21
# The NVSwitch expander of a protected-pcie shape (guest bus 0xc0, after the node expanders).
PLATFORM_NVSWITCH_PXB_ID = "pxb_nvsw"

# ACPI surrogates for the offline predictor: each vfio-pci endpoint becomes an unbacked
# pci-testdev at the same address with the hardware endpoint's BAR layout.
PLATFORM_ACPI_SURROGATE_GPU_MODES = {
    # layout: BAR0 64 MiB p64, BAR4 32 MiB p64, no I/O BAR
    # source: the Blackwell BAR layout of the RTX PRO 6000 and B300 host captures; inactive
    "b200-8gpu": "x-rtxpro6000se",
    # layout: BAR0 64 MiB p64, BAR4 32 MiB p64, no I/O BAR
    # source: the partitioned B200 tile (the B200 GPU's form); inactive
    "b200-8gpu-part": "x-rtxpro6000se",
    # layout: BAR0 64 MiB p64, BAR4 32 MiB p64, no I/O BAR
    # source: the spt B200 tile (the B200 GPU's form); inactive
    "b200-8gpu-spt": "x-rtxpro6000se",
    # layout: BAR0 64 MiB p64, BAR4 32 MiB p64, no I/O BAR
    # source: a B300 host capture
    "b300-8gpu": "x-rtxpro6000se",
    # layout: BAR0 64 MiB p64, BAR4 32 MiB p64, no I/O BAR
    # source: the partitioned B300 tile, a B300 host capture; inactive
    "b300-8gpu-part": "x-rtxpro6000se",
    # layout: BAR0 64 MiB p64, BAR4 32 MiB p64, no I/O BAR
    # source: the spt B300 tile, a B300 host capture; inactive
    "b300-8gpu-spt": "x-rtxpro6000se",
    # layout: BAR0 16 MiB p64, BAR4 32 MiB p64, no I/O BAR
    # source: an H200 host capture
    "h200-8gpu": "x-h200",
    # layout: BAR0 16 MiB p64, BAR4 32 MiB p64, no I/O BAR
    # source: the spt H200 tile, an H200 host capture
    "h200-8gpu-spt": "x-h200",
    # layout: BAR0 64 MiB p64, BAR4 32 MiB p64, no I/O BAR
    # source: an RTX PRO 6000 host capture (the same GPU on another board)
    "rtxpro6000-8gpu": "x-rtxpro6000se",
    # layout: BAR0 64 MiB p64, BAR4 32 MiB p64, no I/O BAR
    # source: an RTX PRO 6000 host capture (the same GPU as this SEV-SNP profile); inactive
    "rtxpro6000-snp-8gpu": "x-rtxpro6000se",
    # layout: BAR0 64 MiB p64, BAR4 32 MiB p64, no I/O BAR
    # source: an RTX PRO 6000 host capture; that host's hardware quote matches the predicted RTMR0
    "rtxpro6000se-8gpu-008": "x-rtxpro6000se",
}
PLATFORM_ACPI_SURROGATE_NVSWITCH_MODES = {
    # layout: BAR0 32 MiB m64, no I/O BAR
    # source: an H200 host capture (LS10 NVSwitch)
    "h200-8gpu": "x-nvswitch-ls10",
}
# The closed surrogate forms the dumper accepts (``guest-tools/tdx-measure/src/acpi.rs``).
_ACPI_SURROGATE_GPU_FORMS = frozenset({"x-rtxpro6000se", "x-h200"})
_ACPI_SURROGATE_NVSWITCH_FORMS = frozenset({"x-nvswitch-ls10"})


@dataclass(frozen=True)
class GpuLaunchPaths:
    image: str
    config: str
    scratch: str
    gpu_infra: str | None
    kernel: str
    initrd: str
    cmdline: str
    firmware: str
    owner_vm: bool = False
    vm_data_volumes: tuple[str, ...] = ()


@dataclass(frozen=True)
class GpuLaunchIdentity:
    process_name: str
    pidfile: str
    logfile: str
    guest_cid: int
    mac: str
    tap: str
    qmp_socket: str | None = None
    # The host agent's exit monitor of a VM started from Chutes' stage 0 (as on CPU hosts).
    qmp_events_socket: str | None = None


def _require_inputs(
    profile: GpuTdxLaunchProfile,
    management_mode: str,
    gpu_bdfs: list[str],
    gpu_numa_nodes: list[int],
    paths: GpuLaunchPaths,
    tee_type: str = "tdx",
) -> None:
    if tee_type != "tdx":
        raise ValueError(
            "the whole-fabric GPU builder is TDX-only; SEV-SNP GPU launches "
            "use a per-workload platform shape"
        )
    if paths.owner_vm or paths.vm_data_volumes:
        raise ValueError("owner GPU VMs require the platform per-workload topology")
    if management_mode not in MANAGEMENT_MODES:
        raise ValueError("GPU management mode must be platform or miner")
    profile.require_whole_fabric(len(gpu_bdfs))
    if gpu_bdfs != sorted(set(gpu_bdfs)):
        raise ValueError("GPU launch BDFs must be sorted unique")
    if profile.vcpus < 1 or profile.vcpus > 4096:
        raise ValueError("GPU profile exceeds QEMU vCPU integer limits")
    if profile.memory_mib < 1 or profile.memory_mib * 1024**2 > 2**63 - 1:
        raise ValueError("GPU profile exceeds QEMU memory integer limits")
    topology = profile.document["topology"]
    if topology["kind"] == "numa-pxb":
        if gpu_numa_nodes != topology["gpu_numa_nodes"]:
            raise ValueError("GPU launch NUMA assignment differs from signed profile")
    elif gpu_numa_nodes and len(set(gpu_numa_nodes)) != 1:
        raise ValueError("flat GPU launch cannot introduce a multi-node PXB topology")
    if management_mode == "miner" and not paths.gpu_infra:
        raise ValueError("miner GPU launch requires a separate gpu-infra device")
    if management_mode == "platform" and paths.gpu_infra:
        raise ValueError("platform GPU launch cannot attach gpu-infra")


def _root_port_device(
    *,
    port: int,
    chassis: int,
    identifier: str,
    slot: int,
    function: int,
    bus: str = "pcie.0",
    multifunction: bool = True,
) -> str:
    """One ``pcie-root-port`` token.

    Function 0 of each ``pcie.0`` slot declares ``multifunction=on``; under a ``pxb-pcie`` every
    port has its own slot. Every port is ``hotplug=off`` so QEMU refuses a host-side
    device_del/device_add.
    """

    suffix = ",multifunction=on" if function == 0 and multifunction else ""
    address = f"0x{slot:x}" if function == 0 else f"0x{slot:x}.0x{function:x}"
    return (
        f"pcie-root-port,port={port},chassis={chassis},id={identifier},"
        f"bus={bus}{suffix},addr={address},hotplug=off"
    )


def _vfio_topology(
    profile: GpuTdxLaunchProfile,
    gpu_bdfs: list[str],
    gpu_numa_nodes: list[int],
) -> tuple[list[str], list[str]]:
    source = profile.document
    topology = source["topology"]
    pci = source["pci"]
    devices: list[str] = []
    fw_cfg: list[str] = []
    port = pci["root_port_start"]
    if topology["kind"] == "numa-pxb":
        pxb_ids: dict[int, str] = {}
        node_port_index: dict[int, int] = {}
        for node in sorted(set(gpu_numa_nodes)):
            identifier = f"pxb_numa{node}"
            bus_number = pci["pxb_bus_start"] + node * pci["pxb_bus_stride"]
            root_slot = pci["pxb_root_slot_start"] + node
            devices.append(
                f"pxb-pcie,bus_nr={bus_number},id={identifier},numa_node={node},"
                f"bus=pcie.0,addr=0x{root_slot:x}"
            )
            pxb_ids[node] = identifier
            node_port_index[node] = 0
        for index, (bdf, node) in enumerate(
            zip(gpu_bdfs, gpu_numa_nodes, strict=True),
            start=1,
        ):
            root_port = f"rp{index}"
            child_slot = node_port_index[node] + 1
            node_port_index[node] += 1
            devices.extend(
                [
                    (
                        f"pcie-root-port,port={port},chassis={index},id={root_port},"
                        f"bus={pxb_ids[node]},addr=0x{child_slot:x},hotplug=off"
                    ),
                    (
                        f"vfio-pci,host={bdf},bus={root_port},addr=0x0,"
                        "iommufd=iommufd0"
                    ),
                ]
            )
            port += 1
            if pci["use_gpu_bar_fw_cfg"]:
                fw_cfg.append(source["fw_cfg"][index - 1])
    else:
        slot = pci["root_slot_start"]
        function = 0
        for index, bdf in enumerate(gpu_bdfs, start=1):
            root_port = f"rp{index}"
            devices.extend(
                [
                    _root_port_device(
                        port=port,
                        chassis=index,
                        identifier=root_port,
                        slot=slot,
                        function=function,
                    ),
                    (
                        f"vfio-pci,host={bdf},bus={root_port},addr=0x0,"
                        "iommufd=iommufd0"
                    ),
                ]
            )
            port += 1
            function = (function + 1) % 8
            if function == 0:
                slot += 1
            if pci["use_gpu_bar_fw_cfg"]:
                fw_cfg.append(source["fw_cfg"][index - 1])
    if fw_cfg != source["fw_cfg"]:
        raise ValueError("GPU launch fw_cfg order differs from signed profile")
    return devices, fw_cfg


def build_gpu_qemu_sections(
    *,
    profile: GpuTdxLaunchProfile,
    management_mode: str,
    gpu_bdfs: list[str],
    gpu_numa_nodes: list[int],
    paths: GpuLaunchPaths,
    identity: GpuLaunchIdentity,
    measurement: bool,
    tee_type: str = "tdx",
) -> dict[str, Any]:
    """Return ordered QEMU sections shared by live launch and prediction."""

    _require_inputs(
        profile, management_mode, gpu_bdfs, gpu_numa_nodes, paths, tee_type=tee_type
    )
    source = profile.document
    topology = source["topology"]
    memory = f"{profile.memory_mib}M"
    objects: list[str] = []
    numa: list[str] = []
    if topology["kind"] == "numa-pxb":
        nodes = sorted(set(gpu_numa_nodes))
        per_node = profile.memory_mib // len(nodes)
        for index, node in enumerate(nodes):
            size = (
                profile.memory_mib - per_node * (len(nodes) - 1)
                if index == len(nodes) - 1
                else per_node
            )
            if measurement:
                objects.append(
                    "memory-backend-file,"
                    f"id=mem-node{index},size={size}M,"
                    f"mem-path=/output/guest-memory-node{index},"
                    "reserve=off,discard-data=on"
                )
            else:
                objects.append(
                    f"memory-backend-ram,id=mem-node{index},size={size}M,"
                    f"host-nodes={node},policy=bind"
                )
            numa.extend(
                [
                    f"node,nodeid={index},memdev=mem-node{index}",
                    f"cpu,node-id={index},socket-id={index}",
                ]
            )
        if len(nodes) == 2:
            numa.append("dist,src=0,dst=1,val=21")
        machine = machine_option(
            source["qemu"]["machine_type"], tee="tdx", measurement=measurement
        )
    else:
        if measurement:
            objects.append(
                "memory-backend-file,id=mem0,"
                f"size={memory},mem-path=/output/guest-memory,"
                "reserve=off,discard-data=on"
            )
        else:
            objects.append(f"memory-backend-ram,id=mem0,size={memory}")
        machine = machine_option(
            source["qemu"]["machine_type"],
            tee="tdx",
            measurement=measurement,
            memory_backend="mem0",
        )

    root_format = "raw" if paths.image.endswith(".raw") else "qcow2"
    config_format = "raw" if paths.config.endswith(".raw") else "qcow2"
    drives = [
        (
            f"file={paths.image},if=none,id=virtio-disk0,cache=none,"
            f"aio={'threads' if measurement else 'native'},format={root_format},"
            "readonly=on,file.locking=off"
        ),
        (
            f"file={paths.config},if=none,id=virtio-config,cache=none,"
            f"format={config_format},readonly=on"
        ),
        (
            f"file={paths.scratch},if=none,id=virtio-storage,cache=none,"
            "aio=threads,format=raw,discard=on,detect-zeroes=on"
        ),
    ]
    if management_mode == "miner":
        drives.append(
            f"file={paths.gpu_infra},if=none,id=virtio-gpu-infra,cache=none,"
            "aio=threads,format=raw,discard=on,detect-zeroes=on"
        )

    pin_slots = iter(range(0x2, 0x8))

    def pinned(value: str) -> str:
        return f"{value},bus=pcie.0,addr=0x{next(pin_slots):x}"

    netdevs = (
        ["hubport,id=n0,hubid=0"]
        if measurement
        else [tap_netdev(identity.tap, 4)]
    )
    devices = [
        pinned("virtio-blk-pci,drive=virtio-disk0"),
        pinned(
            f"virtio-net-pci,netdev=n0,mac={identity.mac},mq=on,"
            "vectors=10,mrg_rxbuf=on,romfile="
        ),
        pinned("virtio-blk-pci,drive=virtio-config"),
        pinned(
            "virtio-blk-pci,drive=virtio-storage," "serial=chutes-storage,num-queues=4"
        ),
    ]
    if management_mode == "miner":
        devices.append(
            pinned(
                "virtio-blk-pci,drive=virtio-gpu-infra,"
                "serial=chutes-gpu-infra,num-queues=4"
            )
        )
    devices.append(pinned(f"vhost-vsock-pci,guest-cid={identity.guest_cid}"))
    gpu_device_offset = len(devices)
    if measurement:
        objects.append("iommufd,id=iommufd0")
    vfio_devices, fw_cfg = _vfio_topology(profile, gpu_bdfs, gpu_numa_nodes)
    devices.extend(vfio_devices)
    return {
        "machine": machine,
        "memory": memory,
        "smp": profile.smp,
        "cpu": (
            source["qemu"]["predictor_cpu"] if measurement else source["qemu"]["cpu"]
        ),
        "accel": "tcg" if measurement else "kvm",
        "globals": list(BOARD_GLOBALS),
        "objects": objects,
        "numa": numa,
        "drives": drives,
        "netdevs": netdevs,
        "devices": devices,
        "fw_cfg": fw_cfg,
        "smbios": source["smbios"],
        "serial": "null" if measurement else f"file:{identity.logfile}",
        "gpu_device_offset": gpu_device_offset,
    }


def _assemble_live_gpu_argv(
    *,
    qemu_binary: str,
    sections: dict[str, Any],
    paths: GpuLaunchPaths,
    identity: GpuLaunchIdentity,
    foreground: bool,
) -> list[str]:
    """Order one live QEMU argv from prebuilt sections (shared by both paths)."""

    argv = [
        qemu_binary,
        "-accel",
        sections["accel"],
        "-m",
        sections["memory"],
        "-smp",
        sections["smp"],
        "-name",
        f"{identity.process_name},process={identity.process_name},debug-threads=on",
        "-cpu",
        sections["cpu"],
        "-object",
        # SEV-SNP sections carry their own object; TDX sections take the TDX one.
        sections.get("tee_object", TDX_GUEST_OBJECT),
    ]
    for value in sections["objects"]:
        argv.extend(["-object", value])
    for value in sections["numa"]:
        argv.extend(["-numa", value])
    argv.extend(["-machine", sections["machine"]])
    # The board's -global lines follow -machine, as in the predictor's argv.
    for value in sections["globals"]:
        argv.extend(["-global", value])
    argv.extend(
        [
            "-bios",
            paths.firmware,
            "-nodefaults",
            "-no-user-config",
            "-vga",
            "none",
            # Live launch only (unmeasured): a guest reset ends the QEMU process.
            "-no-reboot",
            "-sandbox",
            QEMU_SANDBOX_OPTION,
        ]
    )
    for value in sections["smbios"]:
        argv.extend(["-smbios", value])
    argv.extend(
        [
            "-kernel",
            paths.kernel,
            "-initrd",
            paths.initrd,
            "-append",
            paths.cmdline,
        ]
    )
    if foreground:
        argv.extend(["-nographic", "-serial", "mon:stdio"])
    else:
        argv.extend(
            [
                "-nographic",
                "-serial",
                sections["serial"],
                "-daemonize",
                "-pidfile",
                identity.pidfile,
                *guest_user_args(identity.guest_cid, quotes=asks_for_quotes(argv)),
            ]
        )
    argv.extend(
        qmp_socket_args(
            [p for p in (identity.qmp_socket, identity.qmp_events_socket) if p]
        )
    )
    for value in sections["drives"]:
        argv.extend(["-drive", value])
    for value in sections["netdevs"]:
        argv.extend(["-netdev", value])
    for value in sections["devices"][: sections["gpu_device_offset"]]:
        argv.extend(["-device", value])
    argv.extend(["-object", "iommufd,id=iommufd0"])
    for value in sections["devices"][sections["gpu_device_offset"] :]:
        argv.extend(["-device", value])
    for value in sections["fw_cfg"]:
        argv.extend(["-fw_cfg", value])
    return argv


def build_live_gpu_qemu_argv(
    *,
    qemu_binary: str,
    profile: GpuTdxLaunchProfile,
    management_mode: str,
    gpu_bdfs: list[str],
    gpu_numa_nodes: list[int],
    paths: GpuLaunchPaths,
    identity: GpuLaunchIdentity,
    foreground: bool = False,
    tee_type: str = "tdx",
) -> list[str]:
    sections = build_gpu_qemu_sections(
        profile=profile,
        management_mode=management_mode,
        gpu_bdfs=gpu_bdfs,
        gpu_numa_nodes=gpu_numa_nodes,
        paths=paths,
        identity=identity,
        measurement=False,
        tee_type=tee_type,
    )
    return _assemble_live_gpu_argv(
        qemu_binary=qemu_binary,
        sections=sections,
        paths=paths,
        identity=identity,
        foreground=foreground,
    )


def build_measurement_gpu_qemu_shape(
    *,
    profile: GpuTdxLaunchProfile,
    management_mode: str,
    gpu_bdfs: list[str],
    gpu_numa_nodes: list[int],
    paths: GpuLaunchPaths,
    identity: GpuLaunchIdentity,
) -> dict[str, Any]:
    sections = build_gpu_qemu_sections(
        profile=profile,
        management_mode=management_mode,
        gpu_bdfs=gpu_bdfs,
        gpu_numa_nodes=gpu_numa_nodes,
        paths=paths,
        identity=identity,
        measurement=True,
    )
    sections.pop("gpu_device_offset")
    return sections


# --- platform per-shape path (gpu_per_workload_td_v1) ----------------------------------


def _require_platform_inputs(
    profile: GpuPlatformProfile,
    shape: GpuPlatformShape,
    gpu_bdfs: list[str],
    gpu_numa_nodes: list[int],
    expected_guest_pci_slots: list[str],
    machine_type: str,
    paths: GpuLaunchPaths,
    nvswitch_bdfs: list[str],
    expected_guest_nvswitch_slots: list[str],
) -> None:
    """Fail every malformed platform launch input closed before topology work."""

    if profile.management_modes != ("platform",):
        raise ValueError("GPU platform profile admits only platform management")
    if shape.flat_form != (profile.tee_type == "sev-snp"):
        raise ValueError(
            f"GPU platform shape {shape.shape_id} plan form does not match its "
            f"{profile.tee_type} document"
        )
    if shape.flat_form and (paths.owner_vm or paths.vm_data_volumes):
        raise ValueError("SEV-SNP GPU placements are never owner VMs")
    if len(gpu_bdfs) != shape.gpu_count:
        raise ValueError(
            f"GPU platform shape {shape.shape_id} is an exact "
            f"{shape.gpu_count}-GPU allocation; got {len(gpu_bdfs)} BDFs"
        )
    if gpu_bdfs != sorted(set(gpu_bdfs)) or any(
        not _HOST_BDF_RE.fullmatch(bdf) for bdf in gpu_bdfs
    ):
        raise ValueError(
            "GPU platform launch requires sorted unique physical host BDFs"
        )
    if len(gpu_numa_nodes) != len(gpu_bdfs) or any(
        isinstance(node, bool) or not isinstance(node, int) for node in gpu_numa_nodes
    ):
        raise ValueError(
            "GPU platform launch needs the host NUMA node of every assigned GPU, "
            "aligned with the assigned BDFs"
        )
    # A flat (SEV-SNP) shape pins no host-node layout.
    if not shape.flat_form and tuple(gpu_numa_nodes) != shape.gpu_numa_nodes:
        raise ValueError(
            f"GPU platform assignment NUMA layout {list(gpu_numa_nodes)} differs "
            f"from the signed shape {shape.shape_id} layout "
            f"{list(shape.gpu_numa_nodes)}"
        )
    if len(expected_guest_pci_slots) != shape.gpu_count or any(
        not isinstance(slot, str) or not _HOST_BDF_RE.fullmatch(slot)
        for slot in expected_guest_pci_slots
    ):
        raise ValueError(
            "GPU platform launch expected guest PCI slots are not an aligned "
            "canonical slot list"
        )
    if shape.vcpus < 1 or shape.vcpus > 4096:
        raise ValueError("GPU platform shape exceeds QEMU vCPU integer limits")
    if shape.memory_mib < 1 or shape.memory_mib * 1024**2 > 2**63 - 1:
        raise ValueError("GPU platform shape exceeds QEMU memory integer limits")
    if not _PLATFORM_MACHINE_TYPE_RE.fullmatch(machine_type):
        raise ValueError("GPU platform launch machine type is not canonical q35")
    if paths.gpu_infra:
        raise ValueError("platform GPU launch cannot attach gpu-infra")
    # Only a protected-pcie shape passes switches: exactly its signed count.
    switch_count = len(shape.guest_nvswitch_slot_map)
    if len(nvswitch_bdfs) != switch_count:
        raise ValueError(
            f"GPU platform shape {shape.shape_id} passes exactly {switch_count} "
            f"NVSwitch(es); got {len(nvswitch_bdfs)} BDFs"
        )
    if (
        nvswitch_bdfs != sorted(set(nvswitch_bdfs))
        or any(not _HOST_BDF_RE.fullmatch(bdf) for bdf in nvswitch_bdfs)
        or set(nvswitch_bdfs) & set(gpu_bdfs)
    ):
        raise ValueError(
            "GPU platform launch NVSwitches must be sorted unique physical host "
            "BDFs disjoint from the GPUs"
        )
    if len(expected_guest_nvswitch_slots) != switch_count or any(
        not isinstance(slot, str) or not _HOST_BDF_RE.fullmatch(slot)
        for slot in expected_guest_nvswitch_slots
    ):
        raise ValueError(
            "GPU platform launch expected guest NVSwitch slots are not an aligned "
            "canonical slot list"
        )


def _platform_vfio_topology(
    shape: GpuPlatformShape,
    gpu_bdfs: list[str],
) -> tuple[list[str], list[str], list[str]]:
    """The shape's deterministic NUMA/PXB root-port plan.

    Returns ``(devices, fw_cfg, computed_guest_slots)``. Each node's expander is created when its
    first GPU is placed, which fixes the device order.
    """

    devices: list[str] = []
    fw_cfg: list[str] = []
    computed_guest_slots: list[str] = []
    port = PLATFORM_ROOT_PORT_START
    expander_ids: dict[int, str] = {}
    rank: dict[int, int] = {}
    for index, (bdf, node) in enumerate(
        zip(gpu_bdfs, shape.gpu_numa_nodes, strict=True), start=1
    ):
        if node not in expander_ids:
            identifier = f"pxb_numa{node}"
            devices.append(
                f"pxb-pcie,bus_nr={platform_pxb_bus_number(node)},"
                f"id={identifier},numa_node={node},bus=pcie.0,"
                f"addr=0x{PLATFORM_PXB_ROOT_SLOT_START + node:x}"
            )
            expander_ids[node] = identifier
            rank[node] = 0
        rank[node] += 1
        root_port = f"rp{index}"
        devices.extend(
            [
                _root_port_device(
                    port=port,
                    chassis=index,
                    identifier=root_port,
                    slot=rank[node],
                    function=0,
                    bus=expander_ids[node],
                    multifunction=False,
                ),
                (f"vfio-pci,host={bdf},bus={root_port},addr=0x0," "iommufd=iommufd0"),
            ]
        )
        computed_guest_slots.append(
            f"0000:{platform_pxb_bus_number(node) + rank[node]:02x}:00.0"
        )
        port += 1
        fw_cfg.append(shape.fw_cfg[index - 1])
    if fw_cfg != list(shape.fw_cfg):
        raise ValueError("GPU platform launch fw_cfg order differs from signed shape")
    if computed_guest_slots != list(platform_guest_pci_slot_map(shape.gpu_numa_nodes)):
        raise ValueError(
            "GPU platform launch topology is not the deterministic NUMA/PXB plan"
        )
    if computed_guest_slots != list(shape.guest_pci_slot_map):
        raise ValueError(
            "GPU platform launch topology does not reproduce the signed "
            "guest PCI slot map"
        )
    return devices, fw_cfg, computed_guest_slots


def _platform_flat_vfio_topology(
    shape: GpuPlatformShape,
    gpu_bdfs: list[str],
) -> tuple[list[str], list[str]]:
    """An SEV-SNP shape's flat root-port plan: GPU ``i`` on ``pcie.0`` slot 0x8 function ``i``.

    Returns ``(devices, computed_guest_slots)``; guest GPU ``i`` sits at ``0000:0<i+1>:00.0``.
    """

    devices: list[str] = []
    computed_guest_slots: list[str] = []
    for index, bdf in enumerate(gpu_bdfs):
        root_port = f"rp{index + 1}"
        devices.extend(
            [
                _root_port_device(
                    port=PLATFORM_ROOT_PORT_START + index,
                    chassis=index + 1,
                    identifier=root_port,
                    slot=PLATFORM_FLAT_ROOT_SLOT,
                    function=index,
                ),
                f"vfio-pci,host={bdf},bus={root_port},addr=0x0,iommufd=iommufd0",
            ]
        )
        computed_guest_slots.append(f"0000:{index + 1:02x}:00.0")
    if computed_guest_slots != list(platform_flat_guest_pci_slot_map(shape.gpu_count)):
        raise ValueError("GPU platform launch topology is not the flat SEV-SNP plan")
    if computed_guest_slots != list(shape.guest_pci_slot_map):
        raise ValueError(
            "GPU platform launch topology does not reproduce the signed "
            "guest PCI slot map"
        )
    return devices, computed_guest_slots


def _platform_nvswitch_topology(
    shape: GpuPlatformShape,
    nvswitch_bdfs: list[str],
) -> tuple[list[str], list[str]]:
    """A protected-pcie shape's NVSwitch plan, after the GPU plan.

    One expander, then per switch in ascending host-BDF order a root port numbered after the GPU
    ports. Returns ``(devices, computed guest NVSwitch slots)``.
    """

    if not nvswitch_bdfs:
        return [], []
    gpu_count = shape.gpu_count
    devices = [
        f"pxb-pcie,bus_nr={PLATFORM_NVSWITCH_PXB_BUS},id={PLATFORM_NVSWITCH_PXB_ID},"
        f"numa_node=0,bus=pcie.0,addr=0x{PLATFORM_NVSWITCH_PXB_ROOT_SLOT:x}"
    ]
    for index, bdf in enumerate(nvswitch_bdfs):
        root_port = f"rp{gpu_count + 1 + index}"
        devices.extend(
            [
                _root_port_device(
                    port=PLATFORM_ROOT_PORT_START + gpu_count + index,
                    chassis=gpu_count + 1 + index,
                    identifier=root_port,
                    slot=1 + index,
                    function=0,
                    bus=PLATFORM_NVSWITCH_PXB_ID,
                    multifunction=False,
                ),
                f"vfio-pci,host={bdf},bus={root_port},addr=0x0,iommufd=iommufd0",
            ]
        )
    computed = list(platform_guest_nvswitch_slot_map(len(nvswitch_bdfs)))
    if computed != list(shape.guest_nvswitch_slot_map):
        raise ValueError(
            "GPU platform launch NVSwitch topology does not reproduce the signed "
            "guest NVSwitch slot map"
        )
    return devices, computed


def _platform_acpi_surrogate_devices(
    devices: list[str],
    *,
    gpu_count: int,
    per_gpu_bar_mib: int,
    gpu_mode: str,
    nvswitch_count: int = 0,
    nvswitch_mode: str | None = None,
) -> list[str]:
    """Replace host-backed VFIO endpoints with ``pci-testdev`` presets for offline ACPI generation.

    The first ``gpu_count`` endpoints take the GPU form (the signed aperture plus ``gpu_mode``'s
    fixed BARs), the next ``nvswitch_count`` the switch form (``nvswitch_mode``).
    """

    if per_gpu_bar_mib < 1:
        raise ValueError("GPU ACPI surrogate BAR aperture must be positive")
    if gpu_mode not in _ACPI_SURROGATE_GPU_FORMS:
        raise ValueError(f"unknown GPU ACPI surrogate mode {gpu_mode!r}")
    if nvswitch_count < 0 or (nvswitch_count > 0) != (nvswitch_mode is not None):
        raise ValueError(
            "GPU ACPI switch surrogates need both a positive switch count and a "
            "switch mode"
        )
    if (
        nvswitch_mode is not None
        and nvswitch_mode not in _ACPI_SURROGATE_NVSWITCH_FORMS
    ):
        raise ValueError(f"unknown NVSwitch ACPI surrogate mode {nvswitch_mode!r}")
    replacements = 0
    result: list[str] = []
    for device in devices:
        match = _PLATFORM_VFIO_DEVICE_RE.fullmatch(device)
        if match is None:
            result.append(device)
            continue
        replacements += 1
        location = f"bus={match.group('bus')},addr={match.group('addr')}"
        if replacements <= gpu_count:
            result.append(
                "pci-testdev,"
                f"membar={per_gpu_bar_mib}M,membar-backed=off,"
                f"{gpu_mode}=on,"
                f"{location}"
            )
        elif replacements <= gpu_count + nvswitch_count:
            result.append(
                f"pci-testdev,membar-backed=off,{nvswitch_mode}=on,{location}"
            )
        else:
            break
    if replacements != gpu_count + nvswitch_count:
        raise ValueError(
            "GPU ACPI surrogate did not replace the exact platform VFIO set"
        )
    return result


def _platform_numa_memory_sections(
    *,
    memory_mib: int,
    measurement: bool,
) -> tuple[list[str], list[str]]:
    """Per-node memory backends plus the ``-numa`` entries that reference them.

    Mirrors ``chutes.guest.qemu._append_numa_memory`` (never preallocated); the predictor gets
    file-backed stand-ins of the same sizes.
    """

    host_nodes = PLATFORM_HOST_NUMA_NODES
    objects: list[str] = []
    numa: list[str] = []
    per_node = memory_mib // len(host_nodes)
    for index, node in enumerate(host_nodes):
        size = (
            memory_mib - per_node * (len(host_nodes) - 1)
            if index == len(host_nodes) - 1
            else per_node
        )
        if measurement:
            objects.append(
                "memory-backend-file,"
                f"id=mem-node{index},size={size}M,"
                f"mem-path=/output/guest-memory-node{index},"
                "reserve=off,discard-data=on"
            )
        else:
            objects.append(
                f"memory-backend-ram,id=mem-node{index},size={size}M,"
                f"host-nodes={node},policy=bind"
            )
        numa.extend(
            [
                f"node,nodeid={index},memdev=mem-node{index}",
                f"cpu,node-id={index},socket-id={index}",
            ]
        )
    if len(host_nodes) == 2:
        numa.append(f"dist,src=0,dst=1,val={PLATFORM_NUMA_DISTANCE}")
    return objects, numa


def platform_smp_topology(vcpus: int) -> str:
    """The shape's ``-smp``: one guest socket per guest NUMA node."""

    sockets = len(PLATFORM_HOST_NUMA_NODES)
    if vcpus % sockets:
        raise ValueError(
            f"GPU platform shape vCPUs ({vcpus}) do not split evenly across "
            f"{sockets} guest NUMA nodes"
        )
    return f"{vcpus},sockets={sockets},cores={vcpus // sockets},threads=1"


def build_platform_gpu_qemu_sections(
    *,
    profile: GpuPlatformProfile,
    shape_id: str,
    gpu_bdfs: list[str],
    gpu_numa_nodes: list[int],
    expected_guest_pci_slots: list[str],
    machine_type: str,
    paths: GpuLaunchPaths,
    identity: GpuLaunchIdentity,
    measurement: bool,
    nvswitch_bdfs: list[str] | tuple[str, ...] = (),
    expected_guest_nvswitch_slots: list[str] | tuple[str, ...] = (),
) -> dict[str, Any]:
    """Ordered QEMU sections for one admitted platform shape.

    The shape sizes memory and vCPUs. ``gpu_numa_nodes`` must reproduce its host-node layout (TDX),
    and the computed guest GPU and NVSwitch slots must equal both the shape's slot maps and the
    launch claims, or the launch fails before QEMU. An SEV-SNP shape is flat; an SEV-SNP
    measurement shape keeps the live devices with the predictor's CPU, TCG and the ACPI surrogates.
    """

    shape = profile.shape_for(shape_id)
    snp = profile.tee_type == "sev-snp"
    nvswitch_bdfs = list(nvswitch_bdfs)
    expected_guest_nvswitch_slots = list(expected_guest_nvswitch_slots)
    _require_platform_inputs(
        profile,
        shape,
        gpu_bdfs,
        list(gpu_numa_nodes),
        expected_guest_pci_slots,
        machine_type,
        paths,
        nvswitch_bdfs,
        expected_guest_nvswitch_slots,
    )
    fw_cfg: list[str]
    if snp:
        vfio_devices, computed_guest_slots = _platform_flat_vfio_topology(
            shape, gpu_bdfs
        )
        fw_cfg = []
    else:
        vfio_devices, fw_cfg, computed_guest_slots = _platform_vfio_topology(
            shape, gpu_bdfs
        )
    if computed_guest_slots != list(expected_guest_pci_slots):
        raise ValueError(
            "computed guest PCI slots differ from the signed claims "
            "expected_guest_pci_slots"
        )
    nvswitch_devices, computed_nvswitch_slots = _platform_nvswitch_topology(
        shape, nvswitch_bdfs
    )
    if computed_nvswitch_slots != expected_guest_nvswitch_slots:
        raise ValueError(
            "computed guest NVSwitch slots differ from the signed claims "
            "expected_guest_nvswitch_slots"
        )
    memory = f"{shape.memory_mib}M"
    if snp:
        # One flat backend: QEMU 10.2.1 wedges an SNP guest across two guest-memfd backends.
        if measurement:
            # The predictor's stand-in of the same size: sparse, unreserved.
            objects = [
                f"memory-backend-file,id=ram0,size={memory},"
                "mem-path=/output/guest-memory,reserve=off,discard-data=on"
            ]
        else:
            objects = [
                f"memory-backend-memfd,id=ram0,size={memory},share=true,prealloc=false"
            ]
        numa: list[str] = []
        machine = machine_option(
            machine_type, tee="sev-snp", measurement=measurement, memory_backend="ram0"
        )
    else:
        objects, numa = _platform_numa_memory_sections(
            memory_mib=shape.memory_mib, measurement=measurement
        )
        machine = machine_option(machine_type, tee="tdx", measurement=measurement)

    root_format = "raw" if paths.image.endswith(".raw") else "qcow2"
    config_format = "raw" if paths.config.endswith(".raw") else "qcow2"
    drives = [
        (
            f"file={paths.image},if=none,id=virtio-disk0,cache=none,"
            f"aio={'threads' if measurement else 'native'},format={root_format},"
            "readonly=on,file.locking=off"
        ),
        (
            f"file={paths.config},if=none,id=virtio-config,cache=none,"
            f"format={config_format},readonly=on"
        ),
        (
            f"file={paths.scratch},if=none,id=virtio-storage,cache=none,"
            "aio=threads,format=raw,discard=on,detect-zeroes=on"
        ),
    ]

    pin_slots = iter(range(0x2, 0x8))

    def pinned(value: str) -> str:
        return f"{value},bus=pcie.0,addr=0x{next(pin_slots):x}"

    netdevs = (
        ["hubport,id=n0,hubid=0"]
        if measurement
        else [tap_netdev(identity.tap, 4)]
    )
    devices = [
        pinned("virtio-blk-pci,drive=virtio-disk0"),
        pinned(
            f"virtio-net-pci,netdev=n0,mac={identity.mac},mq=on,"
            "vectors=10,mrg_rxbuf=on,romfile="
        ),
        pinned("virtio-blk-pci,drive=virtio-config"),
        pinned(
            "virtio-blk-pci,drive=virtio-storage," "serial=chutes-storage,num-queues=4"
        ),
    ]
    if paths.vm_data_volumes and not paths.owner_vm:
        raise ValueError("persistent GPU VM disks require the owner VM topology")
    if paths.owner_vm:
        from chutes.guest.qemu import (
            owner_vm_controller_device,
            owner_vm_volume_sections,
        )

        volume_drives, volume_devices = owner_vm_volume_sections(
            list(paths.vm_data_volumes)
        )
        # Replace the scratch endpoint in place, so data LUNs never change the measured topology.
        devices[3] = owner_vm_controller_device(",bus=pcie.0,addr=0x5")
        devices.extend(volume_devices)
        drives.extend(volume_drives)
    gpu_device_offset = len(devices)
    if measurement:
        objects.append("iommufd,id=iommufd0")
    devices.extend(vfio_devices)
    devices.extend(nvswitch_devices)
    if snp:
        # A bare vCPU count, as snp-measure --vcpus uses.
        smp = str(shape.vcpus)
        cpu = PLATFORM_SNP_QEMU_PREDICTOR_CPU if measurement else PLATFORM_SNP_QEMU_CPU
    else:
        smp = platform_smp_topology(shape.vcpus)
        cpu = PLATFORM_QEMU_PREDICTOR_DUMP_CPU if measurement else PLATFORM_QEMU_CPU
    sections = {
        "machine": machine,
        "memory": memory,
        "smp": smp,
        "cpu": cpu,
        "accel": "tcg" if measurement else "kvm",
        "globals": list(BOARD_GLOBALS),
        "objects": objects,
        "numa": numa,
        "drives": drives,
        "netdevs": netdevs,
        "devices": devices,
        "fw_cfg": fw_cfg,
        # OVMF measures Type 4's processor ID; without the pin, live and predicted CPUID diverge.
        # Unmeasured on SEV-SNP.
        "smbios": [] if snp else [load_tdx_launch_contract().smbios_type4],
        # A GPU owner VM discards its serial output (qemu.serial_sink); host-side only.
        "serial": (
            "null"
            if measurement
            else serial_sink(identity.logfile, tenant_rooted=paths.owner_vm)
        ),
        "gpu_device_offset": gpu_device_offset,
        "computed_guest_pci_slots": computed_guest_slots,
    }
    if snp and not measurement:
        sections["tee_object"] = snp_guest_object(
            policy=PLATFORM_SNP_POLICY, kernel_hashes=True
        )
    if measurement:
        # The shape's switch count, not the profile's.
        nvswitch_count = len(shape.guest_nvswitch_slot_map)
        gpu_mode = PLATFORM_ACPI_SURROGATE_GPU_MODES.get(profile.profile_id)
        nvswitch_mode = (
            PLATFORM_ACPI_SURROGATE_NVSWITCH_MODES.get(profile.profile_id)
            if nvswitch_count
            else None
        )
        if gpu_mode is None or (nvswitch_count and nvswitch_mode is None):
            raise ValueError("GPU ACPI surrogate BAR layout is unknown for this profile")
        sections["acpi_devices"] = _platform_acpi_surrogate_devices(
            devices,
            gpu_count=shape.gpu_count,
            per_gpu_bar_mib=shape.mmio64_mib // shape.gpu_count,
            gpu_mode=gpu_mode,
            nvswitch_count=nvswitch_count,
            nvswitch_mode=nvswitch_mode,
        )
    return sections


def build_live_platform_gpu_qemu_argv(
    *,
    qemu_binary: str,
    profile: GpuPlatformProfile,
    shape_id: str,
    gpu_bdfs: list[str],
    gpu_numa_nodes: list[int],
    expected_guest_pci_slots: list[str],
    machine_type: str,
    paths: GpuLaunchPaths,
    identity: GpuLaunchIdentity,
    foreground: bool = False,
    nvswitch_bdfs: list[str] | tuple[str, ...] = (),
    expected_guest_nvswitch_slots: list[str] | tuple[str, ...] = (),
) -> list[str]:
    sections = build_platform_gpu_qemu_sections(
        profile=profile,
        shape_id=shape_id,
        gpu_bdfs=gpu_bdfs,
        gpu_numa_nodes=gpu_numa_nodes,
        expected_guest_pci_slots=expected_guest_pci_slots,
        machine_type=machine_type,
        paths=paths,
        identity=identity,
        measurement=False,
        nvswitch_bdfs=nvswitch_bdfs,
        expected_guest_nvswitch_slots=expected_guest_nvswitch_slots,
    )
    return _assemble_live_gpu_argv(
        qemu_binary=qemu_binary,
        sections=sections,
        paths=paths,
        identity=identity,
        foreground=foreground,
    )


def build_measurement_platform_gpu_qemu_shape(
    *,
    profile: GpuPlatformProfile,
    shape_id: str,
    gpu_bdfs: list[str],
    gpu_numa_nodes: list[int],
    expected_guest_pci_slots: list[str],
    machine_type: str,
    paths: GpuLaunchPaths,
    identity: GpuLaunchIdentity,
    nvswitch_bdfs: list[str] | tuple[str, ...] = (),
    expected_guest_nvswitch_slots: list[str] | tuple[str, ...] = (),
) -> dict[str, Any]:
    sections = build_platform_gpu_qemu_sections(
        profile=profile,
        shape_id=shape_id,
        gpu_bdfs=gpu_bdfs,
        gpu_numa_nodes=gpu_numa_nodes,
        expected_guest_pci_slots=expected_guest_pci_slots,
        machine_type=machine_type,
        paths=paths,
        identity=identity,
        measurement=True,
        nvswitch_bdfs=nvswitch_bdfs,
        expected_guest_nvswitch_slots=expected_guest_nvswitch_slots,
    )
    sections.pop("gpu_device_offset")
    sections.pop("computed_guest_pci_slots")
    return sections
