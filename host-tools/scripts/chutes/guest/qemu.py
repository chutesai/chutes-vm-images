"""QEMU command construction for Intel TDX and AMD SEV-SNP VM launch.

A chute guest is a CPU guest that runs chutes (the containers users deploy as Chutes workloads);
several run on one host and share one read-only base image.
"""

import os
import re
import sys

from chutes.guest.isolation import guest_user_args, tap_netdev
from chutes.guest.machine import (
    SNP_MACHINE_TYPE,
    board_global_args,
    machine_option,
)

# Seccomp sandbox of every launch (defence in depth: file access stays open). spawn= and
# elevateprivileges= stay allowed because QEMU installs the filter before -daemonize forks and
# before it changes to the guest's own user (``isolation.guest_user_args``).
QEMU_SANDBOX_OPTION = "on,obsolete=deny,resourcecontrol=deny"


def qmp_socket_args(qmp_sockets: tuple[str, ...] | list[str] = ()) -> list[str]:
    """One ``-qmp`` server per socket, in order.

    Owner CPU VMs pass two (control and the host agent's events socket); QEMU serves one client per
    socket, so a stop never takes the monitor's. Host-side only: no measurement change.
    """
    args: list[str] = []
    for path in qmp_sockets:
        if not path.startswith("/") or any(c in path for c in (",", "\n", "\x00")):
            raise ValueError("QMP socket must be one absolute path without separators")
        args.extend(["-qmp", f"unix:{path},server=on,wait=off"])
    return args


def serial_sink(logfile: str, *, tenant_rooted: bool) -> str:
    """The ``-serial`` value of a daemonized launch.

    Root-tenant guests (every ``--owner-vm`` launch) get ``null``: ``file:`` has no size cap and the
    log sits on the host's tmpfs ``/run``. Same serial device, so no measured table changes.
    """
    return "null" if tenant_rooted else f"file:{logfile}"


def _block_format(path: str | None) -> str:
    """'qcow2' for a .qcow2 path, else 'raw'."""
    if not path:
        return "raw"
    if path.lower().endswith(".qcow2"):
        return "qcow2"
    return "raw"


# Flat host-RAM reserve for pinned guest memory (host OS, TDX PAMT, VFIO pinning). GPU profiles
# size ram_per_gpu_gb as (host RAM - this) / GPU count, so changing it resizes them.
VM_MEM_RESERVE_GB = 64


def safe_vm_mem_gb(desired_gb: int, host_gb: int | None) -> int:
    """Cap guest RAM (GB) at ``host_gb`` minus VM_MEM_RESERVE_GB; never below 1 GB or upward."""
    if not host_gb or host_gb <= 0:
        return desired_gb
    safe = host_gb - VM_MEM_RESERVE_GB
    if safe < 1:
        return desired_gb
    return min(desired_gb, safe)


def _parse_mem_mib(mem: str) -> int:
    """Parse QEMU memory size string (e.g. '1536G', '512M') to MiB."""
    match = re.match(r"^(\d+)([GgMm])$", mem)
    if not match:
        raise ValueError(f"Invalid memory size: {mem!r}")
    value = int(match.group(1))
    unit = match.group(2).upper()
    if unit == "G":
        return value * 1024
    return value


def host_numa_nodes() -> list[int]:
    """Return sorted host NUMA node IDs from sysfs."""
    node_dir = "/sys/devices/system/node"
    nodes: list[int] = []
    try:
        for name in os.listdir(node_dir):
            if name.startswith("node") and name[4:].isdigit():
                nodes.append(int(name[4:]))
    except OSError:
        return []
    return sorted(nodes)


def use_numa_topology(enable_numa_topology: bool) -> bool:
    """True when profile requests NUMA and host has exactly 2 NUMA nodes."""
    return enable_numa_topology and len(host_numa_nodes()) == 2


def require_platform_numa_host() -> list[int]:
    """The host NUMA nodes a platform shape is measured for; a layout other than ``[0, 1]`` fails."""

    from chutes.guest.gpu_tdx_profiles import PLATFORM_HOST_NUMA_NODES

    nodes = host_numa_nodes()
    if nodes != list(PLATFORM_HOST_NUMA_NODES):
        raise ValueError(
            "GPU platform shapes are measured for host NUMA nodes "
            f"{list(PLATFORM_HOST_NUMA_NODES)}; this host reports {nodes}"
        )
    return nodes


class PcieRootPinning:
    """Pin emulated virtio devices to pcie.0 below PXB bridge slots (0x18+)."""

    _SLOTS = (0x2, 0x3, 0x4, 0x5, 0x6, 0x7)

    def __init__(self, enabled: bool):
        self.enabled = enabled
        self._index = 0

    def device_suffix(self) -> str:
        if not self.enabled:
            return ""
        if self._index >= len(self._SLOTS):
            raise RuntimeError("No free pcie.0 slots for emulated PCI devices")
        addr = self._SLOTS[self._index]
        self._index += 1
        return f",bus=pcie.0,addr=0x{addr:x}"


def read_pci_numa_node(bdf: str) -> int:
    """Read PCI device NUMA node from sysfs. Returns -1 if unknown."""
    path = f"/sys/bus/pci/devices/{bdf}/numa_node"
    try:
        with open(path) as f:
            node = int(f.read().strip())
    except (OSError, ValueError):
        return -1
    return node if node >= 0 else -1


def _append_numa_memory(cmd: list[str], mem_mib: int, host_nodes: list[int]) -> None:
    """Add per-node memory backends and guest NUMA topology.

    Never set prealloc=on: TDX private memory comes lazily from guest_memfd, and preallocating the
    backend pins a second copy of guest RAM. The backends exist only to bind allocations per node.
    """
    num_nodes = len(host_nodes)
    per_node_mib = mem_mib // num_nodes
    for i, hnode in enumerate(host_nodes):
        if i == num_nodes - 1:
            node_size_mib = mem_mib - per_node_mib * (num_nodes - 1)
        else:
            node_size_mib = per_node_mib
        cmd.extend(
            [
                "-object",
                (
                    f"memory-backend-ram,id=mem-node{i},size={node_size_mib}M,"
                    f"host-nodes={hnode},policy=bind"
                ),
            ]
        )
        cmd.extend(["-numa", f"node,nodeid={i},memdev=mem-node{i}"])
        cmd.extend(["-numa", f"cpu,node-id={i},socket-id={i}"])

    if num_nodes == 2:
        cmd.extend(["-numa", "dist,src=0,dst=1,val=21"])


class PciTopologyState:
    """Tracks PCIe root port allocation across GPUs, NVSwitches, and IB devices."""

    def __init__(self, start_port: int = 16, start_slot: int = 0x8):
        self.port = start_port
        self.slot = start_slot
        self.func = 0

    def add_device(
        self,
        cmd: list[str],
        host_bdf: str,
        rp_id: str,
        chassis: int,
        *,
        bar_size_mb: int | None = None,
        bar_index: int | None = None,
    ):
        """Add a vfio-pci device on a new PCIe root port.

        ``bar_size_mb`` is an optional MMIO BAR size hint (fw_cfg opt/ovmf/X-PciMmio64Mb) at the
        1-based fw_cfg ``bar_index``.
        """
        if self.func == 0:
            cmd.extend(
                [
                    "-device",
                    f"pcie-root-port,port={self.port},chassis={chassis},id={rp_id},"
                    f"bus=pcie.0,multifunction=on,addr={self.slot:#x}",
                ]
            )
        else:
            cmd.extend(
                [
                    "-device",
                    f"pcie-root-port,port={self.port},chassis={chassis},id={rp_id},"
                    f"bus=pcie.0,addr={self.slot:#x}.{self.func:#x}",
                ]
            )

        cmd.extend(
            [
                "-device",
                f"vfio-pci,host={host_bdf},bus={rp_id},addr=0x0,iommufd=iommufd0",
            ]
        )

        if bar_size_mb is not None and bar_index is not None:
            cmd.extend(
                [
                    "-fw_cfg",
                    f"name=opt/ovmf/X-PciMmio64Mb{bar_index},string={bar_size_mb}",
                ]
            )

        self.port += 1
        self.func = (self.func + 1) % 8
        if self.func == 0:
            self.slot += 1


class NumaPciTopologyState:
    """PXB-PCIe grouped topology: one expander bridge per host NUMA node."""

    def __init__(self, start_port: int = 16):
        self.port = start_port
        self.pxb_created: dict[int, str] = {}
        self.pxb_port_idx: dict[int, int] = {}
        self.pxb_busnr = 128
        self._flat = PciTopologyState(start_port=start_port)

    def _ensure_pxb(self, cmd: list[str], numa_node: int) -> str:
        if numa_node not in self.pxb_created:
            pxb_id = f"pxb_numa{numa_node}"
            pxb_addr = f"0x{24 + numa_node:x}"
            cmd.extend(
                [
                    "-device",
                    (
                        f"pxb-pcie,bus_nr={self.pxb_busnr},id={pxb_id},"
                        f"numa_node={numa_node},bus=pcie.0,addr={pxb_addr}"
                    ),
                ]
            )
            self.pxb_created[numa_node] = pxb_id
            self.pxb_port_idx[numa_node] = 0
            self.pxb_busnr += 32
            print(
                f"    Created PXB-PCIe for NUMA node {numa_node} (bus_nr={self.pxb_busnr - 32})"
            )
        return self.pxb_created[numa_node]

    def add_device(
        self,
        cmd: list[str],
        host_bdf: str,
        rp_id: str,
        chassis: int,
        *,
        bar_size_mb: int | None = None,
        bar_index: int | None = None,
    ):
        """Add a vfio-pci device under the PXB for its host NUMA node."""
        numa_node = read_pci_numa_node(host_bdf)
        if numa_node < 0:
            self._flat.add_device(
                cmd,
                host_bdf,
                rp_id,
                chassis,
                bar_size_mb=bar_size_mb,
                bar_index=bar_index,
            )
            return

        pxb_bus = self._ensure_pxb(cmd, numa_node)
        port_idx = self.pxb_port_idx[numa_node]
        rp_addr = f"0x{port_idx + 1:x}"
        self.pxb_port_idx[numa_node] = port_idx + 1
        cmd.extend(
            [
                "-device",
                f"pcie-root-port,port={self.port},chassis={chassis},id={rp_id},bus={pxb_bus},addr={rp_addr}",
                "-device",
                f"vfio-pci,host={host_bdf},bus={rp_id},addr=0x0,iommufd=iommufd0",
            ]
        )
        if bar_size_mb is not None and bar_index is not None:
            cmd.extend(
                [
                    "-fw_cfg",
                    f"name=opt/ovmf/X-PciMmio64Mb{bar_index},string={bar_size_mb}",
                ]
            )
        print(f"    {host_bdf} -> PXB NUMA node {numa_node}")
        self.port += 1


def build_base_cmd(
    *,
    mem: str,
    smp_topology: str,
    process_name: str,
    cpu_args: str,
    firmware: str,
    img_path: str,
    foreground: bool,
    pidfile: str,
    logfile: str,
    readonly_root: bool = False,
    enable_numa_topology: bool = False,
    pci_pinning: PcieRootPinning | None = None,
    machine_type: str = "q35",
    smbios_type4: str | None = None,
    kernel: str | None = None,
    initrd: str | None = None,
    append: str | None = None,
    qemu_binary: str = "qemu-system-x86_64",
    qmp_sockets: tuple[str, ...] = (),
    discard_serial: bool = False,
    guest_cid: int = 3,
) -> list[str]:
    """Build the base QEMU command (TDX, firmware, CPU, memory, boot disk).

    ``readonly_root`` opens the boot disk readonly=on,file.locking=off so many chute guests share
    one dm-verity base image without its write lock. ``discard_serial`` selects the ``null`` sink
    (``serial_sink``).
    """
    numa_enabled = use_numa_topology(enable_numa_topology)
    pinning = pci_pinning or PcieRootPinning(numa_enabled)
    host_nodes = host_numa_nodes() if numa_enabled else []

    cmd = [
        qemu_binary,
        "-accel",
        "kvm",
        "-m",
        mem,
        "-smp",
        smp_topology,
        "-name",
        f"{process_name},process={process_name},debug-threads=on",
        "-cpu",
        cpu_args,
        "-object",
        '{"qom-type":"tdx-guest","id":"tdx","quote-generation-socket":{"type":"unix","path":"/var/run/tdx-qgs/qgs.socket"}}',
    ]

    if numa_enabled:
        mem_mib = _parse_mem_mib(mem)
        _append_numa_memory(cmd, mem_mib, host_nodes)
        cmd.extend(["-machine", machine_option(machine_type, tee="tdx")])
        cmd.extend(board_global_args())
        print(
            f"NUMA: {len(host_nodes)} guest nodes, "
            f"{mem_mib // len(host_nodes)}M each (approx), host nodes {host_nodes}"
        )
    else:
        cmd.extend(
            [
                "-object",
                f"memory-backend-ram,id=mem0,size={mem}",
                "-machine",
                machine_option(machine_type, tee="tdx", memory_backend="mem0"),
                *board_global_args(),
            ]
        )

    # -no-reboot: a guest reset ends QEMU, so the host agent sees the slot die, not a reboot loop.
    cmd.extend(["-bios", firmware, "-nodefaults", "-no-user-config"])
    cmd.extend(["-vga", "none", "-no-reboot"])
    cmd.extend(["-sandbox", QEMU_SANDBOX_OPTION])
    cmd.extend(qmp_socket_args(qmp_sockets))
    if smbios_type4:
        cmd.extend(["-smbios", smbios_type4])
    if kernel:
        cmd.extend(["-kernel", kernel])
        if initrd:
            cmd.extend(["-initrd", initrd])
        if append:
            cmd.extend(["-append", append])

    if foreground:
        cmd.extend(["-nographic", "-serial", "mon:stdio"])
    else:
        # Managed images keep the kernel off ttyS0 (disable-console), so only the firmware banner
        # lands in this host-readable log; owner VMs discard serial output (serial_sink).
        cmd.extend(
            [
                "-nographic",
                "-serial",
                serial_sink(logfile, tenant_rooted=discard_serial),
                "-daemonize",
                "-pidfile",
                pidfile,
                *guest_user_args(guest_cid, quotes=True),
            ]
        )

    img_fmt = _block_format(img_path)
    drive_opts = f"file={img_path},if=none,id=virtio-disk0,cache=none,aio=native,format={img_fmt}"
    if readonly_root:
        drive_opts += ",readonly=on,file.locking=off"
    cmd.extend(["-drive", drive_opts])
    dev_opts = f"virtio-blk-pci,drive=virtio-disk0{pinning.device_suffix()}"
    if not kernel:
        dev_opts += ",bootindex=0"
    if img_fmt == "raw":
        dev_opts += ",num-queues=4"
    cmd.extend(["-device", dev_opts])

    return cmd


def snp_guest_object(
    *,
    policy: int = 0x30000,
    cbitpos: int = 51,
    reduced_phys_bits: int = 1,
    host_data: str | None = None,
    id_block: str | None = None,
    id_auth: str | None = None,
    kernel_hashes: bool = False,
) -> str:
    """The ``sev-snp-guest`` object both SNP builders emit.

    ``cbitpos`` and ``reduced_phys_bits`` are every SEV-capable EPYC's; QEMU refuses a mismatch with
    the host.
    """

    value = (
        f"sev-snp-guest,id=sev0,cbitpos={cbitpos},"
        f"reduced-phys-bits={reduced_phys_bits},policy={hex(policy)}"
    )
    if host_data:
        value += f",host-data={host_data}"
    if id_block:
        value += f",id-block={id_block},id-auth={id_auth}"
    if kernel_hashes:
        value += ",kernel-hashes=on"
    return value


def build_base_cmd_snp(
    *,
    mem: str,
    vcpus: int,
    process_name: str,
    cpu_args: str,
    firmware: str,
    img_path: str,
    foreground: bool,
    pidfile: str,
    logfile: str,
    policy: int = 0x30000,
    cbitpos: int = 51,
    reduced_phys_bits: int = 1,
    host_data: str | None = None,
    id_block: str | None = None,
    id_auth: str | None = None,
    kernel: str | None = None,
    initrd: str | None = None,
    append: str | None = None,
    readonly_root: bool = False,
    pci_pinning: PcieRootPinning | None = None,
    qemu_binary: str = "qemu-system-x86_64",
    machine_type: str = SNP_MACHINE_TYPE,
    qmp_sockets: tuple[str, ...] = (),
    discard_serial: bool = False,
    guest_cid: int = 3,
) -> list[str]:
    """Build the base QEMU command for an AMD SEV-SNP guest.

    Firmware comes via ``-bios`` (pflash is not allowed under SNP) and there is no QGS/vsock: the
    guest asks the PSP through configfs-tsm. The CPU model and bare vCPU count are fixed so
    ``sev-snp-measure`` reproduces the launch digest; with ``kernel`` the kernel, initrd and cmdline
    are folded in (``kernel-hashes=on``). ``qemu_binary``/``machine_type`` default to the
    contract-less launch (PATH QEMU, ``q35``); a managed launch passes its contract's values.
    ``readonly_root`` and ``discard_serial`` work as in ``build_base_cmd``.
    """
    pinning = pci_pinning or PcieRootPinning(False)
    snp_obj = snp_guest_object(
        policy=policy,
        cbitpos=cbitpos,
        reduced_phys_bits=reduced_phys_bits,
        host_data=host_data,
        id_block=id_block,
        id_auth=id_auth,
        kernel_hashes=bool(kernel),
    )

    cmd = [
        qemu_binary,
        "-accel",
        "kvm",
        "-m",
        mem,
        # Bare vCPU count: matches sev-snp-measure --vcpus.
        "-smp",
        str(vcpus),
        "-name",
        f"{process_name},process={process_name},debug-threads=on",
        "-cpu",
        cpu_args,
        "-machine",
        machine_option(machine_type, tee="sev-snp", memory_backend="ram0"),
        *board_global_args(),
        "-object",
        f"memory-backend-memfd,id=ram0,size={mem},share=true,prealloc=false",
        "-object",
        snp_obj,
        "-bios",
        firmware,
        "-nodefaults",
        "-no-user-config",
        "-vga",
        "none",
        "-no-reboot",
        "-sandbox",
        QEMU_SANDBOX_OPTION,
        *qmp_socket_args(qmp_sockets),
    ]

    if kernel:
        cmd.extend(["-kernel", kernel])
        if initrd:
            cmd.extend(["-initrd", initrd])
        if append:
            cmd.extend(["-append", append])

    if foreground:
        cmd.extend(["-nographic", "-serial", "mon:stdio"])
    else:
        cmd.extend(
            [
                "-nographic",
                "-serial",
                serial_sink(logfile, tenant_rooted=discard_serial),
                "-daemonize",
                "-pidfile",
                pidfile,
                *guest_user_args(guest_cid),
            ]
        )

    img_fmt = _block_format(img_path)
    # aio=threads: a QEMU built without libaio rejects aio=native.
    drive_opts = f"file={img_path},if=none,id=virtio-disk0,cache=none,aio=threads,format={img_fmt}"
    if readonly_root:
        drive_opts += ",readonly=on,file.locking=off"
    cmd.extend(["-drive", drive_opts])
    dev_opts = f"virtio-blk-pci,drive=virtio-disk0{pinning.device_suffix()}"
    if not kernel:
        # A direct-kernel boot owns boot index 0; QEMU aborts on a second one.
        dev_opts += ",bootindex=0"
    if img_fmt == "raw":
        dev_opts += ",num-queues=4"
    cmd.extend(["-device", dev_opts])

    return cmd


def build_network(
    cmd: list[str],
    *,
    network_type: str,
    net_iface: str | None,
    ssh_port: int,
    net_queues: int = 4,
    mac: str = "52:54:00:12:34:56",
    pci_pinning: PcieRootPinning | None = None,
):
    """Add networking to the QEMU command.

    ``mac`` must be unique per guest on a shared bridge. User-mode networking forwards SSH from the
    host's 127.0.0.1:``ssh_port`` only.
    """
    pinning = pci_pinning or PcieRootPinning(False)
    if network_type == "tap":
        if not net_iface:
            print("ERROR: --network-type tap requires --net-iface")
            sys.exit(1)
        vectors = 2 * net_queues + 2
        print(
            f"Networking: TAP mode (iface={net_iface}, mac={mac}, queues={net_queues})"
        )
        cmd.extend(
            [
                "-netdev",
                tap_netdev(net_iface, net_queues),
                "-device",
                (
                    f"virtio-net-pci,netdev=n0,mac={mac},mq=on,vectors={vectors},"
                    f"mrg_rxbuf=on,romfile={pinning.device_suffix()}"
                ),
            ]
        )
    else:
        print("Networking: Canonical user-mode networking")
        cmd.extend(
            [
                "-device",
                f"virtio-net-pci,netdev=nic0_td{pinning.device_suffix()}",
                "-netdev",
                f"user,id=nic0_td,hostfwd=tcp:127.0.0.1:{ssh_port}-:22",
            ]
        )


def add_volumes(
    cmd: list[str],
    *,
    config_volume: str | None,
    cache_volume: str | None,
    storage_volume: str | None,
    pci_pinning: PcieRootPinning | None = None,
    owner_vm: bool = False,
    vm_data_volumes: list[str] | None = None,
):
    """Add config, cache and storage volumes to the QEMU command.

    Cache and storage get a fixed virtio serial so the guest finds them at
    /dev/disk/by-id/virtio-chutes-{cache,storage} whatever the bus order; both are read-write.
    """
    if vm_data_volumes and not owner_vm:
        raise ValueError("VM data volumes require the owner VM disk shape")
    if owner_vm and (not config_volume or not storage_volume or cache_volume):
        raise ValueError(
            "owner VM disk shape requires config and scratch without cache"
        )
    private_drives, private_devices = (
        owner_vm_volume_sections(vm_data_volumes or []) if owner_vm else ([], [])
    )
    pinning = pci_pinning or PcieRootPinning(False)
    if config_volume:
        cmd.extend(
            [
                "-drive",
                (
                    f"file={config_volume},if=none,id=virtio-config,cache=none,"
                    "format=qcow2,readonly=on"
                ),
                "-device",
                f"virtio-blk-pci,drive=virtio-config{pinning.device_suffix()}",
            ]
        )
    for vol_path, vol_id, serial in [
        (cache_volume, "virtio-cache", "chutes-cache"),
        (storage_volume, "virtio-storage", "chutes-storage"),
    ]:
        if not vol_path:
            continue
        vol_fmt = _block_format(vol_path)
        # aio=threads: a QEMU built without libaio exits on aio=native.
        drive_opts = f"file={vol_path},if=none,id={vol_id},cache=none,aio=threads,format={vol_fmt}"
        if vol_fmt == "raw":
            drive_opts += ",discard=on,detect-zeroes=on"
        cmd.extend(["-drive", drive_opts])
        pci_suffix = pinning.device_suffix()
        if owner_vm:
            dev_opts = owner_vm_controller_device(pci_suffix)
        else:
            dev_opts = f"virtio-blk-pci,drive={vol_id},serial={serial}{pci_suffix}"
            if vol_fmt == "raw":
                dev_opts += ",num-queues=4"
        cmd.extend(["-device", dev_opts])
    for drive in private_drives:
        cmd.extend(["-drive", drive])
    for device in private_devices:
        cmd.extend(["-device", device])


def owner_vm_controller_device(pci_suffix: str = "") -> str:
    """Replace scratch's existing PCI endpoint without adding a PCI slot."""
    return "virtio-scsi-pci,id=vm-data-scsi" + pci_suffix + ",romfile="


def _owner_vm_scsi_device(drive_id: str, serial: str, lun: int) -> str:
    return (
        f"scsi-hd,drive={drive_id},bus=vm-data-scsi.0,channel=0,scsi-id=0,"
        f"lun={lun},serial={serial},device_id={serial},"
        "vendor=QEMU,product=QEMU HARDDISK,bootindex=-1"
    )


def owner_vm_volume_sections(
    vm_data_volumes: list[str],
) -> tuple[list[str], list[str]]:
    """Owner VM data disks as SCSI LUNs, so the PCI/ACPI shape stays fixed whatever is declared.

    The controller takes scratch's PCI slot; scratch is LUN 0 and persistent disks are nonboot LUNs
    1..16.
    """
    from chutes_guest_common.vm_volumes import vm_volume_serials

    entries = []
    for entry in vm_data_volumes:
        volume_id, separator, volume_path = entry.partition("=")
        if (
            not separator
            or not volume_path.startswith("/")
            or any(c in volume_path for c in (",", "\n", "\x00"))
        ):
            raise ValueError(
                "VM data volume must have canonical UUID and absolute path"
            )
        entries.append((volume_id, volume_path))
    serials = vm_volume_serials(volume_id for volume_id, _ in entries)
    drives = []
    devices = [_owner_vm_scsi_device("virtio-storage", "chutes-storage", 0)]
    for lun, (volume_id, volume_path) in enumerate(sorted(entries), start=1):
        drive_id = "vm-data-" + volume_id
        serial = serials[volume_id]
        volume_format = _block_format(volume_path)
        drive = (
            f"file={volume_path},if=none,id={drive_id},cache=none,"
            f"aio=threads,format={volume_format}"
        )
        if volume_format == "raw":
            drive += ",discard=on,detect-zeroes=on"
        drives.append(drive)
        devices.append(_owner_vm_scsi_device(drive_id, serial, lun))
    return drives, devices
