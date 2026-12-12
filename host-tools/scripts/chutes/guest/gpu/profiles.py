"""GPU profile registry: per-GPU-type passthrough behavior.

Each supported GPU model is one GpuProfile subclass (BAR sizes, CC/PPCIe mode, NVSwitch and
InfiniBand policy) plus one GPU_PROFILES entry. host_cpus and host_sockets come from ``lscpu`` on
the host; vcpus (host_cpus - host_reserved_cpus) and smp_topology are derived. Keep
host_reserved_cpus even so vcpus divides across sockets; changing it moves RTMR0, so the profile's
measurements must be re-baselined.
"""

from abc import ABC, abstractmethod
from pathlib import Path

from chutes.guest.gpu.topology import FlatTopology, NumaTopology, TopologyFingerprint

HOST_RESERVED_CPUS = 4
PCI_SYSFS_ROOT = "/sys/bus/pci/devices"


def read_reset_method(
    bdf: str, *, sysfs_root: str | Path = PCI_SYSFS_ROOT
) -> str | None:
    """The raw sysfs ``reset_method`` of one PCI function (the order ``pci_reset_function`` tries).

    ``None`` when absent or unreadable, which no caller may read as "FLR first".
    """

    try:
        return (
            (Path(sysfs_root) / bdf / "reset_method")
            .read_text(encoding="ascii")
            .strip()
        )
    except (OSError, UnicodeDecodeError):
        return None


def flr_listed_first(reset_method: str | None) -> bool:
    """Whether a raw ``reset_method`` value lists ``flr`` first."""

    return reset_method is not None and reset_method.split()[:1] == ["flr"]


class GpuProfile(ABC):
    """Base class for GPU-type-specific passthrough behavior."""

    # PCI device IDs that identify this GPU (e.g. [10de:2901] -> 2901).
    pci_device_ids: list[str] = []
    # Hopper only: nvidia-gpu-tools exits 1 on a PPCIe query for any other GPU.
    supports_ppcie: bool = False
    # False for a whole-fabric sizing variant that shares another profile's device id.
    platform_eligible: bool = True
    # The first inventory of a boot requires ``flr`` first in each GPU's sysfs ``reset_method``
    # (the CC/PPCIe-off reset takes the first listed method).
    inventory_requires_flr_first: bool = True

    def matches_device_id(self, device_id: str) -> bool:
        """Return True if device_id matches this profile's pci_device_ids."""
        device_id = device_id.lower()
        return any(device_id == pid.lower() for pid in self.pci_device_ids)

    @property
    @abstractmethod
    def name(self) -> str:
        """Short model identifier (e.g. 'B200', 'H200')."""
        ...

    @property
    @abstractmethod
    def bar_size_mb(self) -> int:
        """MMIO BAR size in MB for QEMU fw_cfg hint (when use_ovmf_mmio_fw_cfg is True)."""
        ...

    @property
    def use_ovmf_mmio_fw_cfg(self) -> bool:
        """Whether to pass opt/ovmf/X-PciMmio64Mb* fw_cfg hints per GPU to QEMU.

        B300 turns this off: its 8x512 GiB BARs need the multi-TB window OVMF sizes itself.
        """
        return True

    @property
    @abstractmethod
    def vram_gb(self) -> int:
        """VRAM per GPU in GB. Used to size VM RAM as gpu_count * vram_gb."""
        ...

    @property
    @abstractmethod
    def host_cpus(self) -> int:
        """Total CPU count (CPU(s) from lscpu)."""
        ...

    @property
    def host_sockets(self) -> int:
        """Physical socket count (Socket(s) from lscpu). Override per profile."""
        return 1

    @property
    def host_reserved_cpus(self) -> int:
        """Logical CPUs kept for the host OS (even; see the module docstring)."""
        return HOST_RESERVED_CPUS

    @property
    def vcpus(self) -> int:
        """vCPUs allocated to the VM (host CPUs minus reserve)."""
        return self.host_cpus - self.host_reserved_cpus

    @property
    def smp_topology(self) -> str:
        """QEMU -smp topology: the host's sockets, one thread per core (no guest SMT)."""
        cores_per_socket = self.vcpus // self.host_sockets
        return f"{self.vcpus},sockets={self.host_sockets},cores={cores_per_socket},threads=1"

    @abstractmethod
    def get_cc_mode_args(self, total_gpus: int) -> list[list[str]]:
        """Return nvidia-gpu-tools argument lists for CC/PPCIe mode configuration.

        Each inner list is one nvidia-gpu-tools invocation's arguments.
        """
        ...

    def get_sbr_reset_args(self) -> list[str]:
        """Return nvidia-gpu-tools args for the reset after a workload's GPU lease ends.

        CC-mode GPUs pass ``--reset-after-cc-mode-switch`` alone, which resets nothing outside
        ``--set-cc-mode``; the scrub is vfio-pci's release-time function reset. No
        ``--reset-with-sbr``: on RTX PRO 6000 hosts, driver init after an SBR in the same boot
        reset the host.
        """
        return ["--reset-after-cc-mode-switch"]

    @abstractmethod
    def should_passthrough_nvswitches(self, total_gpus: int) -> bool:
        """Whether NVSwitch devices should be detected and passed through."""
        ...

    @property
    def should_passthrough_infiniband(self) -> bool:
        """Whether InfiniBand devices should be detected and passed through."""
        return False

    @property
    def ram_per_gpu_gb(self) -> int:
        """VM RAM allocated per GPU in GB (default: vram_gb)."""
        return self.vram_gb

    @property
    def enable_numa_topology(self) -> bool:
        """Use guest NUMA nodes, per-node memory bind, and PXB-PCIe grouping."""
        return False

    @property
    def baselined_measurements(self) -> dict[str, set[TopologyFingerprint]]:
        """QEMU version -> known topology fingerprints (RTMR0 = f(topology, QEMU)); empty: not
        characterized."""
        return {}

    @property
    def baselined_topologies(self) -> set[TopologyFingerprint]:
        """Known fingerprints across QEMU versions, for the launch-time hard-match (empty: skip)."""
        out: set[TopologyFingerprint] = set()
        for topos in self.baselined_measurements.values():
            out |= topos
        return out

    @property
    def enable_post_launch_tuning(self) -> bool:
        """Tune host CPU power and pin QEMU vCPU threads after launch."""
        return False

    @property
    def requires_fabric_manager(self) -> bool:
        """Whether the host Fabric Manager must run before launch, so GPUs re-initialize NVLink
        after the CC-mode reset (NVSwitch HGX systems)."""
        return False

    @property
    def firmware_filename(self) -> str:
        """TDVF firmware filename in firmware/; changing it moves MRTD."""
        # edk2-stable202605 OvmfPkg/IntelTdx/IntelTdxX64.dsc without Secure Boot
        # (firmware/tdvf-rebuild/rebuild-ovmf-inteltdx.sh).
        return "OVMF.inteltdx.fd"

    def describe_mode(self, total_gpus: int) -> str:
        """Human-readable description of the mode for logging."""
        return f"{self.name} passthrough"


class B200Profile(GpuProfile):
    """B200 on a standard Intel Xeon host (2×48c×2t = 192 CPUs, ~2 TB RAM, GPUs 4+4 per node)."""

    pci_device_ids = ["2901"]

    @property
    def name(self) -> str:
        return "B200"

    @property
    def bar_size_mb(self) -> int:
        # 256 GiB (lspci Region 2).
        return 262144

    @property
    def vram_gb(self) -> int:
        return 192  # B200 HBM3e

    @property
    def ram_per_gpu_gb(self) -> int:
        # (2015 GB host - 64 GB reserve) / 8 GPUs.
        return 243

    @property
    def host_cpus(self) -> int:
        # 2 sockets × 48 cores × 2 threads.
        return 192

    @property
    def host_sockets(self) -> int:
        return 2

    @property
    def host_reserved_cpus(self) -> int:
        # Fabric Manager and QEMU's iothreads share the host: a reserve of 4 starves them under
        # heavy NVLink/NCCL I/O (cudaErrorNvlinkUncorrectable in the guest).
        return 16

    def get_cc_mode_args(self, total_gpus: int) -> list[list[str]]:
        return [["--set-cc-mode=on", "--reset-after-cc-mode-switch"]]

    def should_passthrough_nvswitches(self, total_gpus: int) -> bool:
        return False

    @property
    def should_passthrough_infiniband(self) -> bool:
        # Passing IB would make RTMR0 vary by NIC loadout.
        return False

    @property
    def enable_numa_topology(self) -> bool:
        return True

    @property
    def enable_post_launch_tuning(self) -> bool:
        return True

    @property
    def requires_fabric_manager(self) -> bool:
        return True

    @property
    def baselined_measurements(self) -> dict[str, set[TopologyFingerprint]]:
        # No NVSwitch or IB passthrough, so only gpu_nodes.
        return {"10.2.1": {NumaTopology(gpu_nodes=(0, 0, 0, 0, 1, 1, 1, 1))}}

    def describe_mode(self, total_gpus: int) -> str:
        return "CC mode (B200)"


class B200Xeon6Profile(B200Profile):
    """B200 on an Intel Xeon 6 host (2×72c×2t = 288 CPUs, ~3 TB RAM, SNC3).

    Same GPU behavior as B200Profile. SNC3 gives 6 NUMA nodes, so the launch takes the numactl
    --interleave fallback. Whole-fabric host sizing only: not ``platform_eligible``.
    """

    pci_device_ids = ["2901"]
    platform_eligible = False

    @property
    def name(self) -> str:
        return "B200_XEON6"

    @property
    def ram_per_gpu_gb(self) -> int:
        # (3022 GB host - 64 GB reserve) / 8 GPUs.
        return 369

    @property
    def host_cpus(self) -> int:
        return 288

    @property
    def baselined_measurements(self) -> dict[str, set[TopologyFingerprint]]:
        return {
            # SNC off: 2 NUMA nodes, NUMA path.
            "10.2.1": {NumaTopology(gpu_nodes=(0, 0, 0, 0, 1, 1, 1, 1))},
            # SNC3: 6 nodes, flat fallback.
            "10.1.0": {FlatTopology(gpu_count=8)},
        }

    def describe_mode(self, total_gpus: int) -> str:
        return "CC mode (B200 Xeon6)"


class B300Profile(GpuProfile):
    pci_device_ids = ["3182"]  # GB110 [B300 SXM6 AC]

    @property
    def name(self) -> str:
        return "B300"

    @property
    def bar_size_mb(self) -> int:
        # 512 GiB (lspci Region 2).
        return 524288

    @property
    def vram_gb(self) -> int:
        return 288  # B300 HBM3e (SXM6 AC)

    @property
    def host_cpus(self) -> int:
        # 2 sockets x 48 cores x 2 threads.
        return 192

    @property
    def host_sockets(self) -> int:
        return 2

    def get_cc_mode_args(self, total_gpus: int) -> list[list[str]]:
        return [["--set-cc-mode=on", "--reset-after-cc-mode-switch"]]

    def should_passthrough_nvswitches(self, total_gpus: int) -> bool:
        return False

    @property
    def should_passthrough_infiniband(self) -> bool:
        # Every ConnectX-7 IB-class PF (class 0207) on B300 HGX is an NVSwitch bridge that Fabric
        # Manager needs on the host.
        return False

    @property
    def use_ovmf_mmio_fw_cfg(self) -> bool:
        return False

    def describe_mode(self, total_gpus: int) -> str:
        return "CC mode (B300)"

    @property
    def requires_fabric_manager(self) -> bool:
        return True


class H200Profile(GpuProfile):
    pci_device_ids = ["2335"]  # H200 SXM (GH100)
    supports_ppcie = True  # Hopper: nvidia-gpu-tools queries and sets the PPCIe mode

    @property
    def name(self) -> str:
        return "H200"

    @property
    def bar_size_mb(self) -> int:
        return 262144  # 256GB

    @property
    def vram_gb(self) -> int:
        return 141  # H200 HBM3e

    @property
    def host_cpus(self) -> int:
        # 2 sockets × 32 cores × 2 threads.
        return 128

    @property
    def host_sockets(self) -> int:
        return 2

    @property
    def enable_numa_topology(self) -> bool:
        return True

    @property
    def enable_post_launch_tuning(self) -> bool:
        return True

    def get_cc_mode_args(self, total_gpus: int) -> list[list[str]]:
        if total_gpus == 8:
            return [
                ["--set-cc-mode=off", "--reset-after-cc-mode-switch"],
                ["--set-ppcie-mode=on", "--reset-after-ppcie-mode-switch"],
            ]
        return [
            ["--set-ppcie-mode=off", "--reset-after-ppcie-mode-switch"],
            ["--set-cc-mode=on", "--reset-after-cc-mode-switch"],
        ]

    def get_sbr_reset_args(self) -> list[str]:
        return ["--reset-with-sbr", "--reset-after-ppcie-mode-switch"]

    def should_passthrough_nvswitches(self, total_gpus: int) -> bool:
        return total_gpus == 8

    @property
    def baselined_measurements(self) -> dict[str, set[TopologyFingerprint]]:
        # The NVSwitches attach to node 0 or node 1 depending on the chassis.
        nvswitch_on_node1 = NumaTopology(  # e.g. Dell XE9680
            gpu_nodes=(0, 0, 0, 0, 1, 1, 1, 1), nvswitch_nodes=(1, 1, 1, 1)
        )
        nvswitch_on_node0 = NumaTopology(  # e.g. KR6288
            gpu_nodes=(0, 0, 0, 0, 1, 1, 1, 1), nvswitch_nodes=(0, 0, 0, 0)
        )
        return {
            "10.1.0": {
                nvswitch_on_node1,
                nvswitch_on_node0,
                FlatTopology(gpu_count=8, nvswitch_count=4),
            },
            "10.2.1": {nvswitch_on_node1, nvswitch_on_node0},
        }

    def describe_mode(self, total_gpus: int) -> str:
        if total_gpus == 8:
            return "PPCIe mode (8 GPUs, H200)"
        return "CC mode (H200)"


class RTXPro6000Profile(GpuProfile):
    """RTX PRO 6000.

    Platform assignments (TDX and SEV-SNP) resolve here for CC mode, reset and NUMA behavior. The
    host sizing describes one characterized two-socket host and is read only by
    ``chutes.guest.verify``.
    """

    # 2bb1 = Workstation Edition, 2bb5 = Server Edition
    pci_device_ids = ["2bb1", "2bb5"]
    # SEV-SNP GPU hosts check every GPU's reset_method regardless.
    inventory_requires_flr_first = False

    @property
    def name(self) -> str:
        return "RTX_PRO_6000"

    @property
    def bar_size_mb(self) -> int:
        # 128 GiB: lspci resizable BAR 2 current size on the 2bb5 Server Edition.
        return 131072

    @property
    def vram_gb(self) -> int:
        return 96  # GDDR7

    @property
    def host_cpus(self) -> int:
        # 2 sockets × 64 cores, no SMT.
        return 128

    @property
    def host_sockets(self) -> int:
        return 2

    @property
    def enable_numa_topology(self) -> bool:
        return True

    @property
    def enable_post_launch_tuning(self) -> bool:
        return True

    def get_cc_mode_args(self, total_gpus: int) -> list[list[str]]:
        return [["--set-cc-mode=on", "--reset-after-cc-mode-switch"]]

    def should_passthrough_nvswitches(self, total_gpus: int) -> bool:
        return False

    @property
    def baselined_measurements(self) -> dict[str, set[TopologyFingerprint]]:
        # 2 NUMA nodes take the guest-NUMA path; more (e.g. 4) the flat fallback.
        return {
            "10.1.0": {NumaTopology(gpu_nodes=(0, 0, 0, 0, 1, 1, 1, 1))},
            "10.2.1": {
                NumaTopology(gpu_nodes=(0, 0, 0, 0, 1, 1, 1, 1)),
                FlatTopology(gpu_count=8),
            },
        }

    def describe_mode(self, total_gpus: int) -> str:
        return "CC mode (RTX Pro 6000)"


GPU_PROFILES: dict[str, GpuProfile] = {
    "B200": B200Profile(),
    "B200_XEON6": B200Xeon6Profile(),
    "B300": B300Profile(),
    "H200": H200Profile(),
    "RTX_PRO_6000": RTXPro6000Profile(),
}


def platform_host_profile(devices: list[dict]) -> GpuProfile:
    """The one ``platform_eligible`` host profile every device of a platform assignment matches.

    The single resolver for every per-workload caller; anything but exactly one match raises.
    """

    device_ids = {str(item["pci_device_id"]) for item in devices}
    matching_profiles = [
        candidate
        for candidate in GPU_PROFILES.values()
        if candidate.platform_eligible
        and all(candidate.matches_device_id(item) for item in device_ids)
    ]
    if not device_ids or len(matching_profiles) != 1:
        raise ValueError("GPU platform assignment does not resolve to one host profile")
    (profile,) = matching_profiles
    return profile


def lease_reset_args(
    host_profile: GpuProfile,
    platform_profile,
    bdf: str,
    *,
    sysfs_root: str | Path = PCI_SYSFS_ROOT,
) -> list[str]:
    """One leased GPU's per-workload reset arguments.

    An ``spt`` profile whose host profile resets with SBR (H200) gets the FLR arguments when ``flr``
    is the GPU's first ``reset_method``, else SBR; every other case gets ``get_sbr_reset_args()``.
    """

    arguments = list(host_profile.get_sbr_reset_args())
    if (
        getattr(platform_profile, "fabric_tenancy", None) == "spt"
        and "--reset-with-sbr" in arguments
        and flr_listed_first(read_reset_method(bdf, sysfs_root=sysfs_root))
    ):
        return list(GpuProfile.get_sbr_reset_args(host_profile))
    return arguments


def resolve_profile(gpu_models: dict[str, str]) -> GpuProfile:
    """Resolve the single GpuProfile of the detected GPU models (one supported model, else
    ValueError)."""
    model_names = set(gpu_models.values()) - {"default"}
    if not model_names:
        raise ValueError(
            "No supported GPU models detected. "
            f"Found models: {set(gpu_models.values())}. "
            f"Supported: {list(GPU_PROFILES.keys())}"
        )
    if len(model_names) > 1:
        raise ValueError(
            f"Mixed GPU models detected: {model_names}. "
            "All GPUs must be the same model."
        )
    model = model_names.pop()
    profile = GPU_PROFILES.get(model)
    if profile is None:
        raise ValueError(
            f"Unsupported GPU model: {model}. "
            f"Supported: {list(GPU_PROFILES.keys())}"
        )
    return profile
