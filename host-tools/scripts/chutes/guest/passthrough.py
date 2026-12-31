"""GPU passthrough for QEMU using per-SKU GpuProfile rules."""

import os
import subprocess
import time

from chutes.guest.detection import detect_gpu_numa_nodes
from chutes.guest.gpu.allocation import validate_assignment, verify_current_group
from chutes.guest.gpu.profiles import GPU_PROFILES, GpuProfile
from chutes.guest.gpu.tools import ensure_gpu_tools_available
from chutes.guest.qemu import NumaPciTopologyState, PciTopologyState, use_numa_topology
from chutes.guest.vfio import (
    bind_explicit_devices_to_vfio,
    has_stale_vfio_devices,
    install_udev_rules,
    pci_operations_wedged,
    unbind_non_vfio_drivers,
    unbind_stale_vfio_devices,
    wait_pci_operations_idle,
)

_gpu_tools_cmd: str | None = None


GPU_TOOLS_TIMEOUT_SECS = 120


def _run_gpu_tools(*args: str):
    """Run an nvidia-gpu-tools command with sudo.

    The timeout guards against a GPU wedged at the PCIe level.
    """
    global _gpu_tools_cmd
    if _gpu_tools_cmd is None:
        print("  Ensuring GPU admin tools are available...")
        _gpu_tools_cmd = ensure_gpu_tools_available()
    cmd = ["sudo", _gpu_tools_cmd, *args]
    try:
        subprocess.run(
            cmd,
            check=True,
            stderr=subprocess.STDOUT,
            timeout=GPU_TOOLS_TIMEOUT_SECS,
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError(
            f"nvidia-gpu-tools timed out after {GPU_TOOLS_TIMEOUT_SECS}s "
            f"(args: {args}). GPU hardware may be wedged — reboot the host to "
            f"recover PCIe state."
        )


def _check_fabric_manager(profile: GpuProfile):
    """Raise if the profile requires Fabric Manager and it is not running.

    Without FM during the CC-mode reset, GPUs can stay mid NVLink init and show ERR! in the guest.
    """
    if not profile.requires_fabric_manager:
        return
    try:
        result = subprocess.run(
            ["systemctl", "is-active", "nvidia-fabricmanager"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.stdout.strip() == "active":
            return
    except (subprocess.TimeoutExpired, OSError):
        pass
    raise RuntimeError(
        f"nvidia-fabricmanager is not running (required for {profile.name}). "
        "The NVSwitch fabric will not initialize properly without it, causing "
        "GPU ERR! states in the guest.\n"
        "Start it (the L0 host setup, chutes.host.setup, installs and enables it):\n"
        "  systemctl start nvidia-fabricmanager"
    )


def _scripts_dir() -> str:
    """Return the host-tools/scripts/ directory."""
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _configure_nvswitches(
    nvswitches: list[str],
    profile: GpuProfile,
    total_gpus: int,
):
    """Configure NVSwitches before VFIO binding (PPCIe mode only)."""
    if not (profile.should_passthrough_nvswitches(total_gpus) and nvswitches):
        return
    print("  Configuring NVSwitches for PPCIe mode...")
    for nvsw in nvswitches:
        print(f"  Preparing NVSwitch {nvsw} for PPCIe")
        _run_gpu_tools(
            "--set-cc-mode=off", "--reset-after-cc-mode-switch", f"--gpu-bdf={nvsw}"
        )
        _run_gpu_tools(
            "--set-ppcie-mode=on",
            "--reset-after-ppcie-mode-switch",
            f"--gpu-bdf={nvsw}",
        )


def _configure_gpus(
    gpus: list[str],
    profile: GpuProfile,
    total_gpus: int,
):
    """Configure each GPU's CC/PPCIe mode before VFIO binding."""
    print("  Configuring GPUs...")
    for gpu in gpus:
        mode_str = profile.describe_mode(total_gpus)
        print(f"  Preparing GPU {gpu} ({profile.name}) for {mode_str}")

        for tool_args in profile.get_cc_mode_args(total_gpus):
            _run_gpu_tools(*tool_args, f"--gpu-bdf={gpu}")


def _device_config_readable(bdf: str) -> bool:
    """Return True if the device's PCI config space responds (vendor ID read)."""
    vendor_path = f"/sys/bus/pci/devices/{bdf}/vendor"
    try:
        result = subprocess.run(
            ["cat", vendor_path],
            capture_output=True,
            timeout=5,
        )
        return result.returncode == 0 and result.stdout.strip() != b"0xffff"
    except (subprocess.TimeoutExpired, OSError):
        return False


def _wait_devices_ready(devices: list[str], timeout_secs: int = 30) -> bool:
    """Poll until all devices respond to config-space reads, or timeout."""
    deadline = time.time() + timeout_secs
    while time.time() < deadline:
        if all(_device_config_readable(bdf) for bdf in devices):
            return True
        time.sleep(2)
    unready = [bdf for bdf in devices if not _device_config_readable(bdf)]
    if unready:
        print(f"  Warning: devices still unresponsive after {timeout_secs}s: {unready}")
    return not unready


SBR_SETTLE_SECS = 30


def _prepare_devices(
    gpus: list[str],
    nvswitches: list[str],
    ib_devices: list[str],
    profile: GpuProfile,
    reset_domains: dict[str, str],
    *,
    check_fabric_manager: bool = True,
    escalation_reset_args=None,
):
    """Clean stale PCI state, configure CC/PPCIe modes, bind to vfio-pci, udev.

    A plain unbind comes first; the reset escalation runs only if it fails. The escalation
    arguments are computed for every domain before the first reset, so a refusal issues none.
    """
    total_gpus = len(gpus)

    all_devices = list(gpus)
    if profile.should_passthrough_nvswitches(total_gpus) and nvswitches:
        all_devices.extend(nvswitches)
    all_devices.extend(ib_devices)
    if pci_operations_wedged(all_devices):
        raise RuntimeError(
            "PCI operations are unfinished (a vfio-pci unbind still waiting for "
            "its device, or nvidia-gpu-tools in uninterruptible D state). SBR "
            "cannot run until they finish; if they do not, reboot the host, then "
            "retry the launch."
        )

    if check_fabric_manager:
        _check_fabric_manager(profile)

    if has_stale_vfio_devices(all_devices):
        print("  Stale vfio-pci devices detected from previous session")
        print(
            "  Unbinding stale vfio-pci devices (no SBR needed for clean shutdown)..."
        )
        unbind_failed = unbind_stale_vfio_devices(all_devices)

        if pci_operations_wedged(all_devices):
            print("  Waiting for in-flight vfio unbind(s) to finish...")
            if not wait_pci_operations_idle(timeout_secs=90, devices=all_devices):
                raise RuntimeError(
                    "a vfio-pci unbind did not finish (its device is still held, "
                    "or the PCI subsystem is wedged). SBR cannot run until it "
                    "finishes or the host is rebooted."
                )

        needs_sbr = unbind_failed > 0 or has_stale_vfio_devices(all_devices)
        if needs_sbr:
            if pci_operations_wedged(all_devices):
                raise RuntimeError(
                    "a vfio-pci unbind did not finish (its device is still held, "
                    "or the PCI subsystem is wedged). SBR cannot run until it "
                    "finishes or the host is rebooted."
                )
            print(
                "  Some devices could not be unbound — escalating to GPU reset "
                f"for {len(reset_domains)} assigned reset domain(s) ({profile.name})..."
            )
            planned = [
                (
                    domain,
                    representative,
                    (
                        profile.get_sbr_reset_args()
                        if escalation_reset_args is None
                        else escalation_reset_args(representative)
                    ),
                )
                for domain, representative in sorted(reset_domains.items())
            ]
            for domain, representative, reset_args in planned:
                print(f"    Resetting assigned domain {domain} via {representative}")
                _run_gpu_tools(
                    *reset_args,
                    f"--gpu-bdf={representative}",
                )
            print(
                f"  Waiting {SBR_SETTLE_SECS}s for devices to re-initialize after reset..."
            )
            time.sleep(SBR_SETTLE_SECS)
            print("  Verifying device responsiveness...")
            if not _wait_devices_ready(all_devices):
                raise RuntimeError(
                    "Devices unresponsive after SBR reset. "
                    "Reboot the host to recover them."
                )
            print("  Retrying unbind after SBR...")
            unbind_stale_vfio_devices(all_devices)

    # Host GPU drivers must not hold the device during CC/PPCIe mode configuration.
    freed = unbind_non_vfio_drivers(all_devices)
    if freed:
        print(
            f"  Unbound {len(freed)} device(s) from host GPU driver "
            "(nouveau/nvidia; the L0 host setup blacklists both at boot)"
        )

    if not _wait_devices_ready(all_devices, timeout_secs=10):
        raise RuntimeError(
            "GPU/NVSwitch devices not responding to config-space reads. "
            "Cannot proceed with CC/PPCIe mode configuration. "
            "A host reboot may be required."
        )

    _configure_nvswitches(nvswitches, profile, total_gpus)
    _configure_gpus(gpus, profile, total_gpus)

    print("  Binding devices to vfio-pci (explicit BDF list)...")
    bind_explicit_devices_to_vfio(all_devices)

    install_udev_rules(_scripts_dir())


def _build_pci_topology(
    cmd: list[str],
    gpus: list[str],
    nvswitches_for_vm: list[str],
    ib_devices: list[str],
    profile: GpuProfile,
):
    """Add GPU, NVSwitch, and IB devices to the QEMU PCI topology."""
    topo: NumaPciTopologyState | PciTopologyState
    if use_numa_topology(profile.enable_numa_topology):
        print("  PCI topology: NUMA-local PXB-PCIe bridges")
        topo = NumaPciTopologyState()
    else:
        topo = PciTopologyState()

    print(f"  Adding {len(gpus)} GPU(s) to PCI topology...")
    if profile.use_ovmf_mmio_fw_cfg:
        mmio_note = f"fw_cfg BAR hint {profile.bar_size_mb} MB per GPU"
    else:
        mmio_note = (
            f"OVMF auto-sizes MMIO window (no fw_cfg; "
            f"~{profile.bar_size_mb} MB BAR per {profile.name} GPU)"
        )
    print(f"    MMIO: {mmio_note}")
    for i, gpu in enumerate(gpus):
        bar_kwargs: dict = {}
        if profile.use_ovmf_mmio_fw_cfg:
            bar_kwargs = {
                "bar_size_mb": profile.bar_size_mb,
                "bar_index": i + 1,
            }
            print(f"    GPU {gpu}: {profile.name}, BAR fw_cfg {profile.bar_size_mb} MB")
        else:
            print(f"    GPU {gpu}: {profile.name}")
        topo.add_device(
            cmd,
            host_bdf=gpu,
            rp_id=f"rp{i + 1}",
            chassis=i + 1,
            **bar_kwargs,
        )

    if nvswitches_for_vm:
        print(f"  Adding {len(nvswitches_for_vm)} NVSwitch(es) to PCI topology...")
    for j, nvsw in enumerate(nvswitches_for_vm):
        topo.add_device(
            cmd,
            host_bdf=nvsw,
            rp_id=f"rp_nvsw{j + 1}",
            chassis=len(gpus) + j + 1,
        )

    if ib_devices:
        print(f"  Adding {len(ib_devices)} InfiniBand device(s) to PCI topology...")
    for k, ib_dev in enumerate(ib_devices):
        topo.add_device(
            cmd,
            host_bdf=ib_dev,
            rp_id=f"rp_ib{k + 1}",
            chassis=len(gpus) + len(nvswitches_for_vm) + k + 1,
        )

    print(
        f"  Passthrough configured: {len(gpus)} GPU(s), "
        f"{len(nvswitches_for_vm)} NVSwitch(es), "
        f"{len(ib_devices)} IB device(s)"
    )


def append_assigned_group_qemu(cmd: list[str], assignment: dict) -> dict:
    """Append deterministic QEMU topology without mutating host device state."""

    assignment = validate_assignment(assignment)
    group = assignment["group"]
    gpus = [device["bdf"] for device in group["devices"]]
    profile = GPU_PROFILES[group["model"]]
    total_gpus = len(gpus)
    nvswitches = (
        [item["bdf"] for item in group["nvswitches"]]
        if profile.should_passthrough_nvswitches(total_gpus)
        else []
    )
    ib_devices = [item["bdf"] for item in group["infiniband_devices"]]
    expected_numa = group["host_numa_nodes"] == 2 and profile.enable_numa_topology
    if use_numa_topology(profile.enable_numa_topology) is not bool(expected_numa):
        raise RuntimeError(
            "runtime flat/PXB selection differs from signed GPU topology"
        )
    cmd.extend(["-object", "iommufd,id=iommufd0"])
    nvswitches_for_vm = (
        nvswitches if profile.should_passthrough_nvswitches(total_gpus) else []
    )
    _build_pci_topology(cmd, gpus, nvswitches_for_vm, ib_devices, profile)
    return {
        "gpu_bdfs": gpus,
        "gpu_numa_nodes": detect_gpu_numa_nodes(gpus),
        "topology_fingerprint": group["topology_fingerprint"],
    }


def setup_passthrough(cmd: list[str], assignment: dict):
    """Prepare and pass through one exact local group the Chutes validator assigned."""
    assignment = validate_assignment(assignment)
    group = assignment["group"]
    verify_current_group(assignment)
    gpus = [device["bdf"] for device in group["devices"]]
    profile = GPU_PROFILES[group["model"]]
    total_gpus = len(gpus)
    nvswitches = (
        [item["bdf"] for item in group["nvswitches"]]
        if profile.should_passthrough_nvswitches(total_gpus)
        else []
    )
    ib_devices = [item["bdf"] for item in group["infiniband_devices"]]
    reset_domains: dict[str, str] = {}
    for device in [
        *group["devices"],
        *group["nvswitches"],
        *group["infiniband_devices"],
    ]:
        reset_domains.setdefault(device["reset_domain"], device["bdf"])

    print(f"  Assigned {len(gpus)} GPUs: {gpus}")
    if nvswitches:
        print(f"  Assigned {len(nvswitches)} NVSwitches: {nvswitches}")
    print(f"  Mode: {profile.describe_mode(total_gpus)}")

    _prepare_devices(gpus, nvswitches, ib_devices, profile, reset_domains)
    return append_assigned_group_qemu(cmd, assignment)


NVLE_SUBSET_REFUSAL = (
    "multi-GPU mode nvle requires the whole switchless NVLink baseboard with the "
    "host Fabric Manager"
)


def _require_lease_subset_mode(
    profile: GpuProfile,
    platform_profile,
    group: dict,
    gpus: list[str],
) -> None:
    """The subset must be the one the signed contract profile's multi-GPU mode admits.

    ``protected-pcie``: the contract's NVSwitch count, passed through; ``none``: no switch;
    ``nvle``: a host FM, no switch, one fabric component and a whole-baseboard GPU count. Pure.
    """

    from chutes.guest.gpu_tdx_profiles import effective_multi_gpu_mode

    mode = effective_multi_gpu_mode(platform_profile)
    switches = group["nvswitches"]
    passes_switches = profile.should_passthrough_nvswitches(len(gpus))
    if mode == "protected-pcie":
        if (
            not passes_switches
            or not switches
            or len(switches) != platform_profile.nvswitch_count
        ):
            raise ValueError(
                "multi-GPU mode protected-pcie requires the host profile's NVSwitch "
                "passthrough of exactly the contract's NVSwitch count"
            )
    elif mode == "none":
        if passes_switches or switches:
            raise ValueError("multi-GPU mode none admits no NVSwitch passthrough")
    elif mode == "nvle":
        if (
            not profile.requires_fabric_manager
            or passes_switches
            or switches
            or len(group["fabrics"]) != 1
            or len(gpus) not in platform_profile.candidate_gpu_counts
        ):
            raise ValueError(NVLE_SUBSET_REFUSAL)
    else:
        raise ValueError(f"unknown multi-GPU mode {mode!r}")


def _require_spt_launch(
    profile: GpuProfile,
    expected: dict,
    gpus: list[str],
) -> None:
    """The ``spt`` clause, before any unbind, reset or mode switch.

    No switch, exactly one GPU without ``nvlink_module_id``, the host FM not running, and on an
    SBR host profile (H200) ``flr`` first in the GPU's ``reset_method``.
    """

    from chutes.guest.gpu.allocation import GpuAllocationFailure, fabric_manager_active
    from chutes.guest.gpu.profiles import flr_listed_first, read_reset_method

    if len(gpus) != 1:
        raise GpuAllocationFailure(
            "lease_subset_invalid", "an spt lease is exactly one GPU"
        )
    if profile.should_passthrough_nvswitches(len(gpus)) or expected["nvswitches"]:
        raise GpuAllocationFailure(
            "lease_subset_invalid", "an spt lease admits no NVSwitch passthrough"
        )
    if any("nvlink_module_id" in device for device in expected["devices"]):
        raise GpuAllocationFailure(
            "lease_subset_invalid", "an spt lease subset carries no module id"
        )
    if fabric_manager_active():
        raise GpuAllocationFailure(
            "fabric_manager_unexpected",
            "an spt host runs no Fabric Manager, but nvidia-fabricmanager is running",
        )
    if "--reset-with-sbr" in profile.get_sbr_reset_args():
        (bdf,) = gpus
        reset_method = read_reset_method(bdf)
        if not flr_listed_first(reset_method):
            raise GpuAllocationFailure(
                "gpu_reset_not_flr",
                f"spt GPU {bdf} does not list flr first in its reset_method",
                evidence={"bdf": bdf, "reset_method": reset_method},
            )


def _require_partitioned_launch(
    profile: GpuProfile,
    platform_profile,
    expected: dict,
    gpus: list[str],
    fabric_partition,
    fabric_client,
) -> int:
    """The ``partitioned`` clause, before any unbind, reset or mode switch.

    The resolved ``fabric_partition`` must name exactly the GPUs' module ids, and FM's live list
    must show it inactive with no active partition sharing a GPU. Returns the partition id.
    """

    from chutes.guest.gpu.allocation import GpuAllocationFailure, fabric_manager_active

    module_ids = [device.get("nvlink_module_id") for device in expected["devices"]]
    if (
        profile.should_passthrough_nvswitches(len(gpus))
        or expected["nvswitches"]
        or any(item is None for item in module_ids)
    ):
        raise GpuAllocationFailure(
            "lease_subset_invalid",
            "a partitioned lease is tiles with module ids and no NVSwitch",
        )
    physical_ids = (
        sorted(fabric_partition.get("physical_ids") or [])
        if isinstance(fabric_partition, dict)
        else None
    )
    if (
        physical_ids != sorted(module_ids)
        or len(gpus) not in platform_profile.candidate_gpu_counts
    ):
        raise GpuAllocationFailure(
            "lease_subset_invalid",
            "a partitioned lease is exactly one resolved partition of a candidate size",
            evidence={
                "module_ids": sorted(module_ids),
                "fabric_partition": fabric_partition,
            },
        )
    if not fabric_manager_active():
        raise GpuAllocationFailure(
            "fabric_manager_unavailable",
            "a partitioned host requires its running Fabric Manager",
        )
    partition_id = fabric_partition.get("partition_id")
    live = fabric_client.supported_partitions()
    entry = next((item for item in live if item["partition_id"] == partition_id), None)
    if entry is None or entry["physical_ids"] != physical_ids:
        raise GpuAllocationFailure(
            "fabric_partition_unknown",
            f"fabric partition {partition_id} is not in the live list with the "
            "lease's physical ids",
            evidence={"partition_id": partition_id, "physical_ids": physical_ids},
        )
    overlapping = [
        item["partition_id"]
        for item in live
        if item["is_active"] and set(item["physical_ids"]) & set(physical_ids)
    ]
    if overlapping:
        raise GpuAllocationFailure(
            "fabric_partition_in_use",
            f"fabric partition {partition_id} is active or overlaps an active partition",
            evidence={"partition_id": partition_id, "active_overlapping": overlapping},
        )
    return partition_id


def prepare_lease_subset(
    subset: dict,
    *,
    platform_profile,
    fabric_partition=None,
    fabric_client=None,
    refuse_sbr: bool = False,
) -> dict:
    """Prepare one lease's devices for launch, touching nothing outside the lease.

    Ancillary endpoints (sibling functions in the launch claims) are vfio-bound so their IOMMU
    groups are viable, but never enter the guest topology. ``platform_profile``'s multi-GPU mode or
    fabric tenancy clause is checked before any mutation; a ``partitioned`` lease's partition is
    activated after the vfio bind. ``refuse_sbr`` is for a whole board whose GPUs other guests may
    have used in this boot: a device that stays bound fails the launch instead of the SBR, because
    a driver that starts on a GPU after an SBR in the same boot can reset the host.
    """

    from chutes.guest.gpu.allocation import (
        GpuAllocationFailure,
        observe_lease_subset,
        validate_lease_subset_assignment,
    )
    from chutes.guest.gpu.profiles import lease_reset_args, platform_host_profile

    subset = validate_lease_subset_assignment(subset)
    expected = subset["group"]
    gpus = [device["bdf"] for device in expected["devices"]]
    try:
        profile = platform_host_profile(expected["devices"])
    except ValueError as exc:
        raise RuntimeError(
            "lease subset devices do not resolve to exactly one GPU profile"
        ) from exc
    tenancy = getattr(platform_profile, "fabric_tenancy", None)
    if fabric_partition is not None and tenancy != "partitioned":
        raise GpuAllocationFailure(
            "lease_subset_invalid",
            "a fabric partition is given only for a partitioned platform profile",
        )
    partition_id = None
    if tenancy == "spt":
        _require_spt_launch(profile, expected, gpus)
    elif tenancy == "partitioned":
        if fabric_client is None:
            from chutes.guest.gpu.fabric_partitions import FabricPartitionClient

            fabric_client = FabricPartitionClient()
        partition_id = _require_partitioned_launch(
            profile, platform_profile, expected, gpus, fabric_partition, fabric_client
        )
    else:
        _require_lease_subset_mode(profile, platform_profile, expected, gpus)
    current = observe_lease_subset(subset)
    if current != expected:
        raise RuntimeError(
            "live lease-subset topology changed; refusing device preparation"
        )
    nvswitches = (
        [item["bdf"] for item in expected["nvswitches"]]
        if profile.should_passthrough_nvswitches(len(gpus))
        else []
    )
    ancillary_entries = [
        item
        for item in expected.get("ancillary_devices", [])
        if item.get("kind") == "endpoint"
    ]
    # Reset only domains of the lease's GPUs and NVSwitches; a parked endpoint outside them aborts.
    reserved = {
        axis: {item[axis] for item in [*expected["devices"], *expected["nvswitches"]]}
        for axis in ("iommu_group", "reset_domain", "upstream_bridge")
    }
    for endpoint in ancillary_entries:
        for axis in ("iommu_group", "reset_domain", "upstream_bridge"):
            if endpoint[axis] not in reserved[axis]:
                raise RuntimeError(
                    f"parked endpoint {endpoint['bdf']} names a physical "
                    "domain outside the lease's reserved closure"
                )
    ancillary_endpoints = [item["bdf"] for item in ancillary_entries]
    reset_domains: dict[str, str] = {}
    for device in [*expected["devices"], *expected["nvswitches"]]:
        reset_domains.setdefault(device["reset_domain"], device["bdf"])

    def escalation_reset_args(bdf: str) -> list[str]:
        arguments = lease_reset_args(profile, platform_profile, bdf)
        if (tenancy == "spt" or refuse_sbr) and "--reset-with-sbr" in arguments:
            raise GpuAllocationFailure(
                "gpu_reset_not_flr",
                f"{tenancy or 'whole-board'} GPU {bdf} would need an SBR escalation; "
                "refusing before any reset",
                evidence={"bdf": bdf},
            )
        return arguments

    if tenancy is None:
        refusal = {"escalation_reset_args": escalation_reset_args} if refuse_sbr else {}
        _prepare_devices(
            gpus, nvswitches, ancillary_endpoints, profile, reset_domains, **refusal
        )
        return subset

    _prepare_devices(
        gpus,
        nvswitches,
        ancillary_endpoints,
        profile,
        reset_domains,
        check_fabric_manager=bool(platform_profile.fabric_manager_required),
        escalation_reset_args=escalation_reset_args,
    )
    if tenancy == "partitioned":
        try:
            fabric_client.activate(partition_id)
            fabric_client.wait_until_active(partition_id)
        except GpuAllocationFailure as exc:
            raise GpuAllocationFailure(
                "fabric_partition_activation_failed",
                f"fabric partition {partition_id} did not become active: {exc}",
                evidence={"partition_id": partition_id, "cause": exc.code},
            ) from exc
    return subset


def prepare_assigned_group(assignment: dict) -> dict:
    """Mutate only the assigned host group; QEMU topology is built separately."""

    assignment = validate_assignment(assignment)
    group = assignment["group"]
    verify_current_group(assignment)
    gpus = [device["bdf"] for device in group["devices"]]
    profile = GPU_PROFILES[group["model"]]
    total_gpus = len(gpus)
    nvswitches = (
        [item["bdf"] for item in group["nvswitches"]]
        if profile.should_passthrough_nvswitches(total_gpus)
        else []
    )
    ib_devices = [item["bdf"] for item in group["infiniband_devices"]]
    reset_domains: dict[str, str] = {}
    for device in [
        *group["devices"],
        *group["nvswitches"],
        *group["infiniband_devices"],
    ]:
        reset_domains.setdefault(device["reset_domain"], device["bdf"])
    _prepare_devices(gpus, nvswitches, ib_devices, profile, reset_domains)
    return assignment
