"""PCI device discovery for GPU, NVSwitch, and InfiniBand devices; read-only."""

import glob
import hashlib
import os
import platform
import re
import shutil
import subprocess

from chutes.guest.gpu.profiles import GPU_PROFILES, GpuProfile, resolve_profile
from chutes.guest.gpu.tools import ensure_gpu_tools_available
from chutes.guest.gpu.topology import FlatTopology, NumaTopology, TopologyFingerprint
from chutes.guest.qemu import QEMU_SANDBOX_OPTION
from chutes.guest.tdx_profiles import SUPPORTED_QEMU_BY_OS as _SUPPORTED_QEMU_BY_OS
from chutes.guest.tdx_profiles import load_tdx_launch_contract

_NVIDIA_VENDOR = "10de"
_MELLANOX_VENDOR = "15b3"


def detect_host_cpus() -> int | None:
    """Return the host's logical CPU count from /sys/devices/system/cpu/present, or None.

    ``present`` counts offline CPUs too.
    """
    try:
        present = open("/sys/devices/system/cpu/present").read().strip()
        parts = present.split(",")
        last = parts[-1]
        if "-" in last:
            return int(last.split("-")[1]) + 1
        return int(last) + 1
    except (OSError, ValueError):
        return None


def detect_host_sockets() -> int | None:
    """Return the number of distinct physical_package_id values in sysfs, or None."""
    packages: set[str] = set()
    for path in glob.glob(
        "/sys/devices/system/cpu/cpu[0-9]*/topology/physical_package_id"
    ):
        try:
            packages.add(open(path).read().strip())
        except OSError:
            continue
    return len(packages) if packages else None


def detect_numa_node_count() -> int:
    """Return the number of NUMA nodes visible to the OS from sysfs."""
    return len(glob.glob("/sys/devices/system/node/node[0-9]*"))


def detect_host_mem_gb() -> int | None:
    """Return total host RAM in GB from /proc/meminfo MemTotal, or None."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) // (1024 * 1024)
    except (OSError, ValueError, IndexError):
        return None
    return None


# Upstream QEMU version per Ubuntu release; distro SRU revisions do not move RTMR0.
SUPPORTED_QEMU_BY_OS = _SUPPORTED_QEMU_BY_OS


def detect_os_version() -> str | None:
    """Return the host OS VERSION_ID (e.g. '26.04') from /etc/os-release, or None."""
    try:
        return platform.freedesktop_os_release().get("VERSION_ID")
    except (OSError, AttributeError):
        return None


def detect_qemu_version(qemu_binary: str = "qemu-system-x86_64") -> str | None:
    """Return the host qemu-system-x86_64 upstream version (e.g. '10.2.1'), or None."""
    try:
        out = subprocess.run(
            [qemu_binary, "--version"],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return None
    match = re.search(r"version (\d+(?:\.\d+)*)", out.stdout)
    return match.group(1) if match else None


def require_qemu_sandbox_support(qemu_binary: str) -> None:
    """Refuse a CPU launch unless ``qemu_binary`` accepts the launch's ``-sandbox`` option.

    ``-version`` makes QEMU parse the option as the launch does and exit before any VM starts;
    there is no unsandboxed fallback.
    """
    refusal = (
        f"host QEMU {qemu_binary} does not accept -sandbox {QEMU_SANDBOX_OPTION}; "
        "refusing to launch"
    )
    try:
        out = subprocess.run(
            [qemu_binary, "-sandbox", QEMU_SANDBOX_OPTION, "-version"],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError) as exc:
        raise ValueError(refusal) from exc
    if out.returncode != 0 or "QEMU emulator version" not in (out.stdout or ""):
        raise ValueError(refusal)


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as infile:
        for chunk in iter(lambda: infile.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_host_qemu_supported(
    *,
    require_measured_contract: bool = False,
    qemu_binary: str = "qemu-system-x86_64",
    expected_sha256: str | None = None,
    expected_machine_type: str | None = None,
) -> None:
    """Raise ValueError unless the host runs its OS release's expected QEMU (TDX launches).

    With ``expected_sha256`` (a role-scoped contract) it checks that binary's digest and machine
    type instead. An operator pre-flight: the Chutes validator's RTMR0 match is the gate.
    """
    qemu_version = detect_qemu_version(qemu_binary)
    if qemu_version is None:
        raise ValueError(
            "Could not determine the host QEMU version "
            "(`qemu-system-x86_64 --version`). Install qemu-system-x86 and retry."
        )
    if expected_sha256 is not None:
        if not re.fullmatch(r"[0-9a-f]{64}", expected_sha256):
            raise ValueError("expected QEMU sha256 is malformed")
        if not os.path.isfile(qemu_binary):
            raise ValueError(f"role-scoped QEMU binary is unavailable: {qemu_binary}")
        actual_digest = _sha256_file(qemu_binary)
        if actual_digest != expected_sha256:
            raise ValueError(
                "The role-scoped QEMU binary does not match the measured launch contract: "
                f"expected sha256 {expected_sha256}, got {actual_digest}."
            )
        machine_match = re.fullmatch(
            r"pc-q35-([0-9]+\.[0-9]+)", expected_machine_type or ""
        )
        if machine_match is None or not qemu_version.startswith(
            machine_match.group(1) + "."
        ):
            raise ValueError(
                f"QEMU {qemu_version} does not provide measured machine "
                f"{expected_machine_type!r}"
            )
        return
    os_version = detect_os_version()
    expected = SUPPORTED_QEMU_BY_OS.get(os_version or "")
    if expected is None:
        raise ValueError(
            f"Host OS release {os_version!r} is not supported "
            f"{list(SUPPORTED_QEMU_BY_OS)}. Supported releases ship a QEMU whose "
            f"RTMR0 is baselined."
        )
    if qemu_version != expected:
        raise ValueError(
            f"Host OS {os_version} ships (and we baseline) QEMU {expected}, but "
            f"found QEMU {qemu_version}. A different QEMU generates different guest "
            f"ACPI tables → a different TDX RTMR0 → rejected at attestation. Update "
            f"to the release's QEMU (`sudo apt update && sudo apt full-upgrade`)."
        )
    if require_measured_contract:
        contract = load_tdx_launch_contract()
        resolved_binary = shutil.which(qemu_binary)
        if resolved_binary is None:
            raise ValueError("qemu-system-x86_64 is unavailable")
        actual_digest = _sha256_file(resolved_binary)
        if actual_digest != contract.qemu_binary_sha256:
            raise ValueError(
                "The QEMU binary does not match the measured TDX launch contract: "
                f"expected sha256 {contract.qemu_binary_sha256}, got {actual_digest}. "
                "Install the pinned package before launching a direct-boot TD."
            )


# NVSwitch device ID (H100/H200 HGX).
_PCI_DEVICE_NVSWITCH = "22a3"


def _extract_device_id(lspci_line: str, vendor: str = "10de") -> str | None:
    """Extract PCI device ID from lspci line, e.g. [10de:2901] -> 2901."""
    match = re.search(rf"\[{vendor}:([0-9a-f]{{4}})\]", lspci_line, re.IGNORECASE)
    return match.group(1).lower() if match else None


def _lspci_lines(vendor: str) -> list[str]:
    """Return lspci -Dnn lines matching the given PCI vendor ID.

    -D gives full-domain BDFs, as nvidia-gpu-tools and sysfs use.
    """
    output = subprocess.check_output(["lspci", "-Dnn"], stderr=subprocess.STDOUT)
    return [line for line in output.decode().splitlines() if vendor in line]


def _match_gpu_model(lspci_line: str, host_cpus: int | None = None) -> str | None:
    """Return the GPU_PROFILES key for an lspci line, or None.

    Profiles sharing a device ID (B200, B200_XEON6) must be told apart by an exact ``host_cpus``
    match; otherwise ValueError, since a guessed profile has no measurement baseline.
    """
    device_id = _extract_device_id(lspci_line, _NVIDIA_VENDOR)
    if not device_id:
        return None
    matches = [
        (name, profile)
        for name, profile in GPU_PROFILES.items()
        if profile.matches_device_id(device_id)
    ]
    if not matches:
        return None
    if len(matches) == 1:
        return matches[0][0]

    known = {name: p.host_cpus for name, p in matches}
    if host_cpus is None:
        raise ValueError(
            f"Device ID {device_id} matches multiple profiles {known} but the host "
            f"CPU count could not be determined to disambiguate. Unsupported or "
            f"undetermined topology — refusing to guess a profile."
        )
    exact = [(name, p) for name, p in matches if p.host_cpus == host_cpus]
    if len(exact) == 1:
        return exact[0][0]
    raise ValueError(
        f"Device ID {device_id} matches multiple profiles {known} but none "
        f"has host_cpus={host_cpus}. Add a new profile for this CPU topology."
    )


def _is_known_gpu(lspci_line: str) -> bool:
    """True if the lspci line's device ID matches a known profile; never raises on a shared id."""
    device_id = _extract_device_id(lspci_line, _NVIDIA_VENDOR)
    if not device_id:
        return False
    return any(p.matches_device_id(device_id) for p in GPU_PROFILES.values())


def detect_nvidia_gpus() -> list[str]:
    """Detect NVIDIA GPU BDFs via lspci (vendor 10de, device IDs from GpuProfile.pci_device_ids)."""
    devices = []
    for line in _lspci_lines(_NVIDIA_VENDOR):
        parts = line.strip().split()
        if not parts:
            continue
        if _is_known_gpu(line):
            devices.append(parts[0])
    return sorted(devices)


def detect_gpu_numa_nodes(gpu_bdfs: list[str]) -> list[int]:
    """Return the sorted NUMA nodes of the GPUs, skipping -1 and unreadable nodes."""
    nodes: set[int] = set()
    for bdf in gpu_bdfs:
        numa_path = f"/sys/bus/pci/devices/{bdf}/numa_node"
        try:
            with open(numa_path) as f:
                node = int(f.read().strip())
            if node >= 0:
                nodes.add(node)
        except (OSError, ValueError):
            continue
    return sorted(nodes)


def get_gpu_bdfs() -> list[str] | None:
    """Get GPU BDFs from nvidia-gpu-tools --query-cc-mode; None if unavailable or empty."""
    try:
        cmd = ensure_gpu_tools_available()
        out = subprocess.run(
            [cmd, "--query-cc-mode"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if out.returncode != 0:
            return None
        bdf_re = re.compile(
            r"\s+\d+\s+GPU\s+([0-9a-f]{4}:[0-9a-f]{2,4}:[0-9a-f]{2}\.[0-9])",
            re.IGNORECASE,
        )
        bdfs = []
        for line in (out.stdout or "").splitlines():
            m = bdf_re.search(line)
            if m:
                bdfs.append(m.group(1))
        return sorted(bdfs) if bdfs else None
    except (FileNotFoundError, subprocess.TimeoutExpired, ValueError, RuntimeError):
        return None


def _device_numa_layout(bdfs: list[str]) -> tuple[int, ...]:
    """Per-device host NUMA node in sorted-BDF order; -1 when unreadable."""
    layout: list[int] = []
    for bdf in sorted(bdfs):
        try:
            with open(f"/sys/bus/pci/devices/{bdf}/numa_node") as f:
                layout.append(int(f.read().strip()))
        except (OSError, ValueError):
            layout.append(-1)
    return tuple(layout)


def host_topology_fingerprint(
    profile: GpuProfile,
    gpu_bdfs: list[str],
    nvswitch_bdfs: list[str],
    ib_bdfs: list[str],
) -> TopologyFingerprint:
    """RTMR0-relevant fingerprint of the passed-through GPUs, NVSwitches and IB PFs.

    Same fingerprint, same RTMR0 for a given profile, QEMU and image.
    """
    node_count = detect_numa_node_count()
    if profile.enable_numa_topology and node_count == 2:
        return NumaTopology(
            gpu_nodes=_device_numa_layout(gpu_bdfs),
            nvswitch_nodes=_device_numa_layout(nvswitch_bdfs),
            ib_nodes=_device_numa_layout(ib_bdfs),
        )
    return FlatTopology(
        gpu_count=len(gpu_bdfs),
        nvswitch_count=len(nvswitch_bdfs),
        ib_count=len(ib_bdfs),
    )


def detect_nvswitches() -> list[str]:
    """Detect NVSwitch BDFs via lspci (vendor 10de, device ID 22a3)."""
    devices = []
    for line in _lspci_lines(_NVIDIA_VENDOR):
        parts = line.strip().split()
        if not parts:
            continue
        device_id = _extract_device_id(line, _NVIDIA_VENDOR)
        if device_id == _PCI_DEVICE_NVSWITCH:
            devices.append(parts[0])
    return sorted(devices)


def get_gpu_models_from_lspci(bdfs: list[str]) -> dict[str, str]:
    """Map each GPU BDF to its GPU_PROFILES key (or 'default') via lspci.

    The host CPU count disambiguates profiles sharing a device ID (ValueError if none matches).
    """
    host_cpus = detect_host_cpus()
    bdf_set = set(bdfs)
    result = {}
    for line in _lspci_lines(_NVIDIA_VENDOR):
        parts = line.strip().split()
        if not parts:
            continue
        bdf = parts[0]
        if bdf not in bdf_set:
            continue
        result[bdf] = _match_gpu_model(line, host_cpus=host_cpus) or "default"
    return result


# PCI class 0207: InfiniBand controller.
_PCI_CLASS_INFINIBAND = "0207"


def _is_vf(bdf: str) -> bool:
    """Return True if device is an SR-IOV Virtual Function (has physfn)."""
    physfn = f"/sys/bus/pci/devices/{bdf}/physfn"
    return os.path.exists(physfn)


def detect_cx7_bridge_pfs() -> list[str]:
    """Detect ConnectX-7 NVSwitch bridge PF BDFs (VPD SMDL=SW_MNG).

    They stay on the host for Fabric Manager: on B200/B300 HGX the NVSwitches are reached only
    through these PFs; plain ConnectX-7 NICs share the device id but lack the VPD marker.
    """
    bridge_pfs = []
    for line in _lspci_lines(_MELLANOX_VENDOR):
        parts = line.strip().split()
        if not parts:
            continue
        if f"[{_PCI_CLASS_INFINIBAND}]" not in line:
            continue
        bdf = parts[0]
        if _is_vf(bdf):
            continue
        try:
            result = subprocess.run(
                ["lspci", "-vv", "-s", bdf],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if "SMDL=SW_MNG" in result.stdout:
                bridge_pfs.append(bdf)
        except (subprocess.TimeoutExpired, OSError):
            continue
    return sorted(bridge_pfs)


def detect_infiniband_pfs(exclude_bdfs: list[str] | None = None) -> list[str]:
    """Detect InfiniBand PF BDFs (vendor 15b3, class 0207, not VF); PFs stay on mlx5_core.

    Pass :func:`detect_cx7_bridge_pfs` as ``exclude_bdfs`` to keep NVSwitch bridge PFs out.
    """
    excluded = set(exclude_bdfs) if exclude_bdfs else set()
    devices = []
    for line in _lspci_lines(_MELLANOX_VENDOR):
        parts = line.strip().split()
        if not parts:
            continue
        if f"[{_PCI_CLASS_INFINIBAND}]" not in line:
            continue
        bdf = parts[0]
        if _is_vf(bdf):
            continue
        if bdf in excluded:
            continue
        devices.append(bdf)
    return sorted(devices)


def detect_infiniband_vfs(pf_bdfs: list[str]) -> list[str]:
    """Return VF BDFs whose Physical Function is in pf_bdfs."""
    pf_set = set(pf_bdfs)
    vfs = []
    for line in _lspci_lines(_MELLANOX_VENDOR):
        parts = line.strip().split()
        if not parts:
            continue
        if f"[{_PCI_CLASS_INFINIBAND}]" not in line:
            continue
        bdf = parts[0]
        if not _is_vf(bdf):
            continue
        try:
            physfn_path = os.path.realpath(f"/sys/bus/pci/devices/{bdf}/physfn")
            pf_bdf = os.path.basename(physfn_path)
            if pf_bdf in pf_set:
                vfs.append(bdf)
        except OSError:
            continue
    return sorted(vfs)


def detect_infiniband_devices() -> list[str]:
    """Detect InfiniBand devices for passthrough: the PFs' SR-IOV VFs if any, else the PFs."""
    pfs = detect_infiniband_pfs()
    if not pfs:
        return []
    vfs = detect_infiniband_vfs(pfs)
    return vfs if vfs else pfs


def detect_profile() -> GpuProfile:
    """Match the probed host topology exactly to a registered GpuProfile (ValueError otherwise)."""
    gpu_bdfs = get_gpu_bdfs() or detect_nvidia_gpus()
    if not gpu_bdfs:
        raise ValueError("No GPU devices detected on this host.")

    gpu_models = get_gpu_models_from_lspci(gpu_bdfs)
    profile = resolve_profile(gpu_models)
    total_gpus = len(gpu_bdfs)

    detected_sockets = detect_host_sockets()
    if detected_sockets is not None and detected_sockets != profile.host_sockets:
        raise ValueError(
            f"Socket count mismatch: profile '{profile.name}' expects "
            f"{profile.host_sockets} socket(s), detected {detected_sockets}. "
            f"Verify lscpu and add a new profile if this is a different server SKU."
        )

    nvswitch_bdfs: list[str] = []
    if profile.should_passthrough_nvswitches(total_gpus):
        nvswitch_bdfs = detect_nvswitches()
        if not nvswitch_bdfs:
            raise ValueError(
                f"Profile '{profile.name}' requires NVSwitches for {total_gpus} GPU(s) "
                f"but none were detected. "
                f"Verify with: lspci -Dnn | grep '\\[0680\\]' | grep '10de'"
            )

    ib_bdfs: list[str] = []
    if profile.should_passthrough_infiniband:
        ib_bdfs = detect_infiniband_pfs(exclude_bdfs=detect_cx7_bridge_pfs())
        if not ib_bdfs:
            print(
                f"  Note: profile '{profile.name}' supports InfiniBand passthrough "
                f"but no IB devices detected on this host — skipping IB passthrough."
            )

    # The live topology drives RTMR0, so it must be baselined; an empty set is not enforced.
    baselined = profile.baselined_topologies
    if baselined:
        fingerprint = host_topology_fingerprint(
            profile, gpu_bdfs, nvswitch_bdfs, ib_bdfs
        )
        if fingerprint not in baselined:
            raise ValueError(
                f"Host topology {fingerprint} is not baselined for profile "
                f"'{profile.name}'. Known: {sorted(baselined, key=str)}. This host would "
                f"attest with an unbaselined RTMR0 and be rejected."
            )

    return profile
