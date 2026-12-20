"""VFIO device binding, PCI cleanup, SR-IOV VF creation, and udev rules."""

import concurrent.futures
import os
import re
import subprocess
import time

# SR-IOV VFs per InfiniBand PF for passthrough.
IB_VFS_PER_PF = 1


def ensure_sriov_vfs(pf_bdf: str, num_vfs: int = IB_VFS_PER_PF) -> bool:
    """Create SR-IOV VFs on a Physical Function; the PF stays bound to mlx5_core."""
    sriov_path = f"/sys/bus/pci/devices/{pf_bdf}/sriov_numvfs"
    if not os.path.exists(sriov_path):
        return False
    try:
        with open(sriov_path, "r") as f:
            current = int(f.read().strip())
        if current >= num_vfs:
            return True
        if current > 0:
            with open(sriov_path, "w") as f:
                f.write("0")
    except (OSError, ValueError):
        return False
    try:
        with open(sriov_path, "w") as f:
            f.write(str(num_vfs))
        return True
    except OSError:
        return False


def load_vfio_modules():
    """Load VFIO kernel modules required for PCI passthrough."""
    modules = ["vfio_pci", "vfio_iommu_type1", "vfio_virqfd"]
    for module in modules:
        try:
            subprocess.run(["modprobe", module], check=False, capture_output=True)
        except Exception:
            pass


def bind_device_to_vfio(device_bdf: str):
    """Bind a single device to vfio-pci via driver_override.

    A bound device (e.g. mlx5_core) is unbound first: driver_override and probe may not take over.
    """
    driver_override_path = f"/sys/bus/pci/devices/{device_bdf}/driver_override"
    driver_link = f"/sys/bus/pci/devices/{device_bdf}/driver"
    try:
        with open(driver_override_path, "w") as f:
            f.write("vfio-pci")
        if os.path.islink(driver_link):
            driver_name = os.path.basename(os.path.realpath(driver_link))
            if driver_name != "vfio-pci":
                unbind_path = f"/sys/bus/pci/drivers/{driver_name}/unbind"
                if os.path.exists(unbind_path):
                    with open(unbind_path, "w") as f:
                        f.write(device_bdf)
        with open("/sys/bus/pci/drivers_probe", "w") as f:
            f.write(device_bdf)
    except Exception as e:
        print(f"  Warning: Failed to bind {device_bdf} to vfio-pci: {e}")


def _get_bound_driver(device_bdf: str) -> str | None:
    """Return the driver name currently bound to a PCI device, or None."""
    driver_link = f"/sys/bus/pci/devices/{device_bdf}/driver"
    if os.path.islink(driver_link):
        return os.path.basename(os.path.realpath(driver_link))
    return None


def _is_vfio_bound(device_bdf: str) -> bool:
    """True if the device is on vfio-pci and exposes a vfio-dev cdev.

    QEMU's iommufd path opens the cdev, which can lag the bind after a CC/PPCIe-mode reset.
    """
    if _get_bound_driver(device_bdf) != "vfio-pci":
        return False
    try:
        return bool(os.listdir(f"/sys/bus/pci/devices/{device_bdf}/vfio-dev"))
    except OSError:
        return False


def bind_explicit_devices_to_vfio(devices: list[str], settle_timeout: float = 15.0):
    """Bind only the given BDFs to vfio-pci and poll until each exposes a vfio-dev cdev.

    The bind can fail silently (a GPU still re-enumerating after its mode reset, or re-claimed by
    nvidia), so stragglers are re-probed and any left raise here rather than as a QEMU open error.
    """
    load_vfio_modules()
    for device in devices:
        bind_device_to_vfio(device)

    deadline = time.time() + settle_timeout
    pending = [d for d in devices if not _is_vfio_bound(d)]
    while pending and time.time() < deadline:
        time.sleep(2)
        for device in pending:
            if not _is_vfio_bound(device):
                bind_device_to_vfio(device)  # re-probe a straggler
        pending = [d for d in pending if not _is_vfio_bound(d)]

    for device in devices:
        if device not in pending:
            print(f"    {device} → vfio-pci")

    if pending:
        details = ", ".join(
            f'{d} (driver={_get_bound_driver(d) or "none"})' for d in pending
        )
        raise RuntimeError(
            f"Failed to bind device(s) to vfio-pci after {settle_timeout:.0f}s: "
            f"{details}. A GPU that did not survive its CC/PPCIe-mode reset "
            f"(config space reads 0xffff) or was re-claimed by the nvidia driver "
            f"causes this. Check `lspci -nnks <bdf>` and `dmesg`; a host reboot "
            f"usually clears a wedged GPU. Aborting before QEMU launch."
        )


def _sysfs_write(path: str, value: str, timeout: float = 10.0) -> bool:
    """Write to a sysfs file via subprocess with a timeout.

    A direct write can block in uninterruptible sleep when a device's config space is inaccessible.
    """
    try:
        result = subprocess.run(
            ["sudo", "bash", "-c", f"echo {value} > {path}"],
            timeout=timeout,
            capture_output=True,
        )
        return result.returncode == 0
    except subprocess.TimeoutExpired:
        return False
    except OSError:
        return False


def has_stale_vfio_devices(devices: list[str]) -> bool:
    """Return True if any device in the list is currently bound to vfio-pci."""
    return any(_get_bound_driver(bdf) == "vfio-pci" for bdf in devices)


# The unbind writer ``_sysfs_write`` starts (``sudo bash -c "echo <bdf> > .../unbind"``).
_VFIO_UNBIND_WRITER = re.compile(
    r"(?:^|\s)-c echo \S+ > /sys/bus/pci/drivers/vfio-pci/unbind$"
)


def in_flight_pci_tasks() -> list[str]:
    """Return cmdlines of unfinished vfio-pci unbinds and D-state nvidia-gpu-tools tasks.

    An unbind writer counts in any state but a zombie: ``vfio_pci_remove`` waits for the
    device's last user in an interruptible sleep (state S) while it holds the device lock, and
    the device's ``driver`` link is already gone by then, so only the writer shows it.
    """
    try:
        result = subprocess.run(
            ["ps", "-eo", "stat,args"],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (subprocess.TimeoutExpired, OSError):
        return []
    if result.returncode != 0:
        return []
    tasks: list[str] = []
    for line in result.stdout.splitlines():
        stat, _, args = line.strip().partition(" ")
        if _VFIO_UNBIND_WRITER.search(args.strip()) and not stat.startswith("Z"):
            tasks.append(line.strip())
        elif stat.startswith("D") and "nvidia-gpu-tools" in args:
            tasks.append(line.strip())
    return tasks


def pci_operations_wedged() -> bool:
    """Return True if a vfio-pci unbind is unfinished or nvidia-gpu-tools is stuck in D state.

    An SBR or CC-mode command on such a device blocks behind its device lock.
    """
    return bool(in_flight_pci_tasks())


def wait_pci_operations_idle(timeout_secs: float = 90.0) -> bool:
    """Wait for unfinished vfio unbinds and D-state gpu-tools tasks; True when none remain.

    A timed-out unbind subprocess can still complete in the kernel shortly after.
    """
    deadline = time.time() + timeout_secs
    while time.time() < deadline:
        if not pci_operations_wedged():
            return True
        time.sleep(2)
    return False


def unbind_non_vfio_drivers(devices: list[str]) -> list[str]:
    """Unbind devices from any non-vfio driver so nvidia-gpu-tools can access config space.

    Returns the unbound BDFs.
    """
    unbound = []
    for bdf in devices:
        driver = _get_bound_driver(bdf)
        if driver is None or driver == "vfio-pci":
            continue
        print(f"    {bdf} bound to {driver} — unbinding...")
        unbind_path = f"/sys/bus/pci/drivers/{driver}/unbind"
        ok = _sysfs_write(unbind_path, bdf, timeout=10.0)
        if ok:
            unbound.append(bdf)
            print(f"    {bdf} unbound from {driver}")
        else:
            print(f"    Warning: could not unbind {bdf} from {driver} (timeout)")
    return unbound


def unbind_stale_vfio_devices(
    devices: list[str],
    per_device_timeout: float = 45.0,
) -> int:
    """Unbind devices from vfio-pci and clear driver_override, in parallel.

    A device can take ~30 s to respond after an SBR. No-op on first boot.
    """
    stale = [bdf for bdf in devices if _get_bound_driver(bdf) == "vfio-pci"]
    if not stale:
        return 0

    def _unbind_one(bdf: str) -> tuple[str, bool]:
        unbind_path = "/sys/bus/pci/drivers/vfio-pci/unbind"
        override_path = f"/sys/bus/pci/devices/{bdf}/driver_override"
        ok = _sysfs_write(unbind_path, bdf, timeout=per_device_timeout)
        if ok:
            _sysfs_write(override_path, "", timeout=5.0)
        return bdf, ok

    print(f"    Unbinding {len(stale)} device(s) in parallel...", flush=True)
    results: dict[str, bool] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(stale)) as pool:
        futures = {pool.submit(_unbind_one, bdf): bdf for bdf in stale}
        for future in concurrent.futures.as_completed(futures):
            bdf, ok = future.result()
            results[bdf] = ok
            if ok:
                print(f"    {bdf} unbound")
            else:
                print(
                    f"    Warning: {bdf} unbind timed out after {per_device_timeout}s"
                )

    succeeded = sum(1 for v in results.values() if v)
    failed = sum(1 for v in results.values() if not v)
    if succeeded:
        print(f"  Unbound {succeeded} stale vfio-pci device(s)")
    if failed:
        print(
            f"  Warning: {failed} device(s) could not be unbound (may need host reboot)"
        )
    return failed


def install_udev_rules(scripts_dir: str):
    """Install the vfio-passthrough udev rules if not already present.

    The rules file ships on the L0 under ``scripts_dir``, not in this repository.
    """
    udev_rules_src = os.path.join(scripts_dir, "devices", "vfio-passthrough.rules")
    udev_rules_dst = "/etc/udev/rules.d/vfio-passthrough.rules"
    if not os.path.exists(udev_rules_src):
        raise FileNotFoundError(
            f"Udev rules file not found: {udev_rules_src}. "
            "The L0 host image ships it in the scripts directory."
        )
    if not os.path.exists(udev_rules_dst):
        print("  Installing udev rules...")
        subprocess.check_call(
            ["sudo", "cp", udev_rules_src, "/etc/udev/rules.d/"],
            stderr=subprocess.STDOUT,
        )
        subprocess.check_call(
            ["sudo", "udevadm", "control", "--reload-rules"],
            stderr=subprocess.STDOUT,
        )
        subprocess.check_call(
            ["sudo", "udevadm", "trigger"],
            stderr=subprocess.STDOUT,
        )
    else:
        print("  Udev rules already present (skipping install)")
