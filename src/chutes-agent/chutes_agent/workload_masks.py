"""The workload container's device-path masks.

A CPU placement's container reads no host-emulated device state (PCI configuration space, block and
virtio attributes, the emulated RTC, the ACPI tree): each such read reaches the host's VMM. The
masks are computed from the guest's sysfs at placement time:

* one ``--security-opt=mask=<p1>:<p2>:...`` element for the paths without ``:``, and
* one ``--mount=type=tmpfs,destination=<path>,ro=true,notmpcopyup`` per directory whose name
  carries ``:`` (PCI roots, ``LNXSYSTM:00``). ``notmpcopyup`` is required: copying up a PCI
  function directory fails or freezes its configuration space.

A compute type of exactly ``"gpu"`` gets no device masks (NVML and NCCL read the PCI topology); any
other value gets the CPU set. A path the forms cannot carry raises before ``podman create``. ``extra``
adds container-root masks, on a GPU placement too; ``form="tmpfs"`` (gVisor's runsc ignores ``mask=``) turns every existing
``/sys`` mask into an empty read-only tmpfs.
"""

from __future__ import annotations

import os
from pathlib import Path

# The guest's sysfs root, read at call time.
SYS_ROOT = "/sys"

# The colon-free masks: the PCI bus, block and virtio device attributes, the emulated RTC and its
# PNP tree, and the ACPI bus and firmware tables (re-rooted under the container's /sys and /proc).
_SYS_MASKS = (
    "bus/pci",
    "block",
    "class/block",
    "dev",
    "bus/virtio",
    "class/rtc",
    "devices/pnp0",
    "bus/pnp",
    "bus/acpi",
    "firmware",
)
_PROC_MASKS = ("/proc/bus/pci", "/proc/partitions", "/proc/driver/rtc")
# The ACPI device tree (its name carries ':').
_ACPI_TREE = "devices/LNXSYSTM:00"
_FORM_SEPARATORS = (",", "=")


def _pci_roots(sys_root: Path) -> set[str]:
    """Every top-level ``devices/`` directory that holds a PCI function (resolved from
    ``bus/pci/devices``), plus every ``devices/pci*`` directory; relative to ``sys_root``.
    """
    roots: set[str] = set()
    real_root = Path(os.path.realpath(sys_root))
    functions = sys_root / "bus" / "pci" / "devices"
    if functions.is_dir():
        for entry in sorted(functions.iterdir()):
            resolved = Path(os.path.realpath(entry))
            try:
                parts = resolved.relative_to(real_root).parts
            except ValueError:
                parts = ()
            if len(parts) < 2 or parts[0] != "devices":
                raise RuntimeError(
                    f"PCI function {entry.name} resolves outside the sysfs device tree; "
                    "its root cannot be masked"
                )
            roots.add(f"devices/{parts[1]}")
    devices = sys_root / "devices"
    if devices.is_dir():
        roots.update(
            f"devices/{path.name}" for path in devices.glob("pci*") if path.is_dir()
        )
    return roots


MASK_FORMS = ("mask", "tmpfs")


def _tmpfs_mount(path: str) -> str:
    return f"--mount=type=tmpfs,destination={path},ro=true,notmpcopyup"


def workload_mask_args(
    compute_type, *, sys_root=None, extra=(), form="mask"
) -> list[str]:
    """The podman ``create`` arguments that mask host-emulated device paths. ``form``: ``"mask"``
    (the default) or ``"tmpfs"`` (a gVisor container: tmpfs mounts only).
    """
    if form not in MASK_FORMS:
        raise ValueError(f"the mask form is one of {MASK_FORMS}")
    root = Path(SYS_ROOT if sys_root is None else sys_root)
    if any(":" in path or path.startswith("/") for path in extra):
        raise ValueError("an extra mask is a colon-free path relative to /sys")
    if compute_type == "gpu":
        if not extra:
            return []
        relative, colon_free = set(extra), set()
    else:
        relative, colon_free = set(_SYS_MASKS) | _pci_roots(root) | set(extra), set(_PROC_MASKS)
        if (root / _ACPI_TREE).exists():
            relative.add(_ACPI_TREE)
    colon_named = set()
    for path in relative:
        container_path = f"/sys/{path}"
        if any(separator in container_path for separator in _FORM_SEPARATORS):
            raise ValueError(
                f"mask path {container_path!r} cannot be carried by the mask forms"
            )
        if ":" in container_path:
            if not (root / path).is_dir():
                raise ValueError(f"mask path {container_path!r} is not a directory")
            colon_named.add(container_path)
        else:
            colon_free.add(container_path)
    if form == "tmpfs":
        mounts = set(colon_named)
        for container_path in colon_free:
            if not container_path.startswith("/sys/"):
                continue  # the /proc masks: absent from gVisor's procfs
            guest = root / container_path[len("/sys/") :]
            if not guest.exists():
                continue
            if not guest.is_dir():
                raise ValueError(
                    f"mask path {container_path!r} is not a directory: a tmpfs cannot cover it"
                )
            mounts.add(container_path)
        return [_tmpfs_mount(path) for path in sorted(mounts)]
    return [f"--security-opt=mask={':'.join(sorted(colon_free))}"] + [
        _tmpfs_mount(path) for path in sorted(colon_named)
    ]


def tmpfs_mask_destinations(arguments) -> list[str]:
    """The destinations of the tmpfs mounts among ``podman create`` arguments, sorted (a gVisor
    container's masks)."""
    prefix = "--mount=type=tmpfs,destination="
    found = set()
    for argument in arguments:
        if argument.startswith(prefix):
            found.add(argument[len(prefix) :].split(",", 1)[0])
    return sorted(found)
