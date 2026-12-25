"""The workload container's identity: the locked-down user, or root in a user namespace.

* locked down (the default): ``--user=1000:1000 --cap-drop=ALL
  --security-opt=no-new-privileges`` with the measured native profile, then the device masks of
  ``workload_masks`` and ``--cap-add=IPC_LOCK`` on a GPU placement.
* container root (a signed ``container_root: true`` job, on a CPU or a GPU placement):

  - ``--user=0:0 --uidmap=0:B:65536 --gidmap=0:B:65536`` with B = 2^20 * (1 + int(K[:8], 16) mod
    2046), K the placement key: B..B+65535 lies in [2^20, 2^31) and outside every guest account
    (``check_id_range`` refuses a placement whose range names one);
  - ``--cap-drop=ALL`` plus the nine ``ROOT_CAPABILITIES``, effective only inside the namespace;
    ``no-new-privileges`` stays;
  - the measured ``ROOT_SECCOMP_PROFILE``, which leaves ``chroot`` to ``CAP_SYS_CHROOT`` for
    OpenSSH's privilege separation;
  - the device masks plus ``ROOT_MASKS`` (configfs, securityfs, debugfs, tracefs, bpffs, fusectl);
  - on a GPU placement, which has no device masks, ``ROOT_MASKS`` alone, and no limit on locked
    memory: ``CAP_IPC_LOCK`` counts only in the guest's own user namespace.

The compute type is host-written, so root needs it to agree with the measured root filesystem:
``"cpu"`` without ``GPU_IMAGE_MARKER`` or ``"gpu"`` with it (``require_measured_compute_type``). An
official Chutes chute never runs as root, whatever its launch says. A root placement's scratch and
secrets are owned by the container's root (``owner()``).

The container's root has no privilege outside its user namespace. NVIDIA's driver asks for an
administrator of the guest (clocks, ECC, resets, the confidential-computing ready state), and sysfs
belongs to the guest's root, so a GPU container's root changes there no more than the locked-down
user does.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from chutes_agent import workload_masks
from loguru import logger

CONTAINER_ROOT_CLAIM = "container_root"
WORKLOAD_SECCOMP_PROFILE = "/etc/chutes-agent/workload-seccomp.json"
ROOT_SECCOMP_PROFILE = "/etc/chutes-agent/workload-seccomp-root.json"
# The image's unprivileged user (``chutes`` in the images Chutes builds and in the runtime
# bundle's passwd).
CONTAINER_USER_ID = 1000
# The guest's own root, who owns podman's storage.
GUEST_ROOT = 0
ID_RANGE = 65536
ID_BASE_UNIT = 1 << 20
ID_BASE_SLOTS = 2046
ROOT_CAPABILITIES = (
    "CHOWN",
    "DAC_OVERRIDE",
    "FOWNER",
    "FSETID",
    "SETUID",
    "SETGID",
    "KILL",
    "SYS_CHROOT",
    "NET_BIND_SERVICE",
)
# Relative to the container's /sys.
ROOT_MASKS = (
    "kernel/config",
    "kernel/security",
    "kernel/debug",
    "kernel/tracing",
    "fs/bpf",
    "fs/fuse",
)
# OpenSSH's privilege-separation chroot when sshd runs as root (Debian and Ubuntu builds).
SSHD_PRIVSEP_TARGET = "/run/sshd"
# GPU artifact source manifest, in the measured root of every GPU image.
GPU_IMAGE_MARKER = Path("/etc/chutes-gpu/artifact-source.json")
PLACEMENT_IDENTITY_KEYS = (
    "server_id",
    "config_id",
    "enrollment_generation",
    "placement_generation",
    "operation_id",
)
_KEY = re.compile(r"[0-9a-f]{64}")


def measured_gpu_image() -> bool:
    """Whether this is a GPU image by its measured root (any entry at ``GPU_IMAGE_MARKER``)."""
    return os.path.lexists(GPU_IMAGE_MARKER)


def require_measured_compute_type(compute_type) -> None:
    """Refuse container root unless the (host-written) compute type is what this image is."""
    if (compute_type, measured_gpu_image()) not in (("cpu", False), ("gpu", True)):
        raise RuntimeError("container root is refused: the compute type is not this image's")


def placement_key(identity: dict) -> str:
    """The placement key: sha256 of the canonical placement identity (``RuntimeResources.key``)."""
    fields = {key: identity[key] for key in PLACEMENT_IDENTITY_KEYS}
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()


def id_base(key: str) -> int:
    """B for the placement key ``key``: 2^20 * (1 + int(key[:8], 16) mod 2046)."""
    if not isinstance(key, str) or not _KEY.fullmatch(key):
        raise ValueError("placement key must be 64 lowercase hex characters")
    return ID_BASE_UNIT * (1 + int(key[:8], 16) % ID_BASE_SLOTS)


def _account_ids(path: Path) -> list[int]:
    """The numeric IDs (third field) of an /etc/passwd or /etc/group file; a malformed line raises."""
    ids = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        fields = line.split(":")
        if len(fields) < 3 or not fields[2].isdigit():
            raise RuntimeError(f"cannot read the account IDs of {path}")
        ids.append(int(fields[2]))
    return ids


def check_id_range(
    base: int,
    *,
    passwd: Path = Path("/etc/passwd"),
    group: Path = Path("/etc/group"),
) -> None:
    """Refuse a container-root placement whose range B..B+65535 holds a guest user or group ID."""
    for path in (Path(passwd), Path(group)):
        inside = sorted(
            value for value in _account_ids(path) if base <= value < base + ID_RANGE
        )
        if inside:
            raise RuntimeError(
                f"container root refused: {path} names ID {inside[0]} inside the placement's"
                f" range {base}..{base + ID_RANGE - 1}"
            )


@dataclass(frozen=True)
class WorkloadIdentity:
    """One placement's container identity (module docstring)."""

    container_root: bool = False
    id_base: Optional[int] = None

    def __post_init__(self):
        if self.container_root is not (self.id_base is not None):
            raise ValueError("a container-root identity has exactly one ID base")
        if self.container_root and (
            type(self.id_base) is not int
            or self.id_base < ID_BASE_UNIT
            or self.id_base % ID_BASE_UNIT
            or self.id_base // ID_BASE_UNIT > ID_BASE_SLOTS
        ):
            raise ValueError("container-root ID base is outside the placement ranges")

    @classmethod
    def for_launch(cls, launch: dict) -> "WorkloadIdentity":
        """The identity of the verified launch ``launch`` (or a saved placement identity)."""
        if launch.get(CONTAINER_ROOT_CLAIM) is not True:
            return cls()
        return cls(container_root=True, id_base=id_base(placement_key(launch)))

    def owner(self) -> tuple[int, int]:
        """The on-disk owner of the workload's own scratch and secrets: the container user (1000)
        when locked down, the container's root (B) in root mode."""
        if self.container_root:
            return self.id_base, self.id_base
        return CONTAINER_USER_ID, CONTAINER_USER_ID

    def podman_args(self, compute_type, *, official: bool = False) -> list[str]:
        """The ``podman create`` user, capability, seccomp and mask arguments (module docstring).
        ``official``: one of Chutes' own chutes, which never runs as root."""
        if official and self.container_root:
            raise RuntimeError("an official chute never runs as the container's root")
        if not self.container_root:
            args = [
                f"--user={CONTAINER_USER_ID}:{CONTAINER_USER_ID}",
                "--cap-drop=ALL",
                "--security-opt=no-new-privileges",
                f"--security-opt=seccomp={WORKLOAD_SECCOMP_PROFILE}",
            ]
            args += workload_masks.workload_mask_args(compute_type)
            if compute_type == "gpu":
                args += ["--cap-add=IPC_LOCK"]
            return args
        require_measured_compute_type(compute_type)
        args = [
            "--user=0:0",
            f"--uidmap=0:{self.id_base}:{ID_RANGE}",
            f"--gidmap=0:{self.id_base}:{ID_RANGE}",
            "--cap-drop=ALL",
            *(f"--cap-add={capability}" for capability in ROOT_CAPABILITIES),
            "--security-opt=no-new-privileges",
            f"--security-opt=seccomp={ROOT_SECCOMP_PROFILE}",
            *workload_masks.workload_mask_args(compute_type, extra=ROOT_MASKS),
        ]
        if compute_type == "gpu":
            args += ["--ulimit=memlock=-1:-1"]
        return args

    @contextlib.contextmanager
    def cdi_hook_access(self, inspect: dict):
        """While the created container of ``podman inspect`` row ``inspect`` starts: let NVIDIA's CDI
        hooks find its root filesystem.

        runc runs ``createContainer`` hooks as the container's root, B in root mode, before it enters
        the container's filesystem. They read one file, the container's OCI spec
        (``<StaticDir>/config.json``, written 0644 at the start), and podman keeps the way to it at 0700
        for the guest's root, its graph root included. For the start only, B's group, and nobody else,
        may search the directories on that way that are closed. Nothing becomes listable or writable, and
        group and mode are put back however the start ends. The customer's processes start later, inside
        their own mount namespace, where this path doesn't exist. A locked-down container's hooks run as
        the guest's root: nothing changes for it.

        One start at a time: the runner starts and stops containers under one lock (``_deploy_lock``,
        ``_lifecycle_lock``), and a second start would find the first one's group on the shared
        directories."""
        if not self.container_root:
            yield
            return
        identifier, static = inspect.get("Id"), inspect.get("StaticDir")
        if (
            not isinstance(identifier, str)
            or not _KEY.fullmatch(identifier)
            or not isinstance(static, str)
        ):
            raise RuntimeError("podman did not name the created container's directory")
        userdata = Path(static)
        own, above = (userdata, userdata.parent), userdata.parents[1:]
        if (
            not userdata.is_absolute()
            or [path.name for path in (*own, above[0])]
            != ["userdata", identifier, "overlay-containers"]
            or userdata.resolve() != userdata
        ):
            raise RuntimeError("podman's container directory is not where it keeps containers")
        before = []
        try:
            for path in (*own, *above):
                state = path.lstat()
                mode = stat.S_IMODE(state.st_mode)
                if path in above and mode & stat.S_IXOTH:
                    continue
                if not stat.S_ISDIR(state.st_mode) or state.st_uid != GUEST_ROOT:
                    raise RuntimeError(f"{path} is not a directory of the guest's root")
                group = state.st_gid
                if group >= ID_BASE_UNIT:
                    # Left open for another container by an agent that was killed: closed afterwards.
                    group, mode = GUEST_ROOT, mode & ~stat.S_IRWXG
                before.append((path, group, mode))
                os.chown(path, -1, self.id_base)
                path.chmod(mode | stat.S_IXGRP)
            yield
        finally:
            # Each on its own: one that fails leaves no other open and hides no reason of the start.
            for path, group, mode in before:
                try:
                    path.chmod(mode)
                    os.chown(path, -1, group)
                except OSError as exc:
                    logger.error(f"could not close {path} again after a container start: {exc}")
