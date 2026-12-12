"""The workload container's identity: the locked-down user, or root in a user namespace.

* locked down (the default): ``--user=1000:1000 --cap-drop=ALL
  --security-opt=no-new-privileges`` with the measured native profile, then the device masks of
  ``workload_masks`` and ``--cap-add=IPC_LOCK`` on a GPU placement.
* container root (a signed ``container_root: true`` CPU job):

  - ``--user=0:0 --uidmap=0:B:65536 --gidmap=0:B:65536`` with B = 2^20 * (1 + int(K[:8], 16) mod
    2046), K the placement key: B..B+65535 lies in [2^20, 2^31) and outside every guest account
    (``check_id_range`` refuses a placement whose range names one);
  - ``--cap-drop=ALL`` plus the nine ``ROOT_CAPABILITIES``, effective only inside the namespace;
    ``no-new-privileges`` stays;
  - the measured ``ROOT_SECCOMP_PROFILE``, which leaves ``chroot`` to ``CAP_SYS_CHROOT`` for
    OpenSSH's privilege separation;
  - the device masks plus ``ROOT_MASKS`` (configfs, securityfs, debugfs, tracefs, bpffs, fusectl).

Root is refused unless the compute type is exactly ``"cpu"`` and the measured root has no
``GPU_IMAGE_MARKER`` (the compute type is host-written). A root placement's scratch and secrets are
owned by the container's root (``owner()``).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from chutes_agent import workload_masks

CONTAINER_ROOT_CLAIM = "container_root"
WORKLOAD_SECCOMP_PROFILE = "/etc/chutes-agent/workload-seccomp.json"
ROOT_SECCOMP_PROFILE = "/etc/chutes-agent/workload-seccomp-root.json"
# The image's unprivileged user (``chutes`` in the images Chutes builds and in the runtime
# bundle's passwd).
CONTAINER_USER_ID = 1000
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

    def podman_args(self, compute_type) -> list[str]:
        """The ``podman create`` user, capability, seccomp and mask arguments (module docstring)."""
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
        if compute_type != "cpu" or measured_gpu_image():
            raise RuntimeError("container root is refused on a GPU placement")
        return [
            "--user=0:0",
            f"--uidmap=0:{self.id_base}:{ID_RANGE}",
            f"--gidmap=0:{self.id_base}:{ID_RANGE}",
            "--cap-drop=ALL",
            *(f"--cap-add={capability}" for capability in ROOT_CAPABILITIES),
            "--security-opt=no-new-privileges",
            f"--security-opt=seccomp={ROOT_SECCOMP_PROFILE}",
            *workload_masks.workload_mask_args(compute_type, extra=ROOT_MASKS),
        ]
