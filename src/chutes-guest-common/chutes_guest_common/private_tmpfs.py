"""Guest-memory tmpfs roots for secrets and control state.

The scratch disk's sector tags give no freshness within a boot (the host can replay an earlier
sector), so everything whose freshness matters (custody and provisioning secrets, the provision
sentinel, the agent's runtime manifests and checkpoints) lives on tmpfs in encrypted guest memory.

``ensure_private_tmpfs`` mounts a ``nosuid,nodev,noexec`` tmpfs unless the path already is one
(idempotent across restarts: the mount lives in PID 1's namespace). ``is_private_tmpfs`` checks the
filesystem type, mount point and flags in ``/proc/self/mountinfo``, never the root inode's mode or
owner, which the services may change.
"""

from __future__ import annotations

import os
import re
import subprocess  # nosec B404 - fixed mount argv, no shell
from pathlib import Path
from typing import Callable, Optional

MOUNTINFO = "/proc/self/mountinfo"
REQUIRED_FLAGS = frozenset({"nosuid", "nodev", "noexec"})
_ESCAPE = re.compile(r"\\([0-7]{3})")


def _unescape(field: str) -> str:
    """mountinfo octal-escapes space, tab, newline and backslash in paths."""
    return _ESCAPE.sub(lambda match: chr(int(match.group(1), 8)), field)


def mount_entry(path, *, mountinfo: str = MOUNTINFO) -> Optional[tuple]:
    """``(fstype, per-mount options)`` of the top-most mount AT ``path``, else ``None``."""
    target = os.path.normpath(str(path))
    found = None
    with open(mountinfo, encoding="utf-8", errors="replace") as stream:
        for line in stream:
            left, separator, right = line.rstrip("\n").partition(" - ")
            if not separator:
                continue
            fields = left.split(" ")
            if len(fields) < 6:
                continue
            if _unescape(fields[4]) != target:
                continue
            fstype = right.split(" ", 1)[0]
            # The last matching line is the mount that is visible (a later over-mount wins).
            found = (fstype, frozenset(fields[5].split(",")))
    return found


def is_private_tmpfs(path, *, mountinfo: str = MOUNTINFO) -> bool:
    """Whether ``path`` is itself the mount point of a ``nosuid,nodev,noexec`` tmpfs."""
    try:
        entry = mount_entry(path, mountinfo=mountinfo)
    except OSError:
        return False
    if entry is None:
        return False
    fstype, options = entry
    return fstype == "tmpfs" and REQUIRED_FLAGS <= options


def mount_argv(path, size_bytes: int, *, mode: int, gid: int) -> list:
    if (
        not isinstance(size_bytes, int)
        or isinstance(size_bytes, bool)
        or size_bytes <= 0
    ):
        raise ValueError("tmpfs size must be a positive byte count")
    if not isinstance(gid, int) or isinstance(gid, bool) or gid < 0:
        raise ValueError("tmpfs gid must be a non-negative integer")
    if not isinstance(mode, int) or isinstance(mode, bool) or not 0 <= mode <= 0o7777:
        raise ValueError("tmpfs mode must be a permission mode")
    return [
        "mount",
        "-t",
        "tmpfs",
        "-o",
        f"nosuid,nodev,noexec,mode={mode:o},gid={gid},size={size_bytes}",
        "tmpfs",
        str(path),
    ]


def ensure_private_tmpfs(
    path,
    size_bytes: int,
    *,
    mode: int = 0o700,
    gid: int = 0,
    runner: Optional[Callable] = None,
    mountinfo: str = MOUNTINFO,
) -> bool:
    """Mount a private tmpfs at ``path`` unless it already is one; True when this call mounted.

    Fails closed: a failed mount, or a mount table that still does not show a private tmpfs at
    ``path`` afterwards, raises ``RuntimeError``.
    """
    if is_private_tmpfs(path, mountinfo=mountinfo):
        return False
    argv = mount_argv(path, size_bytes, mode=mode, gid=gid)
    Path(path).mkdir(mode=0o700, parents=True, exist_ok=True)
    run = runner or subprocess.run
    result = run(argv, capture_output=True, text=True, check=False)  # nosec B603
    if result.returncode != 0:
        raise RuntimeError(f"could not mount the private tmpfs at {path}")
    if not is_private_tmpfs(path, mountinfo=mountinfo):
        raise RuntimeError(f"{path} is not a private tmpfs after mounting")
    return True
