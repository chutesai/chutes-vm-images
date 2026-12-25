"""Root preparation and the switch to the owner OS.

**Every unlock (the handover step):** mount ``owner-root`` read-write at ``/run/nextroot``; create
``usr/lib/modules/<release>`` in it through descriptors and bind stage 0's own module tree there
read-only from the verity *lower* tree (``/media/root-ro``, overlayroot's read-only root: the Docker
set bridge, br_netfilter, veth, nf_tables/xt_*, overlay, ip_vs, vxlan loads under lockdown with
``module.sig_enforce=1``); write the login keys ``/run/chutes-owner/ssh/<user>`` (0600, owned by that
user) and the boot's netplan. A GPU stage 0 also binds its NVIDIA driver tree (``gpu.hand_over``).

**After the commit:** bare metal ``ready``, then the handover event (by the service), then here:
delete ``/run/chutes-vm`` (a dedicated tmpfs: unmounting it drops the TLS key, the verified claims and
every stage-0 secret file at once), delete the ``chutes_vm`` nft table, record the handover and
``systemctl soft-reboot``.

**Why /run is moved, not bind-mounted (AppArmor).** systemd's soft-reboot switch-root bind-mounts
``/run`` into the new root and lazily detaches stage 0's original ``/run``. AF_UNIX sockets bound in
stage 0 keep paths on that detached mount, which AppArmor resolves as disconnected
(security/apparmor/path.c), so confined daemons would be denied on PID 1's notify, journal and
userdb sockets. ``owner-vm-handover-run.service`` therefore runs just before
``systemd-soft-reboot.service`` and ``relocate_run`` moves (``MS_MOVE``) the prepared root out of
``/run`` and stage 0's ``/run`` into it, so systemd finds ``<root>/run`` already mounted and every
socket resolves as ``/run/...``.
"""

from __future__ import annotations

import contextlib
import ctypes
import errno
import json
import os
import shutil
from pathlib import Path
from typing import Callable, Optional

from chutes_owner_vm_stage0 import gpu
from chutes_owner_vm_stage0.integrate import Root, user_ids

NEXTROOT = Path("/run/nextroot")
RELOCATED_ROOT = Path("/.chutes-owner-vm-nextroot")
VERITY_LOWER = Path("/media/root-ro")
OWNER_SSH_DIR = Path("/run/chutes-owner/ssh")
STAGE0_SECRETS = Path("/run/chutes-vm")
HANDOVER_MARKER = Path("/run/chutes-owner-vm/handover.json")

MS_RDONLY = 1
MS_NOSUID = 2
MS_NODEV = 4
MS_BIND = 4096
MS_MOVE = 8192
MS_REC = 16384
MS_PRIVATE = 1 << 18

# The small tmpfs left at /run after the relocation. nosuid/nodev are mount flags: in the data
# string tmpfs refuses them as unknown parameters (EINVAL), which would fail owner-vm-handover-run
# and reset the VM at every handover.
RUN_TMPFS_FLAGS = MS_NOSUID | MS_NODEV
RUN_TMPFS_DATA = "mode=0755,size=1m"

# PID 1's generator output: systemd's own cleanup at soft-reboot hits the moved /run, so left in
# place stage 0's units would reach the owner OS and its fstab generator would fail.
GENERATOR_DIRS = ("generator", "generator.early", "generator.late")


def kernel_release() -> str:
    return os.uname().release


def modules_source(release: str, lower: Path = VERITY_LOWER) -> Path:
    """Stage 0's module tree from the verity lower tree (never the writable overlay)."""
    candidate = lower / "usr/lib/modules" / release
    if candidate.is_dir():
        return candidate
    return Path("/usr/lib/modules") / release


def _write_user_file(path: Path, data: bytes, uid: int, gid: int) -> None:
    temporary = path.with_name(path.name + ".tmp")
    fd = os.open(
        temporary,
        os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW | os.O_CLOEXEC,
        0o600,
    )
    try:
        os.fchown(fd, uid, gid)
        os.fchmod(fd, 0o600)
        view = memoryview(data)
        while view:
            view = view[os.write(fd, view) :]
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(temporary, path)


def write_login_keys(
    root_path: str, authorized_keys: dict, directory: Path = OWNER_SSH_DIR
) -> None:
    """``/run/chutes-owner/ssh/<user>``: one file per user, 0600 and owned by that user (a
    root-owned file defeats StrictModes for any other user); the directories root-owned 0755.
    """
    directory.mkdir(mode=0o755, parents=True, exist_ok=True)
    os.chmod(
        directory.parent, 0o755
    )  # nosec B103 - a root-owned directory sshd traverses
    os.chmod(directory, 0o755)  # nosec B103 - each user's key file is 0600
    with Root(root_path) as root:
        for user, lines in authorized_keys.items():
            uid, gid = user_ids(root, user)
            _write_user_file(
                directory / user, ("\n".join(lines) + "\n").encode("utf-8"), uid, gid
            )


async def prepare_root(
    *,
    root_device: str,
    authorized_keys: dict,
    write_netplan: Callable[[], None],
    run_command,
    nextroot: Path = NEXTROOT,
    release: Optional[str] = None,
    lower: Path = VERITY_LOWER,
) -> None:
    """The handover step for a normal unlock: the owner root mounted at ``/run/nextroot`` with stage 0's modules,
    the login keys and the netplan in place. Nothing of the owner root is executed."""
    release = release or kernel_release()
    nextroot.mkdir(mode=0o755, parents=True, exist_ok=True)
    await run_command(["mount", "-o", "rw", root_device, str(nextroot)])
    with Root(str(nextroot)) as root:
        with root.directory(f"usr/lib/modules/{release}", create=True) as directory:
            target = f"/proc/self/fd/{directory}"
            await run_command(
                [
                    "mount",
                    "--bind",
                    "-o",
                    "ro",
                    str(modules_source(release, lower)),
                    target,
                ],
                pass_fds=(directory,),
            )
    await gpu.hand_over(nextroot, run_command, lower=lower)
    write_login_keys(str(nextroot), authorized_keys)
    write_netplan()


async def drop_secrets(run_command, *, secrets: Path = STAGE0_SECRETS) -> None:
    """Delete ``/run/chutes-vm``: unmount its dedicated tmpfs (every file at once); if it is not a
    mount point (or is busy), remove the files themselves."""
    unmount = await run_command(["umount", str(secrets)], check=False)
    if unmount.returncode != 0 and secrets.exists():
        for path in sorted(secrets.rglob("*"), reverse=True):
            with contextlib.suppress(OSError):
                if path.is_dir() and not path.is_symlink():
                    path.rmdir()
                else:
                    path.unlink()


async def finish(
    run_command, *, secrets: Path = STAGE0_SECRETS, marker: Path = HANDOVER_MARKER
) -> None:
    """After the handover event: drop every stage-0 secret and the stage-0 nft table, record the
    handover for the late relocation step, then soft-reboot into the prepared root."""
    await drop_secrets(run_command, secrets=secrets)
    await run_command(["nft", "delete", "table", "inet", "chutes_vm"], check=False)
    # Unlock over SSH: the tunnel's restriction ends with stage 0 (the gateway peer stays on wg0).
    await run_command(
        ["nft", "delete", "table", "inet", "chutes_owner_unlock"], check=False
    )
    marker.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
    marker.write_text(json.dumps({"root": str(NEXTROOT)}), encoding="ascii")
    await run_command(["systemctl", "--no-block", "soft-reboot"])


# --- the late soft-reboot step (owner-vm-handover-run.service) ---------------------------------


def _libc_mount():
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mount.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_ulong,
        ctypes.c_char_p,
    ]

    def mount(source, target, fstype, flags, data=None):
        result = libc.mount(
            source.encode() if source else None,
            target.encode() if target else None,
            fstype.encode() if fstype else None,
            flags,
            data.encode() if data else None,
        )
        if result != 0:
            code = ctypes.get_errno()
            raise OSError(code, f"mount {target}: {os.strerror(code)}")

    return mount


def relocate_run(
    *,
    mount: Optional[Callable] = None,
    run: Path = Path("/run"),
    nextroot_name: str = "nextroot",
    relocated: Path = RELOCATED_ROOT,
    marker: Path = HANDOVER_MARKER,
) -> bool:
    """Drop PID 1's generator output (as its own soft-reboot cleanup would), move the prepared root
    out of /run, then stage 0's /run into it; leave a tmpfs at /run whose ``nextroot`` symlink names
    the moved root. Raw syscalls only (no tool can read /run at this point). Returns False (and
    changes nothing) when no handover was prepared."""
    mount = mount or _libc_mount()
    nextroot = run / nextroot_name
    if not marker.exists() or not os.path.ismount(nextroot):
        return False
    for name in GENERATOR_DIRS:
        shutil.rmtree(run / "systemd" / name, ignore_errors=True)
    mount(None, "/", None, MS_REC | MS_PRIVATE)
    relocated.mkdir(mode=0o755, exist_ok=True)
    mount(str(nextroot), str(relocated), None, MS_MOVE)
    with contextlib.suppress(OSError):
        nextroot.rmdir()
    target_run = relocated / run.name  # the owner root's own /run directory
    if not target_run.is_dir():
        raise RuntimeError("the owner root has no run directory")
    mount(str(run), str(target_run), None, MS_MOVE)
    mount("tmpfs", str(run), "tmpfs", RUN_TMPFS_FLAGS, RUN_TMPFS_DATA)
    os.symlink(str(relocated), str(nextroot))
    return True


def relocate_main() -> int:
    try:
        relocated = relocate_run()
    except OSError as exc:
        print(
            f"owner-vm handover: {errno.errorcode.get(exc.errno or 0, exc.errno)}",
            flush=True,
        )
        return 1
    print(
        (
            "owner-vm handover: /run carried into the owner root"
            if relocated
            else "owner-vm handover: none prepared"
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(relocate_main())
