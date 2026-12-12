"""Rescue mode: a root shell in stage 0 with the owner volume decrypted.

The result (with ``rescue_host_key``, ``fs_check`` and ``fs_counters_ok``) is prepared before any
rescue action. Only after the OCK-signed rescue-commit (bare metal: guest authority sealed first)
does stage 0 extend the rescue event, drop ``/run/chutes-vm``, mount ``owner-root`` read-write at
``/mnt/owner`` **only when** ``e2fsck -n`` found it clean (otherwise it stays opened and unmounted for
a manual ``e2fsck`` with stage 0's e2fsprogs), and start its own sshd on 10.66.0.1:22: root only, the
keys message's SSH keys, stage 0's ``bash``.

Stage 0's image locks root (password ``!``, shell ``nologin``) and ships no enabled sshd; rescue
switches root to ``/bin/bash`` with a non-password ``*`` entry in the writable overlay of this boot
only, and starts ``owner-vm-rescue-sshd.service`` (the image's unit, never enabled).
"""

from __future__ import annotations

import os
from pathlib import Path

RESCUE_DIR = Path("/run/chutes-owner-vm-rescue")
RESCUE_UNIT = "owner-vm-rescue-sshd.service"
RESCUE_MOUNT = Path("/mnt/owner")
OVERLAY_SERVER_IP = "10.66.0.1"


def _write(path: Path, data: bytes, mode: int) -> None:
    temporary = path.with_name(path.name + ".tmp")
    fd = os.open(
        temporary,
        os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW | os.O_CLOEXEC,
        mode,
    )
    try:
        os.fchmod(fd, mode)
        view = memoryview(data)
        while view:
            view = view[os.write(fd, view) :]
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(temporary, path)


def sshd_config(directory: Path = RESCUE_DIR) -> str:
    return "\n".join(
        [
            "# chutes-owner-vm rescue sshd (stage 0): root only over the WireGuard overlay.",
            f"ListenAddress {OVERLAY_SERVER_IP}",
            "Port 22",
            f"HostKey {directory}/ssh_host_ed25519_key",
            f"AuthorizedKeysFile {directory}/authorized_keys/%u",
            "AllowUsers root",
            "PermitRootLogin prohibit-password",
            "AuthenticationMethods publickey",
            "PubkeyAuthentication yes",
            "PasswordAuthentication no",
            "KbdInteractiveAuthentication no",
            "UsePAM no",
            "StrictModes yes",
            "PermitTunnel no",
            "X11Forwarding no",
            "PermitUserEnvironment no",
            f"PidFile {directory}/sshd.pid",
            "Subsystem sftp internal-sftp",
            "",
        ]
    )


def prepare_host_key(directory: Path = RESCUE_DIR) -> str:
    """Create the rescue sshd's host key (before any rescue action; its public line is in the
    result); returns ``ssh-ed25519 <base64>``."""
    from chutes_owner_vm_stage0.integrate import ed25519_host_key

    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(directory, 0o700)
    private, public = ed25519_host_key()
    _write(directory / "ssh_host_ed25519_key", private, 0o600)
    _write(
        directory / "ssh_host_ed25519_key.pub", (public + "\n").encode("ascii"), 0o644
    )
    return " ".join(public.split()[:2])


def write_access(authorized_keys: dict, directory: Path = RESCUE_DIR) -> None:
    """The rescue sshd's configuration and the keys message's root keys (root-owned, 0600)."""
    keys = directory / "authorized_keys"
    keys.mkdir(mode=0o755, parents=True, exist_ok=True)
    os.chmod(keys, 0o755)  # nosec B103 - a root-owned directory; the key files are 0600
    for user, lines in authorized_keys.items():
        _write(keys / user, ("\n".join(lines) + "\n").encode("utf-8"), 0o600)
    _write(directory / "sshd_config", sshd_config(directory).encode("ascii"), 0o600)


def root_shell(etc: Path = Path("/etc")) -> None:
    """Let root log in with a key and get ``/bin/bash`` (this boot's overlay only)."""

    def rewrite(name: str, change) -> None:
        path = etc / name
        info = os.stat(path)
        lines = path.read_text(encoding="utf-8").splitlines()
        out = [
            change(line.split(":")) if line.startswith("root:") else line
            for line in lines
        ]
        _write(path, ("\n".join(out) + "\n").encode("utf-8"), info.st_mode & 0o7777)

    def shell(fields):
        fields[6] = "/bin/bash"
        return ":".join(fields)

    def password(fields):
        fields[1] = "*"
        return ":".join(fields)

    rewrite("passwd", shell)
    rewrite("shadow", password)


async def start(run_command, *, mount_clean: bool, root_device: str) -> None:
    """After the rescue event: mount when clean, then start the rescue sshd."""
    if mount_clean:
        RESCUE_MOUNT.mkdir(mode=0o755, parents=True, exist_ok=True)
        await run_command(["mount", "-o", "rw", root_device, str(RESCUE_MOUNT)])
    root_shell()
    await run_command(["systemctl", "start", RESCUE_UNIT])
