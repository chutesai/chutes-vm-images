"""Offline integration of an owner root: file edits only.

Stage 0 never executes a binary from the owner volume. It edits files of the mounted owner root
through descriptors (``Root``: every path component is opened with ``O_NOFOLLOW`` from the root's own
descriptor, so a symlink planted in the owner volume can never redirect a write into stage 0), and it
runs exactly one tool of its own on the root: ``dpkg-divert --root``.

At a first claim (seed or image) it:

- requires an OS root: ``/etc/os-release`` (or ``/usr/lib/os-release``), ``/usr/lib/systemd/systemd``,
  the systemd-networkd unit and ``/usr/sbin/sshd`` (``image_incompatible`` otherwise);
- rewrites ``/etc/fstab``: **every** active line is commented out and the one ``owner-root`` root line
  added (an imported ``LABEL=UEFI`` line would otherwise mount stage 0's own ESP);
- moves ``/etc/netplan/*``, ``/etc/network/interfaces`` and ``/etc/systemd/network/*.network`` aside
  (stage 0 writes the boot's own netplan to ``/run``; no ``.network`` may match ``wg0``), enables
  systemd-networkd (and -resolved when present) and masks every other network manager;
- writes the networkd drop-in ``ManageForeignRoutingPolicyRules=no`` only:
  ``ManageForeignRoutes=no`` keeps the NIC ``configuring`` (the DHCP routes stage 0 left are foreign
  to the owner's networkd), so wait-online times out and logins stall for about 2 min;
- disables cloud-init and masks the Google guest agents;
- makes ``Include /etc/ssh/sshd_config.d/*.conf`` the first line of ``sshd_config``, comments out the
  root's own ``HostKey``/``ListenAddress`` lines (they are cumulative) and writes
  ``00-chutes-owner-vm.conf``;
- pins kernel packages to -1 and diverts ``update-grub``, ``grub-install`` and ``update-initramfs`` to
  no-op stubs (the stage-0 kernel is the one that boots);
- empties ``/etc/machine-id`` and replaces every image host key with a fresh Ed25519 key.
"""

from __future__ import annotations

import contextlib
import errno
import os
import re
import stat
from pathlib import PurePosixPath
from typing import Optional

from chutes_owner_vm_stage0.protocol import Refusal

DISABLED = ".chutes-owner-vm-disabled"
MARK = "#chutes-owner-vm: "
ROOT_FSTAB_LINE = "/dev/mapper/owner-root / ext4 errors=remount-ro 0 0"
OVERLAY_SERVER_IP = "10.66.0.1"
SSHD_INCLUDE = "Include /etc/ssh/sshd_config.d/*.conf"
SSHD_DROP_IN = "etc/ssh/sshd_config.d/00-chutes-owner-vm.conf"
SSHD_DROP_IN_TEXT = (
    "# chutes-owner-vm (stage 0): root over the WireGuard overlay only,\n"
    "# with the login keys stage 0 writes to /run at every unlock.\n"
    f"ListenAddress {OVERLAY_SERVER_IP}\n"
    "PermitRootLogin prohibit-password\n"
    "PasswordAuthentication no\n"
    "KbdInteractiveAuthentication no\n"
    "HostKey /etc/ssh/ssh_host_ed25519_key\n"
    "AuthorizedKeysFile /run/chutes-owner/ssh/%u\n"
)
NETWORKD_DROP_IN = "etc/systemd/networkd.conf.d/50-chutes-owner-vm.conf"
NETWORKD_DROP_IN_TEXT = (
    "# chutes-owner-vm (stage 0): keep the routing policy stage 0 configured. ManageForeignRoutes\n"
    "# stays at its default: =no leaves the NIC configuring and stalls logins.\n"
    "[Network]\n"
    "ManageForeignRoutingPolicyRules=no\n"
)
KERNEL_PIN = "etc/apt/preferences.d/chutes-owner-vm-kernel.pref"
KERNEL_PIN_TEXT = (
    "# chutes-owner-vm (stage 0): stage 0 boots its own measured kernel; kernel packages\n"
    "# installed here are never booted.\n"
    "Package: linux-image* linux-modules* linux-headers* linux-generic* linux-virtual*\n"
    "Pin: release *\n"
    "Pin-Priority: -1\n"
)
DIVERTED = (
    "/usr/sbin/update-grub",
    "/usr/sbin/grub-install",
    "/usr/sbin/update-initramfs",
)
DIVERT_SUFFIX = ".chutes-owner-vm-diverted"
NETWORK_MANAGERS = (
    "NetworkManager.service",
    "NetworkManager-wait-online.service",
    "networking.service",
    "dhcpcd.service",
    "connman.service",
    "wicked.service",
)
CLOUD_INIT_UNITS = (
    "cloud-init.service",
    "cloud-init-local.service",
    "cloud-init-main.service",
    "cloud-init-network.service",
    "cloud-config.service",
    "cloud-final.service",
    "cloud-init-hotplugd.socket",
)
GOOGLE_AGENT_UNITS = (
    "google-guest-agent.service",
    "google-guest-agent-manager.service",
    "google-guest-compat-manager.service",
    "google-osconfig-agent.service",
    "google-oslogin-cache.timer",
    "google-startup-scripts.service",
    "google-shutdown-scripts.service",
    "gce-workload-cert-refresh.timer",
)
UNIT_DIRS = ("usr/lib/systemd/system", "lib/systemd/system")
_SSH_CUMULATIVE = re.compile(r"^\s*(hostkey|listenaddress)\b", re.IGNORECASE)


class Root:
    """A mounted owner root reached only through descriptors (no symlink is ever followed)."""

    def __init__(self, path: str):
        self.path = path
        self.fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)

    def close(self) -> None:
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1

    def __enter__(self) -> "Root":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    @staticmethod
    def _parts(relative: str) -> list:
        parts = [p for p in PurePosixPath(relative).parts if p not in ("/", ".")]
        if not parts or ".." in parts:
            raise ValueError(f"unsafe owner path {relative!r}")
        return parts

    @contextlib.contextmanager
    def directory(self, relative: str, *, create: bool = False, mode: int = 0o755):
        """The directory ``relative`` (each component a real directory); created when asked."""
        current = os.dup(self.fd)
        try:
            for name in [
                p for p in PurePosixPath(relative).parts if p not in ("/", ".")
            ]:
                if name == "..":
                    raise ValueError("unsafe owner path")
                try:
                    child = os.open(
                        name,
                        os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
                        dir_fd=current,
                    )
                except FileNotFoundError:
                    if not create:
                        raise
                    os.mkdir(name, mode, dir_fd=current)
                    child = os.open(
                        name,
                        os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
                        dir_fd=current,
                    )
                    os.fchmod(child, mode)  # never the service's umask (UMask=0077)
                os.close(current)
                current = child
            yield current
        finally:
            os.close(current)

    def _split(self, relative: str):
        parts = self._parts(relative)
        return "/".join(parts[:-1]), parts[-1]

    def lstat(self, relative: str) -> Optional[os.stat_result]:
        parent, name = self._split(relative)
        try:
            with self.directory(parent) as directory:
                return os.stat(name, dir_fd=directory, follow_symlinks=False)
        except (FileNotFoundError, NotADirectoryError):
            return None
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                return None
            raise

    def exists(self, relative: str) -> bool:
        return self.lstat(relative) is not None

    def is_file(self, relative: str) -> bool:
        info = self.lstat(relative)
        return info is not None and stat.S_ISREG(info.st_mode)

    def read(self, relative: str, limit: int = 1 << 20) -> Optional[bytes]:
        parent, name = self._split(relative)
        try:
            with self.directory(parent) as directory:
                fd = os.open(
                    name,
                    os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK,
                    dir_fd=directory,
                )
        except (FileNotFoundError, NotADirectoryError):
            return None
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                return None
            raise
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                return None
            data = os.read(fd, limit + 1)
            if len(data) > limit:
                raise ValueError(f"{relative} exceeds its bound")
            return data
        finally:
            os.close(fd)

    def write(
        self,
        relative: str,
        data: bytes,
        *,
        mode: int = 0o644,
        uid: int = 0,
        gid: int = 0,
    ) -> None:
        """Replace ``relative`` atomically (temporary file, fsync, rename in the same directory)."""
        parent, name = self._split(relative)
        with self.directory(parent, create=True) as directory:
            temporary = f".{name}.chutes-owner-vm.tmp"
            with contextlib.suppress(FileNotFoundError):
                os.unlink(temporary, dir_fd=directory)
            fd = os.open(
                temporary,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
                0o600,
                dir_fd=directory,
            )
            try:
                view = memoryview(data)
                while view:
                    view = view[os.write(fd, view) :]
                os.fchown(fd, uid, gid)
                os.fchmod(fd, mode)
                os.fsync(fd)
            finally:
                os.close(fd)
            os.rename(temporary, name, src_dir_fd=directory, dst_dir_fd=directory)

    def move(self, relative: str, destination: str) -> bool:
        """Rename ``relative`` (any type, never followed) to ``destination``; False when absent."""
        if not self.exists(relative):
            return False
        source_parent, source_name = self._split(relative)
        target_parent, target_name = self._split(destination)
        with self.directory(source_parent) as source, self.directory(
            target_parent, create=True, mode=0o700
        ) as target:
            os.rename(source_name, target_name, src_dir_fd=source, dst_dir_fd=target)
        return True

    def listdir(self, relative: str) -> list:
        try:
            with self.directory(relative) as directory:
                return sorted(os.listdir(directory))
        except (FileNotFoundError, NotADirectoryError):
            return []

    def unlink(self, relative: str) -> None:
        parent, name = self._split(relative)
        with contextlib.suppress(FileNotFoundError, NotADirectoryError):
            with self.directory(parent) as directory:
                os.unlink(name, dir_fd=directory)

    def symlink(self, target: str, relative: str) -> None:
        parent, name = self._split(relative)
        with self.directory(parent, create=True) as directory:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(name, dir_fd=directory)
            os.symlink(target, name, dir_fd=directory)


# --- checks -----------------------------------------------------------------------------------------


def unit_file(root: Root, unit: str) -> Optional[str]:
    for directory in UNIT_DIRS:
        relative = f"{directory}/{unit}"
        if root.exists(relative):
            return "/" + relative
    return None


def require_os_root(root: Root) -> dict:
    """The owner root must be a systemd OS with networkd and sshd."""
    release = root.read("etc/os-release") or root.read("usr/lib/os-release")
    if release is None or not root.exists("usr/lib/systemd/systemd"):
        raise Refusal("image_incompatible")
    if unit_file(root, "systemd-networkd.service") is None or not root.exists(
        "usr/sbin/sshd"
    ):
        raise Refusal("image_incompatible")
    fields = {}
    for line in release.decode("utf-8", errors="replace").splitlines():
        key, _, value = line.partition("=")
        if key.strip() in ("ID", "VERSION_ID", "PRETTY_NAME"):
            fields[key.strip()] = value.strip().strip('"')
    return fields


# --- edits -----------------------------------------------------------------------------------------


def sanitise_fstab(text: str) -> str:
    """Every active line commented out; exactly the owner-root root line active."""
    lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            lines.append(MARK + line)
        else:
            lines.append(line)
    lines.append(ROOT_FSTAB_LINE)
    return "\n".join(lines) + "\n"


def sshd_config(text: str) -> str:
    """``Include`` first; the root's own HostKey/ListenAddress lines commented out."""
    lines = [line for line in text.splitlines() if line.strip() != SSHD_INCLUDE]
    lines = [MARK + line if _SSH_CUMULATIVE.match(line) else line for line in lines]
    return "\n".join([SSHD_INCLUDE, *lines]) + "\n"


def comment_cumulative(text: str) -> str:
    return (
        "\n".join(
            MARK + line if _SSH_CUMULATIVE.match(line) else line
            for line in text.splitlines()
        )
        + "\n"
    )


def mask(root: Root, unit: str) -> None:
    relative = f"etc/systemd/system/{unit}"
    info = root.lstat(relative)
    if info is not None and not stat.S_ISLNK(info.st_mode):
        root.move(relative, f"etc/systemd/system{DISABLED}/{unit}")
    root.symlink("/dev/null", relative)


def enable(root: Root, unit: str, target: str) -> bool:
    path = unit_file(root, unit)
    if path is None:
        return False
    root.symlink(path, f"etc/systemd/system/{target}.wants/{unit}")
    return True


def ed25519_host_key():
    """A fresh OpenSSH Ed25519 host key (private PEM, public line) from Python ``cryptography``."""
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ed25519

    key = ed25519.Ed25519PrivateKey.generate()
    private = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.OpenSSH,
        serialization.NoEncryption(),
    )
    public = (
        key.public_key()
        .public_bytes(
            serialization.Encoding.OpenSSH, serialization.PublicFormat.OpenSSH
        )
        .decode("ascii")
    )
    return private, public


def write_host_key(root: Root) -> str:
    for name in root.listdir("etc/ssh"):
        if name.startswith("ssh_host_") and (
            name.endswith("_key") or name.endswith("_key.pub")
        ):
            root.unlink(f"etc/ssh/{name}")
    private, public = ed25519_host_key()
    line = public + " chutes-owner-vm"
    root.write("etc/ssh/ssh_host_ed25519_key", private, mode=0o600)
    root.write(
        "etc/ssh/ssh_host_ed25519_key.pub", (line + "\n").encode("ascii"), mode=0o644
    )
    return " ".join(line.split()[:2])


def host_key(root: Root) -> str:
    """The persisted host key's public line; a missing or broken one is replaced."""
    raw = root.read("etc/ssh/ssh_host_ed25519_key.pub")
    private = root.is_file("etc/ssh/ssh_host_ed25519_key")
    if raw is not None and private:
        fields = raw.decode("ascii", errors="replace").split()
        if len(fields) >= 2 and fields[0] == "ssh-ed25519":
            return " ".join(fields[:2])
    return write_host_key(root)


async def divert(root_path: str, run_command) -> list:
    """``dpkg-divert --root`` (stage 0's own dpkg) to no-op stubs; skipped without a dpkg database."""
    done: list = []
    with Root(root_path) as root:
        # dpkg-divert resolves paths itself: run it only when none of the directories it touches
        # is a symlink planted in the owner root (so it can never write outside it).
        for directory in ("usr", "usr/sbin", "var", "var/lib", "var/lib/dpkg"):
            info = root.lstat(directory)
            if info is None or not stat.S_ISDIR(info.st_mode):
                return done
    for path in DIVERTED:
        # ``--listpackage`` prints LOCAL for a local diversion, a package name for a package's and
        # nothing when the path is not diverted.
        owner = await run_command(
            ["dpkg-divert", "--root", root_path, "--listpackage", path], check=False
        )
        holder = (
            owner.stdout.decode(errors="replace").strip()
            if owner.returncode == 0
            else ""
        )
        if holder == "LOCAL":
            done.append(path)
            continue
        if holder:
            continue  # a package's own diversion: left alone, no stub over its file
        await run_command(
            [
                "dpkg-divert",
                "--root",
                root_path,
                "--local",
                "--rename",
                "--divert",
                path + DIVERT_SUFFIX,
                "--add",
                path,
            ]
        )
        done.append(path)
    with Root(root_path) as root:
        for path in done:
            name = PurePosixPath(path).name
            root.write(
                path.lstrip("/"),
                (
                    "#!/bin/sh\n"
                    f"echo 'chutes-owner-vm: {name} is disabled: stage 0 boots its own measured kernel'"
                    " >&2\nexit 0\n"
                ).encode("ascii"),
                mode=0o755,
            )
    return done


async def integrate(root_path: str, run_command) -> dict:
    """The first-claim integration of the mounted owner root. Returns the os-release fields and the
    host key's public line."""
    with Root(root_path) as root:
        fields = require_os_root(root)
        fstab = root.read("etc/fstab") or b""
        root.write(
            "etc/fstab",
            sanitise_fstab(fstab.decode("utf-8", errors="replace")).encode("utf-8"),
        )
        for name in root.listdir("etc/netplan"):
            root.move(f"etc/netplan/{name}", f"etc/netplan{DISABLED}/{name}")
        root.move("etc/network/interfaces", f"etc/network/interfaces{DISABLED}")
        for name in root.listdir("etc/systemd/network"):
            if name.endswith(".network"):
                root.move(
                    f"etc/systemd/network/{name}",
                    f"etc/systemd/network{DISABLED}/{name}",
                )
        root.write(NETWORKD_DROP_IN, NETWORKD_DROP_IN_TEXT.encode("ascii"))
        enable(root, "systemd-networkd.service", "multi-user.target")
        enable(root, "systemd-networkd.socket", "sockets.target")
        enable(root, "systemd-networkd-wait-online.service", "network-online.target")
        enable(root, "systemd-resolved.service", "multi-user.target")
        for unit in NETWORK_MANAGERS + GOOGLE_AGENT_UNITS:
            mask(root, unit)
        if root.exists("etc/cloud"):
            root.write("etc/cloud/cloud-init.disabled", b"")
            for unit in CLOUD_INIT_UNITS:
                mask(root, unit)
        config = root.read("etc/ssh/sshd_config") or b""
        root.write(
            "etc/ssh/sshd_config",
            sshd_config(config.decode("utf-8", errors="replace")).encode("utf-8"),
        )
        for name in root.listdir("etc/ssh/sshd_config.d"):
            relative = f"etc/ssh/sshd_config.d/{name}"
            if (
                name.endswith(".conf")
                and relative != SSHD_DROP_IN
                and root.is_file(relative)
            ):
                text = (root.read(relative) or b"").decode("utf-8", errors="replace")
                root.write(relative, comment_cumulative(text).encode("utf-8"))
        root.write(SSHD_DROP_IN, SSHD_DROP_IN_TEXT.encode("ascii"))
        if root.exists("etc/apt"):
            root.write(KERNEL_PIN, KERNEL_PIN_TEXT.encode("ascii"))
        root.write("etc/machine-id", b"", mode=0o444)
        public = write_host_key(root)
    await divert(root_path, run_command)
    return {"os_release": fields, "host_key": public}


def user_ids(root: Root, user: str) -> tuple:
    """``(uid, gid)`` of ``user`` from the owner root's ``/etc/passwd`` (read, never executed)."""
    passwd = root.read("etc/passwd") or b""
    for line in passwd.decode("utf-8", errors="replace").splitlines():
        fields = line.split(":")
        if len(fields) >= 4 and fields[0] == user:
            try:
                return int(fields[2]), int(fields[3])
            except ValueError:
                break
    if user == "root":
        return 0, 0
    raise ValueError(f"the owner root names no user {user!r}")
