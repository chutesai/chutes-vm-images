"""What the host allows a guest's QEMU: the one form of its TAP and the user it runs as.

Every guest kind goes through here (storage, managed CPU and GPU guests, customers' VMs, TDX and
SEV-SNP). Nothing in this module is measured: the guest's tables and registers do not depend on the
network backend (the predictor uses ``hubport``) nor on the process's user.
"""

import glob
import grp
import os
import shutil
from pathlib import Path

# Frames go through QEMU itself, without a virtio-net header between QEMU and the TAP. The two
# belong together: neither is used alone.
TAP_FORM = {"vhost": "off", "vnet_hdr": "off"}
_TAP_OPTIONS = frozenset({"id", "ifname", "script", "downscript", "queues", *TAP_FORM})
# include/uapi/linux/if_tun.h
IFF_VNET_HDR = 0x4000

# One user per running guest, by its vsock CID, which is unique on the host. The numbers need no
# account: they are above every range that Debian, Ubuntu and systemd hand out
# (systemd's docs/UIDS-GIDS.md lists 1879048192 to 2147352575 as unused). A CID can be larger than
# that range, so its lower 27 bits count; the slots of a host are neighbouring numbers.
GUEST_USER_BASE = 1879048192
_GUEST_USERS = 2**27
_MAX_GUEST_CID = 2**32 - 1
# The quote service's socket file is 0660 qgsd:qgsd, and QEMU opens it at every quote, long after it
# gave root up. So a TDX guest's QEMU has its own user and this group; the group owns nothing of
# another guest.
QUOTE_SERVICE_GROUP = "qgsd"


def guest_user(guest_cid: int) -> int:
    if not isinstance(guest_cid, int) or not 3 <= guest_cid <= _MAX_GUEST_CID:
        raise ValueError(f"invalid guest CID {guest_cid!r}")
    return GUEST_USER_BASE + guest_cid % _GUEST_USERS


def asks_for_quotes(argv: list[str]) -> bool:
    """Whether this QEMU command asks the host's quote service (every TDX guest does)."""
    return any('"quote-generation-socket"' in argument for argument in argv)


def guest_group(guest_cid: int, quotes: bool) -> int:
    """The guest's own number, or the quote service's group for a guest that asks it."""
    if quotes:
        try:
            return grp.getgrnam(QUOTE_SERVICE_GROUP).gr_gid
        except KeyError:
            pass  # no quote service on this machine: there is nothing to open either
    return guest_user(guest_cid)


def tap_netdev(ifname: str, queues: int) -> str:
    """The ``-netdev`` value of a guest's TAP."""
    if not ifname or any(character in ifname for character in ",=/ \n\x00"):
        raise ValueError(f"invalid TAP name {ifname!r}")
    form = ",".join(f"{key}={value}" for key, value in TAP_FORM.items())
    return (
        f"tap,id=n0,ifname={ifname},script=no,downscript=no,{form},queues={int(queues)}"
    )


def require_qemu_devices(argv: list[str]) -> None:
    """QEMU serves all virtual devices of a guest itself.

    A driver that is served elsewhere says so in its name. A TAP's options are left to ``tap_of``,
    which reads them one by one. A configuration file would add devices that the command does not show.
    """
    for option, value in zip(["", *argv], argv):
        if value in {"-readconfig", "--readconfig"}:
            raise ValueError(f"a guest's devices stand in its command, not {value}")
        if "vhost" in value and not (option == "-netdev" and value.startswith("tap,")):
            raise ValueError(f"QEMU serves all virtual devices itself, not {value}")


def tap_of(argv: list[str]) -> str | None:
    """The TAP this QEMU command opens, or None for user-mode networking.

    Refuses a device that QEMU does not serve itself, every other network backend and every TAP that is
    not in the one form, so no launch path can start a guest differently.
    """
    require_qemu_devices(argv)
    taps = []
    for index, argument in enumerate(argv):
        if argument in {"-net", "-nic", "--net", "--nic", "--netdev"}:
            raise ValueError(f"guest networking uses -netdev only, not {argument}")
        if argument != "-netdev":
            continue
        kind, _, rest = (argv[index + 1] if index + 1 < len(argv) else "").partition(
            ","
        )
        if kind == "user":
            continue
        if kind != "tap":
            raise ValueError(f"a guest's network backend is a TAP, not {kind!r}")
        pairs = [option.partition("=")[::2] for option in rest.split(",")]
        options = dict(pairs)
        if len(options) != len(pairs) or not set(options) <= _TAP_OPTIONS:
            raise ValueError(f"unexpected options on a guest's TAP: {rest}")
        if any(options.get(key) != value for key, value in TAP_FORM.items()):
            raise ValueError(
                "a guest's TAP needs "
                + ",".join(f"{key}={value}" for key, value in TAP_FORM.items())
            )
        if not options.get("ifname"):
            raise ValueError("a guest's TAP needs its name")
        taps.append(options["ifname"])
    if len(taps) > 1:
        raise ValueError("a guest has one TAP")
    return taps[0] if taps else None


def tap_holders(ifname: str, proc: str = "/proc") -> list[int]:
    """The processes that hold a queue of this TAP open."""
    holders = set()
    for path in glob.glob(f"{proc}/[0-9]*/fdinfo/*"):
        try:
            lines = Path(path).read_text().splitlines()
        except (OSError, UnicodeDecodeError):
            continue  # the process or the descriptor is gone
        if any(line.split() == ["iff:", ifname] for line in lines):
            holders.add(int(Path(path).parts[-3]))
    return sorted(holders)


def require_free_tap(
    ifname: str, proc: str = "/proc", sysfs: str = "/sys/class/net"
) -> None:
    """Refuse a TAP that another process still holds, because the first queue decides its form, and one
    that is not root's: the kernel lets every user attach to a TAP without an owner."""
    try:
        owner = Path(f"{sysfs}/{ifname}/owner").read_text().strip()
    except OSError as exc:
        raise ValueError(f"TAP {ifname} cannot be read: {exc}") from exc
    if owner != "0":
        raise ValueError(f"TAP {ifname} does not belong to root (owner {owner})")
    holders = tap_holders(ifname, proc)
    if holders:
        raise ValueError(
            f"TAP {ifname} is still held by process {', '.join(map(str, holders))}"
        )


def tap_is_plain(ifname: str, sysfs: str = "/sys/class/net") -> bool:
    """Whether the kernel's own state says that this TAP carries no virtio-net header."""
    try:
        flags = int(Path(f"{sysfs}/{ifname}/tun_flags").read_text().strip(), 16)
    except (OSError, ValueError):
        return False
    return not flags & IFF_VNET_HDR


def guest_user_args(guest_cid: int, *, quotes: bool = False) -> list[str]:
    """``-run-with user=``: QEMU gives root up once its disks, TAP, sockets, log and devices are open.

    A numeric user of its own per running guest, so one guest's QEMU has no rights over another's. The
    group is the guest's own too, except for a guest that asks the quote service (``guest_group``).
    """
    return [
        "-run-with",
        f"user={guest_user(guest_cid)}:{guest_group(guest_cid, quotes)}",
    ]


# QEMU installs its seccomp filter before it forks for -daemonize and before it gives root up, so
# -sandbox cannot take spawn=deny or elevateprivileges=deny. This keeps a set-user-ID program from
# giving the process back what it gave up.
NO_NEW_PRIVILEGES = ["setpriv", "--no-new-privs"]

# The host's services keep their socket files in /run, and many answer every user. QEMU starts in a
# mount namespace of its own in which /run holds only the guests' folder and the quote service's,
# and while a measurement capture is made its root-only folder with the volumes mounted in it.
# (-n: mount keeps notes of its own in /run/mount, which this view doesn't have.)
# No "${" and no "$$" in it: systemd-run replaces both in the arguments of a scope before the shell sees them.
PRIVATE_RUN_FOLDERS = ("chutes", "tdx-qgs")
_PRIVATE_RUN_SCRIPT = f"""set -e
view=$(mktemp -d /run/chutes/.view.XXXXXX)
mount -n -t tmpfs -o mode=0755,size=64k,nosuid,nodev,noexec view "$view"
for folder in {" ".join(PRIVATE_RUN_FOLDERS)}; do
  [ -d "/run/$folder" ] || continue
  mkdir "$view/$folder"
  mount -n --bind "/run/$folder" "$view/$folder"
done
if [ -d /run/chutes-capture ]; then
  mkdir "$view/chutes-capture"
  mount -n --rbind /run/chutes-capture "$view/chutes-capture"
fi
mount -n --move "$view" /run
rmdir "/run/chutes/$(basename "$view")"
exec "$@"
"""
PRIVATE_RUN = [
    "unshare",
    "--mount",
    "--propagation",
    "private",
    "--",
    "/bin/sh",
    "-c",
    _PRIVATE_RUN_SCRIPT,
    "guest",
]


# Where any user may leave files.
SHARED_FOLDERS = (
    "/tmp",
    "/var/tmp",
    "/dev/shm",
    "/run/lock",
    "/var/crash",
)  # nosec B108


# include/linux/sched.h: the kernel sets it on a thread that is on its way out. No program can.
_PF_EXITING = 0x00000004


def has_ended(pid: int, proc: str = "/proc") -> bool:
    """Whether no thread of this process runs its program any more. The process itself can stay for
    minutes after that, while the kernel takes a TDX guest's memory back."""
    seen = False
    for path in glob.glob(f"{proc}/{pid}/task/[0-9]*/stat"):
        try:
            flags = int(Path(path).read_text().rpartition(")")[2].split()[6])
        except (FileNotFoundError, ProcessLookupError):
            continue  # this thread is gone
        except (OSError, ValueError, IndexError):
            return False
        if not flags & _PF_EXITING:
            return False
        seen = True
    return seen or not os.path.isdir(f"{proc}/{pid}")


def processes_of(user: int, proc: str = "/proc") -> list[int]:
    """The processes that have this user in any of their user IDs and still run a program."""
    found = []
    for path in glob.glob(f"{proc}/[0-9]*/status"):
        try:
            lines = Path(path).read_text().splitlines()
        except OSError:
            continue  # it ended
        if any(line.startswith("Uid:") and str(user) in line.split() for line in lines):
            pid = int(Path(path).parts[-2])
            if not has_ended(pid, proc):
                found.append(pid)
    return sorted(found)


def require_unused_user(
    guest_cid: int, proc: str = "/proc", folders: tuple[str, ...] = SHARED_FOLDERS
) -> None:
    """A guest's number is used again only when nothing of its last guest is left: refuse while a
    process has it, then remove what that guest's QEMU may have left where any user can write.
    """
    user = guest_user(guest_cid)
    if alive := processes_of(user, proc):
        raise ValueError(f"user {user} still has process {', '.join(map(str, alive))}")
    for folder in folders:
        try:
            entries = list(os.scandir(folder))
        except FileNotFoundError:
            continue
        for entry in entries:
            if entry.stat(follow_symlinks=False).st_uid != user:
                continue
            if entry.is_dir(follow_symlinks=False):
                shutil.rmtree(entry.path)
            else:
                os.unlink(entry.path)


# include/linux/sched.h: a thread that the kernel itself put into the process (KVM's huge-page
# recovery). It never runs the program's code, and keeps whatever user its creator had at that moment.
# No program can set the flag.
_PF_USER_WORKER = 0x00004000


def _wrong_in(status: str, user: str, group: str) -> str | None:
    """The first line of a thread's status that is not a confined guest's."""
    fields = {
        name: value.split()
        for name, _, value in (line.partition(":") for line in status.splitlines())
    }
    expected = {
        "Uid": [user] * 4,
        "Gid": [group] * 4,
        "CapInh": ["0" * 16],
        "CapPrm": ["0" * 16],
        "CapEff": ["0" * 16],
        "CapAmb": ["0" * 16],
        "NoNewPrivs": ["1"],
        "Seccomp": ["2"],
    }
    for name, value in expected.items():
        if fields.get(name) != value:
            return f"{name} {' '.join(fields.get(name, ['missing']))}"
    # QEMU's own filter and the launch's (limits.py).
    filters = " ".join(fields.get("Seccomp_filters", ["missing"]))
    if not filters.isdigit() or int(filters) < 2:
        return f"Seccomp_filters {filters}"
    if not set(fields.get("Groups", ["missing"])) <= {group}:
        return f"Groups {' '.join(fields.get('Groups', ['missing']))}"
    return None


def unconfined_thread(
    pid: int, guest_cid: int, proc: str = "/proc", *, quotes: bool = False
) -> str | None:
    """What is not as launched in any thread of a guest's QEMU, or None.

    Every thread has to have the guest's user and group, no other group, no capability, no way to new
    privileges and both seccomp filters: the kernel keeps all of that per thread.
    """
    user, group = str(guest_user(guest_cid)), str(guest_group(guest_cid, quotes))
    seen = 0
    for path in sorted(glob.glob(f"{proc}/{pid}/task/[0-9]*")):
        try:
            flags = int(Path(f"{path}/stat").read_text().rpartition(")")[2].split()[6])
            status = Path(f"{path}/status").read_text()
        except (FileNotFoundError, ProcessLookupError):
            continue  # the thread ended
        except (OSError, ValueError, IndexError) as exc:
            return f"thread {Path(path).name} cannot be read ({exc})"
        if flags & _PF_USER_WORKER:
            continue
        seen += 1
        if wrong := _wrong_in(status, user, group):
            return f"thread {Path(path).name} has {wrong}"
    return None if seen else "it has no thread"


def read_pid(pidfile: str) -> int:
    pid = int(Path(pidfile).read_text().strip())
    if pid <= 0 or not os.path.isdir(f"/proc/{pid}"):
        raise ValueError(f"{pidfile} names no running process")
    return pid
