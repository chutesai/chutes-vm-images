"""What the host refuses a guest's QEMU from outside: memory, tasks, device files and system calls.

``isolation.py`` gives QEMU a user of its own; this module bounds what that user can still ask the
kernel for. Everything is read from the finished QEMU command, so no launch path can differ from it.
Nothing here is measured.
"""

import ctypes
import json
import os
import resource
import struct
import subprocess
from pathlib import Path

from chutes.guest.isolation import _GUEST_USERS, GUEST_USER_BASE
from chutes.guest.tdx_profiles import parse_memory_mib

# Beyond its guest's memory a QEMU needs memory of its own and the kernel's tables for that guest
# (second-level and IOMMU page tables), and these grow with the guest: a 32nd part of it on top.
MEMORY_RESERVE_MIB = 8192
_MEMORY_RESERVE_PART = 32
# Beside one thread per vCPU: QEMU's own, its file workers (at most 64 per event loop) and the
# threads that the kernel adds.
TASK_RESERVE = 256


def _value(argv: list[str], option: str) -> str:
    positions = [index for index, item in enumerate(argv[:-1]) if item == option]
    if len(positions) != 1:
        raise ValueError(f"the QEMU command has {len(positions)} {option} options")
    return argv[positions[0] + 1]


def memory_limit_mib(guest_memory_mib: int) -> int:
    return (
        guest_memory_mib + guest_memory_mib // _MEMORY_RESERVE_PART + MEMORY_RESERVE_MIB
    )


def expected_limits(memory_mib: int, vcpus: int) -> dict[str, int]:
    """The two numbers of a guest's unit, by the names that the kernel gives them."""
    return {
        "memory.max": memory_limit_mib(memory_mib) * 1024 * 1024,
        "pids.max": vcpus + TASK_RESERVE,
    }


def limits_of(argv: list[str]) -> dict[str, int]:
    vcpus = int(_value(argv, "-smp").split(",")[0].removeprefix("cpus="))
    return expected_limits(parse_memory_mib(_value(argv, "-m")), vcpus)


def limit_locked_memory(argv: list[str]) -> None:
    """For a guest with passed-through devices: its memory is pinned while it runs, too.

    Without root the kernel counts those pages against RLIMIT_MEMLOCK, per user (iommufd,
    ``incr_user_locked_vm``), and only the guest's own memory is ever mapped for its devices.
    ``systemd-run --scope`` and QEMU inherit the limit.
    """
    limit = limits_of(argv)["memory.max"]
    resource.setrlimit(resource.RLIMIT_MEMLOCK, (limit, limit))


def device_files(argv: list[str], devices: str = "/sys/bus/pci/devices") -> list[str]:
    """The device files that this QEMU command opens, and no other ones."""
    files = ["/dev/kvm"]
    functions = []
    for index, option in enumerate(argv[:-1]):
        value = argv[index + 1]
        if option == "-netdev" and value.startswith("tap,"):
            files.append("/dev/net/tun")
        elif option == "-device" and value.startswith("vfio-pci"):
            fields = dict(item.partition("=")[::2] for item in value.split(","))
            functions.append(fields["host"])
        elif option == "-object" and "sev-snp-guest" in value:
            files.append("/dev/sev")
        elif option == "-object" and value.startswith("iommufd,"):
            files.append("/dev/iommu")
    for function in functions:
        names = [path.name for path in Path(devices, function, "vfio-dev").glob("*")]
        if len(names) != 1:
            raise ValueError(f"{function} has {len(names)} VFIO device files")
        files.append(f"/dev/vfio/devices/{names[0]}")
    return files


def cgroup_properties(
    argv: list[str], devices: str = "/sys/bus/pci/devices"
) -> list[str]:
    """The systemd properties of the unit in which this QEMU command runs."""
    limits = limits_of(argv)
    return [
        f"MemoryMax={limits['memory.max']}",
        f"TasksMax={limits['pids.max']}",
        "DevicePolicy=closed",
        *(f"DeviceAllow={path} rw" for path in device_files(argv, devices)),
    ]


# include/uapi/linux/bpf.h
_BPF_CALL, _BPF_PROG_QUERY, _BPF_CGROUP_DEVICE = 321, 16, 6


class _Query(ctypes.Structure):
    _fields_ = [
        ("target", ctypes.c_uint32),
        ("attach_type", ctypes.c_uint32),
        ("query_flags", ctypes.c_uint32),
        ("attach_flags", ctypes.c_uint32),
        ("programs", ctypes.c_uint64),
        ("count", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32 * 11),
    ]


def device_filters(folder: str) -> int:
    """How many device filters the kernel has on a cgroup. systemd attaches a unit's
    ``DeviceAllow`` list as one, and only writes a warning when it can't."""
    libc = ctypes.CDLL(None, use_errno=True)
    opened = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        query = _Query(target=opened, attach_type=_BPF_CGROUP_DEVICE)
        if libc.syscall(
            _BPF_CALL, _BPF_PROG_QUERY, ctypes.byref(query), ctypes.sizeof(query)
        ):
            raise OSError(ctypes.get_errno(), "the device filter cannot be read")
        return query.count
    finally:
        os.close(opened)


def missing_limits(
    pid: int,
    expected: dict[str, int],
    proc: str = "/proc",
    cgroups: str = "/sys/fs/cgroup",
) -> str | None:
    """Which of its unit's limits a running QEMU doesn't have, or None. The numbers have to be the
    expected ones: systemd gives a unit without a task limit one of its own."""
    try:
        lines = Path(f"{proc}/{pid}/cgroup").read_text().splitlines()
        unit = next(line[3:] for line in lines if line.startswith("0::"))
        for name, value in expected.items():
            found = Path(f"{cgroups}{unit}/{name}").read_text().strip()
            if found != str(value):
                return f"{name} is {found} instead of {value}"
        if not device_filters(f"{cgroups}{unit}"):
            return "the device list is not in force"
    except (OSError, StopIteration) as exc:
        return f"its limits cannot be read ({exc!r})"
    return None


# The version of what the look after a start demands (``isolation.unconfined_thread``). It goes into the
# record: an agent whose rules demand something else can't conclude from a passed check that a guest has
# lost a limit since. Raise it with every change of those rules; a test holds the two together.
RULES = 1
RECORDS = "/run/chutes/tds"
_BOOT_ID = "/proc/sys/kernel/random/boot_id"


def _start_time(pid: int, proc: str = "/proc") -> int:
    return int(Path(f"{proc}/{pid}/stat").read_text().rpartition(")")[2].split()[19])


def record_check(instance_id: str, pid: int, expected: dict[str, int]) -> None:
    """That this process passed the look after its start. The folder and the file are root's, so a
    later look can tell a guest that lost a limit from one that nobody has looked at."""
    document = {
        "boot": Path(_BOOT_ID).read_text().strip(),
        "pid": pid,
        "start_time": _start_time(pid),
        "rules": RULES,
        "limits": expected,
    }
    path = f"{RECORDS}/tdx-td-{instance_id}.checked"
    part = f"{path}.part"
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW
    with os.fdopen(os.open(part, flags, 0o600), "w") as file:
        json.dump(document, file)
    os.replace(part, path)


def read_check(instance_id: str) -> dict | None:
    """The record of this boot, or None."""
    try:
        document = json.loads(
            Path(f"{RECORDS}/tdx-td-{instance_id}.checked").read_text()
        )
    except (FileNotFoundError, ValueError):
        return None
    boot = Path(_BOOT_ID).read_text().strip()
    return document if document.get("boot") == boot else None


def require_device_policy(done: str = f"{RECORDS}/.device-policy-works") -> None:
    """Once per boot, before the first guest: a unit with a closed list can't open what isn't in it,
    and can open what is."""
    if os.path.exists(done):
        return
    for allowed in (False, True):
        unit = ["--property=DevicePolicy=closed"]
        if allowed:
            unit.append("--property=DeviceAllow=/dev/kvm rw")
        opened = subprocess.run(
            ["systemd-run", "--scope", "--quiet", "--collect", *unit, "--"]
            + ["/bin/sh", "-c", "exec 3<>/dev/kvm"],
            capture_output=True,
            timeout=60,
        )
        if (opened.returncode == 0) is not allowed:
            raise ValueError(
                "a unit on this host cannot open the device files of its list"
                if allowed
                else "this host does not enforce a unit's device list"
            )
    Path(done).touch(mode=0o600)


def require_quote_folder(argv: list[str]) -> None:
    """A TDX guest that starts before the quote service has its folder never gets a quote: QEMU's view
    of /run is made at its start."""
    for value in argv:
        if value.startswith("{") and '"quote-generation-socket"' in value:
            path = json.loads(value)["quote-generation-socket"].get("path", "")
            if not os.path.isdir(os.path.dirname(path)):
                raise ValueError(f"the quote service has no folder for {path!r}")


# x86-64 numbers. QEMU speaks to the host over socket files only, so there is no other address family
# and no io_uring, which has socket calls of its own; QEMU
# falls back to epoll by itself. The queues and segments of System V and POSIX would outlive it.
_SOCKET = 41
_REFUSED_CALLS = {
    "io_uring_setup": 425,
    "shmget": 29,
    "semget": 64,
    "msgget": 68,
    "mq_open": 240,
}
REFUSED_CALLS = tuple(_REFUSED_CALLS)
_AF_UNIX = 1
_EPERM, _EAFNOSUPPORT = 1, 97
_AUDIT_ARCH_X86_64 = 0xC000003E
_X32 = 0x40000000
_ALLOW, _ERRNO, _KILL_PROCESS = 0x7FFF0000, 0x00050000, 0x80000000
_LOAD, _EQUAL, _AT_LEAST, _RETURN = 0x20, 0x15, 0x35, 0x06
_PR_SET_SECCOMP, _SECCOMP_MODE_FILTER = 22, 2


def _call_filter() -> bytes:
    """The filter as ``struct sock_filter`` records. ``struct seccomp_data``: the call's number at 0,
    the architecture at 4, the first argument's lower half at 16."""
    refused = list(_REFUSED_CALLS.values())
    program = [
        (_LOAD, 0, 0, 4),
        (_EQUAL, 1, 0, _AUDIT_ARCH_X86_64),
        (_RETURN, 0, 0, _KILL_PROCESS),
        (_LOAD, 0, 0, 0),
        (_AT_LEAST, 0, 1, _X32),
        (_RETURN, 0, 0, _KILL_PROCESS),
        # A refused call jumps over the rest of the list and the three socket steps' "allow".
        *(
            (_EQUAL, len(refused) - position + 4, 0, number)
            for position, number in enumerate(refused)
        ),
        (_EQUAL, 1, 0, _SOCKET),
        (_RETURN, 0, 0, _ALLOW),
        (_LOAD, 0, 0, 16),
        (_EQUAL, 2, 0, _AF_UNIX),
        (_RETURN, 0, 0, _ERRNO | _EAFNOSUPPORT),
        (_RETURN, 0, 0, _ERRNO | _EPERM),
        (_RETURN, 0, 0, _ALLOW),
    ]
    return b"".join(struct.pack("=HBBI", *step) for step in program)


class _Program(ctypes.Structure):
    _fields_ = [("length", ctypes.c_ushort), ("steps", ctypes.c_char_p)]


def limit_calls() -> None:
    """In the child, before it becomes the launch command: every program from there on has the filter,
    and none can take it off again. QEMU adds its own (``-sandbox``)."""
    steps = _call_filter()
    program = _Program(len(steps) // 8, steps)
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(_PR_SET_SECCOMP, _SECCOMP_MODE_FILTER, ctypes.byref(program), 0, 0):
        raise OSError(ctypes.get_errno(), "the system call filter was refused")


def require_closed_host(
    namespaces: str = "/proc/sys/user/max_user_namespaces", nft: str = "/usr/sbin/nft"
) -> None:
    """Refuse a start on a host that doesn't keep the guests' users off the network and out of user
    namespaces. Both come with the host image, before the host agent."""
    if Path(namespaces).read_text().strip() != "0":
        raise ValueError("this host allows user namespaces")
    listing = subprocess.run(
        [nft, "-j", "list", "chain", "inet", "chutes_l0_guest_users", "output"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if listing.returncode != 0:
        raise ValueError(
            f"this host has no packet rule for its guests' users: {listing.stderr.strip()}"
        )
    entries = json.loads(listing.stdout)["nftables"]
    chains = [entry["chain"] for entry in entries if "chain" in entry]
    rules = [entry["rule"]["expr"] for entry in entries if "rule" in entry]
    users = {
        "match": {
            "op": "==",
            "left": {"meta": {"key": "skuid"}},
            "right": {"range": [GUEST_USER_BASE, GUEST_USER_BASE + _GUEST_USERS - 1]},
        }
    }
    if (
        [chain.get("hook") for chain in chains] != ["output"]
        or not rules
        or users not in rules[0]
        or {"drop": None} not in rules[0]
    ):
        raise ValueError("this host's packet rule for its guests' users is another one")
