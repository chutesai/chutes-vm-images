"""What the host refuses a guest's QEMU from outside (chutes.guest.limits)."""

import hashlib
import inspect
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest
from chutes.guest import isolation, limits

SCRIPTS = Path(limits.__file__).parents[2]


def command(*more, memory="32G", smp="16,sockets=1,cores=16,threads=1"):
    return ["qemu-system-x86_64", "-m", memory, "-smp", smp, *more]


def test_the_memory_limit_leaves_room_that_grows_with_the_guest():
    # The sizes of one H200 and of eight on one host.
    assert limits.memory_limit_mib(229376) == 229376 + 7168 + 8192
    assert limits.memory_limit_mib(1835008) == 1835008 + 57344 + 8192


def test_a_guest_locks_no_more_than_its_unit_may_use(monkeypatch):
    calls = []
    monkeypatch.setattr(limits.resource, "setrlimit", lambda *a: calls.append(a))
    limits.limit_locked_memory(command(memory="114688M"))
    size = (114688 + 3584 + 8192) * 1024 * 1024
    assert calls == [(limits.resource.RLIMIT_MEMLOCK, (size, size))]


@pytest.fixture
def functions(tmp_path):
    """Two passed-through PCI functions as sysfs shows them."""
    for address, name in ("0000:18:00.0", "vfio3"), ("0000:2a:00.0", "vfio11"):
        (tmp_path / address / "vfio-dev" / name).mkdir(parents=True)
    return str(tmp_path)


def test_a_guest_opens_the_device_files_of_its_own_command_only(functions):
    tap = ["-netdev", isolation.tap_netdev("vmtap7", 4)]
    assert limits.device_files(command()) == ["/dev/kvm"]
    assert limits.device_files(command(*tap)) == ["/dev/kvm", "/dev/net/tun"]
    snp = ["-object", "sev-snp-guest,id=sev0,cbitpos=51", *tap]
    assert limits.device_files(command(*snp)) == [
        "/dev/kvm",
        "/dev/sev",
        "/dev/net/tun",
    ]
    gpus = [
        "-object", "iommufd,id=iommufd0", *tap,
        "-device", "vfio-pci,host=0000:18:00.0,bus=rp1,addr=0x0,iommufd=iommufd0",
        "-device", "vfio-pci,host=0000:2a:00.0,bus=rp2,addr=0x0,iommufd=iommufd0",
    ]  # fmt: skip
    assert limits.device_files(command(*gpus), functions) == [
        "/dev/kvm", "/dev/iommu", "/dev/net/tun",
        "/dev/vfio/devices/vfio3", "/dev/vfio/devices/vfio11",
    ]  # fmt: skip


def test_a_function_without_its_device_file_stops_the_start(functions):
    missing = ["-device", "vfio-pci,host=0000:3b:00.0,bus=rp1,iommufd=iommufd0"]
    with pytest.raises(ValueError, match="0000:3b:00.0 has 0 VFIO device files"):
        limits.device_files(command(*missing), functions)


def test_the_unit_has_every_limit():
    assert limits.cgroup_properties(command()) == [
        f"MemoryMax={41984 * 1024 * 1024}",
        "TasksMax=272",
        "DevicePolicy=closed",
        "DeviceAllow=/dev/kvm rw",
    ]
    with pytest.raises(ValueError, match="2 -m options"):
        limits.cgroup_properties(command("-m", "1G"))


@pytest.mark.parametrize("missing", ["memory.max", "pids.max"])
def test_a_limit_that_the_unit_lacks_is_found(tmp_path, monkeypatch, missing):
    filters = {"count": 1}
    monkeypatch.setattr(limits, "device_filters", lambda folder: filters["count"])
    unit = "chutes-tds.slice/chutes-td-x-0a1b2c3d.scope"
    expected = limits.expected_limits(32768, 16)
    look = lambda: limits.missing_limits(7, expected, str(tmp_path), str(tmp_path))
    (tmp_path / "7").mkdir()
    (tmp_path / "7/cgroup").write_text(f"0::/{unit}\n")
    assert "cannot be read" in look()
    (tmp_path / unit).mkdir(parents=True)
    for name, value in expected.items():
        (tmp_path / unit / name).write_text(f"{value}\n")
    assert look() is None
    filters["count"] = 0  # systemd's warning that it goes on without the list
    assert look() == "the device list is not in force"
    filters["count"] = 1
    # Without a limit of ours the kernel says "max", or the number that systemd gives every unit.
    for other in ("max", "75775"):
        (tmp_path / unit / missing).write_text(f"{other}\n")
        assert look() == f"{missing} is {other} instead of {expected[missing]}"


def test_the_record_names_boot_process_and_start(tmp_path, monkeypatch):
    monkeypatch.setattr(limits, "RECORDS", str(tmp_path))
    expected = limits.expected_limits(32768, 16)
    assert limits.read_check("x") is None
    limits.record_check("x", os.getpid(), expected)
    record = limits.read_check("x")
    assert (record["pid"], record["limits"]) == (os.getpid(), expected)
    assert record["rules"] == limits.RULES
    assert record["start_time"] == limits._start_time(os.getpid())
    path = tmp_path / "tdx-td-x.checked"
    assert path.stat().st_mode & 0o777 == 0o600
    path.write_text(json.dumps({**record, "boot": "another"}))
    assert limits.read_check("x") is None
    path.write_text("{")
    assert limits.read_check("x") is None


def test_changed_rules_have_a_new_version():
    """A record of a passed check counts only under the same rules.
    When this fails: raise ``limits.RULES`` and add the new pair here; the old pairs stay.
    """
    rules = "".join(
        inspect.getsource(part)
        for part in (
            isolation.guest_user,
            isolation.guest_group,
            isolation._wrong_in,
            isolation.unconfined_thread,
        )
    )
    known = {
        1: "d82b1ca8b9924dd3e7b56a85700d317c93f45c5bee486e84499ba8c075065268",
    }
    assert known[limits.RULES] == hashlib.sha256(rules.encode()).hexdigest()


@pytest.mark.parametrize(
    "opens,why",
    [
        ({False: False, True: True}, None),
        ({False: True, True: True}, "does not enforce"),
        ({False: False, True: False}, "cannot open the device files"),
    ],
)
def test_the_device_policy_is_tried_once_per_boot(monkeypatch, tmp_path, opens, why):
    asked, done = [], tmp_path / "done"

    def run(argv, **_):
        assert argv[:2] == ["systemd-run", "--scope"]
        assert "--property=DevicePolicy=closed" in argv
        allowed = "--property=DeviceAllow=/dev/kvm rw" in argv
        asked.append(allowed)
        return SimpleNamespace(returncode=0 if opens[allowed] else 2)

    monkeypatch.setattr(limits.subprocess, "run", run)
    if why:
        with pytest.raises(ValueError, match=why):
            limits.require_device_policy(str(done))
        assert not done.exists()
        return
    limits.require_device_policy(str(done))
    limits.require_device_policy(str(done))
    assert asked == [False, True]


def test_no_tdx_guest_starts_without_the_quote_services_folder(tmp_path):
    socket = tmp_path / "tdx-qgs/qgs.socket"
    quotes = {"type": "unix", "path": str(socket)}
    argv = command("-object", json.dumps({"qom-type": "tdx-guest", "id": "tdx", "quote-generation-socket": quotes}))  # fmt: skip
    with pytest.raises(ValueError, match="has no folder"):
        limits.require_quote_folder(argv)
    socket.parent.mkdir()
    limits.require_quote_folder(argv)
    limits.require_quote_folder(command("-object", "sev-snp-guest,id=sev0"))


def test_the_kernel_is_asked_for_the_device_filter(tmp_path):
    """Without root the kernel refuses the question, and that is no "yes"."""
    assert limits.ctypes.sizeof(limits._Query) == 72
    if os.geteuid() != 0:
        with pytest.raises(OSError):
            limits.device_filters("/sys/fs/cgroup")
    with pytest.raises(OSError):
        limits.device_filters(str(tmp_path))


CALLS = textwrap.dedent(
    """
    import ctypes, errno, json, os, socket, sys
    from chutes.guest import limits
    libc = ctypes.CDLL(None, use_errno=True)
    libc.prctl(38, 1, 0, 0, 0)  # PR_SET_NO_NEW_PRIVS: so any user may set a filter
    if sys.argv[1] == "limited":
        limits.limit_calls()
    def opened(family):
        try:
            socket.socket(family, socket.SOCK_STREAM).close(); return "opens"
        except OSError as exc:
            return errno.errorcode[exc.errno]
    def called(number, *arguments):
        ctypes.set_errno(0)
        return "goes" if libc.syscall(number, *arguments) >= 0 else errno.errorcode[ctypes.get_errno()]
    found = {name: opened(getattr(socket, name)) for name in ("AF_UNIX", "AF_INET", "AF_INET6", "AF_VSOCK", "AF_NETLINK")}
    left, right = socket.socketpair(); left.send(b"x"); found["a pair"] = right.recv(1).decode()
    # Arguments that the kernel itself refuses in another way: nothing is created.
    found |= {name: called(limits._REFUSED_CALLS[name], *([0] * 6)) for name in limits.REFUSED_CALLS}
    found["others"] = os.getppid() > 0 and open("/dev/null").close() is None
    print(json.dumps(found))
    """
)


def calls(kind, tmp_path):
    script = tmp_path / "calls.py"
    script.write_text(CALLS)
    done = subprocess.run(
        [sys.executable, str(script), kind], capture_output=True, text=True, timeout=60,
        env={**os.environ, "PYTHONPATH": str(SCRIPTS)},
    )  # fmt: skip
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout)


def test_the_filter_leaves_socket_files_and_nothing_else_to_talk_through(tmp_path):
    found = calls("limited", tmp_path)
    assert found == {
        "AF_UNIX": "opens",
        **dict.fromkeys(("AF_INET", "AF_INET6", "AF_VSOCK", "AF_NETLINK"), "EAFNOSUPPORT"),
        "a pair": "x",
        **dict.fromkeys(limits.REFUSED_CALLS, "EPERM"),
        "others": True,
    }  # fmt: skip
    free = calls("free", tmp_path)
    assert free["AF_INET"] == "opens" and free["mq_open"] != "EPERM"


def listing(monkeypatch, tmp_path, *entries, namespaces="0", returncode=0):
    (tmp_path / "namespaces").write_text(namespaces + "\n")
    monkeypatch.setattr(
        limits.subprocess,
        "run",
        lambda *a, **k: SimpleNamespace(
            returncode=returncode,
            stdout=json.dumps({"nftables": list(entries)}),
            stderr="No such file or directory",
        ),
    )
    limits.require_closed_host(str(tmp_path / "namespaces"))


CHAIN = {
    "chain": {"name": "output", "hook": "output", "prio": -310, "policy": "accept"}
}


def rule(last=2013265919, verdict="drop"):
    users = {
        "match": {
            "op": "==",
            "left": {"meta": {"key": "skuid"}},
            "right": {"range": [1879048192, last]},
        }
    }
    return {
        "rule": {
            "expr": [users, {"counter": {"packets": 0, "bytes": 0}}, {verdict: None}]
        }
    }


def test_a_start_needs_the_packet_rule_and_no_user_namespaces(monkeypatch, tmp_path):
    listing(monkeypatch, tmp_path, CHAIN, rule())
    with pytest.raises(ValueError, match="allows user namespaces"):
        listing(monkeypatch, tmp_path, CHAIN, rule(), namespaces="1024")
    with pytest.raises(ValueError, match="no packet rule .* No such file"):
        listing(monkeypatch, tmp_path, returncode=1)
    accept = {"rule": {"expr": [{"accept": None}]}}
    for entries in (
        (CHAIN,),
        (rule(),),
        (CHAIN, rule(last=1879048193)),
        (CHAIN, rule(verdict="accept")),
        (CHAIN, accept, rule()),
        ({"chain": {**CHAIN["chain"], "hook": "input"}}, rule()),
    ):
        with pytest.raises(ValueError, match="another one"):
            listing(monkeypatch, tmp_path, *entries)
