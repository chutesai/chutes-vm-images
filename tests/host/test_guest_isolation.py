"""Every guest kind's QEMU gets the one TAP form and its own user, and a start that differs is refused.

The last test runs a real QEMU on a real TAP in a throwaway network namespace: as root, or without it in
a user namespace. Giving root up needs a second user there (root, or ``newuidmap``); without one that part
is left out. It is skipped when a prerequisite is missing; with ``CHUTES_REQUIRE_NETNS_TESTS=1`` both a
skip and the missing part fail instead.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest
from chutes.guest import __main__ as guest_main
from chutes.guest import gpu_launch, isolation, qemu

SCRIPTS = Path(isolation.__file__).resolve().parents[2]
FORM = "vhost=off,vnet_hdr=off"
CID = 17
USER = str(1879048192 + CID)
QEMU = os.environ.get("CHUTES_TEST_QEMU") or shutil.which("qemu-system-x86_64")
REQUIRE = os.environ.get("CHUTES_REQUIRE_NETNS_TESTS") == "1"

BASE = dict(
    mem="16384M",
    process_name="chutes-td-x",
    cpu_args="host",
    firmware="/fw/OVMF.fd",
    img_path="/img/root.qcow2",
    pidfile="/run/chutes/tds/tdx-td-x.pid",
    logfile="/run/chutes/tds/tdx-guest-td-x.log",
    readonly_root=True,
    kernel="/img/root.vmlinuz",
    initrd="/img/root.initrd",
    append="root=/dev/mapper/verity-root",
    guest_cid=CID,
)
BUILDERS = {
    "tdx": lambda **kwargs: qemu.build_base_cmd(
        smp_topology="4,sockets=1,cores=4,threads=1", **{**BASE, **kwargs}
    ),
    "sev-snp": lambda **kwargs: qemu.build_base_cmd_snp(vcpus=4, **{**BASE, **kwargs}),
}


def value_after(argv, option):
    assert argv.count(option) == 1, option
    return argv[argv.index(option) + 1]


def gpu_argv(foreground=False):
    sections = {
        "accel": "kvm", "memory": "1G", "smp": "1", "cpu": "host", "objects": [], "numa": [],
        "machine": "q35", "globals": [], "smbios": [], "serial": "null", "drives": [],
        "netdevs": [isolation.tap_netdev("vmtap7", 4)], "devices": [], "fw_cfg": [],
        "gpu_device_offset": 0,
    }  # fmt: skip
    return gpu_launch._assemble_live_gpu_argv(
        qemu_binary="qemu",
        sections=sections,
        paths=gpu_launch.GpuLaunchPaths(
            image="i",
            config="c",
            scratch="s",
            gpu_infra=None,
            kernel="k",
            initrd="r",
            cmdline="x",
            firmware="f",
        ),  # fmt: skip
        identity=gpu_launch.GpuLaunchIdentity(
            process_name="n",
            pidfile="/p",
            logfile="/l",
            guest_cid=CID,
            mac="m",
            tap="vmtap7",
        ),
        foreground=foreground,
    )


# --- the form ---------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", BUILDERS)
def test_a_cpu_guest_has_the_form_and_its_own_user(kind):
    argv = BUILDERS[kind](foreground=False)
    qemu.build_network(argv, network_type="tap", net_iface="vmtap7", ssh_port=0)
    assert value_after(argv, "-netdev") == (
        f"tap,id=n0,ifname=vmtap7,script=no,downscript=no,{FORM},queues=4"
    )
    assert isolation.tap_of(argv) == "vmtap7"
    assert value_after(argv, "-run-with") == f"user={USER}:{USER}"


def test_a_gpu_guest_has_the_form_and_its_own_user():
    argv = gpu_argv()
    assert FORM in value_after(argv, "-netdev") and isolation.tap_of(argv) == "vmtap7"
    assert value_after(argv, "-run-with") == f"user={USER}:{USER}"


def test_a_guest_in_the_foreground_keeps_the_callers_user():
    assert "-run-with" not in gpu_argv(foreground=True)
    for builder in BUILDERS.values():
        assert "-run-with" not in builder(foreground=True)


@pytest.mark.parametrize("foreground", [False, True])
def test_no_guest_reads_the_hosts_own_configuration_file(foreground):
    """Without this option QEMU takes devices from /etc/qemu/qemu.conf, which the command doesn't show."""
    for builder in (*BUILDERS.values(), gpu_argv):
        assert "-no-user-config" in builder(foreground=foreground)


def test_no_launch_code_writes_a_network_backend_of_its_own():
    """A new launch path has to use ``tap_netdev``; the only other backends are the predictor's
    ``hubport`` and the foreground's ``user``."""
    for path in SCRIPTS.rglob("*.py"):
        if path.name == "isolation.py":
            continue
        text = path.read_text()
        assert not re.search(r"vhost=|vnet_hdr|[\"']tap,[^\"']", text), path


REFUSED = {
    "vhost on": "tap,id=n0,ifname=t,script=no,downscript=no,vhost=on,queues=4",
    "today's default": "tap,id=n0,ifname=t,script=no,downscript=no,queues=4",
    "header left on": "tap,id=n0,ifname=t,vhost=off,queues=4",
    "header on": "tap,id=n0,ifname=t,vhost=off,vnet_hdr=on",
    "vhost left out": "tap,id=n0,ifname=t,vnet_hdr=off",
    "only the header off": "tap,id=n0,ifname=t,vhost=on,vnet_hdr=off",
    "set twice": "tap,id=n0,ifname=t,vhost=off,vnet_hdr=off,vhost=on",
    "vhost forced": "tap,id=n0,ifname=t,vhost=off,vnet_hdr=off,vhostforce=on",
    "a descriptor": "tap,id=n0,fd=5,vhost=off,vnet_hdr=off",
    "no name": "tap,id=n0,vhost=off,vnet_hdr=off",
    "JSON": '{"type":"tap","id":"n0","ifname":"t"}',
    "vhost-user": "vhost-user,id=n0,chardev=c",
    "vdpa": "vhost-vdpa,id=n0,vhostdev=/dev/vhost-vdpa-0",
    "bridge": "bridge,id=n0,br=br0",
    "nothing": "",
}


@pytest.mark.parametrize("value", REFUSED.values(), ids=REFUSED)
def test_another_network_form_is_refused(value):
    with pytest.raises(ValueError):
        isolation.tap_of(["qemu", "-netdev", value])


@pytest.mark.parametrize("option", ["-nic", "-net", "--netdev", "--nic"])
def test_another_way_to_name_a_network_is_refused(option):
    with pytest.raises(ValueError):
        isolation.tap_of(["qemu", option, isolation.tap_netdev("t", 4)])


def test_two_taps_or_an_option_without_a_value_are_refused():
    tap = ["-netdev", isolation.tap_netdev("t", 4)]
    with pytest.raises(ValueError):
        isolation.tap_of(["qemu", *tap, *tap])
    with pytest.raises(ValueError):
        isolation.tap_of(["qemu", "-netdev"])
    assert isolation.tap_of(["qemu", "-netdev", "user,id=n0"]) is None


NOT_SERVED_BY_QEMU = [
    ("-device", "vhost-vsock-pci,guest-cid=17"),
    ("-device", "vhost-vsock-pci-non-transitional,guest-cid=17"),
    ("-device", "guest-cid=17,driver=vhost-vsock-pci"),
    ("--device", '{"driver":"vhost-vsock-pci","guest-cid":17}'),
    ("-device", "vhost-scsi-pci,wwpn=naa.5"),
    ("-device", "vhost-vdpa-device-pci,vhostdev=/dev/vhost-vdpa-0"),
    ("-device", "vhost-user-blk-pci,chardev=c"),
    ("-set", "device.d0.driver=vhost-vsock-pci"),
    ("-object", "cryptodev-vhost-user,id=o,chardev=c"),
    ("-blockdev", "driver=virtio-blk-vhost-vdpa,node-name=b,path=/dev/vhost-vdpa-0"),
    ("-readconfig", "/run/chutes/devices.cfg"),
    ("--readconfig", "/run/chutes/devices.cfg"),
]


@pytest.mark.parametrize("added", NOT_SERVED_BY_QEMU, ids=" ".join)
def test_a_device_that_qemu_does_not_serve_itself_is_refused(added):
    argv = gpu_argv()
    assert isolation.tap_of(argv) == "vmtap7"
    with pytest.raises(ValueError, match="serves all virtual devices|not --?readconfig"):
        isolation.tap_of([*argv, *added])


@pytest.mark.parametrize("name", ["", "a,vhost=on", "a=b", "../x", "a b"])
def test_a_tap_name_cannot_carry_options(name):
    with pytest.raises(ValueError):
        isolation.tap_netdev(name, 4)


@pytest.mark.parametrize("cid", [None, 0, 2, -1, 2**32, "5"])
def test_only_a_guests_cid_makes_a_user(cid):
    with pytest.raises(ValueError):
        isolation.guest_user_args(cid)


def test_two_guests_never_share_a_user():
    users = {isolation.guest_user(cid) for cid in range(3, 5000)}
    assert len(users) == 4997
    # Every possible CID stays inside the numbers nobody else uses.
    for cid in (3, 2**27 - 1, 2**27, 3_000_552_957, 2**32 - 1):
        assert 1879048192 <= isolation.guest_user(cid) < 2147352576


# --- the start ----------------------------------------------------------------------------------


@pytest.fixture
def launch(monkeypatch, tmp_path):
    """``launch_vm`` of a customer's CPU VM with everything around the start replaced."""
    calls = SimpleNamespace(
        run=[], stopped=[], plain=True, user=True, holders=[], alive=[], enrolled=True,
        closed=True, limited=True, recorded=[], device_policy=[],
    )  # fmt: skip

    def run(argv, **kwargs):
        calls.run.append(argv)
        return SimpleNamespace(returncode=0, stdout="")

    monkeypatch.setattr(guest_main.subprocess, "run", run)
    monkeypatch.setattr(guest_main, "require_qemu_sandbox_support", lambda *_: None)
    monkeypatch.setattr(isolation, "tap_holders", lambda *_: calls.holders)
    (tmp_path / "net/vmtap7").mkdir(parents=True)
    calls.owner = tmp_path / "net/vmtap7/owner"
    calls.owner.write_text("0\n")
    monkeypatch.setattr(
        guest_main,
        "require_free_tap",
        lambda tap: isolation.require_free_tap(tap, sysfs=str(tmp_path / "net")),
    )
    monkeypatch.setattr(isolation, "processes_of", lambda *_: calls.alive)
    monkeypatch.setattr(
        guest_main,
        "require_unused_user",
        lambda cid: isolation.require_unused_user(cid, folders=()),
    )
    monkeypatch.setattr(guest_main, "tap_is_plain", lambda *_: calls.plain)
    monkeypatch.setattr(guest_main, "read_pid", lambda *_: 4242)
    monkeypatch.setattr(
        guest_main,
        "unconfined_thread",
        lambda *_, **__: None if calls.user else "thread 4243 has Seccomp 0",
    )
    monkeypatch.setattr(guest_main, "_host_is_enrolled", lambda: calls.enrolled)
    monkeypatch.setattr(
        guest_main,
        "missing_limits",
        lambda pid, limits: None if calls.limited else "pids.max",
    )
    monkeypatch.setattr(guest_main, "record_check", lambda *a: calls.recorded.append(a))
    monkeypatch.setattr(
        guest_main, "require_device_policy", lambda: calls.device_policy.append(1)
    )

    def closed():
        if not calls.closed:
            raise ValueError("this host allows user namespaces")

    monkeypatch.setattr(guest_main, "require_closed_host", closed)
    monkeypatch.setattr(
        guest_main,
        "stop_existing_vm",
        lambda pidfile: calls.stopped.append(pidfile) or True,
    )
    monkeypatch.setattr(guest_main, "_ensure_runtime_dir", lambda: None)

    def start(scope="--systemd-scope"):
        for name in ("root.qcow2", "config.raw", "scratch.raw", "k", "r"):
            (tmp_path / name).write_bytes(b"")
        monkeypatch.setattr(
            "sys.argv",
            [
                "chutes.guest", "--image", str(tmp_path / "root.qcow2"), "--instance-id", "x",
                "--tee-type", "sev-snp", "--mem", "8G", "--vcpus", "4", "--guest-cid", str(CID),
                "--network-type", "tap", "--net-iface", "vmtap7", "--readonly-root",
                "--config-volume", str(tmp_path / "config.raw"),
                "--storage-volume", str(tmp_path / "scratch.raw"),
                "--kernel", str(tmp_path / "k"), "--initrd", str(tmp_path / "r"),
                "--append", "ro", *filter(None, [scope]), "--owner-vm",
            ],
        )  # fmt: skip
        # Two stops of the same guest are told apart: before the start and after it.
        result = guest_main.main()
        return result

    calls.start = start
    return calls


def test_a_guest_starts_without_new_privileges(launch):
    assert launch.start() == 0
    (argv,) = launch.run
    assert argv[0] == "systemd-run"
    inner = argv[argv.index("--") + 1 :]
    assert inner[:2] == ["setpriv", "--no-new-privs"]
    assert isolation.tap_of(inner) == "vmtap7"
    # The host's device policy was tried before, and the passed look is on record for the agent.
    assert launch.device_policy == [1]
    size = (8192 + 256 + 8192) * 1024 * 1024
    assert launch.recorded == [("x", 4242, {"memory.max": size, "pids.max": 260})]


@pytest.mark.parametrize("wrong", ["plain", "user", "limited"])
def test_a_guest_that_started_differently_is_stopped(launch, capsys, wrong):
    before = len(launch.stopped)
    setattr(launch, wrong, False)
    assert launch.start() == 1
    assert len(launch.run) == 1 and len(launch.stopped) > before
    assert "the guest was stopped" in capsys.readouterr().err
    assert launch.recorded == []


def test_a_guest_whose_check_cannot_be_recorded_is_stopped(launch, monkeypatch, capsys):
    def full(*_):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(guest_main, "record_check", full)
    assert launch.start() == 1
    assert "cannot be recorded" in capsys.readouterr().err


def test_an_l0_host_that_leaves_the_users_a_way_starts_nothing(launch):
    launch.closed = False
    with pytest.raises(ValueError, match="allows user namespaces"):
        launch.start()
    assert launch.run == []
    launch.enrolled = (
        False  # a development machine has neither the rule nor other guests
    )
    assert launch.start() == 0


def test_an_l0_host_starts_a_guest_only_in_a_scope_of_its_own(launch):
    with pytest.raises(ValueError, match="--systemd-scope only"):
        launch.start(scope=None)
    assert launch.run == []
    launch.enrolled = False
    assert launch.start(scope=None) == 0


def test_a_tap_that_a_process_holds_is_refused_before_the_start(launch):
    launch.holders = [77]
    with pytest.raises(ValueError, match="still held by process 77"):
        launch.start()
    assert launch.run == []


@pytest.mark.parametrize("owner", ["-1", "1000", USER])
def test_a_tap_that_is_not_roots_is_refused_before_the_start(launch, owner):
    launch.owner.write_text(owner + "\n")
    with pytest.raises(ValueError, match="does not belong to root"):
        launch.start()
    assert launch.run == []


def test_a_user_that_still_has_a_process_is_refused_before_the_start(launch):
    launch.alive = [88]
    with pytest.raises(ValueError, match=f"user {USER} still has process 88"):
        launch.start()
    assert launch.run == []


@pytest.mark.parametrize("spoil", ["vhost=on,vnet_hdr=off", "vhost=off", "vhost=on"])
def test_no_guest_starts_when_a_builder_forgets_a_setting(launch, monkeypatch, spoil):
    """The launch reads the finished command, so it does not matter which builder made it."""
    monkeypatch.setattr(
        qemu,
        "tap_netdev",
        lambda name, queues: f"tap,id=n0,ifname={name},script=no,downscript=no,{spoil},queues=4",
    )
    with pytest.raises(ValueError):
        launch.start()
    assert launch.run == []


@pytest.mark.parametrize("added", NOT_SERVED_BY_QEMU, ids=" ".join)
def test_no_guest_starts_with_a_device_that_qemu_does_not_serve_itself(launch, monkeypatch, added):
    monkeypatch.setattr(guest_main, "add_volumes", lambda argv, **_: argv.extend(added))
    with pytest.raises(ValueError, match="serves all virtual devices|not --?readconfig"):
        launch.start()
    assert launch.run == []


@pytest.mark.skipif(QEMU is None, reason="needs QEMU")
def test_the_rule_covers_every_type_that_this_qemu_lists():
    """What the binary itself lists, so a new version's new device is covered too."""
    names = set()
    for option, form in ("-device", r'^name "([^"]+)"'), ("-object", r"^  (\S+)"):
        listed = subprocess.run(
            [QEMU, "-machine", "none", option, "help"],
            capture_output=True, text=True, check=True, timeout=60,
        ).stdout  # fmt: skip
        names |= {(option, name) for name in re.findall(form, listed, re.M)}
    refused = {(option, name) for option, name in names if "vhost" in name}
    assert ("-device", "vhost-vsock-pci") in refused
    for option, name in names:
        if (option, name) in refused:
            with pytest.raises(ValueError, match="serves all virtual devices"):
                isolation.tap_of(["qemu", option, f"{name},id=x"])
        else:
            isolation.require_qemu_devices(["qemu", option, f"{name},id=x"])


# --- what the kernel says ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "flags,plain",
    [("0x3902", True), ("0x1102", True), ("0x7902", False), ("0x4002", False)],
)
def test_the_kernels_flags_decide(tmp_path, flags, plain):
    (tmp_path / "t").mkdir()
    (tmp_path / "t/tun_flags").write_text(flags + "\n")
    assert isolation.tap_is_plain("t", str(tmp_path)) is plain


@pytest.mark.parametrize("content", [None, "", "yes"])
def test_flags_that_cannot_be_read_are_not_plain(tmp_path, content):
    (tmp_path / "t").mkdir()
    if content is not None:
        (tmp_path / "t/tun_flags").write_text(content)
    assert not isolation.tap_is_plain("t", str(tmp_path))


CONFINED = {
    "Uid": "\t".join([USER] * 4),
    "Gid": "\t".join([USER] * 4),
    "Groups": USER + " ",
    "CapInh": "0" * 16,
    "CapPrm": "0" * 16,
    "CapEff": "0" * 16,
    "CapBnd": "000001ffffffffff",
    "CapAmb": "0" * 16,
    "NoNewPrivs": "1",
    "Seccomp": "2",
    "Seccomp_filters": "2",
}


def write_thread(proc, number, flags=0x400040, name="CPU 0/KVM", process=9, **changes):
    """One thread of a process as /proc shows it."""
    task = proc / f"{process}/task/{number}"
    task.mkdir(parents=True, exist_ok=True)
    task.joinpath("stat").write_text(f"{number} ({name}) S 1 9 9 0 -1 {flags} 0 0\n")
    status = {**CONFINED, **changes}
    task.joinpath("status").write_text(
        "Name:\tx\n"
        + "".join(f"{k}:\t{v}\n" for k, v in status.items() if v is not None)
    )


def test_a_guest_whose_threads_are_all_confined_passes(tmp_path):
    for number in (9, 10, 11):
        write_thread(tmp_path, number, name="odd ) name (")
    assert isolation.unconfined_thread(9, CID, str(tmp_path)) is None
    assert "Uid" in isolation.unconfined_thread(9, CID + 1, str(tmp_path))


@pytest.mark.parametrize(
    "name,value",
    [
        ("Uid", f"{USER}\t0\t{USER}\t{USER}"),
        ("Uid", "\t".join(["0"] * 4)),
        ("Gid", f"{USER}\t{USER}\t{USER}\t0"),
        ("Groups", f"{USER} 27 "),
        ("CapInh", "0000000000000001"),
        ("CapPrm", "0000000000001000"),
        ("CapEff", "000001ffffffffff"),
        ("CapAmb", "0000000000000400"),
        ("NoNewPrivs", "0"),
        ("Seccomp", "0"),
        ("Seccomp", "1"),
        ("Seccomp", None),
        ("Seccomp_filters", "1"),
        ("Seccomp_filters", None),
        ("CapEff", None),
        ("Groups", None),
    ],
)
def test_one_thread_that_differs_is_enough(tmp_path, name, value):
    for number in range(9, 29):
        write_thread(tmp_path, number)
    write_thread(tmp_path, 17, **{name: value})
    found = isolation.unconfined_thread(9, CID, str(tmp_path))
    assert found.startswith(f"thread 17 has {name}")


def test_only_the_kernels_own_thread_may_keep_its_creators_user(tmp_path):
    """KVM puts its huge-page recovery into the process, sometimes before QEMU gives root up."""
    write_thread(tmp_path, 9)
    roots = {"Uid": "0\t0\t0\t0", "CapEff": "000001ffffffffff"}
    write_thread(tmp_path, 12, flags=0x404040, name="kvm-nx-lpage-re", **roots)
    assert isolation.unconfined_thread(9, CID, str(tmp_path)) is None
    # The kernel's flag decides, never the name, which a program can choose.
    write_thread(tmp_path, 12, name="kvm-nx-lpage-re", **roots)
    assert isolation.unconfined_thread(9, CID, str(tmp_path)).startswith(
        "thread 12 has"
    )


def test_a_process_without_a_readable_thread_does_not_pass(tmp_path):
    assert isolation.unconfined_thread(9, CID, str(tmp_path)) == "it has no thread"
    write_thread(tmp_path, 9)
    (tmp_path / "9/task/9/stat").write_text("9 (x) S\n")
    assert "cannot be read" in isolation.unconfined_thread(9, CID, str(tmp_path))


def test_a_thread_that_ends_while_it_is_read_is_no_finding(tmp_path, monkeypatch):
    for number in (9, 10):
        write_thread(tmp_path, number)
    read = isolation.Path.read_text

    def ended(path, *args, **kwargs):
        if path.parent.name == "10" and path.name == "status":
            raise ProcessLookupError(3, "No such process")
        return read(path, *args, **kwargs)

    monkeypatch.setattr(isolation.Path, "read_text", ended)
    assert isolation.unconfined_thread(9, CID, str(tmp_path)) is None


def test_a_foreground_start_is_refused_where_the_host_agent_runs(tmp_path, monkeypatch):
    folders = (str(tmp_path / "etc"), str(tmp_path / "usr"))
    enrolled = guest_main._host_is_enrolled
    assert not enrolled(folders)
    (tmp_path / "usr").mkdir()
    (tmp_path / "usr" / guest_main.TD_SCOPE_BEFORE).symlink_to("/dev/null")
    assert enrolled(folders)
    monkeypatch.setattr(guest_main, "_host_is_enrolled", lambda: True)
    with pytest.raises(ValueError, match="--foreground is refused"):
        guest_main.launch_vm(SimpleNamespace(foreground=True))


def test_the_processes_of_a_user_are_found_by_every_user_id(tmp_path):
    for pid, ids in ((5, "0 0 0 0"), (6, f"0 {USER} 0 0"), (7, " ".join([USER] * 4))):
        write_thread(tmp_path, pid, process=pid)
        (tmp_path / f"{pid}/status").write_text(
            "Name:\tx\nUid:\t" + ids.replace(" ", "\t")
        )
    assert isolation.processes_of(int(USER), str(tmp_path)) == [6, 7]


def test_a_process_that_only_the_kernel_still_works_on_has_ended(tmp_path):
    """While a TDX guest's memory goes back, its QEMU stays in the process list for minutes."""
    gone = 0x400044  # PF_EXITING
    write_thread(tmp_path, 9, flags=gone)
    write_thread(tmp_path, 10, flags=gone, name="odd ) name")
    (tmp_path / "9/status").write_text("Uid:\t" + "\t".join([USER] * 4))
    assert isolation.has_ended(9, str(tmp_path))
    assert isolation.processes_of(int(USER), str(tmp_path)) == []
    isolation.require_unused_user(CID, str(tmp_path), folders=())
    write_thread(tmp_path, 11)  # one thread that still runs the program is enough
    assert not isolation.has_ended(9, str(tmp_path))
    with pytest.raises(ValueError, match="still has process 9"):
        isolation.require_unused_user(CID, str(tmp_path), folders=())
    assert isolation.has_ended(8, str(tmp_path))
    (tmp_path / "7").mkdir()  # a process that shows no thread is no proof
    assert not isolation.has_ended(7, str(tmp_path))


def test_a_stop_is_done_when_qemu_has_ended_and_takes_its_pid_file(
    monkeypatch, tmp_path
):
    """The file stays behind: QEMU runs as the guest's user, and the folder is root's."""
    sleeper = subprocess.Popen(["sleep", "60"])
    pidfile = tmp_path / "q.pid"
    pidfile.write_text(f"{sleeper.pid}\n")
    try:
        monkeypatch.setattr(guest_main, "has_ended", lambda pid: False)
        assert not guest_main.stop_existing_vm(str(pidfile))  # not a guest's QEMU
        assert pidfile.exists() and sleeper.poll() is None
        monkeypatch.setattr(guest_main, "has_ended", lambda pid: True)
        monkeypatch.setattr(guest_main.os, "kill", lambda pid, number: None)
        assert guest_main.stop_existing_vm(str(pidfile))
        assert not pidfile.exists()
    finally:
        monkeypatch.undo()
        sleeper.kill()
        sleeper.wait()


def test_what_a_guests_user_left_behind_is_removed_and_nothing_else(
    monkeypatch, tmp_path
):
    """Files are told apart by their owner; here the guest's number stands for the test's own user."""
    monkeypatch.setattr(isolation, "guest_user", lambda cid: os.getuid())
    shared, elsewhere = tmp_path / "shared", tmp_path / "elsewhere"
    (shared / "folder/inside").mkdir(parents=True)
    (shared / "file").write_text("x")
    elsewhere.mkdir()
    (elsewhere / "kept").write_text("x")
    (shared / "link").symlink_to(elsewhere)
    (shared / "folder/link").symlink_to(elsewhere)
    empty = str(tmp_path / "no-processes")
    folders = (str(shared), str(tmp_path / "missing"))
    isolation.require_unused_user(CID, empty, folders)
    assert list(shared.iterdir()) == [] and (elsewhere / "kept").exists()
    (shared / "file").write_text("x")
    monkeypatch.setattr(isolation, "guest_user", lambda cid: os.getuid() + 1)
    isolation.require_unused_user(CID, empty, folders)
    assert (shared / "file").exists()


# --- a real QEMU on a real TAP ----------------------------------------------------------------

REAL = textwrap.dedent(
    """
    import json, os, subprocess, sys, time
    from pathlib import Path
    from chutes.guest import isolation, limits
    qemu, work = sys.argv[1], Path(sys.argv[2])
    tap = lambda *words: subprocess.run(["ip", *words], check=True)
    def start(name, netdev, user, calls=limits.limit_calls, sandbox="on,obsolete=deny,resourcecontrol=deny"):
        pidfile, disk = work / f"{name}.pid", work / f"{name}.raw"
        disk.write_bytes(bytes(1048576)); disk.chmod(0o600)
        argv = [qemu, "-accel", "tcg", "-machine", "q35", "-m", "64", "-nodefaults", "-vga", "none",
                "-nographic", "-S", "-serial", f"file:{work}/{name}.log", "-daemonize", "-pidfile", str(pidfile),
                "-sandbox", sandbox,
                "-qmp", f"unix:{work}/{name}.qmp,server=on,wait=off",
                "-drive", f"file={disk},if=none,id=d,format=raw", "-device", "virtio-blk-pci,drive=d",
                "-netdev", netdev, "-device", "virtio-net-pci,netdev=n0,mq=on,vectors=10,romfile=", *user]
        subprocess.run([*isolation.NO_NEW_PRIVILEGES, *argv], check=True, preexec_fn=calls)
        return isolation.read_pid(pidfile)
    def end(pid):
        os.kill(pid, 15)
        while Path(f"/proc/{pid}/stat").exists() and Path(f"/proc/{pid}/stat").read_text().split()[2] != "Z":
            time.sleep(0.05)
    found = {}
    # A user namespace maps few users, so there the base is lowered; everything else is the launch's own.
    mapped = sum(int(line.split()[2]) for line in Path("/proc/self/uid_map").read_text().splitlines())
    users = mapped > 1
    if mapped < 2**31:
        isolation.GUEST_USER_BASE = 100
    good = isolation.tap_netdev("t0", 4)
    old = "tap,id=n0,ifname=t0,script=no,downscript=no,vhost=off,queues=4"
    tap("tuntap", "add", "dev", "t0", "mode", "tap", "user", "root", "multi_queue"); tap("link", "set", "t0", "up")
    pid = start("a", old, [])
    found["old form"] = isolation.tap_is_plain("t0")
    found["held by the old guest"] = isolation.tap_holders("t0") == [pid]
    found["carrier while held"] = Path("/sys/class/net/t0/carrier").read_text().strip()
    end(pid)
    found["left over after the old guest"] = isolation.tap_is_plain("t0")
    found["carrier afterwards"] = Path("/sys/class/net/t0/carrier").read_text().strip()
    pid = start("b", good, isolation.guest_user_args(5) if users else [])
    found["the form"] = isolation.tap_is_plain("t0")
    found["users"] = users
    found["its user"] = isolation.unconfined_thread(pid, 5) is None
    status = Path(f"/proc/{pid}/status").read_text().splitlines()
    rights = {line.split()[0]: line.split()[1] for line in status if line.startswith(("CapPrm", "CapEff", "NoNewPrivs"))}
    found["no rights left"] = int(rights["CapPrm:"], 16) == int(rights["CapEff:"], 16) == 0
    found["none to gain"] = rights["NoNewPrivs:"] == "1"
    import socket
    link = socket.socket(socket.AF_UNIX); link.settimeout(10); link.connect(f"{work}/b.qmp"); talk = link.makefile("rw")
    talk.readline()
    for command in ("qmp_capabilities", "cont", "query-status"):
        talk.write(json.dumps({"execute": command}) + "\\n"); talk.flush()
        while "return" not in (answer := json.loads(talk.readline())):
            pass
    found["runs"] = answer["return"]["status"]
    end(pid)
    for name, missing in ("without the launch's filter", {"calls": None}), ("without its own", {"sandbox": "off"}):
        pid = start("e", good, isolation.guest_user_args(5) if users else [], **missing)
        found[name] = isolation.unconfined_thread(pid, 5).split(" has ")[1]
        end(pid)
    # What require_free_tap is for: a process that still holds a queue with the header on decides for the next guest.
    holder = start("c", old, [])
    second = start("d", good, [])
    found["next to an old holder"] = isolation.tap_is_plain("t0")
    try:
        isolation.require_free_tap("t0"); found["refused"] = False
    except ValueError:
        found["refused"] = True
    end(second); end(holder)
    print(json.dumps(found))
    """
)


NEIGHBOURS = textwrap.dedent(
    """
    import ctypes, errno, fcntl, glob, json, os, socket, struct, subprocess, sys, time
    from pathlib import Path
    from chutes.guest import isolation, limits
    qemu, work = sys.argv[1], Path(sys.argv[2]) / "run"
    work.mkdir(mode=0o700)                      # as the launch makes its runtime folder
    mapped = sum(int(line.split()[2]) for line in Path("/proc/self/uid_map").read_text().splitlines())
    if mapped < 100:
        print(json.dumps({"users": False})); sys.exit()
    if mapped < 2**31:
        isolation.GUEST_USER_BASE = 100
    libc = ctypes.CDLL(None, use_errno=True)

    def start(cid):
        disk, tap = work / f"{cid}.raw", f"t{cid}"
        disk.write_bytes(bytes(1048576)); disk.chmod(0o600)
        subprocess.run(["ip", "tuntap", "add", "dev", tap, "mode", "tap", "user", "root", "multi_queue"], check=True)
        subprocess.run(["ip", "link", "set", tap, "up"], check=True)
        isolation.require_free_tap(tap); isolation.require_unused_user(cid)
        subprocess.run([*isolation.NO_NEW_PRIVILEGES, qemu, "-accel", "tcg", "-machine", "q35", "-m", "64", "-nodefaults",
            "-vga", "none", "-nographic", "-serial", f"file:{work}/{cid}.log", "-daemonize", "-pidfile", f"{work}/{cid}.pid",
            "-sandbox", "on,obsolete=deny,resourcecontrol=deny", "-qmp", f"unix:{work}/{cid}.qmp,server=on,wait=off",
            "-drive", f"file={disk},if=none,id=d,format=raw", "-device", "virtio-blk-pci,drive=d",
            "-netdev", isolation.tap_netdev(tap, 4), "-device", "virtio-net-pci,netdev=n0,mq=on,vectors=10,romfile=",
            *isolation.guest_user_args(cid)], check=True, preexec_fn=limits.limit_calls)
        return isolation.read_pid(f"{work}/{cid}.pid")

    def attach(tap):
        with open("/dev/net/tun", "r+b", buffering=0) as queue:
            fcntl.ioctl(queue, 0x400454CA, struct.pack("16sH22x", tap.encode(), 0x0002 | 0x1000 | 0x0100))

    def call(number, *arguments):
        if libc.syscall(number, *arguments) < 0:
            raise OSError(ctypes.get_errno(), "refused")

    def connect(path):
        with socket.socket(socket.AF_UNIX) as link:
            link.connect(str(path))

    def attempts(cid, pid, only=None):
        # What one QEMU would try against another. Refused means that the kernel says "not permitted"; any other
        # answer is reported, so that a mistake in an attempt doesn't look like protection.
        here = (ctypes.c_char * 64)()
        class Piece(ctypes.Structure):
            _fields_ = [("base", ctypes.c_void_p), ("length", ctypes.c_size_t)]
        local, remote = Piece(ctypes.addressof(here), 64), Piece(0x10000, 64)
        one = {
            "signal": lambda: os.kill(pid, 0),
            "trace": lambda: call(101, 16, pid, 0, 0),
            "memory": lambda: os.close(os.open(f"/proc/{pid}/mem", os.O_RDWR)),
            "read memory": lambda: call(310, pid, ctypes.byref(local), 1, ctypes.byref(remote), 1, 0),
            "open files": lambda: os.listdir(f"/proc/{pid}/fd"),
            "take a descriptor": lambda: call(438, os.pidfd_open(pid), 3, 0),
            "environment": lambda: os.close(os.open(f"/proc/{pid}/environ", 0)),
            "move to a CPU": lambda: os.sched_setaffinity(pid, {0}),
            "tap": lambda: attach(f"t{cid}"),
            "control socket": lambda: connect(work / f"{cid}.qmp"),
        }
        for name in ("raw", "log", "pid", "qmp"):
            one[f"file .{name}"] = lambda name=name: os.close(os.open(work / f"{cid}.{name}", os.O_RDONLY | os.O_NONBLOCK))
        for device in ("/dev/kvm", "/dev/vhost-net", "/dev/vhost-vsock", "/dev/iommu", *glob.glob("/dev/vfio/[0-9]*"), *glob.glob("/dev/vfio/devices/*")):
            if os.path.exists(device):
                one[device] = lambda device=device: os.close(os.open(device, os.O_RDWR))
        worked = []
        for name, action in one.items():
            if only and name not in only:
                continue
            try:
                action(); worked.append(name)
            except OSError as exc:
                if exc.errno not in (errno.EPERM, errno.EACCES):
                    worked.append(f"{name}: {exc}")
        return worked

    def as_user(user, action):
        read, write = os.pipe()
        if not (child := os.fork()):
            os.setgroups([user]); os.setgid(user); os.setuid(user)
            os.write(write, json.dumps(action()).encode()); os._exit(0)
        os.close(write); os.waitpid(child, 0)
        with os.fdopen(read) as answer:
            return json.loads(answer.read())

    def tries_attach(tap):
        try:
            attach(tap); return True
        except OSError:
            return False

    first, second = start(5), start(6)
    found = {"users": True}
    found["two users"] = [isolation.unconfined_thread(first, 5), isolation.unconfined_thread(second, 6)]
    found["the first reaches of the second"] = as_user(isolation.guest_user(5), lambda: attempts(6, second))
    found["the second reaches of the first"] = as_user(isolation.guest_user(6), lambda: attempts(5, first))
    # The attempts themselves work: root gets through with these (tracing would stop the guest for good).
    found["root reaches"] = attempts(6, second, ("signal", "memory", "open files", "tap", "control socket", "file .raw"))
    # Why the TAP needs its owner: one without is open to everybody.
    subprocess.run(["ip", "tuntap", "add", "dev", "loose", "mode", "tap", "multi_queue"], check=True)
    found["a tap without an owner"] = as_user(isolation.guest_user(5), lambda: tries_attach("loose"))
    try:
        isolation.require_free_tap("loose"); found["such a tap starts a guest"] = True
    except ValueError:
        found["such a tap starts a guest"] = False
    try:
        isolation.require_unused_user(5); found["a number in use"] = "used again"
    except ValueError:
        found["a number in use"] = "refused"
    for pid in (first, second):
        os.kill(pid, 15)
        while Path(f"/proc/{pid}/stat").exists() and Path(f"/proc/{pid}/stat").read_text().split()[2] != "Z":
            time.sleep(0.05)
    print(json.dumps(found))
    """
)


@pytest.fixture
def namespace():
    """The command that runs something in a network namespace of its own."""
    missing = [name for name in ("unshare", "ip", "setpriv") if not shutil.which(name)]
    if not QEMU:
        missing.append("qemu-system-x86_64")
    namespace = ["unshare", "--net", "--mount"]
    if os.geteuid():
        namespace += ["--user", "--map-root-user"]
        if shutil.which("newuidmap"):
            namespace.append("--map-auto")
    if (
        not missing
        and subprocess.run([*namespace, "test", "-w", "/dev/net/tun"]).returncode
    ):
        missing.append("a network namespace with /dev/net/tun")
    if missing:
        (pytest.fail if REQUIRE else pytest.skip)(f"missing: {', '.join(missing)}")
    return namespace


def run_in(namespace, tmp_path, text):
    script = tmp_path / "inside.py"
    script.write_text(text)
    done = subprocess.run(
        [*namespace, "sh", "-c", 'mount -t sysfs none /sys && exec "$@"', "sh",
         sys.executable, str(script), QEMU, str(tmp_path)],
        env={**os.environ, "PYTHONPATH": str(SCRIPTS)}, capture_output=True, text=True, timeout=120,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(done.stdout.splitlines()[-1])


def test_a_real_qemu_has_the_form_and_gives_root_up(namespace, tmp_path):
    found = run_in(namespace, tmp_path, REAL)
    users = found.pop("users")
    assert users or not REQUIRE, "no second user in the namespace"
    assert found == {
        "old form": False,
        "held by the old guest": True,
        "carrier while held": "1",
        "left over after the old guest": False,
        "carrier afterwards": "0",
        "the form": True,
        "its user": users,
        "no rights left": users,
        "none to gain": True,
        "runs": "running",
        "without the launch's filter": (
            "Seccomp_filters 1" if users else found["without the launch's filter"]
        ),
        "without its own": "Seccomp_filters 1" if users else found["without its own"],
        "next to an old holder": False,
        "refused": True,
    }


def test_only_a_guest_that_asks_for_quotes_gets_the_quote_services_group(
    monkeypatch, tmp_path
):
    """The socket file is 0660 qgsd:qgsd; the user stays the guest's own."""
    monkeypatch.setattr(
        isolation.grp, "getgrnam", lambda name: SimpleNamespace(gr_gid=986)
    )
    user = isolation.guest_user(CID)
    assert isolation.guest_user_args(CID) == ["-run-with", f"user={user}:{user}"]
    assert isolation.guest_user_args(CID, quotes=True) == [
        "-run-with",
        f"user={user}:986",
    ]
    for groups, good in ("986", True), ("", True), ("986 0", False), ("27", False):
        write_thread(tmp_path, 9, Gid="\t".join(["986"] * 4), Groups=groups)
        assert (
            isolation.unconfined_thread(9, CID, str(tmp_path), quotes=True) is None
        ) is good
        assert isolation.unconfined_thread(9, CID, str(tmp_path))


def test_a_machine_without_the_quote_service_keeps_the_guests_own_group(monkeypatch):
    def missing(name):
        raise KeyError(name)

    monkeypatch.setattr(isolation.grp, "getgrnam", missing)
    user = isolation.guest_user(CID)
    assert isolation.guest_user_args(CID, quotes=True) == [
        "-run-with",
        f"user={user}:{user}",
    ]


def test_every_tdx_command_asks_over_the_socket_file():
    from chutes.guest.gpu_launch import TDX_GUEST_OBJECT

    assert isolation.asks_for_quotes(["-object", TDX_GUEST_OBJECT])
    assert '"path":"/var/run/tdx-qgs/qgs.socket"' in TDX_GUEST_OBJECT
    assert not isolation.asks_for_quotes(["-object", "sev-snp-guest,id=sev0"])


def test_one_guests_user_reaches_nothing_of_another_guest(namespace, tmp_path):
    found = run_in(namespace, tmp_path, NEIGHBOURS)
    if not found["users"]:
        (pytest.fail if REQUIRE else pytest.skip)("no second user in the namespace")
    assert found == {
        "users": True,
        "two users": [None, None],
        "the first reaches of the second": [],
        "the second reaches of the first": [],
        "root reaches": [
            "signal",
            "memory",
            "open files",
            "tap",
            "control socket",
            "file .raw",
        ],
        "a tap without an owner": True,
        "such a tap starts a guest": False,
        "a number in use": "refused",
    }


VIEW_HARNESS = """set -e
mount -n -t tmpfs run /run
mkdir -p /run/chutes/tds /run/tdx-qgs /run/dbus /run/chutes-capture/cap1/vol
mount -n -t tmpfs volumes /run/chutes-capture/cap1/vol
echo disk > /run/chutes-capture/cap1/vol/config.qcow2
python3 - <<'P' &
import socket, time
keep = []
for path in ("/run/dbus/system_bus_socket", "/run/tdx-qgs/qgs.socket"):
    s = socket.socket(socket.AF_UNIX); s.bind(path); s.listen(); keep.append(s)
time.sleep(20)
P
until [ -S /run/tdx-qgs/qgs.socket ]; do sleep 0.05; done
echo "HOST $(ls -A /run | tr '\\n' ' ')"
"$@"
echo "LEFT $(ls -A /run/chutes | tr '\\n' ' ')"
echo "HOST-AFTER $(ls -A /run | tr '\\n' ' ')"
"""
VIEW_PROBE = """
import os, socket
print("VIEW", *sorted(os.listdir("/run")))
print("CAPTURE", *os.listdir("/run/chutes-capture/cap1/vol"))
for path in ("/run/dbus/system_bus_socket", "/var/run/tdx-qgs/qgs.socket"):
    s = socket.socket(socket.AF_UNIX)
    try:
        s.connect(path); print("ANSWERS", path)
    except OSError:
        print("CLOSED", path)
open("/run/chutes/tds/pid", "w").write("1")
"""


def test_a_guests_qemu_sees_only_its_own_and_the_quote_folder_in_run():
    """In a closed place of its own (no root): the socket of another service is out of reach, the quote
    service's answers, what QEMU writes for the launcher is there, and nothing stays behind.
    """
    closed = ["unshare", "-Urm", "--"]
    if subprocess.run([*closed, "true"], capture_output=True, check=False).returncode:
        if os.environ.get("CHUTES_REQUIRE_NETNS_TESTS") == "1":
            pytest.fail("this machine allows no user namespaces")
        pytest.skip("needs unprivileged user namespaces")
    done = subprocess.run(
        [
            *closed,
            "bash",
            "-c",
            VIEW_HARNESS + "cat /run/chutes/tds/pid",
            "harness",
            *isolation.PRIVATE_RUN,
            sys.executable,
            "-c",
            VIEW_PROBE,
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    lines = done.stdout.splitlines()
    host = "chutes chutes-capture dbus tdx-qgs "
    assert f"HOST {host}" in lines and f"HOST-AFTER {host}" in lines
    assert "VIEW chutes chutes-capture tdx-qgs" in lines
    assert "CAPTURE config.qcow2" in lines
    assert "CLOSED /run/dbus/system_bus_socket" in lines
    assert "ANSWERS /var/run/tdx-qgs/qgs.socket" in lines
    assert "LEFT tds " in lines
    assert lines[-1] == "1"


def test_every_launch_goes_through_that_view():
    source = Path(guest_main.__file__).read_text()
    assert (
        "launch_argv = [*NO_NEW_PRIVILEGES, *PRIVATE_RUN, *launch_prefix, *qemu_cmds]"
        in source
    )


def test_systemd_run_finds_nothing_to_replace_in_the_view_of_run():
    # `systemd-run --scope` expands ${NAME} and $$ in the command it is given.
    for word in [*isolation.NO_NEW_PRIVILEGES, *isolation.PRIVATE_RUN]:
        assert "${" not in word and "$$" not in word
