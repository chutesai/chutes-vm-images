"""A gVisor slot's pieces on a real kernel, as root.

* **The netns read-back** (the gVisor begin probe's netns check): a process started in a real network namespace has
  ``chutes_sandbox.network.process_netns_inode`` equal to ``netns_inode`` of that namespace's
  ``/run/netns`` file, and the host's own namespace differs.
* **Real runsc** (the pinned ``release-20261116.0``, given as ``CHUTES_GVISOR_TARBALL`` and installed
  by ``tools/gvisor_install.py`` against the role's pin table, so ``runsc-fd-parking`` is absent):
  a container from a static busybox root runs under ``--platform=systrap --network=host
  --oci-seccomp --overlay2=none`` in a real network namespace, with the user-namespace rules of the
  gVisor slots' profile (``build_oci_runtimes.derive_profile`` of the image's runc profile) as its
  OCI seccomp. Then: the Sentry's network namespace is the container's; inside, ``Seccomp: 2`` and
  ``unshare -U`` refused with EPERM; the role's exec-identity wrapper adds ``--internal-pid-file``
  to ``runsc exec`` and runsc writes the exec's sandbox-internal PID there, which ``runsc ps``'s
  table lists (parsed as ``RunscProcSource`` parses it) with PPID 0; ``runsc kill --pid`` ends it.

Gated like the other netns host tests: skipped when a prerequisite is missing, but with
``CHUTES_REQUIRE_NETNS_TESTS=1`` (evidence runs) a missing root or tool FAILS instead of skipping.
The runsc part also needs ``CHUTES_GVISOR_TARBALL``; without it it is skipped (not run) even then,
and the record says so. Function-based tests.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
for _root in (
    REPO / "src" / "chutes-sandbox",
    REPO / "src" / "chutes-sandbox-common",
    REPO / "src" / "chutes-sandboxd",
    REPO / "src" / "chutes-sandbox" / "tools",
    REPO / "src" / "chutes-agent",
):
    if str(_root) not in sys.path:
        sys.path.insert(0, str(_root))

REQUIRE = os.environ.get("CHUTES_REQUIRE_NETNS_TESTS") == "1"
TARBALL = os.environ.get("CHUTES_GVISOR_TARBALL")
ROLE = REPO / "ansible/guest/roles/sandbox-node"


def _need(condition: bool, why: str) -> None:
    if condition:
        return
    if REQUIRE:
        pytest.fail(f"CHUTES_REQUIRE_NETNS_TESTS=1 but {why}")
    pytest.skip(why)


def _root_and_tools() -> None:
    _need(os.geteuid() == 0, "not root")
    for tool in ("ip", "nsenter", "sleep", "busybox"):
        _need(shutil.which(tool) is not None, f"{tool} is missing")


def _netns() -> str:
    name = f"gvt-{uuid.uuid4().hex[:8]}"
    subprocess.run(["ip", "netns", "add", name], check=True, timeout=30)
    subprocess.run(
        ["ip", "netns", "exec", name, "ip", "link", "set", "lo", "up"],
        check=True,
        timeout=30,
    )
    return name


def test_the_netns_readback_names_the_namespace_a_process_runs_in():
    from chutes_sandbox import network

    _root_and_tools()
    name = _netns()
    process = subprocess.Popen(["ip", "netns", "exec", name, "sleep", "60"])
    try:
        deadline = time.monotonic() + 10
        inode = None
        while time.monotonic() < deadline:
            inode = network.process_netns_inode(process.pid)
            if inode is not None and inode != network.process_netns_inode(os.getpid()):
                break
            time.sleep(0.05)
        wanted = os.stat(f"/run/netns/{name}").st_ino
        assert inode == wanted
        assert network.process_netns_inode(os.getpid()) != wanted
        assert network.netns_inode(name[len("sbx-") :], netns_dir="/run/netns") is None
    finally:
        process.kill()
        process.wait()
        subprocess.run(["ip", "netns", "delete", name], timeout=30)


# real runsc --------------------------------------------------------------------------------

CAPABILITIES = [
    f"CAP_{name}"
    for name in (
        "CHOWN",
        "DAC_OVERRIDE",
        "FOWNER",
        "FSETID",
        "KILL",
        "NET_BIND_SERVICE",
        "SETFCAP",
        "SETGID",
        "SETPCAP",
        "SETUID",
    )
]


def _install(tmp_path: Path) -> Path:
    import gvisor_install

    defaults = yaml.safe_load((ROLE / "defaults/main.yml").read_text("utf-8"))
    tarball = Path(TARBALL)
    gvisor_install.check_tarball(
        tarball,
        defaults["sandbox_gvisor_tarball"]["sha256"],
        defaults["sandbox_gvisor_tarball"]["sha512"],
    )
    pins = gvisor_install.check_pins(defaults["sandbox_gvisor_binaries"])
    bin_dir = tmp_path / "bin"
    gvisor_install.install(tarball, pins, bin_dir)
    return bin_dir


def _userns_rules() -> list:
    """The gVisor profile's rules for clone, clone3 and unshare (the derivation of the current
    image's runc profile), in the OCI form runsc reads."""
    import importlib.util

    import build_oci_runtimes as build

    path = REPO / "ansible/guest/roles/chutes-agent/files/prepare-workload-seccomp.py"
    spec = importlib.util.spec_from_file_location("_host_prepare_seccomp", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    source = json.loads(
        (REPO / "tests/fixtures/containers_common_seccomp/seccomp.json").read_bytes()
    )
    derived = build.derive_profile(module.derive(source))
    rules = []
    for rule in derived["syscalls"]:
        names = [n for n in rule["names"] if n in ("clone", "clone3", "unshare")]
        if not names:
            continue
        item = {"names": names, "action": rule["action"]}
        if "errnoRet" in rule:
            item["errnoRet"] = rule["errnoRet"]
        if rule.get("args"):
            item["args"] = rule["args"]
        rules.append(item)
    return rules


def _bundle(tmp_path: Path, netns: str) -> Path:
    bundle = tmp_path / "bundle"
    rootfs = bundle / "rootfs"
    (rootfs / "bin").mkdir(parents=True)
    for directory in ("proc", "dev", "sys", "tmp"):
        (rootfs / directory).mkdir()
    shutil.copy2(shutil.which("busybox"), rootfs / "bin" / "busybox")
    for applet in ("sh", "sleep", "cat", "unshare", "grep", "true"):
        os.symlink("busybox", rootfs / "bin" / applet)
    config = {
        "ociVersion": "1.0.2",
        "process": {
            "user": {"uid": 0, "gid": 0},
            "args": ["/bin/sleep", "600"],
            "env": ["PATH=/bin"],
            "cwd": "/",
            "capabilities": {
                key: CAPABILITIES for key in ("bounding", "effective", "permitted")
            },
            "noNewPrivileges": True,
        },
        "root": {"path": "rootfs", "readonly": False},
        "hostname": "sandbox",
        "mounts": [
            {"destination": "/proc", "type": "proc", "source": "proc"},
            {"destination": "/dev", "type": "tmpfs", "source": "tmpfs"},
            {"destination": "/tmp", "type": "tmpfs", "source": "tmpfs"},
        ],
        "linux": {
            "namespaces": [
                {"type": "pid"},
                {"type": "ipc"},
                {"type": "uts"},
                {"type": "mount"},
                {"type": "network", "path": f"/run/netns/{netns}"},
            ],
            "seccomp": {
                "defaultAction": "SCMP_ACT_ALLOW",
                "architectures": ["SCMP_ARCH_X86_64", "SCMP_ARCH_X86", "SCMP_ARCH_X32"],
                "syscalls": _userns_rules(),
            },
        },
    }
    (bundle / "config.json").write_text(json.dumps(config))
    return bundle


def test_real_runsc_runs_a_slot_container_with_the_measured_flags(tmp_path):
    import build_oci_runtimes as build
    from chutes_sandbox import network
    from chutes_sandbox_common import sandbox_session as ss
    from chutes_sandboxd.proctree import parse_ps_table

    _root_and_tools()
    if not TARBALL:
        pytest.skip("CHUTES_GVISOR_TARBALL is not set: real runsc not run")
    bin_dir = _install(tmp_path)
    runsc = bin_dir / "runsc"
    assert not (bin_dir / "gvisor-bin/runsc-fd-parking").exists()
    state = tmp_path / "state"
    state.mkdir()
    flags = [f"--root={state}", *ss.GVISOR_FLAGS, "--ignore-cgroups"]
    netns = _netns()
    cid = f"gvt-{uuid.uuid4().hex[:8]}"
    bundle = _bundle(tmp_path, netns)

    def runsc_call(*argv, timeout=60):
        return subprocess.run(
            [str(runsc), *flags, *argv], capture_output=True, text=True, timeout=timeout
        )

    try:
        # the detached container keeps the stdio it was started with (no terminal): never a
        # pipe this test waits on
        run_log = tmp_path / "runsc-run.log"
        with open(run_log, "wb") as log:
            created = subprocess.run(
                [str(runsc), *flags, "run", "--detach", "--bundle", str(bundle), cid],
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=log,
                timeout=60,
            )
        assert created.returncode == 0, run_log.read_text("utf-8", "replace")[-2000:]
        # the Sentry's sockets live in the container's namespace (hostinet)
        state_doc = json.loads(runsc_call("state", cid).stdout)
        sentry = state_doc["pid"]
        assert (
            network.process_netns_inode(sentry) == os.stat(f"/run/netns/{netns}").st_ino
        )
        # inside: the profile is in force, user namespaces refused
        status = runsc_call("exec", cid, "/bin/cat", "/proc/self/status")
        assert status.returncode == 0, status.stderr[-1000:]
        assert any(
            line.split() == ["Seccomp:", "2"] for line in status.stdout.splitlines()
        ), status.stdout
        refused = runsc_call("exec", cid, "/bin/unshare", "-U", "/bin/true")
        assert refused.returncode != 0
        assert "Operation not permitted" in (refused.stdout + refused.stderr)
        # the exec-identity wrapper: --internal-pid-file added; runsc writes the internal PID
        wrapper = tmp_path / "runsc-exec"
        text = (ROLE / "files/runsc-exec").read_text("utf-8")
        wrapper.write_text(text.replace("/usr/local/bin/runsc", str(runsc)))
        wrapper.chmod(0o755)
        pid_file = tmp_path / "exec" / "exec_pid"
        pid_file.parent.mkdir()
        execution = subprocess.Popen(
            [
                "bash",
                str(wrapper),
                *flags,
                "exec",
                "--pid-file",
                str(pid_file),
                cid,
                "/bin/sleep",
                "300",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        internal = Path(f"{pid_file}.internal")
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline and not (
            internal.exists() and internal.read_text().strip().isdigit()
        ):
            time.sleep(0.05)
        inner = int(internal.read_text().strip())
        assert inner > 1
        table = parse_ps_table(runsc_call("ps", cid).stdout)
        rows = {row.pid: row for row in table}
        assert inner in rows and rows[inner].ppid == 0
        assert 1 in rows  # the container's main process
        killed = runsc_call("kill", f"--pid={inner}", cid, "KILL")
        assert killed.returncode == 0, killed.stderr[-1000:]
        execution.wait(timeout=30)
        after = {row.pid for row in parse_ps_table(runsc_call("ps", cid).stdout)}
        assert inner not in after and 1 in after
        assert build.CLONE_NEWUSER == 0x10000000
    finally:
        runsc_call("kill", cid, "KILL")
        runsc_call("delete", "--force", cid)
        subprocess.run(["ip", "netns", "delete", netns], timeout=30)
        # runsc leaves its null-netns bind mount in its root after the delete
        null_netns = state / "null-netns"
        if null_netns.exists():
            subprocess.run(["umount", str(null_netns)], timeout=30)


# On real runsc ---------------------------------------------------------------


def _helper_bundle(tmp_path: Path, netns: str, *, directory_bind: bool) -> Path:
    """A bundle whose container has the helper bound as ``/.chutes-sandbox/busybox`` (the earlier file
    bind) or its directory bound at ``/.chutes-sandbox`` (the fix), with the root
    capabilities a slot's root process has (it may rename what it owns)."""
    bundle = _bundle(tmp_path, netns)
    helper_dir = tmp_path / "helper"
    helper_dir.mkdir()
    shutil.copy2(shutil.which("busybox"), helper_dir / "busybox")
    config = json.loads((bundle / "config.json").read_text())
    config["mounts"].append(
        {
            "destination": (
                "/.chutes-sandbox" if directory_bind else "/.chutes-sandbox/busybox"
            ),
            "type": "bind",
            "source": str(helper_dir if directory_bind else helper_dir / "busybox"),
            "options": ["rbind", "ro"],
        }
    )
    for applet in ("mv", "mkdir", "rm", "touch", "sha256sum", "echo"):
        os.symlink("busybox", bundle / "rootfs" / "bin" / applet)
    (bundle / "config.json").write_text(json.dumps(config))
    return bundle


@pytest.mark.parametrize("directory_bind", [False, True])
def test_real_runsc_the_helper_path_is_swappable_only_under_a_file_bind(
    tmp_path, directory_bind
):
    """On real gVisor: with the helper bound as a file, a root process renames the
    parent ``/.chutes-sandbox`` and plants a replacement the probe and copier would run (shown
    on Linux; this shows it under runsc). With the directory bound, the
    destination is the mount point: the rename and the unlink fail (EBUSY), nothing can be
    planted (EROFS), and the helper stays the bound busybox."""
    from chutes_sandbox_common import sandbox_session as ss

    _root_and_tools()
    if not TARBALL:
        pytest.skip("CHUTES_GVISOR_TARBALL is not set: real runsc not run")
    bin_dir = _install(tmp_path)
    runsc = bin_dir / "runsc"
    state = tmp_path / "state"
    state.mkdir()
    flags = [f"--root={state}", *ss.GVISOR_FLAGS, "--ignore-cgroups"]
    netns = _netns()
    cid = f"gvt-{uuid.uuid4().hex[:8]}"
    bundle = _helper_bundle(tmp_path, netns, directory_bind=directory_bind)
    real = hashlib.sha256((tmp_path / "helper" / "busybox").read_bytes()).hexdigest()

    def inside(script, timeout=60):
        return subprocess.run(
            [str(runsc), *flags, "exec", cid, "/bin/sh", "-c", script],
            capture_output=True,
            text=True,
            timeout=timeout,
        )

    try:
        run_log = tmp_path / "runsc-run.log"
        with open(run_log, "wb") as log:
            created = subprocess.run(
                [str(runsc), *flags, "run", "--detach", "--bundle", str(bundle), cid],
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=log,
                timeout=60,
            )
        assert created.returncode == 0, run_log.read_text("utf-8", "replace")[-2000:]
        renamed = inside("mv /.chutes-sandbox /moved")
        if not directory_bind:
            assert renamed.returncode == 0, renamed.stderr
            planted = inside(
                "mkdir /.chutes-sandbox && echo FAKE > /.chutes-sandbox/busybox && "
                "cat /.chutes-sandbox/busybox"
            )
            assert planted.stdout.strip() == "FAKE"  # the swap a probe found
            return
        assert renamed.returncode != 0
        assert "busy" in (renamed.stdout + renamed.stderr).lower(), renamed.stderr
        removed = inside("rm -rf /.chutes-sandbox")
        assert removed.returncode != 0
        planted = inside("touch /.chutes-sandbox/x")
        assert planted.returncode != 0
        assert "read-only" in (planted.stdout + planted.stderr).lower(), planted.stderr
        digest = inside("sha256sum /.chutes-sandbox/busybox")
        assert digest.stdout.split()[0] == real
    finally:
        subprocess.run([str(runsc), *flags, "kill", cid, "KILL"], capture_output=True)
        subprocess.run(
            [str(runsc), *flags, "delete", "--force", cid], capture_output=True
        )
        subprocess.run(["ip", "netns", "delete", netns], timeout=30)
        null_netns = state / "null-netns"
        if null_netns.exists():
            subprocess.run(["umount", str(null_netns)], timeout=30)


def test_real_runsc_a_registered_copier_root_is_never_an_execs_and_survives_its_kill(
    tmp_path,
):
    """On real gVisor, through the exec-identity wrapper's internal PID records,
    ``GvisorProcTree`` and the asyncio runsc runner: a copier exec started under the lock and
    registered (``internal_roots``) is never the root an API exec's attribution takes, and the
    API exec's tree kill (``kill_tree_async``) leaves it running."""
    import asyncio

    from chutes_sandbox_common import sandbox_session as ss
    from chutes_sandboxd.proctree import GvisorProcTree, RunscProcSource, RunscRunner

    _root_and_tools()
    if not TARBALL:
        pytest.skip("CHUTES_GVISOR_TARBALL is not set: real runsc not run")
    bin_dir = _install(tmp_path)
    runsc = bin_dir / "runsc"
    state = tmp_path / "state"
    state.mkdir()
    flags = [f"--root={state}", *ss.GVISOR_FLAGS, "--ignore-cgroups"]
    netns = _netns()
    cid = f"gvt-{uuid.uuid4().hex[:8]}"
    bundle = _bundle(tmp_path, netns)
    wrapper = tmp_path / "runsc-exec"
    wrapper.write_text(
        (ROLE / "files/runsc-exec")
        .read_text("utf-8")
        .replace("/usr/local/bin/runsc", str(runsc))
    )
    wrapper.chmod(0o755)
    userdata = tmp_path / "userdata"
    userdata.mkdir()
    cgroup = tmp_path / "slot-cgroup"
    (cgroup / "helpers").mkdir(parents=True)
    (cgroup / "helpers" / "cgroup.procs").write_text("")

    class StubPodman:
        def __init__(self):
            self.cgroup = cgroup
            self.paths = type("Paths", (), {"root": tmp_path / "store"})()

        def runsc(self, *arguments):
            return [str(runsc), *flags, *arguments]

    podman = StubPodman()
    source = RunscProcSource(podman, runner=RunscRunner(podman))
    source.bind(cid, userdata)
    tree = GvisorProcTree(cid, source=source, cgroup_root=tmp_path / "cgroup")
    execs = []

    def start_exec(session: str, script: str):
        (userdata / session).mkdir()
        process = subprocess.Popen(
            [
                "bash",
                str(wrapper),
                *flags,
                "exec",
                "--pid-file",
                str(userdata / session / "exec_pid"),
                cid,
                "/bin/sh",
                "-c",
                script,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        execs.append(process)
        return process

    async def scenario():
        async with tree.lock:  # the copier, as sandboxd's _start_internal starts it
            before = tree.exec_roots()
            copier = start_exec(format(1, "064x"), "sleep 300")
            copier_root = await tree.attribute(
                before, finished=lambda: copier.poll() is not None, attempts=500
            )
            assert copier_root is not None
            tree.internal_roots.add(copier_root)
        async with tree.lock:  # an API exec with a background child
            before = tree.exec_roots()
            api = start_exec(format(2, "064x"), "sleep 300 & sleep 300")
            api_root = await tree.attribute(
                before, finished=lambda: api.poll() is not None, attempts=500
            )
        assert api_root is not None and api_root != copier_root
        await asyncio.sleep(0.5)  # its background child starts
        signalled = await tree.kill_tree_async(api_root)
        assert api_root in signalled and len(signalled) >= 2
        api.wait(timeout=30)
        rows = {row.pid for row in await source.ps_async()}
        assert copier_root in rows and api_root not in rows
        return copier_root

    try:
        run_log = tmp_path / "runsc-run.log"
        with open(run_log, "wb") as log:
            created = subprocess.run(
                [str(runsc), *flags, "run", "--detach", "--bundle", str(bundle), cid],
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=log,
                timeout=60,
            )
        assert created.returncode == 0, run_log.read_text("utf-8", "replace")[-2000:]
        asyncio.run(scenario())
    finally:
        for process in execs:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=30)
        subprocess.run([str(runsc), *flags, "kill", cid, "KILL"], capture_output=True)
        subprocess.run(
            [str(runsc), *flags, "delete", "--force", cid], capture_output=True
        )
        subprocess.run(["ip", "netns", "delete", netns], timeout=30)
        null_netns = state / "null-netns"
        if null_netns.exists():
            subprocess.run(["umount", str(null_netns)], timeout=30)


# gVisor's init (for gVisor) ----------------------------------------------

SIGNALS_TO_PID_1 = ("TERM", "HUP", "INT", "USR1", "QUIT")
# More signals whose default action ends (or, TSTP and TTIN, stops) a process, real-time ones
# included; under gVisor only a handler keeps them from PID 1
MORE_SIGNALS_TO_PID_1 = (
    *("USR2", "ALRM", "PIPE", "VTALRM", "PROF", "XCPU", "TSTP", "TTIN"),
    *("34", "50", "64"),
)


def _init_bundle(tmp_path: Path, netns: str, *, form: str) -> Path:
    """A bundle whose main process is a workload init: ``gvisor`` the gVisor workload container's
    (``chutes_sandbox.container``: the measured busybox bound read-only at ``/.chutes-init/sh``, run as
    ``GVISOR_INIT_COMMAND``), ``runc`` the runc workload container's command under runsc, or ``sleep`` the
    idle ``sleep infinity`` a gVisor container ran on earlier images."""
    from chutes_sandbox import container

    bundle = _bundle(tmp_path, netns)
    for applet in ("kill", "ls"):
        os.symlink("busybox", bundle / "rootfs" / "bin" / applet)
    config = json.loads((bundle / "config.json").read_text())
    if form == "sleep":
        config["process"]["args"] = ["/bin/sleep", "infinity"]
    else:
        helper = tmp_path / "init-helper"
        helper.mkdir()
        shutil.copy2(shutil.which("busybox"), helper / "busybox")
        config["mounts"].append(
            {
                "destination": container.RUNC_INIT_DESTINATION,
                "type": "bind",
                "source": str(helper / "busybox"),
                "options": ["rbind", "ro"],
            }
        )
        command = (
            container.GVISOR_INIT_COMMAND
            if form == "gvisor"
            else container.RUNC_INIT_COMMAND
        )
        config["process"]["args"] = [container.RUNC_INIT_DESTINATION, *command]
    (bundle / "config.json").write_text(json.dumps(config))
    return bundle


STAT_SCRIPT = 'for f in /proc/[0-9]*/stat; do cat "$f" 2>/dev/null; echo; done'


def _processes(text: str) -> dict:
    """``{pid: (comm, state, ppid)}`` from the ``/proc/<pid>/stat`` lines a workload printed."""
    rows = {}
    for line in text.splitlines():
        if ")" not in line:
            continue
        head, _, rest = line.rpartition(")")
        pid, _, comm = head.partition(" (")
        fields = rest.split()
        rows[int(pid)] = (comm, fields[0], int(fields[1]))
    return rows


@pytest.mark.parametrize("form", ["gvisor", "runc", "sleep"])
def test_real_runsc_the_workload_init_reaps_orphans_and_ignores_signals_to_pid_1(
    tmp_path, form
):
    """On the pinned runsc (``GVISOR_FLAGS``). With gVisor's init (``gvisor``), orphans of an exec
    (a background child whose shell exits, ``qemu -daemonize``'s double fork, 20 at once) are re-parented
    to PID 1 and reaped (no zombie); TERM, HUP, INT, USR1 and QUIT sent to PID 1 from inside, and
    USR2, ALRM, PIPE, VTALRM, PROF, XCPU, TSTP, TTIN and three real-time signals, leave the
    container running and PID 1 not stopped (its shell handles every one: ``SigCgt``); INT to the idle
    sleep ends the container with its status (130), TERM with 143. runc's command under runsc
    (``runc``) reaps too, but TERM sent to PID 1 ends it: gVisor gives a container's PID 1 no protection
    from a signal it does not handle, which Linux gives a pid namespace's init, so gVisor's init handles
    them itself. The form before (``sleep``, the idle ``sleep`` as PID 1) keeps the zombies, which shows
    the scan finds one."""
    from chutes_sandbox_common import sandbox_session as ss

    _root_and_tools()
    if not TARBALL:
        pytest.skip("CHUTES_GVISOR_TARBALL is not set: real runsc not run")
    bin_dir = _install(tmp_path)
    runsc = bin_dir / "runsc"
    state = tmp_path / "state"
    state.mkdir()
    flags = [f"--root={state}", *ss.GVISOR_FLAGS, "--ignore-cgroups"]
    netns = _netns()
    found = {"form": form}

    def call(*argv, timeout=60):
        return subprocess.run(
            [str(runsc), *flags, *argv],
            capture_output=True,
            text=True,
            timeout=timeout,
            stdin=subprocess.DEVNULL,
        )

    def start(name: str) -> str:
        bundle = _init_bundle(tmp_path / name, netns, form=form)
        cid = f"gvi-{uuid.uuid4().hex[:8]}"
        started.append(cid)
        run_log = tmp_path / f"{name}-run.log"
        with open(run_log, "wb") as log:
            created = subprocess.run(
                [str(runsc), *flags, "run", "--detach", "--bundle", str(bundle), cid],
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=log,
                timeout=60,
            )
        assert created.returncode == 0, run_log.read_text("utf-8", "replace")[-2000:]
        time.sleep(1)
        return cid

    def inside(cid, script):
        return call("exec", cid, "/bin/sh", "-c", script)

    def status(cid):
        result = call("state", cid)
        return (
            json.loads(result.stdout).get("status") if result.returncode == 0 else None
        )

    def end_with(cid, signal_name):
        """Send ``signal_name`` to the init's idle sleep with a ``runsc wait`` already waiting (a
        detached sandbox's status is unavailable once it ended); its exitStatus, else its answer.
        """
        idle = idle_of(cid)
        waiter = subprocess.Popen(
            [str(runsc), *flags, "wait", cid],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        time.sleep(0.5)
        for pid in idle:
            inside(cid, f"kill -{signal_name} {pid}")
        out, err = waiter.communicate(timeout=30)
        try:
            return json.loads(out)["exitStatus"]
        except (ValueError, KeyError):
            return [waiter.returncode, out[-300:], err[-300:], status(cid)]

    def idle_of(cid):
        rows = _processes(inside(cid, STAT_SCRIPT).stdout)
        return [
            pid
            for pid, (comm, _, ppid) in rows.items()
            if ppid == 1 and comm == "sleep"
        ]

    started: list[str] = []
    try:
        cid = start("reap")
        before = _processes(inside(cid, STAT_SCRIPT).stdout)
        found["pid1"] = before[1][0]
        orphans = inside(
            cid,
            "sleep 1 & (sleep 1 &) ; i=0; while [ $i -lt 20 ]; do sleep 1 & i=$((i+1)); done; "
            "exit 0",
        )
        assert orphans.returncode == 0, orphans.stderr
        time.sleep(4)
        after = _processes(inside(cid, STAT_SCRIPT).stdout)
        found["zombies"] = sum(1 for _, state_, _ in after.values() if state_ == "Z")
        found["signals"] = {}
        names = SIGNALS_TO_PID_1 + (MORE_SIGNALS_TO_PID_1 if form == "gvisor" else ())
        for name in names:
            if status(cid) != "running":
                break
            inside(cid, f"kill -{name} 1")
            time.sleep(0.5)
            found["signals"][name] = status(cid)
        if status(cid) == "running":
            rows = _processes(inside(cid, STAT_SCRIPT).stdout)
            found["pid1_state"] = rows[1][1]
            caught = inside(cid, "grep '^SigCgt:' /proc/1/status").stdout.split()
            found["sigcgt"] = caught[1] if len(caught) == 2 else None
            found["idle"] = len(idle_of(cid))
            found["int_to_sleep"] = end_with(cid, "INT")
            found["term_to_sleep"] = end_with(start("term"), "TERM")
        print(json.dumps(found))
        if form == "sleep":
            assert found["pid1"] == "sleep" and found["zombies"] > 0, found
            return
        assert found["pid1"] == "sh" and found["zombies"] == 0, found
        if form == "runc":
            assert found["signals"]["TERM"] != "running", found
            return
        assert found["signals"] == {name: "running" for name in names}, found
        assert found["pid1_state"] in ("S", "R"), found
        if found["sigcgt"] is not None:
            from chutes_sandbox import container

            wanted = 0
            for name in container.GVISOR_INIT_SIGNALS:
                number = int(name) if name.isdigit() else signal.Signals[f"SIG{name}"]
                wanted |= 1 << (number - 1)
            assert int(found["sigcgt"], 16) & wanted == wanted, found
        assert found["idle"] == 1, found
        assert found["int_to_sleep"] in (130, 130 << 8), found
        assert found["term_to_sleep"] in (143, 143 << 8), found
    finally:
        for cid in started:
            call("kill", cid, "KILL")
            call("delete", "--force", cid)
        subprocess.run(["ip", "netns", "delete", netns], timeout=30)
        null_netns = state / "null-netns"
        if null_netns.exists():
            subprocess.run(["umount", str(null_netns)], timeout=30)


@pytest.mark.parametrize("name", ["KILL", "32", "33"])
def test_real_runsc_signals_no_init_handler_takes_still_reach_a_gvisor_pid_1(
    tmp_path, name
):
    """The residual under gVisor (docs/sandbox-class.md states it): KILL (no handler takes it),
    and 32 and 33, which glibc reserves (the busybox shell's sigaction refuses them), sent to PID 1 from
    inside still reach it; under runc the kernel drops them (``test_sandboxd_runc_init_reaps_real``).
    """
    from chutes_sandbox_common import sandbox_session as ss

    _root_and_tools()
    if not TARBALL:
        pytest.skip("CHUTES_GVISOR_TARBALL is not set: real runsc not run")
    bin_dir = _install(tmp_path)
    runsc = bin_dir / "runsc"
    state = tmp_path / "state"
    state.mkdir()
    flags = [f"--root={state}", *ss.GVISOR_FLAGS, "--ignore-cgroups"]
    netns = _netns()
    cid = f"gvk-{uuid.uuid4().hex[:8]}"
    bundle = _init_bundle(tmp_path, netns, form="gvisor")

    def call(*argv):
        return subprocess.run(
            [str(runsc), *flags, *argv],
            capture_output=True,
            text=True,
            timeout=60,
            stdin=subprocess.DEVNULL,
        )

    try:
        run_log = tmp_path / "runsc-run.log"
        with open(run_log, "wb") as log:
            created = subprocess.run(
                [str(runsc), *flags, "run", "--detach", "--bundle", str(bundle), cid],
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=log,
                timeout=60,
            )
        assert created.returncode == 0, run_log.read_text("utf-8", "replace")[-2000:]
        time.sleep(1)
        call("exec", cid, "/bin/sh", "-c", f"kill -{name} 1")
        time.sleep(1)
        answer = call("state", cid)
        after = (
            json.loads(answer.stdout).get("status") if answer.returncode == 0 else None
        )
        print(json.dumps({"signal": name, "status": after}))
        assert after == "stopped", after
    finally:
        call("kill", cid, "KILL")
        call("delete", "--force", cid)
        subprocess.run(["ip", "netns", "delete", netns], timeout=30)
        null_netns = state / "null-netns"
        if null_netns.exists():
            subprocess.run(["umount", str(null_netns)], timeout=30)


# ::1 under gVisor in a namespace made as a sandbox's is ------------------------


def test_real_runsc_ipv6_loopback_works_and_no_other_ipv6_leaves(tmp_path):
    """IPv6 loopback under gVisor: in a namespace ``network.setup_commands`` makes (its sysctls, lo,
    the AnyIP route and the measured table), a runsc container with ``GVISOR_FLAGS`` (hostinet) sees
    ``::1/128`` on lo and lo's ``::1`` route only; a server bound on ``[::1]`` answers on ``[::1]``;
    a connect to any other IPv6 address fails ``Network is unreachable``; IPv4 keeps its path (a
    connect to a public address lands on the broker's DNAT: refused, no broker listening here). runc
    shares the namespace's kernel stack (``tests/unit/sandbox/test_network.py``'s root test), so
    both runtimes agree."""
    from chutes_sandbox import network
    from chutes_sandbox_common import sandbox_session as ss

    _root_and_tools()
    for tool in ("nft", "sysctl"):
        _need(shutil.which(tool) is not None, f"{tool} is missing")
    if not TARBALL:
        pytest.skip("CHUTES_GVISOR_TARBALL is not set: real runsc not run")
    bin_dir = _install(tmp_path)
    runsc = bin_dir / "runsc"
    state = tmp_path / "state"
    state.mkdir()
    flags = [f"--root={state}", *ss.GVISOR_FLAGS, "--ignore-cgroups"]
    key = f"m5a6-{uuid.uuid4().hex[:8]}"
    netns = network.netns_name(key)
    table = tmp_path / "sbx_egress.nft"
    table.write_text(network.TABLE_TEXT)
    cid = f"gv6-{uuid.uuid4().hex[:8]}"

    def call(*argv, timeout=60):
        return subprocess.run(
            [str(runsc), *flags, *argv],
            capture_output=True,
            text=True,
            timeout=timeout,
            stdin=subprocess.DEVNULL,
        )

    try:
        for argv in network.setup_commands(key, str(table)):
            subprocess.run(argv, check=True, timeout=30)
        routes6 = json.loads(
            subprocess.run(
                network.in_namespace(
                    netns, "ip", "-6", "-j", "route", "show", "table", "all"
                ),
                capture_output=True,
                text=True,
                check=True,
                timeout=30,
            ).stdout
            or "[]"
        )
        keys = {network._route_key(route) for route in routes6}
        assert network.EXPECTED_ROUTES6 <= keys <= network.ADMITTED_ROUTES6, keys
        bundle = _bundle(tmp_path, netns)
        for applet in ("httpd", "wget", "nc", "ip", "mkdir", "echo", "tr"):
            os.symlink("busybox", bundle / "rootfs" / "bin" / applet)
        run_log = tmp_path / "runsc-run.log"
        with open(run_log, "wb") as log:
            created = subprocess.run(
                [str(runsc), *flags, "run", "--detach", "--bundle", str(bundle), cid],
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=log,
                timeout=60,
            )
        assert created.returncode == 0, run_log.read_text("utf-8", "replace")[-2000:]
        script = (
            "mkdir -p /tmp/www && echo pong > /tmp/www/index.html && "
            "httpd -p [::1]:9000 -h /tmp/www && sleep 0.5; "
            'echo "loopback=$(wget -q -T 3 -O - http://[::1]:9000/ 2>&1)"; '
            "echo \"addrs=$(ip -6 addr 2>&1 | grep -c 'inet6 ::1/128')\"; "
            "echo \"others=$(ip -6 addr 2>&1 | grep inet6 | grep -vc 'inet6 ::1/128')\"; "
            'echo "external6=$(nc -w 3 2001:db8::1 80 < /dev/null 2>&1)"; '
            'echo "external4=$(wget -q -T 3 -O - http://192.0.2.1/ 2>&1)"'
        )
        probe = call("exec", cid, "/bin/sh", "-c", script, timeout=120)
        assert probe.returncode == 0, probe.stderr[-1000:]
        found = dict(
            line.split("=", 1) for line in probe.stdout.splitlines() if "=" in line
        )
        print(json.dumps(found))
        assert found["loopback"] == "pong", found
        assert found["addrs"] == "1" and found["others"] == "0", found
        assert "Network is unreachable" in found["external6"], found
        assert "Connection refused" in found["external4"], found
    finally:
        call("kill", cid, "KILL")
        call("delete", "--force", cid)
        subprocess.run(["ip", "netns", "delete", netns], timeout=30)
        null_netns = state / "null-netns"
        if null_netns.exists():
            subprocess.run(["umount", str(null_netns)], timeout=30)
