"""On real podman, conmon and runsc: a gVisor exec's identity from its token, through the
sandbox-node role's runsc-exec wrapper.

Here, as root: the pinned runsc (``CHUTES_GVISOR_TARBALL``, installed by ``tools/gvisor_install.py`` against
the role's pin table) behind the role's ``files/runsc-exec`` (byte for byte but the runsc path), registered by
a containers.conf as the runtime ``runsc``; a gVisor container (``GVISOR_FLAGS`` as podman's
``--runtime-flag``s, the workload init, a real network namespace) in a slot-shaped cgroup
(``/chutes-sandboxes/<key>``, its ``helpers`` and ``pull`` leaves, cgroupfs), every podman spawned as sandboxd
spawns it. Then, in a child interpreter driving sandboxd's own ``Operations`` over a real ``GvisorProcTree``
(``RunscProcSource``, ``RunscRunner``):

* the wrapper records each exec's token beside conmon's pid file, and the root sandboxd takes is the internal
  PID runsc recorded in that session (``runsc ps`` lists it with PPID 0);
* two execs at once are each cancelled with their own tree, and so are two execs whose roots were not seen in
  their windows (attribution forced to miss): the residual of the snapshot attribution (neither attributed,
  ``outcome_unknown``, processes left) cannot occur;
* a timed-out exec and a refused start's sweep leave nothing; a malformed token is refused before runsc runs.

Skipped unless ``CHUTES_TEST_M5A_HOST=1`` and ``CHUTES_GVISOR_TARBALL`` are set, and FAILED (not skipped) on a
missing prerequisite once they are. Function-based.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tarfile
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

VARIABLE = "CHUTES_TEST_M5A_HOST"
TARBALL = os.environ.get("CHUTES_GVISOR_TARBALL")
CGROUP_ROOT = Path("/sys/fs/cgroup")
ROLE = REPO / "ansible/guest/roles/sandbox-node"

CHILD = r"""
import asyncio, json, os, sys, time
from pathlib import Path
from types import SimpleNamespace
repo, key, conf, store, runroot, runsc, runsc_root, cid, flags = sys.argv[1:10]
flags = json.loads(flags)
sys.path[:0] = [repo + "/src/chutes-sandboxd", repo + "/src/chutes-sandbox-common"]
from chutes_sandbox_common import sandbox_session as ss
from chutes_sandboxd import oci_runtime, proctree
from chutes_sandboxd.operations import ExecState, Operations
from chutes_sandboxd.podman import _join_cgroup
from chutes_sandboxd.store import Store

SLOT = Path("/sys/fs/cgroup/chutes-sandboxes") / key
PODMAN = ["podman", "--root", store, "--runroot", runroot, "--cgroup-manager=cgroupfs", "--events-backend=file",
          *flags]
ENV = {"PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin", "LANG": "C.UTF-8",
       "CONTAINERS_CONF_OVERRIDE": conf, "TMPDIR": runroot}
CONTAINER = "sbx-" + key
SLEEPER = {"argv": ["sh", "-c", "sleep 300 & sleep 301 & wait"], "timeout_seconds": 600}


class Adapter:
    # Podman.spawn's form for a gVisor slot: the runtime's flags, then the token, the helpers leaf, a session
    runtime = object()
    paths = SimpleNamespace(root=Path(store))
    cgroup = SLOT
    tokens = []

    def runsc(self, *arguments):
        return [runsc, f"--root={runsc_root}", *ss.GVISOR_FLAGS, *arguments]

    async def spawn(self, *arguments, passthrough=(), child="helpers", stdin=asyncio.subprocess.DEVNULL,
                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, exec_token=None, **_kw):
        token = [oci_runtime.exec_token_flag(exec_token)] if exec_token is not None else []
        self.tokens.append(exec_token)
        return await asyncio.create_subprocess_exec(
            *PODMAN, *token, *arguments, *passthrough, stdin=stdin, stdout=stdout, stderr=stderr, env=ENV,
            preexec_fn=_join_cgroup(SLOT / child / "cgroup.procs"), start_new_session=True)


async def until(predicate, seconds=20.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if predicate():
            return True
        await asyncio.sleep(0.02)
    return False


async def main():
    out = {}
    adapter = Adapter()
    source = proctree.RunscProcSource(adapter)
    source.bind(cid)
    tree = proctree.GvisorProcTree(key, source=source)
    ops = Operations(key, adapter, Store(Path(runroot) / "sandboxd-store"), tree,
                     work_events=lambda: {"oom_kill": 0, "pids_max": 0}, storage_full=lambda: False)
    out["exec_tokens"] = ops.exec_tokens

    def table():
        return {row.pid: (row.ppid, row.pgid) for row in source.ps()}

    idle = [pid for pid, (ppid, _) in table().items() if ppid == 1]
    out["idle"] = len(idle)

    def left():
        # every process but the init (PID 1) and its idle sleep (orphans re-parented to PID 1 count)
        return sorted(pid for pid in table() if pid != 1 and pid not in idle)

    # two execs at once: each root is the internal PID of its own token's session
    states = [ExecState(exec_id=f"two-{n}", accept_seq=1 + n, started=0.0) for n in range(2)]
    tasks = [asyncio.ensure_future(ops.run_exec(s, SLEEPER)) for s in states]
    assert await until(lambda: all(s.root is not None for s in states)), "the roots were never attributed"
    await asyncio.sleep(1)
    rows = table()
    def by_token(token):
        # read here, not through sandboxd's reader: the session whose token record names it, its record
        for session in sorted(source.userdata.iterdir()):
            try:
                if token and (session / "exec_pid.token").read_text() == token:
                    return int((session / "exec_pid.internal").read_text())
            except (OSError, ValueError):
                continue
        return None

    out["two"] = {
        "roots_are_their_records": [by_token(s.token) for s in states] == [s.root for s in states],
        "tokens_recorded": all(by_token(s.token) is not None for s in states),
        "roots_ppid_0": [rows.get(s.root, (None,))[0] for s in states],
        "roots_distinct": states[0].root != states[1].root,
    }
    for s in states:
        await ops.cancel_exec(s)
    outcomes = await asyncio.wait_for(asyncio.gather(*tasks), 60)
    await asyncio.sleep(0.5)
    out["two"].update(statuses=[o["status"] for o in outcomes], left=left())

    # two execs unseen at once (attribution forced to miss): each cancel finds its own by its token
    real = tree.attribute

    async def missed(before, **kwargs):
        return None

    tree.attribute = missed
    states = [ExecState(exec_id=f"unseen-{n}", accept_seq=10 + n, started=0.0) for n in range(2)]
    tasks = [asyncio.ensure_future(ops.run_exec(s, SLEEPER)) for s in states]
    assert await until(lambda: all(s.unseen for s in states)), "never unseen"
    tree.attribute = real
    out["unseen_at_once"] = ops._unseen_execs
    await asyncio.sleep(2)
    for s in states:
        await ops.cancel_exec(s)
    outcomes = await asyncio.wait_for(asyncio.gather(*tasks), 60)
    await asyncio.sleep(0.5)
    out["unseen"] = {"statuses": [o["status"] for o in outcomes], "killed": [s.killed for s in states],
                     "left": left()}

    # a timed-out exec
    s = ExecState(exec_id="timeout", accept_seq=20, started=0.0)
    outcome = await asyncio.wait_for(ops.run_exec(s, {**SLEEPER, "timeout_seconds": 3}), 60)
    await asyncio.sleep(0.5)
    out["timeout"] = {"status": outcome["status"], "killed": s.killed, "left": left()}

    # a refused start (its attribution window cut to nothing): its own late root is swept by its token
    tree.attribute = missed
    data, proc = await ops.start_process({"argv": ["sh", "-c", "sleep 300 & sleep 301 & wait"]})
    tree.attribute = real
    await asyncio.sleep(0.5)
    out["refused"] = {"data": data, "left": left()}
    out["tokens"] = sum(1 for t in adapter.tokens if t)
    print(json.dumps(out))


asyncio.run(main())
"""


def _require() -> None:
    if os.environ.get(VARIABLE) != "1" or not TARBALL:
        pytest.skip(
            f"set {VARIABLE}=1 and CHUTES_GVISOR_TARBALL (root, cgroup v2, podman, conmon, ip)"
        )
    missing = []
    if os.geteuid() != 0:
        missing.append("root")
    if not (CGROUP_ROOT / "cgroup.controllers").exists():
        missing.append("cgroup v2")
    for tool in ("podman", "conmon", "bash", "ip", "busybox"):
        if shutil.which(tool) is None:
            missing.append(tool)
    if missing:
        pytest.fail(f"{VARIABLE}=1 but missing: {', '.join(missing)}")


def _rootfs(path: Path) -> None:
    with tarfile.open(path, "w") as tar:
        for directory in ("bin", "tmp", "proc", "sys", "dev", "etc"):
            info = tarfile.TarInfo(directory)
            info.type, info.mode = tarfile.DIRTYPE, 0o755
            tar.addfile(info)
        tar.add(shutil.which("busybox"), arcname="bin/busybox")
        for name in ("sh", "sleep", "true", "cat"):
            info = tarfile.TarInfo(f"bin/{name}")
            info.type, info.linkname = tarfile.SYMTYPE, "busybox"
            tar.addfile(info)


def test_gvisor_execs_are_identified_by_their_tokens(tmp_path):
    _require()
    import gvisor_install
    from chutes_sandbox import container
    from chutes_sandbox_common import sandbox_session as ss

    defaults = yaml.safe_load((ROLE / "defaults/main.yml").read_text("utf-8"))
    gvisor_install.check_tarball(
        Path(TARBALL),
        defaults["sandbox_gvisor_tarball"]["sha256"],
        defaults["sandbox_gvisor_tarball"]["sha512"],
    )
    bin_dir = tmp_path / "gvisor"
    gvisor_install.install(
        Path(TARBALL),
        gvisor_install.check_pins(defaults["sandbox_gvisor_binaries"]),
        bin_dir,
    )
    runsc = bin_dir / "runsc"
    wrapper = tmp_path / "libexec/runsc-exec"
    wrapper.parent.mkdir()
    text = (ROLE / "files/runsc-exec").read_text("utf-8")
    assert text.count("exec /usr/local/bin/runsc ") == 1
    wrapper.write_text(text.replace("exec /usr/local/bin/runsc ", f"exec {runsc} "))
    wrapper.chmod(0o755)
    conf = tmp_path / "containers.conf"
    conf.write_text(
        f'[containers]\ndefault_sysctls = []\n[engine.runtimes]\nrunsc = ["{wrapper}"]\n'
    )
    key = f"m5gt-{uuid.uuid4().hex[:10]}"
    base = CGROUP_ROOT / "chutes-sandboxes"
    created_base = not base.exists()
    slot = base / key
    for leaf in ("helpers", "pull"):
        (slot / leaf).mkdir(parents=True)
    netns = f"sbx-{key}"
    subprocess.run(["ip", "netns", "add", netns], check=True, timeout=30)
    subprocess.run(
        ["ip", "netns", "exec", netns, "ip", "link", "set", "lo", "up"],
        check=True,
        timeout=30,
    )
    store, runroot = tmp_path / "store", tmp_path / "run"
    runroot.mkdir()
    store.mkdir()
    subprocess.run(
        ["mount", "-t", "tmpfs", "-o", "size=1g,mode=0700", "tmpfs", str(store)],
        check=True,
        timeout=30,
    )
    init_dir = tmp_path / "init"
    init_dir.mkdir()
    shutil.copy2(shutil.which("busybox"), init_dir / "busybox")
    env = {
        "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        "LANG": "C.UTF-8",
        "CONTAINERS_CONF_OVERRIDE": str(conf),
        "TMPDIR": str(runroot),
    }
    flags = ["--runtime=runsc", *(f"--runtime-flag={f[2:]}" for f in ss.GVISOR_FLAGS)]
    podman = [
        "podman",
        "--root",
        str(store),
        "--runroot",
        str(runroot),
        "--cgroup-manager=cgroupfs",
        "--events-backend=file",
        *flags,
    ]

    def run(*argv, check=True):
        def join():
            (slot / "helpers" / "cgroup.procs").write_text(str(os.getpid()))

        return subprocess.run(
            [*podman, *argv],
            env=env,
            capture_output=True,
            timeout=120,
            check=check,
            preexec_fn=join,
        )

    try:
        _rootfs(tmp_path / "rootfs.tar")
        run("import", str(tmp_path / "rootfs.tar"), "localhost/m5gt:test")
        run(
            "run",
            "-d",
            "--name",
            f"sbx-{key}",
            f"--cgroup-parent=/chutes-sandboxes/{key}",
            "--cgroupns=private",
            f"--network=ns:/run/netns/{netns}",
            "--oom-score-adj=0",
            f"--mount=type=bind,source={init_dir / 'busybox'},"
            f"destination={container.RUNC_INIT_DESTINATION},ro=true",
            f"--entrypoint={container.RUNC_INIT_DESTINATION}",
            "localhost/m5gt:test",
            *container.GVISOR_INIT_COMMAND,
        )
        cid = (
            run("container", "inspect", "--format", "{{.Id}}", f"sbx-{key}")
            .stdout.decode()
            .strip()
        )
        # podman's runsc state root (/var/run/runsc; a custom runroot may move it)
        runsc_root = next(
            (
                str(root)
                for root in (
                    Path("/var/run/runsc"),
                    Path("/run/runsc"),
                    runroot / "runsc",
                )
                if subprocess.run(
                    [str(runsc), f"--root={root}", "state", cid],
                    capture_output=True,
                    timeout=30,
                ).returncode
                == 0
            ),
            None,
        )
        assert runsc_root is not None, "runsc's state root was not found"
        # a malformed token is refused before runsc runs
        bad = run(
            "--runtime-flag=chutes-exec=0123", "exec", f"sbx-{key}", "true", check=False
        )
        assert bad.returncode != 0
        plain = run("exec", f"sbx-{key}", "true", check=False)
        assert plain.returncode == 0, plain.stderr.decode()
        done = subprocess.run(
            [
                sys.executable,
                "-I",
                "-c",
                CHILD,
                str(REPO),
                key,
                str(conf),
                str(store),
                str(runroot),
                str(runsc),
                runsc_root,
                cid,
                json.dumps(flags),
            ],
            capture_output=True,
            timeout=900,
            env=env,
        )
        assert done.returncode == 0, done.stderr.decode()[-4000:]
        result = json.loads(done.stdout.decode().strip().splitlines()[-1])
        print(json.dumps(result, indent=1))
        assert result["exec_tokens"] is True and result["idle"] == 1
        two = result["two"]
        assert two["roots_are_their_records"] and two["tokens_recorded"], two
        assert two["roots_ppid_0"] == [0, 0] and two["roots_distinct"], two
        assert two["statuses"] == ["cancelled", "cancelled"] and two["left"] == [], two
        assert result["unseen_at_once"] == 2
        assert result["unseen"] == {
            "statuses": ["cancelled", "cancelled"],
            "killed": [True, True],
            "left": [],
        }, result["unseen"]
        assert result["timeout"] == {"status": "timed_out", "killed": True, "left": []}
        assert result["refused"] == {"data": {"status": "outcome_unknown"}, "left": []}
        assert result["tokens"] >= 6
    finally:
        run("rm", "-f", "-t", "0", f"sbx-{key}", check=False)
        run("rmi", "-f", "localhost/m5gt:test", check=False)
        subprocess.run(["umount", "-l", str(store)], timeout=30)
        subprocess.run(["ip", "netns", "delete", netns], timeout=30)
        for directory in sorted(slot.glob("**/"), key=lambda p: -len(p.parts)):
            try:
                directory.rmdir()
            except OSError:
                pass
        for directory in (slot,) + ((base,) if created_base else ()):
            try:
                directory.rmdir()
            except OSError:
                pass
