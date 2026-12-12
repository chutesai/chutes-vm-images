"""On real podman, conmon and runc: a runc exec's identity from runc's own pid file through
the sandbox-node role's runtime wrapper.

Here, as root: a containers.conf registers the role's ``files/runc-exec`` (byte for byte) as the runtime
``runc``; a container from a local busybox root runs in a slot-shaped cgroup (``/chutes-sandboxes/<key>``,
its ``helpers`` and ``pull`` leaves, cgroupfs, ``--cgroupns=private``), every podman spawned as sandboxd
spawns it (joined to the slot's ``helpers`` leaf, a new session). Then, in a child interpreter driving
sandboxd's own ``Operations`` over the real ``ProcTree``:

* the wrapper records each exec's token beside conmon's pid file, and the root sandboxd takes is the
  process runc's ``exec_pid`` names (the exec's shell, parented to its conmon), never a setup stage;
* cancels of a sleeper exec (``sh -c 'sleep 300 & sleep 301 & wait'``: busybox's sh), alone, two at once and
  in rounds right after the start, are each ``cancelled`` and leave no process of theirs in the container;
* a refused start's sweep and a timed-out exec leave none either;
* the container's ``.OCIRuntime`` still reads ``runc``, its init (the measured busybox as Harbor's
  ``sh -c``, as every runc workload container's) and the init's idle sleep
  are set to oom_score_adj -1000 by ``protect_main`` (choom) as begin does, a podman exec without a
  token passes through, and one with a malformed token is refused before runc runs;
* The workload first makes a FIFO named ``exec_pid.token`` in its /dev/shm (podman's
  ``userdata/shm``); every exec above is still attributed, and nothing blocks on the FIFO;
* A runc call still pending when its late look's bound ends is ended. The runtime is
  swapped for a stand-in that, for a token's ``exec``, sleeps 60 s before it runs the role's wrapper
  (a runtime call that hangs); the bound is cut to 2 s. A cancel of such an exec is
  ``outcome_unknown``, and right after it no process of the slot's leaves names its token, the
  stand-in's sleep is gone, and no process of the exec ever starts.

Skipped unless ``CHUTES_TEST_RUNC_EXEC_IDENTITY=1``, and FAILED (not skipped) on a missing prerequisite once
it is set (root; a writable cgroup v2 hierarchy; podman, conmon, /usr/bin/runc, /usr/bin/busybox, choom,
the measured busybox at ``container.RUNC_INIT_PATH``).
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
import tarfile
import uuid
from pathlib import Path

import pytest
from chutes_sandbox import container

REPO = Path(__file__).resolve().parents[2]
VARIABLE = "CHUTES_TEST_RUNC_EXEC_IDENTITY"
CGROUP_ROOT = Path("/sys/fs/cgroup")
WRAPPER = REPO / "ansible/guest/roles/sandbox-node/files/runc-exec"

CHILD = r"""
import asyncio, json, os, sys, time
from pathlib import Path
from types import SimpleNamespace
repo, key, conf, store, runroot, wrapper = sys.argv[1:7]
sys.path[:0] = [repo + "/src/chutes-sandboxd", repo + "/src/chutes-sandbox-common"]
from chutes_sandboxd import oci_runtime, proctree
from chutes_sandboxd import operations as operations_module
from chutes_sandboxd.operations import ExecState, Operations
from chutes_sandboxd.podman import _join_cgroup
from chutes_sandboxd.store import Store

SLOT = Path("/sys/fs/cgroup/chutes-sandboxes") / key
PODMAN = ["podman", "--root", store, "--runroot", runroot, "--cgroup-manager=cgroupfs", "--events-backend=file"]
ENV = {"PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin", "LANG": "C.UTF-8",
       "CONTAINERS_CONF_OVERRIDE": conf, "TMPDIR": runroot}
CONTAINER = "sbx-" + key
IDLE = []  # the init's idle sleep, never a process an exec left
SLEEPER = {"argv": ["sh", "-c", "sleep 300 & sleep 301 & wait"], "timeout_seconds": 600}


class Adapter:
    # Podman.spawn's form: the token as podman's global runtime flag, the slot's helpers leaf, a new session
    runtime = None
    paths = SimpleNamespace(root=Path(store))
    tokens = []

    async def spawn(self, *arguments, passthrough=(), child="helpers", stdin=asyncio.subprocess.DEVNULL,
                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, exec_token=None, **_kw):
        flags = [oci_runtime.exec_token_flag(exec_token)] if exec_token is not None else []
        self.tokens.append(exec_token)
        return await asyncio.create_subprocess_exec(
            *PODMAN, *flags, *arguments, *passthrough, stdin=stdin, stdout=stdout, stderr=stderr, env=ENV,
            preexec_fn=_join_cgroup(SLOT / child / "cgroup.procs"), start_new_session=True)

    async def spawn_helper(self, argv):
        return await asyncio.create_subprocess_exec(
            *argv, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            env={"PATH": ENV["PATH"]}, preexec_fn=_join_cgroup(SLOT / "helpers" / "cgroup.procs"),
            start_new_session=True)


def comm(pid):
    try:
        return Path(f"/proc/{pid}/comm").read_text().strip()
    except OSError:
        return None


def cmdline(pid):
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return None


def leaf_named(token):
    # the processes of the slot's pull and helpers leaves whose argv names the token (read here, not by ProcTree)
    named = []
    for leaf in ("pull", "helpers"):
        try:
            pids = (SLOT / leaf / "cgroup.procs").read_text().split()
        except OSError:
            continue
        named += [int(p) for p in pids if f"--chutes-exec={token}".encode() in (cmdline(p) or b"").split(b"\0")]
    return sorted(named)


def slot_pids():
    pids = set()
    for procs in SLOT.rglob("cgroup.procs"):
        try:
            pids.update(int(p) for p in procs.read_text().split())
        except (OSError, ValueError):
            continue
    return pids


def ppid(pid):
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        return int(stat[stat.rfind(")") + 2:].split()[1])
    except (OSError, ValueError, IndexError):
        return None


def sleepers(tree):
    return sorted(p for p in tree.container_pids() if comm(p) == "sleep" and p not in (tree.main_pid, *IDLE))


async def until(predicate, seconds=10.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if predicate():
            return True
        await asyncio.sleep(0.01)
    return False


async def main():
    out = {}
    adapter = Adapter()
    tree = proctree.ProcTree(key)
    inspect = await asyncio.create_subprocess_exec(
        *PODMAN, "container", "inspect", "--format", "{{.State.Pid}} {{.OCIRuntime}}", CONTAINER,
        stdout=asyncio.subprocess.PIPE, env=ENV)
    pid, runtime = (await inspect.communicate())[0].decode().split()
    tree.main_pid = int(pid)
    out["oci_runtime"] = runtime
    out["init_score"] = await proctree.protect_main(tree.main_pid, f"/chutes-sandboxes/{key}", adapter.spawn_helper)
    IDLE.extend(proctree.init_children(tree.main_pid, f"/chutes-sandboxes/{key}"))
    out["init_comm"] = comm(tree.main_pid)
    out["idle"] = [(comm(p), int(Path(f"/proc/{p}/oom_score_adj").read_text())) for p in IDLE]
    ops = Operations(key, adapter, Store(Path(runroot) / "sandboxd-store"), tree,
                     work_events=lambda: {"oom_kill": 0, "pids_max": 0}, storage_full=lambda: False)

    # one exec: its root is runc's pid file's process for its token
    state = ExecState(exec_id="one", accept_seq=1, started=0.0)
    task = asyncio.ensure_future(ops.run_exec(state, SLEEPER))
    assert await until(lambda: state.root is not None), "the root was never attributed"
    session = oci_runtime.runc_exec_session(Path(store), state.token)
    out["one"] = {
        "token_recorded": session is not None and (session / "exec_pid.token").read_text() == state.token,
        "root_is_runcs_pid": int((session / "exec_pid").read_text()) == state.root,
        "root_comm": comm(state.root), "root_parent": comm(ppid(state.root)),
        "sleepers_before": len(sleepers(tree)),
    }
    await asyncio.wait_for(until(lambda: len(sleepers(tree)) == 2), 10)
    await ops.cancel_exec(state)
    outcome = await asyncio.wait_for(task, 30)
    out["one"].update(status=outcome["status"], killed=state.killed, left=sleepers(tree))

    # two at once, each cancelled
    states = [ExecState(exec_id=f"two-{n}", accept_seq=2 + n, started=0.0) for n in range(2)]
    tasks = [asyncio.ensure_future(ops.run_exec(s, SLEEPER)) for s in states]
    assert await until(lambda: all(s.root is not None for s in states) and len(sleepers(tree)) == 4)
    for s in states:
        await ops.cancel_exec(s)
    outcomes = await asyncio.wait_for(asyncio.gather(*tasks), 30)
    out["two"] = {"statuses": [o["status"] for o in outcomes], "roots_distinct": states[0].root != states[1].root,
                  "left": sleepers(tree)}

    # rounds: a cancel right after the start (no wait for the root)
    statuses = []
    for n in range(int(os.environ.get("RUNC_ROUNDS", "20"))):
        s = ExecState(exec_id=f"r-{n}", accept_seq=10 + n, started=0.0)
        t = asyncio.ensure_future(ops.run_exec(s, SLEEPER))
        await asyncio.sleep(0.05 * (n % 4))
        await ops.cancel_exec(s)
        statuses.append((await asyncio.wait_for(t, 30))["status"])
        await asyncio.sleep(0.3)
    out["rounds"] = {"statuses": sorted(set(statuses)), "count": len(statuses), "left": sleepers(tree)}

    # a timed-out exec
    s = ExecState(exec_id="timeout", accept_seq=100, started=0.0)
    outcome = await asyncio.wait_for(ops.run_exec(s, {**SLEEPER, "timeout_seconds": 1}), 30)
    await asyncio.sleep(0.3)
    out["timeout"] = {"status": outcome["status"], "killed": s.killed, "left": sleepers(tree)}

    # a refused start (its attribution window cut to nothing): its own late root is swept by its token
    real = tree.attribute

    async def missed(before, **kwargs):
        return None

    tree.attribute = missed
    data, proc = await ops.start_process({"argv": ["sh", "-c", "sleep 300 & sleep 301 & wait"]})
    tree.attribute = real
    await asyncio.sleep(0.3)
    out["refused"] = {"data": data, "left": sleepers(tree)}

    # A runtime call that hangs (the stand-in sleeps 60 s for a token's exec) is ended at the bound
    real_wrapper = wrapper + ".real"
    os.rename(wrapper, real_wrapper)
    with open(wrapper + ".new", "w") as stand_in:
        stand_in.write('#!/bin/bash\ncase " $* " in *" --chutes-exec="*" exec "*) /bin/sleep 60 < /dev/null ;; esac\n'
                       f'exec {real_wrapper} "$@"\n')
    os.chmod(wrapper + ".new", 0o755)
    os.rename(wrapper + ".new", wrapper)
    operations_module.LATE_ROOT_PENDING_SECONDS = 2.0
    try:
        s = ExecState(exec_id="pending", accept_seq=200, started=0.0)
        t = asyncio.ensure_future(ops.run_exec(s, SLEEPER))
        assert await until(lambda: s.unseen, 15), "the hanging call was never unseen"
        pending_before = bool(leaf_named(s.token))
        began = time.monotonic()
        await ops.cancel_exec(s)
        outcome = await asyncio.wait_for(t, 30)
        took = time.monotonic() - began
        # The call's processes were SIGKILLed as the outcome returned; give them a
        # moment to exit (bounded) before reading which still name the token
        await until(lambda: not leaf_named(s.token), 2.0)
        named = leaf_named(s.token)
        stand_in_sleeps = [p for p in slot_pids() if cmdline(p) == b"/bin/sleep\x0060\x00"]
        await asyncio.sleep(3)
        out["pending"] = {"pending_before": pending_before, "status": outcome["status"], "killed": s.killed,
                          "took_at_least_bound": took >= 2.0, "took_under_15": took < 15,
                          "named_after": named, "stand_in_sleeps": stand_in_sleeps,
                          "pending_after": bool(leaf_named(s.token)), "left": sleepers(tree)}
    finally:
        os.rename(real_wrapper, wrapper)
    out["tokens"] = sum(1 for t in adapter.tokens if t)
    print(json.dumps(out))


asyncio.run(main())
"""


def _require() -> None:
    if os.environ.get(VARIABLE) != "1":
        pytest.skip(
            f"set {VARIABLE}=1 (root, cgroup v2, podman, conmon, /usr/bin/runc, busybox, choom)"
        )
    missing = []
    if os.geteuid() != 0:
        missing.append("root")
    if not (CGROUP_ROOT / "cgroup.controllers").exists():
        missing.append("cgroup v2")
    for tool in ("podman", "conmon", "choom", "bash"):
        if shutil.which(tool) is None:
            missing.append(tool)
    for path in ("/usr/bin/runc", "/usr/bin/busybox", container.RUNC_INIT_PATH):
        if not os.access(path, os.X_OK):
            missing.append(path)
    if missing:
        pytest.fail(f"{VARIABLE}=1 but missing: {', '.join(missing)}")


def _rootfs(path: Path) -> None:
    """A busybox root (the static busybox, its sh and sleep links), as an image tar."""
    with tarfile.open(path, "w") as tar:
        for directory in ("bin", "tmp", "proc", "sys", "dev", "etc"):
            info = tarfile.TarInfo(directory)
            info.type, info.mode = tarfile.DIRTYPE, 0o755
            tar.addfile(info)
        tar.add("/usr/bin/busybox", arcname="bin/busybox")
        for name in ("sh", "sleep", "true", "mkfifo"):
            info = tarfile.TarInfo(f"bin/{name}")
            info.type, info.linkname = tarfile.SYMTYPE, "busybox"
            tar.addfile(info)


def test_runc_execs_are_identified_by_runcs_own_pid_file(tmp_path):
    _require()
    key = f"m4rc-{uuid.uuid4().hex[:10]}"
    base = CGROUP_ROOT / "chutes-sandboxes"
    created_base = not base.exists()
    slot = base / key
    for leaf in ("helpers", "pull"):
        (slot / leaf).mkdir(parents=True)
    store, runroot = tmp_path / "store", tmp_path / "run"
    runroot.mkdir()
    # the store on a tmpfs of its own, as a slot's (overlay needs a backing file system that is not overlayfs)
    store.mkdir()
    subprocess.run(
        ["mount", "-t", "tmpfs", "-o", "size=1g,mode=0700", "tmpfs", str(store)],
        check=True,
        timeout=30,
    )
    wrapper = tmp_path / "libexec/runc-exec"
    wrapper.parent.mkdir()
    shutil.copyfile(WRAPPER, wrapper)
    wrapper.chmod(0o755)
    conf = tmp_path / "containers.conf"
    conf.write_text(
        f'[containers]\ndefault_sysctls = []\n[engine.runtimes]\nrunc = ["{wrapper}"]\n'
    )
    env = {
        "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        "LANG": "C.UTF-8",
        "CONTAINERS_CONF_OVERRIDE": str(conf),
        "TMPDIR": str(runroot),
    }
    podman = [
        "podman",
        "--root",
        str(store),
        "--runroot",
        str(runroot),
        "--cgroup-manager=cgroupfs",
        "--events-backend=file",
    ]

    def run(*argv, check=True, cgroup_leaf=True):
        def join():
            (slot / "helpers" / "cgroup.procs").write_text(str(os.getpid()))

        return subprocess.run(
            [*podman, *argv],
            env=env,
            capture_output=True,
            timeout=120,
            check=check,
            preexec_fn=join if cgroup_leaf else None,
        )

    try:
        _rootfs(tmp_path / "rootfs.tar")
        run("import", str(tmp_path / "rootfs.tar"), "localhost/m4rc:test")
        run(
            "run",
            "-d",
            "--name",
            f"sbx-{key}",
            f"--cgroup-parent=/chutes-sandboxes/{key}",
            "--cgroupns=private",
            "--network=none",
            "--oom-score-adj=0",
            container.RUNC_INIT_BIND,
            f"--entrypoint={container.RUNC_INIT_DESTINATION}",
            "localhost/m4rc:test",
            *container.RUNC_INIT_COMMAND,
        )
        # a podman exec without a token passes through the wrapper; one with a malformed token is refused
        plain = run("exec", f"sbx-{key}", "true", check=False)
        assert plain.returncode == 0, plain.stderr.decode()
        bad = run(
            "--runtime-flag=chutes-exec=0123", "exec", f"sbx-{key}", "true", check=False
        )
        assert bad.returncode != 0
        # The workload makes a FIFO named like a token record in its /dev/shm
        fifo = run(
            "exec", f"sbx-{key}", "mkfifo", "/dev/shm/exec_pid.token", check=False
        )
        assert fifo.returncode == 0, fifo.stderr.decode()
        cid = run("container", "inspect", "--format", "{{.Id}}", f"sbx-{key}")
        shm = (
            store / "overlay-containers" / cid.stdout.decode().strip() / "userdata/shm"
        )
        assert stat.S_ISFIFO(os.lstat(shm / "exec_pid.token").st_mode)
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
                str(wrapper),
            ],
            capture_output=True,
            timeout=int(os.environ.get("RUNC_CHILD_TIMEOUT", "600")),
            env={**env, "RUNC_ROUNDS": os.environ.get("RUNC_ROUNDS", "20")},
        )
        assert done.returncode == 0, done.stderr.decode()[-4000:]
        result = json.loads(done.stdout.decode().strip().splitlines()[-1])
        print(json.dumps(result, indent=1))
        assert result["oci_runtime"] == "runc"
        assert result["init_score"] == -1000
        assert result["init_comm"] == "sh"
        assert result["idle"] == [["sleep", -1000]]
        one = result["one"]
        assert one["token_recorded"] and one["root_is_runcs_pid"]
        assert one["root_comm"] == "sh" and one["root_parent"] in ("conmon", "runc")
        assert one["status"] == "cancelled" and one["killed"] and one["left"] == []
        assert result["two"] == {
            "statuses": ["cancelled", "cancelled"],
            "roots_distinct": True,
            "left": [],
        }
        rounds = result["rounds"]
        assert rounds["left"] == [] and set(rounds["statuses"]) <= {"cancelled"}, rounds
        assert result["timeout"] == {"status": "timed_out", "killed": True, "left": []}
        assert result["refused"] == {"data": {"status": "outcome_unknown"}, "left": []}
        assert result["pending"] == {
            "pending_before": True,
            "status": "outcome_unknown",
            "killed": False,
            "took_at_least_bound": True,
            "took_under_15": True,
            "named_after": [],
            "stand_in_sleeps": [],
            "pending_after": False,
            "left": [],
        }, result["pending"]
        assert result["tokens"] >= 4 + int(os.environ.get("RUNC_ROUNDS", "20"))
    finally:
        run("rm", "-f", "-t", "0", f"sbx-{key}", check=False)
        run("rmi", "-f", "localhost/m4rc:test", check=False)
        subprocess.run(["umount", "-l", str(store)], timeout=30)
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
