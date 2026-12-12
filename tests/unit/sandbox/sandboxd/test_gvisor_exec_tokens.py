"""A gVisor exec is bound by token, as a runc exec is.

Before, a gVisor exec was attributed by snapshot (the earlier rule: the one new internal PID record in
its window), so two execs unseen at once were neither attributed: a cancel of either was
``outcome_unknown`` and its processes ran on until the close. Now each gVisor ``podman exec``
carries its own token (``--runtime-flag=chutes-exec=<token>``), the measured runsc-exec wrapper
writes it beside conmon's pid file (``exec_pid.token``) before it adds ``--internal-pid-file``, and
the exec's root is the internal PID recorded in the session its token names
(``GvisorProcTree.take_token_root``). Here: the wrapper (bash, its runsc replaced by a recorder),
the record reader, and ``Operations`` over a ``GvisorProcTree`` with a fake runsc
(``test_gvisor_proctree``'s). Function-based tests.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import signal
import subprocess
from pathlib import Path

import pytest
from chutes_sandboxd import oci_runtime
from chutes_sandboxd import operations as operations_module
from chutes_sandboxd.operations import ExecState, Operations
from chutes_sandboxd.proctree import GvisorProcTree, RunscProcSource
from chutes_sandboxd.store import Store

from . import test_gvisor_proctree as gp

REPO = Path(__file__).resolve().parents[4]
WRAPPER = REPO / "ansible/guest/roles/sandbox-node/files/runsc-exec"
TOKEN = "0123456789abcdef0123456789abcdef"
OTHER = "fedcba9876543210fedcba9876543210"
SANDBOX_ID = gp.SANDBOX_ID
CONTAINER_ID = gp.CONTAINER_ID
SLEEPER = {"argv": ["sh", "-c", "sleep 300 & sleep 301; wait"], "timeout_seconds": 600}


# the wrapper ----------------------------------------------------------------------------------------


def _wrapper(tmp_path) -> tuple[Path, Path]:
    """The role's wrapper with its runsc replaced by a recorder (one argument per line)."""
    recorder = tmp_path / "runsc"
    log = tmp_path / "argv.log"
    recorder.write_text(f'#!/bin/sh\nprintf "%s\\n" "$@" > {log}\n')
    recorder.chmod(0o755)
    wrapper = tmp_path / "runsc-exec"
    text = WRAPPER.read_text("utf-8")
    assert text.count("exec /usr/local/bin/runsc ") == 1
    wrapper.write_text(text.replace("exec /usr/local/bin/runsc ", f"exec {recorder} "))
    wrapper.chmod(0o755)
    return wrapper, log


def _call(wrapper: Path, log: Path, *argv: str) -> tuple[int, list[str] | None, str]:
    log.unlink(missing_ok=True)
    result = subprocess.run(
        [shutil.which("bash"), str(wrapper), *argv],
        capture_output=True,
        text=True,
        timeout=30,
        env={},
    )
    ran = log.read_text().splitlines() if log.exists() else None
    return result.returncode, ran, result.stderr


FLAGS = ["--root=/var/run/runsc", "--platform=systrap", "--network=host"]


def _exec(pid: Path, *more: str) -> list[str]:
    return [
        "exec",
        "--pid-file",
        str(pid),
        "--process",
        "/x/p",
        "--detach",
        *more,
        "cid",
    ]


def test_the_wrapper_records_the_token_and_runs_runsc_without_it(tmp_path):
    wrapper, log = _wrapper(tmp_path)
    session = tmp_path / ("a" * 64)
    session.mkdir()
    pid = session / "exec_pid"
    rc, ran, _ = _call(wrapper, log, *FLAGS, f"--chutes-exec={TOKEN}", *_exec(pid))
    assert rc == 0
    assert ran == [
        *FLAGS,
        "exec",
        f"--internal-pid-file={pid}.internal",
        *_exec(pid)[1:],
    ]
    assert (session / "exec_pid.token").read_text() == TOKEN


def test_the_wrapper_drops_a_token_on_another_subcommand(tmp_path):
    wrapper, log = _wrapper(tmp_path)
    for argv in (
        ["state", "cid"],
        ["kill", "--pid=3", "cid", "KILL"],
        ["delete", "--force", "cid"],
    ):
        rc, ran, _ = _call(wrapper, log, *FLAGS, f"--chutes-exec={TOKEN}", *argv)
        assert rc == 0 and ran == [*FLAGS, *argv], argv
    assert not list(tmp_path.rglob("*.token"))


@pytest.mark.parametrize(
    "case",
    [
        "malformed",
        "repeated",
        "uppercase",
        "no subcommand",
        "no pid file",
        "another pid file",
        "internal named",
        "exec_pid on kill",
        "record exists",
        "record is a link",
    ],
)
def test_the_wrapper_refuses_a_token_it_cannot_bind_and_runs_nothing(tmp_path, case):
    """Exit 125 and runsc never runs: a malformed, repeated or uppercase token, a token whose
    subcommand is not identified, an exec without conmon's exec_pid pid file (or with an internal
    pid file already named), an exec_pid pid file on another subcommand, a record that exists.
    """
    wrapper, log = _wrapper(tmp_path)
    session = tmp_path / ("b" * 64)
    session.mkdir()
    pid = session / "exec_pid"
    token = [f"--chutes-exec={TOKEN}"]
    argv = [*FLAGS, *token, *_exec(pid)]
    if case == "malformed":
        argv = [*FLAGS, "--chutes-exec=0123", *_exec(pid)]
    elif case == "repeated":
        argv = [*FLAGS, *token, f"--chutes-exec={OTHER}", *_exec(pid)]
    elif case == "uppercase":
        argv = [*FLAGS, f"--chutes-exec={TOKEN.upper()}", *_exec(pid)]
    elif case == "no subcommand":
        argv = [*FLAGS, *token, "--version"]
    elif case == "no pid file":
        argv = [*FLAGS, *token, "exec", "--process", "/x/p", "cid"]
    elif case == "another pid file":
        argv = [*FLAGS, *token, *_exec(session / "other")]
    elif case == "internal named":
        argv = [*FLAGS, *token, *_exec(pid, f"--internal-pid-file={pid}.x")]
    elif case == "exec_pid on kill":
        argv = [*FLAGS, *token, "kill", "--pid-file", str(pid), "cid", "KILL"]
    elif case == "record exists":
        (session / "exec_pid.token").write_text(OTHER)
    elif case == "record is a link":
        os.symlink(tmp_path / "elsewhere", session / "exec_pid.token")
    rc, ran, err = _call(wrapper, log, *argv)
    assert rc == 125 and ran is None, (rc, ran, err)
    assert err.startswith("runsc-exec: refused:")
    if case == "record exists":
        assert (session / "exec_pid.token").read_text() == OTHER
    if case == "record is a link":
        assert not (tmp_path / "elsewhere").exists()


def test_a_call_without_a_token_is_as_before(tmp_path):
    """Every call without a token reaches runsc as before (``test_gvisor_role`` holds the rest):
    an exec gets the internal pid file, nothing is written."""
    wrapper, log = _wrapper(tmp_path)
    pid = tmp_path / ("c" * 64) / "exec_pid"
    pid.parent.mkdir()
    rc, ran, _ = _call(wrapper, log, *FLAGS, *_exec(pid))
    assert rc == 0
    assert ran == [
        *FLAGS,
        "exec",
        f"--internal-pid-file={pid}.internal",
        *_exec(pid)[1:],
    ]
    assert not (pid.parent / "exec_pid.token").exists()


# the record ------------------------------------------------------------------------------------------


def test_the_token_names_its_session_and_its_internal_pid(tmp_path):
    userdata = tmp_path / "userdata"
    for name, token, pid in (("a", OTHER, 3), ("b", TOKEN, 6), ("c", None, 9)):
        session = userdata / (name * 64)
        session.mkdir(parents=True)
        (session / "exec_pid.internal").write_text(f"{pid}\n")
        if token is not None:
            (session / "exec_pid.token").write_text(token)
    assert oci_runtime.gvisor_exec_pid(userdata, TOKEN) == ("b" * 64, 6)
    assert oci_runtime.gvisor_exec_pid(userdata, OTHER) == ("a" * 64, 3)
    assert oci_runtime.gvisor_exec_pid(userdata, "not a token") is None
    (userdata / ("b" * 64) / "exec_pid.internal").unlink()
    assert (
        oci_runtime.gvisor_exec_pid(userdata, TOKEN) is None
    )  # runsc has not written it
    shm = userdata / "shm"
    shm.mkdir()
    (shm / "exec_pid.token").write_text(OTHER)
    os.mkfifo(userdata / ("d" * 64 + "x"))
    assert oci_runtime.gvisor_exec_pid(userdata, OTHER) == ("a" * 64, 3)


# operations over a gVisor tree ------------------------------------------------------------------------


class GWorld:
    """A gVisor slot for ``Operations``: the fake runsc of ``test_gvisor_proctree`` (the container's
    sandbox processes and its sessions' internal PID records), the slot's ``helpers`` leaf and an
    emulated /proc for the host processes that name a token (each exec's conmon)."""

    def __init__(self, tmp_path):
        self.runsc, _ = gp.world(tmp_path)
        self.proc = tmp_path / "proc"
        self.slot = tmp_path / "cgroup" / "chutes-sandboxes" / SANDBOX_ID
        for leaf in ("pull", "helpers"):
            (self.slot / leaf).mkdir(parents=True)
        self.conmons: dict[str, int] = {}
        self.alive: set[int] = set()
        self.delivered: list[int] = []
        self._next = 900
        self._write()
        source = RunscProcSource(gp.FakePodman(tmp_path / "store"), runner=self.runsc)
        source.bind(CONTAINER_ID)
        self.tree = GvisorProcTree(
            SANDBOX_ID,
            source=source,
            cgroup_root=tmp_path / "cgroup",
            proc_root=self.proc,
            open_handle=self.open_handle,
            signal_handle=self.signal_handle,
            close_handle=lambda handle: None,
            sleep=lambda _s: asyncio.sleep(0),
        )

    def _write(self):
        (self.slot / "helpers" / "cgroup.procs").write_text(
            "".join(f"{pid}\n" for pid in sorted(self.alive))
        )

    def conmon(self, token):
        self._next += 1
        pid = self._next
        directory = self.proc / str(pid)
        directory.mkdir(parents=True)
        (directory / "stat").write_text(
            f"{pid} (conmon) S 1 " + " ".join(["0"] * 17) + "\n"
        )
        (directory / "cmdline").write_bytes(
            b"conmon\0--runtime-arg\0" + f"--chutes-exec={token}".encode() + b"\0"
        )
        self.alive.add(pid)
        self.conmons[token] = pid
        self._write()

    def end_conmon(self, token):
        pid = self.conmons.get(token)
        if pid in self.alive:
            self.alive.discard(pid)
            (self.proc / str(pid) / "cmdline").write_bytes(b"")
            self._write()

    def open_handle(self, pid):
        if pid not in self.alive:
            raise ProcessLookupError(3, "No such process")
        return pid

    def signal_handle(self, pid, sig):
        if pid not in self.alive:
            raise ProcessLookupError(3, "No such process")
        if sig == signal.SIGKILL:
            self.delivered.append(pid)
            self.alive.discard(pid)
            (self.proc / str(pid) / "cmdline").write_bytes(b"")
            self._write()
            if self.on_kill is not None:
                self.on_kill(pid)

    on_kill = None

    def record(self, token, session, pid, children=()):
        """runsc started the exec: its process (and children) in the sandbox, the session's
        internal PID record and the wrapper's token record."""
        self.runsc.process(pid, 0)
        for child in children:
            self.runsc.process(child, pid, pid)
        self.runsc.exec_record(session, pid)
        (self.runsc.userdata / session / oci_runtime.EXEC_TOKEN_FILE).write_text(token)


class GHelper:
    def __init__(self):
        self.stdout, self.stderr = asyncio.StreamReader(), asyncio.StreamReader()
        self.returncode = None
        self.done = asyncio.Event()
        self.killed = False

    def end(self, rc):
        if self.returncode is None:
            self.returncode = rc
            self.stdout.feed_eof()
            self.stderr.feed_eof()
            self.done.set()

    def kill(self):
        self.killed = True
        self.end(-9)

    async def wait(self):
        await self.done.wait()
        return self.returncode


class GSpawner:
    """A gVisor podman's ``spawn``: a helper per call; the call's conmon names its token at once
    (runsc has not recorded the exec yet: it is unseen)."""

    runtime = object()

    def __init__(self, world: GWorld, tmp_path):
        self.world = world
        self.helpers: list[GHelper] = []
        self.tokens: list[str | None] = []
        self.paths = type("Paths", (), {"root": tmp_path / "store"})()

    async def spawn(self, *arguments, passthrough=(), exec_token=None, **_kw):
        helper = GHelper()
        self.helpers.append(helper)
        self.tokens.append(exec_token)
        if exec_token is not None:
            self.world.conmon(exec_token)
        return helper


def _operations(world, spawner, tmp_path) -> Operations:
    return Operations(
        SANDBOX_ID,
        spawner,
        Store(tmp_path / "opstore"),
        world.tree,
        work_events=lambda: {"oom_kill": 0, "pids_max": 0},
        storage_full=lambda: False,
    )


async def _unseen(state, rounds=4000):
    for _ in range(rounds):
        await asyncio.sleep(0)
        if state.unseen:
            return
    raise AssertionError("never unseen")


@pytest.mark.asyncio
async def test_two_gvisor_execs_unseen_at_once_are_each_cancelled_with_their_own_tree(
    tmp_path,
):
    """The residual: two gVisor execs whose records appear only after both windows. Each cancel
    takes the root its own token's session records and kills that tree through runsc; neither
    touches the other's. Under snapshot attribution neither was attributed (``outcome_unknown``).
    """
    world = GWorld(tmp_path)
    spawner = GSpawner(world, tmp_path)
    ops = _operations(world, spawner, tmp_path)
    assert ops.exec_tokens
    states = [ExecState(exec_id=f"g{n}", accept_seq=n, started=0.0) for n in range(2)]
    tasks = [asyncio.ensure_future(ops.run_exec(s, SLEEPER)) for s in states]
    for state in states:
        await _unseen(state)
    assert ops._unseen_execs == 2
    a, b = spawner.tokens
    world.record(b, "b" * 64, 6, children=[7])
    world.record(a, "a" * 64, 3, children=[4, 5])
    await ops.cancel_exec(states[0])
    outcome = await asyncio.wait_for(tasks[0], 10)
    assert outcome["status"] == "cancelled" and states[0].root == 3
    assert world.runsc.kills() == [5, 4, 3]
    assert {6, 7} <= set(world.runsc.rows)
    await ops.cancel_exec(states[1])
    outcome = await asyncio.wait_for(tasks[1], 10)
    assert outcome["status"] == "cancelled" and states[1].root == 6
    assert world.runsc.kills() == [5, 4, 3, 7, 6]


@pytest.mark.asyncio
async def test_a_gvisor_record_without_its_token_is_never_taken(tmp_path):
    """Another exec's record (an internal copier's, or a session whose token record names another
    token) is never taken for this exec, whatever appears in its window."""
    world = GWorld(tmp_path)
    world.runsc.process(3, 0)
    world.runsc.exec_record("a" * 64, 3)  # a record with no token record
    world.record(OTHER, "b" * 64, 6)
    tree = world.tree
    assert tree.take_token_root(TOKEN, None) is None
    assert tree.take_token_root(OTHER, None) == 6
    assert tree.take_token_root(OTHER, None) is None  # held already
    assert tree.identities[6] == "b" * 64


@pytest.mark.asyncio
async def test_a_gvisor_call_pending_at_the_deadline_is_ended_and_its_record_killed(
    tmp_path, monkeypatch
):
    """A gVisor exec whose runsc stays pending after the cancel killed its helper: at the
    deadline its conmon (the host process naming its token) is killed (item 1), and the exec runsc
    had recorded just as it ended (its process lives in the Sentry, not among the host processes)
    is taken by its token and killed through runsc: ``cancelled``."""
    monkeypatch.setattr(operations_module, "LATE_ROOT_PENDING_SECONDS", 0.3)
    world = GWorld(tmp_path)
    spawner = GSpawner(world, tmp_path)
    ops = _operations(world, spawner, tmp_path)
    state = ExecState(exec_id="late", accept_seq=1, started=0.0)
    task = asyncio.ensure_future(ops.run_exec(state, SLEEPER))
    await _unseen(state)
    (token,) = spawner.tokens
    world.on_kill = lambda pid: world.record(token, "e" * 64, 8, children=[9])
    await ops.cancel_exec(state)
    outcome = await asyncio.wait_for(task, 10)
    assert world.delivered == [world.conmons[token]]
    assert outcome["status"] == "cancelled" and state.root == 8 and state.killed
    assert world.runsc.kills() == [9, 8]


@pytest.mark.asyncio
async def test_a_gvisor_call_that_never_ran_is_outcome_unknown_at_once(tmp_path):
    """The helper was killed before conmon ran: nothing names the token, no record: the cancel is
    ``outcome_unknown`` without the pending wait, and nothing is signalled."""
    world = GWorld(tmp_path)
    spawner = GSpawner(world, tmp_path)
    ops = _operations(world, spawner, tmp_path)
    state = ExecState(exec_id="never", accept_seq=1, started=0.0)
    task = asyncio.ensure_future(ops.run_exec(state, SLEEPER))
    await _unseen(state)
    (token,) = spawner.tokens
    world.end_conmon(token)
    await ops.cancel_exec(state)
    outcome = await asyncio.wait_for(task, 5)
    assert outcome == {"status": "outcome_unknown"}
    assert world.runsc.kills() == [] and world.delivered == []


@pytest.mark.asyncio
async def test_a_refused_gvisor_start_sweeps_its_own_token_only(tmp_path, monkeypatch):
    """A gVisor process start refused for a root not seen in its window, while an exec's root is
    unseen too: its sweep takes only its own token's record (snapshot attribution swept nothing
    then), and the exec's tree is left to its own cancel."""
    monkeypatch.setattr(operations_module, "LATE_ROOT_PENDING_SECONDS", 0.5)
    world = GWorld(tmp_path)
    spawner = GSpawner(world, tmp_path)
    ops = _operations(world, spawner, tmp_path)
    state = ExecState(exec_id="e", accept_seq=1, started=0.0)
    exec_task = asyncio.ensure_future(ops.run_exec(state, SLEEPER))
    await _unseen(state)
    start = asyncio.ensure_future(ops.start_process({"argv": ["sleep", "300"]}))
    for _ in range(4000):
        await asyncio.sleep(0)
        if spawner.helpers[1:] and spawner.helpers[1].killed:
            break
    assert spawner.helpers[1].killed
    exec_token, start_token = spawner.tokens
    world.record(exec_token, "a" * 64, 3)
    world.record(start_token, "b" * 64, 6, children=[7])
    data, proc = await asyncio.wait_for(start, 10)
    assert data == {"status": "outcome_unknown"} and proc is None
    assert world.runsc.kills() == [7, 6] and 3 in world.runsc.rows
    spawner.helpers[0].end(0)
    world.end_conmon(exec_token)
    await asyncio.wait_for(exec_task, 10)


# sandboxd's own execs never take a tokened record ---------------------------------------


def test_the_snapshot_records_leave_out_every_session_with_a_token(tmp_path):
    userdata = tmp_path / "userdata"
    for name, token, pid in (("a", TOKEN, 3), ("b", None, 6), ("c", OTHER, 9)):
        session = userdata / (name * 64)
        session.mkdir(parents=True)
        (session / "exec_pid.internal").write_text(f"{pid}\n")
        if token is not None:
            (session / "exec_pid.token").write_text(token)
    assert oci_runtime.exec_pid_records(userdata) == {
        "a" * 64: 3,
        "b" * 64: 6,
        "c" * 64: 9,
    }
    assert oci_runtime.untokened_exec_pid_records(userdata) == {"b" * 64: 6}


@pytest.mark.asyncio
async def test_a_copier_during_a_refused_starts_sweep_never_takes_its_record(
    tmp_path, monkeypatch
):
    """The probe: a refused gVisor start's token sweep runs outside the process-tree lock
    and is not counted as unseen, so one of sandboxd's own execs (a copier, ``_start_internal``) may
    start meanwhile; the refused start's record (6, with a child 7) and the copier's (9) both appear
    in the copier's snapshot window. The copier takes its own record (9) only: a record whose session
    carries a token is the API's, never sandboxd's; the sweep then kills the refused start's tree.
    Before the fix the copier took 6 (``min``) and registered it, and the sweep killed nothing.
    """
    monkeypatch.setattr(operations_module, "LATE_ROOT_PENDING_SECONDS", 3)
    world = GWorld(tmp_path)
    spawner = GSpawner(world, tmp_path)
    ops = _operations(world, spawner, tmp_path)
    start = asyncio.ensure_future(ops.start_process({"argv": ["sleep", "300"]}))
    for _ in range(4000):
        await asyncio.sleep(0)
        if spawner.helpers and spawner.helpers[0].killed:
            break
    assert spawner.helpers[0].killed  # refused: its root was not seen in its window
    assert ops._unseen_execs == 0
    (token,) = spawner.tokens
    copier = GHelper()

    def start_copier():
        world.record(token, "b" * 64, 6, children=[7])
        world.runsc.process(9, 0)
        world.runsc.exec_record("c" * 64, 9)
        return copier

    process, root = await ops._start_internal(start_copier)
    assert process is copier and root == 9
    assert world.tree.internal_roots == {9} and 6 not in world.tree.known_roots
    data, proc = await asyncio.wait_for(start, 10)
    assert data == {"status": "outcome_unknown"} and proc is None
    assert world.runsc.kills() == [7, 6] and 9 in world.runsc.rows
    copier.end(0)
    ops._end_internal(root)
