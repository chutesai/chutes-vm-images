"""On real podman, conmon and runc: a runc workload container's PID 1 is Harbor's form, the
image's measured static busybox as ``sh -c 'sleep infinity; exit $?'``; it reaps the processes
re-parented to it and ignores the signals a workload sends to PID 1, and the container ends with its
sleep, as Harbor's does.

Here, as root: a container in the sandbox's runc posture (a slot-shaped cgroup ``/chutes-sandboxes/<key>``,
cgroupfs, ``--cgroupns=private``, the uid/gid map ``0:200000:65536``, ``--cap-drop=ALL`` and the ten capabilities,
``no-new-privileges``, the workload's measured runc seccomp profile derived from the pinned containers-common
profile as the image build derives it, oom_score_adj 0, no log driver), with exactly the init arguments
``container.create_arguments`` gives every runc workload (``RUNC_INIT_BIND``, ``--entrypoint=/.chutes-init/sh``,
``RUNC_INIT_COMMAND``), from a root that holds busybox as ``sh`` and ``kill`` and no ``sleep`` (the init's sleep is
busybox's own):

* podman reads it back as the read-back requires (``Path``, ``Args``, ``Config.Entrypoint`` and ``Cmd``, no
  ``HostConfig.Init``, the read-only bind in ``Mounts``); PID 1 is the shell (``sh``) with one child, the
  ``sleep``;
* ``proctree.protect_main`` sets the shell and its sleep to -1000 and reads both back;
* reaping (one test): orphans an exec leaves (one ``sleep 1 &``, the double fork of ``qemu
  -daemonize``, 30 at once) are all reaped, no zombie stays under PID 1; the same container with the
  idle ``sleep`` as PID 1 (the earlier form) keeps the orphan a zombie, so the scan sees one;
* signals (one test): TERM, HUP, INT, USR1 and QUIT sent to PID 1 from inside leave the container running, as
  Harbor's dash does; the sleep killed ends the container with its status, as under Harbor: INT 130, TERM 143,
  ``kill -9 -1`` from inside 137.

Skipped unless ``CHUTES_TEST_RUNC_INIT=1``, and FAILED (not skipped) on a missing prerequisite once it is set
(root; a writable cgroup v2 hierarchy; podman, conmon, /usr/bin/runc, /usr/bin/busybox, choom, and the measured
busybox at ``container.RUNC_INIT_PATH``).
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import shutil
import signal
import subprocess
import tarfile
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
from chutes_sandbox import container
from chutes_sandboxd import proctree

REPO = Path(__file__).resolve().parents[2]
VARIABLE = "CHUTES_TEST_RUNC_INIT"
CGROUP_ROOT = Path("/sys/fs/cgroup")
IMAGE = "localhost/m4init:test"


def _require() -> None:
    if os.environ.get(VARIABLE) != "1":
        pytest.skip(
            f"set {VARIABLE}=1 (root, cgroup v2, podman, conmon, runc, busybox, choom, the measured busybox)"
        )
    missing = []
    if os.geteuid() != 0:
        missing.append("root")
    if not (CGROUP_ROOT / "cgroup.controllers").exists():
        missing.append("cgroup v2")
    for tool in ("podman", "conmon", "choom"):
        if shutil.which(tool) is None:
            missing.append(tool)
    for path in ("/usr/bin/runc", "/usr/bin/busybox", container.RUNC_INIT_PATH):
        if not os.access(path, os.X_OK):
            missing.append(path)
    if missing:
        pytest.fail(f"{VARIABLE}=1 but missing: {', '.join(missing)}")


def _rootfs(path: Path) -> None:
    """A busybox root with ``sh`` and ``kill`` and no ``sleep`` (as an image tar)."""
    with tarfile.open(path, "w") as tar:
        for directory in ("bin", "tmp", "proc", "sys", "dev", "etc"):
            info = tarfile.TarInfo(directory)
            info.type, info.mode = tarfile.DIRTYPE, 0o755
            tar.addfile(info)
        tar.add("/usr/bin/busybox", arcname="bin/busybox")
        for name in ("sh", "kill", "true"):
            info = tarfile.TarInfo(f"bin/{name}")
            info.type, info.linkname = tarfile.SYMTYPE, "busybox"
            tar.addfile(info)


def _workload_profile(path: Path) -> None:
    """The runc workload profile the image build derives (roles/chutes-agent's
    prepare-workload-seccomp.py over the pinned containers-common profile)."""
    source = REPO / "ansible/guest/roles/chutes-agent/files/prepare-workload-seccomp.py"
    spec = importlib.util.spec_from_file_location("_host_prepare_seccomp_m4", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    pinned = json.loads(
        (REPO / "tests/fixtures/containers_common_seccomp/seccomp.json").read_bytes()
    )
    path.write_text(json.dumps(module.derive(pinned)))


def _stat(pid: int) -> tuple[str, int] | None:
    """(state, ppid) of a host process, or None once it is gone (a zombie is still listed)."""
    try:
        text = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return None
    fields = text[text.rfind(")") + 2 :].split()
    return fields[0], int(fields[1])


def _zombies_under(init: int) -> list[int]:
    found = []
    for entry in Path("/proc").iterdir():
        if entry.name.isdigit():
            got = _stat(int(entry.name))
            if got is not None and got == ("Z", init):
                found.append(int(entry.name))
    return sorted(found)


def _children(init: int) -> list[int]:
    return sorted(
        int(e.name)
        for e in Path("/proc").iterdir()
        if e.name.isdigit() and (_stat(int(e.name)) or ("", 0))[1] == init
    )


def _comm(pid: int) -> str:
    return Path(f"/proc/{pid}/comm").read_text().strip()


def _until(predicate, seconds: float = 10.0) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(0.05)
    return predicate()


def _make_slot(tmp_path: Path) -> SimpleNamespace:
    """The slot-shaped cgroup, a tmpfs store, podman and the imported root for one test: a namespace
    of the values and the helpers ``run``, ``start``, ``inside``, ``state`` and ``close``.
    """
    key = f"m4in-{uuid.uuid4().hex[:10]}"
    base = CGROUP_ROOT / "chutes-sandboxes"
    created_base = not base.exists()
    cgroup_dir = base / key
    for leaf in ("helpers", "pull"):
        (cgroup_dir / leaf).mkdir(parents=True)
    # the run root outside pytest's 0700 tmp_path: runc's mount steps run as the mapped root, which
    # must reach it (a sandbox's run root is /run/chutes-sandbox)
    store, runroot = tmp_path / "store", Path(f"/var/tmp/{key}-run")
    runroot.mkdir(mode=0o755)
    store.mkdir()  # overlay needs a backing file system that is not overlayfs
    subprocess.run(
        ["mount", "-t", "tmpfs", "-o", "size=1g,mode=0700", "tmpfs", str(store)],
        check=True,
        timeout=30,
    )
    profile = tmp_path / "workload-seccomp.json"
    _workload_profile(profile)
    env = {
        "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        "LANG": "C.UTF-8",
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
    name = f"sbx-{key}"

    def run(*argv, check=True):
        def join():
            (cgroup_dir / "helpers" / "cgroup.procs").write_text(str(os.getpid()))

        return subprocess.run(
            [*podman, *argv],
            env=env,
            capture_output=True,
            timeout=120,
            check=check,
            preexec_fn=join,
        )

    def start(*, init: bool = True) -> int:
        """The container in the runc posture: with the init (``create_arguments``' own init
        arguments) or, ``init=False``, the earlier form (the idle sleep as PID 1: busybox
        bound at /bin/sleep, the root having no sleep)."""
        run("rm", "-f", "-t", "0", name, check=False)
        tail = (
            [
                container.RUNC_INIT_BIND,
                f"--entrypoint={container.RUNC_INIT_DESTINATION}",
                IMAGE,
                *container.RUNC_INIT_COMMAND,
            ]
            if init
            else [
                f"--mount=type=bind,source={container.RUNC_INIT_PATH},"
                "destination=/bin/sleep,ro=true",
                "--entrypoint=sleep",
                IMAGE,
                "infinity",
            ]
        )
        run(
            "create",
            f"--name={name}",
            f"--cgroup-parent=/chutes-sandboxes/{key}",
            "--cgroupns=private",
            "--network=none",
            f"--uidmap={container.UID_MAP}",
            f"--gidmap={container.GID_MAP}",
            "--cap-drop=ALL",
            "--cap-add=" + ",".join(container.CAPABILITIES),
            "--security-opt=no-new-privileges",
            f"--security-opt=seccomp={profile}",
            "--log-driver=none",
            container.OOM_SCORE_ADJ_FLAG,
            *tail,
        )
        run("start", name)
        pid = int(
            run("container", "inspect", "--format", "{{.State.Pid}}", name).stdout
        )
        if init:  # the shell forks its sleep as it starts
            assert _until(lambda: len(_children(pid)) == 1), _children(pid)
        return pid

    def inside(script: str):
        """A script run by the root's own busybox sh (as a workload exec runs)."""
        return run("exec", name, "sh", "-c", script, check=False)

    def state() -> tuple[str, int]:
        out = run(
            "container",
            "inspect",
            "--format",
            "{{.State.Status}} {{.State.ExitCode}}",
            name,
        )
        status, code = out.stdout.decode().split()
        return status, int(code)

    def close() -> None:
        run("rm", "-f", "-t", "0", name, check=False)
        run("rmi", "-f", IMAGE, check=False)
        subprocess.run(["umount", "-l", str(store)], timeout=30)
        shutil.rmtree(runroot, ignore_errors=True)
        for directory in sorted(cgroup_dir.glob("**/"), key=lambda p: -len(p.parts)):
            try:
                directory.rmdir()
            except OSError:
                pass
        for directory in (cgroup_dir,) + ((base,) if created_base else ()):
            try:
                directory.rmdir()
            except OSError:
                pass

    _rootfs(tmp_path / "rootfs.tar")
    run("import", str(tmp_path / "rootfs.tar"), IMAGE)
    return SimpleNamespace(
        key=key,
        name=name,
        env=env,
        run=run,
        start=start,
        inside=inside,
        state=state,
        close=close,
    )


@pytest.fixture
def slot(tmp_path):
    _require()
    made = _make_slot(tmp_path)
    try:
        yield made
    finally:
        made.close()


def test_the_shell_init_reaps_every_orphan(slot):
    # the read-back's facts, as podman 5.7.0 writes them
    init = slot.start()
    (document,) = json.loads(slot.run("container", "inspect", slot.name).stdout)
    assert not document["HostConfig"].get("Init")
    assert document["Path"] == container.RUNC_INIT_DESTINATION == "/.chutes-init/sh"
    assert document["Args"] == list(container.RUNC_INIT_COMMAND)
    assert document["Config"]["Entrypoint"] == [container.RUNC_INIT_DESTINATION]
    assert document["Config"]["Cmd"] == list(container.RUNC_INIT_COMMAND)
    assert [
        (m.get("Type"), m.get("Source"), m.get("RW"))
        for m in document.get("Mounts") or []
        if m.get("Destination") == container.RUNC_INIT_DESTINATION
    ] == [("bind", container.RUNC_INIT_PATH, False)]
    assert _comm(init) == "sh"
    (idle,) = _children(init)
    assert _comm(idle) == "sleep"

    # begin's protection: the shell and its idle sleep at -1000, read back
    async def spawn_helper(argv):
        return await asyncio.create_subprocess_exec(
            *argv,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env={"PATH": slot.env["PATH"]},
        )

    cgroup = f"/chutes-sandboxes/{slot.key}"
    assert asyncio.run(proctree.protect_main(init, cgroup, spawn_helper)) == -1000
    assert proctree.init_children(init, cgroup) == [idle]
    for pid in (init, idle):
        assert int(Path(f"/proc/{pid}/oom_score_adj").read_text()) == -1000

    # orphans: one, the double fork of qemu -daemonize, and 30 at once (busybox's sleep applet)
    assert slot.inside("busybox sleep 1 & exit 0").returncode == 0
    assert (
        slot.inside(
            '( sh -c "busybox sleep 0.5 & exit 0"; busybox sleep 0.2 ) & exit 0'
        ).returncode
        == 0
    )
    assert (
        slot.inside(
            "i=0; while [ $i -lt 30 ]; do (busybox sleep 0.3 &); i=$((i+1)); done; exit 0"
        ).returncode
        == 0
    )
    assert _until(lambda: _children(init) == [idle], 15), _children(init)
    assert _zombies_under(init) == []
    assert slot.state() == ("running", 0)

    # the earlier form (the idle sleep as PID 1) keeps an orphan a zombie: the scan sees it
    init = slot.start(init=False)
    assert _comm(init) == "sleep"
    assert slot.inside("busybox sleep 1 & exit 0").returncode == 0
    assert _until(lambda: len(_zombies_under(init)) == 1, 15), _children(init)


@pytest.mark.parametrize(
    "sig",
    # The gVisor gap checked under runc too (USR2 to 33): the kernel drops every signal without a
    # handler sent to a pid namespace's init from inside, so runc's init needs none
    [
        "TERM",
        "HUP",
        "INT",
        "USR1",
        "QUIT",
        "USR2",
        "ALRM",
        "PIPE",
        "VTALRM",
        "34",
        "32",
        "33",
    ],
)
def test_the_shell_init_ignores_signals_sent_to_pid_1(slot, sig):
    """As Harbor's PID 1 (dash): a workload signalling PID 1 does not end its own container."""
    init = slot.start()
    done = slot.inside(f"kill -{sig} 1")
    assert done.returncode == 0, done.stderr.decode()
    time.sleep(0.5)
    assert slot.state() == ("running", 0)
    assert Path(f"/proc/{init}").exists() and _children(init)


@pytest.mark.parametrize(
    ("how", "status"),
    [("INT", 130), ("TERM", 143), ("kill -9 -1", 137)],
)
def test_the_container_ends_with_its_sleep_as_harbors_does(slot, how, status):
    """The sleep killed (from the host, as a ``pkill sleep`` would; or ``kill -9 -1`` from inside)
    ends the container with the sleep's status, as Harbor's ``sh -c "sleep infinity"`` does.
    """
    init = slot.start()
    (idle,) = _children(init)
    if how.startswith("kill"):
        slot.inside(how)
    else:
        os.kill(idle, getattr(signal, f"SIG{how}"))
    assert _until(lambda: slot.state()[0] == "exited"), slot.state()
    assert slot.state() == ("exited", status)
