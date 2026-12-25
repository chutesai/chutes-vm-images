"""On real podman, runc and NVIDIA's ``nvidia-cdi-hook``, without a GPU: a container started the way the
guest starts a customer's container with GPUs, as root in its own user namespace and locked down.

A CDI spec gives the container one file of the driver and the hooks ``nvidia-ctk cdi generate`` writes
for a driver's libraries (``create-symlinks``, ``enable-cuda-compat``, ``update-ldcache``,
``disable-device-node-modification``). runc runs them as the container's root, who has to find the
container's root filesystem through ``config.json`` in podman's own directory:

* without ``WorkloadIdentity.cdi_hook_access`` the start fails on that file. If such a start ever
  works, the access isn't needed any more;
* with it around the start, as the agent does it, the container starts, its root sees the driver's file
  under the names the hooks made, and podman's directories have their old modes and groups again;
* a locked-down container starts without it.

And with ``--init``, as the agent creates them: podman's process 1 collects the processes that lost
their parent, passes a stop on, and ends with the command's own exit code.

Skipped unless ``CHUTES_TEST_CDI_HOOKS=1``, and FAILED (not skipped) on a missing prerequisite once it
is set: root, podman, conmon, runc, catatonit, ``/usr/bin/nvidia-cdi-hook`` and a static busybox. The GPU guest's
own root filesystem has all of them but the busybox (``CHUTES_TEST_BUSYBOX`` names another one).
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import stat
import subprocess
import tarfile
import time
import uuid
from pathlib import Path

import pytest
from chutes_agent import workload_identity
from chutes_agent.workload_identity import WorkloadIdentity

VARIABLE = "CHUTES_TEST_CDI_HOOKS"
HOOK = "/usr/bin/nvidia-cdi-hook"
INIT = os.environ.get("CHUTES_TEST_CATATONIT", "/usr/libexec/podman/catatonit")
BUSYBOX = os.environ.get("CHUTES_TEST_BUSYBOX", "/usr/bin/busybox")
IMAGE = "localhost/cdi-hooks:test"
LIBRARIES = "/usr/lib/x86_64-linux-gnu"
BASE = 7 << 20
# In a user namespace runc binds a device from its path in the container, so it has to be the same path
# outside, as NVIDIA's devices are. This one is the null device under another name.
DEVICE = "/dev/nvidia-test"


def run(*argv, check=True):
    # The linker's cache is binary: what isn't text is replaced.
    result = subprocess.run(argv, capture_output=True, text=True, errors="replace", timeout=120)
    if check and result.returncode:
        pytest.fail(f"{' '.join(argv)} -> {result.returncode}\n{result.stdout}{result.stderr}")
    return result


@pytest.fixture(scope="module")
def machine(tmp_path_factory):
    """The CDI directory and a busybox image with an ``ldconfig`` search path but no driver."""
    if os.environ.get(VARIABLE) != "1":
        pytest.skip(f"set {VARIABLE}=1 (root, podman, conmon, runc, {HOOK}, a static busybox)")
    missing = [] if os.geteuid() == 0 else ["root"]
    missing += [tool for tool in ("podman", "conmon", "runc") if shutil.which(tool) is None]
    missing += [path for path in (HOOK, BUSYBOX, INIT) if not os.access(path, os.X_OK)]
    if missing:
        pytest.fail(f"{VARIABLE}=1 but missing: {', '.join(missing)}")
    work = tmp_path_factory.mktemp("cdi")
    archive = work / "root.tar"
    with tarfile.open(archive, "w") as tar:
        for directory in ("bin", "tmp", "proc", "sys", "dev", "etc", "etc/ld.so.conf.d", "usr", "usr/lib", LIBRARIES[1:]):
            info = tarfile.TarInfo(directory)
            info.type, info.mode = tarfile.DIRTYPE, 0o755
            tar.addfile(info)
        tar.add(BUSYBOX, "bin/busybox")
        for name in ("sh", "ls", "cat", "id", "sleep", "readlink", "grep"):
            info = tarfile.TarInfo(f"bin/{name}")
            info.type, info.linkname = tarfile.SYMTYPE, "busybox"
            tar.addfile(info)
    run("podman", "import", str(archive), IMAGE)
    # A real shared library, so ldconfig lists it.
    library = work / "libcuda.so.595.112.13"
    shutil.copy(next(Path(LIBRARIES).glob("libz.so.1.*")), library)
    library.chmod(0o755)
    specs = work / "specs"
    specs.mkdir()

    def hook(*args):
        return {
            "hookName": "createContainer",
            "path": HOOK,
            "args": ["nvidia-cdi-hook", *args],
            "env": ["NVIDIA_CTK_DEBUG=false"],
        }

    document = {
        "cdiVersion": "0.5.0",
        "kind": "nvidia.com/gpu",
        "devices": [{"name": "GPU-test", "containerEdits": {"deviceNodes": [{"path": DEVICE}]}}],
        "containerEdits": {
            "mounts": [
                {
                    "hostPath": str(library),
                    "containerPath": f"{LIBRARIES}/libcuda.so.595.112.13",
                    "options": ["ro", "nosuid", "nodev", "rbind", "rprivate"],
                }
            ],
            "hooks": [
                hook("create-symlinks", "--link", f"libcuda.so.595.112.13::{LIBRARIES}/libcuda.so.1", "--link", f"libcuda.so.1::{LIBRARIES}/libcuda.so"),
                hook("enable-cuda-compat", "--host-driver-version=595.112.13"),
                hook("update-ldcache", "--folder", LIBRARIES),
                hook("disable-device-node-modification"),
            ],
        },
    }
    (specs / "nvidia.json").write_text(json.dumps(document))
    os.mknod(DEVICE, stat.S_IFCHR | 0o666, os.makedev(1, 3))
    try:
        yield specs
    finally:
        os.unlink(DEVICE)
        run("podman", "rmi", "--force", IMAGE, check=False)


@pytest.fixture
def identity(monkeypatch, tmp_path):
    """The agent's own identity arguments, as in a GPU image; the default seccomp profile stands in for
    the measured ones, which exist only in the image."""
    marker = tmp_path / "artifact-source.json"
    marker.write_text("{}")
    monkeypatch.setattr(workload_identity, "GPU_IMAGE_MARKER", marker)
    if not os.path.exists(workload_identity.ROOT_SECCOMP_PROFILE):
        for name in ("ROOT_SECCOMP_PROFILE", "WORKLOAD_SECCOMP_PROFILE"):
            monkeypatch.setattr(workload_identity, name, "/usr/share/containers/seccomp.json")
    return {"root": WorkloadIdentity(container_root=True, id_base=BASE), "locked down": WorkloadIdentity()}


@contextlib.contextmanager
def created(specs, identity, *command, options=()):
    name = f"cdi-hooks-{uuid.uuid4().hex[:12]}"
    try:
        run(
            "podman", f"--cdi-spec-dir={specs}", "--cgroup-manager=cgroupfs", "create", "--name", name, "--network=none",
            *options, *identity.podman_args("gpu"), "--device", "nvidia.com/gpu=GPU-test", IMAGE, *(command or ("sleep", "60")),
        )  # fmt: skip
        yield name, json.loads(run("podman", "inspect", name).stdout)[0]
    finally:
        run("podman", "rm", "--force", "--time=0", name, check=False)


def state(row):
    """Owner, group and mode of every directory on the way to the container's spec."""
    userdata = Path(row["StaticDir"])
    return [
        (str(path), path.stat().st_uid, path.stat().st_gid, stat.S_IMODE(path.stat().st_mode))
        for path in (userdata, *userdata.parents)
    ]


def start(specs, name):
    return run("podman", f"--cdi-spec-dir={specs}", "--cgroup-manager=cgroupfs", "start", name, check=False)


def sees_the_driver(name):
    links = run("podman", "exec", name, "sh", "-c", f"readlink {LIBRARIES}/libcuda.so.1; readlink {LIBRARIES}/libcuda.so; cat /etc/ld.so.cache")
    assert links.stdout.split("\n")[:2] == ["libcuda.so.595.112.13", "libcuda.so.1"], links.stdout[:200]
    assert f"{LIBRARIES}/" in links.stdout, "update-ldcache wrote no cache"


def test_without_the_access_the_hooks_cannot_read_the_containers_spec(machine, identity):
    with created(machine, identity["root"]) as (name, row):
        result = start(machine, name)
        assert result.returncode != 0
        assert "config.json: permission denied" in result.stderr, result.stderr


def test_a_root_container_with_a_gpu_starts_with_the_agents_access(machine, identity):
    with created(machine, identity["root"]) as (name, row):
        before = state(row)
        # As in the guest: podman's graph root is closed too, not only the container's directories.
        assert [mode for *_, mode in before[:4]] == [0o700] * 4, before
        storage = Path(row["StaticDir"]).parents[2]
        with identity["root"].cdi_hook_access(row):
            print(run("ls", "-lan", str(storage)).stdout)
            opened = {path: (group, mode) for path, _, group, mode in state(row)[:4]}
            assert set(opened.values()) == {(BASE, 0o710)}, opened
            result = start(machine, name)
        assert result.returncode == 0, result.stderr
        assert state(row) == before
        assert run("podman", "exec", name, "id").stdout.startswith("uid=0")
        assert run("podman", "exec", name, "cat", "/proc/self/uid_map").stdout.split() == ["0", str(BASE), "65536"]
        sees_the_driver(name)


def test_a_locked_down_container_with_a_gpu_starts_as_before(machine, identity):
    with created(machine, identity["locked down"]) as (name, row):
        before = state(row)
        result = start(machine, name)
        assert result.returncode == 0, result.stderr
        assert state(row) == before
        sees_the_driver(name)


# 200 processes that lose their parent and end; then the main process says so and goes on.
ORPHANS = "i=0; while [ $i -lt 200 ]; do (sleep 0.2 &); i=$((i+1)); done; sleep 2; echo ready; "


def with_init(specs, identity, script):
    return created(specs, identity, "sh", "-c", script, options=("--init", f"--init-path={INIT}"))


def started(specs, identity, name, row):
    access = identity.cdi_hook_access(row) if identity.container_root else contextlib.nullcontext()
    with access:
        result = start(specs, name)
    assert result.returncode == 0, result.stderr
    deadline = time.monotonic() + 30
    while "ready" not in run("podman", "logs", name).stdout:
        assert time.monotonic() < deadline, "the container's command didn't get ready"
        time.sleep(0.2)


def defunct(name):
    found = run("podman", "exec", name, "sh", "-c", "grep -l '^State:.Z' /proc/[0-9]*/status; true")
    return len(found.stdout.split())


@pytest.mark.parametrize("which", ["root", "locked down"])
def test_process_1_collects_ended_processes_and_passes_a_stop_on(machine, identity, which):
    script = ORPHANS + "trap 'exit 7' TERM; while :; do sleep 0.1; done"
    with with_init(machine, identity[which], script) as (name, row):
        started(machine, identity[which], name, row)
        assert run("podman", "exec", name, "cat", "/proc/1/comm").stdout.strip() in ("podman-init", "catatonit")
        assert defunct(name) == 0
        sees_the_driver(name)
        begun = time.monotonic()
        run("podman", "--cgroup-manager=cgroupfs", "stop", "-t", "30", name)
        assert time.monotonic() - begun < 10
        assert json.loads(run("podman", "inspect", name).stdout)[0]["State"]["ExitCode"] == 7


def test_without_it_ended_processes_stay(machine, identity):
    """Why the agent asks for it. If this fails, the command collects them itself."""
    with created(machine, identity["locked down"], "sleep", "60") as (name, row):
        assert start(machine, name).returncode == 0
        run("podman", "exec", name, "sh", "-c", ORPHANS)
        assert defunct(name) == 200


@pytest.mark.parametrize("code", [0, 3, 143])
def test_the_commands_exit_code_is_the_containers(machine, identity, code):
    with with_init(machine, identity["root"], ORPHANS + f"exit {code}") as (name, row):
        started(machine, identity["root"], name, row)
        assert run("podman", "wait", name).stdout.strip() == str(code)
