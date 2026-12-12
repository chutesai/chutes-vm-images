"""The storage mode: the mount plan per mode, the shared flags, the read-back."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

import pytest
from chutes_sandbox import storage
from chutes_sandbox.errors import ReadbackMismatch, StorageFailed
from chutes_sandbox.payload import RUNTIME_SCRATCH, RUNTIME_TMPFS
from chutes_sandboxd.podman import Podman, global_flags, storage_paths

from .fakes import FakeTD, payload

SANDBOX_ID = payload()["sandbox_id"]


@pytest.mark.asyncio
async def test_tmpfs_mode_mounts_a_sized_private_tmpfs(tmp_path):
    td = FakeTD(tmp_path)
    readback = await storage.prepare_storage(td.host, SANDBOX_ID, RUNTIME_TMPFS)
    mountpoint = td.paths.run_root / SANDBOX_ID / "storage"
    mount = [call for call in td.calls if call[0] == "mount"]
    assert mount == [
        [
            "mount",
            "-t",
            "tmpfs",
            "-o",
            "size=8589934592,mode=0700,nosuid,nodev",
            "tmpfs",
            str(mountpoint),
        ]
    ]
    assert readback["storage_mode"] == "tmpfs" and readback["fstype"] == "tmpfs"
    assert readback["tmpfs_bytes"] == 8589934592
    for name in ("root", "runroot", "tmp"):
        assert (mountpoint / name).is_dir()
    assert oct((td.paths.run_root / SANDBOX_ID).stat().st_mode & 0o777) == "0o711"
    assert oct(mountpoint.stat().st_mode & 0o777) == "0o700"


@pytest.mark.asyncio
async def test_scratch_mode_uses_the_encrypted_scratch(tmp_path):
    td = FakeTD(tmp_path)
    readback = await storage.prepare_storage(td.host, SANDBOX_ID, RUNTIME_SCRATCH)
    assert not [call for call in td.calls if call[0] == "mount"]
    assert readback["storage_mode"] == "scratch" and readback["tmpfs_bytes"] == 0
    assert (td.paths.scratch_root / SANDBOX_ID).is_dir()
    assert (td.paths.run_root / SANDBOX_ID / "runroot").is_dir()


@pytest.mark.asyncio
async def test_scratch_mode_creates_its_parent_on_a_fresh_scratch(tmp_path):
    """chutes-scratch.service makes a fresh filesystem each boot: nothing creates ``sbx``
    beforehand."""
    td = FakeTD(tmp_path)
    assert not td.paths.scratch_root.exists()
    assert td.paths.scratch_root.parent.is_dir()
    await storage.prepare_storage(td.host, SANDBOX_ID, RUNTIME_SCRATCH)
    assert oct(td.paths.scratch_root.stat().st_mode & 0o777) == "0o700"
    assert oct((td.paths.scratch_root / SANDBOX_ID).stat().st_mode & 0o777) == "0o700"


@pytest.mark.asyncio
async def test_scratch_parent_is_not_created_off_the_encrypted_device(tmp_path):
    td = FakeTD(tmp_path)
    td.mounts = [line for line in td.mounts if "chutes-scratch" not in line]
    td._write_mounts()
    with pytest.raises(ReadbackMismatch):
        await storage.prepare_storage(td.host, SANDBOX_ID, RUNTIME_SCRATCH)
    assert not td.paths.scratch_root.exists()


@pytest.mark.asyncio
async def test_scratch_not_on_the_encrypted_device_is_refused(tmp_path):
    td = FakeTD(tmp_path)
    td.mounts = [line for line in td.mounts if "chutes-scratch" not in line]
    td._write_mounts()
    with pytest.raises(ReadbackMismatch):
        await storage.prepare_storage(td.host, SANDBOX_ID, RUNTIME_SCRATCH)


@pytest.mark.asyncio
async def test_a_tmpfs_of_another_size_is_refused(tmp_path):
    td = FakeTD(tmp_path)
    await storage.prepare_storage(td.host, SANDBOX_ID, RUNTIME_TMPFS)
    with pytest.raises(ReadbackMismatch):
        storage.readback_storage(
            td.host,
            SANDBOX_ID,
            {**RUNTIME_TMPFS, "storage": {"mode": "tmpfs", "tmpfs_bytes": 4294967296}},
        )


@pytest.mark.asyncio
async def test_a_failed_mount_is_storage_failed(tmp_path):
    td = FakeTD(tmp_path)
    td.fail("mount -t tmpfs")
    with pytest.raises(StorageFailed):
        await storage.prepare_storage(td.host, SANDBOX_ID, RUNTIME_TMPFS)


def test_tmpfs_size_parsing():
    assert storage.tmpfs_size("rw,size=8388608k,mode=700") == 8589934592
    assert storage.tmpfs_size("rw,size=8g") == 8589934592
    assert storage.tmpfs_size("rw,mode=700") is None


@pytest.mark.parametrize("mode", ["tmpfs", "scratch"])
@pytest.mark.asyncio
async def test_every_podman_invocation_carries_the_same_storage_flags(tmp_path, mode):
    td = FakeTD(tmp_path)
    expected = global_flags(
        storage_paths(
            SANDBOX_ID,
            mode,
            run_root=td.paths.run_root,
            scratch_root=td.paths.scratch_root,
        )
    )
    for child in ("pull", "helpers"):
        (td.paths.cgroup_root / "chutes-sandboxes" / SANDBOX_ID / child).mkdir(
            parents=True, exist_ok=True
        )
    podman = td.host.podman(SANDBOX_ID, mode)
    for arguments in (
        ("pull", "x"),
        ("create", "x"),
        ("exec", "c", "true"),
        ("cp", "a", "b"),
    ):
        await podman.run(*arguments)
    for call in td.podman_calls:
        assert call[1 : 1 + len(expected)] == expected
    # sandboxd builds its Podman from the same function (no second flag list exists).
    assert Podman(SANDBOX_ID, mode).argv("ps")[1:6] == global_flags(
        storage_paths(SANDBOX_ID, mode)
    )


def test_storage_paths_per_mode():
    tmpfs = storage_paths(SANDBOX_ID, "tmpfs")
    assert tmpfs.mountpoint == Path(f"/run/chutes-sandbox/{SANDBOX_ID}/storage")
    assert tmpfs.root == tmpfs.mountpoint / "root"
    scratch = storage_paths(SANDBOX_ID, "scratch")
    assert scratch.root == Path(f"/var/lib/containers/sbx/{SANDBOX_ID}")
    assert scratch.mountpoint is None
    with pytest.raises(ValueError):
        storage_paths(SANDBOX_ID, "rootfs")


# the pull's per-spawn staging on the sandbox store -------------------------


def _paths(td: FakeTD, mode: str):
    return storage_paths(
        SANDBOX_ID,
        mode,
        run_root=td.paths.run_root,
        scratch_root=td.paths.scratch_root,
    )


def test_the_staging_directory_is_on_the_store_filesystem_in_each_mode():
    tmpfs = storage_paths(SANDBOX_ID, "tmpfs")
    assert tmpfs.staging == Path(f"/run/chutes-sandbox/{SANDBOX_ID}/storage/staging")
    scratch = storage_paths(SANDBOX_ID, "scratch")
    assert scratch.staging == Path(f"/var/lib/containers/sbx/{SANDBOX_ID}.staging")
    # Never the libpod tmpdir, which scratch mode keeps on /run.
    assert scratch.staging.parent == scratch.root.parent != scratch.tmpdir.parent


@pytest.mark.parametrize(
    "runtime", [RUNTIME_TMPFS, RUNTIME_SCRATCH], ids=["tmpfs", "scratch"]
)
@pytest.mark.asyncio
async def test_staging_is_made_private_read_back_and_removed(tmp_path, runtime):
    td = FakeTD(tmp_path)
    await storage.prepare_storage(td.host, SANDBOX_ID, runtime)
    paths = _paths(td, runtime["storage"]["mode"])
    staging = storage.prepare_staging(paths, td.paths.mountinfo)
    assert staging == paths.staging and staging.is_dir()
    assert oct(staging.stat().st_mode & 0o777) == "0o700"
    assert storage.remove_staging(paths) and not staging.exists()


@pytest.mark.asyncio
async def test_a_tmpfs_staging_directory_on_another_mount_is_refused(tmp_path):
    td = FakeTD(tmp_path)
    await storage.prepare_storage(td.host, SANDBOX_ID, RUNTIME_TMPFS)
    paths = _paths(td, "tmpfs")
    # Another tmpfs mounted over the staging path: not the sandbox's sized store.
    td.mounts.append(f"60 50 0:41 / {paths.staging} rw - tmpfs tmpfs rw,size=1024k")
    td._write_mounts()
    with pytest.raises(ReadbackMismatch):
        storage.prepare_staging(paths, td.paths.mountinfo)
    assert not paths.staging.exists()


@pytest.mark.asyncio
async def test_a_scratch_staging_directory_off_the_encrypted_scratch_is_refused(
    tmp_path,
):
    td = FakeTD(tmp_path)
    await storage.prepare_storage(td.host, SANDBOX_ID, RUNTIME_SCRATCH)
    paths = _paths(td, "scratch")
    td.mounts.append(f"61 40 8:1 / {paths.staging} rw - ext4 /dev/sda1 rw")
    td._write_mounts()
    with pytest.raises(ReadbackMismatch):
        storage.prepare_staging(paths, td.paths.mountinfo)
    assert not paths.staging.exists()


@pytest.mark.asyncio
async def test_a_staging_directory_left_from_before_is_never_reused(tmp_path):
    td = FakeTD(tmp_path)
    await storage.prepare_storage(td.host, SANDBOX_ID, RUNTIME_TMPFS)
    paths = _paths(td, "tmpfs")
    paths.staging.mkdir(mode=0o755)
    with pytest.raises(StorageFailed):
        storage.prepare_staging(paths, td.paths.mountinfo)


@pytest.mark.asyncio
async def test_a_staging_directory_on_the_wrong_mount_fails_the_start(
    tmp_path, monkeypatch
):
    from .test_start import Clock, _detail, _starter

    td = FakeTD(tmp_path)
    original = storage.prepare_storage

    async def then_cover_the_staging_path(host, sandbox_id, runtime):
        readback = await original(host, sandbox_id, runtime)
        staging = _paths(td, runtime["storage"]["mode"]).staging
        td.mounts.append(f"60 50 0:41 / {staging} rw - tmpfs tmpfs rw,size=1024k")
        td._write_mounts()
        return readback

    monkeypatch.setattr(storage, "prepare_storage", then_cover_the_staging_path)
    starter = _starter(td, Clock())
    ack = await starter.start(payload())
    assert ack["status"] == "failed"
    assert _detail(ack)["code"] == "readback_mismatch"
    assert not any("pull" in call for call in td.podman_calls)


def test_the_measured_containers_conf_sets_no_image_copy_tmp_dir():
    """One static file shared by every sandbox and mode cannot name a per-sandbox store (and a
    relative value would stage tmpfs-mode blobs on disk)."""
    import tomllib

    path = (
        Path(__file__).resolve().parents[3]
        / "ansible/guest/roles/sandbox-node/files/containers.conf"
    )
    text = path.read_text("utf-8")
    assert "image_copy_tmp_dir" not in text
    document = tomllib.loads(text)
    assert all("image_copy_tmp_dir" not in table for table in document.values())
    # The gVisor runtime's entry, the exec-identity wrapper under the name ``runsc``; runc's
    # exec-identity wrapper under the name ``runc``.
    assert document == {
        "containers": {"default_sysctls": []},
        "engine": {
            "runtimes": {
                "runsc": ["/usr/local/libexec/chutes-sandbox/runsc-exec"],
                "runc": ["/usr/local/libexec/chutes-sandbox/runc-exec"],
            }
        },
    }


# Every podman process's TMPDIR is in its own sandbox's objects ------------------------------------
#
# The sandbox role's ``containers.conf`` no longer tells the whole story: an image-wide
# ``containers.conf.d`` drop-in (the dm-verity role's) sets ``image_copy_tmp_dir``, which podman
# exports as ``TMPDIR`` whenever its environment carries none. So the effective behaviour is
# checked: the environment of every podman process the wrapper starts.


def _spied(td: FakeTD, mode: str, seen: list, popen=None) -> Podman:
    """The sandbox's podman with every spawn's ``TMPDIR`` recorded as it is at the spawn: the
    arguments after the storage flags, the directory, whether it exists, its mode."""
    from .fakes import FakeProcess

    flags = len(global_flags(_paths(td, mode))) + 1

    def record(argv, env) -> None:
        assert (
            "TMPDIR" in env
        ), f"podman {argv[flags:]} runs with podman's default TMPDIR"
        tmpdir = Path(env["TMPDIR"])
        mode_bits = tmpdir.stat().st_mode & 0o777 if tmpdir.is_dir() else None
        seen.append((tuple(argv[flags:]), tmpdir, mode_bits))

    async def spy(*argv, env=None, **kwargs):
        record(argv, env)
        return FakeProcess()

    def spy_popen(argv, env=None, **kwargs):
        record(argv, env)
        return popen

    return Podman(
        SANDBOX_ID,
        mode,
        run_root=td.paths.run_root,
        scratch_root=td.paths.scratch_root,
        cgroup_root=td.paths.cgroup_root,
        spawner=spy,
        popen=spy_popen,
    )


def _image_wide_copy_tmp_dirs() -> list[Path]:
    """Every ``image_copy_tmp_dir`` the guest roles' ``containers.conf`` drop-ins name."""
    import re

    roles = Path(__file__).resolve().parents[3] / "ansible/guest/roles"
    found = []
    for path in sorted(roles.rglob("*")):
        if path.is_file() and path.suffix in (".yml", ".yaml", ".conf", ".j2"):
            found += re.findall(
                r'^\s*image_copy_tmp_dir\s*=\s*"(/[^"]*)"',
                path.read_text("utf-8", "replace"),
                re.MULTILINE,
            )
    return [Path(value) for value in found]


@pytest.mark.parametrize(
    "runtime", [RUNTIME_TMPFS, RUNTIME_SCRATCH], ids=["tmpfs", "scratch"]
)
@pytest.mark.asyncio
async def test_every_podman_process_runs_with_a_tmpdir_of_its_own_sandbox(
    tmp_path, runtime
):
    """``podman cp -`` spools its whole input in ``TMPDIR``, and podman takes an unset
    ``TMPDIR`` from the image-wide ``image_copy_tmp_dir`` (a directory every slot shares, under
    no slot's quota). Every spawn (``run``, ``spawn`` and ``popen``, whatever the command)
    carries one inside the sandbox's own objects: a root-only directory in its store (on its
    tmpfs in tmpfs mode), and for ``podman start`` alone a traverse-only one in its /run
    directory."""
    td = FakeTD(tmp_path)
    mode = runtime["storage"]["mode"]
    await storage.prepare_storage(td.host, SANDBOX_ID, runtime)
    paths = _paths(td, mode)
    storage.prepare_staging(paths, td.paths.mountinfo)
    seen: list = []
    podman = _spied(td, mode, seen, popen=object())
    read_end, write_end = os.pipe()
    try:
        await podman.run("pull", "x", child="pull", staging=True)
        await podman.run("create", "x")
        await podman.run("start", "c")
        await podman.run("container", "inspect", "c")
        await podman.run("cp", "-", "c:/", input=b"tar")
        await podman.run("cp", "-", "c:/", stdin_fd=read_end)
        await podman.spawn("exec", "c", passthrough=["true"])
        podman.popen("cp", "c:/x", "-")
        await podman.run("kill", "--signal=KILL", "c")
        await podman.run("rm", "--force", "--time=0", "c")
    finally:
        os.close(read_end)
        os.close(write_end)
    assert len(seen) == 10
    store = paths.mountpoint if mode == "tmpfs" else paths.root
    assert paths.temp == paths.root / "tmp" and store in paths.temp.parents
    for arguments, tmpdir, mode_bits in seen:
        if arguments[0] == "pull":
            assert (tmpdir, mode_bits) == (paths.staging, 0o700)
        elif arguments[0] == "start":
            assert (tmpdir, mode_bits) == (paths.start_tmp, 0o711)
        elif arguments[:2] == ("cp", "-"):  # a directory of its own inside the temp
            assert tmpdir.parent == paths.temp and mode_bits == 0o700
        else:
            assert (tmpdir, mode_bits) == (paths.temp, 0o700)
    # podman start's holds no data: it lies in the sandbox's own /run directory.
    assert paths.start_tmp.parent == td.paths.run_root / SANDBOX_ID


@pytest.mark.parametrize("mode", ["tmpfs", "scratch"])
def test_no_sandbox_tmpdir_is_the_image_wide_image_copy_tmp_dir(mode):
    """On the image's real paths: no ``TMPDIR`` of a sandbox, nor of the member image store, is
    the directory an image-wide drop-in names for ``image_copy_tmp_dir``, or lies in it.
    """
    from chutes_sandboxd.podman import member_store_paths

    shared = _image_wide_copy_tmp_dirs()
    assert Path("/var/lib/containers/tmp") in shared  # the dm-verity role's drop-in
    for paths in (storage_paths(SANDBOX_ID, mode), member_store_paths()):
        podman = Podman(SANDBOX_ID, mode, paths=paths)
        for arguments, staging in (
            (("pull", "x"), True),
            (("start", "c"), False),
            (("cp", "-", "c:/"), False),
            (("exec", "c"), False),
        ):
            tmpdir = Path(podman.environment(arguments, staging=staging)["TMPDIR"])
            for directory in shared:
                assert tmpdir != directory and directory not in tmpdir.parents


@pytest.mark.parametrize("fed", ["input", "stdin_fd"])
@pytest.mark.parametrize("outcome", ["ended", "timed_out", "not_started"])
@pytest.mark.asyncio
async def test_a_process_fed_on_its_stdin_leaves_no_spool_file(tmp_path, fed, outcome):
    """``podman cp -`` removes its spool file only when it returns: one killed first (a timed
    out copy, a closed sandbox) leaves it. Each such process gets a directory of its own in the
    store's temp, removed once the process has ended, however it ended."""
    from .fakes import FakeProcess

    td = FakeTD(tmp_path)
    await storage.prepare_storage(td.host, SANDBOX_ID, RUNTIME_SCRATCH)
    paths = _paths(td, "scratch")
    spooled = []

    async def spawner(*argv, env=None, **kwargs):
        tmpdir = Path(env["TMPDIR"])
        assert tmpdir.parent == paths.temp and tmpdir.stat().st_mode & 0o777 == 0o700
        (tmpdir / "spool").write_bytes(b"x" * 4096)  # as podman cp, before it is killed
        spooled.append(tmpdir)
        if outcome == "not_started":
            raise BlockingIOError("fork: resource temporarily unavailable")
        return FakeProcess(hang=outcome == "timed_out")

    podman = Podman(
        SANDBOX_ID,
        "scratch",
        run_root=td.paths.run_root,
        scratch_root=td.paths.scratch_root,
        cgroup_root=td.paths.cgroup_root,
        spawner=spawner,
    )
    read_end, write_end = os.pipe()
    try:
        feed = {"input": b"tar"} if fed == "input" else {"stdin_fd": read_end}
        if outcome == "ended":
            await podman.run("cp", "-", "c:/", **feed)
        else:
            with pytest.raises(
                asyncio.TimeoutError if outcome == "timed_out" else BlockingIOError
            ):
                await podman.run("cp", "-", "c:/", timeout=0.05, **feed)
    finally:
        os.close(read_end)
        os.close(write_end)
    assert len(spooled) == 1 and not spooled[0].exists()
    assert list(paths.temp.iterdir()) == []


@pytest.mark.parametrize(
    "runtime", [RUNTIME_TMPFS, RUNTIME_SCRATCH], ids=["tmpfs", "scratch"]
)
@pytest.mark.asyncio
async def test_the_tmpdir_directories_are_made_with_the_store_and_never_reused(
    tmp_path, runtime
):
    td = FakeTD(tmp_path)
    mode = runtime["storage"]["mode"]
    await storage.prepare_storage(td.host, SANDBOX_ID, runtime)
    paths = _paths(td, mode)
    for directory, wanted in ((paths.temp, 0o700), (paths.start_tmp, 0o711)):
        info = directory.stat()
        assert directory.is_dir() and not directory.is_symlink()
        assert (info.st_mode & 0o777, info.st_uid) == (wanted, os.geteuid())
        assert list(directory.iterdir()) == []
    # One left from before (whatever it holds) fails the preparation.
    with pytest.raises(FileExistsError):
        storage.prepare_temp(paths)
    paths.temp.rmdir()
    with pytest.raises(FileExistsError, match="start-tmp"):
        storage.prepare_temp(paths)


@pytest.mark.asyncio
async def test_a_start_tmpdir_left_from_before_fails_the_storage_setup(tmp_path):
    td = FakeTD(tmp_path)
    left = _paths(td, "scratch").start_tmp
    left.mkdir(parents=True)
    (left / "intermediate-mountpoint-0.0").mkdir()
    with pytest.raises(StorageFailed):
        await storage.prepare_storage(td.host, SANDBOX_ID, RUNTIME_SCRATCH)


@pytest.mark.parametrize(
    "runtime", [RUNTIME_TMPFS, RUNTIME_SCRATCH], ids=["tmpfs", "scratch"]
)
@pytest.mark.asyncio
async def test_removing_the_storage_removes_the_start_tmpdir(tmp_path, runtime):
    """The store's temp goes with the store (the tmpfs, or the scratch root); ``podman
    start``'s, in the sandbox's /run directory, is removed beside it."""
    td = FakeTD(tmp_path)
    mode = runtime["storage"]["mode"]
    await storage.prepare_storage(td.host, SANDBOX_ID, runtime)
    paths = _paths(td, mode)
    (paths.start_tmp / "intermediate-mountpoint-0.0").mkdir()
    await storage.remove_storage(td.host, SANDBOX_ID, mode)
    assert not paths.start_tmp.exists()
    removed = (
        ["umount", "--lazy", str(paths.mountpoint)]
        if mode == "tmpfs"
        else ["rm", "-rf", "--one-file-system", "--", str(paths.root)]
    )
    assert removed in td.calls
