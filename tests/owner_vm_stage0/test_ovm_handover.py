"""Root preparation, the handover and the late /run relocation."""

import json
import os
import shutil
import stat
import subprocess  # nosec B404 - the kernel check below runs a fixed argv
import sys
from pathlib import Path

import pytest
from chutes_owner_vm_stage0 import handover

from .test_ovm_integrate import owner_root


@pytest.mark.asyncio
async def test_prepare_root_mounts_binds_modules_from_the_verity_lower_and_writes_keys(
    tmp_path, runner, monkeypatch, chowns
):
    nextroot = owner_root(tmp_path)
    lower = tmp_path / "media-root-ro"
    (lower / "usr/lib/modules/7.0.0-30-generic").mkdir(parents=True)
    keys_dir = tmp_path / "run/chutes-owner/ssh"
    monkeypatch.setattr(handover, "OWNER_SSH_DIR", keys_dir)
    written = []
    real_write = handover.write_login_keys
    monkeypatch.setattr(
        handover,
        "write_login_keys",
        lambda root_path, keys: real_write(root_path, keys, directory=keys_dir),
    )
    await handover.prepare_root(
        root_device="/dev/mapper/owner-root",
        authorized_keys={"root": ["ssh-ed25519 AAAA one"]},
        write_netplan=lambda: written.append("netplan"),
        run_command=runner,
        nextroot=nextroot,
        release="7.0.0-30-generic",
        lower=lower,
    )
    (mount, _), (bind, _) = runner.calls
    assert mount == ["mount", "-o", "rw", "/dev/mapper/owner-root", str(nextroot)]
    assert bind[:5] == [
        "mount",
        "--bind",
        "-o",
        "ro",
        str(lower / "usr/lib/modules/7.0.0-30-generic"),
    ]
    assert bind[5].startswith(
        "/proc/self/fd/"
    )  # the target directory by descriptor, never a path
    assert (nextroot / "usr/lib/modules/7.0.0-30-generic").is_dir()
    key_file = keys_dir / "root"
    assert key_file.read_text() == "ssh-ed25519 AAAA one\n"
    assert stat.S_IMODE(key_file.stat().st_mode) == 0o600
    assert (0, 0) in chowns  # owned by its user
    assert written == ["netplan"]


def test_login_keys_are_owned_by_their_user(tmp_path, chowns):
    root = owner_root(tmp_path)
    directory = tmp_path / "ssh"
    handover.write_login_keys(
        str(root), {"alice": ["ssh-ed25519 AAAA a"]}, directory=directory
    )
    assert chowns == [(1000, 1001)]
    assert stat.S_IMODE((directory / "alice").stat().st_mode) == 0o600
    assert stat.S_IMODE(directory.stat().st_mode) == 0o755


def test_the_modules_source_is_the_verity_lower_tree(tmp_path):
    lower = tmp_path / "lower"
    assert handover.modules_source("r", lower) == Path("/usr/lib/modules/r")
    (lower / "usr/lib/modules/r").mkdir(parents=True)
    assert handover.modules_source("r", lower) == lower / "usr/lib/modules/r"


@pytest.mark.asyncio
async def test_finish_drops_secrets_then_the_table_then_soft_reboots(tmp_path, runner):
    secrets = tmp_path / "chutes-vm"
    secrets.mkdir()
    (secrets / "identity.key").write_text("secret")
    marker = tmp_path / "chutes-owner-vm/handover.json"
    runner.answer(
        "umount", returncode=32
    )  # not a mount point here: the files go one by one
    await handover.finish(runner, secrets=secrets, marker=marker)
    assert [argv for argv, _ in runner.calls] == [
        ["umount", str(secrets)],
        ["nft", "delete", "table", "inet", "chutes_vm"],
        # unlock over SSH: the tunnel's restriction ends with stage 0 (absent otherwise; no check)
        ["nft", "delete", "table", "inet", "chutes_owner_unlock"],
        ["systemctl", "--no-block", "soft-reboot"],
    ]
    assert list(secrets.iterdir()) == []
    assert json.loads(marker.read_text()) == {"root": "/run/nextroot"}


def test_relocate_run_moves_the_root_out_then_run_into_it(tmp_path, monkeypatch):
    run = tmp_path / "run"
    nextroot = run / "nextroot"
    (nextroot).mkdir(parents=True)
    marker = run / "chutes-owner-vm/handover.json"
    marker.parent.mkdir()
    marker.write_text("{}")
    relocated = tmp_path / "relocated"
    calls = []

    def mount(source, target, fstype, flags, data=None):
        calls.append((source, target, fstype, flags, data))
        if flags == handover.MS_MOVE and source == str(nextroot):
            (relocated / "run").mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(os.path, "ismount", lambda path: str(path) == str(nextroot))
    assert handover.relocate_run(
        mount=mount, run=run, relocated=relocated, marker=marker
    )
    assert calls[0] == (None, "/", None, handover.MS_REC | handover.MS_PRIVATE, None)
    assert calls[1] == (str(nextroot), str(relocated), None, handover.MS_MOVE, None)
    # stage 0's own /run mount into the owner root: moved, never re-bound (AppArmor sees /run/...).
    assert calls[2] == (str(run), str(relocated / "run"), None, handover.MS_MOVE, None)
    assert calls[3] == (
        "tmpfs",
        str(run),
        "tmpfs",
        handover.MS_NOSUID | handover.MS_NODEV,
        "mode=0755,size=1m",
    )
    assert os.readlink(nextroot) == str(relocated)
    assert len(calls) == 4


def test_relocate_run_drops_the_generator_output_and_keeps_the_rest_of_run(
    tmp_path, monkeypatch
):
    """PID 1 flushes its generator directories only after this step, on the tmpfs left at
    /run, so stage 0's generated units would reach the owner OS through the moved /run.
    """
    run = tmp_path / "run"
    nextroot = run / "nextroot"
    nextroot.mkdir(parents=True)
    marker = run / "chutes-owner-vm/handover.json"
    marker.parent.mkdir()
    marker.write_text("{}")
    for name in handover.GENERATOR_DIRS:
        (run / "systemd" / name / "local-fs.target.wants").mkdir(parents=True)
        (run / "systemd" / name / "-.mount").write_text("[Mount]\n")
    lease = run / "systemd/netif/leases/2"
    lease.parent.mkdir(parents=True)
    lease.write_text("ADDRESS=10.0.0.2\n")
    keys = run / "chutes-owner/ssh/root"
    keys.parent.mkdir(parents=True)
    keys.write_text("ssh-ed25519 AAAA\n")
    relocated = tmp_path / "relocated"
    seen = []

    def mount(source, target, fstype, flags, data=None):
        if flags == handover.MS_MOVE and source == str(nextroot):
            (relocated / "run").mkdir(parents=True, exist_ok=True)
        if flags == handover.MS_MOVE and source == str(run):
            seen.extend(sorted(p.name for p in (run / "systemd").iterdir()))

    monkeypatch.setattr(os.path, "ismount", lambda path: str(path) == str(nextroot))
    assert handover.relocate_run(
        mount=mount, run=run, relocated=relocated, marker=marker
    )
    assert seen == ["netif"]
    assert lease.read_text() == "ADDRESS=10.0.0.2\n"
    assert keys.exists()


def test_relocate_run_does_nothing_without_a_prepared_handover(tmp_path, monkeypatch):
    run = tmp_path / "run"
    (run / "nextroot").mkdir(parents=True)
    calls = []
    monkeypatch.setattr(os.path, "ismount", lambda path: True)
    assert not handover.relocate_run(
        mount=lambda *a: calls.append(a), run=run, marker=run / "none.json"
    )
    assert calls == []


def test_relocate_main_reports_failure(monkeypatch, capsys):
    def boom(**_kwargs):
        raise OSError(16, "busy")

    monkeypatch.setattr(handover, "relocate_run", boom)
    assert handover.relocate_main() == 1
    assert "EBUSY" in capsys.readouterr().out


_REAL_TMPFS = """
import tempfile
from chutes_owner_vm_stage0 import handover
target = tempfile.mkdtemp()
handover._libc_mount()("tmpfs", target, "tmpfs", handover.RUN_TMPFS_FLAGS, handover.RUN_TMPFS_DATA)
print("mounted")
"""


def test_the_run_tmpfs_mount_is_accepted_by_the_kernel():
    """The fake mount above does not parse the data string, and the kernel's tmpfs refuses
    ``nosuid,nodev`` there with EINVAL. This runs the module's own syscall in a private user and
    mount namespace (no effect on the host)."""
    unshare = shutil.which("unshare")
    if unshare is None:
        pytest.skip("no unshare(1)")
    probe = subprocess.run(  # nosec B603 - fixed argv
        [unshare, "-Urm", "true"], capture_output=True, check=False
    )
    if probe.returncode != 0:
        pytest.skip("unprivileged user namespaces are not available here")
    result = subprocess.run(  # nosec B603 - fixed argv
        [unshare, "-Urm", sys.executable, "-P", "-c", _REAL_TMPFS],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "mounted"
