"""Real filesystem cases for the pre-seal BYOVM entrypoint check."""

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "ansible/guest/roles/chutes-vm-guest/files/validate-application-entrypoint.py"
)
SPEC = importlib.util.spec_from_file_location("vm_entrypoint_build", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


@pytest.fixture
def application(tmp_path):
    tmp_path.chmod(0o755)
    directory = tmp_path / "opt/application"
    directory.mkdir(parents=True)
    for path in (tmp_path / "opt", directory):
        path.chmod(0o755)
    executable = directory / "run"
    executable.write_bytes(b"#!/bin/sh\nexit 0\n")
    executable.chmod(0o555)
    return tmp_path, executable


def validate(root, entrypoint="/opt/application/run"):
    MODULE.validate_entrypoint(entrypoint, root=root, owner_uid=os.getuid())


def test_accepts_real_immutable_executable(application):
    root, _ = application
    validate(root)


@pytest.mark.parametrize(
    "entrypoint",
    [
        "/opt/application/../run",
        "/opt/application/./run",
        "/opt/application//run",
        "/opt/application/run/",
        "/opt/application/run\n",
        "/usr/bin/run",
        "opt/application/run",
        "/opt/application/" + "x" * 769,
    ],
)
def test_rejects_noncanonical_or_unbounded_path(application, entrypoint):
    root, _ = application
    with pytest.raises(ValueError):
        validate(root, entrypoint)


@pytest.mark.parametrize("ancestor", [False, True])
def test_rejects_symlink_file_and_ancestor(application, ancestor):
    root, executable = application
    target = executable.parent if ancestor else executable
    moved = target.with_name(target.name + "-actual")
    target.rename(moved)
    target.symlink_to(moved)
    with pytest.raises((OSError, ValueError)):
        validate(root)


def test_rejects_hardlink_alias(application):
    root, executable = application
    os.link(executable, executable.with_name("alias"))
    with pytest.raises(ValueError):
        validate(root)


def test_missing_file_and_fifo_fail_without_opening_special_files(
    application, monkeypatch
):
    root, executable = application
    executable.unlink()
    with pytest.raises(FileNotFoundError):
        validate(root)
    os.mkfifo(executable, 0o555)
    original_open = MODULE.os.open

    def reject_special_open(path, flags, *args, **kwargs):
        if flags & os.O_NONBLOCK:
            pytest.fail("Special entrypoint must be rejected before opening it")
        return original_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(MODULE.os, "open", reject_special_open)
    with pytest.raises(ValueError):
        validate(root)


@pytest.mark.parametrize("mode", [0o644, 0o500, 0o775, 0o757, 0o4555, 0o2555])
def test_rejects_nonexecutable_writable_or_privileged_file(application, mode):
    root, executable = application
    executable.chmod(mode)
    with pytest.raises(ValueError):
        validate(root)


@pytest.mark.parametrize("mode", [0o775, 0o757, 0o700])
def test_rejects_mutable_or_unsearchable_ancestor(application, mode):
    root, executable = application
    executable.parent.chmod(mode)
    with pytest.raises(ValueError):
        validate(root)


def test_rejects_wrong_owner_and_empty_file(application):
    root, executable = application
    with pytest.raises(ValueError):
        MODULE.validate_entrypoint(
            "/opt/application/run", root=root, owner_uid=os.getuid() + 1
        )
    executable.chmod(0o755)
    executable.write_bytes(b"")
    executable.chmod(0o555)
    with pytest.raises(ValueError):
        validate(root)


def test_rejects_inaccessible_root(application):
    root, _ = application
    root.chmod(0o700)
    with pytest.raises(ValueError):
        validate(root)


def test_application_binding_survives_copy_but_binds_bytes_names_and_file_modes(
    application, tmp_path
):
    root, executable = application
    source = executable.parent
    (source / "assets").mkdir()
    (source / "assets/data").write_bytes(b"application data\n")
    original = MODULE.application_tree_sha256(source)
    copied = tmp_path / "copied"
    shutil.copytree(source, copied)
    assert MODULE.application_tree_sha256(copied) == original
    (copied / "run").chmod(0o755)
    assert MODULE.application_tree_sha256(copied) != original
    (copied / "run").chmod(0o555)
    (copied / "assets/data").write_bytes(b"changed data\n")
    assert MODULE.application_tree_sha256(copied) != original
    (copied / "assets/data").write_bytes(b"application data\n")
    (copied / "assets/data").rename(copied / "assets/renamed")
    assert MODULE.application_tree_sha256(copied) != original
    (copied / "assets/renamed").rename(copied / "assets/data")
    (copied / "assets").chmod(0o755)
    assert MODULE.application_tree_sha256(copied) == original


@pytest.mark.parametrize("kind", ["symlink", "directory-link", "hardlink", "fifo"])
def test_application_import_rejects_aliases_and_special_files(application, kind):
    _, executable = application
    extra = executable.with_name("extra")
    if kind == "symlink":
        extra.symlink_to(executable)
    elif kind == "directory-link":
        extra.symlink_to(executable.parent)
    elif kind == "hardlink":
        os.link(executable, extra)
    else:
        os.mkfifo(extra)
    with pytest.raises(ValueError):
        MODULE.application_tree_sha256(executable.parent)


def test_application_import_rejects_ancestor_links_traversal_and_empty_tree(
    application, tmp_path
):
    _, executable = application
    link = tmp_path / "alias"
    link.symlink_to(executable.parent.parent)
    with pytest.raises(OSError):
        MODULE.application_tree_sha256(link / "application")
    with pytest.raises(ValueError, match="traversal"):
        MODULE.application_tree_sha256(executable.parent / ".." / "application")
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="no regular files"):
        MODULE.application_tree_sha256(empty)


@pytest.mark.parametrize("mode", [0o666, 0o775, 0o4555, 0o2555])
def test_application_import_refuses_writable_or_privileged_file_modes(
    application, mode
):
    _, executable = application
    executable.chmod(mode)
    with pytest.raises(ValueError, match="writable or privileged: run "):
        MODULE.application_tree_sha256(executable.parent)


def test_application_import_rejects_a_file_changed_while_hashing(
    application, monkeypatch
):
    _, executable = application
    original_read = MODULE.os.read
    changed = False

    def racing_read(descriptor, count):
        nonlocal changed
        data = original_read(descriptor, count)
        if data and not changed:
            changed = True
            executable.chmod(0o755)
            executable.write_bytes(b"replacement bytes\n")
        return data

    monkeypatch.setattr(MODULE.os, "read", racing_read)
    with pytest.raises(ValueError, match="changed during import"):
        MODULE.application_tree_sha256(executable.parent)


def test_real_application_import_command_rejects_a_changed_copy(application):
    _, executable = application
    digest = MODULE.application_tree_sha256(executable.parent)
    command = [
        sys.executable,
        str(SCRIPT),
        "--application-dir",
        str(executable.parent),
        "--expected-sha256",
        digest,
    ]
    accepted = subprocess.run(command, capture_output=True, text=True, check=False)
    assert accepted.returncode == 0, accepted.stderr
    executable.chmod(0o755)
    changed = subprocess.run(command, capture_output=True, text=True, check=False)
    assert changed.returncode != 0
    assert "differs from the build input" in changed.stderr


def test_reference_gpu_owner_application_is_a_valid_explicit_import():
    directory = SCRIPT.parents[5] / "examples/byovm/gpu"
    # Validate input files only: never execute the app or a CUDA workload here.
    assert (directory / "owner-demo").stat().st_mode & 0o777 == 0o755
    assert len(MODULE.application_tree_sha256(directory)) == 64


def test_the_checked_digest_can_be_printed_first(tmp_path):
    """An owner build names its application's digest: this prints it, and the build checks it."""
    import subprocess
    import sys

    application = tmp_path / "app"
    application.mkdir(mode=0o755)
    (application / "run").write_text("#!/bin/sh\n")
    (application / "run").chmod(0o755)
    path = Path(__file__).resolve().parents[2] / (
        "ansible/guest/roles/chutes-vm-guest/files/validate-application-entrypoint.py"
    )

    def tool(*arguments):
        return subprocess.run(
            [sys.executable, str(path), *arguments], capture_output=True, text=True, check=False
        )

    printed = tool("--application-dir", str(application))
    assert printed.returncode == 0 and len(printed.stdout.strip()) == 64
    checked = ("--application-dir", str(application), "--expected-sha256")
    assert tool(*checked, printed.stdout.strip()).returncode == 0
    assert "differs from the build input" in tool(*checked, "0" * 64).stderr
    assert tool("/opt/application/run", "--application-dir", str(application)).returncode == 1
