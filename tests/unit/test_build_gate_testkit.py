"""The build-tool test gate: skip by default, fail on a missing prerequisite once asked for."""

from __future__ import annotations

import os
import stat
import sys
from pathlib import Path

import pytest

UNIT_DIR = Path(__file__).resolve().parent
if str(UNIT_DIR) not in sys.path:
    sys.path.insert(0, str(UNIT_DIR))
import build_gate_testkit as gate  # noqa: E402

# The tools the gated seal, determinism and export tests drive.
BUILD_TOOLS = (
    "mke2fs",
    "debugfs",
    "e2fsck",
    "dumpe2fs",
    "mksquashfs",
    "unsquashfs",
    "qemu-img",
    "pigz",
    "gzip",
    "tar",
    "cmp",
    "losetup",
    "blkdiscard",
)


@pytest.fixture
def ungated(monkeypatch):
    monkeypatch.delenv(gate.REQUIRE_VARIABLE, raising=False)


@pytest.fixture
def gated(monkeypatch):
    monkeypatch.setenv(gate.REQUIRE_VARIABLE, "1")


def test_missing_tool_skips_without_the_gate(ungated):
    with pytest.raises(pytest.skip.Exception, match="no-such-build-tool unavailable"):
        gate.require_tools("sh", "no-such-build-tool")


def test_missing_tool_fails_under_the_gate(gated):
    with pytest.raises(pytest.fail.Exception, match="no-such-build-tool unavailable"):
        gate.require_tools("no-such-build-tool")


@pytest.mark.parametrize("value", ["", "0", "true", "yes", " 1"])
def test_only_exactly_one_selects_the_gate(monkeypatch, value):
    monkeypatch.setenv(gate.REQUIRE_VARIABLE, value)
    assert not gate.required()
    with pytest.raises(pytest.skip.Exception):
        gate.require_tools("no-such-build-tool")


def test_present_tools_pass(gated):
    gate.require_tools("sh")


def test_root_required(gated, monkeypatch):
    monkeypatch.setattr(gate.os, "geteuid", lambda: 1000)
    with pytest.raises(pytest.fail.Exception, match="root required"):
        gate.require_root()
    monkeypatch.setattr(gate.os, "geteuid", lambda: 0)
    gate.require_root()


def test_loop_device_needs_the_loop_control_node(ungated, monkeypatch, tmp_path):
    monkeypatch.setattr(gate.os, "geteuid", lambda: 0)
    monkeypatch.setattr(gate.shutil, "which", lambda tool: "/usr/sbin/" + tool)
    monkeypatch.setattr(gate, "LOOP_CONTROL", str(tmp_path / "loop-control"))
    with pytest.raises(pytest.skip.Exception, match="loop-control"):
        gate.require_loop_device()
    (tmp_path / "loop-control").touch()
    gate.require_loop_device()


def test_second_filesystem_unset_or_missing(gated, monkeypatch, tmp_path):
    monkeypatch.delenv(gate.SECOND_FS_VARIABLE, raising=False)
    with pytest.raises(pytest.fail.Exception, match="is not set"):
        with gate.second_filesystem(tmp_path):
            pass
    monkeypatch.setenv(gate.SECOND_FS_VARIABLE, str(tmp_path / "absent"))
    with pytest.raises(pytest.fail.Exception, match="is not a directory"):
        with gate.second_filesystem(tmp_path):
            pass


def test_second_filesystem_must_differ_in_st_dev(ungated, monkeypatch, tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.setenv(gate.SECOND_FS_VARIABLE, str(other))
    with pytest.raises(pytest.skip.Exception, match="on one filesystem"):
        with gate.second_filesystem(tmp_path):
            pass


def test_second_filesystem_yields_a_fresh_removed_directory(
    gated, monkeypatch, tmp_path
):
    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.setenv(gate.SECOND_FS_VARIABLE, str(other))
    devices = {str(other): 2, str(tmp_path): 1}
    monkeypatch.setattr(gate, "_device", lambda path: devices[str(path)])
    with gate.second_filesystem(tmp_path) as directory:
        assert directory.parent == other
        assert directory.is_dir() and not any(directory.iterdir())
    assert not directory.exists()


def test_builder_provides_every_prerequisite(tmp_path):
    """Under the gate: root, a loop device, the tools and a second
    filesystem that allows device nodes."""
    gate.require_root()
    gate.require_loop_device()
    gate.require_tools(*BUILD_TOOLS)
    with gate.second_filesystem(tmp_path) as directory:
        assert os.stat(directory).st_dev != os.stat(tmp_path).st_dev
        # The seal's staging calls mknod in its work dir, so that filesystem must not be nodev.
        node = directory / "null"
        os.mknod(node, stat.S_IFCHR | 0o600, os.makedev(1, 3))
        with open(node, "rb") as handle:
            assert handle.read(1) == b""
