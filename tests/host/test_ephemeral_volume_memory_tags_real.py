"""The in-memory-tags scratch against the real binaries and kernel: on a loop device, a block the
host replays, moves or never wrote reads as an error, while the current content reads back.

Needs ``CHUTES_TEST_CRYPTSETUP_BIN=<cryptsetup >= 2.8>`` and ``CHUTES_TEST_CRYPTSETUP_PRIVILEGED=1``
(root; a kernel with dm-crypt, dm-integrity and loop); run it in the privileged container of
``test_ephemeral_volume_real_cryptsetup.py``.
"""

from __future__ import annotations

import asyncio
import errno
import mmap
import os
import re
import shutil
import subprocess
import time

import pytest
from chutes_guest_common import ephemeral_volume

BIN_VARIABLE = "CHUTES_TEST_CRYPTSETUP_BIN"
PRIVILEGED_VARIABLE = "CHUTES_TEST_CRYPTSETUP_PRIVILEGED"
BLOCK = 4096


@pytest.fixture
def privileged():
    path = os.environ.get(BIN_VARIABLE)
    if not path or os.environ.get(PRIVILEGED_VARIABLE) != "1":
        pytest.skip(
            f"set {BIN_VARIABLE}=<cryptsetup >= 2.8> and {PRIVILEGED_VARIABLE}=1 (root, loop "
            "devices, dm-crypt and dm-integrity) for the real in-memory-tags run"
        )
    problems = [] if os.geteuid() == 0 else ["not running as root"]
    if not (os.path.isfile(path) and os.access(path, os.X_OK)):
        problems.append(f"{BIN_VARIABLE}={path} is not an executable file")
    else:
        version = subprocess.run(
            [path, "--version"], capture_output=True, text=True, check=False
        ).stdout
        found = re.match(r"cryptsetup (\d+)\.(\d+)\.", version)
        if not found or (int(found.group(1)), int(found.group(2))) < (2, 8):
            problems.append(f"{path} reports {version.strip()!r}, not >= 2.8")
    problems += [
        f"{tool} is not on PATH"
        for tool in ("losetup", "integritysetup", "dmsetup", "blockdev", "mkfs.ext4")
        if shutil.which(tool) is None
    ]
    if problems:
        pytest.fail(f"{PRIVILEGED_VARIABLE}=1 but " + "; ".join(problems))
    return path


def _run(argv, **kwargs):
    return subprocess.run(
        argv, capture_output=True, text=True, check=True, **kwargs
    ).stdout


class Direct:
    """O_DIRECT whole-block I/O on one device."""

    def __init__(self, path):
        self.fd = os.open(path, os.O_RDWR | os.O_DIRECT | os.O_CLOEXEC)
        self.buffer = mmap.mmap(-1, BLOCK)

    def write(self, block, payload):
        self.buffer.seek(0)
        self.buffer.write(payload)
        assert os.pwritev(self.fd, [self.buffer], block * BLOCK) == BLOCK
        os.fsync(self.fd)

    def read(self, block):
        self.buffer.seek(0)
        self.buffer.write(bytes(BLOCK))
        assert os.preadv(self.fd, [self.buffer], block * BLOCK) == BLOCK
        return bytes(self.buffer)

    def close(self):
        os.close(self.fd)
        self.buffer.close()


def _host_block(backing, block, data=None):
    """The host's view: read (or overwrite) one block of the data device's backing file. The
    data device maps 1:1 (no LUKS header on it, integrity data at offset 0)."""
    with open(backing, "r+b") as handle:
        handle.seek(block * BLOCK)
        if data is None:
            return handle.read(BLOCK)
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
        return None


def _refused(device, block):
    with pytest.raises(OSError) as raised:
        device.read(block)
    assert raised.value.errno in (errno.EIO, errno.EILSEQ), raised.value


@pytest.mark.parametrize("logical_block", [512, 4096])
def test_real_memory_tags_refuse_a_replayed_moved_or_unwritten_block(
    privileged, tmp_path, monkeypatch, logical_block
):
    monkeypatch.setenv("PATH", f"{os.path.dirname(privileged)}:{os.environ['PATH']}")
    backing = tmp_path / "data.img"
    with open(backing, "wb") as handle:
        handle.truncate(512 * 2**20)
    loop = _run(
        [
            "losetup",
            "--find",
            "--show",
            "--sector-size",
            str(logical_block),
            str(backing),
        ]
    ).strip()
    mapper = f"memtags-real-{logical_block}-{os.getpid()}"
    tags = f"{mapper}{ephemeral_volume.TAGS_SUFFIX}"
    tag_loop = None
    try:
        copy = asyncio.run(
            ephemeral_volume.prepare_memory_tagged_volume(
                loop, mapper, command=ephemeral_volume._subprocess_command
            )
        )
        copy.close()
        try:
            # the tag store: an autoclear loop device on the memfd, the tags table's meta_device
            table = _run(["dmsetup", "table", tags]).split()
            meta = next(o for o in table if o.startswith("meta_device:")).split(":", 1)[
                1
            ]
            (tag_loop,) = [
                name
                for name in os.listdir("/sys/block")
                if name.startswith("loop")
                and _run(["cat", f"/sys/block/{name}/dev"]).strip() == meta
            ]
            assert _run(
                ["cat", f"/sys/block/{tag_loop}/loop/backing_file"]
            ).strip() == (f"/memfd:{tags} (deleted)")
            assert _run(["cat", f"/sys/block/{tag_loop}/loop/autoclear"]).strip() == "1"
            assert "internal_hash:sha256" in table and table[6] == "D"
            device = Direct(f"/dev/mapper/{mapper}")
            try:
                first, second, other = (
                    os.urandom(BLOCK),
                    os.urandom(BLOCK),
                    os.urandom(BLOCK),
                )
                device.write(16, first)
                device.write(17, other)
                earlier = _host_block(backing, 16)
                device.write(16, second)
                assert device.read(16) == second
                # replay: the host serves block 16's earlier valid content
                _host_block(backing, 16, earlier)
                _refused(device, 16)
                # move: the host serves block 17's content at block 16
                _host_block(backing, 16, _host_block(backing, 17))
                _refused(device, 16)
                # never written since the format
                _refused(device, 18)
                # the current content still reads once the host serves it again
                device.write(16, first)
                assert device.read(16) == first
                assert device.read(17) == other
            finally:
                device.close()
            _run(
                [
                    "mkfs.ext4",
                    "-q",
                    "-F",
                    "-O",
                    "project,quota",
                    "-E",
                    "quotatype=prjquota,lazy_itable_init=0",
                    f"/dev/mapper/{mapper}",
                ]
            )
        finally:
            subprocess.run(["cryptsetup", "close", mapper], check=False)
            subprocess.run(["integritysetup", "close", tags], check=False)
        assert not os.path.exists(f"/dev/mapper/{mapper}")
        assert not os.path.exists(f"/dev/mapper/{tags}")
        # autoclear: closing the tags mapping detached the tag store's loop device
        assert tag_loop is not None
        for _ in range(50):
            if not os.path.exists(f"/sys/block/{tag_loop}/loop/backing_file"):
                break
            time.sleep(0.1)
        assert not os.path.exists(f"/sys/block/{tag_loop}/loop/backing_file")
    finally:
        subprocess.run(["losetup", "-d", loop], check=False)
