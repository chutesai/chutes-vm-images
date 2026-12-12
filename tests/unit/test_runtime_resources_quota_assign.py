"""ProjectQuota.assign tags only directories and regular files with the project.

A FIFO that a stopped or failed container left in its storage must never be opened: a blocking open of a
FIFO with no writer hangs forever, and assign runs under the agent's lifecycle lock. Sockets and
device nodes are skipped for the same reason (no FS_IOC_FSGETXATTR on them).
"""

import os
import socket
import stat
from pathlib import Path

from chutes_agent import runtime_resources


def _quota(root):
    quota = object.__new__(runtime_resources.ProjectQuota)
    quota.root = Path(root).resolve(strict=True)
    quota.device = "/dev/mapper/test"
    return quota


def _fake_ioctls(monkeypatch, opened):
    real_open = os.open

    def recording_open(path, flags, *args):
        opened.append((Path(path), flags))
        return real_open(path, flags, *args)

    def fake_ioctl(fd, request, arg, *rest):
        if request == runtime_resources.FSGETXATTR:
            arg[:] = bytes(len(arg))
        return 0

    monkeypatch.setattr(runtime_resources.os, "open", recording_open)
    monkeypatch.setattr(runtime_resources.fcntl, "ioctl", fake_ioctl)


def test_assign_skips_fifos_sockets_and_links(tmp_path, monkeypatch):
    tree = tmp_path / "storage"
    (tree / "overlay").mkdir(parents=True)
    regular = tree / "overlay" / "layer.tar"
    regular.write_bytes(b"x")
    fifo = tree / "overlay" / "exit-fifo"
    os.mkfifo(fifo)
    sock_path = tree / "overlay" / "attach.sock"
    sock = socket.socket(socket.AF_UNIX)
    sock.bind(str(sock_path))
    (tree / "link").symlink_to(regular)
    opened = []
    _fake_ioctls(monkeypatch, opened)
    try:
        _quota(tmp_path).assign(tree, 100)
    finally:
        sock.close()
    paths = {path for path, _flags in opened}
    assert paths == {tree, tree / "overlay", regular}
    assert all(
        flags & os.O_NONBLOCK and flags & os.O_NOFOLLOW for _path, flags in opened
    )
    assert stat.S_ISFIFO(fifo.lstat().st_mode)


def test_assign_still_tags_every_directory_and_regular_file(tmp_path, monkeypatch):
    tree = tmp_path / "storage"
    (tree / "a" / "b").mkdir(parents=True)
    files = [tree / "top", tree / "a" / "mid", tree / "a" / "b" / "leaf"]
    for path in files:
        path.write_bytes(b"x")
    opened = []
    _fake_ioctls(monkeypatch, opened)
    _quota(tmp_path).assign(tree, 101)
    assert {path for path, _flags in opened} == {
        tree,
        tree / "a",
        tree / "a" / "b",
        *files,
    }
