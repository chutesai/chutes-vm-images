"""The private guest-memory tmpfs helper (chutes_guest_common.private_tmpfs).

The mount-table check reads /proc/self/mountinfo-shaped fixtures; no mount is ever performed.
"""

from types import SimpleNamespace

import pytest
from chutes_guest_common import private_tmpfs

ROOT_LINE = "22 1 0:21 / / rw,relatime shared:1 - ext4 /dev/vda1 rw\n"
RUN_LINE = "24 22 0:23 / /run rw,nosuid,nodev,noexec,relatime shared:5 - tmpfs tmpfs rw,mode=755\n"


def _mountinfo(tmp_path, *lines):
    path = tmp_path / "mountinfo"
    path.write_text(ROOT_LINE + RUN_LINE + "".join(lines))
    return str(path)


def _line(
    mount_point,
    options,
    fstype="tmpfs",
    super_options="rw,size=65536k,mode=750,gid=992",
):
    return f"90 24 0:55 / {mount_point} {options} shared:40 - {fstype} tmpfs {super_options}\n"


def test_private_tmpfs_requires_type_mount_point_and_all_three_flags(tmp_path):
    good = _mountinfo(
        tmp_path, _line("/run/chutes-agent", "rw,nosuid,nodev,noexec,relatime")
    )
    assert private_tmpfs.is_private_tmpfs("/run/chutes-agent", mountinfo=good)
    assert private_tmpfs.is_private_tmpfs("/run/chutes-agent/", mountinfo=good)
    # A directory inside a tmpfs is not the mount point (the /run tmpfs does not qualify).
    assert not private_tmpfs.is_private_tmpfs(
        "/run/chutes-agent/secrets", mountinfo=good
    )
    for options in ("rw,nodev,noexec", "rw,nosuid,noexec", "rw,nosuid,nodev"):
        other = tmp_path / options.replace(",", "-")
        other.mkdir()
        table = _mountinfo(other, _line("/run/chutes-agent", options))
        assert not private_tmpfs.is_private_tmpfs("/run/chutes-agent", mountinfo=table)
    # Any other filesystem type (e.g. the host-backed scratch) is refused.
    ext4 = tmp_path / "ext4"
    ext4.mkdir()
    table = _mountinfo(
        ext4, _line("/run/chutes-agent", "rw,nosuid,nodev,noexec", fstype="ext4")
    )
    assert not private_tmpfs.is_private_tmpfs("/run/chutes-agent", mountinfo=table)
    absent = tmp_path / "absent"
    absent.mkdir()
    assert not private_tmpfs.is_private_tmpfs(
        "/run/chutes-agent", mountinfo=_mountinfo(absent)
    )
    assert not private_tmpfs.is_private_tmpfs(
        "/run/chutes-agent", mountinfo=str(tmp_path / "missing")
    )


def test_the_visible_top_most_mount_decides(tmp_path):
    # A later over-mount of the same point (e.g. a host-backed disk over the tmpfs) wins.
    table = _mountinfo(
        tmp_path,
        _line("/run/chutes-agent", "rw,nosuid,nodev,noexec"),
        _line("/run/chutes-agent", "rw,nosuid,nodev,noexec", fstype="ext4"),
    )
    assert not private_tmpfs.is_private_tmpfs("/run/chutes-agent", mountinfo=table)
    reverse = tmp_path / "reverse"
    reverse.mkdir()
    table = _mountinfo(
        reverse,
        _line("/run/chutes-agent", "rw", fstype="ext4"),
        _line("/run/chutes-agent", "rw,nosuid,nodev,noexec"),
    )
    assert private_tmpfs.is_private_tmpfs("/run/chutes-agent", mountinfo=table)


def test_the_check_never_reads_the_root_inode_mode_or_owner(tmp_path):
    """The services chmod/chown the mount root after mounting; only the table matters."""
    table = _mountinfo(
        tmp_path,
        _line(
            "/run/chutes-agent", "rw,nosuid,nodev,noexec", super_options="rw,mode=777"
        ),
    )
    assert private_tmpfs.is_private_tmpfs("/run/chutes-agent", mountinfo=table)
    source = open(private_tmpfs.__file__, encoding="utf-8").read()
    assert "st_mode" not in source and "st_uid" not in source and "stat(" not in source


def test_escaped_mount_points_are_decoded(tmp_path):
    table = _mountinfo(tmp_path, _line("/run/with\\040space", "rw,nosuid,nodev,noexec"))
    assert private_tmpfs.is_private_tmpfs("/run/with space", mountinfo=table)


def test_mount_argv_is_exact():
    assert private_tmpfs.mount_argv(
        "/run/chutes-agent", 64 * 2**20, mode=0o750, gid=992
    ) == [
        "mount",
        "-t",
        "tmpfs",
        "-o",
        "nosuid,nodev,noexec,mode=750,gid=992,size=67108864",
        "tmpfs",
        "/run/chutes-agent",
    ]
    for kwargs in (
        {"size_bytes": 0, "mode": 0o700, "gid": 0},
        {"size_bytes": True, "mode": 0o700, "gid": 0},
        {"size_bytes": 1, "mode": 0o700, "gid": -1},
        {"size_bytes": 1, "mode": 0o17777, "gid": 0},
    ):
        with pytest.raises(ValueError):
            private_tmpfs.mount_argv("/run/x", **kwargs)


def test_ensure_is_idempotent_and_fails_closed(tmp_path):
    target = tmp_path / "state"
    mounted = _mountinfo(tmp_path, _line(str(target), "rw,nosuid,nodev,noexec"))
    calls = []

    def runner(argv, **_kwargs):
        calls.append(argv)
        return SimpleNamespace(returncode=0)

    # Already a private tmpfs: nothing is mounted (agent restart).
    assert (
        private_tmpfs.ensure_private_tmpfs(
            target, 2**20, runner=runner, mountinfo=mounted
        )
        is False
    )
    assert calls == []
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    empty = _mountinfo(empty_dir)
    # Not mounted: the exact argv runs; a table that still shows no tmpfs afterwards refuses.
    with pytest.raises(RuntimeError, match="not a private tmpfs"):
        private_tmpfs.ensure_private_tmpfs(
            target, 2**20, mode=0o750, gid=7, runner=runner, mountinfo=empty
        )
    assert calls == [private_tmpfs.mount_argv(target, 2**20, mode=0o750, gid=7)]
    assert target.is_dir()

    def failing(argv, **_kwargs):
        return SimpleNamespace(returncode=32)

    with pytest.raises(RuntimeError, match="could not mount"):
        private_tmpfs.ensure_private_tmpfs(
            target, 2**20, runner=failing, mountinfo=empty
        )
    # A mount that succeeds and shows up in the table is reported as done by this call.
    state = {"mounted": False}
    table = tmp_path / "live-mountinfo"
    table.write_text(ROOT_LINE)

    def mounting(argv, **_kwargs):
        state["mounted"] = True
        table.write_text(ROOT_LINE + _line(str(target), "rw,nosuid,nodev,noexec"))
        return SimpleNamespace(returncode=0)

    assert (
        private_tmpfs.ensure_private_tmpfs(
            target, 2**20, runner=mounting, mountinfo=str(table)
        )
        is True
    )
    assert state["mounted"]


def test_module_runs_nothing_at_import():
    source = open(private_tmpfs.__file__, encoding="utf-8").read()
    body = source.split('"""', 2)[2]
    top_level_calls = [
        line
        for line in body.splitlines()
        if line
        and not line.startswith((" ", "def ", "from ", "import ", "#", ")", "@"))
        and "=" not in line
    ]
    assert top_level_calls == []
