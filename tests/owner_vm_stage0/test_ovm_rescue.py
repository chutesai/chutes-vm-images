"""Rescue mode: the stage-0 sshd's configuration, its host key, root's shell in this boot,
and the start order (mount only when e2fsck -n found the filesystem clean)."""

import stat

import pytest
from chutes_owner_vm_stage0 import rescue


def test_the_rescue_sshd_is_root_only_on_the_overlay():
    config = rescue.sshd_config(rescue.RESCUE_DIR).splitlines()
    for line in (
        "ListenAddress 10.66.0.1",
        "Port 22",
        "AllowUsers root",
        "PermitRootLogin prohibit-password",
        "PasswordAuthentication no",
        "KbdInteractiveAuthentication no",
        "AuthenticationMethods publickey",
        "UsePAM no",
        "AuthorizedKeysFile /run/chutes-owner-vm-rescue/authorized_keys/%u",
        "HostKey /run/chutes-owner-vm-rescue/ssh_host_ed25519_key",
    ):
        assert line in config
    assert not any(line.startswith("ListenAddress 0.0.0.0") for line in config)


def test_the_host_key_and_access_files(tmp_path):
    directory = tmp_path / "rescue"
    public = rescue.prepare_host_key(directory)
    assert public.startswith("ssh-ed25519 ") and len(public.split()) == 2
    assert stat.S_IMODE(directory.stat().st_mode) == 0o700
    assert stat.S_IMODE((directory / "ssh_host_ed25519_key").stat().st_mode) == 0o600
    rescue.write_access(
        {"root": ["ssh-ed25519 AAAA a", "ssh-ed25519 BBBB b"]}, directory
    )
    keys = directory / "authorized_keys" / "root"
    assert keys.read_text() == "ssh-ed25519 AAAA a\nssh-ed25519 BBBB b\n"
    assert stat.S_IMODE(keys.stat().st_mode) == 0o600
    assert stat.S_IMODE((directory / "sshd_config").stat().st_mode) == 0o600


def test_root_gets_bash_and_a_non_password_entry_in_this_boot_only(tmp_path):
    etc = tmp_path / "etc"
    etc.mkdir()
    (etc / "passwd").write_text(
        "root:x:0:0:root:/root:/usr/sbin/nologin\nmessagebus:x:100:101::/:/usr/sbin/nologin\n"
    )
    (etc / "shadow").write_text("root:!:19675:0:99999:7:::\nmessagebus:!:19675::::::\n")
    (etc / "shadow").chmod(0o640)
    rescue.root_shell(etc)
    assert (etc / "passwd").read_text().splitlines()[
        0
    ] == "root:x:0:0:root:/root:/bin/bash"
    assert (etc / "passwd").read_text().splitlines()[1].endswith("/usr/sbin/nologin")
    assert (etc / "shadow").read_text().splitlines()[0] == "root:*:19675:0:99999:7:::"
    assert stat.S_IMODE((etc / "shadow").stat().st_mode) == 0o640


@pytest.mark.parametrize("clean", [True, False])
@pytest.mark.asyncio
async def test_start_mounts_only_a_clean_filesystem_then_starts_sshd(
    runner, monkeypatch, clean, tmp_path
):
    monkeypatch.setattr(rescue, "root_shell", lambda: None)
    monkeypatch.setattr(rescue, "RESCUE_MOUNT", tmp_path / "mnt-owner")
    await rescue.start(runner, mount_clean=clean, root_device="/dev/mapper/owner-root")
    argvs = [argv for argv, _ in runner.calls]
    if clean:
        assert argvs[0] == [
            "mount",
            "-o",
            "rw",
            "/dev/mapper/owner-root",
            str(tmp_path / "mnt-owner"),
        ]
    else:
        assert not any(
            argv[0] == "mount" for argv in argvs
        )  # opened, unmounted: repair by hand
    assert argvs[-1] == ["systemctl", "start", "owner-vm-rescue-sshd.service"]
