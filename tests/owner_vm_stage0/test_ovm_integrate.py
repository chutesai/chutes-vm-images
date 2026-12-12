"""Offline integration of an owner root: every file edit (no ManageForeignRoutes=no, fstab sanitised
every line), and no write through a planted symlink."""

import os
import stat

import pytest
from chutes_owner_vm_stage0 import integrate
from chutes_owner_vm_stage0.protocol import Refusal

UBUNTU_FSTAB = (
    "# /etc/fstab\n"
    "LABEL=cloudimg-rootfs\t/\t ext4\tdiscard,commit=30,errors=remount-ro\t0 1\n"
    "LABEL=BOOT\t/boot\text4\tdefaults\t0 2\n"
    "LABEL=UEFI\t/boot/efi\tvfat\tumask=0077\t0 1\n"
)
SSHD_CONFIG = (
    "# stock\n"
    "Port 22\n"
    "HostKey /etc/ssh/ssh_host_rsa_key\n"
    "  listenaddress 0.0.0.0\n"
    "Include /etc/ssh/sshd_config.d/*.conf\n"
    "PasswordAuthentication yes\n"
)


def owner_root(tmp_path, *, networkd=True, sshd=True, os_release=True):
    root = tmp_path / "root"
    for directory in (
        "etc/netplan",
        "etc/network",
        "etc/ssh/sshd_config.d",
        "etc/systemd/system",
        "etc/systemd/network",
        "etc/cloud",
        "etc/apt",
        "usr/lib/systemd/system",
        "usr/sbin",
        "var/lib/dpkg",
    ):
        (root / directory).mkdir(parents=True, exist_ok=True)
    if os_release:
        (root / "etc/os-release").write_text(
            'PRETTY_NAME="Ubuntu 24.04.5 LTS"\nID=ubuntu\nVERSION_ID="24.04"\n'
        )
    (root / "usr/lib/systemd/systemd").write_text("elf")
    for unit in (
        "systemd-networkd.service",
        "systemd-networkd.socket",
        "systemd-resolved.service",
        "systemd-networkd-wait-online.service",
    ):
        if networkd or unit != "systemd-networkd.service":
            (root / "usr/lib/systemd/system" / unit).write_text("[Unit]\n")
    if sshd:
        (root / "usr/sbin/sshd").write_text("elf")
    (root / "etc/fstab").write_text(UBUNTU_FSTAB)
    (root / "etc/netplan/50-cloud-init.yaml").write_text("network: {}\n")
    (root / "etc/network/interfaces").write_text("auto eth0\n")
    (root / "etc/systemd/network/99-all.network").write_text("[Match]\nName=*\n")
    (root / "etc/ssh/sshd_config").write_text(SSHD_CONFIG)
    (root / "etc/ssh/sshd_config.d/50-cloud-init.conf").write_text(
        "HostKey /etc/ssh/x\nPasswordAuthentication yes\n"
    )
    (root / "etc/ssh/ssh_host_rsa_key").write_text("old private")
    (root / "etc/ssh/ssh_host_rsa_key.pub").write_text("ssh-rsa AAAA old")
    (root / "etc/machine-id").write_text("0123456789abcdef0123456789abcdef\n")
    (root / "etc/passwd").write_text(
        "root:x:0:0:root:/root:/bin/bash\nalice:x:1000:1001::/home/alice:/bin/bash\n"
    )
    return root


async def integrate_root(root, runner):
    runner.answer("dpkg-divert --root", b"")
    return await integrate.integrate(str(root), runner)


@pytest.mark.asyncio
async def test_the_fstab_keeps_only_the_owner_root_line(tmp_path, runner):
    root = owner_root(tmp_path)
    await integrate_root(root, runner)
    active = [
        line
        for line in (root / "etc/fstab").read_text().splitlines()
        if line and not line.startswith("#")
    ]
    assert active == ["/dev/mapper/owner-root / ext4 errors=remount-ro 0 0"]
    text = (root / "etc/fstab").read_text()
    assert (
        "#chutes-owner-vm: LABEL=UEFI\t/boot/efi" in text
    )  # The imported ESP line never mounts


@pytest.mark.asyncio
async def test_sshd_include_first_cumulative_lines_commented_and_the_drop_in(
    tmp_path, runner
):
    root = owner_root(tmp_path)
    result = await integrate_root(root, runner)
    lines = (root / "etc/ssh/sshd_config").read_text().splitlines()
    assert lines[0] == "Include /etc/ssh/sshd_config.d/*.conf"
    assert lines.count("Include /etc/ssh/sshd_config.d/*.conf") == 1
    assert "#chutes-owner-vm: HostKey /etc/ssh/ssh_host_rsa_key" in lines
    assert "#chutes-owner-vm:   listenaddress 0.0.0.0" in lines
    other = (root / "etc/ssh/sshd_config.d/50-cloud-init.conf").read_text()
    assert "#chutes-owner-vm: HostKey /etc/ssh/x" in other
    drop_in = (root / "etc/ssh/sshd_config.d/00-chutes-owner-vm.conf").read_text()
    for line in (
        "ListenAddress 10.66.0.1",
        "PermitRootLogin prohibit-password",
        "PasswordAuthentication no",
        "KbdInteractiveAuthentication no",
        "HostKey /etc/ssh/ssh_host_ed25519_key",
        "AuthorizedKeysFile /run/chutes-owner/ssh/%u",
    ):
        assert line in drop_in.splitlines()
    # The image's host keys are replaced by a fresh Ed25519 pair (0600 private).
    assert not (root / "etc/ssh/ssh_host_rsa_key").exists()
    private = root / "etc/ssh/ssh_host_ed25519_key"
    assert stat.S_IMODE(private.stat().st_mode) == 0o600
    assert b"OPENSSH PRIVATE KEY" in private.read_bytes()
    assert result["host_key"].startswith("ssh-ed25519 ")
    assert (
        (root / "etc/ssh/ssh_host_ed25519_key.pub")
        .read_text()
        .startswith(result["host_key"])
    )


@pytest.mark.asyncio
async def test_networking_is_networkd_with_the_owner_vm_drop_in(tmp_path, runner):
    root = owner_root(tmp_path)
    await integrate_root(root, runner)
    assert list((root / "etc/netplan").iterdir()) == []
    assert (root / "etc/netplan.chutes-owner-vm-disabled/50-cloud-init.yaml").exists()
    assert (root / "etc/network/interfaces.chutes-owner-vm-disabled").exists()
    assert not (root / "etc/network/interfaces").exists()
    assert (
        root / "etc/systemd/network.chutes-owner-vm-disabled/99-all.network"
    ).exists()  # no match on wg0
    drop_in = (root / "etc/systemd/networkd.conf.d/50-chutes-owner-vm.conf").read_text()
    active = [
        line for line in drop_in.splitlines() if line and not line.startswith("#")
    ]
    assert active == [
        "[Network]",
        "ManageForeignRoutingPolicyRules=no",
    ]  # No ManageForeignRoutes=no
    wants = root / "etc/systemd/system/multi-user.target.wants/systemd-networkd.service"
    assert os.readlink(wants) == "/usr/lib/systemd/system/systemd-networkd.service"
    for unit in (
        "NetworkManager.service",
        "networking.service",
        "google-guest-agent.service",
        "cloud-init.service",
    ):
        assert os.readlink(root / "etc/systemd/system" / unit) == "/dev/null", unit
    assert (root / "etc/cloud/cloud-init.disabled").exists()


@pytest.mark.asyncio
async def test_kernel_pins_diversions_and_machine_id(tmp_path, runner):
    root = owner_root(tmp_path)
    await integrate_root(root, runner)
    pin = (root / "etc/apt/preferences.d/chutes-owner-vm-kernel.pref").read_text()
    assert (
        "Package: linux-image* linux-modules* linux-headers* linux-generic* linux-virtual*"
        in pin
    )
    assert "Pin-Priority: -1" in pin
    diverts = [
        argv for argv, _ in runner.calls if argv[0] == "dpkg-divert" and "--add" in argv
    ]
    assert [argv[-1] for argv in diverts] == [
        "/usr/sbin/update-grub",
        "/usr/sbin/grub-install",
        "/usr/sbin/update-initramfs",
    ]
    for argv in diverts:
        assert argv[1:3] == ["--root", str(root)]
        assert "--rename" in argv and "--local" in argv
    stub = root / "usr/sbin/update-initramfs"
    assert stub.read_text().startswith("#!/bin/sh\n")
    assert stat.S_IMODE(stub.stat().st_mode) == 0o755
    assert (root / "etc/machine-id").read_bytes() == b""
    # Nothing of the owner root is ever executed: only stage 0's dpkg-divert ran.
    assert {argv[0] for argv, _ in runner.calls} == {"dpkg-divert"}


@pytest.mark.asyncio
async def test_a_symlinked_dpkg_tree_is_never_diverted(tmp_path, runner):
    root = owner_root(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / "var/lib/dpkg").rmdir()
    (root / "var/lib/dpkg").symlink_to(outside)
    await integrate_root(root, runner)
    assert not any(argv[0] == "dpkg-divert" for argv, _ in runner.calls)


@pytest.mark.asyncio
async def test_a_planted_symlink_never_redirects_a_write(tmp_path, runner):
    root = owner_root(tmp_path)
    target = tmp_path / "stage0-secret"
    target.write_text("untouched")
    (root / "etc/fstab").unlink()
    (root / "etc/fstab").symlink_to(target)
    escape = tmp_path / "escaped"
    escape.mkdir()
    (root / "etc/apt").rmdir()
    (root / "etc/apt").symlink_to(escape)  # a directory symlink on a written path
    with pytest.raises(OSError):
        await integrate_root(root, runner)
    assert target.read_text() == "untouched"
    assert list(escape.iterdir()) == []


@pytest.mark.parametrize(
    "kwargs", [{"networkd": False}, {"sshd": False}, {"os_release": False}]
)
@pytest.mark.asyncio
async def test_a_root_without_networkd_sshd_or_os_release_is_incompatible(
    tmp_path, runner, kwargs
):
    root = owner_root(tmp_path, **kwargs)
    with pytest.raises(Refusal) as refused:
        await integrate_root(root, runner)
    assert refused.value.code == "image_incompatible"


def test_host_key_is_kept_or_replaced(tmp_path):
    root = owner_root(tmp_path)
    with integrate.Root(str(root)) as handle:
        first = integrate.host_key(handle)  # missing: written
        assert integrate.host_key(handle) == first  # present: kept
        (root / "etc/ssh/ssh_host_ed25519_key.pub").write_text("garbage")
        assert integrate.host_key(handle) != first


def test_user_ids_come_from_the_owner_passwd(tmp_path):
    root = owner_root(tmp_path)
    with integrate.Root(str(root)) as handle:
        assert integrate.user_ids(handle, "alice") == (1000, 1001)
        assert integrate.user_ids(handle, "root") == (0, 0)
        with pytest.raises(ValueError):
            integrate.user_ids(handle, "bob")


def test_directories_created_under_a_strict_umask_are_0755(tmp_path):
    root = owner_root(tmp_path)
    previous = os.umask(0o077)
    try:
        with integrate.Root(str(root)) as handle:
            handle.write("etc/systemd/networkd.conf.d/x.conf", b"x")
    finally:
        os.umask(previous)
    assert stat.S_IMODE((root / "etc/systemd/networkd.conf.d").stat().st_mode) == 0o755
    assert (
        stat.S_IMODE((root / "etc/systemd/networkd.conf.d/x.conf").stat().st_mode)
        == 0o644
    )


def test_unsafe_relative_paths_are_refused(tmp_path):
    root = owner_root(tmp_path)
    with integrate.Root(str(root)) as handle:
        with pytest.raises(ValueError):
            handle.write("../escape", b"x")
