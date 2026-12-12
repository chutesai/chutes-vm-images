"""The sealed root mounts no host-authored boot filesystem.

Every sealed image keeps only the verity root line of ``/etc/fstab``, and a GCP ``/boot`` mount the
removal does not recognise fails the build. The fstab step's shell body runs in bash over fixture
roots holding the Ubuntu cloud-image forms, under gawk and mawk.
"""

import os
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml
from jinja2 import Environment, StrictUndefined

ROOT = Path(__file__).resolve().parents[2]
DM_VERITY = ROOT / "ansible/guest/roles/dm-verity/tasks/main.yml"
FSTAB_TASK = "Remove the boot filesystems from the sealed fstab"
MASK_TASK = "Mask the partition auto-discovery generator in the sealed root"
DROPIN_TASK = "Skip GRUB boot-success writes when the boot filesystem is read-only"
BIND_TASK = "Bind fstab root to the verified mapper before baseline reconstruction"
REBAKE_TASK = "Re-bake the RTMR3 canonical baseline against the final rootfs"

VERITY_ROOT = (
    "/dev/mapper/verity-root\t/\text4\tdiscard,commit=30,errors=remount-ro\t0 0"
)
HEADER = (
    "# CLOUD_IMG: This file was created/modified by the Cloud Image build process\n"
)
SWAP_COMMENT = "#/swap.img\tnone\tswap\tsw\t0\t0\n"
UBUNTU_2404 = (
    HEADER
    + VERITY_ROOT
    + "\nLABEL=BOOT\t/boot\text4\tdefaults\t0 2\nLABEL=UEFI\t/boot/efi\tvfat\tumask=0077\t0 1\n"
    + SWAP_COMMENT
)
UBUNTU_2604 = (
    HEADER
    + VERITY_ROOT
    + "\nUUID=0a1b2c3d-1111-2222-3333-444455556666 /boot ext4 defaults 0 2\n"
    + "UUID=A1B2-C3D4 /boot/efi vfat umask=0077 0 1\n\n"
    + SWAP_COMMENT
)
DIRECT_BOOT_SETS = {
    "provider-absent": {},  # inventory.snp.yml / inventory.storage-snp.yml define no provider
    "bare-metal": {"provider": "bare-metal"},
}
GCP_SET = {"provider": "gcp"}
AWKS = [name for name in ("gawk", "mawk") if shutil.which(name)]


def _flatten(tasks):
    for task in tasks:
        yield task
        for field in ("block", "rescue", "always"):
            yield from _flatten(task.get(field, []))


def _tasks():
    return list(_flatten(yaml.safe_load(DM_VERITY.read_text())))


def _task(name):
    (task,) = [task for task in _tasks() if task.get("name") == name]
    return task


def _environment():
    environment = Environment(undefined=StrictUndefined)
    environment.filters["quote"] = lambda value: shlex.quote(str(value))
    environment.filters["ternary"] = lambda value, yes, no: yes if value else no
    return environment


def _run_fstab_step(tmp_path, fstab_text, awk, **variables):
    root = tmp_path / "sealed-root"
    (root / "etc").mkdir(parents=True, exist_ok=True)
    fstab = root / "etc/fstab"
    if fstab_text is not None:
        fstab.write_text(fstab_text)
    script = (
        _environment()
        .from_string(_task(FSTAB_TASK)["ansible.builtin.shell"]["cmd"])
        .render(verity_root_mount=str(root), **variables)
    )
    shim = tmp_path / "bin"
    shim.mkdir(exist_ok=True)
    (shim / "awk").unlink(missing_ok=True)
    (shim / "awk").symlink_to(shutil.which(awk))
    result = subprocess.run(
        ["bash", "-c", script],
        capture_output=True,
        text=True,
        timeout=60,
        env={"PATH": f"{shim}:/usr/bin:/bin", "TMPDIR": str(tmp_path), "LC_ALL": "C"},
    )
    return result, fstab


def _active(text):
    return [
        line
        for line in text.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


@pytest.fixture(params=AWKS)
def awk(request):
    assert AWKS, "an awk implementation is a mandatory prerequisite"
    return request.param


@pytest.mark.parametrize("variant", sorted(DIRECT_BOOT_SETS))
@pytest.mark.parametrize("form", ["24.04", "26.04"])
def test_a_direct_boot_image_keeps_exactly_the_verity_root_line(
    tmp_path, awk, variant, form
):
    text = UBUNTU_2404 if form == "24.04" else UBUNTU_2604
    result, fstab = _run_fstab_step(tmp_path, text, awk, **DIRECT_BOOT_SETS[variant])
    assert result.returncode == 0, result.stderr
    assert "sealed fstab rewritten" in result.stdout
    written = fstab.read_text()
    assert _active(written) == [VERITY_ROOT]
    # Comments (the cloud-image header, the swap comment) are kept untouched.
    assert HEADER.strip() in written and SWAP_COMMENT.strip() in written
    # Idempotent: a second run changes nothing.
    again, _ = _run_fstab_step(tmp_path, None, awk, **DIRECT_BOOT_SETS[variant])
    assert again.returncode == 0, again.stderr
    assert "sealed fstab unchanged" in again.stdout
    assert fstab.read_text() == written


@pytest.mark.parametrize("form", ["24.04", "26.04"])
def test_a_gcp_image_keeps_exactly_the_verity_root_line(tmp_path, awk, form):
    """A GCP image takes the direct-boot branch: its /boot and /boot/efi lines go."""
    text = UBUNTU_2404 if form == "24.04" else UBUNTU_2604
    result, fstab = _run_fstab_step(tmp_path, text, awk, **GCP_SET)
    assert result.returncode == 0, result.stderr
    assert "sealed fstab rewritten" in result.stdout
    written = fstab.read_text()
    assert _active(written) == [VERITY_ROOT]
    assert "/boot" not in written.replace(SWAP_COMMENT, "")
    assert HEADER.strip() in written and SWAP_COMMENT.strip() in written
    again, _ = _run_fstab_step(tmp_path, None, awk, **GCP_SET)
    assert again.returncode == 0, again.stderr
    assert "sealed fstab unchanged" in again.stdout
    assert fstab.read_text() == written


def test_a_gcp_boot_line_is_removed_never_hardened(tmp_path, awk):
    """No option is added to any line: a GCP /boot line is removed, never hardened."""
    text = HEADER + VERITY_ROOT + "\nLABEL=BOOT /boot ext4 defaults,nodev 0 2\n"
    result, fstab = _run_fstab_step(tmp_path, text, awk, **GCP_SET)
    assert result.returncode == 0, result.stderr
    assert _active(fstab.read_text()) == [VERITY_ROOT]
    assert "nosuid" not in fstab.read_text() and "noexec" not in fstab.read_text()


@pytest.mark.parametrize(
    "extra",
    [
        "/swap.img\tnone\tswap\tsw\t0\t0",
        "LABEL=data /data ext4 defaults 0 2",
        "tmpfs /tmp tmpfs defaults 0 0",
    ],
    ids=["swap", "data", "tmpfs"],
)
@pytest.mark.parametrize("variant", ["direct-boot", "gcp"])
def test_an_unexpected_active_line_fails_the_build_naming_it(
    tmp_path, awk, extra, variant
):
    variables = {} if variant == "direct-boot" else GCP_SET
    result, fstab = _run_fstab_step(
        tmp_path, UBUNTU_2404 + extra + "\n", awk, **variables
    )
    assert result.returncode != 0
    assert "ERROR: unexpected active line in the sealed fstab: " in result.stderr
    assert extra.split()[0] in result.stderr
    assert fstab.read_text() == UBUNTU_2404 + extra + "\n"  # never written on failure


@pytest.mark.parametrize("variant", ["direct-boot", "gcp"])
def test_a_missing_or_unbound_root_line_fails(tmp_path, awk, variant):
    variables = {} if variant == "direct-boot" else GCP_SET
    missing = UBUNTU_2404.replace(VERITY_ROOT + "\n", "")
    result, _ = _run_fstab_step(tmp_path, missing, awk, **variables)
    assert result.returncode != 0
    assert "must mount / from /dev/mapper/verity-root exactly once" in result.stderr
    unbound = UBUNTU_2404.replace("/dev/mapper/verity-root", "LABEL=cloudimg-rootfs")
    result, _ = _run_fstab_step(tmp_path / "unbound", unbound, awk, **variables)
    assert result.returncode != 0
    assert "LABEL=cloudimg-rootfs" in result.stderr


@pytest.mark.parametrize(
    "boot_line",
    [
        "LABEL=BOOT /boot ext4 ro,defaults 0 2",
        "LABEL=BOOT /boot ext4 defaults,ro 0 2",
        None,
    ],
    ids=["ro-first", "ro-last", "missing"],
)
def test_a_gcp_image_needs_no_boot_line_in_any_form(tmp_path, awk, boot_line):
    """A GCP image needs no writable /boot line in any form: the static grub.cfg requires none."""
    text = HEADER + VERITY_ROOT + "\n" + (boot_line + "\n" if boot_line else "")
    result, fstab = _run_fstab_step(tmp_path, text, awk, **GCP_SET)
    assert result.returncode == 0, result.stderr
    assert _active(fstab.read_text()) == [VERITY_ROOT]


@pytest.mark.parametrize(
    "boot_line",
    ["LABEL=BOOT /boot/ ext4 defaults 0 2", "LABEL=BOOT /boot/grub ext4 defaults 0 2"],
    ids=["trailing-slash", "below-boot"],
)
def test_a_gcp_fstab_with_a_boot_mount_fails_the_build(tmp_path, awk, boot_line):
    """A /boot mount the removal does not recognise never reaches a sealed GCP image."""
    text = HEADER + VERITY_ROOT + "\n" + boot_line + "\n"
    result, fstab = _run_fstab_step(tmp_path, text, awk, **GCP_SET)
    assert result.returncode != 0
    assert "ERROR: a GCP image mounts no /boot" in result.stderr
    assert boot_line.split()[1] in result.stderr
    assert fstab.read_text() == text  # never written on failure
    # A direct-boot image refuses the same line as an unexpected active line.
    result, _ = _run_fstab_step(tmp_path / "direct", text, awk)
    assert result.returncode != 0
    assert "ERROR: unexpected active line in the sealed fstab: " in result.stderr


def test_the_fstab_step_sits_between_the_root_bind_and_the_rtmr3_rebake():
    names = [task.get("name") for task in _tasks()]
    assert names.index(BIND_TASK) < names.index(FSTAB_TASK) < names.index(MASK_TASK)
    assert names.index(MASK_TASK) < names.index(REBAKE_TASK)
    task = _task(FSTAB_TASK)
    assert "when" not in task  # every sealed image
    assert task["ansible.builtin.shell"]["executable"] == "/bin/bash"
    cmd = task["ansible.builtin.shell"]["cmd"]
    assert "(provider | default(''))" in cmd  # the repository's form
    assert "mktemp)" in cmd  # the candidate is built outside the sealed root


def test_every_sealed_image_masks_the_gpt_auto_generator():
    task = _task(MASK_TASK)
    assert "when" not in task
    assert task["ansible.builtin.file"] == {
        "path": "{{ verity_root_mount }}/etc/systemd/system-generators/systemd-gpt-auto-generator",
        "src": "/dev/null",
        "state": "link",
        "force": True,
        "follow": False,
        "owner": "root",
        "group": "root",
    }


def test_the_grub_boot_success_dropin_requires_a_writable_mounted_boot():
    task = _task(DROPIN_TASK)
    copy = task["ansible.builtin.copy"]
    assert copy["dest"] == (
        "{{ verity_root_mount }}/etc/systemd/system/grub2-common.service.d/20-read-only-boot.conf"
    )
    assert copy["content"].splitlines() == [
        "[Unit]",
        "ConditionPathIsReadWrite=/boot",
        "ConditionPathIsMountPoint=/boot",
    ]


def test_the_export_comment_says_a_direct_boot_qcow2_is_not_a_gcp_image():
    """The export step's comment states that only a GCP build is a GCP image, and never that a
    direct-boot qcow2 is usable on GCP."""
    text = DM_VERITY.read_text()
    assert "so the same qcow2 remains usable by Model-A GCP" not in text
    assert "only a provider == 'gcp' build is a" in text


def test_the_awk_shim_is_honoured(tmp_path):
    """Sanity check of the harness itself: the shim, not the host default, runs the step."""
    shim = tmp_path / "bin"
    shim.mkdir()
    marker = tmp_path / "ran"
    (shim / "awk").write_text(f"#!/bin/sh\ntouch {marker}\nexit 3\n")
    (shim / "awk").chmod(0o755)
    script = (
        _environment()
        .from_string(_task(FSTAB_TASK)["ansible.builtin.shell"]["cmd"])
        .render(verity_root_mount=str(tmp_path / "r"))
    )
    (tmp_path / "r/etc").mkdir(parents=True)
    (tmp_path / "r/etc/fstab").write_text(UBUNTU_2404)
    result = subprocess.run(
        ["bash", "-c", script],
        capture_output=True,
        text=True,
        timeout=60,
        env={**os.environ, "PATH": f"{shim}:/usr/bin:/bin", "TMPDIR": str(tmp_path)},
    )
    assert result.returncode != 0 and marker.exists()
