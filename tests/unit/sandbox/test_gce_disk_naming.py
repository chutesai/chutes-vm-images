"""The sandbox class's GCE NVMe persistent-disk naming.

The helper ``chutes_gce_nvme_name`` is checked against a fake ``ioctl`` (the Identify Namespace
admin command, byte for byte) and on this interpreter; the rule is checked as text and with
``udevadm verify``; the role installs both and proves them on the image. That the link
``/dev/disk/by-id/google-chutes-scratch`` exists on a shared member and that
``chutes-scratch-setup`` takes it is a live check. Function-based tests.
"""

from __future__ import annotations

import ctypes
import importlib.machinery
import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[3]
ROLE = REPO / "ansible" / "guest" / "roles" / "sandbox-node"
HELPER = ROLE / "files" / "chutes_gce_nvme_name"
RULE = ROLE / "files" / "65-chutes-gce-disk-naming.rules"
SCRATCH_SETUP = REPO / "ansible/guest/roles/dm-verity/files/chutes-scratch-setup"


def _helper():
    loader = importlib.machinery.SourceFileLoader("chutes_gce_nvme_name", str(HELPER))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


def _page(vendor: bytes) -> bytes:
    return (bytes(384) + vendor).ljust(4096, b"\0")[:4096]


def _ioc(direction: int, kind: str, number: int, size: int) -> int:
    return (direction << 30) | (size << 16) | (ord(kind) << 8) | number


def test_the_request_numbers_and_the_admin_command_are_the_kernels():
    helper = _helper()
    assert helper.ADMIN_CMD.size == 72
    assert helper.NVME_IOCTL_ID == _ioc(0, "N", 0x40, 0)
    assert helper.NVME_IOCTL_ADMIN_CMD == _ioc(3, "N", 0x41, 72)
    assert helper.IDENTIFY == 0x06 and helper.CNS_NAMESPACE == 0


@pytest.mark.parametrize(
    "vendor,name",
    [
        (
            b'{"device_name":"chutes-scratch","disk_type":"PERSISTENT"}',
            "chutes-scratch",
        ),
        (
            b'{"disk_type": "PERSISTENT", "device_name": "persistent-disk-0"}',
            "persistent-disk-0",
        ),
        (b'{"device_name":"' + b"a" * 63 + b'"}', "a" * 63),
        (b'{"device_name":"' + b"a" * 64 + b'"}', None),
        (b'{"device_name":"Chutes-Scratch"}', None),
        (b'{"device_name":"chutes-scratch-"}', None),
        (b'{"device_name":"0disk"}', None),
        (b'{"device_name":"chutes_scratch"}', None),
        (b'{"disk_type":"PERSISTENT"}', None),
        (b'{"device_name":"chutes\xff"}', None),
        (b"", None),
    ],
)
def test_the_device_name_is_read_from_the_vendor_area_and_held_to_gces_grammar(
    vendor, name
):
    assert _helper().device_name(_page(vendor)) == name


def test_the_name_after_the_first_nul_is_ignored():
    page = _page(b'{"device_name":"\0chutes-scratch"}')
    assert _helper().device_name(page) is None


def test_identify_namespace_issues_one_identify_for_the_namespace():
    helper = _helper()
    seen = []

    def ioctl(fd, request, argument=0, mutate=False):
        seen.append(request)
        if request == helper.NVME_IOCTL_ID:
            return 2
        assert request == helper.NVME_IOCTL_ADMIN_CMD and mutate
        fields = helper.ADMIN_CMD.unpack(bytes(argument))
        opcode, flags, _rsvd, nsid = fields[:4]
        address, metadata_len, data_len, cdw10 = fields[7:11]
        assert (opcode, flags, nsid, metadata_len, data_len, cdw10) == (
            6,
            0,
            2,
            0,
            4096,
            0,
        )
        page = _page(b'{"device_name":"chutes-scratch"}')
        ctypes.memmove(address, page, len(page))
        return 0

    page = helper.identify_namespace(7, ioctl=ioctl)
    assert helper.device_name(page) == "chutes-scratch"
    assert seen == [helper.NVME_IOCTL_ID, helper.NVME_IOCTL_ADMIN_CMD]


def test_an_nvme_error_status_is_no_name():
    helper = _helper()

    def ioctl(fd, request, argument=0, mutate=False):
        return 1 if request == helper.NVME_IOCTL_ID else 0x4002

    with pytest.raises(OSError):
        helper.identify_namespace(7, ioctl=ioctl)


def test_the_helper_runs_isolated_on_this_interpreter():
    result = subprocess.run(
        [sys.executable, "-I", "-B", str(HELPER), "--self-test"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == "CHUTES_GCE_DEVICE_NAME=chutes-scratch\n"
    for argv in ([], ["/dev/sda"], ["/dev/nvme0n1", "extra"]):
        bad = subprocess.run(
            [sys.executable, "-I", "-B", str(HELPER), *argv],
            capture_output=True,
            text=True,
            check=False,
        )
        assert bad.returncode == 2 and bad.stdout == ""
    source = HELPER.read_text("utf-8")
    assert source.startswith("#!/usr/bin/python3 -I\n")
    imports = {
        line.split()[1]
        for line in source.splitlines()
        if line.startswith("import ") or line.startswith("from ")
    }
    assert imports <= {"ctypes", "fcntl", "os", "re", "struct", "sys"}


def test_the_rule_names_whole_gce_persistent_nvme_disks_only():
    lines = [
        line
        for line in RULE.read_text("utf-8").splitlines()
        if line and not line.startswith("#")
    ]
    assert lines == [
        'ACTION!="add|change", GOTO="chutes_gce_disk_naming_end"',
        'SUBSYSTEM!="block", GOTO="chutes_gce_disk_naming_end"',
        'ENV{DEVTYPE}!="disk", GOTO="chutes_gce_disk_naming_end"',
        'KERNEL=="nvme*n*", ATTRS{model}=="nvme_card-pd", IMPORT{program}="/usr/bin/python3 '
        '-I -B /usr/lib/udev/chutes_gce_nvme_name $devnode"',
        'ENV{CHUTES_GCE_DEVICE_NAME}=="?*", '
        'SYMLINK+="disk/by-id/google-$env{CHUTES_GCE_DEVICE_NAME}"',
        'LABEL="chutes_gce_disk_naming_end"',
    ]
    # the link the scratch setup takes is the rule's link for the device name chutes-scratch
    assert "/dev/disk/by-id/google-chutes-scratch" in SCRATCH_SETUP.read_text("utf-8")


@pytest.mark.skipif(shutil.which("udevadm") is None, reason="udevadm is not installed")
def test_the_rule_passes_udevadm_verify():
    result = subprocess.run(
        ["udevadm", "verify", "--resolve-names=never", str(RULE)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_the_role_installs_the_rule_and_helper_and_proves_them_on_the_image():
    tasks = yaml.safe_load((ROLE / "tasks" / "main.yml").read_text("utf-8"))
    names = [task["name"] for task in tasks]
    install = tasks[names.index("Install the GCE NVMe disk naming rule and its helper")]
    assert install["ansible.builtin.copy"]["src"] == "{{ item.src }}"
    assert {(item["src"], item["dest"], item["mode"]) for item in install["loop"]} == {
        (
            "65-chutes-gce-disk-naming.rules",
            "/etc/udev/rules.d/65-chutes-gce-disk-naming.rules",
            "0644",
        ),
        ("chutes_gce_nvme_name", "/usr/lib/udev/chutes_gce_nvme_name", "0755"),
    }
    assert install["ansible.builtin.copy"]["owner"] == "root"
    verify = tasks[
        names.index("Check that the GCE disk naming rule parses on the image's udev")
    ]
    assert verify["ansible.builtin.command"]["argv"] == [
        "udevadm",
        "verify",
        "--resolve-names=never",
        "/etc/udev/rules.d/65-chutes-gce-disk-naming.rules",
    ]
    self_test = tasks[
        names.index(
            "Check that the GCE disk naming helper runs on the image's interpreter"
        )
    ]
    assert self_test["ansible.builtin.command"]["argv"] == [
        "/usr/bin/python3",
        "-I",
        "-B",
        "/usr/lib/udev/chutes_gce_nvme_name",
        "--self-test",
    ]
    assert "CHUTES_GCE_DEVICE_NAME=chutes-scratch" in self_test["failed_when"]
    assert names.index(
        "Install the GCE NVMe disk naming rule and its helper"
    ) < names.index("Check that the GCE disk naming rule parses on the image's udev")
    # nothing of the class lands in the dm-verity role's files
    assert "chutes_gce_nvme_name" not in SCRATCH_SETUP.read_text("utf-8")
