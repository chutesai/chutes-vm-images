"""The GPU build's DKMS signs no module.

With no key configured, dkms 3.4.3 makes a new Secure Boot key for every build and signs the NVIDIA
modules with it (a key the guest never trusts), so two builds of one commit would differ by the
signature alone. The ``.ko.zst`` cases need zstd (``CHUTES_REQUIRE_BUILD_TESTS``).
"""

from __future__ import annotations

import gzip
import lzma
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

UNIT_DIR = Path(__file__).resolve().parent
if str(UNIT_DIR) not in sys.path:
    sys.path.insert(0, str(UNIT_DIR))
import build_gate_testkit as gate  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DEVICE_SETUP = ROOT / "ansible/guest/roles/gpu/tasks/device-setup.yml"
DM_VERITY_TASKS = ROOT / "ansible/guest/roles/dm-verity/tasks/main.yml"
SCRIPT = ROOT / "guest-tools/scripts/verify-dkms-unsigned.py"

CONVERGENCE = "NVIDIA Package Convergence"
DROP_IN_DIR_TASK = "Create the DKMS framework drop-in directory"
DROP_IN_TASK = "Keep the build's DKMS from making a signing key or signing modules"
HEADERS_TASK = "Install DKMS prerequisites (kernel headers for module compilation)"
CLOSURE_TASK = "Install exact NVIDIA driver package closure"
DKMS_ASSERT_TASK = "Require the driver installed for the class's kernel and no other"
VERIFY_TASK = "Verify the build's DKMS made no signing key and signed no module"
DROP_IN_DIR = "/etc/dkms/framework.conf.d"
DROP_IN = "/etc/dkms/framework.conf.d/zz-chutes-unsigned-modules.conf"

KERNEL = "7.0.0-30-generic"
MAGIC = b"~Module signature appended~\n"
BODY = b"\x7fELF\x02\x01\x01" + bytes(range(256)) * 64
# A PKCS#7 module signature trailer's shape: signature bytes, struct module_signature, the magic.
SIGNED = (
    BODY
    + b"\x30\x82"
    + b"\x00" * 64
    + bytes([0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 66])
    + MAGIC
)
NVIDIA_MODULES = (
    "nvidia",
    "nvidia-drm",
    "nvidia-modeset",
    "nvidia-peermem",
    "nvidia-uvm",
)


def _convergence_tasks() -> list[dict]:
    plays = yaml.safe_load(DEVICE_SETUP.read_text())
    for block in plays:
        for task in block.get("block", []):
            if task.get("name") == CONVERGENCE:
                return task["block"]
    raise AssertionError(f"{CONVERGENCE} not found in {DEVICE_SETUP}")


def _task(tasks: list[dict], name: str) -> dict:
    matches = [task for task in tasks if task.get("name") == name]
    assert len(matches) == 1, name
    return matches[0]


def _names(tasks: list[dict]) -> list[str]:
    return [task.get("name") for task in tasks]


def _drop_in_content() -> str:
    return _task(_convergence_tasks(), DROP_IN_TASK)["ansible.builtin.copy"]["content"]


def test_the_drop_in_is_written_before_dkms_is_installed():
    tasks = _convergence_tasks()
    names = _names(tasks)
    # The block's first two tasks: every install of the block (the closure transaction installs dkms
    # and nvidia-dkms-open, whose postinst runs the DKMS build) comes after the drop-in.
    assert names[:2] == [DROP_IN_DIR_TASK, DROP_IN_TASK]
    assert (
        names.index(DROP_IN_TASK)
        < names.index(HEADERS_TASK)
        < names.index(CLOSURE_TASK)
    )
    directory = _task(tasks, DROP_IN_DIR_TASK)["ansible.builtin.file"]
    assert directory == {
        "path": DROP_IN_DIR,
        "state": "directory",
        "owner": "root",
        "group": "root",
        "mode": "0755",
    }
    drop_in = _task(tasks, DROP_IN_TASK)
    assert set(drop_in) == {"name", "ansible.builtin.copy"}
    copy = drop_in["ansible.builtin.copy"]
    assert set(copy) == {"dest", "content", "owner", "group", "mode"}
    assert (copy["dest"], copy["owner"], copy["group"], copy["mode"]) == (
        DROP_IN,
        "root",
        "root",
        "0644",
    )
    active = [
        line.strip()
        for line in copy["content"].splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    assert active == ['try_sign_modules="false"']


def test_dkms_reads_the_drop_in_last_and_skips_key_and_signing(tmp_path):
    """dkms 3.4.3 sources /etc/dkms/framework.conf then framework.conf.d/*.conf in glob order (its
    read_framework_conf), and prepare_signing returns before prepare_mok (the key) when
    try_sign_modules is "false" (/usr/sbin/dkms lines 1393-1396). An earlier drop-in that asks for
    signing does not win over the zz- name."""
    conf = tmp_path / "etc/dkms"
    (conf / "framework.conf.d").mkdir(parents=True)
    (conf / "framework.conf").write_text("# try_sign_modules=not_in_chroot\n")
    (conf / "framework.conf.d/autoinstall_all_kernels.conf").write_text(
        'autoinstall_all_kernels="yes"\n'
    )
    (conf / "framework.conf.d/aa-other.conf").write_text('try_sign_modules="true"\n')
    (conf / "framework.conf.d/zz-chutes-unsigned-modules.conf").write_text(
        _drop_in_content()
    )
    probe = r"""
set -euo pipefail
for i in "$1/framework.conf" "$1"/framework.conf.d/*.conf; do
    [[ -e "$i" ]] && . "$i"
done
if [[ "${try_sign_modules-}" = 'false' ]]; then
    echo "Module signing is disabled by policy, modules won't be signed"
    exit 0
fi
echo "would prepare the MOK and sign"
exit 1
"""
    result = subprocess.run(
        ["bash", "-c", probe, "probe", str(conf)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert (
        result.stdout
        == "Module signing is disabled by policy, modules won't be signed\n"
    )


def test_the_verification_runs_after_the_dkms_build_check():
    tasks = _convergence_tasks()
    names = _names(tasks)
    assert (
        names.index(CLOSURE_TASK)
        < names.index(DKMS_ASSERT_TASK)
        < names.index(VERIFY_TASK)
    )
    verify = _task(tasks, VERIFY_TASK)
    assert set(verify) == {"name", "ansible.builtin.script", "changed_when"}
    assert verify["changed_when"] is False
    assert verify["ansible.builtin.script"] == {
        "cmd": "{{ playbook_dir }}/../../../guest-tools/scripts/verify-dkms-unsigned.py"
        " --kernel {{ guest_native_kernel_release }}"
    }
    assert SCRIPT.is_file() and os.access(SCRIPT, os.X_OK)
    assert SCRIPT.read_text().startswith("#!/usr/bin/env python3\n")


def test_the_seal_scrub_deletes_and_refuses_the_shim_mok_tree():
    tasks = DM_VERITY_TASKS.read_text()
    assert (
        "            rm -rf -- \\\n"
        '              "$root/root/.cache" \\\n'
        '              "$root/root/.config/go" \\\n'
        '              "$root/var/lib/shim-signed/mok"\n'
    ) in tasks
    assert '            test ! -e "$root/var/lib/shim-signed/mok"\n' in tasks


# --- verify-dkms-unsigned.py on fake roots ---------------------------------------------------------


def _write(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _installed(root: Path, name: str, kernel: str = KERNEL) -> Path:
    return root / "lib/modules" / kernel / "updates/dkms" / name


def _tree(root: Path, name: str, kernel: str = KERNEL) -> Path:
    return root / "var/lib/dkms/nvidia/595.71.05" / kernel / "x86_64/module" / name


def _build_root(root: Path, data: bytes = BODY, suffix: str = ".ko") -> Path:
    """A root as the build leaves it: five unsigned modules in each location and shim-signed's empty
    var/lib/shim-signed/mok directory."""
    for module in NVIDIA_MODULES:
        for path in (_installed(root, module + suffix), _tree(root, module + suffix)):
            _write(path, _compress(data, suffix))
    (root / "var/lib/shim-signed/mok").mkdir(parents=True)
    return root


def _compress(data: bytes, suffix: str) -> bytes:
    if suffix == ".ko":
        return data
    if suffix == ".ko.gz":
        return gzip.compress(data, mtime=0)
    if suffix == ".ko.xz":
        return lzma.compress(data)
    if suffix == ".ko.zst":
        return subprocess.run(
            ["zstd", "-q", "-c"], input=data, capture_output=True, check=True
        ).stdout
    raise AssertionError(suffix)


def _run(root: Path, kernel: str = KERNEL) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--kernel", kernel, "--root", str(root)],
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize("suffix", [".ko", ".ko.gz", ".ko.xz"])
def test_unsigned_modules_and_no_key_pass(tmp_path, suffix):
    result = _run(_build_root(tmp_path, suffix=suffix))
    assert result.returncode == 0, result.stderr
    assert result.stdout == (
        f"OK: 5 installed and 5 DKMS-tree module files for {KERNEL} carry no module signature; "
        "no DKMS or shim signing key material\n"
    )
    assert result.stderr == ""


@pytest.mark.parametrize("suffix", [".ko", ".ko.gz", ".ko.xz"])
@pytest.mark.parametrize("location", [_installed, _tree])
def test_a_signed_module_is_refused(tmp_path, suffix, location):
    root = _build_root(tmp_path, suffix=suffix)
    signed = _write(location(root, "nvidia-uvm" + suffix), _compress(SIGNED, suffix))
    result = _run(root)
    assert result.returncode == 1
    assert result.stdout == ""
    assert (
        result.stderr
        == f"ERROR: /{signed.relative_to(root).as_posix()}: carries a module signature\n"
    )


@pytest.mark.parametrize(
    "key",
    [
        "var/lib/dkms/mok.key",
        "var/lib/dkms/mok.pub",
        "var/lib/shim-signed/mok/MOK.priv",
        "var/lib/shim-signed/mok/MOK.der",
        "var/lib/shim-signed/mok/.rnd",
    ],
)
def test_signing_key_material_is_refused_without_being_read(tmp_path, key):
    root = _build_root(tmp_path)
    material = _write(root / key, b"not a key")
    material.chmod(0)
    try:
        result = _run(root)
    finally:
        material.chmod(0o600)
    assert result.returncode == 1
    assert result.stderr == f"ERROR: DKMS or shim signing key material exists: /{key}\n"


@pytest.mark.parametrize("kind", ["file", "symlink"])
def test_a_shim_mok_path_that_is_not_a_directory_is_refused(tmp_path, kind):
    root = _build_root(tmp_path)
    mok = root / "var/lib/shim-signed/mok"
    mok.rmdir()
    if kind == "file":
        mok.write_bytes(b"")
    else:
        (root / "elsewhere").mkdir()
        mok.symlink_to(root / "elsewhere")
    result = _run(root)
    assert result.returncode == 1
    assert result.stderr == (
        "ERROR: DKMS or shim signing key material exists: /var/lib/shim-signed/mok (not a directory)\n"
    )


def test_missing_modules_are_refused(tmp_path):
    root = tmp_path
    (root / "var/lib/shim-signed/mok").mkdir(parents=True)
    # Modules of another kernel release do not count.
    _write(_installed(root, "nvidia.ko", "6.8.0-136-generic"), BODY)
    _write(_tree(root, "nvidia.ko", "6.8.0-136-generic"), BODY)
    result = _run(root)
    assert result.returncode == 1
    assert result.stderr == (
        f"ERROR: no DKMS-built module installed in /lib/modules/{KERNEL}/updates/dkms\n"
        f"ERROR: no DKMS-built module for {KERNEL} in the DKMS tree /var/lib/dkms\n"
    )


def test_a_module_of_another_kernel_is_not_checked_for_this_one(tmp_path):
    root = _build_root(tmp_path)
    _write(_installed(root, "nvidia.ko", "6.8.0-136-generic"), SIGNED)
    assert _run(root).returncode == 0
    result = _run(root, "6.8.0-136-generic")
    assert result.returncode == 1
    assert (
        "ERROR: /lib/modules/6.8.0-136-generic/updates/dkms/nvidia.ko: carries a module signature\n"
        in (result.stderr)
    )


def test_a_module_that_is_not_a_regular_file_is_refused(tmp_path):
    root = _build_root(tmp_path)
    target = _installed(root, "nvidia.ko")
    target.unlink()
    target.symlink_to(_tree(root, "nvidia.ko"))
    result = _run(root)
    assert result.returncode == 1
    assert (
        result.stderr
        == f"ERROR: /lib/modules/{KERNEL}/updates/dkms/nvidia.ko: not a regular file\n"
    )


def test_an_unknown_module_suffix_or_a_corrupt_archive_is_refused(tmp_path):
    root = _build_root(tmp_path)
    _write(_installed(root, "nvidia.ko.bz2"), b"BZh9")
    _write(_tree(root, "nvidia-drm.ko.xz"), b"not xz")
    result = _run(root)
    assert result.returncode == 1
    lines = result.stderr.splitlines()
    assert lines[0] == (
        f"ERROR: /lib/modules/{KERNEL}/updates/dkms/nvidia.ko.bz2: not a .ko, .ko.zst, .ko.xz or .ko.gz module"
    )
    assert lines[1].startswith(
        f"ERROR: /var/lib/dkms/nvidia/595.71.05/{KERNEL}/x86_64/module/nvidia-drm.ko.xz: "
        "cannot be read or decompressed: "
    )
    assert len(lines) == 2


@pytest.mark.parametrize(
    "kernel", ["", "../7.0.0-30-generic", "7.0.0-30-generic/x", "-7.0", "7.0 x", "7.0*"]
)
def test_a_bad_kernel_release_is_a_usage_error(tmp_path, kernel):
    result = _run(_build_root(tmp_path), kernel)
    assert result.returncode == 2
    assert "is not a kernel release" in result.stderr


def test_a_missing_root_is_a_usage_error(tmp_path):
    result = _run(tmp_path / "absent")
    assert result.returncode == 2
    assert "is not a directory" in result.stderr


def test_zstd_modules_as_dkms_writes_them(tmp_path):
    gate.require_tools("zstd")
    root = _build_root(tmp_path, suffix=".ko.zst")
    result = _run(root)
    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith("OK: 5 installed and 5 DKMS-tree module files")
    for location in (_installed, _tree):
        _write(location(root, "nvidia.ko.zst"), _compress(SIGNED, ".ko.zst"))
    result = _run(root)
    assert result.returncode == 1
    assert result.stderr == (
        f"ERROR: /lib/modules/{KERNEL}/updates/dkms/nvidia.ko.zst: carries a module signature\n"
        f"ERROR: /var/lib/dkms/nvidia/595.71.05/{KERNEL}/x86_64/module/nvidia.ko.zst: carries a module signature\n"
    )


def test_a_corrupt_or_undecompressable_zstd_module_is_refused(tmp_path):
    gate.require_tools("zstd")
    root = _build_root(tmp_path, suffix=".ko.zst")
    _write(_installed(root, "nvidia.ko.zst"), b"\x28\xb5\x2f\xfd" + b"\x00" * 16)
    result = _run(root)
    assert result.returncode == 1
    assert result.stderr.startswith(
        f"ERROR: /lib/modules/{KERNEL}/updates/dkms/nvidia.ko.zst: zstd -dc failed: "
    )
    assert len(result.stderr.splitlines()) == 1


def test_a_zstd_module_without_zstd_is_refused(tmp_path):
    root = _build_root(tmp_path)
    _write(_installed(root, "nvidia.ko.zst"), b"\x28\xb5\x2f\xfd")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--kernel", KERNEL, "--root", str(root)],
        capture_output=True,
        text=True,
        check=False,
        env={"PATH": str(bin_dir)},
    )
    assert result.returncode == 1
    assert result.stderr.startswith(
        f"ERROR: /lib/modules/{KERNEL}/updates/dkms/nvidia.ko.zst: cannot be read or decompressed: "
    )
    assert shutil.which("zstd", path=str(bin_dir)) is None
