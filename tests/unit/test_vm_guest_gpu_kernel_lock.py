"""A GPU owner image with the kernel lock boots with exactly the line its build wrote: the dm-verity
role's export, the measured ``kernel_lock`` setting and the guest's boot check, together."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest
import yaml
from chutes_agent import gpu_boot_gate
from chutes_vm_guest import boot, gpu

from tests.unit import test_gpu_artifact_gate as gate
from tests.unit.test_cmdline_hardening_contract import (
    _ansible_environment,
    _export_sidecar,
)

GUEST = Path(__file__).resolve().parents[2] / "ansible/guest"
ROOTHASH = "ab" * 32  # the export's test image


def built_line(tmp_path, locked):
    """The platform command line the build exports for a GPU owner image."""
    result = _export_sidecar(
        tmp_path / f"build-{locked}",
        gpu_artifact=True,
        cpu_only=False,
        chutes_byovm=True,
        chutes_owner_kernel_lockdown=locked,
    )
    assert result.returncode == 0, result.stderr
    line = (tmp_path / f"build-{locked}/out/1.14.0.tdx-cmdline.platform").read_text()
    return line.removesuffix("\n")


def measured_policy(locked):
    """``/etc/chutes-vm/config.json`` as the role bakes it for the same image."""
    tasks = yaml.safe_load((GUEST / "roles/chutes-vm-guest/tasks/main.yml").read_text())
    (task,) = [task for task in tasks if task["name"] == "Bake VM policy"]
    environment = _ansible_environment()
    environment.filters.update(to_json=json.dumps, combine=lambda one, two: {**one, **two})
    return json.loads(
        environment.from_string(task["ansible.builtin.copy"]["content"])
        .render(
            chutes_managed_control_url="https://validator.example",
            chutes_vm_launch_key_epoch=1,
            gpu_artifact=True,
            chutes_owner_kernel_lockdown=locked,
        )
    )


def boot_gate(tmp_path, monkeypatch, line, policy):
    """The guest's real check on ``line``, with a launch the validator signed for that very line, so only
    the check of the words can refuse it. The verity root hash it accepts."""
    digest = hashlib.sha256(line.encode()).hexdigest()
    _claims, _line, config, public_key, source, absence = gate._workload_fixture(
        tmp_path,
        owner_vm=True,
        roothash=ROOTHASH,
        claims_update={
            "verity_root_hash": ROOTHASH,
            "mode_cmdline_sha256": digest,
            "artifact_cmdline_sha256": digest,
        },
    )
    manifest, root = absence
    device_root = gate._tdx_device_root(root)
    verify_boot = gpu_boot_gate.verify_boot
    kernel_mode = gpu_boot_gate.measured_kernel_mode
    monkeypatch.setattr(
        gpu_boot_gate,
        "verify_boot",
        lambda **options: verify_boot(
            **{
                **options,
                "public_key_path": public_key,
                "source_manifest_path": source,
                "miner_absence_path": manifest,
                "absence_root": root,
                "now": datetime(2026, 8, 24, 12, 10, tzinfo=timezone.utc),
                "device_root": device_root,
            }
        ),
    )
    monkeypatch.setattr(
        gpu_boot_gate,
        "measured_kernel_mode",
        lambda command_line, **options: kernel_mode(
            command_line,
            **{**options, "source_manifest_path": source, "device_root": device_root},
        ),
    )
    monkeypatch.setattr(gpu_boot_gate, "write_verified_state", lambda *_args: None)
    # The firmware puts the initrd option in front of the measured line.
    monkeypatch.setattr(
        boot, "read_regular", lambda *_args: f"initrd=initrd {line}".encode()
    )
    claims, _envelope, _environment = gpu.consume_gpu_config(config, policy)
    return claims["verity_root_hash"]


LOCK = (
    "lockdown=integrity module.sig_enforce=1 module_blacklist=vfio,uio,nouveau"
    " sysctl.kernel.kexec_load_disabled=1"
)


@pytest.mark.parametrize("locked", [True, False])
def test_a_gpu_owner_image_boots_with_the_line_its_build_wrote(tmp_path, monkeypatch, locked):
    line = built_line(tmp_path, locked)
    assert line.endswith(" management_mode=platform efi=noruntime" + (" " + LOCK) * locked)
    policy = measured_policy(locked)
    assert policy["kernel_lock"] is locked
    assert boot_gate(tmp_path, monkeypatch, line, policy) == ROOTHASH


CHANGES = {
    "no-lock": lambda line: line.replace(" " + LOCK, ""),
    "no-lockdown": lambda line: line.replace(" lockdown=integrity", ""),
    "other-lockdown": lambda line: line.replace("=integrity", "=none"),
    "no-signatures": lambda line: line.replace(" module.sig_enforce=1", ""),
    "signatures-off": lambda line: line.replace("sig_enforce=1", "sig_enforce=0"),
    "no-block-list": lambda line: line.replace(
        " module_blacklist=vfio,uio,nouveau", ""
    ),
    "shorter-block-list": lambda line: line.replace("vfio,uio,nouveau", "uio,nouveau"),
    "longer-block-list": lambda line: line.replace("nouveau", "nouveau,nvidia"),
    "kexec-allowed": lambda line: line.replace(
        " sysctl.kernel.kexec_load_disabled=1", ""
    ),
    "other-order": lambda line: line.replace(
        LOCK, " ".join(reversed(LOCK.split(" ")))
    ),
    "twice": lambda line: line + " " + LOCK,
    "bootconfig": lambda line: line + " bootconfig",
    "one-more-word": lambda line: line + " iommu=off",
    "console": lambda line: line + " console=ttyS0,115200n8",
    "before-the-lock": lambda line: line.replace(LOCK, "init=/bin/sh " + LOCK),
}


@pytest.mark.parametrize("change", sorted(CHANGES))
def test_a_locked_image_boots_with_no_other_line(tmp_path, monkeypatch, change):
    line = built_line(tmp_path, True)
    changed = CHANGES[change](line)
    assert changed != line
    with pytest.raises(gpu_boot_gate.GpuBootGateError, match="differs from the immutable"):
        boot_gate(tmp_path, monkeypatch, changed, measured_policy(True))


def test_an_image_without_the_lock_refuses_the_locked_line(tmp_path, monkeypatch):
    line = built_line(tmp_path, True)
    with pytest.raises(gpu_boot_gate.GpuBootGateError, match="differs from"):
        boot_gate(tmp_path, monkeypatch, line, measured_policy(False))


def test_the_measured_setting_is_a_boolean():
    assert gpu.kernel_lock({}) == ()
    assert " ".join(gpu.kernel_lock({"kernel_lock": True})) == LOCK
    for value in ("true", 1, None):
        with pytest.raises(ValueError, match="boolean"):
            gpu.kernel_lock({"kernel_lock": value})
