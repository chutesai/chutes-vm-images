"""Managed chute and storage images purge the block-device stacks owner-VM stage 0 purges.

Their udev rules and units would assemble, scan or activate host-supplied metadata on an attached
disk. The purge runs in the CPU playbook's hardening play for managed images (not an owner's BYOVM
image, not the sandbox class) and refuses to remove anything else.
"""

import re
from pathlib import Path

import yaml

GUEST = Path(__file__).resolve().parents[2] / "ansible/guest"
STACKS = [
    "lvm2",
    "mdadm",
    "btrfs-progs",
    "bcache-tools",
    "multipath-tools",
    "open-iscsi",
]


def _tasks():
    return yaml.safe_load((GUEST / "roles/security/tasks/block-device-stacks.yml").read_text())


def test_the_purge_names_exactly_stage_zeros_block_device_stacks():
    stage0 = yaml.safe_load((GUEST / "roles/owner-vm-stage0/defaults/main.yml").read_text())
    assert set(STACKS) <= set(stage0["owner_vm_stage0_purge"])
    purge, check = _tasks()
    script = purge["ansible.builtin.shell"]
    assert f"stacks=({' '.join(STACKS)})" in script
    assert f"for package in {' '.join(STACKS)}; do" in check["ansible.builtin.shell"]


def test_the_purge_refuses_any_other_removal():
    script = _tasks()[0]["ansible.builtin.shell"]
    assert 'apt-get -s purge "${installed[@]}"' in script
    assert "ubuntu-server ubuntu-server-minimal" in script
    assert script.index('if [ -n "$extra" ]; then') < script.index(
        'apt-get -y purge "${installed[@]}"'
    )


def test_managed_chute_and_storage_images_run_it_before_measurement():
    plays = yaml.safe_load((GUEST / "playbooks/cpu-tee-vm.yml").read_text())
    found = []
    for index, play in enumerate(plays):
        for task in play.get("tasks", []):
            role = task.get("ansible.builtin.include_role") or {}
            if role.get("tasks_from") == "block-device-stacks.yml":
                found.append((index, task))
            if role.get("name") == "rtmr3-measure":
                rtmr3 = index
    ((index, task),) = found
    assert plays[index]["name"] == "Purge the block-device stacks (managed chute and storage images)"
    assert plays[index - 1]["name"] == "Security Hardening"
    assert task["ansible.builtin.include_role"]["name"] == "security"
    assert task["when"] == [
        "not (chutes_byovm | default(false) | bool)",
        "not (sandbox_node | default(false) | bool)",
    ]
    assert index < rtmr3
    gpu = (GUEST / "playbooks/gpu-tee-vm.yml").read_text()
    assert "block-device-stacks" not in gpu
    assert not re.search(r"\blvm2\b", (GUEST / "playbooks/cpu-tee-vm.yml").read_text())
