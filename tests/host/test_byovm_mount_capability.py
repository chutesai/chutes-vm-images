"""Render the real CPU/BYOVM mount tasks in a disposable local root."""

import copy
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml
from jinja2 import Environment, StrictUndefined

GUEST = Path(__file__).resolve().parents[2] / "ansible/guest"


@pytest.mark.parametrize(
    "byovm,enabled,gpu",
    [
        (False, True, False),
        (True, True, False),
        (True, False, False),
        (True, True, True),
        (True, False, True),
    ],
)
def test_real_mount_helper_install_preserves_each_consumers_measured_config(
    tmp_path, byovm, enabled, gpu
):
    ansible = os.environ.get("ANSIBLE_PLAYBOOK") or shutil.which("ansible-playbook")
    if not ansible:
        if os.environ.get("CHUTES_REQUIRE_TOOLING"):
            pytest.fail("Real Ansible is required for mount capability fixtures")
        pytest.skip("Ansible is unavailable")
    interpreter = Path(ansible).resolve().parent / "python"
    role = yaml.safe_load((GUEST / "roles/private-mounts/tasks/main.yml").read_text())
    tasks = [copy.deepcopy(task) for task in role if "ansible.builtin.apt" not in task]
    if not enabled:
        tasks = []  # The playbook does not include this role without opt-in.
    helper = tmp_path / "source-helper"
    helper.write_bytes(b"fixture data, never executed\n")
    lock = tmp_path / "cpu-build-inputs.json"
    lock.write_text(
        json.dumps(
            {
                "schema": "chutes.cpu-build-inputs",
                "version": 1,
                "source_identity": "1.14.0",
                "inputs": [
                    {
                        "name": "chutes-mount",
                        "url": "not-declared",
                        "sha256": hashlib.sha256(helper.read_bytes()).hexdigest(),
                    }
                ],
            }
        )
    )
    image = tmp_path / "image"
    (image / "usr/local/bin").mkdir(parents=True)
    (image / "etc/modules-load.d").mkdir(parents=True)
    agent = image / "etc/chutes-agent/agent.env"
    if not byovm:
        agent.parent.mkdir()
        agent.write_text("CHUTES_API_CA=/etc/existing-ca.pem\n")
    for task in tasks:
        module = task.get("ansible.builtin.copy")
        if module:
            module["dest"] = str(image / module["dest"].lstrip("/"))
            module["owner"] = str(os.getuid())
            module["group"] = str(os.getgid())
        if "ansible.builtin.lineinfile" in task:
            assert (
                task["ansible.builtin.lineinfile"]["path"]
                == "/etc/chutes-agent/agent.env"
            )
            task["ansible.builtin.lineinfile"]["path"] = str(agent)
    if byovm:
        (image / "etc/chutes-vm").mkdir()
        vm_role = yaml.safe_load(
            (GUEST / "roles/chutes-vm-guest/tasks/main.yml").read_text()
        )
        policy = copy.deepcopy(
            next(task for task in vm_role if task["name"] == "Bake VM policy")
        )
        module = policy["ansible.builtin.copy"]
        assert module["dest"] == "/etc/chutes-vm/config.json"
        module.update(
            dest=str(image / "etc/chutes-vm/config.json"),
            owner=str(os.getuid()),
            group=str(os.getgid()),
        )
        tasks.append(policy)
    variables = {
        "ansible_python_interpreter": str(interpreter),
        "cpu_only": not gpu,
        "gpu_artifact": gpu,
        "tee_type": "tdx",
        "chutes_byovm": byovm,
        "private_mount_binary_path": str(helper),
        "private_mount_binary_sha256": hashlib.sha256(helper.read_bytes()).hexdigest(),
        # A managed CPU build reads the helper's digest from the CPU build-input
        # lock; an owner build keeps private_mount_binary_sha256.
        "cpu_build_inputs_lock_path": str(lock),
        "chutes_managed_control_url": "https://validator.example",
        "chutes_vm_launch_key_epoch": 1,
        "chutes_vm_ssh_enabled": True,
    }
    if enabled:
        variables["private_mounts"] = True
    playbook = tmp_path / "mount.yml"
    playbook.write_text(
        yaml.safe_dump(
            [
                {
                    "hosts": "localhost",
                    "connection": "local",
                    "gather_facts": False,
                    "vars": variables,
                    "tasks": tasks,
                }
            ]
        )
    )
    config = tmp_path / "ansible.cfg"
    config.write_text("[defaults]\n")
    for repetition in range(2):
        result = subprocess.run(
            [ansible, "-i", "localhost,", str(playbook)],
            cwd=tmp_path,
            env={**os.environ, "ANSIBLE_CONFIG": str(config)},
            text=True,
            capture_output=True,
            timeout=60,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        if enabled:
            assert (
                image / "usr/local/bin/chutes-mount"
            ).read_bytes() == helper.read_bytes()
            assert (
                image / "usr/local/bin/chutes-mount"
            ).stat().st_mode & 0o777 == 0o755
            assert (
                image / "etc/modules-load.d/chutes-private-mounts.conf"
            ).read_bytes() == b"fuse\n"
        else:
            assert not (image / "usr/local/bin/chutes-mount").exists()
        if byovm:
            assert not agent.parent.exists()
            measured = json.loads((image / "etc/chutes-vm/config.json").read_text())
            assert measured["private_mounts_enabled"] is enabled
            assert measured["managed_control_url"] == "https://validator.example"
            assert measured.get("gpu_enabled", False) is gpu
            # The CPU guest reads no lock word; the GPU guest's boot check does.
            assert measured.get("kernel_lock") is (False if gpu else None)
        else:
            assert (
                agent.read_text()
                == "CHUTES_API_CA=/etc/existing-ca.pem\nCHUTES_PRIVATE_MOUNTS_ENABLED=true\n"
            )
        if repetition:
            assert "changed=0" in result.stdout


def test_pinned_helper_and_capability_are_installed_before_vm_measurement():
    plays = yaml.safe_load((GUEST / "playbooks/cpu-tee-vm.yml").read_text())
    roles = {
        task["ansible.builtin.include_role"]["name"]: (index, task)
        for index, play in enumerate(plays)
        for task in play.get("tasks", [])
        if "ansible.builtin.include_role" in task
    }
    assert (
        roles["private-mounts"][0]
        < roles["chutes-vm-guest"][0]
        < roles["rtmr3-measure"][0]
    )
    assert roles["private-mounts"][1]["when"] == "private_mounts | default(false)"
    role = yaml.safe_load((GUEST / "roles/private-mounts/tasks/main.yml").read_text())
    guard = role[0]["ansible.builtin.assert"]["that"]
    environment = Environment(undefined=StrictUndefined)
    environment.filters["bool"] = bool
    allowed = environment.compile_expression(guard[0])
    assert allowed(cpu_only=True) is True
    assert (
        allowed(cpu_only=False, gpu_artifact=True, chutes_byovm=True, tee_type="tdx")
        is True
    )
    assert (
        allowed(cpu_only=False, gpu_artifact=True, chutes_byovm=False, tee_type="tdx")
        is False
    )
    assert (
        allowed(
            cpu_only=False, gpu_artifact=True, chutes_byovm=True, tee_type="sev-snp"
        )
        is False
    )
    assert "not (storage_node | default(false) | bool)" in guard
