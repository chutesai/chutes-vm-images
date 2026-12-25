"""Build-time opt-ins reach measured env files without enabling direct access."""

import copy
import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
GUEST = ROOT / "ansible/guest"
SWITCHES = {
    # The custody recipient (the agent's release of a workload's secrets after it has validated
    # the signed launch and image) is the agent's only measured opt-in.
    "chutes-agent": {
        "CHUTES_CUSTODY_RECIPIENT_ENABLED": "chutes_custody_recipient_enabled",
    },
    "storage-node": {
        "CHUTEFS_CUSTODY_CLIENT_ENABLED": "chutefs_custody_client_enabled",
        "CHUTEFS_MODEL_READ_GRANTS": "chutefs_model_read_grants",
    },
}


@pytest.mark.parametrize("role", SWITCHES)
@pytest.mark.parametrize("enabled", [False, True])
def test_real_ansible_renders_measured_feature_switches(tmp_path, role, enabled):
    role_dir = GUEST / "roles" / role
    defaults = yaml.safe_load((role_dir / "defaults/main.yml").read_text())
    switches = SWITCHES[role]
    assert all(defaults[variable] is False for variable in switches.values())
    role_tasks = yaml.safe_load((role_dir / "tasks/main.yml").read_text())
    selected = [
        copy.deepcopy(task)
        for task in role_tasks
        if task.get("ansible.builtin.lineinfile", {}).get("regexp")
        in {f"^{name}=" for name in switches}
    ]
    assert len(selected) == len(switches)
    source_name = "agent.env" if role == "chutes-agent" else "storage.env"
    target = tmp_path / source_name
    original = (role_dir / "files" / source_name).read_text()
    # Re-provisioning a prepared image must also turn an old opt-in back off.
    for name in switches:
        original = original.replace(
            f"{name}=false", f"{name}={str(not enabled).lower()}"
        )
    target.write_text(original)
    for task in selected:
        module = task["ansible.builtin.lineinfile"]
        assert module["path"] in (
            "/etc/chutes-agent/agent.env",
            "/etc/chutes-storage/storage.env",
        )
        assert module["create"] is False
        module["path"] = str(target)
    ansible = os.environ.get("ANSIBLE_PLAYBOOK") or shutil.which("ansible-playbook")
    if not ansible:
        if os.environ.get("CHUTES_REQUIRE_TOOLING"):
            pytest.fail("Ansible is required for measured env rendering")
        pytest.skip("Ansible is unavailable")
    executable = Path(ansible).resolve().parent / "python"
    assert executable.is_file()
    playbook = tmp_path / "render.yml"
    ansible_config = tmp_path / "ansible.cfg"
    ansible_config.write_text("[defaults]\n")
    playbook.write_text(
        yaml.safe_dump(
            [
                {
                    "hosts": "localhost",
                    "connection": "local",
                    "gather_facts": False,
                    "vars": {
                        **defaults,
                        **{
                            variable: str(enabled).lower()
                            for variable in switches.values()
                        },
                        "ansible_python_interpreter": str(executable),
                    },
                    "tasks": selected,
                }
            ]
        )
    )
    result = subprocess.run(
        [ansible, "-i", "localhost,", str(playbook)],
        cwd=tmp_path,
        env={**os.environ, "ANSIBLE_CONFIG": str(ansible_config)},
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    values = dict(
        line.split("=", 1)
        for line in target.read_text().splitlines()
        if line and not line.startswith("#")
    )
    assert all(values[name] == str(enabled).lower() for name in switches)
    if role == "chutes-agent":
        assert "CHUTES_RUNTIME_STATEMENT_DIRECT_PORT" not in values


def test_opt_ins_are_rendered_before_measurement_in_each_guest_family():
    for family in ("cpu", "gpu"):
        plays = yaml.safe_load((GUEST / f"playbooks/{family}-tee-vm.yml").read_text())
        roles = [
            (index, task["ansible.builtin.include_role"]["name"])
            for index, play in enumerate(plays)
            for task in play.get("tasks", [])
            if "ansible.builtin.include_role" in task
        ]
        measured_at = next(index for index, name in roles if name == "rtmr3-measure")
        assert (
            next(index for index, name in roles if name == "chutes-agent") < measured_at
        )
        if family == "cpu":
            assert (
                next(index for index, name in roles if name == "storage-node")
                < measured_at
            )
