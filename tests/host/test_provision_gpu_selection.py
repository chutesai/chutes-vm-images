"""Render GPU-only provisioning guards with real Ansible and offline systemctl."""

import copy
import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

GUEST = Path(__file__).resolve().parents[2] / "ansible/guest"
GPU_TASKS = {
    "Mask every guest SSH listener on a managed GPU workload image",
    "Create the GPU provisioning registration dependency directory",
    "Require authenticated GPU registration before owner provisioning starts",
}
UNITS = {"ssh.service", "ssh.socket", "chutes-ssh-hostkeys.service"}
PAYLOAD = "[Unit]\nDescription=fixture\n[Service]\nExecStart=/bin/true\n[Install]\nWantedBy=multi-user.target\n"


def preserved_identity(path):
    info = path.lstat()
    # Our own readback may update atime; changes to content/ownership/inode must not pass.
    return tuple(
        getattr(info, name)
        for name in (
            "st_dev",
            "st_ino",
            "st_uid",
            "st_gid",
            "st_mode",
            "st_size",
            "st_mtime_ns",
            "st_ctime_ns",
        )
    )


@pytest.mark.parametrize(
    "mode,initial",
    [("gpu", value) for value in ("absent", "regular", "masked", "alias")]
    + [(mode, "regular") for mode in ("cpu", "byovm", "maintenance", "unspecified")],
)
def test_actual_gpu_tasks_select_only_explicit_workload_artifact(
    tmp_path, mode, initial
):
    ansible = os.environ.get("ANSIBLE_PLAYBOOK") or shutil.which("ansible-playbook")
    systemctl = shutil.which("systemctl")
    analyze = shutil.which("systemd-analyze")
    if not ansible or not systemctl or not analyze:
        if os.environ.get("CHUTES_REQUIRE_TOOLING"):
            pytest.fail("Real Ansible, systemctl and systemd-analyze are required")
        pytest.skip("Ansible or systemctl unavailable")
    role = yaml.safe_load((GUEST / "roles/chutes-provision/tasks/main.yml").read_text())
    tasks = [copy.deepcopy(task) for task in role if task["name"] in GPU_TASKS]
    assert len(tasks) == 3
    for task in tasks:
        assert task["when"] == [
            "gpu_artifact | default(false) | bool",
            "chutes_provision_workload_only | default(false) | bool",
        ]
    root = tmp_path / "root"
    units = root / "etc/systemd/system"
    wants = units / "multi-user.target.wants"
    wants.mkdir(parents=True)
    vendor = root / "usr/lib/systemd/system"
    vendor.mkdir(parents=True)
    (vendor / "ssh.service").write_text(PAYLOAD + "Alias=sshd.service\n")
    alias = units / "sshd.service"
    alias.symlink_to("/usr/lib/systemd/system/ssh.service")
    (wants / "sshd.service").symlink_to("../sshd.service")
    alias_before = preserved_identity(alias)
    vendor_before = preserved_identity(vendor / "ssh.service")
    preserved = {
        "chutes-vm-ssh.service",
        "chutes-vm-guest.service",
        "unrelated.service",
    }
    for name in preserved:
        (units / name).write_text(PAYLOAD)
    before = {name: preserved_identity(units / name) for name in preserved}
    for name in UNITS:
        if initial == "regular":
            (units / name).write_text(PAYLOAD)
        elif initial == "masked":
            (units / name).symlink_to("/dev/null")
        elif initial == "alias":
            (units / name).symlink_to("unrelated.service")
        (wants / name).symlink_to("../" + name)
    original = (
        {name: preserved_identity(units / name) for name in UNITS}
        if initial == "regular"
        else {}
    )
    for task in tasks:
        module = task.get("ansible.builtin.file", task.get("ansible.builtin.copy"))
        field = "path" if "path" in module else "dest"
        if task["name"].startswith("Mask every"):
            assert set(task["loop"]) == UNITS
            assert module == {
                "path": "/etc/systemd/system/{{ item }}",
                "src": "/dev/null",
                "state": "link",
                "force": True,
                "follow": False,
                "owner": "root",
                "group": "root",
            }
        module[field] = str(root / module[field].lstrip("/"))
        for field in ("owner", "group"):
            if field in module:
                module[field] = str(os.getuid() if field == "owner" else os.getgid())
    variables = {
        "ansible_python_interpreter": str(Path(ansible).resolve().parent / "python")
    }
    if mode != "unspecified":
        variables.update(
            {
                "gpu_artifact": mode in {"gpu", "maintenance"},
                "chutes_provision_workload_only": mode in {"gpu", "byovm"},
                "chutes_byovm": mode == "byovm",
                "cpu_only": mode in {"cpu", "byovm"},
            }
        )
    else:
        variables["chutes_provision_workload_only"] = True
    playbook = tmp_path / "provision.yml"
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
        if repetition or mode != "gpu":
            assert "changed=0" in result.stdout
        dependency = units / "chutes-provision.service.d/30-gpu-registration.conf"
        if mode == "gpu":
            assert dependency.read_text() == (
                "[Unit]\nRequires=chutes-gpu-online-registration.service\n"
                "After=chutes-gpu-online-registration.service\n[Service]\n"
                "Environment=PROVISION_WORKLOAD_ONLY=true\n"
            )
            for name in UNITS:
                assert os.readlink(units / name) == "/dev/null"
                actual = subprocess.run(
                    [systemctl, "--root", str(root), "is-enabled", name],
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                assert actual.returncode == 1 and actual.stdout.strip() == "masked"
                assert os.readlink(wants / name) == "../" + name
        else:
            assert not dependency.parent.exists()
            for name in UNITS:
                assert preserved_identity(units / name) == original[name]
                assert (units / name).read_text() == PAYLOAD
        if mode == "gpu":
            actual = subprocess.run(
                [systemctl, "--root", str(root), "is-enabled", "sshd.service"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            assert actual.returncode == 1 and actual.stdout.strip() == "masked"
            loaded = subprocess.run(
                [analyze, "--root", str(root), "verify", "sshd.service"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            assert (
                loaded.returncode != 0 and "Unit ssh.service is masked" in loaded.stderr
            )
        assert preserved_identity(alias) == alias_before
        assert preserved_identity(vendor / "ssh.service") == vendor_before
        assert os.readlink(alias) == "/usr/lib/systemd/system/ssh.service"
        assert os.readlink(wants / "sshd.service") == "../sshd.service"
        for name in preserved:
            assert preserved_identity(units / name) == before[name]
            assert (units / name).read_text() == PAYLOAD


def test_real_playbooks_keep_distinct_workload_and_gpu_authority():
    byovm = yaml.safe_load((GUEST / "playbooks/cpu-byovm.yml").read_text())[0]["vars"]
    assert byovm["chutes_byovm"] is byovm["cpu_only"] is True
    assert byovm["chutes_provision_workload_only"] is True
    assert byovm["gpu"] is False and "gpu_artifact" not in byovm
    gpu = yaml.safe_load((GUEST / "playbooks/gpu-tee-vm.yml").read_text())
    assert (
        "gpu_artifact | default(false) | bool"
        in gpu[0]["tasks"][0]["ansible.builtin.assert"]["that"]
    )
    provision = yaml.safe_load(
        (GUEST / "roles/chutes-provision/tasks/main.yml").read_text()
    )
    login = next(task for task in provision if "ansible.builtin.include_tasks" in task)
    assert login["when"] == "guest_login | default(false) | bool"
    # guest_login (group_vars/all.yml) is false on every workload-only image.
    expression = yaml.safe_load((GUEST / "playbooks/group_vars/all.yml").read_text())[
        "guest_login"
    ]
    assert "not (chutes_provision_workload_only | default(false) | bool)" in expression
    vm = yaml.safe_load((GUEST / "roles/chutes-vm-guest/tasks/main.yml").read_text())
    masks = next(task for task in vm if task["name"].startswith("Mask alternative"))
    assert {"ssh.service", "ssh.socket"} <= set(masks["loop"])
    assert "chutes-vm-ssh.service" not in masks["loop"]
