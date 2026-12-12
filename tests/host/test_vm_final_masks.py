"""Check BYOVM's exact final masks with real Ansible and offline systemctl."""

import copy
import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml
from jinja2 import Environment, StrictUndefined

GUEST = Path(__file__).resolve().parents[2] / "ansible/guest"
EXPECTED = {
    "chutes-agent.service",
    "chutes-provision.service",
    "attestation-service.service",
    "attestation-service-init.service",
    "chutes-config-volume.service",
    "chutes-ingress-policy.service",
    "chutes-scratch.service",
    "ssh.service",
    "ssh.socket",
}
PRESERVED = {
    "chutes-vm-boot-gate.service",
    "chutes-vm-guest.service",
    "chutes-vm-app.service",
    "chutes-vm-ssh.service",
    "chutes-wireguard.service",
    "unrelated.service",
}


def test_vm_final_masks_follow_installers_and_precede_measurement():
    plays = yaml.safe_load((GUEST / "playbooks/cpu-tee-vm.yml").read_text())
    roles = {
        task["ansible.builtin.include_role"]["name"]: (index, task)
        for index, play in enumerate(plays)
        for task in play.get("tasks", [])
        if "ansible.builtin.include_role" in task
    }
    vm_index, vm_task = roles["chutes-vm-guest"]
    assert vm_task["when"] == "chutes_byovm | default(false) | bool"
    for name in ("chutes-agent", "storage-node", "chutes-provision", "security"):
        assert roles[name][0] < vm_index
    assert vm_index < roles["rtmr3-measure"][0]
    tasks = yaml.safe_load((GUEST / "roles/chutes-vm-guest/tasks/main.yml").read_text())
    mask_index = next(
        index
        for index, task in enumerate(tasks)
        if task["name"].startswith("Mask alternative")
    )
    by_name = {task["name"]: index for index, task in enumerate(tasks)}
    for name in ("Install VM lifecycle units", "Install measured application sandbox"):
        assert by_name[name] < mask_index
    assert (
        mask_index < by_name["Enable VM lifecycle without starting it in the builder"]
    )
    assert set(tasks[mask_index]["loop"]) == EXPECTED


def test_final_sealing_cannot_restore_managed_scratch_on_owner_images():
    role = yaml.safe_load((GUEST / "roles/dm-verity/tasks/main.yml").read_text())

    def flatten(tasks):
        for task in tasks:
            yield task
            for field in ("block", "rescue", "always"):
                yield from flatten(task.get(field, []))

    tasks = list(flatten(role))
    managed = {
        "Install the managed container scratch service",
        "Enable chutes-scratch.service in the chroot",
        "Require the encrypted scratch before the chutes-agent may start",
        "Install the chutes-agent scratch-dependency drop-in",
        # Owner images mask chutes-scratch, so the Podman drop-ins stay off them too.
        "Require the encrypted scratch before any Podman service may start",
        "Install the Podman scratch-dependency drop-ins",
        # The image-copy directory is created by chutes-scratch-setup, so off owner images.
        "Create the sealed root's containers.conf drop-in directory",
        "Stage Podman image copies on the encrypted scratch",
    }
    environment = Environment(undefined=StrictUndefined)
    environment.filters["bool"] = bool
    matched = set()
    for task in tasks:
        if task.get("name") not in managed:
            continue
        matched.add(task["name"])
        evaluate = environment.compile_expression(task["when"])
        assert evaluate() is True
        assert evaluate(chutes_byovm=False) is True
        assert evaluate(chutes_byovm=True) is False
    assert matched == managed
    for task in tasks:
        for item in task.get("loop", []):
            if isinstance(item, dict) and item.get("src") in {
                "chutes-scratch-setup",
                "chutes-scratch.service",
            }:
                assert task["name"] == "Install the managed container scratch service"


# Every system service the pinned Podman packages ship (4.9.3 enables the first four
# through default.target; 5.7.0 enables none), each bound to the managed scratch exactly as the
# agent is. podman.socket and podman-auto-update.timer get no drop-in: ordering them after the
# scratch would hold sockets.target/timers.target, and basic.target with them, behind it; whatever
# they trigger starts one of these services, which waits for the scratch.
PODMAN_SCRATCH_UNITS = [
    "podman.service",
    "podman-restart.service",
    "podman-auto-update.service",
    "podman-clean-transient.service",
    "podman-kube@.service",
]
SCRATCH_DROPIN = (
    "[Unit]\n"
    "Requires=chutes-scratch.service\n"
    "After=chutes-scratch.service\n"
    "AssertPathIsMountPoint=/var/lib/containers\n"
)


def test_managed_scratch_binds_the_agent_and_every_podman_service_alike():
    role = yaml.safe_load((GUEST / "roles/dm-verity/tasks/main.yml").read_text())

    def flatten(tasks):
        for task in tasks:
            yield task
            for field in ("block", "rescue", "always"):
                yield from flatten(task.get(field, []))

    tasks = list(flatten(role))
    by_name = {task.get("name"): task for task in tasks}
    names = [task.get("name") for task in tasks]
    agent = by_name["Install the chutes-agent scratch-dependency drop-in"]
    directories = by_name[
        "Require the encrypted scratch before any Podman service may start"
    ]
    dropins = by_name["Install the Podman scratch-dependency drop-ins"]
    assert agent["ansible.builtin.copy"]["content"] == SCRATCH_DROPIN
    assert directories["loop"] == dropins["loop"] == PODMAN_SCRATCH_UNITS
    assert directories["ansible.builtin.file"] == {
        "path": "{{ verity_root_mount }}/etc/systemd/system/{{ item }}.d",
        "state": "directory",
        "owner": "root",
        "group": "root",
        "mode": "0755",
    }
    assert dropins["ansible.builtin.copy"] == {
        "dest": "{{ verity_root_mount }}/etc/systemd/system/{{ item }}.d/20-require-scratch.conf",
        "owner": "root",
        "group": "root",
        "mode": "0644",
        "content": SCRATCH_DROPIN,
    }
    # Written into the sealed root only (never the build guest), next to the agent's drop-in.
    assert (
        names.index("Install the managed container scratch service")
        < names.index("Install the chutes-agent scratch-dependency drop-in")
        < names.index(directories["name"])
        < names.index(dropins["name"])
    )
    # The mount assertion is kept: RequiresMountsFor= cannot wait for a oneshot's mount. No
    # socket or timer is ordered behind the scratch, by these tasks or any other of the role.
    assert "RequiresMountsFor" not in SCRATCH_DROPIN
    held_back = [
        item
        for task in tasks
        for item in task.get("loop", [])
        if isinstance(item, str)
        and item.startswith("podman")
        and not item.endswith(".service")
    ]
    assert held_back == []
    assert "podman.socket.d" not in str(role)
    assert "podman-auto-update.timer.d" not in str(role)


# A Podman pull stages every blob in its image-copy directory until it ends; the default
# /var/tmp is the tmpfs overlay (RAM). The drop-in points it at /var/lib/containers/tmp on the
# encrypted scratch, which chutes-scratch-setup creates after the mount every boot and the agent's
# image-store quota (project 100) covers. It sits outside the graph root, mode 0711 (below).
IMAGE_COPY_TMP = "/var/lib/containers/tmp"
IMAGE_COPY_INSTALL = "install -d -m 0711 -o root -g root " + IMAGE_COPY_TMP
GRAPH_ROOT = "/var/lib/containers/storage"


def test_podman_image_copies_are_staged_on_the_encrypted_scratch():
    import tomllib

    role = yaml.safe_load((GUEST / "roles/dm-verity/tasks/main.yml").read_text())

    def flatten(tasks):
        for task in tasks:
            yield task
            for field in ("block", "rescue", "always"):
                yield from flatten(task.get(field, []))

    tasks = list(flatten(role))
    by_name = {task.get("name"): task for task in tasks}
    names = [task.get("name") for task in tasks]
    directory = by_name["Create the sealed root's containers.conf drop-in directory"]
    dropin = by_name["Stage Podman image copies on the encrypted scratch"]
    assert directory["ansible.builtin.file"] == {
        "path": "{{ verity_root_mount }}/etc/containers/containers.conf.d",
        "state": "directory",
        "owner": "root",
        "group": "root",
        "mode": "0755",
    }
    copy_task = dropin["ansible.builtin.copy"]
    assert copy_task["dest"] == (
        "{{ verity_root_mount }}/etc/containers/containers.conf.d/30-chutes-image-copy-tmp.conf"
    )
    assert (copy_task["owner"], copy_task["group"], copy_task["mode"]) == (
        "root",
        "root",
        "0644",
    )
    assert tomllib.loads(copy_task["content"]) == {
        "engine": {"image_copy_tmp_dir": IMAGE_COPY_TMP}
    }
    # Sealed root only, next to the other managed-scratch tasks.
    assert (
        names.index("Install the managed container scratch service")
        < names.index("Install the Podman scratch-dependency drop-ins")
        < names.index(directory["name"])
        < names.index(dropin["name"])
    )

    setup = (GUEST / "roles/dm-verity/files/chutes-scratch-setup").read_text()
    mounted = setup.index(
        'log "encrypted integrity scratch mounted at /var/lib/containers"'
    )
    assert mounted < setup.index(IMAGE_COPY_INSTALL)


# The setup script's tail, run with stand-in tools: the directory follows the mount, and a failure
# to create it fails the unit (and, through Requires=, the agent) instead of falling back to /var/tmp.
def test_scratch_setup_creates_the_image_copy_directory_after_the_mount(tmp_path):
    setup = (GUEST / "roles/dm-verity/files/chutes-scratch-setup").read_text()
    start = setup.index("mkdir -p /var/lib/containers\n")
    tail = setup[start:]
    calls = tmp_path / "calls"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for tool, rc in (("mkdir", 0), ("mount", 0), ("install", 0)):
        (bin_dir / tool).write_text(
            f'#!/bin/sh\necho "{tool} $*" >> "{calls}"\nexit {rc}\n'
        )
        (bin_dir / tool).chmod(0o755)
    script = 'log() { echo "chutes-scratch: $*" >&2; }\n' + tail
    env = {"PATH": f"{bin_dir}:/usr/bin:/bin"}
    result = subprocess.run(
        ["/bin/sh", "-c", script], env=env, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert calls.read_text().splitlines() == [
        "mkdir -p /var/lib/containers",
        "mount -o nosuid,nodev,prjquota,errors=remount-ro /dev/mapper/chutes-scratch /var/lib/containers",
        IMAGE_COPY_INSTALL,
    ]

    (bin_dir / "install").write_text('#!/bin/sh\necho "install: denied" >&2\nexit 1\n')
    calls.unlink()
    result = subprocess.run(
        ["/bin/sh", "-c", script], env=env, capture_output=True, text=True
    )
    assert result.returncode == 1
    assert "FAILED: image-copy directory: install: denied" in result.stderr


# Nothing overrides the setting: Podman reads the containers.conf.d drop-ins in name order (a later
# one wins) and TMPDIR or CONTAINERS_CONF in the agent's environment would take precedence. The path
# is the one the agent's GC clears and its image-store quota covers.
def test_no_drop_in_or_agent_environment_overrides_the_image_copy_directory():
    import tomllib

    def flatten(tasks):
        for task in tasks:
            yield task
            for field in ("block", "rescue", "always"):
                yield from flatten(task.get(field, []))

    dropins = {}
    for tasks_file in sorted(GUEST.glob("roles/*/tasks/*.yml")):
        for task in flatten(yaml.safe_load(tasks_file.read_text()) or []):
            copy_task = task.get("ansible.builtin.copy") or task.get("copy") or {}
            if "containers.conf.d/" in str(copy_task.get("dest", "")):
                dropins[copy_task["dest"].rsplit("/", 1)[1]] = tomllib.loads(
                    copy_task["content"]
                )
    assert "30-chutes-image-copy-tmp.conf" in dropins
    setting = {
        name: conf["engine"]["image_copy_tmp_dir"]
        for name, conf in dropins.items()
        if "image_copy_tmp_dir" in conf.get("engine", {})
    }
    assert setting == {"30-chutes-image-copy-tmp.conf": IMAGE_COPY_TMP}
    for conf in dropins.values():
        environment = conf.get("engine", {}).get("env", [])
        assert not any(
            item.startswith(("TMPDIR=", "CONTAINERS_CONF")) for item in environment
        )
    agent = GUEST / "roles/chutes-agent/files"
    for name in ("chutes-agent.service", "agent.env"):
        text = (agent / name).read_text()
        assert "TMPDIR" not in text and "CONTAINERS_CONF" not in text
    config = (GUEST.parents[1] / "src/chutes-agent/chutes_agent/config.py").read_text()
    assert 'default="/var/lib/containers", alias="CHUTES_CHUTE_SCRATCH_MOUNT"' in config
    assert os.path.join("/var/lib/containers", "tmp") == IMAGE_COPY_TMP


# Podman creates a user-namespaced container's intermediate root mount point in the image-copy
# directory (its TMPDIR), and runc remounts it from the container's user namespace, to which every
# guest directory is "other". Under the 0700 graph root that lookup fails with EACCES, so the
# directory is outside the graph root and searchable by others (0711).
def test_a_container_root_can_reach_the_image_copy_directory():
    assert os.path.commonpath([IMAGE_COPY_TMP, GRAPH_ROOT]) != GRAPH_ROOT
    assert os.path.dirname(IMAGE_COPY_TMP) == "/var/lib/containers"
    setup = (GUEST / "roles/dm-verity/files/chutes-scratch-setup").read_text()
    code = [
        line.strip() for line in setup.splitlines() if not line.lstrip().startswith("#")
    ]
    assert [line for line in code if "install -d" in line] == [
        f"if ! out=$({IMAGE_COPY_INSTALL} 2>&1); then"
    ]
    mode = int(IMAGE_COPY_INSTALL.split()[3], 8)
    assert mode & 0o001 and not mode & 0o022
    assert not any(GRAPH_ROOT in line for line in code)


@pytest.mark.parametrize("initial", ["regular", "absent", "masked", "alias"])
def test_real_ansible_vm_masks_preserve_other_units_and_are_idempotent(
    tmp_path, initial
):
    ansible = os.environ.get("ANSIBLE_PLAYBOOK") or shutil.which("ansible-playbook")
    systemctl = shutil.which("systemctl")
    if not ansible or not systemctl:
        if os.environ.get("CHUTES_REQUIRE_TOOLING"):
            pytest.fail("Ansible and systemctl are required for VM mask fixtures")
        pytest.skip("Ansible or systemctl is unavailable")
    role = yaml.safe_load((GUEST / "roles/chutes-vm-guest/tasks/main.yml").read_text())
    task = copy.deepcopy(
        next(item for item in role if item["name"].startswith("Mask alternative"))
    )
    assert set(task["loop"]) == EXPECTED
    module = task["ansible.builtin.file"]
    assert module == {
        "path": "/etc/systemd/system/{{ item }}",
        "src": "/dev/null",
        "state": "link",
        "force": True,
        "follow": False,
        "owner": "root",
        "group": "root",
    }
    root = tmp_path / "root"
    units = root / "etc/systemd/system"
    wants = units / "multi-user.target.wants"
    wants.mkdir(parents=True)
    payload = "[Unit]\nDescription=fixture\n[Service]\nExecStart=/bin/true\n[Install]\nWantedBy=multi-user.target\n"
    for name in PRESERVED:
        (units / name).write_text(payload)
        (wants / name).symlink_to("../" + name)
    unchanged = {name: (units / name).lstat() for name in PRESERVED}
    for name in EXPECTED:
        if initial == "regular":
            (units / name).write_text(payload)
        elif initial == "masked":
            (units / name).symlink_to("/dev/null")
        elif initial == "alias":
            (units / name).symlink_to("unrelated.service")
        (wants / name).symlink_to("../" + name)
    if initial == "regular":
        old = subprocess.run(
            [systemctl, "--root", str(root), "mask", "chutes-agent.service"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert old.returncode != 0 and "already exists" in old.stderr
        assert (units / "chutes-agent.service").read_text() == payload
    # Remap only the destination and ownership into this caller's disposable root.
    module["path"] = str(units / "{{ item }}")
    module["owner"] = str(os.getuid())
    module["group"] = str(os.getgid())
    executable = Path(ansible).resolve().parent / "python"
    assert executable.is_file()
    playbook = tmp_path / "mask.yml"
    playbook.write_text(
        yaml.safe_dump(
            [
                {
                    "hosts": "localhost",
                    "connection": "local",
                    "gather_facts": False,
                    "vars": {"ansible_python_interpreter": str(executable)},
                    "tasks": [task],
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
        if repetition or initial == "masked":
            assert "changed=0" in result.stdout
        for name in EXPECTED:
            assert os.readlink(units / name) == "/dev/null"
            result = subprocess.run(
                [systemctl, "--root", str(root), "is-enabled", name],
                text=True,
                capture_output=True,
                timeout=10,
            )
            assert result.returncode == 1 and result.stdout.strip() == "masked"
            assert os.readlink(wants / name) == "../" + name
        for name in PRESERVED:
            after = (units / name).lstat()
            before = unchanged[name]
            assert (after.st_ino, after.st_mode, after.st_mtime_ns) == (
                before.st_ino,
                before.st_mode,
                before.st_mtime_ns,
            )
            assert (units / name).read_text() == payload
            result = subprocess.run(
                [systemctl, "--root", str(root), "is-enabled", name],
                text=True,
                capture_output=True,
                timeout=10,
            )
            assert result.returncode == 0 and result.stdout.strip() == "enabled"
