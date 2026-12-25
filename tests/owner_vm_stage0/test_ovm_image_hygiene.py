"""What the image does so the strict allowlist check passes: sudo-common purged and no /etc/sudoers* left; the seed builder (mmdebstrap and what it alone brought in: uidmap's
setuid newuidmap/newgidmap) purged once the seed is built; netplan's outside-systemd D-Bus activation
diverted; the guest venv checked against its lock instead of scanned."""

import hashlib
import os
import shutil
import subprocess

import pytest
import yaml

from .conftest import REPO_ROOT

GUEST = REPO_ROOT / "ansible/guest"
STAGE0 = GUEST / "roles/owner-vm-stage0"
SEED = GUEST / "roles/owner-vm-seed"
ANSIBLE = os.environ.get("ANSIBLE_PLAYBOOK") or shutil.which("ansible-playbook")


def _tasks(role):
    return yaml.safe_load((role / "tasks/main.yml").read_text())


def _defaults():
    return yaml.safe_load((STAGE0 / "defaults/main.yml").read_text())


def test_sudo_common_is_purged_and_no_sudoers_may_remain():
    defaults = _defaults()
    for package in ("sudo", "sudo-rs", "sudo-common"):
        assert package in defaults["owner_vm_stage0_purge"], package
    tasks = _tasks(STAGE0)
    names = [task["name"] for task in tasks]
    purge = names.index(
        "Purge services, setuid helpers and sudo the stage-0 allowlist does not admit"
    )
    find = names.index("Find any sudoers file left in the stage-0 root")
    require = names.index("Require no sudoers in the stage-0 root")
    assert purge < find < require
    assert tasks[find]["ansible.builtin.find"] == {
        "paths": "/etc",
        "patterns": "sudoers*",
        "file_type": "any",
        "hidden": True,
    }
    assert tasks[require]["ansible.builtin.assert"]["that"] == [
        "owner_vm_stage0_sudoers.matched == 0"
    ]


def test_netplans_dbus_activation_is_diverted_and_asserted_gone():
    defaults = _defaults()
    assert defaults["owner_vm_stage0_dbus_diversions"] == [
        "/usr/share/dbus-1/system-services/io.netplan.Netplan.service"
    ]
    assert "netplan.io" in defaults["owner_vm_stage0_packages"]
    tasks = _tasks(STAGE0)
    names = [task["name"] for task in tasks]
    install = names.index(
        "Install stage 0's tools"
    )
    divert = names.index("Divert the D-Bus activation files stage 0 does not use")
    left = names.index("Read the diverted D-Bus activation paths")
    require = names.index("Require the diverted D-Bus activation files gone")
    allowlist_policy = names.index("Write the stage-0 allowlist policy")
    assert install < divert < left < require < allowlist_policy
    argv = tasks[divert]["ansible.builtin.command"]["argv"]
    assert argv[:5] == [
        "dpkg-divert",
        "--local",
        "--rename",
        "--divert",
        "/usr/lib/chutes-owner-vm/diverted-dbus/{{ item | basename }}",
    ]
    assert argv[5:] == ["--add", "{{ item }}"]
    # Out of every directory the allowlist reads D-Bus activations from.
    assert not argv[4].startswith(("/usr/share/dbus-1", "/usr/local/share/dbus-1"))


def test_the_guest_venv_is_pinned_to_its_lock_in_the_policy():
    defaults = _defaults()
    (venv,) = defaults["owner_vm_stage0_pinned_venvs"]
    assert venv["path"] == "opt/chutes-guest/venv"
    assert venv["lock"] == "opt/chutes-guest/requirements-main.lock"
    assert venv["bootstrap"] == ["pip"]
    # The one extra site-packages file is the guest-services role's .pth, by its sha256.
    guest_services = yaml.safe_load((GUEST / "roles/guest-services/tasks/install-guest-services.yml").read_text())
    (pth,) = [
        task
        for task in guest_services
        if task.get("name")
        == "Expose measured local source without an unpinned build backend"
    ]
    content = pth["ansible.builtin.copy"]["content"].encode()
    assert venv["site_files"] == {
        "chutes-guest-local-source.pth": hashlib.sha256(content).hexdigest()
    }
    install = yaml.safe_load(
        (GUEST / "roles/guest-services/tasks/install-guest-runtime.yml").read_text()
    )
    rendered = [t for t in install if "requirements-main.lock" in str(t)]
    assert any("--require-hashes" in str(task) for task in rendered)
    text = (STAGE0 / "tasks/main.yml").read_text()
    policy = " ".join(text.split("      pinned_venvs: >-\n")[1].split("power_key_units")[0].split())
    assert policy.startswith(
        "{{ owner_vm_stage0_pinned_venvs + (owner_vm_stage0_pinned_venvs_gpu if (owner_vm_stage0_gpu |"
    )
    # A GPU stage 0's evidence runtime is held to its own lock.
    (evidence,) = defaults["owner_vm_stage0_pinned_venvs_gpu"]
    install = (GUEST / "roles/guest-services/tasks/install-nvevidence-cli.yml").read_text()
    for path in (evidence["path"], evidence["lock"]):
        assert f"/{path}" in install
    assert defaults["owner_vm_stage0_secret_scan_dirs"] == [
        "etc",
        "opt",
        "root",
        "usr/local",
        "var/lib",
        "home",
    ]


SEED_PURGE = "Purge the seed builder (mmdebstrap and everything it alone brought in)"
SEED_GONE = "Require the seed builder gone from the stage-0 root"


def test_the_seed_builder_is_purged_after_the_seed_is_built():
    tasks = _tasks(SEED)
    names = [task["name"] for task in tasks]
    before = names.index("List the packages installed before the seed builder")
    install = names.index("Install the seed builder")
    after = names.index("List the packages installed with the seed builder")
    record = names.index("Record the seed builder's own packages")
    reconstruct = names.index(
        "Reconstruct the seed as a deterministic ext4 (twice built and compared)"
    )
    work = names.index("Remove the seed work tree from the stage-0 root")
    purge, gone = names.index(SEED_PURGE), names.index(SEED_GONE)
    assert before < install < after < record < reconstruct < work < purge < gone
    assert gone == len(names) - 1
    assert tasks[purge]["ansible.builtin.apt"] == {
        "name": "{{ owner_vm_seed_builder_packages }}",
        "state": "absent",
        "purge": True,
    }
    # The seed play runs before the stage-0 role's allowlist and the dm-verity seal.
    play = yaml.safe_load((GUEST / "playbooks/owner-vm-stage0.yml").read_text())
    order = [
        task.get("ansible.builtin.include_role", {}).get("name")
        for entry in play
        for task in entry.get("tasks", [])
    ]
    assert order.index("owner-vm-seed") < order.index("dm-verity")


def _gone_script(packages, installed):
    """The assertion's shell, its package list substituted, with a stub dpkg-query."""
    tasks = _tasks(SEED)
    (gone,) = [task for task in tasks if task["name"] == SEED_GONE]
    cmd = gone["ansible.builtin.shell"]["cmd"]
    expression = "{{ owner_vm_seed_builder_packages | map('quote') | join(' ') }}"
    assert expression in cmd
    return cmd.replace(expression, " ".join(packages)), installed


@pytest.mark.parametrize(
    "installed, ok",
    [
        ((), True),
        (("uidmap",), False),
        (("mmdebstrap",), False),
        (("arch-test",), False),
    ],
)
def test_the_seed_builder_assertion_refuses_a_survivor(tmp_path, installed, ok):
    if any(os.path.exists(p) for p in ("/usr/bin/mmdebstrap", "/usr/bin/newuidmap")):
        pytest.skip("this host carries the seed builder's files")
    script, _ = _gone_script(["mmdebstrap", "uidmap", "arch-test"], installed)
    stub = tmp_path / "bin"
    stub.mkdir()
    (stub / "dpkg-query").write_text(
        "#!/bin/bash\n"
        f'case " {" ".join(installed)} " in *" ${{@: -1}} "*) printf installed;; '
        '*) echo "dpkg-query: no packages found" >&2; exit 1;; esac\n'
    )
    os.chmod(stub / "dpkg-query", 0o755)
    result = subprocess.run(
        ["bash", "-c", script],
        env={"PATH": f"{stub}:/usr/bin:/bin"},
        capture_output=True,
        text=True,
    )
    assert (result.returncode == 0) is ok, result.stderr
    if not ok:
        assert f"seed builder package still installed: {installed[0]}" in result.stderr


@pytest.mark.skipif(ANSIBLE is None, reason="ansible-playbook is not installed")
def test_the_seed_builders_packages_are_what_its_install_added(tmp_path):
    """The role's set_fact, verbatim, over the two dpkg-query listings (real Ansible)."""
    (record,) = [
        t for t in _tasks(SEED) if t["name"] == "Record the seed builder's own packages"
    ]
    before = ["installed base-files", "installed e2fsprogs", "config-files oldpkg"]
    after = before + [
        "installed mmdebstrap",
        "installed uidmap",
        "installed arch-test",
        "half-installed broken",
    ]
    play = [
        {
            "hosts": "localhost",
            "connection": "local",
            "gather_facts": False,
            "vars": {
                "owner_vm_seed_packages_before": {"stdout_lines": before},
                "owner_vm_seed_packages_after": {"stdout_lines": after},
            },
            "tasks": [
                record,
                {
                    "ansible.builtin.copy": {
                        "content": "{{ owner_vm_seed_builder_packages | to_json }}",
                        "dest": str(tmp_path / "out.json"),
                    }
                },
            ],
        }
    ]
    (tmp_path / "play.yml").write_text(yaml.safe_dump(play, sort_keys=False))
    result = subprocess.run(
        [ANSIBLE, "-i", "localhost,", str(tmp_path / "play.yml")],
        capture_output=True,
        text=True,
        env={**os.environ, "ANSIBLE_LOCAL_TEMP": str(tmp_path / "tmp")},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    import json

    assert sorted(json.loads((tmp_path / "out.json").read_text())) == [
        "arch-test",
        "mmdebstrap",
        "uidmap",
    ]


def test_the_podman_scratch_drop_ins_never_reach_stage0_or_the_seed():
    """dm-verity writes the Podman scratch drop-ins on managed images only
    (never with chutes_byovm). Stage 0 sets chutes_byovm, never runs chutes-agent (the only role that installs
    Podman) and its seed carries Docker, not Podman: neither image gets a Podman unit or drop-in.
    """
    dm_verity = (GUEST / "roles/dm-verity/tasks/main.yml").read_text()
    for name in (
        "Require the encrypted scratch before any Podman service may start",
        "Install the Podman scratch-dependency drop-ins",
    ):
        start = dm_verity.index(f"- name: {name}")
        task = dm_verity[start : dm_verity.index("\n\n", start)]
        assert "when: not (chutes_byovm | default(false) | bool)" in task, name
    play = yaml.safe_load((GUEST / "playbooks/owner-vm-stage0.yml").read_text())
    assert play[0]["vars"]["chutes_byovm"] is True
    roles = {
        task.get("ansible.builtin.include_role", {}).get("name")
        for entry in play
        for task in entry.get("tasks", [])
    }
    assert "chutes-agent" not in roles
    seed = yaml.safe_load((SEED / "defaults/main.yml").read_text())
    assert not [p for p in seed["owner_vm_seed_packages"] if "podman" in p]
    assert not [p for p in _defaults()["owner_vm_stage0_packages"] if "podman" in p]
