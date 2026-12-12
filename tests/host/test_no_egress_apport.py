"""The security role's apport handling (``roles/security/tasks/no-egress.yml``).

apport stays installed (ubuntu-server depends on it) and its service rewrites ``kernel.core_pattern``
and ``fs.suid_dumpable`` after systemd-sysctl, so the role masks apport's units and
``chutes-no-coredump.service`` re-applies ``99-chutes-no-coredump.conf`` after apport's place in boot.
"""

from __future__ import annotations

import copy
import grp
import os
import pwd
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml  # type: ignore[import-untyped]
from jinja2 import Environment, StrictUndefined

REPO_ROOT = Path(__file__).resolve().parents[2]
SECURITY = REPO_ROOT / "ansible/guest/roles/security"
NO_EGRESS = SECURITY / "tasks/no-egress.yml"
REAPPLY_UNIT = SECURITY / "files/chutes-no-coredump.service"
SYSCTL_FILE = "/etc/sysctl.d/99-chutes-no-coredump.conf"

# apport 2.34.1-0ubuntu0.1's unit files as the base image carries them
# (usr/lib/systemd/system/apport*). Four are enabled there: apport.service,
# apport-autoreport.path, apport-autoreport.timer and apport-forward.socket.
APPORT_UNITS = (
    "apport.service",
    "apport-autoreport.path",
    "apport-autoreport.service",
    "apport-autoreport.timer",
    "apport-coredump-hook@.service",
    "apport-forward.socket",
    "apport-forward@.service",
)
APPORT_ENABLEMENT_LINKS = (
    "/etc/systemd/system/multi-user.target.wants/apport.service",
    "/etc/systemd/system/paths.target.wants/apport-autoreport.path",
    "/etc/systemd/system/sockets.target.wants/apport-forward.socket",
    "/etc/systemd/system/timers.target.wants/apport-autoreport.timer",
)
# The re-apply unit's only condition: owner-VM stage 0 purges apport and admits no unit outside its
# allowlist (its deny-by-default `systemctl mask` cannot mask a unit file in /etc/systemd/system).
STAGE0_SKIP = "not (owner_vm_stage0 | default(false) | bool)"
APPORT_TASKS = (
    "Find apport's unit links in /etc/systemd/system",
    "Disable apport's units (remove their links in the .wants/.requires directories)",
    "Mask apport's units",
    "Read apport's settings file",
    "Turn apport off in its settings file (its Python crash hook and init script)",
    "Install the unit that re-applies the no-core-dump sysctl last",
    "Enable the no-core-dump re-apply unit",
)
APPORT_SETTINGS = "/etc/default/apport"
SETTINGS_EXIST = "security_apport_default.stat.exists"
# /etc/default/apport as apport 2.34.1-0ubuntu0.1 installs it.
PACKAGED_SETTINGS = (
    "# set this to 0 to disable apport, or to 1 to enable it\n"
    "# you can temporarily override this with\n"
    "# sudo service apport start force_start=1\n"
    "enabled=1\n"
)
# apport_python_hook.enabled() and /usr/share/apport/is-enabled: a line of this form turns apport off.
APPORT_OFF_LINE = r"^\s*enabled\s*=\s*0\s*$"


def _tasks() -> list[dict]:
    tasks = yaml.safe_load(NO_EGRESS.read_text())
    assert isinstance(tasks, list)
    names = [task["name"] for task in tasks]
    assert len(names) == len(set(names))
    return tasks


def _by_name() -> dict[str, dict]:
    return {task["name"]: task for task in _tasks()}


def _unit(path: Path) -> dict[str, dict[str, list[str]]]:
    sections: dict[str, dict[str, list[str]]] = {}
    current = None
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            current = sections.setdefault(line[1:-1], {})
            continue
        assert current is not None, line
        key, _, value = line.partition("=")
        current.setdefault(key, []).append(value)
    return sections


def _ansible_environment() -> Environment:
    environment = Environment(undefined=StrictUndefined)
    # Ansible's `match` test: re.match against the start of the value.
    environment.tests["match"] = lambda value, pattern: (
        re.match(pattern, value) is not None
    )
    # Ansible's `bool` filter (non-strict): these values are true, everything else false.
    environment.filters["bool"] = lambda value: (
        str(value).lower() in ("true", "yes", "on", "1", "y", "t")
    )
    return environment


def test_no_egress_is_included_on_every_image():
    main = yaml.safe_load((SECURITY / "tasks/main.yml").read_text())
    (block,) = main
    assert block["tags"] == "security" and "when" not in block
    (include,) = [
        task
        for task in block["block"]
        if task.get("ansible.builtin.include_tasks") == "no-egress.yml"
    ]
    assert include["tags"] == ["no-egress"]
    assert "when" not in include


def test_the_apport_tasks_follow_the_sysctl_file_on_every_image():
    names = [task["name"] for task in _tasks()]
    sysctl = names.index("Disable core dumps via sysctl")
    assert names[sysctl + 1 : sysctl + 1 + len(APPORT_TASKS)] == list(APPORT_TASKS)
    tasks = _by_name()
    for name in APPORT_TASKS[:4]:
        assert "when" not in tasks[name], name  # the no-coredump tasks' condition: none
    assert tasks[APPORT_TASKS[4]]["when"] == SETTINGS_EXIST  # only where the file is
    for name in APPORT_TASKS[5:]:
        assert tasks[name]["when"] == STAGE0_SKIP, name
    copy = tasks["Disable core dumps via sysctl"]["ansible.builtin.copy"]
    assert copy["dest"] == SYSCTL_FILE
    assert copy["content"].splitlines()[1:] == [
        "kernel.core_pattern=|/bin/false",
        "fs.suid_dumpable=0",
    ]


def test_every_apport_unit_is_masked_with_the_dev_null_link_form():
    mask = _by_name()[APPORT_TASKS[2]]
    file = mask["ansible.builtin.file"]
    assert file == {
        "path": "/etc/systemd/system/{{ item }}",
        "src": "/dev/null",
        "state": "link",
        "force": True,
        "follow": False,
        "owner": "root",
        "group": "root",
    }
    assert mask["loop"] == list(APPORT_UNITS)


def test_the_enablement_links_are_removed_and_the_masks_kept():
    tasks = _by_name()
    find = tasks[APPORT_TASKS[0]]
    assert find["ansible.builtin.find"] == {
        "paths": "/etc/systemd/system",
        "patterns": "apport*",
        "file_type": "link",
        "recurse": True,
    }
    assert find["register"] == "security_apport_links"
    disable = tasks[APPORT_TASKS[1]]
    assert disable["ansible.builtin.file"] == {"path": "{{ item }}", "state": "absent"}
    loop = disable["loop"]
    assert loop.startswith("{{") and loop.endswith("}}")
    expression = _ansible_environment().compile_expression(loop[2:-2].strip())
    found = [
        *APPORT_ENABLEMENT_LINKS,
        "/etc/systemd/system/default.target.wants/apport-x.service",
        "/etc/systemd/system/multi-user.target.requires/apport.service",
        # A rebuild or re-run finds the masks too; they must stay.
        *(f"/etc/systemd/system/{unit}" for unit in APPORT_UNITS),
    ]
    removed = expression(
        security_apport_links={"files": [{"path": path} for path in found]}
    )
    assert removed == [
        *APPORT_ENABLEMENT_LINKS,
        "/etc/systemd/system/default.target.wants/apport-x.service",
        "/etc/systemd/system/multi-user.target.requires/apport.service",
    ]
    assert (
        expression(security_apport_links={"files": []}) == []
    )  # an image with no apport


def test_the_reapply_unit_applies_the_sysctl_file_after_apport_and_systemd_sysctl():
    unit = _unit(REAPPLY_UNIT)
    assert set(unit) == {"Unit", "Service", "Install"}
    after = {name for value in unit["Unit"]["After"] for name in value.split()}
    assert {"systemd-sysctl.service", "apport.service"} <= after
    assert "DefaultDependencies" not in unit["Unit"]
    assert "Before" not in unit["Unit"]
    assert unit["Service"] == {
        "Type": ["oneshot"],
        "RemainAfterExit": ["yes"],
        "ExecStart": [f"/usr/lib/systemd/systemd-sysctl {SYSCTL_FILE}"],
    }
    assert unit["Install"] == {"WantedBy": ["multi-user.target"]}
    tasks = _by_name()
    install = tasks[APPORT_TASKS[5]]["ansible.builtin.copy"]
    assert install == {
        "src": "chutes-no-coredump.service",
        "dest": "/etc/systemd/system/chutes-no-coredump.service",
        "owner": "root",
        "group": "root",
        "mode": "0644",
    }
    assert tasks[APPORT_TASKS[6]]["ansible.builtin.systemd"] == {
        "name": "chutes-no-coredump.service",
        "enabled": True,
        "daemon_reload": True,
    }


def test_only_owner_vm_stage_0_skips_the_reapply_unit_and_it_has_no_apport():
    condition = _ansible_environment().compile_expression(STAGE0_SKIP)
    assert condition() is True and condition(owner_vm_stage0=False) is True
    assert condition(owner_vm_stage0=True) is False
    playbooks = REPO_ROOT / "ansible/guest/playbooks"
    stage0 = yaml.safe_load((playbooks / "owner-vm-stage0.yml").read_text())
    (harden,) = [play for play in stage0 if play["name"].startswith("Lock accounts")]
    assert harden["vars"]["owner_vm_stage0"] is True  # the plays' shared vars anchor
    assert {"name": "security"} in [
        task.get("ansible.builtin.include_role") for task in harden["tasks"]
    ]
    stage0_defaults = (
        REPO_ROOT / "ansible/guest/roles/owner-vm-stage0/defaults/main.yml"
    )
    defaults = yaml.safe_load(stage0_defaults.read_text())
    assert "apport" in defaults["owner_vm_stage0_purge"]
    for name in ("cpu-tee-vm.yml", "gpu-tee-vm.yml"):
        text = (playbooks / name).read_text()
        assert "- not (owner_vm_stage0 | default(false) | bool)" in text, name


def test_apport_is_turned_off_in_its_settings_file_and_none_is_created():
    tasks = _by_name()
    stat = tasks[APPORT_TASKS[3]]
    assert stat["ansible.builtin.stat"] == {"path": APPORT_SETTINGS}
    assert stat["register"] == "security_apport_default"
    turn_off = tasks[APPORT_TASKS[4]]
    assert turn_off["ansible.builtin.lineinfile"] == {
        "path": APPORT_SETTINGS,
        "regexp": r"^\s*enabled\s*=",
        "line": "enabled=0",
        "create": False,
    }
    assert turn_off["when"] == SETTINGS_EXIST
    assert re.search(APPORT_OFF_LINE, "enabled=0", re.M)
    assert re.match(turn_off["ansible.builtin.lineinfile"]["regexp"], "enabled=1")


SETTINGS_CASES = {  # name: the file before the role (None: absent, as on stage 0)
    "packaged": PACKAGED_SETTINGS,
    "already off": PACKAGED_SETTINGS.replace("enabled=1", "enabled=0"),
    "indented with spaces": "  enabled = 1\n",
    "set twice": "enabled=1\n# again\nenabled=1\n",
    "absent": None,
}


@pytest.mark.parametrize("case", sorted(SETTINGS_CASES))
def test_real_ansible_turns_apport_off_where_its_settings_file_exists(tmp_path, case):
    ansible = os.environ.get("ANSIBLE_PLAYBOOK") or shutil.which("ansible-playbook")
    if not ansible:
        if os.environ.get("CHUTES_REQUIRE_TOOLING"):
            pytest.fail("Ansible is required for the apport settings tasks")
        pytest.skip("Ansible is unavailable")
    executable = Path(ansible).resolve().parent / "python"
    assert executable.is_file()
    tasks = _by_name()
    stat, turn_off = (copy.deepcopy(tasks[name]) for name in APPORT_TASKS[3:5])
    target = tmp_path / "apport"
    stat["ansible.builtin.stat"]["path"] = str(target)
    turn_off["ansible.builtin.lineinfile"]["path"] = str(target)
    before = SETTINGS_CASES[case]
    if before is not None:
        target.write_text(before)
    playbook = tmp_path / "apport-settings.yml"
    ansible_config = tmp_path / "ansible.cfg"
    ansible_config.write_text("[defaults]\n")
    playbook.write_text(
        yaml.safe_dump(
            [
                {
                    "hosts": "localhost",
                    "connection": "local",
                    "gather_facts": False,
                    "vars": {"ansible_python_interpreter": str(executable)},
                    "tasks": [stat, turn_off],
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
    if before is None:
        assert not os.path.lexists(target)  # stage 0: nothing created
        return
    after = target.read_text()
    settings = [
        line for line in after.splitlines() if re.match(r"^\s*enabled\s*=", line)
    ]
    assert settings[-1] == "enabled=0", after
    # apport_python_hook.enabled() and /usr/share/apport/is-enabled read any such line as off.
    assert re.search(APPORT_OFF_LINE, after, re.M), after
    # /etc/init.d/apport sets enabled=1, then sources the file: the last assignment wins.
    sourced = subprocess.run(
        ["/bin/sh", "-c", 'enabled=1; . "$1"; printf %s "$enabled"', "sh", target],
        capture_output=True,
        text=True,
        check=True,
    )
    assert sourced.stdout == "0"
    comments = [line for line in before.splitlines() if line.startswith("#")]
    assert [line for line in after.splitlines() if line.startswith("#")] == comments


# Representative bodies of apport 2.34.1's units; their [Install] sections give the image's four
# enablement links.
APPORT_UNIT_BODIES = {
    "apport.service": "[Service]\nType=oneshot\nExecStart=/usr/share/apport/apport --start\n"
    "[Install]\nWantedBy=multi-user.target\n",
    "apport-autoreport.path": "[Path]\nPathExistsGlob=/var/crash/*.crash\n"
    "[Install]\nWantedBy=paths.target\n",
    "apport-autoreport.service": "[Service]\nType=oneshot\n"
    "ExecStart=/usr/share/apport/whoopsie-upload-all\n",
    "apport-autoreport.timer": "[Timer]\nOnBootSec=1min\n[Install]\nWantedBy=timers.target\n",
    "apport-coredump-hook@.service": "[Service]\nType=oneshot\n"
    "ExecStart=/usr/share/apport/apport --from-systemd-coredump %i\n",
    "apport-forward.socket": "[Socket]\nListenStream=/run/apport.socket\nAccept=yes\n"
    "[Install]\nWantedBy=sockets.target\n",
    "apport-forward@.service": "[Service]\nExecStart=/usr/share/apport/apport -F\n"
    "StandardInput=socket\n",
}


def _recap(output: str) -> dict[str, int]:
    match = re.search(
        r"localhost\s*:\s*ok=(\d+)\s+changed=(\d+)\s+unreachable=(\d+)\s+failed=(\d+)",
        output,
    )
    assert match, output
    return dict(
        zip(("ok", "changed", "unreachable", "failed"), map(int, match.groups()))
    )


def test_real_ansible_masks_every_apport_unit_and_a_second_run_changes_nothing(
    tmp_path,
):
    ansible = os.environ.get("ANSIBLE_PLAYBOOK") or shutil.which("ansible-playbook")
    if not ansible:
        if os.environ.get("CHUTES_REQUIRE_TOOLING"):
            pytest.fail("Ansible is required for the apport unit tasks")
        pytest.skip("Ansible is unavailable")
    systemctl = shutil.which("systemctl")
    assert systemctl is not None, "systemctl is mandatory for the unit state read"
    executable = Path(ansible).resolve().parent / "python"
    assert executable.is_file()
    root = tmp_path / "root"
    # The fake root goes into the disable task's regular expression as a literal.
    assert re.fullmatch(r"[A-Za-z0-9_/.-]+", str(root)), root
    vendor = root / "usr/lib/systemd/system"
    vendor.mkdir(parents=True)
    for target in (
        "multi-user.target",
        "paths.target",
        "sockets.target",
        "timers.target",
    ):
        (vendor / target).write_text(f"[Unit]\nDescription=Harness {target}\n")
    for unit, body in APPORT_UNIT_BODIES.items():
        (vendor / unit).write_text(f"[Unit]\nDescription=Harness {unit}\n{body}")
    assert sorted(APPORT_UNIT_BODIES) == sorted(APPORT_UNITS)
    enable = [unit.rsplit("/", 1)[1] for unit in APPORT_ENABLEMENT_LINKS]
    subprocess.run(
        [systemctl, f"--root={root}", "enable", *enable],
        check=True,
        capture_output=True,
    )
    etc = root / "etc/systemd/system"
    links = sorted(f"/{p.relative_to(root)}" for p in etc.glob("*/apport*"))
    # The image's four enablement links, as systemd makes them.
    assert links == sorted(APPORT_ENABLEMENT_LINKS)

    tasks = _by_name()
    find, disable, mask = (copy.deepcopy(tasks[name]) for name in APPORT_TASKS[:3])
    find["ansible.builtin.find"]["paths"] = str(etc)
    pattern = "'^/etc/systemd/system/[^/]+/'"
    assert disable["loop"].count(pattern) == 1
    disable["loop"] = disable["loop"].replace(pattern, f"'^{etc}/[^/]+/'")
    assert mask["ansible.builtin.file"]["path"] == "/etc/systemd/system/{{ item }}"
    mask["ansible.builtin.file"]["path"] = f"{etc}/{{{{ item }}}}"
    # Not root here: chown to the running user (test_every_apport_unit_is_masked_... pins root).
    mask["ansible.builtin.file"]["owner"] = pwd.getpwuid(os.getuid()).pw_name
    mask["ansible.builtin.file"]["group"] = grp.getgrgid(os.getgid()).gr_name
    playbook = tmp_path / "apport-units.yml"
    ansible_config = tmp_path / "ansible.cfg"
    ansible_config.write_text("[defaults]\n")
    playbook.write_text(
        yaml.safe_dump(
            [
                {
                    "hosts": "localhost",
                    "connection": "local",
                    "gather_facts": False,
                    "vars": {"ansible_python_interpreter": str(executable)},
                    "tasks": [find, disable, mask],
                }
            ]
        )
    )

    def play() -> dict[str, int]:
        result = subprocess.run(
            [ansible, "-i", "localhost,", str(playbook)],
            cwd=tmp_path,
            env={**os.environ, "ANSIBLE_CONFIG": str(ansible_config)},
            text=True,
            capture_output=True,
            timeout=120,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        return _recap(result.stdout)

    def states() -> dict[str, str]:
        units = [
            *APPORT_UNITS,
            "apport-forward@1.service",
            "apport-coredump-hook@1.service",
        ]
        return {
            unit: subprocess.run(
                [systemctl, f"--root={root}", "is-enabled", unit],
                capture_output=True,
                text=True,
            ).stdout.strip()
            for unit in units
        }

    first = play()
    assert first["failed"] == 0 and first["changed"] == 2, first  # disable, mask
    assert set(states().values()) == {"masked"}, states()
    assert not list(etc.glob("*/apport*"))  # no enablement link left
    for unit in APPORT_UNITS:
        assert os.readlink(etc / unit) == "/dev/null", unit
    second = play()
    assert second["failed"] == 0 and second["changed"] == 0, second
    assert set(states().values()) == {"masked"}, states()


def test_real_systemd_parser_accepts_the_reapply_unit_beside_masked_apport(tmp_path):
    systemd_analyze = shutil.which("systemd-analyze")
    assert (
        systemd_analyze is not None
    ), "systemd-analyze is mandatory for unit verification"
    root = tmp_path / "root"
    unit_dir = root / "etc/systemd/system"
    unit_dir.mkdir(parents=True)
    shutil.copy2(REAPPLY_UNIT, unit_dir / REAPPLY_UNIT.name)
    for unit in APPORT_UNITS:
        (unit_dir / unit).symlink_to("/dev/null")
    for target in (
        "sysinit.target",
        "basic.target",
        "shutdown.target",
        "multi-user.target",
    ):
        (unit_dir / target).write_text(f"[Unit]\nDescription=Harness {target}\n")
    sysctl = Path("/usr/lib/systemd/systemd-sysctl")
    assert sysctl.is_file(), "the ExecStart binary is systemd's own"
    destination = root / sysctl.relative_to("/")
    destination.parent.mkdir(parents=True)
    shutil.copy2(sysctl, destination)
    (root / SYSCTL_FILE.lstrip("/")).parent.mkdir(parents=True)
    (root / SYSCTL_FILE.lstrip("/")).write_text(
        "kernel.core_pattern=|/bin/false\nfs.suid_dumpable=0\n"
    )
    result = subprocess.run(
        [systemd_analyze, f"--root={root}", "verify", REAPPLY_UNIT.name],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "apport" not in result.stdout + result.stderr
