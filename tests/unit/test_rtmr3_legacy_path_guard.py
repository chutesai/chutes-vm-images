"""No build carries the mutable-root initramfs RTMR3 class.

The ``rtmr3-measure`` role refuses every build whose ``rtmr3_runtime_service`` is not true, the
initramfs extender and its installers are absent, and no dev-only variable reopens the class.
"""

from pathlib import Path

import yaml  # type: ignore[import-untyped]

REPO = Path(__file__).resolve().parents[2]
GUEST = REPO / "ansible/guest"
ROLE = GUEST / "roles/rtmr3-measure"
TASKS = ROLE / "tasks/main.yml"
CPU_PLAYBOOK = GUEST / "playbooks/cpu-tee-vm.yml"
ASSERT_NAME = "Refuse the mutable-root initramfs RTMR3 class"
ASSERT_CONDITION = "rtmr3_runtime_service | default(false) | bool"
ASSERT_MESSAGE = (
    "the mutable-root initramfs RTMR3 class is not supported; a TDX debug build sets "
    "force_dm_verity"
)


def _tasks() -> list[dict]:
    return yaml.safe_load(TASKS.read_text())


def test_the_first_task_refuses_the_mutable_root_class():
    first = _tasks()[0]
    assert first == {
        "name": ASSERT_NAME,
        "ansible.builtin.assert": {
            "that": [ASSERT_CONDITION],
            "fail_msg": ASSERT_MESSAGE,
        },
    }
    assert "when" not in first  # it guards every build


def test_no_initramfs_file_or_task_exists():
    assert not (ROLE / "files/initramfs").exists()
    for task in _tasks():
        module = next(
            (value for key, value in task.items() if key.startswith("ansible.")), {}
        )
        source = module.get("src", "") if isinstance(module, dict) else ""
        assert not str(source).startswith("initramfs/"), task["name"]
        when = task.get("when", "")
        conditions = when if isinstance(when, list) else [when]
        assert not any(
            "not (rtmr3_runtime_service" in str(condition) for condition in conditions
        ), task["name"]
    for task in _tasks():
        files = task.get("ansible.builtin.file") or {}
        if isinstance(files, dict) and files.get("state") == "absent":
            targets = [files.get("path", ""), *(task.get("loop") or [])]
            assert not any(
                "rtmr3-extend" in str(target) or "30-require-rtmr3" in str(target)
                for target in targets
            ), task["name"]
        unit = task.get("ansible.builtin.systemd") or {}
        if isinstance(unit, dict) and unit.get("name") == "rtmr3-extend.service":
            assert unit.get("enabled") is True, task["name"]
    text = TASKS.read_text()
    assert "/etc/initramfs-tools/hooks/rtmr3-measure" not in text
    assert "/etc/initramfs-tools/scripts/init-bottom/rtmr3-measure" not in text


def test_no_compute_rtmr3_play_role_or_script_exists():
    plays = yaml.safe_load(CPU_PLAYBOOK.read_text())
    for play in plays:
        assert play.get("name") != "Compute expected RTMR3 from final image"
        assert "compute-rtmr3" not in (play.get("tags") or [])
        for task in play.get("tasks") or []:
            include = task.get("ansible.builtin.include_role") or {}
            assert include.get("name") != "compute-rtmr3"
    assert "compute-rtmr3" not in CPU_PLAYBOOK.read_text()
    assert not (GUEST / "roles/compute-rtmr3").exists()
    assert not (REPO / "guest-tools/scripts/compute-rtmr3.sh").exists()


def test_the_cpu_playbook_derives_the_assert_input():
    """A TDX debug build without force_dm_verity computes false and stops at the role."""
    plays = yaml.safe_load(CPU_PLAYBOOK.read_text())
    includes = [
        task
        for play in plays
        for task in play.get("tasks") or []
        if (task.get("ansible.builtin.include_role") or {}).get("name")
        == "rtmr3-measure"
    ]
    assert len(includes) == 1
    expression = " ".join(includes[0]["vars"]["rtmr3_runtime_service"].split())
    assert expression == (
        "{{ (not (debug_build | default(false) | bool)) "
        "or (force_dm_verity | default(false) | bool) }}"
    )


def test_no_file_under_ansible_guest_reopens_the_class():
    for path in GUEST.rglob("*"):
        if path.is_file():
            text = path.read_text(encoding="utf-8", errors="replace")
            assert "rtmr3_allow_legacy_mutable_root" not in text, path
