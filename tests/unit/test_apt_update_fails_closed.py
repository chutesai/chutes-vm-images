"""A failed apt index update stops the build: no install runs from stale or partial package lists.

On 2026-12-09 snapshot.ubuntu.com answered 5xx for hours; virt-customize ``--install`` (whose script runs
``apt-get update`` and then the install whatever the update returned) chose resolute's older
``linux-image-generic`` after the -updates fetch failed. These cases keep every index update in the guest
image recipe fail-closed: no ``--install``/``--update`` in a virt-customize call, every ``apt-get update``
or ``apt update`` in a command runs with ``APT::Update::Error-Mode=any`` (by default a transient fetch error
is only a warning with exit status 0) and gates what follows. The Ansible apt tasks with ``update_cache`` need
no option: python-apt's ``Cache.update()`` raises on any failed index item, transient or not.
"""

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
ROLES = ROOT / "ansible/guest/roles"


def _task_files():
    yield from sorted(ROLES.glob("*/tasks/*.yml"))


def _tasks(node):
    """Every task dict, depth first, in file order (blocks and their rescue/always included)."""
    if isinstance(node, list):
        for item in node:
            yield from _tasks(item)
    elif isinstance(node, dict):
        yield node
        for key in ("block", "rescue", "always"):
            if key in node:
                yield from _tasks(node[key])


def _commands(task):
    """The command text of a command/shell task (free form or argv), else ''."""
    for module in ("ansible.builtin.command", "ansible.builtin.shell", "command", "shell"):
        if module in task:
            value = task[module]
            if isinstance(value, dict):
                return " ".join(value.get("argv", [])) or value.get("cmd", "")
            return value
    return ""


def _load(path):
    return yaml.safe_load(path.read_text()) or []


def test_no_virt_customize_call_installs_or_updates_packages():
    for path in _task_files():
        for task in _tasks(_load(path)):
            text = _commands(task)
            if "virt-customize" not in text:
                continue
            assert not re.search(r"(^|\s)--(install|update)(\s|$)", text), (path, task["name"])


def test_every_apt_update_in_a_command_fails_on_any_fetch_error():
    seen = 0
    for path in _task_files():
        for task in _tasks(_load(path)):
            for match in re.finditer(r"\bapt(?:-get)?(?:[ \t]+(?!update\b)\S+)*[ \t]+update\b", _commands(task)):
                seen += 1
                assert "-o APT::Update::Error-Mode=any" in match.group(0), (path, task["name"])
    # run-vm's two offline-install updates, the common role's cache update and the dm-verity chroot's
    assert seen == 4


def test_the_offline_installs_follow_a_checked_update():
    tasks = list(_tasks(_load(ROLES / "run-vm/tasks/main.yml")))
    plain = next(t for t in tasks if t.get("name") == "Install kernel and boot packages offline")
    text = plain["ansible.builtin.command"]
    update = text.index("-o APT::Update::Error-Mode=any update'")
    install = text.index("install linux-image-generic shim-signed grub-efi-amd64-signed grub-efi-amd64-bin'")
    assert update < install
    # virt-customize --install's own command line, unchanged for the install
    assert "'DEBIAN_FRONTEND=noninteractive apt-get -q -y -o Dpkg::Options::=--force-confnew install " in text

    cached = next(
        t for t in tasks
        if t.get("name") == "Install kernel and boot packages offline, seeded from the checked package cache"
    )
    argv = cached["ansible.builtin.command"]["argv"]
    updates = [i for i, a in enumerate(argv) if re.search(r"\bapt-get\b.*\bupdate$", a)]
    installs = [i for i, a in enumerate(argv) if " install linux-image-generic " in a]
    assert len(updates) == 1 and len(installs) == 1 and updates[0] < installs[0]
    assert argv[installs[0] - 1] == "--run-command"


def test_the_chroot_install_runs_only_after_a_checked_update():
    tasks = list(_tasks(_load(ROLES / "dm-verity/tasks/main.yml")))
    task = next(t for t in tasks if t.get("name") == "Install verity + overlayroot packages in the chroot")
    assert '"apt-get -o APT::Update::Error-Mode=any update && apt-get install -y ' in task["ansible.builtin.command"]


def test_the_common_role_cache_update_fails_on_any_fetch_error():
    tasks = list(_tasks(_load(ROLES / "common/tasks/system.yml")))
    task = next(t for t in tasks if t.get("name") == "Clean and update apt cache")
    # the shell's status is its last command's: the update
    assert task["ansible.builtin.shell"].splitlines() == ["apt clean", "apt -o APT::Update::Error-Mode=any update"]


def test_the_owner_vm_seed_bootstrap_passes_no_apt_option_into_the_seed():
    """mmdebstrap fails its own index update on any error (apt-get update --error-on=any) and writes every
    --aptopt into the seed's /etc/apt/apt.conf.d/99mmdebstrap, so the error mode is not passed there."""
    tasks = list(_tasks(_load(ROLES / "owner-vm-seed/tasks/main.yml")))
    task = next(t for t in tasks if str(t.get("name", "")).startswith("Bootstrap the seed root"))
    aptopts = [a for a in task["ansible.builtin.command"]["argv"] if a.startswith("--aptopt")]
    assert aptopts == ['--aptopt=Acquire::Check-Valid-Until "false"']
