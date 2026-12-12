"""xfsprogs' weekly xfs_scrub_all.timer (Sunday 03:10) never runs in a build guest.

A build that crossed the timer's slot left ``var/lib/xfsprogs/xfs_scrub_all_media.stamp`` in the
image, so two builds of one commit differed. run-vm masks the timer and its service before the
build guest's first boot, and the seal refuses an image that still carries the stamp.
"""

from pathlib import Path

import yaml

GUEST = Path(__file__).resolve().parents[2] / "ansible/guest"


def _first_boot_command() -> str:
    tasks = yaml.safe_load((GUEST / "roles/run-vm/tasks/main.yml").read_text())
    found = []

    def walk(items):
        for task in items:
            if not isinstance(task, dict):
                continue
            if task.get("name") == "Expand rootfs partition":
                found.append(task["ansible.builtin.command"])
            for key in ("block", "rescue", "always"):
                walk(task.get(key) or [])

    walk(tasks)
    assert len(found) == 1
    return found[0]


def test_run_vm_masks_xfs_scrub_all_before_the_first_boot():
    command = _first_boot_command()
    assert (
        "--run-command 'systemctl mask xfs_scrub_all.timer xfs_scrub_all.service'"
        in command
    )
    # The masks are part of the offline customization, before the build guest boots.
    assert command.lstrip().startswith("virt-customize ")


def test_the_seal_refuses_an_xfs_scrub_media_stamp():
    text = (GUEST / "roles/dm-verity/tasks/main.yml").read_text()
    assert 'test ! -e "$root/var/lib/xfsprogs/xfs_scrub_all_media.stamp"' in text
