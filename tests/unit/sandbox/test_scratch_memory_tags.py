"""The sandbox class's scratch keeps its integrity tags in guest memory.

The sandbox-node role installs a drop-in of the dm-verity role's ``chutes-scratch.service`` that
sets ``CHUTES_SCRATCH_TAGS=memory`` (``chutes-scratch-setup`` then runs
``chutes_guest_common.ephemeral_volume --in-memory-tags``) and closes the tags mapping on stop. Every
other image class keeps the unit as it is.
"""

from __future__ import annotations

import configparser
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[3]
ROLE = REPO / "ansible/guest/roles/sandbox-node"
DROP_IN = ROLE / "files/50-sandbox-scratch-memory-tags.conf"
DEST = "/etc/systemd/system/chutes-scratch.service.d/50-sandbox-memory-tags.conf"
UNIT = REPO / "ansible/guest/roles/dm-verity/files/chutes-scratch.service"
SCRIPT = REPO / "ansible/guest/roles/dm-verity/files/chutes-scratch-setup"


def _tasks():
    return yaml.safe_load((ROLE / "tasks/main.yml").read_text("utf-8"))


def _entries(text: str) -> list:
    """``(section, key, value)`` for every non-comment line, in order (repeats kept)."""
    entries, section = [], None
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("["):
            section = line
            continue
        key, _, value = line.partition("=")
        entries.append((section, key, value))
    return entries


def test_the_drop_in_sets_memory_tags_and_closes_the_tags_mapping_only():
    assert _entries(DROP_IN.read_text("utf-8")) == [
        ("[Service]", "Environment", "CHUTES_SCRATCH_TAGS=memory"),
        (
            "[Service]",
            "ExecStop",
            "/bin/sh -c 'integritysetup close chutes-scratch-tags 2>/dev/null || true'",
        ),
    ]


def test_the_names_agree_with_the_script_and_the_helper():
    from chutes_guest_common import ephemeral_volume

    script = SCRIPT.read_text("utf-8")
    assert "--mapper chutes-scratch $TAGS_FLAG" in script
    assert '    memory)\n        TAGS_FLAG="--in-memory-tags"' in script
    assert f"chutes-scratch{ephemeral_volume.TAGS_SUFFIX}" == "chutes-scratch-tags"
    # the base unit closes the crypt mapping first; the drop-in's ExecStop runs after it
    base = _entries(UNIT.read_text("utf-8"))
    (stop,) = [value for _s, key, value in base if key == "ExecStop"]
    assert "cryptsetup close chutes-scratch" in stop


def test_the_role_installs_the_drop_in_into_its_own_directory():
    tasks = _tasks()
    directories = next(
        t
        for t in tasks
        if t["name"] == "Create the sandbox install and configuration directories"
    )
    assert "/etc/systemd/system/chutes-scratch.service.d" in directories["loop"]
    install = next(
        t for t in tasks if t["name"].startswith("Install the sandbox units")
    )
    assert {"src": DROP_IN.name, "dest": DEST} in install["loop"]
    copy = install["ansible.builtin.copy"]
    assert (copy["owner"], copy["group"], copy["mode"]) == ("root", "root", "0644")


def test_no_other_role_sets_the_tags_mode():
    """The sandbox class opts in with its own drop-in; every other role leaves the variable unset
    but for the dm-verity role's drop-in, installed only with scratch_memory_tags (the site
    container classes, tests/unit/test_site_scratch_memory_tags.py), so the sandbox class's
    inventories, which do not set it, get only their own."""
    site_drop_in = REPO / "ansible/guest/roles/dm-verity/files/50-scratch-memory-tags.conf"
    for path in sorted((REPO / "ansible/guest/roles").rglob("*")):
        if not path.is_file() or ROLE in path.parents or path == site_drop_in:
            continue
        try:
            text = path.read_text("utf-8")
        except UnicodeDecodeError:
            continue
        if path == SCRIPT:
            continue
        assert "CHUTES_SCRATCH_TAGS" not in text, path.relative_to(REPO)


def test_systemd_reads_the_unit_with_the_drop_in(tmp_path):
    analyze = shutil.which("systemd-analyze")
    if analyze is None:
        pytest.skip("not run: systemd-analyze is absent")
    host_units = Path("/usr/lib/systemd/system")
    if not (host_units / "sysinit.target").exists():
        pytest.skip("not run: the host has no systemd unit tree to verify against")
    root = tmp_path / "root"
    shutil.copytree(host_units, root / "usr/lib/systemd/system", symlinks=True)
    units = root / "etc/systemd/system"
    (units / "chutes-scratch.service.d").mkdir(parents=True)
    shutil.copy(UNIT, units / "chutes-scratch.service")
    shutil.copy(DROP_IN, units / "chutes-scratch.service.d" / Path(DEST).name)
    for tool in ("usr/local/sbin/chutes-scratch-setup", "bin/sh"):
        path = root / tool
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#!/bin/sh\n")
        path.chmod(0o755)
    result = subprocess.run(
        [analyze, "verify", f"--root={root}", "chutes-scratch.service"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    shown = subprocess.run(
        [
            "systemctl",
            f"--root={root}",
            "cat",
            "chutes-scratch.service",
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if shown.returncode == 0:
        assert "CHUTES_SCRATCH_TAGS=memory" in shown.stdout
    parser = configparser.ConfigParser(strict=False, interpolation=None)
    parser.read_string(DROP_IN.read_text("utf-8"))
    assert parser.sections() == ["Service"]
