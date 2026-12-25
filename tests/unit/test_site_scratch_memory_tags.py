"""The vms.chutes.ai site's container and GPU classes keep their scratch's integrity tags in guest
memory.

With ``scratch_memory_tags`` the dm-verity role installs a drop-in of ``chutes-scratch.service``
that sets ``CHUTES_SCRATCH_TAGS=memory``: ``chutes-scratch-setup`` then runs
``chutes_guest_common.ephemeral_volume --in-memory-tags`` (dm-integrity with its tags on a
memfd-backed loop device, LUKS2 above it), so a block the host replays, moves or never had written
reads as an I/O error within the boot. The storage classes run no container and keep their scratch
as it was.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
GUEST = REPO / "ansible/guest"
SITE_CONTAINER = (
    "cpu-vms",
    "snp-vms",
    "snp-siena-vms",
    "snp-turin-vms",
    "tdx-gcp-vms",
    "snp-gcp-vms",
)
SITE_GPU = ("tdx-vms-gpu", "snp-vms-gpu")
SITE_STORAGE = (
    "storage-vms",
    "storage-snp-vms",
    "storage-snp-siena-vms",
    "storage-snp-turin-vms",
)
DROP_IN = GUEST / "roles/dm-verity/files/50-scratch-memory-tags.conf"
DROP_IN_DEST = "/etc/systemd/system/chutes-scratch.service.d/50-scratch-memory-tags.conf"


def _inventory_vars(name: str) -> dict:
    document = yaml.safe_load((GUEST / f"inventory.{name}.yml").read_text("utf-8"))
    return document["all"]["vars"]


@pytest.mark.parametrize("name", SITE_CONTAINER + SITE_GPU)
def test_the_site_classes_that_run_workloads_keep_scratch_tags_in_guest_memory(name):
    assert _inventory_vars(name)["scratch_memory_tags"] is True


def test_no_other_inventory_sets_scratch_memory_tags():
    for path in sorted(GUEST.glob("inventory.*.yml")):
        name = path.name[len("inventory.") : -len(".yml")]
        if name not in SITE_CONTAINER + SITE_GPU:
            assert "scratch_memory_tags" not in _inventory_vars(name), name
    assert set(SITE_STORAGE) <= {
        p.name[len("inventory.") : -len(".yml")] for p in GUEST.glob("inventory.*.yml")
    }


def _entries(text: str) -> list:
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
    script = (GUEST / "roles/dm-verity/files/chutes-scratch-setup").read_text("utf-8")
    assert '    memory)\n        TAGS_FLAG="--in-memory-tags"' in script
    assert "--mapper chutes-scratch $TAGS_FLAG" in script


def _tasks(path: Path) -> list:
    tasks = []

    def walk(items):
        for item in items or []:
            tasks.append(item)
            for key in ("block", "rescue", "always"):
                walk(item.get(key))

    walk(yaml.safe_load(path.read_text("utf-8")))
    return tasks


def test_the_dm_verity_role_installs_the_drop_in_only_with_scratch_memory_tags():
    role = GUEST / "roles/dm-verity"
    defaults = yaml.safe_load((role / "defaults/main.yml").read_text("utf-8"))
    assert defaults["scratch_memory_tags"] is False
    tasks = _tasks(role / "tasks/main.yml")
    (directory,) = [
        t
        for t in tasks
        if t.get("name") == "Create the chutes-scratch drop-in directory for in-memory integrity tags"
    ]
    (copy,) = [t for t in tasks if t.get("name") == "Keep the scratch's integrity tags in guest memory"]
    when = [
        "not (chutes_byovm | default(false) | bool)",
        "scratch_memory_tags | bool",
    ]
    assert directory["when"] == copy["when"] == when
    assert directory["ansible.builtin.file"]["path"] == (
        "{{ verity_root_mount }}/etc/systemd/system/chutes-scratch.service.d"
    )
    module = copy["ansible.builtin.copy"]
    assert module["src"] == DROP_IN.name
    assert module["dest"] == "{{ verity_root_mount }}" + DROP_IN_DEST
    assert (module["owner"], module["group"], module["mode"]) == ("root", "root", "0644")
    # After the unit itself is installed and enabled.
    names = [t.get("name") for t in tasks]
    assert names.index("Enable chutes-scratch.service in the chroot") < names.index(
        "Keep the scratch's integrity tags in guest memory"
    )


def test_the_tag_store_is_one_128th_of_the_scratch_plus_a_mebibyte():
    """The guest memory the tags can take (``ephemeral_volume.tag_store_bytes``), the figures the
    release record gives per shape: the bare-metal default disk (40 GiB) and the GCP partition
    (64 GiB)."""
    from chutes_guest_common.ephemeral_volume import tag_store_bytes

    mib, gib = 1024**2, 1024**3
    assert tag_store_bytes(40 * gib) == 321 * mib
    assert tag_store_bytes(64 * gib) == 513 * mib
    for name in ("tdx-gcp-vms", "snp-gcp-vms"):
        assert _inventory_vars(name)["verity_scratch_part_mb"] == 65536


def test_the_tags_of_every_gpu_shape_fit_beside_its_workload():
    """The tags of a full scratch take guest memory outside the workload's own limit: 16 GiB of the
    368 GiB the 8-GPU H200 shape leaves."""
    from chutes_guest_common.ephemeral_volume import tag_store_bytes

    contract = json.loads(
        (REPO / "host-tools/scripts/chutes/guest/gpu-platform-launch-profiles.json").read_text("utf-8")
    )
    shapes = [shape for profile in contract["profiles"] for shape in profile.get("shapes") or []]
    assert shapes
    for shape in shapes:
        tags = tag_store_bytes(shape["scratch_gb"] * 1024**3)
        beside = shape["memory_mib"] * 1024**2 - shape["application_memory_bytes"]
        assert tags * 4 <= beside, shape
        if shape["gpu_count"] == 8:
            assert (tags // 1024**3, beside // 1024**3) == (16, 368)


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
    shutil.copy(GUEST / "roles/dm-verity/files/chutes-scratch.service", units / "chutes-scratch.service")
    shutil.copy(DROP_IN, root / DROP_IN_DEST.lstrip("/"))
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
        ["systemctl", f"--root={root}", "cat", "chutes-scratch.service"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if shown.returncode == 0:
        assert "CHUTES_SCRATCH_TAGS=memory" in shown.stdout
