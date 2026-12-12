"""The build's lower-layer probe (``src/chutes-sandbox/tools/build_lower_layers.py``), the image's
expected mode from its own podman, read as a member's claim reads it. Commands run through a fake
runner (mounts are recorded, an unmount empties its mount point); the real behaviour is the image
cycle's build. Function-based tests.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import build_lower_layers as tool
import pytest
from chutes_sandbox import image_store
from chutes_sandbox.host import Host
from chutes_sandboxd.podman import PODMAN, PODMAN_ENV

REPO = Path(__file__).resolve().parents[3]
SCRATCH_SETUP = REPO / "ansible/guest/roles/dm-verity/files/chutes-scratch-setup"
ROLE_TASKS = REPO / "ansible/guest/roles/sandbox-node/tasks/main.yml"
ROLE_DEFAULTS = REPO / "ansible/guest/roles/sandbox-node/defaults/main.yml"
PLAYBOOK = REPO / "ansible/guest/playbooks/cpu-tee-vm.yml"


def _info(shifting="true") -> bytes:
    status = {"Backing Filesystem": "extfs", "Native Overlay Diff": "true"}
    if shifting is not None:
        status["Supports shifting"] = shifting
    return json.dumps(
        {
            "host": {"kernel": "7.0.0-30-generic"},
            "store": {"graphDriverName": "overlay", "graphStatus": status},
            "version": {"Version": "5.7.0"},
        }
    ).encode()


class Runner:
    """The tool's commands, recorded; ``fail`` maps a command's first words to an rc."""

    def __init__(self, shifting="true", *, info=None, fail=None):
        self.calls: list[tuple[list[str], dict]] = []
        self.info = _info(shifting) if info is None else info
        self.fail = dict(fail or {})

    def __call__(self, argv, env, timeout):
        argv = list(argv)
        self.calls.append((argv, dict(env)))
        for prefix, rc in self.fail.items():
            if " ".join(argv).startswith(prefix):
                return tool.Result(rc, b"", f"{prefix} refused (test)".encode())
        if argv[0] == PODMAN:
            return tool.Result(0, self.info, b"")
        if argv[0] == "umount":
            point = Path(argv[1])
            for child in point.iterdir():
                if child.is_dir():
                    shutil.rmtree(child)
                else:
                    child.unlink()
        return tool.Result(0, b"", b"")

    def words(self) -> list[str]:
        return [" ".join(argv[:2]) for argv, _env in self.calls]


@pytest.mark.parametrize(
    "shifting,mode",
    [
        ("true", image_store.IDMAPPED_SHARED),
        ("false", image_store.PER_SLOT_COPY),
        (None, image_store.PER_SLOT_COPY),
    ],
)
def test_the_probe_reads_the_claims_podman_info_on_a_scratch_made_as_the_members(
    tmp_path, shifting, mode
):
    work = tmp_path / "probe"
    run = Runner(shifting)
    record = tool.measure(run, work)
    assert record == {
        "schema": image_store.BUILD_RECORD_SCHEMA,
        "mode": mode,
        "supports_shifting": shifting or "",
        "podman_version": "5.7.0",
        "kernel_release": "7.0.0-30-generic",
    }
    argvs = [argv for argv, _env in run.calls]
    assert argvs[0] == [
        "mount",
        "-t",
        "tmpfs",
        "-o",
        "mode=0700,size=512m",
        "tmpfs",
        str(work),
    ]
    # the root is read-only for the probe's namespace before anything else is made
    assert argvs[1] == ["mount", "-o", "remount,bind,ro", "/"]
    assert argvs[2] == [*tool.SCRATCH_MKFS, str(work / "scratch.img")]
    assert argvs[3] == [
        "mount",
        "-o",
        "loop,nosuid,nodev,prjquota",
        str(work / "scratch.img"),
        str(work / "containers"),
    ]
    store = work / "containers" / "member-images"
    assert argvs[4] == [
        PODMAN,
        f"--root={store / 'root'}",
        f"--runroot={work / 'run' / 'member-images' / 'runroot'}",
        f"--tmpdir={work / 'run' / 'member-images' / 'tmp'}",
        "--storage-driver=overlay",
        "--cgroup-manager=cgroupfs",
        f"--network-config-dir={work / 'run' / 'networks'}",
        "info",
        "--format",
        "json",
    ]
    assert run.calls[4][1] == PODMAN_ENV
    # the tool's own commands run with podman's search path, never an inherited environment
    assert all(env == tool.COMMAND_ENV for argv, env in run.calls if argv[0] != PODMAN)
    assert "/usr/sbin" in tool.COMMAND_ENV["PATH"].split(":")
    assert argvs[5:] == [["umount", str(work / "containers")], ["umount", str(work)]]
    assert not work.exists()


def test_the_probes_podman_is_the_claims_store_podman_re_rooted(tmp_path):
    """The claim's ``Host.member_store_podman`` and the probe give podman the same flags over
    their own roots (the store's root on the scratch, its runroot and tmpdir on /run).
    """
    work = tmp_path / "probe"
    claim = Host().member_store_podman(image_store.LOWER_LAYERS_PROBE_KEY)
    claimed = claim.argv("info", "--format", "json")
    probe = tool.podman_info_argv(work)

    def shape(argv, root, run):
        return [
            item.replace(str(root), "<scratch>").replace(str(run), "<run>")
            for item in argv
        ]

    # the network configuration directory is the probe's own (its root is read-only)
    network = f"--network-config-dir={work / 'run' / 'networks'}"
    assert network in probe
    probe = [item for item in probe if item != network]
    assert shape(claimed, "/var/lib/containers", "/run/chutes-sandbox") == shape(
        probe, work / "containers", work / "run"
    )


def test_the_probes_scratch_is_formatted_and_mounted_as_the_members():
    """``chutes-scratch-setup``'s mkfs.ext4 options and its mount's quota and node options."""
    text = SCRATCH_SETUP.read_text()
    mkfs = re.search(r"mkfs\.ext4 (-q -F -O \S+ -E \S+) /dev/mapper", text)
    assert mkfs is not None
    assert list(tool.SCRATCH_MKFS) == ["mkfs.ext4", *mkfs.group(1).split()]
    mount = re.search(
        r"mount -o (\S+) /dev/mapper/chutes-scratch /var/lib/containers", text
    )
    assert mount is not None
    member = set(mount.group(1).split(","))
    probe = set(tool.SCRATCH_MOUNT_OPTIONS.split(","))
    assert {"nosuid", "nodev", "prjquota"} <= member
    assert probe - {"loop"} <= member and {"nosuid", "nodev", "prjquota"} <= probe


@pytest.mark.parametrize(
    "fail,info,message,mounted",
    [
        ({PODMAN: 125}, None, "podman info failed", 2),
        ({}, b"store: overlay", "podman info's answer", 2),
        (
            {},
            json.dumps(
                {"store": {"graphStatus": {"Supports shifting": "true"}}}
            ).encode(),
            "podman info's answer",
            2,
        ),
        ({"mkfs.ext4": 1}, None, "mkfs.ext4", 1),
        ({"mount -o remount": 32}, None, "read-only root", 1),
    ],
)
def test_a_failed_probe_fails_the_build_and_undoes_every_mount(
    tmp_path, fail, info, message, mounted
):
    work = tmp_path / "probe"
    run = Runner(info=info, fail=fail)
    with pytest.raises(tool.ProbeFailed, match=message):
        tool.measure(run, work)
    unmounted = [argv for argv, _env in run.calls if argv[0] == "umount"]
    expected = [["umount", str(work / "containers")], ["umount", str(work)]]
    assert unmounted == expected[-mounted:]
    assert not work.exists()


def test_a_probe_whose_work_directory_exists_makes_nothing(tmp_path):
    work = tmp_path / "probe"
    work.mkdir()
    run = Runner()
    with pytest.raises(FileExistsError):
        tool.measure(run, work)
    assert run.calls == []


def test_the_tool_runs_only_as_root_in_a_namespace_of_its_own_and_writes_its_record(
    tmp_path, monkeypatch
):
    out = tmp_path / "record.json"
    run = Runner()
    monkeypatch.setattr(tool, "WORK", tmp_path / "probe")
    monkeypatch.setattr(tool.os, "geteuid", lambda: 1000)
    assert tool.main(["--out", str(out)], run=run) == 2
    monkeypatch.setattr(tool.os, "geteuid", lambda: 0)
    monkeypatch.setattr(tool, "in_private_mount_namespace", lambda: False)
    assert tool.main(["--out", str(out)], run=run) == 2
    assert run.calls == [] and not out.exists()
    monkeypatch.setattr(tool, "in_private_mount_namespace", lambda: True)
    assert tool.main(["--out", str(out)], run=run) == 0
    assert not (tmp_path / "probe").exists()
    record = json.loads(out.read_bytes())
    assert out.read_bytes() == tool.canonical(record)
    assert image_store.check_build_record(record) == record
    assert record["mode"] == image_store.IDMAPPED_SHARED
    failing = Runner(fail={PODMAN: 125})
    out.unlink()
    assert tool.main(["--out", str(out)], run=failing) == 1
    assert not out.exists()


def test_the_role_measures_after_the_containers_configuration_and_keeps_the_record():
    """roles/sandbox-node: the probe is copied to /run, run under ``unshare --mount`` with the
    sandbox packages' environment, its record fetched to the build host beside the image, and
    both removed from the VM; the provenance step of a sandbox build passes that record.
    """
    tasks = ROLE_TASKS.read_text()
    defaults = ROLE_DEFAULTS.read_text()
    containers = tasks.index("dest: containers.conf")
    probe = tasks.index(
        "- name: Measure the image's lower-layer mode with its own podman"
    )
    assert containers < probe
    block = tasks[
        probe : tasks.index("- name: Remove the build host's staging directory")
    ]
    for item in (
        "- unshare",
        "- --mount",
        "- --propagation",
        "- private",
        "- PYTHONPATH={{ sandbox_install_root }}",
        "- PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        '- "{{ sandbox_python }}"',
        "- -B",
        '- "{{ sandbox_lower_layers_probe }}"',
        "ansible.builtin.fetch:",
        'dest: "{{ sandbox_lower_layers_record }}"',
        "state: absent",
    ):
        assert item in block, item
    assert "sandbox_lower_layers_probe: /run/" in defaults
    assert "sandbox_lower_layers_remote: /run/" in defaults
    assert ".sandbox-lower-layers.json" in defaults
    playbook = PLAYBOOK.read_text()
    assert (
        "'--sandbox-lower-layers', reproduction_base ~ '.sandbox-lower-layers.json'"
        in (playbook)
    )
