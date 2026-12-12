"""Secrets and runtime control state live on tmpfs.

Released custody secrets are refused unless their root is the agent's private guest-memory tmpfs;
the native runtime's control state resolves under /run/chutes-agent/native-runtime, while the
quota-limited workload directories and the log payload stay on scratch.
"""

import asyncio
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from chutes_agent import (
    custody_recipient,
    native_logs,
    native_telemetry,
    runtime_resources,
)
from chutes_guest_common import private_tmpfs
from chutes_guest_common.native_runtime import GIB, compile_runtime_policy, digest

ROOT_LINE = "22 1 0:21 / / rw,relatime shared:1 - ext4 /dev/vda1 rw\n"


def _mountinfo(tmp_path, line):
    path = tmp_path / "mountinfo"
    path.write_text(ROOT_LINE + line)
    return str(path)


def _prepare(monkeypatch, tmp_path, mountinfo_line):
    table = _mountinfo(tmp_path, mountinfo_line)
    monkeypatch.setattr(
        custody_recipient,
        "is_private_tmpfs",
        lambda path: private_tmpfs.is_private_tmpfs(path, mountinfo=table),
    )
    constructed = []

    class Recipient:
        def __init__(self, *args, **kwargs):
            constructed.append((args, kwargs))

        async def release(self, *_args, **_kwargs):
            return b"secret"

    monkeypatch.setattr(custody_recipient, "AttestedCustodyRecipient", Recipient)
    runner = SimpleNamespace(
        config=SimpleNamespace(
            custody_recipient_enabled=True,
            chute_scratch_mount_path="/var/lib/containers",
        )
    )
    launch = {
        "custody": {"code_sha256": "c" * 64},
        "code_sha256": "c" * 64,
        "container_manifest_digest": "sha256:" + "d" * 64,
    }
    return runner, launch, constructed


@pytest.mark.parametrize(
    "line",
    [
        # The secret root on the host-backed scratch disk.
        "90 22 253:0 / /var/lib/containers rw,nosuid,nodev,relatime - ext4 /dev/mapper/chutes-scratch rw\n",
        # /run/chutes-agent on an ext4 disk, or a tmpfs without the private flags.
        "90 22 253:0 / /run/chutes-agent rw,nosuid,nodev,noexec - ext4 /dev/vdb rw\n",
        "90 22 0:55 / /run/chutes-agent rw,nosuid,nodev - tmpfs tmpfs rw\n",
    ],
)
def test_release_is_refused_when_secret_root_is_host_backed(
    monkeypatch, tmp_path, line
):
    runner, launch, constructed = _prepare(monkeypatch, tmp_path, line)
    with pytest.raises(RuntimeError, match="not the private tmpfs"):
        asyncio.run(
            custody_recipient.prepare(
                runner, launch, launch["container_manifest_digest"]
            )
        )
    # Refused before any release: no recipient was ever constructed.
    assert constructed == []


def test_private_tmpfs_root_passes_the_containment_check(monkeypatch, tmp_path):
    runner, launch, _constructed = _prepare(
        monkeypatch,
        tmp_path,
        "90 22 0:55 / /run/chutes-agent rw,nosuid,nodev,noexec - tmpfs tmpfs rw,mode=750\n",
    )
    # Past the tmpfs check the next gate is the launch identity: a mismatch is what refuses.
    launch["custody"]["code_sha256"] = "e" * 64
    with pytest.raises(RuntimeError, match="custody source identity"):
        asyncio.run(
            custody_recipient.prepare(
                runner, launch, launch["container_manifest_digest"]
            )
        )


def test_secret_root_and_container_bind_are_fixed_contracts():
    assert custody_recipient.STATE_ROOT == Path("/run/chutes-agent")
    assert custody_recipient.ROOT == Path("/run/chutes-agent/secrets")
    assert custody_recipient.directory("config-1") == Path(
        "/run/chutes-agent/secrets/config-1"
    )
    source = open(custody_recipient.__file__, encoding="utf-8").read()
    # The SDK-facing contract: the same read-only bind target and environment variable.
    assert '":/run/chutes/secrets:ro"' in source.replace('f"{path}', '"')
    assert "CHUTES_SEALED_SECRETS_DIR=/run/chutes/secrets" in source
    assert "chutes-secrets" not in source and "/var/lib/containers" not in source


def _policy():
    return compile_runtime_policy(
        application_cpu_millis=2000,
        application_memory_bytes=4 * GIB,
        application_disk_bytes=10 * GIB,
        guest_vcpus=4,
        guest_memory_bytes=8 * GIB,
        scratch_capacity_bytes=64 * GIB,
        image_store_bytes=10 * GIB,
        compute_type="cpu",
    )


def _launch():
    value = _policy()
    return {
        "server_id": "server",
        "config_id": "config",
        "enrollment_generation": 1,
        "placement_generation": 1,
        "operation_id": "op",
        "runtime_policy": value,
        "runtime_policy_sha256": digest(value),
    }


def test_runtime_control_state_lives_under_run(monkeypatch, tmp_path):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(
        runtime_resources.os,
        "statvfs",
        lambda *_: SimpleNamespace(
            f_blocks=64 * GIB,
            f_frsize=1,
            f_bavail=60 * GIB,
            f_favail=10000,
            f_files=65536,
        ),
    )
    assert runtime_resources.NATIVE_RUNTIME_STATE_ROOT == Path(
        "/run/chutes-agent/native-runtime"
    )
    resource = runtime_resources.RuntimeResources(
        _launch(), scratch, quota=SimpleNamespace()
    )
    key = hashlib.sha256(
        json.dumps(resource.identity, sort_keys=True).encode()
    ).hexdigest()
    # Control state on guest-memory tmpfs; quota-limited workload/cache/logs on scratch.
    assert resource.state_root == Path("/run/chutes-agent/native-runtime") / key
    assert resource.root == scratch.resolve() / "native-runtime" / key
    collector_resource = SimpleNamespace(
        root=tmp_path / "scratch-root",
        state_root=tmp_path / "state",
        identity={"config_id": "c"},
        policy={"logs": {"segment_bytes": 64, "retained_segments": 5}},
    )
    (tmp_path / "scratch-root" / "logs").mkdir(parents=True)
    (tmp_path / "state").mkdir()
    collector = native_logs.NativeLogCollector(collector_resource, SimpleNamespace())
    assert collector.checkpoint == tmp_path / "state" / "log-checkpoint.json"
    # The log payload (per-sector authenticity, no freshness) stays on scratch.
    assert collector.path == tmp_path / "scratch-root" / "logs" / "raw.log"
    telemetry = native_telemetry.NativeTelemetry(
        collector_resource, None, None, None, None, "podman", "c"
    )
    assert telemetry.checkpoint == tmp_path / "state" / "telemetry-sequence.json"
    # The identity manifest is written into the state root by prepare().
    source = open(runtime_resources.__file__, encoding="utf-8").read()
    assert 'manifest = self.state_root / "identity.json"' in source
    # The runner's managed-image ledger and interrupted-cleanup manifest use the state root.
    from chutes_agent import runner

    runner_source = open(runner.__file__, encoding="utf-8").read()
    assert 'native_runtime_state_root(create=True) / "images.json"' in runner_source
    assert 'native_runtime_state_root() / "images.json"' in runner_source
    assert 'native_runtime_state_root() / key / "identity.json"' in runner_source
    assert '"native-runtime" / "images.json"' not in runner_source
    assert "resource.state_root" in runner_source


def test_prepare_writes_the_manifest_into_the_state_root(monkeypatch, tmp_path):
    scratch, cgroups, state = (
        tmp_path / "scratch",
        tmp_path / "cgroups",
        tmp_path / "state",
    )
    scratch.mkdir()
    cgroups.mkdir()
    (cgroups / "cgroup.controllers").write_text("cpu cpuset memory pids")
    (cgroups / "cpuset.mems.effective").write_text("0")
    monkeypatch.setattr(runtime_resources.os, "cpu_count", lambda: 4)
    monkeypatch.setattr(runtime_resources.os, "chown", lambda *args: None)
    monkeypatch.setattr(runtime_resources, "guest_memory_bytes", lambda: 8 * GIB)
    monkeypatch.setattr(
        runtime_resources.os,
        "statvfs",
        lambda *_: SimpleNamespace(
            f_blocks=64 * GIB,
            f_frsize=1,
            f_bavail=60 * GIB,
            f_favail=10000,
            f_files=65536,
        ),
    )

    class Quota:
        def __init__(self):
            self.limits, self.inode_limits = {}, {}

        def set_limit(self, project, limit, inode_limit):
            self.limits[project] = limit
            self.inode_limits[project] = inode_limit

        def read(self, project):
            return {
                "limit_bytes": self.limits.get(project, 0),
                "used_bytes": 0,
                "inodes": 0,
                "inode_limit": self.inode_limits.get(project, 0),
            }

        def assign(self, directory, project):
            pass

    resource = runtime_resources.RuntimeResources(
        _launch(), scratch, quota=Quota(), cgroup_root=cgroups, state_base=state
    )
    resource.prepare()
    assert (resource.state_root / "identity.json").is_file()
    assert not (resource.root / "identity.json").exists()
    assert {path.name for path in resource.root.iterdir()} == {
        "workload",
        "cache",
        "logs",
    }
    assert (resource.state_root.stat().st_mode & 0o777) == 0o700


@pytest.mark.parametrize("initial", [None, 0o700])
def test_prepare_keeps_the_image_copy_directory_searchable_beside_the_image_store(
    monkeypatch, tmp_path, initial
):
    """Podman's image-copy directory (and TMPDIR) is ``<scratch>/tmp``, outside the
    0700 graph root ``<scratch>/storage``. prepare creates it when absent, assigns it to the
    image-store project with the store and leaves it 0711 whatever mode it had, so a container-root
    placement's runtime can reach Podman's intermediate root mount point inside it.
    """
    scratch, cgroups, state = (
        tmp_path / "scratch",
        tmp_path / "cgroups",
        tmp_path / "state",
    )
    scratch.mkdir()
    if initial is not None:
        (scratch / "tmp").mkdir()
        (scratch / "tmp").chmod(initial)
    cgroups.mkdir()
    (cgroups / "cgroup.controllers").write_text("cpu cpuset memory pids")
    (cgroups / "cpuset.mems.effective").write_text("0")
    monkeypatch.setattr(runtime_resources.os, "cpu_count", lambda: 4)
    monkeypatch.setattr(runtime_resources.os, "chown", lambda *args: None)
    monkeypatch.setattr(runtime_resources, "guest_memory_bytes", lambda: 8 * GIB)
    monkeypatch.setattr(
        runtime_resources.os,
        "statvfs",
        lambda *_: SimpleNamespace(
            f_blocks=64 * GIB,
            f_frsize=1,
            f_bavail=60 * GIB,
            f_favail=10000,
            f_files=65536,
        ),
    )
    assigned = []

    class Quota:
        def __init__(self):
            self.limits, self.inode_limits = {}, {}

        def set_limit(self, project, limit, inode_limit):
            self.limits[project] = limit
            self.inode_limits[project] = inode_limit

        def read(self, project):
            return {
                "limit_bytes": self.limits.get(project, 0),
                "used_bytes": 0,
                "inodes": 0,
                "inode_limit": self.inode_limits.get(project, 0),
            }

        def assign(self, directory, project):
            assigned.append((Path(directory), project, Path(directory).is_dir()))

    resource = runtime_resources.RuntimeResources(
        _launch(), scratch, quota=Quota(), cgroup_root=cgroups, state_base=state
    )
    resource.prepare()
    root = scratch.resolve()
    staging = runtime_resources.image_copy_directory(root)
    assert staging == root / "tmp"
    assert staging.is_dir() and (staging.stat().st_mode & 0o777) == 0o711
    assert ((root / "storage").stat().st_mode & 0o777) == 0o700
    assert not (root / "storage" / "tmp").exists()
    assert (root / "storage", 100, True) in assigned
    assert (staging, 100, True) in assigned
