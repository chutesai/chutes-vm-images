"""A root container with GPUs: NVIDIA's CDI hooks can read the container's OCI spec while it starts
(``WorkloadIdentity.cdi_hook_access``), and nothing else changes.

The hooks run as the container's root, which podman's own directories refuse. The same start with real
podman, runc and hooks: ``tests/host/test_container_root_cdi_hooks_real.py``.
"""

import inspect
import json
import os
import stat
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from chutes_agent import native_logs, runner, workload_identity
from chutes_agent.runner import ChuteRunner
from chutes_agent.workload_identity import WorkloadIdentity

BASE = 3 << 20
CONTAINER = "ab" * 32
CLOSED = ["0o700"] * 5
OPEN = ["0o710"] * 5
LAUNCH = {
    "server_id": "server",
    "config_id": "cfg",
    "enrollment_generation": 1,
    "placement_generation": 1,
    "operation_id": "operation",
    "ssh_enabled": False,
    "ref_str": "app:chute",
    "validator_ss58": "validator",
}


@pytest.fixture
def storage(monkeypatch, tmp_path):
    """podman's directories of one created container, 0700 up to and with the graph root's parent, owned by
    the test's user as the guest's root; ``chown`` calls are recorded, not made. pytest keeps the
    directories above at 0700 too, so they are opened with the others."""
    monkeypatch.setattr(workload_identity, "GUEST_ROOT", os.getuid())
    groups = []
    monkeypatch.setattr(
        workload_identity.os, "chown", lambda path, uid, gid: groups.append((path.name, uid, gid))
    )
    userdata = tmp_path / "containers" / "storage" / "overlay-containers" / CONTAINER / "userdata"
    userdata.mkdir(parents=True)
    for path in tree(userdata):
        path.chmod(0o700)
    return userdata, groups


def tree(userdata):
    return (userdata, *userdata.parents[:4])


def modes(userdata):
    return [oct(stat.S_IMODE(path.stat().st_mode)) for path in tree(userdata)]


def every_mode(userdata):
    return {path: stat.S_IMODE(path.stat().st_mode) for path in (userdata, *userdata.parents)}


def root():
    return WorkloadIdentity(container_root=True, id_base=BASE)


def row(userdata):
    return {"Id": CONTAINER, "StaticDir": str(userdata)}


def test_only_the_containers_group_may_search_the_way_to_the_spec_while_it_starts(storage):
    userdata, groups = storage
    before = every_mode(userdata)
    closed = [path for path in before if not before[path] & stat.S_IXOTH]
    assert set(tree(userdata)) <= set(closed)
    with root().cdi_hook_access(row(userdata)):
        # Search only, no reading (listing) and no writing, and nothing for anybody else.
        assert modes(userdata) == OPEN
        assert sorted(groups) == sorted((path.name, -1, BASE) for path in closed)
        during = every_mode(userdata)
        assert all(during[path] == before[path] | stat.S_IXGRP for path in closed)
        assert all(during[path] == before[path] for path in before if path not in closed)
    assert every_mode(userdata) == before
    assert groups[len(closed) :] == [(path.name, -1, path.stat().st_gid) for path in closed]


def test_a_directory_that_is_open_already_is_left_alone(storage, monkeypatch):
    userdata, groups = storage
    for path in userdata.parents[1:]:
        if path.stat().st_uid == os.getuid():
            path.chmod(0o755)
    changed = []
    real = type(userdata).chmod
    monkeypatch.setattr(
        type(userdata), "chmod", lambda path, mode: (changed.append(path), real(path, mode))[1]
    )
    with root().cdi_hook_access(row(userdata)):
        pass
    assert set(changed) == {userdata, userdata.parent}
    assert {name for name, *_ in groups} == {"userdata", CONTAINER}


def test_a_failed_start_puts_the_modes_back(storage):
    userdata, _ = storage
    before = every_mode(userdata)
    with pytest.raises(RuntimeError, match="podman start failed"):
        with root().cdi_hook_access(row(userdata)):
            raise RuntimeError("podman start failed")
    assert every_mode(userdata) == before
    assert modes(userdata) == CLOSED


def test_a_folder_that_cannot_be_put_back_leaves_no_other_open_and_hides_no_reason(storage):
    userdata, _ = storage
    with pytest.raises(RuntimeError, match="podman start failed"):
        with root().cdi_hook_access(row(userdata)):
            # podman removed the container under us: its own two directories are gone.
            userdata.rmdir()
            userdata.parent.rmdir()
            raise RuntimeError("podman start failed")
    shared = userdata.parents[1:4]
    assert [oct(stat.S_IMODE(path.stat().st_mode)) for path in shared] == ["0o700"] * 3
    userdata.mkdir(parents=True)
    with root().cdi_hook_access(row(userdata)):
        # And a start that worked stays one.
        userdata.rmdir()
        userdata.parent.rmdir()
    assert [oct(stat.S_IMODE(path.stat().st_mode)) for path in shared] == ["0o700"] * 3


def test_what_a_killed_agent_left_open_is_closed_after_the_next_start(storage, monkeypatch):
    userdata, groups = storage
    leftover = {path.name for path in userdata.parents[1:4]}
    for path in userdata.parents[1:4]:
        path.chmod(0o710)
    real = type(userdata).lstat

    def lstat(path):
        state = real(path)
        if path.name not in leftover:
            return state
        return os.stat_result((*state[:5], 9 << 20, *state[6:]))

    monkeypatch.setattr(type(userdata), "lstat", lstat)
    with root().cdi_hook_access(row(userdata)):
        assert modes(userdata) == OPEN
        assert {(name, -1, BASE) for name in leftover} <= set(groups)
    monkeypatch.undo()
    assert modes(userdata) == CLOSED
    # Back to the guest root's group, not to the other container's.
    assert {(name, -1, os.getuid()) for name in leftover} <= set(groups)
    assert not [group for _, _, group in groups if group == 9 << 20]


def test_a_locked_down_container_changes_nothing(storage):
    userdata, groups = storage
    with WorkloadIdentity().cdi_hook_access({}):
        assert modes(userdata) == CLOSED
    assert groups == []


@pytest.mark.parametrize("case", ["no id", "short id", "no directory", "relative", "other place", "link"])
def test_a_directory_that_is_not_podmans_is_refused_untouched(storage, tmp_path, case):
    userdata, groups = storage
    named = row(userdata)
    if case == "no id":
        del named["Id"]
    elif case == "short id":
        named["Id"] = CONTAINER[:12]
    elif case == "no directory":
        del named["StaticDir"]
    elif case == "relative":
        named["StaticDir"] = f"overlay-containers/{CONTAINER}/userdata"
    elif case == "other place":
        elsewhere = tmp_path / "etc" / CONTAINER / "userdata"
        elsewhere.mkdir(parents=True)
        named["StaticDir"] = str(elsewhere)
    else:
        alias = tmp_path / "alias"
        alias.symlink_to(tmp_path / "containers")
        named["StaticDir"] = str(alias / "storage" / "overlay-containers" / CONTAINER / "userdata")
    with pytest.raises(RuntimeError, match="podman"):
        with root().cdi_hook_access(named):
            pytest.fail("the container would have started")
    assert modes(userdata) == CLOSED
    assert groups == []


def test_a_directory_of_another_user_is_refused_and_the_first_one_is_put_back(storage, monkeypatch):
    userdata, _ = storage
    real = type(userdata).lstat

    def lstat(path):
        state = real(path)
        if path.name != CONTAINER:
            return state
        return os.stat_result((*state[:4], state.st_uid + 1, *state[5:]))

    monkeypatch.setattr(type(userdata), "lstat", lstat)
    with pytest.raises(RuntimeError, match="not a directory of the guest's root"):
        with root().cdi_hook_access(row(userdata)):
            pytest.fail("the container would have started")
    monkeypatch.undo()
    assert modes(userdata) == CLOSED


async def _start(monkeypatch, tmp_path, userdata, launch, gpus, code=0):
    """The runner's own start of a created container with a stand-in for podman; returns the modes podman
    found at each of its commands."""
    subject = object.__new__(ChuteRunner)
    subject.config = SimpleNamespace(ca_path=None, ingress_overlay_ip="10.66.0.1")
    subject.owner_hotkey, subject.podman = "owner-hotkey", "podman"
    subject._gpu_cdi_devices = gpus
    subject._native_logs = {}
    subject._runtime = {"cfg": SimpleNamespace(bind_writable_layer=lambda found: None)}
    monkeypatch.setattr(
        native_logs, "NativeLogCollector", lambda *_, **__: SimpleNamespace(start=Mock())
    )
    key_file = tmp_path / "key.env"
    key_file.write_text("CHUTES_TEE_TLS_KEY=key\n")
    found = {}

    async def execute(command):
        found[command[1]] = modes(userdata)
        if command[1] == "start":
            return code, "", "no such thing"
        return 0, json.dumps([row(userdata)]) if command[1] == "inspect" else "", ""

    monkeypatch.setattr(runner, "_run", execute)
    await subject._run_workload_container(
        {"token": "token", "validator": "validator", "ref_str": "app:chute"},
        launch=launch,
        config_id="cfg",
        container="chute-cfg",
        cmd=["podman", "create"],
        api_url="https://validator.example",
        external_host="host.example",
        adv_primary=8000,
        adv_logging=8001,
        adv_attestation=None,
        digest_ref="image@sha256:" + "a" * 64,
        workload_cert_pem=b"public leaf",
        issuer_cert_pem=b"public issuer",
        key_env_file=key_file,
        job_ports=[],
    )
    return found


@pytest.mark.asyncio
async def test_the_runner_starts_a_root_container_with_gpus_with_its_own_group_on_the_way(
    storage, monkeypatch, tmp_path
):
    userdata, groups = storage
    launch = {**LAUNCH, "container_root": True, "job_id": "job"}
    found = await _start(monkeypatch, tmp_path, userdata, launch, ["nvidia.com/gpu=GPU-1"])
    assert found == {"create": CLOSED, "inspect": CLOSED, "start": OPEN}
    assert modes(userdata) == CLOSED
    # The group is this launch's container root: the one its --gidmap names.
    base = WorkloadIdentity.for_launch(launch).id_base
    given = {group for _, _, group in groups if group >= workload_identity.ID_BASE_UNIT}
    assert given == {base}


@pytest.mark.parametrize(
    "root_claim, gpus", [(True, []), (False, ["nvidia.com/gpu=GPU-1"]), (False, [])]
)
@pytest.mark.asyncio
async def test_the_runner_opens_nothing_for_any_other_container(
    storage, monkeypatch, tmp_path, root_claim, gpus
):
    userdata, groups = storage
    launch = {**LAUNCH, "job_id": "job", **({"container_root": True} if root_claim else {})}
    found = await _start(monkeypatch, tmp_path, userdata, launch, gpus)
    assert found["start"] == CLOSED
    assert groups == []


@pytest.mark.asyncio
async def test_a_start_that_podman_refuses_keeps_its_reason_and_closes_the_way(
    storage, monkeypatch, tmp_path
):
    userdata, _ = storage
    launch = {**LAUNCH, "container_root": True, "job_id": "job"}
    with pytest.raises(RuntimeError, match=r"podman start failed \(exit 125\): no such thing"):
        await _start(monkeypatch, tmp_path, userdata, launch, ["nvidia.com/gpu=GPU-1"], code=125)
    assert modes(userdata) == CLOSED


def test_an_official_chutes_own_start_needs_none_of_this():
    # It never runs as root.
    assert "cdi_hook_access" not in inspect.getsource(ChuteRunner._run_prod_compat_container)
