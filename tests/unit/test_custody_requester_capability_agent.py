"""The launch's requester capability directory.

After leaf issuance and before ``podman start`` the agent bind-mounts the placement's capability
directory read-only at ``/run/chutes/custody`` and writes into it the ``object_get`` capability
naming the delegated leaf; renewals replace the file, and a refusal never fails the launch.
"""

import asyncio
import inspect
import json
import os
import stat
import time
import uuid
from types import SimpleNamespace

import chutes_agent.custody_recipient as custody_recipient
import pytest
from cryptography.hazmat.primitives.asymmetric import ed25519
from chutes_guest_common.custody_client import CustodyAuthorityUnavailable
from chutes_guest_common.custody_contracts import (
    CustodyRequesterCapabilityV1,
    CustodySignedDocumentV1,
)
from chutes_guest_common.custody_crypto import sign_document, unsigned_document

AUTHORITY = ed25519.Ed25519PrivateKey.generate()
POLICY = "a" * 64
CONFIG = "config-a"
IMAGE = "sha256:" + "e" * 64
CODE = "c" * 64
LEAF = "1" * 64


def capability(*, issued_at=None, ttl=3600):
    now = int(time.time()) if issued_at is None else issued_at
    value = CustodyRequesterCapabilityV1.model_validate(
        {
            "schema": "chutes.custody-requester-capability",
            "version": 1,
            "capability_id": str(uuid.uuid4()),
            "policy_id": POLICY,
            "policy_generation": 1,
            "custody_epoch": 1,
            "recipient_kind": "workload_agent",
            "requester_spki_sha256": LEAF,
            "operations": ["object_get"],
            "read_subjects": ["shared-volume"],
            "mounts": [],
            "claims_sha256": "d" * 64,
            "commitment_sha256": "f" * 64,
            "issued_at": now,
            "expires_at": now + ttl,
        }
    )
    return sign_document(value.model_dump(by_alias=True), AUTHORITY)


def policy(read_subjects=("shared-volume",)):
    recipient = SimpleNamespace(
        kind="workload_agent",
        read_subjects=list(read_subjects),
        selectors=SimpleNamespace(image_digests=[IMAGE], code_sha256s=[CODE]),
    )
    return SimpleNamespace(recipients=[recipient])


class World:
    def __init__(self, monkeypatch, tmp_path, *, read_subjects=("shared-volume",)):
        self.requests = []
        self.refuse = False
        self.policy = policy(read_subjects)
        self.root = tmp_path / "custody"
        monkeypatch.setattr(custody_recipient, "CAPABILITY_ROOT", self.root)
        monkeypatch.setattr(custody_recipient, "workload_recipient", self.recipient)
        monkeypatch.setattr(
            custody_recipient,
            "workload_claims",
            lambda *_a, **_k: {"config_id": CONFIG},
        )
        self.runner = SimpleNamespace(_custody_renewals={})
        self.launch = {
            "config_id": CONFIG,
            "container_manifest_digest": IMAGE,
            "code_sha256": CODE,
            "custody": {"policy_id": POLICY, "policy_generation": 1, "authority": {}},
        }

    async def recipient(self, _runner, _launch, _image, _descriptor):
        world = self

        async def load_policy():
            return world.policy

        async def request_capability(
            claims, *, requester_spki_sha256, operations, mounts=()
        ):
            world.requests.append(
                (requester_spki_sha256, list(operations), list(mounts))
            )
            if world.refuse:
                raise CustodyAuthorityUnavailable("custody_attestation_rejected")
            return {"object_get": capability()}

        return SimpleNamespace(
            client=SimpleNamespace(load_policy=load_policy),
            request_capability=request_capability,
        )

    @property
    def directory(self):
        return self.root / CONFIG

    def file(self):
        return self.directory / f"requester-capability.{POLICY}.json"


async def retire(world):
    await custody_recipient.retire_requester_capability(world.runner, CONFIG)


@pytest.mark.asyncio
async def test_directory_mount_is_read_only_and_exists_while_empty(
    monkeypatch, tmp_path
):
    world = World(monkeypatch, tmp_path, read_subjects=())
    args = await custody_recipient.prepare_requester_capability(
        world.runner, world.launch, LEAF
    )
    try:
        # A directory bind mount (a file bind would pin the inode), read-only.
        assert args == ["-v", f"{world.directory}:/run/chutes/custody:ro"]
        mode = os.stat(world.directory).st_mode
        assert stat.S_ISDIR(mode) and stat.S_IMODE(mode) == 0o755
        # Nothing to read under the local check: no request and an empty directory.
        assert world.requests == [] and list(world.directory.iterdir()) == []
        assert world.runner._custody_renewals == {}
    finally:
        await retire(world)
    assert not world.directory.exists()


@pytest.mark.asyncio
async def test_private_mount_launch_without_custody_context_gets_the_directory(
    monkeypatch, tmp_path
):
    world = World(monkeypatch, tmp_path)
    launch = {**world.launch, "custody": None, "mount_declarations": [{"name": "data"}]}
    args = await custody_recipient.prepare_requester_capability(
        world.runner, launch, LEAF
    )
    assert args == ["-v", f"{world.directory}:/run/chutes/custody:ro"]
    assert world.requests == []
    plain = {**world.launch, "custody": None}
    assert (
        await custody_recipient.prepare_requester_capability(world.runner, plain, LEAF)
        == []
    )


@pytest.mark.asyncio
async def test_launch_read_capability_names_the_leaf_and_holds_no_key_material(
    monkeypatch, tmp_path
):
    world = World(monkeypatch, tmp_path)
    args = await custody_recipient.prepare_requester_capability(
        world.runner, world.launch, LEAF
    )
    try:
        assert args == ["-v", f"{world.directory}:/run/chutes/custody:ro"]
        assert world.requests == [(LEAF, ["object_get"], [])]
        assert sorted(path.name for path in world.directory.iterdir()) == [
            world.file().name
        ]
        assert stat.S_IMODE(os.stat(world.file()).st_mode) == 0o644
        raw = world.file().read_text()
        assert "PRIVATE KEY" not in raw and "content_key" not in raw
        signed = CustodySignedDocumentV1.model_validate(json.loads(raw))
        assert set(json.loads(raw)) == set(CustodySignedDocumentV1.model_fields)
        document = unsigned_document(signed)
        assert document["operations"] == ["object_get"] and document["mounts"] == []
        assert document["requester_spki_sha256"] == LEAF
        assert isinstance(world.runner._custody_renewals[CONFIG], asyncio.Task)
    finally:
        await retire(world)
    assert world.runner._custody_renewals == {} and not world.directory.exists()


@pytest.mark.asyncio
async def test_renewal_is_visible_through_the_directory_mount(monkeypatch, tmp_path):
    world = World(monkeypatch, tmp_path)
    await asyncio.to_thread(custody_recipient.capability_mount_args, CONFIG)
    # The container sees the directory the bind mount pinned; hold it open like a mount.
    mounted = os.open(world.directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        before = os.fstat(mounted).st_ino
        first = await custody_recipient.request_read_capability(
            world.runner, world.launch, LEAF, world.launch["custody"]
        )
        first_id = json.loads(world.file().read_text())
        second = await custody_recipient.request_read_capability(
            world.runner, world.launch, LEAF, world.launch["custody"]
        )
        assert first and second
        fd = os.open(world.file().name, os.O_RDONLY, dir_fd=mounted)
        with os.fdopen(fd) as stream:
            through_mount = json.loads(stream.read())
        assert through_mount != first_id
        assert through_mount == json.loads(world.file().read_text())
        assert os.stat(world.directory).st_ino == before
        assert os.listdir(mounted) == [world.file().name]  # no temporary file remains
    finally:
        os.close(mounted)


def fake_clock(monkeypatch, start):
    """Drive the renewal loop: sleeping advances the clock; the Nth sleep stops the loop."""
    now = [float(start)]
    delays = []

    class Stop(Exception):
        pass

    async def sleep(delay):
        delays.append(delay)
        if len(delays) > 4:
            raise Stop
        now[0] += delay

    monkeypatch.setattr(
        custody_recipient,
        "asyncio",
        SimpleNamespace(
            sleep=sleep,
            to_thread=asyncio.to_thread,
            create_task=asyncio.create_task,
            CancelledError=asyncio.CancelledError,
        ),
    )
    monkeypatch.setattr(custody_recipient.time, "time", lambda: now[0])
    return now, delays, Stop


@pytest.mark.asyncio
async def test_refused_read_capability_is_not_fatal(monkeypatch, tmp_path):
    world = World(monkeypatch, tmp_path)
    world.refuse = True
    args = await custody_recipient.prepare_requester_capability(
        world.runner, world.launch, LEAF
    )
    try:
        # The launch proceeds with the (empty) directory mount and no capability file.
        assert args == ["-v", f"{world.directory}:/run/chutes/custody:ro"]
        assert world.requests == [(LEAF, ["object_get"], [])]
        assert list(world.directory.iterdir()) == []
        # The renewal task owns the policy and retries the refusal.
        assert CONFIG in world.runner._custody_renewals
    finally:
        await retire(world)


@pytest.mark.asyncio
async def test_refusal_is_retried_at_half_the_default_ttl(monkeypatch, tmp_path):
    world = World(monkeypatch, tmp_path)
    await asyncio.to_thread(custody_recipient.capability_mount_args, CONFIG)
    now, delays, stop = fake_clock(monkeypatch, 1_000_000)
    world.refuse = True
    calls = []
    original = custody_recipient.request_read_capability

    async def counted(*args):
        calls.append(now[0])
        if len(calls) == 2:
            world.refuse = False
        return await original(*args)

    monkeypatch.setattr(custody_recipient, "request_read_capability", counted)
    with pytest.raises(stop):
        await custody_recipient._renew_read_capability(
            world.runner, world.launch, LEAF, world.launch["custody"], False
        )
    assert delays[:2] == [1800.0, 1800.0]
    assert world.file().exists()


@pytest.mark.asyncio
async def test_expired_unrenewed_read_capability_file_is_removed(monkeypatch, tmp_path):
    world = World(monkeypatch, tmp_path)
    await asyncio.to_thread(custody_recipient.capability_mount_args, CONFIG)
    await custody_recipient.request_read_capability(
        world.runner, world.launch, LEAF, world.launch["custody"]
    )
    assert world.file().exists()
    # A short-lived capability (TTL 240 s) whose renewals are all refused.
    window = (1_000_000, 1_000_240)
    now, delays, stop = fake_clock(monkeypatch, window[0])
    world.refuse = True
    with pytest.raises(stop):
        await custody_recipient._renew_read_capability(
            world.runner, world.launch, LEAF, world.launch["custody"], window
        )
    # TTL/2, then 60 s retries while still valid; at expiry the file is removed and the
    # policy is retried at TTL/2 like a refusal at launch.
    assert delays == [120.0, 60.0, 60.0, 120.0, 120.0]
    assert not world.file().exists()
    assert len(world.requests) == 1 + 4


def test_runner_prepares_after_leaf_issuance_and_before_podman_start():
    from chutes_agent.runner import ChuteRunner

    source = inspect.getsource(ChuteRunner._deploy_fenced)
    issued = source.index("self._issue_workload_credential(")
    prepared = source.index("await prepare_requester_capability(")
    started = source.index("await self._run_workload_container(")
    assert issued < prepared < started
    # The leaf the capability names is the measured leaf G just issued: the placement relay signs
    # the requester block with G, and the workload never holds G's key.
    assert "certificate_spki(measured_cert_pem)" in source
    assert "certificate_spki(workload_cert_pem)" not in source
    # A failed start and every teardown retire the renewal and the directory.
    failed = source.index("except BaseException:", prepared)
    assert "retire_requester_capability(self, config_id)" in source[failed:]
    for method in (ChuteRunner._stop_locked, ChuteRunner._abandon_placement):
        assert (
            "await retire_requester_capability(self, config_id)"
            in inspect.getsource(method)
        )


@pytest.mark.asyncio
async def test_abandon_placement_never_raises_when_custody_cleanup_fails(
    monkeypatch, tmp_path
):
    """``_abandon_placement`` is "best effort, never raises":
    a failing secret removal or capability retire is logged and the WireGuard peer flush and
    the remaining cleanup still run."""
    from unittest.mock import AsyncMock

    from chutes_agent import runner as runner_module
    from chutes_agent.runner import ChuteRunner

    async def container_missing(*_args, **_kwargs):
        return 1, "", ""

    def remove(_config_id):
        raise OSError("read-only tmpfs")

    async def retire(_runner, _config_id):
        raise OSError("capability directory busy")

    flush = AsyncMock()
    clear = AsyncMock()
    monkeypatch.setattr(runner_module, "_run", container_missing)
    monkeypatch.setattr(runner_module.wg_peers, "flush_all", flush)
    monkeypatch.setattr(runner_module.ingress_policy, "clear_workload_rules", clear)
    monkeypatch.setattr(custody_recipient, "remove", remove)
    monkeypatch.setattr(custody_recipient, "retire_requester_capability", retire)
    owner_store = tmp_path / "owners" / CONFIG
    owner_store.mkdir(parents=True)
    end_volume_unlock = AsyncMock()
    runner = SimpleNamespace(
        podman="podman",
        config=SimpleNamespace(
            wg_iface="wg0",
            wg_peer_state_path=str(tmp_path / "peers.json"),
            ingress_workload_state_path=str(tmp_path / "ingress.json"),
            owner_store_root=str(tmp_path / "owners"),
        ),
        _gpu_owner_binding=lambda _config_id: None,
        _end_volume_unlock=end_volume_unlock,
        _stop_prod_compat_placement=AsyncMock(),
        _teardown_models=AsyncMock(return_value=True),
    )
    # The verified launch's generations reach the scoped flush.
    launch = {"placement_generation": 1, "enrollment_generation": 1}
    await ChuteRunner._abandon_placement(runner, CONFIG, launch)
    flush.assert_awaited_once()
    assert flush.await_args.kwargs["expected_generation"] == 1
    assert flush.await_args.kwargs["expected_enrollment_generation"] == 1
    clear.assert_awaited_once()
    end_volume_unlock.assert_awaited_once_with(CONFIG)
    assert not owner_store.exists()
