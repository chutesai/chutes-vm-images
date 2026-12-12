"""The heartbeat never waits behind a deploy that is waiting for an owner's key.

``ChuteRunner.running_status`` waits for the lifecycle lock in slices and reports a key wait as soon
as it is registered: an owner-held volume's deploy ends only once the owner sends the key, which the
Chutes validator allows only after a heartbeat reported the wait.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from chutes_agent import member_volume as mv
from chutes_agent import runner as runner_mod
from chutes_agent import volume_keys as vk
from test_owner_volume_keys import CHECK, CONFIG_ID, KEY, WORDS, _owner_member, _store

SLICE = 0.02
IMAGE_ENTRY = {
    "config_id": "config-image",
    "state": "awaiting",
    "since": "2026-11-22T12:00:00Z",
    "deadline": "2026-11-22T12:30:00Z",
}


class _Waits:
    """A stand-in for the image-key waits: ``heartbeat()`` lists ``entries``."""

    def __init__(self):
        self.entries = []

    def heartbeat(self):
        return list(self.entries)


def _runner(tmp_path, monkeypatch, *, inventory=None):
    runner = object.__new__(runner_mod.ChuteRunner)
    runner.config = SimpleNamespace(
        cert_path=str(tmp_path / "cert"),
        volume_key_wait_seconds=60,
        ingress_overlay_ip="127.0.0.1",
        volume_key_root=str(tmp_path / "vk"),
        wg_peer_state_path=str(tmp_path / "wg" / "peers.json"),
    )
    runner.server_id = "server-1"
    runner._member_volumes = {}
    runner._volume_unlocks = {}
    runner._lifecycle_lock = asyncio.Lock()
    runner._image_keys = _Waits()
    runner._volume_keys = vk.VolumeKeyWaits(_store(tmp_path), poll_seconds=0.01)
    monkeypatch.setattr(runner_mod, "STATUS_LOCK_SLICE_SECONDS", SLICE)

    async def read_inventory():
        # The inventory is only ever read under the lifecycle lock.
        assert runner._lifecycle_lock.locked()
        return dict(inventory or {"containers": ["chute-x"]})

    runner._running_status_locked = AsyncMock(side_effect=read_inventory)
    return runner


async def _not_done_after(task, seconds):
    await asyncio.sleep(seconds)
    return not task.done()


@pytest.mark.asyncio
async def test_a_heartbeat_begun_before_an_owner_volume_wait_reports_it_once_registered(
    tmp_path, monkeypatch
):
    runner = _runner(tmp_path, monkeypatch)
    monkeypatch.setattr(
        "chutes_guest_services.providers.base.compute_cert_pubkey_hash", lambda path: "5" * 64
    )
    monkeypatch.setattr(runner_mod.ingress_policy, "enforced", lambda config: True)
    started = []

    async def start_unlock(config_id, launch, image_ref, wait):
        started.append(config_id)
        return None

    monkeypatch.setattr(runner, "_start_volume_unlock", start_unlock)
    released = asyncio.Event()

    class _Volume:
        """The member volume: its release takes until ``released`` is set, then it waits for
        the owner's key exactly as ``MemberVolume._owner_passphrase`` does."""

        def __init__(self, **fields):
            self.fields = fields
            self.storage_uuid = fields["storage_uuid"]

        async def open(self, api, quote):
            await released.wait()
            key, check = await self.fields["key_wait"](self, self.fields["key_check"])
            assert (key, check) == (KEY, CHECK)

        def custody_record(self):
            return {"storage_uuid": self.storage_uuid, "custody": "owner"}

    monkeypatch.setattr(mv, "MemberVolume", _Volume)
    # The opened volume's custody goes to the placement's peer map.
    recorded = AsyncMock()
    monkeypatch.setattr(runner_mod.wg_peers, "record_volume_custody", recorded)
    launch = {
        "storage_mode": "member_volume",
        "member_volume": _owner_member(),
        "container_root": False,
        "owner_ssh_public_key": "ssh-ed25519 AAAA owner",
        "ssh_enabled": True,
    }

    async def deploy():
        # deploy_chute: the lifecycle lock for the whole placement, the key wait included.
        async with runner._lifecycle_lock:
            return await runner._open_member_volume(
                CONFIG_ID, launch, image_ref="img@sha256:" + "a" * 64
            )

    placement = asyncio.ensure_future(deploy())
    await asyncio.sleep(0)
    assert runner._lifecycle_lock.locked()
    # The heartbeat ticks while the deploy pulls and releases: no wait exists yet.
    heartbeat = asyncio.ensure_future(runner.running_status())
    assert await _not_done_after(heartbeat, 5 * SLICE)
    released.set()
    status = await asyncio.wait_for(heartbeat, 2)
    assert set(status) == {"volume_keys"}
    (entry,) = status["volume_keys"]
    assert (entry["config_id"], entry["state"], entry["ssh"]) == (
        CONFIG_ID,
        "awaiting",
        True,
    )
    runner._running_status_locked.assert_not_awaited()
    assert not placement.done() and runner._lifecycle_lock.locked()
    # Every later heartbeat answers at once while the deploy waits.
    assert set(await asyncio.wait_for(runner.running_status(), 2)) == {"volume_keys"}
    # The owner's phrase arrives (here through the SSH prompt's path): the deploy ends.
    wait = runner._vkey_waits().current(CONFIG_ID)
    assert await runner._vkey_waits().offer_phrase(wait, " ".join(WORDS)) == {
        "result": "ok"
    }
    await asyncio.wait_for(placement, 2)
    assert started == [CONFIG_ID]
    recorded.assert_awaited_once()
    status = await asyncio.wait_for(runner.running_status(), 2)
    assert status["containers"] == ["chute-x"]
    assert not runner._lifecycle_lock.locked()


@pytest.mark.asyncio
async def test_an_image_key_wait_registered_after_the_heartbeat_began_is_reported(
    tmp_path, monkeypatch
):
    runner = _runner(tmp_path, monkeypatch)
    await runner._lifecycle_lock.acquire()
    try:
        heartbeat = asyncio.ensure_future(runner.running_status())
        assert await _not_done_after(heartbeat, 5 * SLICE)
        runner._image_keys.entries.append(IMAGE_ENTRY)
        assert await asyncio.wait_for(heartbeat, 2) == {"image_keys": [IMAGE_ENTRY]}
        runner._running_status_locked.assert_not_awaited()
    finally:
        runner._lifecycle_lock.release()


@pytest.mark.asyncio
async def test_without_a_wait_the_heartbeat_still_waits_for_the_inventory(
    tmp_path, monkeypatch
):
    runner = _runner(tmp_path, monkeypatch)
    await runner._lifecycle_lock.acquire()
    heartbeat = asyncio.ensure_future(runner.running_status())
    # A lifecycle operation without a key wait: the heartbeat waits for it.
    assert await _not_done_after(heartbeat, 10 * SLICE)
    runner._lifecycle_lock.release()
    assert await asyncio.wait_for(heartbeat, 2) == {"containers": ["chute-x"]}
    runner._running_status_locked.assert_awaited_once()
    assert not runner._lifecycle_lock.locked()


@pytest.mark.asyncio
async def test_a_free_lock_reads_the_inventory_with_the_waits_beside_it(
    tmp_path, monkeypatch
):
    runner = _runner(tmp_path, monkeypatch)
    runner._image_keys.entries.append(IMAGE_ENTRY)
    status = await asyncio.wait_for(runner.running_status(), 2)
    assert status == {"containers": ["chute-x"], "image_keys": [IMAGE_ENTRY]}
    assert not runner._lifecycle_lock.locked()


@pytest.mark.asyncio
async def test_a_slice_that_times_out_never_keeps_the_lock(tmp_path, monkeypatch):
    runner = _runner(tmp_path, monkeypatch)
    monkeypatch.setattr(runner_mod, "STATUS_LOCK_SLICE_SECONDS", 0.001)

    async def operation():
        async with runner._lifecycle_lock:
            await asyncio.sleep(0.001)

    for _ in range(50):
        holder = asyncio.ensure_future(operation())
        await asyncio.sleep(0)
        assert await asyncio.wait_for(runner.running_status(), 2) == {
            "containers": ["chute-x"]
        }
        await holder
        assert not runner._lifecycle_lock.locked()
    # The lock still serves a lifecycle operation afterwards.
    await asyncio.wait_for(operation(), 2)
