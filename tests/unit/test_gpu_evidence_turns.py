"""GPU evidence can take a minute while programs open the GPUs. What waits behind it, and for how long:

* the heartbeat goes out without the inventory, and never says that a container is gone;
* a second request waits its turn, for a bounded time, and may then come again with the same nonce;
* a third request is refused at once;
* the statement is still valid when a slow collection and its delivery are over.

A guest without GPUs, and a guest that is pulling an image, behave as before.
"""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from chutes_agent import runner as runner_mod
from chutes_agent import runtime_statement as producer
from chutes_agent.channel import AgentChannel
from chutes_attest.statement import validate_runtime_evidence

from tests.unit.test_chute_runner_signed_body import harness_env  # noqa: F401
from tests.unit.test_encrypted_image_launch import (
    CONFIG_ID,
    _encrypted_body,
    _until_awaiting,
)
from tests.unit.test_image_key_awaiting_contract import (  # noqa: F401
    _parked_harness,
    owner_key,
    quote_hardware,
)

FIRST, SECOND, THIRD = "1" * 64, "2" * 64, "3" * 64
INVENTORY = {"containers": ["config-1"], "all_containers": ["chute-config-1"]}


class _Collection:
    """Stands in for the collection itself: each runs until its nonce is released."""

    def __init__(self, monkeypatch):
        self.started = []
        self.release = {nonce: asyncio.Event() for nonce in (FIRST, SECOND, THIRD)}
        monkeypatch.setattr(producer, "_collect_locked", self._collect)

    async def _collect(self, runner, nonce, config_id):
        assert runner._lifecycle_lock.locked()
        self.started.append(nonce)
        await self.release[nonce].wait()
        return {"nonce": nonce}

    async def until_started(self, nonce):
        async with asyncio.timeout(2):
            while nonce not in self.started:
                await asyncio.sleep(0.001)


@pytest.fixture
def times(monkeypatch):
    """The real limits, shortened; none of the tests waits for the real ones."""
    monkeypatch.setattr(runner_mod, "STATUS_LOCK_SLICE_SECONDS", 0.01)
    monkeypatch.setattr(runner_mod, "STATUS_EVIDENCE_SECONDS", 0.05)
    monkeypatch.setattr(producer, "GPU_TURN_SECONDS", 0.05)
    monkeypatch.setattr(producer, "NONCES", OrderedDict())
    monkeypatch.setattr(producer, "ADMISSION", asyncio.Semaphore(2))


def _runner(*, gpus=True):
    runner = object.__new__(runner_mod.ChuteRunner)
    runner._lifecycle_lock = asyncio.Lock()
    runner._image_keys = None
    runner._containers = {"config-1": "chute-config-1"}
    runner._gpu_claims = {"gpu_uuids": ["GPU-1"]} if gpus else None
    runner._key_wait_status = dict

    async def inventory():
        assert runner._lifecycle_lock.locked()
        return dict(INVENTORY)

    runner._running_status_locked = AsyncMock(side_effect=inventory)
    return runner


def _ask(runner, nonce):
    return asyncio.create_task(producer.collect_runtime_evidence(runner, nonce))


# ------------------------------------------------------------------------------------ heartbeat


@pytest.mark.asyncio
async def test_a_heartbeat_goes_out_while_a_long_collection_runs(monkeypatch, times):
    runner, collection = _runner(), _Collection(monkeypatch)
    first = _ask(runner, FIRST)
    await collection.until_started(FIRST)

    assert await asyncio.wait_for(runner.running_status(), 1) == {}
    assert not first.done()
    runner._running_status_locked.assert_not_called()

    collection.release[FIRST].set()
    await first
    assert await runner.running_status() == INVENTORY


@pytest.mark.asyncio
async def test_a_short_collection_costs_the_heartbeat_nothing_but_a_moment(monkeypatch, times):
    monkeypatch.setattr(runner_mod, "STATUS_EVIDENCE_SECONDS", 2)
    runner, collection = _runner(), _Collection(monkeypatch)
    first = _ask(runner, FIRST)
    await collection.until_started(FIRST)
    status = asyncio.create_task(runner.running_status())
    await asyncio.sleep(0.03)
    assert not status.done()
    collection.release[FIRST].set()
    assert await asyncio.wait_for(status, 1) == INVENTORY
    await first


@pytest.mark.asyncio
async def test_the_heartbeat_in_between_says_nothing_about_containers(monkeypatch, times):
    """On the wire it is a sign of life alone: no key that the validator compares an inventory by. An
    empty list instead would end every container. The guest itself keeps its container, too."""
    runner, collection = _runner(), _Collection(monkeypatch)
    channel = object.__new__(AgentChannel)
    channel.server_id = "server-1"
    channel.status_provider = runner.running_status
    channel.sio = SimpleNamespace(emit=AsyncMock())
    first = _ask(runner, FIRST)
    await collection.until_started(FIRST)

    await asyncio.wait_for(channel._send_status(), 1)
    channel.sio.emit.assert_awaited_once_with(
        "agent_status", {"server_id": "server-1", "status": "online"}
    )
    assert runner._containers == {"config-1": "chute-config-1"}

    collection.release[FIRST].set()
    await first
    await channel._send_status()
    assert channel.sio.emit.await_args.args[1]["containers"] == ["config-1"]


@pytest.mark.asyncio
async def test_behind_a_deploy_the_heartbeat_waits_as_before(monkeypatch, times):
    """A deploy pulls the image under the same lock. The validator takes that guest for offline, and
    the stop of a container that is still being pulled counts on it."""
    runner, collection = _runner(), _Collection(monkeypatch)
    await runner._lifecycle_lock.acquire()
    status = asyncio.create_task(runner.running_status())
    # A request that itself waits behind the deploy changes nothing.
    second = _ask(runner, SECOND)
    with pytest.raises(ValueError, match="^EVIDENCE_BUSY$"):
        await second
    await asyncio.sleep(0.1)
    assert not status.done()
    runner._lifecycle_lock.release()
    assert await asyncio.wait_for(status, 1) == INVENTORY
    assert collection.started == []


@pytest.mark.asyncio
async def test_a_failed_collection_gives_the_heartbeat_its_inventory_back(monkeypatch, times):
    runner = _runner()

    async def fail(runner, nonce, config_id):
        raise RuntimeError("no evidence")

    monkeypatch.setattr(producer, "_collect_locked", fail)
    with pytest.raises(RuntimeError, match="no evidence"):
        await _ask(runner, FIRST)
    assert runner._collecting_evidence is False
    assert not runner._lifecycle_lock.locked()
    assert await runner.running_status() == INVENTORY


# ---------------------------------------------------------------------- a second and a third one


@pytest.mark.asyncio
async def test_a_second_request_waits_its_turn(monkeypatch, times):
    monkeypatch.setattr(producer, "GPU_TURN_SECONDS", 2)
    runner, collection = _runner(), _Collection(monkeypatch)
    first = _ask(runner, FIRST)
    await collection.until_started(FIRST)
    second = _ask(runner, SECOND)
    await asyncio.sleep(0.05)
    assert collection.started == [FIRST]
    collection.release[FIRST].set()
    collection.release[SECOND].set()
    assert await first == {"nonce": FIRST}
    assert await second == {"nonce": SECOND}


@pytest.mark.asyncio
async def test_a_second_request_that_waited_too_long_may_come_again(monkeypatch, times):
    runner, collection = _runner(), _Collection(monkeypatch)
    first = _ask(runner, FIRST)
    await collection.until_started(FIRST)
    with pytest.raises(ValueError, match="^EVIDENCE_BUSY$"):
        await asyncio.wait_for(_ask(runner, SECOND), 1)
    # The first one is not disturbed, and the lock is still its own.
    assert not first.done() and runner._collecting_evidence is True
    collection.release[FIRST].set()
    await first

    # The validator sends the same request again: the same nonce, which nothing was collected for.
    collection.release[SECOND].set()
    assert await _ask(runner, SECOND) == {"nonce": SECOND}
    with pytest.raises(ValueError, match="^NONCE_REPLAYED$"):
        await _ask(runner, SECOND)


@pytest.mark.asyncio
async def test_a_third_request_is_refused_at_once_and_may_come_again(monkeypatch, times):
    monkeypatch.setattr(producer, "GPU_TURN_SECONDS", 2)
    runner, collection = _runner(), _Collection(monkeypatch)
    first = _ask(runner, FIRST)
    await collection.until_started(FIRST)
    second = _ask(runner, SECOND)
    await asyncio.sleep(0.01)
    with pytest.raises(ValueError, match="^EVIDENCE_BUSY$"):
        await asyncio.wait_for(_ask(runner, THIRD), 0.5)
    for event in collection.release.values():
        event.set()
    await first
    await second
    assert await _ask(runner, THIRD) == {"nonce": THIRD}


@pytest.mark.asyncio
async def test_without_gpus_a_second_request_waits_as_before(monkeypatch, times):
    runner, collection = _runner(gpus=False), _Collection(monkeypatch)
    first = _ask(runner, FIRST)
    await collection.until_started(FIRST)
    second = _ask(runner, SECOND)
    status = asyncio.create_task(runner.running_status())
    await asyncio.sleep(0.2)
    assert not second.done() and not status.done()
    collection.release[FIRST].set()
    collection.release[SECOND].set()
    assert await first == {"nonce": FIRST}
    assert await second == {"nonce": SECOND}
    assert await asyncio.wait_for(status, 1) == INVENTORY


# ------------------------------------------------------------------- how long a statement is valid


@pytest.mark.asyncio
@pytest.mark.parametrize("gpus, valid", [(True, 240), (False, 120)])
async def test_how_old_a_statement_may_be(
    harness_env,  # noqa: F811
    tmp_path,
    attested_identity,
    launch_signer,
    owner_key,  # noqa: F811
    quote_hardware,  # noqa: F811
    monkeypatch,
    gpus,
    valid,
):
    """A whole signed statement, checked by the client's own validation at different ages."""
    monkeypatch.setattr(producer, "_has_gpus", lambda runner: gpus)
    harness = _parked_harness(tmp_path, attested_identity, launch_signer)
    deploy = asyncio.create_task(
        harness.deploy(_encrypted_body(launch_signer, owner_key, job_id="job-1"))
    )
    await _until_awaiting(harness)
    try:
        result = await asyncio.wait_for(
            producer.collect_runtime_evidence(harness.runner, FIRST, CONFIG_ID), 10
        )
    finally:
        harness.runner._image_keys.abort(CONFIG_ID)
        with pytest.raises(RuntimeError, match="ended while it awaited"):
            await deploy
    issued = datetime.fromisoformat(result["statement"]["issued_at"])
    for age in (1, 100, 200, 239, 241):
        now = issued + timedelta(seconds=age)
        if age < valid:
            validate_runtime_evidence(result, FIRST, now=now)
        else:
            with pytest.raises(ValueError, match="EVIDENCE_FRESHNESS"):
                validate_runtime_evidence(result, FIRST, now=now)


@pytest.mark.asyncio
async def test_a_collection_held_up_until_its_limit_may_come_again(monkeypatch, times):
    """The owner's direct questions are answered in another process, whose proof can take the GPUs first."""
    monkeypatch.setattr(producer, "COLLECT_SECONDS", 0.05)
    runner, collection = _runner(), _Collection(monkeypatch)
    with pytest.raises(ValueError, match="^EVIDENCE_BUSY$"):
        await _ask(runner, FIRST)
    assert not runner._lifecycle_lock.locked() and not runner._collecting_evidence
    collection.release[FIRST].set()
    assert await _ask(runner, FIRST) == {"nonce": FIRST}
    with pytest.raises(ValueError, match="^NONCE_REPLAYED$"):
        await _ask(runner, FIRST)


@pytest.mark.asyncio
@pytest.mark.parametrize("gpus, inner", [(False, False), (True, True)], ids=["no-gpus", "a-step-of-its-own"])
async def test_every_other_time_limit_is_told_as_before(monkeypatch, times, gpus, inner):
    async def collect(_runner, _nonce, _config_id):
        if inner:
            raise TimeoutError("a step inside took too long")
        await asyncio.sleep(5)

    monkeypatch.setattr(producer, "COLLECT_SECONDS", 0.05)
    monkeypatch.setattr(producer, "_collect_locked", collect)
    with pytest.raises(TimeoutError):
        await _ask(_runner(gpus=gpus), FIRST)
    assert FIRST in producer.NONCES


def test_the_limits_fit_into_the_validators_wait():
    """190 s with GPUs, 120 s without a heartbeat, statements of at most 300 s."""
    assert producer._has_gpus(_runner()) and not producer._has_gpus(_runner(gpus=False))
    assert producer.COLLECT_SECONDS == 110
    assert producer.GPU_TURN_SECONDS + producer.COLLECT_SECONDS < 190
    assert producer.COLLECT_SECONDS < producer.GPU_STATEMENT_SECONDS <= 300
    assert runner_mod.STATUS_EVIDENCE_SECONDS + 30 < 120
