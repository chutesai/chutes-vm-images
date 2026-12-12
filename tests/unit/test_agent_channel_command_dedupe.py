"""The Chutes validator redelivers a command under the same command_id until it records an
ack. The guest channel must execute each command_id once: drop copies that arrive
while the first execution is in flight, and replay the recorded ack for copies that arrive after
completion (an ack lost to a disconnect is re-sent, the command never re-runs). The validator
derives some ids from durable identity (gpu-workload-deploy-<config_id>), so the recorded ack is
replayed only for the same payload: a known id carrying a different payload is a new command."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from chutes_agent.channel import (
    COMPLETED_ACK_CACHE_SIZE,
    AgentChannel,
    command_payload_digest,
)


def _channel(handler):
    with patch("chutes_agent.channel.socketio.AsyncClient") as client_cls:
        client_cls.return_value = MagicMock()
        channel = AgentChannel(
            config=type("Cfg", (), {"ca_path": None, "socket_url": "wss://x"})(),
            keypair=None,
            server_id="gpu-test",
            socket_url="wss://x",
            command_handler=handler,
        )
    channel.sio = MagicMock()
    channel.sio.emit = AsyncMock()
    return channel


@pytest.mark.asyncio
async def test_inflight_redelivery_is_dropped_and_completed_redelivery_replays_ack():
    started = asyncio.Event()
    release = asyncio.Event()
    calls = []

    async def handler(command, data):
        calls.append((command, data))
        started.set()
        await release.wait()
        return {"status": "deployed", "detail": "chute-cfg"}

    channel = _channel(handler)
    first = asyncio.create_task(
        channel._handle_command(
            {
                "command": "deploy_chute",
                "command_id": "gpu-workload-deploy-cfg",
                "data": {"config_id": "cfg"},
            }
        )
    )
    await started.wait()
    # A copy arriving mid-flight neither re-runs the handler nor acks.
    await channel._handle_command(
        {
            "command": "deploy_chute",
            "command_id": "gpu-workload-deploy-cfg",
            "data": {"config_id": "cfg"},
        }
    )
    assert len(calls) == 1
    channel.sio.emit.assert_not_awaited()
    release.set()
    await first
    channel.sio.emit.assert_awaited_once()
    ack = channel.sio.emit.await_args.args[1]
    assert ack == {
        "command_id": "gpu-workload-deploy-cfg",
        "command": "deploy_chute",
        "status": "deployed",
        "detail": "chute-cfg",
        "config_id": "cfg",
    }
    # A copy arriving after completion replays the identical ack without re-running.
    await channel._handle_command(
        {
            "command": "deploy_chute",
            "command_id": "gpu-workload-deploy-cfg",
            "data": {"config_id": "cfg"},
        }
    )
    assert len(calls) == 1
    assert channel.sio.emit.await_count == 2
    assert channel.sio.emit.await_args.args[1] == ack
    assert not channel._inflight_commands


@pytest.mark.asyncio
async def test_failed_command_ack_is_replayed_not_rerun():
    calls = []

    async def handler(command, data):
        calls.append(command)
        raise RuntimeError("podman run failed")

    channel = _channel(handler)
    for _ in range(3):
        await channel._handle_command(
            {"command": "deploy_chute", "command_id": "cmd-1", "data": {}}
        )
    assert calls == ["deploy_chute"]
    assert channel.sio.emit.await_count == 3
    for call in channel.sio.emit.await_args_list:
        assert call.args[1]["status"] == "error"
        assert "podman run failed" in call.args[1]["detail"]


@pytest.mark.asyncio
async def test_unkeyed_commands_are_never_deduplicated_and_cache_is_bounded():
    calls = []

    async def handler(command, data):
        calls.append(command)
        return {"status": "ok"}

    channel = _channel(handler)
    await channel._handle_command({"command": "status", "data": {}})
    await channel._handle_command({"command": "status", "data": {}})
    assert calls == ["status", "status"]
    for index in range(COMPLETED_ACK_CACHE_SIZE + 5):
        await channel._handle_command(
            {"command": "status", "command_id": f"c{index}", "data": {}}
        )
    assert len(channel._completed_acks) == COMPLETED_ACK_CACHE_SIZE
    assert "c0" not in channel._completed_acks
    assert f"c{COMPLETED_ACK_CACHE_SIZE + 4}" in channel._completed_acks


@pytest.mark.asyncio
async def test_known_id_with_a_different_payload_runs_as_a_new_command():
    calls = []

    async def handler(command, data):
        calls.append(data["image"])
        return {"status": "deployed", "detail": data["image"]}

    channel = _channel(handler)
    first = {
        "command": "deploy_chute",
        "command_id": "gpu-workload-deploy-cfg",
        "data": {"image": "a"},
    }
    second = {
        "command": "deploy_chute",
        "command_id": "gpu-workload-deploy-cfg",
        "data": {"image": "b"},
    }
    await channel._handle_command(first)
    await channel._handle_command(first)
    assert calls == ["a"]
    # Same id, different payload: not a redelivery, so it executes and records its own ack.
    await channel._handle_command(second)
    assert calls == ["a", "b"]
    assert channel.sio.emit.await_args.args[1]["detail"] == "b"
    # The stale ack for payload "a" is no longer replayed; "a" is again a new command.
    await channel._handle_command(second)
    assert calls == ["a", "b"]
    await channel._handle_command(first)
    assert calls == ["a", "b", "a"]
    assert command_payload_digest(
        "deploy_chute", {"image": "a"}
    ) != command_payload_digest("deploy_chute", {"image": "b"})
    assert command_payload_digest(
        "x", {"k": [1, {"b": 2, "a": 1}]}
    ) == command_payload_digest("x", {"k": [1, {"a": 1, "b": 2}]})


@pytest.mark.asyncio
async def test_inflight_id_with_a_different_payload_runs_concurrently_and_acks_both():
    started = asyncio.Event()
    release = asyncio.Event()
    calls = []

    async def handler(command, data):
        calls.append(data["image"])
        if data["image"] == "a":
            started.set()
            await release.wait()
        return {"status": "deployed", "detail": data["image"]}

    channel = _channel(handler)
    first = asyncio.create_task(
        channel._handle_command(
            {"command": "deploy_chute", "command_id": "same-id", "data": {"image": "a"}}
        )
    )
    await started.wait()
    await channel._handle_command(
        {"command": "deploy_chute", "command_id": "same-id", "data": {"image": "b"}}
    )
    assert calls == ["a", "b"]
    assert channel.sio.emit.await_args.args[1]["detail"] == "b"
    release.set()
    await first
    assert [call.args[1]["detail"] for call in channel.sio.emit.await_args_list] == [
        "b",
        "a",
    ]
    assert not channel._inflight_commands
