"""The sandbox-class command hook, with acks through a real AgentChannel."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from chutes_agent.channel import AgentChannel
from chutes_agent.runner import build_command_handler

from .fakes import START, FakeTD, payload

REPO = Path(__file__).resolve().parents[3]
ORDINARY = ("deploy_chute", "stop_instance", "seal_egress", "collect_runtime_evidence")


def _channel(handler):
    with patch("chutes_agent.channel.socketio.AsyncClient") as client_cls:
        client_cls.return_value = MagicMock()
        channel = AgentChannel(
            config=SimpleNamespace(ca_path=None, socket_url="wss://x"),
            keypair=None,
            server_id=START["registration"]["server_id"],
            socket_url="wss://x",
            command_handler=handler,
        )
    channel.sio = MagicMock()
    channel.sio.emit = AsyncMock()
    return channel


class FakeRunner:
    """The ordinary handler's runner: every command is answered without effect."""

    def __init__(self):
        self.server_id = START["registration"]["server_id"]
        self.config = SimpleNamespace(
            provision_sentinel_path="/nonexistent/provisioned", owner_ssh_user="chutes"
        )
        self.calls = []

    async def deploy(self, data):
        self.calls.append("deploy")
        return {"status": "deployed", "detail": "chute-cfg"}

    async def stop(self, data):
        self.calls.append("stop")
        return {"status": "stopped", "detail": "cfg"}

    async def seal_egress(self, data):
        self.calls.append("seal")
        return {"status": "sealed", "detail": "cfg"}


def _sandbox_handler(tmp_path):
    from chutes_sandbox.dispatch import build_sandbox_handler
    from chutes_sandbox.start import SandboxStarter

    td = FakeTD(tmp_path)

    async def probe(upstreams, ca_bundle):
        return None

    starter = SandboxStarter(
        server_id=START["registration"]["server_id"],
        provision_sentinel_path="/nonexistent",
        owner_ssh_user="chutes",
        host=td.host,
        dot_probe=probe,
        provisioned_boot_reason=lambda path, user: None,
    )
    return td, build_sandbox_handler(FakeRunner(), starter=starter)


async def _ack(channel, command, data, command_id="c-1"):
    channel.sio.emit.reset_mock()
    await channel._handle_command(
        {"command": command, "command_id": command_id, "data": data}
    )
    name, ack = channel.sio.emit.await_args.args
    assert name == "agent_command_ack"
    return ack


@pytest.mark.asyncio
@pytest.mark.parametrize("command", ORDINARY)
async def test_each_ordinary_command_is_rejected_on_the_sandbox_class(
    tmp_path, command
):
    _td, handler = _sandbox_handler(tmp_path)
    ack = await _ack(_channel(handler), command, {"config_id": "cfg"})
    assert ack["status"] == "rejected" and ack["detail"] == "sandbox_class"


@pytest.mark.asyncio
async def test_unknown_commands_answer_unknown_command_on_the_class(tmp_path):
    _td, handler = _sandbox_handler(tmp_path)
    ack = await _ack(_channel(handler), "launch_vm", {})
    assert ack["status"] == "unknown_command" and ack["detail"] == "launch_vm"


@pytest.mark.asyncio
async def test_start_sandbox_goes_to_the_sandbox_handler(tmp_path):
    td, handler = _sandbox_handler(tmp_path)
    request = payload()
    ack = await _ack(_channel(handler), "start_sandbox", request)
    assert ack["status"] == "ok", ack
    assert ack["command"] == "start_sandbox"
    assert ack["server_id"] == request["server_id"]
    assert set(json.loads(ack["detail"])) == {"start_request_sha256", "session_sha256"}


@pytest.mark.asyncio
async def test_redelivery_under_a_new_command_id_returns_the_recorded_ack(tmp_path):
    td, handler = _sandbox_handler(tmp_path)
    channel = _channel(handler)
    first = await _ack(channel, "start_sandbox", payload(), "c-1")
    second = await _ack(channel, "start_sandbox", payload(), "c-2")
    assert {k: v for k, v in first.items() if k != "command_id"} == {
        k: v for k, v in second.items() if k != "command_id"
    }
    assert len([call for call in td.podman_calls if "create" in call]) == 1


@pytest.mark.asyncio
async def test_a_sandbox_command_on_an_ordinary_image_is_unknown():
    runner = FakeRunner()
    ack = await _ack(
        _channel(build_command_handler(runner)), "start_sandbox", payload()
    )
    assert ack["status"] == "unknown_command" and ack["detail"] == "start_sandbox"


@pytest.mark.asyncio
async def test_ordinary_acks_are_unchanged_without_the_flag():
    runner = FakeRunner()
    channel = _channel(build_command_handler(runner))
    assert (await _ack(channel, "deploy_chute", {"config_id": "cfg"}))[
        "status"
    ] == "deployed"
    assert (await _ack(channel, "stop_instance", {"config_id": "cfg"}, "c-2"))[
        "status"
    ] == "stopped"
    assert (await _ack(channel, "seal_egress", {"config_id": "cfg"}, "c-3"))[
        "status"
    ] == "sealed"
    assert runner.calls == ["deploy", "stop", "seal"]


def test_agent_config_flag_defaults_off_and_reads_its_alias(monkeypatch):
    from chutes_agent.config import AgentConfig

    monkeypatch.delenv("CHUTES_SANDBOX_NODE", raising=False)
    assert AgentConfig().sandbox_node is False
    monkeypatch.setenv("CHUTES_SANDBOX_NODE", "1")
    assert AgentConfig().sandbox_node is True
    field = AgentConfig.model_fields["sandbox_node"]
    assert field.alias == "CHUTES_SANDBOX_NODE" and field.default is False


def test_the_hook_site_selects_by_the_flag_with_a_lazy_import():
    source = (REPO / "src/chutes-agent/chutes_agent/service.py").read_text("utf-8")
    hook = source[source.index("if config.sandbox_node:") :]
    hook = hook[: hook.index("channel = AgentChannel(")]
    assert "from chutes_sandbox.dispatch import build_sandbox_handler" in hook
    assert "command_handler = build_sandbox_handler(runner)" in hook
    assert "command_handler = build_command_handler(runner)" in hook
    assert "command_handler=command_handler," in source
    head = source[: source.index("async def _run(")]
    assert "chutes_sandbox" not in head
    # No runner.py edit; the heartbeat status provider is unchanged.
    runner_source = (REPO / "src/chutes-agent/chutes_agent/runner.py").read_text(
        "utf-8"
    )
    assert "chutes_sandbox" not in runner_source
    assert "status_provider=runner.running_status," in source


def test_chutes_sandbox_is_never_imported_without_the_flag():
    """A clean interpreter: importing the agent service and building the ordinary handler never
    loads chutes_sandbox."""
    code = (
        "import sys\n"
        "import chutes_agent.service\n"
        "from chutes_agent.runner import build_command_handler\n"
        "build_command_handler(object())\n"
        "print(sorted(name for name in sys.modules if name.startswith('chutes_sandbox')))\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        str(REPO / path)
        for path in (
            "src/chutes-agent",
            "src/chutes-guest-services",
            "src/chutes-guest-common",
            "src/chutes-sandbox",
        )
    )
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd="/"
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"
