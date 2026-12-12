"""Advertised SSH failures cannot be hidden by a healthy owner application."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from chutes_vm_guest import mounts, service


def owner_service(monkeypatch, *, ssh=True, ssh_states=(), start_error=False):
    instance = service.VmService(
        {"ssh_enabled": ssh},
        {
            "claims": {
                "vm_workload_id": "owner-vm",
                "vm_launch_generation": 1,
                "allow_external_egress": False,
            },
            "mounts": [],
        },
    )
    instance.mounts = SimpleNamespace(
        prepare=AsyncMock(return_value=[]), healthy=AsyncMock(return_value=True)
    )
    instance.refresh_attestation = AsyncMock()
    events, stages = [], []
    states = iter(ssh_states)

    async def command(argv):
        events.append(("command", tuple(argv)))
        if argv[:2] == ["systemctl", "start"]:
            if argv[2] == "chutes-vm-ssh.service" and start_error:
                raise RuntimeError("private guest stderr")
            return b""
        if argv[-1] == "--property=User,NoNewPrivileges,CapabilityBoundingSet":
            return b"User=chutes-vm-app\nNoNewPrivileges=yes\nCapabilityBoundingSet=\n"
        if argv[2] == "chutes-vm-ssh.service":
            return next(states, b"active\n")
        return b"active\n"

    async def policy(external, *, sealed):
        events.append(("policy", external, sealed))

    async def api(path, body):
        events.append(("api", path, body))
        return {
            "desired_state": "stopped" if path.endswith("/heartbeat") else "running"
        }

    monkeypatch.setattr(service, "command", command)
    monkeypatch.setattr(mounts, "command", command)
    monkeypatch.setattr(service, "install_policy", policy)
    monkeypatch.setattr(service, "startup_status", stages.append)
    monkeypatch.setattr(service.asyncio, "sleep", AsyncMock())
    instance.api = api
    return instance, events, stages


def heartbeats(events):
    return [
        event[2]
        for event in events
        if event[0] == "api" and event[1].endswith("/heartbeat")
    ]


@pytest.mark.asyncio
async def test_services_start_only_after_sealing_and_ready_authority(monkeypatch):
    instance, events, stages = owner_service(monkeypatch)
    await instance.activate()
    ready = next(i for i, event in enumerate(events) if event[0] == "api")
    starts = [
        i
        for i, event in enumerate(events)
        if event[0] == "command" and event[1][:2] == ("systemctl", "start")
    ]
    assert events.index(("policy", False, True)) < ready < min(starts)
    assert [entry["app_unit_state"] for entry in heartbeats(events)] == ["active"]
    assert stages == [
        "service.app.start",
        "service.app.ready",
        "service.ssh.start",
        "service.ssh.ready",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "state", [b"failed\n", b"inactive\n", b"activating\n", b"unknown\n"]
)
async def test_ssh_startup_must_be_active_before_healthy_heartbeat(monkeypatch, state):
    instance, events, stages = owner_service(monkeypatch, ssh_states=[state])
    with pytest.raises(RuntimeError, match="required VM service is not active"):
        await instance.activate()
    assert not heartbeats(events)
    assert stages[-1] == "service.ssh.failed"
    assert "service.ssh.ready" not in stages


@pytest.mark.asyncio
async def test_ssh_failure_after_start_is_not_hidden_by_active_application(monkeypatch):
    instance, events, stages = owner_service(
        monkeypatch, ssh_states=[b"active\n", b"failed\n"]
    )
    with pytest.raises(RuntimeError, match="required VM service is not active"):
        await instance.activate()
    assert not heartbeats(events)
    assert stages[-2:] == ["service.ssh.ready", "service.ssh.failed"]


@pytest.mark.asyncio
async def test_start_command_failure_reports_only_fixed_stage(monkeypatch):
    instance, events, stages = owner_service(monkeypatch, start_error=True)
    with pytest.raises(RuntimeError):
        await instance.activate()
    assert stages[-1] == "service.ssh.failed"
    assert "private" not in repr(stages)
    assert not heartbeats(events)


@pytest.mark.asyncio
async def test_non_ssh_artifact_does_not_require_or_start_ssh(monkeypatch):
    instance, events, stages = owner_service(
        monkeypatch, ssh=False, ssh_states=[b"failed\n"]
    )
    await instance.activate()
    assert [entry["app_unit_state"] for entry in heartbeats(events)] == ["active"]
    assert not any("chutes-vm-ssh.service" in str(event) for event in events)
    assert stages == ["service.app.start", "service.app.ready"]


@pytest.mark.asyncio
async def test_lost_mount_never_sends_healthy_application_state(monkeypatch):
    instance, events, _ = owner_service(monkeypatch)
    instance.mounts.healthy.return_value = False
    await instance.activate()
    assert [entry["app_unit_state"] for entry in heartbeats(events)] == ["failed"]
    assert ("command", ("systemctl", "stop", "chutes-vm-app.service")) in events
