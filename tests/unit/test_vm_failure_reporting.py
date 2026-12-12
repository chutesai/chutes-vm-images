"""Failure status is bounded and sanitized; local teardown remains authoritative."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from chutes_vm_guest import service


def guest():
    return service.VmService(
        {},
        {
            "mounts": [],
            "claims": {"vm_workload_id": "test-vm", "vm_launch_generation": 7},
        },
    )


@pytest.mark.asyncio
async def test_failure_heartbeat_contains_only_existing_status_fields(monkeypatch):
    vm = guest()
    monkeypatch.setattr(service.time, "monotonic", lambda: vm.started + 2)
    vm.api = AsyncMock()
    await vm.report_failure()
    path, payload = vm.api.await_args.args
    assert path == "/vm/guest/test-vm/heartbeat"
    assert payload == {
        "launch_generation": 7,
        "uptime_s": 2,
        "mounts_ok": False,
        "app_unit_state": "failed",
    }


@pytest.mark.asyncio
async def test_failure_heartbeat_adds_only_the_typed_mount_failure_code(monkeypatch):
    """A typed mount refusal adds its fixed code and nothing else."""
    vm = guest()
    monkeypatch.setattr(service.time, "monotonic", lambda: vm.started + 2)
    vm.api = AsyncMock()
    await vm.report_failure("generation_stale")
    path, payload = vm.api.await_args.args
    assert path == "/vm/guest/test-vm/heartbeat"
    assert payload == {
        "launch_generation": 7,
        "uptime_s": 2,
        "mounts_ok": False,
        "app_unit_state": "failed",
        "mount_failure": "generation_stale",
    }
    # Free text (a path, a key, an exception) is never a code.
    with pytest.raises(ValueError):
        await vm.report_failure("/mnt/data: key material")


@pytest.mark.asyncio
async def test_failure_report_does_not_leak_control_exception(capsys):
    vm = guest()
    vm.api = AsyncMock(side_effect=RuntimeError("private-key-and-mount-data"))
    await vm.report_failure()
    assert "private-key-and-mount-data" not in repr(capsys.readouterr())


@pytest.mark.asyncio
async def test_failure_report_cancels_unavailable_control_within_deadline(monkeypatch):
    vm = guest()
    cancelled = asyncio.Event()

    async def unavailable(*_):
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    vm.api = unavailable
    monkeypatch.setattr(service, "FAILURE_REPORT_TIMEOUT_SECONDS", 0.01)
    await asyncio.wait_for(vm.report_failure(), 1)
    assert cancelled.is_set()


def fake_runtime(
    monkeypatch,
    *,
    activation_error=None,
    cleanup_error=None,
    registration_error=None,
    authenticated=True,
):
    events = []

    async def register():
        if authenticated:
            vm.registration = {"authenticated": True}
        if registration_error is not None:
            raise registration_error

    async def activate():
        if activation_error is not None:
            raise activation_error

    async def report():
        events.append("failed-heartbeat")

    async def cleanup():
        events.append("cleanup")
        if cleanup_error:
            raise cleanup_error

    async def command(argv):
        assert argv == ["systemctl", "--no-block", "poweroff"]
        events.append("poweroff")

    vm = SimpleNamespace(
        register=register,
        registration=None,
        activate=activate,
        report_failure=report,
        stop=cleanup,
        attestation_app=lambda: None,
        provisioning_app=lambda: None,
    )
    monkeypatch.setattr(service, "read_regular", lambda *_: b"{}")
    monkeypatch.setattr(service, "require_initial_mount_namespace", lambda: None)
    monkeypatch.setattr(service, "VmService", lambda *_: vm)
    monkeypatch.setattr(service, "install_policy", AsyncMock())
    monkeypatch.setattr(service, "command", command)
    monkeypatch.setattr(service.uvicorn, "Config", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        service.uvicorn,
        "Server",
        lambda _: SimpleNamespace(serve=AsyncMock(), should_exit=False),
    )
    return events


@pytest.mark.asyncio
@pytest.mark.parametrize("cleanup_fails", [False, True])
async def test_startup_failure_reports_before_cleanup_and_always_powers_off(
    monkeypatch, cleanup_fails, capsys
):
    events = fake_runtime(
        monkeypatch,
        activation_error=RuntimeError("private application output"),
        cleanup_error=RuntimeError("cleanup unproven") if cleanup_fails else None,
    )
    with pytest.raises(RuntimeError):
        await service.run()
    assert events == ["failed-heartbeat", "cleanup", "poweroff"]
    assert "private application output" not in repr(capsys.readouterr())


@pytest.mark.asyncio
@pytest.mark.parametrize("authenticated", [False, True])
async def test_registration_failure_always_cleans_up_and_reports_only_attested_identity(
    monkeypatch,
    authenticated,
):
    events = fake_runtime(
        monkeypatch,
        authenticated=authenticated,
        registration_error=RuntimeError("registration or local placement setup failed"),
    )
    with pytest.raises(RuntimeError):
        await service.run()
    expected = ["failed-heartbeat"] if authenticated else []
    assert events == [*expected, "cleanup", "poweroff"]


@pytest.mark.asyncio
async def test_initial_policy_failure_still_cleans_up_and_powers_off(monkeypatch):
    events = fake_runtime(monkeypatch)
    monkeypatch.setattr(
        service,
        "install_policy",
        AsyncMock(side_effect=RuntimeError("policy unavailable")),
    )
    with pytest.raises(RuntimeError):
        await service.run()
    assert events == ["cleanup", "poweroff"]


@pytest.mark.asyncio
async def test_normal_stop_does_not_report_failure(monkeypatch):
    events = fake_runtime(monkeypatch)
    await service.run()
    assert events == ["cleanup", "poweroff"]


@pytest.mark.asyncio
async def test_cancellation_cleans_up_without_false_failure(monkeypatch):
    events = fake_runtime(monkeypatch, activation_error=asyncio.CancelledError())
    with pytest.raises(asyncio.CancelledError):
        await service.run()
    assert events == ["cleanup", "poweroff"]
