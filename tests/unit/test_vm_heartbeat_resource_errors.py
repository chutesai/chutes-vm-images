"""A heartbeat that fails for local resource exhaustion (EMFILE), or because the validator does not
answer, is retried with a bounded backoff and does not end the owner VM's service; a verdict failure
still ends it and powers the VM off.

The run tests drive the real ``run()`` with the host boundaries stubbed and a fake clock. Retries
wait 1, 2, 4, 8, 16, 30 ... s and stop at the validator's heartbeat deadline (90 s after
registration, ready or the last accepted heartbeat, or what its reply names), where the service ends.
"""

import asyncio
import base64
import errno
import itertools
import json
import os
import ssl
import subprocess
import sys
import time
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpcore
import httpx
import pytest
from chutes_agent import registration
from chutes_vm_guest import mounts, service

from chutes_guest_services.exceptions import TdxQuoteException
from chutes_guest_services.providers import base as providers_base
from chutes_guest_services.providers.tdx import TdxQuoteProvider

WORKLOAD = "owner-vm"
HEARTBEAT = f"/vm/guest/{WORKLOAD}/heartbeat"
READY = f"/vm/guest/{WORKLOAD}/ready"
VOLUME_STATE = f"/vm/guest/{WORKLOAD}/volume-state"
POWEROFF = ["systemctl", "--no-block", "poweroff"]
ACTIVE_STATE = (
    "systemctl",
    "show",
    "chutes-vm-app.service",
    "--property=ActiveState",
    "--value",
)
START = 1000.0
REGISTRATION_SECONDS = 2.0
RUNNING = {"desired_state": "running", "heartbeat_s": 30}
STOPPING = {"desired_state": "stopping", "heartbeat_s": 30}


def _chain(*errors):
    """Raise ``errors[0]``, then each next error ``from`` the one before; return the last."""
    cause = None
    for error in errors:
        try:
            raise error from cause
        except BaseException as raised:
            cause = raised
    return cause


def _network_chain(first):
    """The heartbeat client's error for a socket that failed with ``first``, chained as httpx 0.28 /
    httpcore 1.0 / anyio 4 chain it: anyio's ``OSError`` from the socket's error, httpcore's
    ``ConnectError`` re-raised by its pool ``from None`` (the socket's chain survives only as the
    context), and httpx's ``ConnectError`` from httpcore's."""
    request = httpx.Request("POST", "https://control.example" + HEARTBEAT)
    anyio_error = _chain(first, OSError("All connection attempts failed"))
    try:
        try:
            try:
                raise anyio_error
            except OSError as socket_error:
                raise httpcore.ConnectError(
                    "All connection attempts failed"
                ) from socket_error
        except httpcore.ConnectError as mapped:
            raise mapped from None
    except httpcore.ConnectError as pooled:
        return _chain(
            pooled,
            httpx.ConnectError("All connection attempts failed", request=request),
        )


def emfile():
    """The heartbeat client's error when no descriptor is left for its socket."""
    return _network_chain(OSError(errno.EMFILE, "Too many open files"))


def refused(status=403):
    request = httpx.Request("POST", "https://control.example" + HEARTBEAT)
    response = httpx.Response(status, request=request)
    return httpx.HTTPStatusError(str(status), request=request, response=response)


def refused_after_emfile():
    """A refusal raised while an EMFILE was being handled (implicit context, not its cause)."""
    return raised_while_handling_emfile(refused())


def unreachable():
    return _network_chain(
        ConnectionRefusedError(errno.ECONNREFUSED, "Connection refused")
    )


def raised_while_handling_emfile(error):
    """``error`` raised while an EMFILE was being handled (its context, not its cause)."""
    try:
        try:
            raise OSError(errno.EMFILE, "Too many open files")
        except OSError:
            raise error
    except BaseException as raised:
        return raised


def timed_out():
    request = httpx.Request("POST", "https://control.example" + HEARTBEAT)
    return httpx.ReadTimeout("timed out", request=request)


def quote_step_error(error):
    """The local evidence provider's error when the certificate-hash step of its quote fails with
    ``error``: ``chutes_guest_services.providers.base`` wraps it in the provider's
    ``AttestationException`` without ``from``."""

    def fail(_cert_path):
        raise error

    original = providers_base.compute_cert_pubkey_hash
    providers_base.compute_cert_pubkey_hash = fail
    try:
        TdxQuoteProvider()._get_cert_hash("/run/chutes-vm/identity.crt")
    except Exception as raised:
        return raised
    finally:
        providers_base.compute_cert_pubkey_hash = original
    raise AssertionError("the certificate-hash step did not fail")


class Clock:
    def __init__(self):
        self.now = START
        self.sleeps = []

    def monotonic(self):
        return self.now

    async def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


class _PeerState:
    def __init__(self, _path):
        pass

    def lock(self):
        return nullcontext()

    def load(self):
        return {"placed_config_id": None, "interface_ready": True}

    def save(self, _state):
        pass


def owner_runtime(
    monkeypatch,
    tmp_path,
    heartbeats,
    *,
    required_mount=False,
    active_state=None,
    refresh=None,
    keys_after=0,
    ready=RUNNING,
):
    """The real ``run()`` of a CPU owner VM with the host boundaries stubbed.

    ``heartbeats`` yields, per heartbeat request (failure reports excluded), an exception to raise
    or the reply. ``active_state`` yields per steady-state ``systemctl show ... ActiveState`` call
    an exception or the output (default ``active``; the check after the application's start always
    finds it active). ``refresh`` is the re-attestation (default: succeeds).
    ``required_mount`` adds a required persistent mount whose owner keys arrive after
    ``keys_after`` accepted waiting heartbeats.
    """
    for name in tuple(os.environ):
        if name.startswith(("CHUTES_", "TLS_")):
            monkeypatch.delenv(name)
    clock = Clock()
    events = []
    ca = tmp_path / "validator-ca.pem"
    ca.touch()
    claims = {
        "schema": "chutes.td-launch-reservation",
        "version": 4,
        "role": "vm",
        "compute_type": "cpu",
        "reservation_id": "00000000-0000-4000-8000-000000000001",
        "server_id": "vm-test",
        "launch_nonce": base64.b64encode(b"n" * 32).decode(),
        "release_target_sha256": "a" * 64,
        "boot_generation": 2,
        "image_sha256": "b" * 64,
        "image_version": "test",
        "profile_id": "owner-tdx",
        "tee_type": "tdx",
        "vm_workload_id": WORKLOAD,
        "vm_launch_generation": 3,
        "allow_external_egress": False,
    }
    declared = (
        [{"kind": "persistent", "required": True, "name": "data"}]
        if required_mount
        else []
    )
    instance = service.VmService(
        {
            "managed_control_url": "https://control.example",
            "api_ca_path": str(ca),
            "ssh_enabled": False,
            "mount_key_timeout_seconds": 1800,
        },
        {
            "claims": claims,
            "mounts": declared,
            "launch_reservation": claims["reservation_id"] + ".test",
            "envelope": {"claims_sha256": "c" * 64},
            "endpoints": {},
        },
    )
    prepared = asyncio.Event()

    async def prepare(_volume_state):
        events.append("prepare")
        await prepared.wait()
        return []

    async def healthy():
        return True

    async def mounts_stop():
        events.append("mounts.stop")

    instance.mounts = SimpleNamespace(
        prepare=prepare, healthy=healthy, stop=mounts_stop, keys={}
    )
    if not required_mount:
        prepared.set()
    instance.attestation_app = lambda: None
    instance.provisioning_app = lambda: None
    refreshes = []

    async def refresh_attestation():
        refreshes.append(clock.now)
        if refresh is not None:
            await refresh()

    instance.refresh_attestation = refresh_attestation
    heartbeats = iter(heartbeats)
    accepted = {"waiting": 0}
    calls = []

    async def api(path, body):
        if path == HEARTBEAT and body["app_unit_state"] == "failed":
            events.append("failure-report")
            return {}
        calls.append((path, body.get("app_unit_state"), clock.now))
        if path == VOLUME_STATE:
            return {
                "volumes": {"data": {"confirmed_generation": 0, "luks_pinned": False}}
            }
        if path == READY:
            return ready
        outcome = next(heartbeats)
        if isinstance(outcome, BaseException):
            raise outcome
        if body["app_unit_state"] == "inactive":
            accepted["waiting"] += 1
            if accepted["waiting"] >= keys_after:
                instance.keys_ready.set()
        if body["app_unit_state"] == "activating":
            prepared.set()
        return outcome

    instance.api = api
    states = iter(active_state or ())
    checks = []

    async def command(argv, *_args, **_kwargs):
        argv = list(argv)
        events.append(argv)
        if tuple(argv) == ACTIVE_STATE:
            checks.append(clock.now)
            if len(checks) == 1:
                return b"active\n"
            state = next(states, b"active\n")
            if isinstance(state, BaseException):
                raise state
            return state
        if argv[-1] == "--property=User,NoNewPrivileges,CapabilityBoundingSet":
            return b"User=chutes-vm-app\nNoNewPrivileges=yes\nCapabilityBoundingSet=\n"
        return b""

    async def register_once(config, *_):
        clock.now += REGISTRATION_SECONDS
        return {"server_id": config.server_id}

    real_wait_for = asyncio.wait_for

    async def wait_for(awaitable, timeout):
        # The owner-key wait: a wait that times out stands for ``timeout`` seconds.
        if not instance.keys_ready.is_set():
            awaitable.close()
            clock.now += timeout
            raise asyncio.TimeoutError
        return await real_wait_for(awaitable, timeout)

    monkeypatch.setattr(
        service, "time", SimpleNamespace(monotonic=clock.monotonic, time=time.time)
    )
    monkeypatch.setattr(service.asyncio, "sleep", clock.sleep)
    monkeypatch.setattr(service.asyncio, "wait_for", wait_for)
    monkeypatch.setattr(service, "PREPARE_HEARTBEAT_SECONDS", 0.01)
    monkeypatch.setattr(service, "command", command)
    monkeypatch.setattr(mounts, "command", command)
    monkeypatch.setattr(service, "install_policy", AsyncMock())
    monkeypatch.setattr(service, "startup_status", lambda _stage: None)
    monkeypatch.setattr(service, "require_initial_mount_namespace", lambda: None)
    monkeypatch.setattr(service, "read_regular", lambda _path, _limit: b"{}")
    monkeypatch.setattr(service, "VmService", lambda _measured, _verified: instance)
    monkeypatch.setattr(
        service, "generate_identity", lambda _directory, _server_id: "d" * 64
    )
    monkeypatch.setattr(service, "create_owner_store", lambda _root, _placement: None)
    monkeypatch.setattr("chutes_guest_common.wg_peer_state.PeerState", _PeerState)
    monkeypatch.setattr(registration, "register_once", register_once)
    monkeypatch.setattr(
        service,
        "uvicorn",
        SimpleNamespace(
            Config=lambda *_args, **_kwargs: None,
            Server=lambda _config: SimpleNamespace(
                serve=AsyncMock(), should_exit=False
            ),
        ),
    )
    return SimpleNamespace(
        clock=clock, events=events, calls=calls, refreshes=refreshes, instance=instance
    )


def heartbeat_times(runtime, state=None):
    return [
        at
        for path, unit_state, at in runtime.calls
        if path == HEARTBEAT and (state is None or unit_state == state)
    ]


def ending(runtime):
    """What ran after the service loop ended: failure report (if any), app stop, poweroff."""
    tail = [
        event
        for event in runtime.events
        if event in ("failure-report", "mounts.stop", POWEROFF)
        or event == ["systemctl", "stop", "chutes-vm-app.service"]
    ]
    return tail


STOPPED = [["systemctl", "stop", "chutes-vm-app.service"], "mounts.stop", POWEROFF]


@pytest.mark.asyncio
async def test_a_heartbeat_that_hits_emfile_is_retried_with_backoff_and_the_service_continues(
    monkeypatch, tmp_path
):
    runtime = owner_runtime(
        monkeypatch,
        tmp_path,
        [emfile(), emfile(), emfile(), RUNNING, RUNNING, STOPPING],
    )
    await service.run()
    ready = START + REGISTRATION_SECONDS
    # 30 s to the first heartbeat, three resource errors retried after 1, 2 and 4 s, then the
    # ordinary 30 s cadence until the validator answers "stopping".
    assert runtime.clock.sleeps == [30, 1, 2, 4, 30, 30]
    assert heartbeat_times(runtime) == [
        ready + 30,
        ready + 31,
        ready + 33,
        ready + 37,
        ready + 67,
        ready + 97,
    ]
    # Every attempt re-ran the re-attestation and the service check before its heartbeat.
    assert runtime.refreshes == heartbeat_times(runtime)
    # One check after the application's start, then one per attempt.
    assert [event for event in runtime.events if tuple(event) == ACTIVE_STATE] == [
        list(ACTIVE_STATE)
    ] * 7
    # No failure: the service ended on the validator's verdict, then stopped and powered off.
    assert ending(runtime) == STOPPED


@pytest.mark.asyncio
async def test_a_resource_error_until_the_validator_deadline_ends_the_service_and_powers_off(
    monkeypatch, tmp_path
):
    runtime = owner_runtime(monkeypatch, tmp_path, itertools.repeat(emfile()))
    with pytest.raises(httpx.ConnectError):
        await service.run()
    ready = START + REGISTRATION_SECONDS
    # The ready moved the validator's deadline to ready + 90 s. The last wait is cut to the
    # deadline and no retry starts there: the error is raised at the deadline.
    assert runtime.clock.sleeps == [30, 1, 2, 4, 8, 16, 29]
    assert heartbeat_times(runtime) == [
        ready + 30,
        ready + 31,
        ready + 33,
        ready + 37,
        ready + 45,
        ready + 61,
    ]
    assert runtime.clock.now == ready + 90
    assert ending(runtime) == ["failure-report", *STOPPED]


@pytest.mark.asyncio
async def test_an_emfile_in_the_service_check_is_retried(monkeypatch, tmp_path):
    runtime = owner_runtime(
        monkeypatch,
        tmp_path,
        [RUNNING, STOPPING],
        active_state=[OSError(errno.EMFILE, "Too many open files")],
    )
    await service.run()
    ready = START + REGISTRATION_SECONDS
    assert runtime.clock.sleeps == [30, 1, 30]
    # The failed attempt sent no heartbeat; the retry re-ran the check and sent it.
    assert heartbeat_times(runtime) == [ready + 31, ready + 61]
    assert ending(runtime) == STOPPED


@pytest.mark.asyncio
async def test_an_emfile_while_waiting_for_owner_keys_is_retried(monkeypatch, tmp_path):
    runtime = owner_runtime(
        monkeypatch,
        tmp_path,
        [emfile(), emfile(), RUNNING, RUNNING, STOPPING],
        required_mount=True,
        keys_after=1,
    )
    await service.run()
    registered = START
    waiting = heartbeat_times(runtime, "inactive")
    # The first 30 s key wait timed out; its heartbeat was retried after 1 and 2 s and accepted,
    # the owner keys arrived, mounts were prepared and the VM ran until "stopping".
    assert waiting == [registered + 32, registered + 33, registered + 35]
    assert runtime.clock.sleeps[:2] == [1, 2]
    assert "prepare" in runtime.events
    assert ending(runtime) == STOPPED


@pytest.mark.asyncio
async def test_an_emfile_until_the_registration_deadline_while_waiting_for_keys_powers_off(
    monkeypatch, tmp_path
):
    runtime = owner_runtime(
        monkeypatch,
        tmp_path,
        itertools.repeat(emfile()),
        required_mount=True,
        keys_after=1,
    )
    with pytest.raises(httpx.ConnectError):
        await service.run()
    # Registration was sent at START (its reply came 2 s later): the validator's deadline is
    # START + 90, and no retry starts at or after it.
    waiting = heartbeat_times(runtime, "inactive")
    assert waiting == [
        START + 32,
        START + 33,
        START + 35,
        START + 39,
        START + 47,
        START + 63,
    ]
    assert runtime.clock.sleeps == [1, 2, 4, 8, 16, 27]
    assert runtime.clock.now == START + 90
    assert ending(runtime) == ["failure-report", *STOPPED]


@pytest.mark.asyncio
async def test_an_emfile_while_mounts_are_prepared_is_retried(monkeypatch, tmp_path):
    runtime = owner_runtime(
        monkeypatch,
        tmp_path,
        [RUNNING, emfile(), emfile(), RUNNING, STOPPING],
        required_mount=True,
        keys_after=1,
    )
    await service.run()
    activating = heartbeat_times(runtime, "activating")
    # Three attempts of one preparation heartbeat (retried after 1 and 2 s); the preparation then
    # finished and the VM became ready.
    assert len(activating) == 3
    assert activating[1] - activating[0] == 1 and activating[2] - activating[1] == 2
    assert any(path == READY for path, _, _ in runtime.calls)
    assert ending(runtime) == STOPPED


def _refresh_refused():
    async def refresh():
        raise refused()

    return refresh


def _refresh_quote_failed():
    async def refresh():
        raise quote_step_error(
            subprocess.CalledProcessError(1, ["openssl", "x509"], b"", b"bad")
        )

    return refresh


VERDICTS = {
    # The validator answers that the VM must stop: the loop ends and the VM powers off.
    "stopping": dict(heartbeats=[STOPPING], raises=None, report=False),
    "refused": dict(heartbeats=[refused()], raises=httpx.HTTPStatusError, report=True),
    "refused-after-an-emfile": dict(
        heartbeats=[refused_after_emfile()], raises=httpx.HTTPStatusError, report=True
    ),
    "reattestation-refused": dict(
        heartbeats=[],
        refresh=_refresh_refused(),
        raises=httpx.HTTPStatusError,
        report=True,
    ),
    # The quote step failing for another reason than exhaustion.
    "reattestation-quote-failed": dict(
        heartbeats=[],
        refresh=_refresh_quote_failed(),
        raises=TdxQuoteException,
        report=True,
    ),
    "service-inactive": dict(
        heartbeats=[], active_state=[b"failed\n"], raises=RuntimeError, report=True
    ),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("verdict", sorted(VERDICTS))
async def test_a_verdict_failure_still_ends_the_service_at_once_and_powers_off(
    monkeypatch, tmp_path, verdict
):
    case = VERDICTS[verdict]
    runtime = owner_runtime(
        monkeypatch,
        tmp_path,
        case["heartbeats"],
        refresh=case.get("refresh"),
        active_state=case.get("active_state"),
    )
    if case["raises"] is None:
        await service.run()
    else:
        with pytest.raises(case["raises"]):
            await service.run()
    # No retry: the only wait is the 30 s heartbeat interval before the one attempt.
    assert runtime.clock.sleeps == [30]
    assert len(runtime.refreshes) == 1
    assert ending(runtime) == (["failure-report"] if case["report"] else []) + STOPPED


NO_ANSWER = {
    "bad-gateway": lambda: refused(502),
    "unavailable": lambda: refused(503),
    "too-many-requests": lambda: refused(429),
    "unreachable": unreachable,
    "timed-out": timed_out,
}


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", sorted(NO_ANSWER))
async def test_a_validator_that_does_not_answer_is_waited_for(
    monkeypatch, tmp_path, answer
):
    away = [NO_ANSWER[answer]() for _ in range(4)]
    runtime = owner_runtime(monkeypatch, tmp_path, [*away, RUNNING, STOPPING])
    await service.run()
    assert runtime.clock.sleeps == [30, 1, 2, 4, 8, 30]
    assert ending(runtime) == STOPPED


@pytest.mark.asyncio
async def test_a_reattestation_the_validator_does_not_answer_is_waited_for(
    monkeypatch, tmp_path
):
    failures = [refused(502), unreachable()]

    async def refresh():
        if failures:
            raise failures.pop()

    runtime = owner_runtime(monkeypatch, tmp_path, [RUNNING, STOPPING], refresh=refresh)
    await service.run()
    assert runtime.clock.sleeps == [30, 1, 2, 30]
    assert ending(runtime) == STOPPED


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "named, seconds",
    [
        (None, 90),
        (600, 600),
        (900, 900),
        (86400, 900),
        (5, 90),
        ("900", 90),
        (True, 90),
    ],
)
async def test_the_vm_powers_off_at_the_deadline_the_validator_named(
    monkeypatch, tmp_path, named, seconds
):
    reply = RUNNING if named is None else {**RUNNING, "heartbeat_deadline_s": named}
    runtime = owner_runtime(
        monkeypatch, tmp_path, itertools.repeat(refused(502)), ready=reply
    )
    with pytest.raises(httpx.HTTPStatusError):
        await service.run()
    assert runtime.clock.now == START + REGISTRATION_SECONDS + seconds
    assert ending(runtime) == ["failure-report", *STOPPED]


@pytest.mark.asyncio
async def test_a_refusal_after_an_outage_ends_the_service_at_once(
    monkeypatch, tmp_path
):
    runtime = owner_runtime(
        monkeypatch,
        tmp_path,
        [refused(502), unreachable(), refused(403)],
        ready={**RUNNING, "heartbeat_deadline_s": 900},
    )
    with pytest.raises(httpx.HTTPStatusError):
        await service.run()
    assert runtime.clock.sleeps == [30, 1, 2]
    assert ending(runtime) == ["failure-report", *STOPPED]


@pytest.mark.asyncio
async def test_each_accepted_heartbeat_moves_the_retry_bound(monkeypatch, tmp_path):
    runtime = owner_runtime(
        monkeypatch,
        tmp_path,
        [RUNNING, RUNNING, RUNNING, emfile(), RUNNING, STOPPING],
    )
    await service.run()
    ready = START + REGISTRATION_SECONDS
    # The EMFILE at ready + 120 is past the ready's bound (ready + 90); the heartbeat accepted at
    # ready + 90 moved it to ready + 180, so it is retried.
    assert runtime.clock.sleeps == [30, 30, 30, 30, 1, 30]
    assert heartbeat_times(runtime) == [
        ready + 30,
        ready + 60,
        ready + 90,
        ready + 120,
        ready + 121,
        ready + 151,
    ]
    assert ending(runtime) == STOPPED


@pytest.mark.asyncio
async def test_an_emfile_in_the_quote_step_of_a_due_reattestation_is_retried(
    monkeypatch, tmp_path
):
    failures = [quote_step_error(OSError(errno.EMFILE, "Too many open files"))]

    async def refresh():
        if failures:
            raise failures.pop()

    runtime = owner_runtime(monkeypatch, tmp_path, [RUNNING, STOPPING], refresh=refresh)
    await service.run()
    ready = START + REGISTRATION_SECONDS
    # The re-attestation's quote could not run its openssl children (no descriptor): retried after
    # 1 s with the checks, then the ordinary cadence.
    assert runtime.clock.sleeps == [30, 1, 30]
    assert runtime.refreshes == [ready + 30, ready + 31, ready + 61]
    assert heartbeat_times(runtime) == [ready + 31, ready + 61]
    assert ending(runtime) == STOPPED


def _failing_mount_check(monkeypatch, runtime, verdicts, stop_failures):
    """The steady-state mount check answers ``verdicts`` in turn; the first ``stop_failures``
    application stops fail with EMFILE before reaching ``systemctl``."""
    verdicts = iter(verdicts)
    checks = []

    async def healthy():
        checks.append(next(verdicts))
        return checks[-1]

    runtime.instance.mounts.healthy = healthy
    ordinary = service.command
    failures = [stop_failures]

    async def command(argv, *args, **kwargs):
        if list(argv) == ["systemctl", "stop", "chutes-vm-app.service"] and failures[0]:
            failures[0] -= 1
            raise OSError(errno.EMFILE, "Too many open files")
        return await ordinary(argv, *args, **kwargs)

    monkeypatch.setattr(service, "command", command)
    monkeypatch.setattr(mounts, "command", command)
    return checks


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "verdicts",
    [[False, True, True], [False, False]],
    ids=["healthy-later", "still-failed"],
)
async def test_a_failed_mount_check_is_not_retried_when_its_application_stop_hits_emfile(
    monkeypatch, tmp_path, verdicts
):
    runtime = owner_runtime(monkeypatch, tmp_path, [RUNNING, RUNNING, STOPPING])
    checks = _failing_mount_check(monkeypatch, runtime, verdicts, stop_failures=1)
    with pytest.raises(OSError) as raised:
        await service.run()
    assert raised.value.errno == errno.EMFILE
    # The failed check is a verdict: no retry and no second check, then the failure report, the
    # stop and the poweroff.
    assert checks == [False]
    assert runtime.clock.sleeps == [30]
    assert heartbeat_times(runtime) == []
    assert ending(runtime) == ["failure-report", *STOPPED]


@pytest.mark.asyncio
async def test_a_failed_mount_check_stops_the_application_and_reports_it(
    monkeypatch, tmp_path
):
    runtime = owner_runtime(monkeypatch, tmp_path, [])
    checks = _failing_mount_check(monkeypatch, runtime, [False], stop_failures=0)
    await service.run()
    # The application stop, then the heartbeat reporting the failed mounts (the
    # stub's "failure-report"), whose reply ends the loop; then the stop and the poweroff.
    assert checks == [False]
    assert runtime.clock.sleeps == [30]
    assert ending(runtime) == [
        ["systemctl", "stop", "chutes-vm-app.service"],
        "failure-report",
        *STOPPED,
    ]


def _bare_service(deadline_in):
    instance = service.VmService.__new__(service.VmService)
    instance.heartbeat_deadline = time.monotonic() + deadline_in
    return instance


@pytest.mark.asyncio
async def test_a_retry_still_running_at_the_deadline_is_cut_off_there(monkeypatch):
    # Real time, scaled: the first retry starts 0.05 s after the first EMFILE, 0.5 s before the
    # deadline, and never finishes on its own.
    monkeypatch.setattr(service, "HEARTBEAT_RETRY_FIRST_SECONDS", 0.05)
    instance = _bare_service(0.5)
    deadline = instance.heartbeat_deadline
    first = emfile()
    starts, cancelled = [], []

    async def attempt():
        starts.append(time.monotonic())
        if len(starts) == 1:
            raise first
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.append(time.monotonic())
            raise

    with pytest.raises(httpx.ConnectError) as raised:
        await asyncio.wait_for(instance.retry_until_deadline(attempt), timeout=3)
    ended = time.monotonic()
    assert raised.value is first
    assert len(starts) == 2 and starts[1] < deadline
    # Cut off at the deadline, not later.
    assert len(cancelled) == 1 and cancelled[0] >= deadline - 0.01
    assert ended - deadline < 0.5
    assert instance.heartbeat_deadline == deadline


@pytest.mark.asyncio
async def test_a_retry_that_would_succeed_only_after_the_deadline_is_not_accepted(
    monkeypatch,
):
    monkeypatch.setattr(service, "HEARTBEAT_RETRY_FIRST_SECONDS", 0.05)
    instance = _bare_service(0.3)
    deadline = instance.heartbeat_deadline
    attempts = []

    async def attempt():
        attempts.append(time.monotonic())
        if len(attempts) == 1:
            raise emfile()
        await asyncio.sleep(0.6)
        # What an accepted heartbeat does (VmService.heartbeat).
        instance.heartbeat_deadline = (
            time.monotonic() + service.HEARTBEAT_DEADLINE_SECONDS
        )
        return RUNNING

    with pytest.raises(httpx.ConnectError):
        await asyncio.wait_for(instance.retry_until_deadline(attempt), timeout=3)
    assert len(attempts) == 2
    # The late success never happened: the bound was not renewed past the deadline.
    assert instance.heartbeat_deadline == deadline


def _shape(error):
    """``error``'s chain as ``[module.Type, errno]`` pairs, following each ``__cause__`` and, where
    there is none, the ``__context__``."""
    shape = []
    while error is not None:
        kind = type(error)
        shape.append(
            [
                f"{kind.__module__.split('.')[0]}.{kind.__name__}",
                getattr(error, "errno", None),
            ]
        )
        error = error.__cause__ if error.__cause__ is not None else error.__context__
    return shape


_REAL_EXHAUSTION_CHILD = r"""
import asyncio, json, os, resource, socket, ssl, sys
import certifi
import httpx
from chutes_vm_guest.service import is_resource_error
from chutes_guest_services.providers.snp import SnpQuoteProvider
from chutes_guest_services.providers.tdx import TdxQuoteProvider

def shape(error):
    result = []
    while error is not None:
        kind = type(error)
        result.append([f"{kind.__module__.split('.')[0]}.{kind.__name__}", getattr(error, "errno", None)])
        error = error.__cause__ if error.__cause__ is not None else error.__context__
    return result

ca = certifi.where()
listener = socket.socket(); listener.bind(("127.0.0.1", 0)); listener.listen()
url = "http://127.0.0.1:%d" % listener.getsockname()[1]
# The measured control URL may name a host: its resolution needs descriptors too.
named_url = "http://localhost:%d" % listener.getsockname()[1]
results = {}

def fill():
    held = []
    try:
        while True:
            held.append(os.open(os.devnull, os.O_RDONLY))
    except OSError:
        pass
    return held

async def main():
    for warm in (url, named_url):
        async with httpx.AsyncClient(base_url=warm, timeout=0.5) as client:
            try:
                await client.post("/warm", json={})
            except httpx.HTTPError:
                pass
    # A small soft limit keeps fill() short.
    _, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (len(os.listdir("/proc/self/fd")) + 32, hard))
    async with httpx.AsyncClient(base_url=url, timeout=5) as client:
        held = fill()
        try:
            await client.post("/heartbeat", json={})
        except Exception as exc:
            results["heartbeat-socket"] = [type(exc).__name__, is_resource_error(exc)]
            results["heartbeat-socket-chain"] = shape(exc)
        for fd in held:
            os.close(fd)
    async with httpx.AsyncClient(base_url=named_url, timeout=5) as client:
        held = fill()
        try:
            await client.post("/heartbeat", json={})
        except Exception as exc:
            results["heartbeat-resolution"] = [type(exc).__name__, is_resource_error(exc)]
            results["heartbeat-resolution-chain"] = shape(exc)
        for fd in held:
            os.close(fd)
    held = fill()
    try:
        ssl.create_default_context(cafile=ca)
    except Exception as exc:
        results["tls-context"] = [type(exc).__name__, is_resource_error(exc)]
    try:
        process = await asyncio.create_subprocess_exec("true", stdout=asyncio.subprocess.PIPE)
        await process.communicate()
    except Exception as exc:
        results["systemctl-spawn"] = [type(exc).__name__, is_resource_error(exc)]
    # A due re-attestation's quote: its certificate-hash step runs two openssl children.
    for name, provider in (("quote-tdx", TdxQuoteProvider()), ("quote-snp", SnpQuoteProvider())):
        try:
            await provider.get_quote("0" * 64, cert_path=ca)
        except Exception as exc:
            results[name] = [type(exc).__name__, is_resource_error(exc)]
    for fd in held:
        os.close(fd)

asyncio.run(main())
print(json.dumps(results))
"""


def test_real_resource_exhaustion_is_classified():
    """Under a real descriptor limit (a child process) the heartbeat client's socket, its name
    resolution, its TLS context, the ``systemctl`` spawn and the TDX and SEV-SNP quote providers'
    certificate-hash step each fail with an error ``is_resource_error`` recognises, and the client's
    socket error has the chain the run tests above raise (``emfile()``)."""
    result = subprocess.run(
        [sys.executable, "-c", _REAL_EXHAUSTION_CHILD],
        capture_output=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr.decode()[-2000:]
    assert json.loads(result.stdout) == {
        "heartbeat-socket": ["ConnectError", True],
        "heartbeat-socket-chain": _shape(emfile()),
        "heartbeat-resolution": ["ConnectError", True],
        # getaddrinfo's EAI_SYSTEM is the OSError; httpcore maps it to its ConnectError.
        "heartbeat-resolution-chain": [
            ["httpx.ConnectError", None],
            ["httpcore.ConnectError", None],
            ["builtins.OSError", errno.EMFILE],
        ],
        "tls-context": ["OSError", True],
        "systemctl-spawn": ["OSError", True],
        "quote-tdx": ["TdxQuoteException", True],
        "quote-snp": ["SnpQuoteException", True],
    }
    assert _shape(emfile()) == [
        ["httpx.ConnectError", None],
        ["httpcore.ConnectError", None],
        ["builtins.OSError", None],
        ["builtins.OSError", errno.EMFILE],
    ]


@pytest.mark.parametrize(
    "error, expected",
    [
        (emfile(), True),
        (OSError(errno.ENFILE, "file table overflow"), True),
        (OSError(errno.ENOBUFS, "no buffer space"), True),
        (OSError(errno.ENOMEM, "cannot allocate memory"), True),
        (ExceptionGroup("attempts", [OSError(errno.EMFILE, "x")] * 2), True),
        # A failed check raised from an EMFILE (its explicit cause) could not run: retried.
        (_chain(OSError(errno.EMFILE, "x"), RuntimeError("check could not run")), True),
        (refused(), False),
        (refused_after_emfile(), False),
        # A failed check merely raised while an EMFILE was handled is a failed check.
        (raised_while_handling_emfile(RuntimeError("GPU deviates")), False),
        (
            ExceptionGroup(
                "attempts",
                [
                    OSError(errno.EMFILE, "x"),
                    ConnectionRefusedError(errno.ECONNREFUSED, "y"),
                ],
            ),
            False,
        ),
        (unreachable(), False),
        (timed_out(), False),
        # The quote step of a due re-attestation: the provider wraps the step's
        # error without ``from``; exhaustion there is a resource error, any other failure is not.
        (quote_step_error(OSError(errno.EMFILE, "Too many open files")), True),
        (quote_step_error(subprocess.CalledProcessError(1, ["openssl"])), False),
        (RuntimeError("required VM service is not active"), False),
        # OpenSSL's error code, not an errno.
        (ssl.SSLError(errno.EMFILE, "an SSL error numbered 24"), False),
    ],
)
def test_only_resource_exhaustion_is_a_resource_error(error, expected):
    assert service.is_resource_error(error) is expected
