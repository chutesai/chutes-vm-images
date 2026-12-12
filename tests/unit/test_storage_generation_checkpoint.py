"""The storage node advances the validator-held generation while mounted.

Every ``CHUTEFS_GENERATION_CHECKPOINT_SECONDS`` one tick leases floor+1 from ``/luks/checkpoint``,
re-inspects the header, writes the leased generation and confirms it; a failed tick never stops
serving and the next tick recovers. The header inspection, the HTTP calls and the refusal post are
stubbed.
"""

import asyncio
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from chutes_storage_node import service as storage_service
from chutes_storage_node import volume_setup
from chutes_storage_node.config import StorageNodeConfig

IDENTITY = {
    "luks_uuid": "6f3e8d2a-1b4c-4d5e-8f90-0a1b2c3d4e5f",
    "header_sha256": "a" * 64,
    "header_bytes": 16777216,
}


class _Copy:
    def __init__(self, identity):
        self.facts = SimpleNamespace(
            luks_uuid=identity["luks_uuid"],
            header_sha256=identity["header_sha256"],
            header_bytes=identity["header_bytes"],
            integrity="hmac(sha256)",
        )
        self.closed = False

    def close(self):
        self.closed = True


class _Harness:
    def __init__(self, monkeypatch, tmp_path, *, issued, disk=None, header=IDENTITY):
        self.events = []
        self.confirms = []
        self.refusals = []
        self.issued = list(issued)
        self.confirm_errors = []
        self.header = header
        self.config = SimpleNamespace(
            data_dir=str(tmp_path),
            generation_checkpoint_seconds=3600,
            server_id="storage-server",
        )
        if disk is not None:
            (tmp_path / volume_setup.GENERATION_FILE).write_text(str(disk))
        self.copies = []
        monkeypatch.setattr(storage_service, "_request_checkpoint", self._checkpoint)
        monkeypatch.setattr(volume_setup, "_inspect_header", self._inspect)
        monkeypatch.setattr(volume_setup, "_confirm", self._confirm)
        monkeypatch.setattr(volume_setup, "_report_refusal", self._refuse)
        original_read = volume_setup._read_disk_generation
        original_write = volume_setup._write_disk_generation

        def read(data_dir):
            self.events.append("read_marker")
            return original_read(data_dir)

        def write(data_dir, generation):
            self.events.append(("write_marker", generation))
            original_write(data_dir, generation)

        monkeypatch.setattr(volume_setup, "_read_disk_generation", read)
        monkeypatch.setattr(volume_setup, "_write_disk_generation", write)

    def _checkpoint(self, config):
        self.events.append("checkpoint")
        return self.issued.pop(0)

    def _inspect(self, device):
        self.events.append(("inspect", device))
        copy = _Copy(self.header)
        self.copies.append(copy)
        return copy

    def _confirm(self, config, nonce, rotated, generation, identity=None, **kwargs):
        self.events.append("confirm")
        self.confirms.append(
            dict(
                nonce=nonce,
                rotated=rotated,
                generation=generation,
                identity=identity,
                **kwargs,
            )
        )
        if self.confirm_errors:
            raise self.confirm_errors.pop(0)

    def _refuse(self, config, nonce, reason, generation, disk_generation=None):
        self.refusals.append((nonce, reason, generation, disk_generation))
        return True

    def marker(self):
        path = f"{self.config.data_dir}/{volume_setup.GENERATION_FILE}"
        try:
            with open(path) as handle:
                return int(handle.read())
        except FileNotFoundError:
            return None


def _issued(
    generation, confirmed, *, reused=False, identity=IDENTITY, nonce="checkpoint-1"
):
    return {
        "generation": generation,
        "confirmed_generation": confirmed,
        "lease_reused": reused,
        "recorded_identity": identity,
        "confirm_nonce": nonce,
    }


def test_tick_checkpoints_then_inspects_then_writes_then_confirms(
    monkeypatch, tmp_path
):
    harness = _Harness(monkeypatch, tmp_path, issued=[_issued(8, 7)], disk=7)

    assert storage_service.checkpoint_generation_once(harness.config) == 8

    assert harness.events == [
        "checkpoint",
        ("inspect", volume_setup.DEVICE),
        "read_marker",
        ("write_marker", 8),
        "confirm",
    ]
    assert harness.marker() == 8
    assert harness.confirms == [
        {
            "nonce": "checkpoint-1",
            "rotated": False,
            "generation": 8,
            # The identity block of the freshly re-inspected copy, always sent.
            "identity": IDENTITY,
            "disk_generation": 7,
            "luks_integrity": "hmac-sha256",
            "accepted_results": frozenset({"confirmed", "already_confirmed"}),
        }
    ]
    assert all(copy.closed for copy in harness.copies)
    assert harness.refusals == []


@pytest.mark.parametrize(
    "recorded",
    [
        {**IDENTITY, "header_sha256": "b" * 64},
        {**IDENTITY, "luks_uuid": "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"},
        {**IDENTITY, "header_bytes": 8388608},
        None,
    ],
)
def test_header_change_reports_under_the_checkpoint_capability_and_skips(
    monkeypatch, tmp_path, recorded
):
    harness = _Harness(
        monkeypatch, tmp_path, issued=[_issued(8, 7, identity=recorded)], disk=7
    )

    with pytest.raises(storage_service.CheckpointRefused):
        storage_service.checkpoint_generation_once(harness.config)

    assert harness.refusals == [("checkpoint-1", "checkpoint_header_changed", 8, None)]
    assert "read_marker" not in harness.events and "confirm" not in harness.events
    assert harness.marker() == 7  # nothing written
    assert all(copy.closed for copy in harness.copies)


@pytest.mark.parametrize(
    "disk,reused,reason_disk",
    [(5, False, 5), (8, False, 8), (9, False, 9), (9, True, 9)],
)
def test_generation_mismatch_is_reported_with_the_disk_value_and_never_written(
    monkeypatch, tmp_path, disk, reused, reason_disk
):
    harness = _Harness(
        monkeypatch, tmp_path, issued=[_issued(8, 7, reused=reused)], disk=disk
    )

    with pytest.raises(storage_service.CheckpointRefused):
        storage_service.checkpoint_generation_once(harness.config)

    assert harness.refusals == [
        ("checkpoint-1", "checkpoint_generation_mismatch", 8, reason_disk)
    ]
    assert harness.marker() == disk
    assert "confirm" not in harness.events


def test_policy_violating_header_is_a_header_change(monkeypatch, tmp_path):
    from chutes_guest_common import luks_policy

    harness = _Harness(monkeypatch, tmp_path, issued=[_issued(8, 7)], disk=7)

    def violating(device):
        harness.events.append(("inspect", device))
        raise luks_policy.LuksPolicyError("integrity_missing", "no integrity tags")

    monkeypatch.setattr(volume_setup, "_inspect_header", violating)

    with pytest.raises(storage_service.CheckpointRefused):
        storage_service.checkpoint_generation_once(harness.config)

    assert harness.refusals == [("checkpoint-1", "checkpoint_header_changed", 8, None)]
    assert harness.marker() == 7 and "confirm" not in harness.events


def test_unreadable_marker_is_a_generation_mismatch(monkeypatch, tmp_path):
    harness = _Harness(monkeypatch, tmp_path, issued=[_issued(8, 7)], disk=7)
    (tmp_path / volume_setup.GENERATION_FILE).write_text("not-a-number")

    with pytest.raises(storage_service.CheckpointRefused):
        storage_service.checkpoint_generation_once(harness.config)

    assert harness.refusals == [
        ("checkpoint-1", "checkpoint_generation_mismatch", 8, None)
    ]
    assert ("write_marker", 8) not in harness.events
    assert "confirm" not in harness.events
    assert all(copy.closed for copy in harness.copies)


def test_reissued_checkpoint_accepts_the_written_generation(monkeypatch, tmp_path):
    # An earlier tick wrote 8 and lost its confirm: the reissued lease accepts disk == 8.
    harness = _Harness(
        monkeypatch, tmp_path, issued=[_issued(8, 7, reused=True)], disk=8
    )

    assert storage_service.checkpoint_generation_once(harness.config) == 8

    assert harness.confirms[0]["disk_generation"] == 8
    assert harness.marker() == 8
    assert harness.refusals == []


def test_uuid_case_is_compared_canonically(monkeypatch, tmp_path):
    recorded = {**IDENTITY, "luks_uuid": IDENTITY["luks_uuid"].upper()}
    harness = _Harness(
        monkeypatch, tmp_path, issued=[_issued(8, 7, identity=recorded)], disk=7
    )
    assert storage_service.checkpoint_generation_once(harness.config) == 8


def _run_task(harness, ticks, monkeypatch):
    """Drive the real task for ``ticks`` sleeps; returns the recorded sleep durations."""
    sleeps = []

    class _Stop(Exception):
        pass

    async def _sleep(seconds):
        sleeps.append((seconds, list(harness.events)))
        if len(sleeps) > ticks:
            raise _Stop()

    async def _worker(function, *args):
        return function(*args)

    monkeypatch.setattr(storage_service.asyncio, "sleep", _sleep)
    monkeypatch.setattr(storage_service, "await_storage_worker", _worker)
    ctx = SimpleNamespace(config=harness.config)
    with pytest.raises(_Stop):
        asyncio.run(storage_service.generation_checkpoint_task(ctx))
    return sleeps


def test_first_tick_waits_one_interval(monkeypatch, tmp_path):
    harness = _Harness(monkeypatch, tmp_path, issued=[_issued(8, 7)], disk=7)

    sleeps = _run_task(harness, 1, monkeypatch)

    # The first sleep precedes any request; one interval per tick.
    assert sleeps[0] == (3600, [])
    assert [seconds for seconds, _ in sleeps] == [3600, 3600]
    assert harness.events.count("checkpoint") == 1


def test_failures_never_stop_serving(monkeypatch, tmp_path):
    # The lost confirm leaves the lease unresolved: the next tick receives it reissued.
    harness = _Harness(
        monkeypatch,
        tmp_path,
        issued=[_issued(8, 7), _issued(8, 7, reused=True)],
        disk=7,
    )
    harness.confirm_errors = [RuntimeError("validator unavailable")]
    original = storage_service._request_checkpoint
    calls = []

    def flaky(config):
        calls.append(config)
        if len(calls) == 1:
            raise ConnectionError("validator unreachable")
        return original(config)

    monkeypatch.setattr(storage_service, "_request_checkpoint", flaky)

    _run_task(harness, 3, monkeypatch)

    # Tick 1: the request fails. Tick 2: the confirm fails after the write. Tick 3: the
    # reissued lease accepts the written generation and confirms it.
    assert len(calls) == 3
    assert harness.events.count("confirm") == 2
    assert harness.confirms[-1]["disk_generation"] == 8
    assert harness.refusals == []
    assert harness.marker() == 8


def test_confirm_403_after_reattestation_recovers_at_the_next_tick(
    monkeypatch, tmp_path
):
    import httpx

    request = httpx.Request("POST", "https://validator.test/servers/x/luks/confirm")
    forbidden = httpx.HTTPStatusError(
        "403", request=request, response=httpx.Response(403, request=request)
    )
    harness = _Harness(
        monkeypatch,
        tmp_path,
        issued=[
            _issued(8, 7, nonce="on-A1"),
            _issued(8, 7, reused=True, nonce="on-A2"),
        ],
        disk=7,
    )
    harness.confirm_errors = [forbidden]

    _run_task(harness, 2, monkeypatch)

    # Tick N wrote 8 and its confirm was refused (a newer decided attestation); tick N+1's
    # reissued lease accepts the written 8 and confirms it under the new capability.
    assert [confirm["nonce"] for confirm in harness.confirms] == ["on-A1", "on-A2"]
    assert harness.confirms[1]["disk_generation"] == 8
    assert harness.marker() == 8
    assert harness.refusals == []


@pytest.mark.parametrize(
    "value,accepted",
    [
        (None, 3600),
        ("300", 300),
        ("86400", 86400),
        ("299", None),
        ("86401", None),
        ("0", None),
    ],
)
def test_interval_bounds(monkeypatch, value, accepted):
    monkeypatch.setenv("CHUTES_SERVER_ID", "storage-server")
    if value is None:
        monkeypatch.delenv("CHUTEFS_GENERATION_CHECKPOINT_SECONDS", raising=False)
    else:
        monkeypatch.setenv("CHUTEFS_GENERATION_CHECKPOINT_SECONDS", value)
    if accepted is None:
        with pytest.raises(ValidationError):
            StorageNodeConfig()
        return
    assert StorageNodeConfig().generation_checkpoint_seconds == accepted


def test_startup_schedules_the_checkpoint_task():
    import inspect

    source = inspect.getsource(storage_service.run)
    assert "asyncio.create_task(generation_checkpoint_task(ctx))" in source
