"""Adversarial storage-target tests for assignment, capacity, and hash receipts."""

import asyncio
import base64
import builtins
import errno
import hashlib
import json
import os
import subprocess
import sys
import textwrap
import threading
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException, status
from httpx import ASGITransport, AsyncClient

from chutes_storage_node import crypto
from chutes_storage_node import publication as storage_publication
from chutes_storage_node import recovery as storage_recovery
from chutes_storage_node import router as storage_router
from chutes_storage_node import service as storage_service
from chutes_storage_node.router import (
    SourceIntegrityError,
    StorageNodeContext,
    _iter_to_async,
    _write_async,
    build_app,
    replicate_object,
)
from chutes_storage_node.service import (
    _drain_service_tasks,
    _execute_erase_task,
    _execute_repair_task,
    _publish_inventory_page,
    _publish_model_inventory_page,
    _recover_pending_replications,
)
from chutes_storage_node.store import ContentStore
from chutes_storage_node.tracker import StorageTracker
from chutes_storage_node.worker import await_storage_worker

VOLUME_ID = "9f0c6b3c-2f4c-4b8e-9d55-0a6f3c1e7b21"
OBJECT_ID = "3d6f1a2b-7c8e-4f90-a1b2-c3d4e5f60718"
OBJECT_A = "1a2b3c4d-5e6f-4a7b-8c9d-0e1f2a3b4c5d"
OBJECT_B = "2b3c4d5e-6f7a-4b8c-9d0e-1f2a3b4c5d6e"
OBJECT_C = "3c4d5e6f-7a8b-4c9d-8e1f-2a3b4c5d6e7f"
OLD_OBJECT_ID = "4d5e6f7a-8b9c-4d0e-9f2a-3b4c5d6e7f80"
OTHER_OBJECT_ID = "5e6f7a8b-9c0d-4e1f-8a3b-4c5d6e7f8091"
CFS2_OBJECT_ID = "6f7a8b9c-0d1e-4f2a-9b4c-5d6e7f8091a2"
GRANT = "put-grant"
CAPABILITY = "one-use-capability"
GENERATION = "generation-1"


class RecordingTracker:
    def __init__(
        self,
        *,
        projected_size_bytes=0,
        authorization_error=None,
        consume_error=None,
        complete_error=None,
        binding_overrides=None,
    ):
        self.storage_incarnation = str(uuid.uuid4())
        self.projected_size_bytes = projected_size_bytes
        self.authorization_error = authorization_error
        self.consume_error = consume_error
        self.complete_error = complete_error
        self.binding_overrides = binding_overrides or {}
        self.receipts = []
        self.completed = []
        self.failed = []
        self.consumed = set()
        self.model_pages = []
        self.inventory_pages = []
        self.erase_results = []
        self.erase_tasks = []
        self.salt = base64.b64encode(b"s" * 32).decode()
        self.volume_key = base64.b64encode(b"k" * 32).decode()
        self.authority_events = []

    async def verify_grant(
        self,
        grant,
        volume_id,
        op,
        *,
        object_id=None,
        generation=None,
    ):
        self.authority_events.append(("grant", object_id, generation))
        return {
            "ok": grant == GRANT and volume_id == VOLUME_ID and op == "put",
            "volume_id": volume_id,
            "object_id": object_id,
            "generation": generation,
            "ops": [op],
        }

    async def replica_authorization(self, object_id):
        self.authority_events.append(("authorization", object_id))
        if self.authorization_error is not None:
            raise self.authorization_error
        assert object_id == OBJECT_ID
        return {
            "object_id": object_id,
            "volume_id": VOLUME_ID,
            "generation": GENERATION,
            "placement_status": "pending",
            "lifecycle_state": "pending",
            "storage_incarnation": self.storage_incarnation,
            "projected_size_bytes": self.projected_size_bytes,
            "salt": self.salt,
            "ciphertext_sha256": None,
            "pending_deadline": None,
        }

    async def announce_replicas(self, placements):
        self.receipts.extend(placements)
        return len(placements)

    async def announce_models(
        self, disk_free_gb, snapshot_id, page_index, holdings, complete
    ):
        self.model_pages.append(
            (disk_free_gb, snapshot_id, page_index, holdings, complete)
        )
        return {"recorded": len(holdings), "complete": complete}

    async def consume_replication_capability(self, capability, source_signature):
        if self.consume_error is not None:
            raise self.consume_error
        if capability in self.consumed:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="already consumed",
            )
        assert source_signature == "attested-source-signature"
        self.consumed.add(capability)
        binding = {
            "capability_id": "capability-id",
            "object_id": OBJECT_ID,
            "volume_id": VOLUME_ID,
            "source_server_id": "storage-source",
            "source_cert_pubkey_hash": "a" * 64,
            "source_storage_incarnation": str(uuid.uuid4()),
            "target_server_id": "storage-target",
            "target_cert_pubkey_hash": "b" * 64,
            "target_storage_incarnation": self.storage_incarnation,
            "target_placement_id": "placement-id",
            "target_placement_attempt": 2,
            "expected_ciphertext_sha256": self.expected_sha256,
            "expected_ciphertext_size_bytes": self.expected_size,
            "expires_at": "2026-07-13T12:00:00+00:00",
            "transfer_deadline": "2026-07-13T13:00:00+00:00",
        }
        binding.update(self.binding_overrides)
        return binding

    async def complete_replication_capability(
        self, capability, ciphertext_sha256, ciphertext_size_bytes
    ):
        if self.complete_error is not None:
            raise self.complete_error
        self.completed.append((capability, ciphertext_sha256, ciphertext_size_bytes))
        return True

    async def fail_replication_capability(self, capability, error):
        self.failed.append((capability, error))
        return True

    async def fetch_volume_key(self, volume_id):
        assert volume_id == VOLUME_ID
        return self.volume_key

    async def object_replicas(self, object_id):
        assert object_id == OBJECT_ID
        return []

    async def record_inventory_page(self, snapshot_id, entries, complete):
        self.inventory_pages.append((snapshot_id, entries, complete))
        return {
            "snapshot_id": snapshot_id,
            "recorded": len(entries),
            "erase_tasks_enqueued": 0,
            "complete": complete,
        }

    async def claim_erase_tasks(self, limit=25):
        return self.erase_tasks[:limit]

    async def record_erase_result(
        self,
        task_id,
        *,
        erased,
        file_was_present=None,
        error=None,
    ):
        self.erase_results.append((task_id, erased, file_was_present, error))
        return True


def _context(
    tmp_path,
    tracker,
    *,
    min_free_disk_gb=0,
    max_object_bytes=1024**3,
):
    data_dir = tmp_path / "chutefs"
    store = ContentStore(
        str(data_dir),
        str(data_dir / "models"),
        str(data_dir / "objects"),
    )
    config = SimpleNamespace(
        server_id="storage-target",
        data_dir=str(data_dir),
        cert_path="/unused/storage.crt",
        max_concurrent_ensures=1,
        min_free_disk_gb=min_free_disk_gb,
        key_cache_ttl_seconds=3600,
        max_object_bytes=max_object_bytes,
        key_cache_max_entries=256,
        inventory_page_size=250,
        model_cache_max_bytes=100 * 1024**3,
        stale_staging_seconds=24 * 3600,
        running_image_sha256="a" * 64,
        running_image_version="1.7.0",
        running_release_id="release-1",
        process_incarnation="launcher-instance",
    )
    return StorageNodeContext(config, store, tracker)


class CertRebindTracker(RecordingTracker):
    def __init__(
        self,
        *,
        new_hash,
        lose_first_response=False,
        outcome_by_object_id=None,
        response_mutator=None,
    ):
        super().__init__()
        self.new_hash = new_hash
        self.lose_first_response = lose_first_response
        self.outcome_by_object_id = outcome_by_object_id or {}
        self.response_mutator = response_mutator
        self.rebind_calls = []

    async def rebind_replica_certificates(
        self,
        request_id,
        old_cert_pubkey_hash,
        placements,
    ):
        self.rebind_calls.append(
            {
                "request_id": request_id,
                "old_cert_pubkey_hash": old_cert_pubkey_hash,
                "placements": placements,
            }
        )
        if self.lose_first_response and len(self.rebind_calls) == 1:
            raise ConnectionError("accepted response lost")
        outcomes = [
            {
                "object_id": item["object_id"],
                "outcome": self.outcome_by_object_id.get(
                    item["object_id"],
                    "rebound",
                ),
            }
            for item in sorted(placements, key=lambda item: item["object_id"])
        ]
        response = {
            "request_id": request_id,
            "server_id": "storage-target",
            "storage_incarnation": self.storage_incarnation,
            "old_cert_pubkey_hash": old_cert_pubkey_hash,
            "new_cert_pubkey_hash": self.new_hash,
            "rebound_object_ids": [
                item["object_id"] for item in outcomes if item["outcome"] == "rebound"
            ],
            "outcomes": outcomes,
        }
        return self.response_mutator(response) if self.response_mutator else response


@pytest.mark.asyncio
async def test_health_reports_exact_running_release_and_both_incarnations(tmp_path):
    tracker = RecordingTracker()
    context = _context(tmp_path, tracker)
    app = build_app(context)
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="https://storage.test",
    ) as client:
        response = await client.get("/storage/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["running_image_sha256"] == "a" * 64
    assert payload["running_image_version"] == "1.7.0"
    assert payload["running_release_id"] == "release-1"
    assert payload["launcher_instance_id"] == "launcher-instance"
    assert payload["service_incarnation"] == context.service_incarnation
    assert payload["storage_incarnation"] == tracker.storage_incarnation


@pytest.mark.asyncio
async def test_empty_storage_cert_binding_bootstrap_does_not_claim_a_rebind(
    tmp_path, monkeypatch
):
    cert_hash = "a" * 64
    tracker = CertRebindTracker(new_hash=cert_hash)
    ctx = _context(tmp_path, tracker)
    monkeypatch.setattr(
        storage_service,
        "compute_cert_pubkey_hash",
        lambda _path: cert_hash,
    )

    await storage_service._rebind_rotated_storage_certificate(ctx)

    marker = json.loads(
        (Path(ctx.config.data_dir) / storage_service._CERT_BINDING_MARKER).read_text()
    )
    assert marker == storage_service._cert_binding_document(
        tracker.storage_incarnation,
        cert_hash,
    )
    assert tracker.rebind_calls == []


@pytest.mark.asyncio
async def test_markerless_unreadable_nonempty_storage_fails_closed(
    tmp_path, monkeypatch
):
    cert_hash = "b" * 64
    payload = b"existing production ciphertext"
    tracker = CertRebindTracker(new_hash=cert_hash)
    ctx = _context(tmp_path, tracker)
    object_path = ctx.store.object_path(VOLUME_ID, OBJECT_ID)
    object_path.parent.mkdir(parents=True, exist_ok=True)
    object_path.write_bytes(payload)
    original_open = builtins.open

    def reject_object_read(path, *args, **kwargs):
        if Path(path) == object_path:
            raise PermissionError("unreadable production object")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", reject_object_read)
    monkeypatch.setattr(
        storage_service,
        "compute_cert_pubkey_hash",
        lambda _path: cert_hash,
    )

    with pytest.raises(
        RuntimeError,
        match="binding marker is missing for a nonempty store",
    ):
        await storage_service._rebind_rotated_storage_certificate(ctx)

    root = Path(ctx.config.data_dir)
    assert object_path.read_bytes() == payload
    assert not (root / storage_service._CERT_BINDING_MARKER).exists()
    assert not (root / storage_service._CERT_REBIND_JOURNAL).exists()
    assert tracker.rebind_calls == []


@pytest.mark.asyncio
async def test_markerless_storage_enumeration_failure_fails_closed(
    tmp_path, monkeypatch
):
    cert_hash = "c" * 64
    tracker = CertRebindTracker(new_hash=cert_hash)
    ctx = _context(tmp_path, tracker)
    volume_dir = Path(ctx.store.objects_dir) / VOLUME_ID
    volume_dir.mkdir()
    original_iterdir = Path.iterdir

    def fail_volume_enumeration(path):
        if path == volume_dir:
            raise PermissionError("unreadable production volume")
        return original_iterdir(path)

    monkeypatch.setattr(Path, "iterdir", fail_volume_enumeration)
    monkeypatch.setattr(
        storage_service,
        "compute_cert_pubkey_hash",
        lambda _path: cert_hash,
    )

    with pytest.raises(
        RuntimeError,
        match="binding marker is missing for a nonempty store",
    ):
        await storage_service._rebind_rotated_storage_certificate(ctx)

    root = Path(ctx.config.data_dir)
    assert not (root / storage_service._CERT_BINDING_MARKER).exists()
    assert tracker.rebind_calls == []


@pytest.mark.asyncio
async def test_markerless_storage_rejects_unexpected_hidden_durable_entry(
    tmp_path, monkeypatch
):
    cert_hash = "d" * 64
    tracker = CertRebindTracker(new_hash=cert_hash)
    ctx = _context(tmp_path, tracker)
    volume_dir = Path(ctx.store.objects_dir) / VOLUME_ID
    volume_dir.mkdir()
    (volume_dir / ".unexpected-durable-entry").write_bytes(b"preserve me")
    monkeypatch.setattr(
        storage_service,
        "compute_cert_pubkey_hash",
        lambda _path: cert_hash,
    )

    with pytest.raises(
        RuntimeError,
        match="binding marker is missing for a nonempty store",
    ):
        await storage_service._rebind_rotated_storage_certificate(ctx)

    root = Path(ctx.config.data_dir)
    assert not (root / storage_service._CERT_BINDING_MARKER).exists()
    assert tracker.rebind_calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("entry_kind", ["symlink", "fifo"])
async def test_markerless_storage_rejects_unexpected_entry_types(
    tmp_path,
    monkeypatch,
    entry_kind,
):
    cert_hash = "e" * 64
    tracker = CertRebindTracker(new_hash=cert_hash)
    ctx = _context(tmp_path, tracker)
    volume_dir = Path(ctx.store.objects_dir) / VOLUME_ID
    volume_dir.mkdir()
    unexpected = volume_dir / "unexpected-entry"
    if entry_kind == "symlink":
        target = tmp_path / "outside-object-store"
        target.write_bytes(b"must not be followed")
        unexpected.symlink_to(target)
    else:
        os.mkfifo(unexpected)
    monkeypatch.setattr(
        storage_service,
        "compute_cert_pubkey_hash",
        lambda _path: cert_hash,
    )

    with pytest.raises(
        RuntimeError,
        match="binding marker is missing for a nonempty store",
    ):
        await storage_service._rebind_rotated_storage_certificate(ctx)

    root = Path(ctx.config.data_dir)
    assert unexpected.exists() or unexpected.is_symlink()
    assert not (root / storage_service._CERT_BINDING_MARKER).exists()
    assert not (root / storage_service._CERT_REBIND_JOURNAL).exists()
    assert tracker.rebind_calls == []


@pytest.mark.asyncio
async def test_markerless_storage_lstat_failure_fails_closed(tmp_path, monkeypatch):
    cert_hash = "f" * 64
    tracker = CertRebindTracker(new_hash=cert_hash)
    ctx = _context(tmp_path, tracker)
    object_path = ctx.store.object_path(VOLUME_ID, OBJECT_ID)
    object_path.parent.mkdir(parents=True, exist_ok=True)
    object_path.write_bytes(b"preserve exact ciphertext")
    original_lstat = Path.lstat

    def fail_object_lstat(path):
        if path == object_path:
            raise PermissionError("object metadata is unreadable")
        return original_lstat(path)

    monkeypatch.setattr(Path, "lstat", fail_object_lstat)
    monkeypatch.setattr(
        storage_service,
        "compute_cert_pubkey_hash",
        lambda _path: cert_hash,
    )

    with pytest.raises(
        RuntimeError,
        match="binding marker is missing for a nonempty store",
    ):
        await storage_service._rebind_rotated_storage_certificate(ctx)

    root = Path(ctx.config.data_dir)
    assert object_path.read_bytes() == b"preserve exact ciphertext"
    assert not (root / storage_service._CERT_BINDING_MARKER).exists()
    assert tracker.rebind_calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("namespace", "relative_entry"),
    [
        (".legacy-quarantine", Path(VOLUME_ID) / OBJECT_ID),
        (
            ".replication-pending",
            Path(VOLUME_ID) / f"{OBJECT_ID}.receipt.json",
        ),
    ],
)
async def test_markerless_storage_rejects_named_durable_namespaces(
    tmp_path,
    monkeypatch,
    namespace,
    relative_entry,
):
    cert_hash = "1" * 64
    tracker = CertRebindTracker(new_hash=cert_hash)
    ctx = _context(tmp_path, tracker)
    durable_entry = Path(ctx.store.objects_dir) / namespace / relative_entry
    durable_entry.parent.mkdir(parents=True)
    durable_entry.write_bytes(b"durable recovery state")
    monkeypatch.setattr(
        storage_service,
        "compute_cert_pubkey_hash",
        lambda _path: cert_hash,
    )

    with pytest.raises(
        RuntimeError,
        match="binding marker is missing for a nonempty store",
    ):
        await storage_service._rebind_rotated_storage_certificate(ctx)

    root = Path(ctx.config.data_dir)
    assert durable_entry.read_bytes() == b"durable recovery state"
    assert not (root / storage_service._CERT_BINDING_MARKER).exists()
    assert tracker.rebind_calls == []


@pytest.mark.asyncio
async def test_markerless_storage_ignores_only_known_transient_entries(
    tmp_path, monkeypatch
):
    cert_hash = "e" * 64
    tracker = CertRebindTracker(new_hash=cert_hash)
    ctx = _context(tmp_path, tracker)
    objects_root = Path(ctx.store.objects_dir)
    staging_path = ctx.store.staging_path(VOLUME_ID, OBJECT_ID, "attempt")
    staging_path.parent.mkdir(parents=True)
    staging_path.write_bytes(b"unpublished")
    volume_dir = objects_root / VOLUME_ID
    volume_dir.mkdir(exist_ok=True)
    (volume_dir / f"{OBJECT_ID}.tmp").write_bytes(b"temporary")
    monkeypatch.setattr(
        storage_service,
        "compute_cert_pubkey_hash",
        lambda _path: cert_hash,
    )

    await storage_service._rebind_rotated_storage_certificate(ctx)

    marker = json.loads(
        (Path(ctx.config.data_dir) / storage_service._CERT_BINDING_MARKER).read_text()
    )
    assert marker == storage_service._cert_binding_document(
        tracker.storage_incarnation,
        cert_hash,
    )
    assert staging_path.read_bytes() == b"unpublished"
    assert tracker.rebind_calls == []


@pytest.mark.asyncio
async def test_markerless_storage_counts_a_v2tmp_file_as_an_object(
    tmp_path, monkeypatch
):
    """No component writes a `.v2tmp` file, so the suffix is not a known transient. A `.v2tmp`
    file is an unexpected object: the inventory hashes it, and a marker-less store holding one
    refuses the first certificate binding."""
    cert_hash = "f" * 64
    tracker = CertRebindTracker(new_hash=cert_hash)
    ctx = _context(tmp_path, tracker)
    volume_dir = Path(ctx.store.objects_dir) / VOLUME_ID
    volume_dir.mkdir(parents=True, exist_ok=True)
    (volume_dir / f"{OBJECT_ID}.tmp").write_bytes(b"temporary")
    stray = volume_dir / f"{OBJECT_ID}.v2tmp"
    stray.write_bytes(b"stray file")
    monkeypatch.setattr(
        storage_service,
        "compute_cert_pubkey_hash",
        lambda _path: cert_hash,
    )

    page, _cursor = ctx.store.list_objects_page()
    assert [(volume, object_id) for volume, object_id, _size, _digest in page] == [
        (VOLUME_ID, f"{OBJECT_ID}.v2tmp")
    ]
    with pytest.raises(
        RuntimeError,
        match="binding marker is missing for a nonempty store",
    ):
        await storage_service._rebind_rotated_storage_certificate(ctx)

    root = Path(ctx.config.data_dir)
    assert stray.read_bytes() == b"stray file"
    assert not (root / storage_service._CERT_BINDING_MARKER).exists()
    assert tracker.rebind_calls == []


@pytest.mark.asyncio
async def test_storage_cert_rotation_rebinds_exact_local_bytes(tmp_path, monkeypatch):
    old_hash = "a" * 64
    new_hash = "b" * 64
    payload = b"exact persisted ciphertext"
    tracker = CertRebindTracker(new_hash=new_hash)
    ctx = _context(tmp_path, tracker)
    monkeypatch.setattr(
        storage_service,
        "compute_cert_pubkey_hash",
        lambda _path: old_hash,
    )
    await storage_service._rebind_rotated_storage_certificate(ctx)
    object_path = ctx.store.object_path(VOLUME_ID, OBJECT_ID)
    object_path.parent.mkdir(parents=True, exist_ok=True)
    object_path.write_bytes(payload)
    monkeypatch.setattr(
        storage_service,
        "compute_cert_pubkey_hash",
        lambda _path: new_hash,
    )

    await storage_service._rebind_rotated_storage_certificate(ctx)

    assert len(tracker.rebind_calls) == 1
    assert tracker.rebind_calls[0]["old_cert_pubkey_hash"] == old_hash
    assert tracker.rebind_calls[0]["placements"] == [
        {
            "object_id": OBJECT_ID,
            "ciphertext_sha256": hashlib.sha256(payload).hexdigest(),
            "ciphertext_size_bytes": len(payload),
        }
    ]
    marker = json.loads(
        (Path(ctx.config.data_dir) / storage_service._CERT_BINDING_MARKER).read_text()
    )
    assert marker["cert_pubkey_hash"] == new_hash
    assert not (
        Path(ctx.config.data_dir) / storage_service._CERT_REBIND_JOURNAL
    ).exists()


@pytest.mark.asyncio
async def test_storage_cert_rotation_accepts_explicit_non_rebound_outcomes(
    tmp_path,
    monkeypatch,
):
    old_hash = "1" * 64
    new_hash = "2" * 64
    object_ids = [OBJECT_A, OBJECT_B, OBJECT_C]
    tracker = CertRebindTracker(
        new_hash=new_hash,
        outcome_by_object_id={
            OBJECT_A: "rebound",
            OBJECT_B: "not_current",
            OBJECT_C: "unassigned",
        },
    )
    ctx = _context(tmp_path, tracker)
    monkeypatch.setattr(
        storage_service,
        "compute_cert_pubkey_hash",
        lambda _path: old_hash,
    )
    await storage_service._rebind_rotated_storage_certificate(ctx)
    for object_id in object_ids:
        object_path = ctx.store.object_path(VOLUME_ID, object_id)
        object_path.parent.mkdir(parents=True, exist_ok=True)
        object_path.write_bytes(object_id.encode("ascii"))
    monkeypatch.setattr(
        storage_service,
        "compute_cert_pubkey_hash",
        lambda _path: new_hash,
    )

    await storage_service._rebind_rotated_storage_certificate(ctx)

    marker = json.loads(
        (Path(ctx.config.data_dir) / storage_service._CERT_BINDING_MARKER).read_text()
    )
    assert marker["cert_pubkey_hash"] == new_hash
    assert tracker.rebind_calls[0]["placements"] == sorted(
        tracker.rebind_calls[0]["placements"],
        key=lambda item: item["object_id"],
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response_mutator, message",
    [
        (
            lambda response: {**response, "outcomes": response["outcomes"][:-1]},
            "malformed certificate rebind outcomes",
        ),
        (
            lambda response: {
                **response,
                "outcomes": [
                    {**response["outcomes"][0], "outcome": "unknown"},
                    *response["outcomes"][1:],
                ],
            },
            "malformed certificate rebind outcomes",
        ),
        (
            lambda response: {**response, "rebound_object_ids": []},
            "mismatched certificate rebound identities",
        ),
    ],
)
async def test_storage_cert_rotation_rejects_incomplete_per_object_receipts(
    tmp_path,
    monkeypatch,
    response_mutator,
    message,
):
    old_hash = "3" * 64
    new_hash = "4" * 64
    tracker = CertRebindTracker(
        new_hash=new_hash,
        response_mutator=response_mutator,
    )
    ctx = _context(tmp_path, tracker)
    monkeypatch.setattr(
        storage_service,
        "compute_cert_pubkey_hash",
        lambda _path: old_hash,
    )
    await storage_service._rebind_rotated_storage_certificate(ctx)
    object_path = ctx.store.object_path(VOLUME_ID, OBJECT_ID)
    object_path.parent.mkdir(parents=True, exist_ok=True)
    object_path.write_bytes(b"ciphertext")
    monkeypatch.setattr(
        storage_service,
        "compute_cert_pubkey_hash",
        lambda _path: new_hash,
    )

    with pytest.raises(RuntimeError, match=message):
        await storage_service._rebind_rotated_storage_certificate(ctx)

    marker = json.loads(
        (Path(ctx.config.data_dir) / storage_service._CERT_BINDING_MARKER).read_text()
    )
    assert marker["cert_pubkey_hash"] == old_hash


@pytest.mark.asyncio
async def test_storage_cert_rebind_replays_same_request_after_lost_response(
    tmp_path, monkeypatch
):
    old_hash = "c" * 64
    new_hash = "d" * 64
    tracker = CertRebindTracker(new_hash=new_hash, lose_first_response=True)
    ctx = _context(tmp_path, tracker)
    monkeypatch.setattr(
        storage_service,
        "compute_cert_pubkey_hash",
        lambda _path: old_hash,
    )
    await storage_service._rebind_rotated_storage_certificate(ctx)
    object_path = ctx.store.object_path(VOLUME_ID, OBJECT_ID)
    object_path.parent.mkdir(parents=True, exist_ok=True)
    object_path.write_bytes(b"ciphertext")
    monkeypatch.setattr(
        storage_service,
        "compute_cert_pubkey_hash",
        lambda _path: new_hash,
    )

    with pytest.raises(ConnectionError, match="response lost"):
        await storage_service._rebind_rotated_storage_certificate(ctx)
    journal_path = Path(ctx.config.data_dir) / storage_service._CERT_REBIND_JOURNAL
    request_id = tracker.rebind_calls[0]["request_id"]
    assert journal_path.is_file()

    await storage_service._rebind_rotated_storage_certificate(ctx)

    assert [call["request_id"] for call in tracker.rebind_calls] == [
        request_id,
        request_id,
    ]
    assert not journal_path.exists()


@pytest.mark.asyncio
async def test_storage_cert_rebind_rejects_local_hash_change_and_keeps_old_marker(
    tmp_path, monkeypatch
):
    old_hash = "e" * 64
    new_hash = "f" * 64
    tracker = CertRebindTracker(new_hash=new_hash, lose_first_response=True)
    ctx = _context(tmp_path, tracker)
    monkeypatch.setattr(
        storage_service,
        "compute_cert_pubkey_hash",
        lambda _path: old_hash,
    )
    await storage_service._rebind_rotated_storage_certificate(ctx)
    object_path = ctx.store.object_path(VOLUME_ID, OBJECT_ID)
    object_path.parent.mkdir(parents=True, exist_ok=True)
    object_path.write_bytes(b"original")
    monkeypatch.setattr(
        storage_service,
        "compute_cert_pubkey_hash",
        lambda _path: new_hash,
    )
    with pytest.raises(ConnectionError):
        await storage_service._rebind_rotated_storage_certificate(ctx)
    object_path.write_bytes(b"changed")

    with pytest.raises(RuntimeError, match="inventory differs"):
        await storage_service._rebind_rotated_storage_certificate(ctx)

    marker = json.loads(
        (Path(ctx.config.data_dir) / storage_service._CERT_BINDING_MARKER).read_text()
    )
    assert marker["cert_pubkey_hash"] == old_hash
    assert len(tracker.rebind_calls) == 1


@pytest.mark.parametrize(
    "salt",
    [
        "",
        "not-base64!",
        "c3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3N=",
        base64.b64encode(b"s" * 31).decode(),
        base64.b64encode(b"s" * 33).decode(),
        42,
        [base64.b64encode(b"s" * 32).decode()],
    ],
)
@pytest.mark.asyncio
async def test_object_get_rejects_malformed_salt_before_authority_or_streaming(
    tmp_path, salt
):
    class SaltTracker(RecordingTracker):
        async def verify_grant(self, *_args, **_kwargs):
            raise AssertionError("invalid salt reached grant verification")

    ctx = _context(tmp_path, SaltTracker())
    async with AsyncClient(
        transport=ASGITransport(app=build_app(ctx)),
        base_url="https://storage.test",
    ) as client:
        response = await client.post(
            "/storage/object/get",
            json={
                "volume_id": VOLUME_ID,
                "object_id": OBJECT_ID,
                "generation": GENERATION,
                "grant": GRANT,
                "salt": salt,
            },
        )

    assert response.status_code == status.HTTP_400_BAD_REQUEST
    assert response.json()["detail"] == (
        "Salt must be exactly 32 bytes encoded as strict base64."
    )


class _GetTracker(RecordingTracker):
    async def verify_grant(
        self, grant, volume_id, op, *, object_id=None, generation=None
    ):
        return {
            "ok": grant == GRANT and volume_id == VOLUME_ID and op == "get",
            "volume_id": volume_id,
            "object_id": object_id,
            "generation": generation,
            "ops": [op],
        }

    async def fetch_volume_key(self, _volume_id):
        raise AssertionError("a salt-less read reached the volume-key lookup")


async def _sealed_cfs6(tracker, plaintext):
    async def source():
        yield plaintext

    return b"".join(
        [
            chunk
            async for chunk in crypto.encrypt_async(
                tracker.volume_key,
                VOLUME_ID,
                OBJECT_ID,
                base64.b64decode(tracker.salt),
                source(),
            )
        ]
    )


@pytest.mark.parametrize("stored", ["CFS6", "CFS4", "CFS3", "CFS2", "magic-less"])
@pytest.mark.asyncio
async def test_object_get_requires_the_tracker_salt_before_any_read(
    tmp_path, monkeypatch, stored
):
    """Every readable node-sealed (format-4) container is CFS6, which only the tracker salt
    anchors, so a salt-less GET is refused before any read of the object or any key lookup.
    """
    tracker = _GetTracker()
    ctx = _context(tmp_path, tracker)
    blobs = {
        "CFS6": b"CFS6" + b"a" * 76,
        "CFS4": b"CFS4" + b"not-streamed",
        "CFS3": b"CFS3" + b"not-streamed",
        "CFS2": b"CFS2" + b"s" * 32 + b"not-streamed",
        "magic-less": b"\x01\x02\x03\x04\x05\x06\x07\x08not-streamed",
    }
    path = ctx.store.object_path(VOLUME_ID, OBJECT_ID)
    path.parent.mkdir(parents=True)
    path.write_bytes(blobs[stored])

    def _no_read(*_args, **_kwargs):
        raise AssertionError("a salt-less read opened the object")

    monkeypatch.setattr(ctx.store, "read_object", _no_read)
    async with AsyncClient(
        transport=ASGITransport(app=build_app(ctx)),
        base_url="https://storage.test",
    ) as client:
        response = await client.post(
            "/storage/object/get",
            json={
                "volume_id": VOLUME_ID,
                "object_id": OBJECT_ID,
                "generation": GENERATION,
                "grant": GRANT,
            },
        )

    assert response.status_code == status.HTTP_400_BAD_REQUEST
    assert response.json()["detail"] == "Salt is required for this object generation."
    assert not hasattr(ctx.store, "object_prefix")


def _hand_built_cfs2(volume_key_b64, plaintext):
    """A valid CFS2 container built from raw primitives (no sealer writes CFS2)."""
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF

    in_file_salt = os.urandom(32)
    subkey = HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=in_file_salt,
        info=b"chutefs-object-v2",
    ).derive(base64.b64decode(volume_key_b64))
    sealed = AESGCM(subkey).encrypt(bytes(12), plaintext, None)
    return b"CFS2" + in_file_salt + len(sealed).to_bytes(4, "big") + sealed


@pytest.mark.asyncio
async def test_object_get_refuses_a_salt_less_cfs2_read(tmp_path):
    """A stored CFS2 object is not decrypted and streamed without a tracker salt: the salt-less
    read is refused before the key lookup.
    """

    class KeyLookupCountingTracker(_GetTracker):
        key_lookups = 0

        async def fetch_volume_key(self, volume_id):
            self.key_lookups += 1
            return self.volume_key

    tracker = KeyLookupCountingTracker()
    ctx = _context(tmp_path, tracker)
    plaintext = b"cfs2 plaintext"
    path = ctx.store.object_path(VOLUME_ID, OBJECT_ID)
    path.parent.mkdir(parents=True)
    path.write_bytes(_hand_built_cfs2(tracker.volume_key, plaintext))
    async with AsyncClient(
        transport=ASGITransport(app=build_app(ctx)),
        base_url="https://storage.test",
    ) as client:
        response = await client.post(
            "/storage/object/get",
            json={
                "volume_id": VOLUME_ID,
                "object_id": OBJECT_ID,
                "generation": GENERATION,
                "grant": GRANT,
            },
        )

    assert response.status_code == status.HTTP_400_BAD_REQUEST
    assert response.json()["detail"] == "Salt is required for this object generation."
    assert plaintext not in response.content
    assert tracker.key_lookups == 0


@pytest.mark.asyncio
async def test_object_get_streams_a_cfs6_object_with_its_tracker_salt(tmp_path):
    class KeyedGetTracker(_GetTracker):
        async def fetch_volume_key(self, volume_id):
            assert volume_id == VOLUME_ID
            return self.volume_key

    tracker = KeyedGetTracker()
    ctx = _context(tmp_path, tracker)
    plaintext = b"cfs6 plaintext"
    path = ctx.store.object_path(VOLUME_ID, OBJECT_ID)
    path.parent.mkdir(parents=True)
    path.write_bytes(await _sealed_cfs6(tracker, plaintext))
    async with AsyncClient(
        transport=ASGITransport(app=build_app(ctx)),
        base_url="https://storage.test",
    ) as client:
        response = await client.post(
            "/storage/object/get",
            json={
                "volume_id": VOLUME_ID,
                "object_id": OBJECT_ID,
                "generation": GENERATION,
                "grant": GRANT,
                "salt": tracker.salt,
            },
        )

    assert response.status_code == status.HTTP_200_OK
    assert response.content == plaintext


def _headers(
    ciphertext_sha256,
    ciphertext_size_bytes,
    *,
    include_capability=True,
    capability=CAPABILITY,
):
    headers = {
        "X-ChuteFS-Volume": VOLUME_ID,
        "X-ChuteFS-Object": OBJECT_ID,
        "X-ChuteFS-Generation": GENERATION,
        "X-ChuteFS-Grant": GRANT,
        "X-ChuteFS-SHA256": ciphertext_sha256,
        "X-ChuteFS-Size": str(ciphertext_size_bytes),
    }
    if include_capability:
        headers.update(
            {
                "X-ChuteFS-Replication-Capability": capability,
                "X-ChuteFS-Source-Signature": "attested-source-signature",
            }
        )
    return headers


@pytest.mark.asyncio
async def test_target_507_evicts_pending_without_creating_bytes(tmp_path):
    tracker = RecordingTracker(projected_size_bytes=1024**3)
    ctx = _context(tmp_path, tracker, min_free_disk_gb=10**9)
    app = build_app(ctx)
    payload = b"ciphertext"
    tracker.expected_sha256 = hashlib.sha256(payload).hexdigest()
    tracker.expected_size = len(payload)
    stale_path = ctx.store.object_path(VOLUME_ID, OBJECT_ID)
    stale_path.parent.mkdir(parents=True, exist_ok=True)
    stale_path.write_bytes(b"stale untracked bytes")
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="https://storage.test"
    ) as client:
        response = await client.post(
            "/storage/object/replicate",
            content=payload,
            headers=_headers(tracker.expected_sha256, len(payload)),
        )

    assert response.status_code == status.HTTP_507_INSUFFICIENT_STORAGE
    assert not ctx.store.has_object(VOLUME_ID, OBJECT_ID)
    assert tracker.receipts == []
    assert tracker.failed == [(CAPABILITY, "insufficient_storage")]


@pytest.mark.asyncio
async def test_target_rejects_wrong_hash_without_present_receipt(tmp_path):
    tracker = RecordingTracker(projected_size_bytes=32)
    ctx = _context(tmp_path, tracker)
    app = build_app(ctx)
    payload = b"exact ciphertext"
    tracker.expected_sha256 = hashlib.sha256(payload).hexdigest()
    tracker.expected_size = len(payload)
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="https://storage.test"
    ) as client:
        response = await client.post(
            "/storage/object/replicate",
            content=payload,
            headers=_headers("0" * 64, len(payload)),
        )

    assert response.status_code == status.HTTP_409_CONFLICT
    assert not ctx.store.has_object(VOLUME_ID, OBJECT_ID)
    assert tracker.receipts == []
    assert tracker.failed == [(CAPABILITY, "request_binding_mismatch")]


@pytest.mark.asyncio
async def test_target_rejects_ciphertext_size_outside_signed_bigint(tmp_path):
    tracker = RecordingTracker()
    tracker.expected_sha256 = "a" * 64
    tracker.expected_size = 1
    ctx = _context(tmp_path, tracker)
    async with AsyncClient(
        transport=ASGITransport(app=build_app(ctx)),
        base_url="https://storage.test",
    ) as client:
        response = await client.post(
            "/storage/object/replicate",
            content=b"",
            headers=_headers("a" * 64, 9_223_372_036_854_775_808),
        )

    assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY
    assert tracker.consumed == set()
    assert not ctx.store.has_object(VOLUME_ID, OBJECT_ID)


@pytest.mark.asyncio
async def test_replication_clears_untracked_final_before_no_replace_publish(tmp_path):
    payload = b"authoritative ciphertext"
    tracker = RecordingTracker()
    tracker.expected_sha256 = hashlib.sha256(payload).hexdigest()
    tracker.expected_size = len(payload)
    ctx = _context(tmp_path, tracker)
    object_path = ctx.store.object_path(VOLUME_ID, OBJECT_ID)
    object_path.parent.mkdir(parents=True, exist_ok=True)
    object_path.write_bytes(b"untracked conflicting bytes")

    async with AsyncClient(
        transport=ASGITransport(app=build_app(ctx)),
        base_url="https://storage.test",
    ) as client:
        response = await client.post(
            "/storage/object/replicate",
            content=payload,
            headers=_headers(tracker.expected_sha256, len(payload)),
        )

    assert response.status_code == status.HTTP_200_OK
    assert ctx.store.object_sha256(VOLUME_ID, OBJECT_ID) == tracker.expected_sha256
    assert not ctx.store.list_replication_journals()
    assert tracker.completed == [(CAPABILITY, tracker.expected_sha256, len(payload))]


@pytest.mark.asyncio
async def test_target_fsyncs_then_reports_computed_exact_hash(tmp_path):
    tracker = RecordingTracker(projected_size_bytes=32)
    ctx = _context(tmp_path, tracker)
    app = build_app(ctx)
    payload = b"exact ciphertext"
    expected = hashlib.sha256(payload).hexdigest()
    tracker.expected_sha256 = expected
    tracker.expected_size = len(payload)
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="https://storage.test"
    ) as client:
        response = await client.post(
            "/storage/object/replicate",
            content=payload,
            headers=_headers(expected, len(payload)),
        )

    assert response.status_code == status.HTTP_200_OK
    assert response.json()["sha256"] == expected
    assert ctx.store.object_sha256(VOLUME_ID, OBJECT_ID) == expected
    assert tracker.receipts == []
    assert tracker.completed == [(CAPABILITY, expected, len(payload))]
    assert not ctx.store.list_replication_journals()


@pytest.mark.asyncio
async def test_unassigned_target_rejected_before_reading_or_writing(tmp_path):
    tracker = RecordingTracker(
        consume_error=HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="not assigned",
        )
    )
    ctx = _context(tmp_path, tracker)
    app = build_app(ctx)
    payload = b"unassigned"
    tracker.expected_sha256 = hashlib.sha256(payload).hexdigest()
    tracker.expected_size = len(payload)
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="https://storage.test"
    ) as client:
        response = await client.post(
            "/storage/object/replicate",
            content=payload,
            headers=_headers(tracker.expected_sha256, len(payload)),
        )

    assert response.status_code == status.HTTP_403_FORBIDDEN
    assert not ctx.store.has_object(VOLUME_ID, OBJECT_ID)
    assert tracker.receipts == []


@pytest.mark.asyncio
async def test_owner_put_grant_cannot_call_replication_endpoint(tmp_path):
    tracker = RecordingTracker()
    ctx = _context(tmp_path, tracker)
    payload = b"owner-selected ciphertext"
    tracker.expected_sha256 = hashlib.sha256(payload).hexdigest()
    tracker.expected_size = len(payload)

    async with AsyncClient(
        transport=ASGITransport(app=build_app(ctx)),
        base_url="https://storage.test",
    ) as client:
        response = await client.post(
            "/storage/object/replicate",
            content=payload,
            headers=_headers(
                tracker.expected_sha256,
                len(payload),
                include_capability=False,
            ),
        )

    assert response.status_code == status.HTTP_401_UNAUTHORIZED
    assert tracker.consumed == set()
    assert not ctx.store.has_object(VOLUME_ID, OBJECT_ID)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "binding_overrides",
    [
        {"target_server_id": "wrong-target"},
        {"target_storage_incarnation": str(uuid.uuid4())},
        {"object_id": "wrong-object"},
        {"volume_id": "wrong-volume"},
        {"expected_ciphertext_sha256": "f" * 64},
        {"expected_ciphertext_size_bytes": 999},
        {"target_placement_attempt": 0},
        {"target_cert_pubkey_hash": ""},
        {"source_server_id": "storage-target"},
    ],
)
async def test_wrong_capability_binding_is_consumed_but_body_is_not_stored(
    tmp_path, binding_overrides
):
    payload = b"bound ciphertext"
    tracker = RecordingTracker(binding_overrides=binding_overrides)
    tracker.expected_sha256 = hashlib.sha256(payload).hexdigest()
    tracker.expected_size = len(payload)
    ctx = _context(tmp_path, tracker)

    async with AsyncClient(
        transport=ASGITransport(app=build_app(ctx)),
        base_url="https://storage.test",
    ) as client:
        response = await client.post(
            "/storage/object/replicate",
            content=payload,
            headers=_headers(tracker.expected_sha256, len(payload)),
        )

    assert response.status_code == status.HTTP_409_CONFLICT
    assert tracker.consumed == {CAPABILITY}
    assert tracker.failed == [(CAPABILITY, "request_binding_mismatch")]
    assert not ctx.store.has_object(VOLUME_ID, OBJECT_ID)


@pytest.mark.asyncio
async def test_capability_replay_is_rejected_before_body_read(tmp_path):
    payload = b"one use"
    tracker = RecordingTracker()
    tracker.expected_sha256 = hashlib.sha256(payload).hexdigest()
    tracker.expected_size = len(payload)
    ctx = _context(tmp_path, tracker)
    headers = _headers(tracker.expected_sha256, len(payload))

    async with AsyncClient(
        transport=ASGITransport(app=build_app(ctx)),
        base_url="https://storage.test",
    ) as client:
        first = await client.post(
            "/storage/object/replicate", content=payload, headers=headers
        )
        replay = await client.post(
            "/storage/object/replicate", content=b"different", headers=headers
        )

    assert first.status_code == status.HTTP_200_OK
    assert replay.status_code == status.HTTP_409_CONFLICT
    assert ctx.store.object_sha256(VOLUME_ID, OBJECT_ID) == tracker.expected_sha256
    assert len(tracker.completed) == 1


@pytest.mark.asyncio
async def test_same_generation_publication_and_receipt_sequences_are_serialized(
    tmp_path, monkeypatch
):
    payload = b"serialized immutable generation"
    expected = hashlib.sha256(payload).hexdigest()
    tracker = RecordingTracker()
    tracker.expected_sha256 = expected
    tracker.expected_size = len(payload)
    ctx = _context(tmp_path, tracker)
    real_write = _write_async
    active_writes = 0
    maximum_active_writes = 0

    async def slow_write(*args, **kwargs):
        nonlocal active_writes, maximum_active_writes
        active_writes += 1
        maximum_active_writes = max(maximum_active_writes, active_writes)
        try:
            await asyncio.sleep(0.02)
            return await real_write(*args, **kwargs)
        finally:
            active_writes -= 1

    monkeypatch.setattr("chutes_storage_node.router._write_async", slow_write)
    async with AsyncClient(
        transport=ASGITransport(app=build_app(ctx)),
        base_url="https://storage.test",
    ) as client:
        first, second = await asyncio.gather(
            client.post(
                "/storage/object/replicate",
                content=payload,
                headers=_headers(expected, len(payload), capability="capability-a"),
            ),
            client.post(
                "/storage/object/replicate",
                content=payload,
                headers=_headers(expected, len(payload), capability="capability-b"),
            ),
        )

    assert first.status_code == second.status_code == status.HTTP_200_OK
    assert maximum_active_writes == 1
    assert ctx.store.object_sha256(VOLUME_ID, OBJECT_ID) == expected


@pytest.mark.asyncio
async def test_expired_capability_is_rejected_before_body_read(tmp_path):
    payload = b"expired"
    tracker = RecordingTracker(
        consume_error=HTTPException(
            status_code=status.HTTP_410_GONE,
            detail="expired",
        )
    )
    tracker.expected_sha256 = hashlib.sha256(payload).hexdigest()
    tracker.expected_size = len(payload)
    ctx = _context(tmp_path, tracker)

    async with AsyncClient(
        transport=ASGITransport(app=build_app(ctx)),
        base_url="https://storage.test",
    ) as client:
        response = await client.post(
            "/storage/object/replicate",
            content=payload,
            headers=_headers(tracker.expected_sha256, len(payload)),
        )

    assert response.status_code == status.HTTP_410_GONE
    assert not ctx.store.has_object(VOLUME_ID, OBJECT_ID)


@pytest.mark.asyncio
async def test_truncated_stream_never_publishes_or_receipts(tmp_path):
    payload = b"partial"
    tracker = RecordingTracker()
    tracker.expected_sha256 = hashlib.sha256(payload + b"-missing").hexdigest()
    tracker.expected_size = len(payload) + len(b"-missing")
    ctx = _context(tmp_path, tracker)
    stale_path = ctx.store.object_path(VOLUME_ID, OBJECT_ID)
    stale_path.parent.mkdir(parents=True, exist_ok=True)
    stale_path.write_bytes(payload + b"-missing")

    async with AsyncClient(
        transport=ASGITransport(app=build_app(ctx)),
        base_url="https://storage.test",
    ) as client:
        response = await client.post(
            "/storage/object/replicate",
            content=payload,
            headers=_headers(tracker.expected_sha256, tracker.expected_size),
        )

    assert response.status_code == status.HTTP_409_CONFLICT
    assert not ctx.store.has_object(VOLUME_ID, OBJECT_ID)
    assert tracker.completed == []
    assert tracker.failed == [(CAPABILITY, "ciphertext_integrity_or_size_mismatch")]
    assert not ctx.store.list_replication_journals()


@pytest.mark.asyncio
async def test_enospc_mid_stream_never_publishes_staging_bytes(tmp_path, monkeypatch):
    tracker = RecordingTracker()
    ctx = _context(tmp_path, tracker)
    real_open = open

    class FullDiskFile:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def write(self, _chunk):
            raise OSError(errno.ENOSPC, "disk full")

        def flush(self):
            return None

        def fileno(self):
            return 1

        def close(self):
            return None

    def open_with_full_staging(path, mode="r", *args, **kwargs):
        if mode == "xb" and str(path).endswith(".part"):
            return FullDiskFile()
        return real_open(path, mode, *args, **kwargs)

    monkeypatch.setattr("builtins.open", open_with_full_staging)

    async def ciphertext():
        yield b"bytes that cannot be written"

    with pytest.raises(HTTPException) as full:
        await _write_async(
            ctx.store,
            VOLUME_ID,
            OBJECT_ID,
            ciphertext(),
            expected_sha256=hashlib.sha256(b"bytes that cannot be written").hexdigest(),
            expected_bytes=len(b"bytes that cannot be written"),
        )

    assert full.value.status_code == status.HTTP_507_INSUFFICIENT_STORAGE
    assert not ctx.store.has_object(VOLUME_ID, OBJECT_ID)
    assert not list((tmp_path / "chutefs" / "objects" / ".staging").rglob("*.part"))


@pytest.mark.asyncio
async def test_publication_fsyncs_directory_file_journal_and_final_in_order(
    tmp_path, monkeypatch
):
    tracker = RecordingTracker()
    ctx = _context(tmp_path, tracker)
    payload = b"ordered durable publication"
    expected = hashlib.sha256(payload).hexdigest()
    events = []
    real_fsync = os.fsync
    real_link = os.link
    real_replace = os.replace

    def descriptor_path(descriptor):
        return Path(os.readlink(f"/proc/self/fd/{descriptor}"))

    def record_fsync(descriptor):
        events.append(("fsync", descriptor_path(descriptor)))
        return real_fsync(descriptor)

    def record_link(source, target):
        events.append(("link", Path(target)))
        return real_link(source, target)

    def record_replace(source, target):
        events.append(("replace", Path(target)))
        return real_replace(source, target)

    monkeypatch.setattr(os, "fsync", record_fsync)
    monkeypatch.setattr(os, "link", record_link)
    monkeypatch.setattr(os, "replace", record_replace)

    async def ciphertext():
        yield payload

    _, _, _, journal_path = await _write_async(
        ctx.store,
        VOLUME_ID,
        OBJECT_ID,
        ciphertext(),
        expected_sha256=expected,
        expected_bytes=len(payload),
        publication_record={
            "receipt_kind": "direct",
            "volume_id": VOLUME_ID,
            "object_id": OBJECT_ID,
            "plaintext_size_bytes": len(payload),
            "plaintext_sha256": expected,
        },
    )

    objects_root = Path(ctx.store.objects_dir)
    staging_root = objects_root / ".staging"
    staging_volume = staging_root / VOLUME_ID
    journal_root = objects_root / ".replication-pending"
    journal_volume = journal_root / VOLUME_ID
    final_parent = objects_root / VOLUME_ID

    def first_index(operation, path, *, after=-1):
        return next(
            index
            for index, event in enumerate(events)
            if index > after and event == (operation, path)
        )

    staging_file_fsync = next(
        index
        for index, (operation, path) in enumerate(events)
        if operation == "fsync" and path.parent == staging_volume
    )
    journal_file_fsync = next(
        index
        for index, (operation, path) in enumerate(events)
        if operation == "fsync"
        and path.parent == journal_volume
        and path.name.startswith(".")
    )
    journal_replace = first_index("replace", journal_path)
    journal_parent_fsync = first_index("fsync", journal_volume, after=journal_replace)
    final_link = first_index("link", ctx.store.object_path(VOLUME_ID, OBJECT_ID))
    final_parent_fsync = first_index("fsync", final_parent, after=final_link)

    assert first_index("fsync", objects_root) < staging_file_fsync
    assert first_index("fsync", staging_root) < staging_file_fsync
    assert first_index("fsync", journal_root) < journal_file_fsync
    assert (
        staging_file_fsync
        < journal_file_fsync
        < journal_replace
        < journal_parent_fsync
        < final_link
        < final_parent_fsync
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_boundary", ["objects", "staging", "journal"])
async def test_directory_fsync_failure_never_acknowledges_or_publishes(
    tmp_path, monkeypatch, failure_boundary
):
    tracker = RecordingTracker()
    ctx = _context(tmp_path, tracker)
    payload = b"fail before publication"
    expected = hashlib.sha256(payload).hexdigest()
    objects_root = Path(ctx.store.objects_dir)
    failed_parent = {
        "objects": objects_root,
        "staging": objects_root / ".staging",
        "journal": objects_root / ".replication-pending",
    }[failure_boundary]
    real_fsync_directory = ctx.store._fsync_directory

    def fail_boundary(path):
        if Path(path) == failed_parent:
            raise OSError(errno.EIO, f"injected {failure_boundary} directory fsync")
        return real_fsync_directory(path)

    monkeypatch.setattr(ctx.store, "_fsync_directory", fail_boundary)

    async def ciphertext():
        yield payload

    with pytest.raises(OSError, match=f"injected {failure_boundary}"):
        await _write_async(
            ctx.store,
            VOLUME_ID,
            OBJECT_ID,
            ciphertext(),
            expected_sha256=expected,
            expected_bytes=len(payload),
            publication_record={
                "receipt_kind": "direct",
                "volume_id": VOLUME_ID,
                "object_id": OBJECT_ID,
                "plaintext_size_bytes": len(payload),
                "plaintext_sha256": expected,
            },
        )

    assert not ctx.store.has_object(VOLUME_ID, OBJECT_ID)
    assert not ctx.store.list_replication_journals()
    assert not list((objects_root / ".staging").rglob("*.part"))


@pytest.mark.asyncio
async def test_staging_collision_never_overwrites_another_attempt(
    tmp_path, monkeypatch
):
    tracker = RecordingTracker()
    ctx = _context(tmp_path, tracker)
    attempt_id = "fixed-attempt"
    staging = ctx.store.staging_path(VOLUME_ID, OBJECT_ID, attempt_id)
    staging.parent.mkdir(parents=True, exist_ok=True)
    staging.write_bytes(b"other in-flight transfer")
    monkeypatch.setattr("uuid.uuid4", lambda: SimpleNamespace(hex=attempt_id))

    async def ciphertext():
        yield b"new transfer"

    with pytest.raises(FileExistsError):
        await _write_async(
            ctx.store,
            VOLUME_ID,
            OBJECT_ID,
            ciphertext(),
            expected_sha256=hashlib.sha256(b"new transfer").hexdigest(),
            expected_bytes=len(b"new transfer"),
        )

    assert staging.read_bytes() == b"other in-flight transfer"
    assert not ctx.store.has_object(VOLUME_ID, OBJECT_ID)


@pytest.mark.asyncio
async def test_failed_publish_cleanup_retains_journal_if_unlink_is_uncertain(
    tmp_path, monkeypatch
):
    tracker = RecordingTracker()
    ctx = _context(tmp_path, tracker)
    payload = b"durable tracked bytes"
    expected = hashlib.sha256(payload).hexdigest()
    object_path = ctx.store.object_path(VOLUME_ID, OBJECT_ID)
    real_fsync = os.fsync
    real_unlink = os.unlink

    def fail_final_parent_fsync(descriptor):
        try:
            descriptor_path = Path(os.readlink(f"/proc/self/fd/{descriptor}"))
        except OSError:
            return real_fsync(descriptor)
        if descriptor_path == object_path.parent:
            raise OSError(errno.EIO, "injected final parent fsync failure")
        return real_fsync(descriptor)

    def fail_final_unlink(path):
        if Path(path) == object_path:
            raise OSError(errno.EIO, "injected uncertain finalized unlink")
        return real_unlink(path)

    monkeypatch.setattr(os, "fsync", fail_final_parent_fsync)
    monkeypatch.setattr(os, "unlink", fail_final_unlink)

    async def ciphertext():
        yield payload

    with pytest.raises(OSError, match="parent fsync"):
        await _write_async(
            ctx.store,
            VOLUME_ID,
            OBJECT_ID,
            ciphertext(),
            expected_sha256=expected,
            expected_bytes=len(payload),
            publication_record={
                "receipt_kind": "capability",
                "capability": CAPABILITY,
                "capability_id": "capability-id",
                "volume_id": VOLUME_ID,
                "object_id": OBJECT_ID,
                "ciphertext_sha256": expected,
                "ciphertext_size_bytes": len(payload),
            },
        )

    assert object_path.read_bytes() == payload
    journals = ctx.store.list_replication_journals()
    assert len(journals) == 1
    assert journals[0][1]["capability_id"] == "capability-id"


@pytest.mark.asyncio
async def test_definitive_receipt_rejection_removes_published_file_and_journal(
    tmp_path,
):
    class ReceiptRejected(RuntimeError):
        response = SimpleNamespace(status_code=409)

    payload = b"publish then reject"
    tracker = RecordingTracker(complete_error=ReceiptRejected())
    tracker.expected_sha256 = hashlib.sha256(payload).hexdigest()
    tracker.expected_size = len(payload)
    ctx = _context(tmp_path, tracker)

    async with AsyncClient(
        transport=ASGITransport(app=build_app(ctx)),
        base_url="https://storage.test",
    ) as client:
        response = await client.post(
            "/storage/object/replicate",
            content=payload,
            headers=_headers(tracker.expected_sha256, len(payload)),
        )

    assert response.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
    assert not ctx.store.has_object(VOLUME_ID, OBJECT_ID)
    assert not ctx.store.list_replication_journals()
    assert tracker.failed == [(CAPABILITY, "receipt_rejected")]


@pytest.mark.asyncio
async def test_crash_left_publish_journal_completes_idempotent_receipt(tmp_path):
    payload = b"durable before receipt"
    expected = hashlib.sha256(payload).hexdigest()
    tracker = RecordingTracker()
    ctx = _context(tmp_path, tracker)
    object_path = ctx.store.object_path(VOLUME_ID, OBJECT_ID)
    object_path.parent.mkdir(parents=True, exist_ok=True)
    object_path.write_bytes(payload)
    ctx.store.write_replication_journal(
        {
            "receipt_kind": "capability",
            "capability": CAPABILITY,
            "capability_id": "capability-id",
            "volume_id": VOLUME_ID,
            "object_id": OBJECT_ID,
            "ciphertext_sha256": expected,
            "ciphertext_size_bytes": len(payload),
        }
    )

    await _recover_pending_replications(ctx)

    assert ctx.store.has_object(VOLUME_ID, OBJECT_ID)
    assert tracker.completed == [(CAPABILITY, expected, len(payload))]
    assert not ctx.store.list_replication_journals()


@pytest.mark.asyncio
async def test_crash_recovery_removes_bytes_for_stale_completed_receipt(tmp_path):
    class StaleReceipt(RuntimeError):
        response = SimpleNamespace(status_code=409)

    payload = b"receipt no longer authoritative"
    expected = hashlib.sha256(payload).hexdigest()
    tracker = RecordingTracker(complete_error=StaleReceipt())
    ctx = _context(tmp_path, tracker)
    object_path = ctx.store.object_path(VOLUME_ID, OBJECT_ID)
    object_path.parent.mkdir(parents=True, exist_ok=True)
    object_path.write_bytes(payload)
    ctx.store.write_replication_journal(
        {
            "receipt_kind": "capability",
            "capability": CAPABILITY,
            "capability_id": "stale-capability",
            "volume_id": VOLUME_ID,
            "object_id": OBJECT_ID,
            "ciphertext_sha256": expected,
            "ciphertext_size_bytes": len(payload),
        }
    )

    await _recover_pending_replications(ctx)

    assert not ctx.store.has_object(VOLUME_ID, OBJECT_ID)
    assert not ctx.store.list_replication_journals()
    assert tracker.failed == [(CAPABILITY, "crash_recovery_receipt_rejected")]


@pytest.mark.asyncio
async def test_direct_recovery_rejection_preserves_final_bytes(tmp_path):
    class RejectingDirectTracker(RecordingTracker):
        async def announce_replicas(self, placements):
            self.receipts.extend(placements)
            return 0

    payload = b"valid committed direct bytes"
    expected = hashlib.sha256(payload).hexdigest()
    tracker = RejectingDirectTracker()
    ctx = _context(tmp_path, tracker)
    object_path = ctx.store.object_path(VOLUME_ID, OBJECT_ID)
    ctx.store.ensure_directory_durable(object_path.parent)
    object_path.write_bytes(payload)
    ctx.store.write_replication_journal(
        {
            "receipt_kind": "direct",
            "volume_id": VOLUME_ID,
            "object_id": OBJECT_ID,
            "ciphertext_sha256": expected,
            "ciphertext_size_bytes": len(payload),
            "plaintext_size_bytes": len(payload),
            "plaintext_sha256": expected,
        }
    )

    await _recover_pending_replications(ctx)

    assert object_path.read_bytes() == payload
    assert not ctx.store.list_replication_journals()
    assert tracker.receipts[0]["status"] == "stored"


@pytest.mark.asyncio
async def test_mismatched_direct_journal_never_deletes_or_replaces_final_bytes(
    tmp_path,
):
    payload = b"tracker-authoritative final bytes"
    tracker = RecordingTracker()
    ctx = _context(tmp_path, tracker)
    object_path = ctx.store.object_path(VOLUME_ID, OBJECT_ID)
    ctx.store.ensure_directory_durable(object_path.parent)
    object_path.write_bytes(payload)
    ctx.store.write_replication_journal(
        {
            "receipt_kind": "direct",
            "volume_id": VOLUME_ID,
            "object_id": OBJECT_ID,
            "ciphertext_sha256": hashlib.sha256(b"different bytes").hexdigest(),
            "ciphertext_size_bytes": len(b"different bytes"),
            "plaintext_size_bytes": len(payload),
            "plaintext_sha256": hashlib.sha256(payload).hexdigest(),
        }
    )

    await _recover_pending_replications(ctx)

    assert object_path.read_bytes() == payload
    assert not ctx.store.list_replication_journals()
    assert tracker.receipts == []


@pytest.mark.asyncio
async def test_recovery_journal_filesystem_work_runs_off_the_event_loop(
    tmp_path, monkeypatch
):
    ctx = _context(tmp_path, RecordingTracker())
    journal_path = tmp_path / "invalid-recovery-record.json"
    main_thread = threading.get_ident()
    worker_threads = {}

    def _list_journals():
        worker_threads["scan"] = threading.get_ident()
        return [
            (
                journal_path,
                {"volume_id": VOLUME_ID, "object_id": OBJECT_ID},
            )
        ]

    def _journal_exists(path):
        assert path == journal_path
        worker_threads["exists"] = threading.get_ident()
        return True

    def _remove_journal(path):
        assert path == journal_path
        worker_threads["remove"] = threading.get_ident()

    monkeypatch.setattr(ctx.store, "list_replication_journals", _list_journals)
    monkeypatch.setattr(storage_recovery, "_journal_exists", _journal_exists)
    monkeypatch.setattr(ctx.store, "remove_replication_journal", _remove_journal)

    await _recover_pending_replications(ctx)

    assert set(worker_threads) == {"scan", "exists", "remove"}
    assert all(thread != main_thread for thread in worker_threads.values())


@pytest.mark.asyncio
async def test_cancelled_recovery_scan_drains_worker_before_return(
    tmp_path, monkeypatch
):
    ctx = _context(tmp_path, RecordingTracker())
    scan_started = threading.Event()
    release_scan = threading.Event()

    def _blocking_scan():
        scan_started.set()
        assert release_scan.wait(timeout=5)
        return []

    monkeypatch.setattr(ctx.store, "list_replication_journals", _blocking_scan)
    recovery = asyncio.create_task(_recover_pending_replications(ctx))
    assert await asyncio.to_thread(scan_started.wait, 2)

    recovery.cancel()
    await asyncio.sleep(0.05)
    assert not recovery.done()

    release_scan.set()
    with pytest.raises(asyncio.CancelledError):
        await recovery


@pytest.mark.asyncio
async def test_cancelled_storage_worker_drains_late_failure_and_preserves_cancellation():
    worker_started = threading.Event()
    release_worker = threading.Event()
    worker_finished = threading.Event()

    def _late_failure():
        worker_started.set()
        assert release_worker.wait(timeout=5)
        worker_finished.set()
        raise RuntimeError("late storage worker failure")

    task = asyncio.create_task(await_storage_worker(_late_failure))
    assert await asyncio.to_thread(worker_started.wait, 2)

    task.cancel()
    await asyncio.sleep(0.05)
    assert not task.done()
    assert not worker_finished.is_set()

    release_worker.set()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert worker_finished.is_set()


@pytest.mark.asyncio
async def test_replication_source_chunks_are_read_off_the_event_loop():
    main_thread = threading.get_ident()
    read_threads = []

    def _disk_chunks():
        read_threads.append(threading.get_ident())
        yield b"first"
        read_threads.append(threading.get_ident())
        yield b"second"

    chunks = [chunk async for chunk in _iter_to_async(_disk_chunks())]

    assert chunks == [b"first", b"second"]
    assert read_threads and all(thread != main_thread for thread in read_threads)


@pytest.mark.asyncio
async def test_cancelled_replication_chunk_wait_drains_before_generator_close():
    entered_read = threading.Event()
    release_read = threading.Event()
    closed = threading.Event()

    def _blocking_chunks():
        try:
            entered_read.set()
            assert release_read.wait(timeout=5)
            yield b"chunk"
        finally:
            closed.set()

    stream = _iter_to_async(_blocking_chunks())
    pending = asyncio.create_task(anext(stream))
    assert await asyncio.to_thread(entered_read.wait, 2)

    pending.cancel()
    await asyncio.sleep(0.05)
    assert not pending.done()
    assert not closed.is_set()

    release_read.set()
    with pytest.raises(asyncio.CancelledError):
        await pending
    assert closed.is_set()


@pytest.mark.asyncio
async def test_model_inventory_filesystem_scan_runs_off_the_event_loop(
    tmp_path, monkeypatch
):
    ctx = _context(tmp_path, RecordingTracker())
    commit = "4" * 40
    main_thread = threading.get_ident()
    scan_threads = []
    original = ctx.store.list_models

    def _guarded_list_models():
        scan_threads.append(threading.get_ident())
        return original()

    monkeypatch.setattr(ctx.store, "list_models", _guarded_list_models)
    snapshot = ctx.store.model_repo_dir("org/model") / "snapshots" / commit
    snapshot.mkdir(parents=True)
    (snapshot / "weights.bin").write_bytes(b"weights")

    holdings = await storage_service._model_holdings(ctx)

    assert holdings == [
        {"repo_id": "org/model", "revision": commit, "bytes": len(b"weights")}
    ]
    assert scan_threads and all(thread != main_thread for thread in scan_threads)


@pytest.mark.asyncio
async def test_model_ensure_has_model_scan_runs_off_the_event_loop(
    tmp_path, monkeypatch
):
    commit = "3" * 40
    main_thread = threading.get_ident()
    scan_threads = []

    class ModelTracker(RecordingTracker):
        async def consume_model_ensure_capability(
            self, _capability, request_id, repo_id, revision, requested_revision
        ):
            return {
                "request_id": request_id,
                "target_server_id": "storage-target",
                "repo_id": repo_id,
                "revision": revision,
                "requested_revision": requested_revision,
            }

    ctx = _context(tmp_path, ModelTracker())
    ctx.config.min_free_disk_gb = 10**12

    def _guarded_has_model(_repo_id, _revision):
        scan_threads.append(threading.get_ident())
        return False

    monkeypatch.setattr(ctx.store, "has_model", _guarded_has_model)
    async with AsyncClient(
        transport=ASGITransport(app=build_app(ctx)),
        base_url="https://storage.test",
    ) as client:
        response = await client.post(
            "/storage/model/ensure",
            json={
                "repo_id": "org/model",
                "revision": commit,
                "requested_revision": commit,
                "request_id": "request-1",
                "capability": "capability-1",
            },
        )

    assert response.status_code == status.HTTP_507_INSUFFICIENT_STORAGE
    assert scan_threads and all(thread != main_thread for thread in scan_threads)


@pytest.mark.asyncio
async def test_cancelled_coalesced_waiter_cannot_cancel_work_or_release_reservation(
    tmp_path, monkeypatch
):
    commit = "2" * 40
    work_started = asyncio.Event()
    finish_work = asyncio.Event()
    both_consumed = asyncio.Event()
    ensure_calls = 0
    has_model_scans = 0
    second_scan_finished = asyncio.Event()

    class ModelTracker(RecordingTracker):
        def __init__(self):
            super().__init__()
            self.consume_count = 0

        async def consume_model_ensure_capability(
            self, _capability, request_id, repo_id, revision, requested_revision
        ):
            self.consume_count += 1
            if self.consume_count == 2:
                both_consumed.set()
            return {
                "request_id": request_id,
                "target_server_id": "storage-target",
                "repo_id": repo_id,
                "revision": revision,
                "requested_revision": requested_revision,
            }

    async def _capacity(*_args, **_kwargs):
        return 7, 0, False

    async def _ensure(*_args, **_kwargs):
        nonlocal ensure_calls
        ensure_calls += 1
        work_started.set()
        await finish_work.wait()
        return True

    monkeypatch.setattr(
        "chutes_storage_node.router.models.model_capacity_requirement", _capacity
    )
    monkeypatch.setattr("chutes_storage_node.router.models.ensure_model", _ensure)
    tracker = ModelTracker()
    ctx = _context(tmp_path, tracker)
    event_loop = asyncio.get_running_loop()

    def _has_model(_repo_id, _revision):
        nonlocal has_model_scans
        has_model_scans += 1
        if has_model_scans == 2:
            event_loop.call_soon_threadsafe(second_scan_finished.set)
        return False

    monkeypatch.setattr(ctx.store, "has_model", _has_model)
    app = build_app(ctx)
    payload = {
        "repo_id": "org/model",
        "revision": commit,
        "requested_revision": commit,
    }
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="https://storage.test",
    ) as client:
        first = asyncio.create_task(
            client.post(
                "/storage/model/ensure",
                json={**payload, "request_id": "one", "capability": "cap-one"},
            )
        )
        await work_started.wait()
        second = asyncio.create_task(
            client.post(
                "/storage/model/ensure",
                json={**payload, "request_id": "two", "capability": "cap-two"},
            )
        )
        await asyncio.wait_for(both_consumed.wait(), timeout=2)
        await asyncio.wait_for(second_scan_finished.wait(), timeout=2)
        # The second request has completed its last pre-coalescing await; let it obtain the
        # existing shared task before cancelling the first request.
        await asyncio.sleep(0.05)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first

        cache_key = f"org/model@{commit}"
        assert cache_key in ctx._ensure_inflight
        assert ctx._model_capacity_reservations == {cache_key: 7}
        assert ctx._model_capacity_protected == {cache_key: "org/model"}
        assert ensure_calls == 1

        finish_work.set()
        response = await second

    assert response.status_code == status.HTTP_200_OK
    assert ensure_calls == 1
    assert ctx._ensure_inflight == {}
    assert ctx._model_capacity_reservations == {}
    assert ctx._model_capacity_protected == {}


@pytest.mark.asyncio
async def test_mutable_model_ref_publication_stays_protected_through_fsync(
    tmp_path, monkeypatch
):
    commit = "d" * 40
    repo_id = "org/model"

    class ModelTracker(RecordingTracker):
        async def consume_model_ensure_capability(
            self, _capability, request_id, bound_repo, revision, requested_revision
        ):
            return {
                "request_id": request_id,
                "target_server_id": "storage-target",
                "repo_id": bound_repo,
                "revision": revision,
                "requested_revision": requested_revision,
            }

    async def _capacity(*_args, **_kwargs):
        return 0, 0, True

    async def _ensure(*_args, **_kwargs):
        return True

    ctx = _context(tmp_path, ModelTracker())
    snapshot = ctx.store.model_repo_dir(repo_id) / "snapshots" / commit
    snapshot.mkdir(parents=True)
    (snapshot / "weights.bin").write_bytes(b"verified")
    ref_write_started = threading.Event()
    release_ref_write = threading.Event()
    original_write_ref = ctx.store.write_model_ref
    protected_sets = []

    def _blocking_write_ref(*args):
        ref_write_started.set()
        assert release_ref_write.wait(timeout=5)
        return original_write_ref(*args)

    def _record_eviction(_max_bytes, _headroom, protected):
        protected_sets.append(set(protected))
        return []

    monkeypatch.setattr(
        "chutes_storage_node.router.models.model_capacity_requirement", _capacity
    )
    monkeypatch.setattr("chutes_storage_node.router.models.ensure_model", _ensure)
    monkeypatch.setattr(ctx.store, "write_model_ref", _blocking_write_ref)
    monkeypatch.setattr(ctx.store, "enforce_model_cache_budget", _record_eviction)

    async with AsyncClient(
        transport=ASGITransport(app=build_app(ctx)),
        base_url="https://storage.test",
    ) as client:
        request = asyncio.create_task(
            client.post(
                "/storage/model/ensure",
                json={
                    "repo_id": repo_id,
                    "revision": commit,
                    "requested_revision": "main",
                    "request_id": "mutable-ref-request",
                    "capability": "mutable-ref-capability",
                },
            )
        )
        assert await asyncio.to_thread(ref_write_started.wait, 2)
        protected_sets.clear()

        await ctx.enforce_model_cache_budget()

        assert protected_sets == [{repo_id}]
        assert await ctx.protected_model_repos() == {repo_id}
        release_ref_write.set()
        response = await asyncio.wait_for(request, timeout=2)

    assert response.status_code == status.HTTP_200_OK
    ref_path = ctx.store.model_repo_dir(repo_id) / "refs" / "main"
    assert ref_path.read_text() == commit
    assert ctx._model_capacity_reservations == {}
    assert ctx._model_capacity_protected == {}


@pytest.mark.asyncio
async def test_model_stream_uses_open_inode_across_concurrent_eviction(
    tmp_path, monkeypatch
):
    ctx = _context(tmp_path, RecordingTracker())
    ctx.config.model_cache_max_bytes = 0
    repo_id = "org/streamed"
    commit = "e" * 40
    payload = b"open file descriptors survive cache-directory eviction"
    snapshot = ctx.store.model_repo_dir(repo_id) / "snapshots" / commit
    snapshot.mkdir(parents=True)
    (snapshot / "weights.bin").write_bytes(payload)
    read_started = threading.Event()
    release_read = threading.Event()
    original_read = storage_router._read_model_chunk

    def _blocking_read(file_handle):
        read_started.set()
        assert release_read.wait(timeout=5)
        return original_read(file_handle)

    monkeypatch.setattr(storage_router, "_read_model_chunk", _blocking_read)
    async with AsyncClient(
        transport=ASGITransport(app=build_app(ctx)),
        base_url="https://storage.test",
    ) as client:
        request = asyncio.create_task(
            client.get(
                "/storage/model/file",
                params={
                    "repo_id": repo_id,
                    "revision": commit,
                    "path": "weights.bin",
                },
            )
        )
        assert await asyncio.to_thread(read_started.wait, 2)
        assert await ctx.protected_model_repos() == set()

        evicted = await ctx.enforce_model_cache_budget()

        assert evicted == ["models--org--streamed"]
        assert not snapshot.exists()
        release_read.set()
        response = await asyncio.wait_for(request, timeout=2)

    assert response.status_code == status.HTTP_200_OK
    assert response.content == payload


@pytest.mark.asyncio
async def test_distinct_model_ensures_keep_every_active_repo_protected_during_eviction(
    tmp_path, monkeypatch
):
    commits = {"org/model-a": "a" * 40, "org/model-b": "b" * 40}
    started = {repo_id: asyncio.Event() for repo_id in commits}
    release = {repo_id: asyncio.Event() for repo_id in commits}
    eviction_protected_sets = []

    class ModelTracker(RecordingTracker):
        async def consume_model_ensure_capability(
            self, _capability, request_id, repo_id, revision, requested_revision
        ):
            return {
                "request_id": request_id,
                "target_server_id": "storage-target",
                "repo_id": repo_id,
                "revision": revision,
                "requested_revision": requested_revision,
            }

    async def _capacity(*_args, **_kwargs):
        return 1, 0, False

    async def _ensure(_config, _store, _tracker, repo_id, _revision):
        started[repo_id].set()
        await release[repo_id].wait()
        return True

    def _record_eviction(_max_bytes, _headroom, protected):
        eviction_protected_sets.append(set(protected))
        return []

    monkeypatch.setattr(
        "chutes_storage_node.router.models.model_capacity_requirement", _capacity
    )
    monkeypatch.setattr("chutes_storage_node.router.models.ensure_model", _ensure)
    tracker = ModelTracker()
    ctx = _context(tmp_path, tracker)
    ctx._ensure_sema = asyncio.Semaphore(2)
    monkeypatch.setattr(ctx.store, "has_model", lambda *_args: False)
    monkeypatch.setattr(ctx.store, "enforce_model_cache_budget", _record_eviction)
    app = build_app(ctx)

    async def _request(client, repo_id):
        revision = commits[repo_id]
        return await client.post(
            "/storage/model/ensure",
            json={
                "repo_id": repo_id,
                "revision": revision,
                "requested_revision": revision,
                "request_id": f"request-{repo_id}",
                "capability": f"capability-{repo_id}",
            },
        )

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="https://storage.test",
    ) as client:
        first = asyncio.create_task(_request(client, "org/model-a"))
        second = asyncio.create_task(_request(client, "org/model-b"))
        await asyncio.wait_for(
            asyncio.gather(*(event.wait() for event in started.values())),
            timeout=2,
        )
        eviction_protected_sets.clear()

        release["org/model-a"].set()
        first_response = await asyncio.wait_for(first, timeout=2)

        assert first_response.status_code == status.HTTP_200_OK
        assert eviction_protected_sets == [{"org/model-a", "org/model-b"}]
        second_key = f"org/model-b@{commits['org/model-b']}"
        assert ctx._model_capacity_protected == {second_key: "org/model-b"}

        release["org/model-b"].set()
        second_response = await asyncio.wait_for(second, timeout=2)

    assert second_response.status_code == status.HTTP_200_OK
    assert eviction_protected_sets[-1] == {"org/model-b"}
    assert ctx._model_capacity_reservations == {}
    assert ctx._model_capacity_protected == {}


@pytest.mark.asyncio
async def test_announcer_eviction_serializes_against_new_model_protection(
    tmp_path, monkeypatch
):
    ctx = _context(tmp_path, RecordingTracker())
    ctx.config.announce_interval_seconds = 3600
    await ctx.protect_model_capacity("active-a", "org/model-a")
    eviction_started = threading.Event()
    release_eviction = threading.Event()
    protected_sets = []

    def _blocking_eviction(_max_bytes, _headroom, protected):
        protected_sets.append(set(protected))
        eviction_started.set()
        assert release_eviction.wait(timeout=5)
        return []

    monkeypatch.setattr(ctx.store, "enforce_model_cache_budget", _blocking_eviction)
    announcer = asyncio.create_task(storage_service._periodic_announce(ctx))
    assert await asyncio.to_thread(eviction_started.wait, 2)

    protect_b = asyncio.create_task(
        ctx.protect_model_capacity("active-b", "org/model-b")
    )
    await asyncio.sleep(0.05)
    assert not protect_b.done()
    assert ctx._model_capacity_lock.locked()

    release_eviction.set()
    await asyncio.wait_for(protect_b, timeout=2)
    assert protected_sets == [{"org/model-a"}]
    assert await ctx.protected_model_repos() == {"org/model-a", "org/model-b"}

    announcer.cancel()
    with pytest.raises(asyncio.CancelledError):
        await announcer
    await ctx.release_model_capacity("active-a")
    await ctx.release_model_capacity("active-b")


@pytest.mark.asyncio
async def test_cancelled_model_eviction_drains_before_unlock_or_reservation_release(
    tmp_path, monkeypatch
):
    ctx = _context(tmp_path, RecordingTracker())
    await ctx.protect_model_capacity("active", "org/model")
    eviction_started = threading.Event()
    release_eviction = threading.Event()

    def _blocking_eviction(_max_bytes, _headroom, protected):
        assert protected == {"org/model"}
        eviction_started.set()
        assert release_eviction.wait(timeout=5)
        return []

    monkeypatch.setattr(ctx.store, "enforce_model_cache_budget", _blocking_eviction)
    eviction = asyncio.create_task(ctx.enforce_model_cache_budget())
    assert await asyncio.to_thread(eviction_started.wait, 2)

    eviction.cancel()
    await asyncio.sleep(0.05)
    assert not eviction.done()
    assert ctx._model_capacity_lock.locked()
    assert ctx._model_capacity_protected == {"active": "org/model"}

    release_eviction.set()
    with pytest.raises(asyncio.CancelledError):
        await eviction
    assert not ctx._model_capacity_lock.locked()
    assert ctx._model_capacity_protected == {"active": "org/model"}

    await ctx.release_model_capacity("active")
    assert ctx._model_capacity_reservations == {}
    assert ctx._model_capacity_protected == {}


@pytest.mark.asyncio
async def test_repair_descriptor_leases_each_target_only_when_executed(
    tmp_path, monkeypatch
):
    payload = b"authoritative repair ciphertext"
    expected = hashlib.sha256(payload).hexdigest()
    tracker = RecordingTracker()
    ctx = _context(tmp_path, tracker)
    object_path = ctx.store.object_path(VOLUME_ID, OBJECT_ID)
    object_path.parent.mkdir(parents=True, exist_ok=True)
    object_path.write_bytes(payload)
    calls = []

    async def execute_transfer(
        _ctx,
        volume_id,
        object_id,
        peer,
        ciphertext_sha256,
        ciphertext_size_bytes,
    ):
        calls.append(
            (
                volume_id,
                object_id,
                peer["server_id"],
                ciphertext_sha256,
                ciphertext_size_bytes,
            )
        )
        return True

    monkeypatch.setattr("chutes_storage_node.service.replicate_object", execute_transfer)
    task = {
        "object_id": OBJECT_ID,
        "volume_id": VOLUME_ID,
        "ciphertext_sha256": expected,
        "ciphertext_size_bytes": len(payload),
        "peers": [
            {"server_id": "target-a"},
            {"server_id": "target-b"},
        ],
    }
    assert "capability" not in task and "grant" not in task

    await _execute_repair_task(ctx, task)

    assert calls == [
        (VOLUME_ID, OBJECT_ID, "target-a", expected, len(payload)),
        (VOLUME_ID, OBJECT_ID, "target-b", expected, len(payload)),
    ]


@pytest.mark.asyncio
async def test_corrupt_repair_source_is_evicted_without_transfer(tmp_path, monkeypatch):
    tracker = RecordingTracker()
    ctx = _context(tmp_path, tracker)
    object_path = ctx.store.object_path(VOLUME_ID, OBJECT_ID)
    object_path.parent.mkdir(parents=True, exist_ok=True)
    object_path.write_bytes(b"corrupt")

    async def unexpected_transfer(*_args, **_kwargs):
        raise AssertionError("corrupt source must not request a capability")

    monkeypatch.setattr(
        "chutes_storage_node.service.replicate_object", unexpected_transfer
    )
    await _execute_repair_task(
        ctx,
        {
            "object_id": OBJECT_ID,
            "volume_id": VOLUME_ID,
            "ciphertext_sha256": "f" * 64,
            "ciphertext_size_bytes": 7,
            "peers": [{"server_id": "target"}],
        },
    )

    assert tracker.receipts == [
        {
            "object_id": OBJECT_ID,
            "status": "evicted",
            "error": "repair_source_hash_mismatch",
        }
    ]
    assert not ctx.store.has_object(VOLUME_ID, OBJECT_ID)


@pytest.mark.asyncio
async def test_initial_copy_aborts_when_source_no_longer_matches_receipt(tmp_path):
    tracker = RecordingTracker()
    ctx = _context(tmp_path, tracker)
    object_path = ctx.store.object_path(VOLUME_ID, OBJECT_ID)
    object_path.parent.mkdir(parents=True, exist_ok=True)
    object_path.write_bytes(b"corrupt source")

    with pytest.raises(SourceIntegrityError):
        await replicate_object(
            ctx,
            VOLUME_ID,
            OBJECT_ID,
            {"server_id": "target"},
            "f" * 64,
            len(b"corrupt source"),
        )

    assert not ctx.store.has_object(VOLUME_ID, OBJECT_ID)
    assert tracker.receipts == [
        {
            "object_id": OBJECT_ID,
            "status": "evicted",
            "error": "source_ciphertext_mismatch",
        }
    ]


async def _put(ctx, payload):
    async with AsyncClient(
        transport=ASGITransport(app=build_app(ctx)),
        base_url="https://storage.test",
    ) as client:
        return await client.post(
            "/storage/object/put",
            content=payload,
            headers={
                "X-ChuteFS-Volume": VOLUME_ID,
                "X-ChuteFS-Object": OBJECT_ID,
                "X-ChuteFS-Generation": GENERATION,
                "X-ChuteFS-Grant": GRANT,
            },
        )


@pytest.mark.asyncio
async def test_direct_put_verifies_exact_grant_before_assignment_lookup(tmp_path):
    tracker = RecordingTracker(projected_size_bytes=0)
    ctx = _context(tmp_path, tracker)
    async with AsyncClient(
        transport=ASGITransport(app=build_app(ctx)),
        base_url="https://storage.test",
    ) as client:
        response = await client.post(
            "/storage/object/put",
            content=b"",
            headers={
                "X-ChuteFS-Volume": VOLUME_ID,
                "X-ChuteFS-Object": OBJECT_ID,
                "X-ChuteFS-Generation": GENERATION,
                "X-ChuteFS-Grant": "invalid-grant",
            },
        )

    assert response.status_code == status.HTTP_403_FORBIDDEN
    assert tracker.authority_events == [("grant", OBJECT_ID, GENERATION)]


@pytest.mark.asyncio
async def test_direct_put_rejects_assignment_generation_mismatch_after_grant(
    tmp_path,
):
    class MismatchedTracker(RecordingTracker):
        async def replica_authorization(self, object_id):
            result = await super().replica_authorization(object_id)
            result["generation"] = "another-generation"
            return result

    tracker = MismatchedTracker(projected_size_bytes=0)
    response = await _put(_context(tmp_path, tracker), b"")

    assert response.status_code == status.HTTP_403_FORBIDDEN
    assert tracker.authority_events == [
        ("grant", OBJECT_ID, GENERATION),
        ("authorization", OBJECT_ID),
    ]


@pytest.mark.asyncio
async def test_independent_primaries_publish_distinct_cfs6_attempts(tmp_path):
    """Two primaries of one generation seal distinct attempts (a deterministic re-seal would reuse
    the AES-GCM keystream); each decrypts to the payload under the tracker salt.
    """
    payload = b"same upload through either primary"
    tracker_a = RecordingTracker(projected_size_bytes=len(payload))
    tracker_b = RecordingTracker(projected_size_bytes=len(payload))
    ctx_a = _context(tmp_path / "primary-a", tracker_a)
    ctx_b = _context(tmp_path / "primary-b", tracker_b)

    response_a = await _put(ctx_a, payload)
    response_b = await _put(ctx_b, payload)

    assert response_a.status_code == status.HTTP_200_OK
    assert response_b.status_code == status.HTTP_200_OK
    bytes_a = b"".join(ctx_a.store.read_object(VOLUME_ID, OBJECT_ID))
    bytes_b = b"".join(ctx_b.store.read_object(VOLUME_ID, OBJECT_ID))
    assert bytes_a.startswith(crypto.MAGIC_V6) and bytes_b.startswith(crypto.MAGIC_V6)
    assert (
        len(bytes_a)
        == len(bytes_b)
        == crypto.ciphertext_size_for_plaintext(len(payload))
    )
    assert bytes_a != bytes_b
    assert response_a.json()["sha256"] != response_b.json()["sha256"]
    for blob in (bytes_a, bytes_b):
        assert (
            b"".join(
                crypto.decrypt_stream(
                    tracker_a.volume_key,
                    iter([blob]),
                    volume_id=VOLUME_ID,
                    object_id=OBJECT_ID,
                    salt=base64.b64decode(tracker_a.salt),
                )
            )
            == payload
        )
    assert tracker_a.receipts[0]["status"] == "stored"
    assert tracker_b.receipts[0]["status"] == "stored"


@pytest.mark.asyncio
async def test_generation_retry_never_overwrites_different_final_bytes(tmp_path):
    first = b"first"
    second = b"other"
    tracker = RecordingTracker(projected_size_bytes=len(first))
    ctx = _context(tmp_path, tracker)

    assert (await _put(ctx, first)).status_code == status.HTTP_200_OK
    rejected = await _put(ctx, second)

    assert rejected.status_code == status.HTTP_409_CONFLICT
    plaintext = b"".join(
        crypto.decrypt_stream(
            tracker.volume_key,
            ctx.store.read_object(VOLUME_ID, OBJECT_ID),
            volume_id=VOLUME_ID,
            object_id=OBJECT_ID,
            salt=base64.b64decode(tracker.salt),
        )
    )
    assert plaintext == first
    assert not list((tmp_path / "chutefs" / "objects" / ".staging").rglob("*.part"))


@pytest.mark.asyncio
async def test_wrong_plaintext_size_removes_uncommitted_generation(tmp_path):
    tracker = RecordingTracker(projected_size_bytes=3)
    ctx = _context(tmp_path, tracker)

    response = await _put(ctx, b"four")

    assert response.status_code == status.HTTP_409_CONFLICT
    assert not ctx.store.has_object(VOLUME_ID, OBJECT_ID)
    assert tracker.receipts == [
        {
            "object_id": OBJECT_ID,
            "status": "evicted",
            "error": "plaintext_size_mismatch",
        }
    ]
    assert not ctx.store.list_replication_journals()


@pytest.mark.asyncio
async def test_zero_underdeclared_put_never_consumes_object_disk(tmp_path):
    tracker = RecordingTracker(projected_size_bytes=0)
    ctx = _context(tmp_path, tracker)

    response = await _put(ctx, b"not-empty")

    assert response.status_code == status.HTTP_409_CONFLICT
    assert not ctx.store.has_object(VOLUME_ID, OBJECT_ID)
    assert not list((tmp_path / "chutefs" / "objects").rglob("*.part"))
    assert ctx._capacity_reservations == {}


@pytest.mark.asyncio
async def test_plaintext_limit_accounts_for_cfs6_ciphertext_overhead_before_body(
    tmp_path,
):
    tracker = RecordingTracker(projected_size_bytes=1)
    ctx = _context(tmp_path, tracker, max_object_bytes=100)

    response = await _put(ctx, b"x")

    assert crypto.ciphertext_size_for_plaintext(1) == 101
    assert response.status_code == status.HTTP_413_REQUEST_ENTITY_TOO_LARGE
    assert not ctx.store.has_object(VOLUME_ID, OBJECT_ID)
    assert ctx._capacity_reservations == {}


@pytest.mark.asyncio
async def test_concurrent_direct_puts_share_exact_capacity_reservations(tmp_path):
    class ConcurrentTracker(RecordingTracker):
        async def replica_authorization(self, object_id):
            return {
                "object_id": object_id,
                "volume_id": VOLUME_ID,
                "generation": GENERATION,
                "placement_status": "pending",
                "lifecycle_state": "pending",
                "storage_incarnation": self.storage_incarnation,
                "projected_size_bytes": 10,
                "salt": self.salt,
                "ciphertext_sha256": None,
                "pending_deadline": None,
            }

        async def object_replicas(self, _object_id):
            return []

    tracker = ConcurrentTracker()
    ctx = _context(tmp_path, tracker)
    # A CFS6 container of 10 plaintext bytes is 110 bytes; room for one, not two.
    ctx.store.disk_free_bytes = lambda: 200
    app = build_app(ctx)
    body_started = asyncio.Event()
    release_body = asyncio.Event()

    async def blocked_body():
        body_started.set()
        await release_body.wait()
        yield b"0123456789"

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="https://storage.test"
    ) as client:
        first = asyncio.create_task(
            client.post(
                "/storage/object/put",
                content=blocked_body(),
                headers={
                    "X-ChuteFS-Volume": VOLUME_ID,
                    "X-ChuteFS-Object": OBJECT_A,
                    "X-ChuteFS-Generation": GENERATION,
                    "X-ChuteFS-Grant": GRANT,
                },
            )
        )
        await body_started.wait()
        second = await client.post(
            "/storage/object/put",
            content=b"0123456789",
            headers={
                "X-ChuteFS-Volume": VOLUME_ID,
                "X-ChuteFS-Object": OBJECT_B,
                "X-ChuteFS-Generation": GENERATION,
                "X-ChuteFS-Grant": GRANT,
            },
        )
        release_body.set()
        first_response = await first

    assert crypto.ciphertext_size_for_plaintext(10) == 110
    assert first_response.status_code == status.HTTP_200_OK
    assert second.status_code == status.HTTP_507_INSUFFICIENT_STORAGE
    assert ctx._capacity_reservations == {}
    assert ctx.store.has_object(VOLUME_ID, OBJECT_A)
    assert not ctx.store.has_object(VOLUME_ID, OBJECT_B)


@pytest.mark.asyncio
async def test_tracker_rejection_removes_new_bytes_without_damaging_prior_generation(
    tmp_path,
):
    class RejectingTracker(RecordingTracker):
        async def announce_replicas(self, placements):
            self.receipts.extend(placements)
            return 0

    payload = b"new generation"
    tracker = RejectingTracker(projected_size_bytes=len(payload))
    ctx = _context(tmp_path, tracker)
    old_path = ctx.store.object_path(VOLUME_ID, OLD_OBJECT_ID)
    old_path.parent.mkdir(parents=True, exist_ok=True)
    old_path.write_bytes(b"committed-old-ciphertext")

    response = await _put(ctx, payload)

    assert response.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
    assert old_path.read_bytes() == b"committed-old-ciphertext"
    assert not ctx.store.has_object(VOLUME_ID, OBJECT_ID)
    assert not ctx.store.list_replication_journals()


@pytest.mark.asyncio
async def test_rejected_direct_receipt_preserves_identical_preexisting_replica(
    tmp_path,
):
    class ToggleReceiptTracker(RecordingTracker):
        reject_receipts = False

        async def announce_replicas(self, placements):
            self.receipts.extend(placements)
            return 0 if self.reject_receipts else len(placements)

    payload = b"same deterministic generation"
    tracker = ToggleReceiptTracker(projected_size_bytes=len(payload))
    ctx = _context(tmp_path, tracker)

    first = await _put(ctx, payload)
    assert first.status_code == status.HTTP_200_OK
    object_path = ctx.store.object_path(VOLUME_ID, OBJECT_ID)
    preexisting = object_path.read_bytes()
    tracker.receipts.clear()
    tracker.reject_receipts = True

    rejected = await _put(ctx, payload)

    assert rejected.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
    assert object_path.read_bytes() == preexisting
    assert [receipt["status"] for receipt in tracker.receipts] == ["stored"]
    assert not ctx.store.list_replication_journals()
    assert not list((tmp_path / "chutefs" / "objects" / ".staging").rglob("*.part"))


def _staging_parts(tmp_path):
    return list((tmp_path / "chutefs" / "objects" / ".staging").rglob("*.part"))


class _ValidatorReceiptTracker(RecordingTracker):
    """A stand-in for the Chutes validator's replica-receipt check for one placement.

    ``proof`` is the placement's recorded proof: ``"direct_upload"`` counts a ``stored`` receipt
    only when its ciphertext hash/size and plaintext pair equal the first recorded receipt;
    ``"replication_capability"`` refuses every ``stored`` receipt (conflicting_possession_receipt).
    One peer is assigned so the primary's replication path runs its local-hash check.
    """

    def __init__(self, *, proof=None, peer=True, **kwargs):
        super().__init__(**kwargs)
        self.proof = proof
        self.first_receipt = None
        self.peer = peer
        self.peer_cert_calls = []

    async def announce_replicas(self, placements):
        self.receipts.extend(placements)
        counted = 0
        for placement in placements:
            if placement.get("status") != "stored":
                continue
            identity = (
                placement["ciphertext_sha256"],
                placement["ciphertext_size_bytes"],
                placement["plaintext_size_bytes"],
                placement["plaintext_sha256"],
            )
            if self.proof == "replication_capability":
                continue
            if self.first_receipt is None:
                self.first_receipt = identity
                self.proof = "direct_upload"
                counted += 1
            elif identity == self.first_receipt:
                counted += 1
        return counted

    async def object_replicas(self, object_id):
        assert object_id == OBJECT_ID
        if not self.peer:
            return []
        return [{"server_id": "storage-peer", "host": "peer.test", "port": 8445}]

    async def peer_cert(self, server_id):
        self.peer_cert_calls.append(server_id)
        return None


def _hold_replica(source_ctx, target_ctx):
    """Place the source node's exact final bytes on the target (a completed replication)."""
    data = source_ctx.store.object_path(VOLUME_ID, OBJECT_ID).read_bytes()
    target = target_ctx.store.object_path(VOLUME_ID, OBJECT_ID)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return data


@pytest.mark.asyncio
async def test_direct_put_writes_cfs6_within_exact_budget(tmp_path):
    payload = b"exact cfs6 budget" * 3
    tracker = RecordingTracker(projected_size_bytes=len(payload))
    ctx = _context(tmp_path, tracker)

    response = await _put(ctx, payload)

    assert response.status_code == status.HTTP_200_OK
    stored = ctx.store.object_path(VOLUME_ID, OBJECT_ID).read_bytes()
    assert stored.startswith(crypto.MAGIC_V6)
    assert len(stored) == crypto.ciphertext_size_for_plaintext(len(payload))
    assert response.json()["ciphertext_bytes"] == len(stored)
    assert response.json()["sha256"] == hashlib.sha256(stored).hexdigest()
    assert tracker.receipts == [
        {
            "object_id": OBJECT_ID,
            "status": "stored",
            "ciphertext_sha256": hashlib.sha256(stored).hexdigest(),
            "ciphertext_size_bytes": len(stored),
            "plaintext_size_bytes": len(payload),
            "plaintext_sha256": hashlib.sha256(payload).hexdigest(),
        }
    ]


@pytest.mark.asyncio
async def test_repeat_put_same_node_is_idempotent_under_cfs6(tmp_path):
    """A repeat PUT of a held generation links no second ciphertext (its CFS6 bytes differ) and
    answers with the stored receipt, which the stand-in validator counts at the primary; the node
    does not evict itself.
    """
    payload = b"retried after a lost response"
    tracker = _ValidatorReceiptTracker(projected_size_bytes=len(payload))
    ctx = _context(tmp_path, tracker)

    first = await _put(ctx, payload)
    assert first.status_code == status.HTTP_200_OK
    stored = ctx.store.object_path(VOLUME_ID, OBJECT_ID).read_bytes()

    second = await _put(ctx, payload)

    assert second.status_code == status.HTTP_200_OK
    assert second.json()["sha256"] == first.json()["sha256"]
    assert second.json()["ciphertext_bytes"] == first.json()["ciphertext_bytes"]
    assert ctx.store.object_path(VOLUME_ID, OBJECT_ID).read_bytes() == stored
    announced = [receipt for receipt in tracker.receipts]
    assert [receipt["status"] for receipt in announced] == ["stored", "stored"]
    assert announced[0] == announced[1]
    assert announced[1]["ciphertext_sha256"] == hashlib.sha256(stored).hexdigest()
    # The replication path ran its local-hash check against the stored hash: no source eviction.
    assert tracker.peer_cert_calls == ["storage-peer", "storage-peer"]
    assert ctx.store.has_object(VOLUME_ID, OBJECT_ID)
    assert not ctx.store.list_replication_journals()
    assert not _staging_parts(tmp_path)


@pytest.mark.parametrize("holder", ["primary", "replica"])
@pytest.mark.asyncio
async def test_repeat_put_with_different_plaintext_is_refused_without_self_eviction(
    tmp_path, holder
):
    first_payload = b"first plaintext bytes"
    second_payload = b"other plaintext bytes"
    assert len(first_payload) == len(second_payload)
    if holder == "primary":
        tracker = _ValidatorReceiptTracker(projected_size_bytes=len(first_payload))
        ctx = _context(tmp_path, tracker)
        assert (await _put(ctx, first_payload)).status_code == status.HTTP_200_OK
    else:
        source = _context(
            tmp_path / "source",
            _ValidatorReceiptTracker(projected_size_bytes=len(first_payload), peer=False),
        )
        assert (await _put(source, first_payload)).status_code == status.HTTP_200_OK
        tracker = _ValidatorReceiptTracker(
            projected_size_bytes=len(first_payload), proof="replication_capability"
        )
        ctx = _context(tmp_path, tracker)
        _hold_replica(source, ctx)
    stored = ctx.store.object_path(VOLUME_ID, OBJECT_ID).read_bytes()
    tracker.receipts.clear()

    response = await _put(ctx, second_payload)

    assert response.status_code == status.HTTP_409_CONFLICT
    assert response.json()["detail"]["code"] == "generation_plaintext_conflict"
    assert tracker.receipts == []  # no announcement at all, no self-eviction
    assert ctx.store.object_path(VOLUME_ID, OBJECT_ID).read_bytes() == stored
    assert not ctx.store.list_replication_journals()
    assert not _staging_parts(tmp_path)


@pytest.mark.asyncio
async def test_lost_response_failover_to_a_replica_holder_keeps_the_replica_and_503s(
    tmp_path,
):
    """The Chutes validator refuses a replica holder's direct receipt, so the failover answers 503
    with its replica intact; the caller's same-request-id replay commits through the primary.
    """
    payload = b"primary stored this, response lost"
    source = _context(
        tmp_path / "primary",
        _ValidatorReceiptTracker(projected_size_bytes=len(payload), peer=False),
    )
    assert (await _put(source, payload)).status_code == status.HTTP_200_OK
    tracker = _ValidatorReceiptTracker(
        projected_size_bytes=len(payload), proof="replication_capability"
    )
    ctx = _context(tmp_path, tracker)
    replica = _hold_replica(source, ctx)

    response = await _put(ctx, payload)

    assert response.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
    assert ctx.store.object_path(VOLUME_ID, OBJECT_ID).read_bytes() == replica
    assert tracker.receipts == [
        {
            "object_id": OBJECT_ID,
            "status": "stored",
            "ciphertext_sha256": hashlib.sha256(replica).hexdigest(),
            "ciphertext_size_bytes": len(replica),
            "plaintext_size_bytes": len(payload),
            "plaintext_sha256": hashlib.sha256(payload).hexdigest(),
        }
    ]
    assert not ctx.store.list_replication_journals()
    assert not _staging_parts(tmp_path)


@pytest.mark.parametrize("shape", ["failed_tag", "cfs4", "truncated_cfs6"])
@pytest.mark.asyncio
async def test_undecryptable_existing_object_is_evicted_refused_and_kept(
    tmp_path, shape
):
    """A held generation that fails to decrypt (a failed tag, a CFS4 container, a truncated CFS6
    file) answers eviction ``local_ciphertext_invalid`` + 409, and the file this attempt did not
    create stays in place: only what the rejected attempt created is deleted.
    """
    payload = b"fresh attempt over a held file"
    tracker = RecordingTracker(projected_size_bytes=len(payload))
    ctx = _context(tmp_path, tracker)
    path = ctx.store.object_path(VOLUME_ID, OBJECT_ID)
    size = crypto.ciphertext_size_for_plaintext(len(payload))
    if shape == "truncated_cfs6":
        assert (await _put(ctx, payload)).status_code == status.HTTP_200_OK
        held = path.read_bytes()[:-8]
        path.write_bytes(held)
        tracker.receipts.clear()
    else:
        magic = crypto.MAGIC_V6 if shape == "failed_tag" else b"CFS4"
        held = magic + os.urandom(size - 4)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(held)

    response = await _put(ctx, payload)

    assert response.status_code == status.HTTP_409_CONFLICT
    assert response.json()["detail"]["code"] == "local_ciphertext_invalid"
    assert tracker.receipts == [
        {
            "object_id": OBJECT_ID,
            "status": "evicted",
            "error": "local_ciphertext_invalid",
        }
    ]
    assert ctx.store.has_object(VOLUME_ID, OBJECT_ID)
    assert path.read_bytes() == held
    assert not ctx.store.list_replication_journals()
    assert not _staging_parts(tmp_path)


@pytest.mark.asyncio
async def test_publication_types_the_existing_generation_conflict(tmp_path):
    ctx = _context(tmp_path, RecordingTracker())
    record = {"receipt_kind": "direct", "volume_id": VOLUME_ID, "object_id": OBJECT_ID}
    first = b"stored ciphertext"
    await _write_async(
        ctx.store,
        VOLUME_ID,
        OBJECT_ID,
        _iter_to_async(iter([first])),
        publication_record={
            **record,
            "plaintext_size_bytes": 1,
            "plaintext_sha256": "a" * 64,
        },
    )
    for journal, _record in ctx.store.list_replication_journals():
        ctx.store.remove_replication_journal(journal)

    # A direct receipt with other bytes: typed 409 naming the stored identity, stored bytes kept,
    # the discarded attempt's journal and staging file removed.
    with pytest.raises(storage_publication.ExistingGenerationError) as conflict:
        await _write_async(
            ctx.store,
            VOLUME_ID,
            OBJECT_ID,
            _iter_to_async(iter([b"other ciphertext!"])),
            publication_record={
                **record,
                "plaintext_size_bytes": 1,
                "plaintext_sha256": "b" * 64,
            },
        )
    assert isinstance(conflict.value, HTTPException)
    assert conflict.value.status_code == status.HTTP_409_CONFLICT
    assert conflict.value.detail == (
        "Immutable object generation already contains different ciphertext."
    )
    assert conflict.value.existing_sha256 == hashlib.sha256(first).hexdigest()
    assert conflict.value.existing_size == len(first)
    assert ctx.store.object_path(VOLUME_ID, OBJECT_ID).read_bytes() == first
    assert not ctx.store.list_replication_journals()
    assert not _staging_parts(tmp_path)

    # Identical bytes still succeed without a new link.
    written, sha256, created, journal = await _write_async(
        ctx.store, VOLUME_ID, OBJECT_ID, _iter_to_async(iter([first]))
    )
    assert (written, sha256, created, journal) == (
        len(first),
        hashlib.sha256(first).hexdigest(),
        False,
        None,
    )

    # A capability receipt: the differing final object is deleted, plain 409.
    with pytest.raises(HTTPException) as capability_conflict:
        await _write_async(
            ctx.store,
            VOLUME_ID,
            OBJECT_ID,
            _iter_to_async(iter([b"capability bytes!"])),
            publication_record={
                "receipt_kind": "capability",
                "capability": "one-use",
                "volume_id": VOLUME_ID,
                "object_id": OBJECT_ID,
            },
        )
    assert capability_conflict.value.status_code == status.HTTP_409_CONFLICT
    assert not isinstance(
        capability_conflict.value, storage_publication.ExistingGenerationError
    )
    assert not ctx.store.has_object(VOLUME_ID, OBJECT_ID)


@pytest.mark.asyncio
async def test_ambiguous_primary_receipt_keeps_journal_until_recovery(tmp_path):
    class FlakyTracker(RecordingTracker):
        def __init__(self):
            super().__init__(projected_size_bytes=len(b"primary bytes"))
            self.fail_once = True

        async def announce_replicas(self, placements):
            if self.fail_once:
                self.fail_once = False
                raise ConnectionError("receipt response lost")
            return await super().announce_replicas(placements)

    payload = b"primary bytes"
    tracker = FlakyTracker()
    ctx = _context(tmp_path, tracker)
    async with AsyncClient(
        transport=ASGITransport(app=build_app(ctx), raise_app_exceptions=False),
        base_url="https://storage.test",
    ) as client:
        response = await client.post(
            "/storage/object/put",
            content=payload,
            headers={
                "X-ChuteFS-Volume": VOLUME_ID,
                "X-ChuteFS-Object": OBJECT_ID,
                "X-ChuteFS-Generation": GENERATION,
                "X-ChuteFS-Grant": GRANT,
            },
        )

    assert response.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
    assert ctx.store.has_object(VOLUME_ID, OBJECT_ID)
    assert len(ctx.store.list_replication_journals()) == 1

    await _recover_pending_replications(ctx)

    assert ctx.store.has_object(VOLUME_ID, OBJECT_ID)
    assert not ctx.store.list_replication_journals()
    assert tracker.receipts == [
        {
            "object_id": OBJECT_ID,
            "status": "stored",
            "ciphertext_sha256": ctx.store.object_sha256(VOLUME_ID, OBJECT_ID),
            "ciphertext_size_bytes": ctx.store.object_size(VOLUME_ID, OBJECT_ID),
            "plaintext_size_bytes": len(payload),
            "plaintext_sha256": hashlib.sha256(payload).hexdigest(),
        }
    ]


@pytest.mark.asyncio
async def test_recovery_waits_for_live_generation_publication(tmp_path):
    tracker = RecordingTracker()
    ctx = _context(tmp_path, tracker)
    payload = b"live publication"
    expected = hashlib.sha256(payload).hexdigest()
    object_path = ctx.store.object_path(VOLUME_ID, OBJECT_ID)
    object_path.parent.mkdir(parents=True, exist_ok=True)
    object_path.write_bytes(payload)
    journal = ctx.store.write_replication_journal(
        {
            "receipt_kind": "direct",
            "volume_id": VOLUME_ID,
            "object_id": OBJECT_ID,
            "ciphertext_sha256": expected,
            "ciphertext_size_bytes": len(payload),
            "plaintext_size_bytes": len(payload),
            "plaintext_sha256": hashlib.sha256(payload).hexdigest(),
        }
    )

    async with ctx.object_write_lock(VOLUME_ID, OBJECT_ID):
        recovery = asyncio.create_task(_recover_pending_replications(ctx))
        await asyncio.sleep(0.01)
        assert not recovery.done()
        ctx.store.remove_replication_journal(journal)
    await recovery

    assert ctx.store.has_object(VOLUME_ID, OBJECT_ID)
    assert tracker.receipts == []


class _StopAnnouncer(Exception):
    pass


@pytest.mark.asyncio
async def test_storage_node_makes_no_adoption_call(
    tmp_path, monkeypatch
):
    """The storage node makes no adoption call: one pass publishes the inventory page and
    touches no local file.
    """

    class AdoptionRecordingTracker(RecordingTracker):
        def __init__(self):
            super().__init__()
            self.adoption_calls = []

        async def adopt_legacy_replicas(self, objects):
            self.adoption_calls.append(("adopt", objects))
            return []

        async def legacy_adoption_metadata(self, object_id):
            self.adoption_calls.append(("metadata", object_id))
            return None

    tracker = AdoptionRecordingTracker()
    ctx = _context(tmp_path, tracker)
    ctx.config.announce_interval_seconds = 60
    cfs6 = ctx.store.object_path(VOLUME_ID, OBJECT_ID)
    cfs6.parent.mkdir(parents=True, exist_ok=True)
    cfs6.write_bytes(await _sealed_cfs6(tracker, b"current object"))
    cfs2 = ctx.store.object_path(VOLUME_ID, CFS2_OBJECT_ID)
    cfs2.write_bytes(b"CFS2" + b"s" * 32 + b"frame bytes")
    before = {path: path.read_bytes() for path in (cfs6, cfs2)}

    async def _one_pass(_seconds):
        raise _StopAnnouncer()

    monkeypatch.setattr(storage_service.asyncio, "sleep", _one_pass)
    with pytest.raises(_StopAnnouncer):
        await storage_service._periodic_announce(ctx)

    assert tracker.adoption_calls == []
    assert len(tracker.inventory_pages) == 1
    _snapshot, entries, complete = tracker.inventory_pages[0]
    assert complete is True
    assert {entry["object_id"] for entry in entries} == {OBJECT_ID, CFS2_OBJECT_ID}
    assert {path: path.read_bytes() for path in before} == before
    assert not (Path(ctx.store.objects_dir) / ".legacy-quarantine").exists()
    assert not hasattr(ctx, "legacy_adoption_complete")


@pytest.mark.asyncio
async def test_tracker_outage_never_deletes_inventory_bytes(tmp_path):
    class OfflineTracker(RecordingTracker):
        async def record_inventory_page(self, snapshot_id, entries, complete):
            raise ConnectionError("tracker unavailable")

    tracker = OfflineTracker()
    ctx = _context(tmp_path, tracker)
    payload = b"valid finalized bytes"
    path = ctx.store.object_path(VOLUME_ID, OBJECT_ID)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)

    with pytest.raises(ConnectionError, match="tracker unavailable"):
        await _publish_inventory_page(ctx)

    assert path.read_bytes() == payload
    assert ctx.inventory_snapshot_id is not None
    assert ctx.inventory_after is None


@pytest.mark.asyncio
async def test_model_inventory_pages_beyond_one_thousand_and_retries_final_page(
    tmp_path,
):
    class InterruptedTracker(RecordingTracker):
        def __init__(self):
            super().__init__()
            self.fail_final_once = True

        async def announce_models(
            self, disk_free_gb, snapshot_id, page_index, holdings, complete
        ):
            if complete and self.fail_final_once:
                self.fail_final_once = False
                raise ConnectionError("final model snapshot page interrupted")
            return await super().announce_models(
                disk_free_gb,
                snapshot_id,
                page_index,
                holdings,
                complete,
            )

    tracker = InterruptedTracker()
    ctx = _context(tmp_path, tracker)
    holdings = [
        {
            "repo_id": f"org/model-{index:04d}",
            "revision": f"{index:040x}",
            "bytes": index,
        }
        for index in range(1005)
    ]

    await _publish_model_inventory_page(ctx, holdings)
    snapshot_id = ctx.model_inventory_snapshot_id
    assert snapshot_id is not None
    assert ctx.model_inventory_offset == 1000
    assert len(tracker.model_pages[0][3]) == 1000
    assert tracker.model_pages[0][4] is False

    with pytest.raises(ConnectionError, match="interrupted"):
        await _publish_model_inventory_page(ctx, list(reversed(holdings)))
    assert ctx.model_inventory_snapshot_id == snapshot_id
    assert ctx.model_inventory_offset == 1000
    assert ctx.model_inventory_page_index == 1

    await _publish_model_inventory_page(ctx, [])
    assert ctx.model_inventory_snapshot_id is None
    assert tracker.model_pages[-1][1] == snapshot_id
    assert tracker.model_pages[-1][2] == 1
    assert len(tracker.model_pages[-1][3]) == 5
    assert tracker.model_pages[-1][4] is True


@pytest.mark.asyncio
async def test_volume_erase_task_deletes_exact_generation_and_drops_key_cache(tmp_path):
    tracker = RecordingTracker()
    ctx = _context(tmp_path, tracker)
    target = ctx.store.object_path(VOLUME_ID, OBJECT_ID)
    other = ctx.store.object_path(VOLUME_ID, OTHER_OBJECT_ID)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"erase me")
    other.write_bytes(b"keep me")
    await ctx.volume_key(VOLUME_ID)
    assert VOLUME_ID in ctx._volume_keys

    await _execute_erase_task(
        ctx,
        {
            "task_id": "erase-task",
            "volume_id": VOLUME_ID,
            "object_id": OBJECT_ID,
            "storage_incarnation": tracker.storage_incarnation,
            "reason": "volume_deleted",
        },
    )

    assert not target.exists()
    assert other.read_bytes() == b"keep me"
    assert VOLUME_ID not in ctx._volume_keys
    assert tracker.erase_results == [("erase-task", True, True, None)]


@pytest.mark.asyncio
async def test_key_and_lock_caches_remain_bounded_and_clear_failures(tmp_path):
    class KeyTracker(RecordingTracker):
        async def fetch_volume_key(self, volume_id):
            if volume_id == "failure":
                raise RuntimeError("key release failed")
            return f"key:{volume_id}"

    tracker = KeyTracker()
    ctx = _context(tmp_path, tracker)
    ctx.config.key_cache_max_entries = 2
    assert await ctx.volume_key("one") == "key:one"
    assert await ctx.volume_key("two") == "key:two"
    assert await ctx.volume_key("three") == "key:three"
    assert list(ctx._volume_keys) == ["two", "three"]
    assert ctx._key_locks == {}

    with pytest.raises(RuntimeError, match="key release failed"):
        await ctx.volume_key("failure")
    assert "failure" not in ctx._volume_keys
    assert ctx._key_locks == {}


def test_model_budget_evicts_lru_without_touching_object_headroom(tmp_path):
    tracker = RecordingTracker()
    ctx = _context(tmp_path, tracker)
    old_repo = Path(ctx.store.models_dir) / "models--org--old"
    new_repo = Path(ctx.store.models_dir) / "models--org--new"
    for repo, payload in ((old_repo, b"a" * 10), (new_repo, b"b" * 10)):
        snapshot = repo / "snapshots" / "main"
        snapshot.mkdir(parents=True)
        (snapshot / "weights.bin").write_bytes(payload)
    os.utime(old_repo, (1, 1))
    os.utime(new_repo, (2, 2))
    object_path = ctx.store.object_path(VOLUME_ID, OBJECT_ID)
    object_path.parent.mkdir(parents=True, exist_ok=True)
    object_path.write_bytes(b"never evict object bytes")

    evicted = ctx.store.enforce_model_cache_budget(10, 0)

    assert evicted == ["models--org--old"]
    assert not old_repo.exists()
    assert new_repo.exists()
    assert object_path.read_bytes() == b"never evict object bytes"


@pytest.mark.asyncio
async def test_model_download_reservations_enforce_separate_cap(tmp_path):
    tracker = RecordingTracker()
    ctx = _context(tmp_path, tracker)
    ctx.config.model_cache_max_bytes = 10
    ctx.config.min_free_disk_gb = 0

    assert await ctx.reserve_model_capacity(
        "model-a",
        "org/model-a",
        6,
        0,
        verified_cache_hit=False,
    )
    assert not await ctx.reserve_model_capacity(
        "model-b",
        "org/model-b",
        6,
        0,
        verified_cache_hit=False,
    )
    assert ctx._model_capacity_reservations == {"model-a": 6}
    assert ctx._model_capacity_protected == {"model-a": "org/model-a"}
    await ctx.release_model_capacity("model-a")
    assert ctx._model_capacity_reservations == {}
    assert ctx._model_capacity_protected == {}


@pytest.mark.asyncio
async def test_cached_requested_model_is_never_selected_for_its_own_capacity_reservation(
    tmp_path,
):
    tracker = RecordingTracker()
    ctx = _context(tmp_path, tracker)
    ctx.config.model_cache_max_bytes = 4
    ctx.config.min_free_disk_gb = 0
    commit = "a" * 40
    snapshot = ctx.store.model_repo_dir("org/requested") / "snapshots" / commit
    snapshot.mkdir(parents=True)
    (snapshot / "weights").write_bytes(b"already-verified")

    assert await ctx.reserve_model_capacity(
        f"org/requested@{commit}",
        "org/requested",
        0,
        0,
        verified_cache_hit=True,
    )
    assert (snapshot / "weights").read_bytes() == b"already-verified"
    assert await ctx.protected_model_repos() == {"org/requested"}

    await ctx.release_model_capacity(f"org/requested@{commit}")
    assert ctx._model_capacity_reservations == {}
    assert ctx._model_capacity_protected == {}


@pytest.mark.asyncio
async def test_sustained_unique_model_pressure_keeps_bounded_lru_and_reservation_state(
    tmp_path,
):
    tracker = RecordingTracker()
    ctx = _context(tmp_path, tracker)
    ctx.config.model_cache_max_bytes = 18
    ctx.config.min_free_disk_gb = 0
    object_path = ctx.store.object_path(VOLUME_ID, OBJECT_ID)
    object_path.parent.mkdir(parents=True, exist_ok=True)
    object_path.write_bytes(b"object-headroom-is-not-a-model")

    for index in range(12):
        repo_id = f"org/model-{index}"
        commit = f"{index + 1:040x}"
        cache_key = f"{repo_id}@{commit}"
        assert await ctx.reserve_model_capacity(
            cache_key,
            repo_id,
            6,
            0,
            verified_cache_hit=False,
        )
        snapshot = ctx.store.model_repo_dir(repo_id) / "snapshots" / commit
        snapshot.mkdir(parents=True)
        (snapshot / "weights").write_bytes(b"x" * 6)
        ctx.store.touch_model(repo_id, commit)
        await ctx.release_model_capacity(cache_key)
        ctx.store.enforce_model_cache_budget(
            ctx.config.model_cache_max_bytes,
            0,
            {repo_id},
        )
        assert ctx.store.model_cache_bytes() <= ctx.config.model_cache_max_bytes
        assert object_path.read_bytes() == b"object-headroom-is-not-a-model"

    assert len(ctx.store.list_models()) <= 3
    assert ctx._model_capacity_reservations == {}
    assert ctx._model_capacity_protected == {}
    assert ctx._ensure_inflight == {}
    assert ctx._key_locks == {}
    assert ctx._object_locks == {}


def test_storage_owner_lock_blocks_second_process_before_mutation(tmp_path):
    data_root = tmp_path / "chutefs"
    store = ContentStore(
        str(data_root),
        str(data_root / "models"),
        str(data_root / "objects"),
    )
    commit = "a" * 40
    live_snapshot = store.model_repo_dir("org/model") / "snapshots" / commit
    live_snapshot.mkdir(parents=True)
    (live_snapshot / "weights").write_bytes(b"live")
    staged_snapshot = store.model_staging_snapshot(
        "org/model", commit, "second-owner-probe"
    )
    store.ensure_directory_durable(staged_snapshot)
    (staged_snapshot / "weights").write_bytes(b"staged")

    lock_path = store.ownership_lock_path
    lock_inode = lock_path.stat().st_ino
    assert not lock_path.is_symlink()
    assert lock_path.stat().st_mode & 0o777 == 0o600
    assert lock_path.read_text() == f"pid={os.getpid()}\n"

    child_code = textwrap.dedent("""
        import asyncio
        import sys
        from pathlib import Path
        from types import SimpleNamespace

        from chutes_storage_node.router import StorageNodeContext
        from chutes_storage_node.store import ContentStore, StorageOwnershipError

        root = Path(sys.argv[1])
        marker = Path(sys.argv[2])
        try:
            candidate = ContentStore(
                str(root), str(root / "models"), str(root / "objects")
            )
        except StorageOwnershipError:
            print("blocked-before-storage-mutation")
            raise SystemExit(73)

        context = StorageNodeContext(
            SimpleNamespace(
                max_concurrent_ensures=1,
                min_free_disk_gb=0,
                model_cache_max_bytes=0,
            ),
            candidate,
            object(),
        )
        asyncio.run(
            context.reserve_model_capacity(
                "probe", "org/model", 0, 0, verified_cache_hit=True
            )
        )
        marker.write_text("second owner reached reservation")
        staged = candidate.model_staging_snapshot(
            "org/model", "a" * 40, "second-owner-probe"
        )
        candidate.promote_model_snapshot("org/model", "a" * 40, staged)
        candidate.enforce_model_cache_budget(0, 0)
        candidate.cleanup_model_staging(0)
        candidate.close()
        """)
    mutation_marker = tmp_path / "second-owner-mutated"
    environment = os.environ.copy()
    source_root = Path(__file__).resolve().parents[2] / "src" / "chutes-storage-node"
    existing_pythonpath = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = (
        f"{source_root}{os.pathsep}{existing_pythonpath}"
        if existing_pythonpath
        else str(source_root)
    )
    result = subprocess.run(
        [sys.executable, "-c", child_code, str(data_root), str(mutation_marker)],
        cwd=Path(__file__).resolve().parents[2],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 73, result.stderr
    assert result.stdout.strip() == "blocked-before-storage-mutation"
    assert not mutation_marker.exists()
    assert (live_snapshot / "weights").read_bytes() == b"live"
    assert (staged_snapshot / "weights").read_bytes() == b"staged"
    assert lock_path.stat().st_ino == lock_inode

    store.close()
    assert lock_path.exists()
    assert lock_path.stat().st_ino == lock_inode
    reopened = ContentStore(
        str(data_root),
        str(data_root / "models"),
        str(data_root / "objects"),
    )
    try:
        assert reopened.ownership_lock_path.stat().st_ino == lock_inode
        assert reopened.cleanup_model_staging(0) == 1
        assert not staged_snapshot.exists()
        assert (live_snapshot / "weights").read_bytes() == b"live"
    finally:
        reopened.close()


@pytest.mark.asyncio
async def test_shutdown_drain_keeps_owner_until_blocked_worker_and_final_release(
    tmp_path, monkeypatch
):
    ctx = _context(tmp_path, RecordingTracker())
    worker_started = threading.Event()
    release_worker = threading.Event()

    def _blocking_eviction(_max_bytes, _headroom, _protected):
        worker_started.set()
        assert release_worker.wait(timeout=5)
        return []

    monkeypatch.setattr(ctx.store, "enforce_model_cache_budget", _blocking_eviction)
    detached = asyncio.create_task(ctx.enforce_model_cache_budget())
    ctx._ensure_inflight["blocked-worker"] = detached
    assert await asyncio.to_thread(worker_started.wait, 2)

    drain = asyncio.create_task(_drain_service_tasks(ctx, []))
    await asyncio.sleep(0.05)
    assert not drain.done()

    child_code = textwrap.dedent("""
        import sys
        from pathlib import Path

        from chutes_storage_node.store import ContentStore, StorageOwnershipError

        root = Path(sys.argv[1])
        try:
            candidate = ContentStore(
                str(root), str(root / "models"), str(root / "objects")
            )
        except StorageOwnershipError:
            print("busy")
            raise SystemExit(73)
        candidate.close()
        print("acquired")
        """)
    environment = os.environ.copy()
    source_root = Path(__file__).resolve().parents[2] / "src" / "chutes-storage-node"
    existing_pythonpath = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = (
        f"{source_root}{os.pathsep}{existing_pythonpath}"
        if existing_pythonpath
        else str(source_root)
    )

    def _probe_owner():
        return subprocess.run(
            [sys.executable, "-c", child_code, str(ctx.store.data_dir)],
            cwd=Path(__file__).resolve().parents[2],
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )

    while_worker_runs = await asyncio.to_thread(_probe_owner)
    assert while_worker_runs.returncode == 73
    assert while_worker_runs.stdout.strip() == "busy"

    release_worker.set()
    await asyncio.wait_for(drain, timeout=2)
    assert detached.done()
    assert ctx._ensure_inflight == {}

    after_shutdown_drain = await asyncio.to_thread(_probe_owner)
    assert after_shutdown_drain.returncode == 73
    assert after_shutdown_drain.stdout.strip() == "busy"

    # Production performs this release only in run()'s finally, after uvicorn's
    # event loop and default executor have shut down.
    ctx.store.close()
    after_final_release = await asyncio.to_thread(_probe_owner)
    assert after_final_release.returncode == 0
    assert after_final_release.stdout.strip() == "acquired"


def test_exact_erase_reclaims_generation_staging_and_journals(tmp_path, monkeypatch):
    tracker = RecordingTracker()
    ctx = _context(tmp_path, tracker)
    final = ctx.store.object_path(VOLUME_ID, OBJECT_ID)
    final.parent.mkdir(parents=True, exist_ok=True)
    final.write_bytes(b"final")
    staging = ctx.store.staging_path(VOLUME_ID, OBJECT_ID, "attempt")
    staging.parent.mkdir(parents=True, exist_ok=True)
    staging.write_bytes(b"partial")
    ctx.store.write_replication_journal(
        {
            "receipt_kind": "direct",
            "volume_id": VOLUME_ID,
            "object_id": OBJECT_ID,
            "ciphertext_sha256": hashlib.sha256(b"final").hexdigest(),
            "ciphertext_size_bytes": len(b"final"),
            "plaintext_size_bytes": len(b"plain"),
            "plaintext_sha256": hashlib.sha256(b"plain").hexdigest(),
        }
    )
    fsynced = []
    monkeypatch.setattr(
        ctx.store,
        "_fsync_directory",
        lambda path: fsynced.append(Path(path)),
    )

    assert ctx.store.erase_generation(VOLUME_ID, OBJECT_ID)
    assert not final.exists()
    assert not staging.exists()
    assert not ctx.store.list_replication_journals()
    assert final.parent in fsynced


class _TrackerResponse:
    def __init__(self, payload):
        self._payload = payload
        self.status_code = 200

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


class _TrackerClient:
    def __init__(self, incarnation):
        self.incarnation = incarnation
        self.requests = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return None

    async def post(self, path, **kwargs):
        self.requests.append(("POST", path, kwargs))
        if path == "/storage/grant/verify":
            body = kwargs["json"]
            return _TrackerResponse(
                {
                    "ok": True,
                    "volume_id": body["volume_id"],
                    "object_id": body.get("object_id"),
                    "generation": body.get("generation"),
                    "ops": [body["op"]],
                }
            )
        if path == "/storage/replication/capabilities":
            return _TrackerResponse(
                {
                    "capability": CAPABILITY,
                    "capability_id": "capability-id",
                    "expires_at": "2026-07-13T12:00:00+00:00",
                    "transfer_deadline": "2026-07-13T13:00:00+00:00",
                    "target_placement_attempt": 2,
                }
            )
        if path == "/storage/replication/capabilities/consume":
            return _TrackerResponse(
                {
                    "capability_id": "capability-id",
                    "object_id": OBJECT_ID,
                    "volume_id": VOLUME_ID,
                    "source_server_id": "source",
                    "source_cert_pubkey_hash": "a" * 64,
                    "source_storage_incarnation": str(uuid.uuid4()),
                    "target_server_id": "storage-target",
                    "target_cert_pubkey_hash": "b" * 64,
                    "target_storage_incarnation": self.incarnation,
                    "target_placement_id": "placement-id",
                    "target_placement_attempt": 2,
                    "expected_ciphertext_sha256": "c" * 64,
                    "expected_ciphertext_size_bytes": 10,
                    "expires_at": "2026-07-13T12:00:00+00:00",
                    "transfer_deadline": "2026-07-13T13:00:00+00:00",
                }
            )
        return _TrackerResponse({"recorded": 1})

    async def get(self, path, **kwargs):
        self.requests.append(("GET", path, kwargs))
        return _TrackerResponse(
            {
                "object_id": OBJECT_ID,
                "volume_id": VOLUME_ID,
                "generation": GENERATION,
                "placement_status": "pending",
                "lifecycle_state": "pending",
                "storage_incarnation": self.incarnation,
                "projected_size_bytes": 10,
                "salt": base64.b64encode(b"s" * 32).decode(),
                "ciphertext_sha256": None,
                "pending_deadline": None,
            }
        )


@pytest.mark.asyncio
async def test_tracker_client_binds_announcements_and_authorization_to_incarnation():
    incarnation = str(uuid.uuid4())
    config = SimpleNamespace(
        server_id="storage-target",
        cert_path="/unused/cert",
        key_path="/unused/key",
        ca_path=None,
        send_client_cert_header=False,
        api_base=lambda: "http://validator.test",
    )
    tracker = StorageTracker(config, incarnation)
    client = _TrackerClient(incarnation)
    tracker._client = lambda timeout=60.0: client

    snapshot_id = str(uuid.uuid4())
    await tracker.announce_models(50, snapshot_id, 0, [], True)
    await tracker.announce_replicas(
        [
            {
                "object_id": OBJECT_ID,
                "status": "stored",
                "ciphertext_sha256": "a" * 64,
                "ciphertext_size_bytes": 10,
            }
        ]
    )
    authorization = await tracker.replica_authorization(OBJECT_ID)

    announce_body = json.loads(client.requests[0][2]["content"])
    receipt_body = json.loads(client.requests[1][2]["content"])
    assert announce_body["storage_incarnation"] == incarnation
    assert announce_body["snapshot_id"] == snapshot_id
    assert announce_body["page_index"] == 0
    assert announce_body["complete"] is True
    assert receipt_body["storage_incarnation"] == incarnation
    assert authorization["storage_incarnation"] == incarnation
    # The client makes no adoption call.
    assert [request[1] for request in client.requests] == [
        "/storage/announce",
        "/storage/replicas/announce",
        f"/storage/objects/{OBJECT_ID}/replica-authorization",
    ]
    assert not hasattr(tracker, "adopt_legacy_replicas")
    assert not hasattr(tracker, "legacy_adoption_metadata")


@pytest.mark.asyncio
async def test_tracker_grant_verification_carries_exact_object_generation():
    incarnation = str(uuid.uuid4())
    config = SimpleNamespace(
        server_id="storage-target",
        cert_path="/unused/cert",
        key_path="/unused/key",
        ca_path=None,
        send_client_cert_header=False,
        api_base=lambda: "http://validator.test",
    )
    tracker = StorageTracker(config, incarnation)
    client = _TrackerClient(incarnation)
    tracker._client = lambda timeout=60.0: client

    response = await tracker.verify_grant(
        GRANT,
        VOLUME_ID,
        "put",
        object_id=OBJECT_ID,
        generation=GENERATION,
    )

    assert response["ok"] is True
    assert client.requests == [
        (
            "POST",
            "/storage/grant/verify",
            {
                "json": {
                    "grant": GRANT,
                    "volume_id": VOLUME_ID,
                    "op": "put",
                    "object_id": OBJECT_ID,
                    "generation": GENERATION,
                },
                # The node declares the launch-read binding it enforces.
                "headers": {
                    "X-Chutes-Requester-Binding": "chutes.chutefs-launch-read-request.v1"
                },
            },
        )
    ]
    with pytest.raises(ValueError, match="requires exact generation"):
        await tracker.verify_grant(GRANT, VOLUME_ID, "get")
    with pytest.raises(ValueError, match="cannot carry object identity"):
        await tracker.verify_grant(
            GRANT,
            VOLUME_ID,
            "list",
            object_id=OBJECT_ID,
            generation=GENERATION,
        )


@pytest.mark.asyncio
async def test_tracker_cert_rebind_request_matches_validator_schema():
    incarnation = str(uuid.uuid4())
    config = SimpleNamespace(
        server_id="storage-target",
        cert_path="/unused/cert",
        key_path="/unused/key",
        ca_path=None,
        send_client_cert_header=False,
        api_base=lambda: "http://validator.test",
    )
    tracker = StorageTracker(config, incarnation)
    client = _TrackerClient(incarnation)
    tracker._client = lambda timeout=60.0: client
    request_id = str(uuid.uuid4())
    placements = [
        {
            "object_id": OBJECT_ID,
            "ciphertext_sha256": "a" * 64,
            "ciphertext_size_bytes": 10,
        }
    ]

    await tracker.rebind_replica_certificates(request_id, "b" * 64, placements)

    assert client.requests == [
        (
            "POST",
            "/storage/replicas/rebind-cert",
            {
                "json": {
                    "request_id": request_id,
                    "storage_incarnation": incarnation,
                    "old_cert_pubkey_hash": "b" * 64,
                    "placements": placements,
                },
                "headers": {},
            },
        )
    ]


@pytest.mark.asyncio
async def test_tracker_secure_replication_client_matches_validator_schema():
    incarnation = str(uuid.uuid4())
    config = SimpleNamespace(
        server_id="storage-target",
        cert_path="/unused/cert",
        key_path="/unused/key",
        ca_path=None,
        send_client_cert_header=False,
        api_base=lambda: "http://validator.test",
    )
    tracker = StorageTracker(config, incarnation)
    client = _TrackerClient(incarnation)
    tracker._client = lambda timeout=60.0: client

    lease = await tracker.issue_replication_capability(
        OBJECT_ID, "storage-target", "c" * 64, 10
    )
    binding = await tracker.consume_replication_capability(
        lease["capability"], "source-signature"
    )
    completed = await tracker.complete_replication_capability(
        lease["capability"], "c" * 64, 10
    )
    failed = await tracker.fail_replication_capability(
        lease["capability"], "bounded-error"
    )

    assert lease["target_placement_attempt"] == 2
    assert binding["expected_ciphertext_size_bytes"] == 10
    assert completed and failed
    assert [request[1] for request in client.requests] == [
        "/storage/replication/capabilities",
        "/storage/replication/capabilities/consume",
        "/storage/replication/capabilities/complete",
        "/storage/replication/capabilities/fail",
    ]
    assert client.requests[0][2]["json"] == {
        "object_id": OBJECT_ID,
        "target_server_id": "storage-target",
        "ciphertext_sha256": "c" * 64,
        "ciphertext_size_bytes": 10,
    }
    assert client.requests[1][2]["json"] == {
        "capability": CAPABILITY,
        "source_signature": "source-signature",
    }
    assert client.requests[2][2]["json"] == {
        "capability": CAPABILITY,
        "ciphertext_sha256": "c" * 64,
        "ciphertext_size_bytes": 10,
    }


@pytest.mark.parametrize(
    "duplicate_header",
    sorted(storage_router._MUTATION_SINGLETON_HEADERS),
    ids=lambda value: value.decode("ascii"),
)
@pytest.mark.asyncio
async def test_raw_mutation_boundary_rejects_duplicate_security_headers(
    tmp_path, duplicate_header
):
    ctx = _context(tmp_path, RecordingTracker())
    downstream_calls = []

    async def _downstream(_scope, _receive, _send):
        downstream_calls.append(True)

    boundary = storage_router._StorageRequestBoundary(_downstream, ctx=ctx)
    values = {
        b"content-length": b"0",
        b"x-chutefs-grant": b"grant",
        b"x-chutefs-generation": GENERATION.encode("ascii"),
        b"x-chutefs-object": OBJECT_ID.encode("ascii"),
        b"x-chutefs-replication-capability": b"capability",
        b"x-chutefs-sha256": b"a" * 64,
        b"x-chutefs-size": b"0",
        b"x-chutefs-source-signature": b"signature",
        b"x-chutefs-volume": VOLUME_ID.encode("ascii"),
    }
    trailing_decoy = b"1" if duplicate_header == b"content-length" else b"decoy"
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "https",
        "path": "/storage/object/replicate",
        "raw_path": b"/storage/object/replicate",
        "query_string": b"",
        "headers": [*values.items(), (duplicate_header, trailing_decoy)],
        "state": {},
    }
    messages = []

    async def _receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def _send(message):
        messages.append(message)

    await boundary(scope, _receive, _send)

    assert downstream_calls == []
    assert messages[0]["type"] == "http.response.start"
    assert messages[0]["status"] == status.HTTP_400_BAD_REQUEST
    body = b"".join(message.get("body", b"") for message in messages)
    assert json.loads(body) == {
        "detail": "Duplicate ChuteFS mutation headers are not allowed."
    }
    assert ctx._object_locks == {}


@pytest.mark.asyncio
async def test_cancelled_router_delete_keeps_object_lock_until_worker_drains(
    tmp_path, monkeypatch
):
    payload = b"replacement ciphertext"
    tracker = RecordingTracker()
    tracker.expected_sha256 = hashlib.sha256(payload).hexdigest()
    tracker.expected_size = len(payload)
    ctx = _context(tmp_path, tracker)
    final = ctx.store.object_path(VOLUME_ID, OBJECT_ID)
    final.parent.mkdir(parents=True, exist_ok=True)
    final.write_bytes(b"stale finalized bytes")

    delete_started = threading.Event()
    release_delete = threading.Event()
    delete_finished = threading.Event()
    delete_threads = []
    original_delete = ctx.store.delete_object

    def _blocking_delete(volume_id, object_id):
        delete_threads.append(threading.get_ident())
        delete_started.set()
        assert release_delete.wait(timeout=5)
        try:
            return original_delete(volume_id, object_id)
        finally:
            delete_finished.set()

    monkeypatch.setattr(ctx.store, "delete_object", _blocking_delete)
    main_thread = threading.get_ident()
    async with AsyncClient(
        transport=ASGITransport(app=build_app(ctx)),
        base_url="https://storage.test",
    ) as client:
        request = asyncio.create_task(
            client.post(
                "/storage/object/replicate",
                content=payload,
                headers=_headers(tracker.expected_sha256, len(payload)),
            )
        )
        assert await asyncio.to_thread(delete_started.wait, 2)
        object_lock, users = ctx._object_locks[(VOLUME_ID, OBJECT_ID)]
        assert users == 1
        assert object_lock.locked()

        request.cancel()
        await asyncio.sleep(0.05)
        assert not request.done()
        assert object_lock.locked()
        assert not delete_finished.is_set()

        release_delete.set()
        with pytest.raises(asyncio.CancelledError):
            await request

    assert delete_finished.is_set()
    assert delete_threads and all(thread != main_thread for thread in delete_threads)
    assert not final.exists()
    assert ctx._object_locks == {}


@pytest.mark.asyncio
async def test_shutdown_drains_real_periodic_storage_worker(tmp_path, monkeypatch):
    ctx = _context(tmp_path, RecordingTracker())
    cleanup_started = threading.Event()
    release_cleanup = threading.Event()
    ctx.config.announce_interval_seconds = 3600
    cleanup_finished = threading.Event()
    cleanup_threads = []
    main_thread = threading.get_ident()

    async def _recovery_complete(_ctx):
        return None

    def _blocking_cleanup(_max_age_seconds):
        cleanup_threads.append(threading.get_ident())
        cleanup_started.set()
        assert release_cleanup.wait(timeout=5)
        cleanup_finished.set()
        return 0

    monkeypatch.setattr(
        storage_service, "_recover_pending_replications", _recovery_complete
    )
    monkeypatch.setattr(ctx.store, "cleanup_staging", _blocking_cleanup)

    announcer = asyncio.create_task(storage_service._periodic_announce(ctx))
    assert await asyncio.to_thread(cleanup_started.wait, 2)
    shutdown = asyncio.create_task(_drain_service_tasks(ctx, [announcer]))
    await asyncio.sleep(0.05)

    assert not shutdown.done()
    assert not announcer.done()
    assert not cleanup_finished.is_set()

    release_cleanup.set()
    await asyncio.wait_for(shutdown, timeout=2)

    assert cleanup_finished.is_set()
    assert announcer.done()
    assert cleanup_threads and all(thread != main_thread for thread in cleanup_threads)


@pytest.mark.asyncio
async def test_existing_final_identity_hash_is_off_loop_and_drains_under_object_lock(
    tmp_path, monkeypatch
):
    ctx = _context(tmp_path, RecordingTracker())
    payload = b"already finalized ciphertext"
    expected = hashlib.sha256(payload).hexdigest()
    final = ctx.store.object_path(VOLUME_ID, OBJECT_ID)
    final.parent.mkdir(parents=True, exist_ok=True)
    final.write_bytes(payload)

    identity_started = threading.Event()
    release_identity = threading.Event()
    identity_finished = threading.Event()
    identity_threads = []
    main_thread = threading.get_ident()
    original_identity = storage_publication._existing_object_identity

    def _blocking_identity(*args):
        identity_threads.append(threading.get_ident())
        identity_started.set()
        assert release_identity.wait(timeout=5)
        try:
            return original_identity(*args)
        finally:
            identity_finished.set()

    monkeypatch.setattr(
        storage_publication, "_existing_object_identity", _blocking_identity
    )

    async def _publish_existing():
        async with ctx.object_write_lock(VOLUME_ID, OBJECT_ID):
            return await _write_async(
                ctx.store,
                VOLUME_ID,
                OBJECT_ID,
                _iter_to_async(iter([payload])),
                expected_sha256=expected,
                expected_bytes=len(payload),
            )

    publication = asyncio.create_task(_publish_existing())
    assert await asyncio.to_thread(identity_started.wait, 2)
    object_lock, users = ctx._object_locks[(VOLUME_ID, OBJECT_ID)]
    assert users == 1
    assert object_lock.locked()
    assert identity_threads and all(
        thread != main_thread for thread in identity_threads
    )

    heartbeat = asyncio.Event()
    asyncio.get_running_loop().call_later(0.01, heartbeat.set)
    await asyncio.wait_for(heartbeat.wait(), timeout=0.5)

    publication.cancel()
    await asyncio.sleep(0.05)
    assert not publication.done()
    assert object_lock.locked()
    assert not identity_finished.is_set()

    release_identity.set()
    with pytest.raises(asyncio.CancelledError):
        await publication

    assert identity_finished.is_set()
    assert final.read_bytes() == payload
    assert ctx._object_locks == {}


@pytest.mark.parametrize(
    "phase",
    ("_write_staging_chunk", "_sync_and_close_staging"),
    ids=("write", "fsync"),
)
@pytest.mark.asyncio
async def test_publication_write_and_fsync_are_responsive_and_drain_on_cancel(
    tmp_path, monkeypatch, phase
):
    ctx = _context(tmp_path, RecordingTracker())
    payload = b"new ciphertext"
    expected = hashlib.sha256(payload).hexdigest()
    final = ctx.store.object_path(VOLUME_ID, OBJECT_ID)
    worker_started = threading.Event()
    release_worker = threading.Event()
    worker_finished = threading.Event()
    worker_threads = []
    main_thread = threading.get_ident()
    original = getattr(storage_publication, phase)

    def _blocking_operation(*args):
        worker_threads.append(threading.get_ident())
        worker_started.set()
        assert release_worker.wait(timeout=5)
        try:
            return original(*args)
        finally:
            worker_finished.set()

    monkeypatch.setattr(storage_publication, phase, _blocking_operation)

    async def _publish():
        async with ctx.object_write_lock(VOLUME_ID, OBJECT_ID):
            return await _write_async(
                ctx.store,
                VOLUME_ID,
                OBJECT_ID,
                _iter_to_async(iter([payload])),
                expected_sha256=expected,
                expected_bytes=len(payload),
            )

    publication = asyncio.create_task(_publish())
    assert await asyncio.to_thread(worker_started.wait, 2)
    object_lock, users = ctx._object_locks[(VOLUME_ID, OBJECT_ID)]
    assert users == 1
    assert object_lock.locked()
    assert worker_threads and all(thread != main_thread for thread in worker_threads)

    heartbeat = asyncio.Event()
    asyncio.get_running_loop().call_later(0.01, heartbeat.set)
    await asyncio.wait_for(heartbeat.wait(), timeout=0.5)

    publication.cancel()
    await asyncio.sleep(0.05)
    assert not publication.done()
    assert object_lock.locked()
    assert not worker_finished.is_set()

    release_worker.set()
    with pytest.raises(asyncio.CancelledError):
        await publication

    assert worker_finished.is_set()
    assert not final.exists()
    staging_root = Path(ctx.store.objects_dir) / ".staging"
    assert not staging_root.exists() or not list(staging_root.rglob("*.part"))
    assert ctx._object_locks == {}
