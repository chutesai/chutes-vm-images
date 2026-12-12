"""A restricted launch's read grant reads only for its measured leaf.

When the verified binding carries ``requester_spki_sha256`` and names no custody policy, the storage
node serves the object only on a request that leaf G signed for this node, checked before
``has_object`` and any key fetch.
"""

import time
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from cryptography.hazmat.primitives.asymmetric import ec
from fastapi import status
from httpx import ASGITransport, AsyncClient
from chutes_guest_common.custody_crypto import key_id, sign_document
from test_storage_replica_receipts import (
    GENERATION,
    GRANT,
    OBJECT_ID,
    VOLUME_ID,
    RecordingTracker,
    _context,
    _sealed_cfs6,
)
from test_storage_requester_capability import certificate, pem

from chutes_storage_node import router as router_module
from chutes_storage_node.router import build_app
from chutes_storage_node.tracker import (
    REQUESTER_BINDING_HEADER,
    REQUESTER_BINDING_VALUE,
    REQUESTER_SPKI_FIELD,
    StorageTracker,
)


class LaunchGetTracker(RecordingTracker):
    def __init__(self, requester_spki, policy_id=None):
        super().__init__()
        self.requester_spki = requester_spki
        self.policy_id = policy_id

    async def verify_grant(
        self, grant, volume_id, op, *, object_id=None, generation=None
    ):
        binding = {
            "ok": grant == GRANT and volume_id == VOLUME_ID and op == "get",
            "volume_id": volume_id,
            "object_id": object_id,
            "generation": generation,
            "ops": [op],
            "format_version": 4,
            "key_epoch": None,
            "policy_id": self.policy_id,
        }
        if self.requester_spki is not None:
            binding[REQUESTER_SPKI_FIELD] = self.requester_spki
        return binding


@pytest_asyncio.fixture
async def harness(tmp_path):
    leaf = ec.generate_private_key(ec.SECP256R1())
    tracker = LaunchGetTracker(key_id(leaf))
    ctx = _context(tmp_path, tracker)
    storage_key = ec.generate_private_key(ec.SECP256R1())
    ctx.serving_spki_sha256 = key_id(storage_key)
    plaintext = b"restricted launch plaintext"
    path = ctx.store.object_path(VOLUME_ID, OBJECT_ID)
    path.parent.mkdir(parents=True)
    path.write_bytes(await _sealed_cfs6(tracker, plaintext))
    ctx.volume_key = AsyncMock(return_value=tracker.volume_key)
    return SimpleNamespace(
        tracker=tracker,
        ctx=ctx,
        plaintext=plaintext,
        leaf=leaf,
        leaf_pem=pem(certificate(leaf, "test-only-measured-leaf")),
        storage_spki=key_id(storage_key),
    )


def launch_block(
    h, *, request_changes=None, signer=None, cert=None, drop=None, extra=None
):
    request = {
        "schema": "chutes.chutefs-launch-read-request",
        "version": 1,
        "server_id": h.ctx.config.server_id,
        "storage_cert_pubkey_hash": h.storage_spki,
        "volume_id": VOLUME_ID,
        "object_id": OBJECT_ID,
        "generation": GENERATION,
        "grant_sha256": StorageTracker.grant_sha256(GRANT),
        "ts": int(time.time()),
    }
    request.update(request_changes or {})
    if drop:
        request.pop(drop)
    block = {
        "certificate": cert or h.leaf_pem,
        "request": sign_document(request, signer or h.leaf).model_dump(),
    }
    block.update(extra or {})
    return block


async def read(h, block, **body_changes):
    body = {
        "volume_id": VOLUME_ID,
        "object_id": OBJECT_ID,
        "generation": GENERATION,
        "grant": GRANT,
        "salt": h.tracker.salt,
    }
    if block is not None:
        body["requester"] = block
    body.update(body_changes)
    async with AsyncClient(
        transport=ASGITransport(app=build_app(h.ctx)), base_url="https://storage.test"
    ) as client:
        return await client.post("/storage/object/get", json=body)


@pytest.mark.asyncio
async def test_a_valid_measured_leaf_request_streams_plaintext(harness):
    response = await read(harness, launch_block(harness))
    assert response.status_code == status.HTTP_200_OK
    assert response.content == harness.plaintext


@pytest.mark.asyncio
async def test_launch_reads_without_the_measured_leaf_request_are_refused(
    harness, monkeypatch
):
    other = ec.generate_private_key(ec.SECP256R1())
    has_object = []
    original = router_module.await_storage_worker

    async def spy(function, *args, **kwargs):
        if getattr(function, "__name__", "") == "has_object":
            has_object.append(args)
        return await original(function, *args, **kwargs)

    monkeypatch.setattr(router_module, "await_storage_worker", spy)
    now = int(time.time())
    cases = {
        "no_requester": None,
        "a_capability_block": {"capability": {"document": "e30"}},
        "two_certificates": launch_block(
            harness, cert=harness.leaf_pem + pem(certificate(other))
        ),
        "another_spki": launch_block(
            harness, cert=pem(certificate(other)), signer=other
        ),
        "signed_by_another_key": launch_block(harness, signer=other),
        "custody_schema": launch_block(
            harness, request_changes={"schema": "chutes.chutefs-requester-request"}
        ),
        "another_object": launch_block(
            harness, request_changes={"object_id": "other-object"}
        ),
        "another_generation": launch_block(
            harness, request_changes={"generation": "other-generation"}
        ),
        "another_volume": launch_block(
            harness, request_changes={"volume_id": "other-volume"}
        ),
        "another_server": launch_block(
            harness, request_changes={"server_id": "other-server"}
        ),
        "another_storage_spki": launch_block(
            harness, request_changes={"storage_cert_pubkey_hash": "e" * 64}
        ),
        # Well outside the 60 s window: the router reads its own clock later, and a second
        # passing in between would turn now + 61 into an accepted 60.
        "stale": launch_block(harness, request_changes={"ts": now - 120}),
        "future": launch_block(harness, request_changes={"ts": now + 120}),
        "another_grant": launch_block(
            harness,
            request_changes={
                "grant_sha256": StorageTracker.grant_sha256("other-grant")
            },
        ),
        "missing_field": launch_block(harness, drop="grant_sha256"),
        "extra_field": launch_block(harness, request_changes={"capability_id": "x"}),
        "extra_block_key": launch_block(harness, extra={"capability": {}}),
    }
    for name, block in cases.items():
        response = await read(harness, block)
        assert response.status_code == status.HTTP_403_FORBIDDEN, (name, response.text)
    assert has_object == []
    harness.ctx.volume_key.assert_not_awaited()
    # A node without its serving SPKI refuses too.
    harness.ctx.serving_spki_sha256 = None
    response = await read(harness, launch_block(harness))
    assert response.status_code == status.HTTP_403_FORBIDDEN
    harness.ctx.volume_key.assert_not_awaited()


@pytest.mark.asyncio
async def test_bindings_without_the_field_or_with_a_policy_keep_their_paths(harness):
    # Without requester_spki_sha256: the unrestricted path (no requester block needed).
    harness.tracker.requester_spki = None
    response = await read(harness, None)
    assert response.status_code == status.HTTP_200_OK
    assert response.content == harness.plaintext
    # With a custody policy id: the custody requester check only (a launch block is not a capability).
    harness.tracker.requester_spki = key_id(harness.leaf)
    harness.tracker.policy_id = "a" * 64
    response = await read(
        harness, launch_block(harness), key_epoch=None, policy_id="a" * 64
    )
    assert response.status_code == status.HTTP_403_FORBIDDEN
    assert "custody" in response.text.lower() or "requester" in response.text.lower()


@pytest.mark.asyncio
async def test_the_tracker_declares_the_binding_on_every_verification():
    from test_storage_replica_receipts import _TrackerClient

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
    await tracker.verify_grant(
        GRANT, VOLUME_ID, "get", object_id=OBJECT_ID, generation=GENERATION
    )
    await tracker.verify_grant(GRANT, VOLUME_ID, "list")
    assert [request[2]["headers"] for request in client.requests] == [
        {REQUESTER_BINDING_HEADER: REQUESTER_BINDING_VALUE}
    ] * 2
    assert (REQUESTER_BINDING_HEADER, REQUESTER_BINDING_VALUE) == (
        "X-Chutes-Requester-Binding",
        "chutes.chutefs-launch-read-request.v1",
    )
    assert REQUESTER_SPKI_FIELD == "requester_spki_sha256"
    # The schema literal the placement relay (chutes_agent.egress) signs is the one the node checks.
    from chutes_agent import egress

    assert egress.LAUNCH_READ_SCHEMA == router_module.LAUNCH_READ_SCHEMA
