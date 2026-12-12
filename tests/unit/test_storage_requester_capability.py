"""A storage guest streams a customer-custody volume's plaintext only to the requester an
``object_get`` capability names, signed by the volume's custody authority, over a request that
requester signed for this storage guest. Every refusal happens before any volume-key release.
"""

import base64
import hashlib
import time
import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, ed25519
from fastapi import status
from httpx import ASGITransport, AsyncClient
from chutes_guest_common.custody_crypto import key_id, public_pem, sign_document
from test_storage_replica_receipts import (
    GENERATION,
    GRANT,
    OBJECT_ID,
    VOLUME_ID,
    RecordingTracker,
    _context,
    _sealed_cfs6,
)

from chutes_storage_node.router import build_app
from chutes_storage_node.tracker import StorageTracker

POLICY = "a" * 64
OTHER_POLICY = "b" * 64
POLICY_GENERATION = 3


def certificate(key, name="test-only"):
    subject = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, name)])
    now = datetime.now(timezone.utc)
    return (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=1))
        .not_valid_after(now + timedelta(hours=1))
        .sign(key, hashes.SHA256())
    )


def pem(cert):
    return cert.public_bytes(serialization.Encoding.PEM).decode()


class CustodyGetTracker(RecordingTracker):
    async def verify_grant(
        self, grant, volume_id, op, *, object_id=None, generation=None
    ):
        return {
            "ok": grant == GRANT and volume_id == VOLUME_ID and op == "get",
            "volume_id": volume_id,
            "object_id": object_id,
            "generation": generation,
            "ops": [op],
            "format_version": 4,
            "key_epoch": 1,
            "policy_id": POLICY,
        }

    async def volume_custody(self, volume_id):
        assert volume_id == VOLUME_ID
        return {"volume_id": volume_id, "custody_mode": "customer"}


class SyntheticAuthority:
    """The customer-approved authority keys for the descriptor."""

    def __init__(self):
        self.key = ed25519.Ed25519PrivateKey.generate()
        self.calls = []

    async def authority(self, descriptor, *, policy_id):
        self.calls.append((descriptor["volume_id"], policy_id))
        return POLICY_GENERATION, {key_id(self.key): public_pem(self.key)}

    def forget(self, _volume_id):
        pass


@pytest_asyncio.fixture
async def harness(tmp_path):
    tracker = CustodyGetTracker()
    ctx = _context(tmp_path, tracker)
    storage_key = ec.generate_private_key(ec.SECP256R1())
    ctx.serving_spki_sha256 = key_id(storage_key)
    authority = SyntheticAuthority()
    ctx._custody_client = authority
    plaintext = b"customer-custody plaintext"
    path = ctx.store.object_path(VOLUME_ID, OBJECT_ID)
    path.parent.mkdir(parents=True)
    path.write_bytes(await _sealed_cfs6(tracker, plaintext))
    ctx.volume_key = AsyncMock(return_value=tracker.volume_key)
    leaf = ec.generate_private_key(ec.SECP256R1())
    return SimpleNamespace(
        tracker=tracker,
        ctx=ctx,
        authority=authority,
        plaintext=plaintext,
        leaf=leaf,
        leaf_pem=pem(certificate(leaf, "test-only-leaf")),
        storage_spki=key_id(storage_key),
    )


def capability(h, **changes):
    now = int(time.time())
    value = {
        "schema": "chutes.custody-requester-capability",
        "version": 1,
        "capability_id": str(uuid.uuid4()),
        "policy_id": POLICY,
        "policy_generation": POLICY_GENERATION,
        "custody_epoch": 1,
        "recipient_kind": "workload_agent",
        "requester_spki_sha256": key_id(h.leaf),
        "operations": ["object_get"],
        "read_subjects": sorted({VOLUME_ID, "other-volume"}),
        "mounts": [],
        "claims_sha256": "c" * 64,
        "commitment_sha256": "d" * 64,
        "issued_at": now - 5,
        "expires_at": now + 3600,
    }
    value.update(changes)
    return value


def requester_block(
    h,
    *,
    capability_changes=None,
    request_changes=None,
    signer=None,
    cert=None,
    authority_key=None,
):
    document = capability(h, **(capability_changes or {}))
    request = {
        "schema": "chutes.chutefs-requester-request",
        "version": 1,
        "server_id": h.ctx.config.server_id,
        "storage_cert_pubkey_hash": h.storage_spki,
        "volume_id": VOLUME_ID,
        "object_id": OBJECT_ID,
        "generation": GENERATION,
        "grant_sha256": StorageTracker.grant_sha256(GRANT),
        "capability_id": document["capability_id"],
        "ts": int(time.time()),
    }
    request.update(request_changes or {})
    return {
        "capability": sign_document(
            document, authority_key or h.authority.key
        ).model_dump(),
        "certificate": cert or h.leaf_pem,
        "request": sign_document(request, signer or h.leaf).model_dump(),
    }


async def read(h, block, **body_changes):
    body = {
        "volume_id": VOLUME_ID,
        "object_id": OBJECT_ID,
        "generation": GENERATION,
        "grant": GRANT,
        "salt": h.tracker.salt,
        "format": 4,
        "key_epoch": 1,
        "policy_id": POLICY,
    }
    if block is not None:
        body["requester"] = block
    body.update(body_changes)
    async with AsyncClient(
        transport=ASGITransport(app=build_app(h.ctx)), base_url="https://storage.test"
    ) as client:
        return await client.post("/storage/object/get", json=body)


@pytest.mark.asyncio
async def test_valid_capability_and_request_stream_plaintext(harness):
    """A valid capability and requester signature naming this guest stream."""
    response = await read(harness, requester_block(harness))
    assert response.status_code == status.HTTP_200_OK
    assert response.content == harness.plaintext
    harness.ctx.volume_key.assert_awaited_once()
    assert harness.authority.calls == [(VOLUME_ID, POLICY)]


@pytest.mark.asyncio
async def test_validator_approved_grant_without_a_requester_block_releases_nothing(harness):
    """A validator-approved grant without a requester block releases nothing."""
    response = await read(harness, None)
    assert response.status_code == status.HTTP_403_FORBIDDEN
    harness.ctx.volume_key.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [
        "other_volume",
        "other_policy",
        "other_generation",
        "expired",
        "other_requester",
        "mount_document",
        "combined_document",
        "foreign_authority_key",
        "bad_request_signature",
        "stale_ts",
        "future_ts",
        "wrong_grant_digest",
        "other_capability_id",
        "other_object",
        "extra_request_field",
        "two_certificates",
        "extra_block_key",
    ],
)
async def test_every_capability_or_request_mismatch_is_refused_before_key_release(
    harness, case
):
    """Each refusal is a 403 before ctx.volume_key is awaited."""
    other = ec.generate_private_key(ec.SECP256R1())
    kwargs = {}
    if case == "other_volume":
        kwargs["capability_changes"] = {"read_subjects": ["other-volume"]}
    elif case == "other_policy":
        kwargs["capability_changes"] = {"policy_id": OTHER_POLICY}
    elif case == "other_generation":
        kwargs["capability_changes"] = {"policy_generation": POLICY_GENERATION + 1}
    elif case == "expired":
        now = int(time.time())
        kwargs["capability_changes"] = {"issued_at": now - 7200, "expires_at": now - 1}
    elif case == "other_requester":
        kwargs["capability_changes"] = {"requester_spki_sha256": key_id(other)}
    elif case == "mount_document":
        kwargs["capability_changes"] = {
            "operations": ["mount"],
            "read_subjects": [],
            "mounts": [
                {
                    "volume_id": str(uuid.uuid4()),
                    "filesystem_id": str(uuid.uuid4()),
                    "mode": "rw",
                    "writer_generation": 1,
                    "writer_kind": "metadata_td",
                    "writer_identity_sha256": "e" * 64,
                }
            ],
        }
    elif case == "combined_document":
        kwargs["capability_changes"] = {"operations": ["mount", "object_get"]}
    elif case == "foreign_authority_key":
        kwargs["authority_key"] = ed25519.Ed25519PrivateKey.generate()
    elif case == "bad_request_signature":
        kwargs["signer"] = other
    elif case == "stale_ts":
        kwargs["request_changes"] = {"ts": int(time.time()) - 61}
    elif case == "future_ts":
        kwargs["request_changes"] = {"ts": int(time.time()) + 61}
    elif case == "wrong_grant_digest":
        kwargs["request_changes"] = {
            "grant_sha256": hashlib.sha256(b"another").hexdigest()
        }
    elif case == "other_capability_id":
        kwargs["request_changes"] = {"capability_id": "another"}
    elif case == "other_object":
        kwargs["request_changes"] = {"object_id": "another-object"}
    elif case == "extra_request_field":
        kwargs["request_changes"] = {"extra": True}
    elif case == "two_certificates":
        kwargs["cert"] = harness.leaf_pem + pem(certificate(other))
    block = requester_block(harness, **kwargs)
    if case == "extra_block_key":
        block["extra"] = "x"
    response = await read(harness, block)
    assert response.status_code == status.HTTP_403_FORBIDDEN, case
    harness.ctx.volume_key.assert_not_awaited()


@pytest.mark.asyncio
async def test_request_signed_for_another_server_id_is_refused(harness):
    """The request's TARGET must be this guest's server id."""
    block = requester_block(
        harness, request_changes={"server_id": "another-storage-td"}
    )
    response = await read(harness, block)
    assert response.status_code == status.HTTP_403_FORBIDDEN
    harness.ctx.volume_key.assert_not_awaited()


@pytest.mark.asyncio
async def test_request_naming_another_storage_spki_is_refused(harness):
    """The request must also name the SPKI of the certificate this guest serves; an unset serving
    SPKI refuses every custody read."""
    attacker = ec.generate_private_key(ec.SECP256R1())
    block = requester_block(
        harness, request_changes={"storage_cert_pubkey_hash": key_id(attacker)}
    )
    response = await read(harness, block)
    assert response.status_code == status.HTTP_403_FORBIDDEN
    harness.ctx.serving_spki_sha256 = None
    response = await read(harness, requester_block(harness))
    assert response.status_code == status.HTTP_403_FORBIDDEN
    harness.ctx.volume_key.assert_not_awaited()


@pytest.mark.asyncio
async def test_non_custody_and_format_five_reads_need_no_requester_block(harness):
    """A binding without a policy id takes the validator-keyed path; a format-5 object (sealed by
    the client, CFS7) streams its stored bytes before any custody code (no requester block needed).
    """

    class ManagedTracker(CustodyGetTracker):
        async def verify_grant(self, *args, **kwargs):
            binding = await super().verify_grant(*args, **kwargs)
            return {**binding, "policy_id": None, "key_epoch": None}

    harness.ctx.tracker = ManagedTracker()
    harness.ctx.tracker.salt = harness.tracker.salt
    response = await read(harness, None, key_epoch=None, policy_id=None)
    assert response.status_code == status.HTTP_200_OK
    assert response.content == harness.plaintext

    class FiveTracker(CustodyGetTracker):
        async def verify_grant(self, *args, **kwargs):
            return {
                **(await super().verify_grant(*args, **kwargs)),
                "format_version": 5,
            }

    harness.ctx.tracker = FiveTracker()
    response = await read(harness, None, format=5)
    assert response.status_code == status.HTTP_200_OK
    assert (
        response.content
        == harness.ctx.store.object_path(VOLUME_ID, OBJECT_ID).read_bytes()
    )


@pytest.mark.asyncio
async def test_serving_spki_is_recorded_at_startup(tmp_path, monkeypatch):
    """The startup rebind keeps the SPKI of the certificate uvicorn serves on the context."""
    from chutes_storage_node import service as storage_service

    ctx = _context(tmp_path, RecordingTracker())
    monkeypatch.setattr(
        storage_service, "compute_cert_pubkey_hash", lambda path: "F" * 64
    )
    ctx.store.has_finalized_object_entries = lambda: False
    await storage_service._rebind_rotated_storage_certificate(ctx)
    assert ctx.serving_spki_sha256 == "f" * 64


def test_grant_digest_is_the_sha256_of_the_grant_string():
    assert StorageTracker.grant_sha256("grant") == hashlib.sha256(b"grant").hexdigest()
    assert base64 is not None


@pytest.mark.asyncio
async def test_block_relayed_through_a_substituted_endpoint_is_refused(
    harness, monkeypatch
):
    """A request the real relay signed for an attacker certificate A, which the validator named for
    S, is refused when replayed to the genuine S (serving C) before any volume-key release; a
    request naming SPKI(C) only ever goes to a connection pinned to C."""
    import json

    from test_placement_relay import (
        _Dialled,
        _identity,
        _peer_post,
        _storage_relay,
    )

    server_id = harness.ctx.config.server_id
    genuine, attacker = _identity("storage-c"), _identity("attacker-a")
    harness.ctx.serving_spki_sha256 = genuine.spki
    leaf = SimpleNamespace(
        key=harness.leaf,
        pem=harness.leaf_pem,
        key_pem=harness.leaf.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        ),
        spki=key_id(harness.leaf),
    )
    capability_document = sign_document(capability(harness), harness.authority.key)
    body = json.dumps(
        {
            "volume_id": VOLUME_ID,
            "object_id": OBJECT_ID,
            "generation": GENERATION,
            "grant": GRANT,
            "salt": harness.tracker.salt,
            "format": 4,
            "key_epoch": 1,
            "policy_id": POLICY,
            "requester": {"capability": capability_document.model_dump(mode="json")},
        }
    ).encode()

    async def relayed(certificate):
        relay, record = _storage_relay(
            monkeypatch,
            attested_cert=certificate.pem,
            cert_pubkey_hash=certificate.spki,
            leaf=leaf,
            server_id=server_id,
        )
        with pytest.raises(_Dialled):
            await relay._peer_request(
                _peer_post(body, f"/peer/{server_id}/storage/object/get")
            )
        [(_method, _target, kwargs)] = record.requests
        return record.contexts, kwargs["data"]

    async def replay(captured):
        async with AsyncClient(
            transport=ASGITransport(app=build_app(harness.ctx)),
            base_url="https://storage.test",
        ) as client:
            return await client.post(
                "/storage/object/get",
                content=captured,
                headers={"Content-Type": "application/json"},
            )

    # The substituted endpoint: pinned to A, the block names SPKI(A); the genuine S refuses.
    contexts, captured = await relayed(attacker)
    assert contexts == [attacker.pem]
    response = await replay(captured)
    assert response.status_code == status.HTTP_403_FORBIDDEN
    harness.ctx.volume_key.assert_not_awaited()
    # The genuine endpoint: the block naming SPKI(C) went only to a context pinned to C.
    contexts, captured = await relayed(genuine)
    assert contexts == [genuine.pem]
    response = await replay(captured)
    assert response.status_code == status.HTTP_200_OK
    assert response.content == harness.plaintext
