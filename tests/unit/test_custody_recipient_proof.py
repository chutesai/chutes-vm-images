"""The custody recipient's proofs (``chutes_guest_common.custody_recipient``).

A metadata guest's signed broker request carries a fresh hardware proof over that same operation;
release and requester-capability proofs bind the authority's fresh nonce, the policy and the
recipient's key.
"""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519
from cryptography.x509.oid import NameOID

from chutes_guest_common.custody_crypto import unsigned_document, release_nonce_binding_v2
from chutes_guest_common.custody_client import CustodyAuthorityUnavailable
from chutes_guest_common.custody_recipient import AttestedCustodyRecipient

POLICY = "a" * 64
AUTHORITY_A = "e" * 64
AUTHORITY_B = "f" * 64
SUBJECT = "11111111-1111-4111-8111-111111111111"


def recipient():
    key = ed25519.Ed25519PrivateKey.generate()
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "test-only-metadata")])
    now = datetime.now(timezone.utc)
    certificate = (x509.CertificateBuilder().subject_name(name).issuer_name(name)
        .public_key(key.public_key()).serial_number(1).not_valid_before(now - timedelta(minutes=1))
        .not_valid_after(now + timedelta(minutes=5)).sign(key, None))
    # Exercise protocol composition independently of HTTP/real hardware.
    value = object.__new__(AttestedCustodyRecipient)
    value.policy_generation = 2
    value.key = key
    value.cert_pem = certificate.public_bytes(serialization.Encoding.PEM).decode()
    value.quote = AsyncMock(return_value={"quote": "synthetic-test-only", "tee_type": "tdx"})
    value.access_pin = None  # storage/metadata recipients pin no owner access key
    nonce = {"policy_id": POLICY, "policy_generation": 2, "custody_epoch": 3,
             "nonce": "b" * 64, "expires_at": int(now.timestamp()) + 60}
    value.client = SimpleNamespace(
        load_policy=AsyncMock(return_value=SimpleNamespace(policy_id=POLICY, policy_generation=2, owner_id="owner")),
        state=AsyncMock(return_value=(SimpleNamespace(custody_epoch=3, committed_at=int(now.timestamp())), {})),
        request=AsyncMock(return_value=nonce), verify_signed=lambda v: v,
        authority_keys={AUTHORITY_B: "published-key-b", AUTHORITY_A: "published-key-a"})
    return value


def claims(**changes):
    return {"config_id": "config", "user_id": "owner", "server_id": "server",
            "container_manifest_digest": "metadata", "recipient_kind": "metadata_td",
            "issued_at": 1, "measurement_name": "metadata-tdx", "measurement_version": "1",
            "config_fingerprint": "c" * 64, "trust_set_fingerprint": "d" * 64,
            "filesystem_id": SUBJECT, **changes}


@pytest.mark.asyncio
async def test_broker_proof_uses_exact_operation_and_fresh_nonce():
    client = recipient()
    document = {"request_id": "operation", "policy_id": POLICY, "custody_epoch": 3,
                "subject_id": SUBJECT, "subject_kind": "metadata_wal_key"}
    signed = await client.signed_broker_request(document, claims(), subject_id=SUBJECT, key_epoch=1)
    assert unsigned_document(signed.signed) == document
    evidence = signed.recipient_evidence
    assert evidence.commitment.request_id == "operation"
    assert evidence.commitment.subject_id == SUBJECT
    client.quote.assert_awaited_once_with(release_nonce_binding_v2("b" * 64, evidence.commitment))
    assert [call.args[1] for call in client.client.request.await_args_list] == ["/release/nonce"]


@pytest.mark.asyncio
async def test_broker_rejects_wrong_subject_without_hardware_work():
    client = recipient()
    with pytest.raises(ValueError, match="subject differs"):
        await client.signed_broker_request({"subject_id": "another"}, claims(), subject_id=SUBJECT, key_epoch=1)
    client.quote.assert_not_awaited()


@pytest.mark.asyncio
async def test_broker_rejects_workload_kind_and_changed_custody_epoch():
    client = recipient()
    with pytest.raises(ValueError, match="only metadata"):
        await client.signed_broker_request({}, claims(recipient_kind="workload_agent"), subject_id=SUBJECT, key_epoch=1)
    client.quote.assert_not_awaited()
    with pytest.raises(CustodyAuthorityUnavailable, match="custody identity changed"):
        await client.signed_broker_request({"policy_id": POLICY, "custody_epoch": 2}, claims(), subject_id=SUBJECT, key_epoch=1)


@pytest.mark.asyncio
async def test_broker_nonce_expiry_fails_before_quote():
    client = recipient()
    client.client.request.return_value["expires_at"] = 1
    with pytest.raises(CustodyAuthorityUnavailable, match="invalid custody release nonce"):
        await client.signed_broker_request({"policy_id": POLICY}, claims(), subject_id=SUBJECT, key_epoch=1)
    client.quote.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("elapsed", "expiry_delta", "accepted"),
    [
        ((1000, 1000.3, 1000.8), 61, True),  # Integer-second boundary.
        ((1000, 1005.3, 1005.8), 65, True),  # State response transit time.
        ((1000, 1000.1, 1061.1), 60, False),  # Expired during nonce transit.
        ((1000, 1000.3, 1000.8), 62, False),  # Beyond possible issuer time + TTL.
    ],
)
async def test_broker_nonce_uses_signed_authority_time_bounds(
    monkeypatch, elapsed, expiry_delta, accepted
):
    import chutes_guest_common.custody_recipient as recipient_module

    client = recipient()
    signed_at = client.client.state.return_value[0].committed_at
    client.client.request.return_value["expires_at"] = signed_at + expiry_delta
    clock = iter(elapsed)
    monkeypatch.setattr(
        recipient_module, "time", SimpleNamespace(monotonic=lambda: next(clock))
    )
    if accepted:
        await client.signed_broker_request(
            {"policy_id": POLICY}, claims(), subject_id=SUBJECT, key_epoch=1
        )
        client.quote.assert_awaited_once()
    else:
        with pytest.raises(CustodyAuthorityUnavailable, match="invalid custody release nonce"):
            await client.signed_broker_request(
                {"policy_id": POLICY}, claims(), subject_id=SUBJECT, key_epoch=1
            )
        client.quote.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("expires_at", [None, True, "1789900000", 1789900000.5])
async def test_broker_nonce_rejects_noninteger_expiry_before_quote(expires_at):
    client = recipient()
    client.client.request.return_value["expires_at"] = expires_at
    with pytest.raises(CustodyAuthorityUnavailable, match="invalid custody release nonce"):
        await client.signed_broker_request(
            {"policy_id": POLICY}, claims(), subject_id=SUBJECT, key_epoch=1
        )
    client.quote.assert_not_awaited()


def test_v2_binding_vector():
    """``release_nonce_binding_v2`` derives the ``custody-release`` slot of the report_data
    tag table; it is chutes-guest-common's only custody-release construction (claims v2)."""
    import hashlib
    import json
    from pathlib import Path

    from chutes_guest_common import report_data_tags
    from chutes_guest_common.custody_crypto import (
        canonical_bytes,
        canonical_sha256,
        release_nonce_binding_v2,
    )

    commitment = {
        "request_id": "one",
        "policy_id": POLICY,
        "subject_kind": "volume_key",
        "subject_id": "volume",
        "key_epoch": 1,
        "recipient_kind": "storage_td",
        "recipient_pub_sha256": "2" * 64,
        "claims_sha256": "3" * 64,
        "nonce": "b" * 64,
        "custody_epoch": 3,
        "policy_generation": 2,
    }
    nonce = "b" * 64
    v2 = release_nonce_binding_v2(nonce, commitment)
    assert v2 == report_data_tags.report_data_nonce(
        "custody-release", nonce, canonical_sha256(commitment)
    )
    # Hand-derived, independent of the module: tag || nonce || sha256(canonical(commitment)).
    assert v2 == hashlib.sha256(
        b"chutes-report-data/custody-release-v1\0"
        + bytes.fromhex(nonce)
        + hashlib.sha256(canonical_bytes(commitment)).digest()
    ).hexdigest()
    assert release_nonce_binding_v2(nonce, commitment) == v2
    with pytest.raises(ValueError):
        release_nonce_binding_v2("B" * 64, commitment)
    fixture = json.loads(
        (Path(__file__).resolve().parents[1] / "fixtures" / "report_data_tags_v1.json").read_text(
            encoding="ascii"
        )
    )
    vector = next(
        item
        for item in fixture["vectors"]
        if item["protocol"] == "custody-release" and item["commitment_sha256"] is not None
    )
    assert vector["tag"] == "chutes-report-data/custody-release-v1\0"
    assert (
        report_data_tags.report_data_nonce(
            "custody-release", vector["nonce"], vector["commitment_sha256"]
        )
        == vector["slot"]
    )


# --- Claims v2 and the requester-capability producer -------------------


@pytest.mark.asyncio
async def test_release_claims_bind_nonce_policy_authority_and_recipient_key():
    client = recipient()
    policy, state, ephemeral, request = await client._proof(
        claims(), subject_kind="metadata_wal_key", subject_id=SUBJECT, key_epoch=1
    )
    commitment = request.commitment
    signed_claims = unsigned_document(request.recipient_claims)
    assert signed_claims["schema"] == "chutes.custody-recipient-claims"
    assert signed_claims["version"] == 2
    assert signed_claims["commitment_schema"] == "chutes.custody-release-commitment"
    assert signed_claims["nonce"] == commitment.nonce == "b" * 64
    assert signed_claims["policy_id"] == commitment.policy_id == POLICY
    assert signed_claims["policy_generation"] == commitment.policy_generation == 2
    assert signed_claims["custody_epoch"] == commitment.custody_epoch == 3
    # The customer-approved key ids of the authority this recipient verified, sorted.
    assert signed_claims["authority_key_ids"] == commitment.authority_key_ids == [AUTHORITY_A, AUTHORITY_B]
    assert signed_claims["recipient_pub_sha256"] == commitment.recipient_pub_sha256
    assert signed_claims["requester_spki_sha256"] is None
    assert commitment.schema_ == "chutes.custody-release-commitment" and commitment.version == 2
    assert commitment.claims_sha256 == request.recipient_claims.document_sha256
    # The quote carries only the tagged custody-release slot over the exact commitment.
    client.quote.assert_awaited_once_with(release_nonce_binding_v2(commitment.nonce, commitment))


@pytest.mark.asyncio
async def test_an_unapproved_authority_key_is_refused_locally_before_any_quote():
    client = recipient()
    client.client.load_policy.side_effect = CustodyAuthorityUnavailable(
        "Authority signing key is not customer-approved"
    )
    with pytest.raises(CustodyAuthorityUnavailable, match="customer-approved"):
        await client._proof(claims(), subject_kind="metadata_wal_key", subject_id=SUBJECT, key_epoch=1)
    client.quote.assert_not_awaited()
    # Pre-bound claims (v2 fields supplied by a caller) are not accepted as base claims.
    client = recipient()
    with pytest.raises(ValueError):
        await client._proof(claims(nonce="0" * 64, policy_id=POLICY), subject_kind="metadata_wal_key",
                            subject_id=SUBJECT, key_epoch=1)
    client.quote.assert_not_awaited()


def capability_client():
    from chutes_guest_common.custody_crypto import key_id, public_pem, verify_document

    authority = ed25519.Ed25519PrivateKey.generate()
    client = recipient()
    authority_id = key_id(authority)
    client.client.authority_keys = {authority_id: public_pem(authority)}
    nonce = client.client.request.return_value
    responses = {}

    async def request(method, path, body=None, **_kwargs):
        if path == "/release/nonce":
            return nonce
        responses["request"] = body
        return responses["answer"](body)

    def verify_signed(value):
        if isinstance(value, dict) and "nonce" in value:
            return value
        return verify_document(value, client.client.authority_keys)

    client.client.request = AsyncMock(side_effect=request)
    client.client.verify_signed = verify_signed
    return client, authority, responses


def capability_document(body, operation, signer, **changes):
    from chutes_guest_common.custody_crypto import canonical_sha256, sign_document

    commitment = body.commitment
    value = {
        "schema": "chutes.custody-requester-capability",
        "version": 1,
        "capability_id": f"capability-{operation}",
        "policy_id": commitment.policy_id,
        "policy_generation": commitment.policy_generation,
        "custody_epoch": commitment.custody_epoch,
        "recipient_kind": commitment.recipient_kind,
        "requester_spki_sha256": commitment.requester_spki_sha256,
        "operations": [operation],
        "read_subjects": ["shared-volume"] if operation == "object_get" else [],
        "mounts": [
            {**entry.model_dump(), "writer_generation": 4, "writer_kind": "metadata_td",
             "writer_identity_sha256": "9" * 64}
            for entry in commitment.mounts
        ] if operation == "mount" else [],
        "claims_sha256": commitment.claims_sha256,
        "commitment_sha256": canonical_sha256(commitment),
        "issued_at": int(datetime.now(timezone.utc).timestamp()),
        "expires_at": int(datetime.now(timezone.utc).timestamp()) + 3600,
    }
    value.update(changes)
    return sign_document(value, signer).model_dump(mode="json")


MOUNT = {"volume_id": SUBJECT, "filesystem_id": "22222222-2222-4222-8222-222222222222", "mode": "ro"}


def workload_claims():
    return claims(recipient_kind="workload_agent", filesystem_id=None, code_sha256="1" * 64)


@pytest.mark.asyncio
async def test_request_capability_returns_one_verified_document_per_operation():
    client, authority, responses = capability_client()
    responses["answer"] = lambda body: {"capabilities": [
        capability_document(body, operation, authority) for operation in body.commitment.operations
    ]}
    leaf = "7" * 64
    documents = await client.request_capability(
        workload_claims(), requester_spki_sha256=leaf, operations=["object_get", "mount"], mounts=[MOUNT]
    )
    assert sorted(documents) == ["mount", "object_get"]
    sent = responses["request"]
    assert sent.commitment.operations == ["mount", "object_get"]
    assert sent.commitment.schema_ == "chutes.custody-requester-commitment"
    assert sent.commitment.requester_spki_sha256 == leaf
    signed_claims = unsigned_document(sent.recipient_claims)
    assert signed_claims["commitment_schema"] == "chutes.custody-requester-commitment"
    assert signed_claims["requester_spki_sha256"] == leaf and signed_claims["recipient_pub_sha256"] is None
    assert signed_claims["nonce"] == sent.commitment.nonce
    client.quote.assert_awaited_once_with(release_nonce_binding_v2(sent.commitment.nonce, sent.commitment))
    assert unsigned_document(documents["mount"])["mounts"][0]["volume_id"] == SUBJECT
    assert unsigned_document(documents["object_get"])["read_subjects"] == ["shared-volume"]


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["combined", "foreign_signer", "other_requester", "count", "mounts", "expired",
                                   "commitment", "shape"])
async def test_request_capability_refuses_any_document_that_differs(fault):
    client, authority, responses = capability_client()
    foreign = ed25519.Ed25519PrivateKey.generate()

    def answer(body):
        documents = [capability_document(body, operation, authority) for operation in body.commitment.operations]
        if fault == "combined":
            documents = [capability_document(body, "mount", authority, operations=["mount", "object_get"],
                                             read_subjects=["shared-volume"])]
        elif fault == "foreign_signer":
            documents = [capability_document(body, "mount", foreign)]
        elif fault == "other_requester":
            documents = [capability_document(body, "mount", authority, requester_spki_sha256="8" * 64)]
        elif fault == "count":
            documents = documents * 2
        elif fault == "mounts":
            documents = [capability_document(body, "mount", authority, mounts=[
                {**MOUNT, "mode": "rw", "writer_generation": 4, "writer_kind": "metadata_td",
                 "writer_identity_sha256": "9" * 64}])]
        elif fault == "expired":
            documents = [capability_document(body, "mount", authority, issued_at=1, expires_at=2)]
        elif fault == "commitment":
            documents = [capability_document(body, "mount", authority, commitment_sha256="0" * 64)]
        else:
            return {"capabilities": documents, "extra": True}
        return {"capabilities": documents}

    responses["answer"] = answer
    with pytest.raises(CustodyAuthorityUnavailable):
        await client.request_capability(
            workload_claims(), requester_spki_sha256="7" * 64, operations=["mount"], mounts=[MOUNT]
        )


def test_guest_services_common_has_no_untagged_release_nonce_binding():
    """chutes-guest-common carries no untagged custody-release construction."""
    import re
    from pathlib import Path

    import chutes_guest_common.custody_crypto as crypto

    assert not hasattr(crypto, "release_nonce_binding")
    root = Path(__file__).resolve().parents[2] / "src" / "chutes-guest-common" / "chutes_guest_common"
    pattern = re.compile(r"\brelease_nonce_binding\b")
    assert [path.name for path in sorted(root.rglob("*.py")) if pattern.search(path.read_text())] == []
