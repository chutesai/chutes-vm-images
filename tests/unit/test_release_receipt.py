"""Offline release-receipt and customer-intent checks; they need no hardware and no real
provenance key."""

import base64
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from chutes_attest import receipt as verifier
from chutes_attest.intent import VerificationIntent, select_receipt
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

L0_REGISTRY_NAME = "l0-publisher-keys.json"


def signed_l0_block(tmp_path, *, tee_type="tdx", channel="stable", compute_type="cpu"):
    """A signed L0 publication (the receipt's `l0` block) and the customer's test
    `chutes.l0-publisher-keys` v1 registry, written next to the receipt key."""

    def digest(value):
        return hashlib.sha256(value.encode()).hexdigest()

    publisher = Ed25519PrivateKey.generate()
    manifest = {
        "schema": "chutes.l0-bootstrap",
        "version": 1,
        "tee_type": tee_type,
        "channel": channel,
        "compute_type": compute_type,
        "key_id": "publisher-1",
        "key_epoch": 1,
        "generation": 4,
        "l0_version": "l0-fixture-1",
        "issued_at": "2026-09-11T00:00:00Z",
        "expires_at": "2026-09-12T00:00:00Z",
        "squashfs": {"sha256": digest("l0 squashfs")},
        "kernel": {"sha256": digest("l0 kernel")},
        "initrd": {"sha256": digest("l0 initrd")},
        "cmdline": {"sha256": digest("l0 cmdline")},
    }
    encoded = verifier.canonical_bytes(manifest).rstrip(b"\n")
    registry = {
        "schema": "chutes.l0-publisher-keys",
        "version": 1,
        "keys": [
            {
                "key_id": "publisher-1",
                "epoch": 1,
                "public_key": base64.b64encode(
                    publisher.public_key().public_bytes(
                        serialization.Encoding.Raw, serialization.PublicFormat.Raw
                    )
                ).decode(),
                "not_before": "2026-09-01T00:00:00Z",
                "not_after": "2026-10-01T00:00:00Z",
                "enabled": True,
            }
        ],
    }
    (tmp_path / L0_REGISTRY_NAME).write_text(json.dumps(registry))
    return {
        "version": manifest["l0_version"],
        "squashfs_sha256": manifest["squashfs"]["sha256"],
        "generation": manifest["generation"],
        "manifest_digest": hashlib.sha256(encoded).hexdigest(),
        "key_id": manifest["key_id"],
        "key_epoch": manifest["key_epoch"],
        "signed_manifest": {
            "manifest": manifest,
            "signature": base64.b64encode(publisher.sign(encoded)).decode(),
        },
        "storage_closure_present": False,
        "storage_closure_exempt": False,
    }


def chain_transparency(key, receipt_id, log_index=1, previous=None):
    """A chain-mode transparency block whose single inclusion entry the receipt key signs."""
    entry_sha = hashlib.sha256(((previous or "") + receipt_id).encode()).hexdigest()
    signature = base64.b64encode(
        key.sign(
            verifier.canonical_bytes(
                {"log_index": log_index, "entry_sha256": entry_sha}
            )
        )
    ).decode()
    return {
        "mode": "chain",
        "entries": [
            {
                "subject_sha256": receipt_id,
                "log_id": verifier._key_id(key.public_key()),
                "log_index": log_index,
                "entry_sha256": entry_sha,
                "previous_entry_sha256": previous,
                "checkpoint_signature": signature,
            }
        ],
    }


@pytest.fixture
def signed_receipt(tmp_path, monkeypatch):
    key = Ed25519PrivateKey.generate()
    public_key = tmp_path / "receipt.pub"
    public_key.write_bytes(
        key.public_key().public_bytes(
            serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
        )
    )
    image = hashlib.sha256(b"fixture image").hexdigest()
    value = "A" * 96
    values = {
        "mrtd": value,
        "boot_rtmrs": {f"RTMR{i}": value for i in range(4)},
        "runtime_rtmrs": {f"RTMR{i}": value for i in range(4)},
    }
    provenance = {
        "schema_version": 2,
        "image": {"sha256": image},
        "role": "chute",
        "tee_type": "tdx",
        "provider": "bare-metal",
        "version": "fixture-1",
        "build_flags": {"debug_build": False},
        "measurements": [{"name": "fixture-measurement", "values": values}],
    }
    payload = verifier.canonical_bytes(provenance).decode()
    artifact = {
        "role": "chute",
        "sha256": image,
        "version": "fixture-1",
        "url": "https://example.org/platform.qcow2",
        "debug": False,
        "kernel_sha256": None,
        "initrd_sha256": None,
        "cmdline_sha256": None,
        "verity_roothash": None,
        "rootfs_manifest_sha256": None,
    }
    pin = {
        "role": "chute",
        "name": "fixture-measurement",
        "image_sha256": image,
        "tee_type": "tdx",
        "provider": "bare-metal",
        "origin": "predicted-only",
        "reproduced": False,
        **{
            name: value
            for name in (
                "mrtd",
                "rtmr0",
                "rtmr1",
                "rtmr2",
                "boot_rtmr3",
                "runtime_rtmr3",
            )
        },
    }
    body = {
        "schema": "chutes.release-receipt.v1",
        "version": 1,
        "release_id": "fixture-release",
        "channel": "stable",
        "tee_type": "tdx",
        "compute_type": "cpu",
        "supersedes_receipt_id": None,
        "source": {"status": "not-declared"},
        "build_inputs": {"status": "not-declared"},
        "artifacts": [artifact],
        "l0": signed_l0_block(tmp_path),
        "launch_profiles": [],
        "expected_measurements": [pin],
        "provenance": [
            {
                "role": "chute",
                "payload": payload,
                "signature": "unit-test-cosign-signature",
                "payload_sha256": hashlib.sha256(payload.encode()).hexdigest(),
            }
        ],
        "reproduction": {"matched": False, "records": []},
        "qualification": {"status": "predicted-only", "bundles": [], "records": []},
        "posture": {
            "debug": False,
            "rc": False,
            "dev_overrides_applied": False,
            "unsigned_debug": False,
        },
    }
    body["launch_profiles"] = [
        {
            "measurement_name": "fixture-measurement",
            "role": "chute",
            "profile_id": "fixture-measurement",
            "shape_id": None,
            "gpu_count": 0,
            "expected_gpus": [],
        }
    ]

    def sign(body, transparency=None, *, v1=False):
        """Envelope v2 (version 2, the transparency block signed) as the Chutes validator signs
        it; only the strip-attack and refusal cases build a v1 envelope (no version, v1 message).
        """
        receipt_id = hashlib.sha256(verifier.canonical_bytes(body)).hexdigest()
        created_at = "2026-09-11T12:00:00.000000Z"
        transparency = transparency or chain_transparency(key, receipt_id)
        if v1:
            envelope = {
                "key_id": verifier._key_id(key.public_key()),
                "algorithm": "ed25519",
                "signature": base64.b64encode(
                    key.sign((receipt_id + created_at).encode())
                ).decode(),
            }
        else:
            envelope = {
                "key_id": verifier._key_id(key.public_key()),
                "algorithm": "ed25519",
                "version": 2,
                "signature": base64.b64encode(
                    key.sign(
                        verifier.receipt_envelope_message(
                            receipt_id, created_at, transparency
                        )
                    )
                ).decode(),
            }
        return verifier.ReleaseReceipt(
            receipt_id=receipt_id,
            document=copy.deepcopy(body),
            created_at=created_at,
            receipt_signature=envelope,
            transparency=transparency,
        )

    # Cosign's cryptographic primitive has separate integration coverage. This fixture
    # records a successful detached-signature verdict to exercise summary binding.
    calls = []

    def cosign(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(verifier.subprocess, "run", cosign)
    return sign(body), key, public_key, sign, calls


def verify(receipt, public_key, **kwargs):
    # Every call gets the customer's L0 publisher registry (every receipt carries `l0`).
    kwargs.setdefault(
        "l0_publisher_registry", Path(public_key).with_name(L0_REGISTRY_NAME)
    )
    return verifier.verify_receipt(
        receipt, provenance_pubkey=public_key, receipt_pubkey=public_key, **kwargs
    )


def test_receipt_verifies_named_checks_and_uses_offline_key_mode(signed_receipt):
    receipt, _, public_key, _, calls = signed_receipt
    result = verify(receipt, public_key)
    assert result["passed"] is True
    assert result["checks"]["receipt_provenance_signature"] == "passed"
    assert calls and "--key" in calls[0] and "--insecure-ignore-tlog" in calls[0]


def test_verify_receipt_returns_the_structured_result(signed_receipt):
    """{"passed", "checks": {name: "passed"/"skipped"}, "checkpoint"}; the
    result's own keys never masquerade as checks."""
    receipt, key, public_key, _, _ = signed_receipt
    result = verify(receipt, public_key)
    assert set(result) == {"passed", "checks", "checkpoint"}
    assert result["checks"] == {name: "passed" for name in verifier.RECEIPT_CHECKS}
    entry = receipt.transparency["entries"][0]
    assert result["checkpoint"] == {
        "log_index": entry["log_index"],
        "entry_sha256": entry["entry_sha256"],
        "checkpoint_signature": entry["checkpoint_signature"],
        "key_id": verifier._key_id(key.public_key()),
    }
    # The returned checkpoint is exactly what --transparency-checkpoint loads next time.
    verifier._validate_checkpoint(result["checkpoint"])
    assert (
        verify(receipt, public_key, transparency_checkpoint=result["checkpoint"])[
            "checks"
        ]["receipt_transparency"]
        == "passed"
    )


def test_mode_none_fails_unless_intent_waives_transparency(signed_receipt):
    """A mode-none receipt is refused under the default intent and SKIPPED (never PASS)
    only when the intent sets require_transparency=false.
    """
    receipt, _, public_key, sign, _ = signed_receipt
    unlogged = sign(receipt.document, {"mode": "none", "entries": []})
    with pytest.raises(
        verifier.ReceiptVerificationError,
        match="receipt_transparency: receipt was published under transparency mode none",
    ):
        verify(unlogged, public_key)
    waived = verify(unlogged, public_key, require_transparency=False)
    assert waived["passed"] is True
    assert waived["checks"]["receipt_transparency"] == "skipped"
    assert waived["checkpoint"] is None
    assert {
        state
        for name, state in waived["checks"].items()
        if name != "receipt_transparency"
    } == {"passed"}
    assert VerificationIntent.model_fields["require_transparency"].default is True
    with pytest.raises(ValueError):
        VerificationIntent(
            receipt_ids=[receipt.receipt_id],
            owner="owner",
            job_id="job",
            container_manifest_digest="sha256:" + "a" * 64,
            require_transparency="false",
        )


STRIPPED = {"mode": "none", "entries": []}


def test_stripped_v1_receipt_is_refused(signed_receipt):
    """A v1-signed chain-mode receipt whose transparency block an intermediary replaced with mode
    none (the v1 message never covered the block) fails receipt_envelope_signature, even under the
    most permissive intent."""
    receipt, _, public_key, sign, _ = signed_receipt
    chained_v1 = sign(receipt.document, v1=True)
    assert chained_v1.transparency["mode"] == "chain"
    stripped = chained_v1.model_copy(update={"transparency": dict(STRIPPED)})
    for require_transparency in (True, False):
        with pytest.raises(
            verifier.ReceiptVerificationError, match="receipt_envelope_signature"
        ):
            verify(stripped, public_key, require_transparency=require_transparency)


def test_v1_envelope_is_refused_under_every_intent(signed_receipt):
    """No intent field, keyword or flag admits a v1 envelope."""
    receipt, _, public_key, sign, _ = signed_receipt
    for transparency in (None, dict(STRIPPED)):
        v1 = sign(receipt.document, transparency, v1=True)
        for require_transparency in (True, False):
            with pytest.raises(
                verifier.ReceiptVerificationError,
                match="receipt_envelope_signature: envelope v2 required",
            ):
                verify(v1, public_key, require_transparency=require_transparency)
    base_intent = {
        "receipt_ids": [receipt.receipt_id],
        "owner": "owner",
        "job_id": "job",
        "container_manifest_digest": "sha256:" + "a" * 64,
    }
    assert VerificationIntent.model_validate(base_intent).require_transparency is True
    with pytest.raises(ValueError, match="accept_receipt_envelope_v1"):
        VerificationIntent.model_validate(
            {**base_intent, "accept_receipt_envelope_v1": True}
        )
    assert "accept_envelope_v1" not in str(verifier.verify_receipt.__code__.co_varnames)


def test_stripped_v2_receipt_fails_envelope(signed_receipt):
    receipt, key, public_key, sign, _ = signed_receipt
    assert receipt.receipt_signature["version"] == 2
    assert verify(receipt, public_key)["checks"]["receipt_envelope_signature"] == (
        "passed"
    )
    for replaced in (
        dict(STRIPPED),
        chain_transparency(key, receipt.receipt_id, log_index=2, previous="a" * 64),
    ):
        tampered = receipt.model_copy(update={"transparency": replaced})
        for require_transparency in (True, False):
            with pytest.raises(
                verifier.ReceiptVerificationError,
                match="receipt_envelope_signature: invalid signature",
            ):
                verify(tampered, public_key, require_transparency=require_transparency)


@pytest.mark.parametrize(
    "change",
    [
        {"remove": True},
        {"version": "2"},
        {"version": 2.0},
        {"version": True},
        {"version": 1},
        {"version": 3},
        {"extra": "field"},
    ],
    ids=["removed", "string", "float", "bool", "v1", "v3", "extra-field"],
)
def test_version_field_tampering_fails(signed_receipt, change):
    receipt, _, public_key, sign, _ = signed_receipt
    envelope = dict(receipt.receipt_signature)
    if change.get("remove"):
        del envelope["version"]
    else:
        envelope.update(change)
    tampered = receipt.model_copy(update={"receipt_signature": envelope})
    with pytest.raises(
        verifier.ReceiptVerificationError, match="receipt_envelope_signature"
    ):
        verify(tampered, public_key)


def test_version_added_to_a_v1_envelope_fails(signed_receipt):
    """An intermediary adding `version: 2` to a v1 envelope does not make it v2."""
    receipt, _, public_key, sign, _ = signed_receipt
    v1 = sign(receipt.document, v1=True)
    promoted = v1.model_copy(
        update={"receipt_signature": {**v1.receipt_signature, "version": 2}}
    )
    with pytest.raises(
        verifier.ReceiptVerificationError,
        match="receipt_envelope_signature: invalid signature",
    ):
        verify(promoted, public_key)


def test_l0_absent_is_refused(signed_receipt):
    """A receipt whose signed body carries `l0: null` fails receipt_l0_signature,
    with or without a registry."""
    receipt, _, public_key, sign, _ = signed_receipt
    body = copy.deepcopy(receipt.document)
    body["l0"] = None
    unpublished = sign(body)
    with pytest.raises(
        verifier.ReceiptVerificationError,
        match="receipt_l0_signature: receipt carries no L0 publication",
    ):
        verify(unpublished, public_key)
    with pytest.raises(verifier.ReceiptVerificationError, match="receipt_l0_signature"):
        verify(unpublished, public_key, l0_publisher_registry=None)
    # The present block needs the customer's registry: without one it is not verified either.
    with pytest.raises(
        verifier.ReceiptVerificationError,
        match="customer L0 publisher registry is required",
    ):
        verify(receipt, public_key, l0_publisher_registry=None)


def test_l0_publication_signature_is_checked_against_the_registry(signed_receipt):
    receipt, _, public_key, sign, _ = signed_receipt
    body = copy.deepcopy(receipt.document)
    body["l0"]["signed_manifest"]["manifest"]["generation"] = 5
    body["l0"]["generation"] = 5
    with pytest.raises(verifier.ReceiptVerificationError, match="receipt_l0_signature"):
        verify(sign(body), public_key)


def test_validator_signature_cannot_replace_signed_expected_measurements(
    signed_receipt,
):
    receipt, _, public_key, sign, _ = signed_receipt
    receipt.document["expected_measurements"][0]["mrtd"] = "B" * 96
    resigned = sign(receipt.document)
    with pytest.raises(
        verifier.ReceiptVerificationError, match="expected measurements differ"
    ):
        verify(resigned, public_key)


@pytest.mark.parametrize(
    "field,value",
    [
        ("debug", True),
        ("rc", True),
        ("dev_overrides_applied", True),
        ("unsigned_debug", True),
    ],
)
def test_posture_never_becomes_trusted_by_resigning(signed_receipt, field, value):
    receipt, _, public_key, sign, _ = signed_receipt
    receipt.document["posture"][field] = value
    with pytest.raises(verifier.ReceiptVerificationError, match="receipt_posture"):
        verify(sign(receipt.document), public_key)


def test_receipt_digest_and_wrong_key_are_rejected(signed_receipt, tmp_path):
    receipt, _, public_key, _, _ = signed_receipt
    other_key = tmp_path / "other.pub"
    other_key.write_bytes(
        Ed25519PrivateKey.generate()
        .public_key()
        .public_bytes(
            serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
        )
    )
    with pytest.raises(verifier.ReceiptVerificationError, match="untrusted signer"):
        verify(receipt, other_key)
    receipt.document["channel"] = "altered"
    with pytest.raises(verifier.ReceiptVerificationError, match="digest mismatch"):
        verify(receipt, public_key)


def test_missing_provenance_signature_and_false_reproduction_are_rejected(
    signed_receipt,
):
    receipt, _, public_key, sign, _ = signed_receipt
    body = copy.deepcopy(receipt.document)
    body["provenance"][0]["signature"] = ""
    with pytest.raises(verifier.ReceiptVerificationError, match="signature"):
        verify(sign(body), public_key)
    body = copy.deepcopy(receipt.document)
    body["reproduction"]["matched"] = True
    with pytest.raises(
        verifier.ReceiptVerificationError, match="aggregate reproduction"
    ):
        verify(sign(body), public_key)


def test_chain_requires_consistency_and_rejects_fork(signed_receipt):
    receipt, key, public_key, sign, _ = signed_receipt
    entry_sha = hashlib.sha256(receipt.receipt_id.encode()).hexdigest()
    checkpoint_body = {"log_index": 1, "entry_sha256": entry_sha}
    signature = base64.b64encode(
        key.sign(verifier.canonical_bytes(checkpoint_body))
    ).decode()
    entry = {
        "subject_sha256": receipt.receipt_id,
        "log_id": verifier._key_id(key.public_key()),
        "log_index": 1,
        "entry_sha256": entry_sha,
        "previous_entry_sha256": None,
        "checkpoint_signature": signature,
    }
    chained = sign(receipt.document, {"mode": "chain", "entries": [entry]})
    assert verify(chained, public_key)["checks"]["receipt_transparency"] == "passed"
    checkpoint = {
        **checkpoint_body,
        "checkpoint_signature": signature,
        "key_id": entry["log_id"],
    }
    assert verify(chained, public_key, transparency_checkpoint=checkpoint)["passed"]
    checkpoint["entry_sha256"] = "b" * 64
    checkpoint["checkpoint_signature"] = base64.b64encode(
        key.sign(verifier.canonical_bytes({"log_index": 1, "entry_sha256": "b" * 64}))
    ).decode()
    with pytest.raises(verifier.ReceiptVerificationError, match="fork"):
        verify(chained, public_key, transparency_checkpoint=checkpoint)


def test_customer_receipt_selection_precedes_measurement_comparison(signed_receipt):
    receipt, _, _, _, _ = signed_receipt
    intent = VerificationIntent(
        receipt_ids=[receipt.receipt_id],
        owner="expected-owner",
        chute_id="expected-chute",
        container_manifest_digest="sha256:" + "a" * 64,
        require_hardware_qualified=False,
        require_reproduced=False,
    )
    statement = {
        "platform": {
            "release_id": "fixture-release",
            "image_sha256": receipt.document["artifacts"][0]["sha256"],
            "image_version": "fixture-1",
            "measurement_name": "fixture-measurement",
            "provider": "bare-metal",
            "tee_type": "tdx",
        }
    }
    assert select_receipt([receipt], statement, intent) is receipt
    for field, value in (
        ("image_sha256", "b" * 64),
        ("measurement_name", "other"),
        ("release_id", "other"),
        ("image_version", "other"),
    ):
        altered = copy.deepcopy(statement)
        altered["platform"][field] = value
        with pytest.raises(verifier.ReceiptVerificationError, match="receipt_selected"):
            select_receipt([receipt], altered, intent)
    with pytest.raises(verifier.ReceiptVerificationError):
        select_receipt([receipt], statement, intent, envelope_receipt_id="c" * 64)


def test_saved_checkpoint_requires_and_accepts_complete_consistency_gap(signed_receipt):
    receipt, key, public_key, sign, _ = signed_receipt
    key_id = verifier._key_id(key.public_key())
    first_hash = hashlib.sha256(("a" * 64).encode()).hexdigest()
    second_hash = hashlib.sha256((first_hash + "b" * 64).encode()).hexdigest()
    final_hash = hashlib.sha256((second_hash + receipt.receipt_id).encode()).hexdigest()

    def signature(index, digest):
        return base64.b64encode(
            key.sign(
                verifier.canonical_bytes({"log_index": index, "entry_sha256": digest})
            )
        ).decode()

    checkpoint = {
        "log_index": 1,
        "entry_sha256": first_hash,
        "checkpoint_signature": signature(1, first_hash),
        "key_id": key_id,
    }
    entry = {
        "subject_sha256": receipt.receipt_id,
        "log_id": key_id,
        "log_index": 3,
        "entry_sha256": final_hash,
        "previous_entry_sha256": second_hash,
        "checkpoint_signature": signature(3, final_hash),
    }
    chained = sign(receipt.document, {"mode": "chain", "entries": [entry]})
    with pytest.raises(verifier.ReceiptVerificationError, match="missing or forked"):
        verify(chained, public_key, transparency_checkpoint=checkpoint)
    rows = [
        {
            "log_index": 2,
            "receipt_id": "b" * 64,
            "entry_sha256": second_hash,
            "previous_entry_sha256": first_hash,
            "checkpoint_signature": signature(2, second_hash),
            "key_id": key_id,
        }
    ]
    verified = verify(
        chained,
        public_key,
        transparency_checkpoint=checkpoint,
        transparency_entries=rows,
    )
    assert verified["checks"]["receipt_transparency"] == "passed"
    # The newest verified checkpoint is the receipt's own (index 3), not the saved one.
    assert verified["checkpoint"]["log_index"] == 3
    assert verified["checkpoint"]["entry_sha256"] == final_hash
    # A saved checkpoint ahead of the receipt stays the newest once the gap is proven.
    later_hash = hashlib.sha256((final_hash + "e" * 64).encode()).hexdigest()
    ahead = {
        "log_index": 4,
        "entry_sha256": later_hash,
        "checkpoint_signature": signature(4, later_hash),
        "key_id": key_id,
    }
    later_row = {
        "log_index": 4,
        "receipt_id": "e" * 64,
        "entry_sha256": later_hash,
        "previous_entry_sha256": final_hash,
        "checkpoint_signature": signature(4, later_hash),
        "key_id": key_id,
    }
    newer = verify(
        chained,
        public_key,
        transparency_checkpoint=ahead,
        transparency_entries=[later_row],
    )
    assert newer["checkpoint"] == ahead


def test_intent_defaults_require_reproduction_qualification_and_private_key(
    signed_receipt,
):
    receipt, _, _, _, _ = signed_receipt
    intent = VerificationIntent(
        receipt_ids=[receipt.receipt_id],
        owner="owner",
        job_id="job",
        container_manifest_digest="sha256:" + "a" * 64,
    )
    assert (
        intent.require_hardware_qualified
        and intent.require_reproduced
        and intent.require_agent_private_statement_key
    )
    with pytest.raises(ValueError, match="GCP"):
        intent.model_validate({**intent.model_dump(), "providers_allowed": ["gcp"]})


def add_reproduction(body):
    def digest(value):
        return hashlib.sha256(value.encode()).hexdigest()

    artifacts = {
        name: digest(name)
        for name in (
            "qcow2",
            "kernel",
            "initrd",
            "cmdline",
            "rootfs_manifest",
            "verity_roothash",
            "provenance",
            "predicted_measurements",
        )
    }
    artifacts["qcow2"] = body["artifacts"][0]["sha256"]
    artifacts["provenance"] = body["provenance"][0]["payload_sha256"]
    # The aggregate is guest_reproduced and l0_reproduced: the record also rebuilds the
    # published L0 bytes named by the signed L0 manifest.
    l0_manifest = body["l0"]["signed_manifest"]["manifest"]
    artifacts.update(
        squashfs=l0_manifest["squashfs"]["sha256"],
        l0_kernel=l0_manifest["kernel"]["sha256"],
        l0_initrd=l0_manifest["initrd"]["sha256"],
        l0_cmdline=l0_manifest["cmdline"]["sha256"],
        l0_rootfs_manifest=digest("l0 rootfs manifest"),
    )
    record = {
        "schema": "chutes.build-record.v1",
        "version": 1,
        "builder_id": "builder-a",
        "environment_digest": digest("environment"),
        "built_at": "2026-09-11T12:00:00Z",
        "source": {"source_manifest_sha256": digest("source")},
        "build_inputs": {
            "toolchain": {
                "qemu": {"binary_sha256": digest("qemu"), "reproduced": False},
                "firmware": {"sha256": digest("firmware"), "reproduced": False},
            }
        },
        "binding": {"source_manifest_sha256": digest("source")},
        "artifacts": artifacts,
        "dev_overlays_applied": False,
    }
    second = {**copy.deepcopy(record), "builder_id": "builder-b"}
    builders = [
        {
            **{
                name: row[name]
                for name in ("builder_id", "environment_digest", "built_at")
            },
            "record": row,
        }
        for row in (record, second)
    ]
    document = {
        "schema": "chutes.build-reproduction.v1",
        "version": 1,
        "builders": builders,
        "binding": record["binding"],
        "compared_artifacts": sorted(artifacts),
        "matched": True,
        "dev_overlays_applied": False,
    }
    payload = verifier.canonical_bytes(document).decode()
    body["reproduction"] = {
        "matched": True,
        "records": [
            {
                "role": "chute",
                "payload": payload,
                "signature": "fixture",
                "record_sha256": digest(payload),
                "builders": builders,
                "matched": True,
                "compared_artifacts": sorted(artifacts),
            }
        ],
    }
    body["source"] = {
        "status": "declared",
        "records": [{"role": "chute", **record["source"]}],
    }
    body["build_inputs"] = {
        "status": "declared",
        "records": [{"role": "chute", **record["build_inputs"]}],
    }
    body["expected_measurements"][0]["reproduced"] = True


def test_builders_prove_full_guest_artifact_comparison(signed_receipt):
    receipt, _, public_key, sign, _ = signed_receipt
    add_reproduction(receipt.document)
    assert (
        verify(sign(receipt.document), public_key)["checks"][
            "receipt_reproduction_signature"
        ]
        == "passed"
    )
    receipt.document["source"]["records"][0]["source_manifest_sha256"] = "b" * 64
    with pytest.raises(verifier.ReceiptVerificationError, match="source/build inputs"):
        verify(sign(receipt.document), public_key)


def test_reproduction_toolchain_must_match_signed_launch_environment(signed_receipt):
    receipt, _, public_key, sign, _ = signed_receipt
    body = receipt.document
    provenance = verifier._json(body["provenance"][0]["payload"])
    provenance["launch_contract"] = {
        "firmware_sha256": hashlib.sha256(b"other firmware").hexdigest()
    }
    payload = verifier.canonical_bytes(provenance).decode()
    body["provenance"][0].update(
        payload=payload, payload_sha256=hashlib.sha256(payload.encode()).hexdigest()
    )
    add_reproduction(body)
    with pytest.raises(verifier.ReceiptVerificationError, match="build toolchain"):
        verify(sign(body), public_key)


@pytest.mark.parametrize("invalid", ["duplicated", "dev-placeholder"])
def test_qualification_cannot_relabel_invalid_capture(signed_receipt, invalid):
    receipt, _, public_key, sign, _ = signed_receipt
    body = receipt.document

    def digest(value):
        return hashlib.sha256(value.encode()).hexdigest()

    capture = _captured_row(("quote_sha256", "ccel_sha256", "ccel_replay_sha256"), body)
    rows = [capture]
    if invalid == "duplicated":
        rows.append(copy.deepcopy(capture))
    else:
        capture["quote_sha256"] = digest(
            "dev-only-placeholder:fixture-release:fixture-measurement:quote"
        )
    document = {
        "schema": "chutes.qualification-bundle.v1",
        "version": 1,
        "dev_overlays_applied": False,
        "records": rows,
    }
    payload = verifier.canonical_bytes(document).decode()
    body["qualification"] = {
        "status": "hardware-qualified",
        "bundles": [
            {
                "role": "chute",
                "payload": payload,
                "signature": "fixture",
                "bundle_sha256": digest(payload),
            }
        ],
        "records": [{"role": "chute", **row} for row in rows],
    }
    with pytest.raises(
        verifier.ReceiptVerificationError, match="receipt_qualification_signature"
    ):
        verify(sign(body), public_key)


def _digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


CAPTURE_PIN_VALUE_FIELDS = (
    "mrtd",
    "rtmr0",
    "rtmr1",
    "rtmr2",
    "boot_rtmr3",
    "runtime_rtmr3",
    "measurement",
    "policy",
    "min_tcb",
    "expected_vmpl",
    "processor_model",
    "id_key_digest",
    "vtpm_pcrs",
    "vtpm_security_flags",
)


def _values_sha256(pin):
    """A captured row's ``measurement_values_sha256`` as the Chutes validator computes it, from the
    receipt's expected entry."""
    values = {
        "name": pin["name"],
        "tee_type": pin["tee_type"],
        "provider": pin["provider"],
        **{field: pin.get(field) for field in CAPTURE_PIN_VALUE_FIELDS},
    }
    return hashlib.sha256(verifier.canonical_bytes(values)).hexdigest()


def _captured_row(evidence_fields, body, tool=None):
    """A hardware-captured row naming ``evidence_fields`` (the role's signed
    provenance TEE type decides which evidence a row must name), bound as the Chutes validator binds it to
    ``body``'s artifact and published expected values, signed (the signature is checked
    only under a capture-signer registry)."""
    pin = body["expected_measurements"][0]
    return {
        "measurement_name": "fixture-measurement",
        "status": "hardware-captured",
        **{name: _digest(name) for name in evidence_fields},
        "capture_signer_spki_sha256": _digest("capture signer"),
        "verifier": {
            "tool": tool
            or (
                "dcap-qvl" if body["tee_type"] == "tdx" else "chutes-attest.snp_verify"
            ),
            "version": "1",
            "collateral_sha256": _digest("collateral"),
        },
        "image_sha256": body["artifacts"][0]["sha256"],
        "measurement_values_sha256": _values_sha256(pin),
        "capture_signature": "capture signature",
    }


def _qualify(body, rows):
    """``body`` carrying one chute bundle of ``rows`` and the matching hardware-captured
    summary and origins."""
    document = {
        "schema": "chutes.qualification-bundle.v1",
        "version": 1,
        "dev_overlays_applied": False,
        "records": rows,
    }
    payload = verifier.canonical_bytes(document).decode()
    body["qualification"] = {
        "status": "hardware-qualified",
        "bundles": [
            {
                "role": "chute",
                "payload": payload,
                "signature": "fixture",
                "bundle_sha256": _digest(payload),
            }
        ],
        "records": [{"role": "chute", **row} for row in rows],
    }
    for pin in body["expected_measurements"]:
        pin["origin"] = "hardware-captured"
    return body


def _as_snp(body, tmp_path):
    """The fixture receipt re-expressed as a bare-metal SEV-SNP CPU release (schema-1
    provenance whose one row pins a launch measurement)."""
    measurement = "B" * 96
    provenance = verifier._json(body["provenance"][0]["payload"])
    provenance.update(schema_version=1, tee_type="sev-snp")
    provenance["measurements"][0]["values"] = {"measurement": measurement}
    payload = verifier.canonical_bytes(provenance).decode()
    body["provenance"][0].update(
        payload=payload, payload_sha256=hashlib.sha256(payload.encode()).hexdigest()
    )
    body["tee_type"] = "sev-snp"
    body["l0"] = signed_l0_block(tmp_path, tee_type="sev-snp")
    pin = body["expected_measurements"][0]
    for name in ("mrtd", "rtmr0", "rtmr1", "rtmr2", "boot_rtmr3", "runtime_rtmr3"):
        pin.pop(name)
    pin.update(tee_type="sev-snp", measurement=measurement)
    return body


TDX_EVIDENCE = ("quote_sha256", "ccel_sha256", "ccel_replay_sha256")
SNP_EVIDENCE = ("report_sha256",)


def test_a_tdx_capture_names_its_quote_and_ccel(signed_receipt):
    receipt, _, public_key, sign, _ = signed_receipt
    base = copy.deepcopy(receipt.document)
    body = _qualify(copy.deepcopy(base), [_captured_row(TDX_EVIDENCE, base)])
    result = verify(sign(body), public_key)
    assert result["checks"]["receipt_qualification_signature"] == "passed"
    for evidence in (SNP_EVIDENCE, (*TDX_EVIDENCE, *SNP_EVIDENCE), TDX_EVIDENCE[:2]):
        body = _qualify(copy.deepcopy(base), [_captured_row(evidence, base)])
        with pytest.raises(
            verifier.ReceiptVerificationError, match="receipt_qualification_signature"
        ):
            verify(sign(body), public_key)


def test_an_snp_capture_names_its_report(signed_receipt, tmp_path):
    """An SEV-SNP role's hardware capture names its attestation report (no quote,
    no CCEL); TDX evidence, both shapes or a placeholder report digest are refused."""
    receipt, _, public_key, sign, _ = signed_receipt
    base = _as_snp(copy.deepcopy(receipt.document), tmp_path)
    body = _qualify(copy.deepcopy(base), [_captured_row(SNP_EVIDENCE, base)])
    result = verify(sign(body), public_key)
    assert result["checks"]["receipt_qualification_signature"] == "passed"
    assert sign(body).document["qualification"]["status"] == "hardware-qualified"
    placeholder = _captured_row(SNP_EVIDENCE, base)
    placeholder["report_sha256"] = _digest(
        "dev-only-placeholder:fixture-release:fixture-measurement:report"
    )
    flat = _captured_row(SNP_EVIDENCE, base)
    flat["report_sha256"] = "7" * 64
    for row in (
        _captured_row(TDX_EVIDENCE, base),
        _captured_row((*TDX_EVIDENCE, *SNP_EVIDENCE), base),
        _captured_row((), base),
        _captured_row(SNP_EVIDENCE, base, tool="dcap-qvl"),
        placeholder,
        flat,
    ):
        body = _qualify(_as_snp(copy.deepcopy(receipt.document), tmp_path), [row])
        with pytest.raises(
            verifier.ReceiptVerificationError, match="receipt_qualification_signature"
        ):
            verify(sign(body), public_key)


def test_the_client_refuses_a_captured_row_the_chutes_validator_refuses(signed_receipt, tmp_path):
    """The client refuses every captured row the Chutes validator would refuse, from the receipt alone:
    another image, values the receipt does not publish, another TEE's verifier, a missing or
    extra key, no signature, the provenance key as signer."""
    receipt, _, public_key, sign, _ = signed_receipt
    base = copy.deepcopy(receipt.document)
    provenance_spki = verifier._spki_sha256(Path(public_key).read_bytes())

    def edited(edit):
        row = _captured_row(TDX_EVIDENCE, base)
        edit(row)
        return row

    cases = (
        (lambda r: r.update(image_sha256=_digest("another image")), "another image"),
        (
            lambda r: r.update(measurement_values_sha256=_digest("other values")),
            "measurement values the receipt does not publish",
        ),
        (
            lambda r: r["verifier"].update(tool="chutes-attest.snp_verify"),
            "verifier identity",
        ),
        (lambda r: r["verifier"].update(version=""), "verifier identity"),
        (lambda r: r.pop("capture_signature"), "exactly its evidence"),
        (lambda r: r.pop("image_sha256"), "exactly its evidence"),
        (lambda r: r.update(extra="x"), "exactly its evidence"),
        (lambda r: r.update(capture_signature=" "), "capture signer's signature"),
        (
            lambda r: r.update(capture_signer_spki_sha256=provenance_spki),
            "the provenance key is never a capture signer",
        ),
    )
    for edit, message in cases:
        body = _qualify(copy.deepcopy(base), [edited(edit)])
        with pytest.raises(verifier.ReceiptVerificationError, match=message):
            verify(sign(body), public_key)
    # A pin changed after the capture: the row's values digest does not match it.
    body = _qualify(copy.deepcopy(base), [_captured_row(TDX_EVIDENCE, base)])
    body["expected_measurements"][0]["rtmr1"] = "C" * 96
    with pytest.raises(verifier.ReceiptVerificationError):
        verify(sign(body), public_key)


def _capture_registry(tmp_path, *pems):
    path = (
        tmp_path
        / f"capture-signers-{len(list(tmp_path.glob('capture-signers-*')))}.json"
    )
    path.write_text(
        json.dumps(
            {
                "schema": "chutes.release-capture-signers.v1",
                "version": 1,
                "signers": [
                    {"signer_id": f"capture-{i}", "public_key_pem": pem}
                    for i, pem in enumerate(pems)
                ],
            }
        )
    )
    return path


def _p256_pem():
    from cryptography.hazmat.primitives.asymmetric import ec

    key = ec.generate_private_key(ec.SECP256R1()).public_key()
    return key.public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
    ).decode()


def test_under_a_capture_signer_registry_every_row_signature_is_verified(
    signed_receipt, tmp_path, monkeypatch
):
    """Under a capture-signer registry (``chutes.release-capture-signers.v1``) the signer must be
    registered and the row's cosign signature (over the row without it) must verify, offline."""
    receipt, _, public_key, sign, calls = signed_receipt
    base = copy.deepcopy(receipt.document)
    pem, other = _p256_pem(), _p256_pem()
    row = _captured_row(TDX_EVIDENCE, base)
    row["capture_signer_spki_sha256"] = verifier._spki_sha256(pem.encode())
    body = _qualify(copy.deepcopy(base), [row])
    registry = _capture_registry(tmp_path, pem, other)
    result = verify(sign(body), public_key, capture_signers=registry)
    assert result["checks"]["receipt_qualification_signature"] == "passed"
    capture_calls = [
        call
        for call in calls
        if any(str(arg).endswith("capture-signer.pub") for arg in call)
    ]
    assert len(capture_calls) == 1
    assert (
        capture_calls[0][1] == "verify-blob"
        and "--insecure-ignore-tlog" in capture_calls[0]
    )
    # A signer outside the registry is refused.
    with pytest.raises(
        verifier.ReceiptVerificationError, match="outside the capture-signer"
    ):
        verify(
            sign(body), public_key, capture_signers=_capture_registry(tmp_path, other)
        )

    # A signature that does not verify is refused.
    def rejecting(command, **kwargs):
        calls.append(command)
        rejected = any(str(arg).endswith("capture-signer.pub") for arg in command)
        return SimpleNamespace(returncode=1 if rejected else 0)

    monkeypatch.setattr(verifier.subprocess, "run", rejecting)
    with pytest.raises(
        verifier.ReceiptVerificationError, match="does not verify under its registry"
    ):
        verify(sign(body), public_key, capture_signers=registry)
    with pytest.raises(ValueError, match="registry"):
        verifier.load_capture_signers(_capture_registry(tmp_path))


def test_extra_launch_profile_cannot_be_added_by_receipt_signer(signed_receipt):
    receipt, _, public_key, sign, _ = signed_receipt
    receipt.document["launch_profiles"].append(
        {**receipt.document["launch_profiles"][0], "measurement_name": "foreign"}
    )
    with pytest.raises(verifier.ReceiptVerificationError, match="extra launch profile"):
        verify(sign(receipt.document), public_key)


@pytest.mark.parametrize(
    "path,bad",
    [
        (("mrtd",), "Z" * 96),
        (("boot_rtmrs", "RTMR1"), "A" * 95),
        (("runtime_rtmrs", "RTMR3"), ""),
    ],
    ids=["mrtd-non-hex", "rtmr1-short", "runtime-rtmr3-empty"],
)
def test_provenance_rtmr_values_are_hex_validated(signed_receipt, path, bad):
    """Every signed TDX provenance value is 96 hex before the pin comparison (the pin alone is
    not enough: a receipt signer controls it as well)."""
    receipt, _, public_key, sign, _ = signed_receipt
    body = copy.deepcopy(receipt.document)
    provenance = verifier._json(body["provenance"][0]["payload"])
    values = provenance["measurements"][0]["values"]
    target = values
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = bad
    payload = verifier.canonical_bytes(provenance).decode()
    body["provenance"][0].update(
        payload=payload, payload_sha256=hashlib.sha256(payload.encode()).hexdigest()
    )
    pin = body["expected_measurements"][0]
    mapped = {
        "mrtd": values["mrtd"],
        "rtmr0": values["boot_rtmrs"]["RTMR0"],
        "rtmr1": values["boot_rtmrs"]["RTMR1"],
        "rtmr2": values["boot_rtmrs"]["RTMR2"],
        "boot_rtmr3": values["boot_rtmrs"]["RTMR3"],
        "runtime_rtmr3": values["runtime_rtmrs"]["RTMR3"],
    }
    # The receipt signer makes the pin agree, so only the hex rule can refuse it.
    pin.update(mapped)
    with pytest.raises(
        verifier.ReceiptVerificationError,
        match="signed TDX measurement values must be 96 hex characters",
    ):
        verify(sign(body), public_key)
