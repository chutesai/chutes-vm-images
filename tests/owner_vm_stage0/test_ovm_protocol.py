"""The stage-0 wire protocol: canonical JSON, H(set), the signed claim/keys/commit
messages and their refusal codes, the closed result and status documents."""

import hashlib
import json

import pytest
from chutes_owner_vm_stage0 import protocol
from chutes_owner_vm_stage0.protocol import Refusal
from cryptography.hazmat.primitives.asymmetric import ed25519

from .conftest import BOOT_ID, SPKI, VM_ID, raw


def test_canonical_json_is_the_clients_encoding():
    value = {"b": [1, "é"], "a": None, "c": True}
    assert protocol.canonical(value) == '{"a":null,"b":[1,"é"],"c":true}'.encode(
        "utf-8"
    )
    assert (
        protocol.canonical(value)
        == json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode()
    )


def test_h_set_is_the_labelled_canonical_sorted_set():
    key_set = ["11" * 32, "22" * 32]
    expected = hashlib.sha256(
        b"chutes-owner-vm/v1/claim-key-set\0"
        + json.dumps(key_set, separators=(",", ":")).encode()
    ).hexdigest()
    assert protocol.claim_key_set_sha256(key_set) == expected
    for bad in ([], ["22" * 32, "11" * 32], ["11" * 32, "11" * 32], ["AB" * 32], "x"):
        with pytest.raises(ValueError):
            protocol.claim_key_set_sha256(bad)


def test_strict_json_refuses_duplicates_and_nan():
    with pytest.raises(ValueError):
        protocol.parse_json(b'{"a":1,"a":2}')
    with pytest.raises(ValueError):
        protocol.parse_json(b'{"a":NaN}')
    with pytest.raises(ValueError):
        protocol.parse_json(b"x" * (protocol.MAX_DOCUMENT_BYTES + 1))


def test_a_valid_claim_parses_with_its_sha256_and_key(owner):
    message = owner.claim()
    claim = protocol.parse_claim(raw(message))
    assert claim.vm_id == VM_ID
    assert claim.sha256 == hashlib.sha256(raw(message)).hexdigest()
    assert claim.claim_key_spki_sha256 == owner.spki_sha256
    assert claim.claim_key_set_sha256 == owner.key_set_sha256
    assert claim.stage0_spki_sha256 == SPKI


@pytest.mark.parametrize(
    "change",
    [
        {"schema": "chutes-owner-vm/v1/keys"},
        {"vm_id": "not-a-uuid"},
        {"mode": "rescue"},
        {"rescue": "yes"},
        {"nonce": "z" * 64},
        {"stage0_spki_sha256": "AB" * 32},
        {"expected_header_sha256": "cc" * 32},  # a first claim names no header
        {"rescue": True},  # rescue needs an unlock
        {"claim_key_set": []},
        {"claim_key": "!!"},
        {"extra": 1},
    ],
)
def test_a_malformed_claim_is_claim_signature_invalid(owner, change):
    message = owner.claim()
    message.update(change)
    message = owner.sign(message)
    with pytest.raises(Refusal) as refused:
        protocol.parse_claim(raw(message))
    assert refused.value.code == "claim_signature_invalid"


def test_an_unlock_needs_a_header_and_no_resume(owner):
    for change in ({"expected_header_sha256": None}, {"resume_first_claim": True}):
        message = owner.claim(mode="unlock", header="cc" * 32)
        message.update(change)
        with pytest.raises(Refusal) as refused:
            protocol.parse_claim(raw(owner.sign(message)))
        assert refused.value.code == "claim_signature_invalid"


def test_a_claim_signed_by_another_key_is_refused(owner):
    other = ed25519.Ed25519PrivateKey.generate()
    with pytest.raises(Refusal) as refused:
        protocol.parse_claim(raw(owner.claim(key=other)))
    assert refused.value.code == "claim_signature_invalid"


def test_a_changed_signed_field_is_refused(owner):
    message = owner.claim()
    message["nonce"] = "f" * 64
    with pytest.raises(Refusal) as refused:
        protocol.parse_claim(raw(message))
    assert refused.value.code == "claim_signature_invalid"


def test_a_key_outside_its_own_set_is_claim_key_unexpected(owner):
    message = owner.claim(key_set=["00" * 32])
    with pytest.raises(Refusal) as refused:
        protocol.parse_claim(raw(message))
    assert refused.value.code == "claim_key_unexpected"


def test_keys_parse_and_zero(owner):
    claim_message = owner.claim()
    claim = protocol.parse_claim(raw(claim_message))
    keys = protocol.parse_keys(raw(owner.keys(claim_message)), claim, boot_id=BOOT_ID)
    assert keys.source == "seed"
    assert bytes(keys.volume_key) == owner.volume_key
    assert keys.authorized_keys == {"root": [owner.ssh_line]}
    keys.zero()
    assert bytes(keys.volume_key) == bytes(32)


@pytest.mark.parametrize(
    "change",
    [
        {"boot_id": "another-boot"},
        {"claim_sha256": "00" * 32},
        {"vm_id": "00000000-0000-4000-8000-000000000000"},
        {"generation_floor": -1},
        {"generation_floor": True},
        {"authorized_keys": {"admin": ["ssh-ed25519 AAAA"]}},
        {"authorized_keys": {"root": ['command="x" ssh-ed25519 AAAAC3Nz']}},
        {"authorized_keys": {"root": []}},
        {"wireguard_peers": []},
        {"wireguard_peers": ["AAAA"]},
        {"volume_key": "AAAA"},
        {"source": None},  # a first claim names its source
        {"schema": "chutes-owner-vm/v1/claim"},
    ],
)
def test_a_wrong_keys_message_is_claim_key_mismatch(owner, change):
    claim_message = owner.claim()
    claim = protocol.parse_claim(raw(claim_message))
    message = owner.keys(claim_message)
    message.update(change)
    with pytest.raises(Refusal) as refused:
        protocol.parse_keys(raw(owner.sign(message)), claim, boot_id=BOOT_ID)
    assert refused.value.code == "claim_key_mismatch"


def test_keys_from_another_key_are_claim_key_mismatch(owner):
    claim_message = owner.claim()
    claim = protocol.parse_claim(raw(claim_message))
    other = ed25519.Ed25519PrivateKey.generate()
    with pytest.raises(Refusal) as refused:
        protocol.parse_keys(
            raw(owner.keys(claim_message, key=other)), claim, boot_id=BOOT_ID
        )
    assert refused.value.code == "claim_key_mismatch"


def test_an_unlock_carries_no_source_and_an_image_its_block(owner):
    unlock_message = owner.claim(mode="unlock", header="cc" * 32)
    unlock = protocol.parse_claim(raw(unlock_message))
    keys = protocol.parse_keys(
        raw(owner.keys(unlock_message, source=None)), unlock, boot_id=BOOT_ID
    )
    assert keys.source is None
    image = {
        "type": "image",
        "url": "https://store.example/x",
        "ciphertext_sha256": "11" * 32,
        "plaintext_sha256": "22" * 32,
        "plaintext_bytes": 4096,
        "header_sha256": "33" * 32,
        "image_key": protocol.b64(bytes(32)),
    }
    first_message = owner.claim(
        source_sha256=protocol.sha256_hex(
            protocol.canonical(
                {k: v for k, v in image.items() if k not in ("url", "image_key")}
            )
        )
    )
    first = protocol.parse_claim(raw(first_message))
    keys = protocol.parse_keys(
        raw(owner.keys(first_message, source=image)), first, boot_id=BOOT_ID
    )
    assert keys.source.url == "https://store.example/x"
    for bad in (
        {**image, "url": "http://store.example/x"},
        {**image, "image_key": "AA=="},
    ):
        with pytest.raises(Refusal):
            protocol.parse_keys(
                raw(owner.keys(first_message, source=bad)), first, boot_id=BOOT_ID
            )


def test_commit_and_rescue_commit(owner):
    claim = protocol.parse_claim(raw(owner.claim(mode="unlock", header="cc" * 32)))
    digest = "44" * 32
    assert (
        protocol.parse_commit(
            raw(owner.commit(digest)), claim, rescue=False, result_sha256=digest
        )
        == digest
    )
    for message, rescue in (
        (owner.commit("55" * 32), False),  # another result
        (
            owner.commit(digest, rescue=True),
            False,
        ),  # a rescue-commit on the normal route
        (owner.commit(digest), True),
        (owner.commit(digest, key=ed25519.Ed25519PrivateKey.generate()), False),
    ):
        with pytest.raises(Refusal) as refused:
            protocol.parse_commit(
                raw(message), claim, rescue=rescue, result_sha256=digest
            )
        assert refused.value.code == "commit_mismatch"


def test_the_result_document_has_exactly_the_closed_keys():
    result = protocol.result_document(
        vm_id=VM_ID,
        boot_id=BOOT_ID,
        stage0_release="s0-2604.1",
        generation_read=3,
        generation_written=4,
        luks_uuid="u",
        header_sha256="aa" * 32,
        header_bytes=1,
        ssh_host_key="ssh-ed25519 AAAA",
        wireguard={},
        image_plaintext_sha256=None,
        rescue_host_key=None,
        fs_check=None,
        fs_counters_ok=True,
    )
    assert set(result) == protocol.RESULT_KEYS
    assert result["schema"] == "chutes-owner-vm/v1/claim-result"
    with pytest.raises(ValueError):
        protocol.result_document(
            **{
                **{
                    k: v
                    for k, v in result.items()
                    if k not in ("schema", "ssh_host_keys")
                },
                "ssh_host_key": "x",
                "generation_written": 5,
            }
        )


def test_the_status_document_and_refusal_codes():
    status = protocol.status_document(
        stage="locked",
        boot_id=BOOT_ID,
        release="r",
        launch_generation=None,
        refusal=None,
    )
    assert set(status) == {
        "stage",
        "boot_id",
        "release",
        "launch_generation",
        "refusal",
    }
    with pytest.raises(ValueError):
        protocol.status_document(
            stage="open",
            boot_id=BOOT_ID,
            release="r",
            launch_generation=None,
            refusal=None,
        )
    with pytest.raises(ValueError):
        Refusal("made_up_code")
    assert Refusal("claim_token_invalid", 401).body() == {
        "refusal": "claim_token_invalid"
    }


VALIDATOR_REFUSAL_CODES = (
    "claim_already_made",
    "claim_token_invalid",
    "claim_signature_invalid",
    "claim_key_unexpected",
    "vm_id_mismatch",
    "volume_initialised",
    "volume_blank",
    "header_mismatch",
    "luks_policy",
    "register_not_baseline",
    "claim_key_mismatch",
    "key_rejected",
    "volume_foreign",
    "generation_stale",
    "fs_counter_regressed",
    "image_fetch_failed",
    "image_header_invalid",
    "image_header_mismatch",
    "image_chunk_invalid",
    "image_truncated",
    "image_too_long",
    "image_trailing_data",
    "image_too_large",
    "image_length_mismatch",
    "image_digest_mismatch",
    "image_incompatible",
    "owner_fs_needs_repair",
    "commit_mismatch",
    "host_data_mismatch",
    "launch_refused",
)


def test_the_refusal_codes_are_the_validators_heartbeat_enum():
    """The Chutes validator's stage-0 refusal codes (the heartbeat's ``stage0_refusal``), plus
    image_source_mismatch and the data-volume session codes.
    """
    assert VALIDATOR_REFUSAL_CODES == (
        "claim_already_made",
        "claim_token_invalid",
        "claim_signature_invalid",
        "claim_key_unexpected",
        "vm_id_mismatch",
        "volume_initialised",
        "volume_blank",
        "header_mismatch",
        "luks_policy",
        "register_not_baseline",
        "claim_key_mismatch",
        "key_rejected",
        "volume_foreign",
        "generation_stale",
        "fs_counter_regressed",
        "image_fetch_failed",
        "image_header_invalid",
        "image_header_mismatch",
        "image_chunk_invalid",
        "image_truncated",
        "image_too_long",
        "image_trailing_data",
        "image_too_large",
        "image_length_mismatch",
        "image_digest_mismatch",
        "image_incompatible",
        "owner_fs_needs_repair",
        "commit_mismatch",
        "host_data_mismatch",
        "launch_refused",
    )
    # The source check's code, then the data-volumes/v1 session codes; the Chutes validator accepts
    # them too. The per-volume codes travel only in the v2 result.
    assert protocol.REFUSAL_CODES == VALIDATOR_REFUSAL_CODES[:26] + (
        "image_source_mismatch",
    ) + VALIDATOR_REFUSAL_CODES[26:] + (
        "volume_data_absent",
        "volume_data_blank",
        "volume_data_initialised",
        "volume_data_header_mismatch",
        "volume_data_luks_policy",
    )
    assert protocol.HTTP_ONLY_CODES == (
        "result_not_ready",
        "claim_other_boot",
        "volume_data_too_many",
    )
    assert protocol.VOLUME_REFUSAL_CODES == (
        "volume_data_key_rejected",
        "volume_data_luks_policy",
        "volume_data_foreign",
        "volume_data_generation_stale",
        "volume_data_initialised",
        "volume_data_unused",
        "volume_data_io_error",
    )


def _final(code="vm_generation_stale", **changes):
    detail = {
        "schema": "chutes-owner-vm/v1/guest-refusal",
        "code": code,
        "final": True,
        **changes,
    }
    return json.dumps({"detail": detail}).encode()


def test_only_the_validators_exact_final_form_ends_the_retries():
    """The Chutes validator's final refusal codes."""
    assert set(protocol.GUEST_FINAL_CODES) == {
        "vm_generation_stale",
        "vm_guest_authority_ended",
        "vm_owner_mode_required",
        "vm_policy_not_installed",
        "vm_mount_required_missing",
        "vm_mount_luks_identity_invalid",
        "vm_mount_luks_identity_changed",
        "vm_mount_generation_invalid",
        "vm_mount_generation_stale",
    }
    for code, refusal in protocol.GUEST_FINAL_CODES.items():
        assert protocol.final_refusal(409, _final(code)) == code
        assert refusal in protocol.REFUSAL_CODES
        assert protocol.LaunchRefused(code).refusal == refusal
    assert protocol.GUEST_FINAL_CODES["vm_mount_generation_stale"] == "generation_stale"
    for status, body in (
        (403, _final()),
        (500, _final()),
        (409, _final(final=False)),
        (409, _final(final="true")),
        (409, _final(code="vm_something_else")),
        (409, _final(schema="chutes-owner-vm/v1/other")),
        (409, _final(extra=1)),
        (409, json.dumps({"detail": "vm_generation_stale"}).encode()),
        (409, json.dumps({"detail": {"code": "vm_generation_stale"}}).encode()),
        (
            409,
            json.dumps({"detail": json.loads(_final())["detail"], "other": 1}).encode(),
        ),
        (409, b"not json"),
        (409, b"\xff"),
    ):
        assert protocol.final_refusal(status, body) is None, (status, body)


# --- source_sha256 --------------------------------------------------------------------------------------


def test_source_sha256_is_the_canonical_image_source_without_its_url_or_key():
    """sha256 of the client's canonical JSON of {type, ciphertext_sha256, plaintext_sha256, plaintext_bytes,
    header_sha256}; null for the seed and for no source. A fixed vector (written out byte for byte).
    """
    source = protocol.ImageSource(
        url="https://storage.googleapis.com/b/o?X-Goog-Signature=00",
        ciphertext_sha256="11" * 32,
        plaintext_sha256="22" * 32,
        plaintext_bytes=4096,
        header_sha256="33" * 32,
        image_key=bytearray(32),
    )
    preimage = (
        '{"ciphertext_sha256":"'
        + "11" * 32
        + '","header_sha256":"'
        + "33" * 32
        + '","plaintext_bytes":4096,"plaintext_sha256":"'
        + "22" * 32
        + '","type":"image"}'
    ).encode()
    assert protocol.source_sha256(source) == hashlib.sha256(preimage).hexdigest()
    assert (
        protocol.source_sha256(source)
        == "dd88917d068445957c6832487074cc86fd9180ee2a16394af536aa8f40d98ef3"
    )
    source.url, source.image_key = "https://elsewhere.example/o", bytearray(
        b"\x01" * 32
    )
    assert protocol.source_sha256(source) == hashlib.sha256(preimage).hexdigest()
    assert (
        protocol.source_sha256("seed") is None and protocol.source_sha256(None) is None
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"source_sha256": "AB" * 32},  # not lowercase hex
        {"source_sha256": "ab" * 31},
        {"source_sha256": 7},
        {"mode": "unlock", "header": "cc" * 32, "source_sha256": "ab" * 32},
        {"mode": "recover", "header": "cc" * 32, "source_sha256": "ab" * 32},
    ],
)
def test_a_claim_names_a_source_only_as_a_first_claim_and_as_a_sha256(owner, changes):
    with pytest.raises(Refusal) as refused:
        protocol.parse_claim(raw(owner.claim(**changes)))
    assert refused.value.code == "claim_signature_invalid"


def test_a_claim_without_source_sha256_is_refused(owner):
    message = owner.claim()
    message.pop("source_sha256")
    with pytest.raises(Refusal) as refused:
        protocol.parse_claim(raw(owner.sign(message)))
    assert refused.value.code == "claim_signature_invalid"
    named = protocol.parse_claim(raw(owner.claim(source_sha256="ab" * 32)))
    assert named.source_sha256 == "ab" * 32
    assert protocol.parse_claim(raw(owner.claim())).source_sha256 is None
