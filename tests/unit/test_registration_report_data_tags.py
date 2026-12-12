"""The agent's registration report-data slot is the registration tag over
``nonce || sha256(canonical(commitment))``; the no-commitment branch stays raw."""

import hashlib
import json
import re
from pathlib import Path

import pytest
from chutes_agent import registration
from chutes_guest_common.report_data_tags import report_data_nonce

NONCE = "1" * 64
COMMITMENT = {
    "schema": "chutes.td-quote-commitment",
    "version": 1,
    "reservation_sha256": "2" * 64,
    "launch_nonce": "bm5ubm5ubm5ubm5ubm5ubm5ubm5ubm5ubm5ubm5ubm4=",
    "attested_spki_sha256": "3" * 64,
    "release_target_sha256": "4" * 64,
    "boot_generation": 1,
}


def test_registration_slot_is_the_tagged_commitment_binding():
    digest = hashlib.sha256(registration.canonical_json_bytes(COMMITMENT)).hexdigest()
    slot = registration.reservation_bound_attestation_nonce(NONCE, COMMITMENT)
    assert slot == report_data_nonce("registration", NONCE, digest)
    # Hand-derived, independent of the module.
    assert (
        slot
        == hashlib.sha256(
            b"chutes-report-data/registration-v1\0"
            + bytes.fromhex(NONCE)
            + bytes.fromhex(digest)
        ).hexdigest()
    )
    untagged = hashlib.sha256(bytes.fromhex(NONCE) + bytes.fromhex(digest)).hexdigest()
    assert slot != untagged and slot != NONCE
    # Any commitment change moves the slot.
    changed = dict(COMMITMENT, boot_generation=2)
    assert registration.reservation_bound_attestation_nonce(NONCE, changed) != slot


def test_no_commitment_registration_stays_raw_on_both_sides():
    """The self-registered CPU path (no reservation, no platform voucher) quotes the raw nonce."""
    for falsy in (None, {}):
        assert registration.reservation_bound_attestation_nonce(NONCE, falsy) == NONCE


def test_malformed_nonce_is_refused():
    with pytest.raises(ValueError):
        registration.reservation_bound_attestation_nonce("Z" * 64, COMMITMENT)


def test_no_fixture_embeds_a_report_data_slot():
    """Fixtures carry nonces and commitments, never a derived slot, so a tag-grammar change
    regenerates exactly three fixtures: report_data_tags_v1.json, runtime_statement_v1.json and
    member_volume_context_v1.json."""
    fixtures = Path(__file__).resolve().parents[1] / "fixtures"
    forbidden = {"report_data", "quote_nonce", "expected_quote_nonce", "evidence_nonce"}
    offenders = []

    def walk(value, path):
        if isinstance(value, dict):
            for key, item in value.items():
                if key in forbidden:
                    offenders.append(f"{path}/{key}")
                walk(item, f"{path}/{key}")
        elif isinstance(value, list):
            for index, item in enumerate(value):
                walk(item, f"{path}/{index}")

    for fixture in sorted(fixtures.glob("*.json")):
        # The tag table's own vectors derive slots by design.
        if fixture.name == "report_data_tags_v1.json":
            continue
        walk(json.loads(fixture.read_text(encoding="utf-8")), fixture.name)
    # The committed evidence-v2 runtime-statement vector may carry report_data only where a
    # synthetic quote's DCAP verdict repeats the quote (.../dcap_verdict/report/TD10/report_data), a
    # slot derived from the tag table. Any other slot key anywhere in it (statement, bundle,
    # negatives, fabric variant) is an offender.
    exempt = [
        offender
        for offender in offenders
        if offender.startswith("runtime_statement_v1.json/")
        and offender.endswith("/dcap_verdict/report/TD10/report_data")
    ]
    assert (
        exempt
    ), "the runtime-statement vector carries no DCAP report_data: drop the exemption"
    # The member volume context vector carries report_data only as each vector's
    # `vectors/<name>/report_data`, derived from the tag table
    # (report_data_nonce("luks", nonce, canonical_sha256(context)) || SPKI).
    # Any other slot key in it is an offender.
    member_volume = [
        offender
        for offender in offenders
        if re.fullmatch(
            r"member_volume_context_v1\.json/vectors/[a-z_]+/report_data", offender
        )
    ]
    assert (
        member_volume
    ), "the member volume context vectors carry no report_data: drop the exemption"
    exempt += member_volume
    assert [offender for offender in offenders if offender not in exempt] == []
