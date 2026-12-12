"""The checking firmware's decision, predicted vs tampered tables, in the Python model.

The model folds the ``etc/table-loader`` script and each ``QEMU_LOADER_ALLOCATE`` blob, in loader
order, into the transcript ``T`` and compares it with the ``chutes.platform_tables=`` token of the
kernel-hashes-verified command line: no token is "unchecked", a member "accept", anything else
"refuse".
"""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
import struct
import zlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
VECTORS = ROOT / "tests" / "fixtures" / "snp_platform_transcript_vectors_v1.json"


def _producer():
    spec = importlib.util.spec_from_file_location(
        "snp_transcript_vector_producer",
        ROOT / "tests" / "fixtures" / "regenerate_snp_platform_transcript_vectors.py",
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def producer():
    return _producer()


@pytest.fixture(scope="module")
def vectors():
    return json.loads(VECTORS.read_bytes())


def _items(item_set: dict) -> list[bytes]:
    return [
        zlib.decompress(base64.b64decode(item["zlib_base64"]))
        for item in item_set["items"]
    ]


def _without_encodings(document: dict) -> dict:
    copy = json.loads(json.dumps(document))
    for item_set in copy["item_sets"]:
        for item in item_set["items"]:
            item.pop("zlib_base64")
    return copy


def test_the_vector_file_equals_its_producer(producer, vectors):
    produced = producer.build()
    # Every field and every decoded item equal the producer's; only an item's zlib encoding
    # may differ between zlib builds, so the committed encoding is compared decoded.
    assert _without_encodings(vectors) == _without_encodings(produced)
    for committed_set, produced_set in zip(vectors["item_sets"], produced["item_sets"]):
        assert _items(committed_set) == _items(produced_set), committed_set["id"]
    assert VECTORS.read_bytes().decode("ascii") == (
        json.dumps(vectors, indent=1, sort_keys=True) + "\n"
    )


def test_the_transcript_is_the_sha384_chain_of_item_digests(producer):
    assert producer.fold([]) == "00" * 48
    first, second = b"etc/table-loader bytes", b"a table blob"
    expected = bytes(48)
    for item in (first, second):
        expected = hashlib.sha384(expected + hashlib.sha384(item).digest()).digest()
    assert producer.fold([first, second]) == expected.hex()
    # Order matters and every byte matters.
    assert producer.fold([second, first]) != expected.hex()
    assert producer.fold([first, second + b"\0"]) != expected.hex()
    assert (
        len(producer.fold([first])) == 96
        and producer.fold([first]) == producer.fold([first]).lower()
    )


def test_items_follow_the_loader_order(producer, vectors):
    sets = {item_set["id"]: item_set for item_set in vectors["item_sets"]}
    for item_set in sets.values():
        assert item_set["items"][0]["name"] == "etc/table-loader"
        items = _items(item_set)
        assert producer.fold(items) == item_set["transcript"]
        for item, data in zip(item_set["items"], items):
            assert hashlib.sha256(data).hexdigest() == item["sha256"]
            assert len(data) == item["size"]
    honest_names = [item["name"] for item in sets["chute-honest"]["items"]]
    assert honest_names == ["etc/table-loader", "etc/acpi/tables", "etc/acpi/rsdp"]
    swapped = [item["name"] for item in sets["tampered-swapped-order"]["items"]]
    assert swapped == ["etc/table-loader", "etc/acpi/rsdp", "etc/acpi/tables"]
    added = [item["name"] for item in sets["tampered-added-allocate"]["items"]]
    assert added == [
        "etc/table-loader",
        "etc/acpi/tables",
        "etc/vmgenid_guid",
        "etc/acpi/rsdp",
    ]
    # The loader the model reads is a whole number of 128-byte QEMU loader entries.
    loader = _items(sets["chute-honest"])[0]
    assert len(loader) % 128 == 0
    assert struct.unpack_from("<I", loader)[0] == 1  # ALLOCATE first


def test_the_model_decides_every_case(producer, vectors):
    transcripts = {
        item_set["id"]: item_set["transcript"] for item_set in vectors["item_sets"]
    }
    for case in vectors["cases"]:
        assert (
            producer.decide(
                transcripts[case["item_set"]], bytes.fromhex(case["cmdline_hex"])
            )
            == case["decision"]
        ), case["id"]


def test_the_prediction_is_accepted_and_every_tampering_refused(vectors):
    decisions = {case["id"]: case["decision"] for case in vectors["cases"]}
    assert decisions["honest-chute-accepted"] == "accept"
    assert decisions["honest-chute-in-a-three-member-set"] == "accept"
    assert decisions["sixteen-members-with-the-transcript"] == "accept"
    assert decisions["token-before-the-console"] == "accept"
    assert decisions["token-after-two-spaces"] == "accept"
    for tampered in (
        "tampered-aml-byte",
        "tampered-extra-ssdt",
        "tampered-added-allocate",
        "tampered-loader-command",
        "tampered-swapped-order",
        "tampered-dropped-table",
        "tampered-empty-loader",
    ):
        assert decisions[f"{tampered}-refused"] == "refuse", tampered
    assert decisions["another-roles-set"] == "refuse"
    for malformed in (
        "two-tokens",
        "token-and-bare-key",
        "bare-key",
        "empty-value",
        "uppercase-member",
        "95-digit-member",
        "97-digit-member",
        "unsorted-members",
        "duplicate-member",
        "trailing-comma",
        "seventeen-members",
        "non-ascii-byte",
        "missing-nul",
        "embedded-nul",
    ):
        assert decisions[malformed] == "refuse", malformed
    assert decisions["no-token-unchecked"] == "unchecked"
    assert decisions["empty-command-line-unchecked"] == "unchecked"
    assert decisions["prefixed-key-is-not-the-token"] == "unchecked"
    # Every tampered set's transcript differs from the honest one.
    transcripts = {
        item_set["id"]: item_set["transcript"] for item_set in vectors["item_sets"]
    }
    honest = transcripts["chute-honest"]
    assert all(
        transcript != honest
        for name, transcript in transcripts.items()
        if name.startswith("tampered-")
    )


def test_a_failed_fold_refuses_a_tokened_line_and_leaves_an_untokened_one_unchecked(
    producer,
):
    token = producer.render_token(["a" * 96])
    assert producer.decide(None, f"ro {token}".encode() + b"\0") == "refuse"
    assert producer.decide(None, b"ro\0") == "unchecked"


def test_the_contract_constants(producer, vectors):
    assert vectors["schema"] == "chutes.snp-platform-transcript-vectors.v1"
    assert vectors["enforcement"] == producer.ENFORCEMENT == "ovmf-fwcfg-transcript-v1"
    assert vectors["token_key"] == producer.TOKEN_KEY == "chutes.platform_tables="
    assert producer.MEMBER_SIZE == 96 and producer.MAX_MEMBERS == 16
    assert producer.render_token(["b" * 96, "a" * 96, "b" * 96]) == (
        "chutes.platform_tables=" + "a" * 96 + "," + "b" * 96
    )
