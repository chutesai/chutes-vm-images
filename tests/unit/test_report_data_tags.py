"""The report_data tag table (chutes-guest-common, producer of record) and its vector fixture."""

import json
import re
from pathlib import Path

import pytest
from chutes_guest_common import report_data_tags as tags

_FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "report_data_tags_v1.json"


def _fixture() -> dict:
    return json.loads(_FIXTURE.read_text(encoding="ascii"))


def test_module_matches_fixture():
    """Every vector of the shared fixture recomputes from this tree's copy of the table."""
    fixture = _fixture()
    assert fixture["version"] == tags.REPORT_DATA_TAG_VERSION == 1
    assert (
        fixture["grammar"] == tags.TAG_GRAMMAR == "chutes-report-data/{protocol}-v1\0"
    )
    assert fixture["label_grammar"] == tags.TAG_LABEL_GRAMMAR
    assert fixture["signature_domain_grammar"] == tags.SIGNATURE_DOMAIN_GRAMMAR
    assert fixture["protocols"] == list(tags.PROTOCOLS)
    assert set(fixture["applied"]) == tags.APPLIED
    assert set(fixture["defined"]) == tags.DEFINED
    assert set(fixture["reserved"]) == tags.RESERVED
    assert {
        name: value.encode("ascii") for name, value in fixture["legacy_tags"].items()
    } == (tags.LEGACY_TAGS)
    assert fixture["vectors"], "fixture carries no vectors"
    seen = set()
    for vector in fixture["vectors"]:
        protocol = vector["protocol"]
        assert tags.tag(protocol).decode("ascii") == vector["tag"]
        assert tags.tag_label(protocol) == vector["label"]
        assert vector["tag"] == vector["label"] + "\0"
        slot = tags.report_data_nonce(
            protocol, vector["nonce"], vector["commitment_sha256"]
        )
        assert slot == vector["slot"], protocol
        seen.add((protocol, vector["commitment_sha256"]))
    assert {protocol for protocol, _ in seen} == set(tags.PROTOCOLS)
    slots = [vector["slot"] for vector in fixture["vectors"]]
    assert len(set(slots)) == len(slots), "two vectors share a slot"


def test_public_quote_slot_never_satisfies_runtime_or_registration_slot():
    """A relay attack: a network-reachable quote route asked to quote an internal slot, or the
    original nonce, never produces that slot.
    """
    fixture = _fixture()
    negatives = fixture["negatives"]
    assert {negative["protocol"] for negative in negatives} == set(tags.PROTOCOLS) - {
        "public-quote"
    }
    for negative in negatives:
        public_slot = tags.report_data_nonce(
            "public-quote", negative["public_slot_for"]
        )
        assert public_slot == negative["public_slot"]
        assert public_slot != negative["internal_slot"]
    for vector in fixture["vectors"]:
        if vector["protocol"] == "public-quote":
            continue
        assert tags.report_data_nonce("public-quote", vector["nonce"]) != vector["slot"]
        assert tags.report_data_nonce("public-quote", vector["slot"]) != vector["slot"]
        if vector["commitment_sha256"] is not None:
            assert (
                tags.report_data_nonce(
                    "public-quote", vector["nonce"], vector["commitment_sha256"]
                )
                != vector["slot"]
            )


def test_tag_table_is_fixed_and_disjoint():
    values = [tags.tag(protocol) for protocol in tags.PROTOCOLS]
    assert len(set(values)) == len(values)
    for value in values:
        assert value.endswith(b"\0") and value.startswith(b"chutes-report-data/")
        assert value not in tags.LEGACY_TAGS.values()
    assert tags.APPLIED | tags.DEFINED | tags.RESERVED == set(tags.PROTOCOLS)
    assert not (tags.APPLIED & tags.DEFINED) and not (tags.APPLIED & tags.RESERVED)
    assert tags.APPLIED == {
        "public-quote",
        "runtime-cpu",
        "runtime-gpu",
        "registration",
        "luks",
        "provision",
        "storage-key",
        "runtime-statement",
        "custody-release",  # tagged custody proofs only
    }
    # Every defined protocol is applied; the set keeps its name (empty).
    assert tags.DEFINED == frozenset()
    # The unused E2E-binding construction is reserved, its tag bytes kept.
    assert "e2e-binding" in tags.RESERVED and "e2e-binding" in tags.PROTOCOLS
    assert (
        tags.PUBLIC_QUOTE_TAG
        == tags.tag("public-quote")
        == b"chutes-report-data/public-quote-v1\0"
    )
    assert tags.LEGACY_TAGS == {
        "runtime-nvidia": b"chutes-runtime-nvidia-v1\0",
        "gpu-owner": b"chutes-gpu-owner-v1\0",
    }
    assert tags.SIGNATURE_DOMAIN_GRAMMAR == "chutes-sig-v1\0{protocol}\0"
    assert tags.signature_domain("example") == b"chutes-sig-v1\0example\0"


def test_inputs_are_validated():
    nonce = "0" * 64
    with pytest.raises(KeyError):
        tags.tag("not-a-protocol")
    with pytest.raises(KeyError):
        tags.tag_label("not-a-protocol")
    with pytest.raises(KeyError):
        tags.report_data_nonce("not-a-protocol", nonce)
    for bad in ("0" * 63, "0" * 65, "A" * 64, "g" * 64, "", None):
        with pytest.raises(ValueError):
            tags.report_data_nonce("runtime-cpu", bad)
        if bad is not None:  # None means "no commitment", a valid construction
            with pytest.raises(ValueError):
                tags.report_data_nonce("registration", nonce, bad)
    with pytest.raises(ValueError):
        tags.signature_domain("Not Kebab")
    assert tags.report_data_nonce("runtime-cpu", nonce) != tags.report_data_nonce(
        "runtime-cpu", nonce, "1" * 64
    )


# --- every producer derives its slot from the table ----------

_SRC = Path(__file__).resolve().parents[2] / "src"


def _normalised(path: Path) -> str:
    return re.sub(r"\s+", "", path.read_text(encoding="utf-8"))


def test_slot_producers_use_the_table():
    """Each named producer imports the tag table and carries no inline derivation
    (whitespace-normalised); the raw ``/attest`` slot in providers/base.py is kept by design.
    """
    registration = _SRC / "chutes-agent" / "chutes_agent" / "registration.py"
    providers = _SRC / "chutes-guest-services" / "chutes_guest_services" / "providers" / "base.py"
    attestation = _SRC / "chutes-guest-services" / "chutes_guest_services" / "services" / "attestation.py"
    vm_guest = _SRC / "chutes-vm-guest" / "chutes_vm_guest" / "service.py"
    for path in (registration, providers, attestation, vm_guest):
        assert "report_data_tags" in path.read_text(encoding="utf-8"), path
    text = _normalised(registration)
    assert (
        "bytes.fromhex(nonce)+hashlib.sha256(canonical_json_bytes(quote_commitment)).digest()"
        not in text
    )
    assert "bytes.fromhex(nonce)+bytes.fromhex(context_sha256)" not in text
    assert 'report_data_nonce("runtime-cpu",nonce)' in text
    assert 'report_data_nonce("runtime-gpu",nonce,context_sha256)' in text
    assert 'report_data_nonce("registration",nonce,' in text
    text = _normalised(providers)
    assert (
        "def_build_report_data(self,nonce:str,cert_path:str=SERVER_CERT,*,tag:bytes|None=None)"
        in text
    )
    assert (
        "asyncdefget_quote(self,nonce:str,cert_path:str=SERVER_CERT,*,tag:bytes|None=None)"
        in text
    )
    assert (
        "(nonce_bytes+cert_hash_bytes).hex()" in text
    )  # the raw /attest construction stays
    text = _normalised(attestation)
    assert (
        text.count("tag=PUBLIC_QUOTE_TAG") == 3
    )  # /tdx/quote, /snp/report, /snp/cert-chain
    assert '_gen_vtpm_quote(report_data_nonce("public-quote",nonce))' in text
    text = _normalised(vm_guest)
    assert "tag=PUBLIC_QUOTE_TAG" in text
    # The storage guest's /luks/attest producer binds the luks tag.
    volume_setup = _SRC / "chutes-storage-node" / "chutes_storage_node" / "volume_setup.py"
    assert "report_data_tags" in volume_setup.read_text(encoding="utf-8")
    text = _normalised(volume_setup)
    assert 'tag=report_data_tags.tag("luks")' in text
    assert "provider.get_quote(nonce,cert_path=config.cert_path)" not in text
    # The statement slot is the runtime-statement tag, inlined in the wire module
    # (its byte copies import no repo module) and derived by the agent producer through it.
    wire = _SRC / "chutes-guest-common" / "chutes_guest_common" / "runtime_statement.py"
    text = _normalised(wire)
    assert 'RUNTIME_STATEMENT_TAG=b"chutes-report-data/runtime-statement-v1\\0"' in text
    assert 'RUNTIME_STATEMENT_TAG+bytes.fromhex(value["caller_nonce"])' in text
    producer = _SRC / "chutes-agent" / "chutes_agent" / "runtime_statement.py"
    text = _normalised(producer)
    assert (
        "statement_report_data_nonce," in text
        and "fromchutes_guest_common.runtime_statementimport(" in text
    )
    assert '"report_data_nonce":statement_report_data_nonce(statement)' in text
    assert '"report_data_protocol":"runtime-statement"' in text


def test_storage_node_luks_attest_binds_the_luks_tag(monkeypatch, tmp_path):
    """``_attest_for_key``
    asks the quote provider for the tagged LUKS slot (``tag=chutes-report-data/luks-v1\\0``),
    never the raw ``luks_quote_nonce`` slot the validator refuses."""
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    import test_key_api_contract as key_api

    from chutes_storage_node import volume_setup

    config = key_api._storage_config(tmp_path)
    key_api._stub_validator_ssl_context(monkeypatch)
    provider = SimpleNamespace(
        get_quote=AsyncMock(return_value=b"quote"), last_cert_chain=None
    )

    class _Client:
        def __init__(self, **_kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def post(self, path, json, headers):
            assert path.endswith("/attest")
            return key_api._Response(
                {
                    "volumes": {
                        "chutefs-data": {
                            "current": "current-passphrase",
                            "next": "next-passphrase",
                            "generation": 8,
                            "confirmed_generation": 7,
                            "lease_reused": False,
                        }
                    },
                    "confirm_nonce": "confirm-capability",
                }
            )

    monkeypatch.setattr(volume_setup.httpx, "Client", _Client)
    monkeypatch.setattr(volume_setup, "detect_tee_type", lambda: "tdx")
    monkeypatch.setattr(volume_setup, "get_quote_provider", lambda _tee: provider)

    volume_setup._attest_for_key(config, key_api.NONCE, key_api.BLANK_OBSERVATION)

    assert tags.tag("luks") == b"chutes-report-data/luks-v1\0"
    provider.get_quote.assert_awaited_once_with(
        key_api.NONCE, cert_path=config.cert_path, tag=tags.tag("luks")
    )
