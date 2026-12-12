"""The shared sandbox_session module against its published vectors.

Self-contained (its own ``sys.path`` setup, no conftest fixture) so it also runs in a bare
CPython 3.12 or 3.13 venv holding only ``cryptography`` and pytest:
``python -m pytest --noconftest -p no:cacheprovider tests/unit/sandbox/test_sandbox_session_module.py``.
"""

from __future__ import annotations

import base64
import copy
import importlib.util
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
for _root in (REPO / "src" / "chutes-sandbox-common",):
    if str(_root) not in sys.path:
        sys.path.insert(0, str(_root))

from chutes_sandbox_common import sandbox_session as ss  # noqa: E402

FIXTURES = REPO / "tests" / "fixtures"
SESSION_VECTORS = json.loads((FIXTURES / "sandbox_session_v1.json").read_text("ascii"))
START_VECTORS = json.loads((FIXTURES / "sandbox_start_v1.json").read_text("ascii"))
SESSIONS = {item["name"]: item for item in SESSION_VECTORS["sessions"]}


def _report_data_tags():
    """The guest common package's ``report_data_tags`` loaded by path (standard library only)."""
    path = REPO / "src" / "chutes-guest-common" / "chutes_guest_common" / "report_data_tags.py"
    spec = importlib.util.spec_from_file_location("_p2_report_data_tags", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_runs_on_a_supported_interpreter():
    assert sys.version_info[:2] in ((3, 12), (3, 13))


def test_canonical_json_is_sorted_compact_ascii_and_integer_only():
    assert (
        ss.canonical({"b": 1, "a": [True, None, "é"]})
        == b'{"a":[true,null,"\\u00e9"],"b":1}'
    )
    with pytest.raises(ss.SessionError):
        ss.canonical({"a": 1.0})
    with pytest.raises(ss.SessionError):
        ss.canonical({"a": [float("nan")]})
    with pytest.raises(ss.SessionError):
        ss.canonical({1: "x"})


def test_public_quote_tag_equals_the_report_data_tag_table():
    tags = _report_data_tags()
    assert ss.PUBLIC_QUOTE_TAG == tags.PUBLIC_QUOTE_TAG
    constants = SESSION_VECTORS["constants"]
    assert bytes.fromhex(constants["public_quote_tag_hex"]) == tags.PUBLIC_QUOTE_TAG


def test_the_two_signature_domains_follow_the_reserved_grammar():
    tags = _report_data_tags()
    assert ss.SIGNATURE_DOMAINS == ("sandbox-session", "sandbox-record")
    assert ss.SESSION_SIGNATURE_DOMAIN == tags.signature_domain("sandbox-session")
    assert ss.RECORD_SIGNATURE_DOMAIN == tags.signature_domain("sandbox-record")
    constants = SESSION_VECTORS["constants"]
    assert (
        constants["session_signature_domain_hex"] == ss.SESSION_SIGNATURE_DOMAIN.hex()
    )
    assert constants["record_signature_domain_hex"] == ss.RECORD_SIGNATURE_DOMAIN.hex()
    assert constants["serving_leaf_oid"] == ss.SANDBOX_SERVING_LEAF_OID
    assert ss.SANDBOX_SERVING_LEAF_OID.startswith("2.25.")
    assert ss.SANDBOX_SERVING_LEAF_OID != "1.3.6.1.4.1.59999.1.1"


@pytest.mark.parametrize("name", sorted(SESSIONS))
def test_signed_sessions_verify_with_rsa_and_ec_boot_keys(name):
    vector = SESSIONS[name]
    session, signature = vector["session"], vector["signature"]
    ss.validate_session(session)
    assert ss.session_sha256(session) == vector["session_sha256"]
    assert ss.verify_session_signature(
        session, signature, session["keys"]["issuer_cert_pem"]
    )
    from cryptography import x509
    from cryptography.hazmat.primitives.asymmetric import ec, rsa

    issuer = x509.load_pem_x509_certificate(session["keys"]["issuer_cert_pem"].encode())
    expected = {
        rsa.RSAPublicKey: "rsassa-pkcs1v15-sha256",
        ec.EllipticCurvePublicKey: "ecdsa-p256-sha256",
    }
    assert any(
        isinstance(issuer.public_key(), kind) and vector["scheme"] == scheme
        for kind, scheme in expected.items()
    )
    altered = copy.deepcopy(session)
    altered["service_nonce"] = "f" * 64
    assert not ss.verify_session_signature(
        altered, signature, session["keys"]["issuer_cert_pem"]
    )


@pytest.mark.parametrize("name", sorted(SESSIONS))
def test_quote_binding_matches_the_vector_and_the_tag_table(name):
    vector = SESSIONS[name]
    session = vector["session"]
    nonce = ss.quote_nonce(session, vector["signature"])
    assert nonce == vector["n_hex"]
    from cryptography import x509

    issuer = x509.load_pem_x509_certificate(session["keys"]["issuer_cert_pem"].encode())
    data = ss.report_data(nonce, ss.spki_der(issuer.public_key()))
    assert len(data) == 64
    assert data[:32].hex() == _report_data_tags().report_data_nonce(
        "public-quote", nonce
    )
    assert data[32:].hex() == session["keys"]["issuer_spki_sha256"]
    other = SESSIONS["ec_boot_key" if name != "ec_boot_key" else "rsa_boot_key"]
    assert ss.quote_nonce(other["session"], other["signature"]) != nonce


@pytest.mark.parametrize("name", sorted(SESSIONS))
def test_serving_leaf_is_bound_to_this_sandbox_and_boot_key(name):
    vector = SESSIONS[name]
    session = vector["session"]
    check = SESSION_VECTORS["serving_leaf_check"]
    now = datetime.strptime(check["now"], "%Y-%m-%dT%H:%M:%S.%fZ").replace(
        tzinfo=timezone.utc
    )
    issuer = session["keys"]["issuer_cert_pem"]
    leaf = vector["serving_cert_pem"]
    ss.verify_serving_leaf(
        leaf,
        issuer,
        sandbox_id=session["sandbox_id"],
        start_request_sha256=session["start_request_sha256"],
        now=now,
    )
    from cryptography import x509

    parsed = x509.load_pem_x509_certificate(leaf.encode())
    assert ss.spki_sha256(parsed) == session["keys"]["serving_leaf_spki_sha256"]
    with pytest.raises(ss.SessionError):
        ss.verify_serving_leaf(
            leaf,
            issuer,
            sandbox_id="7e6d5c4b-3a29-4180-9f7e-6d5c4b3a2918",
            start_request_sha256=session["start_request_sha256"],
            now=now,
        )
    with pytest.raises(ss.SessionError):
        ss.verify_serving_leaf(
            leaf,
            issuer,
            sandbox_id=session["sandbox_id"],
            start_request_sha256="0" * 64,
            now=now,
        )
    with pytest.raises(ss.SessionError):
        ss.verify_serving_leaf(
            leaf,
            issuer,
            sandbox_id=session["sandbox_id"],
            start_request_sha256=session["start_request_sha256"],
            now=now + timedelta(days=400),
        )
    other = SESSIONS["ec_boot_key" if name != "ec_boot_key" else "rsa_boot_key"]
    with pytest.raises(ss.SessionError):
        ss.verify_serving_leaf(
            leaf,
            other["session"]["keys"]["issuer_cert_pem"],
            sandbox_id=session["sandbox_id"],
            start_request_sha256=session["start_request_sha256"],
            now=now,
        )


@pytest.mark.parametrize(
    "vector", START_VECTORS["process_vectors"], ids=lambda vector: vector["name"]
)
def test_effective_process_merge_vectors(vector):
    for mode in vector["storage_modes"]:
        assert mode in ss.STORAGE_MODES
        effective = ss.effective_process(vector["image_config"], vector["process"])
        assert effective == vector["effective"]
        assert (
            ss.effective_summary(vector["image_config"], vector["process"])
            == vector["effective_summary"]
        )
        assert ss.requested_process(vector["process"]) == vector["requested_summary"]


def test_merge_precedence_rules():
    config = {
        "config": {"User": "app", "WorkingDir": "/srv", "Env": ["A=1", "A=2", "B=x=y"]}
    }
    assert ss.effective_process(config, {"user": None, "workdir": None, "env": {}}) == {
        "user": "app",
        "workdir": "/srv",
        "env": {"A": "2", "B": "x=y"},
    }
    merged = ss.effective_process(
        config, {"user": "root", "workdir": "/w", "env": {"A": "3"}}
    )
    assert merged == {"user": "root", "workdir": "/w", "env": {"A": "3", "B": "x=y"}}
    assert ss.effective_process({}, {"user": None, "workdir": None, "env": {}}) == {
        "user": "",
        "workdir": "/",
        "env": {},
    }


@pytest.mark.parametrize("name", sorted(SESSIONS))
def test_session_records_requested_and_effective_halves(name):
    vector = SESSIONS[name]
    payload, session = vector["start_payload"], vector["session"]
    assert session["process"]["requested"] == ss.requested_process(payload["process"])
    assert session["process"]["effective"] == ss.effective_summary(
        vector["image_config"], payload["process"]
    )
    assert session["process"]["requested"] != session["process"]["effective"]
    assert session["start_request_sha256"] == ss.canonical_sha256(payload)


def test_readback_env_admits_only_podman_additions():
    effective = {"A": "1", "PATH": "/opt/bin"}
    assert ss.readback_env_matches(
        {"A": "1", "PATH": "/opt/bin", "HOSTNAME": "sandbox"}, effective
    )
    assert ss.readback_env_matches(
        {"A": "1", "PATH": "/opt/bin", "container": "podman"}, effective
    )
    assert not ss.readback_env_matches(
        {"A": "1", "PATH": "/opt/bin", "EXTRA": "x"}, effective
    )
    assert not ss.readback_env_matches({"A": "2", "PATH": "/opt/bin"}, effective)
    assert not ss.readback_env_matches({"PATH": "/opt/bin"}, effective)
    assert not ss.readback_env_matches({"A": "1", "PATH": "/usr/bin"}, effective)
    # Measured: podman adds exactly HOSTNAME, container and (without an image PATH) PATH
    assert ss.PODMAN_ENV_ADDITIONS == ("HOSTNAME", "PATH", "container")
    assert ss.readback_env_matches(
        {
            "A": "1",
            "PATH": "/usr/local/bin",
            "HOSTNAME": "sandbox",
            "container": "podman",
        },
        {"A": "1"},
    )
    for name in ("HOME", "TERM"):
        assert not ss.readback_env_matches(
            {"A": "1", "PATH": "/opt/bin", name: "x"}, effective
        ), name


@pytest.mark.parametrize(
    "vector", SESSION_VECTORS["exec_accept_as_sent"], ids=lambda vector: vector["name"]
)
def test_exec_accept_records_the_request_as_sent(vector):
    assert ss.exec_accept_data(vector["request"]) == vector["accept_data"]


@pytest.mark.parametrize(
    "vector", SESSION_VECTORS["transcripts"], ids=lambda vector: vector["name"]
)
def test_transcript_vectors(vector):
    session = SESSIONS[vector["session"]]
    result = ss.check_bundle(
        session["session"], session["signature"], vector["records"]
    )
    expected = vector["expected"]
    assert result["state"] == expected["state"], result
    assert result["failure"] == expected.get("failure"), result
    if "close_reason" in expected:
        assert result["close_reason"] == expected["close_reason"]
    if "candidate_started" in expected:
        assert result["candidate_started"] is expected["candidate_started"]
    if result["state"] != "invalid" and vector["records"]:
        last = vector["records"][-1]
        assert result["head"] == {
            "seq": last["record"]["seq"],
            "sha256": ss.record_link(last["record"], last["signature"]),
        }


def test_every_valid_vector_admits_only_inside_its_plan():
    """Each egress_accept of a valid vector names a rule of its phase in
    that session's plan, with its rule_index, as the broker would admit it (sandbox-api's check).
    """
    from chutes_sandbox_common import sandbox_egress_plan as plans

    platform = json.loads((FIXTURES / "sandbox_egress_plan_v1.json").read_text())[
        "platform_endpoints"
    ]
    checked = 0
    for vector in SESSION_VECTORS["transcripts"]:
        if vector["expected"]["state"] == "invalid":
            continue
        plan = SESSIONS[vector["session"]]["session"]["egress"]["plan"]
        for entry in vector["records"]:
            record = entry["record"]
            if record["op"] != "egress_accept":
                continue
            data = record["data"]
            index, reason = plans.match(
                plan, data["phase"], data["name"], data["port"], platform
            )
            assert reason is None, (vector["name"], data)
            assert index == data["rule_index"], (vector["name"], data)
            checked += 1
    assert checked > 0


def test_the_published_vectors_cover_the_named_cases():
    names = {vector["name"] for vector in SESSION_VECTORS["transcripts"]}
    for required in (
        "valid_delete_before_begin",
        "valid_bootstrap_deadline",
        "valid_failed_begin_then_self_close",
        "valid_sigterm_in_bootstrap",
        "valid_sigterm_during_begin",
        "valid_running_close_settles_exec_after_close_accept",
        "valid_egress_link_down_at_close",
        "valid_natural_close_in_window",
        "valid_advance_cuts_open_connection",
        "valid_dns_refusal_reasons_in_summary",
        "valid_tar_get_archive_digest_beside_member_manifest",
        "invalid_close_outcome_without_accept",
        "invalid_two_close_accepts",
        "invalid_close_between_begin_accept_and_outcome",
        "invalid_self_close_with_caller_kind",
        "invalid_requested_close_names_another_sandbox",
        "invalid_operation_after_close_accept",
        "invalid_egress_accept_after_close_accept",
        "invalid_exec_before_begin_outcome",
        "invalid_egress_accept_before_begin",
        "invalid_second_begin",
        "invalid_operation_after_failed_begin",
        "invalid_suffix_missing_close_accept",
        "invalid_suffix_missing_summary",
        "invalid_close_start_failed_after_completed_begin",
        "invalid_admission_in_advance_window",
        "invalid_missing_cut",
        "invalid_extra_connection_listed",
        "invalid_cut_record_after_the_advance_outcome",
    ):
        assert required in names, required
    failures = {
        vector["expected"].get("failure") for vector in SESSION_VECTORS["transcripts"]
    }
    assert {
        "signature",
        "chain_break",
        "fork",
        "unpaired_accept",
        "record_after_close",
        "bootstrap_boundary",
        "transition_consistent",
        "close_grammar",
        "caller_kind",
    } <= failures


def test_tar_outcome_archive_digest_is_separate_from_the_member_manifest():
    vector = next(
        item
        for item in SESSION_VECTORS["transcripts"]
        if item["name"] == "valid_tar_get_archive_digest_beside_member_manifest"
    )
    outcome = next(
        entry["record"]
        for entry in vector["records"]
        if entry["record"]["op"] == "tar_get" and entry["record"]["stage"] == "outcome"
    )
    data = outcome["data"]
    assert data["archive"]["sha256"] != data["member_manifest_sha256"]
    assert set(data["archive"]) == {"sha256", "bytes"}


def test_dns_refusals_are_counted_with_a_null_port():
    vector = next(
        item
        for item in SESSION_VECTORS["transcripts"]
        if item["name"] == "valid_dns_refusal_reasons_in_summary"
    )
    summary = next(
        entry["record"]["data"]
        for entry in vector["records"]
        if entry["record"]["op"] == "egress_summary"
    )
    reasons = {(item["reason"], item["port"]) for item in summary["denied"]}
    assert ("not_allowed", None) in reasons
    assert ("platform_endpoint", None) in reasons
    assert ("limit", None) in reasons
    assert ("not_allowed", 8080) in reasons


@pytest.mark.parametrize(
    "vector", SESSION_VECTORS["invalid_sessions"], ids=lambda vector: vector["name"]
)
def test_invalid_sessions(vector):
    result = ss.check_bundle(vector["session"], vector["signature"], [])
    assert result["state"] == "invalid"
    assert result["failure"] == vector["failure"]


def test_a_transcript_swapped_onto_another_session_breaks_the_chain():
    vector = next(
        item
        for item in SESSION_VECTORS["transcripts"]
        if item["name"] == "valid_minimal_running"
    )
    other = SESSIONS["ec_boot_key"]
    result = ss.check_bundle(other["session"], other["signature"], vector["records"])
    assert result["state"] == "invalid"
    assert result["failure"] in ("chain_break", "signature")


def test_record_signatures_are_ed25519_over_the_record_domain():
    vector = next(
        item
        for item in SESSION_VECTORS["transcripts"]
        if item["name"] == "valid_minimal_running"
    )
    session = SESSIONS[vector["session"]]["session"]
    entry = vector["records"][0]
    from cryptography.hazmat.primitives.asymmetric import ed25519

    key = ed25519.Ed25519PublicKey.from_public_bytes(
        bytes.fromhex(session["keys"]["transcript_ed25519"])
    )
    key.verify(
        base64.b64decode(entry["signature"]),
        b"chutes-sig-v1\0sandbox-record\0" + ss.canonical(entry["record"]),
    )
    assert entry["record"]["prev_sha256"] == "0" * 64


@pytest.mark.parametrize(
    ("op", "request_id", "exec_id", "valid"),
    [
        ("begin", "begin:3f1d2c4b-5a6e-4f70-8a9b-0c1d2e3f4a5b", None, True),
        ("begin", "begin:7e6d5c4b-3a29-4180-9f7e-6d5c4b3a2918", None, False),
        ("begin", "close:3f1d2c4b-5a6e-4f70-8a9b-0c1d2e3f4a5b", None, False),
        ("close", "close:3f1d2c4b-5a6e-4f70-8a9b-0c1d2e3f4a5b", None, True),
        ("close", "self:3f1d2c4b-5a6e-4f70-8a9b-0c1d2e3f4a5b", None, True),
        ("close", "close:7e6d5c4b-3a29-4180-9f7e-6d5c4b3a2918", None, False),
        ("exec", "exec:e1", "e1", True),
        ("exec", "exec:e1", "e2", False),
        ("exec", "key:" + "a" * 64, "e1", False),
        ("file_put", "key:" + "a" * 64, None, True),
        ("file_put", "key:" + "A" * 64, None, False),
        ("file_put", "key:" + "a" * 63, None, False),
        ("file_put", "op:0b5e1a2c-3d4e-4f60-8a7b-9c0d1e2f3a4b", None, True),
        ("file_put", "op:0b5e1a2c-3d4e-1f60-8a7b-9c0d1e2f3a4b", None, False),
        ("file_put", "exec:e1", None, False),
        ("file_put", "begin:3f1d2c4b-5a6e-4f70-8a9b-0c1d2e3f4a5b", None, False),
        ("stat", "rid:" + "a" * 64, None, False),
    ],
)
def test_request_id_grammar_and_endpoint_binding(op, request_id, exec_id, valid):
    sandbox_id = "3f1d2c4b-5a6e-4f70-8a9b-0c1d2e3f4a5b"
    assert ss.request_id_valid(op, request_id, sandbox_id, exec_id=exec_id) is valid


@pytest.mark.parametrize(
    ("op", "caller", "owner", "to", "allowed"),
    [
        ("exec", "password", "password", None, True),
        ("exec", "runner", "password", None, False),
        ("exec", "service", "password", None, False),
        ("begin", "service", "runner", None, True),
        ("close", "service", "runner", None, True),
        ("close", "runner", "runner", None, True),
        ("egress_advance", "service", "runner", "closed", True),
        ("egress_advance", "service", "runner", "grading", False),
        ("file_get", "service", "password", None, False),
    ],
)
def test_caller_kind_scope(op, caller, owner, to, allowed):
    assert ss.caller_kind_allowed(op, caller, owner, to=to) is allowed


def test_field_provenance_lists_partition_the_session():
    groups = (
        set(ss.ECHOED_FIELDS),
        set(ss.CROSS_CHECKED_FIELDS),
        set(ss.READ_BACK_FIELDS),
        set(ss.GENERATED_FIELDS),
        set(ss.CONSTANT_FIELDS),
    )
    for index, group in enumerate(groups):
        for other in groups[index + 1 :]:
            assert not group & other
    assert "process.requested" in ss.ECHOED_FIELDS
    assert "process.effective" in ss.READ_BACK_FIELDS
    assert "keys.client_spki_sha256" in ss.CROSS_CHECKED_FIELDS
    constants = SESSION_VECTORS["constants"]
    assert constants["echoed_fields"] == list(ss.ECHOED_FIELDS)
    assert constants["read_back_fields"] == list(ss.READ_BACK_FIELDS)
