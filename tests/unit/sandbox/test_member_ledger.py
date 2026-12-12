"""Shared VMs: the member session v1, the member ledger v1 and ``check_member_ledger``, the
co-tenant set ``cotenants_of``, trust domain ids and documents, run spec v3's boundary and the run
rule J14.

The co-tenants of a container are every other slot opened in its VM up to ``b``'s last seq
(``slot_open seq <= b.seq``, the bound with no off-by-one), predecessors and quarantined
slots included. J14 is a rule of run spec v3 only: a run spec v1 or v2 report has no J14 row.
J14 never passes on missing evidence: a stop that was not recorded or a ledger prefix that stops
too early is ``unproven``, and ``cotenants_of`` reports such a set as incomplete. A co-tenant is
a TD of the run only when a runner disposition names it. Function-based tests only.
"""

from __future__ import annotations

import copy
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
FIXTURES = REPO / "tests" / "fixtures"
for _root in (REPO / "src" / "chutes-sandbox-common", FIXTURES):
    if str(_root) not in sys.path:
        sys.path.insert(0, str(_root))

import sandbox_v4_vectors as v4  # noqa: E402
from chutes_sandbox_common import sandbox_session as ss  # noqa: E402

MEMBERS_V1 = json.loads((FIXTURES / "sandbox_member_v1.json").read_text("ascii"))
SESSIONS_V4 = json.loads((FIXTURES / "sandbox_session_v4.json").read_text("ascii"))
MEMBERS = {item["name"]: item for item in MEMBERS_V1["members"]}
INVALID_MEMBERS = {item["name"]: item for item in MEMBERS_V1["invalid_member_sessions"]}
LEDGER_MEMBERS = MEMBERS_V1["ledger_members"]
LEDGERS = {item["name"]: item for item in MEMBERS_V1["ledgers"]}
COTENANCY = {item["name"]: item for item in MEMBERS_V1["cotenancy"]}
RUNS = {item["name"]: item for item in MEMBERS_V1["runs"]["views"]}
DERIVED = {item["name"]: item for item in MEMBERS_V1["runs"]["derived"]}
NOW = datetime(2026, 10, 8, 12, tzinfo=timezone.utc)


def ledger_of(name: str) -> dict:
    item = LEDGERS[name]
    member = LEDGER_MEMBERS[item["member"]]
    return ss.check_member_ledger(
        member["session"], member["signature"], item["records"]
    )


# --- the member session -----------------------------------------------------------------------------


def test_the_member_constants_are_the_specs():
    assert ss.MEMBER_SESSION_SCHEMA_V1 == "chutes.sandbox-member-session.v1"
    assert ss.MEMBER_RECORD_SCHEMA_V1 == "chutes.sandbox-member-record.v1"
    assert (
        ss.MEMBER_SESSION_SIGNATURE_DOMAIN == b"chutes-sig-v1\0sandbox-member-session\0"
    )
    assert (
        ss.MEMBER_RECORD_SIGNATURE_DOMAIN == b"chutes-sig-v1\0sandbox-member-record\0"
    )
    assert ss.MEMBER_SIGNATURE_DOMAINS == (
        "sandbox-member-session",
        "sandbox-member-record",
    )
    assert ss.SIGNATURE_DOMAINS == ("sandbox-session", "sandbox-record")
    assert ss.SANDBOX_MEMBER_LEAF_OID.startswith("2.25.")
    assert ss.SANDBOX_MEMBER_LEAF_OID != ss.SANDBOX_SERVING_LEAF_OID
    assert len(ss.MEMBER_SESSION_KEYS_V1) == len(set(ss.MEMBER_SESSION_KEYS_V1)) == 19
    assert ss.MEMBER_RECORD_KEYS_V1 == (
        "schema",
        "member_id",
        "member_session_sha256",
        "seq",
        "prev_sha256",
        "kind",
        "mono_ns",
        "wall_time",
        "data",
    )
    constants = MEMBERS_V1["constants"]
    assert constants["member_session_keys_v1"] == list(ss.MEMBER_SESSION_KEYS_V1)
    assert constants["member_leaf_oid"] == ss.SANDBOX_MEMBER_LEAF_OID


def test_the_member_domains_follow_the_reserved_grammar():
    import importlib.util

    path = REPO / "src" / "chutes-guest-common" / "chutes_guest_common" / "report_data_tags.py"
    spec = importlib.util.spec_from_file_location("_k7_report_data_tags", path)
    tags = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tags)
    for domain in ss.MEMBER_SIGNATURE_DOMAINS:
        assert tags.signature_domain(domain) in (
            ss.MEMBER_SESSION_SIGNATURE_DOMAIN,
            ss.MEMBER_RECORD_SIGNATURE_DOMAIN,
        )


@pytest.mark.parametrize("name", sorted(MEMBERS))
def test_a_member_vector_validates_and_binds_the_quote(name):
    vector = MEMBERS[name]
    session = vector["session"]
    assert ss.validate_member_session_v1(session) is session
    keys = session["keys"]
    assert ss.verify_member_session_signature(
        session, vector["signature"], keys["issuer_cert_pem"]
    )
    # The domains keep the document types apart: a member session never verifies as a session.
    assert not ss.verify_session_signature(
        session, vector["signature"], keys["issuer_cert_pem"]
    )
    assert ss.session_sha256(session) == vector["session_sha256"]
    assert session["claim_request_sha256"] == ss.canonical_sha256(vector["claim"])
    assert set(vector["claim"]) == {
        "member_id",
        "server_id",
        "release_id",
        "measurement_name",
        "enrollment_generation",
        "trust_domain",
        "client_spki_sha256",
        "service_nonce",
        "lifetime_max_seconds",
    }
    n_hex = ss.quote_nonce(session, vector["signature"])
    assert n_hex == vector["n_hex"]
    from cryptography import x509

    issuer = x509.load_pem_x509_certificate(keys["issuer_cert_pem"].encode())
    data = ss.report_data(n_hex, ss.spki_der(issuer.public_key()))
    assert data.hex() == vector["report_data_hex"]
    assert data[32:] == hashlib.sha256(ss.spki_der(issuer.public_key())).digest()
    assert keys["issuer_spki_sha256"] == ss.spki_sha256(issuer)
    ss.verify_member_leaf(
        vector["leaf_pem"],
        keys["issuer_cert_pem"],
        member_id=session["member_id"],
        claim_request_sha256=session["claim_request_sha256"],
        now=NOW,
    )
    shape = session["shape"]
    row = ss.SHAPES_V4[(session["tee_type"], session["platform"]["machine_type"])]
    assert shape["control_memory_bytes"] + shape["egress_memory_bytes"] == (
        row["reserved_memory_bytes"]
    )
    assert shape["egress_memory_bytes"] == row["slots_max"] * ss.SLOT_EGRESS_BYTES


def test_the_member_leaf_names_its_member_only():
    vector = MEMBERS["trial_tdx"]
    session = vector["session"]
    keys = session["keys"]
    with pytest.raises(ss.SessionError, match="another member or issuer"):
        ss.verify_member_leaf(
            vector["leaf_pem"],
            keys["issuer_cert_pem"],
            member_id=MEMBERS["run_tdx"]["session"]["member_id"],
            claim_request_sha256=session["claim_request_sha256"],
            now=NOW,
        )
    with pytest.raises(ss.SessionError, match="not signed by the boot key"):
        ss.verify_member_leaf(
            vector["leaf_pem"],
            MEMBERS["run_tdx"]["session"]["keys"]["issuer_cert_pem"],
            member_id=session["member_id"],
            claim_request_sha256=session["claim_request_sha256"],
            now=NOW,
        )
    # A sandbox serving leaf is not a member leaf, and the reverse.
    shared = SESSIONS_V4["sessions"]
    leaf = next(item for item in shared if item["name"] == "shared_agent_small_tdx")
    with pytest.raises(ss.SessionError, match="lacks a required extension"):
        ss.verify_member_leaf(
            leaf["serving_cert_pem"],
            MEMBERS["trial_tdx"]["session"]["keys"]["issuer_cert_pem"],
            member_id=session["member_id"],
            claim_request_sha256=session["claim_request_sha256"],
            now=NOW,
        )
    with pytest.raises(ss.SessionError, match="lacks a required extension"):
        ss.verify_serving_leaf(
            vector["leaf_pem"],
            keys["issuer_cert_pem"],
            sandbox_id=leaf["session"]["sandbox_id"],
            start_request_sha256=leaf["session"]["start_request_sha256"],
            now=NOW,
        )


def test_a_containers_session_is_signed_by_its_members_boot_key():
    """Each container session's issuer is the member session's boot key."""
    for item in SESSIONS_V4["sessions"]:
        if item["member"] is None:
            continue
        member = MEMBERS[item["member"]]["session"]
        session = item["session"]
        assert (
            session["keys"]["issuer_spki_sha256"]
            == member["keys"]["issuer_spki_sha256"]
        )
        assert session["keys"]["issuer_cert_pem"] == member["keys"]["issuer_cert_pem"]
        boundary = session["boundary"]["member"]
        assert boundary["member_id"] == member["member_id"]
        assert boundary["member_session_sha256"] == ss.session_sha256(member)


@pytest.mark.parametrize("name", sorted(INVALID_MEMBERS))
def test_each_member_session_rule_refuses_its_mutation(name):
    vector = INVALID_MEMBERS[name]
    with pytest.raises(ss.SessionError):
        ss.validate_member_session_v1(vector["session"])
    base = MEMBERS[vector["base"]]["session"]
    assert ss.verify_member_session_signature(
        vector["session"], vector["signature"], base["keys"]["issuer_cert_pem"]
    )
    result = ss.check_member_ledger(vector["session"], vector["signature"], [])
    assert (result["state"], result["failure"]) == ("invalid", "schema")


@pytest.mark.parametrize("value", [None, [], "x", {}, {"schema": "x"}])
def test_a_malformed_member_session_is_a_session_error(value):
    with pytest.raises(ss.SessionError):
        ss.validate_member_session_v1(value)


def test_member_shape_is_refused_for_an_isolated_shape():
    with pytest.raises(ss.SessionError):
        ss.member_shape("tdx", "c3-standard-4", scratch_total_bytes=1)
    with pytest.raises(ss.SessionError):
        ss.member_shape("tdx", "n2d-standard-32", scratch_total_bytes=1)


# --- the ledger ---------------------------------------------------------------------------------------


SLOT_FIELDS = (
    "slot",
    "sandbox_id",
    "session_sha256",
    "open_seq",
    "close_seq",
    "status",
)


PREPARED_FIELDS = (
    "token",
    "slot",
    "container_image",
    "container_reference",
    "state",
    "sandbox_id",
    "prepare_seq",
    "open_seq",
    "end_seq",
)


@pytest.mark.parametrize("name", sorted(LEDGERS))
def test_each_ledger_has_its_verdict(name):
    item = LEDGERS[name]
    result = ledger_of(name)
    for key, value in item["expected"].items():
        if key == "slots":
            slots = [
                {field: slot[field] for field in SLOT_FIELDS}
                for slot in result["slots"]
            ]
            assert slots == value, name
        elif key == "prepared":
            prepared = [
                {field: entry[field] for field in PREPARED_FIELDS}
                for entry in result["prepared"]
            ]
            assert prepared == value, name
        else:
            assert result[key] == value, (name, key, result)


def test_the_corpus_covers_every_failure_and_the_specs_cases():
    failures = {item["expected"].get("failure") for item in LEDGERS.values()}
    assert failures - {None} == set(ss.LEDGER_FAILURES)
    for name in (
        "invalid_gap",
        "invalid_fork",
        "invalid_wrong_signature",
        "invalid_slot_reopened_while_live",
        "invalid_teardown_failed_index_reopened",
        "invalid_capacity_memory",
        "invalid_capacity_exclusive_cpu_shared",
        "invalid_capacity_five_small_in_one_group",
        "invalid_foreign_domain_id",
        "invalid_runner_slot_open",
        "invalid_record_after_member_close",
    ):
        assert LEDGERS[name]["expected"]["state"] == "invalid", name


# The walk's own rules (``_LedgerWalk.step``); ``clock`` is checked after them by design.
WALK_FAILURES = (
    "trust_domain",
    "slot_state",
    "capacity",
    "member_close",
    "record_after_close",
)


def _walk_state(walk) -> dict:
    return copy.deepcopy(
        {
            name: value
            for name, value in vars(walk).items()
            if name not in ("session", "row", "domain")
        }
    )


@pytest.mark.parametrize(
    "name",
    sorted(
        name
        for name, item in LEDGERS.items()
        if item["expected"].get("failure") in WALK_FAILURES
    ),
)
def test_a_record_the_walk_refuses_leaves_the_walk_as_it_was(name):
    """memberd steps its live walk before it signs a record and keeps it after a refusal, so
    ``step`` checks every rule before it changes anything: over each corpus ledger a walk rule
    refuses, the walk after the refusal equals the walk before the refused record."""
    item = LEDGERS[name]
    member = LEDGER_MEMBERS[item["member"]]
    seq = item["expected"]["seq"]
    walk = ss._LedgerWalk(member["session"])
    for entry in item["records"][:seq]:
        walk.step(entry["record"])
    before = _walk_state(walk)
    with pytest.raises(ss.BundleFailure) as refused:
        walk.step(item["records"][seq]["record"])
    assert refused.value.failure == item["expected"]["failure"], name
    assert _walk_state(walk) == before, name


def test_a_sealed_ledger_reports_its_slots_and_links():
    result = ledger_of("valid_sealed")
    records = LEDGERS["valid_sealed"]["records"]
    assert result["state"] == "sealed" and result["close"] == {
        "seq": 7,
        "reason": "released",
    }
    assert len(result["links"]) == len(records) == result["records"]
    for index, entry in enumerate(records):
        assert result["links"][index] == ss.record_link(
            entry["record"], entry["signature"]
        )
    assert result["head"] == {"seq": 7, "sha256": result["links"][7]}
    assert [(slot["slot"], slot["status"]) for slot in result["slots"]] == [
        (0, "released"),
        (1, "teardown_failed"),
        (0, "lost"),
    ]
    assert all(slot["open_seq"] < slot["close_seq"] for slot in result["slots"])


def test_a_valid_ledger_turns_invalid_under_any_record_edit():
    item = LEDGERS["valid_sealed"]
    member = LEDGER_MEMBERS[item["member"]]
    for index in range(len(item["records"])):
        records = copy.deepcopy(item["records"])
        records[index]["record"]["mono_ns"] += 1
        result = ss.check_member_ledger(member["session"], member["signature"], records)
        assert (result["state"], result["failure"], result["seq"]) == (
            "invalid",
            "signature",
            index,
        )


def test_the_ledger_refuses_another_member_sessions_records():
    item = LEDGERS["valid_open"]
    other = LEDGER_MEMBERS["tdx_trial"]
    result = ss.check_member_ledger(
        other["session"], other["signature"], item["records"]
    )
    assert (result["state"], result["failure"]) == ("invalid", "schema")
    member = LEDGER_MEMBERS[item["member"]]
    result = ss.check_member_ledger(
        member["session"], other["signature"], item["records"]
    )
    assert (result["state"], result["failure"]) == ("invalid", "signature")


def test_a_ledger_entry_is_a_record_and_its_signature():
    item = LEDGERS["valid_open"]
    member = LEDGER_MEMBERS[item["member"]]
    for records in ([item["records"][0]["record"]], [None], [{"record": {}}]):
        result = ss.check_member_ledger(member["session"], member["signature"], records)
        assert (result["state"], result["failure"]) == ("invalid", "schema")


def test_a_quarantined_slot_keeps_its_cpu_memory_and_quota_reserved():
    """A ``teardown_failed`` slot holds its CPU group until the member closes, a released one frees
    it."""
    assert ledger_of("invalid_capacity_quarantined_cpu_reused")["failure"] == "capacity"
    assert ledger_of("valid_a_released_cpu_reused")["state"] == "open"


def test_the_member_record_and_shape_facts_follow():
    """Pins, not new behaviour: member record v1's kinds are closed (v2 adds ``slot_prepare`` and
    ``slot_discard``) and none reclaims a quarantined slot (it stays held until ``member_close``; a
    reclaim is a new member record version), and ``SHAPES_V4``'s ``topology`` names the disks a VM
    is created with, ``pd1`` (one data disk) on both shared rows whatever the prediction rows
    name."""
    assert ss.MEMBER_RECORD_KINDS == (
        "member_open",
        "slot_prepare",
        "slot_open",
        "slot_close",
        "slot_discard",
        "member_close",
    )
    assert ss.SLOT_CLOSE_STATUSES == ("released", "lost", "teardown_failed")
    topologies = {key: row["topology"] for key, row in ss.SHAPES_V4.items()}
    assert topologies == {
        ("tdx", "c3-standard-4"): None,
        ("sev-snp", "n2d-standard-4"): None,
        ("tdx", "c3-standard-8"): "pd1",
        ("sev-snp", "n2d-standard-32"): "pd1",
    }


def test_the_quota_rule_refuses_slots_past_the_scratch():
    """The quotas of held slots plus the image store fit the scratch filesystem: with a
    member's scratch at its minimum the CPU bound comes first, so the rule is driven on the walk
    directly with a smaller scratch."""
    member = LEDGER_MEMBERS["tdx_trial"]["session"]
    small = copy.deepcopy(member)
    small["shape"]["scratch_total_bytes"] = small["shape"][
        "image_store_quota_bytes"
    ] + (3 * 1024**3)
    walk = ss._LedgerWalk(small)
    m = v4.ledger_member("tdx_trial")
    first = v4.slot_data(m, "a", 0, "small", "1")
    second = v4.slot_data(m, "b", 1, "small", "1")
    walk._slot_open(1, first)
    with pytest.raises(ss.BundleFailure) as failure:
        walk._slot_open(2, second)
    assert failure.value.failure == "capacity"


def test_validate_member_record_refuses_wrong_types_without_raising_anything_else():
    item = LEDGERS["valid_sealed"]
    session = LEDGER_MEMBERS[item["member"]]["session"]
    for entry in item["records"]:
        record = entry["record"]
        assert ss.validate_member_record_v1(record, member_session=session) is record
        for key in record:
            for value in (None, [], {}, 1.5, "x", -1):
                bad = {**record, key: value}
                try:
                    ss.validate_member_record_v1(bad, member_session=session)
                except ss.SessionError:
                    pass
        for key in record["data"]:
            for value in (None, [], {}, 1.5, "x", -1):
                bad = {**record, "data": {**record["data"], key: value}}
                try:
                    ss.validate_member_record_v1(bad, member_session=session)
                except ss.SessionError:
                    pass
    with pytest.raises(ss.SessionError):
        ss.validate_member_record_v1(item["records"][0]["record"], member_session={})


# --- the co-tenant set ----------------------------------------------------------------------------------


def cotenants(name: str) -> dict:
    item = COTENANCY[name]
    member = item["member"]
    ledger = ss.check_member_ledger(
        member["session"], member["signature"], member["records"]
    )
    records = [entry["record"] for entry in item["records"]]
    return ss.cotenants_of(ledger, item["session"], records)


@pytest.mark.parametrize("name", sorted(COTENANCY))
def test_each_cotenancy_case_has_its_answer(name):
    item = COTENANCY[name]
    expected = item["expected"]
    if "error" in expected:
        with pytest.raises(ss.SessionError) as refused:
            cotenants(name)
        assert str(refused.value) == expected["error"]
    else:
        assert cotenants(name) == expected
    # Every case's TD chain and ledger are themselves valid: the answer is the binding's.
    member = item["member"]
    assert ss.check_member_ledger(
        member["session"], member["signature"], member["records"]
    )["state"] in ("open", "sealed")
    result = ss.check_bundle_v4(item["session"], item["signature"], item["records"])
    assert result["state"] in ("complete", "incomplete")


def _relations(result: dict) -> dict:
    return {
        (item["role"], item["open_seq"]): (item["relation"], item["status"])
        for item in result["cotenants"]
    }


def test_a_predecessor_and_a_slot_opened_exactly_at_b_are_cotenants():
    """The bound: ``slot_open seq <= b.seq``. A (released before K opened, its slot then
    reused by K) is ``before``; B, opened at b's own seq, is ``during``; C, opened after b, is
    not a co-tenant."""
    result = cotenants("predecessor_reuse_and_a_slot_opened_at_b")
    assert result["b_source"] == "cotenancy" and result["stop_recorded"] is True
    assert result["slot"]["index"] == 0  # K reuses A's released index
    by_seq = {item["open_seq"]: item for item in result["cotenants"]}
    assert set(by_seq) == {1, 4}
    assert (
        by_seq[1]["relation"] == "before"
        and by_seq[1]["close_seq"] < result["a"]["seq"]
    )
    assert by_seq[4]["open_seq"] == result["b"]["seq"]
    assert by_seq[4]["relation"] == "during"
    member = COTENANCY["predecessor_reuse_and_a_slot_opened_at_b"]["member"]
    opens = [
        entry["record"]["seq"]
        for entry in member["records"]
        if entry["record"]["kind"] == "slot_open"
    ]
    assert result["b"]["seq"] + 1 in opens  # C exists, after b
    assert all(item["open_seq"] <= result["b"]["seq"] for item in result["cotenants"])


def test_the_bound_is_not_off_by_one():
    """The earlier text (``slot_open seq < b``) would drop the slot opened at b's seq."""
    result = cotenants("predecessor_reuse_and_a_slot_opened_at_b")
    strict = [
        item for item in result["cotenants"] if item["open_seq"] < result["b"]["seq"]
    ]
    assert len(strict) == len(result["cotenants"]) - 1


def test_a_quarantined_slot_is_a_cotenant_during_the_life():
    result = cotenants("quarantined_slot_is_during")
    assert _relations(result) == {("agent", 1): ("during", "teardown_failed")}
    assert result["cotenants"][0]["close_seq"] < result["a"]["seq"]
    assert result["cotenants_at_start"] == 0  # a quarantined slot is closed, not live


SHORT = ["stop_not_recorded", "ledger_short"]


@pytest.mark.parametrize(
    "name,source,incomplete",
    [
        (
            "no_cotenancy_falls_back_to_the_slot_close",
            "slot_close",
            ["stop_not_recorded"],
        ),
        ("no_slot_close_falls_back_to_the_export_head", "export_head", SHORT),
        ("ledger_head_null_falls_back", "slot_close", ["stop_not_recorded"]),
        ("container_not_stopped_falls_back", "slot_close", ["stop_not_recorded"]),
        ("container_not_stopped_ledger_short_of_the_slot_close", "export_head", SHORT),
        (
            "no_cotenancy_sealed_without_the_slot_close",
            "export_head",
            ["stop_not_recorded"],
        ),
    ],
)
def test_an_unrecorded_stop_falls_back(name, source, incomplete):
    """The fallback ``b`` (the TD's ``slot_close``, or the export's head) is not where the
    container stopped: the set is reported incomplete, never as the whole one, and an open
    prefix without the TD's ``slot_close`` is ``ledger_short`` too (a sealed one is whole).
    """
    result = cotenants(name)
    assert (result["b_source"], result["stop_recorded"]) == (source, False)
    assert (result["complete"], result["incomplete"]) == (False, incomplete)
    member = COTENANCY[name]["member"]
    ledger = ss.check_member_ledger(
        member["session"], member["signature"], member["records"]
    )
    assert ("ledger_short" in incomplete) == (
        source == "export_head" and ledger["state"] == "open"
    )
    if source == "slot_close":
        assert result["b"]["seq"] == result["slot"]["close_seq"]
    else:
        assert result["slot"]["close_seq"] is None and result["b"] == ledger["head"]
    # Every slot opened up to b is listed, so one opened after the stated head is too.
    expected = sorted(
        slot["open_seq"]
        for slot in ledger["slots"]
        if slot["open_seq"] <= result["b"]["seq"]
        and slot["sandbox_id"] != COTENANCY[name]["session"]["sandbox_id"]
    )
    assert [item["open_seq"] for item in result["cotenants"]] == expected
    assert expected


@pytest.mark.parametrize(
    "name",
    [
        "predecessor_reuse_and_a_slot_opened_at_b",
        "quarantined_slot_is_during",
        "run_scope_two_trials",
    ],
)
def test_a_recorded_stop_the_ledger_reaches_is_a_complete_set(name):
    result = cotenants(name)
    assert result["stop_recorded"] is True
    assert (result["complete"], result["incomplete"]) == (True, [])


def test_an_open_prefix_short_of_a_recorded_b_is_incomplete_not_refused():
    """The stop was recorded, but the view's open ledger prefix stops before it: the slots it
    shows are listed and the set is ``ledger_short``, not the whole one."""
    item = COTENANCY["ledger_short_of_the_recorded_b"]
    member = item["member"]
    ledger = ss.check_member_ledger(
        member["session"], member["signature"], member["records"]
    )
    assert ledger["state"] == "open"
    result = cotenants("ledger_short_of_the_recorded_b")
    cotenancy = next(
        entry["record"]["data"]
        for entry in item["records"]
        if entry["record"]["op"] == "cotenancy"
    )
    assert result["b"] == cotenancy["ledger_head"]
    assert result["b"]["seq"] >= ledger["records"]
    assert (result["b_source"], result["stop_recorded"]) == ("cotenancy", True)
    assert (result["complete"], result["incomplete"]) == (False, ["ledger_short"])
    assert result["cotenants"] == []  # X's slot_open is past the prefix


def test_a_sealed_ledger_short_of_a_recorded_b_is_refused():
    """Nothing follows ``member_close``: a sealed ledger that ends before the TD's recorded
    head contradicts the TD's chain, so the TD is not bound to it."""
    with pytest.raises(ss.SessionError, match="sealed member ledger ends before"):
        cotenants("refused_sealed_ledger_short_of_b")


def test_cotenant_gaps_are_the_reported_reasons():
    assert ss.COTENANT_GAPS == ("stop_not_recorded", "ledger_short")
    assert set(ss.J14_GAPS) == set(ss.COTENANT_GAPS)
    for item in COTENANCY.values():
        expected = item["expected"]
        if "error" in expected:
            continue
        assert expected["complete"] == (expected["incomplete"] == [])
        assert expected["incomplete"] == [
            gap for gap in ss.COTENANT_GAPS if gap in expected["incomplete"]
        ]


def test_a_run_domain_lists_both_trials_and_the_member_seal():
    result = cotenants("run_scope_two_trials")
    trials = {item["trial_id"] for item in result["cotenants"]}
    assert trials == {v4.TRIAL_ID}
    assert COTENANCY["run_scope_two_trials"]["session"]["trial_id"] == v4.OTHER_TRIAL_ID
    assert [item["relation"] for item in result["cotenants"]] == ["before", "during"]


def test_cotenants_of_refuses_an_invalid_ledger_or_an_isolated_session():
    item = COTENANCY["quarantined_slot_is_during"]
    records = [entry["record"] for entry in item["records"]]
    for ledger in ({"state": "invalid"}, {}, None):
        with pytest.raises(ss.SessionError):
            ss.cotenants_of(ledger, item["session"], records)
    member = item["member"]
    ledger = ss.check_member_ledger(
        member["session"], member["signature"], member["records"]
    )
    isolated = next(
        vector["session"]
        for vector in SESSIONS_V4["sessions"]
        if vector["name"] == "isolated_agent_tdx"
    )
    with pytest.raises(ss.SessionError):
        ss.cotenants_of(ledger, isolated, records)
    with pytest.raises(ss.SessionError):
        ss.cotenants_of(ledger, item["session"], [])
    with pytest.raises(ss.SessionError):
        ss.cotenants_of(
            ledger, {"schema": ss.SESSION_SCHEMA_V4, "boundary": {}}, records
        )


# --- trust domains ---------------------------------------------------------------------------------------


def test_trust_domain_id_vectors():
    vectors = MEMBERS_V1["trust_domain_ids"]
    assert bytes.fromhex(vectors["tag_hex"]) == ss.TRUST_DOMAIN_TAG
    for item in vectors["valid"]:
        assert ss.trust_domain_id(item["kind"], *item["parts"]) == item["id"]
        assert (
            hashlib.sha256(bytes.fromhex(item["preimage_hex"])).hexdigest()
            == item["id"]
        )
    for item in vectors["invalid"]:
        with pytest.raises(ss.SessionError):
            ss.trust_domain_id(item["kind"], *item["parts"])


@pytest.mark.parametrize(
    "item", MEMBERS_V1["trust_domain_documents"], ids=lambda item: item["name"]
)
def test_each_trust_domain_document_has_its_verdict(item):
    member = MEMBERS[item["member"]]["session"]
    if item["refused"]:
        with pytest.raises(ss.SessionError):
            ss.check_trust_domain_document(item["document"], member)
    else:
        assert (
            ss.check_trust_domain_document(item["document"], member) is item["document"]
        )
        assert (
            ss.check_trust_domain_document(item["document"], None) is item["document"]
        )


def test_a_document_whose_id_does_not_recompute_fails():
    """The recomputed id differs from the member session's."""
    item = next(
        doc
        for doc in MEMBERS_V1["trust_domain_documents"]
        if doc["name"] == "id_not_recomputed"
    )
    with pytest.raises(ss.SessionError, match="recomputed"):
        ss.check_trust_domain_document(item["document"], None)
    document = dict(
        item["document"], id=ss.trust_domain_id("direct", item["document"]["uuid"])
    )
    ss.check_trust_domain_document(document, MEMBERS["direct_tdx"]["session"])
    with pytest.raises(ss.SessionError, match="member session's trust domain"):
        ss.check_trust_domain_document(document, MEMBERS["run_tdx"]["session"])
    with pytest.raises(ss.SessionError, match="tee_type is the member session's"):
        ss.check_trust_domain_document(document, MEMBERS["direct_sev-snp"]["session"])


# --- run spec v3's boundary ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "boundary,agent,grading,expected",
    [
        ({"mode": "isolated"}, "terminus-2", "shared", None),
        ({"mode": "isolated"}, "oracle", "patch_transfer", None),
        (v4.shared_boundary(), "oracle", "patch_transfer", None),
        (v4.shared_boundary(scope="run"), "oracle", "patch_transfer", None),
        (v4.shared_boundary(opt_in=True), "terminus-2", "patch_transfer", None),
        (
            v4.shared_boundary(opt_in=True),
            "automationbench-api",
            "patch_transfer",
            None,
        ),
        (
            v4.shared_boundary(),
            "terminus-2",
            "patch_transfer",
            "agent_grader_needs_opt_in",
        ),
        (
            v4.shared_boundary(),
            "automationbench-api",
            "patch_transfer",
            "agent_grader_needs_opt_in",
        ),
        (
            v4.shared_boundary(scope="run", opt_in=True),
            "terminus-2",
            "patch_transfer",
            "run_scope_needs_oracle",
        ),
        (v4.shared_boundary(), "oracle", "shared", "nothing_to_share"),
        (v4.shared_boundary(opt_in=True), "terminus-2", "shared", "nothing_to_share"),
        ({"mode": "shared_vm"}, "oracle", "patch_transfer", "boundary_malformed"),
        ({"mode": "shared"}, "oracle", "patch_transfer", "boundary_malformed"),
        (
            {"mode": "isolated", "scope": "trial"},
            "oracle",
            "patch_transfer",
            "boundary_malformed",
        ),
        (
            {**v4.shared_boundary(), "agent_grader_opt_in": 1},
            "oracle",
            "patch_transfer",
            "boundary_malformed",
        ),
        (
            {**v4.shared_boundary(), "slot_class": "xlarge"},
            "oracle",
            "patch_transfer",
            "boundary_malformed",
        ),
        (
            {**v4.shared_boundary(), "scope": "job"},
            "oracle",
            "patch_transfer",
            "boundary_malformed",
        ),
        (None, "oracle", "patch_transfer", "boundary_malformed"),
    ],
)
def test_the_run_boundary_refusals(boundary, agent, grading, expected):
    assert (
        ss.run_boundary_refusal(boundary, agent=agent, grading_mode=grading) == expected
    )
    assert expected is None or expected in ss.RUN_BOUNDARY_REFUSALS


# --- J14 -----------------------------------------------------------------------------------------------


def view_of(name: str) -> dict:
    if name in RUNS:
        return copy.deepcopy(RUNS[name]["view"])
    item = DERIVED[name]
    return copy.deepcopy(
        v4.derived_view(RUNS[item["base"]]["view"], item["spec"], item["drop_members"])
    )


def j14_rows(view: dict) -> list:
    return [rule for rule in ss.crosscheck(view)["rules"] if rule["id"] == "J14"]


def test_j14_is_a_run_rule_and_j13_a_trial_rule():
    assert ss.RULES[11:14] == ("J12", "J13", "J14") and "J13" not in ss.RUN_RULES
    assert ss.RUN_RULES == ("J8", "J11", "J12", "J14")
    assert ss.RUN_SPEC_SCHEMA_V3 == "chutes.sandbox-run-spec.v3"


@pytest.mark.parametrize("name", sorted(RUNS) + sorted(DERIVED))
def test_each_run_view_has_its_j14_row(name):
    expected = (RUNS.get(name) or DERIVED[name])["expected"]["j14"]
    rows = j14_rows(view_of(name))
    assert rows == ([] if expected is None else [expected])


def test_j14_passes_fails_and_is_not_applicable():
    results = {
        name: (item["expected"]["j14"] or {}).get("result", "no row")
        for name, item in {**RUNS, **DERIVED}.items()
    }
    assert {"pass", "fail", "unproven", "no row"} == set(results.values())
    # The rule is not_applicable to a run spec of v1's or v2's shape (here v8, v2's shape), which
    # reports no J14 row at all.
    view = view_of("no_row_for_run_spec_v8")
    assert ss._Check(view).j14() == ("not_applicable", None)
    assert not ss._Check(view).j14_applies()
    view["spec"] = None
    assert j14_rows(view) == []


def test_a_model_agent_in_trial_scope_without_the_opt_in_fails_rule_1():
    row = DERIVED["fail_model_agent_trial_scope_without_opt_in"]["expected"]["j14"]
    view = view_of("fail_model_agent_trial_scope_without_opt_in")
    assert view["spec"]["agent"] == "terminus-2"
    assert view["spec"]["boundary"]["agent_grader_opt_in"] is False
    assert row["first_mismatch"]["sandbox_id"] == view["runner"]["sandbox_id"]
    view["spec"]["boundary"]["agent_grader_opt_in"] = True
    assert [rule["result"] for rule in j14_rows(view)] == ["pass"]


def test_a_cotenant_of_another_trial_fails_even_as_a_predecessor():
    view = view_of("fail_predecessor_of_another_trial")
    (member,) = view["members"].values()
    ledger = ss.check_member_ledger(
        member["session"], member["session_signature"], member["records"]
    )
    assert (ledger["state"], ledger["failure"], ledger["seq"]) == (
        "invalid",
        "trust_domain",
        1,
    )
    kinds = [entry["record"]["kind"] for entry in member["records"]]
    assert kinds[:3] == [
        "member_open",
        "slot_open",
        "slot_close",
    ]  # a released predecessor
    assert member["records"][1]["record"]["data"]["trial_id"] == v4.OTHER_TRIAL_ID
    agent = next(iter(view["sandboxes"].values()))["session"]
    assert agent["trial_id"] == v4.TRIAL_ID
    assert agent["boundary"]["member"]["ledger_head_at_start"]["seq"] == 2
    (row,) = j14_rows(view)
    assert row["result"] == "fail"
    assert row["first_mismatch"]["sandbox_id"] in view["sandboxes"]
    assert [
        rule["result"] for rule in j14_rows(view_of("fail_cotenant_of_another_run"))
    ] == ["fail"]


def test_an_unproven_j14_makes_the_run_incomplete_and_names_the_ledger():
    view = view_of("unproven_member_ledger_not_in_the_view")
    flags = ss.evidence_flags(view)
    assert flags["execution_evidence_complete"] is False
    missing = [item for item in flags["missing"] if item["what"] == "member_ledger"]
    assert {item["sandbox_id"] for item in missing} == set(view["sandboxes"])
    assert {item["reason"] for item in missing} == {"member_ledger_unavailable"}
    full = ss.evidence_flags(view_of("pass_model_agent_trial_scope_opted_in"))
    assert not [item for item in full["missing"] if item["what"] == "member_ledger"]


def test_a_ledger_short_of_b_is_unproven_not_pass():
    """A ledger prefix that stops before a TD's recorded ``b`` cannot show the co-tenants up to
    it: J14 is ``unproven`` (the run incomplete), never ``pass``."""
    view = view_of("unproven_member_ledger_short_of_b")
    (member,) = view["members"].values()
    assert len(member["records"]) == 2
    (row,) = j14_rows(view)
    assert row["result"] == "unproven"
    flags = ss.evidence_flags(view)
    assert flags["execution_evidence_complete"] is False
    assert {
        (item["sandbox_id"], item["what"], item["reason"])
        for item in flags["missing"]
        if item["what"] in ("member_ledger", "cotenancy")
    } == {
        (sandbox_id, "member_ledger", "member_ledger_short")
        for sandbox_id in view["sandboxes"]
    }


def j14_gaps(view: dict) -> set:
    return {
        (item["sandbox_id"], item["what"], item["reason"])
        for item in ss.evidence_flags(view)["missing"]
        if item["what"] in ("member_ledger", "cotenancy")
    }


def role_of(view: dict, role: str) -> str:
    (sandbox_id,) = [
        sandbox_id
        for sandbox_id, entry in view["sandboxes"].items()
        if entry["session"]["role"] == role
    ]
    return sandbox_id


@pytest.mark.parametrize(
    "name",
    [
        "unproven_container_not_stopped",
        "unproven_ledger_head_null",
        "unproven_no_cotenancy_record",
    ],
)
def test_j14_is_unproven_when_a_tds_stop_was_not_recorded(name):
    """J14 never passes on missing evidence. The agent's stop was not recorded
    (``container_stopped`` false, ``ledger_head`` null, or no ``cotenancy`` record yet), so
    its fallback set is not proven to be the whole one: J14 is ``unproven`` at the agent, the
    run incomplete, and ``missing`` names the stop."""
    view = view_of(name)
    agent = role_of(view, "agent")
    (row,) = j14_rows(view)
    assert row["result"] == "unproven"
    assert row["first_mismatch"]["sandbox_id"] == agent
    assert (agent, "cotenancy", "stop_not_recorded") in j14_gaps(view)
    assert ss.evidence_flags(view)["execution_evidence_complete"] is False
    (member,) = view["members"].values()
    ledger = ss.check_member_ledger(
        member["session"], member["session_signature"], member["records"]
    )
    entry = view["sandboxes"][agent]
    found = ss.cotenants_of(
        ledger, entry["session"], [item["record"] for item in entry["records"]]
    )
    assert found["complete"] is False and found["stop_recorded"] is False
    assert found["cotenants"]  # the grader is listed, but the set is not the whole one


def test_j14_is_unproven_on_a_prefix_short_of_the_slot_close_without_a_recorded_stop():
    """The case: the agent's kill-wait timed out (``container_stopped`` false) and the
    view's member ledger is an open prefix that ends before the agent's ``slot_close``, so the
    fallback takes the export's head. The prefix's co-tenants are all the run's, but J14 is
    ``unproven``, not ``pass``, and ``missing`` names both gaps."""
    view = view_of("unproven_not_stopped_ledger_short_of_the_slot_close")
    agent = role_of(view, "agent")
    (member,) = view["members"].values()
    kinds = [entry["record"]["kind"] for entry in member["records"]]
    assert kinds == ["member_open", "slot_open", "slot_open"]
    (row,) = j14_rows(view)
    assert row["result"] == "unproven"
    assert row["first_mismatch"]["sandbox_id"] in view["sandboxes"]
    # The grader still runs, so its own stop is not recorded either: both TDs have both gaps.
    assert j14_gaps(view) == {
        (sandbox_id, what, reason)
        for sandbox_id in view["sandboxes"]
        for what, reason in (
            ("cotenancy", "stop_not_recorded"),
            ("member_ledger", "member_ledger_short"),
        )
    }
    assert agent in view["sandboxes"]
    ledger = ss.check_member_ledger(
        member["session"], member["session_signature"], member["records"]
    )
    entry = view["sandboxes"][agent]
    found = ss.cotenants_of(
        ledger, entry["session"], [item["record"] for item in entry["records"]]
    )
    assert found["b_source"] == "export_head"
    assert found["incomplete"] == ["stop_not_recorded", "ledger_short"]


def test_j14_is_unproven_on_a_prefix_short_of_a_tds_own_slot_open():
    """A prefix that ends before the grader's own ``slot_open`` cannot bind it yet: missing
    evidence, so ``unproven`` (``member_ledger_short``), not a binding failure."""
    view = view_of("unproven_ledger_short_of_a_tds_own_slot_open")
    grader = role_of(view, "grader")
    (member,) = view["members"].values()
    start = view["sandboxes"][grader]["session"]["boundary"]["member"]
    assert len(member["records"]) == start["ledger_head_at_start"]["seq"] + 1
    (row,) = j14_rows(view)
    assert row["result"] == "unproven"
    assert (grader, "member_ledger", "member_ledger_short") in j14_gaps(view)


def test_j14_needs_a_runner_disposition_for_every_cotenant():
    """Rule 5 from signed data: a co-tenant stamped with the run's and the trial's ids that no
    runner disposition names (a released predecessor sandbox-api started, not in the view) is
    not a TD of the run. With the runner chain complete J14 fails; while it is open the runner
    may still name it, so J14 is ``unproven``."""
    view = view_of("fail_cotenant_no_runner_disposition_names")
    (member,) = view["members"].values()
    stray = member["records"][1]["record"]["data"]
    assert (stray["run_id"], stray["trial_id"]) == (v4.RUN_ID, v4.TRIAL_ID)
    assert stray["sandbox_id"] not in view["sandboxes"]
    runner = view["runner"]
    walk = ss.check_bundle_v2(
        runner["session"], runner["session_signature"], runner["records"]
    )
    assert walk["state"] == "complete" and walk["content_failures"] == []
    named = {
        entry["record"]["data"]["sandbox_id"]
        for entry in runner["records"]
        if entry["record"]["op"] in ss.DISPOSITION_KINDS
    }
    assert named == set(view["sandboxes"])
    (row,) = j14_rows(view)
    assert row["result"] == "fail"
    pending = view_of("unproven_cotenant_not_yet_disposed_of")
    runner = pending["runner"]
    walk = ss.check_bundle_v2(
        runner["session"], runner["session_signature"], runner["records"]
    )
    assert walk["state"] == "incomplete"
    assert [rule["result"] for rule in j14_rows(pending)] == ["unproven"]


@pytest.mark.parametrize(
    "name,expected",
    [
        ("fail_cotenant_bound_as_another_session", "fail"),
        ("fail_cotenant_disposed_of_in_another_trial", "fail"),
        ("pass_cotenant_unadmitted_by_the_runner", "pass"),
    ],
)
def test_j14_matches_each_cotenant_to_its_disposition(name, expected):
    """A disposition names the co-tenant's trial, and a ``sandbox_bound`` its role and session
    sha256 as the ledger's ``slot_open`` does; a sandbox the runner refused
    (``sandbox_unadmitted``) is still a TD of the run."""
    view = view_of(name)
    assert [rule["result"] for rule in j14_rows(view)] == [expected]


def test_j14_with_a_shared_spec_fails_a_td_on_a_member_of_another_run():
    view = view_of("pass_oracle_run_scope_two_trials")
    view["run_id"] = v4.OTHER_RUN_ID
    view["spec"]["run_id"] = v4.OTHER_RUN_ID
    for entry in view["sandboxes"].values():
        entry["row"]["run_id"] = v4.OTHER_RUN_ID
    rows = j14_rows(view)
    assert [rule["result"] for rule in rows] == ["fail"]


def test_j12_reads_run_spec_v3_with_v4_tds():
    for name, item in RUNS.items():
        view = view_of(name)
        (row,) = [rule for rule in ss.crosscheck(view)["rules"] if rule["id"] == "J12"]
        expected = "fail" if name == "fail_runner_td_v3" else "pass"
        assert row["result"] == expected, name
    view = view_of("pass_isolated")
    view["spec"]["schema"] = ss.RUN_SPEC_SCHEMA_V2
    (row,) = [rule for rule in ss.crosscheck(view)["rules"] if rule["id"] == "J12"]
    assert row["result"] == "fail"  # a v4 TD under run spec v2


def test_check_run_bundle_reads_v4_sandboxes():
    view = view_of("pass_model_agent_trial_scope_opted_in")
    bundle = ss.check_run_bundle(view)
    assert set(bundle["sandboxes"]) == set(view["sandboxes"])
    for result in bundle["sandboxes"].values():
        assert result["state"] == "complete"
        assert result["boundary"]["mode"] == "shared_vm"
    assert bundle["runner"]["state"] == "incomplete"


# --- a shared TD's collateral is its member's ------------------------------------

SHARED_RUNS = (
    "pass_model_agent_trial_scope_opted_in",
    "pass_oracle_run_scope_two_trials",
    "pass_cotenant_unadmitted_by_the_runner",
)
LABEL = {
    "fetched_at": "2026-10-08T12:00:01.000000Z",
    "source": "sandbox-api",
    "documents_sha256": "c" * 64,
}


def captured_view(name: str, *, member=LABEL, own=None) -> dict:
    """``name``'s run view as a producer gives it: the runner's (isolated) collateral captured,
    each member's collateral ``member`` and each shared TD's own entry ``own`` (a producer never
    has one: the TD has no quote of its own)."""
    view = view_of(name)
    view["runner"]["collateral"] = dict(LABEL)
    for entry in view["members"].values():
        entry["collateral"] = copy.deepcopy(member)
    for entry in view["sandboxes"].values():
        entry["collateral"] = copy.deepcopy(own)
    return view


def collateral_gaps(view: dict) -> set:
    return {
        (item["sandbox_id"], item["trial_id"])
        for item in ss.evidence_flags(view)["missing"]
        if (item["what"], item["reason"]) == ("collateral", "collateral_not_captured")
    }


def shared_tds(view: dict) -> set:
    """The view's shared TDs (v4 sessions in a Shared VM) with their trials."""
    return {
        (sandbox_id, entry["session"]["trial_id"])
        for sandbox_id, entry in view["sandboxes"].items()
        if entry["session"]["boundary"]["mode"] == "shared_vm"
    }


def test_shared_member_id_names_only_a_v4_shared_sessions_member():
    view = view_of("pass_model_agent_trial_scope_opted_in")
    (member_id,) = view["members"]
    for entry in view["sandboxes"].values():
        assert ss.shared_member_id(entry["session"]) == member_id
    assert ss.shared_member_id(view["runner"]["session"]) is None  # v4, isolated
    isolated = view_of("pass_isolated")
    for entry in isolated["sandboxes"].values():
        assert entry["session"]["schema"] == ss.SESSION_SCHEMA_V4
        assert ss.shared_member_id(entry["session"]) is None
    for value in (None, {}, {"schema": ss.SESSION_SCHEMA_V3}, "session"):
        assert ss.shared_member_id(value) is None


@pytest.mark.parametrize("name", SHARED_RUNS)
def test_a_shared_td_takes_its_members_collateral(name):
    """A shared TD has no quote and no collateral of its own: the completeness flags take its
    member's (``members[member_id].collateral``). With it captured no shared TD is named
    ``collateral_not_captured`` and each trial's flag is what the rest of its evidence makes it;
    before this rule every shared TD of a hosted run was named, looked up under its own sandbox
    id."""
    view = captured_view(name)
    assert shared_tds(view) and collateral_gaps(view) == set()
    trials = ss.evidence_flags(view)["trials"]
    assert all(
        flags["execution_evidence_complete"] is True for flags in trials.values()
    )
    assert (
        ss.check_run_bundle(view)["flags"]["missing"]
        == ss.evidence_flags(view)["missing"]
    )


@pytest.mark.parametrize("name", SHARED_RUNS)
def test_a_shared_td_whose_member_has_no_collateral_is_still_named(name):
    """A member whose collateral was not captured (absent, null or malformed) leaves each of its
    TDs ``collateral_not_captured`` with its trial, and that trial's evidence incomplete; it
    changes no rule's result. A TD's own entry never stands in for its member's."""
    for member in (None, {}, {"documents_sha256": "x"}):
        view = captured_view(name, member=member)
        assert collateral_gaps(view) == shared_tds(view)
        flags = ss.evidence_flags(view)
        assert flags["execution_evidence_complete"] is False
        for _sandbox_id, trial_id in shared_tds(view):
            assert flags["trials"][trial_id]["execution_evidence_complete"] is False
        assert collateral_gaps(
            captured_view(name, member=member, own=LABEL)
        ) == shared_tds(view)
    view = captured_view(name)
    for entry in view["members"].values():
        del entry["collateral"]  # a view without the optional key: not captured
    assert collateral_gaps(view) == shared_tds(view)
    assert (
        ss.crosscheck(captured_view(name, member=None))["rules"]
        == ss.crosscheck(captured_view(name))["rules"]
    )


def test_an_isolated_td_still_takes_its_own_collateral():
    """The rule changes nothing for an isolated TD or the runner: each is read by its own
    sandbox id, whatever the view's members hold."""
    view = view_of("pass_isolated")
    view["runner"]["collateral"] = dict(LABEL)
    assert {sid for sid, _trial in collateral_gaps(view)} == set(view["sandboxes"])
    for entry in view["sandboxes"].values():
        entry["collateral"] = dict(LABEL)
    assert collateral_gaps(view) == set()
    shared = captured_view("pass_model_agent_trial_scope_opted_in")
    shared["runner"]["collateral"] = None
    assert collateral_gaps(shared) == {(shared["runner"]["sandbox_id"], None)}
