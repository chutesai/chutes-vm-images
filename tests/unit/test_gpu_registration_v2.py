"""Crash/replay behavior for the measured GPU Registration V2 client."""

from __future__ import annotations

import json
from types import SimpleNamespace

import gpu_cc_state_fakes
import httpx
import pytest
from chutes_agent import gpu_registration_v2


def _completed(attempt_id: str = "attempt-1") -> dict:
    return {
        "schema": "chutes.gpu-registration-response.v2",
        "version": 2,
        "attempt_id": attempt_id,
        "state": "completed",
        "status_url": f"/servers/gpu/registration/attempts/{attempt_id}",
        "server_id": "gpu-server",
        "owner_hotkey": "owner",
        "reservation_id": "reservation",
        "claims_sha256": "a" * 64,
        "allocation_group_id": "group",
        "allocation_group_generation": 2,
        "process_incarnation": "gpu-process",
        "gpu_uuids": ["GPU-00000000-0000-0000-0000-000000000001"],
        "gpu_identifiers": ["b200"],
        "management_mode": "miner",
        "measurement_version": "1.11.0",
        "measurement_name": "gpu-measurement",
        "measurement_config_fingerprint": "b" * 64,
        "trust_set_fingerprint": "c" * 64,
        "registration_id": "registration-1",
        "attestation_id": "attestation-1",
        "verified_at": "2026-07-26T12:00:00Z",
        "runtime_session": "runtime-token",
        "runtime_session_expires_at": "2026-07-26T12:30:00Z",
        "registration_replay_until": "2026-07-26T12:15:00Z",
        "status": "registered",
    }


def _config(tmp_path) -> SimpleNamespace:
    return SimpleNamespace(
        api_url="https://validator.example",
        cert_path="/run/chutes/cert.pem",
        key_path="/run/chutes/key.pem",
        send_client_cert_header=False,
        gpu_registration_attempt_path=str(tmp_path / "registration-attempt.json"),
        gpu_reservation_claims={
            "reservation_id": "reservation",
            "owner_hotkey": "owner",
            "allocation_group_id": "group",
            "allocation_group_generation": 2,
            "process_incarnation": "gpu-process",
            "gpu_uuids": ["GPU-00000000-0000-0000-0000-000000000001"],
            "gpu_identifiers": ["b200"],
            "management_mode": "miner",
        },
        reservation_sha256="a" * 64,
        assigned_gpu_uuids=["GPU-00000000-0000-0000-0000-000000000001"],
        assigned_gpu_identifiers=["b200"],
        launch_reservation="reservation." + "s" * 80,
    )


def _persist_request_ready_state(config, spki_sha256: str) -> dict:
    """Persist the durable state of a signed V1-lineage request ready to POST; return the request."""

    request = {
        "schema": "chutes.gpu-registration-request.v2",
        "version": 2,
        "nonce_id": "nonce-1",
        "nonce": "d" * 64,
        "server_id": "gpu-server",
        "quote": "quote",
        "gpu_evidence": [{"evidence": "gpu"}],
        "gpu_uuids": ["GPU-00000000-0000-0000-0000-000000000001"],
        "launch_reservation": config.launch_reservation,
        "quote_commitment": {
            "schema": "chutes.gpu-quote-commitment",
            "version": 1,
            "reservation_sha256": "a" * 64,
            "claims": config.gpu_reservation_claims,
        },
        "td_signature": "signature",
        # The signed guest CC state is required in the saved request.
        "gpu_cc_state": gpu_cc_state_fakes.compliant_document("none"),
    }
    client_request_id = gpu_registration_v2.registration_client_request_id(
        "reservation",
        "gpu-server",
        spki_sha256,
        1,
    )
    state = {
        "schema": "chutes.gpu-registration-client-state",
        "version": 3,
        "client_request_id": client_request_id,
        "request_generation": 1,
        "server_id": "gpu-server",
        "reservation_id": "reservation",
        "claims_sha256": "a" * 64,
        "stage": "request_ready",
        "nonce_response": {
            "schema": "chutes.gpu-registration-nonce.v2",
            "version": 2,
            "client_request_id": client_request_id,
            "request_generation": 1,
            "nonce_id": "nonce-1",
            "reservation_id": "reservation",
            "nonce": "d" * 64,
            "expires_at": "2026-07-26T12:05:00Z",
        },
        "request": request,
        "attempt_id": None,
        "status_url": None,
        "retry_not_before": None,
    }
    gpu_registration_v2._atomic_private_json(
        config.gpu_registration_attempt_path, state
    )
    return request


@pytest.mark.asyncio
async def test_lost_attempt_response_replays_exact_request_and_attempt(
    tmp_path, monkeypatch
):
    config = _config(tmp_path)
    spki_sha256 = "e" * 64
    request = _persist_request_ready_state(config, spki_sha256)
    posted = []
    calls = {"attempt": 0}

    class Response:
        def __init__(self, status_code, document):
            self.status_code = status_code
            self._document = document

        def raise_for_status(self):
            return None

        def json(self):
            return self._document

    class Client:
        def __init__(self, **_kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def post(self, path, json, headers):
            assert path == "/servers/gpu/registration/attempts"
            posted.append(json)
            calls["attempt"] += 1
            if calls["attempt"] == 1:
                raise httpx.ReadError(
                    "response lost",
                    request=httpx.Request("POST", "https://validator.example"),
                )
            return Response(
                202,
                {
                    "schema": "chutes.gpu-registration-response.v2",
                    "version": 2,
                    "attempt_id": "attempt-1",
                    "state": "processing",
                    "status_url": ("/servers/gpu/registration/attempts/attempt-1"),
                    "retry_after_seconds": 1,
                },
            )

        async def get(self, path, headers):
            assert path == "/servers/gpu/registration/attempts/attempt-1"
            return Response(200, _completed())

    monkeypatch.setattr(gpu_registration_v2.httpx, "AsyncClient", Client)
    reads = gpu_cc_state_fakes.install(monkeypatch)
    monkeypatch.setattr(
        gpu_registration_v2, "compute_cert_pubkey_hash", lambda _path: spki_sha256
    )
    monkeypatch.setattr("chutes_agent.registration._build_verify", lambda _config: True)
    monkeypatch.setattr(gpu_registration_v2.asyncio, "sleep", lambda _delay: _noop())

    with pytest.raises(httpx.ReadError):
        await gpu_registration_v2.register_gpu_v2(config, "gpu-server")
    # An open registration never marks the GPUs ready ...
    assert reads.ready_sets == 0
    result = await gpu_registration_v2.register_gpu_v2(config, "gpu-server")

    assert result == _completed()
    # ... the completed, validated one marks them exactly once.
    assert reads.ready_sets == 1
    assert posted == [request, request]
    persisted = json.loads(
        open(config.gpu_registration_attempt_path, encoding="ascii").read()
    )
    assert persisted["version"] == 4
    assert persisted["operation"] == "initial"
    assert persisted["attempt_id"] == "attempt-1"
    assert persisted["request"] == request


async def _noop() -> None:
    return None


@pytest.mark.asyncio
async def test_a_completed_response_outside_the_launch_lineage_never_marks_the_gpus_ready(
    tmp_path, monkeypatch
):
    """The GPUs-ready set follows the completed response's lineage
    validation, so a completed answer naming another GPU raises with no GPU marked ready.
    """

    config = _config(tmp_path)
    spki_sha256 = "e" * 64
    _persist_request_ready_state(config, spki_sha256)
    foreign = {
        **_completed(),
        "gpu_uuids": ["GPU-00000000-0000-0000-0000-000000000002"],
    }

    class Response:
        def __init__(self, status_code, document):
            self.status_code = status_code
            self._document = document

        def raise_for_status(self):
            return None

        def json(self):
            return self._document

    class Client:
        def __init__(self, **_kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def post(self, path, json, headers):
            return Response(
                202,
                {
                    "schema": "chutes.gpu-registration-response.v2",
                    "version": 2,
                    "attempt_id": "attempt-1",
                    "state": "processing",
                    "status_url": "/servers/gpu/registration/attempts/attempt-1",
                    "retry_after_seconds": 1,
                },
            )

        async def get(self, path, headers):
            return Response(200, foreign)

    monkeypatch.setattr(gpu_registration_v2.httpx, "AsyncClient", Client)
    reads = gpu_cc_state_fakes.install(monkeypatch)
    monkeypatch.setattr(
        gpu_registration_v2, "compute_cert_pubkey_hash", lambda _path: spki_sha256
    )
    monkeypatch.setattr("chutes_agent.registration._build_verify", lambda _config: True)
    monkeypatch.setattr(gpu_registration_v2.asyncio, "sleep", lambda _delay: _noop())

    with pytest.raises(
        gpu_registration_v2.GpuRegistrationV2Error,
        match="differs from exact launch lineage",
    ):
        await gpu_registration_v2.register_gpu_v2(config, "gpu-server")
    assert reads.ready_sets == 0


def test_v2_parser_rejects_a_version_1_response():
    value = _completed()
    value["version"] = 1
    with pytest.raises(gpu_registration_v2.GpuRegistrationV2Error, match="V2 response"):
        gpu_registration_v2.parse_response(value)


def test_v2_parser_rejects_numeric_version_coercion():
    value = _completed()
    value["version"] = 2.0
    with pytest.raises(gpu_registration_v2.GpuRegistrationV2Error, match="V2 response"):
        gpu_registration_v2.parse_response(value)


@pytest.mark.parametrize(
    "value",
    [
        {
            "schema": "chutes.gpu-registration-response.v2",
            "version": 2,
            "attempt_id": "attempt-1",
            "state": "processing",
            "status_url": "/servers/gpu/registration/attempts/attempt-1",
            "retry_after_seconds": 1,
            "future_processing_detail": {"phase": "verification"},
        },
        {
            "schema": "chutes.gpu-registration-response.v2",
            "version": 2,
            "attempt_id": "attempt-1",
            "state": "failed",
            "status_url": "/servers/gpu/registration/attempts/attempt-1",
            "failure_code": "gpu_registration_verification_failed",
            "failure_detail": "quote rejected",
            "future_failure_detail": ["retryable"],
        },
        {**_completed(), "future_completed_detail": {"region": "future"}},
    ],
)
def test_v2_parser_accepts_additive_fields_but_projects_known_contract(value):
    result = gpu_registration_v2.parse_response(value)

    assert all(not key.startswith("future_") for key in result)
    assert result["state"] == value["state"]


@pytest.mark.parametrize(
    ("field", "changed"),
    [
        ("runtime_session", None),
        ("runtime_session_expires_at", "not-a-timestamp"),
        ("allocation_group_generation", True),
        ("gpu_uuids", []),
    ],
)
def test_v2_parser_rejects_missing_or_malformed_known_completed_fields(field, changed):
    value = _completed()
    if changed is None:
        value.pop(field)
    else:
        value[field] = changed

    with pytest.raises(gpu_registration_v2.GpuRegistrationV2Error):
        gpu_registration_v2.parse_response(value)


@pytest.mark.parametrize(
    ("field", "changed"),
    [
        ("server_id", "other-server"),
        ("owner_hotkey", "other-owner"),
        ("reservation_id", "other-reservation"),
        ("claims_sha256", "f" * 64),
        ("allocation_group_id", "other-group"),
        ("allocation_group_generation", 3),
        ("process_incarnation", "other-process"),
        (
            "gpu_uuids",
            ["GPU-00000000-0000-0000-0000-000000000002"],
        ),
        ("gpu_identifiers", ["h100"]),
        ("management_mode", "platform"),
    ],
)
def test_completed_v2_response_requires_exact_launch_lineage(tmp_path, field, changed):
    config = _config(tmp_path)
    response = _completed()
    assert (
        gpu_registration_v2._validate_completed_lineage(
            config,
            "gpu-server",
            response,
        )
        == response
    )
    with pytest.raises(
        gpu_registration_v2.GpuRegistrationV2Error,
        match="exact launch lineage",
    ):
        gpu_registration_v2._validate_completed_lineage(
            config,
            "gpu-server",
            {**response, field: changed},
        )


def test_v2_parser_rejects_status_url_for_another_attempt():
    value = _completed()
    value["status_url"] = "/servers/gpu/registration/attempts/attempt-2"
    with pytest.raises(
        gpu_registration_v2.GpuRegistrationV2Error,
        match="V2 response",
    ):
        gpu_registration_v2.parse_response(value)


# --- The two registration read sites -----------


def _drive(monkeypatch, tmp_path, *, mode="none", states=None):
    """The per-workload drive of ``test_gpu_workload_registration_v3`` with recording seams."""

    from copy import deepcopy

    from tests.unit import test_gpu_workload_registration_v3 as drive

    bundle = drive._flow_fixture()
    request = bundle["request"]
    config = drive._driver_config(tmp_path)
    seen = SimpleNamespace(
        http=[], attempts=[], evidence=[], fabric=[], clients=0, quotes=None
    )

    def post(path, document):
        seen.http.append(("POST", path))
        if path == "/servers/gpu/registration/nonces":
            return drive._DriverResponse(200, bundle["nonce_issued"])
        seen.attempts.append(deepcopy(document))
        return drive._DriverResponse(202, bundle["processing_response"])

    def get(path):
        seen.http.append(("GET", path))
        return drive._DriverResponse(200, bundle["completed_response"])

    import base64

    seen.quotes = drive._install_driver_client(
        monkeypatch, post, get, quote=base64.b64decode(request["quote"])
    )
    reads = gpu_cc_state_fakes.install(monkeypatch, mode=mode, states=states)
    client = gpu_registration_v2.httpx.AsyncClient

    def counting_client(**kwargs):
        seen.clients += 1
        return client(**kwargs)

    monkeypatch.setattr(gpu_registration_v2.httpx, "AsyncClient", counting_client)

    async def gpu_evidence(server_id, quote_nonce, gpu_uuids):
        seen.evidence.append((server_id, quote_nonce, list(gpu_uuids)))
        return deepcopy(request["gpu_evidence"])

    async def fabric_evidence(server_id, quote_nonce, gpu_uuids, nvswitch_count):
        seen.fabric.append((server_id, quote_nonce, list(gpu_uuids), nvswitch_count))
        switches = [
            {"certificate": f"c{index}", "evidence": f"e{index}"}
            for index in range(nvswitch_count)
        ]
        return deepcopy(request["gpu_evidence"]), switches

    monkeypatch.setattr("chutes_agent.registration._gpu_evidence", gpu_evidence)
    monkeypatch.setattr(
        "chutes_agent.registration._gpu_fabric_evidence", fabric_evidence
    )
    return bundle, config, seen, reads


def _deviating(**changes):
    document = {**gpu_cc_state_fakes.compliant_document("none"), **changes}
    return gpu_cc_state_fakes.state_from_document(document)


@pytest.mark.asyncio
async def test_a_deviating_td_raises_before_any_http_request(tmp_path, monkeypatch):
    """The top-of-function read refuses before the HTTP client opens: no nonce generation is
    consumed and no evidence is collected."""

    import os

    bundle, config, seen, reads = _drive(
        monkeypatch, tmp_path, states=[_deviating(dev_tools_mode="on")]
    )
    with pytest.raises(
        gpu_registration_v2.GpuRegistrationV2Error, match="dev_tools_mode"
    ):
        await gpu_registration_v2.register_gpu_v2(
            config, bundle["request"]["server_id"]
        )
    assert seen.clients == 0 and seen.http == []
    assert seen.quotes == [] and seen.evidence == [] and seen.fabric == []
    assert not os.path.exists(config.gpu_registration_attempt_path)
    assert len(reads) == 1


@pytest.mark.asyncio
async def test_a_deviation_at_the_second_read_raises_before_the_evidence(
    tmp_path, monkeypatch
):
    """A compliant first read followed by a deviating one (the read immediately before
    the evidence collection) raises before ``_gpu_evidence`` and posts no attempt."""

    compliant = gpu_cc_state_fakes.compliant_state(
        "none", ["GPU-00000000-0000-0000-0000-000000000001"]
    )
    bundle, config, seen, reads = _drive(
        monkeypatch,
        tmp_path,
        states=[compliant, _deviating(multi_gpu_mode="protected-pcie")],
    )
    with pytest.raises(
        gpu_registration_v2.GpuRegistrationV2Error, match="multi_gpu_mode"
    ):
        await gpu_registration_v2.register_gpu_v2(
            config, bundle["request"]["server_id"]
        )
    assert seen.http == [("POST", "/servers/gpu/registration/nonces")]
    assert len(seen.quotes) == 1
    assert seen.evidence == [] and seen.attempts == []
    assert len(reads) == 2


@pytest.mark.asyncio
async def test_the_rtx_request_is_the_fixture_request_and_every_read_gets_the_claims(
    tmp_path, monkeypatch
):
    """A ``none`` (RTX) request equals the committed flow request (the compliant ``none`` document,
    no ``nvswitch_evidence``), and both read sites pass the claimed GPU UUIDs."""

    bundle, config, seen, reads = _drive(monkeypatch, tmp_path)
    request = bundle["request"]
    result = await gpu_registration_v2.register_gpu_v2(config, request["server_id"])
    assert result == bundle["completed_response"]
    assert seen.attempts == [request]
    assert "nvswitch_evidence" not in seen.attempts[0]
    assert seen.attempts[0]["gpu_cc_state"] == gpu_cc_state_fakes.compliant_document()
    assert seen.fabric == [] and len(seen.evidence) == 1
    claimed = request["quote_commitment"]["claims"]["gpu_uuids"]
    assert [read["gpu_uuids"] for read in reads] == [claimed, claimed]
    assert {read["multi_gpu_mode"] for read in reads} == {"none"}


@pytest.mark.asyncio
async def test_an_nvle_request_carries_the_nvle_posture_without_switch_evidence(
    tmp_path, monkeypatch
):
    """An ``nvle`` placement collects GPU-only evidence (the ``none`` argv),
    omits ``nvswitch_evidence`` and signs the ``nvle`` posture."""

    bundle, config, seen, reads = _drive(monkeypatch, tmp_path, mode="nvle")
    request = bundle["request"]
    await gpu_registration_v2.register_gpu_v2(config, request["server_id"])
    (sent,) = seen.attempts
    assert "nvswitch_evidence" not in sent
    assert sent["gpu_cc_state"] == gpu_cc_state_fakes.compliant_document("nvle")
    assert seen.fabric == [] and len(seen.evidence) == 1
    claimed = request["quote_commitment"]["claims"]["gpu_uuids"]
    assert [read["gpu_uuids"] for read in reads] == [claimed, claimed]
    assert {read["multi_gpu_mode"] for read in reads} == {"nvle"}


@pytest.mark.asyncio
async def test_a_protected_pcie_request_signs_both_lists_of_one_fabric_run(
    tmp_path, monkeypatch
):
    """GPUs and switches come from one fabric run under the registration quote nonce and
    are both carried in the TD-signed request, with the PPCIe posture."""

    bundle, config, seen, reads = _drive(monkeypatch, tmp_path, mode="protected-pcie")
    request = bundle["request"]
    await gpu_registration_v2.register_gpu_v2(config, request["server_id"])
    (sent,) = seen.attempts
    (fabric_run,) = seen.fabric
    assert seen.evidence == []
    ((quote_nonce, _cert),) = seen.quotes
    assert fabric_run == (
        request["server_id"],
        quote_nonce,
        request["gpu_uuids"],
        4,
    )
    assert sent["gpu_evidence"] == request["gpu_evidence"]
    assert sent["nvswitch_evidence"] == [
        {"certificate": f"c{index}", "evidence": f"e{index}"} for index in range(4)
    ]
    assert sent["gpu_cc_state"] == gpu_cc_state_fakes.compliant_document(
        "protected-pcie"
    )
    assert {read["nvswitch_count"] for read in reads} == {4}


def _saved(request_update=None, *, switch_slots=None, drop=()):
    """(config, nonce, request) for the durable workload-request check."""

    from copy import deepcopy

    from tests.unit import test_gpu_workload_registration_v3 as drive

    bundle = drive._flow_fixture()
    request = deepcopy(bundle["request"])
    claims = request["quote_commitment"]["claims"]
    if switch_slots is not None:
        claims["expected_guest_nvswitch_slots"] = switch_slots
    request.update(request_update or {})
    for key in drop:
        request.pop(key)
    config = drive._workload_config(request)
    nonce = gpu_registration_v2._parse_nonce(
        bundle["nonce_issued"],
        bundle["nonce_request"]["client_request_id"],
        bundle["nonce_request"]["request_generation"],
    )
    return config, nonce, request


SWITCH_ITEMS = [{"certificate": f"c{i}", "evidence": f"e{i}"} for i in range(4)]
SWITCH_SLOTS = [f"0000:c{i}:00.0" for i in range(1, 5)]


@pytest.mark.parametrize(
    ("update", "slots", "drop"),
    [
        ({}, None, ("gpu_cc_state",)),
        ({"gpu_cc_state": {"schema": "chutes.gpu-guest-cc-state"}}, None, ()),
        ({"gpu_cc_state": None}, None, ()),
        ({"nvswitch_evidence": SWITCH_ITEMS}, None, ()),
        ({}, SWITCH_SLOTS, ()),
        ({"nvswitch_evidence": SWITCH_ITEMS[:3]}, SWITCH_SLOTS, ()),
        ({"nvswitch_evidence": "items"}, SWITCH_SLOTS, ()),
    ],
    ids=[
        "no-cc-state",
        "partial-cc-state",
        "null-cc-state",
        "switches-on-a-none-lease",
        "ppcie-without-switches",
        "ppcie-with-three-switches",
        "ppcie-with-a-non-list",
    ],
)
def test_the_durable_workload_request_requires_its_cc_state_and_exact_switches(
    update, slots, drop
):
    """``gpu_cc_state`` is required; ``nvswitch_evidence`` exactly for a
    protected-pcie workload request (its claims carry the switch slots), with their count.
    """

    config, nonce, request = _saved(update, switch_slots=slots, drop=drop)
    with pytest.raises(
        gpu_registration_v2.GpuRegistrationV2Error, match="non-canonical"
    ):
        gpu_registration_v2._validate_saved_workload_request(
            config, request["server_id"], nonce, request
        )


def test_a_protected_pcie_durable_request_with_its_switches_is_accepted():
    config, nonce, request = _saved(
        {"nvswitch_evidence": SWITCH_ITEMS}, switch_slots=SWITCH_SLOTS
    )
    assert (
        gpu_registration_v2._validate_saved_workload_request(
            config, request["server_id"], nonce, request
        )
        == request
    )


def test_the_durable_v1_request_requires_the_cc_state_and_never_switches():
    """The V1 check's key set adds only ``gpu_cc_state`` (required)."""

    import json as _json
    from pathlib import Path

    fixture = _json.loads(
        (
            Path(__file__).resolve().parents[1]
            / "fixtures"
            / "gpu_runtime_contracts_v1_v2.json"
        ).read_text()
    )["registration_v2"]
    request = fixture["request"]
    commitment = request["quote_commitment"]
    config = SimpleNamespace(
        launch_reservation=request["launch_reservation"],
        assigned_gpu_uuids=request["gpu_uuids"],
        reservation_sha256=commitment["reservation_sha256"],
        gpu_reservation_claims=commitment["claims"],
    )
    nonce = {"nonce_id": request["nonce_id"], "nonce": request["nonce"]}
    assert (
        gpu_registration_v2._validate_saved_request(
            config, request["server_id"], nonce, request
        )
        == request
    )
    for broken in (
        {key: value for key, value in request.items() if key != "gpu_cc_state"},
        {**request, "nvswitch_evidence": SWITCH_ITEMS},
        {**request, "gpu_cc_state": {**request["gpu_cc_state"], "version": 2}},
    ):
        with pytest.raises(
            gpu_registration_v2.GpuRegistrationV2Error, match="non-canonical"
        ):
            gpu_registration_v2._validate_saved_request(
                config, request["server_id"], nonce, broken
            )
