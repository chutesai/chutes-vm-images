"""Per-workload registration V3 flow: commitment v2, durable request, responses,
and the schema-dispatched ``register_gpu_v2`` drive."""

from __future__ import annotations

import base64
import hashlib
import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import gpu_cc_state_fakes
import httpx
import pytest
from chutes_agent import gpu_registration_v2
from chutes_agent.gpu_registration_v2 import (
    GpuRegistrationV2Error,
    build_quote_commitment,
    canonical_json_bytes,
    parse_response_v3,
    quote_commitment_report_data,
)
from chutes_agent.gpu_workload_claims import expected_guest_device_view

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def _flow_fixture() -> dict:
    return json.loads(
        (FIXTURES / "gpu_workload_registration_v3_flow.json").read_text(
            encoding="ascii"
        )
    )


def _claims_fixture() -> dict:
    return json.loads(
        (FIXTURES / "gpu_workload_launch_claims_v1.json").read_text(encoding="ascii")
    )


def _v1_registration_fixture() -> dict:
    return json.loads(
        (FIXTURES / "gpu_runtime_contracts_v1_v2.json").read_text(encoding="ascii")
    )["registration_v2"]


def _workload_config(request: dict) -> SimpleNamespace:
    commitment = request["quote_commitment"]
    return SimpleNamespace(
        launch_reservation=request["launch_reservation"],
        assigned_gpu_uuids=request["gpu_uuids"],
        reservation_sha256=commitment["reservation_sha256"],
        gpu_reservation_claims=commitment["claims"],
    )


def test_commitment_builder_v2_reproduces_the_fixture_commitment():
    fixture_commitment = _claims_fixture()["quote_commitment_v2"]
    built = build_quote_commitment(
        2,
        reservation_sha256=fixture_commitment["reservation_sha256"],
        release_target_sha256=fixture_commitment["release_target_sha256"],
        launch_nonce=fixture_commitment["launch_nonce"],
        attested_spki_sha256=fixture_commitment["attested_spki_sha256"],
        claims=fixture_commitment["claims"],
    )
    assert built == fixture_commitment
    assert built == _flow_fixture()["request"]["quote_commitment"]
    # report_data = canonical_sha256(commitment) binds the exact commitment.
    assert quote_commitment_report_data(built) == (
        hashlib.sha256(canonical_json_bytes(built)).hexdigest()
    )


def test_commitment_builder_v1_reproduces_the_v1_fixture_commitment():
    v1_commitment = _v1_registration_fixture()["request"]["quote_commitment"]
    built = build_quote_commitment(
        1,
        reservation_sha256=v1_commitment["reservation_sha256"],
        release_target_sha256=v1_commitment["release_target_sha256"],
        launch_nonce=v1_commitment["launch_nonce"],
        attested_spki_sha256=v1_commitment["attested_spki_sha256"],
        claims=v1_commitment["claims"],
    )
    assert built == v1_commitment


@pytest.mark.parametrize("version", [4, "2", True, None])
def test_commitment_builder_rejects_unknown_versions(version):
    fixture_commitment = _claims_fixture()["quote_commitment_v2"]
    with pytest.raises(GpuRegistrationV2Error, match="version is unsupported"):
        build_quote_commitment(
            version,
            reservation_sha256=fixture_commitment["reservation_sha256"],
            release_target_sha256=fixture_commitment["release_target_sha256"],
            launch_nonce=fixture_commitment["launch_nonce"],
            attested_spki_sha256=fixture_commitment["attested_spki_sha256"],
            claims=fixture_commitment["claims"],
        )


def test_commitment_builder_requires_complete_identity():
    fixture_commitment = _claims_fixture()["quote_commitment_v2"]
    with pytest.raises(GpuRegistrationV2Error, match="identity is incomplete"):
        build_quote_commitment(
            2,
            reservation_sha256=fixture_commitment["reservation_sha256"],
            release_target_sha256=None,
            launch_nonce=fixture_commitment["launch_nonce"],
            attested_spki_sha256=fixture_commitment["attested_spki_sha256"],
            claims=fixture_commitment["claims"],
        )
    with pytest.raises(GpuRegistrationV2Error, match="claims must be an object"):
        build_quote_commitment(
            2,
            reservation_sha256=fixture_commitment["reservation_sha256"],
            release_target_sha256=fixture_commitment["release_target_sha256"],
            launch_nonce=fixture_commitment["launch_nonce"],
            attested_spki_sha256=fixture_commitment["attested_spki_sha256"],
            claims=None,
        )


def test_commitment_builder_versions_never_cross_bind_claims():
    workload_commitment = _claims_fixture()["quote_commitment_v2"]
    v1_commitment = _v1_registration_fixture()["request"]["quote_commitment"]

    # A version-1 commitment can never carry per-workload claims.
    with pytest.raises(
        GpuRegistrationV2Error, match="claims schema differs from its version"
    ):
        build_quote_commitment(
            1,
            reservation_sha256=workload_commitment["reservation_sha256"],
            release_target_sha256=workload_commitment["release_target_sha256"],
            launch_nonce=workload_commitment["launch_nonce"],
            attested_spki_sha256=workload_commitment["attested_spki_sha256"],
            claims=workload_commitment["claims"],
        )
    # A version-2 commitment can never carry V1 claims.
    with pytest.raises(
        GpuRegistrationV2Error, match="claims schema differs from its version"
    ):
        build_quote_commitment(
            2,
            reservation_sha256=v1_commitment["reservation_sha256"],
            release_target_sha256=v1_commitment["release_target_sha256"],
            launch_nonce=v1_commitment["launch_nonce"],
            attested_spki_sha256=v1_commitment["attested_spki_sha256"],
            claims=v1_commitment["claims"],
        )


def test_commitment_builder_v2_preserves_release_target_and_digest_cross_checks():
    fixture_commitment = _claims_fixture()["quote_commitment_v2"]
    with pytest.raises(
        GpuRegistrationV2Error, match="differs from its workload claims"
    ):
        build_quote_commitment(
            2,
            reservation_sha256=fixture_commitment["reservation_sha256"],
            release_target_sha256="1" * 64,
            launch_nonce=fixture_commitment["launch_nonce"],
            attested_spki_sha256=fixture_commitment["attested_spki_sha256"],
            claims=fixture_commitment["claims"],
        )
    with pytest.raises(
        GpuRegistrationV2Error, match="reservation digest is not the canonical claims"
    ):
        build_quote_commitment(
            2,
            reservation_sha256="0" * 64,
            release_target_sha256=fixture_commitment["release_target_sha256"],
            launch_nonce=fixture_commitment["launch_nonce"],
            attested_spki_sha256=fixture_commitment["attested_spki_sha256"],
            claims=fixture_commitment["claims"],
        )


def test_registration_v3_flow_fixture_is_consumed_exactly():
    bundle = _flow_fixture()
    nonce_request = bundle["nonce_request"]
    request = bundle["request"]
    commitment = request["quote_commitment"]
    claims = commitment["claims"]

    expected_client_request_id = gpu_registration_v2.registration_client_request_id(
        claims["lease_id"],
        nonce_request["server_id"],
        commitment["attested_spki_sha256"],
        nonce_request["request_generation"],
    )
    assert nonce_request["client_request_id"] == expected_client_request_id
    assert nonce_request["claims_sha256"] == commitment["reservation_sha256"]

    issued = gpu_registration_v2._parse_nonce(
        bundle["nonce_issued"],
        expected_client_request_id,
        nonce_request["request_generation"],
    )
    claimed = gpu_registration_v2._parse_nonce(
        bundle["nonce_claimed"],
        expected_client_request_id,
        nonce_request["request_generation"],
    )
    assert issued["nonce_id"] == request["nonce_id"]
    assert claimed.get("claimed_attempt_id") == "workload-registration-attempt-1"

    config = _workload_config(request)
    assert (
        gpu_registration_v2._validate_saved_workload_request(
            config,
            request["server_id"],
            issued,
            request,
        )
        == request
    )
    for name in ("processing_response", "completed_response", "failed_response"):
        assert parse_response_v3(bundle[name]) == bundle[name]

    completed = bundle["completed_response"]
    assert completed["lease_id"] == claims["lease_id"]
    assert completed["lease_generation"] == claims["lease_generation"]
    assert completed["isolation_unit_ids"] == claims["isolation_unit_ids"]
    assert completed["management_mode"] == "platform"


def test_v1_commitment_can_never_authorize_a_per_workload_registration():
    bundle = _flow_fixture()
    request = bundle["request"]
    config = _workload_config(request)
    nonce = gpu_registration_v2._parse_nonce(
        bundle["nonce_issued"],
        bundle["nonce_request"]["client_request_id"],
        bundle["nonce_request"]["request_generation"],
    )

    crossed = deepcopy(request)
    crossed["quote_commitment"] = deepcopy(
        _v1_registration_fixture()["request"]["quote_commitment"]
    )
    with pytest.raises(GpuRegistrationV2Error, match="non-canonical"):
        gpu_registration_v2._validate_saved_workload_request(
            config, request["server_id"], nonce, crossed
        )

    downgraded = deepcopy(request)
    downgraded["quote_commitment"] = {
        **deepcopy(request["quote_commitment"]),
        "version": 1,
    }
    with pytest.raises(GpuRegistrationV2Error, match="non-canonical"):
        gpu_registration_v2._validate_saved_workload_request(
            config, request["server_id"], nonce, downgraded
        )

    # Symmetrically, the V1 durable-request check rejects the v2-committed
    # per-workload request.
    with pytest.raises(GpuRegistrationV2Error, match="non-canonical"):
        gpu_registration_v2._validate_saved_request(
            config, request["server_id"], nonce, request
        )


def test_registration_v3_and_v1_registration_v2_responses_never_cross_parse():
    bundle = _flow_fixture()
    v1_registration = _v1_registration_fixture()

    with pytest.raises(GpuRegistrationV2Error, match="non-canonical GPU V3 response"):
        parse_response_v3(v1_registration["completed_response"])
    with pytest.raises(GpuRegistrationV2Error, match="non-canonical GPU V2 response"):
        gpu_registration_v2.parse_response(bundle["completed_response"])
    with pytest.raises(GpuRegistrationV2Error, match="non-canonical GPU V3 response"):
        parse_response_v3({**bundle["completed_response"], "version": 4})
    with pytest.raises(GpuRegistrationV2Error, match="non-canonical GPU V3 response"):
        parse_response_v3({**bundle["completed_response"], "version": "3"})


@pytest.mark.parametrize(
    ("key", "mutation", "match"),
    [
        # A completed response carrying group lineage is rejected outright.
        (
            "completed_response",
            lambda doc: doc.update(allocation_group_id="fixture-group"),
            "invalid V3 completed response",
        ),
        (
            "completed_response",
            lambda doc: doc.update(allocation_group_generation=4),
            "invalid V3 completed response",
        ),
        (
            "completed_response",
            lambda doc: doc.update(reservation_id="reservation-1"),
            "invalid V3 completed response",
        ),
        (
            "completed_response",
            lambda doc: doc.pop("lease_id"),
            "invalid V3 completed response",
        ),
        (
            "completed_response",
            lambda doc: doc.update(management_mode="miner"),
            "invalid V3 completed response",
        ),
        (
            "completed_response",
            lambda doc: doc.update(
                isolation_unit_ids=list(reversed(doc["isolation_unit_ids"]))
            ),
            "invalid V3 completed response",
        ),
        (
            "completed_response",
            lambda doc: doc.update(lease_generation=True),
            "invalid V3 completed response",
        ),
        (
            "failed_response",
            lambda doc: doc.update(failure_code="gpu_legacy_hotplug_failed"),
            "invalid V3 failed response",
        ),
        (
            "failed_response",
            lambda doc: doc.update(failure_code="gpu_legacy_hotplug_custody_mismatch"),
            "invalid V3 failed response",
        ),
        (
            "processing_response",
            lambda doc: doc.pop("retry_after_seconds"),
            "invalid V3 processing response",
        ),
        (
            "processing_response",
            lambda doc: doc.update(retry_after_seconds=0),
            "invalid V3 processing response",
        ),
        (
            "processing_response",
            lambda doc: doc.update(state="pending"),
            "unknown GPU registration state",
        ),
    ],
)
def test_registration_v3_response_negatives_fail_closed(key, mutation, match):
    document = deepcopy(_flow_fixture()[key])
    mutation(document)
    with pytest.raises(GpuRegistrationV2Error, match=match):
        parse_response_v3(document)


def test_registration_v3_completed_authority_must_not_be_expired():
    document = deepcopy(_flow_fixture()["completed_response"])
    document["runtime_session_expires_at"] = document["verified_at"]
    with pytest.raises(GpuRegistrationV2Error, match="expired completed registration"):
        parse_response_v3(document)


def test_v3_reboot_after_completed_lost_response_recovers_the_lease_attempt():
    """V3 reboot/lost-response recovery: the reboot-stable nonce identity rediscovers the same
    durable attempt, whose pre-reboot request replays canonically, and the recovered completed
    response carries the exact ``lease_id``/``lease_generation`` lineage.
    """

    bundle = _flow_fixture()
    request = bundle["request"]
    commitment = request["quote_commitment"]
    claims = commitment["claims"]
    config = _workload_config(request)

    # Reboot discards memory; the deterministic client_request_id is the
    # only identity needed to rediscover the durable attempt.
    recovered_client_request_id = gpu_registration_v2.registration_client_request_id(
        claims["lease_id"],
        request["server_id"],
        commitment["attested_spki_sha256"],
        1,
    )
    assert recovered_client_request_id == bundle["nonce_request"]["client_request_id"]

    # The recovery nonce re-post is byte-identical to the committed
    # pre-reboot one: no second nonce identity is ever minted.
    recovery_nonce_request = {
        "schema": gpu_registration_v2.NONCE_SCHEMA,
        "version": gpu_registration_v2.VERSION,
        "client_request_id": recovered_client_request_id,
        "request_generation": 1,
        "launch_reservation": config.launch_reservation,
        "claims_sha256": config.reservation_sha256,
        "server_id": request["server_id"],
    }
    assert canonical_json_bytes(recovery_nonce_request) == canonical_json_bytes(
        bundle["nonce_request"]
    )

    # The validator answers with the claimed nonce: the same attempt is
    # discovered, bound to the exact nonce the durable request already
    # carries, and the persisted quote/evidence replay as-is.
    claimed = gpu_registration_v2._parse_nonce(
        bundle["nonce_claimed"],
        recovered_client_request_id,
        1,
    )
    assert claimed["claimed_attempt_id"] == bundle["completed_response"]["attempt_id"]
    assert claimed["reservation_id"] == claims["lease_id"]
    assert claimed["nonce_id"] == request["nonce_id"]
    assert claimed["nonce"] == request["nonce"]
    assert (
        gpu_registration_v2._validate_saved_workload_request(
            config,
            request["server_id"],
            claimed,
            request,
        )
        == request
    )

    # Polling the discovered attempt recovers the lost completed response
    # with the exact lease lineage bound.
    completed = parse_response_v3(bundle["completed_response"])
    assert completed["attempt_id"] == claimed["claimed_attempt_id"]
    assert completed["status_url"] == claimed["status_url"]
    assert completed["lease_id"] == claims["lease_id"]
    assert completed["lease_generation"] == claims["lease_generation"]
    assert completed["isolation_unit_ids"] == claims["isolation_unit_ids"]
    assert completed["server_id"] == claims["server_id"]
    assert completed["process_incarnation"] == claims["process_incarnation"]
    assert completed["claims_sha256"] == config.reservation_sha256
    assert completed["gpu_uuids"] == config.assigned_gpu_uuids


def test_v3_boot_generation_bump_forces_a_new_nonce_generation():
    """A host-boot-generation bump never replays the pre-reboot attempt: the bumped claims change
    the canonical claims digest, so neither the pre-reboot nonce, request nor commitment passes for
    the bumped lineage.
    """

    bundle = _flow_fixture()
    request = bundle["request"]
    commitment = request["quote_commitment"]
    claims = commitment["claims"]

    bumped_claims = deepcopy(claims)
    bumped_claims["host_boot_generation"] = claims["host_boot_generation"] + 1
    bumped_sha256 = hashlib.sha256(canonical_json_bytes(bumped_claims)).hexdigest()
    assert bumped_sha256 != commitment["reservation_sha256"]

    # The bumped lineage's generation-1 nonce request differs from the committed pre-reboot bytes.
    bumped_nonce_request = {**bundle["nonce_request"], "claims_sha256": bumped_sha256}
    assert canonical_json_bytes(bumped_nonce_request) != canonical_json_bytes(
        bundle["nonce_request"]
    )

    # The successor generation mints a new nonce identity, under which the pre-reboot attempt is
    # never rediscovered.
    next_client_request_id = gpu_registration_v2.registration_client_request_id(
        claims["lease_id"],
        request["server_id"],
        commitment["attested_spki_sha256"],
        2,
    )
    assert next_client_request_id != bundle["nonce_request"]["client_request_id"]
    with pytest.raises(GpuRegistrationV2Error, match="non-canonical GPU V2 nonce"):
        gpu_registration_v2._parse_nonce(
            bundle["nonce_claimed"],
            next_client_request_id,
            2,
        )

    # The durable pre-reboot request is refused under the bumped lineage:
    # the persisted quote/evidence can never cross a boot bump.
    bumped_config = SimpleNamespace(
        launch_reservation=request["launch_reservation"],
        assigned_gpu_uuids=request["gpu_uuids"],
        reservation_sha256=bumped_sha256,
        gpu_reservation_claims=bumped_claims,
    )
    with pytest.raises(GpuRegistrationV2Error, match="non-canonical"):
        gpu_registration_v2._validate_saved_workload_request(
            bumped_config,
            request["server_id"],
            bundle["nonce_claimed"],
            request,
        )

    # A successor commitment must re-bind the bumped claims digest; the
    # pre-reboot digest fails the canonical cross-check.
    with pytest.raises(
        GpuRegistrationV2Error,
        match="reservation digest is not the canonical claims",
    ):
        build_quote_commitment(
            2,
            reservation_sha256=commitment["reservation_sha256"],
            release_target_sha256=commitment["release_target_sha256"],
            launch_nonce=commitment["launch_nonce"],
            attested_spki_sha256=commitment["attested_spki_sha256"],
            claims=bumped_claims,
        )
    rebound = build_quote_commitment(
        2,
        reservation_sha256=bumped_sha256,
        release_target_sha256=commitment["release_target_sha256"],
        launch_nonce=commitment["launch_nonce"],
        attested_spki_sha256=commitment["attested_spki_sha256"],
        claims=bumped_claims,
    )
    assert rebound["reservation_sha256"] == bumped_sha256

    # The pre-reboot completed response stays bound to the pre-reboot
    # claims digest: it can never satisfy the bumped lineage.
    completed = parse_response_v3(bundle["completed_response"])
    assert completed["claims_sha256"] == commitment["reservation_sha256"]
    assert completed["claims_sha256"] != bumped_sha256


# --- schema-dispatched register_gpu_v2 drive (per-workload flow) ---------------------


def _driver_config(tmp_path) -> SimpleNamespace:
    """A per-workload guest configuration mirroring the committed fixture."""

    bundle = _flow_fixture()
    request = bundle["request"]
    commitment = request["quote_commitment"]
    claims = commitment["claims"]
    return SimpleNamespace(
        api_url="https://validator.example",
        cert_path="/run/chutes/cert.pem",
        key_path="/run/chutes/key.pem",
        send_client_cert_header=False,
        gpu_registration_attempt_path=str(tmp_path / "registration-attempt.json"),
        gpu_reservation_claims=claims,
        reservation_sha256=commitment["reservation_sha256"],
        release_target_sha256=commitment["release_target_sha256"],
        launch_nonce=commitment["launch_nonce"],
        assigned_gpu_uuids=list(request["gpu_uuids"]),
        assigned_gpu_identifiers=list(claims["gpu_identifiers"]),
        launch_reservation=request["launch_reservation"],
        external_host=None,
        external_ports=None,
        tee_endpoints=None,
    )


def _fixture_spki_sha256() -> str:
    return _flow_fixture()["request"]["quote_commitment"]["attested_spki_sha256"]


def _workload_nonce(generation: int, attempt_id: str | None = None) -> dict[str, Any]:
    """A lease-family nonce for a non-fixture request generation."""

    bundle = _flow_fixture()
    request = bundle["request"]
    lease_id = request["quote_commitment"]["claims"]["lease_id"]
    client_request_id = gpu_registration_v2.registration_client_request_id(
        lease_id,
        request["server_id"],
        _fixture_spki_sha256(),
        generation,
    )
    document: dict[str, Any] = {
        "schema": "chutes.gpu-registration-nonce.v2",
        "version": 2,
        "client_request_id": client_request_id,
        "request_generation": generation,
        "nonce_id": f"workload-registration-nonce-{generation}",
        "reservation_id": lease_id,
        "nonce": f"{generation:064x}",
        "expires_at": "2026-08-24T12:25:00Z",
    }
    if attempt_id is not None:
        document["claimed_attempt_id"] = attempt_id
        document["status_url"] = f"/servers/gpu/registration/attempts/{attempt_id}"
    return document


class _DriverResponse:
    def __init__(
        self,
        status_code: int,
        document: dict[str, Any],
        *,
        headers: dict[str, str] | None = None,
    ):
        self.status_code = status_code
        self._document = document
        self.headers = headers or {}

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise AssertionError(f"unexpected HTTP {self.status_code}")

    def json(self) -> dict[str, Any]:
        return self._document


def _install_driver_client(
    monkeypatch,
    post: Callable[[str, dict[str, Any]], Any],
    get: Callable[[str], Any],
    *,
    quote: bytes | None = None,
) -> list[tuple[str, str]]:
    """Install the mocked validator client and evidence seams.

    ``quote=None`` forbids evidence generation (recovery drives must replay
    the durable request); otherwise the mocked TDX provider returns ``quote``
    and every ``get_quote`` call is captured as ``(nonce, cert_path)``.
    """

    bundle = _flow_fixture()
    request = bundle["request"]
    quote_calls: list[tuple[str, str]] = []
    # Every drive reads the guest CC state (the rtxpro6000 lease is ``none``).
    gpu_cc_state_fakes.install(monkeypatch)

    class Client:
        def __init__(self, **_kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def post(self, path, json, headers):
            assert headers == {}
            return post(path, json)

        async def get(self, path, headers):
            assert headers == {}
            return get(path)

    class QuoteProvider:
        async def get_quote(self, nonce: str, cert_path: str) -> bytes:
            quote_calls.append((nonce, cert_path))
            assert quote is not None
            return quote

    monkeypatch.setattr(gpu_registration_v2.httpx, "AsyncClient", Client)
    monkeypatch.setattr(
        gpu_registration_v2,
        "compute_cert_pubkey_hash",
        lambda _path: _fixture_spki_sha256(),
    )
    monkeypatch.setattr("chutes_agent.registration._build_verify", lambda _config: True)
    if quote is None:
        monkeypatch.setattr(
            gpu_registration_v2,
            "get_quote_provider",
            lambda _tee: pytest.fail("recovery drive regenerated a quote"),
        )
    else:
        monkeypatch.setattr(
            gpu_registration_v2,
            "get_quote_provider",
            lambda tee: QuoteProvider() if tee == "tdx" else pytest.fail(tee),
        )
        monkeypatch.setattr(
            "chutes_agent.registration._actual_gpu_uuids",
            lambda: list(request["gpu_uuids"]),
        )
        claims = request["quote_commitment"]["claims"]
        expected_view = expected_guest_device_view(claims)
        monkeypatch.setattr(
            "chutes_agent.registration._actual_gpu_inventory",
            lambda: [
                (item["guest_pci_slot"], item["gpu_uuid"]) for item in expected_view
            ],
        )

        async def gpu_evidence(server_id, quote_nonce, gpu_uuids):
            assert server_id == request["server_id"]
            assert gpu_uuids == request["gpu_uuids"]
            return deepcopy(request["gpu_evidence"])

        monkeypatch.setattr("chutes_agent.registration._gpu_evidence", gpu_evidence)
        monkeypatch.setattr(
            gpu_registration_v2,
            "_sign",
            lambda _config, _unsigned: request["td_signature"],
        )
    monkeypatch.setattr(gpu_registration_v2.asyncio, "sleep", _driver_noop)
    return quote_calls


async def _driver_noop(_delay: float) -> None:
    return None


def _persisted_state(config: SimpleNamespace) -> dict[str, Any]:
    with open(config.gpu_registration_attempt_path, encoding="ascii") as handle:
        return json.load(handle)


@pytest.mark.asyncio
async def test_workload_drive_completes_with_v2_commitment_and_v3_responses(
    tmp_path,
    monkeypatch,
):
    """Full drive: nonce -> attempt -> completed, byte-identical to the committed fixture flow (the
    exact version-2 commitment; the quote binds ``report_data = canonical_sha256(commitment)``
    mixed with the nonce).
    """

    bundle = _flow_fixture()
    request = bundle["request"]
    config = _driver_config(tmp_path)
    nonce_posts: list[dict[str, Any]] = []
    attempt_posts: list[dict[str, Any]] = []

    def post(path: str, document: dict[str, Any]) -> _DriverResponse:
        if path == "/servers/gpu/registration/nonces":
            nonce_posts.append(deepcopy(document))
            return _DriverResponse(200, bundle["nonce_issued"])
        assert path == "/servers/gpu/registration/attempts"
        attempt_posts.append(deepcopy(document))
        return _DriverResponse(202, bundle["processing_response"])

    def get(path: str) -> _DriverResponse:
        assert path == bundle["completed_response"]["status_url"]
        return _DriverResponse(200, bundle["completed_response"])

    quote_calls = _install_driver_client(
        monkeypatch,
        post,
        get,
        quote=base64.b64decode(request["quote"]),
    )
    result = await gpu_registration_v2.register_gpu_v2(config, request["server_id"])

    assert result == bundle["completed_response"]
    assert nonce_posts == [bundle["nonce_request"]]
    assert attempt_posts == [request]
    assert attempt_posts[0]["quote_commitment"]["version"] == 2
    # The registration slot is the tag-table derivation over the commitment digest.
    from chutes_guest_common.report_data_tags import report_data_nonce

    expected_quote_nonce = report_data_nonce(
        "registration",
        bundle["nonce_issued"]["nonce"],
        quote_commitment_report_data(request["quote_commitment"]),
    )
    assert quote_calls == [(expected_quote_nonce, config.cert_path)]
    assert config.launch_reservation is None
    persisted = _persisted_state(config)
    assert persisted["version"] == 4
    assert persisted["operation"] == "initial"
    assert persisted["reservation_id"] == (
        request["quote_commitment"]["claims"]["lease_id"]
    )
    assert persisted["attempt_id"] == bundle["completed_response"]["attempt_id"]


@pytest.mark.asyncio
async def test_workload_drive_rejects_positionally_swapped_guest_inventory(
    tmp_path,
    monkeypatch,
):
    """The registration-time gate is positional: both assigned UUIDs visible at each other's guest
    slots fail the drive closed before any evidence or attempt is sent.
    """

    bundle = _flow_fixture()
    request = bundle["request"]
    config = _driver_config(tmp_path)

    def post(path: str, document: dict[str, Any]) -> _DriverResponse:
        if path == "/servers/gpu/registration/nonces":
            return _DriverResponse(200, bundle["nonce_issued"])
        raise AssertionError("a swapped inventory must never reach the attempt POST")

    def get(path: str) -> _DriverResponse:
        raise AssertionError("no status polling for a rejected inventory")

    _install_driver_client(
        monkeypatch,
        post,
        get,
        quote=base64.b64decode(request["quote"]),
    )
    view = expected_guest_device_view(request["quote_commitment"]["claims"])
    swapped = [
        (view[0]["guest_pci_slot"], view[1]["gpu_uuid"]),
        (view[1]["guest_pci_slot"], view[0]["gpu_uuid"]),
    ]
    monkeypatch.setattr(
        "chutes_agent.registration._actual_gpu_inventory", lambda: swapped
    )
    with pytest.raises(
        GpuRegistrationV2Error, match="guest-slot/UUID inventory differs"
    ):
        await gpu_registration_v2.register_gpu_v2(config, request["server_id"])


def _persist_request_ready_state(
    config: SimpleNamespace,
    request: dict[str, Any],
) -> None:
    bundle = _flow_fixture()
    state = gpu_registration_v2._new_client_state(
        config,
        bundle["request"]["server_id"],
        _fixture_spki_sha256(),
        1,
    )
    state.update(
        {
            "stage": "request_ready",
            "nonce_response": bundle["nonce_issued"],
            "request": request,
        }
    )
    gpu_registration_v2._atomic_private_json(
        config.gpu_registration_attempt_path,
        state,
    )


@pytest.mark.asyncio
async def test_workload_lost_attempt_response_replays_exact_request_and_attempt(
    tmp_path,
    monkeypatch,
):
    """Response loss replays the byte-identical durable request and attempt."""

    bundle = _flow_fixture()
    request = bundle["request"]
    config = _driver_config(tmp_path)
    _persist_request_ready_state(config, request)
    attempt_posts: list[dict[str, Any]] = []

    def post(path: str, document: dict[str, Any]) -> _DriverResponse:
        assert path == "/servers/gpu/registration/attempts"
        attempt_posts.append(deepcopy(document))
        if len(attempt_posts) == 1:
            raise httpx.ReadError(
                "response lost",
                request=httpx.Request("POST", "https://validator.example"),
            )
        return _DriverResponse(202, bundle["processing_response"])

    def get(path: str) -> _DriverResponse:
        assert path == bundle["completed_response"]["status_url"]
        return _DriverResponse(200, bundle["completed_response"])

    _install_driver_client(monkeypatch, post, get)
    with pytest.raises(httpx.ReadError):
        await gpu_registration_v2.register_gpu_v2(config, request["server_id"])
    result = await gpu_registration_v2.register_gpu_v2(config, request["server_id"])

    assert result == bundle["completed_response"]
    assert attempt_posts == [request, request]
    persisted = _persisted_state(config)
    assert persisted["request"] == request
    assert persisted["attempt_id"] == bundle["completed_response"]["attempt_id"]


@pytest.mark.asyncio
async def test_workload_reboot_recovery_discovers_the_lease_attempt_without_evidence(
    tmp_path,
    monkeypatch,
):
    """Reboot recovery: the claimed nonce rediscovers the same durable attempt."""

    bundle = _flow_fixture()
    config = _driver_config(tmp_path)
    posts = 0
    gets = 0

    def post(path: str, document: dict[str, Any]) -> _DriverResponse:
        nonlocal posts
        posts += 1
        assert path == "/servers/gpu/registration/nonces"
        assert document == bundle["nonce_request"]
        return _DriverResponse(200, bundle["nonce_claimed"])

    def get(path: str) -> _DriverResponse:
        nonlocal gets
        gets += 1
        assert path == bundle["nonce_claimed"]["status_url"]
        return _DriverResponse(200, bundle["completed_response"])

    _install_driver_client(monkeypatch, post, get)
    result = await gpu_registration_v2.register_gpu_v2(
        config,
        bundle["request"]["server_id"],
    )

    assert result == bundle["completed_response"]
    assert result["lease_id"] == config.gpu_reservation_claims["lease_id"]
    assert result["lease_generation"] == (
        config.gpu_reservation_claims["lease_generation"]
    )
    assert (posts, gets) == (1, 1)
    persisted = _persisted_state(config)
    assert persisted["request"] is None
    assert persisted["attempt_id"] == bundle["completed_response"]["attempt_id"]


@pytest.mark.asyncio
async def test_workload_drive_rejects_a_v2_completed_response_with_group_lineage(
    tmp_path,
    monkeypatch,
):
    """A registration V2 completed response of the V1 lineage (group lineage) fails the workload drive."""

    bundle = _flow_fixture()
    config = _driver_config(tmp_path)
    attempt_id = bundle["nonce_claimed"]["claimed_attempt_id"]
    v1_completed = deepcopy(_v1_registration_fixture()["completed_response"])
    v1_completed["attempt_id"] = attempt_id
    v1_completed["status_url"] = f"/servers/gpu/registration/attempts/{attempt_id}"

    def post(path: str, _document: dict[str, Any]) -> _DriverResponse:
        assert path == "/servers/gpu/registration/nonces"
        return _DriverResponse(200, bundle["nonce_claimed"])

    def get(_path: str) -> _DriverResponse:
        return _DriverResponse(200, v1_completed)

    _install_driver_client(monkeypatch, post, get)
    with pytest.raises(GpuRegistrationV2Error, match="non-canonical GPU V3 response"):
        await gpu_registration_v2.register_gpu_v2(
            config,
            bundle["request"]["server_id"],
        )

    persisted = _persisted_state(config)
    assert persisted["stage"] == "processing"
    assert persisted["attempt_id"] == attempt_id


@pytest.mark.parametrize(
    "downgrade",
    [
        lambda request: {
            **request,
            "quote_commitment": {**request["quote_commitment"], "version": 1},
        },
        lambda request: {
            **request,
            "quote_commitment": deepcopy(
                _v1_registration_fixture()["request"]["quote_commitment"]
            ),
        },
    ],
)
@pytest.mark.asyncio
async def test_workload_drive_never_sends_a_v1_commitment(
    tmp_path,
    monkeypatch,
    downgrade,
):
    """A durable request holding a version-1 commitment is refused before send."""

    bundle = _flow_fixture()
    config = _driver_config(tmp_path)
    _persist_request_ready_state(config, downgrade(deepcopy(bundle["request"])))

    def post(_path: str, _document: dict[str, Any]) -> _DriverResponse:
        pytest.fail("a v1-committed workload request must never reach the wire")

    def get(_path: str) -> _DriverResponse:
        pytest.fail("a v1-committed workload request must never reach the wire")

    _install_driver_client(monkeypatch, post, get)
    with pytest.raises(GpuRegistrationV2Error, match="non-canonical"):
        await gpu_registration_v2.register_gpu_v2(
            config,
            bundle["request"]["server_id"],
        )


@pytest.mark.asyncio
async def test_workload_retryable_v3_failure_advances_generation_and_completes(
    tmp_path,
    monkeypatch,
):
    bundle = _flow_fixture()
    config = _driver_config(tmp_path)
    attempt_2 = "workload-registration-attempt-2"
    completed_2 = {
        **bundle["completed_response"],
        "attempt_id": attempt_2,
        "status_url": f"/servers/gpu/registration/attempts/{attempt_2}",
    }
    generations: list[int] = []

    def post(path: str, document: dict[str, Any]) -> _DriverResponse:
        assert path == "/servers/gpu/registration/nonces"
        generation = document["request_generation"]
        generations.append(generation)
        if generation == 1:
            return _DriverResponse(200, bundle["nonce_claimed"])
        return _DriverResponse(200, _workload_nonce(2, attempt_2))

    def get(path: str) -> _DriverResponse:
        if path == bundle["nonce_claimed"]["status_url"]:
            return _DriverResponse(200, bundle["failed_response"])
        assert path.endswith(f"/{attempt_2}")
        return _DriverResponse(200, completed_2)

    _install_driver_client(monkeypatch, post, get)
    result = await gpu_registration_v2.register_gpu_v2(
        config,
        bundle["request"]["server_id"],
    )

    assert result == completed_2
    assert generations == [1, 2]
    persisted = _persisted_state(config)
    assert persisted["request_generation"] == 2
    assert persisted["attempt_id"] == attempt_2


@pytest.mark.asyncio
async def test_workload_terminal_v3_failure_raises_without_advancing_generation(
    tmp_path,
    monkeypatch,
):
    bundle = _flow_fixture()
    config = _driver_config(tmp_path)
    posts = 0

    def post(path: str, _document: dict[str, Any]) -> _DriverResponse:
        nonlocal posts
        posts += 1
        assert path == "/servers/gpu/registration/nonces"
        return _DriverResponse(200, bundle["nonce_claimed"])

    def get(_path: str) -> _DriverResponse:
        return _DriverResponse(
            200,
            {
                **bundle["failed_response"],
                "failure_code": "gpu_registration_lineage_ended",
            },
        )

    _install_driver_client(monkeypatch, post, get)
    with pytest.raises(GpuRegistrationV2Error, match="terminally failed"):
        await gpu_registration_v2.register_gpu_v2(
            config,
            bundle["request"]["server_id"],
        )

    assert posts == 1
    assert _persisted_state(config)["request_generation"] == 1


@pytest.mark.asyncio
async def test_workload_drive_never_rekeys_on_a_rekey_required_410(
    tmp_path,
    monkeypatch,
):
    """Per-workload GPU guests never rekey: an exact rekey_required 410 fails closed."""

    bundle = _flow_fixture()
    config = _driver_config(tmp_path)
    paths: list[str] = []

    def post(path: str, _document: dict[str, Any]) -> _DriverResponse:
        paths.append(path)
        assert path == "/servers/gpu/registration/nonces"
        return _DriverResponse(
            410,
            {"detail": {"code": gpu_registration_v2.REKEY_REQUIRED_CODE}},
        )

    def get(_path: str) -> _DriverResponse:
        pytest.fail("a workload rekey demand must not poll an attempt")

    _install_driver_client(monkeypatch, post, get)
    with pytest.raises(GpuRegistrationV2Error, match="unknown GPU V2 nonce 410"):
        await gpu_registration_v2.register_gpu_v2(
            config,
            bundle["request"]["server_id"],
        )

    assert paths == ["/servers/gpu/registration/nonces"]
    persisted = _persisted_state(config)
    assert persisted["operation"] == "initial"
    assert persisted["stage"] == "nonce_request"
    assert persisted["request_generation"] == 1
