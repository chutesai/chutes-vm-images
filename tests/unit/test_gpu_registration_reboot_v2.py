"""Reboot discovery for GPU Registration V2: with no local state, the reboot-stable client request
id finds the attempt the Chutes validator holds for it."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any, Callable

import gpu_cc_state_fakes
import pytest
from chutes_agent import gpu_registration_v2

_SPKI_SHA256 = "e" * 64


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


def _completed(attempt_id: str) -> dict[str, Any]:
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


def _processing(attempt_id: str) -> dict[str, Any]:
    return {
        "schema": "chutes.gpu-registration-response.v2",
        "version": 2,
        "attempt_id": attempt_id,
        "state": "processing",
        "status_url": f"/servers/gpu/registration/attempts/{attempt_id}",
        "retry_after_seconds": 1,
    }


def _failed(attempt_id: str) -> dict[str, Any]:
    return {
        "schema": "chutes.gpu-registration-response.v2",
        "version": 2,
        "attempt_id": attempt_id,
        "state": "failed",
        "status_url": f"/servers/gpu/registration/attempts/{attempt_id}",
        "failure_code": "gpu_registration_verification_failed",
        "failure_detail": "quote verification failed",
    }


def _nonce(
    generation: int,
    attempt_id: str | None = None,
) -> dict[str, Any]:
    client_request_id = gpu_registration_v2.registration_client_request_id(
        "reservation",
        "gpu-server",
        _SPKI_SHA256,
        generation,
    )
    document: dict[str, Any] = {
        "schema": "chutes.gpu-registration-nonce.v2",
        "version": 2,
        "client_request_id": client_request_id,
        "request_generation": generation,
        "nonce_id": f"nonce-{generation}",
        "reservation_id": "reservation",
        "nonce": f"{generation:064x}",
        "expires_at": "2026-07-26T12:05:00Z",
    }
    if attempt_id is not None:
        document["claimed_attempt_id"] = attempt_id
        document["status_url"] = f"/servers/gpu/registration/attempts/{attempt_id}"
    return document


class _Response:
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


def _install_client(
    monkeypatch,
    post: Callable[[str, dict[str, Any]], _Response],
    get: Callable[[str], _Response],
) -> None:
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

    monkeypatch.setattr(gpu_registration_v2.httpx, "AsyncClient", Client)
    # Every drive first reads the guest CC state (compliant ``none`` here).
    gpu_cc_state_fakes.install(monkeypatch)
    monkeypatch.setattr(
        gpu_registration_v2,
        "compute_cert_pubkey_hash",
        lambda _path: _SPKI_SHA256,
    )
    monkeypatch.setattr(
        "chutes_agent.registration._build_verify",
        lambda _config: True,
    )
    monkeypatch.setattr(
        gpu_registration_v2,
        "get_quote_provider",
        lambda _tee: pytest.fail("reboot discovery regenerated a quote"),
    )
    monkeypatch.setattr(gpu_registration_v2.asyncio, "sleep", _noop)


async def _noop(_delay: int) -> None:
    return None


@pytest.mark.asyncio
async def test_reboot_after_nonce_claim_discovers_and_polls_same_attempt(
    tmp_path,
    monkeypatch,
):
    config = _config(tmp_path)
    posts: list[dict[str, Any]] = []
    statuses = [_processing("attempt-1"), _completed("attempt-1")]

    def post(path: str, document: dict[str, Any]) -> _Response:
        assert path == "/servers/gpu/registration/nonces"
        posts.append(document)
        return _Response(200, _nonce(1, "attempt-1"))

    def get(path: str) -> _Response:
        assert path == "/servers/gpu/registration/attempts/attempt-1"
        return _Response(200, statuses.pop(0))

    _install_client(monkeypatch, post, get)
    result = await gpu_registration_v2.register_gpu_v2(config, "gpu-server")

    assert result == _completed("attempt-1")
    assert len(posts) == 1
    assert posts[0]["request_generation"] == 1
    assert posts[0]["client_request_id"] == _nonce(1)["client_request_id"]
    persisted = json.loads(
        open(config.gpu_registration_attempt_path, encoding="ascii").read()
    )
    assert persisted["attempt_id"] == "attempt-1"
    assert persisted["request"] is None


@pytest.mark.asyncio
async def test_reboot_after_completed_lost_response_recovers_without_evidence(
    tmp_path,
    monkeypatch,
):
    config = _config(tmp_path)
    posts = 0
    gets = 0

    def post(path: str, document: dict[str, Any]) -> _Response:
        nonlocal posts
        posts += 1
        assert path == "/servers/gpu/registration/nonces"
        assert document["client_request_id"] == _nonce(1)["client_request_id"]
        return _Response(200, _nonce(1, "attempt-1"))

    def get(path: str) -> _Response:
        nonlocal gets
        gets += 1
        assert path == "/servers/gpu/registration/attempts/attempt-1"
        return _Response(200, _completed("attempt-1"))

    _install_client(monkeypatch, post, get)
    result = await gpu_registration_v2.register_gpu_v2(config, "gpu-server")

    assert result == _completed("attempt-1")
    assert posts == 1
    assert gets == 1


@pytest.mark.asyncio
async def test_terminal_nonce_generation_advances_deterministically(
    tmp_path,
    monkeypatch,
):
    config = _config(tmp_path)
    generations: list[int] = []

    def post(path: str, document: dict[str, Any]) -> _Response:
        assert path == "/servers/gpu/registration/nonces"
        generation = document["request_generation"]
        generations.append(generation)
        assert document["client_request_id"] == _nonce(generation)["client_request_id"]
        if generation == 1:
            return _Response(
                409,
                {"detail": gpu_registration_v2.TERMINAL_NONCE_DETAIL},
            )
        return _Response(200, _nonce(2, "attempt-2"))

    def get(path: str) -> _Response:
        assert path == "/servers/gpu/registration/attempts/attempt-2"
        return _Response(200, _completed("attempt-2"))

    _install_client(monkeypatch, post, get)
    result = await gpu_registration_v2.register_gpu_v2(config, "gpu-server")

    assert result == _completed("attempt-2")
    assert generations == [1, 2]


@pytest.mark.asyncio
async def test_claimed_failed_attempt_advances_before_new_generation(
    tmp_path,
    monkeypatch,
):
    config = _config(tmp_path)
    generations: list[int] = []

    def post(path: str, document: dict[str, Any]) -> _Response:
        assert path == "/servers/gpu/registration/nonces"
        generation = document["request_generation"]
        generations.append(generation)
        return _Response(200, _nonce(generation, f"attempt-{generation}"))

    def get(path: str) -> _Response:
        if path.endswith("/attempt-1"):
            return _Response(200, _failed("attempt-1"))
        assert path.endswith("/attempt-2")
        return _Response(200, _completed("attempt-2"))

    _install_client(monkeypatch, post, get)
    result = await gpu_registration_v2.register_gpu_v2(config, "gpu-server")

    assert result == _completed("attempt-2")
    assert generations == [1, 2]
    persisted = json.loads(
        open(config.gpu_registration_attempt_path, encoding="ascii").read()
    )
    assert persisted["request_generation"] == 2
    assert persisted["attempt_id"] == "attempt-2"


@pytest.mark.asyncio
async def test_expired_unclaimed_nonce_discards_request_and_advances_generation(
    tmp_path,
    monkeypatch,
):
    config = _config(tmp_path)
    first_nonce = _nonce(1)
    request = {
        "schema": "chutes.gpu-registration-request.v2",
        "version": 2,
        "nonce_id": first_nonce["nonce_id"],
        "nonce": first_nonce["nonce"],
        "server_id": "gpu-server",
        "quote": "quote-generation-1",
        "gpu_evidence": [{"evidence": "generation-1"}],
        "gpu_uuids": config.assigned_gpu_uuids,
        "launch_reservation": config.launch_reservation,
        "quote_commitment": {
            "schema": "chutes.gpu-quote-commitment",
            "version": 1,
            "reservation_sha256": config.reservation_sha256,
            "claims": config.gpu_reservation_claims,
        },
        "td_signature": "signature-generation-1",
        # The durable request carries the required CC state.
        "gpu_cc_state": gpu_cc_state_fakes.compliant_document("none"),
    }
    state = gpu_registration_v2._new_client_state(
        config,
        "gpu-server",
        _SPKI_SHA256,
        1,
    )
    state.update(
        {
            "stage": "request_ready",
            "nonce_response": first_nonce,
            "request": request,
        }
    )
    gpu_registration_v2._atomic_private_json(
        config.gpu_registration_attempt_path,
        state,
    )
    posts: list[tuple[str, dict[str, Any]]] = []

    def post(path: str, document: dict[str, Any]) -> _Response:
        posts.append((path, document))
        if path == "/servers/gpu/registration/attempts":
            assert document == request
            return _Response(
                401,
                {"detail": gpu_registration_v2.EXPIRED_NONCE_DETAIL},
            )
        assert path == "/servers/gpu/registration/nonces"
        assert document["request_generation"] == 2
        return _Response(200, _nonce(2, "attempt-2"))

    def get(path: str) -> _Response:
        assert path.endswith("/attempt-2")
        return _Response(200, _completed("attempt-2"))

    _install_client(monkeypatch, post, get)
    result = await gpu_registration_v2.register_gpu_v2(config, "gpu-server")

    assert result == _completed("attempt-2")
    assert [path for path, _document in posts] == [
        "/servers/gpu/registration/attempts",
        "/servers/gpu/registration/nonces",
    ]
    persisted = json.loads(
        open(config.gpu_registration_attempt_path, encoding="ascii").read()
    )
    assert persisted["request_generation"] == 2
    assert persisted["request"] is None
    assert persisted["attempt_id"] == "attempt-2"


@pytest.mark.asyncio
async def test_processing_retry_after_does_not_regenerate_evidence(
    tmp_path,
    monkeypatch,
):
    config = _config(tmp_path)
    statuses = [
        _Response(
            202,
            _processing("attempt-1"),
            headers={"Retry-After": "7"},
        ),
        _Response(200, _completed("attempt-1")),
    ]

    def post(path: str, _document: dict[str, Any]) -> _Response:
        assert path == "/servers/gpu/registration/nonces"
        return _Response(200, _nonce(1, "attempt-1"))

    def get(path: str) -> _Response:
        assert path.endswith("/attempt-1")
        return statuses.pop(0)

    _install_client(monkeypatch, post, get)
    sleeps: list[float] = []

    async def capture_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr(gpu_registration_v2.asyncio, "sleep", capture_sleep)
    result = await gpu_registration_v2.register_gpu_v2(config, "gpu-server")

    assert result == _completed("attempt-1")
    assert sleeps == [7]


@pytest.mark.asyncio
async def test_terminal_failed_attempt_does_not_advance_generation(
    tmp_path,
    monkeypatch,
):
    config = _config(tmp_path)
    posts = 0

    def post(path: str, _document: dict[str, Any]) -> _Response:
        nonlocal posts
        posts += 1
        assert path == "/servers/gpu/registration/nonces"
        return _Response(200, _nonce(1, "attempt-1"))

    def get(_path: str) -> _Response:
        failed = _failed("attempt-1")
        failed["failure_code"] = "gpu_registration_lineage_ended"
        return _Response(200, failed)

    _install_client(monkeypatch, post, get)
    with pytest.raises(
        gpu_registration_v2.GpuRegistrationV2Error,
        match="terminally failed",
    ):
        await gpu_registration_v2.register_gpu_v2(config, "gpu-server")

    assert posts == 1
    persisted = json.loads(
        open(config.gpu_registration_attempt_path, encoding="ascii").read()
    )
    assert persisted["request_generation"] == 1


def test_failed_generation_backoff_is_bounded_jittered_and_persisted(
    tmp_path,
    monkeypatch,
):
    config = _config(tmp_path)
    monkeypatch.setattr(
        gpu_registration_v2.secrets,
        "randbelow",
        lambda upper: upper - 1,
    )
    assert gpu_registration_v2._failure_retry_delay_seconds(1) == 2
    assert (
        gpu_registration_v2._failure_retry_delay_seconds(100)
        == gpu_registration_v2.MAX_FAILURE_BACKOFF_SECONDS
    )
    state = {"request_generation": 1}
    next_state = gpu_registration_v2._next_client_state(
        config,
        "gpu-server",
        _SPKI_SHA256,
        state,
        retry_after_seconds=gpu_registration_v2.MAX_FAILURE_BACKOFF_SECONDS,
    )

    assert next_state["request_generation"] == 2
    assert next_state["stage"] == "nonce_request"
    assert next_state["retry_not_before"].endswith("Z")
    persisted = json.loads(
        open(config.gpu_registration_attempt_path, encoding="ascii").read()
    )
    assert persisted == next_state


def test_nonce_parser_requires_paired_claimed_attempt_fields():
    document = _nonce(1, "attempt-1")
    document.pop("status_url")
    with pytest.raises(
        gpu_registration_v2.GpuRegistrationV2Error,
        match="non-canonical GPU V2 nonce",
    ):
        gpu_registration_v2._parse_nonce(
            document,
            document["client_request_id"],
            1,
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("version", 2.0),
        ("request_generation", 1.0),
        ("request_generation", True),
    ],
)
def test_nonce_parser_rejects_non_integer_wire_numbers(field, value):
    document = _nonce(1)
    document[field] = value
    with pytest.raises(
        gpu_registration_v2.GpuRegistrationV2Error,
        match="non-canonical GPU V2 nonce",
    ):
        gpu_registration_v2._parse_nonce(
            document,
            document["client_request_id"],
            1,
        )


def test_nonce_request_generation_is_strictly_bounded(tmp_path):
    config = _config(tmp_path)
    state = {"request_generation": gpu_registration_v2.MAX_REQUEST_GENERATION}
    with pytest.raises(
        gpu_registration_v2.GpuRegistrationV2Error,
        match="exhausted bounded",
    ):
        gpu_registration_v2._next_client_state(
            config,
            "gpu-server",
            _SPKI_SHA256,
            state,
        )


@pytest.mark.asyncio
async def test_exact_rekey_required_switches_nonce_endpoint_without_new_generation(
    tmp_path,
    monkeypatch,
):
    config = _config(tmp_path)
    posts: list[tuple[str, dict[str, Any]]] = []

    def post(path: str, document: dict[str, Any]) -> _Response:
        posts.append((path, document))
        if path == "/servers/gpu/registration/nonces":
            return _Response(
                410,
                {"detail": {"code": gpu_registration_v2.REKEY_REQUIRED_CODE}},
            )
        assert path == "/servers/gpu/registration/rekey/nonces"
        return _Response(200, _nonce(1, "attempt-1"))

    def get(path: str) -> _Response:
        assert path.endswith("/attempt-1")
        return _Response(200, _completed("attempt-1"))

    _install_client(monkeypatch, post, get)
    result = await gpu_registration_v2.register_gpu_v2(config, "gpu-server")

    assert result == _completed("attempt-1")
    assert [path for path, _document in posts] == [
        "/servers/gpu/registration/nonces",
        "/servers/gpu/registration/rekey/nonces",
    ]
    assert posts[0][1] == posts[1][1]
    persisted = json.loads(
        open(config.gpu_registration_attempt_path, encoding="ascii").read()
    )
    assert persisted["version"] == 4
    assert persisted["operation"] == "rekey"
    assert persisted["request_generation"] == 1


@pytest.mark.asyncio
async def test_exact_replay_expired_restarts_initial_discovery_at_next_generation(
    tmp_path,
    monkeypatch,
):
    config = _config(tmp_path)
    posts: list[tuple[str, int]] = []

    def post(path: str, document: dict[str, Any]) -> _Response:
        posts.append((path, document["request_generation"]))
        generation = document["request_generation"]
        return _Response(200, _nonce(generation, f"attempt-{generation}"))

    def get(path: str) -> _Response:
        if path.endswith("/attempt-1"):
            return _Response(
                410,
                {"detail": {"code": gpu_registration_v2.REPLAY_EXPIRED_CODE}},
            )
        assert path.endswith("/attempt-2")
        return _Response(200, _completed("attempt-2"))

    _install_client(monkeypatch, post, get)
    result = await gpu_registration_v2.register_gpu_v2(config, "gpu-server")

    assert result == _completed("attempt-2")
    assert posts == [
        ("/servers/gpu/registration/nonces", 1),
        ("/servers/gpu/registration/nonces", 2),
    ]
    persisted = json.loads(
        open(config.gpu_registration_attempt_path, encoding="ascii").read()
    )
    assert persisted["operation"] == "initial"
    assert persisted["request_generation"] == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "document",
    [
        {"detail": "GPU registration replay expired."},
        {"detail": {"code": "future_gpu_registration_code"}},
        {
            "detail": {
                "code": "gpu_registration_rekey_required",
                "generation": 2,
            }
        },
    ],
)
async def test_unknown_or_noncanonical_nonce_410_fails_closed_and_preserves_state(
    tmp_path,
    monkeypatch,
    document,
):
    config = _config(tmp_path)

    def post(_path: str, _document: dict[str, Any]) -> _Response:
        return _Response(410, document)

    def get(_path: str) -> _Response:
        pytest.fail("unknown nonce 410 must not poll an attempt")

    _install_client(monkeypatch, post, get)
    with pytest.raises(
        gpu_registration_v2.GpuRegistrationV2Error,
        match="unknown GPU V2 nonce 410",
    ):
        await gpu_registration_v2.register_gpu_v2(config, "gpu-server")

    persisted = json.loads(
        open(config.gpu_registration_attempt_path, encoding="ascii").read()
    )
    assert persisted["operation"] == "initial"
    assert persisted["stage"] == "nonce_request"
    assert persisted["request_generation"] == 1


@pytest.mark.asyncio
async def test_unknown_attempt_410_fails_closed_and_preserves_attempt(
    tmp_path,
    monkeypatch,
):
    config = _config(tmp_path)

    def post(path: str, _document: dict[str, Any]) -> _Response:
        assert path == "/servers/gpu/registration/nonces"
        return _Response(200, _nonce(1, "attempt-1"))

    def get(_path: str) -> _Response:
        return _Response(410, {"detail": {"code": "future_attempt_code"}})

    _install_client(monkeypatch, post, get)
    with pytest.raises(
        gpu_registration_v2.GpuRegistrationV2Error,
        match="unknown GPU V2 attempt 410",
    ):
        await gpu_registration_v2.register_gpu_v2(config, "gpu-server")

    persisted = json.loads(
        open(config.gpu_registration_attempt_path, encoding="ascii").read()
    )
    assert persisted["attempt_id"] == "attempt-1"
    assert persisted["stage"] == "processing"


@pytest.mark.parametrize("failure_code", sorted(gpu_registration_v2._FAILURE_CODES))
def test_failure_parser_accepts_only_the_closed_exhaustive_code_set(failure_code):
    assert gpu_registration_v2._FAILURE_CODES == frozenset(
        {
            "gpu_registration_verification_failed",
            "gpu_registration_lineage_ended",
            "gpu_registration_nonce_revoked",
            "gpu_legacy_hotplug_custody_mismatch",
            "gpu_legacy_hotplug_failed",
            "gpu_registration_generation_superseded",
        }
    )
    response = _failed("attempt-1")
    response["failure_code"] = failure_code
    assert gpu_registration_v2.parse_response(response) == response


def test_failure_parser_rejects_unknown_failure_code():
    response = _failed("attempt-1")
    response["failure_code"] = "GpuQmpStateError"
    with pytest.raises(
        gpu_registration_v2.GpuRegistrationV2Error,
        match="invalid failed response",
    ):
        gpu_registration_v2.parse_response(response)
