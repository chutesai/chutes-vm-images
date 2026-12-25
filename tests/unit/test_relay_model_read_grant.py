"""The placement relay carries the storage guest's model read grant (CHUTEFS_MODEL_READ_GRANTS):
it records the grant from a relayed ensure answer and attaches it, itself, to that (server, repo,
revision)'s file reads; the workload can neither supply nor replace one."""

from __future__ import annotations

import json

import aiohttp
import pytest

from chutes_agent import egress
from tests.unit.test_relay_ingress_scope import (  # noqa: F401 - fixtures
    STORAGE,
    _answer,
    _Dialled,
    _leaf,
    _learn,
    _PeerSessions,
    _relay,
    _Request,
    contexts,
    pki,
)

REVISION = "a" * 40
GRANT = "cmrg1.9999999999." + "1" * 32 + "." + "2" * 64
OTHER_GRANT = "cmrg1.9999999999." + "3" * 32 + "." + "4" * 64
ENSURE = json.dumps(
    {
        "repo_id": "org/model",
        "revision": REVISION,
        "requested_revision": "main",
        "request_id": "r1",
        "capability": "cap",
    }
).encode()
WANTED = {"repo_id": "org/model", "path": "config.json", "revision": REVISION}


def _present(**extra) -> bytes:
    return json.dumps(
        {"present": True, "repo_id": "org/model", "revision": REVISION, **extra}
    ).encode()


async def _ensure(relay, sessions, answer: bytes):
    sessions.answers["storage/model/ensure"] = _answer(200, answer)
    return await relay._peer_request(
        _Request("POST", f"/peer/{STORAGE}/storage/model/ensure", ENSURE)
    )


async def _file(relay, sessions, headers=None):
    with pytest.raises(_Dialled):
        await relay._peer_request(
            _Request(
                "GET",
                f"/peer/{STORAGE}/storage/model/file",
                query=WANTED,
                headers=headers or {},
            )
        )
    return sessions.requests[-1][2]["headers"]


@pytest.mark.asyncio
async def test_relay_attaches_the_recorded_grant_and_only_its_own(pki, contexts, monkeypatch):
    relay = _relay(pki)
    _learn(relay, _leaf("storage"))
    monkeypatch.setattr(aiohttp, "TCPConnector", lambda **_kwargs: None)
    sessions = _PeerSessions()
    monkeypatch.setattr(aiohttp, "ClientSession", sessions)

    # Switch off at the storage guest: no grant in the answer, none attached (unchanged).
    response = await _ensure(relay, sessions, _present())
    assert response.status == 200
    headers = await _file(relay, sessions, {egress.MODEL_READ_GRANT_HEADER: OTHER_GRANT})
    assert egress.MODEL_READ_GRANT_HEADER not in headers

    # Switch on: the relay attaches the grant from the answer, never the workload's.
    response = await _ensure(
        relay, sessions, _present(read_grant=GRANT, read_grant_expires_at="2026-12-09T12:00:00Z")
    )
    # The workload's copy of the answer carries no grant: the relay alone holds it.
    assert json.loads(response.body) == {
        "present": True,
        "repo_id": "org/model",
        "revision": REVISION,
    }
    headers = await _file(relay, sessions, {egress.MODEL_READ_GRANT_HEADER: OTHER_GRANT})
    assert headers[egress.MODEL_READ_GRANT_HEADER] == GRANT

    # A malformed grant replaces nothing: the stale one is dropped.
    await _ensure(relay, sessions, _present(read_grant="not-a-grant"))
    headers = await _file(relay, sessions)
    assert egress.MODEL_READ_GRANT_HEADER not in headers


@pytest.mark.asyncio
async def test_a_failed_ensure_records_no_grant(pki, contexts, monkeypatch):
    relay = _relay(pki)
    _learn(relay, _leaf("storage"))
    monkeypatch.setattr(aiohttp, "TCPConnector", lambda **_kwargs: None)
    sessions = _PeerSessions()
    monkeypatch.setattr(aiohttp, "ClientSession", sessions)
    sessions.answers["storage/model/ensure"] = _answer(
        502, json.dumps({"read_grant": GRANT}).encode()
    )
    response = await relay._peer_request(
        _Request("POST", f"/peer/{STORAGE}/storage/model/ensure", ENSURE)
    )
    assert relay.relayed_model_grants.get(STORAGE, {}) == {}
    assert "read_grant" not in json.loads(response.body)
