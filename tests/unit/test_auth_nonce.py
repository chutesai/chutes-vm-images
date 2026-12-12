"""The signer and nonce checks of ``authorize()``, through a minimal FastAPI app.

With ``allow_miner=True`` the only admitted signer is ``MINER_SS58`` (set by tests/conftest.py).
The nonce is checked before the signature, so the nonce tests need no valid signature.
"""

import os
import time

import pytest
from fastapi import Depends, FastAPI, Request
from httpx import ASGITransport, AsyncClient
from chutes_guest_common.auth import authorize
from chutes_guest_common.constants import HOTKEY_HEADER, NONCE_HEADER, SIGNATURE_HEADER

MINER_SS58 = os.environ.get(
    "MINER_SS58", "5E6xfU3oNU7y1a7pQwoc31fmUjwBZ2gKcNCw8EXsdtCQieUQ"
)
DUMMY_SIG = "deadbeef" * 16  # not a valid signature; the nonce check runs first


def _make_app() -> FastAPI:
    """Minimal FastAPI app with a route protected by authorize(allow_miner=True)."""
    app = FastAPI()

    @app.middleware("http")
    async def attach_body_hash(request: Request, call_next):
        request.state.body_sha256 = "test-payload-hash"
        return await call_next(request)

    @app.get(
        "/protected",
        dependencies=[Depends(authorize(allow_miner=True, purpose="test"))],
    )
    async def protected():
        return {"ok": True}

    return app


@pytest.fixture
def auth_client():
    app = _make_app()
    transport = ASGITransport(app=app)
    return AsyncClient(transport=transport, base_url="https://test")


def _headers(nonce: str, hotkey: str = MINER_SS58, sig: str = DUMMY_SIG) -> dict:
    return {
        HOTKEY_HEADER: hotkey,
        NONCE_HEADER: nonce,
        SIGNATURE_HEADER: sig,
    }


@pytest.mark.asyncio
async def test_non_numeric_nonce_rejected(auth_client):
    """A nonce that is not a Unix timestamp integer must be rejected with 401."""
    resp = await auth_client.get("/protected", headers=_headers("not-a-number"))
    assert resp.status_code == 401


@pytest.mark.asyncio
async def test_empty_string_nonce_rejected(auth_client):
    resp = await auth_client.get("/protected", headers=_headers(""))
    assert resp.status_code == 401


@pytest.mark.asyncio
async def test_float_string_nonce_rejected(auth_client):
    """A fractional nonce is refused: its timestamp is the part before the dot, long expired."""
    resp = await auth_client.get("/protected", headers=_headers("1234567890.5"))
    assert resp.status_code == 401


@pytest.mark.asyncio
async def test_nonce_with_leading_text_rejected(auth_client):
    resp = await auth_client.get(
        "/protected", headers=_headers(f"abc{int(time.time())}")
    )
    assert resp.status_code == 401


@pytest.mark.asyncio
async def test_future_nonce_rejected(auth_client):
    """A nonce more than 5 seconds in the future must be rejected."""
    future = str(int(time.time()) + 60)
    resp = await auth_client.get("/protected", headers=_headers(future))
    assert resp.status_code == 401


@pytest.mark.asyncio
async def test_nonce_just_over_future_threshold_rejected(auth_client):
    """Nonce at exactly now + 6s must be rejected (threshold is > now + 5)."""
    future = str(int(time.time()) + 6)
    resp = await auth_client.get("/protected", headers=_headers(future))
    assert resp.status_code == 401


@pytest.mark.asyncio
async def test_nonce_within_future_tolerance_reaches_sig_check(auth_client):
    """A nonce within the 5 s future tolerance reaches the signature check, which refuses the
    dummy signature (401)."""
    within_tolerance = str(int(time.time()) + 3)
    resp = await auth_client.get("/protected", headers=_headers(within_tolerance))
    assert resp.status_code == 401


@pytest.mark.asyncio
async def test_expired_nonce_rejected(auth_client):
    """Nonces older than 30 seconds must be rejected."""
    expired = str(int(time.time()) - 31)
    resp = await auth_client.get("/protected", headers=_headers(expired))
    assert resp.status_code == 401


@pytest.mark.asyncio
async def test_nonce_at_exact_expiry_boundary_rejected(auth_client):
    """Nonce exactly 30s old must be rejected (age >= 30 is the check)."""
    boundary = str(int(time.time()) - 30)
    resp = await auth_client.get("/protected", headers=_headers(boundary))
    assert resp.status_code == 401


@pytest.mark.asyncio
async def test_missing_hotkey_rejected(auth_client):
    now = str(int(time.time()))
    resp = await auth_client.get(
        "/protected",
        headers={NONCE_HEADER: now, SIGNATURE_HEADER: DUMMY_SIG},
    )
    assert resp.status_code == 401


@pytest.mark.asyncio
async def test_wrong_hotkey_rejected(auth_client):
    now = str(int(time.time()))
    resp = await auth_client.get(
        "/protected",
        headers=_headers(
            now, hotkey="5FakeHotkeyThatIsNotTheMiner111111111111111111111"
        ),
    )
    assert resp.status_code == 401


@pytest.mark.asyncio
async def test_missing_all_headers_rejected(auth_client):
    resp = await auth_client.get("/protected")
    assert resp.status_code == 401
