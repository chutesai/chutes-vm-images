"""The native chutes-provision request body is bounded.

``ProvisionRequest.secrets`` is an unbounded mapping and the unit runs as root, so the provisioning
app (``build_app``) installs ``chutes_guest_common.asgi_limits.RequestBodyLimit``: a body above
256 KiB, chunked or not, answers 413 before routing. No test contacts the host.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec

_PROVISION_SRC = Path(__file__).resolve().parents[2] / "src" / "chutes-provision"
if str(_PROVISION_SRC) not in sys.path:
    sys.path.insert(0, str(_PROVISION_SRC))

from chutes_provision import service  # noqa: E402
from chutes_provision.config import ProvisionConfig  # noqa: E402
from chutes_guest_common.asgi_limits import RequestBodyLimit  # noqa: E402

SERVER_ID = "chute-server-1"


@pytest.fixture
def public_pem():
    key = ec.generate_private_key(ec.SECP256R1())
    return (
        key.public_key()
        .public_bytes(
            serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
        )
        .decode("ascii")
    )


def _config(tmp_path):
    return ProvisionConfig(
        CHUTES_SERVER_ID=SERVER_ID,
        WG_PUBKEY_PATH=str(tmp_path / "wg" / "public"),
        WG_PEER_STATE_PATH=str(tmp_path / "wg" / "peers.json"),
        PROVISION_SENTINEL=str(tmp_path / "sentinel"),
        PROVISION_SECRETS_DIR=str(tmp_path / "secrets"),
    )


def _client(app):
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="https://test"
    )


def _limit_layers(app):
    return [entry for entry in app.user_middleware if entry.cls is RequestBodyLimit]


@pytest.mark.asyncio
async def test_an_oversized_body_answers_413_before_routing(tmp_path, public_pem):
    app = service.build_app(_config(tmp_path), public_pem)
    body = b"{" + b'"secrets": {"k": "' + b"x" * 262145 + b'"}}'
    async with _client(app) as client:
        response = await client.post(
            "/provision",
            content=body,
            headers={
                "Authorization": "Bearer bogus",
                "Content-Type": "application/json",
            },
        )
    assert response.status_code == 413
    assert response.content == b""


@pytest.mark.asyncio
async def test_a_chunked_oversized_body_answers_413_before_routing(
    tmp_path, public_pem
):
    app = service.build_app(_config(tmp_path), public_pem)

    async def chunks():
        for _ in range(9):
            yield b"y" * 32768  # 294912 bytes in total, no content-length

    async with _client(app) as client:
        response = await client.post(
            "/provision",
            content=chunks(),
            headers={
                "Authorization": "Bearer bogus",
                "Content-Type": "application/json",
            },
        )
    assert response.status_code == 413


@pytest.mark.asyncio
async def test_a_small_body_reaches_the_handler(tmp_path, public_pem):
    app = service.build_app(_config(tmp_path), public_pem)
    async with _client(app) as client:
        response = await client.post(
            "/provision",
            json={"secrets": {"note": "x" * 1000}},
            headers={"Authorization": "Bearer bogus"},
        )
    # The bogus bearer is refused by the handler itself: the bound let the request through.
    assert response.status_code == 401


def test_build_app_installs_exactly_one_bound(tmp_path, public_pem):
    app = service.build_app(_config(tmp_path), public_pem)
    (layer,) = _limit_layers(app)
    assert layer.kwargs == {"maximum": 262144}


def test_the_owner_image_does_not_wrap_the_app_a_second_time(
    tmp_path, public_pem, monkeypatch
):
    from chutes_vm_guest import service as vm_service

    key_path = tmp_path / "provision.pub"
    key_path.write_text(public_pem)
    owner = object.__new__(vm_service.VmService)
    owner.measured = {"provision_public_key_path": str(key_path)}
    owner.claims = {"server_id": SERVER_ID}
    app = owner.provisioning_app()
    (layer,) = _limit_layers(app)
    assert layer.kwargs == {"maximum": 262144}
    assert not (
        Path(vm_service.__file__).parent / "limits.py"
    ).exists(), "the bound is chutes_guest_common.asgi_limits, not a chutes_vm_guest module"


def test_the_native_server_keeps_the_keep_alive_and_sets_no_connection_cap(
    tmp_path, public_pem, monkeypatch
):
    key_path = tmp_path / "validator.pub"
    key_path.write_text(public_pem)
    calls = []
    monkeypatch.setattr(service, "_mount_provision_state_tmpfs", lambda: None)
    monkeypatch.setattr(service, "_resolve_server_id", lambda config: SERVER_ID)
    monkeypatch.setattr(
        service,
        "uvicorn",
        SimpleNamespace(run=lambda app, **kwargs: calls.append(kwargs)),
    )
    monkeypatch.setenv("CHUTES_VALIDATOR_PUBKEY", str(key_path))
    monkeypatch.setenv("WG_PEER_STATE_PATH", str(tmp_path / "wg" / "peers.json"))
    service.run()
    (kwargs,) = calls
    # The 5 s keep-alive and no connection cap (the service defines no connection-cap setting).
    assert "limit_concurrency" not in kwargs
    assert not hasattr(service, "PROVISION_LIMIT_CONCURRENCY")
    assert kwargs["timeout_keep_alive"] == 5
    assert set(kwargs) >= {"host", "port", "ssl_certfile", "ssl_keyfile"}
