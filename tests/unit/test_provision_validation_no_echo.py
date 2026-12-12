"""The provisioning listener never echoes an invalid request.

FastAPI's default 422 repeats the request's input; a peer that sends large invalid bodies and never
reads the answers would make the service hold each echo until the send deadline.
"""

import sys
from pathlib import Path

import httpx
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec

_PROVISION_SRC = Path(__file__).resolve().parents[2] / "src" / "chutes-provision"
if str(_PROVISION_SRC) not in sys.path:
    sys.path.insert(0, str(_PROVISION_SRC))

from chutes_provision import service  # noqa: E402
from chutes_provision.config import ProvisionConfig  # noqa: E402

MARKER = "echo-marker-"


def _app(tmp_path):
    key = ec.generate_private_key(ec.SECP256R1())
    pem = (
        key.public_key()
        .public_bytes(
            serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
        )
        .decode("ascii")
    )
    config = ProvisionConfig(
        CHUTES_SERVER_ID="chute-server-1",
        WG_PUBKEY_PATH=str(tmp_path / "wg" / "public"),
        WG_PEER_STATE_PATH=str(tmp_path / "wg" / "peers.json"),
        PROVISION_SENTINEL=str(tmp_path / "sentinel"),
        PROVISION_SECRETS_DIR=str(tmp_path / "secrets"),
    )
    return service.build_app(config, pem)


@pytest.mark.asyncio
async def test_an_invalid_provision_body_is_answered_without_its_input(tmp_path):
    # ``secrets`` must be a mapping: a list of large strings is invalid, and the default 422
    # would repeat every one of them.
    body = {"secrets": [MARKER + "x" * 4096 for _ in range(50)]}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=_app(tmp_path)), base_url="https://test"
    ) as client:
        response = await client.post(
            "/provision", json=body, headers={"Authorization": "Bearer bogus"}
        )
    assert response.status_code == 422
    assert MARKER not in response.text
    assert len(response.content) < 256
    assert response.json() == {"detail": "invalid request"}


@pytest.mark.asyncio
async def test_an_unparseable_provision_body_is_answered_without_its_input(tmp_path):
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=_app(tmp_path)), base_url="https://test"
    ) as client:
        response = await client.post(
            "/provision",
            content=("{" + MARKER * 2000).encode(),
            headers={
                "Authorization": "Bearer bogus",
                "Content-Type": "application/json",
            },
        )
    assert response.status_code == 422
    assert MARKER not in response.text
    assert len(response.content) < 256
