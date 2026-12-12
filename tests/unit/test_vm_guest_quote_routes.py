"""The BYOVM guest service's owner-listener quote routes bind the public-quote report_data tag
instead of the caller's raw nonce."""

import base64
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from chutes_vm_guest import service
from chutes_guest_common.report_data_tags import PUBLIC_QUOTE_TAG

from chutes_guest_services.providers import base as providers_base


def _vm():
    return service.VmService(
        {},
        {
            "claims": {
                "vm_workload_id": "owner-vm",
                "vm_launch_generation": 1,
                "allow_external_egress": False,
            },
            "mounts": [],
        },
    )


@pytest.fixture
def quote_provider(monkeypatch):
    provider = SimpleNamespace(get_quote=AsyncMock(return_value=b"synthetic-quote"))
    seen = []

    def resolve(tee):
        seen.append(tee)
        return provider

    monkeypatch.setattr(providers_base, "get_quote_provider", resolve)
    monkeypatch.setattr(service, "tee_type", lambda claims: "tdx")
    provider.seen = seen
    return provider


@pytest.mark.asyncio
async def test_byovm_quote_routes_bind_the_public_tag(quote_provider):
    """Both routes pass the public tag to get_quote beside the nonce and the certificate path."""
    nonce = "a" * 64
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=_vm().attestation_app()),
        base_url="https://guest",
    ) as client:
        for path in ("/tdx/quote", "/snp/report"):
            response = await client.get(path, params={"nonce": nonce})
            assert response.status_code == 200, path
            assert response.json() == base64.b64encode(b"synthetic-quote").decode()
    assert quote_provider.get_quote.await_count == 2
    for call in quote_provider.get_quote.await_args_list:
        assert call.args == (nonce,)
        assert call.kwargs == {
            "cert_path": "/run/chutes-vm/identity.crt",
            "tag": PUBLIC_QUOTE_TAG,
        }
    assert quote_provider.seen == ["tdx", "tdx"]


@pytest.mark.asyncio
async def test_byovm_quote_routes_reject_malformed_nonce(quote_provider):
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=_vm().attestation_app()),
        base_url="https://guest",
    ) as client:
        for path in ("/tdx/quote", "/snp/report"):
            for bad in ("zz" * 32, "A" * 64, "a" * 63):
                assert (
                    await client.get(path, params={"nonce": bad})
                ).status_code == 400
    quote_provider.get_quote.assert_not_awaited()
