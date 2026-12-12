"""The storage guest's per-volume key quote carries the ``storage-key`` report_data tag
(``StorageTracker.fetch_volume_key`` over a stubbed transport and quote provider).
"""

import base64
import json
import uuid
from types import SimpleNamespace

import httpx
import pytest
from chutes_guest_common import report_data_tags

from chutes_storage_node import tracker as tracker_module
from chutes_storage_node.tracker import StorageTracker

VOLUME_ID = "11111111-2222-3333-4444-555555555555"
NONCE = "ab" * 32


class _RecordingProvider:
    def __init__(self):
        self.calls = []
        self.last_cert_chain = None

    async def get_quote(self, nonce, cert_path=None, *, tag=None):
        self.calls.append({"nonce": nonce, "cert_path": cert_path, "tag": tag})
        return b"quote-bytes"


def _tracker(monkeypatch, provider, requests):
    config = SimpleNamespace(
        server_id="storage-server",
        cert_path="/unused/cert",
        key_path="/unused/key",
        ca_path=None,
        send_client_cert_header=False,
        api_base=lambda: "http://validator.test",
    )
    tracker = StorageTracker(config, str(uuid.uuid4()))

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.method == "GET" and request.url.path == "/storage/key-nonce":
            return httpx.Response(200, json={"nonce": NONCE})
        if (
            request.method == "POST"
            and request.url.path == f"/storage/volumes/{VOLUME_ID}/key"
        ):
            return httpx.Response(200, json={"key": "volume-key-b64"})
        return httpx.Response(404, json={"detail": "unexpected"})

    def client(timeout=60.0):
        return httpx.AsyncClient(
            base_url="http://validator.test",
            transport=httpx.MockTransport(handler),
            timeout=timeout,
        )

    tracker._client = client
    monkeypatch.setattr(tracker_module, "detect_tee_type", lambda: "tdx")
    monkeypatch.setattr(tracker_module, "get_quote_provider", lambda tee: provider)
    return tracker


@pytest.mark.asyncio
async def test_fetch_volume_key_requests_the_storage_key_tag(monkeypatch):
    provider = _RecordingProvider()
    requests = []
    tracker = _tracker(monkeypatch, provider, requests)

    key = await tracker.fetch_volume_key(VOLUME_ID)

    assert key == "volume-key-b64"
    assert provider.calls == [
        {
            "nonce": NONCE,
            "cert_path": "/unused/cert",
            "tag": report_data_tags.tag("storage-key"),
        }
    ]
    assert provider.calls[0]["tag"] == b"chutes-report-data/storage-key-v1\0"
    assert "storage-key" in report_data_tags.APPLIED
    assert [(r.method, r.url.path) for r in requests] == [
        ("GET", "/storage/key-nonce"),
        ("POST", f"/storage/volumes/{VOLUME_ID}/key"),
    ]
    body = json.loads(requests[1].content)
    assert body == {
        "server_id": "storage-server",
        "quote": base64.b64encode(b"quote-bytes").decode(),
        "tee_type": "tdx",
    }
    # The raw nonce travels only as the request header the validator binds the slot to.
    assert requests[1].headers["X-Chutes-Nonce"] == NONCE
