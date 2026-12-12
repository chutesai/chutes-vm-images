import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from httpx import ASGITransport, AsyncClient

from chutes_storage_node import models
from chutes_storage_node.router import StorageNodeContext, build_app
from chutes_storage_node.store import ContentStore

COMMIT = "a" * 40
REQUESTED_REVISION = "main"
REQUEST_ID = "00000000-0000-0000-0000-000000000010"
FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
BINDING_FIXTURE = FIXTURES / "model_ensure_capability_binding_v1.json"
# The Chutes validator pins the same digest for its copy of the fixture.
BINDING_FIXTURE_SHA256 = (
    "ee7699b6f006bf1eac03343db5e0a34260a33329c228eff57aee69c2a0c2965d"
)


def _context(tmp_path):
    data = tmp_path / "data"
    config = SimpleNamespace(
        server_id="target",
        max_concurrent_ensures=1,
        min_free_disk_gb=0,
        model_cache_max_bytes=1024**3,
    )
    store = ContentStore(
        str(data),
        str(data / "models"),
        str(data / "objects"),
    )
    tracker = SimpleNamespace(
        consume_model_ensure_capability=AsyncMock(),
    )
    return StorageNodeContext(config, store, tracker), tracker


@pytest.mark.asyncio
async def test_copied_public_certificate_without_capability_is_rejected(
    tmp_path, monkeypatch
):
    ctx, tracker = _context(tmp_path)
    monkeypatch.setattr(
        models,
        "model_capacity_requirement",
        AsyncMock(return_value=(0, 0, True)),
    )
    monkeypatch.setattr(models, "ensure_model", AsyncMock(return_value=True))

    async with AsyncClient(
        transport=ASGITransport(app=build_app(ctx)),
        base_url="https://storage.test",
    ) as client:
        response = await client.post(
            "/storage/model/ensure",
            headers={"X-Client-Cert": "copied-public-pem"},
            json={"repo_id": "org/model", "revision": COMMIT},
        )

    assert response.status_code == 400
    tracker.consume_model_ensure_capability.assert_not_awaited()


@pytest.mark.asyncio
async def test_target_consumes_exact_validator_capability_before_ensure(
    tmp_path, monkeypatch
):
    ctx, tracker = _context(tmp_path)
    tracker.consume_model_ensure_capability.return_value = {
        "request_id": REQUEST_ID,
        "target_server_id": "target",
        "repo_id": "org/model",
        "revision": COMMIT,
        "requested_revision": REQUESTED_REVISION,
    }
    expected = AsyncMock(return_value=(0, 0, True))
    ensure = AsyncMock(return_value=True)
    monkeypatch.setattr(models, "model_capacity_requirement", expected)
    monkeypatch.setattr(models, "ensure_model", ensure)

    async with AsyncClient(
        transport=ASGITransport(app=build_app(ctx)),
        base_url="https://storage.test",
    ) as client:
        response = await client.post(
            "/storage/model/ensure",
            json={
                "repo_id": "org/model",
                "revision": COMMIT,
                "requested_revision": REQUESTED_REVISION,
                "request_id": REQUEST_ID,
                "capability": "opaque",
            },
        )

    assert response.status_code == 200
    tracker.consume_model_ensure_capability.assert_awaited_once_with(
        "opaque", REQUEST_ID, "org/model", COMMIT, REQUESTED_REVISION
    )
    expected.assert_awaited_once()
    ensure.assert_awaited_once()


@pytest.mark.asyncio
async def test_target_accepts_the_exact_validator_binding_fixture(tmp_path, monkeypatch):
    """The validator's fixture binding (lease requester, three lease/volume fields) is consumed."""
    raw = BINDING_FIXTURE.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == BINDING_FIXTURE_SHA256
    binding = json.loads(raw.decode("ascii"))
    ctx, tracker = _context(tmp_path)
    ctx.config.server_id = binding["target_server_id"]
    tracker.consume_model_ensure_capability.return_value = binding
    monkeypatch.setattr(
        models, "model_capacity_requirement", AsyncMock(return_value=(0, 0, True))
    )
    monkeypatch.setattr(models, "ensure_model", AsyncMock(return_value=True))

    app = build_app(ctx)
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="https://storage.test",
    ) as client:
        response = await client.post(
            "/storage/model/ensure",
            json={
                "repo_id": binding["repo_id"],
                "revision": binding["revision"],
                "requested_revision": binding["requested_revision"],
                "request_id": binding["request_id"],
                "capability": "opaque",
            },
        )

    assert response.status_code == 200, response.text
    assert response.json() == {
        "present": True,
        "repo_id": binding["repo_id"],
        "revision": binding["revision"],
    }
    assert app.state.binding_audit_fields(binding) == {
        "lease": binding["requester_gpu_workload_lease_id"],
        "generation": 1,
        "volume": binding["requester_default_volume_id"],
        "requester": binding["requester_server_id"],
    }
    assert binding["requester_kind"] == "attested_server"


def test_binding_audit_fields_default_to_none_for_a_five_field_binding(tmp_path):
    """A five-field binding without the requester fields audits as all-None."""
    ctx, _tracker = _context(tmp_path)
    app = build_app(ctx)
    five_field = {
        "request_id": REQUEST_ID,
        "target_server_id": "target",
        "repo_id": "org/model",
        "revision": COMMIT,
        "requested_revision": REQUESTED_REVISION,
    }
    assert app.state.binding_audit_fields(five_field) == {
        "lease": None,
        "generation": None,
        "volume": None,
        "requester": None,
    }
