"""Model images on the ChuteFS storage node (``/storage/model_image/...``): stored, served and
dropped per ``manifest_sha256`` under a consumed validator capability that binds the digest and the
node's image grants, inside the model cache budget with LRU eviction. The node is never trusted
for content; these tests cover its authorization, bounds and bookkeeping."""

from __future__ import annotations

import asyncio
import os
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from httpx import ASGITransport, AsyncClient

from chutes_storage_node import model_reads, router, store as store_module
from chutes_storage_node.router import StorageNodeContext, build_app
from chutes_storage_node.store import ContentStore
from chutes_storage_node.tracker import StorageTracker

REPO = "org/model"
COMMIT = "a" * 40
REQUEST_ID = "00000000-0000-0000-0000-000000000010"
MANIFEST = "7" * 64
OTHER = "8" * 64
THIRD = "9" * 64
ROOT = "c" * 64
IMAGE = bytes(range(256)) * 32  # 8192 bytes: two blocks
TREE = b"\x01" * 4096  # the tree of two blocks
ENTRY_BYTES = len(IMAGE) + len(TREE)


def _binding(*args, kind="prod_chute_lease", **changes):
    """What the validator answers when a lease agent's capability is consumed: a lease kind, its lease
    lineage, and null instance, config, deployment and volume fields."""
    binding = {
        "capability_id": "cap-1",
        "request_id": args[1],
        "requester_kind": kind,
        "requester_server_id": "gpu-td-1",
        "requester_cert_pubkey_hash": "1" * 64,
        "requester_instance_id": None,
        "requester_config_id": None,
        "requester_chute_id": "chute-1",
        "requester_deployment_id": None,
        "target_server_id": "target",
        "target_cert_pubkey_hash": "2" * 64,
        "repo_id": args[2],
        "revision": args[3],
        "requested_revision": args[4],
        "expires_at": "2026-12-09T23:59:59+00:00",
        "requester_gpu_workload_lease_id": "lease-1",
        "requester_gpu_lease_generation": 3,
        "requester_default_volume_id": None,
    }
    binding.update(changes)
    return binding


def _context(tmp_path, *, grants=False, cap=1024**3):
    data = tmp_path / "data"
    settings = SimpleNamespace(
        server_id="target",
        max_concurrent_ensures=1,
        min_free_disk_gb=0,
        model_cache_max_bytes=cap,
        model_read_grants=grants,
        model_read_grant_ttl_seconds=600,
    )
    store = ContentStore(str(data), str(data / "models"), str(data / "objects"))
    tracker = SimpleNamespace(consume_model_ensure_capability=AsyncMock(), peer_cert=AsyncMock())
    ctx = StorageNodeContext(settings, store, tracker)
    tracker.consume_model_ensure_capability.side_effect = lambda *args, **kwargs: _binding(*args)
    return ctx, tracker


def _client(ctx):
    return AsyncClient(transport=ASGITransport(app=build_app(ctx)), base_url="https://storage.test")


async def _open(ctx, manifest=MANIFEST, **changes):
    body = {"repo_id": REPO, "revision": COMMIT, "manifest_sha256": manifest,
            "capability": "cap", "request_id": REQUEST_ID}
    body.update(changes)
    async with _client(ctx) as client:
        return await client.post("/storage/model_image/open", json=body)


async def _upload(
    ctx, grant, manifest=MANIFEST, *, image=IMAGE, tree=TREE, root=ROOT, headers=None, body=None
):
    sent = {
        model_reads.IMAGE_GRANT_HEADER: grant,
        router.MODEL_IMAGE_IMAGE_BYTES_HEADER: str(len(image)),
        router.MODEL_IMAGE_TREE_BYTES_HEADER: str(len(tree)),
        router.MODEL_IMAGE_ROOT_HASH_HEADER: root,
    }
    if body is not None:
        sent["Content-Length"] = str(len(image) + len(tree))
    sent.update(headers or {})
    async with _client(ctx) as client:
        return await client.put(
            f"/storage/model_image/{manifest}", content=body or image + tree, headers=sent
        )


async def _under_way(ctx, manifest, resume):
    """An upload whose image is written and whose tree waits for ``resume``."""

    async def body():
        yield IMAGE
        await resume.wait()
        yield TREE

    grant = (await _open(ctx, manifest)).json()["grant"]
    upload = asyncio.create_task(_upload(ctx, grant, manifest, body=body()))
    async with asyncio.timeout(30):
        while list(ctx._model_capacity_reservations.values()) != [len(TREE)]:
            await asyncio.sleep(0.01)
    return upload


def _read(grant, root=ROOT):
    """The headers of a read: the grant, and the root hash of the image that was opened."""
    return {model_reads.IMAGE_GRANT_HEADER: grant, router.MODEL_IMAGE_ROOT_HASH_HEADER: root}


async def _stored(ctx, manifest=MANIFEST):
    opened = await _open(ctx, manifest)
    assert opened.status_code == 200, opened.text
    grant = opened.json()["grant"]
    response = await _upload(ctx, grant, manifest)
    assert response.status_code == 200, response.text
    return grant


# --- open ------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_open_consumes_a_capability_bound_to_the_manifest_and_grants_that_image(tmp_path):
    ctx, tracker = _context(tmp_path)
    response = await _open(ctx)
    assert response.status_code == 200
    answer = response.json()
    assert answer["present"] is False
    assert {key: answer[key] for key in ("manifest_sha256", "repo_id", "revision")} == {
        "manifest_sha256": MANIFEST, "repo_id": REPO, "revision": COMMIT,
    }
    assert model_reads.IMAGE_GRANT_RE.fullmatch(answer["grant"])
    assert answer["grant_expires_at"] > time.time()
    tracker.consume_model_ensure_capability.assert_awaited_once_with(
        "cap", REQUEST_ID, REPO, COMMIT, COMMIT, manifest_sha256=MANIFEST, held=False
    )
    ctx.model_image_grants.check(answer["grant"], MANIFEST)
    with pytest.raises(model_reads.ModelReadRefused):
        ctx.model_image_grants.check(answer["grant"], OTHER)


@pytest.mark.asyncio
async def test_open_refuses_malformed_requests_before_consuming(tmp_path):
    ctx, tracker = _context(tmp_path)
    for changes in (
        {"manifest_sha256": "A" * 64},
        {"manifest_sha256": None},
        {"revision": "main"},
        {"revision": "A" * 40},
        {"repo_id": "../x"},
        {"capability": ""},
        {"request_id": None},
    ):
        response = await _open(ctx, **changes)
        assert response.status_code == 400, changes
    tracker.consume_model_ensure_capability.assert_not_awaited()


@pytest.mark.asyncio
async def test_open_refuses_a_rejected_or_mismatched_capability(tmp_path):
    ctx, tracker = _context(tmp_path)
    rejected = httpx.HTTPStatusError(
        "403", request=httpx.Request("POST", "https://v"), response=httpx.Response(403)
    )
    tracker.consume_model_ensure_capability.side_effect = rejected
    assert (await _open(ctx)).status_code == 403
    for field, value in (("target_server_id", "other"), ("repo_id", "org/other"),
                         ("revision", "b" * 40), ("request_id", "x"), ("requested_revision", "b" * 40),
                         # Only a lease agent's manifest-bound capability opens an image.
                         ("requester_kind", "launch_instance"), ("requester_kind", "attested_server"),
                         ("requester_kind", "gpu_lease"), ("requester_kind", None),
                         ("requester_gpu_workload_lease_id", None),
                         ("requester_gpu_workload_lease_id", "")):
        tracker.consume_model_ensure_capability.side_effect = None
        tracker.consume_model_ensure_capability.return_value = _binding(
            "cap", REQUEST_ID, REPO, COMMIT, COMMIT, **{field: value}
        )
        response = await _open(ctx)
        assert response.status_code == 409, (field, value)
        assert "grant" not in response.text


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["prod_chute_lease", "gpu_workload_lease"])
async def test_both_lease_kinds_open_an_image_bound_to_the_presented_manifest(tmp_path, kind):
    """A prod-compat lease's and a native GPU lease's capabilities open an image alike; the null
    instance, config, deployment and volume fields of a lease binding are accepted."""
    ctx, tracker = _context(tmp_path)
    tracker.consume_model_ensure_capability.side_effect = (
        lambda *args, **kwargs: _binding(*args, kind=kind)
    )
    response = await _open(ctx, OTHER)
    assert response.status_code == 200 and response.json()["manifest_sha256"] == OTHER
    assert tracker.consume_model_ensure_capability.await_args.kwargs == {"manifest_sha256": OTHER, "held": False}
    grant = response.json()["grant"]
    ctx.model_image_grants.check(grant, OTHER)
    assert (await _upload(ctx, grant, OTHER)).status_code == 200


# --- upload, read, drop ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_an_uploaded_image_is_held_by_its_manifest_and_served_exactly(tmp_path):
    ctx, _tracker = _context(tmp_path)
    grant = await _stored(ctx)
    answer = (await _open(ctx)).json()
    assert answer["present"] is True
    assert (answer["root_hash"], answer["image_bytes"], answer["tree_bytes"]) == (ROOT, len(IMAGE), len(TREE))
    entry = ctx.store.model_image_entry(MANIFEST)
    assert entry["repo_id"] == REPO and entry["revision"] == COMMIT
    async with _client(ctx) as client:
        read, absent = _read(grant), _read(ctx.model_image_grants.issue(OTHER)[0])
        assert (await client.get(f"/storage/model_image/{MANIFEST}", headers=read)).json() == {
            "manifest_sha256": MANIFEST, "root_hash": ROOT, "image_bytes": len(IMAGE), "tree_bytes": len(TREE),
        }
        assert (await client.get(f"/storage/model_image/{MANIFEST}/image", headers=read)).content == IMAGE
        assert (await client.get(f"/storage/model_image/{MANIFEST}/tree", headers=read)).content == TREE
        assert (await client.get(f"/storage/model_image/{MANIFEST}/entry.json", headers=read)).status_code == 404
        assert (await client.get(f"/storage/model_image/{OTHER}", headers=absent)).status_code == 404
        assert (await client.get(f"/storage/model_image/{OTHER}/image", headers=absent)).status_code == 404
        assert (await client.get("/storage/model_image/..%2f..%2fx/image")).status_code in (400, 404)
        # Dropped with the grant only.
        assert (await client.delete(f"/storage/model_image/{MANIFEST}")).status_code == 403
        other_grant, _ = ctx.model_image_grants.issue(OTHER)
        response = await client.delete(
            f"/storage/model_image/{MANIFEST}", headers={model_reads.IMAGE_GRANT_HEADER: other_grant}
        )
        assert response.status_code == 403
        # Not the image another upload put in the place of the one that was refused.
        response = await client.delete(
            f"/storage/model_image/{MANIFEST}", headers=_read(grant, "e" * 64)
        )
        assert response.json() == {"dropped": False, "manifest_sha256": MANIFEST}
        assert (await client.get(f"/storage/model_image/{MANIFEST}", headers=read)).status_code == 200
        response = await client.delete(
            f"/storage/model_image/{MANIFEST}", headers=read
        )
        assert response.json() == {"dropped": True, "manifest_sha256": MANIFEST}
        assert (await client.get(f"/storage/model_image/{MANIFEST}", headers=read)).status_code == 404
    assert (await _open(ctx)).json()["present"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize("read_grants", [False, True])
async def test_an_image_is_read_only_with_its_grant_whatever_the_read_grant_option(tmp_path, read_grants):
    """The option is about model files, which are public Hugging Face content; an image can hold a
    gated model."""
    ctx, _tracker = _context(tmp_path, grants=read_grants)
    grant = await _stored(ctx)
    read_grant, _ = ctx.model_read_grants.issue(REPO, COMMIT)
    other, _ = ctx.model_image_grants.issue(OTHER)
    expired, _ = ctx.model_image_grants.issue(MANIFEST, ttl_seconds=60, now=time.time() - 120)
    async with _client(ctx) as client:
        for path in (f"/storage/model_image/{MANIFEST}", f"/storage/model_image/{MANIFEST}/image"):
            for headers in (
                {},
                {model_reads.IMAGE_GRANT_HEADER: other},
                {model_reads.IMAGE_GRANT_HEADER: expired},
                {model_reads.IMAGE_GRANT_HEADER: read_grant},
                {model_reads.GRANT_HEADER: read_grant},
            ):
                assert (await client.get(path, headers=headers)).status_code == 403, (path, headers)
            response = await client.get(path, headers=_read(grant))
            assert response.status_code == 200
        repeated = await client.get(
            f"/storage/model_image/{MANIFEST}/image",
            headers=[(model_reads.IMAGE_GRANT_HEADER, grant), (model_reads.IMAGE_GRANT_HEADER, grant)],
        )
        assert repeated.status_code == 403


@pytest.mark.asyncio
async def test_both_parts_of_a_read_come_from_the_upload_that_was_opened(tmp_path):
    """Two machines that missed the same model both upload it. One that is reading gets 409 for the
    second part, never the other upload's."""
    ctx, _tracker = _context(tmp_path)
    grant = await _stored(ctx)
    second = (await _open(ctx)).json()["grant"]
    other_tree, other_root = b"\x02" * len(TREE), "d" * 64
    async with _client(ctx) as client:
        path = f"/storage/model_image/{MANIFEST}"
        assert (await client.get(f"{path}/image", headers=_read(grant))).content == IMAGE
        assert (await _upload(ctx, second, tree=other_tree, root=other_root)).status_code == 200
        response = await client.get(f"{path}/tree", headers=_read(grant))
        assert response.status_code == 409 and "open it again" in response.text
        # Opened again: the new entry, whole.
        assert (await _open(ctx)).json()["root_hash"] == other_root
        assert (await client.get(f"{path}/tree", headers=_read(grant, other_root))).content == other_tree
        # A read that names no image is refused.
        for root in ("", "x", ROOT.upper()):
            assert (await client.get(f"{path}/tree", headers=_read(grant, root))).status_code == 400


def test_a_part_whose_entry_goes_while_it_is_opened_is_reported_as_changed(tmp_path, monkeypatch):
    ctx, _tracker = _context(tmp_path)
    staged = ctx.store.model_image_staging()
    (staged / "image.erofs").write_bytes(IMAGE)
    (staged / "image.verity").write_bytes(TREE)
    ctx.store.publish_model_image(
        MANIFEST, staged, {"root_hash": ROOT, "image_bytes": len(IMAGE), "tree_bytes": len(TREE),
                           "repo_id": REPO, "revision": COMMIT},
    )
    with ctx.store.open_model_image_part(MANIFEST, "tree", ROOT) as handle:
        assert handle.read() == TREE
    real = os.open

    def dropped_first(path, *args, dir_fd=None, **kwargs):
        if dir_fd is not None and str(path) == "image.verity":
            ctx.store.remove_model_image(MANIFEST)
        return real(path, *args, dir_fd=dir_fd, **kwargs)

    monkeypatch.setattr(store_module.os, "open", dropped_first)
    with pytest.raises(store_module.ModelImageChanged):
        ctx.store.open_model_image_part(MANIFEST, "tree", ROOT)


@pytest.mark.asyncio
async def test_the_validator_learns_whether_the_image_is_held(tmp_path):
    """It gives a download token only for an image this node does not hold."""
    ctx, tracker = _context(tmp_path)

    async def held():
        response = await _open(ctx)
        assert response.status_code == 200
        said = tracker.consume_model_ensure_capability.await_args.kwargs["held"]
        assert response.json()["present"] is said
        return said

    assert await held() is False
    await _upload(ctx, (await _open(ctx)).json()["grant"])
    assert await held() is True
    # An entry recorded for another repository is not this model's: it goes, as not held.
    entry = ctx.store.model_image_dir(MANIFEST) / store_module.MODEL_IMAGE_ENTRY
    entry.write_text(entry.read_text().replace(REPO, "org/other"))
    assert await held() is False
    assert ctx.store.model_image_entry(MANIFEST) is None


@pytest.mark.asyncio
async def test_a_refused_capability_removes_nothing(tmp_path):
    ctx, tracker = _context(tmp_path)
    await _stored(ctx)
    entry = ctx.store.model_image_dir(MANIFEST) / store_module.MODEL_IMAGE_ENTRY
    entry.write_text(entry.read_text().replace(REPO, "org/other"))
    tracker.consume_model_ensure_capability.side_effect = httpx.HTTPStatusError(
        "403", request=httpx.Request("POST", "https://v"), response=httpx.Response(403)
    )
    assert (await _open(ctx)).status_code == 403
    assert ctx.store.model_image_entry(MANIFEST) is not None


@pytest.mark.asyncio
async def test_uploads_need_the_grant_and_one_geometry(tmp_path):
    ctx, _tracker = _context(tmp_path)
    grant = (await _open(ctx)).json()["grant"]
    other, _ = ctx.model_image_grants.issue(OTHER)
    assert (await _upload(ctx, "")).status_code == 403
    assert (await _upload(ctx, other)).status_code == 403
    restarted = model_reads.ModelImageGrants("target")
    assert (await _upload(ctx, restarted.issue(MANIFEST)[0])).status_code == 403
    for kwargs in (
        {"tree": TREE + b"\0" * 4096},  # not the image's tree
        {"image": IMAGE + b"\0"},  # not whole blocks
        {"image": IMAGE[:4096], "tree": b""},  # one block
        {"root": "C" * 64},
        {"headers": {router.MODEL_IMAGE_IMAGE_BYTES_HEADER: "x"}},
        {"headers": {router.MODEL_IMAGE_TREE_BYTES_HEADER: str(len(TREE) + 1)}},
    ):
        response = await _upload(ctx, grant, **kwargs)
        assert response.status_code == 400, kwargs
    assert ctx.store.model_image_entry(MANIFEST) is None
    staging = ctx.store.model_images_root() / store_module.MODEL_IMAGE_STAGING
    assert not staging.exists() or not any(staging.iterdir())


@pytest.mark.asyncio
async def test_a_body_that_is_not_the_declared_parts_leaves_nothing(tmp_path):
    ctx, _tracker = _context(tmp_path)
    grant = (await _open(ctx)).json()["grant"]
    sent = {
        model_reads.IMAGE_GRANT_HEADER: grant,
        router.MODEL_IMAGE_IMAGE_BYTES_HEADER: str(len(IMAGE)),
        router.MODEL_IMAGE_TREE_BYTES_HEADER: str(len(TREE)),
        router.MODEL_IMAGE_ROOT_HASH_HEADER: ROOT,
    }
    async with _client(ctx) as client:
        for body in (IMAGE + TREE + b"x", IMAGE + TREE[:-1]):
            response = await client.put(f"/storage/model_image/{MANIFEST}", content=body, headers=sent)
            assert response.status_code == 400
    assert ctx.store.model_image_entry(MANIFEST) is None
    staging = ctx.store.model_images_root() / store_module.MODEL_IMAGE_STAGING
    assert not staging.exists() or not any(staging.iterdir())
    assert ctx._model_capacity_reservations == {}


@pytest.mark.asyncio
async def test_an_upload_that_stops_ends_and_gives_its_room_back(tmp_path, monkeypatch):
    """A machine that is stopped hard closes no connection. Slow is not stopped: the limit is on one
    wait, not on the upload."""
    monkeypatch.setattr(router, "MODEL_IMAGE_UPLOAD_IDLE_SECONDS", 2)
    ctx, _tracker = _context(tmp_path)
    grant = (await _open(ctx)).json()["grant"]

    async def stopped():
        yield IMAGE
        await asyncio.Event().wait()

    async with asyncio.timeout(30):
        assert (await _upload(ctx, grant, body=stopped())).status_code == 408
    assert ctx._model_capacity_reservations == ctx._model_capacity_protected == {}
    assert ctx.store.model_cache_bytes() == 0

    async def slow():
        for start in range(0, ENTRY_BYTES, 4096):
            await asyncio.sleep(0.8)
            yield (IMAGE + TREE)[start:start + 4096]

    assert (await _upload(ctx, grant, body=slow())).json()["stored"] is True
    assert ctx.store.model_image_entry(MANIFEST) is not None


@pytest.mark.asyncio
async def test_an_image_that_is_held_or_on_its_way_is_not_received_again(tmp_path):
    """Machines that build one model at the same time have the same image: one of them stores it,
    and the others take no room for it."""
    ctx, _tracker = _context(tmp_path)
    await _stored(ctx, OTHER)
    ctx.config.model_cache_max_bytes = ctx.store.model_cache_bytes() + ENTRY_BYTES + 1024
    resume = asyncio.Event()
    first = await _under_way(ctx, MANIFEST, resume)

    async def unread():
        raise AssertionError("the body is read")
        yield b""

    async def again():
        grant = (await _open(ctx)).json()["grant"]
        response = await _upload(ctx, grant, body=unread())
        assert response.status_code == 200, response.text
        return response.json()["stored"]

    assert [await again() for _ in range(7)] == 7 * [False]
    assert list(ctx._model_capacity_reservations.values()) == [len(TREE)]
    resume.set()
    assert (await first).json()["stored"] is True
    assert await again() is True
    assert ctx.store.model_image_entry(MANIFEST) and ctx.store.model_image_entry(OTHER)
    assert ctx.model_image_uploads == set() and ctx._model_capacity_reservations == {}


@pytest.mark.asyncio
async def test_after_an_upload_that_failed_the_same_image_is_received(tmp_path):
    ctx, _tracker = _context(tmp_path)
    grant = (await _open(ctx)).json()["grant"]

    async def short():
        yield IMAGE

    assert (await _upload(ctx, grant, body=short())).status_code == 400
    ctx.config.model_cache_max_bytes = 1
    assert (await _upload(ctx, grant)).status_code == 507
    ctx.config.model_cache_max_bytes = 1024**3
    assert ctx.store.model_image_entry(MANIFEST) is None and ctx.model_image_uploads == set()
    assert (await _upload(ctx, grant)).json()["stored"] is True
    assert ctx.store.model_image_entry(MANIFEST) is not None


def test_an_entry_inconsistent_with_its_files_is_not_held(tmp_path):
    ctx, _tracker = _context(tmp_path)
    staged = ctx.store.model_image_staging()
    (staged / "image.erofs").write_bytes(IMAGE)
    (staged / "image.verity").write_bytes(TREE)
    ctx.store.publish_model_image(
        MANIFEST, staged, {"root_hash": ROOT, "image_bytes": len(IMAGE), "tree_bytes": len(TREE),
                           "repo_id": REPO, "revision": COMMIT},
    )
    assert ctx.store.model_image_entry(MANIFEST)["root_hash"] == ROOT
    (ctx.store.model_image_dir(MANIFEST) / "image.verity").write_bytes(TREE + b"\0")
    assert ctx.store.model_image_entry(MANIFEST) is None
    assert ctx.store.open_model_image_part(MANIFEST, "image", ROOT) is None
    with pytest.raises(ValueError):
        ctx.store.model_image_dir("../" + MANIFEST[3:])


# --- budget and LRU --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_image_folder_is_named_like_a_repository_but_is_none(tmp_path):
    """A release without model images clears ``models--*`` folders only. Here the folder is no held
    model, its bytes count once, and an image is evicted on its own, never the folder."""
    ctx, _tracker = _context(tmp_path)
    await _stored(ctx, MANIFEST)
    await _stored(ctx, OTHER)
    root = ctx.store.model_images_root()
    assert root in list(root.parent.glob("models--*"))
    assert ctx.store.list_models() == []
    held = sum(path.stat().st_size for path in root.rglob("*") if path.is_file())
    assert ctx.store.model_cache_bytes() == held
    os.utime(root, (1, 1))
    _age(ctx, MANIFEST, 300)
    assert ctx.store.enforce_model_cache_budget(held - 1, 0) == [MANIFEST]
    assert ctx.store.model_image_entry(OTHER) is not None


def _age(ctx, manifest, seconds):
    marker = ctx.store.model_image_dir(manifest) / store_module.MODEL_IMAGE_ENTRY
    os.utime(marker, (time.time() - seconds, time.time() - seconds))


@pytest.mark.asyncio
async def test_a_new_image_evicts_the_least_recently_used_one_within_the_budget(tmp_path):
    ctx, _tracker = _context(tmp_path)
    await _stored(ctx, MANIFEST)
    await _stored(ctx, OTHER)
    held = ctx.store.model_cache_bytes()
    assert held >= 2 * ENTRY_BYTES
    # Room for two entries: the third evicts the older of the two.
    ctx.config.model_cache_max_bytes = held + 100
    _age(ctx, MANIFEST, 300)
    _age(ctx, OTHER, 600)
    await _open(ctx, MANIFEST)  # a hit refreshes its LRU marker
    await _stored(ctx, THIRD)
    assert ctx.store.model_image_entry(OTHER) is None
    assert ctx.store.model_image_entry(MANIFEST) is not None
    assert ctx.store.model_image_entry(THIRD) is not None
    assert ctx.store.model_cache_bytes() <= ctx.config.model_cache_max_bytes


@pytest.mark.asyncio
async def test_a_protected_image_is_never_evicted_and_an_image_beyond_the_budget_is_refused(tmp_path):
    ctx, _tracker = _context(tmp_path)
    await _stored(ctx, MANIFEST)
    await _stored(ctx, OTHER)
    ctx.config.model_cache_max_bytes = ctx.store.model_cache_bytes() + 100
    _age(ctx, OTHER, 600)
    # OTHER is the oldest but is being read: MANIFEST goes instead.
    await ctx.protect_model_capacity("reading", store_module.MODEL_IMAGE_PROTECT_PREFIX + OTHER)
    await _stored(ctx, THIRD)
    assert ctx.store.model_image_entry(OTHER) is not None
    assert ctx.store.model_image_entry(MANIFEST) is None
    await ctx.release_model_capacity("reading")
    # An image larger than the whole budget: 507, nothing stored, nothing evicted.
    ctx.config.model_cache_max_bytes = ENTRY_BYTES - 1
    grant = (await _open(ctx, MANIFEST)).json()["grant"]
    response = await _upload(ctx, grant, MANIFEST)
    assert response.status_code == 507
    assert ctx.store.model_image_entry(MANIFEST) is None
    assert ctx.store.model_image_entry(OTHER) is not None
    assert ctx.store.model_image_entry(THIRD) is not None
    assert ctx._model_capacity_reservations == {}


@pytest.mark.asyncio
async def test_the_percent_share_bounds_images_too(tmp_path, monkeypatch):
    ctx, _tracker = _context(tmp_path)
    ctx.config.model_cache_max_percent = 1
    monkeypatch.setattr(ctx.store, "disk_total_bytes", lambda: 100 * (ENTRY_BYTES + 1024))
    grant = (await _open(ctx)).json()["grant"]
    # 1 % of the volume holds one entry.
    assert (await _upload(ctx, grant)).status_code == 200
    _age(ctx, MANIFEST, 60)
    grant = (await _open(ctx, OTHER)).json()["grant"]
    assert (await _upload(ctx, grant, OTHER)).status_code == 200
    assert ctx.store.model_image_entry(MANIFEST) is None
    assert ctx.store.model_image_entry(OTHER) is not None


@pytest.mark.asyncio
async def test_an_upload_under_way_counts_once(tmp_path):
    """Its written part is in the cache already; only the rest is reserved."""
    ctx, _tracker = _context(tmp_path)
    ctx.config.model_cache_max_bytes = 2 * ENTRY_BYTES + 2048
    await _stored(ctx, THIRD)
    resume = asyncio.Event()
    first = await _under_way(ctx, MANIFEST, resume)
    # An image that cannot fit beside the one under way: refused, and nothing is evicted for it.
    grant = (await _open(ctx, OTHER)).json()["grant"]
    assert (await _upload(ctx, grant, OTHER, image=2 * IMAGE)).status_code == 507
    assert ctx.store.model_image_entry(THIRD) is not None
    # One that fits takes the place of the held one.
    assert (await _upload(ctx, grant, OTHER)).status_code == 200
    resume.set()
    assert (await first).status_code == 200
    assert ctx.store.model_image_entry(THIRD) is None
    assert ctx.store.model_image_entry(MANIFEST) and ctx.store.model_image_entry(OTHER)
    assert ctx._model_capacity_reservations == {}


@pytest.mark.asyncio
async def test_images_give_way_as_objects_grow(tmp_path, monkeypatch):
    """The heartbeat evicts the least recently used image until a tenth of the volume is free."""
    ctx, _tracker = _context(tmp_path)
    for age, manifest in ((300, MANIFEST), (200, OTHER), (100, THIRD)):
        await _stored(ctx, manifest)
        _age(ctx, manifest, age)
    ctx.config.model_cache_max_percent = 75
    volume, objects = 10 * ctx.store.model_cache_bytes(), 0
    monkeypatch.setattr(ctx.store, "disk_total_bytes", lambda: volume)
    monkeypatch.setattr(
        ctx.store, "disk_free_bytes", lambda: volume - ctx.store.model_cache_bytes() - objects
    )
    objects = volume * 8 // 10
    assert await ctx.enforce_model_cache_budget() == []
    objects += 1
    assert await ctx.enforce_model_cache_budget() == [MANIFEST]
    objects = volume
    assert await ctx.enforce_model_cache_budget() == [OTHER, THIRD]


@pytest.mark.asyncio
async def test_an_image_uploads_and_drops_hours_after_its_open(tmp_path, monkeypatch):
    """A long load: the image is uploaded after the download, build and check of the whole model."""
    ctx, _tracker = _context(tmp_path)
    opened_at = time.time()
    grant = (await _open(ctx)).json()["grant"]
    clock = SimpleNamespace(time=lambda: opened_at + 3.5 * 3600)
    monkeypatch.setattr(model_reads, "time", clock)
    assert (await _upload(ctx, grant)).status_code == 200
    assert ctx.store.model_image_entry(MANIFEST) is not None
    monkeypatch.setattr(model_reads, "time", SimpleNamespace(time=lambda: opened_at + 4 * 3600 + 1))
    assert (await _upload(ctx, grant)).status_code == 403


# --- the validator consume -------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_consume_presents_the_manifest_only_for_an_image(monkeypatch):
    sent = []

    class Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return None

        async def post(self, path, json=None):
            sent.append((path, json))
            return httpx.Response(200, json={"ok": True}, request=httpx.Request("POST", "https://v" + path))

    tracker = StorageTracker.__new__(StorageTracker)
    monkeypatch.setattr(tracker, "_client", lambda *args, **kwargs: Client(), raising=False)
    await tracker.consume_model_ensure_capability("cap", REQUEST_ID, REPO, COMMIT, COMMIT)
    await tracker.consume_model_ensure_capability(
        "cap", REQUEST_ID, REPO, COMMIT, COMMIT, manifest_sha256=MANIFEST
    )
    assert not {"manifest_sha256", "held"} & set(sent[0][1])
    assert (sent[1][1]["manifest_sha256"], sent[1][1]["held"]) == (MANIFEST, False)
    assert all(path == "/storage/model/capabilities/consume" for path, _ in sent)


def test_crash_left_image_uploads_are_removed_at_startup_and_entries_kept(tmp_path):
    ctx, _tracker = _context(tmp_path)
    staged = ctx.store.model_image_staging()
    (staged / "image.erofs").write_bytes(IMAGE)
    (staged / "image.verity").write_bytes(TREE)
    ctx.store.publish_model_image(
        MANIFEST, staged, {"root_hash": ROOT, "image_bytes": len(IMAGE), "tree_bytes": len(TREE),
                           "repo_id": REPO, "revision": COMMIT},
    )
    leftover = ctx.store.model_image_staging()
    (leftover / "image.erofs").write_bytes(IMAGE[:4096])
    assert ctx.store.model_cache_bytes() >= ENTRY_BYTES + 4096
    # The service's startup sweep (max age 0) removes the interrupted upload only.
    assert ctx.store.cleanup_model_staging(max_age_seconds=0) == 1
    assert not leftover.exists()
    assert ctx.store.model_image_entry(MANIFEST) is not None
