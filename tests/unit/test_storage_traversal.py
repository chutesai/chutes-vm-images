"""ChuteFS storage-node path-traversal guards.

GET /storage/model/file is unauthenticated and runs as root inside the storage guest, so a
traversal through repo_id, revision or path must not escape the store's models_dir.
"""

from pathlib import Path

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from chutes_storage_node import integrity
from chutes_storage_node.store import ContentStore


def _store(tmp_path) -> ContentStore:
    data = tmp_path / "chutefs"
    return ContentStore(str(data), str(data / "models"), str(data / "objects"))


def _seed_repo(
    store: ContentStore, repo_id: str, commit: str, revision: str = "main"
) -> None:
    """Lay down a realistic HF cache layout: models--org--name/snapshots/<commit>/... + refs/<rev>."""
    repo_folder = f"models--{repo_id.replace('/', '--')}"
    models_dir = Path(store.models_dir)
    snap = models_dir / repo_folder / "snapshots" / commit
    (snap / "sub").mkdir(parents=True, exist_ok=True)
    (snap / "config.json").write_text('{"ok": true}')
    (snap / "sub" / "tokenizer.json").write_text("{}")
    refs = models_dir / repo_folder / "refs"
    refs.mkdir(parents=True, exist_ok=True)
    (refs / revision).write_text(commit)


# --- resolver / store layer --------------------------------------------------------------------


def test_legit_repo_revision_subdir_resolves(tmp_path):
    store = _store(tmp_path)
    _seed_repo(store, "org/name", commit="abc123")
    top = store.model_file("org/name", "main", "config.json")
    assert top is not None and top.read_text() == '{"ok": true}'
    nested = store.model_file("org/name", "main", "sub/tokenizer.json")
    assert nested is not None and nested.name == "tokenizer.json"


def test_direct_snapshot_revision_resolves(tmp_path):
    """A peer-fetch writes straight to snapshots/<revision>; that layout must resolve too."""
    store = _store(tmp_path)
    repo_folder = "models--org--name"
    snap = Path(store.models_dir) / repo_folder / "snapshots" / "main"
    snap.mkdir(parents=True, exist_ok=True)
    (snap / "config.json").write_text("x")
    assert store.model_file("org/name", "main", "config.json") is not None


def test_traversal_via_revision_blocked(tmp_path):
    store = _store(tmp_path)
    _seed_repo(store, "org/name", commit="abc123")
    assert store.model_file("org/name", "../../../../../../etc", "passwd") is None


def test_traversal_via_repo_id_blocked(tmp_path):
    store = _store(tmp_path)
    assert store.model_file("../../../../etc", "main", "passwd") is None


def test_traversal_via_path_blocked(tmp_path):
    store = _store(tmp_path)
    _seed_repo(store, "org/name", commit="abc123")
    assert store.model_file("org/name", "main", "../../../../../../etc/passwd") is None


def test_absolute_path_blocked(tmp_path):
    store = _store(tmp_path)
    _seed_repo(store, "org/name", commit="abc123")
    assert store.model_file("org/name", "main", "/etc/passwd") is None


def test_resolve_snapshot_dir_rejects_traversal(tmp_path):
    store = _store(tmp_path)
    with pytest.raises(ValueError):
        integrity.resolve_snapshot_dir(store.models_dir, "org/name", "../../etc")
    with pytest.raises(ValueError):
        integrity.resolve_snapshot_dir(store.models_dir, "../../etc", "main")


def test_assert_safe_model_ref():
    integrity.assert_safe_model_ref("org/name", "main", "sub/dir/file.bin")
    integrity.assert_safe_model_ref("org/name", "feature/branch-rev", None)
    for bad in [
        ("org/name", "../etc", None),
        ("../org", "main", None),
        ("a/b/c", "main", None),  # repo_id must be at most org/name
        ("org/name", "main", "../x"),
        ("org/name", "main", "/abs"),
        ("org\\name", "main", None),
        ("org/name", "ma\x00in", None),
    ]:
        with pytest.raises(ValueError):
            integrity.assert_safe_model_ref(*bad)


# --- router edge validation --------------------------------------------------------------------


def _build_model_file_app(store: ContentStore) -> FastAPI:
    """A tiny app mounting only the model_file route logic under test (edge validation + resolve)."""
    app = FastAPI()

    @app.get("/storage/model/file")
    async def model_file(repo_id: str, path: str, revision: str = "main"):
        from fastapi import HTTPException, status

        try:
            integrity.assert_safe_model_ref(repo_id, revision, path)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
            )
        target = store.model_file(repo_id, revision, path)
        if target is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="File not held."
            )
        return {"path": str(target)}

    return app


@pytest.mark.asyncio
async def test_router_rejects_traversal_400(tmp_path):
    store = _store(tmp_path)
    _seed_repo(store, "org/name", commit="abc123")
    app = _build_model_file_app(store)
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="https://test"
    ) as client:
        resp = await client.get(
            "/storage/model/file",
            params={
                "repo_id": "org/name",
                "revision": "../../../../etc",
                "path": "passwd",
            },
        )
        assert resp.status_code == 400
        ok = await client.get(
            "/storage/model/file",
            params={"repo_id": "org/name", "revision": "main", "path": "config.json"},
        )
        assert ok.status_code == 200


# --- object ids ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value",
    [
        "..",
        ".",
        "../etc",
        "a/b",
        "",
        "object-1",
        "9F0C6B3C-2F4C-4B8E-9D55-0A6F3C1E7B21",
        "9f0c6b3c2f4c4b8e9d550a6f3c1e7b21",
        "{9f0c6b3c-2f4c-4b8e-9d55-0a6f3c1e7b21}",
        "9f0c6b3c-2f4c-4b8e-9d55-0a6f3c1e7b21\n",
    ],
)
def test_object_paths_take_only_canonical_uuids(tmp_path, value):
    store = _store(tmp_path)
    good = "9f0c6b3c-2f4c-4b8e-9d55-0a6f3c1e7b21"
    with pytest.raises(ValueError, match="canonical UUID"):
        store.object_path(good, value)
    with pytest.raises(ValueError, match="canonical UUID"):
        store.object_path(value, good)
    with pytest.raises(ValueError, match="canonical UUID"):
        store.staging_path(value, good, "a" * 32)
    with pytest.raises(ValueError, match="canonical UUID"):
        store.erase_generation(good, value)


def test_a_canonical_uuid_names_its_object_path(tmp_path):
    store = _store(tmp_path)
    volume, obj = "9f0c6b3c-2f4c-4b8e-9d55-0a6f3c1e7b21", "3d6f1a2b-7c8e-4f90-a1b2-c3d4e5f60718"
    assert store.object_path(volume, obj) == Path(store.objects_dir) / volume / obj
