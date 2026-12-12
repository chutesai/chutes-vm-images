"""Content verification of model manifest files on the storage-node peer-fetch path.

Every manifest file is verified by content, so a peer cannot serve a size-matching tampered
config.json or tokenizer; a non-LFS file (a 40-hex git blob id) is checked against git's blob object
id. The strict flag (``full_hash_check``) cannot downgrade that check.
"""

import asyncio
import hashlib
import ssl
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from chutes_storage_node import integrity, models
from chutes_storage_node.store import ContentStore


def _git_blob_sha1(content: bytes) -> str:
    import hashlib

    h = hashlib.sha1(
        usedforsecurity=False
    )  # nosec B324 - test mirror of git's content-address
    h.update(f"blob {len(content)}\0".encode())
    h.update(content)
    return h.hexdigest()


def test_compute_git_blob_sha1_matches_known_empty_blob(tmp_path):
    """git's blob id for an empty file is a well-known constant: an independent check."""
    empty = tmp_path / "empty"
    empty.write_bytes(b"")
    assert (
        integrity.compute_git_blob_sha1(empty)
        == "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"
    )


def test_compute_git_blob_sha1_matches_reference(tmp_path):
    f = tmp_path / "config.json"
    content = b'{"model_type": "llama"}'
    f.write_bytes(content)
    assert integrity.compute_git_blob_sha1(f) == _git_blob_sha1(content)


def test_verify_file_nonlfs_is_content_checked_without_strict(tmp_path):
    f = tmp_path / "config.json"
    f.write_bytes(b"hello")
    # A same-size mutation can never pass by naming/size alone.
    assert integrity.verify_file(f, "0" * 40, 5, full_hash_check=False) is False


def test_verify_file_nonlfs_content_checked_with_strict(tmp_path):
    f = tmp_path / "config.json"
    content = b"hello"
    f.write_bytes(content)
    good = _git_blob_sha1(content)
    assert integrity.verify_file(f, good, len(content), full_hash_check=True) is True
    # Same size, different content -> strict must reject.
    f.write_bytes(b"world")
    assert integrity.verify_file(f, good, len(content), full_hash_check=True) is False


@pytest.mark.asyncio
async def test_verify_snapshot_hashes_files_off_the_event_loop(tmp_path, monkeypatch):
    commit = "f" * 40
    content = b"large-model-content"
    snapshot = tmp_path / "models--org--model" / "snapshots" / commit
    snapshot.mkdir(parents=True)
    (snapshot / "weights.bin").write_bytes(content)
    manifest = {
        "commit_hash": commit,
        "files": [
            {
                "path": "weights.bin",
                "is_lfs": True,
                "sha256": hashlib.sha256(content).hexdigest(),
                "size": len(content),
            }
        ],
    }

    async def _manifest(*_args, **_kwargs):
        return manifest

    main_thread = threading.get_ident()
    worker_threads = []
    original_verify_file = integrity.verify_file

    def _guarded_verify_file(*args, **kwargs):
        worker_threads.append(threading.get_ident())
        return original_verify_file(*args, **kwargs)

    monkeypatch.setattr(integrity, "fetch_repo_info", _manifest)
    monkeypatch.setattr(integrity, "verify_file", _guarded_verify_file)

    result = await integrity.verify_snapshot(
        "https://validator.test",
        "org/model",
        commit,
        str(tmp_path),
    )

    assert result["verified"] == 1
    assert worker_threads and all(thread != main_thread for thread in worker_threads)


def test_verify_file_lfs_rejects_same_size_corruption(tmp_path):
    import hashlib

    file_path = tmp_path / "weights.safetensors"
    original = b"same-size-original"
    file_path.write_bytes(original)
    expected = hashlib.sha256(original).hexdigest()
    assert integrity.verify_file(file_path, expected, len(original)) is True

    file_path.write_bytes(b"same-size-mutated!")
    assert file_path.stat().st_size == len(original)
    assert integrity.verify_file(file_path, expected, len(original)) is False


def test_manifest_files_keeps_underscore_prefixed_paths():
    manifest = {
        "files": [
            {
                "path": "__init__.py",
                "is_lfs": False,
                "blob_id": "a" * 40,
                "size": 1,
            }
        ]
    }
    assert "__init__.py" in integrity.manifest_files(manifest)


@pytest.mark.parametrize(
    "entry",
    [
        {"path": "config.json", "is_lfs": False, "blob_id": None, "size": 1},
        {"path": "config.json", "is_lfs": False, "blob_id": "a" * 39, "size": 1},
        {"path": "weights.bin", "is_lfs": True, "sha256": None, "size": 1},
        {"path": "weights.bin", "is_lfs": True, "sha256": "a" * 64, "size": -1},
    ],
)
def test_manifest_files_requires_exact_content_identity_and_size(entry):
    with pytest.raises(ValueError, match="exact content identity|exact size"):
        integrity.manifest_files({"files": [entry]})


@pytest.mark.parametrize(
    "path",
    [
        "/etc/passwd",
        "../weights.bin",
        "nested/../../weights.bin",
        r"nested\weights.bin",
        "weights.bin\x00suffix".replace("\x00", "\0"),
    ],
)
def test_manifest_files_rejects_escaping_paths_before_any_filesystem_join(path):
    with pytest.raises(ValueError, match="manifest file path"):
        integrity.manifest_files(
            {
                "files": [
                    {
                        "path": path,
                        "is_lfs": True,
                        "sha256": "a" * 64,
                        "size": 1,
                    }
                ]
            }
        )


def test_manifest_files_rejects_duplicate_paths():
    entry = {
        "path": "weights.bin",
        "is_lfs": True,
        "sha256": "a" * 64,
        "size": 1,
    }
    with pytest.raises(ValueError, match="duplicate path"):
        integrity.manifest_files({"files": [entry, dict(entry)]})


@pytest.mark.asyncio
async def test_pinned_manifest_channel_fails_without_ca():
    with pytest.raises(integrity.ManifestFetchError, match="pinned validator CA"):
        await integrity.fetch_repo_info(
            "https://validator.test",
            "org/model",
            "a" * 40,
            require_pinned=True,
        )


@pytest.mark.asyncio
async def test_cpu_mtls_manifest_channel_rejects_plaintext_validator():
    with pytest.raises(integrity.ManifestFetchError, match="HTTPS validator mTLS"):
        await integrity.fetch_repo_info(
            "http://validator.test",
            "org/model",
            "a" * 40,
            ca_path="/validator-ca.crt",
            cert_path="/server.crt",
            key_path="/server.key",
            require_pinned=True,
            require_mtls=True,
        )


class _ManifestResponse:
    def __init__(self, status):
        self.status = status

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return None

    async def json(self):
        return {"commit_hash": "a" * 40, "files": []}


class _ManifestSession:
    def __init__(self, result):
        self.result = result

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return None

    def get(self, *_args, **_kwargs):
        if isinstance(self.result, BaseException):
            raise self.result
        return self.result


@pytest.mark.asyncio
async def test_validator_manifest_http_500_fails_closed(monkeypatch):
    monkeypatch.setattr(
        integrity.aiohttp,
        "ClientSession",
        lambda **_kwargs: _ManifestSession(_ManifestResponse(500)),
    )
    with pytest.raises(integrity.ManifestFetchError, match="HTTP 500"):
        await integrity.fetch_repo_info(
            "http://validator.test",
            "org/model",
            "a" * 40,
        )


@pytest.mark.asyncio
async def test_validator_manifest_timeout_fails_closed(monkeypatch):
    monkeypatch.setattr(
        integrity.aiohttp,
        "ClientSession",
        lambda **_kwargs: _ManifestSession(integrity.aiohttp.ServerTimeoutError()),
    )
    with pytest.raises(integrity.ManifestFetchError, match="request failed"):
        await integrity.fetch_repo_info(
            "http://validator.test",
            "org/model",
            "a" * 40,
        )


@pytest.mark.asyncio
async def test_validator_ca_mismatch_fails_closed(monkeypatch):
    def _mismatched_ca(**_kwargs):
        raise ssl.SSLError("certificate verify failed")

    monkeypatch.setattr(integrity.ssl, "create_default_context", _mismatched_ca)
    with pytest.raises(integrity.ManifestFetchError, match="request failed"):
        await integrity.fetch_repo_info(
            "https://validator.test",
            "org/model",
            "a" * 40,
            ca_path="/wrong-validator-ca.crt",
            require_pinned=True,
        )


@pytest.mark.asyncio
async def test_blackholed_pinned_manifest_channel_fails_closed(monkeypatch):
    monkeypatch.setattr(
        integrity.ssl, "create_default_context", lambda **_kwargs: object()
    )
    monkeypatch.setattr(integrity.aiohttp, "TCPConnector", lambda **_kwargs: object())
    monkeypatch.setattr(
        integrity.aiohttp,
        "ClientSession",
        lambda **_kwargs: _ManifestSession(asyncio.TimeoutError()),
    )
    with pytest.raises(integrity.ManifestFetchError, match="request failed"):
        await integrity.fetch_repo_info(
            "https://blackhole.test",
            "org/model",
            "a" * 40,
            ca_path="/measured-validator-ca.crt",
            require_pinned=True,
        )


@pytest.mark.asyncio
async def test_verify_snapshot_strict_rejects_tampered_nonlfs(tmp_path, monkeypatch):
    commit = "a" * 40
    models_dir = tmp_path / "models"
    snap = models_dir / "models--org--name" / "snapshots" / commit
    snap.mkdir(parents=True)
    content = b'{"ok": true, "n": 1}'
    (snap / "config.json").write_bytes(content)

    manifest = {
        "commit_hash": commit,
        "files": [
            {
                "path": "config.json",
                "is_lfs": False,
                "blob_id": _git_blob_sha1(content),
                "size": len(content),
            }
        ],
    }

    async def _fake_fetch(*args, **kwargs):
        return manifest

    monkeypatch.setattr(integrity, "fetch_repo_info", _fake_fetch)

    # Strict verify passes for the untampered file.
    res = await integrity.verify_snapshot(
        "https://validator", "org/name", "main", str(models_dir), full_hash_check=True
    )
    assert res["verified"] == 1 and res["skipped"] == 0

    # Tamper the file to the same size -> strict verify must raise (size-only would have passed).
    (snap / "config.json").write_bytes(b'{"ok": false, "n": 9}')
    with pytest.raises(ValueError, match="Integrity mismatch"):
        await integrity.verify_snapshot(
            "https://validator",
            "org/name",
            "main",
            str(models_dir),
            full_hash_check=True,
        )
    # The flag cannot downgrade content verification.
    with pytest.raises(ValueError, match="Integrity mismatch"):
        await integrity.verify_snapshot(
            "https://validator",
            "org/name",
            "main",
            str(models_dir),
            full_hash_check=False,
        )


@pytest.mark.asyncio
async def test_hf_token_uses_header_and_manifest_cache_is_bounded(monkeypatch):
    requests = []

    class Response:
        status = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def json(self):
            return {"commit_hash": "a" * 40, "files": []}

    class Session:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        def get(self, url, **kwargs):
            requests.append((url, kwargs))
            return Response()

    integrity._repo_info_cache.clear()
    integrity._ref_commit_cache.clear()
    monkeypatch.setattr(integrity.aiohttp, "ClientSession", lambda **_kwargs: Session())
    secret = "hf_secret_that_must_not_reach_urls"

    await integrity.fetch_repo_info(
        "https://validator.test",
        "org/private",
        "main",
        hf_token=secret,
    )
    url, request = requests[-1]
    assert "hf_token" not in request["params"]
    assert request["headers"] == {"X-HF-Token": secret}
    assert secret not in f"{url}?{request['params']}"

    for index in range(integrity._REPO_INFO_CACHE_MAX_ENTRIES + 20):
        await integrity.fetch_repo_info(
            "https://validator.test",
            f"org/model-{index}",
            "main",
        )
    assert len(integrity._repo_info_cache) == integrity._REPO_INFO_CACHE_MAX_ENTRIES


@pytest.mark.asyncio
async def test_interrupted_peer_fetch_never_shadows_existing_snapshot(
    tmp_path, monkeypatch
):
    commit = "a" * 40
    first = b"package"
    second = b"weights"
    manifest = {
        "commit_hash": commit,
        "files": [
            {
                "path": "__init__.py",
                "is_lfs": False,
                "blob_id": _git_blob_sha1(first),
                "size": len(first),
            },
            {
                "path": "weights.bin",
                "is_lfs": False,
                "blob_id": _git_blob_sha1(second),
                "size": len(second),
            },
        ],
    }
    data_dir = tmp_path / "data"
    store = ContentStore(
        str(data_dir),
        str(data_dir / "models"),
        str(data_dir / "objects"),
    )
    existing = store.model_repo_dir("org/model") / "snapshots" / commit
    existing.mkdir(parents=True)
    (existing / "previous").write_bytes(b"still-valid")

    class _Content:
        def __init__(self, payload):
            self.payload = payload

        async def iter_chunked(self, _size):
            yield self.payload

    class _Response:
        def __init__(self, status, payload=b""):
            self.status = status
            self.content = _Content(payload)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

    class _Session:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        def get(self, _url, *, params, timeout):
            assert timeout.total == 3600
            if params["path"] == "__init__.py":
                return _Response(200, first)
            return _Response(503)

    async def _manifest(*_args, **_kwargs):
        return manifest

    tracker = SimpleNamespace(peer_cert=AsyncMock(return_value="peer-cert"))
    config = SimpleNamespace(
        api_base=lambda: "https://validator.test",
        ca_path="/validator-ca.crt",
        cert_path="/server.crt",
        key_path="/server.key",
    )
    monkeypatch.setattr(integrity, "fetch_repo_info", _manifest)
    monkeypatch.setattr(models, "peer_client_ssl_context", lambda *_args: object())
    monkeypatch.setattr(models.aiohttp, "TCPConnector", lambda **_kwargs: object())
    monkeypatch.setattr(models.aiohttp, "ClientSession", lambda **_kwargs: _Session())

    fetched = await models._fetch_from_peer(
        config,
        tracker,
        store,
        {"server_id": "peer", "host": "peer.test", "port": 8445},
        "org/model",
        commit,
    )

    assert fetched is False
    assert (existing / "previous").read_bytes() == b"still-valid"
    staging = data_dir / "models" / ".chutefs-model-staging"
    assert not staging.exists() or not any(staging.iterdir())


@pytest.mark.asyncio
async def test_cancelled_peer_fetch_cleans_its_unpublished_stage(tmp_path, monkeypatch):
    commit = "b" * 40
    payload = b"peer-bytes"
    manifest = {
        "commit_hash": commit,
        "files": [
            {
                "path": "weights.bin",
                "is_lfs": True,
                "sha256": hashlib.sha256(payload).hexdigest(),
                "size": len(payload),
            }
        ],
    }
    data_dir = tmp_path / "data"
    store = ContentStore(
        str(data_dir),
        str(data_dir / "models"),
        str(data_dir / "objects"),
    )
    started = asyncio.Event()
    never_finish = asyncio.Event()

    class _Content:
        async def iter_chunked(self, _size):
            started.set()
            await never_finish.wait()
            yield payload

    class _Response:
        status = 200
        content = _Content()

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

    class _Session:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        def get(self, _url, *, params, timeout):
            assert params["path"] == "weights.bin"
            assert timeout.total == 3600
            return _Response()

    async def _manifest(*_args, **_kwargs):
        return manifest

    tracker = SimpleNamespace(peer_cert=AsyncMock(return_value="peer-cert"))
    config = SimpleNamespace(
        api_base=lambda: "https://validator.test",
        ca_path="/validator-ca.crt",
        cert_path="/server.crt",
        key_path="/server.key",
    )
    monkeypatch.setattr(integrity, "fetch_repo_info", _manifest)
    monkeypatch.setattr(models, "peer_client_ssl_context", lambda *_args: object())
    monkeypatch.setattr(models.aiohttp, "TCPConnector", lambda **_kwargs: object())
    monkeypatch.setattr(models.aiohttp, "ClientSession", lambda **_kwargs: _Session())
    task = asyncio.create_task(
        models._fetch_from_peer(
            config,
            tracker,
            store,
            {"server_id": "peer", "host": "peer.test", "port": 8445},
            "org/model",
            commit,
        )
    )
    await asyncio.wait_for(started.wait(), timeout=2)

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    staging = data_dir / "models" / ".chutefs-model-staging"
    assert not staging.exists() or not any(staging.iterdir())
    assert not store.has_model("org/model", commit)


@pytest.mark.parametrize(
    "phase",
    ("_write_peer_chunk", "_sync_and_close_peer_file"),
    ids=("write", "fsync"),
)
@pytest.mark.asyncio
async def test_peer_model_write_and_fsync_are_responsive_and_drain_on_cancel(
    tmp_path, monkeypatch, phase
):
    commit = "c" * 40
    payload = b"peer model bytes"
    manifest = {
        "commit_hash": commit,
        "files": [
            {
                "path": "weights.bin",
                "is_lfs": True,
                "sha256": hashlib.sha256(payload).hexdigest(),
                "size": len(payload),
            }
        ],
    }
    data_dir = tmp_path / "data"
    store = ContentStore(
        str(data_dir),
        str(data_dir / "models"),
        str(data_dir / "objects"),
    )

    class _Content:
        async def iter_chunked(self, _size):
            yield payload

    class _Response:
        status = 200
        content = _Content()

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

    class _Session:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        def get(self, _url, *, params, timeout):
            assert params["path"] == "weights.bin"
            assert timeout.total == 3600
            return _Response()

    async def _manifest(*_args, **_kwargs):
        return manifest

    tracker = SimpleNamespace(peer_cert=AsyncMock(return_value="peer-cert"))
    config = SimpleNamespace(
        api_base=lambda: "https://validator.test",
        ca_path="/validator-ca.crt",
        cert_path="/server.crt",
        key_path="/server.key",
    )
    monkeypatch.setattr(integrity, "fetch_repo_info", _manifest)
    monkeypatch.setattr(models, "peer_client_ssl_context", lambda *_args: object())
    monkeypatch.setattr(models.aiohttp, "TCPConnector", lambda **_kwargs: object())
    monkeypatch.setattr(models.aiohttp, "ClientSession", lambda **_kwargs: _Session())

    worker_started = threading.Event()
    release_worker = threading.Event()
    worker_finished = threading.Event()
    worker_threads = []
    main_thread = threading.get_ident()
    original = getattr(models, phase)

    def _blocking_operation(*args):
        worker_threads.append(threading.get_ident())
        worker_started.set()
        assert release_worker.wait(timeout=5)
        try:
            return original(*args)
        finally:
            worker_finished.set()

    monkeypatch.setattr(models, phase, _blocking_operation)
    task = asyncio.create_task(
        models._fetch_from_peer(
            config,
            tracker,
            store,
            {"server_id": "peer", "host": "peer.test", "port": 8445},
            "org/model",
            commit,
        )
    )
    assert await asyncio.to_thread(worker_started.wait, 2)
    assert worker_threads and all(thread != main_thread for thread in worker_threads)

    heartbeat = asyncio.Event()
    asyncio.get_running_loop().call_later(0.01, heartbeat.set)
    await asyncio.wait_for(heartbeat.wait(), timeout=0.5)

    task.cancel()
    await asyncio.sleep(0.05)
    assert not task.done()
    assert not worker_finished.is_set()

    release_worker.set()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert worker_finished.is_set()
    staging = data_dir / "models" / ".chutefs-model-staging"
    assert not staging.exists() or not any(staging.iterdir())
    assert not store.has_model("org/model", commit)


def test_model_destination_tree_is_durable_before_atomic_publication(
    tmp_path, monkeypatch
):
    data_dir = tmp_path / "data"
    store = ContentStore(
        str(data_dir),
        str(data_dir / "models"),
        str(data_dir / "objects"),
    )
    commit = "c" * 40
    stage = store.model_staging_snapshot("org/model", commit, "attempt")
    store.ensure_directory_durable(stage)
    (stage / "weights.bin").write_bytes(b"verified")
    snapshots = store.model_repo_dir("org/model") / "snapshots"
    durable_calls = []
    original = store.ensure_directory_durable

    def _record_durable(path):
        original(path)
        durable_calls.append(Path(path))

    monkeypatch.setattr(store, "ensure_directory_durable", _record_durable)
    store.promote_model_snapshot("org/model", commit, stage)

    assert snapshots in durable_calls
    assert (snapshots / commit / "weights.bin").read_bytes() == b"verified"


def test_model_promotion_atomically_repairs_only_requested_revision(tmp_path):
    data_dir = tmp_path / "data"
    store = ContentStore(
        str(data_dir),
        str(data_dir / "models"),
        str(data_dir / "objects"),
    )
    commit = "a" * 40
    other_commit = "b" * 40
    repo = store.model_repo_dir("org/model")
    current = repo / "snapshots" / commit
    other = repo / "snapshots" / other_commit
    current.mkdir(parents=True)
    other.mkdir(parents=True)
    (current / "weights.bin").write_bytes(b"corrupt-old")
    (other / "weights.bin").write_bytes(b"unrelated")
    stage = store.model_staging_snapshot("org/model", commit, "attempt")
    stage.mkdir(parents=True)
    (stage / "weights.bin").write_bytes(b"verified-new")

    promoted = store.promote_model_snapshot("org/model", commit, stage)

    assert promoted == current
    assert (current / "weights.bin").read_bytes() == b"verified-new"
    assert (other / "weights.bin").read_bytes() == b"unrelated"
    staging_root = Path(store.models_dir) / ".chutefs-model-staging"
    assert not staging_root.exists() or not any(staging_root.iterdir())


def test_model_promotion_does_not_follow_replaced_snapshot_symlink(tmp_path):
    data_dir = tmp_path / "data"
    store = ContentStore(
        str(data_dir),
        str(data_dir / "models"),
        str(data_dir / "objects"),
    )
    commit = "c" * 40
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "sentinel").write_bytes(b"untouched")
    final = store.model_repo_dir("org/model") / "snapshots" / commit
    final.parent.mkdir(parents=True)
    final.symlink_to(outside, target_is_directory=True)
    stage = store.model_staging_snapshot("org/model", commit, "attempt")
    stage.mkdir(parents=True)
    (stage / "weights.bin").write_bytes(b"verified-new")

    store.promote_model_snapshot("org/model", commit, stage)

    assert not final.is_symlink()
    assert (final / "weights.bin").read_bytes() == b"verified-new"
    assert (outside / "sentinel").read_bytes() == b"untouched"


def test_model_promotion_rejects_symlinked_snapshots_component(tmp_path):
    data_dir = tmp_path / "data"
    store = ContentStore(
        str(data_dir),
        str(data_dir / "models"),
        str(data_dir / "objects"),
    )
    commit = "7" * 40
    repo = Path(store.models_dir) / "models--org--model"
    repo.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "sentinel").write_bytes(b"untouched")
    (repo / "snapshots").symlink_to(outside, target_is_directory=True)
    stage = store.model_staging_snapshot("org/model", commit, "attempt")
    stage.mkdir(parents=True)
    (stage / "weights.bin").write_bytes(b"verified-new")

    with pytest.raises(ValueError, match="snapshots directory"):
        store.promote_model_snapshot("org/model", commit, stage)

    assert (outside / "sentinel").read_bytes() == b"untouched"
    assert not (outside / commit).exists()
    assert (stage / "weights.bin").read_bytes() == b"verified-new"


@pytest.mark.asyncio
async def test_failed_hf_repair_preserves_requested_and_unrelated_model_revisions(
    tmp_path, monkeypatch
):
    data_dir = tmp_path / "data"
    store = ContentStore(
        str(data_dir),
        str(data_dir / "models"),
        str(data_dir / "objects"),
    )
    requested_commit = "e" * 40
    other_commit = "f" * 40
    repo = store.model_repo_dir("org/model")
    current = repo / "snapshots" / requested_commit
    other = repo / "snapshots" / other_commit
    current.mkdir(parents=True)
    other.mkdir(parents=True)
    (current / "weights.bin").write_bytes(b"keep-current")
    (other / "weights.bin").write_bytes(b"keep-other")
    config = SimpleNamespace(
        server_id="storage-target",
        models_dir=str(data_dir / "models"),
        min_free_disk_gb=0,
        model_cache_max_bytes=1024**3,
    )
    tracker = SimpleNamespace(model_peers=AsyncMock(return_value=[]))

    def _failed_download(*_args, **_kwargs):
        raise RuntimeError("download failed")

    monkeypatch.setattr(models, "_hf_snapshot_download", _failed_download)

    assert not await models.ensure_model(
        config,
        store,
        tracker,
        "org/model",
        requested_commit,
    )
    assert (current / "weights.bin").read_bytes() == b"keep-current"
    assert (other / "weights.bin").read_bytes() == b"keep-other"
    staging = Path(store.models_dir) / ".chutefs-model-staging"
    assert not staging.exists() or not any(staging.iterdir())


@pytest.mark.asyncio
async def test_hf_repair_verifies_private_stage_then_atomically_promotes_one_revision(
    tmp_path, monkeypatch
):
    requested_commit = "9" * 40
    other_commit = "8" * 40
    replacement = b"verified-replacement"
    manifest = {
        "commit_hash": requested_commit,
        "files": [
            {
                "path": "weights.bin",
                "is_lfs": True,
                "sha256": hashlib.sha256(replacement).hexdigest(),
                "size": len(replacement),
            }
        ],
    }
    data_dir = tmp_path / "data"
    store = ContentStore(
        str(data_dir),
        str(data_dir / "models"),
        str(data_dir / "objects"),
    )
    repo = store.model_repo_dir("org/model")
    current = repo / "snapshots" / requested_commit
    other = repo / "snapshots" / other_commit
    current.mkdir(parents=True)
    other.mkdir(parents=True)
    (current / "weights.bin").write_bytes(b"corrupt-old-revision")
    (other / "weights.bin").write_bytes(b"unrelated")
    config = SimpleNamespace(
        server_id="storage-target",
        models_dir=str(data_dir / "models"),
        min_free_disk_gb=0,
        model_cache_max_bytes=1024**3,
        api_base=lambda: "https://validator.test",
        ca_path="/validator-ca.crt",
        cert_path="/server.crt",
        key_path="/server.key",
    )
    tracker = SimpleNamespace(model_peers=AsyncMock(return_value=[]))
    download_destinations = []

    async def _manifest(*_args, **_kwargs):
        return manifest

    def _materialize(_repo_id, revision, local_dir):
        assert revision == requested_commit
        destination = Path(local_dir)
        download_destinations.append(destination)
        (destination / "weights.bin").write_bytes(replacement)
        assert destination != current
        assert (current / "weights.bin").read_bytes() == b"corrupt-old-revision"

    monkeypatch.setattr(integrity, "fetch_repo_info", _manifest)
    monkeypatch.setattr(models, "_hf_snapshot_download", _materialize)

    assert await models.ensure_model(
        config, store, tracker, "org/model", requested_commit
    )
    assert download_destinations
    assert (current / "weights.bin").read_bytes() == replacement
    assert (other / "weights.bin").read_bytes() == b"unrelated"
    staging = Path(store.models_dir) / ".chutefs-model-staging"
    assert not staging.exists() or not any(staging.iterdir())


def _prepare_hf_fsync_repair(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    store = ContentStore(
        str(data_dir),
        str(data_dir / "models"),
        str(data_dir / "objects"),
    )
    requested_commit = "4" * 40
    other_commit = "5" * 40
    repo = store.model_repo_dir("org/model")
    current = repo / "snapshots" / requested_commit
    other = repo / "snapshots" / other_commit
    current.mkdir(parents=True)
    other.mkdir(parents=True)
    (current / "weights.bin").write_bytes(b"keep-current")
    (other / "weights.bin").write_bytes(b"keep-other")
    config = SimpleNamespace(
        server_id="storage-target",
        models_dir=str(data_dir / "models"),
        min_free_disk_gb=0,
        model_cache_max_bytes=1024**3,
    )
    tracker = SimpleNamespace(model_peers=AsyncMock(return_value=[]))
    verification_complete = threading.Event()

    async def _not_verified(*_args, **_kwargs):
        return False

    async def _verified_stage(*_args, **_kwargs):
        verification_complete.set()

    def _materialize(_repo_id, revision, local_dir):
        assert revision == requested_commit
        destination = Path(local_dir)
        (destination / "nested").mkdir()
        (destination / "nested" / "weights.bin").write_bytes(b"replacement")
        metadata = destination / ".cache" / "huggingface" / "download"
        metadata.mkdir(parents=True)
        (metadata / "weights.bin.metadata").write_bytes(b"metadata")

    monkeypatch.setattr(models, "_verify_local", _not_verified)
    monkeypatch.setattr(models, "_verify_staged_snapshot", _verified_stage)
    monkeypatch.setattr(models, "_hf_snapshot_download", _materialize)
    return (
        store,
        config,
        tracker,
        requested_commit,
        current,
        other,
        verification_complete,
    )


def test_hf_staged_tree_fsync_order_includes_hidden_cache(tmp_path, monkeypatch):
    snapshot = tmp_path / "snapshot"
    (snapshot / "nested").mkdir(parents=True)
    metadata = snapshot / ".cache" / "huggingface" / "download"
    metadata.mkdir(parents=True)
    (snapshot / "z.bin").write_bytes(b"z")
    (snapshot / "nested" / "a.bin").write_bytes(b"a")
    (metadata / "z.metadata").write_bytes(b"metadata")
    calls = []

    def _relative(path):
        return Path(path).relative_to(snapshot).as_posix()

    monkeypatch.setattr(
        models,
        "_fsync_regular_file",
        lambda path: calls.append(("file", _relative(path))),
    )
    monkeypatch.setattr(
        models,
        "_fsync_directory",
        lambda path: calls.append(("directory", _relative(path))),
    )

    models._fsync_staged_tree(snapshot)

    assert calls == [
        ("file", ".cache/huggingface/download/z.metadata"),
        ("file", "nested/a.bin"),
        ("file", "z.bin"),
        ("directory", ".cache/huggingface/download"),
        ("directory", ".cache/huggingface"),
        ("directory", ".cache"),
        ("directory", "nested"),
        ("directory", "."),
    ]


async def _assert_hf_fsync_failure_preserves_live_revisions(
    tmp_path, monkeypatch, failure_boundary
):
    (
        store,
        config,
        tracker,
        requested_commit,
        current,
        other,
        verification_complete,
    ) = _prepare_hf_fsync_repair(tmp_path, monkeypatch)
    promotion_calls = []
    original_promote = store.promote_model_snapshot

    def _record_promotion(*args, **kwargs):
        promotion_calls.append((args, kwargs))
        return original_promote(*args, **kwargs)

    def _fail_fsync(path):
        assert verification_complete.is_set()
        raise OSError(f"injected staged {failure_boundary} fsync failure: {path}")

    monkeypatch.setattr(store, "promote_model_snapshot", _record_promotion)
    monkeypatch.setattr(
        models,
        "_fsync_regular_file" if failure_boundary == "file" else "_fsync_directory",
        _fail_fsync,
    )

    assert not await models.ensure_model(
        config, store, tracker, "org/model", requested_commit
    )
    assert promotion_calls == []
    assert (current / "weights.bin").read_bytes() == b"keep-current"
    assert (other / "weights.bin").read_bytes() == b"keep-other"
    staging = Path(store.models_dir) / ".chutefs-model-staging"
    assert not staging.exists() or not any(staging.iterdir())


@pytest.mark.asyncio
async def test_hf_staged_file_fsync_failure_preserves_all_live_revisions(
    tmp_path, monkeypatch
):
    await _assert_hf_fsync_failure_preserves_live_revisions(
        tmp_path, monkeypatch, "file"
    )


@pytest.mark.asyncio
async def test_hf_staged_directory_fsync_failure_preserves_all_live_revisions(
    tmp_path, monkeypatch
):
    await _assert_hf_fsync_failure_preserves_live_revisions(
        tmp_path, monkeypatch, "directory"
    )


@pytest.mark.asyncio
async def test_cancelled_hf_stage_fsync_drains_before_cleanup_and_reservation_release(
    tmp_path, monkeypatch
):
    (
        store,
        config,
        tracker,
        requested_commit,
        current,
        other,
        verification_complete,
    ) = _prepare_hf_fsync_repair(tmp_path, monkeypatch)
    fsync_started = threading.Event()
    release_fsync = threading.Event()
    cleanup_started = threading.Event()
    reservation_released = asyncio.Event()
    original_discard = store.discard_model_staging

    def _blocking_fsync(_path):
        assert verification_complete.is_set()
        fsync_started.set()
        assert release_fsync.wait(timeout=5)

    def _record_cleanup(snapshot):
        cleanup_started.set()
        return original_discard(snapshot)

    async def _owned_attempt():
        try:
            return await models.ensure_model(
                config, store, tracker, "org/model", requested_commit
            )
        finally:
            reservation_released.set()

    monkeypatch.setattr(models, "_fsync_regular_file", _blocking_fsync)
    monkeypatch.setattr(store, "discard_model_staging", _record_cleanup)
    task = asyncio.create_task(_owned_attempt())
    assert await asyncio.to_thread(fsync_started.wait, 2)

    task.cancel()
    await asyncio.sleep(0.05)
    assert not task.done()
    assert not cleanup_started.is_set()
    assert not reservation_released.is_set()
    assert (current / "weights.bin").read_bytes() == b"keep-current"
    assert (other / "weights.bin").read_bytes() == b"keep-other"

    release_fsync.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert cleanup_started.is_set()
    assert reservation_released.is_set()
    assert (current / "weights.bin").read_bytes() == b"keep-current"
    assert (other / "weights.bin").read_bytes() == b"keep-other"
    staging = Path(store.models_dir) / ".chutefs-model-staging"
    assert not staging.exists() or not any(staging.iterdir())


def test_model_promotion_rolls_back_atomic_exchange_when_fsync_fails(
    tmp_path, monkeypatch
):
    data_dir = tmp_path / "data"
    store = ContentStore(
        str(data_dir),
        str(data_dir / "models"),
        str(data_dir / "objects"),
    )
    commit = "d" * 40
    final = store.model_repo_dir("org/model") / "snapshots" / commit
    final.mkdir(parents=True)
    (final / "weights.bin").write_bytes(b"old")
    stage = store.model_staging_snapshot("org/model", commit, "attempt")
    stage.mkdir(parents=True)
    (stage / "weights.bin").write_bytes(b"new")
    original_fsync = store._fsync_directory
    failed = False

    def _fail_first_final_parent(path):
        nonlocal failed
        if Path(path) == final.parent and not failed:
            failed = True
            raise OSError("injected fsync failure")
        return original_fsync(path)

    monkeypatch.setattr(store, "_fsync_directory", _fail_first_final_parent)

    with pytest.raises(OSError, match="injected fsync failure"):
        store.promote_model_snapshot("org/model", commit, stage)

    assert (final / "weights.bin").read_bytes() == b"old"
    assert (stage / "weights.bin").read_bytes() == b"new"


@pytest.mark.asyncio
async def test_capacity_plan_reserves_only_missing_bytes_for_verified_cache_hit(
    tmp_path, monkeypatch
):
    commit = "d" * 40
    content = b"verified-cache-hit"
    manifest = {
        "commit_hash": commit,
        "files": [
            {
                "path": "weights.bin",
                "is_lfs": True,
                "sha256": hashlib.sha256(content).hexdigest(),
                "size": len(content),
            }
        ],
    }
    data_dir = tmp_path / "data"
    store = ContentStore(
        str(data_dir),
        str(data_dir / "models"),
        str(data_dir / "objects"),
    )
    snapshot = store.model_repo_dir("org/model") / "snapshots" / commit
    snapshot.mkdir(parents=True)
    (snapshot / "weights.bin").write_bytes(content)

    async def _manifest(*_args, **_kwargs):
        return manifest

    monkeypatch.setattr(integrity, "fetch_repo_info", _manifest)
    config = SimpleNamespace(
        api_base=lambda: "https://validator.test",
        models_dir=str(data_dir / "models"),
        ca_path="/validator-ca.crt",
        cert_path="/server.crt",
        key_path="/server.key",
    )

    missing, reclaimable, cache_hit = await models.model_capacity_requirement(
        config,
        store,
        "org/model",
        commit,
    )
    assert (missing, reclaimable, cache_hit) == (0, 0, True)

    (snapshot / "weights.bin").write_bytes(b"x" * len(content))
    missing, reclaimable, cache_hit = await models.model_capacity_requirement(
        config,
        store,
        "org/model",
        commit,
    )
    assert missing == len(content)
    assert reclaimable == 0
    assert cache_hit is False


def test_advancing_and_slashed_model_refs_update_atomically_without_changing_holdings(
    tmp_path,
):
    data_dir = tmp_path / "data"
    store = ContentStore(
        str(data_dir),
        str(data_dir / "models"),
        str(data_dir / "objects"),
    )
    first_commit = "1" * 40
    second_commit = "2" * 40
    for commit, payload in ((first_commit, b"first"), (second_commit, b"second")):
        snapshot = store.model_repo_dir("org/model") / "snapshots" / commit
        snapshot.mkdir(parents=True, exist_ok=True)
        (snapshot / "__metadata__.json").write_bytes(payload)

    first_ref = store.write_model_ref("org/model", "feature/release", first_commit)
    assert first_ref.read_text() == first_commit
    second_ref = store.write_model_ref("org/model", "feature/release", second_commit)

    assert second_ref == first_ref
    assert second_ref.read_text() == second_commit
    assert not list(second_ref.parent.glob("*.tmp"))
    assert {
        (repo_id, revision) for repo_id, revision, _size in store.list_models()
    } == {
        ("org/model", first_commit),
        ("org/model", second_commit),
    }


@pytest.mark.asyncio
async def test_cancelled_hf_download_waits_for_worker_then_cleans_private_stage(
    tmp_path, monkeypatch
):
    data_dir = tmp_path / "data"
    store = ContentStore(
        str(data_dir),
        str(data_dir / "models"),
        str(data_dir / "objects"),
    )
    commit = "6" * 40
    current = store.model_repo_dir("org/model") / "snapshots" / commit
    current.mkdir(parents=True)
    (current / "weights.bin").write_bytes(b"current-remains-visible")
    config = SimpleNamespace(
        server_id="storage-target",
        models_dir=str(data_dir / "models"),
        min_free_disk_gb=0,
        model_cache_max_bytes=1024**3,
    )
    tracker = SimpleNamespace(model_peers=AsyncMock(return_value=[]))
    started = threading.Event()
    release = threading.Event()

    async def _not_verified(*_args, **_kwargs):
        return False

    def _blocking_download(_repo_id, _revision, local_dir):
        (Path(local_dir) / "partial.bin").write_bytes(b"partial")
        started.set()
        assert release.wait(timeout=5)

    monkeypatch.setattr(models, "_verify_local", _not_verified)
    monkeypatch.setattr(models, "_hf_snapshot_download", _blocking_download)
    task = asyncio.create_task(
        models.ensure_model(config, store, tracker, "org/model", commit)
    )
    assert await asyncio.to_thread(started.wait, 2)

    task.cancel()
    await asyncio.sleep(0.05)
    assert not task.done()
    assert (current / "weights.bin").read_bytes() == b"current-remains-visible"

    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    staging = Path(store.models_dir) / ".chutefs-model-staging"
    assert not staging.exists() or not any(staging.iterdir())
    assert (current / "weights.bin").read_bytes() == b"current-remains-visible"


def test_startup_model_staging_cleanup_removes_only_unpublished_attempts(tmp_path):
    data_dir = tmp_path / "data"
    store = ContentStore(
        str(data_dir),
        str(data_dir / "models"),
        str(data_dir / "objects"),
    )
    commit = "5" * 40
    published = store.model_repo_dir("org/model") / "snapshots" / commit
    published.mkdir(parents=True)
    (published / "weights.bin").write_bytes(b"published")
    staged = store.model_staging_snapshot("org/model", commit, "crash-left")
    staged.mkdir(parents=True)
    (staged / "partial.bin").write_bytes(b"partial")

    assert store.cleanup_model_staging(max_age_seconds=0) == 1
    assert (published / "weights.bin").read_bytes() == b"published"
    staging = Path(store.models_dir) / ".chutefs-model-staging"
    assert not staging.exists() or not any(staging.iterdir())
