"""Model distribution for the ChuteFS storage node: ensure a repo@rev is present + verified.

Resolution order:
  1. already held + verifies against the validator manifest  -> done,
  2. fetch each manifest file from an attested PEER storage guest over TLS pinned to its
     validator-vouched attested certificate, verify,
  3. fall back to a direct HuggingFace snapshot_download, verify,
the service heartbeat then publishes the complete cache as an authoritative paged snapshot.
"""

from __future__ import annotations

import asyncio
import errno
import hashlib
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Dict, Optional
from uuid import uuid4

import aiohttp
from loguru import logger

from chutes_storage_node import integrity, model_reads
from chutes_storage_node.config import StorageNodeConfig
from chutes_storage_node.hf_download import snapshot_download_with_retry
from chutes_storage_node.peer_auth import peer_client_ssl_context
from chutes_storage_node.store import ContentStore
from chutes_storage_node.tracker import StorageTracker
from chutes_storage_node.worker import await_storage_worker


@dataclass
class _PeerFileState:
    file_handle: Optional[BinaryIO] = None


def _open_peer_file(path: Path, state: _PeerFileState) -> None:
    state.file_handle = open(path, "xb", buffering=0)


def _write_peer_chunk(state: _PeerFileState, chunk: bytes) -> None:
    if state.file_handle is None:
        raise RuntimeError("peer model staging file is not open")
    view = memoryview(chunk)
    while view:
        count = state.file_handle.write(view)
        if count is None or count <= 0:
            raise OSError(errno.EIO, "short peer model staging write")
        view = view[count:]


def _sync_and_close_peer_file(state: _PeerFileState) -> None:
    file_handle = state.file_handle
    if file_handle is None:
        raise RuntimeError("peer model staging file is not open")
    try:
        file_handle.flush()
        os.fsync(file_handle.fileno())
    finally:
        try:
            file_handle.close()
        finally:
            state.file_handle = None


def _close_peer_file(state: _PeerFileState) -> None:
    file_handle = state.file_handle
    state.file_handle = None
    if file_handle is not None:
        file_handle.close()


async def expected_model_bytes(
    config: StorageNodeConfig, repo_id: str, revision: str
) -> int:
    """Return the manifest-authoritative upper bound for one model download."""
    revision = integrity.immutable_revision(revision)
    repo_info = await integrity.fetch_repo_info(
        config.api_base(),
        repo_id,
        revision,
        ca_path=config.ca_path,
        require_pinned=True,
        cert_path=config.cert_path,
        key_path=config.key_path,
        require_mtls=True,
    )
    total = 0
    for _path, (_digest, size_bytes, _is_lfs) in integrity.manifest_files(
        repo_info
    ).items():
        if (
            not isinstance(size_bytes, int)
            or isinstance(size_bytes, bool)
            or size_bytes < 0
        ):
            raise ValueError("validator manifest contains an invalid model file size")
        total += size_bytes
    return total


async def model_capacity_requirement(
    config: StorageNodeConfig,
    store: ContentStore,
    repo_id: str,
    revision: str,
) -> tuple[int, int, bool]:
    """Return bytes to write, bytes reclaimed before writing, and verified-cache-hit state."""
    expected_size = await expected_model_bytes(config, repo_id, revision)
    if await await_storage_worker(
        store.has_model, repo_id, revision
    ) and await _verify_local(config, repo_id, revision):
        return 0, 0, True
    # Repair stages a full replacement while the current revision and every unrelated
    # revision remain readable, so none of the repository's bytes are reclaimable up front.
    return expected_size, 0, False


async def _verify_local(config: StorageNodeConfig, repo_id: str, revision: str) -> bool:
    try:
        # Verify the full content of every manifest file, non-LFS ones (config.json) included, so a
        # size-matching tampered file from a peer is rejected.
        await integrity.verify_snapshot(
            config.api_base(),
            repo_id,
            revision,
            config.models_dir,
            full_hash_check=True,
            ca_path=config.ca_path,
            require_pinned=True,
            cert_path=config.cert_path,
            key_path=config.key_path,
            require_mtls=True,
        )
        return True
    except (
        Exception
    ) as exc:  # noqa: BLE001 - any verify failure means "not usable, refetch"
        logger.info(
            f"ChuteFS: local {repo_id}@{revision} not verified ({exc}); will (re)fetch"
        )
        return False


async def _discard_staging(store: ContentStore, snapshot_dir: Path) -> None:
    try:
        await await_storage_worker(store.discard_model_staging, snapshot_dir)
    except (OSError, ValueError):
        pass


async def _fetch_from_peer(
    config: StorageNodeConfig,
    tracker: StorageTracker,
    store: ContentStore,
    peer: Dict,
    repo_id: str,
    revision: str,
) -> bool:
    """Fetch every manifest file for repo@rev from one attested peer over TLS pinned to its attested
    certificate."""
    repo_info = await integrity.fetch_repo_info(
        config.api_base(),
        repo_id,
        revision,
        ca_path=config.ca_path,
        require_pinned=True,
        cert_path=config.cert_path,
        key_path=config.key_path,
        require_mtls=True,
    )
    peer_pem = await tracker.peer_cert(peer["server_id"])
    if not peer_pem:
        return False
    ssl_ctx = await await_storage_worker(
        peer_client_ssl_context, config.cert_path, config.key_path, peer_pem
    )
    attempt_id = uuid4().hex
    snapshot_dir = await await_storage_worker(
        store.model_staging_snapshot, repo_id, revision, attempt_id
    )
    base_url = f"https://{peer['host']}:{peer['port']}"
    try:
        await await_storage_worker(store.ensure_directory_durable, snapshot_dir)
        connector = aiohttp.TCPConnector(ssl=ssl_ctx)
        async with aiohttp.ClientSession(connector=connector) as session:
            for path, (
                expected_hash,
                expected_size,
                is_lfs,
            ) in integrity.manifest_files(repo_info).items():
                if (
                    not expected_hash
                    or type(expected_size) is not int
                    or expected_size < 0
                ):
                    raise ValueError(
                        f"manifest lacks a content hash or exact size for {path}"
                    )
                params = {"repo_id": repo_id, "revision": revision, "path": path}
                request_options = {}
                if getattr(config, "model_read_grants", False) is True:
                    request_options["headers"] = await await_storage_worker(
                        _peer_read_headers, config, peer, repo_id, revision, path
                    )
                async with session.get(
                    f"{base_url}/storage/model/file",
                    params=params,
                    timeout=aiohttp.ClientTimeout(total=3600),
                    **request_options,
                ) as resp:
                    if resp.status != 200:
                        logger.warning(
                            f"ChuteFS peer {peer['server_id']} missing {path} (HTTP {resp.status})"
                        )
                        raise RuntimeError(f"peer did not serve manifest file {path}")
                    dest = snapshot_dir / Path(*path.split("/"))
                    await await_storage_worker(
                        store.ensure_directory_durable, dest.parent
                    )
                    written = 0
                    hasher = (
                        hashlib.sha256()
                        if is_lfs
                        else hashlib.sha1(
                            usedforsecurity=False
                        )  # nosec B324 - Git blob object id
                    )
                    if not is_lfs:
                        hasher.update(f"blob {expected_size}\0".encode())
                    file_state = _PeerFileState()
                    try:
                        await await_storage_worker(_open_peer_file, dest, file_state)
                        async for chunk in resp.content.iter_chunked(1024 * 1024):
                            written += len(chunk)
                            if written > expected_size:
                                raise ValueError(f"peer sent too many bytes for {path}")
                            await await_storage_worker(
                                _write_peer_chunk, file_state, chunk
                            )
                            hasher.update(chunk)
                        await await_storage_worker(
                            _sync_and_close_peer_file, file_state
                        )
                    finally:
                        if file_state.file_handle is not None:
                            await await_storage_worker(_close_peer_file, file_state)
                    if written != expected_size or hasher.hexdigest() != expected_hash:
                        raise ValueError(f"peer content failed verification for {path}")
                    await await_storage_worker(_fsync_directory, dest.parent)
        await await_storage_worker(_fsync_tree_directories, snapshot_dir)
        # No peer bytes become visible until every manifest entry is received, hashed and fsynced;
        # the atomic exchange touches only this revision.
        await await_storage_worker(
            store.promote_model_snapshot,
            repo_id,
            revision,
            snapshot_dir,
        )
    except asyncio.CancelledError:
        await _discard_staging(store, snapshot_dir)
        raise
    except (
        Exception
    ) as exc:  # noqa: BLE001 - peer fetch is best-effort; fall back to HF
        logger.warning(f"ChuteFS peer fetch from {peer['server_id']} failed: {exc}")
        await _discard_staging(store, snapshot_dir)
        return False
    return await _verify_local(config, repo_id, revision)


def _peer_read_headers(
    config: StorageNodeConfig, peer: Dict, repo_id: str, revision: str, path: str
) -> Dict[str, str]:
    """CHUTEFS_MODEL_READ_GRANTS: sign this peer-first read with the attested TLS key, for the
    serving peer to verify against the certificate the validator vouches for."""
    return model_reads.peer_read_headers(
        key_path=config.key_path,
        requester_server_id=config.server_id,
        target_server_id=peer["server_id"],
        target_spki_sha256=str(peer["cert_pubkey_hash"]).lower(),
        repo_id=repo_id,
        revision=revision,
        path=path,
    )


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _fsync_regular_file(path: Path) -> None:
    """Persist one staged regular file without following a replacement symlink."""
    path = Path(path)
    before_open = path.stat(follow_symlinks=False)
    if not stat.S_ISREG(before_open.st_mode):
        return
    flags = os.O_RDONLY
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(path, flags)
    try:
        after_open = os.fstat(descriptor)
        if not stat.S_ISREG(after_open.st_mode) or (
            after_open.st_dev,
            after_open.st_ino,
        ) != (before_open.st_dev, before_open.st_ino):
            raise OSError(
                errno.ESTALE,
                "staged model file changed while making it durable",
                os.fspath(path),
            )
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _fsync_staged_tree(root: Path) -> None:
    """Persist all staged files, then directory entries deepest-first.

    Hugging Face's ``local_dir`` layout includes hidden ``.cache`` metadata in addition
    to manifest files. Walking the complete private tree makes both sets crash-durable
    before the snapshot directory is atomically promoted.
    """
    root = Path(root)
    root_metadata = root.stat(follow_symlinks=False)
    if not stat.S_ISDIR(root_metadata.st_mode):
        raise ValueError("staged model snapshot must be a real directory")

    files: list[Path] = []
    directories: list[Path] = []

    def _raise_walk_error(error: OSError) -> None:
        raise error

    for directory_name, child_directories, child_files in os.walk(
        root,
        topdown=True,
        onerror=_raise_walk_error,
        followlinks=False,
    ):
        directory = Path(directory_name)
        directory_metadata = directory.stat(follow_symlinks=False)
        if not stat.S_ISDIR(directory_metadata.st_mode):
            raise ValueError("staged model tree contains a non-directory component")
        directories.append(directory)

        real_directories = []
        for child_name in sorted(child_directories):
            child = directory / child_name
            child_metadata = child.stat(follow_symlinks=False)
            if stat.S_ISDIR(child_metadata.st_mode):
                real_directories.append(child_name)
        child_directories[:] = real_directories

        for child_name in sorted(child_files):
            child = directory / child_name
            child_metadata = child.stat(follow_symlinks=False)
            if stat.S_ISREG(child_metadata.st_mode):
                files.append(child)

    def _relative_name(path: Path) -> str:
        return path.relative_to(root).as_posix()

    for file_path in sorted(files, key=_relative_name):
        _fsync_regular_file(file_path)
    for directory in sorted(
        directories,
        key=lambda path: (-len(path.relative_to(root).parts), _relative_name(path)),
    ):
        _fsync_directory(directory)


def _fsync_tree_directories(root: Path) -> None:
    directories = [path for path in root.rglob("*") if path.is_dir()]
    for directory in sorted(
        directories, key=lambda path: len(path.parts), reverse=True
    ):
        _fsync_directory(directory)
    _fsync_directory(root)


def _hf_snapshot_download(repo_id: str, revision: str, local_dir: str) -> None:
    """Materialize one immutable revision in an unpublished local directory."""
    snapshot_download_with_retry(
        repo_id,
        revision or "main",
        force_download=True,
        local_dir=local_dir,
    )


async def _verify_staged_snapshot(
    config: StorageNodeConfig,
    repo_id: str,
    revision: str,
    snapshot_dir: Path,
) -> None:
    # model_staging_snapshot creates <attempt>/models--repo/snapshots/<commit>, so the
    # attempt directory is itself a complete private HF cache root for strict verification.
    staging_cache_root = snapshot_dir.parents[2]
    await integrity.verify_snapshot(
        config.api_base(),
        repo_id,
        revision,
        os.fspath(staging_cache_root),
        full_hash_check=True,
        ca_path=config.ca_path,
        require_pinned=True,
        cert_path=config.cert_path,
        key_path=config.key_path,
        require_mtls=True,
    )


async def ensure_model(
    config: StorageNodeConfig,
    store: ContentStore,
    tracker: StorageTracker,
    repo_id: str,
    revision: str,
) -> bool:
    """Ensure repo@rev is present + verified locally; caller coalesces identical requests."""
    revision = integrity.immutable_revision(revision)
    if await await_storage_worker(
        store.has_model, repo_id, revision
    ) and await _verify_local(config, repo_id, revision):
        await await_storage_worker(store.touch_model, repo_id, revision)
        return True

    # 1. Peer-first. A corrupt target remains readable until a fully verified staged
    # replacement is atomically exchanged into this one immutable revision.
    try:
        peers = await tracker.model_peers(repo_id, revision)
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"ChuteFS peer lookup failed for {repo_id}@{revision}: {exc}")
        peers = []
    for peer in peers:
        if peer.get("server_id") == config.server_id:
            continue
        if await _fetch_from_peer(config, tracker, store, peer, repo_id, revision):
            logger.success(
                f"ChuteFS: fetched {repo_id}@{revision} from peer {peer['server_id']}"
            )
            await await_storage_worker(store.touch_model, repo_id, revision)
            # No per-model announce: the service heartbeat publishes the complete cache snapshot.
            return True

    # 2. HuggingFace fallback into a private local_dir, verified and promoted atomically like a peer
    # fetch; a failed attempt never exposes or removes the current revision.
    attempt_id = uuid4().hex
    snapshot_dir = await await_storage_worker(
        store.model_staging_snapshot, repo_id, revision, attempt_id
    )
    try:
        await await_storage_worker(store.ensure_directory_durable, snapshot_dir)
        await await_storage_worker(
            _hf_snapshot_download,
            repo_id,
            revision,
            os.fspath(snapshot_dir),
        )
        await _verify_staged_snapshot(config, repo_id, revision, snapshot_dir)
        await await_storage_worker(_fsync_staged_tree, snapshot_dir)
        await await_storage_worker(
            store.promote_model_snapshot,
            repo_id,
            revision,
            snapshot_dir,
        )
    except asyncio.CancelledError:
        await _discard_staging(store, snapshot_dir)
        raise
    except Exception as exc:  # noqa: BLE001
        logger.error(f"ChuteFS: HF download of {repo_id}@{revision} failed: {exc}")
        await _discard_staging(store, snapshot_dir)
        return False
    logger.success(f"ChuteFS: fetched {repo_id}@{revision} from HuggingFace")
    await await_storage_worker(store.touch_model, repo_id, revision)
    return True
