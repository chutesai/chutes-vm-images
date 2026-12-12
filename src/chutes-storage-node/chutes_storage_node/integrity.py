"""Shared model-file integrity primitives (validator /misc/hf_repo_info manifest).

The ChuteFS storage node verifies peer-fetched / cached model files against one source of truth:
the validator's per-file manifest. LFS files are content-addressed by SHA-256; non-LFS files
expose a Git blob ID (SHA-1 over Git's content framing). Both are recomputed from the actual bytes.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import re
import ssl
import time
from collections import OrderedDict
from pathlib import Path
from typing import Dict, Optional, Tuple

import aiohttp

from chutes_storage_node.worker import await_storage_worker

# Immutable manifests have no time expiry; mutable ref->commit mappings are short-lived and
# revalidated. Both maps are bounded. The token is represented only by a one-way scope hash and
# never appears in a URL, cache-key log, or exception text.
_REPO_INFO_CACHE_MAX_ENTRIES = 256
_REF_COMMIT_CACHE_TTL_SECONDS = 300
_IMMUTABLE_REVISION_RE = re.compile(r"^[0-9a-f]{40}$")
_repo_info_cache: "OrderedDict[Tuple[str, str, str, str], dict]" = OrderedDict()
_ref_commit_cache: "OrderedDict[Tuple[str, str, str, str], Tuple[str, float]]" = (
    OrderedDict()
)
_repo_info_cache_lock = asyncio.Lock()


class ManifestFetchError(RuntimeError):
    """The validator manifest channel failed or returned an invalid response."""


def immutable_revision(value: str) -> str:
    normalized = (value or "").strip().lower()
    if not _IMMUTABLE_REVISION_RE.fullmatch(normalized):
        raise ValueError("revision must be an immutable lowercase 40-hex commit")
    return normalized


async def fetch_repo_info(
    base_url: str,
    repo_id: str,
    revision: str,
    hf_token: Optional[str] = None,
    ca_path: Optional[str] = None,
    require_pinned: bool = False,
    cert_path: Optional[str] = None,
    key_path: Optional[str] = None,
    require_mtls: bool = False,
) -> dict:
    """Fetch a validator manifest with immutable caching and bounded ref revalidation.

    ca_path pins the validator's TLS CA and cert_path/key_path present the storage guest's
    attestation-bound identity. ``require_pinned`` and ``require_mtls`` reject an HTTPS CPU-TEE
    channel missing either half. TLS/network/non-200 and malformed responses always fail closed.
    """
    rev = revision or "main"
    base = (base_url or "").strip().rstrip("/")
    if not base:
        raise ManifestFetchError("validator API URL is required for model verification")
    if require_mtls and not base.lower().startswith("https://"):
        raise ManifestFetchError(
            "CPU-TEE model verification requires an HTTPS validator mTLS channel"
        )
    token = (
        hf_token
        or os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    )
    token_scope = hashlib.sha256(token.encode()).hexdigest() if token else ""
    now = time.monotonic()
    immutable_requested = _IMMUTABLE_REVISION_RE.fullmatch(rev.lower())
    requested_key = (base, repo_id, rev, token_scope)

    async with _repo_info_cache_lock:
        commit = rev.lower() if immutable_requested else None
        if commit is None:
            cached_ref = _ref_commit_cache.get(requested_key)
            if cached_ref is not None:
                if cached_ref[1] > now:
                    commit = cached_ref[0]
                    _ref_commit_cache.move_to_end(requested_key)
                else:
                    _ref_commit_cache.pop(requested_key, None)
        if commit is not None:
            manifest_key = (base, repo_id, commit, token_scope)
            cached_manifest = _repo_info_cache.get(manifest_key)
            if cached_manifest is not None:
                _repo_info_cache.move_to_end(manifest_key)
                return {**cached_manifest, "requested_revision": rev}

    # If a valid mutable mapping survived but its bounded immutable manifest was evicted, request
    # that commit directly. Otherwise request the caller's ref so the validator re-resolves it.
    query_revision = commit or rev
    params = {
        "repo_id": repo_id,
        "repo_type": "model",
        "revision": query_revision,
    }
    headers = {}
    if token:
        headers["X-HF-Token"] = token
    url = f"{base}/misc/hf_repo_info"
    try:
        connector = None
        if ca_path:
            ssl_context = ssl.create_default_context(cafile=ca_path)
            if bool(cert_path) != bool(key_path):
                raise ManifestFetchError(
                    "both client certificate and key are required for validator mTLS"
                )
            if cert_path and key_path:
                ssl_context.load_cert_chain(certfile=cert_path, keyfile=key_path)
            elif require_mtls and base.lower().startswith("https://"):
                raise ManifestFetchError(
                    "attestation-bound client certificate is required for HTTPS model verification"
                )
            connector = aiohttp.TCPConnector(ssl=ssl_context)
        elif require_pinned and base.lower().startswith("https://"):
            raise ManifestFetchError(
                "pinned validator CA is required for HTTPS model verification in a TEE"
            )
        elif require_mtls and base.lower().startswith("https://"):
            raise ManifestFetchError(
                "pinned validator CA and mTLS identity are required for HTTPS model verification"
            )
        async with aiohttp.ClientSession(connector=connector) as session:
            async with session.get(
                url,
                params=params,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=30),
            ) as resp:
                if resp.status != 200:
                    raise ManifestFetchError(
                        f"validator manifest request returned HTTP {resp.status}"
                    )
                repo_info = await resp.json()
    except ManifestFetchError:
        raise
    except (aiohttp.ClientError, asyncio.TimeoutError, ssl.SSLError) as exc:
        raise ManifestFetchError("validator manifest request failed") from exc
    except Exception as exc:
        raise ManifestFetchError("validator manifest response was invalid") from exc

    commit_hash = str(repo_info.get("commit_hash") or "").strip().lower()
    if not _IMMUTABLE_REVISION_RE.fullmatch(commit_hash):
        raise ManifestFetchError("validator manifest omitted an immutable commit hash")
    if immutable_requested and commit_hash != rev.lower():
        raise ManifestFetchError(
            "validator manifest resolved an immutable commit incorrectly"
        )
    files = repo_info.get("files")
    if not isinstance(files, list):
        raise ManifestFetchError("validator manifest files must be a list")
    for item in files:
        if not isinstance(item, dict) or not isinstance(item.get("path"), str):
            raise ManifestFetchError(
                "validator manifest contains an invalid file entry"
            )

    canonical = {
        **repo_info,
        "revision": commit_hash,
        "commit_hash": commit_hash,
    }
    canonical.pop("requested_revision", None)
    manifest_key = (base, repo_id, commit_hash, token_scope)
    async with _repo_info_cache_lock:
        _repo_info_cache[manifest_key] = canonical
        _repo_info_cache.move_to_end(manifest_key)
        while len(_repo_info_cache) > _REPO_INFO_CACHE_MAX_ENTRIES:
            _repo_info_cache.popitem(last=False)
        if not immutable_requested:
            _ref_commit_cache[requested_key] = (
                commit_hash,
                time.monotonic() + _REF_COMMIT_CACHE_TTL_SECONDS,
            )
            _ref_commit_cache.move_to_end(requested_key)
            while len(_ref_commit_cache) > _REPO_INFO_CACHE_MAX_ENTRIES:
                _ref_commit_cache.popitem(last=False)
    return {**canonical, "requested_revision": rev}


def manifest_files(
    repo_info: dict,
) -> Dict[str, Tuple[Optional[str], Optional[int], bool]]:
    """Map every manifest file, requiring exact content identity and size."""
    out: Dict[str, Tuple[Optional[str], Optional[int], bool]] = {}
    for item in repo_info.get("files", []):
        path = item.get("path", "")
        _check_cache_key_component(path, "manifest file path", max_segments=0)
        if path in out:
            raise ValueError(f"validator manifest contains a duplicate path: {path}")
        is_lfs = bool(item.get("is_lfs"))
        digest = item.get("sha256") if is_lfs else item.get("blob_id")
        expected_length = 64 if is_lfs else 40
        size = item.get("size")
        if (
            not isinstance(digest, str)
            or len(digest) != expected_length
            or any(character not in "0123456789abcdef" for character in digest.lower())
        ):
            raise ValueError(f"manifest file has no exact content identity: {path}")
        if type(size) is not int or size < 0:
            raise ValueError(f"manifest file has no exact size: {path}")
        out[path] = (digest.lower(), size, is_lfs)
    return out


def _check_cache_key_component(value: str, field: str, *, max_segments: int) -> None:
    """Reject a repo_id/revision/path component that could escape the cache dir: NUL, backslash,
    absolute path, an empty/``.``/``..`` segment, or more than ``max_segments`` parts (``<= 0``:
    unbounded). Callers also assert the resolved path stays under the cache root."""
    if not value or not isinstance(value, str):
        raise ValueError(f"invalid {field}: empty")
    if "\x00" in value:
        raise ValueError(f"invalid {field}: NUL byte")
    if "\\" in value:
        raise ValueError(f"invalid {field}: backslash separator")
    if value.startswith("/"):
        raise ValueError(f"invalid {field}: absolute path")
    segments = value.split("/")
    if max_segments > 0 and len(segments) > max_segments:
        raise ValueError(f"invalid {field}: too many path separators")
    for seg in segments:
        if seg in ("", ".", ".."):
            raise ValueError(f"invalid {field}: traversal segment")


def assert_safe_model_ref(
    repo_id: str, revision: Optional[str], rel_path: Optional[str] = None
) -> None:
    """Raise ValueError if repo_id (``org/name``), revision or rel_path could traverse outside the
    HF cache dir; an edge check before ``resolve_snapshot_dir``'s containment check."""
    _check_cache_key_component(repo_id, "repo_id", max_segments=2)
    _check_cache_key_component(revision or "main", "revision", max_segments=0)
    if rel_path is not None:
        _check_cache_key_component(rel_path, "path", max_segments=0)


def resolve_snapshot_dir(cache_dir: str, repo_id: str, revision: str) -> Path:
    """Resolve the on-disk HF snapshot dir for repo@revision under ``cache_dir``.

    Supports both cache layouts (``<cache_dir>/models--…`` and ``<cache_dir>/hub/models--…``). A
    present ``snapshots/<revision>`` (where a peer-fetch writes) wins; otherwise a branch or tag
    resolves through ``refs/``. repo_id and revision are attacker-controlled: both are validated and
    every candidate must stay under ``cache_dir``. Raises ValueError on a bad ref.
    """
    revision = revision or "main"
    _check_cache_key_component(repo_id, "repo_id", max_segments=2)
    _check_cache_key_component(revision, "revision", max_segments=0)
    root = Path(cache_dir).resolve()
    repo_folder = f"models--{repo_id.replace('/', '--')}"
    candidates = [root / repo_folder, root / "hub" / repo_folder]
    repo_dir = next((c for c in candidates if c.exists()), candidates[0])

    def _under_root(p: Path) -> bool:
        return p.resolve().is_relative_to(root)

    direct = repo_dir / "snapshots" / revision
    if not _under_root(direct):
        raise ValueError(
            f"resolved snapshot path escapes cache root for {repo_id}@{revision}"
        )
    if direct.exists():
        return direct
    ref = repo_dir / "refs" / revision
    if _under_root(ref) and ref.exists():
        try:
            commit = ref.read_text().strip()
        except OSError:
            commit = ""
        if commit:
            _check_cache_key_component(commit, "revision", max_segments=0)
            snap = repo_dir / "snapshots" / commit
            if _under_root(snap):
                return snap
    return direct


def compute_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def compute_git_blob_sha1(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Git blob object id (sha1 of ``blob <size>\\0`` + content): HF names non-LFS files by it, so a
    size-matching tampered config.json is caught. SHA-1 here is Git's content address."""
    size = path.stat().st_size
    h = hashlib.sha1(
        usedforsecurity=False
    )  # nosec B324 - git blob object id, not a security hash
    h.update(f"blob {size}\0".encode())
    with open(path, "rb") as fh:
        while chunk := fh.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def verify_file(
    local_path: Path,
    remote_hash: Optional[str],
    remote_size: Optional[int],
    full_hash_check: bool = False,
) -> bool:
    """Verify one cached file against its manifest entry. Returns True if it matches.

    Hash-bearing files are always content-verified. LFS uses SHA-256; non-LFS uses Git's blob SHA-1.
    A symlink/blob filename is only metadata and is never accepted as proof of the target's bytes.
    ``full_hash_check`` is accepted from call sites but cannot weaken verification.
    """
    resolved = local_path.resolve()
    if not resolved.exists():
        return False
    if remote_size is not None and resolved.stat().st_size != remote_size:
        return False
    if remote_hash is None:
        return False
    if len(str(remote_hash)) == 40:
        return compute_git_blob_sha1(resolved) == remote_hash
    if len(str(remote_hash)) == 64:
        return compute_sha256(resolved) == remote_hash
    return False


def _verify_snapshot_files(
    cache_dir: str,
    repo_id: str,
    commit_hash: str,
    remote_files: Dict[str, Tuple[Optional[str], Optional[int], bool]],
    *,
    full_hash_check: bool,
) -> dict:
    """Hash one local snapshot synchronously; async callers run this in a worker."""
    snapshot_dir = resolve_snapshot_dir(cache_dir, repo_id, commit_hash)
    if not snapshot_dir.exists():
        raise ValueError(f"Cache directory not found: {snapshot_dir}")
    verified = 0
    for rel_path, (remote_hash, remote_size, _is_lfs) in remote_files.items():
        local_path = snapshot_dir / rel_path
        if not local_path.exists() and not local_path.is_symlink():
            raise ValueError(f"Missing file: {rel_path}")
        if not verify_file(
            local_path,
            remote_hash,
            remote_size,
            full_hash_check=full_hash_check,
        ):
            raise ValueError(f"Integrity mismatch: {rel_path}")
        verified += 1
    return {"verified": verified, "skipped": 0, "total": len(remote_files)}


async def verify_snapshot(
    base_url: str,
    repo_id: str,
    revision: str,
    cache_dir: str,
    hf_token: Optional[str] = None,
    full_hash_check: bool = False,
    ca_path: Optional[str] = None,
    require_pinned: bool = False,
    cert_path: Optional[str] = None,
    key_path: Optional[str] = None,
    require_mtls: bool = False,
) -> dict:
    """Verify a cached HF snapshot dir against the validator manifest. Raises ValueError on mismatch."""
    repo_info = await fetch_repo_info(
        base_url,
        repo_id,
        revision,
        hf_token,
        ca_path=ca_path,
        require_pinned=require_pinned,
        cert_path=cert_path,
        key_path=key_path,
        require_mtls=require_mtls,
    )
    remote_files = manifest_files(repo_info)
    commit_hash = repo_info["commit_hash"]
    return await await_storage_worker(
        _verify_snapshot_files,
        cache_dir,
        repo_id,
        commit_hash,
        remote_files,
        full_hash_check=full_hash_check,
    )
