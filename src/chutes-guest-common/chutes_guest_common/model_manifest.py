"""chutes-model-manifest/v1: the identity of the model files a chute loads, and the check on load.

A model is named by its Hugging Face repository, the commit it is served at (40 hex) and the
SHA-256 of every file of that commit's snapshot. The manifest lists each file once, sorted by
path, with its size and SHA-256::

    {"schema": "chutes-model-manifest/v1", "repo_id": "org/name", "revision": "<40 hex>",
     "files": [{"path": "config.json", "size": 1234, "sha256": "<64 hex>"}, ...]}

and its digest is ``SHA-256("chutes-model-manifest/v1" || 0x00 || canonical(manifest))``, canonical
meaning JSON with sorted keys, no spaces and ASCII only. The file hashes are the leaves and the
digest the root of a two-level hash tree, so one digest names the repository, the commit and
every byte of every file. Anyone can recompute it from the repository at that commit
(``compute_manifest`` over a downloaded snapshot).

``verify_snapshot`` is the load-time check: it recomputes the manifest of the files on disk and
refuses (``model_mismatch``) unless its digest is the declared one. A snapshot read from a cache the
host controls is checked this way on every load; nothing the cache says about itself is trusted.

The walk never follows a symbolic link out of the snapshot: a link is accepted only where it names,
lexically, one regular file directly inside ``blobs_root`` (the Hugging Face cache layout,
``snapshots/<commit>/<path> -> ../../blobs/<etag>``), and every file is opened without following
links and hashed with its identity checked before and after.

The guest image and the verifiers use the same module. It uses the standard library only.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterable, Optional, Union

PROTOCOL = "chutes-model-manifest/v1"
DOCUMENT_KEYS = frozenset({"schema", "repo_id", "revision", "files"})
FILE_KEYS = frozenset({"path", "size", "sha256"})
MAX_FILES = 65536
MAX_PATH_BYTES = 4096
MAX_COMPONENT_BYTES = 255
# What ``huggingface_hub`` writes into a ``--local-dir`` download beside the repository's files.
LOCAL_DIR_METADATA = (".cache", "huggingface")
_CHUNK = 8 * 1024 * 1024

_HEX40 = re.compile(r"[0-9a-f]{40}")
_HEX64 = re.compile(r"[0-9a-f]{64}")
_REPO_PART = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}")


class ModelManifestError(ValueError):
    """A manifest or snapshot this module refuses. ``code`` is one fixed word:
    ``manifest_invalid``, ``model_unreadable`` or ``model_mismatch``."""

    def __init__(self, code: str, detail: str, *, differences: Optional[dict] = None):
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail
        self.differences = differences or {}


def _invalid(detail: str) -> ModelManifestError:
    return ModelManifestError("manifest_invalid", detail)


def canonical(value) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("ascii")


def validate_repo_id(repo_id) -> str:
    """``namespace/name`` (or a namespace-less ``name``), each part Hugging Face's character set:
    letters, digits and ``._-``, with no ``..`` or ``--``."""
    if not isinstance(repo_id, str):
        raise _invalid("repo_id is not a string")
    parts = repo_id.split("/")
    if (
        len(parts) not in (1, 2)
        or any(_REPO_PART.fullmatch(part) is None for part in parts)
        or any(".." in part or "--" in part for part in parts)
    ):
        raise _invalid("repo_id is not a Hugging Face repository id")
    return repo_id


def validate_revision(revision) -> str:
    """The exact commit: 40 lowercase hex characters (a branch or tag is not a model identity)."""
    if not isinstance(revision, str) or _HEX40.fullmatch(revision) is None:
        raise _invalid("revision is not a 40-hex commit")
    return revision


def validate_path(path) -> str:
    """A relative ``/``-separated path with no empty, ``.`` or ``..`` component."""
    if not isinstance(path, str) or not path:
        raise _invalid("a file path is not a string")
    try:
        encoded = path.encode("utf-8")
    except UnicodeEncodeError:
        raise _invalid("a file path is not UTF-8") from None
    if len(encoded) > MAX_PATH_BYTES or "\\" in path or "\x00" in path or path.startswith("/"):
        raise _invalid(f"file path {path!r} is unsafe")
    for part in path.split("/"):
        if part in ("", ".", "..") or len(part.encode("utf-8")) > MAX_COMPONENT_BYTES:
            raise _invalid(f"file path {path!r} is unsafe")
    return path


def validate_manifest(document) -> None:
    """The exact document shape: the schema, the repository, the commit, and at most
    ``MAX_FILES`` files, each once, sorted by path, with an integer size and a SHA-256."""
    if not isinstance(document, dict) or set(document) != DOCUMENT_KEYS:
        raise _invalid("the manifest does not have exactly its keys")
    if document["schema"] != PROTOCOL:
        raise _invalid("the manifest is not a chutes-model-manifest/v1 document")
    validate_repo_id(document["repo_id"])
    validate_revision(document["revision"])
    files = document["files"]
    if not isinstance(files, list) or not files or len(files) > MAX_FILES:
        raise _invalid(f"the manifest has no file list of 1 to {MAX_FILES} files")
    previous = None
    for item in files:
        if not isinstance(item, dict) or set(item) != FILE_KEYS:
            raise _invalid("a file entry does not have exactly its keys")
        path = validate_path(item["path"])
        if type(item["size"]) is not int or item["size"] < 0:
            raise _invalid(f"{path}: size is not a non-negative integer")
        if not isinstance(item["sha256"], str) or _HEX64.fullmatch(item["sha256"]) is None:
            raise _invalid(f"{path}: sha256 is not 64 lowercase hex characters")
        if previous is not None and path <= previous:
            raise _invalid("the files are not sorted by path, each once")
        previous = path


def build_manifest(repo_id: str, revision: str, files: Iterable) -> dict:
    """The manifest of ``files`` (``{path, size, sha256}`` mappings), sorted and validated."""
    entries = sorted(
        ({"path": item["path"], "size": item["size"], "sha256": item["sha256"]} for item in files),
        key=lambda item: item["path"],
    )
    document = {"schema": PROTOCOL, "repo_id": repo_id, "revision": revision, "files": entries}
    validate_manifest(document)
    return document


def manifest_digest(document) -> str:
    """``SHA-256(PROTOCOL || 0x00 || canonical(manifest))`` of a valid manifest (lowercase hex)."""
    validate_manifest(document)
    return hashlib.sha256(PROTOCOL.encode("ascii") + b"\0" + canonical(document)).hexdigest()


def totals(document) -> dict:
    """The file count and total size of a valid manifest."""
    validate_manifest(document)
    return {
        "files": len(document["files"]),
        "bytes": sum(item["size"] for item in document["files"]),
    }


def differences(expected, actual, *, limit: int = 20) -> dict:
    """What differs between two valid manifests: the repository or commit, and the paths
    ``missing`` (expected only), ``extra`` (actual only) and ``changed`` (size or hash), each list
    cut at ``limit``."""
    validate_manifest(expected)
    validate_manifest(actual)
    want = {item["path"]: (item["size"], item["sha256"]) for item in expected["files"]}
    have = {item["path"]: (item["size"], item["sha256"]) for item in actual["files"]}
    result = {
        "identity": [
            name for name in ("repo_id", "revision") if expected[name] != actual[name]
        ],
        "missing": sorted(set(want) - set(have))[:limit],
        "extra": sorted(set(have) - set(want))[:limit],
        "changed": sorted(path for path in set(want) & set(have) if want[path] != have[path])[
            :limit
        ],
    }
    return {key: value for key, value in result.items() if value}


# --- the files on disk --------------------------------------------------------------------------

_READ_FLAGS = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
_DIR_FLAGS = _READ_FLAGS | getattr(os, "O_DIRECTORY", 0)


def _unreadable(detail: str) -> ModelManifestError:
    return ModelManifestError("model_unreadable", detail)


def _identity(metadata: os.stat_result) -> tuple:
    return (
        metadata.st_dev,
        metadata.st_ino,
        metadata.st_size,
        metadata.st_mtime_ns,
        metadata.st_ctime_ns,
    )


def hash_descriptor(descriptor: int) -> tuple[int, str]:
    """``(size, sha256)`` of an open regular file, refused when it changes while it is read."""
    before = os.fstat(descriptor)
    if not stat.S_ISREG(before.st_mode):
        raise _unreadable("not a regular file")
    hasher = hashlib.sha256()
    size = 0
    os.lseek(descriptor, 0, os.SEEK_SET)
    while True:
        chunk = os.read(descriptor, _CHUNK)
        if not chunk:
            break
        size += len(chunk)
        hasher.update(chunk)
    after = os.fstat(descriptor)
    if _identity(before) != _identity(after) or size != before.st_size:
        raise _unreadable("a file changed while it was hashed")
    return size, hasher.hexdigest()


def _blob_name(link_parent: str, target: str, blobs_root: Optional[str]) -> str:
    """The single blob name a snapshot link names inside ``blobs_root``; refused otherwise."""
    if blobs_root is None:
        raise _unreadable("a symbolic link in a snapshot without a blob directory")
    if not target or target.startswith("/") or "\x00" in target or "\\" in target:
        raise _unreadable("a snapshot link has an unsafe target")
    resolved = os.path.normpath(os.path.join(link_parent, target))
    parent, name = os.path.split(resolved)
    if parent != blobs_root or name in ("", ".", ".."):
        raise _unreadable("a snapshot link does not name one blob of this repository")
    return name


def _walk(root: str, skip_local_dir_metadata: bool) -> list[tuple[str, str, Optional[str]]]:
    """Every file under ``root``: ``(relative path, kind, link target)``, kind ``file`` or
    ``link``. Directories are opened relative to their parent without following links."""
    found: list[tuple[str, str, Optional[str]]] = []
    try:
        root_fd = os.open(root, _DIR_FLAGS)
    except OSError as exc:
        raise _unreadable(f"the snapshot directory cannot be opened: {exc.strerror}") from None
    stack = [((), root_fd)]
    try:
        while stack:
            parts, descriptor = stack.pop()
            try:
                names = sorted(os.listdir(descriptor))
                for name in names:
                    relative = (*parts, name)
                    if skip_local_dir_metadata and relative == LOCAL_DIR_METADATA:
                        continue
                    metadata = os.stat(name, dir_fd=descriptor, follow_symlinks=False)
                    if stat.S_ISDIR(metadata.st_mode):
                        child = os.open(name, _DIR_FLAGS, dir_fd=descriptor)
                        stack.append((relative, child))
                    elif stat.S_ISREG(metadata.st_mode):
                        found.append(("/".join(relative), "file", None))
                    elif stat.S_ISLNK(metadata.st_mode):
                        found.append(
                            ("/".join(relative), "link", os.readlink(name, dir_fd=descriptor))
                        )
                    else:
                        raise _unreadable(f"{'/'.join(relative)} is not a file or a link")
                    if len(found) > MAX_FILES:
                        raise _unreadable(f"the snapshot holds more than {MAX_FILES} files")
            finally:
                os.close(descriptor)
    except OSError as exc:
        raise _unreadable(f"the snapshot cannot be walked: {exc.strerror}") from None
    finally:
        for _parts, descriptor in stack:
            os.close(descriptor)
    return found


def _open_parent(root: str, parts) -> int:
    """The directory ``root/parts...`` opened one component at a time, never through a link."""
    descriptor = os.open(root, _DIR_FLAGS)
    try:
        for part in parts:
            child = os.open(part, _DIR_FLAGS, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = child
    except BaseException:
        os.close(descriptor)
        raise
    return descriptor


def _hash_entry(root: str, blobs_root: Optional[str], entry) -> dict:
    path, kind, target = entry
    validate_path(path)
    try:
        if kind == "file":
            parts = path.split("/")
            parent_fd = _open_parent(root, parts[:-1])
            try:
                descriptor = os.open(parts[-1], _READ_FLAGS, dir_fd=parent_fd)
            finally:
                os.close(parent_fd)
        else:
            link_parent = os.path.join(root, *path.split("/")[:-1])
            name = _blob_name(link_parent, target, blobs_root)
            blobs_fd = os.open(blobs_root, _DIR_FLAGS)
            try:
                descriptor = os.open(name, _READ_FLAGS, dir_fd=blobs_fd)
            finally:
                os.close(blobs_fd)
        try:
            size, digest = hash_descriptor(descriptor)
        finally:
            os.close(descriptor)
    except OSError as exc:
        raise _unreadable(f"{path} cannot be read: {exc.strerror}") from None
    return {"path": path, "size": size, "sha256": digest}


def compute_manifest(
    root: Union[str, Path],
    repo_id: str,
    revision: str,
    *,
    blobs_root: Union[str, Path, None] = None,
    skip_local_dir_metadata: bool = False,
    max_workers: Optional[int] = None,
) -> dict:
    """The manifest of every file under ``root``, a snapshot of ``repo_id`` at ``revision``.

    ``blobs_root`` admits the Hugging Face cache layout (links into the repository's ``blobs``);
    ``skip_local_dir_metadata`` leaves out the top-level ``.cache/huggingface`` directory that a
    ``--local-dir`` download writes. Files are hashed by ``max_workers`` threads.
    """
    validate_repo_id(repo_id)
    validate_revision(revision)
    root_text = os.path.normpath(os.path.abspath(os.fspath(root)))
    blobs_text = (
        None if blobs_root is None else os.path.normpath(os.path.abspath(os.fspath(blobs_root)))
    )
    entries = _walk(root_text, skip_local_dir_metadata)
    if not entries:
        raise _unreadable("the snapshot holds no file")
    workers = max_workers or min(8, os.cpu_count() or 1)
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        files = list(pool.map(lambda entry: _hash_entry(root_text, blobs_text, entry), entries))
    return build_manifest(repo_id, revision, files)


def hf_cache_snapshot(cache_dir: Union[str, Path], repo_id: str, revision: str) -> tuple[Path, Path]:
    """``(snapshot, blobs)`` of ``repo_id`` at ``revision`` in a Hugging Face hub cache directory
    (``<cache_dir>/models--<namespace>--<name>/{snapshots/<revision>,blobs}``)."""
    repo_root = Path(cache_dir) / ("models--" + validate_repo_id(repo_id).replace("/", "--"))
    return repo_root / "snapshots" / validate_revision(revision), repo_root / "blobs"


def verify_snapshot(
    root: Union[str, Path],
    repo_id: str,
    revision: str,
    *,
    expected_sha256: str,
    expected_document: Optional[dict] = None,
    blobs_root: Union[str, Path, None] = None,
    skip_local_dir_metadata: bool = False,
    max_workers: Optional[int] = None,
) -> dict:
    """The load-time check: the manifest of the files on disk, refused (``model_mismatch``)
    unless its digest is ``expected_sha256``. ``expected_document`` (the published manifest, whose
    digest must be ``expected_sha256``) only names the differing paths in the refusal."""
    if not isinstance(expected_sha256, str) or _HEX64.fullmatch(expected_sha256) is None:
        raise _invalid("the expected manifest digest is not 64 lowercase hex characters")
    if expected_document is not None and manifest_digest(expected_document) != expected_sha256:
        raise _invalid("the expected manifest is not the one the expected digest names")
    actual = compute_manifest(
        root,
        repo_id,
        revision,
        blobs_root=blobs_root,
        skip_local_dir_metadata=skip_local_dir_metadata,
        max_workers=max_workers,
    )
    digest = manifest_digest(actual)
    if digest != expected_sha256:
        found = differences(expected_document, actual) if expected_document is not None else {}
        raise ModelManifestError(
            "model_mismatch",
            f"the files of {repo_id}@{revision} have manifest {digest}, not the declared "
            f"{expected_sha256}",
            differences=found,
        )
    return actual
