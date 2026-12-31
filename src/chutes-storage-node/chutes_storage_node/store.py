"""On-disk content store for the ChuteFS storage node (the persistent LUKS data volume).

Layout under data_dir (e.g. /var/lib/chutefs):
    models/                         HF cache (hub/models--<repo>/snapshots/<rev>/...) for distribution
    models/models--chutefs-model-images/<manifest_sha256>/{image.erofs,image.verity,entry.json}
                                    opaque dm-verity model images (never trusted for content)
    objects/<volume_id>/<object_id> object ciphertext (node-sealed CFS6 or client-sealed CFS7)

LUKS (volume_setup.py) protects the state stored here; object payloads are also sealed (format 4
by the node under a per-volume key, format 5 by the client).
"""

from __future__ import annotations

import ctypes
import errno
import fcntl
import hashlib
import json
import os
import re
import shutil
import uuid
import stat
import time
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Set, Tuple

from chutes_storage_node import integrity

# ChuteFS volume and object ids are the validator's UUIDs (lowercase, hyphenated); only an exact one
# names a path under the object store.
_CHUTEFS_ID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


def chutefs_id(value: object) -> str:
    """``value`` when it is one canonical UUID; ValueError otherwise (``..``, separators, any other
    form)."""
    if not isinstance(value, str) or not _CHUTEFS_ID.fullmatch(value):
        raise ValueError("a ChuteFS volume or object id must be one canonical UUID")
    return value

_AT_FDCWD = -100
_RENAME_EXCHANGE = 2

# Named like a repository of the cache: a release without model images counts and evicts the folder as one.
MODEL_IMAGES_DIRNAME = "models--chutefs-model-images"
MODEL_IMAGE_STAGING = ".staging"
MODEL_IMAGE_ENTRY = "entry.json"
MODEL_IMAGE_ENTRY_SCHEMA = "chutefs-model-image-entry-v1"
MODEL_IMAGE_PARTS = {"image": "image.erofs", "tree": "image.verity"}
# Protection keys for model images share the model cache's protected set with repository ids.
MODEL_IMAGE_PROTECT_PREFIX = "model-image:"
MODEL_IMAGE_BLOCK_BYTES = 4096
_MANIFEST_RE = re.compile(r"[0-9a-f]{64}")
_REVISION_RE = re.compile(r"[0-9a-f]{40}")


class ModelImageChanged(Exception):
    """The held image is not the one the reader opened: another upload replaced it."""


def model_image_tree_bytes(image_bytes: int) -> int:
    """The exact size of a whole image's superblock-less SHA-256 dm-verity hash tree (4096-byte
    blocks); ValueError unless the image is a whole number of at least two blocks. A sanity bound
    only: the agent checks every image itself."""
    if (
        type(image_bytes) is not int
        or image_bytes % MODEL_IMAGE_BLOCK_BYTES
        or image_bytes < 2 * MODEL_IMAGE_BLOCK_BYTES
    ):
        raise ValueError("a model image is a whole number of at least two 4096-byte blocks")
    blocks, total = image_bytes // MODEL_IMAGE_BLOCK_BYTES, 0
    while blocks > 1:
        blocks = -(-blocks // (MODEL_IMAGE_BLOCK_BYTES // 32))
        total += blocks
    return total * MODEL_IMAGE_BLOCK_BYTES


def _rename_exchange(left: Path, right: Path) -> None:
    """Atomically exchange two Linux directory entries without a missing-path window."""
    libc = ctypes.CDLL(None, use_errno=True)
    renameat2 = getattr(libc, "renameat2", None)
    if renameat2 is None:
        raise OSError(errno.ENOSYS, "renameat2 is required for atomic model repair")
    renameat2.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    ]
    renameat2.restype = ctypes.c_int
    if renameat2(
        _AT_FDCWD, os.fsencode(left), _AT_FDCWD, os.fsencode(right), _RENAME_EXCHANGE
    ):
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), os.fspath(right))


class StorageOwnershipError(RuntimeError):
    """Another process already owns the mounted ChuteFS data volume."""


class _StorageOwnerLock:
    """Lifetime, process-bound ownership of one mounted ChuteFS data root.

    The lock inode is never unlinked and every process takes its ``flock`` before constructing a
    ContentStore, so a second process cannot clean live staging trees or race a promotion.
    """

    filename = ".chutefs-storage-node.lock"

    def __init__(self, path: Path, descriptor: int):
        self.path = path
        self._descriptor = descriptor
        self._owner_pid = os.getpid()

    @classmethod
    def acquire(cls, data_root: Path) -> "_StorageOwnerLock":
        data_root = Path(os.path.abspath(data_root))
        metadata = data_root.stat(follow_symlinks=False)
        if not stat.S_ISDIR(metadata.st_mode) or data_root.is_symlink():
            raise StorageOwnershipError(
                "ChuteFS data root must be a real mounted directory"
            )
        if data_root.resolve(strict=True) != data_root:
            raise StorageOwnershipError(
                "ChuteFS data root must not traverse symlinked path components"
            )

        lock_path = data_root / cls.filename
        flags = os.O_RDWR | os.O_CREAT
        if hasattr(os, "O_CLOEXEC"):
            flags |= os.O_CLOEXEC
        if not hasattr(os, "O_NOFOLLOW"):
            raise StorageOwnershipError(
                "ChuteFS storage ownership requires O_NOFOLLOW support"
            )
        flags |= os.O_NOFOLLOW
        descriptor = os.open(lock_path, flags, 0o600)
        try:
            lock_metadata = os.fstat(descriptor)
            if not stat.S_ISREG(lock_metadata.st_mode) or lock_metadata.st_nlink != 1:
                raise StorageOwnershipError(
                    "ChuteFS ownership lock must be a single-link regular file"
                )
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                if exc.errno in {errno.EACCES, errno.EAGAIN}:
                    raise StorageOwnershipError(
                        "another ChuteFS storage process already owns this data volume"
                    ) from exc
                raise

            os.fchmod(descriptor, 0o600)
            payload = f"pid={os.getpid()}\n".encode("ascii")
            os.lseek(descriptor, 0, os.SEEK_SET)
            os.ftruncate(descriptor, 0)
            written = 0
            while written < len(payload):
                written += os.write(descriptor, payload[written:])
            os.fsync(descriptor)
            directory_descriptor = os.open(data_root, os.O_RDONLY)
            try:
                os.fsync(directory_descriptor)
            finally:
                os.close(directory_descriptor)
            return cls(lock_path, descriptor)
        except BaseException:
            os.close(descriptor)
            raise

    def assert_held(self) -> None:
        if self._descriptor < 0 or self._owner_pid != os.getpid():
            raise StorageOwnershipError(
                "this process does not own the ChuteFS data volume"
            )
        os.fstat(self._descriptor)

    def release(self) -> None:
        descriptor = self._descriptor
        if descriptor < 0:
            return
        self._descriptor = -1
        try:
            # A forked child must only close its duplicate. Unlocking the inherited open-file
            # description would release the parent service's lifetime lock.
            if self._owner_pid == os.getpid():
                fcntl.flock(descriptor, fcntl.LOCK_UN)
        finally:
            os.close(descriptor)


class ContentStore:
    def __init__(self, data_dir: str, models_dir: str, objects_dir: str):
        self.data_dir = data_dir
        self.models_dir = models_dir
        self.objects_dir = objects_dir
        data_root = Path(os.path.abspath(self.data_dir))
        data_root.mkdir(parents=True, exist_ok=True)
        self._fsync_directory(data_root.parent)
        self._storage_owner: _StorageOwnerLock | None = _StorageOwnerLock.acquire(
            data_root
        )
        try:
            self.ensure_directory_durable(Path(self.models_dir))
            self.ensure_directory_durable(Path(self.objects_dir))
        except BaseException:
            self.close()
            raise

    def assert_storage_owner(self) -> None:
        """Fail closed unless this exact process still owns the mounted data root."""
        owner = getattr(self, "_storage_owner", None)
        if owner is None:
            raise StorageOwnershipError("ChuteFS storage ownership has been released")
        owner.assert_held()

    @property
    def ownership_lock_path(self) -> Path:
        return Path(os.path.abspath(self.data_dir)) / _StorageOwnerLock.filename

    def close(self) -> None:
        """Release lifetime ownership; the service calls this only after server shutdown."""
        owner = getattr(self, "_storage_owner", None)
        if owner is None:
            return
        self._storage_owner = None
        owner.release()

    def __del__(self):
        try:
            self.close()
        except Exception:
            # Destructors must never surface cleanup failures during interpreter teardown.
            return

    # --- capacity --------------------------------------------------------------------------------

    def disk_total_gb(self) -> int:
        return int(shutil.disk_usage(self.data_dir).total // (1024**3))

    def disk_free_gb(self) -> int:
        return int(shutil.disk_usage(self.data_dir).free // (1024**3))

    def disk_free_bytes(self) -> int:
        return int(shutil.disk_usage(self.data_dir).free)

    def disk_total_bytes(self) -> int:
        return int(shutil.disk_usage(self.data_dir).total)

    # --- models ----------------------------------------------------------------------------------

    def model_repo_dir(self, repo_id: str) -> Path:
        integrity.assert_safe_model_ref(repo_id, "0" * 40)
        root = Path(self.models_dir).resolve()
        repo_folder = f"models--{repo_id.replace('/', '--')}"
        candidates = [root / repo_folder, root / "hub" / repo_folder]
        repo_dir = next(
            (candidate for candidate in candidates if candidate.exists()), candidates[0]
        )
        if repo_dir.is_symlink() or not repo_dir.resolve().is_relative_to(root):
            raise ValueError(
                "model repository must be a real directory within the cache"
            )
        return repo_dir

    def snapshot_dir(self, repo_id: str, revision: str) -> Path:
        return integrity.resolve_snapshot_dir(self.models_dir, repo_id, revision)

    def model_staging_snapshot(
        self, repo_id: str, revision: str, attempt_id: str
    ) -> Path:
        """Return a unique unpublished tree for one peer-fetch attempt."""
        integrity.assert_safe_model_ref(repo_id, revision)
        safe_attempt = os.path.basename(attempt_id)
        if not safe_attempt or safe_attempt != attempt_id:
            raise ValueError("invalid model staging attempt")
        root = Path(self.models_dir).resolve()
        stage = (
            root
            / ".chutefs-model-staging"
            / safe_attempt
            / f"models--{repo_id.replace('/', '--')}"
            / "snapshots"
            / revision
        )
        if not stage.resolve().is_relative_to(root):
            raise ValueError("resolved model staging path escapes the model cache")
        return stage

    def discard_model_staging(self, snapshot: Path) -> None:
        """Remove only the lexical attempt directory; never follow staged symlinks."""
        self.assert_storage_owner()
        staging_root = Path(self.models_dir).resolve() / ".chutefs-model-staging"
        if staging_root.is_symlink() or (
            staging_root.exists() and not staging_root.is_dir()
        ):
            raise ValueError("model staging root must be a real directory")
        candidate = Path(os.path.abspath(snapshot))
        try:
            relative = candidate.relative_to(staging_root)
        except ValueError as exc:
            raise ValueError("refusing to remove a non-staging model path") from exc
        if not relative.parts:
            raise ValueError("refusing to remove a non-staging model path")
        attempt_dir = staging_root / relative.parts[0]
        if attempt_dir.is_symlink():
            attempt_dir.unlink()
            self._fsync_directory(staging_root)
        elif attempt_dir.exists():
            shutil.rmtree(attempt_dir, ignore_errors=True)
            self._fsync_directory(staging_root)

    def cleanup_model_staging(self, max_age_seconds: int = 24 * 3600) -> int:
        """Remove crash-left unpublished model attempts and model image uploads without following
        symlinks."""
        self.assert_storage_owner()
        return self._cleanup_model_attempts(max_age_seconds) + self.cleanup_model_image_staging(
            max_age_seconds
        )

    def cleanup_model_image_staging(self, max_age_seconds: int = 24 * 3600) -> int:
        """Remove crash-left model image uploads (never a published entry)."""
        self.assert_storage_owner()
        staging_root = self.model_images_root() / MODEL_IMAGE_STAGING
        if staging_root.is_symlink():
            staging_root.unlink()
            return 1
        if not staging_root.is_dir():
            return 0
        cutoff = time.time() - max(0, max_age_seconds)
        removed = 0
        for attempt in list(staging_root.iterdir()):
            try:
                if attempt.lstat().st_mtime > cutoff:
                    continue
                if attempt.is_symlink() or not attempt.is_dir():
                    attempt.unlink()
                else:
                    shutil.rmtree(attempt)
                removed += 1
            except FileNotFoundError:
                continue
        if removed:
            self._fsync_directory(staging_root)
        return removed

    def _cleanup_model_attempts(self, max_age_seconds: int) -> int:
        staging_root = Path(self.models_dir).resolve() / ".chutefs-model-staging"
        if staging_root.is_symlink():
            staging_root.unlink()
            self._fsync_directory(staging_root.parent)
            return 1
        if not staging_root.exists():
            return 0
        if not staging_root.is_dir():
            raise ValueError("model staging root must be a real directory")
        cutoff = time.time() - max(0, max_age_seconds)
        removed = 0
        for attempt in list(staging_root.iterdir()):
            try:
                if attempt.lstat().st_mtime > cutoff:
                    continue
                if attempt.is_symlink() or not attempt.is_dir():
                    attempt.unlink()
                else:
                    shutil.rmtree(attempt)
                removed += 1
            except FileNotFoundError:
                continue
        if removed:
            self._fsync_directory(staging_root)
        return removed

    def remove_model_snapshot(self, repo_id: str, revision: str) -> None:
        self.assert_storage_owner()
        snapshot = self.snapshot_dir(repo_id, revision)
        if snapshot.exists() or snapshot.is_symlink():
            if snapshot.is_dir() and not snapshot.is_symlink():
                shutil.rmtree(snapshot)
            else:
                snapshot.unlink()
            self._fsync_directory(snapshot.parent)

    def write_model_ref(
        self, repo_id: str, requested_revision: str, commit_hash: str
    ) -> Path:
        """Atomically publish a safe mutable-ref mapping after its commit snapshot verifies."""
        self.assert_storage_owner()
        integrity.assert_safe_model_ref(repo_id, requested_revision)
        commit_hash = integrity.immutable_revision(commit_hash)
        repo_dir = self.model_repo_dir(repo_id)
        target = repo_dir / "refs" / Path(*requested_revision.split("/"))
        self.ensure_directory_durable(target.parent)
        temporary = target.with_name(
            f".{target.name}.{os.getpid()}.{time.time_ns()}.tmp"
        )
        try:
            with open(temporary, "xb") as file_handle:
                file_handle.write(commit_hash.encode())
                file_handle.flush()
                os.fsync(file_handle.fileno())
            os.replace(temporary, target)
            self._fsync_directory(target.parent)
        finally:
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass
        return target

    def purge_model_repo(self, repo_id: str) -> None:
        self.assert_storage_owner()
        integrity.assert_safe_model_ref(repo_id, "0" * 40)
        root = Path(self.models_dir).resolve()
        repo_folder = f"models--{repo_id.replace('/', '--')}"
        for repo_dir in (root / repo_folder, root / "hub" / repo_folder):
            if repo_dir.exists():
                shutil.rmtree(repo_dir)
                self._fsync_directory(repo_dir.parent)

    def promote_model_snapshot(
        self, repo_id: str, revision: str, staged_snapshot: Path
    ) -> Path:
        """Atomically publish one verified revision while retaining every other revision."""
        self.assert_storage_owner()
        revision = integrity.immutable_revision(revision)
        staging_root = Path(self.models_dir).resolve() / ".chutefs-model-staging"
        staged_absolute = Path(os.path.abspath(staged_snapshot))
        try:
            staged_absolute.relative_to(staging_root)
        except ValueError as exc:
            raise ValueError("model snapshot is outside the staging root") from exc
        if staged_absolute.is_symlink() or not staged_absolute.is_dir():
            raise ValueError("model staging snapshot must be a real directory")
        if not staged_absolute.resolve(strict=True).is_relative_to(staging_root):
            raise ValueError("resolved model staging snapshot escapes the cache")

        models_root = Path(self.models_dir).resolve()
        snapshots_dir = self.model_repo_dir(repo_id) / "snapshots"
        if snapshots_dir.is_symlink():
            raise ValueError("model snapshots directory must not be a symlink")
        self.ensure_directory_durable(snapshots_dir)
        if not snapshots_dir.resolve(strict=True).is_relative_to(models_root):
            raise ValueError("resolved model snapshots directory escapes the cache")
        final = snapshots_dir / revision
        exchanged = final.exists() or final.is_symlink()
        published = False
        try:
            if exchanged:
                _rename_exchange(staged_absolute, final)
            else:
                os.replace(staged_absolute, final)
            published = True
            self._fsync_directory(final.parent)
            self._fsync_directory(staged_absolute.parent)
        except BaseException:
            if published:
                try:
                    if exchanged:
                        _rename_exchange(staged_absolute, final)
                    elif final.exists() or final.is_symlink():
                        os.replace(final, staged_absolute)
                    self._fsync_directory(final.parent)
                    self._fsync_directory(staged_absolute.parent)
                except OSError:
                    pass
            raise

        if exchanged:
            if staged_absolute.is_symlink() or not staged_absolute.is_dir():
                staged_absolute.unlink(missing_ok=True)
            else:
                shutil.rmtree(staged_absolute)
            self._fsync_directory(staged_absolute.parent)
        self.discard_model_staging(staged_absolute)
        return final

    def has_model(self, repo_id: str, revision: str) -> bool:
        d = self.snapshot_dir(repo_id, revision)
        return d.exists() and any(d.rglob("*"))

    def model_dir_bytes(self, repo_id: str, revision: str) -> int:
        d = self.snapshot_dir(repo_id, revision)
        if not d.exists():
            return 0
        total = 0
        for p in d.rglob("*"):
            try:
                if p.is_file():
                    total += p.resolve().stat().st_size
            except OSError:
                continue
        return total

    def list_models(self) -> List[Tuple[str, str, int]]:
        """Enumerate held immutable commits by walking both supported HF cache layouts."""
        out: List[Tuple[str, str, int]] = []
        seen_repositories = set()
        for root in (Path(self.models_dir), Path(self.models_dir) / "hub"):
            if not root.exists():
                continue
            for repo_dir in root.glob("models--*"):
                if repo_dir.name == MODEL_IMAGES_DIRNAME:
                    continue
                try:
                    resolved_repo = repo_dir.resolve()
                except OSError:
                    continue
                if resolved_repo in seen_repositories:
                    continue
                seen_repositories.add(resolved_repo)
                model_prefix_length = len("models--")
                repo_id = repo_dir.name[model_prefix_length:].replace("--", "/")
                snaps = repo_dir / "snapshots"
                if not snaps.exists():
                    continue
                for rev_dir in snaps.iterdir():
                    if rev_dir.is_dir():
                        try:
                            commit = integrity.immutable_revision(rev_dir.name)
                        except ValueError:
                            continue
                        out.append(
                            (repo_id, commit, self.model_dir_bytes(repo_id, commit))
                        )
        return out

    def model_file(self, repo_id: str, revision: str, rel_path: str) -> Optional[Path]:
        """Resolve a model file path under models_dir; None on any bad or escaping ref.

        The inputs come from unauthenticated GET /storage/model/file, so containment is checked
        against models_dir, not the snapshot ``base`` derived from the caller's revision.
        """
        try:
            integrity.assert_safe_model_ref(repo_id, revision, rel_path)
            base = self.snapshot_dir(repo_id, revision).resolve()
        except ValueError:
            return None
        target = (base / rel_path).resolve()
        models_root = Path(self.models_dir).resolve()
        if not target.is_relative_to(models_root):
            return None
        if target.exists() and target.is_file():
            self.touch_model(repo_id, revision)
            return target
        return None

    def touch_model(self, repo_id: str, revision: str) -> None:
        """Update the repo cache's LRU marker after a verified ensure or successful serve."""
        self.assert_storage_owner()
        snapshot = self.snapshot_dir(repo_id, revision)
        repo_dir = snapshot.parent.parent
        if not repo_dir.exists():
            return
        marker = repo_dir / ".chutefs-access"
        try:
            marker.touch(exist_ok=True)
        except OSError:
            try:
                os.utime(repo_dir, None)
            except OSError:
                pass

    @staticmethod
    def _tree_physical_bytes(root: Path) -> int:
        total = 0
        for path in root.rglob("*"):
            try:
                if path.is_file() and not path.is_symlink():
                    total += path.stat().st_size
            except OSError:
                continue
        return total

    def enforce_model_cache_budget(
        self,
        max_bytes: int,
        object_headroom_bytes: int,
        exclude_repo_ids: Optional[Set[str]] = None,
    ) -> List[str]:
        """Evict least-recently-used model repos and model images only (an image is excluded by
        ``MODEL_IMAGE_PROTECT_PREFIX`` + its manifest digest); object generations are never
        candidates."""
        self.assert_storage_owner()
        entries = []
        seen = set()
        excluded_names = {
            f"models--{repo_id.replace('/', '--')}"
            for repo_id in (exclude_repo_ids or set())
        }
        for root in (Path(self.models_dir), Path(self.models_dir) / "hub"):
            if not root.exists():
                continue
            for repo_dir in root.glob("models--*"):
                if repo_dir.name == MODEL_IMAGES_DIRNAME:
                    continue
                try:
                    resolved = repo_dir.resolve()
                    if (
                        resolved in seen
                        or not repo_dir.is_dir()
                        or repo_dir.is_symlink()
                    ):
                        continue
                    seen.add(resolved)
                    marker = repo_dir / ".chutefs-access"
                    lru_time = (
                        marker.stat().st_mtime
                        if marker.exists()
                        else repo_dir.stat().st_mtime
                    )
                    entries.append(
                        (
                            lru_time,
                            repo_dir,
                            self._tree_physical_bytes(repo_dir),
                            repo_dir.name in excluded_names,
                        )
                    )
                except OSError:
                    continue
        for lru_time, directory, image_bytes, manifest in self._model_image_candidates():
            entries.append(
                (
                    lru_time,
                    directory,
                    image_bytes,
                    MODEL_IMAGE_PROTECT_PREFIX + manifest in (exclude_repo_ids or set()),
                )
            )
        total = sum(entry[2] for entry in entries) + self.model_image_staging_bytes()
        evicted: List[str] = []
        for _lru_time, repo_dir, repo_bytes, excluded in sorted(
            entries, key=lambda entry: (entry[0], str(entry[1]))
        ):
            if total <= max(0, max_bytes) and self.disk_free_bytes() >= max(
                0, object_headroom_bytes
            ):
                break
            if excluded:
                continue
            try:
                shutil.rmtree(repo_dir)
                self._fsync_directory(repo_dir.parent)
                total = max(0, total - repo_bytes)
                evicted.append(repo_dir.name)
            except OSError:
                continue
        return evicted

    def model_image_staging_bytes(self) -> int:
        staging = self.model_images_root() / MODEL_IMAGE_STAGING
        if not staging.is_dir() or staging.is_symlink():
            return 0
        return self._tree_physical_bytes(staging)

    def model_repo_physical_bytes(self, repo_id: str) -> int:
        """Return physical bytes owned by one repo across either supported cache layout."""
        integrity.assert_safe_model_ref(repo_id, "0" * 40)
        repo_name = f"models--{repo_id.replace('/', '--')}"
        total = 0
        seen = set()
        for root in (Path(self.models_dir), Path(self.models_dir) / "hub"):
            repo_dir = root / repo_name
            try:
                resolved = repo_dir.resolve()
            except OSError:
                continue
            if resolved in seen or not repo_dir.is_dir() or repo_dir.is_symlink():
                continue
            seen.add(resolved)
            total += self._tree_physical_bytes(repo_dir)
        return total

    def model_cache_bytes(self) -> int:
        """Return physical regular-file bytes in the public model cache and the model images."""
        total = self.model_images_bytes()
        seen = set()
        for root in (Path(self.models_dir), Path(self.models_dir) / "hub"):
            if not root.exists():
                continue
            for repo_dir in root.glob("models--*"):
                if repo_dir.name == MODEL_IMAGES_DIRNAME:
                    continue
                try:
                    resolved = repo_dir.resolve()
                    if (
                        resolved in seen
                        or not repo_dir.is_dir()
                        or repo_dir.is_symlink()
                    ):
                        continue
                    seen.add(resolved)
                    total += self._tree_physical_bytes(repo_dir)
                except OSError:
                    continue
        return total

    # --- model images ----------------------------------------------------------------------------

    def model_images_root(self) -> Path:
        return Path(self.models_dir).resolve() / MODEL_IMAGES_DIRNAME

    def model_image_dir(self, manifest_sha256: str) -> Path:
        if not isinstance(manifest_sha256, str) or not _MANIFEST_RE.fullmatch(manifest_sha256):
            raise ValueError("a model image is named by a 64-hex manifest digest")
        root = self.model_images_root()
        if root.is_symlink():
            raise ValueError("the model image root must be a real directory")
        return root / manifest_sha256

    def model_image_entry(self, manifest_sha256: str) -> Optional[dict]:
        """The held entry for ``manifest_sha256`` (root hash, sizes, repository and commit), or
        None when absent or inconsistent with its files."""
        directory = self.model_image_dir(manifest_sha256)
        try:
            if directory.is_symlink() or not directory.is_dir():
                return None
            entry = json.loads((directory / MODEL_IMAGE_ENTRY).read_text())
        except (OSError, ValueError):
            return None
        try:
            if (
                not isinstance(entry, dict)
                or entry.get("schema") != MODEL_IMAGE_ENTRY_SCHEMA
                or entry.get("manifest_sha256") != manifest_sha256
                or not isinstance(entry.get("root_hash"), str)
                or not _MANIFEST_RE.fullmatch(entry["root_hash"])
                or entry.get("tree_bytes") != model_image_tree_bytes(entry.get("image_bytes"))
            ):
                return None
            for part, size in (("image", entry["image_bytes"]), ("tree", entry["tree_bytes"])):
                path = directory / MODEL_IMAGE_PARTS[part]
                metadata = path.lstat()
                if not stat.S_ISREG(metadata.st_mode) or metadata.st_size != size:
                    return None
        except (OSError, ValueError):
            return None
        return entry

    def open_model_image_part(self, manifest_sha256: str, part: str, root_hash: str):
        """The open file of one part of the entry whose root hash is ``root_hash``; None when nothing
        is held. ``ModelImageChanged`` when the held entry has another root hash. An upload replaces
        an entry's directory as a whole, so the root hash and the part are read through one open
        directory."""
        if part not in MODEL_IMAGE_PARTS or self.model_image_entry(manifest_sha256) is None:
            return None
        directory = os.open(
            self.model_image_dir(manifest_sha256),
            os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
        )
        try:
            flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC
            with open(os.open(MODEL_IMAGE_ENTRY, flags, dir_fd=directory), "rb") as handle:
                held = json.loads(handle.read())
            if held.get("root_hash") != root_hash:
                raise ModelImageChanged(manifest_sha256)
            return open(os.open(MODEL_IMAGE_PARTS[part], flags, dir_fd=directory), "rb")
        except (FileNotFoundError, ValueError):
            # Replaced or dropped between the two reads.
            raise ModelImageChanged(manifest_sha256) from None
        finally:
            os.close(directory)

    def model_image_staging(self) -> Path:
        """A fresh directory for one upload, beside the entries (same filesystem)."""
        self.assert_storage_owner()
        staging_root = self.model_images_root() / MODEL_IMAGE_STAGING
        self.ensure_directory_durable(staging_root)
        if staging_root.is_symlink():
            raise ValueError("the model image staging root must be a real directory")
        staged = staging_root / uuid.uuid4().hex
        staged.mkdir(mode=0o700)
        return staged

    def discard_model_image_staging(self, staged: Path) -> None:
        staging_root = self.model_images_root() / MODEL_IMAGE_STAGING
        candidate = Path(os.path.abspath(staged))
        if candidate.parent != staging_root:
            raise ValueError("refusing to remove a non-staging model image path")
        shutil.rmtree(candidate, ignore_errors=True)

    def publish_model_image(self, manifest_sha256: str, staged: Path, entry: dict) -> None:
        """Write ``entry`` beside the staged parts and publish them as the image's entry, replacing
        any entry it had."""
        self.assert_storage_owner()
        directory = self.model_image_dir(manifest_sha256)
        staged = Path(os.path.abspath(staged))
        if staged.parent != self.model_images_root() / MODEL_IMAGE_STAGING:
            raise ValueError("the staged model image is outside its staging root")
        document = {**entry, "schema": MODEL_IMAGE_ENTRY_SCHEMA, "manifest_sha256": manifest_sha256}
        with open(staged / MODEL_IMAGE_ENTRY, "x", encoding="ascii") as handle:
            json.dump(document, handle, sort_keys=True, separators=(",", ":"))
            handle.flush()
            os.fsync(handle.fileno())
        for name in MODEL_IMAGE_PARTS.values():
            with open(staged / name, "rb") as handle:
                os.fsync(handle.fileno())
        if self.model_image_entry_raw_exists(manifest_sha256):
            _rename_exchange(staged, directory)
            shutil.rmtree(staged)
        else:
            os.rename(staged, directory)
        self._fsync_directory(directory.parent)
        self._fsync_directory(staged.parent)

    def model_image_entry_raw_exists(self, manifest_sha256: str) -> bool:
        return os.path.lexists(self.model_image_dir(manifest_sha256))

    def remove_model_image(self, manifest_sha256: str, root_hash: Optional[str] = None) -> bool:
        """Remove the held image; one with another root hash than ``root_hash``, if given, stays."""
        self.assert_storage_owner()
        directory = self.model_image_dir(manifest_sha256)
        if not os.path.lexists(directory):
            return False
        held = self.model_image_entry(manifest_sha256) if root_hash is not None else None
        if held is not None and held["root_hash"] != root_hash:
            return False
        if directory.is_symlink() or not directory.is_dir():
            directory.unlink()
        else:
            shutil.rmtree(directory)
        self._fsync_directory(directory.parent)
        return True

    def touch_model_image(self, manifest_sha256: str) -> None:
        """Update the image's LRU marker after an open or a served read."""
        directory = self.model_image_dir(manifest_sha256)
        try:
            os.utime(directory / MODEL_IMAGE_ENTRY, None, follow_symlinks=False)
        except OSError:
            pass

    def _model_image_candidates(self) -> List[Tuple[float, Path, int, str]]:
        """(LRU time, directory, bytes, manifest) of every held image entry."""
        root = self.model_images_root()
        found = []
        if not root.is_dir() or root.is_symlink():
            return found
        for directory in root.iterdir():
            if not _MANIFEST_RE.fullmatch(directory.name):
                continue
            try:
                if directory.is_symlink() or not directory.is_dir():
                    continue
                marker = directory / MODEL_IMAGE_ENTRY
                lru_time = marker.lstat().st_mtime if marker.exists() else directory.lstat().st_mtime
                found.append((lru_time, directory, self._tree_physical_bytes(directory), directory.name))
            except OSError:
                continue
        return found

    def model_images_bytes(self) -> int:
        """Physical bytes of the held images and their staging."""
        root = self.model_images_root()
        if not root.is_dir() or root.is_symlink():
            return 0
        return self._tree_physical_bytes(root)

    # --- objects ---------------------------------------------------------------------------------

    def object_path(self, volume_id: str, object_id: str) -> Path:
        # volume_id/object_id are the validator's UUIDs; nothing else names a path.
        return Path(self.objects_dir) / chutefs_id(volume_id) / chutefs_id(object_id)

    def staging_path(self, volume_id: str, object_id: str, attempt_id: str) -> Path:
        """A path unique to one write attempt, never shared with a committed generation."""
        safe_vol = chutefs_id(volume_id)
        safe_obj = chutefs_id(object_id)
        safe_attempt = os.path.basename(attempt_id)
        if not safe_attempt or safe_attempt != attempt_id:
            raise ValueError("invalid object staging attempt")
        return (
            Path(self.objects_dir)
            / ".staging"
            / safe_vol
            / f"{safe_obj}.{safe_attempt}.part"
        )

    def cleanup_staging(self, max_age_seconds: int = 24 * 3600) -> int:
        """Remove crash-left staging files; finalized generation paths are never touched."""
        self.assert_storage_owner()
        staging_root = Path(self.objects_dir) / ".staging"
        if not staging_root.exists():
            return 0
        cutoff = time.time() - max(0, max_age_seconds)
        removed = 0
        for path in staging_root.rglob("*.part"):
            try:
                if (
                    path.is_file()
                    and not path.is_symlink()
                    and path.stat().st_mtime <= cutoff
                ):
                    path.unlink()
                    self._fsync_directory(path.parent)
                    removed += 1
            except OSError:
                continue
        return removed

    def has_finalized_object_entries(self) -> bool:
        """True unless the object store provably holds no durable entries (checked before a first
        certificate binding). Only staging and known temporary entries are ignored; anything
        unexpected or unreadable counts as state.
        """
        self.assert_storage_owner()
        root = Path(self.objects_dir)
        pending_directories = [root]
        while pending_directories:
            directory = pending_directories.pop()
            try:
                entries = list(directory.iterdir())
            except OSError:
                return True
            for entry in entries:
                try:
                    metadata = entry.lstat()
                except OSError:
                    return True
                if directory == root and entry.name == ".staging":
                    if not stat.S_ISDIR(metadata.st_mode):
                        return True
                    continue
                if stat.S_ISDIR(metadata.st_mode):
                    pending_directories.append(entry)
                    continue
                if stat.S_ISREG(metadata.st_mode) and entry.name.endswith(".tmp"):
                    continue
                return True
        return False

    def list_objects_page(
        self,
        after: Optional[Tuple[str, str]] = None,
        limit: int = 250,
    ) -> Tuple[List[Tuple[str, str, int, str]], Optional[Tuple[str, str]]]:
        """Hash one keyset page of finalized generations for tracker reconciliation."""
        out: List[Tuple[str, str, int, str]] = []
        root = Path(self.objects_dir)
        if not root.exists():
            return out, None
        bounded_limit = max(1, limit)
        for volume_dir in sorted(root.iterdir(), key=lambda path: path.name):
            if not volume_dir.is_dir() or volume_dir.name.startswith("."):
                continue
            for object_path in sorted(volume_dir.iterdir(), key=lambda path: path.name):
                key = (volume_dir.name, object_path.name)
                if after is not None and key <= after:
                    continue
                if (
                    not object_path.is_file()
                    or object_path.is_symlink()
                    or object_path.name.startswith(".")
                    or object_path.name.endswith(".tmp")
                ):
                    continue
                digest = hashlib.sha256()
                try:
                    with open(object_path, "rb") as file_handle:
                        while chunk := file_handle.read(1024 * 1024):
                            digest.update(chunk)
                    out.append(
                        (
                            volume_dir.name,
                            object_path.name,
                            object_path.stat().st_size,
                            digest.hexdigest(),
                        )
                    )
                except OSError:
                    continue
                if len(out) >= bounded_limit:
                    return out, (volume_dir.name, object_path.name)
        return out, None

    def read_object(
        self, volume_id: str, object_id: str, chunk_size: int = 1024 * 1024
    ) -> Iterator[bytes]:
        path = self.object_path(volume_id, object_id)
        with open(path, "rb") as fh:
            while chunk := fh.read(chunk_size):
                yield chunk

    def has_object(self, volume_id: str, object_id: str) -> bool:
        return self.object_path(volume_id, object_id).exists()

    def object_sha256(self, volume_id: str, object_id: str) -> str:
        digest = hashlib.sha256()
        for chunk in self.read_object(volume_id, object_id):
            digest.update(chunk)
        return digest.hexdigest()

    def object_size(self, volume_id: str, object_id: str) -> int:
        return int(self.object_path(volume_id, object_id).stat().st_size)

    def write_replication_journal(self, record: Dict) -> Path:
        """Durably record a post-publish receipt before exposing the finalized object path."""
        volume_id = chutefs_id(record["volume_id"])
        object_id = chutefs_id(record["object_id"])
        receipt_kind = record.get("receipt_kind")
        if receipt_kind == "capability":
            receipt_identity = str(record["capability"])
            if not receipt_identity:
                raise ValueError("capability receipt journal requires its opaque token")
        elif receipt_kind == "direct":
            receipt_identity = (
                f"direct-v1\n{volume_id}\n{object_id}\n"
                f"{record['ciphertext_sha256']}\n{record['ciphertext_size_bytes']}\n"
                f"{record['plaintext_sha256']}\n{record['plaintext_size_bytes']}"
            )
        else:
            raise ValueError("unknown replication receipt journal kind")
        record_id = hashlib.sha256(receipt_identity.encode()).hexdigest()
        root = Path(self.objects_dir) / ".replication-pending" / volume_id
        self.ensure_directory_durable(root)
        path = root / f"{object_id}.{record_id}.json"
        tmp = root / f".{path.name}.{os.getpid()}.tmp"
        encoded = json.dumps(record, separators=(",", ":"), sort_keys=True).encode()
        try:
            with open(tmp, "xb") as file_handle:
                os.chmod(tmp, 0o600)
                file_handle.write(encoded)
                file_handle.flush()
                os.fsync(file_handle.fileno())
            os.replace(tmp, path)
            self._fsync_directory(root)
        finally:
            try:
                tmp.unlink()
            except FileNotFoundError:
                pass
        return path

    def list_replication_journals(self) -> List[Tuple[Path, Dict]]:
        """Return valid crash-recovery records; malformed records are removed fail closed."""
        root = Path(self.objects_dir) / ".replication-pending"
        if not root.exists():
            return []
        records: List[Tuple[Path, Dict]] = []
        for path in sorted(root.rglob("*.json")):
            try:
                value = json.loads(path.read_text())
                if not isinstance(value, dict):
                    raise ValueError("journal is not an object")
                records.append((path, value))
            except (OSError, ValueError, TypeError):
                # A malformed journal is no authority to delete finalized bytes: drop only the
                # record and let the next inventory snapshot decide.
                self.remove_replication_journal(path)
        return records

    def remove_replication_journal(self, path: Path) -> None:
        try:
            path.unlink()
        except FileNotFoundError:
            return
        self._fsync_directory(path.parent)

    def ensure_directory_durable(self, path: Path) -> None:
        """Create one data-volume directory tree and persist every directory link."""
        self.assert_storage_owner()
        data_root = Path(os.path.abspath(self.data_dir))
        target = Path(os.path.abspath(path))
        try:
            relative = target.relative_to(data_root)
        except ValueError as exc:
            raise ValueError(
                "directory must stay within the ChuteFS data root"
            ) from exc

        current = data_root
        for component in relative.parts:
            child = current / component
            try:
                child.mkdir()
            except FileExistsError:
                if child.is_symlink() or not child.is_dir():
                    raise NotADirectoryError(str(child))
            if child.is_symlink() or not child.resolve().is_relative_to(data_root):
                raise ValueError("directory tree contains an escaping symlink")
            # Fsync even an existing parent. This repairs a prior attempt that created the child
            # but crashed or received an I/O error before persisting the directory entry.
            self._fsync_directory(current)
            current = child

    @staticmethod
    def _fsync_directory(path: Path) -> None:
        descriptor = os.open(path, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    def list_objects(self) -> List[Tuple[str, str, int, str]]:
        """Inventory finalized ciphertexts, hashing the current bytes for possession receipts."""
        out: List[Tuple[str, str, int, str]] = []
        after = None
        while True:
            page, after = self.list_objects_page(after=after, limit=250)
            out.extend(page)
            if after is None:
                break
        return out

    def delete_object(self, volume_id: str, object_id: str) -> bool:
        path = self.object_path(volume_id, object_id)
        try:
            path.unlink()
            self._fsync_directory(path.parent)
            return True
        except FileNotFoundError:
            if path.parent.exists():
                self._fsync_directory(path.parent)
            return False

    def erase_generation(self, volume_id: str, object_id: str) -> bool:
        """Erase one exact final generation plus only its own transient debris."""
        was_present = self.delete_object(volume_id, object_id)
        staging_root = Path(self.objects_dir) / ".staging" / chutefs_id(volume_id)
        if staging_root.exists():
            for path in staging_root.glob(f"{chutefs_id(object_id)}.*.part"):
                try:
                    path.unlink()
                    self._fsync_directory(path.parent)
                except FileNotFoundError:
                    continue
        journal_root = (
            Path(self.objects_dir)
            / ".replication-pending"
            / chutefs_id(volume_id)
        )
        if journal_root.exists():
            for path in journal_root.glob(f"{chutefs_id(object_id)}.*.json"):
                self.remove_replication_journal(path)
        return was_present
