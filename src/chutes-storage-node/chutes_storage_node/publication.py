"""Crash-safe immutable ciphertext publication for ChuteFS objects."""

from __future__ import annotations

import errno
import hashlib
import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Dict, Optional

from fastapi import HTTPException, status

from chutes_storage_node.store import ContentStore
from chutes_storage_node.worker import await_storage_worker


class ExistingGenerationError(HTTPException):
    """A direct publication met a final object of the same generation holding other ciphertext.

    An ``HTTPException`` (409), raised after the discarded attempt's staging file and journal were
    removed; it carries the stored object's identity, which stays in place.
    """

    def __init__(self, existing_sha256: str, existing_size: int):
        super().__init__(
            status_code=status.HTTP_409_CONFLICT,
            detail="Immutable object generation already contains different ciphertext.",
        )
        self.existing_sha256 = existing_sha256
        self.existing_size = existing_size


def _existing_object_identity(
    store: ContentStore, volume_id: str, object_id: str
) -> tuple[str, int]:
    """Hash and size a complete existing final generation in one worker."""
    return (
        store.object_sha256(volume_id, object_id),
        store.object_size(volume_id, object_id),
    )


@dataclass
class _PublicationState:
    file_handle: Optional[BinaryIO] = None
    staging_created: bool = False
    created: bool = False
    journal_path: Optional[Path] = None


def _open_staging_file(path: Path, state: _PublicationState) -> None:
    state.file_handle = open(path, "xb", buffering=0)
    state.staging_created = True


def _write_staging_chunk(state: _PublicationState, chunk: bytes) -> None:
    if state.file_handle is None:
        raise RuntimeError("ciphertext staging file is not open")
    view = memoryview(chunk)
    while view:
        count = state.file_handle.write(view)
        if count is None or count <= 0:
            raise OSError(errno.EIO, "short ciphertext staging write")
        view = view[count:]


def _sync_and_close_staging(state: _PublicationState) -> None:
    file_handle = state.file_handle
    if file_handle is None:
        raise RuntimeError("ciphertext staging file is not open")
    try:
        file_handle.flush()
        os.fsync(file_handle.fileno())
    finally:
        try:
            file_handle.close()
        finally:
            state.file_handle = None


def _discard_staging(state: _PublicationState, path: Path) -> None:
    file_handle = state.file_handle
    state.file_handle = None
    if file_handle is not None:
        try:
            file_handle.close()
        except OSError:
            pass
    if state.staging_created:
        try:
            os.unlink(path)
        except OSError:
            pass
        state.staging_created = False


def _write_replication_journal(
    store: ContentStore, record: Dict, state: _PublicationState
) -> None:
    state.journal_path = store.write_replication_journal(record)


def _link_final(temporary: Path, path: Path, state: _PublicationState) -> None:
    os.link(temporary, path)
    state.created = True


def _remove_final_durable(store: ContentStore, path: Path) -> None:
    os.unlink(path)
    store._fsync_directory(path.parent)


async def write_async(
    store: ContentStore,
    volume_id: str,
    object_id: str,
    sealed_async,
    max_bytes: int = 0,
    expected_sha256: Optional[str] = None,
    expected_bytes: Optional[int] = None,
    publication_record: Optional[Dict] = None,
) -> tuple[int, str, bool, Optional[Path]]:
    """Stage and immutably publish an async ciphertext stream.

    Exact replication size/hash are enforced before no-replace publication. Directory links, the
    staged file, the recovery journal, and the final hard link are persisted in that order before
    the caller can submit or acknowledge its tracker receipt.
    """
    path = store.object_path(volume_id, object_id)
    await await_storage_worker(store.ensure_directory_durable, path.parent)
    tmp = store.staging_path(volume_id, object_id, uuid.uuid4().hex)
    await await_storage_worker(store.ensure_directory_durable, tmp.parent)
    digest = hashlib.sha256()
    written = 0
    publication = _PublicationState()
    try:
        await await_storage_worker(_open_staging_file, tmp, publication)
        async for chunk in sealed_async:
            written += len(chunk)
            if max_bytes and written > max_bytes:
                raise HTTPException(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    detail=f"object exceeds max_object_bytes ({max_bytes})",
                )
            if expected_bytes is not None and written > expected_bytes:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="Received more ciphertext bytes than the capability allows.",
                )
            await await_storage_worker(_write_staging_chunk, publication, chunk)
            digest.update(chunk)
        await await_storage_worker(_sync_and_close_staging, publication)
    except OSError as exc:
        if publication.staging_created:
            await await_storage_worker(_discard_staging, publication, tmp)
        if exc.errno == errno.ENOSPC:
            raise HTTPException(
                status_code=status.HTTP_507_INSUFFICIENT_STORAGE,
                detail="Storage node ran out of disk while writing the object.",
            )
        raise
    except BaseException:
        if publication.staging_created:
            await await_storage_worker(_discard_staging, publication, tmp)
        raise

    actual_sha256 = digest.hexdigest()
    if expected_bytes is not None and written != expected_bytes:
        await await_storage_worker(_discard_staging, publication, tmp)
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                f"Received {written} ciphertext bytes; capability requires "
                f"exactly {expected_bytes}."
            ),
        )
    if expected_sha256 is not None and actual_sha256 != expected_sha256:
        await await_storage_worker(_discard_staging, publication, tmp)
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Received ciphertext does not match the assigned sha256.",
        )

    retain_journal_on_error = False
    try:
        if publication_record is not None:
            receipt_record = {
                **publication_record,
                "volume_id": volume_id,
                "object_id": object_id,
                "ciphertext_sha256": actual_sha256,
                "ciphertext_size_bytes": written,
            }
            await await_storage_worker(
                _write_replication_journal, store, receipt_record, publication
            )
        try:
            await await_storage_worker(_link_final, tmp, path, publication)
        except FileExistsError:
            existing_sha256, existing_size = await await_storage_worker(
                _existing_object_identity, store, volume_id, object_id
            )
            if existing_sha256 != actual_sha256 or existing_size != written:
                if (
                    publication_record is not None
                    and publication_record.get("receipt_kind") == "capability"
                ):
                    try:
                        await await_storage_worker(
                            store.delete_object, volume_id, object_id
                        )
                    except OSError:
                        retain_journal_on_error = True
                        raise
                    raise HTTPException(
                        status_code=status.HTTP_409_CONFLICT,
                        detail=(
                            "Immutable object generation already contains different ciphertext."
                        ),
                    )
                # Direct receipts keep the stored object; the typed 409 names its identity.
                raise ExistingGenerationError(existing_sha256, existing_size)
        await await_storage_worker(store._fsync_directory, path.parent)
    except BaseException:
        finalized_cleanup_durable = True
        if publication.created:
            try:
                await await_storage_worker(_remove_final_durable, store, path)
            except OSError:
                # Keep the durable journal whenever unlink or its parent fsync is uncertain. Startup
                # recovery then either completes the exact receipt or removes the leftover bytes.
                finalized_cleanup_durable = False
        if (
            publication.journal_path is not None
            and finalized_cleanup_durable
            and not retain_journal_on_error
        ):
            await await_storage_worker(
                store.remove_replication_journal, publication.journal_path
            )
        raise
    finally:
        if publication.staging_created:
            await await_storage_worker(_discard_staging, publication, tmp)
    return (
        written,
        actual_sha256,
        publication.created,
        publication.journal_path,
    )
