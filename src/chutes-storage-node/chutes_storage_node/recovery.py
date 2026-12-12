"""Crash recovery for durable ChuteFS object-publication journals."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

from loguru import logger

from chutes_storage_node.worker import await_storage_worker


def _journal_exists(path: Path) -> bool:
    return path.exists()


async def _remove_journal(ctx: Any, journal_path: Path) -> None:
    await await_storage_worker(ctx.store.remove_replication_journal, journal_path)


async def _delete_object(ctx: Any, volume_id: str, object_id: str) -> None:
    await await_storage_worker(ctx.store.delete_object, volume_id, object_id)


async def _record_recovery_failure(ctx: Any, capability: str, error: str) -> None:
    try:
        await ctx.tracker.fail_replication_capability(capability, error)
    except (
        Exception
    ) as exc:  # noqa: BLE001 - preserve the primary local recovery decision
        logger.warning(f"ChuteFS could not record recovery failure {error}: {exc}")


async def _record_direct_recovery_eviction(
    ctx: Any, object_id: str, error: str
) -> None:
    try:
        await ctx.tracker.announce_replicas(
            [{"object_id": object_id, "status": "evicted", "error": error}]
        )
    except Exception as exc:  # noqa: BLE001 - local absence remains fail closed
        logger.warning(
            f"ChuteFS could not record direct recovery eviction {error}: {exc}"
        )


async def _recover_pending_replication_record(
    ctx: Any, journal_path: Path, record: dict
) -> None:
    receipt_kind = record.get("receipt_kind")
    capability = record.get("capability")
    volume_id = record.get("volume_id")
    object_id = record.get("object_id")
    expected_sha256 = record.get("ciphertext_sha256")
    expected_size = record.get("ciphertext_size_bytes")
    plaintext_size = record.get("plaintext_size_bytes")
    plaintext_sha256 = record.get("plaintext_sha256")
    valid_record = (
        receipt_kind in ("capability", "direct")
        and (
            receipt_kind == "direct"
            or (isinstance(capability, str) and bool(capability))
        )
        and isinstance(volume_id, str)
        and bool(volume_id)
        and isinstance(object_id, str)
        and bool(object_id)
        and isinstance(expected_sha256, str)
        and len(expected_sha256) == 64
        and all(character in "0123456789abcdef" for character in expected_sha256)
        and isinstance(expected_size, int)
        and not isinstance(expected_size, bool)
        and expected_size >= 0
        and (
            receipt_kind != "direct"
            or (
                isinstance(plaintext_size, int)
                and not isinstance(plaintext_size, bool)
                and plaintext_size >= 0
                and isinstance(plaintext_sha256, str)
                and len(plaintext_sha256) == 64
                and all(
                    character in "0123456789abcdef" for character in plaintext_sha256
                )
            )
        )
    )
    if not valid_record:
        # Invalid local metadata is not tracker authority to erase finalized bytes. Inventory
        # reconciliation will retain an authoritative generation or enqueue an exact erase task.
        await _remove_journal(ctx, journal_path)
        return
    volume_id = cast(str, volume_id)
    object_id = cast(str, object_id)
    expected_sha256 = cast(str, expected_sha256)
    expected_size = cast(int, expected_size)
    capability_token = cast(str, capability)

    try:
        local_sha256 = await await_storage_worker(
            ctx.store.object_sha256, volume_id, object_id
        )
        local_size = await await_storage_worker(
            ctx.store.object_size, volume_id, object_id
        )
    except OSError:
        await _remove_journal(ctx, journal_path)
        if receipt_kind == "capability":
            await _record_recovery_failure(
                ctx, capability_token, "crash_recovery_file_missing"
            )
        else:
            await _record_direct_recovery_eviction(
                ctx, object_id, "direct_recovery_file_missing"
            )
        return
    if local_sha256 != expected_sha256 or local_size != expected_size:
        if receipt_kind == "capability":
            await _delete_object(ctx, volume_id, object_id)
            await _remove_journal(ctx, journal_path)
            await _record_recovery_failure(
                ctx, capability_token, "crash_recovery_integrity_mismatch"
            )
        else:
            # A local journal cannot prove the final path wrong: drop only the journal and let the
            # attested inventory reconcile the file.
            await _remove_journal(ctx, journal_path)
            logger.warning(
                f"ChuteFS retained {object_id} after a mismatched direct recovery journal."
            )
        return

    if receipt_kind == "direct":
        try:
            recorded = await ctx.tracker.announce_replicas(
                [
                    {
                        "object_id": object_id,
                        "status": "stored",
                        "ciphertext_sha256": local_sha256,
                        "ciphertext_size_bytes": local_size,
                        "plaintext_size_bytes": plaintext_size,
                        "plaintext_sha256": plaintext_sha256,
                    }
                ]
            )
        except Exception as exc:  # noqa: BLE001
            response = getattr(exc, "response", None)
            if response is not None and response.status_code < 500:
                # A definitive tracker rejection still does not make this capability-free journal
                # authority to erase final bytes. Inventory/erase tasks resolve their actual state.
                await _remove_journal(ctx, journal_path)
                logger.warning(
                    f"ChuteFS retained {object_id} after direct recovery rejection: {exc}"
                )
            else:
                logger.warning(
                    f"ChuteFS deferred direct crash-recovery receipt for "
                    f"{object_id}: {exc}"
                )
            return
        if recorded == 1:
            await _remove_journal(ctx, journal_path)
        else:
            await _remove_journal(ctx, journal_path)
            logger.warning(
                f"ChuteFS retained {object_id} after its direct recovery proof was not accepted."
            )
        return

    try:
        recorded = await ctx.tracker.complete_replication_capability(
            capability_token, local_sha256, local_size
        )
    except Exception as exc:  # noqa: BLE001
        response = getattr(exc, "response", None)
        if response is not None and response.status_code < 500:
            await _delete_object(ctx, volume_id, object_id)
            await _remove_journal(ctx, journal_path)
            await _record_recovery_failure(
                ctx, capability_token, "crash_recovery_receipt_rejected"
            )
        else:
            logger.warning(
                f"ChuteFS deferred crash-recovery receipt for {object_id}: {exc}"
            )
        return
    if recorded:
        await _remove_journal(ctx, journal_path)
    else:
        await _delete_object(ctx, volume_id, object_id)
        await _remove_journal(ctx, journal_path)
        await _record_recovery_failure(
            ctx, capability_token, "crash_recovery_receipt_not_recorded"
        )


async def recover_pending_replications(ctx: Any) -> None:
    """Resolve crash-left publish journals before treating finalized files as held."""
    journals = await await_storage_worker(ctx.store.list_replication_journals)
    for journal_path, record in journals:
        volume_id = record.get("volume_id")
        object_id = record.get("object_id")
        if isinstance(volume_id, str) and isinstance(object_id, str):
            async with ctx.object_write_lock(volume_id, object_id):
                # The live handler may have completed and removed a journal that this pass listed
                # before waiting for its per-generation lock.
                if await await_storage_worker(_journal_exists, journal_path):
                    await _recover_pending_replication_record(ctx, journal_path, record)
        else:
            await _recover_pending_replication_record(ctx, journal_path, record)
