"""ChuteFS storage-node entrypoint: serve the TLS API with the node's attested certificate and
heartbeat the tracker. Runs as ``chutes-storage-node`` after chutes-storage-data-setup has mounted
the data volume at data_dir.
"""

import asyncio
import json
import logging
import os
import uuid
from pathlib import Path

import httpx
import uvicorn
from loguru import logger
from chutes_guest_common import luks_policy

from chutes_guest_services.providers.base import compute_cert_pubkey_hash
from chutes_storage_node import volume_setup
from chutes_storage_node.config import StorageNodeConfig
from chutes_storage_node.recovery import (
    recover_pending_replications as _recover_pending_replications,
)
from chutes_storage_node.router import StorageNodeContext, build_app, replicate_object
from chutes_storage_node.reseal import periodic_reseal
from chutes_storage_node.store import ContentStore
from chutes_storage_node.tracker import StorageTracker
from chutes_storage_node.volume_setup import load_storage_incarnation
from chutes_storage_node.worker import await_storage_worker

_CERT_BINDING_MARKER = ".chutefs-cert-binding.json"
_CERT_REBIND_JOURNAL = ".chutefs-cert-rebind.json"
_SHA256_HEX = frozenset("0123456789abcdef")


def _write_durable_json(path: Path, document: dict) -> None:
    payload = (
        json.dumps(document, sort_keys=True, separators=(",", ":")).encode("ascii")
        + b"\n"
    )
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with open(temporary, "xb") as output:
            os.chmod(temporary, 0o600)
            output.write(payload)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def _unlink_durable(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        return
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def _load_cert_binding(path: Path, storage_incarnation: str) -> dict | None:
    try:
        document = json.loads(path.read_text(encoding="ascii"))
    except FileNotFoundError:
        return None
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError("storage certificate binding marker is unreadable") from exc
    cert_hash = document.get("cert_pubkey_hash") if isinstance(document, dict) else None
    if (
        not isinstance(document, dict)
        or set(document)
        != {"schema", "version", "storage_incarnation", "cert_pubkey_hash"}
        or document.get("schema") != "chutes.storage-cert-binding"
        or document.get("version") != 1
        or document.get("storage_incarnation") != storage_incarnation
        or not isinstance(cert_hash, str)
        or len(cert_hash) != 64
        or any(character not in _SHA256_HEX for character in cert_hash)
    ):
        raise RuntimeError("storage certificate binding marker is malformed")
    return document


def _cert_binding_document(storage_incarnation: str, cert_hash: str) -> dict:
    return {
        "schema": "chutes.storage-cert-binding",
        "version": 1,
        "storage_incarnation": storage_incarnation,
        "cert_pubkey_hash": cert_hash,
    }


def _valid_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in _SHA256_HEX for character in value)
    )


def _cert_rebind_request_id(
    storage_incarnation: str,
    old_hash: str,
    new_hash: str,
    placements: list[dict],
) -> str:
    identity = json.dumps(
        {
            "storage_incarnation": storage_incarnation,
            "old_cert_pubkey_hash": old_hash,
            "new_cert_pubkey_hash": new_hash,
            "placements": placements,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"chutes:storage-cert-rebind:{identity}"))


async def _build_cert_rebind_journal(
    ctx: StorageNodeContext,
    old_hash: str,
    new_hash: str,
) -> dict:
    after = None
    bindings: list[dict] = []
    while True:
        page, after = await await_storage_worker(
            ctx.store.list_objects_page,
            after,
            250,
        )
        bindings.extend(
            {
                "object_id": object_id,
                "ciphertext_sha256": ciphertext_sha256,
                "ciphertext_size_bytes": ciphertext_size_bytes,
            }
            for _volume_id, object_id, ciphertext_size_bytes, ciphertext_sha256 in page
        )
        if after is None:
            break
    bindings.sort(key=lambda item: item["object_id"])
    if len({item["object_id"] for item in bindings}) != len(bindings):
        raise RuntimeError("local storage inventory repeats an object generation")
    batches = []
    for index in range(0, len(bindings), 250):
        placements = bindings[index : index + 250]
        batches.append(
            {
                "request_id": _cert_rebind_request_id(
                    ctx.tracker.storage_incarnation,
                    old_hash,
                    new_hash,
                    placements,
                ),
                "placements": placements,
            }
        )
    return {
        "schema": "chutes.storage-cert-rebind-journal",
        "version": 1,
        "server_id": ctx.config.server_id,
        "storage_incarnation": ctx.tracker.storage_incarnation,
        "old_cert_pubkey_hash": old_hash,
        "new_cert_pubkey_hash": new_hash,
        "batches": batches,
    }


def _validate_cert_rebind_journal(
    document: dict,
    ctx: StorageNodeContext,
    old_hash: str,
    new_hash: str,
) -> None:
    if (
        not isinstance(document, dict)
        or set(document)
        != {
            "schema",
            "version",
            "server_id",
            "storage_incarnation",
            "old_cert_pubkey_hash",
            "new_cert_pubkey_hash",
            "batches",
        }
        or document.get("schema") != "chutes.storage-cert-rebind-journal"
        or document.get("version") != 1
        or document.get("server_id") != ctx.config.server_id
        or document.get("storage_incarnation") != ctx.tracker.storage_incarnation
        or not _valid_sha256(old_hash)
        or not _valid_sha256(new_hash)
        or old_hash == new_hash
        or document.get("old_cert_pubkey_hash") != old_hash
        or document.get("new_cert_pubkey_hash") != new_hash
        or not isinstance(document.get("batches"), list)
    ):
        raise RuntimeError("storage certificate rebind journal changed identity")
    seen: set[str] = set()
    for batch in document["batches"]:
        if (
            not isinstance(batch, dict)
            or set(batch) != {"request_id", "placements"}
            or not isinstance(batch.get("placements"), list)
            or not 1 <= len(batch["placements"]) <= 250
            or batch.get("request_id")
            != _cert_rebind_request_id(
                ctx.tracker.storage_incarnation,
                old_hash,
                new_hash,
                batch["placements"],
            )
        ):
            raise RuntimeError("storage certificate rebind journal is malformed")
        for placement in batch["placements"]:
            object_id = (
                placement.get("object_id") if isinstance(placement, dict) else None
            )
            if (
                not isinstance(placement, dict)
                or set(placement)
                != {"object_id", "ciphertext_sha256", "ciphertext_size_bytes"}
                or not isinstance(object_id, str)
                or not object_id
                or object_id in seen
                or not isinstance(placement.get("ciphertext_sha256"), str)
                or len(placement["ciphertext_sha256"]) != 64
                or any(
                    character not in _SHA256_HEX
                    for character in placement["ciphertext_sha256"]
                )
                or type(placement.get("ciphertext_size_bytes")) is not int
                or placement["ciphertext_size_bytes"] < 0
            ):
                raise RuntimeError("storage certificate rebind placement is malformed")
            seen.add(object_id)


def _validate_cert_rebind_response(
    response: object,
    ctx: StorageNodeContext,
    batch: dict,
    old_hash: str,
    new_hash: str,
) -> None:
    placements = sorted(batch["placements"], key=lambda item: item["object_id"])
    expected_object_ids = [item["object_id"] for item in placements]
    if (
        not isinstance(response, dict)
        or set(response)
        != {
            "request_id",
            "server_id",
            "storage_incarnation",
            "old_cert_pubkey_hash",
            "new_cert_pubkey_hash",
            "rebound_object_ids",
            "outcomes",
        }
        or response.get("request_id") != batch["request_id"]
        or response.get("server_id") != ctx.config.server_id
        or response.get("storage_incarnation") != ctx.tracker.storage_incarnation
        or response.get("old_cert_pubkey_hash") != old_hash
        or response.get("new_cert_pubkey_hash") != new_hash
        or not isinstance(response.get("outcomes"), list)
        or not isinstance(response.get("rebound_object_ids"), list)
    ):
        raise RuntimeError("validator returned a mismatched certificate rebind receipt")
    outcomes = response["outcomes"]
    if len(outcomes) != len(expected_object_ids) or any(
        not isinstance(outcome, dict)
        or set(outcome) != {"object_id", "outcome"}
        or outcome.get("object_id") != expected_object_ids[index]
        or outcome.get("outcome") not in {"rebound", "not_current", "unassigned"}
        for index, outcome in enumerate(outcomes)
    ):
        raise RuntimeError("validator returned malformed certificate rebind outcomes")
    rebound_object_ids = [
        outcome["object_id"] for outcome in outcomes if outcome["outcome"] == "rebound"
    ]
    if response["rebound_object_ids"] != rebound_object_ids:
        raise RuntimeError(
            "validator returned mismatched certificate rebound identities"
        )


async def _rebind_rotated_storage_certificate(ctx: StorageNodeContext) -> None:
    """Replay an exact-byte cert rebind before the storage service becomes ready."""

    root = Path(ctx.config.data_dir)
    marker_path = root / _CERT_BINDING_MARKER
    journal_path = root / _CERT_REBIND_JOURNAL
    current_hash = compute_cert_pubkey_hash(ctx.config.cert_path).lower()
    if not _valid_sha256(current_hash):
        raise RuntimeError("current storage certificate hash is malformed")
    # Custody requesters sign this exact serving-certificate SPKI as their read target.
    ctx.serving_spki_sha256 = current_hash
    marker = _load_cert_binding(marker_path, ctx.tracker.storage_incarnation)
    if marker is None:
        if journal_path.exists():
            raise RuntimeError("certificate rebind journal has no predecessor binding")
        # Without a binding marker there is no trustworthy way to infer which earlier
        # certificate the validator bound existing placements to. Claim only an empty disk.
        has_existing_objects = await await_storage_worker(
            ctx.store.has_finalized_object_entries,
        )
        if has_existing_objects:
            raise RuntimeError(
                "storage certificate binding marker is missing for a nonempty "
                "store; restore the exact predecessor binding before startup"
            )
        _write_durable_json(
            marker_path,
            _cert_binding_document(ctx.tracker.storage_incarnation, current_hash),
        )
        return
    old_hash = marker["cert_pubkey_hash"]
    if old_hash == current_hash:
        if journal_path.exists():
            try:
                journal = json.loads(journal_path.read_text(encoding="ascii"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise RuntimeError(
                    "storage certificate rebind journal is unreadable"
                ) from exc
            journal_old_hash = (
                journal.get("old_cert_pubkey_hash")
                if isinstance(journal, dict)
                else None
            )
            if not isinstance(journal_old_hash, str):
                raise RuntimeError("storage certificate rebind journal is malformed")
            _validate_cert_rebind_journal(
                journal,
                ctx,
                journal_old_hash,
                current_hash,
            )
            _unlink_durable(journal_path)
        return

    try:
        journal = json.loads(journal_path.read_text(encoding="ascii"))
    except FileNotFoundError:
        journal = await _build_cert_rebind_journal(ctx, old_hash, current_hash)
        _write_durable_json(journal_path, journal)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError("storage certificate rebind journal is unreadable") from exc
    _validate_cert_rebind_journal(journal, ctx, old_hash, current_hash)
    current_inventory = await _build_cert_rebind_journal(
        ctx,
        old_hash,
        current_hash,
    )
    if current_inventory["batches"] != journal["batches"]:
        raise RuntimeError(
            "local storage inventory differs from certificate rebind journal"
        )
    for batch in journal["batches"]:
        response = await ctx.tracker.rebind_replica_certificates(
            batch["request_id"],
            old_hash,
            batch["placements"],
        )
        _validate_cert_rebind_response(
            response,
            ctx,
            batch,
            old_hash,
            current_hash,
        )
    _write_durable_json(
        marker_path,
        _cert_binding_document(ctx.tracker.storage_incarnation, current_hash),
    )
    _unlink_durable(journal_path)


async def _execute_repair_task(ctx: StorageNodeContext, task: dict) -> None:
    object_id = task.get("object_id")
    volume_id = task.get("volume_id")
    ciphertext_sha256 = task.get("ciphertext_sha256")
    ciphertext_size_bytes = task.get("ciphertext_size_bytes")
    if not (
        object_id
        and volume_id
        and ciphertext_sha256
        and isinstance(ciphertext_size_bytes, int)
        and not isinstance(ciphertext_size_bytes, bool)
        and ciphertext_size_bytes >= 0
    ):
        return
    async with ctx.object_write_lock(volume_id, object_id):
        await _execute_locked_repair_task(
            ctx,
            task,
            volume_id,
            object_id,
            ciphertext_sha256,
            ciphertext_size_bytes,
        )


async def _execute_locked_repair_task(
    ctx: StorageNodeContext,
    task: dict,
    volume_id: str,
    object_id: str,
    ciphertext_sha256: str,
    ciphertext_size_bytes: int,
) -> None:
    if not await await_storage_worker(ctx.store.has_object, volume_id, object_id):
        await ctx.tracker.announce_replicas(
            [
                {
                    "object_id": object_id,
                    "status": "evicted",
                    "error": "repair_source_missing",
                }
            ]
        )
        return
    local_sha256 = await await_storage_worker(
        ctx.store.object_sha256, volume_id, object_id
    )
    local_size = await await_storage_worker(ctx.store.object_size, volume_id, object_id)
    if local_sha256 != ciphertext_sha256 or local_size != ciphertext_size_bytes:
        await await_storage_worker(ctx.store.delete_object, volume_id, object_id)
        await ctx.tracker.announce_replicas(
            [
                {
                    "object_id": object_id,
                    "status": "evicted",
                    "error": "repair_source_hash_mismatch",
                }
            ]
        )
        return
    for peer in task.get("peers", []):
        if peer.get("server_id") == ctx.config.server_id:
            continue
        if await replicate_object(
            ctx,
            volume_id,
            object_id,
            peer,
            ciphertext_sha256,
            ciphertext_size_bytes,
        ):
            logger.info(
                f"ChuteFS repair: re-replicated {object_id} to {peer.get('server_id')}"
            )


async def _publish_model_inventory_page(
    ctx: StorageNodeContext,
    holdings: list[dict],
) -> None:
    """Publish one staged model snapshot page and retain state across tracker outages."""
    if ctx.model_inventory_snapshot_id is None:
        ctx.model_inventory_snapshot_id = str(uuid.uuid4())
        ctx.model_inventory_holdings = sorted(
            holdings,
            key=lambda holding: (holding["repo_id"], holding["revision"]),
        )
        ctx.model_inventory_offset = 0
        ctx.model_inventory_page_index = 0
    snapshot_holdings = ctx.model_inventory_holdings or []
    page_size = 1000
    start = ctx.model_inventory_offset
    page = [
        snapshot_holdings[index]
        for index in range(start, min(start + page_size, len(snapshot_holdings)))
    ]
    complete = start + len(page) >= len(snapshot_holdings)
    disk_free_gb = await await_storage_worker(ctx.store.disk_free_gb)
    await ctx.tracker.announce_models(
        disk_free_gb,
        ctx.model_inventory_snapshot_id,
        ctx.model_inventory_page_index,
        page,
        complete,
    )
    if complete:
        ctx.model_inventory_snapshot_id = None
        ctx.model_inventory_holdings = None
        ctx.model_inventory_offset = 0
        ctx.model_inventory_page_index = 0
    else:
        ctx.model_inventory_offset += len(page)
        ctx.model_inventory_page_index += 1


async def _publish_inventory_page(ctx: StorageNodeContext) -> None:
    """Advance one bounded authoritative inventory page; an outage leaves local bytes untouched."""
    if ctx.inventory_snapshot_id is None:
        ctx.inventory_snapshot_id = str(uuid.uuid4())
        ctx.inventory_after = None
    page, next_after = await await_storage_worker(
        ctx.store.list_objects_page,
        ctx.inventory_after,
        getattr(ctx.config, "inventory_page_size", 250),
    )
    entries = [
        {
            "volume_id": volume_id,
            "object_id": object_id,
            "ciphertext_size_bytes": size_bytes,
            "ciphertext_sha256": sha256,
        }
        for volume_id, object_id, size_bytes, sha256 in page
    ]
    complete = next_after is None
    await ctx.tracker.record_inventory_page(
        ctx.inventory_snapshot_id,
        entries,
        complete,
    )
    if complete:
        ctx.inventory_snapshot_id = None
        ctx.inventory_after = None
    else:
        ctx.inventory_after = next_after


async def _execute_erase_task(ctx: StorageNodeContext, task: dict) -> None:
    task_id = task.get("task_id")
    volume_id = task.get("volume_id")
    object_id = task.get("object_id")
    if not (
        isinstance(task_id, str)
        and task_id
        and isinstance(volume_id, str)
        and volume_id
        and isinstance(object_id, str)
        and object_id
        and task.get("storage_incarnation") == ctx.tracker.storage_incarnation
    ):
        return
    try:
        async with ctx.object_write_lock(volume_id, object_id):
            if task.get("reason") == "volume_deleted":
                await ctx.forget_volume_key(volume_id)
            was_present = await await_storage_worker(
                ctx.store.erase_generation,
                volume_id,
                object_id,
            )
        await ctx.tracker.record_erase_result(
            task_id,
            erased=True,
            file_was_present=was_present,
        )
    except Exception as exc:  # noqa: BLE001 - durable task remains retryable
        try:
            await ctx.tracker.record_erase_result(
                task_id,
                erased=False,
                error=f"local_erase_failure:{type(exc).__name__}",
            )
        except Exception as report_exc:  # noqa: BLE001
            logger.warning(
                f"ChuteFS could not report erase failure for {task_id}: {report_exc}"
            )
        raise


async def _periodic_erase(ctx: StorageNodeContext) -> None:
    interval = max(1, ctx.config.announce_interval_seconds)
    while True:
        try:
            tasks = await ctx.tracker.claim_erase_tasks(limit=25)
            for task in tasks:
                try:
                    await _execute_erase_task(ctx, task)
                except Exception as exc:  # noqa: BLE001 - isolate exact generations
                    logger.warning(
                        f"ChuteFS erase task {task.get('task_id')} failed: {exc}"
                    )
        except (
            Exception
        ) as exc:  # noqa: BLE001 - offline tracker/holder retries next poll
            logger.warning(f"ChuteFS erase task poll failed: {exc}")
        await asyncio.sleep(interval)


async def _periodic_repair(ctx: StorageNodeContext) -> None:
    """Execute validator-assigned re-replication: push held objects to their assigned targets,
    which announce themselves present. Best-effort per interval."""
    interval = ctx.config.repair_interval_seconds
    if interval <= 0:
        return
    while True:
        await asyncio.sleep(interval)
        try:
            tasks = await ctx.tracker.repair_tasks()
        except (
            Exception
        ) as exc:  # noqa: BLE001 - repair is best-effort; retry next interval
            logger.warning(f"ChuteFS repair task fetch failed: {exc}")
            continue
        for task in tasks:
            try:
                await _execute_repair_task(ctx, task)
            except Exception as exc:  # noqa: BLE001 - isolate each repair task
                logger.warning(
                    f"ChuteFS repair task {task.get('object_id')} failed: {exc}"
                )


class CheckpointRefused(RuntimeError):
    """A checkpoint tick refused to write (the reason was reported under its capability)."""


def _request_checkpoint(config: StorageNodeConfig) -> dict:
    """POST /luks/checkpoint over the guest's attested mTLS identity; the validated volume entry."""
    with httpx.Client(
        base_url=config.api_base(),
        verify=volume_setup._validator_ssl_context(config),
        timeout=30.0,
    ) as client:
        response = client.post(
            f"/servers/{config.server_id}/luks/checkpoint",
            json={"volumes": [volume_setup.VOLUME_NAME]},
            headers=volume_setup._cert_bound_headers(config, {}),
        )
        response.raise_for_status()
        document = response.json()
    volume = (document.get("volumes") or {}).get(volume_setup.VOLUME_NAME)
    nonce = document.get("confirm_nonce")
    if not isinstance(volume, dict) or not isinstance(nonce, str) or not nonce:
        raise RuntimeError("Storage LUKS checkpoint response is malformed.")
    for name in ("generation", "confirmed_generation"):
        value = volume.get(name)
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise RuntimeError(f"Storage LUKS checkpoint response has no valid {name}.")
    if volume["generation"] != volume["confirmed_generation"] + 1 or not isinstance(
        volume.get("lease_reused"), bool
    ):
        raise RuntimeError("Storage LUKS checkpoint lease does not follow the floor.")
    return {**volume, "confirm_nonce": nonce}


def _canonical_identity(identity) -> tuple | None:
    if not isinstance(identity, dict):
        return None
    try:
        luks_uuid = str(uuid.UUID(str(identity.get("luks_uuid"))))
    except ValueError:
        return None
    return (luks_uuid, identity.get("header_sha256"), identity.get("header_bytes"))


def checkpoint_generation_once(config: StorageNodeConfig) -> int:
    """One generation checkpoint of the mounted ``chutefs-data`` volume.

    Leases floor+1 from ``/luks/checkpoint``, re-inspects the header (else
    ``checkpoint_header_changed``), classifies the disk generation like the setup run (else
    ``checkpoint_generation_mismatch``), writes the leased generation with fsync and confirms it.
    Returns the generation; raises on any failure, before anything is written when refused.
    """
    issued = _request_checkpoint(config)
    lease = volume_setup.LuksGenerationLease(
        current_key=None,
        next_key="",
        confirm_nonce=issued["confirm_nonce"],
        generation=issued["generation"],
        confirmed_generation=issued["confirmed_generation"],
        lease_reused=issued["lease_reused"],
    )

    def refuse(reason: str, message: str, disk_generation: int | None = None):
        volume_setup._report_refusal(
            config, lease.confirm_nonce, reason, lease.generation, disk_generation
        )
        return CheckpointRefused(message)

    try:
        copy = volume_setup._inspect_header(volume_setup.DEVICE)
    except luks_policy.LuksPolicyError as exc:
        raise refuse(
            "checkpoint_header_changed",
            f"The on-disk LUKS header violates the storage policy ({exc.code}).",
        ) from exc
    try:
        identity = luks_policy.identity(copy.facts)
        recorded = _canonical_identity(issued.get("recorded_identity"))
        if recorded is None or _canonical_identity(identity) != recorded:
            raise refuse(
                "checkpoint_header_changed",
                "The on-disk LUKS header no longer matches the recorded identity.",
            )
        try:
            disk_generation = volume_setup._read_disk_generation(config.data_dir)
        except RuntimeError as exc:
            raise refuse(
                "checkpoint_generation_mismatch", f"Unreadable marker: {exc}"
            ) from exc
        if volume_setup.classify_disk_generation(disk_generation, lease) is not None:
            raise refuse(
                "checkpoint_generation_mismatch",
                f"Disk generation {disk_generation} does not fit checkpoint lease "
                f"{lease.generation} (confirmed {lease.confirmed_generation}).",
                disk_generation,
            )
        volume_setup._write_disk_generation(config.data_dir, lease.generation)
        volume_setup._confirm(
            config,
            lease.confirm_nonce,
            False,
            generation=lease.generation,
            identity=identity,
            disk_generation=disk_generation,
            luks_integrity=luks_policy.integrity_wire_value(copy.facts),
            accepted_results=frozenset({"confirmed", "already_confirmed"}),
        )
    finally:
        copy.close()
    return lease.generation


async def generation_checkpoint_task(ctx: StorageNodeContext) -> None:
    """Advance the validator-held floor of the mounted volume every checkpoint interval.

    Sleep-first: the boot confirm has just set the floor and the agent re-attests shortly after, so
    an immediate tick would race that verdict. A failed tick is logged and retried next tick; the
    volume keeps serving.
    """
    interval = ctx.config.generation_checkpoint_seconds
    while True:
        await asyncio.sleep(interval)
        try:
            generation = await await_storage_worker(
                checkpoint_generation_once, ctx.config
            )
            logger.info(f"ChuteFS checkpoint confirmed generation {generation}")
        except Exception as exc:  # noqa: BLE001 - never stop serving
            logger.warning(f"ChuteFS checkpoint failed; retrying next tick: {exc}")


async def _model_holdings(ctx: StorageNodeContext) -> list[dict]:
    rows = await await_storage_worker(ctx.store.list_models)
    return [
        {"repo_id": repo_id, "revision": revision, "bytes": nbytes}
        for repo_id, revision, nbytes in rows
    ]


async def _periodic_announce(ctx: StorageNodeContext) -> None:
    """Retry crash receipts and refresh model holdings plus capacity/liveness."""
    interval = ctx.config.announce_interval_seconds
    while True:
        try:
            await _recover_pending_replications(ctx)
            removed_staging = await await_storage_worker(
                ctx.store.cleanup_staging,
                getattr(ctx.config, "stale_staging_seconds", 24 * 3600),
            )
            evicted_models = await ctx.enforce_model_cache_budget()
            holdings = await _model_holdings(ctx)
            await _publish_model_inventory_page(ctx, holdings)
            await _publish_inventory_page(ctx)
            disk_free_gb = await await_storage_worker(ctx.store.disk_free_gb)
            logger.debug(
                f"ChuteFS announce: {len(holdings)} model holdings, "
                f"free={disk_free_gb}GB, "
                f"staging_removed={removed_staging}, models_evicted={len(evicted_models)}"
            )
        except (
            Exception
        ) as exc:  # noqa: BLE001 - heartbeat is best-effort; retry next interval
            logger.warning(f"ChuteFS announce heartbeat failed: {exc}")
        await asyncio.sleep(interval)


async def _drain_service_tasks(
    ctx: StorageNodeContext, background_tasks: list[asyncio.Task]
) -> None:
    """Cancel and drain every service-owned task without releasing volume ownership."""
    for task in background_tasks:
        task.cancel()
    await asyncio.gather(
        ctx.stop_model_ensures(),
        *background_tasks,
        return_exceptions=True,
    )


def run() -> None:
    # Pydantic supplies the aliased required CHUTES_SERVER_ID value from the environment.
    config = StorageNodeConfig()  # type: ignore[call-arg]
    store = ContentStore(config.data_dir, config.models_dir, config.objects_dir)
    removed_staging = store.cleanup_staging(max_age_seconds=0)
    removed_model_staging = store.cleanup_model_staging(max_age_seconds=0)
    if removed_staging or removed_model_staging:
        logger.info(
            f"ChuteFS removed {removed_staging} crash-left upload staging files and "
            f"{removed_model_staging} crash-left model staging attempts"
        )
    storage_incarnation = load_storage_incarnation(config.data_dir)
    tracker = StorageTracker(config, storage_incarnation)
    ctx = StorageNodeContext(config, store, tracker)
    app = build_app(ctx)
    background_tasks: list[asyncio.Task] = []

    @app.on_event("startup")
    async def _startup():
        await _rebind_rotated_storage_certificate(ctx)
        await _recover_pending_replications(ctx)
        background_tasks.extend(
            [
                asyncio.create_task(_periodic_announce(ctx)),
                asyncio.create_task(_periodic_repair(ctx)),
                asyncio.create_task(_periodic_erase(ctx)),
                asyncio.create_task(periodic_reseal(ctx)),
                asyncio.create_task(generation_checkpoint_task(ctx)),
            ]
        )

    @app.on_event("shutdown")
    async def _shutdown():
        await _drain_service_tasks(ctx, background_tasks)

    logger.info(
        f"Starting ChuteFS storage node: server_id={config.server_id} "
        f"incarnation={storage_incarnation} data_dir={config.data_dir} "
        f"listen={config.listen_host}:{config.listen_port}"
    )
    # Peers pin this attestation-bound serving cert. Source identity for replication is established
    # by its attested-key signature; owner operations use validator grants.
    try:
        uvicorn.run(
            app,
            host=config.listen_host,
            port=config.listen_port,
            ssl_certfile=config.cert_path,
            ssl_keyfile=config.key_path,
            log_level=logging.INFO,
        )
    finally:
        store.close()


if __name__ == "__main__":
    run()
