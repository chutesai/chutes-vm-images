"""Re-seal a validator-keyed object under its customer-custody key.

The source plaintext exists only inside this attested storage guest, and only the new ciphertext is
replicated. The validator hands out reseal tasks (``tracker.reseal_tasks``); each task names the
source object, a fresh target object generation, the target's key epoch, policy and salt, and the
replica peers.
"""
import asyncio
import base64
import hashlib
from contextlib import AsyncExitStack
from loguru import logger
from chutes_storage_node import crypto
from chutes_storage_node.custody import CustodyClient
from chutes_storage_node.publication import write_async
from chutes_storage_node.worker import await_storage_worker


def _require_source_evidence(task):
    """Return the source's tracker-anchored salt and plaintext hash, both required.

    CFS6 is the only source container, and every validator reseal task carries both. A task
    without either is refused before any key, tracker call or capacity reservation.
    """
    salt = task.get("source_salt")
    expected = task.get("source_plaintext_sha256")
    if not isinstance(salt, str) or not salt:
        raise ValueError("Reseal task lacks the source salt")
    if (
        not isinstance(expected, str)
        or len(expected) != 64
        or any(character not in "0123456789abcdef" for character in expected)
    ):
        raise ValueError("Reseal task lacks the source plaintext hash")
    source_salt = base64.b64decode(salt, validate=True)
    if len(source_salt) != 32:
        raise ValueError("Reseal source salt is not a 32-byte tracker salt")
    return source_salt, expected


async def reseal_one(ctx, task):
    """Re-seal one task's source object as its target generation and replicate it.

    The source is decrypted with the validator-held key and checked against the task's size and
    plaintext hash while it streams, then sealed under the custody key the customer's authority
    releases. Returns the tracker's answer to ``complete_reseal``; any failure raises.
    """
    from chutes_storage_node.router import _iter_to_async, replicate_object
    if not ctx.config.custody_client_enabled:
        raise ValueError("Custody reseal is disabled")
    if type(task.get("attempt")) is not int or task["attempt"] < 1 or task["source_object_id"] == task["target_object_id"]:
        raise ValueError("Invalid reseal identity")
    source_salt, source_plaintext_sha256 = _require_source_evidence(task)
    volume_id=task["volume_id"]
    if ctx.config.server_id not in {peer["server_id"] for peer in task["replicas"]}:
        raise ValueError("Reseal source is not an assigned ciphertext target")
    # Revalidate assignment over this process's authenticated storage channel, not task hints.
    authorization=await ctx.tracker.replica_authorization(task["target_object_id"])
    if authorization.get("object_id")!=task["target_object_id"] or authorization.get("generation")!=task["target_generation"] or authorization.get("volume_id")!=volume_id:
        raise ValueError("Reseal target generation changed")
    if authorization.get("key_epoch")!=task["target_key_epoch"] or authorization.get("policy_id")!=task["target_policy_id"] or authorization.get("salt")!=task["target_salt"]:
        raise ValueError("Reseal target authority changed")
    # The new key comes from the customer's authority, the old one from the validator.
    descriptor=await ctx.tracker.volume_custody(volume_id)
    custody=CustodyClient(ctx.config)
    new_key=await custody.release_volume_key(descriptor,key_epoch=task["target_key_epoch"],policy_id=task["target_policy_id"])
    old_key=await ctx.tracker.fetch_volume_key(volume_id)
    target_salt=base64.b64decode(task["target_salt"],validate=True)
    if len(target_salt) != 32 or target_salt == source_salt:
        raise ValueError("Reseal requires a fresh tracker salt")
    exact=crypto.ciphertext_size_for_plaintext(task["source_size_bytes"])
    reservation_id="reseal:"+task["task_id"]+":"+str(task["attempt"])
    if not await ctx.reserve_capacity(reservation_id,exact):raise ValueError("Insufficient reseal capacity")
    try:
        async with AsyncExitStack() as stack:
            # Both object locks, in sorted order so two reseals cannot deadlock.
            for object_id in sorted([task["source_object_id"],task["target_object_id"]]):
                await stack.enter_async_context(ctx.object_write_lock(volume_id,object_id))
            digest=hashlib.sha256();size=0
            record={"receipt_kind":"direct","volume_id":volume_id,"object_id":task["target_object_id"]}
            plaintext=crypto.decrypt_stream(old_key,ctx.store.read_object(volume_id,task["source_object_id"]),volume_id=volume_id,object_id=task["source_object_id"],salt=source_salt)
            async def hashed():
                nonlocal size
                async for chunk in _iter_to_async(plaintext):
                    size+=len(chunk)
                    if size>task["source_size_bytes"]:raise ValueError("Reseal source size exceeded")
                    digest.update(chunk)
                    yield chunk
                if (
                    size != task["source_size_bytes"]
                    or digest.hexdigest() != source_plaintext_sha256
                ):
                    raise ValueError("Reseal source plaintext integrity mismatch")
                record["plaintext_size_bytes"]=size
                record["plaintext_sha256"]=digest.hexdigest()
            sealed=crypto.encrypt_async(new_key,volume_id,task["target_object_id"],target_salt,hashed())
            written,cipher_sha,created,journal=await write_async(ctx.store,volume_id,task["target_object_id"],sealed,max_bytes=ctx.config.max_object_bytes,expected_bytes=exact,publication_record=record)
            recorded=await ctx.tracker.announce_replicas([{"object_id":task["target_object_id"],"status":"stored","ciphertext_sha256":cipher_sha,"ciphertext_size_bytes":written,"plaintext_size_bytes":size,"plaintext_sha256":digest.hexdigest()}])
            if recorded!=1:raise ValueError("Reseal receipt was not accepted")
            if journal is not None:await await_storage_worker(ctx.store.remove_replication_journal,journal)
        # Network replication sends ciphertext only. Existing capabilities bind both incarnations.
        for peer in task["replicas"]:
            if peer["server_id"]!=ctx.config.server_id:
                if not await replicate_object(ctx,volume_id,task["target_object_id"],peer,cipher_sha,written):
                    raise ValueError("Reseal ciphertext replication incomplete")
        return await ctx.tracker.complete_reseal(task["task_id"],task["attempt"],digest.hexdigest())
    finally:
        custody.forget(volume_id)
        await ctx.release_capacity(reservation_id)


async def periodic_reseal(ctx):
    """Poll for reseal tasks every 30 seconds while the custody client is enabled.

    A failed task is reported to the tracker (``fail_reseal``) and stops the current batch; the
    next poll fetches the pending tasks again.
    """
    if not ctx.config.custody_client_enabled:return
    while True:
        try:
            for task in await ctx.tracker.reseal_tasks():
                try:
                    await reseal_one(ctx,task)
                except Exception:
                    await ctx.tracker.fail_reseal(task["task_id"],task["attempt"])
                    raise
        except asyncio.CancelledError:
            raise
        except Exception:
            # The lease expires; keys, old objects and unresolved custody remain intact.
            logger.warning("Custody reseal remains pending after a failed attempt")
        await asyncio.sleep(30)
