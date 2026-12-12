"""The storage node's custody reseal (``chutes_storage_node.reseal``) over real local
encrypted files, with the validator's task, the custody authority and the replication mocked; no
hardware or network.
"""
import base64
import hashlib
import os
import struct
from types import SimpleNamespace
import pytest
from chutes_storage_node import crypto, reseal
from test_storage_replica_receipts import _context, RecordingTracker

# ChuteFS volume and object ids are the validator's UUIDs.
VOLUME = "0b8f5c2e-6d1a-4e3b-9c7d-2a4f6e8b0c1d"
SOURCE = "5e7a9c1b-3d2f-4a6e-8b0c-1d3f5a7c9e2b"
TARGET = "8c1e3a5d-7f9b-4c2e-a6d8-0f2b4d6e8a1c"


def _non_cfs6_source(kind):
    """Hand-built v1 and CFS2-CFS4 container prefixes (the CFS6-only reader refuses them before
    any decryption, so no valid ciphertext is needed)."""
    frame = struct.pack(">I", 48) + os.urandom(48)
    return {
        "v1": os.urandom(8) + frame,
        "CFS2": b"CFS2" + os.urandom(32) + frame,
        "CFS3": b"CFS3" + frame,
        "CFS4": b"CFS4" + frame,
    }[kind]


async def prepare(tmp_path, monkeypatch, kind, *, corrupt_expected=False):
    tracker=RecordingTracker();ctx=_context(tmp_path,tracker);ctx.config.custody_client_enabled=True
    plaintext=b'private source payload '*4096
    old_key=base64.b64encode(b'o'*32).decode();new_key=base64.b64encode(b'n'*32).decode()
    source_salt=b's'*32;target_salt=b't'*32
    if kind == "CFS6":
        async def source():yield plaintext
        blob=b''.join([chunk async for chunk in crypto.encrypt_async(old_key,VOLUME,SOURCE,source_salt,source())])
    else:
        blob = _non_cfs6_source(kind)
    # The validator's reseal task always sends the source salt and the source plaintext hash,
    # whatever the source container is (the CFS6-only reader refuses the others).
    source_salt_b64 = base64.b64encode(source_salt).decode()
    path=ctx.store.object_path(VOLUME,SOURCE);path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(blob)
    task={'task_id':'task','attempt':1,'volume_id':VOLUME,'source_object_id':SOURCE,'source_generation':'old','source_salt':source_salt_b64,'source_plaintext_sha256':('0'*64 if corrupt_expected else hashlib.sha256(plaintext).hexdigest()),'source_size_bytes':len(plaintext),'target_object_id':TARGET,'target_generation':'new','target_salt':base64.b64encode(target_salt).decode(),'target_policy_id':'1'*64,'target_key_epoch':1,'replicas':[{'server_id':ctx.config.server_id},{'server_id':'replica'}]}
    async def auth(object_id):return {'object_id':object_id,'generation':'new','volume_id':VOLUME,'key_epoch':1,'policy_id':'1'*64,'salt':task['target_salt']}
    async def descriptor(volume):return {'volume_id':volume}
    async def old(volume):return old_key
    async def new(*args,**kwargs):return new_key
    async def complete(*args):return {'state':'resealed'}
    tracker.replica_authorization=auth;tracker.volume_custody=descriptor;tracker.fetch_volume_key=old;tracker.complete_reseal=complete
    monkeypatch.setattr(reseal,'CustodyClient',lambda _:SimpleNamespace(release_volume_key=new,forget=lambda _:None))
    sent=[]
    async def replicate(ctx,volume_id,object_id,peer,sha,size):
        ciphertext=ctx.store.object_path(volume_id,object_id).read_bytes()
        assert plaintext not in ciphertext
        assert hashlib.sha256(ciphertext).hexdigest()==sha
        assert len(ciphertext)==size
        sent.append(ciphertext)
        return True
    from chutes_storage_node import router
    monkeypatch.setattr(router,'replicate_object',replicate)
    return ctx,task,plaintext,blob,new_key,target_salt,sent


@pytest.mark.asyncio
async def test_cfs6_source_reseals_locally_and_replicates_ciphertext(tmp_path, monkeypatch):
    ctx, task, plaintext, old_blob, new_key, salt, sent = await prepare(tmp_path, monkeypatch, "CFS6")
    try:
        assert old_blob.startswith(crypto.MAGIC_V6)
        assert (await reseal.reseal_one(ctx, task))["state"] == "resealed"
        assert ctx.store.object_path(VOLUME, SOURCE).read_bytes() == old_blob
        target = ctx.store.object_path(VOLUME, TARGET).read_bytes()
        assert target.startswith(crypto.MAGIC_V6) and target != old_blob
        assert len(target) == crypto.ciphertext_size_for_plaintext(len(plaintext))
        opened = crypto.decrypt_stream(new_key, iter([target]), volume_id=VOLUME, object_id=TARGET, salt=salt)
        assert b"".join(opened) == plaintext
        assert sent == [target]
        assert ctx.tracker.receipts[0]["plaintext_sha256"] == hashlib.sha256(plaintext).hexdigest()
    finally:
        ctx.store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["v1", "CFS2", "CFS3", "CFS4"])
async def test_non_cfs6_sources_are_refused_without_publishing(tmp_path, monkeypatch, kind):
    """The reseal reads only CFS6 sources: the lazy read refuses any other source before any
    decryption, after the CFS6 header reached only the staging file, which is discarded: no
    target, receipt or replication."""
    ctx, task, _, old_blob, _, _, sent = await prepare(tmp_path, monkeypatch, kind)
    try:
        with pytest.raises(ValueError, match="unsupported ChuteFS container"):
            await reseal.reseal_one(ctx, task)
        assert ctx.store.object_path(VOLUME, SOURCE).read_bytes() == old_blob
        assert not ctx.store.has_object(VOLUME, TARGET)
        assert not sent and not ctx.tracker.receipts
        assert not ctx.store.list_replication_journals()
        assert not list((tmp_path / "chutefs" / "objects" / ".staging").rglob("*.part"))
    finally:
        ctx.store.close()


@pytest.mark.asyncio
async def test_wrong_source_plaintext_hash_never_publishes_target(tmp_path,monkeypatch):
    ctx,task,_,blob,_,_,sent=await prepare(tmp_path,monkeypatch,'CFS6',corrupt_expected=True)
    try:
        with pytest.raises(ValueError,match='integrity mismatch'):await reseal.reseal_one(ctx,task)
        assert ctx.store.object_path(VOLUME,SOURCE).read_bytes()==blob
        assert not ctx.store.has_object(VOLUME,TARGET)
        assert not sent and not ctx.tracker.receipts
    finally:ctx.store.close()


_ABSENT = object()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("source_salt", _ABSENT, "lacks the source salt"),
        ("source_salt", None, "lacks the source salt"),
        ("source_salt", "", "lacks the source salt"),
        ("source_salt", base64.b64encode(b"s" * 16).decode(), "32-byte tracker salt"),
        ("source_plaintext_sha256", _ABSENT, "lacks the source plaintext hash"),
        ("source_plaintext_sha256", None, "lacks the source plaintext hash"),
        ("source_plaintext_sha256", "", "lacks the source plaintext hash"),
        ("source_plaintext_sha256", "A" * 64, "lacks the source plaintext hash"),
    ],
    ids=[
        "salt-absent",
        "salt-null",
        "salt-empty",
        "salt-16-bytes",
        "hash-absent",
        "hash-null",
        "hash-empty",
        "hash-not-lowercase-hex",
    ],
)
async def test_reseal_task_without_source_evidence_is_refused_before_any_key(
    tmp_path, monkeypatch, field, value, message
):
    """The source salt and the source plaintext hash are required. A task without either is
    refused before the tracker, the custody authority or the volume key is reached, before capacity
    is reserved, and nothing is published."""
    ctx, task, _, blob, _, _, sent = await prepare(tmp_path, monkeypatch, "CFS6")
    reached = []

    def forbidden(name):
        async def call(*args, **kwargs):
            reached.append(name)
            raise AssertionError(f"{name} reached before the task was refused")

        return call

    for name in (
        "replica_authorization",
        "volume_custody",
        "fetch_volume_key",
        "announce_replicas",
        "complete_reseal",
    ):
        setattr(ctx.tracker, name, forbidden(name))
    monkeypatch.setattr(ctx, "reserve_capacity", forbidden("reserve_capacity"))
    monkeypatch.setattr(
        reseal, "CustodyClient", lambda _config: reached.append("CustodyClient")
    )
    if value is _ABSENT:
        del task[field]
    else:
        task[field] = value
    try:
        with pytest.raises(ValueError, match=message):
            await reseal.reseal_one(ctx, task)
        assert reached == []
        assert ctx.store.object_path(VOLUME, SOURCE).read_bytes() == blob
        assert not ctx.store.has_object(VOLUME, TARGET)
        assert not sent and not ctx.tracker.receipts
    finally:
        ctx.store.close()
