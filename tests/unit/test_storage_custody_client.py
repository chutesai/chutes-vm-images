"""The storage node's custody client (``chutes_storage_node.custody``) over a
synthetic custody recipient: no hardware quote is made and no request reaches a custody authority."""
import time
from types import SimpleNamespace
import pytest
from cryptography.hazmat.primitives.asymmetric import ed25519
from chutes_guest_common.custody_contracts import *
from chutes_guest_common.custody_crypto import key_id, derive_policy_id, sign_document, public_pem, document_value
from chutes_storage_node.custody import CustodyClient


def descriptor():
    owner, authority = ed25519.Ed25519PrivateKey.generate(), ed25519.Ed25519PrivateKey.generate()
    policy_id=derive_policy_id([key_id(owner)],'owner')
    policy=CustodyPolicyV1(policy_id=policy_id,owner_id='owner',policy_generation=1,custody_mode='customer',authority=AuthorityLocator(endpoint='https://authority.example',ca_sha256='1'*64,ca_pem='test-only-ca',key_ids=[key_id(authority)]),signers=KeyThreshold(key_ids=[key_id(owner)],threshold=1),recovery=KeyThreshold(key_ids=[key_id(owner)],threshold=1),recipients=[RecipientPolicy(kind='storage_td',selectors=RecipientSelector(tee_type='tdx',measurement_name='storage-test',measurement_version='1',config_fingerprint='2'*64,trust_set_fingerprint='3'*64,measurements={'mrtd':'4'*96}),subjects=['volume'])],issued_at=int(time.time())-1,not_after=int(time.time())+3600)
    chain=PolicyChain(policies=[sign_document(policy,owner)],public_keys={key_id(owner):public_pem(owner)})
    return VolumeCustodyDescriptorV1(volume_id='volume',custody_mode='customer',policy_id=policy_id,policy_generation=1,authority=policy.authority,current_key_epoch=1,policy_chain=chain)


def config():
    return SimpleNamespace(custody_client_enabled=True,custody_key_cache_ttl_seconds=300,key_cache_max_entries=2,process_incarnation='storage-boot',server_id='server',running_image_sha256='sha256:'+'4'*64)


@pytest.mark.asyncio
async def test_custody_cache_revalidates_with_fresh_release_after_sixty_seconds(monkeypatch):
    calls=[]
    class Recipient:
        def __init__(self,*args,**kwargs):pass
        async def release(self,claims,**kwargs):
            calls.append((claims,kwargs))
            return b'k'*32
    now=[0]
    client=CustodyClient(config(),clock=lambda:now[0],recipient_factory=Recipient)
    monkeypatch.setattr(client,'_identity',lambda:('cert','private'))
    desc=descriptor()
    first=await client.release_volume_key(desc,key_epoch=1,policy_id=desc.policy_id)
    now[0]=59
    assert await client.release_volume_key(desc,key_epoch=1,policy_id=desc.policy_id)==first
    assert len(calls)==1
    now[0]=61
    assert await client.release_volume_key(desc,key_epoch=1,policy_id=desc.policy_id)==first
    assert len(calls)==2


@pytest.mark.asyncio
async def test_revocation_or_outage_clears_cached_key_without_fallback(monkeypatch):
    failing=[False]
    class Recipient:
        def __init__(self,*args,**kwargs):pass
        async def release(self,*args,**kwargs):
            if failing[0]:raise ValueError('revoked')
            return b'k'*32
    now=[0]
    client=CustodyClient(config(),clock=lambda:now[0],recipient_factory=Recipient)
    monkeypatch.setattr(client,'_identity',lambda:('cert','private'))
    desc=descriptor()
    await client.release_volume_key(desc,key_epoch=1,policy_id=desc.policy_id)
    failing[0]=True;now[0]=61
    with pytest.raises(ValueError,match='revoked'):await client.release_volume_key(desc,key_epoch=1,policy_id=desc.policy_id)
    assert not client.cache


@pytest.mark.asyncio
async def test_wrong_policy_missing_epoch_and_pending_fail_closed():
    desc=descriptor();client=CustodyClient(config())
    with pytest.raises(ValueError):await client.release_volume_key(desc,key_epoch=1,policy_id='0'*64)
    with pytest.raises(ValueError):await client.release_volume_key(desc,policy_id=desc.policy_id)
    with pytest.raises(ValueError):await client.release_volume_key(desc.model_copy(update={'custody_mode':'custody_pending'}),key_epoch=1,policy_id=desc.policy_id)


# Requester-capability authority keys for the same descriptor -------------


def _load_policy_stub(monkeypatch, *, generation=None, keys=None):
    from chutes_guest_common import custody_client

    calls = []

    async def load_policy(self):
        calls.append(self.policy_id)
        self.authority_keys = dict(keys or {"e" * 64: "published-key"})
        policy = SimpleNamespace(policy_generation=generation or 1)
        self.policy = policy
        return policy

    monkeypatch.setattr(custody_client.CustodyAuthorityClient, "load_policy", load_policy)
    return calls


@pytest.mark.asyncio
async def test_requester_authority_keys_come_from_the_same_descriptor(monkeypatch):
    calls = _load_policy_stub(monkeypatch)
    now = [0]
    client = CustodyClient(config(), clock=lambda: now[0])
    desc = descriptor()
    generation, keys = await client.authority(desc, policy_id=desc.policy_id)
    assert generation == desc.policy_generation and keys == {"e" * 64: "published-key"}
    now[0] = 59
    assert await client.authority(desc, policy_id=desc.policy_id) == (generation, keys)
    assert calls == [desc.policy_id]
    now[0] = 61
    await client.authority(desc, policy_id=desc.policy_id)
    assert calls == [desc.policy_id] * 2


@pytest.mark.asyncio
async def test_requester_authority_refuses_another_policy_or_generation(monkeypatch):
    _load_policy_stub(monkeypatch, generation=2)
    client = CustodyClient(config())
    desc = descriptor()
    with pytest.raises(ValueError):
        await client.authority(desc, policy_id="0" * 64)
    with pytest.raises(ValueError, match="generation changed"):
        await client.authority(desc, policy_id=desc.policy_id)
    with pytest.raises(ValueError):
        await client.authority(desc.model_copy(update={"custody_mode": "custody_pending"}), policy_id=desc.policy_id)


@pytest.mark.asyncio
async def test_migrating_descriptor_binds_the_target_policy(monkeypatch):
    """While migrating, the capability's policy is the TARGET policy the release
    binds; the source policy id is refused."""
    _load_policy_stub(monkeypatch)
    client = CustodyClient(config())
    target = descriptor()
    migrating = target.model_copy(
        update={
            "custody_mode": "migrating",
            "policy_id": "0" * 64,
            "target_policy_id": target.policy_id,
            "target_key_epoch": 1,
        }
    )
    assert (await client.authority(migrating, policy_id=target.policy_id))[0] == 1
    with pytest.raises(ValueError):
        await client.authority(migrating, policy_id="0" * 64)


@pytest.mark.asyncio
async def test_forget_evicts_the_authority_cache_entry(monkeypatch):
    """``forget(volume_id)`` (called by ``forget_volume_key`` and a failed release) evicts the
    volume's authority-key entry as well as its key entries, so the next requester check reloads
    the authority keys."""
    calls = _load_policy_stub(monkeypatch)
    client = CustodyClient(config(), clock=lambda: 0)
    desc = descriptor()
    await client.authority(desc, policy_id=desc.policy_id)
    assert [identity[0] for identity in client.cache] == [desc.volume_id]
    client.forget(desc.volume_id)
    assert not client.cache
    await client.authority(desc, policy_id=desc.policy_id)
    assert calls == [desc.policy_id] * 2
    client.forget("another-volume")
    assert len(client.cache) == 1
