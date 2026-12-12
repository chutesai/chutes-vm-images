"""Volume keys from a customer's custody authority, held only in memory, for node-sealed volumes.

At most 300 seconds in memory, with a new attested release at least every 60 seconds.
Private format-5 (CFS7) mounts never call this client: their keys are released to the workload instead.
"""
from __future__ import annotations

import asyncio
import base64
import time
from collections import OrderedDict
from pathlib import Path
from cryptography.hazmat.primitives import serialization
from chutes_guest_common.custody_contracts import VolumeCustodyDescriptorV1
from chutes_guest_common.custody_crypto import document_value, verify_policy_chain
from chutes_guest_common.custody_recipient import AttestedCustodyRecipient
from chutes_guest_common.custody_client import CustodyAuthorityUnavailable


class CustodyClient:
    def __init__(self, config, *, clock=time.monotonic, recipient_factory=AttestedCustodyRecipient):
        self.config, self.clock, self.recipient_factory = config, clock, recipient_factory
        self.cache = OrderedDict()
        self.lock = asyncio.Lock()

    def forget(self, volume_id):
        for identity in list(self.cache):
            if identity[0] == volume_id:
                del self.cache[identity]

    async def release_volume_key(self, descriptor, *, key_epoch=None, policy_id=None):
        descriptor = VolumeCustodyDescriptorV1.model_validate(descriptor)
        if not self.config.custody_client_enabled or descriptor.custody_mode not in ("customer", "hosted_blind", "migrating"):
            raise CustodyAuthorityUnavailable("custody_mode_conflict")
        if descriptor.custody_mode == "migrating":
            if policy_id != descriptor.target_policy_id or key_epoch != descriptor.target_key_epoch:
                raise CustodyAuthorityUnavailable("custody migration target binding mismatch")
        elif policy_id != descriptor.policy_id or key_epoch is None:
            raise CustodyAuthorityUnavailable("custody epoch/policy binding required")
        policy = verify_policy_chain(descriptor.policy_chain, policy_id)
        if policy.authority != descriptor.authority or policy.policy_generation != descriptor.policy_generation:
            raise CustodyAuthorityUnavailable("custody policy locator mismatch")
        identity = (descriptor.volume_id, policy_id, key_epoch, descriptor.policy_generation)
        async with self.lock:
            cached = self.cache.get(identity)
            freshness = min(self.config.custody_key_cache_ttl_seconds, 60)
            if cached and self.clock() - cached[1] < freshness:
                self.cache.move_to_end(identity)
                return cached[0]
            self.cache.pop(identity, None)
            try:
                recipient_policy = next(item for item in policy.recipients if item.kind == "storage_td" and descriptor.volume_id in item.subjects)
                selector = recipient_policy.selectors
                # Labels are policy claims; the custody authority checks the actual quote against
                # the customer's exact measurements rather than accepting these labels.
                certificate, private = await asyncio.to_thread(self._identity)
                async def quote(nonce):
                    from chutes_guest_services.providers.base import detect_tee_type, get_quote_provider
                    tee = detect_tee_type()
                    if tee != selector.tee_type:
                        raise CustodyAuthorityUnavailable("custody recipient TEE mismatch")
                    provider = get_quote_provider(tee)
                    raw = await provider.get_quote(nonce, cert_path=self.config.cert_path)
                    chain = getattr(provider, "last_cert_chain", None)
                    return {"quote": base64.b64encode(raw).decode(), "tee_type": tee, "snp_cert_chain": base64.b64encode(chain).decode() if chain else None}
                recipient = self.recipient_factory(document_value(descriptor.authority), policy_id, descriptor.policy_generation, cert_pem=certificate, private_key=private, quote=quote)
                claims = {"config_id": self.config.process_incarnation or self.config.server_id, "user_id": policy.owner_id, "chute_id": None, "job_id": None, "container_manifest_digest": self.config.running_image_sha256 or "storage-image-measured-by-quote", "server_id": self.config.server_id, "lease_id": None, "lease_generation": None, "recipient_kind": "storage_td", "issued_at": int(time.time()), "measurement_name": selector.measurement_name, "measurement_version": selector.measurement_version, "config_fingerprint": selector.config_fingerprint, "trust_set_fingerprint": selector.trust_set_fingerprint}
                plaintext = await recipient.release(claims, subject_kind="volume_key", subject_id=descriptor.volume_id, key_epoch=key_epoch)
                if len(plaintext) != 32:
                    raise CustodyAuthorityUnavailable("custody volume key length mismatch")
                key = base64.b64encode(plaintext).decode()
            except Exception:
                self.forget(descriptor.volume_id)
                raise
            self.cache[identity] = (key, self.clock())
            while len(self.cache) > self.config.key_cache_max_entries:
                self.cache.popitem(last=False)
            return key

    async def authority(self, descriptor, *, policy_id):
        """The customer-approved authority keys and policy generation for the SAME descriptor a
        volume key is released from: the chain is verified against the policy id that
        release binds, the keys come from the authority and are filtered by the customer's
        locator pins. Cached for at most 60 s (the key cache's discipline)."""
        from chutes_guest_common.custody_client import CustodyAuthorityClient

        descriptor = VolumeCustodyDescriptorV1.model_validate(descriptor)
        if not self.config.custody_client_enabled or descriptor.custody_mode not in (
                "customer", "hosted_blind", "migrating"):
            raise CustodyAuthorityUnavailable("custody_mode_conflict")
        expected = descriptor.target_policy_id if descriptor.custody_mode == "migrating" else descriptor.policy_id
        if policy_id != expected:
            raise ValueError("custody requester policy differs from the descriptor's release")
        policy = verify_policy_chain(descriptor.policy_chain, policy_id)
        if policy.authority != descriptor.authority or policy.policy_generation != descriptor.policy_generation:
            raise ValueError("custody policy locator mismatch")
        # Keyed by the volume first, like the key entries, so forget(volume_id) evicts it too.
        identity = (descriptor.volume_id, "authority", policy_id, descriptor.policy_generation)
        async with self.lock:
            cached = self.cache.get(identity)
            if cached and self.clock() - cached[1] < min(self.config.custody_key_cache_ttl_seconds, 60):
                self.cache.move_to_end(identity)
                return cached[0]
            self.cache.pop(identity, None)
            client = CustodyAuthorityClient(descriptor.authority, policy_id)
            loaded = await client.load_policy()
            if loaded.policy_generation != descriptor.policy_generation:
                raise CustodyAuthorityUnavailable("custody policy generation changed")
            value = (descriptor.policy_generation, dict(client.authority_keys))
            self.cache[identity] = (value, self.clock())
            while len(self.cache) > self.config.key_cache_max_entries:
                self.cache.popitem(last=False)
            return value

    def _identity(self):
        return Path(self.config.cert_path).read_text(), serialization.load_pem_private_key(Path(self.config.key_path).read_bytes(), password=None)
