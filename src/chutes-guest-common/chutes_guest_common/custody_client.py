"""Pinned, bounded authority transport. No key-opening primitives or API settings.

The configured certificate pin is verified before transmitting signed payloads. Redirects
are forbidden. Authority state requires a caller nonce; a valid stale signature is insufficient.
"""

from __future__ import annotations

import hashlib
import json
import ssl
import time
import aiohttp
from cryptography import x509
from cryptography.hazmat.primitives import serialization
from .custody_contracts import (
    AuthorityLocator,
    CustodySignedDocumentV1,
    CustodyStateV1,
    PolicyChain,
)
from .custody_crypto import (
    canonical_bytes,
    verify_document,
    verify_policy_chain,
    key_id,
    load_public_key,
)


class CustodyAuthorityUnavailable(ValueError):
    pass


class CustodyAuthorityClient:
    def __init__(
        self,
        locator: AuthorityLocator,
        policy_id: str,
        *,
        timeout=30,
        max_bytes=4 * 1024 * 1024,
    ):
        self.locator = locator
        self.policy_id = policy_id
        self.timeout = timeout
        self.max_bytes = max_bytes
        self.policy = None
        self.chain = None
        self.authority_keys = {}
        self.high_water = None

    async def request(self, method, path, body=None, *, params=None):
        if not path.startswith("/") or ".." in path or "?" in path or "#" in path:
            raise CustodyAuthorityUnavailable("Invalid fixed custody operation")
        payload = canonical_bytes(body) if body is not None else None
        if payload and len(payload) > self.max_bytes:
            raise CustodyAuthorityUnavailable("Custody request exceeds limit")
        certificate = x509.load_pem_x509_certificate(self.locator.ca_pem.encode())
        if (
            hashlib.sha256(
                certificate.public_bytes(serialization.Encoding.DER)
            ).hexdigest()
            != self.locator.ca_sha256
        ):
            raise CustodyAuthorityUnavailable("Authority CA digest mismatch")
        pin = ssl.create_default_context(cadata=self.locator.ca_pem)
        pin.check_hostname = True
        pin.verify_mode = ssl.CERT_REQUIRED
        try:
            async with aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=self.timeout), trust_env=False
            ) as session:
                async with session.request(
                    method,
                    self.locator.endpoint + "/custody/v1" + path,
                    data=payload,
                    headers={"Content-Type": "application/json"},
                    params=params,
                    ssl=pin,
                    allow_redirects=False,
                ) as response:
                    raw = bytearray()
                    async for part in response.content.iter_chunked(65536):
                        raw.extend(part)
                        if len(raw) > self.max_bytes:
                            raise CustodyAuthorityUnavailable(
                                "Custody response exceeds limit"
                            )
                    if response.status != 200:
                        raise CustodyAuthorityUnavailable(
                            f"Authority rejected operation ({response.status})"
                        )
                    value = json.loads(raw)
                    if not isinstance(value, dict):
                        raise ValueError("Invalid custody response")
                    return value
        except Exception as exc:
            if isinstance(exc, CustodyAuthorityUnavailable):
                raise
            raise CustodyAuthorityUnavailable("custody_authority_unavailable") from exc

    async def load_policy(self):
        chain = PolicyChain.model_validate(
            await self.request("GET", "/policies", params={"policy_id": self.policy_id})
        )
        policy = verify_policy_chain(chain, self.policy_id)
        if policy.authority != self.locator:
            raise CustodyAuthorityUnavailable(
                "Policy does not authorize the supplied authority"
            )
        # Public authority keys are published separately and accepted only by customer pins.
        published = await self.request("GET", "/identity")
        keys = published.get("public_keys", {})
        accepted = {}
        for fingerprint in self.locator.key_ids:
            value = keys.get(fingerprint)
            if value and key_id(load_public_key(value)) == fingerprint:
                accepted[fingerprint] = value
        if not accepted:
            raise CustodyAuthorityUnavailable(
                "Authority signing key is not customer-approved"
            )
        self.policy, self.chain, self.authority_keys = policy, chain, accepted
        return policy

    def verify_signed(self, signed):
        if not self.authority_keys:
            raise CustodyAuthorityUnavailable("Authority policy must be verified first")
        return verify_document(
            CustodySignedDocumentV1.model_validate(signed), self.authority_keys
        )

    async def state(self, nonce, signed_request=None):
        if self.policy is None:
            await self.load_policy()
        raw = await self.request(
            "POST" if signed_request else "GET",
            "/state",
            signed_request,
            params={"policy_id": self.policy_id, "nonce": nonce},
        )
        state = CustodyStateV1.model_validate(self.verify_signed(raw))
        if (
            state.policy_id != self.policy_id
            or state.request_nonce != nonce
            or abs(int(time.time()) - state.committed_at) > 60
            or state.policy_generation != self.policy.policy_generation
            or state.state != "active"
        ):
            raise CustodyAuthorityUnavailable("Stale or fenced custody authority state")
        if self.high_water is not None:
            previous = self.high_water
            if (
                state.custody_epoch < previous.custody_epoch
                or state.policy_generation < previous.policy_generation
            ):
                raise CustodyAuthorityUnavailable("Custody epoch rollback")
            previous_subjects = {
                (v.subject_kind, v.subject_id): v for v in previous.subjects
            }
            for subject in state.subjects:
                old = previous_subjects.get((subject.subject_kind, subject.subject_id))
                if old and (
                    subject.state_head < old.state_head
                    or subject.writer_generation < old.writer_generation
                    or subject.current_key_epoch < old.current_key_epoch
                    or (
                        subject.state_head == old.state_head
                        and subject.state_head_sha256 != old.state_head_sha256
                    )
                ):
                    raise CustodyAuthorityUnavailable("Custody state rollback")
        self.high_water = state
        return state, raw
