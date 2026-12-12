"""Attested custody release: a guest proves its measured identity to a custody authority and
receives a key sealed to a one-use key it holds in memory; private material stays in recipient
memory.

Every proof binds one fresh authority nonce, the exact commitment and the authority whose
customer-approved keys this recipient verified: the guest's key signs claims v2 and the
quote carries ``release_nonce_binding_v2`` over the commitment (the tagged custody-release slot).
"""
import hashlib
import math
import secrets
import time
import uuid

from cryptography import x509
from cryptography.hazmat.primitives.asymmetric import x25519
from pydantic import BaseModel
from .custody_client import CustodyAuthorityClient, CustodyAuthorityUnavailable
from .custody_contracts import (
    CLAIMS_SCHEMA,
    RELEASE_COMMITMENT_SCHEMA,
    REQUESTER_COMMITMENT_SCHEMA,
    AuthorityLocator,
    CustodyRecipientClaimsInputV1,
    CustodyRecipientClaimsV1,
    CustodyReleaseCommitmentV1,
    CustodyReleaseRequestV1,
    CustodyReleaseResponseV1,
    CustodyRequesterCapabilityV1,
    CustodyRequesterCommitmentV1,
    CustodyRequesterRequestV1,
    CustodySignedDocumentV1,
    MountEntry,
    SignedRequest,
)
from .custody_crypto import (
    canonical_sha256,
    key_id,
    public_der,
    public_pem,
    release_nonce_binding_v2,
    sign_document,
    verify_release_response,
)

CAPABILITY_FIELDS = ("policy_id", "policy_generation", "custody_epoch", "recipient_kind", "requester_spki_sha256")


class AttestedCustodyRecipient:
    def __init__(self, locator, policy_id, policy_generation, *, cert_pem, private_key, quote, access_pin=None):
        self.client = CustodyAuthorityClient(AuthorityLocator.model_validate(locator), policy_id)
        self.policy_generation = policy_generation
        self.cert_pem = cert_pem.decode() if isinstance(cert_pem, bytes) else cert_pem
        self.key = private_key
        certificate = x509.load_pem_x509_certificate(self.cert_pem.encode())
        if key_id(certificate.public_key()) != key_id(private_key):
            raise ValueError("custody recipient key is not its attested key")
        self.quote = quote
        # Workload/BYOVM recipients pin the owner access key against the verified
        # policy before every proof (``chutes_guest_common.owner_key_store.owner_access_pin``).
        self.access_pin = access_pin

    async def _fresh(self, claims):
        """The builder's base claims, the verified policy, a fresh signed state and a nonce."""
        if isinstance(claims, BaseModel):
            claims = claims.model_dump()
        base = CustodyRecipientClaimsInputV1.model_validate(claims)
        policy = await self.client.load_policy()
        if policy.policy_generation != self.policy_generation or policy.owner_id != base.user_id:
            raise CustodyAuthorityUnavailable("custody policy changed; relaunch required")
        if self.access_pin is not None:
            # The claims describe the key actually installed, read under the placement lock.
            installed = await self.access_pin(policy)
            base = CustodyRecipientClaimsInputV1.model_validate(
                {**base.model_dump(), "owner_access_key_sha256": installed})
        state_started = time.monotonic()
        state, _ = await self.client.state(secrets.token_hex(32))
        state_received = time.monotonic()
        raw_nonce = await self.client.request("POST", "/release/nonce", {"policy_id": policy.policy_id})
        nonce = self.client.verify_signed(raw_nonce)
        nonce_received = time.monotonic()
        # Bound authority time by the signed state's timestamp plus elapsed time (the guest clock
        # may be off by up to 60 s); the authority enforces exact expiry and one-use.
        earliest_now = state.committed_at + (nonce_received - state_received)
        latest_expiry = state.committed_at + 60 + math.ceil(nonce_received - state_started)
        expires_at = nonce.get("expires_at")
        if (nonce.get("policy_id") != policy.policy_id or nonce.get("policy_generation") != policy.policy_generation
                or nonce.get("custody_epoch") != state.custody_epoch
                or type(expires_at) is not int
                or not earliest_now < expires_at <= latest_expiry):
            raise CustodyAuthorityUnavailable("invalid custody release nonce")
        return base, policy, state, nonce["nonce"]

    def _bound_claims(self, base, policy, state, nonce, *, commitment_schema, recipient_pub_sha256=None,
                      requester_spki_sha256=None):
        """Claims v2: the base claims plus the binding fields of the exact commitment."""
        return CustodyRecipientClaimsV1.model_validate({
            **base.model_dump(),
            "schema": CLAIMS_SCHEMA,
            "version": 2,
            "commitment_schema": commitment_schema,
            "nonce": nonce,
            "policy_id": policy.policy_id,
            "policy_generation": policy.policy_generation,
            "custody_epoch": state.custody_epoch,
            # The customer-approved key ids this recipient verified the authority publishes.
            "authority_key_ids": sorted(self.client.authority_keys),
            "recipient_pub_sha256": recipient_pub_sha256,
            "requester_spki_sha256": requester_spki_sha256,
        })

    async def _evidence(self, commitment, claims):
        evidence = await self.quote(release_nonce_binding_v2(commitment.nonce, commitment))
        fields = dict(recipient_claims=sign_document(claims, self.key), quote=evidence["quote"],
                      tee_type=evidence["tee_type"], attested_cert=self.cert_pem, attested_spki_sha256=key_id(self.key),
                      snp_cert_chain=evidence.get("snp_cert_chain"), vtpm_quote=evidence.get("vtpm_quote"))
        # A Model A recipient (Google Cloud TDX) sends its validator-signed instance identity
        # token in both requests; otherwise the key is absent (never null), keeping the wire form.
        if evidence.get("model_a_identity") is not None:
            fields["model_a_identity"] = evidence["model_a_identity"]
        return fields

    async def _proof(self, claims, *, subject_kind, subject_id, key_epoch, request_id=None):
        base, policy, state, nonce = await self._fresh(claims)
        ephemeral = x25519.X25519PrivateKey.generate()
        recipient_pub_sha256 = hashlib.sha256(public_der(ephemeral)).hexdigest()
        bound = self._bound_claims(base, policy, state, nonce, commitment_schema=RELEASE_COMMITMENT_SCHEMA,
                                   recipient_pub_sha256=recipient_pub_sha256)
        commitment = CustodyReleaseCommitmentV1(
            schema=RELEASE_COMMITMENT_SCHEMA, version=2, request_id=request_id or str(uuid.uuid4()),
            policy_id=policy.policy_id, subject_kind=subject_kind, subject_id=subject_id, key_epoch=key_epoch,
            recipient_kind=bound.recipient_kind, recipient_pub_sha256=recipient_pub_sha256,
            claims_sha256=canonical_sha256(bound), nonce=nonce, custody_epoch=state.custody_epoch,
            policy_generation=policy.policy_generation, authority_key_ids=bound.authority_key_ids)
        request = CustodyReleaseRequestV1(commitment=commitment, recipient_pub=public_pem(ephemeral),
                                          **await self._evidence(commitment, bound))
        return policy, state, ephemeral, request

    async def release(self, claims, *, subject_kind, subject_id, key_epoch):
        policy, state, ephemeral, request = await self._proof(
            claims, subject_kind=subject_kind, subject_id=subject_id, key_epoch=key_epoch)
        response = CustodyReleaseResponseV1.model_validate(await self.client.request("POST", "/release", request))
        return verify_release_response(response, authority_keys=self.client.authority_keys,
            policy_id=policy.policy_id, policy_generation=policy.policy_generation, custody_epoch=state.custody_epoch,
            commitment=request.commitment, recipient_private_key=ephemeral)

    async def request_capability(self, claims, *, requester_spki_sha256, operations, mounts=()):
        """One attested requester proof; returns ``{operation: authority-signed document}``.

        Every document must verify under the customer-approved authority keys, carry exactly one
        requested operation and restate the request; nothing is returned for a partial answer.
        """
        base, policy, state, nonce = await self._fresh(claims)
        entries = [MountEntry.model_validate(m.model_dump() if isinstance(m, BaseModel) else m) for m in mounts]
        bound = self._bound_claims(base, policy, state, nonce, commitment_schema=REQUESTER_COMMITMENT_SCHEMA,
                                   requester_spki_sha256=requester_spki_sha256)
        commitment = CustodyRequesterCommitmentV1(
            schema=REQUESTER_COMMITMENT_SCHEMA, version=1, request_id=str(uuid.uuid4()),
            policy_id=policy.policy_id, policy_generation=policy.policy_generation,
            custody_epoch=state.custody_epoch, recipient_kind=bound.recipient_kind,
            requester_spki_sha256=requester_spki_sha256, operations=sorted(set(operations)), mounts=entries,
            claims_sha256=canonical_sha256(bound), nonce=nonce, authority_key_ids=bound.authority_key_ids)
        request = CustodyRequesterRequestV1(commitment=commitment, **await self._evidence(commitment, bound))
        response = await self.client.request("POST", "/requesters", request)
        return self._verified_capabilities(response, commitment)

    def _verified_capabilities(self, response, commitment):
        documents = response.get("capabilities")
        if set(response) != {"capabilities"} or not isinstance(documents, list) \
                or len(documents) != len(commitment.operations):
            raise CustodyAuthorityUnavailable("invalid requester capability response")
        now = int(time.time())
        result = {}
        for operation, raw in zip(commitment.operations, documents):
            signed = CustodySignedDocumentV1.model_validate(raw)
            try:
                capability = CustodyRequesterCapabilityV1.model_validate(self.client.verify_signed(signed))
            except ValueError as exc:
                raise CustodyAuthorityUnavailable("requester capability is not authority-signed") from exc
            requested = [entry.model_dump() for entry in commitment.mounts] if operation == "mount" else []
            granted = [{key: getattr(entry, key) for key in ("volume_id", "filesystem_id", "mode")}
                       for entry in capability.mounts]
            if (capability.operations != [operation]
                    or any(getattr(capability, field) != getattr(commitment, field) for field in CAPABILITY_FIELDS)
                    or capability.claims_sha256 != commitment.claims_sha256
                    or capability.commitment_sha256 != canonical_sha256(commitment)
                    or granted != requested
                    or capability.expires_at <= now):
                raise CustodyAuthorityUnavailable("requester capability does not match the request")
            result[operation] = signed
        return result

    async def signed_broker_request(self, document, claims, *, subject_kind="metadata_wal_key", subject_id, key_epoch):
        """Bind a metadata operation and its fresh hardware proof to one request.

        This does not release a key. The authority consumes the nonce while
        authorizing the separately signed writer, commit, state or recovery call.
        """
        document = document.model_dump(mode="json") if hasattr(document, "model_dump") else dict(document)
        parsed_claims = CustodyRecipientClaimsInputV1.model_validate(claims)
        if parsed_claims.recipient_kind != "metadata_td":
            raise ValueError("only metadata TDs may request attested broker operations")
        if subject_kind != "metadata_wal_key":
            raise ValueError("metadata broker subject kind differs")
        if document.get("subject_id", subject_id) != subject_id or document.get("subject_kind", subject_kind) != subject_kind:
            raise ValueError("metadata broker request subject differs")
        if "subjects" in document and document["subjects"] != [subject_id]:
            raise ValueError("metadata broker read requires its single filesystem subject")
        policy, state, _, evidence = await self._proof(
            parsed_claims, subject_kind=subject_kind, subject_id=subject_id,
            key_epoch=key_epoch, request_id=document.get("request_id"))
        if document.get("policy_id") != policy.policy_id or document.get("custody_epoch", state.custody_epoch) != state.custody_epoch:
            raise CustodyAuthorityUnavailable("metadata broker request custody identity changed")
        document["custody_epoch"] = state.custody_epoch
        return SignedRequest(signed=sign_document(document, self.key),
            public_keys={key_id(self.key): public_pem(self.key)}, recipient_evidence=evidence)
