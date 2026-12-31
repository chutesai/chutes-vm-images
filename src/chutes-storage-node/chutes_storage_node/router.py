"""ChuteFS storage-node HTTP API over TLS with the node's attested certificate (no client
certificate is requested). /storage/health, /storage/model/file and FastAPI's schema and docs pages
are public; every other route authorizes its caller by a validator grant or capability. With
CHUTEFS_MODEL_READ_GRANTS on, /storage/model/file is not public either (``model_reads``).

Endpoints:
  - GET  /storage/health
  - GET  /storage/model/file        stream held public model bytes; the fetcher verifies the hash
                                    (read grants on: only with this node's read grant or a storage
                                    peer's signed request)
  - POST /storage/model/ensure      consume a validator capability, then fetch peer-first/HF fallback
  - POST   /storage/model_image/open                consume a lease agent's validator capability
                                                    that binds a model's manifest digest
                                                    (prod_chute_lease or gpu_workload_lease); the
                                                    held entry (if any) and an image grant
  - GET    /storage/model_image/{manifest}          the entry: root hash and sizes (grant)
  - GET    /storage/model_image/{manifest}/{part}   stream ``image`` or ``tree`` of the entry with
                                                    the root hash the request names; 409 when
                                                    another upload replaced it (grant)
  - PUT    /storage/model_image/{manifest}          store an image and its tree (grant), LRU
                                                    eviction under the model cache budget; one
                                                    with the root hash that is held or already
                                                    on its way is answered at once
  - DELETE /storage/model_image/{manifest}          drop the entry (grant)
  - POST /storage/object/put        primary: store the object (format 4: seal the plaintext with the
                                    per-volume key; format 5: the client-sealed CFS7 bytes as
                                    they are), then replicate the SAME ciphertext to the other
                                    replica peers
  - POST /storage/object/replicate  secondary: consume an exact one-use validator capability, then
                                    store a peer-pushed ciphertext replica as-is
  - POST /storage/object/get        format 4: decrypt and stream the plaintext to the owner's
                                    chute; format 5: stream the stored ciphertext
Owner operations use validator grants. Replication never accepts them: it uses a one-use capability
plus source attested-key proof and target mTLS consumption through the validator.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import errno
import hashlib
import re
import time
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from typing import AsyncIterator, Dict, Optional, Tuple, cast

import aiohttp
import httpx
from cryptography.exceptions import InvalidTag
from fastapi import FastAPI, HTTPException, Query, Request, status
from fastapi.responses import JSONResponse, StreamingResponse
from loguru import logger
from starlette.background import BackgroundTask

from chutes_storage_node import crypto, integrity, model_reads, models
from chutes_storage_node import store as store_module
from chutes_storage_node.config import StorageNodeConfig
from chutes_storage_node.peer_auth import peer_client_ssl_context
from chutes_storage_node.publication import ExistingGenerationError
from chutes_storage_node.publication import write_async as _write_async
from chutes_storage_node.store import ContentStore
from chutes_storage_node.tracker import REQUESTER_SPKI_FIELD, StorageTracker
from chutes_storage_node.worker import await_storage_worker


class StorageNodeContext:
    """Shared service state: config, the on-disk store, the validator tracker, and a key cache."""

    def __init__(
        self, config: StorageNodeConfig, store: ContentStore, tracker: StorageTracker
    ):
        self.config = config
        self.store = store
        self.tracker = tracker
        self.service_incarnation = str(uuid.uuid4())
        # (key, fetched_at), expired after config.key_cache_ttl_seconds.
        self._volume_keys: "OrderedDict[str, Tuple[str, float]]" = OrderedDict()
        self._key_locks_guard = asyncio.Lock()
        self._key_locks: Dict[str, Tuple[asyncio.Lock, int]] = {}
        # config.max_concurrent_ensures; identical repo@revision requests share one task.
        self._ensure_sema = asyncio.Semaphore(max(1, config.max_concurrent_ensures))
        self._ensure_inflight: Dict[str, "asyncio.Task"] = {}
        self._ensure_lock = asyncio.Lock()
        self._accept_model_ensures = True
        self._model_capacity_lock = asyncio.Lock()
        # What each download or upload may still add; an image upload's shrinks as it is written.
        self._model_capacity_reservations: Dict[str, int] = {}
        self._model_capacity_protected: Dict[str, str] = {}
        # Exact in-flight reservations close the race where concurrent capability consumers each
        # observe the same free bytes before either starts streaming.
        self._capacity_lock = asyncio.Lock()
        self._capacity_reservations: Dict[str, int] = {}
        # Serialize every publication/receipt sequence for one immutable generation. This prevents
        # an expired attempt's cleanup from unlinking bytes concurrently accepted by a newer one.
        self._object_locks_guard = asyncio.Lock()
        self._object_locks: Dict[Tuple[str, str], Tuple[asyncio.Lock, int]] = {}
        self.inventory_snapshot_id: Optional[str] = None
        self.inventory_after: Optional[Tuple[str, str]] = None
        self.model_inventory_snapshot_id: Optional[str] = None
        self.model_inventory_holdings: Optional[list[dict]] = None
        self.model_inventory_offset = 0
        self.model_inventory_page_index = 0
        # The SPKI of the certificate this node serves (set at startup; unset refuses
        # every custody requester read).
        self.serving_spki_sha256: Optional[str] = None
        # CHUTEFS_MODEL_READ_GRANTS: this process's read-grant key and the validator-vouched
        # certificates of storage peers reading peer-first (server_id -> (pem, fetched_at)).
        self.model_read_grants = model_reads.ModelReadGrants(config.server_id)
        self._peer_read_certs: "OrderedDict[str, Tuple[str, float]]" = OrderedDict()
        # Model images: this process's image grant key and, per manifest digest, the repository and
        # commit of its last capability-checked open (recorded in an uploaded entry).
        self.model_image_grants = model_reads.ModelImageGrants(config.server_id)
        self._model_image_opens: "OrderedDict[str, Tuple[str, str]]" = OrderedDict()
        # The (manifest digest, root hash) of every image upload under way.
        self.model_image_uploads: set[Tuple[str, str]] = set()

    def model_read_grants_enabled(self) -> bool:
        return getattr(self.config, "model_read_grants", False) is True

    def issue_model_read_grant(self, repo_id: str, revision: str) -> tuple[str, int]:
        return self.model_read_grants.issue(
            repo_id,
            revision,
            ttl_seconds=int(
                getattr(
                    self.config,
                    "model_read_grant_ttl_seconds",
                    model_reads.DEFAULT_GRANT_TTL_SECONDS,
                )
            ),
        )

    async def vouched_peer_cert(self, server_id: str) -> Optional[str]:
        """A storage peer's validator-vouched certificate, cached for PEER_CERT_CACHE_SECONDS."""
        cached = self._peer_read_certs.get(server_id)
        now = time.monotonic()
        if cached is not None and now - cached[1] < PEER_CERT_CACHE_SECONDS:
            return cached[0]
        try:
            pem = await self.tracker.peer_cert(server_id)
        except Exception:  # noqa: BLE001 - an unreachable validator vouches for nobody
            pem = None
        if not isinstance(pem, str) or not pem:
            self._peer_read_certs.pop(server_id, None)
            return None
        self._peer_read_certs[server_id] = (pem, now)
        self._peer_read_certs.move_to_end(server_id)
        while len(self._peer_read_certs) > PEER_CERT_CACHE_MAX_ENTRIES:
            self._peer_read_certs.popitem(last=False)
        return pem

    async def require_model_reader(
        self, headers, repo_id: str, revision: str, path: str
    ) -> None:
        """CHUTEFS_MODEL_READ_GRANTS: a live read grant for repo@revision, or a storage peer's
        signed read; anything else raises ``model_reads.ModelReadRefused``."""
        grant = model_reads.single_header(headers, model_reads.GRANT_HEADER)
        if grant is not None:
            self.model_read_grants.check(grant, repo_id, revision)
            return
        await model_reads.check_peer_read(
            headers,
            peer_cert=self.vouched_peer_cert,
            target_server_id=self.config.server_id,
            target_spki_sha256=self.serving_spki_sha256,
            repo_id=repo_id,
            revision=revision,
            path=path,
        )

    def model_image_grant_ttl_seconds(self) -> int:
        return int(
            getattr(
                self.config,
                "model_image_grant_ttl_seconds",
                model_reads.DEFAULT_IMAGE_GRANT_TTL_SECONDS,
            )
        )

    def remember_model_image_open(self, manifest_sha256: str, repo_id: str, revision: str) -> None:
        self._model_image_opens[manifest_sha256] = (repo_id, revision)
        self._model_image_opens.move_to_end(manifest_sha256)
        while len(self._model_image_opens) > MODEL_IMAGE_OPENS_MAX_ENTRIES:
            self._model_image_opens.popitem(last=False)

    def model_image_open_record(self, manifest_sha256: str) -> Optional[Tuple[str, str]]:
        return self._model_image_opens.get(manifest_sha256)

    async def reserve_model_image_capacity(
        self, cache_key: str, manifest_sha256: str, size_bytes: int
    ) -> bool:
        """Reserve room for one uploaded image under the model cache budget, evicting
        least-recently-used repositories and images (never this one or any protected one) and
        keeping the object headroom."""
        protect = store_module.MODEL_IMAGE_PROTECT_PREFIX + manifest_sha256
        async with self._model_capacity_lock:
            self.store.assert_storage_owner()
            size_bytes = max(0, size_bytes)
            other_reserved = sum(self._model_capacity_reservations.values())
            cap = await self.model_cache_cap_bytes()
            written = await await_storage_worker(self.store.model_image_staging_bytes)
            if size_bytes > cap - other_reserved - written:
                # It can never fit: evict nothing for it.
                return False
            headroom = await self.model_cache_headroom_bytes()
            await self._enforce_model_cache_budget_locked(
                max(0, cap - other_reserved - size_bytes),
                max(0, headroom + other_reserved + size_bytes),
                {protect},
            )
            current = await await_storage_worker(self.store.model_cache_bytes)
            disk_free_bytes = await await_storage_worker(self.store.disk_free_bytes)
            if (
                current + other_reserved + size_bytes > cap
                or disk_free_bytes - other_reserved - size_bytes < headroom
            ):
                return False
            self._model_capacity_reservations[cache_key] = size_bytes
            self._model_capacity_protected[cache_key] = protect
            return True

    async def model_cache_cap_bytes(self) -> int:
        """The model cache cap: CHUTEFS_MODEL_CACHE_MAX_PERCENT of the volume when that is set,
        else CHUTEFS_MODEL_CACHE_MAX_BYTES."""
        percent = getattr(self.config, "model_cache_max_percent", None)
        if percent is None:
            return max(0, getattr(self.config, "model_cache_max_bytes", 100 * 1024**3))
        if type(percent) is not int or not 1 <= percent <= 100:
            raise ValueError("CHUTEFS_MODEL_CACHE_MAX_PERCENT must be an integer from 1 to 100")
        total = await await_storage_worker(self.store.disk_total_bytes)
        return max(0, total) * percent // 100

    async def model_cache_headroom_bytes(self) -> int:
        """What the model cache leaves free for objects, evicting models as they grow: the node's
        minimum, and at least a tenth of the volume when CHUTEFS_MODEL_CACHE_MAX_PERCENT is set."""
        headroom = self.config.min_free_disk_gb * 1024**3
        if getattr(self.config, "model_cache_max_percent", None) is None:
            return headroom
        return max(headroom, await await_storage_worker(self.store.disk_total_bytes) // 10)

    def custody_client(self):
        from .custody import CustodyClient

        if not hasattr(self, "_custody_client"):
            self._custody_client = CustodyClient(self.config)
        return self._custody_client

    def has_min_free_disk(self) -> bool:
        """Whether free disk is above the node's guard threshold (the disk-fill guard)."""
        return self.store.disk_free_gb() >= self.config.min_free_disk_gb

    def has_capacity_for(self, projected_size_bytes: int) -> bool:
        """Retain configured headroom after this assignment's projected bytes."""
        headroom = self.config.min_free_disk_gb * 1024**3
        return self.store.disk_free_bytes() - max(0, projected_size_bytes) >= headroom

    async def reserve_capacity(self, capability_id: str, exact_size_bytes: int) -> bool:
        async with self._capacity_lock:
            self.store.assert_storage_owner()
            reserved = sum(self._capacity_reservations.values())
            headroom = self.config.min_free_disk_gb * 1024**3
            available = (
                await await_storage_worker(self.store.disk_free_bytes)
                - reserved
                - headroom
            )
            if exact_size_bytes < 0 or available < exact_size_bytes:
                return False
            self._capacity_reservations[capability_id] = exact_size_bytes
            return True

    async def release_capacity(self, capability_id: str) -> None:
        async with self._capacity_lock:
            self._capacity_reservations.pop(capability_id, None)

    async def _enforce_model_cache_budget_locked(
        self,
        max_bytes: int,
        object_headroom_bytes: int,
        additional_protected: set[str] | None = None,
    ) -> list[str]:
        """Evict against the live protected set while the reservation lock is held."""
        if not self._model_capacity_lock.locked():
            raise RuntimeError("model-cache eviction requires the reservation lock")
        self.store.assert_storage_owner()
        protected = set(self._model_capacity_protected.values()) | set(
            additional_protected or ()
        )
        return await await_storage_worker(
            self.store.enforce_model_cache_budget,
            max(0, max_bytes),
            max(0, object_headroom_bytes),
            protected,
        )

    async def enforce_model_cache_budget(self) -> list[str]:
        """Apply the configured cache budget without racing active model reservations."""
        async with self._model_capacity_lock:
            return await self._enforce_model_cache_budget_locked(
                await self.model_cache_cap_bytes(),
                await self.model_cache_headroom_bytes(),
            )

    async def reserve_model_capacity(
        self,
        cache_key: str,
        repo_id: str,
        expected_size_bytes: int,
        reclaimable_repo_bytes: int,
        *,
        verified_cache_hit: bool,
    ) -> bool:
        """Reserve a bounded public-cache download while preserving object headroom."""
        async with self._model_capacity_lock:
            self.store.assert_storage_owner()
            expected_size_bytes = max(0, expected_size_bytes)
            reclaimable_repo_bytes = max(0, reclaimable_repo_bytes)
            other_reserved = sum(self._model_capacity_reservations.values())
            if verified_cache_hit:
                self._model_capacity_reservations[cache_key] = 0
                self._model_capacity_protected[cache_key] = repo_id
                return True
            current_repo_bytes = await await_storage_worker(
                self.store.model_repo_physical_bytes, repo_id
            )
            reclaimable_repo_bytes = min(reclaimable_repo_bytes, current_repo_bytes)
            cap = await self.model_cache_cap_bytes()
            headroom = await self.model_cache_headroom_bytes()
            await self._enforce_model_cache_budget_locked(
                max(
                    0,
                    cap - other_reserved - expected_size_bytes + reclaimable_repo_bytes,
                ),
                max(
                    0,
                    headroom
                    + other_reserved
                    + expected_size_bytes
                    - reclaimable_repo_bytes,
                ),
                {repo_id},
            )
            current = await await_storage_worker(self.store.model_cache_bytes)
            disk_free_bytes = await await_storage_worker(self.store.disk_free_bytes)
            if (
                current - reclaimable_repo_bytes + other_reserved + expected_size_bytes
                > cap
                or disk_free_bytes
                + reclaimable_repo_bytes
                - other_reserved
                - expected_size_bytes
                < headroom
            ):
                return False
            self._model_capacity_reservations[cache_key] = expected_size_bytes
            self._model_capacity_protected[cache_key] = repo_id
            return True

    async def protect_model_capacity(self, cache_key: str, repo_id: str) -> None:
        """Protect the requested repo before verification closes the cache-hit eviction race."""
        async with self._model_capacity_lock:
            self.store.assert_storage_owner()
            self._model_capacity_reservations.setdefault(cache_key, 0)
            self._model_capacity_protected[cache_key] = repo_id

    async def release_model_capacity(self, cache_key: str) -> None:
        async with self._model_capacity_lock:
            self._model_capacity_reservations.pop(cache_key, None)
            self._model_capacity_protected.pop(cache_key, None)

    async def protected_model_repos(self) -> set[str]:
        async with self._model_capacity_lock:
            return set(self._model_capacity_protected.values())

    async def stop_model_ensures(self) -> None:
        """Reject new ensures, cancel shared tasks, and drain their storage workers."""
        async with self._ensure_lock:
            self._accept_model_ensures = False
            tasks = set(self._ensure_inflight.values())
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        async with self._ensure_lock:
            for cache_key, task in list(self._ensure_inflight.items()):
                if task in tasks and task.done():
                    del self._ensure_inflight[cache_key]

    @asynccontextmanager
    async def object_write_lock(
        self, volume_id: str, object_id: str
    ) -> AsyncIterator[None]:
        key = (volume_id, object_id)
        async with self._object_locks_guard:
            lock, users = self._object_locks.get(key, (asyncio.Lock(), 0))
            self._object_locks[key] = (lock, users + 1)
        acquired = False
        try:
            await lock.acquire()
            acquired = True
            yield
        finally:
            if acquired:
                lock.release()
            async with self._object_locks_guard:
                current_lock, current_users = self._object_locks[key]
                if current_users == 1:
                    del self._object_locks[key]
                else:
                    self._object_locks[key] = (current_lock, current_users - 1)

    @asynccontextmanager
    async def volume_key_lock(self, volume_id: str) -> AsyncIterator[None]:
        async with self._key_locks_guard:
            lock, users = self._key_locks.get(volume_id, (asyncio.Lock(), 0))
            self._key_locks[volume_id] = (lock, users + 1)
        acquired = False
        try:
            await lock.acquire()
            acquired = True
            yield
        finally:
            if acquired:
                lock.release()
            async with self._key_locks_guard:
                current_lock, current_users = self._key_locks[volume_id]
                if current_users == 1:
                    del self._key_locks[volume_id]
                else:
                    self._key_locks[volume_id] = (
                        current_lock,
                        current_users - 1,
                    )

    async def forget_volume_key(self, volume_id: str) -> None:
        async with self.volume_key_lock(volume_id):
            self._volume_keys.pop(volume_id, None)
            if hasattr(self, "_custody_client"):
                self._custody_client.forget(volume_id)

    async def volume_key(self, volume_id: str, key_epoch=None, policy_id=None) -> str:
        """Get the per-volume key (cached with a TTL; fetched from the validator on miss/expiry via
        fresh attestation)."""
        if key_epoch is not None or policy_id is not None:
            if not getattr(self.config, "custody_client_enabled", False):
                raise HTTPException(status_code=503, detail="Custody storage client is disabled")
            self.custody_client()
            try:
                descriptor = await self.tracker.volume_custody(volume_id)
                return await self._custody_client.release_volume_key(descriptor, key_epoch=key_epoch, policy_id=policy_id)
            except Exception as exc:
                self._custody_client.forget(volume_id)
                raise HTTPException(status_code=503, detail="custody_authority_unavailable") from exc
        ttl = self.config.key_cache_ttl_seconds
        cached = self._volume_keys.get(volume_id)
        if cached is not None and (ttl <= 0 or time.monotonic() - cached[1] < ttl):
            self._volume_keys.move_to_end(volume_id)
            return cached[0]
        async with self.volume_key_lock(volume_id):
            cached = self._volume_keys.get(volume_id)
            if cached is not None and (ttl <= 0 or time.monotonic() - cached[1] < ttl):
                self._volume_keys.move_to_end(volume_id)
                return cached[0]
            self._volume_keys.pop(volume_id, None)
            try:
                key = await self.tracker.fetch_volume_key(volume_id)
            except Exception:
                self._volume_keys.pop(volume_id, None)
                raise
            self._volume_keys[volume_id] = (key, time.monotonic())
            maximum = max(1, getattr(self.config, "key_cache_max_entries", 256))
            while len(self._volume_keys) > maximum:
                self._volume_keys.popitem(last=False)
            return key


def _sign_replication_capability(key_path: str, capability: str) -> str:
    """Prove source possession of the exact attestation-bound TLS private key."""
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec, ed25519, padding, rsa

    with open(key_path, "rb") as file_handle:
        private_key = serialization.load_pem_private_key(
            file_handle.read(), password=None
        )
    message = f"chutefs-replication-v1\n{capability}".encode()
    if isinstance(private_key, rsa.RSAPrivateKey):
        signature = private_key.sign(message, padding.PKCS1v15(), hashes.SHA256())
    elif isinstance(private_key, ec.EllipticCurvePrivateKey):
        signature = private_key.sign(message, ec.ECDSA(hashes.SHA256()))
    elif isinstance(private_key, ed25519.Ed25519PrivateKey):
        signature = private_key.sign(message)
    else:
        raise RuntimeError("Unsupported attested TLS key type for replication.")
    return signature.hex()


PEER_CERT_CACHE_SECONDS = 60
PEER_CERT_CACHE_MAX_ENTRIES = 64
MODEL_IMAGE_OPENS_MAX_ENTRIES = 1024
# The consume binding kinds whose capability binds a model's manifest digest (the validator's
# /storage/prod_chute/capability and /storage/gpu_lease/capability).
MODEL_IMAGE_REQUESTER_KINDS = frozenset({"prod_chute_lease", "gpu_workload_lease"})
MODEL_IMAGE_IMAGE_BYTES_HEADER = "X-ChuteFS-Image-Bytes"
MODEL_IMAGE_TREE_BYTES_HEADER = "X-ChuteFS-Tree-Bytes"
MODEL_IMAGE_ROOT_HASH_HEADER = "X-ChuteFS-Root-Hash"
# An upload that brings nothing for this long has lost its sender: a machine that is stopped hard
# closes no connection.
MODEL_IMAGE_UPLOAD_IDLE_SECONDS = 300
_MODEL_IMAGE_HEX64 = re.compile(r"[0-9a-f]{64}")
_MODEL_IMAGE_SIZE = re.compile(r"[0-9]{1,20}")


class SourceIntegrityError(RuntimeError):
    """The local source no longer matches tracker-authoritative immutable bytes."""


REQUESTER_REQUEST_SCHEMA = "chutes.chutefs-requester-request"
REQUESTER_REQUEST_FIELDS = frozenset(
    {
        "schema",
        "version",
        "server_id",
        "storage_cert_pubkey_hash",
        "volume_id",
        "object_id",
        "generation",
        "grant_sha256",
        "capability_id",
        "ts",
    }
)
REQUESTER_REQUEST_WINDOW_SECONDS = 60
# A restricted launch's non-custody read needs a ``LAUNCH_READ_SCHEMA`` request signed for this node
# by the placement's measured leaf (the TLS certificate only the guest's measured components hold),
# whose SPKI the grant binding names in ``requester_spki_sha256``.
LAUNCH_READ_SCHEMA = "chutes.chutefs-launch-read-request"
LAUNCH_READ_FIELDS = frozenset(
    {
        "schema",
        "version",
        "server_id",
        "storage_cert_pubkey_hash",
        "volume_id",
        "object_id",
        "generation",
        "grant_sha256",
        "ts",
    }
)


def _refuse_launch_reader() -> None:
    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail="Launch reads require a request the placement's measured leaf signed for this node.",
    )


def _require_launch_reader(
    ctx: StorageNodeContext,
    body: Dict,
    grant_binding: Dict,
    *,
    volume_id: str,
    object_id: str,
    generation: str,
    grant: str,
) -> None:
    """A restricted launch's read grant reads only for the placement's measured leaf.

    Runs before ``has_object`` and any key release, so a refused read is no existence oracle. The
    block is exactly ``{certificate, request}``: the binding's certificate and a request it signed
    with exactly ``LAUNCH_READ_FIELDS`` for this node, object generation and grant, at most
    ``REQUESTER_REQUEST_WINDOW_SECONDS`` old. Anything else is a 403.
    """
    from chutes_guest_common.custody_contracts import CustodySignedDocumentV1, KeyThreshold
    from chutes_guest_common.custody_crypto import verify_document

    block = body.get("requester")
    serving = ctx.serving_spki_sha256
    if (
        not isinstance(block, dict)
        or set(block) != {"certificate", "request"}
        or not serving
    ):
        _refuse_launch_reader()
    try:
        certificate, spki = _single_certificate_spki(block["certificate"])
        if spki != grant_binding.get(REQUESTER_SPKI_FIELD):
            _refuse_launch_reader()
        request = verify_document(
            CustodySignedDocumentV1.model_validate(block["request"]),
            {spki: certificate.public_key()},
            KeyThreshold(key_ids=[spki], threshold=1),
            ed25519_only=False,
        )
    except (ValueError, TypeError, KeyError):
        _refuse_launch_reader()
    now = int(time.time())
    if (
        set(request) != LAUNCH_READ_FIELDS
        or request["schema"] != LAUNCH_READ_SCHEMA
        or type(request["version"]) is not int
        or request["version"] != 1
        or request["volume_id"] != volume_id
        or request["object_id"] != object_id
        or request["generation"] != generation
        or request["grant_sha256"] != StorageTracker.grant_sha256(grant)
        or request["server_id"] != ctx.config.server_id
        or request["storage_cert_pubkey_hash"] != serving
        or type(request["ts"]) is not int
        or abs(now - request["ts"]) > REQUESTER_REQUEST_WINDOW_SECONDS
    ):
        _refuse_launch_reader()


def _refuse_requester() -> None:
    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail="Custody volume reads require a valid requester capability.",
    )


def _single_certificate_spki(pem: str) -> Tuple[object, str]:
    """The one certificate of ``pem`` (nothing else in the text) and its DER SPKI sha256."""
    from cryptography import x509
    from cryptography.hazmat.primitives import serialization

    if not isinstance(pem, str) or pem.count("-----BEGIN ") != 1:
        raise ValueError("requester certificate must be exactly one certificate")
    certificates = x509.load_pem_x509_certificates(pem.encode())
    if len(certificates) != 1:
        raise ValueError("requester certificate must be exactly one certificate")
    spki = certificates[0].public_key().public_bytes(
        serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo
    )
    return certificates[0], hashlib.sha256(spki).hexdigest()


async def _require_requester(
    ctx: StorageNodeContext,
    body: Dict,
    grant_binding: Dict,
    *,
    volume_id: str,
    object_id: str,
    generation: str,
    grant: str,
) -> None:
    """A custody format-4 read streams plaintext only to the requester an
    authority-signed ``object_get`` capability names, over a request that requester signed for
    THIS storage node (its server id and the SPKI of the certificate it serves). Runs after the
    grant and the format decision and before any volume-key release; any failure is a 403."""
    from chutes_guest_common.custody_client import CustodyAuthorityUnavailable
    from chutes_guest_common.custody_contracts import (
        CustodyRequesterCapabilityV1,
        CustodySignedDocumentV1,
        KeyThreshold,
    )
    from chutes_guest_common.custody_crypto import verify_document

    block = body.get("requester")
    serving = ctx.serving_spki_sha256
    if (
        not isinstance(block, dict)
        or set(block) != {"capability", "certificate", "request"}
        or not serving
    ):
        _refuse_requester()
    try:
        descriptor = await ctx.tracker.volume_custody(volume_id)
        policy_generation, authority_keys = await ctx.custody_client().authority(
            descriptor, policy_id=grant_binding["policy_id"]
        )
    except (CustodyAuthorityUnavailable, OSError, aiohttp.ClientError, httpx.HTTPError) as exc:
        raise HTTPException(
            status_code=503, detail="custody_authority_unavailable"
        ) from exc
    except ValueError:
        _refuse_requester()
    now = int(time.time())
    try:
        capability = CustodyRequesterCapabilityV1.model_validate(
            verify_document(
                CustodySignedDocumentV1.model_validate(block["capability"]),
                authority_keys,
            )
        )
        certificate, spki = _single_certificate_spki(block["certificate"])
        request = verify_document(
            CustodySignedDocumentV1.model_validate(block["request"]),
            {spki: certificate.public_key()},
            KeyThreshold(key_ids=[spki], threshold=1),
            ed25519_only=False,
        )
    except (ValueError, TypeError, KeyError):
        _refuse_requester()
    if (
        capability.operations != ["object_get"]
        or volume_id not in capability.read_subjects
        or capability.policy_id != grant_binding["policy_id"]
        or capability.policy_generation != policy_generation
        or capability.expires_at <= now
        or capability.requester_spki_sha256 != spki
        or set(request) != REQUESTER_REQUEST_FIELDS
        or request["schema"] != REQUESTER_REQUEST_SCHEMA
        or type(request["version"]) is not int
        or request["version"] != 1
        or request["volume_id"] != volume_id
        or request["object_id"] != object_id
        or request["generation"] != generation
        or request["grant_sha256"] != StorageTracker.grant_sha256(grant)
        or request["capability_id"] != capability.capability_id
        # The TARGET: this node's identity and the certificate it serves.
        or request["server_id"] != ctx.config.server_id
        or request["storage_cert_pubkey_hash"] != serving
        or type(request["ts"]) is not int
        or abs(now - request["ts"]) > REQUESTER_REQUEST_WINDOW_SECONDS
    ):
        _refuse_requester()


async def _require_grant(
    ctx: StorageNodeContext,
    grant: Optional[str],
    volume_id: str,
    op: str,
    *,
    object_id: str,
    generation: str,
) -> Dict:
    if not grant:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing ChuteFS grant."
        )
    payload = await ctx.tracker.verify_grant(
        grant,
        volume_id,
        op,
        object_id=object_id,
        generation=generation,
    )
    # The validator returns HTTP 200 with {"ok": false} for an invalid/expired/mismatched grant, so
    # check the flag -- a non-None falsy payload must NOT authorize the op (else any string would).
    if not payload or not payload.get("ok"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Grant does not authorize this operation.",
        )
    if (
        payload.get("volume_id") != volume_id
        or payload.get("object_id") != object_id
        or payload.get("generation") != generation
        or op not in payload.get("ops", [])
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Grant verification returned another object generation.",
        )
    return payload


_MUTATION_SINGLETON_HEADERS = frozenset(
    {
        b"content-length",
        b"x-chutefs-grant",
        b"x-chutefs-generation",
        b"x-chutefs-object",
        b"x-chutefs-replication-capability",
        b"x-chutefs-sha256",
        b"x-chutefs-size",
        b"x-chutefs-source-signature",
        b"x-chutefs-volume",
    }
)


class _StorageRequestBoundary:
    """Run object mutations in the request task so cancellation cannot shed their lock."""

    def __init__(self, app, *, ctx: StorageNodeContext):
        self.app = app
        self.ctx = ctx

    async def __call__(self, scope, receive, send):
        async def _dispatch() -> None:
            try:
                await self.app(scope, receive, send)
            finally:
                state = scope.get("state") or {}
                reservation_id = state.get("chutefs_capacity_reservation_id")
                if reservation_id is not None:
                    await self.ctx.release_capacity(reservation_id)

        if scope.get("type") != "http" or scope.get("path") not in {
            "/storage/object/put",
            "/storage/object/replicate",
        }:
            await _dispatch()
            return

        headers = {}
        duplicate_headers = set()
        for raw_key, value in scope.get("headers", ()):
            key = raw_key.lower()
            if key not in _MUTATION_SINGLETON_HEADERS:
                continue
            if key in headers:
                duplicate_headers.add(key)
            else:
                headers[key] = value
        if duplicate_headers:
            response = JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content={
                    "detail": "Duplicate ChuteFS mutation headers are not allowed."
                },
            )
            await response(scope, receive, send)
            return
        raw_volume_id = headers.get(b"x-chutefs-volume")
        raw_object_id = headers.get(b"x-chutefs-object")
        if not raw_volume_id or not raw_object_id:
            await _dispatch()
            return
        try:
            volume_id = raw_volume_id.decode("ascii")
            object_id = raw_object_id.decode("ascii")
        except UnicodeDecodeError:
            # Endpoint validation owns the response for malformed identifiers; no useful lock key
            # can be constructed from a non-ASCII header.
            await _dispatch()
            return

        async with self.ctx.object_write_lock(volume_id, object_id):
            await _dispatch()


async def _received(stream: AsyncIterator[bytes], idle_seconds: float) -> AsyncIterator[bytes]:
    """The chunks of ``stream``; a 408 when none comes for ``idle_seconds``."""
    while True:
        try:
            chunk = await asyncio.wait_for(anext(stream), idle_seconds)
        except StopAsyncIteration:
            return
        except asyncio.TimeoutError:
            raise HTTPException(
                status_code=status.HTTP_408_REQUEST_TIMEOUT, detail="The upload stopped."
            ) from None
        yield chunk


def build_app(ctx: StorageNodeContext) -> FastAPI:
    app = FastAPI(title="ChuteFS storage node")
    app.add_middleware(_StorageRequestBoundary, ctx=ctx)

    @app.get("/storage/health")
    async def health():
        disk_total_gb, disk_free_gb = await asyncio.gather(
            await_storage_worker(ctx.store.disk_total_gb),
            await_storage_worker(ctx.store.disk_free_gb),
        )
        return {
            "status": "ok",
            "server_id": ctx.config.server_id,
            "running_image_sha256": ctx.config.running_image_sha256,
            "running_image_version": ctx.config.running_image_version,
            "running_release_id": ctx.config.running_release_id,
            "launcher_instance_id": ctx.config.process_incarnation,
            "service_incarnation": ctx.service_incarnation,
            "storage_incarnation": ctx.tracker.storage_incarnation,
            "disk_total_gb": disk_total_gb,
            "disk_free_gb": disk_free_gb,
        }

    # --- model distribution -------------------------------------------------------------------

    @app.get("/storage/model/file")
    async def model_file(
        request: Request,
        repo_id: str = Query(...),
        path: str = Query(...),
        revision: str = Query("main"),
    ):
        # Reject traversal-bearing refs at the edge (400) before touching the filesystem; model_file
        # also fails closed, but a 400 here is clearer than a 404 for a malformed request.
        try:
            integrity.assert_safe_model_ref(repo_id, revision, path)
            revision = integrity.immutable_revision(revision)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
            )
        if ctx.model_read_grants_enabled():
            # Before the filesystem is touched, so a refusal says nothing about what is held.
            try:
                await ctx.require_model_reader(request.headers, repo_id, revision, path)
            except model_reads.ModelReadRefused as exc:
                logger.warning(f"ChuteFS: model read refused: {exc}")
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Model reads require a read grant or a storage peer's signed request.",
                ) from None
        lease_key = f"model-read-open:{uuid.uuid4().hex}"
        await ctx.protect_model_capacity(lease_key, repo_id)
        try:
            file_handle = await await_storage_worker(
                _open_model_file,
                ctx.store,
                repo_id,
                revision,
                path,
            )
        finally:
            await ctx.release_model_capacity(lease_key)
        if file_handle is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="File not held."
            )

        return StreamingResponse(
            _stream_model_file(file_handle),
            media_type="application/octet-stream",
            background=BackgroundTask(file_handle.close),
        )

    async def _ensure_model_coalesced(repo_id: str, revision: str) -> bool:
        """Run one ensure per repo@revision under a concurrency cap; identical requests share it."""
        cache_key = f"{repo_id}@{revision}"
        async with ctx._ensure_lock:
            if not ctx._accept_model_ensures:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Storage node is shutting down.",
                )
            task = ctx._ensure_inflight.get(cache_key)
            if task is None:

                async def _run() -> bool:
                    try:
                        async with ctx._ensure_sema:
                            await ctx.protect_model_capacity(cache_key, repo_id)
                            try:
                                try:
                                    (
                                        expected_size,
                                        reclaimable_repo_bytes,
                                        verified_cache_hit,
                                    ) = await models.model_capacity_requirement(
                                        ctx.config,
                                        ctx.store,
                                        repo_id,
                                        revision,
                                    )
                                except integrity.ManifestFetchError as exc:
                                    raise HTTPException(
                                        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                                        detail="Validator model manifest is unavailable.",
                                    ) from exc
                                if not await ctx.reserve_model_capacity(
                                    cache_key,
                                    repo_id,
                                    expected_size,
                                    reclaimable_repo_bytes,
                                    verified_cache_hit=verified_cache_hit,
                                ):
                                    raise HTTPException(
                                        status_code=status.HTTP_507_INSUFFICIENT_STORAGE,
                                        detail=(
                                            "Model cache budget cannot preserve configured object "
                                            "headroom for this download."
                                        ),
                                    )
                                ensured = await models.ensure_model(
                                    ctx.config,
                                    ctx.store,
                                    ctx.tracker,
                                    repo_id,
                                    revision,
                                )
                                if ensured:
                                    await ctx.enforce_model_cache_budget()
                                return ensured
                            finally:
                                await ctx.release_model_capacity(cache_key)
                    finally:
                        # The shared task owns its registry entry. A cancelled waiter must neither
                        # cancel this task nor make a still-running download appear absent.
                        current = asyncio.current_task()
                        async with ctx._ensure_lock:
                            if ctx._ensure_inflight.get(cache_key) is current:
                                del ctx._ensure_inflight[cache_key]

                task = asyncio.create_task(_run())
                ctx._ensure_inflight[cache_key] = task
        return await asyncio.shield(task)

    def _binding_audit_fields(binding: Dict) -> Dict[str, Optional[object]]:
        """The lease/volume lineage the validator revalidated for a consumed model capability.

        gpu_per_workload_td_v1 bindings carry ``requester_gpu_workload_lease_id``,
        ``requester_gpu_lease_generation`` and ``requester_default_volume_id``; others read as
        ``None``.
        """
        return {
            "lease": binding.get("requester_gpu_workload_lease_id"),
            "generation": binding.get("requester_gpu_lease_generation"),
            "volume": binding.get("requester_default_volume_id"),
            "requester": binding.get("requester_server_id"),
        }

    app.state.binding_audit_fields = _binding_audit_fields

    @app.post("/storage/model/ensure")
    async def model_ensure(request: Request):
        body = await request.json()
        repo_id = body.get("repo_id")
        revision = body.get("revision")
        requested_revision = body.get("requested_revision")
        capability = body.get("capability")
        request_id = body.get("request_id")
        if (
            not repo_id
            or not revision
            or not requested_revision
            or not capability
            or not request_id
        ):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    "repo_id, immutable revision, requested_revision, request_id, and capability "
                    "are required."
                ),
            )
        try:
            integrity.assert_safe_model_ref(repo_id, revision)
            integrity.assert_safe_model_ref(repo_id, requested_revision)
            revision = integrity.immutable_revision(revision)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
            )

        # Uvicorn requests no client certificate, so a PEM header proves nothing: the
        # validator-issued token is consumed atomically over this node's attested mTLS before any
        # capacity or network work.
        try:
            binding = await ctx.tracker.consume_model_ensure_capability(
                capability,
                request_id,
                repo_id,
                revision,
                requested_revision,
            )
        except Exception as exc:
            response = getattr(exc, "response", None)
            raise HTTPException(
                status_code=(
                    response.status_code
                    if response is not None
                    else status.HTTP_503_SERVICE_UNAVAILABLE
                ),
                detail="Validator rejected the model ensure capability.",
            ) from exc
        if (
            binding.get("request_id") != request_id
            or binding.get("target_server_id") != ctx.config.server_id
            or binding.get("repo_id") != repo_id
            or binding.get("revision") != revision
            or binding.get("requested_revision") != requested_revision
        ):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Consumed model ensure capability binding mismatch.",
            )
        # Public via DNAT: refuse a new HF download when disk is low; a held repo is still served.
        if not await await_storage_worker(
            ctx.store.has_model, repo_id, revision
        ) and not await await_storage_worker(ctx.has_min_free_disk):
            raise HTTPException(
                status_code=status.HTTP_507_INSUFFICIENT_STORAGE,
                detail=f"Insufficient free disk (<{ctx.config.min_free_disk_gb}GB) to ensure {repo_id}.",
            )
        publication_key = None
        if requested_revision != revision:
            publication_key = f"model-ref-publish:{uuid.uuid4().hex}"
            await ctx.protect_model_capacity(publication_key, repo_id)
        try:
            ok = await _ensure_model_coalesced(repo_id, revision)
            if not ok:
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail=f"Could not ensure {repo_id}@{revision} (no peer + HF failed).",
                )
            if publication_key is not None:
                await await_storage_worker(
                    ctx.store.write_model_ref,
                    repo_id,
                    requested_revision,
                    revision,
                )
            audit = _binding_audit_fields(binding)
            logger.info(
                f"ChuteFS: ensure served {repo_id}@{revision} for lease={audit['lease']} "
                f"generation={audit['generation']} volume={audit['volume']} "
                f"requester={audit['requester']} capability_id={binding.get('capability_id')}"
            )
            answer = {"present": True, "repo_id": repo_id, "revision": revision}
            if ctx.model_read_grants_enabled():
                grant, expires = ctx.issue_model_read_grant(repo_id, revision)
                answer["read_grant"] = grant
                answer["read_grant_expires_at"] = expires
            return answer
        finally:
            if publication_key is not None:
                await ctx.release_model_capacity(publication_key)

    # --- model images (dm-verity EROFS, one per manifest digest; never trusted for content) -----

    def _image_manifest(manifest_sha256: str) -> str:
        if not _MODEL_IMAGE_HEX64.fullmatch(manifest_sha256 or ""):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="A model image is named by its 64-hex manifest digest.",
            )
        return manifest_sha256

    def _require_image_grant(request: Request, manifest_sha256: str) -> None:
        """This node's live image grant for exactly ``manifest_sha256``; 403 otherwise, before the
        filesystem is touched."""
        try:
            grant = model_reads.single_header(request.headers, model_reads.IMAGE_GRANT_HEADER)
            ctx.model_image_grants.check(grant, manifest_sha256)
        except model_reads.ModelReadRefused as exc:
            logger.warning(f"ChuteFS: model image access refused: {exc}")
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Model images require this node's image grant.",
            ) from None

    def _image_answer(entry: Dict) -> Dict:
        return {
            "manifest_sha256": entry["manifest_sha256"],
            "root_hash": entry["root_hash"],
            "image_bytes": entry["image_bytes"],
            "tree_bytes": entry["tree_bytes"],
        }

    @app.post("/storage/model_image/open")
    async def model_image_open(request: Request):
        body = await request.json()
        if not isinstance(body, dict):
            body = {}
        repo_id = body.get("repo_id")
        revision = body.get("revision")
        manifest_sha256 = body.get("manifest_sha256")
        capability = body.get("capability")
        request_id = body.get("request_id")
        if (
            not isinstance(repo_id, str)
            or not isinstance(revision, str)
            or not isinstance(manifest_sha256, str)
            or not isinstance(capability, str)
            or not capability
            or not isinstance(request_id, str)
            or not request_id
        ):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="repo_id, revision, manifest_sha256, capability and request_id are required.",
            )
        _image_manifest(manifest_sha256)
        try:
            integrity.assert_safe_model_ref(repo_id, revision)
            if integrity.immutable_revision(revision) != revision:
                raise ValueError("revision must be a lowercase 40-hex commit")
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
        entry = await await_storage_worker(ctx.store.model_image_entry, manifest_sha256)
        # One digest names one repository and commit: an entry recorded for another is wrong.
        misnamed = entry is not None and (
            entry.get("repo_id", repo_id) != repo_id or entry.get("revision", revision) != revision
        )
        # Consumed over this node's attested mTLS before anything is answered or removed: the
        # capability must bind exactly this manifest digest (the validator refuses any other).
        try:
            binding = await ctx.tracker.consume_model_ensure_capability(
                capability,
                request_id,
                repo_id,
                revision,
                revision,
                manifest_sha256=manifest_sha256,
                held=entry is not None and not misnamed,
            )
        except Exception as exc:
            response = getattr(exc, "response", None)
            raise HTTPException(
                status_code=(
                    response.status_code
                    if response is not None
                    else status.HTTP_503_SERVICE_UNAVAILABLE
                ),
                detail="Validator rejected the model image capability.",
            ) from exc
        lease_id = binding.get("requester_gpu_workload_lease_id")
        if (
            binding.get("request_id") != request_id
            or binding.get("target_server_id") != ctx.config.server_id
            or binding.get("repo_id") != repo_id
            or binding.get("revision") != revision
            or binding.get("requested_revision") != revision
            # Only a lease TD agent's manifest-bound capability opens an image (a prod-compat or a
            # native per-workload GPU lease); their instance, config and volume fields are null.
            or binding.get("requester_kind") not in MODEL_IMAGE_REQUESTER_KINDS
            or not isinstance(lease_id, str)
            or not lease_id
        ):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Consumed model image capability binding mismatch.",
            )
        if misnamed:
            await await_storage_worker(ctx.store.remove_model_image, manifest_sha256)
            entry = None
        grant, expires = ctx.model_image_grants.issue(
            manifest_sha256, ttl_seconds=ctx.model_image_grant_ttl_seconds()
        )
        ctx.remember_model_image_open(manifest_sha256, repo_id, revision)
        answer = {
            "present": entry is not None,
            "manifest_sha256": manifest_sha256,
            "repo_id": repo_id,
            "revision": revision,
            "grant": grant,
            "grant_expires_at": expires,
        }
        if entry is not None:
            answer.update(_image_answer(entry))
            await await_storage_worker(ctx.store.touch_model_image, manifest_sha256)
        audit = _binding_audit_fields(binding)
        logger.info(
            f"ChuteFS: model image {manifest_sha256[:16]} opened ({'hit' if entry else 'miss'}) "
            f"for {repo_id}@{revision} lease={audit['lease']} requester={audit['requester']} "
            f"capability_id={binding.get('capability_id')}"
        )
        return answer

    @app.get("/storage/model_image/{manifest_sha256}")
    async def model_image_entry(request: Request, manifest_sha256: str):
        _image_manifest(manifest_sha256)
        _require_image_grant(request, manifest_sha256)
        entry = await await_storage_worker(ctx.store.model_image_entry, manifest_sha256)
        if entry is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image not held.")
        return _image_answer(entry)

    @app.get("/storage/model_image/{manifest_sha256}/{part}")
    async def model_image_part(request: Request, manifest_sha256: str, part: str):
        _image_manifest(manifest_sha256)
        if part not in store_module.MODEL_IMAGE_PARTS:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No such part.")
        _require_image_grant(request, manifest_sha256)
        try:
            root_hash = model_reads.single_header(request.headers, MODEL_IMAGE_ROOT_HASH_HEADER)
        except model_reads.ModelReadRefused:
            root_hash = None
        if not _MODEL_IMAGE_HEX64.fullmatch(root_hash or ""):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="A read names the root hash of the image that was opened.",
            )
        lease_key = f"model-image-read:{uuid.uuid4().hex}"
        await ctx.protect_model_capacity(
            lease_key, store_module.MODEL_IMAGE_PROTECT_PREFIX + manifest_sha256
        )
        try:
            file_handle = await await_storage_worker(
                _open_model_image_part, ctx.store, manifest_sha256, part, root_hash
            )
        except store_module.ModelImageChanged:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Another upload replaced the image that was opened; open it again.",
            ) from None
        finally:
            await ctx.release_model_capacity(lease_key)
        if file_handle is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image not held.")
        return StreamingResponse(
            _stream_model_file(file_handle),
            media_type="application/octet-stream",
            background=BackgroundTask(file_handle.close),
        )

    @app.put("/storage/model_image/{manifest_sha256}")
    async def model_image_upload(request: Request, manifest_sha256: str):
        _image_manifest(manifest_sha256)
        _require_image_grant(request, manifest_sha256)
        try:
            image_text = model_reads.single_header(
                request.headers, MODEL_IMAGE_IMAGE_BYTES_HEADER
            )
            tree_text = model_reads.single_header(request.headers, MODEL_IMAGE_TREE_BYTES_HEADER)
            root_hash = model_reads.single_header(request.headers, MODEL_IMAGE_ROOT_HASH_HEADER)
            length_text = model_reads.single_header(request.headers, "content-length")
        except model_reads.ModelReadRefused:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="A header is repeated.")
        if (
            not _MODEL_IMAGE_SIZE.fullmatch(image_text or "")
            or not _MODEL_IMAGE_SIZE.fullmatch(tree_text or "")
            or not _MODEL_IMAGE_SIZE.fullmatch(length_text or "")
            or not _MODEL_IMAGE_HEX64.fullmatch(root_hash or "")
        ):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="An upload names its image and tree sizes, its root hash and its length.",
            )
        image_bytes, tree_bytes = int(image_text), int(tree_text)
        try:
            geometry = store_module.model_image_tree_bytes(image_bytes) == tree_bytes
        except ValueError:
            geometry = False
        if not geometry or int(length_text) != image_bytes + tree_bytes:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="The image, its tree and the body do not have one geometry.",
            )
        held = await await_storage_worker(ctx.store.model_image_entry, manifest_sha256)
        stored = held is not None and held["root_hash"] == root_hash
        upload = (manifest_sha256, root_hash)
        if stored or upload in ctx.model_image_uploads:
            # This very image is held or on its way: answered without its body.
            return {"stored": stored, "manifest_sha256": manifest_sha256}
        ctx.model_image_uploads.add(upload)
        reservation = f"model-image-upload:{uuid.uuid4().hex}"
        staged = None
        try:
            if not await ctx.reserve_model_image_capacity(
                reservation, manifest_sha256, image_bytes + tree_bytes
            ):
                raise HTTPException(
                    status_code=status.HTTP_507_INSUFFICIENT_STORAGE,
                    detail="The model cache budget has no room for this image.",
                )
            staged = await await_storage_worker(ctx.store.model_image_staging)
            handles = {}
            try:
                for part, name in store_module.MODEL_IMAGE_PARTS.items():
                    handles[part] = await await_storage_worker(open, staged / name, "xb")
                remaining = {"image": image_bytes, "tree": tree_bytes}
                async for chunk in _received(request.stream(), MODEL_IMAGE_UPLOAD_IDLE_SECONDS):
                    view = memoryview(chunk)
                    for part in ("image", "tree"):
                        if not view:
                            break
                        take = min(len(view), remaining[part])
                        if take:
                            await await_storage_worker(handles[part].write, bytes(view[:take]))
                            remaining[part] -= take
                            ctx._model_capacity_reservations[reservation] -= take
                            view = view[take:]
                    if view:
                        raise HTTPException(
                            status_code=status.HTTP_400_BAD_REQUEST,
                            detail="The body is longer than the image and its tree.",
                        )
                if remaining["image"] or remaining["tree"]:
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail="The body is shorter than the image and its tree.",
                    )
            finally:
                for handle in handles.values():
                    await await_storage_worker(handle.close)
            record = ctx.model_image_open_record(manifest_sha256) or (None, None)
            await await_storage_worker(
                ctx.store.publish_model_image,
                manifest_sha256,
                staged,
                {
                    "root_hash": root_hash,
                    "image_bytes": image_bytes,
                    "tree_bytes": tree_bytes,
                    "repo_id": record[0],
                    "revision": record[1],
                },
            )
            staged = None
            await ctx.enforce_model_cache_budget()
        finally:
            ctx.model_image_uploads.discard(upload)
            if staged is not None:
                await await_storage_worker(ctx.store.discard_model_image_staging, staged)
            await ctx.release_model_capacity(reservation)
        logger.info(f"ChuteFS: model image {manifest_sha256[:16]} stored ({image_bytes + tree_bytes} bytes)")
        return {"stored": True, "manifest_sha256": manifest_sha256}

    @app.delete("/storage/model_image/{manifest_sha256}")
    async def model_image_drop(request: Request, manifest_sha256: str):
        _image_manifest(manifest_sha256)
        _require_image_grant(request, manifest_sha256)
        root_hash = request.headers.get(MODEL_IMAGE_ROOT_HASH_HEADER)
        dropped = await await_storage_worker(ctx.store.remove_model_image, manifest_sha256, root_hash)
        if dropped:
            logger.warning(f"ChuteFS: model image {manifest_sha256[:16]} dropped on a refused load")
        return {"dropped": bool(dropped), "manifest_sha256": manifest_sha256}

    # --- confidential objects -----------------------------------------------------------------

    async def _replicate_to_peer(
        volume_id: str,
        object_id: str,
        peer: Dict,
        ciphertext_sha256: str,
        ciphertext_size_bytes: int,
    ) -> bool:
        return await replicate_object(
            ctx,
            volume_id,
            object_id,
            peer,
            ciphertext_sha256,
            ciphertext_size_bytes,
        )

    async def _report_eviction(object_id: str, error: str) -> None:
        try:
            await ctx.tracker.announce_replicas(
                [{"object_id": object_id, "status": "evicted", "error": error}]
            )
        except Exception as exc:  # noqa: BLE001 - preserve the original storage error
            logger.warning(
                f"Could not report eviction for {object_id} after {error}: {exc}"
            )

    async def _existing_generation_receipt(
        exc: ExistingGenerationError,
        key: str,
        volume_id: str,
        object_id: str,
        salt: bytes,
        streamed: Tuple[int, str],
    ) -> Tuple[int, str]:
        """The stored receipt for an idempotent same-generation re-PUT, else a 409."""
        stored = await await_storage_worker(
            _stored_plaintext_identity, ctx.store, key, volume_id, object_id, salt
        )
        if stored is None:
            # Undecryptable under the tracker-anchored identity. This attempt did not create the
            # file, so it stays; the eviction makes the placement non-authoritative and the erase
            # task removes it.
            await _report_eviction(object_id, "local_ciphertext_invalid")
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail={
                    "code": "local_ciphertext_invalid",
                    "message": "The held generation failed authentication and was evicted.",
                },
            ) from exc
        if stored != streamed:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail={
                    "code": "generation_plaintext_conflict",
                    "message": (
                        "This upload generation already holds different bytes; start a new "
                        "PUT."
                    ),
                },
            ) from exc
        return exc.existing_size, exc.existing_sha256

    @app.post("/storage/object/put")
    async def object_put(request: Request):
        volume_id = request.headers.get("X-ChuteFS-Volume")
        object_id = request.headers.get("X-ChuteFS-Object")
        generation = request.headers.get("X-ChuteFS-Generation")
        grant = request.headers.get("X-ChuteFS-Grant")
        if not volume_id or not object_id or not generation:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Missing volume/object generation identity.",
            )
        # Authenticate the caller's object generation before asking the tracker whether this node
        # is assigned, so the lookup is no existence oracle.
        await _require_grant(
            ctx,
            grant,
            volume_id,
            "put",
            object_id=object_id,
            generation=generation,
        )
        authorization = await ctx.tracker.replica_authorization(object_id)
        if (
            authorization.get("object_id") != object_id
            or authorization.get("volume_id") != volume_id
            or authorization.get("generation") != generation
        ):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Object headers differ from the assigned generation.",
            )
        if authorization.get("placement_status") != "pending":
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="This object placement is already present; a new upload generation is required.",
            )
        if authorization.get("lifecycle_state") != "pending":
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Direct PUT requires a live pending upload generation.",
            )
        format_version = authorization.get("format_version", 4)
        requested_format = request.headers.get("X-ChuteFS-Format", "4")
        if format_version not in (4, 5) or requested_format != str(format_version):
            raise HTTPException(status_code=409, detail="Object format differs from tracker assignment.")
        declared_ciphertext = request.headers.get("X-ChuteFS-Ciphertext-SHA256")
        if format_version == 5 and (not isinstance(declared_ciphertext, str) or len(declared_ciphertext) != 64 or any(c not in "0123456789abcdef" for c in declared_ciphertext)):
            raise HTTPException(status_code=422, detail="Private upload requires its exact ciphertext hash.")
        projected_size = authorization.get("projected_size_bytes")
        if (
            type(projected_size) is not int
            or projected_size < 0
            or projected_size > 9_223_372_036_854_775_807
        ):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Tracker returned an invalid plaintext reservation.",
            )
        exact_ciphertext_budget = projected_size if format_version == 5 else crypto.ciphertext_size_for_plaintext(projected_size)
        if exact_ciphertext_budget > ctx.config.max_object_bytes:
            await _report_eviction(
                object_id, "plaintext_reservation_exceeds_node_limit"
            )
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=(
                    "Plaintext reservation exceeds the node ciphertext limit after "
                    "container framing overhead."
                ),
            )
        content_length = request.headers.get("content-length")
        if content_length is not None:
            try:
                declared_body_bytes = int(content_length)
            except ValueError as exc:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Content-Length must be a non-negative decimal integer.",
                ) from exc
            if (
                declared_body_bytes < 0
                or declared_body_bytes > 9_223_372_036_854_775_807
                or declared_body_bytes != projected_size
            ):
                await _report_eviction(object_id, "plaintext_size_mismatch")
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="Content-Length does not match the immutable plaintext reservation.",
                )
        reservation_id = f"direct:{volume_id}:{object_id}"
        if not await ctx.reserve_capacity(reservation_id, exact_ciphertext_budget):
            await _report_eviction(object_id, "insufficient_storage")
            raise HTTPException(
                status_code=status.HTTP_507_INSUFFICIENT_STORAGE,
                detail=(
                    "Insufficient reserved capacity for the exact framed object while retaining "
                    f"{ctx.config.min_free_disk_gb}GB headroom."
                ),
            )
        request.state.chutefs_capacity_reservation_id = reservation_id
        key = None if format_version == 5 else await ctx.volume_key(volume_id, key_epoch=authorization.get("key_epoch"), policy_id=authorization.get("policy_id"))

        # Each format-4 sealing attempt adds a random attempt salt (CFS6), so retries, failover
        # primaries and re-seals never reuse an AES-GCM (subkey, nonce) pair. A held generation is
        # never re-linked: an equal re-PUT returns the stored receipt, a different plaintext is a
        # 409.
        try:
            salt = base64.b64decode(authorization.get("salt") or "", validate=True)
        except (binascii.Error, ValueError) as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Tracker returned an invalid upload-generation salt.",
            ) from exc
        if len(salt) != 32:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Tracker returned an invalid upload-generation salt.",
            )
        plaintext_hasher = hashlib.sha256()
        plaintext_bytes = 0
        direct_record = {
            "receipt_kind": "direct",
            "volume_id": volume_id,
            "object_id": object_id,
        }

        async def _hashed_plaintext():
            nonlocal plaintext_bytes
            try:
                async for chunk in request.stream():
                    plaintext_bytes += len(chunk)
                    if plaintext_bytes > projected_size:
                        raise HTTPException(
                            status_code=status.HTTP_409_CONFLICT,
                            detail=(
                                "Plaintext body exceeds the immutable reservation."
                            ),
                        )
                    plaintext_hasher.update(chunk)
                    yield chunk
            finally:
                direct_record["plaintext_size_bytes"] = plaintext_bytes
                direct_record["plaintext_sha256"] = plaintext_hasher.hexdigest()

        if format_version == 5:
            direct_record["plaintext_size_bytes"] = None
            direct_record["plaintext_sha256"] = None
            sealed = request.stream()
        else:
            sealed = crypto.encrypt_async(key, volume_id, object_id, salt, _hashed_plaintext())
        try:
            written, sha256, created, journal_path = await _write_async(
                ctx.store,
                volume_id,
                object_id,
                sealed,
                max_bytes=ctx.config.max_object_bytes,
                expected_bytes=exact_ciphertext_budget,
                expected_sha256=declared_ciphertext if format_version == 5 else None,
                publication_record=direct_record,
            )
        except HTTPException as exc:
            if isinstance(exc, ExistingGenerationError) and format_version == 4:
                # Already held: an equal plaintext continues with the STORED receipt (created=False,
                # so nothing below deletes it); anything else is refused without self-eviction.
                written, sha256 = await _existing_generation_receipt(
                    exc,
                    key,
                    volume_id,
                    object_id,
                    salt,
                    (plaintext_bytes, plaintext_hasher.hexdigest()),
                )
                created, journal_path = False, None
            else:
                if exc.status_code == status.HTTP_507_INSUFFICIENT_STORAGE:
                    await _report_eviction(
                        object_id, "insufficient_storage_during_write"
                    )
                elif exc.status_code == status.HTTP_409_CONFLICT:
                    await _report_eviction(object_id, "plaintext_size_mismatch")
                raise
        if format_version == 4 and plaintext_bytes != projected_size:
            if created:
                await await_storage_worker(
                    ctx.store.delete_object, volume_id, object_id
                )
            if journal_path is not None:
                await await_storage_worker(
                    ctx.store.remove_replication_journal, journal_path
                )
            if created:
                await _report_eviction(object_id, "plaintext_size_mismatch")
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    f"Plaintext size {plaintext_bytes} does not match the immutable "
                    f"reservation {projected_size}."
                ),
            )
        plaintext_sha256 = plaintext_hasher.hexdigest() if format_version == 4 else None
        plaintext_bytes = plaintext_bytes if format_version == 4 else None

        recorded = await ctx.tracker.announce_replicas(
            [
                {
                    "object_id": object_id,
                    "status": "stored",
                    "ciphertext_sha256": sha256,
                    "ciphertext_size_bytes": written,
                    "plaintext_size_bytes": plaintext_bytes,
                    "plaintext_sha256": plaintext_sha256,
                }
            ]
        )
        if recorded != 1:
            if created:
                await await_storage_worker(
                    ctx.store.delete_object, volume_id, object_id
                )
            if journal_path is not None:
                await await_storage_worker(
                    ctx.store.remove_replication_journal, journal_path
                )
            if created:
                await _report_eviction(object_id, "primary_receipt_not_recorded")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Tracker did not accept the primary target's possession receipt.",
            )
        if journal_path is not None:
            await await_storage_worker(
                ctx.store.remove_replication_journal, journal_path
            )

        # Replicate to the validator-assigned peers, never a client-supplied list. A tracker failure
        # degrades to rf=1, which the validator's replication-floor check flags.
        held = [ctx.config.server_id]
        try:
            peers = await ctx.tracker.object_replicas(object_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                f"ChuteFS could not fetch assigned replicas for {object_id}: {exc}"
            )
            peers = []
        for peer in peers:
            if peer.get("server_id") == ctx.config.server_id:
                continue
            if await _replicate_to_peer(volume_id, object_id, peer, sha256, written):
                held.append(peer["server_id"])
        return JSONResponse(
            {
                "object_id": object_id,
                "sha256": sha256,
                "plaintext_sha256": plaintext_sha256,
                "salt": base64.b64encode(salt).decode(),
                "ciphertext_bytes": written,
                "holders": held,
            }
        )

    @app.post("/storage/object/replicate")
    async def object_replicate(request: Request):
        capability = request.headers.get("X-ChuteFS-Replication-Capability")
        source_signature = request.headers.get("X-ChuteFS-Source-Signature")
        volume_id = request.headers.get("X-ChuteFS-Volume")
        object_id = request.headers.get("X-ChuteFS-Object")
        if not capability or not source_signature:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=(
                    "Replication requires a one-use validator capability and source "
                    "attested-key proof; owner put grants are never accepted."
                ),
            )
        if not volume_id or not object_id:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Missing volume/object id.",
            )
        expected_sha256 = (
            (request.headers.get("X-ChuteFS-SHA256") or "").strip().lower()
        )
        if len(expected_sha256) != 64 or any(
            char not in "0123456789abcdef" for char in expected_sha256
        ):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Missing or malformed expected ciphertext sha256.",
            )
        try:
            expected_size = int(request.headers.get("X-ChuteFS-Size") or "")
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Missing or malformed exact ciphertext size.",
            ) from exc
        if expected_size < 0 or expected_size > 9_223_372_036_854_775_807:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Exact ciphertext size must fit a signed BIGINT.",
            )

        # The validator checks this target's mTLS identity, the source's signature and every
        # binding, and consumes the token, before request.stream() is touched.
        try:
            binding = await ctx.tracker.consume_replication_capability(
                capability, source_signature
            )
        except HTTPException:
            raise
        except Exception as exc:
            response = getattr(exc, "response", None)
            raise HTTPException(
                status_code=(
                    response.status_code
                    if response is not None
                    else status.HTTP_503_SERVICE_UNAVAILABLE
                ),
                detail="Validator rejected the replication capability.",
            ) from exc

        capability_id = binding.get("capability_id")
        bound_size = binding.get("expected_ciphertext_size_bytes")
        bound_attempt = binding.get("target_placement_attempt")
        required_binding_strings = (
            "source_server_id",
            "source_cert_pubkey_hash",
            "source_storage_incarnation",
            "target_cert_pubkey_hash",
            "target_placement_id",
            "expires_at",
            "transfer_deadline",
        )
        binding_matches = (
            isinstance(capability_id, str)
            and bool(capability_id)
            and type(bound_size) is int
            and bound_size >= 0
            and type(bound_attempt) is int
            and bound_attempt > 0
            and all(
                isinstance(binding.get(field), str) and bool(binding[field])
                for field in required_binding_strings
            )
            and all(
                len(str(binding.get(field))) == 64
                and all(
                    character in "0123456789abcdef"
                    for character in str(binding.get(field))
                )
                for field in (
                    "source_cert_pubkey_hash",
                    "target_cert_pubkey_hash",
                )
            )
            and binding.get("volume_id") == volume_id
            and binding.get("object_id") == object_id
            and binding.get("source_server_id") != ctx.config.server_id
            and binding.get("target_server_id") == ctx.config.server_id
            and binding.get("target_storage_incarnation")
            == ctx.tracker.storage_incarnation
            and binding.get("expected_ciphertext_sha256") == expected_sha256
            and bound_size == expected_size
        )
        if not binding_matches:
            try:
                await ctx.tracker.fail_replication_capability(
                    capability, "request_binding_mismatch"
                )
            except Exception as exc:  # noqa: BLE001 - retain the primary rejection
                logger.warning(
                    f"Could not record replication binding failure {capability_id}: {exc}"
                )
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Request headers do not match the consumed replication capability.",
            )
        capability_id = cast(str, capability_id)
        bound_size = cast(int, bound_size)
        try:
            if await await_storage_worker(ctx.store.has_object, volume_id, object_id):
                await await_storage_worker(
                    ctx.store.delete_object, volume_id, object_id
                )
        except OSError as exc:
            try:
                await ctx.tracker.fail_replication_capability(
                    capability, "preexisting_final_cleanup_failure"
                )
            except Exception as report_exc:  # noqa: BLE001
                logger.warning(
                    f"Could not record preexisting-final cleanup failure "
                    f"{capability_id}: {report_exc}"
                )
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Could not durably clear stale finalized bytes before transfer.",
            ) from exc
        if expected_size > ctx.config.max_object_bytes:
            await ctx.tracker.fail_replication_capability(
                capability, "object_exceeds_maximum"
            )
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"object exceeds max_object_bytes ({ctx.config.max_object_bytes})",
            )
        if not await ctx.reserve_capacity(capability_id, expected_size):
            await ctx.tracker.fail_replication_capability(
                capability, "insufficient_storage"
            )
            raise HTTPException(
                status_code=status.HTTP_507_INSUFFICIENT_STORAGE,
                detail=(
                    "Insufficient reserved capacity for the exact ciphertext while retaining "
                    f"{ctx.config.min_free_disk_gb}GB headroom."
                ),
            )

        journal_path = None
        try:
            try:
                written, ciphertext_sha256, _created, journal_path = await _write_async(
                    ctx.store,
                    volume_id,
                    object_id,
                    request.stream(),
                    max_bytes=ctx.config.max_object_bytes,
                    expected_sha256=expected_sha256,
                    expected_bytes=expected_size,
                    publication_record={
                        "receipt_kind": "capability",
                        "capability": capability,
                        "capability_id": capability_id,
                        "volume_id": volume_id,
                        "object_id": object_id,
                        "ciphertext_sha256": expected_sha256,
                        "ciphertext_size_bytes": expected_size,
                    },
                )
            except HTTPException as exc:
                error = (
                    "insufficient_storage_during_write"
                    if exc.status_code == status.HTTP_507_INSUFFICIENT_STORAGE
                    else "ciphertext_integrity_or_size_mismatch"
                )
                try:
                    await ctx.tracker.fail_replication_capability(capability, error)
                except Exception as report_exc:  # noqa: BLE001
                    logger.warning(
                        f"Could not record replication write failure {capability_id}: "
                        f"{report_exc}"
                    )
                raise
            except Exception as exc:
                error = (
                    "insufficient_storage_during_publish"
                    if isinstance(exc, OSError) and exc.errno == errno.ENOSPC
                    else "storage_write_failure"
                )
                try:
                    await ctx.tracker.fail_replication_capability(capability, error)
                except Exception as report_exc:  # noqa: BLE001
                    logger.warning(
                        f"Could not record replication storage failure {capability_id}: "
                        f"{report_exc}"
                    )
                if error == "insufficient_storage_during_publish":
                    raise HTTPException(
                        status_code=status.HTTP_507_INSUFFICIENT_STORAGE,
                        detail="Storage node ran out of disk while publishing the object.",
                    ) from exc
                raise

            try:
                recorded = await ctx.tracker.complete_replication_capability(
                    capability, ciphertext_sha256, written
                )
            except Exception as exc:
                response = getattr(exc, "response", None)
                if response is not None and response.status_code < 500:
                    await await_storage_worker(
                        ctx.store.delete_object, volume_id, object_id
                    )
                    if journal_path is not None:
                        await await_storage_worker(
                            ctx.store.remove_replication_journal, journal_path
                        )
                    try:
                        await ctx.tracker.fail_replication_capability(
                            capability, "receipt_rejected"
                        )
                    except Exception as report_exc:  # noqa: BLE001
                        logger.warning(
                            f"Could not record rejected receipt {capability_id}: "
                            f"{report_exc}"
                        )
                # A transport/5xx outcome is ambiguous: keep the finalized bytes plus their durable
                # journal. Startup recovery retries the idempotent receipt before serving it as held.
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Could not durably confirm the replication receipt.",
                ) from exc
            if not recorded:
                await await_storage_worker(
                    ctx.store.delete_object, volume_id, object_id
                )
                if journal_path is not None:
                    await await_storage_worker(
                        ctx.store.remove_replication_journal, journal_path
                    )
                try:
                    await ctx.tracker.fail_replication_capability(
                        capability, "receipt_not_recorded"
                    )
                except Exception as report_exc:  # noqa: BLE001
                    logger.warning(
                        f"Could not record missing receipt {capability_id}: {report_exc}"
                    )
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Tracker did not accept the target possession receipt.",
                )
            if journal_path is not None:
                await await_storage_worker(
                    ctx.store.remove_replication_journal, journal_path
                )
            return {
                "object_id": object_id,
                "replicated": True,
                "ciphertext_bytes": written,
                "sha256": ciphertext_sha256,
            }
        finally:
            await ctx.release_capacity(capability_id)

    @app.post("/storage/object/get")
    async def object_get(request: Request):
        body = await request.json()
        volume_id = body.get("volume_id")
        object_id = body.get("object_id")
        generation = body.get("generation")
        grant = body.get("grant")
        # Format-4 (CFS6) objects need the tracker-anchored salt, which is never stored in the file.
        salt_b64 = body.get("salt")
        if not volume_id or not object_id or not generation:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Missing volume/object generation identity.",
            )
        if salt_b64 is None:
            salt = None
        else:
            try:
                if not isinstance(salt_b64, str):
                    raise TypeError("salt must be a base64 string")
                salt = base64.b64decode(salt_b64, validate=True)
                if base64.b64encode(salt).decode("ascii") != salt_b64:
                    raise ValueError("salt base64 encoding is not canonical")
            except (binascii.Error, TypeError, ValueError) as exc:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Salt must be exactly 32 bytes encoded as strict base64.",
                ) from exc
            if len(salt) != 32:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Salt must be exactly 32 bytes encoded as strict base64.",
                )
        grant_binding = await _require_grant(
            ctx,
            grant,
            volume_id,
            "get",
            object_id=object_id,
            generation=generation,
        )
        if (
            grant_binding.get(REQUESTER_SPKI_FIELD) is not None
            and grant_binding.get("policy_id") is None
        ):
            # A restricted launch's non-custody read (custody reads keep the requester
            # capability check below, which already names the measured leaf).
            _require_launch_reader(
                ctx,
                body,
                grant_binding,
                volume_id=volume_id,
                object_id=object_id,
                generation=generation,
                grant=grant,
            )
        if not await await_storage_worker(
            ctx.store.has_object,
            volume_id,
            object_id,
        ):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Object not held here."
            )
        format_version = grant_binding.get("format_version", 4)
        if format_version not in (4, 5) or body.get("format", 4) != format_version:
            raise HTTPException(status_code=409, detail="Object format differs from tracker authority.")
        if format_version == 5:
            return StreamingResponse(ctx.store.read_object(volume_id, object_id), media_type="application/octet-stream")
        if salt is None:
            # Every readable format-4 container is CFS6, which the tracker salt anchors; there is
            # no salt-less (v1/v2 container) read, so nothing is read and no key is fetched.
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Salt is required for this object generation.",
            )
        if body.get("key_epoch") != grant_binding.get("key_epoch") or body.get("policy_id") != grant_binding.get("policy_id"):
            raise HTTPException(status_code=409, detail="Custody epoch/policy differs from object authority")
        if grant_binding.get("policy_id") is not None:
            # A custody volume's key only the customer's authority releases.
            await _require_requester(
                ctx,
                body,
                grant_binding,
                volume_id=volume_id,
                object_id=object_id,
                generation=generation,
                grant=grant,
            )
        key = await ctx.volume_key(volume_id, key_epoch=grant_binding.get("key_epoch"), policy_id=grant_binding.get("policy_id"))
        plaintext = crypto.decrypt_stream(
            key,
            ctx.store.read_object(volume_id, object_id),
            volume_id=volume_id,
            object_id=object_id,
            salt=salt,
        )
        return StreamingResponse(plaintext, media_type="application/octet-stream")

    return app


def _stored_plaintext_identity(
    store: ContentStore,
    volume_key: str,
    volume_id: str,
    object_id: str,
    salt: bytes,
) -> Optional[Tuple[int, str]]:
    """Decrypt a held final object in a worker; its (plaintext size, sha256), or None if invalid."""
    plaintext_hash = hashlib.sha256()
    plaintext_size = 0
    try:
        for chunk in crypto.decrypt_stream(
            volume_key,
            store.read_object(volume_id, object_id),
            volume_id=volume_id,
            object_id=object_id,
            salt=salt,
        ):
            plaintext_size += len(chunk)
            plaintext_hash.update(chunk)
    except (InvalidTag, ValueError):
        return None
    return plaintext_size, plaintext_hash.hexdigest()


async def replicate_object(
    ctx: StorageNodeContext,
    volume_id: str,
    object_id: str,
    peer: Dict,
    ciphertext_sha256: str,
    ciphertext_size_bytes: int,
) -> bool:
    """Push exact local ciphertext using a capability leased immediately before this transfer."""
    capability: Optional[str] = None

    async def _record_source_failure(error: str) -> None:
        if capability is None:
            return
        try:
            await ctx.tracker.fail_replication_capability(capability, error)
        except Exception as exc:  # noqa: BLE001 - retain the original transfer result
            logger.warning(
                f"Could not record source transfer failure for {object_id}: {exc}"
            )

    try:
        if not await await_storage_worker(ctx.store.has_object, volume_id, object_id):
            return False
        local_size = await await_storage_worker(
            ctx.store.object_size, volume_id, object_id
        )
        local_sha256 = await await_storage_worker(
            ctx.store.object_sha256, volume_id, object_id
        )
        if local_sha256 != ciphertext_sha256 or local_size != ciphertext_size_bytes:
            logger.warning(
                f"ChuteFS refused corrupt source {object_id}: local "
                f"{local_sha256}/{local_size}, authoritative "
                f"{ciphertext_sha256}/{ciphertext_size_bytes}"
            )
            await await_storage_worker(ctx.store.delete_object, volume_id, object_id)
            try:
                await ctx.tracker.announce_replicas(
                    [
                        {
                            "object_id": object_id,
                            "status": "evicted",
                            "error": "source_ciphertext_mismatch",
                        }
                    ]
                )
            except (
                Exception
            ) as exc:  # noqa: BLE001 - local corruption stays fail closed
                logger.warning(
                    f"Could not report corrupt source eviction for {object_id}: {exc}"
                )
            raise SourceIntegrityError(
                f"Source {object_id} no longer matches its authoritative receipt."
            )

        peer_pem = await ctx.tracker.peer_cert(peer["server_id"])
        if not peer_pem:
            return False
        ssl_ctx = await await_storage_worker(
            peer_client_ssl_context,
            ctx.config.cert_path,
            ctx.config.key_path,
            peer_pem,
        )
        lease = await ctx.tracker.issue_replication_capability(
            object_id,
            peer["server_id"],
            ciphertext_sha256,
            ciphertext_size_bytes,
        )
        capability = lease.get("capability")
        if not isinstance(capability, str) or not capability:
            raise SourceIntegrityError(
                "Tracker returned no replication capability for the selected peer."
            )
        source_signature = await await_storage_worker(
            _sign_replication_capability, ctx.config.key_path, capability
        )
        url = f"https://{peer['host']}:{peer['port']}/storage/object/replicate"
        headers = {
            "X-ChuteFS-Replication-Capability": capability,
            "X-ChuteFS-Source-Signature": source_signature,
            "X-ChuteFS-Volume": volume_id,
            "X-ChuteFS-Object": object_id,
            "X-ChuteFS-SHA256": ciphertext_sha256,
            "X-ChuteFS-Size": str(ciphertext_size_bytes),
        }

        def _reader():
            yield from ctx.store.read_object(volume_id, object_id)

        connector = aiohttp.TCPConnector(ssl=ssl_ctx)
        async with aiohttp.ClientSession(connector=connector) as session:
            async with session.post(
                url,
                data=_iter_to_async(_reader()),
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=3600),
            ) as resp:
                if resp.status != 200:
                    await _record_source_failure(f"target_http_{resp.status}")
                    logger.warning(
                        f"ChuteFS replicate to {peer['server_id']} returned HTTP {resp.status}"
                    )
                    return False
                response = await resp.json()
                return (
                    response.get("sha256") == ciphertext_sha256
                    and response.get("ciphertext_bytes") == ciphertext_size_bytes
                )
    except SourceIntegrityError:
        raise
    except (
        Exception
    ) as exc:  # noqa: BLE001 - a replica push failure is non-fatal (others may hold it)
        await _record_source_failure("source_transfer_failure")
        logger.warning(f"ChuteFS replicate to {peer['server_id']} failed: {exc}")
        return False


def _open_model_file(store: ContentStore, repo_id: str, revision: str, rel_path: str):
    """Resolve and open a model file while the caller holds its eviction lease."""
    target = store.model_file(repo_id, revision, rel_path)
    if target is None:
        return None
    return open(target, "rb")


def _open_model_image_part(
    store: ContentStore, manifest_sha256: str, part: str, root_hash: str
):
    """Open one part of the held image with ``root_hash`` while the caller holds its eviction lease;
    the served read refreshes its LRU marker."""
    handle = store.open_model_image_part(manifest_sha256, part, root_hash)
    if handle is not None:
        store.touch_model_image(manifest_sha256)
    return handle


def _read_model_chunk(file_handle):
    return file_handle.read(1024 * 1024)


async def _stream_model_file(file_handle):
    """Stream an already-open inode so later cache eviction cannot truncate the response."""
    try:
        while chunk := await await_storage_worker(_read_model_chunk, file_handle):
            yield chunk
    finally:
        await await_storage_worker(file_handle.close)


def _next_sync_chunk(iterator):
    try:
        return False, next(iterator)
    except StopIteration:
        return True, None


async def _iter_to_async(sync_iter):
    """Adapt disk-backed source chunks without reading them on the event loop."""
    iterator = iter(sync_iter)
    try:
        while True:
            exhausted, chunk = await await_storage_worker(_next_sync_chunk, iterator)
            if exhausted:
                return
            yield chunk
    finally:
        close = getattr(iterator, "close", None)
        if close is not None:
            await await_storage_worker(close)
