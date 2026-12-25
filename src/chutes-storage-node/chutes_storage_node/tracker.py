"""Client for the validator as tracker (its /storage/* and /servers/*/luks/attest routes).

Announce/replica-announce are authenticated by this guest's current attested certificate (live mTLS
possession at the validator's terminator, the storage role and a fresh accepted storage attestation);
peer discovery and the certificate lookups by this guest's attested mTLS client certificate; the
per-volume key fetch by a fresh quote (Intel TDX or AMD SEV-SNP) bound to a single-use storage_key
nonce and the certificate.
"""

from __future__ import annotations

import base64
import hashlib
import json
from typing import Dict, List, Optional
from urllib.parse import quote as urlquote
from uuid import UUID

import httpx
from chutes_guest_common import report_data_tags

from chutes_guest_services.providers.base import detect_tee_type, get_quote_provider
from chutes_storage_node.config import StorageNodeConfig
from chutes_storage_node.peer_auth import validator_client_ssl_context

# Declared on every grant verification: the validator answers a restricted launch's ``get`` grant
# only to a node that enforces the launch-read binding (router.py).
REQUESTER_BINDING_HEADER = "X-Chutes-Requester-Binding"
REQUESTER_BINDING_VALUE = "chutes.chutefs-launch-read-request.v1"
REQUESTER_SPKI_FIELD = "requester_spki_sha256"


class StorageTracker:
    def __init__(
        self,
        config: StorageNodeConfig,
        storage_incarnation: str,
    ):
        self._config = config
        self._base = config.api_base()
        self._storage_incarnation = str(UUID(storage_incarnation))
        self._ssl = validator_client_ssl_context(
            config.cert_path, config.key_path, config.ca_path
        )

    @property
    def storage_incarnation(self) -> str:
        return self._storage_incarnation

    def _client(self, timeout: float = 60.0) -> httpx.AsyncClient:
        kwargs: Dict = {"base_url": self._base, "timeout": timeout}
        # The pinned validator CA when the image measures one, else the system trust store; the
        # validator's certificate is always verified.
        kwargs["verify"] = self._ssl if self._ssl is not None else True
        return httpx.AsyncClient(**kwargs)

    def _attested_headers(self) -> Dict[str, str]:
        """Forward the attested client cert as a header only when ``CHUTES_SEND_CLIENT_CERT_HEADER``
        is set (false in the image's measured ``agent.env``; see ``volume_setup``)."""
        headers: Dict[str, str] = {}
        if self._config.send_client_cert_header:
            with open(self._config.cert_path) as fp:
                headers["X-Client-Cert"] = urlquote(fp.read())
        return headers

    # --- announce ---------------------------------------------------------------------------------

    async def announce_models(
        self,
        disk_free_gb: int,
        snapshot_id: str,
        page_index: int,
        holdings: List[Dict],
        complete: bool,
    ) -> Dict:
        body = {
            "server_id": self._config.server_id,
            "snapshot_id": snapshot_id,
            "page_index": page_index,
            "storage_incarnation": self._storage_incarnation,
            "disk_free_gb": disk_free_gb,
            "holdings": holdings,
            "complete": complete,
        }
        body_str = json.dumps(body)
        async with self._client() as client:
            resp = await client.post(
                "/storage/announce",
                content=body_str,
                headers={
                    "Content-Type": "application/json",
                    **self._attested_headers(),
                },
            )
            resp.raise_for_status()
            return resp.json()

    async def announce_replicas(self, placements: List[Dict]) -> int:
        body = {
            "server_id": self._config.server_id,
            "storage_incarnation": self._storage_incarnation,
            "placements": placements,
        }
        body_str = json.dumps(body)
        async with self._client() as client:
            resp = await client.post(
                "/storage/replicas/announce",
                content=body_str,
                headers={
                    "Content-Type": "application/json",
                    **self._attested_headers(),
                },
            )
            resp.raise_for_status()
            return resp.json().get("recorded", 0)

    async def rebind_replica_certificates(
        self,
        request_id: str,
        old_cert_pubkey_hash: str,
        placements: List[Dict],
    ) -> Dict:
        """Re-prove exact local bytes after a same-incarnation cert rotation."""

        async with self._client() as client:
            resp = await client.post(
                "/storage/replicas/rebind-cert",
                json={
                    "request_id": request_id,
                    "storage_incarnation": self._storage_incarnation,
                    "old_cert_pubkey_hash": old_cert_pubkey_hash,
                    "placements": placements,
                },
                headers=self._attested_headers(),
            )
            resp.raise_for_status()
            return resp.json()

    async def record_inventory_page(
        self,
        snapshot_id: str,
        entries: List[Dict],
        complete: bool,
    ) -> Dict:
        """Submit one bounded finalized-file inventory page over current attested mTLS."""
        async with self._client() as client:
            resp = await client.post(
                "/storage/inventory",
                json={
                    "snapshot_id": snapshot_id,
                    "storage_incarnation": self._storage_incarnation,
                    "entries": entries,
                    "complete": complete,
                },
            )
            resp.raise_for_status()
            return resp.json()

    async def claim_erase_tasks(self, limit: int = 25) -> List[Dict]:
        """Lease exact-generation erasures for this mounted storage incarnation."""
        async with self._client() as client:
            resp = await client.get(
                "/storage/erase/tasks",
                params={"limit": max(1, min(limit, 100))},
            )
            resp.raise_for_status()
            return resp.json().get("tasks", [])

    async def record_erase_result(
        self,
        task_id: str,
        *,
        erased: bool,
        file_was_present: Optional[bool] = None,
        error: Optional[str] = None,
    ) -> bool:
        body: Dict = {"status": "erased" if erased else "failed"}
        if erased:
            body["file_was_present"] = bool(file_was_present)
        else:
            body["error"] = (error or "local_erase_failed")[:256]
        async with self._client() as client:
            resp = await client.post(
                f"/storage/erase/tasks/{task_id}/result",
                json=body,
            )
            resp.raise_for_status()
            return bool(resp.json().get("recorded"))

    # --- peer discovery + cert authority ----------------------------------------------------------

    async def model_peers(self, repo_id: str, revision: str) -> List[Dict]:
        async with self._client() as client:
            resp = await client.get(
                "/storage/peers/model",
                params={"repo_id": repo_id, "revision": revision},
            )
            resp.raise_for_status()
            return resp.json().get("peers", [])

    async def peer_cert(self, server_id: str) -> Optional[str]:
        async with self._client() as client:
            resp = await client.get(f"/storage/peers/cert/{server_id}")
            if resp.status_code == 404:
                return None
            resp.raise_for_status()
            return resp.json().get("attested_cert")

    async def consume_model_ensure_capability(
        self,
        capability: str,
        request_id: str,
        repo_id: str,
        revision: str,
        requested_revision: str,
        *,
        manifest_sha256: Optional[str] = None,
        held: Optional[bool] = None,
    ) -> Dict:
        """Consume one requester-issued model capability as this exact mTLS target. A capability
        that binds a model's manifest digest (a model image open) is consumed only with exactly
        that ``manifest_sha256`` and with ``held``, whether this node holds the image: the validator
        gives a download token only for one that is not held. Any other is consumed without both."""
        body = {
            "capability": capability,
            "request_id": request_id,
            "repo_id": repo_id,
            "revision": revision,
            "requested_revision": requested_revision,
        }
        if manifest_sha256 is not None:
            body["manifest_sha256"] = manifest_sha256
            body["held"] = held is True
        async with self._client() as client:
            resp = await client.post("/storage/model/capabilities/consume", json=body)
            resp.raise_for_status()
            return resp.json()

    async def object_replicas(self, object_id: str) -> List[Dict]:
        """The validator-assigned replica peers for an object: the primary replicates to THIS
        authoritative set rather than a client-supplied X-ChuteFS-Peers header."""
        async with self._client() as client:
            resp = await client.get(f"/storage/objects/{object_id}/replicas")
            resp.raise_for_status()
            return resp.json().get("peers", [])

    async def replica_authorization(self, object_id: str) -> Dict:
        """This target node's current assignment, authenticated by its live mTLS certificate."""
        async with self._client() as client:
            resp = await client.get(
                f"/storage/objects/{object_id}/replica-authorization"
            )
            resp.raise_for_status()
            data = resp.json()
            if data.get("storage_incarnation") != self._storage_incarnation:
                raise RuntimeError(
                    "Tracker authorized a different storage-volume incarnation."
                )
            return data

    async def repair_tasks(self) -> List[Dict]:
        """Capability-free repair descriptors for objects this exact node holds."""
        async with self._client() as client:
            resp = await client.get("/storage/repair/tasks")
            resp.raise_for_status()
            return resp.json().get("tasks", [])

    # --- one-use secure replication ---------------------------------------------------------------

    async def issue_replication_capability(
        self,
        object_id: str,
        target_server_id: str,
        ciphertext_sha256: str,
        ciphertext_size_bytes: int,
    ) -> Dict:
        """Lease one exact target transfer immediately before opening its request body."""
        async with self._client() as client:
            resp = await client.post(
                "/storage/replication/capabilities",
                json={
                    "object_id": object_id,
                    "target_server_id": target_server_id,
                    "ciphertext_sha256": ciphertext_sha256,
                    "ciphertext_size_bytes": ciphertext_size_bytes,
                },
            )
            resp.raise_for_status()
            return resp.json()

    async def consume_replication_capability(
        self, capability: str, source_signature: str
    ) -> Dict:
        """Consume as the current target before the target reads any streamed bytes."""
        async with self._client() as client:
            resp = await client.post(
                "/storage/replication/capabilities/consume",
                json={
                    "capability": capability,
                    "source_signature": source_signature,
                },
            )
            resp.raise_for_status()
            return resp.json()

    async def complete_replication_capability(
        self,
        capability: str,
        ciphertext_sha256: str,
        ciphertext_size_bytes: int,
    ) -> bool:
        """Submit the exact receipt after durable no-replace publication."""
        async with self._client() as client:
            resp = await client.post(
                "/storage/replication/capabilities/complete",
                json={
                    "capability": capability,
                    "ciphertext_sha256": ciphertext_sha256,
                    "ciphertext_size_bytes": ciphertext_size_bytes,
                },
            )
            resp.raise_for_status()
            return bool(resp.json().get("recorded"))

    async def fail_replication_capability(self, capability: str, error: str) -> bool:
        """Record a bounded target-observed transfer failure."""
        async with self._client() as client:
            resp = await client.post(
                "/storage/replication/capabilities/fail",
                json={"capability": capability, "error": error[:256]},
            )
            resp.raise_for_status()
            return bool(resp.json().get("recorded"))

    # --- grant verification (object op authorization) ---------------------------------------------

    @staticmethod
    def grant_sha256(grant: str) -> str:
        """The grant digest a custody requester signs: sha256 of the grant string."""
        return hashlib.sha256(grant.encode("utf-8")).hexdigest()

    async def verify_grant(
        self,
        grant: str,
        volume_id: str,
        op: str,
        *,
        object_id: Optional[str] = None,
        generation: Optional[str] = None,
    ) -> Optional[Dict]:
        body = {"grant": grant, "volume_id": volume_id, "op": op}
        if op == "list":
            if object_id is not None or generation is not None:
                raise ValueError("list grant verification cannot carry object identity")
        elif not object_id or not generation:
            raise ValueError(
                "object grant verification requires exact generation identity"
            )
        else:
            body.update({"object_id": object_id, "generation": generation})
        async with self._client() as client:
            resp = await client.post(
                "/storage/grant/verify",
                json=body,
                headers={REQUESTER_BINDING_HEADER: REQUESTER_BINDING_VALUE},
            )
            if resp.status_code != 200:
                return None
            return resp.json()

    # --- per-volume key release (attested) --------------------------------------------------------

    async def reseal_tasks(self) -> list[dict]:
        async with self._client() as client:
            response = await client.get("/storage/reseal/tasks")
            response.raise_for_status()
            tasks = response.json().get("tasks")
            if not isinstance(tasks, list) or len(tasks) > 1:
                raise ValueError("Invalid bounded reseal task response")
            return tasks

    async def fail_reseal(self, task_id: str, attempt: int):
        async with self._client() as client:
            response = await client.post(f"/storage/reseal/tasks/{task_id}/failed", json={"attempt": attempt})
            response.raise_for_status()
            return response.json()

    async def complete_reseal(self, task_id: str, attempt: int, plaintext_sha256: str):
        async with self._client() as client:
            response = await client.post(f"/storage/reseal/tasks/{task_id}/complete", json={"attempt": attempt, "plaintext_sha256": plaintext_sha256})
            response.raise_for_status()
            return response.json()

    async def volume_custody(self, volume_id: str) -> dict:
        from chutes_guest_common.custody_contracts import VolumeCustodyDescriptorV1
        async with self._client() as client:
            response = await client.get(f"/storage/volumes/{volume_id}/custody")
            response.raise_for_status()
            descriptor = VolumeCustodyDescriptorV1.model_validate(response.json())
            if descriptor.volume_id != volume_id:
                raise ValueError("Custody descriptor volume mismatch")
            return descriptor.model_dump(mode="json", by_alias=True)

    async def fetch_volume_key(self, volume_id: str) -> str:
        """Obtain a confidential volume's app-layer key via a fresh attested quote."""
        async with self._client() as client:
            nonce_resp = await client.get("/storage/key-nonce")
            nonce_resp.raise_for_status()
            nonce = nonce_resp.json()["nonce"]

            tee_type = detect_tee_type() or "tdx"
            provider = get_quote_provider(tee_type)
            # report_data[0:32] is the tagged slot sha256(chutes-report-data/storage-key-v1\0 ||
            # storage_key_nonce); the validator refuses the untagged derivation.
            quote = await provider.get_quote(
                nonce,
                cert_path=self._config.cert_path,
                tag=report_data_tags.tag("storage-key"),
            )
            cert_chain = getattr(provider, "last_cert_chain", None)
            body: Dict = {
                "server_id": self._config.server_id,
                "quote": base64.b64encode(quote).decode(),
                "tee_type": tee_type,
            }
            if cert_chain:
                body["snp_cert_chain"] = base64.b64encode(cert_chain).decode()
            headers = {"X-Chutes-Nonce": nonce}
            if self._config.send_client_cert_header:
                with open(self._config.cert_path) as fp:
                    headers["X-Client-Cert"] = urlquote(fp.read())
            resp = await client.post(
                f"/storage/volumes/{volume_id}/key", json=body, headers=headers
            )
            resp.raise_for_status()
            return resp.json()["key"]
