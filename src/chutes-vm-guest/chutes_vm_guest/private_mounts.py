"""Private filesystem bootstrap in an owner-approved VM, before its application unit."""
import asyncio
import base64
import json
import os
import time
from pathlib import Path

from chutes_vm_guest.gpu import placement_id, tee_type
from cryptography.hazmat.primitives import serialization
from chutes_guest_common.custody_contracts import CustodyRecipientClaimsInputV1
from chutes_guest_common.custody_recipient import AttestedCustodyRecipient
from chutes_guest_common.owner_key_store import owner_access_pin
from chutes_guest_common.private_mounts import MountSessionV1

HELPER = "/usr/local/bin/chutes-mount"
OWNER_STORE_ROOT = "/run/chutes-owner"
PEER_STATE_PATH = "/run/chutes-wg/peers.json"


def byovm_access_pin(claims):
    """The guest's owner access key pin, under the shared peer-state lock that
    chutes-provision's ``provision_vm_keys`` takes."""
    return owner_access_pin(
        kind="byovm_guest",
        image_digest=claims["artifact_root_sha256"],
        code_sha256=None,
        root=OWNER_STORE_ROOT,
        config_id=placement_id(claims),
        peer_state_path=PEER_STATE_PATH,
    )


def admitted_writer(session, document):
    """The capability's admitted writer is the session's ChuteFS metadata guest
    (``metadata_cert_pubkey_hash``), with equal volume, filesystem and mode; else no helper starts.
    Its signer is the key-custody service the volume's owner names in a custody policy
    (``chutes_guest_common.custody_contracts``)."""
    from chutes_guest_common.custody_contracts import CustodyRequesterCapabilityV1
    from chutes_guest_common.custody_crypto import unsigned_document

    capability = CustodyRequesterCapabilityV1.model_validate(
        unsigned_document(document)
    )
    # The session's (volume, mode) entry: the capability schema names each pair at most once.
    entries = [
        entry
        for entry in capability.mounts
        if (entry.volume_id, entry.mode) == (session.volume_id, session.mode)
    ]
    if (
        capability.operations != ["mount"]
        or len(entries) != 1
        or entries[0].filesystem_id != session.filesystem_id
        or entries[0].writer_kind != "metadata_td"
        or entries[0].writer_generation != session.writer_generation
        or entries[0].writer_identity_sha256 != session.metadata_cert_pubkey_hash
    ):
        raise RuntimeError(
            "metadata identity differs from the custody authority's admitted writer"
        )


class VmPrivateMounts:
    def __init__(self, service):
        self.service = service
        self.sessions = None
        self.processes = {}
        self.paths = {}
        self.directory = Path("/run/chutes-vm/private-mounts")
        # Per mount name, the held mount capability's (issued_at, expires_at).
        self.capabilities = {}

    async def _sessions(self):
        if self.service.measured.get("private_mounts_enabled") is not True:
            raise RuntimeError("VM private mounts are disabled by measured policy")
        if self.sessions is not None:
            return self.sessions
        claims = self.service.claims
        result = await self.service.api(
            f"/storage/vm/{claims['vm_workload_id']}/mount-sessions", {}
        )
        if (
            result.get("vm_id") != claims["vm_workload_id"]
            or result.get("launch_generation") != claims["vm_launch_generation"]
        ):
            raise RuntimeError("VM mount session issuer returned another generation")
        sessions = [
            MountSessionV1.model_validate(value) for value in result["mount_sessions"]
        ]
        by_name = {session.name: session for session in sessions}
        declarations = {
            mount["name"]: mount
            for mount in self.service.verified["mounts"]
            if mount["kind"] == "chutefs"
        }
        if len(by_name) != len(sessions) or set(by_name) - set(declarations):
            raise RuntimeError("VM mount session selection was changed")
        if {name for name, mount in declarations.items() if mount["required"]} - set(
            by_name
        ):
            raise RuntimeError("VM required private mount session was omitted")
        for name, session in by_name.items():
            mount = declarations[name]
            if mount["custody_policy_id"] not in claims[
                "allowed_custody_policy_ids"
            ] or (
                session.volume_id,
                session.path,
                session.mode,
                session.custody_policy_id,
            ) != (
                mount["volume_id"],
                mount["mount_point"],
                mount["mode"],
                mount["custody_policy_id"],
            ):
                raise RuntimeError(
                    "VM mount session differs from owner-approved artifact intent"
                )
        self.sessions = by_name
        return by_name

    async def _recipient(self, session):
        """The guest as an attested custody recipient (the party the custody authority releases
        a key to after verifying its evidence) for the session's custody descriptor and the
        guest's key."""
        service = self.service
        claims = service.claims
        descriptor = session.key_release["custody"]
        if descriptor["policy_id"] != session.custody_policy_id:
            raise RuntimeError("VM mount custody differs from owner-approved policy")
        cert = await asyncio.to_thread(Path(service.config.cert_path).read_bytes)
        key = serialization.load_pem_private_key(
            await asyncio.to_thread(Path(service.config.key_path).read_bytes),
            password=None,
        )

        async def quote(nonce):
            from chutes_agent.registration import _maybe_vtpm_quote

            from chutes_guest_services.providers.base import get_quote_provider

            provider = get_quote_provider(tee_type(claims))
            report = await provider.get_quote(nonce, cert_path=service.config.cert_path)
            chain = getattr(provider, "last_cert_chain", None)
            return {
                "quote": base64.b64encode(report).decode(),
                "tee_type": tee_type(claims),
                "snp_cert_chain": base64.b64encode(chain).decode() if chain else None,
                "vtpm_quote": await _maybe_vtpm_quote(
                    tee_type(claims), nonce, service.config.cert_path
                ),
            }

        return AttestedCustodyRecipient(
            descriptor["authority"],
            descriptor["policy_id"],
            descriptor["policy_generation"],
            cert_pem=cert,
            private_key=key,
            quote=quote,
            access_pin=byovm_access_pin(claims),
        )

    def _identity(self, session):
        service = self.service
        claims = service.claims
        registration = service.registration
        identity = {
            "config_id": placement_id(claims),
            "user_id": claims["workload_owner_user_id"],
            "container_manifest_digest": claims["artifact_root_sha256"],
            "server_id": claims["server_id"],
            "recipient_kind": "byovm_guest",
            "issued_at": int(time.time()),
            "measurement_name": registration["measurement_name"],
            "measurement_version": registration["measurement_version"],
            "config_fingerprint": registration["measurement_config_fingerprint"],
            "trust_set_fingerprint": registration["trust_set_fingerprint"],
            "filesystem_id": session.filesystem_id,
            "vm_id": claims["vm_workload_id"],
            # The owner-approved measured policy decides SSH; on a BYOVM guest the claims'
            # owner_connect is that same SSH switch.
            "ssh_enabled": service.measured["ssh_enabled"] is True,
            "owner_connect": service.measured["ssh_enabled"] is True,
        }
        CustodyRecipientClaimsInputV1.model_validate(identity)
        return identity

    async def _key(self, session, epoch):
        recipient = await self._recipient(session)
        return await recipient.release(
            self._identity(session),
            subject_kind="volume_key",
            subject_id=session.volume_id,
            key_epoch=epoch,
        )

    async def _mount_capability(self, session):
        """The MOUNT-ONLY capability naming the guest's own attested key (the certificate
        chutes-mount presents to the metadata guest's ChuteFS gateway), then the admitted-writer
        check."""
        from chutes_guest_common.custody_crypto import key_id

        recipient = await self._recipient(session)
        granted = await recipient.request_capability(
            self._identity(session),
            requester_spki_sha256=key_id(recipient.key),
            operations=["mount"],
            mounts=[
                {
                    "volume_id": session.volume_id,
                    "filesystem_id": session.filesystem_id,
                    "mode": session.mode,
                }
            ],
        )
        document = granted["mount"]
        admitted_writer(session, document)
        return document

    def _write_authorization(self, session, document):
        """Write-temp + rename of the exact header value (0600) chutes-mount sends."""
        from chutes_guest_common.custody_crypto import (
            encode_mount_authorization,
            unsigned_document,
        )

        value = encode_mount_authorization("capability", document).encode("ascii")
        target = self.directory / (session.name + ".authorization")
        temporary = self.directory / ("." + session.name + ".authorization.tmp")
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
        fd = os.open(
            temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600
        )
        with os.fdopen(fd, "wb") as output:
            output.write(value)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, target)
        capability = unsigned_document(document)
        self.capabilities[session.name] = (
            capability["issued_at"],
            capability["expires_at"],
        )
        return target

    async def prepare(self, mount):
        session = (await self._sessions()).get(mount["name"])
        if session is None:
            return False
        if not Path(HELPER).is_file() or mount["name"] in self.processes:
            raise RuntimeError(
                "VM measured mount helper unavailable or already started"
            )
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        descriptor = self.directory / (session.name + ".json")
        from chutes_guest_common.private_mounts import read_key_epochs

        keys = {}
        for epoch in read_key_epochs(session):
            keys[str(epoch)] = base64.b64encode(
                await self._key(session, epoch)
            ).decode()
        # The mount-only capability and the admitted-writer check come after the key releases and
        # before the refresh, which stays immediately before the helper.
        document = await self._mount_capability(session)
        authorization = await asyncio.to_thread(
            self._write_authorization, session, document
        )
        refreshed = MountSessionV1.model_validate(
            await self.service.api(
                f"/storage/mounts/{session.mount_session_id}/refresh",
                {"refresh_token": session.refresh_token},
            )
        )
        immutable = (
            "mount_session_id",
            "filesystem_id",
            "volume_id",
            "custody_policy_id",
            "name",
            "path",
            "mode",
            "content_key_epoch",
            "writer_generation",
            "metadata_endpoint",
            "metadata_cert_pubkey_hash",
            "metadata_cert_pem",
        )
        if any(
            getattr(refreshed, field) != getattr(session, field) for field in immutable
        ) or read_key_epochs(refreshed) != [int(epoch) for epoch in keys]:
            raise RuntimeError(
                "VM mount authority changed while releasing content keys"
            )
        session = refreshed
        fd = os.open(
            descriptor, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600
        )
        with os.fdopen(fd, "w") as output:
            json.dump(
                session.model_dump(), output, separators=(",", ":"), sort_keys=True
            )
        service = self.service
        secret = {
            "content_key_b64": keys[str(session.content_key_epoch)],
            "content_keys_b64": keys,
            "delegated_tls_cert_pem": Path(service.config.cert_path).read_text(),
            "delegated_tls_key_pem": Path(service.config.key_path).read_text(),
            "control_url": service.measured["managed_control_url"],
            "control_ca_pem": Path(service.measured["api_ca_path"]).read_text(),
            "mount_authorization_file": str(authorization),
        }
        ready = self.directory / (session.name + ".ready")
        process = await asyncio.create_subprocess_exec(
            HELPER,
            "mount",
            "--session",
            str(descriptor),
            "--mountpoint",
            mount["mount_point"],
            "--ready-file",
            str(ready),
            "--cache-dir",
            "memory",
            "--cache-size",
            "0",
            "--no-bgjob",
            "--key-stdin",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        self.processes[session.name] = process
        self.paths[session.name] = mount["mount_point"]
        process.stdin.write(json.dumps(secret).encode())
        await process.stdin.drain()
        process.stdin.close()
        secret.clear()
        keys.clear()
        async with asyncio.timeout(60):
            while not ready.exists():
                if process.returncode is not None:
                    raise RuntimeError("VM private mount helper failed")
                await asyncio.sleep(0.1)
        if process.returncode is not None or not await asyncio.to_thread(
            os.path.ismount, mount["mount_point"]
        ):
            raise RuntimeError("VM private mount readiness has no live mount")
        return True

    async def healthy(self):
        for name, process in self.processes.items():
            if process.returncode is not None or not await asyncio.to_thread(
                os.path.ismount, self.paths[name]
            ):
                return False
        await self.renew()
        return True

    async def renew(self, now=None):
        """Renew each mount capability at TTL/2 (write-temp + rename; chutes-mount
        re-reads the file when it changes). A failed renewal keeps the current document -- the
        metadata guest refuses it once expired -- and is retried on the next health check."""
        now = time.time() if now is None else now
        for name, (issued_at, expires_at) in list(self.capabilities.items()):
            session = (self.sessions or {}).get(name)
            if session is None or now < issued_at + (expires_at - issued_at) / 2:
                continue
            try:
                document = await self._mount_capability(session)
                await asyncio.to_thread(self._write_authorization, session, document)
            except Exception:  # noqa: BLE001 - keep the held document until it expires
                continue

    async def stop(self):
        # SIGTERM lets the helper close its metadata session before process exit.
        for process in self.processes.values():
            if process.returncode is None:
                process.terminate()
                await asyncio.wait_for(process.wait(), 30)
        from chutes_vm_guest.mounts import command

        for path in self.paths.values():
            if await asyncio.to_thread(os.path.ismount, path):
                await command(["umount", path])
            if await asyncio.to_thread(os.path.ismount, path):
                raise RuntimeError("VM private mount cleanup is unproven")
        self.processes.clear()
        self.paths.clear()
