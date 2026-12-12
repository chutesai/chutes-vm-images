"""Agent-owned private mounts: bootstrap roots first, customer execution only after readiness.

Private mounts need a CPU guest with private mounts enabled and the measured FUSE mount helper
(``/usr/local/bin/chutes-mount``); otherwise the deploy fails. No FUSE capability or volume key
enters the workload container. Every operation runs under the runner lifecycle lock.
"""

from __future__ import annotations
import asyncio
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import time
from chutes_guest_common.private_mounts import MountSessionV1, validate_mounts

SESSION_ROOT = Path("/run/chutes-mounts")
HELPER = "/usr/local/bin/chutes-mount"
SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")


def _write(path, value, mode):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, mode)
    with os.fdopen(fd, "wb") as stream:
        stream.write(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())
        stream.flush()
        os.fsync(stream.fileno())


class PlacementMounts:
    def __init__(self, runner, launch, run):
        self.runner, self.launch, self.run = runner, dict(launch), run
        self.config_id = launch["config_id"]
        if not SAFE_ID.fullmatch(self.config_id):
            raise ValueError("invalid mount placement identity")
        self.declarations = validate_mounts(launch.get("mount_declarations") or [])
        self.directory = SESSION_ROOT / self.config_id
        self.root = (
            Path(runner.config.chute_scratch_mount_path)
            / "private-mounts"
            / self.config_id
        )
        self.processes = {}
        self.ready = None
        self.relay = None
        self.closing = False
        self.watchers = []
        # Per mount policy, the current mount-only capability; the policies whose
        # object_get capability this manager requested and the documents it holds;
        # the renewal task (cancelled at stop).
        self.capabilities = {}
        self.read_policies = set()
        self.read_documents = {}
        self.renewal = None

    async def command(self, args):
        rc, _, _ = await self.run(args)
        if rc:
            raise RuntimeError("Private mount lifecycle command failed")

    async def prepare_roots(self):
        if not self.declarations:
            return []
        if (
            not getattr(self.runner.config, "private_mounts_enabled", False)
            or self.runner.config.compute_type != "cpu"
        ):
            raise RuntimeError("Private mounts require an enabled qualified CPU guest")
        if not Path(HELPER).is_file():
            raise RuntimeError("Measured private mount helper is unavailable")
        SESSION_ROOT.mkdir(mode=0o755, parents=True, exist_ok=True)
        self.root.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if SESSION_ROOT.is_symlink() or self.root.parent.is_symlink():
            raise RuntimeError("Private mount parent is not trusted")
        self.directory.mkdir(mode=0o755, exist_ok=False)
        self.root.mkdir(mode=0o700, exist_ok=False)
        _write(
            self.directory / "identity.json",
            {
                "identity": {
                    field: self.launch.get(field)
                    for field in (
                        "server_id",
                        "config_id",
                        "enrollment_generation",
                        "placement_generation",
                    )
                },
                "declarations": [d.model_dump() for d in self.declarations],
            },
            0o600,
        )
        args = [
            "-v",
            f"{self.directory}:/run/chutes-mounts:ro",
            "-e",
            "CHUTES_MOUNT_READINESS=/run/chutes-mounts/ready.json",
        ]
        for declaration in self.declarations:
            path = self.root / declaration.name
            path.mkdir(mode=0o700)
            await self.command(["mount", "--bind", str(path), str(path)])
            await self.command(["mount", "--make-rshared", str(path)])
            args += [
                "-v",
                f"{path}:{declaration.path}:{'ro,' if declaration.mode == 'ro' else ''}rshared",
            ]
        return args

    async def _recipient(self, descriptor):
        from chutes_agent.custody_recipient import workload_recipient

        return await workload_recipient(
            self.runner, self.launch, self.launch["container_manifest_digest"], descriptor
        )

    def _claims(self, filesystem_id=None):
        from chutes_agent.custody_recipient import workload_claims

        return workload_claims(
            self.runner,
            self.launch,
            self.launch["container_manifest_digest"],
            filesystem_id=filesystem_id,
        )

    async def _content_key(self, session, epoch):
        descriptor = session.key_release["custody"]
        if descriptor["policy_id"] != session.custody_policy_id:
            raise RuntimeError(
                "Custody descriptor differs from owner-selected mount policy"
            )
        claims = self._claims(session.filesystem_id)
        recipient = await self._recipient(descriptor)
        return await recipient.release(
            claims,
            subject_kind="volume_key",
            subject_id=session.volume_id,
            key_epoch=epoch,
        )

    @staticmethod
    def _groups(sessions):
        groups = {}
        for session in sessions:
            groups.setdefault(session.key_release["custody"]["policy_id"], []).append(
                session
            )
        return groups

    async def _mount_capability(self, recipient, group, leaf_spki):
        """One mount-only capability for one policy's sessions (never combined with a read), with
        one entry per distinct (volume, filesystem, mode)."""
        entries = []
        for item in group:
            entry = {
                "volume_id": item.volume_id,
                "filesystem_id": item.filesystem_id,
                "mode": item.mode,
            }
            if entry not in entries:
                entries.append(entry)
        granted = await recipient.request_capability(
            self._claims(),
            requester_spki_sha256=leaf_spki,
            operations=["mount"],
            mounts=entries,
        )
        return granted["mount"]

    async def _read_capability(self, recipient, policy_id, leaf_spki):
        """A SEPARATE object_get request (its own proof), written only to the capability
        directory. A refusal is non-fatal and never touches a mount; returns None then."""
        from chutes_agent.custody_recipient import write_capability

        try:
            read = await recipient.request_capability(
                self._claims(),
                requester_spki_sha256=leaf_spki,
                operations=["object_get"],
            )
            document = read["object_get"]
            await asyncio.to_thread(
                write_capability,
                self.config_id,
                policy_id,
                document.model_dump(mode="json"),
            )
        except Exception:  # noqa: BLE001 - a read refusal is not a mount failure
            return None
        return document

    async def _wants_read(self, recipient, policy_id):
        """The local read-subject check, for a policy whose read document launch preparation
        (``prepare_requester_capability``) does not already own or hold."""
        from chutes_agent.custody_recipient import capability_file, read_subjects_available

        policy = recipient.client.policy
        if policy is None or not read_subjects_available(
            policy,
            kind="workload_agent",
            image_digest=self.launch["container_manifest_digest"],
            code_sha256=self.launch.get("code_sha256"),
        ):
            return False
        if (self.launch.get("custody") or {}).get("policy_id") == policy_id:
            return False
        return not await asyncio.to_thread(
            capability_file(self.config_id, policy_id).exists
        )

    def _apply_log_policy(self, policy):
        """Platform log shipping follows the most restrictive ``support_log_access`` of every custody
        policy verified for the placement; a missing field denies, so only an explicit ``True``
        keeps shipping."""
        if getattr(policy, "support_log_access", False) is True:
            return
        from chutes_agent.custody_recipient import log_shipping

        collector = (getattr(self.runner, "_native_logs", None) or {}).get(
            self.config_id
        )
        if collector is not None:
            collector.deny_shipping()
        else:
            log_shipping(self.runner)[self.config_id] = False

    async def _capabilities(self, sessions, leaf_spki):
        """Phase (2), per mount policy: the mount-only capability for its sessions, then, when the
        local check passes, the object_get capability as its own request.
        """
        documents = {}
        for policy_id, group in self._groups(sessions).items():
            recipient = await self._recipient(group[0].key_release["custody"])
            documents[policy_id] = await self._mount_capability(
                recipient, group, leaf_spki
            )
            self._apply_log_policy(recipient.client.policy)
            if await self._wants_read(recipient, policy_id):
                self.read_policies.add(policy_id)
                document = await self._read_capability(recipient, policy_id, leaf_spki)
                if document is not None:
                    self.read_documents[policy_id] = document
        return documents

    @staticmethod
    def _admitted_writer(session, document):
        """Phase (3): the capability's admitted writer is the session's metadata guest, and the
        session's metadata PEM is exactly that one certificate. Returns the pin to install."""
        from chutes_agent.egress import single_certificate
        from chutes_guest_common.custody_contracts import CustodyRequesterCapabilityV1
        from chutes_guest_common.custody_crypto import unsigned_document

        refused = RuntimeError(
            "metadata identity differs from the custody authority's admitted writer"
        )
        capability = CustodyRequesterCapabilityV1.model_validate(
            unsigned_document(document)
        )
        # The session's (volume, mode) entry: the capability (CustodyRequesterCapabilityV1)
        # names each volume once per mode.
        entries = [
            entry
            for entry in capability.mounts
            if (entry.volume_id, entry.mode) == (session.volume_id, session.mode)
        ]
        if (
            len(entries) != 1
            or entries[0].filesystem_id != session.filesystem_id
            or entries[0].writer_kind != "metadata_td"
            or entries[0].writer_generation != session.writer_generation
            or entries[0].writer_identity_sha256 != session.metadata_cert_pubkey_hash
        ):
            raise refused
        try:
            certificate_pem, spki = single_certificate(session.metadata_cert_pem)
        except ValueError as exc:
            raise refused from exc
        if spki != session.metadata_cert_pubkey_hash:
            raise refused
        return certificate_pem

    async def install(self, relay, path, request_body, response_body):
        if path != f"/instances/launch_config/{self.config_id}/tee":
            return
        response = json.loads(response_body)
        if not response.get("instance_id"):
            return
        from chutes_agent.runtime_statement import capture_launch_binding

        capture_launch_binding(relay, path, request_body, response_body)
        from chutes_guest_common.private_mounts import source_mount_manifest

        source = response.get("code")
        if not isinstance(source, str) or hashlib.sha256(
            source.encode()
        ).hexdigest() != self.launch.get("code_sha256"):
            raise RuntimeError(
                "Private mount source differs from the signed custody selection"
            )
        if source_mount_manifest(source, method=response.get("job_method")) != [
            d.model_dump() for d in self.declarations
        ]:
            raise RuntimeError("Private mounts differ from the owner source manifest")
        sessions = [
            MountSessionV1.model_validate(s) for s in response.get("mount_sessions", [])
        ]
        by_name = {s.name: s for s in sessions}
        if len(by_name) != len(sessions) or any(
            s.name not in {d.name for d in self.declarations} for s in sessions
        ):
            raise RuntimeError("Validator changed private mount selection")
        wanted = {d.name for d in self.declarations if d.required}
        if not wanted.issubset(by_name):
            raise RuntimeError("Validator omitted a required private mount")
        for declaration in self.declarations:
            session = by_name.get(declaration.name)
            if session and (
                session.volume_id,
                session.path,
                session.mode,
                session.custody_policy_id,
            ) != (
                declaration.volume_id,
                declaration.path,
                declaration.mode,
                declaration.custody_policy_id,
            ):
                raise RuntimeError("Mount session differs from signed declaration")
        identity = {
            "config_id": self.config_id,
            "instance_id": response["instance_id"],
            "mounts": [
                {
                    "name": s.name,
                    "mount_session_id": s.mount_session_id,
                    "path": s.path,
                    "volume_id": s.volume_id,
                    "mode": s.mode,
                }
                for s in sessions
            ],
        }
        async with self.runner._lifecycle_lock:
            if self.config_id not in self.runner._containers:
                raise RuntimeError("Placement ended before mount bootstrap")
            if self.ready is not None:
                if self.ready != identity or any(
                    p.returncode is not None for p in self.processes.values()
                ):
                    raise RuntimeError("Mounted placement identity changed")
                return
            self.relay = relay
            from chutes_agent.custody_recipient import certificate_spki
            from chutes_guest_common.custody_crypto import encode_mount_authorization
            from chutes_guest_common.private_mounts import read_key_epochs

            # (1) Per session, the content-key releases (boot key); kept in memory only.
            released = {}
            for session in sessions:
                keys = {}
                for epoch in read_key_epochs(session):
                    keys[str(epoch)] = base64.b64encode(
                        await self._content_key(session, epoch)
                    ).decode()
                released[session.mount_session_id] = keys
            # (2) Per mount policy, the mount-only capability naming the placement relay's leaf
            # (the identity the metadata guest sees) and, separately, a read capability.
            leaf_spki = certificate_spki(relay.cert)
            documents = await self._capabilities(sessions, leaf_spki)
            # (3) The admitted-writer check per session, incl. the exact single-certificate rule.
            pins = {
                session.mount_session_id: self._admitted_writer(
                    session, documents[session.key_release["custody"]["policy_id"]]
                )
                for session in sessions
            }
            # (4) Pins, session ids and authorisations for EVERY session before any helper
            # starts: the helper's first calls need them.
            relay.mount_session_ids = {s.mount_session_id for s in sessions}
            relay.mount_metadata_peers = {
                s.mount_session_id: (
                    s.metadata_endpoint,
                    pins[s.mount_session_id],
                    s.metadata_cert_pubkey_hash,
                )
                for s in sessions
            }
            relay.mount_authorizations = {
                s.mount_session_id: encode_mount_authorization(
                    "capability", documents[s.key_release["custody"]["policy_id"]]
                )
                for s in sessions
            }
            self.capabilities = documents
            # (5) Per session, refresh immediately before its helper starts.
            for session in sessions:
                descriptor = self.directory / f"{session.name}.json"
                keys = released[session.mount_session_id]
                # Key release may take longer than an access token. Refresh with
                # the already delegated placement identity before starting FUSE.
                async with relay.http.post(
                    relay.base + f"/storage/mounts/{session.mount_session_id}/refresh",
                    json={"refresh_token": session.refresh_token},
                    allow_redirects=False,
                ) as renewed:
                    if renewed.status != 200:
                        raise RuntimeError(
                            "Mount credential refresh failed after key release"
                        )
                    refreshed = MountSessionV1.model_validate(await renewed.json())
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
                    getattr(refreshed, field) != getattr(session, field)
                    for field in immutable
                ) or read_key_epochs(refreshed) != [int(epoch) for epoch in keys]:
                    raise RuntimeError(
                        "Mount authority changed while releasing content keys"
                    )
                session = refreshed
                _write(descriptor, session.model_dump(), 0o600)
                private_input = {
                    "content_key_b64": keys[str(session.content_key_epoch)],
                    "content_keys_b64": keys,
                    "delegated_tls_key_pem": relay.key.decode(),
                    "delegated_tls_cert_pem": relay.cert.decode()
                    if isinstance(relay.cert, bytes)
                    else relay.cert,
                    "control_socket": str(relay.socket_path),
                }
                ready = self.directory / f"{session.name}.ready"
                process = await asyncio.create_subprocess_exec(
                    HELPER,
                    "mount",
                    "--session",
                    str(descriptor),
                    "--mountpoint",
                    str(self.root / session.name),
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
                process_identity = await asyncio.to_thread(
                    _process_identity, process.pid
                )
                if process_identity is None:
                    raise RuntimeError(
                        "Private mount helper exited before receiving authority"
                    )
                _write(
                    self.directory / f"{session.name}.process.json",
                    process_identity,
                    0o600,
                )
                process.stdin.write(json.dumps(private_input).encode())
                await process.stdin.drain()
                process.stdin.close()
                private_input.clear()
                keys.clear()
                async with asyncio.timeout(60):
                    while not ready.exists():
                        if process.returncode is not None:
                            raise RuntimeError("Required private mount helper exited")
                        await asyncio.sleep(0.1)
                if process.returncode is not None or not await asyncio.to_thread(
                    os.path.ismount, self.root / session.name
                ):
                    raise RuntimeError(
                        "Private filesystem readiness is not backed by a mount"
                    )
            _write(self.directory / "ready.json", identity, 0o644)
            self.ready = identity
            for process in self.processes.values():
                self.watchers.append(asyncio.create_task(self._watch(process)))
            self.renewal = asyncio.create_task(self._renew_forever(sessions, leaf_spki))

    async def renew_once(self, sessions, leaf_spki, *, now=None):
        """Renew both documents of every mount policy; an expired one loses its pins, authorisation
        or file, so nothing outlives its authority. Returns False when a held document could not be
        renewed (the caller retries sooner)."""
        from chutes_agent.custody_recipient import remove_capability
        from chutes_guest_common.custody_crypto import (
            encode_mount_authorization,
            unsigned_document,
        )

        now = time.time() if now is None else now
        relay = self.relay
        complete = True
        for policy_id, group in self._groups(sessions).items():
            recipient = document = None
            try:
                recipient = await self._recipient(group[0].key_release["custody"])
                document = await self._mount_capability(recipient, group, leaf_spki)
                pins = {
                    session.mount_session_id: self._admitted_writer(session, document)
                    for session in group
                }
            except Exception:  # noqa: BLE001 - keep the current document until it expires
                document = None
            if document is not None:
                self.capabilities[policy_id] = document
                for session in group:
                    sid = session.mount_session_id
                    relay.mount_metadata_peers[sid] = (
                        session.metadata_endpoint,
                        pins[sid],
                        session.metadata_cert_pubkey_hash,
                    )
                    relay.mount_authorizations[sid] = encode_mount_authorization(
                        "capability", document
                    )
            else:
                complete = False
                if unsigned_document(self.capabilities[policy_id])["expires_at"] <= now:
                    for session in group:
                        relay.mount_metadata_peers.pop(session.mount_session_id, None)
                        relay.mount_authorizations.pop(session.mount_session_id, None)
            if policy_id not in self.read_policies:
                continue
            read = None
            if recipient is not None:
                read = await self._read_capability(recipient, policy_id, leaf_spki)
            held = self.read_documents.get(policy_id)
            if read is not None:
                self.read_documents[policy_id] = read
            elif held is not None:
                complete = False
                if unsigned_document(held)["expires_at"] <= now:
                    await asyncio.to_thread(remove_capability, self.config_id, policy_id)
                    self.read_documents.pop(policy_id, None)
        return complete

    async def _renew_forever(self, sessions, leaf_spki):
        """Renew at TTL/2 of the earliest held document; after an incomplete renewal retry every
        60 s."""
        from chutes_guest_common.custody_crypto import unsigned_document

        complete = True
        while not self.closing:
            windows = [
                unsigned_document(document)
                for document in (
                    *self.capabilities.values(),
                    *self.read_documents.values(),
                )
            ]
            if not windows:
                return
            due = min(
                value["issued_at"] + (value["expires_at"] - value["issued_at"]) / 2
                for value in windows
            )
            await asyncio.sleep(60.0 if not complete else max(1.0, due - time.time()))
            complete = await self.renew_once(sessions, leaf_spki)

    async def _watch(self, process):
        await process.wait()
        if self.closing:
            return
        self.ready = None
        # A mounted helper dying is workload failure. The ordinary teardown
        # protocol must still prove cleanup before the validator reuses capacity.
        identity = (
            self.runner._lifecycle.state.get("active")
            if self.runner._lifecycle
            else self.launch
        )
        if identity and identity.get("config_id") == self.config_id:
            try:
                await self.runner.stop(dict(identity))
            except Exception:
                return  # Durable lifecycle custody remains unresolved; inventory reports failure.

    async def stop(self):
        self.closing = True
        if self.renewal is not None:
            self.renewal.cancel()
            try:
                await self.renewal
            except (asyncio.CancelledError, Exception):  # noqa: BLE001 - teardown continues
                pass
            self.renewal = None
        if not self.declarations:
            return
        for name, process in list(self.processes.items()):
            if process.returncode is None:
                process.terminate()
                await asyncio.wait_for(process.wait(), 30)
        for declaration in reversed(self.declarations):
            path = self.root / declaration.name
            if await asyncio.to_thread(os.path.ismount, path):
                await self.command(["umount", str(path)])
            if await asyncio.to_thread(os.path.ismount, path):
                await self.command(["umount", str(path)])
            if await asyncio.to_thread(os.path.ismount, path):
                raise RuntimeError("Private mount absence is not proven")
        if self.relay:
            self.relay.mount_session_ids.clear()
            self.relay.mount_metadata_peers.clear()
            getattr(self.relay, "mount_authorizations", {}).clear()
        await asyncio.to_thread(shutil.rmtree, self.root)
        await asyncio.to_thread(shutil.rmtree, self.directory)
        self.ready = None


def _process_identity(pid):
    root = Path("/proc") / str(pid)
    try:
        status = (root / "stat").read_text()
        start = int(status[status.rfind(")") + 2 :].split()[19])
        command = (root / "cmdline").read_bytes()
        executable = os.readlink(root / "exe")
        if executable != os.path.realpath(HELPER):
            raise RuntimeError("Private mount process executable differs")
        return {
            "pid": pid,
            "start_ticks": start,
            "command_sha256": hashlib.sha256(command).hexdigest(),
            "executable": executable,
        }
    except FileNotFoundError:
        return None


def _pidfd_open(pid):
    if hasattr(os, "pidfd_open"):
        return os.pidfd_open(pid)
    # Some Python distributions were compiled against headers predating pidfds;
    # the measured Linux guest still exposes the same race-free libc operation.
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    function = libc.pidfd_open
    function.argtypes = [ctypes.c_int, ctypes.c_uint]
    function.restype = ctypes.c_int
    descriptor = function(pid, 0)
    if descriptor < 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    return descriptor


def _pidfd_terminate(descriptor):
    import signal

    if hasattr(signal, "pidfd_send_signal"):
        signal.pidfd_send_signal(descriptor, signal.SIGTERM)
        return
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    function = libc.pidfd_send_signal
    function.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint]
    function.restype = ctypes.c_int
    if function(descriptor, signal.SIGTERM, None, 0) < 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))


def _retire_process(saved):
    import select

    pid = saved.get("pid")
    if type(pid) is not int or pid <= 1:
        raise RuntimeError("Private mount process journal is invalid")
    try:
        descriptor = _pidfd_open(pid)
    except ProcessLookupError:
        return
    try:
        current = _process_identity(pid)
        if current is None:
            return
        if current != saved:
            raise RuntimeError("Private mount process identity was reused or changed")
        _pidfd_terminate(descriptor)
        if not select.select([descriptor], [], [], 30)[0]:
            raise RuntimeError("Private mount helper did not terminate within 30 s")
    finally:
        os.close(descriptor)


def _load_journal(path):
    import stat

    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    try:
        info = os.fstat(fd)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_nlink != 1
            or info.st_uid != 0
            or info.st_size > 65536
        ):
            raise RuntimeError("Private mount custody journal is unsafe")
        raw = os.read(fd, 65537)
        if len(raw) != info.st_size:
            raise RuntimeError("Private mount custody journal changed while reading")
        return json.loads(raw)
    finally:
        os.close(fd)


async def cleanup_abandoned(identity, scratch_root, run):
    """Called only under lifecycle lock after authoritative container absence."""
    config_id = identity.get("config_id")
    if not isinstance(config_id, str) or not SAFE_ID.fullmatch(config_id):
        raise RuntimeError("Invalid abandoned mount placement")
    directory = SESSION_ROOT / config_id
    root = Path(scratch_root) / "private-mounts" / config_id
    if not directory.exists():
        if root.exists():
            raise RuntimeError("Private mount roots have no custody journal")
        return
    saved = await asyncio.to_thread(_load_journal, directory / "identity.json")
    fields = ("server_id", "config_id", "enrollment_generation", "placement_generation")
    if saved.get("identity") != {field: identity.get(field) for field in fields}:
        raise RuntimeError("Private mount custody belongs to another placement")
    declarations = validate_mounts(saved.get("declarations"))
    for declaration in declarations:
        process = directory / (declaration.name + ".process.json")
        if process.exists():
            await asyncio.to_thread(
                _retire_process, await asyncio.to_thread(_load_journal, process)
            )
    for declaration in reversed(declarations):
        path = root / declaration.name
        for _ in range(2):
            if not await asyncio.to_thread(os.path.ismount, path):
                break
            code, _, _ = await run(["umount", str(path)])
            if code:
                raise RuntimeError("Abandoned private mount cleanup failed")
        if await asyncio.to_thread(os.path.ismount, path):
            raise RuntimeError("Abandoned private mount is still mounted")
    await asyncio.to_thread(shutil.rmtree, root)
    await asyncio.to_thread(shutil.rmtree, directory)
