"""Measured VM identity, registration, mount/ready gating and orderly shutdown."""

import argparse
import asyncio
import base64
import errno
import hashlib
import json
import os
import resource
import ssl
import time
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpcore
import httpx
import uvicorn
from chutes_vm_guest import INTEGRATION_VERSION
from chutes_vm_guest.boot import read_regular, run_boot_gate, startup_status
from chutes_vm_guest.gpu import is_gpu_owner, placement_binding, placement_id, tee_type
from chutes_vm_guest.listener import ListenerEventLoop, config_options
from chutes_vm_guest.mounts import MountRefusal, Mounts, command
from chutes_vm_guest.policy import install_policy
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, ed25519
from cryptography.x509.oid import NameOID
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from chutes_guest_services.exceptions import AttestationException

FAILURE_REPORT_TIMEOUT_SECONDS = 5
# While mounts are prepared (a first persistent format wipes the whole volume for its integrity
# tags) the guest heartbeats at this interval so the Chutes validator's 90 s deadline holds.
PREPARE_HEARTBEAT_SECONDS = 30
HEARTBEAT_SECONDS = 30
# The Chutes validator's heartbeat deadline after registration, ready and every accepted heartbeat:
# 3 x its 30 s heartbeat interval, or the ``heartbeat_deadline_s`` its replies name, at most
# HEARTBEAT_DEADLINE_MAX_SECONDS. Past it the Chutes validator marks the VM lost and stops it, and
# the guest powers off.
HEARTBEAT_DEADLINE_SECONDS = 90
HEARTBEAT_DEADLINE_MAX_SECONDS = 900
# A heartbeat that fails for local resource exhaustion, or because the Chutes validator does not
# answer, is retried after 1, 2, 4, 8, 16, 30, 30 ... seconds until that deadline.
HEARTBEAT_RETRY_FIRST_SECONDS = 1
HEARTBEAT_RETRY_MAX_SECONDS = 30
# Local exhaustion an unauthenticated peer can cause by holding connections: the process's or the
# system's descriptors, socket buffers, kernel memory.
RESOURCE_ERRNOS = frozenset({errno.EMFILE, errno.ENFILE, errno.ENOBUFS, errno.ENOMEM})
# Each idle connection on the public listeners holds at most CONNECTION_MEMORY_BYTES
# (chutes_vm_guest.listener); the limit keeps them within 1/CONNECTION_MEMORY_SHARE of the VM's
# memory, so a peer meets the retried EMFILE before the OOM killer.
CONNECTION_MEMORY_BYTES = 96 * 1024
CONNECTION_MEMORY_SHARE = 8
DESCRIPTOR_LIMIT_FLOOR = 1024


def descriptor_limit(memory_bytes, hard):
    """The descriptor limit for a VM with ``memory_bytes`` of memory under the hard limit
    ``hard`` (the unit's ``LimitNOFILE``)."""
    budget = memory_bytes // CONNECTION_MEMORY_SHARE // CONNECTION_MEMORY_BYTES
    limit = max(DESCRIPTOR_LIMIT_FLOOR, budget)
    return limit if hard == resource.RLIM_INFINITY else min(hard, limit)


def limit_descriptors(meminfo="/proc/meminfo"):
    """Set this process's soft descriptor limit to ``descriptor_limit`` of the VM's memory
    (``MemTotal``); return it."""
    with open(meminfo, encoding="ascii") as lines:
        kib = next(
            int(line.split()[1]) for line in lines if line.startswith("MemTotal:")
        )
    _soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    limit = descriptor_limit(kib * 1024, hard)
    resource.setrlimit(resource.RLIMIT_NOFILE, (limit, hard))
    return limit


def is_resource_error(exc):
    """Whether ``exc`` is local resource exhaustion (``RESOURCE_ERRNOS``) rather than a verdict.

    Follows ``__cause__`` at any depth, and ``__context__`` only from a network error or an
    ``AttestationException``: httpcore re-raises ``ConnectError`` ``from None`` and the quote
    providers wrap without ``from``, so the EMFILE survives only as context there. An exception
    group counts only when every member does; ``ssl.SSLError`` never counts (its ``errno`` is
    OpenSSL's).
    """
    return _caused_by_exhaustion(exc, frozenset())


def _caused_by_exhaustion(exc, path):
    if exc is None or id(exc) in path:
        return False
    path = path | {id(exc)}
    if isinstance(exc, BaseExceptionGroup):
        return all(_caused_by_exhaustion(member, path) for member in exc.exceptions)
    network = isinstance(
        exc, (OSError, httpx.NetworkError, httpcore.NetworkError)
    ) and not isinstance(exc, ssl.SSLError)
    if network and isinstance(exc, OSError) and exc.errno in RESOURCE_ERRNOS:
        return True
    wraps_context = network or isinstance(exc, AttestationException)
    return _caused_by_exhaustion(exc.__cause__, path) or (
        wraps_context and _caused_by_exhaustion(exc.__context__, path)
    )


def is_validator_unavailable(exc):
    """Whether ``exc`` says the Chutes validator did not answer, rather than what it answered: no
    complete response (``httpx.TransportError``), a server error, or 429 (too many requests). Every
    other status is its answer."""
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code >= 500 or exc.response.status_code == 429
    return isinstance(exc, httpx.TransportError)


def heartbeat_deadline_seconds(reply):
    """The heartbeat deadline an accepted ready or heartbeat names, within the guest's own bounds."""
    seconds = reply.get("heartbeat_deadline_s")
    if type(seconds) is not int:
        return HEARTBEAT_DEADLINE_SECONDS
    return min(
        max(seconds, HEARTBEAT_DEADLINE_SECONDS), HEARTBEAT_DEADLINE_MAX_SECONDS
    )


class _MountsUnhealthy(Exception):
    """The steady-state mount check's negative verdict, raised out of the heartbeat retry
    so that the stop and the failure heartbeat that follow it are never retried."""


def require_initial_mount_namespace():
    """The privileged mount manager must publish mounts to later app/SSH units."""
    try:
        current = os.stat("/proc/self/ns/mnt")
        initial = os.stat("/proc/1/ns/mnt")
    except OSError:
        raise RuntimeError("VM mounts require the guest init mount namespace") from None
    if (current.st_dev, current.st_ino) != (initial.st_dev, initial.st_ino):
        raise RuntimeError("VM mounts require the guest init mount namespace")


def create_owner_store(root, placement):
    """Create the public SSH-key store with modes independent of the service umask."""
    if Path(placement).name != placement or placement in {".", ".."}:
        raise ValueError("invalid owner-store placement")
    root = Path(root)
    root.mkdir(mode=0o755, exist_ok=True)
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    root_fd = os.open(root, flags)
    try:
        os.fchmod(root_fd, 0o755)
        os.mkdir(placement, mode=0o755, dir_fd=root_fd)
        directory_fd = os.open(placement, flags, dir_fd=root_fd)
        try:
            os.fchmod(directory_fd, 0o755)
            key_fd = os.open(
                "authorized_keys",
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
                0o644,
                dir_fd=directory_fd,
            )
            try:
                os.fchmod(key_fd, 0o644)
            finally:
                os.close(key_fd)
        finally:
            os.close(directory_fd)
    finally:
        os.close(root_fd)


def require_application_sandbox(unit):
    properties = dict(
        line.split("=", 1) for line in unit.decode().splitlines() if "=" in line
    )
    if properties != {
        "User": "chutes-vm-app",
        "NoNewPrivileges": "yes",
        "CapabilityBoundingSet": "",
    }:
        raise RuntimeError(
            "VM application unit lacks measured credential/resource separation"
        )


def generate_identity(directory, server_id):
    root = Path(directory)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if (root / "identity.key").exists():
        raise RuntimeError("VM identity already exists in this boot")
    key = ec.generate_private_key(ec.SECP256R1())
    now = datetime.now(timezone.utc)
    subject = x509.Name(
        [x509.NameAttribute(NameOID.COMMON_NAME, "attestation-service")]
    )
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=1))
        .not_valid_after(now + timedelta(days=7))
        .add_extension(
            x509.SubjectAlternativeName(
                [x509.DNSName("attestation-service"), x509.DNSName(server_id)]
            ),
            False,
        )
        .sign(key, hashes.SHA256())
    )
    for name, value in (
        (
            "identity.key",
            key.private_bytes(
                serialization.Encoding.PEM,
                serialization.PrivateFormat.PKCS8,
                serialization.NoEncryption(),
            ),
        ),
        ("identity.crt", cert.public_bytes(serialization.Encoding.PEM)),
    ):
        fd = os.open(
            root / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600
        )
        with os.fdopen(fd, "wb") as out:
            out.write(value)
    return hashlib.sha256(
        key.public_key().public_bytes(
            serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo
        )
    ).hexdigest()


class KeyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mount_keys: dict[str, str] = Field(default_factory=dict, max_length=16)
    ssh_authorized_key: str | None = None


class VmService:
    def __init__(self, measured, verified):
        self.measured = measured
        self.verified = verified
        self.claims = verified["claims"]
        self.mounts = Mounts(verified["mounts"], private_service=self)
        self.lock = asyncio.Lock()
        self.keys_ready = asyncio.Event()
        self.stopping = False
        self.sealed = False
        self.started = time.monotonic()
        self.last_attested = time.monotonic()
        self.config = None
        self.registration = None
        # A lower bound on the validator's heartbeat deadline (monotonic); 0 until registration, so
        # nothing is retried before.
        self.heartbeat_deadline = 0.0

    async def register(self):
        from chutes_agent.config import AgentConfig
        from chutes_agent.registration import register_once

        c = self.claims
        if (
            not self.measured["managed_control_url"].startswith("https://")
            or not self.measured["api_ca_path"]
        ):
            raise RuntimeError("VM managed control requires measured pinned TLS")
        if is_gpu_owner(c):
            from chutes_vm_guest.gpu import prepare_devices

            if self.measured.get("gpu_enabled") is not True:
                raise RuntimeError("GPU owner integration is not measured")
            await asyncio.to_thread(prepare_devices, c)
            await command(["systemctl", "daemon-reload"])
        startup_status("service.identity")
        spki = generate_identity("/run/chutes-vm", c["server_id"])
        # Constructor inputs come only from the measured config and verified envelope.
        configuration = dict(
            CHUTES_API_URL=self.measured["managed_control_url"],
            CHUTES_MANAGED_CONTROL_URL=self.measured["managed_control_url"],
            CHUTES_API_CA=self.measured["api_ca_path"],
            TLS_CERT_PATH="/run/chutes-vm/identity.crt",
            TLS_KEY_PATH="/run/chutes-vm/identity.key",
            CHUTES_LAUNCH_RESERVATION=self.verified["launch_reservation"],
            CHUTES_RESERVATION_SHA256=self.verified["envelope"]["claims_sha256"],
            CHUTES_LAUNCH_NONCE=c["launch_nonce"],
            CHUTES_RELEASE_TARGET_SHA256=c["release_target_sha256"],
            CHUTES_BOOT_GENERATION=(
                c["host_boot_generation"] if is_gpu_owner(c) else c["boot_generation"]
            ),
            CHUTES_RUNNING_IMAGE_SHA256=c["image_sha256"],
            CHUTES_RUNNING_IMAGE_VERSION=c["image_version"],
            CHUTES_LAUNCH_PROFILE_ID=(
                c["measurement_name"] if is_gpu_owner(c) else c["profile_id"]
            ),
            CHUTES_TEE_ENDPOINTS=json.dumps(self.verified["endpoints"]),
            CHUTES_SEND_CLIENT_CERT_HEADER=False,
        )
        if is_gpu_owner(c):
            configuration.update(self.verified["gpu_environment"])
            configuration["CHUTES_GPU_RESERVATION_CLAIMS_B64"] = base64.b64encode(
                json.dumps(c, sort_keys=True, separators=(",", ":")).encode("ascii")
            ).decode("ascii")
        else:
            configuration["CHUTES_RESERVATION_ID"] = c["reservation_id"]
        self.config = AgentConfig(**configuration)
        startup_status("service.register")
        sent = time.monotonic()
        self.registration = await register_once(self.config, None, c["server_id"])
        self.heartbeat_deadline = sent + HEARTBEAT_DEADLINE_SECONDS
        startup_status("service.registered")
        from chutes_guest_common.wg_peer_state import PeerState

        state = PeerState("/run/chutes-wg/peers.json")

        def stamp():
            with state.lock():
                saved = state.load()
                if (
                    saved["placed_config_id"] is not None
                    or not saved["interface_ready"]
                ):
                    raise RuntimeError(
                        "VM WireGuard state is unavailable or already placed"
                    )
                saved.update(
                    placed_at=int(time.time()),
                    placed_config_id=placement_id(c),
                    placed_generation=c["vm_launch_generation"],
                    ssh_enabled=self.measured["ssh_enabled"],
                    placement_binding=placement_binding(c, spki),
                )
                state.save(saved)
                create_owner_store("/run/chutes-owner", placement_id(c))

        await asyncio.to_thread(stamp)
        if self.measured["ssh_enabled"]:
            await asyncio.to_thread(self.prepare_ssh)
        return spki

    def prepare_ssh(self):
        placement = placement_id(self.claims)
        root = Path("/run/chutes-jobssh") / placement
        root.mkdir(parents=True, mode=0o755, exist_ok=False)
        key = ed25519.Ed25519PrivateKey.generate()
        private = root / "ssh_host_ed25519_key"
        private.write_bytes(
            key.private_bytes(
                serialization.Encoding.PEM,
                serialization.PrivateFormat.OpenSSH,
                serialization.NoEncryption(),
            )
        )
        private.chmod(0o600)
        (root / "ssh_host_ed25519_key.pub").write_bytes(
            key.public_key().public_bytes(
                serialization.Encoding.OpenSSH, serialization.PublicFormat.OpenSSH
            )
            + b"\n"
        )
        config = "\n".join(
            [
                "Port 2202",
                "ListenAddress 10.66.0.1",
                "HostKey " + str(private),
                "AuthorizedKeysFile /run/chutes-owner/"
                + placement
                + "/authorized_keys",
                "StrictModes yes",
                "AllowUsers chutes-vm-app",
                "PermitRootLogin no",
                "PasswordAuthentication no",
                "KbdInteractiveAuthentication no",
                "UsePAM no",
                "AuthenticationMethods publickey",
                "DisableForwarding yes",
                "PermitTunnel no",
                "PermitUserEnvironment no",
                "PidFile /run/chutes-vm/sshd.pid",
                "Subsystem sftp internal-sftp",
                "",
            ]
        )
        Path("/run/chutes-vm/sshd_config").write_text(config)

    def provisioning_app(self):
        from chutes_provision.config import ProvisionConfig
        from chutes_provision.service import ProvisionRequest, _bearer, build_app
        from chutes_provision.token import TokenError, verify_provision_token

        key = read_regular(self.measured["provision_public_key_path"], 16384).decode()
        config = ProvisionConfig(
            CHUTES_SERVER_ID=self.claims["server_id"],
            PROVISION_WORKLOAD_ONLY=True,
            TLS_CERT_PATH="/run/chutes-vm/identity.crt",
            TLS_KEY_PATH="/run/chutes-vm/identity.key",
            # The VM policy (chutes_vm_guest.policy) accepts every overlay packet and has no
            # ssh_only_peers set: this guest has no SSH-only gateway peer.
            PROVISION_GATEWAY_PEER=False,
        )
        # build_app already bounds every request body (asgi_limits.RequestBodyLimit).
        app = build_app(config, key)
        prior = next(route for route in app.routes if route.path == "/provision")
        app.routes.remove(prior)

        @app.post("/provision")
        async def provision(body: KeyRequest, authorization: str = Header(default="")):
            # Refuse a tokenless request before it waits on the service lock, which activate()
            # holds through a long first format; the endpoint repeats the check and consumes the
            # jti.
            try:
                verify_provision_token(
                    _bearer(authorization),
                    key,
                    self.claims["server_id"],
                    consume=False,
                )
            except TokenError as exc:
                raise HTTPException(401, str(exc)) from None
            async with self.lock:
                if self.stopping or self.sealed and body.mount_keys:
                    raise HTTPException(409, "VM provisioning window is closed")
                if body.mount_keys:
                    # Validate into a temporary memory owner before consuming an authorization token.
                    candidate = Mounts(self.verified["mounts"])
                    try:
                        candidate.accept_keys(body.mount_keys)
                    except ValueError as exc:
                        raise HTTPException(400, str(exc)) from exc
                try:
                    result = await (
                        app.state.provision_vm_keys
                        if body.mount_keys
                        else prior.endpoint
                    )(
                        ProvisionRequest(ssh_authorized_key=body.ssh_authorized_key),
                        authorization,
                    )
                except BaseException:
                    if body.mount_keys:
                        for value in candidate.keys.values():
                            value[:] = b"\0" * len(value)
                    raise
                if body.mount_keys:
                    if self.mounts.keys:
                        for value in candidate.keys.values():
                            value[:] = b"\0" * len(value)
                        raise HTTPException(
                            409, "VM mount keys are already provisioned"
                        )
                    self.mounts.keys = candidate.keys
                    self.keys_ready.set()
                return {**result, "mount_keys_accepted": bool(body.mount_keys)}

        return app

    def attestation_app(self):
        app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
        admission = asyncio.Semaphore(2)

        async def require_owner(authorization):
            """Only the current placement owner's provisioning token reads the owner routes. It
            runs before the stopping state and any nonce verdict, so a tokenless caller learns
            neither."""

            from chutes_agent.owner_evidence import (
                OWNER_TOKEN_REFUSED,
                OwnerEvidenceUnauthorized,
                require_owner_token,
            )

            try:
                await asyncio.to_thread(
                    require_owner_token,
                    authorization,
                    server_id=self.claims["server_id"],
                    cert_path="/run/chutes-vm/identity.crt",
                    validator_pubkey_path=self.measured["provision_public_key_path"],
                )
            except OwnerEvidenceUnauthorized:
                raise HTTPException(
                    401, OWNER_TOKEN_REFUSED, headers={"WWW-Authenticate": "Bearer"}
                ) from None
            except (RuntimeError, OSError) as exc:
                raise HTTPException(409, "VM owner authority is unavailable") from exc

        @app.get("/vm/identity")
        async def identity(authorization: str = Header(default="")):
            await require_owner(authorization)
            if self.stopping:
                raise HTTPException(409, "VM generation is stopping")
            c = self.claims
            return {
                "schema": "chutes.vm-owner-intent.v1",
                **(
                    {"compute_type": "gpu", "gpu_workload_lease_id": c["lease_id"]}
                    if is_gpu_owner(c)
                    else {}
                ),
                "vm_id": c["vm_workload_id"],
                "artifact_id": c["vm_artifact_id"],
                "owner_user_id": c["workload_owner_user_id"],
                "launch_generation": c["vm_launch_generation"],
                "mount_declarations_sha256": c["mount_declarations_sha256"],
                "allowed_custody_policy_ids": c["allowed_custody_policy_ids"],
                "mount_declarations": self.verified["mounts"],
                "signed_claims": self.verified["envelope"],
            }

        if is_gpu_owner(self.claims):

            @app.get("/gpu/owner-evidence")
            async def gpu_owner_evidence(
                nonce: str, authorization: str = Header(default="")
            ):
                await require_owner(authorization)
                if self.stopping:
                    raise HTTPException(409, "VM generation is stopping")
                from chutes_agent.owner_evidence import (
                    OWNER_TOKEN_REFUSED,
                    OwnerEvidenceUnauthorized,
                    owner_evidence,
                )

                try:
                    return await owner_evidence(
                        nonce,
                        authorization=authorization,
                        cert_path="/run/chutes-vm/identity.crt",
                        validator_pubkey_path=self.measured[
                            "provision_public_key_path"
                        ],
                    )
                except OwnerEvidenceUnauthorized:
                    raise HTTPException(
                        401,
                        OWNER_TOKEN_REFUSED,
                        headers={"WWW-Authenticate": "Bearer"},
                    ) from None
                except ValueError as exc:
                    raise HTTPException(400, "invalid GPU evidence nonce") from exc
                except RuntimeError as exc:
                    raise HTTPException(409, "GPU owner evidence unavailable") from exc

        @app.get("/tdx/quote")
        @app.get("/snp/report")
        async def quote(nonce: str):
            if len(nonce) != 64 or any(c not in "0123456789abcdef" for c in nonce):
                raise HTTPException(400, "canonical 32-byte nonce required")
            if admission.locked():
                raise HTTPException(429, "attestation busy")
            from chutes_guest_common.report_data_tags import PUBLIC_QUOTE_TAG

            from chutes_guest_services.providers.base import get_quote_provider

            # Network-reachable on the owner listener: report_data[0:32] is
            # sha256(public-quote tag || nonce), never the caller's raw bytes.
            async with admission:
                value = await get_quote_provider(tee_type(self.claims)).get_quote(
                    nonce, cert_path="/run/chutes-vm/identity.crt", tag=PUBLIC_QUOTE_TAG
                )
            return base64.b64encode(value).decode()

        return app

    async def api(self, path, body):
        context = ssl.create_default_context(cafile=self.measured["api_ca_path"])
        context.load_cert_chain(
            "/run/chutes-vm/identity.crt", "/run/chutes-vm/identity.key"
        )
        async with httpx.AsyncClient(
            base_url=self.measured["managed_control_url"],
            verify=context,
            timeout=30,
            follow_redirects=False,
        ) as client:
            result = await client.post(path, json=body)
            result.raise_for_status()
            return result.json()

    async def heartbeat(self, payload):
        """One attested heartbeat. Its reply's ``desired_state`` is the validator's verdict; an
        accepted heartbeat moves the validator's heartbeat deadline, so the guest's bound moves with
        it (counted from before the request, so it never passes the validator's)."""
        sent = time.monotonic()
        reply = await self.api(
            f'/vm/guest/{self.claims["vm_workload_id"]}/heartbeat', payload
        )
        self.heartbeat_deadline = sent + heartbeat_deadline_seconds(reply)
        return reply

    async def retry_until_deadline(self, attempt):
        """Run ``attempt`` and retry it with backoff while it fails only for local resource
        exhaustion (``is_resource_error``) or an unanswering validator
        (``is_validator_unavailable``), until the guest's bound on the validator's heartbeat
        deadline.

        No retry starts or returns after the deadline; the last such error is then raised. Any
        other failure is raised at once, so the service ends and its unit powers the VM off. The
        validator's own deadline stays the authority.
        """
        delay = HEARTBEAT_RETRY_FIRST_SECONDS
        bound = None
        while True:
            try:
                async with bound or nullcontext():
                    return await attempt()
            except Exception as exc:
                if bound is not None and bound.expired():
                    break
                if not (is_resource_error(exc) or is_validator_unavailable(exc)):
                    raise
                error = exc
            remaining = self.heartbeat_deadline - time.monotonic()
            if remaining > 0:
                await asyncio.sleep(min(delay, remaining))
                delay = min(2 * delay, HEARTBEAT_RETRY_MAX_SECONDS)
                remaining = self.heartbeat_deadline - time.monotonic()
            if remaining <= 0:
                break
            bound = asyncio.timeout(remaining)
        raise error

    async def refresh_attestation(self):
        if time.monotonic() - self.last_attested < 300:
            return
        from chutes_agent.registration import runtime_reattest_once

        self.registration.update(
            await runtime_reattest_once(self.config, self.claims["server_id"])
        )
        self.last_attested = time.monotonic()

    async def report_failure(self, mount_failure=None):
        # Never forward an exception, mount path, key or application output to the validator; a
        # typed mount refusal adds only its fixed code.
        payload = {
            "launch_generation": self.claims["vm_launch_generation"],
            "uptime_s": max(0, int(time.monotonic() - self.started)),
            "mounts_ok": False,
            "app_unit_state": "failed",
        }
        if mount_failure is not None:
            if mount_failure not in MountRefusal.REASONS:
                raise ValueError("unknown mount failure code")
            payload["mount_failure"] = mount_failure
        try:
            async with asyncio.timeout(FAILURE_REPORT_TIMEOUT_SECONDS):
                await self.api(
                    f'/vm/guest/{self.claims["vm_workload_id"]}/heartbeat', payload
                )
        except Exception:
            # Unavailable or withdrawn authority cannot delay local teardown.
            return

    async def require_active_service(self, name):
        unit = {"app": "chutes-vm-app.service", "ssh": "chutes-vm-ssh.service"}[name]
        try:
            state = await command(
                ["systemctl", "show", unit, "--property=ActiveState", "--value"]
            )
            if state.strip() != b"active":
                raise RuntimeError("required VM service is not active")
        except Exception:
            startup_status(f"service.{name}.failed")
            raise

    async def start_service(self, name):
        unit = {"app": "chutes-vm-app.service", "ssh": "chutes-vm-ssh.service"}[name]
        startup_status(f"service.{name}.start")
        try:
            await command(["systemctl", "start", unit])
        except Exception:
            startup_status(f"service.{name}.failed")
            raise
        await self.require_active_service(name)
        startup_status(f"service.{name}.ready")

    async def volume_state(self):
        """The validator's floor per persistent mount (attested ``/volume-state`` call).

        A failed call is the typed refusal ``volume_state_unavailable``, the same as a missing
        entry; the exception text never leaves the guest.
        """
        if not any(m["kind"] == "persistent" for m in self.verified["mounts"]):
            return None
        try:
            reply = await self.api(
                f'/vm/guest/{self.claims["vm_workload_id"]}/volume-state',
                {"launch_generation": self.claims["vm_launch_generation"]},
            )
        except Exception as exc:
            raise MountRefusal("volume_state_unavailable") from exc
        volumes = reply.get("volumes") if isinstance(reply, dict) else None
        return volumes if isinstance(volumes, dict) else {}

    async def prepare_mounts(self, volume_state):
        """Run ``mounts.prepare`` while heartbeating so a long first format keeps the lease.

        The loop waits on the prepare task itself and heartbeats (``activating``) only when a
        wait times out. A withdrawn placement or a failed heartbeat is recorded and raised only
        after prepare returns: a running format is never interrupted.
        """
        task = asyncio.create_task(self.mounts.prepare(volume_state))
        withdrawn = False
        failure = None
        try:
            while True:
                done, _pending = await asyncio.wait(
                    {task}, timeout=PREPARE_HEARTBEAT_SECONDS
                )
                if done:
                    break
                try:
                    reply = await self.retry_until_deadline(
                        lambda: self.attested_heartbeat("activating")
                    )
                    if reply.get("desired_state") != "running":
                        withdrawn = True
                except Exception as exc:
                    failure = failure or exc
        finally:
            if not task.done():
                task.cancel()
        results = task.result()
        if withdrawn:
            raise RuntimeError("VM placement withdrawn while mounts were prepared")
        if failure is not None:
            raise failure
        return results

    async def activate(self):
        from chutes_vm_guest.mounts import command

        if any(
            m["kind"] == "persistent" and m["required"] for m in self.verified["mounts"]
        ):
            deadline = time.monotonic() + min(
                self.measured.get("mount_key_timeout_seconds", 1800), 1800
            )
            while not self.keys_ready.is_set():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError("VM mount-key admission timed out")
                try:
                    await asyncio.wait_for(
                        self.keys_ready.wait(), timeout=min(30, remaining)
                    )
                except asyncio.TimeoutError:
                    result = await self.retry_until_deadline(
                        lambda: self.attested_heartbeat("inactive")
                    )
                    if result.get("desired_state") != "running":
                        raise RuntimeError(
                            "VM placement withdrawn while waiting for owner keys"
                        )
        async with self.lock:
            results = await self.prepare_mounts(await self.volume_state())
            unit = await command(
                [
                    "systemctl",
                    "show",
                    "chutes-vm-app.service",
                    "--property=User,NoNewPrivileges,CapabilityBoundingSet",
                ]
            )
            require_application_sandbox(unit)
            await install_policy(self.claims["allow_external_egress"], sealed=True)
            self.sealed = True
            sent = time.monotonic()
            reply = await self.api(
                f'/vm/guest/{self.claims["vm_workload_id"]}/ready',
                {
                    "launch_generation": self.claims["vm_launch_generation"],
                    "mounts": results,
                    "guest_integration_version": INTEGRATION_VERSION,
                },
            )
            if reply.get("desired_state") != "running":
                raise RuntimeError("VM launch was withdrawn")
            # An accepted ready sets the validator's heartbeat deadline as a heartbeat does.
            self.heartbeat_deadline = sent + heartbeat_deadline_seconds(reply)
            await self.start_service("app")
            if self.measured["ssh_enabled"]:
                await self.start_service("ssh")
        while not self.stopping:
            await asyncio.sleep(HEARTBEAT_SECONDS)
            try:
                reply = await self.retry_until_deadline(self.running_heartbeat)
            except _MountsUnhealthy:
                reply = await self.unhealthy_mounts_heartbeat()
            if reply.get("desired_state") != "running":
                break

    async def attested_heartbeat(self, app_unit_state):
        """The startup heartbeat (keys awaited: ``inactive``; mounts being prepared:
        ``activating``), after the due re-attestation."""
        await self.refresh_attestation()
        return await self.heartbeat(
            {
                "launch_generation": self.claims["vm_launch_generation"],
                "uptime_s": int(time.monotonic() - self.started),
                "mounts_ok": True,
                "app_unit_state": app_unit_state,
            }
        )

    async def running_heartbeat(self):
        """The steady-state heartbeat: the due re-attestation, the services and mounts checks,
        then the heartbeat reporting them; a retry repeats all of it. A failed mount check raises
        ``_MountsUnhealthy``, which is never retried (``unhealthy_mounts_heartbeat`` follows)."""
        await self.refresh_attestation()
        await self.require_active_service("app")
        if self.measured["ssh_enabled"]:
            await self.require_active_service("ssh")
        if not await self.mounts.healthy():
            raise _MountsUnhealthy
        return await self.heartbeat(
            {
                "launch_generation": self.claims["vm_launch_generation"],
                "uptime_s": int(time.monotonic() - self.started),
                "mounts_ok": True,
                "app_unit_state": "active",
            }
        )

    async def unhealthy_mounts_heartbeat(self):
        """After a failed mount check (never retried): stop the application,
        then report the failure in the heartbeat. An error in either ends the service.
        """
        await command(["systemctl", "stop", "chutes-vm-app.service"])
        return await self.heartbeat(
            {
                "launch_generation": self.claims["vm_launch_generation"],
                "uptime_s": int(time.monotonic() - self.started),
                "mounts_ok": False,
                "app_unit_state": "failed",
            }
        )

    async def stop(self):
        async with self.lock:
            self.stopping = True
            if self.measured["ssh_enabled"]:
                await command(["systemctl", "stop", "chutes-vm-ssh.service"])
            await command(["systemctl", "stop", "chutes-vm-app.service"])
            await self.mounts.stop()
            # Retain the placement fence until the VM is gone; never publish an idle guest.
            from chutes_guest_common.wg_peer_state import PeerState

            peer = PeerState("/run/chutes-wg/peers.json")

            def fence():
                with peer.lock():
                    state = peer.load()
                    state["interface_ready"] = False
                    peer.save(state)

            await asyncio.to_thread(fence)


async def run():
    startup_status("service.start")
    require_initial_mount_namespace()
    measured = json.loads(read_regular("/etc/chutes-vm/config.json", 65536))
    verified = json.loads(read_regular("/run/chutes-vm/verified.json", 262144))
    service = VmService(measured, verified)

    def server(app, port):
        # No limit_concurrency: a cap would let request-less connections lock the owner out;
        # chutes_vm_guest.listener bounds every wait instead.
        return uvicorn.Server(
            uvicorn.Config(
                app,
                host="0.0.0.0",
                port=port,
                ssl_certfile="/run/chutes-vm/identity.crt",
                ssl_keyfile="/run/chutes-vm/identity.key",
                log_level="warning",
                **config_options(),
            )
        )

    servers = []
    tasks = []
    try:
        startup_status("service.policy")
        await install_policy(False, sealed=False)
        await service.register()
        servers = [
            server(service.attestation_app(), 8443),
            server(service.provisioning_app(), 8444),
        ]
        tasks = [asyncio.create_task(s.serve()) for s in servers]
        await service.activate()
    except Exception as exc:
        if service.registration is not None:
            if isinstance(exc, MountRefusal):
                await service.report_failure(exc.reason)
            else:
                await service.report_failure()
        raise
    finally:
        try:
            for s in servers:
                s.should_exit = True
            await asyncio.gather(*tasks, return_exceptions=True)
        finally:
            try:
                await service.stop()
            finally:
                await command(["systemctl", "--no-block", "poweroff"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["boot-gate", "serve"])
    args = parser.parse_args()
    try:
        if args.mode == "boot-gate":
            run_boot_gate()
        else:
            limit_descriptors()
            asyncio.run(run(), loop_factory=ListenerEventLoop)
    except Exception:
        startup_status("startup.failed")
        raise SystemExit(79 if args.mode == "boot-gate" else 80)


if __name__ == "__main__":
    main()
