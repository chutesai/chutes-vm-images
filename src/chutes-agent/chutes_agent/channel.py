"""Persistent, agent-initiated control channel to the Chutes validator.

The agent dials the validator socket (outbound, so it works behind NAT), answers its challenge
with a signature by the attested key (``model_a_challenge`` on Model A, ``td_challenge`` on Model
B), sends heartbeats and dispatches pushed commands to a handler. Every signed authentication
carries the measured socket origin and, on ``wss://``, the SPKI sha256 of the TLS peer leaf, so a
TLS-terminating relay cannot reuse the signature for its own terminator.
"""

import asyncio
import base64
import hashlib
import json
import os
import ssl
import time
from collections import OrderedDict
from typing import Awaitable, Callable, Optional
from urllib.parse import urlsplit

import aiohttp
import socketio
from chutes_agent.config import AgentConfig
from loguru import logger
from substrateinterface import Keypair

HEARTBEAT_INTERVAL_SECONDS = 30

# The td socket authentication document version that carries the
# channel binding fields.
TD_SOCKET_AUTHENTICATION_SCHEMA = "chutes.td-socket-authentication"
TD_SOCKET_AUTHENTICATION_VERSION = 2
AGENT_AUTHENTICATE_V2_SUFFIX = "sockets-attest"
_DEFAULT_PORTS = {"wss": 443, "ws": 80}


def normalize_socket_origin(url: str) -> str:
    """The measured socket origin as the channel binding spells it: ``wss://host`` or ``wss://host:port``.

    Lower-case host, the scheme's default port removed, no path/query/fragment/userinfo; the
    scheme is never mapped (the validator applies the same grammar).
    """
    parts = urlsplit(url.strip())
    scheme = parts.scheme.lower()
    if scheme not in _DEFAULT_PORTS:
        raise ValueError("socket origin must use the ws or wss scheme")
    if (
        parts.username is not None
        or parts.password is not None
        or parts.path
        or parts.query
        or parts.fragment
    ):
        raise ValueError(
            "socket origin must be a bare origin (no path, query, fragment or userinfo)"
        )
    host = parts.hostname
    if not host:
        raise ValueError("socket origin must name a host")
    port = parts.port
    if port is None or port == _DEFAULT_PORTS[scheme]:
        return f"{scheme}://{host}"
    return f"{scheme}://{host}:{port}"


def spki_sha256_from_cert_der(certificate_der: bytes) -> str:
    """Lower-case hex sha256 of the DER SubjectPublicKeyInfo of an X.509 certificate (the
    construction of ``chutes_guest_services.providers.base.compute_cert_pubkey_hash``, on DER)."""
    from cryptography import x509
    from cryptography.hazmat.primitives import serialization

    certificate = x509.load_der_x509_certificate(certificate_der)
    spki = certificate.public_key().public_bytes(
        serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo
    )
    return hashlib.sha256(spki).hexdigest()


def canonical_signing_bytes(document: dict) -> bytes:
    """The one canonical-JSON grammar of every signed socket document (v1 and v2 alike)."""
    return json.dumps(
        document,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")


def td_authentication_signing_bytes(document: dict) -> bytes:
    """Signing bytes of a td socket authentication document: every field except ``signature``."""
    return canonical_signing_bytes(
        {key: value for key, value in document.items() if key != "signature"}
    )


def model_a_signing_bytes(challenge: dict, binding: dict) -> bytes:
    """Model A signs ``canonical({**challenge, "binding": binding})``."""
    return canonical_signing_bytes({**challenge, "binding": binding})


def agent_authenticate_v2_message(
    server_id: str,
    nonce: str,
    session_id: str,
    socket_origin: str,
    server_cert_spki_sha256: Optional[str],
) -> str:
    """The text the hotkey branch's ``X-Chutes-Attest-Signature-V2`` header signs."""
    return (
        f"v2:{server_id}:{nonce}:{session_id}:{socket_origin}:"
        f"{server_cert_spki_sha256 or ''}:{AGENT_AUTHENTICATE_V2_SUFFIX}"
    )


# A command handler takes (command, data) and returns {"status": str, "detail": str}.
CommandHandler = Callable[[str, dict], Awaitable[dict]]
# A status provider returns extra fields for the heartbeat payload (e.g. the running workload
# inventory the validator reconciles against).
StatusProvider = Callable[[], Awaitable[dict]]


# Completed-command acks retained for redelivery replay (bounded, oldest evicted).
COMPLETED_ACK_CACHE_SIZE = 64


def command_payload_digest(command: str, data: object) -> str:
    """Content identity of one delivered command (name + payload), independent of its id."""

    canonical = json.dumps(
        {"command": command, "data": data},
        sort_keys=True,
        separators=(",", ":"),
        default=repr,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class AgentChannel:
    def __init__(
        self,
        config: AgentConfig,
        keypair: Optional[Keypair],
        server_id: str,
        socket_url: str,
        command_handler: Optional[CommandHandler] = None,
        status_provider: Optional[StatusProvider] = None,
        registration_identity: Optional[dict] = None,
    ):
        self.config = config
        self.keypair = keypair
        self.server_id = server_id
        self.socket_url = socket_url
        self.command_handler = command_handler
        self.status_provider = status_provider
        self.registration_identity = registration_identity or {}
        # Pin the validator to the measured CA; without one (plaintext dev validator) the system store
        # applies. Verification is never disabled.
        if config.ca_path:
            ssl_ctx = ssl.create_default_context(cafile=config.ca_path)
            # Python 3.13 sets VERIFY_X509_STRICT, which rejects the pinned CA for lacking keyUsage; chain
            # and hostname checks stay.
            ssl_ctx.verify_flags &= ~ssl.VERIFY_X509_STRICT
            self.sio = socketio.AsyncClient(
                reconnection=True,
                reconnection_attempts=0,
                http_session=aiohttp.ClientSession(
                    connector=aiohttp.TCPConnector(ssl=ssl_ctx)
                ),
            )
        else:
            self.sio = socketio.AsyncClient(
                reconnection=True, reconnection_attempts=0, ssl_verify=True
            )
        self._authenticated = asyncio.Event()
        # The validator redelivers a command until it records an ack: each (command_id, payload digest)
        # runs once, copies in flight are dropped and later copies replay the recorded ack.
        self._inflight_commands: dict[str, str] = {}
        self._completed_acks: OrderedDict[str, tuple[str, dict]] = OrderedDict()
        self._register_handlers()

    def _attested_signature(self, message: str) -> Optional[str]:
        """Sign ``message`` with the attested key committed in the registration quote (RSA PKCS#1
        v1.5 or ECDSA, SHA-256); None when no key is at ``key_path`` or signing fails.
        """
        key_path = getattr(self.config, "key_path", None)
        if not key_path or not os.path.exists(key_path):
            return None
        try:
            from cryptography.hazmat.primitives import hashes, serialization
            from cryptography.hazmat.primitives.asymmetric import ec, padding, rsa

            with open(key_path, "rb") as fh:
                priv = serialization.load_pem_private_key(fh.read(), password=None)
            data = message.encode()
            if isinstance(priv, ec.EllipticCurvePrivateKey):
                sig = priv.sign(data, ec.ECDSA(hashes.SHA256()))
            elif isinstance(priv, rsa.RSAPrivateKey):
                sig = priv.sign(data, padding.PKCS1v15(), hashes.SHA256())
            else:
                raise TypeError("attested socket key must be RSA or EC")
            return sig.hex()
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"could not produce attested socket signature: {exc}")
            return None

    def _attested_signature_b64(self, message: bytes) -> str:
        key_path = getattr(self.config, "key_path", None)
        if not key_path or not os.path.exists(key_path):
            raise RuntimeError("attested serving key is unavailable")
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import ec, padding, rsa

        with open(key_path, "rb") as handle:
            private_key = serialization.load_pem_private_key(
                handle.read(), password=None
            )
        if isinstance(private_key, rsa.RSAPrivateKey):
            signature = private_key.sign(message, padding.PKCS1v15(), hashes.SHA256())
        elif isinstance(private_key, ec.EllipticCurvePrivateKey):
            signature = private_key.sign(message, ec.ECDSA(hashes.SHA256()))
        else:
            raise RuntimeError("unsupported attested serving key type")
        return base64.b64encode(signature).decode("ascii")

    def _socket_origin(self) -> str:
        """The measured origin this channel dials, normalised to the channel binding's grammar."""
        return normalize_socket_origin(self.socket_url)

    def _peer_spki_sha256(self) -> Optional[str]:
        """SPKI sha256 of the TLS peer leaf on the live websocket transport, or None when the
        transport exposes no TLS object (plaintext ``ws://``, or not connected).

        ``run()`` uses the websocket transport only, so ``sio.eio.ws`` is the live aiohttp websocket.
        """
        transport = getattr(getattr(self.sio, "eio", None), "ws", None)
        if transport is None:
            return None
        try:
            ssl_object = transport.get_extra_info("ssl_object")
        except Exception as exc:  # noqa: BLE001 - treated as "no TLS object"
            logger.warning(f"socket transport exposes no TLS object: {exc}")
            return None
        if ssl_object is None:
            return None
        certificate_der = ssl_object.getpeercert(binary_form=True)
        if not certificate_der:
            return None
        return spki_sha256_from_cert_der(certificate_der)

    def _channel_binding(self) -> Optional[dict]:
        """The channel binding ``{socket_origin, server_cert_spki_sha256?}`` for the live connection.

        Returns None (the caller disconnects without signing) when the origin is ``wss://`` and
        the peer certificate is unavailable: the agent never signs a TLS session it cannot bind.
        """
        try:
            socket_origin = self._socket_origin()
        except ValueError as exc:
            logger.error(f"measured socket origin is not a bare origin: {exc}")
            return None
        spki = self._peer_spki_sha256()
        if socket_origin.startswith("wss://"):
            if spki is None:
                logger.error(
                    "refusing to authenticate: the TLS peer certificate of the validator socket "
                    "is unavailable, so the channel cannot be bound"
                )
                return None
            return {"socket_origin": socket_origin, "server_cert_spki_sha256": spki}
        return {"socket_origin": socket_origin}

    @staticmethod
    def _now_iso() -> str:
        from datetime import datetime, timezone

        return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

    def _auth_headers(self) -> dict:
        if self.keypair is None:
            raise RuntimeError("miner auth headers are unavailable in seedless Model B")
        nonce = str(int(time.time()))
        hotkey = self.keypair.ss58_address
        signature = self.keypair.sign(f"{hotkey}:{nonce}:sockets".encode()).hex()
        headers = {
            "X-Chutes-Hotkey": hotkey,
            "X-Chutes-Nonce": nonce,
            "X-Chutes-Signature": signature,
            "X-Chutes-Server-Id": self.server_id,
        }
        # Also prove possession of the attested key, binding the channel to the guest and not only to
        # the hotkey the miner's host also holds.
        attest_sig = self._attested_signature(
            f"{self.server_id}:{nonce}:sockets-attest"
        )
        if attest_sig:
            headers["X-Chutes-Attest-Signature"] = attest_sig
            # The sid-bound v2 proof over the measured origin and the peer SPKI, which
            # the validator verifies against the handler's own sid and its configured origins/SPKIs.
            binding = self._channel_binding()
            if binding is None:
                raise RuntimeError("socket channel binding is unavailable")
            session_id = self.sio.get_sid()
            if not session_id:
                raise RuntimeError("socket session id is unavailable")
            headers["X-Chutes-Socket-Origin"] = binding["socket_origin"]
            spki = binding.get("server_cert_spki_sha256")
            if spki is not None:
                headers["X-Chutes-Socket-Server-Spki"] = spki
            attest_sig_v2 = self._attested_signature(
                agent_authenticate_v2_message(
                    self.server_id, nonce, session_id, binding["socket_origin"], spki
                )
            )
            if not attest_sig_v2:
                raise RuntimeError("attested v2 socket signature is unavailable")
            headers["X-Chutes-Attest-Signature-V2"] = attest_sig_v2
        return headers

    def _register_handlers(self) -> None:
        @self.sio.event
        async def connect():
            logger.success(
                f"Connected to validator socket {self.socket_url}; authenticating"
            )
            if self.keypair is None:
                await self.sio.emit("model_a_challenge" if self.config.model_a_enrolled else "td_challenge", {"server_id": self.server_id})
            else:
                try:
                    headers = self._auth_headers()
                except RuntimeError as exc:
                    logger.error(f"cannot authenticate the control channel: {exc}")
                    await self.sio.disconnect()
                    return
                await self.sio.emit("agent_authenticate", headers)

        @self.sio.on("model_a_challenge")
        async def receive_model_a_challenge(data):
            from chutes_guest_services.providers.base import compute_cert_pubkey_hash
            if (not self.config.model_a_enrolled or not isinstance(data, dict)
                    or set(data) != {"schema", "session_id", "server_id", "enrollment_generation", "attested_spki_sha256", "challenge", "expires_at"}
                    or data.get("schema") != "chutes.model-a-socket.v1"
                    or data.get("server_id") != self.server_id
                    or data.get("enrollment_generation") != self.config.enrollment_generation
                    or data.get("attested_spki_sha256") != compute_cert_pubkey_hash(self.config.cert_path)):
                await self.sio.disconnect()
                return
            # The binding is signed together with the challenge, nested under "binding"; the
            # challenge document keeps its exact key set.
            binding = self._channel_binding()
            if binding is None:
                await self.sio.disconnect()
                return
            signed = self._attested_signature_b64(model_a_signing_bytes(data, binding))
            if signed is None:
                await self.sio.disconnect()
                return
            await self.sio.emit(
                "model_a_authenticate",
                {"challenge": data, "binding": binding, "signature": signed},
            )

        @self.sio.on("td_challenge")
        async def receive_td_challenge(data):
            if self.keypair is not None:
                await self.sio.disconnect()
                return
            from chutes_guest_services.providers.base import compute_cert_pubkey_hash

            required = {
                "schema",
                "version",
                "challenge_id",
                "session_id",
                "server_id",
                "attested_spki_sha256",
                "challenge",
                "expires_at",
            }
            # V1 lineage: the challenge binds the launch reservation and the allocation-group generation.
            legacy_gpu_fields = {
                "gpu_launch_reservation_id",
                "gpu_claims_sha256",
                "gpu_allocation_group_id",
                "gpu_allocation_group_generation",
                "gpu_process_incarnation",
            }
            # Lease lineage: the challenge binds gpu_lease_id and gpu_lease_generation instead.
            lease_gpu_fields = {
                "gpu_lease_id",
                "gpu_lease_generation",
                "gpu_claims_sha256",
                "gpu_process_incarnation",
            }
            reservation_fields = (
                {"launch_reservation_id"} | legacy_gpu_fields | lease_gpu_fields
            )
            expected_gpu = self.registration_identity.get("reservation_id")
            expected_lease = self.registration_identity.get("lease_id")
            if expected_gpu and expected_lease:
                # Cross-lineage registration state never exists; refuse to
                # bind a challenge to an ambiguous identity.
                logger.error(
                    "Registration identity carries both reservation and lease lineage"
                )
                await self.sio.disconnect()
                return
            if expected_gpu:
                required |= legacy_gpu_fields
            elif expected_lease:
                required |= lease_gpu_fields
            else:
                required.add("launch_reservation_id")
            expected_spki = compute_cert_pubkey_hash(self.config.cert_path)
            if (
                not isinstance(data, dict)
                or set(data) != required
                or data.get("schema") != "chutes.td-socket-challenge"
                or data.get("version") != 1
                or data.get("server_id") != self.server_id
                or data.get("attested_spki_sha256") != expected_spki
                or (
                    expected_gpu
                    and (
                        data.get("gpu_launch_reservation_id") != expected_gpu
                        or data.get("gpu_claims_sha256")
                        != self.registration_identity.get("claims_sha256")
                        or data.get("gpu_allocation_group_id")
                        != self.registration_identity.get("allocation_group_id")
                        or data.get("gpu_allocation_group_generation")
                        != self.registration_identity.get("allocation_group_generation")
                        or data.get("gpu_process_incarnation")
                        != self.registration_identity.get("process_incarnation")
                    )
                )
                or (
                    expected_lease
                    and (
                        data.get("gpu_lease_id") != expected_lease
                        or data.get("gpu_lease_generation")
                        != self.registration_identity.get("lease_generation")
                        or data.get("gpu_claims_sha256")
                        != self.registration_identity.get("claims_sha256")
                        or data.get("gpu_process_incarnation")
                        != self.registration_identity.get("process_incarnation")
                    )
                )
            ):
                logger.error("Validator returned an invalid TD socket challenge")
                await self.sio.disconnect()
                return
            # Version 2 adds the measured socket origin and the TLS peer SPKI as
            # typed fields INSIDE the signed bytes; the grammar of the signing bytes is v1's.
            binding = self._channel_binding()
            if binding is None:
                await self.sio.disconnect()
                return
            authentication = {
                "schema": TD_SOCKET_AUTHENTICATION_SCHEMA,
                "version": TD_SOCKET_AUTHENTICATION_VERSION,
                "challenge_id": data["challenge_id"],
                "session_id": data["session_id"],
                "server_id": self.server_id,
                "attested_spki_sha256": expected_spki,
                "challenge": data["challenge"],
                "issued_at": self._now_iso(),
                **binding,
            }
            for key in reservation_fields:
                if data.get(key) is not None:
                    authentication[key] = data[key]
            authentication["signature"] = self._attested_signature_b64(
                td_authentication_signing_bytes(authentication)
            )
            await self.sio.emit("td_authenticate", authentication)

        @self.sio.event
        async def auth_success(data):
            if self.keypair is None and (
                not isinstance(data, dict)
                or data.get("server_id") != self.server_id
                or data.get("attested_spki_sha256") is None
            ):
                logger.error("TD control-channel auth response is invalid")
                await self.sio.disconnect()
                return
            logger.success(f"Agent control channel authenticated: {data}")
            self._authenticated.set()
            await self._send_status()

        @self.sio.event
        async def auth_failed(data):
            logger.error(f"Agent control channel authentication failed: {data}")
            self._authenticated.clear()
            await self.sio.disconnect()

        @self.sio.event
        async def disconnect():
            logger.warning("Agent control channel disconnected")
            self._authenticated.clear()

        # The validator pushes commands under this event name.
        @self.sio.event
        async def agent_commands(data):
            # Nothing is dispatched before auth_success.
            if not self._authenticated.is_set():
                logger.warning(
                    "dropping a command received before the control channel authenticated"
                )
                return
            await self._handle_command(data or {})

    async def _handle_command(self, data: dict) -> None:
        command = data.get("command")
        command_id = data.get("command_id")
        if not isinstance(command, str) or not command:
            raise ValueError("socket command name must be a non-empty string")
        logger.info(f"Received command {command} ({command_id})")
        # Only a non-empty string id takes part in the dedupe; ``key`` is the
        # narrowed form the caches are indexed with.
        key: Optional[str] = (
            command_id if isinstance(command_id, str) and command_id else None
        )
        digest = command_payload_digest(command, data.get("data") or {})
        if key is not None:
            if self._inflight_commands.get(key) == digest:
                logger.info(
                    f"Command {command} ({command_id}) is still in progress; ignoring redelivery"
                )
                return
            recorded = self._completed_acks.get(key)
            if recorded is not None and recorded[0] == digest:
                replay = recorded[1]
                logger.info(
                    f"Command {command} ({command_id}) already completed "
                    f"(status={replay['status']}); replaying its ack"
                )
                await self.sio.emit("agent_command_ack", replay)
                return
            if key in self._inflight_commands or recorded is not None:
                if (data.get("data") or {}).get("operation_id"):
                    await self.sio.emit("agent_command_ack", {
                        **{name: (data.get("data") or {}).get(name) for name in ("server_id", "config_id", "enrollment_generation", "placement_generation", "operation_id")},
                        "command_id": command_id, "command": command, "status": "rejected",
                        "detail": "A durable operation id cannot be reused with different command contents"})
                    return
                logger.info(
                    f"Command {command} ({command_id}) reuses a known id with a different "
                    "payload; processing as a new command"
                )
            self._inflight_commands[key] = digest
        try:
            await self._execute_command(data, command, command_id, key, digest)
        finally:
            if key is not None and self._inflight_commands.get(key) == digest:
                del self._inflight_commands[key]

    async def _execute_command(self, data, command, command_id, key, digest):
        """Keep the in-flight fence through result transmission and ACK caching."""
        result_status = "accepted"
        detail = ""
        result = {}
        try:
            if self.command_handler is not None:
                result = dict(await self.command_handler(command, data.get("data") or {}))
                result_status = result.get("status", "ok")
                detail = result.get("detail", "")
            else:
                result_status = "unhandled"
                detail = "No command handler configured"
        except Exception as exc:
            result_status = "error"
            detail = str(exc)
            # A failure that names its reason (``image_keys.ImageKeyFailure``: failure_reason
            # image_key_timeout / image_key_rejected) carries it in the ack beside the detail.
            ack_fields = getattr(exc, "ack_fields", None)
            if isinstance(ack_fields, dict):
                result = dict(ack_fields)
            logger.error(f"Command {command} ({command_id}) failed: {exc}")
        evidence_result = result.pop("evidence_result", None)
        if command == "collect_runtime_evidence" and evidence_result is not None:
            # Results are bounded and one-use. The ACK replay cache holds no evidence.
            from chutes_guest_common.runtime_statement import canonical, MAX_EVIDENCE_BYTES
            try:
                if len(canonical(evidence_result)) > MAX_EVIDENCE_BYTES:
                    result_status, detail = "error", "EVIDENCE_OVERSIZED"
                else:
                    await self.sio.emit("agent_evidence_result", {"command_id": command_id, "result": evidence_result})
            except Exception:
                # Do not disclose private evidence in an error or rerun the used nonce.
                result_status, detail = "error", "EVIDENCE_DELIVERY_FAILED"
        ack = {
            **{key: value for key, value in result.items() if key not in {"command_id", "command"}},
            "command_id": command_id,
            "command": command,
            "status": result_status,
            "detail": detail,
        }
        payload_data = data.get("data") or {}
        for field in ("server_id", "config_id", "enrollment_generation", "placement_generation", "operation_id"):
            if field in payload_data:
                ack.setdefault(field, payload_data[field])
        if key is not None and (command in {"deploy_chute", "collect_runtime_evidence"} or result_status not in {"error", "failed", "rejected"}):
            self._completed_acks[key] = (digest, ack)
            while len(self._completed_acks) > COMPLETED_ACK_CACHE_SIZE:
                self._completed_acks.popitem(last=False)
        await self.sio.emit("agent_command_ack", ack)

    async def _send_status(self, extra: Optional[dict] = None) -> None:
        try:
            payload = {"server_id": self.server_id, "status": "online"}
            # The running inventory the validator reconciles against; failing to gather it never
            # breaks the heartbeat.
            if self.status_provider is not None:
                try:
                    payload.update(await self.status_provider() or {})
                except Exception as exc:
                    logger.warning(
                        f"status provider failed (heartbeat sent without it): {exc}"
                    )
            if extra:
                payload.update(extra)
            await self.sio.emit("agent_status", payload)
        except Exception as exc:
            logger.debug(f"Failed to send agent_status: {exc}")

    async def _heartbeat_loop(self) -> None:
        while True:
            await asyncio.sleep(HEARTBEAT_INTERVAL_SECONDS)
            if self._authenticated.is_set():
                await self._send_status()

    async def run(self) -> None:
        asyncio.create_task(self._heartbeat_loop())
        while True:
            try:
                await self.sio.connect(
                    self.socket_url, transports=["websocket"], wait_timeout=15
                )
                await self.sio.wait()
            except Exception as exc:
                logger.error(f"Agent control channel connection error: {exc}")
            self._authenticated.clear()
            await asyncio.sleep(10)
