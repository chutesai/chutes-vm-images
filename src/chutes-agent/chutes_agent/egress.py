"""Placement relay, ingress-gate custody and the monotonic network activation barrier.

The relay is the placement's only party toward the validator and the storage guests: it uses the
measured leaf G (never the container's leaf W) and serves a fixed operation allowlist before and
after the seal. It writes the ingress gate's credentials and starts and stops its unit. Call
lifecycle methods under the runner's lifecycle lock; a restarted agent cannot reopen a sealed
placement.

For an isolated endpoint the relay also refuses the log, upload, volume and object-write routes
and forwards a job completion as its status and exit code only.
"""

from __future__ import annotations

import asyncio
import hashlib
import ipaddress
import json
import os
import re
import ssl
import time
from pathlib import Path
from urllib.parse import urlsplit

import aiohttp
from aiohttp import web

from chutes_agent import endpoint_isolation

POLICY_VERSION = "native-egress-v2"
IDENTITY_FIELDS = ("server_id", "enrollment_generation", "config_id", "placement_generation")
# Bound on in-flight relay handlers when a placement stops (web_runner.cleanup at close): every
# request still in flight then belongs to a container close() has already proven absent.
RELAY_SHUTDOWN_TIMEOUT_SECONDS = 10.0
_CODE_SHA256 = re.compile(r"[0-9a-f]{64}")
ROOT = Path("/run/chutes-egress")
# The launch-read request a restricted placement's relay signs with G for the storage guest its
# connection pins; distinct from the custody requester request, and neither verifier accepts the other.
LAUNCH_READ_SCHEMA = "chutes.chutefs-launch-read-request"
LAUNCH_READ_VERSION = 1
# An ensure answer is buffered to learn what it made present; a larger one is refused.
ENSURE_ANSWER_LIMIT = 64 * 1024
# Exactly these keys, once each: aiohttp's ``query.get`` returns a repeated key's first value while
# the storage guest binds its last.
MODEL_FILE_QUERY_KEYS = ("repo_id", "revision", "path")
GATE_START_TIMEOUT_SECONDS = 30
_SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
_REQUEST_HEADERS = frozenset({
    "authorization", "content-type", "x-chutes-nonce", "x-chutefs-grant", "x-chutefs-volume",
    "x-chutefs-object", "x-chutefs-generation", "x-chutes-storage-session",
    "x-chutefs-format", "x-chutefs-ciphertext-sha256",
})
_RESPONSE_HEADERS = frozenset({"content-type", "content-length", "retry-after", "etag"})
# The storage guest's model read grant (chutes_storage_node.model_reads).
MODEL_READ_GRANT_HEADER = "X-ChuteFS-Model-Grant"
_MODEL_READ_GRANT = re.compile(r"cmrg1\.[0-9]{1,12}\.[0-9a-f]{32}\.[0-9a-f]{64}")
# A learned storage peer expires after this many monotonic seconds; until the validator's lists
# re-teach it, the relay answers 409 so the SDK rediscovers.
RELAY_PEER_TTL_SECONDS = 300


def _monotonic() -> float:
    return time.monotonic()


def _model_file_query(query) -> dict:
    """The relayed model-file query: exactly ``repo_id``, ``revision`` and ``path``, each once and
    non-empty; anything else is refused 403."""
    keys = list(query.keys())
    if sorted(keys) != sorted(MODEL_FILE_QUERY_KEYS):
        raise web.HTTPForbidden(
            text="model file query must name repo_id, revision and path once each"
        )
    values = {key: query[key] for key in MODEL_FILE_QUERY_KEYS}
    if not all(isinstance(value, str) and value for value in values.values()):
        raise web.HTTPForbidden(
            text="model file query values must be non-empty strings"
        )
    return values


def policy_digest(policy: dict) -> str:
    return hashlib.sha256(json.dumps(policy, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def validate_policy(policy) -> dict:
    if (not isinstance(policy, dict) or set(policy) != {"version", "allow_external_egress", "workload_class"}
            or policy["version"] != POLICY_VERSION or type(policy["allow_external_egress"]) is not bool
            or policy["workload_class"] not in {"cord", "job"}):
        raise RuntimeError("launch has no supported signed native egress policy")
    return dict(policy)


def placement_names(identity):
    bound = {key: identity[key] for key in IDENTITY_FIELDS}
    digest = hashlib.sha256(json.dumps(bound, sort_keys=True).encode()).hexdigest()
    return digest, "podman" + digest[:9], "chutes-" + digest[:9], "chutes_egress_" + digest[:9]


async def stop_gate(digest9: str, runner) -> None:
    """Stop a placement's ingress gate unit and remove its credentials (idempotent). The credentials
    are removed even when the stop fails; the failure is raised afterwards."""

    from chutes_agent import ingress_gate

    try:
        rc, _out, _err = await asyncio.wait_for(
            runner(["systemctl", "stop", ingress_gate.gate_unit(digest9)]),
            timeout=GATE_START_TIMEOUT_SECONDS,
        )
    finally:
        await asyncio.to_thread(ingress_gate.remove_gate_credentials, digest9)
    if rc:
        raise RuntimeError("placement ingress gate could not be stopped")


async def cleanup_abandoned(identity, runner):
    """Retire matching stale network custody (ingress gate first) once the caller proved absence.
    The full identity label guards against truncated interface-name collisions; read errors keep
    custody held."""
    digest, _bridge, network, table = placement_names(identity)
    await stop_gate(digest[:9], runner)

    async def command(argv, **kwargs):
        rc, out, _err = await runner(argv, **kwargs)
        if rc:
            raise RuntimeError("abandoned placement network inspection/cleanup failed")
        return out

    networks = json.loads(await command(["podman", "network", "ls", "--format", "json"]))
    if not isinstance(networks, list):
        raise RuntimeError("unknown Podman network inventory")
    if any(item.get("name", item.get("Name")) == network for item in networks):
        inspected = json.loads(await command(["podman", "network", "inspect", network]))
        if not isinstance(inspected, list) or len(inspected) != 1 or inspected[0].get("labels", {}).get("chutes.placement") != digest:
            raise RuntimeError("network belongs to a conflicting placement identity")
        # Podman refuses removal of a network still used by any container.
        await command(["podman", "network", "rm", network])
    tables = json.loads(await command(["nft", "-j", "list", "tables"]))
    if any(item.get("table", {}).get("name") == table and item["table"].get("family") == "inet"
           for item in tables.get("nftables", [])):
        content = json.loads(await command(["nft", "-j", "list", "table", "inet", table]))
        if not any(item.get("table", {}).get("comment", "").startswith(digest + ":")
                   for item in content.get("nftables", [])):
            raise RuntimeError("network filter belongs to a conflicting placement identity")
        await command(["nft", "delete", "table", "inet", table])
    directory = ROOT / digest[:9]
    (directory / "control.sock").unlink(missing_ok=True)
    try:
        directory.rmdir()
    except FileNotFoundError:
        pass


def single_certificate(pem) -> tuple[str, str]:
    """An exact single-certificate pin for a validator-supplied PEM: exactly one certificate and
    nothing else, since every extra certificate would become a trust anchor. Returns its re-encoded
    PEM and the sha256 of its SubjectPublicKeyInfo DER."""
    from cryptography import x509
    from cryptography.hazmat.primitives import serialization

    begin, end = "-----BEGIN CERTIFICATE-----", "-----END CERTIFICATE-----"
    if not isinstance(pem, str) or pem.count("-----BEGIN ") != 1 or pem.count("-----END ") != 1:
        raise ValueError("peer PEM must hold exactly one certificate")
    start, stop = pem.find(begin), pem.find(end)
    if start < 0 or stop < start or pem[:start].strip() or pem[stop + len(end):].strip():
        raise ValueError("peer PEM must hold exactly one certificate and nothing else")
    certificates = x509.load_pem_x509_certificates(pem.encode("ascii"))
    if len(certificates) != 1:
        raise ValueError("peer PEM must hold exactly one certificate")
    certificate = certificates[0]
    spki = certificate.public_key().public_bytes(
        serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)
    return certificate.public_bytes(serialization.Encoding.PEM).decode("ascii"), hashlib.sha256(spki).hexdigest()


def _tls_context(cert: bytes, key: bytes, issuer: bytes, *, ca: str | None = None,
                 peer_cert: str | None = None) -> ssl.SSLContext:
    if peer_cert:
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        context.check_hostname = False
        context.verify_mode = ssl.CERT_REQUIRED
        context.load_verify_locations(cadata=peer_cert)
        context.verify_flags |= ssl.VERIFY_X509_PARTIAL_CHAIN
    elif ca:
        context = ssl.create_default_context(cafile=ca)
    else:
        raise RuntimeError("measured validator CA is required for the placement relay")
    # OpenSSL reads immediately; anonymous kernel files never persist a leaf key.
    cert_fd = os.memfd_create("chutes-relay-cert", os.MFD_CLOEXEC)
    key_fd = os.memfd_create("chutes-relay-key", os.MFD_CLOEXEC)
    try:
        # Present only the delegated leaf, as the SDK does: the boot issuer is not a CA, and OpenSSL
        # rejects a client chain that appends it.
        os.write(cert_fd, cert)
        os.write(key_fd, key)
        context.load_cert_chain(f"/proc/self/fd/{cert_fd}", f"/proc/self/fd/{key_fd}")
    finally:
        os.close(cert_fd)
        os.close(key_fd)
    return context


def forwards_logging(launch: dict) -> bool:
    """Whether the ingress gate forwards the logging port to the container's 8001: not for an
    encrypted image or an isolated endpoint, whose output is never collected."""
    return launch.get("image_encryption") is None and not endpoint_isolation.isolated(launch)


_READ_GRANT_FIELDS = ("read_grant", "read_grant_expires_at")


def _without_read_grant(raw: bytes) -> bytes:
    """An ensure answer as the workload may see it: the relay alone holds the storage guest's
    read grant, so its fields are removed (whatever the status); other bodies pass unchanged."""
    try:
        document = json.loads(raw)
    except ValueError:
        return raw
    if not isinstance(document, dict) or not any(key in document for key in _READ_GRANT_FIELDS):
        return raw
    return json.dumps(
        {key: value for key, value in document.items() if key not in _READ_GRANT_FIELDS},
        separators=(",", ":"),
    ).encode("utf-8")


class PlacementEgress:
    """One placement's fixed-operation HTTP relay, its ingress gate and its dedicated Podman bridge.

    ``cert_pem``/``key_pem`` are leaf G, used for every TLS context and signed request;
    ``container_leaf_cert`` is leaf W (public), for the claim observer and the gate's upstream pin.
    """

    def __init__(
        self,
        launch: dict,
        config,
        runner,
        *,
        cert_pem: bytes,
        key_pem: bytes,
        issuer_pem: bytes,
        container_leaf_cert: bytes,
    ):
        self.identity = {key: launch[key] for key in IDENTITY_FIELDS}
        if not _SAFE_ID.fullmatch(self.identity["config_id"]):
            raise RuntimeError("invalid egress placement identity")
        # The signed launch's source hash: the PUT /tee response's code must match it.
        self.code_sha256 = launch.get("code_sha256")
        if not isinstance(self.code_sha256, str) or not _CODE_SHA256.fullmatch(self.code_sha256):
            raise RuntimeError("signed launch carries no well-formed source hash")
        self.policy = validate_policy(launch.get("egress_policy"))
        self.digest = policy_digest(self.policy)
        self.job_id = launch.get("job_id")
        if self.policy["workload_class"] != ("job" if self.job_id else "cord"):
            raise RuntimeError("egress workload class does not match the signed placement")
        self.forward_logging = forwards_logging(launch)
        self.endpoint_isolated = endpoint_isolation.isolated(launch)
        # A prod-compat placement (``chutes_agent.prod_compat``): no ingress gate, the prod-compat
        # placement table, no control socket in the container.
        self.prod_compat = launch.get("prod_compat") is True
        if self.prod_compat and self.endpoint_isolated:
            raise RuntimeError("a prod-compat placement is never an isolated endpoint")
        self.container_hosts: list[str] = []
        if self.prod_compat:
            from chutes_agent.prod_compat_net import container_host_args

            self.container_hosts = container_host_args(config.prod_compat_egress_hosts)
        if self.endpoint_isolated and self.policy["allow_external_egress"] is not False:
            raise RuntimeError("an isolated endpoint's egress policy must forbid external egress")
        self.run = runner
        self.podman = "podman"
        self.base = config.resolved_managed_control_url().rstrip("/")
        parsed = urlsplit(self.base)
        if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment or parsed.path:
            raise RuntimeError("managed control URL must be a measured HTTPS origin")
        self.cert, self.key, self.issuer = cert_pem, key_pem, issuer_pem
        if not container_leaf_cert or container_leaf_cert == cert_pem:
            raise RuntimeError(
                "placement relay requires the container leaf apart from its measured leaf"
            )
        self.container_leaf_cert = container_leaf_cert
        self.overlay_iface = getattr(config, "wg_iface", None) or "wg0"
        self.container_address = None
        # The placement network's IPv4 subnet; the placement table pins it to the bridge.
        self.subnet = None
        self.gate_unit = None
        # (repo_id, revision) per storage server whose ensure this relay relayed and
        # that answered present.
        self.relayed_models: dict[str, set] = {}
        # The storage guest's read grant from each recorded ensure (CHUTEFS_MODEL_READ_GRANTS);
        # the relay alone attaches it to that (server, repo, revision)'s file reads.
        self.relayed_model_grants: dict[str, dict] = {}
        self.context = _tls_context(cert_pem, key_pem, issuer_pem, ca=config.ca_path)
        self.identity_digest, self.bridge, self.network, self.table = placement_names(self.identity)
        self.directory = ROOT / self.identity_digest[:9]
        self.socket_path = self.directory / "control.sock"
        self.state = "initializing"
        self.seal_operation = None
        self.http = None
        self.web_runner = None
        self.peers: dict[str, tuple[float, dict]] = {}
        self.admission = asyncio.Semaphore(16)
        self.mount_bootstrap = None
        self.mount_session_ids = set()
        self.mount_metadata_peers = {}
        # Per mount session, the encoded MOUNT-ONLY capability sent as
        # X-Chutes-Mount-Authorization on every metadata RPC of that session.
        self.mount_authorizations = {}

    async def _command(self, argv, **kwargs):
        rc, out, _err = await asyncio.wait_for(self.run(argv, **kwargs), timeout=15)
        if rc:
            raise RuntimeError(f"egress operation failed: {argv[0:3]}")
        return out

    async def start(self) -> None:
        # A pre-existing network is unresolved custody, never a fresh init window.
        await self._command([self.podman, "network", "create", "--driver", "bridge",
                             "--disable-dns", "--interface-name", self.bridge, "--label",
                             f"chutes.placement={self.identity_digest}", self.network])
        # The container's address is fixed before it exists, so the ingress gate's
        # configuration is complete before the workload's first instruction.
        self.subnet, self.container_address = self._placement_addresses(
            await self._command([self.podman, "network", "inspect", self.network])
        )
        # Install baseline isolation before any customer process exists. Resolver authority
        # comes from measured policy, never host DHCP or a config-volume override.
        await self._install_network_policy(sealed=False)
        self.directory.mkdir(parents=True, mode=0o755, exist_ok=False)
        self.http = aiohttp.ClientSession(connector=aiohttp.TCPConnector(ssl=self.context, limit=16),
                                          auto_decompress=False, timeout=aiohttp.ClientTimeout(total=7200))
        app = web.Application(client_max_size=32 * 1024 * 1024)
        app.router.add_route("*", "/{path:.*}", self._handle)
        self.web_runner = web.AppRunner(app, access_log=None, max_field_size=16384, max_line_size=16384,
                                        shutdown_timeout=RELAY_SHUTDOWN_TIMEOUT_SECONDS)
        await self.web_runner.setup()
        await web.UnixSite(self.web_runner, str(self.socket_path)).start()
        os.chmod(self.socket_path, 0o666)

    @staticmethod
    def _container_address(inspected: str) -> str:
        """The first host address after the gateway of the network's single IPv4 subnet."""
        return PlacementEgress._placement_addresses(inspected)[1]

    @staticmethod
    def _placement_addresses(inspected: str) -> tuple[str, str]:
        """The network's single IPv4 subnet and the container's address in it."""
        try:
            networks = json.loads(inspected)
        except ValueError as exc:
            raise RuntimeError("placement network inspection is unreadable") from exc
        if (
            not isinstance(networks, list)
            or len(networks) != 1
            or not isinstance(networks[0], dict)
        ):
            raise RuntimeError("placement network inspection is ambiguous")
        subnets = [
            entry
            for entry in networks[0].get("subnets") or []
            if isinstance(entry, dict) and ":" not in str(entry.get("subnet", ""))
        ]
        if len(subnets) != 1:
            raise RuntimeError("placement network must carry exactly one IPv4 subnet")
        try:
            subnet = ipaddress.IPv4Network(subnets[0]["subnet"])
            gateway = ipaddress.IPv4Address(subnets[0]["gateway"])
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError(
                "placement network subnet or gateway is malformed"
            ) from exc
        address = gateway + 1
        unusable = (subnet.network_address, subnet.broadcast_address, gateway)
        if gateway not in subnet or address not in subnet or address in unusable:
            raise RuntimeError("placement network has no usable container address")
        return str(subnet), str(address)

    def _placement_subnet(self) -> str:
        if self.subnet is None:
            raise RuntimeError("placement network has no known subnet")
        return self.subnet

    def container_args(self) -> list[str]:
        if self.container_address is None:
            raise RuntimeError("placement network has no fixed container address")
        if getattr(self, "prod_compat", False):
            # The prod SDK talks to prod, never to this relay: no control socket, no vms origin.
            return [
                "--network",
                self.network,
                "--ip",
                self.container_address,
                *self.container_hosts,
                "--cap-drop=NET_RAW",
                "--cap-drop=NET_ADMIN",
            ]
        # Mount the root-owned directory read-only: caller cannot replace the socket.
        return [
            "--network",
            self.network,
            "--ip",
            self.container_address,
            "-v",
            f"{self.directory}:/run/chutes-control:ro",
            "--dns=8.8.8.8",
            "-e",
            "CHUTES_CONTROL_SOCKET=/run/chutes-control/control.sock",
            "-e",
            f"CHUTES_MANAGED_CONTROL_URL={self.base}",
            "--cap-drop=NET_RAW",
            "--cap-drop=NET_ADMIN",
        ]

    async def start_gate(
        self, *, ports: dict, validator_ss58: str, miner_ss58: str
    ) -> None:
        """Write the gate's credentials and start its unit before the container exists; any failure
        removes both and raises."""
        from chutes_agent import ingress_gate

        if getattr(self, "prod_compat", False):
            raise RuntimeError("a prod-compat placement has no ingress gate")
        if self.container_address is None:
            raise RuntimeError("placement network has no fixed container address")
        digest9 = self.identity_digest[:9]
        unit = ingress_gate.gate_unit(digest9)
        leaf = self.container_leaf_cert
        document = ingress_gate.gate_config_document(
            config_id=self.identity["config_id"],
            primary_port=int(ports["primary"]),
            logging_port=int(ports["logging"]),
            upstream_host=self.container_address,
            container_leaf_certificate=(
                leaf.decode("ascii") if isinstance(leaf, bytes) else leaf
            ),
            validator_ss58=validator_ss58,
            miner_ss58=miner_ss58,
            forward_logging=self.forward_logging,
        )
        try:
            await asyncio.to_thread(
                ingress_gate.write_gate_credentials,
                digest9,
                key_pem=self.key,
                cert_pem=self.cert,
                config=document,
            )
            self.gate_unit = unit
            rc, _out, _err = await asyncio.wait_for(
                self.run(["systemctl", "start", unit]),
                timeout=GATE_START_TIMEOUT_SECONDS,
            )
            if rc:
                raise RuntimeError("placement ingress gate failed to start")
            if not await self._gate_is_active():
                raise RuntimeError("placement ingress gate is not active")
        except BaseException:
            try:
                await stop_gate(digest9, self.run)
            except Exception:  # noqa: BLE001 - the start failure is the error reported
                pass
            raise

    async def _gate_is_active(self) -> bool:
        from chutes_agent import ingress_gate

        rc, out, _err = await asyncio.wait_for(
            self.run(
                [
                    "systemctl",
                    "is-active",
                    ingress_gate.gate_unit(self.identity_digest[:9]),
                ]
            ),
            timeout=15,
        )
        return rc == 0 and out.strip() == "active"

    def _api_allowed(self, method: str, path: str) -> bool:
        config = re.escape(self.identity["config_id"])
        # The launch-config sub-paths only; the validator answers the bare path and /attest
        # with 410.
        if re.fullmatch(rf"/instances/launch_config/{config}/(?:nonce|tee|logs|activate)", path):
            return method in {"GET", "POST", "PUT"}
        if path in {"/instances/nonce", "/instances/token_check"}:
            return method == "GET"
        if self.job_id and path in {f"/jobs/{self.job_id}", f"/jobs/{self.job_id}/upload"}:
            return method == "PUT" if path.endswith("/upload") else method in {"POST", "PUT"}
        for session_id in getattr(self, "mount_session_ids", set()):
            prefix = f"/storage/mounts/{session_id}"
            if method == "POST" and path in {prefix + "/refresh", prefix + "/revoke", prefix + "/grant", *(prefix + "/objects/" + op for op in ("placement", "commit", "locate", "list", "delete"))}:
                return True
        allowed = {
            ("GET", "/storage/default-volume"),
            ("POST", "/storage/default-volume/session/exchange"),
            ("POST", "/storage/default-volume/session/refresh"),
            ("POST", "/storage/default-volume/grant"),
            ("POST", "/storage/model/capabilities"),
            ("GET", "/storage/peers/local"), ("GET", "/storage/peers/model"),
            ("GET", "/storage/peers/model-target"),
        }
        allowed.update(("POST", f"/storage/default-volume/objects/{op}")
                       for op in ("placement", "commit", "locate", "list", "delete"))
        if (method, path) in allowed:
            return True
        return method == "GET" and re.fullmatch(r"/storage/peers/cert/[A-Za-z0-9_.-]{1,128}", path) is not None

    async def _bounded(self, content, maximum: int) -> bytes:
        result = bytearray()
        async for chunk in content.iter_chunked(65536):
            if len(result) + len(chunk) > maximum:
                raise web.HTTPRequestEntityTooLarge(max_size=maximum, actual_size=len(result) + len(chunk))
            result.extend(chunk)
        return bytes(result)

    def _learn_peers(self, path: str, document: dict) -> None:
        # Only validator-generated peer collections, never arbitrary user object metadata.
        private_path = any(path in {f"/storage/mounts/{session_id}/objects/placement", f"/storage/mounts/{session_id}/objects/locate"} for session_id in getattr(self, "mount_session_ids", set()))
        if not private_path and path not in {"/storage/peers/local", "/storage/peers/model", "/storage/peers/model-target",
                        "/storage/default-volume/objects/placement", "/storage/default-volume/objects/locate"}:
            return
        now = _monotonic()
        # Expired peers are purged before the admission cap counts them.
        expired = [
            key
            for key, (learned, _peer) in self.peers.items()
            if now - learned > RELAY_PEER_TTL_SECONDS
        ]
        for server_id in expired:
            del self.peers[server_id]
        for peer in document.get("peers", []) + document.get("replicas", []):
            if not isinstance(peer, dict) or not _SAFE_ID.fullmatch(str(peer.get("server_id", ""))):
                raise web.HTTPBadGateway(text="invalid validator peer identity")
            # No hostnames/DNS and no caller-selected authorities for storage.
            ipaddress.ip_address(peer["host"])
            if type(peer.get("port")) is not int or not 1 <= peer["port"] <= 65535:
                raise web.HTTPBadGateway(text="invalid validator peer port")
            if len(self.peers) >= 256 and peer["server_id"] not in self.peers:
                raise web.HTTPServiceUnavailable(text="relay peer admission exhausted")
            self.peers[peer["server_id"]] = (now, dict(peer))

    async def _handle(self, request: web.Request) -> web.StreamResponse:
        if self.state == "closed":
            raise web.HTTPGone()
        # Reject parser-normalization ambiguities and URL-forwarding forms.
        if "%" in request.raw_path.split("?", 1)[0] or "\\" in request.path or ".." in request.path.split("/"):
            raise web.HTTPForbidden()
        if self.admission.locked():
            raise web.HTTPTooManyRequests(headers={"Retry-After": "1"})
        async with self.admission:
            if request.path.startswith("/mount-meta/"):
                return await self._metadata_request(request)
            if request.path.startswith("/peer/"):
                return await self._peer_request(request)
            if not self._api_allowed(request.method, request.path):
                raise web.HTTPForbidden(text="operation is outside this placement's relay authority")
            if self.endpoint_isolated:
                refusal = endpoint_isolation.relay_refusal(
                    request.path, config_id=self.identity["config_id"], job_id=self.job_id
                )
                if refusal is not None:
                    raise web.HTTPForbidden(text=refusal)
            headers = {key: value for key, value in request.headers.items() if key.lower() in _REQUEST_HEADERS}
            headers["Accept-Encoding"] = "identity"
            upload = self.job_id and request.path == f"/jobs/{self.job_id}/upload"
            data = request.content.iter_chunked(65536) if upload else await self._bounded(request.content, 32 * 1024 * 1024)
            if self.endpoint_isolated and request.path == f"/jobs/{self.job_id}":
                data = self._isolated_job_body(request.method, data)
            async with self.http.request(request.method, self.base + request.path,
                                         params=request.query, headers=headers, data=data,
                                         timeout=aiohttp.ClientTimeout(total=24 * 3600 if upload else 120),
                                         allow_redirects=False) as upstream:
                # Completion returns one filename-bound target per manifest entry;
                # bound that expanded response separately from ordinary control JSON.
                completion = self.job_id and request.path == f"/jobs/{self.job_id}"
                body = await self._bounded(upstream.content, (32 if completion else 8) * 1024 * 1024)
                if upstream.status == 200 and request.path == f"/instances/launch_config/{self.identity['config_id']}/tee":
                    await self._observe_claim(request.method, request.path, data, body)
                if upstream.status == 200 and request.path.startswith("/storage/"):
                    try:
                        document = json.loads(body)
                        if isinstance(document, dict):
                            self._learn_peers(request.path, document)
                    except (ValueError, KeyError, TypeError) as exc:
                        raise web.HTTPBadGateway(text="invalid validator response") from exc
                return web.Response(status=upstream.status, body=body,
                                    headers={k: v for k, v in upstream.headers.items()
                                             if k.lower() in _RESPONSE_HEADERS and k.lower() != "content-length"})

    @staticmethod
    def _isolated_job_body(method: str, raw: bytes) -> bytes:
        """An isolated endpoint's job updates: the completion (POST) as its status and exit code
        only, the final update (PUT, whose body the validator reads not at all) as a fixed body.
        A completion that is not one is refused (403)."""
        if method == "PUT":
            return endpoint_isolation.FINAL_UPDATE_BODY
        try:
            return endpoint_isolation.completion_body(raw)
        except (ValueError, UnicodeDecodeError):
            raise web.HTTPForbidden(text="an isolated endpoint's job completion is malformed") from None

    async def _observe_claim(self, method, path, request_body, response_body):
        """The native claim hooks. POST /tee 200 retains the claim facts and never binds. PUT /tee 200
        requires the delivered code to match the signed ``code_sha256`` and a non-empty
        ``instance_id`` (else 502), then runs the private-mount bootstrap and the statement capture.
        The request method, never the answer, selects the phase."""
        from chutes_agent.runtime_statement import capture_launch_binding

        if method == "PUT":
            try:
                document = json.loads(response_body)
                code = document.get("code") if isinstance(document, dict) else None
            except ValueError:
                code = None
            if (not isinstance(code, str)
                    or hashlib.sha256(code.encode()).hexdigest() != self.code_sha256):
                raise web.HTTPBadGateway(text="verified source differs from the signed launch")
            instance_id = document.get("instance_id")
            if not isinstance(instance_id, str) or not instance_id:
                raise web.HTTPBadGateway(text="invalid placement claim binding")
            if self.mount_bootstrap is not None:
                try:
                    await self.mount_bootstrap(self, path, request_body, response_body)
                except Exception as exc:
                    raise web.HTTPServiceUnavailable(text="required private mounts are unavailable") from exc
        elif method != "POST":
            return
        try:
            capture_launch_binding(self, path, request_body, response_body, method=method)
        except (ValueError, KeyError, TypeError) as exc:
            raise web.HTTPBadGateway(text="invalid placement claim binding") from exc

    async def _metadata_request(self, request):
        match = re.fullmatch(r"/mount-meta/([a-f0-9-]{36})/(rpc|health)", request.path)
        if match is None or request.method != ("POST" if match[2] == "rpc" else "GET") or request.query:
            raise web.HTTPForbidden()
        entry = self.mount_metadata_peers.get(match[1])
        authorization = getattr(self, "mount_authorizations", {}).get(match[1])
        if entry is None or match[1] not in self.mount_session_ids or authorization is None:
            raise web.HTTPForbidden()
        endpoint, pem, expected_pin = entry
        # Exactly one certificate, whose SPKI is the session pin; the context trusts
        # only that certificate's re-encoded PEM, re-checked on every request.
        try:
            certificate_pem, actual = single_certificate(pem)
        except ValueError:
            raise web.HTTPForbidden(text="metadata pin is not exactly one certificate")
        if actual != expected_pin:
            raise web.HTTPForbidden(text="metadata certificate differs from session pin")
        parsed = urlsplit(endpoint)
        if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment or parsed.path:
            raise web.HTTPForbidden()
        context = _tls_context(self.cert, self.key, self.issuer, peer_cert=certificate_pem)
        body = await self._bounded(request.content, 8 * 1024 * 1024)
        headers = {key: value for key, value in request.headers.items() if key.lower() in {"authorization", "content-type"}}
        headers["X-Chutes-Mount-Session"] = match[1]
        # After the fixed filter: the helper can neither drop nor replace the authority's grant.
        headers["X-Chutes-Mount-Authorization"] = authorization
        async with self.http.request(request.method, endpoint + "/meta/" + match[2], ssl=context, headers=headers, data=body, allow_redirects=False, timeout=aiohttp.ClientTimeout(total=120)) as upstream:
            result = await self._bounded(upstream.content, 8 * 1024 * 1024)
            return web.Response(status=upstream.status, body=result, headers={"Content-Type": upstream.headers.get("Content-Type", "application/json")})

    async def _peer_request(self, request: web.Request) -> web.StreamResponse:
        parts = request.path.split("/", 3)
        if len(parts) != 4 or not _SAFE_ID.fullmatch(parts[2]):
            raise web.HTTPForbidden()
        server_id, path = parts[2], "/" + parts[3]
        if (request.method, path) not in {("POST", "/storage/object/put"), ("POST", "/storage/object/get"),
                                          ("POST", "/storage/model/ensure"), ("GET", "/storage/model/file")}:
            raise web.HTTPForbidden()
        if self.endpoint_isolated:
            refusal = endpoint_isolation.peer_refusal(request.method, path)
            if refusal is not None:
                raise web.HTTPForbidden(text=refusal)
        params = None
        model_grant = None
        if (request.method, path) == ("GET", "/storage/model/file"):
            # Model files only for a (server, repo, revision) this relay ensured; only the checked
            # query triple is forwarded.
            params = _model_file_query(request.query)
            wanted = (params["repo_id"], params["revision"])
            if wanted not in getattr(self, "relayed_models", {}).get(server_id, set()):
                raise web.HTTPForbidden(
                    text="model file was not ensured through this relay"
                )
            model_grant = getattr(self, "relayed_model_grants", {}).get(server_id, {}).get(wanted)
        elif request.query:
            # The three POST operations take no query (the storage guest reads none); none is relayed.
            raise web.HTTPForbidden(text="storage peer operations carry no query")
        entry = self.peers.get(server_id)
        if entry is not None and _monotonic() - entry[0] > RELAY_PEER_TTL_SECONDS:
            # A peer learned too long ago is absent until discovery re-teaches it.
            self.peers.pop(server_id, None)
            entry = None
        if entry is None:
            raise web.HTTPConflict(text="refresh validator placement or peer discovery")
        peer = entry[1]
        # Refresh certificate via pinned validator, tied to a previously authorized peer ID.
        async with self.http.get(self.base + f"/storage/peers/cert/{server_id}", allow_redirects=False) as response:
            if response.status != 200:
                raise web.HTTPForbidden(text="storage peer is no longer authorized")
            document = json.loads(await self._bounded(response.content, 65536))
        if document.get("server_id") != server_id or document.get("cert_pubkey_hash") != peer["cert_pubkey_hash"]:
            raise web.HTTPConflict(text="storage peer identity changed; rediscover")
        # Every relayed peer operation: exactly one certificate whose SPKI is the learned
        # pin; the context trusts only its re-encoded PEM. Refused before dialling.
        try:
            certificate_pem, storage_spki = single_certificate(document.get("attested_cert"))
        except ValueError:
            raise web.HTTPForbidden(text="storage pin is not exactly one certificate")
        if storage_spki != peer["cert_pubkey_hash"]:
            raise web.HTTPForbidden(text="storage certificate differs from the learned pin")
        data = request.content.iter_chunked(65536)
        ensure = None
        if (request.method, path) == ("POST", "/storage/object/get"):
            # A bounded read (a signed capability is at most 3 MiB before base64).
            raw = await self._bounded(request.content, 8 * 1024 * 1024)
            data = self._object_get_body(raw, server_id, storage_spki)
        elif (request.method, path) == ("POST", "/storage/model/ensure"):
            data = await self._bounded(request.content, 1024 * 1024)
            try:
                ensure = json.loads(data)
            except ValueError:
                ensure = None
        context = _tls_context(self.cert, self.key, self.issuer, peer_cert=certificate_pem)
        host = str(ipaddress.ip_address(peer["host"]))
        if ":" in host:
            host = f"[{host}]"
        target = f"https://{host}:{peer['port']}{path}"
        headers = {key: value for key, value in request.headers.items() if key.lower() in _REQUEST_HEADERS}
        headers["Accept-Encoding"] = "identity"
        if model_grant is not None:
            # After the fixed filter: the workload never supplies or replaces a read grant.
            headers[MODEL_READ_GRANT_HEADER] = model_grant
        async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(ssl=context, limit=1), auto_decompress=False) as session:
            async with session.request(
                request.method,
                target,
                params=params,
                headers=headers,
                data=data,
                allow_redirects=False,
                timeout=aiohttp.ClientTimeout(total=7200),
            ) as upstream:
                if (request.method, path) == ("POST", "/storage/model/ensure"):
                    return await self._relay_ensure(server_id, ensure, upstream)
                response = web.StreamResponse(status=upstream.status,
                    headers={k: v for k, v in upstream.headers.items() if k.lower() in _RESPONSE_HEADERS})
                await response.prepare(request)
                async for chunk in upstream.content.iter_chunked(65536):
                    await response.write(chunk)
                await response.write_eof()
                return response

    async def _relay_ensure(self, server_id: str, ensure, upstream) -> web.Response:
        """Buffer an ensure answer (bounded), record what it made present, then answer it."""
        body = bytearray()
        async for chunk in upstream.content.iter_chunked(65536):
            if len(body) + len(chunk) > ENSURE_ANSWER_LIMIT:
                raise web.HTTPBadGateway(
                    text="model ensure answer exceeds the relay bound"
                )
            body.extend(chunk)
        try:
            answer = json.loads(bytes(body)) if upstream.status == 200 else None
        except ValueError:
            answer = None
        if (
            isinstance(answer, dict)
            and isinstance(ensure, dict)
            and answer.get("present") is True
            and isinstance(answer.get("repo_id"), str)
            and isinstance(answer.get("revision"), str)
            and answer.get("repo_id") == ensure.get("repo_id")
            and answer.get("revision") == ensure.get("revision")
        ):
            self.relayed_models.setdefault(server_id, set()).add(
                (answer["repo_id"], answer["revision"])
            )
            grant = answer.get("read_grant")
            if not hasattr(self, "relayed_model_grants"):
                self.relayed_model_grants = {}
            grants = self.relayed_model_grants.setdefault(server_id, {})
            if isinstance(grant, str) and _MODEL_READ_GRANT.fullmatch(grant):
                grants[(answer["repo_id"], answer["revision"])] = grant
            else:
                grants.pop((answer["repo_id"], answer["revision"]), None)
        body = _without_read_grant(bytes(body))
        return web.Response(
            status=upstream.status,
            body=bytes(body),
            headers={
                k: v
                for k, v in upstream.headers.items()
                if k.lower() in _RESPONSE_HEADERS and k.lower() != "content-length"
            },
        )

    def _object_get_body(self, raw: bytes, server_id: str, storage_spki: str) -> bytes:
        """Complete a custody read's ``requester`` block for the storage guest this relay pins: the
        workload may send only the capability (else 403), the relay adds its leaf certificate and a
        leaf-signed request. A restricted placement's grant-bearing platform read also gains a G-signed
        launch-read block, so a leaked grant reads nothing. Other bodies pass byte-identically.
        """
        from cryptography.hazmat.primitives import serialization
        from chutes_guest_common.custody_contracts import CustodySignedDocumentV1
        from chutes_guest_common.custody_crypto import sign_document, unsigned_document

        try:
            body = json.loads(raw)
        except ValueError:
            return raw
        if not isinstance(body, dict):
            return raw
        if "requester" not in body:
            grant = body.get("grant")
            if (
                self.policy.get("allow_external_egress") is not False
                or not isinstance(grant, str)
                or body.get("format", 4) != 4
            ):
                return raw
            launch_read = {
                "schema": LAUNCH_READ_SCHEMA,
                "version": LAUNCH_READ_VERSION,
                "server_id": server_id,
                "storage_cert_pubkey_hash": storage_spki,
                "volume_id": body.get("volume_id"),
                "object_id": body.get("object_id"),
                "generation": body.get("generation"),
                "grant_sha256": hashlib.sha256(grant.encode("utf-8")).hexdigest(),
                "ts": int(time.time()),
            }
            leaf = serialization.load_pem_private_key(self.key, password=None)
            certificate = (
                self.cert.decode("ascii") if isinstance(self.cert, bytes) else self.cert
            )
            body["requester"] = {
                "certificate": certificate,
                "request": sign_document(launch_read, leaf).model_dump(mode="json"),
            }
            return json.dumps(body, separators=(",", ":")).encode()
        block, grant = body["requester"], body.get("grant")
        if not isinstance(block, dict) or set(block) != {"capability"}:
            raise web.HTTPForbidden(text="requester block may carry only the capability")
        try:
            capability_id = unsigned_document(
                CustodySignedDocumentV1.model_validate(block["capability"]))["capability_id"]
        except (ValueError, TypeError, KeyError):
            raise web.HTTPForbidden(text="invalid requester capability")
        if not isinstance(capability_id, str) or not isinstance(grant, str):
            raise web.HTTPForbidden(text="invalid requester capability")
        request = {
            "schema": "chutes.chutefs-requester-request",
            "version": 1,
            "server_id": server_id,
            "storage_cert_pubkey_hash": storage_spki,
            "volume_id": body.get("volume_id"),
            "object_id": body.get("object_id"),
            "generation": body.get("generation"),
            "grant_sha256": hashlib.sha256(grant.encode("utf-8")).hexdigest(),
            "capability_id": capability_id,
            "ts": int(time.time()),
        }
        leaf = serialization.load_pem_private_key(self.key, password=None)
        certificate = self.cert.decode("ascii") if isinstance(self.cert, bytes) else self.cert
        body["requester"] = {"capability": block["capability"], "certificate": certificate,
                             "request": sign_document(request, leaf).model_dump(mode="json")}
        return json.dumps(body, separators=(",", ":")).encode()

    async def seal(self, operation: dict) -> dict:
        """Seal the placement's network at activation (the atomic ``native_network`` table swap). In
        the sealed restricted state every connection the workload opened before activation is cut;
        a sealed placement never reopens.
        """
        if any(operation.get(key) != value for key, value in self.identity.items()) or operation.get("policy_sha256") != self.digest:
            raise RuntimeError("egress seal names another placement or policy")
        operation_id = operation.get("operation_id")
        if not isinstance(operation_id, str) or not _SAFE_ID.fullmatch(operation_id):
            raise RuntimeError("invalid seal operation identity")
        if self.seal_operation not in (None, operation_id) or self.state == "closed":
            raise RuntimeError("conflicting egress seal operation")
        self.seal_operation = operation_id
        self.state = "sealing"  # Never transition back to initializing after this point.
        await self._install_network_policy(sealed=True)
        self.state = "sealed"
        return {"status": "ok", **self.identity, "operation_id": operation_id,
                "policy_sha256": self.digest, "egress_state": "sealed"}

    async def _install_network_policy(self, *, sealed: bool) -> None:
        from chutes_agent.native_network import network_policy, verify_network_policy
        expected = network_policy(
            self.table,
            self.bridge,
            self.identity_digest,
            self.digest,
            self.policy,
            sealed=sealed,
            overlay_iface=getattr(self, "overlay_iface", "wg0"),
            endpoint_isolated=self.endpoint_isolated,
            subnet=self._placement_subnet(),
            prod_compat=self._prod_compat_address(),
        )
        await self._command(["nft", "-j", "-f", "-"],
                            input_bytes=json.dumps(expected).encode())
        installed = json.loads(await self._command(
            ["nft", "-j", "list", "table", "inet", self.table]))
        verify_network_policy(expected, installed)

    async def observe(self) -> dict:
        from chutes_agent.native_network import (
            external_egress,
            network_policy,
            verify_network_policy,
        )
        if self.state not in {"initializing", "sealed"} or self.web_runner is None or not self.web_runner.sites:
            raise RuntimeError("placement relay is not ready")
        if not getattr(self, "prod_compat", False) and not await self._gate_is_active():
            # A dead gate turns the deployment ack into an error and telemetry into
            # egress_policy_verified: false (forced drain).
            raise RuntimeError("placement ingress gate is not active")
        expected = network_policy(
            self.table,
            self.bridge,
            self.identity_digest,
            self.digest,
            self.policy,
            sealed=self.state == "sealed",
            overlay_iface=getattr(self, "overlay_iface", "wg0"),
            endpoint_isolated=self.endpoint_isolated,
            subnet=self._placement_subnet(),
            prod_compat=self._prod_compat_address(),
        )
        installed = json.loads(await self._command(["nft", "-j", "list", "table", "inet", self.table]))
        verify_network_policy(expected, installed)
        return {
            "relay_state": self.state,
            "egress_policy_sha256": self.digest,
            "policy_verified": True,
            # The verified table's own answer: may the workload open an outbound connection now?
            # (A prod-compat table always lets it reach the allow-listed hosts.)
            "external_egress": getattr(self, "prod_compat", False) or external_egress(
                self.policy,
                sealed=self.state == "sealed",
                endpoint_isolated=self.endpoint_isolated,
            ),
        }

    def _prod_compat_address(self):
        if not getattr(self, "prod_compat", False):
            return None
        if self.container_address is None:
            raise RuntimeError("placement network has no fixed container address")
        return self.container_address

    async def close(self, *, container_absent: bool) -> None:
        if not container_absent:
            raise RuntimeError("cannot remove egress custody before authoritative container absence")
        # The ingress gate first: stopped and its credentials removed before the relay's own
        # sessions and TLS contexts go; a failed stop raises after the removal.
        await stop_gate(self.identity_digest[:9], self.run)
        self.gate_unit = None
        self.state = "closed"
        if self.web_runner:
            await self.web_runner.cleanup()
        if self.http:
            await self.http.close()
        self.peers.clear()
        self.mount_metadata_peers.clear()
        self.mount_authorizations.clear()
        self.cert = self.key = self.issuer = b""
        self.context = None
        await cleanup_abandoned(self.identity, self.run)
