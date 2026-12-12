"""Measured ingress gate: the only listener in front of a placement's workload ports.

One sandboxed unit per placement (``chutes-ingress-gate@<d9>.service``) serves TLS with the
placement's measured leaf G and listens on the signed primary and logging ports. It forwards a
request to the container (TLS pinned to leaf W, upstream socket bound to the placement bridge) only
after verifying the validator's instance-bound v3 signature from the request head; a source address
grants nothing. The logging listener has no upstream for encrypted images and isolated endpoints.
The gate never restarts: a restart would empty its nonce cache, so its loss retires the placement.

TLS and HTTP/1.1 are implemented here over ``ssl.SSLObject`` with a 32 KiB read buffer per
connection (asyncio's TLS transport uses 256 KiB). Every pre-authentication resource has a
gate-wide cap, a per-source quota and a hold-time bound; at a cap the gate refuses and keeps
running. Rejections log the reason and header names only.
"""

from __future__ import annotations

import asyncio
import collections
import hashlib
import heapq
import ipaddress
import json
import logging
import os
import re
import shutil
import signal
import socket
import ssl
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from urllib.parse import unquote

from cryptography import x509
from cryptography.hazmat.primitives import serialization
from chutes_guest_common.sig import (
    SIG_VERSION_V3,
    V3_BODY_SHA256_HEADER,
    V3_NONCE_RE,
    build_v3_instance_message,
    verify_v3_instance_signature,
)

LOGGER = logging.getLogger("chutes_agent.ingress_gate")

CONFIG_SCHEMA = "chutes.ingress-gate-config.v1"
CONFIG_KEYS = frozenset(
    {
        "schema",
        "config_id",
        "listeners",
        "upstream_host",
        "upstream_interface",
        "container_leaf_certificate",
        "validator_ss58",
        "miner_ss58",
    }
)
# The credential directory the relay writes (0700 root) and the unit loads with LoadCredential=.
GATE_CREDENTIAL_ROOT = Path("/run/chutes-ingress-gate")
GATE_UNIT_TEMPLATE = "chutes-ingress-gate@{}.service"
CREDENTIAL_FILES = ("gate.key", "gate.crt", "gate.json")
# The container ports the workload's SDK serves: primary -> 8000, logging -> 8001.
UPSTREAM_PORTS = (8000, 8001)

# --- limits (measured code, never configuration) -----------------------------------------------------
READ_BUFFER_BYTES = 32 * 1024
CLIENT_HELLO_MAX_BYTES = 8 * 1024
MAX_RECORD_PAYLOAD = 2**14 + 256
MAX_CONNECTIONS = 2048
MAX_UNAUTHENTICATED_PER_SOURCE = 256
HANDSHAKE_DEADLINE_SECONDS = 10.0
FIRST_HEAD_DEADLINE_SECONDS = 10.0
HEAD_DEADLINE_SECONDS = 10.0
KEEPALIVE_SECONDS = 75.0
BODY_IDLE_SECONDS = 30.0
MAX_LINE_BYTES = 16 * 1024
MAX_FIELDS = 128
MAX_HEAD_BYTES = 64 * 1024
HEAD_BUDGET_BYTES = 32 * 1024 * 1024
HEAD_QUOTA_PER_SOURCE = 4 * 1024 * 1024
VERIFIED_SLOTS = (320, 64)
BODY_BUDGET_BYTES = 256 * 1024 * 1024
MAX_BODY_BYTES = 256 * 1024 * 1024
NONCE_CACHE_MAX = 1_048_576
NONCE_MAX_AGE_SECONDS = 540
NONCE_FUTURE_SECONDS = 5
REQUEST_BUFFER_BUDGET = 64 * 1024
UPSTREAM_CHUNK_BYTES = 16 * 1024
CLIENT_RCVBUF = 32 * 1024
CLIENT_SNDBUF = 64 * 1024
UPSTREAM_SOCKBUF = 32 * 1024
REFUSAL_FLUSH_SECONDS = 0.1
UPSTREAM_CONNECT_SECONDS = 30.0
LISTEN_BACKLOG = 1024
RETRY_AFTER_SECONDS = "1"
LOG_WINDOW_SECONDS = 1.0

SIG_VERSION_HEADER = "x-chutes-sig-version"
VALIDATOR_HEADER = "x-chutes-validator"
MINER_HEADER = "x-chutes-miner"
NONCE_HEADER = "x-chutes-nonce"
SIGNATURE_HEADER = "x-chutes-signature"
BODY_SHA256_HEADER = V3_BODY_SHA256_HEADER.lower()
SIGNATURE_HEADERS = (
    SIG_VERSION_HEADER,
    VALIDATOR_HEADER,
    MINER_HEADER,
    NONCE_HEADER,
    SIGNATURE_HEADER,
    BODY_SHA256_HEADER,
)
HOP_BY_HOP = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-connection",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
        "content-length",
    }
)
PRIVATE_SOURCE_PATHS = ("/_metrics", "/_conn_stats")
REFUSED_METHODS = frozenset({"CONNECT", "TRACE", "PRI"})

_SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
# A Linux interface name (IFNAMSIZ: at most 15 bytes).
_INTERFACE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,14}")
_SS58 = re.compile(r"[1-9A-HJ-NP-Za-km-z]{46,48}")
_NONCE = re.compile(V3_NONCE_RE)
_SIGNATURE = re.compile(r"[0-9a-f]{128}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_TOKEN = re.compile(rb"[!#$%&'*+.^_`|~0-9A-Za-z-]+")
_DIGITS = re.compile(rb"[0-9]{1,15}")
_REASONS = {
    400: "Bad Request",
    401: "Unauthorized",
    403: "Forbidden",
    405: "Method Not Allowed",
    408: "Request Timeout",
    411: "Length Required",
    413: "Content Too Large",
    417: "Expectation Failed",
    431: "Request Header Fields Too Large",
    502: "Bad Gateway",
    503: "Service Unavailable",
    505: "HTTP Version Not Supported",
}

# TLS record content types (RFC 8446 section 5.1).
_CHANGE_CIPHER_SPEC, _ALERT, _HANDSHAKE, _APPLICATION_DATA = 20, 21, 22, 23
_CLIENT_HELLO = 1


class GateRefusal(Exception):
    """A request refused at the gate: an HTTP status, a reason name for the log, header names."""

    def __init__(self, status: int, reason: str, names: tuple[str, ...] = ()):
        super().__init__(reason)
        self.status = status
        self.reason = reason
        self.names = names


@dataclass(frozen=True)
class GateConfig:
    config_id: str
    # (listen port, container port); the logging listener's container port is None when the
    # gate forwards nothing there (an owner-encrypted image).
    listeners: tuple[tuple[int, Optional[int]], ...]
    upstream_host: str
    upstream_interface: str
    container_leaf_pem: str
    container_leaf_der: bytes
    container_leaf_spki_sha256: str
    validator_ss58: str
    miner_ss58: str
    certificate_path: Path
    key_path: Path


# --- credentials (written by the relay, loaded by the unit) -----------------------------------------


def gate_unit(digest9: str) -> str:
    return GATE_UNIT_TEMPLATE.format(_digest9(digest9))


def _digest9(digest9: str) -> str:
    if not isinstance(digest9, str) or not re.fullmatch(r"[0-9a-f]{9}", digest9):
        raise ValueError("gate instance must be a 9-hex placement digest prefix")
    return digest9


def upstream_interface(digest9: str) -> str:
    """The placement's bridge (``chutes_agent.egress.placement_names``), the gate's upstream interface."""

    return "podman" + _digest9(digest9)


def gate_config_document(
    *,
    config_id: str,
    primary_port: int,
    logging_port: int,
    upstream_host: str,
    container_leaf_certificate: str,
    validator_ss58: str,
    miner_ss58: str,
    forward_logging: bool,
) -> dict:
    """The ``chutes.ingress-gate-config.v1`` document the relay writes as ``gate.json``. With
    ``forward_logging`` False the logging listener's ``upstream_port`` is null and refuses every request.
    """

    return {
        "schema": CONFIG_SCHEMA,
        "config_id": config_id,
        "listeners": [
            {"port": primary_port, "upstream_port": UPSTREAM_PORTS[0]},
            {
                "port": logging_port,
                "upstream_port": UPSTREAM_PORTS[1] if forward_logging is True else None,
            },
        ],
        "upstream_host": upstream_host,
        "container_leaf_certificate": container_leaf_certificate,
        "validator_ss58": validator_ss58,
        "miner_ss58": miner_ss58,
    }


def _write_private(path: Path, payload: bytes) -> None:
    descriptor = os.open(
        path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600
    )
    try:
        os.fchmod(descriptor, 0o600)
        view = memoryview(payload)
        while view:
            written = os.write(descriptor, view)
            view = view[written:]
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def write_gate_credentials(
    digest9: str, *, key_pem: bytes, cert_pem: bytes, config: dict
) -> Path:
    """Write ``gate.key`` (PKCS#8), ``gate.crt`` and ``gate.json`` (``config`` plus the placement
    bridge as ``upstream_interface``), each 0600 in a fresh 0700 directory; an existing directory
    raises ``FileExistsError``.
    """

    root = Path(GATE_CREDENTIAL_ROOT)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(root, 0o700)
    directory = root / _digest9(digest9)
    directory.mkdir(mode=0o700)
    try:
        os.chmod(directory, 0o700)
        key = serialization.load_pem_private_key(key_pem, password=None)
        pkcs8 = key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
        _write_private(directory / "gate.key", pkcs8)
        _write_private(directory / "gate.crt", cert_pem)
        document = {**config, "upstream_interface": upstream_interface(digest9)}
        _write_private(
            directory / "gate.json",
            json.dumps(document, sort_keys=True, separators=(",", ":")).encode("ascii"),
        )
    except BaseException:
        shutil.rmtree(directory, ignore_errors=True)
        raise
    return directory


def remove_gate_credentials(digest9: str) -> None:
    """Remove one placement's credential directory; an absent directory counts as removed."""

    directory = Path(GATE_CREDENTIAL_ROOT) / _digest9(digest9)
    try:
        shutil.rmtree(directory)
    except FileNotFoundError:
        pass


def sweep_gate_credentials() -> list[str]:
    """Remove every credential directory under the root (agent start); returns the removed names."""

    root = Path(GATE_CREDENTIAL_ROOT)
    removed = []
    try:
        entries = sorted(root.iterdir())
    except FileNotFoundError:
        return removed
    for entry in entries:
        try:
            if entry.is_dir() and not entry.is_symlink():
                shutil.rmtree(entry)
            else:
                entry.unlink()
        except FileNotFoundError:
            continue
        removed.append(entry.name)
    return removed


# --- strict configuration loader -------------------------------------------------------------------


def _single_certificate(pem: str) -> x509.Certificate:
    begin, end = "-----BEGIN CERTIFICATE-----", "-----END CERTIFICATE-----"
    if (
        not isinstance(pem, str)
        or pem.count("-----BEGIN ") != 1
        or pem.count("-----END ") != 1
    ):
        raise ValueError("certificate PEM must hold exactly one certificate")
    start, stop = pem.find(begin), pem.find(end)
    if (
        start < 0
        or stop < start
        or pem[:start].strip()
        or pem[stop + len(end) :].strip()
    ):
        raise ValueError(
            "certificate PEM must hold exactly one certificate and nothing else"
        )
    certificates = x509.load_pem_x509_certificates(pem.encode("ascii"))
    if len(certificates) != 1:
        raise ValueError("certificate PEM must hold exactly one certificate")
    return certificates[0]


def _spki_sha256(certificate: x509.Certificate) -> str:
    return hashlib.sha256(
        certificate.public_key().public_bytes(
            serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo
        )
    ).hexdigest()


def _port(value) -> int:
    if type(value) is not int or not 1 <= value <= 65535:
        raise ValueError("listener ports must be integers 1..65535")
    return value


def load_config(directory: Path) -> GateConfig:
    """Strictly load ``gate.json`` and the TLS identity from ``directory`` (``$CREDENTIALS_DIRECTORY``);
    any deviation from the exact schema, listener set, addresses or key pair raises ``ValueError``.
    """

    directory = Path(directory)
    document = json.loads((directory / "gate.json").read_text(encoding="ascii"))
    if not isinstance(document, dict) or set(document) != CONFIG_KEYS:
        raise ValueError("gate configuration keys differ from the schema")
    if document["schema"] != CONFIG_SCHEMA:
        raise ValueError("unsupported gate configuration schema")
    config_id = document["config_id"]
    if not isinstance(config_id, str) or not _SAFE_ID.fullmatch(config_id):
        raise ValueError("invalid placement config id")
    listeners = document["listeners"]
    if not isinstance(listeners, list) or len(listeners) != 2:
        raise ValueError("the gate serves exactly the signed primary and logging ports")
    parsed = []
    for index, (entry, upstream) in enumerate(zip(listeners, UPSTREAM_PORTS)):
        if not isinstance(entry, dict) or set(entry) != {"port", "upstream_port"}:
            raise ValueError("invalid listener entry")
        if index == 1 and entry["upstream_port"] is None:
            # An owner-encrypted image's logging listener forwards nothing.
            parsed.append((_port(entry["port"]), None))
            continue
        if _port(entry["upstream_port"]) != upstream:
            raise ValueError(
                "listener upstream ports must be the primary 8000 and logging 8001"
            )
        parsed.append((_port(entry["port"]), upstream))
    if parsed[0][0] == parsed[1][0]:
        raise ValueError("the primary and logging listeners must differ")
    upstream_host = document["upstream_host"]
    try:
        address = ipaddress.IPv4Address(upstream_host)
    except (ipaddress.AddressValueError, ValueError, TypeError) as exc:
        raise ValueError("upstream host must be an IPv4 literal") from exc
    if str(address) != upstream_host:
        raise ValueError("upstream host must be a canonical IPv4 literal")
    interface = document["upstream_interface"]
    if not isinstance(interface, str) or not _INTERFACE.fullmatch(interface):
        raise ValueError("upstream interface must be a network interface name")
    for name in ("validator_ss58", "miner_ss58"):
        value = document[name]
        if not isinstance(value, str) or not _SS58.fullmatch(value):
            raise ValueError(f"invalid {name}")
    leaf_pem = document["container_leaf_certificate"]
    leaf = _single_certificate(leaf_pem)
    certificate_path, key_path = directory / "gate.crt", directory / "gate.key"
    gate_certificate = _single_certificate(certificate_path.read_text(encoding="ascii"))
    key = serialization.load_pem_private_key(key_path.read_bytes(), password=None)
    public = key.public_key().public_bytes(
        serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo
    )
    if public != gate_certificate.public_key().public_bytes(
        serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo
    ):
        raise ValueError("gate.key does not match gate.crt")
    if gate_certificate.public_bytes(serialization.Encoding.DER) == leaf.public_bytes(
        serialization.Encoding.DER
    ):
        raise ValueError("the gate never serves the container leaf")
    return GateConfig(
        config_id=config_id,
        listeners=tuple(parsed),
        upstream_host=upstream_host,
        upstream_interface=interface,
        container_leaf_pem=leaf.public_bytes(serialization.Encoding.PEM).decode(
            "ascii"
        ),
        container_leaf_der=leaf.public_bytes(serialization.Encoding.DER),
        container_leaf_spki_sha256=_spki_sha256(leaf),
        validator_ss58=document["validator_ss58"],
        miner_ss58=document["miner_ss58"],
        certificate_path=certificate_path,
        key_path=key_path,
    )


def _load_verifier(config: GateConfig) -> None:
    """Import the sr25519 verifier before any socket is bound (a missing package fails start)."""

    verify_v3_instance_signature(
        config.validator_ss58, "chutes-ingress-gate-start", "00" * 64
    )


# --- module helpers ----------------------------------------------------------------------------------


def _set_socket_buffers(sock, rcvbuf: int, sndbuf: int) -> None:
    """The one socket-buffer helper: fixed kernel buffers (no autotuning) for every gate socket."""

    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, rcvbuf)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, sndbuf)


def _bind_to_interface(sock, interface: str) -> None:
    """Bind a socket to one interface: whatever route the host installs for the peer's address,
    its packets leave by that interface and only packets that arrived on it reach the socket.
    """

    sock.setsockopt(
        socket.SOL_SOCKET, socket.SO_BINDTODEVICE, interface.encode("ascii")
    )


def _feed_engine(connection, data: bytes) -> None:
    """The one engine-feeding helper of the validator leg: whole TLS records only."""

    connection._tls_in.write(data)


async def _close_connection(connection, *, abortive: bool) -> None:
    """The one close helper: hand any refusal to the kernel (at most 100 ms), then close. Without an
    authenticated request the close is abortive (zero ``SO_LINGER``), so no socket lingers.
    """

    transport = connection.transport
    if transport is None or transport.is_closing():
        return
    deadline = time.monotonic() + REFUSAL_FLUSH_SECONDS
    while transport.get_write_buffer_size() and time.monotonic() < deadline:
        await asyncio.sleep(0.005)
    if transport.is_closing():
        return
    if abortive:
        sock = transport.get_extra_info("socket")
        if sock is not None:
            try:
                sock.setsockopt(
                    socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0)
                )
            except OSError:
                pass
        transport.abort()
    else:
        transport.close()


def _sd_notify(message: bytes) -> None:
    """``sd_notify`` written by hand: one datagram to ``$NOTIFY_SOCKET`` (no systemd binding)."""

    address = os.environ.get("NOTIFY_SOCKET")
    if not address:
        return
    if address.startswith("@"):
        address = "\0" + address[1:]
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as notify:
        notify.connect(address)
        notify.sendall(message)


# --- state -------------------------------------------------------------------------------------------


class _NonceCache:
    """Time-bucketed single-use nonces: one set of 64-bit keys per nonce second (O(1) amortised).

    A bucket is dropped only once its second can no longer pass the freshness window, so an
    unexpired nonce is never evicted; a full cache refuses (503) instead.
    """

    def __init__(self) -> None:
        self._buckets: dict[int, set[int]] = {}
        self._order: list[int] = []
        self.size = 0

    @staticmethod
    def key(validator: str, nonce: str) -> int:
        digest = hashlib.blake2b(f"{validator}:{nonce}".encode("utf-8"), digest_size=8)
        return int.from_bytes(digest.digest(), "big")

    def prune(self, now: int) -> None:
        while self._order and self._order[0] <= now - NONCE_MAX_AGE_SECONDS:
            second = heapq.heappop(self._order)
            self.size -= len(self._buckets.pop(second, ()))

    def seen(self, key: int, second: int) -> bool:
        return key in self._buckets.get(second, ())

    def consume(self, key: int, second: int) -> Optional[bool]:
        """True when recorded, False when already used, None when the cache is full."""

        bucket = self._buckets.get(second)
        if bucket is not None and key in bucket:
            return False
        if self.size >= NONCE_CACHE_MAX:
            return None
        if bucket is None:
            bucket = self._buckets[second] = set()
            heapq.heappush(self._order, second)
        bucket.add(key)
        self.size += 1
        return True


class _RefusalLog:
    """At most one journal line per refusal reason per second, carrying the count; names only."""

    def __init__(self, loop) -> None:
        self._loop = loop
        self._pending: dict[str, list] = {}

    def record(self, reason: str, names: tuple[str, ...]) -> None:
        entry = self._pending.get(reason)
        if entry is None:
            self._pending[reason] = [1, set(names)]
            self._loop.call_later(LOG_WINDOW_SECONDS, self._flush, reason)
        else:
            entry[0] += 1
            entry[1].update(names)

    def _flush(self, reason: str) -> None:
        count, names = self._pending.pop(reason, (0, set()))
        if count:
            LOGGER.warning(
                "ingress gate refused %d request(s): %s; header names: %s",
                count,
                reason,
                ",".join(sorted(names)) or "-",
            )

    def flush_all(self) -> None:
        for reason in list(self._pending):
            self._flush(reason)


class Gate:
    """The running gate: configuration, TLS contexts and every gate-wide pool."""

    def __init__(
        self, config: GateConfig, upstream_ports: Optional[tuple[int, int]] = None
    ):
        self.config = config
        self.loop = asyncio.get_running_loop()
        self.upstream_ports = tuple(
            upstream_ports or (port for _listen, port in config.listeners)
        )
        # Per listener: whether the gate forwards at all, from the configuration alone.
        self.forwarding = tuple(port is not None for _listen, port in config.listeners)
        server = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        server.minimum_version = ssl.TLSVersion.TLSv1_3
        server.verify_mode = ssl.CERT_NONE
        server.num_tickets = 0
        server.set_alpn_protocols(["http/1.1"])
        server.load_cert_chain(str(config.certificate_path), str(config.key_path))
        self.server_context = server
        upstream = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        upstream.check_hostname = False
        upstream.verify_mode = ssl.CERT_REQUIRED
        upstream.load_verify_locations(cadata=config.container_leaf_pem)
        upstream.verify_flags |= ssl.VERIFY_X509_PARTIAL_CHAIN
        self.upstream_context = upstream
        self.connections = 0
        self.unauthenticated_by_source: dict[str, int] = {}
        self.head_bytes = 0
        self.head_bytes_by_source: dict[str, int] = {}
        self.slots = [0, 0]
        self.body_reserved = 0
        self.nonces = _NonceCache()
        self.refusals = _RefusalLog(self.loop)
        self.live: set = set()
        self.servers: list = []

    # Pools; every method returns False/None instead of raising when a cap is reached.
    def admit(self, source: str) -> bool:
        if self.connections >= MAX_CONNECTIONS:
            return False
        if (
            self.unauthenticated_by_source.get(source, 0)
            >= MAX_UNAUTHENTICATED_PER_SOURCE
        ):
            return False
        self.connections += 1
        self.unauthenticated_by_source[source] = (
            self.unauthenticated_by_source.get(source, 0) + 1
        )
        return True

    def authenticated(self, source: str) -> None:
        count = self.unauthenticated_by_source.get(source, 0) - 1
        if count > 0:
            self.unauthenticated_by_source[source] = count
        else:
            self.unauthenticated_by_source.pop(source, None)

    def release_connection(self, source: str, unauthenticated: bool) -> None:
        self.connections -= 1
        if unauthenticated:
            self.authenticated(source)

    def charge_head(self, source: str, count: int) -> bool:
        if self.head_bytes + count > HEAD_BUDGET_BYTES:
            return False
        if self.head_bytes_by_source.get(source, 0) + count > HEAD_QUOTA_PER_SOURCE:
            return False
        self.head_bytes += count
        self.head_bytes_by_source[source] = (
            self.head_bytes_by_source.get(source, 0) + count
        )
        return True

    def release_head(self, source: str, count: int) -> None:
        if not count:
            return
        self.head_bytes -= count
        left = self.head_bytes_by_source.get(source, 0) - count
        if left > 0:
            self.head_bytes_by_source[source] = left
        else:
            self.head_bytes_by_source.pop(source, None)

    def take_slot(self, listener: int) -> bool:
        if self.slots[listener] >= VERIFIED_SLOTS[listener]:
            return False
        self.slots[listener] += 1
        return True

    def release_slot(self, listener: int) -> None:
        self.slots[listener] -= 1

    def reserve_body(self, count: int) -> bool:
        if self.body_reserved + count > BODY_BUDGET_BYTES:
            return False
        self.body_reserved += count
        return True

    def release_body(self, count: int) -> None:
        self.body_reserved -= count


CURRENT_GATE: Optional[Gate] = None


# --- the validator leg -------------------------------------------------------------------------------


class _Request:
    __slots__ = (
        "method",
        "target",
        "headers",
        "length",
        "digest",
        "has_length",
        "close_after",
        "listener",
    )

    def __init__(
        self, method, target, headers, length, digest, has_length, close_after, listener
    ):
        self.method = method
        self.target = target
        self.headers = headers
        self.length = length
        self.digest = digest
        self.has_length = has_length
        self.close_after = close_after
        self.listener = listener


class _ClientConnection(asyncio.BufferedProtocol):
    """One validator-leg connection: record parser, TLS engine, bounded head reader, forwarding."""

    def __init__(self, gate: Gate, listener: int):
        self.gate = gate
        self.listener = listener
        self.transport = None
        self.source = ""
        self.admitted = False
        self.unauthenticated = True
        self.ever_authenticated = False
        self.closed = False
        self._buf: Optional[bytearray] = None
        self._len = 0
        self._held = 0
        self._scan_at = -1
        self._scanned = 0
        self._hs_header = bytearray()
        self._hs_remaining = 0
        self._tls_in = self._tls_out = self._tls = None
        self._handshaken = False
        self._state = "handshake"
        self._timer = None
        self._head = bytearray()
        self._head_charged = 0
        self._line_start = 0
        self._search_from = 0
        self._fields = 0
        self._request: Optional[_Request] = None
        self._body: collections.deque = collections.deque()
        self._body_bytes = 0
        self._body_hash = None
        self._reserved = 0
        self._slot = False
        self._forward_task = None
        self._upstream = None
        self._writable = asyncio.Event()
        self._writable.set()

    # asyncio protocol --------------------------------------------------------------------------------
    def connection_made(self, transport) -> None:
        self.transport = transport
        peer = transport.get_extra_info("peername") or ("", 0)
        self.source = str(peer[0])
        if not self.gate.admit(self.source):
            self.closed = True
            self._abort_now()
            return
        self.admitted = True
        self.gate.live.add(self)
        sock = transport.get_extra_info("socket")
        if sock is not None:
            _set_socket_buffers(sock, CLIENT_RCVBUF, CLIENT_SNDBUF)
        transport.set_write_buffer_limits(
            high=REQUEST_BUFFER_BUDGET - UPSTREAM_CHUNK_BYTES, low=0
        )
        self._buf = bytearray(READ_BUFFER_BYTES)
        self._tls_in, self._tls_out = ssl.MemoryBIO(), ssl.MemoryBIO()
        self._tls = self.gate.server_context.wrap_bio(
            self._tls_in, self._tls_out, server_side=True
        )
        self._arm(HANDSHAKE_DEADLINE_SECONDS, "handshake deadline")

    def get_buffer(self, sizehint: int):
        if self.closed or self._buf is None:
            return memoryview(bytearray(4096))
        if self._len >= len(self._buf):
            # A held record set that does not fit the read buffer: close at once.
            self._refuse_close("record set exceeds the read buffer")
            return memoryview(bytearray(4096))
        return memoryview(self._buf)[self._len :]

    def buffer_updated(self, nbytes: int) -> None:
        if self.closed or self._buf is None:
            return
        self._len += nbytes
        try:
            self._parse_records()
        except GateRefusal as refusal:
            self._refuse_close(refusal.reason)

    def eof_received(self):
        self._shutdown()
        return False

    def connection_lost(self, exc) -> None:
        self._shutdown()

    def pause_writing(self) -> None:
        self._writable.clear()
        if self._upstream is not None:
            self._upstream.client_paused(True)

    def resume_writing(self) -> None:
        self._writable.set()
        if self._upstream is not None:
            self._upstream.client_paused(False)

    # timers ------------------------------------------------------------------------------------------
    def _arm(self, seconds: float, reason: str) -> None:
        self._disarm()
        self._timer = self.gate.loop.call_later(seconds, self._expire, reason)

    def _disarm(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def _expire(self, reason: str) -> None:
        self._timer = None
        if self.closed:
            return
        if self._state == "body":
            self._refuse(GateRefusal(408, reason))
        else:
            self.gate.refusals.record(reason, ())
            self._close(abortive=not self.ever_authenticated)

    # TLS record parser (validator leg only) ----------------------------------------------------------
    def _parse_records(self) -> None:
        buf = self._buf
        pos = self._held
        while pos + 5 <= self._len:
            content_type = buf[pos]
            length = (buf[pos + 3] << 8) | buf[pos + 4]
            if length > MAX_RECORD_PAYLOAD:
                raise GateRefusal(400, "oversized TLS record")
            if content_type not in (
                _CHANGE_CIPHER_SPEC,
                _ALERT,
                _HANDSHAKE,
                _APPLICATION_DATA,
            ):
                raise GateRefusal(400, "unknown TLS record type")
            if content_type != _HANDSHAKE and (
                self._held or self._hs_header or self._hs_remaining
            ):
                # RFC 8446 section 5.1: no other record type inside a split handshake message (a
                # held-back header included).
                raise GateRefusal(
                    400, "record interleaved with a split handshake message"
                )
            available = min(length, self._len - pos - 5)
            if content_type == _HANDSHAKE:
                if length == 0:
                    raise GateRefusal(400, "zero-length handshake record")
                if self._scan_at != pos:
                    self._scan_at, self._scanned = pos, 0
                if available > self._scanned:
                    start = pos + 5 + self._scanned
                    self._consume_handshake(buf[start : pos + 5 + available])
                    self._scanned = available
                if self._held and not self._hs_header:
                    # The completing header bytes arrived and were checked: feed the held records
                    # before this record completes (bounded hold-back).
                    pos -= self._feed_held()
                    if self.closed:
                        return
            if available < length:
                break
            end = pos + 5 + length
            if content_type == _HANDSHAKE and self._hs_header:
                # This record ends inside a handshake message header: hold it back unfed.
                self._held = end
                self._scan_at, self._scanned = -1, 0
                pos = end
                continue
            _feed_engine(self, bytes(buf[pos:end]))
            self._scan_at, self._scanned = -1, 0
            self._compact(end)
            pos = 0
            self._drive()
            if self.closed:
                return

    def _feed_held(self) -> int:
        held = self._held
        _feed_engine(self, bytes(self._buf[:held]))
        self._held = 0
        if self._scan_at >= 0:
            self._scan_at -= held
        self._compact(held)
        self._drive()
        return held

    def _compact(self, upto: int) -> None:
        remaining = self._len - upto
        if remaining:
            self._buf[:remaining] = self._buf[upto : self._len]
        self._len = remaining

    def _consume_handshake(self, data) -> None:
        index, size = 0, len(data)
        while index < size:
            if self._hs_remaining:
                take = min(self._hs_remaining, size - index)
                self._hs_remaining -= take
                index += take
                continue
            take = min(4 - len(self._hs_header), size - index)
            self._hs_header += data[index : index + take]
            index += take
            if len(self._hs_header) == 4:
                message_type = self._hs_header[0]
                length = int.from_bytes(self._hs_header[1:4], "big")
                self._hs_header.clear()
                if message_type != _CLIENT_HELLO:
                    raise GateRefusal(
                        400, "plaintext handshake message other than ClientHello"
                    )
                if length > CLIENT_HELLO_MAX_BYTES:
                    raise GateRefusal(400, "ClientHello exceeds its bound")
                self._hs_remaining = length

    # TLS engine ---------------------------------------------------------------------------------------
    def _flush(self) -> None:
        pending = self._tls_out.read()
        if pending and self.transport is not None and not self.transport.is_closing():
            self.transport.write(pending)

    def _drive(self) -> None:
        if self.closed:
            return
        if not self._handshaken:
            try:
                self._tls.do_handshake()
                self._handshaken = True
            except ssl.SSLWantReadError:
                pass
            except (ssl.SSLError, OSError, ValueError):
                self._flush()
                self._close(abortive=True)
                return
            self._flush()
            if not self._handshaken:
                return
            self._state = "await_head"
            self._arm(FIRST_HEAD_DEADLINE_SECONDS, "first request head deadline")
        while not self.closed:
            try:
                chunk = self._tls.read(16384)
            except ssl.SSLWantReadError:
                break
            except ssl.SSLZeroReturnError:
                # The peer's close_notify: answer it, then close.
                self._close(abortive=not self.ever_authenticated)
                return
            except (ssl.SSLError, OSError, ValueError):
                self._close(abortive=True)
                return
            if not chunk:
                # SSLObject.read answers b"" once the peer's close_notify arrived.
                self._close(abortive=not self.ever_authenticated)
                return
            try:
                self._on_plaintext(chunk)
            except GateRefusal as refusal:
                self._refuse(refusal)
                return
        self._flush()

    def _send(self, data: bytes) -> None:
        if self.closed or self.transport is None or self.transport.is_closing():
            return
        self._tls.write(data)
        self._flush()

    # HTTP/1.1 (the gate's own bounded reader) --------------------------------------------------------
    def _on_plaintext(self, chunk: bytes) -> None:
        if self._state == "await_head":
            # The first head keeps the deadline armed at the handshake's end.
            self._state = "head"
            self._start_head()
        elif self._state == "keepalive":
            # A later head: within HEAD_DEADLINE_SECONDS of its first byte.
            self._state = "head"
            self._arm(HEAD_DEADLINE_SECONDS, "request head deadline")
            self._start_head()
        if self._state == "head":
            self._feed_head(chunk)
        elif self._state == "body":
            self._feed_body(chunk)
        elif self._state == "forward":
            # Bytes of a next request before the previous response completed: no pipelining;
            # the response in flight is cut, never interleaved with a status line.
            self.gate.refusals.record("pipelined request", ())
            self._close(abortive=not self.ever_authenticated)
        else:
            raise GateRefusal(400, "pipelined request")

    def _start_head(self) -> None:
        self._head = bytearray()
        self._line_start = 0
        self._search_from = 0
        self._fields = -1

    def _charge(self, count: int) -> None:
        if not self.gate.charge_head(self.source, count):
            raise GateRefusal(503, "head budget exhausted")
        self._head_charged += count

    def _release_head(self) -> None:
        self.gate.release_head(self.source, self._head_charged)
        self._head_charged = 0

    def _feed_head(self, chunk: bytes) -> None:
        self._charge(len(chunk))
        self._head += chunk
        head = self._head
        while True:
            index = head.find(b"\r\n", self._search_from)
            if index < 0:
                if len(head) - self._line_start > MAX_LINE_BYTES:
                    raise GateRefusal(431, "request line or field too long")
                self._search_from = max(self._line_start, len(head) - 1)
                break
            if index - self._line_start > MAX_LINE_BYTES:
                raise GateRefusal(431, "request line or field too long")
            if index == self._line_start and self._fields >= 0:
                end = index + 2
                if end > MAX_HEAD_BYTES:
                    raise GateRefusal(431, "request head too large")
                rest = bytes(head[end:])
                self._request_head(bytes(head[: index - 2]), rest)
                return
            self._fields += 1
            if self._fields > MAX_FIELDS:
                raise GateRefusal(431, "too many header fields")
            self._line_start = self._search_from = index + 2
        if len(head) > MAX_HEAD_BYTES:
            raise GateRefusal(431, "request head too large")

    def _request_head(self, head: bytes, rest: bytes) -> None:
        self._disarm()
        if not self.gate.forwarding[self.listener]:
            # A logging listener without upstream refuses every request before reading its signature.
            raise GateRefusal(
                403, "logging port closed for an encrypted image or isolated endpoint"
            )
        request = self._parse_head(head)
        self._head = bytearray()
        self._authenticate(request)
        self._release_head()
        self._request = request
        if request.length:
            self._state = "body"
            self._body, self._body_bytes = collections.deque(), 0
            self._body_hash = hashlib.sha256()
            self._arm(BODY_IDLE_SECONDS, "request body idle deadline")
            if rest:
                self._feed_body(rest)
        else:
            if rest:
                raise GateRefusal(400, "pipelined request")
            self._begin_forward()

    def _parse_head(self, head: bytes) -> _Request:
        lines = head.split(b"\r\n")
        parts = lines[0].split(b" ")
        if len(parts) != 3:
            raise GateRefusal(400, "malformed request line")
        method_raw, target_raw, version = parts
        if not _TOKEN.fullmatch(method_raw):
            raise GateRefusal(400, "malformed method")
        method = method_raw.decode("ascii")
        if method.upper() in REFUSED_METHODS:
            raise GateRefusal(405, "method refused")
        if version != b"HTTP/1.1":
            raise GateRefusal(505, "HTTP version refused")
        if not target_raw or any(byte < 0x21 or byte > 0x7E for byte in target_raw):
            raise GateRefusal(400, "non-ASCII or non-printable target")
        if not target_raw.startswith(b"/") or target_raw.startswith(b"//"):
            raise GateRefusal(400, "absolute, authority or asterisk-form target")
        target = target_raw.decode("ascii")
        headers: list[tuple[str, str]] = []
        seen: dict[str, list[str]] = {}
        for line in lines[1:]:
            if not line:
                raise GateRefusal(400, "malformed header block")
            if line[:1] in (b" ", b"\t"):
                raise GateRefusal(400, "obsolete line folding")
            name_raw, colon, value_raw = line.partition(b":")
            if not colon or not _TOKEN.fullmatch(name_raw):
                raise GateRefusal(400, "malformed header field")
            value_raw = value_raw.strip(b" \t")
            if any(
                (byte < 0x20 and byte != 0x09) or byte == 0x7F for byte in value_raw
            ):
                raise GateRefusal(400, "control character in header field")
            name = name_raw.decode("ascii")
            value = value_raw.decode("latin-1")
            headers.append((name, value))
            seen.setdefault(name.lower(), []).append(value)
        names = tuple(name for name, _value in headers)
        for name in SIGNATURE_HEADERS + ("host",):
            if len(seen.get(name, ())) > 1:
                raise GateRefusal(400, "repeated signature or host header", names)
        if "upgrade" in seen or any(
            "upgrade" in token.strip().lower()
            for value in seen.get("connection", ())
            for token in value.split(",")
        ):
            raise GateRefusal(400, "protocol upgrade refused", names)
        if "expect" in seen:
            raise GateRefusal(417, "expectation refused", names)
        if "transfer-encoding" in seen:
            raise GateRefusal(411, "transfer-encoding refused", names)
        lengths = seen.get("content-length", [])
        if len(lengths) > 1:
            raise GateRefusal(400, "repeated content-length", names)
        has_length = bool(lengths)
        length = 0
        if has_length:
            raw = lengths[0].encode("latin-1")
            if not _DIGITS.fullmatch(raw):
                raise GateRefusal(400, "invalid content-length", names)
            length = int(raw)
            if length > MAX_BODY_BYTES:
                raise GateRefusal(413, "declared body exceeds the cap", names)
        digest_values = seen.get(BODY_SHA256_HEADER, [])
        if digest_values and digest_values[0] and not has_length:
            raise GateRefusal(411, "body digest without content-length", names)
        close_after = any(
            token.strip().lower() == "close"
            for value in seen.get("connection", ())
            for token in value.split(",")
        )
        request = _Request(
            method,
            target,
            headers,
            length,
            digest_values[0] if digest_values else None,
            has_length,
            close_after,
            self.listener,
        )
        self._check_signature_headers(request, seen, names)
        return request

    def _check_signature_headers(
        self, request: _Request, seen: dict, names: tuple
    ) -> None:
        def single(name: str) -> Optional[str]:
            values = seen.get(name)
            return values[0] if values else None

        config = self.gate.config
        if any(name not in seen for name in SIGNATURE_HEADERS):
            raise GateRefusal(401, "missing signature header", names)
        if single(SIG_VERSION_HEADER) != SIG_VERSION_V3:
            raise GateRefusal(401, "signature version is not v3", names)
        if single(VALIDATOR_HEADER) != config.validator_ss58:
            raise GateRefusal(401, "foreign validator", names)
        if single(MINER_HEADER) != config.miner_ss58:
            raise GateRefusal(401, "foreign miner", names)
        nonce = single(NONCE_HEADER)
        if not _NONCE.fullmatch(nonce):
            raise GateRefusal(401, "malformed nonce", names)
        now = int(time.time())
        second = int(nonce.split(".", 1)[0])
        if not (
            now - second < NONCE_MAX_AGE_SECONDS
            and second <= now + NONCE_FUTURE_SECONDS
        ):
            raise GateRefusal(401, "stale or future nonce", names)
        if not _SIGNATURE.fullmatch(single(SIGNATURE_HEADER)):
            raise GateRefusal(401, "malformed signature", names)
        digest = request.digest
        if request.length > 0:
            if not _SHA256.fullmatch(digest):
                raise GateRefusal(400, "malformed body digest", names)
        elif digest != "":
            raise GateRefusal(400, "body digest without a body", names)
        self.gate.nonces.prune(now)
        if self.gate.nonces.seen(_NonceCache.key(config.validator_ss58, nonce), second):
            raise GateRefusal(401, "replayed nonce", names)
        path = request.target.split("?", 1)[0]
        decoded = unquote(path)
        if any(decoded.endswith(private) for private in PRIVATE_SOURCE_PATHS):
            raise GateRefusal(403, "private-source path refused", names)

    def _authenticate(self, request: _Request) -> None:
        config = self.gate.config
        names = tuple(name for name, _value in request.headers)
        values = {name.lower(): value for name, value in request.headers}
        nonce = values[NONCE_HEADER]
        message = build_v3_instance_message(
            config.miner_ss58,
            config.validator_ss58,
            config.container_leaf_spki_sha256,
            request.method,
            request.target,
            nonce,
            request.digest,
        )
        if not verify_v3_instance_signature(
            config.validator_ss58, message, values[SIGNATURE_HEADER]
        ):
            raise GateRefusal(401, "signature does not verify", names)
        second = int(nonce.split(".", 1)[0])
        recorded = self.gate.nonces.consume(
            _NonceCache.key(config.validator_ss58, nonce), second
        )
        if recorded is False:
            raise GateRefusal(401, "replayed nonce", names)
        if recorded is None:
            raise GateRefusal(503, "nonce cache full", names)
        self.ever_authenticated = True
        if self.unauthenticated:
            self.unauthenticated = False
            self.gate.authenticated(self.source)
        if not self.gate.take_slot(self.listener):
            raise GateRefusal(503, "verified-request slots exhausted", names)
        self._slot = True
        if not self.gate.reserve_body(request.length):
            raise GateRefusal(503, "body budget exhausted", names)
        self._reserved = request.length

    def _feed_body(self, chunk: bytes) -> None:
        request = self._request
        room = request.length - self._body_bytes
        if len(chunk) > room:
            raise GateRefusal(400, "pipelined request")
        self._body.append(chunk)
        self._body_bytes += len(chunk)
        self._body_hash.update(chunk)
        if self._body_bytes < request.length:
            self._arm(BODY_IDLE_SECONDS, "request body idle deadline")
            return
        self._disarm()
        if self._body_hash.hexdigest() != request.digest:
            raise GateRefusal(400, "body differs from its signed digest")
        self._begin_forward()

    # forwarding -----------------------------------------------------------------------------------------
    def _begin_forward(self) -> None:
        self._state = "forward"
        self._forward_task = self.gate.loop.create_task(self._forward())

    async def _forward(self) -> None:
        request = self._request
        upstream = None
        try:
            upstream = await _open_upstream(self.gate, self, request.listener)
            self._upstream = upstream
            await upstream.send_request(
                request, self._take_body, self._release_body_bytes
            )
            await upstream.finished
        except asyncio.CancelledError:
            raise
        except GateRefusal as refusal:
            if upstream is None or not upstream.response_started:
                self._refuse(refusal)
            else:
                self._close(abortive=False)
            return
        except (
            Exception
        ) as exc:  # noqa: BLE001 - every upstream failure is a 502 or a cut stream
            if upstream is None or not upstream.response_started:
                self._refuse(
                    GateRefusal(502, f"upstream failure ({type(exc).__name__})")
                )
            else:
                self._close(abortive=False)
            return
        finally:
            self._upstream = None
            if upstream is not None:
                upstream.abort()
                upstream.retrieve()
            self._finish_request()
        if self.closed:
            return
        if request.close_after:
            self._close(abortive=False)
            return
        self._state = "keepalive"
        self._arm(KEEPALIVE_SECONDS, "keep-alive expired")

    def _take_body(self):
        if not self._body:
            return None
        return self._body.popleft()

    def _release_body_bytes(self, count: int) -> None:
        count = min(count, self._reserved)
        self._reserved -= count
        self.gate.release_body(count)

    def _finish_request(self) -> None:
        if self._reserved:
            self.gate.release_body(self._reserved)
            self._reserved = 0
        if self._slot:
            self._slot = False
            self.gate.release_slot(self.listener)
        self._body = collections.deque()
        self._request = None

    def write_response(self, data: bytes) -> None:
        self._send(data)

    # refusals and closes ----------------------------------------------------------------------------
    def _status(self, status: int) -> bytes:
        lines = [
            f"HTTP/1.1 {status} {_REASONS.get(status, 'Error')}",
            "Content-Length: 0",
        ]
        if status == 503:
            lines.append(f"Retry-After: {RETRY_AFTER_SECONDS}")
        lines.append("Connection: close")
        return ("\r\n".join(lines) + "\r\n\r\n").encode("ascii")

    def _refuse(self, refusal: GateRefusal) -> None:
        if self.closed:
            return
        self.gate.refusals.record(refusal.reason, refusal.names)
        if self._handshaken and self._state != "closing":
            self._send(self._status(refusal.status))
        self._close(abortive=not self.ever_authenticated)

    def _refuse_close(self, reason: str) -> None:
        if self.closed:
            return
        self.gate.refusals.record(reason, ())
        self._close(abortive=True)

    def _close(self, *, abortive: bool) -> None:
        if self.closed:
            return
        self._state = "closing"
        if not abortive and self._handshaken:
            # A graceful close sends TLS close_notify first, so the peer's shutdown completes.
            try:
                self._tls.unwrap()
            except (ssl.SSLError, OSError, ValueError):
                pass
            self._flush()
        self._release_resources()
        self.closed = True
        if self.transport is not None:
            self.gate.loop.create_task(_close_connection(self, abortive=abortive))

    def _abort_now(self) -> None:
        sock = self.transport.get_extra_info("socket")
        if sock is not None:
            try:
                sock.setsockopt(
                    socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0)
                )
            except OSError:
                pass
        self.transport.abort()

    def _release_resources(self) -> None:
        self._disarm()
        if self._forward_task is not None and not self._forward_task.done():
            if self._forward_task is not asyncio.current_task():
                self._forward_task.cancel()
        if self._upstream is not None:
            self._upstream.abort()
        self._finish_request()
        self._release_head()
        self._buf = None

    def _shutdown(self) -> None:
        if not self.admitted:
            return
        self.admitted = False
        self.closed = True
        self._release_resources()
        self.gate.release_connection(self.source, self.unauthenticated)
        self.gate.live.discard(self)


# --- the upstream leg (TLS pinned to the container leaf W; no record parser here) -------------------


async def _open_upstream(
    gate: Gate, client: _ClientConnection, listener: int
) -> "_UpstreamConnection":
    loop = gate.loop
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.setblocking(False)
        _set_socket_buffers(sock, UPSTREAM_SOCKBUF, UPSTREAM_SOCKBUF)
        _bind_to_interface(sock, gate.config.upstream_interface)
        await asyncio.wait_for(
            loop.sock_connect(
                sock, (gate.config.upstream_host, gate.upstream_ports[listener])
            ),
            UPSTREAM_CONNECT_SECONDS,
        )
        _transport, protocol = await loop.create_connection(
            lambda: _UpstreamConnection(gate, client), sock=sock
        )
    except BaseException:
        sock.close()
        raise
    await protocol.handshake
    return protocol


def _upstream_write(upstream: "_UpstreamConnection", chunk: bytes) -> int:
    """The upstream-writer helper: encrypt one chunk (one TLS record) and hand it to the transport.

    Returns the bytes the gate holds for the request beyond its plaintext reservation (the engine's
    outgoing buffer, the transport's unsent bytes and any buffered response bytes).
    """

    upstream._tls.write(chunk)
    upstream.flush()
    return upstream.held_bytes()


class _UpstreamConnection(asyncio.BufferedProtocol):
    def __init__(self, gate: Gate, client: _ClientConnection):
        self.gate = gate
        self.client = client
        self.transport = None
        self._buf = bytearray(READ_BUFFER_BYTES)
        self._tls_in, self._tls_out = ssl.MemoryBIO(), ssl.MemoryBIO()
        self._tls = gate.upstream_context.wrap_bio(
            self._tls_in, self._tls_out, server_side=False
        )
        loop = gate.loop
        self.handshake = loop.create_future()
        self.finished = loop.create_future()
        self._writable = asyncio.Event()
        self._writable.set()
        self._handshaken = False
        self._paused = False
        self.response_started = False
        self._state = "head"
        self._head = bytearray()
        self._line_start = 0
        self._search_from = 0
        self._fields = -1
        self._mode = None
        self._remaining = 0
        self._chunked_out = False
        self._chunk_state = "size"
        self._chunk_line = bytearray()
        self._trailers = 0
        self._head_request = False

    def connection_made(self, transport) -> None:
        self.transport = transport
        transport.set_write_buffer_limits(
            high=REQUEST_BUFFER_BUDGET - UPSTREAM_CHUNK_BYTES - 1024, low=0
        )
        self._drive()

    def get_buffer(self, sizehint: int):
        return memoryview(self._buf)

    def buffer_updated(self, nbytes: int) -> None:
        self._tls_in.write(bytes(self._buf[:nbytes]))
        self._drive()

    def eof_received(self):
        self._tls_in.write_eof()
        self._drive()
        if not self.finished.done():
            if self._state == "body" and self._mode == "close":
                self._complete()
            else:
                self._fail(GateRefusal(502, "upstream closed early"))
        return False

    def connection_lost(self, exc) -> None:
        if not self.handshake.done():
            self.handshake.set_exception(GateRefusal(502, "upstream connection lost"))
        if not self.finished.done():
            if self._state == "body" and self._mode == "close":
                self._complete()
            else:
                self._fail(GateRefusal(502, "upstream connection lost"))
        self._writable.set()

    def pause_writing(self) -> None:
        self._writable.clear()

    def resume_writing(self) -> None:
        self._writable.set()

    def client_paused(self, paused: bool) -> None:
        self._paused = paused
        if self.transport is None or self.transport.is_closing():
            return
        if paused:
            self.transport.pause_reading()
        else:
            self.transport.resume_reading()
            self._drive()

    def flush(self) -> None:
        pending = self._tls_out.read()
        if pending and self.transport is not None and not self.transport.is_closing():
            self.transport.write(pending)

    def held_bytes(self) -> int:
        unsent = (
            self.transport.get_write_buffer_size() if self.transport is not None else 0
        )
        response = len(self._head) + len(self._chunk_line)
        client = (
            self.client.transport.get_write_buffer_size()
            if self.client.transport
            else 0
        )
        return self._tls_out.pending + unsent + response + client

    def abort(self) -> None:
        if self.transport is not None and not self.transport.is_closing():
            self.transport.abort()
        if not self.handshake.done():
            self.handshake.cancel()
        if not self.finished.done():
            self.finished.cancel()

    def retrieve(self) -> None:
        for future in (self.handshake, self.finished):
            if future.done() and not future.cancelled():
                future.exception()

    def _fail(self, refusal: GateRefusal) -> None:
        if not self.handshake.done():
            self.handshake.set_exception(refusal)
        if not self.finished.done():
            self.finished.set_exception(refusal)
        if self.transport is not None and not self.transport.is_closing():
            self.transport.abort()

    def _drive(self) -> None:
        if not self._handshaken:
            try:
                self._tls.do_handshake()
                self._handshaken = True
            except ssl.SSLWantReadError:
                self.flush()
                return
            except (ssl.SSLError, OSError, ValueError):
                self._fail(GateRefusal(502, "upstream TLS refused"))
                return
            self.flush()
            peer = self._tls.getpeercert(binary_form=True)
            if peer != self.gate.config.container_leaf_der:
                self._fail(GateRefusal(502, "upstream presented another leaf"))
                return
            if not self.handshake.done():
                self.handshake.set_result(True)
        if self._paused:
            return
        while not self.finished.done():
            try:
                chunk = self._tls.read(16384)
            except ssl.SSLWantReadError:
                break
            except (ssl.SSLZeroReturnError, ssl.SSLEOFError):
                if self._state == "body" and self._mode == "close":
                    self._complete()
                else:
                    self._fail(GateRefusal(502, "upstream closed early"))
                return
            except (ssl.SSLError, OSError, ValueError):
                self._fail(GateRefusal(502, "upstream TLS failure"))
                return
            if not chunk:
                # The upstream's close_notify (SSLObject.read answers b"").
                if self._state == "body" and self._mode == "close":
                    self._complete()
                else:
                    self._fail(GateRefusal(502, "upstream closed early"))
                return
            try:
                self._on_response(chunk)
            except GateRefusal as refusal:
                self._fail(refusal)
                return
            if self._paused:
                break
        self.flush()

    async def send_request(self, request: _Request, take, release) -> None:
        self._head_request = request.method.upper() == "HEAD"
        lines = [f"{request.method} {request.target} HTTP/1.1"]
        drop = set(HOP_BY_HOP)
        for name, value in request.headers:
            if name.lower() == "connection":
                drop.update(token.strip().lower() for token in value.split(","))
        for name, value in request.headers:
            if name.lower() not in drop:
                lines.append(f"{name}: {value}")
        if request.has_length:
            lines.append(f"Content-Length: {request.length}")
        lines.append("Connection: close")
        head = ("\r\n".join(lines) + "\r\n\r\n").encode("latin-1")
        self._tls.write(head)
        self.flush()
        while True:
            chunk = take()
            if chunk is None:
                break
            view = memoryview(chunk)
            for offset in range(0, len(view), UPSTREAM_CHUNK_BYTES):
                piece = bytes(view[offset : offset + UPSTREAM_CHUNK_BYTES])
                await self._writable.wait()
                if self.finished.done() or self.transport.is_closing():
                    raise GateRefusal(502, "upstream closed during the request body")
                _upstream_write(self, piece)
                release(len(piece))

    # the bounded response reader --------------------------------------------------------------------
    def _on_response(self, data: bytes) -> None:
        if self._state == "head":
            self._head += data
            self._scan_head()
        elif self._state == "body":
            self._on_body(data)
        else:
            raise GateRefusal(502, "upstream sent bytes after its response")

    def _scan_head(self) -> None:
        head = self._head
        while True:
            index = head.find(b"\r\n", self._search_from)
            if index < 0:
                if (
                    len(head) - self._line_start > MAX_LINE_BYTES
                    or len(head) > MAX_HEAD_BYTES
                ):
                    raise GateRefusal(502, "upstream response head too large")
                self._search_from = max(self._line_start, len(head) - 1)
                return
            if index - self._line_start > MAX_LINE_BYTES:
                raise GateRefusal(502, "upstream response line too long")
            if index == self._line_start and self._fields >= 0:
                rest = bytes(head[index + 2 :])
                block = bytes(head[: index - 2])
                self._head = bytearray()
                self._response_head(block)
                if rest:
                    self._on_body(rest)
                return
            self._fields += 1
            if self._fields > MAX_FIELDS:
                raise GateRefusal(502, "upstream response has too many fields")
            self._line_start = self._search_from = index + 2

    def _response_head(self, block: bytes) -> None:
        lines = block.split(b"\r\n")
        match = re.fullmatch(
            rb"HTTP/1\.[01] ([0-9]{3})(?: ([\x20-\x7e\t]*))?", lines[0]
        )
        if match is None:
            raise GateRefusal(502, "malformed upstream status line")
        status = int(match.group(1))
        if status < 200:
            raise GateRefusal(502, "upstream answered 1xx")
        headers = []
        lengths, chunked = [], False
        for line in lines[1:]:
            name_raw, colon, value_raw = line.partition(b":")
            if not colon or not _TOKEN.fullmatch(name_raw):
                raise GateRefusal(502, "malformed upstream header field")
            value_raw = value_raw.strip(b" \t")
            if any(
                (byte < 0x20 and byte != 0x09) or byte == 0x7F for byte in value_raw
            ):
                raise GateRefusal(502, "control character in upstream header")
            name, value = name_raw.decode("ascii"), value_raw.decode("latin-1")
            lower = name.lower()
            if lower == "content-length":
                lengths.append(value)
            elif lower == "transfer-encoding":
                if value.strip().lower() != "chunked" or chunked:
                    raise GateRefusal(502, "unsupported upstream transfer-encoding")
                chunked = True
            headers.append((name, value))
        if chunked and lengths:
            raise GateRefusal(502, "ambiguous upstream framing")
        if len(set(lengths)) > 1:
            raise GateRefusal(502, "conflicting upstream content-length")
        no_body = self._head_request or status in (204, 304)
        drop = set(HOP_BY_HOP)
        for name, value in headers:
            if name.lower() == "connection":
                drop.update(token.strip().lower() for token in value.split(","))
        out = [
            f"HTTP/1.1 {status} {(match.group(2) or b'').decode('latin-1')}".rstrip()
        ]
        out.extend(
            f"{name}: {value}" for name, value in headers if name.lower() not in drop
        )
        if no_body:
            if lengths:
                out.append(f"Content-Length: {lengths[0]}")
            self._mode = "none"
        elif lengths:
            if not _DIGITS.fullmatch(lengths[0].encode("latin-1")):
                raise GateRefusal(502, "invalid upstream content-length")
            self._remaining = int(lengths[0])
            self._mode = "length"
            out.append(f"Content-Length: {self._remaining}")
        else:
            self._mode = "chunked" if chunked else "close"
            self._chunked_out = True
            out.append("Transfer-Encoding: chunked")
        self.response_started = True
        self._state = "body"
        self.client.write_response(("\r\n".join(out) + "\r\n\r\n").encode("latin-1"))
        if self._mode == "none" or (self._mode == "length" and self._remaining == 0):
            self._complete()

    def _emit(self, data: bytes) -> None:
        if not data:
            return
        if self._chunked_out:
            self.client.write_response(b"%x\r\n" % len(data) + data + b"\r\n")
        else:
            self.client.write_response(data)

    def _on_body(self, data: bytes) -> None:
        if self.finished.done():
            return
        if self._mode == "length":
            if len(data) > self._remaining:
                raise GateRefusal(502, "upstream body exceeds its content-length")
            self._remaining -= len(data)
            self._emit(data)
            if self._remaining == 0:
                self._complete()
        elif self._mode == "close":
            self._emit(data)
        elif self._mode == "chunked":
            self._on_chunked(data)
        else:
            raise GateRefusal(502, "upstream sent a body where none is allowed")

    def _on_chunked(self, data: bytes) -> None:
        index = 0
        while index < len(data) and not self.finished.done():
            if self._chunk_state == "data":
                take = min(self._remaining, len(data) - index)
                self._emit(data[index : index + take])
                index += take
                self._remaining -= take
                if self._remaining == 0:
                    self._chunk_state = "data_end"
                continue
            end = data.find(b"\n", index)
            piece = data[index:] if end < 0 else data[index : end + 1]
            self._chunk_line += piece
            index += len(piece)
            if len(self._chunk_line) > MAX_LINE_BYTES:
                raise GateRefusal(502, "upstream chunk line too long")
            if end < 0:
                return
            line = bytes(self._chunk_line)
            self._chunk_line.clear()
            if not line.endswith(b"\r\n"):
                raise GateRefusal(502, "malformed upstream chunk framing")
            line = line[:-2]
            if self._chunk_state == "data_end":
                if line:
                    raise GateRefusal(502, "malformed upstream chunk end")
                self._chunk_state = "size"
            elif self._chunk_state == "size":
                size_text = line.split(b";", 1)[0].strip()
                if not re.fullmatch(rb"[0-9a-fA-F]{1,15}", size_text):
                    raise GateRefusal(502, "malformed upstream chunk size")
                size = int(size_text, 16)
                if size == 0:
                    self._chunk_state = "trailers"
                else:
                    self._remaining = size
                    self._chunk_state = "data"
            elif self._chunk_state == "trailers":
                if not line:
                    self._complete()
                    return
                self._trailers += 1
                if self._trailers > MAX_FIELDS:
                    raise GateRefusal(502, "upstream trailers exceed the limit")

    def _complete(self) -> None:
        if self.finished.done():
            return
        if self._chunked_out:
            self.client.write_response(b"0\r\n\r\n")
        self._state = "done"
        self.finished.set_result(True)


# --- server ------------------------------------------------------------------------------------------


def _listening_socket(port: int) -> socket.socket:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        _set_socket_buffers(sock, CLIENT_RCVBUF, CLIENT_SNDBUF)
        sock.bind(("0.0.0.0", port))
    except BaseException:
        sock.close()
        raise
    return sock


async def serve(config: GateConfig, *, sockets=None, upstream_ports=None) -> None:
    """Serve the two listeners until cancelled. ``sockets`` and ``upstream_ports`` have no
    configuration path; ``main()`` passes the loaded configuration alone.
    """

    global CURRENT_GATE
    _load_verifier(config)
    gate = Gate(config, upstream_ports=upstream_ports)
    if sockets is None:
        sockets = [_listening_socket(port) for port, _upstream in config.listeners]
    if len(sockets) != 2:
        raise ValueError("the gate serves exactly two listeners")
    for sock in sockets:
        _set_socket_buffers(sock, CLIENT_RCVBUF, CLIENT_SNDBUF)
        sock.setblocking(False)
    loop = gate.loop
    try:
        for index, sock in enumerate(sockets):
            server = await loop.create_server(
                lambda index=index: _ClientConnection(gate, index),
                sock=sock,
                backlog=LISTEN_BACKLOG,
            )
            gate.servers.append(server)
        CURRENT_GATE = gate
        _sd_notify(b"READY=1")
        await asyncio.Event().wait()
    finally:
        for server in gate.servers:
            server.close()
        for connection in list(gate.live):
            connection._close(abortive=not connection.ever_authenticated)
        gate.refusals.flush_all()
        if CURRENT_GATE is gate:
            CURRENT_GATE = None


def main() -> int:
    logging.basicConfig(
        stream=sys.stderr, level=logging.INFO, format="%(levelname)s %(message)s"
    )
    directory = os.environ.get("CREDENTIALS_DIRECTORY")
    if not directory:
        LOGGER.error("ingress gate has no credentials directory")
        return 2
    try:
        config = load_config(Path(directory))
    except (OSError, ValueError, TypeError, KeyError, UnicodeError) as exc:
        LOGGER.error("ingress gate configuration refused: %s", type(exc).__name__)
        return 2
    try:
        _load_verifier(config)
    except ImportError:
        LOGGER.error("ingress gate cannot load the sr25519 verifier")
        return 3

    async def run() -> None:
        task = asyncio.current_task()
        loop = asyncio.get_running_loop()
        for signum in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(signum, task.cancel)
        await serve(config)

    try:
        asyncio.run(run())
    except asyncio.CancelledError:
        return 0
    except (OSError, ValueError, ssl.SSLError) as exc:
        LOGGER.error("ingress gate stopped: %s", type(exc).__name__)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
