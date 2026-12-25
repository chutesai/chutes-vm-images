"""Prod-compat networking: fixed ports, the boot NAT table and the SNI egress relay.

A prod-compat TD (``chutes_agent.prod_compat``) is reached the way prod reaches a sek8s TD:

* the NIC's tcp 8002 (the L0 DNATs the TD's advertised ``attestation`` port there) is redirected
  to the external compat surface on ``EXTERNAL_SURFACE_PORT`` by the boot table
  (``boot_nat_policy``), never to the container's own 8002;
* the NIC's tcp 8000 and 8001 pass straight to the container (``native_network.network_policy``
  with ``prod_compat``): the prod SDK serves its own TLS and checks prod's signatures itself, as on
  a miner;
* the container's ``10.43.50.50:8443`` (the SDK's fixed attestation service) is redirected to the
  workload surface on ``WORKLOAD_SURFACE_PORT`` and its tcp 443 to the SNI egress relay on
  ``EGRESS_RELAY_PORT``, which connects only to the measured prod hosts
  (``CHUTES_PROD_COMPAT_EGRESS_HOSTS``). The container resolves no names: its hosts file lists
  exactly those (``container_host_args``) and it reaches no DNS server. No Hugging Face host is ever admitted
  (``HUGGING_FACE_SUFFIXES``): the agent loads the chute's checked models before the container
  starts (``model_images``), and the container reads them offline.

Every redirect sets ``PROD_COMPAT_CT_MARK`` on its connection. The measured base table
(``chutes-ingress-policy`` ``base.nft.j2``, rendered with ``chutes_ingress_prod_compat``) accepts
these ports only for connections carrying the mark that a DNAT made, so nothing reaches them
without these tables, and the container never reaches the external surface.
"""

from __future__ import annotations

import asyncio
import ipaddress
import socket
from typing import Any, Collection, Iterable, Optional

from loguru import logger

# The in-guest port the L0 DNATs the TD's advertised attestation port to. Nothing else listens on it
# in the guest.
ADVERTISED_ATTESTATION_PORT = 8002
# The chute's own primary and logging ports, passed through from the NIC.
PASSTHROUGH_PORTS = (8000, 8001)
EXTERNAL_SURFACE_PORT = 18543
WORKLOAD_SURFACE_PORT = 18544
EGRESS_RELAY_PORT = 18545
# The SDK's fixed attestation service address and port (chutes SDK constants.py).
SDK_ATTESTATION_ADDRESS = "10.43.50.50"
SDK_ATTESTATION_PORT = 8443
# "PCM1": the conntrack mark of every prod-compat redirect.
PROD_COMPAT_CT_MARK = 0x50434D31
BOOT_TABLE = "chutes_prod_compat"
BOOT_TABLE_COMMENT = "chutes-prod-compat-boot-v1"
EGRESS_PORT = 443


def _match(left, right, op="=="):
    return {"match": {"op": op, "left": left, "right": right}}


def _tcp_dport(port: int):
    return _match({"payload": {"protocol": "tcp", "field": "dport"}}, port)


def set_mark():
    return {"mangle": {"key": {"ct": {"key": "mark"}}, "value": PROD_COMPAT_CT_MARK}}


def has_mark():
    return _match({"ct": {"key": "mark"}}, PROD_COMPAT_CT_MARK)


def local_destination():
    return _match({"fib": {"result": "type", "flags": ["daddr"]}}, "local")


def boot_nat_policy(*, excluded_ifaces: Iterable[str] = ("lo",)) -> dict:
    """The boot table: the NIC's tcp 8002 to the external surface. Packets arriving on
    ``excluded_ifaces`` never take the redirect (loopback; a container bridge's packets may take it
    but the base table accepts the external port from no bridge)."""

    expression = [
        *(_match({"meta": {"key": "iifname"}}, name, "!=") for name in excluded_ifaces),
        local_destination(),
        _tcp_dport(ADVERTISED_ATTESTATION_PORT),
        set_mark(),
        {"redirect": {"port": EXTERNAL_SURFACE_PORT}},
    ]
    return {
        "nftables": [
            {"destroy": {"table": {"family": "inet", "name": BOOT_TABLE}}},
            {"add": {"table": {"family": "inet", "name": BOOT_TABLE, "comment": BOOT_TABLE_COMMENT}}},
            {
                "add": {
                    "chain": {
                        "family": "inet",
                        "table": BOOT_TABLE,
                        "name": "attestation_redirect",
                        "type": "nat",
                        "hook": "prerouting",
                        "prio": -100,
                        "policy": "accept",
                    }
                }
            },
            {
                "add": {
                    "rule": {
                        "family": "inet",
                        "table": BOOT_TABLE,
                        "chain": "attestation_redirect",
                        "comment": "chutes:prod-compat:attestation",
                        "expr": expression,
                    }
                }
            },
        ]
    }


async def install_boot_nat(runner) -> None:
    """Load and verify the boot table; ``runner(argv, input_bytes=...)`` is the agent's ``_run``."""

    import json

    from chutes_agent.native_network import verify_network_policy

    expected = boot_nat_policy()
    rc, _out, _err = await runner(
        ["nft", "-j", "-f", "-"], input_bytes=json.dumps(expected).encode()
    )
    if rc:
        raise RuntimeError("the prod-compat boot NAT table could not be installed")
    rc, out, _err = await runner(["nft", "-j", "list", "table", "inet", BOOT_TABLE])
    if rc:
        raise RuntimeError("the prod-compat boot NAT table cannot be listed")
    verify_network_policy(expected, json.loads(out))


async def remove_boot_nat(runner) -> None:
    rc, _out, _err = await runner(["nft", "destroy", "table", "inet", BOOT_TABLE])
    if rc:
        raise RuntimeError("the prod-compat boot NAT table could not be removed")


# --- the SNI egress relay ---------------------------------------------------------------------

MAX_CLIENT_HELLO_BYTES = 64 * 1024
CLIENT_HELLO_TIMEOUT_SECONDS = 15.0
CONNECT_TIMEOUT_SECONDS = 15.0
# A relayed connection with no byte either way for this long is closed.
IDLE_TIMEOUT_SECONDS = 600.0
MAX_RELAYED_CONNECTIONS = 256
_HOST_LABEL = "abcdefghijklmnopqrstuvwxyz0123456789-"


class EgressRefused(Exception):
    pass


def normalize_host(value: Any) -> str:
    """A lower-case DNS name without a trailing dot; IP literals and malformed names refuse."""

    if not isinstance(value, str):
        raise EgressRefused("no server name")
    host = value.strip().lower().rstrip(".")
    if not host or len(host) > 253:
        raise EgressRefused("malformed server name")
    labels = host.split(".")
    if len(labels) < 2 or any(
        not label
        or len(label) > 63
        or label.startswith("-")
        or label.endswith("-")
        or any(ch not in _HOST_LABEL for ch in label)
        for label in labels
    ):
        raise EgressRefused("malformed server name")
    try:
        ipaddress.ip_address(host)
    except ValueError:
        return host
    raise EgressRefused("an IP literal is not a server name")


def host_allowed(host: str, allowed: Collection[str]) -> bool:
    """``host`` equals an allowed name, or an allowed ``*.suffix`` covers it (a strict subdomain;
    ``*.hf.co`` does not cover ``hf.co`` itself)."""

    for pattern in allowed:
        if pattern.startswith("*."):
            suffix = pattern[1:]
            if host.endswith(suffix) and len(host) > len(suffix):
                return True
        elif host == pattern:
            return True
    return False


def parse_client_hello_sni(data: bytes) -> Optional[str]:
    """The server_name of a complete TLS ClientHello in ``data`` (one or more handshake records);
    ``None`` while more bytes are needed. Raises ``EgressRefused`` for anything that is not a
    ClientHello carrying exactly one host_name."""

    handshake = bytearray()
    offset = 0
    while True:
        if len(data) - offset < 5:
            return None
        content_type, major = data[offset], data[offset + 1]
        length = int.from_bytes(data[offset + 3 : offset + 5], "big")
        if content_type != 22 or major != 3 or not 0 < length <= 16384 + 2048:
            raise EgressRefused("not a TLS handshake")
        if len(data) - offset - 5 < length:
            return None
        handshake.extend(data[offset + 5 : offset + 5 + length])
        offset += 5 + length
        if len(handshake) >= 4:
            if handshake[0] != 1:
                raise EgressRefused("not a ClientHello")
            needed = int.from_bytes(handshake[1:4], "big")
            if needed > MAX_CLIENT_HELLO_BYTES:
                raise EgressRefused("ClientHello too large")
            if len(handshake) >= 4 + needed:
                return _sni_from_hello(bytes(handshake[4 : 4 + needed]))


def _sni_from_hello(body: bytes) -> str:
    def take(position: int, size: int) -> tuple[bytes, int]:
        if position + size > len(body):
            raise EgressRefused("truncated ClientHello")
        return body[position : position + size], position + size

    position = 2 + 32  # legacy_version, random
    session, position = take(position, 1)
    _, position = take(position, session[0])
    suites, position = take(position, 2)
    _, position = take(position, int.from_bytes(suites, "big"))
    methods, position = take(position, 1)
    _, position = take(position, methods[0])
    total, position = take(position, 2)
    end = position + int.from_bytes(total, "big")
    if end != len(body):
        raise EgressRefused("malformed ClientHello extensions")
    names = []
    while position < end:
        header, position = take(position, 4)
        kind = int.from_bytes(header[:2], "big")
        payload, position = take(position, int.from_bytes(header[2:], "big"))
        if kind != 0:
            continue
        if len(payload) < 2 or int.from_bytes(payload[:2], "big") != len(payload) - 2:
            raise EgressRefused("malformed server_name extension")
        inner = 2
        while inner < len(payload):
            if inner + 3 > len(payload):
                raise EgressRefused("malformed server_name extension")
            name_type = payload[inner]
            size = int.from_bytes(payload[inner + 1 : inner + 3], "big")
            name = payload[inner + 3 : inner + 3 + size]
            if len(name) != size:
                raise EgressRefused("malformed server_name extension")
            if name_type == 0:
                names.append(name)
            inner += 3 + size
    if len(names) != 1:
        raise EgressRefused("the ClientHello does not name exactly one server")
    try:
        return names[0].decode("ascii")
    except UnicodeDecodeError:
        raise EgressRefused("the server name is not ASCII") from None


def public_address(address: str) -> bool:
    try:
        parsed = ipaddress.ip_address(address)
    except ValueError:
        return False
    return parsed.is_global and not parsed.is_multicast


# Hugging Face's own names: never on the container's allow-list, whatever the measured list says.
HUGGING_FACE_SUFFIXES = ("huggingface.co", "hf.co")


def names_hugging_face(pattern: str) -> bool:
    """Whether an allow-list entry (a name or ``*.suffix``) would admit a Hugging Face host."""

    name = pattern.strip().lower().rstrip(".")
    if name.startswith("*."):
        name = name[2:]
    return any(
        name == suffix or name.endswith("." + suffix) or suffix.endswith("." + name)
        for suffix in HUGGING_FACE_SUFFIXES
    )


def container_host_args(allowed_hosts: Iterable[str]) -> list[str]:
    """The container's name resolution: a hosts entry for each allowed host and no DNS server. The
    address only has to leave the container: every connection to port 443 is redirected to the
    relay, which goes by the server name and resolves it itself."""

    hosts = [host.strip().lower() for host in allowed_hosts if host.strip()]
    if not hosts:
        raise ValueError("the prod-compat egress allow-list is empty")
    args = []
    for host in hosts:
        if host.startswith("*."):
            raise ValueError("a hosts file holds no wildcard: the allow-list names each host")
        args.append(f"--add-host={normalize_host(host)}:{SDK_ATTESTATION_ADDRESS}")
    # The container's own loopback, where nothing answers: any other lookup fails at once.
    return [*args, "--dns=127.0.0.1"]


class EgressRelay:
    """The placement's only way out on tcp 443: each connection is admitted from the container's
    fixed address, its ClientHello must name an allowed host, and the relay connects to that host's
    own public address (whatever address the container dialed), then splices both directions. TLS
    stays end to end between the container and the host."""

    def __init__(
        self,
        allowed_hosts: Iterable[str],
        container_address: str,
        *,
        resolver=None,
        connector=None,
        port: int = EGRESS_PORT,
    ):
        self.allowed = tuple(host.strip().lower() for host in allowed_hosts if host.strip())
        if not self.allowed:
            raise ValueError("the prod-compat egress allow-list is empty")
        for pattern in self.allowed:
            normalize_host(pattern[2:] if pattern.startswith("*.") else pattern)
            if names_hugging_face(pattern):
                raise ValueError("the prod-compat egress allow-list names a Hugging Face host")
        self.container_address = str(ipaddress.IPv4Address(container_address))
        self.port = port
        self._resolver = resolver or self._resolve
        self._connector = connector or asyncio.open_connection
        self._server: Optional[asyncio.base_events.Server] = None
        self._slots = asyncio.Semaphore(MAX_RELAYED_CONNECTIONS)
        self._tasks: set[asyncio.Task] = set()

    @staticmethod
    async def _resolve(host: str, port: int) -> list[str]:
        infos = await asyncio.get_running_loop().getaddrinfo(
            host, port, type=socket.SOCK_STREAM
        )
        return [info[4][0] for info in infos]

    async def start(self, host: str = "0.0.0.0", port: int = EGRESS_RELAY_PORT) -> int:
        self._server = await asyncio.start_server(self._accept, host, port)
        return self._server.sockets[0].getsockname()[1]

    async def close(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
        for task in tuple(self._tasks):
            task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)

    async def _accept(self, reader, writer) -> None:
        task = asyncio.current_task()
        if task is not None:
            self._tasks.add(task)
        try:
            if self._slots.locked():
                raise EgressRefused("too many relayed connections")
            async with self._slots:
                await self._relay(reader, writer)
        except EgressRefused as exc:
            logger.warning(f"prod-compat egress refused: {exc}")
        except (OSError, asyncio.TimeoutError, asyncio.IncompleteReadError) as exc:
            logger.info(f"prod-compat egress connection ended: {type(exc).__name__}")
        finally:
            writer.close()
            if task is not None:
                self._tasks.discard(task)

    async def admitted_host(self, reader, peer: Any) -> tuple[str, bytes]:
        """The allowed host the ClientHello names and the bytes read so far."""

        if not peer or peer[0] != self.container_address:
            raise EgressRefused("the peer is not the placement container")
        buffered = bytearray()
        async with asyncio.timeout(CLIENT_HELLO_TIMEOUT_SECONDS):
            while True:
                block = await reader.read(16384)
                if not block:
                    raise EgressRefused("the client closed before its ClientHello")
                buffered.extend(block)
                if len(buffered) > MAX_CLIENT_HELLO_BYTES + 5 * 8:
                    raise EgressRefused("ClientHello too large")
                name = parse_client_hello_sni(bytes(buffered))
                if name is not None:
                    break
        host = normalize_host(name)
        if not host_allowed(host, self.allowed):
            raise EgressRefused("the server name is not on the prod-compat allow-list")
        return host, bytes(buffered)

    async def _relay(self, reader, writer) -> None:
        host, buffered = await self.admitted_host(reader, writer.get_extra_info("peername"))
        addresses = [address for address in await self._resolver(host, self.port) if public_address(address)]
        if not addresses:
            raise EgressRefused("the allowed host has no public address")
        async with asyncio.timeout(CONNECT_TIMEOUT_SECONDS):
            upstream_reader, upstream_writer = await self._connector(addresses[0], self.port)
        activity = {"at": asyncio.get_running_loop().time()}
        try:
            upstream_writer.write(buffered)
            await upstream_writer.drain()
            pipes = asyncio.gather(
                _pipe(reader, upstream_writer, activity),
                _pipe(upstream_reader, writer, activity),
            )
            watchdog = asyncio.ensure_future(_idle_watchdog(activity, pipes))
            try:
                await pipes
            finally:
                watchdog.cancel()
        finally:
            upstream_writer.close()


async def _idle_watchdog(activity: dict, pipes: asyncio.Future) -> None:
    """Cancel ``pipes`` once neither direction has carried a byte for ``IDLE_TIMEOUT_SECONDS``."""

    loop = asyncio.get_running_loop()
    while not pipes.done():
        remaining = activity["at"] + IDLE_TIMEOUT_SECONDS - loop.time()
        if remaining <= 0:
            pipes.cancel()
            return
        await asyncio.sleep(min(remaining, 30.0))


async def _pipe(reader, writer, activity: dict) -> None:
    loop = asyncio.get_running_loop()
    try:
        while True:
            block = await reader.read(65536)
            if not block:
                break
            activity["at"] = loop.time()
            writer.write(block)
            await writer.drain()
    finally:
        try:
            writer.write_eof()
        except (OSError, RuntimeError, AttributeError):
            pass
