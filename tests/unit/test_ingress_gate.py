"""The measured ingress gate, in process and on loopback.

The gate presents the placement's measured leaf G, the fake upstream presents the container leaf W
and the validator is a test sr25519 key. Limits are patched low where a real value would make a
test slow; the per-connection memory test runs at the real caps in a child interpreter.
"""

from __future__ import annotations

import ast
import asyncio
import contextlib
import functools
import hashlib
import json
import os
import random
import resource
import socket
import ssl
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from bittensor_wallet import Keypair
from chutes_agent import ingress_gate as gate_mod
from chutes_agent import workload_credentials as wc
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from chutes_guest_common import sig

from tests.unit.conftest import attested_certificate

VALIDATOR = Keypair.create_from_uri("//GateValidator")
MINER = Keypair.create_from_uri("//GateMiner")
OTHER = Keypair.create_from_uri("//GateOther")
REPO = Path(__file__).resolve().parents[2]
GATE_SOURCE = REPO / "src" / "chutes-agent" / "chutes_agent" / "ingress_gate.py"


# --- PKI and configuration ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=1)
def _pki():
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    issuer = attested_certificate(key)
    issuer_pem = issuer.public_bytes(serialization.Encoding.PEM)
    issuer_key = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.TraditionalOpenSSL,
        serialization.NoEncryption(),
    )

    def pair(config_id: str, serial: int):
        claims = wc.parse_claims_document(
            {
                "config_id": config_id,
                "chute_id": "chute-1",
                "user_id": "owner-1",
                "job_id": None,
                "server_id": "td-1",
                "container_repository": "org/image",
                "container_manifest_digest": "sha256:" + "a" * 64,
                "launch_token_sha256": "b" * 64,
                "issuer_spki_sha256": wc.spki_sha256(issuer),
                "delegation_serial": serial,
                "lease_id": None,
                "lease_generation": None,
                "process_incarnation": None,
                "issued_at": wc.rfc3339_utc(issuer.not_valid_before_utc),
            }
        )
        return wc.issue_measured_pair(
            issuer_cert_pem=issuer_pem, issuer_key_pem=issuer_key, claims=claims
        )

    w, g = pair("cfg-1", 1)
    other, _ = pair("cfg-2", 3)
    return SimpleNamespace(w=w, g=g, other=other)


def _loopback() -> str:
    return f"127.23.{random.randint(0, 255)}.{random.randint(2, 254)}"


def _gate_dir(
    directory: Path, *, upstream_host: str, forward_logging: bool = True, **overrides
) -> Path:
    pki = _pki()
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "gate.key").write_bytes(pki.g.key_pem)
    (directory / "gate.crt").write_bytes(pki.g.cert_pem)
    document = gate_mod.gate_config_document(
        config_id="cfg-1",
        primary_port=8000,
        logging_port=8001,
        upstream_host=upstream_host,
        container_leaf_certificate=pki.w.cert_pem.decode("ascii"),
        validator_ss58=VALIDATOR.ss58_address,
        miner_ss58=MINER.ss58_address,
        forward_logging=forward_logging,
    )
    # The placement relay (chutes_agent.egress) writes the placement's bridge into this field;
    # every upstream in these tests is on loopback.
    document["upstream_interface"] = "lo"
    document.update(overrides)
    (directory / "gate.json").write_text(json.dumps(document), encoding="ascii")
    return directory


def _spki_w() -> str:
    from cryptography import x509

    return wc.spki_sha256(x509.load_pem_x509_certificate(_pki().w.cert_pem))


def _client_context(*, maximum=None, alpn=None) -> ssl.SSLContext:
    """The validator's pinned client context: trust exactly G, no hostname check."""

    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.check_hostname = False
    context.verify_mode = ssl.CERT_REQUIRED
    context.load_verify_locations(cadata=_pki().g.cert_pem.decode("ascii"))
    context.verify_flags |= ssl.VERIFY_X509_PARTIAL_CHAIN
    if maximum is not None:
        context.maximum_version = maximum
    if alpn:
        context.set_alpn_protocols(alpn)
    return context


def _nonce(offset: int = 0) -> str:
    return f"{int(time.time()) + offset}.{os.urandom(8).hex()}"


def _signed(
    method: str,
    target: str,
    body: bytes = b"",
    *,
    headers=(),
    validator: str | None = None,
    miner: str | None = None,
    signer=VALIDATOR,
    spki: str | None = None,
    nonce: str | None = None,
    digest: str | None = None,
    signed_digest: str | None = None,
    version: str = "3",
    omit=(),
    signature: str | None = None,
    content_length: bool | None = None,
) -> bytes:
    validator = validator or VALIDATOR.ss58_address
    miner = miner or MINER.ss58_address
    nonce = nonce or _nonce()
    body_digest = hashlib.sha256(body).hexdigest() if body else ""
    header_digest = body_digest if digest is None else digest
    message_digest = header_digest if signed_digest is None else signed_digest
    message = sig.build_v3_instance_message(
        miner, validator, spki or _spki_w(), method, target, nonce, message_digest
    )
    signature = signature or signer.sign(message).hex()
    fields = [("Host", "chute-cfg-1"), *headers]
    if content_length or (
        content_length is None and (body or method in ("POST", "PUT", "PATCH"))
    ):
        fields.append(("Content-Length", str(len(body))))
    for name, value in (
        ("X-Chutes-Sig-Version", version),
        ("X-Chutes-Validator", validator),
        ("X-Chutes-Miner", miner),
        ("X-Chutes-Nonce", nonce),
        ("X-Chutes-Signature", signature),
        ("X-Chutes-Body-Sha256", header_digest),
    ):
        if name not in omit:
            fields.append((name, value))
    head = (
        f"{method} {target} HTTP/1.1\r\n"
        + "".join(f"{k}: {v}\r\n" for k, v in fields)
        + "\r\n"
    )
    return head.encode("latin-1") + body


def _status(response: bytes) -> int | None:
    if not response.startswith(b"HTTP/1.1 "):
        return None
    return int(response.split(b" ", 2)[1])


def _response_complete(data: bytes) -> bool:
    end = data.find(b"\r\n\r\n")
    if end < 0:
        return False
    head = data[:end].decode("latin-1").lower()
    body = data[end + 4 :]
    for line in head.split("\r\n")[1:]:
        if line.startswith("content-length:"):
            return len(body) >= int(line.split(":", 1)[1])
        if line.startswith("transfer-encoding:") and "chunked" in line:
            return body.endswith(b"0\r\n\r\n")
    return False


def _chunked_body(data: bytes) -> bytes:
    body = data[data.find(b"\r\n\r\n") + 4 :]
    out = b""
    while body:
        size_line, _sep, rest = body.partition(b"\r\n")
        size = int(size_line, 16)
        if size == 0:
            break
        out += rest[:size]
        body = rest[size + 2 :]
    return out


async def _open(host, port, *, source=None, context=None, server_hostname=""):
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setblocking(False)
    if source:
        sock.bind((source, 0))
    await asyncio.get_running_loop().sock_connect(sock, (host, port))
    return await asyncio.open_connection(
        sock=sock, ssl=context or _client_context(), server_hostname=server_hostname
    )


def _buffered(reader) -> bytes:
    """The bytes a StreamReader received before a stored connection error: its ``read()`` raises
    the stored error before returning them (CPython ``asyncio/streams.py``), so a response the gate
    sent just before its abortive SO_LINGER-0 close would otherwise read as ``b""``.
    """
    buffer = getattr(reader, "_buffer", None)
    if not buffer:
        return b""
    data = bytes(buffer)
    buffer.clear()
    return data


async def _read_response(reader, timeout: float = 5.0) -> bytes:
    out = b""
    try:
        while not _response_complete(out):
            chunk = await asyncio.wait_for(reader.read(65536), timeout)
            if not chunk:
                break
            out += chunk
    except (
        ConnectionError,
        ssl.SSLError,
        asyncio.IncompleteReadError,
        asyncio.TimeoutError,
    ):
        out += _buffered(reader)
    return out


async def _exchange(host, port, data: bytes, **kwargs) -> bytes:
    reader, writer = await _open(host, port, **kwargs)
    try:
        writer.write(data)
        await writer.drain()
        return await _read_response(reader)
    finally:
        writer.close()
        with contextlib.suppress(Exception):
            await writer.wait_closed()


async def _closed(reader, timeout: float = 3.0) -> bool:
    """True when the peer closed (EOF or reset) within ``timeout``."""

    try:
        while True:
            chunk = await asyncio.wait_for(reader.read(65536), timeout)
            if not chunk:
                return True
    except (ConnectionError, ssl.SSLError, asyncio.IncompleteReadError):
        return True
    except asyncio.TimeoutError:
        return False


async def _raw_closed(sock: socket.socket, timeout: float = 3.0) -> bool:
    loop = asyncio.get_running_loop()
    try:
        while True:
            data = await asyncio.wait_for(loop.sock_recv(sock, 65536), timeout)
            if not data:
                return True
    except (ConnectionError, OSError):
        return True
    except asyncio.TimeoutError:
        return False


# --- the fake upstream (the workload's SDK: TLS with W) ----------------------------------------------


async def _ok(upstream, request, reader, writer):
    body = b'{"ok":true}'
    writer.write(
        b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nX-Upstream: yes\r\n"
        b"Content-Length: %d\r\n\r\n%s" % (len(body), body)
    )
    await writer.drain()


class FakeUpstream:
    def __init__(
        self, directory: Path, leaf, behaviour=None, *, slow_body: bool = False
    ):
        self.directory = directory
        self.leaf = leaf
        self.behaviour = behaviour or _ok
        self.slow_body = slow_body
        self.requests: list = []
        self.connections = 0
        self.closed_events: list = []
        self.servers: list = []
        self.ports = ()

    async def start(self, host: str):
        self.directory.mkdir(parents=True, exist_ok=True)
        certificate, key = self.directory / "w.crt", self.directory / "w.key"
        certificate.write_bytes(self.leaf.cert_pem)
        key.write_bytes(self.leaf.key_pem)
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(str(certificate), str(key))
        for _ in range(2):
            self.servers.append(
                await asyncio.start_server(self._handle, host, 0, ssl=context)
            )
        self.ports = tuple(
            server.sockets[0].getsockname()[1] for server in self.servers
        )

    async def stop(self):
        for server in self.servers:
            server.close()
        for server in self.servers:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(server.wait_closed(), 2)

    async def _handle(self, reader, writer):
        self.connections += 1
        done = asyncio.Event()
        self.closed_events.append(done)
        try:
            head = await reader.readuntil(b"\r\n\r\n")
            lines = head[:-4].decode("latin-1").split("\r\n")
            method, target, _version = lines[0].split(" ")
            headers = [tuple(line.split(": ", 1)) for line in lines[1:]]
            length = 0
            for name, value in headers:
                if name.lower() == "content-length":
                    length = int(value)
            body = b""
            if self.slow_body:
                while len(body) < length:
                    body += await reader.read(min(32 * 1024, length - len(body)))
                    await asyncio.sleep(0.002)
            elif length:
                body = await reader.readexactly(length)
            request = SimpleNamespace(
                method=method, target=target, headers=headers, body=body
            )
            self.requests.append(request)
            await self.behaviour(self, request, reader, writer)
        except (
            asyncio.IncompleteReadError,
            ConnectionError,
            ssl.SSLError,
            asyncio.LimitOverrunError,
        ):
            pass
        finally:
            done.set()
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()


@contextlib.asynccontextmanager
async def _gate(
    tmp_path,
    *,
    behaviour=None,
    leaf=None,
    upstream_ports=None,
    slow_body=False,
    **config,
):
    pki = _pki()
    host = _loopback()
    upstream = FakeUpstream(
        tmp_path / "upstream", leaf or pki.w, behaviour, slow_body=slow_body
    )
    await upstream.start(host)
    loaded = gate_mod.load_config(
        _gate_dir(tmp_path / "creds", upstream_host=host, **config)
    )
    sockets = []
    for _ in range(2):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.bind((host, 0))
        sockets.append(sock)
    ports = [sock.getsockname()[1] for sock in sockets]
    task = asyncio.create_task(
        gate_mod.serve(
            loaded, sockets=sockets, upstream_ports=upstream_ports or upstream.ports
        )
    )
    for _ in range(500):
        current = gate_mod.CURRENT_GATE
        if current is not None and len(current.servers) == 2:
            break
        await asyncio.sleep(0.01)
    else:
        raise AssertionError("gate did not start")
    try:
        yield SimpleNamespace(
            host=host,
            ports=ports,
            gate=gate_mod.CURRENT_GATE,
            upstream=upstream,
            sockets=sockets,
        )
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        await upstream.stop()
        for sock in sockets:
            sock.close()


def _run(coro):
    return asyncio.run(coro)


def _quiet(gate) -> None:
    assert gate.slots == [0, 0]
    assert gate.body_reserved == 0


async def _settle(gate, timeout: float = 3.0) -> None:
    """Wait until every earlier connection of the test is released by the gate."""

    deadline = time.monotonic() + timeout
    while gate.connections and time.monotonic() < deadline:
        await asyncio.sleep(0.01)
    assert gate.connections == 0, gate.connections


# --- requests, configuration and limits -------------------------------------------------------------


def test_signed_request_is_forwarded_exactly_and_streamed(tmp_path):
    async def behaviour(upstream, request, reader, writer):
        if request.target == "/sse":
            writer.write(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n"
            )
            event = b"data: first\n\n"
            writer.write(b"%x\r\n%s\r\n" % (len(event), event))
            await writer.drain()
            await upstream.release.wait()
            event = b"data: second\n\n"
            writer.write(b"%x\r\n%s\r\n0\r\n\r\n" % (len(event), event))
            await writer.drain()
            return
        await _ok(upstream, request, reader, writer)

    async def scenario():
        async with _gate(tmp_path, behaviour=behaviour) as harness:
            harness.upstream.release = asyncio.Event()
            body = b'{"prompt":"hello"}' * 50
            raw = _signed(
                "POST",
                "/chat%2Fcompletions?a=1&b=%20x",
                body,
                headers=(
                    ("Content-Type", "application/json"),
                    ("X-E2E-Nonce", "abc"),
                    ("X-Chutes-Serialized", "true"),
                    ("Keep-Alive", "timeout=5"),
                    ("TE", "trailers"),
                    ("Connection", "keep-alive"),
                ),
            )
            response = await _exchange(harness.host, harness.ports[0], raw)
            assert _status(response) == 200, response
            assert b"X-Upstream: yes" in response and response.endswith(b'{"ok":true}')
            forwarded = harness.upstream.requests[-1]
            assert forwarded.method == "POST"
            assert forwarded.target == "/chat%2Fcompletions?a=1&b=%20x"
            assert forwarded.body == body
            names = {name.lower(): value for name, value in forwarded.headers}
            sent = raw.split(b"\r\n\r\n", 1)[0].decode("latin-1").split("\r\n")[1:]
            sent = dict(line.split(": ", 1) for line in sent)
            for name in (
                "X-Chutes-Sig-Version",
                "X-Chutes-Validator",
                "X-Chutes-Miner",
                "X-Chutes-Nonce",
                "X-Chutes-Signature",
                "X-Chutes-Body-Sha256",
                "Content-Type",
                "X-E2E-Nonce",
                "X-Chutes-Serialized",
                "Host",
            ):
                assert names[name.lower()] == sent[name], name
            assert names["content-length"] == str(len(body))
            assert not any(name.startswith("x-forwarded") for name in names)
            assert "keep-alive" not in names and "te" not in names
            assert names["connection"] == "close"
            # A body-less signed GET whose header carries the empty value.
            raw = _signed("GET", "/logs/stream?backfill=100")
            assert b"X-Chutes-Body-Sha256: \r\n" in raw
            response = await _exchange(harness.host, harness.ports[1], raw)
            assert _status(response) == 200
            forwarded = harness.upstream.requests[-1]
            assert (forwarded.method, forwarded.target, forwarded.body) == (
                "GET",
                "/logs/stream?backfill=100",
                b"",
            )
            assert (
                dict((n.lower(), v) for n, v in forwarded.headers)[
                    "x-chutes-body-sha256"
                ]
                == ""
            )
            # SSE chunks reach the validator before the upstream finishes.
            reader, writer = await _open(harness.host, harness.ports[0])
            writer.write(_signed("POST", "/sse", b"{}"))
            await writer.drain()
            seen = b""
            while b"data: first" not in seen:
                seen += await asyncio.wait_for(reader.read(65536), 5)
            assert b"data: second" not in seen
            harness.upstream.release.set()
            while not seen.endswith(b"0\r\n\r\n"):
                seen += await asyncio.wait_for(reader.read(65536), 5)
            assert _chunked_body(seen) == b"data: first\n\ndata: second\n\n"
            writer.close()
            await asyncio.sleep(0.05)
            _quiet(harness.gate)

    _run(scenario())


FORGED = {
    "no_headers": lambda: b"GET / HTTP/1.1\r\nHost: x\r\n\r\n",
    "version_1": lambda: _signed("GET", "/", version="1"),
    "version_2": lambda: _signed("GET", "/", version="2"),
    "version_absent": lambda: _signed("GET", "/", omit=("X-Chutes-Sig-Version",)),
    "other_validator": lambda: _signed(
        "GET", "/", validator=OTHER.ss58_address, signer=OTHER
    ),
    "other_miner": lambda: _signed("GET", "/", miner=OTHER.ss58_address),
    "spki_of_g": lambda: _signed("GET", "/", spki=_spki_g()),
    "foreign_spki": lambda: _signed("GET", "/", spki="c" * 64),
    "other_method": lambda: _resign("GET", "/", sign_method="POST"),
    "query_reordered": lambda: _resign("GET", "/x?a=1&b=2", sign_target="/x?b=2&a=1"),
    "encoded_slash": lambda: _resign("GET", "/a%2Fb", sign_target="/a/b"),
    "other_body": lambda: _signed(
        "POST", "/", b"real", signed_digest=hashlib.sha256(b"x").hexdigest()
    ),
    "malformed_nonce": lambda: _signed("GET", "/", nonce="12345"),
    "stale_nonce": lambda: _signed("GET", "/", nonce=_nonce(-540)),
    "future_nonce": lambda: _signed("GET", "/", nonce=_nonce(30)),
    "malformed_signature": lambda: _signed("GET", "/", signature="ab" * 63),
    "no_body_digest": lambda: _signed("GET", "/", omit=("X-Chutes-Body-Sha256",)),
    "two_body_digests": lambda: _signed(
        "GET", "/", headers=(("X-Chutes-Body-Sha256", ""),)
    ),
    "upper_case_digest": lambda: _signed(
        "POST", "/", b"abc", digest=hashlib.sha256(b"abc").hexdigest().upper()
    ),
    "short_digest": lambda: _signed("POST", "/", b"abc", digest="ab" * 16),
    "digest_with_empty_body": lambda: _signed(
        "POST", "/", b"", digest=hashlib.sha256(b"x").hexdigest(), content_length=True
    ),
    "empty_value_with_body": lambda: _signed("POST", "/", b"abc", digest=""),
    "mismatched_digest_unsigned": lambda: _signed(
        "POST",
        "/",
        b"abc",
        digest=hashlib.sha256(b"xyz").hexdigest(),
        signed_digest=hashlib.sha256(b"abc").hexdigest(),
    ),
}


def _spki_g() -> str:
    from cryptography import x509

    return wc.spki_sha256(x509.load_pem_x509_certificate(_pki().g.cert_pem))


def _resign(method, target, *, sign_method=None, sign_target=None) -> bytes:
    nonce = _nonce()
    message = sig.build_v3_instance_message(
        MINER.ss58_address,
        VALIDATOR.ss58_address,
        _spki_w(),
        sign_method or method,
        sign_target or target,
        nonce,
        "",
    )
    return _signed(method, target, nonce=nonce, signature=VALIDATOR.sign(message).hex())


@pytest.mark.parametrize("case", sorted(FORGED))
def test_unsigned_or_forged_requests_never_reach_the_upstream(
    tmp_path, case, monkeypatch
):
    closes = []
    original = gate_mod._close_connection

    async def spy(connection, *, abortive):
        closes.append(abortive)
        await original(connection, abortive=abortive)

    monkeypatch.setattr(gate_mod, "_close_connection", spy)

    async def scenario():
        async with _gate(tmp_path) as harness:
            response = await _exchange(harness.host, harness.ports[0], FORGED[case]())
            assert _status(response) in (400, 401), (case, response)
            await asyncio.sleep(0.05)
            assert harness.upstream.connections == 0
            assert harness.gate.nonces.size == 0
            _quiet(harness.gate)
            assert closes == [True]

    _run(scenario())


def test_nonce_is_single_use_and_unauthenticated_requests_do_not_burn_it(
    tmp_path, monkeypatch
):
    async def scenario():
        async with _gate(tmp_path) as harness:
            raw = _signed("GET", "/once")
            assert _status(await _exchange(harness.host, harness.ports[0], raw)) == 200
            assert _status(await _exchange(harness.host, harness.ports[0], raw)) == 401
            nonce = _nonce()
            forged = _signed("GET", "/burn", nonce=nonce, signature="ab" * 64)
            assert (
                _status(await _exchange(harness.host, harness.ports[0], forged)) == 401
            )
            genuine = _signed("GET", "/burn", nonce=nonce)
            assert (
                _status(await _exchange(harness.host, harness.ports[0], genuine)) == 200
            )
            # The nonce is recorded at verification, before the body: a genuine head whose body
            # then differs from its signed digest (400) has consumed its nonce.
            bad = _signed(
                "POST", "/x", b"real body", digest=hashlib.sha256(b"other").hexdigest()
            )
            assert _status(await _exchange(harness.host, harness.ports[0], bad)) == 400
            assert _status(await _exchange(harness.host, harness.ports[0], bad)) == 401
            # A full cache answers 503 and never evicts an unexpired nonce.
            monkeypatch.setattr(gate_mod, "NONCE_CACHE_MAX", harness.gate.nonces.size)
            fresh = _signed("GET", "/full")
            response = await _exchange(harness.host, harness.ports[0], fresh)
            assert _status(response) == 503 and b"Retry-After: 1" in response
            assert _status(await _exchange(harness.host, harness.ports[0], raw)) == 401
            await asyncio.sleep(0.05)
            _quiet(harness.gate)

    _run(scenario())


def test_no_byte_of_an_unverified_body_is_forwarded(tmp_path, monkeypatch):
    held = []
    original = gate_mod._upstream_write

    def spy(upstream, chunk):
        assert len(chunk) <= gate_mod.UPSTREAM_CHUNK_BYTES
        result = original(upstream, chunk)
        held.append(result)
        return result

    monkeypatch.setattr(gate_mod, "_upstream_write", spy)

    async def scenario():
        async with _gate(tmp_path, slow_body=True) as harness:
            gate = harness.gate
            mismatch = _signed(
                "POST", "/m", b"payload", digest=hashlib.sha256(b"else").hexdigest()
            )
            assert (
                _status(await _exchange(harness.host, harness.ports[0], mismatch))
                == 400
            )
            assert harness.upstream.connections == 0
            # A stalled body meets the idle deadline (patched low): 408, nothing forwarded.
            monkeypatch.setattr(gate_mod, "BODY_IDLE_SECONDS", 0.3)
            body = b"x" * 1000
            raw = _signed("POST", "/stall", body)
            reader, writer = await _open(harness.host, harness.ports[0])
            writer.write(raw[:-500])
            await writer.drain()
            response = await _read_response(reader)
            assert _status(response) == 408
            writer.close()
            assert harness.upstream.connections == 0
            # A declared length over the cap: 413 at the head.
            monkeypatch.setattr(gate_mod, "MAX_BODY_BYTES", 100)
            assert (
                _status(
                    await _exchange(
                        harness.host,
                        harness.ports[0],
                        _signed("POST", "/b", b"y" * 101),
                    )
                )
                == 413
            )
            monkeypatch.setattr(gate_mod, "MAX_BODY_BYTES", 256 * 1024 * 1024)
            # A reservation that does not fit the body budget: 503 + Retry-After at verification.
            monkeypatch.setattr(gate_mod, "BODY_BUDGET_BYTES", 50)
            response = await _exchange(
                harness.host, harness.ports[0], _signed("POST", "/b", b"z" * 51)
            )
            assert _status(response) == 503 and b"Retry-After" in response
            assert gate.body_reserved == 0
            monkeypatch.setattr(gate_mod, "BODY_BUDGET_BYTES", 256 * 1024 * 1024)
            assert harness.upstream.connections == 0
            # A validly signed body of several MiB reaches a slowly reading upstream complete, in
            # chunks of at most 16 KiB, never holding more than the request's 64 KiB budget.
            big = os.urandom(4 * 1024 * 1024 + 123)
            response = await _exchange(
                harness.host, harness.ports[0], _signed("POST", "/big", big)
            )
            assert _status(response) == 200
            assert harness.upstream.requests[-1].body == big
            assert held and max(held) <= gate_mod.REQUEST_BUFFER_BUDGET, max(held)
            await asyncio.sleep(0.05)
            _quiet(gate)

    _run(scenario())


def _shapes():
    body = b"abc"
    return {
        "transfer_encoding": _signed(
            "POST", "/", body, headers=(("Transfer-Encoding", "chunked"),)
        ),
        "upgrade": _signed(
            "GET", "/", headers=(("Upgrade", "websocket"), ("Connection", "Upgrade"))
        ),
        "expect": _signed("POST", "/", body, headers=(("Expect", "100-continue"),)),
        "connect": b"CONNECT example.com:443 HTTP/1.1\r\nHost: example.com\r\n\r\n",
        "trace": _signed("TRACE", "/"),
        "absolute_form": _signed("GET", "http://example.com/"),
        "authority_form": b"GET example.com:443 HTTP/1.1\r\nHost: x\r\n\r\n",
        "asterisk_form": _signed("OPTIONS", "*"),
        "h2c_preface": b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n",
        "duplicate_content_length": _signed(
            "POST", "/", body, headers=(("Content-Length", "3"),)
        ),
        "repeated_signature": _signed(
            "GET", "/", headers=(("X-Chutes-Signature", "ab" * 64),)
        ),
        "non_ascii_target": "GET /café HTTP/1.1\r\nHost: x\r\n\r\n".encode("latin-1"),
    }


def test_unsupported_http_shapes_are_refused(tmp_path):
    async def scenario():
        async with _gate(tmp_path) as harness:
            for name, raw in _shapes().items():
                response = await _exchange(harness.host, harness.ports[0], raw)
                status = _status(response)
                assert status is not None and 400 <= status < 500, (name, response)
            await asyncio.sleep(0.05)
            assert harness.upstream.connections == 0
            assert harness.gate.nonces.size == 0
            _quiet(harness.gate)

    _run(scenario())


def test_private_source_paths_are_refused_even_when_signed(tmp_path):
    async def scenario():
        async with _gate(tmp_path) as harness:
            for target in (
                "/_conn_stats",
                "/_metrics",
                "/x/_metrics",
                "/%5Fconn_stats",
                "/_metrics?x=1",
            ):
                response = await _exchange(
                    harness.host, harness.ports[0], _signed("GET", target)
                )
                assert _status(response) == 403, target
            assert harness.upstream.connections == 0

    _run(scenario())


@pytest.mark.parametrize("forward_logging", [True, False])
def test_encrypted_image_logging_listener_refuses_signed_requests(
    tmp_path, caplog, forward_logging
):
    """An owner-encrypted image's gate (``forward_logging`` False) refuses every request on the
    logging listener, a validator-signed ``/logs/stream`` and ``/logs/read`` included, and never
    opens the container's 8001; its primary listener forwards. A plain launch's gate
    (``forward_logging`` True) forwards the same signed logging requests."""

    caplog.set_level("WARNING", logger="chutes_agent.ingress_gate")

    async def scenario():
        async with _gate(tmp_path, forward_logging=forward_logging) as harness:
            assert harness.gate.forwarding == (True, forward_logging)
            statuses = []
            for raw in (
                _signed("GET", "/logs/stream?backfill=100"),
                _signed("GET", "/logs/read/chute.log"),
                _signed("GET", "/_alive"),
            ):
                response = await _exchange(harness.host, harness.ports[1], raw)
                statuses.append(_status(response))
            forwarded_logging = [
                request.target for request in harness.upstream.requests
            ]
            # An unsigned request on the logging listener: refused there as well.
            unsigned = await _exchange(
                harness.host, harness.ports[1], b"GET /logs HTTP/1.1\r\nHost: x\r\n\r\n"
            )
            # The primary listener is unaffected.
            primary = await _exchange(
                harness.host, harness.ports[0], _signed("POST", "/chat", b"{}")
            )
            assert _status(primary) == 200 and primary.endswith(b'{"ok":true}')
            await asyncio.sleep(0.3)
            _quiet(harness.gate)
            return (
                statuses,
                forwarded_logging,
                _status(unsigned),
                harness.upstream.requests,
            )

    statuses, forwarded_logging, unsigned, requests = _run(scenario())
    # The refusal log (flushed when the gate stops): reason and count only.
    refused = sum(
        int(record.getMessage().split(" request(s)", 1)[0].rsplit(" ", 1)[1])
        for record in caplog.records
        if "logging port closed for an encrypted image or isolated endpoint"
        in record.getMessage()
    )
    if forward_logging:
        assert statuses == [200, 200, 200]
        assert forwarded_logging == [
            "/logs/stream?backfill=100",
            "/logs/read/chute.log",
            "/_alive",
        ]
        assert unsigned == 401
        assert refused == 0
    else:
        assert statuses == [403, 403, 403] and unsigned == 403
        assert forwarded_logging == []
        # Only the primary request ever reached an upstream.
        assert [request.target for request in requests] == ["/chat"]
        assert refused == 4


def test_every_request_on_a_kept_alive_connection_is_verified(tmp_path):
    async def scenario():
        async with _gate(tmp_path) as harness:
            reader, writer = await _open(harness.host, harness.ports[0])
            writer.write(_signed("GET", "/first"))
            await writer.drain()
            assert _status(await _read_response(reader)) == 200
            writer.write(b"GET /second HTTP/1.1\r\nHost: x\r\n\r\n")
            await writer.drain()
            assert _status(await _read_response(reader)) == 401
            assert await _closed(reader)
            writer.close()
            assert [request.target for request in harness.upstream.requests] == [
                "/first"
            ]

    _run(scenario())


def test_upstream_trust_is_the_container_leaf_only(tmp_path, monkeypatch):
    async def one_xx(upstream, request, reader, writer):
        writer.write(
            b"HTTP/1.1 100 Continue\r\n\r\nHTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n"
        )
        await writer.drain()

    async def malformed(upstream, request, reader, writer):
        writer.write(b"HTTP/9 OK\r\n\r\n")
        await writer.drain()

    async def many_fields(upstream, request, reader, writer):
        writer.write(
            b"HTTP/1.1 200 OK\r\n"
            + b"".join(b"X-F%d: v\r\n" % i for i in range(20))
            + b"\r\n"
        )
        await writer.drain()

    async def broken_chunks(upstream, request, reader, writer):
        writer.write(
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nabcde\r\nZZ\r\n"
        )
        await writer.drain()

    async def scenario():
        # Another leaf: 502, and no request byte reaches that upstream.
        async with _gate(tmp_path / "a", leaf=_pki().other) as harness:
            response = await _exchange(
                harness.host, harness.ports[0], _signed("GET", "/")
            )
            assert _status(response) == 502
            assert harness.upstream.requests == []
        # Upstream down: 502, one attempt.
        async with _gate(tmp_path / "b", upstream_ports=(1, 1)) as harness:
            response = await _exchange(
                harness.host, harness.ports[0], _signed("GET", "/")
            )
            assert _status(response) == 502
            _quiet(harness.gate)
        for name, behaviour in (("c", one_xx), ("d", malformed), ("e", many_fields)):
            monkeypatch.setattr(gate_mod, "MAX_FIELDS", 8)
            async with _gate(tmp_path / name, behaviour=behaviour) as harness:
                response = await _exchange(
                    harness.host, harness.ports[0], _signed("GET", "/")
                )
                assert _status(response) == 502, (name, response)
                _quiet(harness.gate)
        monkeypatch.setattr(gate_mod, "MAX_FIELDS", 128)
        async with _gate(tmp_path / "f", behaviour=broken_chunks) as harness:
            reader, writer = await _open(harness.host, harness.ports[0])
            writer.write(_signed("GET", "/"))
            await writer.drain()
            assert await _closed(reader)
            writer.close()
            await asyncio.sleep(0.05)
            _quiet(harness.gate)

    _run(scenario())


@pytest.mark.parametrize("server_hostname", ["chute-cfg-1", "another.example", ""])
def test_listener_is_tls13_http11_only(tmp_path, server_hostname):
    async def scenario():
        async with _gate(tmp_path) as harness:
            with pytest.raises((ssl.SSLError, ConnectionError)):
                await _exchange(
                    harness.host,
                    harness.ports[0],
                    _signed("GET", "/"),
                    context=_client_context(maximum=ssl.TLSVersion.TLSv1_2),
                )
            reader, writer = await _open(
                harness.host,
                harness.ports[0],
                context=_client_context(alpn=["h2", "http/1.1"]),
                server_hostname=server_hostname,
            )
            ssl_object = writer.get_extra_info("ssl_object")
            assert ssl_object.version() == "TLSv1.3"
            assert ssl_object.selected_alpn_protocol() == "http/1.1"
            assert ssl_object.getpeercert(binary_form=True) == _der(_pki().g.cert_pem)
            writer.write(_signed("GET", "/"))
            await writer.drain()
            assert _status(await _read_response(reader)) == 200
            await asyncio.sleep(0.05)
            session = ssl_object.session
            assert session is None or not session.has_ticket
            writer.close()
            reader, writer = await _open(
                harness.host, harness.ports[0], context=_client_context(alpn=["h2"])
            )
            assert writer.get_extra_info("ssl_object").selected_alpn_protocol() is None
            writer.close()

    _run(scenario())


def _der(pem: bytes) -> bytes:
    from cryptography import x509

    return x509.load_pem_x509_certificate(pem).public_bytes(serialization.Encoding.DER)


CONFIG_CASES = {
    "unknown_key": lambda d: _patch_json(d, extra="x"),
    "missing_key": lambda d: _patch_json(d, drop="miner_ss58"),
    "non_ip_upstream": lambda d: _patch_json(d, upstream_host="container.local"),
    # The upstream interface is required and is an interface name.
    "missing_interface": lambda d: _patch_json(d, drop="upstream_interface"),
    "null_interface": lambda d: _patch_json(d, upstream_interface=None),
    "empty_interface": lambda d: _patch_json(d, upstream_interface=""),
    "long_interface": lambda d: _patch_json(d, upstream_interface="podman0123abcd56"),
    "path_interface": lambda d: _patch_json(d, upstream_interface="../podman0"),
    "three_listeners": lambda d: _patch_json(
        d,
        listeners=[
            {"port": 8000, "upstream_port": 8000},
            {"port": 8001, "upstream_port": 8001},
            {"port": 8002, "upstream_port": 8002},
        ],
    ),
    "swapped_upstreams": lambda d: _patch_json(
        d,
        listeners=[
            {"port": 8000, "upstream_port": 8001},
            {"port": 8001, "upstream_port": 8000},
        ],
    ),
    "same_port": lambda d: _patch_json(
        d,
        listeners=[
            {"port": 8000, "upstream_port": 8000},
            {"port": 8000, "upstream_port": 8001},
        ],
    ),
    # Only the logging listener may have no upstream.
    "null_primary_upstream": lambda d: _patch_json(
        d,
        listeners=[
            {"port": 8000, "upstream_port": None},
            {"port": 8001, "upstream_port": 8001},
        ],
    ),
    "foreign_key": lambda d: (d / "gate.key").write_bytes(_pki().w.key_pem),
    "two_certificates": lambda d: _patch_json(
        d,
        container_leaf_certificate=(_pki().w.cert_pem + _pki().other.cert_pem).decode(),
    ),
}


def _patch_json(directory: Path, *, drop=None, **changes):
    document = json.loads((directory / "gate.json").read_text())
    if drop:
        document.pop(drop)
    document.update(changes)
    (directory / "gate.json").write_text(json.dumps(document))


@pytest.mark.parametrize("case", sorted(CONFIG_CASES) + ["verifier_unavailable"])
def test_config_and_credentials_are_strict(tmp_path, monkeypatch, case):
    directory = _gate_dir(tmp_path / "creds", upstream_host="10.88.0.2")
    served = []

    async def never(*args, **kwargs):  # pragma: no cover - reaching it fails the test
        served.append(args)

    monkeypatch.setattr(gate_mod, "serve", never)
    monkeypatch.setenv("CREDENTIALS_DIRECTORY", str(directory))
    if case == "verifier_unavailable":
        monkeypatch.setitem(sys.modules, "bittensor_wallet", None)
    else:
        CONFIG_CASES[case](directory)
    assert gate_mod.main() != 0
    assert served == []


def test_valid_configuration_loads(tmp_path):
    config = gate_mod.load_config(
        _gate_dir(tmp_path / "creds", upstream_host="10.88.0.2")
    )
    assert config.listeners == ((8000, 8000), (8001, 8001))
    assert config.container_leaf_spki_sha256 == _spki_w()
    assert config.upstream_host == "10.88.0.2"
    assert config.upstream_interface == "lo"
    # An owner-encrypted image's gate: the logging listener has no upstream.
    closed = _gate_dir(
        tmp_path / "closed", upstream_host="10.88.0.2", forward_logging=False
    )
    document = json.loads((closed / "gate.json").read_text())
    assert document["listeners"] == [
        {"port": 8000, "upstream_port": 8000},
        {"port": 8001, "upstream_port": None},
    ]
    assert gate_mod.load_config(closed).listeners == ((8000, 8000), (8001, None))


def test_the_written_credentials_name_the_placement_bridge(tmp_path, monkeypatch):
    """``gate.json`` as the relay writes it carries the placement's bridge (the name
    ``egress.placement_names`` gives the network it creates), and the gate loads it."""
    from chutes_agent import egress

    identity = {
        "server_id": "td-1",
        "enrollment_generation": 1,
        "config_id": "cfg-1",
        "placement_generation": 1,
    }
    digest, bridge, _network, _table = egress.placement_names(identity)
    assert gate_mod.upstream_interface(digest[:9]) == bridge
    monkeypatch.setattr(gate_mod, "GATE_CREDENTIAL_ROOT", tmp_path / "gates")
    pki = _pki()
    document = gate_mod.gate_config_document(
        config_id="cfg-1",
        primary_port=8000,
        logging_port=8001,
        upstream_host="10.89.0.2",
        container_leaf_certificate=pki.w.cert_pem.decode("ascii"),
        validator_ss58=VALIDATOR.ss58_address,
        miner_ss58=MINER.ss58_address,
        forward_logging=True,
    )
    assert "upstream_interface" not in document
    directory = gate_mod.write_gate_credentials(
        digest[:9], key_pem=pki.g.key_pem, cert_pem=pki.g.cert_pem, config=document
    )
    written = json.loads((directory / "gate.json").read_text())
    assert written == {**document, "upstream_interface": bridge}
    assert gate_mod.load_config(directory).upstream_interface == bridge
    with pytest.raises(ValueError):
        gate_mod.upstream_interface("not-a-digest")


def test_the_upstream_socket_is_bound_to_the_configured_interface(
    tmp_path, monkeypatch
):
    """Every upstream socket is bound to the configured interface before it connects, so
    the routing table never chooses the upstream leg's interface (a route the host installs for
    the container's address cannot take it out of the NIC) and only packets arriving on that
    interface reach the socket. With the interface absent nothing is connected: 502."""
    bound = []
    original = gate_mod._bind_to_interface

    def spy(sock, interface):
        original(sock, interface)
        device = sock.getsockopt(socket.SOL_SOCKET, socket.SO_BINDTODEVICE, 16)
        connected = True
        try:
            sock.getpeername()
        except OSError:
            connected = False
        bound.append((interface, device.rstrip(b"\0"), connected))

    monkeypatch.setattr(gate_mod, "_bind_to_interface", spy)

    async def scenario():
        async with _gate(tmp_path / "bound") as harness:
            for target in ("/one", "/two"):
                response = await _exchange(
                    harness.host, harness.ports[0], _signed("GET", target)
                )
                assert _status(response) == 200, response
            assert harness.upstream.connections == 2
            assert bound == [("lo", b"lo", False)] * 2
            await asyncio.sleep(0.05)
            _quiet(harness.gate)
        del bound[:]
        absent = gate_mod.upstream_interface("fffffffff")
        async with _gate(tmp_path / "absent", upstream_interface=absent) as harness:
            assert harness.gate.config.upstream_interface == absent
            response = await _exchange(
                harness.host, harness.ports[0], _signed("GET", "/absent")
            )
            assert _status(response) == 502, response
            assert harness.upstream.connections == 0
            assert bound == []
            await asyncio.sleep(0.05)
            _quiet(harness.gate)

    _run(scenario())


def test_rejections_log_header_names_never_values(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(gate_mod, "LOG_WINDOW_SECONDS", 0.5)
    caplog.set_level("WARNING", logger="chutes_agent.ingress_gate")
    secrets_seen = []

    async def scenario():
        async with _gate(tmp_path) as harness:
            for _ in range(5):
                raw = _signed("POST", "/x", b"secret-body", signature="ab" * 64)
                secrets_seen.append(raw)
                assert (
                    _status(await _exchange(harness.host, harness.ports[0], raw)) == 401
                )
            await asyncio.sleep(0.8)

    _run(scenario())
    lines = [
        record.getMessage()
        for record in caplog.records
        if "signature does not verify" in record.getMessage()
    ]
    assert len(lines) == 1 and "5 request(s)" in lines[0], lines
    assert "X-Chutes-Signature" in lines[0]
    text = "\n".join(record.getMessage() for record in caplog.records)
    for raw in secrets_seen:
        head = raw.split(b"\r\n\r\n")[0].decode("latin-1")
        for line in head.split("\r\n")[1:]:
            value = line.split(": ", 1)[1]
            if len(value) > 8:
                assert value not in text, line
    assert "secret-body" not in text


def test_readiness_after_both_binds(tmp_path, monkeypatch):
    notify_path = tmp_path / "n.sock"
    notify = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    notify.bind(str(notify_path))
    notify.setblocking(False)
    monkeypatch.setenv("NOTIFY_SOCKET", str(notify_path))

    async def scenario():
        host = _loopback()
        config = gate_mod.load_config(_gate_dir(tmp_path / "creds", upstream_host=host))
        sockets = []
        for _ in range(2):
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.bind((host, 0))
            sockets.append(sock)
        task = asyncio.create_task(
            gate_mod.serve(config, sockets=sockets, upstream_ports=(1, 1))
        )
        loop = asyncio.get_running_loop()
        message = await asyncio.wait_for(loop.sock_recv(notify, 64), 5)
        assert message == b"READY=1"
        for sock in sockets:
            assert sock.getsockopt(socket.SOL_SOCKET, socket.SO_ACCEPTCONN) == 1
        assert len(gate_mod.CURRENT_GATE.servers) == 2
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        for sock in sockets:
            sock.close()

    try:
        _run(scenario())
    finally:
        notify.close()


def test_parse_limits_budgets_and_timeouts(tmp_path, monkeypatch):
    async def holding(upstream, request, reader, writer):
        await upstream.release.wait()
        await _ok(upstream, request, reader, writer)

    async def scenario():
        async with _gate(tmp_path, behaviour=holding) as harness:
            harness.upstream.release = asyncio.Event()
            harness.upstream.release.set()
            port = harness.ports[0]
            monkeypatch.setattr(gate_mod, "MAX_LINE_BYTES", 256)
            assert (
                _status(
                    await _exchange(harness.host, port, _signed("GET", "/" + "a" * 300))
                )
                == 431
            )
            long_field = _signed("GET", "/", headers=(("X-Long", "v" * 300),))
            assert _status(await _exchange(harness.host, port, long_field)) == 431
            monkeypatch.setattr(gate_mod, "MAX_LINE_BYTES", 16 * 1024)
            monkeypatch.setattr(gate_mod, "MAX_FIELDS", 8)
            many = _signed(
                "GET", "/", headers=tuple((f"X-F{i}", "v") for i in range(3))
            )
            assert _status(await _exchange(harness.host, port, many)) == 431
            monkeypatch.setattr(gate_mod, "MAX_FIELDS", 128)
            monkeypatch.setattr(gate_mod, "MAX_HEAD_BYTES", 1024)
            big_head = _signed(
                "GET", "/", headers=tuple((f"X-H{i}", "v" * 100) for i in range(10))
            )
            assert _status(await _exchange(harness.host, port, big_head)) == 431
            monkeypatch.setattr(gate_mod, "MAX_HEAD_BYTES", 64 * 1024)
            monkeypatch.setattr(gate_mod, "HEAD_BUDGET_BYTES", 100)
            response = await _exchange(harness.host, port, _signed("GET", "/"))
            assert _status(response) == 503 and b"Retry-After" in response
            monkeypatch.setattr(gate_mod, "HEAD_BUDGET_BYTES", 32 * 1024 * 1024)
            monkeypatch.setattr(gate_mod, "HEAD_QUOTA_PER_SOURCE", 100)
            response = await _exchange(harness.host, port, _signed("GET", "/"))
            assert _status(response) == 503 and b"Retry-After" in response
            monkeypatch.setattr(gate_mod, "HEAD_QUOTA_PER_SOURCE", 4 * 1024 * 1024)
            assert (
                harness.gate.head_bytes == 0 and harness.gate.head_bytes_by_source == {}
            )
            assert harness.upstream.connections == 0
            # Verified-request slots per listener.
            monkeypatch.setattr(gate_mod, "VERIFIED_SLOTS", (1, 1))
            harness.upstream.release.clear()
            first_reader, first_writer = await _open(harness.host, port)
            first_writer.write(_signed("GET", "/held"))
            await first_writer.drain()
            for _ in range(200):
                if harness.gate.slots[0] == 1:
                    break
                await asyncio.sleep(0.01)
            response = await _exchange(harness.host, port, _signed("GET", "/second"))
            assert _status(response) == 503 and b"Retry-After" in response
            harness.upstream.release.set()
            assert _status(await _read_response(first_reader)) == 200
            first_writer.close()
            monkeypatch.setattr(gate_mod, "VERIFIED_SLOTS", (320, 64))
            await asyncio.sleep(0.05)
            # The connection cap.
            await _settle(harness.gate)
            monkeypatch.setattr(gate_mod, "MAX_CONNECTIONS", 2)
            held = [await _open(harness.host, port) for _ in range(2)]
            third = socket.create_connection((harness.host, port))
            third.setblocking(False)
            assert await _raw_closed(third)
            third.close()
            for _reader, writer in held:
                writer.close()
            await asyncio.sleep(0.1)
            monkeypatch.setattr(gate_mod, "MAX_CONNECTIONS", 2048)
            # A slow header sender is closed after the first-head deadline; a stalled verified
            # body after its idle deadline; a pipelined second request closes the connection; an
            # idle kept-alive connection closes after the keep-alive timeout.
            monkeypatch.setattr(gate_mod, "FIRST_HEAD_DEADLINE_SECONDS", 0.3)
            reader, writer = await _open(harness.host, port)
            writer.write(b"GET / HT")
            await writer.drain()
            assert await _closed(reader)
            writer.close()
            monkeypatch.setattr(gate_mod, "BODY_IDLE_SECONDS", 0.3)
            reader, writer = await _open(harness.host, port)
            raw = _signed("POST", "/body", b"q" * 100)
            writer.write(raw[:-50])
            await writer.drain()
            assert _status(await _read_response(reader)) == 408
            writer.close()
            reader, writer = await _open(harness.host, port)
            harness.upstream.release.clear()
            writer.write(_signed("GET", "/pipe"))
            await writer.drain()
            await asyncio.sleep(0.1)
            writer.write(_signed("GET", "/pipe2"))
            await writer.drain()
            assert await _closed(reader)
            harness.upstream.release.set()
            writer.close()
            monkeypatch.setattr(gate_mod, "KEEPALIVE_SECONDS", 0.3)
            reader, writer = await _open(harness.host, port)
            writer.write(_signed("GET", "/keep"))
            await writer.drain()
            assert _status(await _read_response(reader)) == 200
            assert await _closed(reader)
            writer.close()
            targets = [request.target for request in harness.upstream.requests]
            assert (
                "/second" not in targets
                and "/body" not in targets
                and "/pipe2" not in targets
            )
            await asyncio.sleep(0.1)
            _quiet(harness.gate)

    _run(scenario())


def test_client_disconnect_cancels_the_upstream_exchange(tmp_path):
    async def endless(upstream, request, reader, writer):
        writer.write(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n")
        try:
            while True:
                writer.write(b"6\r\ntoken \r\n")
                await writer.drain()
                await asyncio.sleep(0.01)
        except (ConnectionError, ssl.SSLError):
            pass

    async def scenario():
        async with _gate(tmp_path, behaviour=endless) as harness:
            reader, writer = await _open(harness.host, harness.ports[0])
            writer.write(_signed("POST", "/stream", b"{}"))
            await writer.drain()
            seen = b""
            while b"token" not in seen:
                seen += await asyncio.wait_for(reader.read(65536), 5)
            writer.transport.abort()
            await asyncio.wait_for(harness.upstream.closed_events[0].wait(), 5)
            await asyncio.sleep(0.05)
            _quiet(harness.gate)
            assert harness.gate.live == set()
            tasks = [
                task
                for task in asyncio.all_tasks()
                if "_forward" in repr(task.get_coro())
            ]
            assert tasks == []

    _run(scenario())


def test_gate_imports_stay_within_the_allowed_modules():
    tree = ast.parse(GATE_SOURCE.read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "no relative imports"
            imported.add(node.module)
    allowed_third_party = {"chutes_guest_common.sig"}
    for name in imported:
        top = name.split(".")[0]
        if top == "cryptography" or name in allowed_third_party:
            continue
        assert top in sys.stdlib_module_names, name
    for forbidden in ("aiohttp", "yarl", "bittensor_wallet", "loguru", "pydantic"):
        assert not any(name.split(".")[0] == forbidden for name in imported), forbidden
    # The body-digest header name comes from chutes_guest_common.sig, never a literal here.
    assert "X-Chutes-Body-Sha256" not in GATE_SOURCE.read_text(encoding="utf-8")
    # No stock asyncio TLS transport on either leg.
    source = GATE_SOURCE.read_text(encoding="utf-8")
    for needle in ("start_tls(", "ssl=self", "ssl=context", "open_connection("):
        assert needle not in source, needle


# --- the closed world of pre-authentication pools, the record parser, socket options ---------------


def _record(content_type: int, payload: bytes, version: bytes = b"\x03\x01") -> bytes:
    return bytes([content_type]) + version + len(payload).to_bytes(2, "big") + payload


def _client_hello_message() -> bytes:
    """A real TLS 1.3 ClientHello handshake message (4-byte header + body) from OpenSSL."""

    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE
    context.minimum_version = ssl.TLSVersion.TLSv1_3
    incoming, outgoing = ssl.MemoryBIO(), ssl.MemoryBIO()
    engine = context.wrap_bio(incoming, outgoing, server_hostname=None)
    with contextlib.suppress(ssl.SSLWantReadError):
        engine.do_handshake()
    data = outgoing.read()
    assert data[0] == 22
    length = int.from_bytes(data[3:5], "big")
    message = data[5 : 5 + length]
    assert message[0] == 1 and int.from_bytes(message[1:4], "big") == len(message) - 4
    return message


def _hello_parts(message: bytes):
    body = message[4:]
    index = 2 + 32
    index += 1 + body[index]
    index += 2 + int.from_bytes(body[index : index + 2], "big")
    index += 1 + body[index]
    total = int.from_bytes(body[index : index + 2], "big")
    start, extensions, cursor = index + 2, [], index + 2
    while cursor < start + total:
        kind = int.from_bytes(body[cursor : cursor + 2], "big")
        size = int.from_bytes(body[cursor + 2 : cursor + 4], "big")
        extensions.append([kind, body[cursor + 4 : cursor + 4 + size]])
        cursor += 4 + size
    return body[:index], extensions


def _hello_build(prefix: bytes, extensions) -> bytes:
    blob = b"".join(
        kind.to_bytes(2, "big") + len(data).to_bytes(2, "big") + data
        for kind, data in extensions
    )
    body = prefix + len(blob).to_bytes(2, "big") + blob
    return b"\x01" + len(body).to_bytes(3, "big") + body


def _padded_hello(body_length: int) -> bytes:
    prefix, extensions = _hello_parts(_client_hello_message())
    current = len(_hello_build(prefix, extensions)) - 4
    padding = [entry for entry in extensions if entry[0] == 21]
    if padding:
        padding[0][1] += b"\x00" * (body_length - current)
    else:
        extensions.insert(0, [21, b"\x00" * (body_length - current - 4)])
    message = _hello_build(prefix, extensions)
    assert len(message) - 4 == body_length
    return message


def _retry_hello() -> bytes:
    """A ClientHello with an empty key_share: the server answers with a HelloRetryRequest."""

    prefix, extensions = _hello_parts(_client_hello_message())
    for entry in extensions:
        if entry[0] == 51:
            entry[1] = b"\x00\x00"
    return _hello_build(prefix, extensions)


class _FeedSpy:
    def __init__(self, monkeypatch):
        self.writes: list[bytes] = []
        self.buffered: list[int] = []
        original = gate_mod._feed_engine

        def spy(connection, data):
            self.writes.append(bytes(data))
            self.buffered.append(connection._len)
            original(connection, data)

        monkeypatch.setattr(gate_mod, "_feed_engine", spy)


async def _raw(host, port, source=None) -> socket.socket:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setblocking(False)
    if source:
        sock.bind((source, 0))
    await asyncio.get_running_loop().sock_connect(sock, (host, port))
    return sock


async def _send(sock, data: bytes) -> None:
    await asyncio.get_running_loop().sock_sendall(sock, data)


async def _recv_some(sock, timeout: float = 3.0) -> bytes:
    try:
        return await asyncio.wait_for(
            asyncio.get_running_loop().sock_recv(sock, 65536), timeout
        )
    except (ConnectionError, OSError):
        return b""


async def _served_meanwhile(harness, source: str) -> None:
    response = await _exchange(
        harness.host, harness.ports[0], _signed("GET", "/meanwhile"), source=source
    )
    assert _status(response) == 200, response


def _sources():
    base = f"127.24.{random.randint(0, 255)}"
    return f"{base}.2", f"{base}.3", f"{base}.4"


async def _case_silent_deadlines(harness, monkeypatch):
    monkeypatch.setattr(gate_mod, "HANDSHAKE_DEADLINE_SECONDS", 0.4)
    monkeypatch.setattr(gate_mod, "FIRST_HEAD_DEADLINE_SECONDS", 0.4)
    a_source, b_source, other = _sources()
    tcp = await _raw(harness.host, harness.ports[0], a_source)
    reader, writer = await _open(harness.host, harness.ports[0], source=b_source)
    # While both are held, a validly signed request from another source is answered.
    await _served_meanwhile(harness, other)
    assert await _raw_closed(
        tcp, 3
    )  # no ClientHello: closed at the handshake deadline
    assert await _closed(
        reader, 3
    )  # handshake done, no byte: closed at the head deadline
    tcp.close()
    writer.close()
    assert [request.target for request in harness.upstream.requests] == ["/meanwhile"]


async def _case_bad_signature(harness, monkeypatch):
    closes = []
    original = gate_mod._close_connection

    async def spy(connection, *, abortive):
        closes.append(abortive)
        await original(connection, abortive=abortive)

    monkeypatch.setattr(gate_mod, "_close_connection", spy)
    reader, writer = await _open(harness.host, harness.ports[0])
    writer.write(_signed("GET", "/", signature="ab" * 64))
    await writer.drain()
    response = await _read_response(reader)
    assert _status(response) == 401
    assert await _closed(reader)
    writer.close()
    assert closes == [True]


async def _case_per_source_cap(harness, monkeypatch):
    monkeypatch.setattr(gate_mod, "MAX_UNAUTHENTICATED_PER_SOURCE", 2)
    a_source, b_source, _other = _sources()
    before = dict(harness.gate.unauthenticated_by_source)
    held = [await _raw(harness.host, harness.ports[0], a_source) for _ in range(2)]
    await asyncio.sleep(0.1)
    third = await _raw(harness.host, harness.ports[0], a_source)
    assert await _raw_closed(third, 2)
    await _served_meanwhile(harness, b_source)
    for sock in held + [third]:
        sock.close()
    for _ in range(100):
        if a_source not in harness.gate.unauthenticated_by_source:
            break
        await asyncio.sleep(0.02)
    assert a_source not in harness.gate.unauthenticated_by_source
    assert harness.gate.unauthenticated_by_source == before


async def _case_connection_cap(harness, monkeypatch):
    await _settle(harness.gate)
    monkeypatch.setattr(gate_mod, "MAX_CONNECTIONS", 3)
    sources = _sources()
    held = [await _raw(harness.host, harness.ports[0], source) for source in sources]
    await asyncio.sleep(0.1)
    over = await _raw(
        harness.host, harness.ports[0], f"127.25.{random.randint(0, 255)}.9"
    )
    assert await _raw_closed(over, 2)
    for sock in held:
        sock.close()
    await _settle(harness.gate)
    await _served_meanwhile(harness, sources[0])


async def _case_per_source_tls_cap(harness, monkeypatch):
    monkeypatch.setattr(gate_mod, "MAX_UNAUTHENTICATED_PER_SOURCE", 3)
    a_source, b_source, _other = _sources()
    held = [
        await _open(harness.host, harness.ports[0], source=a_source) for _ in range(3)
    ]
    with pytest.raises(
        (ssl.SSLError, ConnectionError, asyncio.IncompleteReadError, OSError)
    ):
        await asyncio.wait_for(
            _open(harness.host, harness.ports[0], source=a_source), 3
        )
    await _served_meanwhile(harness, b_source)
    for _reader, writer in held:
        writer.transport.abort()
    for _ in range(100):
        if a_source not in harness.gate.unauthenticated_by_source:
            break
        await asyncio.sleep(0.02)
    assert a_source not in harness.gate.unauthenticated_by_source


async def _case_slow_handshakes(harness, monkeypatch):
    monkeypatch.setattr(gate_mod, "MAX_UNAUTHENTICATED_PER_SOURCE", 4)
    monkeypatch.setattr(gate_mod, "HANDSHAKE_DEADLINE_SECONDS", 0.6)
    monkeypatch.setattr(gate_mod, "FIRST_HEAD_DEADLINE_SECONDS", 0.6)
    a_source, b_source, _other = _sources()
    hello = _record(22, _client_hello_message())
    slow_handshakes = []
    for _ in range(2):
        sock = await _raw(harness.host, harness.ports[0], a_source)
        await _send(sock, hello[: len(hello) // 2])
        slow_handshakes.append(sock)
    slow_heads = []
    for _ in range(2):
        reader, writer = await _open(harness.host, harness.ports[0], source=a_source)
        slow_heads.append((reader, writer))
    raw = _signed("GET", "/slow")
    for index in range(4):
        for _reader, writer in slow_heads:
            writer.write(raw[index : index + 1])
            await writer.drain()
        await asyncio.sleep(0.05)
    await _served_meanwhile(harness, b_source)
    for sock in slow_handshakes:
        assert await _raw_closed(sock, 3)
        sock.close()
    for reader, writer in slow_heads:
        assert await _closed(reader, 3)
        writer.close()
    assert "/slow" not in [request.target for request in harness.upstream.requests]


async def _case_forged_flood(harness, monkeypatch):
    a_source, b_source, _other = _sources()
    gate = harness.gate
    nonces_before = gate.nonces.size
    flood = []
    for _ in range(12):
        reader, writer = await _open(harness.host, harness.ports[0], source=a_source)
        # A well-formed head (a 64-hex body digest beside the declared 256 MiB) whose
        # signature is forged: refused 401 by the signature check, before any body byte.
        head = _signed(
            "POST",
            "/flood",
            b"",
            signature=os.urandom(64).hex(),
            digest=hashlib.sha256(b"flood").hexdigest(),
            content_length=False,
        )
        head = head.replace(
            b"\r\n\r\n", b"\r\nContent-Length: %d\r\n\r\n" % (256 * 1024 * 1024), 1
        )
        writer.write(head)
        await writer.drain()
        flood.append((reader, writer))
    for reader, writer in flood:
        response = await _read_response(reader)
        assert _status(response) == 401, response
        writer.close()
    assert (
        gate.body_reserved == 0
        and gate.slots == [0, 0]
        and gate.nonces.size == nonces_before
    )
    await _served_meanwhile(harness, b_source)
    # A body-digest mismatch is refused before forwarding, under the flood.
    mismatch = _signed(
        "POST", "/mismatch", b"abc", digest=hashlib.sha256(b"xyz").hexdigest()
    )
    assert (
        _status(
            await _exchange(harness.host, harness.ports[0], mismatch, source=b_source)
        )
        == 400
    )
    assert "/mismatch" not in [request.target for request in harness.upstream.requests]


async def _case_client_hello_bounds(harness, monkeypatch):
    port = harness.ports[0]
    spy = _FeedSpy(monkeypatch)
    hello = _client_hello_message()

    async def closes_unfed(*records, between=0.0):
        before = len(spy.writes)
        sock = await _raw(harness.host, port)
        for record in records:
            await _send(sock, record)
            if between:
                await asyncio.sleep(between)
        assert await _raw_closed(sock, 3)
        sock.close()
        fed = spy.writes[before:]
        for record in records:
            assert record not in fed
        return fed

    async def served(*records, between=0.0):
        before = len(spy.writes)
        sock = await _raw(harness.host, port)
        for record in records:
            await _send(sock, record)
            if between:
                await asyncio.sleep(between)
        answer = await _recv_some(sock)
        sock.close()
        assert answer[:1] == b"\x16", answer[
            :16
        ]  # the engine answered with a handshake record
        return spy.writes[before:]

    over = (
        b"\x01" + (gate_mod.CLIENT_HELLO_MAX_BYTES + 1).to_bytes(3, "big") + b"\x03\x03"
    )
    await closes_unfed(_record(22, over))
    await closes_unfed(_record(22, b"\x01" + (131396).to_bytes(3, "big") + b"\x03\x03"))
    # A record header announcing more than 2^14 + 256 bytes.
    await closes_unfed(b"\x16\x03\x01" + (2**14 + 257).to_bytes(2, "big") + b"\x01\x00")
    # A ClientHello of exactly 8 KiB, and a partial record held back until it completes.
    exact = _record(22, _padded_hello(gate_mod.CLIENT_HELLO_MAX_BYTES))
    fed = await served(exact)
    assert fed[0] == exact
    whole = _record(22, hello)
    fed = await served(whole[:40], whole[40:], between=0.1)
    assert fed[0] == whole
    # A split 4-byte header (2+2, 1+3, 3+1) announcing 131,396 bytes closes before either
    # record is fed; the same split announcing an honest length is served.
    big_header = b"\x01" + (131396).to_bytes(3, "big")
    for cut in (2, 1, 3):
        await closes_unfed(
            _record(22, big_header[:cut]),
            _record(22, big_header[cut:] + b"\x03\x03"),
            between=0.05,
        )
        fed = await served(
            _record(22, hello[:cut]), _record(22, hello[cut:]), between=0.05
        )
        assert fed[:2] == [_record(22, hello[:cut]), _record(22, hello[cut:])]
    # A zero-length handshake record.
    await closes_unfed(_record(22, b""))
    # Plaintext handshake messages other than ClientHello: alone, after a complete ClientHello
    # in the same record, and with a split header.
    for kind in (11, 20, 16):
        other = bytes([kind]) + (4).to_bytes(3, "big") + b"abcd"
        await closes_unfed(_record(22, other))
        await closes_unfed(_record(22, hello + other))
        await closes_unfed(_record(22, other[:2]), _record(22, other[2:]), between=0.05)
    # The bounded hold-back: a record ending in the first byte of a ClientHello header after a
    # complete ClientHello is fed as soon as the completing bytes arrive.
    first = _record(22, hello + b"\x01")
    second_head = (
        b"\x16\x03\x01"
        + (100).to_bytes(2, "big")
        + b"\x00\x00\x10"
        + b"\x03\x03\x00\x00\x00"
    )
    before = len(spy.writes)
    sock = await _raw(harness.host, port)
    await _send(sock, first)
    await asyncio.sleep(0.1)
    assert first not in spy.writes[before:]
    await _send(sock, second_head)
    await asyncio.sleep(0.1)
    fed = spy.writes[before:]
    assert fed and fed[0] == first
    assert spy.buffered[before] <= len(first) + len(second_head)
    sock.close()
    # The same split whose first byte names another handshake type: closed, nothing fed.
    await closes_unfed(
        _record(22, hello + b"\x0b"),
        b"\x16\x03\x01" + (100).to_bytes(2, "big") + b"\x00\x00\x10\x00\x00",
        between=0.05,
    )
    # A second ClientHello over the bound after a forced HelloRetryRequest.
    retry = _record(22, _retry_hello())
    sock = await _raw(harness.host, port)
    await _send(sock, retry)
    answer = await _recv_some(sock)
    assert answer[:1] == b"\x16"
    before = len(spy.writes)
    second = _record(
        22, b"\x01" + (gate_mod.CLIENT_HELLO_MAX_BYTES + 1).to_bytes(3, "big")
    )
    await _send(sock, _record(20, b"\x01", b"\x03\x03") + second)
    assert await _raw_closed(sock, 3)
    assert second not in spy.writes[before:]
    sock.close()
    # A ChangeCipherSpec record inside a split second ClientHello after the HelloRetryRequest
    # (RFC 8446 section 5.1).
    sock = await _raw(harness.host, port)
    await _send(sock, retry)
    assert (await _recv_some(sock))[:1] == b"\x16"
    before = len(spy.writes)
    split = _record(22, b"\x01\x00")
    await _send(sock, split)
    await asyncio.sleep(0.05)
    await _send(sock, _record(20, b"\x01", b"\x03\x03"))
    assert await _raw_closed(sock, 3)
    assert split not in spy.writes[before:]
    sock.close()


async def _case_socket_buffers(harness, monkeypatch):
    calls = []
    original = gate_mod._set_socket_buffers

    def spy(sock, rcvbuf, sndbuf):
        calls.append((rcvbuf, sndbuf))
        original(sock, rcvbuf, sndbuf)

    monkeypatch.setattr(gate_mod, "_set_socket_buffers", spy)
    for sock in harness.sockets:
        assert sock.getsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF) == 65536
        assert sock.getsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF) == 131072
    assert (
        _status(
            await _exchange(harness.host, harness.ports[0], _signed("GET", "/opts"))
        )
        == 200
    )
    assert (32 * 1024, 64 * 1024) in calls  # the accepted socket
    assert (32 * 1024, 32 * 1024) in calls  # the upstream socket


@pytest.mark.parametrize(
    "case",
    [
        "silent_deadlines",
        "bad_signature",
        "per_source_cap",
        "connection_cap",
        "per_source_tls_cap",
        "slow_handshakes",
        "forged_flood",
        "client_hello_bounds",
        "socket_buffers",
    ],
)
def test_idle_and_excess_connections_never_lock_out_a_signed_request(
    tmp_path, monkeypatch, case
):
    async def scenario():
        async with _gate(tmp_path) as harness:
            await globals()[f"_case_{case}"](harness, monkeypatch)
            await asyncio.sleep(0.05)
            _quiet(harness.gate)

    _run(scenario())


_GATE_CHILD = textwrap.dedent("""
    import asyncio, os, resource, socket, sys
    from pathlib import Path
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if hard != resource.RLIM_INFINITY and hard < 4096:
        print("NOFILE", hard, flush=True); sys.exit(3)
    resource.setrlimit(resource.RLIMIT_NOFILE, (max(soft, 4096), hard))
    from chutes_agent import ingress_gate as gate
    gate.HANDSHAKE_DEADLINE_SECONDS = 900.0
    gate.FIRST_HEAD_DEADLINE_SECONDS = 900.0
    config = gate.load_config(Path(sys.argv[1]))
    host = sys.argv[2]
    sockets = []
    for _ in range(2):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.bind((host, 0))
        sockets.append(sock)
    async def main():
        task = asyncio.create_task(gate.serve(config, sockets=sockets, upstream_ports=(1, 1)))
        while gate.CURRENT_GATE is None or len(gate.CURRENT_GATE.servers) < 2:
            await asyncio.sleep(0.01)
        print("READY", sockets[0].getsockname()[1], flush=True)
        await task
    asyncio.run(main())
    """)

_CLIENT_CHILD = textwrap.dedent("""
    import resource, socket, ssl, sys
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if hard != resource.RLIM_INFINITY and hard < 4096:
        print("NOFILE", hard, flush=True); sys.exit(3)
    resource.setrlimit(resource.RLIMIT_NOFILE, (max(soft, 4096), hard))
    host, port, mode = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE
    hello = bytes([22, 3, 1]) + (8196).to_bytes(2, "big") + bytes([1]) + (8192).to_bytes(3, "big")
    hello += bytes(8192 - 1)
    held = []
    for source in range(2, 10):
        for _ in range(256):
            sock = socket.create_connection((host, port), timeout=30, source_address=(f"127.0.0.{source}", 0))
            if mode == "handshaken":
                sock = context.wrap_socket(sock, server_hostname=None)
            else:
                sock.sendall(hello)
            held.append(sock)
    for sock in held:
        sock.setblocking(False)
        try:
            data = sock.recv(1)
            if data == b"":
                print("CLOSED", flush=True); sys.exit(4)
        except (BlockingIOError, ssl.SSLWantReadError):
            pass
    print("HELD", len(held), flush=True)
    sys.stdin.readline()
    """)


def _vm_rss_kib(pid: int) -> int:
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1])
    raise AssertionError("no VmRSS")


def test_idle_and_excess_connections_never_lock_out_a_signed_request_at_the_real_caps(
    tmp_path,
):
    """The per-connection memory at the real caps, measured in a child interpreter."""

    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    assert (
        hard == resource.RLIM_INFINITY or hard >= 4096
    ), f"RLIMIT_NOFILE hard limit {hard} < 4096"
    host = f"127.23.{random.randint(0, 255)}.{random.randint(2, 254)}"
    creds = _gate_dir(tmp_path / "creds", upstream_host=host)
    env = dict(os.environ)
    env["PYTHONPATH"] = ":".join(
        str(REPO / "src" / name) for name in ("chutes-agent", "chutes-guest-common", "chutes-guest-services")
    )
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    gate = subprocess.Popen(
        [sys.executable, "-c", _GATE_CHILD, str(creds), host],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        env=env,
        text=True,
    )
    clients = []
    try:
        line = gate.stdout.readline().split()
        assert line and line[0] == "READY", line
        port = line[1]
        time.sleep(0.5)
        baseline = _vm_rss_kib(gate.pid)
        assert (
            baseline <= 64 * 1024
        ), f"interpreter baseline {baseline} KiB exceeds 64 MiB"
        growth = {}
        for mode in ("handshaken", "hello_pending"):
            client = subprocess.Popen(
                [sys.executable, "-c", _CLIENT_CHILD, host, port, mode],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                env=env,
                text=True,
            )
            clients.append(client)
            answer = client.stdout.readline().split()
            assert answer == ["HELD", "2048"], (mode, answer)
            time.sleep(1.0)
            growth[mode] = (_vm_rss_kib(gate.pid) - baseline) / 2048
            client.stdin.write("done\n")
            client.stdin.flush()
            client.wait(timeout=60)
            time.sleep(2.0)
        print(f"real caps: baseline {baseline} KiB, per-connection growth {growth} KiB")
        for mode, per_connection in growth.items():
            assert per_connection <= 96, (mode, per_connection)
            total = 2048 * per_connection * 1024 + 256 * 1024 * 1024 + baseline * 1024
            assert total <= 0.75 * 1024**3, (mode, total)
    finally:
        for process in clients + [gate]:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=30)
