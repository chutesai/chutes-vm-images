"""Request-less connections to the owner image's public listeners (8443 attestation, 8444
provisioning) end at a deadline, so they cannot take the guest service's descriptors and, through
the next heartbeat's EMFILE, power the owner VM off. The tests serve the listeners exactly as
``chutes_vm_guest.service.run()`` builds them, on loopback with a throwaway TLS identity.
"""

import asyncio
import datetime
import functools
import json
import os
import resource
import select
import socket
import ssl
import subprocess
import sys
import threading
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import uvicorn
from chutes_vm_guest import service as vm_service
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

ROOT = Path(__file__).resolve().parents[2]
UNITS = ROOT / "ansible/guest/roles/chutes-vm-guest/files"
SERVER_ID = "chute-server-1"
# The production deadline (chutes_vm_guest.listener; the guest nginx fronts' 5 s) and the margins
# this file checks it with: open at OPEN_CHECK_SECONDS of its age, closed CLOSE_MARGIN_SECONDS after
# the deadline of the last connection opened.
DEADLINE_SECONDS = 5.0
OPEN_CHECK_SECONDS = 3.0
CLOSE_MARGIN_SECONDS = 2.5
CONNECTIONS_PER_LISTENER = 30
TRICKLE_SECONDS = 0.5
# (target, the app's own answer) of an owner probe per listener.
PROBES = {
    8443: ("/tdx/quote?nonce=0", 400),
    8444: ("/health", 200),
}
WAVES = 3
WAVE_CONNECTIONS = 96
CHILD_HEADROOM = 112
# The memory one request-less connection may hold in the listener (the service's
# CONNECTION_MEMORY_BYTES), and the burst that measures it.
CONNECTION_BUDGET_BYTES = 96 * 1024
MEMORY_BURST = 600


def _validator_key(directory):
    key = ec.generate_private_key(ec.SECP256R1())
    path = directory / "validator.pub"
    path.write_bytes(
        key.public_key().public_bytes(
            serialization.Encoding.PEM,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    )
    return path


def _identity(directory):
    """A throwaway TLS identity (the image's per-boot attested key pair stands in its place)."""
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost")])
    now = datetime.datetime.now(datetime.timezone.utc)
    certificate = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(hours=1))
        .sign(key, hashes.SHA256())
    )
    certificate_path = directory / "identity.crt"
    key_path = directory / "identity.key"
    certificate_path.write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    return certificate_path, key_path


class _OwnerService(vm_service.VmService):
    """The owner image's service with its real apps and no host effect (the last one built is
    ``_OwnerService.built[-1]``)."""

    built = []

    def __init__(self, measured, verified):
        super().__init__(measured, verified)
        self.mounts = None
        _OwnerService.built.append(self)

    async def register(self):
        return None

    async def activate(self):
        return None

    async def report_failure(self, *args, **kwargs):
        return None

    async def stop(self):
        return None


def _owner_listeners(directory, validator_key, monkeypatch):
    """``{port: (app, keyword arguments)}`` as ``run()`` hands them to ``uvicorn.Config``."""
    documents = {
        "/etc/chutes-vm/config.json": {"provision_public_key_path": str(validator_key)},
        "/run/chutes-vm/verified.json": {
            "claims": {"server_id": SERVER_ID},
            "mounts": [],
        },
    }
    real_read_regular = vm_service.read_regular

    def read_regular(path, limit):
        if path in documents:
            return json.dumps(documents[path]).encode()
        assert Path(path).is_relative_to(directory), path
        return real_read_regular(path, limit)

    configs = []

    class _Server:
        def __init__(self, config):
            self.should_exit = False

        async def serve(self):
            return None

    async def command(argv, *args, **kwargs):
        assert argv == ["systemctl", "--no-block", "poweroff"], argv
        return b""

    async def install_policy(*args, **kwargs):
        return None

    monkeypatch.setattr(vm_service, "startup_status", lambda stage: None)
    monkeypatch.setattr(vm_service, "require_initial_mount_namespace", lambda: None)
    monkeypatch.setattr(vm_service, "read_regular", read_regular)
    monkeypatch.setattr(vm_service, "VmService", _OwnerService)
    monkeypatch.setattr(vm_service, "install_policy", install_policy)
    monkeypatch.setattr(vm_service, "command", command)
    monkeypatch.setattr(
        vm_service,
        "uvicorn",
        SimpleNamespace(
            Config=lambda app, **kwargs: configs.append((app, kwargs)) or len(configs),
            Server=_Server,
        ),
    )
    asyncio.run(vm_service.run())
    monkeypatch.setattr(vm_service, "uvicorn", uvicorn)
    return {kwargs["port"]: (app, kwargs) for app, kwargs in configs}


def _serve_mode(monkeypatch):
    """What ``main()`` does in the serve mode, in order: ``("limit", None)`` for its descriptor limit
    call (stubbed: the test process keeps its own) and ``("run", loop_factory)`` for its
    ``asyncio.run`` (None: asyncio's default event loop)."""
    calls = []

    def run(coroutine, **kwargs):
        calls.append(("run", kwargs.get("loop_factory")))
        coroutine.close()

    with monkeypatch.context() as patch:
        patch.setattr(vm_service.asyncio, "run", run)
        patch.setattr(
            vm_service,
            "limit_descriptors",
            lambda: calls.append(("limit", None)),
            raising=False,
        )
        patch.setattr(sys, "argv", ["chutes-vm-guest", "serve"])
        vm_service.main()
    return calls


def _main_loop_factory(monkeypatch):
    """The ``loop_factory`` ``main()`` passes to ``asyncio.run`` for the serve mode."""
    (factory,) = [value for name, value in _serve_mode(monkeypatch) if name == "run"]
    return factory


def _server(app, kwargs, identity):
    """``uvicorn.Server`` with the captured construction (the loopback socket and test TLS files)."""
    certificate, key = identity
    options = {
        name: value
        for name, value in kwargs.items()
        if name not in {"host", "port", "ssl_certfile", "ssl_keyfile"}
    }
    options.update(
        ssl_certfile=str(certificate),
        ssl_keyfile=str(key),
        # uvicorn's dictConfig would reconfigure the test process's loggers.
        log_config=None,
    )
    return uvicorn.Server(uvicorn.Config(app, **options))


@contextmanager
def _serving(app, kwargs, identity, loop_factory):
    server = _server(app, kwargs, identity)
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))

    def serve():
        with asyncio.Runner(loop_factory=loop_factory) as runner:
            runner.run(server.serve(sockets=[listener]))

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 15
        while not server.started:
            assert thread.is_alive(), "the listener did not start"
            assert time.monotonic() < deadline, "the listener did not start in time"
            time.sleep(0.02)
        yield SimpleNamespace(port=listener.getsockname()[1], server=server)
    finally:
        server.should_exit = True
        thread.join(timeout=15)
        listener.close()


@functools.cache
def _client_context():
    """One client context for every connection: ``create_default_context`` loads the system CA
    store on each call (milliseconds), which alone would stretch a burst past the deadline.
    """
    context = ssl.create_default_context()
    # These connections exercise the listener's deadlines, not certificate trust.
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE
    return context


def _connect(port, *, tls=True, timeout=10):
    raw = socket.create_connection(("127.0.0.1", port), timeout=timeout)
    if not tls:
        return raw
    try:
        return _client_context().wrap_socket(raw, server_hostname="localhost")
    except BaseException:
        raw.close()
        raise


def _open(connection):
    """True while the server has neither closed nor reset the connection (bytes it already sent,
    such as an early answer to a request whose body never completes, are read past). Never waits.
    """
    connection.setblocking(False)
    try:
        while connection.recv(65536):
            pass
    except (BlockingIOError, ssl.SSLWantReadError):
        return True
    except OSError:
        return False
    return False


def _answer(port, target):
    """The status code a new TLS connection gets for ``GET target`` (None when nothing came back)."""
    try:
        connection = _connect(port, timeout=5)
    except OSError:
        return None
    try:
        request = (
            f"GET {target} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"
        )
        connection.sendall(request.encode("ascii"))
        received = b""
        while b"\r\n" not in received:
            chunk = connection.recv(4096)
            if not chunk:
                break
            received += chunk
    except OSError:
        return None
    finally:
        connection.close()
    words = received.split(b"\r\n", 1)[0].decode("ascii", "replace").split()
    return int(words[1]) if len(words) >= 2 and words[1].isdigit() else None


# A request whose head or body never completes: what is sent at once, then one byte per trickle.
_HEAD = (b"GET /health HTTP/1.1\r\nHost: localhost\r\n", b"X")
_BODY = (
    b"POST /provision HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
    b"Content-Length: 4096\r\n\r\n{",
    b" ",
)
_TRANSPORTS = {
    "tcp-no-client-hello": (False, None),
    "tls-idle": (True, None),
    "head-trickle": (True, _HEAD),
    "body-trickle": (True, _BODY),
}


def _trickle_until(until, connections, trickle):
    """Send one more byte on every connection still open every TRICKLE_SECONDS until ``until``."""
    while True:
        now = time.monotonic()
        if now >= until:
            return
        if trickle is not None:
            for connection in connections:
                try:
                    connection.settimeout(1)
                    connection.sendall(trickle)
                except OSError:
                    pass
        time.sleep(min(TRICKLE_SECONDS, until - now))


@pytest.mark.parametrize("transport", sorted(_TRANSPORTS))
def test_request_less_connections_end_at_the_listener_deadline(
    tmp_path, monkeypatch, transport
):
    tls, request = _TRANSPORTS[transport]
    listeners = _owner_listeners(tmp_path, _validator_key(tmp_path), monkeypatch)
    loop_factory = _main_loop_factory(monkeypatch)
    identity = _identity(tmp_path)
    with ExitStack() as stack:
        served = {
            port: stack.enter_context(_serving(app, kwargs, identity, loop_factory))
            for port, (app, kwargs) in listeners.items()
        }
        held = []
        stack.callback(lambda: [connection.close() for connection in held])
        opened = time.monotonic()
        for endpoint in served.values():
            for _ in range(CONNECTIONS_PER_LISTENER):
                connection = _connect(endpoint.port, tls=tls)
                if request is not None:
                    connection.sendall(request[0])
                held.append(connection)
        last_opened = time.monotonic()
        # Every deadline lies at least DEADLINE_SECONDS after ``opened``: all must still be open
        # at OPEN_CHECK_SECONDS, which the opening must not have passed.
        assert last_opened - opened < OPEN_CHECK_SECONDS - 0.5, "opening took too long"
        trickle = None if request is None else request[1]
        _trickle_until(opened + OPEN_CHECK_SECONDS, held, trickle)
        still_open = sum(_open(connection) for connection in held)
        closed_check = last_opened + DEADLINE_SECONDS + CLOSE_MARGIN_SECONDS
        _trickle_until(closed_check, held, trickle)
        closed = sum(not _open(connection) for connection in held)
        remaining = {
            port: len(endpoint.server.server_state.connections)
            for port, endpoint in served.items()
        }
        answers = {
            port: _answer(endpoint.port, PROBES[port][0])
            for port, endpoint in served.items()
        }
    total = CONNECTIONS_PER_LISTENER * len(served)
    assert (still_open, closed, remaining, answers) == (
        total,
        total,
        {port: 0 for port in served},
        {port: status for port, (_, status) in PROBES.items()},
    ), (
        f"{transport}: of {total} request-less connections {still_open} were open at "
        f"{OPEN_CHECK_SECONDS} s and {closed} closed by the server at "
        f"{closed_check - opened:.1f} s; connections the servers still held {remaining}; "
        f"owner probes {answers}"
    )


def _child_main():
    """Serve both owner listeners as the service builds them, under a descriptor limit of the
    current count plus ``argv[2]``; print the ports; stop when stdin closes."""
    directory, headroom = Path(sys.argv[1]), int(sys.argv[2])
    monkeypatch = pytest.MonkeyPatch()
    listeners = _owner_listeners(directory, _validator_key(directory), monkeypatch)
    loop_factory = _main_loop_factory(monkeypatch)
    identity = _identity(directory)
    servers = {}
    for port, (app, kwargs) in listeners.items():
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.bind(("127.0.0.1", 0))
        servers[port] = (_server(app, kwargs, identity), listener)

    async def main():
        loop = asyncio.get_running_loop()
        baseline = len(os.listdir("/proc/self/fd"))
        _, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        resource.setrlimit(resource.RLIMIT_NOFILE, (baseline + headroom, hard))
        tasks = [
            asyncio.ensure_future(server.serve(sockets=[listener]))
            for server, listener in servers.values()
        ]
        while not all(server.started for server, _ in servers.values()):
            await asyncio.sleep(0.02)
        print(
            json.dumps(
                {
                    "ports": {
                        str(port): listener.getsockname()[1]
                        for port, (_, listener) in servers.items()
                    },
                    "baseline": baseline,
                    "limit": baseline + headroom,
                }
            ),
            flush=True,
        )
        await loop.run_in_executor(None, sys.stdin.read)
        for server, _ in servers.values():
            server.should_exit = True
        await asyncio.gather(*tasks, return_exceptions=True)

    with asyncio.Runner(loop_factory=loop_factory) as runner:
        runner.run(main())


# A peer that sends complete requests and never reads the answers: the provisioning app echoes an
# invalid body in its 422, so four 240 KB bodies fill past the TLS transport's high-water mark and,
# without a write deadline, the pipelined GET's answer would hold the connection forever.
_ECHOED = json.dumps({"mount_keys": ["x" * 240000]}).encode()
_UNREAD = (
    b"".join(
        b"POST /provision HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
        + f"Content-Length: {len(_ECHOED)}\r\n\r\n".encode("ascii")
        + _ECHOED
        for _ in range(4)
    )
    + b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n"
)


def _connect_unread(port, timeout=2):
    """A TLS connection with a 4 KiB receive buffer that sends ``_UNREAD`` and never reads."""
    raw = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        raw.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
        raw.settimeout(timeout)
        raw.connect(("127.0.0.1", port))
        connection = _client_context().wrap_socket(raw, server_hostname="localhost")
    except BaseException:
        raw.close()
        raise
    connection.settimeout(0.5)
    view, sent = memoryview(_UNREAD), 0
    try:
        while sent < len(view):
            sent += connection.send(view[sent : sent + 65536])
    except (socket.timeout, ssl.SSLWantWriteError):
        pass  # the server stopped reading; the rest waits in the kernel
    return connection


# Per kind: how to connect, and whether the peer sees the server's close at once. An unread
# connection's answers still queued in the server's kernel are delivered (then the FIN) after the
# service has released the connection, so for it only the service's side is checked.
_WAVE_KINDS = {"tls-idle": (_connect, True), "unread-answers": (_connect_unread, False)}


# The service may hold a descriptor or two of its own for a moment (none per connection).
DESCRIPTOR_SLACK = 2


def _descriptors(pid):
    return len(os.listdir(f"/proc/{pid}/fd"))


def _idle_descriptors(pid):
    samples = []
    for _ in range(5):
        samples.append(_descriptors(pid))
        time.sleep(0.1)
    return min(samples)


def _wave(port, count, connect):
    """Open ``count`` connections with ``connect``; stop at the first the listener does not serve
    (its handshake does not complete within 2 s)."""
    connections = []
    for _ in range(count):
        try:
            connections.append(connect(port, timeout=2))
        except OSError:
            break
    return connections


@contextmanager
def _listener_child(tmp_path, headroom):
    """Both owner listeners served by ``_child_main`` in a child process with ``headroom`` free
    descriptors; yields the process, what it printed (ports keyed by the owner port) and its log.
    """
    log = tmp_path / "child.log"
    with open(log, "wb") as stderr:
        child = subprocess.Popen(
            [
                sys.executable,
                "-c",
                "import sys; sys.path.insert(0, sys.argv.pop(1)); "
                "import test_vm_listener_deadlines as t; t._child_main()",
                str(Path(__file__).parent),
                str(tmp_path),
                str(headroom),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=stderr,
        )
    try:
        ready, _, _ = select.select([child.stdout], [], [], 60)
        assert ready, f"the child did not start: {log.read_text()[-2000:]}"
        started = json.loads(child.stdout.readline() or b"null")
        assert started is not None, f"the child failed: {log.read_text()[-2000:]}"
        started["ports"] = {
            int(port): value for port, value in started["ports"].items()
        }
        yield child, started, log
    finally:
        child.stdin.close()
        try:
            child.wait(timeout=30)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait(timeout=30)


@pytest.mark.parametrize("kind", sorted(_WAVE_KINDS))
def test_waves_of_request_less_connections_beyond_the_descriptor_limit_never_exhaust_it(
    tmp_path, kind
):
    connect, peer_sees_close = _WAVE_KINDS[kind]
    held = []
    with _listener_child(tmp_path, CHILD_HEADROOM) as (child, started, log):
        ports = started["ports"]
        try:
            # The attack is several times the child's free descriptors; one wave fits.
            assert WAVES * WAVE_CONNECTIONS > CHILD_HEADROOM > WAVE_CONNECTIONS
            idle = _idle_descriptors(child.pid)
            served, still_held, closed = [], [], []
            for _wave_number in range(WAVES):
                connections = _wave(ports[8444], WAVE_CONNECTIONS, connect)
                done = time.monotonic()
                held.extend(connections)
                served.append(len(connections))
                check = done + DEADLINE_SECONDS + CLOSE_MARGIN_SECONDS
                time.sleep(max(0.0, check - time.monotonic()))
                # The service's descriptors above its idle count: the connections it still holds.
                still_held.append(max(0, _descriptors(child.pid) - idle))
                if peer_sees_close:
                    closed.append(
                        sum(not _open(connection) for connection in connections)
                    )
            answers = {port: _answer(ports[port], PROBES[port][0]) for port in PROBES}
        finally:
            for connection in held:
                connection.close()
    expected_answers = {port: status for port, (_, status) in PROBES.items()}
    assert (
        served,
        [held <= DESCRIPTOR_SLACK for held in still_held],
        closed,
        answers,
    ) == (
        [WAVE_CONNECTIONS] * WAVES,
        [True] * WAVES,
        [WAVE_CONNECTIONS] * WAVES if peer_sees_close else [],
        expected_answers,
    ), (
        f"{kind}: descriptor limit {started['limit']} (baseline {started['baseline']}): "
        f"connections served per wave {served}, still held by the service {still_held}, closed "
        f"as the peer sees it {closed}; owner probes {answers}; child log tail: "
        f"{log.read_text()[-1500:]}"
    )


def _service_section(unit):
    lines = (UNITS / unit).read_text().splitlines()
    start = lines.index("[Service]") + 1
    end = next(
        (i for i in range(start, len(lines)) if lines[i].startswith("[")), len(lines)
    )
    return [line for line in lines[start:end] if line and not line.startswith("#")]


@pytest.mark.parametrize(
    "unit", ["chutes-vm-guest.service", "chutes-vm-boot-gate.service"]
)
def test_both_owner_units_raise_the_descriptor_limit_and_keep_their_poweroff(unit):
    section = _service_section(unit)
    assert [line for line in section if line.startswith("LimitNOFILE=")] == [
        "LimitNOFILE=65536"
    ]
    # A failed result still powers the VM off.
    assert [line for line in section if line.startswith("ExecStopPost=")] == [
        'ExecStopPost=/bin/sh -c \'if [ "$SERVICE_RESULT" != success ]; then '
        "systemctl --no-block poweroff; fi'"
    ]


def _rss_bytes(pid):
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) * 1024
    raise AssertionError("no VmRSS")


def _client_hello_only(port, timeout=10):
    """A TCP connection that sends a TLS ClientHello and never finishes the handshake."""
    raw = socket.create_connection(("127.0.0.1", port), timeout=timeout)
    incoming, outgoing = ssl.MemoryBIO(), ssl.MemoryBIO()
    handshake = _client_context().wrap_bio(
        incoming, outgoing, server_hostname="localhost"
    )
    try:
        handshake.do_handshake()
    except ssl.SSLWantReadError:
        pass
    raw.sendall(outgoing.read())
    return raw


_CHEAP = {
    "tcp-no-client-hello": lambda port: _connect(port, tls=False),
    "client-hello-only": _client_hello_only,
    "tls-idle": _connect,
}


@pytest.mark.parametrize("kind", sorted(_CHEAP))
def test_a_cheap_connection_holds_at_most_its_memory_budget(tmp_path, kind):
    """A burst of connections that cost the peer nothing holds at most CONNECTION_BUDGET_BYTES of
    the listener's memory each (with asyncio's 256 KiB TLS read buffer a connection holds about
    305 KiB, so a burst inside the 5 s handshake deadline would exhaust a small owner VM's memory
    before its descriptors)."""
    connect = _CHEAP[kind]
    held = []
    with _listener_child(tmp_path, MEMORY_BURST + 64) as (child, started, log):
        port = started["ports"][8444]
        try:
            # Warm the listener (first TLS handshake, lazily built state), then let it settle.
            for connection in [connect(port) for _ in range(16)]:
                connection.close()
            time.sleep(0.5)
            before = _rss_bytes(child.pid)
            opened = time.monotonic()
            for _ in range(MEMORY_BURST):
                held.append(connect(port))
            took = time.monotonic() - opened
            time.sleep(0.5)
            after = _rss_bytes(child.pid)
            # All still held: the measurement precedes every deadline.
            assert took < DEADLINE_SECONDS - 1.5, f"opening took {took:.1f} s"
            alive = child.poll() is None
        finally:
            for connection in held:
                connection.close()
    per_connection = (after - before) / MEMORY_BURST
    assert alive and per_connection <= CONNECTION_BUDGET_BYTES, (
        f"{kind}: {MEMORY_BURST} connections grew the listener by {after - before} bytes, "
        f"{per_connection / 1024:.1f} KiB each (budget {CONNECTION_BUDGET_BYTES // 1024} KiB); "
        f"child alive {alive}; child log tail: {log.read_text()[-1000:]}"
    )


def test_the_serve_mode_sizes_its_descriptor_limit_to_the_vm_memory(
    monkeypatch, tmp_path
):
    # main() sets the limit before it runs the service.
    assert _serve_mode(monkeypatch) == [
        ("limit", None),
        ("run", vm_service.ListenerEventLoop),
    ]
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:        4194304 kB\nMemFree:          100000 kB\n")
    limits = []
    monkeypatch.setattr(vm_service.resource, "getrlimit", lambda kind: (1024, 65536))
    monkeypatch.setattr(
        vm_service.resource,
        "setrlimit",
        lambda kind, value: limits.append((kind, value)),
    )
    # 4 GiB: an eighth is 512 MiB, 5461 connections of 96 KiB; the unit's hard limit is kept.
    assert vm_service.limit_descriptors(str(meminfo)) == 5461
    assert limits == [(resource.RLIMIT_NOFILE, (5461, 65536))]


@pytest.mark.parametrize(
    "memory_mib, expected",
    [(512, 1024), (1024, 1365), (4096, 5461), (65536, 65536), (1048576, 65536)],
)
def test_the_descriptor_limit_keeps_a_full_burst_within_an_eighth_of_the_memory(
    memory_mib, expected
):
    memory = memory_mib * 1024 * 1024
    limit = vm_service.descriptor_limit(memory, 65536)
    assert vm_service.CONNECTION_MEMORY_BYTES == CONNECTION_BUDGET_BYTES
    assert limit == expected
    # Never below the guest default, never above the unit's LimitNOFILE.
    assert 1024 <= limit <= 65536
    # Every descriptor taken by a cheap connection: within an eighth of the memory, or (the
    # smallest owner shapes, 512 MiB) the guest default's 96 MiB.
    assert limit * CONNECTION_BUDGET_BYTES <= max(
        memory // 8, 1024 * CONNECTION_BUDGET_BYTES
    )


def test_a_connection_the_server_closes_waits_at_most_the_tls_shutdown_bound(
    tmp_path, monkeypatch
):
    """A peer that sends a complete ``Connection: close`` request and then neither reads the answer
    nor sends its TLS close_notify is released at the 5 s TLS shutdown bound (asyncio's default:
    30 s)."""
    listeners = _owner_listeners(tmp_path, _validator_key(tmp_path), monkeypatch)
    loop_factory = _main_loop_factory(monkeypatch)
    identity = _identity(tmp_path)
    with ExitStack() as stack:
        served = {
            port: stack.enter_context(_serving(app, kwargs, identity, loop_factory))
            for port, (app, kwargs) in listeners.items()
        }
        held = []
        stack.callback(lambda: [connection.close() for connection in held])
        opened = time.monotonic()
        for port, endpoint in served.items():
            request = (
                f"GET {PROBES[port][0]} HTTP/1.1\r\nHost: localhost\r\n"
                "Connection: close\r\n\r\n"
            )
            for _ in range(CONNECTIONS_PER_LISTENER):
                connection = _connect(endpoint.port)
                connection.sendall(request.encode("ascii"))
                held.append(connection)
        last_opened = time.monotonic()
        assert last_opened - opened < OPEN_CHECK_SECONDS - 0.5, "opening took too long"

        def holding():
            return {
                port: len(endpoint.server.server_state.connections)
                for port, endpoint in served.items()
            }

        time.sleep(max(0.0, opened + OPEN_CHECK_SECONDS - time.monotonic()))
        waiting = holding()
        time.sleep(
            max(
                0.0,
                last_opened
                + DEADLINE_SECONDS
                + CLOSE_MARGIN_SECONDS
                - time.monotonic(),
            )
        )
        released = holding()
    assert (waiting, released) == (
        {port: CONNECTIONS_PER_LISTENER for port in served},
        {port: 0 for port in served},
    ), f"held while waiting for close_notify {waiting}, after the bound {released}"


def _status_line(connection, timeout):
    connection.settimeout(timeout)
    received = b""
    while b"\r\n" not in received:
        chunk = connection.recv(4096)
        if not chunk:
            break
        received += chunk
    return received.split(b"\r\n", 1)[0]


@contextmanager
def _one_listener(tmp_path, monkeypatch, port=8444, wrap=None):
    listeners = _owner_listeners(tmp_path, _validator_key(tmp_path), monkeypatch)
    loop_factory = _main_loop_factory(monkeypatch)
    app, kwargs = listeners[port]
    with _serving(
        wrap(app) if wrap else app, kwargs, _identity(tmp_path), loop_factory
    ) as endpoint:
        yield endpoint


def test_a_head_and_its_body_each_get_their_own_deadline(tmp_path, monkeypatch):
    with _one_listener(tmp_path, monkeypatch) as endpoint:
        connection = _connect(endpoint.port)
        try:
            # The head completes 3 s after the accept, its body 3 s after the head: 6 s in all.
            connection.sendall(b"GET /health HTTP/1.1\r\nHost: localhost\r\n")
            time.sleep(3)
            connection.sendall(b"Content-Length: 4\r\nConnection: close\r\n\r\nn")
            time.sleep(3)
            connection.sendall(b"ull")
            status = _status_line(connection, 5)
        finally:
            connection.close()
    assert status.startswith(b"HTTP/1.1 200"), status


def test_a_slow_application_answer_is_not_cut_off(tmp_path, monkeypatch):
    def slow(app):
        async def answer(scope, receive, send):
            if scope["type"] == "http":
                await asyncio.sleep(DEADLINE_SECONDS + 1)
            return await app(scope, receive, send)

        return answer

    with _one_listener(tmp_path, monkeypatch, wrap=slow) as endpoint:
        connection = _connect(endpoint.port)
        try:
            connection.sendall(
                b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"
            )
            status = _status_line(connection, DEADLINE_SECONDS + 5)
        finally:
            connection.close()
    assert status.startswith(b"HTTP/1.1 200"), status


def test_a_later_head_is_due_5_s_after_the_previous_answer(tmp_path, monkeypatch):
    with _one_listener(tmp_path, monkeypatch) as endpoint:
        accepted = time.monotonic()
        connection = _connect(endpoint.port)
        try:
            time.sleep(3)
            connection.sendall(b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n")
            status = _status_line(connection, 5)
            answered = time.monotonic()
            # The next head is trickled; its deadline counts from the answer, not the accept.
            connection.sendall(_HEAD[0])
            _trickle_until(accepted + DEADLINE_SECONDS + 1.5, [connection], _HEAD[1])
            open_after_accept_deadline = _open(connection)
            _trickle_until(
                answered + DEADLINE_SECONDS + CLOSE_MARGIN_SECONDS,
                [connection],
                _HEAD[1],
            )
            closed = not _open(connection)
        finally:
            connection.close()
    assert (status[:12], open_after_accept_deadline, closed) == (
        b"HTTP/1.1 200",
        True,
        True,
    )


def test_the_first_head_is_due_5_s_after_the_accept_even_after_a_slow_handshake(
    tmp_path, monkeypatch
):
    with _one_listener(tmp_path, monkeypatch) as endpoint:
        accepted = time.monotonic()
        raw = socket.create_connection(("127.0.0.1", endpoint.port), timeout=10)
        try:
            time.sleep(3)
            connection = _client_context().wrap_socket(raw, server_hostname="localhost")
        except BaseException:
            raw.close()
            raise
        try:
            connection.sendall(_HEAD[0])
            _trickle_until(accepted + DEADLINE_SECONDS - 1, [connection], _HEAD[1])
            open_before = _open(connection)
            _trickle_until(
                accepted + DEADLINE_SECONDS + CLOSE_MARGIN_SECONDS,
                [connection],
                _HEAD[1],
            )
            closed = not _open(connection)
        finally:
            connection.close()
    assert (open_before, closed) == (True, True)


class _HeldLock:
    """The service lock while ``activate()`` holds it (mount preparation, ready, service starts)."""

    async def __aenter__(self):
        await asyncio.Event().wait()

    async def __aexit__(self, *_exc):
        return False


# Requests without a valid provisioning token: (body, Authorization header or None).
_UNAUTHENTICATED = [
    (b"{}", None),
    (b"{}", "Bearer not-a-token"),
    (json.dumps({"mount_keys": {"data": "k" * 64}}).encode(), None),
    (json.dumps({"ssh_authorized_key": "ssh-ed25519 AAAA"}).encode(), "Bearer x.y.z"),
] * 5


def test_a_provision_request_without_a_valid_token_never_waits_for_the_service_lock(
    tmp_path, monkeypatch
):
    listeners = _owner_listeners(tmp_path, _validator_key(tmp_path), monkeypatch)
    _OwnerService.built[-1].lock = _HeldLock()
    loop_factory = _main_loop_factory(monkeypatch)
    app, kwargs = listeners[8444]
    with _serving(app, kwargs, _identity(tmp_path), loop_factory) as endpoint:
        held = []
        try:
            for body, authorization in _UNAUTHENTICATED:
                connection = _connect(endpoint.port)
                held.append(connection)
                connection.sendall(
                    b"POST /provision HTTP/1.1\r\nHost: localhost\r\n"
                    b"Content-Type: application/json\r\nConnection: close\r\n"
                    + (
                        b""
                        if authorization is None
                        else f"Authorization: {authorization}\r\n".encode()
                    )
                    + f"Content-Length: {len(body)}\r\n\r\n".encode()
                    + body
                )
            answered_by = time.monotonic() + 3
            statuses = []
            for connection in held:
                try:
                    line = _status_line(
                        connection, max(0.1, answered_by - time.monotonic())
                    )
                except OSError:
                    line = b""
                words = line.split()
                statuses.append(int(words[1]) if len(words) >= 2 else None)
        finally:
            for connection in held:
                connection.close()
        time.sleep(1)
        state = endpoint.server.server_state
        remaining = (len(state.connections), len(state.tasks))
    assert (statuses, remaining) == (
        [401] * len(_UNAUTHENTICATED),
        (0, 0),
    ), f"answers {statuses}; connections and request tasks the server still held {remaining}"
