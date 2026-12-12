"""Request-less connections never lock the owner out of the public provisioning listeners.

uvicorn's h11 protocol arms its keep-alive only after a response and answers 503 once
``limit_concurrency`` connections are open, so the listeners set no connection cap. Each test serves
the listener's own uvicorn construction on loopback, holds 40 request-less connections and checks
that a new connection is still answered by the app, never with 503.
"""

import asyncio
import datetime
import json
import socket
import ssl
import sys
import threading
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import uvicorn
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

_PROVISION_SRC = Path(__file__).resolve().parents[2] / "src" / "chutes-provision"
if str(_PROVISION_SRC) not in sys.path:
    sys.path.insert(0, str(_PROVISION_SRC))

from chutes_provision import service as provision_service  # noqa: E402
from chutes_vm_guest import service as vm_service  # noqa: E402

SERVER_ID = "chute-server-1"
# More request-less connections than a 32-connection cap would admit.
IDLE_CONNECTIONS = 40
BOGUS_BEARER = "Authorization: Bearer bogus"

# (target, extra request headers, the app's own answer)
PROVISIONING_PROBES = (
    ("/health", (), 200),
    ("/provision/owner-secrets", (BOGUS_BEARER,), 401),
)
OWNER_ATTESTATION_PROBES = (
    ("/tdx/quote?nonce=0", (), 400),
    ("/vm/identity", (BOGUS_BEARER,), 401),
)


@pytest.fixture
def validator_key(tmp_path):
    key = ec.generate_private_key(ec.SECP256R1())
    path = tmp_path / "validator.pub"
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


def _native_listener(tmp_path, validator_key, monkeypatch):
    """The app and keyword arguments ``chutes_provision.service.run()`` hands to ``uvicorn.run``."""
    calls = []
    monkeypatch.setattr(provision_service, "_mount_provision_state_tmpfs", lambda: None)
    monkeypatch.setattr(
        provision_service, "_resolve_server_id", lambda config: SERVER_ID
    )
    monkeypatch.setattr(
        provision_service,
        "uvicorn",
        SimpleNamespace(run=lambda app, **kwargs: calls.append((app, kwargs))),
    )
    environment = {
        "CHUTES_VALIDATOR_PUBKEY": validator_key,
        "WG_PEER_STATE_PATH": tmp_path / "wg" / "peers.json",
        "WG_PUBKEY_PATH": tmp_path / "wg" / "public",
        "PROVISION_SENTINEL": tmp_path / "provision" / "provisioned",
        "PROVISION_SECRETS_DIR": tmp_path / "provision" / "secrets",
        "PROVISION_OWNER_SECRETS_ROOT": tmp_path / "jobssh",
        "PROVISION_OWNER_STORE_ROOT": tmp_path / "owner",
    }
    for name, value in environment.items():
        monkeypatch.setenv(name, str(value))
    provision_service.run()
    (listener,) = calls
    return listener


class _OwnerService(vm_service.VmService):
    """The owner image's service with its real apps (``attestation_app``, ``provisioning_app``) and
    no host effect: registration, activation, failure reports and stop are no-ops here.
    """

    def __init__(self, measured, verified):
        self.measured = measured
        self.verified = verified
        self.claims = verified["claims"]
        self.mounts = None
        self.lock = asyncio.Lock()
        self.keys_ready = asyncio.Event()
        self.stopping = False
        self.sealed = False
        self.started = time.monotonic()
        self.last_attested = time.monotonic()
        self.config = None
        self.registration = None

    async def register(self):
        return None

    async def activate(self):
        return None

    async def report_failure(self, *args, **kwargs):
        return None

    async def stop(self):
        return None


def _owner_listeners(tmp_path, validator_key, monkeypatch):
    """The (app, keyword arguments) ``chutes_vm_guest.service.run()`` hands to ``uvicorn.Config`` for
    both owner listeners, in order."""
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
        assert Path(path).is_relative_to(tmp_path), path
        return real_read_regular(path, limit)

    configs = []
    commands = []

    class _Server:
        def __init__(self, config):
            self.config = config
            self.should_exit = False

        async def serve(self):
            return None

    async def record_command(argv, *args, **kwargs):
        commands.append(list(argv))
        return ""

    async def install_policy(*args, **kwargs):
        return None

    monkeypatch.setattr(vm_service, "startup_status", lambda stage: None)
    monkeypatch.setattr(vm_service, "require_initial_mount_namespace", lambda: None)
    monkeypatch.setattr(vm_service, "read_regular", read_regular)
    monkeypatch.setattr(vm_service, "VmService", _OwnerService)
    monkeypatch.setattr(vm_service, "install_policy", install_policy)
    monkeypatch.setattr(vm_service, "command", record_command)
    monkeypatch.setattr(
        vm_service,
        "uvicorn",
        SimpleNamespace(
            Config=lambda app, **kwargs: configs.append((app, kwargs)) or len(configs),
            Server=_Server,
        ),
    )
    asyncio.run(vm_service.run())
    # The final power-off is recorded, never run.
    assert commands == [["systemctl", "--no-block", "poweroff"]]
    assert [kwargs["port"] for _, kwargs in configs] == [8443, 8444]
    return configs


@contextmanager
def _serving(app, kwargs, identity):
    """Serve ``app`` with the captured uvicorn keyword arguments on a loopback socket."""
    options = {
        name: value for name, value in kwargs.items() if name not in {"host", "port"}
    }
    certificate, key = identity if identity is not None else (None, None)
    options.update(
        ssl_certfile=None if certificate is None else str(certificate),
        ssl_keyfile=None if key is None else str(key),
        # uvicorn's dictConfig would reconfigure the test process's loggers.
        log_config=None,
    )
    config = uvicorn.Config(app, **options)
    server = uvicorn.Server(config)
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    thread = threading.Thread(
        target=server.run, kwargs={"sockets": [listener]}, daemon=True
    )
    thread.start()
    try:
        deadline = time.monotonic() + 15
        while not server.started:
            assert thread.is_alive(), "the listener did not start"
            assert time.monotonic() < deadline, "the listener did not start in time"
            time.sleep(0.02)
        yield SimpleNamespace(
            port=listener.getsockname()[1], keep_alive=config.timeout_keep_alive
        )
    finally:
        server.should_exit = True
        thread.join(timeout=15)
        listener.close()


def _client_context():
    context = ssl.create_default_context()
    # The TLS variant exercises idle post-handshake connections, not certificate trust.
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE
    return context


def _connect(port, context):
    raw = socket.create_connection(("127.0.0.1", port), timeout=10)
    if context is None:
        return raw
    try:
        # The handshake completes here; nothing is sent after it.
        return context.wrap_socket(raw, server_hostname="localhost")
    except BaseException:
        raw.close()
        raise


def _still_open(connection):
    """True while the server has neither closed nor reset the connection."""
    connection.settimeout(0.01)
    try:
        return connection.recv(1) != b""
    except TimeoutError:
        return True
    except OSError:
        return False


def _answer(port, context, target, *headers):
    """The status code a new connection gets for ``GET target`` (None when nothing came back)."""
    connection = _connect(port, context)
    try:
        request = [
            f"GET {target} HTTP/1.1",
            "Host: localhost",
            "Connection: close",
            *headers,
        ]
        connection.sendall(("\r\n".join(request) + "\r\n\r\n").encode("ascii"))
        received = b""
        while b"\r\n" not in received:
            chunk = connection.recv(4096)
            if not chunk:
                break
            received += chunk
    finally:
        connection.close()
    words = received.split(b"\r\n", 1)[0].decode("ascii", "replace").split()
    return int(words[1]) if len(words) >= 2 and words[1].isdigit() else None


# How long the owner listeners' request-less connections are held before the probes: inside
# their 5 s head deadline (the earliest connection is at most a few seconds old when it is checked).
OWNER_HOLD_SECONDS = 1.0


def _assert_answered_past_idle_connections(tmp_path, transport, listeners, hold=None):
    """Hold IDLE_CONNECTIONS request-less connections on every listener past its keep-alive (or for
    ``hold`` seconds), then require every probe of a new connection to get the app's own answer.
    """
    identity = _identity(tmp_path) if transport == "tls" else None
    context = _client_context() if transport == "tls" else None
    with ExitStack() as stack:
        served = [
            (name, stack.enter_context(_serving(app, kwargs, identity)), probes)
            for name, app, kwargs, probes in listeners
        ]
        idle = []
        try:
            held = {}
            for name, endpoint, _ in served:
                held[name] = [
                    _connect(endpoint.port, context) for _ in range(IDLE_CONNECTIONS)
                ]
                idle.extend(held[name])
            if hold is None:
                hold = max(endpoint.keep_alive for _, endpoint, _ in served) + 1.0
            time.sleep(hold)
            # Per listener: how many request-less connections the server still holds (all of
            # them, or the hold proves nothing) and what a new connection's probes get.
            observed = {}
            for name, endpoint, probes in served:
                still_held = sum(_still_open(connection) for connection in held[name])
                answers = {
                    target: _answer(endpoint.port, context, target, *headers)
                    for target, headers, _ in probes
                }
                observed[name] = (still_held, answers)
            expected = {
                name: (
                    IDLE_CONNECTIONS,
                    {target: status for target, _, status in probes},
                )
                for name, _, probes in served
            }
            assert observed == expected, (
                f"({transport}) with {IDLE_CONNECTIONS} request-less connections held on each listener "
                f"for {hold} s: (connections still held, answers) {observed}"
            )
        finally:
            for connection in idle:
                connection.close()


@pytest.mark.parametrize("transport", ["tcp", "tls"])
def test_the_native_listener_answers_the_owner_past_request_less_connections(
    tmp_path, validator_key, monkeypatch, transport
):
    app, kwargs = _native_listener(tmp_path, validator_key, monkeypatch)
    _assert_answered_past_idle_connections(
        tmp_path, transport, [("native :8444", app, kwargs, PROVISIONING_PROBES)]
    )


@pytest.mark.parametrize("transport", ["tcp", "tls"])
def test_the_owner_listeners_answer_the_owner_past_request_less_connections(
    tmp_path, validator_key, monkeypatch, transport
):
    (attestation, attestation_kwargs), (provisioning, provisioning_kwargs) = (
        _owner_listeners(tmp_path, validator_key, monkeypatch)
    )
    # One construction for both owner listeners (``server()`` in chutes_vm_guest.service.run()).
    assert {**attestation_kwargs, "port": None} == {**provisioning_kwargs, "port": None}
    _assert_answered_past_idle_connections(
        tmp_path,
        transport,
        [
            ("owner :8443", attestation, attestation_kwargs, OWNER_ATTESTATION_PROBES),
            ("owner :8444", provisioning, provisioning_kwargs, PROVISIONING_PROBES),
        ],
        hold=OWNER_HOLD_SECONDS,
    )


def test_every_provisioning_listener_keeps_the_keep_alive_and_sets_no_connection_cap(
    tmp_path, validator_key, monkeypatch
):
    # The 256 KiB body cap, a 5 s keep-alive (explicit on every listener) and no connection cap on
    # any listener.
    native_app, native = _native_listener(tmp_path, validator_key, monkeypatch)
    assert (
        native["timeout_keep_alive"]
        == provision_service.PROVISION_KEEPALIVE_SECONDS
        == 5
    )
    owner = _owner_listeners(tmp_path, validator_key, monkeypatch)
    for app, kwargs in [(native_app, native), *owner]:
        assert "limit_concurrency" not in kwargs
        assert (
            uvicorn.Config(app, **{**kwargs, "log_config": None}).timeout_keep_alive
            == 5
        )
    assert not hasattr(provision_service, "PROVISION_LIMIT_CONCURRENCY")
