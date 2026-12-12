"""The attestation service is ready only once its Unix socket listens.

Under ``Type=simple`` an ``After=`` waits only for the service's fork, not for its socket, so
``attestation-service.service`` is ``Type=notify`` and the shared web server
(``chutes_guest_common.server.WebServer.run``) sends ``READY=1`` only once uvicorn listens.
"""

import asyncio
import configparser
import contextlib
import os
import socket
import threading
from pathlib import Path

import pytest
import chutes_guest_common.server as server_module
import uvicorn
import yaml
from fastapi import FastAPI
from chutes_guest_common.config import ServerConfig

from chutes_guest_services.config import AttestationServiceConfig
from chutes_guest_services.services.attestation import AttestationServer

_REPO = Path(__file__).resolve().parents[2]
_ROLE = _REPO / "ansible/guest/roles/attestation-service"
_UNIT = _ROLE / "files/attestation-service.service"
_DROPIN = _ROLE / "files/standalone-proxy/nginx-chutes-attestation-proxy.conf"
_DROPIN_DEST = "/etc/systemd/system/nginx.service.d/10-chutes-attestation-proxy.conf"
_GPU_ROLE = _REPO / "ansible/guest/roles/gpu-artifact"
_GATE = _GPU_ROLE / "files/chutes-gpu-attestation-ready.service"


def _unit(path: Path) -> configparser.ConfigParser:
    parser = configparser.ConfigParser(strict=False, interpolation=None)
    parser.optionxform = str
    parser.read_string(path.read_text())
    return parser


def _tasks(name: str) -> list:
    return yaml.safe_load((_ROLE / "tasks" / name).read_text())


def _directives(path: Path, section: str) -> dict:
    """Every word of every value of each key in ``section`` (systemd allows a key more than once)."""
    values: dict = {}
    current = None
    for line in path.read_text().splitlines():
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            current = stripped[1:-1]
        elif current == section and "=" in stripped and not stripped.startswith("#"):
            key, value = stripped.split("=", 1)
            values.setdefault(key, []).extend(value.split())
    return values


def test_the_unit_reports_ready_only_through_its_own_notification():
    unit = _unit(_UNIT)
    assert unit["Service"]["Type"] == "notify"
    # Only the main process (the python interpreter ExecStart runs) may report readiness.
    assert unit["Service"]["NotifyAccess"] == "main"
    assert (
        unit["Service"]["ExecStart"]
        == "/opt/chutes-guest/venv/bin/python -m chutes_guest_services.services.attestation"
    )
    assert unit["Service"]["Restart"] == "always"
    assert "Type=simple" not in _UNIT.read_text()


def test_the_nginx_dropin_orders_after_the_ready_service_and_says_why():
    text = _DROPIN.read_text()
    unit = _unit(_DROPIN)
    assert unit["Unit"]["After"] == (
        "network-online.target attestation-service-init.service attestation-service.service"
    )
    assert unit["Unit"]["Wants"] == (
        "network-online.target attestation-service-init.service attestation-service.service"
    )
    assert unit["Unit"]["Requires"] == "attestation-service-init.service"
    comment = " ".join(
        line.lstrip("# ").strip() for line in text.splitlines() if line.startswith("#")
    )
    # The comment never claims After= waits for "the service socket"; it says how the order holds.
    assert "(and the service socket) exists" not in comment
    for phrase in (
        "attestation-service.service is Type=notify",
        "only once its Unix socket listens",
        "After= waits for the socket, not for the service's start",
        # The ordering holds on the success path only.
        "Wants= does not require it, so a start that fails before it is ready",
        "still releases nginx, which answers 502 until a restart of the service succeeds",
    ):
        assert phrase in comment, phrase


def test_every_front_installs_this_dropin_and_every_image_this_unit():
    """Both nginx fronts (the managed CPU front and the GPU images' standalone proxy) copy the same
    drop-in, and the one unit file is installed unconditionally by the role on every image.
    """
    for name in (
        "deploy-cpu-attestation-front.yml",
        "deploy-standalone-attestation-proxy.yml",
    ):
        copies = [
            task["ansible.builtin.copy"]
            for task in _tasks(name)
            if "ansible.builtin.copy" in task
            and task["ansible.builtin.copy"].get("dest") == _DROPIN_DEST
        ]
        assert [copy["src"] for copy in copies] == [
            "standalone-proxy/nginx-chutes-attestation-proxy.conf"
        ], name
    (unit_task,) = [
        task
        for task in _tasks("install-attestation-service.yml")
        if task.get("ansible.builtin.copy", {}).get("dest")
        == "/etc/systemd/system/attestation-service.service"
    ]
    assert unit_task["ansible.builtin.copy"]["src"] == "attestation-service.service"
    assert "when" not in unit_task


def test_the_gpu_gate_forces_the_guest_off_when_the_service_never_reaches_ready():
    """A GPU guest whose attestation service never reaches ``READY=1`` is forced off by the
    readiness gate's ``FailureAction=poweroff-force``. The gate ``Wants=`` the service and is
    ``PartOf=`` it: a gate that ``Requires=`` it would end as "dependency", which
    ``FailureAction=`` ignores."""
    unit = _directives(_GATE, "Unit")
    assert "attestation-service.service" in unit["Wants"]
    assert "attestation-service.service" in unit["PartOf"]
    assert "attestation-service.service" in unit["After"]
    assert unit["Requires"] == ["chutes-gpu-device-cdi.service"]
    assert unit["FailureAction"] == ["poweroff-force"]
    # The gate's own check fails when the service never answers: its first ExecStart polls the
    # socket's /health and exits 1 at the end of the poll.
    assert _directives(_GATE, "Service")["ExecStart"][0] == (
        "/usr/local/sbin/chutes-gpu-attestation-ready"
    )
    script = (_GPU_ROLE / "files/chutes-gpu-attestation-ready").read_text()
    assert '--unix-socket "$socket"' in script and "http://localhost/health" in script
    assert "socket=/run/attestation-service/attestation.sock" in script
    assert script.rstrip().endswith("exit 1")
    comment = " ".join(
        line.lstrip("# ").strip()
        for line in _GATE.read_text().splitlines()
        if line.startswith("#")
    )
    for phrase in (
        "a service that never reaches READY=1 fails its start job",
        'end this gate with result "dependency"',
        "FailureAction= fires only when the unit itself fails",
        "propagated here by PartOf=, then stops the gate's health poll",
        "Either way FailureAction=poweroff-force forces the TD off",
        "A single exit before READY=1 is not tolerated",
        "PartOf= keeps Requires='s propagation of a stop or restart",
    ):
        assert phrase in comment, phrase
    # Both GPU classes: one gate file (no SEV-SNP copy), required by each prerequisites target.
    assert not (_GPU_ROLE / "files/sev-snp" / _GATE.name).exists()
    for target in ("", "sev-snp/"):
        prerequisites = _GPU_ROLE / f"files/{target}chutes-gpu-prerequisites.target"
        assert _GATE.name in _directives(prerequisites, "Unit")["Requires"]


def _health_over(path: str) -> bytes:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(10)
        client.connect(path)
        client.sendall(
            b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"
        )
        response = b""
        while chunk := client.recv(65536):
            response += chunk
    return response


def _app() -> FastAPI:
    app = FastAPI()

    @app.get("/health")
    async def health():
        return "pong"

    return app


def _server(uds: Path) -> "server_module._ReadyNotifyingServer":
    """The server ``WebServer.run`` builds, prepared as ``uvicorn.Server._serve`` prepares it
    before ``startup`` (the config loaded, the lifespan bound)."""
    # log_config None: uvicorn's dictConfig would reconfigure the test process's loggers.
    config = uvicorn.Config(_app(), uds=str(uds), log_config=None, lifespan="off")
    config.load()
    server = server_module._ReadyNotifyingServer(config)
    server.lifespan = config.lifespan_class(config)
    return server


@pytest.mark.asyncio
async def test_readiness_is_signalled_only_once_the_socket_listens(
    tmp_path, monkeypatch
):
    """A fake notifier connects to the Unix socket at the moment it is called: the connect
    succeeds (bound and listening), and the service answers /health right after."""
    uds = tmp_path / "attestation.sock"
    calls = []

    def fake_notifier():
        assert uds.is_socket()
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
            probe.connect(str(uds))  # ECONNREFUSED/ENOENT before bind + listen
        calls.append("ready")

    monkeypatch.setattr(server_module, "notify_ready", fake_notifier)
    server = _server(uds)
    assert not uds.exists() and calls == []
    await server.startup()
    try:
        assert calls == ["ready"] and server.started
        response = await asyncio.to_thread(_health_over, str(uds))
        assert response.startswith(b"HTTP/1.1 200 ")
        assert response.endswith(b'"pong"')
    finally:
        await server.shutdown()


@pytest.mark.asyncio
async def test_no_readiness_when_the_socket_cannot_be_bound(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(server_module, "notify_ready", lambda: calls.append("ready"))
    server = _server(tmp_path / "absent" / "a.sock")
    with pytest.raises(OSError):
        await server.startup()
    assert calls == [] and not server.started


def _notify_socket(path: Path) -> socket.socket:
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    listener.bind(str(path))
    listener.settimeout(20)
    return listener


def test_notify_ready_sends_one_ready_datagram_to_the_notify_socket(
    tmp_path, monkeypatch
):
    with _notify_socket(tmp_path / "notify") as listener:
        monkeypatch.setenv("NOTIFY_SOCKET", str(tmp_path / "notify"))
        server_module.notify_ready()
        assert listener.recv(4096) == b"READY=1"


def test_notify_ready_reaches_an_abstract_notify_socket(monkeypatch):
    name = f"guest-test-notify-{os.getpid()}-{threading.get_ident()}"
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as listener:
        listener.bind("\0" + name)
        listener.settimeout(20)
        monkeypatch.setenv("NOTIFY_SOCKET", "@" + name)
        server_module.notify_ready()
        assert listener.recv(4096) == b"READY=1"


def test_notify_ready_is_a_no_op_outside_a_notify_unit(monkeypatch):
    monkeypatch.delenv("NOTIFY_SOCKET", raising=False)
    server_module.notify_ready()  # no socket, no error


def test_the_attestation_service_run_notifies_after_its_socket_listens(
    tmp_path, monkeypatch
):
    """End to end: ``AttestationServer.run()`` (via ``WebServer.run``) under a ``$NOTIFY_SOCKET``:
    READY=1 arrives, /health answers on the socket at that moment, and the socket file is
    removed when the server stops (uvicorn.run's own cleanup, kept)."""
    uds = tmp_path / "attestation.sock"
    servers = []

    class Recording(server_module._ReadyNotifyingServer):
        def __init__(self, config):
            super().__init__(config)
            servers.append(self)

    monkeypatch.setattr(server_module, "_ReadyNotifyingServer", Recording)
    monkeypatch.setattr(uvicorn.Config, "configure_logging", lambda self: None)
    config = AttestationServiceConfig(
        hostname="test-node",
        tls_cert_path=None,
        tls_key_path=None,
        client_ca_path=None,
        uds_path=uds,
    )
    service = AttestationServer(config)
    with _notify_socket(tmp_path / "notify") as listener:
        monkeypatch.setenv("NOTIFY_SOCKET", str(tmp_path / "notify"))
        errors = []

        def serve():
            try:
                service.run()
            except (
                BaseException
            ) as exc:  # noqa: BLE001 - reported by the assertion below
                errors.append(exc)

        thread = threading.Thread(target=serve, daemon=True)
        thread.start()
        try:
            assert listener.recv(4096) == b"READY=1"
            response = _health_over(str(uds))
            assert response.startswith(b"HTTP/1.1 200 ")
        finally:
            for server in servers:
                server.should_exit = True
            thread.join(timeout=30)
    assert not thread.is_alive() and errors == []
    assert len(servers) == 1 and servers[0].started
    assert not uds.exists()


def test_a_failed_lifespan_start_reports_nothing_ready_and_exits_with_startup_failure(
    tmp_path, monkeypatch
):
    """uvicorn's ``startup`` returns without binding when the lifespan's startup fails (``started``
    stays false); in ``test_no_readiness_when_the_socket_cannot_be_bound`` the bind raises before
    the ``started`` check is reached.
    """

    @contextlib.asynccontextmanager
    async def lifespan(_app):
        raise RuntimeError("lifespan startup failed")
        yield  # pragma: no cover - never reached

    class Failing(server_module.WebServer):
        def _setup_routes(self):
            pass

    uds = tmp_path / "a.sock"
    monkeypatch.setattr(uvicorn.Config, "configure_logging", lambda self: None)
    with _notify_socket(tmp_path / "notify") as listener:
        monkeypatch.setenv("NOTIFY_SOCKET", str(tmp_path / "notify"))
        with pytest.raises(SystemExit) as exited:
            Failing(ServerConfig(uds_path=uds), lifespan=lifespan).run()
        assert exited.value.code == server_module.STARTUP_FAILURE == 3
        listener.setblocking(False)
        with pytest.raises(BlockingIOError):
            listener.recv(4096)  # no READY=1 was sent
    assert not uds.exists()
