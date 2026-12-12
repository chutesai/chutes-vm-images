"""A chute's launch claim (POST and PUT ``/tee``) through a real ``PlacementEgress``, the agent's
fixed-operation HTTP proxy between the workload and the Chutes validator.

The upstream validator is a fake aiohttp session and podman/nft are never called. PUT /tee runs the
source guard, then the private-mount bootstrap, then the statement capture.
"""

import asyncio
import hashlib
import json
import ssl
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import aiohttp
import pytest
from chutes_agent import egress
from chutes_agent.egress import PlacementEgress
from chutes_agent.runtime_statement import capture_launch_binding
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID
from chutes_guest_common.runtime_statement import sign_bytes

# tests/fixtures/http.py patches aiohttp.ClientSession for every test; the stop test's own
# client needs the real class, captured at import (before any fixture runs).
_CLIENT_SESSION = aiohttp.ClientSession
SOURCE = "def chute():\n    return 'signed source'\n"
CONFIG = "config"
CLAIM = f"/instances/launch_config/{CONFIG}/tee"


def _certificate(name, key, issuer_key=None, issuer_name=None):
    now = datetime.now(timezone.utc)
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, name)])
    return (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer_name or subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=1))
        .not_valid_after(now + timedelta(days=1))
        .sign(issuer_key or key, hashes.SHA256())
    )


@pytest.fixture(autouse=True)
def _no_relay_tls(monkeypatch):
    """The relay's upstream TLS context (memfd-loaded leaf, measured CA) is not under test here
    and the test interpreter may lack ``os.memfd_create``; the constructor runs otherwise.
    """
    monkeypatch.setattr(
        egress, "_tls_context", lambda *args, **kwargs: ssl.create_default_context()
    )


@pytest.fixture
def keys(tmp_path):
    agent_key = ec.generate_private_key(ec.SECP256R1())
    agent = _certificate("synthetic-agent", agent_key)
    leaf_key = ec.generate_private_key(ec.SECP256R1())
    leaf = _certificate(f"chute-{CONFIG}", leaf_key, agent_key, agent.subject)
    # The relay holds the measured leaf G (``cert``); the container leaf W is a second leaf.
    container_key = ec.generate_private_key(ec.SECP256R1())
    container = _certificate(f"chute-{CONFIG}", container_key, agent_key, agent.subject)
    pem = serialization.Encoding.PEM
    ca = tmp_path / "validator-ca.pem"
    ca.write_bytes(agent.public_bytes(pem))
    return SimpleNamespace(
        leaf_key=leaf_key,
        container_key=container_key,
        container_cert=container.public_bytes(pem),
        cert=leaf.public_bytes(pem),
        key=leaf_key.private_bytes(
            pem, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
        ),
        issuer=agent.public_bytes(pem),
        ca=str(ca),
    )


def _launch(**overrides):
    launch = {
        "server_id": "server",
        "enrollment_generation": 1,
        "config_id": CONFIG,
        "placement_generation": 1,
        "egress_policy": {
            "version": "native-egress-v2",
            "allow_external_egress": False,
            "workload_class": "cord",
        },
        "job_id": None,
        "code_sha256": hashlib.sha256(SOURCE.encode()).hexdigest(),
    }
    launch.update(overrides)
    return launch


def _relay(keys, **launch):
    config = SimpleNamespace(
        resolved_managed_control_url=lambda: "https://validator.example",
        ca_path=keys.ca,
    )
    return PlacementEgress(
        _launch(**launch),
        config,
        AsyncMock(return_value=(0, "", "")),
        cert_pem=keys.cert,
        key_pem=keys.key,
        issuer_pem=keys.issuer,
        container_leaf_cert=keys.container_cert,
    )


class _Upstream:
    """The validator: POST /tee answers the symmetric key, PUT /tee the verified response."""

    def __init__(self, code=SOURCE, instance_id="instance", post_instance_id=None):
        self.calls = []
        self.code = code
        self.instance_id = instance_id
        self.post_instance_id = post_instance_id

    def request(self, method, url, **kwargs):
        self.calls.append((method, url))
        if method == "POST":
            document = {"symmetric_key": "never-retained"}
            if self.post_instance_id is not None:
                document["instance_id"] = self.post_instance_id
        else:
            document = {
                "instance_id": self.instance_id,
                "code": self.code,
                "mount_sessions": [],
                "secrets": {"never": "retained"},
            }
        body = json.dumps(document).encode()

        async def chunks(_size):
            yield body

        class Response:
            status = 200
            headers = {"Content-Type": "application/json"}
            content = SimpleNamespace(iter_chunked=chunks)

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_args):
                return None

        return Response()

    async def close(self):
        return None


def _request(method, body):
    payload = json.dumps(body).encode()

    async def chunks(_size):
        yield payload

    return SimpleNamespace(
        method=method,
        path=CLAIM,
        raw_path=CLAIM,
        query={},
        headers={"Content-Type": "application/json"},
        content=SimpleNamespace(iter_chunked=chunks),
    )


def _post_body(keys, e2e="synthetic-e2e-key"):
    # The container claims with its own leaf W and signs its E2E key with it.
    return {
        "tls_cert": keys.container_cert.decode(),
        "native_process_incarnation": "workload-process",
        "e2e_pubkey": e2e,
        "e2e_pubkey_sig": sign_bytes(
            keys.container_key, f"{e2e}:{CONFIG}".encode()
        ).hex(),
    }


async def _claim(relay, keys):
    post = await relay._handle(_request("POST", _post_body(keys)))
    put = await relay._handle(_request("PUT", {}))
    return post, put


@pytest.mark.asyncio
async def test_native_post_then_put_sequence_binds_the_verified_instance(keys):
    relay = _relay(keys)
    relay.http = _Upstream()
    post, put = await _claim(relay, keys)
    assert post.status == put.status == 200
    assert json.loads(put.body)["code"] == SOURCE
    assert relay.runtime_binding == {
        "instance_id": "instance",
        "e2e_pubkey": "synthetic-e2e-key",
        "process_incarnation": "workload-process",
    }


@pytest.mark.asyncio
async def test_substituted_source_at_verification_aborts_the_claim(keys):
    """A PUT /tee 200 whose code differs from the signed launch's source hash is
    withheld (502) and binds nothing; the SDK never receives the substituted source."""
    from aiohttp import web

    relay = _relay(keys)
    relay.http = _Upstream(code=SOURCE + "# substituted\n")
    assert (await relay._handle(_request("POST", _post_body(keys)))).status == 200
    with pytest.raises(web.HTTPBadGateway) as error:
        await relay._handle(_request("PUT", {}))
    assert error.value.text == "verified source differs from the signed launch"
    assert not hasattr(relay, "runtime_binding")


@pytest.mark.parametrize("value", [None, "", "C" * 64, "c" * 63, 7])
def test_relay_refuses_a_launch_without_code_sha256(keys, value):
    launch = {"code_sha256": value}
    with pytest.raises(RuntimeError, match="source hash"):
        _relay(keys, **launch)
    missing = _launch()
    missing.pop("code_sha256")
    config = SimpleNamespace(
        resolved_managed_control_url=lambda: "https://validator.example",
        ca_path=keys.ca,
    )
    with pytest.raises(RuntimeError, match="source hash"):
        PlacementEgress(
            missing,
            config,
            AsyncMock(),
            cert_pem=keys.cert,
            key_pem=keys.key,
            issuer_pem=keys.issuer,
            container_leaf_cert=keys.container_cert,
        )


@pytest.mark.asyncio
async def test_mount_hook_then_statement_hook_capture_once(keys):
    """The private-mount bootstrap may capture first (as ``PlacementMounts.install`` does); the
    statement hook's identical repeat capture is a no-op, never a 502."""
    relay = _relay(keys)
    relay.http = _Upstream()
    seen = []

    async def install(target, path, request_body, response_body):
        assert target is relay and path == CLAIM
        capture_launch_binding(target, path, request_body, response_body)
        seen.append(dict(target.runtime_binding))

    relay.mount_bootstrap = install
    post, put = await _claim(relay, keys)
    assert post.status == put.status == 200
    assert seen == [relay.runtime_binding]


@pytest.mark.asyncio
async def test_private_mount_bootstrap_runs_on_put(keys):
    """The mount bootstrap receives the PUT-only instance_id, code and mount_sessions."""
    relay = _relay(keys)
    relay.http = _Upstream()
    calls = []

    async def install(target, path, request_body, response_body):
        calls.append(json.loads(response_body))

    relay.mount_bootstrap = install
    await _claim(relay, keys)
    assert len(calls) == 1
    assert {"instance_id", "code", "mount_sessions"} <= set(calls[0])


@pytest.mark.asyncio
async def test_post_never_calls_the_mount_bootstrap(keys):
    """POST /tee never triggers the bootstrap."""
    relay = _relay(keys)
    relay.http = _Upstream()
    bootstrap = AsyncMock()
    relay.mount_bootstrap = bootstrap
    assert (await relay._handle(_request("POST", _post_body(keys)))).status == 200
    bootstrap.assert_not_awaited()
    assert relay.pending_claim["config_id"] == CONFIG


@pytest.mark.asyncio
async def test_post_answered_with_an_instance_id_binds_nothing(keys):
    """The capture phase is the request's method: after a normal POST /tee, a second POST 200
    whose answer carries an ``instance_id`` retains the same claim facts and binds nothing."""
    relay = _relay(keys)
    relay.http = _Upstream()
    bootstrap = AsyncMock()
    relay.mount_bootstrap = bootstrap
    assert (await relay._handle(_request("POST", _post_body(keys)))).status == 200
    relay.http.post_instance_id = "instance"
    assert (await relay._handle(_request("POST", _post_body(keys)))).status == 200
    assert relay.pending_claim["config_id"] == CONFIG
    assert not hasattr(relay, "runtime_binding")
    bootstrap.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("instance_id", ["", None])
async def test_put_without_an_instance_id_is_refused_before_any_hook(keys, instance_id):
    """A PUT /tee 200 without a non-empty
    ``instance_id`` is withheld (502) before the mount bootstrap and the capture, so the PUT
    request body is never read and nothing is bound (an empty id must not re-enter the POST
    phase)."""
    from aiohttp import web

    relay = _relay(keys)
    relay.http = _Upstream(instance_id=instance_id)
    bootstrap = AsyncMock()
    relay.mount_bootstrap = bootstrap
    assert (await relay._handle(_request("POST", _post_body(keys)))).status == 200
    with pytest.raises(web.HTTPBadGateway) as error:
        await relay._handle(_request("PUT", _post_body(keys)))
    assert error.value.text == "invalid placement claim binding"
    bootstrap.assert_not_awaited()
    assert not hasattr(relay, "runtime_binding")


@pytest.mark.asyncio
async def test_stop_during_a_put_mount_bootstrap_is_bounded(
    keys, tmp_path, monkeypatch
):
    """A stop holding the runner's lifecycle lock closes the relay while a PUT's
    mount hook waits for that lock; ``close`` returns within the relay's explicit shutdown timeout
    and the hook never installs."""
    monkeypatch.setattr(egress, "RELAY_SHUTDOWN_TIMEOUT_SECONDS", 0.3)
    monkeypatch.setattr(egress, "cleanup_abandoned", AsyncMock())
    # close() stops the ingress gate and removes its credential directory first; nothing
    # resolves under the real /run.
    from chutes_agent import ingress_gate

    monkeypatch.setattr(ingress_gate, "GATE_CREDENTIAL_ROOT", tmp_path / "gates")
    relay = _relay(keys)
    # A relative socket path in tmp_path: an AF_UNIX path is limited to 107 bytes, which the
    # pytest basetemp of a deep scratch directory exceeds.
    monkeypatch.chdir(tmp_path)
    relay.directory = Path("relay")
    relay.socket_path = relay.directory / "control.sock"
    inspected = json.dumps(
        [{"subnets": [{"subnet": "10.89.0.0/24", "gateway": "10.89.0.1"}]}]
    )

    async def command(argv, **_kwargs):
        return inspected if argv[1:3] == ["network", "inspect"] else ""

    relay._command = command
    relay._install_network_policy = AsyncMock()
    await relay.start()
    assert relay.container_address == "10.89.0.2"
    relay.http = (
        _Upstream()
    )  # the started session is the suite's aiohttp mock; replace it
    assert relay.web_runner._shutdown_timeout == 0.3
    lifecycle_lock = asyncio.Lock()
    waiting, installed = asyncio.Event(), asyncio.Event()

    async def install(target, path, request_body, response_body):
        waiting.set()
        async with lifecycle_lock:
            installed.set()

    relay.mount_bootstrap = install
    connector = aiohttp.UnixConnector(path=str(relay.socket_path))
    async with _CLIENT_SESSION(connector=connector) as client:
        async with client.post(
            f"http://relay{CLAIM}", json=_post_body(keys)
        ) as response:
            assert response.status == 200
        async with (
            lifecycle_lock
        ):  # the stop's hold (runner.stop takes the lifecycle lock)

            async def put():
                try:
                    async with client.put(f"http://relay{CLAIM}", json={}) as response:
                        return response.status
                except aiohttp.ClientError:
                    return None

            request = asyncio.create_task(put())
            await asyncio.wait_for(waiting.wait(), 5)
            started = time.monotonic()
            await relay.close(container_absent=True)
            assert time.monotonic() - started < 3
        status = await asyncio.wait_for(request, 5)
    await asyncio.sleep(0)
    assert not installed.is_set()
    assert status != 200
    assert relay.state == "closed"
