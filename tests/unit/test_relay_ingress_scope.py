"""The placement relay (``chutes_agent.egress.PlacementEgress``) acts only as the measured leaf G
and owns the ingress gate.

The relay is built by its own constructor from synthetic keys; nothing binds a port or touches
``/run``.
"""

from __future__ import annotations

import ast
import asyncio
import hashlib
import json
import os
import ssl
import stat
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import aiohttp
import pytest
from aiohttp import web
from chutes_agent import egress, ingress_gate
from chutes_agent.egress import PlacementEgress
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

EGRESS_SOURCE = Path(egress.__file__)
STORAGE = "storage-a"


def _leaf(name: str, issuer_key=None, issuer_name=None):
    key = ec.generate_private_key(ec.SECP256R1())
    now = datetime.now(timezone.utc)
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, name)])
    certificate = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer_name or subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=1))
        .not_valid_after(now + timedelta(days=1))
        .sign(issuer_key or key, hashes.SHA256())
    )
    pem = certificate.public_bytes(serialization.Encoding.PEM)
    spki = hashlib.sha256(
        certificate.public_key().public_bytes(
            serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo
        )
    ).hexdigest()
    return SimpleNamespace(
        key=key,
        cert_pem=pem,
        key_pem=key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        ),
        spki=spki,
    )


class _Dialled(Exception):
    pass


class _Request:
    def __init__(self, method, path, body=b"", query=None, headers=None):
        self.method, self.path, self.raw_path = method, path, path
        self.query = query or {}
        self.headers = headers or {}

        async def chunks(_size):
            if body:
                yield body

        self.content = SimpleNamespace(iter_chunked=chunks)


def _launch(*, restricted=True, job_id=None):
    return {
        "server_id": "server-1",
        "enrollment_generation": 1,
        "config_id": "config-a",
        "placement_generation": 1,
        "egress_policy": {
            "version": "native-egress-v2",
            "allow_external_egress": not restricted,
            "workload_class": "job" if job_id else "cord",
        },
        "job_id": job_id,
        "code_sha256": "c" * 64,
    }


class _Runner:
    """The runner's ``_run`` seam: answers podman, nft and systemctl; records every argv."""

    def __init__(self, *, inspect=None, start_rc=0, active="active", stop_rc=0):
        self.calls = []
        self.inspect = inspect or [
            {"subnets": [{"subnet": "10.89.0.0/24", "gateway": "10.89.0.1"}]}
        ]
        self.start_rc, self.active, self.stop_rc = start_rc, active, stop_rc
        self.tables = {}

    async def __call__(self, argv, **kwargs):
        self.calls.append(list(argv))
        if argv[:3] == ["podman", "network", "inspect"]:
            return 0, json.dumps(self.inspect), ""
        if argv[:3] == ["podman", "network", "ls"]:
            return 0, "[]", ""
        if argv[:3] == ["nft", "-j", "-f"]:
            document = json.loads(kwargs["input_bytes"])
            adds = [item["add"] for item in document["nftables"] if "add" in item]
            self.tables[adds[0]["table"]["name"]] = {"nftables": adds}
            return 0, "", ""
        if argv[:4] == ["nft", "-j", "list", "table"]:
            return 0, json.dumps(self.tables.get(argv[-1], {"nftables": []})), ""
        if argv[:4] == ["nft", "-j", "list", "tables"]:
            return 0, json.dumps({"nftables": []}), ""
        if argv[:2] == ["systemctl", "start"]:
            return self.start_rc, "", ""
        if argv[:2] == ["systemctl", "is-active"]:
            return (0 if self.active == "active" else 3), self.active + "\n", ""
        if argv[:2] == ["systemctl", "stop"]:
            return self.stop_rc, "", ""
        return 0, "", ""


@pytest.fixture
def pki():
    agent_key = ec.generate_private_key(ec.SECP256R1())
    agent_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "agent")])
    return SimpleNamespace(
        g=_leaf("chute-config-a", agent_key, agent_name),
        w=_leaf("chute-config-a", agent_key, agent_name),
        issuer=_leaf("agent").cert_pem,
    )


@pytest.fixture
def contexts(monkeypatch):
    recorded = []

    def tls_context(cert, key, issuer, *, ca=None, peer_cert=None):
        recorded.append(SimpleNamespace(cert=cert, key=key, peer_cert=peer_cert))
        return ssl.create_default_context()

    monkeypatch.setattr(egress, "_tls_context", tls_context)
    return recorded


@pytest.fixture
def gate_root(monkeypatch, tmp_path):
    root = tmp_path / "gates"
    monkeypatch.setattr(ingress_gate, "GATE_CREDENTIAL_ROOT", root)
    return root


def _relay(
    pki, runner=None, *, restricted=True, job_id=None, wg_iface=None, launch_extra=None
):
    config = SimpleNamespace(
        resolved_managed_control_url=lambda: "https://validator.example",
        ca_path="/nonexistent-ca.pem",
    )
    if wg_iface:
        config.wg_iface = wg_iface
    return PlacementEgress(
        {**_launch(restricted=restricted, job_id=job_id), **(launch_extra or {})},
        config,
        runner or _Runner(),
        cert_pem=pki.g.cert_pem,
        key_pem=pki.g.key_pem,
        issuer_pem=pki.issuer,
        container_leaf_cert=pki.w.cert_pem,
    )


def _learn(relay, storage):
    relay._learn_peers(
        "/storage/peers/local",
        {
            "peers": [
                {
                    "server_id": STORAGE,
                    "host": "10.0.0.2",
                    "port": 8445,
                    "cert_pubkey_hash": storage.spki,
                }
            ]
        },
    )

    class Answer:
        status = 200

        def __init__(self):
            document = json.dumps(
                {
                    "server_id": STORAGE,
                    "attested_cert": storage.cert_pem.decode(),
                    "cert_pubkey_hash": storage.spki,
                }
            ).encode()

            async def chunks(_size):
                yield document

            self.content = SimpleNamespace(iter_chunked=chunks)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

    relay.http = SimpleNamespace(get=lambda _url, **_kwargs: Answer())


class _PeerSessions:
    """Replaces aiohttp.ClientSession for the peer dial: records requests, answers per path."""

    def __init__(self, answers=None):
        self.requests = []
        self.answers = answers or {}

    def __call__(self, *args, **kwargs):
        sessions = self

        class Session:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *_args):
                return None

            def request(self, method, url, **kwargs):
                sessions.requests.append((method, url, kwargs))
                answer = sessions.answers.get(url.split("://", 1)[1].split("/", 1)[1])

                class Context:
                    async def __aenter__(self):
                        if answer is None:
                            raise _Dialled
                        return answer

                    async def __aexit__(self, *_args):
                        return None

                return Context()

        return Session()


def _answer(status, body: bytes):
    async def chunks(_size):
        for offset in range(0, len(body), 65536):
            yield body[offset : offset + 65536]

    return SimpleNamespace(
        status=status,
        headers={"Content-Type": "application/json"},
        content=SimpleNamespace(iter_chunked=chunks),
    )


@pytest.mark.asyncio
async def test_relay_acts_only_as_the_measured_leaf(pki, contexts, monkeypatch):
    from chutes_guest_common.custody_contracts import CustodySignedDocumentV1, KeyThreshold
    from chutes_guest_common.custody_crypto import verify_document

    relay = _relay(pki)
    assert relay.cert == pki.g.cert_pem and relay.container_leaf_cert == pki.w.cert_pem
    storage = _leaf("storage")
    _learn(relay, storage)
    monkeypatch.setattr(aiohttp, "TCPConnector", lambda **_kwargs: None)
    sessions = _PeerSessions()
    monkeypatch.setattr(aiohttp, "ClientSession", sessions)
    with pytest.raises(_Dialled):
        await relay._peer_request(
            _Request("POST", f"/peer/{STORAGE}/storage/object/put", b"data")
        )
    # The metadata peer context.
    session = "0" * 8 + "-0000-0000-0000-" + "0" * 12
    metadata = _leaf("metadata")
    relay.mount_session_ids = {session}
    relay.mount_metadata_peers = {
        session: ("https://10.0.0.9:8446", metadata.cert_pem.decode(), metadata.spki)
    }
    relay.mount_authorizations = {session: "authorization"}

    def dial(*_args, **_kwargs):
        raise _Dialled

    relay.http = SimpleNamespace(request=dial)
    with pytest.raises(_Dialled):
        await relay._metadata_request(
            _Request("POST", f"/mount-meta/{session}/rpc", b"{}")
        )
    # Validator, storage-peer and metadata-peer contexts: every one loads G, never W.
    assert len(contexts) == 3
    assert [entry.peer_cert is not None for entry in contexts] == [False, True, True]
    for entry in contexts:
        assert (entry.cert, entry.key) == (pki.g.cert_pem, pki.g.key_pem)
    # The custody requester block carries G and verifies with G.
    capability = _capability(pki.g.spki)
    raw = json.dumps(
        {
            "volume_id": "v",
            "object_id": "o",
            "generation": "1",
            "grant": "g",
            "requester": {"capability": capability},
        }
    ).encode()
    block = json.loads(relay._object_get_body(raw, STORAGE, storage.spki))["requester"]
    assert block["certificate"] == pki.g.cert_pem.decode()
    verify_document(
        CustodySignedDocumentV1.model_validate(block["request"]),
        {pki.g.spki: pki.g.key.public_key()},
        KeyThreshold(key_ids=[pki.g.spki], threshold=1),
        ed25519_only=False,
    )
    # Source scan: the module's only sign_document calls are in _object_get_body (two schemas).
    tree = ast.parse(EGRESS_SOURCE.read_text(encoding="utf-8"))
    calls = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for inner in ast.walk(node):
                if (
                    isinstance(inner, ast.Call)
                    and getattr(inner.func, "id", None) == "sign_document"
                ):
                    calls.append(node.name)
    assert calls == ["_object_get_body", "_object_get_body"]
    source = EGRESS_SOURCE.read_text(encoding="utf-8")
    assert (
        '"chutes.chutefs-requester-request"' in source
        and "LAUNCH_READ_SCHEMA" in source
    )
    # The claim observer: the claimed tls_cert must be W and the E2E key W-signed.
    from chutes_agent.runtime_statement import capture_launch_binding
    from chutes_guest_common.runtime_statement import sign_bytes

    path = "/instances/launch_config/config-a/tee"

    def claim(target, tls_cert, signer):
        body = {
            "tls_cert": tls_cert.decode(),
            "native_process_incarnation": "p",
            "e2e_pubkey": "e2e",
            "e2e_pubkey_sig": sign_bytes(signer, b"e2e:config-a").hex(),
        }
        capture_launch_binding(
            target, path, json.dumps(body), json.dumps({}), method="POST"
        )

    with pytest.raises(ValueError, match="container leaf"):
        claim(relay, pki.g.cert_pem, pki.g.key)
    with pytest.raises(Exception):
        claim(relay, pki.w.cert_pem, pki.g.key)
    assert getattr(relay, "pending_claim", None) is None
    claim(relay, pki.w.cert_pem, pki.w.key)
    assert relay.pending_claim["e2e_pubkey"] == "e2e"


def _capability(leaf_spki):
    import uuid

    from cryptography.hazmat.primitives.asymmetric import ed25519
    from chutes_guest_common.custody_crypto import sign_document

    now = int(time.time())
    return sign_document(
        {
            "schema": "chutes.custody-requester-capability",
            "version": 1,
            "capability_id": str(uuid.uuid4()),
            "policy_id": "a" * 64,
            "policy_generation": 1,
            "custody_epoch": 1,
            "recipient_kind": "workload_agent",
            "requester_spki_sha256": leaf_spki,
            "operations": ["object_get"],
            "read_subjects": ["v"],
            "mounts": [],
            "claims_sha256": "c" * 64,
            "commitment_sha256": "d" * 64,
            "issued_at": now,
            "expires_at": now + 3600,
        },
        ed25519.Ed25519PrivateKey.generate(),
    ).model_dump(mode="json")


@pytest.mark.asyncio
async def test_model_files_only_for_relayed_successful_ensures(
    pki, contexts, monkeypatch
):
    relay = _relay(pki)
    storage = _leaf("storage")
    _learn(relay, storage)
    monkeypatch.setattr(aiohttp, "TCPConnector", lambda **_kwargs: None)
    revision = "a" * 40
    ensure = json.dumps(
        {
            "repo_id": "org/model",
            "revision": revision,
            "requested_revision": "main",
            "request_id": "r1",
            "capability": "cap",
        }
    ).encode()
    present = json.dumps(
        {"present": True, "repo_id": "org/model", "revision": revision}
    ).encode()

    async def file(query, server=STORAGE):
        return await relay._peer_request(
            _Request("GET", f"/peer/{server}/storage/model/file", query=query)
        )

    wanted = {"repo_id": "org/model", "path": "config.json", "revision": revision}
    # None ensured yet: 403 before any dial.
    sessions = _PeerSessions({"storage/model/ensure": _answer(500, b"{}")})
    monkeypatch.setattr(aiohttp, "ClientSession", sessions)
    with pytest.raises(web.HTTPForbidden):
        await file(wanted)
    # A failed ensure records nothing.
    response = await relay._peer_request(
        _Request("POST", f"/peer/{STORAGE}/storage/model/ensure", ensure)
    )
    assert response.status == 500
    with pytest.raises(web.HTTPForbidden):
        await file(wanted)
    # An ensure answer over 64 KiB: 502 and nothing recorded.
    sessions.answers["storage/model/ensure"] = _answer(
        200, present + b" " * (64 * 1024)
    )
    with pytest.raises(web.HTTPBadGateway):
        await relay._peer_request(
            _Request("POST", f"/peer/{STORAGE}/storage/model/ensure", ensure)
        )
    with pytest.raises(web.HTTPForbidden):
        await file(wanted)
    # An answer naming another repo records nothing either.
    sessions.answers["storage/model/ensure"] = _answer(
        200,
        json.dumps(
            {"present": True, "repo_id": "org/other", "revision": revision}
        ).encode(),
    )
    await relay._peer_request(
        _Request("POST", f"/peer/{STORAGE}/storage/model/ensure", ensure)
    )
    with pytest.raises(web.HTTPForbidden):
        await file(wanted)
    # The relayed 200 {"present": true} of the same (server, repo, revision) admits the file.
    sessions.answers["storage/model/ensure"] = _answer(200, present)
    response = await relay._peer_request(
        _Request("POST", f"/peer/{STORAGE}/storage/model/ensure", ensure)
    )
    assert response.status == 200 and json.loads(response.body) == json.loads(present)
    with pytest.raises(_Dialled):
        await file(wanted)
    for other in (
        {**wanted, "repo_id": "org/other"},
        {**wanted, "revision": "b" * 40},
        {"path": "x"},
    ):
        with pytest.raises(web.HTTPForbidden):
            await file(other)
    relay._learn_peers(
        "/storage/peers/local",
        {
            "peers": [
                {
                    "server_id": "storage-b",
                    "host": "10.0.0.3",
                    "port": 8445,
                    "cert_pubkey_hash": storage.spki,
                }
            ]
        },
    )
    with pytest.raises(web.HTTPForbidden):
        await file(wanted, server="storage-b")


@pytest.mark.asyncio
async def test_model_file_query_is_exactly_the_checked_triple_on_a_real_request(
    pki, contexts, monkeypatch
):
    """A real aiohttp request's query ``get`` answers a repeated key's first value while the
    storage guest's route binds the last, so the relay refuses a repeated, missing, extra or empty
    key before any dial and forwards only the checked triple; the POST operations carry no query."""
    from urllib.parse import parse_qsl

    import yarl
    from aiohttp.test_utils import make_mocked_request

    relay = _relay(pki)
    storage = _leaf("storage")
    _learn(relay, storage)
    monkeypatch.setattr(aiohttp, "TCPConnector", lambda **_kwargs: None)
    ensured, other = "a" * 40, "b" * 40
    relay.relayed_models = {STORAGE: {("ensured/repo", ensured)}}
    sessions = _PeerSessions()
    monkeypatch.setattr(aiohttp, "ClientSession", sessions)
    base = f"/peer/{STORAGE}/storage/model/file?"

    async def file(raw_query):
        return await relay._peer_request(make_mocked_request("GET", base + raw_query))

    # The honest form dials, forwarding exactly the checked triple.
    with pytest.raises(_Dialled):
        await file(f"repo_id=ensured%2Frepo&revision={ensured}&path=config.json")
    method, url, kwargs = sessions.requests[-1]
    assert method == "GET" and url.endswith(":8445/storage/model/file")
    checked = {"repo_id": "ensured/repo", "revision": ensured, "path": "config.json"}
    assert kwargs["params"] == checked
    # What the storage guest's query parser (Starlette: parse_qsl, last value wins) binds from the
    # forwarded URL is that same triple.
    forwarded = yarl.URL(url).with_query(kwargs["params"]).raw_query_string
    assert dict(parse_qsl(forwarded, keep_blank_values=True)) == checked
    dialled = len(sessions.requests)
    # The attack: the ensured pair first, another repo/revision last.
    for raw in (
        f"repo_id=ensured%2Frepo&revision={ensured}&path=config.json"
        f"&repo_id=other%2Frepo&revision={other}",
        f"repo_id=ensured%2Frepo&revision={ensured}&path=a&path=b",
        f"repo_id=ensured%2Frepo&revision={ensured}&path=config.json&extra=1",
        f"repo_id=ensured%2Frepo&revision={ensured}&path=config.json&",
        f"repo_id=ensured%2Frepo&revision={ensured}",
        f"repo_id=ensured%2Frepo&revision={ensured}&path=",
    ):
        with pytest.raises(web.HTTPForbidden):
            await file(raw)
    # A POST peer operation with any query is refused before any dial as well.
    for operation in ("object/put", "object/get", "model/ensure"):
        with pytest.raises(web.HTTPForbidden):
            await relay._peer_request(
                make_mocked_request("POST", f"/peer/{STORAGE}/storage/{operation}?x=1")
            )
    assert len(sessions.requests) == dialled


@pytest.mark.asyncio
async def test_container_address_is_fixed_inside_the_placement_subnet(
    pki, contexts, tmp_path, monkeypatch
):
    monkeypatch.setattr(egress, "ROOT", tmp_path / "egress")
    monkeypatch.setattr(
        aiohttp, "ClientSession", lambda **_kwargs: SimpleNamespace(close=None)
    )
    runner = _Runner(
        inspect=[{"subnets": [{"subnet": "10.89.3.0/24", "gateway": "10.89.3.1"}]}]
    )
    relay = _relay(pki, runner)
    with pytest.raises(RuntimeError, match="no fixed container address"):
        relay.container_args()

    class Site:
        def __init__(self, *_args, **_kwargs):
            pass

        async def start(self):
            return None

    class AppRunner:
        def __init__(self, *_args, **_kwargs):
            self.sites = []

        async def setup(self):
            return None

    monkeypatch.setattr(egress.web, "AppRunner", AppRunner)
    monkeypatch.setattr(egress.web, "UnixSite", Site)
    monkeypatch.setattr(egress.os, "chmod", lambda *_args: None)
    assert relay.subnet is None
    await relay.start()
    assert relay.container_address == "10.89.3.2"
    # The same inspection gives the subnet the placement table pins to the bridge.
    assert relay.subnet == "10.89.3.0/24"
    installed = json.dumps(runner.tables[relay.table])
    assert installed.count('{"prefix": {"addr": "10.89.3.0", "len": 24}}') == 3
    args = relay.container_args()
    assert args[args.index("--ip") + 1] == "10.89.3.2"
    assert args[args.index("--network") + 1] == relay.network
    inspect = [call for call in runner.calls if call[1:3] == ["network", "inspect"]]
    assert inspect == [["podman", "network", "inspect", relay.network]]
    for bad in (
        [{"subnets": []}],
        [
            {
                "subnets": [
                    {"subnet": "10.89.3.0/24", "gateway": "10.89.3.1"},
                    {"subnet": "10.89.4.0/24", "gateway": "10.89.4.1"},
                ]
            }
        ],
        [{"subnets": [{"subnet": "10.89.3.0/30", "gateway": "10.89.3.2"}]}],
        [{"subnets": [{"subnet": "10.89.3.0/24", "gateway": "10.89.9.1"}]}],
        [
            {"subnets": [{"subnet": "10.89.3.0/24", "gateway": "10.89.3.1"}]},
            {"subnets": []},
        ],
        "not-a-list",
    ):
        with pytest.raises(RuntimeError):
            PlacementEgress._container_address(json.dumps(bad))
    # An IPv6 subnet beside the IPv4 one is ignored (the placement network is IPv4 only).
    assert (
        PlacementEgress._container_address(
            json.dumps(
                [
                    {
                        "subnets": [
                            {"subnet": "fd00::/64", "gateway": "fd00::1"},
                            {"subnet": "10.1.0.0/24", "gateway": "10.1.0.1"},
                        ]
                    }
                ]
            )
        )
        == "10.1.0.2"
    )


@pytest.mark.asyncio
async def test_gate_lifecycle_is_owned_by_the_relay(
    pki, contexts, gate_root, monkeypatch
):
    runner = _Runner()
    relay = _relay(pki, runner)
    relay.container_address = "10.89.0.2"
    digest9 = relay.identity_digest[:9]
    unit = f"chutes-ingress-gate@{digest9}.service"
    await relay.start_gate(
        ports={"primary": 8000, "logging": 8001},
        validator_ss58="5" + "V" * 47,
        miner_ss58="5" + "M" * 47,
    )
    directory = gate_root / digest9
    assert stat.S_IMODE(directory.stat().st_mode) == 0o700
    assert stat.S_IMODE(gate_root.stat().st_mode) == 0o700
    for name in ("gate.key", "gate.crt", "gate.json"):
        assert stat.S_IMODE((directory / name).stat().st_mode) == 0o600, name
    assert (directory / "gate.crt").read_bytes() == pki.g.cert_pem
    document = json.loads((directory / "gate.json").read_text())
    # The gate's upstream socket is bound to this placement's bridge.
    assert document.pop("upstream_interface") == relay.bridge
    assert document == ingress_gate.gate_config_document(
        config_id="config-a",
        primary_port=8000,
        logging_port=8001,
        upstream_host="10.89.0.2",
        container_leaf_certificate=pki.w.cert_pem.decode(),
        validator_ss58="5" + "V" * 47,
        miner_ss58="5" + "M" * 47,
        forward_logging=True,
    )
    loaded = ingress_gate.load_config(directory)
    assert loaded.container_leaf_spki_sha256 == pki.w.spki
    assert loaded.upstream_interface == relay.bridge
    assert [call for call in runner.calls if call[0] == "systemctl"] == [
        ["systemctl", "start", unit],
        ["systemctl", "is-active", unit],
    ]
    # observe() requires the unit active.
    relay.web_runner = SimpleNamespace(sites={"site"})
    runner.active = "inactive"
    with pytest.raises(RuntimeError, match="ingress gate"):
        await relay.observe()
    # close() stops the unit and removes the directory before the rest of the teardown.
    order = []
    original_cleanup = egress.cleanup_abandoned

    async def cleanup(identity, run):
        order.append("cleanup")
        assert not directory.exists()
        await original_cleanup(identity, run)

    monkeypatch.setattr(egress, "cleanup_abandoned", cleanup)
    monkeypatch.setattr(egress, "ROOT", gate_root.parent / "egress")
    relay.web_runner = SimpleNamespace(
        cleanup=lambda: _record(order, "web_runner"), sites=set()
    )
    relay.http = None
    runner.calls.clear()
    await relay.close(container_absent=True)
    assert runner.calls[0] == ["systemctl", "stop", unit] and order == [
        "web_runner",
        "cleanup",
    ]
    assert not directory.exists()
    # Idempotent teardown: a relay whose gate never started, an abandoned placement whose gate is gone.
    other = _relay(pki, _Runner())
    other.web_runner = None
    other.http = None
    await other.close(container_absent=True)
    await original_cleanup(other.identity, _Runner())
    # A failed start stops the unit, removes the directory and raises.
    failing = _Runner(start_rc=1)
    relay = _relay(pki, failing)
    relay.container_address = "10.89.0.2"
    with pytest.raises(RuntimeError, match="failed to start"):
        await relay.start_gate(
            ports={"primary": 8000, "logging": 8001},
            validator_ss58="5" + "V" * 47,
            miner_ss58="5" + "M" * 47,
        )
    assert ["systemctl", "stop", unit] in failing.calls and not (
        gate_root / digest9
    ).exists()
    # An inactive unit after start: the same.
    inactive = _Runner(active="failed")
    relay = _relay(pki, inactive)
    relay.container_address = "10.89.0.2"
    with pytest.raises(RuntimeError, match="not active"):
        await relay.start_gate(
            ports={"primary": 8000, "logging": 8001},
            validator_ss58="5" + "V" * 47,
            miner_ss58="5" + "M" * 47,
        )
    assert not (gate_root / digest9).exists()
    # close() raises after the removal when the stop fails.
    stuck = _Runner(stop_rc=1)
    relay = _relay(pki, stuck)
    relay.container_address = "10.89.0.2"
    await relay.start_gate(
        ports={"primary": 8000, "logging": 8001},
        validator_ss58="5" + "V" * 47,
        miner_ss58="5" + "M" * 47,
    )
    with pytest.raises(RuntimeError, match="could not be stopped"):
        await relay.close(container_absent=True)
    assert not (gate_root / digest9).exists()
    with pytest.raises(RuntimeError, match="could not be stopped"):
        await original_cleanup(relay.identity, stuck)
    # A stop that times out still removes the credentials first.
    hanging = _Runner()
    relay = _relay(pki, hanging)
    relay.container_address = "10.89.0.2"
    await relay.start_gate(
        ports={"primary": 8000, "logging": 8001},
        validator_ss58="5" + "V" * 47,
        miner_ss58="5" + "M" * 47,
    )
    assert (gate_root / digest9).exists()
    plain_runner = hanging.__call__

    async def never_stops(argv, **kwargs):
        if argv[:2] == ["systemctl", "stop"]:
            await asyncio.sleep(3600)
        return await plain_runner(argv, **kwargs)

    monkeypatch.setattr(egress, "GATE_START_TIMEOUT_SECONDS", 0.01)
    with pytest.raises(asyncio.TimeoutError):
        await egress.stop_gate(digest9, never_stops)
    assert not (gate_root / digest9).exists()


@pytest.mark.asyncio
async def test_encrypted_image_gate_forwards_no_logging_port(pki, contexts, gate_root):
    """For a launch whose signed claims carry ``image_encryption`` the relay writes the gate's
    logging listener without an upstream (the gate refuses every request there); a plain launch's
    gate forwards the logging port to the container's 8001.
    """

    encryption = {
        "scheme": "ocicrypt-jwe/v1",
        "config_digest": "sha256:" + "d" * 64,
        "recipient_spki_sha256": "e" * 64,
    }
    listeners = {}
    for name, extra in (
        ("plain", None),
        ("encrypted", {"image_encryption": encryption}),
    ):
        relay = _relay(pki, _Runner(), launch_extra=extra)
        relay.container_address = "10.89.0.2"
        assert relay.forward_logging is (extra is None)
        assert egress.forwards_logging({**_launch(), **(extra or {})}) is (
            extra is None
        )
        await relay.start_gate(
            ports={"primary": 8000, "logging": 8001},
            validator_ss58="5" + "V" * 47,
            miner_ss58="5" + "M" * 47,
        )
        directory = gate_root / relay.identity_digest[:9]
        listeners[name] = (
            json.loads((directory / "gate.json").read_text())["listeners"],
            ingress_gate.load_config(directory).listeners,
        )
        ingress_gate.remove_gate_credentials(relay.identity_digest[:9])
    assert listeners["plain"] == (
        [{"port": 8000, "upstream_port": 8000}, {"port": 8001, "upstream_port": 8001}],
        ((8000, 8000), (8001, 8001)),
    )
    assert listeners["encrypted"] == (
        [{"port": 8000, "upstream_port": 8000}, {"port": 8001, "upstream_port": None}],
        ((8000, 8000), (8001, None)),
    )


async def _record(order, name):
    order.append(name)


@pytest.mark.asyncio
async def test_restricted_relay_signs_launch_reads_for_the_pinned_storage_td(
    pki, contexts, monkeypatch
):
    from chutes_guest_common.custody_contracts import CustodySignedDocumentV1, KeyThreshold
    from chutes_guest_common.custody_crypto import verify_document

    relay = _relay(pki)
    storage = _leaf("storage")
    _learn(relay, storage)
    monkeypatch.setattr(aiohttp, "TCPConnector", lambda **_kwargs: None)
    sessions = _PeerSessions()
    monkeypatch.setattr(aiohttp, "ClientSession", sessions)
    for extra in ({}, {"format": 4}):
        body = {
            "volume_id": "volume-a",
            "object_id": "object-a",
            "generation": "gen-1",
            "grant": "grant-token",
            **extra,
        }
        with pytest.raises(_Dialled):
            await relay._peer_request(
                _Request(
                    "POST",
                    f"/peer/{STORAGE}/storage/object/get",
                    json.dumps(body).encode(),
                )
            )
        sent = json.loads(sessions.requests[-1][2]["data"])
        assert {key: value for key, value in sent.items() if key != "requester"} == body
        block = sent["requester"]
        assert (
            set(block) == {"certificate", "request"}
            and block["certificate"] == pki.g.cert_pem.decode()
        )
        request = verify_document(
            CustodySignedDocumentV1.model_validate(block["request"]),
            {pki.g.spki: pki.g.key.public_key()},
            KeyThreshold(key_ids=[pki.g.spki], threshold=1),
            ed25519_only=False,
        )
        assert request == {
            "schema": "chutes.chutefs-launch-read-request",
            "version": 1,
            "server_id": STORAGE,
            "storage_cert_pubkey_hash": storage.spki,
            "volume_id": "volume-a",
            "object_id": "object-a",
            "generation": "gen-1",
            "grant_sha256": hashlib.sha256(b"grant-token").hexdigest(),
            "ts": request["ts"],
        }
        assert abs(request["ts"] - time.time()) < 5
    # A custody block's requester is completed with its certificate and request beside the capability.
    capability = _capability(pki.g.spki)
    custody = json.dumps(
        {
            "volume_id": "v",
            "object_id": "o",
            "generation": "1",
            "grant": "g",
            "requester": {"capability": capability},
        }
    ).encode()
    completed = json.loads(relay._object_get_body(custody, STORAGE, storage.spki))[
        "requester"
    ]
    assert set(completed) == {"capability", "certificate", "request"}
    # A format-5 body (a client-sealed CFS7 object), non-JSON, no grant, and every body of an
    # unrestricted placement: byte-identical.
    format_five = json.dumps({"grant": "g", "format": 5}, indent=1).encode()
    for raw in (format_five, b"\xffnot json", b'{"volume_id": "v"}', b"[1]"):
        assert relay._object_get_body(raw, STORAGE, storage.spki) == raw
    unrestricted = _relay(pki, restricted=False)
    raw = json.dumps({"grant": "g", "volume_id": "v"}).encode()
    assert unrestricted._object_get_body(raw, STORAGE, storage.spki) == raw


@pytest.mark.asyncio
async def test_relay_passes_the_configured_overlay_interface(
    pki, contexts, tmp_path, monkeypatch
):
    runner = _Runner()
    relay = _relay(pki, runner, wg_iface="tun9")
    assert relay.overlay_iface == "tun9"
    relay.subnet = "10.89.0.0/24"
    await relay._install_network_policy(sealed=False)
    relay.web_runner = SimpleNamespace(sites={"site"})
    relay.state = "initializing"
    await relay.observe()
    operation = {
        **relay.identity,
        "operation_id": "seal-1",
        "policy_sha256": relay.digest,
    }
    await relay.seal(operation)
    await relay.observe()
    documents = [json.dumps(table) for table in runner.tables.values()]
    installs = [call for call in runner.calls if call[:3] == ["nft", "-j", "-f"]]
    assert len(installs) == 2 and documents
    for document in documents:
        assert '"tun9"' in document and "wg0" not in document


def test_relay_storage_reach_is_the_enumerated_closed_world():
    """The relay's storage reach is a closed world.

    A new storage-reaching operation, learning source or dial fails here, so the set changes only
    on purpose.
    """
    tree = ast.parse(EGRESS_SOURCE.read_text(encoding="utf-8"))
    methods = {
        node.name: node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }

    def strings(node):
        return {
            item.value
            for item in ast.walk(node)
            if isinstance(item, ast.Constant) and isinstance(item.value, str)
        }

    handle = methods["_handle"]
    assert {"/mount-meta/", "/peer/"} <= strings(handle)
    dispatched = {
        node.func.attr
        for node in ast.walk(handle)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr.startswith("_")
    }
    assert {"_metadata_request", "_peer_request", "_api_allowed"} <= dispatched
    peer = methods["_peer_request"]
    operations = {
        "/storage/object/put",
        "/storage/object/get",
        "/storage/model/ensure",
        "/storage/model/file",
    }
    assert operations <= strings(peer)
    assert not {
        value
        for value in strings(peer)
        if value.startswith("/storage/")
        and value not in operations
        and not value.startswith("/storage/peers/cert/")
    }
    assert any(
        value.startswith("/storage/peers/cert/") for value in strings(peer)
    ) or "/storage/peers/cert/" in ast.unparse(peer)
    peer_source = ast.unparse(peer)
    assert peer_source.index("/storage/peers/cert/") < peer_source.index(
        "aiohttp.ClientSession"
    )
    learn = methods["_learn_peers"]
    assert strings(learn) >= {
        "/storage/peers/local",
        "/storage/peers/model",
        "/storage/peers/model-target",
        "/storage/default-volume/objects/placement",
        "/storage/default-volume/objects/locate",
    }
    # The five learned paths and, per private mount session, that session's objects/placement and
    # objects/locate.
    assert {value for value in strings(learn) if value.startswith("/storage/")} == {
        "/storage/peers/local",
        "/storage/peers/model",
        "/storage/peers/model-target",
        "/storage/default-volume/objects/placement",
        "/storage/default-volume/objects/locate",
        "/storage/mounts/",
    }
    assert {"/objects/placement", "/objects/locate"} <= strings(learn)
    allowed = methods["_api_allowed"]
    assert {value for value in strings(allowed) if value.startswith("/storage/")} == {
        "/storage/default-volume",
        "/storage/default-volume/session/exchange",
        "/storage/default-volume/session/refresh",
        "/storage/default-volume/grant",
        "/storage/model/capabilities",
        "/storage/peers/local",
        "/storage/peers/model",
        "/storage/peers/model-target",
        "/storage/mounts/",
        "/storage/default-volume/objects/",
        "/storage/peers/cert/[A-Za-z0-9_.-]{1,128}",
    }
    # Dials: the validator origin (self.base), a learned peer (_peer_request) and a mount session's
    # metadata endpoint (_metadata_request); no other method opens a session or a request.
    dialers = set()
    for name, node in methods.items():
        source = ast.unparse(node)
        if (
            "aiohttp.ClientSession(" in source
            or "self.http.request(" in source
            or "self.http.get(" in source
        ):
            dialers.add(name)
    assert dialers == {
        "start",
        "_handle",
        "_metadata_request",
        "_peer_request",
    }, dialers
    assert "self.base" in ast.unparse(handle) and "endpoint" in ast.unparse(
        methods["_metadata_request"]
    )
    assert os.path.basename(EGRESS_SOURCE) == "egress.py"
