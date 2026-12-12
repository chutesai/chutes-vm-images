"""The placement relay (``chutes_agent.egress.PlacementEgress``), the agent component that alone
talks to the Chutes validator and the storage guests for a placement. Kernel commands are replaced
by bounded fakes."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from chutes_agent.egress import PlacementEgress, policy_digest, validate_policy


def _relay():
    relay = object.__new__(PlacementEgress)
    relay.identity = {
        "server_id": "gcp-123", "enrollment_generation": 3,
        "config_id": "config-a", "placement_generation": 7,
    }
    relay.policy = {"version": "native-egress-v2", "allow_external_egress": False, "workload_class": "job"}
    relay.digest = policy_digest(relay.policy)
    relay.identity_digest = "a" * 64
    relay.table = "chutes_egress_aaaaaaaaa"
    relay.bridge = "podmanaaaaaaaaa"
    relay.state = "initializing"
    relay.seal_operation = None
    relay.job_id = "job-a"
    relay.peers = {}
    relay.container_leaf_cert = b"container-leaf"
    relay.overlay_iface = "wg0"
    relay.relayed_models = {}
    relay.endpoint_isolated = False
    relay.subnet = "10.89.0.0/24"
    return relay


def _operation(relay):
    return {**relay.identity, "operation_id": "seal-a", "policy_sha256": relay.digest}


@pytest.mark.parametrize("policy", [None, {}, {"version": "native-egress-v1", "allow_external_egress": 0}])
def test_policy_requires_an_explicit_supported_boolean(policy):
    with pytest.raises(RuntimeError):
        validate_policy(policy)


def test_relay_only_authorizes_its_placement_and_fixed_operations():
    relay = _relay()
    assert relay._api_allowed("GET", "/instances/nonce")
    assert relay._api_allowed("PUT", "/instances/launch_config/config-a/activate")
    assert relay._api_allowed("PUT", "/jobs/job-a/upload")
    assert relay._api_allowed("POST", "/storage/default-volume/objects/placement")
    for method, path in [
        ("POST", "/instances/nonce"), ("PUT", "/instances/nonce"),
        ("GET", "/instances/nonce/other"),
        ("PUT", "/instances/launch_config/config-b/activate"),
        ("PUT", "/jobs/job-b/upload"), ("CONNECT", "/storage/default-volume"),
        ("POST", "/servers/model-a/gcp-123/guest-ops-token"),
        ("POST", "/native-runtime/config-a/telemetry"),
        ("POST", "/native-runtime/config-a/logs"),
        ("GET", "/dns"), ("GET", "/https://example.com/secret"),
    ]:
        assert not relay._api_allowed(method, path)


def _leaf_pem():
    from datetime import datetime, timedelta, timezone

    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "chute-config-a")])
    now = datetime.now(timezone.utc)
    certificate = (
        x509.CertificateBuilder().subject_name(name).issuer_name(name)
        .public_key(key.public_key()).serial_number(1)
        .not_valid_before(now - timedelta(minutes=1)).not_valid_after(now + timedelta(days=1))
        .sign(key, hashes.SHA256())
    )
    return certificate.public_bytes(serialization.Encoding.PEM)


@pytest.mark.asyncio
async def test_bootstrap_nonce_reaches_own_claim_without_proxy_header_authority():
    relay = _relay()
    relay.base = "https://validator.example"
    relay.admission = asyncio.Semaphore(16)
    relay.mount_bootstrap = None
    # Every POST /tee 200 retains the claim facts. The relay acts as the
    # measured leaf G and the claim presents the container leaf W the agent issued beside it.
    relay.cert = _leaf_pem()
    relay.container_leaf_cert = _leaf_pem()
    claim = json.dumps(
        {
            "tls_cert": relay.container_leaf_cert.decode(),
            "native_process_incarnation": "process",
        }
    ).encode()
    calls = []

    async def chunks(_size):
        yield b"{}"

    async def claim_chunks(_size):
        yield claim

    class Response:
        status = 200
        headers = {"Content-Type": "application/json"}
        content = SimpleNamespace(iter_chunked=chunks)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

    def request(method, url, **kwargs):
        calls.append((method, url, kwargs))
        return Response()

    relay.http = SimpleNamespace(request=request)
    for method, path, headers in [
        ("GET", "/instances/nonce", {}),
        ("POST", "/instances/launch_config/config-a/tee", {
            "Authorization": "launch-token",
            "X-Chutes-Nonce": "instance-verification-challenge",
            "X-Chutes-Proxy-Token": "caller-forged",
            "X-Chutes-MTLS-Verify": "SUCCESS",
            "X-Forwarded-For": "caller.example",
            "Host": "caller.example",
        }),
    ]:
        incoming = SimpleNamespace(
            method=method, path=path, raw_path=path, query={}, headers=headers,
            content=SimpleNamespace(iter_chunked=claim_chunks if method == "POST" else chunks),
        )
        assert (await relay._handle(incoming)).status == 200

    assert [call[:2] for call in calls] == [
        ("GET", "https://validator.example/instances/nonce"),
        ("POST", "https://validator.example/instances/launch_config/config-a/tee"),
    ]
    assert calls[1][2]["headers"] == {
        "Authorization": "launch-token",
        "X-Chutes-Nonce": "instance-verification-challenge",
        "Accept-Encoding": "identity",
    }
    assert all(call[2]["allow_redirects"] is False for call in calls)


@pytest.mark.asyncio
async def test_wrong_placement_cannot_install_policy():
    relay = _relay()
    calls = []

    async def command(*args, **kwargs):
        calls.append((args, kwargs))

    relay._command = command
    wrong = {**_operation(relay), "placement_generation": 6}
    with pytest.raises(RuntimeError):
        await relay.seal(wrong)
    assert not calls
    assert relay.state == "initializing"


@pytest.mark.asyncio
async def test_failed_inspection_does_not_reopen_initialization_or_change_operation():
    relay = _relay()
    calls = []

    async def command(argv, **kwargs):
        calls.append((argv, kwargs))
        if "-j" in argv:
            return json.dumps({"nftables": []})
        return ""

    relay._command = command
    with pytest.raises(RuntimeError):
        await relay.seal(_operation(relay))
    assert relay.state == "sealing"
    document = json.loads(calls[0][1]["input_bytes"])
    chains = [command["add"]["chain"] for command in document["nftables"] if "chain" in command.get("add", {})]
    assert [(chain["hook"], chain["prio"]) for chain in chains] == [
        ("input", -190), ("forward", -190), ("output", -190), ("prerouting", -190)
    ]
    rules = [command["add"]["rule"] for command in document["nftables"] if "rule" in command.get("add", {})]
    # The relay's subnet pinned to its bridge: one drop per hook, the forward chain's first.
    pins = [rule for rule in rules if "payload" in rule["expr"][0]["match"]["left"]]
    assert [rule["chain"] for rule in pins] == ["forward", "output", "prerouting"]
    for pin in pins:
        assert pin["expr"][0]["match"]["right"] == {"prefix": {"addr": "10.89.0.0", "len": 24}}
        assert pin["expr"][-1] == {"drop": None}
    assert next(rule for rule in rules if rule["chain"] == "forward") is pins[0]
    rules = [rule for rule in rules if "payload" not in rule["expr"][0]["match"]["left"]]
    # Both legs of the bridge in the sealed restricted state.

    def leg(chain, key):
        return [
            rule
            for rule in rules
            if rule["chain"] == chain
            and rule["expr"][0]["match"]["left"]["meta"]["key"] == key
        ]

    input_leg, out_leg, in_leg = (
        leg("input", "iifname"),
        leg("forward", "iifname"),
        leg("forward", "oifname"),
    )
    assert len(input_leg) + len(out_leg) + len(in_leg) == len(rules) == 6
    for chain_rules in (input_leg, out_leg, in_leg):
        assert len(chain_rules) == 2 and chain_rules[-1]["expr"][-1] == {"drop": None}
        assert chain_rules[0]["expr"][-1] == {"accept": None}
    assert {
        "match": {"op": "==", "left": {"ct": {"key": "direction"}}, "right": "reply"}
    } in input_leg[0]["expr"]
    assert {
        "match": {"op": "==", "left": {"ct": {"key": "direction"}}, "right": "reply"}
    } in out_leg[0]["expr"]
    assert {
        "match": {"op": "==", "left": {"meta": {"key": "oifname"}}, "right": "wg0"}
    } in out_leg[0]["expr"]
    assert {
        "match": {"op": "==", "left": {"meta": {"key": "iifname"}}, "right": "wg0"}
    } in in_leg[0]["expr"]
    assert '"key": "state"' not in json.dumps(document)
    before = len(calls)
    with pytest.raises(RuntimeError):
        await relay.seal({**_operation(relay), "operation_id": "different-seal"})
    assert len(calls) == before


@pytest.mark.asyncio
async def test_close_requires_authoritative_container_absence():
    relay = _relay()
    with pytest.raises(RuntimeError):
        await relay.close(container_absent=False)
    assert relay.state == "initializing"


def test_peer_authority_only_comes_from_validator_discovery():
    relay = _relay()
    peer = {"server_id": "storage-a", "host": "10.0.0.2", "port": 8002,
            "cert_pubkey_hash": "b" * 64}
    relay._learn_peers("/storage/default-volume", {"peers": [peer]})
    assert not relay.peers
    relay._learn_peers("/storage/peers/local", {"peers": [peer]})
    assert relay.peers["storage-a"][1] == peer
    with pytest.raises(ValueError):
        relay._learn_peers("/storage/peers/local", {"peers": [{**peer, "host": "caller.example"}]})


# Relay half: a learned storage peer expires RELAY_PEER_TTL_SECONDS after it was
# learned (monotonic); expired entries are purged before the 256-entry admission cap.


class _Forwarded(Exception):
    """Raised by the stubbed cert refresh: the relay got past its peer check."""


def _peer(server_id="storage-a"):
    return {
        "server_id": server_id,
        "host": "10.0.0.2",
        "port": 8002,
        "cert_pubkey_hash": "b" * 64,
    }


def _peer_relay(monkeypatch, now):
    import chutes_agent.egress as egress_mod

    relay = _relay()
    relay.base = "https://validator.example"
    fetched = []

    class _CertFetch:
        def __init__(self, url):
            self.url = url

        async def __aenter__(self):
            fetched.append(self.url)
            raise _Forwarded

        async def __aexit__(self, *_args):
            return None

    relay.http = SimpleNamespace(get=lambda url, **_kwargs: _CertFetch(url))
    monkeypatch.setattr(egress_mod, "_monotonic", lambda: now[0])
    return relay, fetched


def _peer_get(server_id="storage-a"):
    return SimpleNamespace(
        method="POST",
        path=f"/peer/{server_id}/storage/object/get",
        query={},
        headers={},
    )


@pytest.mark.asyncio
async def test_relay_forgets_a_learned_peer_after_its_ttl(monkeypatch):
    from aiohttp import web
    from chutes_agent.egress import RELAY_PEER_TTL_SECONDS

    assert RELAY_PEER_TTL_SECONDS == 300
    now = [1000.0]
    relay, fetched = _peer_relay(monkeypatch, now)
    relay._learn_peers("/storage/peers/local", {"peers": [_peer()]})
    now[0] = 1299.0
    with pytest.raises(_Forwarded):
        await relay._peer_request(_peer_get())
    assert fetched == ["https://validator.example/storage/peers/cert/storage-a"]
    now[0] = 1301.0
    with pytest.raises(web.HTTPConflict):
        await relay._peer_request(_peer_get())
    assert "storage-a" not in relay.peers and len(fetched) == 1
    # A fresh, filtered discovery re-teaches the peer.
    relay._learn_peers("/storage/peers/local", {"peers": [_peer()]})
    with pytest.raises(_Forwarded):
        await relay._peer_request(_peer_get())
    assert len(fetched) == 2


def test_expired_peers_do_not_count_against_relay_admission(monkeypatch):
    from aiohttp import web

    now = [1000.0]
    relay, _fetched = _peer_relay(monkeypatch, now)
    peers = [_peer(f"storage-{index}") for index in range(256)]
    relay._learn_peers("/storage/peers/local", {"peers": peers})
    assert len(relay.peers) == 256
    now[0] = 1299.0
    with pytest.raises(web.HTTPServiceUnavailable):
        relay._learn_peers("/storage/peers/local", {"peers": [_peer("storage-new")]})
    now[0] = 1301.0
    relay._learn_peers("/storage/peers/local", {"peers": [_peer("storage-new")]})
    assert set(relay.peers) == {"storage-new"}
    assert relay.peers["storage-new"][0] == 1301.0


# The metadata relay injects the session's mount-only capability and pins
# exactly one certificate whose SPKI is the session pin.


def _metadata_certificate():
    from cryptography import x509
    from cryptography.hazmat.primitives import serialization

    from chutes_guest_common.custody_crypto import key_id

    pem = _leaf_pem().decode()
    certificate = x509.load_pem_x509_certificate(pem.encode())
    assert certificate.public_bytes(serialization.Encoding.PEM).decode() == pem
    return pem, key_id(certificate.public_key())


def _metadata_relay(monkeypatch):
    import uuid

    import chutes_agent.egress as egress_mod

    relay = _relay()
    relay.cert = relay.key = relay.issuer = b"leaf"
    calls, contexts = [], []

    def tls_context(cert, key, issuer, *, ca=None, peer_cert=None):
        contexts.append(peer_cert)
        return "pinned-context"

    monkeypatch.setattr(egress_mod, "_tls_context", tls_context)

    async def chunks(_size):
        yield b'{"ok":true}'

    class Upstream:
        status = 200
        headers = {"Content-Type": "application/json"}
        content = SimpleNamespace(iter_chunked=chunks)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

    def request(method, url, **kwargs):
        calls.append((method, url, kwargs))
        return Upstream()

    relay.http = SimpleNamespace(request=request)
    pem, spki = _metadata_certificate()
    authorized, unauthorized = str(uuid.uuid4()), str(uuid.uuid4())
    relay.mount_session_ids = {authorized, unauthorized}
    relay.mount_metadata_peers = {
        sid: ("https://10.0.0.9:8443", pem, spki) for sid in (authorized, unauthorized)
    }
    relay.mount_authorizations = {authorized: "capability-header-value"}
    return relay, calls, contexts, authorized, unauthorized, pem, spki


def _metadata_rpc(session_id, headers=None):
    async def chunks(_size):
        yield b'{"op":"getattr"}'

    return SimpleNamespace(
        method="POST",
        path=f"/mount-meta/{session_id}/rpc",
        query={},
        headers=headers or {},
        content=SimpleNamespace(iter_chunked=chunks),
    )


@pytest.mark.asyncio
async def test_metadata_header_is_injected_only_for_authorized_sessions(monkeypatch):
    from aiohttp import web

    relay, calls, contexts, authorized, unauthorized, pem, _spki = _metadata_relay(monkeypatch)
    with pytest.raises(web.HTTPForbidden):
        await relay._metadata_request(_metadata_rpc(unauthorized))
    assert calls == [] and contexts == []
    response = await relay._metadata_request(
        _metadata_rpc(
            authorized,
            {
                "Authorization": "Bearer session-token",
                "Content-Type": "application/json",
                # The helper can neither supply nor replace the authority's grant.
                "X-Chutes-Mount-Authorization": "forged",
            },
        )
    )
    assert response.status == 200
    [(method, url, kwargs)] = calls
    assert (method, url) == ("POST", "https://10.0.0.9:8443/meta/rpc")
    assert kwargs["headers"] == {
        "Authorization": "Bearer session-token",
        "Content-Type": "application/json",
        "X-Chutes-Mount-Session": authorized,
        "X-Chutes-Mount-Authorization": "capability-header-value",
    }
    assert kwargs["ssl"] == "pinned-context" and contexts == [pem]
    # After teardown clears the authorisations, no request reaches the metadata guest.
    relay.mount_authorizations.clear()
    with pytest.raises(web.HTTPForbidden):
        await relay._metadata_request(_metadata_rpc(authorized))
    assert len(calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("shape", ["two-certificates", "trailing-text", "other-spki"])
async def test_metadata_request_refuses_a_multi_certificate_pin(monkeypatch, shape):
    """The pin entry must be exactly one certificate whose SPKI is the
    session pin; anything else is 403 before any upstream call."""
    from aiohttp import web

    relay, calls, contexts, authorized, _unauthorized, pem, spki = _metadata_relay(monkeypatch)
    other, other_spki = _metadata_certificate()
    endpoint = "https://10.0.0.9:8443"
    relay.mount_metadata_peers[authorized] = {
        "two-certificates": (endpoint, pem + other, spki),
        "trailing-text": (endpoint, pem + "trailing\n", spki),
        "other-spki": (endpoint, other, spki),
    }[shape]
    assert other_spki != spki
    with pytest.raises(web.HTTPForbidden):
        await relay._metadata_request(_metadata_rpc(authorized))
    assert calls == [] and contexts == []


def test_single_certificate_returns_the_reencoded_pem_and_its_spki():
    from chutes_agent.egress import single_certificate

    pem, spki = _metadata_certificate()
    assert single_certificate(pem) == (pem, spki)
    noisy = "\n  " + pem.replace("\n", "\r\n") + "\n\n"
    assert single_certificate(noisy) == (pem, spki)
    other, _ = _metadata_certificate()
    for bad in (pem + other, pem + "x", "x" + pem, pem.replace("CERTIFICATE", "PUBLIC KEY"), "", None, pem.encode()):
        with pytest.raises(ValueError):
            single_certificate(bad)


# The relay completes a custody read's requester block for the storage guest it pins (exactly
# one certificate whose SPKI is the learned pin) and forwards every other body byte-identically.


class _Dialled(Exception):
    """Raised by the fake peer session once the relay has handed it a request."""


def _identity(name):
    from datetime import datetime, timedelta, timezone

    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    from chutes_guest_common.custody_crypto import key_id

    key = ec.generate_private_key(ec.SECP256R1())
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, name)])
    now = datetime.now(timezone.utc)
    certificate = (
        x509.CertificateBuilder().subject_name(subject).issuer_name(subject)
        .public_key(key.public_key()).serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=1)).not_valid_after(now + timedelta(days=1))
        .sign(key, hashes.SHA256())
    )
    return SimpleNamespace(
        key=key,
        pem=certificate.public_bytes(serialization.Encoding.PEM).decode(),
        key_pem=key.private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
        ),
        spki=key_id(key),
    )


def _storage_relay(monkeypatch, *, attested_cert, cert_pubkey_hash, leaf=None, server_id="storage-a"):
    """The real ``_peer_request`` with the validator's certificate document and the peer
    session replaced by recorders; the learned peer names ``cert_pubkey_hash``."""
    import chutes_agent.egress as egress_mod

    leaf = leaf or _identity("chute-config-a")
    relay = _relay()
    relay.base = "https://validator.example"
    relay.cert, relay.key, relay.issuer = leaf.pem.encode(), leaf.key_pem, b""
    record = SimpleNamespace(contexts=[], sessions=[], requests=[], leaf=leaf)
    relay._learn_peers("/storage/peers/local", {"peers": [
        {"server_id": server_id, "host": "10.0.0.2", "port": 8002, "cert_pubkey_hash": cert_pubkey_hash}]})
    document = json.dumps(
        {"server_id": server_id, "attested_cert": attested_cert, "cert_pubkey_hash": cert_pubkey_hash}
    ).encode()

    async def document_chunks(_size):
        yield document

    class CertAnswer:
        status = 200
        content = SimpleNamespace(iter_chunked=document_chunks)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

    relay.http = SimpleNamespace(get=lambda _url, **_kwargs: CertAnswer())

    def tls_context(cert, key, issuer, *, ca=None, peer_cert=None):
        record.contexts.append(peer_cert)
        return "pinned-context"

    class Upstream:
        async def __aenter__(self):
            raise _Dialled

        async def __aexit__(self, *_args):
            return None

    class Session:
        def __init__(self, connector=None, **_kwargs):
            record.sessions.append(connector)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        def request(self, method, target, **kwargs):
            record.requests.append((method, target, kwargs))
            return Upstream()

    monkeypatch.setattr(egress_mod, "_tls_context", tls_context)
    monkeypatch.setattr(egress_mod.aiohttp, "TCPConnector", lambda **kwargs: kwargs)
    monkeypatch.setattr(egress_mod.aiohttp, "ClientSession", Session)
    return relay, record


def _peer_post(body, path="/peer/storage-a/storage/object/get"):
    async def chunks(_size):
        yield body

    return SimpleNamespace(
        method="POST", path=path, query={}, headers={"Content-Type": "application/json"},
        content=SimpleNamespace(iter_chunked=chunks),
    )


def _custody_body(requester):
    return {
        "volume_id": "volume-a", "object_id": "object-a", "generation": "generation-a",
        "grant": "grant-token", "salt": "salt", "key_epoch": 1, "policy_id": "a" * 64,
        "requester": requester,
    }


def _signed_capability(leaf_spki):
    import time
    import uuid

    from cryptography.hazmat.primitives.asymmetric import ed25519

    from chutes_guest_common.custody_crypto import sign_document

    now = int(time.time())
    return sign_document({
        "schema": "chutes.custody-requester-capability", "version": 1,
        "capability_id": str(uuid.uuid4()), "policy_id": "a" * 64, "policy_generation": 1,
        "custody_epoch": 1, "recipient_kind": "workload_agent", "requester_spki_sha256": leaf_spki,
        "operations": ["object_get"], "read_subjects": ["volume-a"], "mounts": [],
        "claims_sha256": "c" * 64, "commitment_sha256": "d" * 64,
        "issued_at": now, "expires_at": now + 3600,
    }, ed25519.Ed25519PrivateKey.generate()).model_dump(mode="json")


@pytest.mark.asyncio
async def test_relay_signs_the_storage_target_it_pins(monkeypatch):
    """The SDK's {capability} block reaches the peer completed with the relay's
    leaf and a leaf-signed request naming the path's server id and the SPKI computed from the
    one certificate the context pins; the other body fields are unchanged."""
    import hashlib
    import time

    from cryptography import x509
    from cryptography.hazmat.primitives import serialization

    from chutes_guest_common.custody_contracts import CustodySignedDocumentV1, KeyThreshold
    from chutes_guest_common.custody_crypto import unsigned_document, verify_document

    storage = _identity("storage-c")
    noisy = "\n " + storage.pem.replace("\n", "\r\n") + "\n\n"
    relay, record = _storage_relay(monkeypatch, attested_cert=noisy, cert_pubkey_hash=storage.spki)
    capability = _signed_capability(record.leaf.spki)
    body = _custody_body({"capability": capability})
    with pytest.raises(_Dialled):
        await relay._peer_request(_peer_post(json.dumps(body).encode()))
    # The context trusts only the re-encoded single certificate, never the raw text.
    assert record.contexts == [storage.pem]
    [(method, target, kwargs)] = record.requests
    assert (method, target) == ("POST", "https://10.0.0.2:8002/storage/object/get")
    sent = json.loads(kwargs["data"])
    assert {key: value for key, value in sent.items() if key != "requester"} == {
        key: value for key, value in body.items() if key != "requester"}
    block = sent["requester"]
    assert set(block) == {"capability", "certificate", "request"}
    assert block["capability"] == capability and block["certificate"] == record.leaf.pem
    request = verify_document(
        CustodySignedDocumentV1.model_validate(block["request"]),
        {record.leaf.spki: record.leaf.key.public_key()},
        KeyThreshold(key_ids=[record.leaf.spki], threshold=1),
        ed25519_only=False,
    )
    pinned_spki = hashlib.sha256(
        x509.load_pem_x509_certificate(record.contexts[0].encode()).public_key().public_bytes(
            serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo
        )
    ).hexdigest()
    assert request == {
        "schema": "chutes.chutefs-requester-request", "version": 1,
        "server_id": "storage-a", "storage_cert_pubkey_hash": pinned_spki,
        "volume_id": "volume-a", "object_id": "object-a", "generation": "generation-a",
        "grant_sha256": hashlib.sha256(b"grant-token").hexdigest(),
        "capability_id": unsigned_document(CustodySignedDocumentV1.model_validate(capability))["capability_id"],
        "ts": request["ts"],
    }
    assert abs(request["ts"] - time.time()) < 5


@pytest.mark.asyncio
@pytest.mark.parametrize("requester", [
    "presigned", {"capability": "x", "request": "y"}, {"certificate": "c"}, {}, "block", ["capability"],
])
async def test_relay_refuses_a_presigned_requester_block(monkeypatch, requester):
    """A block carrying anything besides the capability is refused before dialling."""
    from aiohttp import web

    storage = _identity("storage-c")
    relay, record = _storage_relay(monkeypatch, attested_cert=storage.pem, cert_pubkey_hash=storage.spki)
    if requester == "presigned":
        requester = {"capability": _signed_capability(record.leaf.spki), "certificate": record.leaf.pem,
                     "request": {"document": "e30", "document_sha256": "0" * 64, "signatures": []}}
    with pytest.raises(web.HTTPForbidden):
        await relay._peer_request(_peer_post(json.dumps(_custody_body(requester)).encode()))
    assert record.sessions == [] and record.requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/peer/storage-a/storage/object/get", "/peer/storage-a/storage/object/put"])
@pytest.mark.parametrize("shape", ["two-certificates", "key-block", "trailing-text", "other-spki"])
async def test_relay_refuses_a_multi_certificate_storage_pin(monkeypatch, shape, path):
    """The certificate document for S carries PEM(C) plus anything else (its
    cert_pubkey_hash = SPKI(C), so the identity check passes), or one certificate whose SPKI
    differs from the learned pin: 403 before dialling and nothing signed."""
    from aiohttp import web

    import chutes_guest_common.custody_crypto as custody_crypto

    genuine, attacker = _identity("storage-c"), _identity("attacker-a")
    attested = {
        "two-certificates": genuine.pem + attacker.pem,
        "key-block": genuine.pem + attacker.key_pem.decode(),
        "trailing-text": genuine.pem + "trailing\n",
        "other-spki": attacker.pem,
    }[shape]
    relay, record = _storage_relay(monkeypatch, attested_cert=attested, cert_pubkey_hash=genuine.spki)
    body = json.dumps(_custody_body({"capability": _signed_capability(record.leaf.spki)})).encode()
    signed = []
    monkeypatch.setattr(custody_crypto, "sign_document", lambda *args, **kwargs: signed.append(args))
    with pytest.raises(web.HTTPForbidden):
        await relay._peer_request(_peer_post(body, path))
    assert record.sessions == [] and record.requests == [] and record.contexts == []
    assert signed == []


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [
    # A format-5 read body (a client-sealed CFS7 object of a private mount): no requester key,
    # with its own byte layout.
    json.dumps({"volume_id": "volume-a", "object_id": "object-a", "generation": "generation-a",
                "grant": "grant-token", "salt": "salt", "format": 5}, indent=1).encode(),
    b'[{"requester": {"capability": {}}}]',
    b'"requester"',
    b"\xff\xfenot json at all",
    b"",
])
async def test_relay_forwards_bodies_without_requester_byte_identically(monkeypatch, body):
    """No requester key, a non-object JSON value or non-JSON bytes are
    forwarded exactly as received."""
    storage = _identity("storage-c")
    relay, record = _storage_relay(monkeypatch, attested_cert=storage.pem, cert_pubkey_hash=storage.spki)
    with pytest.raises(_Dialled):
        await relay._peer_request(_peer_post(body))
    [(_method, _target, kwargs)] = record.requests
    assert kwargs["data"] == body


async def _handshake(server, client_context):
    """Complete (or fail) one TLS handshake against a loopback server presenting ``server``."""
    import ssl
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as directory:
        cert, key = Path(directory) / "cert.pem", Path(directory) / "key.pem"
        cert.write_text(server.pem)
        key.write_bytes(server.key_pem)
        server_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        server_context.load_cert_chain(cert, key)

    async def handle(reader, writer):
        try:
            await reader.read(1)
        except (ConnectionError, OSError):
            pass
        writer.close()

    listener = await asyncio.start_server(handle, "127.0.0.1", 0, ssl=server_context)
    port = listener.sockets[0].getsockname()[1]
    try:
        _reader, writer = await asyncio.wait_for(
            asyncio.open_connection("127.0.0.1", port, ssl=client_context, server_hostname="storage"), 10)
        writer.close()
        try:
            await writer.wait_closed()
        except (ConnectionError, OSError):
            pass
    finally:
        listener.close()
        await listener.wait_closed()


@pytest.mark.asyncio
async def test_single_certificate_context_refuses_the_attacker_on_loopback(monkeypatch):
    """The context built from the single parsed certificate C refuses a server
    presenting A and completes with C; a context built from the raw C + A text completes with A
    (the discriminating vector)."""
    import os
    import ssl
    import tempfile

    from chutes_agent.egress import _tls_context, single_certificate

    if not hasattr(os, "memfd_create"):
        # Some portable Python builds omit memfd_create; substitute only the anonymous
        # descriptor (OpenSSL still loads the real credentials).
        def create(_name, _flags):
            with tempfile.TemporaryFile() as handle:
                return os.dup(handle.fileno())

        monkeypatch.setattr(os, "memfd_create", create, raising=False)
        monkeypatch.setattr(os, "MFD_CLOEXEC", 0, raising=False)

    genuine, attacker, leaf = _identity("storage-c"), _identity("attacker-a"), _identity("leaf")
    pinned, _ = single_certificate(genuine.pem)
    context = _tls_context(leaf.pem.encode(), leaf.key_pem, b"", peer_cert=pinned)
    with pytest.raises(ssl.SSLCertVerificationError):
        await _handshake(attacker, context)
    await _handshake(genuine, _tls_context(leaf.pem.encode(), leaf.key_pem, b"", peer_cert=pinned))
    raw = _tls_context(leaf.pem.encode(), leaf.key_pem, b"", peer_cert=genuine.pem + attacker.pem)
    await _handshake(attacker, raw)
