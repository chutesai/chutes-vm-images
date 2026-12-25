"""The GPU owner-evidence producer's owner-token gate and its document.

Only the current placement owner's provisioning token (verified with chutes-provision's own
primitives, ``consume=False``) reaches the collector, and every refusal happens before a collection
slot, an NVML call or an identifier is spent. Tokens are minted in-test from an ephemeral key.
"""

import ast
import asyncio
import datetime
import hashlib
import inspect
import json
import time
from pathlib import Path

import gpu_cc_state_fakes
import jwt
import pytest
from chutes_agent import gpu_workload_claims, owner_evidence
from chutes_agent import registration as registration_module
from chutes_agent.owner_evidence import (
    OWNER_TOKEN_REFUSED,
    OwnerEvidenceUnauthorized,
    require_owner_token,
)
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID
from loguru import logger
from chutes_guest_common.wg_peer_state import PeerState

import chutes_guest_services.providers.base as providers_base

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests/fixtures"
MODULE = ROOT / "src/chutes-agent/chutes_agent/owner_evidence.py"
CONFIG_ID = "config-owner-1"
NONCE = "a" * 64


def _pem_private(key) -> bytes:
    return key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )


def _pem_public(key) -> bytes:
    return key.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
    )


def _self_signed(path: Path) -> str:
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "td-listener")])
    now = datetime.datetime.now(datetime.timezone.utc)
    certificate = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=1))
        .sign(key, hashes.SHA256())
    )
    path.write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
    spki = certificate.public_key().public_bytes(
        serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo
    )
    return hashlib.sha256(spki).hexdigest()


class Owner:
    """The stamped guest: claims, peer map, listener certificate, validator key and the seams."""

    def __init__(self, tmp_path: Path, monkeypatch, mode: str = "none"):
        self.monkeypatch = monkeypatch
        self.validator = ec.generate_private_key(ec.SECP256R1())
        self.stranger = ec.generate_private_key(ec.SECP256R1())
        self.pubkey_path = tmp_path / "validator.pub"
        self.pubkey_path.write_bytes(_pem_public(self.validator))
        self.cert_path = tmp_path / "server.crt"
        self.spki = _self_signed(self.cert_path)
        claims = json.loads(
            (FIXTURES / "gpu_workload_launch_claims_v1.json").read_text(
                encoding="ascii"
            )
        )["claims"]
        if mode == "protected-pcie":
            claims["expected_guest_nvswitch_slots"] = [
                f"0000:c{index}:00.0" for index in range(1, 5)
            ]
        self.claims = claims
        self.binding = {
            "server_id": claims["server_id"],
            "config_id": CONFIG_ID,
            "lease_id": claims["lease_id"],
            "lease_generation": claims["lease_generation"],
            "host_boot_generation": claims["host_boot_generation"],
            "process_incarnation": claims["process_incarnation"],
            "cert_spki_sha256": self.spki,
        }
        self.placed_at = int(time.time()) - 100
        self.peers = tmp_path / "wg" / "peers.json"
        self.stamp()
        self.calls: list = []
        owner = self

        class RecordingPeerState(PeerState):
            def lock(self):
                owner.calls.append("peer.lock")
                return super().lock()

            def load(self):
                owner.calls.append("peer.load")
                return super().load()

        def read_claims():
            owner.calls.append("read_claims")
            return dict(owner.claims)

        def inventory():
            owner.calls.append("inventory")
            return [(slot, uuid) for slot, uuid in owner.view()]

        async def gpu_evidence(server_id, gpu_nonce, gpu_uuids):
            owner.calls.append(("evidence", "gpu-only", gpu_nonce))
            return [{"certificate": uuid} for uuid in gpu_uuids]

        async def fabric_evidence(server_id, gpu_nonce, gpu_uuids, nvswitch_count):
            owner.calls.append(("evidence", "fabric", gpu_nonce, nvswitch_count))
            return (
                [{"certificate": uuid} for uuid in gpu_uuids],
                [{"evidence": f"switch-{index}"} for index in range(nvswitch_count)],
            )

        monkeypatch.setattr(owner_evidence, "PEER_STATE", str(self.peers))
        monkeypatch.setattr(owner_evidence, "PeerState", RecordingPeerState)
        monkeypatch.setattr(owner_evidence, "CERT_PATH", str(self.cert_path))
        monkeypatch.setattr(
            owner_evidence, "PROVISION_PUBLIC_KEY_PATH", str(self.pubkey_path)
        )
        monkeypatch.setattr(owner_evidence, "_read_claims", read_claims)
        monkeypatch.setattr(owner_evidence, "_LIMIT", asyncio.Semaphore(2))
        monkeypatch.setattr(registration_module, "_actual_gpu_inventory", inventory)
        monkeypatch.setattr(registration_module, "_gpu_evidence", gpu_evidence)
        monkeypatch.setattr(
            registration_module, "_gpu_fabric_evidence", fabric_evidence
        )
        monkeypatch.setattr(
            gpu_workload_claims,
            "expected_guest_device_view",
            lambda claims: [
                {"guest_pci_slot": slot, "gpu_uuid": uuid} for slot, uuid in self.view()
            ],
        )
        monkeypatch.setattr(
            providers_base, "compute_cert_pubkey_hash", lambda _path: self.spki
        )
        gpu_cc_state_fakes.install(monkeypatch, mode=mode)

    def view(self):
        return list(
            zip(
                self.claims["expected_guest_pci_slots"],
                self.claims["gpu_uuids"],
                strict=True,
            )
        )

    def stamp(self, **changes):
        state = {
            "version": 2,
            "placed_at": self.placed_at,
            "placed_config_id": CONFIG_ID,
            "placed_generation": 1,
            "placed_enrollment_generation": None,
            "placement_binding": dict(self.binding),
            "ssh_enabled": False,
            "interface_ready": True,
            "peers": {},
        }
        state.update(changes)
        PeerState(self.peers).save(state)

    def mint(self, *, key=None, drop=(), **overrides) -> str:
        now = int(time.time())
        claims = {
            "iss": "chutes",
            "iat": now,
            "exp": now + 1800,
            "purpose": "provision",
            "scope": "workload_owner",
            "server_id": self.claims["server_id"],
            "jti": "jti-owner-1",
            "config_id": CONFIG_ID,
            "placement_generation": 1,
            "placement_binding": dict(self.binding),
        }
        claims.update(overrides)
        for name in drop:
            claims.pop(name)
        return jwt.encode(
            claims, _pem_private(key or self.validator), algorithm="ES256"
        )

    def header(self, **overrides) -> str:
        return "Bearer " + self.mint(**overrides)

    async def request(self, authorization, nonce=NONCE):
        return await owner_evidence.owner_evidence(nonce, authorization=authorization)


@pytest.fixture
def owner(tmp_path, monkeypatch):
    return Owner(tmp_path, monkeypatch)


def _collection_calls(owner):
    return [
        call
        for call in owner.calls
        if call in ("peer.lock", "peer.load", "inventory")
        or (isinstance(call, tuple) and call[0] == "evidence")
    ]


# --- The header and the signature, before any lock, slot or NVML call ------------------------


@pytest.mark.asyncio
async def test_tokenless_owner_evidence_is_refused_before_any_read(owner):
    with pytest.raises(OwnerEvidenceUnauthorized):
        await owner.request("")
    assert owner.calls == []
    assert owner_evidence._LIMIT._value == 2
    # The header is checked before the nonce: a tokenless malformed request is a refusal.
    with pytest.raises(OwnerEvidenceUnauthorized):
        await owner.request("", nonce="not-hex")
    assert owner.calls == []


@pytest.mark.asyncio
async def test_forged_well_formed_bearer_is_refused_before_any_lock_or_slot(owner):
    with pytest.raises(OwnerEvidenceUnauthorized):
        await owner.request("Bearer " + owner.mint(key=owner.stranger))
    assert owner.calls == ["read_claims"]
    assert _collection_calls(owner) == []
    assert owner_evidence._LIMIT._value == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("broken", ["claims", "key-unreadable", "key-garbage"])
async def test_a_broken_claims_file_or_key_is_no_verdict_never_a_nonce_error(
    owner, monkeypatch, broken
):
    if broken == "claims":

        def corrupt():
            raise ValueError("verified GPU claims are not canonical")

        monkeypatch.setattr(owner_evidence, "_read_claims", corrupt)
    elif broken == "key-unreadable":
        owner.pubkey_path.unlink()
    else:
        owner.pubkey_path.write_bytes(b"-----BEGIN PUBLIC KEY-----\ngarbage\n")

    with pytest.raises(RuntimeError, match="GPU owner authority is unavailable"):
        await owner.request(owner.header())
    assert _collection_calls(owner) == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "header",
    [
        pytest.param("Basic dXNlcjpwYXNz", id="basic"),
        pytest.param("Bearer", id="bearer-alone"),
        pytest.param("Bearer ", id="bearer-empty"),
        pytest.param("Bearer a.b", id="two-segments"),
        pytest.param("Bearer  a.b.c", id="two-spaces"),
        pytest.param("lower", id="bearer-lowercase"),
        pytest.param("long", id="8193-bytes"),
        pytest.param("crlf", id="embedded-crlf"),
        pytest.param(None, id="not-a-string"),
    ],
)
async def test_non_bearer_and_malformed_headers_are_refused(owner, header):
    token = owner.mint()
    header = {
        "lower": "bearer " + token,
        "long": "Bearer " + "a" * 4096 + "." + "b" * 4094 + "." + "c",
        "crlf": "Bearer " + token + "\r\nX-Other: 1",
    }.get(header, header)
    with pytest.raises(OwnerEvidenceUnauthorized):
        await owner.request(header)
    assert owner.calls == []


# --- The provisioning primitives and the placement fence -------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "variant",
    [
        "another-signing-key",
        "expired-past-leeway",
        "other-server",
        "purpose-launch",
        "scope-guest-ops",
        "no-binding",
        "ssh-overlay",
    ],
)
async def test_foreign_key_expired_and_wrong_claims_are_refused(owner, variant):
    now = int(time.time())
    token = {
        "another-signing-key": lambda: owner.mint(key=owner.stranger),
        "expired-past-leeway": lambda: owner.mint(iat=now - 4000, exp=now - 61),
        "other-server": lambda: owner.mint(server_id="gpu-someone-else"),
        "purpose-launch": lambda: owner.mint(purpose="launch"),
        "scope-guest-ops": lambda: owner.mint(
            scope="guest_ops",
            ops_id="ops-1",
            cert_spki_sha256=owner.spki,
            enrollment_generation=1,
            drop=("config_id", "placement_binding"),
        ),
        "no-binding": lambda: owner.mint(drop=("placement_binding",)),
        # A token with the ``overlay: "ssh"`` claim (an SSH-only peer, which reaches only the job
        # sshd) is admitted on /provision/status and /wg/peer only.
        "ssh-overlay": lambda: owner.mint(overlay="ssh"),
    }[variant]()

    with pytest.raises(OwnerEvidenceUnauthorized):
        await owner.request("Bearer " + token)
    assert [call for call in owner.calls if isinstance(call, tuple)] == []
    assert "inventory" not in owner.calls


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "variant",
    [
        "config-id",
        "lease-generation",
        "process-incarnation",
        "cert-spki",
        "placement-generation",
        "predates-placement",
        "listener-certificate",
        "interface-not-ready",
    ],
)
async def test_token_for_another_placement_is_refused(owner, tmp_path, variant):
    binding = dict(owner.binding)
    token_overrides = {}
    if variant == "config-id":
        binding["config_id"] = "config-other"
        token_overrides = {"config_id": "config-other", "placement_binding": binding}
    elif variant == "lease-generation":
        binding["lease_generation"] = 2
        token_overrides = {"placement_binding": binding}
    elif variant == "process-incarnation":
        binding["process_incarnation"] = "0" * 32
        token_overrides = {"placement_binding": binding}
    elif variant == "cert-spki":
        binding["cert_spki_sha256"] = "f" * 64
        token_overrides = {"placement_binding": binding}
    elif variant == "placement-generation":
        token_overrides = {"placement_generation": 2}
    elif variant == "predates-placement":
        token_overrides = {"iat": owner.placed_at - 61}
    elif variant == "listener-certificate":
        # The stamped binding and the token agree, but the listener serves another key.
        _self_signed(owner.cert_path)
    else:
        owner.stamp(interface_ready=False)

    with pytest.raises(OwnerEvidenceUnauthorized):
        await owner.request(owner.header(**token_overrides))
    assert "inventory" not in owner.calls
    assert [call for call in owner.calls if isinstance(call, tuple)] == []
    assert owner_evidence._LIMIT._value == 2


# --- The owner's token returns the document; the gate never consumes it ----------------------


@pytest.mark.asyncio
async def test_owner_token_returns_the_document_with_its_own_binding(owner):
    header = owner.header()
    first = await owner.request(header)
    second = await owner.request(header)

    for document in (first, second):
        assert document["schema"] == "chutes.gpu-owner-evidence.v1"
        assert document["placement_binding"] == owner.binding
        assert document["nonce"] == NONCE
        assert set(document) == {
            "schema",
            "nonce",
            "gpu_nonce",
            "placement_binding",
            "gpu",
            "gpu_uuids",
            "evidence",
            "nvswitch_evidence",
        }
    assert owner_evidence._LIMIT._value == 2


@pytest.mark.asyncio
async def test_gate_never_consumes_the_jti(owner, monkeypatch):
    from chutes_provision import token as token_module

    seen = []
    real = token_module.verify_provision_token

    def spy(token, pem, server_id, consume=True, **kwargs):
        seen.append((pem, server_id, consume, kwargs))
        return real(token, pem, server_id, consume=consume, **kwargs)

    monkeypatch.setattr(token_module, "verify_provision_token", spy)
    await owner.request(owner.header())

    assert seen == [
        (
            owner.pubkey_path.read_text(encoding="ascii"),
            owner.claims["server_id"],
            False,
            {},
        )
    ]


# --- A placement change and the collection slots --------------------------------------------


@pytest.mark.asyncio
async def test_placement_change_during_the_request_is_refused(owner, monkeypatch):
    other = {**owner.binding, "lease_generation": 2}
    real_binding = owner_evidence._binding
    reads = []

    def changed_before(*_args):
        reads.append("binding")
        return other

    monkeypatch.setattr(owner_evidence, "_binding", changed_before)
    with pytest.raises(OwnerEvidenceUnauthorized):
        await owner.request(owner.header())
    assert reads == ["binding"] and "inventory" not in owner.calls

    answers = iter([owner.binding, other])
    monkeypatch.setattr(owner_evidence, "_binding", lambda: next(answers))
    with pytest.raises(RuntimeError, match="changed while collecting"):
        await owner.request(owner.header())
    monkeypatch.setattr(owner_evidence, "_binding", real_binding)


@pytest.mark.asyncio
async def test_unauthenticated_requests_cannot_hold_collection_slots(owner):
    limit = owner_evidence._LIMIT
    await limit.acquire()
    await limit.acquire()
    try:
        with pytest.raises(OwnerEvidenceUnauthorized):
            await owner.request("")
        with pytest.raises(OwnerEvidenceUnauthorized):
            await owner.request("Bearer " + owner.mint(key=owner.stranger))
        with pytest.raises(RuntimeError, match="capacity is busy"):
            await owner.request(owner.header())
    finally:
        limit.release()
        limit.release()


# --- No refusal discloses an identifier; nothing is logged -----------------------------------


@pytest.mark.asyncio
async def test_refusals_disclose_no_identifier_and_log_nothing(owner, monkeypatch):
    captured: list[str] = []
    sink = logger.add(lambda message: captured.append(str(message)), level="TRACE")
    token = owner.mint()
    refusals = []
    try:
        for header in (
            "",
            "Basic x",
            "Bearer " + owner.mint(key=owner.stranger),
            "Bearer " + owner.mint(server_id="gpu-someone-else"),
            "Bearer " + owner.mint(placement_generation=2),
        ):
            try:
                await owner.request(header)
            except OwnerEvidenceUnauthorized as exc:
                refusals.append(exc)
        monkeypatch.setattr(
            owner_evidence,
            "_binding",
            lambda: {**owner.binding, "process_incarnation": "0" * 32},
        )
        try:
            await owner.request("Bearer " + token)
        except OwnerEvidenceUnauthorized as exc:
            refusals.append(exc)
    finally:
        logger.remove(sink)

    assert len(refusals) == 6
    secrets = [
        token,
        CONFIG_ID,
        owner.claims["lease_id"],
        owner.claims["server_id"],
        owner.claims["process_incarnation"],
        owner.spki,
    ]
    for refusal in refusals:
        assert str(refusal) == OWNER_TOKEN_REFUSED
        assert refusal.args == (OWNER_TOKEN_REFUSED,)
        for secret in secrets:
            assert secret not in str(refusal) and secret not in repr(refusal.args)
    assert not any(secret in line for line in captured for secret in secrets)


@pytest.mark.asyncio
async def test_a_successful_gated_request_logs_nothing(owner):
    captured: list[str] = []
    sink = logger.add(lambda message: captured.append(str(message)), level="TRACE")
    try:
        await owner.request(owner.header())
    finally:
        logger.remove(sink)
    assert captured == []


def test_the_refusal_is_not_a_value_runtime_or_os_error():
    assert issubclass(OwnerEvidenceUnauthorized, Exception)
    for family in (ValueError, RuntimeError, OSError):
        assert not issubclass(OwnerEvidenceUnauthorized, family)


# --- One verifier, the provision primitives, the gate's binding reaches _collect -------------


def test_gate_reuses_the_provision_primitives():
    tree = ast.parse(MODULE.read_text(encoding="utf-8"))
    imported = {
        (node.module, alias.name)
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    }
    for name in ("_LEEWAY_SECONDS", "TokenError", "verify_provision_token"):
        assert ("chutes_provision.token", name) in imported
    for name in ("placement_rejection", "valid_placement_binding"):
        assert ("chutes_guest_common.wg_peer_state", name) in imported
    module_level = {
        alias.name
        for node in tree.body
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in node.names
    }
    assert not any("chutes_provision" in name for name in module_level)
    assert not any(
        isinstance(node, ast.ImportFrom) and node.module == "chutes_provision.token"
        for node in tree.body
    )
    assert "jwt" not in {
        node.value.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
    }

    functions = {
        node.name: node for node in tree.body if isinstance(node, ast.AsyncFunctionDef)
    }
    functions.update(
        {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    )
    entry = functions["owner_evidence"]
    assert "authorization" in [arg.arg for arg in entry.args.kwonlyargs]
    defaults = dict(
        zip(
            [arg.arg for arg in entry.args.kwonlyargs],
            entry.args.kw_defaults,
            strict=True,
        )
    )
    assert defaults["authorization"] is None  # no default: a caller must pass it
    gate_names = {
        target.id
        for node in ast.walk(entry)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(call, ast.Name) and call.id == "require_owner_token"
            for call in ast.walk(node.value)
        )
        for target in node.targets
        if isinstance(target, ast.Name)
    }
    collects = [
        node
        for node in ast.walk(entry)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_collect"
    ]
    assert len(collects) == 1
    (binding,) = [kw for kw in collects[0].keywords if kw.arg == "token_binding"]
    assert isinstance(binding.value, ast.Name) and binding.value.id in gate_names
    for name in ("require_owner_token", "_cert_spki_sha256"):
        names = {
            node.id if isinstance(node, ast.Name) else node.attr
            for node in ast.walk(functions[name])
            if isinstance(node, (ast.Name, ast.Attribute))
        }
        assert "subprocess" not in names and "compute_cert_pubkey_hash" not in names


# --- The statement producer's call shape needs no owner token -------------------------------


@pytest.mark.asyncio
async def test_statement_producer_call_shape_needs_no_owner_token(owner):
    document = await owner_evidence._collect("c" * 64)
    assert document["placement_binding"] == owner.binding

    signature = inspect.signature(owner_evidence._collect)
    parameters = list(signature.parameters.values())
    assert parameters[0].name == "nonce"
    assert parameters[0].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    for parameter in parameters[1:]:
        assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
        assert parameter.default is not inspect.Parameter.empty

    producer = ast.parse(
        (ROOT / "src/chutes-agent/chutes_agent/runtime_statement.py").read_text(
            encoding="utf-8"
        )
    )
    local_names = {
        alias.asname or alias.name
        for node in ast.walk(producer)
        if isinstance(node, ast.ImportFrom)
        and node.module == "chutes_agent.owner_evidence"
        for alias in node.names
    }
    calls = [
        node
        for node in ast.walk(producer)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in local_names
    ]
    assert calls
    assert all(len(call.args) == 1 and not call.keywords for call in calls)


# --- The required nvswitch_evidence of the same fabric run ----------------


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["none", "nvle", "protected-pcie"])
async def test_owner_document_carries_nvswitch_evidence(tmp_path, monkeypatch, mode):
    owner = Owner(tmp_path, monkeypatch, mode=mode)

    document = await owner.request(owner.header())

    collections = [call for call in owner.calls if isinstance(call, tuple)]
    assert len(collections) == 1
    assert collections[0][2] == document["gpu_nonce"]
    assert document["evidence"] == [
        {"certificate": uuid} for uuid in owner.claims["gpu_uuids"]
    ]
    if mode == "protected-pcie":
        # GPUs and switches from one fabric run under gpu_nonce, the record's switch count.
        assert collections[0][1] == "fabric" and collections[0][3] == 4
        assert document["nvswitch_evidence"] == [
            {"evidence": f"switch-{index}"} for index in range(4)
        ]
    else:
        assert collections[0][1] == "gpu-only"
        assert document["nvswitch_evidence"] == []
    # The gpu block carries exactly these keys; no CC-state document is added.
    assert set(document["gpu"]) == {
        "count",
        "identifiers",
        "profile_id",
        "profile_contract_sha256",
        "shape_id",
        "guest_pci_slots",
        "management_mode",
        "trust_mode",
    }
    assert "gpu_cc_state" not in document


def test_require_owner_token_returns_the_binding(owner):
    assert (
        require_owner_token(owner.header(), server_id=owner.claims["server_id"])
        == owner.binding
    )


# --- The attestation-service route and the collector's import path -------------------


def _attestation_client(tmp_path, monkeypatch, *, tcp):
    from fastapi.testclient import TestClient

    from chutes_guest_services.config import AttestationServiceConfig
    from chutes_guest_services.services.attestation import AttestationServer

    options = {
        "hostname": "tcp-node" if tcp else "uds-node",
        "tls_cert_path": None,
        "tls_key_path": None,
        "client_ca_path": None,
    }
    if tcp:
        monkeypatch.setenv("CPU_ONLY", "true")
    else:
        (tmp_path / "uds").mkdir()
        options["uds_path"] = tmp_path / "uds" / "attestation.sock"
    return TestClient(AttestationServer(AttestationServiceConfig(**options)).app)


def _identifiers(owner, token):
    return [
        token,
        CONFIG_ID,
        owner.claims["lease_id"],
        owner.claims["server_id"],
        owner.claims["process_incarnation"],
        owner.spki,
    ]


@pytest.mark.parametrize("tcp", [False, True], ids=["uds", "tcp-cpu-only"])
def test_attestation_route_answers_401_with_bearer_challenge(
    owner, tmp_path, monkeypatch, tcp
):
    client = _attestation_client(tmp_path, monkeypatch, tcp=tcp)
    token = owner.mint()
    for headers in (
        {},
        {"Authorization": "Basic x"},
        {"Authorization": "Bearer " + owner.mint(key=owner.stranger)},
        {"Authorization": "Bearer " + owner.mint(placement_generation=2)},
    ):
        response = client.get(
            "/gpu/owner-evidence", params={"nonce": NONCE}, headers=headers
        )
        assert response.status_code == 401
        assert response.headers["www-authenticate"] == "Bearer"
        assert response.json() == {"detail": OWNER_TOKEN_REFUSED}
        disclosed = response.text + json.dumps(dict(response.headers))
        assert not any(value in disclosed for value in _identifiers(owner, token))
    # No refusal reached the collector (a fence refusal is decided under the peer-map lock).
    assert "inventory" not in owner.calls
    assert [call for call in owner.calls if isinstance(call, tuple)] == []

    response = client.get(
        "/gpu/owner-evidence",
        params={"nonce": NONCE},
        headers={"Authorization": "Bearer " + token},
    )
    assert response.status_code == 200
    assert response.json()["placement_binding"] == owner.binding
    assert response.json()["nvswitch_evidence"] == []


def test_attestation_route_keeps_its_no_verdict_answers(owner, tmp_path, monkeypatch):
    client = _attestation_client(tmp_path, monkeypatch, tcp=False)
    unavailable = {"detail": "current GPU owner evidence is unavailable"}

    def call(**headers):
        return client.get(
            "/gpu/owner-evidence", params={"nonce": NONCE}, headers=headers
        )

    # The collector fails after the gate passed: 503.
    def broken_inventory():
        raise RuntimeError("inventory unavailable")

    monkeypatch.setattr(registration_module, "_actual_gpu_inventory", broken_inventory)
    response = call(Authorization=owner.header())
    assert (response.status_code, response.json()) == (503, unavailable)

    # A well-formed bearer whose verification cannot run: 503, never an unmapped 500.
    owner.cert_path.unlink()
    response = call(Authorization=owner.header())
    assert (response.status_code, response.json()) == (503, unavailable)

    def corrupt_claims():
        raise ValueError("verified GPU claims are not canonical")

    monkeypatch.setattr(owner_evidence, "_read_claims", corrupt_claims)
    response = call(Authorization=owner.header())
    assert (response.status_code, response.json()) == (503, unavailable)

    # FastAPI validates the nonce before the handler: the caller's own input, a 422.
    response = client.get("/gpu/owner-evidence", params={"nonce": "not-hex"})
    assert response.status_code == 422


def test_the_route_refusal_text_is_the_producer_s():
    from chutes_guest_services.services import attestation

    assert attestation._OWNER_TOKEN_REFUSED == OWNER_TOKEN_REFUSED


def test_gpu_owner_collector_dropin_can_import_the_provision_verifier():
    import yaml

    tasks = yaml.safe_load(
        (
            ROOT
            / "ansible/guest/roles/attestation-service/tasks"
            / "install-attestation-service.yml"
        ).read_text(encoding="utf-8")
    )
    (dropin,) = [
        task
        for task in tasks
        if task.get("ansible.builtin.copy", {}).get("dest")
        == "/etc/systemd/system/attestation-service.service.d/25-gpu-owner.conf"
    ]
    assert dropin["ansible.builtin.copy"]["content"] == (
        "[Service]\nEnvironment=PYTHONPATH=/opt/chutes-agent:/opt/chutes-provision\n"
    )
    tree = ast.parse(MODULE.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Import):
            assert not any("chutes_provision" in alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert "chutes_provision" not in (node.module or "")


def test_a_tokenless_request_is_401_even_where_the_collector_cannot_load(
    tmp_path, monkeypatch
):
    """The owner-facing listener of a CPU image has no collector: the prefix check answers a
    tokenless request 401 before the import; only a Bearer request meets the unavailable collector
    (503).
    """

    import sys

    monkeypatch.setitem(sys.modules, "chutes_agent.owner_evidence", None)
    client = _attestation_client(tmp_path, monkeypatch, tcp=True)

    response = client.get("/gpu/owner-evidence", params={"nonce": NONCE})
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    response = client.get(
        "/gpu/owner-evidence",
        params={"nonce": NONCE},
        headers={"Authorization": "Bearer a.b.c"},
    )
    assert response.status_code == 503


# --- The owner-VM routes ---------------------------------------------------------------


class OwnerVm:
    """An owner VM (CPU or GPU) with a stamped peer map and the validator key it measured."""

    def __init__(self, tmp_path: Path, monkeypatch, *, gpu: bool):
        from chutes_vm_guest.gpu import placement_binding
        from chutes_vm_guest.service import VmService

        self.validator = ec.generate_private_key(ec.SECP256R1())
        self.stranger = ec.generate_private_key(ec.SECP256R1())
        self.pubkey_path = tmp_path / "vm-validator.pub"
        self.pubkey_path.write_bytes(_pem_public(self.validator))
        self.spki = "e" * 64
        if gpu:
            claims = json.loads(
                (FIXTURES / "gpu_owner_vm_launch_claims_v2.json").read_text()
            )["claims"]
        else:
            claims = {
                "schema": "chutes.vm-launch-claims.v1",
                "server_id": "cpu-vm-server-1",
                "reservation_id": "reservation-cpu-1",
                "tee_type": "tdx",
                "vm_workload_id": "vm-cpu-1",
                "vm_artifact_id": "artifact-cpu-1",
                "workload_owner_user_id": "user-1",
                "vm_launch_generation": 1,
                "mount_declarations_sha256": "0" * 64,
                "allowed_custody_policy_ids": [],
            }
        self.claims = claims
        self.binding = placement_binding(claims, self.spki)
        self.config_id = claims["lease_id"] if gpu else claims["reservation_id"]
        self.peers = tmp_path / "vm-wg" / "peers.json"
        self.stamp()
        monkeypatch.setattr(owner_evidence, "PEER_STATE", str(self.peers))
        monkeypatch.setattr(owner_evidence, "_cert_spki_sha256", lambda _p: self.spki)
        monkeypatch.setattr(owner_evidence, "_LIMIT", asyncio.Semaphore(2))
        if gpu:
            # The GPU owner-evidence 200 runs through the real collector over stubbed seams.
            view = list(
                zip(
                    claims["expected_guest_pci_slots"], claims["gpu_uuids"], strict=True
                )
            )

            async def gpu_evidence(_server_id, _gpu_nonce, gpu_uuids):
                return [{"certificate": uuid} for uuid in gpu_uuids]

            monkeypatch.setattr(owner_evidence, "_read_claims", lambda: dict(claims))
            monkeypatch.setattr(
                registration_module, "_actual_gpu_inventory", lambda: list(view)
            )
            monkeypatch.setattr(registration_module, "_gpu_evidence", gpu_evidence)
            monkeypatch.setattr(
                gpu_workload_claims,
                "expected_guest_device_view",
                lambda _claims: [
                    {"guest_pci_slot": slot, "gpu_uuid": uuid} for slot, uuid in view
                ],
            )
            monkeypatch.setattr(
                providers_base, "compute_cert_pubkey_hash", lambda _p: self.spki
            )
            gpu_cc_state_fakes.install(monkeypatch)
        self.vm = VmService(
            {"provision_public_key_path": str(self.pubkey_path)},
            {"claims": claims, "mounts": [], "envelope": {"signed": "envelope"}},
        )

    def stamp(self, **changes):
        state = {
            "version": 2,
            "placed_at": int(time.time()) - 100,
            "placed_config_id": self.config_id,
            "placed_generation": self.claims["vm_launch_generation"],
            "placed_enrollment_generation": None,
            "placement_binding": dict(self.binding),
            "ssh_enabled": False,
            "interface_ready": True,
            "peers": {},
        }
        state.update(changes)
        PeerState(self.peers).save(state)

    def header(self, key=None) -> dict:
        now = int(time.time())
        token = jwt.encode(
            {
                "iss": "chutes",
                "iat": now,
                "exp": now + 1800,
                "purpose": "provision",
                "scope": "workload_owner",
                "server_id": self.claims["server_id"],
                "jti": "jti-owner-vm-1",
                "config_id": self.config_id,
                "placement_generation": self.claims["vm_launch_generation"],
                "placement_binding": dict(self.binding),
            },
            _pem_private(key or self.validator),
            algorithm="ES256",
        )
        return {"Authorization": "Bearer " + token}

    def client(self):
        import httpx

        return httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.vm.attestation_app()),
            base_url="https://guest",
        )

    def assert_refused(self, response):
        assert response.status_code == 401
        assert response.headers["www-authenticate"] == "Bearer"
        assert response.json() == {"detail": OWNER_TOKEN_REFUSED}
        for value in (self.claims["server_id"], self.config_id, self.spki):
            assert value not in response.text


@pytest.mark.asyncio
async def test_cpu_owner_vm_identity_requires_the_owner_token(tmp_path, monkeypatch):
    owner = OwnerVm(tmp_path, monkeypatch, gpu=False)
    async with owner.client() as client:
        owner.assert_refused(await client.get("/vm/identity"))
        owner.assert_refused(
            await client.get("/vm/identity", headers=owner.header(owner.stranger))
        )
        response = await client.get("/vm/identity", headers=owner.header())
    assert response.status_code == 200
    assert response.json()["schema"] == "chutes.vm-owner-intent.v1"
    assert response.json()["vm_id"] == "vm-cpu-1"


@pytest.mark.asyncio
async def test_gpu_owner_vm_identity_and_evidence_require_the_owner_token(
    tmp_path, monkeypatch
):
    owner = OwnerVm(tmp_path, monkeypatch, gpu=True)
    async with owner.client() as client:
        owner.assert_refused(await client.get("/vm/identity"))
        for nonce in ("d" * 64, "not-hex"):
            owner.assert_refused(
                await client.get("/gpu/owner-evidence", params={"nonce": nonce})
            )
        # A stranger's token with a malformed nonce is still a 401, never the nonce's 400.
        owner.assert_refused(
            await client.get(
                "/gpu/owner-evidence",
                params={"nonce": "not-hex"},
                headers=owner.header(owner.stranger),
            )
        )
        identity = await client.get("/vm/identity", headers=owner.header())
        evidence = await client.get(
            "/gpu/owner-evidence", params={"nonce": "d" * 64}, headers=owner.header()
        )
        malformed = await client.get(
            "/gpu/owner-evidence", params={"nonce": "not-hex"}, headers=owner.header()
        )
    assert identity.status_code == 200
    assert identity.json()["gpu_workload_lease_id"] == owner.claims["lease_id"]
    assert evidence.status_code == 200
    assert evidence.json()["placement_binding"] == owner.binding
    assert evidence.json()["nvswitch_evidence"] == []
    # The owner's own malformed nonce is a 400 after authentication.
    assert malformed.status_code == 400


@pytest.mark.asyncio
async def test_stopping_and_fenced_owner_vms_answer_in_the_gate_order(
    tmp_path, monkeypatch
):
    owner = OwnerVm(tmp_path, monkeypatch, gpu=True)
    owner.vm.stopping = True
    routes = (("/vm/identity", {}), ("/gpu/owner-evidence", {"nonce": "d" * 64}))
    async with owner.client() as client:
        for path, params in routes:
            # Stopping before the fence: tokenless learns nothing, the owner meets 409.
            owner.assert_refused(await client.get(path, params=params))
            response = await client.get(path, params=params, headers=owner.header())
            assert response.status_code == 409
        owner.stamp(interface_ready=False)
        for path, params in routes:
            # After the fence every token is refused, exactly as chutes-provision refuses it.
            owner.assert_refused(
                await client.get(path, params=params, headers=owner.header())
            )


@pytest.mark.asyncio
@pytest.mark.parametrize("broken", ["validator-key", "listener-certificate"])
async def test_an_unreadable_owner_authority_is_409_never_400_or_500(
    tmp_path, monkeypatch, broken
):
    owner = OwnerVm(tmp_path, monkeypatch, gpu=True)
    if broken == "validator-key":
        owner.pubkey_path.unlink()
    else:

        def unreadable(_path):
            raise OSError("identity certificate is unreadable")

        monkeypatch.setattr(owner_evidence, "_cert_spki_sha256", unreadable)
    headers = owner.header()
    async with owner.client() as client:
        for path, params in (
            ("/vm/identity", {}),
            ("/gpu/owner-evidence", {"nonce": "not-hex"}),
        ):
            response = await client.get(path, params=params, headers=headers)
            assert response.status_code == 409
            assert response.json() == {"detail": "VM owner authority is unavailable"}


@pytest.mark.asyncio
async def test_a_collector_gate_refusal_stays_401_on_the_owner_vm(
    tmp_path, monkeypatch
):
    """The helper passed, then the placement changed before the collector's own gate: the
    refusal maps to 401 ahead of the route's 400/409 branches."""

    owner = OwnerVm(tmp_path, monkeypatch, gpu=True)

    async def refused(*_args, **_kwargs):
        raise OwnerEvidenceUnauthorized()

    monkeypatch.setattr(owner_evidence, "owner_evidence", refused)
    async with owner.client() as client:
        owner.assert_refused(
            await client.get(
                "/gpu/owner-evidence",
                params={"nonce": "d" * 64},
                headers=owner.header(),
            )
        )


def _owner_launch():
    fixture = Path(__file__).resolve().parents[1] / "fixtures/gpu_owner_vm_launch_claims_v2.json"
    return json.loads(fixture.read_text())


def test_a_customers_launch_may_name_the_nvswitches_of_a_whole_board():
    """The validator signs them for a protected-pcie lease; without them the canonical bytes stay as they were."""
    from chutes_agent import gpu_workload_claims as wire

    fixture = _owner_launch()
    plain = wire.GpuWorkloadLaunchClaimsV2.model_validate(fixture["claims"])
    raw = wire.canonical_workload_gpu_claim_bytes(plain)
    assert hashlib.sha256(raw).hexdigest() == fixture["claims_sha256"]
    slots = list(wire.platform_guest_nvswitch_slot_map(4))
    board = {**fixture["claims"], "expected_guest_nvswitch_slots": slots}
    parsed = wire.GpuWorkloadLaunchClaimsV2.model_validate(board)
    assert json.loads(wire.canonical_workload_gpu_claim_bytes(parsed)) == board
    for wrong in ([], slots[1:], [*slots[:3], board["expected_guest_pci_slots"][0]]):
        with pytest.raises(ValueError):
            wire.GpuWorkloadLaunchClaimsV2.model_validate(
                {**board, "expected_guest_nvswitch_slots": wrong}
            )
