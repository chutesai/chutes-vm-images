"""The in-guest private-mount install.

Per mount policy the agent requests a mount-only capability naming the placement relay's leaf and,
separately, an ``object_get`` capability; it pins exactly the certificate of the writer the custody
authority admitted and sets every pin, session id and authorisation before the first helper starts.
"""

import asyncio
import hashlib
import json
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import chutes_agent.custody_recipient as custody_recipient
import chutes_agent.mounts as mounts
import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, ed25519
from cryptography.x509.oid import NameOID
from chutes_guest_common.custody_client import CustodyAuthorityUnavailable
from chutes_guest_common.custody_contracts import (
    CustodyRequesterCapabilityV1,
    CustodySignedDocumentV1,
)
from chutes_guest_common.custody_crypto import (
    decode_mount_authorization,
    key_id,
    sign_document,
    unsigned_document,
)

AUTHORITY = ed25519.Ed25519PrivateKey.generate()
POLICY_A = "a" * 64
POLICY_B = "b" * 64
CONFIG = "config-a"
IMAGE = "sha256:" + "e" * 64


def certificate(name):
    key = ec.generate_private_key(ec.SECP256R1())
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, name)])
    now = datetime.now(timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=1))
        .not_valid_after(now + timedelta(days=1))
        .sign(key, hashes.SHA256())
    )
    pem = cert.public_bytes(serialization.Encoding.PEM).decode()
    private = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    return pem, key_id(cert.public_key()), private


def declaration(name, policy_id, path):
    return {
        "name": name,
        "volume_id": str(uuid.uuid4()),
        "custody_policy_id": policy_id,
        "path": path,
        "mode": "rw",
        "required": True,
    }


def policy(read_subjects=()):
    recipient = SimpleNamespace(
        kind="workload_agent",
        read_subjects=list(read_subjects),
        selectors=SimpleNamespace(image_digests=[IMAGE], code_sha256s=[]),
    )
    return SimpleNamespace(recipients=[recipient])


class Process:
    pid = 4242
    returncode = None

    def __init__(self):
        self.stdin = SimpleNamespace(
            write=lambda _data: None, drain=self._drain, close=lambda: None
        )
        self.exited = asyncio.Event()

    @staticmethod
    async def _drain():
        return None

    async def wait(self):
        await self.exited.wait()

    def terminate(self):
        self.returncode = 0
        self.exited.set()


class World:
    """The custody authority, the validator's refresh endpoint and the helper, recorded."""

    def __init__(self, tmp_path, declarations, policies):
        self.tmp_path = tmp_path
        self.declarations = declarations
        self.policies = policies
        self.calls = []
        self.requests = []
        self.snapshots = []
        self.writers = {}
        self.refuse_reads = False
        self.refuse_mounts = False
        self.ttl = 3600
        self.leaf_pem, self.leaf_spki, self.leaf_key = certificate("chute-config-a")
        self.relay = SimpleNamespace(
            cert=self.leaf_pem.encode(),
            key=self.leaf_key,
            base="https://validator.example",
            socket_path="/run/chutes-relay/config-a.sock",
            mount_session_ids=set(),
            mount_metadata_peers={},
            mount_authorizations={},
            http=SimpleNamespace(post=self.refresh),
        )
        self.sessions = {}

    def session(self, item, *, metadata_pem, metadata_spki, filesystem_id=None):
        value = {
            "mount_session_id": str(uuid.uuid4()),
            "filesystem_id": filesystem_id or str(uuid.uuid4()),
            "volume_id": item["volume_id"],
            "custody_policy_id": item["custody_policy_id"],
            "name": item["name"],
            "path": item["path"],
            "mode": item["mode"],
            "content_key_epoch": 1,
            "writer_generation": 3,
            "metadata_endpoint": "https://10.0.0.9:8443",
            "metadata_cert_pubkey_hash": metadata_spki,
            "metadata_cert_pem": metadata_pem,
            "session_token": "s" * 32,
            "access_expires_at": "2026-09-29T00:00:00Z",
            "refresh_token": "r" * 32,
            "refresh_expires_at": "2026-09-29T00:00:00Z",
            "key_release": {
                "custody": {
                    "policy_id": item["custody_policy_id"],
                    "policy_generation": 1,
                    "authority": {"url": "https://custody.example"},
                },
                "read_key_epochs": [1],
            },
        }
        self.sessions[value["mount_session_id"]] = value
        self.writers[value["filesystem_id"]] = (3, "metadata_td", metadata_spki)
        return value

    def refresh(self, url, json=None, allow_redirects=True):
        session_id = url.rsplit("/", 2)[-2]
        self.calls.append(("refresh", session_id))
        session = self.sessions[session_id]

        class Answer:
            status = 200

            async def json(self):
                return session

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_args):
                return None

        return Answer()

    def capability(self, operations, spki, entries, policy_id, **times):
        now = int(time.time())
        value = CustodyRequesterCapabilityV1.model_validate(
            {
                "schema": "chutes.custody-requester-capability",
                "version": 1,
                "capability_id": str(uuid.uuid4()),
                "policy_id": policy_id,
                "policy_generation": 1,
                "custody_epoch": 1,
                "recipient_kind": "workload_agent",
                "requester_spki_sha256": spki,
                "operations": operations,
                "read_subjects": (
                    sorted(self.policies[policy_id].recipients[0].read_subjects)
                    if operations == ["object_get"]
                    else []
                ),
                "mounts": entries,
                "claims_sha256": "c" * 64,
                "commitment_sha256": "d" * 64,
                "issued_at": times.get("issued_at", now),
                "expires_at": times.get("expires_at", now + self.ttl),
            }
        )
        return sign_document(value.model_dump(by_alias=True), AUTHORITY)


class Recipient:
    def __init__(self, world, descriptor):
        self.world, self.descriptor = world, descriptor
        self.client = SimpleNamespace(policy=world.policies[descriptor["policy_id"]])

    async def release(self, claims, *, subject_kind, subject_id, key_epoch):
        self.world.calls.append(("release", subject_id, key_epoch))
        return b"k" * 32

    async def request_capability(
        self, claims, *, requester_spki_sha256, operations, mounts=()
    ):
        world, policy_id = self.world, self.descriptor["policy_id"]
        world.calls.append(("capability", policy_id, tuple(operations)))
        world.requests.append(
            {
                "policy_id": policy_id,
                "operations": list(operations),
                "requester_spki_sha256": requester_spki_sha256,
                "mounts": [dict(entry) for entry in mounts],
            }
        )
        if operations == ["object_get"] and world.refuse_reads:
            raise CustodyAuthorityUnavailable("custody_attestation_rejected")
        if operations == ["mount"] and world.refuse_mounts:
            raise CustodyAuthorityUnavailable("custody_attestation_rejected")
        entries = []
        for entry in mounts:
            generation, kind, identity = world.writers[entry["filesystem_id"]]
            entries.append(
                {
                    **entry,
                    "writer_generation": generation,
                    "writer_kind": kind,
                    "writer_identity_sha256": identity,
                }
            )
        return {
            operations[0]: world.capability(
                list(operations), requester_spki_sha256, entries, policy_id
            )
        }


def source(declarations):
    return "CHUTES_PRIVATE_MOUNTS = " + repr({"chute": declarations, "jobs": {}}) + "\n"


def build(monkeypatch, tmp_path, declarations, policies, metadata=None):
    """A PlacementMounts over fakes; ``metadata`` maps a mount name to (pem, spki)."""
    world = World(tmp_path, declarations, policies)
    code = source(declarations)
    monkeypatch.setattr(mounts, "SESSION_ROOT", tmp_path / "sessions")
    monkeypatch.setattr(custody_recipient, "CAPABILITY_ROOT", tmp_path / "custody")
    (tmp_path / "sessions" / CONFIG).mkdir(parents=True)
    (tmp_path / "custody" / CONFIG).mkdir(parents=True)

    async def recipient(_runner, _launch, _image, descriptor):
        return Recipient(world, descriptor)

    monkeypatch.setattr(custody_recipient, "workload_recipient", recipient)
    monkeypatch.setattr(
        custody_recipient,
        "workload_claims",
        lambda *_args, **kwargs: {"config_id": CONFIG, **kwargs},
    )
    import chutes_agent.runtime_statement as runtime_statement

    monkeypatch.setattr(
        runtime_statement, "capture_launch_binding", lambda *_a, **_k: None
    )

    async def create_subprocess_exec(*args, **_kwargs):
        descriptor = json.loads(Path(args[args.index("--session") + 1]).read_text())
        world.calls.append(("exec", descriptor["mount_session_id"]))
        relay = world.relay
        world.snapshots.append(
            (
                set(relay.mount_session_ids),
                dict(relay.mount_metadata_peers),
                dict(relay.mount_authorizations),
            )
        )
        Path(args[args.index("--ready-file") + 1]).write_text("{}")
        return Process()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", create_subprocess_exec)
    monkeypatch.setattr(mounts, "_process_identity", lambda pid: {"pid": pid})
    monkeypatch.setattr(mounts.os.path, "ismount", lambda _path: True)
    runner = SimpleNamespace(
        config=SimpleNamespace(
            chute_scratch_mount_path=str(tmp_path / "scratch"),
            private_mounts_enabled=True,
            compute_type="cpu",
        ),
        _lifecycle_lock=asyncio.Lock(),
        _containers={CONFIG: "chute-config-a"},
        _lifecycle=None,
    )
    launch = {
        "config_id": CONFIG,
        "code_sha256": hashlib.sha256(code.encode()).hexdigest(),
        "container_manifest_digest": IMAGE,
        "mount_declarations": declarations,
    }
    # Workload recipients pin the delivered source (the authority's policy rule).
    for value in policies.values():
        for recipient_policy in value.recipients:
            recipient_policy.selectors.code_sha256s = [launch["code_sha256"]]
    manager = mounts.PlacementMounts(runner, launch, None)
    metadata = metadata or {}
    sessions = []
    for item in declarations:
        pem, spki = metadata.get(item["name"]) or certificate("metadata")[:2]
        sessions.append(world.session(item, metadata_pem=pem, metadata_spki=spki))
    response = {
        "instance_id": "instance-a",
        "code": code,
        "job_method": None,
        "mount_sessions": sessions,
    }
    return world, manager, sessions, json.dumps(response).encode()


async def install(world, manager, response):
    await manager.install(
        world.relay, f"/instances/launch_config/{CONFIG}/tee", b"{}", response
    )


async def finish(manager):
    manager.closing = True
    for task in [*manager.watchers, manager.renewal]:
        if task is not None:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass


def reencoded(pem):
    return (
        x509.load_pem_x509_certificate(pem.encode())
        .public_bytes(serialization.Encoding.PEM)
        .decode()
    )


def capability_files(tmp_path):
    return sorted(path.name for path in (tmp_path / "custody" / CONFIG).iterdir())


@pytest.mark.asyncio
async def test_capability_spki_is_the_leaf_the_relay_presents(monkeypatch, tmp_path):
    declarations = [declaration("data", POLICY_A, "/data")]
    world, manager, sessions, response = build(
        monkeypatch, tmp_path, declarations, {POLICY_A: policy()}
    )
    await install(world, manager, response)
    try:
        assert world.requests == [
            {
                "policy_id": POLICY_A,
                "operations": ["mount"],
                "requester_spki_sha256": world.leaf_spki,
                "mounts": [
                    {
                        "volume_id": sessions[0]["volume_id"],
                        "filesystem_id": sessions[0]["filesystem_id"],
                        "mode": "rw",
                    }
                ],
            }
        ]
        # The leaf the relay presents to the metadata guest (its TLS client certificate).
        assert world.leaf_spki == custody_recipient.certificate_spki(world.relay.cert)
        entry = world.relay.mount_metadata_peers[sessions[0]["mount_session_id"]]
        assert entry == (
            "https://10.0.0.9:8443",
            reencoded(sessions[0]["metadata_cert_pem"]),
            sessions[0]["metadata_cert_pubkey_hash"],
        )
    finally:
        await finish(manager)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "writer",
    [
        (3, "metadata_td", "f" * 64),  # another identity
        (4, "metadata_td", None),  # another writer generation
        (3, "chutes_api", None),  # not a metadata guest
    ],
)
async def test_writer_mismatch_installs_no_pins(monkeypatch, tmp_path, writer):
    declarations = [declaration("data", POLICY_A, "/data")]
    world, manager, sessions, response = build(
        monkeypatch, tmp_path, declarations, {POLICY_A: policy()}
    )
    generation, kind, identity = writer
    world.writers[sessions[0]["filesystem_id"]] = (
        generation,
        kind,
        identity or sessions[0]["metadata_cert_pubkey_hash"],
    )
    with pytest.raises(RuntimeError, match="admitted writer"):
        await install(world, manager, response)
    relay = world.relay
    assert relay.mount_metadata_peers == {} and relay.mount_authorizations == {}
    assert relay.mount_session_ids == set()
    assert not [call for call in world.calls if call[0] in {"refresh", "exec"}]


@pytest.mark.asyncio
@pytest.mark.parametrize("shape", ["two-certificates", "trailing-text", "leading-text"])
async def test_multi_certificate_metadata_pem_installs_no_pin(
    monkeypatch, tmp_path, shape
):
    """A session PEM holding the admitted certificate and anything else (a
    second certificate would become a trust anchor) installs no pin and starts no helper.
    """
    pem, spki, _ = certificate("metadata")
    other, _, _ = certificate("attacker")
    value = {
        "two-certificates": pem + other,
        "trailing-text": pem + "garbage\n",
        "leading-text": "garbage\n" + pem,
    }[shape]
    declarations = [declaration("data", POLICY_A, "/data")]
    world, manager, _sessions, response = build(
        monkeypatch,
        tmp_path,
        declarations,
        {POLICY_A: policy()},
        metadata={"data": (value, spki)},
    )
    with pytest.raises(RuntimeError, match="admitted writer"):
        await install(world, manager, response)
    assert world.relay.mount_metadata_peers == {}
    assert world.relay.mount_authorizations == {}
    assert not [call for call in world.calls if call[0] in {"refresh", "exec"}]


@pytest.mark.asyncio
async def test_pin_is_the_reencoded_single_certificate(monkeypatch, tmp_path):
    pem, spki, _ = certificate("metadata")
    noisy = "\n" + pem.replace("\n", "\r\n") + "\n\n"
    declarations = [declaration("data", POLICY_A, "/data")]
    world, manager, sessions, response = build(
        monkeypatch,
        tmp_path,
        declarations,
        {POLICY_A: policy()},
        metadata={"data": (noisy, spki)},
    )
    await install(world, manager, response)
    try:
        _endpoint, pin, expected = world.relay.mount_metadata_peers[
            sessions[0]["mount_session_id"]
        ]
        assert pin == reencoded(pem) and pin != noisy and expected == spki
    finally:
        await finish(manager)


@pytest.mark.asyncio
async def test_mount_policy_with_read_subjects_yields_split_documents(
    monkeypatch, tmp_path
):
    declarations = [declaration("data", POLICY_A, "/data")]
    world, manager, sessions, response = build(
        monkeypatch,
        tmp_path,
        declarations,
        {POLICY_A: policy(read_subjects=["shared-volume"])},
    )
    await install(world, manager, response)
    try:
        assert [request["operations"] for request in world.requests] == [
            ["mount"],
            ["object_get"],
        ]
        # The header value carries the mount-only document...
        header = world.relay.mount_authorizations[sessions[0]["mount_session_id"]]
        kind, signed = decode_mount_authorization(header)
        document = unsigned_document(signed)
        assert kind == "capability"
        assert document["operations"] == ["mount"] and document["read_subjects"] == []
        # ...and the capability directory only the object_get document.
        assert capability_files(tmp_path) == [f"requester-capability.{POLICY_A}.json"]
        written = json.loads(
            (tmp_path / "custody" / CONFIG / capability_files(tmp_path)[0]).read_text()
        )
        stored = unsigned_document(CustodySignedDocumentV1.model_validate(written))
        assert stored["operations"] == ["object_get"] and stored["mounts"] == []
        assert stored["read_subjects"] == ["shared-volume"]
        assert manager.read_policies == {POLICY_A}
    finally:
        await finish(manager)


@pytest.mark.asyncio
async def test_object_get_refusal_does_not_block_mount(monkeypatch, tmp_path):
    declarations = [declaration("data", POLICY_A, "/data")]
    world, manager, sessions, response = build(
        monkeypatch,
        tmp_path,
        declarations,
        {POLICY_A: policy(read_subjects=["shared-volume"])},
    )
    world.refuse_reads = True
    await install(world, manager, response)
    try:
        assert [request["operations"] for request in world.requests] == [
            ["mount"],
            ["object_get"],
        ]
        assert manager.ready is not None
        assert [call for call in world.calls if call[0] == "exec"] == [
            ("exec", sessions[0]["mount_session_id"])
        ]
        assert sessions[0]["mount_session_id"] in world.relay.mount_authorizations
        assert capability_files(tmp_path) == []
    finally:
        await finish(manager)


@pytest.mark.asyncio
async def test_launch_policy_read_document_is_not_requested_again(
    monkeypatch, tmp_path
):
    """The launch's custody policy is owned by launch preparation."""
    declarations = [declaration("data", POLICY_A, "/data")]
    world, manager, _sessions, response = build(
        monkeypatch,
        tmp_path,
        declarations,
        {POLICY_A: policy(read_subjects=["shared-volume"])},
    )
    manager.launch["custody"] = {"policy_id": POLICY_A}
    await install(world, manager, response)
    try:
        assert [request["operations"] for request in world.requests] == [["mount"]]
        assert manager.read_policies == set()
    finally:
        await finish(manager)


@pytest.mark.asyncio
async def test_pins_and_authorizations_precede_the_first_helper_start(
    monkeypatch, tmp_path
):
    declarations = [
        declaration("data", POLICY_A, "/data"),
        declaration("models", POLICY_B, "/models"),
    ]
    world, manager, sessions, response = build(
        monkeypatch,
        tmp_path,
        declarations,
        {POLICY_A: policy(read_subjects=["shared-volume"]), POLICY_B: policy()},
    )
    await install(world, manager, response)
    try:
        kinds = [call[0] for call in world.calls]
        capability_positions = [
            i for i, kind in enumerate(kinds) if kind == "capability"
        ]
        refresh_positions = [i for i, kind in enumerate(kinds) if kind == "refresh"]
        assert len(capability_positions) == 3 and len(refresh_positions) == 2
        # Every capability request precedes every refresh...
        assert max(capability_positions) < min(refresh_positions)
        # ...and each refresh immediately precedes its own helper start.
        for position in refresh_positions:
            assert world.calls[position + 1] == ("exec", world.calls[position][1])
        ids = {session["mount_session_id"] for session in sessions}
        assert [call[1] for call in world.calls if call[0] == "exec"] == [
            session["mount_session_id"] for session in sessions
        ]
        # Both sessions' pins, ids and authorisations are set before the first helper starts.
        session_ids, peers, authorizations = world.snapshots[0]
        assert session_ids == ids and set(peers) == ids and set(authorizations) == ids
        for session in sessions:
            _kind, signed = decode_mount_authorization(
                authorizations[session["mount_session_id"]]
            )
            document = unsigned_document(signed)
            assert document["policy_id"] == session["custody_policy_id"]
            assert document["operations"] == ["mount"]
    finally:
        await finish(manager)


@pytest.mark.asyncio
async def test_expired_unrenewed_mount_capability_removes_pins(monkeypatch, tmp_path):
    """Metadata pins never outlive their authority."""
    declarations = [declaration("data", POLICY_A, "/data")]
    world, manager, sessions, response = build(
        monkeypatch,
        tmp_path,
        declarations,
        {POLICY_A: policy(read_subjects=["shared-volume"])},
    )
    await install(world, manager, response)
    try:
        sid = sessions[0]["mount_session_id"]
        first = world.relay.mount_authorizations[sid]
        # A renewal replaces the authorisation with a new document.
        assert await manager.renew_once(
            manager_sessions(manager, sessions), world.leaf_spki
        )
        assert world.relay.mount_authorizations[sid] != first
        held = unsigned_document(manager.capabilities[POLICY_A])["expires_at"]
        world.refuse_mounts = world.refuse_reads = True
        renewal = manager_sessions(manager, sessions)
        # Still valid: kept, the caller retries sooner.
        assert not await manager.renew_once(renewal, world.leaf_spki, now=held - 1)
        assert sid in world.relay.mount_metadata_peers
        assert sid in world.relay.mount_authorizations
        assert capability_files(tmp_path) == [f"requester-capability.{POLICY_A}.json"]
        # Expired unrenewed: the pin, the authorisation and the read capability file go.
        assert not await manager.renew_once(renewal, world.leaf_spki, now=held + 1)
        assert sid not in world.relay.mount_metadata_peers
        assert sid not in world.relay.mount_authorizations
        assert capability_files(tmp_path) == []
        # A later successful renewal (same admitted writer) restores the session; the read
        # capability is not held after the expiry, so its refusal waits for the next regular
        # renewal.
        world.refuse_mounts = False
        assert await manager.renew_once(renewal, world.leaf_spki, now=held + 2)
        assert manager.read_documents == {} and capability_files(tmp_path) == []
        assert sid in world.relay.mount_metadata_peers
        assert sid in world.relay.mount_authorizations
    finally:
        await finish(manager)


@pytest.mark.asyncio
async def test_renewal_with_another_writer_keeps_no_pin_after_expiry(
    monkeypatch, tmp_path
):
    declarations = [declaration("data", POLICY_A, "/data")]
    world, manager, sessions, response = build(
        monkeypatch, tmp_path, declarations, {POLICY_A: policy()}
    )
    await install(world, manager, response)
    try:
        sid = sessions[0]["mount_session_id"]
        held = unsigned_document(manager.capabilities[POLICY_A])["expires_at"]
        world.writers[sessions[0]["filesystem_id"]] = (4, "metadata_td", "f" * 64)
        renewal = manager_sessions(manager, sessions)
        assert not await manager.renew_once(renewal, world.leaf_spki, now=held + 1)
        assert sid not in world.relay.mount_metadata_peers
        assert sid not in world.relay.mount_authorizations
    finally:
        await finish(manager)


def manager_sessions(_manager, sessions):
    from chutes_guest_common.private_mounts import MountSessionV1

    return [MountSessionV1.model_validate(session) for session in sessions]


@pytest.mark.asyncio
async def test_stop_cancels_renewal_and_clears_authorizations(monkeypatch, tmp_path):
    declarations = [declaration("data", POLICY_A, "/data")]
    world, manager, _sessions, response = build(
        monkeypatch, tmp_path, declarations, {POLICY_A: policy()}
    )
    await install(world, manager, response)
    renewal = manager.renewal
    commands = []

    async def run(args):
        commands.append(args)
        return 0, "", ""

    manager.run = run
    monkeypatch.setattr(mounts.os.path, "ismount", lambda _path: False)
    (tmp_path / "scratch" / "private-mounts" / CONFIG).mkdir(parents=True)
    await manager.stop()
    for task in manager.watchers:
        task.cancel()
    assert renewal.cancelled() and manager.renewal is None
    assert world.relay.mount_authorizations == {}
    assert world.relay.mount_metadata_peers == {}


# --- one volume declared twice --------------------------------------------------------------------


def one_volume(monkeypatch, tmp_path, modes, *, same_filesystem=True):
    """Two valid declarations of one private volume; the Chutes validator pairs a volume with one
    filesystem, so both sessions share it and its metadata guest.
    """
    first = {**declaration("models", POLICY_A, "/models"), "mode": modes[0]}
    second = {
        **declaration("data", POLICY_A, "/data"),
        "mode": modes[1],
        "volume_id": first["volume_id"],
    }
    declarations = [first, second]
    world, manager, sessions, _ = build(
        monkeypatch, tmp_path, declarations, {POLICY_A: policy()}
    )
    if same_filesystem:
        sessions[1].update(
            filesystem_id=sessions[0]["filesystem_id"],
            metadata_cert_pem=sessions[0]["metadata_cert_pem"],
            metadata_cert_pubkey_hash=sessions[0]["metadata_cert_pubkey_hash"],
        )
    response = {
        "instance_id": "instance-a",
        "code": source(declarations),
        "job_method": None,
        "mount_sessions": sessions,
    }
    return world, manager, sessions, json.dumps(response).encode()


@pytest.mark.asyncio
async def test_two_declarations_of_one_volume_mount_in_both_modes(
    monkeypatch, tmp_path
):
    """A read-only and a read-write declaration of one volume: one mount request naming the
    volume once per mode, both sessions pass the admitted-writer check against their own
    (volume, mode) entry, get their pins and authorisations, and both helpers start."""
    world, manager, sessions, response = one_volume(monkeypatch, tmp_path, ("ro", "rw"))
    await install(world, manager, response)
    try:
        volume, filesystem = sessions[0]["volume_id"], sessions[0]["filesystem_id"]
        assert [request["mounts"] for request in world.requests] == [
            [
                {"volume_id": volume, "filesystem_id": filesystem, "mode": "ro"},
                {"volume_id": volume, "filesystem_id": filesystem, "mode": "rw"},
            ]
        ]
        ids = {session["mount_session_id"] for session in sessions}
        assert set(world.relay.mount_metadata_peers) == ids
        assert set(world.relay.mount_authorizations) == ids
        assert sorted(call[1] for call in world.calls if call[0] == "exec") == sorted(
            ids
        )
    finally:
        await finish(manager)


@pytest.mark.asyncio
async def test_two_declarations_of_one_volume_in_one_mode_share_an_entry(
    monkeypatch, tmp_path
):
    world, manager, sessions, response = one_volume(monkeypatch, tmp_path, ("rw", "rw"))
    await install(world, manager, response)
    try:
        assert [request["mounts"] for request in world.requests] == [
            [
                {
                    "volume_id": sessions[0]["volume_id"],
                    "filesystem_id": sessions[0]["filesystem_id"],
                    "mode": "rw",
                }
            ]
        ]
        ids = {session["mount_session_id"] for session in sessions}
        assert set(world.relay.mount_metadata_peers) == ids
        assert sorted(call[1] for call in world.calls if call[0] == "exec") == sorted(
            ids
        )
    finally:
        await finish(manager)


@pytest.mark.asyncio
async def test_one_volume_paired_with_two_filesystems_in_one_mode_is_refused(
    monkeypatch, tmp_path
):
    """A validator that pairs one volume with two filesystems in the same mode produces two entries
    with one (volume, mode): the contract refuses them, so no pin is installed and no helper
    starts."""
    world, manager, sessions, response = one_volume(
        monkeypatch, tmp_path, ("rw", "rw"), same_filesystem=False
    )
    with pytest.raises(ValueError, match="named once per mode"):
        await install(world, manager, response)
    assert world.relay.mount_metadata_peers == {}
    assert world.relay.mount_authorizations == {}
    assert not [call for call in world.calls if call[0] in {"refresh", "exec"}]


def test_the_admitted_writer_check_selects_the_entry_of_the_session_mode():
    """The admitted-writer check reads the entry for the session's (volume, mode): a document
    naming the volume only in the other mode admits nothing."""
    pem, spki, _ = certificate("metadata")
    volume, filesystem = str(uuid.uuid4()), str(uuid.uuid4())
    session = SimpleNamespace(
        volume_id=volume,
        filesystem_id=filesystem,
        mode="ro",
        writer_generation=3,
        metadata_cert_pubkey_hash=spki,
        metadata_cert_pem=pem,
    )
    world = SimpleNamespace(policies={POLICY_A: policy()}, ttl=3600)
    entry = {
        "volume_id": volume,
        "filesystem_id": filesystem,
        "writer_generation": 3,
        "writer_kind": "metadata_td",
        "writer_identity_sha256": spki,
    }
    both = World.capability(
        world,
        ["mount"],
        "a" * 64,
        [{**entry, "mode": "ro"}, {**entry, "mode": "rw"}],
        POLICY_A,
    )
    assert mounts.PlacementMounts._admitted_writer(session, both) == reencoded(pem)
    other = World.capability(
        world, ["mount"], "a" * 64, [{**entry, "mode": "rw"}], POLICY_A
    )
    with pytest.raises(RuntimeError, match="admitted writer"):
        mounts.PlacementMounts._admitted_writer(session, other)


def test_the_admitted_writer_check_refuses_an_entry_naming_another_filesystem():
    """The admitted-writer check compares the entry's
    ``filesystem_id`` with the session's. The session's (volume, mode) entry that names the
    session's filesystem admits its metadata guest; the same entry naming another filesystem, every
    writer field unchanged, admits nothing (no pin is returned)."""
    pem, spki, _ = certificate("metadata")
    volume, filesystem = str(uuid.uuid4()), str(uuid.uuid4())
    session = SimpleNamespace(
        volume_id=volume,
        filesystem_id=filesystem,
        mode="rw",
        writer_generation=3,
        metadata_cert_pubkey_hash=spki,
        metadata_cert_pem=pem,
    )
    world = SimpleNamespace(policies={POLICY_A: policy()}, ttl=3600)
    entry = {
        "volume_id": volume,
        "mode": "rw",
        "writer_generation": 3,
        "writer_kind": "metadata_td",
        "writer_identity_sha256": spki,
    }
    admitted = World.capability(
        world, ["mount"], "a" * 64, [{**entry, "filesystem_id": filesystem}], POLICY_A
    )
    assert mounts.PlacementMounts._admitted_writer(session, admitted) == reencoded(pem)
    other = World.capability(
        world,
        ["mount"],
        "a" * 64,
        [{**entry, "filesystem_id": str(uuid.uuid4())}],
        POLICY_A,
    )
    with pytest.raises(RuntimeError, match="admitted writer"):
        mounts.PlacementMounts._admitted_writer(session, other)


# --- mount policies gate native log shipping too ------------------------------------------------


class CollectorSpy:
    def __init__(self, world):
        self.world = world
        self.denied = 0

    def deny_shipping(self):
        self.denied += 1
        self.world.calls.append(("deny_shipping",))


@pytest.mark.asyncio
@pytest.mark.parametrize("support_log_access", [False, True, None])
async def test_a_denying_mount_policy_stops_the_running_collector(
    monkeypatch, tmp_path, support_log_access
):
    """A private-mount policy verified at install that denies platform log access stops a running
    collector before any helper starts; a mount policy without the field (``None``) denies as well.
    """
    declarations = [declaration("data", POLICY_A, "/data")]
    mount_policy = policy()
    if support_log_access is not None:
        mount_policy.support_log_access = support_log_access
    world, manager, _sessions, response = build(
        monkeypatch, tmp_path, declarations, {POLICY_A: mount_policy}
    )
    collector = CollectorSpy(world)
    manager.runner._native_logs = {CONFIG: collector}
    await install(world, manager, response)
    try:
        kinds = [call[0] for call in world.calls]
        if support_log_access is not True:
            assert collector.denied == 1
            assert kinds.index("deny_shipping") < kinds.index("exec")
        else:
            assert collector.denied == 0 and "deny_shipping" not in kinds
        assert CONFIG not in custody_recipient.log_shipping(manager.runner)
    finally:
        await finish(manager)


@pytest.mark.asyncio
async def test_a_denying_mount_policy_before_the_collector_exists_is_kept(
    monkeypatch, tmp_path
):
    declarations = [declaration("data", POLICY_A, "/data")]
    mount_policy = policy()
    mount_policy.support_log_access = False
    world, manager, _sessions, response = build(
        monkeypatch, tmp_path, declarations, {POLICY_A: mount_policy}
    )
    await install(world, manager, response)
    try:
        assert custody_recipient.log_shipping(manager.runner)[CONFIG] is False
    finally:
        await finish(manager)
