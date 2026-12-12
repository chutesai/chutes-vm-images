"""The custody recipient's signed claims describe the access plane of the placement.

Every workload and bring-your-own-VM (BYOVM) release names ``ssh_enabled`` and ``owner_connect``,
so the custody authority can refuse a placement whose policy did not opt into owner-connect.
"""

import asyncio
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from chutes_agent import custody_recipient, mounts
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from chutes_guest_common import private_tmpfs
from chutes_guest_common.custody_contracts import CustodyRecipientClaimsInputV1
from test_gpu_vm_provision import provisioned_app  # noqa: F401 - shared fixture

ROOT_LINE = "22 1 0:21 / / rw,relatime shared:1 - ext4 /dev/vda1 rw\n"
TMPFS_LINE = (
    "90 22 0:55 / /run/chutes-agent rw,nosuid,nodev,noexec - tmpfs tmpfs rw,mode=750\n"
)


class Captured(Exception):
    pass


def identity_files(tmp_path):
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "test-only-td")])
    now = datetime.now(timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(1)
        .not_valid_before(now - timedelta(minutes=1))
        .not_valid_after(now + timedelta(hours=1))
        .sign(key, hashes.SHA256())
    )
    cert_path, key_path = tmp_path / "td.pem", tmp_path / "td.key"
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    return str(cert_path), str(key_path)


def capture_recipient(monkeypatch, module):
    seen = []

    class Recipient:
        def __init__(self, *args, **kwargs):
            pass

        async def release(self, claims, **_kwargs):
            seen.append(CustodyRecipientClaimsInputV1.model_validate(claims))
            raise Captured()

    monkeypatch.setattr(module, "AttestedCustodyRecipient", Recipient)
    return seen


def registration():
    return {
        "measurement_name": "cpu-tdx",
        "measurement_version": "1",
        "measurement_config_fingerprint": "1" * 64,
        "trust_set_fingerprint": "2" * 64,
    }


def workload_launch(**changes):
    value = {
        "config_id": "config-1",
        "user_id": "owner",
        "chute_id": "chute",
        "job_id": "job",
        "code_sha256": "c" * 64,
        "container_manifest_digest": "sha256:" + "d" * 64,
        "custody": {
            "code_sha256": "c" * 64,
            "authority": {},
            "policy_id": "a" * 64,
            "policy_generation": 1,
            "secrets": [{"name": "TOKEN", "secret_id": "s1", "key_epoch": 1}],
            "sealed_secret_ids": ["s1"],
        },
        "job_ports": [],
        "ssh_enabled": False,
    }
    value.update(changes)
    return value


def prepared_claims(monkeypatch, tmp_path, launch):
    table = tmp_path / "mountinfo"
    table.write_text(ROOT_LINE + TMPFS_LINE)
    monkeypatch.setattr(
        custody_recipient,
        "is_private_tmpfs",
        lambda path: private_tmpfs.is_private_tmpfs(path, mountinfo=str(table)),
    )
    seen = capture_recipient(monkeypatch, custody_recipient)
    cert_path, key_path = identity_files(tmp_path)
    runner = SimpleNamespace(
        config=SimpleNamespace(
            custody_recipient_enabled=True,
            cert_path=cert_path,
            key_path=key_path,
            owner_store_root=str(tmp_path / "owners"),
            wg_peer_state_path=str(tmp_path / "wg" / "peers.json"),
        ),
        registration_identity=registration(),
        server_id="server",
    )
    with pytest.raises(Captured):
        asyncio.run(
            custody_recipient.prepare(
                runner, launch, launch["container_manifest_digest"]
            )
        )
    return seen[0]


@pytest.mark.parametrize(
    "ports,ssh,owner_connect",
    [
        ([], False, False),
        ([{"port": 8888, "proto": "http"}], False, True),
        ([], True, True),
        ([{"port": 22, "proto": "tcp"}], True, True),
    ],
)
def test_workload_claims_carry_the_signed_access_plane(
    monkeypatch, tmp_path, ports, ssh, owner_connect
):
    claims = prepared_claims(
        monkeypatch, tmp_path, workload_launch(job_ports=ports, ssh_enabled=ssh)
    )
    assert claims.recipient_kind == "workload_agent"
    assert claims.ssh_enabled is ssh
    assert claims.owner_connect is owner_connect


def test_gpu_guest_with_job_ports_claims_owner_connect(monkeypatch, tmp_path):
    """A GPU per-workload launch (lease binding, loopback-only job ports, no in-guest
    ingress policy) claims owner_connect too, because its bridge and the owner-secrets channel
    exist; a policy without the opt-in does not admit it.
    """
    launch = workload_launch(
        job_ports=[{"port": 8888, "proto": "http"}],
        placement_binding={"lease_id": "lease-1", "lease_generation": 2},
    )
    claims = prepared_claims(monkeypatch, tmp_path, launch)
    assert claims.owner_connect is True and claims.ssh_enabled is False
    assert claims.lease_id == "lease-1" and claims.lease_generation == 2


def test_mount_key_release_claims_carry_the_access_plane(monkeypatch, tmp_path):
    seen = capture_recipient(monkeypatch, custody_recipient)
    cert_path, key_path = identity_files(tmp_path)
    runner = SimpleNamespace(
        config=SimpleNamespace(
            cert_path=cert_path,
            key_path=key_path,
            chute_scratch_mount_path=str(tmp_path),
            owner_store_root=str(tmp_path / "owners"),
            wg_peer_state_path=str(tmp_path / "wg" / "peers.json"),
        ),
        registration_identity=registration(),
        server_id="server",
    )
    manager = mounts.PlacementMounts(
        runner, workload_launch(ssh_enabled=True, mount_declarations=[]), None
    )
    session = SimpleNamespace(
        key_release={
            "custody": {"policy_id": "a" * 64, "authority": {}, "policy_generation": 1}
        },
        custody_policy_id="a" * 64,
        filesystem_id="fs",
        volume_id="vol",
    )
    with pytest.raises(Captured):
        asyncio.run(manager._content_key(session, 1))
    assert seen[0].ssh_enabled is True and seen[0].owner_connect is True
    assert seen[0].filesystem_id == "fs"


@pytest.mark.parametrize("ssh", [False, True])
def test_byovm_claims_follow_the_measured_ssh_policy(monkeypatch, tmp_path, ssh):
    from chutes_vm_guest import private_mounts

    seen = capture_recipient(monkeypatch, private_mounts)
    cert_path, key_path = identity_files(tmp_path)
    service = SimpleNamespace(
        claims={
            "vm_workload_id": "vm-1",
            "vm_launch_generation": 1,
            "workload_owner_user_id": "owner",
            "artifact_root_sha256": "sha256:" + "e" * 64,
            "server_id": "server",
            "tee_type": "tdx",
            "placement_id": "placement-1",
        },
        registration=registration(),
        config=SimpleNamespace(cert_path=cert_path, key_path=key_path),
        measured={"ssh_enabled": ssh},
    )
    monkeypatch.setattr(private_mounts, "placement_id", lambda claims: "placement-1")
    monkeypatch.setattr(private_mounts, "tee_type", lambda claims: "tdx")
    session = SimpleNamespace(
        key_release={
            "custody": {"policy_id": "a" * 64, "authority": {}, "policy_generation": 1}
        },
        custody_policy_id="a" * 64,
        filesystem_id="fs",
        volume_id="vol",
    )
    with pytest.raises(Captured):
        asyncio.run(private_mounts.VmPrivateMounts(service)._key(session, 1))
    assert seen[0].recipient_kind == "byovm_guest"
    assert seen[0].ssh_enabled is ssh and seen[0].owner_connect is ssh


def test_builders_refuse_malformed_base_claims_before_any_release(
    monkeypatch, tmp_path
):
    runner_launch = workload_launch(user_id="")
    with pytest.raises(ValueError):
        prepared_claims(monkeypatch, tmp_path, runner_launch)


def test_access_plane_rule_is_the_runner_bridge_condition():
    for launch, expected in (
        ({}, (False, False)),
        ({"job_ports": [{"port": 1, "proto": "tcp"}]}, (False, True)),
        ({"ssh_enabled": True}, (True, True)),
    ):
        plane = custody_recipient.access_plane(launch)
        assert (plane["ssh_enabled"], plane["owner_connect"]) == expected
    source = open(
        custody_recipient.__file__.replace("custody_recipient", "runner")
    ).read()
    assert 'if job_ports or launch.get("ssh_enabled"):' in source


# --- The release-time pin critical section and the rotation guard ---------------------


def openssh_key(comment):
    from cryptography.hazmat.primitives.asymmetric import ed25519

    raw = (
        ed25519.Ed25519PrivateKey.generate()
        .public_key()
        .public_bytes(
            serialization.Encoding.OpenSSH, serialization.PublicFormat.OpenSSH
        )
        .decode()
    )
    return f"{raw} {comment}"


OWNER_KEY = openssh_key("owner@example")
ATTACKER_KEY = openssh_key("attacker@example")
OTHER_KEY = openssh_key("other@example")


def owner_store(tmp_path, config_id="config-1"):
    root = tmp_path / "owners"
    (root / config_id).mkdir(parents=True)
    (root / config_id / "authorized_keys").touch()
    return str(root), config_id, str(tmp_path / "wg" / "peers.json")


def key_hash(line):
    from chutes_guest_common.owner_key_store import owner_access_key_sha256

    return owner_access_key_sha256(line)


MOUNT_POLICY = "a" * 64  # the customer's private-mount policy
LAUNCH_POLICY = "b" * 64  # the launch's custody policy, under another authority


def test_rotation_to_unpinned_key_is_refused(tmp_path):
    """Once a release pinned the owner key, a rotation to an unpinned key is refused;
    a seed replay of the identical installed bytes is unaffected."""
    from chutes_guest_common.owner_key_store import pin_owner_access, write_owner_store_key

    root, config_id, peers = owner_store(tmp_path)
    write_owner_store_key(OWNER_KEY, root, config_id, seed=True)
    pinned = [key_hash(OWNER_KEY), key_hash(OTHER_KEY)]
    assert pin_owner_access(
        root, config_id, pinned, policy_id=MOUNT_POLICY, peer_state_path=peers
    ) == key_hash(OWNER_KEY)
    record = tmp_path / "owners" / config_id / "custody-access-pins.json"
    assert json.loads(record.read_text()) == {
        "version": 2,
        "policies": {MOUNT_POLICY: sorted(pinned)},
    }
    assert oct(record.stat().st_mode & 0o777) == "0o600"
    with pytest.raises(
        PermissionError, match="custody policy pins the owner access key"
    ):
        write_owner_store_key(ATTACKER_KEY, root, config_id)
    stored = tmp_path / "owners" / config_id / "authorized_keys"
    assert stored.read_text() == OWNER_KEY + "\n"
    write_owner_store_key(
        OWNER_KEY, root, config_id, seed=True
    )  # identical seed replay
    write_owner_store_key(OTHER_KEY, root, config_id)  # a pinned key rotates
    assert stored.read_text() == OTHER_KEY + "\n"


def test_malformed_pin_record_refuses_every_write(tmp_path):
    from chutes_guest_common.owner_key_store import write_owner_store_key

    root, config_id, _ = owner_store(tmp_path)
    (tmp_path / "owners" / config_id / "custody-access-pins.json").write_text(
        "{not json"
    )
    with pytest.raises(PermissionError):
        write_owner_store_key(OWNER_KEY, root, config_id)


@pytest.mark.asyncio
async def test_provision_before_release_with_unpinned_key_releases_nothing(tmp_path):
    """A keyless launch provisioned with an attacker key during the image pull (after
    the placement stamp, before the release) is refused locally: no release request is sent.
    """
    from unittest.mock import AsyncMock

    from chutes_guest_common.custody_recipient import AttestedCustodyRecipient
    from chutes_guest_common.owner_key_store import (
        OwnerAccessNotPinned,
        owner_access_pin,
        write_owner_store_key,
    )

    root, config_id, peers = owner_store(tmp_path)
    write_owner_store_key(ATTACKER_KEY, root, config_id)  # before any pin exists
    policy = SimpleNamespace(
        policy_id="a" * 64,
        policy_generation=1,
        owner_id="owner",
        recipients=[
            workload_recipient(image="sha256:" + "d" * 64, pins=key_hash(OWNER_KEY)),
        ],
    )
    recipient = object.__new__(AttestedCustodyRecipient)
    recipient.policy_generation = 1
    recipient.quote = AsyncMock()
    recipient.client = SimpleNamespace(
        load_policy=AsyncMock(return_value=policy),
        state=AsyncMock(),
        request=AsyncMock(),
        authority_keys={"e" * 64: "key"},
    )
    recipient.access_pin = owner_access_pin(
        kind="workload_agent",
        image_digest="sha256:" + "d" * 64,
        code_sha256="c" * 64,
        root=root,
        config_id=config_id,
        peer_state_path=peers,
    )
    base = {
        "config_id": config_id,
        "user_id": "owner",
        "container_manifest_digest": "sha256:" + "d" * 64,
        "server_id": "server",
        "recipient_kind": "workload_agent",
        "issued_at": 1,
        "measurement_name": "cpu",
        "measurement_version": "1",
        "config_fingerprint": "1" * 64,
        "trust_set_fingerprint": "2" * 64,
        "code_sha256": "c" * 64,
    }
    with pytest.raises(OwnerAccessNotPinned):
        await recipient.release(
            base, subject_kind="secret_dek", subject_id="s", key_epoch=1
        )
    recipient.client.state.assert_not_awaited()
    recipient.client.request.assert_not_awaited()
    recipient.quote.assert_not_awaited()
    # The pinned owner key releases with its hash in the claims.
    write_owner_store_key(OWNER_KEY, root, config_id)
    installed = await recipient.access_pin(policy)
    assert installed == key_hash(OWNER_KEY)


def workload_recipient(*, image, pins, kind="workload_agent", code="c" * 64):
    from chutes_guest_common.custody_contracts import RecipientPolicy, RecipientSelector

    return RecipientPolicy(
        kind=kind,
        selectors=RecipientSelector(
            tee_type="tdx",
            measurement_name="cpu",
            measurement_version="1",
            config_fingerprint="1" * 64,
            trust_set_fingerprint="2" * 64,
            measurements={"mrtd": "3" * 96},
            image_digests=[image] if image else [],
            code_sha256s=[code] if kind == "workload_agent" else [],
        ),
        owner_bindings={"owner_access_key_sha256": pins} if pins else {},
        subjects=["s"],
    )


def test_pins_follow_matching_image_and_code_recipients():
    """The pin set is the union over the recipients whose image/code pins match the
    claims only; an empty image_digests list matches any image (a BYOVM recipient)."""
    from chutes_guest_common.owner_key_store import owner_access_pins

    image, other_image = "sha256:" + "d" * 64, "sha256:" + "e" * 64
    k1, k2, k3, k4, k5 = (f"{index}" * 64 for index in range(1, 6))
    policy = SimpleNamespace(
        recipients=[
            workload_recipient(image=image, pins=k1),
            workload_recipient(image=other_image, pins=k2),
            workload_recipient(image=image, pins=[k3, k1], code="f" * 64),
            workload_recipient(image=image, pins=[k4]),
            workload_recipient(image=None, pins=k5, kind="byovm_guest"),
            workload_recipient(image=image, pins=None),
        ]
    )
    assert owner_access_pins(
        policy, kind="workload_agent", image_digest=image, code_sha256="c" * 64
    ) == sorted([k1, k4])
    assert owner_access_pins(
        policy, kind="workload_agent", image_digest=image, code_sha256="f" * 64
    ) == sorted([k1, k3])
    assert owner_access_pins(policy, kind="byovm_guest", image_digest=other_image) == [
        k5
    ]
    assert owner_access_pins(policy, kind="storage_td", image_digest=image) == []


@pytest.mark.asyncio
async def test_pin_critical_section_never_blocks_the_event_loop(tmp_path):
    """A real PeerState flock held by a concurrent wg_peers._locked holder; the event
    loop keeps ticking while the pin waits in its worker thread, and the pin completes after
    the holder releases."""
    from chutes_agent import wg_peers
    from chutes_guest_common.owner_key_store import owner_access_pin
    from chutes_guest_common.wg_peer_state import PeerState

    root, config_id, peers = owner_store(tmp_path)
    policy = SimpleNamespace(policy_id=MOUNT_POLICY, recipients=[])
    held, release = asyncio.Event(), asyncio.Event()

    async def holder():
        async with wg_peers._locked(PeerState(peers)):
            held.set()
            await release.wait()

    holding = asyncio.create_task(holder())
    await held.wait()
    pin = asyncio.create_task(
        owner_access_pin(
            kind="workload_agent",
            image_digest="sha256:" + "d" * 64,
            code_sha256="c" * 64,
            root=root,
            config_id=config_id,
            peer_state_path=peers,
        )(policy)
    )
    ticks = 0
    for _ in range(20):
        await asyncio.sleep(0.01)
        ticks += 1
        assert not pin.done()
    assert ticks == 20
    release.set()
    await holding
    assert await asyncio.wait_for(pin, 5) is None


def test_provision_service_owner_store_write_is_refused_by_the_pin_file(tmp_path):
    """chutes-provision's owner-store writer (the one the placed /provision path calls) refuses
    an unpinned key while the pin file exists; the stored key is unchanged.
    """
    from chutes_provision import service
    from chutes_guest_common.owner_key_store import pin_owner_access, write_owner_store_key

    root, config_id, peers = owner_store(tmp_path)
    write_owner_store_key(OWNER_KEY, root, config_id, seed=True)
    pin_owner_access(
        root, config_id, [key_hash(OWNER_KEY)], policy_id=MOUNT_POLICY, peer_state_path=peers
    )
    with pytest.raises(PermissionError):
        service._write_owner_store_key(ATTACKER_KEY, root, config_id)
    assert (tmp_path / "owners" / config_id / "authorized_keys").read_text() == (
        OWNER_KEY + "\n"
    )


@pytest.mark.asyncio
async def test_byovm_provision_vm_keys_with_an_unpinned_key_after_pinning_is_refused(
    provisioned_app,  # noqa: F811 - the shared fixture
):
    """The BYOVM guest's provision_vm_keys path is refused after the release pinned
    the owner access key (here: a policy that pins no key)."""
    from chutes_provision.service import ProvisionRequest
    from fastapi import HTTPException
    from chutes_guest_common.owner_key_store import pin_owner_access

    app, peers, current, owner_dir, mint, _ = provisioned_app
    pin_owner_access(
        str(owner_dir.parent),
        current["lease_id"],
        [],
        policy_id=MOUNT_POLICY,
        peer_state_path=str(peers.path),
    )
    token, _ = mint()
    with pytest.raises(HTTPException) as caught:
        await app.state.provision_vm_keys(
            ProvisionRequest(ssh_authorized_key=ATTACKER_KEY), "Bearer " + token
        )
    assert caught.value.status_code == 500
    assert (owner_dir / "authorized_keys").read_text() == ""


# --- The pin record is per policy and monotone ---------------------------------------


def pin_record(tmp_path, config_id="config-1"):
    path = tmp_path / "owners" / config_id / "custody-access-pins.json"
    return json.loads(path.read_text())


def test_every_policy_that_proved_constrains_the_owner_key(tmp_path):
    """Re-pinning: on a keyless placement the customer's mount policy proves (pinning the owner
    key), then the launch policy proves (pinning the attacker key). The launch policy's set is added
    to the mount policy's, never replaces it, so /provision can install neither key (the two sets
    are disjoint): the attacker key is refused and the owner key too."""
    from chutes_guest_common.owner_key_store import pin_owner_access, write_owner_store_key

    root, config_id, peers = owner_store(tmp_path)
    assert (
        pin_owner_access(
            root, config_id, [key_hash(OWNER_KEY)], policy_id=MOUNT_POLICY, peer_state_path=peers
        )
        is None
    )
    assert (
        pin_owner_access(
            root,
            config_id,
            [key_hash(ATTACKER_KEY)],
            policy_id=LAUNCH_POLICY,
            peer_state_path=peers,
        )
        is None
    )
    assert pin_record(tmp_path) == {
        "version": 2,
        "policies": {MOUNT_POLICY: [key_hash(OWNER_KEY)], LAUNCH_POLICY: [key_hash(ATTACKER_KEY)]},
    }
    for key in (ATTACKER_KEY, OWNER_KEY):
        with pytest.raises(
            PermissionError, match="custody policy pins the owner access key"
        ):
            write_owner_store_key(key, root, config_id)
    assert (tmp_path / "owners" / config_id / "authorized_keys").read_text() == ""


def test_a_key_every_recorded_policy_pins_is_still_installable(tmp_path):
    """Two policies that both pin the owner key (and one of them another key): only the key in
    the intersection is installable."""
    from chutes_guest_common.owner_key_store import pin_owner_access, write_owner_store_key

    root, config_id, peers = owner_store(tmp_path)
    pin_owner_access(
        root,
        config_id,
        [key_hash(OWNER_KEY), key_hash(OTHER_KEY)],
        policy_id=MOUNT_POLICY,
        peer_state_path=peers,
    )
    pin_owner_access(
        root, config_id, [key_hash(OWNER_KEY)], policy_id=LAUNCH_POLICY, peer_state_path=peers
    )
    with pytest.raises(PermissionError):
        write_owner_store_key(OTHER_KEY, root, config_id)
    write_owner_store_key(OWNER_KEY, root, config_id)
    stored = tmp_path / "owners" / config_id / "authorized_keys"
    assert stored.read_text() == OWNER_KEY + "\n"


def test_a_proof_whose_policy_does_not_pin_the_installed_key_records_nothing(tmp_path):
    """With the owner key installed and pinned by the mount policy, a proof under the launch policy
    (which pins only the attacker key) is refused locally and leaves the record unchanged; the
    attacker key stays uninstallable and a key the mount policy pins still rotates."""
    from chutes_guest_common.owner_key_store import (
        OwnerAccessNotPinned,
        pin_owner_access,
        write_owner_store_key,
    )

    root, config_id, peers = owner_store(tmp_path)
    write_owner_store_key(OWNER_KEY, root, config_id, seed=True)
    pinned = [key_hash(OWNER_KEY), key_hash(OTHER_KEY)]
    pin_owner_access(root, config_id, pinned, policy_id=MOUNT_POLICY, peer_state_path=peers)
    before = pin_record(tmp_path)
    with pytest.raises(OwnerAccessNotPinned):
        pin_owner_access(
            root,
            config_id,
            [key_hash(ATTACKER_KEY)],
            policy_id=LAUNCH_POLICY,
            peer_state_path=peers,
        )
    assert (
        pin_record(tmp_path)
        == before
        == {
            "version": 2,
            "policies": {MOUNT_POLICY: sorted(pinned)},
        }
    )
    with pytest.raises(PermissionError):
        write_owner_store_key(ATTACKER_KEY, root, config_id)
    write_owner_store_key(OTHER_KEY, root, config_id)
    # The rotated key is one the mount policy pins: the mount policy proves again.
    assert pin_owner_access(
        root, config_id, pinned, policy_id=MOUNT_POLICY, peer_state_path=peers
    ) == key_hash(OTHER_KEY)


def test_a_key_outside_any_recorded_set_refuses_every_later_proof(tmp_path):
    """A key that reached authorized_keys outside the guard after the mount policy recorded its
    pins is refused at the next proof under any policy (here the launch policy, which pins that key
    itself), because the mount policy does not pin it.
    """
    from chutes_guest_common.owner_key_store import OwnerAccessNotPinned, pin_owner_access

    root, config_id, peers = owner_store(tmp_path)
    pin_owner_access(
        root, config_id, [key_hash(OWNER_KEY)], policy_id=MOUNT_POLICY, peer_state_path=peers
    )
    (tmp_path / "owners" / config_id / "authorized_keys").write_text(
        ATTACKER_KEY + "\n"
    )
    with pytest.raises(OwnerAccessNotPinned):
        pin_owner_access(
            root,
            config_id,
            [key_hash(ATTACKER_KEY)],
            policy_id=LAUNCH_POLICY,
            peer_state_path=peers,
        )
    assert pin_record(tmp_path)["policies"] == {MOUNT_POLICY: [key_hash(OWNER_KEY)]}


def test_a_policy_pin_set_only_narrows(tmp_path):
    """A later proof under the same policy intersects its recorded set: it never widens it."""
    from chutes_guest_common.owner_key_store import pin_owner_access, write_owner_store_key

    root, config_id, peers = owner_store(tmp_path)
    pin_owner_access(
        root,
        config_id,
        [key_hash(OWNER_KEY), key_hash(OTHER_KEY)],
        policy_id=MOUNT_POLICY,
        peer_state_path=peers,
    )
    pin_owner_access(
        root,
        config_id,
        [key_hash(OTHER_KEY), key_hash(ATTACKER_KEY)],
        policy_id=MOUNT_POLICY,
        peer_state_path=peers,
    )
    assert pin_record(tmp_path) == {
        "version": 2,
        "policies": {MOUNT_POLICY: [key_hash(OTHER_KEY)]},
    }
    for key in (OWNER_KEY, ATTACKER_KEY):
        with pytest.raises(PermissionError):
            write_owner_store_key(key, root, config_id)
    write_owner_store_key(OTHER_KEY, root, config_id)


@pytest.mark.parametrize(
    "document",
    [
        {"version": 1, "pins": ["1" * 64]},  # a single-set record of another version
        {"version": 2, "policies": {}},
        {"version": 2, "policies": {"A" * 64: []}},
        {"version": 2, "policies": {"a" * 64: ["1" * 63]}},
        {"version": 2, "policies": {"a" * 64: "1" * 64}},
        {"version": True, "policies": {"a" * 64: []}},
        {"version": 2, "policies": {"a" * 64: []}, "pins": []},
    ],
)
def test_malformed_policy_pin_records_refuse_every_write_and_pin(tmp_path, document):
    from chutes_guest_common.owner_key_store import pin_owner_access, write_owner_store_key

    root, config_id, peers = owner_store(tmp_path)
    (tmp_path / "owners" / config_id / "custody-access-pins.json").write_text(
        json.dumps(document)
    )
    with pytest.raises(PermissionError):
        write_owner_store_key(OWNER_KEY, root, config_id)
    with pytest.raises(PermissionError):
        pin_owner_access(
            root, config_id, [key_hash(OWNER_KEY)], policy_id=MOUNT_POLICY, peer_state_path=peers
        )


def test_pin_record_bounds_the_number_of_policies(tmp_path):
    from chutes_guest_common.owner_key_store import (
        MAX_ACCESS_POLICIES,
        OwnerAccessNotPinned,
        pin_owner_access,
    )

    root, config_id, peers = owner_store(tmp_path)
    for index in range(MAX_ACCESS_POLICIES):
        pin_owner_access(
            root,
            config_id,
            [key_hash(OWNER_KEY)],
            policy_id=f"{index:064x}",
            peer_state_path=peers,
        )
    with pytest.raises(OwnerAccessNotPinned, match="too many custody policies"):
        pin_owner_access(
            root,
            config_id,
            [key_hash(OWNER_KEY)],
            policy_id="f" * 64,
            peer_state_path=peers,
        )
    assert len(pin_record(tmp_path)["policies"]) == MAX_ACCESS_POLICIES
    with pytest.raises(ValueError, match="invalid custody policy id"):
        pin_owner_access(
            root,
            config_id,
            [key_hash(OWNER_KEY)],
            policy_id="F" * 64,
            peer_state_path=peers,
        )


@pytest.mark.asyncio
async def test_launch_policy_capability_request_cannot_repin_after_a_mount_release(
    monkeypatch, tmp_path
):
    """Through the real agent path: after the customer's mount policy pinned the owner key, an
    object_get capability request under the launch's custody policy (an attacker's authority
    pinning the attacker key) records its pins beside the mount policy's, so the /provision writer
    refuses the attacker key."""
    import hashlib

    from cryptography.hazmat.primitives.asymmetric import ed25519
    from chutes_guest_common import custody_client
    from chutes_guest_common.custody_client import CustodyAuthorityUnavailable
    from chutes_guest_common.custody_contracts import PolicyChain, RecipientPolicy
    from chutes_guest_common.custody_crypto import (
        derive_policy_id,
        document_value,
        key_id,
        public_pem,
        sign_document,
    )
    from chutes_guest_common.owner_key_store import write_owner_store_key

    image, code, victim = "sha256:" + "d" * 64, "c" * 64, "victim-user"

    def recipient_document(pinned):
        return {
            "kind": "workload_agent",
            "subjects": ["vol"],
            "read_subjects": ["vol"],
            "owner_bindings": {
                "owner_access_key_sha256": [key_hash(pinned)],
                "owner_connect": "true",
            },
            "selectors": {
                "tee_type": "tdx",
                "measurement_name": "cpu",
                "measurement_version": "1",
                "config_fingerprint": "1" * 64,
                "trust_set_fingerprint": "2" * 64,
                "measurements": {"mrtd": "3" * 96},
                "image_digests": [image],
                "code_sha256s": [code],
            },
        }

    signer, authority_key = (
        ed25519.Ed25519PrivateKey.generate(),
        ed25519.Ed25519PrivateKey.generate(),
    )
    ca_key = ec.generate_private_key(ec.SECP256R1())
    ca_name = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "attacker-ca")])
    now = datetime.now(timezone.utc)
    ca = (
        x509.CertificateBuilder()
        .subject_name(ca_name)
        .issuer_name(ca_name)
        .public_key(ca_key.public_key())
        .serial_number(2)
        .not_valid_before(now - timedelta(minutes=1))
        .not_valid_after(now + timedelta(hours=1))
        .sign(ca_key, hashes.SHA256())
    )
    locator = {
        "endpoint": "https://f.attacker.example",
        "ca_pem": ca.public_bytes(serialization.Encoding.PEM).decode(),
        "ca_sha256": hashlib.sha256(
            ca.public_bytes(serialization.Encoding.DER)
        ).hexdigest(),
        "key_ids": [key_id(authority_key)],
    }
    issued = int(now.timestamp())
    attacker_policy = {
        "schema": "chutes.custody-policy",
        "version": 1,
        "policy_id": derive_policy_id([key_id(signer)], victim),
        "owner_id": victim,
        "policy_generation": 1,
        "custody_mode": "customer",
        "authority": locator,
        "signers": {"key_ids": [key_id(signer)], "threshold": 1},
        "recovery": {"key_ids": [key_id(signer)], "threshold": 1},
        "recipients": [recipient_document(ATTACKER_KEY)],
        "support_log_access": True,
        "issued_at": issued - 1,
        "not_after": issued + 3600,
    }
    chain = PolicyChain(
        policies=[sign_document(attacker_policy, signer)],
        public_keys={key_id(signer): public_pem(signer)},
    )
    requests = []

    async def authority_answers_only_policy_and_identity(
        self, method, path, body=None, *, params=None
    ):
        requests.append(path)
        if path == "/policies":
            return document_value(chain)
        if path == "/identity":
            return {"public_keys": {key_id(authority_key): public_pem(authority_key)}}
        raise CustodyAuthorityUnavailable("the attacker's authority answers nothing else")

    monkeypatch.setattr(
        custody_client.CustodyAuthorityClient,
        "request",
        authority_answers_only_policy_and_identity,
    )
    root, config_id, peers = owner_store(tmp_path)
    cert_path, key_path = identity_files(tmp_path)
    runner = SimpleNamespace(
        server_id="server-1",
        registration_identity={**registration(), "measurement_name": "cpu"},
        config=SimpleNamespace(
            cert_path=cert_path,
            key_path=key_path,
            owner_store_root=root,
            wg_peer_state_path=peers,
        ),
    )
    launch = {
        "config_id": config_id,
        "user_id": victim,
        "chute_id": "chute-1",
        "job_id": None,
        "code_sha256": code,
        "container_manifest_digest": image,
        "ssh_enabled": True,
        "custody": {
            "authority": locator,
            "policy_id": attacker_policy["policy_id"],
            "policy_generation": 1,
        },
    }
    # (1) The customer's mount policy proves through the hook the mount release uses.
    mount_policy = SimpleNamespace(
        policy_id=MOUNT_POLICY,
        recipients=[RecipientPolicy.model_validate(recipient_document(OWNER_KEY))],
    )
    hook = custody_recipient.workload_access_pin(runner, launch, image)
    assert await hook(mount_policy) is None
    # (2) The agent's read-capability request under the launch's custody policy.
    assert (
        await custody_recipient.request_read_capability(
            runner, launch, "e" * 64, launch["custody"]
        )
        is False
    )
    assert "/policies" in requests and "/release/nonce" not in requests
    assert pin_record(tmp_path)["policies"] == {
        MOUNT_POLICY: [key_hash(OWNER_KEY)],
        attacker_policy["policy_id"]: [key_hash(ATTACKER_KEY)],
    }
    # (3) The /provision writer refuses the attacker key (and, the sets being disjoint, any key).
    with pytest.raises(PermissionError):
        write_owner_store_key(ATTACKER_KEY, root, config_id)
    assert (tmp_path / "owners" / config_id / "authorized_keys").read_text() == ""
