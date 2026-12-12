"""GPU owner-VM provisioning: a token's placement binding (GPU lease, VM, artifact and boot identity)
must equal the placed one; any other token is refused without consuming its jti."""

import copy
import json
import time
from uuid import uuid4

import httpx
import jwt
import pytest
from chutes_provision.config import ProvisionConfig
from chutes_provision.service import ProvisionRequest, build_app
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec, ed25519
from fastapi import HTTPException
from chutes_guest_common.wg_peer_state import (
    PeerState,
    empty_state,
    placement_rejection,
    valid_placement_binding,
)


def binding(spki):
    return {
        "schema": "chutes.vm-placement.v2",
        "compute_type": "gpu",
        "server_id": "gpu-vm-process",
        "vm_id": "00000000-0000-4000-8000-000000000001",
        "artifact_id": "00000000-0000-4000-8000-000000000002",
        "launch_generation": 7,
        "mount_declarations_sha256": "a" * 64,
        "lease_id": "00000000-0000-4000-8000-000000000003",
        "lease_generation": 3,
        "host_boot_generation": 9,
        "process_incarnation": "00000000-0000-4000-8000-000000000004",
        "cert_spki_sha256": spki,
    }


def consumed(peers):
    """The consumed-jti registry beside the peer map (persisted for the boot)."""
    path = peers.path.parent / "consumed-jtis.json"
    return json.loads(path.read_text())["jtis"] if path.exists() else {}


def state_for(current):
    return {
        **empty_state(),
        "interface_ready": True,
        "placed_at": int(time.time()) - 1,
        "placed_config_id": current["lease_id"],
        "placed_generation": current["launch_generation"],
        "placement_binding": current,
    }


@pytest.fixture
def provisioned_app(tmp_path, attested_identity, monkeypatch):
    from chutes_provision import service

    current = binding(attested_identity.spki_sha256)
    owner_dir = tmp_path / "owners" / current["lease_id"]
    owner_dir.mkdir(parents=True)
    (owner_dir / "authorized_keys").touch()
    public_path = tmp_path / "wg-public"
    public_path.write_text("SERVERPUB=\n")
    config = ProvisionConfig(
        CHUTES_SERVER_ID=current["server_id"],
        PROVISION_WORKLOAD_ONLY=True,
        TLS_CERT_PATH=str(attested_identity.cert_path),
        WG_PEER_STATE_PATH=str(tmp_path / "peers.json"),
        WG_PUBKEY_PATH=str(public_path),
        PROVISION_OWNER_STORE_ROOT=str(tmp_path / "owners"),
        PROVISION_OWNER_SECRETS_ROOT=str(tmp_path / "jobssh"),
        PROVISION_SENTINEL=str(tmp_path / "guest-sentinel"),
    )
    peers = PeerState(config.wg_peer_state_path)
    with peers.lock():
        peers.save(state_for(current))
    signer = ec.generate_private_key(ec.SECP256R1())
    public = signer.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
    )
    app = build_app(config, public.decode())

    def mint(*, change_binding=None, **extra):
        claims = {
            "iss": "chutes",
            "iat": int(time.time()),
            "exp": int(time.time()) + 120,
            "jti": str(uuid4()),
            "purpose": "provision",
            "scope": "workload_owner",
            "server_id": current["server_id"],
            "config_id": current["lease_id"],
            "placement_generation": current["launch_generation"],
            "placement_binding": {**current, **(change_binding or {})},
            **extra,
        }
        return jwt.encode(claims, signer, algorithm="ES256"), claims["jti"]

    def forbid_guest_account(*_args, **_kwargs):
        pytest.fail("owner provisioning attempted to modify a guest login account")

    monkeypatch.setattr(service, "_write_authorized_key", forbid_guest_account)
    monkeypatch.setattr(service, "_wg_show", lambda *_: "")
    installed = []
    monkeypatch.setattr(service, "_wg_set_peer", lambda *args: installed.append(args))
    yield app, peers, current, owner_dir, mint, installed


def test_gpu_vm_state_round_trip_binds_real_lease_and_vm_generation(tmp_path):
    current = binding("b" * 64)
    assert valid_placement_binding(current)
    peers = PeerState(tmp_path / "peers.json")
    document = state_for(current)
    with peers.lock():
        peers.save(document)
        assert peers.load() == document
    for changes in (
        {"placed_config_id": current["vm_id"]},
        {"placed_generation": current["lease_generation"]},
        {"placed_generation": None},
    ):
        with pytest.raises(ValueError):
            peers.save({**document, **changes})


@pytest.mark.parametrize(
    "changes",
    [
        {"compute_type": "cpu"},
        {"config_id": "alias"},
        {"reservation_id": "alias"},
        {"launch_generation": True},
        {"lease_generation": 0},
        {"host_boot_generation": "9"},
        {"vm_id": "00000000000040008000000000000001"},
        {"artifact_id": None},
        {"lease_id": "not-a-lease"},
        {"process_incarnation": "not-a-process"},
        {"mount_declarations_sha256": "A" * 64},
        {"cert_spki_sha256": "b" * 63},
        {"server_id": "../other"},
    ],
)
def test_gpu_vm_binding_rejects_noncanonical_or_ambiguous_authority(changes):
    assert not valid_placement_binding({**binding("b" * 64), **changes})


@pytest.mark.parametrize(
    "changes",
    [
        {"vm_id": "00000000-0000-4000-8000-000000000005"},
        {"artifact_id": "00000000-0000-4000-8000-000000000005"},
        {"lease_id": "00000000-0000-4000-8000-000000000005"},
        {"process_incarnation": "00000000-0000-4000-8000-000000000005"},
        {"launch_generation": 6},
        {"lease_generation": 2},
        {"host_boot_generation": 8},
        {"mount_declarations_sha256": "c" * 64},
        {"cert_spki_sha256": "d" * 64},
        {"server_id": "another-process"},
    ],
)
@pytest.mark.asyncio
async def test_gpu_vm_stale_authority_cannot_consume_or_provision(
    provisioned_app, changes
):
    app, peers, _, owner_dir, mint, _ = provisioned_app
    token, jti = mint(change_binding=changes)
    before = peers.load()
    with pytest.raises(HTTPException) as error:
        await app.state.provision_vm_keys(ProvisionRequest(), "Bearer " + token)
    assert error.value.status_code == 401
    assert jti not in consumed(peers)
    assert peers.load() == before
    assert not (owner_dir / ".provisioned").exists()
    assert (owner_dir / "authorized_keys").read_bytes() == b""


@pytest.mark.asyncio
async def test_gpu_vm_one_shot_keys_preserve_owner_reconnect(provisioned_app):
    app, peers, current, owner_dir, mint, installed = provisioned_app
    token, _ = mint()
    result = await app.state.provision_vm_keys(ProvisionRequest(), "Bearer " + token)
    assert result["placement_binding"] == current
    assert result["placed_config_id"] == current["lease_id"]
    assert result["placement_generation"] == 7
    assert (owner_dir / ".provisioned").is_file()
    with pytest.raises(HTTPException) as replay:
        await app.state.provision_vm_keys(ProvisionRequest(), "Bearer " + token)
    assert replay.value.status_code == 409
    headers = {"Authorization": "Bearer " + token}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="https://guest"
    ) as client:
        body = {"client_pubkey": "AQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQE="}
        response = await client.post("/wg/peer", json=body, headers=headers)
        assert response.status_code == 200
        retry = await client.post("/wg/peer", json=body, headers=headers)
        assert retry.status_code == 200
        assert retry.json() == response.json()
    assert len(installed) == 2
    assert len(peers.load()["peers"]) == 1


@pytest.mark.asyncio
async def test_gpu_vm_initial_ssh_key_stays_in_lease_owned_store(provisioned_app):
    app, _, current, owner_dir, mint, _ = provisioned_app
    public = (
        ed25519.Ed25519PrivateKey.generate()
        .public_key()
        .public_bytes(
            serialization.Encoding.OpenSSH, serialization.PublicFormat.OpenSSH
        )
        .decode()
    )
    token, _ = mint()
    result = await app.state.provision_vm_keys(
        ProvisionRequest(ssh_authorized_key=public), "Bearer " + token
    )
    assert result["placed_config_id"] == current["lease_id"]
    assert (owner_dir / "authorized_keys").read_text() == public + "\n"
    assert (owner_dir / ".provisioned").is_file()
    assert not (owner_dir.parent.parent / "guest-sentinel").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "extra", [{"scope": "guest_ops"}, {"placement_generation": 3}, {"config_id": None}]
)
async def test_gpu_vm_wrong_outer_authority_never_provisions(provisioned_app, extra):
    app, peers, _, owner_dir, mint, _ = provisioned_app
    token, jti = mint(**extra)
    with pytest.raises(HTTPException) as error:
        await app.state.provision_vm_keys(ProvisionRequest(), "Bearer " + token)
    assert error.value.status_code == 401
    assert jti not in consumed(peers)
    assert not (owner_dir / ".provisioned").exists()


def test_gpu_vm_binding_does_not_accept_boolean_integer_equality():
    current = {**binding("b" * 64), "launch_generation": 1}
    state = state_for(current)
    claims = {
        "iat": int(time.time()),
        "scope": "workload_owner",
        "config_id": current["lease_id"],
        "placement_generation": 1,
        "placement_binding": copy.deepcopy(current),
    }
    assert placement_rejection(claims, state, 60) is None
    claims["placement_binding"]["launch_generation"] = True
    assert placement_rejection(claims, state, 60) is not None
