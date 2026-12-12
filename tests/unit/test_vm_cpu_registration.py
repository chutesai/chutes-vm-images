"""CPU owner registration passes verified custody into the real agent validator."""

import base64
import os

import pytest
from chutes_agent import registration
from chutes_agent.config import AgentConfig
from chutes_vm_guest import service


class RegistrationReached(Exception):
    """Stop before network or later guest service setup."""


@pytest.mark.asyncio
@pytest.mark.parametrize("tee", ["tdx", "sev-snp"])
@pytest.mark.parametrize("ambient_id", [None, "ambient-wrong-reservation"])
async def test_cpu_owner_registration_uses_verified_reservation_id(
    monkeypatch, tmp_path, tee, ambient_id
):
    for name in tuple(os.environ):
        if name.startswith(("CHUTES_", "TLS_")):
            monkeypatch.delenv(name)
    # Ambient placement state must never replace the signed CPU reservation.
    if ambient_id is not None:
        monkeypatch.setenv("CHUTES_RESERVATION_ID", ambient_id)
    ca = tmp_path / "validator-ca.pem"
    ca.touch()
    claims = {
        "schema": "chutes.td-launch-reservation",
        "version": 4,
        "role": "vm",
        "compute_type": "cpu",
        "reservation_id": "00000000-0000-4000-8000-000000000001",
        "server_id": "vm-test",
        "launch_nonce": base64.b64encode(b"n" * 32).decode(),
        "release_target_sha256": "a" * 64,
        "boot_generation": 2,
        "image_sha256": "b" * 64,
        "image_version": "test",
        "profile_id": "owner-" + tee,
        "tee_type": tee,
    }
    instance = service.VmService(
        {
            "managed_control_url": "https://control.example",
            "api_ca_path": str(ca),
        },
        {
            "claims": claims,
            "mounts": [],
            "launch_reservation": claims["reservation_id"] + ".test",
            "envelope": {"claims_sha256": "c" * 64},
            "endpoints": {},
        },
    )
    identity = service.generate_identity
    monkeypatch.setattr(
        service,
        "generate_identity",
        lambda _directory, server_id: identity(tmp_path / "identity", server_id),
    )
    stages, configs = [], []
    monkeypatch.setattr(service, "startup_status", stages.append)

    async def register_once(config, *_):
        configs.append(config)
        raise RegistrationReached

    monkeypatch.setattr(registration, "register_once", register_once)
    with pytest.raises(RegistrationReached):
        await instance.register()
    assert stages == ["service.identity", "service.register"]
    assert len(configs) == 1
    config = configs[0]
    assert isinstance(config, AgentConfig)
    assert config.compute_type == "cpu"
    assert config.reservation_id == claims["reservation_id"]
    assert config.launch_reservation == claims["reservation_id"] + ".test"
    assert config.reservation_sha256 == "c" * 64
    assert config.launch_profile_id == claims["profile_id"]
    assert config.boot_generation == claims["boot_generation"]
    assert config.ca_path == str(ca)
    assert not config.send_client_cert_header
