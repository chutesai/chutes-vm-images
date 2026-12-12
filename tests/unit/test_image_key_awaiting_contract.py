"""Owner-encrypted images: the guest facts the image-key unlock path relies on.

While a deploy waits for its owner's key, the runtime statement has the awaiting shape and names
the agent's certificate, which chutes-provision presents on 8444; a POST to ``/image-key`` over a
connection pinned to it releases the deploy. Synthetic keys; mocked quote hardware; no host paths.
"""

import asyncio
import hashlib
import json
import socket
import ssl
import sys
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
import uvicorn
from chutes_agent import runtime_statement as producer
from chutes_agent.config import AgentConfig
from chutes_attest.statement import cert_identity, validate_runtime_evidence
from cryptography import x509
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec
from chutes_guest_common import image_keys as handoff

from tests.unit.test_chute_runner_signed_body import harness_env  # noqa: F401
from tests.unit.test_encrypted_image_launch import (
    CONFIG_DIGEST,
    CONFIG_ID,
    REPOSITORY,
    EncryptedHarness,
    _claim,
    _encrypted_body,
    _pem,
    _until_awaiting,
)

_PROVISION_SRC = Path(__file__).resolve().parents[2] / "src" / "chutes-provision"
if str(_PROVISION_SRC) not in sys.path:
    sys.path.insert(0, str(_PROVISION_SRC))

from chutes_provision import service as provision_service  # noqa: E402
from chutes_provision.config import ProvisionConfig  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
ROLES = ROOT / "ansible" / "guest" / "roles"


@pytest.fixture(scope="module")
def owner_key():
    from cryptography.hazmat.primitives.asymmetric import rsa

    return rsa.generate_private_key(public_exponent=65537, key_size=3072)


@pytest.fixture
def quote_hardware(monkeypatch):
    from chutes_agent import registration

    from chutes_guest_services.providers import base

    provider = SimpleNamespace(
        get_quote=AsyncMock(
            return_value=b"synthetic SNP report, hardware not validated"
        ),
        last_cert_chain=b"synthetic chain",
    )
    monkeypatch.setattr(base, "detect_tee_type", lambda: "sev-snp")
    monkeypatch.setattr(base, "get_quote_provider", lambda tee: provider)
    monkeypatch.setattr(registration, "_maybe_vtpm_quote", AsyncMock(return_value=None))
    monkeypatch.setattr(producer, "dev_flags", lambda config: [])
    monkeypatch.setattr(producer, "NONCES", OrderedDict())
    monkeypatch.setattr(producer, "ADMISSION", asyncio.Semaphore(2))
    return provider


def _parked_harness(tmp_path, attested_identity, launch_signer):
    harness = EncryptedHarness(tmp_path, attested_identity, launch_signer)
    harness.runner.registration_identity = {
        "release_id": "release",
        "image_sha256": "e" * 64,
        "measurement_name": "shape",
        "measurement_version": "1.0.0",
    }
    if harness.runner.config.boot_generation is None:
        harness.runner.config.boot_generation = 1
    return harness


@pytest.mark.asyncio
async def test_the_awaiting_statement_has_the_awaiting_shape(
    harness_env,  # noqa: F811
    tmp_path,
    attested_identity,
    launch_signer,
    owner_key,
    quote_hardware,
):
    harness = _parked_harness(tmp_path, attested_identity, launch_signer)
    body = _encrypted_body(launch_signer, owner_key, job_id="job-1")
    deploy = asyncio.create_task(harness.deploy(body))
    await _until_awaiting(harness)
    assert harness.runner._lifecycle_lock.locked()
    nonce = "a" * 64
    try:
        result = await asyncio.wait_for(
            producer.collect_runtime_evidence(harness.runner, nonce, CONFIG_ID), 10
        )
    finally:
        harness.runner._image_keys.abort(CONFIG_ID)
        with pytest.raises(RuntimeError, match="ended while it awaited"):
            await deploy
    bundle = validate_runtime_evidence(result, nonce)
    statement = bundle.statement
    launch = harness.runner._verified_launch_identity(body)
    # The awaiting placeholders, exactly.
    assert statement.workload.instance_id == statement.workload.config_id == CONFIG_ID
    assert bundle.instance_id == CONFIG_ID
    assert statement.generation.workload_process_incarnation == "awaiting-image-key"
    assert statement.keys.e2e_pubkey is None
    _cert, agent_spki, agent_digest = cert_identity(attested_identity.cert_pem)
    assert statement.keys.agent_spki_sha256 == agent_spki
    assert statement.keys.serving_spki_sha256 == agent_spki
    assert statement.keys.serving_certificate_sha256 == agent_digest
    assert bundle.serving_certificate.encode() == attested_identity.cert_pem
    assert bundle.agent_certificate.encode() == attested_identity.cert_pem
    assert statement.posture.serving_key_is_agent_key is True
    assert statement.workload.image_encryption.model_dump() == {
        **_claim(owner_key),
        "key_state": "awaiting",
    }
    # Everything else is the signed launch's, as for a running placement.
    assert statement.workload.kind == "job"
    assert statement.workload.owner == launch["user_id"] == "owner-user"
    assert statement.workload.chute_id == launch["chute_id"]
    assert statement.workload.job_id == launch["job_id"] == "job-1"
    assert (
        statement.workload.container_manifest_digest
        == launch["container_manifest_digest"]
    )
    assert statement.workload.code_sha256 == launch["code_sha256"]
    assert statement.workload.validator_ss58 == launch["validator_ss58"]
    assert statement.workload.container_repository == REPOSITORY
    assert statement.generation.placement_generation == launch["placement_generation"]
    assert (
        statement.generation.enrollment_generation
        == harness.runner.config.enrollment_generation
    )
    assert statement.binding.report_data_protocol == "runtime-statement"
    assert (
        quote_hardware.get_quote.await_args.args[0]
        == statement.binding.report_data_nonce
    )
    assert statement.workload.image_encryption.config_digest == CONFIG_DIGEST
    # Nothing was pulled while the statement was produced.
    assert harness.pulls() == []


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


async def _peer_certificate(port: int) -> bytes:
    context = ssl.create_default_context()
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE
    _reader, writer = await asyncio.open_connection("127.0.0.1", port, ssl=context)
    try:
        return writer.get_extra_info("ssl_object").getpeercert(binary_form=True)
    finally:
        writer.close()
        await writer.wait_closed()


@pytest.mark.asyncio
async def test_8444_presents_the_certificate_the_awaiting_statement_names_and_takes_the_key(
    harness_env,  # noqa: F811
    tmp_path,
    attested_identity,
    launch_signer,
    owner_key,
    quote_hardware,
    monkeypatch,
):
    harness = _parked_harness(tmp_path, attested_identity, launch_signer)
    # chutes-provision as its run() starts it, with the agent's certificate environment.
    validator = tmp_path / "validator.pub"
    validator.write_bytes(
        ec.generate_private_key(ec.SECP256R1())
        .public_key()
        .public_bytes(
            serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
        )
    )
    for name, value in {
        "TLS_CERT_PATH": str(attested_identity.cert_path),
        "TLS_KEY_PATH": str(attested_identity.key_path),
        "CHUTES_VALIDATOR_PUBKEY": str(validator),
        "WG_PEER_STATE_PATH": str(tmp_path / "wg" / "peers.json"),
        "PROVISION_SENTINEL": str(tmp_path / "provision-sentinel"),
        "PROVISION_SECRETS_DIR": str(tmp_path / "provision-secrets"),
        "PROVISION_IMAGE_KEY_ROOT": str(harness.store.root),
    }.items():
        monkeypatch.setenv(name, value)
    real_store = handoff.ImageKeyStore
    # The hand-off root here is a plain directory; only the private-tmpfs check is replaced.
    monkeypatch.setattr(
        handoff,
        "ImageKeyStore",
        lambda path, **kwargs: real_store(path, require_private=False),
    )
    captured = {}
    monkeypatch.setattr(provision_service, "_mount_provision_state_tmpfs", lambda: None)
    monkeypatch.setattr(
        provision_service, "_resolve_server_id", lambda config: "server"
    )
    monkeypatch.setattr(
        provision_service,
        "uvicorn",
        SimpleNamespace(
            run=lambda app, **kwargs: captured.update(app=app, kwargs=kwargs)
        ),
    )
    provision_service.run()
    kwargs = captured["kwargs"]
    assert kwargs["ssl_certfile"] == str(attested_identity.cert_path)
    assert kwargs["ssl_keyfile"] == str(attested_identity.key_path)
    port = _free_port()
    server = uvicorn.Server(
        uvicorn.Config(
            captured["app"],
            **{**kwargs, "host": "127.0.0.1", "port": port, "log_level": "warning"},
        )
    )
    serving = asyncio.create_task(server.serve())
    deploy = asyncio.create_task(
        harness.deploy(_encrypted_body(launch_signer, owner_key))
    )
    try:
        while not server.started:
            await asyncio.sleep(0.01)
        await _until_awaiting(harness)
        result = await asyncio.wait_for(
            producer.collect_runtime_evidence(harness.runner, "b" * 64, CONFIG_ID), 10
        )
        keys = validate_runtime_evidence(result, "b" * 64).statement.keys
        presented = await _peer_certificate(port)
        spki = hashlib.sha256(
            x509.load_der_x509_certificate(presented)
            .public_key()
            .public_bytes(
                serialization.Encoding.DER,
                serialization.PublicFormat.SubjectPublicKeyInfo,
            )
        ).hexdigest()
        assert hashlib.sha256(presented).hexdigest() == keys.serving_certificate_sha256
        assert spki == keys.serving_spki_sha256 == keys.agent_spki_sha256
        # The owner's client pins TLS to that certificate and releases the key.
        pinned = ssl.create_default_context()
        pinned.check_hostname = False
        pinned.verify_mode = ssl.CERT_NONE
        async with httpx.AsyncClient(
            verify=pinned, base_url=f"https://127.0.0.1:{port}"
        ) as client:
            response = await client.post(
                "/image-key",
                content=json.dumps(
                    {"config_id": CONFIG_ID, "private_key_pem": _pem(owner_key)}
                ),
                headers={"Content-Type": "application/json"},
            )
            stream = response.extensions["network_stream"]
            peer = stream.get_extra_info("ssl_object").getpeercert(binary_form=True)
        assert hashlib.sha256(peer).hexdigest() == keys.serving_certificate_sha256
        assert (response.status_code, response.json()) == (202, {"status": "accepted"})
        assert (await asyncio.wait_for(deploy, 10))["status"] == "deployed"
        (pull,) = harness.pulls()
        assert "--decryption-key" in pull
    finally:
        harness.runner._image_keys.abort()
        if not deploy.done():
            deploy.cancel()
        await asyncio.gather(deploy, return_exceptions=True)
        server.should_exit = True
        await serving


def test_both_services_read_the_same_measured_certificate_file():
    default = "/etc/attestation-service/certs/server.crt"
    assert AgentConfig.model_fields["cert_path"].default == default
    assert ProvisionConfig.model_fields["tls_cert_path"].default == default
    assert AgentConfig.model_fields["cert_path"].alias == "TLS_CERT_PATH"
    assert ProvisionConfig.model_fields["tls_cert_path"].alias == "TLS_CERT_PATH"
    assert (
        AgentConfig.model_fields["key_path"].default
        == ProvisionConfig.model_fields["tls_key_path"].default
    )
    for env_file in (
        ROLES / "chutes-agent" / "files" / "agent.env",
        ROLES / "chutes-provision" / "files" / "provision.env",
    ):
        text = env_file.read_text(encoding="utf-8")
        assert "TLS_CERT_PATH" not in text and "TLS_KEY_PATH" not in text, env_file
    allowlist = (
        ROLES / "chutes-config-volume" / "files" / "apply-config-volume.sh"
    ).read_text(encoding="utf-8")
    assert "TLS_CERT_PATH" not in allowlist and "TLS_KEY_PATH" not in allowlist
    # One self-signed certificate per boot, generated in the guest (attestation-service-init).
    setup = (
        ROLES / "attestation-service" / "files" / "service-init" / "setup-tls-certs.sh"
    ).read_text(encoding="utf-8")
    assert 'CERT_CRT="${CERT_DIR}/server.crt"' in setup
    assert 'CERT_DIR="/etc/attestation-service/certs"' in setup
