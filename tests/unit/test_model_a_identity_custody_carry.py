"""The measured agent keeps the GCP TDX enrollment's validator-signed identity token and attaches
it to both custody requests, where the customer's custody authority verifies it.

The token is kept apart from the enrollment state, which chutes-provision reads with a 4096-byte
bound; a request without a token keeps its exact wire form (the field absent, never null).
"""

import asyncio
import base64
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from chutes_agent import custody_recipient as agent_custody
from chutes_agent import registration
from chutes_provision import service as provision_service
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID
from chutes_guest_common.custody_client import CustodyAuthorityUnavailable
from chutes_guest_common.custody_contracts import (
    GCP_TDX_OWNER,
    CustodyPolicyV1,
    CustodyReleaseRequestV1,
    CustodyRequesterRequestV1,
)
from chutes_guest_common.custody_crypto import canonical_bytes
from chutes_guest_common.custody_recipient import AttestedCustodyRecipient

FIXTURE = json.loads(
    (
        Path(__file__).resolve().parents[1] / "fixtures" / "model_a_identity_v1.json"
    ).read_text(encoding="ascii")
)
TOKEN = FIXTURE["vectors"]["match"]["token"]
CLAIMS = FIXTURE["vectors"]["match"]["claims"]
SERVER = CLAIMS["server_id"]
POLICY = "a" * 64


def _identity(**extra):
    """The validator's identity answer for a bound GCP TDX enrollment."""
    return {
        "server_id": SERVER,
        "enrollment_generation": 1,
        "attested_spki_sha256": CLAIMS["attested_spki_sha256"],
        "provider_identity_assurance": "unassured",
        "runtime_platform": {
            "tee_type": "tdx",
            "provider": "gcp",
            "deployment_model": "model-a",
            "release_id": CLAIMS["release_id"],
            "release_target_sha256": None,
            "measurement_name": CLAIMS["measurement_name"],
            "image_sha256": CLAIMS["image_sha256"],
            "image_version": "1.14.0",
            "profile_id": CLAIMS["measurement_name"],
        },
        **extra,
    }


REGISTRATION = {
    "server_id": SERVER,
    "owner_hotkey": "5" + "F" * 47,
    "measurement_version": "1.14.0-tdx-4vcpu",
    "measurement_name": CLAIMS["measurement_name"],
    "measurement_config_fingerprint": "1" * 64,
    "trust_set_fingerprint": "2" * 64,
    "revocation_status": {"pck": "good"},
    "benchmark_score": 1234.5,
    "verified_at": "2026-10-10T20:00:00+00:00",
    "status": "registered",
    "luks_quote_nonce": None,
    "image_sha256": None,
    "release_id": None,
}


def _paths(tmp_path):
    return str(tmp_path / "model-a-registration.json"), str(
        tmp_path / "model-a-identity.jws"
    )


# --- the agent keeps the token apart from the enrollment state -----------------------------------


def test_the_token_is_kept_apart_from_the_enrollment_state(tmp_path):
    state_path, token_path = _paths(tmp_path)
    registration.save_model_a_enrollment(
        _identity(model_a_identity=TOKEN),
        REGISTRATION,
        state_path=state_path,
        token_path=token_path,
    )
    state = Path(state_path).read_bytes()
    # The state is exactly the identity answer without the token.
    assert (
        state
        == json.dumps({**_identity(), "registration_response": REGISTRATION}).encode()
    )
    assert b"model_a_identity" not in state and TOKEN.encode() not in state
    assert Path(token_path).read_text("ascii") == TOKEN
    assert os.stat(token_path).st_mode & 0o777 == 0o600
    assert os.stat(state_path).st_mode & 0o777 == 0o600
    assert registration.read_model_a_identity_token(token_path) == TOKEN
    # chutes-provision's guest-ops binding reads the state within its 4096-byte bound.
    assert (
        json.loads(provision_service._read_regular_file(state_path, 4096))["server_id"]
        == SERVER
    )


def test_a_state_holding_the_token_stays_within_the_provision_bound(
    tmp_path,
):
    """An agent that writes the whole identity answer, the token included, into
    model-a-registration.json (``json.dump({**identity, "registration_response": result})``)
    stays within chutes-provision's 4096-byte read bound, even with the longest labels the
    validator mints (128 characters for the measurement name and the release id) in the token,
    the platform and the registration answer."""
    label, release = "m" * 128, "r" * 128
    header, payload, signature = TOKEN.split(".")
    claims = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
    assert {"measurement_name", "release_id"} <= set(claims)
    claims.update(measurement_name=label, release_id=release)
    long_payload = base64.urlsafe_b64encode(
        json.dumps(claims, separators=(",", ":")).encode()
    )
    token = ".".join((header, long_payload.rstrip(b"=").decode(), signature))
    identity = _identity(model_a_identity=token)
    identity["runtime_platform"].update(
        measurement_name=label,
        profile_id=label,
        release_id=release,
        release_target_sha256="f" * 64,
    )
    answer = {
        **REGISTRATION,
        "measurement_name": label,
        "release_id": release,
        "image_sha256": "e" * 64,
    }
    state = tmp_path / "model-a-registration.json"
    state.write_text(json.dumps({**identity, "registration_response": answer}))
    assert state.stat().st_size <= 4096, state.stat().st_size
    read = json.loads(provision_service._read_regular_file(str(state), 4096))
    assert read["server_id"] == SERVER and read["model_a_identity"] == token


@pytest.mark.parametrize(
    "value",
    [None, "", "x", 1, "a.b", "a.b.c.d", "a.b.c ", "a." + "b" * 8192 + ".c", "a.bé.c"],
    ids=[
        "absent",
        "empty",
        "word",
        "int",
        "two",
        "four",
        "space",
        "oversize",
        "non-ascii",
    ],
)
def test_a_malformed_or_absent_token_leaves_no_token_file(tmp_path, value):
    state_path, token_path = _paths(tmp_path)
    Path(token_path).write_text(TOKEN, "ascii")  # an earlier enrollment's token
    identity = _identity() if value is None else _identity(model_a_identity=value)
    registration.save_model_a_enrollment(
        identity, REGISTRATION, state_path=state_path, token_path=token_path
    )
    assert not Path(token_path).exists()
    assert b"model_a_identity" not in Path(state_path).read_bytes()
    assert registration.read_model_a_identity_token(token_path) is None


def test_the_saved_token_is_read_bounded_and_checked(tmp_path):
    path = tmp_path / "model-a-identity.jws"
    assert registration.read_model_a_identity_token(str(path)) is None
    path.write_bytes(b"a." + b"b" * registration.MAX_MODEL_A_IDENTITY_BYTES + b".c")
    assert registration.read_model_a_identity_token(str(path)) is None
    path.write_bytes(b"\xff.a.b")
    assert registration.read_model_a_identity_token(str(path)) is None
    path.write_bytes(TOKEN.encode())
    assert registration.read_model_a_identity_token(str(path)) == TOKEN


def test_only_a_model_a_tdx_enrollment_carries_the_token(monkeypatch, tmp_path):
    _, token_path = _paths(tmp_path)
    Path(token_path).write_text(TOKEN, "ascii")
    monkeypatch.setattr(registration, "MODEL_A_IDENTITY_TOKEN_PATH", token_path)
    enrolled = SimpleNamespace(config=SimpleNamespace(model_a_enrolled=True))
    assert agent_custody.model_a_identity_for(enrolled, "tdx") == TOKEN
    assert agent_custody.model_a_identity_for(enrolled, "sev-snp") is None
    other = SimpleNamespace(config=SimpleNamespace(model_a_enrolled=False))
    assert agent_custody.model_a_identity_for(other, "tdx") is None
    Path(token_path).unlink()
    assert agent_custody.model_a_identity_for(enrolled, "tdx") is None


def _certificate(tmp_path):
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "test-only-workload")])
    now = datetime.now(timezone.utc)
    certificate = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(1)
        .not_valid_before(now - timedelta(minutes=1))
        .not_valid_after(now + timedelta(minutes=5))
        .sign(key, hashes.SHA256())
    )
    cert_path, key_path = tmp_path / "tls.crt", tmp_path / "tls.key"
    cert_path.write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    return str(cert_path), str(key_path)


@pytest.mark.parametrize(
    ("tee", "enrolled", "carried"),
    [("tdx", True, True), ("tdx", False, False), ("sev-snp", True, False)],
)
def test_the_workload_recipients_evidence_attaches_the_token(
    monkeypatch, tmp_path, tee, enrolled, carried
):
    import chutes_guest_services.providers.base as providers

    _, token_path = _paths(tmp_path)
    Path(token_path).write_text(TOKEN, "ascii")
    monkeypatch.setattr(registration, "MODEL_A_IDENTITY_TOKEN_PATH", token_path)
    provider = SimpleNamespace(get_quote=AsyncMock(return_value=b"test-only-quote"))
    monkeypatch.setattr(providers, "detect_tee_type", lambda: tee)
    monkeypatch.setattr(providers, "get_quote_provider", lambda kind: provider)
    monkeypatch.setattr(registration, "_maybe_vtpm_quote", AsyncMock(return_value=None))
    cert_path, key_path = _certificate(tmp_path)
    runner = SimpleNamespace(
        config=SimpleNamespace(
            model_a_enrolled=enrolled,
            cert_path=cert_path,
            key_path=key_path,
            owner_store_root=str(tmp_path / "owners"),
            wg_peer_state_path=str(tmp_path / "peers.json"),
        )
    )
    descriptor = {
        "authority": {
            "endpoint": "https://custody.example",
            "ca_sha256": "a" * 64,
            "ca_pem": "test-only-ca",
            "key_ids": ["e" * 64],
        },
        "policy_id": POLICY,
        "policy_generation": 1,
    }
    launch = {"config_id": "config", "code_sha256": "c" * 64}
    recipient = asyncio.run(
        agent_custody.workload_recipient(
            runner, launch, "sha256:" + "d" * 64, descriptor
        )
    )
    evidence = asyncio.run(recipient.quote("0" * 64))
    assert evidence["tee_type"] == tee
    assert evidence.get("model_a_identity") == (TOKEN if carried else None)
    assert ("model_a_identity" in evidence) is carried


# --- chutes-guest-common attaches it to both requests, absent never null -------------------------


def _recipient(evidence):
    """AttestedCustodyRecipient's request composition without HTTP or hardware."""
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "test-only-workload")])
    now = datetime.now(timezone.utc)
    certificate = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(1)
        .not_valid_before(now - timedelta(minutes=1))
        .not_valid_after(now + timedelta(minutes=5))
        .sign(key, hashes.SHA256())
    )
    value = object.__new__(AttestedCustodyRecipient)
    value.policy_generation = 2
    value.key = key
    value.cert_pem = certificate.public_bytes(serialization.Encoding.PEM).decode()
    value.quote = AsyncMock(return_value=evidence)
    value.access_pin = None
    nonce = {
        "policy_id": POLICY,
        "policy_generation": 2,
        "custody_epoch": 3,
        "nonce": "b" * 64,
        "expires_at": int(now.timestamp()) + 60,
    }
    value.client = SimpleNamespace(
        load_policy=AsyncMock(
            return_value=SimpleNamespace(
                policy_id=POLICY, policy_generation=2, owner_id="owner"
            )
        ),
        state=AsyncMock(
            return_value=(
                SimpleNamespace(custody_epoch=3, committed_at=int(now.timestamp())),
                {},
            )
        ),
        request=AsyncMock(return_value=nonce),
        verify_signed=lambda v: v,
        authority_keys={"e" * 64: "published-key"},
    )
    return value


def _claims():
    return {
        "config_id": "config",
        "user_id": "owner",
        "server_id": SERVER,
        "container_manifest_digest": "sha256:" + "d" * 64,
        "recipient_kind": "workload_agent",
        "issued_at": 1,
        "measurement_name": CLAIMS["measurement_name"],
        "measurement_version": "1.14.0-tdx-4vcpu",
        "config_fingerprint": "c" * 64,
        "trust_set_fingerprint": "d" * 64,
        "code_sha256": "c" * 64,
    }


EVIDENCE = {
    "quote": "dGVzdC1vbmx5",
    "tee_type": "tdx",
    "snp_cert_chain": None,
    "vtpm_quote": None,
}


@pytest.mark.parametrize("token", [None, TOKEN], ids=["without", "with"])
def test_both_requests_carry_the_token_only_when_held(token):
    evidence = dict(EVIDENCE, **({} if token is None else {"model_a_identity": token}))
    release = _recipient(evidence)
    _, _, _, request = asyncio.run(
        release._proof(
            _claims(), subject_kind="secret_dek", subject_id="secret", key_epoch=1
        )
    )
    assert isinstance(request, CustodyReleaseRequestV1)
    assert request.model_a_identity == token
    wire = json.loads(canonical_bytes(request))
    assert ("model_a_identity" in wire) is (token is not None)
    assert wire.get("model_a_identity") == token
    # Without a token the field set has no identity field, so an authority that does not know
    # the field admits it.
    expected = {
        "commitment",
        "recipient_pub",
        "recipient_claims",
        "quote",
        "tee_type",
        "attested_cert",
        "attested_spki_sha256",
        "snp_cert_chain",
        "vtpm_quote",
    }
    assert set(wire) == expected | ({"model_a_identity"} if token else set())

    requester = _recipient(evidence)
    requester.client.request = AsyncMock(
        side_effect=[
            {
                "policy_id": POLICY,
                "policy_generation": 2,
                "custody_epoch": 3,
                "nonce": "b" * 64,
                "expires_at": int(datetime.now(timezone.utc).timestamp()) + 60,
            },
            {"capabilities": []},
        ]
    )
    # The answer names no capability: refused, after the request was sent.
    with pytest.raises(
        CustodyAuthorityUnavailable, match="invalid requester capability"
    ):
        asyncio.run(
            requester.request_capability(
                _claims(), requester_spki_sha256="f" * 64, operations=["object_get"]
            )
        )
    sent = requester.client.request.await_args_list[-1].args[2]
    assert isinstance(sent, CustodyRequesterRequestV1)
    assert sent.model_a_identity == token
    assert ("model_a_identity" in json.loads(canonical_bytes(sent))) is (
        token is not None
    )


def test_an_opted_in_policy_parses_in_the_agents_contract_copy():
    """The agent's copy of the custody-policy contract parses a recipient that opts in to the
    GCP TDX owner identity check (``identity_key_ids``)."""
    measurements = {
        "mrtd": "5" * 96,
        "rtmr0": "6" * 96,
        "rtmr1": "7" * 96,
        "rtmr2": "8" * 96,
        "rtmr3": "9" * 96,
        GCP_TDX_OWNER: {"identity_key_ids": list(FIXTURE["keys"]["anchored_key_ids"])},
    }
    policy = CustodyPolicyV1.model_validate(
        {
            "schema": "chutes.custody-policy",
            "version": 1,
            "policy_id": POLICY,
            "owner_id": "owner",
            "policy_generation": 1,
            "custody_mode": "customer",
            "authority": {
                "endpoint": "https://custody.example",
                "ca_sha256": "a" * 64,
                "ca_pem": "x",
                "key_ids": ["b" * 64],
            },
            "signers": {"key_ids": ["c" * 64], "threshold": 1},
            "recovery": {"key_ids": ["c" * 64], "threshold": 1},
            "recipients": [
                {
                    "kind": "workload_agent",
                    "selectors": {
                        "tee_type": "tdx",
                        "measurement_name": "m",
                        "measurement_version": "1",
                        "config_fingerprint": "1" * 64,
                        "trust_set_fingerprint": "2" * 64,
                        "measurements": measurements,
                        "image_digests": ["sha256:" + "3" * 64],
                        "code_sha256s": ["4" * 64],
                    },
                    "subjects": ["s"],
                }
            ],
            "issued_at": 1,
            "not_after": 2,
        }
    )
    assert policy.recipients[0].selectors.measurements[GCP_TDX_OWNER] == {
        "identity_key_ids": FIXTURE["keys"]["anchored_key_ids"]
    }
