"""The guest's side of the validator's key API: registered identity and certificate-bound LUKS
capabilities."""

import hashlib
import importlib
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from pydantic import ValidationError

_ROOT = Path(__file__).resolve().parents[2]
_CHUTES_AGENT_SRC = _ROOT / "src" / "chutes-agent"
if str(_CHUTES_AGENT_SRC) not in sys.path:
    sys.path.insert(0, str(_CHUTES_AGENT_SRC))

registration = importlib.import_module("chutes_agent.registration")
volume_setup = importlib.import_module("chutes_storage_node.volume_setup")
StorageNodeConfig = importlib.import_module(
    "chutes_storage_node.config"
).StorageNodeConfig

HOTKEY = "5FContractOwner"
NONCE = "a" * 64
CERT_HASH = "b" * 64
SERVER_ID = "chute-stor1234"
CONFIG_FINGERPRINT = "c" * 64
TRUST_FINGERPRINT = "d" * 64


def test_launch_reservation_commitment_is_bound_into_hardware_attestation_nonce():
    commitment = {
        "schema": "chutes.td-quote-commitment",
        "version": 1,
        "reservation_sha256": "1" * 64,
        "launch_nonce": "bm5ubm5ubm5ubm5ubm5ubm5ubm5ubm5ubm5ubm5ubm4=",
        "attested_spki_sha256": CERT_HASH,
        "release_target_sha256": "2" * 64,
        "boot_generation": 1,
    }
    # The registration tag over nonce || sha256(canonical(commitment)).
    from chutes_guest_common.report_data_tags import report_data_nonce

    expected = report_data_nonce(
        "registration",
        NONCE,
        hashlib.sha256(registration.canonical_json_bytes(commitment)).hexdigest(),
    )
    assert (
        registration.reservation_bound_attestation_nonce(NONCE, commitment) == expected
    )
    assert registration.reservation_bound_attestation_nonce(NONCE, None) == NONCE


class _Response:
    def __init__(self, payload, status_code=200):
        self._payload = payload
        self.status_code = status_code
        self.text = ""

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self._payload


@pytest.mark.asyncio
@pytest.mark.parametrize("valid_response", [True, False])
async def test_bare_metal_registration_uses_attested_key_and_no_wallet(
    monkeypatch, tmp_path, valid_response
):
    import base64

    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa

    requests = []
    client_kwargs = []

    class _AsyncClient:
        def __init__(self, **kwargs):
            client_kwargs.append(kwargs)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def get(self, path):
            requests.append(("GET", path, None, None))
            return _Response({"nonce": NONCE})

        async def post(self, path, **kwargs):
            body = kwargs["json"]
            headers = kwargs["headers"]
            requests.append(("POST", path, body, headers))
            payload = {
                "server_id": SERVER_ID if valid_response else "wrong-server",
                "owner_hotkey": HOTKEY,
                "measurement_version": "1.6.1",
                "measurement_name": "cpu-baremetal-tdx-1.10.0-4vcpu-8g",
                "measurement_config_fingerprint": CONFIG_FINGERPRINT,
                "trust_set_fingerprint": TRUST_FINGERPRINT,
                "revocation_status": {},
                "benchmark_score": 100.0,
                "verified_at": "2026-07-30T12:00:00+00:00",
                "status": "registered",
                "luks_quote_nonce": None,
            }
            return _Response(payload)

    provider = SimpleNamespace(
        get_quote=AsyncMock(return_value=b"quote"), last_cert_chain=None
    )
    write_nonce = Mock()
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    key_path = tmp_path / "server.key"
    key_path.write_bytes(
        private_key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    commitment = {
        "schema": "chutes.td-quote-commitment",
        "version": 1,
        "reservation_sha256": "1" * 64,
        "launch_nonce": base64.b64encode(b"n" * 32).decode(),
        "attested_spki_sha256": CERT_HASH,
        "release_target_sha256": "2" * 64,
        "boot_generation": 1,
    }
    config = SimpleNamespace(
        api_url="https://validator.example",
        ca_path="/validator-ca.crt",
        cert_path="/attested/server.crt",
        key_path=str(key_path),
        server_name=None,
        storage_role=False,
        storage_data_device="/dev/chutefs",
        send_client_cert_header=False,
        external_host=None,
        external_ports=None,
        tee_endpoints=None,
        luks_quote_nonce_file="/run/chutes/luks-quote-nonce",
        launch_reservation="reservation.secret",
        reservation_id="reservation-1",
        reservation_sha256=commitment["reservation_sha256"],
        release_target_sha256=commitment["release_target_sha256"],
        launch_nonce=commitment["launch_nonce"],
        boot_generation=1,
        launch_profile_id="cpu-baremetal-tdx-1.10.0-4vcpu-8g",
    )

    monkeypatch.setattr(registration.httpx, "AsyncClient", _AsyncClient)
    validator_context = object()
    monkeypatch.setattr(
        registration, "_build_verify", lambda _config: validator_context
    )
    monkeypatch.setattr(registration, "detect_tee_type", lambda: "tdx")
    monkeypatch.setattr(registration, "get_quote_provider", lambda _tee: provider)
    monkeypatch.setattr(
        registration, "compute_cert_pubkey_hash", lambda _path: CERT_HASH
    )
    monkeypatch.setattr(registration, "_maybe_vtpm_quote", AsyncMock(return_value=None))
    monkeypatch.setattr(
        registration, "run_cpu_benchmark", lambda: {"composite_score": 100.0}
    )
    monkeypatch.setattr(registration, "_block_device_gb", lambda _path: None)
    monkeypatch.setattr(registration, "_write_luks_quote_nonce", write_nonce)

    if valid_response:
        await registration.register_once(config, None, SERVER_ID)
    else:
        with pytest.raises(RuntimeError, match="changed the server identity"):
            await registration.register_once(config, None, SERVER_ID)
        assert config.launch_reservation == "reservation.secret"
        write_nonce.assert_not_called()
        return

    provider.get_quote.assert_awaited_once_with(
        registration.reservation_bound_attestation_nonce(NONCE, commitment),
        cert_path=config.cert_path,
    )
    assert client_kwargs[0]["verify"] is validator_context
    assert "cert" not in client_kwargs[0]
    method, path, body, headers = requests[-1]
    assert (method, path) == ("POST", "/servers/cpu/register")
    assert body["server_id"] == SERVER_ID
    assert body["name"] == SERVER_ID
    assert body["launch_reservation"] == "reservation.secret"
    assert body["quote_commitment"] == commitment
    assert base64.b64decode(body["td_signature"])
    assert config.launch_reservation is None
    assert "X-Chutes-Hotkey" not in headers
    assert "X-Chutes-Signature" not in headers
    write_nonce.assert_not_called()


def _storage_config(tmp_path, *, send_client_cert_header=True):
    cert_path = tmp_path / "server.crt"
    key_path = tmp_path / "server.key"
    cert_path.write_text(
        "-----BEGIN CERTIFICATE-----\nattested\n-----END CERTIFICATE-----\n"
    )
    key_path.write_text("attested-key")
    return SimpleNamespace(
        server_id=SERVER_ID,
        cert_path=str(cert_path),
        key_path=str(key_path),
        ca_path="/validator-ca.crt",
        send_client_cert_header=send_client_cert_header,
        api_base=lambda: "https://validator.example",
    )


def _stub_validator_ssl_context(monkeypatch):
    context = object()
    monkeypatch.setattr(volume_setup, "_validator_ssl_context", lambda _config: context)
    return context


BLANK_OBSERVATION = {"is_luks": False, "size_bytes": 2147483648, "head_zero": True}
LUKS_OBSERVATION = {"is_luks": True, "size_bytes": 2147483648, "head_zero": False}
# The identity block of the retained in-memory header copy (chutes_guest_common.luks_policy.identity).
HEADER_IDENTITY = {
    "luks_uuid": "6f3e8d2a-1b4c-4d5e-8f90-0a1b2c3d4e5f",
    "header_sha256": "e" * 64,
    "header_bytes": 16777216,
}


def test_storage_luks_uses_server_id_and_cert_on_attest_and_confirm(
    monkeypatch, tmp_path
):
    config = _storage_config(tmp_path)
    ssl_context = _stub_validator_ssl_context(monkeypatch)
    provider = SimpleNamespace(
        get_quote=AsyncMock(return_value=b"quote"), last_cert_chain=None
    )
    client_kwargs = []
    requests = []

    class _Client:
        def __init__(self, **kwargs):
            client_kwargs.append(kwargs)

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def post(self, path, json, headers):
            requests.append((path, json, headers))
            if path.endswith("/attest"):
                return _Response(
                    {
                        "volumes": {
                            "chutefs-data": {
                                "current": "current-passphrase",
                                "next": "next-passphrase",
                                "generation": 8,
                                "confirmed_generation": 7,
                                "lease_reused": False,
                            }
                        },
                        "confirm_nonce": "confirm-capability",
                    }
                )
            return _Response(
                {
                    "status": "confirmed",
                    "volumes": {
                        "chutefs-data": {
                            "result": "confirmed",
                            "generation": 8,
                        }
                    },
                }
            )

    monkeypatch.setattr(volume_setup.httpx, "Client", _Client)
    monkeypatch.setattr(volume_setup, "detect_tee_type", lambda: "sev-snp")
    monkeypatch.setattr(volume_setup, "get_quote_provider", lambda _tee: provider)

    assert volume_setup._attest_for_key(
        config, NONCE, LUKS_OBSERVATION, HEADER_IDENTITY
    ) == volume_setup.LuksGenerationLease(
        current_key="current-passphrase",
        next_key="next-passphrase",
        confirm_nonce="confirm-capability",
        generation=8,
        confirmed_generation=7,
        lease_reused=False,
    )
    # The identity block is always sent; the confirm also carries the generation
    # read from the volume before the write and the integrity shape.
    volume_setup._confirm(
        config,
        "confirm-capability",
        False,
        generation=8,
        identity=HEADER_IDENTITY,
        disk_generation=7,
        luks_integrity="hmac-sha256",
    )

    assert [request[0] for request in requests] == [
        f"/servers/{SERVER_ID}/luks/attest",
        f"/servers/{SERVER_ID}/luks/confirm",
    ]
    assert requests[0][1]["volumes"] == ["chutefs-data"]
    assert set(requests[0][1]) == {
        "quote",
        "tee_type",
        "volumes",
        "device_observation",
        "volume_identity",
    }
    assert requests[0][1]["device_observation"] == LUKS_OBSERVATION
    # The identity sent at attest is the retained copy's; confirm reports the same block.
    assert requests[0][1]["volume_identity"] == {"chutefs-data": HEADER_IDENTITY}
    assert requests[1][1] == {
        "volumes": {
            "chutefs-data": {
                "rotated": False,
                "generation": 8,
                **HEADER_IDENTITY,
                "disk_generation": 7,
                "luks_integrity": "hmac-sha256",
            }
        }
    }
    assert requests[0][2]["X-Client-Cert"]
    assert requests[1][2]["X-Client-Cert"]
    assert all("cert" not in kwargs for kwargs in client_kwargs)
    assert all(kwargs["verify"] is ssl_context for kwargs in client_kwargs)
    provider.get_quote.assert_awaited_once_with(
        NONCE, cert_path=config.cert_path, tag=b"chutes-report-data/luks-v1\0"
    )


def test_storage_luks_confirm_non_200_is_fatal(monkeypatch, tmp_path):
    config = _storage_config(tmp_path)
    _stub_validator_ssl_context(monkeypatch)

    class _Client:
        def __init__(self, **_kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def post(self, _path, json, headers):
            assert json["volumes"]["chutefs-data"]["generation"] == 9
            assert headers["X-Confirm-Nonce"] == "confirm-capability"
            return _Response({"detail": "unavailable"}, status_code=503)

    monkeypatch.setattr(volume_setup.httpx, "Client", _Client)

    with pytest.raises(RuntimeError, match="HTTP 503"):
        volume_setup._confirm(
            config,
            "confirm-capability",
            False,
            generation=9,
            identity=HEADER_IDENTITY,
            disk_generation=8,
            luks_integrity="hmac-sha256",
        )


@pytest.mark.parametrize("forbidden_field", ["key", "k3s_encryption_key"])
def test_storage_luks_rejects_a_response_with_unscoped_key_fields(
    monkeypatch, tmp_path, forbidden_field
):
    config = _storage_config(tmp_path, send_client_cert_header=False)
    _stub_validator_ssl_context(monkeypatch)
    provider = SimpleNamespace(
        get_quote=AsyncMock(return_value=b"quote"), last_cert_chain=None
    )

    class _Client:
        def __init__(self, **_kwargs):
            self.kwargs = _kwargs

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def post(self, _path, json, headers):
            assert json["volumes"] == ["chutefs-data"]
            assert headers["X-Quote-Nonce"] == NONCE
            return _Response(
                {
                    "volumes": {
                        "chutefs-data": {
                            "current": None,
                            "next": "next-passphrase",
                            "epoch": 0,
                        }
                    },
                    "confirm_nonce": "confirm-capability",
                    forbidden_field: "must-not-be-returned",
                }
            )

    monkeypatch.setattr(volume_setup.httpx, "Client", _Client)
    monkeypatch.setattr(volume_setup, "detect_tee_type", lambda: "tdx")
    monkeypatch.setattr(volume_setup, "get_quote_provider", lambda _tee: provider)

    with pytest.raises(RuntimeError, match=forbidden_field):
        volume_setup._attest_for_key(config, NONCE, BLANK_OBSERVATION)


def test_storage_luks_attest_omits_identity_for_a_blank_device(monkeypatch, tmp_path):
    config = _storage_config(tmp_path, send_client_cert_header=False)
    _stub_validator_ssl_context(monkeypatch)
    provider = SimpleNamespace(
        get_quote=AsyncMock(return_value=b"quote"), last_cert_chain=None
    )
    bodies = []

    class _Client:
        def __init__(self, **_kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def post(self, _path, json, headers):
            bodies.append(json)
            return _Response(
                {
                    "volumes": {
                        "chutefs-data": {
                            "current": None,
                            "next": "next-passphrase",
                            "generation": 1,
                            "confirmed_generation": 0,
                            "lease_reused": False,
                        }
                    },
                    "confirm_nonce": "confirm-capability",
                }
            )

    monkeypatch.setattr(volume_setup.httpx, "Client", _Client)
    monkeypatch.setattr(volume_setup, "detect_tee_type", lambda: "tdx")
    monkeypatch.setattr(volume_setup, "get_quote_provider", lambda _tee: provider)

    lease = volume_setup._attest_for_key(config, NONCE, BLANK_OBSERVATION)
    assert not hasattr(lease, "identity_fields_supported")
    assert "volume_identity" not in bodies[0]
    assert bodies[0]["device_observation"] == BLANK_OBSERVATION
    # A confirm cannot run without the copy's identity (every storage confirm carries it).
    with pytest.raises(RuntimeError, match="in-memory header identity"):
        volume_setup._confirm(
            config,
            "confirm-capability",
            True,
            generation=1,
        )


def test_storage_config_never_falls_back_to_vm_name(monkeypatch):
    monkeypatch.delenv("CHUTES_SERVER_ID", raising=False)
    monkeypatch.delenv("CHUTES_API_CA", raising=False)
    monkeypatch.setenv("CHUTES_SERVER_NAME", "display-name-only")
    monkeypatch.setenv("CHUTES_API_URL", "http://validator.example")

    with pytest.raises(ValidationError, match="CHUTES_SERVER_ID"):
        StorageNodeConfig(_env_file=None)


def test_gpu_playbook_builds_a_dm_verity_root_without_luks_or_k3s():
    playbook = _ROOT / "ansible/guest/playbooks/gpu-tee-vm.yml"

    assert playbook.exists()
    playbook_text = playbook.read_text()
    # Platform-only artifact: the build includes no k3s and no LUKS role.
    for production_role in ("gpu", "chutes-agent", "dm-verity"):
        assert f"name: {production_role}" in playbook_text
    assert "name: k3s" not in playbook_text
    assert "name: luks" not in playbook_text
    # No encrypted-root client or second stage: the root is dm-verity.
    assert not (_ROOT / "ansible/guest/roles/luks").exists()
