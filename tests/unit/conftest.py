"""Unit-test helpers shared by the chutes-agent runner and workload-credential tests.

``attested_identity`` writes a real RSA attested cert/key pair carrying exactly the ``v3_req``
extensions ``setup-tls-certs.sh`` issues; ``launch_signer`` writes a P-256 validator launch key
and signs ES256 launch tokens in the form the Chutes validator issues. Both are test-only material.
"""

from __future__ import annotations

import base64
import ipaddress
import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, rsa
from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

_AGENT_SRC = Path(__file__).resolve().parents[2] / "src" / "chutes-agent"
if str(_AGENT_SRC) not in sys.path:
    sys.path.insert(0, str(_AGENT_SRC))

# Test modules of external/chutes-sandbox-runtime, linked here because the sandbox tests this
# repository keeps import from them; the runtime's own CI runs them.
collect_ignore = [
    "sandbox/test_start.py",
    "sandbox/sandboxd/test_gvisor_files.py",
    "sandbox/sandboxd/test_gvisor_proctree.py",
]


def attested_certificate(key, *, hostname: str = "td-test-host", days: int = 30):
    """A self-signed attested cert with the exact ``v3_req`` profile of setup-tls-certs.sh."""

    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "attestation-service")])
    now = datetime.now(timezone.utc)
    return (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(days=1))
        .not_valid_after(now + timedelta(days=days))
        .add_extension(
            x509.KeyUsage(
                digital_signature=True,
                content_commitment=False,
                key_encipherment=True,
                data_encipherment=True,
                key_agreement=False,
                key_cert_sign=False,
                crl_sign=False,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=False,
        )
        .add_extension(
            x509.ExtendedKeyUsage(
                [ExtendedKeyUsageOID.SERVER_AUTH, ExtendedKeyUsageOID.CLIENT_AUTH]
            ),
            critical=False,
        )
        .add_extension(
            x509.SubjectAlternativeName(
                [
                    x509.DNSName("attestation-service"),
                    x509.DNSName("localhost"),
                    x509.DNSName(hostname),
                    x509.IPAddress(ipaddress.ip_address("127.0.0.1")),
                    x509.IPAddress(ipaddress.ip_address("::1")),
                ]
            ),
            critical=False,
        )
        .sign(key, hashes.SHA256())
    )


def write_attested_identity(
    directory: Path, *, key_size: int = 2048
) -> SimpleNamespace:
    key = rsa.generate_private_key(public_exponent=65537, key_size=key_size)
    certificate = attested_certificate(key)
    cert_path = directory / "server.crt"
    key_path = directory / "server.key"
    cert_path.write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.TraditionalOpenSSL,
            serialization.NoEncryption(),
        )
    )
    from chutes_agent.workload_credentials import spki_sha256

    return SimpleNamespace(
        key=key,
        certificate=certificate,
        cert_path=cert_path,
        key_path=key_path,
        cert_pem=cert_path.read_bytes(),
        spki_sha256=spki_sha256(certificate),
    )


@pytest.fixture
def attested_identity(tmp_path):
    return write_attested_identity(tmp_path)


def _b64url(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


# Every launch token is typed (header ``typ``), purposed and audienced, and
# carries the eight signed dispatch claims. The literals are repeated here (not imported) so a
# change to the agent's constants fails the tests instead of following them.
LAUNCH_JWT_TYP = "chutes-launch+jwt"
LAUNCH_JWT_AUD = "chutes-launch"
LAUNCH_JWT_PURPOSE = "launch"
DEFAULT_MANIFEST_DIGEST = "sha256:" + "a" * 64
# Defaults that agree with the deploy bodies the runner suites build (docker.io/org/image:tag
# pinned to DEFAULT_MANIFEST_DIGEST on registry.test, validator-hotkey, app:chute, two chute ports).
LAUNCH_DISPATCH_DEFAULTS = {
    "validator_ss58": "validator-hotkey",
    "registry": "registry.test",
    "registry_insecure": False,
    "container_repository": "docker.io/org/image",
    "container_manifest_digest": DEFAULT_MANIFEST_DIGEST,
    "ref_str": "app:chute",
    "ports": {"primary": 8000, "logging": 8001},
    "job_ports": [],
}


def _dispatch_defaults() -> dict:
    return {
        key: (
            dict(value)
            if isinstance(value, dict)
            else list(value) if isinstance(value, list) else value
        )
        for key, value in LAUNCH_DISPATCH_DEFAULTS.items()
    }


def sign_launch_jwt(private_key, payload: dict, *, header: dict | None = None) -> str:
    """ES256 compact JWS exactly as PyJWT emits the validator's launch token (typed header)."""

    header_document = header or {"alg": "ES256", "typ": LAUNCH_JWT_TYP}
    header_b64 = _b64url(json.dumps(header_document, separators=(",", ":")).encode())
    payload_b64 = _b64url(json.dumps(payload, separators=(",", ":")).encode())
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    if header_document.get("alg") == "none":
        return f"{header_b64}.{payload_b64}."
    der = private_key.sign(signing_input, ec.ECDSA(hashes.SHA256()))
    r, s = decode_dss_signature(der)
    return f"{header_b64}.{payload_b64}.{_b64url(r.to_bytes(32, 'big') + s.to_bytes(32, 'big'))}"


class LaunchSigner:
    """A validator launch key written to disk plus a token builder bound to it."""

    def __init__(self, directory: Path):
        self.private_key = ec.generate_private_key(ec.SECP256R1())
        self.public_key_path = directory / "validator-launch.pub"
        self.public_key_path.write_bytes(
            self.private_key.public_key().public_bytes(
                serialization.Encoding.PEM,
                serialization.PublicFormat.SubjectPublicKeyInfo,
            )
        )

    def token(
        self,
        *,
        config_id: str,
        server_id: str,
        user_id: str = "owner-user",
        chute_id: str = "chute-1",
        job_id: str | None = None,
        issuer: str = "chutes",
        expires_in: int = 3 * 3600,
        private_key=None,
        header: dict | None = None,
        **extra,
    ) -> str:
        now = int(time.time())
        payload = {
            "exp": now + expires_in,
            "sub": config_id,
            "chute_id": chute_id,
            "iat": now,
            "iss": issuer,
            "purpose": LAUNCH_JWT_PURPOSE,
            "aud": LAUNCH_JWT_AUD,
            "user_id": user_id,
            "server_id": server_id,
            "instance_id": None,
            **_dispatch_defaults(),
            # Every launch token carries its storage mode; a CPU agent requires it.
            "storage_mode": "chutefs_default",
            "member_volume": None,
            **extra,
        }
        if job_id is not None:
            payload["job_id"] = job_id
        return sign_launch_jwt(private_key or self.private_key, payload, header=header)


@pytest.fixture
def launch_signer(tmp_path):
    return LaunchSigner(tmp_path)


@pytest.fixture(autouse=True)
def _no_fence_poweroff(monkeypatch):
    """Wherever ``chutes_agent.service`` is loaded, every case runs with the fence backstop's
    power-off request and process exit (``_hard_exit``) replaced, and every backstop armed during
    the case is disarmed when it ends, so no test can power off the machine or end pytest.
    """
    service = sys.modules.get("chutes_agent.service")
    armed = []
    if service is not None and hasattr(service, "_request_poweroff"):
        monkeypatch.setattr(service, "_request_poweroff", lambda: None)
    if service is not None and hasattr(service, "_hard_exit"):
        monkeypatch.setattr(service, "_hard_exit", lambda code: None)
    backstop = getattr(service, "_FenceBackstop", None) if service is not None else None
    if backstop is not None:
        real_arm = backstop.arm

        def arm(self, reason):
            armed.append(self)
            real_arm(self, reason)

        monkeypatch.setattr(backstop, "arm", arm)
    yield
    for item in armed:
        item.disarm()
