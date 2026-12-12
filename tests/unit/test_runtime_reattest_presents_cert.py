"""The shipped runtime re-attestation producer proves key possession in the TLS handshake.

The Chutes validator's runtime routes accept only a certificate presented in the live CVM-proxy
handshake, so ``runtime_reattest_once`` must load the attested serving chain into its client's TLS
context.
"""

import ssl
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from chutes_agent import registration
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

_NONCE = "a" * 64


def _write_identity(tmp_path):
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "attestation-service")])
    now = datetime.now(timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=1))
        .not_valid_after(now + timedelta(days=1))
        .sign(key, hashes.SHA256())
    )
    cert_path = tmp_path / "server.crt"
    key_path = tmp_path / "server.key"
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    return str(cert_path), str(key_path)


def _config(cert_path, key_path, *, ca_path=None):
    return SimpleNamespace(
        launch_reservation=None,
        api_url="https://validator.invalid",
        compute_type="cpu",
        cert_path=cert_path,
        key_path=key_path,
        ca_path=ca_path,
        send_client_cert_header=False,
        storage_role=False,
    )


@pytest.fixture
def chain_spy(monkeypatch):
    """Record every ``SSLContext.load_cert_chain`` call while still performing it."""
    calls = []
    original = ssl.SSLContext.load_cert_chain

    def spy(self, certfile, keyfile=None, password=None):
        calls.append((self, certfile, keyfile))
        return original(self, certfile, keyfile=keyfile, password=password)

    monkeypatch.setattr(ssl.SSLContext, "load_cert_chain", spy)
    return calls


def test_build_verify_loads_the_attested_chain_into_the_pinned_context(
    tmp_path, chain_spy, monkeypatch
):
    cert_path, key_path = _write_identity(tmp_path)
    ca_calls = []
    original = ssl.create_default_context

    def create(*args, **kwargs):
        ca_calls.append(kwargs.get("cafile"))
        return original(*args, **kwargs)

    monkeypatch.setattr(registration.ssl, "create_default_context", create)

    context = registration._build_verify(
        _config(cert_path, key_path, ca_path=cert_path)
    )
    assert isinstance(context, ssl.SSLContext)
    assert ca_calls == [cert_path]
    assert chain_spy == [(context, cert_path, key_path)]


@pytest.mark.asyncio
async def test_runtime_reattest_builds_client_with_the_attested_chain(
    tmp_path, chain_spy, monkeypatch
):
    """``runtime_reattest_once`` dials with ``verify=_build_verify(config)``
    (``registration.py`` ``_build_verify`` and the ``httpx.AsyncClient`` construction) and never
    relies on the ``X-Client-Cert`` header, which is off by default and measured-only.
    """
    cert_path, key_path = _write_identity(tmp_path)
    config = _config(cert_path, key_path)
    monkeypatch.setattr(registration, "detect_tee_type", lambda: "tdx")
    monkeypatch.setattr(registration, "_maybe_vtpm_quote", AsyncMock(return_value=None))

    async def quote(nonce, *, cert_path):
        assert cert_path == config.cert_path
        return b"synthetic-quote"

    monkeypatch.setattr(
        registration, "get_quote_provider", lambda _: SimpleNamespace(get_quote=quote)
    )
    requests = []

    async def http(request):
        requests.append(request)
        if request.method == "GET":
            assert request.url.path == "/servers/td-1/nonce"
            return httpx.Response(200, json={"nonce": _NONCE})
        assert request.url.path == "/servers/td-1/attestation"
        return httpx.Response(200, json={"status": "verified"})

    built = []
    real_client = httpx.AsyncClient
    transport = httpx.MockTransport(http)

    def client(**kwargs):
        built.append(kwargs)
        # The MockTransport replaces the network; the ``verify`` context is still what the real
        # client would hand to its TLS layer, and it is asserted below by identity.
        kwargs = {key: value for key, value in kwargs.items() if key != "verify"}
        return real_client(**kwargs, transport=transport)

    monkeypatch.setattr(registration.httpx, "AsyncClient", client)

    result = await registration.runtime_reattest_once(config, "td-1")

    assert result == {"status": "verified"}
    assert len(built) == 1
    verify = built[0]["verify"]
    assert isinstance(verify, ssl.SSLContext)
    # Possession is proven by the handshake, not by a header.
    assert chain_spy == [(verify, cert_path, key_path)]
    assert [request.method for request in requests] == ["GET", "POST"]
    assert all("X-Client-Cert" not in request.headers for request in requests)
