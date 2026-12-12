"""Real OpenSSL handshakes for the placement relay's delegated client identity."""

import json
import os
import ssl
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from chutes_agent.egress import _tls_context
from chutes_agent.workload_credentials import (
    WorkloadDelegationClaimsV1,
    issue_workload_credential,
)
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID


@pytest.fixture(autouse=True)
def anonymous_fds(monkeypatch):
    # Some portable Python builds omit memfd_create. Substitute only its anonymous
    # descriptor allocation; OpenSSL still loads and exchanges the real credentials.
    if not hasattr(os, "memfd_create"):

        def create(_name, _flags):
            with tempfile.TemporaryFile() as handle:
                return os.dup(handle.fileno())

        monkeypatch.setattr(os, "memfd_create", create, raising=False)
        monkeypatch.setattr(os, "MFD_CLOEXEC", 0, raising=False)


@pytest.fixture
def delegated_identity(attested_identity):
    # The shared issuer fixture has the exact setup-tls-certs.sh profile:
    # no CA basic constraint and no keyCertSign permission.
    document = json.loads(
        (Path(__file__).parents[1] / "fixtures/workload_delegation_v1.json").read_text()
    )["claims"]
    document.update(
        issuer_spki_sha256=attested_identity.spki_sha256,
        issued_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    )
    return issue_workload_credential(
        issuer_cert_pem=attested_identity.cert_pem,
        issuer_key_pem=attested_identity.key_path.read_bytes(),
        claims=WorkloadDelegationClaimsV1.model_validate(document),
    )


def _serving_identity(directory):
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "validator.example")])
    now = datetime.now(timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(days=1))
        .not_valid_after(now + timedelta(days=1))
        .add_extension(
            x509.SubjectAlternativeName([x509.DNSName("localhost")]), critical=False
        )
        .sign(key, hashes.SHA256())
    )
    cert_path, key_path = directory / "server.crt", directory / "server.key"
    cert_pem = cert.public_bytes(serialization.Encoding.PEM)
    cert_path.write_bytes(cert_pem)
    key_path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    return SimpleNamespace(cert_path=cert_path, key_path=key_path, cert_pem=cert_pem)


def _handshake(client_context, serving_identity, delegated_identity):
    server_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server_context.load_cert_chain(
        serving_identity.cert_path, serving_identity.key_path
    )
    # Trust the exact test leaf to inspect the actual transmitted chain. In production the
    # receiving server resolves the client's attested issuer and launch claims instead.
    server_context.load_verify_locations(cadata=delegated_identity.cert_pem.decode())
    server_context.verify_flags |= ssl.VERIFY_X509_PARTIAL_CHAIN
    server_context.verify_mode = ssl.CERT_REQUIRED
    client_in, client_out, server_in, server_out = (ssl.MemoryBIO() for _ in range(4))
    client = client_context.wrap_bio(client_in, client_out, server_hostname="localhost")
    server = server_context.wrap_bio(server_in, server_out, server_side=True)
    completed = set()
    for _ in range(16):
        for name, connection, outgoing, incoming in (
            ("client", client, client_out, server_in),
            ("server", server, server_out, client_in),
        ):
            if name not in completed:
                try:
                    connection.do_handshake()
                except ssl.SSLWantReadError:
                    pass
                except ssl.SSLError as error:
                    error.add_note(f"TLS handshake endpoint: {name}")
                    raise
                else:
                    completed.add(name)
            if outgoing.pending:
                incoming.write(outgoing.read())
        if len(completed) == 2:
            return server
    raise AssertionError("in-memory TLS handshake did not complete")


@pytest.mark.parametrize("destination", ["validator", "storage_peer"])
def test_relay_presents_only_workload_leaf(
    tmp_path, delegated_identity, attested_identity, destination
):
    server_dir = tmp_path / "server"
    server_dir.mkdir()
    serving = _serving_identity(server_dir)
    trust = (
        {"ca": str(serving.cert_path)}
        if destination == "validator"
        else {"peer_cert": serving.cert_pem.decode()}
    )
    context = _tls_context(
        delegated_identity.cert_pem,
        delegated_identity.key_pem,
        delegated_identity.issuer_pem,
        **trust,
    )
    server = _handshake(context, serving, delegated_identity)
    # Python 3.12 exposes chain inspection on its OpenSSL object; 3.13 makes
    # the same operation public. Inspect the wire chain, not load_cert_chain args.
    chain_reader = getattr(server, "get_unverified_chain", None)
    if chain_reader is None:
        chain_reader = server._sslobj.get_unverified_chain
    assert len(chain_reader()) == 1
    assert server.getpeercert(binary_form=True) == ssl.PEM_cert_to_DER_cert(
        delegated_identity.cert_pem.decode()
    )
    assert delegated_identity.issuer_pem == attested_identity.cert_pem
    assert context.verify_mode == ssl.CERT_REQUIRED
    assert context.check_hostname is (destination == "validator")


@pytest.mark.parametrize("destination", ["validator", "storage_peer"])
def test_relay_still_rejects_an_unpinned_server(
    tmp_path, delegated_identity, destination
):
    identities = []
    for name in ("pinned", "untrusted"):
        directory = tmp_path / name
        directory.mkdir()
        identities.append(_serving_identity(directory))
    pinned, untrusted = identities
    trust = (
        {"ca": str(pinned.cert_path)}
        if destination == "validator"
        else {"peer_cert": pinned.cert_pem.decode()}
    )
    context = _tls_context(
        delegated_identity.cert_pem,
        delegated_identity.key_pem,
        delegated_identity.issuer_pem,
        **trust,
    )
    with pytest.raises(ssl.SSLCertVerificationError):
        _handshake(context, untrusted, delegated_identity)
