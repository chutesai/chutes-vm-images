"""One placement's measured leaf pair (W odd n, G n + 1) under the delegated-leaf profile.

W, the container leaf, is the key the workload holds (its env-file, its TLS server, its v3 binding,
its E2E-key signature); G, the measured leaf, is held only by measured guest components (the
placement relay, the ingress gate, the private-mount helper as a TLS client) and is the key the
validator pins.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
import test_chute_runner_signed_body as signed_body_harness
from chutes_agent import workload_credentials as wc
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, padding, rsa
from cryptography.x509.oid import ExtendedKeyUsageOID, ExtensionOID, NameOID

from tests.unit.conftest import attested_certificate

harness_env = signed_body_harness.harness_env


def _issuer():
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    cert = attested_certificate(key)
    return (
        key,
        cert,
        cert.public_bytes(serialization.Encoding.PEM),
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.TraditionalOpenSSL,
            serialization.NoEncryption(),
        ),
    )


def _claims(issuer_spki: str, **overrides) -> wc.WorkloadDelegationClaimsV1:
    document = {
        "config_id": "cfg-1",
        "chute_id": "chute-1",
        "user_id": "owner-1",
        "job_id": None,
        "server_id": "td-1",
        "container_repository": "org/image",
        "container_manifest_digest": "sha256:" + "a" * 64,
        "launch_token_sha256": "b" * 64,
        "issuer_spki_sha256": issuer_spki,
        "delegation_serial": 3,
        "lease_id": None,
        "lease_generation": None,
        "process_incarnation": "incarnation-1",
        "issued_at": wc.rfc3339_utc(datetime.now(timezone.utc) - timedelta(seconds=5)),
    }
    document.update(overrides)
    return wc.WorkloadDelegationClaimsV1.model_validate(document)


def _assert_config_leaf(leaf: x509.Certificate, issuer: x509.Certificate, claims) -> None:
    issuer.public_key().verify(
        leaf.signature, leaf.tbs_certificate_bytes, padding.PKCS1v15(), hashes.SHA256()
    )
    assert leaf.issuer == issuer.subject
    assert (
        leaf.subject.get_attributes_for_oid(NameOID.COMMON_NAME)[0].value
        == "chute-cfg-1"
    )
    san = leaf.extensions.get_extension_for_oid(
        ExtensionOID.SUBJECT_ALTERNATIVE_NAME
    ).value
    assert san.get_values_for_type(x509.DNSName) == ["chute-cfg-1"]
    basic = leaf.extensions.get_extension_for_oid(ExtensionOID.BASIC_CONSTRAINTS)
    assert basic.critical and basic.value.ca is False
    usage = leaf.extensions.get_extension_for_oid(ExtensionOID.KEY_USAGE)
    assert (
        usage.critical
        and usage.value.digital_signature
        and not usage.value.key_cert_sign
    )
    eku = leaf.extensions.get_extension_for_oid(ExtensionOID.EXTENDED_KEY_USAGE).value
    assert set(eku) == {
        ExtendedKeyUsageOID.SERVER_AUTH,
        ExtendedKeyUsageOID.CLIENT_AUTH,
    }
    extension = leaf.extensions.get_extension_for_oid(
        x509.ObjectIdentifier(wc.DELEGATION_EXTENSION_OID)
    )
    assert extension.value.value == wc.canonical_claims_bytes(claims)
    assert leaf.serial_number == claims.delegation_serial
    assert isinstance(leaf.public_key(), ec.EllipticCurvePublicKey)
    assert isinstance(leaf.public_key().curve, ec.SECP256R1)


def test_pair_is_two_delegated_leaves_on_odd_even_serials(tmp_path, monkeypatch):
    _key, cert, cert_pem, key_pem = _issuer()
    issuer_spki = wc.spki_sha256(cert)
    loads = []
    original = serialization.load_pem_private_key

    def counting(*args, **kwargs):
        loads.append(args[0])
        return original(*args, **kwargs)

    monkeypatch.setattr(wc.serialization, "load_pem_private_key", counting)
    claims = _claims(issuer_spki)
    container, measured = wc.issue_measured_pair(
        issuer_cert_pem=cert_pem, issuer_key_pem=key_pem, claims=claims
    )
    # One issuer-key load for both leaves.
    assert loads == [key_pem]
    w = x509.load_pem_x509_certificate(container.cert_pem)
    g = x509.load_pem_x509_certificate(measured.cert_pem)
    assert (w.serial_number, g.serial_number) == (3, 4)
    assert container.claims == claims
    assert measured.claims.delegation_serial == 4
    w_doc = container.claims.model_dump(mode="json")
    g_doc = measured.claims.model_dump(mode="json")
    assert {**w_doc, "delegation_serial": 0} == {**g_doc, "delegation_serial": 0}
    assert w_doc["issued_at"] == g_doc["issued_at"]
    assert container.spki_sha256 == wc.spki_sha256(w)
    assert measured.spki_sha256 == wc.spki_sha256(g)
    assert container.spki_sha256 != measured.spki_sha256
    assert container.key_pem != measured.key_pem
    _assert_config_leaf(w, cert, container.claims)
    _assert_config_leaf(g, cert, measured.claims)
    for credential, leaf in ((container, w), (measured, g)):
        key = original(credential.key_pem, password=None)
        assert key.public_key().public_numbers() == leaf.public_key().public_numbers()
        assert credential.issuer_pem == cert_pem
    # Refused unless W's serial is odd.
    with pytest.raises(wc.CredentialIssuanceError, match="odd"):
        wc.issue_measured_pair(
            issuer_cert_pem=cert_pem,
            issuer_key_pem=key_pem,
            claims=_claims(issuer_spki, delegation_serial=4),
        )
    # The pair allocator skips an even starting value on the per-issuer counter.
    directory = str(tmp_path / "delegations")
    assert wc.next_delegation_pair(directory, issuer_spki) == (1, 2)
    assert wc.next_delegation_pair(directory, issuer_spki) == (3, 4)
    assert (
        wc.next_delegation_serial(directory, issuer_spki) == 5
    )  # a lone allocation (odd)
    assert wc.next_delegation_pair(directory, issuer_spki) == (7, 8)  # 6 is skipped
    state = json.loads((tmp_path / "delegations" / "serial").read_text())
    assert state == {"issuer_spki_sha256": issuer_spki, "serial": 8}
    # Another issuer restarts at 1.
    assert wc.next_delegation_pair(directory, "c" * 64) == (1, 2)


def test_chutes_attest_accepts_the_measured_leaf_as_serving_leaf():
    """chutes-attest's runtime-leaf check accepts G as the statement's serving leaf."""

    from chutes_attest.workload_delegation import verify_runtime_leaf

    _key, cert, cert_pem, key_pem = _issuer()
    claims = _claims(wc.spki_sha256(cert))
    _container, measured = wc.issue_measured_pair(
        issuer_cert_pem=cert_pem, issuer_key_pem=key_pem, claims=claims
    )
    g = x509.load_pem_x509_certificate(measured.cert_pem)
    statement = SimpleNamespace(
        workload=SimpleNamespace(
            config_id="cfg-1",
            chute_id="chute-1",
            owner="owner-1",
            job_id=None,
            container_manifest_digest="sha256:" + "a" * 64,
        ),
        keys=SimpleNamespace(agent_spki_sha256=wc.spki_sha256(cert)),
        generation=SimpleNamespace(
            lease_id=None, lease_generation=None, process_incarnation="incarnation-1"
        ),
        platform=SimpleNamespace(deployment_model="model-b"),
    )
    accepted = verify_runtime_leaf(g, cert, statement)
    assert accepted["delegation_serial"] == 4 == g.serial_number
    # The statement names G: the check binds the serial to G's X.509 serial (the container
    # leaf's claims would not match G's certificate).
    assert accepted == measured.claims.model_dump(mode="json")


async def _deploy_capturing(tmp_path, attested_identity, launch_signer, monkeypatch):
    from unittest.mock import patch

    from chutes_agent import ingress_gate
    from test_chute_runner_signed_body import Harness, _body, _Relay

    monkeypatch.setattr(ingress_gate, "GATE_CREDENTIAL_ROOT", tmp_path / "gates")
    snapshot = {}

    class Writing(_Relay):
        async def start_gate(self, **kwargs):
            await super().start_gate(**kwargs)
            ingress_gate.write_gate_credentials(
                "0123abcd5",
                key_pem=self.kwargs["key_pem"],
                cert_pem=self.kwargs["cert_pem"],
                config={"schema": "test"},
            )

    class Capturing(Harness):
        async def run(self, cmd, *args, **kwargs):
            if cmd[2:3] == ["create"]:
                snapshot["argv"] = list(cmd)
                snapshot["env_files"] = {
                    cmd[index + 1]: Path(cmd[index + 1]).read_text()
                    for index, item in enumerate(cmd)
                    if item == "--env-file"
                }
                snapshot["volumes"] = [
                    cmd[index + 1].split(":", 1)[0]
                    for index, item in enumerate(cmd)
                    if item == "-v"
                ]
            return await super().run(cmd, *args, **kwargs)

    harness = Capturing(tmp_path, attested_identity, launch_signer)
    with patch("test_chute_runner_signed_body._Relay", Writing):
        await harness.deploy(_body(launch_signer))
    return harness, snapshot


@pytest.mark.asyncio
async def test_measured_key_never_reaches_the_container(
    harness_env, tmp_path, attested_identity, launch_signer, monkeypatch
):
    """W's key reaches the container; G's key only measured components."""
    import base64
    import stat

    harness, snapshot = await _deploy_capturing(
        tmp_path, attested_identity, launch_signer, monkeypatch
    )
    relay = harness.runner._egress["config-1"]
    g_key, g_cert = relay.kwargs["key_pem"], relay.kwargs["cert_pem"]
    w_cert = relay.kwargs["container_leaf_cert"]
    assert g_cert != w_cert
    w_leaf, g_leaf = (x509.load_pem_x509_certificate(pem) for pem in (w_cert, g_cert))
    assert (
        g_leaf.serial_number == w_leaf.serial_number + 1
        and w_leaf.serial_number % 2 == 1
    )
    # The key env-file holds W's key only.
    key_lines = [
        text
        for text in snapshot["env_files"].values()
        if text.startswith(wc.KEY_ENV_VARIABLE + "=")
    ]
    assert len(key_lines) == 1
    container_key = serialization.load_pem_private_key(
        base64.b64decode(key_lines[0].split("=", 1)[1].strip()), password=None
    )
    assert (
        container_key.public_key().public_numbers()
        == w_leaf.public_key().public_numbers()
    )
    # No byte of G's key in the argv, the env-files or any file the container mounts.
    body_lines = [
        line
        for line in g_key.decode().splitlines()
        if line and "PRIVATE KEY" not in line
    ]
    markers = [g_key.decode(), base64.b64encode(g_key).decode(), *body_lines]
    texts = ["\n".join(snapshot["argv"]), *snapshot["env_files"].values()]
    for source in snapshot["volumes"]:
        root = Path(source)
        for path in (
            [root] if root.is_file() else (root.rglob("*") if root.is_dir() else [])
        ):
            if path.is_file():
                texts.append(path.read_bytes().decode("latin-1"))
    for marker in markers:
        assert all(marker not in text for text in texts), marker[:16]
    # G's key: the gate credential (0600 in a 0700 directory) and the relay's TLS contexts.
    directory = tmp_path / "gates" / "0123abcd5"
    assert stat.S_IMODE(directory.stat().st_mode) == 0o700
    assert stat.S_IMODE((directory / "gate.key").stat().st_mode) == 0o600
    gate_key = serialization.load_pem_private_key(
        (directory / "gate.key").read_bytes(), password=None
    )
    assert (
        gate_key.public_key().public_numbers() == g_leaf.public_key().public_numbers()
    )
    # The private-mount helper's stdin document carries the relay's key (G), never W's.
    mounts_source = (Path(wc.__file__).resolve().parent / "mounts.py").read_text(
        encoding="utf-8"
    )
    assert '"delegated_tls_key_pem": relay.key.decode()' in mounts_source
