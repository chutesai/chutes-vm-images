"""GCP SNP vTPM quote channel binding: qualifying data = sha256(nonce || cert_pubkey_hash).

On GCP image identity rides on a separate GCE vTPM quote; bound to the raw nonce alone, a victim
image's vTPM quote could be relayed beside an attacker's own SNP report, so the producer binds it
to the same TLS identity the SNP report carries in report_data.
"""

import asyncio
import hashlib
import json
from unittest.mock import AsyncMock

import pytest

import chutes_guest_services.services.attestation as attestation_module
from chutes_guest_services.providers.base import vtpm_qualifying_data

NONCE = "ab" * 32
CERT_HASH = "cd" * 32


def test_qualifying_data_is_sha256_of_nonce_and_cert_hash():
    expected = hashlib.sha256(
        bytes.fromhex(NONCE) + bytes.fromhex(CERT_HASH)
    ).hexdigest()
    assert vtpm_qualifying_data(NONCE, CERT_HASH) == expected
    assert vtpm_qualifying_data(NONCE, CERT_HASH) != NONCE


def test_gen_vtpm_quote_passes_bound_qualifying_data(monkeypatch):
    """The in-guest quoter must be invoked with sha256(nonce || cert_hash), not the raw nonce."""
    quoter_bin = attestation_module._VTPM_QUOTE_BIN
    real_exists = attestation_module.os.path.exists
    monkeypatch.setattr(
        "os.path.exists",
        lambda p: True if p in ("/dev/tpm0", quoter_bin) else real_exists(p),
    )
    monkeypatch.setattr(
        attestation_module, "compute_cert_pubkey_hash", lambda: CERT_HASH
    )

    captured = {}
    quoter_json = json.dumps(
        {
            "ak_cert": "QUs=",
            "quote_msg": "TVNH",
            "quote_sig": "U0lH",
            "pcrs": {"8": "aa" * 32},
        }
    ).encode()

    async def fake_exec(*argv, **kwargs):
        captured["argv"] = argv
        proc = AsyncMock()
        proc.returncode = 0
        proc.communicate = AsyncMock(return_value=(quoter_json, b""))
        return proc

    monkeypatch.setattr(attestation_module.asyncio, "create_subprocess_exec", fake_exec)

    result = asyncio.run(attestation_module._gen_vtpm_quote(NONCE))

    assert result == {
        "ak_cert": "QUs=",
        "quote_msg": "TVNH",
        "quote_sig": "U0lH",
        "pcrs": {"8": "aa" * 32},
    }
    expected_qd = vtpm_qualifying_data(NONCE, CERT_HASH)
    assert captured["argv"] == (quoter_bin, "--nonce", expected_qd)


def test_verifier_expected_value_matches_producer():
    """The value the validator/user-side verifiers recompute equals the producer's binding."""
    producer = bytes.fromhex(vtpm_qualifying_data(NONCE, CERT_HASH))
    # The verifiers' construction (the Chutes validator's and chutes_attest's _verify_gcp_vtpm):
    verifier_expected = hashlib.sha256(
        bytes.fromhex(NONCE) + bytes.fromhex(CERT_HASH)
    ).digest()
    assert producer == verifier_expected


@pytest.mark.parametrize(
    "nonce,cert_hash",
    [("A" * 64, CERT_HASH), (NONCE, "C" * 64)],
)
def test_qualifying_data_rejects_noncanonical_binding_inputs(nonce, cert_hash):
    with pytest.raises(ValueError, match="lowercase hexadecimal"):
        vtpm_qualifying_data(nonce, cert_hash)
