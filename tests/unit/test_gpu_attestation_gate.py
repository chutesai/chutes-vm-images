"""Pre-service TDX quote binding for both GPU launch lineages."""

import asyncio
import base64
import hashlib
import json
import struct
from pathlib import Path

import pytest
from chutes_agent import gpu_attestation_gate
from chutes_agent.gpu_attestation_gate import (
    GpuAttestationGateError,
    bind_pre_service_quote,
    generate_and_verify,
    parse_attestation_lineage,
)
from chutes_agent.gpu_claims import canonical_gpu_claim_bytes, parse_exact_gpu_claims

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
CERT_HASH = "2" * 64
RTMR3 = bytes.fromhex("03" * 48)


def _quote(nonce: str, cert_hash: str, rtmr3: bytes) -> bytes:
    quote = bytearray(636)
    struct.pack_into("<HHI", quote, 0, 4, 2, 0x81)
    report = memoryview(quote)[48:632]
    report[472:520] = rtmr3
    report[520:584] = bytes.fromhex(nonce + cert_hash)
    return bytes(quote)


def _workload_envelope() -> dict:
    return json.loads(
        (FIXTURES / "gpu_workload_launch_claims_v1.json").read_text(encoding="ascii")
    )["signed_envelope"]


def _allocation_group_envelope() -> dict:
    claims = json.loads((FIXTURES / "gpu_launch_claims_v1.json").read_text())
    canonical = canonical_gpu_claim_bytes(parse_exact_gpu_claims(claims))
    return {
        "schema": "chutes.gpu-signed-launch-claims",
        "version": 1,
        "algorithm": "ES256",
        "key_id": "ab" * 32,
        "key_epoch": 1,
        "claims": claims,
        "claims_sha256": hashlib.sha256(canonical).hexdigest(),
        "signature": base64.b64encode(b"\x01" * 70).decode("ascii"),
    }


def _run_gate(monkeypatch, tmp_path: Path, envelope_document: dict) -> Path:
    verified = tmp_path / "verified-claims.json"
    verified.write_text(
        json.dumps(envelope_document, ensure_ascii=True, sort_keys=True),
        encoding="ascii",
    )
    rtmr3_path = tmp_path / "rtmr3"
    rtmr3_path.write_bytes(RTMR3)

    class _Provider:
        async def get_quote(self, nonce: str, cert_path: str | None = None) -> bytes:
            return _quote(nonce, CERT_HASH, RTMR3)

    monkeypatch.setattr(gpu_attestation_gate, "TdxQuoteProvider", _Provider)
    monkeypatch.setattr(
        gpu_attestation_gate,
        "compute_cert_pubkey_hash",
        lambda _path: CERT_HASH.upper(),
    )
    result_output = tmp_path / "pre-service-attestation.json"
    asyncio.run(
        generate_and_verify(
            verified_state=verified,
            cert_path=tmp_path / "server.crt",
            rtmr3_path=rtmr3_path,
            quote_output=tmp_path / "pre-service-quote.bin",
            result_output=result_output,
        )
    )
    return result_output


def _expected_document(lineage: dict, claims_sha256: str) -> bytes:
    return (
        json.dumps(
            {
                "schema": "chutes.gpu-pre-service-attestation",
                **lineage,
                "nonce_sha256": claims_sha256,
                "cert_spki_sha256": CERT_HASH,
                "rtmr3": RTMR3.hex().upper(),
            },
            ensure_ascii=True,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("ascii")
        + b"\n"
    )


def test_attestation_gate_emits_versioned_lease_lineage_for_workload(
    monkeypatch, tmp_path
):
    envelope = _workload_envelope()

    result_output = _run_gate(monkeypatch, tmp_path, envelope)

    assert result_output.read_bytes() == _expected_document(
        {
            "version": 2,
            "lease_id": envelope["claims"]["lease_id"],
            "lease_generation": envelope["claims"]["lease_generation"],
        },
        envelope["claims_sha256"],
    )
    document = json.loads(result_output.read_text("ascii"))
    assert "reservation_id" not in document


def test_attestation_gate_keeps_the_v1_document_byte_stable(
    monkeypatch, tmp_path
):
    envelope = _allocation_group_envelope()

    result_output = _run_gate(monkeypatch, tmp_path, envelope)

    assert result_output.read_bytes() == _expected_document(
        {
            "version": 1,
            "reservation_id": envelope["claims"]["reservation_id"],
        },
        envelope["claims_sha256"],
    )
    document = json.loads(result_output.read_text("ascii"))
    assert "lease_id" not in document and "lease_generation" not in document


def test_attestation_gate_fails_cross_lineage_state_closed(monkeypatch, tmp_path):
    workload = _workload_envelope()
    v1_envelope = _allocation_group_envelope()

    with pytest.raises(GpuAttestationGateError, match="schema is unknown"):
        _run_gate(monkeypatch, tmp_path, {**workload, "schema": "chutes.gpu-signed.v9"})
    # Each schema accepts only its own exact claim model: cross-carried
    # documents fail closed in both directions.
    with pytest.raises(GpuAttestationGateError, match="unavailable"):
        parse_attestation_lineage(
            {**workload, "schema": "chutes.gpu-signed-launch-claims"}
        )
    with pytest.raises(GpuAttestationGateError, match="unavailable"):
        parse_attestation_lineage(
            {**v1_envelope, "schema": "chutes.gpu-signed-workload-launch-claims.v1"}
        )
    with pytest.raises(GpuAttestationGateError, match="schema is unknown"):
        parse_attestation_lineage([workload])


def test_pre_service_quote_binds_claims_serving_key_and_runtime_rtmr3():
    nonce = "1" * 64
    cert_hash = "2" * 64
    rtmr3 = bytes.fromhex("03" * 48)

    result = bind_pre_service_quote(
        _quote(nonce, cert_hash, rtmr3),
        nonce_sha256=nonce,
        cert_spki_sha256=cert_hash,
        runtime_rtmr3=rtmr3,
    )

    assert result["nonce_sha256"] == nonce
    assert result["cert_spki_sha256"] == cert_hash
    assert result["rtmr3"] == rtmr3.hex().upper()


@pytest.mark.parametrize("field", ["nonce", "cert", "rtmr3", "tee"])
def test_pre_service_quote_rejects_binding_and_tee_mismatch(field):
    nonce = "1" * 64
    cert_hash = "2" * 64
    rtmr3 = bytes.fromhex("03" * 48)
    quote = bytearray(_quote(nonce, cert_hash, rtmr3))
    if field == "nonce":
        quote[48 + 520] ^= 1
    elif field == "cert":
        quote[48 + 552] ^= 1
    elif field == "rtmr3":
        quote[48 + 472] ^= 1
    else:
        struct.pack_into("<I", quote, 4, 0)

    with pytest.raises(GpuAttestationGateError):
        bind_pre_service_quote(
            bytes(quote),
            nonce_sha256=nonce,
            cert_spki_sha256=cert_hash,
            runtime_rtmr3=rtmr3,
        )
