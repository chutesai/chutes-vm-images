"""The SEV-SNP pre-service binding.

On an SEV-SNP GPU image the workload lineage binds a configfs-TSM SNP report locally (REPORT_DATA
``claims_sha256 || serving-key SPKI sha256``, VMPL 0, the policy's DEBUG bit clear) and writes
document version 3 to the same guest-local path. The TEE is the measured source manifest's, bound to
the device node.
"""

from __future__ import annotations

import asyncio
import json
import struct
from pathlib import Path

import pytest
from chutes_agent import gpu_attestation_gate
from chutes_agent.gpu_attestation_gate import (
    GpuAttestationGateError,
    bind_pre_service_snp_report,
    generate_and_verify,
)

from tests.unit.test_gpu_artifact_gate import _workload_fixture
from tests.unit.test_gpu_attestation_gate import (
    CERT_HASH,
    _allocation_group_envelope,
    _workload_envelope,
)

MEASUREMENT = bytes.fromhex("5a" * 48)
POLICY = 0x30000


def _report(
    report_data: bytes, *, version: int = 2, policy: int = POLICY, vmpl: int = 0
) -> bytes:
    report = bytearray(1184)
    struct.pack_into("<I", report, 0x00, version)
    struct.pack_into("<Q", report, 0x08, policy)
    struct.pack_into("<I", report, 0x30, vmpl)
    report[0x50:0x90] = report_data
    report[0x90:0xC0] = MEASUREMENT
    return bytes(report)


def _binding(nonce: str) -> bytes:
    return bytes.fromhex(nonce + CERT_HASH)


def test_the_snp_report_binds_claims_and_serving_key():
    nonce = "1" * 64
    result = bind_pre_service_snp_report(
        _report(_binding(nonce)), nonce_sha256=nonce, cert_spki_sha256=CERT_HASH
    )
    assert result == {
        "nonce_sha256": nonce,
        "cert_spki_sha256": CERT_HASH,
        "snp": {"measurement": MEASUREMENT.hex().upper(), "policy": POLICY, "vmpl": 0},
    }


@pytest.mark.parametrize(
    ("report", "message"),
    [
        (lambda nonce: _report(_binding("2" * 64)), "not bound to signed claims"),
        (lambda nonce: _report(_binding(nonce), vmpl=1), "VMPL 0"),
        (lambda nonce: _report(_binding(nonce), policy=POLICY | 1 << 19), "debugging"),
        (lambda nonce: _report(_binding(nonce), version=4), "not an SEV-SNP report"),
        (lambda nonce: _report(_binding(nonce))[:1000], "not 1184 bytes"),
    ],
    ids=["report-data", "vmpl", "debug", "version", "size"],
)
def test_the_snp_binding_refuses(report, message):
    nonce = "1" * 64
    with pytest.raises(GpuAttestationGateError, match=message):
        bind_pre_service_snp_report(
            report(nonce), nonce_sha256=nonce, cert_spki_sha256=CERT_HASH
        )


def _run_snp_gate(monkeypatch, tmp_path: Path, envelope: dict, report=None):
    tmp_path.mkdir(parents=True, exist_ok=True)
    verified = tmp_path / "verified-claims.json"
    verified.write_text(json.dumps(envelope, sort_keys=True), encoding="ascii")
    requests = []

    class _SnpProvider:
        async def get_quote(self, nonce: str, cert_path: str | None = None) -> bytes:
            requests.append(nonce)
            return report(nonce) if report else _report(_binding(nonce))

    class _NoTdx:
        def __init__(self):
            raise AssertionError("a TDX provider is never constructed on SEV-SNP")

    monkeypatch.setattr(gpu_attestation_gate, "SnpQuoteProvider", _SnpProvider)
    monkeypatch.setattr(gpu_attestation_gate, "TdxQuoteProvider", _NoTdx)
    monkeypatch.setattr(
        gpu_attestation_gate,
        "compute_cert_pubkey_hash",
        lambda _path: CERT_HASH.upper(),
    )
    result = tmp_path / "pre-service-attestation.json"
    quote = tmp_path / "pre-service-quote.bin"
    asyncio.run(
        generate_and_verify(
            verified_state=verified,
            cert_path=tmp_path / "server.crt",
            rtmr3_path=tmp_path / "no-rtmr3-on-snp",
            quote_output=quote,
            result_output=result,
            tee_type="sev-snp",
        )
    )
    return result, quote, requests


def test_the_snp_gate_writes_document_version_3(monkeypatch, tmp_path):
    envelope = _workload_envelope()
    result, quote, requests = _run_snp_gate(monkeypatch, tmp_path, envelope)
    nonce = envelope["claims_sha256"]
    assert requests == [nonce]
    assert quote.read_bytes() == _report(_binding(nonce))
    assert json.loads(result.read_bytes()) == {
        "schema": "chutes.gpu-pre-service-attestation",
        "version": 3,
        "lease_id": envelope["claims"]["lease_id"],
        "lease_generation": envelope["claims"]["lease_generation"],
        "nonce_sha256": nonce,
        "cert_spki_sha256": CERT_HASH,
        "snp": {"measurement": MEASUREMENT.hex().upper(), "policy": POLICY, "vmpl": 0},
    }
    assert result.read_bytes().endswith(b"}\n") and "rtmr3" not in result.read_text()
    assert oct(result.stat().st_mode & 0o777) == "0o600"


def test_the_snp_gate_refuses_a_foreign_report_and_the_v1_lineage(
    monkeypatch, tmp_path
):
    with pytest.raises(GpuAttestationGateError, match="not bound to signed claims"):
        _run_snp_gate(
            monkeypatch,
            tmp_path / "foreign",
            _workload_envelope(),
            report=lambda nonce: _report(_binding("f" * 64)),
        )
    with pytest.raises(
        GpuAttestationGateError, match="V1 GPU claims lineage is TDX-only"
    ):
        _run_snp_gate(monkeypatch, tmp_path / "allocation-group", _allocation_group_envelope())


def test_the_gate_resolves_its_tee_from_the_manifest_and_the_device(
    monkeypatch, tmp_path
):
    *_rest, source, _absence = _workload_fixture(tmp_path)
    manifest = json.loads(source.read_bytes())
    manifest["tee_type"] = "sev-snp"
    source.write_text(json.dumps(manifest))
    devices = tmp_path / "guest"
    (devices / "dev").mkdir(parents=True)
    (devices / "dev/sev-guest").touch()
    assert (
        gpu_attestation_gate.resolve_gpu_tee_type(source, device_root=devices)
        == "sev-snp"
    )
    (devices / "dev/tdx_guest").touch()
    with pytest.raises(GpuAttestationGateError, match="GPU guest TEE is unresolved"):
        gpu_attestation_gate.resolve_gpu_tee_type(source, device_root=devices)
    # main() dispatches on the resolved TEE (the unit passes no TEE argument).
    captured = {}

    async def fake_generate(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(gpu_attestation_gate, "generate_and_verify", fake_generate)
    monkeypatch.setattr(
        gpu_attestation_gate, "resolve_gpu_tee_type", lambda _path: "sev-snp"
    )
    assert gpu_attestation_gate.main(["--source-manifest", str(source)]) == 0
    assert captured["tee_type"] == "sev-snp"
