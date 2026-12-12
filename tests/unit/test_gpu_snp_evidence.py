"""SEV-SNP GPU hardware evidence and its capture.

``guest-tools/scripts/gpu-evidence.py`` verifies one captured SNP report per predicted SEV-SNP GPU
measurement through chutes-attest's SNP verifier and requires MEASUREMENT = the prediction, VMPL 0
and POLICY = the launch contract's; anything else fails closed. The AMD verifier is stubbed (no KDS
access in a unit test).
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import json
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / "guest-tools" / "scripts"
POLICY = 0x30000
NAMES = (
    "gpu-baremetal-snp-genoa-1.14.0-rtxpro6000-snp-8gpu-rtxpro6000-snp-8gpu-1gpu-flat-platform",
    "gpu-baremetal-snp-genoa-1.14.0-rtxpro6000-snp-8gpu-rtxpro6000-snp-8gpu-2gpu-flat-platform",
)


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / filename)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _digest(name: str) -> str:
    return hashlib.sha384(name.encode()).hexdigest().upper()


def _report(measurement: str, *, policy: int = POLICY, vmpl: int = 0) -> bytes:
    report = bytearray(1184)
    struct.pack_into("<I", report, 0x00, 2)
    struct.pack_into("<Q", report, 0x08, policy)
    struct.pack_into("<I", report, 0x30, vmpl)
    report[0x90:0xC0] = bytes.fromhex(measurement)
    return bytes(report)


def _prediction() -> dict:
    return {
        "schema_version": 5,
        "processor_model": "Genoa",
        "launch_contract": {"policy": POLICY},
        "measurements": [
            {"name": name, "values": {"measurement": _digest(name)}} for name in NAMES
        ],
        "hardware_evidence": [],
    }


def _evidence(tmp_path: Path, **overrides) -> Path:
    directory = tmp_path / "evidence"
    directory.mkdir()
    for name in NAMES:
        report = overrides.get(name, _report(_digest(name)))
        if report is not None:
            (directory / f"{name}.report").write_bytes(report)
    return directory


@pytest.fixture
def evidence_module(monkeypatch):
    module = _load("gpu_evidence_stubbed_verifier", "gpu-evidence.py")
    calls = []

    async def parse_only(path, *, processor_model):
        from chutes_attest.snp_quote import parse_snp_report

        calls.append((Path(path).name, processor_model))
        return parse_snp_report(Path(path).read_bytes())

    monkeypatch.setattr(module, "verify_snp_report_evidence", parse_only)
    module.calls = calls
    return module


def test_verified_reports_become_ordered_digest_descriptors(evidence_module, tmp_path):
    directory = _evidence(tmp_path)
    descriptors = evidence_module.verify_gpu_snp_hardware_evidence_sync(
        _prediction(), directory
    )
    assert descriptors == [
        {
            "measurement_name": name,
            "report_sha256": hashlib.sha256(_report(_digest(name))).hexdigest(),
        }
        for name in NAMES
    ]
    # Every report went through the AMD verifier under the prediction's family.
    assert evidence_module.calls == [(f"{name}.report", "Genoa") for name in NAMES]


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({NAMES[1]: _report(_digest(NAMES[0]))}, "does not match offline prediction"),
        ({NAMES[0]: _report(_digest(NAMES[0]), vmpl=1)}, "is not a VMPL 0 report"),
        (
            {NAMES[0]: _report(_digest(NAMES[0]), policy=0x30000 | 1 << 16 | 1 << 20)},
            "policy",
        ),
        ({NAMES[1]: None}, "evidence file is unavailable"),
    ],
    ids=["measurement", "vmpl", "policy", "missing"],
)
def test_a_report_that_is_not_the_prediction_is_refused(
    evidence_module, tmp_path, override, message
):
    directory = _evidence(tmp_path, **override)
    with pytest.raises(ValueError, match=message):
        evidence_module.verify_gpu_snp_hardware_evidence_sync(_prediction(), directory)


def test_stray_reports_and_symlinks_are_refused(evidence_module, tmp_path):
    directory = _evidence(tmp_path)
    (directory / "gpu-baremetal-snp-genoa-1.14.0-x-y-platform.report").write_bytes(b"x")
    with pytest.raises(ValueError, match="reports of no predicted measurement"):
        evidence_module.verify_gpu_snp_hardware_evidence_sync(_prediction(), directory)
    (directory / "gpu-baremetal-snp-genoa-1.14.0-x-y-platform.report").unlink()
    target = directory / f"{NAMES[0]}.report"
    moved = tmp_path / "elsewhere.report"
    target.rename(moved)
    target.symlink_to(moved)
    with pytest.raises(ValueError, match="evidence file is unavailable"):
        evidence_module.verify_gpu_snp_hardware_evidence_sync(_prediction(), directory)
    with pytest.raises(ValueError, match="directory is unavailable"):
        evidence_module.verify_gpu_snp_hardware_evidence_sync(
            _prediction(), tmp_path / "absent"
        )


def test_the_amd_verifier_decides_every_report(monkeypatch, tmp_path):
    """The real ``verify_snp_report_evidence`` runs chutes-attest's verifier (stubbed here) under
    the prediction's family and refuses an invalid, malformed, empty or oversized report.
    """

    module = _load("gpu_evidence_real_verifier", "gpu-evidence.py")
    import chutes_attest.snp_verify as snp_verify

    seen = []

    async def verdict(report, *, model, **kwargs):
        seen.append((report.measurement, model, kwargs))
        valid = report.measurement == _digest(NAMES[0])
        return SimpleNamespace(
            valid=valid, errors=[] if valid else ["VCEK chain rejected"]
        )

    monkeypatch.setattr(snp_verify, "verify_snp_report", verdict)
    good = tmp_path / "good.report"
    good.write_bytes(_report(_digest(NAMES[0])))
    report = asyncio.run(
        module.verify_snp_report_evidence(good, processor_model="Genoa")
    )
    assert report.measurement == _digest(NAMES[0]) and report.vmpl == 0
    assert seen == [
        (_digest(NAMES[0]), "Genoa", {})
    ]  # KDS chain, no inline certificates
    bad = tmp_path / "bad.report"
    bad.write_bytes(_report(_digest(NAMES[1])))
    with pytest.raises(
        ValueError, match="failed AMD verification.*VCEK chain rejected"
    ):
        asyncio.run(module.verify_snp_report_evidence(bad, processor_model="Genoa"))
    for payload, message in (
        (b"", "empty or oversized"),
        (b"\0" * 5000, "empty or oversized"),
        (b"\2\0\0\0" + b"\0" * 64, "malformed"),
    ):
        bad.write_bytes(payload)
        with pytest.raises(ValueError, match=message):
            asyncio.run(module.verify_snp_report_evidence(bad, processor_model="Genoa"))


def test_the_cli_verifies_snp_evidence_only_for_a_v5_prediction(
    evidence_module, tmp_path, monkeypatch
):
    directory = _evidence(tmp_path)
    prediction = tmp_path / "prediction.json"
    prediction.write_text(json.dumps(_prediction()))
    output = tmp_path / "verified.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gpu-evidence.py",
            "--tee-type",
            "sev-snp",
            "--prediction",
            str(prediction),
            "--evidence-dir",
            str(directory),
            "--output",
            str(output),
        ],
    )
    assert evidence_module.main() == 0
    document = json.loads(output.read_text())
    assert document["schema"] == "chutes.gpu-hardware-verification"
    assert [item["measurement_name"] for item in document["hardware_evidence"]] == list(
        NAMES
    )
    tdx_shaped = {**_prediction(), "schema_version": 4}
    prediction.write_text(json.dumps(tdx_shaped))
    with pytest.raises(SystemExit):
        evidence_module.main()


def test_capture_writes_the_snp_report_and_keeps_the_tdx_path(monkeypatch, tmp_path):
    capture = _load("gpu_hardware_capture", "gpu-hardware-capture.py")
    prediction = {"schema_version": 5, "measurements": [{"name": NAMES[0]}]}
    payload = (
        json.dumps(prediction, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        + "\n"
    ).encode()
    path = tmp_path / "prediction.json"
    path.write_bytes(payload)
    cert = tmp_path / "server.crt"
    cert.write_text("cert\n")
    nonces = []

    class Provider:
        async def get_quote(self, nonce, cert_path):
            nonces.append((nonce, cert_path))
            return b"snp-report"

    monkeypatch.setattr(capture, "SnpQuoteProvider", Provider)
    tdx_calls = []
    monkeypatch.setattr(
        capture, "TdxQuoteProvider", lambda: tdx_calls.append(1) or Provider()
    )
    args = SimpleNamespace(
        prediction=path,
        measurement_name=NAMES[0],
        cert=cert,
        output=tmp_path / "out",
        tee_type="sev-snp",
    )
    asyncio.run(capture.capture(args))
    assert (tmp_path / "out" / f"{NAMES[0]}.report").read_bytes() == b"snp-report"
    assert not (tmp_path / "out" / f"{NAMES[0]}.ccel").exists() and not tdx_calls
    expected_nonce = hashlib.sha256(payload + NAMES[0].encode()).hexdigest()
    assert nonces == [(expected_nonce, str(cert))]
    # A TDX-shaped prediction is refused under sev-snp; the TDX path needs the CCEL.
    path.write_bytes(payload.replace(b'"schema_version":5', b'"schema_version":4'))
    with pytest.raises(ValueError, match="schema-version 5"):
        asyncio.run(capture.capture(args))
    args.tee_type = "tdx"
    monkeypatch.setattr(capture, "CCEL_EVENT_LOG", tmp_path / "no-ccel")
    with pytest.raises(ValueError, match="CCEL event log is unavailable"):
        asyncio.run(capture.capture(args))
