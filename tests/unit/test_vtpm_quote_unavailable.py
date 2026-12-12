"""A transient failure of the image's vTPM quoter is a retryable 503.

A present quoter (a GCP SEV-SNP image) that fails, hangs past ``VTPM_QUOTE_TIMEOUT_SECONDS`` or
prints no usable quote makes ``/vtpm/quote`` and the CPU ``/attest`` answer 503 with
``Retry-After``, never a 404 (no vTPM) or a 200 without the quote. The quoter is a fake executable.
"""

import asyncio
import base64
import contextlib
import json
import os
import signal
import time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient
from loguru import logger

import chutes_guest_services.services.attestation as attestation_module
from chutes_guest_services.config import AttestationServiceConfig
from chutes_guest_services.services.attestation import AttestationServer

QUOTE = {
    "ak_cert": "YQ==",
    "quote_msg": "Yg==",
    "quote_sig": "Yw==",
    "pcrs": {"0": "aa" * 32},
}
NONCE = "d" * 64


def _quoter(tmp_path: Path, body: str) -> Path:
    """A fake ``chutes-vtpm-quote``: ``body`` is the shell script's body."""
    path = tmp_path / "chutes-vtpm-quote"
    path.write_text("#!/bin/sh\n" + body + "\n")
    path.chmod(0o755)
    return path


def _platform(monkeypatch, tmp_path, *, quoter_body=None, tpm=True):
    """Install the fake quoter (``None``: absent) and the fake ``/dev/tpm0`` presence."""
    real_exists = os.path.exists
    monkeypatch.setattr(
        attestation_module.os.path,
        "exists",
        lambda path: tpm if path == "/dev/tpm0" else real_exists(path),
    )
    binary = (
        _quoter(tmp_path, quoter_body)
        if quoter_body is not None
        else tmp_path / "absent-chutes-vtpm-quote"
    )
    monkeypatch.setattr(attestation_module, "_VTPM_QUOTE_BIN", str(binary))
    monkeypatch.setattr(
        attestation_module, "compute_cert_pubkey_hash", lambda: "e" * 64
    )
    # The public log route reads the event log after the quote; keep it absent here.
    monkeypatch.setattr(
        attestation_module, "_VTPM_EVENT_LOG", str(tmp_path / "no-event-log")
    )


@pytest.fixture
def warnings():
    lines = []
    sink = logger.add(lambda message: lines.append(str(message)), level="WARNING")
    yield lines
    logger.remove(sink)


def _public_client() -> TestClient:
    config = AttestationServiceConfig(
        hostname="test-node", tls_cert_path=None, tls_key_path=None, client_ca_path=None
    )
    return TestClient(AttestationServer(config).app)


FAILURES = {
    "nonzero-exit": "echo 'load GCE AK: tpm2: resource unavailable' >&2; exit 1",
    "malformed-output": "echo 'not json'",
    "missing-key": 'echo \'{"ak_cert": "YQ==", "quote_msg": "Yg=="}\'',
}


@pytest.mark.parametrize("failure", sorted(FAILURES))
def test_vtpm_quote_answers_503_with_retry_after_when_the_quoter_fails_now(
    monkeypatch, tmp_path, warnings, failure
):
    _platform(monkeypatch, tmp_path, quoter_body=FAILURES[failure])
    response = _public_client().get("/vtpm/quote", params={"nonce": NONCE})
    assert response.status_code == 503
    assert response.headers["Retry-After"] == str(
        attestation_module.VTPM_RETRY_AFTER_SECONDS
    )
    assert response.json() == {
        "detail": "GCE vTPM quote is temporarily unavailable; retry"
    }
    (line,) = [line for line in warnings if "GCE vTPM quote unavailable" in line]
    assert "WARNING" in line
    if failure == "nonzero-exit":
        assert "exited 1" in line and "load GCE AK: tpm2: resource unavailable" in line


# Zero-exit output that carries no usable quote.
UNUSABLE = {
    "null-values": {
        "ak_cert": None,
        "quote_msg": None,
        "quote_sig": None,
        "pcrs": None,
    },
    "empty-values": {"ak_cert": "", "quote_msg": "", "quote_sig": "", "pcrs": {}},
    "empty-ak-cert": {**QUOTE, "ak_cert": ""},
    "number-quote": {**QUOTE, "quote_msg": 5},
    "not-base64-signature": {**QUOTE, "quote_sig": "not base64!"},
    # Decodes only when invalid characters are discarded.
    "unvalidated-base64-signature": {**QUOTE, "quote_sig": "Y!Q=="},
    "no-pcrs": {**QUOTE, "pcrs": {}},
    "pcrs-not-a-map": {**QUOTE, "pcrs": ["aa" * 32]},
    "short-pcr-value": {**QUOTE, "pcrs": {"0": "aa"}},
    "non-hex-pcr-value": {**QUOTE, "pcrs": {"0": "zz" * 32}},
    "bad-pcr-index": {**QUOTE, "pcrs": {"x": "aa" * 32}},
    "pcr-index-over-31": {**QUOTE, "pcrs": {"32": "aa" * 32}},
    "not-an-object": [QUOTE],
}


@pytest.mark.parametrize("output", sorted(UNUSABLE))
@pytest.mark.parametrize("route", ["/vtpm/quote", "/attest"])
def test_zero_exit_output_without_a_usable_quote_is_503_never_200(
    monkeypatch, tmp_path, warnings, route, output
):
    _platform(
        monkeypatch, tmp_path, quoter_body=f"echo '{json.dumps(UNUSABLE[output])}'"
    )
    client = (
        _cpu_snp_client(monkeypatch, tmp_path)
        if route == "/attest"
        else _public_client()
    )
    response = client.get(route, params={"nonce": NONCE})
    assert response.status_code == 503
    assert response.headers["Retry-After"] == str(
        attestation_module.VTPM_RETRY_AFTER_SECONDS
    )
    (line,) = [line for line in warnings if "GCE vTPM quote unavailable" in line]
    assert "the vTPM quoter's output is unusable" in line


def test_a_hung_quoter_is_killed_and_reaped_and_answers_503_within_its_bound(
    monkeypatch, tmp_path, warnings
):
    pids = tmp_path / "pids"
    _platform(
        monkeypatch, tmp_path, quoter_body=f'echo "$$" >> "{pids}"\nexec sleep 20'
    )
    monkeypatch.setattr(
        attestation_module, "VTPM_QUOTE_TIMEOUT_SECONDS", 0.3, raising=False
    )
    started = time.monotonic()
    try:
        response = _public_client().get("/vtpm/quote", params={"nonce": NONCE})
        elapsed = time.monotonic() - started
        (pid,) = [int(value) for value in pids.read_text().split()]
        with pytest.raises(ProcessLookupError):  # neither running nor a zombie
            os.kill(pid, 0)
    finally:
        for value in pids.read_text().split() if pids.exists() else []:
            with contextlib.suppress(ProcessLookupError):
                os.kill(int(value), signal.SIGKILL)  # only this test's quoter
    assert response.status_code == 503
    assert response.headers["Retry-After"] == str(
        attestation_module.VTPM_RETRY_AFTER_SECONDS
    )
    assert elapsed < 5
    (line,) = [line for line in warnings if "GCE vTPM quote unavailable" in line]
    assert "did not finish within 0.3 s" in line


def test_the_quoter_that_cannot_start_is_unavailable_not_absent(
    monkeypatch, tmp_path, warnings
):
    """A quoter file that exists but cannot be executed (spawn OSError) is a failure, not an absence."""
    _platform(monkeypatch, tmp_path, quoter_body="exit 0")
    (tmp_path / "chutes-vtpm-quote").chmod(0o644)
    response = _public_client().get("/vtpm/quote", params={"nonce": NONCE})
    assert response.status_code == 503
    assert "Retry-After" in response.headers
    assert any("PermissionError" in line for line in warnings)


@pytest.mark.parametrize("missing", ["quoter", "tpm"])
def test_no_vtpm_on_this_tee_keeps_its_404(monkeypatch, tmp_path, warnings, missing):
    """No quoter (every image but GCP SEV-SNP) or no TPM device: a 404. A quoter without its
    TPM device is logged at warning so a capture records which branch answered; an image without
    the quoter logs nothing."""
    _platform(
        monkeypatch,
        tmp_path,
        quoter_body=None if missing == "quoter" else "exit 1",
        tpm=missing != "tpm",
    )
    response = _public_client().get("/vtpm/quote", params={"nonce": NONCE})
    assert response.status_code == 404
    assert response.json() == {
        "detail": "No GCE vTPM quote available on this instance."
    }
    assert "Retry-After" not in response.headers
    if missing == "tpm":
        (line,) = warnings
        assert "quoter is present but /dev/tpm0 is absent; answering as no vTPM" in line
    else:
        assert warnings == []


def test_a_working_quoter_is_served_through_the_real_generator(monkeypatch, tmp_path):
    _platform(monkeypatch, tmp_path, quoter_body=f"echo '{json.dumps(QUOTE)}'")
    response = _public_client().get("/vtpm/quote", params={"nonce": NONCE})
    assert response.status_code == 200
    body = response.json()
    assert {key: body[key] for key in QUOTE} == QUOTE
    assert body["event_log"] is None and body["event_log_sha256"] is None


def test_only_the_quote_fields_leave_the_service(monkeypatch, tmp_path):
    """The quoter's other output (the real one echoes its
    ``nonce``) is dropped; only ``VTPM_QUOTE_FIELDS`` reach either route."""
    output = {**QUOTE, "nonce": "ab" * 32, "extra": "x"}
    _platform(monkeypatch, tmp_path, quoter_body=f"echo '{json.dumps(output)}'")
    assert asyncio.run(attestation_module._gen_vtpm_quote(NONCE)) == QUOTE
    body = _public_client().get("/vtpm/quote", params={"nonce": NONCE}).json()
    assert "nonce" not in body and "extra" not in body
    assert {key: body[key] for key in QUOTE} == QUOTE
    attest = _cpu_snp_client(monkeypatch, tmp_path).get(
        "/attest", params={"nonce": NONCE}
    )
    assert attest.json()["vtpm_quote"] == QUOTE


@pytest.mark.asyncio
async def test_the_generator_distinguishes_absence_from_failure(monkeypatch, tmp_path):
    _platform(monkeypatch, tmp_path, quoter_body=None)
    assert await attestation_module._gen_vtpm_quote(NONCE) is None
    _platform(monkeypatch, tmp_path, quoter_body="exit 3")
    with pytest.raises(attestation_module.VtpmQuoteUnavailable, match="exited 3"):
        await attestation_module._gen_vtpm_quote(NONCE)


FAKE_BENCHMARK = {
    "schema_version": 1,
    "cpu_cores": 2,
    "ram_gb": 8,
    "int_score": 1.0,
    "float_score": 1.0,
    "memory_bandwidth_mb_s": 1.0,
    "hash_score": 1.0,
    "composite_score": 1.0,
    "duration_ms": 1,
}


def _cpu_snp_client(monkeypatch, tmp_path: Path) -> TestClient:
    """The CPU ``/attest`` construction on SEV-SNP."""
    provider = MagicMock()
    provider.get_quote = AsyncMock(return_value=b"fake-report")
    provider.last_cert_chain = b"fake-chain"
    monkeypatch.setattr(attestation_module, "detect_tee_type", lambda: "sev-snp")
    monkeypatch.setattr(attestation_module, "get_quote_provider", lambda _t: provider)
    monkeypatch.setattr(
        attestation_module, "run_cpu_benchmark", lambda *a, **k: FAKE_BENCHMARK
    )
    monkeypatch.setenv("CPU_ONLY", "true")
    config = AttestationServiceConfig(
        hostname="test-cpu-node",
        tls_cert_path=None,
        tls_key_path=None,
        client_ca_path=None,
        uds_path=tmp_path / "a.sock",
        PUBLIC_ROUTES_ONLY=False,
    )
    return TestClient(AttestationServer(config).app)


def test_cpu_attest_never_answers_200_without_the_quote_of_a_failing_quoter(
    monkeypatch, tmp_path, warnings
):
    _platform(monkeypatch, tmp_path, quoter_body="echo 'quote: busy' >&2; exit 1")
    response = _cpu_snp_client(monkeypatch, tmp_path).get(
        "/attest", params={"nonce": NONCE}
    )
    assert response.status_code == 503
    assert response.headers["Retry-After"] == str(
        attestation_module.VTPM_RETRY_AFTER_SECONDS
    )
    assert any("quote: busy" in line for line in warnings)


def test_cpu_attest_without_a_vtpm_keeps_its_null_quote(monkeypatch, tmp_path):
    _platform(monkeypatch, tmp_path, quoter_body=None)
    response = _cpu_snp_client(monkeypatch, tmp_path).get(
        "/attest", params={"nonce": NONCE}
    )
    assert response.status_code == 200
    data = response.json()
    assert data["vtpm_quote"] is None
    assert data["snp_report"] == base64.b64encode(b"fake-report").decode("ascii")


def test_cpu_attest_carries_the_quote_of_a_working_quoter(monkeypatch, tmp_path):
    _platform(monkeypatch, tmp_path, quoter_body=f"echo '{json.dumps(QUOTE)}'")
    response = _cpu_snp_client(monkeypatch, tmp_path).get(
        "/attest", params={"nonce": NONCE}
    )
    assert response.status_code == 200
    assert response.json()["vtpm_quote"] == QUOTE
