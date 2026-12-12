import asyncio
import base64
import json
import os
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from chutes_guest_services.benchmark import composite_score, run_cpu_benchmark
from chutes_guest_services.config import AttestationServiceConfig
from chutes_guest_services.models import DeviceInfo
from chutes_guest_services.exceptions import NvTrustException
from chutes_guest_services.providers.gpu import sanitize_gpu_id
from chutes_guest_services.providers.nvtrust import NvEvidenceProvider
from chutes_guest_services.responses import CpuBenchmarkResult
from chutes_guest_services.services.attestation import AttestationServer


def _uds_socket() -> Path:
    """A Unix-socket path whose directory exists (the config validates the directory)."""
    return Path(tempfile.mkdtemp(prefix="attestation-uds-")) / "attestation.sock"


@pytest.fixture
def sample_devices():
    return [
        DeviceInfo(
            uuid="d52bd15208478ba8ca49e07ec1f002e6",
            name="NVIDIA H200",
            memory=150_754_820_096,
            major=9,
            minor=0,
            clock_rate=1_980_000.0,
            ecc=True,
            model_short_ref="h200",
        ),
        DeviceInfo(
            uuid="d1cddac2cd1195eedcfe291ce243bf32",
            name="NVIDIA H200",
            memory=150_754_820_096,
            major=9,
            minor=0,
            clock_rate=1_980_000.0,
            ecc=True,
            model_short_ref="h200",
        ),
    ]


@pytest.fixture
def attestation_client(monkeypatch, sample_devices):
    class FakeGpuDeviceProvider:
        def __init__(self, devices):
            self.devices = devices
            self.calls = []

        def get_device_info(self, gpu_ids):
            self.calls.append(gpu_ids)
            if not gpu_ids:
                return self.devices

            formatted = [sanitize_gpu_id(gpu_id) for gpu_id in gpu_ids]
            return [device for device in self.devices if device.uuid in formatted]

    provider = FakeGpuDeviceProvider(sample_devices)

    tdx_provider = MagicMock()
    tdx_provider.get_quote = AsyncMock(return_value=b"fake-quote")

    nvtrust_provider = MagicMock()
    nvtrust_provider.__enter__.return_value = nvtrust_provider
    nvtrust_provider.__exit__.return_value = False
    nvtrust_provider.get_evidence = AsyncMock(return_value='[{"evidence": "ok"}]')

    # The GPU/nvtrust providers are imported lazily inside the request handlers (so a
    # CPU-only image without pynvml can run the service); patch them at their source
    # modules, which is where the lazy imports resolve.
    monkeypatch.setattr(
        "chutes_guest_services.providers.gpu.GpuDeviceProvider",
        lambda: provider,
    )
    monkeypatch.setattr(
        "chutes_guest_services.services.attestation.TdxQuoteProvider",
        lambda: tdx_provider,
    )
    monkeypatch.setattr(
        "chutes_guest_services.providers.nvtrust.NvEvidenceProvider",
        lambda: nvtrust_provider,
    )

    # Unix-socket mode: the guest-local routes (/attest, /devices, /nvtrust/evidence) are served
    # only there; a TCP-mode client gets 404 for them.
    config = AttestationServiceConfig(
        hostname="test-node",
        tls_cert_path=None,
        tls_key_path=None,
        client_ca_path=None,
        uds_path=_uds_socket(),
    )
    server = AttestationServer(config)
    client = TestClient(server.app)
    client.gpu_provider = provider
    client.tdx_provider = tdx_provider
    client.nvtrust_provider = nvtrust_provider
    return client


def test_get_devices_with_repeated_query_params(attestation_client):
    response = attestation_client.get(
        "/devices",
        params=[
            ("gpu_ids", "GPU-d52bd152-0847-8ba8-ca49-e07ec1f002e6"),
            ("gpu_ids", "GPU-d1cddac2-cd11-95ee-dcfe-291ce243bf32"),
        ],
    )

    assert response.status_code == 200
    payload = response.json()
    assert {device["uuid"] for device in payload} == {
        "d52bd15208478ba8ca49e07ec1f002e6",
        "d1cddac2cd1195eedcfe291ce243bf32",
    }


def test_get_devices_with_comma_separated_gpu_ids(attestation_client):
    response = attestation_client.get(
        "/devices",
        params={
            "gpu_ids": ",".join(
                [
                    "GPU-d52bd152-0847-8ba8-ca49-e07ec1f002e6",
                    "GPU-d1cddac2-cd11-95ee-dcfe-291ce243bf32",
                ]
            )
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert {device["uuid"] for device in payload} == {
        "d52bd15208478ba8ca49e07ec1f002e6",
        "d1cddac2cd1195eedcfe291ce243bf32",
    }


def test_attest_with_comma_separated_gpu_ids(attestation_client):
    nonce = "a" * 64
    response = attestation_client.get(
        "/attest",
        params={
            "nonce": nonce,
            "gpu_ids": "GPU-1,GPU-2",
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert data["tdx_quote"] == "ZmFrZS1xdW90ZQ=="  # base64 of fake quote
    assert (
        data["nvtrust_evidence"]
        == attestation_client.nvtrust_provider.get_evidence.return_value
    )

    attestation_client.tdx_provider.get_quote.assert_awaited_once_with(nonce)
    attestation_client.nvtrust_provider.get_evidence.assert_awaited_once_with(
        "test-node",
        nonce,
        ["GPU-1", "GPU-2"],
    )


def test_nvtrust_endpoint_with_comma_separated_gpu_ids(attestation_client):
    response = attestation_client.get(
        "/nvtrust/evidence",
        params={
            "name": "custom-node",
            "nonce": "123",
            "gpu_ids": "GPU-a,GPU-b",
        },
    )

    assert response.status_code == 200
    assert (
        response.json() == attestation_client.nvtrust_provider.get_evidence.return_value
    )

    attestation_client.nvtrust_provider.get_evidence.assert_awaited_once_with(
        "custom-node",
        "123",
        ["GPU-a", "GPU-b"],
    )


def test_nvtrust_evidence_is_reordered_into_requested_uuid_order(monkeypatch):
    first = "GPU-d52bd152-0847-8ba8-ca49-e07ec1f002e6"
    second = "GPU-d1cddac2-cd11-95ee-dcfe-291ce243bf32"
    provider = NvEvidenceProvider()
    monkeypatch.setattr(provider, "_get_gpu_ids", lambda: [second, first])
    evidence = json.dumps([{"evidence": "second"}, {"evidence": "first"}])

    filtered = json.loads(provider._filter_evidence(evidence, [first, second]))

    assert filtered == [{"evidence": "first"}, {"evidence": "second"}]


@pytest.mark.parametrize(
    ("evidence", "requested"),
    [
        (json.dumps([{"evidence": "only-one"}]), ["GPU-d52bd152-0847-8ba8-ca49-e07ec1f002e6"]),
        (
            json.dumps([{"evidence": "first"}, {"evidence": "second"}]),
            [
                "GPU-d52bd152-0847-8ba8-ca49-e07ec1f002e6",
                "GPU-d52bd152-0847-8ba8-ca49-e07ec1f002e6",
            ],
        ),
    ],
)
def test_nvtrust_evidence_binding_rejects_incomplete_or_duplicate_requests(
    monkeypatch, evidence, requested
):
    provider = NvEvidenceProvider()
    monkeypatch.setattr(
        provider,
        "_get_gpu_ids",
        lambda: [
            "GPU-d52bd152-0847-8ba8-ca49-e07ec1f002e6",
            "GPU-d1cddac2-cd11-95ee-dcfe-291ce243bf32",
        ],
    )

    with pytest.raises(NvTrustException, match="cannot be bound"):
        provider._filter_evidence(evidence, requested)


def _seed_configfs_report(report_dir, *, provider="tdx_guest", quote=b"\x04\x00quote"):
    """Emulate the kernel populating a configfs-tsm report group's attributes."""
    real_mkdir = os.mkdir

    def seeding_mkdir(path, *args, **kwargs):
        real_mkdir(path, *args, **kwargs)
        Path(path, "provider").write_text(f"{provider}\n")
        Path(path, "outblob").write_bytes(quote)

    return seeding_mkdir


def _configfs_rmdir(captured=None):
    """Emulate configfs group removal: drop attribute files then remove the dir.

    A plain ``os.rmdir`` would fail on the seeded real attribute files, and
    ``shutil.rmtree`` recurses into the patched ``os.rmdir``; this captures the
    real functions up front and removes the children explicitly.
    """
    real_rmdir = os.rmdir

    def fake_rmdir(path):
        if captured is not None:
            captured["inblob"] = Path(path, "inblob").read_bytes()
        for name in os.listdir(path):
            os.remove(os.path.join(path, name))
        real_rmdir(path)

    return fake_rmdir


def test_tdx_get_quote_uses_configfs_when_available(monkeypatch, tmp_path):
    """configfs-tsm backend is used when the report dir exists; returns outblob."""
    from chutes_guest_services.providers import base, tdx

    report_root = tmp_path / "tsm" / "report"
    report_root.mkdir(parents=True)
    # The configfs flow lives in the shared base provider: patch the dir there.
    monkeypatch.setattr(base, "CONFIGFS_TSM_REPORT_DIR", str(report_root))
    # Exercise only the backend, not the openssl cert-hash subprocess.
    monkeypatch.setattr(
        tdx.TdxQuoteProvider, "_get_cert_hash", lambda self, cert_path: "b" * 64
    )

    fake_quote = b"\x04\x00" + bytes(8000)
    monkeypatch.setattr(
        tdx.os, "mkdir", _seed_configfs_report(report_root, quote=fake_quote)
    )
    monkeypatch.setattr(tdx.os, "rmdir", _configfs_rmdir())

    quote = asyncio.run(tdx.TdxQuoteProvider().get_quote("a" * 64))

    assert quote == fake_quote
    # report group is cleaned up afterwards
    assert list(report_root.iterdir()) == []


def test_tdx_configfs_writes_decoded_report_data(monkeypatch, tmp_path):
    """The 128 hex-char report data is written to inblob as 64 raw bytes."""
    from chutes_guest_services.providers import base, tdx

    report_root = tmp_path / "report"
    report_root.mkdir(parents=True)
    monkeypatch.setattr(base, "CONFIGFS_TSM_REPORT_DIR", str(report_root))
    monkeypatch.setattr(
        tdx.TdxQuoteProvider, "_get_cert_hash", lambda self, cert_path: "b" * 64
    )
    monkeypatch.setattr(tdx.os, "mkdir", _seed_configfs_report(report_root))

    captured = {}
    monkeypatch.setattr(tdx.os, "rmdir", _configfs_rmdir(captured))

    nonce = "a" * 64
    asyncio.run(tdx.TdxQuoteProvider().get_quote(nonce))

    assert captured["inblob"] == bytes.fromhex(nonce + "b" * 64)
    assert len(captured["inblob"]) == base.REPORT_DATA_BYTES


def test_tdx_configfs_provider_mismatch_raises(monkeypatch, tmp_path):
    """A non-TDX provider value is rejected and the report group is cleaned up."""
    from chutes_guest_services.providers import base, tdx

    report_root = tmp_path / "report"
    report_root.mkdir(parents=True)
    monkeypatch.setattr(base, "CONFIGFS_TSM_REPORT_DIR", str(report_root))
    monkeypatch.setattr(
        tdx.TdxQuoteProvider, "_get_cert_hash", lambda self, cert_path: "c" * 64
    )
    monkeypatch.setattr(
        tdx.os, "mkdir", _seed_configfs_report(report_root, provider="sev_guest")
    )
    monkeypatch.setattr(tdx.os, "rmdir", _configfs_rmdir())

    with pytest.raises(tdx.TdxQuoteException):
        asyncio.run(tdx.TdxQuoteProvider().get_quote("a" * 64))

    assert list(report_root.iterdir()) == []


def test_tdx_falls_back_to_qgs_when_no_configfs(monkeypatch, tmp_path):
    """When configfs-tsm is absent but the QGS binary exists, use the QGS path."""
    from chutes_guest_services.providers import base, tdx

    monkeypatch.setattr(base, "CONFIGFS_TSM_REPORT_DIR", str(tmp_path / "absent"))
    monkeypatch.setattr(
        tdx.TdxQuoteProvider, "_get_cert_hash", lambda self, cert_path: "e" * 64
    )
    monkeypatch.setattr(
        tdx.os.path, "exists", lambda p: p == tdx.QUOTE_GENERATOR_BINARY
    )
    qgs = AsyncMock(return_value=b"qgs-quote")
    monkeypatch.setattr(tdx.TdxQuoteProvider, "_generate_quote_qgs", qgs)

    quote = asyncio.run(tdx.TdxQuoteProvider().get_quote("a" * 64))

    assert quote == b"qgs-quote"
    qgs.assert_awaited_once()


def test_tdx_no_backend_available_raises(monkeypatch, tmp_path):
    """With neither configfs-tsm nor the QGS binary, get_quote raises clearly."""
    from chutes_guest_services.providers import base, tdx

    monkeypatch.setattr(base, "CONFIGFS_TSM_REPORT_DIR", str(tmp_path / "absent"))
    monkeypatch.setattr(tdx, "QUOTE_GENERATOR_BINARY", str(tmp_path / "no-binary"))
    monkeypatch.setattr(
        tdx.TdxQuoteProvider, "_get_cert_hash", lambda self, cert_path: "d" * 64
    )

    with pytest.raises(tdx.TdxQuoteException):
        asyncio.run(tdx.TdxQuoteProvider().get_quote("a" * 64))


def test_cpu_benchmark_shape_and_determinism():
    """Benchmark returns the exact schema; keys are deterministic across runs."""
    result = run_cpu_benchmark(budget_s=0.02)

    expected_keys = {
        "schema_version",
        "cpu_cores",
        "ram_gb",
        "int_score",
        "float_score",
        "memory_bandwidth_mb_s",
        "hash_score",
        "composite_score",
        "duration_ms",
    }
    assert set(result) == expected_keys
    # Result keys must match the response schema (guards against drift).
    assert set(result) == set(CpuBenchmarkResult.model_fields)

    assert result["schema_version"] == 1
    assert isinstance(result["cpu_cores"], int)
    assert result["cpu_cores"] == (os.cpu_count() or 1)
    assert isinstance(result["ram_gb"], int) and result["ram_gb"] >= 1
    assert isinstance(result["duration_ms"], int) and result["duration_ms"] > 0

    for key in (
        "int_score",
        "float_score",
        "memory_bandwidth_mb_s",
        "hash_score",
        "composite_score",
    ):
        assert isinstance(result[key], float)
        assert result[key] > 0

    # composite_score is the documented weighted geometric mean of the sub-scores.
    assert result["composite_score"] == composite_score(
        result["int_score"],
        result["float_score"],
        result["memory_bandwidth_mb_s"],
        result["hash_score"],
    )

    # The result validates against the response schema unchanged.
    assert CpuBenchmarkResult(**result).composite_score == result["composite_score"]

    # Keys and host-derived fields are stable across runs (determinism).
    again = run_cpu_benchmark(budget_s=0.02)
    assert set(again) == set(result)
    assert again["schema_version"] == result["schema_version"]
    assert again["cpu_cores"] == result["cpu_cores"]
    assert again["ram_gb"] == result["ram_gb"]


def test_composite_score_weighting_is_weighted_geometric_mean():
    """composite_score matches the documented weighted geometric mean."""
    int_score, float_score, mem, hsh = 10.0, 20.0, 5000.0, 1500.0
    expected = round(
        (int_score**0.30) * (float_score**0.30) * (mem**0.25) * (hsh**0.15),
        3,
    )
    assert composite_score(int_score, float_score, mem, hsh) == expected


FAKE_BENCHMARK = {
    "schema_version": 1,
    "cpu_cores": 8,
    "ram_gb": 32,
    "int_score": 12.5,
    "float_score": 9.25,
    "memory_bandwidth_mb_s": 5000.0,
    "hash_score": 1500.0,
    "composite_score": 321.0,
    "duration_ms": 1234,
}


def _cpu_only_client(monkeypatch, provider, tee_type):
    """TestClient for a cpu_only service with the quote provider + TEE type faked."""
    import chutes_guest_services.services.attestation as attestation_module

    monkeypatch.setattr(attestation_module, "detect_tee_type", lambda: tee_type)
    monkeypatch.setattr(attestation_module, "get_quote_provider", lambda t: provider)
    monkeypatch.setattr(
        attestation_module, "run_cpu_benchmark", lambda *a, **k: FAKE_BENCHMARK
    )

    def _nv_must_not_be_used(*args, **kwargs):
        raise AssertionError("NvEvidenceProvider must not be used in cpu_only mode")

    # The CPU path must never touch the NVIDIA stack (lazily imported from providers.nvtrust).
    nv_mock = MagicMock(side_effect=_nv_must_not_be_used)
    monkeypatch.setattr("chutes_guest_services.providers.nvtrust.NvEvidenceProvider", nv_mock)

    monkeypatch.setenv("CPU_ONLY", "true")
    # /attest is served only on the Unix socket and a CPU_ONLY socket withholds it, so this helper
    # passes the development override (PUBLIC_ROUTES_ONLY=False, the field's alias: the settings
    # take aliased fields only by alias) as a constructor argument, never through the environment
    # (later configs of a test would inherit it).
    config = AttestationServiceConfig(
        hostname="cpu-node",
        tls_cert_path=None,
        tls_key_path=None,
        client_ca_path=None,
        uds_path=_uds_socket(),
        PUBLIC_ROUTES_ONLY=False,
    )
    assert config.cpu_only is True
    assert config.restrict_to_public_routes is False
    client = TestClient(AttestationServer(config).app)
    client.nv_mock = nv_mock
    return client


def test_tdx_event_log_endpoint_returns_replay_bytes(monkeypatch, tmp_path):
    import hashlib

    import chutes_guest_services.services.attestation as attestation_module

    event_log = b"synthetic public TCG2 event log"
    path = tmp_path / "CCEL"
    path.write_bytes(event_log)
    table_loader = tmp_path / "table-loader"
    rsdp = tmp_path / "rsdp"
    acpi = tmp_path / "acpi"
    smbios = tmp_path / "smbios"
    dmi = tmp_path / "dmi"
    table_loader.write_bytes(b"table-loader")
    rsdp.write_bytes(b"rsdp")
    acpi.write_bytes(b"acpi")
    smbios.write_bytes(b"smbios")
    dmi.write_bytes(b"dmi")
    monkeypatch.setattr(attestation_module, "_TDX_CCEL_EVENT_LOG", str(path))
    monkeypatch.setattr(
        attestation_module,
        "_TDX_PLATFORM_FILES",
        {
            "table_loader": str(table_loader),
            "acpi_rsdp": str(rsdp),
            "acpi_tables": str(acpi),
            "smbios_tables": str(smbios),
            "dmi_tables": str(dmi),
        },
    )
    config = AttestationServiceConfig(
        hostname="test",
        CPU_ONLY=True,
        port=8000,
        tls_cert_path=None,
        tls_key_path=None,
        client_ca_path=None,
    )
    response = TestClient(AttestationServer(config).app).get("/tdx/event-log")

    assert response.status_code == 200
    assert response.json()["sha256"] == hashlib.sha256(event_log).hexdigest()
    assert response.json()["event_log"]
    assert set(response.json()["platform_files"]) == {
        "table_loader",
        "acpi_rsdp",
        "acpi_tables",
        "smbios_tables",
        "dmi_tables",
    }


def test_tdx_event_log_endpoint_skips_qemu_only_files_on_gcp(monkeypatch, tmp_path):
    import chutes_guest_services.services.attestation as attestation_module

    event_log = tmp_path / "CCEL"
    event_log.write_bytes(b"synthetic GCP TCG2 event log")
    dmi = tmp_path / "dmi"
    dmi.write_bytes(b"gcp-dmi")
    monkeypatch.setattr(attestation_module, "_TDX_CCEL_EVENT_LOG", str(event_log))
    monkeypatch.setattr(
        attestation_module,
        "_TDX_PLATFORM_FILES",
        {
            "table_loader": str(tmp_path / "missing-table-loader"),
            "acpi_rsdp": str(tmp_path / "missing-rsdp"),
            "acpi_tables": str(tmp_path / "missing-acpi"),
            "smbios_tables": str(tmp_path / "missing-smbios"),
            "dmi_tables": str(dmi),
        },
    )
    config = AttestationServiceConfig(
        hostname="test",
        CPU_ONLY=True,
        port=8000,
        tls_cert_path=None,
        tls_key_path=None,
        client_ca_path=None,
    )

    response = TestClient(AttestationServer(config).app).get("/tdx/event-log")

    assert response.status_code == 200
    assert set(response.json()["platform_files"]) == {"dmi_tables"}


CPU_ATTEST_KEYS = {
    "tdx_quote",
    "snp_report",
    "snp_cert_chain",
    "vtpm_quote",
    "tee_type",
    "nvtrust_evidence",
    "benchmark",
}


def test_attest_cpu_only_mode_tdx(monkeypatch):
    """cpu_only /attest on TDX returns the CPU contract response without GPU evidence."""
    provider = MagicMock()
    provider.get_quote = AsyncMock(return_value=b"fake-quote")
    provider.last_cert_chain = None
    client = _cpu_only_client(monkeypatch, provider, "tdx")

    nonce = "a" * 64
    response = client.get("/attest", params={"nonce": nonce})

    assert response.status_code == 200
    data = response.json()
    assert set(data.keys()) == CPU_ATTEST_KEYS
    assert data["tee_type"] == "tdx"
    assert data["tdx_quote"] == base64.b64encode(b"fake-quote").decode("utf-8")
    assert data["snp_report"] is None
    assert data["snp_cert_chain"] is None
    assert data["vtpm_quote"] is None
    assert data["nvtrust_evidence"] is None
    assert data["benchmark"] == FAKE_BENCHMARK

    provider.get_quote.assert_awaited_once_with(nonce)
    client.nv_mock.assert_not_called()


def test_attest_cpu_only_mode_snp(monkeypatch):
    """cpu_only /attest on SEV-SNP returns snp_report + inline cert chain, no tdx_quote."""
    provider = MagicMock()
    provider.get_quote = AsyncMock(return_value=b"fake-report")
    provider.last_cert_chain = b"fake-chain"
    client = _cpu_only_client(monkeypatch, provider, "sev-snp")
    # No vTPM quoter binary on the test host -> vtpm_quote is null (bare-metal SNP shape).

    nonce = "b" * 64
    response = client.get("/attest", params={"nonce": nonce})

    assert response.status_code == 200
    data = response.json()
    assert set(data.keys()) == CPU_ATTEST_KEYS
    assert data["tee_type"] == "sev-snp"
    assert data["tdx_quote"] is None
    assert data["snp_report"] == base64.b64encode(b"fake-report").decode("utf-8")
    assert data["snp_cert_chain"] == base64.b64encode(b"fake-chain").decode("utf-8")
    assert data["nvtrust_evidence"] is None
    assert data["benchmark"] == FAKE_BENCHMARK
    client.nv_mock.assert_not_called()


@pytest.mark.parametrize(
    "bad_nonce",
    ["a" * 63, "a" * 65, "A" * 64, "g" * 64],
)
def test_tdx_report_data_rejects_noncanonical_nonce(monkeypatch, bad_nonce):
    from chutes_guest_services.providers import tdx

    monkeypatch.setattr(
        tdx.TdxQuoteProvider,
        "_get_cert_hash",
        lambda self, cert_path: "b" * 64,
    )
    with pytest.raises(
        tdx.TdxQuoteException, match="nonce must be exactly 64 lowercase"
    ):
        tdx.TdxQuoteProvider()._build_report_data(bad_nonce)


@pytest.mark.parametrize(
    "bad_cert_hash",
    ["b" * 63, "b" * 65, "B" * 64, "z" * 64],
)
def test_tdx_report_data_rejects_noncanonical_cert_hash(monkeypatch, bad_cert_hash):
    from chutes_guest_services.providers import tdx

    monkeypatch.setattr(
        tdx.TdxQuoteProvider,
        "_get_cert_hash",
        lambda self, cert_path: bad_cert_hash,
    )
    with pytest.raises(tdx.TdxQuoteException, match="certificate public-key hash"):
        tdx.TdxQuoteProvider()._build_report_data("a" * 64)


def test_tdx_report_data_is_exact_nonce_then_certificate_hash(monkeypatch):
    from chutes_guest_services.providers import tdx

    nonce = bytes(range(32)).hex()
    cert_hash = bytes(range(32, 64)).hex()
    monkeypatch.setattr(tdx.TdxQuoteProvider, "_get_cert_hash", lambda *_: cert_hash)
    report_data = tdx.TdxQuoteProvider()._build_report_data(nonce)
    assert bytes.fromhex(report_data) == bytes(range(64))


# --- network-reachable quote routes bind the public-quote report_data tag ----------


def _public_client():
    """TestClient for the service with TLS off (the transport is irrelevant to the slot)."""
    config = AttestationServiceConfig(
        hostname="public-node", tls_cert_path=None, tls_key_path=None, client_ca_path=None
    )
    return TestClient(AttestationServer(config).app)


def _fake_provider(*, cert_chain=None):
    provider = MagicMock()
    provider.get_quote = AsyncMock(return_value=b"fake-quote")
    provider.last_cert_chain = cert_chain
    return provider


def test_tdx_quote_route_binds_the_public_tag(monkeypatch):
    """/tdx/quote never quotes caller bytes raw."""
    import chutes_guest_services.services.attestation as attestation_module
    from chutes_guest_common.report_data_tags import PUBLIC_QUOTE_TAG

    provider = _fake_provider()
    monkeypatch.setattr(attestation_module, "TdxQuoteProvider", lambda: provider)
    nonce = "a" * 64
    response = _public_client().get("/tdx/quote", params={"nonce": nonce})
    assert response.status_code == 200
    assert response.json() == base64.b64encode(b"fake-quote").decode("utf-8")
    provider.get_quote.assert_awaited_once_with(nonce, tag=PUBLIC_QUOTE_TAG)


def test_snp_report_route_binds_the_public_tag(monkeypatch):
    import chutes_guest_services.providers.snp as snp_module
    from chutes_guest_common.report_data_tags import PUBLIC_QUOTE_TAG

    provider = _fake_provider()
    monkeypatch.setattr(snp_module, "SnpQuoteProvider", lambda: provider)
    nonce = "b" * 64
    response = _public_client().get("/snp/report", params={"nonce": nonce})
    assert response.status_code == 200
    assert response.json() == base64.b64encode(b"fake-quote").decode("utf-8")
    provider.get_quote.assert_awaited_once_with(nonce, tag=PUBLIC_QUOTE_TAG)


def test_snp_cert_chain_route_validates_and_tags(monkeypatch):
    import chutes_guest_services.providers.snp as snp_module
    from chutes_guest_common.report_data_tags import PUBLIC_QUOTE_TAG

    provider = _fake_provider(cert_chain=b"fake-chain")
    monkeypatch.setattr(snp_module, "SnpQuoteProvider", lambda: provider)
    client = _public_client()
    nonce = "c" * 64
    response = client.get("/snp/cert-chain", params={"nonce": nonce})
    assert response.status_code == 200
    assert response.json() == base64.b64encode(b"fake-chain").decode("utf-8")
    provider.get_quote.assert_awaited_once_with(nonce, tag=PUBLIC_QUOTE_TAG)
    assert client.get("/snp/cert-chain", params={"nonce": "zz" * 32}).status_code == 422
    provider.get_quote.assert_awaited_once()


def test_vtpm_quote_route_qualifies_the_tagged_slot(monkeypatch):
    """/vtpm/quote qualifying data is derived from the tagged public slot, never the raw nonce."""
    import hashlib

    import chutes_guest_services.services.attestation as attestation_module
    from chutes_guest_services.providers.base import vtpm_qualifying_data
    from chutes_guest_common.report_data_tags import report_data_nonce

    seen = []

    async def quoter(value):
        seen.append(value)
        return {"ak_cert": "YQ==", "quote_msg": "Yg==", "quote_sig": "Yw==", "pcrs": {"8": "0"}}

    monkeypatch.setattr(attestation_module, "_gen_vtpm_quote", quoter)
    nonce = "d" * 64
    response = _public_client().get("/vtpm/quote", params={"nonce": nonce})
    assert response.status_code == 200
    slot = report_data_nonce("public-quote", nonce)
    assert seen == [slot] and slot != nonce
    # The quoter binds sha256(slot || cert_pubkey_hash): the same channel binding as the SNP
    # report's report_data, over the tagged slot.
    cert_hash = "e" * 64
    assert vtpm_qualifying_data(slot, cert_hash) == hashlib.sha256(
        bytes.fromhex(slot) + bytes.fromhex(cert_hash)
    ).hexdigest()


# --- The GCE vTPM event log -------------------------

_VTPM_QUOTE = {
    "ak_cert": "YQ==",
    "quote_msg": "Yg==",
    "quote_sig": "Yw==",
    "pcrs": {"0": "aa"},
}
_VTPM_LOG = b"\x00\x00\x00\x00tcg2 crypto-agile event log fixture"


def _vtpm_log_path(monkeypatch, tmp_path, payload=None):
    """Point the service at a temporary event log (``payload`` None: absent)."""
    import chutes_guest_services.services.attestation as attestation_module

    path = tmp_path / "binary_bios_measurements"
    if payload is not None:
        path.write_bytes(payload)
    monkeypatch.setattr(attestation_module, "_VTPM_EVENT_LOG", str(path))
    return path


def test_vtpm_event_log_route_returns_the_log_and_its_sha256(monkeypatch, tmp_path):
    import hashlib

    _vtpm_log_path(monkeypatch, tmp_path, _VTPM_LOG)
    response = _public_client().get("/vtpm/event-log")
    assert response.status_code == 200
    assert response.json() == {
        "event_log": base64.b64encode(_VTPM_LOG).decode("ascii"),
        "sha256": hashlib.sha256(_VTPM_LOG).hexdigest(),
    }


@pytest.mark.parametrize("state", ["absent", "unreadable"])
def test_vtpm_event_log_route_404_names_the_log(monkeypatch, tmp_path, state):
    path = _vtpm_log_path(monkeypatch, tmp_path)
    if state == "unreadable":
        path.mkdir()  # open() fails with an OSError whoever runs the test
    response = _public_client().get("/vtpm/event-log")
    assert response.status_code == 404
    # Its own detail, never the public-routes guard's bare "Not Found".
    assert response.json() == {"detail": "GCE vTPM event log is unavailable"}


@pytest.mark.parametrize("state", ["empty", "oversized"])
def test_vtpm_event_log_route_500_when_empty_or_over_the_bound(
    monkeypatch, tmp_path, state
):
    import chutes_guest_services.services.attestation as attestation_module

    if state == "empty":
        _vtpm_log_path(monkeypatch, tmp_path, b"")
    else:
        monkeypatch.setattr(attestation_module, "_MAX_CCEL_BYTES", len(_VTPM_LOG) - 1)
        _vtpm_log_path(monkeypatch, tmp_path, _VTPM_LOG)
    response = _public_client().get("/vtpm/event-log")
    assert response.status_code == 500
    assert response.json() == {
        "detail": "GCE vTPM event log is empty or exceeds the size limit"
    }


@pytest.mark.parametrize(
    "state", ["present", "absent", "unreadable", "empty", "oversized"]
)
def test_vtpm_quote_carries_its_event_log_or_null_keys_never_withholding_the_quote(
    monkeypatch, tmp_path, state
):
    """The six keys are always present; the log is read in the same request after
    the quote, and an unreadable log nulls both log keys while the quote stays 200."""
    import hashlib

    import chutes_guest_services.services.attestation as attestation_module

    path = _vtpm_log_path(monkeypatch, tmp_path)
    if state == "oversized":
        monkeypatch.setattr(attestation_module, "_MAX_CCEL_BYTES", len(_VTPM_LOG) - 1)

    async def quoter(value):
        # The log appears only now: the route reads it after the quote.
        if state in ("present", "oversized"):
            path.write_bytes(_VTPM_LOG)
        elif state == "empty":
            path.write_bytes(b"")
        elif state == "unreadable":
            path.mkdir()
        return dict(_VTPM_QUOTE)

    monkeypatch.setattr(attestation_module, "_gen_vtpm_quote", quoter)
    response = _public_client().get("/vtpm/quote", params={"nonce": "d" * 64})
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {*_VTPM_QUOTE, "event_log", "event_log_sha256"}
    assert {key: body[key] for key in _VTPM_QUOTE} == _VTPM_QUOTE
    if state == "present":
        assert body["event_log"] == base64.b64encode(_VTPM_LOG).decode("ascii")
        assert body["event_log_sha256"] == hashlib.sha256(_VTPM_LOG).hexdigest()
    else:
        assert body["event_log"] is None and body["event_log_sha256"] is None


def test_vtpm_quote_without_a_quote_stays_404_and_reads_no_log(monkeypatch, tmp_path):
    import chutes_guest_services.services.attestation as attestation_module

    _vtpm_log_path(monkeypatch, tmp_path, _VTPM_LOG)
    read = []
    monkeypatch.setattr(
        attestation_module,
        "_read_vtpm_event_log",
        lambda: read.append(True) or _VTPM_LOG,
    )
    monkeypatch.setattr(
        attestation_module, "_gen_vtpm_quote", AsyncMock(return_value=None)
    )
    response = _public_client().get("/vtpm/quote", params={"nonce": "d" * 64})
    assert response.status_code == 404
    assert response.json() == {
        "detail": "No GCE vTPM quote available on this instance."
    }
    assert read == []


def test_attest_route_keeps_the_caller_slot(monkeypatch):
    """The guest-local /attest construction keeps the caller's raw slot: no tag."""
    provider = _fake_provider()
    client = _cpu_only_client(monkeypatch, provider, "tdx")
    nonce = "f" * 64
    response = client.get("/attest", params={"nonce": nonce})
    assert response.status_code == 200
    provider.get_quote.assert_awaited_once_with(nonce)
    assert "tag" not in provider.get_quote.await_args.kwargs


def test_oracle_routes_reject_malformed_nonce(monkeypatch):
    """Every quote route validates ^[a-f0-9]{64}$ (422) before the provider runs."""
    import chutes_guest_services.providers.snp as snp_module
    import chutes_guest_services.services.attestation as attestation_module

    provider = _fake_provider(cert_chain=b"chain")
    monkeypatch.setattr(attestation_module, "TdxQuoteProvider", lambda: provider)
    monkeypatch.setattr(snp_module, "SnpQuoteProvider", lambda: provider)
    vtpm = AsyncMock(return_value=None)
    monkeypatch.setattr(attestation_module, "_gen_vtpm_quote", vtpm)
    cpu_client = _cpu_only_client(monkeypatch, provider, "tdx")
    client = _public_client()
    for path in ("/tdx/quote", "/snp/report", "/snp/cert-chain", "/vtpm/quote"):
        for bad in ("zz" * 32, "A" * 64, "a" * 63, "a" * 65, ""):
            assert client.get(path, params={"nonce": bad}).status_code == 422, (path, bad)
        assert client.get(path).status_code == 422, path
    for bad in ("zz" * 32, "A" * 64, "a" * 63):
        assert cpu_client.get("/attest", params={"nonce": bad}).status_code == 422, bad
    provider.get_quote.assert_not_awaited()
    vtpm.assert_not_awaited()


def test_tdx_report_data_with_public_tag_binds_the_tagged_slot(monkeypatch):
    """Provider level: tag=None keeps nonce || cert_hash; the public tag hashes the slot; an
    unregistered tag is refused."""
    from chutes_guest_services.providers import tdx
    from chutes_guest_common.report_data_tags import PUBLIC_QUOTE_TAG, report_data_nonce

    nonce = bytes(range(32)).hex()
    cert_hash = bytes(range(32, 64)).hex()
    monkeypatch.setattr(tdx.TdxQuoteProvider, "_get_cert_hash", lambda *_: cert_hash)
    provider = tdx.TdxQuoteProvider()
    assert bytes.fromhex(provider._build_report_data(nonce)) == bytes(range(64))
    tagged = provider._build_report_data(nonce, tag=PUBLIC_QUOTE_TAG)
    assert tagged == report_data_nonce("public-quote", nonce) + cert_hash
    assert tagged[:64] != nonce
    with pytest.raises(tdx.TdxQuoteException, match="not registered"):
        provider._build_report_data(nonce, tag=b"chutes-report-data/made-up-v1\0")
    with pytest.raises(tdx.TdxQuoteException, match="nonce"):
        provider._build_report_data("Z" * 64, tag=PUBLIC_QUOTE_TAG)


# --- The guest-local routes are withheld from every network listener ---------------

_GUEST_LOCAL = ("/attest", "/devices", "/nvtrust/evidence")
_OWNER_ROUTES = (
    "/health",
    "/tdx/quote",
    "/tdx/event-log",
    "/snp/report",
    "/snp/cert-chain",
    "/vtpm/quote",
    "/vtpm/event-log",
    "/gpu/owner-evidence",
)


def _tcp_config(**overrides):
    return AttestationServiceConfig(
        hostname="tcp-node",
        tls_cert_path=None,
        tls_key_path=None,
        client_ca_path=None,
        **overrides,
    )


def _uds_config(**overrides):
    return _tcp_config(uds_path=_uds_socket(), **overrides)


def _fake_public_providers(monkeypatch):
    import chutes_guest_services.providers.snp as snp_module
    import chutes_guest_services.services.attestation as attestation_module

    provider = _fake_provider(cert_chain=b"chain")
    monkeypatch.setattr(attestation_module, "TdxQuoteProvider", lambda: provider)
    monkeypatch.setattr(snp_module, "SnpQuoteProvider", lambda: provider)
    vtpm = {"ak_cert": "YQ==", "quote_msg": "Yg==", "quote_sig": "Yw==", "pcrs": {}}
    monkeypatch.setattr(attestation_module, "_gen_vtpm_quote", AsyncMock(return_value=vtpm))
    return provider


def test_tcp_listener_serves_only_owner_routes(monkeypatch):
    """On a TCP bind the raw-slot constructions answer 404 and never reach a
    provider; every owner/verifier route is still dispatched to its handler."""
    monkeypatch.setenv("CPU_ONLY", "true")
    provider = _fake_public_providers(monkeypatch)

    # The /gpu/owner-evidence handler reaches the agent's evidence on a real guest; fake it on the
    # class (routes bind ``self.<handler>`` at construction) so "served" is decided by dispatch.
    async def _owner_evidence(self, nonce: str):
        return {"owner_evidence": nonce}

    monkeypatch.setattr(AttestationServer, "get_gpu_owner_evidence", _owner_evidence)
    config = _tcp_config()
    assert config.restrict_to_public_routes is True
    client = TestClient(AttestationServer(config).app)
    nonce = "a" * 64
    for path in _GUEST_LOCAL:
        response = client.get(path, params={"nonce": nonce})
        assert response.status_code == 404, path
        assert response.json() == {"detail": "Not Found"}
        assert client.get(path + "/", params={"nonce": nonce}).status_code == 404
    provider.get_quote.assert_not_awaited()
    for path in _OWNER_ROUTES:
        response = client.get(path, params={"nonce": nonce})
        # Served: reached its handler (200, or that handler's own 404/503 whose detail is never
        # the guard's bare "Not Found").
        assert response.json() != {"detail": "Not Found"}, path
    assert client.get("/health").status_code == 200
    assert client.get("/tdx/quote", params={"nonce": nonce}).status_code == 200
    assert client.get("/snp/report", params={"nonce": nonce}).status_code == 200
    assert client.get("/vtpm/quote", params={"nonce": nonce}).status_code == 200


def test_uds_listener_serves_all_routes(monkeypatch):
    """A GPU image's Unix-socket listener (cpu_only false) serves every route, the guest-local
    ones included. The /attest raw-slot construction is exercised on the CPU_ONLY client with the
    development override (``_cpu_only_client``), since a CPU_ONLY socket otherwise withholds the
    guest-local routes."""
    provider = _fake_provider()
    client = _cpu_only_client(monkeypatch, provider, "tdx")
    nonce = "b" * 64
    response = client.get("/attest", params={"nonce": nonce})
    assert response.status_code == 200
    provider.get_quote.assert_awaited_once_with(nonce)
    config = _uds_config(CPU_ONLY=False)
    assert config.restrict_to_public_routes is False
    # No guard on the socket listener: every guest-local route reaches its handler (here the
    # GPU inventory handler fails on the test host with its own 500, never the guard's 404).
    uds_client = TestClient(AttestationServer(config).app)
    for path in _GUEST_LOCAL:
        response = uds_client.get(path, params={"nonce": nonce})
        assert response.status_code != 404 or response.json() != {"detail": "Not Found"}, path


def test_public_routes_only_defaults_secure_on_tcp():
    """PUBLIC_ROUTES_ONLY unset -> derived from the transport and the image: TCP restricted, a
    GPU-shaped UDS open, a CPU_ONLY UDS restricted; an explicit value overrides
    (false is the development override the role never templates)."""
    assert _tcp_config().public_routes_only is None
    assert _tcp_config().restrict_to_public_routes is True
    assert _uds_config(CPU_ONLY=False).restrict_to_public_routes is False
    assert _uds_config(CPU_ONLY=True).restrict_to_public_routes is True
    assert _tcp_config(CPU_ONLY=True).restrict_to_public_routes is True
    assert _tcp_config(PUBLIC_ROUTES_ONLY=False).restrict_to_public_routes is False
    assert _tcp_config(PUBLIC_ROUTES_ONLY=True).restrict_to_public_routes is True
    assert _uds_config(PUBLIC_ROUTES_ONLY=True).restrict_to_public_routes is True
    assert (
        _uds_config(CPU_ONLY=True, PUBLIC_ROUTES_ONLY=False).restrict_to_public_routes
        is False
    )
    # An empty UDS_PATH (the env-file shape) still means TCP.
    assert _tcp_config(uds_path="").restrict_to_public_routes is True


def test_cpu_only_socket_withholds_the_guest_local_routes(monkeypatch):
    """The managed CPU images' service listens on its socket behind the
    measured nginx front; a CPU_ONLY socket answers 404 on /attest, /devices and
    /nvtrust/evidence (never reaching a provider) and still dispatches the owner/verifier
    routes."""
    monkeypatch.setenv("CPU_ONLY", "true")
    provider = _fake_public_providers(monkeypatch)
    config = _uds_config()
    assert config.cpu_only is True
    assert config.restrict_to_public_routes is True
    client = TestClient(AttestationServer(config).app)
    nonce = "c" * 64
    for path in _GUEST_LOCAL:
        response = client.get(path, params={"nonce": nonce})
        assert response.status_code == 404, path
        assert response.json() == {"detail": "Not Found"}
    provider.get_quote.assert_not_awaited()
    assert client.get("/health").status_code == 200
    for path in ("/tdx/quote", "/snp/report"):
        response = client.get(path, params={"nonce": nonce})
        assert response.status_code == 200, path


# --- The runtime event log (chutes-runtime-events/v1) ---------------------------------------------


def _runtime_events_image(monkeypatch, tmp_path, *, capability=True, log=None):
    from chutes_guest_common import runtime_event_log
    from chutes_guest_common import runtime_events as rt

    cap = tmp_path / "runtime-events.json"
    if capability:
        cap.write_text(json.dumps({"protocol": rt.PROTOCOL}))
    monkeypatch.setattr(runtime_event_log, "CAPABILITY_PATH", cap)
    state = tmp_path / "events"
    state.mkdir()
    if log is not None:
        (state / runtime_event_log.LOG_NAME).write_bytes(log)
    monkeypatch.setattr(runtime_event_log, "STATE_DIR", state)


def test_runtime_event_log_route_serves_the_agents_log(monkeypatch, tmp_path):
    from chutes_guest_common import runtime_events as rt

    document = rt.build_document("rtmr3", "11" * 48, [])
    _runtime_events_image(monkeypatch, tmp_path, log=rt.canonical(document))
    response = _public_client().get("/runtime-events/event-log")
    assert response.status_code == 200 and response.json() == document


@pytest.mark.parametrize("state", ["no-capability", "no-log", "not-json"])
def test_runtime_event_log_route_404_without_a_log(monkeypatch, tmp_path, state):
    _runtime_events_image(
        monkeypatch,
        tmp_path,
        capability=state != "no-capability",
        log={"no-capability": b"{}", "no-log": None, "not-json": b"{"}[state],
    )
    response = _public_client().get("/runtime-events/event-log")
    assert response.status_code == 404
    assert response.json() == {"detail": "the runtime event log is unavailable"}
