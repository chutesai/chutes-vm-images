"""The registrar and the registration quote on SEV-SNP GPU images.

``register_once`` dispatches on the lineage first: the workload lineage's TEE is the measured
source manifest's, bound to the guest's device node, and ``register_gpu_v2`` asks that TEE's quote
provider, never ``detect_tee_type()``; a mismatch, no device or both devices raise before any
network call. The V1 lineage is TDX only.
"""

from __future__ import annotations

import base64
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import test_gpu_workload_registration_v3 as drive
from chutes_agent import gpu_boot_gate, gpu_registrar, gpu_registration_v2, registration
from chutes_agent.gpu_boot_gate import GpuBootGateError
from chutes_agent.gpu_workload_claims import (
    GpuWorkloadLaunchClaimsV1,
    GpuWorkloadLaunchClaimsV2,
)

from tests.unit.test_gpu_artifact_gate import _workload_fixture

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
NODES = {"tdx": "dev/tdx_guest", "sev-snp": "dev/sev-guest"}


def _measured_guest(tmp_path: Path, monkeypatch, *, source_tee: str, devices: tuple):
    tmp_path.mkdir(parents=True, exist_ok=True)
    *_rest, source, _absence = _workload_fixture(tmp_path)
    manifest = json.loads(source.read_bytes())
    manifest["tee_type"] = source_tee
    source.write_text(json.dumps(manifest))
    root = tmp_path / "guest"
    (root / "dev").mkdir(parents=True)
    for tee in devices:
        (root / NODES[tee]).touch()
    monkeypatch.setattr(gpu_boot_gate, "SOURCE_MANIFEST_PATH", source)
    monkeypatch.setattr(gpu_boot_gate, "GUEST_ROOT", root)


def _registrar_config() -> SimpleNamespace:
    request = drive._flow_fixture()["request"]
    return SimpleNamespace(
        compute_type="gpu",
        management_mode="platform",
        api_url="https://validator.example",
        measured_validator_api_url="https://validator.example",
        measured_validator_socket_url="wss://validator.example",
        launch_reservation=request["launch_reservation"],
        gpu_reservation_claims=request["quote_commitment"]["claims"],
    )


class _Stop(Exception):
    pass


def _drive_registrar(monkeypatch, config):
    calls = []

    async def register_gpu_v2(config_arg, server_id, *, tee_type="tdx"):
        calls.append((server_id, tee_type))
        raise _Stop()

    monkeypatch.setattr(gpu_registrar, "AgentConfig", lambda: config)
    monkeypatch.setattr(
        gpu_registrar, "require_measured_validator", lambda *_args, **_kwargs: None
    )
    monkeypatch.setattr(gpu_registrar, "require_single_validator", lambda *_args: None)
    monkeypatch.setattr(gpu_registrar, "_require_pinned_validator", lambda *_args: None)
    monkeypatch.setattr(
        gpu_registrar, "resolve_server_id", lambda _config: "gpu-server"
    )
    monkeypatch.setattr(
        gpu_registrar, "load_persisted_registration", lambda *_args: None
    )
    monkeypatch.setattr(gpu_registration_v2, "register_gpu_v2", register_gpu_v2)
    return calls


@pytest.mark.asyncio
async def test_a_fresh_snp_registration_asks_the_snp_provider(tmp_path, monkeypatch):
    _measured_guest(tmp_path, monkeypatch, source_tee="sev-snp", devices=("sev-snp",))
    # The override never decides the workload lineage's TEE.
    monkeypatch.setenv("CHUTES_TEE_TYPE", "tdx")
    calls = _drive_registrar(monkeypatch, _registrar_config())
    with pytest.raises(_Stop):
        await gpu_registrar.run()
    assert calls == [("gpu-server", "sev-snp")]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("source_tee", "devices"),
    [
        ("sev-snp", ("tdx",)),
        ("tdx", ("sev-snp",)),
        ("sev-snp", ()),
        ("sev-snp", ("tdx", "sev-snp")),
    ],
    ids=[
        "manifest-snp-device-tdx",
        "manifest-tdx-device-snp",
        "no-device",
        "both-devices",
    ],
)
async def test_an_unresolved_tee_is_refused_before_any_network_call(
    tmp_path, monkeypatch, source_tee, devices
):
    _measured_guest(tmp_path, monkeypatch, source_tee=source_tee, devices=devices)
    calls = _drive_registrar(monkeypatch, _registrar_config())
    with pytest.raises(GpuBootGateError, match="device node"):
        await gpu_registrar.run()
    assert calls == []


@pytest.mark.asyncio
async def test_v1_claims_stay_tdx_only(tmp_path, monkeypatch):
    config = _registrar_config()
    config.gpu_reservation_claims = json.loads(
        (FIXTURES / "gpu_launch_claims_v1.json").read_text()
    )
    calls = _drive_registrar(monkeypatch, config)
    monkeypatch.setattr(registration, "detect_tee_type", lambda: "sev-snp")
    with pytest.raises(
        RuntimeError, match="GPU reservation registration requires Intel TDX"
    ):
        await gpu_registrar.run()
    assert calls == []
    # On a TDX guest the V1 lineage registers through the TDX provider.
    monkeypatch.setattr(registration, "detect_tee_type", lambda: "tdx")
    with pytest.raises(_Stop):
        await gpu_registrar.run()
    assert calls == [("gpu-server", "tdx")]


@pytest.mark.asyncio
async def test_register_gpu_v2_quotes_with_the_resolved_tee(tmp_path, monkeypatch):
    bundle = drive._flow_fixture()
    request = bundle["request"]
    config = drive._driver_config(tmp_path)

    def post(path, _document):
        if path == "/servers/gpu/registration/nonces":
            return drive._DriverResponse(200, bundle["nonce_issued"])
        return drive._DriverResponse(202, bundle["processing_response"])

    def get(_path):
        return drive._DriverResponse(200, bundle["completed_response"])

    drive._install_driver_client(
        monkeypatch, post, get, quote=base64.b64decode(request["quote"])
    )
    requested = []

    class _Provider:
        async def get_quote(self, nonce, cert_path):
            return base64.b64decode(request["quote"])

    def provider(tee_type=None):
        requested.append(tee_type)
        if tee_type != "sev-snp":
            raise AssertionError("a TDX provider is never constructed on SEV-SNP")
        return _Provider()

    monkeypatch.setattr(gpu_registration_v2, "get_quote_provider", provider)
    result = await gpu_registration_v2.register_gpu_v2(
        config, request["server_id"], tee_type="sev-snp"
    )
    assert result == bundle["completed_response"]
    assert requested == ["sev-snp"]
    with pytest.raises(gpu_registration_v2.GpuRegistrationV2Error, match="unsupported"):
        await gpu_registration_v2.register_gpu_v2(
            config, request["server_id"], tee_type="snp"
        )


def test_the_guest_claims_mirror_admits_snp_kernel_hashes_only_in_v1():
    vectors = json.loads((FIXTURES / "gpu_platform_snp_vectors_v1.json").read_bytes())
    v1 = json.loads((FIXTURES / "gpu_workload_launch_claims_v1.json").read_bytes())[
        "claims"
    ]
    owner = json.loads((FIXTURES / "gpu_owner_vm_launch_claims_v2.json").read_bytes())[
        "claims"
    ]
    (sample,) = vectors["claims"]
    parsed = GpuWorkloadLaunchClaimsV1.model_validate(
        {**v1, **copy.deepcopy(sample["set"])}
    )
    assert parsed.kernel_measurement_mode == "snp-kernel-hashes"
    assert parsed.expected_guest_pci_slots == ["0000:01:00.0", "0000:02:00.0"]
    (refused,) = vectors["owner_claims"]
    assert GpuWorkloadLaunchClaimsV2.model_validate(owner)
    with pytest.raises(ValueError, match="kernel_measurement_mode"):
        GpuWorkloadLaunchClaimsV2.model_validate({**owner, **refused["set"]})
