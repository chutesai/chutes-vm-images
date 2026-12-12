"""The runner reads device-readiness version 3 only.

The device gate and the runner ship in the same measured image, so the runner accepts exactly the
version-3 document the gate writes and refuses version-1 and version-2 documents in both lineages.
"""

import base64
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from chutes_agent.gpu_claims import canonical_gpu_claim_bytes, parse_exact_gpu_claims
from chutes_agent.gpu_devices import boot_nonce_sha256, device_readiness_document
from chutes_agent.runner import ChuteRunner

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
DIGEST = boot_nonce_sha256("5a" * 32)


def _workload() -> tuple[dict, dict]:
    fixture = json.loads(
        (FIXTURES / "gpu_workload_launch_claims_v1.json").read_text(encoding="ascii")
    )
    return fixture["claims"], fixture["signed_envelope"]


def _v1() -> tuple[dict, dict]:
    claims = json.loads((FIXTURES / "gpu_launch_claims_v1.json").read_text())
    canonical = canonical_gpu_claim_bytes(parse_exact_gpu_claims(claims))
    envelope = {
        "schema": "chutes.gpu-signed-launch-claims",
        "version": 1,
        "algorithm": "ES256",
        "key_id": "ab" * 32,
        "key_epoch": 1,
        "claims": claims,
        "claims_sha256": hashlib.sha256(canonical).hexdigest(),
        "signature": base64.b64encode(b"\x01" * 70).decode("ascii"),
    }
    return claims, envelope


LINEAGES = {"workload": _workload, "v1": _v1}


def _qualified(claims: dict) -> list[str]:
    return [f"nvidia.com/gpu={uuid}" for uuid in claims["gpu_uuids"]]


def _bind(tmp_path: Path, envelope: dict, readiness: dict) -> ChuteRunner:
    (tmp_path / "verified.json").write_text(json.dumps(envelope), encoding="ascii")
    (tmp_path / "readiness.json").write_text(json.dumps(readiness), encoding="ascii")
    runner = ChuteRunner.__new__(ChuteRunner)
    runner.config = SimpleNamespace(
        gpu_verified_state_path=str(tmp_path / "verified.json"),
        gpu_device_readiness_path=str(tmp_path / "readiness.json"),
        gpu_workload_binding_path=str(tmp_path / "binding.json"),
    )
    runner._gpu_claims = None
    runner._gpu_cdi_devices = []
    runner._gpu_bound_config_id = None
    runner._load_gpu_runtime_binding()
    return runner


def _version_1_or_2(claims: dict, version: int) -> dict:
    """A readiness document of the version-1/2 shape for ``claims``' own lineage."""

    document = device_readiness_document(claims, _qualified(claims), DIGEST)
    document.pop("boot_nonce_sha256")
    return {**document, "version": version, "evidence": [{"certificate": "Zg=="}]}


@pytest.mark.parametrize("lineage", sorted(LINEAGES))
def test_the_runner_binds_the_version_3_document_the_gate_writes(tmp_path, lineage):
    claims, envelope = LINEAGES[lineage]()
    readiness = device_readiness_document(claims, _qualified(claims), DIGEST)

    runner = _bind(tmp_path, envelope, readiness)

    assert readiness["version"] == 3 and "evidence" not in readiness
    assert runner._gpu_claims == claims
    assert runner._gpu_cdi_devices == _qualified(claims)


@pytest.mark.parametrize("lineage", sorted(LINEAGES))
@pytest.mark.parametrize("version", [1, 2])
def test_the_runner_refuses_version_1_and_2_documents(
    tmp_path, lineage, version
):
    claims, envelope = LINEAGES[lineage]()

    with pytest.raises(RuntimeError, match="differs from the signed"):
        _bind(tmp_path, envelope, _version_1_or_2(claims, version))


@pytest.mark.parametrize("lineage", sorted(LINEAGES))
@pytest.mark.parametrize(
    "mutation",
    [
        pytest.param({"version": 2}, id="version-2-with-v3-keys"),
        pytest.param({"version": 4}, id="version-4"),
        pytest.param({"version": "3"}, id="version-string"),
        pytest.param({"version": 3.0}, id="version-float"),
        pytest.param({"evidence": []}, id="evidence-key-kept"),
        pytest.param({"boot_nonce_sha256": None}, id="digest-null"),
        pytest.param({"boot_nonce_sha256": DIGEST.upper()}, id="digest-uppercase"),
        pytest.param({"boot_nonce_sha256": DIGEST[:63]}, id="digest-short"),
        pytest.param({"boot_nonce_sha256": DIGEST + "0"}, id="digest-long"),
        pytest.param({"boot_nonce_sha256": 7}, id="digest-integer"),
        pytest.param({"schema": "chutes.gpu-device-readiness.v3"}, id="schema"),
    ],
)
def test_the_runner_refuses_a_non_canonical_version_3_document(
    tmp_path, lineage, mutation
):
    claims, envelope = LINEAGES[lineage]()
    readiness = {
        **device_readiness_document(claims, _qualified(claims), DIGEST),
        **mutation,
    }

    with pytest.raises(RuntimeError, match="differs from the signed"):
        _bind(tmp_path, envelope, readiness)


@pytest.mark.parametrize("lineage", sorted(LINEAGES))
def test_the_runner_refuses_a_version_3_document_without_the_boot_nonce_digest(
    tmp_path, lineage
):
    claims, envelope = LINEAGES[lineage]()
    readiness = device_readiness_document(claims, _qualified(claims), DIGEST)
    readiness.pop("boot_nonce_sha256")

    with pytest.raises(RuntimeError, match="differs from the signed"):
        _bind(tmp_path, envelope, readiness)


def test_a_version_3_document_of_the_other_lineage_is_refused(tmp_path):
    workload_claims, workload_envelope = _workload()
    v1_claims, v1_envelope = _v1()

    with pytest.raises(RuntimeError, match="differs from the signed"):
        _bind(
            tmp_path,
            workload_envelope,
            device_readiness_document(
                v1_claims, _qualified(workload_claims), DIGEST
            ),
        )
    with pytest.raises(RuntimeError, match="differs from the signed"):
        _bind(
            tmp_path,
            v1_envelope,
            device_readiness_document(
                workload_claims, _qualified(v1_claims), DIGEST
            ),
        )
