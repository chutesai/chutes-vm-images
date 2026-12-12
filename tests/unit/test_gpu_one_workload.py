"""Platform GPU guests bind one signed workload and assigned-only CDI inventory.

The binding chain is lineage-dispatched (V1 reservation claims or per-workload lease claims), and
each lineage fails the other's documents closed.
"""

import asyncio
import base64
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from chutes_agent.gpu_claims import canonical_gpu_claim_bytes, parse_exact_gpu_claims
from chutes_agent.gpu_devices import device_readiness_document
from chutes_agent.runner import ChuteRunner

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
# Readiness version 3 names the boot nonce by its digest.
BOOT_NONCE_SHA256 = hashlib.sha256(bytes(32)).hexdigest()


def _v1_claims() -> dict:
    return json.loads((FIXTURES / "gpu_launch_claims_v1.json").read_text())


def _workload_fixture() -> dict:
    return json.loads(
        (FIXTURES / "gpu_workload_launch_claims_v1.json").read_text(encoding="ascii")
    )


def _v1_envelope(claims: dict) -> dict:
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


def _qualified(claims: dict) -> list[str]:
    return [f"nvidia.com/gpu={uuid}" for uuid in claims["gpu_uuids"]]


def _bound_runner(tmp_path: Path, envelope: dict, readiness: dict) -> ChuteRunner:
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


def _workload_deploy(claims: dict) -> dict:
    identity = claims["workload_identity"]
    return {
        "config_id": "config-one",
        "chute_id": identity["chute_id"],
        "job_id": identity["job_id"],
        "server_id": claims["server_id"],
        "lease_id": claims["lease_id"],
        "lease_generation": claims["lease_generation"],
        "image": identity["image_ref"],
        "image_digest": identity["container_manifest_digest"],
        "tee": True,
    }


def _runner(tmp_path: Path) -> tuple[ChuteRunner, dict]:
    claims = _v1_claims()
    runtime = SimpleNamespace(
        gpu_workload_binding_path=str(tmp_path / "binding.json"),
    )
    runner = ChuteRunner.__new__(ChuteRunner)
    runner.config = runtime
    runner._gpu_claims = claims
    runner._gpu_cdi_devices = [f"nvidia.com/gpu={uuid}" for uuid in claims["gpu_uuids"]]
    runner._gpu_bound_config_id = None
    return runner, claims


def _workload_runner(tmp_path: Path) -> tuple[ChuteRunner, dict]:
    claims = _workload_fixture()["claims"]
    runner = ChuteRunner.__new__(ChuteRunner)
    runner.config = SimpleNamespace(
        gpu_workload_binding_path=str(tmp_path / "binding.json"),
    )
    runner._gpu_claims = claims
    runner._gpu_cdi_devices = _qualified(claims)
    runner._gpu_bound_config_id = None
    return runner, claims


def test_gpu_platform_runner_binds_one_config_chute_job_and_digest(tmp_path):
    runner, claims = _runner(tmp_path)
    deploy = {
        "config_id": "config-one",
        "chute_id": claims["chute_id"],
        "job_id": claims["job_id"],
        "server_id": claims["server_id"],
        "reservation_id": claims["reservation_id"],
        "gpu_launch_reservation_id": claims["reservation_id"],
        "image": claims["container_repository"],
        "image_digest": claims["container_manifest_digest"],
        "tee": True,
    }

    runner._validate_gpu_deploy(deploy)
    runner._persist_gpu_binding(deploy["config_id"])

    with pytest.raises(RuntimeError, match="sole signed workload"):
        runner._validate_gpu_deploy({**deploy, "config_id": "config-two"})
    with pytest.raises(RuntimeError, match="sole signed workload"):
        runner._validate_gpu_deploy({**deploy, "chute_id": "another-chute"})
    assert runner._gpu_cdi_devices
    assert all(not item.endswith("=all") for item in runner._gpu_cdi_devices)
    assert runner._gpu_podman_device_args() == [
        value for device in runner._gpu_cdi_devices for value in ("--device", device)
    ]

    runner._gpu_cdi_devices = ["nvidia.com/gpu=all"]
    with pytest.raises(RuntimeError, match="non-assigned"):
        runner._gpu_podman_device_args()


def test_gpu_platform_runner_rejects_graval_and_non_tee(tmp_path):
    runner, claims = _runner(tmp_path)
    base = {
        "config_id": "config-one",
        "chute_id": claims["chute_id"],
        "job_id": claims["job_id"],
        "server_id": claims["server_id"],
        "reservation_id": claims["reservation_id"],
        "gpu_launch_reservation_id": claims["reservation_id"],
        "image": claims["container_repository"],
        "image_digest": claims["container_manifest_digest"],
        "tee": True,
    }
    with pytest.raises(RuntimeError):
        runner._validate_gpu_deploy({**base, "env_type": "graval"})
    with pytest.raises(RuntimeError):
        runner._validate_gpu_deploy({**base, "tee": False})


class _Enforcement:
    """The live native policy and egress relay of a placed workload (``_deployment_ack``)."""

    def __init__(self):
        self.identity = {"config_id": "config-one"}
        self.policy_sha256 = "a" * 64
        self.checked = []

    def verify(self):
        self.checked.append("policy")
        return {"policy_verified": True}

    async def observe(self):
        self.checked.append("egress")
        return {"policy_verified": True, "egress_policy_sha256": "b" * 64}


@pytest.mark.asyncio
async def test_gpu_platform_deploy_retry_reuses_running_bound_container(tmp_path):
    """A redelivered deploy of the bound config verifies its signed launch, finds the container
    running and acknowledges it only after re-checking the live policy and egress relay; it never
    launches a second container."""
    runner, claims = _runner(tmp_path)
    runner._deploy_lock = asyncio.Lock()
    runner.podman = "podman"
    runner._containers = {}
    runner._gpu_bound_config_id = "config-one"
    verified = []
    runner._verified_launch_identity = lambda data: verified.append(data) or data
    runner._lifecycle = None
    enforcement = _Enforcement()
    runner._runtime = {"config-one": enforcement}
    runner._egress = {"config-one": enforcement}
    runner._statement_launches = {}
    runner._member_volumes = {}
    deploy = {
        "config_id": "config-one",
        "chute_id": claims["chute_id"],
        "job_id": claims["job_id"],
        "server_id": claims["server_id"],
        "reservation_id": claims["reservation_id"],
        "gpu_launch_reservation_id": claims["reservation_id"],
        "image": claims["container_repository"],
        "image_digest": claims["container_manifest_digest"],
        "tee": True,
    }
    with (
        patch(
            "chutes_agent.runner._run",
            AsyncMock(return_value=(0, "true\n", "")),
        ),
        patch.object(
            runner,
            "_deploy_one",
            AsyncMock(side_effect=AssertionError("must not launch a second container")),
        ),
    ):
        result = await runner.deploy(deploy)
    assert verified == [deploy]
    assert result["container"] == "chute-config-one"
    assert (
        result["policy_verified"] is True and result["egress_policy_verified"] is True
    )
    assert enforcement.checked == ["policy", "egress"]
    assert runner._containers == {"config-one": "chute-config-one"}


def test_gpu_v1_binding_document_bytes_stay_frozen(tmp_path):
    runner, _claims = _runner(tmp_path)
    runner._persist_gpu_binding("config-one")
    assert (tmp_path / "binding.json").read_bytes() == (
        b'{"config_id":"config-one","reservation_id":"fixture-reservation",'
        b'"schema":"chutes.gpu-workload-binding","version":1}\n'
    )


def test_gpu_v1_runner_rejects_lease_keyed_deploys(tmp_path):
    runner, claims = _runner(tmp_path)
    deploy = {
        "config_id": "config-one",
        "chute_id": claims["chute_id"],
        "job_id": claims["job_id"],
        "server_id": claims["server_id"],
        "reservation_id": claims["reservation_id"],
        "gpu_launch_reservation_id": claims["reservation_id"],
        "image": claims["container_repository"],
        "image_digest": claims["container_manifest_digest"],
        "tee": True,
    }
    runner._validate_gpu_deploy(deploy)
    with pytest.raises(RuntimeError, match="sole signed workload"):
        runner._validate_gpu_deploy({**deploy, "lease_id": "lease-workload-0001"})
    with pytest.raises(RuntimeError, match="sole signed workload"):
        runner._validate_gpu_deploy({**deploy, "lease_generation": 1})


def test_gpu_workload_runner_binds_one_config_lease_and_digest(tmp_path):
    runner, claims = _workload_runner(tmp_path)
    deploy = _workload_deploy(claims)

    runner._validate_gpu_deploy(deploy)
    runner._persist_gpu_binding(deploy["config_id"])
    assert (tmp_path / "binding.json").read_bytes() == (
        b'{"config_id":"config-one","lease_generation":1,'
        b'"lease_id":"lease-workload-0001",'
        b'"schema":"chutes.gpu-workload-binding","version":2}\n'
    )

    with pytest.raises(RuntimeError, match="sole signed workload"):
        runner._validate_gpu_deploy({**deploy, "config_id": "config-two"})
    with pytest.raises(RuntimeError, match="sole signed workload"):
        runner._validate_gpu_deploy({**deploy, "lease_generation": 2})
    with pytest.raises(RuntimeError, match="sole signed workload"):
        runner._validate_gpu_deploy({**deploy, "chute_id": "another-chute"})
    with pytest.raises(RuntimeError, match="sole signed workload"):
        runner._validate_gpu_deploy({**deploy, "image_digest": "sha256:" + "0" * 64})
    reservation_keyed = {
        key: value
        for key, value in deploy.items()
        if key not in {"lease_id", "lease_generation"}
    }
    with pytest.raises(RuntimeError, match="sole signed workload"):
        runner._validate_gpu_deploy(
            {
                **reservation_keyed,
                "reservation_id": claims["lease_id"],
                "gpu_launch_reservation_id": claims["lease_id"],
            }
        )
    with pytest.raises(RuntimeError, match="container repository"):
        runner._validate_gpu_deploy(
            {**deploy, "image": "other.registry.example/user/chute-image:1.4.2"}
        )
    # The workload identity pins the exact registry-qualified repository; the
    # registry-relative form is a different repository, not an alias.
    with pytest.raises(RuntimeError, match="container repository"):
        runner._validate_gpu_deploy({**deploy, "image": "user/chute-image:1.4.2"})


def test_gpu_workload_binding_round_trip_reloads_lease_lineage(tmp_path):
    fixture = _workload_fixture()
    claims = fixture["claims"]
    readiness = device_readiness_document(claims, _qualified(claims), BOOT_NONCE_SHA256)
    runner = _bound_runner(tmp_path, fixture["signed_envelope"], readiness)
    assert runner._gpu_claims == claims
    assert runner._gpu_cdi_devices == _qualified(claims)
    assert runner._gpu_bound_config_id is None

    deploy = _workload_deploy(claims)
    runner._validate_gpu_deploy(deploy)
    runner._persist_gpu_binding(deploy["config_id"])

    reloaded = _bound_runner(tmp_path, fixture["signed_envelope"], readiness)
    assert reloaded._gpu_bound_config_id == "config-one"
    reloaded._validate_gpu_deploy(deploy)
    with pytest.raises(RuntimeError, match="sole signed workload"):
        reloaded._validate_gpu_deploy({**deploy, "config_id": "config-two"})


def test_gpu_v1_binding_round_trip_reloads_reservation_lineage(tmp_path):
    claims = _v1_claims()
    envelope = _v1_envelope(claims)
    readiness = device_readiness_document(claims, _qualified(claims), BOOT_NONCE_SHA256)
    runner = _bound_runner(tmp_path, envelope, readiness)
    assert runner._gpu_claims == claims

    runner._persist_gpu_binding("config-one")
    reloaded = _bound_runner(tmp_path, envelope, readiness)
    assert reloaded._gpu_bound_config_id == "config-one"


def test_gpu_readiness_lineage_fails_closed_in_both_directions(tmp_path):
    fixture = _workload_fixture()
    workload_claims = fixture["claims"]
    v1_claims = _v1_claims()

    # A workload-lineage guest never accepts a reservation-keyed readiness
    # document, even one carrying its exact GPU facts (readiness version 3).
    reservation_keyed = {
        "schema": "chutes.gpu-device-readiness",
        "version": 3,
        "reservation_id": workload_claims["lease_id"],
        "gpu_bdfs": workload_claims["gpu_bdfs"],
        "gpu_uuids": workload_claims["gpu_uuids"],
        "qualified_cdi_devices": _qualified(workload_claims),
        "topology_fingerprint": workload_claims["topology_fingerprint"],
        "boot_nonce_sha256": BOOT_NONCE_SHA256,
    }
    with pytest.raises(RuntimeError, match="differs from the signed"):
        _bound_runner(tmp_path, fixture["signed_envelope"], reservation_keyed)

    # A V1-claims guest never accepts a lease-keyed readiness document.
    lease_keyed = {
        "schema": "chutes.gpu-device-readiness",
        "version": 3,
        "lease_id": v1_claims["reservation_id"],
        "lease_generation": 1,
        "gpu_bdfs": v1_claims["gpu_bdfs"],
        "gpu_uuids": v1_claims["gpu_uuids"],
        "qualified_cdi_devices": _qualified(v1_claims),
        "topology_fingerprint": v1_claims["topology_fingerprint"],
        "boot_nonce_sha256": BOOT_NONCE_SHA256,
    }
    with pytest.raises(RuntimeError, match="differs from the signed"):
        _bound_runner(tmp_path, _v1_envelope(v1_claims), lease_keyed)


def test_gpu_binding_lineage_fails_closed_in_both_directions(tmp_path):
    fixture = _workload_fixture()
    workload_claims = fixture["claims"]
    v1_claims = _v1_claims()

    # A workload-lineage guest never accepts a reservation-keyed v1 binding.
    (tmp_path / "binding.json").write_text(
        json.dumps(
            {
                "schema": "chutes.gpu-workload-binding",
                "version": 1,
                "config_id": "config-one",
                "reservation_id": workload_claims["lease_id"],
            }
        ),
        encoding="ascii",
    )
    with pytest.raises(RuntimeError, match="binding is not canonical"):
        _bound_runner(
            tmp_path,
            fixture["signed_envelope"],
            device_readiness_document(
                workload_claims, _qualified(workload_claims), BOOT_NONCE_SHA256
            ),
        )

    # A V1-claims guest never accepts a lease-keyed v2 binding.
    (tmp_path / "binding.json").write_text(
        json.dumps(
            {
                "schema": "chutes.gpu-workload-binding",
                "version": 2,
                "config_id": "config-one",
                "lease_id": v1_claims["reservation_id"],
                "lease_generation": 1,
            }
        ),
        encoding="ascii",
    )
    with pytest.raises(RuntimeError, match="binding is not canonical"):
        _bound_runner(
            tmp_path,
            _v1_envelope(v1_claims),
            device_readiness_document(
                v1_claims, _qualified(v1_claims), BOOT_NONCE_SHA256
            ),
        )


def test_gpu_runtime_binding_rejects_unknown_envelope_schemas(tmp_path):
    fixture = _workload_fixture()

    # A workload envelope smuggled under the V1 schema name fails the
    # V1 parser closed; an unknown schema never parses at all.
    for schema in ("chutes.gpu-signed-launch-claims", "chutes.gpu-signed.v9"):
        with pytest.raises(RuntimeError, match="requires verified reservation"):
            _bound_runner(
                tmp_path,
                {**fixture["signed_envelope"], "schema": schema},
                device_readiness_document(
                    fixture["claims"], _qualified(fixture["claims"]), BOOT_NONCE_SHA256
                ),
            )

    # A V1 envelope smuggled under the workload schema name fails the
    # workload parser closed.
    v1 = _v1_envelope(_v1_claims())
    with pytest.raises(RuntimeError, match="requires verified reservation"):
        _bound_runner(
            tmp_path,
            {**v1, "schema": "chutes.gpu-signed-workload-launch-claims.v1"},
            device_readiness_document(
                fixture["claims"], _qualified(fixture["claims"]), BOOT_NONCE_SHA256
            ),
        )
