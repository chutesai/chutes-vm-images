"""Strict in-guest parsing for the full GPU reservation contract."""

import base64
import hashlib
import json
from pathlib import Path

import pytest
from chutes_agent.config import AgentConfig
from chutes_agent.gpu_claims import GPU_CLAIM_MODEL_FIELDS, parse_exact_gpu_claims

UUIDS = [f"GPU-00000000-0000-0000-0000-{index:012x}" for index in range(1, 9)]
BDFS = [f"0000:{index:02x}:00.0" for index in range(1, 9)]
GPU_CLAIM_FIXTURE_SHA256 = (
    "b3b0199bd6c87befdd682f9c847a196b19d44773d78ffd6bf131e15f77543197"
)


def _b64_json(value):
    return base64.b64encode(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("ascii")
    ).decode("ascii")


def _gpu_environment():
    claims = {
        "schema": "chutes.gpu-launch-reservation",
        "version": 1,
        "reservation_id": "reservation",
        "token_id": "token",
        "owner_hotkey": "owner",
        "workload_owner": "owner",
        "host_id": "gpu-host",
        "host_key_generation": 2,
        "host_boot_generation": 3,
        "compute_type": "gpu",
        "tee_type": "tdx",
        "management_mode": "miner",
        "allocation_group_id": "group",
        "allocation_group_generation": 4,
        "reservation_generation": 5,
        "gpu_bdfs": BDFS,
        "gpu_uuids": UUIDS,
        "gpu_identifiers": ["b200"] * 8,
        "gpu_attestation_certificate_sha256s": [
            f"{index:064x}" for index in range(1, 9)
        ],
        "topology_fingerprint": "1" * 64,
        "gpu_release_id": "gpu-release",
        "gpu_profile_id": "b200-8gpu",
        "profile_contract_sha256": "2" * 64,
        "measurement_name": "gpu-baremetal-tdx-1.11.0-b200-8gpu-miner",
        "kernel_measurement_mode": "efi-image-as-is",
        "qemu_binary_sha256": "3" * 64,
        "qemu_package_version": "1:10.2.1+ds-1ubuntu4",
        "machine_type": "pc-q35-10.2",
        "tdvf_sha256": "4" * 64,
        "image_sha256": "5" * 64,
        "image_version": "1.11.0",
        "kernel_sha256": "6" * 64,
        "initrd_sha256": "7" * 64,
        "mode_cmdline_sha256": "8" * 64,
        "release_target_sha256": "9" * 64,
        "server_id": "gpu-server",
        "process_incarnation": "gpu-process",
        "allowed_manifests": [],
        "allowed_blobs": [],
        "allowed_manifest_tags": [],
        "manifest_tag_digests": {},
        "miner_hourly_cost": 12.5,
        "launch_nonce": base64.b64encode(b"n" * 32).decode(),
        "issued_at": "2026-07-23T00:00:00Z",
        "expires_at": "2026-07-23T00:15:00Z",
    }
    payload = json.dumps(
        claims,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("ascii")
    digest = hashlib.sha256(payload).hexdigest()
    return {
        "CHUTES_COMPUTE_TYPE": "gpu",
        "CHUTES_SERVER_ID": "gpu-server",
        "CHUTES_LAUNCH_RESERVATION": "reservation.secret",
        "CHUTES_RESERVATION_ID": "reservation",
        "CHUTES_RESERVATION_SHA256": digest,
        "CHUTES_RELEASE_TARGET_SHA256": "9" * 64,
        "CHUTES_LAUNCH_NONCE": claims["launch_nonce"],
        "CHUTES_BOOT_GENERATION": 3,
        "CHUTES_LAUNCH_PROFILE_ID": claims["measurement_name"],
        "CHUTES_RUNNING_IMAGE_SHA256": "5" * 64,
        "CHUTES_RUNNING_IMAGE_VERSION": "1.11.0",
        "CHUTES_RUNNING_RELEASE_ID": "gpu-release",
        "CHUTES_PROCESS_INCARNATION": "gpu-process",
        "CHUTES_MANAGEMENT_MODE": "miner",
        "CHUTES_GPU_ALLOCATION_GROUP_ID": "group",
        "CHUTES_GPU_ALLOCATION_GROUP_GENERATION": 4,
        "CHUTES_GPU_RESERVATION_GENERATION": 5,
        "CHUTES_ASSIGNED_GPU_BDFS": ",".join(BDFS),
        "CHUTES_ASSIGNED_GPU_UUIDS": ",".join(UUIDS),
        "CHUTES_ASSIGNED_GPU_IDENTIFIERS": ",".join(["b200"] * 8),
        "CHUTES_ASSIGNED_GPU_ATTESTATION_CERTIFICATE_SHA256S": ",".join(
            f"{index:064x}" for index in range(1, 9)
        ),
        "CHUTES_GPU_TOPOLOGY_FINGERPRINT": "1" * 64,
        "CHUTES_GPU_PROFILE_ID": "b200-8gpu",
        "CHUTES_GPU_PROFILE_CONTRACT_SHA256": "2" * 64,
        "CHUTES_GPU_RELEASE_ID": "gpu-release",
        "CHUTES_GPU_QEMU_SHA256": "3" * 64,
        "CHUTES_GPU_TDVF_SHA256": "4" * 64,
        "CHUTES_GPU_KERNEL_SHA256": "6" * 64,
        "CHUTES_GPU_INITRD_SHA256": "7" * 64,
        "CHUTES_GPU_MODE_CMDLINE_SHA256": "8" * 64,
        "CHUTES_GPU_RESERVATION_CLAIMS_B64": base64.b64encode(payload).decode(),
        "CHUTES_GPU_HOST_ID": "gpu-host",
        "CHUTES_GPU_HOST_KEY_GENERATION": 2,
        "CHUTES_GPU_WORKLOAD_OWNER": "owner",
        "CHUTES_GPU_QEMU_PACKAGE_VERSION": "1:10.2.1+ds-1ubuntu4",
        "CHUTES_GPU_MACHINE_TYPE": "pc-q35-10.2",
        "CHUTES_GPU_KERNEL_MEASUREMENT_MODE": "efi-image-as-is",
        "CHUTES_GPU_IMAGE_SHA256": "5" * 64,
        "CHUTES_GPU_IMAGE_VERSION": "1.11.0",
        "CHUTES_GPU_ALLOWED_MANIFESTS_B64": _b64_json([]),
        "CHUTES_GPU_ALLOWED_BLOBS_B64": _b64_json([]),
        "CHUTES_GPU_ALLOWED_MANIFEST_TAGS_B64": _b64_json([]),
        "CHUTES_GPU_MANIFEST_TAG_DIGESTS_B64": _b64_json({}),
        "CHUTES_MINER_HOURLY_COST": 12.5,
    }


def test_complete_gpu_agent_config_parses_exact_claims():
    config = AgentConfig(**_gpu_environment(), _env_file=None)
    assert config.gpu_reservation_claims["reservation_id"] == "reservation"
    assert config.assigned_gpu_uuids == UUIDS


@pytest.mark.parametrize(
    "missing",
    [
        "CHUTES_RELEASE_TARGET_SHA256",
        "CHUTES_GPU_RESERVATION_CLAIMS_B64",
        "CHUTES_ASSIGNED_GPU_UUIDS",
        "CHUTES_ASSIGNED_GPU_ATTESTATION_CERTIFICATE_SHA256S",
        "CHUTES_GPU_QEMU_SHA256",
    ],
)
def test_incomplete_gpu_agent_config_fails_closed(missing):
    environment = _gpu_environment()
    environment.pop(missing)
    with pytest.raises(ValueError, match="incomplete|differs"):
        AgentConfig(**environment, _env_file=None)


def test_the_launch_claims_fixture_builds_complete_agent_config():
    claims = json.loads(
        (
            Path(__file__).resolve().parents[1] / "fixtures/gpu_launch_claims_v1.json"
        ).read_text()
    )
    payload = json.dumps(
        claims,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("ascii")
    environment = {
        "CHUTES_COMPUTE_TYPE": "gpu",
        "CHUTES_SERVER_ID": claims["server_id"],
        "CHUTES_LAUNCH_RESERVATION": "fixture-reservation.secret",
        "CHUTES_RESERVATION_ID": claims["reservation_id"],
        "CHUTES_RESERVATION_SHA256": hashlib.sha256(payload).hexdigest(),
        "CHUTES_RELEASE_TARGET_SHA256": claims["release_target_sha256"],
        "CHUTES_LAUNCH_NONCE": claims["launch_nonce"],
        "CHUTES_BOOT_GENERATION": claims["host_boot_generation"],
        "CHUTES_LAUNCH_PROFILE_ID": claims["measurement_name"],
        "CHUTES_RUNNING_IMAGE_SHA256": claims["image_sha256"],
        "CHUTES_RUNNING_IMAGE_VERSION": claims["image_version"],
        "CHUTES_RUNNING_RELEASE_ID": claims["gpu_release_id"],
        "CHUTES_PROCESS_INCARNATION": claims["process_incarnation"],
        "CHUTES_MANAGEMENT_MODE": claims["management_mode"],
        "CHUTES_GPU_ALLOCATION_GROUP_ID": claims["allocation_group_id"],
        "CHUTES_GPU_ALLOCATION_GROUP_GENERATION": claims["allocation_group_generation"],
        "CHUTES_GPU_RESERVATION_GENERATION": claims["reservation_generation"],
        "CHUTES_ASSIGNED_GPU_BDFS": ",".join(claims["gpu_bdfs"]),
        "CHUTES_ASSIGNED_GPU_UUIDS": ",".join(claims["gpu_uuids"]),
        "CHUTES_ASSIGNED_GPU_IDENTIFIERS": ",".join(claims["gpu_identifiers"]),
        "CHUTES_ASSIGNED_GPU_ATTESTATION_CERTIFICATE_SHA256S": ",".join(
            claims["gpu_attestation_certificate_sha256s"]
        ),
        "CHUTES_GPU_TOPOLOGY_FINGERPRINT": claims["topology_fingerprint"],
        "CHUTES_GPU_PROFILE_ID": claims["gpu_profile_id"],
        "CHUTES_GPU_PROFILE_CONTRACT_SHA256": claims["profile_contract_sha256"],
        "CHUTES_GPU_RELEASE_ID": claims["gpu_release_id"],
        "CHUTES_GPU_QEMU_SHA256": claims["qemu_binary_sha256"],
        "CHUTES_GPU_TDVF_SHA256": claims["tdvf_sha256"],
        "CHUTES_GPU_KERNEL_SHA256": claims["kernel_sha256"],
        "CHUTES_GPU_INITRD_SHA256": claims["initrd_sha256"],
        "CHUTES_GPU_MODE_CMDLINE_SHA256": claims["mode_cmdline_sha256"],
        "CHUTES_GPU_RESERVATION_CLAIMS_B64": base64.b64encode(payload).decode(),
        "CHUTES_GPU_HOST_ID": claims["host_id"],
        "CHUTES_GPU_HOST_KEY_GENERATION": claims["host_key_generation"],
        "CHUTES_GPU_WORKLOAD_OWNER": claims["workload_owner"],
        "CHUTES_GPU_QEMU_PACKAGE_VERSION": claims["qemu_package_version"],
        "CHUTES_GPU_MACHINE_TYPE": claims["machine_type"],
        "CHUTES_GPU_KERNEL_MEASUREMENT_MODE": claims["kernel_measurement_mode"],
        "CHUTES_GPU_IMAGE_SHA256": claims["image_sha256"],
        "CHUTES_GPU_IMAGE_VERSION": claims["image_version"],
        "CHUTES_GPU_CHUTE_ID": claims["chute_id"],
        "CHUTES_GPU_JOB_ID": claims["job_id"],
        "CHUTES_GPU_CONTAINER_REPOSITORY": claims["container_repository"],
        "CHUTES_GPU_CONTAINER_MANIFEST_DIGEST": claims["container_manifest_digest"],
        "CHUTES_GPU_DESCRIPTOR_CLOSURE_SHA256": claims["descriptor_closure_sha256"],
        "CHUTES_GPU_ALLOWED_MANIFESTS_B64": _b64_json(claims["allowed_manifests"]),
        "CHUTES_GPU_ALLOWED_BLOBS_B64": _b64_json(claims["allowed_blobs"]),
        "CHUTES_GPU_ALLOWED_MANIFEST_TAGS_B64": _b64_json(
            claims["allowed_manifest_tags"]
        ),
        "CHUTES_GPU_MANIFEST_TAG_DIGESTS_B64": _b64_json(
            claims["manifest_tag_digests"]
        ),
    }
    config = AgentConfig(**environment, _env_file=None)
    assert GPU_CLAIM_MODEL_FIELDS == {
        *claims,
        "legacy_vm_name",
        "legacy_migration_id",
        "miner_hourly_cost",
    }
    assert set(config.gpu_reservation_claims) == set(claims)
    assert hashlib.sha256(payload).hexdigest() == GPU_CLAIM_FIXTURE_SHA256
    assert config.release_target_sha256 == claims["release_target_sha256"]


@pytest.mark.parametrize(
    "mutation",
    [
        lambda claims: claims.pop("gpu_attestation_certificate_sha256s"),
        lambda claims: claims.pop("release_target_sha256"),
        lambda claims: claims.update({"unexpected_field": True}),
    ],
)
def test_exact_claim_parser_rejects_claim_field_drift(mutation):
    claims = json.loads(
        (
            Path(__file__).resolve().parents[1] / "fixtures/gpu_launch_claims_v1.json"
        ).read_text()
    )
    mutation(claims)
    with pytest.raises(ValueError):
        parse_exact_gpu_claims(claims)


def _workload_environment() -> tuple[dict, dict]:
    """AgentConfig env for the committed per-workload fixture, as the config-disk contract the boot
    gate verifies maps it: the lease id and generation take the reservation slots, workload_identity
    rides the V1 CHUTES_GPU_* names, and the lease lineage rides the verified.env-only
    CHUTES_GPU_LEASE_ID / _LEASE_GENERATION / _ISOLATION_UNIT_IDS / _SHAPE_ID names.
    """

    fixture = json.loads(
        (
            Path(__file__).resolve().parents[1]
            / "fixtures/gpu_workload_launch_claims_v1.json"
        ).read_text(encoding="ascii")
    )
    claims = fixture["claims"]
    identity = claims["workload_identity"]
    payload = json.dumps(
        claims,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("ascii")
    environment = {
        "CHUTES_COMPUTE_TYPE": "gpu",
        "CHUTES_SERVER_ID": claims["server_id"],
        "CHUTES_LAUNCH_RESERVATION": "workload-command.secret",
        "CHUTES_RESERVATION_ID": claims["lease_id"],
        "CHUTES_RESERVATION_SHA256": hashlib.sha256(payload).hexdigest(),
        "CHUTES_RELEASE_TARGET_SHA256": claims["release_target_sha256"],
        "CHUTES_LAUNCH_NONCE": claims["launch_nonce"],
        "CHUTES_BOOT_GENERATION": claims["host_boot_generation"],
        "CHUTES_LAUNCH_PROFILE_ID": claims["measurement_name"],
        "CHUTES_RUNNING_IMAGE_SHA256": claims["image_sha256"],
        "CHUTES_RUNNING_IMAGE_VERSION": claims["image_version"],
        "CHUTES_RUNNING_RELEASE_ID": claims["release_id"],
        "CHUTES_PROCESS_INCARNATION": claims["process_incarnation"],
        "CHUTES_MANAGEMENT_MODE": claims["management_mode"],
        "CHUTES_GPU_RESERVATION_GENERATION": claims["lease_generation"],
        "CHUTES_ASSIGNED_GPU_BDFS": ",".join(claims["gpu_bdfs"]),
        "CHUTES_ASSIGNED_GPU_UUIDS": ",".join(claims["gpu_uuids"]),
        "CHUTES_ASSIGNED_GPU_IDENTIFIERS": ",".join(claims["gpu_identifiers"]),
        "CHUTES_GPU_TOPOLOGY_FINGERPRINT": claims["topology_fingerprint"],
        "CHUTES_GPU_PROFILE_ID": claims["profile_id"],
        "CHUTES_GPU_PROFILE_CONTRACT_SHA256": claims["profile_contract_sha256"],
        "CHUTES_GPU_RELEASE_ID": claims["release_id"],
        "CHUTES_GPU_QEMU_SHA256": claims["qemu_binary_sha256"],
        "CHUTES_GPU_TDVF_SHA256": claims["tdvf_sha256"],
        "CHUTES_GPU_KERNEL_SHA256": claims["kernel_sha256"],
        "CHUTES_GPU_INITRD_SHA256": claims["initrd_sha256"],
        "CHUTES_GPU_MODE_CMDLINE_SHA256": claims["mode_cmdline_sha256"],
        "CHUTES_GPU_RESERVATION_CLAIMS_B64": base64.b64encode(payload).decode(),
        "CHUTES_GPU_LEASE_ID": claims["lease_id"],
        "CHUTES_GPU_LEASE_GENERATION": claims["lease_generation"],
        "CHUTES_GPU_ISOLATION_UNIT_IDS": ",".join(claims["isolation_unit_ids"]),
        "CHUTES_GPU_SHAPE_ID": claims["shape_id"],
        "CHUTES_GPU_HOST_ID": claims["host_id"],
        "CHUTES_GPU_HOST_KEY_GENERATION": claims["host_key_generation"],
        "CHUTES_GPU_WORKLOAD_OWNER": identity["workload_owner"],
        "CHUTES_GPU_QEMU_PACKAGE_VERSION": claims["qemu_package_version"],
        "CHUTES_GPU_MACHINE_TYPE": claims["machine_type"],
        "CHUTES_GPU_KERNEL_MEASUREMENT_MODE": claims["kernel_measurement_mode"],
        "CHUTES_GPU_IMAGE_SHA256": claims["image_sha256"],
        "CHUTES_GPU_IMAGE_VERSION": claims["image_version"],
        "CHUTES_GPU_CHUTE_ID": identity["chute_id"],
        "CHUTES_GPU_JOB_ID": identity["job_id"],
        "CHUTES_GPU_CONTAINER_REPOSITORY": identity["container_repository"],
        "CHUTES_GPU_CONTAINER_MANIFEST_DIGEST": identity["container_manifest_digest"],
        "CHUTES_GPU_DESCRIPTOR_CLOSURE_SHA256": claims["descriptor_closure_sha256"],
    }
    return environment, claims


def test_per_workload_agent_config_parses_the_committed_fixture():
    environment, claims = _workload_environment()

    config = AgentConfig(**environment, _env_file=None)

    assert config.gpu_reservation_claims == claims
    assert config.gpu_lease_id == claims["lease_id"]
    assert config.gpu_lease_generation == claims["lease_generation"]
    assert config.gpu_isolation_unit_ids == claims["isolation_unit_ids"]
    assert config.gpu_shape_id == claims["shape_id"]
    assert config.reservation_id == claims["lease_id"]
    assert config.assigned_gpu_uuids == claims["gpu_uuids"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("CHUTES_GPU_LEASE_ID", "lease-other"),
        ("CHUTES_GPU_LEASE_GENERATION", 2),
        ("CHUTES_RESERVATION_ID", "lease-other"),
        ("CHUTES_GPU_RESERVATION_GENERATION", 7),
        ("CHUTES_GPU_SHAPE_ID", "rtxpro6000-8gpu-4gpu"),
        ("CHUTES_GPU_ISOLATION_UNIT_IDS", "ab" * 32),
        ("CHUTES_GPU_PROFILE_CONTRACT_SHA256", "f" * 64),
        ("CHUTES_GPU_CONTAINER_MANIFEST_DIGEST", "sha256:" + "e" * 64),
    ],
)
def test_per_workload_agent_config_rejects_mismatched_env_identity(field, value):
    environment, _claims = _workload_environment()
    environment[field] = value

    with pytest.raises(ValueError, match="differs"):
        AgentConfig(**environment, _env_file=None)


@pytest.mark.parametrize(
    "missing",
    [
        "CHUTES_GPU_LEASE_ID",
        "CHUTES_GPU_LEASE_GENERATION",
        "CHUTES_GPU_ISOLATION_UNIT_IDS",
        "CHUTES_GPU_SHAPE_ID",
        "CHUTES_GPU_DESCRIPTOR_CLOSURE_SHA256",
        "CHUTES_GPU_CONTAINER_REPOSITORY",
    ],
)
def test_per_workload_agent_config_requires_the_lease_identity(missing):
    environment, _claims = _workload_environment()
    environment.pop(missing)

    with pytest.raises(ValueError, match="incomplete"):
        AgentConfig(**environment, _env_file=None)


@pytest.mark.parametrize(
    "field,value",
    [
        ("CHUTES_GPU_ALLOCATION_GROUP_ID", "group"),
        ("CHUTES_GPU_ALLOCATION_GROUP_GENERATION", 4),
        ("CHUTES_GPU_ALLOWED_MANIFESTS_B64", _b64_json([])),
        ("CHUTES_GPU_MANIFEST_TAG_DIGESTS_B64", _b64_json({})),
        ("CHUTES_MINER_HOURLY_COST", 12.5),
    ],
)
def test_per_workload_agent_config_rejects_v1_group_identity(field, value):
    environment, _claims = _workload_environment()
    environment[field] = value

    with pytest.raises(ValueError, match="V1 allocation-group"):
        AgentConfig(**environment, _env_file=None)


@pytest.mark.parametrize(
    "field,value",
    [
        ("CHUTES_GPU_LEASE_ID", "lease-workload-0001"),
        ("CHUTES_GPU_LEASE_GENERATION", 1),
        ("CHUTES_GPU_ISOLATION_UNIT_IDS", "ab" * 32),
        ("CHUTES_GPU_SHAPE_ID", "rtxpro6000-8gpu-2gpu"),
    ],
)
def test_v1_agent_config_rejects_workload_lease_fields(field, value):
    environment = _gpu_environment()
    environment[field] = value

    with pytest.raises(ValueError, match="per-workload lease metadata"):
        AgentConfig(**environment, _env_file=None)


def test_cpu_agent_config_rejects_workload_lease_fields():
    with pytest.raises(ValueError, match="CPU guests cannot receive"):
        AgentConfig(
            CHUTES_COMPUTE_TYPE="cpu",
            CHUTES_GPU_LEASE_ID="lease-workload-0001",
            _env_file=None,
        )
