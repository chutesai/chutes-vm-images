"""Exact validator per-workload GPU launch claims wire contract (``gpu_per_workload_td_v1``).

The V1 ``chutes.gpu-launch-reservation`` schema (:mod:`chutes_agent.gpu_claims`) never authorizes a
per-workload launch, and the reverse holds too.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
from datetime import datetime
from typing import Any, Literal, Optional

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_BDF_RE = re.compile(r"^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$")
_GPU_UUID_RE = re.compile(
    r"^GPU-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"
)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_BOOT_ID_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"
)
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,255}$")
_PROCESS_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_IDENTIFIER_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_OCI_DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
_OCI_REPOSITORY_RE = re.compile(
    r"^[a-z0-9]+(?:(?:[._]|__|-+)[a-z0-9]+)*"
    r"(?:/[a-z0-9]+(?:(?:[._]|__|-+)[a-z0-9]+)*)*$"
)

GPU_PER_WORKLOAD_TD_CAPABILITY = "gpu_per_workload_td_v1"
WORKLOAD_CLAIMS_SCHEMA = "chutes.gpu-workload-launch-claims.v1"
SIGNED_WORKLOAD_CLAIMS_SCHEMA = "chutes.gpu-signed-workload-launch-claims.v1"
OWNER_WORKLOAD_CLAIMS_SCHEMA = "chutes.gpu-workload-launch-claims.v2"
SIGNED_OWNER_WORKLOAD_CLAIMS_SCHEMA = "chutes.gpu-signed-workload-launch-claims.v2"
WORKLOAD_CLAIMS_SCHEMAS = frozenset(
    {WORKLOAD_CLAIMS_SCHEMA, OWNER_WORKLOAD_CLAIMS_SCHEMA}
)
SIGNED_WORKLOAD_CLAIMS_SCHEMAS = frozenset(
    {SIGNED_WORKLOAD_CLAIMS_SCHEMA, SIGNED_OWNER_WORKLOAD_CLAIMS_SCHEMA}
)
WORKLOAD_IDENTITY_SCHEMA = "chutes.gpu-platform-workload-identity"
LEASE_IDENTITY_SCHEMA = "chutes.gpu-workload-lease-identity.v1"
LEGACY_CLAIMS_SCHEMA = "chutes.gpu-launch-reservation"

# Protected-pcie NVSwitches sit behind one guest expander at bus 0xc0, switch k (1-based) at
# ``0000:c<k>:00.0``, as in the validator and host launcher (pinned by gpu_platform_fabric_vectors_v1.json).
_PLATFORM_NVSWITCH_PXB_BUS = 0xC0
_PLATFORM_NVSWITCH_MAX = 31


def platform_guest_nvswitch_slot_map(nvswitch_count: Any) -> tuple[str, ...]:
    """The fixed guest slot plan of ``nvswitch_count`` passed-through NVSwitches."""

    if (
        not isinstance(nvswitch_count, int)
        or isinstance(nvswitch_count, bool)
        or not 1 <= nvswitch_count <= _PLATFORM_NVSWITCH_MAX
    ):
        raise ValueError(
            "NVSwitch count must be an integer in "
            f"1..{_PLATFORM_NVSWITCH_MAX} for the switch plan"
        )
    return tuple(
        f"0000:{_PLATFORM_NVSWITCH_PXB_BUS + index:02x}:00.0"
        for index in range(1, nvswitch_count + 1)
    )


# Canonical digest of the gpu_workload_launch_claims_v1.json fixture; the validator pins the same value.
GPU_WORKLOAD_CLAIM_FIXTURE_SHA256 = (
    "77e66b8ffded9ee5925e640de4ccb60fb5b8f159d76b88c97eaa28ac6e16a5f5"
)


def _canonical_sha256(value: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=True,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("ascii")
    ).hexdigest()


def _exact_version(value: Any, expected: int, name: str) -> int:
    if type(value) is not int or value != expected:
        raise ValueError(f"{name} version must be integer {expected}")
    return value


def workload_gpu_subset_digest(gpu_uuids: list[str], gpu_bdfs: list[str]) -> str:
    """Canonical digest of one exact reserved device subset (the validator computes the same)."""

    if len(gpu_uuids) != len(gpu_bdfs) or not gpu_uuids:
        raise ValueError(
            "GPU workload subset UUID and BDF tuples must be aligned and non-empty"
        )
    pairs = sorted(f"{uuid}|{bdf}" for uuid, bdf in zip(gpu_uuids, gpu_bdfs))
    return _canonical_sha256({"pairs": pairs})


def _exact_switch_slots(value: Optional[list[str]]) -> Optional[list[str]]:
    if value is not None and (
        not value or tuple(value) != platform_guest_nvswitch_slot_map(len(value))
    ):
        raise ValueError(
            "GPU workload NVSwitch guest slots must be the fixed switch slot plan"
        )
    return value


class GpuPlatformJobPortV1(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    port: int = Field(..., ge=1, le=65535)
    proto: Literal["tcp", "udp", "http"]


class GpuPlatformWorkloadIdentityV1(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    schema_: Literal["chutes.gpu-platform-workload-identity"] = Field(alias="schema")
    version: Literal[1]
    workload_owner: str
    chute_id: str
    job_id: Optional[str] = None
    chute_version: str = Field(..., min_length=1, max_length=256)
    chute_revision: Optional[str] = Field(None, pattern=r"^[0-9a-fA-F]{40}$")
    image_id: str
    image_ref: str = Field(..., min_length=3, max_length=512)
    container_repository: str = Field(..., min_length=1, max_length=512)
    container_manifest_digest: str
    ref_str: str = Field(..., min_length=3, max_length=256)
    chutes_version: Optional[str] = Field(None, min_length=1, max_length=128)
    allow_external_egress: bool
    lock_modules: bool
    disk_gb: int = Field(..., ge=1, le=1000)
    job_method: Optional[str] = Field(None, min_length=1, max_length=256)
    job_ports: list[GpuPlatformJobPortV1] = Field(default_factory=list, max_length=64)

    @field_validator("version", mode="before")
    @classmethod
    def _exact_integer_version(cls, value: Any) -> int:
        return _exact_version(value, 1, "GPU workload identity")

    @field_validator("workload_owner", "chute_id", "job_id", "image_id")
    @classmethod
    def _canonical_ids(cls, value: Optional[str]) -> Optional[str]:
        if value is not None and not _ID_RE.fullmatch(value):
            raise ValueError("GPU workload identity has an invalid identifier")
        return value

    @field_validator("container_repository")
    @classmethod
    def _canonical_repository(cls, value: str) -> str:
        if not _OCI_REPOSITORY_RE.fullmatch(value):
            raise ValueError("GPU workload identity repository is not canonical")
        return value

    @field_validator("container_manifest_digest")
    @classmethod
    def _canonical_manifest_digest(cls, value: str) -> str:
        if not _OCI_DIGEST_RE.fullmatch(value):
            raise ValueError("GPU workload identity manifest is not canonical")
        return value

    @model_validator(mode="after")
    def _exact_shape(self) -> "GpuPlatformWorkloadIdentityV1":
        if (
            self.image_ref != self.image_ref.lower()
            or ":" not in self.image_ref
            or self.image_ref.rsplit(":", 1)[0] != self.container_repository
        ):
            raise ValueError("GPU workload image reference is not canonical")
        return self


PROD_COMPAT_CLAIMS_SCHEMA = "chutes.gpu-prod-compat-claims.v1"
# A Bittensor ss58 address (base58, 46 to 48 characters); the guest decodes it again before use.
_SS58_RE = re.compile(r"^[1-9A-HJ-NP-Za-km-z]{46,48}$")


class GpuProdCompatClaimsV1(BaseModel):
    """The signed prod-compat object of a per-workload launch (an official Chutes chute registered
    with prod chutes-api): the prod validator hotkey that signs prod's calls to this TD (the guest
    also needs it in its measured allow-list), the hotkey of the miner whose machine runs the TD
    (the chute runs under it, and the miner registers the TD with prod under it), and the
    chute's vms-published build (``chutes-build-manifest/v1``): ``build_manifest_sha256`` (the
    build's ``document_sha256``), ``code_sha256`` (the chute module's SHA-256, prod's
    ``sha256(chute.code)``) and ``models``, its declared models (1 to 4 exact ``{repo_id, revision,
    manifest_sha256}``, sorted by repository and commit; ``model_check.validate_models``), which
    the agent checks before the container starts. Every field is required and exact as signed."""

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    schema_: Literal["chutes.gpu-prod-compat-claims.v1"] = Field(alias="schema")
    version: Literal[1]
    prod_validator_ss58: str = Field(..., pattern=_SS58_RE.pattern)
    prod_miner_ss58: str = Field(..., pattern=_SS58_RE.pattern)
    models: list[dict[str, str]]
    code_sha256: str
    build_manifest_sha256: str

    @model_validator(mode="before")
    @classmethod
    def _no_explicit_null(cls, value: Any) -> Any:
        if isinstance(value, dict) and any(item is None for item in value.values()):
            raise ValueError("prod-compat claims carry no null field")
        return value

    @field_validator("version", mode="before")
    @classmethod
    def _exact_integer_version(cls, value: Any) -> int:
        return _exact_version(value, 1, "GPU prod-compat claims")

    @field_validator("models", mode="before")
    @classmethod
    def _declared_models(cls, value: Any) -> list[dict[str, str]]:
        from chutes_agent.model_check import ModelCheckRefused, validate_models

        try:
            return validate_models(value)
        except ModelCheckRefused as exc:
            raise ValueError(str(exc)) from None

    @field_validator("code_sha256", "build_manifest_sha256", mode="before")
    @classmethod
    def _exact_digest(cls, value: Any) -> str:
        if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
            raise ValueError("a prod-compat digest must be 64 lowercase hex characters")
        return value

    @model_validator(mode="after")
    def _distinct_identities(self) -> "GpuProdCompatClaimsV1":
        if self.prod_validator_ss58 == self.prod_miner_ss58:
            raise ValueError("the prod validator and the miner hotkey must differ")
        return self


class GpuWorkloadLaunchClaimsV1(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    schema_: Literal["chutes.gpu-workload-launch-claims.v1"] = Field(alias="schema")
    version: Literal[1]
    host_id: str
    host_key_generation: int = Field(..., ge=1)
    host_boot_id: str
    host_boot_generation: int = Field(..., ge=1)
    snapshot_generation: int = Field(..., ge=1)
    topology_fingerprint: str
    capacity_generation: int = Field(..., ge=1)
    isolation_unit_ids: list[str] = Field(..., min_length=1, max_length=64)
    lease_id: str
    lease_generation: int = Field(..., ge=1)
    subset_digest: str
    gpu_uuids: list[str] = Field(..., min_length=1, max_length=64)
    gpu_bdfs: list[str] = Field(..., min_length=1, max_length=64)
    gpu_identifiers: list[str] = Field(..., min_length=1, max_length=64)
    expected_guest_pci_slots: list[str] = Field(..., min_length=1, max_length=64)
    release_id: str
    release_target_sha256: str
    profile_id: str = Field(..., pattern=r"^[a-z0-9][a-z0-9-]{0,63}$")
    shape_id: str = Field(..., pattern=r"^[a-z0-9][a-z0-9-]{0,63}$")
    profile_contract_sha256: str
    measurement_name: str = Field(..., pattern=r"^[A-Za-z0-9][A-Za-z0-9._+-]{0,255}$")
    qemu_binary_sha256: str
    qemu_package_version: str = Field(..., min_length=1, max_length=128)
    machine_type: str = Field(..., min_length=1, max_length=64)
    tdvf_sha256: str
    image_sha256: str
    image_version: str = Field(..., min_length=1, max_length=128)
    kernel_sha256: str
    initrd_sha256: str
    mode_cmdline_sha256: str
    # An SEV-SNP lease measures its kernel through the SNP launch digest
    # (kernel-hashes); the owner-VM claims V2 keep the TDX modes only.
    kernel_measurement_mode: Literal[
        "qemu-patched", "efi-image-as-is", "snp-kernel-hashes"
    ]
    vcpus: int = Field(..., ge=1, le=4096)
    memory_mib: int = Field(..., ge=1, le=(2**63 - 1) // (1024**2))
    scratch_gb: int = Field(..., ge=1, le=1000000)
    mmio64_mib: int = Field(..., ge=1, le=(2**63 - 1) // (1024**2))
    management_mode: Literal["platform"]
    compute_type: Literal["gpu"]
    capability: Literal["gpu_per_workload_td_v1"]
    server_id: str
    process_incarnation: str
    workload_identity: GpuPlatformWorkloadIdentityV1
    descriptor_closure_sha256: str
    # Sibling PCI functions the host keeps bound to vfio; never admitted into the guest. Omitted
    # when empty, so the digest is unchanged.
    ancillary_bdfs: Optional[list[str]] = Field(
        default=None, min_length=1, max_length=256
    )
    # Signed NVSwitch slots (protected-pcie) and ``"nvle"`` mode; None when absent, never [], so the
    # digest matches the validator's serialization. Owner-VM claims V2 carry the slots, never the mode.
    expected_guest_nvswitch_slots: Optional[list[str]] = Field(
        default=None, min_length=1, max_length=64
    )
    expected_multi_gpu_mode: Optional[Literal["nvle"]] = None
    default_volume_id: str
    launch_nonce: str
    issued_at: datetime
    expires_at: datetime
    # An official Chutes chute registered with prod chutes-api (``chutes_agent.prod_compat``).
    # Omitted when absent, so every other launch's canonical digest is unchanged.
    prod_compat: Optional[GpuProdCompatClaimsV1] = None

    @field_validator("version", mode="before")
    @classmethod
    def _exact_integer_version(cls, value: Any) -> int:
        return _exact_version(value, 1, "GPU workload claim")

    @field_validator("expected_guest_nvswitch_slots")
    @classmethod
    def _switch_slot_plan(cls, value: Optional[list[str]]) -> Optional[list[str]]:
        return _exact_switch_slots(value)

    @field_validator(
        "topology_fingerprint",
        "subset_digest",
        "release_target_sha256",
        "profile_contract_sha256",
        "qemu_binary_sha256",
        "tdvf_sha256",
        "image_sha256",
        "kernel_sha256",
        "initrd_sha256",
        "mode_cmdline_sha256",
        "descriptor_closure_sha256",
    )
    @classmethod
    def _canonical_digest(cls, value: str) -> str:
        if not _SHA256_RE.fullmatch(value):
            raise ValueError("GPU workload claim digest must be lowercase sha256")
        return value

    @field_validator("host_boot_id")
    @classmethod
    def _canonical_boot_id(cls, value: str) -> str:
        if not _BOOT_ID_RE.fullmatch(value):
            raise ValueError("GPU workload host_boot_id must be a canonical UUID")
        return value

    @field_validator("ancillary_bdfs")
    @classmethod
    def _canonical_ancillary(cls, value: Optional[list[str]]) -> Optional[list[str]]:
        if value is None:
            return value
        if value != sorted(set(value)) or any(
            not _BDF_RE.fullmatch(item) for item in value
        ):
            raise ValueError(
                "GPU workload claim ancillary BDFs must be sorted unique and canonical"
            )
        return value

    @model_validator(mode="after")
    def _prod_compat_chute(self) -> "GpuWorkloadLaunchClaimsV1":
        # Prod-compat runs one official chute: never a job, never with job ports.
        if self.prod_compat is not None and (
            self.workload_identity.job_id is not None or self.workload_identity.job_ports
        ):
            raise ValueError("a prod-compat GPU workload is a chute, never a job")
        return self

    @model_validator(mode="after")
    def _ancillary_disjoint(self) -> "GpuWorkloadLaunchClaimsV1":
        if self.ancillary_bdfs and set(self.ancillary_bdfs) & set(self.gpu_bdfs):
            raise ValueError(
                "GPU workload claim ancillary BDFs must be disjoint from its GPUs"
            )
        if (
            self.expected_multi_gpu_mode is not None
            and self.expected_guest_nvswitch_slots
        ):
            raise ValueError(
                "an nvle GPU workload claim carries no NVSwitch guest slots"
            )
        if self.expected_guest_nvswitch_slots and set(
            self.expected_guest_nvswitch_slots
        ) & set(self.expected_guest_pci_slots):
            raise ValueError(
                "GPU workload NVSwitch guest slots must be disjoint from its GPU slots"
            )
        return self

    @field_validator("isolation_unit_ids")
    @classmethod
    def _canonical_units(cls, value: list[str]) -> list[str]:
        if value != sorted(set(value)) or any(
            not _SHA256_RE.fullmatch(item) for item in value
        ):
            raise ValueError(
                "GPU workload isolation unit ids must be sorted unique sha256"
            )
        return value

    @field_validator("gpu_uuids")
    @classmethod
    def _canonical_uuids(cls, value: list[str]) -> list[str]:
        if value != sorted(set(value)) or any(
            not _GPU_UUID_RE.fullmatch(item) for item in value
        ):
            raise ValueError("GPU UUID claims must be sorted unique canonical UUIDs")
        return value

    @field_validator("gpu_bdfs", "expected_guest_pci_slots")
    @classmethod
    def _aligned_bdfs(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value) or any(
            not _BDF_RE.fullmatch(item) for item in value
        ):
            raise ValueError("GPU workload BDF tuples must be unique canonical BDFs")
        return value

    @field_validator("gpu_identifiers")
    @classmethod
    def _aligned_identifiers(cls, value: list[str]) -> list[str]:
        if any(not _IDENTIFIER_RE.fullmatch(item) for item in value):
            raise ValueError("GPU workload identifiers must use canonical form")
        return value

    @field_validator(
        "host_id", "lease_id", "release_id", "server_id", "default_volume_id"
    )
    @classmethod
    def _canonical_ids(cls, value: str) -> str:
        if not _ID_RE.fullmatch(value):
            raise ValueError("GPU workload identifier has an invalid format")
        return value

    @field_validator("process_incarnation")
    @classmethod
    def _canonical_process(cls, value: str) -> str:
        if not _PROCESS_RE.fullmatch(value):
            raise ValueError("GPU workload process_incarnation has an invalid format")
        return value

    @field_validator("launch_nonce")
    @classmethod
    def _canonical_nonce(cls, value: str) -> str:
        try:
            raw = base64.b64decode(value, validate=True)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "GPU workload launch nonce must be canonical base64"
            ) from exc
        if len(raw) != 32 or base64.b64encode(raw).decode("ascii") != value:
            raise ValueError("GPU workload launch nonce must encode exactly 32 bytes")
        return value

    @model_validator(mode="after")
    def _exact_shape(self) -> "GpuWorkloadLaunchClaimsV1":
        if not (
            len(self.gpu_uuids)
            == len(self.gpu_bdfs)
            == len(self.gpu_identifiers)
            == len(self.expected_guest_pci_slots)
        ):
            raise ValueError("GPU workload per-GPU tuples must be aligned equal-length")
        if (
            workload_gpu_subset_digest(self.gpu_uuids, self.gpu_bdfs)
            != self.subset_digest
        ):
            raise ValueError(
                "GPU workload subset digest does not match the reserved device subset"
            )
        if self.expires_at <= self.issued_at:
            raise ValueError("GPU workload claim expiry must follow issuance")
        return self


class _GpuWorkloadPhysicalClaims(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    host_id: str
    host_key_generation: int = Field(..., ge=1)
    host_boot_id: str
    host_boot_generation: int = Field(..., ge=1)
    snapshot_generation: int = Field(..., ge=1)
    topology_fingerprint: str
    capacity_generation: int = Field(..., ge=1)
    isolation_unit_ids: list[str] = Field(..., min_length=1, max_length=64)
    lease_id: str
    lease_generation: int = Field(..., ge=1)
    subset_digest: str
    gpu_uuids: list[str] = Field(..., min_length=1, max_length=64)
    gpu_bdfs: list[str] = Field(..., min_length=1, max_length=64)
    gpu_identifiers: list[str] = Field(..., min_length=1, max_length=64)
    expected_guest_pci_slots: list[str] = Field(..., min_length=1, max_length=64)
    release_id: str
    release_target_sha256: str
    profile_id: str = Field(..., pattern=r"^[a-z0-9][a-z0-9-]{0,63}$")
    shape_id: str = Field(..., pattern=r"^[a-z0-9][a-z0-9-]{0,63}$")
    profile_contract_sha256: str
    measurement_name: str = Field(..., pattern=r"^[A-Za-z0-9][A-Za-z0-9._+-]{0,255}$")
    qemu_binary_sha256: str
    qemu_package_version: str = Field(..., min_length=1, max_length=128)
    machine_type: str = Field(..., min_length=1, max_length=64)
    tdvf_sha256: str
    image_sha256: str
    image_version: str = Field(..., min_length=1, max_length=128)
    kernel_sha256: str
    initrd_sha256: str
    mode_cmdline_sha256: str
    kernel_measurement_mode: Literal["qemu-patched", "efi-image-as-is"]
    vcpus: int = Field(..., ge=1, le=4096)
    memory_mib: int = Field(..., ge=1, le=(2**63 - 1) // (1024**2))
    scratch_gb: int = Field(..., ge=1, le=1000000)
    mmio64_mib: int = Field(..., ge=1, le=(2**63 - 1) // (1024**2))
    management_mode: Literal["platform"]
    compute_type: Literal["gpu"]
    capability: Literal["gpu_per_workload_td_v1"]
    server_id: str
    process_incarnation: str
    # Sibling PCI functions the host keeps bound to vfio; never admitted into the guest.
    ancillary_bdfs: Optional[list[str]] = Field(
        default=None, min_length=1, max_length=256
    )
    launch_nonce: str
    issued_at: datetime
    expires_at: datetime

    @field_validator(
        "topology_fingerprint",
        "subset_digest",
        "release_target_sha256",
        "profile_contract_sha256",
        "qemu_binary_sha256",
        "tdvf_sha256",
        "image_sha256",
        "kernel_sha256",
        "initrd_sha256",
        "mode_cmdline_sha256",
    )
    @classmethod
    def _canonical_digest(cls, value: str) -> str:
        if not _SHA256_RE.fullmatch(value):
            raise ValueError("GPU workload claim digest must be lowercase sha256")
        return value

    @field_validator("host_boot_id")
    @classmethod
    def _canonical_boot_id(cls, value: str) -> str:
        if not _BOOT_ID_RE.fullmatch(value):
            raise ValueError("GPU workload host_boot_id must be a canonical UUID")
        return value

    @field_validator("ancillary_bdfs")
    @classmethod
    def _canonical_ancillary(cls, value: Optional[list[str]]) -> Optional[list[str]]:
        if value is None:
            return value
        if value != sorted(set(value)) or any(
            not _BDF_RE.fullmatch(item) for item in value
        ):
            raise ValueError(
                "GPU workload claim ancillary BDFs must be sorted unique and canonical"
            )
        return value

    @model_validator(mode="after")
    def _ancillary_disjoint(self) -> "_GpuWorkloadPhysicalClaims":
        if self.ancillary_bdfs and set(self.ancillary_bdfs) & set(self.gpu_bdfs):
            raise ValueError(
                "GPU workload claim ancillary BDFs must be disjoint from its GPUs"
            )
        return self

    @field_validator("isolation_unit_ids")
    @classmethod
    def _canonical_units(cls, value: list[str]) -> list[str]:
        if value != sorted(set(value)) or any(
            not _SHA256_RE.fullmatch(item) for item in value
        ):
            raise ValueError(
                "GPU workload isolation unit ids must be sorted unique sha256"
            )
        return value

    @field_validator("gpu_uuids")
    @classmethod
    def _canonical_uuids(cls, value: list[str]) -> list[str]:
        if value != sorted(set(value)) or any(
            not _GPU_UUID_RE.fullmatch(item) for item in value
        ):
            raise ValueError("GPU UUID claims must be sorted unique canonical UUIDs")
        return value

    @field_validator("gpu_bdfs", "expected_guest_pci_slots")
    @classmethod
    def _aligned_bdfs(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value) or any(
            not _BDF_RE.fullmatch(item) for item in value
        ):
            raise ValueError("GPU workload BDF tuples must be unique canonical BDFs")
        return value

    @field_validator("gpu_identifiers")
    @classmethod
    def _aligned_identifiers(cls, value: list[str]) -> list[str]:
        if any(not _IDENTIFIER_RE.fullmatch(item) for item in value):
            raise ValueError("GPU workload identifiers must use canonical form")
        return value

    @field_validator("host_id", "lease_id", "release_id", "server_id")
    @classmethod
    def _canonical_ids(cls, value: str) -> str:
        if not _ID_RE.fullmatch(value):
            raise ValueError("GPU workload identifier has an invalid format")
        return value

    @field_validator("process_incarnation")
    @classmethod
    def _canonical_process(cls, value: str) -> str:
        if not _PROCESS_RE.fullmatch(value):
            raise ValueError("GPU workload process_incarnation has an invalid format")
        return value

    @field_validator("launch_nonce")
    @classmethod
    def _canonical_nonce(cls, value: str) -> str:
        try:
            raw = base64.b64decode(value, validate=True)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "GPU workload launch nonce must be canonical base64"
            ) from exc
        if len(raw) != 32 or base64.b64encode(raw).decode("ascii") != value:
            raise ValueError("GPU workload launch nonce must encode exactly 32 bytes")
        return value

    @model_validator(mode="after")
    def _exact_shape(self) -> "_GpuWorkloadPhysicalClaims":
        if not (
            len(self.gpu_uuids)
            == len(self.gpu_bdfs)
            == len(self.gpu_identifiers)
            == len(self.expected_guest_pci_slots)
        ):
            raise ValueError("GPU workload per-GPU tuples must be aligned equal-length")
        if (
            workload_gpu_subset_digest(self.gpu_uuids, self.gpu_bdfs)
            != self.subset_digest
        ):
            raise ValueError(
                "GPU workload subset digest does not match the reserved device subset"
            )
        if self.expires_at <= self.issued_at:
            raise ValueError("GPU workload claim expiry must follow issuance")
        return self


class GpuWorkloadLaunchClaimsV2(_GpuWorkloadPhysicalClaims):
    """Owner identity over the unchanged exclusive physical GPU custody."""

    schema_: Literal["chutes.gpu-workload-launch-claims.v2"] = Field(alias="schema")
    version: Literal[2]
    workload_kind: Literal["owner_vm"]
    vm_workload_id: str
    vm_artifact_id: str
    workload_owner_user_id: str
    vm_launch_generation: int = Field(..., ge=1, strict=True)
    artifact_root_sha256: str = Field(..., pattern=r"^[0-9a-f]{64}$")
    artifact_kernel_sha256: str = Field(..., pattern=r"^[0-9a-f]{64}$")
    artifact_initrd_sha256: str = Field(..., pattern=r"^[0-9a-f]{64}$")
    artifact_cmdline_sha256: str = Field(..., pattern=r"^[0-9a-f]{64}$")
    verity_root_hash: str = Field(..., pattern=r"^[0-9a-f]{64}$")
    boot_config_sha256: str = Field(..., pattern=r"^[0-9a-f]{64}$")
    mount_declarations_sha256: str = Field(..., pattern=r"^[0-9a-f]{64}$")
    guest_integration_version: str = Field(..., pattern=r"^[0-9]+\.[0-9]+\.[0-9]+$")
    platform_release_channel: str = Field(..., min_length=1, max_length=128)
    platform_contract_sha256: str = Field(..., pattern=r"^[0-9a-f]{64}$")
    platform_image_version: str = Field(..., min_length=1, max_length=128)
    ssh_enabled: bool = Field(..., strict=True)
    allowed_custody_policy_ids: list[str] = Field(..., max_length=16)
    allow_external_egress: bool = Field(..., strict=True)
    # The NVSwitches of a whole board (protected-pcie), as in V1: None when absent, never [].
    expected_guest_nvswitch_slots: Optional[list[str]] = Field(
        default=None, min_length=1, max_length=64
    )

    @field_validator("version", mode="before")
    @classmethod
    def _exact_integer_version(cls, value: Any) -> int:
        return _exact_version(value, 2, "GPU owner VM launch claims")

    @field_validator(
        "vm_workload_id",
        "vm_artifact_id",
        "workload_owner_user_id",
        "lease_id",
        "process_incarnation",
    )
    @classmethod
    def _owner_uuid(cls, value: str) -> str:
        if not _BOOT_ID_RE.fullmatch(value):
            raise ValueError("GPU owner VM identity must be a canonical UUID")
        return value

    @field_validator("expected_guest_nvswitch_slots")
    @classmethod
    def _owner_switch_slot_plan(cls, value: Optional[list[str]]) -> Optional[list[str]]:
        return _exact_switch_slots(value)

    @field_validator("allowed_custody_policy_ids")
    @classmethod
    def _policy_ids(cls, value: list[str]) -> list[str]:
        if value != sorted(set(value)) or any(
            not _SHA256_RE.fullmatch(v) for v in value
        ):
            raise ValueError(
                "GPU owner custody policy ids must be sorted unique sha256"
            )
        return value

    @model_validator(mode="after")
    def _owner_boot_identity(self) -> "GpuWorkloadLaunchClaimsV2":
        if self.server_id != "vm-" + self.process_incarnation:
            raise ValueError("GPU owner server identity differs from its process")
        if set(self.expected_guest_nvswitch_slots or ()) & set(
            self.expected_guest_pci_slots
        ):
            raise ValueError(
                "GPU owner NVSwitch guest slots must be disjoint from its GPU slots"
            )
        if (
            self.artifact_root_sha256 != self.image_sha256
            or self.artifact_kernel_sha256 != self.kernel_sha256
            or self.artifact_initrd_sha256 != self.initrd_sha256
            or self.artifact_cmdline_sha256 != self.mode_cmdline_sha256
        ):
            raise ValueError("GPU owner artifact differs from the actual boot inputs")
        return self


GPU_WORKLOAD_CLAIM_MODEL_FIELDS = frozenset(
    field.alias or name
    for name, field in GpuWorkloadLaunchClaimsV1.model_fields.items()
)


def parse_exact_workload_gpu_claims(
    value: Any,
) -> GpuWorkloadLaunchClaimsV1 | GpuWorkloadLaunchClaimsV2:
    if not isinstance(value, dict):
        raise ValueError("GPU workload claims must be an object")
    model = (
        GpuWorkloadLaunchClaimsV2
        if value.get("schema") == OWNER_WORKLOAD_CLAIMS_SCHEMA
        else GpuWorkloadLaunchClaimsV1
    )
    claims = model.model_validate(value)
    canonical = claims.model_dump(
        mode="json",
        exclude_none=True,
        by_alias=True,
    )
    if set(value) != set(canonical):
        raise ValueError("GPU workload claim field set is not canonical")
    return claims


def parse_exact_per_workload_launch_claims(
    value: Any,
) -> GpuWorkloadLaunchClaimsV1 | GpuWorkloadLaunchClaimsV2:
    """Parse ``gpu_per_workload_td_v1`` launch claims: only the container V1 and owner VM V2
    schemas are accepted."""

    if not isinstance(value, dict):
        raise ValueError("GPU workload claims must be an object")
    if value.get("schema") not in WORKLOAD_CLAIMS_SCHEMAS:
        raise ValueError(
            "GPU claims schema cannot authorize a gpu_per_workload_td_v1 launch"
        )
    return parse_exact_workload_gpu_claims(value)


def canonical_workload_gpu_claim_bytes(
    claims: GpuWorkloadLaunchClaimsV1 | GpuWorkloadLaunchClaimsV2,
) -> bytes:
    return json.dumps(
        claims.model_dump(mode="json", exclude_none=True, by_alias=True),
        ensure_ascii=True,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("ascii")


def expected_guest_device_view(claims: dict[str, Any]) -> list[dict[str, str]]:
    """The exact (guest PCI slot -> device identity) plan the claims imply.

    The claim tuples are aligned on sorted ``gpu_uuids``; the host attaches GPUs in ascending host
    BDF order, so the GPU with the i-th smallest host BDF sits at ``expected_guest_pci_slots[i]``.
    Raises ``ValueError`` on misaligned or duplicate tuples or a slot plan that is not ascending.
    """

    gpu_uuids = list(claims.get("gpu_uuids") or [])
    gpu_bdfs = list(claims.get("gpu_bdfs") or [])
    guest_slots = list(claims.get("expected_guest_pci_slots") or [])
    if not gpu_uuids or not (len(gpu_uuids) == len(gpu_bdfs) == len(guest_slots)):
        raise ValueError("GPU workload per-GPU tuples must be aligned equal-length")
    if len(set(gpu_uuids)) != len(gpu_uuids) or len(set(gpu_bdfs)) != len(gpu_bdfs):
        raise ValueError("GPU workload per-GPU tuples must be unique")
    if guest_slots != sorted(set(guest_slots)):
        raise ValueError(
            "GPU workload guest slot map is not the deterministic "
            "ascending attach order"
        )
    order = sorted(range(len(gpu_bdfs)), key=lambda index: gpu_bdfs[index])
    return [
        {
            "guest_pci_slot": guest_slots[rank],
            "gpu_uuid": gpu_uuids[index],
        }
        for rank, index in enumerate(order)
    ]


class GpuSignedWorkloadLaunchClaimsEnvelopeV1(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    schema_: Literal["chutes.gpu-signed-workload-launch-claims.v1"] = Field(
        alias="schema"
    )
    version: Literal[1]
    claims: GpuWorkloadLaunchClaimsV1
    claims_sha256: str
    signature: str
    launch_public_key_id: str
    launch_public_key_epoch: int = Field(..., ge=1)

    @field_validator("version", mode="before")
    @classmethod
    def _exact_integer_version(cls, value: Any) -> int:
        return _exact_version(value, 1, "signed GPU workload claim")

    @field_validator("claims_sha256", "launch_public_key_id")
    @classmethod
    def _canonical_digest(cls, value: str) -> str:
        if not _SHA256_RE.fullmatch(value):
            raise ValueError(
                "signed GPU workload claim identity must be lowercase sha256"
            )
        return value

    @field_validator("signature")
    @classmethod
    def _canonical_signature(cls, value: str) -> str:
        try:
            raw = base64.b64decode(value, validate=True)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "GPU workload claim signature must be canonical base64"
            ) from exc
        if not 64 <= len(raw) <= 80 or base64.b64encode(raw).decode("ascii") != value:
            raise ValueError("GPU workload claim signature must be canonical DER ECDSA")
        return value

    @model_validator(mode="after")
    def _matches_claims(self) -> "GpuSignedWorkloadLaunchClaimsEnvelopeV1":
        if (
            hashlib.sha256(canonical_workload_gpu_claim_bytes(self.claims)).hexdigest()
            != self.claims_sha256
        ):
            raise ValueError(
                "signed GPU workload claim digest differs from canonical claims"
            )
        return self


class GpuSignedWorkloadLaunchClaimsEnvelopeV2(GpuSignedWorkloadLaunchClaimsEnvelopeV1):
    schema_: Literal["chutes.gpu-signed-workload-launch-claims.v2"] = Field(
        alias="schema"
    )
    version: Literal[2]
    claims: GpuWorkloadLaunchClaimsV2

    @field_validator("version", mode="before")
    @classmethod
    def _exact_integer_version(cls, value: Any) -> int:
        return _exact_version(value, 2, "signed GPU owner VM claim")


GPU_SIGNED_WORKLOAD_ENVELOPE_FIELDS = frozenset(
    field.alias or name
    for name, field in GpuSignedWorkloadLaunchClaimsEnvelopeV1.model_fields.items()
)


def parse_exact_signed_workload_gpu_claims(
    value: Any,
) -> GpuSignedWorkloadLaunchClaimsEnvelopeV1 | GpuSignedWorkloadLaunchClaimsEnvelopeV2:
    if not isinstance(value, dict):
        raise ValueError("signed GPU workload claims must be an object")
    model = (
        GpuSignedWorkloadLaunchClaimsEnvelopeV2
        if value.get("schema") == SIGNED_OWNER_WORKLOAD_CLAIMS_SCHEMA
        else GpuSignedWorkloadLaunchClaimsEnvelopeV1
    )
    if model is GpuSignedWorkloadLaunchClaimsEnvelopeV2:
        parse_exact_per_workload_launch_claims(value.get("claims"))
    envelope = model.model_validate(value)
    canonical = envelope.model_dump(
        mode="json",
        exclude_none=True,
        by_alias=True,
    )
    if set(value) != set(canonical):
        raise ValueError(
            "signed GPU workload claim envelope field set is not canonical"
        )
    return envelope


def verify_signed_workload_gpu_claims(
    value: Any,
    *,
    launch_public_key_spki_der: bytes,
    expected_launch_public_key_id: str,
    expected_launch_public_key_epoch: int,
) -> GpuWorkloadLaunchClaimsV1 | GpuWorkloadLaunchClaimsV2:
    """Return the claims only after their detached ES256 signature verifies against the measured
    launch key; no field is trusted before."""

    envelope = parse_exact_signed_workload_gpu_claims(value)
    try:
        public_key = serialization.load_der_public_key(launch_public_key_spki_der)
    except (ValueError, TypeError) as exc:
        raise ValueError("GPU workload launch public key is invalid") from exc
    if not isinstance(public_key, ec.EllipticCurvePublicKey) or not isinstance(
        public_key.curve, ec.SECP256R1
    ):
        raise ValueError("GPU workload launch public key must be P-256")
    spki_der = public_key.public_bytes(
        serialization.Encoding.DER,
        serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    if (
        hashlib.sha256(spki_der).hexdigest() != envelope.launch_public_key_id
        or envelope.launch_public_key_id != expected_launch_public_key_id.lower()
    ):
        raise ValueError(
            "GPU workload claim signer differs from the measured launch key identity"
        )
    if (
        type(expected_launch_public_key_epoch) is not int
        or envelope.launch_public_key_epoch != expected_launch_public_key_epoch
    ):
        raise ValueError(
            "GPU workload claim signer differs from the measured launch key epoch"
        )
    try:
        public_key.verify(
            base64.b64decode(envelope.signature, validate=True),
            canonical_workload_gpu_claim_bytes(envelope.claims),
            ec.ECDSA(hashes.SHA256()),
        )
    except (InvalidSignature, TypeError, ValueError) as exc:
        raise ValueError("GPU workload launch claim signature is invalid") from exc
    return envelope.claims


class GpuWorkloadLeaseIdentityV1(BaseModel):
    """Runtime workload identity; the lease authorizes every transition."""

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    schema_: Literal["chutes.gpu-workload-lease-identity.v1"] = Field(alias="schema")
    version: Literal[1]
    lease_id: str
    lease_generation: int = Field(..., ge=1)
    isolation_unit_ids: list[str] = Field(..., min_length=1, max_length=64)
    host_id: str
    host_boot_id: str
    host_boot_generation: int = Field(..., ge=1)
    server_id: str
    process_incarnation: str
    gpu_uuids: list[str] = Field(..., min_length=1, max_length=64)
    chute_id: str
    job_id: Optional[str] = None
    config_id: Optional[str] = None
    instance_id: Optional[str] = None
    attestation_id: str

    @field_validator("version", mode="before")
    @classmethod
    def _exact_integer_version(cls, value: Any) -> int:
        return _exact_version(value, 1, "GPU workload lease identity")

    @field_validator("host_boot_id")
    @classmethod
    def _canonical_boot_id(cls, value: str) -> str:
        if not _BOOT_ID_RE.fullmatch(value):
            raise ValueError("GPU workload host_boot_id must be a canonical UUID")
        return value

    @field_validator("isolation_unit_ids")
    @classmethod
    def _canonical_units(cls, value: list[str]) -> list[str]:
        if value != sorted(set(value)) or any(
            not _SHA256_RE.fullmatch(item) for item in value
        ):
            raise ValueError(
                "GPU workload isolation unit ids must be sorted unique sha256"
            )
        return value

    @field_validator("gpu_uuids")
    @classmethod
    def _canonical_uuids(cls, value: list[str]) -> list[str]:
        if value != sorted(set(value)) or any(
            not _GPU_UUID_RE.fullmatch(item) for item in value
        ):
            raise ValueError("GPU UUID claims must be sorted unique canonical UUIDs")
        return value

    @field_validator(
        "lease_id",
        "host_id",
        "server_id",
        "chute_id",
        "job_id",
        "config_id",
        "instance_id",
        "attestation_id",
    )
    @classmethod
    def _canonical_ids(cls, value: Optional[str]) -> Optional[str]:
        if value is not None and not _ID_RE.fullmatch(value):
            raise ValueError("GPU workload identifier has an invalid format")
        return value

    @field_validator("process_incarnation")
    @classmethod
    def _canonical_process(cls, value: str) -> str:
        if not _PROCESS_RE.fullmatch(value):
            raise ValueError("GPU workload process_incarnation has an invalid format")
        return value


GPU_WORKLOAD_LEASE_IDENTITY_FIELDS = frozenset(
    field.alias or name
    for name, field in GpuWorkloadLeaseIdentityV1.model_fields.items()
)


def parse_exact_workload_lease_identity(value: Any) -> GpuWorkloadLeaseIdentityV1:
    if not isinstance(value, dict):
        raise ValueError("GPU workload lease identity must be an object")
    identity = GpuWorkloadLeaseIdentityV1.model_validate(value)
    canonical = identity.model_dump(
        mode="json",
        exclude_none=True,
        by_alias=True,
    )
    if set(value) != set(canonical):
        raise ValueError("GPU workload lease identity field set is not canonical")
    return identity
