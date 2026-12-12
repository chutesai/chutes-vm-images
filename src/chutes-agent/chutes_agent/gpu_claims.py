"""Exact validator GPU launch-reservation wire contract."""

from __future__ import annotations

import base64
import hashlib
import json
import re
from datetime import datetime
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_BDF_RE = re.compile(r"^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$")
_GPU_UUID_RE = re.compile(
    r"^GPU-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"
)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_OCI_DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
_OCI_SIGNATURE_TAG_RE = re.compile(r"^sha256-[0-9a-f]{64}\.sig$")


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


class GpuLaunchReservationClaimsV1(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        populate_by_name=True,
    )

    schema_: Literal["chutes.gpu-launch-reservation"] = Field(alias="schema")
    version: Literal[1]
    reservation_id: str
    token_id: str
    owner_hotkey: str
    workload_owner: str
    host_id: str
    host_key_generation: int = Field(..., ge=1)
    host_boot_generation: int = Field(..., ge=1)
    compute_type: Literal["gpu"]
    tee_type: Literal["tdx"]
    management_mode: Literal["platform", "miner"]
    allocation_group_id: str
    allocation_group_generation: int = Field(..., ge=1)
    reservation_generation: int = Field(..., ge=1)
    gpu_bdfs: list[str] = Field(..., min_length=1, max_length=64)
    gpu_uuids: list[str] = Field(..., min_length=1, max_length=64)
    gpu_identifiers: list[str] = Field(..., min_length=1, max_length=64)
    gpu_attestation_certificate_sha256s: list[str] = Field(
        ..., min_length=1, max_length=64
    )
    topology_fingerprint: str
    gpu_release_id: str
    gpu_profile_id: str
    profile_contract_sha256: str
    measurement_name: str
    kernel_measurement_mode: Literal["qemu-patched", "efi-image-as-is"]
    qemu_binary_sha256: str
    qemu_package_version: str
    machine_type: str
    tdvf_sha256: str
    image_sha256: str
    image_version: str
    kernel_sha256: str
    initrd_sha256: str
    mode_cmdline_sha256: str
    release_target_sha256: str
    server_id: str
    process_incarnation: str
    legacy_vm_name: Optional[str] = None
    legacy_migration_id: Optional[str] = None
    chute_id: Optional[str] = None
    job_id: Optional[str] = None
    container_repository: Optional[str] = None
    container_manifest_digest: Optional[str] = None
    descriptor_closure_sha256: Optional[str] = None
    allowed_manifests: list[str] = Field(default_factory=list, max_length=128)
    allowed_blobs: list[str] = Field(default_factory=list, max_length=2048)
    allowed_manifest_tags: list[str] = Field(default_factory=list, max_length=32)
    manifest_tag_digests: dict[str, str] = Field(default_factory=dict)
    miner_hourly_cost: Optional[float] = Field(None, gt=0, allow_inf_nan=False)
    launch_nonce: str
    issued_at: datetime
    expires_at: datetime

    @field_validator(
        "topology_fingerprint",
        "profile_contract_sha256",
        "qemu_binary_sha256",
        "tdvf_sha256",
        "image_sha256",
        "kernel_sha256",
        "initrd_sha256",
        "mode_cmdline_sha256",
        "release_target_sha256",
        "descriptor_closure_sha256",
    )
    @classmethod
    def _canonical_digest(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        if not _SHA256_RE.fullmatch(value):
            raise ValueError("GPU claim digest must be lowercase sha256")
        return value

    @field_validator("gpu_bdfs")
    @classmethod
    def _canonical_bdfs(cls, value: list[str]) -> list[str]:
        if value != sorted(set(value)) or any(
            not _BDF_RE.fullmatch(item) for item in value
        ):
            raise ValueError("GPU BDF claims must be sorted unique canonical BDFs")
        return value

    @field_validator("gpu_uuids")
    @classmethod
    def _canonical_uuids(cls, value: list[str]) -> list[str]:
        if value != sorted(set(value)) or any(
            not _GPU_UUID_RE.fullmatch(item) for item in value
        ):
            raise ValueError("GPU UUID claims must be sorted unique canonical UUIDs")
        return value

    @field_validator("gpu_identifiers")
    @classmethod
    def _canonical_identifiers(cls, value: list[str]) -> list[str]:
        if value != sorted(value) or any(
            not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", item) for item in value
        ):
            raise ValueError("GPU identifiers must be canonically ordered")
        return value

    @field_validator("gpu_attestation_certificate_sha256s")
    @classmethod
    def _canonical_certificates(cls, value: list[str]) -> list[str]:
        if value != sorted(set(value)) or any(
            not _SHA256_RE.fullmatch(item) for item in value
        ):
            raise ValueError(
                "GPU attestation certificate identities must be sorted unique sha256"
            )
        return value

    @field_validator("container_manifest_digest")
    @classmethod
    def _canonical_container_digest(cls, value: Optional[str]) -> Optional[str]:
        if value is not None and not _OCI_DIGEST_RE.fullmatch(value):
            raise ValueError("container manifest digest must be canonical")
        return value

    @field_validator("allowed_manifests", "allowed_blobs")
    @classmethod
    def _canonical_oci_digests(cls, value: list[str]) -> list[str]:
        if value != sorted(set(value)) or any(
            not _OCI_DIGEST_RE.fullmatch(item) for item in value
        ):
            raise ValueError(
                "OCI descriptor digests must be sorted unique canonical sha256 values"
            )
        return value

    @field_validator("allowed_manifest_tags")
    @classmethod
    def _canonical_manifest_tags(cls, value: list[str]) -> list[str]:
        if value != sorted(set(value)) or any(
            not _OCI_SIGNATURE_TAG_RE.fullmatch(item) for item in value
        ):
            raise ValueError(
                "OCI manifest tags must be sorted unique canonical cosign tags"
            )
        return value

    @field_validator("manifest_tag_digests")
    @classmethod
    def _canonical_manifest_tag_digests(cls, value: dict[str, str]) -> dict[str, str]:
        if any(
            not _OCI_SIGNATURE_TAG_RE.fullmatch(tag)
            or not _OCI_DIGEST_RE.fullmatch(digest)
            for tag, digest in value.items()
        ):
            raise ValueError("OCI manifest tag digest map is not canonical")
        return value

    @field_validator("launch_nonce")
    @classmethod
    def _canonical_nonce(cls, value: str) -> str:
        try:
            raw = base64.b64decode(value, validate=True)
        except (TypeError, ValueError) as exc:
            raise ValueError("GPU launch nonce must be canonical base64") from exc
        if len(raw) != 32 or base64.b64encode(raw).decode("ascii") != value:
            raise ValueError("GPU launch nonce must encode exactly 32 bytes")
        return value

    @model_validator(mode="after")
    def _exact_shape(self) -> "GpuLaunchReservationClaimsV1":
        if not (
            len(self.gpu_bdfs)
            == len(self.gpu_uuids)
            == len(self.gpu_identifiers)
            == len(self.gpu_attestation_certificate_sha256s)
        ):
            raise ValueError("GPU identity arrays must have equal lengths")
        if self.management_mode == "platform":
            if (
                self.miner_hourly_cost is not None
                or self.legacy_vm_name is not None
                or self.legacy_migration_id is not None
                or not self.chute_id
                or not self.container_repository
                or not self.container_manifest_digest
                or not self.descriptor_closure_sha256
                or not self.allowed_manifests
                or not self.allowed_blobs
                or not self.allowed_manifest_tags
                or set(self.manifest_tag_digests) != set(self.allowed_manifest_tags)
                or any(
                    digest not in self.allowed_manifests
                    for digest in self.manifest_tag_digests.values()
                )
            ):
                raise ValueError("platform claims require exact workload identity")
            closure = {
                "schema": "chutes.oci-descriptor-closure",
                "version": 1,
                "root_manifest": self.container_manifest_digest,
                "manifests": self.allowed_manifests,
                "blobs": self.allowed_blobs,
                "manifest_tags": self.allowed_manifest_tags,
                "manifest_tag_digests": self.manifest_tag_digests,
            }
            if (
                self.container_manifest_digest not in self.allowed_manifests
                or _canonical_sha256(closure) != self.descriptor_closure_sha256
            ):
                raise ValueError(
                    "platform claim OCI descriptor closure digest is invalid"
                )
        elif self.miner_hourly_cost is None or any(
            value not in (None, [], {})
            for value in (
                self.chute_id,
                self.job_id,
                self.container_repository,
                self.container_manifest_digest,
                self.descriptor_closure_sha256,
                self.allowed_manifests,
                self.allowed_blobs,
                self.allowed_manifest_tags,
                self.manifest_tag_digests,
            )
        ):
            raise ValueError(
                "miner claims require positive cost and cannot contain platform workload fields"
            )
        if (self.legacy_vm_name is None) != (self.legacy_migration_id is None):
            raise ValueError("legacy_vm_name and legacy_migration_id must be paired")
        if self.expires_at <= self.issued_at:
            raise ValueError("GPU claim expiry must follow issuance")
        return self


GPU_CLAIM_MODEL_FIELDS = frozenset(
    field.alias or name
    for name, field in GpuLaunchReservationClaimsV1.model_fields.items()
)


def parse_exact_gpu_claims(value: Any) -> GpuLaunchReservationClaimsV1:
    if not isinstance(value, dict):
        raise ValueError("GPU claims must be an object")
    claims = GpuLaunchReservationClaimsV1.model_validate(value)
    canonical = claims.model_dump(
        mode="json",
        exclude_none=True,
        by_alias=True,
    )
    if set(value) != set(canonical):
        raise ValueError("GPU claim field set is not canonical")
    return claims


def canonical_gpu_claim_bytes(claims: GpuLaunchReservationClaimsV1) -> bytes:
    return json.dumps(
        claims.model_dump(mode="json", exclude_none=True, by_alias=True),
        ensure_ascii=True,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("ascii")


class GpuSignedLaunchClaimsEnvelopeV1(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_: Literal["chutes.gpu-signed-launch-claims"] = Field(alias="schema")
    version: Literal[1]
    algorithm: Literal["ES256"]
    key_id: str
    key_epoch: int = Field(..., ge=1)
    claims: GpuLaunchReservationClaimsV1
    claims_sha256: str
    signature: str

    @field_validator("key_id", "claims_sha256")
    @classmethod
    def _canonical_digest(cls, value: str) -> str:
        if not _SHA256_RE.fullmatch(value):
            raise ValueError("signed GPU claim identity must be lowercase sha256")
        return value

    @field_validator("signature")
    @classmethod
    def _canonical_signature(cls, value: str) -> str:
        try:
            raw = base64.b64decode(value, validate=True)
        except (TypeError, ValueError) as exc:
            raise ValueError("GPU claim signature must be canonical base64") from exc
        if not 64 <= len(raw) <= 80 or base64.b64encode(raw).decode("ascii") != value:
            raise ValueError("GPU claim signature must be canonical DER ECDSA")
        return value

    @model_validator(mode="after")
    def _matches_claims(self) -> "GpuSignedLaunchClaimsEnvelopeV1":
        if (
            hashlib.sha256(canonical_gpu_claim_bytes(self.claims)).hexdigest()
            != self.claims_sha256
        ):
            raise ValueError("signed GPU claim digest differs from canonical claims")
        return self


GPU_SIGNED_ENVELOPE_FIELDS = frozenset(
    field.alias or name
    for name, field in GpuSignedLaunchClaimsEnvelopeV1.model_fields.items()
)


def parse_exact_signed_gpu_claims(value: Any) -> GpuSignedLaunchClaimsEnvelopeV1:
    if not isinstance(value, dict):
        raise ValueError("signed GPU claims must be an object")
    envelope = GpuSignedLaunchClaimsEnvelopeV1.model_validate(value)
    canonical = envelope.model_dump(
        mode="json",
        exclude_none=True,
        by_alias=True,
    )
    if set(value) != set(canonical):
        raise ValueError("signed GPU claim envelope field set is not canonical")
    return envelope
