"""Bounded private-mount wire contracts. The validator carries identities, never private keys or paths within files."""

from __future__ import annotations

import re
from typing import Literal
from uuid import UUID
from pydantic import BaseModel, ConfigDict, Field, field_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class MountDeclarationV1(StrictModel):
    name: str = Field(min_length=1, max_length=32, pattern=r"^[a-z0-9][a-z0-9-]*$")
    volume_id: str
    custody_policy_id: str = Field(pattern=r"^[a-f0-9]{64}$")
    path: str = Field(min_length=2, max_length=768)
    mode: Literal["rw", "ro"] = "rw"
    required: bool = True

    @field_validator("volume_id")
    @classmethod
    def canonical_uuid(cls, value):
        if str(UUID(value)) != value:
            raise ValueError("volume_id must be a canonical UUID")
        return value

    @field_validator("path")
    @classmethod
    def mount_path(cls, value):
        if (
            not value.startswith("/")
            or value.endswith("/")
            or "\x00" in value
            or ":" in value
        ):
            raise ValueError("mount path must be a canonical absolute directory")
        parts = value[1:].split("/")
        if any(
            part in ("", ".", "..") or not re.fullmatch(r"[a-zA-Z0-9._-]+", part)
            for part in parts
        ):
            raise ValueError("mount path contains an unsafe component")
        if parts[0] in {
            "cache",
            "run",
            "proc",
            "sys",
            "dev",
            "etc",
            "bin",
            "sbin",
            "lib",
            "lib64",
            "usr",
            "boot",
            "root",
            "tmp",
            "var",
        }:
            raise ValueError("mount path overlaps a managed system directory")
        return value


def validate_mounts(values):
    if not isinstance(values, list) or len(values) > 16:
        raise ValueError("at most 16 mounts are supported")
    mounts = [
        item
        if isinstance(item, MountDeclarationV1)
        else MountDeclarationV1.model_validate(item)
        for item in values
    ]
    if len({item.name for item in mounts}) != len(mounts):
        raise ValueError("mount names must be unique")
    paths = sorted(item.path for item in mounts)
    if any(a == b or b.startswith(a + "/") for a, b in zip(paths, paths[1:])):
        raise ValueError("mount paths must not duplicate or overlap")
    return mounts


class MountPolicyV1(StrictModel):
    allowed_chute_ids: list[str] = Field(default_factory=list, max_length=128)
    allowed_job_ids: list[str] = Field(default_factory=list, max_length=128)
    allow_customer_client: bool = False
    allow_read_only: bool = True
    required_replicas: int = Field(default=2, ge=2, le=10)


class MountSessionV1(StrictModel):
    mount_session_id: str
    filesystem_id: str
    volume_id: str
    custody_policy_id: str = Field(pattern=r"^[a-f0-9]{64}$")
    name: str
    path: str
    mode: Literal["rw", "ro"]
    content_key_epoch: int = Field(ge=1)
    writer_generation: int = Field(ge=1)
    metadata_endpoint: str
    metadata_cert_pubkey_hash: str = Field(pattern=r"^[a-f0-9]{64}$")
    metadata_cert_pem: str = Field(min_length=1, max_length=16384)
    session_token: str = Field(min_length=32, max_length=256)
    access_expires_at: str
    refresh_token: str = Field(min_length=32, max_length=256)
    refresh_expires_at: str
    key_release: dict


class MetadataGatewayMetricsV1(StrictModel):
    """Fixed, aggregate counters from the metadata guest's gateway (``chutefs-meta-gateway``); never arbitrary labels."""
    requests: int = Field(ge=0, le=2**64 - 1)
    uncertain: int = Field(ge=0, le=2**64 - 1)
    rejected: int = Field(ge=0, le=2**64 - 1)
    unknown_after_recovery: int = Field(ge=0, le=2**64 - 1)
    replayed: int = Field(ge=0, le=2**64 - 1)
    maintenance_failures: int = Field(ge=0, le=2**64 - 1)
    fenced: int = Field(ge=0, le=1)
    active_requests: int = Field(ge=0, le=64)


class MetadataHeartbeatV1(StrictModel):
    filesystem_id: str
    writer_generation: int = Field(ge=1)
    acked_lsn: int = Field(ge=0)
    head_seq: int = Field(ge=0)
    head_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    revocation_cursor: int = Field(default=0, ge=0)
    flush_lsn: int = Field(default=0, ge=0)
    gateway_metrics: MetadataGatewayMetricsV1 | None = None


class FilesystemProvisionRequest(StrictModel):
    policy: MountPolicyV1


class MountRefreshRequest(StrictModel):
    refresh_token: str = Field(min_length=32, max_length=256)


class MetadataRpcRequestV1(StrictModel):
    request_id: str
    mount_session_id: str
    writer_generation: int = Field(ge=1)
    op: str = Field(min_length=1, max_length=64)
    args: dict
    client_observed_lsn: int = Field(ge=0)

    @field_validator("request_id", "mount_session_id")
    @classmethod
    def canonical_ids(cls, value):
        if str(UUID(value)) != value:
            raise ValueError("RPC identity must be a canonical UUID")
        return value


def source_mount_manifest(source: str, *, method: str | None = None):
    """Read an explicit owner source manifest without executing customer imports.

    CHUTES_PRIVATE_MOUNTS is a literal {"chute": [...], "jobs": {method: [...]}}.
    It is covered by the source digest approved by custody policy selectors.
    """
    import ast

    if not isinstance(source, str) or len(source.encode()) > 150000:
        raise ValueError("private mount source exceeds its bound")
    tree = ast.parse(source)
    assignments = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "CHUTES_PRIVATE_MOUNTS"
            for target in node.targets
        ):
            assignments.append(node.value)
        elif (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "CHUTES_PRIVATE_MOUNTS"
        ):
            assignments.append(node.value)
    if len(assignments) != 1:
        raise ValueError(
            "private mounts require one literal CHUTES_PRIVATE_MOUNTS source manifest"
        )
    document = ast.literal_eval(assignments[0])
    if (
        not isinstance(document, dict)
        or set(document) != {"chute", "jobs"}
        or not isinstance(document["jobs"], dict)
        or len(document["jobs"]) > 64
    ):
        raise ValueError("private mount source manifest has an invalid schema")
    chute = validate_mounts(document["chute"])
    jobs = {name: validate_mounts(values) for name, values in document["jobs"].items()}
    if any(not isinstance(name, str) or len(name) > 128 for name in jobs):
        raise ValueError("private mount source has an invalid method name")
    return [
        mount.model_dump() for mount in (jobs.get(method, chute) if method else chute)
    ]


def read_key_epochs(session):
    epochs = session.key_release.get("read_key_epochs")
    if (
        not isinstance(epochs, list)
        or not 1 <= len(epochs) <= 64
        or any(type(value) is not int or not 0 < value < 2**32 for value in epochs)
        or epochs != sorted(set(epochs))
        or session.content_key_epoch not in epochs
    ):
        raise ValueError(
            "Mount content-key epochs are missing, unbounded or inconsistent"
        )
    return epochs
