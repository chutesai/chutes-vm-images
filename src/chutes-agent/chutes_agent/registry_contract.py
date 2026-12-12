"""Exact validator registry-session response contract."""

import hashlib
import json
import re


def validate_registry_session_response(
    payload: object,
    *,
    repository: str,
    manifest_digest: str,
) -> str:
    required = {
        "schema",
        "version",
        "token",
        "expires_at",
        "launch_config_id",
        "repository",
        "manifest_digest",
        "descriptor_closure_sha256",
        "allowed_manifests",
        "allowed_blobs",
        "allowed_manifest_tags",
        "manifest_tag_digests",
    }
    if (
        not isinstance(payload, dict)
        or set(payload) != required
        or payload.get("schema") != "chutes.registry-session-result"
        or payload.get("version") != 1
        or not isinstance(payload.get("token"), str)
        or not payload["token"]
        or payload.get("repository") != repository
        or payload.get("manifest_digest") != manifest_digest
    ):
        raise RuntimeError("validator returned an invalid registry session")
    manifests = payload["allowed_manifests"]
    blobs = payload["allowed_blobs"]
    tags = payload["allowed_manifest_tags"]
    tag_digests = payload["manifest_tag_digests"]
    if (
        not isinstance(manifests, list)
        or not isinstance(blobs, list)
        or not isinstance(tags, list)
        or not isinstance(tag_digests, dict)
        or not 1 <= len(manifests) <= 128
        or len(blobs) > 2048
        or len(tags) > 32
        or manifests != sorted(set(manifests))
        or blobs != sorted(set(blobs))
        or tags != sorted(set(tags))
        or set(tag_digests) != set(tags)
        or manifest_digest not in manifests
        or any(value not in manifests for value in tag_digests.values())
        or any(not re.fullmatch(r"sha256:[0-9a-f]{64}", value) for value in manifests)
        or any(not re.fullmatch(r"sha256:[0-9a-f]{64}", value) for value in blobs)
        or any(not re.fullmatch(r"sha256-[0-9a-f]{64}\.sig", value) for value in tags)
    ):
        raise RuntimeError("validator returned a non-canonical registry closure")
    closure = {
        "schema": "chutes.oci-descriptor-closure",
        "version": 1,
        "root_manifest": manifest_digest,
        "manifests": manifests,
        "blobs": blobs,
        "manifest_tags": tags,
        "manifest_tag_digests": tag_digests,
    }
    closure_sha256 = hashlib.sha256(
        json.dumps(
            closure,
            ensure_ascii=True,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("ascii")
    ).hexdigest()
    if payload.get("descriptor_closure_sha256") != closure_sha256:
        raise RuntimeError(
            "validator registry closure digest does not match its response"
        )
    return payload["token"]
