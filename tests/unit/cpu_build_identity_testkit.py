"""Shared helpers for in-test CPU provenance.

``write_cpu_build_identity`` writes the build identity (``<base>.build-identity.json``) and the
sealed-root manifest beside a test image, so an in-test CPU document is produced the way a real
build produces it; the anchors are synthetic (a fixed P-256 launch key, labelled bytes).
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec

_LAUNCH_KEY = ec.derive_private_key(0x7416_0010, ec.SECP256R1())
LAUNCH_PUBLIC_KEY_PEM = _LAUNCH_KEY.public_key().public_bytes(
    serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
)
LAUNCH_PUBLIC_KEY_ID = hashlib.sha256(
    _LAUNCH_KEY.public_key().public_bytes(
        serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo
    )
).hexdigest()
VALIDATOR_CA_PEM = b"synthetic validator CA bundle (test only)\n"
COSIGN_PUBLIC_KEY_PEM = b"synthetic cosign public key (test only)\n"
MANAGED_CONTROL_URL = "https://cvm.chutes.test"
# The committed inventories' production identity (inventory.cpu.yml).
PRODUCTION_IDENTITY = {
    "validator": "5Dt7HZ7Zpw4DppPxFM7Ke3Cm7sDAWhsZXmM5ZAmE7dSVJbcQ",
    "validator_socket_url": "wss://ws.chutes.ai",
    "validator_registry": "registry.chutes.ai",
}
ANCHOR_ROOT_FILES = {
    "launch": "etc/chutes-agent/validator-launch.pub",
    "ca": "etc/chutes-agent/validator-ca.crt",
    "cosign": "etc/chutes-agent/cosign.pub",
    "origin": "etc/chutes-agent/managed-control-url",
}


def canonical_bytes(document: dict[str, Any]) -> bytes:
    return (
        json.dumps(
            document,
            ensure_ascii=True,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("ascii")
        + b"\n"
    )


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def cpu_build_identity(
    *,
    tree_clean: bool = True,
    dev_identity: bool = False,
    validator_ca: bool = True,
    commit: str = "a" * 40,
    managed_control_url: str = MANAGED_CONTROL_URL,
    launch_public_key_id: str = LAUNCH_PUBLIC_KEY_ID,
) -> dict[str, Any]:
    """A ``chutes.cpu-build-identity`` v1 document over the synthetic anchors."""

    return {
        "schema": "chutes.cpu-build-identity",
        "version": 1,
        "source": {"repository": "sek8s", "commit": commit, "tree_clean": tree_clean},
        "build_inputs_sha256": _sha256(b"synthetic CPU build-input lock"),
        "trust_anchors": {
            "launch_public_key_id": launch_public_key_id,
            "launch_public_key_sha256": _sha256(LAUNCH_PUBLIC_KEY_PEM),
            "validator_ca_sha256": _sha256(VALIDATOR_CA_PEM) if validator_ca else None,
            "cosign_public_key_sha256": _sha256(COSIGN_PUBLIC_KEY_PEM),
            "managed_control_url": managed_control_url,
            "validator_ss58": PRODUCTION_IDENTITY["validator"],
            "validator_socket_url": PRODUCTION_IDENTITY["validator_socket_url"],
            "validator_registry": PRODUCTION_IDENTITY["validator_registry"],
        },
        "dev_identity": dev_identity,
    }


def anchor_root_files(identity: dict[str, Any]) -> dict[str, bytes]:
    """The sealed-root files the chutes-agent role bakes for ``identity``'s anchors."""

    anchors = identity["trust_anchors"]
    files = {
        ANCHOR_ROOT_FILES["launch"]: LAUNCH_PUBLIC_KEY_PEM,
        ANCHOR_ROOT_FILES["cosign"]: COSIGN_PUBLIC_KEY_PEM,
        ANCHOR_ROOT_FILES["origin"]: (anchors["managed_control_url"] + "\n").encode(),
    }
    if anchors["validator_ca_sha256"] is not None:
        files[ANCHOR_ROOT_FILES["ca"]] = VALIDATOR_CA_PEM
    return files


def write_rootfs_manifest(image: Path, files: dict[str, bytes]) -> Path:
    """A canonical ``chutes.rootfs-manifest.v1`` beside ``image`` listing ``files``; entries of an
    existing manifest there are kept (a replaced path takes the new bytes)."""

    path = Path(f"{image.with_suffix('')}.rootfs-manifest.json")
    entries = {
        ".": {
            "path": ".",
            "type": "directory",
            "mode": 0o755,
            "uid": 0,
            "gid": 0,
            "mtime": 0,
            "atime": 0,
            "ctime": 0,
            "xattrs": {},
        }
    }
    if path.exists():
        for entry in json.loads(path.read_bytes())["entries"]:
            entries[entry["path"]] = entry
    for relative, payload in files.items():
        entries[relative] = {
            "path": relative,
            "type": "file",
            "sha256": _sha256(payload),
            "size": len(payload),
            "mode": 0o644,
            "uid": 0,
            "gid": 0,
            "mtime": 0,
            "atime": 0,
            "ctime": 0,
            "xattrs": {},
        }
    manifest = {
        "schema": "chutes.rootfs-manifest.v1",
        "version": 1,
        "reconstructor_version": "1",
        "epoch": 0,
        "excluded_contents": [],
        "entries": [entries[key] for key in sorted(entries)],
    }
    path.write_bytes(canonical_bytes(manifest))
    return path


def write_cpu_build_identity(
    image: Path, *, sealed_root: bool = True, **identity_overrides: Any
) -> dict[str, Any]:
    """Write ``<base>.build-identity.json`` (and, with ``sealed_root``, the anchor files into
    ``<base>.rootfs-manifest.json``) beside ``image``; returns the identity."""

    identity = cpu_build_identity(**identity_overrides)
    Path(f"{image.with_suffix('')}.build-identity.json").write_bytes(
        canonical_bytes(identity)
    )
    if sealed_root:
        write_rootfs_manifest(image, anchor_root_files(identity))
    return copy.deepcopy(identity)


def with_cpu_build_identity(
    document: dict[str, Any], **identity_overrides: Any
) -> dict:
    """Add ``build_identity`` and the top-level ``launch_public_key_id`` to an in-memory CPU
    provenance document (for tests that never run the producer)."""

    identity = cpu_build_identity(**identity_overrides)
    document["build_identity"] = identity
    document["launch_public_key_id"] = identity["trust_anchors"]["launch_public_key_id"]
    return document
