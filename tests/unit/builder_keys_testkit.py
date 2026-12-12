"""Shared helpers: real cosign builder keys and the builder-key registry.

Every reproduction verifier requires both builder records to verify under two distinct keys of a
``chutes.release-builder-keys.v1`` registry, neither of them the comparison key. These helpers
generate real cosign key pairs (``COSIGN_TEST_BINARY``, else ``cosign`` on ``PATH``; a missing
cosign fails the test, it never skips), sign canonical record bytes and write registries.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "guest-tools/scripts"))
import reproduction_contract as contract  # noqa: E402


def cosign_binary() -> str:
    binary = os.environ.get("COSIGN_TEST_BINARY") or shutil.which("cosign")
    assert (
        binary
    ), "cosign is mandatory for the builder-key tests; install it or set COSIGN_TEST_BINARY"
    return binary


def cosign_environment() -> dict[str, str]:
    """The environment the tools run cosign in: the test binary first on PATH, no password."""

    directory = str(Path(cosign_binary()).resolve().parent)
    return {
        **os.environ,
        "COSIGN_PASSWORD": "",
        "PATH": f"{directory}{os.pathsep}{os.environ.get('PATH', '')}",
        "PYTHONDONTWRITEBYTECODE": "1",
    }


class CosignKey:
    """One cosign key pair (P-256) with its SPKI digest."""

    def __init__(self, directory: Path, name: str):
        directory.mkdir(parents=True, exist_ok=True)
        prefix = directory / name
        subprocess.run(
            [cosign_binary(), "generate-key-pair", "--output-key-prefix", str(prefix)],
            env=cosign_environment(),
            check=True,
            capture_output=True,
        )
        self.name = name
        self.private = Path(f"{prefix}.key")
        self.public = Path(f"{prefix}.pub")
        self.pem = self.public.read_text(encoding="ascii")
        self.spki_sha256 = contract.p256_spki_sha256(self.pem)

    def sign(self, payload: bytes, scratch: Path) -> str:
        scratch.mkdir(parents=True, exist_ok=True)
        blob = scratch / f"{self.name}.blob"
        signature = scratch / f"{self.name}.sig"
        blob.write_bytes(payload)
        signature.unlink(missing_ok=True)
        subprocess.run(
            [
                cosign_binary(),
                "sign-blob",
                "--yes",
                "--tlog-upload=false",
                "--key",
                str(self.private),
                "--output-signature",
                str(signature),
                str(blob),
            ],
            env=cosign_environment(),
            check=True,
            capture_output=True,
        )
        return signature.read_text(encoding="ascii").strip()

    def sign_record(self, record: dict, scratch: Path) -> str:
        return self.sign(contract.canonical_bytes(record), scratch)


def registry_document(entries: list[tuple[str, CosignKey | str]]) -> dict:
    return {
        "schema": "chutes.release-builder-keys.v1",
        "version": 1,
        "builders": [
            {
                "builder_id": builder_id,
                "public_key_pem": key if isinstance(key, str) else key.pem,
            }
            for builder_id, key in entries
        ],
    }


def write_registry(path: Path, entries: list[tuple[str, CosignKey | str]]) -> Path:
    path.write_bytes(contract.canonical_bytes(registry_document(entries)))
    return path


def p256_public_pem(seed: int) -> tuple[str, str]:
    """A deterministic P-256 public key PEM and its SPKI digest (no cosign: for wiring tests
    whose cosign is a recording stand-in)."""

    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ec

    pem = (
        ec.derive_private_key(seed, ec.SECP256R1())
        .public_key()
        .public_bytes(
            serialization.Encoding.PEM,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        .decode("ascii")
    )
    return pem, contract.p256_spki_sha256(pem)


def json_dumps(value: dict) -> str:
    return json.dumps(value, sort_keys=True)
