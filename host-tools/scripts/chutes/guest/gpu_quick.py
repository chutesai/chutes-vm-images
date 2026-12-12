"""Verify GPU launch artifacts against the digests in their signed canonical GPU provenance.

Accepts only the schema-3 provenance of the 1.11.0 TDX GPU image. ``--management-mode``
(``platform`` or ``miner``) selects the kernel command line digest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT_KEYS = {
    "schema_version",
    "compute_type",
    "role",
    "tee_type",
    "provider",
    "version",
    "image",
    "build_flags",
    "source_manifest_sha256",
    "build_inputs_sha256",
    "launch_public_key_id",
    "launch_public_key_epoch",
    "supported_management_modes",
    "profile_contract",
    "profile_contract_sha256",
    "artifacts",
    "launch_environments",
    "measurements",
    "hardware_evidence",
}


def _canonical_bytes(value: dict) -> bytes:
    return (
        json.dumps(
            value,
            ensure_ascii=True,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("ascii")
        + b"\n"
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(args: argparse.Namespace) -> None:
    payload = args.provenance.read_bytes()
    document = json.loads(payload.decode("ascii"))
    if (
        payload != _canonical_bytes(document)
        or set(document) != ROOT_KEYS
        or document["schema_version"] != 3
        or document["compute_type"] != "gpu"
        or document["role"] != "gpu"
        or document["tee_type"] != "tdx"
        or document["provider"] != "bare-metal"
        or document["version"] != "1.11.0"
        or document["supported_management_modes"] != ["platform", "miner"]
        or document["build_flags"]
        != {
            "debug_build": False,
            "debug_logging": False,
        }
        or not isinstance(document["launch_public_key_epoch"], int)
        or isinstance(document["launch_public_key_epoch"], bool)
        or document["launch_public_key_epoch"] < 1
    ):
        raise ValueError("signed GPU provenance identity is invalid")
    for field in (
        "source_manifest_sha256",
        "build_inputs_sha256",
        "launch_public_key_id",
    ):
        value = document[field]
        if (
            not isinstance(value, str)
            or len(value) != 64
            or any(character not in "0123456789abcdef" for character in value)
        ):
            raise ValueError(f"signed GPU provenance {field} is invalid")
    environments = [
        item
        for item in document["launch_environments"]
        if item.get("profile_id") == args.profile
    ]
    if len(environments) != 1:
        raise ValueError("signed GPU provenance does not contain the exact profile")
    environment = environments[0]
    artifacts = document["artifacts"]
    measurements = [
        item
        for item in document["measurements"]
        if item.get("profile_id") == args.profile
        and item.get("management_mode") == args.management_mode
    ]
    if (
        len(measurements) != 1
        or artifacts.get("boot_mode") != "direct"
        or artifacts.get("root_mode") != "dm-verity"
        or artifacts.get("image_sha256") != document["image"]["sha256"]
        or len(document["hardware_evidence"]) != len(document["measurements"])
    ):
        raise ValueError("signed GPU provenance launch matrix is incomplete")
    expected = {
        args.image: document["image"]["sha256"],
        args.qemu: environment["qemu_binary_sha256"],
        args.tdvf: environment["firmware_sha256"],
        args.kernel: artifacts["kernel_sha256"],
        args.initrd: artifacts["initrd_sha256"],
        args.cmdline: artifacts["cmdline_sha256"][args.management_mode],
    }
    for path, digest in expected.items():
        if _sha256(path) != digest:
            raise ValueError(f"{path} differs from signed GPU provenance")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provenance", required=True, type=Path)
    parser.add_argument("--profile", required=True)
    parser.add_argument(
        "--management-mode",
        required=True,
        choices=("platform", "miner"),
    )
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--qemu", required=True, type=Path)
    parser.add_argument("--tdvf", required=True, type=Path)
    parser.add_argument("--kernel", required=True, type=Path)
    parser.add_argument("--initrd", required=True, type=Path)
    parser.add_argument("--cmdline", required=True, type=Path)
    verify(parser.parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
