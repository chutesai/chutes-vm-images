#!/usr/bin/env python3
"""Generate canonical GPU source/build-input/key identity inside the pipeline."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec

SCRIPT_DIRECTORY = Path(__file__).resolve().parent
if str(SCRIPT_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIRECTORY))

from git_source_index import (  # noqa: E402
    canonical_explicit_path,
    capture_generated_artifacts,
    merge_source_files,
    parse_generated_artifact,
    read_explicit_artifact,
    tracked_source_files,
)

BUILD_INPUTS_MANIFEST_PATH = "generated/gpu-build-inputs.json"
# X.Y.Z, or X.Y.Z+<release label>.
SOURCE_IDENTITY_RE = re.compile(
    r"^[0-9]+\.[0-9]+\.[0-9]+(?:\+[0-9A-Za-z]+(?:[.-][0-9A-Za-z]+)*)?$"
)


def canonical_bytes(value: dict) -> bytes:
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


def generate(
    root: Path,
    build_inputs_path: Path,
    public_key_path: Path,
    key_epoch: int,
    generated_artifacts: list[tuple[str, Path]] | None = None,
) -> dict:
    artifact_specs = generated_artifacts or []
    build_input_specs = [
        source_path
        for manifest_path, source_path in artifact_specs
        if manifest_path == BUILD_INPUTS_MANIFEST_PATH
    ]
    if len(build_input_specs) != 1 or canonical_explicit_path(
        build_input_specs[0]
    ) != canonical_explicit_path(build_inputs_path):
        raise ValueError(
            "GPU build-input manifest must be explicitly allowlisted at "
            f"{BUILD_INPUTS_MANIFEST_PATH}"
        )
    captured_generated = capture_generated_artifacts(artifact_specs)
    build_inputs_payload = next(
        item.payload
        for item in captured_generated
        if item.path == BUILD_INPUTS_MANIFEST_PATH
    )
    build_inputs = json.loads(build_inputs_payload.decode("ascii"))
    if (
        not isinstance(build_inputs, dict)
        or set(build_inputs)
        != {"schema", "version", "source_identity", "apt_snapshot", "inputs"}
        or build_inputs["schema"] != "chutes.gpu-build-inputs"
        or build_inputs["version"] != 1
        or not isinstance(build_inputs["source_identity"], str)
        or not SOURCE_IDENTITY_RE.fullmatch(build_inputs["source_identity"])
        or not isinstance(build_inputs["inputs"], list)
    ):
        raise ValueError("GPU build-input manifest is not canonical")
    if build_inputs_payload != canonical_bytes(build_inputs):
        raise ValueError("GPU build-input manifest bytes are not canonical")
    names = []
    for item in build_inputs["inputs"]:
        if (
            not isinstance(item, dict)
            or set(item) != {"name", "url", "sha256"}
            or not isinstance(item["name"], str)
            or not isinstance(item["url"], str)
            or not isinstance(item["sha256"], str)
            or len(item["sha256"]) != 64
        ):
            raise ValueError("GPU build input is malformed")
        names.append(item["name"])
    if names != sorted(set(names)):
        raise ValueError("GPU build inputs must be sorted unique by name")

    public_key = serialization.load_pem_public_key(
        read_explicit_artifact(public_key_path, "GPU launch public key")
    )
    if not isinstance(public_key, ec.EllipticCurvePublicKey) or not isinstance(
        public_key.curve, ec.SECP256R1
    ):
        raise ValueError("GPU launch public key must be P-256")
    public_der = public_key.public_bytes(
        serialization.Encoding.DER,
        serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    if not isinstance(key_epoch, int) or isinstance(key_epoch, bool) or key_epoch < 1:
        raise ValueError("GPU launch key epoch must be positive")

    selected = merge_source_files(
        tracked_source_files(root, require_repository_root=True),
        captured_generated,
    )
    files = []
    for item in selected:
        payload = item.verified_payload()
        files.append(
            {
                "path": item.path,
                "sha256": hashlib.sha256(payload).hexdigest(),
                "size": len(payload),
                "mode": item.mode,
            }
        )
    return {
        "schema": "chutes.gpu-source-manifest",
        "version": 1,
        "source_identity": build_inputs["source_identity"],
        "build_inputs_sha256": hashlib.sha256(build_inputs_payload).hexdigest(),
        "launch_public_key_id": hashlib.sha256(public_der).hexdigest(),
        "launch_public_key_epoch": key_epoch,
        "files": files,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--build-inputs", required=True, type=Path)
    parser.add_argument("--launch-public-key", required=True, type=Path)
    parser.add_argument("--launch-key-epoch", required=True, type=int)
    parser.add_argument(
        "--generated-artifact",
        action="append",
        default=[],
        metavar="MANIFEST_PATH=SOURCE_PATH",
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        generated_artifacts = [
            parse_generated_artifact(value) for value in args.generated_artifact
        ]
    except ValueError as exc:
        parser.error(str(exc))
    document = generate(
        args.root.resolve(),
        args.build_inputs,
        args.launch_public_key,
        args.launch_key_epoch,
        generated_artifacts,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(f".{args.output.name}.{os.getpid()}")
    temporary.write_bytes(canonical_bytes(document))
    os.replace(temporary, args.output)
    print(hashlib.sha256(canonical_bytes(document)).hexdigest())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
