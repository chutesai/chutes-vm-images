#!/usr/bin/env python3
"""Verify signed SNP provenance and render its exact validator pin matrix."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import subprocess  # nosec B404 - fixed argv invokes the operator-selected cosign binary.
import sys
from pathlib import Path
from typing import Any

CHUTES_ATTEST_SRC = Path(__file__).resolve().parents[2] / "src" / "chutes-attest"
if str(CHUTES_ATTEST_SRC) not in sys.path:
    sys.path.insert(0, str(CHUTES_ATTEST_SRC))

from chutes_attest.snp_policy import tcb_components  # noqa: E402

HEX96_RE = re.compile(r"^[0-9A-F]{96}$")
# Every TCB component a pin of some model may carry (Turin adds fmc).
MIN_TCB_COMPONENTS = frozenset(tcb_components("Genoa")) | frozenset(
    tcb_components("Turin")
)
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def canonical_bytes(document: dict[str, Any]) -> bytes:
    return (
        json.dumps(
            document,
            allow_nan=False,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("ascii")
        + b"\n"
    )


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate provenance key: {key}")
        result[key] = value
    return result


def load_provenance(path: Path) -> tuple[dict[str, Any], bytes]:
    payload = path.read_bytes()
    try:
        document = json.loads(
            payload.decode("ascii"), object_pairs_hook=_reject_duplicate_keys
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{path}: invalid canonical provenance JSON") from exc
    if not isinstance(document, dict) or document.get("schema_version") not in (1, 2):
        raise ValueError(f"{path}: unsupported or missing schema_version")
    if canonical_bytes(document) != payload:
        raise ValueError(f"{path}: provenance is not canonical JSON")
    # Both schemas go through the image producer's complete loader; the bare-metal SNP checks below
    # are this tool's own.
    helper = Path(__file__).with_name("guest-image-provenance.py")
    spec = importlib.util.spec_from_file_location("_snp_pin_provenance", helper)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load provenance helper {helper}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.load_cpu_provenance(path)
    if (
        document.get("tee_type") != "sev-snp"
        or document.get("provider") != "bare-metal"
    ):
        raise ValueError(f"{path}: expected bare-metal sev-snp provenance")
    if document.get("role") not in ("chute", "storage"):
        raise ValueError(f"{path}: invalid role")
    if document.get("gpu_count") != 0 or document.get("expected_gpus") != []:
        raise ValueError(f"{path}: provenance is not CPU-only")

    flags = document.get("build_flags")
    if (
        not isinstance(flags, dict)
        or set(flags) != {"debug_build", "debug_logging"}
        or not all(isinstance(value, bool) for value in flags.values())
        or (flags["debug_logging"] and not flags["debug_build"])
    ):
        raise ValueError(f"{path}: inconsistent or missing build_flags")

    image = document.get("image")
    if not isinstance(image, dict) or set(image) != {"filename", "sha256"}:
        raise ValueError(f"{path}: invalid image object")
    filename = image["filename"]
    digest = image["sha256"]
    if not isinstance(filename, str) or not filename.endswith(".qcow2"):
        raise ValueError(f"{path}: image.filename must name a qcow2")
    if not isinstance(digest, str) or not SHA256_RE.fullmatch(digest):
        raise ValueError(f"{path}: image.sha256 must be 64 lowercase hex characters")
    if filename.endswith("-debug.qcow2") != flags["debug_build"]:
        raise ValueError(f"{path}: image filename and debug posture disagree")

    version = document.get("version")
    required_sizes = document.get("required_vcpu_sizes")
    measurements = document.get("measurements")
    if not isinstance(version, str) or not version:
        raise ValueError(f"{path}: version must be a non-empty string")
    if (
        not isinstance(required_sizes, list)
        or required_sizes != sorted(set(required_sizes))
        or not required_sizes
    ):
        raise ValueError(f"{path}: invalid required_vcpu_sizes")
    if not isinstance(measurements, list) or not measurements:
        raise ValueError(f"{path}: measurements must be a non-empty list")

    prefix = "storage" if document["role"] == "storage" else "cpu"
    name_pattern = re.compile(
        rf"^{prefix}-baremetal-snp-[a-z0-9-]+-" rf"{re.escape(version)}-(\d+)vcpu$"
    )
    normalized_sizes = []
    names = []
    for entry in measurements:
        if not isinstance(entry, dict) or set(entry) != {"name", "vcpus", "values"}:
            raise ValueError(
                f"{path}: each measurement must contain name, vcpus, and values"
            )
        name = entry["name"]
        vcpus = entry["vcpus"]
        values = entry["values"]
        match = name_pattern.fullmatch(name) if isinstance(name, str) else None
        if (
            match is None
            or not isinstance(vcpus, int)
            or isinstance(vcpus, bool)
            or int(match.group(1)) != vcpus
            or not isinstance(values, dict)
            or set(values) != {"measurement"}
            or not isinstance(values["measurement"], str)
            or not HEX96_RE.fullmatch(values["measurement"])
        ):
            raise ValueError(f"{path}: malformed SNP measurement entry {entry!r}")
        normalized_sizes.append(vcpus)
        names.append(name)
    if normalized_sizes != required_sizes or len(set(names)) != len(names):
        raise ValueError(
            f"{path}: measurements do not exactly match the required vCPU matrix"
        )
    return document, payload


def verify_signature(
    provenance: Path,
    signature: Path,
    public_key: Path,
    *,
    cosign_binary: str,
) -> None:
    if not signature.is_file():
        raise ValueError(f"signature does not exist: {signature}")
    if not public_key.is_file():
        raise ValueError(f"trusted public key does not exist: {public_key}")
    process = subprocess.run(  # nosec B603 - no shell; every argument is a distinct argv field.
        [
            cosign_binary,
            "verify-blob",
            "--key",
            str(public_key),
            "--signature",
            str(signature),
            "--insecure-ignore-tlog",
            str(provenance),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if process.returncode != 0:
        detail = (process.stderr or process.stdout or "").strip()
        raise ValueError(f"cosign verify-blob rejected provenance: {detail[-1000:]}")


def parse_min_tcb(value: str) -> dict[str, int]:
    try:
        parsed = {
            key: int(level)
            for key, level in (part.split("=", 1) for part in value.split(","))
        }
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(
            "--min-tcb must be comma-separated key=integer pairs"
        ) from exc
    if not set(parsed) <= MIN_TCB_COMPONENTS or any(
        level < 0 or level > 255 for level in parsed.values()
    ):
        raise argparse.ArgumentTypeError(
            "--min-tcb must provide 0..255 values for exactly the pinned model's TCB "
            f"components (of {sorted(MIN_TCB_COMPONENTS)})"
        )
    return parsed


def model_min_tcb(processor_model: str, min_tcb: dict[str, int]) -> dict[str, int]:
    """``min_tcb`` in the model's component order; exactly its components (Turin: fmc too)."""
    components = tcb_components(processor_model)
    if set(min_tcb) != set(components):
        raise ValueError(
            f"--min-tcb must carry exactly {sorted(components)} for {processor_model}"
        )
    return {key: min_tcb[key] for key in components}


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provenance", required=True, type=Path)
    parser.add_argument("--signature", type=Path)
    parser.add_argument("--public-key", type=Path)
    parser.add_argument("--cosign-binary", default="cosign")
    parser.add_argument("--allow-unsigned-debug", action="store_true")
    parser.add_argument("--expected-vmpl", required=True, type=int)
    parser.add_argument("--policy", required=True)
    parser.add_argument("--min-tcb", required=True, type=parse_min_tcb)
    parser.add_argument("--description")
    args = parser.parse_args(argv[1:])

    provenance, payload = load_provenance(args.provenance)
    signed = args.signature is not None or args.public_key is not None
    if signed:
        if args.signature is None or args.public_key is None:
            raise ValueError("--signature and --public-key must be supplied together")
        verify_signature(
            args.provenance,
            args.signature,
            args.public_key,
            cosign_binary=args.cosign_binary,
        )
    elif not (
        args.allow_unsigned_debug and provenance["build_flags"]["debug_build"] is True
    ):
        raise ValueError(
            "signed provenance is required; only --allow-unsigned-debug may render a debug artifact"
        )
    if args.expected_vmpl not in range(4):
        raise ValueError("--expected-vmpl must be in 0..3")
    try:
        policy = int(args.policy, 0)
    except ValueError as exc:
        raise ValueError("--policy must be an integer or 0x-prefixed integer") from exc

    role = provenance["role"]
    version = provenance["version"]
    image_sha256 = provenance["image"]["sha256"]
    debug = provenance["build_flags"]["debug_build"]
    measurements = provenance["measurements"]
    names = [entry["name"] for entry in measurements]
    for entry in measurements:
        name = entry["name"]
        vcpus = entry["vcpus"]
        processor_match = re.fullmatch(
            rf"{'storage' if role == 'storage' else 'cpu'}-baremetal-snp-"
            rf"([a-z0-9-]+)-{re.escape(version)}-{vcpus}vcpu",
            name,
        )
        if processor_match is None:
            raise ValueError(f"cannot derive processor model from {name!r}")
        processor_model = processor_match.group(1).title()
        min_tcb = model_min_tcb(processor_model, args.min_tcb)
        pin_version = (
            f"{version}-{'storage-' if role == 'storage' else ''}snp-{vcpus}vcpu"
        )
        description = args.description or (
            f"{version} {'ChuteFS storage-TD' if role == 'storage' else 'CPU-TEE chute'} "
            f"AMD SEV-SNP dm-verity image; bare-metal {processor_model}, {vcpus} vCPU."
        )
        print(f'  - version: "{pin_version}"')
        print(f'    name: "{name}"')
        print(f'    description: "{description}"')
        print('    provider: "bare-metal"')
        print('    tee_type: "sev-snp"')
        print(f'    processor_model: "{processor_model}"')
        print(f"    debug: {str(debug).lower()}")
        print(f'    image_sha256: "{image_sha256}"')
        print("    image_measurement_names:")
        for image_measurement_name in names:
            print(f'      - "{image_measurement_name}"')
        print(f'    measurement: "{entry["values"]["measurement"]}"')
        print(f'    policy: "{hex(policy)}"')
        print("    min_tcb:")
        for key, level in min_tcb.items():
            print(f"      {key}: {level}")
        print(f"    expected_vmpl: {args.expected_vmpl}")
        print("    expected_gpus: []")
        print("    gpu_count: 0")
    print(f"PROVENANCE_SHA256={hashlib.sha256(payload).hexdigest()}")
    print(f"PROVENANCE_VERIFIED={str(signed).lower()}")
    print(f"IMAGE_SHA256={image_sha256}")
    print(f"DEBUG={str(debug).lower()}")
    print(f"VERSION={version}")
    print(f"ROLE={role}")
    print("PROVIDER=bare-metal")
    print("TEE_TYPE=sev-snp")
    print(
        "REQUIRED_VCPU_SIZES="
        + ",".join(str(value) for value in provenance["required_vcpu_sizes"])
    )
    print(f"MEASUREMENT_NAMES={','.join(names)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
