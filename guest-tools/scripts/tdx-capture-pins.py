#!/usr/bin/env python3
"""Render strict TDX captures as the Chutes validator's flat YAML pin entries.

The output is an indented YAML list fragment for the validator's ``measurements:`` list.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import subprocess  # nosec B404 - fixed cosign argv verifies operator-supplied files.
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

VCPU_SIZES = (1, 2, 4, 8)
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
RTMR_KEYS = ("RTMR0", "RTMR1", "RTMR2", "RTMR3")


def _load_provenance_module() -> ModuleType:
    path = Path(__file__).with_name("guest-image-provenance.py")
    spec = importlib.util.spec_from_file_location("_guest_image_provenance", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load provenance validation logic from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PROVENANCE = _load_provenance_module()


def _load_gpu_evidence_module() -> ModuleType:
    path = Path(__file__).with_name("gpu-evidence.py")
    spec = importlib.util.spec_from_file_location("_gpu_hardware_evidence", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load GPU evidence verifier from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GPU_EVIDENCE = _load_gpu_evidence_module()


def verify_signed_gpu_provenance(
    provenance_path: Path,
    signature_path: Path,
    public_key_path: Path,
    *,
    cosign_binary: str = "cosign",
) -> dict[str, Any]:
    for path in (provenance_path, signature_path, public_key_path):
        if not path.is_file() or path.is_symlink():
            raise ValueError(
                f"GPU provenance trust input must be a regular file: {path}"
            )
    process = subprocess.run(  # nosec B603 - fixed argv; no shell.
        [
            cosign_binary,
            "verify-blob",
            "--key",
            str(public_key_path),
            "--signature",
            str(signature_path),
            "--insecure-ignore-tlog",
            str(provenance_path),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    if process.returncode != 0:
        detail = (process.stderr or process.stdout or "").strip()
        raise ValueError(
            f"GPU provenance signature verification failed: {detail[-500:]}"
        )
    return PROVENANCE.load_gpu_provenance(provenance_path)


def verify_gpu_hardware_evidence(
    provenance: dict[str, Any],
    evidence_dir: Path,
) -> None:
    prediction = {
        "measurements": provenance["measurements"],
    }
    descriptors = GPU_EVIDENCE.verify_gpu_hardware_evidence_sync(
        prediction,
        evidence_dir,
        write_replays=False,
    )
    if descriptors != provenance["hardware_evidence"]:
        raise ValueError(
            "GPU hardware evidence descriptors do not match verified quote/CCEL bytes"
        )


def _validate_inputs(
    *,
    role: str,
    provider: str,
    tee_type: str,
    version: str,
    image_sha256: str,
    debug: bool,
) -> None:
    if role not in {"cpu", "storage", "gpu"}:
        raise ValueError("role must be cpu, storage, or gpu")
    if provider != "bare-metal":
        raise ValueError("provider must be bare-metal")
    if tee_type != "tdx":
        raise ValueError("tee_type must be tdx")
    # The provenance's version grammar (``1.14.0`` or a suffixed release label such as ``1.14.0+vms1``);
    # every name is built from it and compared exactly.
    PROVENANCE.validate_version(version)
    if not isinstance(image_sha256, str) or not SHA256_RE.fullmatch(image_sha256):
        raise ValueError("image_sha256 must be 64 lowercase hex characters")
    if not isinstance(debug, bool):
        raise ValueError("debug posture must be an explicit boolean")


def build_flat_pin_entries(
    capture_path: Path,
    *,
    role: str,
    provider: str,
    tee_type: str,
    version: str,
    image_sha256: str,
    debug: bool,
    rc: bool = False,
    _verified_gpu_provenance: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    _validate_inputs(
        role=role,
        provider=provider,
        tee_type=tee_type,
        version=version,
        image_sha256=image_sha256,
        debug=debug,
    )
    if not isinstance(rc, bool):
        raise ValueError("rc posture must be an explicit boolean")
    raw_document = json.loads(capture_path.read_text())
    gpu_profiles = raw_document.get("schema_version") == 3
    direct_profiles = raw_document.get("schema_version") == 2
    if gpu_profiles:
        if _verified_gpu_provenance is None:
            raise ValueError(
                "GPU pin rendering requires verified signed provenance and hardware/CCEL evidence"
            )
        if role != "gpu":
            raise ValueError(f"{capture_path}: GPU provenance requires role=gpu")
        provenance = PROVENANCE.load_gpu_provenance(capture_path)
        if provenance != _verified_gpu_provenance:
            raise ValueError("verified GPU provenance changed before pin rendering")
        if provenance["image"]["sha256"] != image_sha256:
            raise ValueError(
                f"{capture_path}: GPU provenance image digest does not match selected image"
            )
        measurements = provenance["measurements"]
        profile_by_id = {
            profile["id"]: profile
            for profile in provenance["profile_contract"]["profiles"]
        }
    elif role == "gpu":
        raise ValueError(
            f"{capture_path}: role=gpu requires schema-version 3 provenance"
        )
    elif direct_profiles:
        measurements, launch_contract = PROVENANCE.load_predicted_tdx_measurements(
            capture_path,
            role="chute" if role == "cpu" else "storage",
            version=version,
        )
        if launch_contract["image_sha256"] != image_sha256:
            raise ValueError(
                f"{capture_path}: launch contract image digest does not match selected image"
            )
    else:
        measurements = PROVENANCE.load_captured_measurements(
            capture_path,
            tee_type=tee_type,
            provider=provider,
            role="chute" if role == "cpu" else "storage",
            version=version,
            required_vcpu_sizes=VCPU_SIZES,
            require_vcpu_order=True,
        )
    measurement_names = [entry["name"] for entry in measurements]
    captured_names = [entry["name"] for entry in measurements]
    required_legacy_names = [
        f"{role}-baremetal-tdx-{version}-{vcpus}vcpu" for vcpus in VCPU_SIZES
    ]
    if (
        not direct_profiles
        and not gpu_profiles
        and captured_names != required_legacy_names
    ):
        raise ValueError(
            f"{capture_path}: captured measurement names {captured_names} do not "
            f"exactly match required ordered matrix {required_legacy_names}"
        )

    entries: list[dict[str, Any]] = []
    for measurement in measurements:
        if gpu_profiles:
            profile = profile_by_id[measurement["profile_id"]]
            vcpus = profile["guest"]["vcpus"]
        else:
            vcpus = measurement["vcpus"]
        values = measurement["values"]
        profile_suffix = (
            measurement["profile_id"] if direct_profiles else f"{vcpus}vcpu"
        )
        pin_version = (
            f"{version}-tdx-{profile_suffix}"
            if role == "cpu"
            else f"{version}-storage-tdx-{profile_suffix}"
        )
        entry = {
            "version": version if gpu_profiles else pin_version,
            "name": measurement["name"],
            "provider": provider,
            "tee_type": tee_type,
            "debug": debug,
            "image_sha256": image_sha256,
            "image_measurement_names": list(measurement_names),
            "mrtd": values["mrtd"],
            "boot_rtmrs": {key.lower(): values["boot_rtmrs"][key] for key in RTMR_KEYS},
            "runtime_rtmrs": {
                key.lower(): values["runtime_rtmrs"][key] for key in RTMR_KEYS
            },
            "expected_gpus": (
                list(profile["expected_gpu_identifiers"]) if gpu_profiles else []
            ),
            "gpu_count": profile["gpu_count"] if gpu_profiles else 0,
        }
        if gpu_profiles:
            entry["gpu_profile_id"] = measurement["profile_id"]
            entry["management_mode"] = measurement["management_mode"]
            entry["gpu_profile_contract_sha256"] = provenance["profile_contract_sha256"]
            entry["provenance_schema_version"] = 3
            entry["gpu_fingerprint_version"] = 1
            entry["rc"] = rc
            entry["gpu_measurement_fingerprint"] = hashlib.sha256(
                PROVENANCE.canonical_bytes(
                    {
                        "fingerprint_version": 1,
                        "provenance_schema_version": 3,
                        "profile_contract_sha256": provenance[
                            "profile_contract_sha256"
                        ],
                        "image_sha256": provenance["image"]["sha256"],
                        "profile": profile,
                        "launch_environment": next(
                            environment
                            for environment in provenance["launch_environments"]
                            if environment["profile_id"] == measurement["profile_id"]
                        ),
                        "artifacts": provenance["artifacts"],
                        "measurement": measurement,
                        "hardware_evidence": next(
                            evidence
                            for evidence in provenance["hardware_evidence"]
                            if evidence["measurement_name"] == measurement["name"]
                        ),
                    }
                )
            ).hexdigest()
        entries.append(entry)
    return entries


def render_flat_pin_entries(entries: list[dict[str, Any]]) -> str:
    if entries and "management_mode" in entries[0]:
        first = entries[0]
        shared_fields = {
            "version",
            "provider",
            "tee_type",
            "debug",
            "rc",
            "image_sha256",
            "image_measurement_names",
            "gpu_profile_contract_sha256",
            "provenance_schema_version",
            "gpu_fingerprint_version",
        }
        if any(
            any(entry[field] != first[field] for field in shared_fields)
            for entry in entries[1:]
        ):
            raise ValueError("GPU pin entries do not share one image/profile contract")
        lines = [
            f'  - version: "{first["version"]}"',
            '    tee_type: "tdx"',
            '    provider: "bare-metal"',
            '    compute_type: "gpu"',
            '    role: "gpu"',
            f'    debug: {str(first["debug"]).lower()}',
            f'    rc: {str(first["rc"]).lower()}',
            f'    provenance_schema_version: {first["provenance_schema_version"]}',
            f'    gpu_fingerprint_version: {first["gpu_fingerprint_version"]}',
            (
                "    profile_contract_sha256: "
                f'"{first["gpu_profile_contract_sha256"]}"'
            ),
            f'    image_sha256: "{first["image_sha256"]}"',
            "    image_measurement_names:",
        ]
        lines.extend(f'      - "{name}"' for name in first["image_measurement_names"])
        lines.append("    hardware:")
        for entry in entries:
            lines.extend(
                [
                    f'      - name: "{entry["name"]}"',
                    f'        gpu_profile_id: "{entry["gpu_profile_id"]}"',
                    f'        management_mode: "{entry["management_mode"]}"',
                    f'        mrtd: "{entry["mrtd"]}"',
                    f'        rtmr0: "{entry["runtime_rtmrs"]["rtmr0"]}"',
                    f'        rtmr1: "{entry["runtime_rtmrs"]["rtmr1"]}"',
                    f'        rtmr2: "{entry["runtime_rtmrs"]["rtmr2"]}"',
                    f'        boot_rtmr3: "{entry["boot_rtmrs"]["rtmr3"]}"',
                    f'        runtime_rtmr3: "{entry["runtime_rtmrs"]["rtmr3"]}"',
                    "        expected_gpus:",
                ]
            )
            lines.extend(f'          - "{gpu}"' for gpu in entry["expected_gpus"])
            lines.extend(
                [
                    f'        gpu_count: {entry["gpu_count"]}',
                    (
                        "        gpu_measurement_fingerprint: "
                        f'"{entry["gpu_measurement_fingerprint"]}"'
                    ),
                ]
            )
        return "\n".join(lines) + "\n"

    lines: list[str] = []
    for entry in entries:
        lines.append(f'  - version: "{entry["version"]}"')
        lines.append(f'    name: "{entry["name"]}"')
        lines.append(f'    provider: "{entry["provider"]}"')
        lines.append(f'    tee_type: "{entry["tee_type"]}"')
        lines.append(f'    debug: {str(entry["debug"]).lower()}')
        lines.append(f'    image_sha256: "{entry["image_sha256"]}"')
        lines.append("    image_measurement_names:")
        for name in entry["image_measurement_names"]:
            lines.append(f'      - "{name}"')
        lines.append(f'    mrtd: "{entry["mrtd"]}"')
        for field in ("boot_rtmrs", "runtime_rtmrs"):
            lines.append(f"    {field}:")
            for key in ("rtmr0", "rtmr1", "rtmr2", "rtmr3"):
                lines.append(f'      {key}: "{entry[field][key]}"')
        lines.append("    expected_gpus: []")
        lines.append("    gpu_count: 0")
    return "\n".join(lines) + "\n"


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--captured-measurements", required=True, type=Path)
    parser.add_argument("--role", required=True, choices=("cpu", "storage", "gpu"))
    parser.add_argument("--provider", required=True, choices=("bare-metal",))
    parser.add_argument("--tee-type", required=True, choices=("tdx",))
    parser.add_argument("--version", required=True)
    parser.add_argument("--image-sha256", required=True)
    parser.add_argument("--debug", required=True, type=PROVENANCE.parse_bool)
    parser.add_argument("--rc", action="store_true")
    parser.add_argument("--provenance-signature", type=Path)
    parser.add_argument("--provenance-public-key", type=Path)
    parser.add_argument("--hardware-evidence-dir", type=Path)
    parser.add_argument("--cosign-binary", default="cosign")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv[1:])
    verified_gpu_provenance = None
    trust_inputs = (
        args.provenance_signature,
        args.provenance_public_key,
        args.hardware_evidence_dir,
    )
    if args.role == "gpu":
        if any(value is None for value in trust_inputs):
            raise ValueError(
                "GPU pin rendering requires provenance signature/public key and hardware evidence"
            )
        provenance = verify_signed_gpu_provenance(
            args.captured_measurements,
            args.provenance_signature,
            args.provenance_public_key,
            cosign_binary=args.cosign_binary,
        )
        verify_gpu_hardware_evidence(provenance, args.hardware_evidence_dir)
        verified_gpu_provenance = provenance
    elif any(value is not None for value in trust_inputs):
        raise ValueError("GPU provenance/evidence flags are valid only for role=gpu")

    payload = render_flat_pin_entries(
        build_flat_pin_entries(
            args.captured_measurements,
            role=args.role,
            provider=args.provider,
            tee_type=args.tee_type,
            version=args.version,
            image_sha256=args.image_sha256,
            debug=args.debug,
            rc=args.rc,
            _verified_gpu_provenance=verified_gpu_provenance,
        )
    )
    if args.output is None:
        sys.stdout.write(payload)
    else:
        PROVENANCE.write_atomic(args.output, payload.encode("ascii"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
