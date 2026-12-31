#!/usr/bin/env python3
"""Render the canonical measured source identity for a versioned GPU guest.

The platform-only artifact (gpu_per_workload_td_v1) binds the committed
``chutes.gpu-platform-profile-contract.v1`` document: each profile contributes its status, its
effective multi-GPU mode (``none``, ``protected-pcie`` or ``nvle``; a ``fabric_tenancy`` only decides
it), its NVSwitch count and its expected GPU identifier. The contract's ``fabric_manager_required``
concerns the host Fabric Manager and never enters the record; ``multi_gpu_mode`` alone starts the
guest's (``protected-pcie`` only). ``tee_type`` is the document's (an SEV-SNP document is PCIe-only),
else ``tdx``.

The record declares the build's two diagnostic switches (``diagnostics``), passed with the same
expressions that apply them; an omitted value is an error.

This script runs alone in the build VM (``ansible.builtin.script``): no repository imports.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

PLATFORM_CONTRACT_SCHEMA = "chutes.gpu-platform-profile-contract.v1"
PLATFORM_CONTRACT_VERSION = 1
SOURCE_VERSION = 3
# X.Y.Z, or X.Y.Z+<release label>.
SOURCE_IDENTITY_RE = re.compile(
    r"^[0-9]+\.[0-9]+\.[0-9]+(?:\+[0-9A-Za-z]+(?:[.-][0-9A-Za-z]+)*)?$"
)
FABRIC_TENANCIES = ("spt", "partitioned")


def effective_multi_gpu_mode(profile: dict[str, Any]) -> str:
    """``protected-pcie`` when explicit, else ``none`` for ``pcie_only`` or an ``spt``
    tenancy, else ``nvle`` (a ``partitioned`` tenancy included).

    Self-contained copy of the host launcher's function (this script runs alone in the
    build VM); tests/unit/test_gpu_fabric_tenancy_guest.py checks it against the shared vectors.
    """

    explicit = profile.get("multi_gpu_mode")
    if explicit is not None:
        if explicit != "protected-pcie":
            raise ValueError(
                "explicit multi_gpu_mode must be protected-pcie; none and nvle are implied"
            )
        return explicit
    if not isinstance(profile.get("pcie_only"), bool):
        raise ValueError("GPU platform profile pcie_only must be a boolean")
    tenancy = profile.get("fabric_tenancy")
    if tenancy is not None and tenancy not in FABRIC_TENANCIES:
        raise ValueError(
            "GPU platform profile fabric_tenancy must be spt or partitioned"
        )
    return "none" if profile["pcie_only"] or tenancy == "spt" else "nvle"


def _nvswitch_count(profile: dict[str, Any], mode: str) -> int:
    count = profile.get("nvswitch_count")
    if mode != "protected-pcie":
        if "nvswitch_count" in profile:
            raise ValueError("NVSwitch count exists only on a protected-pcie profile")
        return 0
    if not isinstance(count, int) or isinstance(count, bool) or not 1 <= count <= 64:
        raise ValueError("a protected-pcie profile requires nvswitch_count in 1..64")
    return count


def _reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate profile-contract key: {key}")
        result[key] = value
    return result


def canonical_bytes(value: dict[str, Any]) -> bytes:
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


def render(
    profile_contract_path: Path,
    source_manifest_path: Path,
    build_inputs_path: Path,
    *,
    source_identity: str,
    nvidia_driver_version: str,
    nvidia_container_toolkit_version: str,
    debug_console: bool,
    serial_journal: bool,
) -> dict[str, Any]:
    if not isinstance(debug_console, bool) or not isinstance(serial_journal, bool):
        raise ValueError("GPU artifact source diagnostics must be declared as booleans")
    contract_payload = profile_contract_path.read_bytes()
    try:
        profile_contract = json.loads(
            contract_payload.decode("ascii"),
            object_pairs_hook=_reject_duplicates,
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("GPU platform profile contract is not canonical JSON") from exc
    if (
        not SOURCE_IDENTITY_RE.fullmatch(source_identity)
        or not isinstance(profile_contract, dict)
        or profile_contract.get("schema") != PLATFORM_CONTRACT_SCHEMA
        or profile_contract.get("version") != PLATFORM_CONTRACT_VERSION
        or not isinstance(profile_contract.get("profiles"), list)
        or not profile_contract["profiles"]
        or not isinstance(profile_contract.get("unsupported_profiles"), list)
        or canonical_bytes(profile_contract) != contract_payload
    ):
        raise ValueError(
            "GPU artifact source requires the canonical platform-only "
            "profile contract"
        )
    tee_type = profile_contract.get("tee_type", "tdx")
    if tee_type not in {"tdx", "sev-snp"} or (
        "tee_type" in profile_contract and tee_type != "sev-snp"
    ):
        raise ValueError(
            "GPU platform profile contract tee_type must be absent (TDX) or sev-snp"
        )
    profiles: dict[str, Any] = {}
    for profile in profile_contract["profiles"]:
        profile_id = profile.get("profile_id") if isinstance(profile, dict) else None
        if (
            not isinstance(profile_id, str)
            or not profile_id
            or profile_id in profiles
            or profile.get("status") not in {"active", "inactive"}
            or not isinstance(profile.get("gpu_identifier"), str)
            or not profile["gpu_identifier"]
        ):
            raise ValueError(
                "GPU platform profile contract has an invalid profile entry"
            )
        mode = effective_multi_gpu_mode(profile)
        if tee_type == "sev-snp" and (mode != "none" or "fabric_tenancy" in profile):
            raise ValueError(
                "an SEV-SNP GPU profile is PCIe-only (effective mode none) and carries "
                "no fabric tenancy"
            )
        profiles[profile_id] = {
            "status": profile["status"],
            "multi_gpu_mode": mode,
            "nvswitch_count": _nvswitch_count(profile, mode),
            "expected_gpu_identifiers": [profile["gpu_identifier"]],
        }
    source_payload = source_manifest_path.read_bytes()
    source_manifest = json.loads(source_payload)
    if (
        source_manifest.get("schema") != "chutes.gpu-source-manifest"
        or source_manifest.get("source_identity") != source_identity
    ):
        raise ValueError("pipeline source manifest identity is invalid")
    if (
        hashlib.sha256(build_inputs_path.read_bytes()).hexdigest()
        != source_manifest["build_inputs_sha256"]
    ):
        raise ValueError(
            "installed GPU build-input manifest differs from pipeline identity"
        )
    return {
        "schema": "chutes.gpu-artifact-source",
        "version": SOURCE_VERSION,
        "source_identity": source_identity,
        "compute_type": "gpu",
        "tee_type": tee_type,
        "boot_mode": "direct",
        "root_mode": "dm-verity",
        "management_modes": ["platform"],
        "profile_contract_sha256": hashlib.sha256(contract_payload).hexdigest(),
        "source_manifest_sha256": hashlib.sha256(source_payload).hexdigest(),
        "build_inputs_sha256": source_manifest["build_inputs_sha256"],
        "launch_public_key_id": source_manifest["launch_public_key_id"],
        "launch_public_key_epoch": source_manifest["launch_public_key_epoch"],
        "profiles": profiles,
        "nvidia_driver_version": nvidia_driver_version,
        "nvidia_container_toolkit_version": nvidia_container_toolkit_version,
        "diagnostics": {
            "debug_console": debug_console,
            "serial_journal": serial_journal,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--build-inputs", type=Path, required=True)
    parser.add_argument("--source-identity", required=True)
    parser.add_argument("--nvidia-driver-version", required=True)
    parser.add_argument("--nvidia-container-toolkit-version", required=True)
    parser.add_argument("--debug-console", choices=("true", "false"), required=True)
    parser.add_argument("--serial-journal", choices=("true", "false"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    document = render(
        args.profiles,
        args.source_manifest,
        args.build_inputs,
        source_identity=args.source_identity,
        nvidia_driver_version=args.nvidia_driver_version,
        nvidia_container_toolkit_version=args.nvidia_container_toolkit_version,
        debug_console=args.debug_console == "true",
        serial_journal=args.serial_journal == "true",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(f".{args.output.name}.{os.getpid()}")
    temporary.write_bytes(canonical_bytes(document))
    os.replace(temporary, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
