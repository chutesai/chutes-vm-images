#!/usr/bin/env python3
"""Render platform GPU prediction inputs from the squashfs of one exact L0 (host image) release."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess  # nosec B404 - fixed unsquashfs argv and validated members.
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[2]
HOST_SCRIPTS = REPO_ROOT / "host-tools" / "scripts"
if str(HOST_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(HOST_SCRIPTS))

from chutes.guest.gpu_launch import (  # noqa: E402
    PLATFORM_QEMU_CPU,
    PLATFORM_QEMU_PREDICTOR_CPU,
    GpuLaunchIdentity,
    GpuLaunchPaths,
    build_measurement_platform_gpu_qemu_shape,
)
from chutes.guest.gpu_tdx_profiles import (  # noqa: E402
    load_gpu_platform_profile_contract,
)
from chutes.guest.tdx_profiles import (  # noqa: E402
    contract_ubuntu_release,
    load_tdx_launch_contract_for_release,
)

LAUNCH_MANIFEST_MEMBER = "etc/chutes/l0-launch-artifacts.json"
BUILD_PROFILE_MEMBER = "etc/chutes/l0-build-profile.json"
_GPU_PACKAGE_KEYS = {
    "profile_id",
    "qemu_distribution",
    "qemu_binary",
    "qemu_binary_sha256",
    "qemu_package",
    "qemu_package_version",
    "machine_type",
    "cpu",
    "predictor_cpu",
    "firmware",
    "firmware_filename",
    "firmware_sha256",
}
_HEX_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_MACHINE_TYPE_RE = re.compile(r"^pc-q35-[0-9]+\.[0-9]+$")
_QEMU_DISTRIBUTION_RE = re.compile(r"^ubuntu:([0-9]+\.[0-9]+)$")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    document: dict[str, Any] = {}
    for key, value in pairs:
        if key in document:
            raise ValueError(f"duplicate L0 launch-manifest key: {key}")
        document[key] = value
    return document


def _canonical_bytes(document: Any) -> bytes:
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


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as infile:
        for chunk in iter(lambda: infile.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _regular_file(path: Path, label: str) -> Path:
    resolved = path.resolve()
    if path.is_symlink() or not resolved.is_file():
        raise ValueError(f"{label} must be one regular file: {path}")
    return resolved


def _validate_member(member: str) -> str:
    if (
        not member
        or member.startswith("/")
        or ".." in Path(member).parts
        or not re.fullmatch(r"[A-Za-z0-9._/+:-]+", member)
    ):
        raise ValueError("squashfs member path is not canonical")
    return member


def _read_member(squashfs: Path, member: str) -> bytes:
    process = subprocess.run(  # nosec B603 B607 - fixed executable/validated argv.
        ["unsquashfs", "-cat", str(squashfs), _validate_member(member)],
        check=False,
        capture_output=True,
        timeout=120,
    )
    if process.returncode != 0 or not process.stdout:
        raise ValueError(f"required squashfs member is unavailable: {member}")
    return process.stdout


def _artifact_member(
    value: Any,
    *,
    kind: str,
    digest: str,
    filename: str,
) -> str:
    expected = f"/opt/chutes/launch-contracts/{kind}/{digest}/{filename}"
    if value != expected:
        raise ValueError(f"packaged GPU {kind} path is outside its digest namespace")
    return _validate_member(expected.lstrip("/"))


def platform_distribution(launch_contract: Any) -> str:
    """Return the one Ubuntu release whose single QEMU build the launch contract pins.

    Each supported release ships exactly one upstream QEMU version, so the packaged
    L0 identity must name the release that owns the contract's package rather than
    a fixed platform release.
    """

    return f"ubuntu:{contract_ubuntu_release(launch_contract)}"


def _launch_contract_for_distribution(distribution: Any):
    """The per-release launch contract a packaged ``qemu_distribution`` selects."""

    match = _QEMU_DISTRIBUTION_RE.fullmatch(str(distribution))
    if match is None:
        raise ValueError("embedded L0 GPU launch identity is not platform canonical")
    try:
        return load_tdx_launch_contract_for_release(match.group(1))
    except ValueError as exc:
        raise ValueError(
            "embedded L0 GPU launch identity is not platform canonical"
        ) from exc


def _load_gpu_package(raw: bytes) -> tuple[dict[str, Any], bytes]:
    try:
        document = json.loads(
            raw.decode("ascii"),
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=lambda value: (_ for _ in ()).throw(
                ValueError(f"invalid JSON constant: {value}")
            ),
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("embedded L0 launch manifest is invalid JSON") from exc
    canonical = _canonical_bytes(document)
    if canonical != raw:
        raise ValueError("embedded L0 launch manifest is not canonical compact JSON")
    if not isinstance(document, dict):
        raise ValueError("embedded L0 launch manifest must be an object")
    roles = document.get("roles")
    gpu = roles.get("gpu") if isinstance(roles, dict) else None
    if (
        document.get("schema") != "chutes.l0-launch-artifacts"
        or document.get("version") != 1
        or not isinstance(gpu, dict)
        or set(gpu) != _GPU_PACKAGE_KEYS
    ):
        raise ValueError("embedded L0 GPU launch package is not canonical")
    string_fields = _GPU_PACKAGE_KEYS - {
        "qemu_binary_sha256",
        "firmware_sha256",
    }
    if any(
        not isinstance(gpu[field], str) or not gpu[field] for field in string_fields
    ):
        raise ValueError("embedded L0 GPU launch identity contains an invalid string")
    launch_contract = _launch_contract_for_distribution(gpu["qemu_distribution"])
    if (
        not _HEX_SHA256_RE.fullmatch(gpu["qemu_binary_sha256"])
        or not _HEX_SHA256_RE.fullmatch(gpu["firmware_sha256"])
        or gpu["qemu_distribution"] != platform_distribution(launch_contract)
        or gpu["qemu_binary_sha256"] != launch_contract.qemu_binary_sha256
        or gpu["qemu_package"] != launch_contract.qemu_package
        or gpu["qemu_package_version"] != launch_contract.qemu_package_version
        or gpu["machine_type"] != launch_contract.machine_type
        or not _MACHINE_TYPE_RE.fullmatch(gpu["machine_type"])
        or gpu["cpu"] != launch_contract.cpu
        or gpu["cpu"] != PLATFORM_QEMU_CPU
        or gpu["predictor_cpu"] != launch_contract.predictor_cpu
        or gpu["predictor_cpu"] != PLATFORM_QEMU_PREDICTOR_CPU
        or gpu["firmware_filename"] != "OVMF.inteltdx.fd"
        or launch_contract.firmware is None
        or gpu["firmware_sha256"] != launch_contract.firmware["sha256"]
    ):
        raise ValueError("embedded L0 GPU launch identity is not platform canonical")
    return gpu, canonical


def _packaged_gpu_profiles(raw: bytes, packaged_profile_id: str) -> set[str]:
    """The GPU layouts the L0 image was built for, from its build profile."""

    try:
        document = json.loads(raw.decode("ascii"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("embedded L0 build profile is invalid JSON") from exc
    if not isinstance(document, dict):
        raise ValueError("embedded L0 build profile is not an object")
    profiles = document.get("gpu_profiles")
    if (
        document.get("schema") != "chutes.l0-build-profile"
        or document.get("gpu_profile") != packaged_profile_id
        or not isinstance(profiles, list)
        or any(not isinstance(item, str) for item in profiles)
        or profiles != sorted(set(profiles))
        or packaged_profile_id not in profiles
    ):
        raise ValueError("embedded L0 build profile does not name its GPU layouts")
    return set(profiles)


def _write_bytes(path: Path, value: bytes, *, executable: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(value)
    path.chmod(0o755 if executable else 0o644)


def render_prediction_inputs(
    *,
    l0_squashfs: Path,
    kernel: Path,
    initrd: Path,
    platform_cmdline: Path,
    output: Path,
    read_member: Callable[[str], bytes] | None = None,
) -> dict[str, Any]:
    """Create one atomic predictor-input tree bound to exact packaged L0 bytes."""

    l0 = _regular_file(l0_squashfs, "L0 squashfs")
    kernel_file = _regular_file(kernel, "guest kernel")
    initrd_file = _regular_file(initrd, "guest initrd")
    cmdline_file = _regular_file(platform_cmdline, "platform cmdline")
    try:
        cmdline = cmdline_file.read_text(encoding="ascii").strip()
    except UnicodeDecodeError as exc:
        raise ValueError("platform cmdline must be ASCII") from exc
    if not cmdline or "\x00" in cmdline or "\n" in cmdline or "\r" in cmdline:
        raise ValueError("platform cmdline must contain exactly one non-empty line")

    destination = output.resolve()
    if output.is_symlink() or destination.exists():
        raise ValueError(f"prediction-input output already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)

    member_reader = read_member or (lambda member: _read_member(l0, member))
    manifest_raw = member_reader(LAUNCH_MANIFEST_MEMBER)
    gpu, canonical_manifest = _load_gpu_package(manifest_raw)
    contract = load_gpu_platform_profile_contract()
    active_profiles = tuple(
        profile for profile in contract.profiles if profile.status == "active"
    )
    if not active_profiles or not all(profile.shapes for profile in active_profiles):
        raise ValueError(
            "prediction rendering requires active profiles that all have shapes"
        )
    active_ids = {profile.profile_id for profile in active_profiles}
    packaged_ids = {gpu["profile_id"]}
    if len(active_profiles) > 1:
        # One host image for several GPU layouts names them in its build profile.
        packaged_ids = _packaged_gpu_profiles(
            member_reader(BUILD_PROFILE_MEMBER), gpu["profile_id"]
        )
    if packaged_ids != active_ids:
        raise ValueError(
            "packaged L0 GPU profile differs from the active release profile"
        )

    qemu_member = _artifact_member(
        gpu["qemu_binary"],
        kind="qemu",
        digest=gpu["qemu_binary_sha256"],
        filename="qemu-system-x86_64",
    )
    firmware_member = _artifact_member(
        gpu["firmware"],
        kind="firmware",
        digest=gpu["firmware_sha256"],
        filename=gpu["firmware_filename"],
    )
    qemu_bytes = member_reader(qemu_member)
    firmware_bytes = member_reader(firmware_member)
    if _sha256_bytes(qemu_bytes) != gpu["qemu_binary_sha256"]:
        raise ValueError("packaged L0 QEMU bytes differ from their embedded digest")
    if _sha256_bytes(firmware_bytes) != gpu["firmware_sha256"]:
        raise ValueError("packaged L0 TDVF bytes differ from their embedded digest")

    qemu_relative = (
        Path("artifacts") / "qemu" / gpu["qemu_binary_sha256"] / "qemu-system-x86_64"
    )
    firmware_relative = (
        Path("artifacts")
        / "firmware"
        / gpu["firmware_sha256"]
        / gpu["firmware_filename"]
    )
    qemu_final = destination / qemu_relative
    firmware_final = destination / firmware_relative
    environments = {
        "schema": "chutes.gpu-prediction-environments",
        "version": 2,
        "profiles": [
            {
                "profile_id": profile.profile_id,
                "qemu_binary": str(qemu_final),
                "firmware": str(firmware_final),
                "firmware_filename": gpu["firmware_filename"],
                "qemu_package": gpu["qemu_package"],
                "qemu_package_version": gpu["qemu_package_version"],
                "qemu_distribution": gpu["qemu_distribution"],
                "machine_type": gpu["machine_type"],
                "cpu": gpu["cpu"],
                "predictor_cpu": gpu["predictor_cpu"],
            }
            for profile in active_profiles
        ],
    }
    binding = {
        "schema": "chutes.gpu-prediction-input-binding",
        "version": 1,
        "profile_id": gpu["profile_id"],
        "platform_profile_contract_sha256": contract.digest_sha256,
        "l0_squashfs_sha256": _sha256_file(l0),
        "l0_launch_manifest_sha256": _sha256_bytes(canonical_manifest),
        "guest_kernel_sha256": _sha256_file(kernel_file),
        "guest_initrd_sha256": _sha256_file(initrd_file),
        "platform_cmdline_sha256": _sha256_file(cmdline_file),
        "qemu_binary_sha256": gpu["qemu_binary_sha256"],
        "firmware_sha256": gpu["firmware_sha256"],
        "shape_ids": [
            shape.shape_id for profile in active_profiles for shape in profile.shapes
        ],
    }

    temporary = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}.", dir=destination.parent)
    )
    try:
        _write_bytes(temporary / qemu_relative, qemu_bytes, executable=True)
        _write_bytes(temporary / firmware_relative, firmware_bytes)
        _write_bytes(temporary / "l0-launch-artifacts.json", canonical_manifest)
        _write_bytes(
            temporary / "launch-environments.json", _canonical_bytes(environments)
        )
        _write_bytes(temporary / "input-binding.json", _canonical_bytes(binding))
        metadata_dir = temporary / "metadata"
        metadata_dir.mkdir(mode=0o755)
        for profile, shape in (
            (profile, shape) for profile in active_profiles for shape in profile.shapes
        ):
            gpu_bdfs = [
                f"0000:{index:02x}:00.0" for index in range(1, shape.gpu_count + 1)
            ]
            # A protected-pcie shape's NVSwitches take the synthetic BDFs right after
            # the GPUs (one per switch in the shape's slot map); every other shape
            # passes none.
            nvswitch_bdfs = [
                f"0000:{shape.gpu_count + index:02x}:00.0"
                for index in range(1, len(shape.guest_nvswitch_slot_map) + 1)
            ]
            name = f"{profile.profile_id}-{shape.shape_id}-platform.json"
            metadata_path = destination / "metadata" / name
            metadata = {
                "boot_config": {
                    "cpus": shape.vcpus,
                    "memory": f"{shape.memory_mib}M",
                    "bios": str(firmware_final),
                    "acpi_tables": str(metadata_path.with_suffix(".acpi-tables.bin")),
                    "smbios_tables": str(
                        metadata_path.with_suffix(".smbios-tables.bin")
                    ),
                    "firmware_profile": "edk2-stable202605",
                    "qemu": build_measurement_platform_gpu_qemu_shape(
                        profile=profile,
                        shape_id=shape.shape_id,
                        gpu_bdfs=gpu_bdfs,
                        gpu_numa_nodes=list(shape.gpu_numa_nodes),
                        expected_guest_pci_slots=list(shape.guest_pci_slot_map),
                        machine_type=gpu["machine_type"],
                        paths=GpuLaunchPaths(
                            image="/output/root.raw",
                            config="/output/config.raw",
                            scratch="/output/scratch.raw",
                            gpu_infra=None,
                            kernel=str(kernel_file),
                            initrd=str(initrd_file),
                            cmdline=cmdline,
                            firmware=str(firmware_final),
                        ),
                        identity=GpuLaunchIdentity(
                            process_name=(
                                f"gpu-measure-{profile.profile_id}-"
                                f"{shape.shape_id}-platform"
                            ),
                            pidfile="/output/qemu.pid",
                            logfile="/output/qemu.log",
                            guest_cid=109,
                            mac="52:54:00:12:34:56",
                            tap="measurement",
                        ),
                        nvswitch_bdfs=nvswitch_bdfs,
                        expected_guest_nvswitch_slots=list(
                            shape.guest_nvswitch_slot_map
                        ),
                    ),
                },
                "direct": {
                    "kernel": str(kernel_file),
                    "initrd": str(initrd_file),
                    "cmdline": cmdline,
                },
            }
            _write_bytes(metadata_dir / name, _canonical_bytes(metadata))
        os.replace(temporary, destination)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return binding


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--l0-squashfs", required=True, type=Path)
    parser.add_argument("--kernel", required=True, type=Path)
    parser.add_argument("--initrd", required=True, type=Path)
    parser.add_argument("--platform-cmdline", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    binding = render_prediction_inputs(
        l0_squashfs=args.l0_squashfs,
        kernel=args.kernel,
        initrd=args.initrd,
        platform_cmdline=args.platform_cmdline,
        output=args.output,
    )
    print(_canonical_bytes(binding).decode("ascii"), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
