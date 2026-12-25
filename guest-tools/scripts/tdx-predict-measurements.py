#!/usr/bin/env python3
"""Predict a complete bare-metal (Model B) TDX direct-boot measurement profile matrix."""

from __future__ import annotations

import argparse
import base64
import binascii
import hashlib
import importlib.util
import json
import os
import re
import struct
import subprocess  # nosec B404 - fixed argv invokes the operator-selected binary.
import sys
import tempfile
from collections.abc import Callable
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
HOST_SCRIPTS = REPO_ROOT / "host-tools" / "scripts"
if str(HOST_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(HOST_SCRIPTS))
COMMON_SOURCE = REPO_ROOT / "src" / "chutes-guest-common"
if str(COMMON_SOURCE) not in sys.path:
    sys.path.insert(0, str(COMMON_SOURCE))

from chutes.guest.gpu_launch import (  # noqa: E402
    PLATFORM_QEMU_CPU,
    PLATFORM_QEMU_PREDICTOR_CPU,
    GpuLaunchIdentity,
    GpuLaunchPaths,
    build_measurement_platform_gpu_qemu_shape,
)
from chutes.guest.gpu_tdx_profiles import (  # noqa: E402
    GpuPlatformProfile,
    GpuPlatformShape,
    load_gpu_platform_profile_contract,
)
from chutes.guest.machine import BOARD_GLOBALS, machine_option  # noqa: E402
from chutes.guest.qemu import (  # noqa: E402
    owner_vm_controller_device,
    owner_vm_volume_sections,
)
from chutes.guest.tdx_profiles import (  # noqa: E402
    TdxLaunchContract,
    TdxLaunchProfile,
    load_tdx_launch_contract,
)


def _load_provenance_module():
    path = Path(__file__).with_name("guest-image-provenance.py")
    spec = importlib.util.spec_from_file_location("_gpu_image_provenance", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load GPU provenance validation logic from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PROVENANCE = _load_provenance_module()

_HEX96 = frozenset("0123456789ABCDEF")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as infile:
        for chunk in iter(lambda: infile.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_hex(path: Path, length: int) -> str:
    value = path.read_text().strip().upper()
    if len(value) != length or any(character not in _HEX96 for character in value):
        raise ValueError(f"{path} must contain exactly {length} hexadecimal characters")
    return value


def quote_measurements(path: Path) -> dict[str, str]:
    raw = path.read_bytes()
    if raw.lstrip().startswith((b"{", b'"')):
        try:
            document = json.loads(raw)
            encoded = document.get("quote") if isinstance(document, dict) else document
            if not isinstance(encoded, str):
                raise ValueError("quote JSON does not contain a base64 quote value")
            raw = base64.b64decode(encoded, validate=True)
        except (json.JSONDecodeError, UnicodeDecodeError, binascii.Error) as exc:
            raise ValueError(f"invalid JSON/base64 TDX quote: {exc}") from exc
    if len(raw) < 636:
        raise ValueError(f"TDX quote is truncated: {path}")
    version, _att_key_type, tee_type = struct.unpack_from("<HHI", raw, 0)
    if version != 4 or tee_type != 0x81:
        raise ValueError(f"{path} is not a TDX v4 quote")
    report = raw[48:632]
    return {
        "mrtd": report[136:184].hex().upper(),
        "RTMR0": report[328:376].hex().upper(),
        "RTMR1": report[376:424].hex().upper(),
        "RTMR2": report[424:472].hex().upper(),
        "RTMR3": report[472:520].hex().upper(),
    }


def qemu_shape(
    contract: TdxLaunchContract,
    profile: TdxLaunchProfile,
    role: str,
    *,
    owner_vm: bool = False,
) -> dict[str, Any]:
    if owner_vm and role != "cpu":
        raise ValueError("owner VM prediction requires the CPU owner shape")
    drives = [
        "file=/output/root.raw,if=none,id=virtio-disk0,format=raw",
        "file=/output/config.raw,if=none,id=virtio-config,format=raw",
    ]
    devices = [
        "virtio-blk-pci,drive=virtio-disk0",
        (
            "virtio-net-pci,netdev=n0,mac=52:54:00:12:34:56,"
            "mq=on,vectors=10,mrg_rxbuf=on,romfile="
        ),
        "virtio-blk-pci,drive=virtio-config",
    ]
    if role in {"storage", "metadata"}:
        drives.append(
            "file=/output/cache.raw,if=none,id=virtio-cache,format=raw,"
            "discard=on,detect-zeroes=on"
        )
        devices.append(
            "virtio-blk-pci,drive=virtio-cache,serial=chutes-cache,num-queues=4"
        )
    drives.append(
        "file=/output/scratch.raw,if=none,id=virtio-storage,format=raw,"
        "discard=on,detect-zeroes=on"
    )
    if owner_vm:
        devices.append(owner_vm_controller_device())
        _, owner_devices = owner_vm_volume_sections([])
        devices.extend(owner_devices)
    else:
        devices.append(
            "virtio-blk-pci,drive=virtio-storage,serial=chutes-storage,num-queues=4"
        )
    # No vhost-vsock-pci: cpu_only TDX launches carry none, as on the live argv.
    return {
        "machine": machine_option(
            contract.machine_type, tee="tdx", measurement=True, memory_backend="mem0"
        ),
        "memory": profile.memory_arg,
        "smp": profile.smp_arg,
        "cpu": contract.predictor_cpu,
        "accel": "tcg",
        # The board's -global lines, as on the live argv.
        "globals": list(BOARD_GLOBALS),
        # A sparse, no-reserve file backend gives the same memory map and SMBIOS bytes without the
        # helper container committing the largest profile's RAM.
        "objects": [
            "memory-backend-file,id=mem0,"
            f"size={profile.memory_arg},mem-path=/output/guest-memory,"
            "reserve=off,discard-data=on"
        ],
        "numa": [],
        "drives": drives,
        "netdevs": ["hubport,id=n0,hubid=0"],
        "devices": devices,
        "fw_cfg": [],
        "smbios": [contract.smbios_type4],
        # The same ISA serial device as production's file-backed sink, without the output.
        "serial": "null",
    }


def measurement_values(predicted: dict[str, str], runtime_rtmr3: str) -> dict[str, Any]:
    runtime_rtmrs = {
        "RTMR0": predicted["rtmr0"],
        "RTMR1": predicted["rtmr1"],
        "RTMR2": predicted["rtmr2"],
        "RTMR3": runtime_rtmr3,
    }
    return {
        "mrtd": predicted["mrtd"],
        "boot_rtmrs": {**runtime_rtmrs, "RTMR3": "0" * 96},
        "runtime_rtmrs": runtime_rtmrs,
    }


def metadata_document(
    *,
    contract: TdxLaunchContract,
    profile: TdxLaunchProfile,
    role: str,
    firmware: Path,
    kernel: Path,
    initrd: Path,
    cmdline: str,
    work_dir: Path,
    owner_vm: bool = False,
) -> dict[str, Any]:
    from chutes.guest.tdx_profiles import require_firmware_digest

    require_firmware_digest(contract, firmware)
    return {
        "boot_config": {
            "cpus": profile.vcpus,
            "memory": profile.memory_arg,
            "bios": str(firmware),
            "acpi_tables": str(work_dir / "acpi_tables.bin"),
            "smbios_tables": str(work_dir / "smbios_tables.bin"),
            "firmware_profile": "edk2-stable202605",
            "qemu": qemu_shape(contract, profile, role, owner_vm=owner_vm),
        },
        "direct": {
            "kernel": str(kernel),
            "initrd": str(initrd),
            "cmdline": cmdline,
        },
    }


def run_tdx_measure(
    *,
    binary: Path,
    metadata: Path,
    patch_kernel: bool,
    distribution: str = "ubuntu:25.10",
    package_version: str = "1:10.1.0+ds-5ubuntu2.7",
) -> dict[str, str]:
    command = [
        str(binary),
        "--direct-boot",
        "true",
        "--json",
        "--create-acpi-tables",
        distribution,
        package_version,
    ]
    if patch_kernel:
        command.append("--patch-kernel")
    command.append(str(metadata))
    process = subprocess.run(  # nosec B603 - fixed flags and explicit trusted binary.
        command,
        check=False,
        capture_output=True,
        text=True,
        timeout=1800,
    )
    if process.returncode != 0:
        raise RuntimeError(
            f"tdx-measure failed for {metadata}:\n"
            f"{(process.stderr or process.stdout)[-4000:]}"
        )
    json_start = process.stdout.rfind("\n{")
    candidate = process.stdout[json_start + 1 :] if json_start >= 0 else process.stdout
    prefix = process.stdout[: json_start + 1] if json_start >= 0 else ""
    for stream_name, output in (("stdout", prefix), ("stderr", process.stderr)):
        if output:
            print(
                f"tdx-measure {stream_name} for {metadata}:\n{output}",
                file=sys.stderr,
                end="" if output.endswith("\n") else "\n",
            )
    try:
        values = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise RuntimeError("tdx-measure did not emit valid JSON") from exc
    expected = {"mrtd", "rtmr0", "rtmr1", "rtmr2"}
    if set(values) != expected:
        raise RuntimeError(f"tdx-measure emitted unexpected fields: {sorted(values)}")
    normalized = {key: str(value).upper() for key, value in values.items()}
    if any(
        len(value) != 96 or any(character not in _HEX96 for character in value)
        for value in normalized.values()
    ):
        raise RuntimeError("tdx-measure emitted a malformed SHA-384 value")
    return normalized


_PLATFORM_ENVIRONMENT_KEYS = {
    "profile_id",
    "qemu_binary",
    "firmware",
    "firmware_filename",
    "qemu_package",
    "qemu_package_version",
    "qemu_distribution",
    "machine_type",
    "cpu",
    "predictor_cpu",
}
_PLATFORM_MACHINE_TYPE_RE = re.compile(r"^pc-q35-[0-9]+\.[0-9]+$")


def _load_gpu_platform_environments(
    path: Path,
    profiles: tuple[GpuPlatformProfile, ...],
) -> dict[str, dict[str, Any]]:
    """Version-2 prediction environments for the active platform profiles.

    The platform contract carries no per-profile QEMU/firmware identity, so the environments file
    names it and this loader pins the canonical platform launch constants.
    """

    try:
        document = json.loads(path.read_text(encoding="ascii"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("GPU launch environments are invalid JSON") from exc
    if (
        not isinstance(document, dict)
        or set(document) != {"schema", "version", "profiles"}
        or document.get("schema") != "chutes.gpu-prediction-environments"
        or document.get("version") != 2
        or not isinstance(document.get("profiles"), list)
        or len(document["profiles"]) != len(profiles)
    ):
        raise ValueError(
            "platform GPU prediction requires version-2 launch environments "
            "covering every active platform profile"
        )
    environments: dict[str, dict[str, Any]] = {}
    for expected_profile, item in zip(profiles, document["profiles"], strict=True):
        if (
            not isinstance(item, dict)
            or set(item) != _PLATFORM_ENVIRONMENT_KEYS
            or item.get("profile_id") != expected_profile.profile_id
        ):
            raise ValueError("GPU launch environments are incomplete or reordered")
        for field in _PLATFORM_ENVIRONMENT_KEYS:
            if not isinstance(item[field], str) or not item[field]:
                raise ValueError(
                    f"GPU launch environment {field} must be a non-empty string"
                )
        qemu_binary = Path(item["qemu_binary"])
        firmware = Path(item["firmware"])
        if not qemu_binary.is_file() or not firmware.is_file():
            raise ValueError("GPU launch environment artifact is unavailable")
        if (
            qemu_binary.name != "qemu-system-x86_64"
            or item["qemu_package"] != "qemu-system-x86"
            or not _PLATFORM_MACHINE_TYPE_RE.fullmatch(item["machine_type"])
            or item["cpu"] != PLATFORM_QEMU_CPU
            or item["predictor_cpu"] != PLATFORM_QEMU_PREDICTOR_CPU
        ):
            raise ValueError(
                "GPU launch environment is not the canonical platform "
                "direct-TDX identity"
            )
        from chutes.guest.tdx_profiles import require_firmware_digest

        require_firmware_digest(load_tdx_launch_contract(), firmware)
        if item["firmware_filename"] != "OVMF.inteltdx.fd":
            raise ValueError(
                "GPU firmware filename differs from the canonical contract"
            )
        environments[expected_profile.profile_id] = {
            "profile_id": expected_profile.profile_id,
            "firmware_filename": item["firmware_filename"],
            "firmware_sha256": sha256_file(firmware),
            "qemu_binary": qemu_binary.name,
            "qemu_binary_sha256": sha256_file(qemu_binary),
            "qemu_package": item["qemu_package"],
            "qemu_package_version": item["qemu_package_version"],
            "machine_type": item["machine_type"],
            "cpu": item["cpu"],
            "predictor_cpu": item["predictor_cpu"],
            "_firmware_path": str(firmware.resolve()),
            "_distribution": item["qemu_distribution"],
        }
    return environments


def _validate_gpu_platform_metadata(
    metadata: dict[str, Any],
    profile: GpuPlatformProfile,
    shape: GpuPlatformShape,
    environment: dict[str, Any],
    *,
    metadata_path: Path,
    kernel: Path,
    initrd: Path,
    cmdline_path: Path,
) -> None:
    if not isinstance(metadata, dict) or set(metadata) != {"boot_config", "direct"}:
        raise ValueError("GPU predictor metadata must contain boot_config and direct")
    boot = metadata["boot_config"]
    direct = metadata["direct"]
    if not isinstance(boot, dict) or not isinstance(direct, dict):
        raise ValueError("GPU predictor metadata sections must be objects")
    qemu = boot.get("qemu")
    canonical_metadata_path = metadata_path.resolve()
    if (
        boot.get("cpus") != shape.vcpus
        or boot.get("memory")
        not in {f"{shape.memory_mib}M", f"{shape.memory_mib // 1024}G"}
        or str(Path(str(boot.get("bios"))).resolve()) != environment["_firmware_path"]
        or boot.get("acpi_tables")
        != str(canonical_metadata_path.with_suffix(".acpi-tables.bin"))
        or boot.get("smbios_tables")
        != str(canonical_metadata_path.with_suffix(".smbios-tables.bin"))
        or boot.get("firmware_profile") != "edk2-stable202605"
        or not isinstance(qemu, dict)
    ):
        raise ValueError(
            "GPU predictor metadata contradicts platform shape "
            f"{profile.profile_id}/{shape.shape_id}"
        )
    devices = qemu.get("devices")
    if not isinstance(devices, list):
        raise ValueError("GPU predictor metadata has no device order")
    host_bdfs = []
    for device in devices:
        if not isinstance(device, str):
            raise ValueError("GPU predictor device entry must be a string")
        match = re.search(
            r"(?:^|,)host=([0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7])(?:,|$)", device
        )
        if match:
            host_bdfs.append(match.group(1))
    # The VFIO host BDFs are the GPU plan, then a protected-pcie shape's NVSwitch plan (split by the
    # shape's counts); every other shape carries no switch.
    switch_slots = list(shape.guest_nvswitch_slot_map)
    gpu_bdfs = host_bdfs[: shape.gpu_count]
    nvswitch_bdfs = host_bdfs[shape.gpu_count :]
    if (
        len(host_bdfs) != shape.gpu_count + len(switch_slots)
        or gpu_bdfs != sorted(set(gpu_bdfs))
        or nvswitch_bdfs != sorted(set(nvswitch_bdfs))
        or set(gpu_bdfs) & set(nvswitch_bdfs)
    ):
        raise ValueError("GPU predictor metadata has an invalid assigned VFIO set")
    expected_qemu = build_measurement_platform_gpu_qemu_shape(
        profile=profile,
        shape_id=shape.shape_id,
        gpu_bdfs=gpu_bdfs,
        gpu_numa_nodes=list(shape.gpu_numa_nodes),
        expected_guest_pci_slots=list(shape.guest_pci_slot_map),
        machine_type=environment["machine_type"],
        paths=GpuLaunchPaths(
            image="/output/root.raw",
            config="/output/config.raw",
            scratch="/output/scratch.raw",
            gpu_infra=None,
            kernel=str(kernel.resolve()),
            initrd=str(initrd.resolve()),
            cmdline=cmdline_path.read_text(encoding="ascii").strip(),
            firmware=environment["_firmware_path"],
        ),
        identity=GpuLaunchIdentity(
            process_name=(
                f"gpu-measure-{profile.profile_id}-{shape.shape_id}-platform"
            ),
            pidfile="/output/qemu.pid",
            logfile="/output/qemu.log",
            guest_cid=109,
            mac="52:54:00:12:34:56",
            tap="measurement",
        ),
        nvswitch_bdfs=nvswitch_bdfs,
        expected_guest_nvswitch_slots=switch_slots,
    )
    if qemu != expected_qemu:
        raise ValueError(
            "GPU predictor metadata differs from the shared platform "
            "topology builder"
        )
    # The dump runs the environment's predictor_cpu (the value the provenance publishes) as the
    # TD's vendor: chutes.guest.gpu_launch.PLATFORM_QEMU_PREDICTOR_DUMP_CPU.
    if qemu.get("cpu") != f"{environment['predictor_cpu']},vendor=GenuineIntel":
        raise ValueError(
            "GPU predictor metadata does not dump the environment's predictor CPU "
            "as GenuineIntel"
        )
    expected_direct = {
        "kernel": str(kernel.resolve()),
        "initrd": str(initrd.resolve()),
        "cmdline": cmdline_path.read_text(encoding="ascii").strip(),
    }
    if direct != expected_direct:
        raise ValueError(
            "GPU predictor metadata does not use the exact direct-boot artifacts"
        )


def build_gpu_platform_matrix(args: argparse.Namespace) -> dict[str, Any]:
    """Platform-only (profile x admitted shape) matrix for the v4 schema.

    No miner measurement is required or accepted, and inactive profiles contribute no entries.
    """

    contract = load_gpu_platform_profile_contract()
    required = (
        args.image,
        args.kernel,
        args.initrd,
        args.verity_roothash,
        args.gpu_rtmr3_platform,
        args.tdx_measure_binary,
        args.gpu_metadata_dir,
        args.gpu_launch_environments,
    )
    if any(path is None or not path.exists() for path in required):
        raise ValueError(
            "GPU prediction requires every artifact, metadata, and tool input"
        )
    base = args.image.with_suffix("")
    platform_cmdline = Path(f"{base}.tdx-cmdline.platform")
    if not platform_cmdline.is_file():
        raise ValueError(
            "platform GPU prediction requires the measured platform cmdline"
        )
    if Path(f"{base}.tdx-cmdline.miner").exists():
        raise ValueError("platform-only GPU prediction refuses a miner cmdline sidecar")
    roothash = args.verity_roothash.read_text(encoding="ascii").strip().lower()
    if not re.fullmatch(r"[0-9a-f]{64}", roothash):
        raise ValueError("GPU verity root hash must be lowercase sha256")
    runtime_rtmr3 = read_hex(args.gpu_rtmr3_platform, 96)
    active_profiles = tuple(
        profile for profile in contract.profiles if profile.status == "active"
    )
    if not active_profiles or not any(profile.shapes for profile in active_profiles):
        raise ValueError(
            "platform GPU prediction requires at least one active measured shape"
        )
    environments = _load_gpu_platform_environments(
        args.gpu_launch_environments,
        active_profiles,
    )
    expected_metadata = {
        f"{profile.profile_id}-{shape.shape_id}-platform.json"
        for profile in active_profiles
        for shape in profile.shapes
    }
    actual_metadata = {path.name for path in args.gpu_metadata_dir.glob("*.json")}
    if actual_metadata - expected_metadata:
        raise ValueError(
            "platform GPU prediction accepts only per-shape platform metadata; "
            f"unexpected: {sorted(actual_metadata - expected_metadata)}"
        )
    if expected_metadata - actual_metadata:
        raise ValueError(
            "platform GPU prediction is missing per-shape metadata: "
            f"{sorted(expected_metadata - actual_metadata)}"
        )
    # Every shape's metadata is validated before any tool runs.
    shapes = []
    shape_devices = []
    for profile in active_profiles:
        environment = environments[profile.profile_id]
        for shape in profile.shapes:
            metadata_path = (
                args.gpu_metadata_dir
                / f"{profile.profile_id}-{shape.shape_id}-platform.json"
            )
            try:
                metadata = json.loads(metadata_path.read_text(encoding="ascii"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(f"invalid GPU QEMU metadata: {metadata_path}") from exc
            _validate_gpu_platform_metadata(
                metadata,
                profile,
                shape,
                environment,
                metadata_path=metadata_path,
                kernel=args.kernel,
                initrd=args.initrd,
                cmdline_path=platform_cmdline,
            )
            shapes.append((profile, shape, environment, metadata_path))
            shape_devices.append(list(metadata["boot_config"]["qemu"]["devices"]))

    def predict(
        item: tuple[GpuPlatformProfile, GpuPlatformShape, dict[str, Any], Path],
    ) -> dict[str, Any]:
        profile, shape, environment, metadata_path = item
        predicted = run_tdx_measure(
            binary=args.tdx_measure_binary,
            metadata=metadata_path,
            patch_kernel=args.patch_kernel,
            distribution=environment["_distribution"],
            package_version=environment["qemu_package_version"],
        )
        return {
            "name": (
                f"gpu-baremetal-tdx-{args.version}-"
                f"{profile.profile_id}-{shape.shape_id}-platform"
            ),
            "profile_id": profile.profile_id,
            "shape_id": shape.shape_id,
            "management_mode": "platform",
            "values": measurement_values(predicted, runtime_rtmr3),
        }

    workers = gpu_dump_workers(shape_devices)
    print(
        f"GPU platform matrix: {len(shapes)} shapes, at most {workers} tdx-measure dump(s) at once",
        file=sys.stderr,
    )
    measurements = run_dump_matrix(
        shapes,
        predict,
        dump_environment=lambda item: (
            item[2]["_distribution"],
            item[2]["qemu_package_version"],
        ),
        workers=workers,
    )
    public_environments = [
        {
            key: value
            for key, value in environments[profile.profile_id].items()
            if not key.startswith("_")
        }
        for profile in active_profiles
    ]
    return {
        "schema_version": 4,
        "profile_contract_sha256": None,
        "platform_profile_contract_sha256": contract.digest_sha256,
        "artifacts": {
            "boot_mode": "direct",
            "root_mode": "dm-verity",
            "image_sha256": sha256_file(args.image),
            "kernel_sha256": sha256_file(args.kernel),
            "initrd_sha256": sha256_file(args.initrd),
            "cmdline_sha256": {"platform": sha256_file(platform_cmdline)},
            "verity_roothash": roothash,
            "kernel_measurement_mode": (
                "qemu-patched" if args.patch_kernel else "efi-image-as-is"
            ),
        },
        "launch_environments": public_environments,
        "measurements": measurements,
        "hardware_evidence": [],
    }


def build_owner_gpu_measurement(args: argparse.Namespace) -> dict[str, Any]:
    """Predict one owner artifact using the exact admitted physical GPU shape.

    Persistent disks are nonboot SCSI LUNs behind the scratch PCI endpoint,
    so the canonical zero-volume shape also measures every declared mount set.
    """
    for name in (
        "image",
        "firmware",
        "kernel",
        "initrd",
        "cmdline",
        "verity_roothash",
        "rtmr3",
        "tdx_measure_binary",
        "gpu_launch_environments",
    ):
        path = getattr(args, name)
        if path is None or not path.is_file():
            raise ValueError(f"required owner GPU artifact is missing: {name}")
    contract = load_gpu_platform_profile_contract()
    active = tuple(p for p in contract.profiles if p.status == "active")
    profile = contract.by_id(args.gpu_profile_id)
    if profile not in active:
        raise ValueError("owner GPU prediction requires an active physical profile")
    shape = profile.shape_for(args.gpu_shape_id)
    environments = _load_gpu_platform_environments(args.gpu_launch_environments, active)
    environment = environments[profile.profile_id]
    if sha256_file(args.firmware) != environment["firmware_sha256"]:
        raise ValueError("owner GPU firmware differs from the platform environment")
    cmdline = args.cmdline.read_text(encoding="ascii").strip()
    if not cmdline or [
        t for t in cmdline.split() if t.startswith("management_mode=")
    ] != ["management_mode=platform"]:
        raise ValueError("owner GPU cmdline must select only platform management")
    roothash = args.verity_roothash.read_text(encoding="ascii").strip().lower()
    if not re.fullmatch(r"[0-9a-f]{64}", roothash):
        raise ValueError("owner GPU verity root hash must be lowercase sha256")
    rtmr3 = read_hex(args.rtmr3, 96)
    work = args.work_dir.resolve() / f"gpu-{profile.profile_id}-{shape.shape_id}-owner"
    work.mkdir(parents=True, exist_ok=True)
    metadata_path = work / "metadata.json"
    metadata = {
        "boot_config": {
            "cpus": shape.vcpus,
            "memory": f"{shape.memory_mib}M",
            "bios": environment["_firmware_path"],
            "acpi_tables": str(metadata_path.with_suffix(".acpi-tables.bin")),
            "smbios_tables": str(metadata_path.with_suffix(".smbios-tables.bin")),
            "firmware_profile": "edk2-stable202605",
            "qemu": build_measurement_platform_gpu_qemu_shape(
                profile=profile,
                shape_id=shape.shape_id,
                gpu_bdfs=[f"0000:{i:02x}:00.0" for i in range(1, shape.gpu_count + 1)],
                gpu_numa_nodes=list(shape.gpu_numa_nodes),
                expected_guest_pci_slots=list(shape.guest_pci_slot_map),
                machine_type=environment["machine_type"],
                paths=GpuLaunchPaths(
                    image="/output/root.raw",
                    config="/output/config.raw",
                    scratch="/output/scratch.raw",
                    gpu_infra=None,
                    kernel=str(args.kernel.resolve()),
                    initrd=str(args.initrd.resolve()),
                    cmdline=cmdline,
                    firmware=environment["_firmware_path"],
                    owner_vm=True,
                ),
                identity=GpuLaunchIdentity(
                    process_name="gpu-owner-measure",
                    pidfile="/output/qemu.pid",
                    logfile="/output/qemu.log",
                    guest_cid=109,
                    mac="52:54:00:12:34:56",
                    tap="measurement",
                ),
                # A whole board's NVSwitches, as gpu-prediction-inputs.py names them.
                nvswitch_bdfs=[
                    f"0000:{shape.gpu_count + i:02x}:00.0"
                    for i in range(1, len(shape.guest_nvswitch_slot_map) + 1)
                ],
                expected_guest_nvswitch_slots=list(shape.guest_nvswitch_slot_map),
            ),
        },
        "direct": {
            "kernel": str(args.kernel.resolve()),
            "initrd": str(args.initrd.resolve()),
            "cmdline": cmdline,
        },
    }
    metadata_path.write_text(
        json.dumps(metadata, allow_nan=False, indent=2, sort_keys=True) + "\n"
    )
    predicted = run_tdx_measure(
        binary=args.tdx_measure_binary,
        metadata=metadata_path,
        patch_kernel=args.patch_kernel,
        distribution=environment["_distribution"],
        package_version=environment["qemu_package_version"],
    )
    return {
        "schema_version": 4,
        "profile_contract_sha256": None,
        "platform_profile_contract_sha256": contract.digest_sha256,
        "artifacts": {
            "boot_mode": "direct",
            "root_mode": "dm-verity",
            "image_sha256": sha256_file(args.image),
            "kernel_sha256": sha256_file(args.kernel),
            "initrd_sha256": sha256_file(args.initrd),
            "cmdline_sha256": {"platform": sha256_file(args.cmdline)},
            "verity_roothash": roothash,
            "kernel_measurement_mode": (
                "qemu-patched" if args.patch_kernel else "efi-image-as-is"
            ),
        },
        "launch_environments": [
            {k: v for k, v in environment.items() if not k.startswith("_")}
        ],
        "measurements": [
            {
                "name": f"gpu-owner-tdx-{args.version}-{profile.profile_id}-{shape.shape_id}",
                "profile_id": profile.profile_id,
                "shape_id": shape.shape_id,
                "management_mode": "platform",
                "values": measurement_values(predicted, rtmr3),
            }
        ],
        "hardware_evidence": [],
    }


def build_gpu_matrix(args: argparse.Namespace) -> dict[str, Any]:
    if getattr(args, "owner_vm", False):
        return build_owner_gpu_measurement(args)
    return build_gpu_platform_matrix(args)


MATRIX_WORKERS = 8


def dump_workers() -> int:
    """How many profiles may run side by side. Each builds the same ACPI dump image first. In Docker's
    containerd store every build gives that image a new ID and drops the one before, so a profile beside
    another finds its image gone: one at a time there."""
    try:
        found = subprocess.run(  # nosec B603 B607 - fixed arguments
            ["docker", "info", "--format", "{{json .DriverStatus}}"],
            check=False, capture_output=True, text=True, timeout=60,
        )
    except (OSError, subprocess.SubprocessError):
        return MATRIX_WORKERS
    return 1 if "io.containerd.snapshotter" in found.stdout else MATRIX_WORKERS


def run_profile_matrix(
    profiles: list[Any],
    predict: Callable[[Any], dict[str, Any]],
    workers: int = MATRIX_WORKERS,
) -> list[dict[str, Any]]:
    """Run ``predict`` for every profile and return the results in the profiles' order.

    The first profile runs alone because its ACPI dump builds or confirms the dump image; the rest
    run on at most ``workers`` threads. A failure cancels the profiles that have not started.
    """
    if not profiles:
        return []
    results = [predict(profiles[0])]
    rest = profiles[1:]
    if not rest:
        return results
    with ThreadPoolExecutor(max_workers=min(workers, len(rest))) as pool:
        futures = [pool.submit(predict, profile) for profile in rest]
        wait(futures, return_when=FIRST_EXCEPTION)
        if any(f.done() and f.exception() is not None for f in futures):
            for future in futures:
                future.cancel()
    failures = [
        future.exception()
        for future in futures
        if not future.cancelled() and future.exception() is not None
    ]
    if failures:
        raise failures[0]
    return results + [future.result() for future in futures]


# The vsock namespace mode for new network namespaces (Linux 7.0 and later).
VSOCK_CHILD_NS_MODE = Path("/proc/sys/net/vsock/child_ns_mode")


def gpu_dump_workers(devices_per_shape: list[list[str]]) -> int:
    """How many of these shapes' tdx-measure dumps may run at once on this host.

    vhost-vsock guest CIDs are host-wide (every GPU shape uses CID 109), so shapes with a vsock device
    run one at a time unless /proc/sys/net/vsock/child_ns_mode is "local"; the results are the same
    either way.
    """
    if not any(
        device.startswith("vhost-vsock-pci,")
        for devices in devices_per_shape
        for device in devices
    ):
        return MATRIX_WORKERS
    try:
        mode = VSOCK_CHILD_NS_MODE.read_text(encoding="ascii").strip()
    except (OSError, UnicodeDecodeError):
        return 1
    return MATRIX_WORKERS if mode == "local" else 1


def run_dump_matrix(
    items: list[Any],
    predict: Callable[[Any], dict[str, Any]],
    dump_environment: Callable[[Any], tuple[str, str]],
    workers: int = MATRIX_WORKERS,
) -> list[dict[str, Any]]:
    """Run ``predict`` for every item through ``run_profile_matrix``, one dump environment at a time.

    Each (distribution, QEMU package version) has its own ACPI dump image, so items are grouped by
    ``dump_environment`` and each group builds its image once. The results keep the items' order.
    """
    groups: dict[tuple[str, str], list[int]] = {}
    for index, item in enumerate(items):
        groups.setdefault(dump_environment(item), []).append(index)
    results: list[Any] = [None] * len(items)
    for indices in groups.values():
        group = run_profile_matrix([items[i] for i in indices], predict, workers)
        for index, result in zip(indices, group, strict=True):
            results[index] = result
    return results


def build_matrix(args: argparse.Namespace) -> dict[str, Any]:
    if args.role == "gpu":
        return build_gpu_matrix(args)
    contract = load_tdx_launch_contract()
    for path in (
        args.image,
        args.firmware,
        args.kernel,
        args.initrd,
        args.cmdline,
        args.rtmr3,
        args.tdx_measure_binary,
    ):
        if not path.is_file():
            raise ValueError(f"required artifact is missing: {path}")
    cmdline = args.cmdline.read_text().strip()
    if not cmdline:
        raise ValueError("TDX command-line artifact is empty")
    rtmr3 = read_hex(args.rtmr3, 96)
    profiles = (
        [contract.by_id(args.profile)] if args.profile else list(contract.profiles)
    )
    work_root = args.work_dir
    work_root.mkdir(parents=True, exist_ok=True)

    def predict(profile: TdxLaunchProfile) -> dict[str, Any]:
        profile_dir = work_root / f"{args.role}-{profile.profile_id}"
        profile_dir.mkdir(parents=True, exist_ok=True)
        metadata = metadata_document(
            contract=contract,
            profile=profile,
            role=args.role,
            firmware=args.firmware,
            kernel=args.kernel,
            initrd=args.initrd,
            cmdline=cmdline,
            work_dir=profile_dir,
            owner_vm=getattr(args, "owner_vm", False),
        )
        metadata_path = profile_dir / "metadata.json"
        metadata_path.write_text(
            json.dumps(metadata, allow_nan=False, indent=2, sort_keys=True) + "\n"
        )
        # The contract's exact QEMU build: tdx-measure's per-release default may be another upload of
        # the same upstream version.
        predicted = run_tdx_measure(
            binary=args.tdx_measure_binary,
            metadata=metadata_path,
            patch_kernel=args.patch_kernel,
            distribution=f"ubuntu:{contract.ubuntu_release}",
            package_version=contract.qemu_package_version,
        )
        return {
            "name": contract.measurement_name(
                role=args.role,
                version=args.version,
                profile_id=profile.profile_id,
            ),
            "profile_id": profile.profile_id,
            "vcpus": profile.vcpus,
            "memory_mib": profile.memory_mib,
            "values": measurement_values(predicted, rtmr3),
        }

    measurements = run_profile_matrix(profiles, predict, dump_workers())
    if args.verified_quote:
        if len(measurements) != 1:
            raise ValueError("--verified-quote requires exactly one --profile")
        observed = quote_measurements(args.verified_quote)
        predicted_values = measurements[0]["values"]["runtime_rtmrs"]
        predicted = {
            "mrtd": measurements[0]["values"]["mrtd"],
            **predicted_values,
        }
        mismatches = {
            key: {"predicted": predicted[key], "observed": observed[key]}
            for key in observed
            if predicted[key] != observed[key]
        }
        if mismatches:
            raise ValueError(
                "offline TDX prediction does not match the independently verified "
                f"quote: {json.dumps(mismatches, sort_keys=True)}"
            )
    return {
        "schema_version": 2,
        "launch_contract": {
            "boot_mode": "direct",
            "sha256": contract.digest_sha256,
            "qemu_binary_sha256": contract.qemu_binary_sha256,
            "qemu_package_version": contract.qemu_package_version,
            "machine_type": contract.machine_type,
            "firmware_sha256": sha256_file(args.firmware),
            "image_sha256": sha256_file(args.image),
            "kernel_sha256": sha256_file(args.kernel),
            "initrd_sha256": sha256_file(args.initrd),
            "cmdline_sha256": sha256_file(args.cmdline),
            "verity_roothash": args.verity_roothash.read_text().strip().lower(),
            "kernel_measurement_mode": (
                "qemu-patched" if args.patch_kernel else "efi-image-as-is"
            ),
        },
        "measurements": measurements,
    }


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--firmware", type=Path)
    parser.add_argument("--kernel", type=Path)
    parser.add_argument("--initrd", type=Path)
    parser.add_argument("--cmdline", type=Path)
    parser.add_argument("--verity-roothash", type=Path)
    parser.add_argument("--rtmr3", type=Path)
    parser.add_argument("--gpu-rtmr3-platform", type=Path)
    parser.add_argument("--tdx-measure-binary", type=Path)
    parser.add_argument("--gpu-metadata-dir", type=Path)
    parser.add_argument("--gpu-launch-environments", type=Path)
    parser.add_argument("--gpu-profile-id")
    parser.add_argument("--gpu-shape-id")
    parser.add_argument("--role", required=True, choices=("cpu", "storage", "gpu", "metadata"))
    parser.add_argument("--version", required=True)
    parser.add_argument("--profile")
    parser.add_argument("--owner-vm", action="store_true")
    parser.add_argument("--patch-kernel", action="store_true")
    parser.add_argument("--verified-quote", type=Path)
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv[1:])
    if args.owner_vm and args.role not in {"cpu", "gpu"}:
        parser.error("--owner-vm requires --role cpu or gpu")
    if (args.gpu_profile_id or args.gpu_shape_id) and not (
        args.role == "gpu" and args.owner_vm
    ):
        parser.error("GPU shape selectors require --role gpu --owner-vm")
    if args.role == "gpu" and args.owner_vm:
        required = (
            "image",
            "firmware",
            "kernel",
            "initrd",
            "cmdline",
            "verity_roothash",
            "rtmr3",
            "tdx_measure_binary",
            "gpu_launch_environments",
            "gpu_profile_id",
            "gpu_shape_id",
        )
        missing = [
            f"--{n.replace('_', '-')}" for n in required if getattr(args, n) is None
        ]
        if missing:
            parser.error(f"owner GPU prediction requires {', '.join(missing)}")
        if any(
            (
                args.profile,
                args.verified_quote,
                args.gpu_metadata_dir,
                args.gpu_rtmr3_platform,
            )
        ):
            parser.error(
                "owner GPU prediction uses exact owner artifacts and one platform shape"
            )
    elif args.role == "gpu":
        missing = [
            f"--{name.replace('_', '-')}"
            for name in (
                "image",
                "kernel",
                "initrd",
                "verity_roothash",
                "gpu_rtmr3_platform",
                "tdx_measure_binary",
                "gpu_metadata_dir",
                "gpu_launch_environments",
            )
            if getattr(args, name) is None
        ]
        if missing:
            parser.error(f"GPU prediction requires {', '.join(missing)}")
        if (
            args.firmware
            or args.cmdline
            or args.rtmr3
            or args.profile
            or args.verified_quote
        ):
            parser.error(
                "GPU prediction uses per-profile metadata/environments, not CPU profile inputs"
            )
    else:
        if (
            args.gpu_metadata_dir is not None
            or args.gpu_launch_environments is not None
            or args.gpu_rtmr3_platform is not None
        ):
            parser.error("GPU metadata/environment inputs are valid only for role=gpu")
        missing = [
            f"--{name.replace('_', '-')}"
            for name in (
                "image",
                "firmware",
                "kernel",
                "initrd",
                "cmdline",
                "verity_roothash",
                "rtmr3",
                "tdx_measure_binary",
            )
            if getattr(args, name) is None
        ]
        if missing:
            parser.error(f"CPU/storage prediction requires {', '.join(missing)}")
    if args.work_dir is None:
        args.work_dir = Path(
            tempfile.mkdtemp(prefix="chutes-tdx-measure-", dir=args.output.parent)
        )
    return args


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    document = build_matrix(args)
    payload = (
        json.dumps(
            document,
            allow_nan=False,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        )
        + "\n"
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(f".{args.output.name}.{os.getpid()}.tmp")
    temporary.write_text(payload)
    os.replace(temporary, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
