#!/usr/bin/env python3
"""The SEV-SNP platform-table predictor's driver.

It writes ``guest-tools/snp-platform-tables.<line>.json``. For every role and profile of the
SEV-SNP launch contract and every shape of an active profile of the SEV-SNP GPU document, it builds
the measurement shape (the live launch's device sections from the live argv builders, with the
predictor's substitutions), runs the SEV-SNP dump (``tdx-measure --snp-dump`` in one declared dump
image) with the checking firmware, folds the dumped fw_cfg blobs into the transcript ``T``, renders
each role's token and checks the 2033-byte sidecar-line budget.

``--mode record`` signs a build record of the document, ``--mode declare`` declares it from two equal
records of two distinct registry keys, and ``--mode check`` is its guard. The image pipelines read a
declared document's role section only through the guard (``--mode token``, ``declared_section``).
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import re
import struct
import subprocess  # nosec B404 - fixed argv invokes the operator-selected dump tool.
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
HOST_SCRIPTS = REPO_ROOT / "host-tools" / "scripts"
if str(HOST_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(HOST_SCRIPTS))
GUEST_SCRIPTS = Path(__file__).resolve().parent
if str(GUEST_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(GUEST_SCRIPTS))

import reproduction_contract as records  # noqa: E402
from chutes.guest import snp_profiles  # noqa: E402
from chutes.guest.gpu_launch import (  # noqa: E402
    PLATFORM_SNP_QEMU_PREDICTOR_CPU,
    GpuLaunchIdentity,
    GpuLaunchPaths,
    build_measurement_platform_gpu_qemu_shape,
)
from chutes.guest.gpu_tdx_profiles import (  # noqa: E402
    SNP_PLATFORM_PROFILE_PATH,
    load_gpu_platform_profile_contract,
)
from chutes.guest.machine import BOARD_GLOBALS, machine_option  # noqa: E402
from chutes.guest.qemu import (  # noqa: E402
    add_volumes,
    build_base_cmd_snp,
    build_network,
)

SCHEMA = "chutes.snp-platform-tables.v1"
INPUTS_SCHEMA = "chutes.snp-platform-tables-inputs.v1"
ARTIFACT = "snp-platform-tables"
ENFORCEMENT = "ovmf-fwcfg-transcript-v1"
NOT_DECLARED = "not-declared"
TOKEN_KEY = "chutes.platform_tables="
MEMBER_HEX = 96
MAX_MEMBERS = 16
# The firmware prepends ``initrd=initrd `` (14 bytes) and the kernel keeps 2047 of x86's
# 2048-byte command line, so a sidecar line (without its newline) is at most 2033 bytes.
LINE_BUDGET = 2033
PLATFORM_TABLES_PATH = REPO_ROOT / "guest-tools" / "snp-platform-tables.26.04.json"
# Chutes' own QEMU packages: the Ubuntu source package the dump image is built from for each, as in
# tdx-predict-measurements.py. A Chutes package changes no code that writes the ACPI tables.
DUMP_SOURCE_PACKAGES = {
    "1:10.2.1+ds-1ubuntu3.4+chutes2": "1:10.2.1+ds-1ubuntu3.2",
}
# The checked firmware variant each section predicts with (chute and storage: ``cpu``).
FIRMWARE = {"cpu": "OVMF.amdsev.fd", "gpu": "OVMF.amdsev.1g.fd"}
ROLES = snp_profiles.ROLES
# QEMU's BIOS linker/loader script (OvmfPkg/Include/IndustryStandard/QemuLoader.h).
LOADER_ENTRY_SIZE = 128
FNAME_SIZE = 56
LOADER_ALLOCATE = 1
LOADER_FILE = "etc/table-loader"
# The three fw_cfg blobs the SEV-SNP dump writes (Dockerfile.qemu-acpi-dump-snp, acpi.rs).
DUMP_FILES = {
    LOADER_FILE: "table-loader.bin",
    "etc/acpi/tables": "acpi-tables.bin",
    "etc/acpi/rsdp": "rsdp.bin",
}
DUMP_FIRMWARE_IN_CONTAINER = "/usr/share/ovmf/OVMF.fd"
# acpi.rs's named presets: the pci-bar-stub each pci-testdev preset of ``acpi_devices`` stands for
# in the dump (BAR0 and BAR4 of a GPU mode; BAR2 is its membar), with pci-testdev's identity.
PRESET_GPU_BARS = {
    "x-rtxpro6000se": ("0:64M:p64", "4:32M:p64"),
    "x-h200": ("0:16M:p64", "4:32M:p64"),
}
PRESET_NVSWITCH_MODE = "x-nvswitch-ls10"
PRESET_NVSWITCH_BARS = "0:32M:m64"
PRESET_IDENTITY = "vendor=0x1b36,device=0x0005,class=0x00ff"
PREDICTOR_MAC = "52:54:00:12:34:56"
PREDICTOR_GPU_TAP = "measurement"
# The measured command lines' worst case per section, for the line budget (the dm-verity
# export's grammar: the boot hardening tokens, the managed lockdown pair on CPU/storage lines,
# ``management_mode=platform efi=noruntime`` on the GPU line, a diagnostic console token).
HARDENING_TOKENS = ("panic=1", "systemd.import_credentials=no", "systemd.ssh_auto=no")
DIAGNOSTIC_CONSOLE = "console=ttyS0,115200n8"
_BASE_LINE = (
    "root=/dev/mapper/verity-root verity.roothash="
    + "f" * 64
    + " fastboot "
    + " ".join(HARDENING_TOKENS)
    + " ro"
)
WORST_CASE_BASE_LINES = {
    "chute": _BASE_LINE + " lockdown=integrity module.sig_enforce=1",
    "storage": _BASE_LINE + " lockdown=integrity module.sig_enforce=1",
    "gpu": _BASE_LINE + " management_mode=platform efi=noruntime",
}
_DECLARED_IMAGE_RE = re.compile(r"^[^@\s]+@sha256:[0-9a-f]{64}$")
_SHA384_RE = re.compile(r"^[0-9a-f]{96}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_TOP_LEVEL_KEYS = frozenset(
    {
        "schema",
        "version",
        "status",
        "firmware",
        "qemu",
        "contract_sha256",
        "roles",
        "records",
    }
)


class PlatformTablesError(ValueError):
    """A platform-table document, a dump or a prediction input is refused."""


# --- the transcript fold and the token (the Python reference; pinned by
# tests/fixtures/snp_platform_transcript_vectors_v1.json) ---


def fold(items: list[bytes]) -> str:
    """The transcript: ``T_0`` = 48 zero bytes, ``T_i = SHA-384(T_{i-1} || SHA-384(item_i))``."""

    transcript = bytes(48)
    for item in items:
        transcript = hashlib.sha384(transcript + hashlib.sha384(item).digest()).digest()
    return transcript.hex()


def loader_allocations(loader: bytes) -> list[str]:
    """The ``QEMU_LOADER_ALLOCATE`` file names of a loader script, in script order."""

    if not loader or len(loader) % LOADER_ENTRY_SIZE:
        raise PlatformTablesError(
            "etc/table-loader is empty or not a whole number of loader entries"
        )
    names = []
    for offset in range(0, len(loader), LOADER_ENTRY_SIZE):
        entry = loader[offset : offset + LOADER_ENTRY_SIZE]
        if struct.unpack_from("<I", entry)[0] == LOADER_ALLOCATE:
            raw = entry[4 : 4 + FNAME_SIZE].split(b"\0", 1)[0]
            try:
                names.append(raw.decode("ascii"))
            except UnicodeDecodeError as exc:
                raise PlatformTablesError(
                    "a loader ALLOCATE names a non-ASCII file"
                ) from exc
    return names


def transcript_items(blobs: dict[str, bytes]) -> list[bytes]:
    """The checking firmware's read order over one dump: the loader, then each ALLOCATE blob."""

    loader = blobs.get(LOADER_FILE)
    if loader is None:
        raise PlatformTablesError("the dump wrote no etc/table-loader")
    items = [loader]
    for name in loader_allocations(loader):
        if name == LOADER_FILE or name not in blobs:
            raise PlatformTablesError(
                f"the loader allocates {name!r}, which the SEV-SNP dump does not serve"
            )
        items.append(blobs[name])
    return items


def render_token(transcripts: list[str]) -> str:
    """The token of a set of transcripts (sorted, unique, 1-16 members)."""

    members = sorted(set(transcripts))
    if not 1 <= len(members) <= MAX_MEMBERS:
        raise PlatformTablesError(
            f"a platform-table token carries 1-{MAX_MEMBERS} members, got {len(members)}"
        )
    for member in members:
        if not _SHA384_RE.fullmatch(member):
            raise PlatformTablesError(
                "a platform-table member is 96 lowercase hex digits"
            )
    return TOKEN_KEY + ",".join(members)


def check_line_budget(line: str) -> str:
    """A measured sidecar line (without its newline) fits 2033 bytes."""

    size = len(line.encode("ascii"))
    if size > LINE_BUDGET:
        raise PlatformTablesError(
            f"a measured sidecar line of {size} bytes exceeds the {LINE_BUDGET}-byte budget "
            "(the firmware prepends initrd=initrd and the kernel keeps 2047 bytes)"
        )
    return line


def worst_case_line(section: str, token: str) -> str:
    """The longest measured line ``section`` can carry with ``token`` (console included)."""

    return " ".join((WORST_CASE_BASE_LINES[section], token, DIAGNOSTIC_CONSOLE))


# --- the measurement shapes --------------------------------------------------------------------


def _quiet(builder, *args, **kwargs):
    """Run a live argv builder without its operator-facing prints."""

    with contextlib.redirect_stdout(io.StringIO()):
        return builder(*args, **kwargs)


def _flag_values(argv: list[str], flag: str) -> list[str]:
    return [value for key, value in zip(argv, argv[1:]) if key == flag]


def live_device_sections(
    contract: snp_profiles.SnpLaunchContract, role: str
) -> tuple[list[str], list[str]]:
    """The live ``-device`` values (and drive ids) of one managed role, from the live builders.

    The volumes take the launch contract's formats (a raw volume's device carries ``num-queues=4``),
    the network the contract's queue count, the MAC the predictor's fixed one (ACPI-neutral).
    """

    devices = contract.role(role)
    formats = dict(devices.volumes)

    def volume(name: str) -> str:
        return f"/predictor/{name}.{formats[name]}"

    argv = _quiet(
        build_base_cmd_snp,
        mem="8192M",
        vcpus=1,
        process_name="snp-platform-tables",
        cpu_args=contract.cpu,
        firmware="/predictor/firmware",
        img_path=volume("root"),
        foreground=False,
        pidfile="/predictor/qemu.pid",
        logfile="/predictor/qemu.log",
        kernel="/predictor/vmlinuz",
        initrd="/predictor/initrd",
        append="",
        readonly_root=True,
        machine_type=contract.machine_type,
    )
    _quiet(
        build_network,
        argv,
        network_type=devices.network_type,
        net_iface="predictor0",
        ssh_port=10022,
        net_queues=devices.net_queues,
        mac=PREDICTOR_MAC,
    )
    add_volumes(
        argv,
        config_volume=volume("config"),
        cache_volume=volume("cache") if "cache" in formats else None,
        storage_volume=volume("scratch"),
    )
    drive_ids = [
        field.split("=", 1)[1]
        for drive in _flag_values(argv, "-drive")
        for field in drive.split(",")
        if field.startswith("id=")
    ]
    return _flag_values(argv, "-device"), drive_ids


def measurement_shape(
    contract: snp_profiles.SnpLaunchContract,
    role: str,
    profile: snp_profiles.SnpLaunchProfile,
) -> dict[str, Any]:
    """The SEV-SNP measurement shape (``QemuShape``) of one managed role and profile."""

    devices, drive_ids = live_device_sections(contract, role)
    drives = [
        f"file=/output/{drive_id}.raw,if=none,id={drive_id},format=raw"
        for drive_id in drive_ids
    ]
    return {
        "machine": machine_option(
            contract.machine_type,
            tee="sev-snp",
            measurement=True,
            memory_backend="ram0",
        ),
        "memory": profile.memory_arg,
        "smp": str(profile.vcpus),
        "cpu": contract.predictor_cpu,
        "accel": "tcg",
        "globals": list(BOARD_GLOBALS),
        "objects": [
            f"memory-backend-file,id=ram0,size={profile.memory_arg},"
            "mem-path=/output/guest-memory,reserve=off,discard-data=on"
        ],
        "numa": [],
        "drives": drives,
        "netdevs": ["hubport,id=n0,hubid=0"],
        "devices": devices,
        "fw_cfg": [],
        "smbios": [],
        "serial": "null",
    }


def gpu_measurement_shape(profile, shape, machine_type: str) -> dict[str, Any]:
    """The SEV-SNP measurement sections of one active GPU shape (the flat form)."""

    shape_document = build_measurement_platform_gpu_qemu_shape(
        profile=profile,
        shape_id=shape.shape_id,
        gpu_bdfs=[f"0000:{index:02x}:00.0" for index in range(1, shape.gpu_count + 1)],
        # A flat (SEV-SNP) shape pins no host-node layout.
        gpu_numa_nodes=(
            [0] * shape.gpu_count if shape.flat_form else list(shape.gpu_numa_nodes)
        ),
        expected_guest_pci_slots=list(shape.guest_pci_slot_map),
        machine_type=machine_type,
        paths=GpuLaunchPaths(
            image="/output/root.raw",
            config="/output/config.raw",
            scratch="/output/scratch.raw",
            gpu_infra=None,
            kernel="/output/vmlinuz",
            initrd="/output/initrd",
            cmdline="",
            firmware=DUMP_FIRMWARE_IN_CONTAINER,
        ),
        identity=GpuLaunchIdentity(
            process_name=f"snp-platform-tables-{shape.shape_id}",
            pidfile="/output/qemu.pid",
            logfile="/output/qemu.log",
            guest_cid=109,
            mac=PREDICTOR_MAC,
            tap=PREDICTOR_GPU_TAP,
        ),
    )
    return shape_document


def dump_device(device: str) -> str:
    """The ``-device`` the dump runs for one entry (``acpi.rs`` ``preset_bar_stub``).

    A pci-testdev preset becomes the pci-bar-stub it stands for; anything else is passed as is
    (tdx-measure checks the entries; this mirrors the argv only).
    """

    name, *fields = device.split(",")
    if name != "pci-testdev":
        return device
    properties = dict(field.split("=", 1) for field in fields if "=" in field)
    place = f"bus={properties.get('bus', '')},addr={properties.get('addr', '')}"
    for mode, (bar0, bar4) in PRESET_GPU_BARS.items():
        if properties.get(mode) == "on":
            membar = int(properties.get("membar", "0").removesuffix("M"))
            return (
                f"pci-bar-stub,{place},bars={bar0};2:{membar}M:p64;{bar4},"
                f"{PRESET_IDENTITY}"
            )
    if properties.get(PRESET_NVSWITCH_MODE) == "on":
        return f"pci-bar-stub,{place},bars={PRESET_NVSWITCH_BARS},{PRESET_IDENTITY}"
    return device


def dump_argv(shape: dict[str, Any]) -> list[str]:
    """The argv the SEV-SNP dump runs for ``shape`` (``acpi.rs`` ``build_qemu_args``' order)."""

    argv = [
        "-accel",
        shape["accel"],
        "-m",
        shape["memory"],
        "-smp",
        shape["smp"],
        "-cpu",
        shape["cpu"],
        "-no-reboot",
        "-nodefaults",
        "-vga",
        "none",
        "-nographic",
        "-bios",
        DUMP_FIRMWARE_IN_CONTAINER,
        "-machine",
        shape["machine"],
    ]
    for flag, key in (
        ("-global", "globals"),
        ("-object", "objects"),
        ("-numa", "numa"),
        ("-drive", "drives"),
        ("-netdev", "netdevs"),
    ):
        for value in shape[key]:
            argv.extend([flag, value])
    for value in shape.get("acpi_devices") or shape["devices"]:
        argv.extend(["-device", dump_device(value)])
    for flag, key in (("-fw_cfg", "fw_cfg"), ("-smbios", "smbios")):
        for value in shape[key]:
            argv.extend([flag, value])
    if shape.get("serial"):
        argv.extend(["-serial", shape["serial"]])
    return argv


# --- the inputs, the dump and the fold --------------------------------------------------------


def sha256_file(path: Path) -> str:
    return records.sha256_file(path)


def read_pin(root: Path, variant: str) -> str:
    """A committed firmware pin as read (``not-declared`` or 64 lowercase hex)."""

    pin = (root / "firmware" / f"{FIRMWARE[variant]}.sha256").read_text().strip()
    if pin != NOT_DECLARED and not _SHA256_RE.fullmatch(pin):
        raise PlatformTablesError(f"firmware pin of {FIRMWARE[variant]} is malformed")
    return pin


def require_firmware(root: Path, variant: str) -> Path:
    """The checking firmware of ``variant``, its bytes equal to its declared pin."""

    pin = read_pin(root, variant)
    if pin == NOT_DECLARED:
        raise PlatformTablesError(
            f"the firmware pin firmware/{FIRMWARE[variant]}.sha256 is not-declared "
            "(declared only by the release build step): no transcript is predicted before it"
        )
    path = root / "firmware" / FIRMWARE[variant]
    if not path.is_file() or sha256_file(path) != pin:
        raise PlatformTablesError(
            f"firmware/{FIRMWARE[variant]} does not match its declared pin"
        )
    return path


def require_declared_image(image: str) -> str:
    """The dump image is one declared digest, run by digest and never built."""

    if not isinstance(image, str) or not _DECLARED_IMAGE_RE.fullmatch(image):
        raise PlatformTablesError(
            "the SEV-SNP dump image must be one declared digest (<name>@sha256:<64 hex>)"
        )
    return image


def active_gpu_shapes(document_path: Path) -> tuple[Any, list[tuple[Any, Any]]]:
    """The tree's SEV-SNP GPU document and every shape of its active profiles."""

    load_gpu_platform_profile_contract.cache_clear()
    try:
        document = load_gpu_platform_profile_contract(document_path)
    finally:
        load_gpu_platform_profile_contract.cache_clear()
    if document.tee_type != "sev-snp":
        raise PlatformTablesError("the GPU document is not the SEV-SNP document")
    shapes = [
        (profile, shape)
        for profile in document.profiles
        if profile.status == "active"
        for shape in profile.shapes
    ]
    return document, shapes


def run_dump(
    *,
    tool: Path,
    shape: dict[str, Any],
    cpus: int,
    firmware: Path,
    work: Path,
    image: str,
    qemu_package_version: str,
) -> dict[str, bytes]:
    """One SEV-SNP dump through ``tdx-measure --snp-dump``; the three blobs by fw_cfg name."""

    work.mkdir(parents=True, exist_ok=True)
    metadata = work / "metadata.json"
    metadata.write_text(
        json.dumps(
            {
                "boot_config": {
                    "cpus": cpus,
                    "memory": shape["memory"],
                    "bios": str(firmware),
                    "acpi_tables": "acpi-tables.bin",
                    "qemu": shape,
                }
            },
            allow_nan=False,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    output = work / "dump"
    subprocess.run(  # nosec B603 - fixed argv, operator-selected tool
        [
            str(tool),
            str(metadata),
            "--snp-dump",
            str(output),
            "--snp-dump-image",
            require_declared_image(image),
            "--snp-qemu-version",
            DUMP_SOURCE_PACKAGES.get(qemu_package_version, qemu_package_version),
        ],
        check=True,
    )
    blobs = {}
    for name, filename in DUMP_FILES.items():
        path = output / filename
        if not path.is_file():
            raise PlatformTablesError(f"the SEV-SNP dump wrote no {filename}")
        blobs[name] = path.read_bytes()
    return blobs


def predict(
    *,
    root: Path,
    tool: Path,
    image: str,
    work: Path,
    gpu_document: Path,
    contract: snp_profiles.SnpLaunchContract | None = None,
) -> dict[str, Any]:
    """The document's body: every role x profile and every active GPU shape, folded and rendered."""

    contract = contract or snp_profiles.load()
    require_declared_image(image)
    cpu_firmware = require_firmware(root, "cpu")
    body: dict[str, Any] = {
        "schema": SCHEMA,
        "version": 1,
        "status": NOT_DECLARED,
        "firmware": {variant: read_pin(root, variant) for variant in ("cpu", "gpu")},
        "qemu": {
            "package_version": contract.qemu_package_version,
            "binary_sha256": contract.qemu_binary_sha256,
        },
        "contract_sha256": contract.sha256,
        "roles": {},
        "records": [],
    }
    for role in ROLES:
        transcripts = []
        for profile in contract.profiles:
            blobs = run_dump(
                tool=tool,
                shape=measurement_shape(contract, role, profile),
                cpus=profile.vcpus,
                firmware=cpu_firmware,
                work=work / f"{role}-{profile.profile_id}",
                image=image,
                qemu_package_version=contract.qemu_package_version,
            )
            transcripts.append(
                {
                    "id": profile.profile_id,
                    "vcpus": profile.vcpus,
                    "memory_mib": profile.memory_mib,
                    "sha384": fold(transcript_items(blobs)),
                }
            )
        token = render_token([item["sha384"] for item in transcripts])
        check_line_budget(worst_case_line(role, token))
        body["roles"][role] = {"transcripts": transcripts, "token": token}
    document, gpu_shapes = active_gpu_shapes(gpu_document)
    if gpu_shapes:
        if PLATFORM_SNP_QEMU_PREDICTOR_CPU != contract.predictor_cpu:
            raise PlatformTablesError(
                "the SEV-SNP GPU predictor CPU differs from the launch contract's"
            )
        gpu_firmware = require_firmware(root, "gpu")
        shapes = []
        for profile, shape in gpu_shapes:
            blobs = run_dump(
                tool=tool,
                shape=gpu_measurement_shape(profile, shape, contract.machine_type),
                cpus=shape.vcpus,
                firmware=gpu_firmware,
                work=work / f"gpu-{shape.shape_id}",
                image=image,
                qemu_package_version=contract.qemu_package_version,
            )
            shapes.append(
                {
                    "id": shape.shape_id,
                    "vcpus": shape.vcpus,
                    "memory_mib": shape.memory_mib,
                    "sha384": fold(transcript_items(blobs)),
                }
            )
        token = render_token([item["sha384"] for item in shapes])
        check_line_budget(worst_case_line("gpu", token))
        body["gpu"] = {
            "document_sha256": document.digest_sha256,
            "shapes": shapes,
            "token": token,
        }
    return body


# --- build records, declaration and guard ------------------------------------------------------


def body_sha256(document: dict[str, Any]) -> str:
    """``output_sha256``: the canonical body without ``status`` and ``records``."""

    return records.digest(
        {
            key: value
            for key, value in document.items()
            if key not in {"status", "records"}
        }
    )


def inputs_document(document: dict[str, Any], *, dump_image: str) -> dict[str, Any]:
    """The inputs a platform-table build record covers (``inputs_sha256`` is its canonical digest)."""

    inputs = {
        "schema": INPUTS_SCHEMA,
        "contract_sha256": document["contract_sha256"],
        "firmware": dict(document["firmware"]),
        "qemu": dict(document["qemu"]),
        "dump_image": require_declared_image(dump_image),
    }
    if "gpu" in document:
        inputs["gpu_document_sha256"] = document["gpu"]["document_sha256"]
    return inputs


def unsigned_record(document: dict[str, Any], *, dump_image: str) -> dict[str, Any]:
    return {
        "artifact": ARTIFACT,
        "inputs_sha256": records.artifact_inputs_sha256(
            inputs_document(document, dump_image=dump_image)
        ),
        "output_sha256": body_sha256(document),
    }


def verify_records(
    document: dict[str, Any],
    *,
    builder_keys: dict[str, dict] | None = None,
    dump_image: str | None = None,
) -> str:
    """Two valid, equal records of distinct (registered) keys over this very body."""

    pair = document.get("records")
    if not isinstance(pair, list) or len(pair) != 2:
        raise PlatformTablesError(
            "a declared platform-table document carries exactly two build records"
        )
    if dump_image is not None:
        records.verify_artifact_declaration(
            inputs_document(document, dump_image=dump_image),
            pair,
            artifact=ARTIFACT,
            builder_keys=builder_keys,
        )
    else:
        for record in pair:
            records.validate_artifact_build_record(record, artifact=ARTIFACT)
        left, right = pair
        if left["builder_public_key_sha256"] == right["builder_public_key_sha256"]:
            raise PlatformTablesError(
                "the two platform-table build records name one builder key"
            )
        for key in ("artifact", "inputs_sha256", "output_sha256"):
            if left[key] != right[key]:
                raise PlatformTablesError(
                    f"the two platform-table build records differ in {key}"
                )
        if builder_keys is not None:
            for record in pair:
                entry = builder_keys.get(record["builder_public_key_sha256"])
                if entry is None:
                    raise PlatformTablesError(
                        "a platform-table build record names a key outside the builder registry"
                    )
                records.verify_record_signature(
                    records.unsigned_artifact_record(record),
                    record["signature"],
                    entry["public_key_pem"],
                )
    output = pair[0]["output_sha256"]
    if output != body_sha256(document):
        raise PlatformTablesError(
            "the platform-table build records were made over another body"
        )
    return output


def declare(
    document: dict[str, Any],
    pair: list[dict[str, Any]],
    *,
    builder_keys: dict[str, dict],
    dump_image: str,
) -> dict[str, Any]:
    """The declared document: two equal records of two distinct registered keys, carried."""

    if builder_keys is None:
        raise PlatformTablesError(
            "declaring the platform-table document needs the builder registry "
            f"(--builder-keys or {records.BUILDER_KEYS_ENV})"
        )
    if document.get("status") != NOT_DECLARED or document.get("records") != []:
        raise PlatformTablesError(
            "the platform-table body is already declared or malformed"
        )
    declared = dict(document)
    declared["status"] = "declared"
    declared["records"] = sorted(
        (dict(record) for record in pair),
        key=lambda record: record["builder_public_key_sha256"],
    )
    verify_records(declared, builder_keys=builder_keys, dump_image=dump_image)
    return declared


def _transcripts(
    value: Any, expected: list[tuple[str, int, int]], what: str
) -> list[str]:
    if not isinstance(value, list) or len(value) != len(expected):
        raise PlatformTablesError(
            f"platform-table {what} must carry one transcript per shape"
        )
    members = []
    for item, (identifier, vcpus, memory_mib) in zip(value, expected):
        if not isinstance(item, dict) or set(item) != {
            "id",
            "vcpus",
            "memory_mib",
            "sha384",
        }:
            raise PlatformTablesError(
                f"platform-table {what} transcripts are {{id, vcpus, memory_mib, sha384}}"
            )
        if (item["id"], item["vcpus"], item["memory_mib"]) != (
            identifier,
            vcpus,
            memory_mib,
        ):
            raise PlatformTablesError(
                f"platform-table {what} transcripts differ from the committed shapes"
            )
        if not isinstance(item["sha384"], str) or not _SHA384_RE.fullmatch(
            item["sha384"]
        ):
            raise PlatformTablesError(
                f"platform-table {what} sha384 is 96 lowercase hex digits"
            )
        members.append(item["sha384"])
    return members


def check(
    document: dict[str, Any],
    *,
    root: Path = REPO_ROOT,
    gpu_document: Path = SNP_PLATFORM_PROFILE_PATH,
    contract: snp_profiles.SnpLaunchContract | None = None,
    builder_keys: dict[str, dict] | None = None,
    dump_image: str | None = None,
) -> str:
    """The document's guard; returns its status (``not-declared`` or ``declared``)."""

    contract = contract or snp_profiles.load()
    if not isinstance(document, dict):
        raise PlatformTablesError("the platform-table document must be an object")
    keys = set(document)
    if keys - {"gpu"} != _TOP_LEVEL_KEYS:
        raise PlatformTablesError(
            f"the platform-table document must contain exactly {sorted(_TOP_LEVEL_KEYS)} "
            "(and a gpu section)"
        )
    if document["schema"] != SCHEMA or (
        type(document["version"]) is not int or document["version"] != 1
    ):
        raise PlatformTablesError(
            f"the platform-table document is not {SCHEMA} version 1"
        )
    pins = {variant: read_pin(root, variant) for variant in ("cpu", "gpu")}
    if document["firmware"] != pins:
        raise PlatformTablesError(
            "the platform-table firmware differs from the committed firmware pins"
        )
    if document["qemu"] != {
        "package_version": contract.qemu_package_version,
        "binary_sha256": contract.qemu_binary_sha256,
    }:
        raise PlatformTablesError(
            "the platform-table qemu differs from the SEV-SNP launch contract's"
        )
    if document["contract_sha256"] != contract.sha256:
        raise PlatformTablesError(
            "the platform-table contract_sha256 differs from the SEV-SNP launch "
            "contract's bytes"
        )
    roles = document["roles"]
    if not isinstance(roles, dict) or set(roles) != set(ROLES):
        raise PlatformTablesError(
            f"the platform-table roles must be exactly {list(ROLES)}"
        )
    status = document["status"]
    if status == NOT_DECLARED:
        for role in ROLES:
            if roles[role] != {"transcripts": [], "token": NOT_DECLARED}:
                raise PlatformTablesError(
                    "an undeclared platform-table document carries no transcript and "
                    "no token"
                )
        if "gpu" in document or document["records"] != []:
            raise PlatformTablesError(
                "an undeclared platform-table document carries no gpu section and no "
                "records"
            )
        return status
    if status != "declared":
        raise PlatformTablesError(
            "the platform-table status is not-declared or declared"
        )
    if any(not _SHA256_RE.fullmatch(pin) for pin in pins.values()):
        raise PlatformTablesError(
            "a declared platform-table document names declared firmware pins only (the "
            "build step declares the checking firmware first)"
        )
    profiles = [(p.profile_id, p.vcpus, p.memory_mib) for p in contract.profiles]
    for role in ROLES:
        entry = roles[role]
        if not isinstance(entry, dict) or set(entry) != {"transcripts", "token"}:
            raise PlatformTablesError(
                f"platform-table role {role} is {{transcripts, token}}"
            )
        members = _transcripts(entry["transcripts"], profiles, f"role {role}")
        if entry["token"] != render_token(members):
            raise PlatformTablesError(
                f"platform-table role {role}'s token does not render its set"
            )
        check_line_budget(worst_case_line(role, entry["token"]))
    gpu_tree, gpu_shapes = active_gpu_shapes(gpu_document)
    if bool(gpu_shapes) != ("gpu" in document):
        raise PlatformTablesError(
            "the platform-table document carries a gpu section exactly when the tree's "
            "SEV-SNP GPU document has active shapes"
        )
    if gpu_shapes:
        gpu = document["gpu"]
        if not isinstance(gpu, dict) or set(gpu) != {
            "document_sha256",
            "shapes",
            "token",
        }:
            raise PlatformTablesError(
                "the platform-table gpu section is {document_sha256, shapes, token}"
            )
        if gpu["document_sha256"] != gpu_tree.digest_sha256:
            raise PlatformTablesError(
                "the platform-table gpu section was predicted for another SEV-SNP GPU "
                "document"
            )
        members = _transcripts(
            gpu["shapes"],
            [
                (shape.shape_id, shape.vcpus, shape.memory_mib)
                for _p, shape in gpu_shapes
            ],
            "gpu",
        )
        if gpu["token"] != render_token(members):
            raise PlatformTablesError(
                "the platform-table gpu token does not render its set"
            )
        check_line_budget(worst_case_line("gpu", gpu["token"]))
    verify_records(document, builder_keys=builder_keys, dump_image=dump_image)
    return status


# --- the readers: the dm-verity export and the launch contract ------------------------------


def role_section(
    document: dict[str, Any], role: str
) -> tuple[list[dict[str, Any]], str]:
    """One section's transcripts and token: ``chute``, ``storage`` or ``gpu``."""

    if role == "gpu":
        if "gpu" not in document:
            raise PlatformTablesError(
                "no SEV-SNP GPU shape is committed: no platform-table token"
            )
        return document["gpu"]["shapes"], document["gpu"]["token"]
    if role not in ROLES:
        raise PlatformTablesError(
            f"the platform-table document has no {role!r} section"
        )
    entry = document["roles"][role]
    return entry["transcripts"], entry["token"]


def declared_section(
    path: Path,
    role: str,
    *,
    root: Path = REPO_ROOT,
    gpu_document: Path = SNP_PLATFORM_PROFILE_PATH,
    builder_keys: dict[str, dict] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
    """The declared platform-table document at ``path`` (its guard passed) and one section of it.

    With ``builder_keys`` each record must also verify under a registered key; without them the
    committed declared document is trusted as part of the source tree, as every in-tree lock is.
    """

    document = json.loads(Path(path).read_text())
    status = check(
        document, root=root, gpu_document=gpu_document, builder_keys=builder_keys
    )
    if status != "declared":
        raise PlatformTablesError(
            f"platform-table document {path} is not-declared (declared only by the release "
            "build step): a managed SEV-SNP sidecar carries its platform-table token"
        )
    transcripts, token = role_section(document, role)
    return document, transcripts, token


# --- the command line ----------------------------------------------------------------------------


def _write(path: Path, document: dict[str, Any]) -> None:
    records.atomic_write(path, (json.dumps(document, indent=2) + "\n").encode("ascii"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--mode",
        choices=("predict", "record", "declare", "check", "token"),
        required=True,
    )
    parser.add_argument("--role", choices=("chute", "storage", "gpu"))
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    parser.add_argument("--file", type=Path, default=PLATFORM_TABLES_PATH)
    parser.add_argument("--gpu-document", type=Path, default=SNP_PLATFORM_PROFILE_PATH)
    parser.add_argument("--dump-tool", type=Path, help="the built tdx-measure binary")
    parser.add_argument(
        "--dump-image", help="the declared SEV-SNP dump image, <name>@sha256:<64 hex>"
    )
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--signing-key", type=Path)
    parser.add_argument("--builder-public-key", type=Path)
    parser.add_argument("--record", type=Path)
    parser.add_argument("--records", type=Path, nargs=2)
    parser.add_argument("--builder-keys", type=Path)
    args = parser.parse_args(argv)
    registry_path = records.builder_keys_path(args.builder_keys)
    registry = records.load_builder_keys(registry_path) if registry_path else None
    if args.mode == "token":
        if args.role is None:
            parser.error("--mode token needs --role")
        _document, _transcripts, token = declared_section(
            args.file,
            args.role,
            root=args.root,
            gpu_document=args.gpu_document,
            builder_keys=registry,
        )
        print(token)
        return 0
    if args.mode == "check":
        status = check(
            json.loads(args.file.read_text()),
            root=args.root,
            gpu_document=args.gpu_document,
            builder_keys=registry,
            dump_image=args.dump_image,
        )
        print(f"platform-table document {args.file}: {status}")
        return 0
    if args.mode == "declare":
        if args.records is None or args.output is None or args.dump_image is None:
            parser.error(
                "--mode declare needs --records A B, --dump-image and --output"
            )
        body = json.loads(args.file.read_text())
        pair = [json.loads(path.read_text()) for path in args.records]
        declared = declare(
            body, pair, builder_keys=registry, dump_image=args.dump_image
        )
        check(
            declared,
            root=args.root,
            gpu_document=args.gpu_document,
            builder_keys=registry,
            dump_image=args.dump_image,
        )
        _write(args.output, declared)
        return 0
    if args.dump_tool is None or args.dump_image is None or args.output is None:
        parser.error(f"--mode {args.mode} needs --dump-tool, --dump-image and --output")
    if args.mode == "record" and (
        args.signing_key is None
        or args.builder_public_key is None
        or args.record is None
    ):
        parser.error(
            "--mode record needs --signing-key, --builder-public-key and --record"
        )
    with tempfile.TemporaryDirectory(prefix="snp-platform-tables-") as scratch:
        body = predict(
            root=args.root,
            tool=args.dump_tool,
            image=args.dump_image,
            work=args.work_dir or Path(scratch),
            gpu_document=args.gpu_document,
        )
    _write(args.output, body)
    if args.mode == "record":
        signed = records.sign_artifact_record(
            unsigned_record(body, dump_image=args.dump_image),
            signing_key=args.signing_key,
            builder_public_key=args.builder_public_key,
        )
        _write(args.record, signed)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (
        PlatformTablesError,
        ValueError,
        OSError,
        subprocess.CalledProcessError,
    ) as exc:
        print(f"snp-platform-tables: {exc}", file=sys.stderr)
        sys.exit(1)
