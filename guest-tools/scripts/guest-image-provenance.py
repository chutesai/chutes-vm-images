#!/usr/bin/env python3
"""Generate and cosign canonical CPU-TEE guest-image provenance.

Bare-metal SNP measurements come from the offline per-vCPU matrix, bare-metal TDX measurements from
the offline direct-boot prediction, and GCP measurements only from the build's GCP prediction
(``--predicted-gcp-measurements``) and the reference build of the firmware index it names
(``--gce-firmware-index``); ``--captured-measurements`` is refused for GCP. This tool never fills
measurement values. The Chutes validator applies the same rules.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import stat

# Invoked without a shell and with each value in a distinct argv field.
import subprocess  # nosec B404
import sys
import tempfile
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
DIRECT_TDX_SCHEMA_VERSION = 2
# GCP SEV-SNP vTPM image identity (set version 2): PCR4 (shim, GRUB), PCR7 (Secure Boot state),
# PCR8 (GRUB commands, kernel cmdline with verity.roothash), PCR9 (kernel/initrd). The renderer
# reads it as PROVENANCE.GCP_SNP_VTPM_PCR_SET.
GCP_SNP_VTPM_PCR_SET = ("4", "7", "8", "9")
DIRECT_TDX_GPU_SCHEMA_VERSION = 3
DIRECT_TDX_GPU_SCHEMA_VERSION_V4 = 4
GPU_STATIC_QUALIFICATION_SCHEMA = "chutes.gpu-static-qualification"
GPU_STATIC_QUALIFICATION_VERSION = 1
GPU_STATIC_QUALIFICATION_PURPOSE = "target-bound-hardware-qualification"
GPU_MANAGEMENT_MODES = ("platform", "miner")
GPU_PLATFORM_MANAGEMENT_MODES = ("platform",)
# Bare-metal SEV-SNP GPU provenance, the per-workload platform stream.
DIRECT_SNP_GPU_SCHEMA_VERSION = 5
# SEV-SNP GPU hosts: Genoa only (Milan and Turin are not qualified).
SNP_GPU_PROCESSOR_MODELS = frozenset({"Genoa"})
SNP_GPU_FIRMWARE_FILENAME = "OVMF.amdsev.1g.fd"
SNP_GPU_PHYS_BITS = 48
# The SEV-SNP GPU guest's signed launch policy: the host launcher's PLATFORM_SNP_POLICY.
SNP_GPU_LAUNCH_POLICY = 0x30000
SNP_KERNEL_MEASUREMENT_MODE = "snp-kernel-hashes"
# The one token a gpu_debug_console build appends to the measured platform sidecar (boot output on
# the host serial log). Mirrors chutes_agent.gpu_boot_gate.
DEBUG_CONSOLE_TOKEN = "console=ttyS0,115200n8"
# GPU build_flags v2. The two diagnostics are derived from the build's artifacts (gpu_diagnostics),
# never caller-supplied; release provenance (v4/v5) requires both false.
GPU_DIAGNOSTIC_BUILD_FLAGS = ("gpu_debug_console", "gpu_guest_serial_journal")
GPU_BUILD_FLAG_KEYS = frozenset(
    {"debug_build", "debug_logging", *GPU_DIAGNOSTIC_BUILD_FLAGS}
)
# The sealed-root manifest beside every verity image (reconstruct-rootfs.py) and the
# gpu_guest_serial_journal drop-in it lists for a serial-journal build.
ROOTFS_MANIFEST_SCHEMA = "chutes.rootfs-manifest.v1"
SERIAL_JOURNAL_DROPIN = (
    "etc/systemd/journald.conf.d/99-zz-chutes-dev-serial-journal.conf"
)
GPU_DIAGNOSTIC_REFUSAL = (
    "GPU release provenance never describes a diagnostic image; use the static "
    "qualification"
)
# The build binding preimage, installed at /etc/chutes-gpu/build-binding.json. Release provenance
# (v4/v5) requires an overlay-free managed build: no ``extra_vars_sha256``, no ``owner_application``.
GPU_BUILD_BINDING_SCHEMA = "chutes.gpu-build-cache-binding"
GPU_BUILD_BINDING_REQUIRED_KEYS = frozenset(
    {"schema", "version", "source_manifest_sha256", "build_inputs_sha256"}
)
GPU_BUILD_BINDING_OPTIONAL_KEYS = frozenset({"extra_vars_sha256", "owner_application"})
GPU_BUILD_BINDING_ROOT_FILE = "etc/chutes-gpu/build-binding.json"
GPU_OVERLAY_REFUSAL = (
    "GPU release provenance exists only for an overlay-free managed build; this build's "
    "binding names an extra-vars overlay or an owner application (use the static "
    "qualification)"
)
# Copy of chutes_agent.gpu_boot_gate.CMDLINE_HARDENING_TOKENS (this script cannot import the agent;
# tests/unit/test_cmdline_hardening_contract.py checks the copy). They sit between ``fastboot`` and ``ro``.
CMDLINE_HARDENING_TOKENS = (
    "panic=1",
    "systemd.import_credentials=no",
    "systemd.ssh_auto=no",
)
# Every GPU platform sidecar carries ``efi=noruntime`` after ``management_mode=platform``; an
# SEV-SNP one then the platform-table token of its launch contract's ``platform_tables``.
EFI_NORUNTIME_TOKEN = "efi=noruntime"
PLATFORM_TABLES_KEY = "chutes.platform_tables="
PLATFORM_TABLES_ENFORCEMENT = "ovmf-fwcfg-transcript-v1"
PLATFORM_TABLES_MAX_MEMBERS = 16
# The firmware prepends ``initrd=initrd `` (14 bytes) to the 2047 bytes the kernel keeps.
PLATFORM_TABLES_LINE_BUDGET = 2033
_PLATFORM_TABLES_MEMBER_RE = re.compile(r"^[0-9a-f]{96}$")
# The managed CPU-family build identity (cpu-build-identity.py, <base>.build-identity.json); every
# CPU provenance (schema 1 and 2) embeds it as ``build_identity``. Owner (BYOVM) images have none.
CPU_BUILD_IDENTITY_SCHEMA = "chutes.cpu-build-identity"
CPU_BUILD_IDENTITY_KEYS = frozenset(
    {
        "schema",
        "version",
        "source",
        "build_inputs_sha256",
        "trust_anchors",
        "dev_identity",
    }
)
CPU_BUILD_SOURCE_KEYS = frozenset({"repository", "commit", "tree_clean"})
CPU_TRUST_ANCHOR_KEYS = frozenset(
    {
        "launch_public_key_id",
        "launch_public_key_sha256",
        "validator_ca_sha256",
        "cosign_public_key_sha256",
        "managed_control_url",
        "validator_ss58",
        "validator_socket_url",
        "validator_registry",
    }
)
# The sealed-root files the chutes-agent role bakes for the file anchors
# (roles/chutes-agent/tasks/main.yml); the origin file holds the origin plus one newline.
CPU_ANCHOR_ROOT_FILES = (
    ("launch_public_key_sha256", "etc/chutes-agent/validator-launch.pub"),
    ("validator_ca_sha256", "etc/chutes-agent/validator-ca.crt"),
    ("cosign_public_key_sha256", "etc/chutes-agent/cosign.pub"),
)
CPU_MANAGED_CONTROL_URL_FILE = "etc/chutes-agent/managed-control-url"
# The grammar the chutes-agent role asserts before baking each value.
CPU_TRUST_ANCHOR_GRAMMAR = (
    ("managed_control_url", re.compile(r"https://[A-Za-z0-9.-]+(?::[0-9]+)?")),
    ("validator_ss58", re.compile(r"5[1-9A-HJ-NP-Za-km-z]{47}")),
    ("validator_socket_url", re.compile(r"wss://[A-Za-z0-9.-]+(?::[0-9]+)?")),
    ("validator_registry", re.compile(r"[A-Za-z0-9.-]+(?::[0-9]+)?")),
)
SOURCE_COMMIT_RE = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
# source.repository is chutes-vm-images or sek8s (the name earlier releases record).
SOURCE_REPOSITORIES = ("chutes-vm-images", "sek8s")
REPO_ROOT = Path(__file__).resolve().parents[2]
HOST_SCRIPTS = REPO_ROOT / "host-tools" / "scripts"
if str(HOST_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(HOST_SCRIPTS))

from chutes.guest.gpu_tdx_profiles import (  # noqa: E402
    GpuPlatformProfileContract,
    GpuTdxLaunchContract,
    load_gpu_platform_profile_contract,
    load_gpu_platform_profile_contract_for_tee,
    load_gpu_tdx_launch_contract,
)


def _load_gpu_evidence_module():
    path = Path(__file__).with_name("gpu-evidence.py")
    spec = importlib.util.spec_from_file_location("_gpu_evidence", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load GPU evidence verifier from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GPU_EVIDENCE = _load_gpu_evidence_module()

TDX_LAUNCH_PROFILE_PATH = (
    Path(__file__).resolve().parents[2]
    / "host-tools"
    / "scripts"
    / "chutes"
    / "guest"
    / "tdx-launch-profiles.json"
)
HEX96_RE = re.compile(r"^[0-9A-F]{96}$")
HEX64_RE = re.compile(r"^[0-9A-F]{64}$")
VERSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]{0,127}$")

# Required on every schema-1 GCP document, refused on every other: the prediction's sha256 and the
# Google-endorsed reference build its literals come from.
GCP_PROVENANCE_KEYS = ("gcp_prediction_sha256", "gcp_firmware_reference")
GCP_FIRMWARE_REFERENCE_KEYS = {
    "tdx": frozenset({"uefi_sha384", "svn", "endorsement_sha256", "cfv_sha384"}),
    "sev-snp": frozenset({"uefi_sha384", "svn", "endorsement_sha256"}),
}
GCP_FIRMWARE_VALUE_KEYS = {
    "tdx": frozenset({"acceptance", "min_svn"}),
    "sev-snp": frozenset({"acceptance", "min_svn", "vcpus", "reference_svn"}),
}
GCP_RTMR0_TEMPLATE_KEYS = frozenset(
    {"profile_id", "profile_sha256", "before_cfv", "after_cfv"}
)
# An endorsed GCP TDX row may also carry the RTMR0 templates of its profile's ACPI host variants
# (``-acpi<n>``); RTMR0 is the row's template or one of these.
GCP_RTMR0_ALTERNATIVES_MAX = 8
_GCP_ACPI_VARIANT_RE = re.compile(r"^(.*)-acpi[0-9]{1,3}$")
GCP_FIRMWARE_ACCEPTANCES = ("endorsed", "exact")
# The endorsed SVN floor: every Google endorsement observed carries SVN 2.
GCP_FIRMWARE_SVN_FLOOR = 2
GCP_PREDICTION_SCHEMA = "chutes.gcp-measurement-prediction.v1"
GCE_FIRMWARE_INDEX_SCHEMA = "chutes.gce-firmware-index.v1"
# The managed predictor's posture (gcp-predict-measurements.py development_posture), and the identity
# binding only an owner-VM stage-0 prediction (owner-vm-stage0-gcp-predict.py) adds to it.
_MANAGED_GCP_POSTURE_KEYS = frozenset({"debug_build", "dev_identity", "posture"})
_STAGE0_GCP_POSTURE_BINDING = (
    "build_identity_kind",
    "build_identity_schema",
    "build_identity_sha256",
)
# The GCE AK security-flag tags 2-5, pinned numerically as observed
# (no public semantics); the capture cross-checks them against the Google-signed AK extension.
GCE_AK_SECURITY_FLAGS = {"2": True, "3": False, "4": False, "5": False}
# Optional on a GCP SEV-SNP row: the processor model (selects the AMD ARK), guest policy, VMPL and
# TCB floor its pin is bound to, signed with the row; each capture checks its live report against it.
GCP_SNP_PLATFORM_POLICY_KEY = "snp_platform_policy"
GCP_SNP_PLATFORM_POLICY_KEYS = frozenset(
    {"processor_model", "policy", "expected_vmpl", "min_tcb"}
)
# Milan (GCP N2D) or Genoa; never Turin here.
GCP_SNP_PLATFORM_PROCESSOR_MODELS = ("Milan", "Genoa")
# A sandbox GCP build's lower-layer mode, measured from the image's podman and signed at top level.
# Optional on a schema-1 GCP chute document, refused on every other.
SANDBOX_LOWER_LAYERS_KEY = "sandbox_lower_layers"
SANDBOX_LOWER_LAYERS_KEYS = frozenset({"mode", "podman_version", "supports_shifting"})
SANDBOX_LOWER_LAYER_MODES = ("idmapped_shared", "per_slot_copy")
SANDBOX_BUILD_LOWER_LAYERS_SCHEMA = "chutes.sandbox-build-lower-layers.v1"
SANDBOX_BUILD_LOWER_LAYERS_KEYS = SANDBOX_LOWER_LAYERS_KEYS | {
    "schema",
    "kernel_release",
}
_SANDBOX_BUILD_TEXT_RE = re.compile(r"^[0-9A-Za-z._+~:-]{1,64}$")
# A standard sandbox GCP build's measured gVisor runtime ({"gvisor": entry}), signed at top level.
# Optional on a sandbox GCP chute document (with sandbox_lower_layers), refused on every other.
SANDBOX_OCI_RUNTIMES_KEY = "sandbox_oci_runtimes"
SANDBOX_OCI_RUNTIME_NAMES = ("gvisor",)
SANDBOX_OCI_RUNTIME_ENTRY_KEYS = frozenset(
    {
        "binaries",
        "config_sha256",
        "exec_wrapper_sha256",
        "files_helper_sha256",
        "release",
        "seccomp_oci_sha256",
        "seccomp_profile_sha256",
        "tarball_sha256",
    }
)
SANDBOX_GVISOR_BINARIES = (
    "gvisor-bin/checkpointgofer",
    "gvisor-bin/gvisor-proc-umounter",
    "gvisor-bin/gvisor-sentry-prewarmer",
    "gvisor-bin/gvisor_sentry",
    "gvisor-bin/runsc-metric-server",
    "gvisor-bin/runsc-netgofer",
    "runsc",
)
_SANDBOX_GVISOR_RELEASE_RE = re.compile(r"^release-[0-9]{8}\.[0-9]{1,4}$")
_SANDBOX_SHIFTING_RE = re.compile(r"^[a-z0-9]{0,16}$")
SNP_MIN_TCB_KEYS = ("bootloader", "tee", "snp", "microcode")
SNP_POLICY_DEBUG_BIT = 19
_GCP_PROFILE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9.-]{0,63}$")
# A GCP TDX row with one data disk attached at create is named ``...-<n>vcpu-pd1`` and its RTMR0
# template uses the ``tdx-<machine type>-pd1`` profile; the name is the topology's only carrier.
GCP_TDX_TOPOLOGIES = ("pd1",)
# A GCP TDX provenance holds one topology's rows (``--gcp-topology pd1`` or none). ``all`` takes every
# row, each vCPU class once, and is valid only with SANDBOX_LOWER_LAYERS_KEY (sandbox builds).
GCP_ALL_TOPOLOGIES = "all"
_HEX96_LOWER_RE = re.compile(r"^[0-9a-f]{96}$")
_UINT32_MAX = 0xFFFFFFFF


def gcp_tdx_topology(name: str) -> str | None:
    """The disk topology a GCP TDX measurement or platform-profile name carries (``"pd1"`` for
    ``...-pd1``), or None for the boot disk alone."""
    return next(
        (topology for topology in GCP_TDX_TOPOLOGIES if name.endswith("-" + topology)),
        None,
    )


def gcp_tdx_acpi_base_profile_id(profile_id: str) -> str | None:
    """The platform profile an ACPI-variant profile id varies (``tdx-c3-standard-4-acpi3-pd1``:
    ``tdx-c3-standard-4-pd1``), or None for a profile id that names no ACPI variant."""
    topology = gcp_tdx_topology(profile_id)
    stem = profile_id[: -len(topology) - 1] if topology else profile_id
    match = _GCP_ACPI_VARIANT_RE.fullmatch(stem)
    if match is None:
        return None
    return match.group(1) + (f"-{topology}" if topology else "")


def _check_gcp_rtmr0_alternatives(
    template: dict[str, Any],
    alternatives: list[dict[str, Any]],
    cfv_sha384: str,
    path: str,
) -> None:
    """Each alternative is a template of an ACPI variant of the row template's profile, once, and
    evaluates (at the reference CFV) to another RTMR0 than the row's and than each other's.
    """
    model = _load_gcp_prediction_module()
    seen = {model.evaluate_rtmr0_template(template, cfv_sha384)}
    profiles = set()
    for index, alternative in enumerate(alternatives):
        if (
            gcp_tdx_acpi_base_profile_id(alternative["profile_id"])
            != template["profile_id"]
        ):
            raise ValueError(
                f"{path}[{index}]: its platform profile is not an ACPI variant of the row "
                "template's"
            )
        value = model.evaluate_rtmr0_template(alternative, cfv_sha384)
        if alternative["profile_id"] in profiles or value in seen:
            raise ValueError(f"{path}[{index}]: a repeated ACPI variant or RTMR0")
        profiles.add(alternative["profile_id"])
        seen.add(value)


def gcp_tdx_instance_topology(description: Any) -> str | None:
    """The disk topology of a GCP TDX instance from its ``instances describe`` disk set: None (the
    boot disk alone) or ``pd1`` (one persistent NVMe data disk, attached at create: a hot-attached
    disk is not in the boot's measured options)."""
    disks = description.get("disks") if isinstance(description, dict) else None
    if not isinstance(disks, list) or any(not isinstance(disk, dict) for disk in disks):
        raise ValueError("the GCP instance description carries no disks list")
    boot = [disk for disk in disks if disk.get("boot") is True]
    data = [disk for disk in disks if disk.get("boot") is not True]
    if len(boot) != 1:
        raise ValueError("the GCP instance description carries no single boot disk")
    if not data:
        return None
    if (
        len(data) == 1
        and data[0].get("type") == "PERSISTENT"
        and data[0].get("interface") == "NVME"
    ):
        return "pd1"
    raise ValueError(
        "the GCP TDX instance's disk set is no qualified topology (the boot disk alone, or pd1: "
        "one persistent NVMe data disk)"
    )


def _load_gcp_prediction_module():
    """The GCP prediction model (``gcp_prediction.py`` beside this tool): its RTMR0 template
    evaluator is the one the provenance self-checks use."""
    name = "_gcp_prediction_model"
    if name in sys.modules:
        return sys.modules[name]
    path = Path(__file__).with_name("gcp_prediction.py")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load the GCP prediction model from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def parse_bool(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized == "true":
        return True
    if normalized == "false":
        return False
    raise argparse.ArgumentTypeError("expected true or false")


def parse_vcpu_sizes(value: str) -> list[int]:
    try:
        sizes = [
            int(item.strip())
            for item in value.replace(" ", ",").split(",")
            if item.strip()
        ]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "vCPU sizes must be comma/space-separated integers"
        ) from exc
    if not sizes or sizes != sorted(set(sizes)) or any(size <= 0 for size in sizes):
        raise argparse.ArgumentTypeError(
            "vCPU sizes must be a sorted, unique, non-empty positive integer list"
        )
    return sizes


def validate_version(value: str) -> str:
    if not isinstance(value, str) or not VERSION_RE.fullmatch(value):
        raise ValueError("version is missing or invalid")
    return value


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as infile:
        for chunk in iter(lambda: infile.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_direct_boot_artifacts(
    image_path: Path, launch_contract: dict[str, Any]
) -> None:
    base = image_path.with_suffix("")
    artifacts = {
        "kernel_sha256": Path(f"{base}.vmlinuz"),
        "initrd_sha256": Path(f"{base}.initrd"),
        "cmdline_sha256": Path(f"{base}.tdx-cmdline"),
    }
    for contract_key, artifact in artifacts.items():
        if not artifact.is_file():
            raise ValueError(f"direct-boot artifact does not exist: {artifact}")
        actual = sha256_file(artifact)
        if actual != launch_contract[contract_key]:
            raise ValueError(
                f"{artifact}: sha256 does not match launch_contract.{contract_key} "
                f"(expected {launch_contract[contract_key]}, got {actual})"
            )


def validate_gpu_direct_boot_artifacts(
    image_path: Path,
    artifacts: dict[str, Any],
) -> None:
    """Require the exact shared artifacts and both measured GPU cmdlines."""

    base = image_path.with_suffix("")
    paths = {
        "kernel_sha256": Path(f"{base}.vmlinuz"),
        "initrd_sha256": Path(f"{base}.initrd"),
        "platform": Path(f"{base}.tdx-cmdline.platform"),
        "miner": Path(f"{base}.tdx-cmdline.miner"),
    }
    expected = {
        "kernel_sha256": artifacts["kernel_sha256"],
        "initrd_sha256": artifacts["initrd_sha256"],
        "platform": artifacts["cmdline_sha256"]["platform"],
        "miner": artifacts["cmdline_sha256"]["miner"],
    }
    for key, artifact in paths.items():
        if not artifact.is_file():
            raise ValueError(f"GPU direct-boot artifact does not exist: {artifact}")
        actual = sha256_file(artifact)
        if actual != expected[key]:
            raise ValueError(
                f"{artifact}: sha256 does not match signed GPU artifact contract "
                f"(expected {expected[key]}, got {actual})"
            )
    for mode, artifact in (("platform", paths["platform"]), ("miner", paths["miner"])):
        command_line = artifact.read_text(encoding="ascii").strip().split()
        expected_tokens = [
            "root=/dev/mapper/verity-root",
            f"verity.roothash={artifacts['verity_roothash']}",
            "fastboot",
            *CMDLINE_HARDENING_TOKENS,
            "ro",
            f"management_mode={mode}",
        ]
        if command_line != expected_tokens:
            raise ValueError(
                f"{artifact}: must contain exactly the immutable dm-verity contract "
                f"{' '.join(expected_tokens)}"
            )


def validate_gpu_platform_direct_boot_artifacts(
    image_path: Path,
    artifacts: dict[str, Any],
    *,
    platform_sidecar: str = "tdx-cmdline.platform",
    allow_debug_console: bool,
    platform_tables_token: str | None = None,
) -> None:
    """Require the exact shared artifacts and only the platform cmdline (a miner sidecar is refused).

    ``allow_debug_console`` is True only for the static qualification; release producers pass False.
    """

    base = image_path.with_suffix("")
    miner_cmdline = Path(f"{base}.tdx-cmdline.miner")
    if miner_cmdline.exists():
        raise ValueError(f"platform-only GPU artifact must not carry {miner_cmdline}")
    paths = {
        "kernel_sha256": Path(f"{base}.vmlinuz"),
        "initrd_sha256": Path(f"{base}.initrd"),
        "platform": Path(f"{base}.{platform_sidecar}"),
    }
    expected = {
        "kernel_sha256": artifacts["kernel_sha256"],
        "initrd_sha256": artifacts["initrd_sha256"],
        "platform": artifacts["cmdline_sha256"]["platform"],
    }
    for key, artifact in paths.items():
        if not artifact.is_file():
            raise ValueError(f"GPU direct-boot artifact does not exist: {artifact}")
        actual = sha256_file(artifact)
        if actual != expected[key]:
            raise ValueError(
                f"{artifact}: sha256 does not match signed GPU artifact contract "
                f"(expected {expected[key]}, got {actual})"
            )
    command_line = paths["platform"].read_text(encoding="ascii").strip().split()
    expected_tokens = _canonical_platform_tokens(
        artifacts["verity_roothash"],
        debug_console=False,
        platform_tables_token=platform_tables_token,
    )
    # Only the static qualification (allow_debug_console) accepts the one debug console token.
    allowed = [expected_tokens]
    if allow_debug_console:
        allowed.append([*expected_tokens, DEBUG_CONSOLE_TOKEN])
    if command_line not in allowed:
        raise ValueError(
            f"{paths['platform']}: must contain exactly the immutable dm-verity "
            f"contract {' '.join(expected_tokens)}"
            + ("" if allow_debug_console else " (release provenance: no console token)")
        )


def canonical_platform_cmdline_sha256(
    roothash: str,
    *,
    debug_console: bool = False,
    platform_tables_token: str | None = None,
) -> str:
    """The sha256 of the canonical GPU platform sidecar (the dm-verity role's sidecar printf).

    ``platform_tables_token`` is the SEV-SNP sidecar's token from its validated launch contract;
    ``None`` for a TDX sidecar.
    """

    _require_sha256(roothash, "verity_roothash")
    if not isinstance(debug_console, bool):
        raise ValueError("debug_console must be a boolean")
    tokens = _canonical_platform_tokens(
        roothash,
        debug_console=debug_console,
        platform_tables_token=platform_tables_token,
    )
    return hashlib.sha256((" ".join(tokens) + "\n").encode("ascii")).hexdigest()


def _canonical_platform_tokens(
    roothash: str, *, debug_console: bool, platform_tables_token: str | None = None
) -> list[str]:
    """The canonical GPU platform sidecar token list (the dm-verity printf's grammar)."""

    tokens = [
        "root=/dev/mapper/verity-root",
        f"verity.roothash={roothash}",
        "fastboot",
        *CMDLINE_HARDENING_TOKENS,
        "ro",
        "management_mode=platform",
        EFI_NORUNTIME_TOKEN,
    ]
    if platform_tables_token is not None:
        tokens.append(validate_platform_tables_token(platform_tables_token))
    if debug_console:
        tokens.append(DEBUG_CONSOLE_TOKEN)
    return tokens


def validate_platform_tables_token(token: Any) -> str:
    """One platform-table token: 1-16 strictly ascending 96-lowercase-hex members."""

    if not isinstance(token, str) or not token.startswith(PLATFORM_TABLES_KEY):
        raise ValueError("platform-table token must start with chutes.platform_tables=")
    members = token[len(PLATFORM_TABLES_KEY) :].split(",")
    if not 1 <= len(members) <= PLATFORM_TABLES_MAX_MEMBERS or any(
        not _PLATFORM_TABLES_MEMBER_RE.fullmatch(member) for member in members
    ):
        raise ValueError(
            "platform-table token must carry 1-16 members of 96 lowercase hex digits"
        )
    if any(left >= right for left, right in zip(members, members[1:])):
        raise ValueError("platform-table token members must be strictly ascending")
    return token


def render_platform_tables_token(transcripts: list[dict[str, Any]]) -> str:
    """The token of a transcript list (its distinct ``sha384`` values, ascending)."""

    return validate_platform_tables_token(
        PLATFORM_TABLES_KEY + ",".join(sorted({item["sha384"] for item in transcripts}))
    )


def validate_platform_tables(value: Any, contract: dict[str, Any]) -> dict[str, Any]:
    """The launch contract's ``platform_tables`` object.

    ``{enforcement, firmware_sha256, cmdline, transcripts, token}``: ``cmdline`` is the contract's
    measured command line and carries exactly ``token``, which renders the transcripts.
    """

    tables = _require_exact_keys(
        value,
        {"enforcement", "firmware_sha256", "cmdline", "transcripts", "token"},
        "SNP launch contract platform_tables",
    )
    if tables["enforcement"] != PLATFORM_TABLES_ENFORCEMENT:
        raise ValueError(
            f"SNP launch contract platform_tables enforcement is {PLATFORM_TABLES_ENFORCEMENT}"
        )
    if tables["firmware_sha256"] != contract["firmware_sha256"]:
        raise ValueError(
            "SNP launch contract platform_tables names another firmware than the contract"
        )
    cmdline = tables["cmdline"]
    # One printable-ASCII line of single-space-separated words; an empty field is refused.
    if (
        not isinstance(cmdline, str)
        or not cmdline
        or any(not 0x20 <= ord(character) < 0x7F for character in cmdline)
        or "" in cmdline.split(" ")
        or cmdline.strip() != cmdline
    ):
        raise ValueError(
            "SNP launch contract platform_tables cmdline must be one ASCII line"
        )
    if len(cmdline) > PLATFORM_TABLES_LINE_BUDGET:
        raise ValueError(
            f"SNP launch contract platform_tables cmdline exceeds {PLATFORM_TABLES_LINE_BUDGET} bytes"
        )
    if (
        hashlib.sha256((cmdline + "\n").encode("ascii")).hexdigest()
        != contract["cmdline_sha256"]
    ):
        raise ValueError(
            "SNP launch contract platform_tables cmdline is not the contract's cmdline"
        )
    transcripts = tables["transcripts"]
    if not isinstance(transcripts, list) or not transcripts:
        raise ValueError("SNP launch contract platform_tables carries no transcript")
    for index, item in enumerate(transcripts):
        item = _require_exact_keys(
            item,
            {"id", "vcpus", "memory_mib", "sha384"},
            f"SNP launch contract platform_tables.transcripts[{index}]",
        )
        if not isinstance(item["id"], str) or not item["id"]:
            raise ValueError("SNP launch contract transcript id must be named")
        for field in ("vcpus", "memory_mib"):
            if type(item[field]) is not int or item[field] < 1:
                raise ValueError(
                    f"SNP launch contract transcript {field} must be a positive integer"
                )
        if not isinstance(
            item["sha384"], str
        ) or not _PLATFORM_TABLES_MEMBER_RE.fullmatch(item["sha384"]):
            raise ValueError(
                "SNP launch contract transcript sha384 must be 96 lowercase hex digits"
            )
    ids = [item["id"] for item in transcripts]
    if ids != sorted(set(ids)):
        raise ValueError(
            "SNP launch contract platform_tables transcripts must be sorted by unique id"
        )
    if tables["token"] != render_platform_tables_token(transcripts):
        raise ValueError(
            "SNP launch contract platform_tables token does not render its transcripts"
        )
    named = [
        token
        for token in cmdline.split(" ")
        if token == PLATFORM_TABLES_KEY[:-1] or token.startswith(PLATFORM_TABLES_KEY)
    ]
    if named != [tables["token"]]:
        raise ValueError(
            "SNP launch contract platform_tables cmdline must carry exactly its token"
        )
    return tables


def load_rootfs_manifest_entries(image_path: Path) -> dict[str, dict[str, Any]]:
    """The sealed-root manifest ``<base>.rootfs-manifest.json`` beside an image, by path.

    Required and canonical (``chutes.rootfs-manifest.v1``, the deterministic-seal output);
    every entry names one unique relative path.
    """

    path = Path(f"{image_path.with_suffix('')}.rootfs-manifest.json")
    try:
        payload = path.read_bytes()
        document = json.loads(
            payload.decode("ascii"), object_pairs_hook=_reject_duplicate_keys
        )
    except FileNotFoundError as exc:
        raise ValueError(
            f"provenance requires the sealed-root manifest {path}"
        ) from exc
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{path}: sealed-root manifest is not JSON") from exc
    if (
        not isinstance(document, dict)
        or canonical_bytes(document) != payload
        or document.get("schema") != ROOTFS_MANIFEST_SCHEMA
        or document.get("version") != 1
        or not isinstance(document.get("entries"), list)
    ):
        raise ValueError(f"{path}: not a canonical {ROOTFS_MANIFEST_SCHEMA} document")
    entries: dict[str, dict[str, Any]] = {}
    for entry in document["entries"]:
        relative = entry.get("path") if isinstance(entry, dict) else None
        if (
            not isinstance(relative, str)
            or not relative
            or relative.startswith("/")
            or relative in entries
        ):
            raise ValueError(f"{path}: sealed-root manifest entry is invalid")
        entries[relative] = entry
    return entries


def gpu_diagnostics(image_path: Path, *, platform_sidecar: str) -> dict[str, bool]:
    """Derive the two GPU dev diagnostics from the build's own artifacts, never from a caller.

    Derivation only: ``validate_gpu_platform_direct_boot_artifacts`` checks the sidecar, and every
    producer runs both.
    """

    sidecar = Path(f"{image_path.with_suffix('')}.{platform_sidecar}")
    try:
        tokens = sidecar.read_text(encoding="ascii").strip().split()
    except (OSError, UnicodeDecodeError):
        tokens = []
    roots = [token for token in tokens if token.startswith("verity.roothash=")]
    roothash = roots[0].split("=", 1)[1] if len(roots) == 1 else ""
    # A malformed platform-table token only makes the console comparison false; the grammar check
    # refuses it.
    named = [token for token in tokens if token.startswith(PLATFORM_TABLES_KEY)]
    entries = load_rootfs_manifest_entries(image_path)
    try:
        canonical = (
            _canonical_platform_tokens(
                roothash,
                debug_console=True,
                platform_tables_token=named[0] if len(named) == 1 else None,
            )
            if re.fullmatch(r"[0-9a-f]{64}", roothash)
            else None
        )
    except ValueError:
        canonical = None
    return {
        "gpu_debug_console": canonical is not None and tokens == canonical,
        "gpu_guest_serial_journal": SERIAL_JOURNAL_DROPIN in entries,
    }


def load_gpu_build_binding(
    image_path: Path, *, source_manifest_sha256: str, build_inputs_sha256: str
) -> dict[str, Any]:
    """The build's canonical binding preimage ``<base>.build-binding.json`` beside an image.

    Its bytes must be the sealed root's ``/etc/chutes-gpu/build-binding.json`` and it must name this
    provenance's source manifest and build inputs; the overlay refusal is the release producers'.
    """

    path = Path(f"{image_path.with_suffix('')}.build-binding.json")
    try:
        payload = path.read_bytes()
    except FileNotFoundError as exc:
        raise ValueError(
            f"GPU release provenance requires the build-binding preimage {path}, which the "
            "build writes beside the image"
        ) from exc
    try:
        binding = json.loads(
            payload.decode("ascii"), object_pairs_hook=_reject_duplicate_keys
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{path}: build binding is not JSON") from exc
    if (
        not isinstance(binding, dict)
        or canonical_bytes(binding) != payload
        or not GPU_BUILD_BINDING_REQUIRED_KEYS <= set(binding)
        or set(binding)
        - GPU_BUILD_BINDING_REQUIRED_KEYS
        - GPU_BUILD_BINDING_OPTIONAL_KEYS
        or binding["schema"] != GPU_BUILD_BINDING_SCHEMA
        or type(binding["version"]) is not int
        or binding["version"] != 1
    ):
        raise ValueError(
            f"{path}: not a canonical {GPU_BUILD_BINDING_SCHEMA} v1 preimage"
        )
    entry = load_rootfs_manifest_entries(image_path).get(GPU_BUILD_BINDING_ROOT_FILE)
    if (
        entry is None
        or entry.get("type") != "file"
        or entry.get("sha256") != hashlib.sha256(payload).hexdigest()
    ):
        raise ValueError(
            f"{path}: the sealed root's /{GPU_BUILD_BINDING_ROOT_FILE} is not this "
            "build binding"
        )
    if (
        binding["source_manifest_sha256"] != source_manifest_sha256
        or binding["build_inputs_sha256"] != build_inputs_sha256
    ):
        raise ValueError(
            f"{path}: the build binding names another source manifest or build inputs"
        )
    return binding


def _require_overlay_free_gpu_build(
    image_path: Path, *, source_manifest_sha256: str, build_inputs_sha256: str
) -> None:
    binding = load_gpu_build_binding(
        image_path,
        source_manifest_sha256=source_manifest_sha256,
        build_inputs_sha256=build_inputs_sha256,
    )
    if set(binding) & GPU_BUILD_BINDING_OPTIONAL_KEYS:
        raise ValueError(GPU_OVERLAY_REFUSAL)


def _validate_gpu_build_flags(
    flags: Any, label: str, *, release: bool
) -> dict[str, bool]:
    """Exactly the four JSON booleans; release documents carry no diagnostic."""

    flags = _require_exact_keys(flags, set(GPU_BUILD_FLAG_KEYS), label)
    if any(not isinstance(flags[field], bool) for field in flags):
        raise ValueError(f"{label}: GPU build flags must be JSON booleans")
    if release and any(flags[field] for field in GPU_DIAGNOSTIC_BUILD_FLAGS):
        raise ValueError(f"{label}: {GPU_DIAGNOSTIC_REFUSAL}")
    return flags


def _require_canonical_platform_cmdline(
    artifacts: Any,
    label: str,
    *,
    debug_console: bool,
    platform_tables_token: str | None = None,
) -> None:
    """The signed platform sidecar digest is the canonical sidecar of the signed root
    (an SEV-SNP document's with its validated launch contract's platform-table token).
    """

    try:
        roothash = artifacts["verity_roothash"]
        platform = artifacts["cmdline_sha256"]["platform"]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"{label}: GPU artifacts name no platform cmdline") from exc
    if platform != canonical_platform_cmdline_sha256(
        roothash,
        debug_console=debug_console,
        platform_tables_token=platform_tables_token,
    ):
        raise ValueError(
            f"{label}: artifacts.cmdline_sha256.platform is not the canonical platform "
            "sidecar of artifacts.verity_roothash"
            + (" with the console token" if debug_console else "")
        )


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


def parse_matrix(path: Path) -> dict[int, str]:
    measurements: dict[int, str] = {}
    with path.open() as infile:
        for line_number, raw_line in enumerate(infile, start=1):
            line = raw_line.strip()
            if not line:
                continue
            if "\t" not in line or not line.startswith("vcpus="):
                raise ValueError(
                    f"{path}:{line_number}: expected 'vcpus=N<TAB>MEASUREMENT'"
                )
            head, value = line.split("\t", 1)
            try:
                vcpus = int(head.split("=", 1)[1])
            except (IndexError, ValueError) as exc:
                raise ValueError(f"{path}:{line_number}: invalid vCPU class") from exc
            measurement = value.strip().upper()
            if vcpus <= 0 or vcpus in measurements:
                raise ValueError(
                    f"{path}:{line_number}: invalid or duplicate vCPU class"
                )
            if not HEX96_RE.fullmatch(measurement):
                raise ValueError(
                    f"{path}:{line_number}: measurement must be 96 hex characters"
                )
            measurements[vcpus] = measurement
    if not measurements:
        raise ValueError(f"{path}: no measurements found")
    return measurements


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate captured-measurement key: {key}")
        result[key] = value
    return result


def _normalize_rtmrs(value: Any, path: str) -> dict[str, str]:
    if not isinstance(value, dict):
        raise ValueError(f"{path} must be an object")
    normalized: dict[str, str] = {}
    for key, digest in value.items():
        normalized_key = str(key).upper()
        if normalized_key in normalized:
            raise ValueError(f"{path} contains a duplicate {normalized_key} key")
        if not isinstance(digest, str):
            raise ValueError(f"{path} values must be 96 hex strings")
        normalized[normalized_key] = digest.upper()
    if set(normalized) != {"RTMR0", "RTMR1", "RTMR2", "RTMR3"}:
        raise ValueError(f"{path} must contain exactly RTMR0-3")
    if any(not HEX96_RE.fullmatch(digest) for digest in normalized.values()):
        raise ValueError(f"{path} values must be 96 hex characters")
    return {key: normalized[key] for key in ("RTMR0", "RTMR1", "RTMR2", "RTMR3")}


def _gcp_uint(value: Any, path: str, *, minimum: int) -> int:
    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or not minimum <= value <= _UINT32_MAX
    ):
        raise ValueError(f"{path} must be an integer in {minimum}..{_UINT32_MAX}")
    return value


def _normalize_gcp_firmware(value: Any, *, tee_type: str, path: str) -> dict[str, Any]:
    """A GCP row's signed ``gcp_firmware`` (the pin grammar's shape)."""
    if not isinstance(value, dict):
        raise ValueError(
            f"{path} is required on a GCP row (capture-sourced GCP rows are refused)"
        )
    _require_exact_keys(value, set(GCP_FIRMWARE_VALUE_KEYS[tee_type]), path)
    if value["acceptance"] not in GCP_FIRMWARE_ACCEPTANCES:
        raise ValueError(f"{path}.acceptance must be endorsed or exact")
    normalized = {
        "acceptance": value["acceptance"],
        "min_svn": _gcp_uint(
            value["min_svn"], f"{path}.min_svn", minimum=GCP_FIRMWARE_SVN_FLOOR
        ),
    }
    if tee_type == "sev-snp":
        normalized["vcpus"] = _gcp_uint(value["vcpus"], f"{path}.vcpus", minimum=2)
        normalized["reference_svn"] = _gcp_uint(
            value["reference_svn"],
            f"{path}.reference_svn",
            minimum=normalized["min_svn"],
        )
    return normalized


def _normalize_gcp_rtmr0_template(value: Any, path: str) -> dict[str, Any]:
    """An ``endorsed`` GCP TDX row's signed RTMR0 template."""
    _require_exact_keys(value, set(GCP_RTMR0_TEMPLATE_KEYS), path)
    if not isinstance(value["profile_id"], str) or not _GCP_PROFILE_ID_RE.fullmatch(
        value["profile_id"]
    ):
        raise ValueError(f"{path}.profile_id is invalid")
    _require_sha256(value["profile_sha256"], f"{path}.profile_sha256")
    after = value["after_cfv"]
    if not isinstance(after, list) or not 1 <= len(after) <= 32:
        raise ValueError(f"{path}.after_cfv must list 1..32 event digests")
    digests = [value["before_cfv"], *after]
    if any(not isinstance(digest, str) for digest in digests):
        raise ValueError(f"{path} digests must be 96 hex strings")
    upper = [digest.upper() for digest in digests]
    if any(not HEX96_RE.fullmatch(digest) for digest in upper):
        raise ValueError(f"{path} digests must be 96 hex characters")
    return {
        "profile_id": value["profile_id"],
        "profile_sha256": value["profile_sha256"],
        "before_cfv": upper[0],
        "after_cfv": upper[1:],
    }


def _snp_byte(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= 255


def normalize_snp_platform_policy(value: Any, path: str) -> dict[str, Any]:
    """A GCP SEV-SNP row's signed ``snp_platform_policy``: ``processor_model`` Milan or Genoa,
    ``policy`` a uint64 with the DEBUG bit (19) clear, ``expected_vmpl`` 0..3 and ``min_tcb``
    exactly the four SVN bytes 0..255."""
    _require_exact_keys(value, set(GCP_SNP_PLATFORM_POLICY_KEYS), path)
    if value["processor_model"] not in GCP_SNP_PLATFORM_PROCESSOR_MODELS:
        raise ValueError(
            f"{path}.processor_model must be one of {list(GCP_SNP_PLATFORM_PROCESSOR_MODELS)}"
        )
    policy = value["policy"]
    if (
        not isinstance(policy, int)
        or isinstance(policy, bool)
        or not 0 <= policy < 2**64
        or policy & (1 << SNP_POLICY_DEBUG_BIT)
    ):
        raise ValueError(
            f"{path}.policy must be a uint64 with the DEBUG bit ({SNP_POLICY_DEBUG_BIT}) clear"
        )
    vmpl = value["expected_vmpl"]
    if not isinstance(vmpl, int) or isinstance(vmpl, bool) or vmpl not in range(4):
        raise ValueError(f"{path}.expected_vmpl must be an integer 0..3")
    min_tcb = _require_exact_keys(
        value["min_tcb"], set(SNP_MIN_TCB_KEYS), f"{path}.min_tcb"
    )
    if any(not _snp_byte(min_tcb[key]) for key in SNP_MIN_TCB_KEYS):
        raise ValueError(f"{path}.min_tcb values must be integers 0..255")
    return {
        "processor_model": value["processor_model"],
        "policy": policy,
        "expected_vmpl": vmpl,
        "min_tcb": {key: min_tcb[key] for key in SNP_MIN_TCB_KEYS},
    }


def _normalize_values(
    value: Any, *, tee_type: str, provider: str, path: str
) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{path} must be an object")
    if tee_type == "tdx":
        expected = {"mrtd", "boot_rtmrs", "runtime_rtmrs"}
        firmware = None
        if provider == "gcp":
            firmware = _normalize_gcp_firmware(
                value.get("gcp_firmware"), tee_type="tdx", path=f"{path}.gcp_firmware"
            )
            expected.add("gcp_firmware")
            if firmware["acceptance"] == "endorsed":
                expected.add("gcp_rtmr0_template")
                if "gcp_rtmr0_alternatives" in value:
                    expected.add("gcp_rtmr0_alternatives")
        if set(value) != expected:
            if firmware is None:
                raise ValueError(
                    f"{path} must contain exactly mrtd, boot_rtmrs, and runtime_rtmrs"
                )
            raise ValueError(f"{path} must contain exactly {sorted(expected)}")
        raw_mrtd = value["mrtd"]
        if not isinstance(raw_mrtd, str):
            raise ValueError(f"{path}.mrtd must be a 96 hex string")
        mrtd = raw_mrtd.upper()
        if not HEX96_RE.fullmatch(mrtd):
            raise ValueError(f"{path}.mrtd must be 96 hex characters")
        normalized_tdx: dict[str, Any] = {
            "mrtd": mrtd,
            "boot_rtmrs": _normalize_rtmrs(value["boot_rtmrs"], f"{path}.boot_rtmrs"),
            "runtime_rtmrs": _normalize_rtmrs(
                value["runtime_rtmrs"], f"{path}.runtime_rtmrs"
            ),
        }
        if firmware is not None:
            normalized_tdx["gcp_firmware"] = firmware
            if "gcp_rtmr0_template" in expected:
                normalized_tdx["gcp_rtmr0_template"] = _normalize_gcp_rtmr0_template(
                    value["gcp_rtmr0_template"], f"{path}.gcp_rtmr0_template"
                )
            if "gcp_rtmr0_alternatives" in expected:
                alternatives = value["gcp_rtmr0_alternatives"]
                if (
                    not isinstance(alternatives, list)
                    or not 1 <= len(alternatives) <= GCP_RTMR0_ALTERNATIVES_MAX
                ):
                    raise ValueError(
                        f"{path}.gcp_rtmr0_alternatives must list 1.."
                        f"{GCP_RTMR0_ALTERNATIVES_MAX} RTMR0 templates"
                    )
                normalized_tdx["gcp_rtmr0_alternatives"] = [
                    _normalize_gcp_rtmr0_template(
                        item, f"{path}.gcp_rtmr0_alternatives[{index}]"
                    )
                    for index, item in enumerate(alternatives)
                ]
        return normalized_tdx

    expected = (
        {"measurement", "vtpm_pcrs", "vtpm_security_flags", "gcp_firmware"}
        if provider == "gcp"
        else {"measurement"}
    )
    if provider == "gcp" and "gcp_firmware" not in value:
        _normalize_gcp_firmware(None, tee_type="sev-snp", path=f"{path}.gcp_firmware")
    if provider == "gcp" and GCP_SNP_PLATFORM_POLICY_KEY in value:
        # Optional on a GCP SEV-SNP row, exact when present.
        expected.add(GCP_SNP_PLATFORM_POLICY_KEY)
    if set(value) != expected:
        raise ValueError(f"{path} must contain exactly {sorted(expected)}")
    measurement = str(value["measurement"]).upper()
    if not HEX96_RE.fullmatch(measurement):
        raise ValueError(f"{path}.measurement must be 96 hex characters")
    normalized: dict[str, Any] = {"measurement": measurement}
    if provider == "gcp":
        normalized["gcp_firmware"] = _normalize_gcp_firmware(
            value["gcp_firmware"], tee_type="sev-snp", path=f"{path}.gcp_firmware"
        )
        if GCP_SNP_PLATFORM_POLICY_KEY in expected:
            normalized[GCP_SNP_PLATFORM_POLICY_KEY] = normalize_snp_platform_policy(
                value[GCP_SNP_PLATFORM_POLICY_KEY],
                f"{path}.{GCP_SNP_PLATFORM_POLICY_KEY}",
            )
        raw_pcrs = value["vtpm_pcrs"]
        if not isinstance(raw_pcrs, dict):
            raise ValueError(f"{path}.vtpm_pcrs must be an object")
        indices = {str(key) for key in raw_pcrs}
        if indices != set(GCP_SNP_VTPM_PCR_SET) or len(indices) != len(raw_pcrs):
            missing = [index for index in GCP_SNP_VTPM_PCR_SET if index not in indices]
            unknown = sorted(indices - set(GCP_SNP_VTPM_PCR_SET))
            raise ValueError(
                f"{path}.vtpm_pcrs must contain exactly PCR4, PCR7, PCR8 and PCR9 "
                f"(missing {missing or 'none'}; unknown {unknown or 'none'})"
            )
        pcrs = {str(key): str(digest).upper() for key, digest in raw_pcrs.items()}
        if any(not HEX64_RE.fullmatch(digest) for digest in pcrs.values()):
            raise ValueError(f"{path}.vtpm_pcrs values must be 64 hex characters")
        normalized["vtpm_pcrs"] = {key: pcrs[key] for key in GCP_SNP_VTPM_PCR_SET}
        raw_flags = value["vtpm_security_flags"]
        if not isinstance(raw_flags, dict) or set(str(key) for key in raw_flags) != {
            "2",
            "3",
            "4",
            "5",
        }:
            raise ValueError(
                f"{path}.vtpm_security_flags must contain exactly tags 2, 3, 4, and 5"
            )
        flags = {str(key): flag for key, flag in raw_flags.items()}
        if any(not isinstance(flag, bool) for flag in flags.values()):
            raise ValueError(f"{path}.vtpm_security_flags values must be booleans")
        normalized["vtpm_security_flags"] = {
            key: flags[key] for key in ("2", "3", "4", "5")
        }
    return normalized


def load_captured_measurements(
    path: Path,
    *,
    tee_type: str,
    provider: str,
    role: str,
    version: str,
    required_vcpu_sizes: list[int] | tuple[int, ...] | None = None,
    require_vcpu_order: bool = False,
) -> list[dict[str, Any]]:
    if tee_type not in {"tdx", "sev-snp"}:
        raise ValueError("tee_type must be tdx or sev-snp")
    if provider not in {"bare-metal", "gcp"}:
        raise ValueError("provider must be bare-metal or gcp")
    if role not in {"chute", "storage", "metadata"}:
        raise ValueError("role must be chute, storage or metadata")
    validate_version(version)
    expected_sizes: list[int] | None = None
    if required_vcpu_sizes is not None:
        expected_sizes = list(required_vcpu_sizes)
        if (
            not expected_sizes
            or any(
                not isinstance(size, int) or isinstance(size, bool) or size <= 0
                for size in expected_sizes
            )
            or expected_sizes != sorted(set(expected_sizes))
        ):
            raise ValueError(
                "required_vcpu_sizes must be a sorted, unique, non-empty "
                "positive integer list"
            )

    with path.open() as infile:
        document = json.load(infile, object_pairs_hook=_reject_duplicate_keys)
    if not isinstance(document, dict) or set(document) != {"measurements"}:
        raise ValueError(f"{path}: root must contain exactly a measurements list")
    raw_measurements = document["measurements"]
    if not isinstance(raw_measurements, list) or not raw_measurements:
        raise ValueError(f"{path}: measurements must be a non-empty list")
    prefix = role if role in {"storage", "metadata"} else "cpu"
    provider_slug = "baremetal" if provider == "bare-metal" else "gcp"
    tee_slug = "snp" if tee_type == "sev-snp" else "tdx"
    if tee_type == "sev-snp":
        pattern = re.compile(
            rf"^{prefix}-{provider_slug}-{tee_slug}-[a-z0-9-]+-"
            rf"{re.escape(version)}-(\d+)vcpu$"
        )
    else:
        # A GCP TDX row may carry the pd1 disk topology in its name.
        topologies = "|".join(GCP_TDX_TOPOLOGIES) if provider == "gcp" else "(?!)"
        pattern = re.compile(
            rf"^{prefix}-{provider_slug}-{tee_slug}-"
            rf"{re.escape(version)}-(\d+)vcpu(?:-({topologies}))?$"
        )
    measurements: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    seen_vcpus: set[int] = set()
    for index, entry in enumerate(raw_measurements):
        path_label = f"{path}:measurements[{index}]"
        if not isinstance(entry, dict) or set(entry) != {"name", "vcpus", "values"}:
            raise ValueError(
                f"{path_label} must contain exactly name, vcpus, and values"
            )
        name = entry["name"]
        vcpus = entry["vcpus"]
        if not isinstance(name, str) or name in seen_names:
            raise ValueError(f"{path_label}.name is invalid or duplicated")
        match = pattern.fullmatch(name)
        if match is None or int(match.group(1)) != vcpus:
            raise ValueError(
                f"{path_label}.name does not encode the selected role/provider/TEE/version/vCPUs"
            )
        # Each vCPU class once; check_gcp_provenance enforces the one-topology rule.
        if (
            not isinstance(vcpus, int)
            or isinstance(vcpus, bool)
            or vcpus <= 0
            or vcpus in seen_vcpus
        ):
            raise ValueError(
                f"{path_label}.vcpus is invalid or duplicated (each vCPU class once, "
                "whatever its disk topology)"
            )
        measurements.append(
            {
                "name": name,
                "vcpus": vcpus,
                "values": _normalize_values(
                    entry["values"],
                    tee_type=tee_type,
                    provider=provider,
                    path=f"{path_label}.values",
                ),
            }
        )
        seen_names.add(name)
        seen_vcpus.add(vcpus)
    captured_sizes = [entry["vcpus"] for entry in measurements]
    if expected_sizes is not None:
        actual_sizes = captured_sizes if require_vcpu_order else sorted(captured_sizes)
        if actual_sizes != expected_sizes:
            qualifier = " classes/order" if require_vcpu_order else " classes"
            raise ValueError(
                f"{path}: captured measurement{qualifier} {captured_sizes} "
                f"do not exactly match required classes {expected_sizes}"
            )
    measurements.sort(key=lambda item: item["vcpus"])
    return measurements


def _validate_gcp_firmware_reference(
    value: Any, *, tee_type: str, path: str
) -> dict[str, Any]:
    """``gcp_firmware_reference``: exactly {uefi_sha384, svn, endorsement_sha256, cfv_sha384} on a
    TDX document, without ``cfv_sha384`` on a SEV-SNP document."""
    _require_exact_keys(value, set(GCP_FIRMWARE_REFERENCE_KEYS[tee_type]), path)
    if not isinstance(value["uefi_sha384"], str) or not _HEX96_LOWER_RE.fullmatch(
        value["uefi_sha384"]
    ):
        raise ValueError(f"{path}.uefi_sha384 must be 96 lowercase hex characters")
    _gcp_uint(value["svn"], f"{path}.svn", minimum=GCP_FIRMWARE_SVN_FLOOR)
    _require_sha256(value["endorsement_sha256"], f"{path}.endorsement_sha256")
    if tee_type == "tdx" and (
        not isinstance(value["cfv_sha384"], str)
        or not _HEX96_LOWER_RE.fullmatch(value["cfv_sha384"])
    ):
        raise ValueError(f"{path}.cfv_sha384 must be 96 lowercase hex characters")
    return value


def check_gcp_provenance(document: dict[str, Any], label: str = "provenance") -> None:
    """The GCP self-checks: the reference key set, ``min_svn`` at or below the reference SVN;
    SEV-SNP rows' ``vcpus`` and ``reference_svn``; a TDX row's boot and runtime RTMR0 equal and, on
    an ``endorsed`` row, the template at the reference CFV.
    """
    tee_type = document["tee_type"]
    _require_sha256(document["gcp_prediction_sha256"], f"{label}.gcp_prediction_sha256")
    if SANDBOX_LOWER_LAYERS_KEY in document:
        if document.get("role") != "chute":
            raise ValueError(
                f"{label}: {SANDBOX_LOWER_LAYERS_KEY} belongs to a sandbox chute provenance only"
            )
        validate_sandbox_lower_layers(
            document[SANDBOX_LOWER_LAYERS_KEY], f"{label}.{SANDBOX_LOWER_LAYERS_KEY}"
        )
    if SANDBOX_OCI_RUNTIMES_KEY in document:
        if SANDBOX_LOWER_LAYERS_KEY not in document:
            raise ValueError(
                f"{label}: {SANDBOX_OCI_RUNTIMES_KEY} belongs to a sandbox chute provenance "
                f"(with {SANDBOX_LOWER_LAYERS_KEY}) only"
            )
        validate_sandbox_oci_runtimes(
            document[SANDBOX_OCI_RUNTIMES_KEY], f"{label}.{SANDBOX_OCI_RUNTIMES_KEY}"
        )
    reference = _validate_gcp_firmware_reference(
        document["gcp_firmware_reference"],
        tee_type=tee_type,
        path=f"{label}.gcp_firmware_reference",
    )
    if tee_type == "tdx":
        # Each vCPU class once, each template over its own topology's profile; one topology unless the
        # sandbox block is present (GCP_ALL_TOPOLOGIES).
        vcpus = [entry["vcpus"] for entry in document["measurements"]]
        if len(set(vcpus)) != len(vcpus):
            raise ValueError(
                f"{label}: a GCP TDX provenance holds each vCPU class once, whatever its "
                "disk topology"
            )
        topologies = {
            gcp_tdx_topology(entry["name"]) for entry in document["measurements"]
        }
        if len(topologies) != 1 and SANDBOX_LOWER_LAYERS_KEY not in document:
            raise ValueError(
                f"{label}: a GCP TDX provenance holds one disk topology; pd1 rows have "
                "their own provenance"
            )
        for index, entry in enumerate(document["measurements"]):
            template = entry["values"].get("gcp_rtmr0_template")
            if template is not None and gcp_tdx_topology(
                template["profile_id"]
            ) != gcp_tdx_topology(entry["name"]):
                raise ValueError(
                    f"{label}.measurements[{index}]: the RTMR0 template's platform profile "
                    "is not the row's disk topology"
                )
            alternatives = entry["values"].get("gcp_rtmr0_alternatives")
            if alternatives is not None:
                _check_gcp_rtmr0_alternatives(
                    template,
                    alternatives,
                    reference["cfv_sha384"],
                    f"{label}.measurements[{index}].values.gcp_rtmr0_alternatives",
                )
    else:
        # One platform policy per provenance (the renderer applies one security policy per image), on
        # every row or on none, of the processor model the rows' names carry.
        policies = [
            entry["values"].get(GCP_SNP_PLATFORM_POLICY_KEY)
            for entry in document["measurements"]
        ]
        if any(policy != policies[0] for policy in policies):
            raise ValueError(
                f"{label}: every GCP SEV-SNP row carries the same snp_platform_policy, or none "
                "does"
            )
        if policies[0] is not None:
            slug = f"-gcp-snp-{policies[0]['processor_model'].lower()}-"
            for index, entry in enumerate(document["measurements"]):
                if slug not in entry["name"]:
                    raise ValueError(
                        f"{label}.measurements[{index}]: the row name does not carry the "
                        "snp_platform_policy's processor model"
                    )
    for index, entry in enumerate(document["measurements"]):
        path = f"{label}.measurements[{index}].values"
        values = entry["values"]
        firmware = values["gcp_firmware"]
        if firmware["min_svn"] > reference["svn"]:
            raise ValueError(
                f"{path}.gcp_firmware.min_svn exceeds the reference build's SVN"
            )
        if tee_type == "sev-snp":
            if firmware["vcpus"] != entry["vcpus"]:
                raise ValueError(
                    f"{path}.gcp_firmware.vcpus is not the row's vCPU count"
                )
            if firmware["reference_svn"] != reference["svn"]:
                raise ValueError(
                    f"{path}.gcp_firmware.reference_svn is not the reference build's SVN"
                )
            continue
        rtmr0 = values["boot_rtmrs"]["RTMR0"]
        if rtmr0 != values["runtime_rtmrs"]["RTMR0"]:
            raise ValueError(
                f"{path}: the boot and runtime RTMR0 differ on a GCP TDX row"
            )
        if firmware["acceptance"] == "endorsed":
            evaluated = _load_gcp_prediction_module().evaluate_rtmr0_template(
                values["gcp_rtmr0_template"], reference["cfv_sha384"]
            )
            if evaluated != rtmr0:
                raise ValueError(
                    f"{path}: RTMR0 is not the signed template at the reference build's CFV"
                )


def _canonical_json_file(path: Path, label: str) -> tuple[dict[str, Any], bytes]:
    """A document in the GCP predictor's canonical form (sorted keys, no whitespace, ASCII, no
    trailing newline, unlike this tool's own output), and its bytes.
    """
    payload = path.read_bytes()
    try:
        document = json.loads(
            payload.decode("ascii"), object_pairs_hook=_reject_duplicate_keys
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{path}: {label} is not JSON") from exc
    if not isinstance(document, dict) or payload != json.dumps(
        document,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("ascii"):
        raise ValueError(f"{path}: {label} is not canonical JSON")
    return document, payload


def load_predicted_gcp_measurements(
    prediction_path: Path,
    index_path: Path,
    *,
    tee_type: str,
    role: str,
    version: str,
    acceptance: str,
    debug_build: bool,
    dev_identity: bool | None = None,
    processor_model: str | None = None,
    topology: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Rows and the two GCP provenance keys from the build's prediction and its firmware index.

    The prediction's posture must be this build's and the managed predictor's (an owner-VM stage-0
    prediction is refused). ``topology`` selects one disk topology's rows; ``GCP_ALL_TOPOLOGIES``
    takes every row. A GCP value never comes from a capture.
    """
    if tee_type not in {"tdx", "sev-snp"}:
        raise ValueError("tee_type must be tdx or sev-snp")
    if topology not in (None, GCP_ALL_TOPOLOGIES) and (
        tee_type != "tdx" or topology not in GCP_TDX_TOPOLOGIES
    ):
        raise ValueError(
            f"--gcp-topology must be {GCP_ALL_TOPOLOGIES} or one of {GCP_TDX_TOPOLOGIES} "
            "(TDX-only)"
        )
    if acceptance not in GCP_FIRMWARE_ACCEPTANCES:
        raise ValueError("--gcp-firmware-acceptance must be endorsed or exact")
    validate_version(version)
    prediction, prediction_bytes = _canonical_json_file(
        prediction_path, "the GCP prediction"
    )
    index, index_bytes = _canonical_json_file(index_path, "the GCE firmware index")
    if (
        prediction.get("schema") != GCP_PREDICTION_SCHEMA
        or prediction.get("tee_type") != tee_type
    ):
        raise ValueError(
            f"{prediction_path}: not a {tee_type} {GCP_PREDICTION_SCHEMA} document"
        )
    if index.get("schema") != GCE_FIRMWARE_INDEX_SCHEMA:
        raise ValueError(f"{index_path}: not a {GCE_FIRMWARE_INDEX_SCHEMA} document")
    inputs = prediction.get("inputs")
    if not isinstance(inputs, dict) or inputs.get("firmware_index_sha256") != (
        hashlib.sha256(index_bytes).hexdigest()
    ):
        raise ValueError(
            "the firmware index is not the one the prediction was computed over"
        )
    posture = prediction.get("posture")
    if not isinstance(posture, dict) or posture.get("debug_build") is not debug_build:
        raise ValueError(
            "the prediction's debug_build posture differs from this build's"
        )
    if dev_identity is not None and posture.get("dev_identity") is not dev_identity:
        raise ValueError(
            "the prediction's dev_identity posture differs from the build-identity sidecar's"
        )
    # Exactly the managed predictor's posture keys and no stage-0 tool: an owner-VM stage-0
    # prediction (owner-vm-stage0-gcp-predict.py) is refused.
    stage0_marks = [
        f"posture.{name}" for name in _STAGE0_GCP_POSTURE_BINDING if name in posture
    ]
    if "owner_vm_stage0_predictor" in inputs:
        stage0_marks.append("inputs.owner_vm_stage0_predictor")
    if stage0_marks:
        raise ValueError(
            f"the prediction carries {', '.join(stage0_marks)}: the managed loader reads only managed "
            "predictions (an owner-VM stage-0 prediction is refused)"
        )
    if set(posture) != _MANAGED_GCP_POSTURE_KEYS:
        raise ValueError(
            f"the prediction's posture keys {sorted(posture)} are not exactly "
            f"{sorted(_MANAGED_GCP_POSTURE_KEYS)}: the managed loader reads only managed predictions"
        )
    reference = prediction.get("reference_build")
    if not isinstance(reference, dict):
        raise ValueError(f"{prediction_path}: the prediction names no reference build")
    builds = [
        build
        for build in index.get("builds") or []
        if isinstance(build, dict)
        and build.get("uefi_sha384") == reference.get("uefi_sha384")
    ]
    if len(builds) != 1:
        raise ValueError(
            "the firmware index does not list the prediction's reference build"
        )
    build = builds[0]
    entry = build.get("tdx" if tee_type == "tdx" else "snp")
    if not isinstance(entry, dict):
        raise ValueError(f"the reference build carries no {tee_type} endorsement entry")
    gcp_reference: dict[str, Any] = {
        "uefi_sha384": build["uefi_sha384"],
        "svn": entry["svn"],
        "endorsement_sha256": build["endorsement_sha256"],
    }
    if tee_type == "tdx":
        gcp_reference["cfv_sha384"] = build.get("cfv_sha384")
    _validate_gcp_firmware_reference(
        gcp_reference, tee_type=tee_type, path="the firmware index's reference build"
    )
    if reference != gcp_reference:
        raise ValueError(
            "the prediction's reference build differs from the firmware index's"
        )
    prefix = role if role in {"storage", "metadata"} else "cpu"
    rows = prediction.get("rows")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{prediction_path}: the prediction carries no rows")
    if tee_type == "tdx":
        mrtds = entry.get("mrtds")
        if (
            not isinstance(mrtds, list)
            or len(mrtds) != 1
            or not isinstance(mrtds[0], str)
        ):
            raise ValueError("the reference build must endorse exactly one TDX MRTD")
    elif not processor_model or not re.fullmatch(r"[A-Za-z0-9-]+", processor_model):
        raise ValueError("--processor-model is required for GCP SEV-SNP provenance")
    model = _load_gcp_prediction_module()
    measurements: list[dict[str, Any]] = []
    for index_in_rows, row in enumerate(rows):
        row_path = f"{prediction_path}: rows[{index_in_rows}]"
        vcpus = row.get("vcpus") if isinstance(row, dict) else None
        if not isinstance(vcpus, int) or isinstance(vcpus, bool) or vcpus <= 0:
            raise ValueError(f"{row_path} has no vCPU class")
        row_topology = row.get("topology")
        if row_topology is not None and (
            tee_type != "tdx" or row_topology not in GCP_TDX_TOPOLOGIES
        ):
            raise ValueError(f"{row_path} carries an unknown disk topology")
        if topology != GCP_ALL_TOPOLOGIES and row_topology != topology:
            continue
        firmware: dict[str, Any] = {
            "acceptance": acceptance,
            "min_svn": GCP_FIRMWARE_SVN_FLOOR,
        }
        if tee_type == "tdx":
            template = _normalize_gcp_rtmr0_template(
                row.get("rtmr0_template"), f"{row_path}.rtmr0_template"
            )
            if gcp_tdx_topology(template["profile_id"]) != row_topology:
                raise ValueError(
                    f"{row_path}: the RTMR0 template's platform profile is not the row's "
                    "disk topology"
                )
            reference_rtmr0 = model.evaluate_rtmr0_template(
                template, gcp_reference["cfv_sha384"]
            )
            # The literal RTMR0 (an exact row's only binding) must be the template at the reference
            # CFV; a build-time check, since the Chutes validator holds the prediction by digest.
            if row.get("rtmr0_reference") != reference_rtmr0:
                raise ValueError(
                    f"{row_path}: rtmr0_reference is not its rtmr0_template evaluated at the "
                    "firmware index's reference CFV"
                )
            boot = {
                "RTMR0": reference_rtmr0,
                "RTMR1": row.get("rtmr1"),
                "RTMR2": row.get("rtmr2"),
                "RTMR3": "0" * 96,
            }
            values: dict[str, Any] = {
                "mrtd": mrtds[0].upper(),
                "boot_rtmrs": boot,
                "runtime_rtmrs": {**boot, "RTMR3": row.get("rtmr3")},
                "gcp_firmware": firmware,
            }
            alternatives = row.get("rtmr0_alternatives")
            if acceptance == "endorsed":
                values["gcp_rtmr0_template"] = template
            if alternatives is not None and acceptance == "endorsed":
                # Each alternative's literal is its template at the reference CFV; an exact row has none.
                if not isinstance(alternatives, list) or any(
                    not isinstance(item, dict)
                    or set(item) != {"rtmr0_template", "rtmr0_reference"}
                    for item in alternatives
                ):
                    raise ValueError(
                        f"{row_path}.rtmr0_alternatives must list {{rtmr0_template, "
                        "rtmr0_reference}} objects"
                    )
                templates = []
                for alt_index, item in enumerate(alternatives):
                    alt_path = f"{row_path}.rtmr0_alternatives[{alt_index}]"
                    alt_template = _normalize_gcp_rtmr0_template(
                        item["rtmr0_template"], f"{alt_path}.rtmr0_template"
                    )
                    if item["rtmr0_reference"] != model.evaluate_rtmr0_template(
                        alt_template, gcp_reference["cfv_sha384"]
                    ):
                        raise ValueError(
                            f"{alt_path}: rtmr0_reference is not its rtmr0_template evaluated "
                            "at the firmware index's reference CFV"
                        )
                    templates.append(alt_template)
                values["gcp_rtmr0_alternatives"] = templates
            name = f"{prefix}-gcp-tdx-{version}-{vcpus}vcpu" + (
                f"-{row_topology}" if row_topology else ""
            )
        else:
            endorsed = entry.get("measurements")
            measurement = (
                endorsed.get(str(vcpus)) if isinstance(endorsed, dict) else None
            )
            if vcpus < 2 or not isinstance(measurement, str):
                raise ValueError(
                    f"{row_path}: the reference build endorses no measurement for {vcpus} "
                    "vCPUs (key 1 is Google's SVSM selector, never a row)"
                )
            pcr0 = row.get("pcr0")
            if pcr0 != {
                "rule": "gce-pcr0-v1",
                "technology": "sev-snp",
                "reference_svn": gcp_reference["svn"],
                "reference_value": model.gce_pcr0(gcp_reference["svn"], "sev-snp"),
            }:
                raise ValueError(
                    f"{row_path}: the PCR0 rule is not gce-pcr0-v1 at the reference build's SVN"
                )
            firmware.update(vcpus=vcpus, reference_svn=gcp_reference["svn"])
            values = {
                "measurement": measurement.upper(),
                "vtpm_pcrs": row.get("vtpm_pcrs"),
                "vtpm_security_flags": dict(GCE_AK_SECURITY_FLAGS),
                "gcp_firmware": firmware,
            }
            name = f"{prefix}-gcp-snp-{processor_model.lower()}-{version}-{vcpus}vcpu"
        measurements.append(
            {
                "name": name,
                "vcpus": vcpus,
                "values": _normalize_values(
                    values, tee_type=tee_type, provider="gcp", path=f"{name}.values"
                ),
            }
        )
    measurements.sort(key=lambda item: item["vcpus"])
    if not measurements:
        raise ValueError(
            f"{prediction_path}: the prediction carries no "
            f"{topology or 'boot-disk-only'} row"
        )
    if len({item["vcpus"] for item in measurements}) != len(measurements):
        raise ValueError(
            f"{prediction_path}: duplicated vCPU class (each vCPU class once, whatever its "
            "disk topology)"
        )
    keys = {
        "gcp_prediction_sha256": hashlib.sha256(prediction_bytes).hexdigest(),
        "gcp_firmware_reference": gcp_reference,
    }
    return measurements, keys


def _snp_policy_module():
    """chutes-attest's ``snp_policy`` (``src/chutes-attest`` beside this tree, as the capture tool
    loads it); imported only when a build writes the SNP platform policy."""
    source = Path(__file__).resolve().parents[2] / "src" / "chutes-attest"
    if source.is_dir() and str(source) not in sys.path:
        sys.path.insert(0, str(source))
    from chutes_attest import snp_policy

    return snp_policy


def snp_baseline_min_tcb(processor_model: str) -> dict[str, int]:
    """chutes-attest's code baseline TCB floor of a processor model (``SNP_PLATFORM_BASELINES``)."""
    if processor_model not in GCP_SNP_PLATFORM_PROCESSOR_MODELS:
        raise ValueError(
            f"the SNP platform policy's processor model must be one of "
            f"{list(GCP_SNP_PLATFORM_PROCESSOR_MODELS)}"
        )
    baseline = _snp_policy_module().SNP_PLATFORM_BASELINES[processor_model].min_tcb
    return {key: baseline[key] for key in SNP_MIN_TCB_KEYS}


def gcp_snp_platform_policy(
    *,
    processor_model: str | None,
    policy: int,
    expected_vmpl: int,
    min_tcb: dict[str, int] | None = None,
) -> dict[str, Any]:
    """A sandbox GCP SEV-SNP build's ``snp_platform_policy`` from its build inputs: processor model
    (Milan or Genoa), guest policy, VMPL and TCB floor (default: chutes-attest's baseline for the
    model). Finalize signs it with the provenance; each capture checks its live report against it.
    """
    if processor_model not in GCP_SNP_PLATFORM_PROCESSOR_MODELS:
        raise ValueError(
            f"the SNP platform policy's processor model (--processor-model) must be one of "
            f"{list(GCP_SNP_PLATFORM_PROCESSOR_MODELS)}"
        )
    return normalize_snp_platform_policy(
        {
            "processor_model": processor_model,
            "policy": policy,
            "expected_vmpl": expected_vmpl,
            "min_tcb": (
                snp_baseline_min_tcb(processor_model) if min_tcb is None else min_tcb
            ),
        },
        GCP_SNP_PLATFORM_POLICY_KEY,
    )


def with_gcp_snp_platform_policy(
    measurements: list[dict[str, Any]], policy: dict[str, Any]
) -> list[dict[str, Any]]:
    """The rows with ``values.snp_platform_policy`` set to ``policy`` (validated)."""
    block = normalize_snp_platform_policy(policy, GCP_SNP_PLATFORM_POLICY_KEY)
    return [
        {
            **row,
            "values": {**row["values"], GCP_SNP_PLATFORM_POLICY_KEY: dict(block)},
        }
        for row in measurements
    ]


def validate_sandbox_lower_layers(
    value: Any, path: str = SANDBOX_LOWER_LAYERS_KEY
) -> dict:
    """A sandbox GCP provenance's ``sandbox_lower_layers``: exactly ``mode``,
    ``podman_version`` and ``supports_shifting`` (podman's answer as the claim keeps it,
    lowercased; ``""`` when podman named none), the mode the answer gives (``idmapped_shared``
    for ``true`` only)."""
    block = _require_exact_keys(value, set(SANDBOX_LOWER_LAYERS_KEYS), path)
    shifting = block["supports_shifting"]
    if not isinstance(shifting, str) or not _SANDBOX_SHIFTING_RE.fullmatch(shifting):
        raise ValueError(f"{path}.supports_shifting is out of form")
    if not isinstance(
        block["podman_version"], str
    ) or not _SANDBOX_BUILD_TEXT_RE.fullmatch(block["podman_version"]):
        raise ValueError(f"{path}.podman_version is out of form")
    expected = "idmapped_shared" if shifting == "true" else "per_slot_copy"
    if block["mode"] not in SANDBOX_LOWER_LAYER_MODES or block["mode"] != expected:
        raise ValueError(
            f"{path}.mode must be the mode its supports_shifting answer gives ({expected})"
        )
    return {key: block[key] for key in sorted(SANDBOX_LOWER_LAYERS_KEYS)}


def load_sandbox_lower_layers(path: Path) -> dict:
    """``--sandbox-lower-layers``: the build's ``chutes.sandbox-build-lower-layers.v1`` record
    (canonical JSON, exactly its keys, a kernel release as podman reported it), and the provenance
    block it gives (``validate_sandbox_lower_layers``)."""
    payload = path.read_bytes()
    try:
        record = json.loads(
            payload.decode("ascii"), object_pairs_hook=_reject_duplicate_keys
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{path}: the lower-layer record is not JSON") from exc
    if not isinstance(record, dict) or canonical_bytes(record) != payload:
        raise ValueError(f"{path}: the lower-layer record is not canonical JSON")
    _require_exact_keys(record, set(SANDBOX_BUILD_LOWER_LAYERS_KEYS), str(path))
    if record["schema"] != SANDBOX_BUILD_LOWER_LAYERS_SCHEMA:
        raise ValueError(f"{path}: not a {SANDBOX_BUILD_LOWER_LAYERS_SCHEMA} record")
    if not isinstance(
        record["kernel_release"], str
    ) or not _SANDBOX_BUILD_TEXT_RE.fullmatch(record["kernel_release"]):
        raise ValueError(f"{path}: the record's kernel_release is out of form")
    return validate_sandbox_lower_layers(
        {key: record[key] for key in SANDBOX_LOWER_LAYERS_KEYS},
        f"{path}:{SANDBOX_LOWER_LAYERS_KEY}",
    )


def validate_sandbox_oci_runtimes(
    value: Any, path: str = SANDBOX_OCI_RUNTIMES_KEY
) -> dict:
    """A sandbox GCP provenance's ``sandbox_oci_runtimes``: exactly ``{"gvisor": entry}`` (runc is
    the image's own runtime, never listed), the entry the pinned release tag and sha256 digests."""
    block = _require_exact_keys(value, set(SANDBOX_OCI_RUNTIME_NAMES), path)
    out: dict[str, Any] = {}
    for name in SANDBOX_OCI_RUNTIME_NAMES:
        at = f"{path}.{name}"
        entry = _require_exact_keys(
            block[name], set(SANDBOX_OCI_RUNTIME_ENTRY_KEYS), at
        )
        release = entry["release"]
        if not isinstance(release, str) or not _SANDBOX_GVISOR_RELEASE_RE.fullmatch(
            release
        ):
            raise ValueError(f"{at}.release is a gVisor release tag release-YYYYMMDD.N")
        binaries = _require_exact_keys(
            entry["binaries"], set(SANDBOX_GVISOR_BINARIES), f"{at}.binaries"
        )
        for binary in SANDBOX_GVISOR_BINARIES:
            _require_sha256(binaries[binary], f"{at}.binaries[{binary}]")
        for key in sorted(SANDBOX_OCI_RUNTIME_ENTRY_KEYS - {"binaries", "release"}):
            _require_sha256(entry[key], f"{at}.{key}")
        out[name] = {
            **{key: entry[key] for key in sorted(SANDBOX_OCI_RUNTIME_ENTRY_KEYS)},
            "binaries": {key: binaries[key] for key in sorted(binaries)},
        }
    return out


def load_sandbox_oci_runtimes(path: Path) -> dict:
    """``--sandbox-oci-runtimes``: the build's ``{"gvisor": entry}`` record (canonical JSON, the
    block ``validate_sandbox_oci_runtimes`` checks)."""
    payload = path.read_bytes()
    try:
        record = json.loads(
            payload.decode("ascii"), object_pairs_hook=_reject_duplicate_keys
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{path}: the OCI runtime record is not JSON") from exc
    if not isinstance(record, dict) or canonical_bytes(record) != payload:
        raise ValueError(f"{path}: the OCI runtime record is not canonical JSON")
    return validate_sandbox_oci_runtimes(record, f"{path}:{SANDBOX_OCI_RUNTIMES_KEY}")


def parse_snp_policy(value: str) -> int:
    """``--snp-policy``: the guest policy, an integer or a 0x-prefixed integer (the capture tool's
    grammar)."""
    try:
        return int(value, 0)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "--snp-policy must be an integer or 0x-prefixed integer"
        ) from exc


def parse_min_tcb(value: str) -> dict[str, int]:
    """``bootloader=N,tee=N,snp=N,microcode=N`` (the capture tool's ``--min-tcb`` grammar)."""
    try:
        pairs = [part.split("=", 1) for part in value.split(",")]
        result = {key.strip(): int(level) for key, level in pairs}
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(
            "--snp-min-tcb must be comma-separated key=integer pairs"
        ) from exc
    if set(result) != set(SNP_MIN_TCB_KEYS) or len(pairs) != len(SNP_MIN_TCB_KEYS):
        raise argparse.ArgumentTypeError(
            f"--snp-min-tcb must name exactly {list(SNP_MIN_TCB_KEYS)}"
        )
    if any(not _snp_byte(level) for level in result.values()):
        raise argparse.ArgumentTypeError("--snp-min-tcb values must be 0..255")
    return {key: result[key] for key in SNP_MIN_TCB_KEYS}


def load_predicted_tdx_measurements(
    path: Path,
    *,
    role: str,
    version: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load the strict output of tdx-predict-measurements.py."""

    with path.open() as infile:
        document = json.load(infile, object_pairs_hook=_reject_duplicate_keys)
    if not isinstance(document, dict) or set(document) != {
        "schema_version",
        "launch_contract",
        "measurements",
    }:
        raise ValueError(
            f"{path}: predicted TDX root must contain exactly "
            "schema_version, launch_contract, and measurements"
        )
    if document["schema_version"] != DIRECT_TDX_SCHEMA_VERSION:
        raise ValueError(f"{path}: unsupported predicted TDX schema_version")
    launch_contract = document["launch_contract"]
    expected_contract_keys = {
        "boot_mode",
        "sha256",
        "qemu_binary_sha256",
        "qemu_package_version",
        "machine_type",
        "firmware_sha256",
        "image_sha256",
        "kernel_sha256",
        "initrd_sha256",
        "cmdline_sha256",
        "verity_roothash",
        "kernel_measurement_mode",
    }
    if (
        not isinstance(launch_contract, dict)
        or set(launch_contract) != expected_contract_keys
    ):
        raise ValueError(
            f"{path}: launch_contract must contain exactly {sorted(expected_contract_keys)}"
        )
    for digest_key in (
        "sha256",
        "qemu_binary_sha256",
        "firmware_sha256",
        "image_sha256",
        "kernel_sha256",
        "initrd_sha256",
        "cmdline_sha256",
        "verity_roothash",
    ):
        value = launch_contract[digest_key]
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
            raise ValueError(
                f"{path}: launch_contract.{digest_key} must be lowercase sha256"
            )
    if launch_contract["boot_mode"] != "direct":
        raise ValueError(f"{path}: TDX launch_contract boot_mode must be direct")
    if launch_contract["kernel_measurement_mode"] not in {
        "qemu-patched",
        "efi-image-as-is",
    }:
        raise ValueError(f"{path}: invalid kernel_measurement_mode")
    profile_document = json.loads(TDX_LAUNCH_PROFILE_PATH.read_text())
    profile_bytes = canonical_bytes(profile_document)
    if launch_contract["sha256"] != hashlib.sha256(profile_bytes).hexdigest():
        raise ValueError(
            f"{path}: launch contract digest does not match committed profiles"
        )
    for predicted_key, profile_key in (
        ("qemu_binary_sha256", "binary_sha256"),
        ("qemu_package_version", "package_version"),
        ("machine_type", "machine_type"),
    ):
        if launch_contract[predicted_key] != profile_document["qemu"][profile_key]:
            raise ValueError(
                f"{path}: launch_contract.{predicted_key} does not match committed profiles"
            )

    prefix = role if role in {"storage", "metadata"} else "cpu"
    pattern = re.compile(
        rf"^{prefix}-baremetal-tdx-{re.escape(version)}-"
        r"([1-9][0-9]*)vcpu-([1-9][0-9]*)g$"
    )
    raw_measurements = document["measurements"]
    if not isinstance(raw_measurements, list) or not raw_measurements:
        raise ValueError(f"{path}: measurements must be a non-empty list")
    measurements = []
    seen_names: set[str] = set()
    seen_profiles: set[str] = set()
    seen_shapes: set[tuple[int, int]] = set()
    for index, entry in enumerate(raw_measurements):
        label = f"{path}:measurements[{index}]"
        if not isinstance(entry, dict) or set(entry) != {
            "name",
            "profile_id",
            "vcpus",
            "memory_mib",
            "values",
        }:
            raise ValueError(
                f"{label} must contain exactly name, profile_id, vcpus, memory_mib, and values"
            )
        name = entry["name"]
        profile_id = entry["profile_id"]
        vcpus = entry["vcpus"]
        memory_mib = entry["memory_mib"]
        if not isinstance(name, str) or name in seen_names:
            raise ValueError(f"{label}.name is invalid or duplicated")
        if not isinstance(profile_id, str) or profile_id in seen_profiles:
            raise ValueError(f"{label}.profile_id is invalid or duplicated")
        if (
            not isinstance(vcpus, int)
            or isinstance(vcpus, bool)
            or vcpus <= 0
            or not isinstance(memory_mib, int)
            or isinstance(memory_mib, bool)
            or memory_mib <= 0
            or memory_mib % 1024
            or (vcpus, memory_mib) in seen_shapes
        ):
            raise ValueError(f"{label} has an invalid or duplicate launch shape")
        match = pattern.fullmatch(name)
        memory_gib = memory_mib // 1024
        if (
            match is None
            or int(match.group(1)) != vcpus
            or int(match.group(2)) != memory_gib
            or profile_id != f"{vcpus}vcpu-{memory_gib}g"
        ):
            raise ValueError(f"{label} identity does not encode its exact launch shape")
        measurements.append(
            {
                "name": name,
                "profile_id": profile_id,
                "vcpus": vcpus,
                "memory_mib": memory_mib,
                "values": _normalize_values(
                    entry["values"],
                    tee_type="tdx",
                    provider="bare-metal",
                    path=f"{label}.values",
                ),
            }
        )
        seen_names.add(name)
        seen_profiles.add(profile_id)
        seen_shapes.add((vcpus, memory_mib))
    expected_order = sorted(
        measurements, key=lambda entry: (entry["vcpus"], entry["memory_mib"])
    )
    if measurements != expected_order:
        raise ValueError(f"{path}: TDX profiles must be ordered by vCPU then memory")
    expected_profiles = [
        (entry["id"], entry["vcpus"], entry["memory_mib"])
        for entry in profile_document["profiles"]
    ]
    actual_profiles = [
        (entry["profile_id"], entry["vcpus"], entry["memory_mib"])
        for entry in measurements
    ]
    if actual_profiles != expected_profiles:
        raise ValueError(f"{path}: predicted TDX matrix is incomplete or reordered")
    mrtd_values: set[str] = set()
    runtime_rtmr3_values: set[str] = set()
    measurement_tuples: set[tuple[str, ...]] = set()
    for index, entry in enumerate(measurements):
        values = entry["values"]
        boot_rtmrs = values["boot_rtmrs"]
        runtime_rtmrs = values["runtime_rtmrs"]
        if boot_rtmrs["RTMR3"] != "0" * 96 or runtime_rtmrs["RTMR3"] == "0" * 96:
            raise ValueError(
                f"{path}:measurements[{index}] has an invalid RTMR3 transition"
            )
        if any(
            boot_rtmrs[register] != runtime_rtmrs[register]
            for register in ("RTMR0", "RTMR1", "RTMR2")
        ):
            raise ValueError(
                f"{path}:measurements[{index}] changes RTMR0/1/2 after boot"
            )
        measurement_tuple = (
            values["mrtd"],
            *(
                runtime_rtmrs[register]
                for register in ("RTMR0", "RTMR1", "RTMR2", "RTMR3")
            ),
        )
        if measurement_tuple in measurement_tuples:
            raise ValueError(
                f"{path}: direct-TDX profiles contain a duplicate measurement tuple"
            )
        measurement_tuples.add(measurement_tuple)
        mrtd_values.add(values["mrtd"])
        runtime_rtmr3_values.add(runtime_rtmrs["RTMR3"])
    if len(mrtd_values) != 1 or len(runtime_rtmr3_values) != 1:
        raise ValueError(
            f"{path}: direct-TDX profiles must share one MRTD and runtime RTMR3"
        )
    return measurements, launch_contract


def _require_exact_keys(value: Any, expected: set[str], path: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != expected:
        actual = set(value) if isinstance(value, dict) else set()
        raise ValueError(
            f"{path} must contain exactly {sorted(expected)} "
            f"(missing={sorted(expected - actual)}, unknown={sorted(actual - expected)})"
        )
    return value


def _require_sha256(value: Any, path: str, *, nullable: bool = False) -> None:
    if value is None and nullable:
        return
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError(f"{path} must be 64 lowercase hex characters")


def load_predicted_gpu_measurements(
    path: Path,
    *,
    version: str,
    contract: GpuTdxLaunchContract | None = None,
    require_hardware_evidence: bool = True,
) -> dict[str, Any]:
    """Load a complete externally produced GPU profile×mode matrix without inventing values."""

    validate_version(version)
    profile_contract = contract or load_gpu_tdx_launch_contract()
    with path.open(encoding="ascii") as infile:
        document = json.load(infile, object_pairs_hook=_reject_duplicate_keys)
    root = _require_exact_keys(
        document,
        {
            "schema_version",
            "profile_contract_sha256",
            "artifacts",
            "launch_environments",
            "measurements",
            "hardware_evidence",
        },
        str(path),
    )
    if root["schema_version"] != DIRECT_TDX_GPU_SCHEMA_VERSION:
        raise ValueError(f"{path}: unsupported GPU prediction schema_version")
    if root["profile_contract_sha256"] != profile_contract.digest_sha256:
        raise ValueError(
            f"{path}: GPU profile contract digest does not match committed profiles"
        )

    artifacts = _require_exact_keys(
        root["artifacts"],
        {
            "boot_mode",
            "root_mode",
            "image_sha256",
            "kernel_sha256",
            "initrd_sha256",
            "cmdline_sha256",
            "verity_roothash",
            "kernel_measurement_mode",
        },
        f"{path}:artifacts",
    )
    if artifacts["boot_mode"] != "direct" or artifacts["root_mode"] != "dm-verity":
        raise ValueError(f"{path}: GPU artifacts must bind direct boot and dm-verity")
    for key in ("image_sha256", "kernel_sha256", "initrd_sha256", "verity_roothash"):
        _require_sha256(artifacts[key], f"{path}:artifacts.{key}")
    cmdlines = _require_exact_keys(
        artifacts["cmdline_sha256"],
        set(GPU_MANAGEMENT_MODES),
        f"{path}:artifacts.cmdline_sha256",
    )
    for mode in GPU_MANAGEMENT_MODES:
        _require_sha256(cmdlines[mode], f"{path}:artifacts.cmdline_sha256.{mode}")
    if len(set(cmdlines.values())) != len(GPU_MANAGEMENT_MODES):
        raise ValueError(f"{path}: GPU management cmdline hashes must differ")
    if artifacts["kernel_measurement_mode"] not in {
        "qemu-patched",
        "efi-image-as-is",
    }:
        raise ValueError(f"{path}: invalid GPU kernel_measurement_mode")

    environments = root["launch_environments"]
    if not isinstance(environments, list) or len(environments) != len(
        profile_contract.profiles
    ):
        raise ValueError(f"{path}: launch_environments must cover every GPU profile")
    environment_keys = {
        "profile_id",
        "firmware_filename",
        "firmware_sha256",
        "qemu_binary",
        "qemu_binary_sha256",
        "qemu_package",
        "qemu_package_version",
        "machine_type",
        "cpu",
        "predictor_cpu",
    }
    for index, (profile, environment) in enumerate(
        zip(profile_contract.profiles, environments, strict=True)
    ):
        label = f"{path}:launch_environments[{index}]"
        environment = _require_exact_keys(environment, environment_keys, label)
        source = profile.document
        expected = {
            "profile_id": profile.profile_id,
            "firmware_filename": source["firmware"]["filename"],
            "qemu_binary": source["qemu"]["binary"],
            "qemu_package": source["qemu"]["package"],
            "qemu_package_version": source["qemu"]["package_version"],
            "machine_type": source["qemu"]["machine_type"],
            "cpu": source["qemu"]["cpu"],
            "predictor_cpu": source["qemu"]["predictor_cpu"],
        }
        if any(environment[field] != value for field, value in expected.items()):
            raise ValueError(f"{label}: launch environment contradicts the GPU profile")
        _require_sha256(environment["firmware_sha256"], f"{label}.firmware_sha256")
        _require_sha256(
            environment["qemu_binary_sha256"], f"{label}.qemu_binary_sha256"
        )

    expected_pairs = [
        (profile.profile_id, mode)
        for profile in profile_contract.profiles
        for mode in GPU_MANAGEMENT_MODES
    ]
    measurements = root["measurements"]
    if not isinstance(measurements, list) or len(measurements) != len(expected_pairs):
        raise ValueError(f"{path}: GPU measurement matrix is incomplete")
    seen_names: set[str] = set()
    seen_values: set[tuple[str, ...]] = set()
    profile_mode_rtmr3: dict[str, dict[str, str]] = {}
    for index, ((profile_id, mode), entry) in enumerate(
        zip(expected_pairs, measurements, strict=True)
    ):
        label = f"{path}:measurements[{index}]"
        entry = _require_exact_keys(
            entry,
            {"name", "profile_id", "management_mode", "values"},
            label,
        )
        expected_name = f"gpu-baremetal-tdx-{version}-{profile_id}-{mode}"
        if (
            entry["profile_id"] != profile_id
            or entry["management_mode"] != mode
            or entry["name"] != expected_name
            or entry["name"] in seen_names
        ):
            raise ValueError(
                f"{label}: identity does not match ordered profile/mode matrix"
            )
        values = _normalize_values(
            entry["values"],
            tee_type="tdx",
            provider="bare-metal",
            path=f"{label}.values",
        )
        boot_rtmrs = values["boot_rtmrs"]
        runtime_rtmrs = values["runtime_rtmrs"]
        if boot_rtmrs["RTMR3"] != "0" * 96 or runtime_rtmrs["RTMR3"] == "0" * 96:
            raise ValueError(f"{label}: invalid GPU RTMR3 transition")
        for register in ("RTMR0", "RTMR1", "RTMR2"):
            if boot_rtmrs[register] != runtime_rtmrs[register]:
                raise ValueError(f"{label}: {register} cannot change after boot")
        value_tuple = (
            values["mrtd"],
            *(
                runtime_rtmrs[register]
                for register in ("RTMR0", "RTMR1", "RTMR2", "RTMR3")
            ),
        )
        if value_tuple in seen_values:
            raise ValueError(f"{label}: duplicate GPU measurement tuple")
        seen_values.add(value_tuple)
        seen_names.add(entry["name"])
        profile_mode_rtmr3.setdefault(profile_id, {})[mode] = runtime_rtmrs["RTMR3"]
        entry["values"] = values
    if any(
        values.get("platform") == values.get("miner")
        for values in profile_mode_rtmr3.values()
    ):
        raise ValueError(
            f"{path}: platform and miner runtime RTMR3 values must differ per profile"
        )
    evidence = root["hardware_evidence"]
    if not require_hardware_evidence:
        if evidence != []:
            raise ValueError(
                f"{path}: unverified GPU prediction must not carry hardware evidence assertions"
            )
        return root
    if not isinstance(evidence, list) or len(evidence) != len(measurements):
        raise ValueError(f"{path}: GPU hardware evidence matrix is incomplete")
    for index, (measurement, item) in enumerate(
        zip(measurements, evidence, strict=True)
    ):
        label = f"{path}:hardware_evidence[{index}]"
        item = _require_exact_keys(
            item,
            {
                "measurement_name",
                "quote_sha256",
                "ccel_sha256",
                "ccel_replay_sha256",
            },
            label,
        )
        if item["measurement_name"] != measurement["name"]:
            raise ValueError(f"{label}: measurement identity is out of order")
        for field in ("quote_sha256", "ccel_sha256", "ccel_replay_sha256"):
            _require_sha256(item[field], f"{label}.{field}")
    return root


def _validate_gpu_platform_environment_entries(
    path: Path,
    environments: Any,
    profiles: list[Any],
) -> None:
    """The v4 platform launch-environment rules."""

    if not isinstance(environments, list) or len(environments) != len(profiles):
        raise ValueError(
            f"{path}: launch_environments must contain exactly one entry per "
            "active platform profile"
        )
    environment_keys = {
        "profile_id",
        "firmware_filename",
        "firmware_sha256",
        "qemu_binary",
        "qemu_binary_sha256",
        "qemu_package",
        "qemu_package_version",
        "machine_type",
        "cpu",
        "predictor_cpu",
    }
    for index, (profile, environment) in enumerate(
        zip(profiles, environments, strict=True)
    ):
        label = f"{path}:launch_environments[{index}]"
        environment = _require_exact_keys(environment, environment_keys, label)
        if environment["profile_id"] != profile.profile_id:
            raise ValueError(
                f"{label}: profile_id does not match the ordered platform contract"
            )
        for field in (
            "firmware_filename",
            "qemu_binary",
            "qemu_package",
            "qemu_package_version",
            "cpu",
            "predictor_cpu",
        ):
            if not isinstance(environment[field], str) or not environment[field]:
                raise ValueError(f"{label}.{field} must be a non-empty string")
        if not isinstance(environment["machine_type"], str) or not re.fullmatch(
            r"pc-q35-[0-9]+\.[0-9]+", environment["machine_type"]
        ):
            raise ValueError(f"{label}.machine_type must pin a versioned Q35 machine")
        _require_sha256(environment["firmware_sha256"], f"{label}.firmware_sha256")
        _require_sha256(
            environment["qemu_binary_sha256"], f"{label}.qemu_binary_sha256"
        )


def load_predicted_gpu_platform_measurements(
    path: Path,
    *,
    version: str,
    contract: GpuPlatformProfileContract | None = None,
    require_hardware_evidence: bool = True,
) -> dict[str, Any]:
    """Load the complete platform-only (profile x shape) v4 matrix.

    One platform cmdline digest, every profile x shape once with shape-keyed measurement names, and
    no platform-vs-miner RTMR3 rule (there is no miner counterpart).
    """

    validate_version(version)
    platform_contract = contract or load_gpu_platform_profile_contract()
    with path.open(encoding="ascii") as infile:
        document = json.load(infile, object_pairs_hook=_reject_duplicate_keys)
    root = _require_exact_keys(
        document,
        {
            "schema_version",
            "profile_contract_sha256",
            "platform_profile_contract_sha256",
            "artifacts",
            "launch_environments",
            "measurements",
            "hardware_evidence",
        },
        str(path),
    )
    if root["schema_version"] != DIRECT_TDX_GPU_SCHEMA_VERSION_V4:
        raise ValueError(f"{path}: unsupported GPU platform prediction schema_version")
    if root["profile_contract_sha256"] is not None:
        raise ValueError(
            f"{path}: platform-only GPU prediction must not carry the "
            "miner-mode profile contract"
        )
    if root["platform_profile_contract_sha256"] != platform_contract.digest_sha256:
        raise ValueError(
            f"{path}: GPU platform contract digest does not match committed profiles"
        )

    artifacts = _require_exact_keys(
        root["artifacts"],
        {
            "boot_mode",
            "root_mode",
            "image_sha256",
            "kernel_sha256",
            "initrd_sha256",
            "cmdline_sha256",
            "verity_roothash",
            "kernel_measurement_mode",
        },
        f"{path}:artifacts",
    )
    if artifacts["boot_mode"] != "direct" or artifacts["root_mode"] != "dm-verity":
        raise ValueError(f"{path}: GPU artifacts must bind direct boot and dm-verity")
    for key in ("image_sha256", "kernel_sha256", "initrd_sha256", "verity_roothash"):
        _require_sha256(artifacts[key], f"{path}:artifacts.{key}")
    cmdlines = _require_exact_keys(
        artifacts["cmdline_sha256"],
        set(GPU_PLATFORM_MANAGEMENT_MODES),
        f"{path}:artifacts.cmdline_sha256",
    )
    _require_sha256(cmdlines["platform"], f"{path}:artifacts.cmdline_sha256.platform")
    if artifacts["kernel_measurement_mode"] not in {
        "qemu-patched",
        "efi-image-as-is",
    }:
        raise ValueError(f"{path}: invalid GPU kernel_measurement_mode")

    active_profiles = [
        profile for profile in platform_contract.profiles if profile.status == "active"
    ]
    if not active_profiles or not any(profile.shapes for profile in active_profiles):
        raise ValueError(
            f"{path}: v4 GPU prediction requires at least one active measured "
            "platform shape"
        )
    _validate_gpu_platform_environment_entries(
        path,
        root["launch_environments"],
        active_profiles,
    )

    expected_rows = [
        (profile.profile_id, shape.shape_id)
        for profile in active_profiles
        for shape in profile.shapes
    ]
    measurements = root["measurements"]
    if not isinstance(measurements, list) or len(measurements) != len(expected_rows):
        raise ValueError(
            f"{path}: GPU measurements must contain the complete ordered "
            "platform profile/shape matrix"
        )
    seen_names: set[str] = set()
    seen_values: set[tuple[str, ...]] = set()
    for index, ((profile_id, shape_id), entry) in enumerate(
        zip(expected_rows, measurements, strict=True)
    ):
        label = f"{path}:measurements[{index}]"
        entry = _require_exact_keys(
            entry,
            {"name", "profile_id", "shape_id", "management_mode", "values"},
            label,
        )
        expected_name = f"gpu-baremetal-tdx-{version}-{profile_id}-{shape_id}-platform"
        if (
            entry["profile_id"] != profile_id
            or entry["shape_id"] != shape_id
            or entry["management_mode"] != "platform"
            or entry["name"] != expected_name
            or entry["name"] in seen_names
        ):
            raise ValueError(
                f"{label}: identity does not match ordered profile/shape matrix"
            )
        values = _normalize_values(
            entry["values"],
            tee_type="tdx",
            provider="bare-metal",
            path=f"{label}.values",
        )
        boot_rtmrs = values["boot_rtmrs"]
        runtime_rtmrs = values["runtime_rtmrs"]
        if boot_rtmrs["RTMR3"] != "0" * 96 or runtime_rtmrs["RTMR3"] == "0" * 96:
            raise ValueError(f"{label}: invalid GPU RTMR3 transition")
        for register in ("RTMR0", "RTMR1", "RTMR2"):
            if boot_rtmrs[register] != runtime_rtmrs[register]:
                raise ValueError(f"{label}: {register} cannot change after boot")
        value_tuple = (
            values["mrtd"],
            *(
                runtime_rtmrs[register]
                for register in ("RTMR0", "RTMR1", "RTMR2", "RTMR3")
            ),
        )
        if value_tuple in seen_values:
            raise ValueError(f"{label}: duplicate GPU measurement tuple")
        seen_values.add(value_tuple)
        seen_names.add(entry["name"])
        entry["values"] = values
    evidence = root["hardware_evidence"]
    if not require_hardware_evidence:
        if evidence != []:
            raise ValueError(
                f"{path}: unverified GPU prediction must not carry hardware "
                "evidence assertions"
            )
        return root
    if not isinstance(evidence, list) or len(evidence) != len(measurements):
        raise ValueError(f"{path}: GPU hardware evidence matrix is incomplete")
    for index, (measurement, item) in enumerate(
        zip(measurements, evidence, strict=True)
    ):
        label = f"{path}:hardware_evidence[{index}]"
        item = _require_exact_keys(
            item,
            {
                "measurement_name",
                "quote_sha256",
                "ccel_sha256",
                "ccel_replay_sha256",
            },
            label,
        )
        if item["measurement_name"] != measurement["name"]:
            raise ValueError(f"{label}: measurement identity is out of order")
        for field in ("quote_sha256", "ccel_sha256", "ccel_replay_sha256"):
            _require_sha256(item[field], f"{label}.{field}")
    return root


def _validated_gpu_source_manifest(
    source_manifest_path: Path,
    source_manifest_sha256: str,
    version: str,
) -> dict[str, Any]:
    """The canonical pipeline source manifest, or a raised ValueError."""

    _require_sha256(source_manifest_sha256, "source_manifest_sha256")
    source_manifest_payload = source_manifest_path.read_bytes()
    source_manifest = json.loads(
        source_manifest_payload,
        object_pairs_hook=_reject_duplicate_keys,
    )
    if (
        canonical_bytes(source_manifest) != source_manifest_payload
        or set(source_manifest)
        != {
            "schema",
            "version",
            "source_identity",
            "build_inputs_sha256",
            "launch_public_key_id",
            "launch_public_key_epoch",
            "files",
        }
        or source_manifest["schema"] != "chutes.gpu-source-manifest"
        or source_manifest["version"] != 1
        or source_manifest["source_identity"] != version
        or hashlib.sha256(source_manifest_payload).hexdigest() != source_manifest_sha256
    ):
        raise ValueError(
            "GPU source manifest is non-canonical or differs from its digest"
        )
    for field in ("build_inputs_sha256", "launch_public_key_id"):
        _require_sha256(source_manifest[field], f"source_manifest.{field}")
    if (
        not isinstance(source_manifest["launch_public_key_epoch"], int)
        or isinstance(source_manifest["launch_public_key_epoch"], bool)
        or source_manifest["launch_public_key_epoch"] < 1
        or not isinstance(source_manifest["files"], list)
        or not source_manifest["files"]
    ):
        raise ValueError("GPU source manifest key epoch/files are invalid")
    source_paths: list[str] = []
    for entry in source_manifest["files"]:
        if (
            not isinstance(entry, dict)
            or set(entry) != {"path", "sha256", "size", "mode"}
            or not isinstance(entry["path"], str)
            or not entry["path"]
            or entry["path"].startswith("/")
            or ".." in Path(entry["path"]).parts
            or not isinstance(entry["size"], int)
            or isinstance(entry["size"], bool)
            or entry["size"] < 0
            or not isinstance(entry["mode"], int)
            or isinstance(entry["mode"], bool)
            or not 0 <= entry["mode"] <= 0o7777
        ):
            raise ValueError("GPU source manifest file entry is invalid")
        _require_sha256(entry["sha256"], "source_manifest.files.sha256")
        source_paths.append(entry["path"])
    if source_paths != sorted(set(source_paths)):
        raise ValueError("GPU source manifest paths must be sorted unique")
    return source_manifest


def create_gpu_platform_provenance(
    *,
    image_path: Path,
    prediction: dict[str, Any],
    version: str,
    debug_build: bool,
    debug_logging: bool,
    source_manifest_sha256: str,
    source_manifest_path: Path,
    hardware_evidence_dir: Path,
    contract: GpuPlatformProfileContract | None = None,
) -> dict[str, Any]:
    """Platform-only v4 provenance after DCAP verification and CCEL replay."""

    platform_contract = (
        load_gpu_platform_profile_contract() if contract is None else contract
    )
    validate_version(version)
    source_manifest = _validated_gpu_source_manifest(
        source_manifest_path,
        source_manifest_sha256,
        version,
    )
    if debug_logging and not debug_build:
        raise ValueError("debug_logging=true is invalid when debug_build=false")
    if prediction["artifacts"]["image_sha256"] != sha256_file(image_path):
        raise ValueError("GPU prediction image_sha256 does not match the image")
    # A diagnostic image never gets release provenance; refused before any evidence is verified.
    diagnostics = gpu_diagnostics(image_path, platform_sidecar="tdx-cmdline.platform")
    if any(diagnostics.values()):
        raise ValueError(GPU_DIAGNOSTIC_REFUSAL)
    _require_overlay_free_gpu_build(
        image_path,
        source_manifest_sha256=source_manifest_sha256,
        build_inputs_sha256=source_manifest["build_inputs_sha256"],
    )
    validate_gpu_platform_direct_boot_artifacts(
        image_path, prediction["artifacts"], allow_debug_console=False
    )
    if prediction.get("hardware_evidence") != []:
        raise ValueError("unverified GPU prediction must not assert hardware evidence")
    evidence = GPU_EVIDENCE.verify_gpu_hardware_evidence_sync(
        prediction,
        hardware_evidence_dir,
        write_replays=False,
    )
    document = {
        "schema_version": DIRECT_TDX_GPU_SCHEMA_VERSION_V4,
        "compute_type": "gpu",
        "role": "gpu",
        "tee_type": "tdx",
        "provider": "bare-metal",
        "version": version,
        "image": {
            "filename": image_path.name,
            "sha256": sha256_file(image_path),
        },
        "build_flags": {
            "debug_build": debug_build,
            "debug_logging": debug_logging,
            **diagnostics,
        },
        "source_manifest_sha256": source_manifest_sha256,
        "build_inputs_sha256": source_manifest["build_inputs_sha256"],
        "launch_public_key_id": source_manifest["launch_public_key_id"],
        "launch_public_key_epoch": source_manifest["launch_public_key_epoch"],
        "supported_management_modes": list(GPU_PLATFORM_MANAGEMENT_MODES),
        "profile_contract": None,
        "profile_contract_sha256": None,
        "platform_profile_contract": platform_contract.document,
        "platform_profile_contract_sha256": platform_contract.digest_sha256,
        "artifacts": prediction["artifacts"],
        "launch_environments": prediction["launch_environments"],
        "measurements": prediction["measurements"],
        "hardware_evidence": evidence,
    }
    temporary_name = None
    try:
        with tempfile.NamedTemporaryFile("wb", delete=False) as temporary:
            temporary.write(canonical_bytes(document))
            temporary.flush()
            os.fsync(temporary.fileno())
            temporary_name = temporary.name
        return load_gpu_provenance(Path(temporary_name))
    finally:
        if temporary_name is not None:
            Path(temporary_name).unlink(missing_ok=True)


def _predicts_every_active_profile(
    prediction: dict[str, Any], contract: GpuPlatformProfileContract
) -> bool:
    """One launch environment per active profile, in contract order, and measurements for each."""

    active = [
        profile.profile_id
        for profile in contract.profiles
        if profile.status == "active"
    ]
    return [
        item.get("profile_id") for item in prediction["launch_environments"]
    ] == active and {
        item.get("profile_id") for item in prediction["measurements"]
    } == set(active)


def create_gpu_static_qualification(
    *,
    image_path: Path,
    prediction: dict[str, Any],
    version: str,
    debug_build: bool,
    debug_logging: bool,
    source_manifest_sha256: str,
    source_manifest_path: Path,
    target_profile_id: str,
    contract: GpuPlatformProfileContract | None = None,
) -> dict[str, Any]:
    """Create the non-release GPU static qualification for target-bound hardware capture.

    It binds the static prediction, guest bytes, source/build inputs, launch key and target platform
    profile, carries no hardware evidence and is ineligible for activation. A schema-5 (SEV-SNP)
    prediction yields the prediction-only SEV-SNP document.
    """

    snp = prediction.get("schema_version") == DIRECT_SNP_GPU_SCHEMA_VERSION
    if snp:
        platform_contract = _snp_platform_contract(contract)
    else:
        platform_contract = (
            load_gpu_platform_profile_contract() if contract is None else contract
        )
    validate_version(version)
    source_manifest = _validated_gpu_source_manifest(
        source_manifest_path,
        source_manifest_sha256,
        version,
    )
    if debug_build or debug_logging:
        raise ValueError("GPU static qualification requires a non-debug build")
    if prediction.get("hardware_evidence") != []:
        raise ValueError("GPU static qualification must not assert hardware evidence")
    if prediction["artifacts"]["image_sha256"] != sha256_file(image_path):
        raise ValueError("GPU prediction image_sha256 does not match the image")
    # Only the static qualification may describe a diagnostic image (it records the diagnostics).
    if snp:
        # The launch contract is validated first; its token is the sidecar's.
        snp_launch = validate_gpu_snp_launch_contract(prediction["launch_contract"])
        validate_gpu_snp_platform_direct_boot_artifacts(
            image_path,
            prediction["artifacts"],
            allow_debug_console=True,
            platform_tables_token=snp_launch["platform_tables"]["token"],
        )
        diagnostics = gpu_diagnostics(
            image_path, platform_sidecar="snp-cmdline.platform"
        )
    else:
        validate_gpu_platform_direct_boot_artifacts(
            image_path, prediction["artifacts"], allow_debug_console=True
        )
        diagnostics = gpu_diagnostics(
            image_path, platform_sidecar="tdx-cmdline.platform"
        )

    target_profile = platform_contract.by_id(target_profile_id)
    if not _predicts_every_active_profile(prediction, platform_contract):
        raise ValueError(
            "GPU static qualification must predict exactly the active profiles"
        )

    document = {
        "schema": GPU_STATIC_QUALIFICATION_SCHEMA,
        "version": GPU_STATIC_QUALIFICATION_VERSION,
        "purpose": GPU_STATIC_QUALIFICATION_PURPOSE,
        "activation_eligible": False,
        "ordinary_scheduling_eligible": False,
        "compute_type": "gpu",
        "role": "gpu",
        "tee_type": "sev-snp" if snp else "tdx",
        "provider": "bare-metal",
        "capability": "gpu_per_workload_td_v1",
        "target_profile_id": target_profile.profile_id,
        "guest_version": version,
        "image": {
            "filename": image_path.name,
            "sha256": sha256_file(image_path),
        },
        "build_flags": {
            "debug_build": debug_build,
            "debug_logging": debug_logging,
            **diagnostics,
        },
        "source_manifest_sha256": source_manifest_sha256,
        "build_inputs_sha256": source_manifest["build_inputs_sha256"],
        "launch_public_key_id": source_manifest["launch_public_key_id"],
        "launch_public_key_epoch": source_manifest["launch_public_key_epoch"],
        "platform_profile_contract": platform_contract.document,
        "platform_profile_contract_sha256": platform_contract.digest_sha256,
        "prediction": prediction,
    }
    temporary_name = None
    try:
        with tempfile.NamedTemporaryFile("wb", delete=False) as temporary:
            temporary.write(canonical_bytes(document))
            temporary.flush()
            os.fsync(temporary.fileno())
            temporary_name = temporary.name
        return load_gpu_static_qualification(
            Path(temporary_name), contract=platform_contract
        )
    finally:
        if temporary_name is not None:
            Path(temporary_name).unlink(missing_ok=True)


def create_gpu_provenance(
    *,
    image_path: Path,
    prediction: dict[str, Any],
    version: str,
    debug_build: bool,
    debug_logging: bool,
    source_manifest_sha256: str,
    source_manifest_path: Path,
    hardware_evidence_dir: Path,
    contract: GpuTdxLaunchContract | None = None,
) -> dict[str, Any]:
    """Build provenance only after DCAP verification and exact raw CCEL replay."""

    profile_contract = load_gpu_tdx_launch_contract() if contract is None else contract
    validate_version(version)
    source_manifest = _validated_gpu_source_manifest(
        source_manifest_path,
        source_manifest_sha256,
        version,
    )
    if debug_logging and not debug_build:
        raise ValueError("debug_logging=true is invalid when debug_build=false")
    if prediction["artifacts"]["image_sha256"] != sha256_file(image_path):
        raise ValueError("GPU prediction image_sha256 does not match the image")
    validate_gpu_direct_boot_artifacts(image_path, prediction["artifacts"])
    if prediction.get("hardware_evidence") != []:
        raise ValueError("unverified GPU prediction must not assert hardware evidence")
    evidence = GPU_EVIDENCE.verify_gpu_hardware_evidence_sync(
        prediction,
        hardware_evidence_dir,
        write_replays=False,
    )
    document = {
        "schema_version": DIRECT_TDX_GPU_SCHEMA_VERSION,
        "compute_type": "gpu",
        "role": "gpu",
        "tee_type": "tdx",
        "provider": "bare-metal",
        "version": version,
        "image": {
            "filename": image_path.name,
            "sha256": sha256_file(image_path),
        },
        "build_flags": {
            "debug_build": debug_build,
            "debug_logging": debug_logging,
        },
        "source_manifest_sha256": source_manifest_sha256,
        "build_inputs_sha256": source_manifest["build_inputs_sha256"],
        "launch_public_key_id": source_manifest["launch_public_key_id"],
        "launch_public_key_epoch": source_manifest["launch_public_key_epoch"],
        "supported_management_modes": list(GPU_MANAGEMENT_MODES),
        "profile_contract": profile_contract.document,
        "profile_contract_sha256": profile_contract.digest_sha256,
        "artifacts": prediction["artifacts"],
        "launch_environments": prediction["launch_environments"],
        "measurements": prediction["measurements"],
        "hardware_evidence": evidence,
    }
    temporary_name = None
    try:
        with tempfile.NamedTemporaryFile("wb", delete=False) as temporary:
            temporary.write(canonical_bytes(document))
            temporary.flush()
            os.fsync(temporary.fileno())
            temporary_name = temporary.name
        return load_gpu_provenance(Path(temporary_name))
    finally:
        if temporary_name is not None:
            Path(temporary_name).unlink(missing_ok=True)


def load_gpu_static_qualification(
    path: Path,
    *,
    contract: GpuPlatformProfileContract | None = None,
) -> dict[str, Any]:
    """Load the purpose-bound, non-release GPU qualification closure."""

    payload = path.read_bytes()
    document = json.loads(payload, object_pairs_hook=_reject_duplicate_keys)
    if canonical_bytes(document) != payload:
        raise ValueError(f"{path}: GPU static qualification is not canonical JSON")
    root = _require_exact_keys(
        document,
        {
            "schema",
            "version",
            "purpose",
            "activation_eligible",
            "ordinary_scheduling_eligible",
            "compute_type",
            "role",
            "tee_type",
            "provider",
            "capability",
            "target_profile_id",
            "guest_version",
            "image",
            "build_flags",
            "source_manifest_sha256",
            "build_inputs_sha256",
            "launch_public_key_id",
            "launch_public_key_epoch",
            "platform_profile_contract",
            "platform_profile_contract_sha256",
            "prediction",
        },
        str(path),
    )
    if (
        root["schema"] != GPU_STATIC_QUALIFICATION_SCHEMA
        or root["version"] != GPU_STATIC_QUALIFICATION_VERSION
        or root["purpose"] != GPU_STATIC_QUALIFICATION_PURPOSE
        or root["activation_eligible"] is not False
        or root["ordinary_scheduling_eligible"] is not False
        or root["compute_type"] != "gpu"
        or root["role"] != "gpu"
        or root["tee_type"] not in {"tdx", "sev-snp"}
        or root["provider"] != "bare-metal"
        or root["capability"] != "gpu_per_workload_td_v1"
    ):
        raise ValueError(f"{path}: invalid GPU static qualification identity")
    snp = root["tee_type"] == "sev-snp"
    validate_version(root["guest_version"])
    image = _require_exact_keys(root["image"], {"filename", "sha256"}, f"{path}:image")
    if not isinstance(image["filename"], str) or not re.fullmatch(
        r"[A-Za-z0-9._+-]+\.qcow2", image["filename"]
    ):
        raise ValueError(f"{path}: invalid GPU image filename")
    _require_sha256(image["sha256"], f"{path}:image.sha256")
    flags = _validate_gpu_build_flags(
        root["build_flags"], f"{path}:build_flags", release=False
    )
    if flags["debug_build"] or flags["debug_logging"]:
        raise ValueError(f"{path}: static qualification requires non-debug flags")
    for field in (
        "source_manifest_sha256",
        "build_inputs_sha256",
        "launch_public_key_id",
        "platform_profile_contract_sha256",
    ):
        _require_sha256(root[field], f"{path}:{field}")
    if (
        not isinstance(root["launch_public_key_epoch"], int)
        or isinstance(root["launch_public_key_epoch"], bool)
        or root["launch_public_key_epoch"] < 1
    ):
        raise ValueError(f"{path}: launch_public_key_epoch must be positive")

    if snp:
        platform_contract = _snp_platform_contract(contract)
    else:
        platform_contract = contract or load_gpu_platform_profile_contract()
    if (
        root["platform_profile_contract"] != platform_contract.document
        or root["platform_profile_contract_sha256"] != platform_contract.digest_sha256
    ):
        raise ValueError(
            f"{path}: static qualification profile contract is not committed"
        )
    # The target is one of the active profiles (by_id refuses any other).
    platform_contract.by_id(root["target_profile_id"])
    temporary_name = None
    try:
        with tempfile.NamedTemporaryFile("wb", delete=False) as temporary:
            temporary.write(canonical_bytes(root["prediction"]))
            temporary.flush()
            os.fsync(temporary.fileno())
            temporary_name = temporary.name
        loader = (
            load_predicted_gpu_snp_measurements
            if snp
            else load_predicted_gpu_platform_measurements
        )
        prediction = loader(
            Path(temporary_name),
            version=root["guest_version"],
            contract=platform_contract,
            require_hardware_evidence=False,
        )
    finally:
        if temporary_name is not None:
            Path(temporary_name).unlink(missing_ok=True)
    if prediction["artifacts"]["image_sha256"] != image["sha256"]:
        raise ValueError(f"{path}: image identity differs from static prediction")
    # The qualified sidecar is the canonical one for the declared console token (an SEV-SNP one with
    # its validated launch contract's token).
    _require_canonical_platform_cmdline(
        prediction["artifacts"],
        str(path),
        debug_console=flags["gpu_debug_console"],
        platform_tables_token=(
            prediction["launch_contract"]["platform_tables"]["token"] if snp else None
        ),
    )
    if not _predicts_every_active_profile(prediction, platform_contract):
        raise ValueError(
            f"{path}: static qualification does not predict exactly the active profiles"
        )
    return root


def load_gpu_provenance(
    path: Path,
    *,
    snp_contract: GpuPlatformProfileContract | None = None,
) -> dict[str, Any]:
    """Load and fully validate canonical bare-metal GPU provenance.

    ``schema_version`` 3 is the dual-mode (platform and miner) TDX shape;
    ``schema_version`` 4 is the platform-only TDX shape and
    ``schema_version`` 5 the SEV-SNP one (against the committed sev-snp
    platform document unless ``snp_contract`` names one).
    """

    payload = path.read_bytes()
    try:
        document = json.loads(
            payload.decode("ascii"),
            object_pairs_hook=_reject_duplicate_keys,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{path}: invalid GPU provenance JSON") from exc
    if payload != canonical_bytes(document):
        raise ValueError(f"{path}: GPU provenance is not canonical JSON")
    if (
        isinstance(document, dict)
        and document.get("schema_version") == DIRECT_TDX_GPU_SCHEMA_VERSION_V4
    ):
        return _load_gpu_platform_provenance_document(path, document)
    if (
        isinstance(document, dict)
        and document.get("schema_version") == DIRECT_SNP_GPU_SCHEMA_VERSION
    ):
        return _load_gpu_snp_platform_provenance_document(path, document, snp_contract)
    root = _require_exact_keys(
        document,
        {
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
        },
        str(path),
    )
    if (
        root["schema_version"] != DIRECT_TDX_GPU_SCHEMA_VERSION
        or root["compute_type"] != "gpu"
        or root["role"] != "gpu"
        or root["tee_type"] != "tdx"
        or root["provider"] != "bare-metal"
        or root["supported_management_modes"] != list(GPU_MANAGEMENT_MODES)
    ):
        raise ValueError(f"{path}: invalid direct-TDX GPU provenance identity")
    validate_version(root["version"])
    image = _require_exact_keys(root["image"], {"filename", "sha256"}, f"{path}:image")
    if not isinstance(image["filename"], str) or not re.fullmatch(
        r"[A-Za-z0-9._+-]+\.qcow2", image["filename"]
    ):
        raise ValueError(f"{path}: invalid GPU image filename")
    _require_sha256(image["sha256"], f"{path}:image.sha256")
    flags = _require_exact_keys(
        root["build_flags"],
        {"debug_build", "debug_logging"},
        f"{path}:build_flags",
    )
    if (
        any(not isinstance(flags[field], bool) for field in flags)
        or (flags["debug_logging"] and not flags["debug_build"])
        or image["filename"].endswith("-debug.qcow2") != flags["debug_build"]
    ):
        raise ValueError(f"{path}: invalid GPU debug posture")
    _require_sha256(root["source_manifest_sha256"], f"{path}:source_manifest_sha256")
    _require_sha256(root["build_inputs_sha256"], f"{path}:build_inputs_sha256")
    _require_sha256(root["launch_public_key_id"], f"{path}:launch_public_key_id")
    if (
        not isinstance(root["launch_public_key_epoch"], int)
        or isinstance(root["launch_public_key_epoch"], bool)
        or root["launch_public_key_epoch"] < 1
    ):
        raise ValueError(f"{path}:launch_public_key_epoch must be positive")
    contract = load_gpu_tdx_launch_contract()
    if (
        root["profile_contract"] != contract.document
        or root["profile_contract_sha256"] != contract.digest_sha256
    ):
        raise ValueError(
            f"{path}: embedded GPU profile contract does not match committed profiles"
        )
    prediction = {
        "schema_version": root["schema_version"],
        "profile_contract_sha256": root["profile_contract_sha256"],
        "artifacts": root["artifacts"],
        "launch_environments": root["launch_environments"],
        "measurements": root["measurements"],
        "hardware_evidence": root["hardware_evidence"],
    }
    temporary_name = None
    try:
        with tempfile.NamedTemporaryFile("wb", delete=False) as temporary:
            temporary.write(canonical_bytes(prediction))
            temporary.flush()
            os.fsync(temporary.fileno())
            temporary_name = temporary.name
        validated = load_predicted_gpu_measurements(
            Path(temporary_name),
            version=root["version"],
            contract=contract,
        )
    finally:
        if temporary_name is not None:
            Path(temporary_name).unlink(missing_ok=True)
    if validated["artifacts"]["image_sha256"] != image["sha256"]:
        raise ValueError(
            f"{path}: GPU artifact image digest does not match provenance image"
        )
    evidence = root["hardware_evidence"]
    if not isinstance(evidence, list) or len(evidence) != len(root["measurements"]):
        raise ValueError(f"{path}: GPU hardware evidence matrix is incomplete")
    for index, (measurement, item) in enumerate(
        zip(root["measurements"], evidence, strict=True)
    ):
        label = f"{path}:hardware_evidence[{index}]"
        item = _require_exact_keys(
            item,
            {
                "measurement_name",
                "quote_sha256",
                "ccel_sha256",
                "ccel_replay_sha256",
            },
            label,
        )
        if item["measurement_name"] != measurement["name"]:
            raise ValueError(f"{label}: measurement identity is out of order")
        for field in ("quote_sha256", "ccel_sha256", "ccel_replay_sha256"):
            _require_sha256(item[field], f"{label}.{field}")
    return root


def _load_gpu_platform_provenance_document(
    path: Path,
    document: dict[str, Any],
) -> dict[str, Any]:
    """Validate a canonical platform-only schema-v4 GPU provenance document."""

    root = _require_exact_keys(
        document,
        {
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
            "platform_profile_contract",
            "platform_profile_contract_sha256",
            "artifacts",
            "launch_environments",
            "measurements",
            "hardware_evidence",
        },
        str(path),
    )
    if (
        root["schema_version"] != DIRECT_TDX_GPU_SCHEMA_VERSION_V4
        or root["compute_type"] != "gpu"
        or root["role"] != "gpu"
        or root["tee_type"] != "tdx"
        or root["provider"] != "bare-metal"
        or root["supported_management_modes"] != list(GPU_PLATFORM_MANAGEMENT_MODES)
    ):
        raise ValueError(f"{path}: invalid direct-TDX GPU platform provenance identity")
    if (
        root["profile_contract"] is not None
        or root["profile_contract_sha256"] is not None
    ):
        raise ValueError(
            f"{path}: platform-only GPU provenance must not carry the "
            "miner-mode profile contract"
        )
    validate_version(root["version"])
    image = _require_exact_keys(root["image"], {"filename", "sha256"}, f"{path}:image")
    if not isinstance(image["filename"], str) or not re.fullmatch(
        r"[A-Za-z0-9._+-]+\.qcow2", image["filename"]
    ):
        raise ValueError(f"{path}: invalid GPU image filename")
    _require_sha256(image["sha256"], f"{path}:image.sha256")
    flags = _validate_gpu_build_flags(
        root["build_flags"], f"{path}:build_flags", release=True
    )
    if (flags["debug_logging"] and not flags["debug_build"]) or image[
        "filename"
    ].endswith("-debug.qcow2") != flags["debug_build"]:
        raise ValueError(f"{path}: invalid GPU debug posture")
    # Release provenance binds the canonical (console-free) platform sidecar.
    _require_canonical_platform_cmdline(
        root["artifacts"], str(path), debug_console=False
    )
    _require_sha256(root["source_manifest_sha256"], f"{path}:source_manifest_sha256")
    _require_sha256(root["build_inputs_sha256"], f"{path}:build_inputs_sha256")
    _require_sha256(root["launch_public_key_id"], f"{path}:launch_public_key_id")
    if (
        not isinstance(root["launch_public_key_epoch"], int)
        or isinstance(root["launch_public_key_epoch"], bool)
        or root["launch_public_key_epoch"] < 1
    ):
        raise ValueError(f"{path}:launch_public_key_epoch must be positive")
    contract = load_gpu_platform_profile_contract()
    if (
        root["platform_profile_contract"] != contract.document
        or root["platform_profile_contract_sha256"] != contract.digest_sha256
    ):
        raise ValueError(
            f"{path}: embedded GPU platform contract does not match committed profiles"
        )
    prediction = {
        "schema_version": root["schema_version"],
        "profile_contract_sha256": root["profile_contract_sha256"],
        "platform_profile_contract_sha256": root["platform_profile_contract_sha256"],
        "artifacts": root["artifacts"],
        "launch_environments": root["launch_environments"],
        "measurements": root["measurements"],
        "hardware_evidence": root["hardware_evidence"],
    }
    temporary_name = None
    try:
        with tempfile.NamedTemporaryFile("wb", delete=False) as temporary:
            temporary.write(canonical_bytes(prediction))
            temporary.flush()
            os.fsync(temporary.fileno())
            temporary_name = temporary.name
        validated = load_predicted_gpu_platform_measurements(
            Path(temporary_name),
            version=root["version"],
            contract=contract,
        )
    finally:
        if temporary_name is not None:
            Path(temporary_name).unlink(missing_ok=True)
    if validated["artifacts"]["image_sha256"] != image["sha256"]:
        raise ValueError(
            f"{path}: GPU artifact image digest does not match provenance image"
        )
    return root


def validate_snp_launch_contract(value: Any) -> dict[str, Any]:
    """The bare-metal SNP launch contract (CPU v2, GPU v5).

    ``tool`` names the measurement-tool lock the prediction ran under (its version and the
    wheel/executable digests); ``expected_vmpl`` (0..3) and ``id_key_digest`` (null or 96
    uppercase hex, the pin grammar) are the launch facts every bare-metal SNP pin of the release
    must equal.
    """

    fields = {
        "firmware_sha256",
        "vcpu_type",
        "vmm_type",
        "policy",
        "kernel_sha256",
        "initrd_sha256",
        "cmdline_sha256",
        "tool",
        "expected_vmpl",
        "id_key_digest",
    }
    # ``platform_tables`` is optional: a managed build's contract carries it, an owner build's
    # carries none.
    if isinstance(value, dict) and "platform_tables" in value:
        fields = fields | {"platform_tables"}
    contract = _require_exact_keys(value, fields, "SNP launch contract")
    for field in (
        "firmware_sha256",
        "kernel_sha256",
        "initrd_sha256",
        "cmdline_sha256",
    ):
        _require_sha256(contract[field], field)
    if any(
        not isinstance(contract[field], str) or not contract[field]
        for field in ("vcpu_type", "vmm_type")
    ):
        raise ValueError("SNP CPU/VMM types must be explicit")
    policy = contract["policy"]
    if type(policy) is not int or policy < 0 or policy & (1 << 19):
        raise ValueError("SNP policy must be nonnegative and DEBUG disabled")
    tool = _require_exact_keys(
        contract["tool"],
        {"name", "version", "wheel_sha256", "binary_sha256"},
        "SNP tool identity",
    )
    if (
        tool["name"] != "sev-snp-measure"
        or not isinstance(tool["version"], str)
        or not tool["version"]
    ):
        raise ValueError("SNP measurement tool identity is missing")
    for field in ("wheel_sha256", "binary_sha256"):
        _require_sha256(tool[field], f"SNP tool identity {field}")
    vmpl = contract["expected_vmpl"]
    if type(vmpl) is not int or not 0 <= vmpl <= 3:
        raise ValueError("SNP launch contract expected_vmpl must be an integer 0..3")
    id_key_digest = contract["id_key_digest"]
    if id_key_digest is not None and (
        not isinstance(id_key_digest, str) or not HEX96_RE.fullmatch(id_key_digest)
    ):
        raise ValueError(
            "SNP launch contract id_key_digest must be null or 96 uppercase hex"
        )
    if "platform_tables" in contract:
        validate_platform_tables(contract["platform_tables"], contract)
    return contract


# --- Bare-metal SEV-SNP GPU provenance, schema version 5 -----------------------------------


def snp_gpu_measurement_name(
    processor_model: str, version: str, profile_id: str, shape_id: str
) -> str:
    """The pinned name of one SEV-SNP GPU shape (the v4 formula with ``snp-<processor>``)."""

    return (
        f"gpu-baremetal-snp-{processor_model.lower()}-{version}-{profile_id}-"
        f"{shape_id}-platform"
    )


def snp_firmware_pin(filename: str) -> str:
    """The committed sha256 pin of one SEV-SNP firmware (``firmware/<filename>.sha256``)."""

    pin = (REPO_ROOT / "firmware" / f"{filename}.sha256").read_text(encoding="ascii")
    return pin.strip()


def _snp_platform_contract(
    contract: GpuPlatformProfileContract | None,
) -> GpuPlatformProfileContract:
    """The committed SEV-SNP platform document, or a given one that is a sev-snp document."""

    platform_contract = (
        load_gpu_platform_profile_contract_for_tee("sev-snp")
        if contract is None
        else contract
    )
    if platform_contract.tee_type != "sev-snp":
        raise ValueError(
            "SEV-SNP GPU provenance requires the sev-snp platform document"
        )
    return platform_contract


def validate_gpu_snp_launch_contract(value: Any) -> dict[str, Any]:
    """The SNP launch-contract grammar with the GPU role's firmware pin and launch policy.

    The SEV-SNP GPU artifact is always a managed build, so its contract carries
    ``platform_tables``: its token is the sidecar's.
    """

    contract = validate_snp_launch_contract(value)
    if "platform_tables" not in contract:
        raise ValueError(
            "SNP GPU launch contract carries no platform_tables: an SEV-SNP GPU "
            "sidecar carries the platform-table token"
        )
    if contract["firmware_sha256"] != snp_firmware_pin(SNP_GPU_FIRMWARE_FILENAME):
        raise ValueError(
            f"SNP GPU launch contract must pin the committed {SNP_GPU_FIRMWARE_FILENAME}"
        )
    if contract["policy"] != SNP_GPU_LAUNCH_POLICY or contract["vmm_type"] != "QEMU":
        raise ValueError(
            "SNP GPU launch contract must carry the GPU guest's launch policy 0x30000 "
            "under QEMU"
        )
    return contract


def validate_gpu_snp_platform_direct_boot_artifacts(
    image_path: Path,
    artifacts: dict[str, Any],
    *,
    allow_debug_console: bool,
    platform_tables_token: str,
) -> None:
    """Require the exact shared artifacts and only the SEV-SNP platform cmdline sidecar.

    A TDX sidecar or a plain CPU ``snp-cmdline`` beside the image is refused.
    """

    base = image_path.with_suffix("")
    for stale in ("tdx-cmdline.platform", "tdx-cmdline", "snp-cmdline"):
        if Path(f"{base}.{stale}").exists():
            raise ValueError(f"SEV-SNP GPU artifact must not carry {base}.{stale}")
    validate_gpu_platform_direct_boot_artifacts(
        image_path,
        artifacts,
        platform_sidecar="snp-cmdline.platform",
        allow_debug_console=allow_debug_console,
        platform_tables_token=validate_platform_tables_token(platform_tables_token),
    )


def _validate_gpu_snp_environment_entries(
    path: Path,
    environments: Any,
    profiles: list[Any],
    launch_contract: dict[str, Any],
) -> None:
    """The v5 launch-environment rules: one entry per active profile, the SNP GPU firmware the launch
    contract pins, ``cpu`` = its vCPU type with ``phys-bits=48`` and exactly one QEMU tuple (the
    single QEMU of the SEV-SNP GPU hosts' L0)."""

    if not isinstance(environments, list) or len(environments) != len(profiles):
        raise ValueError(
            f"{path}: launch_environments must contain exactly one entry per "
            "active platform profile"
        )
    keys = {
        "profile_id",
        "firmware_filename",
        "firmware_sha256",
        "qemu_binary",
        "qemu_binary_sha256",
        "qemu_package",
        "qemu_package_version",
        "machine_type",
        "cpu",
    }
    expected_cpu = f"{launch_contract['vcpu_type']},phys-bits={SNP_GPU_PHYS_BITS}"
    tuples = set()
    for index, (profile, environment) in enumerate(
        zip(profiles, environments, strict=True)
    ):
        label = f"{path}:launch_environments[{index}]"
        environment = _require_exact_keys(environment, keys, label)
        if environment["profile_id"] != profile.profile_id:
            raise ValueError(
                f"{label}: profile_id does not match the ordered platform contract"
            )
        if (
            environment["firmware_filename"] != SNP_GPU_FIRMWARE_FILENAME
            or environment["firmware_sha256"] != launch_contract["firmware_sha256"]
        ):
            raise ValueError(
                f"{label}: must launch the SNP GPU firmware the launch contract pins"
            )
        if (
            environment["qemu_binary"] != "qemu-system-x86_64"
            or environment["qemu_package"] != "qemu-system-x86"
            or not isinstance(environment["qemu_package_version"], str)
            or not environment["qemu_package_version"]
        ):
            raise ValueError(f"{label}: must name the distro qemu-system-x86_64 binary")
        if not isinstance(environment["machine_type"], str) or not re.fullmatch(
            r"pc-q35-[0-9]+\.[0-9]+", environment["machine_type"]
        ):
            raise ValueError(f"{label}.machine_type must pin a versioned Q35 machine")
        if environment["cpu"] != expected_cpu:
            raise ValueError(
                f"{label}.cpu must be the launch contract's vcpu_type with "
                f"phys-bits={SNP_GPU_PHYS_BITS}"
            )
        _require_sha256(environment["firmware_sha256"], f"{label}.firmware_sha256")
        _require_sha256(
            environment["qemu_binary_sha256"], f"{label}.qemu_binary_sha256"
        )
        tuples.add(
            (
                environment["qemu_binary_sha256"],
                environment["qemu_package"],
                environment["qemu_package_version"],
                environment["machine_type"],
            )
        )
    if len(tuples) != 1:
        raise ValueError(
            f"{path}: launch_environments must share exactly one QEMU tuple "
            "(the SEV-SNP GPU L0's QEMU)"
        )


def load_predicted_gpu_snp_measurements(
    path: Path,
    *,
    version: str,
    contract: GpuPlatformProfileContract | None = None,
    require_hardware_evidence: bool = False,
) -> dict[str, Any]:
    """Load the complete SEV-SNP GPU (profile x shape) v5 prediction (``gpu-artifact-workflow.py
    snp-predict``): one launch digest per active shape, the GPU-role SNP launch contract, the
    processor family and the launch environments. ``hardware_evidence`` is empty until the captured
    reports are verified, then one ``{measurement_name, report_sha256}`` per measurement, in order.
    """

    validate_version(version)
    platform_contract = _snp_platform_contract(contract)
    with path.open(encoding="ascii") as infile:
        document = json.load(infile, object_pairs_hook=_reject_duplicate_keys)
    root = _require_exact_keys(
        document,
        {
            "schema_version",
            "tee_type",
            "processor_model",
            "platform_profile_contract_sha256",
            "launch_contract",
            "artifacts",
            "launch_environments",
            "measurements",
            "hardware_evidence",
        },
        str(path),
    )
    if (
        root["schema_version"] != DIRECT_SNP_GPU_SCHEMA_VERSION
        or root["tee_type"] != "sev-snp"
    ):
        raise ValueError(f"{path}: unsupported SEV-SNP GPU prediction schema")
    if root["processor_model"] not in SNP_GPU_PROCESSOR_MODELS:
        raise ValueError(
            f"{path}: SEV-SNP GPU processor_model must be one of "
            f"{sorted(SNP_GPU_PROCESSOR_MODELS)} (Milan and Turin GPU hosts are not "
            "qualified)"
        )
    if root["platform_profile_contract_sha256"] != platform_contract.digest_sha256:
        raise ValueError(
            f"{path}: GPU platform contract digest does not match the sev-snp document"
        )
    launch_contract = validate_gpu_snp_launch_contract(root["launch_contract"])
    artifacts = _require_exact_keys(
        root["artifacts"],
        {
            "boot_mode",
            "root_mode",
            "image_sha256",
            "kernel_sha256",
            "initrd_sha256",
            "cmdline_sha256",
            "verity_roothash",
            "kernel_measurement_mode",
        },
        f"{path}:artifacts",
    )
    if artifacts["boot_mode"] != "direct" or artifacts["root_mode"] != "dm-verity":
        raise ValueError(f"{path}: GPU artifacts must bind direct boot and dm-verity")
    for key in ("image_sha256", "kernel_sha256", "initrd_sha256", "verity_roothash"):
        _require_sha256(artifacts[key], f"{path}:artifacts.{key}")
    cmdlines = _require_exact_keys(
        artifacts["cmdline_sha256"],
        set(GPU_PLATFORM_MANAGEMENT_MODES),
        f"{path}:artifacts.cmdline_sha256",
    )
    _require_sha256(cmdlines["platform"], f"{path}:artifacts.cmdline_sha256.platform")
    if artifacts["kernel_measurement_mode"] != SNP_KERNEL_MEASUREMENT_MODE:
        raise ValueError(
            f"{path}: SEV-SNP GPU kernel measurement mode is {SNP_KERNEL_MEASUREMENT_MODE}"
        )
    if (
        launch_contract["kernel_sha256"] != artifacts["kernel_sha256"]
        or launch_contract["initrd_sha256"] != artifacts["initrd_sha256"]
        or launch_contract["cmdline_sha256"] != cmdlines["platform"]
    ):
        raise ValueError(
            f"{path}: SNP GPU launch contract must bind the kernel, initrd and platform "
            "cmdline sidecar"
        )

    active_profiles = [
        profile for profile in platform_contract.profiles if profile.status == "active"
    ]
    if not active_profiles or not any(profile.shapes for profile in active_profiles):
        raise ValueError(
            f"{path}: v5 GPU prediction requires at least one active measured "
            "platform shape"
        )
    _validate_gpu_snp_environment_entries(
        path, root["launch_environments"], active_profiles, launch_contract
    )
    expected_rows = [
        (profile.profile_id, shape.shape_id)
        for profile in active_profiles
        for shape in profile.shapes
    ]
    measurements = root["measurements"]
    if not isinstance(measurements, list) or len(measurements) != len(expected_rows):
        raise ValueError(
            f"{path}: GPU measurements must contain the complete ordered "
            "platform profile/shape matrix"
        )
    seen_names: set[str] = set()
    seen_digests: dict[str, set[str]] = {}
    for index, ((profile_id, shape_id), entry) in enumerate(
        zip(expected_rows, measurements, strict=True)
    ):
        label = f"{path}:measurements[{index}]"
        entry = _require_exact_keys(
            entry,
            {"name", "profile_id", "shape_id", "management_mode", "values"},
            label,
        )
        expected_name = snp_gpu_measurement_name(
            root["processor_model"], version, profile_id, shape_id
        )
        if (
            entry["profile_id"] != profile_id
            or entry["shape_id"] != shape_id
            or entry["management_mode"] != "platform"
            or entry["name"] != expected_name
            or entry["name"] in seen_names
        ):
            raise ValueError(
                f"{label}: identity does not match ordered profile/shape matrix"
            )
        values = _require_exact_keys(
            entry["values"], {"measurement"}, f"{label}.values"
        )
        if not isinstance(values["measurement"], str) or not HEX96_RE.fullmatch(
            values["measurement"]
        ):
            raise ValueError(
                f"{label}.values.measurement must be 96 uppercase hex characters"
            )
        profile_digests = seen_digests.setdefault(profile_id, set())
        if values["measurement"] in profile_digests:
            raise ValueError(
                f"{label}: duplicates another launch digest of profile {profile_id}"
            )
        profile_digests.add(values["measurement"])
        seen_names.add(entry["name"])
    evidence = root["hardware_evidence"]
    if not require_hardware_evidence:
        if evidence != []:
            raise ValueError(
                f"{path}: unverified GPU prediction must not carry hardware "
                "evidence assertions"
            )
        return root
    if not isinstance(evidence, list) or len(evidence) != len(measurements):
        raise ValueError(f"{path}: SNP GPU hardware evidence matrix is incomplete")
    for index, (measurement, item) in enumerate(
        zip(measurements, evidence, strict=True)
    ):
        label = f"{path}:hardware_evidence[{index}]"
        item = _require_exact_keys(item, {"measurement_name", "report_sha256"}, label)
        if item["measurement_name"] != measurement["name"]:
            raise ValueError(f"{label}: measurement identity is out of order")
        _require_sha256(item["report_sha256"], f"{label}.report_sha256")
    return root


def create_gpu_snp_platform_provenance(
    *,
    image_path: Path,
    prediction: dict[str, Any],
    version: str,
    debug_build: bool,
    debug_logging: bool,
    source_manifest_sha256: str,
    source_manifest_path: Path,
    hardware_evidence_dir: Path,
    launch_contract: dict[str, Any] | None = None,
    contract: GpuPlatformProfileContract | None = None,
) -> dict[str, Any]:
    """SEV-SNP GPU provenance v5 after verifying one captured SNP report per measurement.

    Every report must chain to AMD's pinned root, carry the predicted MEASUREMENT, VMPL 0 and
    the launch contract's POLICY (``gpu-evidence.py``, the SNP counterpart of the TDX "quote =
    prediction" rule); the result is validated by the v5 loader before it is returned.
    """

    platform_contract = _snp_platform_contract(contract)
    validate_version(version)
    source_manifest = _validated_gpu_source_manifest(
        source_manifest_path,
        source_manifest_sha256,
        version,
    )
    if debug_logging and not debug_build:
        raise ValueError("debug_logging=true is invalid when debug_build=false")
    if prediction.get("processor_model") not in SNP_GPU_PROCESSOR_MODELS:
        raise ValueError(
            "SEV-SNP GPU processor_model must be one of "
            f"{sorted(SNP_GPU_PROCESSOR_MODELS)}"
        )
    if prediction["artifacts"]["image_sha256"] != sha256_file(image_path):
        raise ValueError("GPU prediction image_sha256 does not match the image")
    diagnostics = gpu_diagnostics(image_path, platform_sidecar="snp-cmdline.platform")
    if any(diagnostics.values()):
        raise ValueError(GPU_DIAGNOSTIC_REFUSAL)
    _require_overlay_free_gpu_build(
        image_path,
        source_manifest_sha256=source_manifest_sha256,
        build_inputs_sha256=source_manifest["build_inputs_sha256"],
    )
    snp_launch = validate_gpu_snp_launch_contract(prediction["launch_contract"])
    validate_gpu_snp_platform_direct_boot_artifacts(
        image_path,
        prediction["artifacts"],
        allow_debug_console=False,
        platform_tables_token=snp_launch["platform_tables"]["token"],
    )
    if launch_contract is not None and launch_contract != prediction["launch_contract"]:
        raise ValueError(
            "the SNP GPU launch contract differs from the one the prediction measured"
        )
    if prediction.get("hardware_evidence") != []:
        raise ValueError("unverified GPU prediction must not assert hardware evidence")
    evidence = GPU_EVIDENCE.verify_gpu_snp_hardware_evidence_sync(
        prediction,
        hardware_evidence_dir,
    )
    document = {
        "schema_version": DIRECT_SNP_GPU_SCHEMA_VERSION,
        "compute_type": "gpu",
        "role": "gpu",
        "tee_type": "sev-snp",
        "provider": "bare-metal",
        "version": version,
        "image": {
            "filename": image_path.name,
            "sha256": sha256_file(image_path),
        },
        "build_flags": {
            "debug_build": debug_build,
            "debug_logging": debug_logging,
            **diagnostics,
        },
        "source_manifest_sha256": source_manifest_sha256,
        "build_inputs_sha256": source_manifest["build_inputs_sha256"],
        "launch_public_key_id": source_manifest["launch_public_key_id"],
        "launch_public_key_epoch": source_manifest["launch_public_key_epoch"],
        "supported_management_modes": list(GPU_PLATFORM_MANAGEMENT_MODES),
        "processor_model": prediction["processor_model"],
        "launch_contract": prediction["launch_contract"],
        "platform_profile_contract": platform_contract.document,
        "platform_profile_contract_sha256": platform_contract.digest_sha256,
        "artifacts": prediction["artifacts"],
        "launch_environments": prediction["launch_environments"],
        "measurements": prediction["measurements"],
        "hardware_evidence": evidence,
    }
    temporary_name = None
    try:
        with tempfile.NamedTemporaryFile("wb", delete=False) as temporary:
            temporary.write(canonical_bytes(document))
            temporary.flush()
            os.fsync(temporary.fileno())
            temporary_name = temporary.name
        return load_gpu_provenance(Path(temporary_name), snp_contract=platform_contract)
    finally:
        if temporary_name is not None:
            Path(temporary_name).unlink(missing_ok=True)


def _load_gpu_snp_platform_provenance_document(
    path: Path,
    document: dict[str, Any],
    contract: GpuPlatformProfileContract | None = None,
) -> dict[str, Any]:
    """Validate a canonical SEV-SNP GPU provenance v5 document."""

    root = _require_exact_keys(
        document,
        {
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
            "processor_model",
            "launch_contract",
            "platform_profile_contract",
            "platform_profile_contract_sha256",
            "artifacts",
            "launch_environments",
            "measurements",
            "hardware_evidence",
        },
        str(path),
    )
    if (
        root["schema_version"] != DIRECT_SNP_GPU_SCHEMA_VERSION
        or root["compute_type"] != "gpu"
        or root["role"] != "gpu"
        or root["tee_type"] != "sev-snp"
        or root["provider"] != "bare-metal"
        or root["supported_management_modes"] != list(GPU_PLATFORM_MANAGEMENT_MODES)
    ):
        raise ValueError(f"{path}: invalid bare-metal SEV-SNP GPU provenance identity")
    validate_version(root["version"])
    image = _require_exact_keys(root["image"], {"filename", "sha256"}, f"{path}:image")
    if not isinstance(image["filename"], str) or not re.fullmatch(
        r"[A-Za-z0-9._+-]+\.qcow2", image["filename"]
    ):
        raise ValueError(f"{path}: invalid GPU image filename")
    _require_sha256(image["sha256"], f"{path}:image.sha256")
    flags = _validate_gpu_build_flags(
        root["build_flags"], f"{path}:build_flags", release=True
    )
    if (flags["debug_logging"] and not flags["debug_build"]) or image[
        "filename"
    ].endswith("-debug.qcow2") != flags["debug_build"]:
        raise ValueError(f"{path}: invalid GPU debug posture")
    # Release provenance binds the canonical (console-free) sidecar with the launch contract's
    # platform-table token, so a v5 document without platform_tables is refused.
    snp_launch = validate_gpu_snp_launch_contract(root["launch_contract"])
    _require_canonical_platform_cmdline(
        root["artifacts"],
        str(path),
        debug_console=False,
        platform_tables_token=snp_launch["platform_tables"]["token"],
    )
    _require_sha256(root["source_manifest_sha256"], f"{path}:source_manifest_sha256")
    _require_sha256(root["build_inputs_sha256"], f"{path}:build_inputs_sha256")
    _require_sha256(root["launch_public_key_id"], f"{path}:launch_public_key_id")
    if (
        not isinstance(root["launch_public_key_epoch"], int)
        or isinstance(root["launch_public_key_epoch"], bool)
        or root["launch_public_key_epoch"] < 1
    ):
        raise ValueError(f"{path}:launch_public_key_epoch must be positive")
    platform_contract = _snp_platform_contract(contract)
    if (
        root["platform_profile_contract"] != platform_contract.document
        or root["platform_profile_contract_sha256"] != platform_contract.digest_sha256
    ):
        raise ValueError(
            f"{path}: embedded GPU platform contract is not the sev-snp document"
        )
    prediction = {
        "schema_version": root["schema_version"],
        "tee_type": root["tee_type"],
        "processor_model": root["processor_model"],
        "platform_profile_contract_sha256": root["platform_profile_contract_sha256"],
        "launch_contract": root["launch_contract"],
        "artifacts": root["artifacts"],
        "launch_environments": root["launch_environments"],
        "measurements": root["measurements"],
        "hardware_evidence": root["hardware_evidence"],
    }
    temporary_name = None
    try:
        with tempfile.NamedTemporaryFile("wb", delete=False) as temporary:
            temporary.write(canonical_bytes(prediction))
            temporary.flush()
            os.fsync(temporary.fileno())
            temporary_name = temporary.name
        validated = load_predicted_gpu_snp_measurements(
            Path(temporary_name),
            version=root["version"],
            contract=platform_contract,
            require_hardware_evidence=True,
        )
    finally:
        if temporary_name is not None:
            Path(temporary_name).unlink(missing_ok=True)
    if validated["artifacts"]["image_sha256"] != image["sha256"]:
        raise ValueError(
            f"{path}: GPU artifact image digest does not match provenance image"
        )
    return root


def create_provenance(
    *,
    image_path: Path,
    measurements: list[dict[str, Any]],
    role: str,
    provider: str,
    tee_type: str,
    version: str,
    required_vcpu_sizes: list[int],
    debug_build: bool,
    debug_logging: bool,
    launch_contract: dict[str, Any] | None = None,
    snp_launch_contract: dict[str, Any] | None = None,
    gcp_keys: dict[str, Any] | None = None,
    sandbox_lower_layers: dict[str, Any] | None = None,
    sandbox_oci_runtimes: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not image_path.is_file():
        raise ValueError(f"image does not exist: {image_path}")
    if (provider == "gcp") != (gcp_keys is not None):
        raise ValueError(
            "GCP provenance is written only from the GCP prediction, and only GCP "
            "provenance carries its keys"
        )
    if sandbox_lower_layers is not None and (provider != "gcp" or role != "chute"):
        raise ValueError(
            f"{SANDBOX_LOWER_LAYERS_KEY} belongs to a sandbox GCP chute provenance only"
        )
    if sandbox_oci_runtimes is not None and sandbox_lower_layers is None:
        raise ValueError(
            f"{SANDBOX_OCI_RUNTIMES_KEY} belongs to a sandbox GCP chute provenance (with "
            f"{SANDBOX_LOWER_LAYERS_KEY}) only"
        )
    validate_version(version)
    if debug_logging and not debug_build:
        raise ValueError("debug_logging=true is invalid when debug_build=false")
    if image_path.name.endswith("-debug.qcow2") != debug_build:
        raise ValueError("image filename and debug_build posture disagree")
    actual_sizes = [entry["vcpus"] for entry in measurements]
    if launch_contract is None and actual_sizes != required_vcpu_sizes:
        raise ValueError(
            f"captured measurement classes {actual_sizes} do not exactly match "
            f"required classes {required_vcpu_sizes}"
        )
    document = {
        "schema_version": SCHEMA_VERSION,
        "image": {
            "filename": image_path.name,
            "sha256": sha256_file(image_path),
        },
        "tee_type": tee_type,
        "provider": provider,
        "role": role,
        "version": version,
        "build_flags": {
            "debug_build": debug_build,
            "debug_logging": debug_logging,
        },
        "gpu_count": 0,
        "expected_gpus": [],
        "required_vcpu_sizes": required_vcpu_sizes,
        "measurements": measurements,
    }
    if launch_contract is not None:
        if tee_type != "tdx" or provider != "bare-metal":
            raise ValueError(
                "launch_contract is valid only for bare-metal TDX provenance"
            )
        if launch_contract["image_sha256"] != document["image"]["sha256"]:
            raise ValueError("launch_contract image_sha256 does not match the image")
        validate_direct_boot_artifacts(image_path, launch_contract)
        document["schema_version"] = DIRECT_TDX_SCHEMA_VERSION
        document.pop("required_vcpu_sizes")
        document["required_profiles"] = [
            {
                "id": entry["profile_id"],
                "vcpus": entry["vcpus"],
                "memory_mib": entry["memory_mib"],
            }
            for entry in measurements
        ]
        document["launch_contract"] = launch_contract
    if snp_launch_contract is not None:
        if (
            launch_contract is not None
            or tee_type != "sev-snp"
            or provider != "bare-metal"
        ):
            raise ValueError("SNP v2 launch contract requires bare-metal SNP")
        contract = validate_snp_launch_contract(snp_launch_contract)
        base = image_path.with_suffix("")
        for name, suffix in (
            ("kernel", ".vmlinuz"),
            ("initrd", ".initrd"),
            ("cmdline", ".snp-cmdline"),
        ):
            if sha256_file(Path(str(base) + suffix)) != contract[name + "_sha256"]:
                raise ValueError("SNP launch sidecar differs from contract")
        document["schema_version"] = 2
        document["launch_contract"] = contract
    # The reproduction cross-checks read the top-level launch key id.
    identity = load_cpu_build_identity(image_path, debug_build=debug_build)
    document["build_identity"] = identity
    document["launch_public_key_id"] = identity["trust_anchors"]["launch_public_key_id"]
    if gcp_keys is not None:
        document.update(gcp_keys)
    if sandbox_lower_layers is not None:
        document[SANDBOX_LOWER_LAYERS_KEY] = validate_sandbox_lower_layers(
            sandbox_lower_layers
        )
    if sandbox_oci_runtimes is not None:
        document[SANDBOX_OCI_RUNTIMES_KEY] = validate_sandbox_oci_runtimes(
            sandbox_oci_runtimes
        )
    if gcp_keys is not None:
        check_gcp_provenance(document)
    return document


def validate_cpu_build_identity(value: Any, label: str) -> dict[str, Any]:
    """Exactly the ``chutes.cpu-build-identity`` v1 grammar."""

    identity = _require_exact_keys(
        value, set(CPU_BUILD_IDENTITY_KEYS), f"{label}:build_identity"
    )
    if (
        identity["schema"] != CPU_BUILD_IDENTITY_SCHEMA
        or type(identity["version"]) is not int
        or identity["version"] != 1
    ):
        raise ValueError(
            f"{label}: build_identity is not a {CPU_BUILD_IDENTITY_SCHEMA} v1 document"
        )
    source = _require_exact_keys(
        identity["source"], set(CPU_BUILD_SOURCE_KEYS), f"{label}:build_identity.source"
    )
    if (
        source["repository"] not in SOURCE_REPOSITORIES
        or not isinstance(source["commit"], str)
        or not SOURCE_COMMIT_RE.fullmatch(source["commit"])
        or not isinstance(source["tree_clean"], bool)
    ):
        raise ValueError(
            f"{label}: build_identity.source must name a chutes-vm-images or sek8s commit "
            "and a boolean tree_clean"
        )
    _require_sha256(
        identity["build_inputs_sha256"], f"{label}:build_identity.build_inputs_sha256"
    )
    anchors = _require_exact_keys(
        identity["trust_anchors"],
        set(CPU_TRUST_ANCHOR_KEYS),
        f"{label}:build_identity.trust_anchors",
    )
    for key in (
        "launch_public_key_id",
        "launch_public_key_sha256",
        "cosign_public_key_sha256",
    ):
        _require_sha256(anchors[key], f"{label}:build_identity.trust_anchors.{key}")
    _require_sha256(
        anchors["validator_ca_sha256"],
        f"{label}:build_identity.trust_anchors.validator_ca_sha256",
        nullable=True,
    )
    for key, pattern in CPU_TRUST_ANCHOR_GRAMMAR:
        if not isinstance(anchors[key], str) or not pattern.fullmatch(anchors[key]):
            raise ValueError(
                f"{label}: build_identity.trust_anchors.{key} is not a valid value"
            )
    if not isinstance(identity["dev_identity"], bool):
        raise ValueError(f"{label}: build_identity.dev_identity must be a JSON boolean")
    return identity


def require_cpu_anchor_files_in_root(
    identity: dict[str, Any], entries: dict[str, dict[str, Any]], label: str
) -> None:
    """The sealed root carries exactly the anchor files the build identity names."""

    anchors = identity["trust_anchors"]
    expected = [(path, anchors[key]) for key, path in CPU_ANCHOR_ROOT_FILES]
    expected.append(
        (
            CPU_MANAGED_CONTROL_URL_FILE,
            hashlib.sha256(
                (anchors["managed_control_url"] + "\n").encode("ascii")
            ).hexdigest(),
        )
    )
    for path, digest in expected:
        entry = entries.get(path)
        if digest is None:
            if entry is not None:
                raise ValueError(
                    f"{label}: the sealed root carries /{path} but the build identity "
                    "names no validator CA"
                )
            continue
        if (
            entry is None
            or entry.get("type") != "file"
            or entry.get("sha256") != digest
        ):
            raise ValueError(
                f"{label}: the sealed root's /{path} does not carry the anchor the "
                "build identity names"
            )


def load_cpu_build_identity(image_path: Path, *, debug_build: bool) -> dict[str, Any]:
    """The canonical ``<base>.build-identity.json`` sidecar beside ``image_path``, its anchors
    cross-checked with the sealed-root manifest: required for a non-debug image, checked for a debug
    image when present.
    """

    base = image_path.with_suffix("")
    path = Path(f"{base}.build-identity.json")
    try:
        payload = path.read_bytes()
    except FileNotFoundError as exc:
        raise ValueError(
            f"CPU provenance requires the build-identity sidecar {path}, which the CPU "
            "playbook's first play writes for every managed build"
        ) from exc
    try:
        document = json.loads(
            payload.decode("ascii"), object_pairs_hook=_reject_duplicate_keys
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{path}: build identity is not JSON") from exc
    if not isinstance(document, dict) or canonical_bytes(document) != payload:
        raise ValueError(f"{path}: build identity is not canonical JSON")
    identity = validate_cpu_build_identity(document, str(path))
    if not debug_build or Path(f"{base}.rootfs-manifest.json").exists():
        require_cpu_anchor_files_in_root(
            identity, load_rootfs_manifest_entries(image_path), str(path)
        )
    return identity


def load_cpu_provenance(path: Path) -> dict[str, Any]:
    """Load canonical signed-input provenance for CPU or storage images.

    The caller verifies the signature; this validates the whole document before a renderer trusts
    any field.
    """

    payload = path.read_bytes()
    try:
        document = json.loads(
            payload.decode("ascii"), object_pairs_hook=_reject_duplicate_keys
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{path}: invalid CPU/storage provenance JSON") from exc
    if payload != canonical_bytes(document):
        raise ValueError(f"{path}: CPU/storage provenance is not canonical JSON")
    if not isinstance(document, dict):
        raise ValueError(f"{path}: CPU/storage provenance root must be an object")

    schema_version = document.get("schema_version")
    snp_v2 = schema_version == 2 and document.get("tee_type") == "sev-snp"
    if snp_v2:
        if document.get("provider") != "bare-metal":
            raise ValueError("SNP v2 provenance requires bare-metal")
        validate_snp_launch_contract(document.get("launch_contract"))
    common_keys = {
        "schema_version",
        "image",
        "tee_type",
        "provider",
        "role",
        "version",
        "build_flags",
        "gpu_count",
        "expected_gpus",
        "measurements",
        "build_identity",
        "launch_public_key_id",
    }
    gcp_keys = (
        set(GCP_PROVENANCE_KEYS)
        if schema_version == SCHEMA_VERSION and document.get("provider") == "gcp"
        else set()
    )
    # Only a sandbox GCP chute document may carry the sandbox blocks (check_gcp_provenance validates them).
    if (
        gcp_keys
        and document.get("role") == "chute"
        and SANDBOX_LOWER_LAYERS_KEY in document
    ):
        gcp_keys = gcp_keys | {SANDBOX_LOWER_LAYERS_KEY}
        if SANDBOX_OCI_RUNTIMES_KEY in document:
            gcp_keys = gcp_keys | {SANDBOX_OCI_RUNTIMES_KEY}
    schema_keys = (
        common_keys | {"required_vcpu_sizes", "launch_contract"}
        if snp_v2
        else (
            common_keys | {"required_vcpu_sizes"} | gcp_keys
            if schema_version == SCHEMA_VERSION
            else (
                common_keys | {"required_profiles", "launch_contract"}
                if schema_version == DIRECT_TDX_SCHEMA_VERSION
                else set()
            )
        )
    )
    if not schema_keys or set(document) != schema_keys:
        raise ValueError(
            f"{path}: unsupported or malformed CPU/storage provenance schema"
        )
    if document["role"] not in {"chute", "storage", "metadata"}:
        raise ValueError(f"{path}: provenance role must be chute, storage or metadata")
    identity = validate_cpu_build_identity(document["build_identity"], str(path))
    if (
        document["launch_public_key_id"]
        != identity["trust_anchors"]["launch_public_key_id"]
    ):
        raise ValueError(
            f"{path}: launch_public_key_id differs from the build identity's launch key id"
        )
    if document["provider"] not in {"gcp", "bare-metal"}:
        raise ValueError(f"{path}: provenance provider must be gcp or bare-metal")
    if document["tee_type"] not in {"tdx", "sev-snp"}:
        raise ValueError(f"{path}: provenance tee_type must be tdx or sev-snp")
    validate_version(document["version"])
    if document["gpu_count"] != 0 or document["expected_gpus"] != []:
        raise ValueError(f"{path}: provenance is not CPU/storage-only")

    image = _require_exact_keys(
        document["image"], {"filename", "sha256"}, f"{path}:image"
    )
    if not isinstance(image["filename"], str) or not re.fullmatch(
        r"[A-Za-z0-9._+-]+\.qcow2", image["filename"]
    ):
        raise ValueError(f"{path}: image.filename must name a qcow2")
    _require_sha256(image["sha256"], f"{path}:image.sha256")
    flags = _require_exact_keys(
        document["build_flags"],
        {"debug_build", "debug_logging"},
        f"{path}:build_flags",
    )
    if (
        any(not isinstance(value, bool) for value in flags.values())
        or (flags["debug_logging"] and not flags["debug_build"])
        or image["filename"].endswith("-debug.qcow2") != flags["debug_build"]
    ):
        raise ValueError(f"{path}: invalid provenance debug posture")

    temporary_name = None
    try:
        if schema_version == SCHEMA_VERSION or snp_v2:
            required_sizes = document["required_vcpu_sizes"]
            if (
                not isinstance(required_sizes, list)
                or not required_sizes
                or required_sizes != sorted(set(required_sizes))
                or any(
                    not isinstance(value, int) or isinstance(value, bool) or value <= 0
                    for value in required_sizes
                )
            ):
                raise ValueError(f"{path}: invalid required_vcpu_sizes")
            with tempfile.NamedTemporaryFile("wb", delete=False) as temporary:
                temporary.write(
                    canonical_bytes({"measurements": document["measurements"]})
                )
                temporary.flush()
                os.fsync(temporary.fileno())
                temporary_name = temporary.name
            measurements = load_captured_measurements(
                Path(temporary_name),
                tee_type=document["tee_type"],
                provider=document["provider"],
                role=document["role"],
                version=document["version"],
                required_vcpu_sizes=required_sizes,
                require_vcpu_order=True,
            )
        else:
            if document["tee_type"] != "tdx" or document["provider"] != "bare-metal":
                raise ValueError(
                    f"{path}: schema-v2 provenance requires bare-metal TDX"
                )
            prediction = {
                "schema_version": schema_version,
                "launch_contract": document["launch_contract"],
                "measurements": document["measurements"],
            }
            with tempfile.NamedTemporaryFile("wb", delete=False) as temporary:
                temporary.write(canonical_bytes(prediction))
                temporary.flush()
                os.fsync(temporary.fileno())
                temporary_name = temporary.name
            measurements, launch_contract = load_predicted_tdx_measurements(
                Path(temporary_name),
                role=document["role"],
                version=document["version"],
            )
            if launch_contract != document["launch_contract"]:
                raise ValueError(f"{path}: launch contract changed during validation")
            required_profiles = document["required_profiles"]
            expected_profiles = [
                {
                    "id": entry["profile_id"],
                    "vcpus": entry["vcpus"],
                    "memory_mib": entry["memory_mib"],
                }
                for entry in measurements
            ]
            if required_profiles != expected_profiles:
                raise ValueError(
                    f"{path}: required_profiles do not exactly match measurements"
                )
        if measurements != document["measurements"]:
            raise ValueError(
                f"{path}: provenance measurements are not canonically normalized"
            )
        if gcp_keys:
            check_gcp_provenance(document, str(path))
    finally:
        if temporary_name is not None:
            Path(temporary_name).unlink(missing_ok=True)
    return document


def write_atomic(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as outfile:
            outfile.write(payload)
            outfile.flush()
            os.fsync(outfile.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def sign_provenance(
    payload_path: Path,
    signature_path: Path,
    signing_key: Path,
    *,
    cosign_binary: str,
) -> None:
    if not signing_key.is_file() or signing_key.is_symlink():
        raise ValueError(
            f"provenance signing key must be a regular non-symlink file: {signing_key}"
        )
    resolved_key = signing_key.resolve(strict=True)
    if resolved_key.is_relative_to(REPO_ROOT):
        raise ValueError("provenance signing key must be external to the repository")
    mode = stat.S_IMODE(resolved_key.stat().st_mode)
    if mode != 0o600:
        raise ValueError(
            f"provenance signing key must have mode 0600, got {mode:04o}: {resolved_key}"
        )
    signature_path.parent.mkdir(parents=True, exist_ok=True)
    # No shell; every operator-provided value remains a distinct argv field.
    process = subprocess.run(  # nosec B603
        [
            cosign_binary,
            "sign-blob",
            "--yes",
            "--tlog-upload=false",
            "--key",
            str(signing_key),
            "--output-signature",
            str(signature_path),
            str(payload_path),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    if process.returncode != 0:
        detail = (process.stderr or process.stdout or "").strip()
        raise RuntimeError(f"cosign sign-blob failed: {detail[-1000:]}")


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--role", required=True, choices=("chute", "storage", "gpu", "metadata"))
    parser.add_argument("--provider", required=True, choices=("bare-metal", "gcp"))
    parser.add_argument("--tee-type", required=True, choices=("sev-snp", "tdx"))
    parser.add_argument("--version", required=True)
    parser.add_argument("--required-vcpus", type=parse_vcpu_sizes)
    parser.add_argument("--debug-build", required=True, type=parse_bool)
    parser.add_argument("--debug-logging", required=True, type=parse_bool)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--snp-matrix", type=Path)
    inputs.add_argument("--captured-measurements", type=Path)
    inputs.add_argument("--predicted-tdx-measurements", type=Path)
    inputs.add_argument("--predicted-gpu-measurements", type=Path)
    inputs.add_argument(
        "--predicted-gcp-measurements",
        type=Path,
        help="The build's GCP prediction, the only GCP source; its literals come from the reference "
        "build of --gce-firmware-index.",
    )
    parser.add_argument("--gce-firmware-index", type=Path)
    parser.add_argument("--gcp-firmware-acceptance", choices=GCP_FIRMWARE_ACCEPTANCES)
    parser.add_argument(
        "--gcp-topology",
        choices=GCP_TDX_TOPOLOGIES + (GCP_ALL_TOPOLOGIES,),
        help="the prediction rows' disk topology (pd1: one data disk attached at create; TDX); "
        "all: every row, each named by its own topology (the sandbox class's one release)",
    )
    parser.add_argument("--processor-model")
    parser.add_argument(
        "--snp-policy",
        type=parse_snp_policy,
        help="Sandbox GCP SEV-SNP builds: the guest policy of every row's snp_platform_policy "
        "(with --processor-model); each capture checks its live report against it.",
    )
    parser.add_argument(
        "--snp-expected-vmpl",
        type=int,
        help="Sandbox GCP SEV-SNP builds: the VMPL every live report must show.",
    )
    parser.add_argument(
        "--snp-min-tcb",
        type=parse_min_tcb,
        help="Sandbox GCP SEV-SNP builds: the TCB floor every report must meet (default: "
        "chutes-attest's baseline for --processor-model).",
    )
    parser.add_argument("--snp-launch-contract", type=Path)
    parser.add_argument(
        "--sandbox-lower-layers",
        type=Path,
        help="A sandbox GCP build's lower-layer record (a probe of the image's podman), signed as "
        "sandbox_lower_layers.",
    )
    parser.add_argument(
        "--sandbox-oci-runtimes",
        type=Path,
        help="A standard sandbox GCP build's gVisor runtime record, signed as sandbox_oci_runtimes.",
    )
    parser.add_argument("--source-manifest-sha256")
    parser.add_argument("--source-manifest", type=Path)
    parser.add_argument("--gpu-hardware-evidence-dir", type=Path)
    parser.add_argument(
        "--static-qualification-target-profile",
        help=(
            "Emit a purpose-bound, non-release GPU static qualification for "
            "this target profile instead of final provenance"
        ),
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--signature-output", type=Path)
    parser.add_argument("--signing-key", type=Path)
    parser.add_argument("--cosign-binary", default="cosign")
    parser.add_argument("--allow-unsigned-debug", action="store_true")
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Emit canonical unsigned input for reproduction; cannot publish or finalize",
    )
    parser.add_argument("--reproduction", type=Path)
    parser.add_argument("--reproduction-signature", type=Path)
    parser.add_argument("--reproduction-public-key", type=Path)
    parser.add_argument("--reproduction-builder-keys", type=Path)
    args = parser.parse_args(argv[1:])

    launch_contract = None
    gpu_prediction = None
    gpu_platform = False
    gpu_snp = False
    gcp_keys = None
    if args.provider == "gcp" and not args.predicted_gcp_measurements:
        raise ValueError(
            "GCP provenance is written only from --predicted-gcp-measurements ("
            "--captured-measurements never defines a GCP value)"
        )
    snp_platform_inputs = (args.snp_policy, args.snp_expected_vmpl, args.snp_min_tcb)
    if any(value is not None for value in snp_platform_inputs) and (
        not args.predicted_gcp_measurements
        or args.tee_type != "sev-snp"
        or args.snp_policy is None
        or args.snp_expected_vmpl is None
    ):
        raise ValueError(
            "--snp-policy and --snp-expected-vmpl (with optionally --snp-min-tcb) are valid only "
            "together, for GCP SEV-SNP provenance written from --predicted-gcp-measurements"
        )
    if args.sandbox_lower_layers is not None and (
        not args.predicted_gcp_measurements or args.role != "chute"
    ):
        raise ValueError(
            "--sandbox-lower-layers is valid only for a GCP chute (sandbox) provenance written "
            "from --predicted-gcp-measurements"
        )
    if args.sandbox_oci_runtimes is not None and args.sandbox_lower_layers is None:
        raise ValueError(
            "--sandbox-oci-runtimes is valid only with --sandbox-lower-layers (a sandbox GCP "
            "chute provenance)"
        )
    if (
        args.gce_firmware_index is not None
        or args.gcp_firmware_acceptance is not None
        or args.gcp_topology is not None
    ) and not args.predicted_gcp_measurements:
        raise ValueError(
            "--gce-firmware-index, --gcp-firmware-acceptance and --gcp-topology are valid "
            "only with --predicted-gcp-measurements"
        )
    if args.role == "gpu":
        if (
            args.tee_type not in {"tdx", "sev-snp"}
            or args.provider != "bare-metal"
            or not args.predicted_gpu_measurements
        ):
            raise ValueError(
                "role=gpu requires bare-metal TDX or SEV-SNP and "
                "--predicted-gpu-measurements"
            )
        with args.predicted_gpu_measurements.open(encoding="ascii") as infile:
            peeked = json.load(infile, object_pairs_hook=_reject_duplicate_keys)
        gpu_platform = (
            isinstance(peeked, dict)
            and peeked.get("schema_version") == DIRECT_TDX_GPU_SCHEMA_VERSION_V4
        )
        # A schema-version-5 prediction is the SEV-SNP GPU stream's, and only it.
        gpu_snp = (
            isinstance(peeked, dict)
            and peeked.get("schema_version") == DIRECT_SNP_GPU_SCHEMA_VERSION
        )
        if gpu_snp != (args.tee_type == "sev-snp"):
            raise ValueError(
                "role=gpu with --tee-type sev-snp requires the SEV-SNP (schema-version "
                "5) prediction, and a schema-version 5 prediction requires sev-snp"
            )
        if gpu_snp:
            gpu_prediction = load_predicted_gpu_snp_measurements(
                args.predicted_gpu_measurements,
                version=args.version,
                require_hardware_evidence=False,
            )
            if args.snp_launch_contract is not None:
                launch_contract = validate_gpu_snp_launch_contract(
                    json.loads(args.snp_launch_contract.read_bytes())
                )
        elif gpu_platform:
            gpu_prediction = load_predicted_gpu_platform_measurements(
                args.predicted_gpu_measurements,
                version=args.version,
                require_hardware_evidence=False,
            )
        else:
            gpu_prediction = load_predicted_gpu_measurements(
                args.predicted_gpu_measurements,
                version=args.version,
                require_hardware_evidence=False,
            )
        if (
            args.static_qualification_target_profile is not None
            and not gpu_platform
            and not gpu_snp
        ):
            raise ValueError(
                "GPU static qualification requires platform-only schema-v4 prediction"
            )
        if (
            args.static_qualification_target_profile is not None
            and args.gpu_hardware_evidence_dir is not None
        ):
            raise ValueError(
                "GPU static qualification forbids hardware evidence; use final "
                "provenance after target capture"
            )
        if (
            args.static_qualification_target_profile is None
            and args.gpu_hardware_evidence_dir is None
        ):
            raise ValueError(
                "role=gpu requires --gpu-hardware-evidence-dir with real quote/CCEL evidence"
            )
        if args.source_manifest is None or args.source_manifest_sha256 is None:
            raise ValueError(
                "role=gpu requires the pipeline-generated --source-manifest and digest"
            )
        measurements = gpu_prediction["measurements"]
    elif args.predicted_gpu_measurements:
        raise ValueError("--predicted-gpu-measurements is valid only for role=gpu")
    elif args.gpu_hardware_evidence_dir is not None:
        raise ValueError("--gpu-hardware-evidence-dir is valid only for role=gpu")
    elif args.static_qualification_target_profile is not None:
        raise ValueError(
            "--static-qualification-target-profile is valid only for role=gpu"
        )
    elif args.snp_matrix:
        if args.tee_type != "sev-snp" or args.provider != "bare-metal":
            raise ValueError("--snp-matrix is only valid for bare-metal sev-snp")
        if not args.processor_model or not re.fullmatch(
            r"[A-Za-z0-9-]+", args.processor_model
        ):
            raise ValueError("--processor-model is required for --snp-matrix")
        matrix = parse_matrix(args.snp_matrix)
        prefix = args.role if args.role in {"storage", "metadata"} else "cpu"
        processor_slug = args.processor_model.lower()
        measurements = [
            {
                "name": (
                    f"{prefix}-baremetal-snp-{processor_slug}-"
                    f"{args.version}-{vcpus}vcpu"
                ),
                "vcpus": vcpus,
                "values": {"measurement": measurement},
            }
            for vcpus, measurement in sorted(matrix.items())
        ]
    elif args.predicted_gcp_measurements:
        if args.provider != "gcp" or args.gce_firmware_index is None:
            raise ValueError(
                "--predicted-gcp-measurements requires --provider gcp and --gce-firmware-index"
            )
        measurements, gcp_keys = load_predicted_gcp_measurements(
            args.predicted_gcp_measurements,
            args.gce_firmware_index,
            tee_type=args.tee_type,
            role=args.role,
            version=args.version,
            acceptance=args.gcp_firmware_acceptance or "endorsed",
            debug_build=args.debug_build,
            dev_identity=load_cpu_build_identity(
                args.image, debug_build=args.debug_build
            )["dev_identity"],
            processor_model=args.processor_model,
            topology=args.gcp_topology,
        )
        if args.snp_policy is not None:
            measurements = with_gcp_snp_platform_policy(
                measurements,
                gcp_snp_platform_policy(
                    processor_model=args.processor_model,
                    policy=args.snp_policy,
                    expected_vmpl=args.snp_expected_vmpl,
                    min_tcb=args.snp_min_tcb,
                ),
            )
        predicted_sizes = [entry["vcpus"] for entry in measurements]
        if args.required_vcpus is not None and args.required_vcpus != predicted_sizes:
            raise ValueError(
                f"--required-vcpus {args.required_vcpus} differs from the prediction's "
                f"rows {predicted_sizes}"
            )
        args.required_vcpus = predicted_sizes
    elif args.predicted_tdx_measurements:
        if args.tee_type != "tdx" or args.provider != "bare-metal":
            raise ValueError(
                "--predicted-tdx-measurements is only valid for bare-metal tdx"
            )
        measurements, launch_contract = load_predicted_tdx_measurements(
            args.predicted_tdx_measurements,
            role=args.role,
            version=args.version,
        )
    else:
        measurements = load_captured_measurements(
            args.captured_measurements,
            tee_type=args.tee_type,
            provider=args.provider,
            role=args.role,
            version=args.version,
        )
    if (
        launch_contract is None
        and gpu_prediction is None
        and args.required_vcpus is None
    ):
        raise ValueError(
            "--required-vcpus is required for SNP and captured measurements"
        )

    if gpu_prediction is not None and args.static_qualification_target_profile:
        document = create_gpu_static_qualification(
            image_path=args.image,
            prediction=gpu_prediction,
            version=args.version,
            debug_build=args.debug_build,
            debug_logging=args.debug_logging,
            source_manifest_sha256=args.source_manifest_sha256,
            source_manifest_path=args.source_manifest,
            target_profile_id=args.static_qualification_target_profile,
        )
    elif gpu_snp:
        document = create_gpu_snp_platform_provenance(
            image_path=args.image,
            prediction=gpu_prediction,
            version=args.version,
            debug_build=args.debug_build,
            debug_logging=args.debug_logging,
            source_manifest_sha256=args.source_manifest_sha256,
            source_manifest_path=args.source_manifest,
            hardware_evidence_dir=args.gpu_hardware_evidence_dir,
            launch_contract=launch_contract,
        )
    elif gpu_prediction is not None:
        creator = (
            create_gpu_platform_provenance if gpu_platform else create_gpu_provenance
        )
        document = creator(
            image_path=args.image,
            prediction=gpu_prediction,
            version=args.version,
            debug_build=args.debug_build,
            debug_logging=args.debug_logging,
            source_manifest_sha256=args.source_manifest_sha256,
            source_manifest_path=args.source_manifest,
            hardware_evidence_dir=args.gpu_hardware_evidence_dir,
        )
    else:
        if args.source_manifest_sha256 is not None or args.source_manifest is not None:
            raise ValueError("--source-manifest inputs are valid only for role=gpu")
        document = create_provenance(
            image_path=args.image,
            measurements=measurements,
            role=args.role,
            provider=args.provider,
            tee_type=args.tee_type,
            version=args.version,
            required_vcpu_sizes=args.required_vcpus or [],
            debug_build=args.debug_build,
            debug_logging=args.debug_logging,
            launch_contract=launch_contract,
            snp_launch_contract=(
                json.loads(args.snp_launch_contract.read_bytes())
                if args.snp_launch_contract
                else None
            ),
            gcp_keys=gcp_keys,
            sandbox_lower_layers=(
                load_sandbox_lower_layers(args.sandbox_lower_layers)
                if args.sandbox_lower_layers is not None
                else None
            ),
            sandbox_oci_runtimes=(
                load_sandbox_oci_runtimes(args.sandbox_oci_runtimes)
                if args.sandbox_oci_runtimes is not None
                else None
            ),
        )
    write_atomic(args.output, canonical_bytes(document))

    if args.prepare_only:
        if args.signing_key or args.signature_output:
            raise ValueError("prepare-only cannot sign provenance")
        return 0
    if args.reproduction:
        from reproduction_contract import (
            load_builder_keys,
            load_document,
            sha256_file,
            validate_reproduction,
            verify_signature,
        )

        if not args.reproduction_signature or not args.reproduction_public_key:
            raise ValueError(
                "reproduction requires its signature and trusted public key"
            )
        # Both builder records verify under the builder-key registry.
        if not args.reproduction_builder_keys:
            raise ValueError(
                "reproduction requires the builder-key registry "
                "(--reproduction-builder-keys)"
            )
        verify_signature(
            args.reproduction, args.reproduction_signature, args.reproduction_public_key
        )
        validate_reproduction(
            load_document(args.reproduction),
            builder_keys=load_builder_keys(args.reproduction_builder_keys),
            comparison_public_key=args.reproduction_public_key,
            artifacts={
                "qcow2": sha256_file(args.image),
                "provenance": sha256_file(args.output),
            },
        )

    signature_path = args.signature_output or Path(f"{args.output}.sig")
    if args.signing_key:
        sign_provenance(
            args.output,
            signature_path,
            args.signing_key,
            cosign_binary=args.cosign_binary,
        )
        print(f"{args.output}\n{signature_path}")
    elif args.allow_unsigned_debug and args.debug_build:
        print(args.output)
    else:
        raise ValueError(
            "a provenance --signing-key is required; only an explicit "
            "--allow-unsigned-debug debug build may omit it"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
