"""Measured, fail-closed pre-service gate for the platform-only GPU image.

Refuses a miner-mode boot and any miner-stack component the measured miner-absence manifest
lists (the same check runs at build time with ``--check-miner-absence``). The signed claim
envelope's schema selects the V1 reservation path or the per-workload lease path; any other
schema fails closed.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import stat
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from chutes_agent.gpu_claims import (
    canonical_gpu_claim_bytes,
    parse_exact_gpu_claims,
    parse_exact_signed_gpu_claims,
)
from chutes_agent.gpu_workload_claims import (
    OWNER_WORKLOAD_CLAIMS_SCHEMA,
    SIGNED_WORKLOAD_CLAIMS_SCHEMAS,
    parse_exact_signed_workload_gpu_claims,
    parse_exact_workload_gpu_claims,
    verify_signed_workload_gpu_claims,
)
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec

SOURCE_SCHEMA = "chutes.gpu-artifact-source"
# Version 3: each profile record carries its effective multi-GPU mode and NVSwitch count, and
# the record declares the two dev diagnostic switches.
SOURCE_VERSION = 3
SOURCE_DIAGNOSTIC_KEYS = frozenset({"debug_console", "serial_journal"})
# The kernel cmdline grammar names both modes so a miner
# boot is rejected with an explicit refusal, never a parse ambiguity.
MODES = ("platform", "miner")
PLATFORM_MODES = ("platform",)
MINER_ABSENCE_SCHEMA = "chutes.gpu-miner-absence"
MINER_ABSENCE_VERSION = 1
MINER_ABSENCE_PATH = Path("/etc/chutes-gpu/miner-absence.json")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
# X.Y.Z, or X.Y.Z+<release label>.
_RELEASE_VERSION_RE = re.compile(
    r"(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)"
    r"(?:\+[0-9A-Za-z]+(?:[.-][0-9A-Za-z]+)*)?"
)
_PROFILE_KEYS = frozenset(
    {"status", "multi_gpu_mode", "nvswitch_count", "expected_gpu_identifiers"}
)
_MULTI_GPU_MODES = frozenset({"none", "protected-pcie", "nvle"})


def _valid_profile_record(profile: Any) -> bool:
    """One exact v3 measured profile record (the effective mode always explicit)."""

    if not isinstance(profile, dict) or set(profile) != _PROFILE_KEYS:
        return False
    mode, count = profile["multi_gpu_mode"], profile["nvswitch_count"]
    return (
        profile["status"] in {"active", "inactive"}
        and mode in _MULTI_GPU_MODES
        and isinstance(count, int)
        and not isinstance(count, bool)
        and (1 <= count <= 64 if mode == "protected-pcie" else count == 0)
        and isinstance(profile["expected_gpu_identifiers"], list)
        and bool(profile["expected_gpu_identifiers"])
    )


class GpuBootGateError(RuntimeError):
    pass


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise GpuBootGateError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _load_json_bytes(payload: bytes, label: str) -> dict[str, Any]:
    try:
        value = json.loads(
            payload.decode("ascii"),
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=lambda item: (_ for _ in ()).throw(
                GpuBootGateError(f"invalid JSON constant in {label}: {item}")
            ),
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise GpuBootGateError(f"{label} is not canonical ASCII JSON") from exc
    if not isinstance(value, dict):
        raise GpuBootGateError(f"{label} must be a JSON object")
    return value


def _read_private_regular(path: Path, label: str) -> bytes:
    try:
        metadata = os.lstat(path)
    except OSError as exc:
        raise GpuBootGateError(f"{label} is unavailable: {path}") from exc
    if (
        not stat.S_ISREG(metadata.st_mode)
        or stat.S_ISLNK(metadata.st_mode)
        or metadata.st_nlink != 1
    ):
        raise GpuBootGateError(f"{label} is not one regular file: {path}")
    return path.read_bytes()


def _read_scalar(config_dir: Path, name: str) -> str:
    payload = _read_private_regular(config_dir / name, name)
    try:
        value = payload.decode("ascii")
    except UnicodeDecodeError as exc:
        raise GpuBootGateError(f"{name} is not ASCII") from exc
    if not value or value != value.strip() or "\x00" in value:
        raise GpuBootGateError(f"{name} is not one canonical scalar")
    return value


# With an initrd, the pinned OVMF (edk2 X86QemuLoadImageLib) adds an "initrd=initrd" load option to
# the measured command line (guest-tools/tdx-measure/src/kernel.rs); sidecar_command_line holds the
# TDX and SEV-SNP rules.
# Kernel load option, not a secret (bandit B105 false positive).
FIRMWARE_INITRD_TOKEN = "initrd=initrd"  # nosec B105
_TDX_SIDECAR_BODY_RE = re.compile(r"[\x21-\x7e]+(?: [\x21-\x7e]+)*")

# Added by a gpu_debug_console build; accepted, and then required, only when the measured source
# declares diagnostics.debug_console. Kernel argument, not a secret (bandit B105 false positive).
DEBUG_CONSOLE_TOKEN = "console=ttyS0,115200n8"  # nosec B105

# Every GPU sidecar has efi=noruntime after management_mode=; an SEV-SNP sidecar then has one
# chutes.platform_tables= token (1-16 ascending 96-hex members). Not secrets (bandit B105).
EFI_NORUNTIME_TOKEN = "efi=noruntime"  # nosec B105
PLATFORM_TABLES_KEY = "chutes.platform_tables="  # nosec B105
PLATFORM_TABLES_MAX_MEMBERS = 16
# The kernel lock of an owner's image and of an owner VM's stage 0, after efi=noruntime (roles/dm-verity renders
# the same words).
# The measured caller requires it; every other GPU image boots without it.
KERNEL_LOCK_TOKENS = (  # nosec B105
    "lockdown=integrity",
    "module.sig_enforce=1",
    "module_blacklist=vfio,uio,nouveau",
    "sysctl.kernel.kexec_load_disabled=1",
)
_PLATFORM_TABLES_MEMBER_RE = re.compile(r"^[0-9a-f]{96}$")

# Installed by a gpu_guest_serial_journal build; its presence must equal the measured
# ``diagnostics.serial_journal``.
SERIAL_JOURNAL_DROPIN = (
    "etc/systemd/journald.conf.d/99-zz-chutes-dev-serial-journal.conf"
)

# Boot hardening tokens, in this order between fastboot and ro; the byte-identical copies are
# checked by tests/unit/test_cmdline_hardening_contract.py.
#   panic=1                        reboot on panic instead of an initramfs shell
#   systemd.import_credentials=no  ignore host-supplied SMBIOS/fw_cfg credentials
#   systemd.ssh_auto=no            no sshd on a host-added AF_VSOCK device
# Kernel arguments, not secrets (bandit B105 false positive).
CMDLINE_HARDENING_TOKENS = (  # nosec B105
    "panic=1",
    "systemd.import_credentials=no",
    "systemd.ssh_auto=no",
)


# The TEE device nodes (chutes_guest_services.providers.base DEV_TDX_GUEST / DEV_SEV_GUEST). The GPU
# gates and the registrar read them, never ``detect_tee_type()`` and its ``CHUTES_TEE_TYPE`` override.
TEE_DEVICE_NODES = (("tdx", "/dev/tdx_guest"), ("sev-snp", "/dev/sev-guest"))
GPU_TEE_TYPES = frozenset(tee for tee, _node in TEE_DEVICE_NODES)


def device_tee_type(*, root: Path = Path("/")) -> str:
    """``tdx`` or ``sev-snp`` iff exactly one guest TEE device node exists; else refused."""

    present = [
        tee for tee, node in TEE_DEVICE_NODES if (root / node.lstrip("/")).exists()
    ]
    if len(present) != 1:
        raise GpuBootGateError(
            "exactly one TEE guest device node (/dev/tdx_guest or /dev/sev-guest) must "
            f"exist; found {present or 'none'}"
        )
    return present[0]


SOURCE_MANIFEST_PATH = Path("/etc/chutes-gpu/artifact-source.json")
GUEST_ROOT = Path("/")


def measured_gpu_tee_type(
    source_manifest_path: Path | None = None, *, device_root: Path | None = None
) -> str:
    """The measured artifact source's TEE, which must be the guest device node's."""

    source = _load_source_manifest(
        SOURCE_MANIFEST_PATH if source_manifest_path is None else source_manifest_path
    )
    device = device_tee_type(root=GUEST_ROOT if device_root is None else device_root)
    if source["tee_type"] != device:
        raise GpuBootGateError(
            "GPU artifact source TEE differs from the guest's TEE device node"
        )
    return source["tee_type"]


def verity_cmdline_tokens(roothash: str) -> list[str]:
    """The exact measured verity command line tokens before any mode suffix."""

    return [
        "root=/dev/mapper/verity-root",
        f"verity.roothash={roothash}",
        "fastboot",
        *CMDLINE_HARDENING_TOKENS,
        "ro",
    ]


def sidecar_command_line(command_line: str, *, tee_type: str) -> str:
    """Return the measured sidecar form of the firmware-observed command line.

    TDX: byte-exact ``"initrd=initrd " + <sidecar line>`` (one trailing newline
    optional). SEV-SNP: exactly one ``initrd=initrd`` token at either end, after
    whitespace normalisation. Any other TEE refuses.
    """

    if tee_type == "tdx":
        text = command_line[:-1] if command_line.endswith("\n") else command_line
        prefix = FIRMWARE_INITRD_TOKEN + " "
        body = text[len(prefix) :] if text.startswith(prefix) else ""
        if not _TDX_SIDECAR_BODY_RE.fullmatch(body) or (
            FIRMWARE_INITRD_TOKEN in body.split(" ")
        ):
            raise GpuBootGateError(
                "TDX kernel command line must be exactly the firmware-synthesized "
                "initrd load option followed by the measured sidecar, separated by "
                "single spaces"
            )
        return body
    if tee_type == "sev-snp":
        tokens = command_line.strip().split()
        positions = [
            index
            for index, token in enumerate(tokens)
            if token == FIRMWARE_INITRD_TOKEN
        ]
        if len(positions) != 1 or positions[0] not in (0, len(tokens) - 1):
            raise GpuBootGateError(
                "kernel command line must carry exactly one firmware-synthesized "
                "initrd load option at either end"
            )
        del tokens[positions[0]]
        return " ".join(tokens)
    raise GpuBootGateError(f"no kernel command line rule for TEE type {tee_type!r}")


def platform_tables_token(token: str) -> str:
    """``token`` is one well-formed platform-table token (returned unchanged)."""

    if not isinstance(token, str) or not token.startswith(PLATFORM_TABLES_KEY):
        raise GpuBootGateError("platform-table token must start with its key")
    members = token[len(PLATFORM_TABLES_KEY) :].split(",")
    if not 1 <= len(members) <= PLATFORM_TABLES_MAX_MEMBERS or any(
        not _PLATFORM_TABLES_MEMBER_RE.fullmatch(member) for member in members
    ):
        raise GpuBootGateError(
            "platform-table token must carry 1-16 members of 96 lowercase hex digits"
        )
    if any(left >= right for left, right in zip(members, members[1:])):
        raise GpuBootGateError(
            "platform-table token members must be strictly ascending"
        )
    return token


def parse_kernel_mode(
    command_line: str,
    *,
    tee_type: str,
    debug_console: bool,
    kernel_lock: tuple[str, ...] = (),
) -> tuple[str, str]:
    """Mode and verity root hash of the exact measured command line.

    ``debug_console`` is the measured artifact source's declaration: the console
    token is required when it is true and refused otherwise. TDX
    ``... management_mode=<mode> efi=noruntime[ console]``; SEV-SNP ``...
    management_mode=platform efi=noruntime chutes.platform_tables=<set>[ console]`` with
    exactly one well-formed token, whose membership the checking firmware decided.
    ``kernel_lock`` are the tokens the caller's image has after ``efi=noruntime``.
    """

    if not isinstance(debug_console, bool):
        raise GpuBootGateError("the debug-console declaration must be a boolean")
    tokens = sidecar_command_line(command_line, tee_type=tee_type).split(" ")
    modes = [
        token.split("=", 1)[1]
        for token in tokens
        if token.startswith("management_mode=")
    ]
    roots = [
        token.split("=", 1)[1]
        for token in tokens
        if token.startswith("verity.roothash=")
    ]
    if len(modes) != 1 or modes[0] not in MODES:
        raise GpuBootGateError(
            "kernel command line must contain exactly one canonical management mode"
        )
    if len(roots) != 1 or not _SHA256_RE.fullmatch(roots[0]):
        raise GpuBootGateError(
            "kernel command line must contain exactly one lowercase verity root hash"
        )
    expected = [
        *verity_cmdline_tokens(roots[0]),
        f"management_mode={modes[0]}",
        EFI_NORUNTIME_TOKEN,
        *kernel_lock,
    ]
    if tee_type == "sev-snp":
        named = [
            token
            for token in tokens
            if token == PLATFORM_TABLES_KEY[:-1]
            or token.startswith(PLATFORM_TABLES_KEY)
        ]
        if len(named) != 1:
            raise GpuBootGateError(
                "SEV-SNP kernel command line must carry exactly one platform-table token"
            )
        expected.append(platform_tables_token(named[0]))
    if debug_console:
        expected.append(DEBUG_CONSOLE_TOKEN)
    if tokens != expected:
        raise GpuBootGateError(
            "kernel command line differs from the immutable GPU dm-verity contract"
            + (
                " (the measured artifact declares the diagnostic console token)"
                if debug_console
                else ""
            )
        )
    return modes[0], roots[0]


def _measured_source_and_tee(
    source_manifest_path: Path, device_root: Path
) -> tuple[dict[str, Any], str]:
    source = _load_source_manifest(source_manifest_path)
    # The measured artifact's TEE is the TEE of this guest's device node.
    tee_type = device_tee_type(root=device_root)
    if source["tee_type"] != tee_type:
        raise GpuBootGateError(
            "GPU artifact source TEE differs from the guest's TEE device node"
        )
    return source, tee_type


def measured_kernel_mode(
    command_line: str,
    *,
    source_manifest_path: Path,
    device_root: Path,
    kernel_lock: tuple[str, ...] = (),
) -> tuple[str, str]:
    """``(mode, roothash)`` under this image's measured rules: the device TEE selects the
    firmware-token rule and ``diagnostics.debug_console`` decides the console token.
    ``kernel_lock`` as in ``parse_kernel_mode``."""

    source, tee_type = _measured_source_and_tee(source_manifest_path, device_root)
    return parse_kernel_mode(
        command_line,
        tee_type=tee_type,
        debug_console=source["diagnostics"]["debug_console"],
        kernel_lock=kernel_lock,
    )


def _load_source_manifest(path: Path) -> dict[str, Any]:
    manifest = _load_json_bytes(
        _read_private_regular(path, "GPU artifact source manifest"),
        "GPU artifact source manifest",
    )
    expected_keys = {
        "schema",
        "version",
        "source_identity",
        "compute_type",
        "tee_type",
        "boot_mode",
        "root_mode",
        "management_modes",
        "profile_contract_sha256",
        "source_manifest_sha256",
        "build_inputs_sha256",
        "launch_public_key_id",
        "launch_public_key_epoch",
        "profiles",
        "nvidia_driver_version",
        "nvidia_container_toolkit_version",
        "diagnostics",
    }
    if set(manifest) != expected_keys:
        raise GpuBootGateError("GPU artifact source manifest fields are not canonical")
    diagnostics = manifest["diagnostics"]
    if (
        not isinstance(diagnostics, dict)
        or set(diagnostics) != SOURCE_DIAGNOSTIC_KEYS
        or any(not isinstance(value, bool) for value in diagnostics.values())
    ):
        raise GpuBootGateError(
            "GPU artifact source diagnostics must declare exactly debug_console and "
            "serial_journal as booleans"
        )
    if (
        manifest["schema"] != SOURCE_SCHEMA
        or manifest["version"] != SOURCE_VERSION
        # This value lives on the measured root. verify_boot below still requires
        # exact equality with the validator-signed image_version for each launch.
        or not isinstance(manifest["source_identity"], str)
        or not _RELEASE_VERSION_RE.fullmatch(manifest["source_identity"])
        or manifest["compute_type"] != "gpu"
        or manifest["tee_type"] not in GPU_TEE_TYPES
        or manifest["boot_mode"] != "direct"
        or manifest["root_mode"] != "dm-verity"
        or manifest["management_modes"] != list(PLATFORM_MODES)
        or not _SHA256_RE.fullmatch(str(manifest["profile_contract_sha256"]))
        or not _SHA256_RE.fullmatch(str(manifest["source_manifest_sha256"]))
        or not _SHA256_RE.fullmatch(str(manifest["build_inputs_sha256"]))
        or not _SHA256_RE.fullmatch(str(manifest["launch_public_key_id"]))
        or not isinstance(manifest["launch_public_key_epoch"], int)
        or manifest["launch_public_key_epoch"] < 1
        or not isinstance(manifest["profiles"], dict)
        or not manifest["profiles"]
    ):
        raise GpuBootGateError("GPU artifact source identity is invalid")
    return manifest


def enforce_miner_absence(manifest_path: Path, *, root: Path = Path("/")) -> None:
    """Fail closed if any forbidden miner component path in the RTMR3-measured manifest exists."""

    document = _load_json_bytes(
        _read_private_regular(manifest_path, "GPU miner-absence manifest"),
        "GPU miner-absence manifest",
    )
    if (
        set(document) != {"schema", "version", "forbidden_paths"}
        or document["schema"] != MINER_ABSENCE_SCHEMA
        or document["version"] != MINER_ABSENCE_VERSION
    ):
        raise GpuBootGateError("GPU miner-absence manifest is not canonical")
    forbidden = document["forbidden_paths"]
    if (
        not isinstance(forbidden, list)
        or not forbidden
        or any(
            not isinstance(item, str) or not item.startswith("/") for item in forbidden
        )
        or forbidden != sorted(set(forbidden))
    ):
        raise GpuBootGateError("GPU miner-absence manifest paths are invalid")
    present = [item for item in forbidden if os.path.lexists(root / item.lstrip("/"))]
    if present:
        raise GpuBootGateError(
            "platform-only GPU artifact carries forbidden miner components: "
            + ", ".join(present)
        )


def _decode_envelope_document(encoded: str) -> dict[str, Any]:
    try:
        payload = base64.b64decode(encoded, validate=True)
    except (TypeError, ValueError) as exc:
        raise GpuBootGateError(
            "signed GPU claim envelope is not canonical base64"
        ) from exc
    return _load_json_bytes(payload, "signed GPU claim envelope")


def _verify_signed_envelope(
    envelope_document: dict[str, Any],
    public_key_path: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    try:
        envelope = parse_exact_signed_gpu_claims(envelope_document)
    except ValueError as exc:
        raise GpuBootGateError("signed GPU claim envelope is not canonical") from exc
    key_bytes = _read_private_regular(public_key_path, "validator launch public key")
    try:
        public_key = serialization.load_pem_public_key(key_bytes)
    except ValueError as exc:
        raise GpuBootGateError("validator launch public key is invalid") from exc
    if not isinstance(public_key, ec.EllipticCurvePublicKey) or not isinstance(
        public_key.curve, ec.SECP256R1
    ):
        raise GpuBootGateError("validator launch public key must be P-256")
    public_der = public_key.public_bytes(
        serialization.Encoding.DER,
        serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    if hashlib.sha256(public_der).hexdigest() != envelope.key_id:
        raise GpuBootGateError("signed GPU claim key identity is not the measured key")
    try:
        public_key.verify(
            base64.b64decode(envelope.signature, validate=True),
            canonical_gpu_claim_bytes(envelope.claims),
            ec.ECDSA(hashes.SHA256()),
        )
    except (InvalidSignature, TypeError, ValueError) as exc:
        raise GpuBootGateError("GPU launch claim signature is invalid") from exc
    return (
        envelope.claims.model_dump(
            mode="json",
            exclude_none=True,
            by_alias=True,
        ),
        envelope.model_dump(mode="json", exclude_none=True, by_alias=True),
    )


def _verify_signed_workload_envelope(
    envelope_document: dict[str, Any],
    public_key_path: Path,
    source: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Per-workload sibling of :func:`_verify_signed_envelope`; the signer/source cross-check
    happens inside the signature check here."""

    key_bytes = _read_private_regular(public_key_path, "validator launch public key")
    try:
        public_key = serialization.load_pem_public_key(key_bytes)
    except ValueError as exc:
        raise GpuBootGateError("validator launch public key is invalid") from exc
    spki_der = public_key.public_bytes(
        serialization.Encoding.DER,
        serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    try:
        verify_signed_workload_gpu_claims(
            envelope_document,
            launch_public_key_spki_der=spki_der,
            expected_launch_public_key_id=str(source["launch_public_key_id"]),
            expected_launch_public_key_epoch=source["launch_public_key_epoch"],
        )
        envelope = parse_exact_signed_workload_gpu_claims(envelope_document)
    except ValueError as exc:
        raise GpuBootGateError(
            f"signed GPU workload claim envelope is invalid: {exc}"
        ) from exc
    return (
        envelope.claims.model_dump(
            mode="json",
            exclude_none=True,
            by_alias=True,
        ),
        envelope.model_dump(mode="json", exclude_none=True, by_alias=True),
    )


def _csv(value: list[str]) -> str:
    return ",".join(value)


def _canonical_b64(value: object) -> str:
    return base64.b64encode(
        json.dumps(
            value,
            ensure_ascii=True,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("ascii")
    ).decode("ascii")


def verify_boot(
    *,
    command_line: str,
    config_dir: Path,
    public_key_path: Path,
    source_manifest_path: Path,
    miner_absence_path: Path = MINER_ABSENCE_PATH,
    absence_root: Path = Path("/"),
    now: datetime | None = None,
    device_root: Path = Path("/"),
    kernel_lock: tuple[str, ...] = (),
) -> tuple[str, dict[str, Any], dict[str, str]]:
    source, tee_type = _measured_source_and_tee(source_manifest_path, device_root)
    diagnostics = source["diagnostics"]
    mode, _root_hash = parse_kernel_mode(
        command_line,
        tee_type=tee_type,
        debug_console=diagnostics["debug_console"],
        kernel_lock=kernel_lock,
    )
    if mode != "platform":
        raise GpuBootGateError(
            "platform-only GPU artifact refuses miner management mode"
        )
    enforce_miner_absence(miner_absence_path, root=absence_root)
    # The journal drop-in must be present exactly when the record declares it.
    if (
        os.path.lexists(absence_root / SERIAL_JOURNAL_DROPIN)
        != diagnostics["serial_journal"]
    ):
        raise GpuBootGateError(
            "the serial-journal drop-in presence differs from the measured artifact "
            "source declaration"
        )
    envelope_encoded = _read_scalar(config_dir, "chutes-gpu-signed-claims-envelope-b64")
    envelope_document = _decode_envelope_document(envelope_encoded)
    workload = envelope_document.get("schema") in SIGNED_WORKLOAD_CLAIMS_SCHEMAS
    if workload:
        claims, envelope = _verify_signed_workload_envelope(
            envelope_document, public_key_path, source
        )
    else:
        claims, envelope = _verify_signed_envelope(envelope_document, public_key_path)
        if (
            envelope["key_id"] != source["launch_public_key_id"]
            or envelope["key_epoch"] != source["launch_public_key_epoch"]
        ):
            raise GpuBootGateError(
                "GPU reservation signer differs from measured launch-key identity/epoch"
            )

    unsigned_encoded = _read_scalar(config_dir, "chutes-gpu-reservation-claims-b64")
    try:
        unsigned_payload = base64.b64decode(unsigned_encoded, validate=True)
    except (TypeError, ValueError) as exc:
        raise GpuBootGateError("unsigned claim copy is not canonical base64") from exc
    parse_unsigned_claims = (
        parse_exact_workload_gpu_claims if workload else parse_exact_gpu_claims
    )
    try:
        unsigned_claims = parse_unsigned_claims(
            _load_json_bytes(unsigned_payload, "unsigned GPU claim copy")
        ).model_dump(mode="json", exclude_none=True, by_alias=True)
    except ValueError as exc:
        raise GpuBootGateError("unsigned GPU claim copy is not canonical") from exc
    if unsigned_claims != claims:
        raise GpuBootGateError("signed and unsigned GPU claim copies differ")

    owner_vm = claims.get("schema") == OWNER_WORKLOAD_CLAIMS_SCHEMA
    if workload:
        # This lineage has no tee_type claim: the TEE is the measured source's, bound to the device node.
        if (
            claims["management_mode"] != mode
            or claims["capability"] != "gpu_per_workload_td_v1"
            or (
                claims["platform_image_version"]
                if owner_vm
                else claims["image_version"]
            )
            != source["source_identity"]
            or claims["profile_contract_sha256"] != source["profile_contract_sha256"]
        ):
            raise GpuBootGateError(
                "GPU workload claim mode, capability, source, or profile "
                "contract differs from local measured state"
            )
        profile = source["profiles"].get(claims["profile_id"])
    else:
        # The V1 allocation-group lineage is TDX only: refused on an SEV-SNP image.
        if (
            claims["compute_type"] != "gpu"
            or claims["tee_type"] != "tdx"
            or source["tee_type"] != "tdx"
            or claims["management_mode"] != mode
            or claims["image_version"] != source["source_identity"]
            or claims["profile_contract_sha256"] != source["profile_contract_sha256"]
        ):
            raise GpuBootGateError(
                "GPU claim mode, TEE, source, or profile contract differs from local measured state"
            )
        profile = source["profiles"].get(claims["gpu_profile_id"])
    if not _valid_profile_record(profile) or profile["status"] != "active":
        raise GpuBootGateError(
            "GPU claim profile is not an active measured artifact profile"
        )
    # NVSwitch slots and the nvle mode must match the measured record in both directions.
    switch_slots = claims.get("expected_guest_nvswitch_slots") or []
    if len(switch_slots) != profile["nvswitch_count"]:
        raise GpuBootGateError(
            "GPU claim NVSwitch slot count differs from the measured artifact profile"
        )
    if (claims.get("expected_multi_gpu_mode") == "nvle") != (
        profile["multi_gpu_mode"] == "nvle"
    ):
        raise GpuBootGateError(
            "GPU claim multi-GPU mode differs from the measured artifact profile"
        )

    # Advisory window: the validator's nonce, one-use and lease state is the freshness authority
    # (docs/guest-time-and-freshness.md).
    timestamp = now or datetime.now(timezone.utc)
    issued_at = datetime.fromisoformat(claims["issued_at"].replace("Z", "+00:00"))
    expires_at = datetime.fromisoformat(claims["expires_at"].replace("Z", "+00:00"))
    if timestamp.tzinfo is None or not issued_at <= timestamp < expires_at:
        raise GpuBootGateError("GPU launch claims are not currently valid")

    # BYOVM binds the command line without its trailing newline, managed images with it; the
    # verified claims select which.
    signed_cmdline = sidecar_command_line(command_line, tee_type=tee_type)
    if not owner_vm:
        signed_cmdline += "\n"
    cmdline_sha256 = hashlib.sha256(signed_cmdline.encode("ascii")).hexdigest()
    if cmdline_sha256 != claims["mode_cmdline_sha256"]:
        raise GpuBootGateError(
            "measured kernel command line hash differs from signed claims"
        )

    if workload:
        identity = claims.get("workload_identity") or {}
        # The lease lineage reuses the config-volume file names: the lease id and generation fill the
        # reservation-id and reservation-generation slots.
        workload_scalar_claims: dict[str, Any] = {
            "chutes-compute-type": "gpu",
            "chutes-management-mode": claims["management_mode"],
            "chutes-reservation-id": claims["lease_id"],
            "chutes-reservation-sha256": envelope["claims_sha256"],
            "chutes-release-target-sha256": claims["release_target_sha256"],
            "chutes-launch-nonce": claims["launch_nonce"],
            "chutes-boot-generation": claims["host_boot_generation"],
            "chutes-launch-profile-id": claims["measurement_name"],
            "chutes-running-image-sha256": claims["image_sha256"],
            "chutes-running-image-version": claims["image_version"],
            "chutes-running-release-id": claims["release_id"],
            "chutes-process-incarnation": claims["process_incarnation"],
            "chutes-gpu-reservation-generation": claims["lease_generation"],
            "chutes-assigned-gpu-bdfs": _csv(claims["gpu_bdfs"]),
            "chutes-assigned-gpu-uuids": _csv(claims["gpu_uuids"]),
            "chutes-assigned-gpu-identifiers": _csv(claims["gpu_identifiers"]),
            "chutes-gpu-topology-fingerprint": claims["topology_fingerprint"],
            "chutes-gpu-profile-id": claims["profile_id"],
            "chutes-gpu-profile-contract-sha256": claims["profile_contract_sha256"],
            "chutes-gpu-release-id": claims["release_id"],
            "chutes-gpu-qemu-sha256": claims["qemu_binary_sha256"],
            "chutes-gpu-tdvf-sha256": claims["tdvf_sha256"],
            "chutes-gpu-kernel-sha256": claims["kernel_sha256"],
            "chutes-gpu-initrd-sha256": claims["initrd_sha256"],
            "chutes-gpu-mode-cmdline-sha256": claims["mode_cmdline_sha256"],
            "chutes-gpu-host-id": claims["host_id"],
            "chutes-gpu-host-key-generation": claims["host_key_generation"],
            "chutes-gpu-workload-owner": identity.get("workload_owner"),
            "chutes-gpu-qemu-package-version": claims["qemu_package_version"],
            "chutes-gpu-machine-type": claims["machine_type"],
            "chutes-gpu-kernel-measurement-mode": claims["kernel_measurement_mode"],
            "chutes-gpu-image-sha256": claims["image_sha256"],
            "chutes-gpu-image-version": claims["image_version"],
            "chutes-gpu-chute-id": identity.get("chute_id"),
            "chutes-gpu-container-repository": identity.get("container_repository"),
            "chutes-gpu-container-manifest-digest": (
                identity.get("container_manifest_digest")
            ),
            "chutes-gpu-descriptor-closure-sha256": (
                claims.get("descriptor_closure_sha256")
            ),
            "chutes-server-id": claims["server_id"],
        }
        if owner_vm:
            if (config_dir / "chutes-gpu-job-id").exists():
                raise GpuBootGateError(
                    "owner GPU VM received container identity metadata"
                )
            for name in (
                "chutes-gpu-chute-id",
                "chutes-gpu-container-repository",
                "chutes-gpu-container-manifest-digest",
                "chutes-gpu-descriptor-closure-sha256",
            ):
                workload_scalar_claims.pop(name)
                if (config_dir / name).exists():
                    raise GpuBootGateError(
                        "owner GPU VM received container identity metadata"
                    )
            workload_scalar_claims["chutes-gpu-workload-owner"] = claims[
                "workload_owner_user_id"
            ]
        workload_optional_scalars = {"chutes-gpu-job-id": identity.get("job_id")}
        workload_scalar_claims.update(
            {
                key: value
                for key, value in workload_optional_scalars.items()
                if value is not None
            }
        )
        for filename, expected in workload_scalar_claims.items():
            if _read_scalar(config_dir, filename) != str(expected):
                raise GpuBootGateError(
                    f"config-disk scalar {filename} differs from signed GPU claims"
                )
        verified_env = {
            filename.upper().replace("-", "_"): str(value)
            for filename, value in workload_scalar_claims.items()
            if filename.startswith("chutes-")
        }
        verified_env["CHUTES_COMPUTE_TYPE"] = "gpu"
        verified_env["CHUTES_MANAGEMENT_MODE"] = mode
        verified_env["CHUTES_GPU_VERIFIED_STATE"] = (
            "/run/chutes-gpu/verified-claims.json"
        )
        # Lease values come only from the verified claims; the config volume cannot set them.
        verified_env["CHUTES_GPU_LEASE_ID"] = str(claims["lease_id"])
        verified_env["CHUTES_GPU_LEASE_GENERATION"] = str(claims["lease_generation"])
        verified_env["CHUTES_GPU_ISOLATION_UNIT_IDS"] = _csv(
            claims["isolation_unit_ids"]
        )
        verified_env["CHUTES_GPU_SHAPE_ID"] = str(claims["shape_id"])
        return mode, envelope, verified_env

    scalar_claims: dict[str, Any] = {
        "chutes-compute-type": "gpu",
        "chutes-management-mode": claims["management_mode"],
        "chutes-reservation-id": claims["reservation_id"],
        "chutes-reservation-sha256": envelope["claims_sha256"],
        "chutes-release-target-sha256": claims["release_target_sha256"],
        "chutes-launch-nonce": claims["launch_nonce"],
        "chutes-boot-generation": claims["host_boot_generation"],
        "chutes-launch-profile-id": claims["measurement_name"],
        "chutes-running-image-sha256": claims["image_sha256"],
        "chutes-running-image-version": claims["image_version"],
        "chutes-running-release-id": claims["gpu_release_id"],
        "chutes-process-incarnation": claims["process_incarnation"],
        "chutes-gpu-allocation-group-id": claims["allocation_group_id"],
        "chutes-gpu-allocation-group-generation": claims["allocation_group_generation"],
        "chutes-gpu-reservation-generation": claims["reservation_generation"],
        "chutes-assigned-gpu-bdfs": _csv(claims["gpu_bdfs"]),
        "chutes-assigned-gpu-uuids": _csv(claims["gpu_uuids"]),
        "chutes-assigned-gpu-identifiers": _csv(claims["gpu_identifiers"]),
        "chutes-assigned-gpu-attestation-certificate-sha256s": _csv(
            claims["gpu_attestation_certificate_sha256s"]
        ),
        "chutes-gpu-topology-fingerprint": claims["topology_fingerprint"],
        "chutes-gpu-profile-id": claims["gpu_profile_id"],
        "chutes-gpu-profile-contract-sha256": claims["profile_contract_sha256"],
        "chutes-gpu-release-id": claims["gpu_release_id"],
        "chutes-gpu-qemu-sha256": claims["qemu_binary_sha256"],
        "chutes-gpu-tdvf-sha256": claims["tdvf_sha256"],
        "chutes-gpu-kernel-sha256": claims["kernel_sha256"],
        "chutes-gpu-initrd-sha256": claims["initrd_sha256"],
        "chutes-gpu-mode-cmdline-sha256": claims["mode_cmdline_sha256"],
        "chutes-gpu-host-id": claims["host_id"],
        "chutes-gpu-host-key-generation": claims["host_key_generation"],
        "chutes-gpu-workload-owner": claims["workload_owner"],
        "chutes-gpu-qemu-package-version": claims["qemu_package_version"],
        "chutes-gpu-machine-type": claims["machine_type"],
        "chutes-gpu-kernel-measurement-mode": claims["kernel_measurement_mode"],
        "chutes-gpu-image-sha256": claims["image_sha256"],
        "chutes-gpu-image-version": claims["image_version"],
        "chutes-gpu-allowed-manifests-b64": _canonical_b64(claims["allowed_manifests"]),
        "chutes-gpu-allowed-blobs-b64": _canonical_b64(claims["allowed_blobs"]),
        "chutes-gpu-allowed-manifest-tags-b64": _canonical_b64(
            claims["allowed_manifest_tags"]
        ),
        "chutes-gpu-manifest-tag-digests-b64": _canonical_b64(
            claims["manifest_tag_digests"]
        ),
        "chutes-server-id": claims["server_id"],
    }
    optional_scalars = {
        "chutes-gpu-legacy-vm-name": claims.get("legacy_vm_name"),
        "chutes-gpu-legacy-migration-id": claims.get("legacy_migration_id"),
        "chutes-gpu-chute-id": claims.get("chute_id"),
        "chutes-gpu-job-id": claims.get("job_id"),
        "chutes-gpu-container-repository": claims.get("container_repository"),
        "chutes-gpu-container-manifest-digest": claims.get("container_manifest_digest"),
        "chutes-gpu-descriptor-closure-sha256": claims.get("descriptor_closure_sha256"),
        "chutes-miner-hourly-cost": claims.get("miner_hourly_cost"),
    }
    scalar_claims.update(
        {key: value for key, value in optional_scalars.items() if value is not None}
    )
    for filename, expected in scalar_claims.items():
        if _read_scalar(config_dir, filename) != str(expected):
            raise GpuBootGateError(
                f"config-disk scalar {filename} differs from signed GPU claims"
            )

    verified_env = {
        filename.upper().replace("-", "_"): str(value)
        for filename, value in scalar_claims.items()
        if filename.startswith("chutes-")
    }
    verified_env["CHUTES_COMPUTE_TYPE"] = "gpu"
    verified_env["CHUTES_MANAGEMENT_MODE"] = mode
    verified_env["CHUTES_GPU_VERIFIED_STATE"] = "/run/chutes-gpu/verified-claims.json"
    return mode, envelope, verified_env


def _atomic_write(path: Path, payload: bytes, mode: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", dir=path.parent
    )
    try:
        os.fchmod(descriptor, mode)
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass


def write_verified_state(
    output_dir: Path,
    mode: str,
    envelope: dict[str, Any],
    environment: dict[str, str],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True, mode=0o755)
    output_dir.chmod(0o755)
    _atomic_write(
        output_dir / "verified-claims.json",
        json.dumps(
            envelope,
            ensure_ascii=True,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("ascii")
        + b"\n",
        0o600,
    )
    _atomic_write(
        output_dir / "verified.env",
        "".join(f"{key}={environment[key]}\n" for key in sorted(environment)).encode(
            "ascii"
        ),
        0o644,
    )
    _atomic_write(output_dir / f"mode-{mode}", b"verified\n", 0o600)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cmdline", type=Path, default=Path("/proc/cmdline"))
    parser.add_argument(
        "--config-dir", type=Path, default=Path("/run/chutes-gpu/config")
    )
    parser.add_argument(
        "--public-key",
        type=Path,
        default=Path("/etc/chutes-gpu/validator-launch.pub"),
    )
    parser.add_argument(
        "--source-manifest",
        type=Path,
        default=Path("/etc/chutes-gpu/artifact-source.json"),
    )
    parser.add_argument(
        "--miner-absence",
        type=Path,
        default=MINER_ABSENCE_PATH,
    )
    parser.add_argument(
        "--check-miner-absence",
        action="store_true",
        help=(
            "Only enforce the measured miner-absence manifest (build-time "
            "assertion mode); no claims or kernel command line are read."
        ),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("/run/chutes-gpu"))
    args = parser.parse_args(argv)
    try:
        if args.check_miner_absence:
            enforce_miner_absence(args.miner_absence)
            return 0
        mode, envelope, environment = verify_boot(
            command_line=args.cmdline.read_text(encoding="ascii"),
            config_dir=args.config_dir,
            public_key_path=args.public_key,
            source_manifest_path=args.source_manifest,
            miner_absence_path=args.miner_absence,
        )
        write_verified_state(args.output_dir, mode, envelope, environment)
    except (GpuBootGateError, OSError, ValueError) as exc:
        print(f"GPU boot gate failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
