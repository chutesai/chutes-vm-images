#!/usr/bin/env python3
"""Plan owner VM measurements against a verified platform contract.

The platform contract is verified first against the owner's own trust inputs: the receipt envelope
under ``--receipt-key``, its digest, the signed release identity and every served pin. A
hardware-qualified receipt also needs full chutes-attest (>= 0.2.0) verification with
``--provenance-key``, ``--l0-publisher-keys`` and, in chain mode, the transparency inputs.
Development receipts need ``--allow-development-platform``.

By default the tool prints the predictor argv and input identities; ``--execute`` runs the installed
offline predictors. It never builds images, installs dependencies, signs or qualifies artifacts.
The Chutes validator applies the same owner command-line rules at registration.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
HEX64 = re.compile(r"[a-f0-9]{64}\Z")
# Copy of chutes_agent.gpu_boot_gate.CMDLINE_HARDENING_TOKENS (tests/unit/test_cmdline_hardening_contract.py
# checks the copy); each must appear exactly once by key.
CMDLINE_HARDENING_TOKENS = (
    "panic=1",
    "systemd.import_credentials=no",
    "systemd.ssh_auto=no",
)
# A GPU owner line carries efi=noruntime exactly once, counted by the ``efi`` key: a later
# ``efi=runtime`` would re-enable EFI runtime services (and systemd's SystemdOptions variable).
GPU_OWNER_EFI_TOKEN = "efi=noruntime"
# An owner (BYOVM) line must be printable-ASCII words separated by single spaces, with no quote,
# backslash or bare "--", within 2033 bytes (x86's 2048 less the firmware's "initrd=initrd " and the
# NUL), so cmd.split(" ") is the kernel's word list (lib/cmdline.c next_arg, kernel/params.c). Keys
# compare as the kernel and systemd do: "-" == "_", a leading "rd." dropped, sysctl.kernel.panic= as panic=.
OWNER_CMDLINE_MAX_BYTES = 2033
OWNER_CMDLINE_WORDS = re.compile(r"[!-~]+( [!-~]+)*")
OWNER_BOOT_OVERRIDES = (
    "init=",
    "rdinit=",
    "systemd.debug_shell",
    "verity.disable",
    "break=",
)
# Boot selectors refused as boot overrides by normalized key: systemd.unit, systemd.break, runlevel words,
# bootconfig, noinitrd, boot=, nfsroot=, overlayroot_cfgdisk; overlayroot= only as OWNER_OVERLAYROOT.
OWNER_BOOT_SELECTORS = (
    "systemd.unit",
    "systemd.break",
    "emergency",
    "rescue",
    "single",
    "-s",
    "s",
    "S",
    "-b",
    "1",
    "2",
    "3",
    "4",
    "5",
    "bootconfig",
    "boot",
    "nfsroot",
    "noinitrd",
    "overlayroot_cfgdisk",
)
OWNER_OVERLAYROOT = ("overlayroot=tmpfs", "overlayroot=disabled")
OWNER_ROOT = "root=/dev/mapper/verity-root"
# The kernel passes unknown dot-less key=value words to init's environment and systemd reads
# SYSTEMD_PROC_CMDLINE before /proc/cmdline, so any SYSTEMD_ word is refused (init/main.c).
OWNER_INIT_ENVIRONMENT = "SYSTEMD_"
# An owner line must be exactly a line the owner image build emits (the dm-verity role's measured-line
# printf): the plain line, on CPU the one with OWNER_CMDLINE_LOCKDOWN, and the one with
# OWNER_CMDLINE_SEALED, never a console token.
OWNER_CMDLINE_CPU = (
    "root=/dev/mapper/verity-root verity.roothash={roothash} fastboot panic=1 "
    "systemd.import_credentials=no systemd.ssh_auto=no ro"
)
OWNER_CMDLINE_GPU = (
    "root=/dev/mapper/verity-root verity.roothash={roothash} fastboot panic=1 "
    "systemd.import_credentials=no systemd.ssh_auto=no ro management_mode=platform "
    "efi=noruntime"
)
OWNER_CMDLINE_LOCKDOWN = " lockdown=integrity module.sig_enforce=1"
OWNER_CMDLINE_SEALED = (
    " lockdown=integrity module.sig_enforce=1 module_blacklist=vfio,uio,nouveau "
    "sysctl.kernel.kexec_load_disabled=1"
)


def owner_cmdline_words(cmd):
    if (
        len(cmd) > OWNER_CMDLINE_MAX_BYTES
        or not OWNER_CMDLINE_WORDS.fullmatch(cmd)
        or any(char in cmd for char in "\"'\\")
    ):
        return None
    words = cmd.split(" ")
    if "--" in words:
        return None
    return words


def owner_cmdline_key(word):
    key = word.split("=", 1)[0]
    if key.startswith("rd."):
        key = key[len("rd.") :]
    key = key.replace("-", "_")
    if key.startswith(("sysctl.", "sysctl/")) and [
        part for part in re.split(r"[./]", key[len("sysctl.") :]) if part
    ] == ["kernel", "panic"]:
        return "panic"
    return key


def owner_cmdline_override(word):
    key = owner_cmdline_key(word)
    w = key + word[len(word.split("=", 1)[0]) :]
    if key == "overlayroot":
        return w not in OWNER_OVERLAYROOT and not w.startswith("overlayroot=tmpfs:")
    return (
        w == "break"
        or w.startswith(OWNER_BOOT_OVERRIDES)
        or key in [owner_cmdline_key(selector) for selector in OWNER_BOOT_SELECTORS]
    )


def owner_cmdline_lines(compute_type, roothash):
    """The plain line, on CPU the one with the lockdown pair, and last the sealed one."""
    if compute_type == "gpu":
        line = OWNER_CMDLINE_GPU.format(roothash=roothash)
        return [line, line + OWNER_CMDLINE_SEALED]
    line = OWNER_CMDLINE_CPU.format(roothash=roothash)
    return [line, line + OWNER_CMDLINE_LOCKDOWN, line + OWNER_CMDLINE_SEALED]


STATIC_GPU_QUALIFICATION = "chutes.gpu-static-qualification"
# A served platform pin must equal exactly one signed ``expected_measurements`` row (same ``name``
# and ``image_sha256``) on these fields (an absent key reads as None); every other served field is
# unsigned and only steers which shape the owner predicts.
SIGNED_PIN_FIELDS = (
    "mrtd",
    "rtmr0",
    "rtmr1",
    "rtmr2",
    "boot_rtmr3",
    "runtime_rtmr3",
    "measurement",
    "policy",
    "min_tcb",
    "expected_vmpl",
    "processor_model",
    "id_key_digest",
    "vtpm_pcrs",
    "vtpm_security_flags",
    "runtime_events",
    "tee_type",
    "provider",
    "config_fingerprint",
)
RECEIPT_POSTURE_FIELDS = frozenset(
    {"debug", "rc", "dev_overrides_applied", "unsigned_debug"}
)
ENVELOPE_FIELDS = frozenset({"created_at", "receipt_signature", "transparency"})
ENVELOPE_SIGNATURE_FIELDS = frozenset({"key_id", "algorithm", "version", "signature"})
CHUTES_ATTEST_MIN_VERSION = (0, 2, 0)
NO_ENVELOPE = "platform contract carries no verifiable receipt envelope"
TRANSPARENCY_HINT = (
    "a chain-mode receipt needs --transparency-entries PATH (the combined pages of GET "
    "/releases/receipts/log) and/or --transparency-checkpoint PATH (a checkpoint you "
    "saved earlier); a mode-none receipt needs --allow-receipt-without-transparency"
)


def canonical(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("ascii")


def sha_file(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"regular input required: {path}")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_document(path):
    if path.is_symlink():
        raise ValueError("symlink document is unsupported")
    with path.open("rb") as stream:
        raw = stream.read(2 * 1024 * 1024 + 1)
    if len(raw) > 2 * 1024 * 1024:
        raise ValueError("document exceeds 2 MiB")
    return json.loads(raw)


def is_development_platform(platform):
    receipt = platform["receipt_document"]
    return (
        receipt["qualification"].get("status") != "hardware-qualified"
        or receipt.get("posture", {}).get("debug") is True
        or any(pin.get("debug") is True for pin in platform["pins"])
    )


STATIC_GPU_BUILD_FLAGS = {
    "debug_build",
    "debug_logging",
    "gpu_debug_console",
    "gpu_guest_serial_journal",
}


def _static_qualification_build_flags(flags):
    """The four-key flags of a static qualification: never a debug build; the two derived GPU
    diagnostics recorded as booleans (dev-static is development-only)."""
    return (
        isinstance(flags, dict)
        and set(flags) == STATIC_GPU_BUILD_FLAGS
        and flags["debug_build"] is False
        and flags["debug_logging"] is False
        and isinstance(flags["gpu_debug_console"], bool)
        and isinstance(flags["gpu_guest_serial_journal"], bool)
    )


def static_qualification_platform(document, receipt):
    """Project a signed dev-static GPU qualification to the signed provenance view."""
    if (
        receipt["qualification"].get("status") != "dev-static"
        or receipt.get("posture", {}).get("dev_overrides_applied") is not True
    ):
        # A static document never describes a qualified or merely predicted platform.
        raise ValueError("static GPU qualification requires a dev-static receipt")
    try:
        prediction = document["prediction"]
        profile_sha256 = document["platform_profile_contract_sha256"]
        if (
            document["schema"] != STATIC_GPU_QUALIFICATION
            or type(document.get("version")) is not int
            or document["version"] != 1
            or document["purpose"] != "target-bound-hardware-qualification"
            or document["activation_eligible"] is not False
            or document["ordinary_scheduling_eligible"] is not False
            or document["capability"] != "gpu_per_workload_td_v1"
            or document["compute_type"] != "gpu"
            or document["tee_type"] != "tdx"
            or document["provider"] != "bare-metal"
            or document["role"] != "gpu"
            or not _static_qualification_build_flags(document["build_flags"])
            or not isinstance(prediction, dict)
            or type(prediction["schema_version"]) is not int
            or prediction["schema_version"] != 4
            or prediction["hardware_evidence"] != []
            or prediction["platform_profile_contract_sha256"] != profile_sha256
            or not isinstance(prediction["measurements"], list)
            or not prediction["measurements"]
            or any(
                not isinstance(m, dict) or m.get("management_mode") != "platform"
                for m in prediction["measurements"]
            )
            or not isinstance(prediction["artifacts"], dict)
            or not isinstance(prediction["launch_environments"], list)
            or not isinstance(document["platform_profile_contract"], dict)
        ):
            raise ValueError("unsupported static GPU qualification document")
        return {
            "schema_version": prediction["schema_version"],
            "compute_type": document["compute_type"],
            "role": document["role"],
            "tee_type": document["tee_type"],
            "provider": document["provider"],
            "version": document["guest_version"],
            "image": document["image"],
            "build_flags": document["build_flags"],
            "supported_management_modes": ["platform"],
            "platform_profile_contract": document["platform_profile_contract"],
            "platform_profile_contract_sha256": profile_sha256,
            "artifacts": prediction["artifacts"],
            "launch_environments": prediction["launch_environments"],
            "measurements": prediction["measurements"],
        }
    except (KeyError, TypeError) as exc:
        raise ValueError("unsupported static GPU qualification document") from exc


def platform_inputs(
    contract, tee, *, allow_development_platform=False, compute_type="cpu"
):
    identity = {k: v for k, v in contract.items() if k != "contract_sha256"}
    gpu = compute_type == "gpu"
    if (
        compute_type not in {"cpu", "gpu"}
        or (gpu and (tee != "tdx" or contract.get("compute_type") != "gpu"))
        or (not gpu and contract.get("compute_type", "cpu") != "cpu")
        or contract.get("schema") != f"chutes.vm-platform-contract.v{2 if gpu else 1}"
        or type(contract.get("version")) is not int
        or contract["version"] != (2 if gpu else 1)
        or hashlib.sha256(canonical(identity)).hexdigest()
        != contract.get("contract_sha256")
    ):
        raise ValueError("platform contract digest/shape mismatch")
    platform = contract["platforms"][tee]
    receipt = platform["receipt_document"]
    status = receipt["qualification"].get("status")
    development = is_development_platform(platform)
    if development and (
        not allow_development_platform
        or status not in {"hardware-qualified", "predicted-only", "dev-static"}
    ):
        raise ValueError(
            "platform is not qualified; development requires explicit owner opt-in"
        )
    if development and receipt.get("posture", {}).get("unsigned_debug") is not False:
        raise ValueError("development platform requires signed provenance")
    role = "gpu" if gpu else "chute"
    rows = [p for p in receipt["provenance"] if p.get("role") == role]
    if len(rows) != 1:
        raise ValueError("one platform chute provenance required")
    entry = rows[0]
    payload = entry["payload"]
    if development and (
        not isinstance(entry.get("signature"), str) or not entry["signature"].strip()
    ):
        raise ValueError("development platform requires signed provenance")
    if hashlib.sha256(payload.encode("ascii")).hexdigest() != entry["payload_sha256"]:
        raise ValueError("platform provenance digest mismatch")
    p = json.loads(payload)
    if canonical(p) + b"\n" != payload.encode("ascii"):
        raise ValueError("platform direct-boot provenance required")
    if gpu and isinstance(p, dict) and p.get("schema") == STATIC_GPU_QUALIFICATION:
        # Only the exact signed bytes are projected; every later check reads the view.
        p = static_qualification_platform(p, receipt)
    if (
        p.get("schema_version") != (4 if gpu else 2)
        or p.get("tee_type") != tee
        or p.get("provider") != "bare-metal"
        or p.get("role") != role
    ):
        raise ValueError("platform direct-boot provenance required")
    records = [
        r for r in receipt["build_inputs"].get("records", []) if r.get("role") == role
    ]
    if development and receipt["build_inputs"] == {"status": "not-declared"}:
        # A signed launch contract is not a reproduction/build-input record.
        toolchain = None
    else:
        if len(records) != 1:
            raise ValueError("platform exact toolchain build record is required")
        toolchain = records[0]["toolchain"]
    if gpu:
        if (
            p.get("compute_type") != "gpu"
            or p.get("supported_management_modes") != ["platform"]
            or p["artifacts"].get("boot_mode") != "direct"
            or p["artifacts"].get("root_mode") != "dm-verity"
            or p["artifacts"].get("kernel_measurement_mode")
            not in {"efi-image-as-is", "qemu-patched"}
            or hashlib.sha256(
                canonical(p["platform_profile_contract"]) + b"\n"
            ).hexdigest()
            != p["platform_profile_contract_sha256"]
        ):
            raise ValueError("unsupported signed GPU platform contract")
        return platform, p, toolchain
    launch = p["launch_contract"]
    if development and not HEX64.fullmatch(launch["firmware_sha256"]):
        raise ValueError("platform firmware digest is invalid")
    if (
        toolchain is not None
        and toolchain["firmware"]["sha256"] != launch["firmware_sha256"]
    ):
        raise ValueError("platform firmware records conflict")
    if tee == "tdx":
        if toolchain is not None and (
            toolchain["qemu"]["binary_sha256"] != launch["qemu_binary_sha256"]
            or toolchain["qemu"]["package_version"] != launch["qemu_package_version"]
        ):
            raise ValueError("platform QEMU records conflict")
        if development:
            if (
                launch.get("boot_mode") != "direct"
                or not HEX64.fullmatch(launch["sha256"])
                or not HEX64.fullmatch(launch["qemu_binary_sha256"])
                or not isinstance(launch.get("qemu_package_version"), str)
                or not launch["qemu_package_version"]
                or not isinstance(launch.get("machine_type"), str)
                or not launch["machine_type"]
            ):
                raise ValueError("development TDX launch contract is incomplete")
            for pin in platform["pins"]:
                expected = {
                    "id": pin["profile_id"],
                    "vcpus": pin["vcpus"],
                    "memory_mib": pin["memory_mib"],
                }
                if p["required_profiles"].count(expected) != 1:
                    raise ValueError("platform profile differs from signed provenance")
    if tee == "sev-snp":
        if (
            launch["policy"] != 196608
            or launch["vcpu_type"] != "EPYC-v4"
            or launch["vmm_type"] != "QEMU"
            or (
                development
                and (
                    launch["tool"].get("name") != "sev-snp-measure"
                    or not isinstance(launch["tool"].get("version"), str)
                    or not launch["tool"]["version"]
                )
            )
            or (
                toolchain is not None
                and (
                    toolchain["sev_snp_measure"]["version"]
                    != snp_tool_version(launch["tool"]["version"])
                    or (
                        "wheel_sha256" in launch["tool"]
                        and toolchain["sev_snp_measure"]["wheel_sha256"]
                        != launch["tool"]["wheel_sha256"]
                    )
                )
            )
        ):
            raise ValueError("unsupported SNP launch contract")
    return platform, launch, toolchain


def snp_tool_version(value):
    """The launch contract's sev-snp-measure version as the build record states it.

    The provenance carries the tool's own --version line ("sev-snp-measure 0.0.13"); the build
    record's toolchain carries the bare version ("0.0.13", chutes-api's tool_version form).
    Anything else is returned unchanged and so fails the comparison."""
    if isinstance(value, str) and value.startswith("sev-snp-measure ") and value.count(" ") == 1:
        return value.split(" ", 1)[1]
    return value


def receipt_envelope_message(receipt_id, created_at, transparency):
    """The envelope-v2 message: the transparency block is covered by the signature."""
    block = hashlib.sha256(canonical(transparency) + b"\n").hexdigest()
    return (receipt_id + created_at + "\n" + block).encode("ascii")


def _cryptography():
    try:
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    except ImportError as exc:
        raise ValueError(
            "verifying a platform contract needs the 'cryptography' package in the "
            "interpreter that runs vm-artifact-measure.py"
        ) from exc
    return serialization, Ed25519PublicKey, InvalidSignature


def _verify_receipt_envelope(platform, receipt, receipt_key):
    """The served envelope, the receipt digest and the v2 envelope signature."""
    envelope = platform.get("receipt_envelope")
    if not isinstance(envelope, dict) or set(envelope) != ENVELOPE_FIELDS:
        raise ValueError(NO_ENVELOPE)
    signature = envelope["receipt_signature"]
    if (
        not isinstance(signature, dict)
        or set(signature) != ENVELOPE_SIGNATURE_FIELDS
        or signature["algorithm"] != "ed25519"
        or type(signature["version"]) is not int
        or signature["version"] != 2
        or not isinstance(signature["key_id"], str)
        or not isinstance(signature["signature"], str)
        or not isinstance(envelope["created_at"], str)
        or not isinstance(envelope["transparency"], dict)
    ):
        raise ValueError(NO_ENVELOPE)
    receipt_id = platform.get("receipt_id")
    if (
        not isinstance(receipt_id, str)
        or not HEX64.fullmatch(receipt_id)
        or hashlib.sha256(canonical(receipt) + b"\n").hexdigest() != receipt_id
    ):
        raise ValueError(
            "platform receipt digest mismatch: receipt_id is not the sha256 of the "
            "signed receipt body (receipt_digest)"
        )
    serialization, ed25519_public_key, invalid_signature = _cryptography()
    _regular_input(receipt_key, "--receipt-key")
    try:
        key = serialization.load_pem_public_key(Path(receipt_key).read_bytes())
    except (OSError, TypeError, ValueError) as exc:
        raise ValueError(
            f"--receipt-key {receipt_key} is not a readable PEM public key"
        ) from exc
    if not isinstance(key, ed25519_public_key):
        raise ValueError("--receipt-key must be an Ed25519 public key")
    key_id = hashlib.sha256(
        key.public_bytes(
            serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo
        )
    ).hexdigest()
    if signature["key_id"] != key_id:
        raise ValueError(
            "platform receipt envelope is not signed by --receipt-key "
            "(receipt_envelope_signature: untrusted signer)"
        )
    created_at = envelope["created_at"]
    try:
        parsed = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(
            "platform receipt envelope timestamp is invalid "
            "(receipt_envelope_signature)"
        ) from exc
    if (
        parsed.tzinfo is None
        or parsed.astimezone(timezone.utc)
        .isoformat(timespec="microseconds")
        .replace("+00:00", "Z")
        != created_at
    ):
        raise ValueError(
            "platform receipt envelope timestamp is not canonical "
            "(receipt_envelope_signature)"
        )
    try:
        raw = base64.b64decode(signature["signature"], validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(
            "platform receipt envelope signature is not base64 "
            "(receipt_envelope_signature)"
        ) from exc
    if base64.b64encode(raw).decode("ascii") != signature["signature"]:
        raise ValueError(
            "platform receipt envelope signature is not canonical base64 "
            "(receipt_envelope_signature)"
        )
    try:
        key.verify(
            raw,
            receipt_envelope_message(receipt_id, created_at, envelope["transparency"]),
        )
    except invalid_signature as exc:
        raise ValueError(
            "platform receipt envelope signature is invalid (receipt_envelope_signature)"
        ) from exc
    return receipt_id, envelope


def _bind_receipt_identity(contract, platform, receipt, tee, compute_type):
    """The signed receipt's release identity equals the unsigned labels the plan consumes, so the
    owner never signs provenance for another channel, release, TEE or compute type."""
    labels = {
        "channel": contract.get("channel"),
        "release_id": platform.get("source_release_id"),
        "tee_type": tee,
        "compute_type": compute_type,
    }
    for field, label in labels.items():
        signed = receipt.get(field)
        if not isinstance(signed, str) or signed != label:
            raise ValueError(
                f"platform receipt identity mismatch: the signed receipt's {field} "
                f"{signed!r} is not the contract's {label!r} (receipt_identity_binding)"
            )


def _bind_served_pins(platform, receipt):
    """Each served pin equals exactly one signed expected_measurements row."""
    rows = receipt.get("expected_measurements")
    pins = platform.get("pins")
    if not isinstance(rows, list) or not isinstance(pins, list) or not pins:
        raise ValueError("served pin is not in the signed receipt")
    posture = receipt.get("posture") or {}
    for pin in pins:
        if not isinstance(pin, dict):
            raise ValueError("served pin is not in the signed receipt")
        matches = [
            row
            for row in rows
            if isinstance(row, dict)
            and row.get("name") == pin.get("name")
            and row.get("image_sha256") == pin.get("image_sha256")
        ]
        if (
            pin.get("name") is None
            or pin.get("image_sha256") is None
            or len(matches) != 1
            or any(
                pin.get(field) != matches[0].get(field) for field in SIGNED_PIN_FIELDS
            )
        ):
            raise ValueError(
                f"served pin is not in the signed receipt: {pin.get('name')!r}"
            )
        if pin.get("debug") is True and posture.get("debug") is not True:
            raise ValueError(
                f"served pin is not in the signed receipt: {pin.get('name')!r} is "
                "served as debug without a signed debug posture"
            )


def _version_at_least(value, minimum):
    match = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)(?:[.+-].*)?", value or "")
    return match is not None and tuple(int(part) for part in match.groups()) >= minimum


def _chutes_attest_receipt():
    """chutes-attest >= 0.2.0: installed, or this checkout's src/chutes-attest."""
    required = "chutes-attest >= 0.2.0 is required to verify this platform contract"
    try:
        import chutes_attest
    except ImportError:
        source = SCRIPTS.parents[1] / "src" / "chutes-attest"
        if source.is_dir() and str(source) not in sys.path:
            sys.path.insert(0, str(source))
        try:
            import chutes_attest
        except ImportError as exc:
            raise ValueError(f"{required}: {exc}") from exc
    version = getattr(chutes_attest, "__version__", None)
    if not isinstance(version, str) or not _version_at_least(
        version, CHUTES_ATTEST_MIN_VERSION
    ):
        raise ValueError(
            f"{required}: found {version or 'a version without __version__'}"
        )
    try:
        from chutes_attest import receipt as receipt_module
    except ImportError as exc:
        raise ValueError(f"{required}: {exc}") from exc
    return receipt_module


def _regular_input(path, option):
    """An owner trust-input file must be an existing regular file, never a symlink (checked before
    anything reads it)."""
    if path is None:
        return None
    candidate = Path(path)
    if candidate.is_symlink() or not candidate.is_file():
        raise ValueError(f"{option} {path} is not a regular file")
    return path


def verify_platform_contract(
    contract,
    tee,
    *,
    receipt_key,
    provenance_key=None,
    l0_publisher_keys=None,
    transparency_checkpoint=None,
    transparency_entries=None,
    allow_development_platform=False,
    require_transparency=True,
    compute_type="cpu",
    cosign="cosign",
):
    """Verify a served platform contract before any plan or predictor runs; returns named checks
    (``"passed"``/``"skipped"``) and raises ``ValueError`` on any failure.

    The path follows signed receipt fields only: a hardware-qualified, posture-clean receipt needs
    full chutes-attest verification, another posture-clean non-dev-static receipt gets it when
    ``provenance_key`` is given, and any other receipt needs the development opt-in. Every trust root
    is the owner's own input, never the Chutes validator's, the contract's or this checkout's.
    """
    platform_inputs(
        contract,
        tee,
        allow_development_platform=allow_development_platform,
        compute_type=compute_type,
    )
    platform = contract["platforms"][tee]
    receipt = platform["receipt_document"]
    receipt_id, envelope = _verify_receipt_envelope(platform, receipt, receipt_key)
    _bind_receipt_identity(contract, platform, receipt, tee, compute_type)
    _bind_served_pins(platform, receipt)
    checks = {
        "platform_contract": "passed",
        "receipt_digest": "passed",
        "receipt_envelope_signature": "passed",
        "receipt_identity_binding": "passed",
        "served_pin_binding": "passed",
    }
    posture = receipt.get("posture")
    clean = (
        isinstance(posture, dict)
        and set(posture) == RECEIPT_POSTURE_FIELDS
        and all(value is False for value in posture.values())
    )
    status = (receipt.get("qualification") or {}).get("status")
    if clean and status == "hardware-qualified":
        if provenance_key is None:
            raise ValueError(
                "a hardware-qualified platform receipt requires full receipt "
                "verification: pass --provenance-key PATH (and --l0-publisher-keys PATH)"
            )
        full = True
    else:
        full = clean and status != "dev-static" and provenance_key is not None
    if not full:
        if not allow_development_platform:
            raise ValueError(
                "this platform receipt is development evidence (debug, candidate, "
                "development-derived or unverified provenance); it can only be bound to "
                "its envelope, digest and pins with --allow-development-platform"
            )
        checks["full_receipt_verification"] = "skipped"
        return checks
    if receipt.get("l0") is None:
        raise ValueError(
            "platform receipt carries no L0 publication; full verification refuses it "
            "(every receipt the Chutes validator stores carries one)"
        )
    if l0_publisher_keys is None:
        raise ValueError(
            "platform receipt carries an L0 publication: full verification needs "
            "--l0-publisher-keys PATH, an owner-approved chutes.l0-publisher-keys "
            "registry (the file chutes-attest verify --l0-publisher-keys takes)"
        )
    _regular_input(provenance_key, "--provenance-key")
    _regular_input(l0_publisher_keys, "--l0-publisher-keys")
    _regular_input(transparency_checkpoint, "--transparency-checkpoint")
    _regular_input(transparency_entries, "--transparency-entries")
    receipt_module = _chutes_attest_receipt()
    checkpoint = entries = None
    try:
        if transparency_checkpoint is not None:
            checkpoint = receipt_module.load_transparency_checkpoint(
                transparency_checkpoint
            )
        if transparency_entries is not None:
            entries = receipt_module.load_transparency_entries(transparency_entries)
    except (OSError, ValueError) as exc:
        raise ValueError(f"transparency input refused: {exc}") from exc
    try:
        result = receipt_module.verify_receipt(
            {"receipt_id": receipt_id, "document": receipt, **envelope},
            provenance_pubkey=provenance_key,
            receipt_pubkey=receipt_key,
            l0_publisher_registry=l0_publisher_keys,
            transparency_checkpoint=checkpoint,
            transparency_entries=entries,
            cosign_binary=cosign,
            require_transparency=require_transparency,
        )
    except receipt_module.ReceiptVerificationError as exc:
        text = str(exc)
        if text.startswith("receipt_transparency:"):
            raise ValueError(f"{text}; {TRANSPARENCY_HINT}") from exc
        raise ValueError(f"full receipt verification failed: {text}") from exc
    returned = result.get("checks") if isinstance(result, dict) else None
    if (
        not isinstance(result, dict)
        or result.get("passed") is not True
        or not isinstance(returned, dict)
        or not returned
    ):
        raise ValueError("chutes-attest returned no passing receipt verdict")
    for name, state in returned.items():
        if state == "passed":
            continue
        if name == "receipt_transparency" and state == "skipped":
            if not require_transparency:
                continue
            raise ValueError(
                f"receipt transparency was not verified; {TRANSPARENCY_HINT}"
            )
        raise ValueError(f"full receipt verification did not pass {name} ({state})")
    checks.update(returned)
    checks["full_receipt_verification"] = "passed"
    return checks


def verification_summary(contract, tee, checks):
    """The one-line stderr summary of what ``verify_platform_contract`` established."""
    platform = contract["platforms"][tee]
    receipt = platform["receipt_document"]
    head = (
        f"platform contract {contract['contract_sha256'][:12]} ({tee}): receipt "
        f"{platform['receipt_id'][:12]} for release {receipt['release_id']!r} on channel "
        f"{receipt['channel']!r}: envelope, digest, release identity and "
        f"{len(platform['pins'])} served pin(s) verified"
    )
    if checks.get("full_receipt_verification") != "passed":
        return (
            head + "; L0 publication and transparency not verified (development path)"
        )
    l0 = platform["receipt_document"]["l0"]
    transparency = platform["receipt_envelope"]["transparency"]
    mode = transparency.get("mode")
    if mode == "chain" and transparency.get("entries"):
        mode = f"chain, log index {transparency['entries'][0].get('log_index')}"
    if checks.get("receipt_transparency") == "skipped":
        mode += ", not verified (--allow-receipt-without-transparency)"
    return (
        head + f"; full receipt verification passed (L0 publisher {l0['key_id']} epoch "
        f"{l0['key_epoch']} generation {l0['generation']}; transparency {mode})"
    )


def gpu_shape_inputs(platform, provenance, profile_id, shape_id, shapes):
    """Select by the signed physical profile and shape, including identical CPU/RAM pairs."""
    if not all(
        isinstance(value, str) and re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", value)
        for value in (profile_id, shape_id)
    ):
        raise ValueError("GPU prediction requires an exact physical profile and shape")
    profiles = [
        p
        for p in provenance["platform_profile_contract"]["profiles"]
        if p["profile_id"] == profile_id and p["status"] == "active"
    ]
    if len(profiles) != 1:
        raise ValueError("GPU profile is unsupported or inactive")
    profile = profiles[0]
    matched = [s for s in profile["shapes"] if s["shape_id"] == shape_id]
    if len(matched) != 1:
        raise ValueError("GPU shape is not admitted by the signed profile")
    shape = matched[0]
    if (
        any(
            type(shape[k]) is not int or shape[k] <= 0
            for k in ("vcpus", "memory_mib", "scratch_gb", "mmio64_mib", "gpu_count")
        )
        or shapes != [{k: shape[k] for k in ("vcpus", "memory_mib")}]
        or len(shape["guest_pci_slot_map"]) != shape["gpu_count"]
    ):
        raise ValueError("GPU prediction must use one exact signed resource shape")
    pins = [
        p
        for p in platform["pins"]
        if p.get("gpu_profile_id") == profile_id
        and p.get("gpu_launch_shape_id") == shape_id
    ]
    entries = [
        m
        for m in provenance["measurements"]
        if m.get("profile_id") == profile_id
        and m.get("shape_id") == shape_id
        and m.get("management_mode") == "platform"
    ]
    if len(pins) != 1 or len(entries) != 1:
        raise ValueError("GPU shape requires one authenticated platform pin")
    pin = pins[0]
    expected = {
        "vcpus": shape["vcpus"],
        "memory_mib": shape["memory_mib"],
        "gpu_count": shape["gpu_count"],
        "expected_gpus": [profile["gpu_identifier"]],
        "gpu_expected_guest_pci_slots": shape["guest_pci_slot_map"],
        "gpu_profile_contract_sha256": provenance["platform_profile_contract_sha256"],
        "management_mode": "platform",
        "compute_type": "gpu",
        "tee_type": "tdx",
    }
    values = entries[0]["values"]
    if (
        any(pin.get(key) != value for key, value in expected.items())
        or pin.get("name") != entries[0]["name"]
        or pin.get("mrtd", "").lower() != values["mrtd"].lower()
        or pin.get("rtmr0", "").lower() != values["boot_rtmrs"]["RTMR0"].lower()
    ):
        raise ValueError("GPU platform pin differs from signed provenance")
    environments = [
        e for e in provenance["launch_environments"] if e["profile_id"] == profile_id
    ]
    if len(environments) != 1:
        raise ValueError("GPU profile requires one signed launch environment")
    environment = environments[0]
    if any(
        not isinstance(environment.get(k), str) or not HEX64.fullmatch(environment[k])
        for k in ("firmware_sha256", "qemu_binary_sha256")
    ) or not re.fullmatch(r"pc-q35-[0-9]+\.[0-9]+", environment["machine_type"]):
        raise ValueError("GPU launch environment is incomplete")
    gpu = {
        "count": shape["gpu_count"],
        "identifiers": [profile["gpu_identifier"]],
        "profile_id": profile_id,
        "shape_id": shape_id,
        "profile_contract_sha256": provenance["platform_profile_contract_sha256"],
        "guest_pci_slots": list(shape["guest_pci_slot_map"]),
        "management_mode": "platform",
        "trust_mode": "td-native",
    }
    selector = (
        "gpu-"
        + hashlib.sha256(
            canonical({"profile_id": profile_id, "shape_id": shape_id})
        ).hexdigest()
    )
    return shape, gpu, selector, environment, pin


def parse_shapes(value):
    """CLI form: 2:8192,4:16384 (vCPUs:memory MiB)."""
    shapes = []
    for entry in value.split(","):
        if not re.fullmatch(r"[1-9][0-9]{0,3}:[1-9][0-9]{0,7}", entry):
            raise ValueError("shapes must be vcpus:memory_mib pairs")
        cpu, memory = map(int, entry.split(":"))
        shapes.append({"vcpus": cpu, "memory_mib": memory})
    if len(shapes) > 128 or len({(s["vcpus"], s["memory_mib"]) for s in shapes}) != len(
        shapes
    ):
        raise ValueError("duplicate or excessive shapes")
    return shapes


def prepare_plan(
    artifact_dir,
    contract,
    tee,
    shapes,
    *,
    python=sys.executable,
    allow_development_platform=False,
    compute_type="cpu",
    gpu_profile_id=None,
    gpu_shape_id=None,
):
    root = Path(artifact_dir).resolve()
    platform, launch, toolchain = platform_inputs(
        contract,
        tee,
        allow_development_platform=allow_development_platform,
        compute_type=compute_type,
    )
    gpu_inputs = None
    if compute_type == "gpu":
        gpu_inputs = gpu_shape_inputs(
            platform, launch, gpu_profile_id, gpu_shape_id, shapes
        )
    elif gpu_profile_id is not None or gpu_shape_id is not None:
        raise ValueError("GPU selectors are invalid for a CPU artifact")
    meta = read_document(root / "artifact.json")
    tools = read_document(root / "tools.json")
    required = {
        "name",
        "artifact_version",
        "guest_integration_version",
        "ssh",
        "allowed_custody_policy_ids",
    }
    if (
        set(meta) != required
        or type(meta["ssh"]) is not bool
        or not re.fullmatch(
            r"[0-9]+\.[0-9]+\.[0-9]+", meta["guest_integration_version"]
        )
    ):
        raise ValueError("invalid artifact.json")
    if (
        not isinstance(meta["allowed_custody_policy_ids"], list)
        or len(meta["allowed_custody_policy_ids"]) > 16
        or any(not HEX64.fullmatch(p) for p in meta["allowed_custody_policy_ids"])
    ):
        raise ValueError("invalid owner custody policy allowlist")
    files = {
        name: root / name
        for name in ("root.qcow2", "kernel", "initrd", "cmdline", "verity-roothash")
    }
    hashes = {name: sha_file(path) for name, path in files.items()}
    # An undecodable byte is kept for the lexical rule.
    cmd = files["cmdline"].read_bytes().decode("utf-8", "surrogateescape")
    verity = files["verity-roothash"].read_text().strip()
    if not HEX64.fullmatch(verity):
        raise ValueError(
            "the verity-roothash file must hold one lowercase sha256 root hash"
        )
    # The lexical rule alone refuses a newline, a NUL or a line over OWNER_CMDLINE_MAX_BYTES.
    words = owner_cmdline_words(cmd)
    if words is None:
        raise ValueError(
            "unhardened command line: printable-ASCII words separated by single spaces "
            "required (no newline, NUL, quote, backslash or bare --; at most "
            f"{OWNER_CMDLINE_MAX_BYTES} bytes)"
        )
    if any(owner_cmdline_key(w).startswith(OWNER_INIT_ENVIRONMENT) for w in words):
        raise ValueError(
            "unhardened command line: a SYSTEMD_* word sets init's environment, which "
            "systemd reads before the command line (SYSTEMD_PROC_CMDLINE replaces it)"
        )
    if [w for w in words if owner_cmdline_key(w) == "verity.roothash"] != [
        "verity.roothash=" + verity
    ]:
        raise ValueError(
            "exactly one verity.roothash=<the verity-roothash file> word required"
        )
    # bare `break` is initramfs-tools' break=premount
    if any(owner_cmdline_override(w) for w in words):
        raise ValueError("unsupported boot override")
    # Counted by normalized key: the kernel takes a repeated key's last value (``panic=1 ... rd.panic=0``).
    for token in CMDLINE_HARDENING_TOKENS:
        if [w for w in words if owner_cmdline_key(w) == owner_cmdline_key(token)] != [
            token
        ]:
            raise ValueError(
                f"unhardened command line: {token} must be present exactly once"
            )
    if gpu_inputs is not None and [
        w for w in words if owner_cmdline_key(w) == "efi"
    ] != [GPU_OWNER_EFI_TOKEN]:
        raise ValueError(
            f"unhardened GPU owner command line: {GPU_OWNER_EFI_TOKEN} must be present "
            "exactly once (and no other efi= value in any spelling)"
        )
    # After the token counts, so a line without its tokens reports those first.
    if [w for w in words if owner_cmdline_key(w) == "root"] != [OWNER_ROOT]:
        raise ValueError(
            f"unsupported boot override: exactly one {OWNER_ROOT} required"
        )
    lines = owner_cmdline_lines("gpu" if gpu_inputs is not None else "cpu", verity)
    if cmd not in lines:
        raise ValueError(
            "unhardened command line: not a line the owner image build emits; it must be "
            f"exactly one of: {' | '.join(lines)}"
        )
    common = {
        "schema": "chutes.vm-artifact-provenance.v1",
        "version": 1,
        "artifact_name": meta["name"],
        "tee_type": tee,
        "platform_release_channel": contract["channel"],
        "root_sha256": hashes["root.qcow2"],
        "kernel_sha256": hashes["kernel"],
        "initrd_sha256": hashes["initrd"],
        "cmdline_sha256": hashes["cmdline"],
        "cmdline": cmd,
        "verity_root_hash": verity,
        "guest_integration_version": meta["guest_integration_version"],
        "boot_config": {
            "kernel_measurement_mode": "direct",
            "shapes": shapes,
            "snp_policy": 196608,
            "snp_vcpu_type": "EPYC-v4",
        },
        "platform_contract_sha256": contract["contract_sha256"],
        "ssh": meta["ssh"],
        "allowed_custody_policy_ids": meta["allowed_custody_policy_ids"],
    }
    if gpu_inputs is not None:
        shape, gpu, selector, environment, pin = gpu_inputs
        common.update(
            schema="chutes.vm-artifact-provenance.v2", version=2, compute_type="gpu"
        )
        common["boot_config"] = {
            "kernel_measurement_mode": launch["artifacts"]["kernel_measurement_mode"],
            "shapes": [
                {
                    "profile_id": gpu_profile_id,
                    "shape_id": gpu_shape_id,
                    **{
                        k: shape[k]
                        for k in ("vcpus", "memory_mib", "scratch_gb", "mmio64_mib")
                    },
                }
            ],
        }
        output = root / f"prediction-{selector}.json"
        argv = [
            python,
            str(SCRIPTS / "tdx-predict-measurements.py"),
            "--role",
            "gpu",
            "--owner-vm",
            "--version",
            meta["artifact_version"],
            "--gpu-profile-id",
            gpu_profile_id,
            "--gpu-shape-id",
            gpu_shape_id,
            "--gpu-launch-environments",
            tools["gpu_launch_environments"],
            "--image",
            str(files["root.qcow2"]),
            "--firmware",
            tools["firmware"],
            "--kernel",
            str(files["kernel"]),
            "--initrd",
            str(files["initrd"]),
            "--cmdline",
            str(files["cmdline"]),
            "--verity-roothash",
            str(files["verity-roothash"]),
            "--rtmr3",
            str(root / "rtmr3"),
            "--tdx-measure-binary",
            tools["tdx_measure_binary"],
            "--output",
            str(output),
        ]
        if common["boot_config"]["kernel_measurement_mode"] == "qemu-patched":
            argv.append("--patch-kernel")
        if any(not isinstance(value, str) or "\x00" in value for value in argv):
            raise ValueError("invalid tool path")
        return {
            "schema": "chutes.vm-measurement-plan.v1",
            "compute_type": "gpu",
            "provenance_base": common,
            "launch_contract": environment,
            "platform_profile_contract": launch["platform_profile_contract"],
            "toolchain": toolchain,
            "tools": tools,
            "platform_pin": pin,
            "shapes": [
                {
                    "profile_id": selector,
                    "gpu": gpu,
                    "output": str(output),
                    **{
                        k: shape[k]
                        for k in ("vcpus", "memory_mib", "scratch_gb", "mmio64_mib")
                    },
                }
            ],
            "commands": [argv],
            "development_platform": is_development_platform(platform),
        }
    selected = []
    commands = []
    for shape in shapes:
        matches = [
            p
            for p in platform["pins"]
            if p.get("vcpus") == shape["vcpus"]
            and (tee == "sev-snp" or p.get("memory_mib") == shape["memory_mib"])
        ]
        if len(matches) != 1:
            raise ValueError("shape lacks one qualified platform pin")
        pin = matches[0]
        profile = pin.get("profile_id") or f'{shape["vcpus"]}vcpu'
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", profile):
            raise ValueError("unsafe platform profile id")
        output = root / f"prediction-{profile}.json"
        if tee == "tdx":
            argv = [
                python,
                str(SCRIPTS / "tdx-predict-measurements.py"),
                "--role",
                "cpu",
                "--owner-vm",
                "--version",
                meta["artifact_version"],
                "--profile",
                profile,
                "--image",
                str(files["root.qcow2"]),
                "--firmware",
                tools["firmware"],
                "--kernel",
                str(files["kernel"]),
                "--initrd",
                str(files["initrd"]),
                "--cmdline",
                str(files["cmdline"]),
                "--verity-roothash",
                str(files["verity-roothash"]),
                "--rtmr3",
                str(root / "rtmr3"),
                "--tdx-measure-binary",
                tools["tdx_measure_binary"],
                "--output",
                str(output),
            ]
            if launch["kernel_measurement_mode"] == "qemu-patched":
                argv.append("--patch-kernel")
        else:
            argv = [
                python,
                str(SCRIPTS / "snp-measure.py"),
                "--ovmf",
                tools["firmware"],
                "--vcpus",
                str(shape["vcpus"]),
                "--vcpu-type",
                launch["vcpu_type"],
                "--vmm-type",
                launch["vmm_type"],
                "--kernel",
                str(files["kernel"]),
                "--initrd",
                str(files["initrd"]),
                "--append",
                cmd,
                "--tool",
                tools["snp_measure_binary"],
                "--tool-lock",
                tools["snp_tool_lock"],
            ]
        if any(not isinstance(v, str) or "\x00" in v for v in argv):
            raise ValueError("invalid tool path")
        commands.append(argv)
        selected.append({**shape, "profile_id": profile, "output": str(output)})
    return {
        "schema": "chutes.vm-measurement-plan.v1",
        "provenance_base": common,
        "launch_contract": launch,
        "toolchain": toolchain,
        "tools": tools,
        "shapes": selected,
        "commands": commands,
        "development_platform": is_development_platform(platform),
    }


def verify_local_tools(plan, tee):
    tools = plan["tools"]
    chain = plan["toolchain"]
    launch = plan["launch_contract"]
    development = plan.get("development_platform", False)
    inputs = [("firmware", launch["firmware_sha256"])]
    if tee == "tdx" or not development:
        inputs.append(
            (
                "qemu",
                (
                    launch["qemu_binary_sha256"]
                    if development or plan.get("compute_type") == "gpu"
                    else chain["qemu"]["binary_sha256"]
                ),
            )
        )
    for field, expected in inputs:
        # No predictor runs QEMU: its data is in the installed profile contract, which has to be the
        # signed one (below). A local copy of the hosts' QEMU is compared when tools.json names one.
        if field == "qemu" and "qemu" not in tools and plan.get("compute_type") != "gpu":
            continue
        if sha_file(Path(tools[field])) != expected:
            raise ValueError(f"local {field} differs from platform")
    if tee == "tdx":
        # The local executable digest is an owner tool pin, not a claim of reproduction.
        if (
            not HEX64.fullmatch(tools["tdx_measure_binary_sha256"])
            or sha_file(Path(tools["tdx_measure_binary"]))
            != tools["tdx_measure_binary_sha256"]
        ):
            raise ValueError("local predictor differs from owner pin")
        sys.path.insert(0, str(SCRIPTS.parents[1] / "host-tools/scripts"))
        if plan.get("compute_type") == "gpu":
            verify_gpu_tools(plan)
            return
        from chutes.guest.tdx_profiles import load_tdx_launch_contract

        local = load_tdx_launch_contract()
        if (
            local.digest_sha256 != launch["sha256"]
            or local.qemu_binary_sha256 != launch["qemu_binary_sha256"]
        ):
            raise ValueError(
                "installed predictor platform contract differs from receipt"
            )
        if development:
            if (
                local.qemu_package_version != launch["qemu_package_version"]
                or local.machine_type != launch["machine_type"]
            ):
                raise ValueError(
                    "installed predictor QEMU package differs from signed provenance"
                )
            for shape in plan["shapes"]:
                profile = local.by_id(shape["profile_id"])
                if (profile.vcpus, profile.memory_mib) != (
                    shape["vcpus"],
                    shape["memory_mib"],
                ):
                    raise ValueError(
                        "installed predictor profile differs from signed provenance"
                    )
    else:
        lock = read_document(Path(tools["snp_tool_lock"]))
        # distribution_sha256 is optional here; snp-measure.py checks it when the plan's commands run.
        if development and (
            set(lock) - {"distribution_sha256"}
            != {"schema", "version", "tool_version", "wheel_sha256", "binary_sha256"}
            or lock.get("schema") != "chutes.snp-measure-tool-lock.v1"
            or type(lock.get("version")) is not int
            or lock["version"] != 1
            or any(
                not isinstance(lock.get(field), str) or not HEX64.fullmatch(lock[field])
                for field in ("wheel_sha256", "binary_sha256", "distribution_sha256")
                if field != "distribution_sha256" or field in lock
            )
        ):
            raise ValueError(
                "development SNP prediction requires an owner-approved declared wheel/executable lock"
            )
        expected_version = (
            launch["tool"]["version"]
            if development
            else chain["sev_snp_measure"]["version"]
        )
        if (
            snp_tool_version(lock.get("tool_version")) != snp_tool_version(expected_version)
            or (
                chain is not None
                and lock.get("wheel_sha256") != chain["sev_snp_measure"]["wheel_sha256"]
            )
            or sha_file(Path(tools["snp_measure_binary"])) != lock.get("binary_sha256")
        ):
            raise ValueError("local SNP tool differs from pinned wheel/version lock")


def verify_gpu_tools(plan):
    from chutes.guest.gpu_tdx_profiles import load_gpu_platform_profile_contract

    local = load_gpu_platform_profile_contract()
    gpu = plan["shapes"][0]["gpu"]
    if (
        local.digest_sha256 != gpu["profile_contract_sha256"]
        or local.document != plan["platform_profile_contract"]
    ):
        raise ValueError(
            "installed GPU profile contract differs from signed provenance"
        )
    local.by_id(gpu["profile_id"]).shape_for(gpu["shape_id"])
    environments = read_document(Path(plan["tools"]["gpu_launch_environments"]))
    if (
        environments.get("schema") != "chutes.gpu-prediction-environments"
        or type(environments.get("version")) is not int
        or environments["version"] != 2
    ):
        raise ValueError("GPU predictor requires version-2 launch environments")
    rows = [
        row
        for row in environments["profiles"]
        if row["profile_id"] == gpu["profile_id"]
    ]
    if len(rows) != 1:
        raise ValueError("GPU predictor environment is ambiguous")
    row = rows[0]
    signed = plan["launch_contract"]
    for key in (
        "firmware_filename",
        "qemu_package",
        "qemu_package_version",
        "machine_type",
        "cpu",
        "predictor_cpu",
    ):
        if row.get(key) != signed[key]:
            raise ValueError("GPU predictor environment differs from signed provenance")
    if (
        sha_file(Path(row["firmware"])) != signed["firmware_sha256"]
        or sha_file(Path(row["qemu_binary"])) != signed["qemu_binary_sha256"]
        or Path(row["qemu_binary"]).name != signed["qemu_binary"]
    ):
        raise ValueError("GPU predictor binaries differ from signed provenance")
    if plan["toolchain"] is not None:
        chain = plan["toolchain"]
        if (
            chain["firmware"]["sha256"] != signed["firmware_sha256"]
            or chain["qemu"]["binary_sha256"] != signed["qemu_binary_sha256"]
            or chain["qemu"]["package_version"] != signed["qemu_package_version"]
        ):
            raise ValueError(
                "GPU reproduction inputs differ from signed launch environment"
            )


def assemble_provenance(plan, tee, outputs):
    rows = []
    for shape, output in zip(plan["shapes"], outputs, strict=True):
        if tee == "tdx":
            candidates = [
                m
                for m in output["measurements"]
                if (
                    (
                        m["profile_id"] == shape["gpu"]["profile_id"]
                        and m.get("shape_id") == shape["gpu"]["shape_id"]
                        and m.get("management_mode") == "platform"
                    )
                    if plan.get("compute_type") == "gpu"
                    else m["profile_id"] == shape["profile_id"]
                )
            ]
            if len(candidates) != 1:
                raise ValueError("predictor profile mismatch")
            values = candidates[0]["values"]
            values = {
                "mrtd": values["mrtd"].lower(),
                "boot_rtmrs": {k: v.lower() for k, v in values["boot_rtmrs"].items()},
                "runtime_rtmrs": {
                    k: v.lower() for k, v in values["runtime_rtmrs"].items()
                },
            }
            if plan.get("compute_type") == "gpu" and (
                values["mrtd"] != plan["platform_pin"]["mrtd"].lower()
                or values["boot_rtmrs"]["RTMR0"]
                != plan["platform_pin"]["rtmr0"].lower()
            ):
                raise ValueError(
                    "owner GPU firmware/topology differs from the signed platform"
                )
        else:
            measured = output.strip().lower()
            if not re.fullmatch(r"[a-f0-9]{96}", measured):
                raise ValueError("invalid SNP measurement output")
            values = {
                "measurement": measured,
                **{
                    k: plan["launch_contract"][k]
                    for k in (
                        "firmware_sha256",
                        "tool",
                        "policy",
                        "vcpu_type",
                        "vmm_type",
                    )
                },
            }
        rows.append(
            {
                "name": "vm-" + shape["profile_id"],
                "profile_id": shape["profile_id"],
                "vcpus": shape["vcpus"],
                "memory_mib": shape["memory_mib"],
                "values": values,
                **(
                    {key: shape[key] for key in ("scratch_gb", "mmio64_mib", "gpu")}
                    if plan.get("compute_type") == "gpu"
                    else {}
                ),
            }
        )
    return {**plan["provenance_base"], "measurements": rows}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--platform-contract", type=Path, required=True)
    parser.add_argument("--tee-type", choices=("tdx", "sev-snp"), required=True)
    parser.add_argument("--shapes", required=True)
    parser.add_argument("--compute-type", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--gpu-profile-id")
    parser.add_argument("--gpu-shape-id")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--allow-development-platform",
        action="store_true",
        help="Explicitly approve a verified private development receipt; does not qualify it.",
    )
    parser.add_argument(
        "--receipt-key",
        type=Path,
        required=True,
        help="Ed25519 PEM public key of the Chutes validator's release-receipt signer "
        "(obtained out of band, never from the validator itself).",
    )
    parser.add_argument(
        "--provenance-key",
        type=Path,
        help="Platform provenance signing public key (cosign); required for a "
        "hardware-qualified contract.",
    )
    parser.add_argument("--cosign", default="cosign", help="cosign binary (offline).")
    parser.add_argument(
        "--l0-publisher-keys",
        type=Path,
        help="Owner-approved chutes.l0-publisher-keys registry; required whenever "
        "the receipt is fully verified.",
    )
    parser.add_argument(
        "--transparency-checkpoint",
        type=Path,
        help="A receipt-log checkpoint you saved earlier (chain mode).",
    )
    parser.add_argument(
        "--transparency-entries",
        type=Path,
        help="The combined pages of GET /releases/receipts/log (chain mode).",
    )
    parser.add_argument(
        "--allow-receipt-without-transparency",
        action="store_true",
        help="Accept a receipt whose transparency cannot be verified (mode none); "
        "default off.",
    )
    args = parser.parse_args(argv)
    contract = read_document(args.platform_contract)
    checks = verify_platform_contract(
        contract,
        args.tee_type,
        receipt_key=args.receipt_key,
        provenance_key=args.provenance_key,
        l0_publisher_keys=args.l0_publisher_keys,
        transparency_checkpoint=args.transparency_checkpoint,
        transparency_entries=args.transparency_entries,
        allow_development_platform=args.allow_development_platform,
        require_transparency=not args.allow_receipt_without_transparency,
        compute_type=args.compute_type,
        cosign=args.cosign,
    )
    print(verification_summary(contract, args.tee_type, checks), file=sys.stderr)
    plan = prepare_plan(
        args.artifact_dir,
        contract,
        args.tee_type,
        parse_shapes(args.shapes),
        allow_development_platform=args.allow_development_platform,
        compute_type=args.compute_type,
        gpu_profile_id=args.gpu_profile_id,
        gpu_shape_id=args.gpu_shape_id,
    )
    if not args.execute:
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0
    verify_local_tools(plan, args.tee_type)
    outputs = []
    for shape, command in zip(plan["shapes"], plan["commands"], strict=True):
        result = subprocess.run(command, capture_output=True, text=True, timeout=1800)
        if result.returncode != 0:
            sys.stderr.write(result.stderr or result.stdout)
            raise SystemExit(f"the predictor failed for {shape['vcpus']} vCPUs and {shape['memory_mib']} MiB")
        outputs.append(
            read_document(Path(shape["output"]))
            if args.tee_type == "tdx"
            else result.stdout
        )
    provenance = assemble_provenance(plan, args.tee_type, outputs)
    output = args.output or args.artifact_dir / "provenance.json"
    if output.exists():
        raise ValueError("refusing to replace existing provenance")
    with output.open("xb") as stream:
        stream.write(canonical(provenance) + b"\n")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, KeyError, OSError) as exc:
        raise SystemExit(str(exc))
