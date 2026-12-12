#!/usr/bin/env python3
"""Capture, authenticate and sign one CPU/storage TEE measurement sample.

Both entry points verify the signed image provenance and capture against one provenance row; a
capture never defines a measurement value. Bare metal: the live quote or report must close over the
row. GCP: the image-dependent registers must equal the row and replay event by event to the build's
prediction (``--prediction``); the observed firmware values go into ``capture.raw.gcp_observed`` for
the renderer's signed firmware-index check. A GCP TDX image with runtime events
(chutes-runtime-events/v1) extends RTMR3 over the row's boot value: the log it serves must replay
from that value to the quoted RTMR3, and the events the quote covers are kept in
``capture.raw.runtime_event_log``. Output:
canonical measurement JSON and detached-signed raw evidence. The Chutes validator applies the same
rules.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import binascii
import hashlib
import importlib.util
import json
import os
import re
import stat
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType
from typing import Any

import httpx
from cryptography import x509
from cryptography.hazmat.primitives import serialization

REPO_ROOT = Path(__file__).resolve().parents[2]
CHUTES_ATTEST_SRC = REPO_ROOT / "src" / "chutes-attest"
if str(CHUTES_ATTEST_SRC) not in sys.path:
    sys.path.insert(0, str(CHUTES_ATTEST_SRC))
# The guest's shared sources: chutes-runtime-events/v1's protocol module (_runtime_events).
COMMON_SOURCE = REPO_ROOT / "src" / "chutes-guest-common"

from chutes_attest import __version__ as CHUTES_ATTEST_VERSION  # noqa: E402
from chutes_attest import snp_verify as SNP_VERIFY  # noqa: E402
from chutes_attest import tdx_verify as TDX_VERIFY  # noqa: E402
from chutes_attest import verifier as ATTEST_VERIFIER  # noqa: E402
from chutes_attest.gcp_vtpm import verify_vtpm_quote  # noqa: E402
from chutes_attest.quote import parse_quote  # noqa: E402
from chutes_attest.report_data_tags import report_data_nonce  # noqa: E402
from chutes_attest.snp_policy import (  # noqa: E402
    TCB_COMPONENTS,
    TURIN_TCB_COMPONENTS,
    tcb_components,
    tcb_parts,
)
from chutes_attest.snp_quote import parse_snp_report  # noqa: E402
from chutes_attest.snp_verify import verify_snp_report  # noqa: E402

HEX96_RE = re.compile(r"^[0-9A-F]{96}$")
MIN_TCB_COMPONENTS = frozenset(TCB_COMPONENTS) | frozenset(TURIN_TCB_COMPONENTS)
# GCP SEV-SNP vTPM image identity (set version 2): PCR4 (EFI boot applications:
# shim, GRUB), PCR7 (Secure Boot state), PCR8 (GRUB commands + kernel cmdline with
# verity.roothash), PCR9 (kernel/initrd).
GCP_SNP_VTPM_PCR_SET = ("4", "7", "8", "9")
ZERO_RTMR = "0" * 96
# The prediction a GCP capture cross-checks, the six keys of the public /vtpm/quote body, and the
# TCG events the cross-check reads.
GCP_PREDICTION_SCHEMA = "chutes.gcp-measurement-prediction.v1"
VTPM_QUOTE_KEYS = frozenset(
    {"ak_cert", "quote_msg", "quote_sig", "pcrs", "event_log", "event_log_sha256"}
)
EV_EFI_PLATFORM_FIRMWARE_BLOB2 = 0x8000000A
EV_S_CRTM_VERSION = 0x00000008
# The CCEL's MR index of each predicted TDX register (1-based: MR1 = RTMR0).
TDX_PREDICTED_REGISTERS = {2: "RTMR1", 3: "RTMR2"}
SNP_PREDICTED_REGISTERS = {4: "PCR4", 7: "PCR7", 8: "PCR8", 9: "PCR9"}
SNP_QUOTED_PCRS = tuple(range(10))
PLATFORM_FILE_NAMES = {
    "table_loader",
    "acpi_rsdp",
    "acpi_tables",
    "smbios_tables",
    "dmi_tables",
}
# The verifier a bare-metal capture names, per TEE type.
SNP_VERIFIER_TOOL = "chutes-attest.snp_verify"
TDX_VERIFIER_TOOL = "dcap-qvl"
HEX64_LOWER_RE = re.compile(r"^[0-9a-f]{64}$")
# The attestation front's route of the runtime event log (an image with runtime events only).
RUNTIME_EVENTS_LOG_PATH = "runtime-events/event-log"


def _load_script(filename: str) -> ModuleType:
    path = Path(__file__).with_name(filename)
    spec = importlib.util.spec_from_file_location(
        f"_capture_{filename.replace('-', '_')}", path
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load capture helper {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


PROVENANCE = _load_script("guest-image-provenance.py")
GPU_EVIDENCE = _load_script("gpu-evidence.py")
CCEL = _load_script("tdx-ccel.py")
GCP_MODEL = _load_script("gcp_prediction.py")


def _runtime_events() -> ModuleType:
    """chutes-runtime-events/v1's protocol module: this tree's guest-common copy, the bytes the
    image carries, never another installed copy. Imported only by a capture that reads a runtime
    event log, so a capture that reads none needs no guest sources."""
    if str(COMMON_SOURCE) not in sys.path:
        sys.path.insert(0, str(COMMON_SOURCE))
    try:
        from chutes_guest_common import runtime_events
    except ImportError as exc:
        raise RuntimeError(
            "reading a runtime event log needs this tree's src/chutes-guest-common"
        ) from exc
    if not Path(runtime_events.__file__).resolve().is_relative_to(COMMON_SOURCE):
        raise RuntimeError(
            "reading a runtime event log needs this tree's src/chutes-guest-common, "
            f"not {runtime_events.__file__}"
        )
    return runtime_events


def _public_quote_slot(nonce: str) -> str:
    """report_data[0:32] every network-reachable quote route binds: sha256(tag || nonce)."""
    return report_data_nonce("public-quote", nonce)


def _require_public_quote_binding(
    observed_slot: str, observed_cert_hash: str, nonce: str, spki_sha256: str, what: str
) -> None:
    if observed_slot == nonce:
        raise ValueError(
            f"{what} binds the RAW nonce, not the tagged public-quote slot; capture only images whose "
            "attestation service binds the tagged slot (rebuild the image)"
        )
    if observed_slot != _public_quote_slot(nonce) or observed_cert_hash != spki_sha256:
        raise ValueError(f"{what} failed fresh nonce/SPKI channel binding")


def parse_bool(value: str) -> bool:
    return PROVENANCE.parse_bool(value)


def parse_min_tcb(value: str) -> dict[str, int]:
    """``--min-tcb``: 0..255 values for TCB components; ``_model_min_tcb`` requires exactly the
    pinned model's components (Turin adds fmc) once ``--processor-model`` is known."""
    try:
        parts = [part.split("=", 1) for part in value.split(",")]
        result = {key.strip(): int(level) for key, level in parts}
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(
            "--min-tcb must be comma-separated key=integer pairs"
        ) from exc
    if (
        len(result) != len(parts)
        or not set(result) <= MIN_TCB_COMPONENTS
        or any(not 0 <= level <= 255 for level in result.values())
    ):
        raise argparse.ArgumentTypeError(
            "--min-tcb must provide 0..255 values for exactly the pinned model's TCB "
            f"components (of {sorted(MIN_TCB_COMPONENTS)})"
        )
    return result


def _model_min_tcb(processor_model: str, min_tcb: dict[str, int]) -> dict[str, int]:
    """``min_tcb`` in the model's component order; exactly its components (Turin: fmc too)."""
    components = tcb_components(processor_model)
    if set(min_tcb) != set(components):
        raise ValueError(
            f"--min-tcb must carry exactly {sorted(components)} for {processor_model}"
        )
    return {key: min_tcb[key] for key in components}


def parse_security_flag(value: str) -> tuple[str, bool]:
    tag, separator, raw = value.partition("=")
    normalized = raw.strip().lower()
    if (
        not separator
        or tag not in {"2", "3", "4", "5"}
        or normalized
        not in {
            "true",
            "false",
        }
    ):
        raise argparse.ArgumentTypeError(
            "--vtpm-security-flag must be TAG=true|false for tag 2, 3, 4, or 5"
        )
    return tag, normalized == "true"


def _require_regular(path: Path, what: str) -> None:
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"{what} must be a regular non-symlink file: {path}")


def _require_private_key(path: Path) -> None:
    _require_regular(path, "capture signing key")
    resolved = path.resolve(strict=True)
    if resolved.is_relative_to(REPO_ROOT):
        raise ValueError("capture signing key must be external to the repository")
    mode = stat.S_IMODE(resolved.stat().st_mode)
    if mode != 0o600:
        raise ValueError(
            f"capture signing key must have mode 0600, got {mode:04o}: {path}"
        )


def _decode_b64(value: Any, what: str, *, allow_empty: bool = False) -> bytes:
    if not isinstance(value, str):
        raise ValueError(f"{what} must be a base64 string")
    try:
        decoded = base64.b64decode(value, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ValueError(f"{what} is not canonical base64") from exc
    if not decoded and not allow_empty:
        raise ValueError(f"{what} must not be empty")
    return decoded


def _canonical_b64(value: bytes) -> str:
    return base64.b64encode(value).decode("ascii")


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _spki_sha256(cert_der: bytes) -> str:
    cert = x509.load_der_x509_certificate(cert_der)
    spki = cert.public_key().public_bytes(
        serialization.Encoding.DER,
        serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    return _sha256(spki)


def _write_atomic(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        os.fchmod(descriptor, 0o644)
        with os.fdopen(descriptor, "wb") as output:
            output.write(payload)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


def _verify_signature(
    payload: Path, signature: Path, public_key: Path, *, cosign_binary: str
) -> None:
    for path, what in (
        (payload, "provenance"),
        (signature, "provenance signature"),
        (public_key, "provenance public key"),
    ):
        _require_regular(path, what)
    # No shell; every operator-provided value remains a distinct argv field.
    process = PROVENANCE.subprocess.run(
        [
            cosign_binary,
            "verify-blob",
            "--key",
            str(public_key),
            "--signature",
            str(signature),
            "--insecure-ignore-tlog",
            str(payload),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    if process.returncode != 0:
        detail = (process.stderr or process.stdout or "").strip()
        raise ValueError(f"cosign rejected signed provenance: {detail[-1000:]}")


def _load_json(path: Path, what: str) -> dict[str, Any]:
    _require_regular(path, what)
    try:
        document = json.loads(
            path.read_text(encoding="ascii"),
            object_pairs_hook=PROVENANCE._reject_duplicate_keys,
            parse_constant=lambda value: (_ for _ in ()).throw(
                ValueError(f"non-finite JSON value {value}")
            ),
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{what} is not valid strict JSON: {path}") from exc
    if not isinstance(document, dict):
        raise ValueError(f"{what} root must be an object: {path}")
    return document


def _resource_tail(value: Any, what: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"GCP instance description has invalid {what}")
    return value.rstrip("/").rsplit("/", 1)[-1]


def _require_secure_boot_posture(
    document: dict[str, Any], args: argparse.Namespace
) -> None:
    """GCP SEV-SNP image identity pins PCR7 (the Secure Boot state), so a Secure-Boot-off instance is
    refused unless the operator accepts it. The state comes from the signed instance description
    (``verification.gcp_instance.description``), so the renderer can record it in the pin.
    """
    allow_off = getattr(args, "allow_secure_boot_off", False) is True
    if args.tee_type != "sev-snp":
        if allow_off:
            raise ValueError("--allow-secure-boot-off is GCP SEV-SNP-only")
        return
    shielded = document.get("shieldedInstanceConfig")
    if isinstance(shielded, dict) and shielded.get("enableSecureBoot") is True:
        return
    if not allow_off:
        raise ValueError(
            "GCP SEV-SNP capture requires shieldedInstanceConfig.enableSecureBoot=true in the "
            "instance description (PCR7 pins the Secure Boot state); pass "
            "--allow-secure-boot-off to capture a Secure-Boot-off instance"
        )
    print(
        "WARNING: --allow-secure-boot-off: capturing a GCP SEV-SNP instance with Secure Boot "
        "off; PCR7 pins the off state and the rendered pin description records it",
        file=sys.stderr,
    )


def _load_gcp_instance(
    args: argparse.Namespace, provider: str
) -> dict[str, Any] | None:
    if provider != "gcp":
        if args.instance_description is not None:
            raise ValueError("--instance-description is GCP-only")
        if getattr(args, "allow_secure_boot_off", False):
            raise ValueError("--allow-secure-boot-off is GCP SEV-SNP-only")
        if getattr(args, "expected_internal_ip", None) is not None:
            raise ValueError("--expected-internal-ip is GCP-only")
        return None
    if args.instance_description is None:
        raise ValueError(
            "GCP capture requires --instance-description from gcloud describe"
        )
    document = _load_json(args.instance_description, "GCP instance description")
    if (
        not isinstance(args.expected_instance_id, int)
        or isinstance(args.expected_instance_id, bool)
        or args.expected_instance_id <= 0
    ):
        raise ValueError("GCP capture requires a positive --expected-instance-id")
    expected = {
        "name": args.expected_instance_name,
        "id": str(args.expected_instance_id),
        "zone": args.expected_zone,
        "machine_type": args.expected_machine_type,
        "project_id": args.expected_project_id,
    }
    if any(not isinstance(value, str) or not value for value in expected.values()):
        raise ValueError(
            "GCP capture requires expected project, zone, instance name/id, and machine type"
        )
    # The capture binds exactly one address: the external one or, for an instance without one, its
    # internal networkIP.
    expected_internal_ip = getattr(args, "expected_internal_ip", None)
    if (args.expected_external_ip is None) == (expected_internal_ip is None):
        raise ValueError(
            "GCP capture binds exactly one address: pass exactly one of "
            "--expected-external-ip and --expected-internal-ip"
        )
    internal = expected_internal_ip is not None
    if not internal and (
        not isinstance(args.expected_external_ip, str)
        or not args.expected_external_ip
        or args.host != args.expected_external_ip
    ):
        raise ValueError(
            "GCP capture requires --host and --expected-external-ip to name the same exact address"
        )
    if internal and (
        not isinstance(expected_internal_ip, str)
        or not expected_internal_ip
        or args.host != expected_internal_ip
    ):
        raise ValueError(
            "GCP capture requires --host and --expected-internal-ip to name the same exact address"
        )
    self_link = document.get("selfLink")
    project_marker = f"/projects/{expected['project_id']}/"
    confidential = document.get("confidentialInstanceConfig")
    scheduling = document.get("scheduling")
    if (
        document.get("name") != expected["name"]
        or str(document.get("id")) != expected["id"]
        or _resource_tail(document.get("zone"), "zone") != expected["zone"]
        or _resource_tail(document.get("machineType"), "machineType")
        != expected["machine_type"]
        or not isinstance(self_link, str)
        or project_marker not in self_link
        or document.get("status") != "RUNNING"
        or not isinstance(confidential, dict)
        or confidential.get("confidentialInstanceType")
        != ("TDX" if args.tee_type == "tdx" else "SEV_SNP")
        or not isinstance(scheduling, dict)
        or scheduling.get("onHostMaintenance") != "TERMINATE"
    ):
        raise ValueError(
            "GCP instance description does not match the exact running Confidential VM contract"
        )
    _require_secure_boot_posture(document, args)
    interfaces = document.get("networkInterfaces")
    if not isinstance(interfaces, list):
        raise ValueError("GCP instance description has invalid networkInterfaces")
    external_ips: list[str] = []
    for interface in interfaces:
        if not isinstance(interface, dict):
            raise ValueError("GCP instance description has invalid network interface")
        access_configs = interface.get("accessConfigs", [])
        if not isinstance(access_configs, list):
            raise ValueError("GCP instance description has invalid accessConfigs")
        for access in access_configs:
            if not isinstance(access, dict):
                raise ValueError("GCP instance description has invalid access config")
            nat_ip = access.get("natIP")
            if nat_ip is not None:
                if not isinstance(nat_ip, str) or not nat_ip:
                    raise ValueError("GCP instance description has invalid external IP")
                external_ips.append(nat_ip)
    external_ips.sort()
    internal_ip = None
    if not internal:
        if external_ips != [args.expected_external_ip]:
            raise ValueError(
                "GCP instance external IP does not match --expected-external-ip"
            )
    else:
        # An instance with any external address (IPv4 natIP or IPv6 externalIpv6) is never receipted
        # internal.
        if external_ips:
            raise ValueError(
                "the internal-address form refuses an instance with an external IP "
                "(capture it with --expected-external-ip)"
            )
        for interface in interfaces:
            ipv6_configs = interface.get("ipv6AccessConfigs", [])
            if not isinstance(ipv6_configs, list) or any(
                not isinstance(access, dict) or access.get("externalIpv6") is not None
                for access in ipv6_configs
            ):
                raise ValueError(
                    "the internal-address form refuses an instance with an external IPv6 "
                    "address (ipv6AccessConfigs externalIpv6)"
                )
        if (
            len(interfaces) != 1
            or interfaces[0].get("networkIP") != expected_internal_ip
        ):
            raise ValueError(
                "GCP instance internal IP does not match --expected-internal-ip (one "
                "network interface whose networkIP is the bound address)"
            )
        internal_ip = expected_internal_ip
    return {
        "project_id": expected["project_id"],
        "zone": expected["zone"],
        "instance_name": expected["name"],
        "instance_id": int(expected["id"]),
        "machine_type": expected["machine_type"],
        "confidential_instance_type": confidential["confidentialInstanceType"],
        "external_ips": external_ips,
        "internal_ip": internal_ip,
        "address_kind": "internal" if internal else "external",
        "description": document,
    }


async def _verify_tdx_quote(quote: bytes) -> dict[str, str]:
    descriptor, temporary = tempfile.mkstemp(prefix="chutes-gcp-quote-", suffix=".bin")
    try:
        with os.fdopen(descriptor, "wb") as output:
            output.write(quote)
            output.flush()
            os.fsync(output.fileno())
        return await GPU_EVIDENCE.verify_dcap_quote(Path(temporary))
    finally:
        Path(temporary).unlink(missing_ok=True)


async def _verify_tdx_quote_with_verifier(
    quote: bytes,
) -> tuple[dict[str, str], dict[str, str], str]:
    """Bare metal: the DCAP-authenticated registers, the verifier that decided them
    with the digest of the Intel collateral it used, and that collateral (canonical JSON text,
    kept in the evidence so the verdict can be re-checked offline)."""
    descriptor, temporary = tempfile.mkstemp(prefix="chutes-bm-quote-", suffix=".bin")
    try:
        with os.fdopen(descriptor, "wb") as output:
            output.write(quote)
            output.flush()
            os.fsync(output.fileno())
        values, verifier, collateral = (
            await GPU_EVIDENCE.verify_dcap_quote_with_verifier(Path(temporary))
        )
    finally:
        Path(temporary).unlink(missing_ok=True)
    verifier = _require_verifier(verifier, "tdx")
    if (
        not isinstance(collateral, str)
        or TDX_VERIFY.collateral_json_sha256(collateral)
        != verifier["collateral_sha256"]
    ):
        raise ValueError("the TDX verifier's collateral does not match its digest")
    return values, verifier, collateral


def _require_verifier(verifier: Any, tee_type: str) -> dict[str, str]:
    """The exact verifier block a bare-metal capture records (the producer re-checks it)."""
    tool = TDX_VERIFIER_TOOL if tee_type == "tdx" else SNP_VERIFIER_TOOL
    if (
        not isinstance(verifier, dict)
        or set(verifier) != {"tool", "version", "collateral_sha256"}
        or verifier["tool"] != tool
        or not isinstance(verifier["version"], str)
        or not verifier["version"]
        or not isinstance(verifier["collateral_sha256"], str)
        or not HEX64_LOWER_RE.fullmatch(verifier["collateral_sha256"])
        or len(set(verifier["collateral_sha256"])) == 1
    ):
        raise ValueError(
            f"the {tee_type} verifier did not name itself and its collateral digest"
        )
    return dict(verifier)


def _normalize_platform_files(
    value: Any, *, require_complete: bool
) -> dict[str, dict[str, str]]:
    if not isinstance(value, dict) or not set(value).issubset(PLATFORM_FILE_NAMES):
        raise ValueError("TDX event-log response contains invalid platform files")
    if require_complete and set(value) != PLATFORM_FILE_NAMES:
        raise ValueError(
            "bare-metal TDX event-log response must contain every exact platform file"
        )
    normalized: dict[str, dict[str, str]] = {}
    for name in sorted(value):
        item = value[name]
        if not isinstance(item, dict) or set(item) != {"data", "sha256"}:
            raise ValueError(f"TDX platform file {name} has an invalid envelope")
        raw = _decode_b64(item["data"], f"TDX platform file {name}")
        if item["sha256"] != _sha256(raw):
            raise ValueError(f"TDX platform file {name} sha256 mismatch")
        normalized[name] = {"data": _canonical_b64(raw), "sha256": _sha256(raw)}
    return normalized


async def _capture_tdx(
    args: argparse.Namespace,
    *,
    provider: str,
    nonce: str,
    cert_pem: str,
    spki_sha256: str,
    expected_measurement: dict[str, Any],
    gcp: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    quote_b64 = await ATTEST_VERIFIER._fetch_evidence_b64(
        args.host, args.port, "tdx/quote", nonce, cert_pem, args.timeout
    )
    quote = _decode_b64(quote_b64, "TDX quote")
    parsed = parse_quote(quote)
    verifier = collateral = None
    if provider == "bare-metal":
        verified, verifier, collateral = await _verify_tdx_quote_with_verifier(quote)
    else:
        verified = await _verify_tdx_quote(quote)
    runtime = {key: verified[key] for key in ("RTMR0", "RTMR1", "RTMR2", "RTMR3")}
    _require_public_quote_binding(
        parsed.nonce, parsed.cert_hash, nonce, spki_sha256, "TDX quote"
    )
    if parsed.mrtd != verified["mrtd"] or parsed.rtmrs != {
        key.lower(): value for key, value in runtime.items()
    }:
        raise ValueError("TDX raw quote disagrees with DCAP-authenticated measurements")

    event_envelope = await ATTEST_VERIFIER._fetch_evidence_json(
        args.host, args.port, "tdx/event-log", nonce, cert_pem, args.timeout
    )
    if set(event_envelope) != {"event_log", "sha256", "platform_files"}:
        raise ValueError("TDX event-log response has unknown or missing fields")
    event_log = _decode_b64(event_envelope["event_log"], "TDX CCEL event log")
    if event_envelope["sha256"] != _sha256(event_log):
        raise ValueError("TDX CCEL event-log sha256 mismatch")
    replay = CCEL.event_document(CCEL.parse_event_log(event_log))
    expected_ccel_rtmrs = {
        "RTMR0": runtime["RTMR0"],
        "RTMR1": runtime["RTMR1"],
        "RTMR2": runtime["RTMR2"],
        "RTMR3": ZERO_RTMR,
    }
    if replay["replayed_rtmrs"] != expected_ccel_rtmrs:
        raise ValueError(
            "TDX CCEL boot replay does not exactly match the verified quote"
        )
    replay_bytes = PROVENANCE.canonical_bytes(replay)

    measurement = expected_measurement
    values = measurement["values"]
    gcp_observed = None
    runtime_log = None
    if provider == "gcp":
        if gcp is None:
            raise ValueError("GCP TDX capture requires the signed row's prediction")
        runtime_log = await _fetch_runtime_event_log(args, nonce, cert_pem)
        gcp_observed, runtime_log = _check_gcp_tdx(
            args,
            replay,
            verified,
            runtime,
            values,
            gcp["prediction"],
            gcp["row"],
            runtime_log=runtime_log,
            spki_sha256=spki_sha256,
        )
    elif values["mrtd"] != verified["mrtd"] or values["runtime_rtmrs"] != runtime:
        raise ValueError("live TDX quote does not close over signed provenance")

    raw = {
        "quote": _canonical_b64(quote),
        "quote_sha256": _sha256(quote),
        "ccel_event_log": _canonical_b64(event_log),
        "ccel_sha256": _sha256(event_log),
        "ccel_replay": replay,
        "ccel_replay_sha256": _sha256(replay_bytes),
        "platform_files": _normalize_platform_files(
            event_envelope["platform_files"], require_complete=provider == "bare-metal"
        ),
    }
    if gcp_observed is not None:
        raw["gcp_observed"] = gcp_observed
    if runtime_log is not None:
        raw["runtime_event_log"] = runtime_log
    if collateral is not None:
        raw["collateral"] = collateral
    # The shared TDX policy refused any advisory before this point (gpu-evidence.py), so the
    # recorded list is always the empty one the renderer requires.
    security = {
        "debug": False,
        "rc": args.rc,
        "tcb_status": "UpToDate",
        "advisory_ids": [],
    }
    verification = {
        "checks": [
            "intel_signature",
            "not_debug",
            "quote_consistency",
            "nonce_freshness",
            "channel_binding",
            "ccel_replay",
            *(["prediction_events", "rtmr0_template"] if gcp_observed else []),
        ],
        "revocation_status": {"intel_tcb": "UpToDate"},
        "gcp_instance_identity": None,
    }
    if verifier is not None:
        verification["verifier"] = verifier
    return measurement, security, {"raw": raw, "verification": verification}


def _compare_events(
    register: str, observed: list[tuple[int, str]], predicted: Any
) -> None:
    """The observed (type, digest) list of one register equals the prediction's, event by event;
    the first difference is named."""
    if not isinstance(predicted, list) or any(
        not isinstance(item, dict)
        or not isinstance(item.get("type"), int)
        or not isinstance(item.get("digest"), str)
        for item in predicted
    ):
        raise ValueError(f"the prediction carries no event list for {register}")
    expected = [(item["type"], item["digest"].upper()) for item in predicted]
    for index, (seen, wanted) in enumerate(zip(observed, expected)):
        if seen != wanted:
            raise ValueError(
                f"{register} event {index} differs from the prediction: observed type "
                f"{seen[0]:#x} digest {seen[1][:16]}..., predicted type {wanted[0]:#x} "
                f"digest {wanted[1][:16]}... ({predicted[index].get('what', '')})"
            )
    if len(observed) != len(expected):
        raise ValueError(
            f"{register} carries {len(observed)} events, the prediction {len(expected)}"
        )


async def _fetch_runtime_event_log(
    args: argparse.Namespace, nonce: str, cert_pem: str
) -> dict[str, Any] | None:
    """The runtime event log the guest serves, on the quote's pinned TLS channel; None when it
    answers 404 (an image without runtime events, or an agent that has not started its log). Any
    other failure refuses the capture. A missing log only selects the exact RTMR3 compare, which a
    runtime register extended by any event never passes."""
    try:
        return await ATTEST_VERIFIER._fetch_evidence_json(
            args.host, args.port, RUNTIME_EVENTS_LOG_PATH, nonce, cert_pem, args.timeout
        )
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == httpx.codes.NOT_FOUND:
            return None
        raise


def _require_runtime_events_replay(
    document: dict[str, Any], *, boot_rtmr3: str, quoted_rtmr3: str, spki_sha256: str
) -> dict[str, Any]:
    """The log replays over the row's boot RTMR3 to the quoted RTMR3 (a prefix of it: it was read
    after the quote) and keeps the protocol's rules: it starts with ``agent-ready``, holds no
    operator guest login and its last ``agent-ready`` names the quote's TLS key. Returns the log
    of that prefix, the events the quote covers; later events are not kept."""
    runtime_events = _runtime_events()
    baseline = boot_rtmr3.lower()
    try:
        events, _state = runtime_events.verified_prefix(
            document,
            register="rtmr3",
            baseline=baseline,
            quoted=quoted_rtmr3.lower(),
            agent_spki_sha256=spki_sha256,
        )
    except runtime_events.RuntimeEventsRefused as refused:
        raise ValueError(
            "live TDX RTMR3 does not close over signed provenance: the runtime event log "
            f"refuses ({refused.code}: {refused.detail})"
        ) from None
    return runtime_events.build_document(
        "rtmr3", baseline, [(event.label, event.raw, event.digest) for event in events]
    )


def _check_gcp_tdx(
    args: argparse.Namespace,
    replay: dict[str, Any],
    verified: dict[str, str],
    runtime: dict[str, str],
    values: dict[str, Any],
    prediction: dict[str, Any],
    prediction_row: dict[str, Any],
    *,
    runtime_log: dict[str, Any] | None,
    spki_sha256: str,
) -> tuple[dict[str, str], dict[str, Any] | None]:
    """The GCP TDX cross-check; returns ``gcp_observed`` and the runtime event log to keep.
    ``runtime_log`` is the log the image serves (None when it serves none)."""
    # The image-dependent registers equal the signed row (MRTD and RTMR0 are firmware values:
    # observed below, admitted by the renderer's signed-index check). The row's RTMR3 is the boot
    # value: without a log the quoted RTMR3 is exactly it, with one the log replays from it. A
    # quote taken before the agent's first event is the boot value itself; no log is kept for it.
    for name in ("RTMR1", "RTMR2"):
        if runtime[name] != values["runtime_rtmrs"][name]:
            raise ValueError(f"live TDX {name} does not close over signed provenance")
    boot_rtmr3 = values["runtime_rtmrs"]["RTMR3"]
    kept_log = None
    if runtime_log is None or runtime["RTMR3"] == boot_rtmr3:
        if runtime["RTMR3"] != boot_rtmr3:
            raise ValueError("live TDX RTMR3 does not close over signed provenance")
    else:
        kept_log = _require_runtime_events_replay(
            runtime_log,
            boot_rtmr3=boot_rtmr3,
            quoted_rtmr3=runtime["RTMR3"],
            spki_sha256=spki_sha256,
        )
    if args.expected_runtime_rtmr3_file is not None:
        # The offline build artifact is the boot value.
        _require_regular(args.expected_runtime_rtmr3_file, "expected RTMR3 file")
        expected_rtmr3 = (
            args.expected_runtime_rtmr3_file.read_text(encoding="ascii").strip().upper()
        )
        if not HEX96_RE.fullmatch(expected_rtmr3) or boot_rtmr3 != expected_rtmr3:
            raise ValueError("runtime RTMR3 does not match the offline build artifact")
    events = [
        event for event in replay["events"] if event["event_type"] != CCEL.EV_NO_ACTION
    ]
    for mr_index, register in TDX_PREDICTED_REGISTERS.items():
        _compare_events(
            register,
            [
                (event["event_type"], str(event["sha384"]).upper())
                for event in events
                if event["mr_index"] == mr_index
            ],
            prediction["events"].get(register),
        )
    # The second RTMR0 event (after the TD HOB) is the CCEL's configuration volume, authenticated by
    # the replay above; the row's template evaluated with it must be the quoted RTMR0.
    rtmr0_events = [event for event in events if event["mr_index"] == 1]
    if (
        len(rtmr0_events) < 2
        or rtmr0_events[1]["event_type"] != EV_EFI_PLATFORM_FIRMWARE_BLOB2
        or not isinstance(rtmr0_events[1]["sha384"], str)
    ):
        raise ValueError(
            "the CCEL carries no configuration-volume event after the TD HOB in RTMR0"
        )
    cfv_sha384 = rtmr0_events[1]["sha384"].lower()
    template = values.get("gcp_rtmr0_template") or prediction_row.get("rtmr0_template")
    if not isinstance(template, dict):
        raise ValueError("neither the row nor the prediction carries an RTMR0 template")
    # A host serving an ACPI variant's tables matches one of the row's signed alternatives.
    templates = [template, *values.get("gcp_rtmr0_alternatives", ())]
    if all(
        GCP_MODEL.evaluate_rtmr0_template(candidate, cfv_sha384) != runtime["RTMR0"]
        for candidate in templates
    ):
        raise ValueError(
            "live TDX RTMR0 is not the "
            + ("row's" if "gcp_rtmr0_template" in values else "prediction row's")
            + " template"
            + (" nor one of its ACPI variants'" if len(templates) > 1 else "")
            + " evaluated with the CCEL's configuration-volume digest"
        )
    return {
        "mrtd": verified["mrtd"],
        "rtmr0": runtime["RTMR0"],
        "cfv_sha384": cfv_sha384,
    }, kept_log


def _parse_vtpm_body(body: Any) -> tuple[dict[str, Any], dict[int, bytes]]:
    """The public /vtpm/quote body: exactly its six keys, with its vTPM event log (a null log, which
    the guest could not read, is refused)."""
    if not isinstance(body, dict) or set(body) != VTPM_QUOTE_KEYS:
        raise ValueError("GCP vTPM quote response has unknown or missing fields")
    if body["event_log"] is None or body["event_log_sha256"] is None:
        raise ValueError(
            "GCP vTPM quote carries no event log (the guest could not read it)"
        )
    event_log = _decode_b64(body["event_log"], "GCP vTPM event log")
    if body["event_log_sha256"] != _sha256(event_log):
        raise ValueError("GCP vTPM event-log sha256 mismatch")
    if not isinstance(body["pcrs"], dict) or not body["pcrs"]:
        raise ValueError("GCP vTPM quote has no PCR values")
    pcrs: dict[int, bytes] = {}
    for raw_index, raw_digest in body["pcrs"].items():
        if not isinstance(raw_index, str) or not raw_index.isdigit():
            raise ValueError("GCP vTPM PCR indices must be decimal strings")
        index = int(raw_index)
        if index in pcrs or not isinstance(raw_digest, str):
            raise ValueError("GCP vTPM PCR map contains a duplicate or invalid value")
        try:
            digest = bytes.fromhex(raw_digest)
        except ValueError as exc:
            raise ValueError("GCP vTPM PCR value is not hex") from exc
        if len(digest) != 32:
            raise ValueError("GCP vTPM PCR values must be SHA256 digests")
        pcrs[index] = digest
    missing = [index for index in GCP_SNP_VTPM_PCR_SET if int(index) not in pcrs]
    if missing:
        raise ValueError(
            "GCP vTPM quote must include PCR4, PCR7, PCR8 and PCR9; missing PCR "
            + ", ".join(missing)
        )
    normalized = {
        "ak_cert": _canonical_b64(_decode_b64(body["ak_cert"], "GCP AK cert")),
        "quote_msg": _canonical_b64(
            _decode_b64(body["quote_msg"], "GCP vTPM quote message")
        ),
        "quote_sig": _canonical_b64(
            _decode_b64(body["quote_sig"], "GCP vTPM quote signature")
        ),
        "pcrs": {str(index): pcrs[index].hex().upper() for index in sorted(pcrs)},
        "event_log": _canonical_b64(event_log),
        "event_log_sha256": _sha256(event_log),
    }
    return normalized, pcrs


async def _capture_snp(
    args: argparse.Namespace,
    *,
    provider: str,
    nonce: str,
    cert_pem: str,
    spki_sha256: str,
    expected_measurement: dict[str, Any],
    gcp_instance: dict[str, Any] | None,
    gcp: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    if args.processor_model not in {"Genoa", "Milan", "Siena", "Turin"}:
        raise ValueError(
            "SNP capture requires --processor-model Genoa, Milan, Siena, or Turin"
        )
    if args.snp_policy is None or args.min_tcb is None or args.expected_vmpl is None:
        raise ValueError("SNP capture requires policy, min-TCB, and expected VMPL")
    min_tcb = _model_min_tcb(args.processor_model, args.min_tcb)
    try:
        policy = int(args.snp_policy, 0)
    except ValueError as exc:
        raise ValueError(
            "--snp-policy must be an integer or 0x-prefixed integer"
        ) from exc
    if policy < 0 or policy & (1 << 19):
        raise ValueError("SNP policy is invalid or enables DEBUG")
    if args.expected_vmpl not in range(4):
        raise ValueError("--expected-vmpl must be in 0..3")

    report_b64 = await ATTEST_VERIFIER._fetch_evidence_b64(
        args.host, args.port, "snp/report", nonce, cert_pem, args.timeout
    )
    report = _decode_b64(report_b64, "SNP report")
    parsed = parse_snp_report(report)
    chain_b64 = await ATTEST_VERIFIER._fetch_evidence_b64(
        args.host, args.port, "snp/cert-chain", nonce, cert_pem, args.timeout
    )
    cert_chain = _decode_b64(
        chain_b64,
        "SNP certificate chain",
        allow_empty=provider == "bare-metal",
    )
    # A model the report's signed CPUID does not name is never tried (no KDS request built from the
    # report in that model's layout), as in chutes-attest's verifier.
    if not ATTEST_VERIFIER.snp_report_names_model(parsed, args.processor_model):
        raise ValueError(
            "SNP report CPUID does not name the pinned processor model "
            f"{args.processor_model!r}"
        )
    snp_result = await verify_snp_report(
        parsed,
        model=args.processor_model,
        timeout=args.timeout,
        cert_chain=cert_chain or None,
        crl_outage_grace_seconds=0,
    )
    if not snp_result.valid:
        raise ValueError(
            f"SNP hardware verification failed: {'; '.join(snp_result.errors)}"
        )
    if any(value != "good" for value in snp_result.revocation_status.values()):
        raise ValueError("SNP capture requires fresh good revocation status")
    verifier = collateral = None
    if provider == "bare-metal":
        collateral = getattr(snp_result, "collateral", None)
        if not isinstance(collateral, dict) or SNP_VERIFY.snp_collateral_sha256_of(
            collateral
        ) != getattr(snp_result, "collateral_sha256", None):
            raise ValueError("the SNP verifier kept no collateral matching its digest")
        verifier = _require_verifier(
            {
                "tool": SNP_VERIFIER_TOOL,
                "version": CHUTES_ATTEST_VERSION,
                "collateral_sha256": getattr(snp_result, "collateral_sha256", None),
            },
            "sev-snp",
        )
    if (
        parsed.debug_enabled
        or parsed.policy != policy
        or parsed.vmpl != args.expected_vmpl
    ):
        raise ValueError("SNP report does not match the exact non-debug policy/VMPL")
    # REPORTED_TCB in the pinned model's layout (Turin: fmc in byte 0, snp in byte 3).
    reported_tcb = tcb_parts(parsed.reported_tcb, args.processor_model)
    if any(reported_tcb[key] < minimum for key, minimum in min_tcb.items()):
        raise ValueError("SNP report TCB is below the required minimum")
    _require_public_quote_binding(
        parsed.nonce, parsed.cert_hash, nonce, spki_sha256, "SNP report"
    )
    expected_id_key = args.id_key_digest.upper() if args.id_key_digest else None
    if expected_id_key is not None and (
        not HEX96_RE.fullmatch(expected_id_key)
        or parsed.id_key_digest != expected_id_key
    ):
        raise ValueError("SNP report id_key_digest does not match the expected value")

    vtpm_body = None
    vtpm_sha256 = None
    vtpm_identity = None
    flags: dict[str, bool] | None = None
    gcp_observed = None
    revocation_status = dict(snp_result.revocation_status)
    checks = [
        "amd_signature",
        "amd_revocation",
        "not_debug",
        "policy",
        "min_tcb",
        "vmpl",
        "nonce_freshness",
        "channel_binding",
    ]
    if provider == "gcp":
        parsed_flags = args.vtpm_security_flag or []
        flags = dict(parsed_flags)
        if len(parsed_flags) != 4 or set(flags) != {"2", "3", "4", "5"}:
            raise ValueError(
                "GCP SNP capture requires each vTPM security flag tag 2, 3, 4, and 5"
            )
        raw_vtpm = await ATTEST_VERIFIER._fetch_evidence_json(
            args.host, args.port, "vtpm/quote", nonce, cert_pem, args.timeout
        )
        vtpm_body, pcrs = _parse_vtpm_body(raw_vtpm)
        # The quote's log is cross-checked with the guest's /vtpm/event-log route.
        log_envelope = await ATTEST_VERIFIER._fetch_evidence_json(
            args.host, args.port, "vtpm/event-log", nonce, cert_pem, args.timeout
        )
        if not isinstance(log_envelope, dict) or set(log_envelope) != {
            "event_log",
            "sha256",
        }:
            raise ValueError(
                "GCP vTPM event-log response has unknown or missing fields"
            )
        served_log = _decode_b64(log_envelope["event_log"], "GCP vTPM event log")
        if (
            _canonical_b64(served_log) != vtpm_body["event_log"]
            or log_envelope["sha256"] != vtpm_body["event_log_sha256"]
        ):
            raise ValueError("the /vtpm/event-log log differs from the quoted log")
        if gcp_instance is None:
            raise ValueError(
                "GCP SNP capture requires an authenticated instance receipt"
            )
        vtpm_result = await verify_vtpm_quote(
            _decode_b64(vtpm_body["ak_cert"], "GCP AK cert"),
            _decode_b64(vtpm_body["quote_msg"], "GCP vTPM quote message"),
            _decode_b64(vtpm_body["quote_sig"], "GCP vTPM quote signature"),
            pcrs,
            # The quoter qualifies sha256(tagged public-quote slot || SPKI hash), the same
            # value the attestation service's vtpm_qualifying_data derives.
            hashlib.sha256(
                bytes.fromhex(_public_quote_slot(nonce)) + bytes.fromhex(spki_sha256)
            ).digest(),
            expected_security_flags={int(tag): value for tag, value in flags.items()},
            expected_zone=gcp_instance["zone"],
            expected_project_id=gcp_instance["project_id"],
            expected_instance_id=gcp_instance["instance_id"],
            expected_instance_name=gcp_instance["instance_name"],
        )
        if not vtpm_result.is_valid:
            raise ValueError(
                f"GCP vTPM verification failed: {'; '.join(vtpm_result.errors)}"
            )
        vtpm_identity = vtpm_result.instance_identity
        for key, value in vtpm_result.revocation_status.items():
            if value not in {"good", "revocation_not_advertised"}:
                raise ValueError("GCP vTPM capture has unacceptable revocation status")
            revocation_status[f"google_{key}"] = value
        vtpm_sha256 = _sha256(PROVENANCE.canonical_bytes(vtpm_body))
        checks.extend(
            ["google_ak_chain", "google_ak_revocation", "vtpm_quote", "gcp_identity"]
        )
        if gcp is None:
            raise ValueError("GCP SNP capture requires the signed row's prediction")
        gcp_observed = _check_gcp_snp(
            vtpm_body,
            pcrs,
            parsed.measurement,
            expected_measurement["values"],
            flags,
            gcp["prediction"],
        )
        checks.extend(["vtpm_log_replay", "prediction_events", "pcr0_rule"])
    elif args.vtpm_security_flag:
        raise ValueError("--vtpm-security-flag is GCP-only")

    measurement = expected_measurement
    if provider != "gcp" and measurement["values"]["measurement"] != parsed.measurement:
        raise ValueError("live SNP report does not close over signed provenance")

    security = {
        "debug": False,
        "rc": args.rc,
        "processor_model": args.processor_model,
        "policy": policy,
        "min_tcb": min_tcb,
        "expected_vmpl": args.expected_vmpl,
        "id_key_digest": expected_id_key,
        "vtpm_security_flags": flags,
    }
    raw = {
        "report": _canonical_b64(report),
        "report_sha256": _sha256(report),
        "cert_chain": _canonical_b64(cert_chain) if cert_chain else None,
        "cert_chain_sha256": _sha256(cert_chain) if cert_chain else None,
        "vtpm_quote": vtpm_body,
        "vtpm_quote_sha256": vtpm_sha256,
    }
    if gcp_observed is not None:
        raw["gcp_observed"] = gcp_observed
    if collateral is not None:
        raw["collateral"] = collateral
    verification = {
        "checks": checks,
        "revocation_status": revocation_status,
        "gcp_instance_identity": vtpm_identity,
    }
    if verifier is not None:
        verification["verifier"] = verifier
    return measurement, security, {"raw": raw, "verification": verification}


def _scrtm_svn(event: Any) -> int:
    """The firmware SVN GCE's S-CRTM version event states ("GCE Virtual Firmware v<svn>")."""
    match = None
    if event.event_type == EV_S_CRTM_VERSION:
        try:
            match = re.fullmatch(
                r"GCE Virtual Firmware v([0-9]{1,10})\x00",
                event.data.decode("utf-16-le"),
            )
        except UnicodeDecodeError:
            match = None
    if match is None or int(match.group(1)) > 0xFFFFFFFF:
        raise ValueError("PCR0's first event is not GCE's S-CRTM version statement")
    return int(match.group(1))


def _check_gcp_snp(
    vtpm_body: dict[str, Any],
    pcrs: dict[int, bytes],
    measurement: str,
    values: dict[str, Any],
    flags: dict[str, bool],
    prediction: dict[str, Any],
) -> dict[str, Any]:
    """The GCP SEV-SNP cross-check; returns ``gcp_observed``."""
    missing = [index for index in SNP_QUOTED_PCRS if index not in pcrs]
    if missing:
        raise ValueError(
            "GCP vTPM quote must carry PCR0-9 for the log replay; missing PCR "
            + ", ".join(str(index) for index in missing)
        )
    events = CCEL.parse_event_log(_decode_b64(vtpm_body["event_log"], "GCP vTPM log"))
    replayed = CCEL.replay_sha256_pcrs(events)
    for index in SNP_QUOTED_PCRS:
        if replayed.get(str(index), "0" * 64) != pcrs[index].hex().upper():
            raise ValueError(
                f"the vTPM event log does not replay to the quoted PCR{index}"
            )
    measured = [event for event in events if event.event_type != CCEL.EV_NO_ACTION]

    def listed(pcr: int) -> list[tuple[int, str]]:
        return [
            (event.event_type, event.digests[CCEL.TPM_ALG_SHA256].hex().upper())
            for event in measured
            if event.mr_index == pcr
        ]

    for pcr, register in SNP_PREDICTED_REGISTERS.items():
        _compare_events(register, listed(pcr), prediction["events"].get(register))
    # PCR0 by derivation (gce-pcr0-v1): exactly the rule's three extending events at the SVN the
    # S-CRTM version event states (the Spec ID event and the SP800-155 records extend nothing).
    pcr0_events = [event for event in measured if event.mr_index == 0]
    if not pcr0_events:
        raise ValueError("the vTPM event log extends nothing into PCR0")
    svn = _scrtm_svn(pcr0_events[0])
    rule = [
        (event.event_type, event.digest("sha256").hex().upper())
        for event in GCP_MODEL.gce_pcr0_events(svn, "sev-snp")
    ]
    if listed(0) != rule:
        raise ValueError(
            f"PCR0's extending events are not the gce-pcr0-v1 rule's three at SVN {svn}"
        )
    if pcrs[0].hex().upper() != GCP_MODEL.gce_pcr0(svn, "sev-snp"):
        raise ValueError(f"the quoted PCR0 is not gce_pcr0({svn}, sev-snp)")
    # The image-dependent values equal the signed row (the MEASUREMENT is a firmware value).
    quoted = {key: pcrs[int(key)].hex().upper() for key in GCP_SNP_VTPM_PCR_SET}
    if values["vtpm_pcrs"] != quoted:
        raise ValueError(
            "live GCP vTPM PCR4/PCR7/PCR8/PCR9 do not close over signed provenance"
        )
    if values["vtpm_security_flags"] != flags:
        raise ValueError(
            "the GCE AK security flags do not close over signed provenance"
        )
    return {"measurement": measurement, "pcr0": pcrs[0].hex().upper(), "scrtm_svn": svn}


def _derive_gcp_measurement_name(
    args: argparse.Namespace, topology: str | None = None
) -> str:
    prefix = "storage" if args.role == "storage" else "cpu"
    if args.tee_type == "tdx":
        # The instance's disk topology (pd1: one data disk attached at create).
        return f"{prefix}-gcp-tdx-{args.version}-{args.vcpus}vcpu" + (
            f"-{topology}" if topology else ""
        )
    processor = (args.processor_model or "").lower()
    return f"{prefix}-gcp-snp-{processor}-{args.version}-{args.vcpus}vcpu"


def _load_baremetal_provenance(
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any]]:
    required = (args.provenance, args.provenance_signature, args.public_key)
    if any(path is None for path in required):
        raise ValueError(
            "bare-metal capture requires signed --provenance, --provenance-signature, and --public-key"
        )
    _verify_signature(
        args.provenance,
        args.provenance_signature,
        args.public_key,
        cosign_binary=args.cosign_binary,
    )
    provenance = PROVENANCE.load_cpu_provenance(args.provenance)
    if (
        provenance["provider"] != "bare-metal"
        or provenance["tee_type"] != args.tee_type
    ):
        raise ValueError(
            "signed provenance does not match bare-metal capture provider/TEE"
        )
    if args.measurement_name is None:
        raise ValueError("bare-metal capture requires --measurement-name")
    rows = [
        row
        for row in provenance["measurements"]
        if row["name"] == args.measurement_name
    ]
    if len(rows) != 1:
        raise ValueError(
            "measurement name is absent or duplicated in signed provenance"
        )
    return provenance, rows[0]


def _take_signed_snp_platform_policy(
    args: argparse.Namespace, row: dict[str, Any]
) -> None:
    """A GCP SEV-SNP row's signed ``snp_platform_policy`` sets the capture's processor model, guest
    policy, VMPL and TCB floor, so the live report is checked against the signed values. An operator
    flag may repeat a signed value but never differ; a row without the block keeps the flags."""
    signed = row["values"].get(PROVENANCE.GCP_SNP_PLATFORM_POLICY_KEY)
    if signed is None:
        return
    if args.snp_policy is not None:
        try:
            given_policy = int(args.snp_policy, 0)
        except ValueError as exc:
            raise ValueError(
                "--snp-policy must be an integer or 0x-prefixed integer"
            ) from exc
    else:
        given_policy = None
    for flag, given, value in (
        ("--processor-model", args.processor_model, signed["processor_model"]),
        ("--snp-policy", given_policy, signed["policy"]),
        ("--expected-vmpl", args.expected_vmpl, signed["expected_vmpl"]),
        ("--min-tcb", args.min_tcb, signed["min_tcb"]),
    ):
        if given is not None and given != value:
            raise ValueError(
                f"{flag} contradicts the signed provenance row's snp_platform_policy"
            )
    args.processor_model = signed["processor_model"]
    args.snp_policy = hex(signed["policy"])
    args.expected_vmpl = signed["expected_vmpl"]
    args.min_tcb = dict(signed["min_tcb"])


def _load_gcp_provenance(
    args: argparse.Namespace, gcp_instance: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """A GCP capture cross-checks one row of signed provenance and the build-time
    prediction that provenance names by digest; it never defines a value."""
    required = (
        args.provenance,
        args.provenance_signature,
        args.public_key,
        getattr(args, "prediction", None),
    )
    if any(path is None for path in required):
        raise ValueError(
            "GCP capture requires signed --provenance, --provenance-signature, --public-key "
            "and the build's --prediction (a capture never defines a GCP value)"
        )
    _verify_signature(
        args.provenance,
        args.provenance_signature,
        args.public_key,
        cosign_binary=args.cosign_binary,
    )
    provenance = PROVENANCE.load_cpu_provenance(args.provenance)
    if provenance["provider"] != "gcp" or provenance["tee_type"] != args.tee_type:
        raise ValueError("signed provenance does not match GCP capture provider/TEE")
    if provenance["build_flags"]["debug_build"]:
        raise ValueError("release capture refuses debug image provenance")
    for flag, given, signed in (
        ("--role", args.role, provenance["role"]),
        ("--version", args.version, provenance["version"]),
        ("--image-sha256", args.image_sha256, provenance["image"]["sha256"]),
    ):
        if given is not None and given != signed:
            raise ValueError(f"{flag} contradicts the signed provenance")
    args.role = provenance["role"]
    args.version = provenance["version"]
    args.image_sha256 = provenance["image"]["sha256"]
    # A TDX row is selected by vCPU class and the disk topology of the instance's own disk set.
    topology = (
        PROVENANCE.gcp_tdx_instance_topology(gcp_instance["description"])
        if args.tee_type == "tdx"
        else None
    )
    if args.measurement_name is None:
        if (
            not isinstance(args.vcpus, int)
            or isinstance(args.vcpus, bool)
            or args.vcpus <= 0
        ):
            raise ValueError(
                "GCP capture requires a positive --vcpus or --measurement-name"
            )
        args.measurement_name = _derive_gcp_measurement_name(args, topology)
    rows = [
        row
        for row in provenance["measurements"]
        if row["name"] == args.measurement_name
    ]
    if len(rows) != 1:
        raise ValueError(
            "measurement name is absent or duplicated in signed provenance"
        )
    row = rows[0]
    if args.vcpus is not None and args.vcpus != row["vcpus"]:
        raise ValueError("--vcpus contradicts the signed provenance row")
    if args.tee_type == "tdx" and PROVENANCE.gcp_tdx_topology(row["name"]) != topology:
        raise ValueError(
            "the instance's disk topology is not the signed row's "
            f"({topology or 'boot disk alone'}; row {row['name']})"
        )
    args.vcpus = row["vcpus"]
    if args.tee_type == "sev-snp":
        _take_signed_snp_platform_policy(args, row)
    _require_regular(args.prediction, "GCP prediction")
    payload = args.prediction.read_bytes()
    if _sha256(payload) != provenance["gcp_prediction_sha256"]:
        raise ValueError(
            "the prediction is not the one the signed provenance names (gcp_prediction_sha256)"
        )
    try:
        prediction = json.loads(
            payload.decode("ascii"), object_pairs_hook=PROVENANCE._reject_duplicate_keys
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("the prediction is not strict JSON") from exc
    if (
        not isinstance(prediction, dict)
        or prediction.get("schema") != GCP_PREDICTION_SCHEMA
        or prediction.get("tee_type") != args.tee_type
        or not isinstance(prediction.get("events"), dict)
        or not isinstance(prediction.get("rows"), list)
    ):
        raise ValueError(
            f"the prediction is not a {args.tee_type} {GCP_PREDICTION_SCHEMA} document"
        )
    predicted = [
        item
        for item in prediction["rows"]
        if isinstance(item, dict)
        and item.get("vcpus") == row["vcpus"]
        and item.get("topology") == topology
    ]
    if len(predicted) != 1:
        raise ValueError(
            "the prediction carries no row for the signed row's vCPU class and disk topology"
        )
    if args.tee_type == "tdx" and gcp_instance["machine_type"] != predicted[0].get(
        "machine_type"
    ):
        raise ValueError(
            "the instance's machine type is not the prediction row's profile (its RTMR0 template)"
        )
    return provenance, row, prediction, predicted[0]


async def capture(args: argparse.Namespace, *, provider: str) -> dict[str, Any]:
    if provider not in {"gcp", "bare-metal"}:
        raise ValueError("capture provider must be gcp or bare-metal")
    if args.port not in range(1, 65536) or args.timeout <= 0:
        raise ValueError("capture port/timeout is invalid")
    _require_private_key(args.signing_key)
    gcp_instance = _load_gcp_instance(args, provider)

    gcp = None
    if provider == "bare-metal":
        if getattr(args, "prediction", None) is not None:
            raise ValueError("--prediction is GCP-only")
        provenance, expected_measurement = _load_baremetal_provenance(args)
        args.role = provenance["role"]
        args.version = provenance["version"]
        args.vcpus = expected_measurement["vcpus"]
        args.image_sha256 = provenance["image"]["sha256"]
        if provenance["build_flags"]["debug_build"]:
            raise ValueError("release capture refuses debug image provenance")
    else:
        assert gcp_instance is not None
        _provenance, expected_measurement, prediction, prediction_row = (
            _load_gcp_provenance(args, gcp_instance)
        )
        gcp = {"prediction": prediction, "row": prediction_row}

    nonce = os.urandom(32).hex()
    cert_der = ATTEST_VERIFIER._fetch_leaf_cert_der(args.host, args.port, args.timeout)
    cert = x509.load_der_x509_certificate(cert_der)
    cert_pem = cert.public_bytes(serialization.Encoding.PEM).decode("ascii")
    spki_sha256 = _spki_sha256(cert_der)
    if args.tee_type == "tdx":
        measurement, security, captured = await _capture_tdx(
            args,
            provider=provider,
            nonce=nonce,
            cert_pem=cert_pem,
            spki_sha256=spki_sha256,
            expected_measurement=expected_measurement,
            gcp=gcp,
        )
    else:
        measurement, security, captured = await _capture_snp(
            args,
            provider=provider,
            nonce=nonce,
            cert_pem=cert_pem,
            spki_sha256=spki_sha256,
            expected_measurement=expected_measurement,
            gcp_instance=gcp_instance,
            gcp=gcp,
        )

    capture_block = {
        "captured_at": datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z"),
        "nonce": nonce,
        "tls_leaf_certificate_pem": cert_pem,
        "tls_spki_sha256": spki_sha256,
        "raw": captured["raw"],
    }
    verification = captured["verification"]
    verification["gcp_instance"] = gcp_instance
    evidence = {
        "schema_version": 1,
        "kind": "chutes.tee-capture-evidence",
        "provider": provider,
        "tee_type": args.tee_type,
        "role": args.role,
        "version": args.version,
        "image_sha256": args.image_sha256,
        "measurement": measurement,
        "security": security,
        "capture": capture_block,
        "verification": verification,
    }
    measurements_document = {"measurements": [measurement]}
    _write_atomic(
        args.measurements_output, PROVENANCE.canonical_bytes(measurements_document)
    )
    _write_atomic(args.evidence_output, PROVENANCE.canonical_bytes(evidence))
    PROVENANCE.sign_provenance(
        args.evidence_output,
        args.signature_output,
        args.signing_key,
        cosign_binary=args.cosign_binary,
    )
    return evidence


def build_parser(*, provider: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, default=8443)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--tee-type", required=True, choices=("tdx", "sev-snp"))
    parser.add_argument("--role", choices=("chute", "storage"))
    parser.add_argument("--version")
    parser.add_argument("--vcpus", type=int)
    parser.add_argument("--image-sha256")
    parser.add_argument("--measurement-name")
    parser.add_argument("--rc", required=True, type=parse_bool)
    parser.add_argument("--expected-runtime-rtmr3-file", type=Path)
    parser.add_argument("--processor-model")
    parser.add_argument("--snp-policy")
    parser.add_argument("--min-tcb", type=parse_min_tcb)
    parser.add_argument("--expected-vmpl", type=int)
    parser.add_argument("--id-key-digest")
    parser.add_argument(
        "--vtpm-security-flag", action="append", type=parse_security_flag
    )
    parser.add_argument("--instance-description", type=Path)
    parser.add_argument("--expected-project-id")
    parser.add_argument("--expected-zone")
    parser.add_argument("--expected-instance-name")
    parser.add_argument("--expected-instance-id", type=int)
    parser.add_argument("--expected-machine-type")
    parser.add_argument("--expected-external-ip")
    parser.add_argument(
        "--expected-internal-ip",
        help=(
            "GCP only, instead of --expected-external-ip: the instance has no external address "
            "and --host is its one networkIP (captured from a host on its VPC network)"
        ),
    )
    parser.add_argument(
        "--allow-secure-boot-off",
        action="store_true",
        help=(
            "GCP SEV-SNP only: capture an instance whose signed description has Secure Boot "
            "off (PCR7 pins it and the rendered pin description records it)"
        ),
    )
    parser.add_argument("--provenance", type=Path)
    parser.add_argument("--provenance-signature", type=Path)
    parser.add_argument("--public-key", type=Path)
    parser.add_argument(
        "--prediction",
        type=Path,
        help="GCP only: the build's prediction, whose sha256 the signed provenance names",
    )
    parser.add_argument("--measurements-output", required=True, type=Path)
    parser.add_argument("--evidence-output", required=True, type=Path)
    parser.add_argument("--signature-output", required=True, type=Path)
    parser.add_argument("--signing-key", required=True, type=Path)
    parser.add_argument("--cosign-binary", default="cosign")
    parser.set_defaults(capture_provider=provider)
    return parser


def main(argv: list[str], *, provider: str = "gcp") -> int:
    parser = build_parser(provider=provider)
    args = parser.parse_args(argv[1:])
    try:
        asyncio.run(capture(args, provider=provider))
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(args.measurements_output)
    print(args.evidence_output)
    print(args.signature_output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv, provider="gcp"))
