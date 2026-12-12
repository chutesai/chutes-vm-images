#!/usr/bin/env python3
"""Verify signed provenance and capture evidence, then merge their pins into the Chutes validator's
TEE measurement document (``--input``, written to ``--output``).

No unsigned measurement or policy field is accepted. Every image row needs at least three
hardware-authenticated, detached-signed samples with distinct TLS identities that close exactly over
the signed provenance before any YAML is written. For GCP, a sample's image-dependent values must
equal its row and its firmware values (``capture.raw.gcp_observed``) are admitted through the signed
firmware index the build's prediction names (``--prediction``, ``--gce-firmware-index``); pins carry
the provenance's reference literals and its group-level GCP firmware policy and RTMR0 templates. A GCP
TDX sample that keeps the image's runtime event log (``capture.raw.runtime_event_log``,
chutes-runtime-events/v1) closes when that log replays from the row's boot RTMR3 to exactly the
quoted RTMR3; one without a log closes only when the quoted RTMR3 is the boot value.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import copy
import hashlib
import importlib.util
import json
import os
import re

# Invoked without a shell and with each value in a distinct argv field.
import subprocess  # nosec B404
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from types import ModuleType
from typing import Any

import yaml  # type: ignore[import-untyped]
from cryptography import x509
from cryptography.hazmat.primitives import serialization
from yaml.constructor import ConstructorError

REPO_ROOT = Path(__file__).resolve().parents[2]
CHUTES_ATTEST_SRC = REPO_ROOT / "src" / "chutes-attest"
if str(CHUTES_ATTEST_SRC) not in sys.path:
    sys.path.insert(0, str(CHUTES_ATTEST_SRC))
# The guest's shared sources: chutes-runtime-events/v1's protocol module (_runtime_events).
COMMON_SOURCE = REPO_ROOT / "src" / "chutes-guest-common"

from chutes_attest.quote import parse_quote  # noqa: E402
from chutes_attest.report_data_tags import report_data_nonce  # noqa: E402
from chutes_attest.snp_policy import tcb_components, tcb_parts  # noqa: E402
from chutes_attest.snp_quote import parse_snp_report  # noqa: E402
from chutes_attest.snp_verify import snp_collateral_sha256_of  # noqa: E402
from chutes_attest.tdx_verify import collateral_json_sha256  # noqa: E402

HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
# The top-level keys of the Chutes validator's measurement document.
DOCUMENT_REQUIRED_KEYS = frozenset({"measurements", "revoked_measurements"})
DOCUMENT_OPTIONAL_KEYS = frozenset({"platform_baselines"})
HEX96_RE = re.compile(r"^[0-9A-F]{96}$")
EVIDENCE_KIND = "chutes.tee-capture-evidence"


def _load_script(filename: str) -> ModuleType:
    path = Path(__file__).with_name(filename)
    spec = importlib.util.spec_from_file_location(
        f"_render_{filename.replace('-', '_')}", path
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load render helper {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


PROVENANCE = _load_script("guest-image-provenance.py")
CCEL = _load_script("tdx-ccel.py")
GCP_MODEL = _load_script("gcp_prediction.py")


def _runtime_events() -> ModuleType:
    """chutes-runtime-events/v1's protocol module: this tree's guest-common copy, the bytes the
    image carries, never another installed copy. Imported only for a sample that keeps a runtime
    event log, so evidence without one needs no guest sources."""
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


GCP_PREDICTION_SCHEMA = "chutes.gcp-measurement-prediction.v1"
GCE_FIRMWARE_INDEX_SCHEMA = "chutes.gce-firmware-index.v1"
GCP_RECEIPT_KEYS = frozenset(
    {
        "project_id",
        "zone",
        "instance_name",
        "instance_id",
        "machine_type",
        "confidential_instance_type",
        "external_ips",
        "internal_ip",
        "address_kind",
        "description",
    }
)
GCP_TDX_OBSERVED_KEYS = frozenset({"mrtd", "rtmr0", "cfv_sha384"})
GCP_SNP_OBSERVED_KEYS = frozenset({"measurement", "pcr0", "scrtm_svn"})
GCP_TDX_CHECKS = ("prediction_events", "rtmr0_template")
GCP_SNP_CHECKS = ("vtpm_log_replay", "prediction_events", "pcr0_rule")
VTPM_QUOTE_KEYS = frozenset(
    {"ak_cert", "quote_msg", "quote_sig", "pcrs", "event_log", "event_log_sha256"}
)
EV_EFI_PLATFORM_FIRMWARE_BLOB2 = 0x8000000A
EV_S_CRTM_VERSION = 0x00000008
HEX96_LOWER_RE = re.compile(r"^[0-9a-f]{96}$")


class _UniqueKeySafeLoader(yaml.SafeLoader):
    """Reject duplicate YAML keys before PyYAML can overwrite them."""


def _construct_unique_mapping(loader, node, deep=False):
    loader.flatten_mapping(node)
    mapping = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        try:
            duplicate = key in mapping
        except TypeError as exc:
            raise ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                "found an unhashable mapping key",
                key_node.start_mark,
            ) from exc
        if duplicate:
            raise ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                f"found duplicate YAML key {key!r}",
                key_node.start_mark,
            )
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueKeySafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)


def _require_regular(path: Path, what: str) -> None:
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"{what} must be a regular non-symlink file: {path}")


def verify_signature(
    payload: Path,
    signature: Path,
    public_key: Path,
    *,
    cosign_binary: str,
    what: str,
) -> None:
    for path, label in (
        (payload, what),
        (signature, f"{what} signature"),
        (public_key, f"trusted {what} public key"),
    ):
        _require_regular(path, label)
    # No shell; every operator-provided value remains a distinct argv field.
    process = subprocess.run(  # nosec B603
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
        raise ValueError(f"cosign rejected {what}: {detail[-1000:]}")


def _require_exact(value: Any, keys: set[str], path: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != keys:
        actual = set(value) if isinstance(value, dict) else set()
        raise ValueError(
            f"{path} must contain exactly {sorted(keys)} "
            f"(missing={sorted(keys - actual)}, unknown={sorted(actual - keys)})"
        )
    return value


def _decode_b64(value: Any, path: str, *, allow_empty: bool = False) -> bytes:
    if not isinstance(value, str):
        raise ValueError(f"{path} must be a base64 string")
    try:
        decoded = base64.b64decode(value, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ValueError(f"{path} is not canonical base64") from exc
    if base64.b64encode(decoded).decode("ascii") != value:
        raise ValueError(f"{path} is not canonical base64")
    if not decoded and not allow_empty:
        raise ValueError(f"{path} must not be empty")
    return decoded


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _resource_tail(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{path} must be a non-empty resource URL")
    return value.rstrip("/").rsplit("/", 1)[-1]


def _validate_gcp_instance_receipt(
    value: Any, *, tee_type: str, path: str
) -> dict[str, Any]:
    receipt = _require_exact(value, set(GCP_RECEIPT_KEYS), path)
    for field in ("project_id", "zone", "instance_name", "machine_type"):
        if not isinstance(receipt[field], str) or not receipt[field]:
            raise ValueError(f"{path}.{field} is invalid")
    # External: exactly one external IP and no internal_ip; internal: no external IP and the internal_ip.
    kind = receipt["address_kind"]
    if kind not in {"external", "internal"}:
        raise ValueError(f"{path}.address_kind must be external or internal")
    external_form = kind == "external"
    if (
        not isinstance(receipt["instance_id"], int)
        or isinstance(receipt["instance_id"], bool)
        or receipt["instance_id"] <= 0
        or not isinstance(receipt["external_ips"], list)
        or (
            external_form
            and (
                len(receipt["external_ips"]) != 1
                or not isinstance(receipt["external_ips"][0], str)
                or not receipt["external_ips"][0]
            )
        )
    ):
        raise ValueError(f"{path} instance id/external IP is invalid")
    if external_form and receipt["internal_ip"] is not None:
        raise ValueError(f"{path}: an external-form receipt carries no internal_ip")
    if not external_form and (
        receipt["external_ips"] != []
        or not isinstance(receipt["internal_ip"], str)
        or not receipt["internal_ip"]
    ):
        raise ValueError(
            f"{path}: an internal-form receipt carries no external IP and one internal_ip"
        )
    expected_confidential_type = "TDX" if tee_type == "tdx" else "SEV_SNP"
    if receipt["confidential_instance_type"] != expected_confidential_type:
        raise ValueError(
            f"{path} confidential instance type contradicts the evidence TEE"
        )

    description = receipt["description"]
    if not isinstance(description, dict):
        raise ValueError(f"{path}.description must be an object")
    self_link = description.get("selfLink")
    confidential = description.get("confidentialInstanceConfig")
    scheduling = description.get("scheduling")
    if (
        description.get("name") != receipt["instance_name"]
        or str(description.get("id")) != str(receipt["instance_id"])
        or _resource_tail(description.get("zone"), f"{path}.description.zone")
        != receipt["zone"]
        or _resource_tail(
            description.get("machineType"), f"{path}.description.machineType"
        )
        != receipt["machine_type"]
        or not isinstance(self_link, str)
        or f"/projects/{receipt['project_id']}/" not in self_link
        or description.get("status") != "RUNNING"
        or not isinstance(confidential, dict)
        or confidential.get("confidentialInstanceType") != expected_confidential_type
        or not isinstance(scheduling, dict)
        or scheduling.get("onHostMaintenance") != "TERMINATE"
    ):
        raise ValueError(f"{path}.description contradicts the normalized GCP receipt")
    interfaces = description.get("networkInterfaces")
    if not isinstance(interfaces, list):
        raise ValueError(f"{path}.description.networkInterfaces is invalid")
    external_ips = sorted(
        access["natIP"]
        for interface in interfaces
        if isinstance(interface, dict)
        for access in interface.get("accessConfigs", [])
        if isinstance(access, dict) and isinstance(access.get("natIP"), str)
    )
    if external_ips != receipt["external_ips"]:
        raise ValueError(f"{path}.description external IPs contradict the receipt")
    if not external_form:
        if any(
            not isinstance(interface, dict)
            or any(
                not isinstance(access, dict) or access.get("externalIpv6") is not None
                for access in interface.get("ipv6AccessConfigs", []) or []
            )
            for interface in interfaces
        ):
            raise ValueError(
                f"{path}.description has an external IPv6 address: never an internal-form receipt"
            )
        if (
            len(interfaces) != 1
            or not isinstance(interfaces[0], dict)
            or interfaces[0].get("networkIP") != receipt["internal_ip"]
        ):
            raise ValueError(
                f"{path}.internal_ip is not the description's single networkIP"
            )
    return receipt


# The verifier a bare-metal capture names (gcp-capture-measurements.py), per TEE type.
CAPTURE_VERIFIER_TOOLS = {"tdx": "dcap-qvl", "sev-snp": "chutes-attest.snp_verify"}


def validate_capture_verifier(
    value: Any, *, tee_type: str, path: str
) -> dict[str, str]:
    """A bare-metal capture's ``verification.verifier``: the TEE type's verifier tool, its
    version and the digest of the collateral it used (never a placeholder)."""
    verifier = _require_exact(value, {"tool", "version", "collateral_sha256"}, path)
    collateral = verifier["collateral_sha256"]
    if (
        verifier["tool"] != CAPTURE_VERIFIER_TOOLS.get(tee_type)
        or not isinstance(verifier["version"], str)
        or not verifier["version"]
        or not isinstance(collateral, str)
        or not HEX64_RE.fullmatch(collateral)
        or len(set(collateral)) == 1
    ):
        raise ValueError(
            f"{path} is not the {tee_type} verifier with its collateral digest"
        )
    return verifier


def validate_tdx_collateral(value: Any, path: str) -> str:
    """A bare-metal TDX capture's kept Intel collateral: canonical JSON text (sorted, compact)."""
    if not isinstance(value, str):
        raise ValueError(f"{path} must be the collateral's canonical JSON text")
    try:
        document = json.loads(value)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path} is not JSON") from exc
    canonical = json.dumps(
        document, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )
    if not isinstance(document, dict) or canonical != value:
        raise ValueError(f"{path} is not canonical collateral JSON")
    return value


def validate_snp_collateral(value: Any, path: str) -> dict[str, str]:
    """A bare-metal SEV-SNP capture's kept collateral: base64 DER of the ARK, ASK, VCEK and the
    AMD CRL its revocation check read."""
    collateral = _require_exact(value, {"ark", "ask", "crl", "vcek"}, path)
    for name in ("ark", "ask", "crl", "vcek"):
        _decode_b64(collateral[name], f"{path}.{name}")
    return collateral


def collateral_digest(tee_type: str, collateral: Any) -> str:
    """``verifier.collateral_sha256`` recomputed from the kept collateral: TDX, the SHA-256 of
    the canonical collateral JSON text plus a newline; SEV-SNP, the SHA-256 of the canonical
    JSON (plus a newline) of each kept DER's SHA-256."""
    if tee_type == "tdx":
        return collateral_json_sha256(collateral)
    return snp_collateral_sha256_of(collateral)


def _validate_verification_receipt(
    value: Any,
    *,
    provider: str,
    tee_type: str,
    security: dict[str, Any],
    path: str,
) -> None:
    keys = {
        "checks",
        "revocation_status",
        "gcp_instance_identity",
        "gcp_instance",
    }
    # A bare-metal capture may name its verifier (qualification-bundle.py requires it; rendering
    # does not read it). GCP evidence never carries one.
    if provider == "bare-metal" and isinstance(value, dict) and "verifier" in value:
        keys.add("verifier")
    verification = _require_exact(value, keys, path)
    if "verifier" in verification:
        validate_capture_verifier(
            verification["verifier"], tee_type=tee_type, path=f"{path}.verifier"
        )
    base_checks = (
        [
            "intel_signature",
            "not_debug",
            "quote_consistency",
            "nonce_freshness",
            "channel_binding",
            "ccel_replay",
        ]
        if tee_type == "tdx"
        else [
            "amd_signature",
            "amd_revocation",
            "not_debug",
            "policy",
            "min_tcb",
            "vmpl",
            "nonce_freshness",
            "channel_binding",
        ]
    )
    if provider == "gcp" and tee_type == "sev-snp":
        base_checks.extend(
            ["google_ak_chain", "google_ak_revocation", "vtpm_quote", "gcp_identity"]
        )
    if provider == "gcp":
        base_checks.extend(GCP_TDX_CHECKS if tee_type == "tdx" else GCP_SNP_CHECKS)
    if verification["checks"] != base_checks:
        raise ValueError(f"{path}.checks is not the complete ordered verification set")

    statuses = verification["revocation_status"]
    if tee_type == "tdx":
        expected_statuses = {"intel_tcb": "UpToDate"}
        if statuses != expected_statuses:
            raise ValueError(
                f"{path}.revocation_status has an unacceptable Intel TCB state"
            )
    else:
        expected_status_keys = {"amd_vcek"}
        if provider == "gcp":
            expected_status_keys |= {
                "google_gce_ak",
                "google_ek_ak_ca_intermediate",
            }
        if (
            not isinstance(statuses, dict)
            or set(statuses) != expected_status_keys
            or statuses.get("amd_vcek") != "good"
            or any(
                statuses[key] not in {"good", "revocation_not_advertised"}
                for key in expected_status_keys - {"amd_vcek"}
            )
        ):
            raise ValueError(f"{path}.revocation_status is incomplete or unacceptable")

    if provider == "gcp":
        instance = _validate_gcp_instance_receipt(
            verification["gcp_instance"], tee_type=tee_type, path=f"{path}.gcp_instance"
        )
        identity = verification["gcp_instance_identity"]
        if tee_type == "tdx":
            if identity is not None:
                raise ValueError(f"{path}.gcp_instance_identity is SNP-only")
        else:
            identity = _require_exact(
                identity,
                {
                    "zone",
                    "project_number",
                    "project_id",
                    "instance_id",
                    "instance_name",
                    "security_version",
                    "is_production",
                    "security_flags",
                },
                f"{path}.gcp_instance_identity",
            )
            expected_flags = security["vtpm_security_flags"]
            if (
                identity["zone"] != instance["zone"]
                or identity["project_id"] != instance["project_id"]
                or identity["instance_id"] != instance["instance_id"]
                or identity["instance_name"] != instance["instance_name"]
                or not isinstance(identity["project_number"], int)
                or isinstance(identity["project_number"], bool)
                or identity["project_number"] <= 0
                or identity["security_version"] != 0
                or identity["is_production"] is not True
                or identity["security_flags"] != expected_flags
            ):
                raise ValueError(
                    f"{path}.gcp_instance_identity contradicts the signed GCP receipt/policy"
                )
    elif (
        verification["gcp_instance"] is not None
        or verification["gcp_instance_identity"] is not None
    ):
        raise ValueError(f"{path}: bare-metal evidence contains GCP identity")


def _validate_measurement(
    measurement: Any, *, tee_type: str, provider: str, path: str
) -> dict[str, Any]:
    if not isinstance(measurement, dict):
        raise ValueError(f"{path} must be an object")
    direct = set(measurement) == {
        "name",
        "profile_id",
        "vcpus",
        "memory_mib",
        "values",
    }
    if not direct and set(measurement) != {"name", "vcpus", "values"}:
        raise ValueError(f"{path} has an invalid measurement identity")
    if direct and (provider != "bare-metal" or tee_type != "tdx"):
        raise ValueError(f"{path} direct launch profiles require bare-metal TDX")
    name = measurement["name"]
    vcpus = measurement["vcpus"]
    if (
        not isinstance(name, str)
        or not name
        or not isinstance(vcpus, int)
        or isinstance(vcpus, bool)
        or vcpus <= 0
    ):
        raise ValueError(f"{path} name/vcpus are invalid")
    if direct:
        memory_mib = measurement["memory_mib"]
        profile_id = measurement["profile_id"]
        if (
            not isinstance(memory_mib, int)
            or isinstance(memory_mib, bool)
            or memory_mib <= 0
            or memory_mib % 1024
            or profile_id != f"{vcpus}vcpu-{memory_mib // 1024}g"
        ):
            raise ValueError(f"{path} direct profile identity is invalid")
    values = PROVENANCE._normalize_values(
        measurement["values"],
        tee_type=tee_type,
        provider=provider,
        path=f"{path}.values",
    )
    normalized = {key: value for key, value in measurement.items() if key != "values"}
    normalized["values"] = values
    if normalized != measurement:
        raise ValueError(f"{path} is not canonically normalized")
    return measurement


def _validate_security(
    value: Any, *, tee_type: str, provider: str, path: str
) -> dict[str, Any]:
    if tee_type == "tdx":
        security = _require_exact(
            value, {"debug", "rc", "tcb_status", "advisory_ids"}, path
        )
        if (
            security["debug"] is not False
            or not isinstance(security["rc"], bool)
            or security["tcb_status"] != "UpToDate"
            or security["advisory_ids"] != []
        ):
            raise ValueError(f"{path} is not a hardened TDX security policy")
        return security
    security = _require_exact(
        value,
        {
            "debug",
            "rc",
            "processor_model",
            "policy",
            "min_tcb",
            "expected_vmpl",
            "id_key_digest",
            "vtpm_security_flags",
        },
        path,
    )
    if (
        security["debug"] is not False
        or not isinstance(security["rc"], bool)
        or security["processor_model"] not in {"Genoa", "Milan", "Siena", "Turin"}
        or not isinstance(security["policy"], int)
        or isinstance(security["policy"], bool)
        or security["policy"] < 0
        or security["policy"] & (1 << 19)
        or security["expected_vmpl"] not in range(4)
    ):
        raise ValueError(f"{path} is not a hardened SNP security policy")
    min_tcb = security["min_tcb"]
    # Exactly the pinned model's TCB components (Turin adds fmc).
    if (
        not isinstance(min_tcb, dict)
        or set(min_tcb) != set(tcb_components(security["processor_model"]))
        or any(
            not isinstance(level, int)
            or isinstance(level, bool)
            or not 0 <= level <= 255
            for level in min_tcb.values()
        )
    ):
        raise ValueError(f"{path}.min_tcb is invalid")
    id_key = security["id_key_digest"]
    if id_key is not None and (
        not isinstance(id_key, str) or not HEX96_RE.fullmatch(id_key)
    ):
        raise ValueError(f"{path}.id_key_digest is invalid")
    flags = security["vtpm_security_flags"]
    if provider == "gcp":
        if (
            not isinstance(flags, dict)
            or set(flags) != {"2", "3", "4", "5"}
            or any(not isinstance(flag, bool) for flag in flags.values())
        ):
            raise ValueError(f"{path}.vtpm_security_flags is invalid")
    elif flags is not None:
        raise ValueError(f"{path}.vtpm_security_flags is GCP-only")
    return security


def _validate_tls_capture(capture: Any, *, path: str) -> tuple[dict[str, Any], bytes]:
    capture = _require_exact(
        capture,
        {
            "captured_at",
            "nonce",
            "tls_leaf_certificate_pem",
            "tls_spki_sha256",
            "raw",
        },
        path,
    )
    captured_at = capture["captured_at"]
    if not isinstance(captured_at, str) or not captured_at.endswith("Z"):
        raise ValueError(f"{path}.captured_at must be UTC RFC3339")
    try:
        parsed_time = datetime.fromisoformat(captured_at.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{path}.captured_at is invalid") from exc
    if parsed_time.utcoffset() is None or parsed_time.utcoffset().total_seconds() != 0:
        raise ValueError(f"{path}.captured_at must be UTC")
    nonce = capture["nonce"]
    spki_digest = capture["tls_spki_sha256"]
    cert_pem = capture["tls_leaf_certificate_pem"]
    if (
        not isinstance(nonce, str)
        or not HEX64_RE.fullmatch(nonce)
        or not isinstance(spki_digest, str)
        or not HEX64_RE.fullmatch(spki_digest)
        or not isinstance(cert_pem, str)
    ):
        raise ValueError(f"{path} nonce/TLS identity is invalid")
    try:
        cert = x509.load_pem_x509_certificate(cert_pem.encode("ascii"))
    except (ValueError, UnicodeEncodeError) as exc:
        raise ValueError(f"{path}.tls_leaf_certificate_pem is invalid") from exc
    spki = cert.public_key().public_bytes(
        serialization.Encoding.DER,
        serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    if _sha256(spki) != spki_digest:
        raise ValueError(f"{path} TLS SPKI digest does not match the certificate")
    return capture, spki


def _require_tagged_slot(observed_slot: str, nonce: str, path: str) -> None:
    """Evidence must bind sha256(public-quote tag || nonce); evidence whose slot holds the raw
    nonce is refused and must be re-captured from an image that binds the tag."""
    if observed_slot == nonce:
        raise ValueError(
            f"{path} binds the RAW nonce: evidence from an image that does not bind the tag is "
            "refused; re-capture it from an image that binds the tagged public-quote slot"
        )


def _runtime_events_rtmr3(
    document: Any, *, boot_rtmr3: str, quoted_rtmr3: str, spki_sha256: str, path: str
) -> str:
    """The RTMR3 a kept runtime event log replays to over the row's boot RTMR3. The capture keeps
    only the events the quote covers, so the whole log replays to the quoted RTMR3, under the
    protocol's rules (it starts with ``agent-ready``, holds no operator guest login, and its last
    ``agent-ready`` names the sample's TLS key)."""
    runtime_events = _runtime_events()
    baseline = boot_rtmr3.lower()
    try:
        state = runtime_events.verify_log(
            document,
            register="rtmr3",
            baseline=baseline,
            quoted=quoted_rtmr3.lower(),
            agent_spki_sha256=spki_sha256,
        )
    except runtime_events.RuntimeEventsRefused as refused:
        raise ValueError(
            f"{path} does not replay the row's boot RTMR3 to the quoted RTMR3 "
            f"({refused.code}: {refused.detail})"
        ) from None
    return runtime_events.register_value(state.events, "rtmr3", baseline).upper()


def _validate_tdx_raw(
    raw: Any,
    *,
    provider: str,
    measurement: dict[str, Any],
    nonce: str,
    spki_sha256: str,
    path: str,
) -> None:
    keys = {
        "quote",
        "quote_sha256",
        "ccel_event_log",
        "ccel_sha256",
        "ccel_replay",
        "ccel_replay_sha256",
        "platform_files",
    }
    if provider == "bare-metal" and isinstance(raw, dict) and "collateral" in raw:
        keys = keys | {"collateral"}
    # A GCP sample of an image with runtime events keeps the log the image served.
    if provider == "gcp" and isinstance(raw, dict) and "runtime_event_log" in raw:
        keys = keys | {"runtime_event_log"}
    raw = _require_exact(
        raw, keys | ({"gcp_observed"} if provider == "gcp" else set()), path
    )
    if "collateral" in raw:
        validate_tdx_collateral(raw["collateral"], f"{path}.collateral")
    quote = _decode_b64(raw["quote"], f"{path}.quote")
    ccel = _decode_b64(raw["ccel_event_log"], f"{path}.ccel_event_log")
    if raw["quote_sha256"] != _sha256(quote) or raw["ccel_sha256"] != _sha256(ccel):
        raise ValueError(f"{path} raw TDX artifact hash mismatch")
    parsed = parse_quote(quote)
    # A GCP sample's MRTD and RTMR0 close over gcp_observed (admitted later through the signed
    # index); RTMR1-3 over the row.
    values = measurement["values"]
    expected_mrtd = values["mrtd"]
    expected_runtime = dict(values["runtime_rtmrs"])
    expected_boot = dict(values["boot_rtmrs"])
    observed = None
    if provider == "gcp":
        observed = _require_exact(
            raw["gcp_observed"], set(GCP_TDX_OBSERVED_KEYS), f"{path}.gcp_observed"
        )
        if (
            not isinstance(observed["mrtd"], str)
            or not HEX96_RE.fullmatch(observed["mrtd"])
            or not isinstance(observed["rtmr0"], str)
            or not HEX96_RE.fullmatch(observed["rtmr0"])
            or not isinstance(observed["cfv_sha384"], str)
            or not HEX96_LOWER_RE.fullmatch(observed["cfv_sha384"])
        ):
            raise ValueError(f"{path}.gcp_observed is malformed")
        expected_mrtd = observed["mrtd"]
        expected_runtime["RTMR0"] = expected_boot["RTMR0"] = observed["rtmr0"]
    _require_tagged_slot(parsed.nonce, nonce, f"{path}.quote")
    if "runtime_event_log" in raw:
        # The row's RTMR3 is the boot value; the quoted RTMR3 is it extended by the log's events.
        expected_runtime["RTMR3"] = _runtime_events_rtmr3(
            raw["runtime_event_log"],
            boot_rtmr3=expected_runtime["RTMR3"],
            quoted_rtmr3=parsed.rtmr3,
            spki_sha256=spki_sha256,
            path=f"{path}.runtime_event_log",
        )
    if (
        parsed.nonce != report_data_nonce("public-quote", nonce)
        or parsed.cert_hash != spki_sha256
        or parsed.mrtd != expected_mrtd
        or parsed.rtmrs
        != {key.lower(): digest for key, digest in expected_runtime.items()}
    ):
        raise ValueError(f"{path} quote does not close over measurement/nonce/TLS")
    replay = raw["ccel_replay"]
    replay_bytes = PROVENANCE.canonical_bytes(replay)
    if (
        raw["ccel_replay_sha256"] != _sha256(replay_bytes)
        or not isinstance(replay, dict)
        or replay.get("replayed_rtmrs") != expected_boot
    ):
        raise ValueError(f"{path} CCEL replay does not close over boot RTMRs")
    if observed is not None:
        # The configuration-volume event (RTMR0's second event) the capture evaluated the template with.
        rtmr0_events = [
            event
            for event in replay.get("events", [])
            if isinstance(event, dict)
            and event.get("mr_index") == 1
            and event.get("event_type") != CCEL.EV_NO_ACTION
        ]
        if (
            len(rtmr0_events) < 2
            or rtmr0_events[1].get("event_type") != EV_EFI_PLATFORM_FIRMWARE_BLOB2
            or str(rtmr0_events[1].get("sha384")).lower() != observed["cfv_sha384"]
        ):
            raise ValueError(
                f"{path}.gcp_observed.cfv_sha384 is not the CCEL replay's configuration-volume event"
            )
    platform = raw["platform_files"]
    expected_platform = {
        "table_loader",
        "acpi_rsdp",
        "acpi_tables",
        "smbios_tables",
        "dmi_tables",
    }
    if not isinstance(platform, dict) or not set(platform).issubset(expected_platform):
        raise ValueError(f"{path}.platform_files contains unknown entries")
    if provider == "bare-metal" and set(platform) != expected_platform:
        raise ValueError(f"{path}.platform_files is incomplete for bare-metal TDX")
    for name, item in platform.items():
        item = _require_exact(item, {"data", "sha256"}, f"{path}.{name}")
        content = _decode_b64(item["data"], f"{path}.{name}.data")
        if item["sha256"] != _sha256(content):
            raise ValueError(f"{path}.{name} hash mismatch")


def _validate_snp_raw(
    raw: Any,
    *,
    provider: str,
    measurement: dict[str, Any],
    security: dict[str, Any],
    nonce: str,
    spki_sha256: str,
    path: str,
) -> None:
    keys = {
        "report",
        "report_sha256",
        "cert_chain",
        "cert_chain_sha256",
        "vtpm_quote",
        "vtpm_quote_sha256",
    }
    if provider == "bare-metal" and isinstance(raw, dict) and "collateral" in raw:
        keys = keys | {"collateral"}
    raw = _require_exact(
        raw, keys | ({"gcp_observed"} if provider == "gcp" else set()), path
    )
    if "collateral" in raw:
        validate_snp_collateral(raw["collateral"], f"{path}.collateral")
    report = _decode_b64(raw["report"], f"{path}.report")
    if raw["report_sha256"] != _sha256(report):
        raise ValueError(f"{path}.report hash mismatch")
    parsed = parse_snp_report(report)
    # A GCP sample's MEASUREMENT (a firmware value) closes over gcp_observed.
    expected_measurement = measurement["values"]["measurement"]
    observed = None
    if provider == "gcp":
        observed = _require_exact(
            raw["gcp_observed"], set(GCP_SNP_OBSERVED_KEYS), f"{path}.gcp_observed"
        )
        if (
            not isinstance(observed["measurement"], str)
            or not HEX96_RE.fullmatch(observed["measurement"])
            or not isinstance(observed["pcr0"], str)
            or not re.fullmatch(r"[0-9A-F]{64}", observed["pcr0"])
            or not isinstance(observed["scrtm_svn"], int)
            or isinstance(observed["scrtm_svn"], bool)
            or not 0 <= observed["scrtm_svn"] <= 0xFFFFFFFF
        ):
            raise ValueError(f"{path}.gcp_observed is malformed")
        expected_measurement = observed["measurement"]
    _require_tagged_slot(parsed.nonce, nonce, f"{path}.report")
    # REPORTED_TCB in the pinned model's layout (Turin: fmc in byte 0, snp in byte 3); a model
    # without a layout never closes over the floor.
    reported_tcb = tcb_parts(parsed.reported_tcb, security["processor_model"]) or {}
    if (
        parsed.nonce != report_data_nonce("public-quote", nonce)
        or parsed.cert_hash != spki_sha256
        or parsed.measurement != expected_measurement
        or parsed.policy != security["policy"]
        or parsed.vmpl != security["expected_vmpl"]
        or any(
            reported_tcb.get(key, -1) < minimum
            for key, minimum in security["min_tcb"].items()
        )
    ):
        raise ValueError(
            f"{path} SNP report does not close over measurement/security/TLS"
        )
    chain = raw["cert_chain"]
    chain_hash = raw["cert_chain_sha256"]
    if chain is None:
        if chain_hash is not None or provider == "gcp":
            raise ValueError(f"{path} SNP certificate-chain envelope is invalid")
    else:
        chain_bytes = _decode_b64(chain, f"{path}.cert_chain")
        if chain_hash != _sha256(chain_bytes):
            raise ValueError(f"{path}.cert_chain hash mismatch")
    vtpm = raw["vtpm_quote"]
    vtpm_hash = raw["vtpm_quote_sha256"]
    if provider == "gcp":
        vtpm = _require_exact(vtpm, set(VTPM_QUOTE_KEYS), f"{path}.vtpm_quote")
        if vtpm_hash != _sha256(PROVENANCE.canonical_bytes(vtpm)):
            raise ValueError(f"{path}.vtpm_quote hash mismatch")
        # The pinned PCRs (GCP_SNP_VTPM_PCR_SET) must equal the sample measurement; the other quoted
        # PCRs are not compared with the row, but the log below must replay to all of them.
        if not isinstance(vtpm["pcrs"], dict):
            raise ValueError(f"{path}.vtpm_quote PCR map is invalid")
        missing = [
            index
            for index in PROVENANCE.GCP_SNP_VTPM_PCR_SET
            if index not in vtpm["pcrs"]
        ]
        if missing:
            raise ValueError(f"{path}.vtpm_quote omits pinned PCR {', '.join(missing)}")
        for field in ("ak_cert", "quote_msg", "quote_sig"):
            _decode_b64(vtpm[field], f"{path}.vtpm_quote.{field}")
        expected_pcrs = measurement["values"]["vtpm_pcrs"]
        quoted = {key: vtpm["pcrs"][key] for key in PROVENANCE.GCP_SNP_VTPM_PCR_SET}
        if quoted != expected_pcrs:
            raise ValueError(f"{path}.vtpm_quote PCRs do not match the measurement")
        assert observed is not None
        _validate_vtpm_log(vtpm, observed, f"{path}.vtpm_quote")
    elif vtpm is not None or vtpm_hash is not None:
        raise ValueError(f"{path}.vtpm_quote is GCP-only")


def _scrtm_svn(event: Any) -> int | None:
    """The SVN GCE's S-CRTM version event states, or None for any other event."""
    if event.event_type != EV_S_CRTM_VERSION:
        return None
    try:
        match = re.fullmatch(
            r"GCE Virtual Firmware v([0-9]{1,10})\x00", event.data.decode("utf-16-le")
        )
    except UnicodeDecodeError:
        return None
    return int(match.group(1)) if match else None


def _validate_vtpm_log(
    vtpm: dict[str, Any], observed: dict[str, Any], path: str
) -> None:
    """A non-null log whose digest matches, whose SHA-256 replay equals every
    quoted PCR0-9 and whose S-CRTM version event names gcp_observed's SVN; the quoted PCR0 is
    gcp_observed's."""
    if vtpm["event_log"] is None or vtpm["event_log_sha256"] is None:
        raise ValueError(f"{path} carries no event log")
    log = _decode_b64(vtpm["event_log"], f"{path}.event_log")
    if vtpm["event_log_sha256"] != _sha256(log):
        raise ValueError(f"{path}.event_log hash mismatch")
    try:
        events = CCEL.parse_event_log(log)
        replayed = CCEL.replay_sha256_pcrs(events)
    except (ValueError, KeyError) as exc:
        raise ValueError(f"{path}.event_log does not parse: {exc}") from exc
    for index in range(10):
        quoted = vtpm["pcrs"].get(str(index))
        if quoted is None or replayed.get(str(index), "0" * 64) != quoted:
            raise ValueError(
                f"{path}.event_log does not replay to the quoted PCR{index}"
            )
    pcr0_events = [
        event
        for event in events
        if event.mr_index == 0 and event.event_type != CCEL.EV_NO_ACTION
    ]
    if not pcr0_events or _scrtm_svn(pcr0_events[0]) != observed["scrtm_svn"]:
        raise ValueError(
            f"{path}.event_log's S-CRTM version is not gcp_observed.scrtm_svn"
        )
    if vtpm["pcrs"]["0"] != observed["pcr0"]:
        raise ValueError(f"{path}: the quoted PCR0 is not gcp_observed.pcr0")


def load_evidence(path: Path) -> dict[str, Any]:
    payload = path.read_bytes()
    try:
        document = json.loads(
            payload.decode("ascii"),
            object_pairs_hook=PROVENANCE._reject_duplicate_keys,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{path}: invalid capture-evidence JSON") from exc
    if payload != PROVENANCE.canonical_bytes(document):
        raise ValueError(f"{path}: capture evidence is not canonical JSON")
    root = _require_exact(
        document,
        {
            "schema_version",
            "kind",
            "provider",
            "tee_type",
            "role",
            "version",
            "image_sha256",
            "measurement",
            "security",
            "capture",
            "verification",
        },
        str(path),
    )
    if root["schema_version"] != 1 or root["kind"] != EVIDENCE_KIND:
        raise ValueError(f"{path}: unsupported capture-evidence schema")
    if root["provider"] not in {"gcp", "bare-metal"}:
        raise ValueError(f"{path}: invalid capture provider")
    if root["tee_type"] not in {"tdx", "sev-snp"}:
        raise ValueError(f"{path}: invalid capture TEE")
    if root["role"] not in {"chute", "storage"}:
        raise ValueError(f"{path}: invalid capture role")
    PROVENANCE.validate_version(root["version"])
    if not isinstance(root["image_sha256"], str) or not HEX64_RE.fullmatch(
        root["image_sha256"]
    ):
        raise ValueError(f"{path}: invalid image_sha256")
    measurement = _validate_measurement(
        root["measurement"],
        tee_type=root["tee_type"],
        provider=root["provider"],
        path=f"{path}:measurement",
    )
    security = _validate_security(
        root["security"],
        tee_type=root["tee_type"],
        provider=root["provider"],
        path=f"{path}:security",
    )
    capture, _spki = _validate_tls_capture(root["capture"], path=f"{path}:capture")
    if root["tee_type"] == "tdx":
        _validate_tdx_raw(
            capture["raw"],
            provider=root["provider"],
            measurement=measurement,
            nonce=capture["nonce"],
            spki_sha256=capture["tls_spki_sha256"],
            path=f"{path}:capture.raw",
        )
    else:
        _validate_snp_raw(
            capture["raw"],
            provider=root["provider"],
            measurement=measurement,
            security=security,
            nonce=capture["nonce"],
            spki_sha256=capture["tls_spki_sha256"],
            path=f"{path}:capture.raw",
        )
    _validate_verification_receipt(
        root["verification"],
        provider=root["provider"],
        tee_type=root["tee_type"],
        security=security,
        path=f"{path}:verification",
    )
    if "collateral" in capture["raw"]:
        verifier = root["verification"].get("verifier")
        if verifier is None or verifier["collateral_sha256"] != collateral_digest(
            root["tee_type"], capture["raw"]["collateral"]
        ):
            raise ValueError(
                f"{path}: the kept collateral is not the verifier's (collateral_sha256)"
            )
    return root


def _measurement_version(
    provenance: dict[str, Any], measurement: dict[str, Any]
) -> str:
    role_component = "storage-" if provenance["role"] == "storage" else ""
    if provenance["tee_type"] == "tdx":
        if "profile_id" in measurement:
            # The Chutes validator expands a direct-TDX image version into the exact
            # role/profile-specific runtime version, so a suffix here would apply twice.
            return provenance["version"]
        suffix = f"{measurement['vcpus']}vcpu"
        # A GCP TDX pd1 row (one data disk attached at create) keeps its topology in
        # the pin's version as in its name.
        topology = (
            PROVENANCE.gcp_tdx_topology(measurement["name"])
            if provenance["provider"] == "gcp"
            else None
        )
        if topology:
            suffix = f"{suffix}-{topology}"
        return f"{provenance['version']}-{role_component}tdx-{suffix}"
    return f"{provenance['version']}-{role_component}snp-{measurement['vcpus']}vcpu"


def _description(provenance: dict[str, Any], measurement: dict[str, Any]) -> str:
    workload = (
        "ChuteFS storage-TD" if provenance["role"] == "storage" else "CPU-TEE chute"
    )
    provider = (
        "GCP Model-A" if provenance["provider"] == "gcp" else "Model-B bare-metal"
    )
    disks = (
        " with one data disk attached at create (pd1)"
        if _is_gcp_tdx(provenance)
        and PROVENANCE.gcp_tdx_topology(measurement["name"]) == "pd1"
        else ""
    )
    return (
        f"{provenance['version']} {workload} {provenance['tee_type']} dm-verity image; "
        f"{provider}, {measurement['vcpus']} vCPU{disks}."
    )


def _is_gcp_tdx(provenance: dict[str, Any]) -> bool:
    return provenance["provider"] == "gcp" and provenance["tee_type"] == "tdx"


def _gcp_placements(samples: list[dict[str, Any]]) -> list[str]:
    """Sampled placements from each sample's signed GCP instance receipt, each with the build
    the signed index admitted it on."""
    return sorted(
        {
            f"{instance['zone']}/{instance['machine_type']}#{instance['instance_id']}"
            + (
                f" on build {sample['admitted_build'][:16]}"
                if sample.get("admitted_build")
                else ""
            )
            for sample, instance in (
                (sample, sample["verification"]["gcp_instance"]) for sample in samples
            )
        }
    )


def _gcp_secure_boot_state(name: str, samples: list[dict[str, Any]]) -> str:
    """The Secure Boot state ("on"/"off") of a GCP SEV-SNP pin's samples, read from each
    sample's signed instance description; samples of one pin must agree (PCR7 pins it).
    """
    states = set()
    for sample in samples:
        description = sample["verification"]["gcp_instance"]["description"]
        shielded = description.get("shieldedInstanceConfig")
        enabled = (
            isinstance(shielded, dict) and shielded.get("enableSecureBoot") is True
        )
        states.add("on" if enabled else "off")
    if len(states) != 1:
        raise ValueError(
            f"GCP SEV-SNP samples of {name!r} disagree on the Secure Boot state"
        )
    return states.pop()


def _canonical_json_bytes(document: Any) -> bytes:
    """The canonical form of the GCP prediction and the firmware index (no trailing newline)."""
    return json.dumps(
        document, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("ascii")


def load_gcp_inputs(
    provenance: dict[str, Any], prediction_path: Path | None, index_path: Path | None
) -> dict[str, Any] | None:
    """The build's prediction (its sha256 the signed provenance's ``gcp_prediction_sha256``) and the
    firmware index it was computed over (its sha256 the prediction's ``firmware_index_sha256``)."""
    if provenance["provider"] != "gcp":
        if prediction_path is not None or index_path is not None:
            raise ValueError("--prediction and --gce-firmware-index are GCP-only")
        return None
    if prediction_path is None or index_path is None:
        raise ValueError(
            "GCP provenance renders only with --prediction and --gce-firmware-index"
        )
    _require_regular(prediction_path, "GCP prediction")
    _require_regular(index_path, "GCE firmware index")
    payload = prediction_path.read_bytes()
    if _sha256(payload) != provenance["gcp_prediction_sha256"]:
        raise ValueError(
            "--prediction is not the prediction the signed provenance names "
            "(gcp_prediction_sha256)"
        )
    try:
        prediction = json.loads(
            payload.decode("ascii"), object_pairs_hook=PROVENANCE._reject_duplicate_keys
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("--prediction is not strict JSON") from exc
    if (
        not isinstance(prediction, dict)
        or prediction.get("schema") != GCP_PREDICTION_SCHEMA
        or prediction.get("tee_type") != provenance["tee_type"]
        or not isinstance(prediction.get("inputs"), dict)
    ):
        raise ValueError(
            f"--prediction is not a {provenance['tee_type']} {GCP_PREDICTION_SCHEMA} document"
        )
    index_bytes = index_path.read_bytes()
    if _sha256(index_bytes) != prediction["inputs"].get("firmware_index_sha256"):
        raise ValueError(
            "--gce-firmware-index is not the index the prediction was computed over "
            "(firmware_index_sha256)"
        )
    try:
        index = json.loads(
            index_bytes.decode("ascii"),
            object_pairs_hook=PROVENANCE._reject_duplicate_keys,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("--gce-firmware-index is not strict JSON") from exc
    if (
        not isinstance(index, dict)
        or index.get("schema") != GCE_FIRMWARE_INDEX_SCHEMA
        or not isinstance(index.get("builds"), list)
        or _canonical_json_bytes(index) != index_bytes
    ):
        raise ValueError(
            f"--gce-firmware-index is not a canonical {GCE_FIRMWARE_INDEX_SCHEMA} document"
        )
    return {"prediction": prediction, "index": index}


def _admit_gcp_sample(
    provenance: dict[str, Any],
    row: dict[str, Any],
    sample: dict[str, Any],
    gcp: dict[str, Any],
) -> str:
    """The sample's firmware values through the signed index;
    returns the admitting build's ``uefi_sha384``. An ``exact`` row admits only its reference
    build; only builds in the prediction's index render."""
    observed = sample["capture"]["raw"]["gcp_observed"]
    values = row["values"]
    firmware = values["gcp_firmware"]
    builds = [build for build in gcp["index"]["builds"] if isinstance(build, dict)]
    if firmware["acceptance"] == "exact":
        reference = provenance["gcp_firmware_reference"]["uefi_sha384"]
        builds = [build for build in builds if build.get("uefi_sha384") == reference]
    name = row["name"]
    if provenance["tee_type"] == "tdx":
        for build in builds:
            entry = build.get("tdx")
            if (
                not isinstance(entry, dict)
                or not isinstance(entry.get("svn"), int)
                or entry["svn"] < firmware["min_svn"]
                or observed["mrtd"].lower() not in (entry.get("mrtds") or [])
                or build.get("cfv_sha384") != observed["cfv_sha384"]
            ):
                continue
            if firmware["acceptance"] == "exact":
                admitted = observed["rtmr0"] == values["runtime_rtmrs"]["RTMR0"]
            else:
                admitted = any(
                    GCP_MODEL.evaluate_rtmr0_template(template, build["cfv_sha384"])
                    == observed["rtmr0"]
                    for template in (
                        values["gcp_rtmr0_template"],
                        *values.get("gcp_rtmr0_alternatives", ()),
                    )
                )
            if admitted:
                return build["uefi_sha384"]
        raise ValueError(
            f"GCP TDX sample of {name!r} is on no build of the prediction's firmware index "
            "(its MRTD, configuration volume and RTMR0"
            + (
                " must be the exact row's reference build's)"
                if firmware["acceptance"] == "exact"
                else ")"
            )
        )
    candidates = []
    for build in builds:
        entry = build.get("snp")
        if (
            not isinstance(entry, dict)
            or not isinstance(entry.get("svn"), int)
            or entry["svn"] < firmware["min_svn"]
            or str((entry.get("measurements") or {}).get(str(row["vcpus"]), "")).upper()
            != observed["measurement"]
        ):
            continue
        candidates.append(build)
    if not candidates:
        raise ValueError(
            f"GCP SEV-SNP sample of {name!r} is on no build of the prediction's firmware "
            "index (MEASUREMENT for its vCPU class"
            + (
                ", the exact row's reference build"
                if firmware["acceptance"] == "exact"
                else ""
            )
            + ")"
        )
    for build in candidates:
        svn = build["snp"]["svn"]
        if observed["scrtm_svn"] == svn and observed["pcr0"] == GCP_MODEL.gce_pcr0(
            svn, "sev-snp"
        ):
            return build["uefi_sha384"]
    raise ValueError(
        f"GCP SEV-SNP sample of {name!r}: its PCR0 is not its build's SVN statement "
        "(gce-pcr0-v1)"
    )


def build_groups(
    provenance: dict[str, Any], evidence_by_name: dict[str, list[dict[str, Any]]]
) -> list[dict[str, Any]]:
    names = [measurement["name"] for measurement in provenance["measurements"]]
    groups: list[dict[str, Any]] = []
    for measurement in provenance["measurements"]:
        samples = evidence_by_name[measurement["name"]]
        sample = samples[0]
        security = sample["security"]
        values = measurement["values"]
        common = {
            "version": _measurement_version(provenance, measurement),
            "tee_type": provenance["tee_type"],
            "provider": provenance["provider"],
            "debug": provenance["build_flags"]["debug_build"],
            "rc": security["rc"],
            "image_sha256": provenance["image"]["sha256"],
            "image_measurement_names": names,
        }
        hardware_common = {
            "description": _description(provenance, measurement),
            "expected_gpus": [],
            "gpu_count": 0,
        }
        # A GCP pin carries the row's signed firmware policy (and RTMR0 template) at group level; its
        # one hardware item carries the reference literal whatever build the samples ran on.
        if provenance["provider"] == "gcp":
            common["gcp_firmware"] = values["gcp_firmware"]
            if "gcp_rtmr0_template" in values:
                common["gcp_rtmr0_template"] = values["gcp_rtmr0_template"]
            if "gcp_rtmr0_alternatives" in values:
                common["gcp_rtmr0_alternatives"] = values["gcp_rtmr0_alternatives"]
        hardware_variants: list[dict[str, Any]] = []
        if provenance["tee_type"] == "tdx":
            direct = "profile_id" in measurement
            common.update(
                {
                    "mrtd": values["mrtd"],
                    "runtime_rtmr3": values["runtime_rtmrs"]["RTMR3"],
                }
            )
            if direct:
                hardware = {"name": measurement["name"], **hardware_common}
                hardware["rtmr0"] = values["runtime_rtmrs"]["RTMR0"]
                hardware.update(
                    {
                        "profile_id": measurement["profile_id"],
                        "vcpus": measurement["vcpus"],
                        "memory_mib": measurement["memory_mib"],
                        "rtmr1": values["runtime_rtmrs"]["RTMR1"],
                        "rtmr2": values["runtime_rtmrs"]["RTMR2"],
                        "boot_rtmr3": values["boot_rtmrs"]["RTMR3"],
                        "runtime_rtmr3": values["runtime_rtmrs"]["RTMR3"],
                    }
                )
                hardware_variants.append(hardware)
            else:
                common.update(
                    {
                        "rtmr1": values["runtime_rtmrs"]["RTMR1"],
                        "rtmr2": values["runtime_rtmrs"]["RTMR2"],
                        "boot_rtmr3": values["boot_rtmrs"]["RTMR3"],
                    }
                )
                # Every GCP-TDX pin records its sampled placements and their builds.
                hardware_variants.append(
                    {
                        "name": measurement["name"],
                        **hardware_common,
                        "description": (
                            f"{hardware_common['description']} Placements: "
                            f"{', '.join(_gcp_placements(samples))}."
                        ),
                        "rtmr0": values["runtime_rtmrs"]["RTMR0"],
                    }
                )
        else:
            common.update(
                {
                    "processor_model": security["processor_model"],
                    "policy": hex(security["policy"]),
                    "min_tcb": security["min_tcb"],
                    "expected_vmpl": security["expected_vmpl"],
                }
            )
            if security["id_key_digest"] is not None:
                common["id_key_digest"] = security["id_key_digest"]
            description = hardware_common["description"]
            if provenance["provider"] == "gcp":
                common["vtpm_pcrs"] = values["vtpm_pcrs"]
                common["vtpm_security_flags"] = values["vtpm_security_flags"]
                secure_boot = _gcp_secure_boot_state(measurement["name"], samples)
                builds = sorted(
                    {
                        sample["admitted_build"][:16]
                        for sample in samples
                        if sample.get("admitted_build")
                    }
                )
                description = f"{description} Secure Boot {secure_boot}."
                if builds:
                    description = f"{description} Sampled builds: {', '.join(builds)}."
            hardware_variants.append(
                {
                    "name": measurement["name"],
                    **hardware_common,
                    "description": description,
                    "measurement": values["measurement"],
                }
            )
        common["hardware"] = hardware_variants
        groups.append(common)
    return groups


def close_evidence(
    provenance: dict[str, Any],
    evidence: list[dict[str, Any]],
    *,
    minimum_samples: int,
    gcp: dict[str, Any] | None = None,
    single_boot_ok: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    """Close signed samples over signed provenance; a capture never defines a value.

    GCP firmware values are admitted through the prediction's signed firmware index (``gcp``), and
    the admitting build is recorded on the returned sample (``admitted_build``).
    """
    # Fewer than three cold boots per row only when the caller says so (qualification-bundle.py's
    # --minimum-samples); every other caller, this script's own command line included, keeps three.
    if minimum_samples < 1 or (minimum_samples < 3 and not single_boot_ok):
        raise ValueError("minimum_samples may not weaken the three-cold-boot gate")
    if (provenance["provider"] == "gcp") != (gcp is not None):
        raise ValueError(
            "GCP provenance closes only through its prediction's signed firmware index, "
            "and only GCP provenance has one"
        )
    expected_names = [measurement["name"] for measurement in provenance["measurements"]]
    expected_by_name = {
        measurement["name"]: measurement for measurement in provenance["measurements"]
    }
    evidence_by_name: dict[str, list[dict[str, Any]]] = {
        name: [] for name in expected_names
    }
    for sample in evidence:
        identity = (
            sample["provider"],
            sample["tee_type"],
            sample["role"],
            sample["version"],
            sample["image_sha256"],
        )
        expected_identity = (
            provenance["provider"],
            provenance["tee_type"],
            provenance["role"],
            provenance["version"],
            provenance["image"]["sha256"],
        )
        if identity != expected_identity:
            raise ValueError(
                "capture evidence identity does not match signed provenance"
            )
        name = sample["measurement"]["name"]
        if (
            name not in expected_by_name
            or sample["measurement"] != expected_by_name[name]
        ):
            raise ValueError(
                "capture evidence measurement does not close over provenance"
            )
        if sample["security"]["debug"] != provenance["build_flags"]["debug_build"]:
            raise ValueError("capture evidence debug posture contradicts provenance")
        if provenance["tee_type"] == "sev-snp":
            flags = sample["security"]["vtpm_security_flags"]
            expected_flags = sample["measurement"]["values"].get("vtpm_security_flags")
            if flags != expected_flags:
                raise ValueError("signed SNP security flags contradict provenance")
            # A row that signs snp_platform_policy pins exactly those values, so every sample's
            # security block (what its live report was checked against) must carry them.
            platform = sample["measurement"]["values"].get(
                PROVENANCE.GCP_SNP_PLATFORM_POLICY_KEY
            )
            if platform is not None and any(
                sample["security"][key] != platform[key]
                for key in PROVENANCE.GCP_SNP_PLATFORM_POLICY_KEYS
            ):
                raise ValueError(
                    "capture evidence security does not close over the row's signed "
                    "snp_platform_policy"
                )
        if gcp is not None:
            sample = {
                **sample,
                "admitted_build": _admit_gcp_sample(
                    provenance, expected_by_name[name], sample, gcp
                ),
            }
        evidence_by_name[name].append(sample)
    for name, samples in evidence_by_name.items():
        if len(samples) < minimum_samples:
            raise ValueError(
                f"measurement {name!r} has {len(samples)} signed samples; requires at "
                f"least {minimum_samples}"
            )
        first_security = samples[0]["security"]
        if any(sample["security"] != first_security for sample in samples[1:]):
            raise ValueError(
                f"measurement {name!r} is unstable across signed samples (security)"
            )
        if provenance["provider"] == "gcp" and provenance["tee_type"] == "sev-snp":
            _gcp_secure_boot_state(name, samples)
        nonces = {sample["capture"]["nonce"] for sample in samples}
        spkis = {sample["capture"]["tls_spki_sha256"] for sample in samples}
        if len(nonces) != len(samples) or len(spkis) != len(samples):
            raise ValueError(
                f"measurement {name!r} samples do not have distinct nonce/TLS boot identities"
            )
    first_security = evidence_by_name[expected_names[0]][0]["security"]
    if any(
        samples[0]["security"] != first_security
        for name, samples in evidence_by_name.items()
        if name != expected_names[0]
    ):
        raise ValueError(
            "capture evidence security policy is inconsistent across image measurements"
        )
    return evidence_by_name


def load_measurement_document(path: Path) -> dict[str, Any]:
    _require_regular(path, "input TEE measurement document")
    try:
        # The custom loader inherits SafeLoader and only adds duplicate-key rejection.
        document = yaml.load(  # nosec B506
            path.read_text(encoding="utf-8"), Loader=_UniqueKeySafeLoader
        )
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(
            f"could not parse input TEE measurement document: {exc}"
        ) from exc
    if (
        not isinstance(document, dict)
        or not DOCUMENT_REQUIRED_KEYS <= set(document)
        or set(document) - DOCUMENT_REQUIRED_KEYS - DOCUMENT_OPTIONAL_KEYS
    ):
        raise ValueError(
            "TEE measurement document must contain exactly measurements and "
            "revoked_measurements, plus the optional platform_baselines"
        )
    # The Chutes validator owns the platform_baselines grammar and validates it at load; the
    # renderer only re-emits it.
    if "platform_baselines" in document and not isinstance(
        document["platform_baselines"], dict
    ):
        raise ValueError("platform_baselines must be a mapping")
    if not isinstance(document["measurements"], list) or any(
        not isinstance(group, dict) for group in document["measurements"]
    ):
        raise ValueError("measurements must be a list of mappings")
    revoked = document["revoked_measurements"]
    if (
        not isinstance(revoked, list)
        or any(not isinstance(name, str) or not name.strip() for name in revoked)
        or revoked != list(dict.fromkeys(revoked))
    ):
        raise ValueError("revoked_measurements must be an ordered unique string list")
    return document


def _group_names(group: dict[str, Any]) -> set[str]:
    hardware = group.get("hardware")
    if not isinstance(hardware, list) or not hardware:
        raise ValueError("existing measurement group has no hardware variants")
    names = {
        item.get("name")
        for item in hardware
        if isinstance(item, dict) and isinstance(item.get("name"), str)
    }
    if len(names) != len(hardware) or "" in names:
        raise ValueError("existing measurement group has invalid hardware names")
    return names


def merge_document(
    existing: dict[str, Any], incoming_groups: list[dict[str, Any]]
) -> dict[str, Any]:
    incoming_names = {name for group in incoming_groups for name in _group_names(group)}
    revoked = set(existing["revoked_measurements"])
    blocked = sorted(incoming_names & revoked)
    if blocked:
        raise ValueError(
            "refusing to restore explicitly revoked measurement(s): "
            + ", ".join(blocked)
        )
    retained: list[dict[str, Any]] = []
    for group in existing["measurements"]:
        names = _group_names(group)
        overlap = names & incoming_names
        if overlap:
            if not names.issubset(incoming_names):
                raise ValueError(
                    "incoming pins would partially replace an existing atomic hardware group"
                )
            continue
        retained.append(group)
    merged = {
        "measurements": [*retained, *incoming_groups],
        "revoked_measurements": list(existing["revoked_measurements"]),
    }
    if "platform_baselines" in existing:
        merged["platform_baselines"] = copy.deepcopy(existing["platform_baselines"])
    return merged


def write_yaml_atomic(path: Path, document: dict[str, Any]) -> None:
    payload = yaml.safe_dump(
        document,
        allow_unicode=False,
        default_flow_style=False,
        sort_keys=False,
    ).encode("ascii")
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


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provenance", required=True, type=Path)
    parser.add_argument("--provenance-signature", required=True, type=Path)
    parser.add_argument("--evidence", required=True, action="append", type=Path)
    parser.add_argument(
        "--evidence-signature", required=True, action="append", type=Path
    )
    parser.add_argument("--public-key", required=True, type=Path)
    parser.add_argument(
        "--evidence-public-key",
        type=Path,
        help="the capture signer's public key, when captures are not signed with "
        "the provenance key (--public-key); default: --public-key",
    )
    parser.add_argument("--cosign-binary", default="cosign")
    parser.add_argument("--minimum-samples", type=int, default=3)
    parser.add_argument(
        "--prediction",
        type=Path,
        help="GCP only: the build's prediction (its sha256 the signed provenance names)",
    )
    parser.add_argument(
        "--gce-firmware-index",
        type=Path,
        help="GCP only: the firmware index the prediction was computed over",
    )
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv[1:])
    try:
        if len(args.evidence) != len(args.evidence_signature):
            raise ValueError(
                "--evidence and --evidence-signature counts must match exactly"
            )
        verify_signature(
            args.provenance,
            args.provenance_signature,
            args.public_key,
            cosign_binary=args.cosign_binary,
            what="image provenance",
        )
        provenance = PROVENANCE.load_cpu_provenance(args.provenance)
        gcp = load_gcp_inputs(provenance, args.prediction, args.gce_firmware_index)
        evidence_documents = []
        for evidence_path, signature_path in zip(
            args.evidence, args.evidence_signature, strict=True
        ):
            verify_signature(
                evidence_path,
                signature_path,
                args.evidence_public_key or args.public_key,
                cosign_binary=args.cosign_binary,
                what="capture evidence",
            )
            evidence_documents.append(load_evidence(evidence_path))
        evidence_by_name = close_evidence(
            provenance,
            evidence_documents,
            minimum_samples=args.minimum_samples,
            gcp=gcp,
        )
        incoming = build_groups(provenance, evidence_by_name)
        existing = load_measurement_document(args.input)
        merged = merge_document(existing, incoming)
        write_yaml_atomic(args.output, merged)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
