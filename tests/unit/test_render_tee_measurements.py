import base64
import copy
import hashlib
import importlib.util
import json
import struct
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import runtime_events_testkit as events_kit
import yaml
from cpu_build_identity_testkit import with_cpu_build_identity
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID
from chutes_guest_common.report_data_tags import PUBLIC_QUOTE_TAG

from chutes_guest_services.providers.base import tagged_report_data_slot

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "guest-tools/scripts/render-tee-measurements.py"
API_CONTRACT_FIXTURE = (
    REPO_ROOT / "tests/fixtures/tee_measurement_renderer_api_contract.json"
)
HEX = "A" * 96
IMAGE_SHA256 = "b" * 64
# Every GCP SEV-SNP sample carries a committed vTPM log (Secure Boot on: the helper's
# description) and its quoted PCR0-9 are that log's sysfs values.
VTPM_LOGS = REPO_ROOT / "tests/fixtures/gcp_vtpm_logs"
SNP_LOG = "gcpred-snp-dbg-sbon"


def _log_bytes(name: str = SNP_LOG) -> bytes:
    return (VTPM_LOGS / name / "tpmlog.bin").read_bytes()


def _log_quoted(name: str = SNP_LOG) -> dict[str, str]:
    quoted = json.loads((VTPM_LOGS / name / "pcr256.json").read_text())
    return {str(index): quoted[str(index)].upper() for index in range(10)}


GCP_SNP_QUOTED_PCRS = _log_quoted()
# The four pinned GCP SNP vTPM PCRs and the quote's unpinned indices (disjoint values).
GCP_SNP_PINNED_PCRS = {key: GCP_SNP_QUOTED_PCRS[key] for key in ("4", "7", "8", "9")}
GCP_SNP_UNPINNED_QUOTE_PCRS = {
    key: GCP_SNP_QUOTED_PCRS[key] for key in ("0", "1", "2", "3", "5", "6")
}
GCE_PCR0_SVN2_SNP = "50597A27846E91D025EEF597ABBC89F72BFF9AF849094DB97B0684D8BC4C515E"
# A GCP document carries the prediction it was written from and the
# reference build of its literals; each GCP row its signed firmware policy.
GCP_FIRMWARE_REFERENCE = {
    "tdx": {
        "uefi_sha384": "53c558fe" + "0" * 88,
        "svn": 2,
        "endorsement_sha256": "9bb40f84" + "0" * 56,
        "cfv_sha384": "4e1221cf" + "0" * 88,
    },
    "sev-snp": {
        "uefi_sha384": "a315a017" + "0" * 88,
        "svn": 2,
        "endorsement_sha256": "9bb40f84" + "0" * 56,
    },
}
# A consistent TDX (template, CFV, RTMR0) triple -- a test-local template whose fold the
# helper computes at the reference build's CFV; an endorsed row takes the derived RTMR0, an exact
# row keeps its free literal.
TDX_TEMPLATE = {
    "profile_id": "tdx-c3-standard-4",
    "profile_sha256": "a" * 64,
    "before_cfv": "B0" * 48,
    "after_cfv": ["A1" * 48, "A2" * 48],
}
TDX_CFV = GCP_FIRMWARE_REFERENCE["tdx"]["cfv_sha384"]
# An ACPI host variant of TDX_TEMPLATE's profile: the same platform with other ACPI tables.
TDX_ALT_TEMPLATE = {
    **TDX_TEMPLATE,
    "profile_id": "tdx-c3-standard-4-acpi3",
    "profile_sha256": "b" * 64,
    "after_cfv": ["A1" * 48, "A3" * 48],
}
TDX_EXACT_RTMR0 = "2" * 96
# Another endorsed build in the prediction's index (a firmware rollover).
OTHER_TDX_BUILD = {"uefi": "7f42c2ab" + "0" * 88, "mrtd": "7" * 96, "cfv": "0d" * 48}
OTHER_SNP_BUILD = {"uefi": "2d24cf96" + "0" * 88, "measurement": "9" * 96}
# An SVN-3 build whose MEASUREMENT a sample may carry while its log states SVN 2.
SVN3_SNP_BUILD = {"uefi": "e80d4b2b" + "0" * 88, "measurement": "5" * 96}
UNINDEXED = {"mrtd": "3" * 96, "measurement": "8" * 96}


def _load_script():
    spec = importlib.util.spec_from_file_location("render_tee_measurements", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


renderer = _load_script()


def _tdx_rtmr0(cfv: str = TDX_CFV) -> str:
    return renderer.GCP_MODEL.evaluate_rtmr0_template(TDX_TEMPLATE, cfv)


def _gcp_index() -> dict:
    """The firmware index the test prediction names: the reference builds, another endorsed
    build per TEE, and an SVN-3 SEV-SNP build (canonical bytes)."""
    builds = [
        {
            "uefi_sha384": GCP_FIRMWARE_REFERENCE["tdx"]["uefi_sha384"],
            "endorsement_sha256": "9bb40f84" + "0" * 56,
            "signer_not_after": "2031-05-05T00:00:00+00:00",
            "snp": None,
            "tdx": {"svn": 2, "mrtds": ["1" * 96]},
            "cfv_sha384": TDX_CFV,
        },
        {
            "uefi_sha384": OTHER_TDX_BUILD["uefi"],
            "endorsement_sha256": "1" * 64,
            "signer_not_after": "2031-05-05T00:00:00+00:00",
            "snp": None,
            "tdx": {"svn": 2, "mrtds": [OTHER_TDX_BUILD["mrtd"].lower()]},
            "cfv_sha384": OTHER_TDX_BUILD["cfv"],
        },
        {
            "uefi_sha384": GCP_FIRMWARE_REFERENCE["sev-snp"]["uefi_sha384"],
            "endorsement_sha256": "9bb40f84" + "0" * 56,
            "signer_not_after": "2031-05-05T00:00:00+00:00",
            "snp": {"svn": 2, "measurements": {"2": "e" * 96, "4": "6" * 96}},
            "tdx": None,
            "cfv_sha384": None,
        },
        {
            "uefi_sha384": OTHER_SNP_BUILD["uefi"],
            "endorsement_sha256": "2" * 64,
            "signer_not_after": "2031-05-05T00:00:00+00:00",
            "snp": {
                "svn": 2,
                "measurements": {"4": OTHER_SNP_BUILD["measurement"].lower()},
            },
            "tdx": None,
            "cfv_sha384": None,
        },
        {
            "uefi_sha384": SVN3_SNP_BUILD["uefi"],
            "endorsement_sha256": "3" * 64,
            "signer_not_after": "2031-05-05T00:00:00+00:00",
            "snp": {
                "svn": 3,
                "measurements": {"4": SVN3_SNP_BUILD["measurement"].lower()},
            },
            "tdx": None,
            "cfv_sha384": None,
        },
    ]
    return {
        "schema": "chutes.gce-firmware-index.v1",
        "root_sha256": "e876bc6978bf4f3da445f98a0a82363c8c0bae5a1fc033c6df65846a6cb0f18c",
        "valid_until": "2031-03-03T20:00:51+00:00",
        "builds": sorted(builds, key=lambda build: build["uefi_sha384"]),
    }


def _canonical(document) -> bytes:
    return renderer._canonical_json_bytes(document)


def _gcp_prediction(tee_type: str) -> dict:
    """A test-local prediction: the renderer reads its schema, TEE and index digest."""
    return {
        "schema": "chutes.gcp-measurement-prediction.v1",
        "tee_type": tee_type,
        "inputs": {
            "firmware_index_sha256": hashlib.sha256(
                _canonical(_gcp_index())
            ).hexdigest()
        },
        "rows": [],
        "events": {},
    }


def _gcp_inputs(tee_type: str) -> dict:
    return {"prediction": _gcp_prediction(tee_type), "index": _gcp_index()}


def _close(provenance, samples, **kwargs):
    """close_evidence with the GCP prediction's signed index when the provenance is GCP."""
    if provenance["provider"] == "gcp":
        kwargs.setdefault("gcp", _gcp_inputs(provenance["tee_type"]))
    return renderer.close_evidence(provenance, samples, minimum_samples=3, **kwargs)


def _certificate(index: int):
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, f"sample-{index}")])
    now = datetime.now(timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(index + 1)
        .not_valid_before(now - timedelta(minutes=1))
        .not_valid_after(now + timedelta(days=1))
        .sign(key, hashes.SHA256())
    )
    der = cert.public_bytes(serialization.Encoding.DER)
    pem = cert.public_bytes(serialization.Encoding.PEM).decode("ascii")
    spki = cert.public_key().public_bytes(
        serialization.Encoding.DER,
        serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    return der, pem, hashlib.sha256(spki).hexdigest()


def _slot(nonce: str, *, raw: bool = False) -> str:
    """report_data[0:32] of a rebuilt image (tagged public-quote slot) or of an untagged one."""
    return nonce if raw else tagged_report_data_slot(PUBLIC_QUOTE_TAG, nonce)


def _tdx_quote(nonce: str, spki: str, values: dict, *, raw: bool = False) -> bytes:
    signature = bytes(range(64))
    quote = bytearray(636 + len(signature))
    struct.pack_into("<HHI16s20s", quote, 0, 4, 2, 0x81, bytes(16), bytes(20))
    report = memoryview(quote)[48:632]
    report[136:184] = bytes.fromhex(values["mrtd"])
    for index, field in enumerate(("RTMR0", "RTMR1", "RTMR2", "RTMR3")):
        start = 328 + index * 48
        report[start : start + 48] = bytes.fromhex(values["runtime_rtmrs"][field])
    report[520:584] = bytes.fromhex(_slot(nonce, raw=raw) + spki)
    struct.pack_into("<I", quote, 632, len(signature))
    quote[636:] = signature
    return bytes(quote)


SNP_CPUID = {
    "Milan": (0x19, 0x01, 0x01),
    "Genoa": (0x19, 0x11, 0x01),
    "Siena": (0x19, 0xA0, 0x02),
    "Turin": (0x1A, 0x02, 0x01),
}


def _snp_report(
    nonce: str, spki: str, values: dict, security: dict, *, raw: bool = False
) -> bytes:
    report = bytearray(1184)
    struct.pack_into("<I", report, 0x00, 3)
    struct.pack_into("<Q", report, 0x08, security["policy"])
    struct.pack_into("<I", report, 0x30, security["expected_vmpl"])
    report[0x50:0x90] = bytes.fromhex(_slot(nonce, raw=raw) + spki)
    report[0x90:0xC0] = bytes.fromhex(values["measurement"])
    id_key = security["id_key_digest"] or "0" * 96
    report[0xE0:0x110] = bytes.fromhex(id_key)
    from chutes_attest.snp_policy import pack_tcb  # on sys.path once renderer is loaded

    # REPORTED_TCB at the floor, packed in the pinned model's layout (Turin: fmc in byte 0),
    # and the signed CPUID (family, model, stepping) of the pinned model, as a v3 report has.
    tcb = pack_tcb(security["min_tcb"], security["processor_model"])
    struct.pack_into("<Q", report, 0x180, tcb)
    report[0x188:0x18B] = bytes(SNP_CPUID[security["processor_model"]])
    return bytes(report)


def _measurement(
    provider="gcp", tee_type="tdx", *, direct=False, form="endorsed", alternatives=None
):
    """A provenance row; a GCP row is ``endorsed`` (the TDX template's derived RTMR0) or
    ``exact`` (no template, the free literal RTMR0)."""
    if tee_type == "tdx":
        rtmr0 = (
            _tdx_rtmr0()
            if provider == "gcp" and form == "endorsed"
            else TDX_EXACT_RTMR0
        )
        values = {
            "mrtd": "1" * 96,
            "boot_rtmrs": {
                "RTMR0": rtmr0,
                "RTMR1": "3" * 96,
                "RTMR2": "4" * 96,
                "RTMR3": "0" * 96,
            },
            "runtime_rtmrs": {
                "RTMR0": rtmr0,
                "RTMR1": "3" * 96,
                "RTMR2": "4" * 96,
                "RTMR3": "5" * 96,
            },
        }
        name = (
            f"cpu-{'baremetal' if provider == 'bare-metal' else 'gcp'}-tdx-1.11.0-4vcpu"
        )
        if provider == "gcp":
            values["gcp_firmware"] = {"acceptance": form, "min_svn": 2}
            if form == "endorsed":
                values["gcp_rtmr0_template"] = copy.deepcopy(TDX_TEMPLATE)
            if alternatives:
                values["gcp_rtmr0_alternatives"] = copy.deepcopy(alternatives)
    else:
        values = {"measurement": "6" * 96}
        if provider == "gcp":
            values.update(
                {
                    "vtpm_pcrs": dict(GCP_SNP_PINNED_PCRS),
                    "vtpm_security_flags": {
                        "2": True,
                        "3": False,
                        "4": False,
                        "5": False,
                    },
                    "gcp_firmware": {
                        "acceptance": form,
                        "min_svn": 2,
                        "vcpus": 4,
                        "reference_svn": 2,
                    },
                }
            )
        name = f"cpu-{'baremetal' if provider == 'bare-metal' else 'gcp'}-snp-milan-1.11.0-4vcpu"
    row = {"name": name, "vcpus": 4, "values": values}
    if direct:
        row["name"] += "-16g"
        row.update({"profile_id": "4vcpu-16g", "memory_mib": 16384})
        row = {
            "name": row["name"],
            "profile_id": row["profile_id"],
            "vcpus": row["vcpus"],
            "memory_mib": row["memory_mib"],
            "values": row["values"],
        }
    return row


def _raw_quote_pcrs(pinned: dict) -> dict:
    """The raw vTPM quote of a GCP SNP sample: PCR0-9, the pinned four copied from the sample
    measurement (the guest quoter selects PCR0-9)."""
    pcrs = {**GCP_SNP_UNPINNED_QUOTE_PCRS, **pinned}
    return {str(index): pcrs[str(index)] for index in range(10)}


def _vtpm_quote(log_name: str = SNP_LOG) -> dict:
    """The six-key body over a committed log; its quoted PCR0-9 the log's."""
    log = _log_bytes(log_name)
    return {
        "ak_cert": base64.b64encode(b"ak").decode(),
        "quote_msg": base64.b64encode(b"message").decode(),
        "quote_sig": base64.b64encode(b"signature").decode(),
        "pcrs": _log_quoted(log_name),
        "event_log": base64.b64encode(log).decode(),
        "event_log_sha256": hashlib.sha256(log).hexdigest(),
    }


def _tdx_replay(boot_rtmrs: dict, cfv: str) -> dict:
    """The CCEL replay document of a GCP TDX sample: the Spec ID record, RTMR0's TD HOB and its
    configuration-volume event (the CFV gcp_observed names)."""
    return {
        "events": [
            {
                "data_hex": "",
                "event_type": 3,
                "mr_index": 0,
                "offset": 0,
                "sha384": None,
            },
            {
                "data_hex": "",
                "event_type": 0x8000000B,
                "mr_index": 1,
                "offset": 1,
                "sha384": "AB" * 48,
            },
            {
                "data_hex": "",
                "event_type": 0x8000000A,
                "mr_index": 1,
                "offset": 2,
                "sha384": cfv.upper(),
            },
        ],
        "replayed_rtmrs": dict(boot_rtmrs),
    }


TURIN_MIN_TCB = {"fmc": 1, "bootloader": 1, "tee": 1, "snp": 4, "microcode": 78}


def _security(provider="gcp", tee_type="tdx", *, rc=False, processor_model="Milan"):
    if tee_type == "tdx":
        return {"debug": False, "rc": rc, "tcb_status": "UpToDate", "advisory_ids": []}
    return {
        "debug": False,
        "rc": rc,
        "processor_model": processor_model,
        "policy": 0x30000,
        "min_tcb": (
            dict(TURIN_MIN_TCB)
            if processor_model == "Turin"
            else {"bootloader": 7, "tee": 0, "snp": 23, "microcode": 72}
        ),
        "expected_vmpl": 0,
        "id_key_digest": None,
        "vtpm_security_flags": (
            {"2": True, "3": False, "4": False, "5": False}
            if provider == "gcp"
            else None
        ),
    }


def _gcp_observed(tee_type, measurement, *, build="reference", log_name=SNP_LOG):
    """The firmware values of a GCP sample on ``build``: TDX the quote's MRTD and RTMR0
    and the CCEL's CFV; SEV-SNP the report's MEASUREMENT, the quoted PCR0 and its S-CRTM SVN.
    """
    values = measurement["values"]
    if tee_type == "tdx":
        if build == "reference":
            return {
                "mrtd": values["mrtd"],
                "rtmr0": values["runtime_rtmrs"]["RTMR0"],
                "cfv_sha384": TDX_CFV,
            }
        if build == "other":
            return {
                "mrtd": OTHER_TDX_BUILD["mrtd"],
                "rtmr0": _tdx_rtmr0(OTHER_TDX_BUILD["cfv"]),
                "cfv_sha384": OTHER_TDX_BUILD["cfv"],
            }
        if build in ("acpi-variant", "acpi-unknown"):
            # a host that serves the variant's (or yet other) ACPI tables, on the reference build
            template = (
                TDX_ALT_TEMPLATE
                if build == "acpi-variant"
                else {**TDX_ALT_TEMPLATE, "after_cfv": ["A1" * 48, "A4" * 48]}
            )
            return {
                "mrtd": values["mrtd"],
                "rtmr0": renderer.GCP_MODEL.evaluate_rtmr0_template(template, TDX_CFV),
                "cfv_sha384": TDX_CFV,
            }
        assert build == "unindexed"
        return {
            "mrtd": UNINDEXED["mrtd"],
            "rtmr0": _tdx_rtmr0("0e" * 48),
            "cfv_sha384": "0e" * 48,
        }
    measurement_value = {
        "reference": values["measurement"],
        "other": OTHER_SNP_BUILD["measurement"],
        "svn3": SVN3_SNP_BUILD["measurement"],
        "unindexed": UNINDEXED["measurement"],
    }[build]
    return {
        "measurement": measurement_value,
        "pcr0": _log_quoted(log_name)["0"],
        "scrtm_svn": 2,
    }


def _evidence(
    index,
    provider="gcp",
    tee_type="tdx",
    *,
    direct=False,
    role="chute",
    raw=False,
    form="endorsed",
    build="reference",
    address="external",
    log_name=SNP_LOG,
    alternatives=None,
    processor_model="Milan",
):
    _der, pem, spki = _certificate(index)
    nonce = f"{index + 1:x}" * 64
    measurement = _measurement(
        provider, tee_type, direct=direct, form=form, alternatives=alternatives
    )
    if role == "storage":
        measurement = copy.deepcopy(measurement)
        measurement["name"] = measurement["name"].replace("cpu-", "storage-", 1)
    security = _security(provider, tee_type, processor_model=processor_model)
    observed = (
        _gcp_observed(tee_type, measurement, build=build, log_name=log_name)
        if provider == "gcp"
        else None
    )
    if tee_type == "tdx":
        quoted = copy.deepcopy(measurement["values"])
        if observed is not None:
            quoted["mrtd"] = observed["mrtd"]
            quoted["boot_rtmrs"]["RTMR0"] = observed["rtmr0"]
            quoted["runtime_rtmrs"]["RTMR0"] = observed["rtmr0"]
        quote = _tdx_quote(nonce, spki, quoted, raw=raw)
        ccel = f"ccel-{index}".encode()
        replay = (
            _tdx_replay(quoted["boot_rtmrs"], observed["cfv_sha384"])
            if observed is not None
            else {"events": [], "replayed_rtmrs": quoted["boot_rtmrs"]}
        )
        platform_names = (
            ("dmi_tables",)
            if provider == "gcp"
            else (
                "table_loader",
                "acpi_rsdp",
                "acpi_tables",
                "smbios_tables",
                "dmi_tables",
            )
        )
        platform = {
            name: {
                "data": base64.b64encode(name.encode()).decode(),
                "sha256": hashlib.sha256(name.encode()).hexdigest(),
            }
            for name in platform_names
        }
        raw = {
            "quote": base64.b64encode(quote).decode(),
            "quote_sha256": hashlib.sha256(quote).hexdigest(),
            "ccel_event_log": base64.b64encode(ccel).decode(),
            "ccel_sha256": hashlib.sha256(ccel).hexdigest(),
            "ccel_replay": replay,
            "ccel_replay_sha256": hashlib.sha256(
                renderer.PROVENANCE.canonical_bytes(replay)
            ).hexdigest(),
            "platform_files": platform,
        }
    else:
        reported = copy.deepcopy(measurement["values"])
        if observed is not None:
            reported["measurement"] = observed["measurement"]
        report = _snp_report(nonce, spki, reported, security, raw=raw)
        vtpm = None
        vtpm_hash = None
        chain = None
        chain_hash = None
        if provider == "gcp":
            chain_bytes = b"authenticated-chain"
            chain = base64.b64encode(chain_bytes).decode()
            chain_hash = hashlib.sha256(chain_bytes).hexdigest()
            vtpm = _vtpm_quote(log_name)
            vtpm_hash = hashlib.sha256(
                renderer.PROVENANCE.canonical_bytes(vtpm)
            ).hexdigest()
        raw = {
            "report": base64.b64encode(report).decode(),
            "report_sha256": hashlib.sha256(report).hexdigest(),
            "cert_chain": chain,
            "cert_chain_sha256": chain_hash,
            "vtpm_quote": vtpm,
            "vtpm_quote_sha256": vtpm_hash,
        }
    if observed is not None:
        raw["gcp_observed"] = observed
    external_ip = "203.0.113.10"
    internal_ip = "10.128.0.7"
    gcp_description = {
        "name": "model-a",
        "id": "123",
        "selfLink": "https://compute.googleapis.com/compute/v1/projects/project/zones/us-central1-a/instances/model-a",
        "zone": "https://compute.googleapis.com/compute/v1/projects/project/zones/us-central1-a",
        "machineType": (
            "https://compute.googleapis.com/compute/v1/projects/project/zones/us-central1-a/machineTypes/"
            + ("c3-standard-4" if tee_type == "tdx" else "n2d-standard-2")
        ),
        "status": "RUNNING",
        "confidentialInstanceConfig": {
            "confidentialInstanceType": "TDX" if tee_type == "tdx" else "SEV_SNP"
        },
        "scheduling": {"onHostMaintenance": "TERMINATE"},
        "networkInterfaces": (
            [{"accessConfigs": [{"natIP": external_ip}], "networkIP": internal_ip}]
            if address == "external"
            else [{"networkIP": internal_ip}]
        ),
    }
    if tee_type == "sev-snp":
        # The capture tool requires Secure Boot on (or --allow-secure-boot-off); the renderer
        # records the state in the pin description. The committed logs say which: dbg-sbon on,
        # dbg-sboff and var-4 off.
        gcp_description["shieldedInstanceConfig"] = {
            "enableSecureBoot": log_name == "gcpred-snp-dbg-sbon",
            "enableVtpm": True,
            "enableIntegrityMonitoring": True,
        }
    if tee_type == "tdx":
        checks = [
            "intel_signature",
            "not_debug",
            "quote_consistency",
            "nonce_freshness",
            "channel_binding",
            "ccel_replay",
        ]
        statuses = {"intel_tcb": "UpToDate"}
        if provider == "gcp":
            checks.extend(["prediction_events", "rtmr0_template"])
    else:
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
        statuses = {"amd_vcek": "good"}
        if provider == "gcp":
            checks.extend(
                [
                    "google_ak_chain",
                    "google_ak_revocation",
                    "vtpm_quote",
                    "gcp_identity",
                    "vtpm_log_replay",
                    "prediction_events",
                    "pcr0_rule",
                ]
            )
            statuses.update(
                {
                    "google_gce_ak": "good",
                    "google_ek_ak_ca_intermediate": "revocation_not_advertised",
                }
            )
    return {
        "schema_version": 1,
        "kind": "chutes.tee-capture-evidence",
        "provider": provider,
        "tee_type": tee_type,
        "role": role,
        "version": "1.11.0",
        "image_sha256": IMAGE_SHA256,
        "measurement": measurement,
        "security": security,
        "capture": {
            "captured_at": f"2026-08-1{index % 10}T12:00:00Z",
            "nonce": nonce,
            "tls_leaf_certificate_pem": pem,
            "tls_spki_sha256": spki,
            "raw": raw,
        },
        "verification": {
            "checks": checks,
            "revocation_status": statuses,
            "gcp_instance_identity": (
                {
                    "zone": "us-central1-a",
                    "project_number": 456,
                    "project_id": "project",
                    "instance_id": 123,
                    "instance_name": "model-a",
                    "security_version": 0,
                    "is_production": True,
                    "security_flags": security["vtpm_security_flags"],
                }
                if provider == "gcp" and tee_type == "sev-snp"
                else None
            ),
            "gcp_instance": (
                {
                    "project_id": "project",
                    "zone": "us-central1-a",
                    "instance_name": "model-a",
                    "instance_id": 123,
                    "machine_type": (
                        "c3-standard-4" if tee_type == "tdx" else "n2d-standard-2"
                    ),
                    "confidential_instance_type": (
                        "TDX" if tee_type == "tdx" else "SEV_SNP"
                    ),
                    "external_ips": [external_ip] if address == "external" else [],
                    "internal_ip": None if address == "external" else internal_ip,
                    "address_kind": address,
                    "description": gcp_description,
                }
                if provider == "gcp"
                else None
            ),
        },
    }


def _provenance(
    provider="gcp",
    tee_type="tdx",
    *,
    direct=False,
    role="chute",
    form="endorsed",
    alternatives=None,
):
    measurement = _measurement(
        provider, tee_type, direct=direct, form=form, alternatives=alternatives
    )
    if role == "storage":
        measurement = copy.deepcopy(measurement)
        measurement["name"] = measurement["name"].replace("cpu-", "storage-", 1)
    document = {
        "schema_version": 2 if direct else 1,
        "image": {"filename": "1.11.0.qcow2", "sha256": IMAGE_SHA256},
        "tee_type": tee_type,
        "provider": provider,
        "role": role,
        "version": "1.11.0",
        "build_flags": {"debug_build": False, "debug_logging": False},
        "gpu_count": 0,
        "expected_gpus": [],
        "measurements": [measurement],
    }
    if provider == "gcp":
        document["gcp_prediction_sha256"] = hashlib.sha256(
            _canonical(_gcp_prediction(tee_type))
        ).hexdigest()
        document["gcp_firmware_reference"] = copy.deepcopy(
            GCP_FIRMWARE_REFERENCE[tee_type]
        )
    # Every CPU provenance carries the build identity and the top-level launch key id.
    return with_cpu_build_identity(document)


@pytest.mark.parametrize(
    ("provider", "tee_type", "direct", "role"),
    [
        ("gcp", "tdx", False, "chute"),
        ("gcp", "tdx", False, "storage"),
        ("gcp", "sev-snp", False, "chute"),
        ("gcp", "sev-snp", False, "storage"),
        ("bare-metal", "tdx", True, "chute"),
        ("bare-metal", "tdx", True, "storage"),
        ("bare-metal", "sev-snp", False, "chute"),
        ("bare-metal", "sev-snp", False, "storage"),
    ],
)
def test_signed_evidence_closes_and_renders_the_validator_nested_contract(
    provider, tee_type, direct, role
):
    provenance = _provenance(provider, tee_type, direct=direct, role=role)
    samples = [
        _evidence(index, provider, tee_type, direct=direct, role=role)
        for index in range(3)
    ]
    by_name = _close(provenance, samples)
    (group,) = renderer.build_groups(provenance, by_name)
    assert len(group["hardware"]) == 1

    assert set(group) >= {
        "version",
        "tee_type",
        "provider",
        "debug",
        "rc",
        "image_sha256",
        "image_measurement_names",
        "hardware",
    }
    assert group["tee_type"] == tee_type
    assert group["provider"] == provider
    assert group["debug"] is False
    assert group["hardware"][0]["gpu_count"] == 0
    assert group["hardware"][0]["expected_gpus"] == []
    assert "boot_rtmrs" not in group
    assert "runtime_rtmrs" not in group
    if direct:
        assert group["version"] == "1.11.0"
        assert group["hardware"][0]["profile_id"] == "4vcpu-16g"
        assert "rtmr1" not in group
    elif tee_type == "tdx":
        role_component = "storage-" if role == "storage" else ""
        assert group["version"] == f"1.11.0-{role_component}tdx-4vcpu"
        assert set(group) >= {"mrtd", "rtmr1", "rtmr2", "boot_rtmr3", "runtime_rtmr3"}
    elif provider == "gcp":
        assert set(group["vtpm_pcrs"]) == {"4", "7", "8", "9"}
        assert group["vtpm_pcrs"] == GCP_SNP_PINNED_PCRS
        assert set(group["vtpm_security_flags"]) == {"2", "3", "4", "5"}
    if provider == "gcp":
        # The signed firmware policy at group level.
        values = provenance["measurements"][0]["values"]
        assert group["gcp_firmware"] == values["gcp_firmware"]
        if tee_type == "tdx":
            assert group["gcp_rtmr0_template"] == values["gcp_rtmr0_template"]
            assert group["hardware"][0]["rtmr0"] == values["runtime_rtmrs"]["RTMR0"]


def test_gcp_snp_pin_description_records_the_secure_boot_state():
    provenance = _provenance("gcp", "sev-snp")
    samples = [_evidence(index, "gcp", "sev-snp") for index in range(3)]
    closed = _close(provenance, samples)
    (group,) = renderer.build_groups(provenance, closed)
    measurement = provenance["measurements"][0]
    reference = GCP_FIRMWARE_REFERENCE["sev-snp"]["uefi_sha384"][:16]
    assert group["hardware"][0]["description"] == (
        renderer._description(provenance, measurement)
        + f" Secure Boot on. Sampled builds: {reference}."
    )

    off = [_evidence(index, "gcp", "sev-snp") for index in range(3)]
    for sample in off:
        description = sample["verification"]["gcp_instance"]["description"]
        description["shieldedInstanceConfig"]["enableSecureBoot"] = False
    (group,) = renderer.build_groups(provenance, _close(provenance, off))
    assert group["hardware"][0]["description"].endswith(
        f" Secure Boot off. Sampled builds: {reference}."
    )


def test_a_gcp_tdx_pd1_row_keeps_its_topology_in_the_pin_version_and_description():
    """A pd1 row (one data disk attached at create) renders a pin whose version and
    description carry the topology, beside the boot-disk-only row's unchanged ones."""
    provenance = _provenance("gcp", "tdx")
    one_disk = provenance["measurements"][0]
    pd1 = {**one_disk, "name": one_disk["name"] + "-pd1"}
    assert renderer._measurement_version(provenance, one_disk) == "1.11.0-tdx-4vcpu"
    assert renderer._measurement_version(provenance, pd1) == "1.11.0-tdx-4vcpu-pd1"
    assert renderer._description(provenance, one_disk).endswith("4 vCPU.")
    assert renderer._description(provenance, pd1).endswith(
        "4 vCPU with one data disk attached at create (pd1)."
    )
    # a bare-metal name never carries a topology
    bare = _provenance("bare-metal", "tdx")
    measurement = {**bare["measurements"][0]}
    measurement["name"] += "-pd1"
    assert renderer._measurement_version(bare, measurement) == "1.11.0-tdx-4vcpu"


def test_gcp_snp_samples_with_mixed_secure_boot_state_are_refused():
    provenance = _provenance("gcp", "sev-snp")
    samples = [_evidence(index, "gcp", "sev-snp") for index in range(3)]
    shielded = samples[1]["verification"]["gcp_instance"]["description"][
        "shieldedInstanceConfig"
    ]
    shielded["enableSecureBoot"] = False
    with pytest.raises(ValueError, match="disagree on the Secure Boot state"):
        _close(provenance, samples)


def test_gcp_snp_samples_must_carry_the_rows_signed_platform_policy():
    """A row that signs snp_platform_policy renders a pin whose platform
    values are the signed ones; a sample whose security block differs is refused."""
    security = _security("gcp", "sev-snp")
    signed = {
        key: copy.deepcopy(security[key])
        for key in ("processor_model", "policy", "expected_vmpl", "min_tcb")
    }

    def closed(**changes):
        provenance = _provenance("gcp", "sev-snp")
        policy = {**signed, **changes}
        provenance["measurements"][0]["values"]["snp_platform_policy"] = policy
        samples = [_evidence(index, "gcp", "sev-snp") for index in range(3)]
        for sample in samples:
            sample["measurement"]["values"]["snp_platform_policy"] = copy.deepcopy(
                policy
            )
        return provenance, _close(provenance, samples)

    provenance, by_name = closed()
    (group,) = renderer.build_groups(provenance, by_name)
    assert (
        group["processor_model"],
        group["policy"],
        group["expected_vmpl"],
        group["min_tcb"],
    ) == ("Milan", hex(signed["policy"]), signed["expected_vmpl"], signed["min_tcb"])
    for changes in (
        {"processor_model": "Genoa"},
        {"policy": 0x70000},
        {"expected_vmpl": 1},
        {"min_tcb": {**signed["min_tcb"], "snp": 24}},
    ):
        with pytest.raises(
            ValueError, match="does not close over the row's signed snp_platform_policy"
        ):
            closed(**changes)


def test_image_measurement_rows_require_one_signed_security_policy():
    provenance = _provenance("gcp", "tdx")
    second_measurement = copy.deepcopy(provenance["measurements"][0])
    second_measurement["name"] = second_measurement["name"].replace("4vcpu", "8vcpu")
    second_measurement["vcpus"] = 8
    provenance["measurements"].append(second_measurement)

    samples = [_evidence(index, "gcp", "tdx") for index in range(3)]
    for index in range(3):
        second_sample = copy.deepcopy(samples[index])
        second_sample["measurement"] = copy.deepcopy(second_measurement)
        second_sample["security"]["rc"] = True
        samples.append(second_sample)

    with pytest.raises(ValueError, match="inconsistent across image measurements"):
        _close(provenance, samples)


@pytest.mark.parametrize(
    ("provider", "tee_type", "direct"),
    [
        ("gcp", "tdx", False),
        ("gcp", "sev-snp", False),
        ("bare-metal", "tdx", True),
        ("bare-metal", "sev-snp", False),
    ],
)
def test_loads_canonical_capture_evidence(tmp_path, provider, tee_type, direct):
    document = _evidence(0, provider, tee_type, direct=direct)
    path = tmp_path / "evidence.json"
    path.write_bytes(renderer.PROVENANCE.canonical_bytes(document))
    assert renderer.load_evidence(path) == document


def test_bare_metal_tdx_rejects_incomplete_qemu_platform_files(tmp_path):
    document = _evidence(0, "bare-metal", "tdx", direct=True)
    document["capture"]["raw"]["platform_files"].pop("table_loader")
    path = tmp_path / "evidence.json"
    path.write_bytes(renderer.PROVENANCE.canonical_bytes(document))

    with pytest.raises(ValueError, match="incomplete for bare-metal TDX"):
        renderer.load_evidence(path)


def test_tdx_ccel_replay_must_close_over_boot_not_runtime_rtmrs(tmp_path):
    document = _evidence(0, "gcp", "tdx")
    replay = document["capture"]["raw"]["ccel_replay"]
    replay["replayed_rtmrs"] = document["measurement"]["values"]["runtime_rtmrs"]
    document["capture"]["raw"]["ccel_replay_sha256"] = hashlib.sha256(
        renderer.PROVENANCE.canonical_bytes(replay)
    ).hexdigest()
    path = tmp_path / "runtime-replay.json"
    path.write_bytes(renderer.PROVENANCE.canonical_bytes(document))

    with pytest.raises(ValueError, match="does not close over boot RTMRs"):
        renderer.load_evidence(path)


def test_rejects_reused_tls_identity_and_unstable_policy():
    provenance = _provenance("gcp", "sev-snp")
    samples = [_evidence(index, "gcp", "sev-snp") for index in range(3)]
    samples[2]["capture"]["tls_spki_sha256"] = samples[1]["capture"]["tls_spki_sha256"]
    with pytest.raises(ValueError, match="distinct nonce/TLS"):
        _close(provenance, samples)

    samples = [_evidence(index, "gcp", "sev-snp") for index in range(3)]
    samples[2]["security"]["policy"] += 1
    with pytest.raises(ValueError, match="unstable"):
        _close(provenance, samples)


def test_full_document_merge_preserves_revocations_and_rejects_unrevocation():
    existing = {
        "measurements": [
            {
                "version": "old",
                "hardware": [
                    {
                        "name": "cpu-gcp-tdx-1.11.0-4vcpu",
                        "expected_gpus": [],
                        "gpu_count": 0,
                    }
                ],
            },
            {
                "version": "retained",
                "hardware": [
                    {"name": "retained-name", "expected_gpus": [], "gpu_count": 0}
                ],
            },
        ],
        "revoked_measurements": ["retired-name", "future-name"],
    }
    incoming = [
        {
            "version": "new",
            "hardware": [
                {
                    "name": "cpu-gcp-tdx-1.11.0-4vcpu",
                    "expected_gpus": [],
                    "gpu_count": 0,
                }
            ],
        }
    ]
    merged = renderer.merge_document(existing, incoming)
    assert merged["revoked_measurements"] == ["retired-name", "future-name"]
    assert [group["version"] for group in merged["measurements"]] == [
        "retained",
        "new",
    ]

    incoming[0]["hardware"][0]["name"] = "retired-name"
    with pytest.raises(ValueError, match="refusing to restore"):
        renderer.merge_document(existing, incoming)


# --- platform_baselines ----------

PLATFORM_BASELINES = {
    "Genoa": {
        "min_tcb": {"bootloader": 12, "tee": 0, "snp": 28, "microcode": 72},
        "required_mitigation_bits": 2,
        "platform_info_required_bits": 32,
        "platform_info_forbidden_bits": 0,
        "basis": {"bootloader": "12: SB-3030"},
    },
    "Turin": {
        "min_tcb": {"bootloader": 1, "tee": 1, "snp": 1, "microcode": 1},
        "required_mitigation_bits": 0,
        "platform_info_required_bits": 0,
        "platform_info_forbidden_bits": 0,
    },
}


def _group(name, version="1"):
    return {
        "version": version,
        "hardware": [{"name": name, "expected_gpus": [], "gpu_count": 0}],
    }


def _write_document(path, document):
    path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    return path


def test_platform_baselines_pass_through_unchanged(tmp_path):
    """The renderer loads a document carrying the optional platform_baselines section and
    re-emits it unchanged after a merge."""
    source = _write_document(
        tmp_path / "tee_measurements.yaml",
        {
            "measurements": [_group("retained"), _group("replaced", "old")],
            "revoked_measurements": ["retired"],
            "platform_baselines": copy.deepcopy(PLATFORM_BASELINES),
        },
    )
    existing = renderer.load_measurement_document(source)
    merged = renderer.merge_document(existing, [_group("replaced", "new")])
    assert merged["platform_baselines"] == PLATFORM_BASELINES
    assert merged["platform_baselines"] is not existing["platform_baselines"]
    output = tmp_path / "rendered.yaml"
    renderer.write_yaml_atomic(output, merged)
    rendered = renderer.load_measurement_document(output)
    assert list(rendered) == [
        "measurements",
        "revoked_measurements",
        "platform_baselines",
    ]
    assert rendered["platform_baselines"] == PLATFORM_BASELINES
    assert [group["version"] for group in rendered["measurements"]] == ["1", "new"]
    assert rendered["revoked_measurements"] == ["retired"]


def test_document_keys_stay_exact_otherwise(tmp_path):
    plain = _write_document(
        tmp_path / "plain.yaml",
        {"measurements": [_group("retained")], "revoked_measurements": []},
    )
    merged = renderer.merge_document(
        renderer.load_measurement_document(plain), [_group("new")]
    )
    assert list(merged) == ["measurements", "revoked_measurements"]
    for extra in ("platform_baseline", "comment"):
        document = {
            "measurements": [],
            "revoked_measurements": [],
            extra: copy.deepcopy(PLATFORM_BASELINES),
        }
        with pytest.raises(ValueError, match="plus the optional platform_baselines"):
            renderer.load_measurement_document(
                _write_document(tmp_path / f"{extra}.yaml", document)
            )
    with pytest.raises(ValueError, match="plus the optional platform_baselines"):
        renderer.load_measurement_document(
            _write_document(tmp_path / "missing.yaml", {"measurements": []})
        )
    with pytest.raises(ValueError, match="platform_baselines must be a mapping"):
        renderer.load_measurement_document(
            _write_document(
                tmp_path / "list.yaml",
                {
                    "measurements": [],
                    "revoked_measurements": [],
                    "platform_baselines": ["Genoa"],
                },
            )
        )


@pytest.mark.parametrize(
    ("provider", "tee_type"),
    [
        ("gcp", "tdx"),
        ("bare-metal", "tdx"),
        ("gcp", "sev-snp"),
        ("bare-metal", "sev-snp"),
    ],
)
def test_render_refuses_raw_slot_evidence(tmp_path, provider, tee_type):
    """Evidence whose quote binds the raw nonce comes
    from an untagged image and is refused; the tagged capture of the same image
    loads."""
    tagged = _evidence(0, provider, tee_type)
    path = tmp_path / "tagged.json"
    path.write_bytes(renderer.PROVENANCE.canonical_bytes(tagged))
    renderer.load_evidence(path)
    raw = _evidence(0, provider, tee_type, raw=True)
    path = tmp_path / "untagged.json"
    path.write_bytes(renderer.PROVENANCE.canonical_bytes(raw))
    with pytest.raises(ValueError, match="an image that does not bind the tag"):
        renderer.load_evidence(path)


def test_evidence_tampering_fails_closed(tmp_path):
    document = _evidence(0, "gcp", "tdx")
    document["capture"]["raw"]["quote_sha256"] = "0" * 64
    path = tmp_path / "tampered.json"
    path.write_bytes(renderer.PROVENANCE.canonical_bytes(document))
    with pytest.raises(ValueError, match="hash mismatch"):
        renderer.load_evidence(path)


def test_evidence_rejects_incomplete_revocation_and_cross_instance_identity(tmp_path):
    document = _evidence(0, "gcp", "sev-snp")
    del document["verification"]["revocation_status"]["google_gce_ak"]
    path = tmp_path / "incomplete-revocation.json"
    path.write_bytes(renderer.PROVENANCE.canonical_bytes(document))
    with pytest.raises(ValueError, match="incomplete or unacceptable"):
        renderer.load_evidence(path)

    document = _evidence(0, "gcp", "sev-snp")
    document["verification"]["gcp_instance_identity"]["instance_id"] += 1
    path = tmp_path / "cross-instance.json"
    path.write_bytes(renderer.PROVENANCE.canonical_bytes(document))
    with pytest.raises(ValueError, match="contradicts the signed GCP receipt"):
        renderer.load_evidence(path)


def _write_canonical_gcp_snp(tmp_path, document, name="evidence.json"):
    """Recompute the raw vTPM quote digest after an edit and write canonical JSON."""
    raw = document["capture"]["raw"]
    raw["vtpm_quote_sha256"] = hashlib.sha256(
        renderer.PROVENANCE.canonical_bytes(raw["vtpm_quote"])
    ).hexdigest()
    path = tmp_path / name
    path.write_bytes(renderer.PROVENANCE.canonical_bytes(document))
    return path


def test_gcp_snp_evidence_quote_carries_pcr0_to_9_with_the_pinned_four():
    document = _evidence(0, "gcp", "sev-snp")
    pcrs = document["capture"]["raw"]["vtpm_quote"]["pcrs"]
    assert list(pcrs) == [str(index) for index in range(10)]
    pinned = document["measurement"]["values"]["vtpm_pcrs"]
    assert list(pinned) == ["4", "7", "8", "9"]
    assert {index: pcrs[index] for index in pinned} == pinned
    unpinned = {index: pcrs[index] for index in ("0", "1", "2", "3", "5", "6")}
    assert not set(unpinned.values()) & set(pinned.values())


@pytest.mark.parametrize("index", ["4", "7", "8", "9"])
def test_gcp_snp_quote_pcr_mismatch_is_refused(tmp_path, index):
    """The signed raw quote's pinned index differs from the sample measurement."""
    document = _evidence(0, "gcp", "sev-snp")
    document["capture"]["raw"]["vtpm_quote"]["pcrs"][index] = "F" * 64
    path = _write_canonical_gcp_snp(tmp_path, document)
    with pytest.raises(ValueError, match="do not match the measurement"):
        renderer.load_evidence(path)


@pytest.mark.parametrize("index", ["4", "7"])
def test_gcp_snp_quote_missing_pinned_pcr_is_refused(tmp_path, index):
    document = _evidence(0, "gcp", "sev-snp")
    del document["capture"]["raw"]["vtpm_quote"]["pcrs"][index]
    path = _write_canonical_gcp_snp(tmp_path, document)
    with pytest.raises(ValueError, match=rf"omits pinned PCR {index}$"):
        renderer.load_evidence(path)


def _sboff_row_samples():
    """Samples over the committed dbg-sboff and var-4 logs (Secure Boot off, described so), which
    differ only in the unpinned PCR1, and a test-local row with their shared PCR4/7/8/9.
    """
    sboff, var4 = _log_quoted("gcpred-snp-dbg-sboff"), _log_quoted("gcpred-snp-var-4")
    assert [key for key in sboff if sboff[key] != var4[key]] == ["1"]
    provenance = _provenance("gcp", "sev-snp")
    row = provenance["measurements"][0]
    row["values"]["vtpm_pcrs"] = {key: sboff[key] for key in ("4", "7", "8", "9")}
    samples = []
    for index, log_name in enumerate(
        ("gcpred-snp-dbg-sboff", "gcpred-snp-var-4", "gcpred-snp-dbg-sboff")
    ):
        sample = _evidence(index, "gcp", "sev-snp", log_name=log_name)
        sample["measurement"] = copy.deepcopy(row)
        samples.append(sample)
    return provenance, samples


def test_gcp_snp_quote_unpinned_pcrs_are_not_compared(tmp_path):
    """The unpinned registers are not compared with the row (the log replays to them all)."""
    provenance, samples = _sboff_row_samples()
    for index, sample in enumerate(samples):
        path = _write_canonical_gcp_snp(tmp_path, sample, name=f"sample-{index}.json")
        assert renderer.load_evidence(path) == sample
    (group,) = renderer.build_groups(provenance, _close(provenance, samples))
    assert group["vtpm_pcrs"] == provenance["measurements"][0]["values"]["vtpm_pcrs"]
    assert group["hardware"][0]["description"].endswith(
        "Secure Boot off. Sampled builds: a315a01700000000."
    )


def test_gcp_snp_sample_whose_pcr0_is_not_its_builds_statement_is_refused():
    """At close: the sample's MEASUREMENT indexes an SVN-3 build, its log states SVN 2."""
    provenance = _provenance("gcp", "sev-snp")
    samples = [_evidence(index, "gcp", "sev-snp") for index in range(2)]
    samples.append(_evidence(2, "gcp", "sev-snp", build="svn3"))
    with pytest.raises(ValueError, match="its PCR0 is not its build's SVN statement"):
        _close(provenance, samples)


def test_gcp_snp_sample_pcr_differing_from_provenance_is_refused(tmp_path):
    """A sample over another committed log (dbg-sboff: its PCR4/PCR7 differ from the helper's
    dbg-sbon row; its measurement that log's four; described Secure Boot off) is a valid sample
    on its own but cannot close over the signed provenance row."""
    provenance = _provenance("gcp", "sev-snp")
    samples = [_evidence(position, "gcp", "sev-snp") for position in range(2)]
    changed = _evidence(2, "gcp", "sev-snp", log_name="gcpred-snp-dbg-sboff")
    sboff = _log_quoted("gcpred-snp-dbg-sboff")
    changed["measurement"]["values"]["vtpm_pcrs"] = {
        key: sboff[key] for key in ("4", "7", "8", "9")
    }
    for key in ("4", "7"):
        assert sboff[key] != GCP_SNP_PINNED_PCRS[key]
    samples.append(changed)
    path = _write_canonical_gcp_snp(tmp_path, changed)
    assert renderer.load_evidence(path) == changed
    with pytest.raises(ValueError, match="does not close over provenance"):
        _close(provenance, samples)


def test_detached_signature_failure_is_fatal(tmp_path, monkeypatch):
    payload = tmp_path / "payload.json"
    signature = tmp_path / "payload.sig"
    public_key = tmp_path / "cosign.pub"
    for path in (payload, signature, public_key):
        path.write_text("fixture")

    class Result:
        returncode = 1
        stderr = "invalid signature"
        stdout = ""

    monkeypatch.setattr(renderer.subprocess, "run", lambda *args, **kwargs: Result())
    with pytest.raises(ValueError, match="cosign rejected"):
        renderer.verify_signature(
            payload,
            signature,
            public_key,
            cosign_binary="cosign",
            what="capture evidence",
        )


def test_renderer_cli_verifies_both_signature_classes_before_writing(
    tmp_path, monkeypatch
):
    provenance = tmp_path / "provenance.json"
    provenance_signature = tmp_path / "provenance.sig"
    evidence = tmp_path / "evidence.json"
    evidence_signature = tmp_path / "evidence.sig"
    public_key = tmp_path / "cosign.pub"
    source = tmp_path / "source.yaml"
    output = tmp_path / "output.yaml"
    source.write_text("measurements: []\nrevoked_measurements: []\n")
    verified = []

    def verify(payload, signature, key, *, cosign_binary, what):
        verified.append((payload, signature, key, cosign_binary, what))

    provenance_document = _provenance("gcp", "tdx")
    evidence_document = _evidence(0, "gcp", "tdx")
    prediction = tmp_path / "prediction.json"
    prediction.write_bytes(_canonical(_gcp_prediction("tdx")))
    index = tmp_path / "gce-firmware-index.json"
    index.write_bytes(_canonical(_gcp_index()))
    group = {
        "version": "fixture",
        "hardware": [{"name": "fixture", "expected_gpus": [], "gpu_count": 0}],
    }
    monkeypatch.setattr(renderer, "verify_signature", verify)
    monkeypatch.setattr(
        renderer.PROVENANCE,
        "load_cpu_provenance",
        lambda _path: provenance_document,
    )
    monkeypatch.setattr(renderer, "load_evidence", lambda _path: evidence_document)
    monkeypatch.setattr(renderer, "close_evidence", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(renderer, "build_groups", lambda *_args, **_kwargs: [group])

    assert (
        renderer.main(
            [
                "render-tee-measurements.py",
                "--provenance",
                str(provenance),
                "--provenance-signature",
                str(provenance_signature),
                "--evidence",
                str(evidence),
                "--evidence-signature",
                str(evidence_signature),
                "--public-key",
                str(public_key),
                "--cosign-binary",
                "cosign-fixture",
                "--prediction",
                str(prediction),
                "--gce-firmware-index",
                str(index),
                "--input",
                str(source),
                "--output",
                str(output),
            ]
        )
        == 0
    )
    assert [item[-1] for item in verified] == ["image provenance", "capture evidence"]
    assert all(item[2] == public_key for item in verified)
    assert renderer.load_measurement_document(output)["measurements"] == [group]


def test_capture_evidence_verifies_under_its_own_signer_key(tmp_path, monkeypatch):
    """--evidence-public-key: captures verify under the capture signer's key and the
    provenance under --public-key (a site signs captures with a capture-signer key,
    never the provenance key)."""
    provenance = tmp_path / "provenance.json"
    provenance_signature = tmp_path / "provenance.sig"
    evidence = tmp_path / "evidence.json"
    evidence_signature = tmp_path / "evidence.sig"
    public_key = tmp_path / "provenance.pub"
    evidence_key = tmp_path / "capture-signer.pub"
    source = tmp_path / "source.yaml"
    output = tmp_path / "output.yaml"
    source.write_text("measurements: []\nrevoked_measurements: []\n")
    verified = []

    def verify(payload, signature, key, *, cosign_binary, what):
        verified.append((payload, key, what))

    prediction = tmp_path / "prediction.json"
    prediction.write_bytes(_canonical(_gcp_prediction("tdx")))
    index = tmp_path / "gce-firmware-index.json"
    index.write_bytes(_canonical(_gcp_index()))
    group = {
        "version": "fixture",
        "hardware": [{"name": "fixture", "expected_gpus": [], "gpu_count": 0}],
    }
    monkeypatch.setattr(renderer, "verify_signature", verify)
    monkeypatch.setattr(
        renderer.PROVENANCE,
        "load_cpu_provenance",
        lambda _path: _provenance("gcp", "tdx"),
    )
    monkeypatch.setattr(
        renderer, "load_evidence", lambda _path: _evidence(0, "gcp", "tdx")
    )
    monkeypatch.setattr(renderer, "close_evidence", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(renderer, "build_groups", lambda *_args, **_kwargs: [group])

    argv = [
        "render-tee-measurements.py",
        f"--provenance={provenance}",
        f"--provenance-signature={provenance_signature}",
        f"--evidence={evidence}",
        f"--evidence-signature={evidence_signature}",
        f"--public-key={public_key}",
        f"--evidence-public-key={evidence_key}",
        f"--prediction={prediction}",
        f"--gce-firmware-index={index}",
        f"--input={source}",
        f"--output={output}",
    ]
    assert renderer.main(argv) == 0
    assert verified == [
        (provenance, public_key, "image provenance"),
        (evidence, evidence_key, "capture evidence"),
    ]


def test_a_capture_signed_with_another_key_is_refused(tmp_path):
    """verify_signature runs cosign with the key it is given: a capture signed with
    the capture signer's key does not verify under the provenance key."""
    payload = tmp_path / "evidence.json"
    signature = tmp_path / "evidence.sig"
    key = tmp_path / "provenance.pub"
    for path in (payload, signature, key):
        path.write_text("x")
    cosign = tmp_path / "cosign"
    cosign.write_text(
        "#!/bin/sh\n"
        'while [ $# -gt 0 ]; do [ "$1" = --key ] && { shift; k=$1; }; shift; done\n'
        "case \"$k\" in *capture-signer.pub) exit 0;; *) echo 'invalid signature' >&2; exit 1;; esac\n"
    )
    cosign.chmod(0o755)
    with pytest.raises(ValueError, match="cosign rejected capture evidence"):
        renderer.verify_signature(
            payload, signature, key, cosign_binary=str(cosign), what="capture evidence"
        )
    other = tmp_path / "capture-signer.pub"
    other.write_text("x")
    renderer.verify_signature(
        payload, signature, other, cosign_binary=str(cosign), what="capture evidence"
    )


def _render_with_stub_cosign(
    tmp_path, monkeypatch, *, evidence_signed_by, evidence_key_name
):
    """main() with the real verify_signature over a cosign stub that accepts a signature only
    when its content names the --key file (a stand-in for which key signed it)."""
    provenance = tmp_path / "provenance.json"
    evidence = tmp_path / "evidence.json"
    for path in (provenance, evidence):
        path.write_text("{}")
    (tmp_path / "provenance.sig").write_text("provenance.pub")
    (tmp_path / "evidence.sig").write_text(evidence_signed_by)
    (tmp_path / "provenance.pub").write_text("k")
    source = tmp_path / "source.yaml"
    source.write_text("measurements: []\nrevoked_measurements: []\n")
    cosign = tmp_path / "cosign"
    cosign.write_text(
        "#!/bin/sh\n"
        'while [ $# -gt 1 ]; do case "$1" in --key) k=$2;; --signature) s=$2;; esac; shift; done\n'
        '[ "$(cat "$s")" = "$(basename "$k")" ] || { echo "invalid signature" >&2; exit 1; }\n'
    )
    cosign.chmod(0o755)
    monkeypatch.setattr(
        renderer.PROVENANCE,
        "load_cpu_provenance",
        lambda _path: _provenance("gcp", "tdx"),
    )
    monkeypatch.setattr(renderer, "load_gcp_inputs", lambda *_args: None)
    monkeypatch.setattr(
        renderer, "load_evidence", lambda _path: _evidence(0, "gcp", "tdx")
    )
    monkeypatch.setattr(renderer, "close_evidence", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(renderer, "build_groups", lambda *_args, **_kwargs: [])
    return renderer.main(
        [
            "render-tee-measurements.py",
            f"--provenance={provenance}",
            f"--provenance-signature={tmp_path / 'provenance.sig'}",
            f"--evidence={evidence}",
            f"--evidence-signature={tmp_path / 'evidence.sig'}",
            f"--public-key={tmp_path / 'provenance.pub'}",
            f"--evidence-public-key={tmp_path / evidence_key_name}",
            f"--cosign-binary={cosign}",
            f"--input={source}",
            f"--output={tmp_path / 'output.yaml'}",
        ]
    )


def test_a_capture_signed_only_with_the_provenance_key_is_refused(
    tmp_path, monkeypatch, capsys
):
    """With --evidence-public-key, a capture signed with the provenance key does not
    verify: there is no fallback to --public-key."""
    (tmp_path / "capture-signer.pub").write_text("k")
    with pytest.raises(SystemExit):
        _render_with_stub_cosign(
            tmp_path,
            monkeypatch,
            evidence_signed_by="provenance.pub",
            evidence_key_name="capture-signer.pub",
        )
    assert "cosign rejected capture evidence" in capsys.readouterr().err
    assert not (tmp_path / "output.yaml").exists()


def test_a_missing_evidence_public_key_file_is_refused(tmp_path, monkeypatch, capsys):
    with pytest.raises(SystemExit):
        _render_with_stub_cosign(
            tmp_path,
            monkeypatch,
            evidence_signed_by="capture-signer.pub",
            evidence_key_name="capture-signer.pub",
        )
    assert (
        "trusted capture evidence public key must be a regular non-symlink file"
        in capsys.readouterr().err
    )
    assert not (tmp_path / "output.yaml").exists()


def test_a_capture_signed_with_the_evidence_key_renders(tmp_path, monkeypatch):
    (tmp_path / "capture-signer.pub").write_text("k")
    assert (
        _render_with_stub_cosign(
            tmp_path,
            monkeypatch,
            evidence_signed_by="capture-signer.pub",
            evidence_key_name="capture-signer.pub",
        )
        == 0
    )


def test_the_renderer_refuses_an_rtmr0_variant_flag(tmp_path, capsys):
    """--accept-gcp-rtmr0-variant is refused by argparse."""
    with pytest.raises(SystemExit):
        renderer.main(
            [
                "render-tee-measurements.py",
                "--provenance=p",
                "--provenance-signature=s",
                "--evidence=e",
                "--evidence-signature=es",
                "--public-key=k",
                "--input=i",
                "--output=o",
                "--accept-gcp-rtmr0-variant",
                "9" * 96,
            ]
        )
    assert "unrecognized arguments" in capsys.readouterr().err
    assert not [name for name in vars(renderer) if "rtmr0_variant" in name]


def test_shared_validator_contract_fixture_is_exact_renderer_output():
    fixture = json.loads(API_CONTRACT_FIXTURE.read_text())
    assert fixture["schema_version"] == 1
    dimensions = {
        "model-a-tdx-chute": ("gcp", "tdx", False, "chute"),
        "model-a-tdx-storage": ("gcp", "tdx", False, "storage"),
        "model-a-sev-snp-chute": ("gcp", "sev-snp", False, "chute"),
        "model-a-sev-snp-storage": ("gcp", "sev-snp", False, "storage"),
        "model-b-tdx-chute": ("bare-metal", "tdx", True, "chute"),
        "model-b-tdx-storage": ("bare-metal", "tdx", True, "storage"),
        "model-b-sev-snp-chute": ("bare-metal", "sev-snp", False, "chute"),
        "model-b-sev-snp-storage": (
            "bare-metal",
            "sev-snp",
            False,
            "storage",
        ),
    }
    assert [case["id"] for case in fixture["cases"]] == list(dimensions)

    for case in fixture["cases"]:
        provider, tee_type, direct, role = dimensions[case["id"]]
        provenance = _provenance(provider, tee_type, direct=direct, role=role)
        samples = [
            _evidence(index, provider, tee_type, direct=direct, role=role)
            for index in range(3)
        ]
        closed = _close(provenance, samples)
        (group,) = renderer.build_groups(provenance, closed)
        assert group == case["group"]

        flattened = {key: value for key, value in group.items() if key != "hardware"}
        flattened.update(group["hardware"][0])
        if direct:
            role_component = "storage-" if role == "storage" else ""
            flattened["version"] = (
                f"{provenance['version']}-{role_component}tdx-"
                f"{flattened['profile_id']}"
            )
        assert flattened == case["expected_flattened"]


# --- read, admission through the signed index, GCP pins -------


def _write(tmp_path, document, name="evidence.json"):
    path = tmp_path / name
    path.write_bytes(renderer.PROVENANCE.canonical_bytes(document))
    return path


@pytest.mark.parametrize("tee_type", ["tdx", "sev-snp"])
def test_gcp_pins_carry_the_firmware_policy_at_group_level(tee_type):
    """Endorsed-form pins: v2 map, gcp_firmware (and, TDX, the template) as group-level keys
    of one group per row with one hardware item carrying the reference literal."""
    provenance = _provenance("gcp", tee_type)
    row = provenance["measurements"][0]
    (group,) = renderer.build_groups(
        provenance,
        _close(provenance, [_evidence(i, "gcp", tee_type) for i in range(3)]),
    )
    assert group["gcp_firmware"] == row["values"]["gcp_firmware"]
    assert group["gcp_firmware"]["acceptance"] == "endorsed"
    (hardware,) = group["hardware"]
    assert "gcp_firmware" not in hardware and "gcp_rtmr0_template" not in hardware
    if tee_type == "tdx":
        assert group["gcp_rtmr0_template"] == TDX_TEMPLATE
        assert hardware["rtmr0"] == _tdx_rtmr0()
        assert group["mrtd"] == row["values"]["mrtd"]
    else:
        assert "gcp_rtmr0_template" not in group
        assert group["vtpm_pcrs"] == GCP_SNP_PINNED_PCRS
        assert hardware["measurement"] == row["values"]["measurement"]
        assert group["gcp_firmware"]["reference_svn"] == 2


@pytest.mark.parametrize("tee_type", ["tdx", "sev-snp"])
def test_a_sample_on_another_indexed_build_closes_and_is_recorded(tee_type):
    """A firmware rollover: a sample on another endorsed build already in the prediction's
    index is a valid cross-check; the pins keep the reference literals; the build is recorded.
    """
    provenance = _provenance("gcp", tee_type)
    samples = [_evidence(0, "gcp", tee_type)] + [
        _evidence(index, "gcp", tee_type, build="other") for index in (1, 2)
    ]
    closed = _close(provenance, samples)
    name = provenance["measurements"][0]["name"]
    other = (OTHER_TDX_BUILD if tee_type == "tdx" else OTHER_SNP_BUILD)["uefi"]
    assert [sample["admitted_build"] for sample in closed[name]] == [
        GCP_FIRMWARE_REFERENCE[tee_type]["uefi_sha384"],
        other,
        other,
    ]
    (group,) = renderer.build_groups(provenance, closed)
    description = group["hardware"][0]["description"]
    assert other[:16] in description
    assert GCP_FIRMWARE_REFERENCE[tee_type]["uefi_sha384"][:16] in description
    reference_row = provenance["measurements"][0]["values"]
    if tee_type == "tdx":
        assert group["mrtd"] == reference_row["mrtd"]
        assert group["hardware"][0]["rtmr0"] == reference_row["runtime_rtmrs"]["RTMR0"]
    else:
        assert group["hardware"][0]["measurement"] == reference_row["measurement"]


@pytest.mark.parametrize("tee_type", ["tdx", "sev-snp"])
def test_a_sample_on_an_unindexed_build_is_refused(tee_type):
    provenance = _provenance("gcp", tee_type)
    samples = [_evidence(index, "gcp", tee_type) for index in range(2)]
    samples.append(_evidence(2, "gcp", tee_type, build="unindexed"))
    with pytest.raises(
        ValueError, match="is on no build of the prediction's firmware index"
    ):
        _close(provenance, samples)


@pytest.mark.parametrize("tee_type", ["tdx", "sev-snp"])
def test_an_exact_row_renders_an_exact_pin_and_admits_only_its_reference_build(
    tee_type,
):
    """The renderer never switches a pin; an exact TDX group carries no
    template and the literal RTMR0; a sample on another indexed build is refused."""
    provenance = _provenance("gcp", tee_type, form="exact")
    samples = [_evidence(index, "gcp", tee_type, form="exact") for index in range(3)]
    (group,) = renderer.build_groups(provenance, _close(provenance, samples))
    assert group["gcp_firmware"]["acceptance"] == "exact"
    if tee_type == "tdx":
        assert "gcp_rtmr0_template" not in group
        assert group["hardware"][0]["rtmr0"] == TDX_EXACT_RTMR0
    other = samples[:2] + [_evidence(2, "gcp", tee_type, form="exact", build="other")]
    with pytest.raises(ValueError, match="exact row's reference build"):
        _close(provenance, other)


def test_an_endorsed_tdx_rtmr0_is_the_template_at_the_admitting_builds_cfv():
    provenance = _provenance("gcp", "tdx")
    sample = _evidence(2, "gcp", "tdx", build="other")
    # The other build's MRTD and CFV with an RTMR0 folded at the reference CFV.
    sample["capture"]["raw"]["gcp_observed"]["rtmr0"] = _tdx_rtmr0()
    samples = [_evidence(index, "gcp", "tdx") for index in range(2)] + [sample]
    with pytest.raises(
        ValueError, match="is on no build of the prediction's firmware index"
    ):
        _close(provenance, samples)


def test_an_endorsed_tdx_row_admits_a_sample_on_an_acpi_variant_host():
    """ACPI host variants: a sample whose RTMR0 is one of the row's signed alternative templates
    (at its build's CFV) closes, and the pin carries the alternatives beside the template and the
    reference literal; without them the same sample is refused."""
    plain = _provenance("gcp", "tdx")
    samples = [_evidence(index, "gcp", "tdx") for index in range(2)]
    samples.append(_evidence(2, "gcp", "tdx", build="acpi-variant"))
    with pytest.raises(
        ValueError, match="is on no build of the prediction's firmware index"
    ):
        _close(plain, samples)
    alternatives = [TDX_ALT_TEMPLATE]
    provenance = _provenance("gcp", "tdx", alternatives=alternatives)
    samples = [
        _evidence(index, "gcp", "tdx", alternatives=alternatives) for index in range(2)
    ]
    samples.append(
        _evidence(2, "gcp", "tdx", build="acpi-variant", alternatives=alternatives)
    )
    closed = _close(provenance, samples)
    (group,) = renderer.build_groups(provenance, closed)
    assert group["gcp_rtmr0_template"] == TDX_TEMPLATE
    assert group["gcp_rtmr0_alternatives"] == [TDX_ALT_TEMPLATE]
    assert group["hardware"][0]["rtmr0"] == _tdx_rtmr0()
    assert "gcp_rtmr0_alternatives" not in group["hardware"][0]
    # a pin without alternatives keeps its shape
    (plain_group,) = renderer.build_groups(
        plain, _close(plain, [_evidence(i, "gcp", "tdx") for i in range(3)])
    )
    assert "gcp_rtmr0_alternatives" not in plain_group
    # a sample on neither the template nor an alternative is refused
    other = samples[:2] + [
        _evidence(2, "gcp", "tdx", build="acpi-unknown", alternatives=alternatives)
    ]
    with pytest.raises(
        ValueError, match="is on no build of the prediction's firmware index"
    ):
        _close(provenance, other)


def test_gcp_close_requires_the_prediction_index_and_only_for_gcp():
    provenance = _provenance("gcp", "tdx")
    samples = [_evidence(index, "gcp", "tdx") for index in range(3)]
    with pytest.raises(ValueError, match="closes only through its prediction's signed"):
        renderer.close_evidence(provenance, samples, minimum_samples=3)
    bare = _provenance("bare-metal", "sev-snp")
    bare_samples = [_evidence(index, "bare-metal", "sev-snp") for index in range(3)]
    with pytest.raises(ValueError, match="closes only through its prediction's signed"):
        renderer.close_evidence(
            bare, bare_samples, minimum_samples=3, gcp=_gcp_inputs("sev-snp")
        )


def test_load_gcp_inputs_binds_the_prediction_and_its_index(tmp_path):
    provenance = _provenance("gcp", "tdx")
    prediction = tmp_path / "prediction.json"
    prediction.write_bytes(_canonical(_gcp_prediction("tdx")))
    index = tmp_path / "index.json"
    index.write_bytes(_canonical(_gcp_index()))
    inputs = renderer.load_gcp_inputs(provenance, prediction, index)
    assert inputs == _gcp_inputs("tdx")
    with pytest.raises(ValueError, match="requires|renders only with --prediction"):
        renderer.load_gcp_inputs(provenance, None, index)
    other = dict(_gcp_prediction("tdx"), rows=[{"vcpus": 4}])
    prediction.write_bytes(_canonical(other))
    with pytest.raises(
        ValueError, match="not the prediction the signed provenance names"
    ):
        renderer.load_gcp_inputs(provenance, prediction, index)
    prediction.write_bytes(_canonical(_gcp_prediction("tdx")))
    changed = _gcp_index()
    changed["valid_until"] = "2031-03-04T20:00:51+00:00"
    index.write_bytes(_canonical(changed))
    with pytest.raises(
        ValueError, match="not the index the prediction was computed over"
    ):
        renderer.load_gcp_inputs(provenance, prediction, index)
    with pytest.raises(ValueError, match="GCP-only"):
        renderer.load_gcp_inputs(_provenance("bare-metal", "sev-snp"), prediction, None)
    assert (
        renderer.load_gcp_inputs(_provenance("bare-metal", "sev-snp"), None, None)
        is None
    )


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (
            lambda vtpm: vtpm.update(event_log=None, event_log_sha256=None),
            "carries no event log",
        ),
        (
            lambda vtpm: vtpm.update(event_log_sha256="0" * 64),
            "event_log hash mismatch",
        ),
        (
            lambda vtpm: vtpm.update(
                event_log=base64.b64encode(_log_bytes("gcpred-snp-dbg-sboff")).decode(),
                event_log_sha256=hashlib.sha256(
                    _log_bytes("gcpred-snp-dbg-sboff")
                ).hexdigest(),
            ),
            "does not replay to the quoted PCR4",
        ),
        (lambda vtpm: vtpm.pop("event_log"), "must contain exactly"),
    ],
    ids=["null-log", "log-digest", "log-not-replaying", "four-or-five-keys"],
)
def test_gcp_snp_vtpm_log_is_read_at_load(tmp_path, mutate, message):
    document = _evidence(0, "gcp", "sev-snp")
    mutate(document["capture"]["raw"]["vtpm_quote"])
    path = _write_canonical_gcp_snp(tmp_path, document)
    with pytest.raises(ValueError, match=message):
        renderer.load_evidence(path)


@pytest.mark.parametrize(
    ("tee_type", "field", "value", "message"),
    [
        ("sev-snp", "scrtm_svn", 3, "S-CRTM version is not gcp_observed.scrtm_svn"),
        ("sev-snp", "pcr0", "F" * 64, "quoted PCR0 is not gcp_observed.pcr0"),
        ("sev-snp", "measurement", "9" * 96, "SNP report does not close"),
        ("tdx", "mrtd", "7" * 96, "quote does not close over measurement"),
        ("tdx", "rtmr0", "8" * 96, "quote does not close over measurement"),
        (
            "tdx",
            "cfv_sha384",
            "0d" * 48,
            "is not the CCEL replay's configuration-volume",
        ),
    ],
)
def test_gcp_observed_must_be_the_raw_artifacts_values(
    tmp_path, tee_type, field, value, message
):
    document = _evidence(0, "gcp", tee_type)
    document["capture"]["raw"]["gcp_observed"][field] = value
    with pytest.raises(ValueError, match=message):
        renderer.load_evidence(_write(tmp_path, document))
    del document["capture"]["raw"]["gcp_observed"]
    with pytest.raises(ValueError, match="must contain exactly"):
        renderer.load_evidence(_write(tmp_path, document, "no-observed.json"))


@pytest.mark.parametrize("tee_type", ["tdx", "sev-snp"])
def test_the_verification_checks_are_required_in_order(tmp_path, tee_type):
    document = _evidence(0, "gcp", tee_type)
    checks = document["verification"]["checks"]
    checks[-1], checks[-2] = checks[-2], checks[-1]
    with pytest.raises(ValueError, match="complete ordered verification set"):
        renderer.load_evidence(_write(tmp_path, document))
    checks.pop()
    with pytest.raises(ValueError, match="complete ordered verification set"):
        renderer.load_evidence(_write(tmp_path, document, "missing.json"))


@pytest.mark.parametrize("tee_type", ["tdx", "sev-snp"])
def test_a_gcp_sample_whose_image_dependent_values_differ_is_refused(
    tmp_path, tee_type
):
    provenance = _provenance("gcp", tee_type)
    samples = [_evidence(index, "gcp", tee_type) for index in range(3)]
    if tee_type == "tdx":
        samples[2]["measurement"]["values"]["runtime_rtmrs"]["RTMR1"] = "8" * 96
        samples[2]["measurement"]["values"]["boot_rtmrs"]["RTMR1"] = "8" * 96
        with pytest.raises(ValueError, match="quote does not close"):
            renderer.load_evidence(_write(tmp_path, samples[2]))
    else:
        samples[2]["measurement"]["values"]["vtpm_pcrs"]["8"] = "F" * 64
        with pytest.raises(ValueError, match="do not match the measurement"):
            renderer.load_evidence(_write_canonical_gcp_snp(tmp_path, samples[2]))
    with pytest.raises(ValueError, match="does not close over provenance"):
        _close(provenance, samples)


@pytest.mark.parametrize("tee_type", ["tdx", "sev-snp"])
def test_the_internal_address_receipt_loads_and_closes(tmp_path, tee_type):
    """A --no-address instance captured on its VPC network."""
    samples = [
        _evidence(index, "gcp", tee_type, address="internal") for index in range(3)
    ]
    receipt = samples[0]["verification"]["gcp_instance"]
    assert receipt["external_ips"] == [] and receipt["internal_ip"] == "10.128.0.7"
    assert receipt["address_kind"] == "internal"
    assert renderer.load_evidence(_write(tmp_path, samples[0])) == samples[0]
    provenance = _provenance("gcp", tee_type)
    renderer.build_groups(provenance, _close(provenance, samples))
    external = _evidence(0, "gcp", tee_type)
    receipt = external["verification"]["gcp_instance"]
    assert receipt["internal_ip"] is None and receipt["address_kind"] == "external"
    assert (
        renderer.load_evidence(_write(tmp_path, external, "external.json")) == external
    )


def _ipv6(receipt):
    receipt["description"]["networkInterfaces"][0]["ipv6AccessConfigs"] = [
        {"externalIpv6": "2600:1900:4000::1"}
    ]


@pytest.mark.parametrize(
    ("address", "mutate", "message"),
    [
        (
            "internal",
            lambda receipt: receipt.update(external_ips=["203.0.113.10"]),
            "internal-form receipt carries no external IP",
        ),
        (
            "internal",
            lambda receipt: receipt["description"]["networkInterfaces"][0].update(
                accessConfigs=[{"natIP": "203.0.113.10"}]
            ),
            "external IPs contradict the receipt",
        ),
        (
            "internal",
            _ipv6,
            "has an external IPv6 address: never an internal-form receipt",
        ),
        (
            "internal",
            lambda receipt: receipt.update(internal_ip="10.128.0.8"),
            "internal_ip is not the description's single networkIP",
        ),
        (
            "external",
            lambda receipt: receipt.update(internal_ip="10.128.0.7"),
            "an external-form receipt carries no internal_ip",
        ),
        (
            "external",
            lambda receipt: receipt.update(address_kind="both"),
            "address_kind must be external or internal",
        ),
        (
            "external",
            lambda receipt: receipt.pop("address_kind"),
            "must contain exactly",
        ),
        ("internal", lambda receipt: receipt.update(extra=1), "must contain exactly"),
    ],
    ids=[
        "internal-with-external-ip",
        "internal-with-nat-ip",
        "internal-with-external-ipv6",
        "internal-ip-not-network-ip",
        "external-with-internal-ip",
        "unknown-kind",
        "missing-key",
        "extra-key",
    ],
)
def test_a_receipt_mixing_the_address_forms_is_refused(
    tmp_path, address, mutate, message
):
    document = _evidence(0, "gcp", "tdx", address=address)
    mutate(document["verification"]["gcp_instance"])
    with pytest.raises(ValueError, match=message):
        renderer.load_evidence(_write(tmp_path, document))


def test_bare_metal_evidence_keeps_its_key_sets(tmp_path):
    for tee_type, direct in (("tdx", True), ("sev-snp", False)):
        document = _evidence(0, "bare-metal", tee_type, direct=direct)
        assert "gcp_observed" not in document["capture"]["raw"]
        assert document["verification"]["gcp_instance"] is None
        assert renderer.load_evidence(_write(tmp_path, document)) == document
        document["capture"]["raw"]["gcp_observed"] = {}
        with pytest.raises(ValueError, match="must contain exactly"):
            renderer.load_evidence(_write(tmp_path, document, "observed.json"))


# --- GCP TDX samples of images with runtime events (chutes-runtime-events/v1) ---


def _with_runtime_events(document, events=None, *, quoted_count=None, serve=None):
    """``document`` (a GCP TDX sample) as an image with runtime events captures it: its agent
    extended the first ``quoted_count`` of ``events(spki)`` (default: all; one agent-ready for
    the sample's TLS key) over the row's boot RTMR3 before the quote, and the sample keeps
    ``serve(log of every event)`` (default: that log)."""
    capture = document["capture"]
    spki = capture["tls_spki_sha256"]
    raw = capture["raw"]
    quoted = copy.deepcopy(document["measurement"]["values"])
    quoted["mrtd"] = raw["gcp_observed"]["mrtd"]
    quoted["runtime_rtmrs"]["RTMR0"] = raw["gcp_observed"]["rtmr0"]
    listed = events(spki) if events else [events_kit.agent_ready(spki)]
    log, registers = events_kit.rtmr3_log(quoted["runtime_rtmrs"]["RTMR3"], listed)
    quoted["runtime_rtmrs"]["RTMR3"] = registers[
        len(listed) if quoted_count is None else quoted_count
    ]
    quote = _tdx_quote(capture["nonce"], spki, quoted)
    raw["quote"] = base64.b64encode(quote).decode()
    raw["quote_sha256"] = hashlib.sha256(quote).hexdigest()
    raw["runtime_event_log"] = serve(log) if serve else log
    return document


def test_gcp_tdx_samples_with_runtime_events_close_over_the_boot_rtmr3(tmp_path):
    """Each sample's quoted RTMR3 is the row's boot value extended by its own agent's events (its
    own TLS key); the samples load, close, and the pin keeps the boot value."""
    provenance = _provenance("gcp", "tdx")
    samples = [
        _with_runtime_events(_evidence(index, "gcp", "tdx")) for index in range(3)
    ]
    boot = provenance["measurements"][0]["values"]["runtime_rtmrs"]["RTMR3"]
    for index, sample in enumerate(samples):
        assert (
            renderer.load_evidence(_write(tmp_path, sample, f"{index}.json")) == sample
        )
        quoted = renderer.parse_quote(
            base64.b64decode(sample["capture"]["raw"]["quote"])
        ).rtmr3
        assert quoted != boot
    (group,) = renderer.build_groups(provenance, _close(provenance, samples))
    assert group["runtime_rtmr3"] == boot


def _altered_event(log):
    event = log["events"][0]
    body = json.loads(base64.b64decode(event["body_b64"]))
    body["server_id"] = "server-2"
    _label, raw, digest = events_kit.entry(event["label"], body)
    event.update(body_b64=base64.b64encode(raw).decode(), digest=digest.hex())
    return log


def _altered_digest(log):
    log["events"][0]["digest"] = "0" * 96
    return log


def _first_event_only(log):
    log["events"] = log["events"][:1]
    return log


@pytest.mark.parametrize(
    ("change", "code"),
    [
        ({"serve": _altered_event}, "event_log_mismatch"),
        ({"serve": _altered_digest}, "event_log_invalid"),
        (
            {"serve": lambda log: {**log, "baseline": "6" * 96}},
            "event_log_baseline",
        ),
        (
            {"events": lambda _spki: [events_kit.agent_ready("cd" * 32)]},
            "agent_key_mismatch",
        ),
        (
            {
                "events": lambda spki: [
                    events_kit.agent_ready(spki),
                    events_kit.agent_ready(spki),
                ],
                "serve": _first_event_only,
            },
            "event_log_mismatch",
        ),
        (
            {
                "events": lambda spki: [
                    events_kit.agent_ready(spki),
                    events_kit.agent_ready(spki),
                ],
                "quoted_count": 1,
            },
            "event_log_mismatch",
        ),
        (
            {
                "events": lambda spki: [
                    events_kit.agent_ready(spki),
                    events_kit.guest_ops(),
                ]
            },
            "guest_ops_seen",
        ),
        (
            {
                "events": lambda spki: [
                    events_kit.teardown(),
                    events_kit.agent_ready(spki),
                ]
            },
            "agent_ready_missing",
        ),
    ],
    ids=[
        "altered-event",
        "altered-digest",
        "other-baseline",
        "other-agent-key",
        "short-of-the-quote",
        "events-past-the-quote",
        "guest-login-before-the-quote",
        "no-agent-ready-first",
    ],
)
def test_a_kept_runtime_events_log_that_does_not_close_is_refused(
    tmp_path, change, code
):
    """The kept log must replay to exactly the quoted RTMR3 (the capture keeps only the events
    the quote covers) under the protocol's rules."""
    document = _with_runtime_events(_evidence(0, "gcp", "tdx"), **change)
    with pytest.raises(
        ValueError,
        match=rf"runtime_event_log does not replay the row's boot RTMR3 to the quoted RTMR3 \({code}",
    ):
        renderer.load_evidence(_write(tmp_path, document))


def test_the_renderer_reads_runtime_event_logs_with_this_trees_module(
    tmp_path, monkeypatch
):
    """A kept log is read only with this tree's guest-common copy of the protocol module."""
    module = Path(renderer._runtime_events().__file__).resolve()
    assert module.is_relative_to(REPO_ROOT / "src" / "chutes-guest-common")
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(renderer, "COMMON_SOURCE", tmp_path / "chutes-guest-common")
    with pytest.raises(
        RuntimeError, match="needs this tree's src/chutes-guest-common, not "
    ):
        renderer._runtime_events()


def test_a_sample_without_a_runtime_events_log_compares_rtmr3_exactly(tmp_path):
    """Without a kept log the quoted RTMR3 must be the row's boot value: a sample whose image
    extended RTMR3 and whose log is missing is refused; one without runtime events loads as
    before. Bare-metal evidence never carries a log."""
    document = _with_runtime_events(_evidence(0, "gcp", "tdx"))
    del document["capture"]["raw"]["runtime_event_log"]
    with pytest.raises(ValueError, match="quote does not close over measurement"):
        renderer.load_evidence(_write(tmp_path, document))
    plain = _evidence(1, "gcp", "tdx")
    assert "runtime_event_log" not in plain["capture"]["raw"]
    assert renderer.load_evidence(_write(tmp_path, plain, "plain.json")) == plain
    bare = _evidence(2, "bare-metal", "tdx", direct=True)
    bare["capture"]["raw"]["runtime_event_log"] = {}
    with pytest.raises(ValueError, match="must contain exactly"):
        renderer.load_evidence(_write(tmp_path, bare, "bare.json"))


# --- a security policy's min_tcb is exactly its model's TCB components ---


def _validate_snp_security(security):
    return renderer._validate_security(
        security, tee_type="sev-snp", provider="bare-metal", path="security"
    )


def test_snp_security_min_tcb_is_exactly_the_pinned_models_components():
    """Turin carries fmc with the four family-19h components; four keys are refused for Turin
    and fmc is refused for a family-19h model."""
    turin = _security("bare-metal", "sev-snp")
    turin["processor_model"] = "Turin"
    turin["min_tcb"] = {"fmc": 1, "bootloader": 1, "tee": 1, "snp": 4, "microcode": 78}
    assert _validate_snp_security(copy.deepcopy(turin))["min_tcb"] == turin["min_tcb"]
    four = copy.deepcopy(turin)
    del four["min_tcb"]["fmc"]
    with pytest.raises(ValueError, match="min_tcb is invalid"):
        _validate_snp_security(four)
    genoa = _security("bare-metal", "sev-snp")
    genoa["processor_model"] = "Genoa"
    assert _validate_snp_security(copy.deepcopy(genoa))["min_tcb"] == genoa["min_tcb"]
    genoa["min_tcb"] = {"fmc": 1, **genoa["min_tcb"]}
    with pytest.raises(ValueError, match="min_tcb is invalid"):
        _validate_snp_security(genoa)


def test_a_bare_metal_siena_sample_is_rendered(tmp_path):
    """AMD Siena: a bare-metal Siena sample with the four family-19h TCB
    components loads; a Siena pin carrying fmc is refused."""
    document = _evidence(0, "bare-metal", "sev-snp", processor_model="Siena")
    assert set(document["security"]["min_tcb"]) == {
        "bootloader",
        "tee",
        "snp",
        "microcode",
    }
    assert renderer.load_evidence(_write(tmp_path, document)) == document
    siena = _security("bare-metal", "sev-snp", processor_model="Siena")
    siena["min_tcb"] = {"fmc": 1, **siena["min_tcb"]}
    with pytest.raises(ValueError, match="min_tcb is invalid"):
        _validate_snp_security(siena)


def test_a_bare_metal_turin_sample_closes_over_its_floor_in_turins_layout(tmp_path):
    """The renderer reads REPORTED_TCB in the pinned model's layout, so a Turin
    sample (five components, fmc in byte 0, snp in byte 3) closes over its floor; a floor one
    above the report in any component does not."""
    document = _evidence(0, "bare-metal", "sev-snp", processor_model="Turin")
    assert document["security"]["min_tcb"] == TURIN_MIN_TCB
    assert renderer.load_evidence(_write(tmp_path, document)) == document
    for component in TURIN_MIN_TCB:
        above = copy.deepcopy(document)
        above["security"]["min_tcb"][component] += 1
        with pytest.raises(
            ValueError, match="does not close over measurement/security/TLS"
        ):
            renderer.load_evidence(_write(tmp_path, above, f"{component}.json"))


def test_fewer_than_three_samples_close_only_when_the_caller_admits_them():
    """The three-cold-boot floor holds unless the caller passes single_boot_ok (the qualification
    bundle's --minimum-samples); zero is never admitted."""
    provenance = _provenance("bare-metal", "tdx")
    one = [_evidence(0, "bare-metal", "tdx")]
    with pytest.raises(ValueError, match="three-cold-boot gate"):
        renderer.close_evidence(provenance, one, minimum_samples=1)
    with pytest.raises(ValueError, match="three-cold-boot gate"):
        renderer.close_evidence(provenance, one, minimum_samples=0, single_boot_ok=True)
    closed = renderer.close_evidence(
        provenance, one, minimum_samples=1, single_boot_ok=True
    )
    assert sum(len(samples) for samples in closed.values()) == 1
    with pytest.raises(ValueError, match="requires at least 2"):
        renderer.close_evidence(provenance, one, minimum_samples=2, single_boot_ok=True)


def test_the_renderer_command_line_keeps_three_samples():
    parser_source = (REPO_ROOT / "guest-tools/scripts/render-tee-measurements.py").read_text()
    assert "single_boot_ok=" not in parser_source.split("def main", 1)[-1]
