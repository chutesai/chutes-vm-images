import argparse
import asyncio
import base64
import copy
import hashlib
import importlib.util
import json
import struct
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import runtime_events_testkit as events_kit
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID
from chutes_guest_common.report_data_tags import PUBLIC_QUOTE_TAG

from chutes_guest_services.providers.base import tagged_report_data_slot, vtpm_qualifying_data

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "guest-tools/scripts/gcp-capture-measurements.py"
IMAGE_SHA256 = "b" * 64
NONCE = "1" * 64
# The report_data slot an image's /tdx/quote and /snp/report bind for NONCE:
# sha256(public-quote tag || nonce).
TAGGED_SLOT = tagged_report_data_slot(PUBLIC_QUOTE_TAG, NONCE)
# The guest quoter selects PCR0-9; distinct upper-case digests per index.
QUOTED_PCRS = {str(index): "0123456789ABCDEF"[index + 3] * 64 for index in range(10)}
# GCP SEV-SNP captures replay a committed vTPM log;
# the instance description has Secure Boot on, so the Secure-Boot-on log.
VTPM_LOGS = REPO_ROOT / "tests/fixtures/gcp_vtpm_logs"
SNP_LOG = "gcpred-snp-dbg-sbon"
GCE_PCR0_SVN2_SNP = "50597A27846E91D025EEF597ABBC89F72BFF9AF849094DB97B0684D8BC4C515E"
# A consistent TDX (template, CFV, RTMR0) triple: a test-local template whose fold the
# helper computes, the CCEL's configuration-volume digest and the quoted RTMR0.
TDX_TEMPLATE = {
    "profile_id": "tdx-c3-standard-4",
    "profile_sha256": "a" * 64,
    "before_cfv": "B0" * 48,
    "after_cfv": ["A1" * 48, "A2" * 48],
}
TDX_CFV = "cf" * 48
# The predicted RTMR1/RTMR2 event lists the stubbed CCEL replay carries (type, sha384).
TDX_PREDICTED_EVENTS = {
    "RTMR1": [
        {"type": 0x80000007, "digest": "11" * 48, "what": "Calling EFI Application"},
        {"type": 0x00000004, "digest": "12" * 48, "what": "separator"},
        {"type": 0x80000003, "digest": "13" * 48, "what": "shim"},
    ],
    "RTMR2": [
        {"type": 0x0000000D, "digest": "21" * 48, "what": "grub_cmd: set timeout=0"},
        {"type": 0x0000000D, "digest": "22" * 48, "what": "kernel_cmdline: ..."},
    ],
}


def _load_script():
    spec = importlib.util.spec_from_file_location("gcp_capture_measurements", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


capture = _load_script()


def _certificate():
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "capture")])
    now = datetime.now(timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(1)
        .not_valid_before(now - timedelta(minutes=1))
        .not_valid_after(now + timedelta(days=1))
        .sign(key, hashes.SHA256())
    )
    der = cert.public_bytes(serialization.Encoding.DER)
    spki = cert.public_key().public_bytes(
        serialization.Encoding.DER,
        serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    return der, hashlib.sha256(spki).hexdigest()


def _instance_description(tee_type="tdx", *, secure_boot=True):
    confidential_type = "TDX" if tee_type == "tdx" else "SEV_SNP"
    machine_type = "c3-standard-4" if tee_type == "tdx" else "n2d-standard-2"
    description = {
        "name": "model-a",
        "id": "123",
        "selfLink": "https://compute.googleapis.com/compute/v1/projects/project/zones/us-central1-a/instances/model-a",
        "zone": "https://compute.googleapis.com/compute/v1/projects/project/zones/us-central1-a",
        "machineType": (
            "https://compute.googleapis.com/compute/v1/projects/project/zones/us-central1-a/machineTypes/"
            + machine_type
        ),
        "status": "RUNNING",
        "confidentialInstanceConfig": {"confidentialInstanceType": confidential_type},
        "scheduling": {"onHostMaintenance": "TERMINATE"},
        "networkInterfaces": [{"accessConfigs": [{"natIP": "203.0.113.10"}]}],
        "disks": [
            {
                "boot": True,
                "deviceName": "boot",
                "interface": "NVME",
                "mode": "READ_WRITE",
                "type": "PERSISTENT",
            }
        ],
    }
    if tee_type == "sev-snp":
        description["shieldedInstanceConfig"] = {
            "enableSecureBoot": secure_boot,
            "enableVtpm": True,
            "enableIntegrityMonitoring": True,
        }
    return description


def _tdx_rtmr0() -> str:
    return capture.GCP_MODEL.evaluate_rtmr0_template(TDX_TEMPLATE, TDX_CFV)


def _gcp_args(tmp_path, *, tee_type="tdx", secure_boot=True):
    description = tmp_path / "instance.json"
    description.write_text(
        json.dumps(_instance_description(tee_type, secure_boot=secure_boot))
    )
    key = tmp_path / "capture.key"
    key.write_text("external-key-fixture")
    key.chmod(0o600)
    return argparse.Namespace(
        host="203.0.113.10",
        port=8443,
        timeout=30.0,
        tee_type=tee_type,
        role="chute",
        version="1.11.0",
        vcpus=4 if tee_type == "tdx" else 2,
        image_sha256=IMAGE_SHA256,
        measurement_name=None,
        rc=False,
        expected_runtime_rtmr3_file=None,
        processor_model="Milan" if tee_type == "sev-snp" else None,
        snp_policy="0x30000" if tee_type == "sev-snp" else None,
        min_tcb=(
            {"bootloader": 7, "tee": 0, "snp": 23, "microcode": 72}
            if tee_type == "sev-snp"
            else None
        ),
        expected_vmpl=0 if tee_type == "sev-snp" else None,
        id_key_digest=None,
        vtpm_security_flag=(
            [("2", True), ("3", False), ("4", False), ("5", False)]
            if tee_type == "sev-snp"
            else None
        ),
        instance_description=description,
        expected_project_id="project",
        expected_zone="us-central1-a",
        expected_instance_name="model-a",
        expected_instance_id=123,
        expected_machine_type=(
            "c3-standard-4" if tee_type == "tdx" else "n2d-standard-2"
        ),
        expected_external_ip="203.0.113.10",
        expected_internal_ip=None,
        allow_secure_boot_off=False,
        provenance=tmp_path / "provenance.json",
        provenance_signature=tmp_path / "provenance.json.sig",
        public_key=tmp_path / "cosign.pub",
        prediction=tmp_path / "prediction.json",
        measurements_output=tmp_path / "measurements.json",
        evidence_output=tmp_path / "evidence.json",
        signature_output=tmp_path / "evidence.sig",
        signing_key=key,
        cosign_binary="cosign",
    )


def _tdx_values():
    """RTMR0 is the test-local template's fold at TDX_CFV (an endorsed row's value)."""
    rtmr0 = _tdx_rtmr0()
    return {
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


def _tdx_row(form="endorsed", values=None):
    """A signed GCP TDX provenance row: an endorsed row carries the template; an exact row
    carries none and keeps its free literal RTMR0."""
    values = dict(values or _tdx_values())
    if form == "exact":
        boot = {**values["boot_rtmrs"], "RTMR0": "2" * 96}
        values.update(
            boot_rtmrs=boot,
            runtime_rtmrs={**values["runtime_rtmrs"], "RTMR0": "2" * 96},
        )
        values["gcp_firmware"] = {"acceptance": "exact", "min_svn": 2}
    else:
        values["gcp_firmware"] = {"acceptance": "endorsed", "min_svn": 2}
        values["gcp_rtmr0_template"] = dict(TDX_TEMPLATE)
    return {"name": "cpu-gcp-tdx-1.11.0-4vcpu", "vcpus": 4, "values": values}


def _tdx_prediction(events=None):
    return {
        "schema": capture.GCP_PREDICTION_SCHEMA,
        "tee_type": "tdx",
        "rows": [
            {
                "vcpus": 4,
                "machine_type": "c3-standard-4",
                "rtmr0_template": dict(TDX_TEMPLATE),
                "rtmr0_reference": _tdx_rtmr0(),
                "rtmr1": "3" * 96,
                "rtmr2": "4" * 96,
                "rtmr3": "5" * 96,
            }
        ],
        "events": events
        or {key: list(value) for key, value in TDX_PREDICTED_EVENTS.items()},
    }


def _tdx_replay(values, *, cfv=TDX_CFV, events=None):
    """The stubbed CCEL replay document: the Spec ID record, RTMR0's TD HOB and its
    configuration-volume event, then the predicted RTMR1/RTMR2 lists."""
    listed = [
        {"offset": 0, "mr_index": 0, "event_type": 3, "sha384": None, "data_hex": ""},
        {
            "offset": 1,
            "mr_index": 1,
            "event_type": 0x8000000B,
            "sha384": "AB" * 48,
            "data_hex": "",
        },
        {
            "offset": 2,
            "mr_index": 1,
            "event_type": 0x8000000A,
            "sha384": cfv.upper(),
            "data_hex": "",
        },
    ]
    predicted = events or TDX_PREDICTED_EVENTS
    for mr_index, register in ((2, "RTMR1"), (3, "RTMR2")):
        listed.extend(
            {
                "offset": 10 * mr_index + index,
                "mr_index": mr_index,
                "event_type": item["type"],
                "sha384": item["digest"],
                "data_hex": "",
            }
            for index, item in enumerate(predicted[register])
        )
    return {"events": listed, "replayed_rtmrs": dict(values["boot_rtmrs"])}


def _http_error(path, status=404):
    """The attestation front's error answer (404: a route the image does not serve)."""
    request = httpx.Request("GET", f"https://203.0.113.10:8443/{path}")
    return httpx.HTTPStatusError(
        f"HTTP {status}",
        request=request,
        response=httpx.Response(status, request=request),
    )


def _tdx_quote(nonce, spki, values):
    signature = bytes(range(64))
    quote = bytearray(636 + len(signature))
    struct.pack_into("<HHI16s20s", quote, 0, 4, 2, 0x81, bytes(16), bytes(20))
    report = memoryview(quote)[48:632]
    report[136:184] = bytes.fromhex(values["mrtd"])
    for index, field in enumerate(("RTMR0", "RTMR1", "RTMR2", "RTMR3")):
        start = 328 + index * 48
        report[start : start + 48] = bytes.fromhex(values["runtime_rtmrs"][field])
    report[520:584] = bytes.fromhex(nonce + spki)
    struct.pack_into("<I", quote, 632, len(signature))
    quote[636:] = signature
    return bytes(quote)


def test_private_capture_key_must_be_external_regular_0600():
    # A configured test temp root on a filesystem that ignores chmod would void the mode
    # checks, so the key is written under /tmp, a POSIX filesystem like the tool's own.
    with tempfile.TemporaryDirectory(
        prefix="guest-capture-key-", dir="/tmp"
    ) as directory:
        root = Path(directory)
        key = root / "capture.key"
        key.write_text("fixture")
        key.chmod(0o644)
        with pytest.raises(ValueError, match="0600"):
            capture._require_private_key(key)
        key.chmod(0o600)
        capture._require_private_key(key)
        link = root / "capture.link"
        link.symlink_to(key)
        with pytest.raises(ValueError, match="regular non-symlink"):
            capture._require_private_key(link)


def test_gcp_instance_receipt_requires_exact_live_vm_and_capture_address(tmp_path):
    args = _gcp_args(tmp_path)
    receipt = capture._load_gcp_instance(args, "gcp")
    assert receipt["instance_id"] == 123
    assert receipt["external_ips"] == [args.host]

    args.expected_instance_id = None
    with pytest.raises(ValueError, match="positive --expected-instance-id"):
        capture._load_gcp_instance(args, "gcp")
    args.expected_instance_id = 123
    args.host = "203.0.113.11"
    with pytest.raises(ValueError, match="same exact address"):
        capture._load_gcp_instance(args, "gcp")


def test_baremetal_adapter_requires_signed_matching_provenance(tmp_path, monkeypatch):
    provenance_path = tmp_path / "provenance.json"
    signature_path = tmp_path / "provenance.sig"
    public_key = tmp_path / "cosign.pub"
    row = {
        "name": "cpu-baremetal-tdx-1.11.0-4vcpu-16g",
        "profile_id": "4vcpu-16g",
        "vcpus": 4,
        "memory_mib": 16384,
        "values": _tdx_values(),
    }
    provenance = {
        "provider": "bare-metal",
        "tee_type": "tdx",
        "measurements": [row],
    }
    verified = []
    monkeypatch.setattr(
        capture,
        "_verify_signature",
        lambda *args, **kwargs: verified.append((args, kwargs)),
    )
    monkeypatch.setattr(
        capture.PROVENANCE,
        "load_cpu_provenance",
        lambda _path: provenance,
    )
    args = SimpleNamespace(
        provenance=provenance_path,
        provenance_signature=signature_path,
        public_key=public_key,
        cosign_binary="cosign",
        tee_type="tdx",
        measurement_name=row["name"],
    )
    assert capture._load_baremetal_provenance(args) == (provenance, row)
    assert len(verified) == 1

    args.measurement_name = "cpu-baremetal-tdx-1.11.0-unknown"
    with pytest.raises(ValueError, match="absent or duplicated"):
        capture._load_baremetal_provenance(args)


def test_tdx_capture_requires_dcap_channel_binding_ccel_and_offline_rtmr3(
    tmp_path, monkeypatch
):
    _der, spki = _certificate()
    values = _tdx_values()
    quote = _tdx_quote(TAGGED_SLOT, spki, values)
    event_log = b"verified-ccel"
    platform = {
        "dmi_tables": {
            "data": base64.b64encode(b"dmi_tables").decode(),
            "sha256": hashlib.sha256(b"dmi_tables").hexdigest(),
        }
    }

    async def fetch_b64(*_args):
        return base64.b64encode(quote).decode()

    async def fetch_json(_host, _port, path, *_args):
        if path == capture.RUNTIME_EVENTS_LOG_PATH:
            raise _http_error(path)
        return {
            "event_log": base64.b64encode(event_log).decode(),
            "sha256": hashlib.sha256(event_log).hexdigest(),
            "platform_files": platform,
        }

    async def verify_quote(_path):
        return {
            "mrtd": values["mrtd"],
            **values["runtime_rtmrs"],
        }

    replay = _tdx_replay(values)
    monkeypatch.setattr(capture.ATTEST_VERIFIER, "_fetch_evidence_b64", fetch_b64)
    monkeypatch.setattr(capture.ATTEST_VERIFIER, "_fetch_evidence_json", fetch_json)
    monkeypatch.setattr(capture, "_verify_tdx_quote", verify_quote)
    monkeypatch.setattr(capture.CCEL, "parse_event_log", lambda _raw: [])
    monkeypatch.setattr(capture.CCEL, "event_document", lambda _events: replay)

    expected_rtmr3 = tmp_path / "runtime.rtmr3"
    expected_rtmr3.write_text(values["runtime_rtmrs"]["RTMR3"])
    args = SimpleNamespace(
        host="203.0.113.10",
        port=8443,
        timeout=30.0,
        expected_runtime_rtmr3_file=expected_rtmr3,
        measurement_name="cpu-gcp-tdx-1.11.0-4vcpu",
        vcpus=4,
        rc=False,
    )
    row = _tdx_row()
    prediction = _tdx_prediction()
    gcp = {"prediction": prediction, "row": prediction["rows"][0]}

    def run(spki_sha256=spki):
        return asyncio.run(
            capture._capture_tdx(
                args,
                provider="gcp",
                nonce=NONCE,
                cert_pem="fixture",
                spki_sha256=spki_sha256,
                expected_measurement=row,
                gcp=gcp,
            )
        )

    measurement, security, evidence = run()
    # The sample's measurement is the signed row; the firmware values it observed
    # (the quote's MRTD and RTMR0, the CCEL's CFV) ride gcp_observed.
    assert measurement == row
    assert evidence["raw"]["gcp_observed"] == {
        "mrtd": values["mrtd"],
        "rtmr0": _tdx_rtmr0(),
        "cfv_sha384": TDX_CFV,
    }
    assert security == {
        "debug": False,
        "rc": False,
        "tcb_status": "UpToDate",
        "advisory_ids": [],
    }
    assert evidence["verification"]["checks"] == [
        "intel_signature",
        "not_debug",
        "quote_consistency",
        "nonce_freshness",
        "channel_binding",
        "ccel_replay",
        "prediction_events",
        "rtmr0_template",
    ]

    with pytest.raises(ValueError, match="nonce/SPKI"):
        run("0" * 64)

    # The optional offline RTMR3 artifact cross-checks the runtime RTMR3.
    expected_rtmr3.write_text("6" * 96)
    with pytest.raises(ValueError, match="offline build artifact"):
        run()
    expected_rtmr3.write_text(values["runtime_rtmrs"]["RTMR3"])

    replay["replayed_rtmrs"]["RTMR0"] = "6" * 96
    with pytest.raises(ValueError, match="CCEL boot replay"):
        run()


def _tdx_capture_harness(monkeypatch, slot):
    """A fake TDX producer whose /tdx/quote binds `slot`; DCAP and CCEL are stubbed."""
    _der, spki = _certificate()
    values = _tdx_values()
    quote = _tdx_quote(slot, spki, values)

    async def fetch_b64(*_args):
        return base64.b64encode(quote).decode()

    async def fetch_json(_host, _port, path, *_args):
        if path == capture.RUNTIME_EVENTS_LOG_PATH:
            raise _http_error(path)
        return {
            "event_log": base64.b64encode(b"ccel").decode(),
            "sha256": hashlib.sha256(b"ccel").hexdigest(),
            "platform_files": {
                "dmi_tables": {
                    "data": base64.b64encode(b"dmi_tables").decode(),
                    "sha256": hashlib.sha256(b"dmi_tables").hexdigest(),
                }
            },
        }

    async def verify_quote(_path):
        return {"mrtd": values["mrtd"], **values["runtime_rtmrs"]}

    monkeypatch.setattr(capture.ATTEST_VERIFIER, "_fetch_evidence_b64", fetch_b64)
    monkeypatch.setattr(capture.ATTEST_VERIFIER, "_fetch_evidence_json", fetch_json)
    monkeypatch.setattr(capture, "_verify_tdx_quote", verify_quote)
    monkeypatch.setattr(capture.CCEL, "parse_event_log", lambda _raw: [])
    replay = _tdx_replay(values)
    monkeypatch.setattr(capture.CCEL, "event_document", lambda _events: replay)
    return spki, values


def _run_tdx_capture(
    spki, values, tmp_path, *, row=None, prediction=None, rtmr3_file=None
):
    """The namespace and the call carry the signed row and its prediction."""
    args = SimpleNamespace(
        host="203.0.113.10",
        port=8443,
        timeout=30.0,
        expected_runtime_rtmr3_file=rtmr3_file,
        measurement_name="cpu-gcp-tdx-1.11.0-4vcpu",
        vcpus=4,
        rc=False,
    )
    prediction = prediction or _tdx_prediction()
    return asyncio.run(
        capture._capture_tdx(
            args,
            provider="gcp",
            nonce=NONCE,
            cert_pem="fixture",
            spki_sha256=spki,
            expected_measurement=row or _tdx_row(values=values),
            gcp={"prediction": prediction, "row": prediction["rows"][0]},
        )
    )


def test_capture_accepts_tagged_public_quote(tmp_path, monkeypatch):
    """An image whose quote binds sha256(public-quote tag || nonce) is captured."""
    spki, values = _tdx_capture_harness(monkeypatch, TAGGED_SLOT)
    measurement, _security, evidence = _run_tdx_capture(spki, values, tmp_path)
    assert measurement == _tdx_row(values=values)
    assert evidence["raw"]["gcp_observed"]["rtmr0"] == values["runtime_rtmrs"]["RTMR0"]
    assert evidence["verification"]["checks"][3] == "nonce_freshness"


def test_capture_refuses_a_raw_nonce_slot_or_an_unbound_slot(tmp_path, monkeypatch):
    """A quote that binds the raw nonce (no public-quote tag) or another slot is refused."""
    spki, values = _tdx_capture_harness(monkeypatch, NONCE)
    with pytest.raises(ValueError, match="binds the RAW nonce, not the tagged public-quote slot"):
        _run_tdx_capture(spki, values, tmp_path)
    spki, values = _tdx_capture_harness(monkeypatch, "d" * 64)
    with pytest.raises(ValueError, match="nonce/SPKI channel binding"):
        _run_tdx_capture(spki, values, tmp_path)


def _snp_log(name=SNP_LOG) -> bytes:
    return (VTPM_LOGS / name / "tpmlog.bin").read_bytes()


def _snp_quoted(name=SNP_LOG) -> dict[str, str]:
    """The log's sysfs PCR0-9 (pcr256.json): the quoted PCRs a genuine sample carries."""
    quoted = json.loads((VTPM_LOGS / name / "pcr256.json").read_text())
    return {str(index): quoted[str(index)].upper() for index in range(10)}


def _snp_listed(name=SNP_LOG, pcr=4) -> list[dict]:
    events = capture.CCEL.parse_event_log(_snp_log(name))
    return [
        {
            "type": event.event_type,
            "digest": event.digests[capture.CCEL.TPM_ALG_SHA256].hex().upper(),
            "what": "",
        }
        for event in events
        if event.mr_index == pcr and event.event_type != capture.CCEL.EV_NO_ACTION
    ]


def _snp_prediction(name=SNP_LOG) -> dict:
    """A test-local prediction whose PCR4/7/8/9 event lists are the committed log's."""
    return {
        "schema": capture.GCP_PREDICTION_SCHEMA,
        "tee_type": "sev-snp",
        "rows": [
            {
                "vcpus": 2,
                "vtpm_pcrs": {
                    key: _snp_quoted(name)[key] for key in ("4", "7", "8", "9")
                },
                "pcr0": {
                    "rule": "gce-pcr0-v1",
                    "technology": "sev-snp",
                    "reference_svn": 2,
                    "reference_value": GCE_PCR0_SVN2_SNP,
                },
            }
        ],
        "events": {f"PCR{pcr}": _snp_listed(name, pcr) for pcr in (0, 4, 7, 8, 9)},
    }


def _snp_row(name=SNP_LOG, *, measurement="4" * 96) -> dict:
    quoted = _snp_quoted(name)
    return {
        "name": "cpu-gcp-snp-milan-1.11.0-2vcpu",
        "vcpus": 2,
        "values": {
            "measurement": measurement,
            "vtpm_pcrs": {key: quoted[key] for key in ("4", "7", "8", "9")},
            "vtpm_security_flags": {"2": True, "3": False, "4": False, "5": False},
            "gcp_firmware": {
                "acceptance": "endorsed",
                "min_svn": 2,
                "vcpus": 2,
                "reference_svn": 2,
            },
        },
    }


def _vtpm_quote_body(name=SNP_LOG, *, pcrs=None, log=None) -> dict:
    """The six-key /vtpm/quote body over a committed log."""
    log = _snp_log(name) if log is None else log
    return {
        "ak_cert": base64.b64encode(b"ak").decode(),
        "quote_msg": base64.b64encode(b"message").decode(),
        "quote_sig": base64.b64encode(b"signature").decode(),
        "pcrs": dict(pcrs or _snp_quoted(name)),
        "event_log": base64.b64encode(log).decode(),
        "event_log_sha256": hashlib.sha256(log).hexdigest(),
    }


def _snp_capture_harness(monkeypatch, *, body=None, served_log=None):
    """A GCP SEV-SNP producer: AMD and Google verification faked, the vTPM body and the
    /vtpm/event-log route served over a committed log."""
    from chutes_attest.snp_policy import pack_tcb  # on sys.path once capture is loaded

    parsed = SimpleNamespace(
        debug_enabled=False,
        policy=0x30000,
        vmpl=0,
        # REPORTED_TCB bootloader 7, tee 0, snp 23, microcode 72 in the Milan layout, and the
        # signed CPUID (family 19h) the capture's model gate reads.
        reported_tcb=pack_tcb(
            {"bootloader": 7, "tee": 0, "snp": 23, "microcode": 72}, "Milan"
        ),
        fields=SimpleNamespace(cpuid_fam_id=0x19, cpuid_mod_id=0x01),
        nonce=TAGGED_SLOT,
        cert_hash="2" * 64,
        id_key_digest="3" * 96,
        measurement="4" * 96,
    )
    snp_result = SimpleNamespace(
        valid=True,
        errors=[],
        revocation_status={"amd_vcek": "good"},
    )
    vtpm_result = SimpleNamespace(
        is_valid=True,
        errors=[],
        instance_identity={
            "zone": "us-central1-a",
            "project_number": 456,
            "project_id": "project",
            "instance_id": 123,
            "instance_name": "model-a",
            "security_version": 0,
            "is_production": True,
            "security_flags": {"2": True, "3": False, "4": False, "5": False},
        },
        revocation_status={
            "gce_ak": "good",
            "ek_ak_ca_intermediate": "revocation_not_advertised",
        },
        pcrs=_snp_quoted(),
    )
    body = body or _vtpm_quote_body()
    served = base64.b64decode(body["event_log"]) if served_log is None else served_log

    async def fetch_b64(_host, _port, path, *_args):
        return base64.b64encode(
            b"report" if path == "snp/report" else b"chain"
        ).decode()

    async def fetch_json(_host, _port, path, *_args):
        if path == "vtpm/event-log":
            return {
                "event_log": base64.b64encode(served).decode(),
                "sha256": hashlib.sha256(served).hexdigest(),
            }
        assert path == "vtpm/quote"
        return dict(body)

    async def verify_snp(*_args, **_kwargs):
        return snp_result

    qualifying = []

    async def verify_vtpm(*args, **_kwargs):
        qualifying.append(args[4])
        return vtpm_result

    monkeypatch.setattr(capture, "parse_snp_report", lambda _report: parsed)
    monkeypatch.setattr(capture, "verify_snp_report", verify_snp)
    monkeypatch.setattr(capture, "verify_vtpm_quote", verify_vtpm)
    monkeypatch.setattr(capture.ATTEST_VERIFIER, "_fetch_evidence_b64", fetch_b64)
    monkeypatch.setattr(capture.ATTEST_VERIFIER, "_fetch_evidence_json", fetch_json)
    args = SimpleNamespace(
        processor_model="Milan",
        snp_policy="0x30000",
        min_tcb={"bootloader": 7, "tee": 0, "snp": 23, "microcode": 72},
        expected_vmpl=0,
        id_key_digest="3" * 96,
        vtpm_security_flag=[
            ("2", True),
            ("3", False),
            ("4", False),
            ("5", False),
        ],
        host="203.0.113.10",
        port=8443,
        timeout=30.0,
        measurement_name="cpu-gcp-snp-milan-1.11.0-2vcpu",
        vcpus=2,
        rc=False,
    )
    return SimpleNamespace(
        args=args,
        parsed=parsed,
        snp_result=snp_result,
        vtpm_result=vtpm_result,
        qualifying=qualifying,
    )


GCP_INSTANCE = {
    "zone": "us-central1-a",
    "project_id": "project",
    "instance_id": 123,
    "instance_name": "model-a",
}


def _run_snp_capture(harness, *, row=None, prediction=None):
    prediction = prediction or _snp_prediction()
    return asyncio.run(
        capture._capture_snp(
            harness.args,
            provider="gcp",
            nonce=NONCE,
            cert_pem="fixture",
            spki_sha256="2" * 64,
            expected_measurement=row or _snp_row(),
            gcp_instance=GCP_INSTANCE,
            gcp={"prediction": prediction, "row": prediction["rows"][0]},
        )
    )


def test_min_tcb_takes_the_snp_models_components_and_refuses_the_rest():
    """``--min-tcb`` accepts the TCB components of ``chutes_attest.snp_policy`` (Turin adds fmc);
    the pinned model's exact set is checked once ``--processor-model`` is known."""
    four = capture.parse_min_tcb("bootloader=7,tee=0,snp=23,microcode=72")
    five = capture.parse_min_tcb("microcode=78,snp=4,tee=1,bootloader=1,fmc=1")
    assert capture._model_min_tcb("Genoa", four) == four
    assert list(capture._model_min_tcb("Turin", five)) == [
        "fmc",
        "bootloader",
        "tee",
        "snp",
        "microcode",
    ]
    for model, floor in (("Turin", four), ("Genoa", five), ("Milan", five)):
        with pytest.raises(ValueError, match=f"exactly .* for {model}"):
            capture._model_min_tcb(model, floor)
    for bad in (
        "bootloader=7,tee=0,snp=23,microcode=72,mystery=1",
        "bootloader=7,tee=0,snp=23,microcode=256",
        "bootloader=7,tee=0,snp=23,microcode=-1",
        "bootloader=7,bootloader=8,tee=0,snp=23,microcode=72",
        "bootloader=seven",
    ):
        with pytest.raises(argparse.ArgumentTypeError):
            capture.parse_min_tcb(bad)


def test_gcp_snp_capture_verifies_amd_and_google_chains(monkeypatch):
    harness = _snp_capture_harness(monkeypatch)
    measurement, security, evidence = _run_snp_capture(harness)
    # The sample's measurement is the signed row (its PCR4/7/8/9 map).
    assert measurement == _snp_row()
    assert list(measurement["values"]["vtpm_pcrs"]) == ["4", "7", "8", "9"]
    assert security["vtpm_security_flags"] == {
        "2": True,
        "3": False,
        "4": False,
        "5": False,
    }
    assert evidence["verification"]["revocation_status"] == {
        "amd_vcek": "good",
        "google_gce_ak": "good",
        "google_ek_ak_ca_intermediate": "revocation_not_advertised",
    }
    # The vTPM qualifying data is the producer's vtpm_qualifying_data(tagged slot, SPKI).
    assert harness.qualifying == [
        bytes.fromhex(vtpm_qualifying_data(TAGGED_SLOT, "2" * 64))
    ]
    # The genuine log: PCR0 is gce_pcr0(2, "sev-snp"); its Spec ID event and two SP800-155
    # records at index 0 extend nothing.
    assert evidence["raw"]["gcp_observed"] == {
        "measurement": "4" * 96,
        "pcr0": GCE_PCR0_SVN2_SNP,
        "scrtm_svn": 2,
    }
    body = evidence["raw"]["vtpm_quote"]
    assert set(body) == set(capture.VTPM_QUOTE_KEYS)
    assert body["event_log_sha256"] == hashlib.sha256(_snp_log()).hexdigest()
    assert (
        evidence["raw"]["vtpm_quote_sha256"]
        == hashlib.sha256(capture.PROVENANCE.canonical_bytes(body)).hexdigest()
    )
    assert evidence["verification"]["checks"][-7:] == [
        "google_ak_chain",
        "google_ak_revocation",
        "vtpm_quote",
        "gcp_identity",
        "vtpm_log_replay",
        "prediction_events",
        "pcr0_rule",
    ]

    harness.parsed.nonce = NONCE
    with pytest.raises(ValueError, match="binds the RAW nonce, not the tagged public-quote slot"):
        _run_snp_capture(harness)
    harness.parsed.nonce = TAGGED_SLOT

    harness.snp_result.revocation_status["amd_vcek"] = "authenticated_outage_grace"
    with pytest.raises(ValueError, match="fresh good revocation"):
        _run_snp_capture(harness)


def _install_gcp_provenance(monkeypatch, args, row, prediction, **overrides):
    """A test-local signed GCP provenance (its signature check faked, as the bare-metal adapter
    test does) naming the prediction ``args.prediction`` holds by its sha256."""
    payload = json.dumps(prediction, sort_keys=True, separators=(",", ":")).encode()
    args.prediction.write_bytes(payload)
    provenance = {
        "provider": "gcp",
        "tee_type": args.tee_type,
        "role": "chute",
        "version": "1.11.0",
        "image": {"filename": "1.11.0.qcow2", "sha256": IMAGE_SHA256},
        "build_flags": {"debug_build": False, "debug_logging": False},
        "measurements": [row],
        "gcp_prediction_sha256": hashlib.sha256(payload).hexdigest(),
        **overrides,
    }
    verified = []
    monkeypatch.setattr(
        capture, "_verify_signature", lambda *a, **k: verified.append((a, k))
    )
    monkeypatch.setattr(
        capture.PROVENANCE, "load_cpu_provenance", lambda _path: provenance
    )
    return provenance, verified


def test_capture_writes_canonical_evidence_then_detached_signature(
    tmp_path, monkeypatch
):
    args = _gcp_args(tmp_path)
    cert_der, _spki = _certificate()
    measurement = _tdx_row()
    _install_gcp_provenance(monkeypatch, args, measurement, _tdx_prediction())
    captured = {
        "raw": {
            "quote": base64.b64encode(b"quote").decode(),
            "quote_sha256": hashlib.sha256(b"quote").hexdigest(),
        },
        "verification": {
            "checks": ["intel_signature"],
            "revocation_status": {"intel_tcb": "UpToDate"},
            "gcp_instance_identity": None,
        },
    }

    async def capture_tdx(*_args, **_kwargs):
        return (
            measurement,
            {"debug": False, "rc": False, "tcb_status": "UpToDate", "advisory_ids": []},
            captured,
        )

    signed = []

    def sign(payload, signature, key, *, cosign_binary):
        signed.append((payload, signature, key, cosign_binary))
        signature.write_text("detached-signature")

    monkeypatch.setattr(
        capture.ATTEST_VERIFIER, "_fetch_leaf_cert_der", lambda *_: cert_der
    )
    monkeypatch.setattr(capture, "_require_private_key", lambda _path: None)
    monkeypatch.setattr(capture, "_capture_tdx", capture_tdx)
    monkeypatch.setattr(capture.PROVENANCE, "sign_provenance", sign)
    document = asyncio.run(capture.capture(args, provider="gcp"))

    assert args.measurements_output.read_bytes() == capture.PROVENANCE.canonical_bytes(
        {"measurements": [measurement]}
    )
    assert args.evidence_output.read_bytes() == capture.PROVENANCE.canonical_bytes(
        document
    )
    assert signed == [
        (
            args.evidence_output,
            args.signature_output,
            args.signing_key,
            "cosign",
        )
    ]
    assert args.signature_output.read_text() == "detached-signature"
    # The ten-key instance receipt (the external form).
    receipt = document["verification"]["gcp_instance"]
    assert len(receipt) == 10
    assert receipt["external_ips"] == ["203.0.113.10"]
    assert receipt["internal_ip"] is None and receipt["address_kind"] == "external"
    assert document["measurement"] == measurement


def test_capture_tool_carries_the_vtpm_pcr_set():
    assert capture.GCP_SNP_VTPM_PCR_SET == ("4", "7", "8", "9")


def _vtpm_body(indices):
    log = b"tcg2 event log fixture"
    return {
        "ak_cert": base64.b64encode(b"ak").decode(),
        "quote_msg": base64.b64encode(b"message").decode(),
        "quote_sig": base64.b64encode(b"signature").decode(),
        "pcrs": {index: QUOTED_PCRS[index] for index in indices},
        "event_log": base64.b64encode(log).decode(),
        "event_log_sha256": hashlib.sha256(log).hexdigest(),
    }


@pytest.mark.parametrize(
    ("indices", "missing"),
    [
        (("8", "9"), "4, 7"),
        (("0", "1", "2", "3", "5", "6", "7", "8", "9"), "4"),
        (("0", "1", "2", "3", "4", "5", "6", "8", "9"), "7"),
    ],
)
def test_vtpm_quote_without_every_pinned_pcr_is_refused(indices, missing):
    """A quote without PCR4 or PCR7 (of the pinned PCR4/7/8/9) cannot yield a GCP SEV-SNP pin."""
    with pytest.raises(ValueError, match=rf"missing PCR {missing}$"):
        capture._parse_vtpm_body(_vtpm_body(indices))


def test_vtpm_quote_body_keeps_every_quoted_index():
    normalized, pcrs = capture._parse_vtpm_body(_vtpm_body(tuple(QUOTED_PCRS)))
    assert list(normalized["pcrs"]) == [str(index) for index in range(10)]
    assert set(pcrs) == set(range(10))


def test_gcp_snp_capture_requires_secure_boot_unless_explicitly_allowed(
    tmp_path, capsys
):
    """The signed instance description must show Secure Boot on (PCR7 pins the state);
    --allow-secure-boot-off admits the off posture and says so."""
    args = _gcp_args(tmp_path, tee_type="sev-snp")
    receipt = capture._load_gcp_instance(args, "gcp")
    shielded = receipt["description"]["shieldedInstanceConfig"]
    assert shielded["enableSecureBoot"] is True
    assert capsys.readouterr().err == ""

    off = _gcp_args(tmp_path, tee_type="sev-snp", secure_boot=False)
    with pytest.raises(ValueError, match="enableSecureBoot=true"):
        capture._load_gcp_instance(off, "gcp")
    off.allow_secure_boot_off = True
    receipt = capture._load_gcp_instance(off, "gcp")
    assert receipt["description"]["shieldedInstanceConfig"]["enableSecureBoot"] is False
    assert "--allow-secure-boot-off" in capsys.readouterr().err

    missing = _gcp_args(tmp_path, tee_type="sev-snp")
    document = json.loads(missing.instance_description.read_text())
    del document["shieldedInstanceConfig"]
    missing.instance_description.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="enableSecureBoot=true"):
        capture._load_gcp_instance(missing, "gcp")


def test_allow_secure_boot_off_is_gcp_snp_only(tmp_path):
    tdx = _gcp_args(tmp_path, tee_type="tdx")
    tdx.allow_secure_boot_off = True
    with pytest.raises(ValueError, match="GCP SEV-SNP-only"):
        capture._load_gcp_instance(tdx, "gcp")
    bare_metal = SimpleNamespace(instance_description=None, allow_secure_boot_off=True)
    with pytest.raises(ValueError, match="GCP SEV-SNP-only"):
        capture._load_gcp_instance(bare_metal, "bare-metal")
    parser = capture.build_parser(provider="gcp")
    required = [
        "--host=h",
        "--tee-type=sev-snp",
        "--rc=false",
        "--measurements-output=m",
        "--evidence-output=e",
        "--signature-output=s",
        "--signing-key=k",
    ]
    assert parser.parse_args(required).allow_secure_boot_off is False
    assert (
        parser.parse_args([*required, "--allow-secure-boot-off"]).allow_secure_boot_off
        is True
    )


# --- the capture as a cross-check -------------------------------------------------------------


def test_vtpm_quote_body_requires_the_six_keys_and_its_log():
    """A four-key body without the event-log fields, a null log and a log whose sha256
    differs are refused."""
    body = _vtpm_body(tuple(QUOTED_PCRS))
    four = {key: body[key] for key in ("ak_cert", "quote_msg", "quote_sig", "pcrs")}
    with pytest.raises(ValueError, match="unknown or missing fields"):
        capture._parse_vtpm_body(four)
    with pytest.raises(ValueError, match="unknown or missing fields"):
        capture._parse_vtpm_body({**body, "extra": None})
    for key in ("event_log", "event_log_sha256"):
        with pytest.raises(ValueError, match="carries no event log"):
            capture._parse_vtpm_body({**body, key: None})
    with pytest.raises(ValueError, match="event-log sha256 mismatch"):
        capture._parse_vtpm_body({**body, "event_log_sha256": "0" * 64})
    normalized, _pcrs = capture._parse_vtpm_body(body)
    assert set(normalized) == set(capture.VTPM_QUOTE_KEYS)


def test_gcp_snp_capture_refuses_a_served_log_that_differs_from_the_quoted(monkeypatch):
    harness = _snp_capture_harness(monkeypatch, served_log=_snp_log("gcpred-snp-var-4"))
    with pytest.raises(ValueError, match="differs from the quoted log"):
        _run_snp_capture(harness)


def test_gcp_snp_capture_replays_the_log_to_every_quoted_pcr(monkeypatch):
    quoted = _snp_quoted()
    quoted["1"] = "F" * 64  # an unpinned register the log does not replay to
    harness = _snp_capture_harness(monkeypatch, body=_vtpm_quote_body(pcrs=quoted))
    with pytest.raises(ValueError, match="does not replay to the quoted PCR1$"):
        _run_snp_capture(harness)
    missing = {key: value for key, value in _snp_quoted().items() if key != "0"}
    harness = _snp_capture_harness(monkeypatch, body=_vtpm_quote_body(pcrs=missing))
    with pytest.raises(
        ValueError, match="must carry PCR0-9 for the log replay; missing PCR 0"
    ):
        _run_snp_capture(harness)


def test_gcp_snp_capture_compares_the_predicted_event_lists(monkeypatch):
    harness = _snp_capture_harness(monkeypatch)
    prediction = _snp_prediction()
    prediction["events"]["PCR8"][3]["digest"] = "0" * 64
    with pytest.raises(ValueError, match="PCR8 event 3 differs from the prediction"):
        _run_snp_capture(harness, prediction=prediction)
    prediction = _snp_prediction()
    prediction["events"]["PCR4"].append(dict(prediction["events"]["PCR4"][-1]))
    with pytest.raises(ValueError, match="PCR4 carries .* events, the prediction"):
        _run_snp_capture(harness, prediction=prediction)


def _rewritten_pcr0(monkeypatch, harness_body_name, mutate):
    """Serve the committed log with its PCR0 extending events rewritten consistently (digests
    recomputed), and a quote whose PCR0 is their replay, so the replay check passes and the
    PCR0 rule decides."""
    events = capture.CCEL.parse_event_log(_snp_log(harness_body_name))
    rewritten = []
    for event in events:
        if event.mr_index == 0 and event.event_type != capture.CCEL.EV_NO_ACTION:
            data = mutate(event)
            if data is None:
                continue
            event = capture.CCEL.Event(
                offset=event.offset,
                mr_index=0,
                event_type=event.event_type,
                digests={
                    capture.CCEL.TPM_ALG_SHA256: hashlib.sha256(data).digest(),
                    capture.CCEL.TPM_ALG_SHA384: hashlib.sha384(data).digest(),
                },
                data=data,
            )
        rewritten.append(event)
    monkeypatch.setattr(capture.CCEL, "parse_event_log", lambda _raw: list(rewritten))
    quoted = _snp_quoted(harness_body_name)
    quoted["0"] = capture.CCEL.replay_sha256_pcrs(rewritten)["0"]
    return quoted


def test_gcp_snp_capture_checks_pcr0_by_the_rule_at_the_scrtm_svn(monkeypatch):
    def nonhost_sev(event):
        if event.event_type == 0x11:  # EV_NONHOST_INFO: technology byte 1 = SEV
            return event.data[:16] + bytes([1]) + event.data[17:]
        return event.data

    quoted = _rewritten_pcr0(monkeypatch, SNP_LOG, nonhost_sev)
    harness = _snp_capture_harness(monkeypatch, body=_vtpm_quote_body(pcrs=quoted))
    with pytest.raises(ValueError, match="not the gce-pcr0-v1 rule's three at SVN 2"):
        _run_snp_capture(harness)

    monkeypatch.undo()

    # The S-CRTM version event states another SVN: recorded, not refused here; the renderer
    # (render-tee-measurements.py) admits the sample's firmware through the signed index.
    def svn3(event):
        if event.event_type == capture.EV_S_CRTM_VERSION:
            return "GCE Virtual Firmware v3\0".encode("utf-16-le")
        return event.data

    quoted = _rewritten_pcr0(monkeypatch, SNP_LOG, svn3)
    harness = _snp_capture_harness(monkeypatch, body=_vtpm_quote_body(pcrs=quoted))
    _measurement, _security, evidence = _run_snp_capture(harness)
    observed = evidence["raw"]["gcp_observed"]
    assert observed["scrtm_svn"] == 3
    assert observed["pcr0"] == capture.GCP_MODEL.gce_pcr0(3, "sev-snp")
    assert observed["pcr0"] == "23F5CCCA" + observed["pcr0"][8:]

    monkeypatch.undo()

    def not_scrtm(event):
        if event.event_type == capture.EV_S_CRTM_VERSION:
            return "Some Other Firmware v2\0".encode("utf-16-le")
        return event.data

    quoted = _rewritten_pcr0(monkeypatch, SNP_LOG, not_scrtm)
    harness = _snp_capture_harness(monkeypatch, body=_vtpm_quote_body(pcrs=quoted))
    with pytest.raises(ValueError, match="not GCE's S-CRTM version statement"):
        _run_snp_capture(harness)


def test_gcp_snp_capture_closes_only_the_image_dependent_values(monkeypatch):
    harness = _snp_capture_harness(monkeypatch)
    # A sample on another build (its MEASUREMENT not the row's) is not refused here.
    harness.parsed.measurement = "9" * 96
    measurement, _security, evidence = _run_snp_capture(harness)
    assert measurement["values"]["measurement"] == "4" * 96
    assert evidence["raw"]["gcp_observed"]["measurement"] == "9" * 96
    row = _snp_row()
    row["values"]["vtpm_pcrs"]["7"] = "0" * 64
    with pytest.raises(ValueError, match="PCR4/PCR7/PCR8/PCR9 do not close"):
        _run_snp_capture(harness, row=row)
    row = _snp_row()
    row["values"]["vtpm_security_flags"]["3"] = True
    with pytest.raises(ValueError, match="security flags do not close"):
        _run_snp_capture(harness, row=row)


# A SEV-SNP row that signs its platform policy (here the harness report's: Milan, 0x30000,
# VMPL 0, reported TCB 7/0/23/72).
SIGNED_SNP_PLATFORM_POLICY = {
    "processor_model": "Milan",
    "policy": 0x30000,
    "expected_vmpl": 0,
    "min_tcb": {"bootloader": 7, "tee": 0, "snp": 23, "microcode": 72},
}


def _signed_policy_row(**changes) -> dict:
    row = _snp_row()
    row["values"]["snp_platform_policy"] = {**SIGNED_SNP_PLATFORM_POLICY, **changes}
    return row


def _load_signed_row(tmp_path, monkeypatch, row, **flags):
    """The capture's arguments once it has loaded ``row`` from its signed provenance; the
    operator's platform flags are ``flags`` (none by default)."""
    args = _gcp_args(tmp_path, tee_type="sev-snp")
    args.snp_policy = args.expected_vmpl = args.min_tcb = None
    for name, value in flags.items():
        setattr(args, name, value)
    _install_gcp_provenance(monkeypatch, args, row, _snp_prediction())
    capture._load_gcp_provenance(args, capture._load_gcp_instance(args, "gcp"))
    return args


def test_a_gcp_snp_capture_checks_its_live_report_against_the_signed_platform_policy(
    tmp_path, monkeypatch
):
    from chutes_attest.snp_policy import pack_tcb  # on sys.path once capture is loaded

    harness = _snp_capture_harness(monkeypatch)
    models = []

    async def verify_snp(_parsed, *, model, **_kwargs):
        models.append(model)
        return harness.snp_result

    monkeypatch.setattr(capture, "verify_snp_report", verify_snp)
    # no operator policy flags: the capture takes the signed values
    harness.args = _load_signed_row(tmp_path, monkeypatch, _signed_policy_row())
    assert (
        harness.args.processor_model,
        harness.args.snp_policy,
        harness.args.expected_vmpl,
        harness.args.min_tcb,
    ) == ("Milan", "0x30000", 0, SIGNED_SNP_PLATFORM_POLICY["min_tcb"])
    _measurement, security, _evidence = _run_snp_capture(
        harness, row=_signed_policy_row()
    )
    assert {
        key: security[key] for key in SIGNED_SNP_PLATFORM_POLICY
    } == SIGNED_SNP_PLATFORM_POLICY
    assert models == ["Milan"]  # the reports verify under the signed model's AMD chain
    # a live report that is not the signed policy, VMPL or floor fails the capture
    for field, value, message in (
        ("policy", 0x70000, "exact non-debug policy/VMPL"),
        ("vmpl", 1, "exact non-debug policy/VMPL"),
        (
            "reported_tcb",
            pack_tcb({"bootloader": 7, "tee": 0, "snp": 22, "microcode": 72}, "Milan"),
            "below the required minimum",
        ),
    ):
        saved = getattr(harness.parsed, field)
        setattr(harness.parsed, field, value)
        with pytest.raises(ValueError, match=message):
            _run_snp_capture(harness, row=_signed_policy_row())
        setattr(harness.parsed, field, saved)
    # and so does a report that does not show what another signed row states
    for changes, message in (
        ({"policy": 0x70000}, "exact non-debug policy/VMPL"),
        ({"expected_vmpl": 2}, "exact non-debug policy/VMPL"),
        (
            {"min_tcb": {**SIGNED_SNP_PLATFORM_POLICY["min_tcb"], "microcode": 73}},
            "below the required minimum",
        ),
    ):
        row = _signed_policy_row(**changes)
        harness.args = _load_signed_row(tmp_path, monkeypatch, row)
        with pytest.raises(ValueError, match=message):
            _run_snp_capture(harness, row=row)


def test_operator_platform_flags_never_differ_from_the_signed_platform_policy(
    tmp_path, monkeypatch
):
    row = _signed_policy_row()
    name = row["name"]
    # flags that repeat the signed values are accepted
    args = _load_signed_row(
        tmp_path,
        monkeypatch,
        row,
        snp_policy="196608",
        expected_vmpl=0,
        min_tcb=dict(SIGNED_SNP_PLATFORM_POLICY["min_tcb"]),
    )
    assert args.snp_policy == "0x30000"
    for flags, flag in (
        ({"snp_policy": "0x70000"}, "--snp-policy"),
        ({"expected_vmpl": 1}, "--expected-vmpl"),
        (
            {"min_tcb": {"bootloader": 0, "tee": 0, "snp": 0, "microcode": 0}},
            "--min-tcb",
        ),
        ({"processor_model": "Genoa", "measurement_name": name}, "--processor-model"),
    ):
        with pytest.raises(ValueError, match=f"{flag} contradicts the signed"):
            _load_signed_row(tmp_path, monkeypatch, row, **flags)
    with pytest.raises(ValueError, match="--snp-policy must be an integer"):
        _load_signed_row(tmp_path, monkeypatch, row, snp_policy="policy")
    # without --processor-model the row is named by --measurement-name; the model is the signed one
    args = _load_signed_row(
        tmp_path, monkeypatch, row, processor_model=None, measurement_name=name
    )
    assert args.processor_model == "Milan"
    # a row without the block keeps the operator's flags, and needs them
    args = _load_signed_row(
        tmp_path,
        monkeypatch,
        _snp_row(),
        snp_policy="0x30000",
        expected_vmpl=0,
        min_tcb=dict(SIGNED_SNP_PLATFORM_POLICY["min_tcb"]),
    )
    assert (args.snp_policy, args.expected_vmpl) == ("0x30000", 0)
    harness = _snp_capture_harness(monkeypatch)
    harness.args = _load_signed_row(tmp_path, monkeypatch, _snp_row())
    with pytest.raises(ValueError, match="requires policy, min-TCB, and expected VMPL"):
        _run_snp_capture(harness)


def test_gcp_tdx_capture_refuses_a_predicted_event_change_naming_it(
    tmp_path, monkeypatch
):
    spki, values = _tdx_capture_harness(monkeypatch, TAGGED_SLOT)
    events = {
        key: [dict(item) for item in value]
        for key, value in TDX_PREDICTED_EVENTS.items()
    }
    events["RTMR2"][1]["digest"] = "99" * 48
    with pytest.raises(ValueError, match="RTMR2 event 1 differs from the prediction"):
        _run_tdx_capture(spki, values, tmp_path, prediction=_tdx_prediction(events))
    events = {
        key: [dict(item) for item in value]
        for key, value in TDX_PREDICTED_EVENTS.items()
    }
    events["RTMR1"].pop()
    with pytest.raises(ValueError, match="RTMR1 carries 3 events, the prediction 2"):
        _run_tdx_capture(spki, values, tmp_path, prediction=_tdx_prediction(events))


def test_gcp_tdx_exact_row_is_captured_with_the_prediction_rows_template(
    tmp_path, monkeypatch
):
    """An exact row carries no template and keeps its free literal RTMR0; the
    capture evaluates the prediction row's template at the CCEL's CFV."""
    spki, values = _tdx_capture_harness(monkeypatch, TAGGED_SLOT)
    row = _tdx_row("exact")
    assert "gcp_rtmr0_template" not in row["values"]
    measurement, _security, evidence = _run_tdx_capture(spki, values, tmp_path, row=row)
    assert measurement == row
    assert evidence["raw"]["gcp_observed"]["rtmr0"] == _tdx_rtmr0()
    prediction = _tdx_prediction()
    prediction["rows"][0]["rtmr0_template"]["after_cfv"] = ["A3" * 48]
    with pytest.raises(ValueError, match="not the prediction row's template"):
        _run_tdx_capture(spki, values, tmp_path, row=row, prediction=prediction)


def test_gcp_tdx_rtmr0_is_the_template_at_the_ccels_own_cfv(tmp_path, monkeypatch):
    spki, values = _tdx_capture_harness(monkeypatch, TAGGED_SLOT)
    row = _tdx_row()
    # A sample on another build: its CFV differs and its quoted RTMR0 is the row's template at
    # that CFV; recorded, then admitted (or not) by the renderer's signed-index check.
    other_cfv = "0d" * 48
    rtmr0 = capture.GCP_MODEL.evaluate_rtmr0_template(TDX_TEMPLATE, other_cfv)
    assert rtmr0 != values["runtime_rtmrs"]["RTMR0"]
    other = _tdx_values()
    other["boot_rtmrs"]["RTMR0"] = other["runtime_rtmrs"]["RTMR0"] = rtmr0
    _install_tdx_quote(monkeypatch, spki, other, cfv=other_cfv)
    measurement, _security, evidence = _run_tdx_capture(spki, other, tmp_path, row=row)
    assert evidence["raw"]["gcp_observed"]["cfv_sha384"] == other_cfv
    assert evidence["raw"]["gcp_observed"]["rtmr0"] == rtmr0
    assert measurement == row
    # The same quote against a CCEL whose CFV is not the one its RTMR0 was folded with.
    _install_tdx_quote(monkeypatch, spki, other, cfv=TDX_CFV)
    with pytest.raises(
        ValueError, match="not the row's template evaluated with the CCEL"
    ):
        _run_tdx_capture(spki, other, tmp_path, row=row)
    # A CCEL without the configuration-volume event after the TD HOB.
    _install_tdx_quote(monkeypatch, spki, values, cfv=TDX_CFV, drop_cfv=True)
    with pytest.raises(ValueError, match="no configuration-volume event"):
        _run_tdx_capture(spki, values, tmp_path, row=row)


def test_gcp_tdx_rtmr0_on_an_acpi_variant_host_is_one_of_the_rows_alternatives(
    tmp_path, monkeypatch
):
    """ACPI host variants: a host that serves another generation's ACPI tables quotes the RTMR0 of
    one of the row's signed gcp_rtmr0_alternatives at the CCEL's CFV; it is captured and recorded
    (the renderer admits it through the signed index). An RTMR0 that is neither is refused, and a
    row without alternatives refuses the variant host."""
    spki, values = _tdx_capture_harness(monkeypatch, TAGGED_SLOT)
    alternative = {
        **TDX_TEMPLATE,
        "profile_id": "tdx-c3-standard-4-acpi3",
        "profile_sha256": "b" * 64,
        "after_cfv": ["A1" * 48, "A3" * 48],
    }
    row = _tdx_row()
    row["values"]["gcp_rtmr0_alternatives"] = [alternative]
    rtmr0 = capture.GCP_MODEL.evaluate_rtmr0_template(alternative, TDX_CFV)
    variant = _tdx_values()
    variant["boot_rtmrs"]["RTMR0"] = variant["runtime_rtmrs"]["RTMR0"] = rtmr0
    _install_tdx_quote(monkeypatch, spki, variant, cfv=TDX_CFV)
    measurement, _security, evidence = _run_tdx_capture(
        spki, variant, tmp_path, row=row
    )
    assert measurement == row
    assert evidence["raw"]["gcp_observed"]["rtmr0"] == rtmr0
    with pytest.raises(
        ValueError,
        match="not the row's template evaluated with the CCEL",
    ):
        _run_tdx_capture(spki, variant, tmp_path, row=_tdx_row())
    unknown = _tdx_values()
    unknown["boot_rtmrs"]["RTMR0"] = unknown["runtime_rtmrs"]["RTMR0"] = "9" * 96
    _install_tdx_quote(monkeypatch, spki, unknown, cfv=TDX_CFV)
    with pytest.raises(
        ValueError,
        match="not the row's template nor one of its ACPI variants' evaluated",
    ):
        _run_tdx_capture(spki, unknown, tmp_path, row=row)


def _install_tdx_quote(monkeypatch, spki, values, *, cfv, drop_cfv=False):
    quote = _tdx_quote(TAGGED_SLOT, spki, values)

    async def fetch_b64(*_args):
        return base64.b64encode(quote).decode()

    async def verify_quote(_path):
        return {"mrtd": values["mrtd"], **values["runtime_rtmrs"]}

    replay = _tdx_replay(values, cfv=cfv)
    if drop_cfv:
        replay["events"] = [
            event for event in replay["events"] if event["event_type"] != 0x8000000A
        ]
    monkeypatch.setattr(capture.ATTEST_VERIFIER, "_fetch_evidence_b64", fetch_b64)
    monkeypatch.setattr(capture, "_verify_tdx_quote", verify_quote)
    monkeypatch.setattr(capture.CCEL, "event_document", lambda _events: replay)


def test_gcp_tdx_capture_closes_only_the_image_dependent_values(tmp_path, monkeypatch):
    spki, values = _tdx_capture_harness(monkeypatch, TAGGED_SLOT)
    # Another build's MRTD (a firmware value) is recorded, not refused.
    other = _tdx_values()
    other["mrtd"] = "7" * 96
    _install_tdx_quote(monkeypatch, spki, other, cfv=TDX_CFV)
    _measurement, _security, evidence = _run_tdx_capture(spki, other, tmp_path)
    assert evidence["raw"]["gcp_observed"]["mrtd"] == "7" * 96
    row = _tdx_row()
    row["values"]["runtime_rtmrs"]["RTMR1"] = "8" * 96
    with pytest.raises(ValueError, match="RTMR1 does not close over signed provenance"):
        _run_tdx_capture(spki, values, tmp_path, row=row)


# --- GCP TDX images with runtime events (chutes-runtime-events/v1) ---

TDX_RAW_KEYS = {
    "quote",
    "quote_sha256",
    "ccel_event_log",
    "ccel_sha256",
    "ccel_replay",
    "ccel_replay_sha256",
    "platform_files",
    "gcp_observed",
}


def _runtime_events_harness(
    monkeypatch, *, events=None, quoted_count=None, serve=lambda log, _spki: log
):
    """A GCP TDX guest with runtime events: before the quote its agent extended the first
    ``quoted_count`` of ``events(spki)`` (default: all; one agent-ready for its TLS key) into
    RTMR3 over the row's boot value. Its front answers the log route with
    ``serve(log of every event, spki)``: a document, None (404) or an exception to raise.
    Returns the TLS SPKI digest, the quoted values and the log."""
    spki, _values = _tdx_capture_harness(monkeypatch, TAGGED_SLOT)
    boot = _tdx_values()["runtime_rtmrs"]["RTMR3"]
    listed = events(spki) if events else [events_kit.agent_ready(spki)]
    log, registers = events_kit.rtmr3_log(boot, listed)
    quoted = _tdx_values()
    quoted["runtime_rtmrs"]["RTMR3"] = registers[
        len(listed) if quoted_count is None else quoted_count
    ]
    _install_tdx_quote(monkeypatch, spki, quoted, cfv=TDX_CFV)
    served = serve(copy.deepcopy(log), spki)
    ccel = capture.ATTEST_VERIFIER._fetch_evidence_json

    async def fetch_json(host, port, path, *args):
        if path != capture.RUNTIME_EVENTS_LOG_PATH:
            return await ccel(host, port, path, *args)
        if served is None:
            raise _http_error(path)
        if isinstance(served, Exception):
            raise served
        return copy.deepcopy(served)

    monkeypatch.setattr(capture.ATTEST_VERIFIER, "_fetch_evidence_json", fetch_json)
    return spki, quoted, log


def test_a_gcp_tdx_capture_of_a_runtime_events_image_replays_its_log(
    tmp_path, monkeypatch
):
    """The agent extended agent-ready (its TLS key) over the row's boot RTMR3 before the quote:
    the served log replays from the boot value to the quoted RTMR3, the sample is the signed row
    (the boot value) and keeps the log. The offline RTMR3 artifact is the boot value."""
    spki, quoted, log = _runtime_events_harness(monkeypatch)
    row = _tdx_row()
    boot = row["values"]["runtime_rtmrs"]["RTMR3"]
    assert quoted["runtime_rtmrs"]["RTMR3"] != boot
    measurement, _security, evidence = _run_tdx_capture(spki, quoted, tmp_path, row=row)
    assert measurement == row
    assert set(evidence["raw"]) == TDX_RAW_KEYS | {"runtime_event_log"}
    assert evidence["raw"]["runtime_event_log"] == log
    assert log["baseline"] == boot.lower()
    assert evidence["verification"]["checks"][-2:] == [
        "prediction_events",
        "rtmr0_template",
    ]

    artifact = tmp_path / "runtime.rtmr3"
    artifact.write_text(boot.lower() + "\n")
    _run_tdx_capture(spki, quoted, tmp_path, row=row, rtmr3_file=artifact)
    artifact.write_text(quoted["runtime_rtmrs"]["RTMR3"])
    with pytest.raises(ValueError, match="offline build artifact"):
        _run_tdx_capture(spki, quoted, tmp_path, row=row, rtmr3_file=artifact)


def test_a_runtime_events_log_read_after_the_quote_closes_on_its_prefix(
    tmp_path, monkeypatch
):
    """The log is read after the quote and may hold later events (here a second agent start):
    the prefix that replays to the quoted RTMR3 is checked and only it is kept."""
    spki, quoted, log = _runtime_events_harness(
        monkeypatch,
        events=lambda spki: [
            events_kit.agent_ready(spki),
            events_kit.agent_ready(spki, boot_id="boot-2"),
        ],
        quoted_count=1,
    )
    _measurement, _security, evidence = _run_tdx_capture(
        spki, quoted, tmp_path, row=_tdx_row()
    )
    assert len(log["events"]) == 2
    assert evidence["raw"]["runtime_event_log"] == {**log, "events": log["events"][:1]}


def test_a_quote_taken_before_the_agents_first_event_compares_rtmr3_exactly(
    tmp_path, monkeypatch
):
    """The quote was read before the agent extended agent-ready and the log after: the quoted
    RTMR3 is the row's boot value, the exact compare holds and no log is kept."""
    spki, quoted, _log = _runtime_events_harness(monkeypatch, quoted_count=0)
    assert (
        quoted["runtime_rtmrs"]["RTMR3"]
        == _tdx_row()["values"]["runtime_rtmrs"]["RTMR3"]
    )
    measurement, _security, evidence = _run_tdx_capture(
        spki, quoted, tmp_path, row=_tdx_row()
    )
    assert measurement == _tdx_row()
    assert set(evidence["raw"]) == TDX_RAW_KEYS


def _altered_body(log, _spki):
    """agent-ready names another server; its digest is recomputed for the new body."""
    event = log["events"][0]
    body = json.loads(base64.b64decode(event["body_b64"]))
    body["server_id"] = "server-2"
    _label, raw, digest = events_kit.entry(event["label"], body)
    event.update(body_b64=base64.b64encode(raw).decode(), digest=digest.hex())
    return log


def _altered_body_kept_digest(log, _spki):
    event = log["events"][0]
    body = json.loads(base64.b64decode(event["body_b64"]))
    body["server_id"] = "server-2"
    event["body_b64"] = base64.b64encode(
        json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
    ).decode()
    return log


def _other_baseline(log, _spki):
    log["baseline"] = "6" * 96
    return log


def _first_event_only(log, _spki):
    log["events"] = log["events"][:1]
    return log


@pytest.mark.parametrize(
    ("harness", "code"),
    [
        ({"serve": _altered_body}, "event_log_mismatch"),
        ({"serve": _altered_body_kept_digest}, "event_log_invalid"),
        ({"serve": _other_baseline}, "event_log_baseline"),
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
        "altered-body",
        "other-baseline",
        "other-agent-key",
        "short-of-the-quote",
        "guest-login-before-the-quote",
        "no-agent-ready-first",
    ],
)
def test_a_runtime_events_log_that_does_not_close_refuses_the_capture(
    tmp_path, monkeypatch, harness, code
):
    """An altered event, a log over another boot value, an agent-ready for another TLS key, a
    log that does not reach the quoted RTMR3, an operator guest login before the quote and a log
    that does not start with agent-ready each refuse the capture."""
    spki, quoted, _log = _runtime_events_harness(monkeypatch, **harness)
    with pytest.raises(
        ValueError,
        match=rf"RTMR3 does not close over signed provenance: the runtime event log refuses \({code}",
    ):
        _run_tdx_capture(spki, quoted, tmp_path, row=_tdx_row())


def test_a_withheld_runtime_events_log_leaves_only_the_exact_compare(
    tmp_path, monkeypatch
):
    """An extended RTMR3 whose log the front withholds (404) meets the exact compare and is
    refused; any other answer for the log route refuses the capture."""
    spki, quoted, _log = _runtime_events_harness(monkeypatch, serve=lambda *_: None)
    with pytest.raises(
        ValueError, match="^live TDX RTMR3 does not close over signed provenance$"
    ):
        _run_tdx_capture(spki, quoted, tmp_path, row=_tdx_row())
    spki, quoted, _log = _runtime_events_harness(
        monkeypatch,
        serve=lambda *_: _http_error(capture.RUNTIME_EVENTS_LOG_PATH, status=503),
    )
    with pytest.raises(httpx.HTTPStatusError):
        _run_tdx_capture(spki, quoted, tmp_path, row=_tdx_row())


def test_the_protocol_module_is_this_trees_copy(tmp_path, monkeypatch):
    """The capture reads a runtime event log only with this tree's guest-common copy; another
    copy of the module is refused."""
    module = Path(capture._runtime_events().__file__).resolve()
    assert module.is_relative_to(REPO_ROOT / "src" / "chutes-guest-common")
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(capture, "COMMON_SOURCE", tmp_path / "chutes-guest-common")
    with pytest.raises(
        RuntimeError, match="needs this tree's src/chutes-guest-common, not "
    ):
        capture._runtime_events()


def test_a_gcp_tdx_capture_without_runtime_events_compares_rtmr3_exactly(
    tmp_path, monkeypatch
):
    """An image without runtime events answers the log route 404: its quoted RTMR3 must be the
    row's exactly, and the sample keeps the raw keys it always had."""
    spki, values = _tdx_capture_harness(monkeypatch, TAGGED_SLOT)
    measurement, _security, evidence = _run_tdx_capture(
        spki, values, tmp_path, row=_tdx_row()
    )
    assert measurement == _tdx_row()
    assert set(evidence["raw"]) == TDX_RAW_KEYS
    other = _tdx_values()
    other["runtime_rtmrs"]["RTMR3"] = "6" * 96
    _install_tdx_quote(monkeypatch, spki, other, cfv=TDX_CFV)
    with pytest.raises(
        ValueError, match="^live TDX RTMR3 does not close over signed provenance$"
    ):
        _run_tdx_capture(spki, other, tmp_path, row=_tdx_row())


def test_a_bare_metal_tdx_capture_reads_no_runtime_events_log(tmp_path, monkeypatch):
    """Bare metal requests only the quote and the CCEL, and its live quote closes over the whole
    row as before."""
    _der, spki = _certificate()
    values = _tdx_values()
    quote = _tdx_quote(TAGGED_SLOT, spki, values)
    requested = []

    async def fetch_b64(_host, _port, path, *_args):
        requested.append(path)
        return base64.b64encode(quote).decode()

    async def fetch_json(_host, _port, path, *_args):
        requested.append(path)
        return {
            "event_log": base64.b64encode(b"ccel").decode(),
            "sha256": hashlib.sha256(b"ccel").hexdigest(),
            "platform_files": {
                name: {
                    "data": base64.b64encode(name.encode()).decode(),
                    "sha256": hashlib.sha256(name.encode()).hexdigest(),
                }
                for name in capture.PLATFORM_FILE_NAMES
            },
        }

    async def verify(_quote):
        verifier = {
            "tool": "dcap-qvl",
            "version": "0.5.3",
            "collateral_sha256": "c1" * 32,
        }
        return {"mrtd": values["mrtd"], **values["runtime_rtmrs"]}, verifier, "{}"

    monkeypatch.setattr(capture.ATTEST_VERIFIER, "_fetch_evidence_b64", fetch_b64)
    monkeypatch.setattr(capture.ATTEST_VERIFIER, "_fetch_evidence_json", fetch_json)
    monkeypatch.setattr(capture, "_verify_tdx_quote_with_verifier", verify)
    monkeypatch.setattr(capture.CCEL, "parse_event_log", lambda _raw: [])
    monkeypatch.setattr(
        capture.CCEL, "event_document", lambda _events: _tdx_replay(values)
    )
    row = {"name": "cpu-baremetal-tdx-1.11.0-4vcpu-16g", "values": values}
    args = SimpleNamespace(
        host="203.0.113.10",
        port=8443,
        timeout=30.0,
        expected_runtime_rtmr3_file=None,
        rc=False,
    )
    _measurement, _security, evidence = asyncio.run(
        capture._capture_tdx(
            args,
            provider="bare-metal",
            nonce=NONCE,
            cert_pem="fixture",
            spki_sha256=spki,
            expected_measurement=row,
        )
    )
    assert requested == ["tdx/quote", "tdx/event-log"]
    assert "runtime_event_log" not in evidence["raw"]


def _fail_if_connected(monkeypatch):
    def connect(*_args, **_kwargs):
        raise AssertionError("the capture connected before refusing its inputs")

    monkeypatch.setattr(capture.ATTEST_VERIFIER, "_fetch_leaf_cert_der", connect)
    monkeypatch.setattr(capture, "_require_private_key", lambda _path: None)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (
            lambda args, provenance: setattr(args, "prediction", None),
            "the build's --prediction",
        ),
        (
            lambda args, provenance: setattr(args, "provenance", None),
            "requires signed --provenance",
        ),
        (
            lambda args, provenance: args.prediction.write_bytes(b"{}"),
            "not the one the signed provenance names",
        ),
        (
            lambda args, provenance: provenance.update(provider="bare-metal"),
            "does not match GCP capture provider/TEE",
        ),
        (
            lambda args, provenance: provenance["build_flags"].update(debug_build=True),
            "refuses debug image provenance",
        ),
        (
            lambda args, provenance: setattr(args, "role", "storage"),
            "--role contradicts",
        ),
        (lambda args, provenance: setattr(args, "vcpus", 8), "absent or duplicated"),
        (
            lambda args, provenance: setattr(
                args, "expected_machine_type", "c3-standard-8"
            ),
            "not the prediction row's profile",
        ),
    ],
    ids=[
        "no-prediction",
        "no-provenance",
        "other-prediction",
        "bare-metal-provenance",
        "debug-provenance",
        "role",
        "absent-row",
        "machine-type",
    ],
)
def test_gcp_capture_requires_signed_provenance_and_its_prediction(
    tmp_path, monkeypatch, mutate, message
):
    """The GCP flags are enforced in capture() (a ValueError), never by argparse."""
    args = _gcp_args(tmp_path)
    provenance, _verified = _install_gcp_provenance(
        monkeypatch, args, _tdx_row(), _tdx_prediction()
    )
    if "machine-type" in message or "profile" in message:
        description = json.loads(args.instance_description.read_text())
        description["machineType"] = description["machineType"].replace(
            "c3-standard-4", "c3-standard-8"
        )
        args.instance_description.write_text(json.dumps(description))
    mutate(args, provenance)
    _fail_if_connected(monkeypatch)
    with pytest.raises(ValueError, match=message):
        asyncio.run(capture.capture(args, provider="gcp"))


DATA_DISK = {
    "boot": False,
    "deviceName": "chutes-vol",
    "interface": "NVME",
    "mode": "READ_WRITE",
    "type": "PERSISTENT",
}


def _with_data_disk(args):
    description = json.loads(args.instance_description.read_text())
    description["disks"].append(dict(DATA_DISK))
    args.instance_description.write_text(json.dumps(description))


def _pd1_prediction():
    """The boot-disk-only prediction row and its pd1 row (keyed by vCPUs and topology)."""
    prediction = _tdx_prediction()
    pd1 = dict(prediction["rows"][0])
    pd1.update(
        topology="pd1",
        rtmr0_template={**TDX_TEMPLATE, "profile_id": "tdx-c3-standard-4-pd1"},
    )
    prediction["rows"].append(pd1)
    return prediction


def _pd1_row():
    row = _tdx_row()
    row["name"] += "-pd1"
    row["values"]["gcp_rtmr0_template"] = {
        **TDX_TEMPLATE,
        "profile_id": "tdx-c3-standard-4-pd1",
    }
    return row


def test_a_gcp_tdx_capture_selects_its_row_by_vcpus_and_the_instances_disk_topology(
    tmp_path, monkeypatch
):
    """A VM with one data disk attached at create derives the -pd1 name and takes the
    prediction's pd1 row; the boot-disk-only VM takes the other; a mismatch is refused.
    """
    args = _gcp_args(tmp_path)
    _with_data_disk(args)
    _install_gcp_provenance(monkeypatch, args, _pd1_row(), _pd1_prediction())
    instance = capture._load_gcp_instance(args, "gcp")
    provenance, row, _prediction, predicted = capture._load_gcp_provenance(
        args, instance
    )
    assert args.measurement_name == "cpu-gcp-tdx-1.11.0-4vcpu-pd1"
    assert row["name"] == args.measurement_name
    assert predicted["topology"] == "pd1"
    assert predicted["rtmr0_template"]["profile_id"] == "tdx-c3-standard-4-pd1"
    # the same VM against the boot-disk-only provenance: its -pd1 name is not there
    (tmp_path / "plain").mkdir()
    args = _gcp_args(tmp_path / "plain")
    _with_data_disk(args)
    _install_gcp_provenance(monkeypatch, args, _tdx_row(), _pd1_prediction())
    with pytest.raises(ValueError, match="absent or duplicated"):
        capture._load_gcp_provenance(args, capture._load_gcp_instance(args, "gcp"))
    # a named row of the other topology is refused before any connection
    args.measurement_name = "cpu-gcp-tdx-1.11.0-4vcpu"
    with pytest.raises(ValueError, match="disk topology is not the signed row's"):
        capture._load_gcp_provenance(args, capture._load_gcp_instance(args, "gcp"))
    # a boot-disk-only VM takes the boot-disk-only prediction row
    (tmp_path / "one").mkdir()
    args = _gcp_args(tmp_path / "one")
    _install_gcp_provenance(monkeypatch, args, _tdx_row(), _pd1_prediction())
    _provenance, row, _prediction, predicted = capture._load_gcp_provenance(
        args, capture._load_gcp_instance(args, "gcp")
    )
    assert row["name"] == "cpu-gcp-tdx-1.11.0-4vcpu"
    assert "topology" not in predicted
    # a disk set that is no qualified topology is refused
    (tmp_path / "two").mkdir()
    args = _gcp_args(tmp_path / "two")
    _with_data_disk(args)
    _with_data_disk(args)
    _install_gcp_provenance(monkeypatch, args, _pd1_row(), _pd1_prediction())
    with pytest.raises(ValueError, match="no qualified topology"):
        capture._load_gcp_provenance(args, capture._load_gcp_instance(args, "gcp"))


def _internal_description(tee_type="tdx", **overrides):
    description = _instance_description(tee_type)
    description["networkInterfaces"] = [{"networkIP": "10.128.0.7", "name": "nic0"}]
    description.update(overrides)
    return description


def _internal_args(tmp_path, description=None):
    args = _gcp_args(tmp_path)
    args.instance_description.write_text(
        json.dumps(description or _internal_description())
    )
    args.host = "10.128.0.7"
    args.expected_external_ip = None
    args.expected_internal_ip = "10.128.0.7"
    return args


def test_gcp_instance_receipt_internal_address_form(tmp_path):
    """A --no-address instance, captured from a host on its VPC network."""
    receipt = capture._load_gcp_instance(_internal_args(tmp_path), "gcp")
    assert len(receipt) == 10
    assert receipt["external_ips"] == []
    assert receipt["internal_ip"] == "10.128.0.7"
    assert receipt["address_kind"] == "internal"


def test_gcp_instance_receipt_external_form_records_its_kind(tmp_path):
    receipt = capture._load_gcp_instance(_gcp_args(tmp_path), "gcp")
    assert len(receipt) == 10
    assert receipt["internal_ip"] is None and receipt["address_kind"] == "external"


def _ipv6_description():
    description = _internal_description()
    description["networkInterfaces"][0]["ipv6AccessConfigs"] = [
        {"externalIpv6": "2600:1900:4000::1", "type": "DIRECT_IPV6"}
    ]
    return description


@pytest.mark.parametrize(
    ("setup", "message"),
    [
        (
            lambda args: setattr(args, "host", "10.128.0.8"),
            "--host and --expected-internal-ip to name the same exact address",
        ),
        (
            lambda args: args.instance_description.write_text(
                json.dumps(_instance_description())
            ),
            "the internal-address form refuses an instance with an external IP",
        ),
        (
            lambda args: args.instance_description.write_text(
                json.dumps(_ipv6_description())
            ),
            "refuses an instance with an external IPv6 address",
        ),
        (
            lambda args: args.instance_description.write_text(
                json.dumps(
                    _internal_description(
                        networkInterfaces=[
                            {"networkIP": "10.128.0.7"},
                            {"networkIP": "10.129.0.7"},
                        ]
                    )
                )
            ),
            "internal IP does not match --expected-internal-ip",
        ),
        (
            lambda args: args.instance_description.write_text(
                json.dumps(
                    _internal_description(
                        networkInterfaces=[{"networkIP": "10.128.0.8", "name": "nic0"}]
                    )
                )
            ),
            "internal IP does not match --expected-internal-ip",
        ),
        (
            lambda args: setattr(args, "expected_external_ip", "10.128.0.7"),
            "pass exactly one of --expected-external-ip and --expected-internal-ip",
        ),
        (
            lambda args: setattr(args, "expected_internal_ip", None),
            "pass exactly one of --expected-external-ip and --expected-internal-ip",
        ),
    ],
    ids=[
        "host-not-network-ip",
        "instance-has-external-ip",
        "instance-has-external-ipv6",
        "two-interfaces",
        "network-ip-differs",
        "both-flags",
        "neither-flag",
    ],
)
def test_internal_form_refusals_come_before_any_connection(
    tmp_path, monkeypatch, setup, message
):
    """network-ip-differs: --host equals --expected-internal-ip
    (10.128.0.7) and the instance has one interface, whose networkIP (10.128.0.8) is another
    address; only the capture's networkIP binding refuses it."""
    args = _internal_args(tmp_path)
    setup(args)
    _fail_if_connected(monkeypatch)
    with pytest.raises(ValueError, match=message):
        asyncio.run(capture.capture(args, provider="gcp"))


def test_internal_address_and_prediction_flags_are_gcp_only(tmp_path, monkeypatch):
    bare_metal = SimpleNamespace(
        instance_description=None,
        allow_secure_boot_off=False,
        expected_internal_ip="10.128.0.7",
    )
    with pytest.raises(ValueError, match="--expected-internal-ip is GCP-only"):
        capture._load_gcp_instance(bare_metal, "bare-metal")
    args = _gcp_args(tmp_path)
    args.instance_description = None
    args.expected_external_ip = None
    _fail_if_connected(monkeypatch)
    with pytest.raises(ValueError, match="--prediction is GCP-only"):
        asyncio.run(capture.capture(args, provider="bare-metal"))
