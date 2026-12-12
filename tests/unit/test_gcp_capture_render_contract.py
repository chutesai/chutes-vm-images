"""Capture writes, the renderer reads.

The GCP capture-evidence document has no committed fixture, so it is written here by ``capture()``
itself (its network and verifier seams faked) for samples on a non-reference build, and must load
through ``load_evidence`` and close under ``close_evidence``; inconsistent documents are refused.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import copy
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import runtime_events_testkit as events_kit
import test_render_tee_measurements as render_tests

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = REPO_ROOT / "guest-tools/scripts"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


capture = _load("render_contract_test_capture", SCRIPTS / "gcp-capture-measurements.py")
renderer = render_tests.renderer
INTERNAL_IP = "10.128.0.7"
EXTERNAL_IP = "203.0.113.10"
# The stubbed CCEL's predicted RTMR1/RTMR2 lists (type, sha384), named by the prediction.
TDX_EVENTS = {
    "RTMR1": [
        {"type": 0x80000007, "digest": "11" * 48, "what": "Calling EFI Application"}
    ],
    "RTMR2": [
        {"type": 0x0000000D, "digest": "21" * 48, "what": "grub_cmd: set timeout=0"}
    ],
}


def _snp_listed(pcr: int) -> list[dict]:
    events = capture.CCEL.parse_event_log(render_tests._log_bytes())
    return [
        {
            "type": event.event_type,
            "digest": event.digests[capture.CCEL.TPM_ALG_SHA256].hex().upper(),
            "what": "",
        }
        for event in events
        if event.mr_index == pcr and event.event_type != capture.CCEL.EV_NO_ACTION
    ]


def _prediction(tee_type: str) -> dict:
    """The build's prediction the capture cross-checks and the renderer reads by digest."""
    document = render_tests._gcp_prediction(tee_type)
    if tee_type == "tdx":
        document["rows"] = [
            {
                "vcpus": 4,
                "machine_type": "c3-standard-4",
                "rtmr0_template": copy.deepcopy(render_tests.TDX_TEMPLATE),
                "rtmr0_reference": render_tests._tdx_rtmr0(),
                "rtmr1": "3" * 96,
                "rtmr2": "4" * 96,
                "rtmr3": "5" * 96,
            }
        ]
        document["events"] = copy.deepcopy(TDX_EVENTS)
    else:
        document["rows"] = [{"vcpus": 4}]
        document["events"] = {f"PCR{pcr}": _snp_listed(pcr) for pcr in (0, 4, 7, 8, 9)}
    return document


def _provenance(tee_type: str, prediction: dict) -> dict:
    provenance = render_tests._provenance("gcp", tee_type)
    provenance["gcp_prediction_sha256"] = hashlib.sha256(
        render_tests._canonical(prediction)
    ).hexdigest()
    return provenance


def _description(tee_type: str, address: str) -> dict:
    description = {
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
            [{"networkIP": INTERNAL_IP}]
            if address == "internal"
            else [{"networkIP": INTERNAL_IP, "accessConfigs": [{"natIP": EXTERNAL_IP}]}]
        ),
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
            "enableSecureBoot": True,
            "enableVtpm": True,
            "enableIntegrityMonitoring": True,
        }
    return description


def _args(
    tmp_path: Path, tee_type: str, address: str, index: int
) -> argparse.Namespace:
    work = tmp_path / f"sample-{index}"
    work.mkdir()
    description = work / "instance.json"
    description.write_text(json.dumps(_description(tee_type, address)))
    host = INTERNAL_IP if address == "internal" else EXTERNAL_IP
    return argparse.Namespace(
        host=host,
        port=8443,
        timeout=30.0,
        tee_type=tee_type,
        role=None,
        version=None,
        vcpus=4,
        image_sha256=None,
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
        expected_external_ip=EXTERNAL_IP if address == "external" else None,
        expected_internal_ip=INTERNAL_IP if address == "internal" else None,
        allow_secure_boot_off=False,
        provenance=work / "provenance.json",
        provenance_signature=work / "provenance.json.sig",
        public_key=work / "cosign.pub",
        prediction=work / "prediction.json",
        measurements_output=work / "measurements.json",
        evidence_output=work / "evidence.json",
        signature_output=work / "evidence.sig",
        signing_key=work / "capture.key",
        cosign_binary="cosign",
    )


def _install(
    monkeypatch,
    tee_type: str,
    provenance: dict,
    index: int,
    *,
    build: str,
    runtime_events: bool = False,
):
    """Fake the capture's network and verifier seams for one sample on ``build`` (a TDX
    image with ``runtime_events`` serves the log of its agent-ready)."""
    der, _pem, spki = render_tests._certificate(index)
    runtime_log = None
    row = provenance["measurements"][0]
    security = render_tests._security("gcp", tee_type)
    log = render_tests._log_bytes()

    if tee_type == "tdx":
        cfv = render_tests.OTHER_TDX_BUILD["cfv"] if build == "other" else "0e" * 48
        mrtd = (
            render_tests.OTHER_TDX_BUILD["mrtd"]
            if build == "other"
            else render_tests.UNINDEXED["mrtd"]
        )
        values = copy.deepcopy(row["values"])
        values["mrtd"] = mrtd
        rtmr0 = render_tests._tdx_rtmr0(cfv)
        values["boot_rtmrs"]["RTMR0"] = values["runtime_rtmrs"]["RTMR0"] = rtmr0
        if runtime_events:
            runtime_log, registers = events_kit.rtmr3_log(
                values["runtime_rtmrs"]["RTMR3"], [events_kit.agent_ready(spki)]
            )
            values["runtime_rtmrs"]["RTMR3"] = registers[-1]
        replay = render_tests._tdx_replay(values["boot_rtmrs"], cfv)
        for mr_index, register in ((2, "RTMR1"), (3, "RTMR2")):
            replay["events"].extend(
                {
                    "data_hex": "",
                    "event_type": item["type"],
                    "mr_index": mr_index,
                    "offset": 10 * mr_index + position,
                    "sha384": item["digest"],
                }
                for position, item in enumerate(TDX_EVENTS[register])
            )

        async def verify_quote(_path):
            return {"mrtd": values["mrtd"], **values["runtime_rtmrs"]}

        monkeypatch.setattr(capture, "_verify_tdx_quote", verify_quote)
        monkeypatch.setattr(capture.CCEL, "parse_event_log", lambda _raw: [])
        monkeypatch.setattr(capture.CCEL, "event_document", lambda _events: replay)
    else:
        measurement = (
            render_tests.OTHER_SNP_BUILD["measurement"]
            if build == "other"
            else render_tests.UNINDEXED["measurement"]
        )

        async def verify_snp(*_args, **_kwargs):
            return SimpleNamespace(
                valid=True, errors=[], revocation_status={"amd_vcek": "good"}
            )

        async def verify_vtpm(*_args, **_kwargs):
            return SimpleNamespace(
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
                pcrs=render_tests._log_quoted(),
            )

        monkeypatch.setattr(capture, "verify_snp_report", verify_snp)
        monkeypatch.setattr(capture, "verify_vtpm_quote", verify_vtpm)

    async def fetch_b64(_host, _port, path, nonce, *_args):
        if path == "tdx/quote":
            return base64.b64encode(
                render_tests._tdx_quote(nonce, spki, values)
            ).decode()
        if path == "snp/report":
            report = render_tests._snp_report(
                nonce, spki, {"measurement": measurement}, security
            )
            return base64.b64encode(report).decode()
        assert path == "snp/cert-chain"
        return base64.b64encode(b"authenticated-chain").decode()

    async def fetch_json(_host, _port, path, *_args):
        if path == capture.RUNTIME_EVENTS_LOG_PATH:
            if runtime_log is None:
                request = httpx.Request("GET", f"https://{EXTERNAL_IP}:8443/{path}")
                raise httpx.HTTPStatusError(
                    "HTTP 404",
                    request=request,
                    response=httpx.Response(404, request=request),
                )
            return copy.deepcopy(runtime_log)
        if path == "tdx/event-log":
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
        if path == "vtpm/event-log":
            return {
                "event_log": base64.b64encode(log).decode(),
                "sha256": hashlib.sha256(log).hexdigest(),
            }
        assert path == "vtpm/quote"
        return render_tests._vtpm_quote()

    def sign(payload, signature, key, *, cosign_binary):
        signature.write_text("detached-signature")

    monkeypatch.setattr(capture.ATTEST_VERIFIER, "_fetch_leaf_cert_der", lambda *_: der)
    monkeypatch.setattr(capture.ATTEST_VERIFIER, "_fetch_evidence_b64", fetch_b64)
    monkeypatch.setattr(capture.ATTEST_VERIFIER, "_fetch_evidence_json", fetch_json)
    monkeypatch.setattr(capture, "_require_private_key", lambda _path: None)
    monkeypatch.setattr(capture, "_verify_signature", lambda *a, **k: None)
    monkeypatch.setattr(
        capture.PROVENANCE, "load_cpu_provenance", lambda _p: provenance
    )
    monkeypatch.setattr(capture.PROVENANCE, "sign_provenance", sign)


def _capture_samples(
    tmp_path,
    monkeypatch,
    tee_type,
    *,
    address="internal",
    build="other",
    runtime_events=False,
):
    prediction = _prediction(tee_type)
    provenance = _provenance(tee_type, prediction)
    paths = []
    for index in range(3):
        args = _args(tmp_path, tee_type, address, index)
        args.prediction.write_bytes(render_tests._canonical(prediction))
        _install(
            monkeypatch,
            tee_type,
            provenance,
            index,
            build=build,
            runtime_events=runtime_events,
        )
        asyncio.run(capture.capture(args, provider="gcp"))
        paths.append(args.evidence_output)
    gcp = {"prediction": prediction, "index": render_tests._gcp_index()}
    return provenance, gcp, paths


@pytest.mark.parametrize(
    ("tee_type", "address"),
    [("tdx", "internal"), ("sev-snp", "internal"), ("tdx", "external")],
)
def test_capture_evidence_on_another_indexed_build_loads_and_closes(
    tmp_path, monkeypatch, tee_type, address
):
    provenance, gcp, paths = _capture_samples(
        tmp_path, monkeypatch, tee_type, address=address
    )
    documents = [renderer.load_evidence(path) for path in paths]
    receipt = documents[0]["verification"]["gcp_instance"]
    assert receipt["address_kind"] == address
    assert receipt["internal_ip"] == (INTERNAL_IP if address == "internal" else None)
    assert documents[0]["measurement"] == provenance["measurements"][0]
    closed = renderer.close_evidence(provenance, documents, minimum_samples=3, gcp=gcp)
    other = (
        render_tests.OTHER_TDX_BUILD
        if tee_type == "tdx"
        else render_tests.OTHER_SNP_BUILD
    )["uefi"]
    name = provenance["measurements"][0]["name"]
    assert {sample["admitted_build"] for sample in closed[name]} == {other}
    (group,) = renderer.build_groups(provenance, closed)
    assert (
        group["gcp_firmware"] == provenance["measurements"][0]["values"]["gcp_firmware"]
    )
    if tee_type == "sev-snp":
        observed = documents[0]["capture"]["raw"]["gcp_observed"]
        assert observed["pcr0"] == render_tests.GCE_PCR0_SVN2_SNP
        assert observed["scrtm_svn"] == 2
        assert set(documents[0]["capture"]["raw"]["vtpm_quote"]) == set(
            renderer.VTPM_QUOTE_KEYS
        )


def test_captured_runtime_events_evidence_loads_and_closes(tmp_path, monkeypatch):
    """A GCP TDX image with runtime events: the capture keeps the log its front serves and the
    renderer replays it from the row's boot RTMR3; the pin keeps the boot value. Without the kept
    log the same sample is refused."""
    provenance, gcp, paths = _capture_samples(
        tmp_path, monkeypatch, "tdx", runtime_events=True
    )
    documents = [renderer.load_evidence(path) for path in paths]
    boot = provenance["measurements"][0]["values"]["runtime_rtmrs"]["RTMR3"]
    for document in documents:
        log = document["capture"]["raw"]["runtime_event_log"]
        assert log["baseline"] == boot.lower() and len(log["events"]) == 1
    closed = renderer.close_evidence(provenance, documents, minimum_samples=3, gcp=gcp)
    (group,) = renderer.build_groups(provenance, closed)
    assert group["runtime_rtmr3"] == boot

    def withheld(document):
        del document["capture"]["raw"]["runtime_event_log"]

    with pytest.raises(ValueError, match="quote does not close over measurement"):
        renderer.load_evidence(_rewrite(paths[0], withheld))


def _rewrite(path: Path, mutate) -> Path:
    document = json.loads(path.read_bytes())
    mutate(document)
    raw = document["capture"]["raw"]
    if raw.get("vtpm_quote") is not None:
        raw["vtpm_quote_sha256"] = hashlib.sha256(
            renderer.PROVENANCE.canonical_bytes(raw["vtpm_quote"])
        ).hexdigest()
    target = path.with_name("edited.json")
    target.write_bytes(renderer.PROVENANCE.canonical_bytes(document))
    return target


def _four_keys(document):
    vtpm = document["capture"]["raw"]["vtpm_quote"]
    del vtpm["event_log"], vtpm["event_log_sha256"]


def _drop_check(document):
    document["verification"]["checks"].remove("pcr0_rule")


def _swap_checks(document):
    checks = document["verification"]["checks"]
    checks[-1], checks[-3] = checks[-3], checks[-1]


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (_four_keys, "must contain exactly"),
        (_drop_check, "complete ordered verification set"),
        (_swap_checks, "complete ordered verification set"),
        (
            lambda document: document["capture"]["raw"]["gcp_observed"].update(
                measurement=render_tests.OTHER_SNP_BUILD["measurement"].replace(
                    "9", "6"
                )
            ),
            "SNP report does not close",
        ),
        (
            lambda document: document["capture"]["raw"]["gcp_observed"].update(
                scrtm_svn=3
            ),
            "S-CRTM version is not gcp_observed.scrtm_svn",
        ),
    ],
    ids=["four-key-body", "missing-check", "reordered-checks", "report", "log"],
)
def test_captured_snp_evidence_refusals(tmp_path, monkeypatch, mutate, message):
    _provenance, _gcp, paths = _capture_samples(tmp_path, monkeypatch, "sev-snp")
    with pytest.raises(ValueError, match=message):
        renderer.load_evidence(_rewrite(paths[0], mutate))


def test_captured_tdx_evidence_whose_observed_cfv_contradicts_the_ccel_is_refused(
    tmp_path, monkeypatch
):
    _provenance, _gcp, paths = _capture_samples(tmp_path, monkeypatch, "tdx")

    def other_cfv(document):
        document["capture"]["raw"]["gcp_observed"]["cfv_sha384"] = render_tests.TDX_CFV

    with pytest.raises(ValueError, match="configuration-volume event"):
        renderer.load_evidence(_rewrite(paths[0], other_cfv))


@pytest.mark.parametrize("tee_type", ["tdx", "sev-snp"])
def test_captured_evidence_on_an_unindexed_build_loads_but_is_refused_at_close(
    tmp_path, monkeypatch, tee_type
):
    provenance, gcp, paths = _capture_samples(
        tmp_path, monkeypatch, tee_type, build="unindexed"
    )
    documents = [renderer.load_evidence(path) for path in paths]
    with pytest.raises(
        ValueError, match="is on no build of the prediction's firmware index"
    ):
        renderer.close_evidence(provenance, documents, minimum_samples=3, gcp=gcp)
