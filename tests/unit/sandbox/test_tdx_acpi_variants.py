"""The sandbox TDX row's ACPI host variants.

Every current GCP TDX host in the sandbox's zones serves the ``acpi3`` ACPI tables (FWFIX-1: all
792 new-firmware registrations, us-central1-a 309 and us-central1-b 483, present the acpi3 RTMR0).
A production-posture build predicts only stock-qualified ACPI variants, so a site TDX pin set
admits those hosts only if ``tdx-c3-standard-4-acpi3`` derives ``stock-qualified`` from its stock
record (two zones' stock captures: us-central1-c on 2026-10-27, us-central1-a on 2026-10-29). These
tests hold that precondition for the sandbox's own prediction rows: the sandbox inventory's
``gcp_prediction_rows`` and ``tools/sandbox-image/build.sh``'s default.

The image also carries the shared shape, ``c3-standard-8`` with its data disk attached at
create (``8=c3-standard-8:pd1``), predicted over ``tdx-c3-standard-8-pd1`` with its
``tdx-c3-standard-8-acpi3-pd1`` alternative, both stock-qualified; one release holds both rows
(``guest-image-provenance.py --gcp-topology all``).

Hosts on Google's build 0ab78da0 serve a fourth ACPI generation (GCP-ACPI2-QUAL-20261211):
``tdx-c3-standard-4-acpi4`` is stock-qualified (us-central1-a and -c), so the sandbox row also
carries it; ``tdx-c3-standard-8-acpi4-pd1`` has boots in one zone only and stays provisional, so a
production build leaves it out of the shared row.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[3]
SCRIPTS = REPO / "guest-tools" / "scripts"
PROFILES_ROOT = REPO / "guest-tools" / "gcp-platform-profiles"
PROFILE_LOGS = REPO / "tests" / "fixtures" / "gcp_platform_profiles"
PREDICTION_FIXTURES = REPO / "tests" / "fixtures" / "gcp_prediction"
DBX_UPDATE = REPO / "tests" / "fixtures" / "gcp_dbx" / "dbxupdate_x64.bin"
INVENTORY = REPO / "ansible" / "guest" / "inventory.sandbox-tdx-gcp.yml"
BUILD_SH = REPO / "tools" / "sandbox-image" / "build.sh"
# The sandbox images' release label (vars/cpu-release.yml's sandbox_release) names their
# measurements.
GUEST_VERSION = yaml.safe_load(
    (REPO / "ansible" / "guest" / "vars" / "cpu-release.yml").read_text()
)["sandbox_release"]
ERA = "gce-2026-10"
ACPI3 = "tdx-c3-standard-4-acpi3"
PD1 = "tdx-c3-standard-8-pd1"
ACPI3_PD1 = "tdx-c3-standard-8-acpi3-pd1"
ACPI4 = "tdx-c3-standard-4-acpi4"
ACPI4_PD1 = "tdx-c3-standard-8-acpi4-pd1"
SANDBOX_ROWS = ["4=c3-standard-4", "8=c3-standard-8:pd1"]
# The configuration volume of Google's May build (the index's one synthetic build below).
CFV_MAY = "4e1221cf6f7815beec39a994bff99142ed305210e2735b1134fc8ef363923cbdcca91fa71e2e25ee8e689fb7d2c075bf"
MRTD = "c1ee9c16" + "0" * 88
RTMR3 = "F26EDC6B" + "0" * 88
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import gcp_prediction as model  # noqa: E402


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


predictor = _load(
    "k5_gcp_predict_measurements", SCRIPTS / "gcp-predict-measurements.py"
)
provenance_script = _load(
    "k5_guest_image_provenance", SCRIPTS / "guest-image-provenance.py"
)
tool = predictor._profile_tool()


def _sandbox_rows() -> list[str]:
    return yaml.safe_load(INVENTORY.read_text("utf-8"))["all"]["vars"][
        "gcp_prediction_rows"
    ]


def _build_sh_default_rows() -> list[str]:
    """build.sh's default prediction rows for ``--tee tdx`` (one default per TEE)."""
    match = re.search(
        r"^\s*tdx\)[^;]*\bdefault_rows='(\[[^']*\])'",
        BUILD_SH.read_text("utf-8"),
        re.MULTILINE,
    )
    assert match is not None, "build.sh names no default prediction rows for TDX"
    return json.loads(match.group(1))


def _manifest() -> dict:
    """The committed 2dc7aa6 TDX digest manifest with the static grub.cfg a GCP build seals."""
    manifest = json.loads((PREDICTION_FIXTURES / "inputs-2dc7-tdx.json").read_text())
    golden = json.loads((PREDICTION_FIXTURES / "static-golden.json").read_text())
    cmdline = model.gcp_static_cmdline(
        "405c92d3903bd2f80624877871eea3144b0b7ac67aadbc8c1ae0c6914dc14cba",
        debug_build=False,
    )
    grub_cfg = model.render_static_grub_cfg(golden["kernel_release"], cmdline)
    manifest["boot"]["grub_cfg"] = {
        "bytes": grub_cfg.hex(),
        "digests": model.digests_of(grub_cfg),
    }
    manifest["boot"]["kernel_cmdline"] = cmdline
    return manifest


def _index_bytes() -> bytes:
    return predictor.canonical_bytes(
        {
            "schema": predictor.INDEX_SCHEMA,
            "root_sha256": "e876bc6978bf4f3da445f98a0a82363c8c0bae5a1fc033c6df65846a6cb0f18c",
            "valid_until": "2031-03-03T20:00:51+00:00",
            "builds": [
                {
                    "uefi_sha384": "53c558fe" + "0" * 88,
                    "endorsement_sha256": "9bb40f84" + "0" * 56,
                    "signer_not_after": "2031-05-05T00:00:00+00:00",
                    "snp": None,
                    "tdx": {"svn": 2, "mrtds": [MRTD]},
                    "cfv_sha384": CFV_MAY,
                }
            ],
        }
    )


def _posture(*, dev_identity: bool) -> dict:
    sidecar = json.dumps(
        {
            "schema": "chutes.cpu-build-identity",
            "version": 1,
            "dev_identity": dev_identity,
        }
    ).encode()
    return predictor.development_posture(sidecar, False)


def _predict(*, dev_identity: bool) -> dict:
    return predictor.predict(
        inputs=_manifest(),
        tee_type="tdx",
        secure_boot=False,
        dbx_update=DBX_UPDATE.read_bytes(),
        index_bytes=_index_bytes(),
        reference_uefi=None,
        posture=_posture(dev_identity=dev_identity),
        era=ERA,
        rows=[predictor._row(row) for row in _sandbox_rows()],
        rtmr3=RTMR3,
    )


def _variant_ids(row: dict) -> list[str]:
    return [
        item["rtmr0_template"]["profile_id"]
        for item in row.get("rtmr0_alternatives", [])
    ]


def test_the_sandbox_builds_its_isolated_and_shared_rows_by_inventory_and_by_build_sh():
    assert _sandbox_rows() == SANDBOX_ROWS
    assert _build_sh_default_rows() == _sandbox_rows()
    # the predictor's row form: the shared row names the pd1 topology
    assert [predictor._row(row) for row in _sandbox_rows()] == [
        (4, "c3-standard-4", None),
        (8, "c3-standard-8", "pd1"),
    ]


def test_the_shared_rows_profiles_are_stock_qualified_from_two_zones():
    """No new qualification for the shared TDX pin: the pd1 profile by stock captures in
    us-central1-a and us-central1-b, its ACPI host variant in us-central1-c and us-central1-a;
    c3-standard-8's pd1 ACPI variants are acpi3 and the provisional acpi4."""
    statuses, errors = tool.verify(PROFILES_ROOT, PROFILE_LOGS)
    assert errors == []
    by_subject = {item["subject"]: item for item in statuses}
    for subject, zones in (
        (PD1, {"us-central1-a", "us-central1-b"}),
        (ACPI3_PD1, {"us-central1-c", "us-central1-a"}),
    ):
        assert by_subject[subject]["status"] == "stock-qualified", subject
        assert tool.qualification(PROFILES_ROOT, subject)["status"] == "stock-qualified"
        record = tool.load_stock_record(PROFILES_ROOT, subject)
        assert zones <= {
            item["zone"]
            for item in record["observations"]
            if item["kind"] == "stock-capture"
        }, subject
    assert tool.load_profile(PROFILES_ROOT, PD1)["topology"] == "pd1"
    assert tool.acpi_variant_ids(PROFILES_ROOT, "c3-standard-8", "pd1") == [
        ACPI3_PD1,
        ACPI4_PD1,
    ]
    assert tool.qualification(PROFILES_ROOT, ACPI4_PD1)["status"] == "provisional"


def test_the_acpi3_profile_of_the_sandbox_shape_derives_stock_qualified_from_two_zones(
    capsys,
):
    statuses, errors = tool.verify(PROFILES_ROOT, PROFILE_LOGS)
    assert errors == []
    status = next(item for item in statuses if item["subject"] == ACPI3)
    assert status["status"] == "stock-qualified" and status["reasons"] == []
    record = tool.load_stock_record(PROFILES_ROOT, ACPI3)
    stock_zones = {
        item["zone"]
        for item in record["observations"]
        if item["kind"] == "stock-capture"
    }
    assert {"us-central1-c", "us-central1-a"} <= stock_zones
    # the build-time derivation agrees with verify's re-derivation from the raw logs
    assert tool.qualification(PROFILES_ROOT, ACPI3)["status"] == "stock-qualified"
    assert tool.main(["verify", "--evidence-dir", str(PROFILE_LOGS)]) == 0
    assert f"{ACPI3} stock-qualified" in capsys.readouterr().out
    # the sandbox shape's one-disk ACPI variants are acpi3 and acpi4, both stock-qualified; acpi2
    # is known only with a data disk (pd1, which no one-disk sandbox member has), and stays
    # provisional
    assert tool.acpi_variant_ids(PROFILES_ROOT, "c3-standard-4", None) == [ACPI3, ACPI4]
    assert tool.qualification(PROFILES_ROOT, ACPI4)["status"] == "stock-qualified"
    assert tool.qualification(PROFILES_ROOT, "tdx-c3-standard-4-acpi2-pd1")[
        "status"
    ] == ("provisional")


def test_a_production_prediction_of_the_sandbox_row_lists_the_acpi3_template():
    production = _predict(dev_identity=False)
    assert production["posture"]["posture"] == "production"
    assert [row["machine_type"] for row in production["rows"]] == [
        "c3-standard-4",
        "c3-standard-8",
    ]
    row, shared = production["rows"]
    assert "topology" not in row and shared["topology"] == "pd1"
    assert _variant_ids(row) == [ACPI3, ACPI4]
    # the shared row: its RTMR0 over the pd1 profile, with the acpi3-pd1 alternative (acpi4-pd1
    # is provisional)
    assert shared["rtmr0_template"]["profile_id"] == PD1
    assert _variant_ids(shared) == [ACPI3_PD1]
    assert shared["rtmr0_reference"] != row["rtmr0_reference"]
    for register in ("rtmr1", "rtmr2", "rtmr3"):
        assert shared[register] == row[register]
    assert set(production["qualification"]["profiles"]) == {
        "tdx-c3-standard-4",
        ACPI3,
        ACPI4,
        PD1,
        ACPI3_PD1,
    }
    assert set(production["qualification"]["profiles"].values()) == {"stock-qualified"}
    base = tool.load_profile(PROFILES_ROOT, "tdx-c3-standard-4")
    acpi3 = tool.load_profile(PROFILES_ROOT, ACPI3)
    alternative, acpi4_alternative = row["rtmr0_alternatives"]
    template = alternative["rtmr0_template"]
    assert acpi4_alternative["rtmr0_template"]["profile_sha256"] == tool.document_sha256(
        tool.load_profile(PROFILES_ROOT, ACPI4)
    )
    assert template["profile_sha256"] == tool.document_sha256(acpi3)
    assert production["inputs"]["profiles"][ACPI3] == tool.document_sha256(acpi3)
    # the variant moves exactly the three ACPI DATA digests of the row's own template
    own = row["rtmr0_template"]
    assert own["before_cfv"] == template["before_cfv"]
    moved = [
        index
        for index, (mine, theirs) in enumerate(
            zip(own["after_cfv"], template["after_cfv"])
        )
        if mine != theirs
    ]
    assert len(own["after_cfv"]) == len(template["after_cfv"]) and len(moved) == 3
    assert [own["after_cfv"][index] for index in moved] == [
        digest.upper() for digest in base["acpi_digests"]
    ]
    assert [template["after_cfv"][index] for index in moved] == [
        digest.upper() for digest in acpi3["acpi_digests"]
    ]
    assert alternative["rtmr0_reference"] == model.evaluate_rtmr0_template(
        template, CFV_MAY
    )
    assert alternative["rtmr0_reference"] != row["rtmr0_reference"]
    # a development build of the same rows carries the same alternatives and, on the shared
    # row, the provisional acpi4-pd1 after them (no other one-disk variant of c3-standard-4, no
    # other pd1 variant of c3-standard-8)
    development = _predict(dev_identity=True)
    assert development["rows"][0] == production["rows"][0]
    assert _variant_ids(development["rows"][1]) == [ACPI3_PD1, ACPI4_PD1]
    assert {
        **development["rows"][1],
        "rtmr0_alternatives": development["rows"][1]["rtmr0_alternatives"][:1],
    } == production["rows"][1]


def test_the_production_provenance_of_the_sandbox_row_signs_the_acpi3_alternative(
    tmp_path,
):
    prediction = _predict(dev_identity=False)
    prediction_path = tmp_path / f"{GUEST_VERSION}.gcp-prediction.json"
    prediction_path.write_bytes(predictor.canonical_bytes(prediction))
    index_path = tmp_path / "gce-firmware-index.json"
    index_path.write_bytes(_index_bytes())
    rows, keys = provenance_script.load_predicted_gcp_measurements(
        prediction_path,
        index_path,
        tee_type="tdx",
        role="chute",
        version=GUEST_VERSION,
        acceptance="endorsed",
        debug_build=False,
        dev_identity=False,
    )
    assert (
        keys["gcp_prediction_sha256"]
        == hashlib.sha256(prediction_path.read_bytes()).hexdigest()
    )
    # without --gcp-topology: the boot-disk-only row alone, as before
    (row,) = rows
    assert row["name"] == f"cpu-gcp-tdx-{GUEST_VERSION}-4vcpu"
    template, acpi4 = row["values"]["gcp_rtmr0_alternatives"]
    assert template == prediction["rows"][0]["rtmr0_alternatives"][0]["rtmr0_template"]
    assert template["profile_id"] == ACPI3
    assert acpi4 == prediction["rows"][0]["rtmr0_alternatives"][1]["rtmr0_template"]
    assert acpi4["profile_id"] == ACPI4


def test_one_sandbox_tdx_provenance_signs_both_shapes_and_their_acpi3_alternatives(
    tmp_path,
):
    """The playbook's ``--gcp-topology all`` takes both prediction rows into the release's one
    provenance, each named by its own topology, each template and alternative over its own
    topology's profile, and the provenance self-check accepts it (each vCPU class once)."""
    prediction = _predict(dev_identity=False)
    prediction_path = tmp_path / f"{GUEST_VERSION}.gcp-prediction.json"
    prediction_path.write_bytes(predictor.canonical_bytes(prediction))
    index_path = tmp_path / "gce-firmware-index.json"
    index_path.write_bytes(_index_bytes())
    rows, keys = provenance_script.load_predicted_gcp_measurements(
        prediction_path,
        index_path,
        tee_type="tdx",
        role="chute",
        version=GUEST_VERSION,
        acceptance="endorsed",
        debug_build=False,
        dev_identity=False,
        topology="all",
    )
    assert [(row["name"], row["vcpus"]) for row in rows] == [
        (f"cpu-gcp-tdx-{GUEST_VERSION}-4vcpu", 4),
        (f"cpu-gcp-tdx-{GUEST_VERSION}-8vcpu-pd1", 8),
    ]
    isolated, shared = rows
    assert isolated["values"]["gcp_rtmr0_template"]["profile_id"] == "tdx-c3-standard-4"
    assert shared["values"]["gcp_rtmr0_template"]["profile_id"] == PD1
    assert [
        item["profile_id"] for item in isolated["values"]["gcp_rtmr0_alternatives"]
    ] == [ACPI3, ACPI4]
    assert [
        item["profile_id"] for item in shared["values"]["gcp_rtmr0_alternatives"]
    ] == [ACPI3_PD1]
    assert shared["values"]["gcp_rtmr0_alternatives"] == [
        item["rtmr0_template"] for item in prediction["rows"][1]["rtmr0_alternatives"]
    ]
    document = {"tee_type": "tdx", "role": "chute", "measurements": rows, **keys}
    # The merged vms line (chutes-api's twin rule): a mixed provenance is the sandbox class's only
    # with its signed sandbox_lower_layers block, which every sandbox build writes beside
    # --gcp-topology all; without it the self-check refuses it.
    try:
        provenance_script.check_gcp_provenance(document)
    except ValueError as exc:
        assert "holds one disk topology" in str(exc)
    else:
        raise AssertionError(
            "a mixed provenance without the sandbox marker was accepted"
        )
    document[provenance_script.SANDBOX_LOWER_LAYERS_KEY] = {
        "mode": "idmapped_shared",
        "podman_version": "5.7.0",
        "supports_shifting": "true",
    }
    provenance_script.check_gcp_provenance(document)
    # the single-topology selections are unchanged: pd1 alone is the shared row's provenance
    pd1_rows, _keys = provenance_script.load_predicted_gcp_measurements(
        prediction_path,
        index_path,
        tee_type="tdx",
        role="chute",
        version=GUEST_VERSION,
        acceptance="endorsed",
        debug_build=False,
        dev_identity=False,
        topology="pd1",
    )
    assert pd1_rows == [shared]
