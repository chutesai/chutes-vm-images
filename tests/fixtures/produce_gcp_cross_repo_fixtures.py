#!/usr/bin/env python3
"""Producer of four GCP fixtures shared with the Chutes validator.

Writes, to ``tests/fixtures/``:

* ``gcp_measurement_rules_vectors_v1.json``: the GCE measurement rules as vectors (``pcr0``;
  ``rtmr0`` and ``rtmr0_updated_dbx`` for three Google TDX firmware builds; ``dbx_initial_state``;
  ``reference_build``), checked against the committed captures and stock logs;
* ``gcp_predicted_provenance_tdx_v1.json`` and ``gcp_predicted_provenance_snp_v1.json``: the
  unsigned schema-1 GCP provenance of the GCP prepare task, predicted over the committed 1.11.0
  digest manifests, profiles, era and ``dbx`` update;
* ``gcp_predicted_provenance_tdx_pd1_v1.json``: the same TDX build's pd1 (one data disk) rows.

The image bytes, the build identity and the TDX runtime RTMR3 are synthetic; nothing here reaches
the network, a VM or GCP. From the repository root::

    python tests/fixtures/produce_gcp_cross_repo_fixtures.py [--check]

With ``--check`` it verifies the four fixtures and writes nothing.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

FIXTURES = Path(__file__).resolve().parent
REPO_ROOT = FIXTURES.parents[1]
SCRIPTS = REPO_ROOT / "guest-tools" / "scripts"
UNIT_TESTS = REPO_ROOT / "tests" / "unit"
PROFILES_ROOT = REPO_ROOT / "guest-tools" / "gcp-platform-profiles"
PREDICTION_FIXTURES = FIXTURES / "gcp_prediction"
DBX_UPDATE = FIXTURES / "gcp_dbx" / "dbxupdate_x64.bin"
VECTORS_NAME = "gcp_measurement_rules_vectors_v1.json"
PROVENANCE_NAMES = {
    "tdx": "gcp_predicted_provenance_tdx_v1.json",
    "sev-snp": "gcp_predicted_provenance_snp_v1.json",
}
PD1_PROVENANCE_NAME = "gcp_predicted_provenance_tdx_pd1_v1.json"
FIXTURE_NAMES = (VECTORS_NAME, *PROVENANCE_NAMES.values(), PD1_PROVENANCE_NAME)

# This directory holds modules named like the standard library's (``http.py``): never import from it.
sys.path[:] = [
    entry for entry in sys.path if entry and Path(entry).resolve() != FIXTURES
]
for _path in (SCRIPTS, UNIT_TESTS):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import gcp_prediction as model  # noqa: E402
from cpu_build_identity_testkit import write_cpu_build_identity  # noqa: E402

VECTORS_SCHEMA = "chutes.gcp-measurement-rules-vectors.v1"
VERSION = "1.14.0"
ERA = "gce-2026-10"
PROFILE_ID = "tdx-c3-standard-4"
GCE_CC_TCB_ROOT_SHA256 = (
    "e876bc6978bf4f3da445f98a0a82363c8c0bae5a1fc033c6df65846a6cb0f18c"
)
# The two captured CCELs the committed extract was read from (sha256 of the raw logs).
CCEL_SHA256 = {
    "tdx-orig-1": "295bb1effc39a314ae1443c8e61a1ff3829df368a668a934f7a04dd0edf7efad",
    "tdx-orig-1-boot2": "909f5399d9ef276dc235ed43a6af6107187120159014edebe50a3afbdfd2a24e",
}
# Three Google firmware builds: the UEFI digest, the SHA-256 of the signed launch endorsement and
# the CFV of the binary.
BUILDS = {
    "may": dict(
        uefi_sha384="53c558fe06714203d7428484c46ee7c0b9df748a9789e173421c28d097115b30efb8476304617532488ab40c3122db88",
        endorsement_sha256="9bb40f84dd373261baba826c05a3fa2f3f88471f713bdebb2f537764d1c96471",
        cfv_sha384="4e1221cf6f7815beec39a994bff99142ed305210e2735b1134fc8ef363923cbdcca91fa71e2e25ee8e689fb7d2c075bf",
    ),
    "june": dict(
        uefi_sha384="a315a017d8815c680574d2d6c7c593685ef8a8565779217dc6f88835425c54ca12633af3c3aa731e1a2fbf55839a3970",
        endorsement_sha256="9319e8098b1553040ca25889825037c168d3cc413912dfc243dcf7b6f73b173b",
        cfv_sha384="e80d4b2bf925b2fef87ebd7bc64ca59f378871b0af48977308936521589860552f5c147092d031b92351badc5f46427e",
    ),
    "march": dict(
        uefi_sha384="759990eeb41a221879ebb42e7ea054aca8e64c7e54a7fdcf152e59a916f062a769c31171b574e51d7f04db4af7c704bf",
        endorsement_sha256="0fd1fd5ab5bcafa793884e25d23ed4f76777c4e8d8e5973c28e6dcc1e99a3051",
        cfv_sha384="7f42c2abd8a64fb0d9377ca7494aacc84844179b2f6498a027382a235dea798c23f4cc350c1b583514f37719c24d54e5",
    ),
}
RTMR0_KINDS = {"may": "observed", "june": "derived", "march": "synthetic-mixed-pair"}
REFERENCE = "may"
# The ``may`` build's signed values as a one-build index carries them (Google's
# ``c1ee9c16....binarypb``: signer not_after, SEV-SNP SVN and per-vCPU measurements of the GCE
# family block, TDX SVN and MRTD).
REFERENCE_SIGNER_NOT_AFTER = "2031-05-05T20:01:05Z"
REFERENCE_SNP_MEASUREMENTS = {
    "2": "409c325921987e4f90b7635069b4ecc9976b8b0e5e9db2d9355adfc42d9f84de94ce189b1867b71d8f35ec5d6a698175",
    "4": "49d8c7eee5877a3a47a6880c1da2dbe35dd73c458937a84fba18737ed1f6295c330cc560cc9729214a70d2e2acfb0f5e",
    "8": "3eac82a90d2d08dd5c8d5923c571cd80a612bd60f0042d5b33888ec9e6e91b6d8248f780fa7c799418d87abb41c998cc",
    "16": "7d3bd7b0f3b86cd077e9c64c61ad55e8aed5caef37629993ee0753dc7aa4acbcf97f08d1cb07d4217b8227aa3a1d9f0b",
    "24": "d665fb93fd3f85d737e237395aab61e120969a384043e9006715efd0d5799e73463ab834c296ba4ad9832295f8ee5744",
    "32": "7805939520abed0fda9df9f6847c0486981af03aa614b17a7677782abc48139c5fa315e85e4117d63c577d11f8547a5c",
    "48": "f8a95589b07054c84022e57d826dc76a0ea3c0b7bf3494bc0082c8bece606b4b815f41ae74f2a7e791ccf59240c9e72b",
    "64": "57425c35eedf9c2805adb3df001a86f0e4287977f522ae748a81ff9ffb81c053c3a4017c2caddc51d040d48fb38ca6dc",
    "80": "b5c1d1b308006b015f3342305c45b572e3c61fd6b99a2f8ea37b46b49d2bab090d4f9f888728ac7ecc7c541b8941496c",
    "96": "453c9310b00ed9a5c259cc2943ef15273b7edc2d1ee20a6739798b9759ac053f46126f9f966c93456d7088cb6ff9f4fc",
    "112": "93a59818644d261b966f0a52d85cf011a8740a0ffd53794d9d161885aab43af3b784108e6eba6be3d937470b361808f5",
    "128": "2e473f04b08f3c73b5aca0729ebf002983fd8dc35c9cb4371669b9f4663ed1dabaef06d5c016ba3f9c755d1311d45269",
    "224": "f9b391d751b5951849f2ad954aa0ea433ccbb4a7ce8c63fd918d3a10411f83675e53ed17b707bb7f6883d832a30aa9ed",
    "240": "dfb4cc2f4c35f6708d213a47c7f572c9c8dd47424ccd822dee247b89d068616920fab8249e617b19f41dd83385716126",
}
REFERENCE_TDX_MRTD = "c1ee9c16e3afc506cfe042c5b846a368528f3b37618eafb27469bc114cf914e9222c91618470e7f2b28ac360968270a5"
REFERENCE_SVN = 2
# Known PCR0 values (prefix, suffix), checked against the rule on every run.
NAMED_PCR0 = {
    (2, "sev-snp"): ("50597A27", "C515E"),
    (3, "sev-snp"): ("23F5CCCA", "96B4F"),
    (2, "tdx"): ("0CCA9EC1", "9F802"),
    (2, "sev"): ("A0B5FF33", "B2A85"),
}
# Known RTMR0 prefixes, checked on every run.
NAMED_RTMR0 = {
    ("rtmr0", "may"): "7F0DEBCE",
    ("rtmr0", "june"): "EB5C5294",
    ("rtmr0", "march"): "EA1BB207",
    ("rtmr0_updated_dbx", "may"): "B429FB03",
}

# The provenance builds: the playbook's class defaults (cpu-tee-vm.yml, the GCP predict task).
PROVENANCE_ROWS = {
    "tdx": [(4, "c3-standard-4"), (8, "c3-standard-8"), (22, "c3-standard-22")],
    "sev-snp": [(2, "n2d-standard-2"), (4, "n2d-standard-4")],
}
# The TDX build's pd1 rows (the two shapes with a pd1 profile).
PD1_ROWS = [(4, "c3-standard-4", "pd1"), (8, "c3-standard-8", "pd1")]
SECURE_BOOT = {"tdx": False, "sev-snp": True}
MANIFESTS = {"tdx": "inputs-2dc7-tdx.json", "sev-snp": "inputs-2dc7-snp.json"}
# The 1.11.0 TDX image's verity root hash (as in gcp_prediction/produce.py), for the static line.
ROOTHASH = "405c92d3903bd2f80624877871eea3144b0b7ac67aadbc8c1ae0c6914dc14cba"
# The dbx initial state: one stock log of Canonical's image (whose dbx update is the committed one)
# per distinct log, re-read on every run, and the dbx events recorded by measured boots of an image
# created with that update (literals; their raw logs' sha256).
STOCK_LOGS = FIXTURES / "gcp_platform_profiles"
STOCK_DBX_LOGS = (
    "stock-tdx4-a-off.ccel",
    "stock-tdx4-a-on.ccel",
    "stock-tdx8-a-off.ccel",
    "stock-tdx8-a-on.ccel",
    "stock-snp2-a.tpmlog",
    "stock-snp4-a.tpmlog",
)
MEASURED_DBX_EVENT = {
    "sha256": "BCC3309A60C8FAB0ED90E1C15DEEC7A18DE9F65D318AF79C0F3F7BB7701CC3AD",
    "sha384": (
        "0A4F1F256F608A36DC75E25CC15533463D0CFCDFD6160F06F9F4CEC7D0C4B53540B298077C028370BBF2FA"
        "93D25017A0"
    ),
}
MEASURED_BOOT_LOGS = {
    "diag-tdx-authdbx-1/boot1": "d73a30b41dc6d78615510baaef5e68c0eaa26b6a0ab1fa532ef36f274b7f9fd7",
    "diag-tdx-authdbx-1/boot2": "e5867df7c21ec0d4d82cf852f2b1eaede981b0b5f414922f51081a68df1c8478",
    "diag-snp-authdbx-1/boot1": "0f0a6e976099a6b0b29e440bfd56cea40cccf1db3afdcf7e34c3669d3d32641c",
    "diag-snp-authdbx-1/boot2": "8f00ad4eda13206c72751fc50936c5eac8e493656739458c1edfd1dde6a7552a",
}
DBX_RULE = (
    "a dbx initial state that is a signed EFI_VARIABLE_AUTHENTICATION_2 replaces Google's default "
    "dbx: every boot measures its payload (the signature lists after EFI_TIME and the "
    "WIN_CERTIFICATE, stripped by its dwLength)"
)
IMAGE_BYTES = b"synthetic sealed GCP qcow2 (test fixture)\n"
TDX_RUNTIME_RTMR3 = (
    hashlib.sha384(b"synthetic predicted runtime RTMR3 (test fixture)")
    .hexdigest()
    .upper()
)


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / filename)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


predictor = _load("gcp_fixture_predictor", "gcp-predict-measurements.py")
provenance_script = _load("gcp_fixture_provenance", "guest-image-provenance.py")
ccel = _load("gcp_fixture_ccel", "tdx-ccel.py")
tool = predictor._profile_tool()


def _fail(message: str) -> None:
    raise SystemExit(f"produce_gcp_cross_repo_fixtures: {message}")


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def render_vectors(document: dict[str, Any]) -> bytes:
    """The rules vectors' committed form: sorted keys, one-space indent, one trailing newline."""
    return (
        json.dumps(document, indent=1, sort_keys=True, ensure_ascii=True) + "\n"
    ).encode("ascii")


# --- GCE measurement rules ---------------------------------------------------------------------------------------


def pcr0_vectors() -> dict[str, Any]:
    vectors = []
    for svn in (2, 3):
        for technology, code in model.GCE_PCR0_TECHNOLOGIES.items():
            value = model.gce_pcr0(svn, technology)
            named = NAMED_PCR0.get((svn, technology))
            if named and not (value.startswith(named[0]) and value.endswith(named[1])):
                _fail(f"gce_pcr0({svn}, {technology}) = {value}, not {named[0]}...")
            vectors.append(
                {
                    "svn": svn,
                    "technology": technology,
                    "technology_byte": code,
                    "pcr0": value,
                }
            )
    return {
        "rule": model.PCR0_RULE,
        "technologies": dict(model.GCE_PCR0_TECHNOLOGIES),
        "vectors": vectors,
    }


def _template_from_extract(
    extract: dict[str, Any], profile_sha256: str
) -> tuple[dict[str, Any], str]:
    """The template of an RTMR0 extract (the TD HOB event, the CFV event, then the rest) and the
    CCEL's own CFV."""
    events = extract["events"]["RTMR0"]
    if len(events) < 3:
        _fail("an RTMR0 extract carries the HOB, the CFV and at least one later event")
    (hob_type, hob, _), (cfv_type, cfv, _) = events[0], events[1]
    if (hob_type, cfv_type) != (
        model.EV_EFI_HANDOFF_TABLES2,
        model.EV_EFI_PLATFORM_FIRMWARE_BLOB2,
    ):
        _fail("the RTMR0 extract does not open with the TD HOB and the CFV event")
    if model.replay((bytes.fromhex(item[1]) for item in events), "sha384") != (
        extract["registers"]["RTMR0"]
    ):
        _fail("the RTMR0 extract does not replay to its recorded register")
    template = {
        "profile_id": PROFILE_ID,
        "profile_sha256": profile_sha256,
        "before_cfv": model.rtmr0_before_cfv(bytes.fromhex(hob)).hex().upper(),
        "after_cfv": [item[1].upper() for item in events[2:]],
    }
    return template, cfv.lower()


def rtmr0_vectors(
    evidence: dict[str, Any], era: dict[str, bytes], appended: bytes
) -> dict[str, Any]:
    manifest = _json(PREDICTION_FIXTURES / MANIFESTS["tdx"])
    profile = tool.load_profile(PROFILES_ROOT, PROFILE_ID)
    profile_sha256 = tool.document_sha256(profile)
    out: dict[str, Any] = {}
    for key, boot, dbx, builds in (
        ("rtmr0", "tdx-orig-1", era["dbx"], ("may", "june", "march")),
        ("rtmr0_updated_dbx", "tdx-orig-1-boot2", appended, ("may",)),
    ):
        template, observed_cfv = _template_from_extract(evidence[boot], profile_sha256)
        modelled, _events = model.rtmr0_template(
            manifest,
            profile,
            era,
            dbx,
            profile_sha256=profile_sha256,
            secure_boot=False,
        )
        if modelled != template:
            _fail(f"{boot}: the model's template is not the CCEL extract's")
        if observed_cfv != BUILDS["may"]["cfv_sha384"]:
            _fail(f"{boot}: the CCEL's CFV is not the may build's (UEFI 53c558fe)")
        vectors = []
        for build in builds:
            value = model.evaluate_rtmr0_template(template, BUILDS[build]["cfv_sha384"])
            if not value.startswith(NAMED_RTMR0[(key, build)]):
                _fail(f"{key} with the {build} CFV = {value}")
            if build == "may" and value != evidence[boot]["registers"]["RTMR0"]:
                _fail(f"{boot}: the template at its own CFV is not its observed RTMR0")
            vectors.append(
                {
                    "build": build,
                    "kind": RTMR0_KINDS[build],
                    "uefi_sha384": BUILDS[build]["uefi_sha384"],
                    "endorsement_sha256": BUILDS[build]["endorsement_sha256"],
                    "cfv_sha384": BUILDS[build]["cfv_sha384"],
                    "rtmr0": value,
                }
            )
        out[key] = {
            "source": {
                "boot": boot,
                "ccel_sha256": CCEL_SHA256[boot],
                "extract": "tests/fixtures/gcp_prediction/evidence-events.json",
                "dbx": (
                    "era default"
                    if key == "rtmr0"
                    else "era default with the image's update appended"
                ),
            },
            "td_hob_digest": evidence[boot]["events"]["RTMR0"][0][1].lower(),
            "observed_cfv_sha384": observed_cfv,
            "template": template,
            "vectors": vectors,
        }
    return out


def dbx_initial_state_vectors() -> dict[str, Any]:
    """The signed update, its payload and the dbx event every boot measures, checked against the
    committed stock logs and the measured boots' values."""
    update = DBX_UPDATE.read_bytes()
    payload = model.authenticated_update_payload(update)
    data = model.uefi_variable_data(model.EFI_IMAGE_SECURITY_DATABASE, "dbx", payload)
    event = {
        "type": model.EV_EFI_VARIABLE_DRIVER_CONFIG,
        "sha256": hashlib.sha256(data).hexdigest().upper(),
        "sha384": hashlib.sha384(data).hexdigest().upper(),
    }
    if {key: event[key] for key in ("sha256", "sha384")} != MEASURED_DBX_EVENT:
        _fail(
            "the committed update's dbx event is not the one the measured boots recorded"
        )
    stock = {}
    for name in STOCK_DBX_LOGS:
        raw = (STOCK_LOGS / name).read_bytes()
        dbx_events = [
            item
            for item in ccel.parse_event_log(raw)
            if item.event_type == model.EV_EFI_VARIABLE_DRIVER_CONFIG
            and tool.uefi_variable(item.data)[1] == "dbx"
        ]
        algorithm, key = (
            (ccel.TPM_ALG_SHA384, "sha384")
            if name.endswith(".ccel")
            else (ccel.TPM_ALG_SHA256, "sha256")
        )
        if (
            len(dbx_events) != 1
            or dbx_events[0].data != data
            or dbx_events[0].digests[algorithm].hex().upper() != event[key]
        ):
            _fail(f"{name}: its dbx event is not the committed update's payload")
        stock[name] = hashlib.sha256(raw).hexdigest()
    return {
        "rule": DBX_RULE,
        "update": {
            "file": "tests/fixtures/gcp_dbx/dbxupdate_x64.bin",
            "bytes": len(update),
            "sha256": hashlib.sha256(update).hexdigest(),
        },
        "payload": {
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        },
        "event": event,
        "observed": {"stock": stock, "diagnostic": dict(MEASURED_BOOT_LOGS)},
    }


def reference_index() -> dict[str, Any]:
    """The canonical one-build ``chutes.gce-firmware-index.v1`` of the reference build."""
    build = BUILDS[REFERENCE]
    return {
        "schema": predictor.INDEX_SCHEMA,
        "root_sha256": GCE_CC_TCB_ROOT_SHA256,
        "valid_until": REFERENCE_SIGNER_NOT_AFTER,
        "builds": [
            {
                "uefi_sha384": build["uefi_sha384"],
                "endorsement_sha256": build["endorsement_sha256"],
                "signer_not_after": REFERENCE_SIGNER_NOT_AFTER,
                "snp": {
                    "svn": REFERENCE_SVN,
                    "measurements": dict(REFERENCE_SNP_MEASUREMENTS),
                },
                "tdx": {"svn": REFERENCE_SVN, "mrtds": [REFERENCE_TDX_MRTD]},
                "cfv_sha384": build["cfv_sha384"],
            }
        ],
    }


def rules_vectors() -> dict[str, Any]:
    evidence = _json(PREDICTION_FIXTURES / "evidence-events.json")
    era = tool.era_values(tool.load_era(PROFILES_ROOT, ERA))
    appended = model.dbx_after_update(era["dbx"], DBX_UPDATE.read_bytes())
    build = BUILDS[REFERENCE]
    return {
        "schema": VECTORS_SCHEMA,
        "producer": "tests/fixtures/produce_gcp_cross_repo_fixtures.py",
        "pcr0": pcr0_vectors(),
        **rtmr0_vectors(evidence, era, appended),
        "dbx_initial_state": dbx_initial_state_vectors(),
        "reference_build": {
            "build": REFERENCE,
            "uefi_sha384": build["uefi_sha384"],
            "endorsement_sha256": build["endorsement_sha256"],
            "svn": REFERENCE_SVN,
            "cfv_sha384": build["cfv_sha384"],
            "firmware_index_sha256": predictor.sha256_hex(
                predictor.canonical_bytes(reference_index())
            ),
        },
    }


# --- GCP provenance ---------------------------------------------------------------------------------------


def _manifest(tee_type: str) -> dict[str, Any]:
    """The committed 1.11.0 digest manifest (``inputs-2dc7-*.json``) carrying the static
    ``grub.cfg``."""
    manifest = _json(PREDICTION_FIXTURES / MANIFESTS[tee_type])
    release = _json(PREDICTION_FIXTURES / "static-golden.json")["kernel_release"]
    cmdline = model.gcp_static_cmdline(ROOTHASH, debug_build=False)
    grub_cfg = model.render_static_grub_cfg(release, cmdline)
    manifest["boot"]["grub_cfg"] = {
        "bytes": grub_cfg.hex(),
        "digests": model.digests_of(grub_cfg),
    }
    manifest["boot"]["kernel_cmdline"] = cmdline
    return manifest


def predicted_provenance(
    tee_type: str, directory: Path, topology: str | None = None
) -> bytes:
    """The bytes ``guest-image-provenance.py --prepare-only`` writes for one GCP class (and,
    with ``topology``, for that disk topology's rows)."""
    image = directory / f"{VERSION}.qcow2"
    image.write_bytes(IMAGE_BYTES)
    write_cpu_build_identity(image, dev_identity=True)
    base = image.with_suffix("")
    index = directory / "gce-firmware-index.json"
    index.write_bytes(predictor.canonical_bytes(reference_index()))
    prediction = predictor.predict(
        inputs=_manifest(tee_type),
        tee_type=tee_type,
        secure_boot=SECURE_BOOT[tee_type],
        dbx_update=DBX_UPDATE.read_bytes(),
        index_bytes=index.read_bytes(),
        reference_uefi=None,
        posture=predictor.development_posture(
            Path(f"{base}.build-identity.json").read_bytes(), False
        ),
        era=ERA,
        rows=PD1_ROWS if topology == "pd1" else PROVENANCE_ROWS[tee_type],
        rtmr3=TDX_RUNTIME_RTMR3 if tee_type == "tdx" else None,
    )
    prediction_path = Path(f"{base}.gcp-prediction.json")
    prediction_path.write_bytes(predictor.canonical_bytes(prediction))
    output = Path(f"{base}.provenance.json")
    argv = [
        "guest-image-provenance.py",
        "--image",
        str(image),
        "--role",
        "chute",
        "--provider",
        "gcp",
        "--tee-type",
        tee_type,
        "--version",
        VERSION,
        "--debug-build",
        "false",
        "--debug-logging",
        "false",
        "--predicted-gcp-measurements",
        str(prediction_path),
        "--gce-firmware-index",
        str(index),
        "--prepare-only",
        "--output",
        str(output),
    ]
    if tee_type == "sev-snp":
        argv += ["--processor-model", "Milan"]
    if topology is not None:
        argv += ["--gcp-topology", topology]
    with contextlib.redirect_stdout(io.StringIO()):
        status = provenance_script.main(argv)
    if status != 0:
        _fail(f"guest-image-provenance.py refused the {tee_type} build ({status})")
    payload = output.read_bytes()
    provenance_script.load_cpu_provenance(output)
    return payload


def build_fixtures() -> dict[str, bytes]:
    """Every fixture's bytes, by file name (deterministic; temporary files only)."""
    fixtures = {VECTORS_NAME: render_vectors(rules_vectors())}
    for tee_type, name in PROVENANCE_NAMES.items():
        with tempfile.TemporaryDirectory(prefix="gcp-provenance-") as raw:
            fixtures[name] = predicted_provenance(tee_type, Path(raw))
    with tempfile.TemporaryDirectory(prefix="gcp-provenance-pd1-") as raw:
        fixtures[PD1_PROVENANCE_NAME] = predicted_provenance("tdx", Path(raw), "pd1")
    return fixtures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--check", action="store_true", help="verify every fixture; write nothing"
    )
    args = parser.parse_args(argv)
    fixtures = build_fixtures()
    status = 0
    for name, payload in fixtures.items():
        path = FIXTURES / name
        if args.check:
            current = path.read_bytes() if path.is_file() else None
            if current != payload:
                print(f"MISMATCH {path}")
                status = 1
            else:
                print(f"ok {path}")
        else:
            path.write_bytes(payload)
            print(f"wrote {path}")
    return status


if __name__ == "__main__":
    sys.exit(main())
