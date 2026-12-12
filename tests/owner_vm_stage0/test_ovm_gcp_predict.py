"""The owner-VM stage 0's GCP prediction tool (guest-tools/scripts/owner-vm-stage0-gcp-predict.py): the
managed predictor's own ``predict`` over a stage-0 identity, validated in full and
bound into the posture, while the managed predictor and its documents stay byte-identical.
"""

import hashlib
import importlib.util
import json
import re
import shutil
import sys

import pytest

from .conftest import REPO_ROOT

SCRIPTS = REPO_ROOT / "guest-tools/scripts"
TOOL = SCRIPTS / "owner-vm-stage0-gcp-predict.py"


def _load(name, path):
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


tool = _load("ovm_stage0_gcp_predict", TOOL)
# The managed predictor's own tests' fixtures (committed manifests, index, dbx update, profiles).
managed = _load(
    "ovm_managed_gcp_prediction_tests", REPO_ROOT / "tests/unit/test_gcp_prediction.py"
)


def _identity(**changes) -> dict:
    """A valid GCP SEV-SNP chutes.owner-vm-stage0-build-identity v1 (cpu-build-identity.py owner-vm-stage0)."""
    document = {
        "schema": "chutes.owner-vm-stage0-build-identity",
        "version": 1,
        "source": {"repository": "sek8s", "commit": "c" * 40, "tree_clean": True},
        "build_inputs_sha256": "b" * 64,
        "stage0": {
            "release": "s0-2604.1",
            "backend": "gcp",
            "tee_type": "sev-snp",
            "channel": "development",
        },
        "trust_anchors": {
            "claim_token_keys": [{"key_id": "1" * 64, "sha256": "2" * 64}],
            "launch_public_key_id": None,
            "launch_public_key_sha256": None,
            "api_ca_sha256": None,
            "managed_control_url": None,
        },
        "dev_identity": True,
    }
    for path, value in changes.items():
        target = document
        *parents, last = path.split(".")
        for name in parents:
            target = target[name]
        if value is KeyError:
            del target[last]
        else:
            target[last] = value
    return document


def _canonical(document) -> bytes:
    """The bytes cpu-build-identity.py writes (canonical_bytes)."""
    return (
        json.dumps(
            document, sort_keys=True, separators=(",", ":"), ensure_ascii=True
        ).encode()
        + b"\n"
    )


def _posture(document, tee_type="sev-snp", anchor_root=None):
    return tool.stage0_posture(_canonical(document), False, tee_type, anchor_root)


# The committed anchor files a production identity is checked against.
ANCHORS = "guest-tools/owner-vm-stage0-anchors"
DEV_KEY_ID = "8b05e713cbeb98304e5a6aee5dcfcfaf63418808740c8fe03a59f826a87c8e46"
DEV_KEY_FILE_SHA256 = "ca87990b9cef19dfb35957f83b4279c4cee4d4044e95f8dd1da251a1715709bd"
PRODUCTION = {"stage0.channel": "production", "dev_identity": False}


def _anchor_root(directory, backends, *, deny_list=True):
    """A repository-shaped root with this repository's dev-anchor deny list (unless ``deny_list`` is false)
    and a production anchor reference naming ``backends`` (``{}`` writes state none; ``None`` writes no
    reference)."""
    anchors = directory / ANCHORS
    anchors.mkdir(parents=True)
    if deny_list:
        shutil.copy(REPO_ROOT / ANCHORS / "dev-anchors.json", anchors)
    if backends is not None:
        (anchors / "production-reference.json").write_text(
            json.dumps(
                {
                    "schema": "chutes.owner-vm-stage0-production-anchors",
                    "version": 1,
                    "state": "issued" if backends else "none",
                    "backends": backends,
                }
            )
        )
    return directory


# The managed predictor's three files, pinned: any change to them fails this test.
PREDICTOR_SHA256 = {
    "gcp-predict-measurements.py": "1a8ebad8b9331bd3a72827a3ee3fd46e1ff80892bf3ae23271225e13b59db0cd",
    "gcp_prediction.py": "59451e261b7b7e33fea38ddf858c5eecf33a5daa8874e2115b057b90d0730de9",
    "gcp-platform-profile.py": "f56bf07f20277c587b569373e512aacc133750e573aa7d217ba318be08de75df",
}
# The pd1 ACPI variant a production build leaves out: one zone (provisional).
PROVISIONAL_PD1_VARIANTS = {"tdx-c3-standard-4-acpi2-pd1"}
# The fourth ACPI generation's pd1 variants (Google's build 0ab78da0; GCP-ACPI2-QUAL-20261211),
# committed after the recorded pd1 rows (d0t-9a874287-pd1-rows.json): each pd1 row's predicted
# alternatives are the recorded ones with these inserted after the row's acpi3-pd1.
ACPI4_PD1_VARIANTS = ("tdx-c3-standard-4-acpi4-pd1", "tdx-c3-standard-8-acpi4-pd1")


def _without_acpi4(rows):
    """The rows with the acpi4 pd1 alternatives taken off (the recorded rows predate them)."""
    out = []
    for row in rows:
        row = dict(row)
        row["rtmr0_alternatives"] = [
            alt
            for alt in row["rtmr0_alternatives"]
            if alt["rtmr0_template"]["profile_id"] not in ACPI4_PD1_VARIANTS
        ]
        out.append(row)
    return out


# The GCP provenance prediction fixtures, pinned the same way.
FIXTURE_SHA256 = {
    "gcp_predicted_provenance_tdx_v1.json": "0ae0fe190fe2eb0b6176cbf63f0dab5bd6c6cae538ad44d95a0406fcd7f9814e",
    "gcp_predicted_provenance_snp_v1.json": "f585823a69d6d234c9fa70b53d877dad4c91a7102347a1d629d062f899c03124",
    "gcp_predicted_provenance_tdx_pd1_v1.json": "9fb97305c64387542cb0e46d96e19ab6b5da189e712fcbe4dbf31902c066dba6",
}


def test_the_managed_predictor_is_untouched():
    """The stage-0 tool leaves the managed predictor alone: the predictor files and the GCP provenance
    fixtures are the pinned bytes, and the managed posture names no build identity kind.
    """
    for name, digest in PREDICTOR_SHA256.items():
        assert hashlib.sha256((SCRIPTS / name).read_bytes()).hexdigest() == digest, name
    for name, digest in FIXTURE_SHA256.items():
        path = REPO_ROOT / "tests/fixtures" / name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, name
    text = (SCRIPTS / "gcp-predict-measurements.py").read_text()
    assert "build_identity_kind" not in text and "owner-vm-stage0" not in text
    assert set(
        managed.predictor.development_posture(managed._sidecar(True), False)
    ) == {
        "debug_build",
        "dev_identity",
        "posture",
    }


def test_a_stage0_posture_binds_its_identity():
    document = _identity()
    posture = _posture(document)
    canonical = _canonical(document)
    assert posture == {
        "debug_build": False,
        "dev_identity": True,
        "posture": "development",
        "build_identity_kind": "owner-vm-stage0",
        "build_identity_schema": "chutes.owner-vm-stage0-build-identity",
        "build_identity_sha256": hashlib.sha256(canonical).hexdigest(),
    }
    with pytest.raises(
        tool.Stage0IdentityError, match="owner-vm-stage0-build-identity v1"
    ):
        tool.stage0_posture(managed._sidecar(True), False, "sev-snp")
    with pytest.raises(tool.Stage0IdentityError, match="named TEE"):
        _posture(document, tee_type=None)


@pytest.mark.parametrize(
    "changes, tee_type, message",
    [
        # The channel and dev_identity agree (development and true, production and false).
        ({"dev_identity": False}, "sev-snp", "development identity"),
        ({"stage0.channel": "production"}, "sev-snp", "development identity"),
        ({"stage0.channel": "staging"}, "sev-snp", "development identity"),
        (
            {
                "stage0.channel": "production",
                "dev_identity": False,
                "source.tree_clean": False,
            },
            "sev-snp",
            "production stage-0 build identity is of a clean tree",
        ),
        ({}, "tdx", "not the GCP tdx this prediction is for"),
        ({"stage0.tee_type": "tdx"}, "sev-snp", "not the GCP sev-snp"),
        ({"stage0.backend": "bare-metal"}, "sev-snp", "bare-metal sev-snp build"),
        (
            {"trust_anchors.managed_control_url": "https://cvm.chutes.test"},
            "sev-snp",
            "no bare-metal anchor",
        ),
        (
            {"trust_anchors.launch_public_key_id": "3" * 64},
            "sev-snp",
            "no bare-metal anchor",
        ),
        ({"trust_anchors.api_ca_sha256": "4" * 64}, "sev-snp", "no bare-metal anchor"),
        ({"trust_anchors.claim_token_keys": []}, "sev-snp", "no valid claim-token key"),
        (
            {
                "trust_anchors.claim_token_keys": [
                    {"key_id": "9" * 64, "sha256": "0" * 64},
                    {"key_id": "1" * 64, "sha256": "0" * 64},
                ]
            },
            "sev-snp",
            "sorted and distinct",
        ),
        # No stage 0 records a customer-image store CA (public TLS to GCS only).
        ({"trust_anchors.image_ca_sha256": None}, "sev-snp", "exactly their keys"),
        ({"trust_anchors.image_ca_sha256": "5" * 64}, "sev-snp", "exactly their keys"),
        ({"trust_anchors.extra": None}, "sev-snp", "exactly their keys"),
        ({"source.commit": "abc"}, "sev-snp", "source is not valid"),
        ({"source.tree_clean": "yes"}, "sev-snp", "source is not valid"),
        ({"source.repository": "sek8s-fork"}, "sev-snp", "source is not valid"),
        ({"build_inputs_sha256": "x"}, "sev-snp", "build_inputs_sha256"),
        ({"stage0.release": "2604.1"}, "sev-snp", "stage0 block"),
        ({"stage0.extra": 1}, "sev-snp", "stage0 block"),
        ({"trust_anchors": KeyError}, "sev-snp", "exactly its keys"),
        ({"extra": 1}, "sev-snp", "exactly its keys"),
    ],
)
def test_a_stage0_identity_outside_its_grammar_is_refused(changes, tee_type, message):
    with pytest.raises(tool.Stage0IdentityError, match=message):
        _posture(_identity(**changes), tee_type=tee_type)


def test_a_stage0_identity_names_an_accepted_source_repository():
    """Both source repository names the tool accepts pass."""
    for repository in ("chutes-vm-images", "sek8s"):
        _posture(_identity(**{"source.repository": repository}), tee_type="sev-snp")


def test_a_minimal_or_contradictory_stage0_sidecar_is_refused():
    for document in (
        {
            "schema": "chutes.owner-vm-stage0-build-identity",
            "version": 1,
            "dev_identity": True,
        },
        {
            "schema": "chutes.owner-vm-stage0-build-identity",
            "version": 1,
            "dev_identity": False,
        },
        _identity(**{"dev_identity": False, "source.tree_clean": False}),
    ):
        with pytest.raises(tool.Stage0IdentityError):
            _posture(document)


def test_only_the_recorders_exact_bytes_are_read():
    """build_identity_sha256 is the sidecar file's own digest: a stage-0 identity is read only in the
    canonical form its recorder writes, with no repeated key and an integer version.
    """
    canonical = _canonical(_identity())
    assert (
        _posture(_identity())["build_identity_sha256"]
        == hashlib.sha256(canonical).hexdigest()
    )
    text = canonical.decode()
    for identity in (
        json.dumps(_identity()).encode(),  # spaces
        json.dumps(_identity(), sort_keys=True, separators=(",", ":")).encode(),
        canonical + b"\n",
        b" " + canonical,
        json.dumps(
            dict(reversed(list(_identity().items()))), separators=(",", ":")
        ).encode()
        + b"\n",  # key order
        text.replace(
            '"s0-2604.1"', '"\\u00730-2604.1"'
        ).encode(),  # an escaped character
    ):
        with pytest.raises(tool.Stage0IdentityError, match="canonical JSON"):
            tool.stage0_posture(identity, False, "sev-snp")
    repeated = text.replace(
        '"dev_identity":true,', '"dev_identity":false,"dev_identity":true,'
    )
    assert repeated != text
    with pytest.raises(
        tool.Stage0IdentityError, match="repeats the key 'dev_identity'"
    ):
        tool.stage0_posture(repeated.encode(), False, "sev-snp")
    for version in ("true", "1.0"):
        changed = text.replace('"version":1', f'"version":{version}')
        assert changed != text
        with pytest.raises(
            tool.Stage0IdentityError, match="owner-vm-stage0-build-identity v1"
        ):
            tool.stage0_posture(changed.encode(), False, "sev-snp")
    with pytest.raises(tool.Stage0IdentityError, match="non-JSON constant NaN"):
        tool.stage0_posture(
            text.replace('"version":1', '"version":1,"x":NaN').encode(),
            False,
            "sev-snp",
        )
    with pytest.raises(tool.Stage0IdentityError, match="not JSON"):
        tool.stage0_posture(
            text.replace("s0-2604.1", "s0-2604\u00e9").encode(), False, "sev-snp"
        )


def test_a_stage0_prediction_has_the_managed_registers_and_names_its_kind():
    stage0 = managed._predict(
        "sev-snp", posture=_posture(_identity()), rows=[(2, "n2d-standard-2")]
    )
    plain = managed._predict(
        "sev-snp", posture=managed.DEVELOPMENT, rows=[(2, "n2d-standard-2")]
    )
    assert stage0["rows"] == plain["rows"] and stage0["events"] == plain["events"]
    assert stage0["posture"]["build_identity_kind"] == "owner-vm-stage0"
    assert "build_identity_kind" not in plain["posture"]


def test_the_cli_writes_a_stage0_prediction_the_managed_loader_refuses(tmp_path):
    """The tool's CLI over the committed SEV-SNP manifest: the prediction carries the kind, the binding and
    this tool's digest beside the unchanged predictor digests; guest-image-provenance.py's managed loader
    refuses it; a refused identity writes nothing."""
    manifest = tmp_path / "inputs.json"
    manifest.write_text(json.dumps(managed._static_manifest("inputs-2dc7-snp.json")))
    index = tmp_path / "index.json"
    index.write_bytes(managed._index_bytes())
    identity = tmp_path / "identity.json"
    identity.write_bytes(_canonical(_identity()))
    out = tmp_path / "prediction.json"
    argv = [
        "predict",
        "--inputs",
        str(manifest),
        "--tee-type",
        "sev-snp",
        "--dbx-update",
        str(managed.DBX_UPDATE),
        "--firmware-index",
        str(index),
        "--build-identity",
        str(identity),
        "--debug-build",
        "false",
        "--era",
        managed.ERA,
        "--row",
        "2=n2d-standard-2",
        "--out",
        str(out),
    ]
    assert tool.main(argv) == 0
    prediction = json.loads(out.read_text())
    assert prediction["posture"]["build_identity_kind"] == "owner-vm-stage0"
    assert (
        prediction["inputs"]["owner_vm_stage0_predictor"]
        == hashlib.sha256(TOOL.read_bytes()).hexdigest()
    )
    assert prediction["inputs"]["predictor"] == managed.predictor.predictor_sources()
    provenance = _load(
        "ovm_guest_image_provenance", SCRIPTS / "guest-image-provenance.py"
    )
    with pytest.raises(
        ValueError, match="managed loader reads only managed predictions"
    ):
        provenance.load_predicted_gcp_measurements(
            out,
            index,
            tee_type="sev-snp",
            role="chute",
            version="1.14.0",
            acceptance="endorsed",
            debug_build=False,
            dev_identity=True,
            processor_model="Milan",
        )
    identity.write_bytes(_canonical(_identity(dev_identity=False)))
    out.unlink()
    assert tool.main(argv) == 1 and not out.exists()
    assert (
        tool.main(
            [
                "inputs",
                "--disk",
                "x",
                "--esp",
                "x",
                "--boot",
                "x",
                "--dbx-update",
                "x",
                "--kernel-release",
                "x",
                "--out",
                "x",
            ]
        )
        == 2
    )


def test_a_gcp_tdx_stage0_predicts_the_owner_vms_pd1_rows_only(
    tmp_path, capsys, monkeypatch
):
    """A GCP TDX owner VM always boots with its owner-os NVMe disk, which is the pd1
    topology, so the stage-0 tool refuses a boot-disk-only TDX row (no owner VM has that RTMR0) and writes
    the pd1 rows over their tdx-c3-standard-N-pd1 profiles."""
    manifest = tmp_path / "inputs.json"
    manifest.write_text(json.dumps(managed._static_manifest("inputs-2dc7-tdx.json")))
    index = tmp_path / "index.json"
    index.write_bytes(managed._index_bytes())
    identity = tmp_path / "identity.json"
    identity.write_bytes(_canonical(_identity(**{"stage0.tee_type": "tdx"})))
    rtmr3 = tmp_path / "rtmr3"
    rtmr3.write_text("f26edc6b" + "0" * 88 + "\n")
    out = tmp_path / "prediction.json"

    def argv(*rows):
        command = [
            "predict",
            "--inputs",
            str(manifest),
            "--tee-type",
            "tdx",
            "--dbx-update",
            str(managed.DBX_UPDATE),
            "--firmware-index",
            str(index),
            "--build-identity",
            str(identity),
            "--debug-build",
            "false",
            "--era",
            managed.ERA,
            "--rtmr3",
            str(rtmr3),
            "--out",
            str(out),
        ]
        for row in rows:
            command += ["--row", row]
        return command

    for rows in (
        ("4=c3-standard-4",),
        ("4=c3-standard-4:pd1", "8=c3-standard-8"),
        ("4",),
    ):
        assert tool.main(argv(*rows)) == 1 and not out.exists(), rows
        assert "the owner VM's topologies only" in capsys.readouterr().err
    assert tool.main(argv("4=c3-standard-4:pd1", "8=c3-standard-8:pd1")) == 0
    prediction = json.loads(out.read_text())
    assert [
        (row["vcpus"], row["topology"], row["rtmr0_template"]["profile_id"])
        for row in prediction["rows"]
    ] == [
        (4, "pd1", "tdx-c3-standard-4-pd1"),
        (8, "pd1", "tdx-c3-standard-8-pd1"),
    ]
    assert prediction["secure_boot"] is False  # the TDX class posture
    assert prediction["posture"]["build_identity_kind"] == "owner-vm-stage0"
    # The ACPI host variants: a development stage 0 records each pd1 row's variants as exact RTMR0
    # alternatives (acpi3-pd1 and acpi4-pd1 stock-qualified, acpi2-pd1 provisional); a production
    # one leaves every variant that is not
    # stock-qualified out; then the pd1-detached boot-order variant of each that has one (acpi3's and, since
    # 2026-12-12, acpi4's).
    assert [
        [alt["rtmr0_template"]["profile_id"] for alt in row["rtmr0_alternatives"]]
        for row in prediction["rows"]
    ] == [
        [
            "tdx-c3-standard-4-acpi2-pd1",
            "tdx-c3-standard-4-acpi3-pd1",
            "tdx-c3-standard-4-acpi4-pd1",
            "tdx-c3-standard-4-acpi3-pd1-detached",
            "tdx-c3-standard-4-acpi4-pd1-detached",
        ],
        [
            "tdx-c3-standard-8-acpi3-pd1",
            "tdx-c3-standard-8-acpi4-pd1",
            "tdx-c3-standard-8-acpi3-pd1-detached",
            "tdx-c3-standard-8-acpi4-pd1-detached",
        ],
    ]
    assert all(
        len(alt["rtmr0_reference"]) == 96
        and alt["rtmr0_reference"] != row["rtmr0_reference"]
        for row in prediction["rows"]
        for alt in row["rtmr0_alternatives"]
    )
    assert prediction["posture"]["posture"] == "development"
    production_identity = _identity(**{"stage0.tee_type": "tdx", **PRODUCTION})
    identity.write_bytes(_canonical(production_identity))
    out.unlink()
    # A reference with no production anchors refuses the production prediction; over a
    # reference naming exactly its anchors it is written.
    monkeypatch.setattr(tool, "ANCHOR_ROOT", _anchor_root(tmp_path / "none", {}))
    assert tool.main(argv("4=c3-standard-4:pd1", "8=c3-standard-8:pd1")) == 1
    assert "state none" in capsys.readouterr().err and not out.exists()
    monkeypatch.setattr(
        tool,
        "ANCHOR_ROOT",
        _anchor_root(tmp_path / "site", {"gcp": production_identity["trust_anchors"]}),
    )
    assert tool.main(argv("4=c3-standard-4:pd1", "8=c3-standard-8:pd1")) == 0
    production = json.loads(out.read_text())
    assert production["posture"]["posture"] == "production"
    assert [row["rtmr0_reference"] for row in production["rows"]] == [
        row["rtmr0_reference"] for row in prediction["rows"]
    ]
    # the production rows keep the stock-qualified acpi3-pd1 and acpi4-pd1 alternatives (and the
    # stock-qualified pd1-detached ones), exactly the development ones, and leave out the
    # provisional acpi2-pd1
    assert [
        [alt["rtmr0_template"]["profile_id"] for alt in row["rtmr0_alternatives"]]
        for row in production["rows"]
    ] == [
        [
            "tdx-c3-standard-4-acpi3-pd1",
            "tdx-c3-standard-4-acpi4-pd1",
            "tdx-c3-standard-4-acpi3-pd1-detached",
            "tdx-c3-standard-4-acpi4-pd1-detached",
        ],
        [
            "tdx-c3-standard-8-acpi3-pd1",
            "tdx-c3-standard-8-acpi4-pd1",
            "tdx-c3-standard-8-acpi3-pd1-detached",
            "tdx-c3-standard-8-acpi4-pd1-detached",
        ],
    ]
    assert [row["rtmr0_alternatives"] for row in production["rows"]] == [
        [
            alt
            for alt in row["rtmr0_alternatives"]
            if alt["rtmr0_template"]["profile_id"] not in PROVISIONAL_PD1_VARIANTS
        ]
        for row in prediction["rows"]
    ]
    assert set(production["qualification"]["profiles"].values()) == {"stock-qualified"}


@pytest.mark.parametrize("tee_type", ["sev-snp", "tdx"])
def test_a_production_stage0_identity_predicts_a_production_posture(tee_type, tmp_path):
    """A production stage-0 identity whose anchors are the committed reference's gcp block predicts
    a production posture bound to the identity file; a debug build or a development identity stays
    development, and a reference with no production anchors refuses it.
    """
    document = _identity(**{"stage0.tee_type": tee_type, **PRODUCTION})
    assert tool.ANCHOR_ROOT == REPO_ROOT
    with pytest.raises(
        tool.Stage0IdentityError, match="committed production anchor reference"
    ):
        _posture(document, tee_type=tee_type)
    with pytest.raises(
        tool.Stage0IdentityError, match=r"no production anchors \(state none\)"
    ):
        _posture(
            document, tee_type=tee_type, anchor_root=_anchor_root(tmp_path / "none", {})
        )
    root = _anchor_root(tmp_path / "site", {"gcp": document["trust_anchors"]})
    posture = _posture(document, tee_type=tee_type, anchor_root=root)
    assert (posture["dev_identity"], posture["posture"]) == (False, "production")
    assert posture["build_identity_kind"] == "owner-vm-stage0"
    assert (
        posture["build_identity_sha256"]
        == hashlib.sha256(_canonical(document)).hexdigest()
    )
    debug = tool.stage0_posture(_canonical(document), True, tee_type, root)
    assert debug["posture"] == "development"
    assert _posture(_identity(**{"stage0.tee_type": tee_type}), tee_type)[
        "posture"
    ] == ("development")


def test_a_production_stage0_prediction_needs_the_site_anchors(tmp_path):
    """A production identity naming a dev claim-token key, with no deny list or with anchors other
    than the reference's gcp block is refused; a development identity with the dev key stays development.
    """
    site = {"key_id": "1" * 64, "sha256": "2" * 64}
    for index, (key, field) in enumerate(
        (
            ({"key_id": DEV_KEY_ID, "sha256": "2" * 64}, "key_id"),
            ({"key_id": "1" * 64, "sha256": DEV_KEY_FILE_SHA256}, "sha256"),
        )
    ):
        document = _identity(**PRODUCTION, **{"trust_anchors.claim_token_keys": [key]})
        roots = (
            None,
            _anchor_root(tmp_path / f"missing-{index}", None),
            _anchor_root(tmp_path / f"none-{index}", {}),
            _anchor_root(
                tmp_path / f"issued-{index}", {"gcp": document["trust_anchors"]}
            ),
        )
        for root in roots:
            with pytest.raises(
                tool.Stage0IdentityError,
                match=rf"bakes dev anchors .*: claim_token_keys\[0\]\.{field}$",
            ):
                _posture(document, anchor_root=root)
        development = _identity(**{"trust_anchors.claim_token_keys": [key]})
        assert _posture(development)["posture"] == "development"
    document = _identity(**PRODUCTION, **{"trust_anchors.claim_token_keys": [site]})
    anchors = document["trust_anchors"]
    for root, message in (
        (
            _anchor_root(tmp_path / "no-deny-list", {"gcp": anchors}, deny_list=False),
            "no committed dev-anchor deny list",
        ),
        (
            _anchor_root(
                tmp_path / "bare-metal-only",
                {
                    "bare-metal": {
                        **anchors,
                        "launch_public_key_id": "3" * 64,
                        "launch_public_key_sha256": "4" * 64,
                        "api_ca_sha256": "5" * 64,
                        "managed_control_url": "https://api.site.test",
                    }
                },
            ),
            "names no gcp anchors",
        ),
        (
            _anchor_root(
                tmp_path / "other-key",
                {
                    "gcp": {
                        **anchors,
                        "claim_token_keys": [{**site, "sha256": "6" * 64}],
                    }
                },
            ),
            "differ from the committed production anchor reference: claim_token_keys$",
        ),
    ):
        with pytest.raises(tool.Stage0IdentityError, match=message):
            _posture(document, anchor_root=root)


# --- data-volumes/v1: the pd2 topology -----------------------------------------


@pytest.mark.parametrize(
    "rows, missing",
    [
        ([(4, "c3-standard-4", "pd2")], "4=c3-standard-4:pd1"),
        (
            [(8, "c3-standard-8", "pd1"), (4, "c3-standard-4", "pd2")],
            "4=c3-standard-4:pd1",
        ),
        # the same vCPU class on another machine type is not the size's pd1 row
        (
            [(4, "c3-highcpu-4", "pd1"), (4, "c3-standard-4", "pd2")],
            "4=c3-standard-4:pd1",
        ),
        (
            [(4, "c3-standard-4", "pd2"), (8, "c3-standard-8", "pd2")],
            "4=c3-standard-4:pd1, 8=c3-standard-8:pd1",
        ),
    ],
)
def test_a_pd2_row_needs_its_sizes_pd1_row(tmp_path, capsys, rows, missing):
    """A size predicted with a volume is predicted without one too, so no prediction lacks
    a size's zero-volume template; the CLI refuses before predicting."""
    with pytest.raises(
        tool.Stage0IdentityError, match="beside its size's pd1 row"
    ) as caught:
        tool.require_owner_vm_rows(rows, "tdx")
    assert f"add {missing}" in str(caught.value)
    tool.require_owner_vm_rows(
        [
            (4, "c3-standard-4", "pd1"),
            (4, "c3-standard-4", "pd2"),
            (8, "c3-standard-8", "pd1"),
        ],
        "tdx",
    )
    tool.require_owner_vm_rows([(2, "n2d-standard-2")], "sev-snp")
    identity = tmp_path / "identity.json"
    identity.write_bytes(_canonical(_identity(**{"stage0.tee_type": "tdx"})))
    out = tmp_path / "prediction.json"
    argv = ["predict", "--inputs", str(tmp_path / "absent.json"), "--tee-type", "tdx"]
    argv += [
        "--dbx-update",
        str(managed.DBX_UPDATE),
        "--firmware-index",
        str(tmp_path / "x"),
    ]
    argv += ["--build-identity", str(identity), "--debug-build", "false"]
    argv += ["--era", managed.ERA, "--out", str(out)]
    for vcpus, machine, topology in rows:
        argv += ["--row", f"{vcpus}={machine}:{topology}"]
    assert tool.main(argv) == 1 and not out.exists()
    assert "beside its size's pd1 row" in capsys.readouterr().err


# A sealed TDX stage 0's recorded inputs (stage0-2b-tdx.*, the build whose booted VMs gave the RTMR0
# values below), its predicted RTMR3 and the firmware index that names Google's firmware build 624ac419
# (CFV 98f78a03...); d0t-9a874287-pd1-rows.json (a capture name) holds the predictor's pd1 rows over the
# same inputs.
PD2_FIXTURES = REPO_ROOT / "tests/fixtures/owner_vm_pd2"
UEFI_624AC419 = (
    "624ac419f063f0d17a261e6ba512174cd174194ffd06e72531dce3514ec7e148"
    "aa876331b95dfa20cd4341004b280fb1"
)
# The RTMR0 read from booted stage-0 VMs with boot + owner-os + one data disk at index 2, by vCPU count.
PD2_RTMR0 = {
    4: "5640299AF21BEB6CCA459D1FBE7453650B2E1B033C5AC5FEAF230921A9BBE83C"
    "B94791B72A8E808356F5FB9B23547DF6",
    8: "D51C28D99BE0F3B3E7585CA0ECC90E51E305106A38C2E16868720FD34407F701"
    "DAC89037F22AB1B795548A52A2AE0D87",
}


def _pd2_predict(rows, *, posture="development", root=None):
    return managed.predictor.predict(
        inputs=json.loads((PD2_FIXTURES / "stage0-2b-tdx.gcp-inputs.json").read_text()),
        tee_type="tdx",
        secure_boot=False,
        dbx_update=managed.DBX_UPDATE.read_bytes(),
        index_bytes=(PD2_FIXTURES / "gce-firmware-index-624ac419.json").read_bytes(),
        reference_uefi=UEFI_624AC419,
        posture={
            "debug_build": False,
            "dev_identity": posture == "development",
            "posture": posture,
        },
        era=managed.ERA,
        rows=rows,
        rtmr3=(PD2_FIXTURES / "stage0-2b-tdx.rtmr3").read_text().strip(),
        profiles_root=root or managed.PROFILES_ROOT,
    )


OWNER_ROWS = [
    (4, "c3-standard-4", "pd1"),
    (8, "c3-standard-8", "pd1"),
    (4, "c3-standard-4", "pd2"),
    (8, "c3-standard-8", "pd2"),
]


def test_the_pd2_fixtures_are_the_sealed_stage0_inputs():
    lines = (PD2_FIXTURES / "SHA256SUMS").read_text().splitlines()
    recorded = {name: digest for digest, name in (line.split() for line in lines)}
    assert {path.name for path in PD2_FIXTURES.iterdir()} == {"SHA256SUMS", *recorded}
    for name, digest in recorded.items():
        assert hashlib.sha256((PD2_FIXTURES / name).read_bytes()).hexdigest() == digest
    # the recorded prediction named these inputs and this index
    assert recorded["stage0-2b-tdx.gcp-inputs.json"] == (
        "22fd4f876cae377517dfa003b5629f686c2f7dd98d5cbac2069eabec92bebc4a"
    )
    assert recorded["gce-firmware-index-624ac419.json"].startswith("3597d2b4")


def test_pd2_predicts_the_measured_stage0_rtmr0_at_624ac419():
    """The pd2 rows predict exactly the RTMR0 read from booted stage-0 VMs with a data disk at index 2
    (c3-standard-4 5640299A..., c3-standard-8 D51C28D9...), over the acpi3-pd2 profiles derived from
    stock CCELs, with the acpi4-pd2 template (another host generation's ACPI tables, nothing else) as
    their one alternative; RTMR1-3 are the pd1 rows' (a data disk moves RTMR0 only)."""
    prediction = _pd2_predict(OWNER_ROWS)
    rows = {(row["vcpus"], row["topology"]): row for row in prediction["rows"]}
    assert list(rows) == [(4, "pd1"), (8, "pd1"), (4, "pd2"), (8, "pd2")]
    for vcpus, expected in PD2_RTMR0.items():
        pd1, pd2 = rows[(vcpus, "pd1")], rows[(vcpus, "pd2")]
        assert pd2["rtmr0_reference"] == expected
        assert (
            pd2["rtmr0_template"]["profile_id"] == f"tdx-c3-standard-{vcpus}-acpi3-pd2"
        )
        assert _ids(pd2) == [f"tdx-c3-standard-{vcpus}-acpi4-pd2"]
        acpi4 = pd2["rtmr0_alternatives"][0]["rtmr0_template"]
        assert acpi4["before_cfv"] == pd2["rtmr0_template"]["before_cfv"]
        assert [
            index
            for index, (a, b) in enumerate(
                zip(acpi4["after_cfv"], pd2["rtmr0_template"]["after_cfv"], strict=True)
            )
            if a != b
        ] == [6, 7, 8]
        assert (pd2["rtmr1"], pd2["rtmr2"], pd2["rtmr3"]) == (
            pd1["rtmr1"],
            pd1["rtmr2"],
            pd1["rtmr3"],
        )
        # the pd2 template is the acpi3-pd1 one with the second data disk's option added
        acpi3_pd1 = next(
            alt["rtmr0_template"]
            for alt in pd1["rtmr0_alternatives"]
            if alt["rtmr0_template"]["profile_id"].endswith("-acpi3-pd1")
        )
        assert pd2["rtmr0_template"]["before_cfv"] == acpi3_pd1["before_cfv"]
        assert len(pd2["rtmr0_template"]["after_cfv"]) == (
            len(acpi3_pd1["after_cfv"]) + 1
        )
    assert prediction["rows"][0]["rtmr1"].startswith("78135051")
    assert prediction["rows"][0]["rtmr2"].startswith("5ACED434")
    assert prediction["rows"][0]["rtmr3"].startswith("D39F925A")
    # stock boots in two zones
    for profile_id in ("tdx-c3-standard-4-acpi3-pd2", "tdx-c3-standard-4-acpi4-pd2"):
        assert prediction["qualification"]["profiles"][profile_id] == "stock-qualified"


def test_every_pd1_row_is_the_unchanged_predictors():
    """Adding pd2 rows changes no pd1 row: the pd1 rows of a prediction with or without the pd2 rows equal
    the recorded pd1 rows (d0t-9a874287-pd1-rows.json) byte for byte.
    """
    expected = json.loads((PD2_FIXTURES / "d0t-9a874287-pd1-rows.json").read_text())
    assert expected["source"].startswith("sek8s 9a874287")
    for rows in (OWNER_ROWS[:2], OWNER_ROWS):
        prediction = _pd2_predict(rows)
        pd1 = [row for row in prediction["rows"] if row["topology"] == "pd1"]
        # the recorded rows predate the acpi4 profiles: each row is the recorded one with its acpi4-pd1
        # alternative after its acpi3-pd1
        assert managed.predictor.canonical_bytes(
            _without_acpi4(pd1)
        ) == managed.predictor.canonical_bytes(expected["rows"])
        assert [
            [alt["rtmr0_template"]["profile_id"] for alt in row["rtmr0_alternatives"]][-1]
            for row in pd1
        ] == list(ACPI4_PD1_VARIANTS)
    references = {
        (row["vcpus"], alt["rtmr0_template"]["profile_id"]): alt["rtmr0_reference"][:8]
        for row in expected["rows"]
        for alt in row["rtmr0_alternatives"]
    }
    assert references == {
        (4, "tdx-c3-standard-4-acpi2-pd1"): "2961CBCF",
        (4, "tdx-c3-standard-4-acpi3-pd1"): "612B4627",
        (8, "tdx-c3-standard-8-acpi3-pd1"): "9DFE0370",
    }


def test_a_production_build_needs_stock_qualified_pd2_profiles(tmp_path):
    """A production build predicts a pd2 row over its stock-qualified ACPI-variant profiles (two zones):
    the first is the template, the others its alternatives. A profile with one zone is left out (its
    hosts fail closed with a volume), and a size with none fails; a development build records them.
    """
    production = _pd2_predict(OWNER_ROWS, posture="production")
    pd2 = [row for row in production["rows"] if row["topology"] == "pd2"]
    assert [(row["vcpus"], row["rtmr0_reference"]) for row in pd2] == sorted(
        PD2_RTMR0.items()
    )
    assert [_ids(row) for row in pd2] == [
        ["tdx-c3-standard-4-acpi4-pd2"],
        ["tdx-c3-standard-8-acpi4-pd2"],
    ]
    for vcpus in (4, 8):
        for variant in ("acpi3", "acpi4"):
            assert production["qualification"]["profiles"][
                f"tdx-c3-standard-{vcpus}-{variant}-pd2"
            ] == ("stock-qualified")
    # the pd1 rows in production: acpi2-pd1 (provisional) is left out
    assert [
        [alt["rtmr0_template"]["profile_id"] for alt in row["rtmr0_alternatives"]]
        for row in production["rows"]
        if row["topology"] == "pd1"
    ] == [
        ["tdx-c3-standard-4-acpi3-pd1", "tdx-c3-standard-4-acpi4-pd1"],
        ["tdx-c3-standard-8-acpi3-pd1", "tdx-c3-standard-8-acpi4-pd1"],
    ]
    # acpi3-pd2 with one zone (provisional): production predicts the row over acpi4-pd2 alone,
    # development keeps acpi3-pd2 the template and records it provisional
    root = tmp_path / "profiles"
    shutil.copytree(managed.PROFILES_ROOT, root)

    def one_zone(subject, zone):
        path = root / "qualifications" / f"{subject}.stock.json"
        record = json.loads(path.read_text())
        assert zone in {item["zone"] for item in record["observations"]}
        record["observations"] = [
            item for item in record["observations"] if item["zone"] == zone
        ]
        path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")

    for vcpus in (4, 8):
        one_zone(f"tdx-c3-standard-{vcpus}-acpi3-pd2", "us-central1-a")
    production = _pd2_predict(OWNER_ROWS, posture="production", root=root)
    pd2 = [row for row in production["rows"] if row["topology"] == "pd2"]
    assert [row["rtmr0_template"]["profile_id"] for row in pd2] == [
        "tdx-c3-standard-4-acpi4-pd2",
        "tdx-c3-standard-8-acpi4-pd2",
    ]
    assert all("rtmr0_alternatives" not in row for row in pd2)
    assert "tdx-c3-standard-4-acpi3-pd2" not in production["inputs"]["profiles"]
    assert [row["rtmr0_reference"] for row in pd2] != [PD2_RTMR0[4], PD2_RTMR0[8]]
    development = _pd2_predict(OWNER_ROWS, root=root)
    assert development["qualification"]["profiles"]["tdx-c3-standard-8-acpi3-pd2"] == (
        "provisional"
    )
    assert [
        (row["rtmr0_reference"], _ids(row))
        for row in development["rows"]
        if row["topology"] == "pd2"
    ] == [
        (PD2_RTMR0[4], ["tdx-c3-standard-4-acpi4-pd2"]),
        (PD2_RTMR0[8], ["tdx-c3-standard-8-acpi4-pd2"]),
    ]
    # neither generation stock-qualified: a production build refuses the row
    one_zone("tdx-c3-standard-4-acpi4-pd2", "us-central1-c")
    with pytest.raises(
        ValueError, match="at least one stock-qualified ACPI-variant profile"
    ):
        _pd2_predict(OWNER_ROWS[2:3], posture="production", root=root)
    # another ACPI-variant pd2 profile of a size is an alternative only when it differs from the
    # template in the ACPI tables alone
    profile = json.loads(
        (root / "profiles" / "tdx-c3-standard-4-acpi3-pd2.json").read_text()
    )
    other = {
        **profile,
        "acpi_variant": "acpi9",
        "profile_id": "tdx-c3-standard-4-acpi9-pd2",
    }
    path = root / "profiles" / "tdx-c3-standard-4-acpi9-pd2.json"
    path.write_text(json.dumps(other, indent=2, sort_keys=True) + "\n")
    with pytest.raises(ValueError, match="carries tdx-c3-standard-4-acpi3-pd2's ACPI tables"):
        _pd2_predict(OWNER_ROWS[2:3], root=root)
    other["acpi_digests"] = ["9" * 96] * 3
    other["td_hob_digest"] = "9" * 96
    path.write_text(json.dumps(other, indent=2, sort_keys=True) + "\n")
    with pytest.raises(ValueError, match="differs from tdx-c3-standard-4-acpi3-pd2 beyond"):
        _pd2_predict(OWNER_ROWS[2:3], root=root)
    # no pd2 profile at all for a size: refused in either posture
    with pytest.raises(ValueError, match=r"found none"):
        _pd2_predict([(22, "c3-standard-22", "pd2")])


def test_the_stage0_tool_takes_pd1_and_pd2_rows_and_refuses_others(tmp_path, capsys):
    """The CLI over a development stage-0 identity: pd1 and pd2 rows are the owner VM's; a boot-disk-only row
    and pd3 (more than one data volume, not offered in v1) are refused."""
    identity = tmp_path / "identity.json"
    identity.write_bytes(_canonical(_identity(**{"stage0.tee_type": "tdx"})))
    out = tmp_path / "prediction.json"

    def argv(*rows):
        command = [
            "predict",
            "--inputs",
            str(PD2_FIXTURES / "stage0-2b-tdx.gcp-inputs.json"),
            "--tee-type",
            "tdx",
            "--dbx-update",
            str(managed.DBX_UPDATE),
            "--firmware-index",
            str(PD2_FIXTURES / "gce-firmware-index-624ac419.json"),
            "--reference-build",
            UEFI_624AC419,
            "--build-identity",
            str(identity),
            "--debug-build",
            "false",
            "--era",
            managed.ERA,
            "--rtmr3",
            str(PD2_FIXTURES / "stage0-2b-tdx.rtmr3"),
            "--out",
            str(out),
        ]
        for row in rows:
            command += ["--row", row]
        return command

    rows = ("4=c3-standard-4:pd1", "8=c3-standard-8:pd1")
    pd2_rows = ("4=c3-standard-4:pd2", "8=c3-standard-8:pd2")
    assert tool.main(argv(*rows, *pd2_rows)) == 0
    prediction = json.loads(out.read_text())
    assert [
        (row["vcpus"], row["topology"], row["rtmr0_reference"][:8])
        for row in prediction["rows"]
    ] == [
        (4, "pd1", "779910D3"),
        (8, "pd1", "28D46F3E"),
        (4, "pd2", "5640299A"),
        (8, "pd2", "D51C28D9"),
    ]
    assert prediction["posture"]["build_identity_kind"] == "owner-vm-stage0"
    out.unlink()
    assert tool.main(argv("4=c3-standard-4", *pd2_rows)) == 1 and not out.exists()
    assert "the owner VM's topologies only" in capsys.readouterr().err
    with pytest.raises(tool.Stage0IdentityError, match="topologies only"):
        tool.require_owner_vm_rows([(4, "c3-standard-4", "pd3")], "tdx")
    tool.require_owner_vm_rows(
        [(4, "c3-standard-4", "pd1"), (4, "c3-standard-4", "pd2")], "tdx"
    )
    with pytest.raises(SystemExit):
        tool.main(argv("4=c3-standard-4:pd3"))


# --- the boot-order variants ---------------------------------------------------------

# The RTMR0 read from booted stage-0 VMs in each boot-order variant.
BOOT_ORDER_RTMR0 = {
    "tdx-c3-standard-4-acpi3-pd2-attached": "0D5082AE8DDE8893E024787A945CDCAC43DFB36D"
    "FFFE194D164D33F81DA0C36CCDCC38689F9B3DE76BB42A997CE8724D",
    "tdx-c3-standard-8-acpi3-pd2-attached": "185206B4A006C5F68010EC6E767F1C1558AF65C6"
    "CF9608DF93293C5B0A5E045EF93546B16AA0E30E18D23888A681BD13",
    "tdx-c3-standard-4-acpi3-pd1-detached": "29319FACF1604127106D61FC3B20943FAA243516"
    "60AD655556749DA2FDD4A40236730F53BE7534AEB09CAE60CF1E2BD0",
    "tdx-c3-standard-8-acpi3-pd1-detached": "0CE4A50EA333DAB17ED51A55F3295B8EA58D3A2E"
    "9BF2740FDC466F25F07A721BE72B81F131D5A6A2F752B469819D5918",
}


def _owner_predict(rows=OWNER_ROWS, *, posture="development", root=None):
    """The owner VM's stage-0 prediction: the managed predict with the boot-order variants."""
    return managed.predictor.predict(
        inputs=json.loads((PD2_FIXTURES / "stage0-2b-tdx.gcp-inputs.json").read_text()),
        tee_type="tdx",
        secure_boot=False,
        dbx_update=managed.DBX_UPDATE.read_bytes(),
        index_bytes=(PD2_FIXTURES / "gce-firmware-index-624ac419.json").read_bytes(),
        reference_uefi=UEFI_624AC419,
        posture={
            "debug_build": False,
            "dev_identity": posture == "development",
            "posture": posture,
        },
        era=managed.ERA,
        rows=rows,
        rtmr3=(PD2_FIXTURES / "stage0-2b-tdx.rtmr3").read_text().strip(),
        profiles_root=root or managed.PROFILES_ROOT,
        boot_order_variants=True,
    )


def _ids(row):
    return [
        alt["rtmr0_template"]["profile_id"] for alt in row.get("rtmr0_alternatives", [])
    ]


@pytest.mark.parametrize("posture", ["development", "production"])
def test_rows_carry_the_boot_order_variants_at_their_observed_values(posture):
    """Each pd2 row carries its acpi4-pd2 alternative and the pd2-attached variant of its template and of
    that alternative, and each pd1 row gains the pd1-detached variant of its acpi3 alternative; every acpi3
    value equals the RTMR0 read from a booted VM, every template the recorded one (a4-templates.json, a
    capture name), and the profiles are stock-qualified (two zones), so a production build signs them."""
    prediction = _owner_predict(posture=posture)
    rows = {(row["vcpus"], row["topology"]): row for row in prediction["rows"]}
    draft = json.loads((PD2_FIXTURES / "a4-templates.json").read_text())
    acpi2 = ["tdx-c3-standard-4-acpi2-pd1"] if posture == "development" else []
    acpi4_8 = ["tdx-c3-standard-8-acpi4-pd1"]   # stock-qualified (2026-12-12): both postures
    assert _ids(rows[(4, "pd1")]) == acpi2 + [
        "tdx-c3-standard-4-acpi3-pd1",
        "tdx-c3-standard-4-acpi4-pd1",
        "tdx-c3-standard-4-acpi3-pd1-detached",
        "tdx-c3-standard-4-acpi4-pd1-detached",
    ]
    assert _ids(rows[(8, "pd1")]) == [
        "tdx-c3-standard-8-acpi3-pd1",
        *acpi4_8,
        "tdx-c3-standard-8-acpi3-pd1-detached",
        "tdx-c3-standard-8-acpi4-pd1-detached",
    ]
    # the acpi4 pd1-detached variants (2026-12-12): stock-qualified (us-central1-c and us-east1-c), so both postures
    # sign them; no stage-0 VM has booted them yet, so they carry no observed value here
    for profile_id in ("tdx-c3-standard-4-acpi4-pd1-detached", "tdx-c3-standard-8-acpi4-pd1-detached"):
        assert prediction["qualification"]["profiles"][profile_id] == "stock-qualified"
    for vcpus in (4, 8):
        assert _ids(rows[(vcpus, "pd2")]) == [
            f"tdx-c3-standard-{vcpus}-acpi4-pd2",
            f"tdx-c3-standard-{vcpus}-acpi3-pd2-attached",
            f"tdx-c3-standard-{vcpus}-acpi4-pd2-attached",
        ]
        for layout in ("pd2", "pd2-attached"):
            assert prediction["qualification"]["profiles"][
                f"tdx-c3-standard-{vcpus}-acpi4-{layout}"
            ] == ("stock-qualified")
    seen = {}
    for row in prediction["rows"]:
        for alt in row.get("rtmr0_alternatives", []):
            seen[alt["rtmr0_template"]["profile_id"]] = alt
    for profile_id, value in BOOT_ORDER_RTMR0.items():
        assert seen[profile_id]["rtmr0_reference"] == value
        assert seen[profile_id]["rtmr0_template"] == draft[profile_id]["rtmr0_template"]
        assert draft[profile_id]["rtmr0_reference"] == value
        assert prediction["qualification"]["profiles"][profile_id] == "stock-qualified"
    # the pd2 rows keep their own templates' values
    assert rows[(4, "pd2")]["rtmr0_reference"] == PD2_RTMR0[4]
    assert rows[(8, "pd2")]["rtmr0_reference"] == PD2_RTMR0[8]


def test_the_boot_order_variants_only_append_to_the_existing_rows():
    """The owner prediction's rows are the managed prediction's rows with the boot-order variants
    appended to their alternatives, nothing else: the pd1 rows equal the recorded pd1 rows
    (d0t-9a874287-pd1-rows.json) once the pd1-detached alternatives are taken off."""
    owner = _owner_predict()
    plain = _pd2_predict(OWNER_ROWS)
    expected = json.loads((PD2_FIXTURES / "d0t-9a874287-pd1-rows.json").read_text())
    stripped = []
    for row in owner["rows"]:
        row = dict(row)
        kept = [
            alt
            for alt in row.get("rtmr0_alternatives", [])
            if not alt["rtmr0_template"]["profile_id"].endswith(
                ("-pd1-detached", "-pd2-attached")
            )
        ]
        row.pop("rtmr0_alternatives", None)
        if kept:
            row["rtmr0_alternatives"] = kept
        stripped.append(row)
    assert stripped == plain["rows"]
    assert (
        _without_acpi4([row for row in stripped if row["topology"] == "pd1"])
        == expected["rows"]
    )
    # a managed prediction (no boot_order_variants) never carries a boot-order variant
    assert not any(
        alt["rtmr0_template"]["profile_id"].endswith(("-pd1-detached", "-pd2-attached"))
        for row in plain["rows"]
        for alt in row.get("rtmr0_alternatives", [])
    )


def test_production_leaves_out_a_boot_order_variant_that_is_not_stock_qualified(
    tmp_path,
):
    """A pd2-attached or pd1-detached template is signed only when its profile is
    stock-qualified. With one zone left in a record, a production build leaves that alternative out
    (those VMs fail closed); a development one records it as provisional."""
    root = tmp_path / "profiles"
    shutil.copytree(managed.PROFILES_ROOT, root)
    for subject in (
        "tdx-c3-standard-4-acpi3-pd2-attached",
        "tdx-c3-standard-8-acpi3-pd1-detached",
    ):
        path = root / "qualifications" / f"{subject}.stock.json"
        record = json.loads(path.read_text())
        record["observations"] = [
            item for item in record["observations"] if item["zone"] == "us-central1-a"
        ]
        path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    production = _owner_predict(posture="production", root=root)
    rows = {(row["vcpus"], row["topology"]): row for row in production["rows"]}
    assert _ids(rows[(4, "pd2")]) == [
        "tdx-c3-standard-4-acpi4-pd2",
        "tdx-c3-standard-4-acpi4-pd2-attached",
    ]
    assert _ids(rows[(8, "pd2")]) == [
        "tdx-c3-standard-8-acpi4-pd2",
        "tdx-c3-standard-8-acpi3-pd2-attached",
        "tdx-c3-standard-8-acpi4-pd2-attached",
    ]
    # (the acpi4 pd1-detached variants keep their two zones: still signed)
    assert _ids(rows[(8, "pd1")]) == [
        "tdx-c3-standard-8-acpi3-pd1",
        "tdx-c3-standard-8-acpi4-pd1",
        "tdx-c3-standard-8-acpi4-pd1-detached",
    ]
    assert _ids(rows[(4, "pd1")]) == [
        "tdx-c3-standard-4-acpi3-pd1",
        "tdx-c3-standard-4-acpi4-pd1",
        "tdx-c3-standard-4-acpi3-pd1-detached",
        "tdx-c3-standard-4-acpi4-pd1-detached",
    ]
    assert (
        "tdx-c3-standard-4-acpi3-pd2-attached"
        not in production["qualification"]["profiles"]
    )
    development = _owner_predict(root=root)
    assert development["qualification"]["profiles"][
        "tdx-c3-standard-4-acpi3-pd2-attached"
    ] == ("provisional")
    assert _ids(
        {r["topology"]: r for r in development["rows"] if r["vcpus"] == 4}["pd2"]
    ) == [
        "tdx-c3-standard-4-acpi4-pd2",
        "tdx-c3-standard-4-acpi3-pd2-attached",
        "tdx-c3-standard-4-acpi4-pd2-attached",
    ]


def test_a_boot_order_variant_must_equal_its_source_but_for_bootorder(tmp_path):
    """A committed boot-order variant whose load options are not its source's is refused, never
    predicted."""
    root = tmp_path / "profiles"
    shutil.copytree(managed.PROFILES_ROOT, root)
    path = root / "profiles" / "tdx-c3-standard-4-acpi3-pd2-attached.json"
    profile = json.loads(path.read_text())
    pd1 = json.loads(
        (root / "profiles" / "tdx-c3-standard-4-acpi3-pd1.json").read_text()
    )
    profile["acpi_digests"] = list(reversed(profile["acpi_digests"]))
    assert profile["acpi_digests"] != pd1["acpi_digests"]
    path.write_text(json.dumps(profile, indent=2, sort_keys=True) + "\n")
    with pytest.raises(ValueError, match="beyond its BootOrder"):
        _owner_predict(root=root)


def test_every_template_of_a_machine_type_is_distinct():
    """A measured RTMR0 selects one layout (and so one disk count) at most: every template of one
    machine type differs across its rows and alternatives; a repeated one is refused."""
    prediction = _owner_predict()
    keys = [
        (row["machine_type"], t["before_cfv"], tuple(t["after_cfv"]))
        for row in prediction["rows"]
        for t in [row["rtmr0_template"]]
        + [alt["rtmr0_template"] for alt in row.get("rtmr0_alternatives", [])]
    ]
    # c3-4 pd1: base, acpi2, acpi3, acpi4, acpi3-detached, acpi4-detached; c3-8 pd1: base, acpi3, acpi4,
    # acpi3-detached, acpi4-detached; each pd2 row: acpi3-pd2, acpi4-pd2 and their pd2-attached layouts
    assert len(keys) == len(set(keys)) == 6 + 5 + 4 + 4
    rows = json.loads(json.dumps(prediction["rows"]))
    rows[2]["rtmr0_alternatives"].append(
        {"rtmr0_template": dict(rows[0]["rtmr0_alternatives"][1]["rtmr0_template"])}
    )
    with pytest.raises(ValueError, match="are the same measurement"):
        managed.predictor.require_distinct_templates(rows)
    # the same template on another machine type is no collision
    other = json.loads(json.dumps(prediction["rows"][:1]))
    other[0]["machine_type"] = "c3-standard-99"
    managed.predictor.require_distinct_templates(prediction["rows"] + other)


def test_the_stage0_tool_predicts_the_boot_order_variants(tmp_path):
    identity = tmp_path / "identity.json"
    identity.write_bytes(_canonical(_identity(**{"stage0.tee_type": "tdx"})))
    out = tmp_path / "prediction.json"
    argv = ["predict", "--inputs", str(PD2_FIXTURES / "stage0-2b-tdx.gcp-inputs.json")]
    argv += ["--tee-type", "tdx", "--dbx-update", str(managed.DBX_UPDATE)]
    argv += ["--firmware-index", str(PD2_FIXTURES / "gce-firmware-index-624ac419.json")]
    argv += ["--reference-build", UEFI_624AC419, "--build-identity", str(identity)]
    argv += ["--debug-build", "false", "--era", managed.ERA]
    argv += ["--rtmr3", str(PD2_FIXTURES / "stage0-2b-tdx.rtmr3"), "--out", str(out)]
    for vcpus, machine, topology in OWNER_ROWS:
        argv += ["--row", f"{vcpus}={machine}:{topology}"]
    assert tool.main(argv) == 0
    prediction = json.loads(out.read_text())
    assert prediction["rows"] == _owner_predict()["rows"]
    with pytest.raises(SystemExit):
        tool.main(argv[:-2] + ["--row", "4=c3-standard-4:pd2-attached"])


def _client_rule_problems(row):
    """The Chutes SDK's rule for a row's alternatives: a pd1 row's ``-pd1-detached`` alternative varies
    an ACPI alternative of the same row, never the base; a pd2 row's alternatives are the other ACPI
    variants of the pd2 layout on the row's machine type and the ``-pd2-attached`` variants of the
    template and of those."""
    template = row["rtmr0_template"]["profile_id"]
    ids = _ids(row)
    machine = f"tdx-{row['machine_type']}"
    problems = []
    for alt in ids:
        if row["topology"] == "pd1" and alt.endswith("-pd1-detached"):
            source = alt[: -len("-pd1-detached")] + "-pd1"
            if "-acpi" not in alt or source not in ids:
                problems.append(f"{alt} varies no ACPI alternative of the row")
        if row["topology"] == "pd2":
            variants = {
                item
                for item in ids
                if item != template
                and re.fullmatch(re.escape(machine) + r"-acpi[0-9]{1,3}-pd2", item)
            }
            attached_of = alt[: -len("-attached")] if alt.endswith("-attached") else None
            if alt not in variants and attached_of not in variants | {template}:
                problems.append(f"{alt} is no ACPI or pd2-attached variant of {template}")
    return problems


@pytest.mark.parametrize("posture", ["development", "production"])
def test_every_rows_alternatives_pass_the_clients_rule(posture):
    """Every alternative the owner prediction emits is one the Chutes SDK accepts."""
    prediction = _owner_predict(posture=posture)
    assert [_client_rule_problems(row) for row in prediction["rows"]] == [[]] * 4
    assert sum(len(_ids(row)) for row in prediction["rows"]) == (
        15 if posture == "development" else 14
    )


@pytest.mark.parametrize(
    "layout, created", [("pd1-detached", "pd1"), ("pd2-attached", "pd2")]
)
def test_a_base_profiles_boot_order_variant_is_refused(tmp_path, layout, created):
    """A committed boot-order variant of a base (non-ACPI) profile is refused, never predicted."""
    root = tmp_path / "profiles"
    shutil.copytree(managed.PROFILES_ROOT, root)
    source = json.loads(
        (
            root
            / "profiles"
            / (
                "tdx-c3-standard-4-pd1.json"
                if created == "pd1"
                else "tdx-c3-standard-4-acpi3-pd2.json"
            )
        ).read_text()
    )
    base = {k: v for k, v in source.items() if k != "acpi_variant"}
    if layout == "pd2-attached":
        base["boot0004"] = base.pop("boot0003")
    base.update(topology=layout, profile_id=f"tdx-c3-standard-4-{layout}")
    (root / "profiles" / f"tdx-c3-standard-4-{layout}.json").write_text(
        json.dumps(base, indent=2, sort_keys=True) + "\n"
    )
    with pytest.raises(
        ValueError,
        match=f"profile tdx-c3-standard-4-{layout} is a {layout} boot-order variant of a base profile",
    ):
        _owner_predict(root=root)
    plain = _pd2_predict(OWNER_ROWS, root=root)
    assert plain["rows"] == _pd2_predict(OWNER_ROWS)["rows"]
