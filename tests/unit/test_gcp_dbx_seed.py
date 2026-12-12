"""One ``dbx`` state on a GCP image: the payload of the sealed root's signed ``dbx`` update,
registered as the image's ``dbx`` initial state.

The firmware replaces Google's default ``dbx`` with the update's payload, and the ``dbx`` writers
stay masked on GCP so the one state holds. The diagnostic and second-build vectors are literals
derived from recorded event logs with ``tdx-ccel.py``; those logs are not in this repository.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import inspect
import json
import re
import struct
import sys
import uuid
from pathlib import Path

import pytest
import yaml
from jinja2 import Environment

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = REPO_ROOT / "guest-tools/scripts"
GUEST = REPO_ROOT / "ansible/guest"
PLAYBOOK = GUEST / "playbooks/cpu-tee-vm.yml"
EXPORTER = REPO_ROOT / "host-tools/scripts/export-gce-image.sh"
FIXTURES = REPO_ROOT / "tests/fixtures/gcp_prediction"
DBX_FIXTURES = REPO_ROOT / "tests/fixtures/gcp_dbx"
DBX_UPDATE = DBX_FIXTURES / "dbxupdate_x64.bin"
STOCK_LOGS = REPO_ROOT / "tests/fixtures/gcp_platform_profiles"
RULES_VECTORS = REPO_ROOT / "tests/fixtures/gcp_measurement_rules_vectors_v1.json"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
if str(REPO_ROOT / "tests/unit") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tests/unit"))

import gcp_dbx_update_testkit as kit  # noqa: E402
import gcp_prediction as model  # noqa: E402


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


predictor = _load(
    "gcp_dbx_test_predictor", SCRIPTS / "gcp-predict-measurements.py"
)
ccel = _load("gcp_dbx_test_tdx_ccel", SCRIPTS / "tdx-ccel.py")
tool = predictor._profile_tool()

ERA = "gce-2026-10"
# The era's Google default dbx: what an image without a dbx initial state measures.
DEFAULT_DBX = (
    11936,
    "14bbeada46dcb45efb204f3dce6b80b346b87294c04690a1dd121c4136afaca9",
)
# The root's signed dbx update (the committed byte copy; the pinned Ubuntu 26.04 snapshot's, equal to
# Canonical's stock images' dbxs and the recorded builds'), its payload (the dbx every boot of a
# managed GCP image measures) and what secureboot-db.service would leave on an image without an initial
# state (the default with the update appended, EDK2's rule; recorded reboots of such an image measured it).
UPDATE = (21170, "3e56c3d9e5b12edbd9e4006413d87fba099de1eba33d2bea566e742166cb366a")
WIN_CERTIFICATE_LENGTH = 3318
PAYLOAD = (17836, "920e358e0fa61c06d5b713e3e3a709ba994a430c9395d48e2c44010125768784")
APPENDED = (21132, "cefc81088b479d6c2084ce196480a4486db218aec042efaaf457a34a7a5556d7")
# The configuration-volume (CFV) digest of Google's May firmware build (every recorded TDX boot).
CFV_MAY = "4e1221cf6f7815beec39a994bff99142ed305210e2735b1134fc8ef363923cbdcca91fa71e2e25ee8e689fb7d2c075bf"
ROOTHASH = "405c92d3903bd2f80624877871eea3144b0b7ac67aadbc8c1ae0c6914dc14cba"
DBX_WRITERS = ["secureboot-db.service", "fwupd.service", "fwupd-refresh.timer"]
MASK_PLAY = "Keep one dbx state on a GCP image (every dbx writer masked)"
MASK_TASK = "Mask every dbx writer on a GCP image (secureboot-db and fwupd)"
PREDICT_TASK = (
    "Predict the GCP image's measurements from its sealed disk (inputs, predict)"
)
ROWS = {
    "tdx": [(4, "c3-standard-4"), (8, "c3-standard-8")],
    "sev-snp": [(2, "n2d-standard-2"), (4, None)],
}
SECURE_BOOT = {"tdx": False, "sev-snp": True}
MANIFESTS = {"tdx": "inputs-2dc7-tdx.json", "sev-snp": "inputs-2dc7-snp.json"}
# The RTMR0 template's dbx event (after_cfv: SecureBoot, PK, KEK, db, dbx, ...).
DBX_INDEX = 4

# --- the recorded diagnostic boots: literals ---------------------------------------------
# One build's archives imported with --forbidden-database-file=<the update>; four event logs (TDX
# /tdx/event-log, SEV-SNP /vtpm/event-log), their raw sha256, the dbx event each measured and the
# register each replays to (tdx-ccel.py's parse_event_log, replay_sha384, replay_sha256_pcrs).
DIAGNOSTIC_LOGS = {
    "diag-tdx-authdbx-1/boot1": "d73a30b41dc6d78615510baaef5e68c0eaa26b6a0ab1fa532ef36f274b7f9fd7",
    "diag-tdx-authdbx-1/boot2": "e5867df7c21ec0d4d82cf852f2b1eaede981b0b5f414922f51081a68df1c8478",
    "diag-snp-authdbx-1/boot1": "0f0a6e976099a6b0b29e440bfd56cea40cccf1db3afdcf7e34c3669d3d32641c",
    "diag-snp-authdbx-1/boot2": "8f00ad4eda13206c72751fc50936c5eac8e493656739458c1edfd1dde6a7552a",
}
DIAGNOSTIC_DBX_EVENT = {
    "sha384": "0A4F1F256F608A36DC75E25CC15533463D0CFCDFD6160F06F9F4CEC7D0C4B53540B298077C028370BBF2FA93D25017A0",
    "sha256": "BCC3309A60C8FAB0ED90E1C15DEEC7A18DE9F65D318AF79C0F3F7BB7701CC3AD",
}
# Both TDX boots (c3-standard-4, Secure Boot off, May CFV) replay RTMR0 to one value, both SEV-SNP
# boots (n2d-standard-2, Secure Boot on) PCR7 to one value.
DIAGNOSTIC_TDX_RTMR0 = (
    "B3A78D0645B0F9FB281FFC07FFC18B3E253D9C2F6550C5F8AFAAC3D1436A6B3AD7CE67AFA15FE04F425C38FEA87EEE37"
)
DIAGNOSTIC_TDX_CFV = CFV_MAY
DIAGNOSTIC_SNP_PCR7 = "A11C5239A222BB78072C2C73CAA691BB9A0F118DE2D95CDCE1FCE06711E4D3ED"
# The diagnostic instances were created with a display device, which puts the NVMe controller at PCI
# device 5 instead of 4: their CCEL re-derives the tdx-c3-standard-4 profile byte for byte except
# boot_device_path_prefix and boot0001 (gcp-platform-profile.py derive_profile), these values.
DIAGNOSTIC_BOOT_DEVICE_PATH_PREFIX = (
    "02010c00d041030a0000000001010600000503171000010000000000000000000000"
)
DIAGNOSTIC_BOOT0001 = (
    "010000002600550045004600490020006e0076006d0065005f0063006100720064002d0070006400000002010c"
    "00d041030a00000000010106000005031710000100000000000000000000007fff04004eac0881119f594d850e"
    "e21a522c59b2"
)
# The image of the diagnostic boots: that build's inputs manifests (byte copies of the
# <V>.gcp-inputs.json digest manifests its GCP prepare phase wrote).
DIAGNOSTIC_IMAGE_INPUTS = {
    "tdx": (
        DBX_FIXTURES / "diag-tdx.gcp-inputs.json",
        "2af2e3fd6d50f44fe1f1dd72832c603123390ef70457e197346f02a292c5660d",
    ),
    "sev-snp": (
        DBX_FIXTURES / "diag-snp.gcp-inputs.json",
        "00aac1522564fb003ab5b02db84399d43df5b9827d8cc20cabeb758d4da523c6",
    ),
}

# --- the no-display captures of a second build: literals -----------------------------------------
# A second build of the managed GCP TDX image, imported with the update as its dbx initial state, whose
# inputs manifest differs from the diagnostic image's only in what its root hash names. It booted
# ordinary instances with no display device (Secure Boot off, May CFV) on c3-standard-4 and
# c3-standard-8. Per capture: the sha256 of its signed evidence document and of its CCEL; every CCEL
# measured the payload's dbx event once and replays to its shape's RTMR0 below, the quoted RTMR0.
SECOND_BUILD_TDX_INPUTS = (
    DBX_FIXTURES / "second-build-tdx.gcp-inputs.json",
    "986ab1ec5ae15a0970dea7cf4792105567eb1de76443b2653f337a4d3d035dea",
)
NO_DISPLAY_TDX_CAPTURES = {
    "c3-standard-4": {
        "tdx4-1/s1": (
            "863bb97e67cf9af7634df9514f5650ae93bb17455bd385b013677892d9bae0bb",
            "a6b2d030a8dd754b428cd3a3a142e3d876859be51faffec3d9d81db682236e6a",
        ),
        "tdx4-2/s1": (
            "a34d8daf5f26bc8f65bd1947d88c9e164a910f0acbceb5afbd3f1d78186de26a",
            "a6b2d030a8dd754b428cd3a3a142e3d876859be51faffec3d9d81db682236e6a",
        ),
        "tdx4-3/s1": (
            "1da07c2eecab67cda16572325185cd570e7bb340a82adb5ab28729be9a4cf931",
            "a6b2d030a8dd754b428cd3a3a142e3d876859be51faffec3d9d81db682236e6a",
        ),
        "tdx4-1/s2-reset": (
            "5f2bd7c909b57e2c3555a5fd341cc915b6291e7ba3617f7840fca0b974085eda",
            "83207a3c5ea26c768c0400dbdd0a1125bf4d77add57327fab92dbc6bf72ad2e4",
        ),
        "tdx4-1/s3-reset-during-boot": (
            "cd107ecd67198cb70824019b1021d908bc782a7b31c85c288508caf29c9e41d2",
            "83207a3c5ea26c768c0400dbdd0a1125bf4d77add57327fab92dbc6bf72ad2e4",
        ),
        "tdx4-1/s4-stop-start": (
            "6fdec3d8f23f0b7c743d3dc8d212713e3c40dac5c14e50448144415e481803be",
            "83207a3c5ea26c768c0400dbdd0a1125bf4d77add57327fab92dbc6bf72ad2e4",
        ),
    },
    "c3-standard-8": {
        "tdx8-1/s1": (
            "dd0bac0408ed21b1ac736eb0e9f0420f687f5bb106ece5c0cf744f4876b71bb1",
            "55e577cc526ac7f21b0d11f386d56e0c22118b91b5c2d79901ea1dc259b4ae46",
        ),
        "tdx8-2/s1": (
            "70a53064c23832ebb07cae7c36af80424694420086f02928291ef57cb62541ae",
            "55e577cc526ac7f21b0d11f386d56e0c22118b91b5c2d79901ea1dc259b4ae46",
        ),
        "tdx8-3/s1": (
            "428b83b3c66b79d7a609d95d454bf51c65652dc97b14015c636e4bf43b947bd7",
            "55e577cc526ac7f21b0d11f386d56e0c22118b91b5c2d79901ea1dc259b4ae46",
        ),
    },
}
NO_DISPLAY_TDX_RTMR0 = {
    "c3-standard-4": (
        "688CED22020FA108F1C7423F0CF3A8464296356F887BD4AF"
        "1B6EEC59F82D37FA50D87D57CAAD547AEE2F4A328647484F"
    ),
    "c3-standard-8": (
        "5B1A15B839AA8C300E6A5B007FF5FAD5C71120A0EAABC4C6"
        "41CDF95529F7F0F47FE22F8C3046AA4DA42544473DF0FCF9"
    ),
}
# The era default's entries the update's list does not carry (the cost the profiles README states).
ERA_ONLY_CERTIFICATES = (
    "Canonical Ltd. Secure Boot Signing",
    "Virtual UEFI SubCA",
    "Debian Secure Boot Signer",
)
ERA_ONLY_HASHES = {
    "7eac80a915c84cd4afec638904d94eb168a8557951a4d539b0713028552b6b8c",
    "804e354c6368bb27a90fae8e498a57052b293418259a019c4f53a2007254490f",
    "e7681f153121ea1e67f74bbcb0cdc5e502702c1b8cc55fb65d702dfba948b5f4",
}


def _digest(payload: bytes) -> tuple[int, str]:
    return len(payload), hashlib.sha256(payload).hexdigest()


@pytest.fixture(scope="module")
def era() -> dict:
    return tool.era_values(tool.load_era(predictor.DEFAULT_PROFILES_ROOT, ERA))


@pytest.fixture(scope="module")
def payload() -> bytes:
    return model.authenticated_update_payload(DBX_UPDATE.read_bytes())


def _manifest(tee_type: str) -> dict:
    """The committed digest manifest (``MANIFESTS``) carrying the static ``grub.cfg``."""
    manifest = json.loads((FIXTURES / MANIFESTS[tee_type]).read_text())
    release = json.loads((FIXTURES / "static-golden.json").read_text())[
        "kernel_release"
    ]
    cmdline = model.gcp_static_cmdline(ROOTHASH, debug_build=False)
    grub_cfg = model.render_static_grub_cfg(release, cmdline)
    manifest["boot"]["grub_cfg"] = {
        "bytes": grub_cfg.hex(),
        "digests": model.digests_of(grub_cfg),
    }
    manifest["boot"]["kernel_cmdline"] = cmdline
    return manifest


def _diagnostic_image_manifest(tee_type: str) -> dict:
    path, digest = DIAGNOSTIC_IMAGE_INPUTS[tee_type]
    data = path.read_bytes()
    assert hashlib.sha256(data).hexdigest() == digest, path
    return json.loads(data)


def _index_bytes() -> bytes:
    """One synthetic index build: the May build's CFV, and the first eight hex digits, zero-padded,
    of the May build's UEFI, endorsement and TDX MRTD digests and of another Google build's SEV-SNP
    measurements."""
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
                    "snp": {
                        "svn": 2,
                        "measurements": {
                            "2": "0e017d2f" + "0" * 88,
                            "4": "21199b36" + "0" * 88,
                        },
                    },
                    "tdx": {"svn": 2, "mrtds": ["c1ee9c16" + "0" * 88]},
                    "cfv_sha384": CFV_MAY,
                }
            ],
        }
    )


def _predict(
    tee_type: str,
    manifest: dict | None = None,
    *,
    rows: list | None = None,
    update: bytes | None = None,
) -> dict:
    sidecar = json.dumps(
        {"schema": "chutes.cpu-build-identity", "version": 1, "dev_identity": True}
    ).encode()
    return predictor.predict(
        inputs=manifest or _manifest(tee_type),
        tee_type=tee_type,
        secure_boot=SECURE_BOOT[tee_type],
        dbx_update=DBX_UPDATE.read_bytes() if update is None else update,
        index_bytes=_index_bytes(),
        reference_uefi=None,
        posture=predictor.development_posture(sidecar, False),
        era=ERA,
        rows=rows or ROWS[tee_type],
        rtmr3="F26EDC6B" + "0" * 88 if tee_type == "tdx" else None,
    )


def _dbx_event_data(dbx: bytes) -> bytes:
    return model.uefi_variable_data(model.EFI_IMAGE_SECURITY_DATABASE, "dbx", dbx)


# --- the one state: the signed update's payload -----------------------------------------------------


def test_the_update_its_payload_and_the_stated_cost(era, payload):
    """The committed values, and the stated cost: the payload is one EFI_CERT_SHA256 list of 371
    hashes, 191 of them not in the era default, and it does not carry the era default's three
    revoked X.509 certificates or its three hashes absent from the update (Canonical's own stock
    posture)."""
    update = DBX_UPDATE.read_bytes()
    assert _digest(update) == UPDATE
    assert (DBX_FIXTURES / "SHA256SUMS").read_text().split()[0] == UPDATE[1]
    assert _digest(era["dbx"]) == DEFAULT_DBX
    # EFI_TIME (16 bytes) + WIN_CERTIFICATE_UEFI_GUID (dwLength 3 318), then the payload.
    assert struct.unpack_from("<I", update, 16)[0] == WIN_CERTIFICATE_LENGTH
    assert payload == update[16 + WIN_CERTIFICATE_LENGTH :]
    assert _digest(payload) == PAYLOAD
    ((signature_type, header, hashes),) = model.signature_lists(
        payload, where="payload"
    )
    assert signature_type == model.EFI_CERT_SHA256.bytes_le and header == b""
    assert len(hashes) == 371
    update_hashes = {signature[16:].hex() for signature in hashes}
    era_lists = model.signature_lists(era["dbx"], where="era dbx")
    era_hashes = {
        signature[16:].hex()
        for kind, _header, signatures in era_lists
        if kind == model.EFI_CERT_SHA256.bytes_le
        for signature in signatures
    }
    certificates = [
        signatures[0][16:]
        for kind, _header, signatures in era_lists
        if kind == model.EFI_CERT_X509.bytes_le
    ]
    assert (len(era_hashes), len(update_hashes - era_hashes)) == (183, 191)
    assert era_hashes - update_hashes == ERA_ONLY_HASHES
    assert len(certificates) == 3
    subjects = [model.certificate_names(der)[1] for der in certificates]
    for name, subject in zip(ERA_ONLY_CERTIFICATES, subjects, strict=True):
        assert name.encode() in subject, name


@pytest.mark.parametrize("tee_type", ["tdx", "sev-snp"])
def test_every_prediction_measures_the_signed_updates_payload(era, payload, tee_type):
    prediction = _predict(tee_type)
    manifest = _manifest(tee_type)
    assert prediction["inputs"]["dbx_update_sha256"] == UPDATE[1]
    assert prediction["inputs"]["dbx_payload_sha256"] == PAYLOAD[1]
    # the update and its payload are the only dbx the prediction names: no era default, no
    # separately supplied dbx file
    assert "era_dbx_sha256" not in prediction["inputs"]
    assert "dbx_seed_sha256" not in prediction["inputs"]
    if tee_type == "tdx":
        for row in prediction["rows"]:
            profile = tool.load_profile(
                predictor.DEFAULT_PROFILES_ROOT, row["rtmr0_template"]["profile_id"]
            )
            template, _events = model.rtmr0_template(
                manifest,
                profile,
                era,
                payload,
                profile_sha256=tool.document_sha256(profile),
                secure_boot=False,
            )
            assert row["rtmr0_template"] == template
            assert template["after_cfv"][DBX_INDEX] == DIAGNOSTIC_DBX_EVENT["sha384"]
            # PK, KEK and db stay the era's; only the dbx event differs from the era default's.
            era_default, _events = model.rtmr0_template(
                manifest,
                profile,
                era,
                era["dbx"],
                profile_sha256=tool.document_sha256(profile),
                secure_boot=False,
            )
            assert [
                index
                for index, (one, two) in enumerate(
                    zip(template["after_cfv"], era_default["after_cfv"], strict=True)
                )
                if one != two
            ] == [DBX_INDEX]
    else:
        events = model.vtpm_pcr7_events(manifest, era, payload, secure_boot=True)
        assert prediction["events"]["PCR7"] == [
            event.entry("sha256") for event in events
        ]
        assert events[DBX_INDEX].what == "dbx"
        assert (
            events[DBX_INDEX].digest("sha256").hex().upper() == DIAGNOSTIC_DBX_EVENT["sha256"]
        )
        for row in prediction["rows"]:
            assert row["vtpm_pcrs"]["7"] == model.replay_events(events, "sha256")
            assert row["vtpm_pcrs"]["7"] != model.replay_events(
                model.vtpm_pcr7_events(manifest, era, era["dbx"], secure_boot=True),
                "sha256",
            )


@pytest.mark.parametrize("tee_type", ["tdx", "sev-snp"])
def test_the_prediction_reads_only_the_update_its_manifest_names(
    era, payload, tee_type
):
    """The predictor binds the update to the sealed root: an update whose sha256 is not the
    manifest's (the era's default, the payload alone, another signed variable) is refused.
    """
    other_signed = DBX_UPDATE.read_bytes()[: 16 + WIN_CERTIFICATE_LENGTH] + era["dbx"]
    for update in (era["dbx"], payload, other_signed):
        with pytest.raises(model.PredictionError, match="is not the sealed root's"):
            _predict(tee_type, update=update)
    # A manifest naming another signed variable predicts from that variable's payload: the
    # registers follow the update, never a constant.
    manifest = copy.deepcopy(_manifest(tee_type))
    manifest["dbx_update_sha256"] = hashlib.sha256(other_signed).hexdigest()
    one, two = _predict(tee_type), _predict(tee_type, manifest, update=other_signed)
    assert two["inputs"]["dbx_payload_sha256"] == DEFAULT_DBX[1]
    assert one["events"] != two["events"] or one["rows"] != two["rows"]


# --- the diagnostic boots: the payload and the registers they measured --------------------------------


def test_the_payload_replays_to_the_diagnostic_logs_dbx_event(payload):
    data = _dbx_event_data(payload)
    assert hashlib.sha384(data).hexdigest().upper() == DIAGNOSTIC_DBX_EVENT["sha384"]
    assert hashlib.sha256(data).hexdigest().upper() == DIAGNOSTIC_DBX_EVENT["sha256"]
    assert len(DIAGNOSTIC_LOGS) == 4 and len(set(DIAGNOSTIC_LOGS.values())) == 4


def test_the_predictor_gives_the_diagnostic_sev_snp_pcr7():
    """The diagnostic SEV-SNP n2d-standard-2 boots (Secure Boot on, first boot and reset): PCR7 of
    their image predicted with the update's payload is the value both logs replay to, event by event
    at the dbx."""
    prediction = _predict(
        "sev-snp", _diagnostic_image_manifest("sev-snp"), rows=[(2, "n2d-standard-2")]
    )
    (row,) = prediction["rows"]
    assert row["vtpm_pcrs"]["7"] == DIAGNOSTIC_SNP_PCR7
    dbx_event = prediction["events"]["PCR7"][DBX_INDEX]
    assert (dbx_event["what"], dbx_event["digest"]) == ("dbx", DIAGNOSTIC_DBX_EVENT["sha256"])
    assert prediction["inputs"]["dbx_payload_sha256"] == PAYLOAD[1]


def test_the_predictor_gives_the_diagnostic_tdx_rtmr0(era, payload):
    """The diagnostic TDX c3-standard-4 boots (Secure Boot off, May CFV, first boot and reset):
    their image's c3-standard-4 template carries their dbx event; on the diagnostic instance's own
    shape (the committed profile with the display device's NVMe slot) the template with the
    update's payload evaluates to the RTMR0 both logs replay to."""
    manifest = _diagnostic_image_manifest("tdx")
    prediction = _predict("tdx", manifest, rows=[(4, "c3-standard-4")])
    (row,) = prediction["rows"]
    predicted = row["rtmr0_template"]
    assert predicted["after_cfv"][DBX_INDEX] == DIAGNOSTIC_DBX_EVENT["sha384"]
    # Without the display device, the row is the RTMR0 the second build's no-display c3-standard-4
    # captures replayed.
    assert row["rtmr0_reference"] == NO_DISPLAY_TDX_RTMR0["c3-standard-4"]
    assert row["rtmr0_reference"] == model.evaluate_rtmr0_template(
        predicted, DIAGNOSTIC_TDX_CFV
    )
    profile = tool.load_profile(predictor.DEFAULT_PROFILES_ROOT, "tdx-c3-standard-4")
    displayed = {
        **profile,
        "boot_device_path_prefix": DIAGNOSTIC_BOOT_DEVICE_PATH_PREFIX,
        "boot0001": DIAGNOSTIC_BOOT0001,
    }
    # The display device moves only the NVMe controller's PCI device number (4 -> 5).
    for key in ("boot_device_path_prefix", "boot0001"):
        committed, observed = bytes.fromhex(profile[key]), bytes.fromhex(displayed[key])
        assert len(committed) == len(observed)
        assert [
            (committed[index], observed[index])
            for index in range(len(committed))
            if committed[index] != observed[index]
        ] == [(0x04, 0x05)]
    tool.validate_profile(displayed)
    template, events = model.rtmr0_template(
        manifest,
        displayed,
        era,
        payload,
        profile_sha256=tool.document_sha256(displayed),
        secure_boot=False,
    )
    assert model.evaluate_rtmr0_template(template, DIAGNOSTIC_TDX_CFV) == DIAGNOSTIC_TDX_RTMR0
    differing = [
        events[index].what
        for index, (one, two) in enumerate(
            zip(template["after_cfv"], predicted["after_cfv"], strict=True)
        )
        if one != two
    ]
    assert differing == ["Boot0002", "Boot0001"]
    # With the era's default instead, the same shape gives another RTMR0 (the boots measured the
    # payload).
    era_template, _events = model.rtmr0_template(
        manifest,
        displayed,
        era,
        era["dbx"],
        profile_sha256=tool.document_sha256(displayed),
        secure_boot=False,
    )
    assert model.evaluate_rtmr0_template(era_template, DIAGNOSTIC_TDX_CFV) != DIAGNOSTIC_TDX_RTMR0


# --- the second build: the no-display TDX RTMR0, observed -----------------------------------------


def _second_build_tdx_manifest() -> dict:
    path, digest = SECOND_BUILD_TDX_INPUTS
    data = path.read_bytes()
    assert hashlib.sha256(data).hexdigest() == digest, path
    return json.loads(data)


def test_the_no_display_tdx_literals_name_their_captures():
    """Six c3-standard-4 captures (three fresh first boots and one instance's three later boots)
    and three c3-standard-8 fresh first boots, each its own signed document; the two shapes and
    the diagnostic display-device shape measure three different RTMR0 values."""
    counts = {shape: len(captures) for shape, captures in NO_DISPLAY_TDX_CAPTURES.items()}
    assert counts == {"c3-standard-4": 6, "c3-standard-8": 3}
    evidence = [
        digests[0]
        for captures in NO_DISPLAY_TDX_CAPTURES.values()
        for digests in captures.values()
    ]
    assert len(set(evidence)) == len(evidence) == 9
    assert sorted(NO_DISPLAY_TDX_RTMR0) == sorted(NO_DISPLAY_TDX_CAPTURES)
    assert len({*NO_DISPLAY_TDX_RTMR0.values(), DIAGNOSTIC_TDX_RTMR0}) == 3


@pytest.mark.parametrize(("vcpus", "shape"), ROWS["tdx"])
def test_the_predictor_gives_the_observed_no_display_tdx_rtmr0(
    era, payload, vcpus, shape
):
    """The second build's ordinary TDX boots (no display device, Secure Boot off, May CFV): its
    row for the shape (the committed profile) carries the payload's dbx event and evaluates at the
    May CFV to the RTMR0 every capture of that shape replayed. The diagnostic boots' image gives the
    same row, and the era's default dbx in its place gives another value."""
    manifest = _second_build_tdx_manifest()
    diagnostic_manifest = _diagnostic_image_manifest("tdx")
    # The two images differ only in what their root hashes name, which RTMR0 does not measure.
    assert {key: value for key, value in manifest.items() if key != "boot"} == {
        key: value for key, value in diagnostic_manifest.items() if key != "boot"
    }
    moved = {"grub_cfg", "kernel_cmdline"}
    assert {
        key: value for key, value in manifest["boot"].items() if key not in moved
    } == {key: value for key, value in diagnostic_manifest["boot"].items() if key not in moved}
    prediction = _predict("tdx", manifest, rows=[(vcpus, shape)])
    (row,) = prediction["rows"]
    template = row["rtmr0_template"]
    assert template["after_cfv"][DBX_INDEX] == DIAGNOSTIC_DBX_EVENT["sha384"]
    assert prediction["inputs"]["dbx_payload_sha256"] == PAYLOAD[1]
    assert row["rtmr0_reference"] == NO_DISPLAY_TDX_RTMR0[shape]
    assert model.evaluate_rtmr0_template(template, CFV_MAY) == NO_DISPLAY_TDX_RTMR0[shape]
    (diagnostic_row,) = _predict("tdx", diagnostic_manifest, rows=[(vcpus, shape)])["rows"]
    assert diagnostic_row["rtmr0_template"] == template
    assert diagnostic_row["rtmr0_reference"] == NO_DISPLAY_TDX_RTMR0[shape]
    # With the era's default instead, the same shape gives another RTMR0 (the captures measured the
    # payload).
    profile = tool.load_profile(predictor.DEFAULT_PROFILES_ROOT, f"tdx-{shape}")
    era_template, _events = model.rtmr0_template(
        manifest,
        profile,
        era,
        era["dbx"],
        profile_sha256=tool.document_sha256(profile),
        secure_boot=False,
    )
    assert model.evaluate_rtmr0_template(era_template, CFV_MAY) != NO_DISPLAY_TDX_RTMR0[shape]


def test_canonicals_stock_captures_measured_the_payload_and_none_images_the_default(
    era, payload
):
    """The committed stock logs: every boot of Canonical's image, whose dbxs is the same signed
    update, measured its payload (TDX with Secure Boot off and on, SEV-SNP); the images with no
    initial state measured the era's default."""
    data = _dbx_event_data(payload)
    for path in sorted(STOCK_LOGS.iterdir()):
        if path.suffix not in (".ccel", ".tpmlog"):
            continue
        measured = tool.era_variables(path.read_bytes())["dbx"]
        if path.name.startswith(("stock-none-", "gcpred-")):
            assert measured == era["dbx"], path.name
            continue
        assert measured == payload, path.name
        (event,) = [
            item
            for item in ccel.parse_event_log(path.read_bytes())
            if item.event_type == model.EV_EFI_VARIABLE_DRIVER_CONFIG
            and tool.uefi_variable(item.data)[1] == "dbx"
        ]
        assert event.data == data, path.name


def test_the_rules_vectors_carry_the_dbx_initial_state(payload):
    """The rules vectors' ``dbx_initial_state``: the update, the payload and the dbx event every
    boot measures; ``observed`` names the diagnostic boots' logs and the stock logs.
    """
    block = json.loads(RULES_VECTORS.read_text())["dbx_initial_state"]
    assert (block["update"]["bytes"], block["update"]["sha256"]) == UPDATE
    assert (block["payload"]["bytes"], block["payload"]["sha256"]) == PAYLOAD
    assert block["event"] == {
        "type": model.EV_EFI_VARIABLE_DRIVER_CONFIG,
        **DIAGNOSTIC_DBX_EVENT,
    }
    assert block["observed"]["diagnostic"] == DIAGNOSTIC_LOGS
    assert len(block["observed"]["stock"]) == 6
    for name, digest in block["observed"]["stock"].items():
        assert hashlib.sha256((STOCK_LOGS / name).read_bytes()).hexdigest() == digest


# --- why every dbx writer stays masked: the one state holds --------------------------------------------


def test_the_mask_keeps_one_state_whatever_a_writer_would_do(era, payload):
    """secureboot-db would apply the root's update, which adds nothing to its own payload, but any
    other content a writer applied would give the next boot another dbx, so every writer stays
    masked.
    """
    update = DBX_UPDATE.read_bytes()
    assert model.dbx_after_update(payload, update) == payload
    other = update[: 16 + WIN_CERTIFICATE_LENGTH] + era["dbx"]
    changed = model.dbx_after_update(payload, other)
    assert changed != payload and changed.startswith(payload)
    snp = _manifest("sev-snp")
    assert model.replay_events(
        model.vtpm_pcr7_events(snp, era, payload, secure_boot=True), "sha256"
    ) != model.replay_events(
        model.vtpm_pcr7_events(snp, era, changed, secure_boot=True), "sha256"
    )
    appended = model.dbx_after_update(era["dbx"], update)
    assert _digest(appended) == APPENDED
    assert len({era["dbx"], appended, payload}) == 3


@pytest.mark.parametrize(
    "shape",
    [
        "raw-signature-list",
        "bare-payload",
        "no-time",
        "other-certificate-type",
        "other-certificate-guid",
        "time-pad1",
        "time-nanosecond",
        "time-zone",
        "time-daylight",
        "time-pad2",
        "certificate-short",
        "certificate-long",
        "certificate-not-der",
        "no-payload",
        "payload-not-a-list",
        "truncated",
        "empty",
    ],
)
def test_a_bare_list_or_a_malformed_authenticated_variable_is_refused(era, shape):
    """The model the exporter and the predictor share accepts only a well-formed authenticated
    variable whose payload is a signature-list sequence."""
    authenticated = DBX_UPDATE.read_bytes()
    # EFI_VARIABLE_AUTHENTICATION_2: EFI_TIME (16 bytes), then WIN_CERTIFICATE_UEFI_GUID:
    # dwLength (4), wRevision (2), wCertificateType 0x0EF1 (2), CertType = the PKCS#7 GUID (16).
    assert authenticated[22:24] == b"\xf1\x0e"
    assert uuid.UUID(bytes_le=authenticated[24:40]) == model.EFI_CERT_TYPE_PKCS7
    length = WIN_CERTIFICATE_LENGTH

    def with_byte(offset: int, value: int) -> bytes:
        return authenticated[:offset] + bytes([value]) + authenticated[offset + 1 :]

    update = {
        # A bare EFI_SIGNATURE_LIST array (the era's default; the update's own payload).
        "raw-signature-list": era["dbx"],
        "bare-payload": authenticated[16 + length :],
        "no-time": authenticated[16:],
        "other-certificate-type": authenticated[:22] + b"\x02\x00" + authenticated[24:],
        "other-certificate-guid": authenticated[:24] + bytes(16) + authenticated[40:],
        "time-pad1": with_byte(7, 1),
        "time-nanosecond": with_byte(8, 1),
        "time-zone": with_byte(12, 1),
        "time-daylight": with_byte(14, 1),
        "time-pad2": with_byte(15, 1),
        "certificate-short": authenticated[:16]
        + struct.pack("<I", length - 1)
        + authenticated[20:],
        "certificate-long": authenticated[:16]
        + struct.pack("<I", length + 28)
        + authenticated[20:],
        "certificate-not-der": with_byte(40, 0x31),
        "no-payload": authenticated[: 16 + length],
        "payload-not-a-list": authenticated + b"\x00",
        "truncated": authenticated[: len(authenticated) // 2],
        "empty": b"",
    }[shape]
    with pytest.raises(model.PredictionError, match="^dbx update"):
        model.authenticated_update_payload(update)
    with pytest.raises(model.PredictionError):
        model.dbx_after_update(era["dbx"], update)


# The EFI_TIME is a real instant and the CertData is within the strict bound: strict DER at every
# depth, an RFC 2315 SignedData under the UEFI profile whose certificates follow RFC 5280's
# template. Not refusal reasons: SET OF order, an encoded DEFAULT, contents the bound does not
# interpret, and a certificate's validity against any clock; the signature and the chain are the
# firmware's.


def _der_length(length: int) -> bytes:
    if length < 0x80:
        return bytes([length])
    encoded = length.to_bytes((length.bit_length() + 7) // 8, "big")
    return bytes([0x80 | len(encoded)]) + encoded


def _with_certificate(certificate: bytes) -> bytes:
    """The committed update with ``certificate`` as its CertData (``dwLength`` follows it)."""
    authenticated = DBX_UPDATE.read_bytes()
    return (
        authenticated[:16]
        + struct.pack("<I", 24 + len(certificate))
        + authenticated[20:40]
        + certificate
        + authenticated[16 + WIN_CERTIFICATE_LENGTH :]
    )


# PKCS#7 content types as DER OBJECT IDENTIFIER contents (RFC 2315): id-data, id-signedData.
ID_DATA = bytes.fromhex("2a864886f70d010701")
ID_SIGNED_DATA = bytes.fromhex("2a864886f70d010702")
# Canonical's CertData (3 294 bytes): the bare SignedData 30 82 0c da: version 02 01 01 at 4,
# digestAlgorithms 31 0f at 7, contentInfo 30 0b at 24 (06 09 id-data, no content),
# certificates a0 82 0a ed at 37 (two), signerInfos 31 82 01 c4 at 2838: one SignerInfo 30 82 01
# c0 at 2842: version 02 01 01 at 2846, ..., the signature 04 82 01 00 at 3034 (256 bytes).
SIGNED_DATA_AT = {
    "version": (4, "020101"),
    "digest_algorithms": (7, "310f"),
    "content_info": (24, "300b0609" + ID_DATA.hex()),
    "certificates": (37, "a0820aed"),
    "signer_infos": (2838, "318201c4"),
    "signer_version": (2846, "020101"),
    "signature": (3034, "04820100"),
}


def _signed_data_shapes() -> dict[str, bytes]:
    """CertData variants of the update's own SignedData; each changes one structural fact."""
    authenticated = DBX_UPDATE.read_bytes()
    certificate = authenticated[40 : 16 + WIN_CERTIFICATE_LENGTH]
    assert certificate[:4] == bytes.fromhex("30820cda")
    assert len(certificate) == 4 + 0x0CDA
    for offset, encoded in SIGNED_DATA_AT.values():
        assert certificate[offset:].startswith(bytes.fromhex(encoded)), offset
    version = SIGNED_DATA_AT["version"][0]
    content_info_end = SIGNED_DATA_AT["content_info"][0] + 13
    signer_infos = SIGNED_DATA_AT["signer_infos"][0]

    def with_byte(offset: int, value: int) -> bytes:
        return certificate[:offset] + bytes([value]) + certificate[offset + 1 :]

    content_info = (
        b"\x06\x09" + ID_DATA + b"\xa0" + _der_length(len(certificate)) + certificate
    )
    without_signers = certificate[4:signer_infos]
    return {
        "empty-sequence": b"\x30\x00",
        "truncated-inner-element": b"\x30\x01\xff",
        "inner-element-overruns": b"\x30\x82\x0c\xd9" + certificate[4:-1],
        "trailing-element": certificate + b"\x05\x00",
        "non-minimal-length": b"\x30\x83\x00\x0c\xda" + certificate[4:],
        "indefinite-length": b"\x30\x80" + certificate[4:] + b"\x00\x00",
        "signed-data-version-3": with_byte(version + 2, 0x03),
        "digest-algorithms-not-a-set": with_byte(
            SIGNED_DATA_AT["digest_algorithms"][0], 0x30
        ),
        "content-not-id-data": with_byte(content_info_end - 1, 0x02),
        "no-signer-infos": b"\x30"
        + _der_length(len(without_signers))
        + without_signers,
        "signer-infos-not-a-set": with_byte(signer_infos, 0x30),
        "signer-info-version-3": with_byte(
            SIGNED_DATA_AT["signer_version"][0] + 2, 0x03
        ),
        "signature-not-an-octet-string": with_byte(
            SIGNED_DATA_AT["signature"][0], 0x03
        ),
        "content-info-of-id-data": b"\x30"
        + _der_length(len(content_info))
        + content_info,
    }


SIGNED_DATA_SHAPES = sorted(_signed_data_shapes())
# EFI_TIME: Year (2, little-endian), Month, Day, Hour, Minute, Second. The update's: 2010-03-06
# 19:17:21.
UPDATE_TIME = (2010, 3, 6, 19, 17, 21)
EFI_TIME_SHAPES = {
    "year-1899": (0, struct.pack("<H", 1899)),
    "month-0": (2, b"\x00"),
    "month-13": (2, b"\x0d"),
    "month-255": (2, b"\xff"),
    "day-0": (3, b"\x00"),
    "february-30": (2, b"\x02\x1e"),
    "hour-24": (4, b"\x18"),
    "minute-60": (5, b"\x3c"),
    "second-60": (6, b"\x3c"),
}


def _malformed_structure(shape: str) -> bytes:
    if shape in EFI_TIME_SHAPES:
        offset, value = EFI_TIME_SHAPES[shape]
        authenticated = DBX_UPDATE.read_bytes()
        assert struct.unpack_from("<HBBBBB", authenticated, 0) == UPDATE_TIME
        return authenticated[:offset] + value + authenticated[offset + len(value) :]
    return _with_certificate(_signed_data_shapes()[shape])


@pytest.mark.parametrize("shape", sorted(EFI_TIME_SHAPES) + SIGNED_DATA_SHAPES)
def test_an_impossible_efi_time_or_a_certdata_that_is_not_a_signed_data_is_refused(
    era, payload, shape
):
    """The payload is the real one, so only the authenticated variable's structure refuses."""
    update = _malformed_structure(shape)
    assert update.endswith(payload)
    with pytest.raises(
        model.PredictionError, match="^dbx update: its (EFI_TIME|CertData|WIN)"
    ):
        model.authenticated_update_payload(update)
    with pytest.raises(model.PredictionError):
        model.dbx_after_update(era["dbx"], update)


def test_the_signed_data_is_accepted_bare_or_in_its_content_info(payload):
    """The UEFI form is a DER SignedData with or without its ContentInfo (id-signedData,
    [0] EXPLICIT); Canonical's update carries the bare SignedData. Both give the same payload.
    """
    authenticated = DBX_UPDATE.read_bytes()
    certificate = authenticated[40 : 16 + WIN_CERTIFICATE_LENGTH]
    content_info = (
        b"\x06\x09"
        + ID_SIGNED_DATA
        + b"\xa0"
        + _der_length(len(certificate))
        + certificate
    )
    wrapped = _with_certificate(b"\x30" + _der_length(len(content_info)) + content_info)
    assert _with_certificate(certificate) == authenticated
    assert wrapped == kit.content_info_wrapped()
    assert model.authenticated_update_payload(authenticated) == payload
    assert model.authenticated_update_payload(wrapped) == payload


@pytest.mark.parametrize(
    "shape", ["month-255", "empty-sequence", "truncated-inner-element"]
)
def test_the_predictor_refuses_a_malformed_update_its_manifest_names(shape):
    """Three malformed updates: the update's sha256 is the manifest's, so only its structure refuses
    (the predictor never computes a prediction from it)."""
    update = _malformed_structure(shape)
    for tee_type in ("tdx", "sev-snp"):
        manifest = copy.deepcopy(_manifest(tee_type))
        manifest["dbx_update_sha256"] = hashlib.sha256(update).hexdigest()
        with pytest.raises(model.PredictionError, match="^dbx update"):
            _predict(tee_type, manifest, update=update)


# --- The CertData's bound -------------------


@pytest.mark.parametrize("name", kit.CERTDATA_MUTANTS)
def test_a_certdata_outside_the_bound_is_refused(era, payload, name):
    """Byte mutants of Canonical's CertData, a SignedData without certificates and one synthetic
    refusal per profile rule are refused; the payload is the real one, so only the CertData
    refuses."""
    update = kit.mutant_update(name)
    assert update.endswith(payload)
    original = DBX_UPDATE.read_bytes()
    assert (update[:16], update[20:40]) == (original[:16], original[20:40])
    with pytest.raises(model.PredictionError, match="^dbx update: its ") as refused:
        model.authenticated_update_payload(update)
    assert re.search(kit.CERTDATA_REFUSALS[name], str(refused.value)), str(refused.value)
    with pytest.raises(model.PredictionError):
        model.dbx_after_update(era["dbx"], update)


@pytest.mark.parametrize("name", kit.CERTDATA_MUTANTS)
def test_the_predictor_refuses_a_certdata_mutant_its_manifest_names(name):
    """The mutants through ``predict``, TDX and SEV-SNP: the manifest names the mutant's sha256, so
    only its CertData refuses."""
    update = kit.mutant_update(name)
    for tee_type in ("tdx", "sev-snp"):
        manifest = copy.deepcopy(_manifest(tee_type))
        manifest["dbx_update_sha256"] = hashlib.sha256(update).hexdigest()
        with pytest.raises(model.PredictionError, match=kit.CERTDATA_REFUSALS[name]):
            _predict(tee_type, manifest, update=update)


@pytest.mark.parametrize("tee_type", ["tdx", "sev-snp"])
def test_the_predictor_accepts_the_signed_data_in_its_content_info(tee_type):
    """The other UEFI form of the same SignedData predicts every register of the bare one."""
    wrapped = kit.content_info_wrapped()
    manifest = copy.deepcopy(_manifest(tee_type))
    manifest["dbx_update_sha256"] = hashlib.sha256(wrapped).hexdigest()
    prediction = _predict(tee_type, manifest, update=wrapped)
    honest = _predict(tee_type)
    assert prediction["inputs"]["dbx_payload_sha256"] == PAYLOAD[1]
    assert prediction["inputs"]["dbx_update_sha256"] != UPDATE[1]
    assert prediction["rows"] == honest["rows"]


def _country_value(encoded: str) -> bytes:
    """Canonical's update with the leaf subject's C=US value (PrintableString "US" at CertData
    offset 265, an AttributeTypeAndValue's "one element") replaced by ``encoded`` (hex).
    """
    assert kit.certdata()[265:269] == bytes.fromhex("13025553")
    return kit.with_certdata(
        kit.splice(265, 269, bytes.fromhex(encoded), kit.LEAF_COUNTRY)
    )


# Strict DER at a place the schema admits any one element: each refused value, and ...
DER_VALUE_REFUSALS = {
    "end-of-contents": ("0000", "end-of-contents"),
    "constructed-octet-string": ("2403040100", "in the wrong form"),
    "primitive-sequence": ("1000", "in the wrong form"),
    "primitive-set": ("1100", "in the wrong form"),
    "boolean-two-octets": ("01020000", "BOOLEAN"),
    "boolean-01": ("010101", "BOOLEAN"),
    "integer-empty": ("0200", "INTEGER"),
    "integer-leading-zero": ("02020001", "INTEGER"),
    "integer-leading-ff": ("0202ff80", "INTEGER"),
    "bit-string-empty": ("0300", "BIT STRING"),
    "bit-string-unused-8": ("03020800", "BIT STRING"),
    "bit-string-lone-unused-count": ("030101", "BIT STRING"),
    "bit-string-unused-bits-set": ("03020101", "BIT STRING"),
    "null-with-contents": ("050100", "NULL"),
    "oid-empty": ("0600", "OBJECT IDENTIFIER"),
    "oid-sub-identifier-not-minimal": ("06032a8001", "OBJECT IDENTIFIER"),
    "oid-unterminated": ("06022a81", "OBJECT IDENTIFIER"),
    "utc-time-february-30": ("170d" + b"230230202044Z".hex(), "UTCTime"),
    "utc-time-second-60": ("170d" + b"230216202060Z".hex(), "UTCTime"),
    "utc-time-without-seconds": ("170b" + b"2302162020Z".hex(), "UTCTime"),
    "utc-time-offset": ("1711" + b"230216202044+0000".hex(), "UTCTime"),
    "generalized-time-fraction": (
        "1811" + b"20230216202044.5Z".hex(),
        "GeneralizedTime",
    ),
    "generalized-time-month-13": ("180f" + b"20231316202044Z".hex(), "GeneralizedTime"),
    "printable-string-asterisk": ("1302552a", "PrintableString"),
    "printable-string-at-sign": ("130140", "PrintableString"),
    "ia5-string-eight-bit": ("160180", "IA5String"),
    "numeric-string-letter": ("120141", "NumericString"),
    "visible-string-control": ("1a0107", "VisibleString"),
    "utf8-string-invalid": ("0c01ff", "UTF8String"),
    "utf8-string-surrogate": ("0c03eda080", "UTF8String"),
    "bmp-string-odd": ("1e0141", "BMPString"),
}
# ... each accepted one: valid contents, and the contents the bound does not interpret (another string
# type's, an OCTET STRING's, a context-specific primitive's).
DER_VALUE_ACCEPTED = {
    "printable-string": "13025553",
    "utf8-string": "0c025553",
    "bmp-string": "1e020055",
    "ia5-string": "16025553",
    "numeric-string": "12023132",
    "visible-string": "1a025553",
    "t61-string-any-octet": "1401ff",
    "universal-string-odd": "1c0141",
    "octet-string-any-octet": "0401ff",
    "context-primitive-any-octet": "8001ff",
    "boolean-true": "0101ff",
    "integer-zero": "020100",
    "integer-minus-one": "0201ff",
    "integer-128": "02020080",
    "bit-string-empty": "030100",
    "bit-string-unused-bits-clear": "03020180",
    "null": "0500",
    "oid": "06032a8648",
    "utc-time": "170d" + b"230216202044Z".hex(),
    "utc-time-leap-day": "170d" + b"240229000000Z".hex(),
    "generalized-time": "180f" + b"20230216202044Z".hex(),
}


@pytest.mark.parametrize("case", sorted(DER_VALUE_REFUSALS))
def test_the_bound_refuses_a_der_value_outside_its_rules_at_any_depth(payload, case):
    encoded, refusal = DER_VALUE_REFUSALS[case]
    update = _country_value(encoded)
    assert update.endswith(payload)
    with pytest.raises(
        model.PredictionError, match="^dbx update: its CertData has a "
    ) as refused:
        model.authenticated_update_payload(update)
    assert refusal in str(refused.value)


@pytest.mark.parametrize("case", sorted(DER_VALUE_ACCEPTED))
def test_the_bound_accepts_valid_der_values_and_does_not_interpret_the_rest(payload, case):
    assert (
        model.authenticated_update_payload(_country_value(DER_VALUE_ACCEPTED[case]))
        == payload
    )


def _x509_shapes() -> dict[str, bytes]:
    """RFC 5280's template broken one rule at a time in the leaf certificate (each refused) ..."""
    validity_times = kit.tlv(0x17, b"230216202044Z") * 3
    return {
        "tbs-version-3": kit.with_bytes(53, "02", "03"),
        "certificate-signature-not-a-bit-string": kit.with_bytes(1061, "03", "04"),
        "algorithm-without-oid": kit.with_bytes(77, "06", "04"),
        "validity-time-as-octet-string": kit.with_bytes(223, "17", "04"),
        "validity-three-times": kit.splice(
            221, 253, kit.tlv(0x30, validity_times), kit.LEAF_TBS
        ),
        "key-not-a-bit-string": kit.with_bytes(409, "03", "04"),
        "rdn-empty": kit.splice(256, 256, b"\x31\x00", kit.LEAF_COUNTRY[:5]),
        "attribute-without-value": kit.splice(
            256, 269, bytes.fromhex("310730050603550406"), kit.LEAF_COUNTRY[:5]
        ),
        "extension-without-oid": kit.with_bytes(694, "06", "04"),
        "extensions-empty": kit.splice(684, 1046, b"\xa3\x02\x30\x00", kit.LEAF_TBS),
        "unique-id-constructed": kit.splice(
            684, 684, bytes.fromhex("a103030100"), kit.LEAF_TBS
        ),
        "tbs-trailing-field": kit.splice(1046, 1046, b"\x05\x00", kit.LEAF_TBS),
    }


def _x509_accepted() -> dict[str, bytes]:
    """... and what the bound admits: the optional unique identifiers (primitive BIT STRINGs), an
    encoded DEFAULT (version v1, a critical FALSE), a GeneralizedTime, the certificates in either
    order (SET OF order), sha256WithRSAEncryption, digest parameters absent."""
    certificate = kit.certdata()
    return {
        "unique-ids-primitive": kit.splice(
            684, 684, bytes.fromhex("810100" + "82020780"), kit.LEAF_TBS
        ),
        "version-v1-encoded": kit.with_bytes(53, "02", "00"),
        "critical-false-encoded": kit.with_bytes(1041, "ff", "00"),
        "not-after-generalized-time": kit.splice(
            238,
            253,
            kit.tlv(0x18, b"20240131202044Z"),
            kit.LEAF_TBS + (221,),
        ),
        "certificates-in-the-other-order": certificate[:41]
        + certificate[1322:2838]
        + certificate[41:1322]
        + certificate[2838:],
        "signer-sha256-with-rsa": kit.with_bytes(3031, "01", "0b"),
        "digest-parameters-absent": kit.splice(
            7,
            24,
            bytes.fromhex("310d300b0609" + kit.ID_SHA256.hex()),
            kit.SIGNED_DATA,
        ),
    }


@pytest.mark.parametrize("shape", sorted(_x509_shapes()))
def test_the_bound_refuses_a_certificate_outside_rfc_5280s_template(payload, shape):
    update = kit.with_certdata(_x509_shapes()[shape])
    assert update.endswith(payload)
    with pytest.raises(model.PredictionError, match=r"\(certificate 1: "):
        model.authenticated_update_payload(update)


@pytest.mark.parametrize("shape", sorted(_x509_accepted()))
def test_the_bound_accepts_what_it_admits(payload, shape):
    update = kit.with_certdata(_x509_accepted()[shape])
    assert model.authenticated_update_payload(update) == payload


# --- the predictor reads only the signed update ----------------------------------------------------


def test_the_predictor_reads_the_signed_update_and_has_no_seed_path():
    """The prediction's dbx comes only from the root's signed update: ``predict`` requires
    ``--dbx-update``; the CLI has no ``seed`` subcommand, ``predict`` no ``--dbx-seed`` option and
    ``predictor.predict`` no ``dbx_seed`` parameter; the predictor, the GCP playbook and the
    exporter name no separately written dbx file (``*.gce-dbx.bin``) and no era-default dbx digest."""
    parser = predictor.build_parser()
    (commands,) = [
        action
        for action in parser._actions
        if isinstance(action, argparse._SubParsersAction)
    ]
    assert set(commands.choices) == {"inputs", "predict"}
    options = {
        option: action
        for action in commands.choices["predict"]._actions
        for option in action.option_strings
    }
    assert options["--dbx-update"].required is True
    assert "--dbx-seed" not in options
    parameters = inspect.signature(predictor.predict).parameters
    assert "dbx_update" in parameters and "dbx_seed" not in parameters
    with pytest.raises(SystemExit) as refused:
        predictor.main(["seed", "--era", ERA, "--out", "image.gce-dbx.bin"])
    assert refused.value.code == 2
    for path in (SCRIPTS / "gcp-predict-measurements.py", PLAYBOOK, EXPORTER):
        text = path.read_text()
        assert "gce-dbx" not in text, path
        assert "dbx_seed" not in text and "dbx-seed" not in text, path
        assert "era_dbx_sha256" not in text, path


def test_the_exporter_registers_the_signed_update_and_no_other_key():
    """The printed images create line ends with the published update as
    --forbidden-database-file; the PK, KEK and db flags appear only in the sentence that says none
    is given."""
    text = EXPORTER.read_text()
    assert text.count("--forbidden-database-file=${dbx_word}") == 1
    assert "model.authenticated_update_payload(update)" in text
    for flag in (
        "--platform-key-file",
        "--key-exchange-key-file",
        "--signature-database-file",
    ):
        assert f"{flag}=" not in text, flag


# --- the GCP play masks every dbx writer, on GCP only ---------------------------------------------


def _plays() -> list[dict]:
    return yaml.safe_load(PLAYBOOK.read_text())


def _task(name: str) -> tuple[dict, dict]:
    (found,) = [
        (play, task)
        for play in _plays()
        for task in play.get("tasks", [])
        if task.get("name") == name
    ]
    return found


def _runs(condition: str, variables: dict) -> bool:
    environment = Environment()
    return bool(environment.compile_expression(condition)(**variables))


def test_the_gcp_play_masks_every_dbx_writer_only_on_gcp():
    play, task = _task(MASK_TASK)
    assert play["name"] == MASK_PLAY
    assert play["hosts"] == "vm" and play["become"] is True
    assert task["when"] == "(provider | default('')) == 'gcp'"
    assert task["ansible.builtin.systemd"] == {"name": "{{ item }}", "masked": True}
    assert task["loop"] == DBX_WRITERS
    assert _runs(task["when"], {"provider": "gcp"})
    for variables in ({"provider": "bare-metal"}, {"provider": ""}, {}):
        assert not _runs(task["when"], variables), variables
    names = [entry["name"] for entry in _plays()]
    # Before the RTMR3 extension and the build VM's cleanup, inside the measured image.
    assert names.index(MASK_PLAY) < names.index(
        "Extend RTMR3 with guest software stack"
    )
    assert names.index(MASK_PLAY) < names.index("Cleanup VM state")


def test_secureboot_db_is_named_only_by_the_gcp_mask_task():
    """Nothing else in the guest Ansible tree touches secureboot-db: bare-metal images keep it. The
    owner-VM stage 0's GCP image masks the same writers with the same GCP-only task (below).
    """
    mentions = []
    for path in sorted(GUEST.rglob("*")):
        if not path.is_file() or path.suffix not in {".yml", ".yaml", ".j2", ".sh"}:
            continue
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if "secureboot-db" in line and not line.lstrip().startswith("#"):
                mentions.append((path.relative_to(REPO_ROOT).as_posix(), line.strip()))
    assert mentions == [
        ("ansible/guest/playbooks/cpu-tee-vm.yml", f"- name: {MASK_TASK}"),
        ("ansible/guest/playbooks/cpu-tee-vm.yml", "- secureboot-db.service"),
        ("ansible/guest/playbooks/owner-vm-stage0.yml", f"- name: {MASK_TASK}"),
        ("ansible/guest/playbooks/owner-vm-stage0.yml", "- secureboot-db.service"),
    ]
    stage0 = yaml.safe_load((GUEST / "playbooks/owner-vm-stage0.yml").read_text())
    (task,) = [
        t
        for play in stage0
        for t in play.get("tasks", [])
        if t.get("name") == MASK_TASK
    ]
    assert task["when"] == "(provider | default('')) == 'gcp'"
    assert task["ansible.builtin.systemd"] == {"name": "{{ item }}", "masked": True}
    assert task["loop"] == DBX_WRITERS


def test_the_gcp_prepare_branch_predicts_from_the_signed_update_and_exports_it():
    """The prepare branch reads the root's update into the inputs manifest and into predict, and
    exports it byte for byte beside the outputs (the exporter's input); it runs no ``seed`` command,
    passes no ``--dbx-seed`` and names no ``*.gce-dbx`` file.
    """
    _play, task = _task(PREDICT_TASK)
    shell = task["ansible.builtin.shell"]["cmd"]
    for absent in ("gce-dbx", "--dbx-seed", '"$predictor" seed'):
        assert absent not in shell, absent
    assert (
        shell.count(
            'update="$work/root/usr/share/secureboot/updates/dbx/dbxupdate_x64.bin"'
        )
        == 1
    )
    assert shell.count('--dbx-update "$update"') == 2
    assert '--boot "$work/boot" --dbx-update "$update"' in shell
    predict = shell.split('"$predictor" predict', 1)[1].split("--out", 1)[0]
    assert '--dbx-update "$update"' in predict
    exported = shell.split('"$predictor" predict', 1)[1]
    assert 'dbx_export="$(dirname -- "$image")/dbxupdate_x64.bin"' in exported
    assert 'install -m 0644 "$update" "$dbx_export"' in exported
    assert 'cmp -s -- "$update" "$dbx_export" ||' in exported
