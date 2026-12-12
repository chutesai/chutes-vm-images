"""The GCP predictor.

On the committed digest manifests of the recorded images (``tests/fixtures/gcp_prediction/``) the
model reproduces every non-GRUB register of the recorded captures and the logs' GRUB events digest
by digest, emits the committed golden list for the static ``grub.cfg`` and refuses what it does not
model; a production-posture build refuses a provisional profile or era.
"""

import argparse
import hashlib
import importlib.util
import json
import re
import shutil
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = REPO_ROOT / "guest-tools/scripts"
FIXTURES = REPO_ROOT / "tests/fixtures/gcp_prediction"
PROFILES_ROOT = REPO_ROOT / "guest-tools/gcp-platform-profiles"
STOCK_LOG = REPO_ROOT / "tests/fixtures/gcp_platform_profiles/tdx-ubuntu-1.ccel"
DBX_UPDATE = REPO_ROOT / "tests/fixtures/gcp_dbx/dbxupdate_x64.bin"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
if str(REPO_ROOT / "tests/unit") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tests/unit"))

import gcp_dbx_update_testkit as dbx_kit  # noqa: E402
import gcp_prediction as model  # noqa: E402


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


predictor = _load(
    "prediction_test_predictor", SCRIPTS / "gcp-predict-measurements.py"
)
tool = predictor._profile_tool()
ccel = _load("prediction_test_tdx_ccel", SCRIPTS / "tdx-ccel.py")

ERA = "gce-2026-10"
# The configuration-volume (CFV) digest of Google's May firmware build (every observed TDX boot).
CFV_MAY = "4e1221cf6f7815beec39a994bff99142ed305210e2735b1134fc8ef363923cbdcca91fa71e2e25ee8e689fb7d2c075bf"
# Register values of the recorded captures that the model reproduces.
RTMR1_2DC7 = "BCF878134C0311341B785C9106B5B2F0022361F4FB89F6E477DCAB944983562C66002B55F1383F8B2F000EB424B684A6"
RTMR0_FIRST_BOOT = "7F0DEBCED801484424B74A82F081E974CDEBB0D07B7DB0C484D2E1753DD0973C439BA8D566A066A343AB368D48441D13"
GCE_PCR0_SEV_SNP_SVN2 = (
    "50597A27846E91D025EEF597ABBC89F72BFF9AF849094DB97B0684D8BC4C515E"
)
# The dbx the recorded reboots measured: the era default with the image's update appended by
# secureboot-db on the first boot (21 132 bytes); no prediction for a managed GCP image uses it.
APPENDED_SHA256 = "cefc8108"
# The era's Google default dbx: what the recorded first boots (images without an initial state)
# measured.
ERA_DBX_SHA256 = "14bbeada46dcb45efb204f3dce6b80b346b87294c04690a1dd121c4136afaca9"
# The root's signed dbx update and its payload: the dbx every boot of a managed GCP image measures
# (the image's dbx initial state; recorded boots measured it on TDX and SEV-SNP).
UPDATE_SHA256 = "3e56c3d9e5b12edbd9e4006413d87fba099de1eba33d2bea566e742166cb366a"
PAYLOAD_SHA256 = "920e358e0fa61c06d5b713e3e3a709ba994a430c9395d48e2c44010125768784"
# The twelve recorded TDX boots: first boots measure Google's default dbx, reboots the image's
# update appended on the first boot by secureboot-db.
FIRST_BOOTS = {"boot-1", "capture-1", "capture-2", "capture-3", "capture-4"}


def _json(name: str):
    return json.loads((FIXTURES / name).read_text())


@pytest.fixture(scope="module")
def evidence():
    return _json("evidence-events.json")


@pytest.fixture(scope="module")
def era():
    return tool.era_values(tool.load_era(PROFILES_ROOT, ERA))


@pytest.fixture(scope="module")
def appended(era):
    """The recorded reboots' dbx (secureboot-db's append), modelled for those captures only."""
    return model.dbx_after_update(era["dbx"], DBX_UPDATE.read_bytes())


def _template(manifest, era, dbx, *, secure_boot=False, profile="tdx-c3-standard-4"):
    loaded = tool.load_profile(PROFILES_ROOT, profile)
    return model.rtmr0_template(
        manifest,
        loaded,
        era,
        dbx,
        profile_sha256=tool.document_sha256(loaded),
        secure_boot=secure_boot,
    )


def test_the_dbx_update_input_matches_its_recorded_digest(appended):
    recorded = (DBX_UPDATE.parent / "SHA256SUMS").read_text().split()
    assert recorded == [
        "3e56c3d9e5b12edbd9e4006413d87fba099de1eba33d2bea566e742166cb366a",
        "dbxupdate_x64.bin",
    ]
    data = DBX_UPDATE.read_bytes()
    assert len(data) == 21170
    assert hashlib.sha256(data).hexdigest() == recorded[0]
    assert len(appended) == 21132
    assert hashlib.sha256(appended).hexdigest().startswith(APPENDED_SHA256)


# --- non-GRUB registers of the evidence ---------------------------------------------------------


def test_tdx_rtmr1_reproduces_every_recorded_tdx_boot(evidence):
    manifest = _json("inputs-2dc7-tdx.json")
    events = model.tdx_rtmr1_events(manifest, secure_boot=False)
    assert model.replay_events(events, "sha384") == RTMR1_2DC7
    assert evidence["tdx-orig-1"]["registers"]["RTMR1"] == RTMR1_2DC7
    assert evidence["tdx-orig-1-boot2"]["registers"]["RTMR1"] == RTMR1_2DC7
    predicted = [
        [event.event_type, event.digest("sha384").hex().upper()[:32]]
        for event in events
    ]
    dumps = evidence["aug-tdx-dumps"]
    assert sorted(dumps) == sorted(f"boot-{i}" for i in range(1, 9)) + sorted(
        f"capture-{i}" for i in range(1, 5)
    )
    for boot, registers in dumps.items():
        assert registers["RTMR1"] == predicted, boot


def test_tdx_rtmr0_is_the_template_at_the_may_cfv_first_boot_and_reboot(
    evidence, era, appended
):
    manifest = _json("inputs-2dc7-tdx.json")
    default_template, default_events = _template(manifest, era, era["dbx"])
    appended_template, appended_events = _template(manifest, era, appended)
    assert model.evaluate_rtmr0_template(default_template, CFV_MAY) == RTMR0_FIRST_BOOT
    assert evidence["tdx-orig-1"]["registers"]["RTMR0"] == RTMR0_FIRST_BOOT
    reboot = model.evaluate_rtmr0_template(appended_template, CFV_MAY)
    assert reboot.startswith("B429FB03")
    assert evidence["tdx-orig-1-boot2"]["registers"]["RTMR0"] == reboot
    profile = tool.load_profile(PROFILES_ROOT, "tdx-c3-standard-4")
    head = [
        [model.EV_EFI_HANDOFF_TABLES2, profile["td_hob_digest"].upper()[:32]],
        [model.EV_EFI_PLATFORM_FIRMWARE_BLOB2, CFV_MAY.upper()[:32]],
    ]
    for boot, registers in evidence["aug-tdx-dumps"].items():
        events = default_events if boot in FIRST_BOOTS else appended_events
        expected = head + [
            [event.event_type, event.digest("sha384").hex().upper()[:32]]
            for event in events
        ]
        assert registers["RTMR0"] == expected, boot


def _replayed(log: bytes) -> dict:
    return ccel.replay_sha384(ccel.parse_event_log(log))


def test_the_stock_ubuntu_control_reproduces_rtmr0_and_rtmr1(era):
    """The stock image sets its own initial dbx (Canonical's dbxs): the model takes the dbx its own
    log measured; everything else is the stock image's own boot chain and the c3-standard-4 profile.
    """
    manifest = _json("inputs-ubuntu-v20260918.json")
    observed = _replayed(STOCK_LOG.read_bytes())
    assert model.replay_events(
        model.tdx_rtmr1_events(manifest, secure_boot=False), "sha384"
    ) == (observed["RTMR1"])
    assert observed["RTMR1"].startswith("0CE9ED87")
    stock_dbx = tool.era_variables(STOCK_LOG.read_bytes())["dbx"]
    template, _events = _template(manifest, era, stock_dbx)
    assert model.evaluate_rtmr0_template(template, CFV_MAY) == observed["RTMR0"]
    assert observed["RTMR0"].startswith("2ECCDE06")


# The one-data-disk captures: stock VMs of Canonical's image with one blank data disk
# attached at create, each CCEL bound to its TD quote.
PD1_STOCK = {
    "tdx-c3-standard-4-pd1": ("pd1spike-tdx4-b.ccel", "CB551BA68CCAEDDC"),
    "tdx-c3-standard-8-pd1": ("pd1spike-tdx8-a.ccel", "F3BB9DF07CBE277A"),
}


@pytest.mark.parametrize("profile_id", sorted(PD1_STOCK))
def test_the_pd1_stock_controls_reproduce_rtmr0_and_rtmr1(era, profile_id):
    """The model over the pd1 profile reproduces the stock pd1 boots' RTMR0 (BootOrder
    0003,0001,0002,0000, the image's option as Boot0003, the data disk's Boot0002) and their
    RTMR1, which the data disk does not move."""
    log_name, rtmr0_prefix = PD1_STOCK[profile_id]
    log = (STOCK_LOG.parent / log_name).read_bytes()
    manifest = _json("inputs-ubuntu-v20260918.json")
    observed = _replayed(log)
    assert model.replay_events(
        model.tdx_rtmr1_events(manifest, secure_boot=False), "sha384"
    ) == (observed["RTMR1"])
    template, events = _template(
        manifest, era, tool.era_variables(log)["dbx"], profile=profile_id
    )
    assert model.evaluate_rtmr0_template(template, CFV_MAY) == observed["RTMR0"]
    assert observed["RTMR0"].startswith(rtmr0_prefix)
    assert [event.what for event in events if event.what.startswith("Boot")] == [
        "BootOrder",
        "Boot0003",
        "Boot0001",
        "Boot0002",
        "Boot0000",
    ]
    assert model.boot_order("pd1") == bytes.fromhex("0300010002000000")
    assert model.boot_order() == bytes.fromhex("020001000000")


# The ACPI captures: stock boots on hosts that served another ACPI generation, each
# CCEL bound to its TD quote. acpi2's host ran Google's May build; acpi3's hosts (us-central1-c)
# another build, whose configuration volume the CCEL's own CFV event names; acpi4's hosts
# (us-central1-a and -c, 2026-12-11) Google's build 0ab78da0.
ACPI_VARIANT_STOCK = {
    "tdx-c3-standard-4-acpi2-pd1": (
        "pd1spike-tdx4-a-acpi-variant.ccel",
        "5921BA5D4DE6",
    ),
    "tdx-c3-standard-4-acpi3": ("acpivar-tdx4-c.ccel", "335DBFBD4E19E3AC"),
    "tdx-c3-standard-4-acpi3-pd1": ("acpivar-tdx4-c-pd1.ccel", "1B71B5506B48B030"),
    "tdx-c3-standard-8-acpi3": ("acpivar-tdx8-c.ccel", "D90F7CD0DE2D9F71"),
    "tdx-c3-standard-8-acpi3-pd1": ("acpivar-tdx8-c-pd1.ccel", "41A325B685185AAB"),
    "tdx-c3-standard-4-acpi4": ("acpi4-tdx4.ccel", "99ABA8EC1B35ADD0"),
    "tdx-c3-standard-4-acpi4-pd1": ("acpi4-tdx4-pd1.ccel", "B6E5EEA3D00EAD35"),
    "tdx-c3-standard-8-acpi4": ("acpi4-tdx8.ccel", "F3C7C234CCD2B2F1"),
    "tdx-c3-standard-8-acpi4-pd1": ("acpi4-tdx8-pd1.ccel", "012A1EDFBEB65018"),
}


def _ccel_cfv(log: bytes) -> str:
    """The CCEL's own configuration-volume digest: RTMR0's second event, after the TD HOB."""
    events = [
        event
        for event in ccel.parse_event_log(log)
        if event.mr_index == 1 and event.event_type != 3
    ]
    assert events[1].event_type == 0x8000000A
    return events[1].digests[0x000C].hex()


@pytest.mark.parametrize("profile_id", sorted(ACPI_VARIANT_STOCK))
def test_the_acpi_variant_stock_boots_are_their_variant_templates(era, profile_id):
    """The model over each ACPI variant profile reproduces its stock boots' RTMR0 at the CCEL's
    own CFV, and the base profile's template does not (the tables are measured)."""
    log_name, rtmr0_prefix = ACPI_VARIANT_STOCK[profile_id]
    log = (STOCK_LOG.parent / log_name).read_bytes()
    manifest = _json("inputs-ubuntu-v20260918.json")
    observed = _replayed(log)
    assert observed["RTMR0"].startswith(rtmr0_prefix)
    dbx = tool.era_variables(log)["dbx"]
    cfv = _ccel_cfv(log)
    template, _events = _template(manifest, era, dbx, profile=profile_id)
    assert model.evaluate_rtmr0_template(template, cfv) == observed["RTMR0"]
    base_id = tool.load_profile(PROFILES_ROOT, profile_id)["profile_id"].replace(
        "-" + profile_id.split("-")[4], ""
    )
    base, _ = _template(manifest, era, dbx, profile=base_id)
    assert model.evaluate_rtmr0_template(base, cfv) != observed["RTMR0"]
    # the variant moves exactly the three ACPI events
    assert base["before_cfv"] == template["before_cfv"]
    assert [
        i
        for i, (a, b) in enumerate(zip(base["after_cfv"], template["after_cfv"]))
        if a != b
    ] == [6, 7, 8]
    assert (cfv == CFV_MAY) == profile_id.endswith(("acpi2", "acpi2-pd1"))


def test_sev_snp_pcr4_and_pcr7_reproduce_the_quotes_and_logs(evidence, era, appended):
    snp = _json("inputs-2dc7-snp.json")
    derived = _json("inputs-dbg-snp.json")
    quotes = evidence["aug-snp-quotes"]
    sb_off_pcr4 = model.replay_events(
        model.vtpm_pcr4_events(snp, secure_boot=False), "sha256"
    )
    assert sb_off_pcr4.startswith("5B65D2D3")
    assert {quotes[boot]["PCR4"] for boot in quotes} == {sb_off_pcr4}
    assert evidence["gcpred-snp-dbg-sboff"]["registers"]["PCR4"] == model.replay_events(
        model.vtpm_pcr4_events(derived, secure_boot=False), "sha256"
    )
    sb_on_pcr4 = model.replay_events(
        model.vtpm_pcr4_events(derived, secure_boot=True), "sha256"
    )
    assert sb_on_pcr4.startswith("733F504B")
    assert evidence["gcpred-snp-dbg-sbon"]["registers"]["PCR4"] == sb_on_pcr4
    first_boot = model.replay_events(
        model.vtpm_pcr7_events(snp, era, era["dbx"], secure_boot=False), "sha256"
    )
    reboot = model.replay_events(
        model.vtpm_pcr7_events(snp, era, appended, secure_boot=False), "sha256"
    )
    assert first_boot.startswith("E3835278") and reboot.startswith("77818D4B")
    assert quotes["boot-1"]["PCR7"] == first_boot
    assert quotes["boot-2"]["PCR7"] == quotes["boot-3"]["PCR7"] == reboot
    sb_on = model.replay_events(
        model.vtpm_pcr7_events(derived, era, era["dbx"], secure_boot=True), "sha256"
    )
    assert sb_on.startswith("70B97DEA")
    assert evidence["gcpred-snp-dbg-sbon"]["registers"]["PCR7"] == sb_on


def test_gce_pcr0_is_the_firmware_statement_of_every_snp_observation(evidence):
    assert model.gce_pcr0(2, "sev-snp") == GCE_PCR0_SEV_SNP_SVN2
    observed = {quote["PCR0"] for quote in evidence["aug-snp-quotes"].values()}
    observed |= {
        evidence[name]["registers"]["PCR0"]
        for name in ("gcpred-snp-dbg-sboff", "gcpred-snp-dbg-sbon", "gcpred-snp-var-4")
    }
    assert observed == {GCE_PCR0_SEV_SNP_SVN2}
    # the log's PCR0 extending events are exactly the rule's three (EV_NO_ACTION excluded)
    rule = [event.entry("sha256") for event in model.gce_pcr0_events(2, "sev-snp")]
    for name in ("gcpred-snp-dbg-sboff", "gcpred-snp-dbg-sbon", "gcpred-snp-var-4"):
        logged = evidence[name]["events"]["PCR0"]
        assert [[entry["type"], entry["digest"]] for entry in rule] == [
            item[:2] for item in logged
        ]


# --- the GRUB event formulas, digest by digest --------------------------------------------------


def _file_digests(manifest) -> dict:
    """The file reads a manifest predicts, by the name GRUB logs (the image's own paths)."""
    esp = manifest["gpt"]["esp_partition"]["number"]
    boot = manifest["gpt"]["boot_partition"]
    release = manifest["boot"]["kernel_release"]
    files = {
        f"(hd0,gpt{esp})/EFI/ubuntu/grub.cfg": manifest["esp"]["grub_cfg"]["digests"],
        f"(hd0,gpt{boot})/grub/grub.cfg": manifest["boot"]["grub_cfg"]["digests"],
        f"/vmlinuz-{release}": manifest["boot"]["kernel"]["file"],
        f"/initrd.img-{release}": manifest["boot"]["initrd"]["file"],
    }
    for name in model.LST_FILES:
        files[f"(hd0,gpt{boot})/grub/x86_64-efi/{name}.lst"] = manifest["boot"]["lst"][
            name
        ]
    return files


# The stock grub.cfg's mutable or non-static file reads: the GRUB environment block and the
# bli module, absent from a managed GCP image (its static grub.cfg loads no module and reads no env).
NOT_IN_A_MANAGED_IMAGE = ("/grub/grubenv", "/grub/x86_64-efi/bli.mod")


def _check_grub_events(logged, manifest, algorithm):
    files = _file_digests(manifest)
    checked = skipped = 0
    for event_type, digest, text in logged:
        if text.startswith("grub_cmd: "):
            event = model.grub_command(text[len("grub_cmd: ") :])
        elif text.startswith("kernel_cmdline: "):
            event = model.kernel_cmdline(text[len("kernel_cmdline: ") :])
        elif text in files:
            event = model.grub_file(text, files[text])
        elif text.endswith(NOT_IN_A_MANAGED_IMAGE):
            skipped += 1
            continue
        else:
            continue
        assert event.event_type == event_type, text
        assert event.digest(algorithm).hex().upper() == digest, text
        checked += 1
    return checked, skipped


def test_grub_formulas_reproduce_the_tdx_first_boot_rtmr2_events(evidence):
    manifest = _json("inputs-2dc7-tdx.json")
    logged = evidence["tdx-orig-1"]["events"]["RTMR2"]
    mok = model.shim_mok_events(bytes.fromhex(manifest["esp"]["shim"]["vendor_cert"]))
    assert [
        [event.event_type, event.digest("sha384").hex().upper()] for event in mok
    ] == [item[:2] for item in logged[:3]]
    checked, skipped = _check_grub_events(logged[3:], manifest, "sha384")
    assert len(logged) - 3 == checked + skipped
    assert skipped == 3  # [ -s grubenv ] reads it twice, insmod bli reads bli.mod


@pytest.mark.parametrize(
    "log", ["gcpred-snp-dbg-sboff", "gcpred-snp-dbg-sbon", "gcpred-snp-var-4"]
)
def test_grub_and_stub_formulas_reproduce_the_vtpm_pcr8_and_pcr9_events(evidence, log):
    manifest = _json("inputs-dbg-snp.json")
    events = evidence[log]["events"]
    checked, skipped = _check_grub_events(
        events["PCR8"] + events["PCR9"], manifest, "sha256"
    )
    stub = [item for item in events["PCR9"] if item[0] == model.EV_EVENT_TAG]
    assert len(events["PCR8"]) + len(events["PCR9"]) == checked + skipped + len(stub)
    kernel_line = next(
        item[2] for item in events["PCR8"] if item[2].startswith("kernel_cmdline: ")
    )[len("kernel_cmdline: ") :]
    load_options = model.stub_load_options(kernel_line)
    initrd = model.stub_initrd(manifest["boot"]["initrd"]["file"])
    assert [item[0] for item in stub] == [model.EV_EVENT_TAG] * 2
    assert stub[1][1] == initrd.digest("sha256").hex().upper()
    # The recorded images boot stock 24.04's GRUB (Authenticode SHA-256 4caffb53...), whose
    # LoadOptionsSize omits the UTF-16 terminator: the logged LoadOptions is the model's bytes without
    # it. The model predicts a managed GCP image's GRUB 2.14, which counts it, so it never yields this.
    assert load_options.payload[-2:] == b"\0\0"
    assert stub[0][1] == hashlib.sha256(load_options.payload[:-2]).hexdigest().upper()
    assert stub[0][1] != load_options.digest("sha256").hex().upper()
    assert manifest["esp"]["grub"]["authenticode"]["sha256"].startswith("4caffb53")


# --- the Linux EFI stub's LoadOptions on a managed GCP image ------------------------------------

# A recorded SEV-SNP GCP build: the kernel line of its signed prediction (PCR8
# ``kernel_cmdline``, 415 characters), the static template's line for its verity root hash.
RECORDED_SNP_ROOTHASH = "7b55d14d4a6d7794260dc60869e29c49bc6b30b461723173131401cefe6c21c6"
RECORDED_SNP_KERNEL_LINE = (
    "/vmlinuz-7.0.0-30-generic root=/dev/mapper/verity-root"
    " verity.roothash=7b55d14d4a6d7794260dc60869e29c49bc6b30b461723173131401cefe6c21c6"
    " fastboot panic=1 systemd.import_credentials=no systemd.ssh_auto=no ro lockdown=integrity"
    " module.sig_enforce=1 systemd.mask=getty@tty1.service systemd.mask=serial-getty@ttyS0.service"
    " systemd.mask=serial-getty@hvc0.service systemd.mask=emergency.service"
    " systemd.mask=rescue.service"
)
# What its first SEV-SNP capture measured (PCR9 event 9; the capture names its first 64 bits,
# CD0075F152E49979) and what a terminator-less model predicts (PCR9[9]).
RECORDED_SNP_LOAD_OPTIONS_OBSERVED = (
    "CD0075F152E499796E509E5C7CAA56961CEB9814386B3DA88B4DD8B127471F14"
)
RECORDED_SNP_LOAD_OPTIONS_UNTERMINATED = (
    "9F9B121000D790012B26D8671D6C4A586CA998FBC639FFF6A2874ABB4EBFFA5B"
)


def test_the_stub_load_options_of_a_managed_image_carry_the_utf16_terminator():
    assert len(RECORDED_SNP_KERNEL_LINE) == 415
    event = model.stub_load_options(RECORDED_SNP_KERNEL_LINE)
    assert (event.pcr, event.event_type, event.what) == (
        9,
        model.EV_EVENT_TAG,
        "Linux EFI stub: LoadOptions",
    )
    text = "BOOT_IMAGE=" + RECORDED_SNP_KERNEL_LINE
    assert event.payload == text.encode("utf-16-le") + bytes(2)
    assert len(event.payload) == 854
    assert event.digest("sha256").hex().upper() == RECORDED_SNP_LOAD_OPTIONS_OBSERVED
    assert RECORDED_SNP_LOAD_OPTIONS_OBSERVED.startswith("CD0075F152E49979")


def test_the_stub_load_options_never_yield_the_unterminated_digest():
    event = model.stub_load_options(RECORDED_SNP_KERNEL_LINE)
    assert event.digest("sha256").hex().upper() != RECORDED_SNP_LOAD_OPTIONS_UNTERMINATED
    # the refused prediction is exactly the same text without its terminator, not another text
    unterminated = ("BOOT_IMAGE=" + RECORDED_SNP_KERNEL_LINE).encode("utf-16-le")
    assert event.payload[:-2] == unterminated
    refused = hashlib.sha256(unterminated).hexdigest().upper()
    assert refused == RECORDED_SNP_LOAD_OPTIONS_UNTERMINATED
    # one terminator: neither a doubled NUL nor an ASCII form
    for other in (
        unterminated + bytes(4),
        ("BOOT_IMAGE=" + RECORDED_SNP_KERNEL_LINE + "\0").encode("ascii"),
    ):
        assert hashlib.sha256(other).hexdigest().upper() != RECORDED_SNP_LOAD_OPTIONS_OBSERVED


def _recorded_snp_manifest():
    """The committed SEV-SNP manifest carrying that build's static grub.cfg and kernel release."""
    manifest = _json("inputs-2dc7-snp.json")
    release = "7.0.0-30-generic"
    cmdline = model.gcp_static_cmdline(RECORDED_SNP_ROOTHASH, debug_build=False)
    grub_cfg = model.render_static_grub_cfg(release, cmdline)
    manifest["boot"]["kernel_release"] = release
    manifest["boot"]["kernel_cmdline"] = cmdline
    manifest["boot"]["grub_cfg"] = {
        "bytes": grub_cfg.hex(),
        "digests": model.digests_of(grub_cfg),
    }
    return manifest


def test_the_vtpm_prediction_of_the_recorded_kernel_line_is_the_observed_load_options():
    manifest = _recorded_snp_manifest()
    pcr8, pcr9 = model.vtpm_grub_events(manifest)
    (kernel_cmdline,) = [
        event for event in pcr8 if event.what.startswith("kernel_cmdline: ")
    ]
    assert kernel_cmdline.what == "kernel_cmdline: " + RECORDED_SNP_KERNEL_LINE
    stub = [event for event in pcr9 if event.event_type == model.EV_EVENT_TAG]
    assert [event.what for event in stub] == [
        "Linux EFI stub: LoadOptions",
        "Linux EFI stub: Linux initrd",
    ]
    assert stub[0].digest("sha256").hex().upper() == RECORDED_SNP_LOAD_OPTIONS_OBSERVED
    assert pcr9[-2:] == stub


def test_the_tdx_model_carries_no_stub_event_and_is_unchanged_by_the_terminator():
    manifest = _recorded_snp_manifest()
    tdx = model.static_grub_events(manifest, vtpm=False)
    vtpm = model.static_grub_events(manifest, vtpm=True)
    assert all(event.event_type != model.EV_EVENT_TAG for event in tdx)
    assert not any(event.what.startswith("Linux EFI stub") for event in tdx)
    # the vTPM list is the TDX list plus exactly the stub's two events
    assert vtpm[:-2] == tdx
    assert [event.what for event in vtpm[-2:]] == [
        "Linux EFI stub: LoadOptions",
        "Linux EFI stub: Linux initrd",
    ]
    rtmr2 = model.tdx_rtmr2_events(manifest)
    assert rtmr2[3:] == tdx
    assert all(event.event_type != model.EV_EVENT_TAG for event in rtmr2)


# --- the static grub.cfg ------------------------------------------------------------------------------


def _static_manifest(name="inputs-2dc7-tdx.json", *, debug_build=False):
    manifest = _json(name)
    golden = _json("static-golden.json")
    cmdline = model.gcp_static_cmdline(
        "405c92d3903bd2f80624877871eea3144b0b7ac67aadbc8c1ae0c6914dc14cba",
        debug_build=debug_build,
    )
    grub_cfg = model.render_static_grub_cfg(golden["kernel_release"], cmdline)
    manifest["boot"]["grub_cfg"] = {
        "bytes": grub_cfg.hex(),
        "digests": model.digests_of(grub_cfg),
    }
    manifest["boot"]["kernel_cmdline"] = cmdline
    return manifest


def test_the_static_template_emits_the_committed_golden_list():
    golden = _json("static-golden.json")
    manifest = _static_manifest()
    assert manifest["boot"]["kernel_cmdline"] == golden["kernel_cmdline"]
    assert (
        bytes.fromhex(manifest["boot"]["grub_cfg"]["bytes"]).decode()
        == golden["grub_cfg"]
    )
    assert [
        event.entry("sha384") for event in model.tdx_rtmr2_events(manifest)
    ] == golden["RTMR2"]
    pcr8, pcr9 = model.vtpm_grub_events(manifest)
    assert [event.entry("sha256") for event in pcr8] == golden["PCR8"]
    assert [event.entry("sha256") for event in pcr9] == golden["PCR9"]
    # a non-debug static line carries no serial console token; a debug one carries one
    assert "console=" not in golden["kernel_cmdline"]
    assert (
        _static_manifest(debug_build=True)["boot"]["kernel_cmdline"].count(
            "console=ttyS0,115200n8"
        )
        == 1
    )
    assert golden["grub_cfg"].count("menuentry") == 1
    for forbidden in (
        "load_env",
        "save_env",
        "recordfail",
        "grubenv",
        "insmod",
        "submenu",
    ):
        assert forbidden not in golden["grub_cfg"]


def test_a_non_template_grub_cfg_is_refused():
    stock = bytes.fromhex(_json("inputs-2dc7-tdx.json")["boot"]["grub_cfg"]["bytes"])
    with pytest.raises(model.PredictionError, match="static template"):
        model.static_grub_cmdline(stock, "7.0.0-28-generic")
    static = model.render_static_grub_cfg("7.0.0-28-generic", "ro quiet")
    assert model.static_grub_cmdline(static, "7.0.0-28-generic") == "ro quiet"
    for edited in (
        static.replace(b"set timeout=0", b"set timeout=5"),
        static + b"load_env\n",
        static.replace(b"\tinitrd", b"  initrd"),
    ):
        with pytest.raises(model.PredictionError, match="static template"):
            model.static_grub_cmdline(edited, "7.0.0-28-generic")
    with pytest.raises(model.PredictionError, match="verbatim"):
        model.render_static_grub_cfg("7.0.0-28-generic", "ro init='/bin/sh'")


def test_an_unknown_esp_stub_shape_is_refused():
    stub = bytes.fromhex(_json("inputs-2dc7-tdx.json")["esp"]["grub_cfg"]["bytes"])
    assert model.esp_stub_boot_uuid(stub) == "58730f49-a379-4a4c-9b3e-89878d8e74e9"
    with pytest.raises(model.PredictionError, match="three-line"):
        model.esp_stub_boot_uuid(stub + b"insmod bli\n")


def _gpt(entries):
    sectors = bytearray(34 * 512)
    header = bytearray(92)
    header[:8] = b"EFI PART"
    header[72:88] = (
        (2).to_bytes(8, "little")
        + (128).to_bytes(4, "little")
        + (128).to_bytes(4, "little")
    )
    sectors[512 : 512 + 92] = header
    for number, type_guid in entries:
        entry = bytearray(128)
        entry[:16] = type_guid.bytes_le
        entry[16:32] = bytes([number]) * 16
        entry[32:48] = (2048 * number).to_bytes(8, "little") + (
            2048 * number + 2047
        ).to_bytes(8, "little")
        offset = 2 * 512 + (number - 1) * 128
        sectors[offset : offset + 128] = entry
    return bytes(sectors)


def _tree(tmp_path, *, grub_cfg, extra_kernel=False):
    esp = tmp_path / "esp" / "EFI" / "ubuntu"
    esp.mkdir(parents=True)
    for name in ("shimx64.efi", "grubx64.efi", "BOOTX64.CSV"):
        (esp / name).write_bytes(b"placeholder")
    (esp / "grub.cfg").write_bytes(
        bytes.fromhex(_json("inputs-2dc7-tdx.json")["esp"]["grub_cfg"]["bytes"])
    )
    boot = tmp_path / "boot"
    (boot / "grub" / "x86_64-efi").mkdir(parents=True)
    (boot / "grub" / "grub.cfg").write_bytes(grub_cfg)
    for name in model.LST_FILES:
        (boot / "grub" / "x86_64-efi" / f"{name}.lst").write_bytes(name.encode())
    (boot / "vmlinuz-7.0.0-30-generic").write_bytes(b"kernel")
    (boot / "initrd.img-7.0.0-30-generic").write_bytes(b"initrd")
    if extra_kernel:
        (boot / "vmlinuz-7.0.0-28-generic").write_bytes(b"old kernel")
    return tmp_path / "esp", boot


def test_inputs_refuse_a_second_kernel_a_grubenv_and_a_non_template_grub_cfg(tmp_path):
    sectors = _gpt([(15, model.EFI_SYSTEM_PARTITION), (16, model.XBOOTLDR_PARTITION)])
    static = model.render_static_grub_cfg(
        "7.0.0-30-generic", model.gcp_static_cmdline("ab" * 32, debug_build=False)
    )
    arguments = {
        "sectors": sectors,
        "dbx_update": DBX_UPDATE.read_bytes(),
        "kernel_release": "7.0.0-30-generic",
    }
    esp, boot = _tree(tmp_path / "second", grub_cfg=static, extra_kernel=True)
    with pytest.raises(
        model.PredictionError, match="exactly the 7.0.0-30-generic kernel/initrd pair"
    ):
        predictor.build_inputs(esp=esp, boot=boot, **arguments)
    esp, boot = _tree(tmp_path / "env", grub_cfg=static)
    (boot / "grub" / "grubenv").write_bytes(b"# GRUB Environment Block\n")
    with pytest.raises(model.PredictionError, match="grubenv"):
        predictor.build_inputs(esp=esp, boot=boot, **arguments)
    esp, boot = _tree(tmp_path / "stock", grub_cfg=static + b"load_env\n")
    with pytest.raises(model.PredictionError, match="static template"):
        predictor.build_inputs(esp=esp, boot=boot, **arguments)
    single = _gpt([(15, model.EFI_SYSTEM_PARTITION)])
    with pytest.raises(model.PredictionError, match="XBOOTLDR"):
        predictor.build_inputs(esp=esp, boot=boot, **{**arguments, "sectors": single})


def test_inputs_refuse_a_dbx_update_that_is_not_an_authenticated_variable(
    tmp_path, era, capsys
):
    """PCR7 and RTMR0 depend on the root's update (its payload is the dbx every boot measures), so
    ``inputs`` records it only as a well-formed authenticated variable and otherwise writes no
    manifest."""
    sectors = _gpt([(15, model.EFI_SYSTEM_PARTITION), (16, model.XBOOTLDR_PARTITION)])
    static = model.render_static_grub_cfg(
        "7.0.0-30-generic", model.gcp_static_cmdline("ab" * 32, debug_build=False)
    )
    esp, boot = _tree(tmp_path / "tree", grub_cfg=static)
    prefix = tmp_path / "lba0-33.bin"
    prefix.write_bytes(sectors)
    authenticated = DBX_UPDATE.read_bytes()
    updates = {
        "raw-signature-list": era["dbx"],
        "bare-payload": authenticated[16 + 3318 :],
        "no-time": authenticated[16:],
        "time-zone": authenticated[:12] + b"\x01" + authenticated[13:],
        "certificate-long": authenticated[:16]
        + (3318 + 28).to_bytes(4, "little")
        + authenticated[20:],
        "truncated": authenticated[: len(authenticated) // 2],
        "empty": b"",
        # An impossible EFI_TIME, and a CertData that is
        # an empty SEQUENCE or one holding a truncated element (the real payload follows).
        "time-month-255": authenticated[:2] + b"\xff" + authenticated[3:],
        "certificate-empty-sequence": authenticated[:16]
        + (24 + 2).to_bytes(4, "little")
        + authenticated[20:40]
        + b"\x30\x00"
        + authenticated[16 + 3318 :],
        "certificate-truncated-der": authenticated[:16]
        + (24 + 3).to_bytes(4, "little")
        + authenticated[20:40]
        + b"\x30\x01\xff"
        + authenticated[16 + 3318 :],
    }
    for name, update in updates.items():
        with pytest.raises(model.PredictionError, match="^dbx update"):
            predictor.build_inputs(
                sectors=sectors,
                esp=esp,
                boot=boot,
                dbx_update=update,
                kernel_release="7.0.0-30-generic",
            )
        path = tmp_path / f"{name}.bin"
        path.write_bytes(update)
        out = tmp_path / f"{name}.inputs.json"
        capsys.readouterr()
        assert (
            predictor.main(
                [
                    "inputs",
                    "--disk",
                    str(prefix),
                    "--esp",
                    str(esp),
                    "--boot",
                    str(boot),
                    "--dbx-update",
                    str(path),
                    "--kernel-release",
                    "7.0.0-30-generic",
                    "--out",
                    str(out),
                ]
            )
            == 1
        ), name
        assert "gcp-predict-measurements: dbx update" in capsys.readouterr().err, name
        assert not out.exists(), name


def _inputs_cli(tmp_path, name: str, update: bytes) -> tuple[int, Path]:
    """``inputs`` on a static tree with ``update`` as the dbx update: (exit code, the manifest)."""
    sectors = _gpt([(15, model.EFI_SYSTEM_PARTITION), (16, model.XBOOTLDR_PARTITION)])
    static = model.render_static_grub_cfg(
        "7.0.0-30-generic", model.gcp_static_cmdline("ab" * 32, debug_build=False)
    )
    esp, boot = _tree(tmp_path / f"tree-{name}", grub_cfg=static)
    prefix = tmp_path / f"{name}.lba0-33.bin"
    prefix.write_bytes(sectors)
    path = tmp_path / f"{name}.bin"
    path.write_bytes(update)
    out = tmp_path / f"{name}.inputs.json"
    code = predictor.main(
        [
            "inputs",
            "--disk",
            str(prefix),
            "--esp",
            str(esp),
            "--boot",
            str(boot),
            "--dbx-update",
            str(path),
            "--kernel-release",
            "7.0.0-30-generic",
            "--out",
            str(out),
        ]
    )
    return code, out


@pytest.mark.parametrize("name", dbx_kit.CERTDATA_MUTANTS)
def test_inputs_refuse_a_certdata_outside_the_bound(tmp_path, capsys, name):
    """``inputs`` refuses each mutant of Canonical's CertData outside the strict DER bound (byte
    mutants, a SignedData without certificates, one per profile rule) and writes no manifest; the
    real payload follows.
    """
    update = dbx_kit.mutant_update(name)
    capsys.readouterr()
    code, out = _inputs_cli(tmp_path, name, update)
    error = capsys.readouterr().err
    assert code == 1, name
    assert "gcp-predict-measurements: dbx update: its " in error, error
    assert re.search(dbx_kit.CERTDATA_REFUSALS[name], error), error
    assert not out.exists(), name


def test_inputs_accept_the_signed_data_bare_or_in_its_content_info(
    tmp_path, capsys, monkeypatch
):
    """The honest update and its ContentInfo-wrapped form pass ``inputs``, each named by its own
    sha256. The synthetic tree's PE files are stand-ins, so their PE digests are stubbed: only
    the dbx check is real here."""
    monkeypatch.setattr(
        model, "authenticode_hash", lambda data, name: bytes(model.ALGORITHMS[name])
    )
    monkeypatch.setattr(model, "shim_vendor_cert", lambda data: b"vendor")
    monkeypatch.setattr(model, "shim_sbat_levels", lambda data: {})
    monkeypatch.setattr(predictor, "authenticode_signer_issuer", lambda data: b"issuer")
    for name, update in (
        ("bare", DBX_UPDATE.read_bytes()),
        ("wrapped", dbx_kit.content_info_wrapped()),
    ):
        code, out = _inputs_cli(tmp_path, name, update)
        assert code == 0, capsys.readouterr().err
        manifest = json.loads(out.read_text())
        assert manifest["dbx_update_sha256"] == hashlib.sha256(update).hexdigest()


def test_the_inputs_cli_reads_only_the_gpt_prefix_of_a_full_size_disk(
    tmp_path, monkeypatch, capsys
):
    """``inputs --disk`` takes the sealed raw disk itself (here a 4 GiB sparse file, far past the
    per-input size bound) and reads only LBA 0-33; a disk shorter than its GPT is refused before the
    manifest is built."""
    prefix = _gpt([(15, model.EFI_SYSTEM_PARTITION), (16, model.XBOOTLDR_PARTITION)])
    assert len(prefix) == predictor.GPT_PREFIX_BYTES == 34 * 512
    seen = []

    def build_inputs(**kwargs):
        seen.append(kwargs["sectors"])
        return {"schema": "probe"}

    monkeypatch.setattr(predictor, "build_inputs", build_inputs)
    extracted = tmp_path / "lba0-33.bin"
    extracted.write_bytes(prefix)
    disk = tmp_path / "disk.raw"
    with disk.open("wb") as handle:
        handle.write(prefix + b"\xa5" * 512)
        handle.truncate(4 * 1024 * 1024 * 1024)
    assert disk.stat().st_size > predictor.MAX_INPUT_FILE_BYTES

    def run(path):
        return predictor.main(
            [
                "inputs",
                "--disk",
                str(path),
                "--esp",
                str(tmp_path),
                "--boot",
                str(tmp_path),
                "--dbx-update",
                str(DBX_UPDATE),
                "--kernel-release",
                "7.0.0-30-generic",
                "--out",
                str(tmp_path / "inputs.json"),
            ]
        )

    assert run(extracted) == 0
    assert run(disk) == 0
    assert seen == [prefix, prefix]
    capsys.readouterr()
    short = tmp_path / "short.raw"
    short.write_bytes(prefix[: 20 * 512])
    assert run(short) == 1
    assert "shorter than its GPT (LBA 0-33)" in capsys.readouterr().err
    assert run(tmp_path / "absent.raw") == 1
    assert "the sealed disk is missing or unreadable" in capsys.readouterr().err
    assert len(seen) == 2


def test_a_dbx_update_that_is_not_an_authenticated_variable_is_refused(era):
    update = DBX_UPDATE.read_bytes()
    with pytest.raises(
        model.PredictionError, match="not an authenticated EFI variable"
    ):
        model.dbx_after_update(era["dbx"], update[16 + 8 :])
    corrupted = bytearray(update)
    corrupted[22] ^= 0xFF  # wCertificateType
    with pytest.raises(
        model.PredictionError, match="not an authenticated EFI variable"
    ):
        model.dbx_after_update(era["dbx"], bytes(corrupted))


# --- the prediction document: posture, qualification, rows -----------------------------------------


def _index_bytes() -> bytes:
    """A canonical firmware index of one synthetic build: the May build's CFV, and the first eight
    hex digits, zero-padded, of the May build's UEFI, endorsement and TDX MRTD digests and of
    another Google build's SEV-SNP measurements."""
    document = {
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
    return predictor.canonical_bytes(document)


def _sidecar(dev_identity: bool) -> bytes:
    return json.dumps(
        {
            "schema": "chutes.cpu-build-identity",
            "version": 1,
            "dev_identity": dev_identity,
        }
    ).encode()


def _predict(tee_type, *, posture, rows, root=PROFILES_ROOT, manifest=None):
    return predictor.predict(
        inputs=manifest
        or _static_manifest(
            "inputs-2dc7-tdx.json" if tee_type == "tdx" else "inputs-2dc7-snp.json"
        ),
        tee_type=tee_type,
        secure_boot=tee_type == "sev-snp",
        dbx_update=DBX_UPDATE.read_bytes(),
        index_bytes=_index_bytes(),
        reference_uefi=None,
        posture=posture,
        era=ERA,
        rows=rows,
        rtmr3="f26edc6b" + "0" * 88 if tee_type == "tdx" else None,
        profiles_root=root,
    )


DEVELOPMENT = predictor.development_posture(_sidecar(True), False)
PRODUCTION = predictor.development_posture(_sidecar(False), False)


def test_posture_follows_the_sidecar_and_debug_build():
    assert DEVELOPMENT["posture"] == "development"
    assert PRODUCTION["posture"] == "production"
    assert (
        predictor.development_posture(_sidecar(False), True)["posture"] == "development"
    )
    with pytest.raises(model.PredictionError, match="dev_identity"):
        predictor.development_posture(
            b'{"schema": "chutes.cpu-build-identity", "version": 1}', False
        )


def _raw_log_only_era(tmp_path):
    """A profiles root whose era record holds only its raw-log observations: provisional."""
    root = tmp_path / "profiles"
    shutil.copytree(PROFILES_ROOT, root)
    path = root / "qualifications" / f"{ERA}.stock.json"
    record = json.loads(path.read_text())
    record["observations"] = [
        item for item in record["observations"] if item["kind"] == "study-raw-log"
    ]
    path.write_text(tool.render(record))
    assert tool.qualification(root, ERA)["status"] == "provisional"
    return root


def test_production_posture_refuses_a_provisional_profile_or_era(tmp_path):
    # With the stock captures, the committed era and c3-standard-4/8 are
    # stock-qualified: the provisional era is the raw-log-only record, the provisional profile
    # the committed c3-standard-22 (a raw log only).
    root = _raw_log_only_era(tmp_path)
    with pytest.raises(
        model.PredictionError, match="production posture refuses gce-2026-10"
    ):
        _predict("sev-snp", posture=PRODUCTION, rows=[(2, "n2d-standard-2")], root=root)
    with pytest.raises(model.PredictionError, match="production posture refuses"):
        _predict("tdx", posture=PRODUCTION, rows=[(4, "c3-standard-4")], root=root)
    with pytest.raises(
        model.PredictionError, match="production posture refuses tdx-c3-standard-22"
    ):
        _predict("tdx", posture=PRODUCTION, rows=[(22, "c3-standard-22")])
    # the stock-qualified subjects themselves are what a production posture admits
    assert _predict("sev-snp", posture=PRODUCTION, rows=[(2, "n2d-standard-2")])[
        "qualification"
    ] == {"era": "stock-qualified"}


def test_development_posture_records_provisional_and_the_tdx_rows():
    prediction = _predict(
        "tdx", posture=DEVELOPMENT, rows=[(4, "c3-standard-4"), (8, "c3-standard-8")]
    )
    assert prediction["schema"] == model.PREDICTION_SCHEMA
    # each subject's derived status, recorded as the profile tool derives it, the ACPI host
    # variants included (acpi3: two zones, stock-qualified; acpi4: c3-standard-4 two zones,
    # c3-standard-8 one zone, provisional)
    assert prediction["qualification"] == {
        "era": "stock-qualified",
        "profiles": {
            "tdx-c3-standard-4": "stock-qualified",
            "tdx-c3-standard-4-acpi3": "stock-qualified",
            "tdx-c3-standard-4-acpi4": "stock-qualified",
            "tdx-c3-standard-8": "stock-qualified",
            "tdx-c3-standard-8-acpi3": "stock-qualified",
            "tdx-c3-standard-8-acpi4": "provisional",
        },
    }
    assert prediction["qualification"]["era"] == (
        tool.qualification(PROFILES_ROOT, ERA)["status"]
    )
    for profile_id, status in prediction["qualification"]["profiles"].items():
        assert status == tool.qualification(PROFILES_ROOT, profile_id)["status"]
    # a development posture admits a provisional profile and records it (c3-standard-22)
    assert _predict("tdx", posture=DEVELOPMENT, rows=[(22, "c3-standard-22")])[
        "qualification"
    ] == {"era": "stock-qualified", "profiles": {"tdx-c3-standard-22": "provisional"}}
    assert [row["machine_type"] for row in prediction["rows"]] == [
        "c3-standard-4",
        "c3-standard-8",
    ]
    for row in prediction["rows"]:
        assert row["rtmr0_reference"] == model.evaluate_rtmr0_template(
            row["rtmr0_template"], CFV_MAY
        )
        assert row["rtmr0_template"]["profile_id"] == f"tdx-{row['machine_type']}"
        assert 1 <= len(row["rtmr0_template"]["after_cfv"]) <= 32
    four, eight = prediction["rows"]
    assert four["rtmr0_template"]["before_cfv"] != eight["rtmr0_template"]["before_cfv"]
    assert four["rtmr1"] == eight["rtmr1"] and four["rtmr2"] == eight["rtmr2"]
    assert set(prediction["events"]) == {"RTMR1", "RTMR2"}
    assert prediction["reference_build"]["cfv_sha384"] == CFV_MAY
    assert (
        prediction["inputs"]["firmware_index_sha256"]
        == hashlib.sha256(_index_bytes()).hexdigest()
    )
    # Every boot measures the payload of the image's dbx initial state, the root's signed update;
    # the prediction names both, under their own names, and no other dbx (no era default, no
    # separately supplied dbx file).
    assert prediction["inputs"]["dbx_update_sha256"] == UPDATE_SHA256
    assert prediction["inputs"]["dbx_payload_sha256"] == PAYLOAD_SHA256
    assert "era_dbx_sha256" not in prediction["inputs"]
    assert "dbx_seed_sha256" not in prediction["inputs"]


def test_each_row_carries_its_acpi_variants_templates_beside_its_own(tmp_path):
    """A development build predicts one RTMR0 template per committed ACPI variant of the row's
    machine type and topology; a production build keeps the stock-qualified ones (acpi3, and
    c3-standard-4's acpi4) and leaves out the provisional ones (acpi2-pd1, c3-standard-8's acpi4)."""
    rows = [(4, "c3-standard-4"), (8, "c3-standard-8"), (4, "c3-standard-4", "pd1")]
    development = _predict("tdx", posture=DEVELOPMENT, rows=rows)
    variants = {
        (row["vcpus"], row.get("topology")): [
            item["rtmr0_template"]["profile_id"] for item in row["rtmr0_alternatives"]
        ]
        for row in development["rows"]
    }
    assert variants == {
        (4, None): ["tdx-c3-standard-4-acpi3", "tdx-c3-standard-4-acpi4"],
        (8, None): ["tdx-c3-standard-8-acpi3", "tdx-c3-standard-8-acpi4"],
        (4, "pd1"): [
            "tdx-c3-standard-4-acpi2-pd1",
            "tdx-c3-standard-4-acpi3-pd1",
            "tdx-c3-standard-4-acpi4-pd1",
        ],
    }
    provisional = {"tdx-c3-standard-4-acpi2-pd1", "tdx-c3-standard-8-acpi4"}
    for row in development["rows"]:
        for item in row["rtmr0_alternatives"]:
            variant = tool.load_profile(
                PROFILES_ROOT, item["rtmr0_template"]["profile_id"]
            )
            assert (
                item["rtmr0_template"]
                == _template(
                    _static_manifest(),
                    tool.era_values(tool.load_era(PROFILES_ROOT, ERA)),
                    model.authenticated_update_payload(DBX_UPDATE.read_bytes()),
                    profile=variant["profile_id"],
                )[0]
            )
            assert item["rtmr0_reference"] == model.evaluate_rtmr0_template(
                item["rtmr0_template"], CFV_MAY
            )
            assert item["rtmr0_reference"] != row["rtmr0_reference"]
            assert development["inputs"]["profiles"][variant["profile_id"]] == (
                tool.document_sha256(variant)
            )
            # acpi3 and c3-standard-4's acpi4 two zones (stock-qualified), acpi2-pd1 and
            # c3-standard-8's acpi4 one zone (provisional)
            assert development["qualification"]["profiles"][variant["profile_id"]] == (
                "provisional"
                if variant["profile_id"] in provisional
                else "stock-qualified"
            )
    production = _predict("tdx", posture=PRODUCTION, rows=rows)
    assert {
        (row["vcpus"], row.get("topology")): [
            item["rtmr0_template"]["profile_id"] for item in row["rtmr0_alternatives"]
        ]
        for row in production["rows"]
    } == {
        (4, None): ["tdx-c3-standard-4-acpi3", "tdx-c3-standard-4-acpi4"],
        (8, None): ["tdx-c3-standard-8-acpi3"],
        (4, "pd1"): ["tdx-c3-standard-4-acpi3-pd1", "tdx-c3-standard-4-acpi4-pd1"],
    }
    assert set(production["inputs"]["profiles"]) == {
        "tdx-c3-standard-4",
        "tdx-c3-standard-8",
        "tdx-c3-standard-4-pd1",
        "tdx-c3-standard-4-acpi3",
        "tdx-c3-standard-8-acpi3",
        "tdx-c3-standard-4-acpi3-pd1",
        "tdx-c3-standard-4-acpi4",
        "tdx-c3-standard-4-acpi4-pd1",
    }
    assert set(production["qualification"]["profiles"].values()) == {"stock-qualified"}
    # the production rows are the development rows without their provisional alternatives
    assert [
        {
            **row,
            "rtmr0_alternatives": [
                item
                for item in row["rtmr0_alternatives"]
                if item["rtmr0_template"]["profile_id"] not in provisional
            ],
        }
        for row in development["rows"]
    ] == production["rows"]
    # with every variant provisional (the acpi3 and acpi4 records without their us-central1-a
    # boots: one zone), a production row carries no alternatives and is the development row
    # without them
    root = tmp_path / "profiles"
    shutil.copytree(PROFILES_ROOT, root)
    for path in [
        *(root / "qualifications").glob("tdx-*-acpi3*.stock.json"),
        *(root / "qualifications").glob("tdx-*-acpi4*.stock.json"),
    ]:
        record = json.loads(path.read_text())
        record["observations"] = [
            item for item in record["observations"] if item["zone"] == "us-central1-c"
        ]
        path.write_text(tool.render(record))
    one_zone = _predict("tdx", posture=PRODUCTION, rows=rows, root=root)
    assert all("rtmr0_alternatives" not in row for row in one_zone["rows"])
    assert set(one_zone["inputs"]["profiles"]) == {
        "tdx-c3-standard-4",
        "tdx-c3-standard-8",
        "tdx-c3-standard-4-pd1",
    }
    assert [
        {k: v for k, v in row.items() if k != "rtmr0_alternatives"}
        for row in development["rows"]
    ] == one_zone["rows"]
    # a shape without variants carries none (c3-standard-22)
    assert (
        "rtmr0_alternatives"
        not in _predict("tdx", posture=DEVELOPMENT, rows=[(22, "c3-standard-22")])[
            "rows"
        ][0]
    )


def test_a_variant_beyond_its_acpi_tables_is_refused(tmp_path):
    root = tmp_path / "profiles"
    shutil.copytree(PROFILES_ROOT, root)
    path = root / "profiles" / "tdx-c3-standard-4-acpi3.json"
    profile = json.loads(path.read_text())
    path.write_text(tool.render({**profile, "td_hob_digest": "0" * 96}))
    with pytest.raises(tool.ProfileError, match="beyond its ACPI tables"):
        _predict("tdx", posture=DEVELOPMENT, rows=[(4, "c3-standard-4")], root=root)


def test_pd1_rows_are_keyed_by_vcpus_and_topology_over_their_own_profiles():
    """A pd1 row is predicted over tdx-<machine>-pd1 and carries its topology; the
    boot-disk-only rows come first and are exactly the rows a prediction without pd1 rows has.
    """
    one_disk_rows = [(4, "c3-standard-4"), (8, "c3-standard-8")]
    pd1_rows = [(8, "c3-standard-8", "pd1"), (4, "c3-standard-4", "pd1")]
    both = _predict("tdx", posture=PRODUCTION, rows=pd1_rows + one_disk_rows)
    alone = _predict("tdx", posture=PRODUCTION, rows=one_disk_rows)
    assert [(row["vcpus"], row.get("topology")) for row in both["rows"]] == [
        (4, None),
        (8, None),
        (4, "pd1"),
        (8, "pd1"),
    ]
    assert both["rows"][:2] == alone["rows"]
    assert both["events"] == alone["events"]
    # the pd1 profiles and their stock-qualified ACPI variants (acpi2-pd1 and c3-standard-8's
    # acpi4-pd1, provisional, are left out)
    assert both["inputs"]["profiles"] == {
        **alone["inputs"]["profiles"],
        **{
            profile_id: tool.document_sha256(
                tool.load_profile(PROFILES_ROOT, profile_id)
            )
            for profile_id in (
                "tdx-c3-standard-4-pd1",
                "tdx-c3-standard-8-pd1",
                "tdx-c3-standard-4-acpi3-pd1",
                "tdx-c3-standard-8-acpi3-pd1",
                "tdx-c3-standard-4-acpi4-pd1",
            )
        },
    }
    # the pd1 profiles are stock-qualified, so a production posture admits them
    assert set(both["qualification"]["profiles"].values()) == {"stock-qualified"}
    for one, pd1 in zip(both["rows"][:2], both["rows"][2:]):
        assert pd1["topology"] == "pd1" and "topology" not in one
        assert (
            pd1["rtmr0_template"]["profile_id"]
            == one["rtmr0_template"]["profile_id"] + "-pd1"
        )
        assert {
            key: pd1[key] for key in ("machine_type", "rtmr1", "rtmr2", "rtmr3")
        } == {key: one[key] for key in ("machine_type", "rtmr1", "rtmr2", "rtmr3")}
        assert (
            pd1["rtmr0_template"]["before_cfv"] == one["rtmr0_template"]["before_cfv"]
        )
        # after the CFV: the Secure Boot variables, separator and ACPI equal (0-8), BootOrder
        # differs (9), the image's option and Boot0001 equal (10-11), the data disk's Boot0002
        # inserted (12), then Boot0000 and the authorities equal again
        mine, theirs = (
            pd1["rtmr0_template"]["after_cfv"],
            one["rtmr0_template"]["after_cfv"],
        )
        assert len(mine) == len(theirs) + 1
        assert mine[:9] == theirs[:9] and mine[10:12] == theirs[10:12]
        assert mine[9] != theirs[9]
        assert mine[13:] == theirs[12:]
        profile = tool.load_profile(PROFILES_ROOT, pd1["rtmr0_template"]["profile_id"])
        assert (
            mine[12]
            == hashlib.sha384(bytes.fromhex(profile["boot0002"])).hexdigest().upper()
        )
        assert pd1["rtmr0_reference"] != one["rtmr0_reference"]


def test_a_topology_row_is_named_once_tdx_only_and_known():
    with pytest.raises(model.PredictionError, match="named exactly once"):
        _predict(
            "tdx",
            posture=DEVELOPMENT,
            rows=[(4, "c3-standard-4", "pd1"), (4, "c3-standard-4", "pd1")],
        )
    with pytest.raises(model.PredictionError, match="unknown disk topology"):
        _predict("tdx", posture=DEVELOPMENT, rows=[(4, "c3-standard-4", "pd3")])
    with pytest.raises(model.PredictionError, match="TDX-only"):
        _predict("sev-snp", posture=DEVELOPMENT, rows=[(2, "n2d-standard-2", "pd1")])
    # no pd1 profile exists for c3-standard-22
    with pytest.raises(ValueError, match="tdx-c3-standard-22-pd1"):
        _predict("tdx", posture=DEVELOPMENT, rows=[(22, "c3-standard-22", "pd1")])
    assert predictor._row("4=c3-standard-4:pd1") == (4, "c3-standard-4", "pd1")
    assert predictor._row("4=c3-standard-4") == (4, "c3-standard-4", None)
    assert predictor._row("2") == (2, None, None)
    assert predictor._row("4=c3-standard-4:pd2") == (4, "c3-standard-4", "pd2")
    for bad in ("4=c3-standard-4:pd3", "4:pd1", "4=c3-standard-4:"):
        with pytest.raises(argparse.ArgumentTypeError):
            predictor._row(bad)


def test_sev_snp_rows_carry_the_pcr0_rule_never_a_pinned_pcr0():
    prediction = _predict(
        "sev-snp", posture=DEVELOPMENT, rows=[(2, "n2d-standard-2"), (4, None)]
    )
    for row in prediction["rows"]:
        assert set(row["vtpm_pcrs"]) == {"4", "7", "8", "9"}
        assert row["pcr0"] == {
            "rule": "gce-pcr0-v1",
            "technology": "sev-snp",
            "reference_svn": 2,
            "reference_value": GCE_PCR0_SEV_SNP_SVN2,
        }
    assert set(prediction["events"]) == {"PCR0", "PCR4", "PCR7", "PCR8", "PCR9"}
    assert all(
        item["type"] != model.EV_NO_ACTION
        for items in prediction["events"].values()
        for item in items
    )
    assert len(prediction["events"]["PCR0"]) == 3
    # the era's derived status (stock-qualified by the stock captures)
    assert prediction["qualification"] == {"era": "stock-qualified"}
    with pytest.raises(model.PredictionError, match="SVSM selector"):
        _predict("sev-snp", posture=DEVELOPMENT, rows=[(1, None)])


def test_an_image_confirmation_leaves_the_prediction_byte_identical(tmp_path):
    root = tmp_path / "profiles"
    shutil.copytree(PROFILES_ROOT, root)
    # The committed root holds the image confirmations of this profile, so
    # the prediction is taken with that record, without any record and with another record.
    image_record = root / "qualifications" / "tdx-c3-standard-4.image.json"
    committed = predictor.canonical_bytes(
        _predict("tdx", posture=DEVELOPMENT, rows=[(4, "c3-standard-4")], root=root)
    )
    image_record.unlink()
    before = predictor.canonical_bytes(
        _predict("tdx", posture=DEVELOPMENT, rows=[(4, "c3-standard-4")], root=root)
    )
    profile = tool.load_profile(root, "tdx-c3-standard-4")
    image_record.write_text(
        tool.render(
            {
                "schema": tool.IMAGE_SCHEMA,
                "subject": "tdx-c3-standard-4",
                "subject_sha256": tool.document_sha256(profile),
                "confirmations": [
                    {
                        "image": "cpu-gcp-tdx-1.14.0",
                        "provenance_sha256": "1" * 64,
                        "capture_sha256": "2" * 64,
                        "zone": "us-central1-a",
                        "date": "2026-10-05",
                    }
                ],
            }
        )
    )
    after = predictor.canonical_bytes(
        _predict("tdx", posture=DEVELOPMENT, rows=[(4, "c3-standard-4")], root=root)
    )
    assert after == before == committed


def test_the_cli_predicts_from_the_roots_signed_dbx_update(tmp_path, era, capsys):
    """``predict --dbx-update`` reads the sealed root's signed update (the image's dbx initial
    state) and predicts from its payload; an update the inputs manifest does not name is refused,
    and the CLI has no ``seed`` subcommand or ``--dbx-seed`` option.
    """
    with pytest.raises(SystemExit) as refused:
        predictor.main(["seed", "--era", ERA, "--out", str(tmp_path / "x.gce-dbx.bin")])
    assert refused.value.code == 2
    assert not (tmp_path / "x.gce-dbx.bin").exists()
    capsys.readouterr()
    inputs_path = tmp_path / "inputs.json"
    inputs_path.write_bytes(predictor.canonical_bytes(_static_manifest()))
    index_path = tmp_path / "index.json"
    index_path.write_bytes(_index_bytes())
    sidecar = tmp_path / "image.build-identity.json"
    sidecar.write_bytes(_sidecar(True))
    rtmr3 = tmp_path / "image.rtmr3"
    rtmr3.write_text("F26EDC6B" + "0" * 88 + "\n")
    out = tmp_path / "image.gcp-prediction.json"
    arguments = [
        "predict",
        "--inputs",
        str(inputs_path),
        "--tee-type",
        "tdx",
        "--firmware-index",
        str(index_path),
        "--build-identity",
        str(sidecar),
        "--debug-build",
        "false",
        "--era",
        ERA,
        "--row",
        "4=c3-standard-4",
        "--rtmr3",
        str(rtmr3),
        "--out",
        str(out),
    ]
    # --dbx-update is required (exit 2 without it); --dbx-seed is an unknown option (exit 2).
    with pytest.raises(SystemExit) as refused:
        predictor.main(arguments)
    assert refused.value.code == 2
    with pytest.raises(SystemExit) as refused:
        predictor.main(
            arguments
            + ["--dbx-update", str(DBX_UPDATE), "--dbx-seed", str(tmp_path / "x")]
        )
    assert refused.value.code == 2
    assert not out.exists()
    capsys.readouterr()
    assert predictor.main(arguments + ["--dbx-update", str(DBX_UPDATE)]) == 0
    written = out.read_bytes()
    document = json.loads(written)
    assert predictor.canonical_bytes(document) == written
    assert document["secure_boot"] is False  # the TDX class posture by default
    assert document["rows"][0]["rtmr3"] == "F26EDC6B" + "0" * 88
    assert document["inputs"]["dbx_update_sha256"] == UPDATE_SHA256
    assert document["inputs"]["dbx_payload_sha256"] == PAYLOAD_SHA256
    assert "era_dbx_sha256" not in document["inputs"]
    assert (
        f"prediction_sha256 {hashlib.sha256(written).hexdigest()}"
        in capsys.readouterr().err
    )
    # An update the inputs manifest does not name (the era's default dbx, a bare signature list,
    # or the payload alone) is refused and writes nothing.
    assert hashlib.sha256(era["dbx"]).hexdigest() == ERA_DBX_SHA256
    payload = model.authenticated_update_payload(DBX_UPDATE.read_bytes())
    assert hashlib.sha256(payload).hexdigest() == PAYLOAD_SHA256
    out.unlink()
    for name, other in (("era-default.bin", era["dbx"]), ("payload.bin", payload)):
        path = tmp_path / name
        path.write_bytes(other)
        assert predictor.main(arguments + ["--dbx-update", str(path)]) == 1
        assert "is not the sealed root's" in capsys.readouterr().err
        assert not out.exists()
    # a firmware index that is not in canonical form is refused
    index_path.write_bytes(_index_bytes() + b"\n")
    assert predictor.main(arguments + ["--dbx-update", str(DBX_UPDATE)]) == 1


def test_the_disk_topology_rule_is_one_boot_option_per_data_disk():
    """Data volumes: pdN puts the data disks' options Boot0002..Boot(N+1) after
    Boot0001 and the image's option at Boot(N+2), first in BootOrder; N=1 gives the pd1 layout.
    """
    assert model.TOPOLOGIES == ("pd1", "pd2")
    assert model.boot_order() == bytes.fromhex("020001000000")
    assert model.boot_order("pd1") == bytes.fromhex("0300010002000000")
    assert model.boot_order("pd2") == bytes.fromhex("04000100020003000000")
    assert [model.image_option(t) for t in (None, "pd1", "pd2")] == [
        "Boot0002",
        "Boot0003",
        "Boot0004",
    ]
    assert model.data_options(None) == []
    assert model.data_options("pd1") == ["Boot0002"]
    assert model.data_options("pd2") == ["Boot0002", "Boot0003"]
    for unknown in ("pd0", "pd3", "pd10", "PD1", ""):
        with pytest.raises(model.PredictionError, match="unknown disk topology"):
            model.boot_order(unknown)


def test_a_pd2_template_measures_the_data_volumes_option_after_owner_os(era):
    profile = json.loads(
        (PROFILES_ROOT / "profiles" / "tdx-c3-standard-4-acpi3-pd2.json").read_text()
    )
    template, events = model.rtmr0_template(
        _static_manifest("inputs-2dc7-tdx.json"),
        profile,
        era,
        model.authenticated_update_payload(DBX_UPDATE.read_bytes()),
        profile_sha256="0" * 64,
        secure_boot=False,
    )
    names = [event.what for event in events]
    first = names.index("BootOrder")
    assert names[first : first + 6] == [
        "BootOrder",
        "Boot0004",
        "Boot0001",
        "Boot0002",
        "Boot0003",
        "Boot0000",
    ]
    assert events[first + 4].payload == bytes.fromhex(profile["boot0003"])
    assert len(template["after_cfv"]) == len(events)


def test_the_boot_order_layouts_follow_the_option_history():
    """pd2-attached (created pd1, the volume attached later) and pd1-detached (created
    pd2, the volume detached) keep every option's bytes; only the numbers, and so BootOrder, differ.
    """
    assert model.boot_order("pd2-attached") == bytes.fromhex("03000100020004000000")
    assert model.boot_order("pd1-detached") == bytes.fromhex("0400010002000000")
    assert model.image_option("pd2-attached") == "Boot0003"
    assert model.image_option("pd1-detached") == "Boot0004"
    assert model.data_options("pd2-attached") == ["Boot0002", "Boot0004"]
    assert model.data_options("pd1-detached") == ["Boot0002"]
    assert (
        model.data_disks("pd2-attached") == 2 and model.data_disks("pd1-detached") == 1
    )
    # rows name only the create-time topologies; the variants are their alternatives
    assert model.TOPOLOGIES == ("pd1", "pd2")
    assert model.BOOT_ORDER_VARIANTS == {
        "pd1": ("pd1-detached",),
        "pd2": ("pd2-attached",),
    }
    with pytest.raises(argparse.ArgumentTypeError):
        predictor._row("4=c3-standard-4:pd2-attached")
    orders = {model.boot_order(layout) for layout in (None, *model.LAYOUTS)}
    assert len(orders) == 1 + len(model.LAYOUTS)


def test_the_model_and_the_profile_tool_name_the_same_layouts():
    gpp = predictor._profile_tool()
    assert set(gpp.TOPOLOGY_SPECS) == set(model.LAYOUTS)
    for layout, spec in gpp.TOPOLOGY_SPECS.items():
        assert {"image": spec["image"], "data": spec["data"]} == model.LAYOUTS[layout]
        assert spec["disks"] == model.data_disks(layout)
        assert gpp.BOOT_ORDERS[layout] == tuple(
            int.from_bytes(model.boot_order(layout)[i : i + 2], "little")
            for i in range(0, len(model.boot_order(layout)), 2)
        )
    assert gpp.BOOT_ORDER_VARIANTS == model.BOOT_ORDER_VARIANTS


def test_a_pd2_attached_template_measures_the_volume_after_owner_os(era):
    profile = json.loads(
        (
            PROFILES_ROOT / "profiles" / "tdx-c3-standard-4-acpi3-pd2-attached.json"
        ).read_text()
    )
    pd2 = json.loads(
        (PROFILES_ROOT / "profiles" / "tdx-c3-standard-4-acpi3-pd2.json").read_text()
    )
    dbx = model.authenticated_update_payload(DBX_UPDATE.read_bytes())
    inputs = _static_manifest("inputs-2dc7-tdx.json")
    attached, events = model.rtmr0_template(
        inputs, profile, era, dbx, profile_sha256="0" * 64, secure_boot=False
    )
    created, _ = model.rtmr0_template(
        inputs, pd2, era, dbx, profile_sha256="0" * 64, secure_boot=False
    )
    names = [event.what for event in events]
    first = names.index("BootOrder")
    assert names[first : first + 6] == [
        "BootOrder",
        "Boot0003",
        "Boot0001",
        "Boot0002",
        "Boot0004",
        "Boot0000",
    ]
    # only BootOrder's digest differs from the create-time pd2 template
    differ = [
        index
        for index, (a, b) in enumerate(zip(attached["after_cfv"], created["after_cfv"]))
        if a != b
    ]
    assert len(attached["after_cfv"]) == len(created["after_cfv"])
    assert differ == [first]
