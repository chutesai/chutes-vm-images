"""The pin set v2 renderer and its published fixture set.

``tests/fixtures/sandbox_pin_set_v2.json`` is the render of the inputs committed beside it: the
trust file (one TDX and one SEV-SNP pin), each TEE's release provenance (the GCP cross-repo
vectors restricted to the sandbox's 4-vCPU row; the SEV-SNP row signs ``snp_platform_policy``)
and an SEV-SNP capture whose vTPM log states Secure Boot.

Pin set v2 names no receipt: the sandbox release statement binds the pin set by
its sha256, so a release carries no ``receipt_id``.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import importlib.util
import json
import struct
import sys
from pathlib import Path

import pytest
import yaml
from render_pin_set import (
    CHANNELS,
    EFI_GLOBAL_VARIABLE,
    EV_EFI_VARIABLE_DRIVER_CONFIG,
    FIRMWARE_STATEMENT,
    SNP_FIRMWARE_STATEMENT,
    SNP_IDENTITY_STATEMENT,
    TD_IDENTITY_STATEMENT,
    PinSetError,
    _tdx_ccel,
    _uefi_variable,
    dumps,
    main,
    render_pin_set,
    secure_boot_from_capture,
)

REPO = Path(__file__).resolve().parents[3]
FIXTURES = REPO / "tests" / "fixtures"
STEM = "sandbox_pin_set_v2"
PIN_SET_BYTES = (FIXTURES / f"{STEM}.json").read_bytes()
PIN_SET = json.loads(PIN_SET_BYTES)
PINS_PATH = FIXTURES / f"{STEM}.pins.yaml"
PINS = yaml.safe_load(PINS_PATH.read_text("utf-8"))
PROVENANCE_PATHS = {
    tee: FIXTURES / f"{STEM}.provenance.{tee}.json" for tee in ("tdx", "sev-snp")
}
CAPTURE_PATH = FIXTURES / f"{STEM}.capture.sev-snp.json"
CAPTURE = json.loads(CAPTURE_PATH.read_bytes())
VTPM_LOGS = FIXTURES / "gcp_vtpm_logs"
CHANNEL = "vms-sbx"
RELEASE_IDS = {
    "tdx": "5a4d0b1e-2f6c-4e8a-9b3d-7c1e0f2a4b6d",
    "sev-snp": "8c2f6a1d-4b3e-4f7a-a6d9-0e1b2c3d4e5f",
}
# The receipt ids pin set v2 carried earlier, in the API's format (64 lowercase hex): a
# release input or command line that still names one is refused.
RECEIPT_IDS = {
    tee: hashlib.sha256(
        f"chutes.sandbox-pin-set.v2 fixture {tee} receipt".encode()
    ).hexdigest()
    for tee in ("tdx", "sev-snp")
}
FINGERPRINT = hashlib.sha256(b"chutes.sandbox-pin-set.v2 fixture trust set").hexdigest()
# The earlier TDX statements (pin sets v11 and earlier), kept.
TDX_FIRMWARE = (
    "RTMR1–3 equal the published pin; MRTD and RTMR0 are checked against Google's endorsed "
    "firmware under the pin's firmware policy."
)
# The TDX identity statement of pin set v12 and later.
TDX_IDENTITY_TEXT = (
    "MRCONFIGID and MROWNERCONFIG are zero; MROWNER is non-zero and equals the value bound to the "
    "machine at its first verified enrollment."
)
TDX_IDENTITY_SHA256 = "f0edcada65a73f09cc1b8df1d375af31a9868cca0b5514924db136820b7f2b8c"
# The SEV-SNP statements, verbatim.
SNP_FIRMWARE = (
    "PCR4, 7, 8 and 9 equal the published pin; the launch measurement is checked against "
    "Google's endorsed firmware for the pin's vCPU count under its firmware policy, and PCR0 "
    "against that firmware's version."
)
SNP_IDENTITY = (
    "The vTPM quote is signed by Google's attestation key for this instance (project, zone and "
    "instance id), and that key is the one bound to the machine at its first verified "
    "enrollment. Image identity on SEV-SNP is Google-rooted (the GCE vTPM); the AMD report roots "
    "the confidential VM and Google's firmware. Timestamps on N2D (AMD Milan) come from a guest "
    "clock without a protected TSC."
)


def _provenance(tee: str) -> dict:
    return json.loads(PROVENANCE_PATHS[tee].read_bytes())


def _releases(tees=("tdx", "sev-snp"), **changes) -> dict:
    releases = {
        tee: {
            "release_id": RELEASE_IDS[tee],
            "provenance": _provenance(tee),
            "provenance_sha256": hashlib.sha256(
                PROVENANCE_PATHS[tee].read_bytes()
            ).hexdigest(),
            "captures": [copy.deepcopy(CAPTURE)] if tee == "sev-snp" else [],
        }
        for tee in tees
    }
    for tee, change in changes.items():
        change(releases[tee.replace("_", "-")])
    return releases


def _pins(tees=("tdx", "sev-snp")) -> dict:
    pins = copy.deepcopy(PINS)
    pins["measurements"] = [
        entry for entry in pins["measurements"] if entry["tee_type"] in tees
    ]
    return pins


def _render(pins=None, releases=None, **overrides):
    arguments = {"channel": CHANNEL, "trust_set_fingerprint": FINGERPRINT}
    arguments.update(overrides)
    return render_pin_set(
        _pins() if pins is None else pins,
        releases=_releases() if releases is None else releases,
        **arguments,
    )


def _entry(pins: dict, tee: str) -> dict:
    return next(entry for entry in pins["measurements"] if entry["tee_type"] == tee)


def _pin(document: dict, tee: str) -> dict:
    (release,) = [item for item in document["releases"] if item["tee_type"] == tee]
    (pin,) = release["pins"]
    return pin


def test_rerender_equals_the_fixture_bytes():
    assert dumps(_render()) == PIN_SET_BYTES


def test_the_fixture_set_is_the_generators():
    spec = importlib.util.spec_from_file_location(
        "_k5_fixture_generator", FIXTURES / "generate_sandbox_fixtures.py"
    )
    generator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generator)
    built = generator.build_pin_set_v2()
    assert sorted(built) == sorted(
        [
            f"{STEM}.json",
            f"{STEM}.pins.yaml",
            f"{STEM}.provenance.tdx.json",
            f"{STEM}.provenance.sev-snp.json",
            f"{STEM}.capture.sev-snp.json",
        ]
    )
    for name, data in built.items():
        assert data == (FIXTURES / name).read_bytes(), name


def test_the_release_provenances_load_with_the_producers_loader():
    """The fixture provenances are valid GCP provenance for guest-image-provenance.py's loader,
    whose self-checks include the SEV-SNP row's snp_platform_policy (spec section 2.3).
    """
    path = REPO / "guest-tools" / "scripts" / "guest-image-provenance.py"
    spec = importlib.util.spec_from_file_location("_k5_guest_image_provenance", path)
    producer = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = producer
    spec.loader.exec_module(producer)
    for tee, path in PROVENANCE_PATHS.items():
        document = producer.load_cpu_provenance(path)
        assert document["tee_type"] == tee and document["required_vcpu_sizes"] == [4]
    (row,) = _provenance("sev-snp")["measurements"]
    assert row["values"]["snp_platform_policy"] == {
        "expected_vmpl": 0,
        "min_tcb": {"bootloader": 0, "microcode": 0, "snp": 0, "tee": 0},
        "policy": 0x30000,
        "processor_model": "Milan",
    }


def test_the_schema_is_closed_and_follows_spec_2_1():
    assert set(PIN_SET) == {
        "schema",
        "channel",
        "trust_set_fingerprint",
        "releases",
        "statements",
    }
    assert PIN_SET["schema"] == "chutes.sandbox-pin-set.v2"
    assert PIN_SET["channel"] == CHANNEL
    assert [release["tee_type"] for release in PIN_SET["releases"]] == [
        "tdx",
        "sev-snp",
    ]
    for release in PIN_SET["releases"]:
        assert set(release) == {
            "tee_type",
            "release_id",
            "image_sha256",
            "provenance_sha256",
            "pins",
        }
        assert release["release_id"] == RELEASE_IDS[release["tee_type"]]
        assert (
            release["provenance_sha256"]
            == hashlib.sha256(
                PROVENANCE_PATHS[release["tee_type"]].read_bytes()
            ).hexdigest()
        )
    tdx = _pin(PIN_SET, "tdx")
    assert set(tdx) == {
        "tee_type",
        "measurement_name",
        "pin_version",
        "machine_type",
        "vcpus",
        "memory_mib",
        "values",
        "firmware_policy",
        "identity",
    }
    assert (tdx["machine_type"], tdx["vcpus"], tdx["memory_mib"]) == (
        "c3-standard-4",
        4,
        16384,
    )
    assert set(tdx["values"]) == {"rtmr1", "rtmr2", "rtmr3"}
    assert set(tdx["firmware_policy"]) == {
        "acceptance",
        "min_svn",
        "reference_mrtd",
        "rtmr0_template",
        "rtmr0_alternatives",
    }
    assert tdx["identity"] == {"rule": "gcp-tdx-mrowner-first-enrollment"}
    snp = _pin(PIN_SET, "sev-snp")
    assert set(snp) == {
        "tee_type",
        "measurement_name",
        "pin_version",
        "machine_type",
        "vcpus",
        "memory_mib",
        "values",
        "platform_policy",
        "vtpm_security_flags",
        "secure_boot",
        "firmware_policy",
        "identity",
    }
    assert (snp["machine_type"], snp["vcpus"], snp["memory_mib"]) == (
        "n2d-standard-4",
        4,
        16384,
    )
    assert set(snp["values"]) == {"vtpm_pcrs"}
    assert set(snp["values"]["vtpm_pcrs"]) == {"4", "7", "8", "9"}
    assert set(snp["platform_policy"]) == {
        "processor_model",
        "policy",
        "expected_vmpl",
        "min_tcb",
    }
    assert set(snp["firmware_policy"]) == {
        "acceptance",
        "min_svn",
        "vcpus",
        "reference_svn",
        "reference_measurement",
    }
    assert snp["identity"] == {"rule": "gcp-ak-first-enrollment"}
    # measurement names are unique across the file
    assert tdx["measurement_name"] != snp["measurement_name"]


def test_the_values_are_the_trust_files_and_equal_the_signed_rows():
    tdx_entry = _entry(PINS, "tdx")
    tdx = _pin(PIN_SET, "tdx")
    assert tdx["measurement_name"] == tdx_entry["image_measurement_names"][0]
    assert tdx["pin_version"] == tdx_entry["version"]
    assert tdx["values"] == {
        "rtmr1": tdx_entry["rtmr1"],
        "rtmr2": tdx_entry["rtmr2"],
        "rtmr3": tdx_entry["runtime_rtmr3"],
    }
    assert tdx["firmware_policy"] == {
        "acceptance": "endorsed",
        "min_svn": tdx_entry["gcp_firmware"]["min_svn"],
        "reference_mrtd": tdx_entry["mrtd"],
        "rtmr0_template": tdx_entry["gcp_rtmr0_template"],
        "rtmr0_alternatives": tdx_entry["gcp_rtmr0_alternatives"],
    }
    # the acpi3 template every current sandbox host presents is among the alternatives, beside
    # the acpi4 template of the hosts on Google's build 0ab78da0
    assert [
        item["profile_id"] for item in tdx["firmware_policy"]["rtmr0_alternatives"]
    ] == ["tdx-c3-standard-4-acpi3", "tdx-c3-standard-4-acpi4"]
    (tdx_row,) = _provenance("tdx")["measurements"]
    assert tdx_row["values"]["gcp_rtmr0_alternatives"] == (
        tdx["firmware_policy"]["rtmr0_alternatives"]
    )
    snp_entry = _entry(PINS, "sev-snp")
    snp = _pin(PIN_SET, "sev-snp")
    (snp_row,) = _provenance("sev-snp")["measurements"]
    assert snp["platform_policy"] == snp_row["values"]["snp_platform_policy"]
    assert snp["platform_policy"] == {
        "processor_model": snp_entry["processor_model"],
        "policy": int(snp_entry["policy"], 16),
        "expected_vmpl": snp_entry["expected_vmpl"],
        "min_tcb": snp_entry["min_tcb"],
    }
    assert (
        snp["values"]["vtpm_pcrs"]
        == snp_entry["vtpm_pcrs"]
        == snp_row["values"]["vtpm_pcrs"]
    )
    assert snp["vtpm_security_flags"] == snp_entry["vtpm_security_flags"]
    assert snp["firmware_policy"] == {
        **snp_entry["gcp_firmware"],
        "reference_measurement": snp_entry["hardware"][0]["measurement"],
    }
    assert snp["secure_boot"] is True
    # neither a per-member MROWNER nor an AK, nor a hardware row's literal RTMR0, is published
    text = PIN_SET_BYTES.decode("utf-8")
    assert tdx_entry["hardware"][0]["rtmr0"] not in text
    for key in ("td_identity", "mr_owner", "ak_cert"):
        assert key not in text


def test_the_statements_are_spec_3_6_verbatim():
    assert PIN_SET["statements"] == {
        "tdx": {"firmware": TDX_FIRMWARE, "identity": TD_IDENTITY_STATEMENT},
        "sev-snp": {"firmware": SNP_FIRMWARE, "identity": SNP_IDENTITY},
    }
    assert FIRMWARE_STATEMENT == TDX_FIRMWARE
    assert TD_IDENTITY_STATEMENT == TDX_IDENTITY_TEXT
    # The sandbox members' one release stream.
    assert CHANNELS == ("vms-sbx",)
    assert (
        hashlib.sha256(TD_IDENTITY_STATEMENT.encode()).hexdigest()
        == TDX_IDENTITY_SHA256
    )
    assert (SNP_FIRMWARE_STATEMENT, SNP_IDENTITY_STATEMENT) == (
        SNP_FIRMWARE,
        SNP_IDENTITY,
    )


@pytest.mark.parametrize("tee", ["tdx", "sev-snp"])
def test_one_tee_renders_alone_with_only_its_statements(tee):
    document = _render(_pins((tee,)), _releases((tee,)))
    assert [release["tee_type"] for release in document["releases"]] == [tee]
    assert set(document["statements"]) == {tee}
    assert _pin(document, tee) == _pin(PIN_SET, tee)


def _bad_id(release):
    release["release_id"] = "not-a-uuid"


@pytest.mark.parametrize(
    "arguments",
    [
        {"channel": "cpu"},
        {"channel": ""},
        {"trust_set_fingerprint": None},
        {"trust_set_fingerprint": "A" * 64},
        {"releases": {}},
        {"releases": {**_releases(), "sgx": _releases()["tdx"]}},
        {"releases": _releases(tdx=_bad_id)},
        {"releases": _releases(sev_snp=lambda r: r.update(release_id=None))},
        # a receipt_id is no release input of pin set v2, malformed or not
        {"releases": _releases(tdx=lambda r: r.update(receipt_id="R" * 64))},
        {"releases": _releases(sev_snp=lambda r: r.update(receipt_id=None))},
        {"releases": _releases(tdx=lambda r: r.pop("provenance_sha256"))},
        {"releases": _releases(sev_snp=lambda r: r.pop("captures"))},
        {"releases": _releases(tdx=lambda r: r.update(provenance_sha256="x"))},
        # a trust file without the pin of a rendered TEE, or with another TEE's
        {"pins": _pins(("tdx",))},
        {"releases": _releases(("tdx",))},
    ],
)
def test_rendering_refused_without_release_inputs(arguments):
    with pytest.raises(PinSetError):
        _render(**arguments)


@pytest.mark.parametrize("tee", ["tdx", "sev-snp"])
def test_a_release_with_a_receipt_id_is_refused(tee):
    """Pin set v2 drops ``releases[].receipt_id``, as the sandbox release
    statement binds the pin set by its sha256. The renderer's inputs are closed, like the schema: a
    well-formed receipt id is refused, not ignored, and the rendered file names no receipt."""
    releases = _releases(
        **{tee.replace("-", "_"): lambda r: r.update(receipt_id=RECEIPT_IDS[tee])}
    )
    with pytest.raises(
        PinSetError, match=f"the {tee} release inputs are exactly .* no receipt_id"
    ):
        _render(releases=releases)
    document = _render()
    assert all("receipt_id" not in release for release in document["releases"])
    assert b"receipt_id" not in dumps(document)
    assert b"receipt_id" not in PIN_SET_BYTES


@pytest.mark.parametrize("tee", ["tdx", "sev-snp"])
def test_the_command_line_has_no_receipt_id(tmp_path, capsys, tee):
    """The command line takes no ``--<tee>-receipt-id``; naming one exits 2 (argparse's usage
    error) and writes no file."""
    refused = tmp_path / "refused.json"
    with pytest.raises(SystemExit) as exited:
        main(_argv(refused, f"--{tee}-receipt-id", RECEIPT_IDS[tee]))
    assert exited.value.code == 2
    assert f"--{tee}-receipt-id" in capsys.readouterr().err
    assert not refused.exists()


def _pins_with(tee, change):
    pins = _pins()
    change(_entry(pins, tee))
    return pins


def _row(release):
    (row,) = release["provenance"]["measurements"]
    return row["values"]


@pytest.mark.parametrize(
    "pins,releases,message",
    [
        # TDX: the acpi3 alternative is required (every current host presents it)
        (
            _pins_with("tdx", lambda e: e.pop("gcp_rtmr0_alternatives")),
            None,
            "no RTMR0 alternatives",
        ),
        (
            _pins_with("tdx", lambda e: e.update(gcp_rtmr0_alternatives=[])),
            None,
            "no RTMR0 alternatives",
        ),
        (
            _pins_with(
                "tdx",
                lambda e: e["gcp_rtmr0_alternatives"][0].update(
                    profile_id="tdx-c3-standard-4-acpi2"
                ),
            ),
            None,
            "lack tdx-c3-standard-4-acpi3",
        ),
        (
            _pins_with(
                "tdx",
                lambda e: e["gcp_rtmr0_alternatives"][0].update(
                    profile_id="tdx-c3-standard-4-acpi3-pd1"
                ),
            ),
            None,
            "ACPI variant of tdx-c3-standard-4",
        ),
        (
            _pins_with(
                "tdx",
                lambda e: e["gcp_rtmr0_template"].update(
                    profile_id="tdx-c3-standard-8"
                ),
            ),
            None,
            "template is not tdx-c3-standard-4's",
        ),
        (
            _pins_with("tdx", lambda e: e["gcp_firmware"].update(acceptance="exact")),
            None,
            "endorsed gcp_firmware",
        ),
        # TDX: every value is its release provenance's row's
        (
            _pins_with("tdx", lambda e: e.update(rtmr1="B" * 96)),
            None,
            "differs from its release provenance's row in \\['rtmr1'\\]",
        ),
        (
            None,
            _releases(tdx=lambda r: _row(r).pop("gcp_rtmr0_alternatives")),
            "in \\['gcp_rtmr0_alternatives'\\]",
        ),
        # SEV-SNP: the platform policy is the signed row's, which must carry it
        (
            None,
            _releases(sev_snp=lambda r: _row(r).pop("snp_platform_policy")),
            "does not sign snp_platform_policy",
        ),
        (
            None,
            _releases(
                sev_snp=lambda r: _row(r)["snp_platform_policy"].update(policy=0x70000)
            ),
            "not its signed snp_platform_policy",
        ),
        (
            _pins_with("sev-snp", lambda e: e.update(expected_vmpl=1)),
            None,
            "not its signed snp_platform_policy",
        ),
        (
            _pins_with("sev-snp", lambda e: e["min_tcb"].update(snp=1)),
            None,
            "not its signed snp_platform_policy",
        ),
        (
            _pins_with("sev-snp", lambda e: e.update(processor_model="Turin")),
            None,
            "not a valid platform policy",
        ),
        (
            _pins_with("sev-snp", lambda e: e.update(policy=hex(0x30000 | 1 << 19))),
            None,
            "not a valid platform policy",
        ),
        (
            None,
            _releases(
                sev_snp=lambda r: _row(r)["snp_platform_policy"].update(policy=2**64)
            ),
            "not a valid platform policy",
        ),
        (
            _pins_with("sev-snp", lambda e: e["vtpm_pcrs"].update({"8": "0" * 64})),
            None,
            "in \\['vtpm_pcrs'\\]",
        ),
        (
            _pins_with(
                "sev-snp", lambda e: e["hardware"][0].update(measurement="A" * 96)
            ),
            None,
            "in \\['measurement'\\]",
        ),
        (
            _pins_with("sev-snp", lambda e: e["gcp_firmware"].update(vcpus=2)),
            None,
            "not the sandbox shape's",
        ),
        # every pin: a GCP, non-debug, non-rc, unrevoked pin of one name on its release's image
        (
            _pins_with("tdx", lambda e: e.update(debug=True)),
            None,
            "neither debug nor rc",
        ),
        (
            _pins_with("sev-snp", lambda e: e.update(rc=True)),
            None,
            "neither debug nor rc",
        ),
        (_pins_with("tdx", lambda e: e.update(provider="baremetal")), None, "GCP pin"),
        (
            _pins_with(
                "tdx",
                lambda e: e.update(image_measurement_names=["a", "b"]),
            ),
            None,
            "exactly one hardware row, of one of its image's measurement names",
        ),
        # A pin names its image's measurement names, the release provenance's rows
        (
            _pins_with(
                "tdx",
                lambda e: e["image_measurement_names"].append(
                    "cpu-gcp-tdx-1.14.0-8vcpu"
                ),
            ),
            None,
            "names other measurements than its release provenance's rows",
        ),
        (
            _pins_with("tdx", lambda e: e.update(image_measurement_names=[])),
            None,
            "names its image's measurement names, each once",
        ),
        (
            _pins_with(
                "sev-snp",
                lambda e: e["hardware"].append(copy.deepcopy(e["hardware"][0])),
            ),
            None,
            "exactly one hardware row",
        ),
        (
            _pins_with("sev-snp", lambda e: e.update(image_sha256="f" * 64)),
            None,
            "image is not its release provenance's",
        ),
        (
            None,
            _releases(
                tdx=lambda r: r["provenance"]["measurements"][0].update(name="x")
            ),
            "has no row cpu-gcp-tdx-1.14.0-4vcpu",
        ),
        (
            None,
            _releases(sev_snp=lambda r: r["provenance"].update(tee_type="tdx")),
            "is not a GCP sev-snp provenance",
        ),
    ],
)
def test_rendering_refused_for_a_pin_that_cannot_be_published(pins, releases, message):
    with pytest.raises(PinSetError, match=message):
        _render(pins, releases)


def test_a_revoked_or_duplicated_pin_is_refused():
    pins = _pins()
    pins["revoked_measurements"] = ["cpu-gcp-snp-milan-1.14.0-4vcpu"]
    with pytest.raises(PinSetError, match="is revoked"):
        _render(pins)
    pins = _pins()
    pins["measurements"].append(copy.deepcopy(pins["measurements"][0]))
    with pytest.raises(PinSetError, match="one pin per rendered TEE"):
        _render(pins)


def _capture_over(log_name: str) -> dict:
    """The fixture capture with another committed vTPM log (and its quoted PCR0-9)."""
    log = (VTPM_LOGS / log_name / "tpmlog.bin").read_bytes()
    quoted = json.loads((VTPM_LOGS / log_name / "pcr256.json").read_text())
    capture = copy.deepcopy(CAPTURE)
    capture["capture"]["raw"]["vtpm_quote"] = {
        "event_log": base64.b64encode(log).decode("ascii"),
        "event_log_sha256": hashlib.sha256(log).hexdigest(),
        "pcrs": {str(index): quoted[str(index)].upper() for index in range(10)},
    }
    return capture


def _secure_boot(capture, pcr7=None):
    pin = _pin(PIN_SET, "sev-snp")
    return secure_boot_from_capture(
        capture,
        pcr7=pin["values"]["vtpm_pcrs"]["7"] if pcr7 is None else pcr7,
        image_sha256=_entry(PINS, "sev-snp")["image_sha256"],
        name=pin["measurement_name"],
        machine_type=pin["machine_type"],
    )


def test_secure_boot_is_the_pcr7_replays_secureboot_event():
    assert _secure_boot(CAPTURE) is True
    off = _capture_over("gcpred-snp-dbg-sboff")
    off_pcr7 = off["capture"]["raw"]["vtpm_quote"]["pcrs"]["7"]
    assert off_pcr7 != CAPTURE["capture"]["raw"]["vtpm_quote"]["pcrs"]["7"]
    assert _secure_boot(off, off_pcr7) is False
    # a Secure-Boot-off pin set is refused (Secure Boot stays on)
    pins = _pins_with("sev-snp", lambda e: e["vtpm_pcrs"].update({"7": off_pcr7}))
    releases = _releases(
        sev_snp=lambda r: (
            _row(r)["vtpm_pcrs"].update({"7": off_pcr7}),
            r.update(captures=[off]),
        )
    )
    with pytest.raises(PinSetError, match="do not show Secure Boot on"):
        _render(pins, releases)


@pytest.mark.parametrize(
    "change,message",
    [
        # the log must replay to the quoted PCR7, which must be the pin's
        (
            lambda c: c["capture"]["raw"]["vtpm_quote"]["pcrs"].update({"7": "0" * 64}),
            "PCR7 replay is not its quoted PCR7",
        ),
        (
            lambda c: c["capture"]["raw"]["vtpm_quote"].update(
                event_log_sha256="0" * 64
            ),
            "not its event_log_sha256",
        ),
        (
            lambda c: c["capture"]["raw"]["vtpm_quote"].update(event_log="@@"),
            "not base64",
        ),
        (lambda c: c["capture"]["raw"].pop("vtpm_quote"), "carries no vTPM quote"),
        (lambda c: c.update(capture="raw"), "carries no vTPM quote"),
        # the capture is of the pin's row, on its image, on the sandbox shape
        (lambda c: c.update(image_sha256="f" * 64), "is not of"),
        (lambda c: c["measurement"].update(name="cpu-gcp-snp-milan-x"), "is not of"),
        (lambda c: c.update(tee_type="tdx"), "is not of"),
        (
            lambda c: c["verification"]["gcp_instance"].update(
                machine_type="n2d-standard-2"
            ),
            "not the sandbox shape n2d-standard-4",
        ),
        (lambda c: c.update(verification=[]), "not the sandbox shape n2d-standard-4"),
    ],
)
def test_a_capture_that_does_not_close_over_the_pin_is_refused(change, message):
    capture = copy.deepcopy(CAPTURE)
    change(capture)
    with pytest.raises(PinSetError, match=message):
        _secure_boot(capture)
    with pytest.raises(PinSetError, match=message):
        _render(releases=_releases(sev_snp=lambda r: r.update(captures=[capture])))


def test_the_pcr7_must_be_the_pins():
    off = _capture_over("gcpred-snp-dbg-sboff")
    with pytest.raises(
        PinSetError, match="PCR7 replay is not its quoted PCR7 and the pin's"
    ):
        _secure_boot(off)
    with pytest.raises(PinSetError, match="needs its captures"):
        _render(releases=_releases(sev_snp=lambda r: r.update(captures=[])))


def _secure_boot_event(log: bytes):
    """The log's SecureBoot variable event and its byte extent ``(start, end)``."""
    events = _tdx_ccel().parse_event_log(log)
    for index, event in enumerate(events):
        variable = (
            _uefi_variable(event.data)
            if event.mr_index == 7 and event.event_type == EV_EFI_VARIABLE_DRIVER_CONFIG
            else None
        )
        if variable is not None and variable[:2] == (EFI_GLOBAL_VARIABLE, "SecureBoot"):
            return event, event.offset, events[index + 1].offset
    raise AssertionError("the log carries no SecureBoot event")


def _event_record(event, data: bytes) -> bytes:
    """``event`` re-encoded (TCG_PCR_EVENT2) with ``data``, every digest recomputed over it."""
    algorithms = {0x0004: "sha1", 0x000B: "sha256", 0x000C: "sha384", 0x000D: "sha512"}
    record = struct.pack("<III", event.mr_index, event.event_type, len(event.digests))
    for algorithm in event.digests:
        record += struct.pack("<H", algorithm)
        record += hashlib.new(algorithms[algorithm], data).digest()
    return record + struct.pack("<I", len(data)) + data


def _capture_with_log(log: bytes) -> tuple[dict, str]:
    """The fixture capture over ``log``, its quoted PCR7 the log's replay (so only the
    SecureBoot rule can refuse it); returns the capture and that PCR7."""
    pcr7 = _tdx_ccel().replay_sha256_pcrs(_tdx_ccel().parse_event_log(log))["7"]
    capture = copy.deepcopy(CAPTURE)
    quote = capture["capture"]["raw"]["vtpm_quote"]
    quote.update(
        event_log=base64.b64encode(log).decode("ascii"),
        event_log_sha256=hashlib.sha256(log).hexdigest(),
        pcrs={**quote["pcrs"], "7": pcr7},
    )
    return capture, pcr7


def test_an_edited_secureboot_value_under_its_old_digest_is_refused():
    """Low finding: an SB-off log whose SecureBoot data reads 0x01 while its digest stays the 0x00
    event's still replays to the quoted PCR7; only the digest-versus-data check refuses it, so the
    pin set never renders secure_boot: true for an SB-off image.
    """
    log = (VTPM_LOGS / "gcpred-snp-dbg-sboff" / "tpmlog.bin").read_bytes()
    event, start, end = _secure_boot_event(log)
    assert event.data[-1:] == b"\x00"
    record = log[start:end]
    assert record.endswith(event.data)
    tampered = log[:start] + record[:-1] + b"\x01" + log[end:]
    capture, pcr7 = _capture_with_log(tampered)
    untampered = _tdx_ccel().replay_sha256_pcrs(_tdx_ccel().parse_event_log(log))
    assert pcr7 == untampered["7"]  # the edit leaves the PCR7 replay unchanged
    with pytest.raises(
        PinSetError, match="the SecureBoot event's digest is not its data's"
    ):
        _secure_boot(capture, pcr7)
    pins = _pins_with("sev-snp", lambda e: e["vtpm_pcrs"].update({"7": pcr7}))
    releases = _releases(
        sev_snp=lambda r: (
            _row(r)["vtpm_pcrs"].update({"7": pcr7}),
            r.update(captures=[capture]),
        )
    )
    with pytest.raises(
        PinSetError, match="the SecureBoot event's digest is not its data's"
    ):
        _render(pins, releases)


def test_a_pcr7_log_without_exactly_one_one_byte_secureboot_event_is_refused():
    log = (VTPM_LOGS / "gcpred-snp-dbg-sbon" / "tpmlog.bin").read_bytes()
    event, start, end = _secure_boot_event(log)
    assert _secure_boot(_capture_with_log(log)[0], _capture_with_log(log)[1]) is True
    longer = event.data[:24] + struct.pack("<Q", 2) + event.data[32:] + b"\x01"
    assert _uefi_variable(longer)[1:] == ("SecureBoot", b"\x01\x01")
    for edited in (
        log[:start] + log[end:],  # no SecureBoot event
        log[:end] + log[start:end] + log[end:],  # two
        log[:start] + _event_record(event, longer) + log[end:],  # a two-byte value
    ):
        capture, pcr7 = _capture_with_log(edited)
        with pytest.raises(PinSetError, match="no single one-byte SecureBoot event"):
            _secure_boot(capture, pcr7)


def _argv(out: Path, *extra: str, tees=("tdx", "sev-snp")) -> list[str]:
    argv = [
        "--pins",
        str(PINS_PATH),
        "--channel",
        CHANNEL,
        "--trust-set-fingerprint",
        FINGERPRINT,
        "--out",
        str(out),
    ]
    for tee in tees:
        argv += [
            f"--{tee}-provenance",
            str(PROVENANCE_PATHS[tee]),
            f"--{tee}-release-id",
            RELEASE_IDS[tee],
        ]
    if "sev-snp" in tees:
        argv += ["--sev-snp-capture", str(CAPTURE_PATH)]
    return argv + list(extra)


def test_the_command_line_renders_the_same_bytes(tmp_path):
    out = tmp_path / "pin-set.json"
    assert main(_argv(out)) == 0
    assert out.read_bytes() == PIN_SET_BYTES
    refused = tmp_path / "refused.json"
    # a release whose release id is missing, a TDX-only trust file for both TEEs, a capture
    # without the SEV-SNP release: exit 2 and no file
    argv = _argv(refused)
    argv[argv.index("--tdx-release-id") + 1] = ""
    assert main(argv) == 2
    pins_tdx = tmp_path / "pins-tdx.yaml"
    pins_tdx.write_text(yaml.safe_dump(_pins(("tdx",)), sort_keys=False))
    argv = _argv(refused)
    argv[argv.index("--pins") + 1] = str(pins_tdx)
    assert main(argv) == 2
    assert (
        main(_argv(refused, "--sev-snp-capture", str(CAPTURE_PATH), tees=("tdx",))) == 2
    )
    assert not refused.exists()
    # one TEE renders alone from its own trust file
    alone = tmp_path / "pin-set-tdx.json"
    argv = _argv(alone, tees=("tdx",))
    argv[argv.index("--pins") + 1] = str(pins_tdx)
    assert main(argv) == 0
    assert json.loads(alone.read_bytes())["statements"].keys() == {"tdx"}


def test_a_trust_file_that_is_not_utf8_yaml_is_refused_like_any_input(tmp_path, capsys):
    """Nit: a malformed or non-UTF-8 --pins file exits 2 with "refused:", as every other refusal
    does, not with a traceback."""
    refused = tmp_path / "refused.json"
    for name, payload in (
        ("broken.yaml", b"measurements: [unclosed\n"),
        ("latin1.yaml", "measurements: []  # café\n".encode("latin-1")),
    ):
        pins = tmp_path / name
        pins.write_bytes(payload)
        argv = _argv(refused)
        argv[argv.index("--pins") + 1] = str(pins)
        assert main(argv) == 2
        assert "refused:" in capsys.readouterr().err
    assert not refused.exists()


# One release per TEE, one pin per shape. The release provenance holds the isolated 4-vCPU row and
# the shared row (TDX ``...-8vcpu-pd1``, c3-standard-8 with its data disk; SEV-SNP ``...-32vcpu``,
# n2d-standard-32), and the trust file one group per row as render-tee-measurements.py writes them:
# each names both rows as its image's measurement names and holds its own hardware row.

PD1_VECTOR = FIXTURES / "gcp_predicted_provenance_tdx_pd1_v1.json"
SNP_32_MEASUREMENT = (
    # the firmware index a8f93b8c's endorsed 32-vCPU launch measurement of build a315a017
    "B0C79A9EFB7593027094C4DDB3EC308E67A274461513F172308FD49975D059F4"
    "A4D2447876C47D21AB5DB111FE33C83A"
)


def _shared_provenance(tee: str) -> dict:
    document = _provenance(tee)
    (row,) = document["measurements"]
    if tee == "tdx":
        shared = next(
            item
            for item in json.loads(PD1_VECTOR.read_bytes())["measurements"]
            if item["name"].endswith("-8vcpu-pd1")
        )
    else:
        shared = copy.deepcopy(row)
        shared["name"] = row["name"].replace("-4vcpu", "-32vcpu")
        shared["vcpus"] = 32
        shared["values"]["measurement"] = SNP_32_MEASUREMENT
        shared["values"]["gcp_firmware"]["vcpus"] = 32
    document["measurements"] = [row, shared]
    document["required_vcpu_sizes"] = [row["vcpus"], shared["vcpus"]]
    # The build's lower-layer mode, signed with the release provenance
    document["sandbox_lower_layers"] = dict(SHARED_LOWER_LAYERS)
    return document


SHARED_LOWER_LAYERS = {
    "mode": "idmapped_shared",
    "podman_version": "5.7.0",
    "supports_shifting": "true",
}


def _shared_group(provenance: dict, row: dict) -> dict:
    """The trust-file group render-tee-measurements.py writes for ``row`` of ``provenance``."""
    entry = copy.deepcopy(_entry(PINS, provenance["tee_type"]))
    values = row["values"]
    slug = "tdx" if provenance["tee_type"] == "tdx" else "snp"
    suffix = "-pd1" if row["name"].endswith("-pd1") else ""
    entry["version"] = f"{provenance['version']}-{slug}-{row['vcpus']}vcpu{suffix}"
    entry["image_measurement_names"] = [
        item["name"] for item in provenance["measurements"]
    ]
    entry["gcp_firmware"] = values["gcp_firmware"]
    (hardware,) = entry["hardware"]
    hardware["name"] = row["name"]
    if provenance["tee_type"] == "tdx":
        entry["gcp_rtmr0_template"] = values["gcp_rtmr0_template"]
        entry["gcp_rtmr0_alternatives"] = values["gcp_rtmr0_alternatives"]
        entry.update(
            mrtd=values["mrtd"],
            rtmr1=values["runtime_rtmrs"]["RTMR1"],
            rtmr2=values["runtime_rtmrs"]["RTMR2"],
            runtime_rtmr3=values["runtime_rtmrs"]["RTMR3"],
            boot_rtmr3=values["boot_rtmrs"]["RTMR3"],
        )
        hardware["rtmr0"] = values["runtime_rtmrs"]["RTMR0"]
    else:
        hardware["measurement"] = values["measurement"]
    return entry


def _shared_capture(provenance: dict, row: dict, machine_type: str) -> dict:
    capture = copy.deepcopy(CAPTURE)
    measurement = copy.deepcopy(row)
    del measurement["values"]["snp_platform_policy"]
    capture["measurement"] = measurement
    capture["verification"]["gcp_instance"]["machine_type"] = machine_type
    return capture


SHARED_MACHINE_TYPES = {
    "tdx": ["c3-standard-4", "c3-standard-8"],
    "sev-snp": ["n2d-standard-4", "n2d-standard-32"],
}


def _shared_inputs(tees=("tdx", "sev-snp")):
    provenances = {tee: _shared_provenance(tee) for tee in tees}
    pins = {
        "measurements": [
            _shared_group(provenances[tee], row)
            for tee in tees
            for row in provenances[tee]["measurements"]
        ],
        "revoked_measurements": [],
    }
    releases = {
        tee: {
            "release_id": RELEASE_IDS[tee],
            "provenance": provenances[tee],
            "provenance_sha256": hashlib.sha256(
                PROVENANCE_PATHS[tee].read_bytes() + b"shared"
            ).hexdigest(),
            "captures": (
                [
                    _shared_capture(provenances[tee], row, machine_type)
                    for row, machine_type in zip(
                        provenances[tee]["measurements"], SHARED_MACHINE_TYPES[tee]
                    )
                ]
                if tee == "sev-snp"
                else []
            ),
        }
        for tee in tees
    }
    return pins, releases


def test_one_release_per_tee_carries_one_pin_per_shape():
    pins, releases = _shared_inputs()
    document = _render(pins, releases)
    assert [release["tee_type"] for release in document["releases"]] == [
        "tdx",
        "sev-snp",
    ]
    for release in document["releases"]:
        tee = release["tee_type"]
        assert release["provenance_sha256"] == releases[tee]["provenance_sha256"]
        assert [pin["machine_type"] for pin in release["pins"]] == SHARED_MACHINE_TYPES[
            tee
        ]
        assert [pin["measurement_name"] for pin in release["pins"]] == [
            row["name"] for row in releases[tee]["provenance"]["measurements"]
        ]
    tdx, tdx_shared = document["releases"][0]["pins"]
    snp, snp_shared = document["releases"][1]["pins"]
    # the isolated pins are step 1's, unchanged
    assert tdx == _pin(PIN_SET, "tdx") and snp == _pin(PIN_SET, "sev-snp")
    # the shared TDX pin: c3-standard-8 with its data disk, the pd1 RTMR0 template and its
    # acpi3-pd1 and acpi4-pd1 alternatives (the input vectors are a development prediction)
    assert (tdx_shared["vcpus"], tdx_shared["memory_mib"]) == (8, 32768)
    assert tdx_shared["measurement_name"] == "cpu-gcp-tdx-1.14.0-8vcpu-pd1"
    assert tdx_shared["pin_version"] == "1.14.0-tdx-8vcpu-pd1"
    policy = tdx_shared["firmware_policy"]
    assert policy["rtmr0_template"]["profile_id"] == "tdx-c3-standard-8-pd1"
    assert [item["profile_id"] for item in policy["rtmr0_alternatives"]] == [
        "tdx-c3-standard-8-acpi3-pd1",
        "tdx-c3-standard-8-acpi4-pd1",
    ]
    shared_row = releases["tdx"]["provenance"]["measurements"][1]["values"]
    assert policy["rtmr0_template"] == shared_row["gcp_rtmr0_template"]
    assert tdx_shared["values"] == {
        "rtmr1": shared_row["runtime_rtmrs"]["RTMR1"],
        "rtmr2": shared_row["runtime_rtmrs"]["RTMR2"],
        "rtmr3": shared_row["runtime_rtmrs"]["RTMR3"],
    }
    # the shared SEV-SNP pin: its own launch measurement for 32 vCPUs, the image's PCRs
    assert (snp_shared["vcpus"], snp_shared["memory_mib"]) == (32, 131072)
    assert snp_shared["firmware_policy"]["vcpus"] == 32
    assert snp_shared["firmware_policy"]["reference_measurement"] == SNP_32_MEASUREMENT
    assert snp_shared["values"] == snp["values"]
    assert snp_shared["platform_policy"] == snp["platform_policy"]
    assert snp_shared["secure_boot"] is True
    assert document["statements"] == PIN_SET["statements"]
    # The shared pins carry the release's signed lower-layer mode, the isolated pins none
    assert tdx_shared["lower_layers"] == snp_shared["lower_layers"] == "idmapped_shared"
    assert "lower_layers" not in tdx and "lower_layers" not in snp


@pytest.mark.parametrize("tee", ["tdx", "sev-snp"])
def test_a_shared_pin_carries_its_release_provenances_lower_layer_mode(tee):
    """``lower_layers`` is the release provenance's signed mode; a release provenance without the
    block, or with one whose mode is not its answer's, renders no shared pin."""
    pins, releases = _shared_inputs()
    block = releases[tee]["provenance"]["sandbox_lower_layers"]
    block.update(mode="per_slot_copy", supports_shifting="false")
    document = _render(pins, releases)
    (release,) = [item for item in document["releases"] if item["tee_type"] == tee]
    assert [pin.get("lower_layers") for pin in release["pins"]] == [
        None,
        "per_slot_copy",
    ]
    for change in (
        lambda block: block.clear(),
        lambda block: block.update(supports_shifting="false"),
        lambda block: block.update(extra="x"),
        lambda block: block.update(mode="idmapped"),
    ):
        pins, releases = _shared_inputs()
        change(releases[tee]["provenance"]["sandbox_lower_layers"])
        with pytest.raises(PinSetError, match="sandbox_lower_layers"):
            _render(pins, releases)
    pins, releases = _shared_inputs()
    del releases[tee]["provenance"]["sandbox_lower_layers"]
    with pytest.raises(PinSetError, match="signs no sandbox_lower_layers"):
        _render(pins, releases)
    # an isolated-only release (the step-1 fixture set) needs no block
    assert "sandbox_lower_layers" not in _provenance(tee)
    assert _render()["releases"]


def _shared_pins_with(tee, index, change):
    pins, releases = _shared_inputs()
    entries = [entry for entry in pins["measurements"] if entry["tee_type"] == tee]
    change(entries[index])
    return pins, releases


def _shared_releases_with(tee, change):
    pins, releases = _shared_inputs()
    change(releases[tee])
    return pins, releases


def _boot_disk_only_8_vcpu_tdx_row():
    """The shared TDX row and its pin renamed as an 8-vCPU row without its data disk."""
    pins, releases = _shared_inputs()
    row = releases["tdx"]["provenance"]["measurements"][1]
    old, new = row["name"], row["name"].removesuffix("-pd1")
    row["name"] = new
    for entry in pins["measurements"]:
        if entry["tee_type"] == "tdx":
            entry["image_measurement_names"] = [
                new if name == old else name
                for name in entry["image_measurement_names"]
            ]
            if entry["hardware"][0]["name"] == old:
                entry["hardware"][0]["name"] = new
    return pins, releases


@pytest.mark.parametrize(
    "inputs,message",
    [
        # the shared TDX pin's templates are its shape's pd1 profile's, acpi3-pd1 among them
        (
            _shared_pins_with(
                "tdx",
                1,
                lambda e: e["gcp_rtmr0_alternatives"][0].update(
                    profile_id="tdx-c3-standard-8-acpi2-pd1"
                ),
            ),
            "lack tdx-c3-standard-8-acpi3-pd1",
        ),
        (
            _shared_pins_with(
                "tdx",
                1,
                lambda e: e["gcp_rtmr0_alternatives"][0].update(
                    profile_id="tdx-c3-standard-8-acpi3"
                ),
            ),
            "ACPI variant of tdx-c3-standard-8-pd1",
        ),
        (
            _shared_pins_with(
                "tdx",
                1,
                lambda e: e["gcp_rtmr0_template"].update(
                    profile_id="tdx-c3-standard-8"
                ),
            ),
            "template is not tdx-c3-standard-8-pd1's",
        ),
        # an 8-vCPU TDX row without its data disk is no member shape
        (
            _boot_disk_only_8_vcpu_tdx_row(),
            "row cpu-gcp-tdx-1.14.0-8vcpu \\(8 vCPUs\\) is not the sandbox shape of any member",
        ),
        # the inputs unchanged render (the control)
        (_shared_inputs(), None),
        # a pin moved to the other TEE: its shape's row has no pin, and it names no row there
        (
            _shared_pins_with("tdx", 1, lambda e: e.update(tee_type="sev-snp")),
            "holds no pin of the tdx release provenance's row",
        ),
        # the shared SEV-SNP pin: its firmware policy is for 32 vCPUs, on its own captures
        (
            _shared_pins_with(
                "sev-snp", 1, lambda e: e["gcp_firmware"].update(vcpus=4)
            ),
            "vCPU count is not the sandbox shape's \\(n2d-standard-32",
        ),
        (
            _shared_releases_with(
                "sev-snp", lambda r: r.update(captures=r["captures"][:1])
            ),
            "cpu-gcp-snp-milan-1.14.0-32vcpu needs its captures",
        ),
        (
            _shared_releases_with(
                "sev-snp",
                lambda r: r["captures"][1]["verification"]["gcp_instance"].update(
                    machine_type="n2d-standard-4"
                ),
            ),
            "not the sandbox shape n2d-standard-32",
        ),
        (
            _shared_releases_with(
                "sev-snp",
                lambda r: r["provenance"]["measurements"][1].update(vcpus=16),
            ),
            "is not the sandbox shape of any member",
        ),
    ],
)
def test_a_shared_shape_pin_that_cannot_be_published_is_refused(inputs, message):
    pins, releases = inputs
    if message is None:
        # the control row: the inputs unchanged render
        assert _render(pins, releases)["releases"]
        return
    with pytest.raises(PinSetError, match=message):
        _render(pins, releases)


def test_every_shape_of_the_release_has_exactly_one_pin():
    pins, releases = _shared_inputs()
    shared_tdx = [
        entry for entry in pins["measurements"] if entry["tee_type"] == "tdx"
    ][1]
    pins["measurements"].remove(shared_tdx)
    with pytest.raises(
        PinSetError,
        match="holds no pin of the tdx release provenance's row cpu-gcp-tdx-1.14.0-8vcpu-pd1",
    ):
        _render(pins, releases)
    pins["measurements"] += [shared_tdx, copy.deepcopy(shared_tdx)]
    with pytest.raises(PinSetError, match="8vcpu-pd1 twice"):
        _render(pins, releases)
    pins, releases = _shared_inputs()
    stray = copy.deepcopy(releases["sev-snp"]["captures"][0])
    stray["measurement"]["name"] = "cpu-gcp-snp-milan-1.14.0-16vcpu"
    releases["sev-snp"]["captures"].append(stray)
    with pytest.raises(PinSetError, match="is not of .* on this image"):
        _render(pins, releases)
    # a TDX release takes no capture
    pins, releases = _shared_inputs()
    releases["tdx"]["captures"] = [copy.deepcopy(CAPTURE)]
    with pytest.raises(PinSetError, match="the tdx release takes no captures"):
        _render(pins, releases)


def test_the_shapes_are_the_shared_modules_and_the_apis():
    """SHAPES is SHAPES_V4's vCPUs and the TDX topology (SEV-SNP names none: its measurement name
    carries no topology), and chutes-api pins.MACHINE_SHAPES' memory."""
    from chutes_sandbox_common import sandbox_session as ss
    from render_pin_set import SHAPES, required_tdx_alternative, tdx_profile_id

    assert {
        (tee, machine_type) for tee, shapes in SHAPES.items() for machine_type in shapes
    } == set(ss.SHAPES_V4)
    for (tee, machine_type), row in ss.SHAPES_V4.items():
        shape = SHAPES[tee][machine_type]
        assert shape["vcpus"] == row["vcpus"]
        assert shape["topology"] == (row["topology"] if tee == "tdx" else None)
    assert {
        tee: {k: (v["vcpus"], v["memory_mib"]) for k, v in s.items()}
        for tee, s in SHAPES.items()
    } == {
        "tdx": {"c3-standard-4": (4, 16384), "c3-standard-8": (8, 32768)},
        "sev-snp": {"n2d-standard-4": (4, 16384), "n2d-standard-32": (32, 131072)},
    }
    assert tdx_profile_id("c3-standard-4") == "tdx-c3-standard-4"
    assert tdx_profile_id("c3-standard-8") == "tdx-c3-standard-8-pd1"
    assert required_tdx_alternative("c3-standard-4") == "tdx-c3-standard-4-acpi3"
    assert required_tdx_alternative("c3-standard-8") == "tdx-c3-standard-8-acpi3-pd1"


def test_the_command_line_renders_a_release_of_both_shapes(tmp_path):
    pins, releases = _shared_inputs()
    pins_path = tmp_path / "pins.yaml"
    pins_path.write_text(yaml.safe_dump(pins, sort_keys=False))
    argv = ["--pins", str(pins_path), "--channel", CHANNEL]
    argv += [
        "--trust-set-fingerprint",
        FINGERPRINT,
        "--out",
        str(tmp_path / "pin-set.json"),
    ]
    for tee, release in releases.items():
        path = tmp_path / f"provenance.{tee}.json"
        path.write_bytes(json.dumps(release["provenance"]).encode())
        argv += [
            f"--{tee}-provenance",
            str(path),
            f"--{tee}-release-id",
            RELEASE_IDS[tee],
        ]
    for index, capture in enumerate(releases["sev-snp"]["captures"]):
        path = tmp_path / f"capture-{index}.json"
        path.write_bytes(json.dumps(capture).encode())
        argv += ["--sev-snp-capture", str(path)]
    assert main(argv) == 0
    document = json.loads((tmp_path / "pin-set.json").read_bytes())
    assert [
        [pin["machine_type"] for pin in release["pins"]]
        for release in document["releases"]
    ] == [SHARED_MACHINE_TYPES["tdx"], SHARED_MACHINE_TYPES["sev-snp"]]
