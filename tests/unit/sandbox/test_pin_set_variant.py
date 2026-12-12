"""The pin set renderer's variant release: the OpenShell variant's member image as its own release
beside its TEE's standard one, with the platform names its image adds and denies (exactly the
variant image's ``chutes_sandbox.openshell.release.DENIED_NAMES``).

The variant inputs are the committed TDX fixture's, re-labelled: the release provenance of an
image ``1.14.0-os1`` (its own image sha256, its 4-vCPU row ``cpu-gcp-tdx-1.14.0-os1-4vcpu``) and
the trust file's pin of that row.

* The variant release is rendered after every standard release, with ``sandbox_variant``, its
  one isolated pin and no ``lower_layers`` or ``oci_runtimes``; the statements stay per TEE.
* The standard half is byte-identical to the render without the variant (the committed fixture).
* Refused: an unknown variant, a TEE the variant does not name, a variant without its TEE's standard
  release, a release id that is not a UUID or is another release's, an image that is another
  release's, a ``member_version``, a shared row, a provenance signing ``sandbox_oci_runtimes``, a
  variant row named as the standard release's, a variant row without its trust-file pin,
  ``platform_names`` other than the variant image's denied names, and inputs out of form. A variant
  pin without the variant release is never rendered as a standard pin.
* The command line: ``--tdx-openshell-provenance`` and ``--tdx-openshell-release-id`` together
  (one alone exits 2 and writes nothing; the platform names are the variant image's); none renders
  the committed fixture's bytes.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest
import yaml
from chutes_sandbox.openshell import release as openshell_release
from render_pin_set import (
    PinSetError,
    dumps,
    main,
    render_pin_set,
    variant_platform_names,
)

REPO = Path(__file__).resolve().parents[3]
FIXTURES = REPO / "tests" / "fixtures"
STEM = "sandbox_pin_set_v2"
PIN_SET_BYTES = (FIXTURES / f"{STEM}.json").read_bytes()
PINS_PATH = FIXTURES / f"{STEM}.pins.yaml"
PINS = yaml.safe_load(PINS_PATH.read_text("utf-8"))
PROVENANCE_PATHS = {
    tee: FIXTURES / f"{STEM}.provenance.{tee}.json" for tee in ("tdx", "sev-snp")
}
CAPTURE_PATH = FIXTURES / f"{STEM}.capture.sev-snp.json"
CHANNEL = "vms-sbx"
RELEASE_IDS = {
    "tdx": "5a4d0b1e-2f6c-4e8a-9b3d-7c1e0f2a4b6d",
    "sev-snp": "8c2f6a1d-4b3e-4f7a-a6d9-0e1b2c3d4e5f",
}
FINGERPRINT = hashlib.sha256(b"chutes.sandbox-pin-set.v2 fixture trust set").hexdigest()
VARIANT_ID = "3e7b9c2a-6d41-4f08-b5a3-9c0d1e2f3a4b"
VARIANT_IMAGE = "0e" * 32
VARIANT_NAME = "cpu-gcp-tdx-1.14.0-os1-4vcpu"
# The names the variant's image adds to the stack's platform endpoints and denies.
PLATFORM_NAMES = ["telemetry.data.nvidia.com"]
STANDARD_NAME = "cpu-gcp-tdx-1.14.0-4vcpu"


def _provenance(tee: str) -> dict:
    return json.loads(PROVENANCE_PATHS[tee].read_bytes())


def _releases(tees=("tdx", "sev-snp")) -> dict:
    return {
        tee: {
            "release_id": RELEASE_IDS[tee],
            "provenance": _provenance(tee),
            "provenance_sha256": hashlib.sha256(
                PROVENANCE_PATHS[tee].read_bytes()
            ).hexdigest(),
            "captures": (
                [json.loads(CAPTURE_PATH.read_bytes())] if tee == "sev-snp" else []
            ),
        }
        for tee in tees
    }


def _variant_provenance() -> dict:
    document = _provenance("tdx")
    document["version"] = "1.14.0-os1"
    document["image"] = {"filename": "1.14.0-os1.qcow2", "sha256": VARIANT_IMAGE}
    (row,) = document["measurements"]
    row["name"] = VARIANT_NAME
    return document


def _variant_entry() -> dict:
    entry = copy.deepcopy(
        next(item for item in PINS["measurements"] if item["tee_type"] == "tdx")
    )
    entry["version"] = "1.14.0-os1-tdx-4vcpu"
    entry["image_sha256"] = VARIANT_IMAGE
    entry["image_measurement_names"] = [VARIANT_NAME]
    entry["hardware"][0]["name"] = VARIANT_NAME
    return entry


def _on_image(tee: str) -> tuple[dict, dict]:
    """The variant's provenance and trust pins with ``tee``'s standard release image (a variant
    release on another release's image)."""
    image = _provenance(tee)["image"]["sha256"]
    provenance = _variant_provenance()
    provenance["image"] = dict(provenance["image"], sha256=image)
    pins = _pins(variant=False)
    entry = _variant_entry()
    entry["image_sha256"] = image
    pins["measurements"].append(entry)
    return provenance, pins


def _variant_release(provenance=None) -> dict:
    provenance = _variant_provenance() if provenance is None else provenance
    return {
        "release_id": VARIANT_ID,
        "provenance": provenance,
        "provenance_sha256": hashlib.sha256(
            json.dumps(provenance, sort_keys=True).encode()
        ).hexdigest(),
        "captures": [],
        "platform_names": list(PLATFORM_NAMES),
    }


def _pins(tees=("tdx", "sev-snp"), variant=True) -> dict:
    pins = copy.deepcopy(PINS)
    pins["measurements"] = [
        entry for entry in pins["measurements"] if entry["tee_type"] in tees
    ]
    if variant:
        pins["measurements"].append(_variant_entry())
    return pins


def _render(pins=None, releases=None, variant_releases=None):
    return render_pin_set(
        _pins() if pins is None else pins,
        channel=CHANNEL,
        trust_set_fingerprint=FINGERPRINT,
        releases=_releases() if releases is None else releases,
        variant_releases=(
            {"openshell": {"tdx": _variant_release()}}
            if variant_releases is None
            else variant_releases
        ),
    )


def test_a_variant_release_is_rendered_after_the_standard_releases():
    document = _render()
    assert [
        (release["tee_type"], release.get("sandbox_variant"))
        for release in document["releases"]
    ] == [("tdx", None), ("sev-snp", None), ("tdx", "openshell")]
    variant = document["releases"][2]
    assert set(variant) == {
        "tee_type",
        "release_id",
        "image_sha256",
        "provenance_sha256",
        "pins",
        "sandbox_variant",
        "platform_names",
    }
    assert variant["platform_names"] == PLATFORM_NAMES
    assert all("platform_names" not in r for r in document["releases"][:2])
    assert (variant["release_id"], variant["image_sha256"]) == (
        VARIANT_ID,
        VARIANT_IMAGE,
    )
    assert variant["provenance_sha256"] == _variant_release()["provenance_sha256"]
    (pin,) = variant["pins"]
    assert pin["measurement_name"] == VARIANT_NAME
    assert pin["pin_version"] == "1.14.0-os1-tdx-4vcpu"
    assert (pin["machine_type"], pin["vcpus"], pin["memory_mib"]) == (
        "c3-standard-4",
        4,
        16384,
    )
    assert "lower_layers" not in pin and "oci_runtimes" not in pin
    standard_pin = document["releases"][0]["pins"][0]
    assert {
        k: v for k, v in pin.items() if k not in ("measurement_name", "pin_version")
    } == {
        k: v
        for k, v in standard_pin.items()
        if k not in ("measurement_name", "pin_version")
    }
    assert sorted(document["statements"]) == ["sev-snp", "tdx"]
    # TDX alone with its variant.
    alone = _render(pins=_pins(("tdx",)), releases=_releases(("tdx",)))
    assert [r.get("sandbox_variant") for r in alone["releases"]] == [None, "openshell"]
    assert sorted(alone["statements"]) == ["tdx"]


def test_the_standard_half_is_the_render_without_the_variant_byte_for_byte():
    document = _render()
    standard = dict(document, releases=document["releases"][:2])
    assert dumps(standard) == PIN_SET_BYTES
    plain = render_pin_set(
        _pins(variant=False),
        channel=CHANNEL,
        trust_set_fingerprint=FINGERPRINT,
        releases=_releases(),
    )
    assert dumps(plain) == PIN_SET_BYTES
    for empty in ({}, {"openshell": {}}):
        assert (
            dumps(
                render_pin_set(
                    _pins(variant=False),
                    channel=CHANNEL,
                    trust_set_fingerprint=FINGERPRINT,
                    releases=_releases(),
                    variant_releases=empty,
                )
            )
            == PIN_SET_BYTES
        )


def _with(change) -> dict:
    release = _variant_release()
    change(release)
    return {"openshell": {"tdx": release}}


def _shared_provenance() -> dict:
    provenance = _variant_provenance()
    row = copy.deepcopy(provenance["measurements"][0])
    row.update(name="cpu-gcp-tdx-1.14.0-os1-8vcpu-pd1", vcpus=8)
    provenance["measurements"].append(row)
    return provenance


def _standard_named_provenance() -> dict:
    provenance = _variant_provenance()
    provenance["measurements"][0]["name"] = STANDARD_NAME
    return provenance


def _gvisor_provenance() -> dict:
    provenance = _variant_provenance()
    provenance["sandbox_oci_runtimes"] = {"gvisor": {}}
    return provenance


@pytest.mark.parametrize(
    "variant_releases, releases, pins, message",
    [
        (
            {"gvisor": {"tdx": _variant_release()}},
            None,
            None,
            "'gvisor' is not a sandbox variant",
        ),
        (
            {"openshell": {"sev-snp": _variant_release()}},
            None,
            None,
            "the openshell variant has no sev-snp release",
        ),
        (
            {"openshell": {"tdx": _variant_release()}},
            _releases(("sev-snp",)),
            _pins(("sev-snp",)),
            "render the tdx release too",
        ),
        (
            _with(lambda r: r.update(release_id="not-a-uuid")),
            None,
            None,
            "the tdx openshell release_id \\(uuid\\)",
        ),
        (
            _with(lambda r: r.update(release_id=RELEASE_IDS["tdx"])),
            None,
            None,
            "the tdx openshell release_id is another release's",
        ),
        (
            _with(lambda r: r.update(release_id=RELEASE_IDS["sev-snp"])),
            None,
            None,
            "the tdx openshell release_id is another release's",
        ),
        (
            _with(lambda r: r.update(member_version=1)),
            None,
            None,
            "a variant release takes no member_version",
        ),
        (
            _with(lambda r: r.update(receipt_id="0" * 64)),
            None,
            None,
            "the tdx openshell release inputs are exactly",
        ),
        (
            {"openshell": {"tdx": _variant_release(_shared_provenance())}},
            None,
            None,
            "pins only the tdx isolated shape; its provenance has the shared row "
            "cpu-gcp-tdx-1.14.0-os1-8vcpu-pd1",
        ),
        (
            {"openshell": {"tdx": _variant_release(_gvisor_provenance())}},
            None,
            None,
            "signs sandbox_oci_runtimes: the variant has no gVisor runtime",
        ),
        # A variant row named as the standard release's measurement: the standard release is
        # left without its pin.
        (
            {"openshell": {"tdx": _variant_release(_standard_named_provenance())}},
            None,
            _pins(variant=False),
            "the trust file holds no pin of the tdx release provenance's row "
            + STANDARD_NAME,
        ),
        (
            None,
            None,
            _pins(variant=False),
            "the trust file holds no pin of the tdx openshell release provenance's row "
            + VARIANT_NAME,
        ),
        (
            {"openshell": {"tdx": _variant_release(_on_image("tdx")[0])}},
            None,
            _on_image("tdx")[1],
            "the tdx openshell release's image is another release's",
        ),
        (
            {"openshell": {"tdx": _variant_release(_on_image("sev-snp")[0])}},
            None,
            _on_image("sev-snp")[1],
            "the tdx openshell release's image is another release's",
        ),
        (["openshell"], None, None, "the variant releases are"),
        # Stated platform names are exactly the variant image's denied names.
        *(
            (
                _with(lambda r, names=names: r.update(platform_names=names)),
                None,
                None,
                "platform_names are exactly the variant image's denied names",
            )
            for names in (
                [],
                ["z.example"],
                ["z.example", *PLATFORM_NAMES],
                [*PLATFORM_NAMES, *PLATFORM_NAMES],
                ["Telemetry.Data.Nvidia.Com"],
                PLATFORM_NAMES[0],
                [None],
            )
        ),
        ({"openshell": ["tdx"]}, None, None, "the openshell releases are"),
    ],
)
def test_a_variant_release_out_of_rule_is_refused(
    variant_releases, releases, pins, message
):
    with pytest.raises(PinSetError, match=message):
        _render(pins=pins, releases=releases, variant_releases=variant_releases)


def test_the_platform_names_are_the_variant_images_denied_names():
    assert variant_platform_names("openshell") == sorted(openshell_release.DENIED_NAMES)
    assert PLATFORM_NAMES == sorted(openshell_release.DENIED_NAMES)
    # A release input that does not state them renders them; one that states them in another
    # order renders them sorted.
    for change in (
        lambda r: r.pop("platform_names"),
        lambda r: r.update(platform_names=tuple(reversed(PLATFORM_NAMES))),
    ):
        variant = _render(variant_releases=_with(change))["releases"][2]
        assert variant["platform_names"] == sorted(openshell_release.DENIED_NAMES)


def test_a_variant_pin_without_its_release_is_never_a_standard_pin():
    with pytest.raises(
        PinSetError, match="the tdx pin's image is not its release provenance's"
    ):
        render_pin_set(
            _pins(),
            channel=CHANNEL,
            trust_set_fingerprint=FINGERPRINT,
            releases=_releases(),
        )


def _argv(out: Path, *extra: str) -> list[str]:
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
    for tee in ("tdx", "sev-snp"):
        argv += [
            f"--{tee}-provenance",
            str(PROVENANCE_PATHS[tee]),
            f"--{tee}-release-id",
            RELEASE_IDS[tee],
        ]
    return argv + ["--sev-snp-capture", str(CAPTURE_PATH), *extra]


def test_the_command_line_takes_the_variant_release_with_both_flags(tmp_path, capsys):
    provenance = tmp_path / "variant.provenance.json"
    provenance.write_text(json.dumps(_variant_provenance(), indent=1))
    pins = tmp_path / "pins.yaml"
    pins.write_text(yaml.safe_dump(_pins(), sort_keys=False))
    out = tmp_path / "pin-set.json"
    argv = _argv(out, "--tdx-openshell-provenance", str(provenance))
    argv[argv.index("--pins") + 1] = str(pins)
    assert main([*argv, "--tdx-openshell-release-id", VARIANT_ID]) == 0
    document = json.loads(out.read_bytes())
    variant = document["releases"][2]
    assert variant["sandbox_variant"] == "openshell"
    assert variant["platform_names"] == sorted(openshell_release.DENIED_NAMES)
    assert variant["release_id"] == VARIANT_ID
    assert (
        variant["provenance_sha256"]
        == hashlib.sha256(provenance.read_bytes()).hexdigest()
    )
    assert dumps(dict(document, releases=document["releases"][:2])) == PIN_SET_BYTES
    # One flag alone: exit 2, no file.
    for alone in (
        ["--tdx-openshell-provenance", str(provenance)],
        ["--tdx-openshell-release-id", VARIANT_ID],
    ):
        refused = tmp_path / "refused.json"
        argv = _argv(refused, *alone)
        argv[argv.index("--pins") + 1] = str(pins)
        capsys.readouterr()
        assert main(argv) == 2
        assert "name the tdx openshell release together" in capsys.readouterr().err
        assert not refused.exists()
    # The platform names come from the variant image alone: the command line has no flag for them.
    capsys.readouterr()
    with pytest.raises(SystemExit) as exited:
        main(
            [
                *_argv(tmp_path / "flag.json", "--tdx-openshell-provenance", str(provenance)),
                "--tdx-openshell-release-id",
                VARIANT_ID,
                "--tdx-openshell-platform-name",
                "z.example",
            ]
        )
    assert exited.value.code == 2
    assert "unrecognized arguments: --tdx-openshell-platform-name" in capsys.readouterr().err
    assert not (tmp_path / "flag.json").exists()
    # Neither: the committed fixture's bytes.
    plain = tmp_path / "plain.json"
    assert main(_argv(plain)) == 0
    assert plain.read_bytes() == PIN_SET_BYTES
