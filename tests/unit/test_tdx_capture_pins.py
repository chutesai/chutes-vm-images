import importlib.util
import json
from pathlib import Path

import pytest
import yaml  # type: ignore[import-untyped]

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "guest-tools/scripts/tdx-capture-pins.py"
VCPU_SIZES = (1, 2, 4, 8)
IMAGE_SHA256 = "a" * 64


def _load_script():
    spec = importlib.util.spec_from_file_location("tdx_capture_pins", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


pins_script = _load_script()


def _capture_document(*, role="cpu", order=VCPU_SIZES, version="1.8.0"):
    hex_digits = "123456789ABCDEF"
    measurements = []
    for index, vcpus in enumerate(VCPU_SIZES):
        measurements.append(
            {
                "name": f"{role}-baremetal-tdx-{version}-{vcpus}vcpu",
                "vcpus": vcpus,
                "values": {
                    "mrtd": hex_digits[index] * 96,
                    "boot_rtmrs": {
                        f"rtmr{rtmr}": hex_digits[4 + rtmr] * 96 for rtmr in range(4)
                    },
                    "runtime_rtmrs": {
                        f"rtmr{rtmr}": hex_digits[8 + rtmr] * 96 for rtmr in range(4)
                    },
                },
            }
        )
    by_vcpus = {entry["vcpus"]: entry for entry in measurements}
    return {"measurements": [by_vcpus[vcpus] for vcpus in order]}


def _write_capture(tmp_path, document):
    path = tmp_path / "captured-measurements.json"
    path.write_text(json.dumps(document))
    return path


@pytest.mark.parametrize(
    ("role", "debug"),
    [
        ("cpu", False),
        ("storage", True),
    ],
)
def test_renders_deterministic_deployed_flat_tdx_matrix(tmp_path, role, debug):
    capture_path = _write_capture(
        tmp_path, _capture_document(role=role, order=VCPU_SIZES)
    )
    entries = pins_script.build_flat_pin_entries(
        capture_path,
        role=role,
        provider="bare-metal",
        tee_type="tdx",
        version="1.8.0",
        image_sha256=IMAGE_SHA256,
        debug=debug,
    )
    rendered = pins_script.render_flat_pin_entries(entries)
    rebuilt = pins_script.build_flat_pin_entries(
        capture_path,
        role=role,
        provider="bare-metal",
        tee_type="tdx",
        version="1.8.0",
        image_sha256=IMAGE_SHA256,
        debug=debug,
    )

    assert rendered == pins_script.render_flat_pin_entries(rebuilt)
    role_component = "-storage" if role == "storage" else ""
    assert [entry["version"] for entry in entries] == [
        f"1.8.0{role_component}-tdx-{vcpus}vcpu" for vcpus in VCPU_SIZES
    ]
    expected_names = [f"{role}-baremetal-tdx-1.8.0-{vcpus}vcpu" for vcpus in VCPU_SIZES]
    assert [entry["name"] for entry in entries] == expected_names
    assert all(entry["image_measurement_names"] == expected_names for entry in entries)
    assert all(entry["provider"] == "bare-metal" for entry in entries)
    assert all(entry["tee_type"] == "tdx" for entry in entries)
    assert all(entry["debug"] is debug for entry in entries)
    assert all(entry["expected_gpus"] == [] for entry in entries)
    assert all(entry["gpu_count"] == 0 for entry in entries)
    assert entries[0]["mrtd"] == "1" * 96
    assert entries[0]["boot_rtmrs"] == {
        f"rtmr{rtmr}": "123456789ABCDEF"[4 + rtmr] * 96 for rtmr in range(4)
    }
    assert entries[0]["runtime_rtmrs"] == {
        f"rtmr{rtmr}": "123456789ABCDEF"[8 + rtmr] * 96 for rtmr in range(4)
    }
    assert all(
        list(entry["boot_rtmrs"]) == [f"rtmr{i}" for i in range(4)] for entry in entries
    )
    assert all(
        list(entry["runtime_rtmrs"]) == [f"rtmr{i}" for i in range(4)]
        for entry in entries
    )
    assert yaml.safe_load(f"measurements:\n{rendered}") == {"measurements": entries}


def test_cli_emits_only_the_yaml_fragment(tmp_path, capsys):
    capture_path = _write_capture(tmp_path, _capture_document())

    result = pins_script.main(
        [
            "tdx-capture-pins.py",
            "--captured-measurements",
            str(capture_path),
            "--role",
            "cpu",
            "--provider",
            "bare-metal",
            "--tee-type",
            "tdx",
            "--version",
            "1.8.0",
            "--image-sha256",
            IMAGE_SHA256,
            "--debug",
            "false",
        ]
    )

    output = capsys.readouterr().out
    assert result == 0
    assert output.startswith('  - version: "1.8.0-tdx-1vcpu"\n')
    assert output.endswith("    gpu_count: 0\n")
    assert len(yaml.safe_load(f"measurements:\n{output}")["measurements"]) == 4


def test_rejects_malformed_or_missing_tdx_values(tmp_path):
    malformed = _capture_document()
    malformed["measurements"][0]["values"]["runtime_rtmrs"]["rtmr3"] = "Z" * 96
    malformed_path = _write_capture(tmp_path, malformed)
    with pytest.raises(ValueError, match="values must be 96 hex characters"):
        pins_script.build_flat_pin_entries(
            malformed_path,
            role="cpu",
            provider="bare-metal",
            tee_type="tdx",
            version="1.8.0",
            image_sha256=IMAGE_SHA256,
            debug=False,
        )

    missing = _capture_document()
    del missing["measurements"][0]["values"]["mrtd"]
    missing_path = _write_capture(tmp_path, missing)
    with pytest.raises(ValueError, match="must contain exactly mrtd"):
        pins_script.build_flat_pin_entries(
            missing_path,
            role="cpu",
            provider="bare-metal",
            tee_type="tdx",
            version="1.8.0",
            image_sha256=IMAGE_SHA256,
            debug=False,
        )


def test_rejects_missing_duplicate_and_out_of_order_classes(tmp_path):
    missing = _capture_document()
    missing["measurements"].pop()
    with pytest.raises(ValueError, match="do not exactly match required classes"):
        pins_script.build_flat_pin_entries(
            _write_capture(tmp_path, missing),
            role="cpu",
            provider="bare-metal",
            tee_type="tdx",
            version="1.8.0",
            image_sha256=IMAGE_SHA256,
            debug=False,
        )

    duplicate = _capture_document()
    duplicate["measurements"][-1] = duplicate["measurements"][-2]
    with pytest.raises(ValueError, match="invalid or duplicated"):
        pins_script.build_flat_pin_entries(
            _write_capture(tmp_path, duplicate),
            role="cpu",
            provider="bare-metal",
            tee_type="tdx",
            version="1.8.0",
            image_sha256=IMAGE_SHA256,
            debug=False,
        )

    out_of_order = _capture_document(order=(2, 1, 4, 8))
    with pytest.raises(ValueError, match="classes/order"):
        pins_script.build_flat_pin_entries(
            _write_capture(tmp_path, out_of_order),
            role="cpu",
            provider="bare-metal",
            tee_type="tdx",
            version="1.8.0",
            image_sha256=IMAGE_SHA256,
            debug=False,
        )


def test_rejects_case_colliding_rtmr_keys(tmp_path):
    capture = _capture_document()
    boot_rtmrs = capture["measurements"][0]["values"]["boot_rtmrs"]
    boot_rtmrs["RTMR0"] = boot_rtmrs["rtmr0"]

    with pytest.raises(ValueError, match="duplicate RTMR0"):
        pins_script.build_flat_pin_entries(
            _write_capture(tmp_path, capture),
            role="cpu",
            provider="bare-metal",
            tee_type="tdx",
            version="1.8.0",
            image_sha256=IMAGE_SHA256,
            debug=False,
        )


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("role", "chute", "role must be cpu, storage, or gpu"),
        ("provider", "gcp", "provider must be bare-metal"),
        ("tee_type", "sev-snp", "tee_type must be tdx"),
        ("version", "1.8 0", "version is missing or invalid"),
        ("version", "+vms1", "version is missing or invalid"),
        ("image_sha256", "A" * 64, "64 lowercase hex"),
        ("debug", "false", "explicit boolean"),
    ],
)
def test_rejects_invalid_pin_metadata(tmp_path, field, value, message):
    arguments = {
        "role": "cpu",
        "provider": "bare-metal",
        "tee_type": "tdx",
        "version": "1.8.0",
        "image_sha256": IMAGE_SHA256,
        "debug": False,
    }
    arguments[field] = value

    with pytest.raises(ValueError, match=message):
        pins_script.build_flat_pin_entries(
            _write_capture(tmp_path, _capture_document()), **arguments
        )


def test_rejects_capture_name_metadata_mismatch(tmp_path):
    capture = _capture_document()
    capture["measurements"][2]["name"] = "storage-baremetal-tdx-1.8.0-4vcpu"

    with pytest.raises(ValueError, match="does not encode the selected role"):
        pins_script.build_flat_pin_entries(
            _write_capture(tmp_path, capture),
            role="cpu",
            provider="bare-metal",
            tee_type="tdx",
            version="1.8.0",
            image_sha256=IMAGE_SHA256,
            debug=False,
        )


@pytest.mark.parametrize("role", ["cpu", "storage"])
def test_renders_a_site_release_label(tmp_path, role):
    """The version is the provenance's grammar, so a site release label such as
    1.14.0+vms1 renders the cpu and storage rows (their names and pin versions carry it).
    """
    label = "1.14.0+vms1"
    entries = pins_script.build_flat_pin_entries(
        _write_capture(tmp_path, _capture_document(role=role, version=label)),
        role=role,
        provider="bare-metal",
        tee_type="tdx",
        version=label,
        image_sha256=IMAGE_SHA256,
        debug=False,
    )
    role_component = "-storage" if role == "storage" else ""
    assert [entry["name"] for entry in entries] == [
        f"{role}-baremetal-tdx-{label}-{vcpus}vcpu" for vcpus in VCPU_SIZES
    ]
    assert [entry["version"] for entry in entries] == [
        f"{label}{role_component}-tdx-{vcpus}vcpu" for vcpus in VCPU_SIZES
    ]
