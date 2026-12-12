"""The board record (``chutes.board-model.v1``).

The minimal emulated board every managed launch class and every predictor shape boots:
``host-tools/scripts/chutes/guest/board-model.26.04.json`` names five machine
options and two ``-global`` lines and records every board device of the board's device list as
removed (with the option or global that removes it and its binding), kept (with its reason)
or absent (with what keeps it absent). ``chutes.guest.machine`` loads and validates it at
import; its grammar refusals are driven through ``load_board_model(<scratch copy>)``, the
module's one seam.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pytest
from chutes.guest import machine
from chutes.guest.machine import BoardModelError, load_board_model
from chutes.host.profiles import UBUNTU_2604_QEMU_VERSION

ROOT = Path(__file__).resolve().parents[2]
RECORD = ROOT / "host-tools/scripts/chutes/guest/board-model.26.04.json"
TDX_CONTRACT = ROOT / "host-tools/scripts/chutes/guest/tdx-launch-profiles.json"
MACHINE_OPTIONS = ["hpet=off", "pit=off", "sata=off", "smbus=off", "vmport=off"]
GLOBALS = ["ICH9-LPC.enable_tco=off", "apic-common.vapic=off"]
# Every board device id and its status: removed (with its by), kept, absent.
STATUS = {
    "B1": "kept",
    "B2": "kept",
    "B3": "kept",
    "B4": "kept",
    "B5": "kept",
    "B6": "kept",
    "B7": "kept",
    "B8": "kept",
    "B9": "kept",
    "B10": "removed",
    "B11": "kept",
    "B12": "kept",
    "B13": "kept",
    "B14": "kept",
    "B15": "removed",
    "B16": "removed",
    "B17": "removed",
    "B18": "kept",
    "B19": "kept",
    "B20": "kept",
    "B21": "removed",
    "B22": "removed",
    "B23": "absent",
    "B24": "removed",
    "B25": "kept",
    "B26": "kept",
    "B27": "absent",
    "B28": "kept",
    "B29": "kept",
}
REMOVED_BY = {
    "B10": "ICH9-LPC.enable_tco=off",
    "B15": "hpet=off",
    "B16": "pit=off",
    "B17": "pit=off",
    "B21": "sata=off",
    "B22": "smbus=off",
    "B24": "apic-common.vapic=off",
}
# The removals bound only by configuration leave no ACPI table trace (the PIT and its speaker,
# the TCO watchdog, kvmvapic) or are bus-0 PCI functions a modified VMM can present undescribed
# (the AHCI and the SMBus). The HPET's table and DSDT object are measured (TDX RTMR0) or checked
# (the SEV-SNP firmware), and a forced HPET is refused.
NO_TABLE_TRACE = {"B10", "B16", "B17", "B24"}
PCI_FUNCTIONS = {"B21", "B22"}


def _record() -> dict:
    return json.loads(RECORD.read_text())


def test_the_committed_record_is_the_board_model():
    record = _record()
    assert set(record) == {
        "schema",
        "version",
        "qemu",
        "machine_options",
        "globals",
        "devices",
    }
    assert record["schema"] == "chutes.board-model.v1" and record["version"] == 1
    assert record["machine_options"] == MACHINE_OPTIONS
    assert record["globals"] == GLOBALS
    assert not any("acpi-pci-hotplug" in value for value in record["globals"])
    devices = {device["id"]: device for device in record["devices"]}
    assert [device["id"] for device in record["devices"]] == list(STATUS)
    assert {key: value["status"] for key, value in devices.items()} == STATUS
    for key, by in REMOVED_BY.items():
        assert devices[key]["by"] == by, key
    assert devices["B23"]["by"] == "vmport=off"
    # B14 stays: its presence keeps native PCIe hot-plug withheld in PCI0._OSC.
    assert "_OSC" in devices["B14"]["reason"]
    assert "hot-plug" in devices["B14"]["reason"]
    model = machine.board_model()
    assert model.record == record
    assert model.sha256 == hashlib.sha256(RECORD.read_bytes()).hexdigest()
    assert machine.BOARD_MACHINE_OPTIONS == tuple(MACHINE_OPTIONS)
    assert machine.BOARD_GLOBALS == tuple(GLOBALS)


def test_the_record_pins_the_l0_qemu():
    record = _record()
    assert record["qemu"] == {
        "package": "qemu-system-x86",
        "package_version": UBUNTU_2604_QEMU_VERSION,
        "machine_family": "pc-q35",
    }
    tdx = json.loads(TDX_CONTRACT.read_text())
    assert tdx["qemu"]["package_version"] == record["qemu"]["package_version"]


def test_only_the_hpet_is_bound_by_the_tables_and_the_kernel():
    devices = {device["id"]: device for device in _record()["devices"]}
    bindings = {
        key: device["binding"]
        for key, device in devices.items()
        if device["status"] == "removed"
    }
    assert {key for key, value in bindings.items() if value == "tables+kernel"} == {
        "B15"
    }
    configuration = {key for key, value in bindings.items() if value == "configuration"}
    assert configuration == NO_TABLE_TRACE | PCI_FUNCTIONS


def _scratch(tmp_path: Path, document: object, raw: bytes | None = None) -> Path:
    path = tmp_path / "board-model.26.04.json"
    path.write_bytes(raw if raw is not None else json.dumps(document).encode())
    return path


def _mutations():
    record = _record()

    def mutated(change):
        document = copy.deepcopy(record)
        change(document)
        return document

    def device(document, key):
        return next(item for item in document["devices"] if item["id"] == key)

    yield "unknown key", mutated(lambda d: d.update(extra=1))
    yield "missing key", mutated(lambda d: d.pop("globals"))
    yield "hpet=on", mutated(lambda d: d["machine_options"].__setitem__(0, "hpet=on"))
    yield "usb=on", mutated(lambda d: d["machine_options"].append("usb=on"))
    yield "pic=off", mutated(lambda d: d["machine_options"].append("pic=off"))
    yield "hot-plug global", mutated(
        lambda d: d["globals"].append(
            "ICH9-LPC.acpi-pci-hotplug-with-bridge-support=off"
        )
    )
    yield "foreign global", mutated(lambda d: d["globals"].append("isa-pit.x=1"))
    yield "duplicate option", mutated(lambda d: d["machine_options"].append("hpet=off"))
    yield "duplicate global", mutated(
        lambda d: d["globals"].insert(1, "ICH9-LPC.enable_tco=off")
    )
    yield "reordered options", mutated(lambda d: d["machine_options"].reverse())
    yield "reordered globals", mutated(lambda d: d["globals"].reverse())
    yield "removed without by", mutated(lambda d: device(d, "B16").pop("by"))
    yield "removed without binding", mutated(lambda d: device(d, "B21").pop("binding"))
    yield "kept without reason", mutated(lambda d: device(d, "B4").pop("reason"))
    yield "kept with an empty reason", mutated(
        lambda d: device(d, "B14").update(reason=" ")
    )
    yield "absent without by", mutated(lambda d: device(d, "B27").pop("by"))
    yield "a by the record does not carry", mutated(
        lambda d: device(d, "B16").update(by="usb=off")
    )
    yield "binding outside the two", mutated(
        lambda d: device(d, "B21").update(binding="tables")
    )
    yield "tables+kernel off the HPET", mutated(
        lambda d: device(d, "B21").update(binding="tables+kernel")
    )
    yield "a knob no device names", mutated(
        lambda d: d.update(
            devices=[item for item in d["devices"] if item["id"] not in {"B21"}]
        )
    )
    yield "duplicate device id", mutated(
        lambda d: d["devices"].append(copy.deepcopy(d["devices"][0]))
    )
    yield "unknown status", mutated(lambda d: device(d, "B1").update(status="gone"))
    yield "wrong schema", mutated(lambda d: d.update(schema="chutes.board-model.v2"))
    yield "wrong qemu package", mutated(lambda d: d["qemu"].update(package="qemu-kvm"))


@pytest.mark.parametrize(
    ("label", "document"), list(_mutations()), ids=[label for label, _ in _mutations()]
)
def test_each_grammar_defect_refuses_at_load(tmp_path, label, document):
    with pytest.raises(BoardModelError):
        load_board_model(_scratch(tmp_path, document))


def test_an_unreadable_record_refuses_at_load(tmp_path):
    with pytest.raises(BoardModelError, match="does not load"):
        load_board_model(_scratch(tmp_path, None, raw=b"{not json"))
    with pytest.raises(BoardModelError, match="does not load"):
        load_board_model(tmp_path / "absent.json")
    # The committed record loads through the same seam.
    assert load_board_model(RECORD).machine_options == tuple(MACHINE_OPTIONS)


def test_the_import_itself_fails_beside_a_malformed_record(tmp_path, monkeypatch):
    # A scratch copy of the module beside a malformed record: the import fails, so no
    # builder ever runs with an unvalidated board.
    module = tmp_path / "machine.py"
    shutil.copyfile(machine.__file__, module)
    record = _record()
    record["globals"] = ["ICH9-LPC.acpi-pci-hotplug-with-bridge-support=off"]
    (tmp_path / "board-model.26.04.json").write_text(json.dumps(record))
    spec = importlib.util.spec_from_file_location("scratch_machine", module)
    scratch = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    # Registered like an imported module (its dataclasses resolve their own module).
    monkeypatch.setitem(sys.modules, "scratch_machine", scratch)
    with pytest.raises(ValueError, match="outside the closed allowlist"):
        spec.loader.exec_module(scratch)
    assert not hasattr(scratch, "BOARD_GLOBALS")
    assert not hasattr(scratch, "machine_option")
