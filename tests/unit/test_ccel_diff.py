import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "guest-tools/scripts/ccel-diff.py"
spec = importlib.util.spec_from_file_location("ccel_diff_fixture", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_reports_first_changed_acpi_event():
    event = {
        "rtmr": 0,
        "digest": "a" * 96,
        "event_type": "ACPI",
        "origin": "QEMU NUMA topology",
    }
    left = {"events": [event, event]}
    right = {"events": [event, {**event, "digest": "b" * 96}]}
    result = module.first_difference(left, right)
    assert result["index"] == 1
    assert result["captured"]["origin"] == "QEMU NUMA topology"
    assert result["matched"] is False
    assert module.first_difference(left, left)["matched"] is True
