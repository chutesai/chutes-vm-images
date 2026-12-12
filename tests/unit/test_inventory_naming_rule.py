"""One rule tells site inventories from generic ones: an inventory's name carries ``-vms`` exactly
when it bakes the site's values (the site validator's managed-control URL)."""

from pathlib import Path

import yaml

GUEST = Path(__file__).resolve().parents[2] / "ansible/guest"


def _vars(path: Path) -> dict:
    document = yaml.safe_load(path.read_text())
    merged = dict(document["all"].get("vars") or {})
    for group in (document["all"].get("children") or {}).values():
        merged.update((group or {}).get("vars") or {})
        for host in ((group or {}).get("hosts") or {}).values():
            merged.update(host or {})
    return merged


def test_the_vms_marker_names_exactly_the_site_inventories():
    inventories = sorted(GUEST.glob("inventory.*.yml"))
    assert len(inventories) >= 20
    for path in inventories:
        site = "-vms" in path.name
        values = _vars(path)
        assert site == bool(values.get("chutes_managed_control_url")), path.name
