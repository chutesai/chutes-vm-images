"""The GPU guide's HGX sub-baseboard section.

``docs/tee-gpu-vm-guide.md`` carries exactly one "HGX sub-baseboard placements" section, after
the SEV-SNP section. It states that the H200 ``spt`` tile ``h200-8gpu-spt`` is the active profile
and that every other sub-baseboard profile (``fabric_tenancy`` ``spt`` or ``partitioned``) is
``inactive`` and refused by the host launcher, which holds only while the committed contract says
so.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GUIDE = ROOT / "docs" / "tee-gpu-vm-guide.md"
CONTRACT = (
    ROOT / "host-tools" / "scripts" / "chutes" / "guest" / "gpu-platform-launch-profiles.json"
)
HEADING = "## HGX sub-baseboard placements"


def _section() -> str:
    text = GUIDE.read_text(encoding="utf-8")
    assert text.count(f"\n{HEADING}\n") == 1
    assert text.index(f"\n{HEADING}\n") > text.index("\n## SEV-SNP GPU placements\n")
    rest = text[text.index(f"\n{HEADING}\n") + 1 :]
    following = re.search(r"\n## ", rest[len(HEADING) :])
    section = rest if following is None else rest[: len(HEADING) + following.start()]
    return " ".join(section.split())


def test_the_section_states_the_active_spt_tile_and_refuses_the_others():
    section = _section()
    assert "single-GPU `spt` tiles of H200, B200 and B300" in section
    assert "Blackwell `partitioned` 2-, 4- and 8-GPU partitions" in section
    assert "`h200-8gpu-spt` is active in the committed contract" in section
    assert (
        "All the others are `inactive`: the host launcher refuses a launch on them."
        in section
    )


def test_every_other_sub_baseboard_profile_of_the_contract_is_inactive():
    profiles = json.loads(CONTRACT.read_text(encoding="utf-8"))["profiles"]
    tenancy = {
        profile["profile_id"]: (profile["fabric_tenancy"], profile["status"])
        for profile in profiles
        if "fabric_tenancy" in profile
    }
    assert {name for name, (kind, _) in tenancy.items() if kind == "spt"} == {
        "h200-8gpu-spt",
        "b200-8gpu-spt",
        "b300-8gpu-spt",
    }
    assert {name for name, (kind, _) in tenancy.items() if kind == "partitioned"} == {
        "b200-8gpu-part",
        "b300-8gpu-part",
    }
    assert {name for name, (_, status) in tenancy.items() if status == "active"} == {
        "h200-8gpu-spt"
    }
