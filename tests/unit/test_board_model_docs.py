"""The emulated board's documentation names every removal the board record lists.

``docs/host-launch.md`` carries the passage once, under ``## The emulated board``; every
``-machine`` option and ``-global`` the committed record removes a device by is named there, so the
record and the passage move together.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "host-launch.md"
RECORD = ROOT / "host-tools" / "scripts" / "chutes" / "guest" / "board-model.26.04.json"
HEADING = "## The emulated board"


def _section(text: str, heading: str) -> str:
    start = text.index(f"\n{heading}\n") + 1
    following = re.search(r"\n## ", text[start + len(heading) :])
    return (
        text[start:]
        if following is None
        else text[start : start + len(heading) + following.start()]
    )


def _record_removals() -> list[str]:
    record = json.loads(RECORD.read_text(encoding="utf-8"))
    return [*record["machine_options"], *record["globals"]]


def test_the_board_passage_names_every_removal_the_record_lists():
    text = DOC.read_text(encoding="utf-8")
    assert re.findall(r"^## .*$", text, flags=re.MULTILINE).count(HEADING) == 1
    section = _section(text, HEADING)
    removals = _record_removals()
    assert removals
    for removal in removals:
        assert f"`{removal}`" in section, removal
