#!/usr/bin/env python3
"""Select stage 0's quoted PCRs in a staged copy of the shared vTPM quoter source.

Replaces the one literal ``PCRs: []int{0, 1, 2, 3, 4, 5, 6, 7, 8, 9}`` of the staged ``main.go`` (refused
unless it occurs exactly once) with the stage-0 list: non-empty, ascending, distinct, within PCR0-23,
including PCR0, PCR4/7/8/9 and PCR15 (the ownership binding).

Usage: owner-vm-stage0-quoter-pcrs.py --main-go PATH --pcrs 0,1,2,3,4,5,6,7,8,9,15
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

DEFAULT_SELECTION = "PCRs: []int{0, 1, 2, 3, 4, 5, 6, 7, 8, 9}"
REQUIRED = (0, 4, 7, 8, 9, 15)
MAX_PCR = 23


class SelectionError(ValueError):
    pass


def parse_pcrs(text: str) -> list:
    """The stage-0 list: non-empty, ascending, distinct, 0-23, with PCR0, 4, 7, 8, 9 and 15."""
    if not text:
        raise SelectionError("the PCR list is empty")
    pcrs = []
    for field in text.split(","):
        if not field.isdigit() or str(int(field)) != field:
            raise SelectionError(f"not a PCR index: {field!r}")
        index = int(field)
        if index > MAX_PCR:
            raise SelectionError(f"PCR{index} is out of range (0-{MAX_PCR})")
        pcrs.append(index)
    if pcrs != sorted(set(pcrs)):
        raise SelectionError("the PCR list is not ascending and distinct")
    missing = [index for index in REQUIRED if index not in pcrs]
    if missing:
        raise SelectionError(
            "the PCR list omits " + ", ".join(f"PCR{index}" for index in missing)
        )
    return pcrs


def select(source: str, pcrs: list) -> str:
    """``source`` with its one default selection replaced by ``pcrs``."""
    count = source.count(DEFAULT_SELECTION)
    if count != 1:
        raise SelectionError(
            f"the quoter source names the PCR0-9 selection {count} times, not exactly once"
        )
    return source.replace(
        DEFAULT_SELECTION, "PCRs: []int{" + ", ".join(str(i) for i in pcrs) + "}"
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--main-go", type=Path, required=True)
    parser.add_argument("--pcrs", required=True)
    args = parser.parse_args(argv)
    try:
        pcrs = parse_pcrs(args.pcrs)
        edited = select(args.main_go.read_text(encoding="utf-8"), pcrs)
    except (SelectionError, OSError) as exc:
        print(f"owner-vm-stage0 quoter: {exc}", file=sys.stderr)
        return 1
    temporary = args.main_go.with_name(args.main_go.name + ".tmp")
    temporary.write_text(edited, encoding="utf-8")
    os.chmod(temporary, args.main_go.stat().st_mode & 0o777)
    os.replace(temporary, args.main_go)
    print(f"owner-vm-stage0 quoter: PCRs {','.join(str(i) for i in pcrs)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
