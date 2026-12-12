#!/usr/bin/env python3
"""Build-time check: every module stage 0 and the owner OS need is in the stage-0 kernel's tree.

The owner OS binds the same tree read-only, so a missing module would fail its first boot or Docker. A
module is present when ``modules.builtin`` names it, or ``modules.dep`` names it and its file is a
regular, non-empty file under ``usr/lib/modules/<release>``; ``-`` reads as ``_`` (modprobe's rule).

Usage: owner-vm-stage0-kernel-modules.py --release RELEASE [--root /] MODULE...
Exit 0 with one summary line, or 1 with one line per missing module.
"""

from __future__ import annotations

import argparse
import os
import stat
import sys
from pathlib import Path

SUFFIXES = (".ko.zst", ".ko.xz", ".ko.gz", ".ko")


def normalized(name: str) -> str:
    return name.replace("-", "_")


def module_name(entry: str) -> str:
    name = entry.strip().rsplit("/", 1)[-1]
    for suffix in SUFFIXES:
        if name.endswith(suffix):
            return normalized(name[: -len(suffix)])
    return normalized(name)


def module_index(root: Path, release: str) -> tuple[set, dict]:
    """``(builtin names, {loadable name: its path under the release directory})``."""
    base = root / "usr/lib/modules" / release
    builtin, loadable = set(), {}
    builtin_index = base / "modules.builtin"
    if builtin_index.is_file():
        for line in builtin_index.read_text(encoding="utf-8").splitlines():
            if line.strip():
                builtin.add(module_name(line))
    dep_index = base / "modules.dep"
    if dep_index.is_file():
        for line in dep_index.read_text(encoding="utf-8").splitlines():
            entry = line.split(":", 1)[0].strip()
            if entry:
                loadable[module_name(entry)] = entry
    return builtin, loadable


def missing(root: Path, release: str, wanted) -> list:
    base = root / "usr/lib/modules" / release
    if not (base / "modules.dep").is_file():
        return [
            f"{release}: no modules.dep (the kernel's module tree is not installed)"
        ]
    builtin, loadable = module_index(root, release)
    problems = []
    for module in wanted:
        name = normalized(module)
        if name in builtin:
            continue
        if name not in loadable:
            problems.append(
                f"{module}: neither built into {release} nor in its modules.dep"
            )
            continue
        path = base / loadable[name]
        try:
            info = os.lstat(path)
        except OSError:
            problems.append(
                f"{module}: modules.dep names {loadable[name]}, which is absent"
            )
            continue
        if not stat.S_ISREG(info.st_mode) or info.st_size == 0:
            problems.append(
                f"{module}: {loadable[name]} is not a non-empty regular file"
            )
    return problems


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", required=True)
    parser.add_argument("--root", type=Path, default=Path("/"))
    parser.add_argument("modules", nargs="+")
    args = parser.parse_args(argv)
    problems = missing(args.root, args.release, args.modules)
    for line in problems:
        print(f"owner-vm-stage0 kernel modules: {line}", file=sys.stderr)
    if problems:
        return 1
    print(
        f"owner-vm-stage0 kernel modules: {len(args.modules)} required, all present in {args.release}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
