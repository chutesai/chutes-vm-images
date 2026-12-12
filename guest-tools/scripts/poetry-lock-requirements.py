#!/usr/bin/env python3
"""Render hash-locked main dependencies from a Poetry 2 lock file for pip."""

from __future__ import annotations

import argparse
import tomllib
from pathlib import Path
from typing import Any


def render_requirements(lock: dict[str, Any]) -> str:
    rendered: list[str] = []
    for package in lock.get("package", []):
        groups = package.get("groups", [])
        if "main" not in groups or package.get("optional", False):
            continue
        if package.get("source", {}).get("type") == "directory":
            continue

        markers = package.get("markers")
        if isinstance(markers, dict):
            markers = markers.get("main")
        requirement = f"{package['name']}=={package['version']}"
        if markers:
            requirement += f"; {markers}"

        hashes = sorted(
            {
                entry["hash"]
                for entry in package.get("files", [])
                if isinstance(entry, dict) and entry.get("hash")
            }
        )
        if not hashes:
            raise ValueError(
                f"locked registry package has no hashes: {package['name']}"
            )
        rendered.append(
            requirement
            + " \\\n"
            + " \\\n".join(f"    --hash={digest}" for digest in hashes)
        )
    return "\n\n".join(rendered) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("lock_file", type=Path)
    parser.add_argument("output_file", type=Path)
    args = parser.parse_args()

    lock = tomllib.loads(args.lock_file.read_text(encoding="utf-8"))
    output = render_requirements(lock)
    temporary = args.output_file.with_suffix(args.output_file.suffix + ".tmp")
    temporary.write_text(output, encoding="utf-8")
    temporary.replace(args.output_file)


if __name__ == "__main__":
    main()
