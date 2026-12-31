#!/usr/bin/env python3
"""Verify that resolved GPU build inputs are the committed source lock byte for byte."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

# X.Y.Z, or X.Y.Z+<release label>.
SOURCE_IDENTITY_RE = re.compile(
    r"^[0-9]+\.[0-9]+\.[0-9]+(?:\+[0-9A-Za-z]+(?:[.-][0-9A-Za-z]+)*)?$"
)


def canonical_bytes(value: dict) -> bytes:
    return (
        json.dumps(
            value,
            ensure_ascii=True,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("ascii")
        + b"\n"
    )


def load_canonical(path: Path) -> tuple[dict, bytes]:
    payload = path.read_bytes()
    document = json.loads(payload.decode("ascii"))
    if payload != canonical_bytes(document):
        raise ValueError(f"{path} is not canonical JSON")
    return document, payload


def verify_platform(base_path: Path, resolved_path: Path) -> str:
    """The resolved build-input manifest must be byte-identical to the committed source lock."""

    base, base_payload = load_canonical(base_path)
    _resolved, resolved_payload = load_canonical(resolved_path)
    if (
        base.get("schema") != "chutes.gpu-build-inputs"
        or base.get("version") != 1
        or not isinstance(base.get("source_identity"), str)
        or not SOURCE_IDENTITY_RE.fullmatch(base["source_identity"])
    ):
        raise ValueError("GPU build-input source lock identity is invalid")
    if resolved_payload != base_payload:
        raise ValueError(
            "platform-only GPU build inputs must be byte-identical to the "
            "committed source lock"
        )
    return hashlib.sha256(resolved_payload).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--resolved", required=True, type=Path)
    args = parser.parse_args()
    print(verify_platform(args.base, args.resolved))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
