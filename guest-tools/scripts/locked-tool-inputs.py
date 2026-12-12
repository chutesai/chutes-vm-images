#!/usr/bin/env python3
"""Record exact package/binary inputs; optional explicit fetch never installs."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path
from reproduction_contract import atomic_write, canonical_bytes, sha256_file


def capture(lock: dict) -> dict:
    if lock.get("schema") != "chutes.tool-input-lock.v1" or lock.get("version") != 1:
        raise ValueError("a reviewed tool input lock is required")
    result = []
    for item in lock["packages"]:
        if set(item) != {
            "package",
            "version",
            "deb",
            "deb_sha256",
            "binary",
            "binary_sha256",
        }:
            raise ValueError(
                "package lock must include exact deb and binary identities"
            )
        for key in ("deb", "binary"):
            if sha256_file(Path(item[key])) != item[key + "_sha256"]:
                raise ValueError(f"{item['package']} {key} differs from its lock")
        actual = subprocess.check_output(
            [
                "dpkg-deb",
                "--show",
                "--showformat=${Package}\t${Version}\n",
                item["deb"],
            ],
            text=True,
        ).strip()
        if actual != item["package"] + "\t" + item["version"]:
            raise ValueError("deb package/version differs from lock")
        result.append(
            {key: value for key, value in item.items() if key not in {"deb", "binary"}}
            | {"reproduced": False}
        )
    if not result:
        raise ValueError("tool lock must cover at least one package")
    return {
        "schema": "chutes.tool-input-record.v1",
        "version": 1,
        "lock_sha256": __import__("hashlib").sha256(canonical_bytes(lock)).hexdigest(),
        "packages": result,
    }


def download_locked_packages(lock: dict) -> None:
    """Explicit build-host fetch; the caller must already select frozen apt sources."""
    if lock.get("schema") != "chutes.tool-input-lock.v1" or lock.get("version") != 1:
        raise ValueError("a reviewed tool input lock is required")
    for item in lock["packages"]:
        destination = Path(item["deb"])
        if destination.exists():
            if sha256_file(destination) != item["deb_sha256"]:
                raise ValueError("existing deb differs from lock")
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix="locked-deb-", dir=destination.parent
        ) as scratch:
            subprocess.run(
                ["apt-get", "download", item["package"] + "=" + item["version"]],
                cwd=scratch,
                check=True,
            )
            candidates = list(Path(scratch).glob("*.deb"))
            if len(candidates) != 1 or sha256_file(candidates[0]) != item["deb_sha256"]:
                raise ValueError("downloaded deb differs from reviewed digest")
            candidates[0].replace(destination)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--download",
        action="store_true",
        help="Explicitly fetch the reviewed exact deb versions; needs network access to the frozen apt sources",
    )
    args = parser.parse_args()
    lock = json.loads(args.lock.read_bytes())
    if args.download:
        download_locked_packages(lock)
    atomic_write(args.output, canonical_bytes(capture(lock)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
