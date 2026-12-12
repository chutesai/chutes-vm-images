#!/usr/bin/env python3
"""Regenerate ``tests/fixtures/report_data_tags_v1.json`` from the report_data tag table.

Run from the repository root:

    python tests/fixtures/regenerate_report_data_tags_fixture.py [--check]

With ``--check`` it verifies the fixture and writes nothing.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

FIXTURES = Path(__file__).resolve().parent
REPO_ROOT = FIXTURES.parents[1]
FIXTURE_NAME = "report_data_tags_v1.json"

sys.path[:] = [
    entry for entry in sys.path if entry and Path(entry).resolve() != FIXTURES
]
_COMMON = REPO_ROOT / "src" / "chutes-guest-common"
if str(_COMMON) not in sys.path:
    sys.path.insert(0, str(_COMMON))

from chutes_guest_common import report_data_tags as tags  # noqa: E402

FIXED_NONCE = bytes(range(0, 32)).hex()
FIXED_COMMITMENT = bytes(range(32, 64)).hex()
# Constructions that bind a commitment digest beside the nonce.
WITH_COMMITMENT = (
    "runtime-gpu",
    "registration",
    "custody-release",
    "e2e-binding",
    "runtime-statement",
)


def build_fixture() -> dict:
    vectors = []
    for protocol in tags.PROTOCOLS:
        vectors.append(
            {
                "protocol": protocol,
                "tag": tags.tag(protocol).decode("ascii"),
                "label": tags.tag_label(protocol),
                "nonce": FIXED_NONCE,
                "commitment_sha256": None,
                "slot": tags.report_data_nonce(protocol, FIXED_NONCE),
            }
        )
        if protocol in WITH_COMMITMENT:
            vectors.append(
                {
                    "protocol": protocol,
                    "tag": tags.tag(protocol).decode("ascii"),
                    "label": tags.tag_label(protocol),
                    "nonce": FIXED_NONCE,
                    "commitment_sha256": FIXED_COMMITMENT,
                    "slot": tags.report_data_nonce(
                        protocol, FIXED_NONCE, FIXED_COMMITMENT
                    ),
                }
            )
    negatives = []
    for vector in vectors:
        if vector["protocol"] == "public-quote":
            continue
        # The public quote route asked to quote an internal protocol's slot itself
        # (``public_slot`` is what that route binds).
        negatives.append(
            {
                "protocol": vector["protocol"],
                "public_slot_for": vector["slot"],
                "public_slot": tags.report_data_nonce("public-quote", vector["slot"]),
                "internal_slot": vector["slot"],
            }
        )
    return {
        "version": tags.REPORT_DATA_TAG_VERSION,
        "grammar": tags.TAG_GRAMMAR,
        "label_grammar": tags.TAG_LABEL_GRAMMAR,
        "signature_domain_grammar": tags.SIGNATURE_DOMAIN_GRAMMAR,
        "protocols": list(tags.PROTOCOLS),
        "applied": sorted(tags.APPLIED),
        "defined": sorted(tags.DEFINED),
        "reserved": sorted(tags.RESERVED),
        "legacy_tags": {
            name: value.decode("ascii") for name, value in tags.LEGACY_TAGS.items()
        },
        "vectors": vectors,
        "negatives": negatives,
    }


def render(fixture: dict) -> bytes:
    return (
        json.dumps(fixture, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    ).encode("ascii")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--check", action="store_true", help="verify the fixture; write nothing"
    )
    args = parser.parse_args(argv)
    payload = render(build_fixture())
    path = FIXTURES / FIXTURE_NAME
    if args.check:
        current = path.read_bytes() if path.is_file() else None
        if current != payload:
            print(f"MISMATCH {path}")
            return 1
        print(f"ok {path}")
    else:
        path.write_bytes(payload)
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
