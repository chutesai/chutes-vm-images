#!/usr/bin/env python3
"""Verify release reproduction before any upload or activation request.

Both builder records verify under two distinct keys of the
builder-key registry (``--builder-keys``), neither of them the provenance key that verifies the
comparison (``--public-key``).
"""

import argparse
from pathlib import Path
from reproduction_contract import (
    load_builder_keys,
    load_document,
    sha256_file,
    validate_reproduction,
    verify_signature,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--provenance", type=Path, required=True)
    parser.add_argument("--record", type=Path, required=True)
    parser.add_argument("--signature", type=Path, required=True)
    parser.add_argument("--public-key", type=Path, required=True)
    parser.add_argument("--builder-keys", type=Path, required=True)
    args = parser.parse_args()
    verify_signature(args.record, args.signature, args.public_key)
    provenance = load_document(args.provenance)
    artifacts = {
        "qcow2": provenance["image"]["sha256"],
        "provenance": sha256_file(args.provenance),
    }
    # The Chutes validator checks the full provenance sidecar again when the release is activated.
    validate_reproduction(
        load_document(args.record),
        builder_keys=load_builder_keys(args.builder_keys),
        comparison_public_key=args.public_key,
        artifacts=artifacts,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
