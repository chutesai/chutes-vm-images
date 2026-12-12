#!/usr/bin/env python3
"""Compare two builder records and sign the canonical comparison offline.

Every record comes with its builder's signature (``--record-signature``, one per ``--record``);
``compare`` verifies each under the key the record names in the builder-key registry
(``--builder-keys``) before it signs anything. ``verify`` re-verifies both under the registry,
neither under the comparison key (``--public-key``).
"""

import argparse
import subprocess
import tempfile
from pathlib import Path
from reproduction_contract import (
    atomic_write,
    canonical_bytes,
    compare_records,
    load_builder_keys,
    load_document,
    sha256_file,
    validate_reproduction,
    verify_builder_signatures,
    verify_signature,
)


def _pairs(records: list[Path], signatures: list[Path]) -> list[tuple[dict, str]]:
    if len(records) != len(signatures):
        raise ValueError("every --record needs exactly one --record-signature")
    pairs = []
    for record, signature in zip(records, signatures):
        sha256_file(signature)
        pairs.append((load_document(record), signature.read_text(encoding="ascii")))
    return pairs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="action", required=True)
    compare = sub.add_parser("compare")
    compare.add_argument("--record", type=Path, action="append", required=True)
    compare.add_argument(
        "--record-signature", type=Path, action="append", required=True
    )
    compare.add_argument("--builder-keys", type=Path, required=True)
    compare.add_argument("--output", type=Path, required=True)
    compare.add_argument("--signature-output", type=Path, required=True)
    compare.add_argument("--signing-key", type=Path, required=True)
    verify = sub.add_parser("verify")
    verify.add_argument("--record", type=Path, required=True)
    verify.add_argument("--signature", type=Path, required=True)
    verify.add_argument("--public-key", type=Path, required=True)
    verify.add_argument("--builder-keys", type=Path, required=True)
    verify.add_argument("--artifact", action="append", default=[])
    verify.add_argument("--source-manifest", type=Path)
    args = parser.parse_args()
    if args.action == "verify":
        verify_signature(args.record, args.signature, args.public_key)
        artifacts = {}
        for spec in args.artifact:
            name, path = spec.split("=", 1)
            artifacts[name] = sha256_file(Path(path))
        validate_reproduction(
            load_document(args.record),
            builder_keys=load_builder_keys(args.builder_keys),
            comparison_public_key=args.public_key,
            artifacts=artifacts,
            source_manifest_sha256=(
                sha256_file(args.source_manifest) if args.source_manifest else None
            ),
        )
        return 0
    pairs = _pairs(args.record, args.record_signature)
    result = compare_records(pairs)
    # Each builder signature verifies under its registry key before anything is written or
    # signed (the comparison key is not known here; verify refuses it as a builder key).
    verify_builder_signatures(
        pairs,
        builder_keys=load_builder_keys(args.builder_keys),
        comparison_public_key=None,
    )
    if args.output.exists():
        raise ValueError(
            "comparison output already exists; retain the prior attempt as evidence"
        )
    # A mismatch is retained, terminal for this output, and never signed as a pass.
    if not result["matched"]:
        atomic_write(args.output, canonical_bytes(result))
        return 3
    sha256_file(args.signing_key)
    with tempfile.TemporaryDirectory(prefix="chutes-reproduction-") as scratch:
        payload = Path(scratch) / "record.json"
        signature = Path(scratch) / "record.sig"
        payload.write_bytes(canonical_bytes(result))
        subprocess.run(
            [
                "cosign",
                "sign-blob",
                "--yes",
                "--tlog-upload=false",
                "--key",
                str(args.signing_key),
                "--output-signature",
                str(signature),
                str(payload),
            ],
            check=True,
        )
        atomic_write(args.signature_output, signature.read_bytes())
        atomic_write(args.output, payload.read_bytes())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
