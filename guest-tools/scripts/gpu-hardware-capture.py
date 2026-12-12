#!/usr/bin/env python3
"""Capture one real TDX quote and CCEL log for a predicted GPU matrix row.

``--tee-type sev-snp`` captures the SEV-SNP GPU guest's attestation report instead
(configfs-TSM; no event log exists) as ``<measurement>.report``.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path

from chutes_guest_services.providers.snp import SnpQuoteProvider
from chutes_guest_services.providers.tdx import TdxQuoteProvider

CCEL_EVENT_LOG = Path("/sys/firmware/acpi/tables/data/CCEL")


def _canonical_bytes(value: dict) -> bytes:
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


def _atomic_write(path: Path, payload: bytes) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}")
    descriptor = os.open(
        temporary,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
        0o600,
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


async def capture(args: argparse.Namespace) -> None:
    payload = args.prediction.read_bytes()
    prediction = json.loads(payload.decode("ascii"))
    if payload != _canonical_bytes(prediction):
        raise ValueError("GPU prediction is not canonical")
    rows = [
        item
        for item in prediction.get("measurements", [])
        if item.get("name") == args.measurement_name
    ]
    if len(rows) != 1:
        raise ValueError("measurement name is absent or duplicated in prediction")
    if not args.cert.is_file() or args.cert.is_symlink():
        raise ValueError("attestation certificate is unavailable")
    nonce = hashlib.sha256(payload + args.measurement_name.encode("ascii")).hexdigest()
    if args.tee_type == "sev-snp":
        if prediction.get("schema_version") != 5:
            raise ValueError("SEV-SNP capture requires the schema-version 5 prediction")
        report = await SnpQuoteProvider().get_quote(nonce, cert_path=str(args.cert))
        if not report:
            raise ValueError("SNP report provider returned no report")
        args.output.mkdir(parents=True, exist_ok=True, mode=0o700)
        _atomic_write(args.output / f"{args.measurement_name}.report", report)
        return
    if not CCEL_EVENT_LOG.is_file() or CCEL_EVENT_LOG.is_symlink():
        raise ValueError("firmware CCEL event log is unavailable")
    ccel = CCEL_EVENT_LOG.read_bytes()
    if not ccel:
        raise ValueError("firmware CCEL event log is empty")
    quote = await TdxQuoteProvider().get_quote(nonce, cert_path=str(args.cert))
    if not quote:
        raise ValueError("TDX quote provider returned no quote")
    args.output.mkdir(parents=True, exist_ok=True, mode=0o700)
    _atomic_write(args.output / f"{args.measurement_name}.quote", quote)
    _atomic_write(args.output / f"{args.measurement_name}.ccel", ccel)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction", required=True, type=Path)
    parser.add_argument("--measurement-name", required=True)
    parser.add_argument("--cert", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--tee-type", choices=("tdx", "sev-snp"), default="tdx")
    args = parser.parse_args()
    asyncio.run(capture(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
