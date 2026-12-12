#!/usr/bin/env python3
"""Parse and replay the TDX TCG2 event log referenced by the CCEL table."""

from __future__ import annotations

import argparse
import base64
import binascii
import hashlib
import json
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_EVENT_LOG = Path("/sys/firmware/acpi/tables/data/CCEL")
MAX_EVENT_LOG_BYTES = 16 * 1024 * 1024
MAX_QUOTE_BYTES = 1024 * 1024
MAX_EVENT_BYTES = 4 * 1024 * 1024
MAX_DIGESTS = 16
TPM_ALG_SHA384 = 0x000C
TPM_ALG_SHA256 = 0x000B
EV_NO_ACTION = 0x00000003


@dataclass(frozen=True)
class Event:
    offset: int
    mr_index: int
    event_type: int
    digests: dict[int, bytes]
    data: bytes


def read_artifact(path: Path, *, wrapper_key: str, max_bytes: int) -> bytes:
    """Read raw evidence, or JSON carrying it base64-encoded: a bare string or the ``wrapper_key``
    field of an object (such as a guest's ``chutes.instance-evidence.v2`` bundle)."""
    raw = path.read_bytes()
    stripped = raw.lstrip()
    if stripped.startswith((b"{", b'"')):
        try:
            document = json.loads(raw)
            encoded = (
                document.get(wrapper_key) if isinstance(document, dict) else document
            )
            if not isinstance(encoded, str):
                raise ValueError(
                    f"JSON evidence does not contain a base64 {wrapper_key!r} value"
                )
            raw = base64.b64decode(encoded, validate=True)
        except (json.JSONDecodeError, UnicodeDecodeError, binascii.Error) as exc:
            raise ValueError(f"invalid JSON/base64 evidence: {exc}") from exc
    if not raw or len(raw) > max_bytes:
        raise ValueError(
            f"{wrapper_key} is empty or exceeds the {max_bytes}-byte size limit"
        )
    return raw


def _u16(data: bytes, offset: int) -> int:
    return struct.unpack_from("<H", data, offset)[0]


def _u32(data: bytes, offset: int) -> int:
    return struct.unpack_from("<I", data, offset)[0]


def _parse_spec_event(data: bytes) -> tuple[Event, dict[int, int], int]:
    minimum = 4 + 4 + 20 + 4
    if len(data) < minimum:
        raise ValueError("CCEL event log is truncated before the Spec ID event")
    mr_index, event_type = struct.unpack_from("<II", data, 0)
    event_size = _u32(data, 28)
    end = minimum + event_size
    if event_size > MAX_EVENT_BYTES or end > len(data):
        raise ValueError("CCEL Spec ID event has an invalid size")
    event_data = data[32:end]
    if event_type != EV_NO_ACTION or not event_data.startswith(b"Spec ID Event03"):
        raise ValueError("CCEL event log does not start with a TCG Spec ID Event03")
    if len(event_data) < 29:
        raise ValueError("CCEL Spec ID payload is truncated")
    algorithm_count = _u32(event_data, 24)
    if not 1 <= algorithm_count <= MAX_DIGESTS:
        raise ValueError("CCEL Spec ID algorithm count is invalid")
    cursor = 28
    algorithms: dict[int, int] = {}
    for _ in range(algorithm_count):
        if cursor + 4 > len(event_data):
            raise ValueError("CCEL Spec ID algorithm table is truncated")
        algorithm = _u16(event_data, cursor)
        digest_size = _u16(event_data, cursor + 2)
        cursor += 4
        if algorithm in algorithms or not 1 <= digest_size <= 128:
            raise ValueError("CCEL Spec ID algorithm table is invalid")
        algorithms[algorithm] = digest_size
    if TPM_ALG_SHA384 not in algorithms or algorithms[TPM_ALG_SHA384] != 48:
        raise ValueError("CCEL event log does not declare SHA-384")
    return (
        Event(
            offset=0,
            mr_index=mr_index,
            event_type=event_type,
            digests={},
            data=event_data,
        ),
        algorithms,
        end,
    )


def parse_event_log(data: bytes) -> list[Event]:
    if not data or len(data) > MAX_EVENT_LOG_BYTES:
        raise ValueError("CCEL event log is empty or exceeds the size limit")
    spec_event, algorithms, cursor = _parse_spec_event(data)
    events = [spec_event]
    while cursor < len(data):
        remainder = data[cursor:]
        if all(byte in (0x00, 0xFF) for byte in remainder):
            break
        start = cursor
        if cursor + 12 > len(data):
            raise ValueError("CCEL event header is truncated")
        mr_index, event_type, digest_count = struct.unpack_from("<III", data, cursor)
        cursor += 12
        if not 1 <= digest_count <= MAX_DIGESTS:
            raise ValueError(f"CCEL event at {start:#x} has an invalid digest count")
        digests: dict[int, bytes] = {}
        for _ in range(digest_count):
            if cursor + 2 > len(data):
                raise ValueError("CCEL event digest header is truncated")
            algorithm = _u16(data, cursor)
            cursor += 2
            digest_size = algorithms.get(algorithm)
            if digest_size is None:
                raise ValueError(f"CCEL event uses undeclared algorithm {algorithm:#x}")
            if algorithm in digests or cursor + digest_size > len(data):
                raise ValueError("CCEL event digest list is malformed")
            digests[algorithm] = data[cursor : cursor + digest_size]
            cursor += digest_size
        if cursor + 4 > len(data):
            raise ValueError("CCEL event size is truncated")
        event_size = _u32(data, cursor)
        cursor += 4
        if event_size > MAX_EVENT_BYTES or cursor + event_size > len(data):
            raise ValueError("CCEL event payload has an invalid size")
        event_data = data[cursor : cursor + event_size]
        cursor += event_size
        events.append(
            Event(
                offset=start,
                mr_index=mr_index,
                event_type=event_type,
                digests=digests,
                data=event_data,
            )
        )
    return events


def replay_sha384(events: list[Event]) -> dict[str, str]:
    registers = {index: bytes(48) for index in range(4)}
    for event in events:
        if event.event_type == EV_NO_ACTION:
            continue
        digest = event.digests.get(TPM_ALG_SHA384)
        if digest is None:
            continue
        register_index = event.mr_index - 1
        if register_index not in registers:
            raise ValueError(
                f"CCEL event at {event.offset:#x} targets invalid MR index {event.mr_index}"
            )
        registers[register_index] = hashlib.sha384(
            registers[register_index] + digest
        ).digest()
    return {f"RTMR{index}": value.hex().upper() for index, value in registers.items()}


def replay_sha256_pcrs(events: list[Event]) -> dict[str, str]:
    """Replay a TPM's TCG2 log -- the GCE vTPM's, which parse_event_log reads (it carries a
    SHA-384 bank too) -- over its SHA-256 bank by PCR index.

    Returns {"<pcr>": upper-case hex} for every PCR an event extends, each from 32 zero bytes
    (the static PCRs 0-15 a boot resets). ``EV_NO_ACTION`` records -- the Spec ID event and the
    SP800-155 reference-manifest records -- extend nothing and are skipped. A measured event
    without a SHA-256 digest (a log without that bank) or aimed at a PCR outside 0-15 is refused,
    naming its offset. ``main`` does not use it.
    """
    registers: dict[int, bytes] = {}
    for event in events:
        if event.event_type == EV_NO_ACTION:
            continue
        digest = event.digests.get(TPM_ALG_SHA256)
        if digest is None or len(digest) != 32:
            raise ValueError(
                f"TPM event at {event.offset:#x} carries no SHA-256 digest"
            )
        if not 0 <= event.mr_index <= 15:
            raise ValueError(
                f"TPM event at {event.offset:#x} targets PCR {event.mr_index}, outside 0-15"
            )
        registers[event.mr_index] = hashlib.sha256(
            registers.get(event.mr_index, bytes(32)) + digest
        ).digest()
    return {str(index): registers[index].hex().upper() for index in sorted(registers)}


def event_document(events: list[Event]) -> dict[str, Any]:
    return {
        "events": [
            {
                "offset": event.offset,
                "mr_index": event.mr_index,
                "event_type": event.event_type,
                "sha384": (
                    event.digests[TPM_ALG_SHA384].hex().upper()
                    if TPM_ALG_SHA384 in event.digests
                    else None
                ),
                "data_hex": event.data.hex().upper(),
            }
            for event in events
        ],
        "replayed_rtmrs": replay_sha384(events),
    }


def quote_rtmrs(path: Path) -> dict[str, str]:
    quote = read_artifact(path, wrapper_key="quote", max_bytes=MAX_QUOTE_BYTES)
    if len(quote) < 636:
        raise ValueError("TDX quote is truncated")
    version, _att_key_type, tee_type = struct.unpack_from("<HHI", quote, 0)
    if version != 4 or tee_type != 0x81:
        raise ValueError("quote is not TDX v4")
    report = quote[48:632]
    return {
        "RTMR0": report[328:376].hex().upper(),
        "RTMR1": report[376:424].hex().upper(),
        "RTMR2": report[424:472].hex().upper(),
        "RTMR3": report[472:520].hex().upper(),
    }


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event-log", type=Path, default=DEFAULT_EVENT_LOG)
    parser.add_argument("--quote", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv[1:])
    try:
        raw = read_artifact(
            args.event_log,
            wrapper_key="event_log",
            max_bytes=MAX_EVENT_LOG_BYTES,
        )
        document = event_document(parse_event_log(raw))
        if args.quote:
            observed = quote_rtmrs(args.quote)
            mismatches = {
                name: {
                    "replayed": document["replayed_rtmrs"][name],
                    "quote": observed[name],
                }
                for name in ("RTMR0", "RTMR1", "RTMR2")
                if document["replayed_rtmrs"][name] != observed[name]
            }
            if mismatches:
                raise ValueError(
                    "CCEL replay does not match quote: "
                    f"{json.dumps(mismatches, sort_keys=True)}"
                )
            document["quote_rtmrs"] = observed
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    payload = (
        json.dumps(
            document,
            allow_nan=False,
            ensure_ascii=True,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    if args.output is None:
        sys.stdout.write(payload)
    else:
        args.output.write_text(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
