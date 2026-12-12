#!/usr/bin/env python3
"""Find the first divergence between validated CCEL replay event descriptors.

Inputs contain ordered events {rtmr, digest, event_type, origin}; this diagnostic
compares SHA-384 extend chains. It does not authenticate a log or verify a quote.
"""

import argparse
import hashlib
import json
import re
from pathlib import Path


def replay(document):
    if not isinstance(document, dict) or not isinstance(document.get("events"), list):
        raise ValueError("ordered replay events are required")
    registers = {index: bytes(48) for index in range(4)}
    output = []
    for index, event in enumerate(document["events"]):
        if not isinstance(event, dict) or set(event) != {
            "rtmr",
            "digest",
            "event_type",
            "origin",
        }:
            raise ValueError("every event needs rtmr/digest/event_type/origin")
        register = event["rtmr"]
        if (
            type(register) is not int
            or register not in registers
            or re.fullmatch(r"[0-9a-f]{96}", str(event["digest"])) is None
        ):
            raise ValueError("invalid RTMR event")
        registers[register] = hashlib.sha384(
            registers[register] + bytes.fromhex(event["digest"])
        ).digest()
        output.append({**event, "index": index, "extended": registers[register].hex()})
    return output


def first_difference(predicted, captured):
    left, right = replay(predicted), replay(captured)
    for index in range(max(len(left), len(right))):
        a = left[index] if index < len(left) else None
        b = right[index] if index < len(right) else None
        if a != b:
            return {"matched": False, "index": index, "predicted": a, "captured": b}
    return {"matched": True, "events": len(left)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predicted", type=Path, required=True)
    parser.add_argument("--captured", type=Path, required=True)
    args = parser.parse_args()
    result = first_difference(
        json.loads(args.predicted.read_bytes()), json.loads(args.captured.read_bytes())
    )
    print(json.dumps(result, sort_keys=True))
    return 0 if result["matched"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
