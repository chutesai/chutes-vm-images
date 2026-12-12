#!/usr/bin/env python3
"""Producer of the platform-table transcript vectors.

The transcript (enforcement ``ovmf-fwcfg-transcript-v1``): ``T_0`` = 48 zero bytes,
``T_i = SHA-384(T_{i-1} || SHA-384(item_i))`` over the items in the checking firmware's read order
(the ``etc/table-loader`` script, then each ``QEMU_LOADER_ALLOCATE`` blob in loader-script order,
before any patching), as 96 lowercase hex digits. The honest item sets are built from the committed
tdx-measure ACPI fixtures with a synthetic loader script and RSDP; the tampered sets change one
thing each. The module also carries the Python model of the firmware's decision (``fold``,
``loader_items``, ``decide``). The output is deterministic.

Run from the repository root, with no options:

    python3 tests/fixtures/regenerate_snp_platform_transcript_vectors.py

It overwrites ``tests/fixtures/snp_platform_transcript_vectors_v1.json``.
"""

from __future__ import annotations

import base64
import hashlib
import json
import struct
import sys
import zlib
from pathlib import Path

SCHEMA = "chutes.snp-platform-transcript-vectors.v1"
ENFORCEMENT = "ovmf-fwcfg-transcript-v1"
TOKEN_KEY = "chutes.platform_tables="
HEX_DIGITS = "0123456789abcdef"
MEMBER_SIZE = 96
MAX_MEMBERS = 16
ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "tests" / "fixtures" / "snp_platform_transcript_vectors_v1.json"
ACPI_FIXTURES = ROOT / "guest-tools" / "tdx-measure" / "tests" / "fixtures"

# QEMU's BIOS linker/loader script (OvmfPkg/Include/IndustryStandard/QemuLoader.h): 128-byte
# entries, a 56-byte NUL-terminated file name.
LOADER_ENTRY_SIZE = 128
FNAME_SIZE = 56
ALLOCATE, ADD_POINTER, ADD_CHECKSUM = 1, 2, 3
ZONE_HIGH, ZONE_FSEG = 1, 2
TABLES = "etc/acpi/tables"
RSDP = "etc/acpi/rsdp"
VMGENID = "etc/vmgenid_guid"
BASE_CMDLINE = (
    "root=/dev/mapper/verity-root verity.roothash=" + "5" * 64 + " fastboot panic=1 "
    "systemd.import_credentials=no systemd.ssh_auto=no ro lockdown=integrity "
    "module.sig_enforce=1"
)


# --- the model ---------------------------------------------------------------------------


def fold(items: list[bytes]) -> str:
    """The rendered transcript of ``items`` in order."""

    transcript = bytes(48)
    for item in items:
        transcript = hashlib.sha384(transcript + hashlib.sha384(item).digest()).digest()
    return transcript.hex()


def loader_items(loader: bytes, blobs: dict[str, bytes]) -> list[bytes]:
    """The firmware's read order: the loader script, then each ALLOCATE blob in its order."""

    if len(loader) % LOADER_ENTRY_SIZE:
        raise ValueError("etc/table-loader is not a whole number of loader entries")
    items = [loader]
    for offset in range(0, len(loader), LOADER_ENTRY_SIZE):
        entry = loader[offset : offset + LOADER_ENTRY_SIZE]
        if struct.unpack_from("<I", entry)[0] == ALLOCATE:
            name = entry[4 : 4 + FNAME_SIZE].split(b"\0", 1)[0].decode("ascii")
            items.append(blobs[name])
    return items


def decide(transcript: str | None, cmdline: bytes) -> str:
    """The firmware's decision on the verified ``cmdline`` file (``None``: a failed fold)."""

    if not cmdline or cmdline[-1] != 0:
        return "refuse"
    body = cmdline[:-1]
    if any(byte == 0 or byte > 0x7F for byte in body):
        return "refuse"
    tokens = [token for token in body.decode("ascii").split(" ") if token]
    named = [
        token
        for token in tokens
        if token == TOKEN_KEY[:-1] or token.startswith(TOKEN_KEY)
    ]
    if not named:
        return "unchecked"
    if len(named) != 1 or not named[0].startswith(TOKEN_KEY):
        return "refuse"
    members = named[0][len(TOKEN_KEY) :].split(",")
    if not 1 <= len(members) <= MAX_MEMBERS:
        return "refuse"
    for member in members:
        if len(member) != MEMBER_SIZE or any(c not in HEX_DIGITS for c in member):
            return "refuse"
    if any(left >= right for left, right in zip(members, members[1:])):
        return "refuse"
    if transcript is None:
        return "refuse"
    return "accept" if transcript in members else "refuse"


def render_token(transcripts: list[str]) -> str:
    """The token of a set of transcripts (sorted, unique)."""

    return TOKEN_KEY + ",".join(sorted(set(transcripts)))


# --- the synthetic loader and RSDP ---------------------------------------------------------


def _fname(name: str) -> bytes:
    raw = name.encode("ascii")
    if len(raw) >= FNAME_SIZE:
        raise ValueError(f"loader file name too long: {name}")
    return raw.ljust(FNAME_SIZE, b"\0")


def _entry(payload: bytes) -> bytes:
    return payload.ljust(LOADER_ENTRY_SIZE, b"\0")


def allocate(name: str, align: int, zone: int) -> bytes:
    return _entry(struct.pack("<I56sIB", ALLOCATE, _fname(name), align, zone))


def add_pointer(dest: str, src: str, offset: int, size: int) -> bytes:
    return _entry(
        struct.pack("<I56s56sIB", ADD_POINTER, _fname(dest), _fname(src), offset, size)
    )


def add_checksum(name: str, result: int, start: int, length: int) -> bytes:
    return _entry(
        struct.pack("<I56sIII", ADD_CHECKSUM, _fname(name), result, start, length)
    )


def tables_layout(blob: bytes) -> list[tuple[str, int, int]]:
    """(signature, offset, length) of each ACPI table in the blob, until the zero padding."""

    layout = []
    offset = 0
    while offset + 8 <= len(blob):
        signature = blob[offset : offset + 4]
        length = struct.unpack_from("<I", blob, offset + 4)[0]
        if not signature.strip(b"\0") or length == 0:
            break
        layout.append((signature.decode("ascii"), offset, length))
        offset += length
    return layout


def synthetic_loader(blob: bytes, *, rsdp_first: bool = False) -> bytes:
    """A QEMU-shaped loader for ``blob``: ALLOCATE the tables, checksum and link them,
    ALLOCATE the RSDP, point it at the RSDT and checksum it."""

    layout = tables_layout(blob)
    offsets = {signature: offset for signature, offset, _length in layout}
    tables = [allocate(TABLES, 64, ZONE_HIGH)]
    for signature, offset, length in layout:
        if signature == "FACP":
            tables.append(add_pointer(TABLES, TABLES, offset + 36, 4))
            tables.append(add_pointer(TABLES, TABLES, offset + 40, 4))
        if signature == "RSDT":
            for index in range((length - 36) // 4):
                tables.append(add_pointer(TABLES, TABLES, offset + 36 + 4 * index, 4))
        if signature != "FACS":
            tables.append(add_checksum(TABLES, offset + 9, offset, length))
    rsdp = [
        allocate(RSDP, 16, ZONE_FSEG),
        add_pointer(RSDP, TABLES, 16, 4),
        add_checksum(RSDP, 8, 0, 20),
    ]
    if "RSDT" not in offsets:
        raise ValueError("fixture has no RSDT")
    return b"".join(rsdp[:1] + tables + rsdp[1:] if rsdp_first else tables + rsdp)


def synthetic_rsdp(rsdt_offset: int) -> bytes:
    body = b"RSD PTR " + b"\0" + b"BOCHS " + b"\0" + struct.pack("<I", rsdt_offset)
    checksum = (-sum(body)) & 0xFF
    return body[:8] + bytes([checksum]) + body[9:]


def _rsdt_offset(blob: bytes) -> int:
    return next(off for sig, off, _len in tables_layout(blob) if sig == "RSDT")


def honest(blob: bytes) -> tuple[bytes, dict[str, bytes]]:
    return synthetic_loader(blob), {
        TABLES: blob,
        RSDP: synthetic_rsdp(_rsdt_offset(blob)),
    }


def _fixture(name: str) -> bytes:
    return (ACPI_FIXTURES / name / "acpi_tables.bin").read_bytes()


def _replace_entry(loader: bytes, old: bytes, new: bytes) -> bytes:
    if loader.count(old) != 1:
        raise ValueError("expected exactly one loader entry to replace")
    return loader.replace(old, new)


def item_sets() -> dict[str, tuple[str, bytes, dict[str, bytes]]]:
    """Each set's (description, loader, blobs)."""

    chute_blob = _fixture("canonical-defaults")
    chute_loader, chute_blobs = honest(chute_blob)
    layout = tables_layout(chute_blob)
    dsdt = next(offset for signature, offset, _ in layout if signature == "DSDT")
    end = layout[-1][1] + layout[-1][2]
    sets = {
        "chute-honest": (
            "canonical-defaults tables, the predicted dump of the chute role",
            chute_loader,
            chute_blobs,
        ),
        "storage-honest": (
            "q35-with-hpet tables, standing in for another role's prediction",
            *honest(_fixture("q35-with-hpet")),
        ),
        "runtime-honest": (
            "runtime-capture tables, a third admitted shape",
            *honest(_fixture("runtime-capture")),
        ),
    }
    # One changed AML byte in the DSDT body (the loader unchanged).
    aml = bytearray(chute_blob)
    aml[dsdt + 36 + 10] ^= 0x01
    sets["tampered-aml-byte"] = (
        "one DSDT AML byte flipped",
        chute_loader,
        {**chute_blobs, TABLES: bytes(aml)},
    )
    # An extra SSDT appended after the last table, with its checksum command.
    ssdt_body = b"\x10\x05\x5c\x2e\x5f\x53\x42\x5f"  # a Scope (\_SB) opener
    ssdt_len = 36 + len(ssdt_body)
    ssdt = (
        b"SSDT"
        + struct.pack("<IB", ssdt_len, 1)
        + b"\0"
        + b"BOCHS "
        + b"HOSTAML "
        + struct.pack("<I", 1)
        + b"BXPC"
        + struct.pack("<I", 1)
        + ssdt_body
    )
    extra = bytearray(chute_blob)
    extra[end : end + ssdt_len] = ssdt
    sets["tampered-extra-ssdt"] = (
        "an extra SSDT appended to the tables blob, with its checksum command",
        chute_loader[: -3 * LOADER_ENTRY_SIZE]
        + add_checksum(TABLES, end + 9, end, ssdt_len)
        + chute_loader[-3 * LOADER_ENTRY_SIZE :],
        {**chute_blobs, TABLES: bytes(extra)},
    )
    # An added ALLOCATE blob (a vmgenid buffer the host adds).
    sets["tampered-added-allocate"] = (
        "an added ALLOCATE blob (etc/vmgenid_guid) before the RSDP",
        chute_loader[: -3 * LOADER_ENTRY_SIZE]
        + allocate(VMGENID, 4096, ZONE_HIGH)
        + chute_loader[-3 * LOADER_ENTRY_SIZE :],
        {**chute_blobs, VMGENID: bytes(range(16)) + bytes(24)},
    )
    # A changed loader command (one checksum length).
    facp = next((o, n) for s, o, n in layout if s == "FACP")
    sets["tampered-loader-command"] = (
        "one ADD_CHECKSUM command's length changed",
        _replace_entry(
            chute_loader,
            add_checksum(TABLES, facp[0] + 9, facp[0], facp[1]),
            add_checksum(TABLES, facp[0] + 9, facp[0], facp[1] - 1),
        ),
        chute_blobs,
    )
    # Swapped blob order: the RSDP is allocated (and so fetched and folded) first.
    sets["tampered-swapped-order"] = (
        "the RSDP ALLOCATE moved before the tables ALLOCATE",
        synthetic_loader(chute_blob, rsdp_first=True),
        chute_blobs,
    )
    # A dropped table: WAET removed from the blob, its commands and its RSDT slot.
    waet = next((o, n) for s, o, n in layout if s == "WAET")
    dropped = bytearray(chute_blob)
    dropped[waet[0] : end] = chute_blob[waet[0] + waet[1] : end] + bytes(waet[1])
    sets["tampered-dropped-table"] = (
        "the WAET table dropped from the tables blob",
        synthetic_loader(bytes(dropped)),
        {TABLES: bytes(dropped), RSDP: synthetic_rsdp(_rsdt_offset(bytes(dropped)))},
    )
    sets["tampered-empty-loader"] = (
        "an empty etc/table-loader (no table is described)",
        b"",
        {},
    )
    return sets


def _cmdline(*extra: str, raw: bytes | None = None) -> bytes:
    if raw is not None:
        return raw
    return (" ".join([BASE_CMDLINE, *extra])).encode("ascii") + b"\0"


def build() -> dict:
    sets = item_sets()
    transcripts = {
        name: fold(loader_items(loader, blobs))
        for name, (_description, loader, blobs) in sets.items()
    }
    chute = transcripts["chute-honest"]
    storage = transcripts["storage-honest"]
    runtime = transcripts["runtime-honest"]
    chute_token = render_token([chute])
    filler = [hashlib.sha384(bytes([index])).hexdigest() for index in range(20)]
    sixteen = sorted([chute, *filler[:15]])
    seventeen = sorted([chute, *filler[:16]])
    cases: list[tuple[str, str, bytes, str]] = [
        ("honest-chute-accepted", "chute-honest", _cmdline(chute_token), "accept"),
        (
            "honest-chute-in-a-three-member-set",
            "chute-honest",
            _cmdline(render_token([chute, storage, runtime])),
            "accept",
        ),
        (
            "sixteen-members-with-the-transcript",
            "chute-honest",
            _cmdline(TOKEN_KEY + ",".join(sixteen)),
            "accept",
        ),
        (
            "token-before-the-console",
            "chute-honest",
            _cmdline(chute_token, "console=ttyS0,115200n8"),
            "accept",
        ),
        (
            "token-after-two-spaces",
            "chute-honest",
            _cmdline("", chute_token),
            "accept",
        ),
        (
            "another-roles-set",
            "chute-honest",
            _cmdline(render_token([storage])),
            "refuse",
        ),
        ("no-token-unchecked", "chute-honest", _cmdline(), "unchecked"),
        ("empty-command-line-unchecked", "chute-honest", b"\0", "unchecked"),
        (
            "prefixed-key-is-not-the-token",
            "chute-honest",
            _cmdline("x" + chute_token),
            "unchecked",
        ),
        (
            "two-tokens",
            "chute-honest",
            _cmdline(chute_token, chute_token),
            "refuse",
        ),
        (
            "token-and-bare-key",
            "chute-honest",
            _cmdline(chute_token, TOKEN_KEY[:-1]),
            "refuse",
        ),
        ("bare-key", "chute-honest", _cmdline(TOKEN_KEY[:-1]), "refuse"),
        ("empty-value", "chute-honest", _cmdline(TOKEN_KEY), "refuse"),
        (
            "uppercase-member",
            "chute-honest",
            _cmdline(TOKEN_KEY + chute.upper()),
            "refuse",
        ),
        ("95-digit-member", "chute-honest", _cmdline(TOKEN_KEY + chute[:-1]), "refuse"),
        (
            "97-digit-member",
            "chute-honest",
            _cmdline(TOKEN_KEY + chute + "0"),
            "refuse",
        ),
        (
            "unsorted-members",
            "chute-honest",
            _cmdline(TOKEN_KEY + ",".join(sorted([chute, storage], reverse=True))),
            "refuse",
        ),
        (
            "duplicate-member",
            "chute-honest",
            _cmdline(TOKEN_KEY + chute + "," + chute),
            "refuse",
        ),
        ("trailing-comma", "chute-honest", _cmdline(chute_token + ","), "refuse"),
        (
            "seventeen-members",
            "chute-honest",
            _cmdline(TOKEN_KEY + ",".join(seventeen)),
            "refuse",
        ),
        (
            "non-ascii-byte",
            "chute-honest",
            _cmdline(
                raw=(BASE_CMDLINE + " caf\xe9 " + chute_token).encode("latin-1") + b"\0"
            ),
            "refuse",
        ),
        (
            "missing-nul",
            "chute-honest",
            _cmdline(raw=(BASE_CMDLINE + " " + chute_token).encode("ascii")),
            "refuse",
        ),
        (
            "embedded-nul",
            "chute-honest",
            _cmdline(raw=(BASE_CMDLINE + "\0 " + chute_token).encode("ascii") + b"\0"),
            "refuse",
        ),
    ]
    for name in sets:
        if name.startswith("tampered-"):
            cases.append((f"{name}-refused", name, _cmdline(chute_token), "refuse"))
    document = {
        "schema": SCHEMA,
        "version": 1,
        "enforcement": ENFORCEMENT,
        "token_key": TOKEN_KEY,
        "item_sets": [
            {
                "id": name,
                "description": description,
                "items": [
                    {
                        "name": item_name,
                        "size": len(data),
                        "sha256": hashlib.sha256(data).hexdigest(),
                        "zlib_base64": base64.b64encode(zlib.compress(data, 9)).decode(
                            "ascii"
                        ),
                    }
                    for item_name, data in _named_items(loader, blobs)
                ],
                "transcript": transcripts[name],
            }
            for name, (description, loader, blobs) in sets.items()
        ],
        "cases": [
            {
                "id": case_id,
                "item_set": item_set,
                "cmdline_hex": cmdline.hex(),
                "decision": decision,
            }
            for case_id, item_set, cmdline, decision in cases
        ],
    }
    # The model and the recorded decisions agree by construction
    # (tests/unit/test_snp_platform_transcript.py re-checks).
    for case in document["cases"]:
        expected = decide(
            transcripts[case["item_set"]], bytes.fromhex(case["cmdline_hex"])
        )
        if expected != case["decision"]:
            raise AssertionError(f"case {case['id']}: model {expected}")
    return document


def _named_items(loader: bytes, blobs: dict[str, bytes]) -> list[tuple[str, bytes]]:
    names = ["etc/table-loader"]
    for offset in range(0, len(loader), LOADER_ENTRY_SIZE):
        entry = loader[offset : offset + LOADER_ENTRY_SIZE]
        if struct.unpack_from("<I", entry)[0] == ALLOCATE:
            names.append(entry[4 : 4 + FNAME_SIZE].split(b"\0", 1)[0].decode("ascii"))
    items = loader_items(loader, blobs)
    return list(zip(names, items))


def render(document: dict) -> bytes:
    return (json.dumps(document, indent=1, sort_keys=True) + "\n").encode("ascii")


def main() -> int:
    OUTPUT.write_bytes(render(build()))
    print(f"wrote {OUTPUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
