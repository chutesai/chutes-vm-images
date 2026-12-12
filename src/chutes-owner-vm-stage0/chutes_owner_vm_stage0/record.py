"""The generation record and the filesystem counters.

The decrypted ``owner-os`` mapping holds the record at [0, 4 KiB): ``chutes-owner-vm/v1/generation\\0``
‖ canonical ``{vm_id, generation, stage0_release, written_at, ext4_kbytes_written, jbd2_sequence}``,
zero-padded. [4 KiB, 1 MiB) is reserved and ``owner-root`` is a dm-linear device from 1 MiB. Stage 0
reads the record before any mount.

What this detects: a whole-disk restore that also rolls back the record (generation below the
owner's floor). The counters (the ext4 superblock's lifetime kilobytes written and the journal's
sequence) must not be below the record's, which raises the cost of splicing a current record onto
an older disk. Not detected: a splice that keeps the newest record (and superblock
sectors), a restore to the last-unlock state, replay of old sectors.

A data volume (data-volumes/v1) carries the same format with its own label,
``chutes-owner-vm/v1/volume-generation\\0``, and names its ``volume_id`` instead of a VM, so the
protection follows the volume to any VM; an OS record and a volume record never decode as each other.
Stage 0 writes a volume record only from generation 1, so a generation-0 volume record is invalid.
"""

from __future__ import annotations

import re
import struct
from dataclasses import dataclass
from typing import Callable, Optional

from chutes_owner_vm_stage0 import protocol

RECORD_BYTES = 4096
ROOT_OFFSET_BYTES = 1024 * 1024
ROOT_OFFSET_SECTORS = ROOT_OFFSET_BYTES // 512
LABEL = protocol.GENERATION_LABEL.encode("ascii") + b"\0"
RECORD_KEYS = frozenset(
    {
        "vm_id",
        "generation",
        "stage0_release",
        "written_at",
        "ext4_kbytes_written",
        "jbd2_sequence",
    }
)
VOLUME_LABEL = protocol.VOLUME_GENERATION_LABEL.encode("ascii") + b"\0"
VOLUME_RECORD_KEYS = frozenset(
    {
        "volume_id",
        "generation",
        "stage0_release",
        "written_at",
        "ext4_kbytes_written",
        "jbd2_sequence",
    }
)
EXT4_SUPERBLOCK_OFFSET = 1024
EXT4_MAGIC = 0xEF53
_JOURNAL_SEQUENCE = re.compile(
    r"^Journal sequence:\s+0x([0-9a-fA-F]{1,16})\s*$", re.MULTILINE
)


class RecordInvalid(ValueError):
    """The record region holds something other than a valid record or zeros."""


@dataclass(frozen=True)
class Counters:
    ext4_kbytes_written: int
    jbd2_sequence: int

    def at_least(self, other: "Counters") -> bool:
        return (
            self.ext4_kbytes_written >= other.ext4_kbytes_written
            and self.jbd2_sequence >= other.jbd2_sequence
        )


@dataclass(frozen=True)
class Record:
    vm_id: str
    generation: int
    stage0_release: str
    written_at: int
    counters: Counters

    def document(self) -> dict:
        return {
            "vm_id": self.vm_id,
            "generation": self.generation,
            "stage0_release": self.stage0_release,
            "written_at": self.written_at,
            "ext4_kbytes_written": self.counters.ext4_kbytes_written,
            "jbd2_sequence": self.counters.jbd2_sequence,
        }


@dataclass(frozen=True)
class VolumeRecord:
    """A data volume's generation record: the OS record's fields, naming the volume."""

    volume_id: str
    generation: int
    stage0_release: str
    written_at: int
    counters: Counters

    def document(self) -> dict:
        return {
            "volume_id": self.volume_id,
            "generation": self.generation,
            "stage0_release": self.stage0_release,
            "written_at": self.written_at,
            "ext4_kbytes_written": self.counters.ext4_kbytes_written,
            "jbd2_sequence": self.counters.jbd2_sequence,
        }


def _encode(label: bytes, document: dict) -> bytes:
    raw = label + protocol.canonical(document)
    if len(raw) > RECORD_BYTES:
        raise ValueError("the generation record exceeds its 4 KiB region")
    return raw + bytes(RECORD_BYTES - len(raw))


def encode(record: Record) -> bytes:
    return _encode(LABEL, record.document())


def encode_volume(record: VolumeRecord) -> bytes:
    return _encode(VOLUME_LABEL, record.document())


def _decode_document(
    block: bytes, label: bytes, keys: frozenset, subject: str, what: str
) -> Optional[dict]:
    """The validated record document in ``block`` under ``label``; None for an all-zero region."""
    if len(block) != RECORD_BYTES:
        raise RecordInvalid("the record region is not 4 KiB")
    if not any(block):
        return None
    if not block.startswith(label):
        raise RecordInvalid("the record region carries no generation label")
    body = block[len(label) :]
    end = body.find(b"\0")
    text, padding = (body, b"") if end < 0 else (body[:end], body[end:])
    if any(padding):
        raise RecordInvalid("the record region has bytes after its padding")
    try:
        document = protocol.parse_json(text)
    except (ValueError, UnicodeDecodeError):
        raise RecordInvalid("the record is not JSON") from None
    if not isinstance(document, dict) or set(document) != keys:
        raise RecordInvalid("the record does not carry exactly its keys")
    if protocol.canonical(document) != text:
        raise RecordInvalid("the record is not canonical JSON")
    if not protocol.canonical_uuid(document[subject]):
        raise RecordInvalid(f"the record names no {what}")
    if not all(
        protocol.is_int(document[name])
        for name in ("generation", "written_at", "ext4_kbytes_written", "jbd2_sequence")
    ):
        raise RecordInvalid("the record's numbers are not non-negative integers")
    release = document["stage0_release"]
    if (
        not isinstance(release, str)
        or not 1 <= len(release) <= 128
        or not release.isprintable()
    ):
        raise RecordInvalid("the record names no stage-0 release")
    return document


def decode(block: bytes) -> Optional[Record]:
    """The record in ``block`` (the first 4 KiB of ``owner-os``); None for an all-zero region."""
    document = _decode_document(block, LABEL, RECORD_KEYS, "vm_id", "VM")
    if document is None:
        return None
    return Record(
        vm_id=document["vm_id"],
        generation=document["generation"],
        stage0_release=document["stage0_release"],
        written_at=document["written_at"],
        counters=Counters(document["ext4_kbytes_written"], document["jbd2_sequence"]),
    )


def decode_volume(block: bytes) -> Optional[VolumeRecord]:
    """A data volume's record (the first 4 KiB of ``ovol-<hex>``); None for an all-zero region. An OS
    record, another label or a generation below 1 is invalid."""
    document = _decode_document(
        block, VOLUME_LABEL, VOLUME_RECORD_KEYS, "volume_id", "volume"
    )
    if document is None:
        return None
    if document["generation"] < 1:
        raise RecordInvalid("a volume record starts at generation 1")
    return VolumeRecord(
        volume_id=document["volume_id"],
        generation=document["generation"],
        stage0_release=document["stage0_release"],
        written_at=document["written_at"],
        counters=Counters(document["ext4_kbytes_written"], document["jbd2_sequence"]),
    )


def ext4_kbytes_written(read: Callable[[int, int], bytes]) -> int:
    """``s_kbytes_written`` (le64 at superblock offset 0x178) from the raw superblock;
    ``read(length, offset)`` reads the unmounted ``owner-root``."""
    superblock = read(1024, EXT4_SUPERBLOCK_OFFSET)
    if len(superblock) != 1024:
        raise RecordInvalid("the ext4 superblock is short")
    (magic,) = struct.unpack_from("<H", superblock, 0x38)
    if magic != EXT4_MAGIC:
        raise RecordInvalid("owner-root is not an ext4 filesystem")
    (value,) = struct.unpack_from("<Q", superblock, 0x178)
    return value


def journal_sequence(dumpe2fs_header: str) -> int:
    """The journal's sequence from ``dumpe2fs -h``; 0 for a filesystem without a journal."""
    found = _JOURNAL_SEQUENCE.findall(dumpe2fs_header)
    if len(found) > 1:
        raise RecordInvalid("dumpe2fs printed two journal sequences")
    return int(found[0], 16) if found else 0
