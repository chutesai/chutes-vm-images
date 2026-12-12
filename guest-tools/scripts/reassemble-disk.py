#!/usr/bin/env python3
"""Reassemble GPT partitions into a fresh sparse disk with version-derived GUIDs.

Input: an offline raw regular disk whose root and boot filesystems are already reconstructed.
Partition sizes, allocation, boot code and partition bytes are kept; gaps between partitions are not
copied. EFI/BIOS bytes are locked base-image inputs. Each partition is copied in 4 MiB chunks and an
all-zero chunk stays a hole, so the output's bytes and hole map do not depend on the source's holes.
"""

from __future__ import annotations
import argparse
import errno
import os
import struct
import tempfile
import uuid
import zlib
from pathlib import Path

SECTOR = 512
CHUNK = 4 * 1024 * 1024
ZERO = bytes(CHUNK)


def stable_uuid(namespace: str, purpose: str) -> uuid.UUID:
    return uuid.uuid5(uuid.NAMESPACE_URL, f"chutes-disk-v1:{namespace}:{purpose}")


def read_layout(
    source: Path,
) -> tuple[bytes, bytearray, bytearray, list[tuple[int, int]]]:
    if source.is_symlink() or not source.is_file() or source.stat().st_size % SECTOR:
        raise ValueError("source must be one sector-aligned offline raw regular file")
    with source.open("rb") as handle:
        mbr = handle.read(SECTOR)
        header = bytearray(handle.read(SECTOR))
        if mbr[510:512] != b"\x55\xaa" or header[:8] != b"EFI PART":
            raise ValueError("only protective-MBR GPT disks are supported")
        header_size = struct.unpack_from("<I", header, 12)[0]
        stored_crc = struct.unpack_from("<I", header, 16)[0]
        if not 92 <= header_size <= SECTOR:
            raise ValueError("invalid GPT header size")
        struct.pack_into("<I", header, 16, 0)
        if zlib.crc32(header[:header_size]) != stored_crc:
            raise ValueError("GPT header checksum differs")
        entry_lba, count, entry_size, entry_crc = struct.unpack_from(
            "<QIII", header, 72
        )
        if entry_size != 128 or not 1 <= count <= 1024 or entry_lba != 2:
            raise ValueError("unsupported GPT entry geometry")
        handle.seek(entry_lba * SECTOR)
        table = bytearray(handle.read(count * entry_size))
        if zlib.crc32(table) != entry_crc:
            raise ValueError("GPT entry checksum differs")
    extents = []
    disk_sectors = source.stat().st_size // SECTOR
    minimum_usable = 2 + (len(table) + SECTOR - 1) // SECTOR
    for index in range(count):
        offset = index * entry_size
        if table[offset : offset + 16] == bytes(16):
            table[offset : offset + entry_size] = bytes(entry_size)
            continue
        first, last = struct.unpack_from("<QQ", table, offset + 32)
        if (
            not minimum_usable
            <= first
            <= last
            < disk_sectors - (len(table) + SECTOR - 1) // SECTOR - 1
        ):
            raise ValueError("partition is outside GPT usable space")
        if any(
            first <= old_last and old_first <= last for old_first, old_last in extents
        ):
            raise ValueError("overlapping GPT partitions")
        extents.append((first, last))
    return mbr, header, table, sorted(extents)


def wholly_hole(descriptor: int, start: int, end: int, size: int) -> bool:
    """True when the source holds no data byte in [start, end) (SEEK_DATA); a filesystem without
    SEEK_DATA reports no hole, so every chunk is read."""
    if end > size:
        return False
    try:
        data = os.lseek(descriptor, start, os.SEEK_DATA)
    except OSError as error:
        if error.errno == errno.ENXIO:  # a hole from start to the end of the file
            return True
        if error.errno == errno.EINVAL:
            return False
        raise
    return data >= end


def reassemble(source: Path, output: Path, namespace: str) -> None:
    if not namespace or output.exists() or output.resolve() == source.resolve():
        raise ValueError("fresh output and explicit release namespace are required")
    mbr, header, table, extents = read_layout(source)
    sectors = source.stat().st_size // SECTOR
    count = struct.unpack_from("<I", header, 80)[0]
    for index in range(count):
        offset = index * 128
        if table[offset : offset + 16] != bytes(16):
            table[offset + 16 : offset + 32] = stable_uuid(
                namespace, f"partition-{index + 1}"
            ).bytes_le
    entry_sectors = (len(table) + SECTOR - 1) // SECTOR
    header[56:72] = stable_uuid(namespace, "disk").bytes_le
    struct.pack_into("<Q", header, 32, sectors - 1)
    struct.pack_into("<Q", header, 48, sectors - entry_sectors - 2)
    struct.pack_into("<I", header, 88, zlib.crc32(table))
    size = struct.unpack_from("<I", header, 12)[0]
    struct.pack_into("<I", header, 16, 0)
    struct.pack_into("<I", header, 16, zlib.crc32(header[:size]))
    backup = bytearray(header)
    struct.pack_into("<Q", backup, 24, sectors - 1)
    struct.pack_into("<Q", backup, 32, 1)
    struct.pack_into("<Q", backup, 72, sectors - entry_sectors - 1)
    struct.pack_into("<I", backup, 16, 0)
    struct.pack_into("<I", backup, 16, zlib.crc32(backup[:size]))
    fd, temporary = tempfile.mkstemp(prefix=".reassemble-", dir=output.parent)
    try:
        # A second open file answers the hole queries, so they never move the
        # buffered reader's position.
        with os.fdopen(fd, "w+b") as target, source.open("rb") as origin, open(
            source, "rb", buffering=0
        ) as hole_map:
            holes = hole_map.fileno()
            source_bytes = os.fstat(holes).st_size
            target.truncate(source.stat().st_size)
            target.write(mbr[:440] + bytes(6) + mbr[446:])
            target.write(header)
            target.write(table)
            for first, last in extents:
                position = first * SECTOR
                end = (last + 1) * SECTOR
                while position < end:
                    length = min(CHUNK, end - position)
                    if wholly_hole(holes, position, position + length, source_bytes):
                        position += length
                        continue
                    origin.seek(position)
                    data = origin.read(length)
                    if len(data) != length:
                        raise ValueError("truncated source partition")
                    if data != ZERO[:length]:
                        target.seek(position)
                        target.write(data)
                    position += length
            target.seek((sectors - entry_sectors - 1) * SECTOR)
            target.write(table)
            target.seek((sectors - 1) * SECTOR)
            target.write(backup)
            target.flush()
            os.fsync(target.fileno())
        os.replace(temporary, output)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--uuid-namespace", required=True)
    args = parser.parse_args()
    reassemble(args.source, args.output, args.uuid_namespace)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
