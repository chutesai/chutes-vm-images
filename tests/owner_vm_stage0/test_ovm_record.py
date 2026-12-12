"""The generation record and the filesystem counters."""

import struct

import pytest
from chutes_owner_vm_stage0 import record as rec

from .conftest import VM_ID, a_record


def test_the_record_round_trips_in_its_4k_region():
    record = a_record(generation=9, counters=(123, 45))
    block = rec.encode(record)
    assert len(block) == 4096
    assert block.startswith(b"chutes-owner-vm/v1/generation\0{")
    assert rec.decode(block) == record


def test_an_all_zero_region_is_no_record():
    assert rec.decode(bytes(4096)) is None


@pytest.mark.parametrize(
    "block",
    [
        b"x" * 4096,
        (b"chutes-owner-vm/v1/generation\0{}").ljust(4096, b"\0"),
        (b"chutes-owner-vm/v1/generation\0" + b'{"a":1}').ljust(4096, b"\0"),
        rec.encode(a_record())[:-1] + b"\x01",
        rec.encode(a_record()).replace(b'"generation":3', b'"generation":-3'),
        rec.encode(a_record()).replace(
            VM_ID.encode(), b"not-a-uuid-at-all-not-a-uuid-at-all-"
        ),
        b"short",
    ],
)
def test_a_malformed_region_is_refused(block):
    with pytest.raises(rec.RecordInvalid):
        rec.decode(block)


def test_a_non_canonical_record_is_refused():
    block = rec.encode(a_record())
    spaced = block.replace(b'{"ext4', b'{ "ext4', 1)[:4096]
    with pytest.raises(rec.RecordInvalid):
        rec.decode(spaced)


def test_counters_must_not_go_back():
    assert rec.Counters(10, 5).at_least(rec.Counters(10, 5))
    assert rec.Counters(11, 6).at_least(rec.Counters(10, 5))
    assert not rec.Counters(9, 6).at_least(rec.Counters(10, 5))
    assert not rec.Counters(11, 4).at_least(rec.Counters(10, 5))


def test_kbytes_written_from_the_raw_superblock():
    image = bytearray(4096)
    struct.pack_into("<H", image, 1024 + 0x38, 0xEF53)
    struct.pack_into("<Q", image, 1024 + 0x178, 987654321)

    def read(length, offset):
        return bytes(image[offset : offset + length])

    assert rec.ext4_kbytes_written(read) == 987654321
    struct.pack_into("<H", image, 1024 + 0x38, 0)
    with pytest.raises(rec.RecordInvalid):
        rec.ext4_kbytes_written(read)


def test_the_journal_sequence_from_dumpe2fs():
    assert (
        rec.journal_sequence(
            "Journal features: x\nJournal sequence:          0x0000002a\n"
        )
        == 42
    )
    assert rec.journal_sequence("Filesystem features: ^has_journal\n") == 0
    with pytest.raises(rec.RecordInvalid):
        rec.journal_sequence("Journal sequence: 0x1\nJournal sequence: 0x2\n")


def test_the_root_starts_after_the_reserved_mib():
    assert rec.ROOT_OFFSET_BYTES == 1024 * 1024
    assert rec.ROOT_OFFSET_SECTORS == 2048
