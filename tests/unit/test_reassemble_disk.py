import errno
import importlib.util
import os
import struct
import sys
import uuid
import zlib
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "guest-tools/scripts/reassemble-disk.py"
spec = importlib.util.spec_from_file_location("reassemble_disk_fixture", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

UNIT_DIR = Path(__file__).resolve().parent
if str(UNIT_DIR) not in sys.path:
    sys.path.insert(0, str(UNIT_DIR))
import build_gate_testkit as gate  # noqa: E402


def fixture(path, gap):
    raw = bytearray(4096 * 512)
    raw[510:512] = b"\x55\xaa"
    header = bytearray(512)
    header[:8] = b"EFI PART"
    struct.pack_into("<III", header, 8, 0x10000, 92, 0)
    struct.pack_into("<QQQQ", header, 24, 1, 4095, 34, 4062)
    header[56:72] = uuid.uuid4().bytes_le
    table = bytearray(128 * 128)
    table[:16] = uuid.UUID("0fc63daf-8483-4772-8e79-3d69d8477de4").bytes_le
    table[16:32] = uuid.uuid4().bytes_le
    struct.pack_into("<QQ", table, 32, 2048, 3071)
    struct.pack_into("<QIII", header, 72, 2, 128, 128, zlib.crc32(table))
    struct.pack_into("<I", header, 16, zlib.crc32(header[:92]))
    raw[512:1024] = header
    raw[1024 : 1024 + len(table)] = table
    raw[100000:100016] = gap * 16
    raw[2048 * 512 : 2048 * 512 + 7] = b"payload"
    path.write_bytes(raw)


def test_reassembly_zeroes_gaps_and_derives_all_guids(tmp_path):
    for name, gap in (("a", b"a"), ("b", b"b")):
        fixture(tmp_path / f"{name}.raw", gap)
        module.reassemble(
            tmp_path / f"{name}.raw", tmp_path / f"{name}.assembled", "fixture-release"
        )
    first = (tmp_path / "a.assembled").read_bytes()
    assert first == (tmp_path / "b.assembled").read_bytes()
    assert first[100000:100016] == bytes(16)
    assert first[2048 * 512 : 2048 * 512 + 7] == b"payload"
    module.read_layout(tmp_path / "a.assembled")


def test_refuses_bad_gpt_before_creating_output(tmp_path):
    source = tmp_path / "bad.raw"
    source.write_bytes(bytes(4096))
    with pytest.raises(ValueError, match="GPT"):
        module.reassemble(source, tmp_path / "output", "fixture")
    assert not (tmp_path / "output").exists()


# Chunks lying wholly in a source hole are skipped without reading (SEEK_DATA),
# and the rest are zero-tested at C speed. The output's bytes and hole map must be those of the
# read-everything copy, on the same per-partition 4 MiB grid.
MIB = 1024 * 1024
CHUNK = 4 * MIB


def _sparse_gpt(path, partitions, total_sectors, writes):
    """A protective-MBR GPT disk; ``partitions`` are (first, last) LBAs; ``writes`` are
    (offset, bytes) written into an otherwise sparse file (zero bytes are written explicitly,
    so they are allocated data rather than a hole)."""
    header = bytearray(512)
    header[:8] = b"EFI PART"
    struct.pack_into("<III", header, 8, 0x10000, 92, 0)
    struct.pack_into("<QQQQ", header, 24, 1, total_sectors - 1, 34, total_sectors - 34)
    header[56:72] = uuid.uuid4().bytes_le
    table = bytearray(128 * 128)
    for index, (first, last) in enumerate(partitions):
        entry = index * 128
        table[entry : entry + 16] = uuid.UUID(
            "0fc63daf-8483-4772-8e79-3d69d8477de4"
        ).bytes_le
        table[entry + 16 : entry + 32] = uuid.uuid4().bytes_le
        struct.pack_into("<QQ", table, entry + 32, first, last)
    struct.pack_into("<QIII", header, 72, 2, 128, 128, zlib.crc32(table))
    struct.pack_into("<I", header, 16, zlib.crc32(header[:92]))
    with path.open("wb") as handle:
        handle.truncate(total_sectors * 512)
        handle.seek(510)
        handle.write(b"\x55\xaa")
        handle.seek(512)
        handle.write(header)
        handle.write(table)
        for offset, data in writes:
            handle.seek(offset)
            handle.write(data)


def _data_map(path):
    """The file's data segments as SEEK_DATA/SEEK_HOLE report them."""
    segments = []
    with path.open("rb") as handle:
        descriptor = handle.fileno()
        size = os.fstat(descriptor).st_size
        position = 0
        while position < size:
            try:
                start = os.lseek(descriptor, position, os.SEEK_DATA)
            except OSError as error:
                if error.errno == errno.ENXIO:
                    break
                raise
            end = os.lseek(descriptor, start, os.SEEK_HOLE)
            segments.append((start, end))
            position = end
    return segments


def _require_holes(path):
    """The SEEK_DATA tests need a filesystem that reports holes (a data segment after a hole); on
    one that does not they skip (``CHUTES_REQUIRE_BUILD_TESTS``).
    """
    if not any(start > 0 for start, _end in _data_map(path)):
        gate.unavailable(
            "this filesystem reports no holes (SEEK_DATA): nothing to skip"
        )


def _sparse_fixture(path):
    # Partition 1: 4 MiB data, 4 MiB written zeros, 8 MiB hole, a chunk whose data starts
    # mid-chunk, a chunk whose data ends mid-chunk, then a partial last chunk with data.
    first_one = 2048
    base_one = first_one * 512
    last_one = first_one + (26 * MIB + 3 * 512) // 512 - 1
    # Partition 2 starts off the 4 MiB disk grid: its own grid starts at its first sector.
    first_two = last_one + 1 + 7
    base_two = first_two * 512
    last_two = first_two + (12 * MIB) // 512 - 1
    total = last_two + 1 + 2048
    writes = [
        (base_one, os.urandom(CHUNK)),
        (base_one + CHUNK, bytes(CHUNK)),
        (base_one + 4 * CHUNK + CHUNK // 2, os.urandom(4096)),
        (base_one + 5 * CHUNK, os.urandom(8192)),
        (base_one + 6 * CHUNK, os.urandom(2 * MIB + 3 * 512)),
        (base_two + 4096, b"straddles nothing but starts late"),
        (base_two + 2 * CHUNK - 512, os.urandom(1024)),
    ]
    _sparse_gpt(path, [(first_one, last_one), (first_two, last_two)], total, writes)
    return [(first_one, last_one), (first_two, last_two)]


def test_hole_skipping_reassembly_equals_the_read_everything_copy(
    tmp_path, monkeypatch
):
    source = tmp_path / "disk.raw"
    extents = _sparse_fixture(source)
    _require_holes(source)
    module.reassemble(source, tmp_path / "fast.assembled", "fixture-release")
    with monkeypatch.context() as patch:
        patch.setattr(module, "wholly_hole", lambda *args: False)
        module.reassemble(source, tmp_path / "read-all.assembled", "fixture-release")
    fast = (tmp_path / "fast.assembled").read_bytes()
    assert fast == (tmp_path / "read-all.assembled").read_bytes()
    assert _data_map(tmp_path / "fast.assembled") == _data_map(
        tmp_path / "read-all.assembled"
    )
    original = source.read_bytes()
    for first, last in extents:
        assert (
            fast[first * 512 : (last + 1) * 512]
            == original[first * 512 : (last + 1) * 512]
        )
    # An all-zero chunk (written zeros or a hole) is a hole in the output, on the partition grid.
    base_one = extents[0][0] * 512
    data = _data_map(tmp_path / "fast.assembled")

    def allocated(start, end):
        return any(left < end and start < right for left, right in data)

    assert allocated(base_one, base_one + CHUNK)
    for chunk in (1, 2, 3):
        assert not allocated(base_one + chunk * CHUNK, base_one + (chunk + 1) * CHUNK)
    module.read_layout(tmp_path / "fast.assembled")


def test_hole_chunks_are_not_read(tmp_path, monkeypatch):
    source = tmp_path / "disk.raw"
    extents = _sparse_fixture(source)
    _require_holes(source)
    asked = []
    original = module.wholly_hole

    def spy(descriptor, start, end, size):
        result = original(descriptor, start, end, size)
        asked.append((start, end, result))
        return result

    monkeypatch.setattr(module, "wholly_hole", spy)
    module.reassemble(source, tmp_path / "out.assembled", "fixture-release")
    base_one = extents[0][0] * 512
    skipped = {start for start, _end, hole in asked if hole}
    assert {base_one + 2 * CHUNK, base_one + 3 * CHUNK} <= skipped
    # The written-zero chunk and the straddling chunks are read, never skipped.
    assert not {base_one + CHUNK, base_one + 4 * CHUNK, base_one + 5 * CHUNK} & skipped
    # Every chunk on each partition's own grid was considered exactly once.
    expected = []
    for first, last in extents:
        position, end = first * 512, (last + 1) * 512
        while position < end:
            expected.append((position, min(position + CHUNK, end)))
            position += CHUNK
    assert [(start, end) for start, end, _hole in asked] == expected


def test_wholly_hole_answers_from_seek_data(tmp_path, monkeypatch):
    path = tmp_path / "file"
    with path.open("wb") as handle:
        handle.truncate(16 * MIB)
        handle.seek(8 * MIB)
        handle.write(b"x")
    _require_holes(path)
    with path.open("rb", buffering=0) as handle:
        descriptor = handle.fileno()
        size = 16 * MIB
        assert module.wholly_hole(descriptor, 0, CHUNK, size)
        assert not module.wholly_hole(descriptor, CHUNK, 2 * CHUNK + 1, size)
        assert not module.wholly_hole(descriptor, 2 * CHUNK, 3 * CHUNK, size)
        # A trailing hole (ENXIO) is a hole; a range past the end never is.
        assert module.wholly_hole(descriptor, 3 * CHUNK, 4 * CHUNK, size)
        assert not module.wholly_hole(descriptor, 3 * CHUNK, 4 * CHUNK + 1, size)

        def no_seek_data(*args):
            raise OSError(errno.EINVAL, "SEEK_DATA unsupported")

        monkeypatch.setattr(module.os, "lseek", no_seek_data)
        assert not module.wholly_hole(descriptor, 0, CHUNK, size)

        def broken(*args):
            raise OSError(errno.EIO, "I/O error")

        monkeypatch.setattr(module.os, "lseek", broken)
        with pytest.raises(OSError):
            module.wholly_hole(descriptor, 0, CHUNK, size)


def test_a_truncated_source_partition_is_still_refused(tmp_path, monkeypatch):
    source = tmp_path / "disk.raw"
    _sparse_fixture(source)
    _mbr, _header, _table, extents = module.read_layout(source)
    last = extents[-1][1]
    original = module.read_layout

    def stale_layout(path):
        # The file shrinks after its layout was read: the last chunks lie past its end.
        result = original(path)
        with source.open("r+b") as handle:
            handle.truncate((last - 8) * 512)
        return result

    monkeypatch.setattr(module, "read_layout", stale_layout)
    with pytest.raises(ValueError, match="truncated source partition"):
        module.reassemble(source, tmp_path / "out.assembled", "fixture-release")
    assert not (tmp_path / "out.assembled").exists()
    assert not list(tmp_path.glob(".reassemble-*"))


def test_a_filesystem_without_holes_fails_the_seek_data_tests_under_the_gate(
    tmp_path, monkeypatch
):
    """The required-gate negative: a file whose data covers it entirely is what every file looks
    like on a filesystem that reports no holes, so _require_holes, which the three SEEK_DATA tests
    call, fails under CHUTES_REQUIRE_BUILD_TESTS=1 and skips without it."""
    dense = tmp_path / "dense"
    dense.write_bytes(b"\xa5" * (2 * CHUNK))
    assert _data_map(dense) == [(0, 2 * CHUNK)]
    # pytest's skip and fail outcomes are BaseExceptions; catching both here makes a helper that
    # skipped under the gate fail this test instead of skipping it.
    monkeypatch.setenv(gate.REQUIRE_VARIABLE, "1")
    gated = _outcome(_require_holes, dense)
    assert isinstance(gated, pytest.fail.Exception), repr(gated)
    assert "reports no holes" in str(gated) and gate.REQUIRE_VARIABLE in str(gated)
    monkeypatch.delenv(gate.REQUIRE_VARIABLE)
    ungated = _outcome(_require_holes, dense)
    assert isinstance(ungated, pytest.skip.Exception), repr(ungated)
    assert "reports no holes" in str(ungated)


def _outcome(function, *args):
    try:
        function(*args)
    # pytest's skip and fail outcomes are BaseExceptions, not Exceptions.
    except BaseException as outcome:
        return outcome
    return None
