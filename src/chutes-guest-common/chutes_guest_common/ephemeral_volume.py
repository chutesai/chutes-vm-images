"""Per-boot LUKS2 authenticated-encryption volumes with a memory-only header.

The host owns every byte of a scratch device, so a per-boot scratch volume is formatted every boot
under ``EPHEMERAL_INTEGRITY_POLICY`` (``aes-xts-plain64`` with ``hmac(sha256)`` sector tags): a
tampered or foreign sector reads as an I/O error. The 64-byte key is random per boot and zeroed on
every exit; the detached header lives only in a memfd. ``prepare_ephemeral_volume`` refuses a device
whose logical block exceeds 4096 bytes, formats and validates the header copy, opens it, asserts the
crypt and ``_dif`` tables and pre-writes block 0 and the first block of every 128 MiB group (a
read-modify-write of a never-written sector fails with EIO; callers also run mkfs with
``lazy_itable_init=0``).

Those tags sit on the host's device, so within a boot the host can replay an earlier valid
(ciphertext, tag) pair; secrets and control state never live on it. ``prepare_memory_tagged_volume``
(``--in-memory-tags``) closes that gap: a dm-integrity layer below the encryption keeps one SHA-256
tag per 4 KiB block in a sealed memfd behind an autoclear loop device, under
``EPHEMERAL_OVER_MEMORY_TAGS_POLICY``. A replayed, swapped or unwritten block then reads as
``EILSEQ``/``EIO``; the tags cost at most 1/128 of the device in guest memory.

``main`` (``python -m`` this module ``--device D --mapper M``) is the scratch unit's entry point; it
logs to stderr only and exits non-zero on any refusal. The image loads the kernel modules.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import errno
import fcntl
import json
import mmap
import os
import stat
import struct
import sys
from typing import Awaitable, Callable, Optional

from chutes_guest_common import luks_policy
from chutes_guest_common.luks_policy import (
    EPHEMERAL_INTEGRITY_POLICY,
    EPHEMERAL_OVER_MEMORY_TAGS_POLICY,
    HeaderCopy,
    LuksPolicy,
    LuksPolicyError,
)

KEY_BYTES = 64
PREWRITE_BLOCK_BYTES = 4096
PREWRITE_GROUP_BYTES = 128 * 1024 * 1024
# ioctl(2) BLKSSZGET (linux/fs.h _IO(0x12, 104)): the device's logical block size as an int.
_BLKSSZGET = 0x1268

# (argv, secret=None, *, pass_fds=()) -> stdout bytes; raises on a non-zero exit.
Command = Callable[..., Awaitable[bytes]]

# O_DIRECT block writes go through these names so tests can record them without touching the
# process-wide os functions the header copy itself uses.
_open = os.open
_pwrite = os.pwrite
_fsync = os.fsync
_close = os.close


class EphemeralVolumeError(RuntimeError):
    """A command of the ephemeral-volume flow failed (never carries key material)."""


def _read_region(fd: int, policy: LuksPolicy) -> bytes:
    def read(length: int, offset: int) -> bytes:
        chunks = []
        done = 0
        while done < length:
            chunk = os.pread(fd, length - done, offset + done)
            if not chunk:
                break
            chunks.append(chunk)
            done += len(chunk)
        return b"".join(chunks)

    return luks_policy.read_header_region(read, policy)


def _logical_block_size(path: str) -> int:
    """The logical block size of the block device ``path`` (``BLKSSZGET``)."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
    except OSError as exc:
        raise LuksPolicyError(
            "device_block_size", f"{path}: cannot open ({exc.strerror})"
        ) from exc
    try:
        if not stat.S_ISBLK(os.fstat(fd).st_mode):
            raise LuksPolicyError("device_block_size", f"{path} is not a block device")
        try:
            raw = fcntl.ioctl(fd, _BLKSSZGET, bytes(4))
        except OSError as exc:
            raise LuksPolicyError(
                "device_block_size", f"{path}: BLKSSZGET failed ({exc.strerror})"
            ) from exc
        return struct.unpack("i", raw)[0]
    finally:
        os.close(fd)


def _check_device_fits(data_device: str, policy: LuksPolicy) -> None:
    """Refuse, before any write, a device whose logical block exceeds the encryption sector.

    I/O to a block device is issued in whole logical blocks, so an encryption sector smaller
    than the device's logical block cannot be written on its own: the policy's 4096-byte sector
    needs a logical block size of at most 4096 (512 and 4096 both fit).
    """
    block = _logical_block_size(data_device)
    if block <= 0 or block > policy.sector_size_for_format:
        raise LuksPolicyError(
            "device_block_size",
            f"{data_device} has {block}-byte logical blocks; the policy encrypts "
            f"{policy.sector_size_for_format}-byte sectors and needs logical blocks of at most "
            "that size",
        )


def _mapping_bytes(fields: dict) -> int:
    sectors = luks_policy.status_number(fields, "size")
    if sectors is None:
        raise LuksPolicyError("active_table", "size: None")
    size = sectors * luks_policy.SECTOR_BYTES
    if size < PREWRITE_BLOCK_BYTES:
        raise LuksPolicyError("active_table", "mapping is smaller than one block")
    return size


def prewrite_offsets(size_bytes: int) -> list:
    """Block 0 and the first 4 KiB block of every 128 MiB group below ``size_bytes``."""
    return [
        offset
        for offset in range(0, size_bytes, PREWRITE_GROUP_BYTES)
        if offset + PREWRITE_BLOCK_BYTES <= size_bytes
    ]


def _write_zero_blocks(path: str, offsets: list) -> None:
    buffer = mmap.mmap(-1, PREWRITE_BLOCK_BYTES)  # page-aligned, zero-filled
    try:
        fd = _open(path, os.O_WRONLY | os.O_DIRECT | os.O_CLOEXEC)
        try:
            for offset in offsets:
                written = _pwrite(fd, buffer, offset)
                if written != PREWRITE_BLOCK_BYTES:
                    raise EphemeralVolumeError(f"short pre-write at {offset}")
            _fsync(fd)
        finally:
            _close(fd)
    finally:
        buffer.close()


async def prepare_ephemeral_volume(
    data_device: str,
    mapper: str,
    *,
    command: Command,
    policy: LuksPolicy = EPHEMERAL_INTEGRITY_POLICY,
    size_sectors: Optional[int] = None,
) -> HeaderCopy:
    """Format, validate, open, assert and pre-write a per-boot integrity volume.

    Returns the validated ``HeaderCopy`` (the caller closes it). Raises ``LuksPolicyError`` for a
    policy refusal and whatever ``command`` raises for a failed command; once the mapping exists,
    every failure closes it before re-raising. ``mkfs``/``mount`` stay with the caller.
    """
    if not policy.detached_header or policy.integrity is None:
        raise ValueError("an ephemeral volume needs a detached-header integrity policy")
    if size_sectors is not None and (
        not isinstance(size_sectors, int)
        or isinstance(size_sectors, bool)
        or size_sectors <= 0
    ):
        raise ValueError("size_sectors must be a positive integer")
    sector_units = policy.sector_size_for_format // luks_policy.SECTOR_BYTES
    if size_sectors is not None and size_sectors % sector_units:
        raise ValueError(
            f"size_sectors must be a multiple of {sector_units} "
            f"({policy.sector_size_for_format}-byte encryption sectors)"
        )
    _check_device_fits(data_device, policy)
    key = bytearray(os.urandom(KEY_BYTES))
    copy: Optional[HeaderCopy] = None
    try:
        header_fd = luks_policy.open_detached_header_file(policy)
        try:
            header_path = f"/proc/self/fd/{header_fd}"
            await command(
                luks_policy.format_argv(data_device, policy, header_path=header_path),
                key,
                pass_fds=(header_fd,),
            )
            header_bytes = os.fstat(header_fd).st_size
            if header_bytes != luks_policy.detached_header_bytes(policy):
                raise LuksPolicyError(
                    "header_size",
                    f"detached header is {header_bytes} bytes after luksFormat",
                )
            region = await asyncio.to_thread(_read_region, header_fd, policy)
        finally:
            os.close(header_fd)
        copy = HeaderCopy.from_region(region, policy)
        copy.validate(
            json.loads(
                await command(luks_policy.dump_argv(copy), pass_fds=(copy.memfd,))
            )
        )
        argv = luks_policy.open_argv(data_device, mapper, copy, batch_mode=True)
        if size_sectors is not None:
            argv[-2:-2] = ["--size", str(size_sectors)]
        await command(argv, key, pass_fds=(copy.memfd,))
        try:
            status = await command(
                luks_policy.status_argv(mapper, copy), pass_fds=(copy.memfd,)
            )
            crypt_table = await command(luks_policy.crypt_table_argv(mapper))
            fields = luks_policy.assert_status(
                status.decode(),
                policy,
                data_device,
                copy.facts,
                crypt_table=crypt_table.decode(),
            )
            luks_policy.assert_integrity_status(
                (await command(luks_policy.integrity_table_argv(mapper))).decode(),
                policy,
                data_device,
                copy.facts,
            )
            offsets = prewrite_offsets(_mapping_bytes(fields))
            await asyncio.to_thread(
                _write_zero_blocks, f"/dev/mapper/{mapper}", offsets
            )
        except BaseException:
            # The refusal (or failure) is what the caller reports; a failing close must not
            # replace it.
            with contextlib.suppress(Exception):
                await command(["cryptsetup", "close", mapper])
            raise
        return copy
    except BaseException:
        if copy is not None:
            copy.close()
        raise
    finally:
        key[:] = b"\0" * len(key)


# --- The integrity tags in guest memory --------------------------------------------------------

TAG_HASH = "sha256"
TAG_BYTES = 32
TAG_BLOCK_BYTES = 4096
# Room beyond the tags for the dm-integrity superblock and the journal integritysetup sizes to fit
# (cryptsetup 2.8.4 uses about 0.9 MiB; with less the kernel refuses the table).
TAG_STORE_SLACK_BYTES = 1024 * 1024
TAGS_SUFFIX = "-tags"
# The only options the tags table may carry besides its geometry. ``allow_discards`` and the
# recalculation options would let a block be read without its tag; the journal key options do not
# apply (no journal, unkeyed hash).
_TAG_TABLE_OPTIONS = frozenset(
    {
        "meta_device",
        "block_size",
        "journal_sectors",
        "interleave_sectors",
        "buffer_sectors",
        "fix_padding",
        "fix_hmac",
        "internal_hash",
    }
)
# linux/loop.h and linux/fs.h.
_LOOP_CONTROL = "/dev/loop-control"
_LOOP_CTL_GET_FREE = 0x4C82
_LOOP_CONFIGURE = 0x4C0A
_LO_FLAGS_AUTOCLEAR = 4
_LO_NAME_SIZE = 64
_BLKGETSIZE64 = 0x80081272
# struct loop_config {u32 fd; u32 block_size; struct loop_info64 info; u64 __reserved[8];}, with
# loop_info64 {u64 device, inode, rdevice, offset, sizelimit; u32 number, encrypt_type,
# encrypt_key_size, flags; u8 file_name[64], crypt_name[64], encrypt_key[32]; u64 init[2];}.
_LOOP_CONFIG = struct.Struct("=II5Q4I64s64s32s2Q8Q")
_LOOP_ATTACH_TRIES = 8
# linux/fcntl.h F_ADD_SEALS (F_LINUX_SPECIFIC_BASE + 9) and the seal bits, the same on every
# architecture; the image's CPython does not export them.
_F_ADD_SEALS = 1033
_F_SEAL_SEAL = 0x0001
_F_SEAL_SHRINK = 0x0002
_F_SEAL_GROW = 0x0004


def tag_store_bytes(data_bytes: int) -> int:
    """The tag store for a data device of ``data_bytes``: one tag per whole 4 KiB block (a
    partial last block is not mapped) plus the superblock and journal slack."""
    return (data_bytes // TAG_BLOCK_BYTES) * TAG_BYTES + TAG_STORE_SLACK_BYTES


def _device_bytes(path: str) -> int:
    """The size of the block device ``path`` in bytes (``BLKGETSIZE64``)."""
    fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
    try:
        if not stat.S_ISBLK(os.fstat(fd).st_mode):
            raise LuksPolicyError("tag_store", f"{path} is not a block device")
        raw = fcntl.ioctl(fd, _BLKGETSIZE64, bytes(8))
        return struct.unpack("=Q", raw)[0]
    finally:
        os.close(fd)


def _device_number(path: str) -> str:
    """``major:minor`` of the block device ``path`` (the form device-mapper tables use)."""
    info = os.stat(path)
    if not stat.S_ISBLK(info.st_mode):
        raise LuksPolicyError("tag_store", f"{path} is not a block device")
    return f"{os.major(info.st_rdev)}:{os.minor(info.st_rdev)}"


def _loop_config(backing_fd: int, name: str) -> bytes:
    file_name = name.encode("ascii")[: _LO_NAME_SIZE - 1]
    return _LOOP_CONFIG.pack(
        backing_fd,
        0,  # block_size: the loop default (512)
        *(
            0,
            0,
            0,
            0,
            0,
        ),  # device, inode, rdevice, offset, sizelimit (0: the whole file)
        *(
            0,
            0,
            0,
            _LO_FLAGS_AUTOCLEAR,
        ),  # number, encrypt_type, encrypt_key_size, flags
        file_name,
        b"",
        b"",
        *(0, 0),
        *(0,) * 8,
    )


def attach_tag_store(name: str, size: int) -> tuple:
    """Back a free loop device with a fresh memfd of ``size`` bytes; return ``(path, fd)``.

    The memfd is sealed against resizing and the loop device has autoclear, so it detaches when its
    last opener closes it: the caller keeps ``fd`` open until the dm-integrity table holds the
    device.
    """
    memfd = os.memfd_create(name, os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
    try:
        os.ftruncate(memfd, size)
        fcntl.fcntl(memfd, _F_ADD_SEALS, _F_SEAL_SHRINK | _F_SEAL_GROW | _F_SEAL_SEAL)
        control = os.open(_LOOP_CONTROL, os.O_RDWR | os.O_CLOEXEC)
        try:
            for _attempt in range(_LOOP_ATTACH_TRIES):
                path = f"/dev/loop{fcntl.ioctl(control, _LOOP_CTL_GET_FREE)}"
                loop = os.open(path, os.O_RDWR | os.O_CLOEXEC)
                try:
                    fcntl.ioctl(loop, _LOOP_CONFIGURE, _loop_config(memfd, name))
                except OSError as exc:
                    os.close(loop)
                    if exc.errno == errno.EBUSY:
                        continue  # another process configured this device first
                    raise
                return path, loop
            raise EphemeralVolumeError("no free loop device for the tag store")
        finally:
            os.close(control)
    finally:
        os.close(memfd)


def _read_sysfs(path: str) -> str:
    with open(path, encoding="ascii") as handle:
        return handle.read().strip()


def assert_tag_store(loop_path: str, name: str, size: int) -> None:
    """The loop device is the fresh memfd tag store: its backing file is the memfd ``name``
    (``/memfd:<name> (deleted)``), autoclear is set, it is writable and it has ``size`` bytes.
    """
    base = f"/sys/block/{os.path.basename(loop_path)}"
    observed = {
        "backing_file": _read_sysfs(f"{base}/loop/backing_file"),
        "autoclear": _read_sysfs(f"{base}/loop/autoclear"),
        "ro": _read_sysfs(f"{base}/ro"),
        "size": _read_sysfs(f"{base}/size"),
    }
    expected = {
        "backing_file": f"/memfd:{name} (deleted)",
        "autoclear": "1",
        "ro": "0",
        "size": str(size // luks_policy.SECTOR_BYTES),
    }
    for key, value in expected.items():
        if observed[key] != value:
            raise LuksPolicyError("tag_store", f"{loop_path} {key}: {observed[key]!r}")


def tag_format_argv(tag_device: str, data_device: str) -> list:
    """``integritysetup format`` of the tag store as ``data_device``'s metadata device."""
    return [
        "integritysetup",
        "format",
        tag_device,
        "--data-device",
        data_device,
        "--integrity",
        TAG_HASH,
        "--tag-size",
        str(TAG_BYTES),
        "--sector-size",
        str(TAG_BLOCK_BYTES),
        "--no-wipe",
        "--batch-mode",
    ]


def tag_open_argv(tag_device: str, data_device: str, name: str) -> list:
    """``integritysetup open`` without a journal (the volume is re-formatted every boot)."""
    return [
        "integritysetup",
        "open",
        tag_device,
        name,
        "--data-device",
        data_device,
        "--integrity",
        TAG_HASH,
        "--integrity-no-journal",
    ]


def assert_tag_table(
    table: str, *, data_number: str, tag_number: str, blocks: int
) -> None:
    """``dmsetup table <mapper>-tags`` is exactly the tags-in-memory integrity target.

    One ``integrity`` target from 0 over all ``blocks`` 4 KiB blocks of the data device
    (``data_number``) at offset 0, tag size 32, mode ``D`` (direct, no journal), its option
    count right, ``meta_device`` the tag store (``tag_number``), ``block_size:4096``,
    ``internal_hash:sha256`` with no key, and no option outside ``_TAG_TABLE_OPTIONS``.
    """
    lines = [line.strip() for line in table.splitlines() if line.strip()]
    if len(lines) != 1:
        raise LuksPolicyError("tag_table", f"targets: {len(lines)}")
    parts = lines[0].split()
    # <start> <length> integrity <dev> <offset> <tag size> <mode> <#opt> <opt>...
    if len(parts) < 8 or parts[2] != "integrity":
        raise LuksPolicyError("tag_table", "not one integrity target")
    try:
        start, length, offset, tag_size, count = (
            int(parts[0]),
            int(parts[1]),
            int(parts[4]),
            int(parts[5]),
            int(parts[7]),
        )
    except ValueError as exc:
        raise LuksPolicyError("tag_table", "table fields") from exc
    options = parts[8:]
    sectors = blocks * (TAG_BLOCK_BYTES // luks_policy.SECTOR_BYTES)
    expected = (
        ("start", start, 0),
        ("length", length, sectors),
        ("device", parts[3], data_number),
        ("offset", offset, 0),
        ("tag size", tag_size, TAG_BYTES),
        ("mode", parts[6], "D"),
        ("option count", count, len(options)),
    )
    for what, observed, wanted in expected:
        if observed != wanted:
            raise LuksPolicyError("tag_table", f"{what}: {observed!r}")
    values = {}
    for option in options:
        key, _separator, value = option.partition(":")
        if key not in _TAG_TABLE_OPTIONS or key in values:
            raise LuksPolicyError("tag_table", f"option {key!r}")
        values[key] = value
    for key, wanted in (
        ("meta_device", tag_number),
        ("block_size", str(TAG_BLOCK_BYTES)),
        ("internal_hash", TAG_HASH),
    ):
        if values.get(key) != wanted:
            # internal_hash is compared whole: a key would follow the algorithm after a colon.
            raise LuksPolicyError("tag_table", f"{key}: {values.get(key)!r}")


def assert_crypt_on(table: str, device_number: str) -> None:
    """``dmsetup table <mapper>`` is one crypt target from 0 whose device is ``device_number``
    (the tags device) at offset 0. Only those fields are read: never the key field."""
    lines = [line.strip() for line in table.splitlines() if line.strip()]
    if len(lines) != 1:
        raise LuksPolicyError("active_table", f"crypt targets: {len(lines)}")
    # <start> <length> crypt <cipher> <key> <iv_offset> <device> <offset> [<#opt> <opt>...]
    parts = lines[0].split()
    if len(parts) < 8 or parts[2] != "crypt" or parts[0] != "0":
        raise LuksPolicyError("active_table", "crypt table: not one crypt target at 0")
    if parts[6] != device_number:
        raise LuksPolicyError("active_table", f"crypt device: {parts[6]!r}")
    if parts[7] != "0":
        raise LuksPolicyError("active_table", f"crypt offset: {parts[7]!r}")


async def prepare_memory_tagged_volume(
    data_device: str,
    mapper: str,
    *,
    command: Command,
    policy: LuksPolicy = EPHEMERAL_OVER_MEMORY_TAGS_POLICY,
) -> HeaderCopy:
    """Open a per-boot volume whose dm-integrity tags live in guest memory, LUKS2 above it.

    Returns the validated ``HeaderCopy`` of the crypt layer (the caller closes it). Raises
    ``LuksPolicyError`` for a refusal and whatever ``command`` raises for a failed command; every
    failure closes what it opened before re-raising. ``mkfs``/``mount`` stay with the caller.
    """
    if not policy.detached_header or policy.integrity is not None:
        raise ValueError(
            "the layer over the memory tags is a detached-header policy without integrity"
        )
    _check_device_fits(data_device, policy)
    blocks = _device_bytes(data_device) // TAG_BLOCK_BYTES
    if blocks < 1:
        raise LuksPolicyError("tag_store", f"{data_device} is smaller than one block")
    tags = f"{mapper}{TAGS_SUFFIX}"
    tags_device = f"/dev/mapper/{tags}"
    store_bytes = tag_store_bytes(blocks * TAG_BLOCK_BYTES)
    key = bytearray(os.urandom(KEY_BYTES))
    copy: Optional[HeaderCopy] = None
    loop_fd: Optional[int] = None
    tags_open = crypt_open = False
    try:
        loop_path, loop_fd = attach_tag_store(tags, store_bytes)
        assert_tag_store(loop_path, tags, store_bytes)
        await command(tag_format_argv(loop_path, data_device))
        await command(tag_open_argv(loop_path, data_device, tags))
        tags_open = True
        # The tags mapping holds the loop device now; this descriptor would only keep it alive.
        os.close(loop_fd)
        loop_fd = None
        assert_tag_table(
            (await command(["dmsetup", "table", tags])).decode(),
            data_number=_device_number(data_device),
            tag_number=_device_number(loop_path),
            blocks=blocks,
        )
        header_fd = luks_policy.open_detached_header_file(policy)
        try:
            header_path = f"/proc/self/fd/{header_fd}"
            await command(
                luks_policy.format_argv(tags_device, policy, header_path=header_path),
                key,
                pass_fds=(header_fd,),
            )
            header_bytes = os.fstat(header_fd).st_size
            if header_bytes != luks_policy.detached_header_bytes(policy):
                raise LuksPolicyError(
                    "header_size",
                    f"detached header is {header_bytes} bytes after luksFormat",
                )
            region = await asyncio.to_thread(_read_region, header_fd, policy)
        finally:
            os.close(header_fd)
        copy = HeaderCopy.from_region(region, policy)
        copy.validate(
            json.loads(
                await command(luks_policy.dump_argv(copy), pass_fds=(copy.memfd,))
            )
        )
        await command(
            luks_policy.open_argv(tags_device, mapper, copy, batch_mode=True),
            key,
            pass_fds=(copy.memfd,),
        )
        crypt_open = True
        status = await command(
            luks_policy.status_argv(mapper, copy), pass_fds=(copy.memfd,)
        )
        fields = luks_policy.assert_status(
            status.decode(), policy, tags_device, copy.facts
        )
        assert_crypt_on(
            (await command(["dmsetup", "table", mapper])).decode(),
            _device_number(tags_device),
        )
        offsets = prewrite_offsets(_mapping_bytes(fields))
        await asyncio.to_thread(_write_zero_blocks, f"/dev/mapper/{mapper}", offsets)
        return copy
    except BaseException:
        # The refusal (or failure) is what the caller reports; a failing close must not
        # replace it.
        if crypt_open:
            with contextlib.suppress(Exception):
                await command(["cryptsetup", "close", mapper])
        if tags_open:
            with contextlib.suppress(Exception):
                await command(["integritysetup", "close", tags])
        if copy is not None:
            copy.close()
        raise
    finally:
        if loop_fd is not None:
            os.close(loop_fd)
        key[:] = b"\0" * len(key)


async def _subprocess_command(argv, secret=None, *, pass_fds=()):
    process = await asyncio.create_subprocess_exec(
        *argv,
        stdin=(
            asyncio.subprocess.PIPE
            if secret is not None
            else asyncio.subprocess.DEVNULL
        ),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        pass_fds=pass_fds,
    )
    out, err = await process.communicate(bytes(secret) if secret is not None else None)
    if process.returncode:
        detail = err.decode("utf-8", errors="replace").strip()[-400:]
        raise EphemeralVolumeError(
            f"{' '.join(argv[:2])} exited {process.returncode}: {detail}"
        )
    return out


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m chutes_guest_common.ephemeral_volume",
        description="Open a per-boot integrity-protected scratch volume.",
    )
    parser.add_argument("--device", required=True)
    parser.add_argument("--mapper", required=True)
    parser.add_argument("--size-sectors", type=int, default=None)
    parser.add_argument(
        "--in-memory-tags",
        action="store_true",
        help="keep the integrity tags in guest memory (prepare_memory_tagged_volume)",
    )
    args = parser.parse_args(argv)
    if args.in_memory_tags and args.size_sectors is not None:
        parser.error("--in-memory-tags takes the whole device (no --size-sectors)")
    try:
        if args.in_memory_tags:
            copy = asyncio.run(
                prepare_memory_tagged_volume(
                    args.device, args.mapper, command=_subprocess_command
                )
            )
        else:
            copy = asyncio.run(
                prepare_ephemeral_volume(
                    args.device,
                    args.mapper,
                    command=_subprocess_command,
                    size_sectors=args.size_sectors,
                )
            )
    except LuksPolicyError as exc:
        print(f"ephemeral volume refused: {exc}", file=sys.stderr)
        return 1
    except (
        Exception
    ) as exc:  # noqa: BLE001 - one fixed message class per failure, no key material
        print(f"ephemeral volume failed: {exc}", file=sys.stderr)
        return 1
    copy.close()
    where = " (tags in guest memory)" if args.in_memory_tags else ""
    print(
        f"ephemeral integrity volume active at /dev/mapper/{args.mapper}{where}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
