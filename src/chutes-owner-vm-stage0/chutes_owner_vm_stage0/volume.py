"""The owner OS volume: device, LUKS2 + integrity, the record mapping and ``owner-root``.

- **Format:** the BYOVM volumes' ``BYOVM_INTEGRITY_POLICY`` (LUKS2 ``aes-xts-plain64`` + ``hmac(sha256)``, journal
  kept, tag wipe at format, argon2id, one keyslot, 16 MiB header, 4 KiB sectors), built only by
  ``chutes_guest_common.luks_policy.format_argv``. cryptsetup's own tag wipe has one writer; a volume
  with ``format_writers`` writes the same zeros through the same kind of mapping with several (``fill``).
- **Open:** the header region is read once from the pinned descriptor into memory, validated there
  and handed to cryptsetup as the detached header (``--header`` on the in-memory copy), and the live
  crypt and ``_dif`` tables are asserted (the ``chutes_vm_guest.mounts`` discipline).
- **Layout:** the decrypted ``owner-os`` mapping holds the generation record at [0, 4 KiB);
  ``owner-root`` is a dm-linear device over ``owner-os`` from 1 MiB.
- **Device:** bare metal, the SCSI serial derived from the declaration's ``volume_id``; GCP, the disk
  named ``owner-os`` (refused if it is the boot disk).
- **Mappings:** stage 0 reads and writes ``owner-os`` and ``owner-root`` through ``/dev/mapper/<name>``,
  which udev makes a symlink to the kernel's ``../dm-N`` node. The path is followed. The descriptor is
  kept only if it is a block device whose number is the one the kernel gives the mapping of that name
  (``/sys/block/dm-*/dm/name``). The dm-linear table of ``owner-root`` takes that same number.

Commands run through an injected runner (tests use a fake cryptsetup/dmsetup/e2fsprogs); the volume
key reaches cryptsetup only on stdin.
"""

from __future__ import annotations

import asyncio
import contextlib
import fcntl
import json
import mmap
import os
import re
import stat
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from chutes_owner_vm_stage0 import record as rec
from chutes_owner_vm_stage0.protocol import Refusal

OS_MAPPER = "owner-os"
ROOT_MAPPER = "owner-root"
FILL_MAPPER = "owner-fill"
FILL_BLOCK_BYTES = 1024 * 1024
BLANK_PROBE_BYTES = 32 * 1024 * 1024
COPY_BLOCK_BYTES = 4 * 1024 * 1024
GCP_DEVICE_NAME = "owner-os"
SYS_BLOCK = Path("/sys/block")
_DEVICE_NUMBER = re.compile(r"([0-9]+):([0-9]+)")


class MappingMismatch(RuntimeError):
    """A device-mapper path that is not the kernel's mapping of that name (never opened for I/O)."""


class CommandFailed(RuntimeError):
    """A stage-0 tool exited non-zero (its name and code only; never its output)."""

    def __init__(self, tool: str, returncode: int):
        self.tool = tool
        self.returncode = returncode
        super().__init__(f"{tool} exited {returncode}")


@dataclass
class Completed:
    returncode: int
    stdout: bytes


async def run(
    argv,
    *,
    stdin: Optional[bytes | bytearray] = None,
    pass_fds=(),
    check: bool = True,
) -> Completed:
    """Run a stage-0 tool (never one from the owner volume) with optional secret stdin (handed over as
    given: a key's bytearray is not copied into an immutable bytes first)."""
    process = await asyncio.create_subprocess_exec(
        *argv,
        stdin=(
            asyncio.subprocess.PIPE if stdin is not None else asyncio.subprocess.DEVNULL
        ),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        pass_fds=pass_fds,
    )
    out, _err = await process.communicate(stdin)
    if check and process.returncode:
        raise CommandFailed(Path(argv[0]).name, process.returncode)
    return Completed(int(process.returncode or 0), out)


@dataclass
class VolumeView:
    """What the volume holds before any key: ``blank``, ``luks2`` (validated header copy) or
    ``other`` (neither: never formatted over, never opened)."""

    state: str
    copy: Any = None  # chutes_guest_common.luks_policy.HeaderCopy

    def answer(self) -> dict:
        if self.state == "luks2":
            return {
                "state": "luks2",
                "header_sha256": self.copy.header_sha256,
                "header_bytes": self.copy.header_bytes,
                "luks_uuid": self.copy.luks_uuid,
            }
        if self.state == "blank":
            return {
                "state": "blank",
                "header_sha256": None,
                "header_bytes": None,
                "luks_uuid": None,
            }
        raise Refusal("luks_policy")

    def close(self) -> None:
        if self.copy is not None:
            self.copy.close()
            self.copy = None


# --- device resolution ------------------------------------------------------------------------------


def _whole_disk_name(device: Path) -> str:
    """The whole-disk block device name of ``device`` (itself when it is a whole disk)."""
    name = device.resolve().name
    sys_block = Path("/sys/class/block") / name
    if (sys_block / "partition").exists():
        return sys_block.resolve().parent.name
    return name


def _boot_disk_names() -> set:
    """The disks holding stage 0's own verity root and hash partitions."""
    names = set()
    for link in (
        Path("/dev/disk/by-label/chutes-root"),
        Path("/dev/disk/by-partlabel/chutes-hash"),
    ):
        if link.exists():
            names.add(_whole_disk_name(link))
    return names


def _open_block(path: Path) -> int:
    fd = os.open(path, os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    info = os.fstat(fd)
    if not stat.S_ISBLK(info.st_mode):
        os.close(fd)
        raise RuntimeError("the owner volume is not a block device")
    return fd


async def gcp_owner_device(run_command=run, *, dev_root: Path = Path("/dev")) -> Path:
    """GCP: the disk attached with ``deviceName: owner-os``. The udev names come first
    (``google-owner-os`` from the GCE naming rule, then the standard SCSI
    ``scsi-0Google_PersistentDisk_owner-os``); otherwise each NVMe namespace's identify data names
    its disk (the ``google_nvme_id`` rule, done here without its script). Refused when it is the
    boot disk or a partition."""
    boot = _boot_disk_names()
    by_id = dev_root / "disk/by-id"
    candidates = []
    for name in (
        f"google-{GCP_DEVICE_NAME}",
        f"scsi-0Google_PersistentDisk_{GCP_DEVICE_NAME}",
    ):
        link = by_id / name
        if link.is_symlink():
            candidates.append((dev_root / os.readlink(link).split("/")[-1]))
    if not candidates:
        for namespace in sorted(dev_root.glob("nvme*n*")):
            if (
                not re.fullmatch(r"nvme[0-9]+n[0-9]+", namespace.name)
                or namespace.name in boot
            ):
                continue
            result = await run_command(
                ["nvme", "id-ns", "-b", str(namespace)], check=False
            )
            if (
                result.returncode == 0
                and nvme_device_name(result.stdout) == GCP_DEVICE_NAME
            ):
                candidates.append(namespace)
    if len(candidates) != 1:
        raise RuntimeError("exactly one owner-os disk must be attached")
    device = candidates[0]
    if _whole_disk_name(device) != device.name or device.name in boot:
        raise RuntimeError("the owner-os disk is the boot disk or a partition")
    return device


def nvme_device_name(identify_namespace: bytes) -> Optional[str]:
    """The GCE disk name in an NVMe Identify Namespace page: vendor-specific bytes 384.. hold a
    JSON object ``{"device_name": ...}`` (what Google's ``google_nvme_id`` reads)."""
    vendor = bytes(identify_namespace[384:4096]).split(b"\0", 1)[0]
    try:
        document = json.loads(vendor.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None
    name = document.get("device_name") if isinstance(document, dict) else None
    return name if isinstance(name, str) else None


def mapping_device(name: str, *, sys_block: Path = SYS_BLOCK) -> int:
    """The device number the kernel gives the device-mapper mapping ``name``.

    The one ``/sys/block/dm-N`` whose ``dm/name`` is ``name``; its ``dev`` is ``major:minor``. DM
    names are unique, so anything other than exactly one match is refused."""
    wanted = name.encode("ascii")
    found = [
        entry
        for entry in sorted(sys_block.glob("dm-*"))
        if (entry / "dm" / "name").read_bytes().rstrip(b"\n") == wanted
    ]
    if len(found) != 1:
        raise MappingMismatch(f"the kernel has no single mapping named {name}")
    number = _DEVICE_NUMBER.fullmatch(
        (found[0] / "dev").read_text(encoding="ascii").strip()
    )
    if number is None:
        raise MappingMismatch(f"the kernel's {name} mapping has no device number")
    return os.makedev(int(number[1]), int(number[2]))


def fill(fd: int, writers: int, progress: Callable[[int], None]) -> None:
    """Zeros over the whole mapping, each writer on its own part: every sector gets its integrity tag. The
    first block is on the disk before any other, so that a start cut off here finds an empty record region
    and formats again. ``progress`` hears each new percent."""
    size = os.lseek(fd, 0, os.SEEK_END)
    zeros = memoryview(mmap.mmap(-1, FILL_BLOCK_BYTES))  # page-aligned, as direct I/O asks
    lock, failed = threading.Lock(), threading.Event()
    done = percent = 0

    def write(offset: int) -> None:
        nonlocal done, percent
        length = min(FILL_BLOCK_BYTES, size - offset)
        if os.pwrite(fd, zeros[:length], offset) != length:
            raise OSError("a write of the tag wipe was short")
        with lock:
            done += length
            now = done * 100 // size
            if now > percent:
                percent = now
                progress(now)

    def part(blocks: range) -> None:
        try:
            for block in blocks:
                if failed.is_set():
                    return
                write(block * FILL_BLOCK_BYTES)
        except BaseException:
            failed.set()
            raise

    write(0)
    os.fsync(fd)
    blocks = range(1, -(-size // FILL_BLOCK_BYTES))
    each = -(-len(blocks) // writers) or 1
    with ThreadPoolExecutor(writers) as pool:
        for result in [
            pool.submit(part, blocks[start : start + each])
            for start in range(0, len(blocks), each)
        ]:
            result.result()
    os.fsync(fd)


# --- the volume ----------------------------------------------------------------------------------------


class OwnerVolume:
    """One boot's view of the owner volume. The device descriptor is pinned for the boot."""

    # The LUKS mapping and the dm-linear filesystem mapping over it from 1 MiB, and the record format.
    crypt_mapper = OS_MAPPER
    fs_mapper = ROOT_MAPPER
    _decode_record = staticmethod(rec.decode)
    _encode_record = staticmethod(rec.encode)

    def __init__(
        self,
        *,
        resolve: Callable,
        run_command=run,
        mapper_dir: Path = Path("/dev/mapper"),
        sys_block: Path = SYS_BLOCK,
        policy=None,
        format_writers: int = 1,
    ):
        from chutes_guest_common.luks_policy import BYOVM_INTEGRITY_POLICY

        self.format_writers = format_writers
        self._resolve = resolve
        self.run = run_command
        self.mapper_dir = Path(mapper_dir)
        self.sys_block = Path(sys_block)
        self.policy = policy or BYOVM_INTEGRITY_POLICY
        self._stack = contextlib.ExitStack()
        self.fd: Optional[int] = None
        self.opened = False
        self.mapped = False

    # -- the pinned device --

    async def acquire(self) -> int:
        if self.fd is None:
            self.fd = await self._resolve(self._stack)
        return self.fd

    @property
    def device(self) -> str:
        return f"/proc/self/fd/{self.fd}"

    def release(self) -> None:
        self._stack.close()
        self.fd = None

    def _fd(self) -> int:
        if self.fd is None:
            raise RuntimeError("the owner volume is not acquired")
        return self.fd

    def _pread(self, length: int, offset: int) -> bytes:
        data = b""
        while len(data) < length:
            chunk = os.pread(self._fd(), length - len(data), offset + len(data))
            if not chunk:
                break
            data += chunk
        return data

    def size(self) -> int:
        return os.lseek(self._fd(), 0, os.SEEK_END)

    def device_number(self) -> int:
        """The pinned device's number (``st_rdev``), which every data volume must differ from."""
        return os.fstat(self._fd()).st_rdev

    # -- volume-check: what the volume holds --

    def _is_blank(self) -> bool:
        size = self.size()
        for offset in {0, max(0, size - BLANK_PROBE_BYTES)}:
            remaining = min(BLANK_PROBE_BYTES, size - offset)
            position = offset
            while remaining > 0:
                chunk = os.pread(self._fd(), min(remaining, 1024 * 1024), position)
                if not chunk:
                    break
                if any(chunk):
                    return False
                remaining -= len(chunk)
                position += len(chunk)
        return True

    async def inspect(self) -> VolumeView:
        """``blank`` (no LUKS, first and last 32 MiB zero), ``luks2`` with a policy-valid header
        copy, or ``other``. A LUKS header outside the policy is ``luks_policy``."""
        from chutes_guest_common import luks_policy

        await self.acquire()
        if await asyncio.to_thread(self._is_blank):
            return VolumeView("blank")
        try:
            region = await asyncio.to_thread(
                luks_policy.read_header_region, self._pread, self.policy
            )
        except luks_policy.LuksPolicyError:
            return VolumeView("other")
        try:
            copy = luks_policy.HeaderCopy.from_region(region, self.policy)
        except luks_policy.LuksPolicyError:
            raise Refusal("luks_policy") from None
        try:
            dump = await self.run(luks_policy.dump_argv(copy), pass_fds=(copy.memfd,))
            copy.validate(json.loads(dump.stdout))
        except (luks_policy.LuksPolicyError, CommandFailed, ValueError):
            copy.close()
            raise Refusal("luks_policy") from None
        return VolumeView("luks2", copy)

    # -- format and open --

    async def format(
        self, key: bytearray, progress: Callable[[int], None] = lambda _percent: None
    ) -> None:
        """The policy's format with its tag wipe. ``progress`` hears the percent of a wipe with several
        writers."""
        from chutes_guest_common import luks_policy

        several = self.format_writers > 1
        await self.run(
            luks_policy.format_argv(self.device, self.policy, wipe=not several),
            stdin=key,
            pass_fds=(self.fd,),
        )
        if not several:
            return
        view = await self.inspect()
        try:
            if view.state != "luks2":
                raise Refusal("luks_policy")
            await self.run(
                luks_policy.open_argv(
                    self.device, FILL_MAPPER, view.copy, journal=False
                ),
                stdin=key,
                pass_fds=(self.fd, view.copy.memfd),
            )
            try:
                fd = self._mapper_fd(FILL_MAPPER, os.O_WRONLY | os.O_DIRECT)
                try:
                    await asyncio.to_thread(fill, fd, self.format_writers, progress)
                finally:
                    os.close(fd)
            finally:
                await self.run(["cryptsetup", "close", FILL_MAPPER])
        finally:
            view.close()

    async def open(self, copy, key: bytearray) -> None:
        """Open ``owner-os`` on the validated in-memory header copy and assert the live tables. A
        wrong key is ``key_rejected``; a table that is not the copy's is ``luks_policy``.
        """
        from chutes_guest_common import luks_policy

        try:
            await self.run(
                luks_policy.open_argv(self.device, self.crypt_mapper, copy),
                stdin=key,
                pass_fds=(self.fd, copy.memfd),
            )
        except CommandFailed:
            raise Refusal("key_rejected") from None
        self.opened = True
        try:
            status = await self.run(
                luks_policy.status_argv(self.crypt_mapper, copy), pass_fds=(copy.memfd,)
            )
            crypt_table = await self.run(
                luks_policy.crypt_table_argv(self.crypt_mapper)
            )
            luks_policy.assert_status(
                status.stdout.decode(),
                self.policy,
                self.device,
                copy.facts,
                expected_mode="read/write",
                crypt_table=crypt_table.stdout.decode(),
            )
            luks_policy.assert_integrity_status(
                (
                    await self.run(luks_policy.integrity_table_argv(self.crypt_mapper))
                ).stdout.decode(),
                self.policy,
                self.device,
                copy.facts,
            )
        except (luks_policy.LuksPolicyError, CommandFailed, ValueError):
            await self.close()
            raise Refusal("luks_policy") from None

    async def map_root(self) -> None:
        """``owner-root``: dm-linear over ``owner-os`` (the kernel's device number for that name)
        from 1 MiB to its end."""
        device = mapping_device(self.crypt_mapper, sys_block=self.sys_block)
        size = await self.run(
            ["blockdev", "--getsize64", str(self.mapper_dir / self.crypt_mapper)]
        )
        sectors = int(size.stdout.decode().strip()) // 512 - rec.ROOT_OFFSET_SECTORS
        if sectors <= 0:
            raise RuntimeError(
                f"{self.crypt_mapper} is smaller than its reserved region"
            )
        table = (
            f"0 {sectors} linear {os.major(device)}:{os.minor(device)} "
            f"{rec.ROOT_OFFSET_SECTORS}"
        )
        await self.run(["dmsetup", "create", self.fs_mapper, "--table", table])
        self.mapped = True

    async def close(self) -> None:
        """Tear down ``owner-root`` then ``owner-os`` (a failure leaves the flag for a retry)."""
        if self.mapped:
            await self.run(["dmsetup", "remove", self.fs_mapper])
            self.mapped = False
        if self.opened:
            await self.run(["cryptsetup", "close", self.crypt_mapper])
            self.opened = False

    # -- the record --

    def _mapper_fd(self, name: str, flags: int = os.O_RDONLY) -> int:
        """The mapping ``name`` opened through ``/dev/mapper/<name>``. The path is followed: udev
        makes it a symlink to ``../dm-N``, so ``O_NOFOLLOW`` would refuse every honest open. The
        descriptor is kept only if it is a block device with the kernel's number for ``name``.
        """
        expected = mapping_device(name, sys_block=self.sys_block)
        fd = os.open(self.mapper_dir / name, flags | os.O_CLOEXEC)
        try:
            info = os.fstat(fd)
            if not stat.S_ISBLK(info.st_mode) or info.st_rdev != expected:
                raise MappingMismatch(
                    f"/dev/mapper/{name} is not the kernel's {name} mapping"
                )
        except BaseException:
            os.close(fd)
            raise
        return fd

    def read_record(self):
        fd = self._mapper_fd(self.crypt_mapper)
        try:
            return self._decode_record(os.pread(fd, rec.RECORD_BYTES, 0))
        finally:
            os.close(fd)

    def write_record(self, record) -> None:
        fd = self._mapper_fd(self.crypt_mapper, os.O_RDWR)
        try:
            data = self._encode_record(record)
            if os.pwrite(fd, data, 0) != len(data):
                raise RuntimeError("the generation record write was short")
            os.fsync(fd)
        finally:
            os.close(fd)

    # -- owner-root --

    @property
    def root_path(self) -> str:
        return str(self.mapper_dir / self.fs_mapper)

    async def root_size(self) -> int:
        size = await self.run(["blockdev", "--getsize64", self.root_path])
        return int(size.stdout.decode().strip())

    def root_reader(self) -> Callable[[int, int], bytes]:
        def read(length: int, offset: int) -> bytes:
            fd = self._mapper_fd(self.fs_mapper)
            try:
                return os.pread(fd, length, offset)
            finally:
                os.close(fd)

        return read

    async def counters(self) -> rec.Counters:
        kbytes = await asyncio.to_thread(rec.ext4_kbytes_written, self.root_reader())
        header = await self.run(["dumpe2fs", "-h", self.root_path], check=False)
        if header.returncode != 0:
            raise rec.RecordInvalid("owner-root has no readable ext4 superblock")
        return rec.Counters(
            kbytes, rec.journal_sequence(header.stdout.decode(errors="replace"))
        )

    async def fsck(self, *flags: str) -> int:
        """``e2fsck`` with ``flags`` on the unmounted ``owner-root``; returns its exit code."""
        result = await self.run(["e2fsck", *flags, self.root_path], check=False)
        return result.returncode

    async def grow_and_rename(self) -> None:
        """First claim: grow the copied filesystem to ``owner-root`` and give it a fresh UUID."""
        await self.run(["resize2fs", self.root_path])
        await self.run(["tune2fs", "-U", "random", self.root_path])

    @contextlib.contextmanager
    def root_writer(self):
        """A sequential writer onto ``owner-root`` from offset 0 (fsync'd when the block ends)."""
        fd = self._mapper_fd(self.fs_mapper, os.O_WRONLY)
        offset = 0

        def write(chunk: bytes) -> None:
            nonlocal offset
            view = memoryview(chunk)
            while view:
                written = os.pwrite(fd, view, offset)
                offset += written
                view = view[written:]

        try:
            yield write
            os.fsync(fd)
        finally:
            os.close(fd)

    def copy_seed(self, seed: Path) -> None:
        with self.root_writer() as write, open(seed, "rb") as source:
            while block := source.read(COPY_BLOCK_BYTES):
                write(block)


# --- data volumes (data-volumes/v1) -----------------------------------------------------------------

# Pinned mkfs: no label, a random UUID, no discard over the integrity device, and without
# orphan_file and metadata_csum_seed, so the result is jammy's default ext4 feature set and an owner
# OS with e2fsprogs before 1.47 can still fsck, tune2fs and resize2fs it.
MKFS_ARGV = (
    "mkfs.ext4",
    "-q",
    "-F",
    "-O",
    "^orphan_file,^metadata_csum_seed",
    "-E",
    "nodiscard",
)
# linux/fs.h ``BLKFLSBUF`` = ``_IO(0x12, 97)``: sync, then invalidate the block device's page cache.
BLKFLSBUF = 0x1261


class DataVolume(OwnerVolume):
    """One owner data volume: the OS volume's LUKS2 + integrity policy, format,
    open and table checks, its own mappings (``ovol-<hex>`` and the dm-linear ``ovol-<hex>-data`` from
    1 MiB) and its own record label. The descriptor ``resolve`` returns is pinned from the data-volume check on.
    """

    _decode_record = staticmethod(rec.decode_volume)
    _encode_record = staticmethod(rec.encode_volume)

    def __init__(self, *, device_name: str, **kwargs):
        super().__init__(**kwargs)
        self.device_name = device_name
        self.crypt_mapper = device_name
        self.fs_mapper = device_name + "-data"

    async def inspect(self, *, fresh: bool = False) -> VolumeView:
        """As the OS volume's, except that a LUKS header outside the policy is ``other`` (never opened
        or formatted). ``fresh`` drops the device's page cache first, so the re-read sees writes by the
        host or a second instance, which never pass through this kernel.
        """
        if fresh:
            await self.acquire()
            self.drop_page_cache()
        try:
            return await super().inspect()
        except Refusal:
            return VolumeView("other")

    def drop_page_cache(self) -> None:
        """``ioctl(BLKFLSBUF)`` on the pinned descriptor (``blockdev --flushbufs``): sync, then invalidate
        the device's page cache. Unlike ``POSIX_FADV_DONTNEED`` it fails loudly; a failure closes the
        volume (``volume_data_io_error``) and nothing is formatted."""
        fcntl.ioctl(self._fd(), BLKFLSBUF)

    def check_fs_mapping(self) -> None:
        """The kernel-number check of ``ovol-<hex>-data`` (``MappingMismatch`` otherwise) before mkfs or
        a mount use its ``/dev/mapper`` path."""
        os.close(self._mapper_fd(self.fs_mapper))

    async def make_filesystem(self) -> None:
        self.check_fs_mapping()
        await self.run([*MKFS_ARGV, self.root_path])
