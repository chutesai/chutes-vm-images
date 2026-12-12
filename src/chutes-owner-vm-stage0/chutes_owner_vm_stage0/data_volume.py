"""Owner data volumes in stage 0 (data-volumes/v1).

- **Discovery** (``GET /owner-vm/v2/volumes``): the attached data disks are the whole-disk NVMe
  namespaces whose GCE name is ``ovol-<32 hex>`` (the udev ``google-`` link, else the NVMe identify
  page), never the boot disk or ``owner-os``. More of them than ``data_volumes.max`` is
  ``volume_data_too_many`` before any header is read. Each is ``blank``, ``luks2`` (its validated
  header) or ``other``, as the OS volume. Discovery is never evidence.
- **The data-volume check** (before any key is used): every keys entry resolves to exactly one such disk,
  distinct from ``owner-os`` and from every other entry by its device number, whose descriptor stays
  pinned; its state must fit its mode. Any refusal here refuses the session.
- **The data-volume step** (after the OS volume): each volume runs under its own handler and ends
  ``mounted``, ``open`` or ``closed``; an unexpected error closes only that volume
  (``volume_data_io_error``). ``first_use`` formats, maps, requires a zero record region, makes the
  filesystem and only then writes record 1; ``resume_first_use`` formats again only over a zero record
  region and never formats or makes a filesystem once a record exists; ``open`` and ``recover`` check
  record, floor, superblock, counters, then ``e2fsck -p``, and write G+1; ``recover`` never formats and
  answers ``volume_data_unused`` over a zero record region. A rescue opens, writes G+1, reports and
  checks read-only.
- **Mount**: after ``prepare_root``, inside the prepared root through ``integrate.Root``
  descriptors (``O_NOFOLLOW`` per component), ``mount -t ext4 -o rw,relatime`` of the verified
  ``/dev/mapper/ovol-<hex>-data`` onto ``/proc/self/fd/<dir fd>``. A rescue mounts a clean volume at
  ``/mnt/volumes/<volume_id>`` after the rescue-commit, never at the owner's path.
"""

from __future__ import annotations

import asyncio
import contextlib
import errno
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from chutes_owner_vm_stage0 import integrate, protocol
from chutes_owner_vm_stage0 import record as rec
from chutes_owner_vm_stage0 import volume as vol
from chutes_owner_vm_stage0.protocol import Refusal

LOG = logging.getLogger("chutes-owner-vm-stage0")
GCE_NAME = re.compile(r"ovol-[0-9a-f]{32}")
NVME_NAMESPACE = re.compile(r"nvme[0-9]+n[0-9]+")
MOUNT_OPTIONS = "rw,relatime"
RESCUE_ROOT = Path("/mnt/volumes")
SYS_CLASS_BLOCK = Path("/sys/class/block")
# A wrong key or a table that is not the copy's, as the OS volume's open reports them.
_OPEN_REFUSALS = {
    "key_rejected": "volume_data_key_rejected",
    "luks_policy": "volume_data_luks_policy",
}


class DeviceMissing(RuntimeError):
    """No single whole-disk NVMe namespace answers to a data volume's device name."""


# --- the attached disks ----------------------------------------------------------------------------


def whole_disk(device: Path, sys_class_block: Path = SYS_CLASS_BLOCK) -> bool:
    """Whether ``device`` names a whole disk (no ``partition`` attribute), not a partition."""
    name = device.resolve().name
    return name == device.name and not (sys_class_block / name / "partition").exists()


def boot_disk_names(
    dev_root: Path = Path("/dev"), sys_class_block: Path = SYS_CLASS_BLOCK
) -> set:
    """The disks holding stage 0's own verity root and hash partitions."""
    names = set()
    for link in (
        dev_root / "disk/by-label/chutes-root",
        dev_root / "disk/by-partlabel/chutes-hash",
    ):
        if link.exists():
            name = link.resolve().name
            partition = sys_class_block / name
            names.add(
                partition.resolve().parent.name
                if (partition / "partition").exists()
                else name
            )
    return names


class GcpDataDisks:
    """GCP: the data disks attached as ``deviceName: ovol-<hex>`` (NVMe)."""

    def __init__(
        self,
        run_command=vol.run,
        *,
        dev_root: Path = Path("/dev"),
        sys_class_block: Path = SYS_CLASS_BLOCK,
        mapper_dir: Path = Path("/dev/mapper"),
        sys_block: Path = vol.SYS_BLOCK,
    ):
        self.run = run_command
        self.dev_root = Path(dev_root)
        self.sys_class_block = Path(sys_class_block)
        self.mapper_dir = Path(mapper_dir)
        self.sys_block = Path(sys_block)

    async def candidates(self) -> list:
        """Every ``(GCE name, namespace)`` whose name is ``ovol-<32 hex>``: the udev link first, else
        each other namespace's identify page; whole-disk NVMe namespaces only, never the boot disk.
        Nothing here reads a header."""
        boot = boot_disk_names(self.dev_root, self.sys_class_block)
        found, linked = [], set()
        for link in sorted((self.dev_root / "disk/by-id").glob("google-ovol-*")):
            name = link.name[len("google-") :]
            if not GCE_NAME.fullmatch(name) or not link.is_symlink():
                continue
            device = self.dev_root / os.readlink(link).split("/")[-1]
            linked.add(device.name)
            found.append((name, device))
        for namespace in sorted(self.dev_root.glob("nvme*n*")):
            if (
                not NVME_NAMESPACE.fullmatch(namespace.name)
                or namespace.name in linked
                or namespace.name in boot
            ):
                continue
            result = await self.run(
                ["nvme", "id-ns", "-b", str(namespace)], check=False
            )
            name = (
                vol.nvme_device_name(result.stdout) if result.returncode == 0 else None
            )
            if name is not None and GCE_NAME.fullmatch(name):
                found.append((name, namespace))
        return [
            (name, device)
            for name, device in found
            if NVME_NAMESPACE.fullmatch(device.name)
            and device.name not in boot
            and whole_disk(device, self.sys_class_block)
        ]

    async def resolve(self, name: str) -> Path:
        """The one candidate named ``name`` (``DeviceMissing`` for none or more than one)."""
        devices = [device for found, device in await self.candidates() if found == name]
        if len(devices) != 1:
            raise DeviceMissing(f"no single attached disk is named {name}")
        return devices[0]

    def volume(self, name: str, device: Optional[Path] = None) -> vol.DataVolume:
        """The data volume ``name``, on ``device`` when given (discovery) or else the one disk that
        answers to the name (the data-volume check); its descriptor is pinned at
        ``acquire``."""

        async def resolve(stack):
            path = device if device is not None else await self.resolve(name)
            fd = vol._open_block(path)
            stack.callback(os.close, fd)
            return fd

        return vol.DataVolume(
            device_name=name,
            resolve=resolve,
            run_command=self.run,
            mapper_dir=self.mapper_dir,
            sys_block=self.sys_block,
        )


class NoDataDisks:
    """Bare metal (not offered there): no data disk is ever found."""

    def __init__(self, run_command=vol.run):
        self.run = run_command

    async def candidates(self) -> list:
        return []

    def volume(self, name: str, device: Optional[Path] = None) -> vol.DataVolume:
        async def resolve(_stack):
            raise DeviceMissing(f"no data disk is attached as {name} on this backend")

        return vol.DataVolume(device_name=name, resolve=resolve, run_command=self.run)


# --- one volume's state ------------------------------------------------------------------------------


@dataclass
class Slot:
    """One keys entry from the data-volume check to its result entry."""

    entry: protocol.VolumeKey
    volume: Any  # vol.DataVolume (tests: a fake)
    index: int
    count: int
    view: Optional[vol.VolumeView] = None
    mode: str = (
        ""  # what the data-volume step runs: first_use (also a blank resume_first_use) or the entry's mode
    )
    size_bytes: Optional[int] = None
    luks_uuid: Optional[str] = None
    header_sha256: Optional[str] = None
    header_bytes: Optional[int] = None
    status: str = "closed"
    refusal: Optional[str] = None
    generation_read: Optional[int] = None
    generation_written: Optional[int] = None
    generation_record: Optional[dict] = None
    fs_check: Optional[str] = None
    fs_counters_ok: bool = True
    mount_error: Optional[str] = None
    mountable: bool = False

    def hold(self, view: vol.VolumeView) -> None:
        """Keep ``view`` (closing the one it replaces) and remember its header."""
        if self.view is not None and self.view is not view:
            self.view.close()
        self.view = view
        if view.state == "luks2":
            self.luks_uuid = view.copy.luks_uuid
            self.header_sha256 = view.copy.header_sha256
            self.header_bytes = view.copy.header_bytes

    def drop_view(self) -> None:
        if self.view is not None:
            self.view.close()

    def discovery(self) -> dict:
        state = self.view.state if self.view is not None else "other"
        return discovery_entry(self.entry.device_name, self.size_bytes, state, self)

    def result(self) -> dict:
        """The result entry: ``generation_written`` is ``generation_read`` + 1 when the record advanced,
        ``generation_read`` when it did not, and null when the record was never read."""
        return {
            "volume_id": self.entry.volume_id,
            "device_name": self.entry.device_name,
            "mode": self.entry.mode,
            "status": self.status,
            "refusal": self.refusal,
            "luks_uuid": self.luks_uuid,
            "header_sha256": self.header_sha256,
            "header_bytes": self.header_bytes,
            "generation_read": self.generation_read,
            "generation_written": self.generation_written,
            "generation_record": (
                self.generation_record if self.entry.mode == "recover" else None
            ),
            "fs_check": self.fs_check,
            "fs_counters_ok": self.fs_counters_ok,
            "mount_path": self.entry.mount_path,
            "mount_error": self.mount_error,
        }

    async def release(self) -> None:
        """Remove the mappings (``-data``, then the LUKS mapping) and the pinned descriptor."""
        try:
            await self.volume.close()
        finally:
            self.drop_view()
            self.volume.release()


def discovery_entry(name: str, size: Optional[int], state: str, header) -> dict:
    luks2 = state == "luks2"
    return {
        "device_name": name,
        "size_bytes": size,
        "state": state,
        "header_sha256": header.header_sha256 if luks2 else None,
        "header_bytes": header.header_bytes if luks2 else None,
        "luks_uuid": header.luks_uuid if luks2 else None,
    }


# --- discovery ------------------------------------------------------------------------------


async def discover(disks, *, max_volumes: int, owner_device: int) -> list:
    """The discovery's ``data`` list, sorted by device name. The candidates are counted (and the
    ``owner-os`` disk left out by its device number) before any header is read."""
    found = []
    try:
        for name, device in await disks.candidates():
            volume = disks.volume(name, device)
            try:
                await volume.acquire()
                number = volume.device_number()
            except (OSError, RuntimeError):
                volume.release()
                continue
            if number == owner_device:
                volume.release()
                continue
            found.append((name, volume))
        if len(found) > max_volumes:
            raise Refusal("volume_data_too_many")
        answers = []
        for name, volume in sorted(found, key=lambda item: item[0]):
            view = await volume.inspect()
            try:
                copy = view.copy
                answers.append(discovery_entry(name, volume.size(), view.state, copy))
            finally:
                view.close()
        return answers
    finally:
        for _name, volume in found:
            volume.release()


# --- the data-volume check (before any key) ---------------------------------------------


async def check_volumes(
    entries: list, disks, *, owner_device: int, set_phase: Callable[[str], None]
) -> list:
    """Every keys entry's disk resolved, pinned and inspected, and its state fitting its mode, before
    any key is used. A refusal (``volume_data_*``) refuses the session; nothing stays open.
    """
    slots: list = []
    numbers = {owner_device}
    try:
        for index, entry in enumerate(entries, start=1):
            set_phase(f"checking data volume {index} of {len(entries)}")
            slot = Slot(entry, disks.volume(entry.device_name), index, len(entries))
            slots.append(slot)
            try:
                await slot.volume.acquire()
                number = slot.volume.device_number()
            except (OSError, RuntimeError):
                raise Refusal("volume_data_absent") from None
            if number in numbers:
                raise Refusal("volume_data_absent")
            numbers.add(number)
            slot.size_bytes = slot.volume.size()
            slot.hold(await slot.volume.inspect())
            slot.mode = _b1v_mode(entry, slot.view)
    except BaseException:
        for slot in slots:
            slot.drop_view()
            slot.volume.release()
        raise
    return slots


def _b1v_mode(entry: protocol.VolumeKey, view: vol.VolumeView) -> str:
    state = view.state
    if entry.mode == "first_use":
        if state != "blank":
            raise Refusal("volume_data_initialised")
        return "first_use"
    if entry.mode == "resume_first_use":
        if state == "blank":
            return "first_use"
        if state != "luks2":
            raise Refusal("volume_data_luks_policy")
        return "resume_first_use"
    if state == "blank":
        raise Refusal("volume_data_blank")
    if state != "luks2":
        raise Refusal("volume_data_luks_policy")
    if view.copy.header_sha256 != entry.expected_header_sha256:
        raise Refusal("volume_data_header_mismatch")
    return entry.mode


# --- the data-volume step (after the OS volume) -----------------------------------------


class _Closed(Exception):
    """This volume ends ``closed`` with ``code``."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


@dataclass
class Context:
    release: str
    clock: Callable[[], float]
    set_phase: Callable[[str], None]
    rescue: bool = False


async def process(slot: Slot, context: Context) -> None:
    """The data-volume step for one volume under its own handler: it ends ``mounted``-ready, ``open`` or
    ``closed`` and never raises; an unexpected error closes only this volume."""
    try:
        context.set_phase(f"checking data volume {slot.index} of {slot.count}")
        if context.rescue:
            await _rescue(slot, context)
        elif slot.mode == "first_use":
            await _first_use(slot, context)
        elif slot.mode == "resume_first_use":
            await _resume_first_use(slot, context)
        else:
            await _open(slot, context)
    except _Closed as closed:
        await _close(slot, closed.code)
    except Exception as exc:  # noqa: BLE001 - never the session's catch-all
        LOG.error(
            "data volume %d of %d failed: %s",
            slot.index,
            slot.count,
            type(exc).__name__,
        )
        await _close(slot, "volume_data_io_error")
    finally:
        slot.drop_view()


async def _close(slot: Slot, code: str) -> None:
    slot.status, slot.refusal, slot.mountable = "closed", code, False
    slot.fs_check = None
    try:
        await slot.release()
    except (
        Exception
    ) as exc:  # noqa: BLE001 - the outcome stands; _abandon retries the mappings
        LOG.error("closing data volume %d failed: %s", slot.index, type(exc).__name__)


async def _map(slot: Slot, copy) -> None:
    """Open on ``copy`` (the validated in-memory header) with the entry's key, assert the live tables
    and map ``ovol-<hex>-data`` from 1 MiB."""
    try:
        await slot.volume.open(copy, slot.entry.volume_key)
    except Refusal as refusal:
        raise _Closed(
            _OPEN_REFUSALS.get(refusal.code, "volume_data_io_error")
        ) from None
    await slot.volume.map_root()


async def _reopen(slot: Slot) -> None:
    """The header must still be the copy the data-volume check validated; then open and map on it."""
    current = await slot.volume.inspect()
    pinned = slot.view.copy.header_sha256
    if current.state != "luks2" or current.copy.header_sha256 != pinned:
        current.close()
        raise _Closed("volume_data_luks_policy")
    slot.hold(current)
    await _map(slot, current.copy)


async def _read_record(slot: Slot):
    try:
        return await asyncio.to_thread(slot.volume.read_record)
    except rec.RecordInvalid:
        raise _Closed("volume_data_foreign") from None


def _write(slot: Slot, context: Context, generation: int, counters) -> None:
    slot.volume.write_record(
        rec.VolumeRecord(
            volume_id=slot.entry.volume_id,
            generation=generation,
            stage0_release=context.release,
            written_at=int(context.clock()),
            counters=counters,
        )
    )
    slot.generation_written = generation


async def _first_use(slot: Slot, context: Context) -> None:
    """Format, re-inspect, open, map, a zero record region, mkfs, then record 1, then ``e2fsck -p``:
    a record always means a filesystem was made. Read 0, written 1.

    A disk the data-volume check read as ``blank`` is read again (page cache dropped) right before
    the format; whatever appeared since is never formatted (``volume_data_initialised``). The
    ``resume_first_use`` path is ``luks2`` and skips this check."""
    volume = slot.volume
    context.set_phase(
        f"formatting data volume {slot.index} of {slot.count} "
        "(integrity tags over the whole disk)"
    )
    if slot.view is not None and slot.view.state == "blank":
        current = await volume.inspect(fresh=True)
        state = current.state
        current.close()
        if state != "blank":
            raise _Closed("volume_data_initialised")
    await volume.format(slot.entry.volume_key)
    fresh = await volume.inspect()
    if fresh.state != "luks2":
        fresh.close()
        raise _Closed("volume_data_luks_policy")
    slot.hold(fresh)
    await _map(slot, fresh.copy)
    if await _read_record(slot) is not None:
        raise _Closed("volume_data_initialised")
    slot.generation_read = slot.generation_written = 0
    await volume.make_filesystem()
    _write(slot, context, 1, await volume.counters())
    context.set_phase("checking the data volume's filesystem")
    code = await volume.fsck("-p")
    if code in (0, 1, 2):
        slot.fs_check = "clean" if code == 0 else "repaired"
        slot.mountable = True
    else:
        slot.fs_check = "needs_repair"
    slot.status = "open"


async def _resume_first_use(slot: Slot, context: Context) -> None:
    """Open with the key; a zero record region (no record, so no filesystem and no data) is
    formatted again; this volume's record (generation 1 or more) is never formatted or given a new
    filesystem: it continues as ``open`` with floor 0."""
    await _reopen(slot)
    record = await _read_record(slot)
    if record is None:
        await slot.volume.close()
        await _first_use(slot, context)
        return
    if record.volume_id != slot.entry.volume_id:
        raise _Closed("volume_data_foreign")
    slot.generation_read = slot.generation_written = record.generation
    await _check_filesystem(slot, context, record, accept_counters=False)


async def _open(slot: Slot, context: Context) -> None:
    """Header, open, tables, map, record, floor, then the filesystem; ``recover`` never formats
    and answers ``volume_data_unused`` over a zero record region."""
    record = await _opened_record(slot)
    await _check_filesystem(
        slot, context, record, accept_counters=slot.entry.accept_counters
    )


async def _opened_record(slot: Slot):
    """``open``/``recover`` up to the floor: this volume's record at or above the entry's floor."""
    await _reopen(slot)
    record = await _read_record(slot)
    if record is None:
        if slot.entry.mode == "recover":
            slot.generation_read = slot.generation_written = 0
            raise _Closed("volume_data_unused")
        raise _Closed("volume_data_foreign")
    if record.volume_id != slot.entry.volume_id:
        raise _Closed("volume_data_foreign")
    slot.generation_read = slot.generation_written = record.generation
    if slot.entry.mode == "recover":
        slot.generation_record = record.document()
    if record.generation < slot.entry.generation_floor:
        raise _Closed("volume_data_generation_stale")
    return record


async def _counters_or_none(volume):
    try:
        return await volume.counters()
    except (rec.RecordInvalid, OSError):
        return None


async def _check_filesystem(
    slot: Slot, context: Context, record, *, accept_counters: bool
) -> None:
    """Superblock, counters, ``e2fsck -p``, record G+1, then ready to mount."""
    volume = slot.volume
    generation = record.generation + 1
    slot.status = "open"
    context.set_phase("checking the data volume's filesystem")
    now = await _counters_or_none(volume)
    if now is None:
        # No readable ext4 superblock: open, not mounted, G+1 with the record's counters.
        slot.fs_check, slot.fs_counters_ok = "needs_repair", False
        _write(slot, context, generation, record.counters)
        return
    if not now.at_least(record.counters):
        slot.fs_counters_ok = False
        if not accept_counters:
            return  # open, not mounted, the record unchanged
    code = await volume.fsck("-p")
    if code not in (0, 1, 2):
        slot.fs_check = "needs_repair"
        _write(slot, context, generation, await _counters_or_none(volume) or now)
        return
    slot.fs_check = "clean" if code == 0 else "repaired"
    _write(slot, context, generation, await volume.counters())
    slot.mountable = True


async def _rescue(slot: Slot, context: Context) -> None:
    """Open as in the data-volume step, G+1 with the current counters (the record's when the superblock is not
    readable), a counter regression reported, ``e2fsck -n``; a clean one is mounted after the
    rescue-commit at ``/mnt/volumes/<volume_id>``."""
    record = await _opened_record(slot)
    now = await _counters_or_none(slot.volume)
    slot.status = "open"
    slot.fs_counters_ok = now is not None and now.at_least(record.counters)
    _write(slot, context, record.generation + 1, now or record.counters)
    if now is None:
        slot.fs_check = "needs_repair"
        return
    context.set_phase("checking the data volume's filesystem (read only)")
    slot.fs_check = "clean" if await slot.volume.fsck("-n") == 0 else "needs_repair"
    slot.mountable = slot.fs_check == "clean"


# --- mounts ------------------------------------------------------------------------------


async def mount(slot: Slot, nextroot: Path, run_command) -> None:
    """Mount a ready volume at its path inside the prepared root: ``mounted``, or ``open`` with
    ``path_not_directory`` (a component that is no directory, or a symlink) or ``mount_failed``.
    """
    relative = slot.entry.mount_path.lstrip("/")
    try:
        with integrate.Root(str(nextroot)) as root:
            with root.directory(relative, create=True) as directory:
                slot.volume.check_fs_mapping()
                await run_command(
                    [
                        "mount",
                        "-t",
                        "ext4",
                        "-o",
                        MOUNT_OPTIONS,
                        slot.volume.root_path,
                        f"/proc/self/fd/{directory}",
                    ],
                    pass_fds=(directory,),
                )
    except OSError as exc:
        slot.mount_error = (
            "path_not_directory"
            if exc.errno in (errno.ENOTDIR, errno.ELOOP)
            else "mount_failed"
        )
        return
    except Exception as exc:  # noqa: BLE001 - the volume stays open, the OS still boots
        LOG.error("mounting data volume %d failed: %s", slot.index, type(exc).__name__)
        slot.mount_error = "mount_failed"
        return
    slot.status = "mounted"


async def mount_rescue(slots: list, run_command, *, root: Path = RESCUE_ROOT) -> list:
    """After the rescue-commit: each clean volume read-write at ``/mnt/volumes/<volume_id>``; returns
    the volume ids mounted (a failure is logged; rescue goes on)."""
    mounted = []
    for slot in slots:
        if not slot.mountable:
            continue
        target = root / slot.entry.volume_id
        try:
            target.mkdir(mode=0o755, parents=True, exist_ok=True)
            slot.volume.check_fs_mapping()
            await run_command(
                ["mount", "-t", "ext4", "-o", "rw", slot.volume.root_path, str(target)]
            )
        except Exception as exc:  # noqa: BLE001 - logged; the rescue shell still starts
            LOG.error(
                "rescue mount of data volume %d failed: %s",
                slot.index,
                type(exc).__name__,
            )
            continue
        mounted.append(slot.entry.volume_id)
    return mounted


async def close_all(slots: list) -> None:
    """``_abandon``'s cleanup: every data mapping removed, every descriptor released."""
    for slot in slots:
        with contextlib.suppress(Exception):
            await slot.release()
