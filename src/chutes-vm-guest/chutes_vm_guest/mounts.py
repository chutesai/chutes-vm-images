"""Owner-provisioned keys remain in guest memory; persistent disks are never auto-erased.

Persistent LUKS2 headers live on host-controlled disks: the guest reads the header region once into
memory, validates that copy (``luks_policy``), opens the device with --header on the copy, asserts
the live mapping before mkfs/mount, and reports the copy's identity in the ready entry for the
validator to pin. Each declared scratch range becomes its own dm-linear device with a per-boot
LUKS2 volume whose header exists only in guest memory (``ephemeral_volume``).

Persistent volumes use ``BYOVM_INTEGRITY_POLICY``. The floor rule: the guest holds the validator's
floor (``confirmed_generation`` from ``/volume-state``) and, once mounted, reads the generation
marker (``<mount>/.chutes-vm/generation``; absent means 0). A value outside {floor, floor+1} is
refused before any marker is written, so relaunches cannot walk a restored volume up to the floor;
a rw mount then writes floor+1 before ready. A first format interrupted before any ready
(``luks_pinned`` false) is re-initialised; a pinned volume is never auto-erased. The fence reads
only the marker: a replay of earlier sector tuples that keeps the marker is not detected, and the
latest launch's post-ready writes are not fenced.
"""

import asyncio
import contextlib
import json
import os
import stat
import sys
from pathlib import Path
from uuid import UUID

from chutes_vm_guest.block_devices import open_volume_devices
from chutes_guest_common import luks_policy
from chutes_guest_common.ephemeral_volume import prepare_ephemeral_volume
from chutes_guest_common.luks_policy import BYOVM_INTEGRITY_POLICY
from chutes_guest_common.vm_volumes import vm_volume_serials

MARKER_DIRECTORY = ".chutes-vm"
MARKER_FILE = "generation"
MARKER_OWNER = (0, 0)
_MARKER_MAX_BYTES = 32
_fsync = os.fsync


class MountRefusal(RuntimeError):
    """A typed persistent-mount refusal: only ``reason`` (a fixed code) leaves the guest."""

    REASONS = frozenset(
        {
            "generation_stale",
            "generation_invalid",
            "generation_marker_invalid",
            "filesystem_missing",
            "luks_policy",
            "volume_state_unavailable",
        }
    )

    def __init__(self, reason):
        if reason not in self.REASONS:
            raise ValueError(f"unknown mount refusal {reason!r}")
        self.reason = reason
        super().__init__(f"VM mount refused: {reason}")


class _OpenFailed(Exception):
    """cryptsetup open or the live-table assertions failed for a validated header."""


async def command(argv, secret=None, *, pass_fds=()):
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
    out, _ = await process.communicate(bytes(secret) if secret is not None else None)
    if process.returncode:
        raise RuntimeError("VM mount operation failed")
    return out


def device_number(fd):
    """``major:minor`` of the block device behind an open descriptor."""
    rdev = os.fstat(fd).st_rdev
    return f"{os.major(rdev)}:{os.minor(rdev)}"


def floor_state(volume_state, name):
    """The validator's ``(confirmed_generation, luks_pinned)`` for one persistent mount."""
    state = volume_state.get(name) if isinstance(volume_state, dict) else None
    if not isinstance(state, dict) or set(state) != {
        "confirmed_generation",
        "luks_pinned",
    }:
        raise MountRefusal("volume_state_unavailable")
    confirmed = state["confirmed_generation"]
    pinned = state["luks_pinned"]
    if (
        not isinstance(confirmed, int)
        or isinstance(confirmed, bool)
        or confirmed < 0
        or not isinstance(pinned, bool)
    ):
        raise MountRefusal("volume_state_unavailable")
    return confirmed, pinned


def marker_directory(mount_point):
    """The generation marker directory in the root of a mounted persistent volume."""
    return Path(mount_point) / MARKER_DIRECTORY


def _marker_directory_exists(directory):
    try:
        info = os.lstat(directory)
    except FileNotFoundError:
        return False
    except OSError as exc:
        raise MountRefusal("generation_marker_invalid") from exc
    if (
        not stat.S_ISDIR(info.st_mode)
        or (info.st_uid, info.st_gid) != MARKER_OWNER
        or stat.S_IMODE(info.st_mode) != 0o700
    ):
        raise MountRefusal("generation_marker_invalid")
    return True


def read_generation_marker(directory):
    """The generation recorded on the volume: absent means 0; anything malformed refuses."""
    if not _marker_directory_exists(directory):
        return 0
    try:
        fd = os.open(
            directory / MARKER_FILE, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC
        )
    except FileNotFoundError:
        return 0
    except OSError as exc:
        raise MountRefusal("generation_marker_invalid") from exc
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise MountRefusal("generation_marker_invalid")
        raw = os.read(fd, _MARKER_MAX_BYTES + 1)
    finally:
        os.close(fd)
    try:
        text = raw.decode("ascii").strip()
    except UnicodeDecodeError as exc:
        raise MountRefusal("generation_marker_invalid") from exc
    if len(raw) > _MARKER_MAX_BYTES or not text.isdigit():
        raise MountRefusal("generation_marker_invalid")
    return int(text)


async def inspect_header(device_fd, policy=BYOVM_INTEGRITY_POLICY):
    """Read the header region once from the pinned fd, dump the in-memory copy and validate it."""
    region = await asyncio.to_thread(
        luks_policy.read_header_region,
        lambda length, offset: os.pread(device_fd, length, offset),
        policy,
    )
    copy = luks_policy.HeaderCopy.from_region(region, policy)
    try:
        copy.validate(
            json.loads(
                await command(luks_policy.dump_argv(copy), pass_fds=(copy.memfd,))
            )
        )
    except BaseException:
        copy.close()
        raise
    return copy


class Mounts:
    def __init__(self, declarations, private_service=None):
        self.declarations = declarations
        self.keys = {}
        self.mounted = []
        self.devices = []
        from chutes_vm_guest.private_mounts import VmPrivateMounts

        self.private = (
            VmPrivateMounts(private_service) if private_service is not None else None
        )

    def accept_keys(self, keys):
        expected = {m["name"] for m in self.declarations if m["kind"] == "persistent"}
        if not isinstance(keys, dict) or not keys or set(keys) - expected or self.keys:
            raise ValueError(
                "VM keys must name declared unprovisioned persistent mounts"
            )
        decoded = {}
        import base64

        for name, value in keys.items():
            if not isinstance(value, str) or len(value) > 8192:
                raise ValueError("VM key exceeds bounds")
            raw = base64.b64decode(value, validate=True)
            if not 32 <= len(raw) <= 4096:
                raise ValueError("VM key has invalid length")
            decoded[name] = bytearray(raw)
        self.keys = decoded

    async def prepare(self, volume_state=None):
        serials = vm_volume_serials(
            mount["volume_id"]
            for mount in self.declarations
            if mount["kind"] == "persistent"
        )
        required_devices = {
            mount["volume_id"]: serials[mount["volume_id"]]
            for mount in self.declarations
            if mount["kind"] == "persistent" and mount["name"] in self.keys
        }
        if any(mount["kind"] == "scratch" for mount in self.declarations):
            required_devices["scratch"] = "chutes-storage"
        with open_volume_devices(required_devices) as descriptors:
            return await self._prepare(descriptors, volume_state)

    async def _format(self, device, device_fd, key):
        await command(
            luks_policy.format_argv(device, BYOVM_INTEGRITY_POLICY),
            key,
            pass_fds=(device_fd,),
        )

    async def _close_crypt(self, mapper):
        # A mapping that fails to close stays listed, so stop() tries again.
        await command(["cryptsetup", "close", mapper])
        self.devices.remove(("crypt", mapper))

    async def _open_checked(self, device, device_fd, mapper, key, *, readonly):
        """Validate the header copy, open on it and assert the crypt and _dif tables.

        A header that fails the policy is ``MountRefusal("luks_policy")`` before any open; an
        open or table failure closes the mapping and raises ``_OpenFailed`` (its cause is the
        original error) so the caller can re-initialise an unpinned volume.
        """
        # One read of the header into guest memory; validated there and handed to
        # cryptsetup as the detached header so the host copy is never re-parsed.
        try:
            copy = await inspect_header(device_fd)
        except luks_policy.LuksPolicyError as exc:
            raise MountRefusal("luks_policy") from exc
        try:
            try:
                await command(
                    luks_policy.open_argv(device, mapper, copy, readonly=readonly),
                    key,
                    pass_fds=(device_fd, copy.memfd),
                )
            except Exception as exc:
                raise _OpenFailed() from exc
            self.devices.append(("crypt", mapper))
            try:
                status = await command(
                    luks_policy.status_argv(mapper, copy), pass_fds=(copy.memfd,)
                )
                crypt_table = await command(luks_policy.crypt_table_argv(mapper))
                luks_policy.assert_status(
                    status.decode(),
                    BYOVM_INTEGRITY_POLICY,
                    device,
                    copy.facts,
                    expected_mode="readonly" if readonly else "read/write",
                    crypt_table=crypt_table.decode(),
                )
                luks_policy.assert_integrity_status(
                    (await command(luks_policy.integrity_table_argv(mapper))).decode(),
                    BYOVM_INTEGRITY_POLICY,
                    device,
                    copy.facts,
                )
            except Exception as exc:
                with contextlib.suppress(Exception):
                    await self._close_crypt(mapper)
                raise _OpenFailed() from exc
        except BaseException:
            copy.close()
            raise
        return copy

    async def _reinitialise(self, device, device_fd, mapper, key):
        """Format a never-readied volume again (no ready ever succeeded: no owner data)."""
        await self._format(device, device_fd, key)
        try:
            return await self._open_checked(
                device, device_fd, mapper, key, readonly=False
            )
        except _OpenFailed as failed:
            raise MountRefusal("luks_policy") from failed.__cause__

    async def _has_filesystem(self, mapper):
        try:
            found = await command(
                ["blkid", "-p", "-s", "TYPE", "-o", "value", "/dev/mapper/" + mapper]
            )
        except Exception:
            return False
        return found.decode("utf-8", errors="replace").strip() == "ext4"

    async def _write_generation(self, directory, value):
        """Write ``value`` atomically into the immutable root-owned marker directory."""
        if _marker_directory_exists(directory):
            await command(["chattr", "-i", str(directory)])
        else:
            os.mkdir(directory, 0o700)
            os.chown(directory, *MARKER_OWNER)
            os.chmod(directory, 0o700)
        temporary = directory / (MARKER_FILE + ".tmp")
        fd = os.open(
            temporary,
            os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW | os.O_CLOEXEC,
            0o600,
        )
        try:
            os.write(fd, f"{value}\n".encode("ascii"))
            _fsync(fd)
        finally:
            os.close(fd)
        os.replace(temporary, directory / MARKER_FILE)
        directory_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
        try:
            _fsync(directory_fd)
        finally:
            os.close(directory_fd)
        await command(["chattr", "+i", str(directory)])

    async def _prepare(self, descriptors, volume_state=None):
        results = []
        scratch_offset = 0
        scratch_mounts = [m for m in self.declarations if m["kind"] == "scratch"]
        if scratch_mounts:
            scratch_fd = descriptors["scratch"]
            scratch_device = f"/proc/self/fd/{scratch_fd}"
            allocated = int(
                (
                    await command(
                        ["blockdev", "--getsize64", scratch_device],
                        pass_fds=(scratch_fd,),
                    )
                )
                .decode()
                .strip()
            )
            if sum(m["size_gb"] * (2**30) for m in scratch_mounts) > allocated:
                raise RuntimeError("declared scratch exceeds allocated encrypted disk")
        for mount in self.declarations:
            name = mount["name"]
            path = mount["mount_point"]
            if (
                not path.startswith("/mnt/")
                or Path(path).as_posix() != path
                or ".." in Path(path).parts
            ):
                raise ValueError("unsafe VM mount point")
            if any(
                os.path.islink(str(parent))
                for parent in [Path(path), *Path(path).parents]
            ):
                raise ValueError("VM mount path must not cross a symlink")
            Path(path).mkdir(parents=True, exist_ok=True, mode=0o700)
            if mount["kind"] == "scratch":
                sectors = mount["size_gb"] * (2**30) // 512
                # One dm-linear device per declared range (a LUKS2 mapping cannot share its data
                # device), then a per-boot integrity volume with a memory-only header on it.
                range_name = "chutes-vm-range-" + name
                mapper = "chutes-vm-scratch-" + name
                await command(
                    [
                        "dmsetup",
                        "create",
                        range_name,
                        "--table",
                        f"0 {sectors} linear {device_number(scratch_fd)} "
                        f"{scratch_offset}",
                    ]
                )
                self.devices.append(("range", range_name))
                copy = await prepare_ephemeral_volume(
                    "/dev/mapper/" + range_name, mapper, command=command
                )
                copy.close()
                self.devices.append(("crypt", mapper))
                scratch_offset += sectors
                await command(
                    [
                        "mkfs.ext4",
                        "-q",
                        "-E",
                        "lazy_itable_init=0",
                        "/dev/mapper/" + mapper,
                    ]
                )
                await command(
                    [
                        "mount",
                        "-o",
                        "nosuid,nodev,errors=remount-ro",
                        "/dev/mapper/" + mapper,
                        path,
                    ]
                )
                self.mounted.append(path)
                os.chown(path, 1000, 1000)
                os.chmod(path, 0o700)
                results.append({"name": name, "mounted": True})
                continue
            if mount["kind"] == "chutefs":
                if self.private is None:
                    raise RuntimeError("VM private filesystem client is unavailable")
                mounted = await self.private.prepare(mount)
                results.append({"name": name, "mounted": mounted})
                continue
            key = self.keys.pop(name, None)
            if key is None:
                if mount["required"]:
                    raise RuntimeError("required VM mount key has not been provisioned")
                results.append({"name": name, "mounted": False})
                continue
            try:
                # The validator's floor comes first: a mount without it is refused before
                # the isLuks probe (the popped key is still zeroed below).
                confirmed, pinned = floor_state(volume_state, name)
                vid = str(UUID(mount["volume_id"]))
                device_fd = descriptors[vid]
                device = f"/proc/self/fd/{device_fd}"
                mapper = "chutes-vm-" + vid
                probe = await asyncio.create_subprocess_exec(
                    "cryptsetup",
                    "isLuks",
                    device,
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                    pass_fds=(device_fd,),
                )
                if await probe.wait():
                    # Initialize only an entirely zero allocated volume, never an unrecognized disk.
                    def empty():
                        os.lseek(device_fd, 0, os.SEEK_SET)
                        while block := os.read(device_fd, 1024 * 1024):
                            if any(block):
                                return False
                        return True

                    if not await asyncio.to_thread(empty):
                        raise RuntimeError(
                            "VM volume is neither LUKS nor blank; explicit recovery required"
                        )
                    await self._format(device, device_fd, key)
                    fresh = True
                else:
                    fresh = False
                # A fresh ro volume is opened read/write for mkfs and then mounted ,ro.
                readonly = (not fresh) and mount["mode"] == "ro"
                try:
                    copy = await self._open_checked(
                        device, device_fd, mapper, key, readonly=readonly
                    )
                except _OpenFailed as failed:
                    # An integrity format interrupted before its metadata was complete makes
                    # open itself fail; only a never-readied volume is re-initialised.
                    if fresh or pinned:
                        raise MountRefusal("luks_policy") from failed.__cause__
                    copy = await self._reinitialise(device, device_fd, mapper, key)
                    fresh = True
                try:
                    if not fresh and not await self._has_filesystem(mapper):
                        await self._close_crypt(mapper)
                        if pinned:
                            # A readied volume is never auto-erased.
                            raise MountRefusal("filesystem_missing")
                        copy.close()
                        copy = await self._reinitialise(device, device_fd, mapper, key)
                        fresh = True
                    if fresh:
                        await command(["mkfs.ext4", "-q", "/dev/mapper/" + mapper])
                    await command(
                        [
                            "mount",
                            "-o",
                            "nosuid,nodev,errors=remount-ro"
                            + (",ro" if mount["mode"] == "ro" else ""),
                            "/dev/mapper/" + mapper,
                            path,
                        ]
                    )
                    self.mounted.append(path)
                    try:
                        directory = marker_directory(path)
                        disk = read_generation_marker(directory)
                        if disk not in (confirmed, confirmed + 1):
                            # Refuse before writing any marker (module docstring: the floor rule).
                            raise MountRefusal(
                                "generation_stale"
                                if disk < confirmed
                                else "generation_invalid"
                            )
                        if mount["mode"] == "ro":
                            generation = disk
                        else:
                            generation = confirmed + 1
                            await self._write_generation(directory, generation)
                    except BaseException:
                        with contextlib.suppress(Exception):
                            await command(["umount", path])
                            self.mounted.remove(path)
                        with contextlib.suppress(Exception):
                            await self._close_crypt(mapper)
                        raise
                    if fresh and mount["mode"] != "ro":
                        os.chown(path, 1000, 1000)
                        os.chmod(path, 0o700)
                    results.append(
                        {
                            "name": name,
                            "mounted": True,
                            "luks_uuid": copy.luks_uuid,
                            "luks_header_sha256": copy.header_sha256,
                            "luks_header_bytes": copy.header_bytes,
                            "disk_generation": disk,
                            "generation": generation,
                            "luks_integrity": luks_policy.integrity_wire_value(
                                copy.facts
                            ),
                        }
                    )
                finally:
                    copy.close()
            finally:
                key[:] = b"\0" * len(key)
        return results

    async def healthy(self):
        for path in self.mounted:
            if not await asyncio.to_thread(os.path.ismount, path):
                return False
        return self.private is None or await self.private.healthy()

    async def stop(self):
        try:
            if self.private is not None:
                await self.private.stop()
            for path in reversed(self.mounted):
                await command(["umount", path])
            self.mounted.clear()
            # Reverse creation order: each crypt mapping closes before the range underneath it. A
            # failing teardown is logged and never stops the rest or the key zeroisation below.
            for kind, device in reversed(self.devices):
                argv = (
                    ["cryptsetup", "close", device]
                    if kind == "crypt"
                    else ["dmsetup", "remove", device]
                )
                try:
                    await command(argv)
                except Exception:  # noqa: BLE001 - fixed message, keep tearing down
                    sys.stderr.write(
                        f"chutes-vm-guest: {kind} {device} teardown failed\n"
                    )
        finally:
            self.devices.clear()
            for key in self.keys.values():
                key[:] = b"\0" * len(key)
            self.keys.clear()
