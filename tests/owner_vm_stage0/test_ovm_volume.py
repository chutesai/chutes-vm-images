"""The owner volume over a fake cryptsetup/dmsetup: blank detection, the policy's format
and open argv, key_rejected and luks_policy, the dm-linear owner-root from 1 MiB, the record.

The mappings sit in a ``/dev`` laid out as the kernel and udev leave it: ``/dev/dm-N`` nodes,
``/dev/mapper/<name> -> ../dm-N`` symlinks and ``/sys/block/dm-N/{dm/name,dev}``. The ``dm-N`` nodes are
files that a patched ``os.fstat`` reports as block devices ``252:N`` (an unprivileged test cannot
``mknod``)."""

import contextlib
import errno
import os
import stat
import time

import pytest
from chutes_owner_vm_stage0 import record as rec
from chutes_owner_vm_stage0 import volume as vol
from chutes_owner_vm_stage0.protocol import Refusal
from chutes_guest_common import luks_policy

from .conftest import a_record

MIB = 1024 * 1024
DM_MAJOR = 252


def block_nodes(monkeypatch, numbers):
    """``os.fstat`` reports the files in ``numbers`` (by ``(st_dev, st_ino)``) as block devices with
    those device numbers; every other descriptor is answered as it is."""
    real_fstat = os.fstat

    def fstat(fd):
        info = real_fstat(fd)
        rdev = numbers.get((info.st_dev, info.st_ino))
        if rdev is None:
            return info
        fields = list(info)[:10]
        fields[0] = stat.S_IFBLK | stat.S_IMODE(info.st_mode)
        return os.stat_result(fields, {"st_rdev": rdev})

    monkeypatch.setattr(os, "fstat", fstat)


def udev_devices(tmp_path, monkeypatch, sizes, *, block=True):
    """``/dev`` and ``/sys/block`` for the mappings ``sizes`` (name -> bytes, minors in order).
    Returns ``(mapper_dir, sys_block, {name: dm-N node})``. With ``block=False`` the nodes stay plain
    files (fstat says so)."""
    dev = tmp_path / "dev"
    (dev / "mapper").mkdir(parents=True)
    sys_block = tmp_path / "sys" / "block"
    numbers, nodes = {}, {}
    for minor, (name, size) in enumerate(sizes.items()):
        node = dev / f"dm-{minor}"
        with open(node, "wb") as handle:
            handle.truncate(size)
        (dev / "mapper" / name).symlink_to(f"../dm-{minor}")
        entry = sys_block / f"dm-{minor}"
        (entry / "dm").mkdir(parents=True)
        (entry / "dm" / "name").write_text(name + "\n", encoding="ascii")
        (entry / "dev").write_text(f"{DM_MAJOR}:{minor}\n", encoding="ascii")
        info = os.stat(node)
        numbers[(info.st_dev, info.st_ino)] = os.makedev(DM_MAJOR, minor)
        nodes[name] = node
    if block:
        block_nodes(monkeypatch, numbers)
    return dev / "mapper", sys_block, nodes


def open_descriptors() -> int:
    return len(os.listdir("/proc/self/fd"))


def device(tmp_path, size=96 * MIB, data=None):
    path = tmp_path / "disk.raw"
    with open(path, "wb") as handle:
        handle.truncate(size)
        if data:
            for offset, value in data:
                handle.seek(offset)
                handle.write(value)
    return path


def owner_volume(path, runner, mapper_dir=None, sys_block=None, **options):
    async def resolve(stack):
        fd = os.open(path, os.O_RDWR)
        stack.callback(os.close, fd)
        return fd

    return vol.OwnerVolume(
        resolve=resolve,
        run_command=runner,
        mapper_dir=mapper_dir or path.parent,
        sys_block=sys_block or path.parent / "no-sys-block",
        **options,
    )


@pytest.mark.asyncio
async def test_a_zero_disk_is_blank(tmp_path, runner):
    volume = owner_volume(device(tmp_path), runner)
    view = await volume.inspect()
    assert view.state == "blank"
    assert view.answer()["state"] == "blank"
    volume.release()


@pytest.mark.parametrize("offset", [0, 96 * MIB - 4096, 40 * MIB])
@pytest.mark.asyncio
async def test_non_zero_bytes_in_the_probed_ranges_are_not_blank(
    tmp_path, runner, offset
):
    volume = owner_volume(device(tmp_path, data=[(offset, b"x")]), runner)
    view = await volume.inspect()
    # Bytes only in the middle (outside the first and last 32 MiB) still count as blank (volume-check).
    assert view.state == ("blank" if offset == 40 * MIB else "other")
    with pytest.raises(Refusal) if view.state == "other" else contextlib.nullcontext():
        view.answer()


@pytest.mark.asyncio
async def test_a_luks_header_outside_the_policy_is_luks_policy(
    tmp_path, runner, monkeypatch
):
    volume = owner_volume(device(tmp_path, data=[(0, b"LUKS\xba\xbe")]), runner)
    monkeypatch.setattr(luks_policy, "read_header_region", lambda read, policy: b"r")

    def bad(region, policy):
        raise luks_policy.LuksPolicyError("header_short")

    monkeypatch.setattr(luks_policy.HeaderCopy, "from_region", staticmethod(bad))
    with pytest.raises(Refusal) as refused:
        await volume.inspect()
    assert refused.value.code == "luks_policy"


@pytest.mark.asyncio
async def test_format_is_the_policys_argv_with_the_key_on_stdin(tmp_path, runner):
    volume = owner_volume(device(tmp_path), runner)
    await volume.acquire()
    await volume.format(bytearray(b"k" * 32))
    argv, stdin = runner.calls[0]
    assert argv == luks_policy.format_argv(
        volume.device, luks_policy.BYOVM_INTEGRITY_POLICY
    )
    assert (
        "--integrity" in argv
        and "hmac-sha256" in argv
        and "--integrity-no-wipe" not in argv
    )
    assert stdin == b"k" * 32
    assert all(b"k" * 32 not in arg.encode() for arg in argv)
    volume.release()


@pytest.mark.asyncio
async def test_several_writers_do_the_tag_wipe_on_a_mapping_of_their_own(
    tmp_path, runner, monkeypatch
):
    volume = owner_volume(device(tmp_path), runner, format_writers=8)
    await volume.acquire()
    view, filled = vol.VolumeView("luks2", Copy()), []
    closed = []
    monkeypatch.setattr(Copy, "close", lambda _self: closed.append(True), raising=False)

    async def inspect():
        return view

    def fill(fd, writers, progress):
        filled.append((os.pread(fd, 4, 0), writers))
        progress(50)

    mapped = tmp_path / "mapped"
    mapped.write_bytes(b"dat")
    monkeypatch.setattr(volume, "inspect", inspect)
    monkeypatch.setattr(
        volume, "_mapper_fd", lambda name, flags: os.open(mapped, os.O_RDONLY)
    )
    monkeypatch.setattr(vol, "fill", fill)
    heard = []
    await volume.format(bytearray(b"k" * 32), heard.append)
    (made, key), (opened, again), (shut, _none) = runner.calls
    assert "--integrity" in made and "--integrity-no-wipe" in made
    assert opened[:2] == ["cryptsetup", "open"] and opened[-1] == vol.FILL_MAPPER
    # The validated copy of the header in memory, as at every open; no journal for zeros.
    assert opened[opened.index("--header") + 1] == Copy.path
    assert "--integrity-no-journal" in opened
    assert shut == ["cryptsetup", "close", vol.FILL_MAPPER]
    assert key == again == b"k" * 32
    assert filled == [(b"dat", 8)] and heard == [50] and closed == [True]
    volume.release()


@pytest.mark.parametrize("size", [4096, MIB, 9 * MIB + 4096, 64 * MIB])
@pytest.mark.parametrize("writers", [2, 8])
def test_the_fill_writes_every_sector_and_the_first_block_first(
    tmp_path, monkeypatch, size, writers
):
    disk = tmp_path / "disk"
    disk.write_bytes(b"\xff" * size)
    real, offsets, synced = os.pwrite, [], []

    def pwrite(fd, data, offset):
        offsets.append(offset)
        return real(fd, data, offset)

    monkeypatch.setattr(vol.os, "pwrite", pwrite)
    monkeypatch.setattr(vol.os, "fsync", lambda _fd: synced.append(len(offsets)))
    heard = []
    with open(disk, "r+b") as handle:
        vol.fill(handle.fileno(), writers, heard.append)
    assert disk.read_bytes() == bytes(size)
    # A start that is cut off later finds an empty record region and formats again.
    assert offsets[0] == 0 and synced == [1, len(offsets)]
    assert len(set(offsets)) == len(offsets)
    assert heard == sorted(set(heard)) and heard[-1] == 100


def test_a_failed_write_ends_the_fill(tmp_path, monkeypatch):
    disk = tmp_path / "disk"
    disk.write_bytes(bytes(32 * MIB))
    real, written = os.pwrite, []

    def pwrite(fd, data, offset):
        written.append(offset)
        if offset == 9 * MIB:
            raise OSError(errno.EIO, "disk")
        time.sleep(0.001)
        return real(fd, data, offset)

    monkeypatch.setattr(vol.os, "pwrite", pwrite)
    with open(disk, "r+b") as handle, pytest.raises(OSError, match="disk"):
        vol.fill(handle.fileno(), 4, lambda _percent: None)
    assert len(written) < 32  # the other writers stop


class Copy:
    path = "/proc/self/fd/99"
    memfd = 99
    facts = None
    policy = luks_policy.BYOVM_INTEGRITY_POLICY


@pytest.mark.asyncio
async def test_open_maps_a_wrong_key_to_key_rejected(tmp_path, runner):
    volume = owner_volume(device(tmp_path), runner)
    await volume.acquire()
    runner.fail.add("cryptsetup open")
    with pytest.raises(Refusal) as refused:
        await volume.open(Copy(), bytearray(32))
    assert refused.value.code == "key_rejected"
    assert not volume.opened
    volume.release()


@pytest.mark.asyncio
async def test_open_asserts_the_tables_and_closes_on_a_mismatch(
    tmp_path, runner, monkeypatch
):
    volume = owner_volume(device(tmp_path), runner)
    await volume.acquire()

    def mismatch(*args, **kwargs):
        raise luks_policy.LuksPolicyError("status")

    monkeypatch.setattr(luks_policy, "assert_status", mismatch)
    with pytest.raises(Refusal) as refused:
        await volume.open(Copy(), bytearray(32))
    assert refused.value.code == "luks_policy"
    argvs = [argv for argv, _ in runner.calls]
    assert argvs[0][:6] == [
        "cryptsetup",
        "open",
        "--type",
        "luks2",
        "--header",
        Copy.path,
    ]
    assert argvs[-1] == ["cryptsetup", "close", "owner-os"]
    volume.release()


@pytest.mark.asyncio
async def test_open_with_matching_tables(tmp_path, runner, monkeypatch):
    volume = owner_volume(device(tmp_path), runner)
    await volume.acquire()
    monkeypatch.setattr(luks_policy, "assert_status", lambda *a, **k: None)
    monkeypatch.setattr(luks_policy, "assert_integrity_status", lambda *a, **k: None)
    await volume.open(Copy(), bytearray(32))
    assert volume.opened
    argvs = [argv for argv, _ in runner.calls]
    assert ["dmsetup", "table", "owner-os_dif"] in argvs
    assert [
        "cryptsetup",
        "status",
        "--header",
        Copy.path,
        "/dev/mapper/owner-os",
    ] in argvs
    await volume.close()
    assert runner.calls[-1][0] == ["cryptsetup", "close", "owner-os"]
    volume.release()


@pytest.mark.asyncio
async def test_owner_root_is_a_linear_map_from_one_mib(tmp_path, runner, monkeypatch):
    # The table names owner-os by the kernel's number for that name (dm-2 here, among other mappings).
    mapper, sys_block, _ = udev_devices(
        tmp_path, monkeypatch, {"root": 4096, "owner-os_dif": 4096, "owner-os": 4096}
    )
    volume = owner_volume(
        device(tmp_path), runner, mapper_dir=mapper, sys_block=sys_block
    )
    runner.answer("blockdev --getsize64", str(64 * 1024**3).encode())
    await volume.map_root()
    argv = runner.calls[-1][0]
    sectors = 64 * 1024**3 // 512 - 2048
    assert argv == [
        "dmsetup",
        "create",
        "owner-root",
        "--table",
        f"0 {sectors} linear 252:2 2048",
    ]
    await volume.close()
    assert runner.calls[-1][0] == ["dmsetup", "remove", "owner-root"]


@pytest.mark.asyncio
async def test_map_root_refuses_without_the_kernels_owner_os_mapping(
    tmp_path, runner, monkeypatch
):
    mapper, sys_block, _ = udev_devices(tmp_path, monkeypatch, {"owner-os_dif": 4096})
    volume = owner_volume(
        device(tmp_path), runner, mapper_dir=mapper, sys_block=sys_block
    )
    with pytest.raises(vol.MappingMismatch):
        await volume.map_root()
    assert not any(argv[:2] == ["dmsetup", "create"] for argv, _ in runner.calls)


def test_the_record_is_read_and_written_through_udevs_mapper_symlink(
    tmp_path, runner, monkeypatch
):
    """Under udev ``/dev/mapper/owner-os`` is a symlink to ``../dm-N``; the record is read and
    written through it (an ``O_NOFOLLOW`` open fails with ELOOP)."""
    mapper, sys_block, nodes = udev_devices(
        tmp_path, monkeypatch, {"owner-os_dif": 4096, "owner-os": 2 * MIB}
    )
    assert (mapper / "owner-os").is_symlink()
    volume = owner_volume(
        device(tmp_path), runner, mapper_dir=mapper, sys_block=sys_block
    )
    before = open_descriptors()
    assert volume.read_record() is None
    volume.write_record(a_record(5))
    assert volume.read_record() == a_record(5)
    assert nodes["owner-os"].read_bytes()[:4096] == rec.encode(a_record(5))
    assert nodes["owner-os_dif"].read_bytes() == bytes(4096)
    assert open_descriptors() == before


def test_a_nofollow_open_fails_on_udevs_symlink(tmp_path, monkeypatch):
    """Why the record is not opened with ``O_NOFOLLOW``: on ``/dev/mapper/<name>`` it is ELOOP under udev."""
    mapper, _, _ = udev_devices(tmp_path, monkeypatch, {"owner-os": 4096})
    with pytest.raises(OSError) as failed:
        os.open(mapper / "owner-os", os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    assert failed.value.errno == errno.ELOOP


@pytest.mark.parametrize(
    "access", ["read_record", "write_record", "root_reader", "root_writer"]
)
@pytest.mark.parametrize("case", ["plain_file", "other_mapping", "not_mapped"])
def test_a_mapper_path_that_is_not_the_kernels_mapping_is_refused(
    tmp_path, runner, monkeypatch, access, case
):
    """Every mapper open (owner-os and owner-root, read and write) keeps its descriptor only when it is
    a block device with the kernel's number for that name; otherwise nothing is read or written and
    the descriptor is closed."""
    sizes = {"owner-os": 2 * MIB, "owner-root": 8192}
    if case == "not_mapped":
        sizes = {"owner-os_dif": 2 * MIB}
    mapper, sys_block, nodes = udev_devices(
        tmp_path, monkeypatch, sizes, block=case != "plain_file"
    )
    name = "owner-root" if access.startswith("root_") else "owner-os"
    if case == "other_mapping":
        # udev's link points at another mapping's node (a block device, the wrong number).
        other = "owner-os" if name == "owner-root" else "owner-root"
        (mapper / name).unlink()
        (mapper / name).symlink_to(f"../{nodes[other].name}")
    elif case == "not_mapped":
        (mapper / name).symlink_to("../dm-0")
    volume = owner_volume(
        device(tmp_path), runner, mapper_dir=mapper, sys_block=sys_block
    )
    before = {path: path.read_bytes() for path in nodes.values()}
    descriptors = open_descriptors()
    with pytest.raises(vol.MappingMismatch):
        if access == "read_record":
            volume.read_record()
        elif access == "write_record":
            volume.write_record(a_record(5))
        elif access == "root_reader":
            volume.root_reader()(1024, 1024)
        else:
            with volume.root_writer() as write:
                write(b"x" * 4096)
    assert open_descriptors() == descriptors
    assert {path: path.read_bytes() for path in nodes.values()} == before


@pytest.mark.parametrize(
    "dev_text", ["252:3\n", "252:3", "  252:3  \n"], ids=["newline", "bare", "padded"]
)
def test_mapping_device_is_the_kernels_number_for_the_name(tmp_path, dev_text):
    sys_block = tmp_path / "block"
    for minor, name in enumerate(["root", "owner-os_dif", "owner-os-x", "owner-os"]):
        (sys_block / f"dm-{minor}" / "dm").mkdir(parents=True)
        (sys_block / f"dm-{minor}" / "dm" / "name").write_text(name + "\n")
        (sys_block / f"dm-{minor}" / "dev").write_text(
            dev_text if name == "owner-os" else f"252:{minor}\n"
        )
    assert vol.mapping_device("owner-os", sys_block=sys_block) == os.makedev(252, 3)
    assert vol.mapping_device("owner-os_dif", sys_block=sys_block) == os.makedev(252, 1)


@pytest.mark.parametrize("dev_text", ["", "252", "252:", "x:3", "252:3:1", "-1:3"])
def test_mapping_device_refuses_a_number_it_cannot_read(tmp_path, dev_text):
    sys_block = tmp_path / "block"
    (sys_block / "dm-0" / "dm").mkdir(parents=True)
    (sys_block / "dm-0" / "dm" / "name").write_text("owner-os\n")
    (sys_block / "dm-0" / "dev").write_text(dev_text)
    with pytest.raises(vol.MappingMismatch):
        vol.mapping_device("owner-os", sys_block=sys_block)
    with pytest.raises(vol.MappingMismatch):
        vol.mapping_device("owner-root", sys_block=sys_block)
    with pytest.raises(vol.MappingMismatch):
        vol.mapping_device("owner-os", sys_block=tmp_path / "empty")


@pytest.mark.asyncio
async def test_the_seed_copy_and_counters(tmp_path, runner, monkeypatch):
    mapper, sys_block, nodes = udev_devices(
        tmp_path, monkeypatch, {"owner-os": 2 * MIB, "owner-root": 8192}
    )
    seed = tmp_path / "seed.ext4"
    image = bytearray(4096)
    image[1024 + 0x38 : 1024 + 0x3A] = (0xEF53).to_bytes(2, "little")
    image[1024 + 0x178 : 1024 + 0x180] = (77).to_bytes(8, "little")
    seed.write_bytes(bytes(image))
    volume = owner_volume(
        device(tmp_path), runner, mapper_dir=mapper, sys_block=sys_block
    )
    volume.copy_seed(seed)
    assert nodes["owner-root"].read_bytes()[:4096] == bytes(image)
    assert nodes["owner-os"].read_bytes() == bytes(2 * MIB)
    runner.answer("dumpe2fs -h", b"Journal sequence:          0x00000009\n")
    assert await volume.counters() == rec.Counters(77, 9)
    runner.answer("e2fsck", returncode=4)
    assert await volume.fsck("-p") == 4
    assert runner.calls[-1][0] == ["e2fsck", "-p", str(mapper / "owner-root")]
