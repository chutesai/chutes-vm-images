"""data-volumes/v1 in stage 0, module by module: the data volume's own mappings, record and pinned mkfs over
the OS volume's policy code; the GCP disks (the ``google-ovol-`` link, else the identify page; whole-disk
NVMe only, never the boot disk); the discovery cap before any header is read; the device pinning (distinct
device numbers); the mount inside the prepared root and the rescue mount."""

import os
import shutil
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
from chutes_owner_vm_stage0 import data_volume as dv
from chutes_owner_vm_stage0 import protocol
from chutes_owner_vm_stage0 import record as rec
from chutes_owner_vm_stage0 import volume as vol
from chutes_owner_vm_stage0.protocol import Refusal
from chutes_guest_common import luks_policy

from .conftest import RELEASE
from .test_ovm_volume import MIB, Copy, block_nodes, device, udev_devices

VOLUME_A = str(uuid.uuid5(uuid.NAMESPACE_URL, "chutes-test-volume-a"))
VOLUME_B = str(uuid.uuid5(uuid.NAMESPACE_URL, "chutes-test-volume-b"))
NAME_A = protocol.data_device_name(VOLUME_A)
NAME_B = protocol.data_device_name(VOLUME_B)


def data_volume(path, runner, mapper_dir=None, sys_block=None, name=NAME_A):
    async def resolve(stack):
        fd = os.open(path, os.O_RDWR)
        stack.callback(os.close, fd)
        return fd

    return vol.DataVolume(
        device_name=name,
        resolve=resolve,
        run_command=runner,
        mapper_dir=mapper_dir or path.parent,
        sys_block=sys_block or path.parent / "no-sys-block",
    )


# --- the data volume ------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_data_volume_has_its_own_mappings_under_the_os_policy(
    tmp_path, runner, monkeypatch
):
    mapper, sys_block, _ = udev_devices(
        tmp_path,
        monkeypatch,
        {f"{NAME_A}_dif": 4096, NAME_A: 4096, f"{NAME_A}-data": 4096},
    )
    volume = data_volume(device(tmp_path), runner, mapper, sys_block)
    await volume.acquire()
    await volume.format(bytearray(b"k" * 32))
    assert runner.calls[0][0] == luks_policy.format_argv(
        volume.device, luks_policy.BYOVM_INTEGRITY_POLICY
    )
    monkeypatch.setattr(luks_policy, "assert_status", lambda *a, **k: None)
    monkeypatch.setattr(luks_policy, "assert_integrity_status", lambda *a, **k: None)
    await volume.open(Copy(), bytearray(b"k" * 32))
    argvs = [argv for argv, _ in runner.calls]
    assert argvs[1][-2:] == [volume.device, NAME_A]
    assert ["dmsetup", "table", f"{NAME_A}_dif"] in argvs
    runner.answer("blockdev --getsize64", str(64 * 1024**3).encode())
    await volume.map_root()
    sectors = 64 * 1024**3 // 512 - 2048
    assert runner.calls[-1][0] == [
        "dmsetup",
        "create",
        f"{NAME_A}-data",
        "--table",
        f"0 {sectors} linear 252:1 2048",
    ]
    assert volume.root_path == str(mapper / f"{NAME_A}-data")
    await volume.close()
    assert [argv for argv, _ in runner.calls[-2:]] == [
        ["dmsetup", "remove", f"{NAME_A}-data"],
        ["cryptsetup", "close", NAME_A],
    ]
    # every key reached cryptsetup on stdin only
    assert all(b"k" * 32 not in " ".join(argv).encode() for argv, _ in runner.calls)
    volume.release()


@pytest.mark.asyncio
async def test_mkfs_is_pinned_and_runs_only_on_the_kernels_mapping(
    tmp_path, runner, monkeypatch
):
    mapper, sys_block, nodes = udev_devices(
        tmp_path, monkeypatch, {NAME_A: 2 * MIB, f"{NAME_A}-data": 8192}
    )
    volume = data_volume(device(tmp_path), runner, mapper, sys_block)
    await volume.make_filesystem()
    # no ext4 feature that e2fsprogs before 1.47 cannot repair
    assert runner.calls[-1][0] == [
        "mkfs.ext4",
        "-q",
        "-F",
        "-O",
        "^orphan_file,^metadata_csum_seed",
        "-E",
        "nodiscard",
        str(mapper / f"{NAME_A}-data"),
    ]
    # udev's link to another mapping's node: no mkfs at all
    (mapper / f"{NAME_A}-data").unlink()
    (mapper / f"{NAME_A}-data").symlink_to(f"../{nodes[NAME_A].name}")
    runner.calls.clear()
    with pytest.raises(vol.MappingMismatch):
        await volume.make_filesystem()
    with pytest.raises(vol.MappingMismatch):
        volume.check_fs_mapping()
    assert runner.calls == []


MKE2FS = shutil.which("mkfs.ext4", path="/usr/sbin:/sbin:/usr/bin:/bin")
DUMPE2FS = shutil.which("dumpe2fs", path="/usr/sbin:/sbin:/usr/bin:/bin")
E2FSCK = shutil.which("e2fsck", path="/usr/sbin:/sbin:/usr/bin:/bin")


def _e2fsprogs_version(binary):
    """``(major, minor)`` of the e2fsprogs ``binary`` belongs to (``mke2fs 1.47.2 (...)``), else None."""
    if binary is None:
        return None
    import re
    import subprocess

    banner = subprocess.run([binary, "-V"], capture_output=True, text=True)
    found = re.search(r"\b(\d+)\.(\d+)(?:\.\d+)?\b", banner.stderr + banner.stdout)
    return (int(found[1]), int(found[2])) if found else None


E2FSPROGS = _e2fsprogs_version(MKE2FS)


@pytest.mark.skipif(
    MKE2FS is None or DUMPE2FS is None, reason="mkfs.ext4 or dumpe2fs is not installed"
)
@pytest.mark.skipif(
    E2FSPROGS is not None and E2FSPROGS < (1, 47),
    reason="e2fsprogs before 1.47 knows no orphan_file (stage 0 has 1.47)",
)
@pytest.mark.asyncio
async def test_the_pinned_mkfs_makes_no_feature_old_e2fsprogs_cannot_repair(
    tmp_path, monkeypatch
):
    """On the real tools the pinned argv makes ext4 without ``orphan_file`` and ``metadata_csum_seed``
    (e2fsprogs 1.47.2 enables both by default), which stage 0's readers and ``e2fsck -p`` accept."""
    image = tmp_path / "volume.img"
    with open(image, "wb") as handle:
        handle.truncate(64 * MIB)
    tools = {"mkfs.ext4": MKE2FS, "dumpe2fs": DUMPE2FS, "e2fsck": E2FSCK}

    async def run(argv, **kwargs):
        argv = [tools.get(argv[0], argv[0]), *argv[1:]]
        return await vol.run(argv, **kwargs)

    volume = data_volume(image, run)
    monkeypatch.setattr(volume, "check_fs_mapping", lambda: None)
    monkeypatch.setattr(
        type(volume), "root_path", property(lambda self: str(image)), raising=True
    )
    await volume.make_filesystem()
    header = await vol.run([DUMPE2FS, "-h", str(image)])
    text = header.stdout.decode()
    (features,) = [
        line for line in text.splitlines() if line.startswith("Filesystem features:")
    ]
    names = set(features.split(":", 1)[1].split())
    assert "orphan_file" not in names and "metadata_csum_seed" not in names
    assert {"has_journal", "extent", "metadata_csum"} <= names  # still a modern ext4
    fd = os.open(image, os.O_RDONLY)
    try:
        assert rec.ext4_kbytes_written(lambda n, at: os.pread(fd, n, at)) >= 0
    finally:
        os.close(fd)
    assert rec.journal_sequence(text) >= 0
    if E2FSCK is not None:
        assert (await vol.run([E2FSCK, "-p", str(image)], check=False)).returncode == 0


def test_a_data_volumes_record_is_its_own_and_on_its_own_mapping(
    tmp_path, runner, monkeypatch
):
    mapper, sys_block, nodes = udev_devices(
        tmp_path, monkeypatch, {NAME_A: 2 * MIB, "owner-os": 2 * MIB}
    )
    volume = data_volume(device(tmp_path), runner, mapper, sys_block)
    assert volume.read_record() is None
    record = rec.VolumeRecord(VOLUME_A, 1, RELEASE, 1, rec.Counters(5, 1))
    volume.write_record(record)
    assert volume.read_record() == record
    assert nodes[NAME_A].read_bytes()[:4096] == rec.encode_volume(record)
    assert nodes["owner-os"].read_bytes() == bytes(2 * MIB)
    # an OS record on a data volume is no volume record
    nodes[NAME_A].write_bytes(rec.encode(rec.decode(rec.encode(_os_record()))))
    with pytest.raises(rec.RecordInvalid):
        volume.read_record()


def _os_record():
    return rec.Record(
        vm_id="6f1c8f0e-4b8b-5f0e-9a1d-2b3c4d5e6f70",
        generation=3,
        stage0_release=RELEASE,
        written_at=1,
        counters=rec.Counters(1, 1),
    )


@pytest.mark.asyncio
async def test_a_luks_header_outside_the_policy_is_other_on_a_data_disk(
    tmp_path, runner, monkeypatch
):
    """The OS volume refuses it (luks_policy); a data disk reports it as ``other`` so discovery
    and the data-volume check decide (never opened or formatted)."""
    path = device(tmp_path, data=[(0, b"LUKS\xba\xbe")])
    monkeypatch.setattr(luks_policy, "read_header_region", lambda read, policy: b"r")

    def bad(region, policy):
        raise luks_policy.LuksPolicyError("header_short")

    monkeypatch.setattr(luks_policy.HeaderCopy, "from_region", staticmethod(bad))
    view = await data_volume(path, runner).inspect()
    assert view.state == "other"
    (tmp_path / "b").mkdir()
    blank = await data_volume(device(tmp_path / "b"), runner).inspect()
    assert blank.state == "blank"


@pytest.mark.asyncio
async def test_a_fresh_inspect_drops_the_page_cache_before_it_reads(
    tmp_path, runner, monkeypatch
):
    """The first use's blank re-check drops the pinned device's page cache with
    ``ioctl(BLKFLSBUF)`` before it reads, so a write that never passed through this kernel (the host, a
    second instance) is seen; an ordinary inspect never does."""
    volume = data_volume(device(tmp_path), runner)
    order = []
    monkeypatch.setattr(
        vol.fcntl, "ioctl", lambda fd, request: order.append(("ioctl", fd, request))
    )
    real_is_blank = volume._is_blank

    def is_blank():
        order.append(("read", volume.fd))
        return real_is_blank()

    monkeypatch.setattr(volume, "_is_blank", is_blank)
    assert (await volume.inspect()).state == "blank"  # the read: no drop
    assert order == [("read", volume.fd)]
    order.clear()
    assert (await volume.inspect(fresh=True)).state == "blank"
    assert order == [("ioctl", volume.fd, vol.BLKFLSBUF), ("read", volume.fd)]
    assert vol.BLKFLSBUF == (0x12 << 8) | 97  # linux/fs.h _IO(0x12, 97)
    volume.release()


@pytest.mark.asyncio
async def test_a_cache_drop_that_fails_raises_before_any_read(tmp_path, runner):
    """On anything but a block device (or without CAP_SYS_ADMIN) BLKFLSBUF fails: the fresh inspect
    raises, so the data-volume open closes the volume (volume_data_io_error) and nothing is read or formatted.
    """
    volume = data_volume(device(tmp_path), runner)
    with pytest.raises(OSError):
        await volume.inspect(fresh=True)  # a regular file: ENOTTY
    assert runner.calls == []
    volume.release()


# --- the GCP disks ---------------------------------------------------------------------------------


def identify_page(name) -> bytes:
    page = bytearray(4096)
    text = ('{"device_name":"%s"}' % name).encode()
    page[384 : 384 + len(text)] = text
    return bytes(page)


def gcp_world(tmp_path, *, links=None, identify=None, boot="nvme0n1"):
    """``/dev`` with NVMe namespaces nvme0n1 (boot) .. nvme0n4, ``/dev/disk/by-id`` links and the boot
    disk's by-label link to its partition, and a runner that answers ``nvme id-ns`` per namespace.
    """
    dev = tmp_path / "dev"
    by_id = dev / "disk/by-id"
    by_id.mkdir(parents=True)
    sys_class = tmp_path / "sys/class/block"
    sys_class.mkdir(parents=True)
    for index in range(1, 5):
        node = dev / f"nvme0n{index}"
        with open(node, "wb") as handle:
            handle.truncate(4 * MIB)
    (dev / "nvme0n1p1").write_bytes(b"")
    (dev / "sda").write_bytes(b"")
    (dev / "disk/by-label").mkdir(parents=True)
    (dev / "disk/by-label/chutes-root").symlink_to("../../nvme0n1p1")
    devices = tmp_path / "sys/devices" / boot / "nvme0n1p1"
    devices.mkdir(parents=True)
    (devices / "partition").write_text("1\n")
    (sys_class / "nvme0n1p1").symlink_to(devices)
    for name, target in (links or {}).items():
        (by_id / f"google-{name}").symlink_to(f"../../{target}")
    answers = identify or {}
    calls = []

    async def run(argv, *, stdin=None, pass_fds=(), check=True):
        calls.append([str(a) for a in argv])
        name = answers.get(Path(argv[-1]).name)
        if argv[:2] == ["nvme", "id-ns"] and name is not None:
            return vol.Completed(0, identify_page(name))
        return vol.Completed(1, b"")

    disks = dv.GcpDataDisks(
        run,
        dev_root=dev,
        sys_class_block=sys_class,
        mapper_dir=tmp_path / "mapper",
        sys_block=tmp_path / "sys/block",
    )
    return disks, dev, calls


@pytest.mark.asyncio
async def test_the_candidates_are_the_ovol_links_else_the_identify_pages(tmp_path):
    disks, dev, calls = gcp_world(
        tmp_path,
        links={NAME_A: "nvme0n3"},
        identify={"nvme0n2": "owner-os", "nvme0n4": NAME_B, "nvme0n1": NAME_B},
    )
    assert await disks.candidates() == [
        (NAME_A, dev / "nvme0n3"),
        (NAME_B, dev / "nvme0n4"),
    ]
    # the boot disk is never asked, and a linked namespace is not asked again
    asked = {Path(argv[-1]).name for argv in calls}
    assert asked == {"nvme0n2", "nvme0n4"}
    assert await disks.resolve(NAME_B) == dev / "nvme0n4"


@pytest.mark.parametrize(
    "target",
    ["nvme0n1", "nvme0n1p1", "sda"],
    ids=["the-boot-disk", "a-partition", "not-nvme"],
)
@pytest.mark.asyncio
async def test_a_link_to_the_boot_disk_a_partition_or_another_bus_is_no_candidate(
    tmp_path, target
):
    disks, _dev, _calls = gcp_world(tmp_path, links={NAME_A: target})
    assert await disks.candidates() == []
    with pytest.raises(dv.DeviceMissing):
        await disks.resolve(NAME_A)


@pytest.mark.parametrize("kind", ["a-link-to-another-disk", "a-sysfs-partition"])
@pytest.mark.asyncio
async def test_a_namespace_that_is_no_whole_disk_is_no_candidate(tmp_path, kind):
    """The whole-disk check beside the name: a namespace node that is a link to another disk, or that
    sysfs marks as a partition, is never a data disk."""
    disks, dev, _calls = gcp_world(tmp_path, identify={"nvme0n3": NAME_A})
    if kind == "a-link-to-another-disk":
        (dev / "nvme0n3").unlink()
        (dev / "nvme0n3").symlink_to("sda")
    else:
        (tmp_path / "sys/class/block/nvme0n3").mkdir()
        (tmp_path / "sys/class/block/nvme0n3/partition").write_text("3\n")
    assert await disks.candidates() == []
    assert dv.whole_disk(dev / "nvme0n4", tmp_path / "sys/class/block")


@pytest.mark.asyncio
async def test_a_name_on_two_disks_or_on_none_resolves_to_nothing(tmp_path):
    disks, _dev, _calls = gcp_world(
        tmp_path, identify={"nvme0n3": NAME_A, "nvme0n4": NAME_A}
    )
    assert len(await disks.candidates()) == 2
    with pytest.raises(dv.DeviceMissing):
        await disks.resolve(NAME_A)
    with pytest.raises(dv.DeviceMissing):
        await disks.resolve(NAME_B)


@pytest.mark.parametrize(
    "name",
    [
        "ovol-" + "0" * 31,
        "ovol-" + "A" * 32,
        "ovol-" + "0" * 32 + "-part1",
        "owner-os",
        "boot",
    ],
)
@pytest.mark.asyncio
async def test_only_ovol_hex_names_are_data_disks(tmp_path, name):
    disks, _dev, _calls = gcp_world(tmp_path, identify={"nvme0n3": name})
    assert await disks.candidates() == []


@pytest.mark.asyncio
async def test_a_pinned_data_disk_is_its_resolved_namespace(tmp_path, monkeypatch):
    disks, dev, _calls = gcp_world(tmp_path, links={NAME_A: "nvme0n3"})
    numbers = {}
    for index in range(1, 5):
        info = os.stat(dev / f"nvme0n{index}")
        numbers[(info.st_dev, info.st_ino)] = os.makedev(259, index)
    block_nodes(monkeypatch, numbers)
    volume = disks.volume(NAME_A)
    await volume.acquire()
    assert volume.device_number() == os.makedev(259, 3)
    assert volume.size() == 4 * MIB
    assert (await volume.inspect()).state == "blank"
    volume.release()
    # no such disk: acquire fails, and the data-volume check answers volume_data_absent for it
    with pytest.raises(dv.DeviceMissing):
        await disks.volume(NAME_B).acquire()


@pytest.mark.asyncio
async def test_bare_metal_has_no_data_disk(runner):
    disks = dv.NoDataDisks(runner)
    assert await disks.candidates() == []
    with pytest.raises(dv.DeviceMissing):
        await disks.volume(NAME_A).acquire()


# --- discovery and the data-volume check's pinning with stand-in disks ---------------------------


class StandIn:
    """A data disk as discovery and the data-volume check see it: its number, size and state,
    every call recorded."""

    def __init__(self, name, *, number, state="blank", header="cc" * 32, log=None):
        self.device_name, self.number, self.state, self.header = (
            name,
            number,
            state,
            header,
        )
        self.log = log if log is not None else []
        self.missing = False

    async def acquire(self):
        self.log.append(("acquire", self.device_name))
        if self.missing:
            raise dv.DeviceMissing(self.device_name)

    def device_number(self):
        return self.number

    def size(self):
        return 10 * 1024**3

    async def inspect(self):
        self.log.append(("inspect", self.device_name))
        if self.state == "luks2":
            from .conftest import FakeCopy

            return vol.VolumeView("luks2", FakeCopy(self.header))
        return vol.VolumeView(self.state)

    def release(self):
        self.log.append(("release", self.device_name))


class StandInDisks:
    def __init__(self, *disks):
        self.disks = {disk.device_name: disk for disk in disks}

    async def candidates(self):
        return [
            (name, Path(f"/dev/nvme0n{index}"))
            for index, name in enumerate(self.disks, start=2)
        ]

    def volume(self, name, device=None):
        if name not in self.disks:
            missing = StandIn(name, number=0)
            missing.missing = True
            return missing
        return self.disks[name]


@pytest.mark.asyncio
async def test_discovery_lists_each_data_disk_sorted_by_name():
    log = []
    disks = StandInDisks(
        StandIn(NAME_B, number=7, state="luks2", log=log),
        StandIn(NAME_A, number=8, log=log),
    )
    answer = await dv.discover(disks, max_volumes=2, owner_device=1)
    assert [entry["device_name"] for entry in answer] == sorted([NAME_A, NAME_B])
    by_name = {entry["device_name"]: entry for entry in answer}
    assert by_name[NAME_A] == {
        "device_name": NAME_A,
        "size_bytes": 10 * 1024**3,
        "state": "blank",
        "header_sha256": None,
        "header_bytes": None,
        "luks_uuid": None,
    }
    assert by_name[NAME_B]["state"] == "luks2"
    assert by_name[NAME_B]["header_sha256"] == "cc" * 32
    assert ("release", NAME_A) in log and ("release", NAME_B) in log


@pytest.mark.asyncio
async def test_more_candidates_than_the_max_is_too_many_before_any_header():
    """``volume_data_too_many`` before any header is parsed; owner-os (by its device number) is no
    candidate."""
    log = []
    disks = StandInDisks(
        StandIn(NAME_A, number=8, log=log), StandIn(NAME_B, number=9, log=log)
    )
    with pytest.raises(Refusal) as caught:
        await dv.discover(disks, max_volumes=1, owner_device=1)
    assert caught.value.code == "volume_data_too_many"
    assert caught.value.code in protocol.HTTP_ONLY_CODES
    assert not any(step == "inspect" for step, _name in log)
    assert {name for step, name in log if step == "release"} == {NAME_A, NAME_B}
    with pytest.raises(Refusal):
        await dv.discover(
            StandInDisks(StandIn(NAME_A, number=8)), max_volumes=0, owner_device=1
        )
    # a link that names owner-os's device is not counted and not listed
    log.clear()
    disks = StandInDisks(
        StandIn(NAME_A, number=1, log=log), StandIn(NAME_B, number=9, log=log)
    )
    answer = await dv.discover(disks, max_volumes=1, owner_device=1)
    assert [entry["device_name"] for entry in answer] == [NAME_B]
    assert ("inspect", NAME_A) not in log


def _keys_entry(volume_id, mode="first_use", header=None):
    return protocol.VolumeKey(
        volume_id=volume_id,
        device_name=protocol.data_device_name(volume_id),
        mode=mode,
        expected_header_sha256=header,
        generation_floor=0,
        mount_path="/data",
        accept_counters=False,
        volume_key=bytearray(32),
    )


@pytest.mark.parametrize(
    "numbers, code",
    [
        ((1,), "volume_data_absent"),  # owner-os's own device
        ((8, 8), "volume_data_absent"),  # two entries, one device
        ((8, 9), None),
    ],
)
@pytest.mark.asyncio
async def test_the_data_volume_check_pins_distinct_whole_disks(numbers, code):
    log = []
    names = sorted([(VOLUME_A, NAME_A), (VOLUME_B, NAME_B)])[: len(numbers)]
    disks = StandInDisks(
        *(
            StandIn(name, number=number, log=log)
            for (_id, name), number in zip(names, numbers)
        )
    )
    entries = [_keys_entry(volume_id) for volume_id, _name in names]
    phases = []
    if code is None:
        slots = await dv.check_volumes(
            entries, disks, owner_device=1, set_phase=phases.append
        )
        assert [slot.mode for slot in slots] == ["first_use"] * len(numbers)
        assert phases == [f"checking data volume {i} of 2" for i in (1, 2)]
        return
    with pytest.raises(Refusal) as caught:
        await dv.check_volumes(entries, disks, owner_device=1, set_phase=phases.append)
    assert caught.value.code == code
    # nothing stays pinned, and the colliding disk's header was never read
    assert {name for step, name in log if step == "release"} == {
        name for step, name in log if step == "acquire"
    }
    assert log[-1][0] == "release"


@pytest.mark.asyncio
async def test_the_data_volume_check_answers_absent_for_a_disk_that_is_not_attached():
    with pytest.raises(Refusal) as caught:
        await dv.check_volumes(
            [_keys_entry(VOLUME_A)],
            StandInDisks(),
            owner_device=1,
            set_phase=lambda phase: None,
        )
    assert caught.value.code == "volume_data_absent"


# --- the mount and the rescue mount ---------------------------------------------------------------


def a_slot(path="/data", volume_id=VOLUME_A, mountable=True):
    calls = []
    volume = SimpleNamespace(
        root_path=f"/dev/mapper/{protocol.data_device_name(volume_id)}-data",
        check_fs_mapping=lambda: calls.append("check_fs_mapping"),
    )
    entry = _keys_entry(volume_id)
    entry.mount_path = path
    slot = dv.Slot(entry, volume, 1, 1)
    slot.status, slot.mountable = "open", mountable
    return slot, calls


@pytest.mark.asyncio
async def test_a_ready_volume_is_mounted_rw_relatime_inside_the_prepared_root(
    tmp_path, runner
):
    root = tmp_path / "nextroot"
    root.mkdir()
    slot, calls = a_slot("/srv/app/state")
    await dv.mount(slot, root, runner)
    assert (slot.status, slot.mount_error) == ("mounted", None)
    assert (root / "srv/app/state").is_dir()
    assert oct((root / "srv").stat().st_mode & 0o777) == "0o755"
    argv, _stdin = runner.calls[-1]
    assert argv[:6] == [
        "mount",
        "-t",
        "ext4",
        "-o",
        "rw,relatime",
        f"/dev/mapper/{NAME_A}-data",
    ]
    assert argv[6].startswith("/proc/self/fd/")
    assert calls == ["check_fs_mapping"]


@pytest.mark.parametrize("kind", ["file", "symlink", "dangling"])
@pytest.mark.asyncio
async def test_a_path_through_a_file_or_a_symlink_is_not_a_directory(
    tmp_path, runner, kind
):
    root = tmp_path / "nextroot"
    (root / "srv").mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    if kind == "file":
        (root / "srv/app").write_text("x")
    elif kind == "symlink":
        (root / "srv/app").symlink_to(outside)
    else:
        (root / "srv/app").symlink_to(tmp_path / "nowhere")
    slot, calls = a_slot("/srv/app/state")
    await dv.mount(slot, root, runner)
    assert (slot.status, slot.mount_error) == ("open", "path_not_directory")
    assert runner.calls == [] and calls == []
    assert list(outside.iterdir()) == []


@pytest.mark.asyncio
async def test_a_failed_mount_or_mapping_check_is_mount_failed(tmp_path, runner):
    root = tmp_path / "nextroot"
    root.mkdir()
    runner.fail.add("mount -t ext4")
    slot, _calls = a_slot()
    await dv.mount(slot, root, runner)
    assert (slot.status, slot.mount_error) == ("open", "mount_failed")

    def mismatch():
        raise vol.MappingMismatch("not the kernel's")

    runner.fail.clear()
    runner.calls.clear()
    slot, _calls = a_slot()
    slot.volume.check_fs_mapping = mismatch
    await dv.mount(slot, root, runner)
    assert (slot.status, slot.mount_error) == ("open", "mount_failed")
    assert not any(argv[0] == "mount" for argv, _ in runner.calls)


@pytest.mark.asyncio
async def test_a_rescue_mounts_clean_volumes_at_mnt_volumes_only(tmp_path, runner):
    clean, calls = a_slot("/data", VOLUME_A, mountable=True)
    dirty, _ = a_slot("/srv", VOLUME_B, mountable=False)
    mounted = await dv.mount_rescue([clean, dirty], runner, root=tmp_path / "volumes")
    assert mounted == [VOLUME_A]
    assert runner.calls[-1][0] == [
        "mount",
        "-t",
        "ext4",
        "-o",
        "rw",
        f"/dev/mapper/{NAME_A}-data",
        str(tmp_path / "volumes" / VOLUME_A),
    ]
    assert calls == ["check_fs_mapping"]
    assert not (tmp_path / "volumes" / VOLUME_B).exists()
    runner.fail.add("mount -t ext4")
    assert await dv.mount_rescue([clean], runner, root=tmp_path / "volumes") == []


@pytest.mark.asyncio
async def test_close_all_removes_every_mapping_and_releases_every_pin():
    log = []

    class Mapped:
        def __init__(self, fail):
            self.fail = fail

        async def close(self):
            log.append("close")
            if self.fail:
                raise vol.CommandFailed("dmsetup", 1)

        def release(self):
            log.append("release")

    slots = [
        dv.Slot(_keys_entry(VOLUME_A), Mapped(True), 1, 2),
        dv.Slot(_keys_entry(VOLUME_B), Mapped(False), 2, 2),
    ]
    await dv.close_all(slots)
    assert log == ["close", "release", "close", "release"]
