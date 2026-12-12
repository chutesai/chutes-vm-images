"""data-volumes/v1 through the stage-0 state machine and its routes.

Every test drives the real ``Stage0`` over HTTP with the OS volume and the data disks as fakes, and checks
that the OS is handed over whatever a data volume does.
"""

import errno
import uuid
from pathlib import Path

import pytest
from chutes_owner_vm_stage0 import data_volume as dv
from chutes_owner_vm_stage0 import network, protocol
from chutes_owner_vm_stage0 import record as rec
from chutes_owner_vm_stage0 import service
from chutes_owner_vm_stage0 import volume as vol
from chutes_owner_vm_stage0.protocol import Refusal

from .conftest import RELEASE, FakeCopy, FakeVolume, a_record
from .test_ovm_service import Harness, refused

VOLUME_A = str(uuid.uuid5(uuid.NAMESPACE_URL, "chutes-test-volume-a"))
VOLUME_B = str(uuid.uuid5(uuid.NAMESPACE_URL, "chutes-test-volume-b"))
NAME_A = protocol.data_device_name(VOLUME_A)
NAME_B = protocol.data_device_name(VOLUME_B)
KEY_A = bytes([0xA1]) * 32
HEADER = "cc" * 32
FRESH = "dd" * 32
LUKS_UUID = "5a5a5a5a-1111-4222-8333-444455556666"
GIB = 1024**3


# --- the data disk as stage 0 sees it ----------------------------------------------------------------


class FakeDataVolume:
    """A data disk: its state (blank/luks2/other), the key it was formatted with, its record, whether an
    ext4 superblock is readable, ext4 counters and fsck answers. Every step is recorded; ``fail`` maps a
    step to the exception it raises (fault injection)."""

    def __init__(
        self,
        name=NAME_A,
        *,
        state="blank",
        key=KEY_A,
        record=None,
        header=HEADER,
        number=259 << 20 | 3,
        superblock=None,
        timeline=None,
    ):
        self.device_name = name
        self.root_path = f"/dev/mapper/{name}-data"
        self.state, self.key, self.record, self.header = state, key, record, header
        self.number = number
        self.superblock = (record is not None) if superblock is None else superblock
        self.counters_value = rec.Counters(100, 7)
        self.counters_after = rec.Counters(120, 8)
        self.fsck_codes = {"-p": 0, "-n": 0}
        self.fail = {}
        self.missing = False
        self.ops = []
        self.timeline = timeline
        self.inspections = 0
        self.header_after_volume_check = None
        self.opened = self.mapped = False
        self.keys_seen = []
        self.fresh = []  # per inspection: was the page cache dropped first
        self.copies = []  # every header copy handed out (each must be closed)

    def _step(self, name, label=None):
        self.ops.append(label or name)
        if self.timeline is not None:
            self.timeline.append(("data", label or name))
        if name in self.fail:
            raise self.fail[name]

    async def acquire(self):
        self._step("acquire")
        if self.missing:
            raise dv.DeviceMissing(self.device_name)

    def device_number(self):
        return self.number

    def size(self):
        return 10 * GIB

    def release(self):
        self.ops.append("release")

    async def inspect(self, *, fresh=False):
        self.inspections += 1
        self.fresh.append(fresh)
        self._step(f"inspect#{self.inspections}", "inspect")
        if self.state == "blank":
            return vol.VolumeView("blank")
        if self.state == "luks2":
            header = self.header
            if self.inspections > 1 and self.header_after_volume_check is not None:
                header = self.header_after_volume_check
            self.copies.append(FakeCopy(header, LUKS_UUID))
            return vol.VolumeView("luks2", self.copies[-1])
        return vol.VolumeView("other")

    async def format(self, key):
        self._step("format")
        self.key, self.state, self.record = bytes(key), "luks2", None
        self.header, self.superblock = FRESH, False
        self.header_after_volume_check = None

    async def open(self, copy, key):
        self._step("open")
        self.keys_seen.append(bytes(key))
        if bytes(key) != self.key:
            raise Refusal("key_rejected")
        self.opened = True

    async def map_root(self):
        self._step("map_root")
        self.mapped = True

    async def close(self):
        self._step("close")
        self.opened = self.mapped = False

    def read_record(self):
        self._step("read_record")
        if isinstance(self.record, Exception):
            raise self.record
        return self.record

    def write_record(self, record):
        self._step("write_record", f"write_record:{record.generation}")
        self.record = record

    def check_fs_mapping(self):
        self._step("check_fs_mapping")

    async def make_filesystem(self):
        self._step("mkfs")
        self.superblock = True
        self.counters_value = rec.Counters(1, 1)

    async def counters(self):
        self._step("counters")
        if not self.superblock:
            raise rec.RecordInvalid("no ext4 superblock")
        if any(op.startswith("fsck") for op in self.ops):
            return self.counters_after
        return self.counters_value

    async def fsck(self, *flags):
        key = " ".join(flags)
        self._step(f"fsck {key}")
        return self.fsck_codes.get(key, 0)


class FakeDataDisks:
    def __init__(self, *volumes):
        self.volumes = {volume.device_name: volume for volume in volumes}

    async def candidates(self):
        return [
            (name, Path(f"/dev/nvme0n{index}"))
            for index, name in enumerate(self.volumes, start=3)
        ]

    def volume(self, name, device=None):
        if name not in self.volumes:
            missing = FakeDataVolume(name)
            missing.missing = True
            return missing
        return self.volumes[name]


def a_volume_record(generation=3, volume_id=VOLUME_A, counters=(100, 7)):
    return rec.VolumeRecord(
        volume_id=volume_id,
        generation=generation,
        stage0_release=RELEASE,
        written_at=1,
        counters=rec.Counters(*counters),
    )


def entry(
    *, mode="first_use", key=KEY_A, header=None, floor=None, path="/data", accept=False
):
    if mode in ("open", "recover") and header is None:
        header = HEADER
    if floor is None:
        floor = 1 if mode == "open" else 0
    return {
        "volume_id": VOLUME_A,
        "device_name": NAME_A,
        "mode": mode,
        "expected_header_sha256": header,
        "volume_key": protocol.b64(key),
        "generation_floor": floor,
        "mount_path": path,
        "accept_counters": accept,
    }


@pytest.fixture
def make(tmp_path, owner, issuer, runner):
    """A GCP stage 0 (data_volumes.max 1) over ``volume`` (the OS disk) and ``data`` (the data disks)."""
    counter = [0]

    def build(*data, volume=None, max_volumes=1, mode="unlock"):
        if volume is None:
            volume = (
                FakeVolume("blank")
                if mode == "first_claim"
                else FakeVolume("luks2", key=owner.volume_key, record_=a_record(3))
            )
        counter[0] += 1
        root = tmp_path / f"boot-{counter[0]}"
        root.mkdir()
        h = Harness(root, owner, issuer, runner, volume=volume, gcp=True)
        h.stage0.data_disks = FakeDataDisks(*data)
        h.stage0.data_volumes_max = max_volumes
        h.rescue_mounts = []

        async def rescue_mounts(slots, run):
            h.rescue_mounts.append(
                [(slot.entry.volume_id, slot.mountable) for slot in slots]
            )
            return []

        h.stage0.hooks.rescue_mount_volumes = rescue_mounts
        return h

    return build


async def session(h, volumes=(), *, mode="unlock", rescue=False, v2=True):
    """Claim, send the keys (v2 with ``volumes`` unless v1), wait for the keys steps; returns the keys response."""
    header = None if mode == "first_claim" else "aa" * 32
    claim_message, response = await h.claim(mode=mode, header=header, rescue=rescue)
    assert response.status_code == 200, response.text
    kwargs = {"source": None, "floor": 3} if mode != "first_claim" else {}
    if v2:
        kwargs.update(schema=protocol.KEYS_V2_SCHEMA, volumes=list(volumes))
    return await h.keys(claim_message, **kwargs)


async def result(h):
    response = await h.get("/owner-vm/v1/result")
    assert response.status_code == 200, response.text
    return response.json()


async def volume_result(h):
    (entry_,) = (await result(h))["volumes"]
    assert set(entry_) == protocol.VOLUME_RESULT_KEYS
    return entry_


async def handed_over(h):
    """The OS reached ready_for_commit and its commit hands over (the data volume never blocks it)."""
    assert (await h.status())["stage"] == "ready_for_commit"
    response = await h.commit()
    assert response.json() == {"stage": "handing_over"}
    assert h.log[-1] == "finish"


def mounts(runner):
    return [
        argv for argv, _stdin in runner.calls if argv[:3] == ["mount", "-t", "ext4"]
    ]


# --- v1, v2 and the result ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_v1_keys_on_this_release_leave_an_attached_data_disk_unopened(make):
    data = FakeDataVolume(state="luks2", record=a_volume_record())
    h = make(data)
    await session(h, v2=False)
    document = await result(h)
    assert document["schema"] == protocol.RESULT_SCHEMA
    assert set(document) == protocol.RESULT_KEYS
    assert data.ops == []  # never resolved, read or opened
    await handed_over(h)


@pytest.mark.asyncio
async def test_v2_keys_without_volumes_answer_the_v2_result(make):
    data = FakeDataVolume()
    h = make(data)
    await session(h, [])
    document = await result(h)
    assert document["schema"] == protocol.RESULT_V2_SCHEMA
    assert set(document) == protocol.RESULT_KEYS | {"volumes"}
    assert document["volumes"] == []
    assert data.ops == []
    await handed_over(h)


@pytest.mark.asyncio
async def test_more_entries_than_the_max_is_refused_unread(make):
    data = FakeDataVolume()
    h = make(data, max_volumes=0)
    refused(await session(h, [entry()]), "claim_key_mismatch")
    assert data.ops == []
    assert (await h.status())[
        "stage"
    ] == "claimed"  # the session may still send its own keys


# --- first use ------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_first_use_formats_makes_the_filesystem_then_writes_record_one(
    make, runner, monkeypatch
):
    timeline = []
    data = FakeDataVolume(timeline=timeline)
    h = make(data)
    for name in ("open", "fsck"):
        method = getattr(h.volume, name)

        async def traced(*args, _method=method, _name=name, **kwargs):
            timeline.append(("os", _name))
            return await _method(*args, **kwargs)

        monkeypatch.setattr(h.volume, name, traced)
    phases = []
    h.stage0._set_phase = phases.append
    await session(h, [entry()])
    assert data.ops == [
        "acquire",
        "inspect",  # Blank
        "inspect",  # still blank, right before the format
        "format",
        "inspect",
        "open",
        "map_root",
        "read_record",
        "mkfs",
        "counters",
        "write_record:1",
        "fsck -p",
        "check_fs_mapping",
    ]
    # the data-volume check before the OS volume is opened; the data-volume open after the OS
    # volume's own steps
    assert timeline.index(("data", "inspect")) < timeline.index(("os", "open"))
    assert timeline.index(("data", "format")) > timeline.index(("os", "fsck"))
    assert data.record == rec.VolumeRecord(
        VOLUME_A, 1, RELEASE, data.record.written_at, rec.Counters(1, 1)
    )
    assert data.keys_seen == [KEY_A]
    # the read, the re-check (page cache dropped first), the fresh header after the format
    assert data.fresh == [False, True, False]
    assert all(copy.closed for copy in data.copies)
    (argv,) = mounts(runner)
    assert argv[:6] == [
        "mount",
        "-t",
        "ext4",
        "-o",
        "rw,relatime",
        f"/dev/mapper/{NAME_A}-data",
    ]
    assert (h.nextroot / "data").is_dir()
    assert await volume_result(h) == {
        "volume_id": VOLUME_A,
        "device_name": NAME_A,
        "mode": "first_use",
        "status": "mounted",
        "refusal": None,
        "luks_uuid": LUKS_UUID,
        "header_sha256": FRESH,
        "header_bytes": 16 * 1024 * 1024,
        "generation_read": 0,
        "generation_written": 1,
        "generation_record": None,
        "fs_check": "clean",
        "fs_counters_ok": True,
        "mount_path": "/data",
        "mount_error": None,
    }
    assert "checking data volume 1 of 1" in phases
    assert (
        "formatting data volume 1 of 1 (integrity tags over the whole disk)" in phases
    )
    assert "checking the data volume's filesystem" in phases
    await handed_over(h)


@pytest.mark.asyncio
async def test_first_use_with_a_first_claim_of_the_os(make):
    data = FakeDataVolume()
    h = make(data, mode="first_claim")
    await session(h, [entry()], mode="first_claim")
    entry_ = await volume_result(h)
    assert (entry_["status"], entry_["generation_written"]) == ("mounted", 1)
    assert "integrate" in h.log
    await handed_over(h)


@pytest.mark.parametrize(
    "found, code",
    [
        (a_volume_record(1), "volume_data_initialised"),
        (rec.RecordInvalid("garbage"), "volume_data_foreign"),
    ],
)
@pytest.mark.asyncio
async def test_a_record_after_the_format_closes_the_volume_without_mkfs(
    make, monkeypatch, found, code
):
    data = FakeDataVolume()
    real_format = data.format

    async def leave_a_record(key):
        await real_format(key)
        data.record = found

    monkeypatch.setattr(data, "format", leave_a_record)
    h = make(data)
    await session(h, [entry()])
    entry_ = await volume_result(h)
    assert (entry_["status"], entry_["refusal"]) == ("closed", code)
    assert "mkfs" not in data.ops
    assert not any(op.startswith("write_record") for op in data.ops)
    assert data.ops[-2:] == ["close", "release"]
    await handed_over(h)


@pytest.mark.parametrize("appeared", ["luks2", "other"])
@pytest.mark.parametrize("mode", ["first_use", "resume_first_use"])
@pytest.mark.asyncio
async def test_a_header_that_appears_after_the_data_volume_check_is_never_formatted(
    make, runner, monkeypatch, appeared, mode
):
    """The data-volume check read the disk blank, then something wrote to it while the OS volume's open,
    record and populate steps ran; the re-check right before the format closes the volume
    (volume_data_initialised), formats nothing, and the OS is still handed over. A resume_first_use the
    data-volume check saw blank is a first use alike.
    """
    data = FakeDataVolume(state="blank")
    h = make(data)
    real_open = h.volume.open

    async def open_and_write_the_data_disk(*args, **kwargs):
        data.state = appeared  # a header (or anything else) appears on the pinned disk
        return await real_open(*args, **kwargs)

    monkeypatch.setattr(h.volume, "open", open_and_write_the_data_disk)
    await session(h, [entry(mode=mode)])
    assert data.ops == ["acquire", "inspect", "inspect", "close", "release"]
    assert data.fresh == [
        False,
        True,
    ]  # the re-check read the disk, not the cached pages
    # the re-check's view is closed: a luks2 header copy (a memfd in stage 0) never leaks
    assert len(data.copies) == (1 if appeared == "luks2" else 0)
    assert all(copy.closed for copy in data.copies)
    assert data.keys_seen == []  # the volume key was never used
    entry_ = await volume_result(h)
    assert (entry_["status"], entry_["refusal"]) == (
        "closed",
        "volume_data_initialised",
    )
    assert (entry_["generation_read"], entry_["generation_written"]) == (None, None)
    assert mounts(runner) == []
    await handed_over(h)


@pytest.mark.asyncio
async def test_resume_over_a_zero_record_formats_without_the_blank_recheck(make):
    """The resume_first_use path over a zero record region is luks2 (its own key opened it): it closes
    and formats with no blank re-check (the disk is not blank, and must not be refused for it).
    """
    data = FakeDataVolume(state="luks2", record=None)
    h = make(data)
    await session(h, [entry(mode="resume_first_use")])
    close = data.ops.index("close")
    assert data.ops[close : close + 2] == ["close", "format"]
    assert True not in data.fresh  # no blank re-check on the luks2 path
    assert (await volume_result(h))["status"] == "mounted"


@pytest.mark.parametrize(
    "code, check",
    [(1, "repaired"), (2, "repaired"), (4, "needs_repair"), (8, "needs_repair")],
)
@pytest.mark.asyncio
async def test_first_use_fsck_answers(make, code, check):
    data = FakeDataVolume()
    data.fsck_codes["-p"] = code
    h = make(data)
    await session(h, [entry()])
    entry_ = await volume_result(h)
    assert entry_["fs_check"] == check
    assert entry_["status"] == ("mounted" if check == "repaired" else "open")
    assert entry_["generation_written"] == 1  # record 1 was written after mkfs
    await handed_over(h)


# --- the data-volume check: refusals before any key ----------------------------------------------


@pytest.mark.parametrize(
    "state, mode, header, code",
    [
        ("luks2", "first_use", None, "volume_data_initialised"),
        ("other", "first_use", None, "volume_data_initialised"),
        ("other", "resume_first_use", None, "volume_data_luks_policy"),
        ("blank", "open", None, "volume_data_blank"),
        ("blank", "recover", None, "volume_data_blank"),
        ("other", "open", None, "volume_data_luks_policy"),
        ("other", "recover", None, "volume_data_luks_policy"),
        ("luks2", "open", "ee" * 32, "volume_data_header_mismatch"),
        ("luks2", "recover", "ee" * 32, "volume_data_header_mismatch"),
    ],
)
@pytest.mark.asyncio
async def test_the_data_volume_check_refuses_the_session_before_any_key(
    make, monkeypatch, caplog, state, mode, header, code
):
    data = FakeDataVolume(state=state, record=a_volume_record())
    h = make(data)
    keys_seen = []
    real = protocol.parse_keys

    def keep(*args, **kwargs):
        keys_seen.append(real(*args, **kwargs))
        return keys_seen[-1]

    monkeypatch.setattr(service.protocol, "parse_keys", keep)
    await session(h, [entry(mode=mode, header=header)])
    status = await h.status()
    assert (status["stage"], status["refusal"]) == ("refused", code)
    assert code in protocol.REFUSAL_CODES and h.stage0.latest_refusal() == code
    # a refusal, not the catch-all for an unexpected error
    assert not [r for r in caplog.records if "unlock failed" in r.getMessage()]
    # no key used: the OS volume only inspected at volume-check, the data disk only at the data-volume check
    assert h.volume.ops == ["inspect", "close"]  # volume-check, then _abandon
    assert data.ops == ["acquire", "inspect", "release"]
    refused(await h.get("/owner-vm/v1/result"), "result_not_ready")
    (keys,) = keys_seen
    assert bytes(keys.volume_key) == bytes(32)
    assert bytes(keys.volumes[0].volume_key) == bytes(32)


@pytest.mark.asyncio
async def test_the_data_volume_check_refuses_a_disk_that_is_absent_or_owner_os_itself(make):
    h = make()  # no data disk attached
    await session(h, [entry()])
    assert (await h.status())["refusal"] == "volume_data_absent"
    assert h.volume.ops == ["inspect", "close"]  # volume-check, then _abandon
    data = FakeDataVolume()
    h = make(data)
    data.number = h.volume.rdev  # a link that names owner-os's device
    await session(h, [entry()])
    assert (await h.status())["refusal"] == "volume_data_absent"
    assert data.ops == ["acquire", "release"]
    assert h.volume.ops == ["inspect", "close"]  # volume-check, then _abandon


@pytest.mark.asyncio
async def test_an_unexpected_error_in_the_data_volume_check_refuses_the_session(make):
    data = FakeDataVolume()
    data.fail["inspect#1"] = OSError(errno.EIO, "I/O error")
    h = make(data)
    await session(h, [entry()])
    assert (await h.status())["refusal"] == "volume_data_luks_policy"
    assert h.volume.ops == ["inspect", "close"]  # volume-check, then _abandon


@pytest.mark.asyncio
async def test_every_key_is_zeroed_after_the_session(make, monkeypatch):
    keys_seen = []
    real = protocol.parse_keys

    def keep(*args, **kwargs):
        keys_seen.append(real(*args, **kwargs))
        return keys_seen[-1]

    monkeypatch.setattr(service.protocol, "parse_keys", keep)
    data = FakeDataVolume()
    h = make(data)
    await session(h, [entry()])
    (keys,) = keys_seen
    assert data.keys_seen == [KEY_A]
    assert bytes(keys.volumes[0].volume_key) == bytes(32)
    assert bytes(keys.volume_key) == bytes(32)


# --- never a format once a record exists --------------------------------------------------------


RECORDS = {
    "this-g1": (a_volume_record(1), True),
    "this-g5": (a_volume_record(5), True),
    "this-g1-no-ext4": (a_volume_record(1), False),
    "another-volume": (a_volume_record(4, volume_id=VOLUME_B), True),
    "invalid": (rec.RecordInvalid("not a volume record"), True),
}


@pytest.mark.parametrize("record_kind", sorted(RECORDS))
@pytest.mark.parametrize("mode", ["resume_first_use", "open", "recover"])
@pytest.mark.asyncio
async def test_no_format_and_no_mkfs_once_a_record_exists(make, mode, record_kind):
    record, superblock = RECORDS[record_kind]
    data = FakeDataVolume(state="luks2", record=record, superblock=superblock)
    h = make(data)
    await session(h, [entry(mode=mode)])
    entry_ = await volume_result(h)
    assert "format" not in data.ops and "mkfs" not in data.ops
    if record_kind in ("another-volume", "invalid"):
        assert (entry_["status"], entry_["refusal"]) == (
            "closed",
            "volume_data_foreign",
        )
        assert entry_["generation_read"] is None
        assert entry_["generation_written"] is None
    elif not superblock:
        assert (entry_["status"], entry_["fs_check"]) == ("open", "needs_repair")
        assert entry_["generation_written"] == record.generation + 1
        assert not any(op.startswith("fsck") for op in data.ops)
    else:
        assert entry_["status"] == "mounted"
        assert (entry_["generation_read"], entry_["generation_written"]) == (
            record.generation,
            record.generation + 1,
        )
    if mode == "recover" and record_kind.startswith("this"):
        assert entry_["generation_record"] == record.document()
    else:
        assert entry_["generation_record"] is None
    await handed_over(h)


@pytest.mark.asyncio
async def test_resume_first_use_over_a_zero_record_formats_again(make):
    """No record means no filesystem and so no data: the interrupted first use is redone."""
    data = FakeDataVolume(state="luks2", record=None)
    h = make(data)
    await session(h, [entry(mode="resume_first_use")])
    assert data.ops == [
        "acquire",
        "inspect",
        "inspect",
        "open",
        "map_root",
        "read_record",
        "close",
        "format",
        "inspect",
        "open",
        "map_root",
        "read_record",
        "mkfs",
        "counters",
        "write_record:1",
        "fsck -p",
        "check_fs_mapping",
    ]
    entry_ = await volume_result(h)
    assert (entry_["status"], entry_["mode"]) == ("mounted", "resume_first_use")
    assert (entry_["generation_read"], entry_["generation_written"]) == (0, 1)
    assert entry_["header_sha256"] == FRESH
    await handed_over(h)


@pytest.mark.asyncio
async def test_resume_first_use_on_a_blank_disk_is_a_first_use(make):
    data = FakeDataVolume(state="blank")
    h = make(data)
    await session(h, [entry(mode="resume_first_use")])
    assert data.ops[:4] == ["acquire", "inspect", "inspect", "format"]
    assert (await volume_result(h))["generation_written"] == 1


@pytest.mark.asyncio
async def test_resume_first_use_with_another_key_formats_nothing(make):
    data = FakeDataVolume(state="luks2", record=None, key=bytes(32))
    h = make(data)
    await session(h, [entry(mode="resume_first_use")])
    entry_ = await volume_result(h)
    assert (entry_["status"], entry_["refusal"]) == (
        "closed",
        "volume_data_key_rejected",
    )
    assert "format" not in data.ops
    await handed_over(h)


@pytest.mark.parametrize("mode", ["recover", "open"])
@pytest.mark.asyncio
async def test_a_zero_record_region_is_unused_for_recover_and_foreign_for_open(
    make, mode
):
    """Recover after an interrupted first use answers volume_data_unused, never a format."""
    data = FakeDataVolume(state="luks2", record=None)
    h = make(data)
    await session(h, [entry(mode=mode)])
    entry_ = await volume_result(h)
    assert "format" not in data.ops and "mkfs" not in data.ops
    if mode == "recover":
        assert (entry_["status"], entry_["refusal"]) == ("closed", "volume_data_unused")
        assert (entry_["generation_read"], entry_["generation_written"]) == (0, 0)
    else:
        assert (entry_["status"], entry_["refusal"]) == (
            "closed",
            "volume_data_foreign",
        )
    assert entry_["fs_check"] is None
    assert data.ops[-2:] == ["close", "release"] and not data.opened
    await handed_over(h)


# --- record, floor, superblock, counters, fsck ----------------------------------------------------


@pytest.mark.asyncio
async def test_open_checks_in_order_then_writes_g_plus_one_and_mounts(make, runner):
    data = FakeDataVolume(state="luks2", record=a_volume_record(3))
    h = make(data)
    await session(h, [entry(mode="open", floor=3)])
    assert data.ops == [
        "acquire",
        "inspect",
        "inspect",  # the pinned header, read again
        "open",
        "map_root",
        "read_record",  # record, then floor
        "counters",  # superblock readable, counters >= the record's
        "fsck -p",
        "counters",
        "write_record:4",
        "check_fs_mapping",
    ]
    assert data.record.counters == rec.Counters(120, 8)  # the counters after e2fsck -p
    entry_ = await volume_result(h)
    assert (entry_["status"], entry_["fs_check"], entry_["fs_counters_ok"]) == (
        "mounted",
        "clean",
        True,
    )
    assert (entry_["header_sha256"], entry_["generation_read"]) == (HEADER, 3)
    assert len(mounts(runner)) == 1
    await handed_over(h)


@pytest.mark.asyncio
async def test_a_record_below_the_floor_is_stale_and_nothing_follows(make):
    data = FakeDataVolume(state="luks2", record=a_volume_record(2))
    h = make(data)
    await session(h, [entry(mode="open", floor=3)])
    entry_ = await volume_result(h)
    assert (entry_["status"], entry_["refusal"]) == (
        "closed",
        "volume_data_generation_stale",
    )
    assert (entry_["generation_read"], entry_["generation_written"]) == (2, 2)
    assert "counters" not in data.ops
    assert not any(op.startswith("write") for op in data.ops)
    await handed_over(h)


@pytest.mark.asyncio
async def test_an_unreadable_superblock_is_needs_repair_with_the_records_counters(
    make, runner
):
    data = FakeDataVolume(
        state="luks2", record=a_volume_record(3, counters=(50, 5)), superblock=False
    )
    h = make(data)
    await session(h, [entry(mode="open")])
    entry_ = await volume_result(h)
    assert (entry_["status"], entry_["fs_check"], entry_["fs_counters_ok"]) == (
        "open",
        "needs_repair",
        False,
    )
    assert entry_["generation_written"] == 4
    assert data.record.counters == rec.Counters(50, 5)
    assert not any(op.startswith("fsck") for op in data.ops)
    assert mounts(runner) == []
    await handed_over(h)


@pytest.mark.parametrize("accept", [False, True])
@pytest.mark.asyncio
async def test_a_counter_regression_stays_open_unless_accepted(make, runner, accept):
    data = FakeDataVolume(state="luks2", record=a_volume_record(3, counters=(500, 70)))
    h = make(data)
    await session(h, [entry(mode="open", accept=accept)])
    entry_ = await volume_result(h)
    assert entry_["fs_counters_ok"] is False
    if accept:
        # re-baselined: fsck, G+1 with the current counters, mounted
        assert (entry_["status"], entry_["fs_check"], entry_["generation_written"]) == (
            "mounted",
            "clean",
            4,
        )
        assert data.record.counters == rec.Counters(120, 8)
    else:
        assert (entry_["status"], entry_["fs_check"], entry_["generation_written"]) == (
            "open",
            None,
            3,
        )
        assert data.record == a_volume_record(3, counters=(500, 70))  # unchanged
        assert not any(op.startswith("fsck") for op in data.ops)
        assert mounts(runner) == []
    await handed_over(h)


@pytest.mark.parametrize(
    "code, check",
    [(1, "repaired"), (2, "repaired"), (3, "needs_repair"), (4, "needs_repair")],
)
@pytest.mark.asyncio
async def test_e2fsck_answers_after_the_counters(make, code, check):
    data = FakeDataVolume(state="luks2", record=a_volume_record(3))
    data.fsck_codes["-p"] = code
    h = make(data)
    await session(h, [entry(mode="open")])
    entry_ = await volume_result(h)
    assert entry_["fs_check"] == check and entry_["generation_written"] == 4
    assert entry_["status"] == ("mounted" if check == "repaired" else "open")
    await handed_over(h)


@pytest.mark.asyncio
async def test_a_wrong_key_or_a_policy_table_closes_the_volume(make):
    data = FakeDataVolume(state="luks2", record=a_volume_record(3), key=bytes(32))
    h = make(data)
    await session(h, [entry(mode="open")])
    entry_ = await volume_result(h)
    assert (entry_["status"], entry_["refusal"]) == (
        "closed",
        "volume_data_key_rejected",
    )
    assert entry_["generation_read"] is None
    await handed_over(h)
    data = FakeDataVolume(state="luks2", record=a_volume_record(3))
    data.fail["open"] = Refusal("luks_policy")
    h = make(data)
    await session(h, [entry(mode="open")])
    assert (await volume_result(h))["refusal"] == "volume_data_luks_policy"
    await handed_over(h)


@pytest.mark.asyncio
async def test_a_header_changed_after_the_data_volume_check_is_never_opened(make):
    data = FakeDataVolume(state="luks2", record=a_volume_record(3))
    data.header_after_volume_check = "ee" * 32
    h = make(data)
    await session(h, [entry(mode="open")])
    entry_ = await volume_result(h)
    assert (entry_["status"], entry_["refusal"]) == (
        "closed",
        "volume_data_luks_policy",
    )
    assert "open" not in data.ops
    await handed_over(h)


# --- a fault at every step closes only that volume -----------------------------------------------


STEPS = {
    "first_use": [
        "inspect#2",  # the blank re-check right before the format
        "format",
        "inspect#3",
        "open",
        "map_root",
        "read_record",
        "mkfs",
        "counters",
        "write_record",
        "fsck -p",
    ],
    "resume_first_use": [
        "inspect#2",
        "open",
        "map_root",
        "read_record",
        "fsck -p",
        "write_record",
    ],
    "open": ["inspect#2", "open", "map_root", "read_record", "fsck -p", "write_record"],
    "recover": [
        "inspect#2",
        "open",
        "map_root",
        "read_record",
        "fsck -p",
        "write_record",
    ],
}
FAULTS = [
    (mode, step, fault)
    for mode, steps in STEPS.items()
    for step in steps
    for fault in ("tool", "io")
] + [
    # an I/O error reading the superblock is the needs_repair; a tool failure there is unexpected
    (mode, "counters", "tool")
    for mode in ("resume_first_use", "open", "recover")
]


@pytest.mark.parametrize("mode, step, fault", FAULTS)
@pytest.mark.asyncio
async def test_a_fault_at_any_step_closes_only_that_volume(
    make, runner, mode, step, fault
):
    if mode == "first_use":
        data = FakeDataVolume(state="blank")
    else:
        data = FakeDataVolume(state="luks2", record=a_volume_record(3))
    data.fail[step] = (
        vol.CommandFailed("cryptsetup", 5)
        if fault == "tool"
        else OSError(errno.EIO, "I/O error")
    )
    h = make(data)
    await session(h, [entry(mode=mode)])
    entry_ = await volume_result(h)
    assert (entry_["status"], entry_["refusal"]) == ("closed", "volume_data_io_error")
    assert entry_["fs_check"] is None and entry_["mount_error"] is None
    assert data.ops[-2:] == ["close", "release"]
    assert mounts(runner) == []
    if step == "write_record":
        # the record did not advance: written is what was read
        assert entry_["generation_written"] == entry_["generation_read"]
    await handed_over(h)


@pytest.mark.asyncio
async def test_a_failing_close_still_reports_closed(make):
    data = FakeDataVolume(state="luks2", record=a_volume_record(3), key=bytes(32))
    data.fail["close"] = vol.CommandFailed("dmsetup", 1)
    h = make(data)
    await session(h, [entry(mode="open")])
    assert (await volume_result(h))["status"] == "closed"
    assert data.ops[-1] == "release"
    await handed_over(h)


@pytest.mark.asyncio
async def test_an_unexpected_error_never_reaches_the_sessions_catch_all(
    make, monkeypatch
):
    async def explode(slot, context):
        raise ZeroDivisionError("a bug")

    monkeypatch.setattr(dv, "_open", explode)
    data = FakeDataVolume(state="luks2", record=a_volume_record(3))
    h = make(data)
    await session(h, [entry(mode="open")])
    assert (await volume_result(h))["refusal"] == "volume_data_io_error"
    await handed_over(h)


# --- the mount ------------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["file", "symlink"])
@pytest.mark.asyncio
async def test_a_mount_path_through_a_file_or_symlink_stays_open(
    make, runner, tmp_path, kind
):
    data = FakeDataVolume(state="luks2", record=a_volume_record(3))
    h = make(data)
    if kind == "file":
        (h.nextroot / "srv").write_text("not a directory")
    else:
        (h.nextroot / "srv").symlink_to(tmp_path)
    await session(h, [entry(mode="open", path="/srv/data")])
    entry_ = await volume_result(h)
    assert (entry_["status"], entry_["mount_error"]) == ("open", "path_not_directory")
    assert entry_["generation_written"] == 4  # the record advanced before the mount
    assert mounts(runner) == []
    await handed_over(h)


@pytest.mark.asyncio
async def test_a_failed_mount_stays_open(make, runner):
    runner.fail.add("mount -t ext4")
    data = FakeDataVolume(state="luks2", record=a_volume_record(3))
    h = make(data)
    await session(h, [entry(mode="open")])
    entry_ = await volume_result(h)
    assert (entry_["status"], entry_["mount_error"]) == ("open", "mount_failed")
    await handed_over(h)


# --- _abandon's cleanup ----------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_abandon_unmounts_the_root_then_closes_every_data_mapping(
    make, monkeypatch
):
    order = []
    data = FakeDataVolume(state="luks2", record=a_volume_record(3), timeline=order)
    h = make(data)

    async def unmount_root():
        order.append(("root", "umount -R"))

    h.stage0.hooks.unmount_root = unmount_root

    def fail(*args, **kwargs):
        raise RuntimeError("after the mounts")

    monkeypatch.setattr(network, "wireguard_block", fail)
    await session(h, [entry(mode="open")])
    assert (await h.status())["stage"] == "refused"
    unmounted = order.index(("root", "umount -R"))
    assert order.index(("data", "check_fs_mapping")) < unmounted
    assert unmounted < order.index(("data", "close"))
    assert data.ops[-2:] == ["close", "release"]
    assert h.volume.ops[-1] == "close"


# --- discovery: GET /owner-vm/v2/volumes ------------------------------------------------------------


@pytest.mark.asyncio
async def test_discovery_answers_the_os_volume_and_the_data_disks(make):
    h = make(
        FakeDataVolume(state="luks2", record=a_volume_record()),
        volume=FakeVolume("blank"),
    )
    response = await h.get("/owner-vm/v2/volumes")
    assert response.status_code == 200
    assert response.json() == {
        "os": (await h.get("/owner-vm/v1/volume")).json(),
        "data": [
            {
                "device_name": NAME_A,
                "size_bytes": 10 * GIB,
                "state": "luks2",
                "header_sha256": HEADER,
                "header_bytes": 16 * 1024 * 1024,
                "luks_uuid": LUKS_UUID,
            }
        ],
    }
    assert (await h.get("/owner-vm/v2/volumes", token=None)).status_code == 401
    h = make()
    assert (await h.get("/owner-vm/v2/volumes")).json()["data"] == []


@pytest.mark.asyncio
async def test_too_many_data_disks_is_an_http_answer_before_any_header(make):
    first = FakeDataVolume(NAME_A)
    second = FakeDataVolume(NAME_B, number=259 << 20 | 4)
    h = make(first, second, volume=FakeVolume("blank"))
    refused(await h.get("/owner-vm/v2/volumes"), "volume_data_too_many")
    assert "inspect" not in first.ops and "inspect" not in second.ops
    # Not counted towards the attempts before ownership-event, not the boot's refusal
    assert h.stage0.pre_ownership_event_refusals == 0 and h.stage0.refusal is None
    assert (await h.status())["stage"] == "locked"
    assert h.stage0.latest_refusal() is None
    _claim_message, claim = await h.claim()
    assert claim.status_code == 200


@pytest.mark.asyncio
async def test_an_other_os_volume_is_refused_as_on_v1(make):
    h = make(volume=FakeVolume("other"))
    refused(await h.get("/owner-vm/v2/volumes"), "luks_policy")
    assert h.stage0.pre_ownership_event_refusals == 0


@pytest.mark.asyncio
async def test_after_the_keys_discovery_answers_what_the_data_volume_check_found(make):
    data = FakeDataVolume(state="luks2", record=a_volume_record(3))
    h = make(data)
    await session(h, [entry(mode="open")])
    inspections = data.inspections
    answer = (await h.get("/owner-vm/v2/volumes")).json()
    assert answer["data"][0]["header_sha256"] == HEADER
    assert answer["data"][0]["state"] == "luks2"
    assert data.inspections == inspections  # not read again
    # while the keys are processed and the data-volume check has not answered yet: retry
    h2 = make(FakeDataVolume())
    h2.stage0.keys_received = True

    class Running:
        def done(self):
            return False

    h2.stage0.task = Running()
    assert (await h2.get("/owner-vm/v2/volumes")).status_code == 503


@pytest.mark.asyncio
async def test_after_a_data_volume_check_refusal_discovery_reads_the_disks_again(make):
    data = FakeDataVolume(state="blank")
    h = make(data)
    await session(h, [entry(mode="open")])
    assert (await h.status())["refusal"] == "volume_data_blank"
    answer = (await h.get("/owner-vm/v2/volumes")).json()
    assert answer["data"][0]["state"] == "blank"


# --- rescue ---------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_rescue_opens_writes_g_plus_one_checks_read_only_then_mounts_after_commit(
    make, runner
):
    data = FakeDataVolume(state="luks2", record=a_volume_record(3))
    h = make(data)
    await session(h, [entry(mode="open")], rescue=True)
    assert data.ops == [
        "acquire",
        "inspect",
        "inspect",
        "open",
        "map_root",
        "read_record",
        "counters",
        "write_record:4",
        "fsck -n",
    ]
    assert data.record.counters == rec.Counters(100, 7)  # the current counters
    entry_ = await volume_result(h)
    assert (entry_["status"], entry_["fs_check"], entry_["fs_counters_ok"]) == (
        "open",
        "clean",
        True,
    )
    assert mounts(runner) == []  # never at the owner's path
    assert h.rescue_mounts == []
    await h.commit(rescue=True)
    assert h.rescue_mounts == [[(VOLUME_A, True)]]


@pytest.mark.asyncio
async def test_rescue_reports_a_counter_regression_and_an_unreadable_superblock(make):
    data = FakeDataVolume(state="luks2", record=a_volume_record(3, counters=(500, 70)))
    data.fsck_codes["-n"] = 4
    h = make(data)
    await session(h, [entry(mode="open")], rescue=True)
    entry_ = await volume_result(h)
    assert (entry_["status"], entry_["fs_check"], entry_["fs_counters_ok"]) == (
        "open",
        "needs_repair",
        False,
    )
    assert entry_["generation_written"] == 4
    await h.commit(rescue=True)
    assert h.rescue_mounts == [[(VOLUME_A, False)]]
    data = FakeDataVolume(
        state="luks2", record=a_volume_record(3, counters=(50, 5)), superblock=False
    )
    h = make(data)
    await session(h, [entry(mode="recover")], rescue=True)
    entry_ = await volume_result(h)
    assert (
        entry_["fs_check"],
        entry_["fs_counters_ok"],
        entry_["generation_written"],
    ) == ("needs_repair", False, 4)
    assert data.record.counters == rec.Counters(50, 5)
    assert not any(op.startswith("fsck") for op in data.ops)
    assert (
        entry_["generation_record"] == a_volume_record(3, counters=(50, 5)).document()
    )


@pytest.mark.parametrize("mode", ["first_use", "resume_first_use"])
@pytest.mark.asyncio
async def test_a_rescue_claim_names_no_first_use(make, mode):
    data = FakeDataVolume()
    h = make(data)
    refused(await session(h, [entry(mode=mode)], rescue=True), "claim_key_mismatch")
    assert data.ops == []


def test_the_after_commit_rescue_mount_is_the_modules():
    assert service.Hooks().rescue_mount_volumes is dv.mount_rescue
