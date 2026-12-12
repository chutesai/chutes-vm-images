"""The agent's member volume: the signed profile and storage claim, discovery, the header
observation, the floor marker and directories, the format/open flow against a fake validator,
quote and cryptsetup, claim-sized profiles, reuse of a claim volume, and the rule that a blank
volume formats only with an attested key.
"""

from __future__ import annotations

import base64
import copy as copy_module
import hashlib
import json
import os
import stat
import struct
from pathlib import Path

import pytest
from chutes_agent import member_volume as mv
from chutes_guest_common import luks_policy, owner_phrase
from chutes_guest_common.custody_crypto import canonical_sha256
from chutes_guest_common.report_data_tags import report_data_nonce

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
VECTORS = json.loads((FIXTURES / "luks2_metadata_vectors_v1.json").read_text())
DOCUMENT = VECTORS["accepted_integrity"]["document"]
CONTEXT_VECTORS = json.loads(
    (FIXTURES / "member_volume_context_v1.json").read_text("ascii")
)
STORAGE_UUID = "5b0b6c47-0d0c-4e0a-9d6a-3a2b2e4c1f00"
LUKS_UUID = "6b0c5c38-6c2f-4ad5-9fa8-4f5c1c1e3a10"
SERVER_ID = "gcp-4200000000000000026"
SPKI = "5" * 64
LENGTH = mv.MEMBER_VOLUME_POLICY.expected_offset
# The owner's key of the owner-held volumes the flow tests format (a blank volume formats only
# with an attested key: the key service's or the owner's, never the validator's escrow).
OWNER_LABEL = owner_phrase.volume_label(STORAGE_UUID)
OWNER_KEY = bytes(owner_phrase.derive_key(bytes(range(32)), OWNER_LABEL))
OWNER_CHECK = owner_phrase.key_check(OWNER_KEY, OWNER_LABEL)
OWNER_PASSPHRASE = owner_phrase.passphrase(OWNER_KEY).encode("ascii")


def header_region(
    *, label="chutes-member-data", subsystem=STORAGE_UUID, luks_uuid=LUKS_UUID
):
    region = bytearray(LENGTH)
    region[0:6] = luks_policy.LUKS2_MAGIC
    struct.pack_into(">H", region, 6, 2)
    struct.pack_into(">Q", region, 8, 16384)
    region[24 : 24 + len(label)] = label.encode("ascii")
    region[168 : 168 + len(luks_uuid)] = luks_uuid.encode("ascii")
    region[208 : 208 + len(subsystem)] = subsystem.encode("ascii")
    raw = json.dumps(DOCUMENT).encode("ascii")
    region[4096 : 4096 + len(raw)] = raw
    return bytes(region)


REAL_LOAD_PROFILE = mv.load_profile


def _profile(**changes):
    profile = copy_module.deepcopy(REAL_LOAD_PROFILE("gcp-member-pd-v1"))
    profile.update(changes)
    return profile


# ------------------------------------------------------------------------- profile and claim


def test_the_profile_is_the_member_policy_and_unknown_ones_refuse():
    profile = mv.load_profile("gcp-member-pd-v1")
    assert (
        profile["luks_label"] == mv.MEMBER_VOLUME_POLICY.label == "chutes-member-data"
    )
    assert mv.MEMBER_VOLUME_POLICY.sector_sizes == frozenset({4096})
    assert (
        mv.MEMBER_VOLUME_POLICY.integrity_journal
        and mv.MEMBER_VOLUME_POLICY.integrity_wipe
    )
    assert (
        mv.MEMBER_VOLUME_POLICY.integrity
        == luks_policy.STORAGE_INTEGRITY_POLICY.integrity
    )
    assert [entry["target"] for entry in profile["directories"]] == [
        "/app/hermes",
        "/app/workspace",
        "/app/.chutes-agent",
    ]
    with pytest.raises(RuntimeError):
        mv.load_profile("gcp-member-pd-v2")


def _member_payload(**changes):
    payload = {
        "storage_mode": "member_volume",
        "member_volume": {
            "storage_uuid": STORAGE_UUID,
            "profile_id": "gcp-member-pd-v1",
        },
        "default_volume_id": None,
        "storage_session_exchange_allowed": False,
    }
    payload.update(changes)
    return payload


def test_the_signed_storage_claim_is_required_and_exact():
    assert mv.signed_storage(
        {"storage_mode": "chutefs_default", "member_volume": None}
    ) == (
        "chutefs_default",
        None,
    )
    assert mv.signed_storage(_member_payload()) == (
        "member_volume",
        {"storage_uuid": STORAGE_UUID, "profile_id": "gcp-member-pd-v1"},
    )
    refused = [
        {},
        {"storage_mode": "chutefs_default"},
        {
            "storage_mode": "chutefs_default",
            "member_volume": {"storage_uuid": STORAGE_UUID},
        },
        {"storage_mode": "other", "member_volume": None},
        _member_payload(member_volume=None),
        _member_payload(
            member_volume={
                "storage_uuid": STORAGE_UUID.upper(),
                "profile_id": "gcp-member-pd-v1",
            }
        ),
        _member_payload(
            member_volume={"storage_uuid": STORAGE_UUID, "profile_id": "unknown"}
        ),
        _member_payload(
            member_volume={**_member_payload()["member_volume"], "target": "/"}
        ),
        _member_payload(default_volume_id="volume-1"),
        _member_payload(storage_session_exchange_allowed=True),
    ]
    for payload in refused:
        with pytest.raises(RuntimeError):
            mv.signed_storage(payload)


def test_the_launch_vectors_carry_a_claim_the_agent_accepts():
    document = json.loads((FIXTURES / "launch_jwt_v2.json").read_text("ascii"))
    member = document["member_volume_vectors"]["cpu_job_member"]["claims"]
    assert mv.signed_storage(member)[0] == "member_volume"
    for vector in document["vectors"].values():
        assert mv.signed_storage(vector["claims"]) == ("chutefs_default", None)


# ------------------------------------------------------------------------- discovery


def _block(sys_block, name, dev, *, partition=False, children=(), holders=()):
    entry = sys_block / name
    entry.mkdir(parents=True)
    (entry / "dev").write_text(dev + "\n")
    (entry / "holders").mkdir()
    for holder in holders:
        (entry / "holders" / holder).mkdir()
    if partition:
        (entry / "partition").write_text("1\n")
    for child in children:
        (entry / child).mkdir()
        (entry / child / "partition").write_text("1\n")
    return entry


def _world(tmp_path, *, mounted="", mappings=()):
    sys_block = tmp_path / "sys"
    _block(sys_block, "nvme0n1", "259:0", children=("nvme0n1p1",))
    _block(sys_block, "nvme0n1p1", "259:1", partition=True)
    _block(sys_block, "nvme0n2", "259:2")
    mountinfo = tmp_path / "mountinfo"
    mountinfo.write_text(mounted)
    mapper = tmp_path / "mapper"
    mapper.mkdir()
    for name in mappings:
        (mapper / name).write_text("")
    return sys_block, mountinfo, mapper


def test_candidates_are_whole_unused_namespaces(tmp_path):
    sys_block, mountinfo, _mapper = _world(tmp_path)
    root = os.makedev(259, 1)
    assert mv.candidates(sys_block, mountinfo, root) == [
        ("nvme0n2", os.makedev(259, 2))
    ]
    _block(sys_block, "nvme0n3", "259:3", holders=("dm-0",))
    _block(sys_block, "nvme0n4", "259:4")
    mountinfo.write_text("36 25 259:4 / /mnt rw - ext4 /dev/nvme0n4 rw\n")
    _block(sys_block, "nvme0n5", "259:5")
    assert mv.candidates(sys_block, mountinfo, os.makedev(259, 5)) == [
        ("nvme0n2", os.makedev(259, 2))
    ]


def test_discovery_refuses_zero_several_open_or_a_wrong_size(tmp_path, monkeypatch):
    profile = mv.load_profile("gcp-member-pd-v1")
    sys_block, mountinfo, mapper = _world(tmp_path)
    dev = tmp_path / "dev"
    dev.mkdir()
    (dev / "nvme0n2").write_bytes(b"")
    common = dict(
        sys_block=sys_block, dev_root=dev, mountinfo=mountinfo, mapper_root=mapper
    )
    monkeypatch.setattr(mv.PinnedDevice, "recheck", lambda self: None)

    def refused(code, **kwargs):
        with pytest.raises(mv.MemberVolumeRefusal) as raised:
            mv.discover(
                profile, **{**common, "root_device": os.makedev(8, 1), **kwargs}
            )
        assert raised.value.code == code

    pinned = mv.discover(
        profile,
        **common,
        root_device=os.makedev(8, 1),
        size_of=lambda fd: profile["size_bytes"],
    )
    assert pinned.name == "nvme0n2" and pinned.path == f"/proc/self/fd/{pinned.fd}"
    pinned.close()
    refused(
        "member_volume_device_size", size_of=lambda fd: profile["size_bytes"] - 4096
    )
    refused("member_volume_device_absent", root_device=os.makedev(259, 2))
    _block(sys_block, "nvme1n1", "259:9")
    refused("member_volume_device_ambiguous")
    (mapper / f"chutes-member-{STORAGE_UUID}").write_text("")
    refused("member_volume_already_open")


# ------------------------------------------------------------------------- observation


@pytest.fixture
def dump(monkeypatch):
    """``luksDump`` of the copy answers the accepted integrity document."""
    calls = []

    async def command(argv, secret=None, *, pass_fds=()):
        calls.append(list(argv))
        if argv[:2] == ["cryptsetup", "luksDump"]:
            return json.dumps(DOCUMENT).encode()
        raise AssertionError(argv)

    monkeypatch.setattr(mv, "command", command)
    return calls


@pytest.mark.asyncio
async def test_the_observation_of_each_header_shape(dump):
    assert await mv.observe(bytes(LENGTH)) is None
    assert await mv.observe(b"\x01" + bytes(LENGTH - 1)) == {"unparsed": True}
    region = header_region()
    observed = await mv.observe(region)
    assert observed == {
        "luks_uuid": LUKS_UUID,
        "luks_header_sha256": hashlib.sha256(region).hexdigest(),
        "luks_header_bytes": LENGTH,
        "luks_integrity": "hmac-sha256",
        "label": "chutes-member-data",
        "subsystem": STORAGE_UUID,
    }
    assert set(observed) == mv.OBSERVATION_FIELDS
    foreign = await mv.observe(header_region(label="chutefs-data", subsystem=""))
    assert foreign["label"] == "chutefs-data" and foreign["subsystem"] == ""


def _context(state="ready", **changes):
    context = copy_module.deepcopy(CONTEXT_VECTORS["vectors"]["open"]["context"])
    context.update(state=state, **changes)
    return context


def test_the_agents_consistency_check():
    opened = CONTEXT_VECTORS["vectors"]["open"]["context"]
    own = dict(opened["observation"])
    assert mv.observation_refusal(_context(), own) is None
    assert (
        mv.observation_refusal(_context("uninitialized", pinned_identity=None), None)
        is None
    )
    assert (
        mv.observation_refusal(_context("uninitialized", pinned_identity=None), own)
        is None
    )
    cases = [
        (_context(), None, "member_volume_header_identity_changed"),
        (
            _context(),
            {**own, "luks_header_sha256": "f" * 64},
            "member_volume_header_identity_changed",
        ),
        (_context(), {"unparsed": True}, "member_volume_foreign_content"),
        (
            _context("uninitialized"),
            {**own, "label": "chutefs-data"},
            "member_volume_foreign_content",
        ),
        (
            _context("uninitialized"),
            {**own, "subsystem": "other"},
            "member_volume_foreign_content",
        ),
        (_context(), {**own, "extra": 1}, "member_volume_foreign_content"),
    ]
    for context, observation, code in cases:
        assert mv.observation_refusal(context, observation) == code


def test_the_context_vectors_are_the_agents_observation_shape():
    """Every vector's observation is one the agent produces (its integrity wire value
    included) and passes the agent's own check; its slot is the agent's quote slot."""
    for name, vector in CONTEXT_VECTORS["vectors"].items():
        context = vector["context"]
        # The fixture sorts its keys.
        assert set(context) == set(mv.CONTEXT_FIELDS), name
        assert canonical_sha256(context) == vector["context_sha256"], name
        assert mv.observation_refusal(context, context["observation"]) is None, name
        if context["observation"] is not None:
            assert set(context["observation"]) == mv.OBSERVATION_FIELDS, name
            assert context["observation"]["luks_integrity"] == "hmac-sha256", name
        slot = report_data_nonce("luks", vector["nonce"], vector["context_sha256"])
        assert slot == vector["report_data_slot"], name
    constants = CONTEXT_VECTORS["constants"]
    assert constants["purpose"] == mv.NONCE_PURPOSE
    assert constants["context_fields"] == list(mv.CONTEXT_FIELDS)
    assert set(constants["observation_fields"]) == mv.OBSERVATION_FIELDS


# ------------------------------------------------------------------------- floor and directories


@pytest.fixture
def owner(monkeypatch):
    """The test user stands in for root (the marker) and for the profile owner."""
    identity = (os.getuid(), os.getgid())
    monkeypatch.setattr(mv, "MARKER_OWNER", identity)
    monkeypatch.setattr(mv, "_chown", lambda fd, uid, gid: None)
    return identity


def test_the_generation_marker_and_its_floor(tmp_path, owner):
    assert mv.read_generation(tmp_path) == 0
    mv.write_generation(tmp_path, 4)
    assert mv.read_generation(tmp_path) == 4
    assert (tmp_path / ".chutes-member" / "generation").read_text() == "4\n"
    mv.check_generation(3, 3)
    mv.check_generation(4, 3)
    for disk, code in (
        (2, "member_volume_generation_stale"),
        (5, "member_volume_generation_invalid"),
    ):
        with pytest.raises(mv.MemberVolumeRefusal) as raised:
            mv.check_generation(disk, 3)
        assert raised.value.code == code
    (tmp_path / ".chutes-member" / "generation").write_text("4x")
    with pytest.raises(mv.MemberVolumeRefusal) as raised:
        mv.read_generation(tmp_path)
    assert raised.value.code == "member_volume_generation_invalid"


def test_directories_are_created_or_must_be_the_owners(tmp_path, owner):
    profile = _profile(owner_uid=owner[0], owner_gid=owner[1])
    with pytest.raises(mv.MemberVolumeRefusal) as raised:
        mv.ensure_directories(tmp_path, profile, create=False)
    assert raised.value.code == "member_volume_directory"
    mv.ensure_directories(tmp_path, profile, create=True)
    for name in (".chutes-member", "hermes", "workspace", "report-state"):
        info = os.lstat(tmp_path / name)
        assert oct(info.st_mode & 0o777) == "0o700", name
    mv.ensure_directories(tmp_path, profile, create=False)
    (tmp_path / "workspace").rmdir()
    os.symlink("/etc", tmp_path / "workspace")
    with pytest.raises(mv.MemberVolumeRefusal) as raised:
        mv.ensure_directories(tmp_path, profile, create=True)
    assert raised.value.code == "member_volume_directory"
    other = _profile(owner_uid=owner[0] + 1, owner_gid=owner[1])
    with pytest.raises(mv.MemberVolumeRefusal):
        mv.ensure_directories(tmp_path, other, create=False)


# ------------------------------------------------------------------------- the flow


class _Api:
    """The four routes; ``answers`` overrides a route's (status, body). ``custody="owner"``
    answers the key route in the owner form (no passphrase, the volume's ``key_check``): a blank
    volume formats only with an attested key, so the flow tests that format one hold the owner's
    key, and a formatted volume opens in either form (the escrow one included)."""

    def __init__(
        self, context, *, passphrase="cGFzc3BocmFzZQ==", answers=None, custody=None
    ):
        self.context = context
        self.passphrase = passphrase
        self.answers = answers or {}
        self.custody = custody
        self.calls = []

    async def _answer(self, route, body, default):
        self.calls.append((route, body))
        if route in self.answers:
            return self.answers[route]
        return 200, default

    async def nonce(self, body):
        context = {**self.context, "observation": body["observation"]}
        return await self._answer(
            "nonce",
            body,
            {
                "nonce": "ab" * 32,
                "context": context,
                "context_sha256": canonical_sha256(context),
            },
        )

    async def key(self, body):
        mode = (
            "initialize"
            if self.context["state"] == "uninitialized" and not self._observed()
            else "open"
        )
        answer = {
            "lease_id": "lease-1",
            "mode": mode,
            "confirmed_generation": self.context["confirmed_generation"],
            "pinned_identity": self.context["pinned_identity"],
        }
        if self.custody == "owner":
            answer.update(custody="owner", key_check=OWNER_CHECK)
        else:
            answer["passphrase"] = self.passphrase
        return await self._answer("key", body, answer)

    def _observed(self):
        return any(
            route == "nonce" and body["observation"] is not None
            for route, body in self.calls
        )

    async def confirm(self, body):
        return await self._answer("confirm", body, {"state": "ready"})

    async def refusal(self, body):
        return await self._answer("refusal", body, {"held": True})

    def routes(self):
        return [route for route, _body in self.calls]


def _flow_context(state, *, confirmed=0, pinned=None):
    return {
        "version": 1,
        "purpose": "member_volume_open",
        "server_id": SERVER_ID,
        "storage_uuid": STORAGE_UUID,
        "config_id": "config-1",
        "job_id": "job-1",
        "enrollment_generation": 1,
        "placement_generation": 1,
        "attested_spki_sha256": SPKI,
        "profile_id": "gcp-member-pd-v1",
        "state": state,
        "confirmed_generation": confirmed,
        "pinned_identity": pinned,
        "observation": None,
    }


@pytest.fixture
def guest(tmp_path, monkeypatch, owner):
    """A pinned 'device' (a temporary file of the header region's size), the volume root under
    tmp_path, and cryptsetup/mkfs/mount/umount recorded; ``open`` fails on demand."""
    disk = tmp_path / "disk"
    disk.write_bytes(bytes(LENGTH))
    state = {
        "commands": [],
        "secrets": [],
        "fail": set(),
        "format_region": header_region(),
    }
    monkeypatch.setattr(mv, "VOLUME_ROOT", tmp_path / "member-volumes")
    monkeypatch.setattr(
        mv, "INITIALIZED_THIS_BOOT_ROOT", tmp_path / "member-volumes-initialized"
    )
    monkeypatch.setattr(
        mv,
        "load_profile",
        lambda profile_id: _profile(owner_uid=owner[0], owner_gid=owner[1]),
    )
    monkeypatch.setattr(
        mv, "install_quota", lambda mount, profile: state["commands"].append(["quota"])
    )
    monkeypatch.setattr(mv.PinnedDevice, "recheck", lambda self: None)

    def discover(profile):
        fd = os.open(disk, os.O_RDWR | os.O_CLOEXEC)
        state["device_fd"] = fd
        return mv.PinnedDevice(
            name="nvme0n2", fd=fd, rdev=0, size=profile["size_bytes"]
        )

    monkeypatch.setattr(mv, "discover", discover)

    async def command(argv, secret=None, *, pass_fds=()):
        argv = list(argv)
        state["commands"].append(argv)
        if secret is not None:
            state["secrets"].append((argv[:2], bytes(secret), secret))
        verb = tuple(argv[:2])
        if verb in state["fail"]:
            raise RuntimeError("failed")
        if verb == ("cryptsetup", "luksFormat"):
            with open(disk, "r+b") as handle:
                handle.write(state["format_region"])
        if verb == ("cryptsetup", "luksDump"):
            return json.dumps(DOCUMENT).encode()
        if verb == ("cryptsetup", "status"):
            return f"status of {argv[-1]}\n".encode()
        if verb == ("dmsetup", "table"):
            return f"table of {argv[2]}\n".encode()
        return b""

    monkeypatch.setattr(mv, "command", command)
    # The stubs record what they read.
    asserted = state["asserted"] = []
    monkeypatch.setattr(
        luks_policy,
        "assert_status",
        lambda *a, **k: asserted.append(("status", a, k)) or {},
    )
    monkeypatch.setattr(
        luks_policy,
        "assert_integrity_status",
        lambda *a, **k: asserted.append(("integrity", a, k)) or {},
    )
    state["disk"] = disk
    return state


async def _owner_key_wait(volume, check):
    # The runner records how the owner's key arrived (here: posted to /volume-key).
    volume.key_delivery = "posted"
    return OWNER_KEY, OWNER_CHECK


def _owner_fields(owner: bool) -> dict:
    """An owner-held volume's fields (custody, its signed check, the wait for the owner's key)."""
    if not owner:
        return {}
    return {"custody": "owner", "key_check": OWNER_CHECK, "key_wait": _owner_key_wait}


def _volume(*, owner=False, **fields):
    return mv.MemberVolume(
        storage_uuid=STORAGE_UUID,
        profile_id="gcp-member-pd-v1",
        config_id="config-1",
        server_id=SERVER_ID,
        spki_sha256=SPKI,
        **{**_owner_fields(owner), **fields},
    )


async def _quote(nonce, context_sha256):
    return {
        "nonce": nonce,
        "quote": "cXVvdGU=",
        "tee_type": "sev-snp",
        "context": context_sha256,
    }


def _verbs(state):
    return [tuple(argv[:2]) for argv in state["commands"]]


@pytest.mark.asyncio
async def test_initialize_formats_only_a_zero_region_and_confirms_generation_one(guest):
    """An owner-held volume: a blank volume formats only with an attested key."""
    api = _Api(_flow_context("uninitialized"), custody="owner")
    volume = _volume(owner=True)
    await volume.open(api, _quote)
    assert api.routes() == ["nonce", "key", "confirm"]
    assert api.calls[0][1] == {
        "config_id": "config-1",
        "storage_uuid": STORAGE_UUID,
        "observation": None,
    }
    formatted = next(
        argv for argv in guest["commands"] if argv[:2] == ["cryptsetup", "luksFormat"]
    )
    assert formatted[-3:] == ["--subsystem", STORAGE_UUID, volume.device.path]
    assert "--integrity" in formatted and "--integrity-no-wipe" not in formatted
    assert _verbs(guest)[:9] == [
        ("cryptsetup", "luksFormat"),
        ("cryptsetup", "luksDump"),
        ("cryptsetup", "open"),
        ("cryptsetup", "status"),
        ("dmsetup", "table"),
        ("dmsetup", "table"),
        ("mkfs.ext4", "-q"),
        ("mount", "-t"),
        ("quota",),
    ]
    # The crypt target's own table, then its private dm-integrity device's; the status
    # assertion gets the crypt table and the pinned device, the integrity one the _dif table.
    mapper = f"chutes-member-{STORAGE_UUID}"
    tables = [argv for argv in guest["commands"] if argv[:2] == ["dmsetup", "table"]]
    assert tables == [
        ["dmsetup", "table", mapper],
        ["dmsetup", "table", f"{mapper}_dif"],
    ]
    status, integrity = guest["asserted"]
    assert status[0] == "status" and integrity[0] == "integrity"
    assert status[1][:3] == (
        f"status of /dev/mapper/{mapper}\n",
        mv.MEMBER_VOLUME_POLICY,
        volume.device.path,
    )
    assert status[2] == {"crypt_table": f"table of {mapper}\n"}
    assert integrity[1][:3] == (
        f"table of {mapper}_dif\n",
        mv.MEMBER_VOLUME_POLICY,
        volume.device.path,
    )
    mkfs = next(argv for argv in guest["commands"] if argv[0] == "mkfs.ext4")
    assert mkfs == [
        "mkfs.ext4",
        "-q",
        "-O",
        "quota,project",
        "-m",
        "0",
        f"/dev/mapper/chutes-member-{STORAGE_UUID}",
    ]
    mount = next(argv for argv in guest["commands"] if argv[0] == "mount")
    assert mount[1:5] == ["-t", "ext4", "-o", "nosuid,nodev,prjquota"]
    confirm = api.calls[2][1]
    region = guest["format_region"]
    assert confirm == {
        "lease_id": "lease-1",
        "luks_uuid": LUKS_UUID,
        "luks_header_sha256": hashlib.sha256(region).hexdigest(),
        "luks_header_bytes": LENGTH,
        "luks_integrity": "hmac-sha256",
        "disk_generation": 0,
        "generation": 1,
        "quota_bytes": 10737418240,
        "quota_inodes": 1048576,
        "key_check": OWNER_CHECK,
    }
    assert mv.read_generation(volume.mount) == 1
    assert volume.evidence() == {
        "storage_uuid": STORAGE_UUID,
        "lease_id": "lease-1",
        "luks_uuid": LUKS_UUID,
        "luks_header_sha256": hashlib.sha256(region).hexdigest(),
        "generation": 1,
        "quota_bytes": 10737418240,
        "mounted": True,
    }
    assert volume.container_args() == [
        "-v",
        f"{volume.mount}/hermes:/app/hermes:rw,nosuid,nodev,rprivate",
        "-v",
        f"{volume.mount}/workspace:/app/workspace:rw,nosuid,nodev,rprivate",
        "-v",
        f"{volume.mount}/report-state:/app/.chutes-agent:rw,nosuid,nodev,rprivate",
    ]
    # The passphrase went on stdin to luksFormat and open only, never into an argv, and the
    # agent's copy is zeroed after the open.
    assert [verb for verb, _raw, _live in guest["secrets"]] == [
        ["cryptsetup", "luksFormat"],
        ["cryptsetup", "open"],
    ]
    for _verb, raw, live in guest["secrets"]:
        assert raw == OWNER_PASSPHRASE and not any(live)
    assert not any(
        OWNER_PASSPHRASE.decode() in " ".join(argv) for argv in guest["commands"]
    )
    # The custody the guest attests: the owner's key, and this open formatted the disk.
    assert volume.custody_record() == {
        "storage_uuid": STORAGE_UUID,
        "custody": "owner",
        "initialized": True,
        "kid": None,
        "approval_sha256": None,
        "approval_sequence": None,
        "approval_key": None,
        "key_check": OWNER_CHECK,
        "initialized_this_boot": True,
        "key_source": "posted",
    }
    assert volume.member_volume_key() == {
        "storage_uuid": STORAGE_UUID,
        "key_check": OWNER_CHECK,
        "initialized_this_boot": True,
        "key_source": "posted",
    }
    await volume.close()
    assert _verbs(guest)[-2:] == [
        ("umount", str(volume.mount)),
        ("cryptsetup", "close"),
    ]


# ------------------------------------------------------------------------- geometry

REAL_RECHECK = mv.PinnedDevice.recheck


@pytest.fixture
def geometry(guest, monkeypatch):
    """The ``guest`` device as a block device of the profile's size, rdev fixed: ``fstat`` and
    ``BLKGETSIZE64`` on its pinned fd answer from ``state``, so a test changes its capacity (or
    makes the read fail) with the same descriptor and the same rdev. The real ``recheck``.
    """
    rdev = os.makedev(259, 2)
    state = {"size": mv.load_profile("gcp-member-pd-v1")["size_bytes"], "error": None}
    real_fstat, real_ioctl = mv.os.fstat, mv.fcntl.ioctl

    def pinned(descriptor):
        return descriptor == guest.get("device_fd")

    def fstat(descriptor):
        if pinned(descriptor):
            return type(
                "Stat", (), {"st_mode": stat.S_IFBLK | 0o600, "st_rdev": rdev}
            )()
        return real_fstat(descriptor)

    def ioctl(descriptor, request, *args):
        if pinned(descriptor) and request == mv.BLKGETSIZE64:
            if state["error"] is not None:
                raise state["error"]
            return struct.pack("Q", state["size"])
        return real_ioctl(descriptor, request, *args)

    def discover(profile):
        fd = os.open(guest["disk"], os.O_RDWR | os.O_CLOEXEC)
        guest["device_fd"] = fd
        return mv.PinnedDevice(name="nvme0n2", fd=fd, rdev=rdev, size=state["size"])

    monkeypatch.setattr(mv.os, "fstat", fstat)
    monkeypatch.setattr(mv.fcntl, "ioctl", ioctl)
    monkeypatch.setattr(mv.PinnedDevice, "recheck", REAL_RECHECK)
    monkeypatch.setattr(mv, "discover", discover)
    return state


@pytest.mark.parametrize(
    "change",
    ["unchanged", "grown", "shrunk", "unreadable"],
)
def test_a_capacity_change_on_the_same_rdev_fails_the_recheck(guest, geometry, change):
    device = mv.discover(mv.load_profile("gcp-member-pd-v1"))
    try:
        device.recheck()
        if change == "grown":
            geometry["size"] += 4096
        elif change == "shrunk":
            geometry["size"] -= 4096
        elif change == "unreadable":
            geometry["error"] = OSError(5, "Input/output error")
        if change == "unchanged":
            device.recheck()
        else:
            with pytest.raises(mv.MemberVolumeRefusal) as refused:
                device.recheck()
            assert refused.value.code == "member_volume_device_changed"
    finally:
        device.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("when", ["before the release", "after the release"])
async def test_a_disk_that_grows_after_discovery_is_never_formatted(
    guest, geometry, when
):
    """The capacity captured at discovery is re-read at every recheck (before the key is
    requested, and on the pinned fd right before the format and before the mapping), so a disk
    resized after discovery is refused ``member_volume_device_changed`` and reported, with no
    ``luksFormat``, no ``open`` and nothing mounted."""

    class Api(_Api):
        async def nonce(self, body):
            if when == "before the release":
                geometry["size"] += 4096
            return await super().nonce(body)

    async def quote(nonce, context_sha256):
        if when == "after the release":
            geometry["size"] += 4096
        return await _quote(nonce, context_sha256)

    api = Api(_flow_context("uninitialized"), custody="owner")
    volume = _volume(owner=True)
    with pytest.raises(mv.MemberVolumeRefusal) as refused:
        await volume.open(api, quote)
    assert refused.value.code == "member_volume_device_changed"
    if when == "before the release":
        assert api.routes() == ["nonce", "refusal"]  # no key requested
    else:
        assert api.routes() == ["nonce", "key", "refusal"]
    assert api.calls[-1][1]["code"] == "member_volume_device_changed"
    assert guest["commands"] == []  # no luksFormat, no open, no mkfs, no mount
    assert not volume.mounted and not volume.mapped and volume.device is None


@pytest.mark.asyncio
async def test_a_disk_shrunk_before_the_mapping_is_not_opened(guest, geometry):
    region = header_region()
    guest["disk"].write_bytes(region)
    volume = _volume()
    volume.profile = mv.load_profile("gcp-member-pd-v1")
    volume.device = mv.discover(volume.profile)
    volume.copy = await mv.inspect(region, mv.MEMBER_VOLUME_POLICY)
    guest["commands"].clear()
    geometry["size"] -= 4096
    try:
        with pytest.raises(mv.MemberVolumeRefusal) as refused:
            await volume._map(bytearray(b"secret"), failure="member_volume_open_failed")
        assert refused.value.code == "member_volume_device_changed"
        assert guest["commands"] == [] and not volume.mapped
    finally:
        await volume.close()


def test_a_failed_capacity_read_at_discovery_is_a_typed_refusal(tmp_path, monkeypatch):
    profile = mv.load_profile("gcp-member-pd-v1")
    sys_block, mountinfo, mapper = _world(tmp_path)
    dev = tmp_path / "dev"
    dev.mkdir()
    (dev / "nvme0n2").write_bytes(b"")
    monkeypatch.setattr(
        mv.PinnedDevice,
        "recheck",
        lambda self: None if not self.size else REAL_RECHECK(self),
    )

    def unreadable(fd):
        raise OSError(5, "Input/output error")

    with pytest.raises(mv.MemberVolumeRefusal) as refused:
        mv.discover(
            profile,
            sys_block=sys_block,
            dev_root=dev,
            mountinfo=mountinfo,
            mapper_root=mapper,
            root_device=os.makedev(8, 1),
            size_of=unreadable,
        )
    assert refused.value.code == "member_volume_device_changed"


# ------------------------------------------------------------------------- a blank volume's key


@pytest.mark.asyncio
@pytest.mark.parametrize("claim", [False, True])
async def test_a_blank_volume_with_an_escrow_claim_is_refused_before_any_key(
    request, guest, claim
):
    """A blank volume (observation None) is formatted only with an attested key: a launch in
    the escrow form (no ``custody``; a fixed profile or a claim-sized container volume)
    refuses ``member_volume_escrow_refused`` right after the observation. No nonce, no key, no
    lease, no cryptsetup; the refusal is reported (no lease) and the device is closed.
    """
    if claim:
        request.getfixturevalue("claim_guest")
        api, volume = _Api(_claim_context()), _claim_volume()
    else:
        api, volume = _Api(_flow_context("uninitialized")), _volume()
    with pytest.raises(mv.MemberVolumeRefusal) as refused:
        await volume.open(api, _quote)
    assert refused.value.code == "member_volume_escrow_refused"
    assert api.routes() == ["refusal"]
    assert api.calls[0][1] == {
        "lease_id": None,
        "storage_uuid": STORAGE_UUID,
        "code": "member_volume_escrow_refused",
    }
    assert guest["commands"] == [] and guest["secrets"] == []
    assert guest["disk"].read_bytes() == bytes(LENGTH)
    assert volume.device is None and not volume.mapped and not volume.mounted
    with pytest.raises(RuntimeError, match="not open and confirmed"):
        volume.custody_record()


def test_the_escrow_refusal_is_a_refusal_code():
    assert "member_volume_escrow_refused" in mv.REFUSAL_CODES
    mv.MemberVolumeRefusal("member_volume_escrow_refused")
    assert mv.FORMAT_KEY_SOURCES == {mv.KEY_SOURCE_SERVICE, mv.KEY_SOURCE_OWNER}


@pytest.mark.asyncio
@pytest.mark.parametrize("source", [None, mv.KEY_SOURCE_ESCROW, "validator"])
async def test_initialize_formats_only_with_a_key_service_or_owner_key(guest, source):
    """The second layer: ``_initialize`` itself refuses unless this open's passphrase came from
    the key service or the owner, before any recheck, read or cryptsetup."""
    volume = _volume()
    volume.profile = mv.load_profile("gcp-member-pd-v1")
    volume.device = mv.discover(volume.profile)
    volume._key_source = source
    try:
        with pytest.raises(mv.MemberVolumeRefusal) as refused:
            await volume._initialize(bytes(LENGTH), bytearray(b"validator-known"))
        assert refused.value.code == "member_volume_escrow_refused"
        assert guest["commands"] == [] and guest["disk"].read_bytes() == bytes(LENGTH)
    finally:
        await volume.close()


@pytest.mark.asyncio
async def test_an_escrow_passphrase_that_reaches_initialize_is_refused_and_reported(
    guest,
):
    """Defense in depth: a release path that handed a blank volume's open the validator's
    passphrase (here an owner-held volume whose key wait was replaced by one) still formats
    nothing; the refusal goes through the open's report with the lease, and the buffer is
    zeroed."""
    handed = []

    class EscrowKeyed(mv.MemberVolume):
        async def _owner_passphrase(self):
            self._key_source = mv.KEY_SOURCE_ESCROW
            handed.append(bytearray(b"validator-known"))
            return handed[-1]

    volume = EscrowKeyed(
        storage_uuid=STORAGE_UUID,
        profile_id="gcp-member-pd-v1",
        config_id="config-1",
        server_id=SERVER_ID,
        spki_sha256=SPKI,
        **_owner_fields(True),
    )
    api = _Api(_flow_context("uninitialized"), custody="owner")
    with pytest.raises(mv.MemberVolumeRefusal) as refused:
        await volume.open(api, _quote)
    assert refused.value.code == "member_volume_escrow_refused"
    assert api.routes() == ["nonce", "key", "refusal"]
    assert api.calls[-1][1] == {
        "lease_id": "lease-1",
        "storage_uuid": STORAGE_UUID,
        "code": "member_volume_escrow_refused",
    }
    assert ("cryptsetup", "luksFormat") not in _verbs(guest)
    assert guest["secrets"] == [] and not any(handed[0])
    assert guest["disk"].read_bytes() == bytes(LENGTH)
    assert volume.device is None and not volume.mapped


def test_the_custody_record_names_only_its_own_key_source():
    """The attested custody must be the one the passphrase came from."""
    volume = _volume()
    volume.mounted, volume.generation = True, 1
    for custody, source in (
        (None, mv.KEY_SOURCE_OWNER),
        (None, None),
        ("owner", mv.KEY_SOURCE_ESCROW),
        ("chutes_vault", mv.KEY_SOURCE_OWNER),
        ("chutes_escrow", mv.KEY_SOURCE_ESCROW),
    ):
        volume.custody, volume._key_source = custody, source
        with pytest.raises(RuntimeError, match="key source"):
            volume.custody_record()
    volume.custody, volume._key_source = None, mv.KEY_SOURCE_ESCROW
    assert volume.custody_record()["custody"] == "chutes_escrow"


@pytest.mark.asyncio
async def test_open_needs_the_pinned_identity_and_advances_the_floor(guest):
    region = header_region()
    guest["disk"].write_bytes(region)
    identity = {
        "luks_uuid": LUKS_UUID,
        "luks_header_sha256": hashlib.sha256(region).hexdigest(),
        "luks_header_bytes": LENGTH,
        "luks_integrity": "hmac-sha256",
    }
    volume = _volume()
    profile = mv.load_profile("gcp-member-pd-v1")
    volume.mount.mkdir(parents=True)
    mv.ensure_directories(volume.mount, profile, create=True)
    mv.write_generation(volume.mount, 3)
    api = _Api(_flow_context("ready", confirmed=3, pinned=identity))
    await volume.open(api, _quote)
    assert ("cryptsetup", "luksFormat") not in _verbs(guest)
    assert ("mkfs.ext4", "-q") not in _verbs(guest)
    assert api.calls[0][1]["observation"] == {
        **identity,
        "label": "chutes-member-data",
        "subsystem": STORAGE_UUID,
    }
    confirm = api.calls[2][1]
    assert (confirm["disk_generation"], confirm["generation"]) == (3, 4)
    assert mv.read_generation(volume.mount) == 4
    # A formatted escrow volume still opens with the validator's passphrase, and says so.
    assert volume.custody_record() == {
        "storage_uuid": STORAGE_UUID,
        "custody": "chutes_escrow",
        "initialized": False,
        "kid": None,
        "approval_sha256": None,
        "approval_sequence": None,
        "approval_key": None,
        "key_check": None,
        "initialized_this_boot": False,
        "key_source": None,
    }
    assert volume.member_volume_key() is None
    await volume.close()


@pytest.mark.asyncio
async def test_a_stale_marker_is_refused_reported_and_closed(guest):
    region = header_region()
    guest["disk"].write_bytes(region)
    identity = {
        "luks_uuid": LUKS_UUID,
        "luks_header_sha256": hashlib.sha256(region).hexdigest(),
        "luks_header_bytes": LENGTH,
        "luks_integrity": "hmac-sha256",
    }
    volume = _volume()
    volume.mount.mkdir(parents=True)
    mv.ensure_directories(
        volume.mount, mv.load_profile("gcp-member-pd-v1"), create=True
    )
    mv.write_generation(volume.mount, 2)
    api = _Api(_flow_context("ready", confirmed=3, pinned=identity))
    with pytest.raises(mv.MemberVolumeRefusal) as raised:
        await volume.open(api, _quote)
    assert raised.value.code == "member_volume_generation_stale"
    assert api.routes() == ["nonce", "key", "refusal"]
    assert api.calls[-1][1] == {
        "lease_id": "lease-1",
        "storage_uuid": STORAGE_UUID,
        "code": "member_volume_generation_stale",
    }
    # Refused before any write: the marker still reads 2 and no quota was touched.
    assert mv.read_generation(volume.mount) == 2 and ("quota",) not in _verbs(guest)
    assert _verbs(guest)[-2:] == [
        ("umount", str(volume.mount)),
        ("cryptsetup", "close"),
    ]
    assert not volume.mounted and not volume.mapped and volume.device is None


@pytest.mark.asyncio
async def test_a_nonce_refusal_code_is_reported_without_a_key(guest):
    guest["disk"].write_bytes(header_region())
    api = _Api(
        _flow_context("ready", confirmed=3),
        answers={
            "nonce": (
                409,
                {
                    "detail": {
                        "detail": "refused",
                        "code": "member_volume_foreign_content",
                    }
                },
            )
        },
    )
    with pytest.raises(mv.MemberVolumeRefusal) as raised:
        await _volume().open(api, _quote)
    assert raised.value.code == "member_volume_foreign_content"
    assert api.routes() == ["nonce", "refusal"]
    assert api.calls[-1][1]["lease_id"] is None
    # A plain refusal (held, revoked) is no guest refusal: nothing is reported.
    api = _Api(
        _flow_context("ready", confirmed=3),
        answers={"nonce": (409, {"detail": "held"})},
    )
    with pytest.raises(RuntimeError):
        await _volume().open(api, _quote)
    assert api.routes() == ["nonce"]


@pytest.mark.asyncio
async def test_a_context_that_is_not_its_commitment_or_names_another_key_gets_no_quote(
    guest,
):
    quoted = []

    async def quote(nonce, context_sha256):
        quoted.append(nonce)
        return {}

    for change in ({"context_sha256": "0" * 64}, {"attested_spki_sha256": "6" * 64}):

        class Forged(_Api):
            async def nonce(self, body, change=change):
                status, answer = await super().nonce(body)
                if "context_sha256" in change:
                    answer["context_sha256"] = change["context_sha256"]
                else:
                    answer["context"] = {**answer["context"], **change}
                    answer["context_sha256"] = canonical_sha256(answer["context"])
                return status, answer

        api = Forged(_flow_context("uninitialized"), custody="owner")
        with pytest.raises(RuntimeError, match="member volume context"):
            await _volume(owner=True).open(api, quote)
        assert api.routes() == ["nonce"] and not quoted


@pytest.mark.asyncio
async def test_a_header_that_differs_from_the_pinned_identity_is_refused_before_a_key(
    guest,
):
    guest["disk"].write_bytes(header_region())
    pinned = {
        "luks_uuid": LUKS_UUID,
        "luks_header_sha256": "f" * 64,
        "luks_header_bytes": LENGTH,
        "luks_integrity": "hmac-sha256",
    }
    api = _Api(_flow_context("ready", confirmed=3, pinned=pinned))
    with pytest.raises(mv.MemberVolumeRefusal) as raised:
        await _volume().open(api, _quote)
    assert raised.value.code == "member_volume_header_identity_changed"
    assert api.routes() == ["nonce", "refusal"]


@pytest.mark.asyncio
async def test_an_interrupted_initialization_is_continued_or_held_never_formatted(
    guest,
):
    guest["disk"].write_bytes(header_region())
    volume = _volume()
    api = _Api(_flow_context("uninitialized"))
    await volume.open(api, _quote)
    assert ("cryptsetup", "luksFormat") not in _verbs(guest) and (
        "mkfs.ext4",
        "-q",
    ) not in _verbs(guest)
    assert (api.calls[2][1]["disk_generation"], api.calls[2][1]["generation"]) == (0, 1)
    for name in ("hermes", "workspace", "report-state"):
        assert (volume.mount / name).is_dir()
    # An interrupted initialization of its own header is continued with the escrow passphrase:
    # this open formatted nothing.
    record = volume.custody_record()
    assert (record["custody"], record["initialized"]) == ("chutes_escrow", False)
    await volume.close()
    # The passphrase does not open it: held, never formatted.
    guest["commands"].clear()
    guest["fail"].add(("cryptsetup", "open"))
    api = _Api(_flow_context("uninitialized"))
    with pytest.raises(mv.MemberVolumeRefusal) as raised:
        await _volume().open(api, _quote)
    assert raised.value.code == "member_volume_init_interrupted"
    assert ("cryptsetup", "luksFormat") not in _verbs(guest)
    # Opened, but no ext4 mounts: held, never formatted.
    guest["commands"].clear()
    guest["fail"] = {("mount", "-t")}
    api = _Api(_flow_context("uninitialized"))
    with pytest.raises(mv.MemberVolumeRefusal) as raised:
        await _volume().open(api, _quote)
    assert raised.value.code == "member_volume_init_interrupted"
    assert ("cryptsetup", "luksFormat") not in _verbs(guest)
    assert _verbs(guest)[-1] == ("cryptsetup", "close")


@pytest.mark.asyncio
async def test_a_refused_confirm_closes_the_volume(guest):
    api = _Api(
        _flow_context("uninitialized"),
        answers={"confirm": (409, {"detail": "refused"})},
        custody="owner",
    )
    volume = _volume(owner=True)
    with pytest.raises(RuntimeError):
        await volume.open(api, _quote)
    assert api.routes() == ["nonce", "key", "confirm"]
    assert _verbs(guest)[-2:] == [
        ("umount", str(volume.mount)),
        ("cryptsetup", "close"),
    ]
    assert not volume.mounted and not volume.mapped
    with pytest.raises(RuntimeError):
        volume.evidence()
    with pytest.raises(RuntimeError, match="not open and confirmed"):
        volume.custody_record()


@pytest.mark.asyncio
@pytest.mark.parametrize("custody", [None, "owner"])
async def test_a_release_answer_of_another_mode_or_generation_opens_nothing(
    guest, custody
):
    """An own interrupted header (escrow opens it) and a blank owner-held volume."""
    if custody is None:
        guest["disk"].write_bytes(header_region())
    for change in ({"mode": "initialize"}, {"confirmed_generation": 7}, {"extra": 1}):
        if custody == "owner" and change == {"mode": "initialize"}:
            change = {"mode": "open"}

        class Odd(_Api):
            async def key(self, body, change=change):
                status, answer = await super().key(body)
                return status, {**answer, **change}

        api = Odd(_flow_context("uninitialized"), custody=custody)
        guest["commands"].clear()
        with pytest.raises(RuntimeError, match="release answer is malformed"):
            await _volume(owner=custody == "owner").open(api, _quote)
        assert api.routes() == ["nonce", "key"]
        assert ("cryptsetup", "luksFormat") not in _verbs(guest)
        assert ("cryptsetup", "open") not in _verbs(guest)


@pytest.mark.asyncio
async def test_the_quote_binds_the_luks_slot_of_the_context(monkeypatch):
    from chutes_agent import registration

    from chutes_guest_services.providers import base

    seen = {}

    class Provider:
        last_cert_chain = b"chain"

        async def get_quote(self, slot, cert_path):
            seen["slot"], seen["cert_path"] = slot, cert_path
            return b"quote"

    async def vtpm(tee_type, slot, cert_path):
        seen["vtpm"] = slot
        return {"quote_msg": "m"}

    monkeypatch.setattr(base, "detect_tee_type", lambda: "sev-snp")
    monkeypatch.setattr(base, "get_quote_provider", lambda tee: Provider())
    monkeypatch.setattr(registration, "_maybe_vtpm_quote", vtpm)
    config = type("Config", (), {"cert_path": "/run/cert.pem"})()
    body = await mv.luks_quote(config, "ab" * 32, "cd" * 32)
    slot = report_data_nonce("luks", "ab" * 32, "cd" * 32)
    assert seen == {"slot": slot, "cert_path": "/run/cert.pem", "vtpm": slot}
    assert slot != report_data_nonce("luks", "ab" * 32)
    assert body == {
        "nonce": "ab" * 32,
        "quote": base64.b64encode(b"quote").decode(),
        "tee_type": "sev-snp",
        "snp_cert_chain": base64.b64encode(b"chain").decode(),
        "vtpm_quote": {"quote_msg": "m"},
    }


# ------------------------------------------------------------------------- inventory and stop


@pytest.mark.asyncio
async def test_inventory_stop_proof_and_abandoned_cleanup(tmp_path, monkeypatch):
    mapper = tmp_path / "mapper"
    mapper.mkdir()
    root = tmp_path / "member-volumes"
    mountinfo = tmp_path / "mountinfo"
    mountinfo.write_text("")
    assert mv.inventory(mapper) == [] and mv.no_volume_open(mapper, root, mountinfo)
    for name in (
        f"chutes-member-{STORAGE_UUID}",
        f"chutes-member-{STORAGE_UUID}_dif",
        "chutes-ephemeral",
    ):
        (mapper / name).write_text("")
    mount_point = f"{root}/{STORAGE_UUID}/data"
    mountinfo.write_text(
        f"40 25 253:3 / {mount_point} rw - ext4 /dev/mapper/chutes-member-x rw\n"
    )
    assert mv.inventory(mapper) == [{"storage_uuid": STORAGE_UUID, "open": True}]
    assert not mv.no_volume_open(mapper, root, mountinfo)
    calls = []

    async def command(argv, secret=None, *, pass_fds=()):
        calls.append(list(argv))
        if argv[0] == "umount":
            mountinfo.write_text("")
        if argv[:2] == ["cryptsetup", "close"]:
            (mapper / argv[2]).unlink()
            (mapper / f"{argv[2]}_dif").unlink()
        return b""

    monkeypatch.setattr(mv, "command", command)
    await mv.close_abandoned(mapper, root, mountinfo)
    assert calls == [
        ["umount", mount_point],
        ["cryptsetup", "close", f"chutes-member-{STORAGE_UUID}"],
    ]
    assert mv.no_volume_open(mapper, root, mountinfo)


@pytest.mark.asyncio
async def test_an_orphan_integrity_target_is_an_open_volume_until_removed(
    tmp_path, monkeypatch
):
    """An interrupted open or close can
    leave ``chutes-member-<uuid>_dif`` without its crypt target. It is reported open, fails the
    stop proof, refuses a new open (``already_open``) and is removed by the abandoned cleanup
    with ``dmsetup remove``; a crypt target is still closed with ``cryptsetup close``.
    """
    mapper = tmp_path / "mapper"
    mapper.mkdir()
    root = tmp_path / "member-volumes"
    mountinfo = tmp_path / "mountinfo"
    mountinfo.write_text("")
    inner = f"chutes-member-{STORAGE_UUID}_dif"
    (mapper / inner).write_text("")
    assert mv.open_mappings(mapper) == []
    assert mv.integrity_mappings(mapper) == [STORAGE_UUID]
    assert mv.member_mappings(mapper) == [STORAGE_UUID]
    assert mv.inventory(mapper) == [{"storage_uuid": STORAGE_UUID, "open": True}]
    assert not mv.no_volume_open(mapper, root, mountinfo)
    with pytest.raises(mv.MemberVolumeRefusal) as raised:
        mv.discover(
            mv.load_profile("gcp-member-pd-v1"),
            sys_block=tmp_path / "sys",
            mountinfo=mountinfo,
            mapper_root=mapper,
        )
    assert raised.value.code == "member_volume_already_open"
    calls = []
    removes = {"ok": True}

    async def command(argv, secret=None, *, pass_fds=()):
        calls.append(list(argv))
        if argv[:2] == ["dmsetup", "remove"] and removes["ok"]:
            (mapper / argv[2]).unlink()
        return b""

    monkeypatch.setattr(mv, "command", command)
    # A removal that leaves the target behind is not a clean stop.
    removes["ok"] = False
    with pytest.raises(RuntimeError):
        await mv.close_abandoned(mapper, root, mountinfo)
    removes["ok"] = True
    calls.clear()
    await mv.close_abandoned(mapper, root, mountinfo)
    assert calls == [["dmsetup", "remove", inner]]
    assert mv.no_volume_open(mapper, root, mountinfo) and mv.inventory(mapper) == []
    # Names that are not a canonical member uuid are not member mappings.
    (mapper / "chutes-member-not-a-uuid_dif").write_text("")
    (mapper / "chutes-ephemeral").write_text("")
    assert mv.member_mappings(mapper) == []


# ------------------------------------------------------------------------- claim-sized profiles

CLAIM_PROFILE = "gcp-container-pd-v1"
REAL_LOAD_CLAIM_PROFILE = mv.load_claim_profile
RESERVED_ROOTS = [
    "app",
    "bin",
    "boot",
    "cache",
    "chutes",
    "dev",
    "etc",
    "lib",
    "lib32",
    "lib64",
    "libx32",
    "proc",
    "root",
    "run",
    "sbin",
    "sys",
    "tmp",
    "usr",
    "var",
]


@pytest.mark.parametrize("size_gb", [10, 50, 1024])
def test_the_effective_claim_profile_is_sized_by_the_claim(size_gb):
    profile = mv.load_claim_profile(CLAIM_PROFILE, size_gb, "/data")
    assert profile == {
        "size_bytes": size_gb * 2**30,
        "interface": "NVME",
        "luks_label": "chutes-member-data",
        "sector_size": 4096,
        "quota_project": 301,
        "quota_bytes": size_gb * 964689920,
        "quota_inodes": size_gb * 58880,
        "owner_uid": 1000,
        "owner_gid": 1000,
        "directories": [{"name": "data", "target": "/data"}],
    }
    # The ten keys, so every downstream step reads it as it reads a fixed profile.
    assert set(profile) == set(REAL_LOAD_PROFILE("gcp-member-pd-v1"))
    # 920 MiB per GiB: the quota leaves room for the LUKS2 header, the integrity tags and ext4.
    assert profile["quota_bytes"] == size_gb * 920 * 2**20 < profile["size_bytes"]


def test_the_claim_profile_file_is_the_contracts():
    document = json.loads(mv.PROFILES_FILE.read_text("utf-8"))
    assert set(document["claim_profiles"]) == {CLAIM_PROFILE}
    claim = document["claim_profiles"][CLAIM_PROFILE]
    assert claim["target_reserved_roots"] == RESERVED_ROOTS
    assert (claim["size_gb_min"], claim["size_gb_max"]) == (10, 1024)
    assert (
        hashlib.sha256(mv.PROFILES_FILE.read_bytes()).hexdigest()
        == "c81cfaaf493c1ae4c28d92d4a4dd7938864015f62dda1ca5779d3b6d320b84f1"
    )


def test_the_fixed_and_claim_loaders_never_take_each_others_ids():
    with pytest.raises(RuntimeError, match="unknown member-volume profile"):
        mv.load_profile(CLAIM_PROFILE)
    for profile_id in ("gcp-member-pd-v1", "gcp-container-pd-v2", None, ["x"]):
        with pytest.raises(RuntimeError, match="unknown member-volume claim profile"):
            mv.load_claim_profile(profile_id, 50, "/data")


@pytest.mark.parametrize(
    "size_gb", [9, 1025, 0, -1, True, False, 50.0, "50", None, [50], 2**64]
)
def test_a_claim_size_outside_the_bounds_or_not_an_int_is_refused(size_gb):
    with pytest.raises(RuntimeError, match="outside its profile's bounds"):
        mv.load_claim_profile(CLAIM_PROFILE, size_gb, "/data")


ACCEPTED_TARGETS = [
    "/data",
    "/home/chutes",
    "/srv/www",
    "/workspace",
    "/data/app",
    "/opt/my-app_1.2",
    "/Data",
    "/..data",
    "/" + "/".join(["a"] * 16),
    "/" + "a" * 128 + "/" + "b" * 125,  # 255 bytes, the limit
]
REFUSED_TARGETS = [
    "/",
    "",
    "data",
    "/data/",
    "//x",
    "/a//b",
    "/a/../b",
    "/a/./b",
    "/.",
    "/..",
    "/a:b",
    "/a b",
    "/dätä",
    "/data\n",
    "/" + "/".join(["a"] * 17),
    "/" + "a" * 129,
    "/" + "a" * 128 + "/" + "b" * 126,  # 256 bytes
    None,
    50,
    ["/data"],
    *[f"/{root}" for root in RESERVED_ROOTS],
    "/app/workspace",
    "/app/data",
    "/chutes/data",
    "/tmp/x",
    "/etc/ssh",
    "/root/.ssh",
    "/run/sshd",
]


def test_the_mount_target_rule():
    for target in ACCEPTED_TARGETS:
        assert mv.claim_target_allowed(target, RESERVED_ROOTS), target
        profile = mv.load_claim_profile(CLAIM_PROFILE, 10, target)
        assert profile["directories"] == [{"name": "data", "target": target}]
    for target in REFUSED_TARGETS:
        assert not mv.claim_target_allowed(target, RESERVED_ROOTS), target
        with pytest.raises(RuntimeError, match="target is refused"):
            mv.load_claim_profile(CLAIM_PROFILE, 10, target)
    # The reserved roots are the profile's: only the first component is compared.
    assert mv.claim_target_allowed("/data/app", ["data"]) is False
    assert mv.claim_target_allowed("/srv/app", ["app"]) is True


def _profile_document(**claim_changes):
    document = json.loads(mv.PROFILES_FILE.read_text("utf-8"))
    claim = document["claim_profiles"][CLAIM_PROFILE]
    for key, value in claim_changes.items():
        if value is KeyError:
            del claim[key]
        else:
            claim[key] = value
    return document


@pytest.mark.parametrize(
    "change",
    [
        {"extra": 1},
        {"directory": KeyError},
        {"sector_size": True},
        {"quota_project": 301.0},
        {"owner_uid": "1000"},
        {"size_gb_min": 0},
        {"size_gb_min": 1025},
        {"size_gb_max": True},
        {"quota_bytes_per_gb": 0},
        {"quota_bytes_per_gb": 2**30},
        {"quota_inodes_per_gb": 0},
        {"directory": "Data"},
        {"directory": "-data"},
        {"directory": "d" * 33},
        {"target_reserved_roots": []},
        {"target_reserved_roots": ["app", "a/b"]},
        {"target_reserved_roots": ["app", 1]},
        {"target_reserved_roots": "app"},
        {"interface": 1},
    ],
)
def test_a_malformed_claim_profile_refuses_the_whole_file(tmp_path, change):
    path = tmp_path / "profiles.json"
    path.write_text(json.dumps(_profile_document(**change)))
    with pytest.raises(RuntimeError, match="malformed"):
        mv.load_claim_profile(CLAIM_PROFILE, 50, "/data", path=path)


def test_the_claim_set_itself_must_be_well_formed(tmp_path):
    path = tmp_path / "profiles.json"
    document = _profile_document()
    # A claim id that is also a fixed profile's id refuses the whole file.
    document["claim_profiles"]["gcp-member-pd-v1"] = document["claim_profiles"][
        CLAIM_PROFILE
    ]
    path.write_text(json.dumps(document))
    with pytest.raises(RuntimeError, match="malformed"):
        mv.load_claim_profile(CLAIM_PROFILE, 50, "/data", path=path)
    # A second, malformed claim profile refuses the good one too (fail closed).
    document = _profile_document()
    document["claim_profiles"]["gcp-container-pd-v2"] = {"interface": "NVME"}
    path.write_text(json.dumps(document))
    with pytest.raises(RuntimeError, match="malformed"):
        mv.load_claim_profile(CLAIM_PROFILE, 50, "/data", path=path)
    for broken in (
        {**_profile_document(), "claim_profiles": []},
        {**_profile_document(), "version": 2},
        {**_profile_document(), "profiles": []},
        [],
    ):
        path.write_text(json.dumps(broken))
        with pytest.raises(RuntimeError, match="malformed"):
            mv.load_claim_profile(CLAIM_PROFILE, 50, "/data", path=path)
    # A file without claim profiles knows no claim id; the fixed loader is unaffected.
    document = _profile_document()
    del document["claim_profiles"]
    path.write_text(json.dumps(document))
    with pytest.raises(RuntimeError, match="unknown member-volume claim profile"):
        mv.load_claim_profile(CLAIM_PROFILE, 50, "/data", path=path)
    assert mv.load_profile("gcp-member-pd-v1", path=path) == REAL_LOAD_PROFILE(
        "gcp-member-pd-v1"
    )


@pytest.mark.parametrize(
    "change",
    [
        {"interface": "SCSI"},
        {"luks_label": "chutefs-data"},
        {"sector_size": 512},
        {"owner_uid": -1},
        {"quota_project": -1},
    ],
)
def test_an_effective_profile_outside_the_member_policy_is_refused(tmp_path, change):
    path = tmp_path / "profiles.json"
    path.write_text(json.dumps(_profile_document(**change)))
    with pytest.raises(RuntimeError, match="does not match the member-volume policy"):
        mv.load_claim_profile(CLAIM_PROFILE, 50, "/data", path=path)


CLAIM_MEMBER = {
    "storage_uuid": STORAGE_UUID,
    "profile_id": CLAIM_PROFILE,
    "size_gb": 50,
    "target": "/data",
}


def test_the_signed_storage_takes_the_claim_shape_and_the_fixed_one_unchanged():
    assert mv.signed_storage(_member_payload(member_volume=dict(CLAIM_MEMBER))) == (
        "member_volume",
        CLAIM_MEMBER,
    )
    # The fixed shape answers exactly its two keys.
    mode, member = mv.signed_storage(_member_payload())
    assert (mode, member) == (
        "member_volume",
        {"storage_uuid": STORAGE_UUID, "profile_id": "gcp-member-pd-v1"},
    )
    assert list(member) == ["storage_uuid", "profile_id"]
    fixed = {"storage_uuid": STORAGE_UUID, "profile_id": "gcp-member-pd-v1"}
    refused = [
        # Cross shapes: a fixed id with a claim's keys, a claim id with a fixed shape.
        {**fixed, "size_gb": 20, "target": "/data"},
        {"storage_uuid": STORAGE_UUID, "profile_id": CLAIM_PROFILE},
        # Partial and extra keys.
        {**fixed, "size_gb": 50},
        {**fixed, "target": "/data"},
        {k: v for k, v in CLAIM_MEMBER.items() if k != "target"},
        {k: v for k, v in CLAIM_MEMBER.items() if k != "size_gb"},
        {**CLAIM_MEMBER, "mode": "rw"},
        # The claim's own values.
        {**CLAIM_MEMBER, "size_gb": 5},
        {**CLAIM_MEMBER, "size_gb": "50"},
        {**CLAIM_MEMBER, "size_gb": True},
        {**CLAIM_MEMBER, "target": "/app/workspace"},
        {**CLAIM_MEMBER, "target": "/chutes"},
        {**CLAIM_MEMBER, "target": "data"},
        {**CLAIM_MEMBER, "storage_uuid": STORAGE_UUID.upper()},
        {**CLAIM_MEMBER, "profile_id": "gcp-container-pd-v2"},
        {**CLAIM_MEMBER, "profile_id": 1},
    ]
    for member in refused:
        with pytest.raises(RuntimeError):
            mv.signed_storage(_member_payload(member_volume=member))
    for extra in (
        {"default_volume_id": "volume-1"},
        {"storage_session_exchange_allowed": True},
    ):
        with pytest.raises(RuntimeError, match="default storage"):
            mv.signed_storage(
                _member_payload(member_volume=dict(CLAIM_MEMBER), **extra)
            )
    with pytest.raises(RuntimeError, match="outside member mode"):
        mv.signed_storage(
            {"storage_mode": "chutefs_default", "member_volume": dict(CLAIM_MEMBER)}
        )


def test_discovery_finds_the_disk_of_the_claim_size_only(tmp_path, monkeypatch):
    profile = mv.load_claim_profile(CLAIM_PROFILE, 50, "/data")
    sys_block, mountinfo, mapper = _world(tmp_path)
    dev = tmp_path / "dev"
    dev.mkdir()
    (dev / "nvme0n2").write_bytes(b"")
    monkeypatch.setattr(mv.PinnedDevice, "recheck", lambda self: None)
    common = dict(
        sys_block=sys_block,
        dev_root=dev,
        mountinfo=mountinfo,
        mapper_root=mapper,
        root_device=os.makedev(8, 1),
    )
    pinned = mv.discover(profile, **common, size_of=lambda fd: 50 * 2**30)
    assert pinned.name == "nvme0n2" and pinned.size == 50 * 2**30
    pinned.close()
    for size in (10 * 2**30, 20 * 2**30, 51 * 2**30, 50 * 2**30 - 4096):
        with pytest.raises(mv.MemberVolumeRefusal) as refused:
            mv.discover(profile, **common, size_of=lambda fd, size=size: size)
        assert refused.value.code == "member_volume_device_size"


def _claim_volume(*, owner=False, **fields):
    return mv.MemberVolume(
        storage_uuid=STORAGE_UUID,
        profile_id=CLAIM_PROFILE,
        config_id="config-1",
        server_id=SERVER_ID,
        spki_sha256=SPKI,
        geometry={"size_gb": 50, "target": "/data"},
        **{**_owner_fields(owner), **fields},
    )


def test_the_claim_volume_binds_its_one_directory_at_the_target_idmapped_for_root():
    profile = mv.load_claim_profile(CLAIM_PROFILE, 50, "/srv/www")
    default = _claim_volume(profile=profile)
    root = _claim_volume(profile=profile, idmap=True)
    source = f"{default.mount}/data"
    assert default.container_args() == [
        "-v",
        f"{source}:/srv/www:rw,nosuid,nodev,rprivate",
    ]
    assert root.container_args() == [
        "-v",
        f"{source}:/srv/www:rw,nosuid,nodev,rprivate,idmap",
    ]


@pytest.fixture
def claim_guest(guest, monkeypatch, owner):
    """``guest`` with the real claim loader (the test user standing in for the profile owner)."""
    loaded = []

    def load_claim_profile(profile_id, size_gb, target):
        loaded.append((profile_id, size_gb, target))
        profile = REAL_LOAD_CLAIM_PROFILE(profile_id, size_gb, target)
        return {**profile, "owner_uid": owner[0], "owner_gid": owner[1]}

    def no_fixed_profile(profile_id):
        raise AssertionError("a claim-sized volume never loads a fixed profile")

    monkeypatch.setattr(mv, "load_claim_profile", load_claim_profile)
    monkeypatch.setattr(mv, "load_profile", no_fixed_profile)
    quotas = guest["quota_profiles"] = []
    monkeypatch.setattr(
        mv,
        "install_quota",
        lambda mount, profile: quotas.append(profile)
        or guest["commands"].append(["quota"]),
    )
    guest["loaded"] = loaded
    return guest


def _claim_context(state="uninitialized", geometry=None, **changes):
    context = {
        **_flow_context(state, **changes),
        "profile_id": CLAIM_PROFILE,
        "geometry": geometry or {"size_gb": 50, "target": "/data"},
    }
    return context


@pytest.mark.asyncio
async def test_a_claim_volume_opens_with_its_geometry_and_confirms_the_claims_quota(
    claim_guest,
):
    api = _Api(_claim_context(), custody="owner")
    volume = _claim_volume(idmap=True, owner=True)
    await volume.open(api, _quote)
    assert claim_guest["loaded"] == [(CLAIM_PROFILE, 50, "/data")]
    assert api.routes() == ["nonce", "key", "confirm"]
    # The nonce body carries no geometry; the context the key is bound to does.
    assert api.calls[0][1] == {
        "config_id": "config-1",
        "storage_uuid": STORAGE_UUID,
        "observation": None,
    }
    (quota,) = claim_guest["quota_profiles"]
    assert (quota["quota_project"], quota["quota_bytes"], quota["quota_inodes"]) == (
        301,
        50 * 964689920,
        50 * 58880,
    )
    confirm = api.calls[2][1]
    assert (confirm["quota_bytes"], confirm["quota_inodes"]) == (
        50 * 964689920,
        50 * 58880,
    )
    assert (confirm["disk_generation"], confirm["generation"]) == (0, 1)
    assert volume.evidence()["quota_bytes"] == 50 * 964689920
    # The one profile directory and the root-owned marker exist; nothing else is created.
    assert sorted(os.listdir(volume.mount)) == [".chutes-member", "data"]
    assert volume.container_args() == [
        "-v",
        f"{volume.mount}/data:/data:rw,nosuid,nodev,rprivate,idmap",
    ]
    await volume.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "geometry",
    [
        None,  # no geometry in the context
        {"size_gb": 51, "target": "/data"},
        {"size_gb": 50, "target": "/data2"},
        {"size_gb": 50.0, "target": "/data"},
        {"size_gb": 50, "target": "/data", "extra": 1},
        {"size_gb": 50},
        [50, "/data"],
    ],
)
async def test_a_claim_context_without_its_geometry_or_with_another_gets_no_quote(
    claim_guest, geometry
):
    context = _claim_context()
    if geometry is None:
        del context["geometry"]
    else:
        context["geometry"] = geometry
    quoted = []

    async def quote(nonce, context_sha256):
        quoted.append(nonce)
        return await _quote(nonce, context_sha256)

    api = _Api(context, custody="owner")
    volume = _claim_volume(owner=True)
    with pytest.raises(RuntimeError, match="member volume context"):
        await volume.open(api, quote)
    assert api.routes() == ["nonce"] and not quoted
    assert ("cryptsetup", "luksFormat") not in _verbs(claim_guest)
    assert volume.device is None


@pytest.mark.asyncio
async def test_a_fixed_volume_refuses_a_context_with_a_geometry(guest):
    api = _Api(
        {
            **_flow_context("uninitialized"),
            "geometry": {"size_gb": 20, "target": "/data"},
        },
        custody="owner",
    )
    volume = _volume(owner=True)
    assert volume.geometry is None
    with pytest.raises(RuntimeError, match="does not match its commitment"):
        await volume.open(api, _quote)
    assert api.routes() == ["nonce"]


@pytest.mark.asyncio
async def test_a_claim_volume_with_a_malformed_geometry_loads_nothing(claim_guest):
    for geometry in (
        {"size_gb": 50},
        ["x"],
        {"size_gb": 50, "target": "/data", "x": 1},
    ):
        api = _Api(_claim_context())
        volume = _claim_volume()
        volume.geometry = geometry
        with pytest.raises(RuntimeError, match="geometry is malformed"):
            await volume.open(api, _quote)
        assert api.routes() == [] and claim_guest["loaded"] == []


# ------------------------------------------------------------------------- reuse of a claim volume


@pytest.fixture
def created(claim_guest, monkeypatch):
    """The real ``ensure_directories``, with each call's ``create`` recorded."""
    calls = []
    real = mv.ensure_directories

    def ensure_directories(mount, profile, *, create):
        calls.append(create)
        return real(mount, profile, create=create)

    monkeypatch.setattr(mv, "ensure_directories", ensure_directories)
    return calls


def _forget(state, created):
    """Clear what the first run recorded."""
    for key in ("commands", "loaded", "quota_profiles"):
        state[key].clear()
    created.clear()


def _next_run(target):
    """The next job's claim volume: the same disk, this run's signed target, a root placement."""
    volume = _claim_volume(idmap=True)
    volume.geometry = {"size_gb": 50, "target": target}
    return volume


@pytest.mark.asyncio
@pytest.mark.parametrize("target", ["/data", "/srv/www"])
async def test_a_ready_claim_volume_reopens_its_data_directory_at_the_signed_target(
    claim_guest, created, target
):
    first = _claim_volume(owner=True)
    await first.open(_Api(_claim_context(), custody="owner"), _quote)
    identity = dict(first.identity)
    data = first.mount / "data"
    (data / "kept").write_text("first run")
    inode = os.lstat(data).st_ino
    await first.close()
    assert created == [True]
    _forget(claim_guest, created)
    # The volume is ready at C = 1, and this run's context carries this run's claim.
    geometry = {"size_gb": 50, "target": target}
    api = _Api(_claim_context("ready", geometry, confirmed=1, pinned=identity))
    volume = _next_run(target)
    await volume.open(api, _quote)
    assert claim_guest["loaded"] == [(CLAIM_PROFILE, 50, target)]
    assert api.routes() == ["nonce", "key", "confirm"]
    assert api.calls[0][1]["observation"] == {
        **identity,
        "label": "chutes-member-data",
        "subsystem": STORAGE_UUID,
    }
    assert ("cryptsetup", "luksFormat") not in _verbs(claim_guest)
    assert ("mkfs.ext4", "-q") not in _verbs(claim_guest)
    # The first run's directory, never created again: the same inode, its file, nothing else.
    assert created == [False]
    assert os.lstat(data).st_ino == inode
    assert (data / "kept").read_text() == "first run"
    assert sorted(os.listdir(volume.mount)) == [".chutes-member", "data"]
    # Bound at this run's target; the floor goes from C to C+1 at the pinned identity.
    assert volume.container_args() == [
        "-v",
        f"{data}:{target}:rw,nosuid,nodev,rprivate,idmap",
    ]
    confirm = api.calls[2][1]
    assert {key: confirm[key] for key in identity} == identity
    assert (confirm["disk_generation"], confirm["generation"]) == (1, 2)
    assert (confirm["quota_bytes"], confirm["quota_inodes"]) == (
        50 * 964689920,
        50 * 58880,
    )
    assert mv.read_generation(volume.mount) == 2 and volume.generation == 2
    await volume.close()


@pytest.mark.asyncio
async def test_a_ready_claim_reopen_refuses_the_first_runs_target_or_a_missing_directory(
    claim_guest, created
):
    first = _claim_volume(owner=True)
    await first.open(_Api(_claim_context(), custody="owner"), _quote)
    identity = dict(first.identity)
    await first.close()
    _forget(claim_guest, created)
    quoted = []

    async def quote(nonce, context_sha256):
        quoted.append(nonce)
        return await _quote(nonce, context_sha256)

    # A context that still names the first run's /data is no context for a /srv/www claim.
    api = _Api(_claim_context("ready", confirmed=1, pinned=identity))
    volume = _next_run("/srv/www")
    with pytest.raises(RuntimeError, match="another size or target"):
        await volume.open(api, quote)
    assert api.routes() == ["nonce"] and not quoted
    assert ("cryptsetup", "open") not in _verbs(claim_guest)
    # A ready volume whose data directory is gone is refused, never given an empty one.
    (volume.mount / "data").rmdir()
    geometry = {"size_gb": 50, "target": "/srv/www"}
    api = _Api(_claim_context("ready", geometry, confirmed=1, pinned=identity))
    volume = _next_run("/srv/www")
    with pytest.raises(mv.MemberVolumeRefusal) as raised:
        await volume.open(api, _quote)
    assert raised.value.code == "member_volume_directory"
    assert api.routes() == ["nonce", "key", "refusal"]
    assert not (volume.mount / "data").exists()
    assert created == [False]
    assert mv.read_generation(volume.mount) == 1 and not claim_guest["quota_profiles"]


@pytest.mark.asyncio
@pytest.mark.parametrize("stopped", ["before its directory", "before its confirm"])
@pytest.mark.parametrize("target", ["/data", "/srv/www"])
async def test_an_interrupted_claim_setup_is_continued_at_the_signed_target_never_formatted(
    claim_guest, created, stopped, target
):
    # The first run (at /data) formatted the disk and made its ext4, its directory and marker 1,
    # but its confirm never landed, so the validator still holds the volume uninitialized.
    first = _claim_volume(owner=True)
    api = _Api(
        _claim_context(),
        answers={"confirm": (503, {"detail": "unavailable"})},
        custody="owner",
    )
    with pytest.raises(RuntimeError, match="confirm refused"):
        await first.open(api, _quote)
    assert not first.mounted and not first.mapped
    data = first.mount / "data"
    inode = os.lstat(data).st_ino
    if stopped == "before its directory":
        # An earlier stop: neither the directory nor the marker was written.
        data.rmdir()
        (first.mount / ".chutes-member" / "generation").unlink()
        (first.mount / ".chutes-member").rmdir()
        inode = None
    _forget(claim_guest, created)
    geometry = {"size_gb": 50, "target": target}
    api = _Api(_claim_context(geometry=geometry))
    volume = _next_run(target)
    await volume.open(api, _quote)
    # The agent's own header is observed and opened: no format, no mkfs.
    assert api.calls[0][1]["observation"]["subsystem"] == STORAGE_UUID
    assert api.routes() == ["nonce", "key", "confirm"]
    assert ("cryptsetup", "luksFormat") not in _verbs(claim_guest)
    assert ("mkfs.ext4", "-q") not in _verbs(claim_guest)
    # A continuation may create the directory; one the first run made is kept.
    assert created == [True]
    assert sorted(os.listdir(volume.mount)) == [".chutes-member", "data"]
    if inode is not None:
        assert os.lstat(data).st_ino == inode
    assert volume.container_args() == [
        "-v",
        f"{data}:{target}:rw,nosuid,nodev,rprivate,idmap",
    ]
    confirm = api.calls[2][1]
    disk = 0 if inode is None else 1
    assert (confirm["disk_generation"], confirm["generation"]) == (disk, 1)
    assert confirm["luks_uuid"] == LUKS_UUID
    assert mv.read_generation(volume.mount) == 1
    await volume.close()


@pytest.mark.asyncio
async def test_an_interrupted_claim_setup_without_its_filesystem_is_held_never_formatted(
    claim_guest,
):
    claim_guest["fail"] = {("mkfs.ext4", "-q")}
    with pytest.raises(mv.MemberVolumeRefusal) as raised:
        await _claim_volume(owner=True).open(
            _Api(_claim_context(), custody="owner"), _quote
        )
    assert raised.value.code == "member_volume_mount"
    # The next run finds its own header but no ext4 to mount: held, never formatted again.
    claim_guest["commands"].clear()
    claim_guest["fail"] = {("mount", "-t")}
    api = _Api(_claim_context(geometry={"size_gb": 50, "target": "/srv/www"}))
    with pytest.raises(mv.MemberVolumeRefusal) as raised:
        await _next_run("/srv/www").open(api, _quote)
    assert raised.value.code == "member_volume_init_interrupted"
    assert api.routes() == ["nonce", "key", "refusal"]
    assert ("cryptsetup", "luksFormat") not in _verbs(claim_guest)
    assert ("mkfs.ext4", "-q") not in _verbs(claim_guest)
    assert _verbs(claim_guest)[-1] == ("cryptsetup", "close")
