"""The member volume of a Model-A placement: one persistent LUKS2 data disk.

A launch with the signed ``storage_mode: "member_volume"`` gets the NVMe namespace its signed
profile names, opened as LUKS2 authenticated encryption (``MEMBER_VOLUME_POLICY``) before
``podman create``: the validator freezes the open context, the agent quotes it and receives the
key route's answer, then initializes, resumes or opens the volume and confirms. Only the
profile's directories enter the container (with ``idmap`` for a container-root placement); the
agent never removes the disk's contents.

The custody decides the key source: ``chutes_escrow`` (no signed custody; the validator releases
the passphrase), ``owner`` (the owner's key, ``volume_keys``) or ``chutes_vault`` (the key
service's signed release, ``vault_release``). A blank volume is formatted only under ``owner`` or
``chutes_vault``. The confirmed custody is recorded in the peer map, where chutes-provision serves
it to the owner. The passphrase buffer is zeroed after the open; copies in the HTTP body and parsed
JSON stay in the heap, so the validator closes guest login on a boot that received a member-volume
key.
"""

from __future__ import annotations

import asyncio
import base64
import dataclasses
import fcntl
import json
import os
import re
import stat
import struct
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from loguru import logger
from chutes_guest_common import luks_policy
from chutes_guest_common.custody_crypto import canonical_sha256
from chutes_guest_common.luks_policy import STORAGE_INTEGRITY_POLICY, LuksPolicyError
from chutes_guest_common.report_data_tags import report_data_nonce

PROFILES_FILE = Path(__file__).with_name("member_volume_profiles_v1.json")
STORAGE_MODES = frozenset({"chutefs_default", "member_volume"})
MEMBER_MODE = "member_volume"
# The storage integrity policy (16 MiB on-disk header, aes-xts-plain64 + hmac(sha256),
# one argon2id keyslot, the dm-integrity journal and the tag wipe), labelled and 4096-byte only.
MEMBER_VOLUME_POLICY = dataclasses.replace(
    STORAGE_INTEGRITY_POLICY,
    label="chutes-member-data",
    sector_sizes=frozenset({4096}),
)
# The observation validates the copy without the label check, so a header of another label is
# reported as parsed (``foreign_content``), never as unparsed.
_OBSERVATION_POLICY = dataclasses.replace(MEMBER_VOLUME_POLICY, label=None)
VOLUME_ROOT = Path("/run/chutes-agent/member-volumes")
# One empty file per volume this boot formatted (guest-memory tmpfs, so a reboot forgets it): the
# custody record's ``initialized_this_boot`` holds across the placements of one boot.
INITIALIZED_THIS_BOOT_ROOT = Path("/run/chutes-agent/member-volumes-initialized")
# How an owner's key reached the guest: typed at the SSH unlock prompt or posted to /volume-key.
KEY_DELIVERIES = frozenset({"prompt", "posted"})
MAPPER_PREFIX = "chutes-member-"
MARKER_DIRECTORY = ".chutes-member"
MARKER_FILE = "generation"
MARKER_OWNER = (0, 0)
_MARKER_MAX_BYTES = 32
NONCE_PURPOSE = "member_volume_open"
CONTEXT_VERSION = 1
# A vault open asks for open context version 2: the validator adds the volume's approval key, the
# key service checks it is the key sealed into the volume and signs it into the release.
VAULT_CONTEXT_VERSION = 2
SUBSYSTEM_OFFSET = 208
SUBSYSTEM_BYTES = 48
BLKGETSIZE64 = 0x80081272
FSGETXATTR = 0x801C581F
FSSETXATTR = 0x401C5820
PROJINHERIT = 0x200
_NAMESPACE = re.compile(r"^nvme[0-9]+n[0-9]+$")
_PROFILE_KEYS = frozenset(
    {
        "size_bytes",
        "interface",
        "luks_label",
        "sector_size",
        "quota_project",
        "quota_bytes",
        "quota_inodes",
        "owner_uid",
        "owner_gid",
        "directories",
    }
)
_IDENTITY_FIELDS = (
    "luks_uuid",
    "luks_header_sha256",
    "luks_header_bytes",
    "luks_integrity",
)
OBSERVATION_FIELDS = frozenset({*_IDENTITY_FIELDS, "label", "subsystem"})
CONTEXT_FIELDS = (
    "version",
    "purpose",
    "server_id",
    "storage_uuid",
    "config_id",
    "job_id",
    "enrollment_generation",
    "placement_generation",
    "attested_spki_sha256",
    "profile_id",
    "state",
    "confirmed_generation",
    "pinned_identity",
    "observation",
)
# A claim-sized profile's twelve keys and their JSON types (an integer is never a bool).
_CLAIM_PROFILE_KEYS = {
    "interface": str,
    "luks_label": str,
    "sector_size": int,
    "quota_project": int,
    "owner_uid": int,
    "owner_gid": int,
    "directory": str,
    "size_gb_min": int,
    "size_gb_max": int,
    "quota_bytes_per_gb": int,
    "quota_inodes_per_gb": int,
    "target_reserved_roots": list,
}
# The mount target's components and bounds.
_TARGET_COMPONENT = re.compile(r"[A-Za-z0-9._-]{1,128}")
MAX_TARGET_BYTES = 255
MAX_TARGET_COMPONENTS = 16
# The signed member's two shapes (fixed profile, claim-sized profile).
_FIXED_MEMBER_KEYS = frozenset({"storage_uuid", "profile_id"})
_CLAIM_MEMBER_KEYS = frozenset({"storage_uuid", "profile_id", "size_gb", "target"})
# Custody ``owner``: the claim-sized shape plus ``custody: "owner"`` and its ``key_check`` (null
# before the first key).
OWNER_CUSTODY = "owner"
_OWNER_MEMBER_KEYS = _CLAIM_MEMBER_KEYS | {"custody", "key_check"}
_KEY_CHECK = re.compile(r"[0-9a-f]{64}")
# Custody ``chutes_vault``: the claim-sized four plus ``custody``; a null ``key_check`` is accepted.
VAULT_CUSTODY = "chutes_vault"
_VAULT_MEMBER_KEYS = _CLAIM_MEMBER_KEYS | {"custody"}
# The vault open context's guest-asserted fields, after the validator's fifteen, and the volume's
# approval key the validator adds (version 2).
VAULT_CONTEXT_FIELDS = ("recipient_key", "image_digest", "ssh_key_sha256")
VAULT_APPROVAL_KEY = "approval_key"
_APPROVAL_KEY = re.compile(r"[A-Za-z0-9_-]{43}")
# The answers (from ``nonce`` or ``key``) on which a vault open waits for its owner's approval.
APPROVAL_WAIT_CODES = frozenset(
    {
        "approval_missing",
        "image_not_approved",
        "ssh_key_not_approved",
        "approval_not_current",
    }
)
_IMAGE_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
# The custody of a volume whose launch signs no ``custody``: the validator holds the passphrase.
ESCROW_CUSTODY = "chutes_escrow"
# Where an open's passphrase came from. A blank volume is formatted only with an attested key:
# the key service's signed release or the owner's key, never the validator's escrow passphrase.
KEY_SOURCE_SERVICE = "key_service"
KEY_SOURCE_OWNER = "owner"
KEY_SOURCE_ESCROW = "escrow"
FORMAT_KEY_SOURCES = frozenset({KEY_SOURCE_SERVICE, KEY_SOURCE_OWNER})
# The claim's geometry, the context's fifteenth field.
GEOMETRY_FIELDS = frozenset({"size_gb", "target"})
# The closed refusal set (the validator's own).
REFUSAL_CODES = frozenset(
    f"member_volume_{name}"
    for name in (
        "device_absent",
        "device_ambiguous",
        "device_size",
        "device_changed",
        "already_open",
        "open_failed",
        "foreign_content",
        "init_interrupted",
        "header_policy",
        "header_identity_changed",
        "generation_stale",
        "generation_invalid",
        "directory",
        "quota",
        "mount",
        # A Chutes-managed volume: the placement's SSH key is not in the owner's approval.
        "access_not_approved",
        # A blank volume whose launch would format it with the validator's escrow passphrase.
        "escrow_refused",
    )
)


def _mark_initialized_this_boot(storage_uuid: str) -> None:
    """Record that this boot formatted ``storage_uuid`` (guest-memory tmpfs). Best effort: the
    open that formatted the volume reports ``initialized`` itself."""
    try:
        INITIALIZED_THIS_BOOT_ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
        (INITIALIZED_THIS_BOOT_ROOT / storage_uuid).touch(mode=0o600, exist_ok=True)
    except OSError as exc:
        logger.error(
            f"member volume {storage_uuid}: the format was not recorded for this boot: {exc}"
        )


class MemberVolumeRefusal(RuntimeError):
    """A typed refusal: only ``code`` (a fixed refusal code) leaves the guest."""

    def __init__(self, code: str):
        if code not in REFUSAL_CODES:
            raise ValueError(f"unknown member-volume refusal {code!r}")
        self.code = code
        super().__init__(f"member volume refused: {code}")


# ------------------------------------------------------------------------- profile and claim


def load_profile(profile_id: str, path: Path = PROFILES_FILE) -> dict:
    """The signed profile. Unknown or malformed refuses."""
    document = json.loads(Path(path).read_text("utf-8"))
    if document.get("version") != 1 or not isinstance(document.get("profiles"), dict):
        raise RuntimeError("member-volume profile set is malformed")
    profile = document["profiles"].get(profile_id)
    if not isinstance(profile, dict) or set(profile) != _PROFILE_KEYS:
        raise RuntimeError(f"unknown member-volume profile {profile_id!r}")
    integers = [
        key
        for key in _PROFILE_KEYS
        if key not in {"interface", "luks_label", "directories"}
    ]
    if any(type(profile[key]) is not int or profile[key] < 0 for key in integers):
        raise RuntimeError("member-volume profile carries a non-integer size")
    if (
        profile["interface"] != "NVME"
        or profile["luks_label"] != MEMBER_VOLUME_POLICY.label
        or profile["sector_size"] not in MEMBER_VOLUME_POLICY.sector_sizes
    ):
        raise RuntimeError(
            "member-volume profile does not match the member-volume policy"
        )
    directories = profile["directories"]
    names = [entry.get("name") for entry in directories if isinstance(entry, dict)]
    if (
        not directories
        or len(names) != len(directories)
        or len(set(names)) != len(names)
        or any(set(entry) != {"name", "target"} for entry in directories)
        or any(not re.fullmatch(r"[a-z][a-z0-9-]{0,31}", name) for name in names)
        or any(not str(entry["target"]).startswith("/app/") for entry in directories)
    ):
        raise RuntimeError("member-volume profile directories are malformed")
    return profile


def claim_target_allowed(target: Any, reserved_roots) -> bool:
    """An absolute path of 1 to 16 components, each ``[A-Za-z0-9._-]{1,128}`` and
    neither ``.`` nor ``..``, at most 255 bytes, whose first component is not reserved.
    """
    if not isinstance(target, str) or not target.startswith("/"):
        return False
    parts = target[1:].split("/")
    return (
        len(parts) <= MAX_TARGET_COMPONENTS
        and all(
            part not in (".", "..") and _TARGET_COMPONENT.fullmatch(part)
            for part in parts
        )
        # Every component is ASCII by now, so the length is the byte length.
        and len(target) <= MAX_TARGET_BYTES
        and parts[0] not in reserved_roots
    )


def _claim_profiles(document: Any) -> dict:
    """The ``claim_profiles`` of the profile set, every one checked: anything malformed
    refuses the whole file (fail closed)."""
    if (
        not isinstance(document, dict)
        or document.get("version") != 1
        or not isinstance(document.get("profiles"), dict)
    ):
        raise RuntimeError("member-volume profile set is malformed")
    claims = document.get("claim_profiles", {})
    if not isinstance(claims, dict):
        raise RuntimeError("member-volume claim profiles are malformed")
    for claim_id, claim in claims.items():
        if (
            claim_id in document["profiles"]
            or not isinstance(claim, dict)
            or set(claim) != set(_CLAIM_PROFILE_KEYS)
            or any(
                type(claim[key]) is not kind
                for key, kind in _CLAIM_PROFILE_KEYS.items()
            )
            or not 1 <= claim["size_gb_min"] <= claim["size_gb_max"]
            or not 0 < claim["quota_bytes_per_gb"] < 1 << 30
            or claim["quota_inodes_per_gb"] <= 0
            or not re.fullmatch(r"[a-z][a-z0-9-]{0,31}", claim["directory"])
            or not claim["target_reserved_roots"]
            or any(
                type(root) is not str or not _TARGET_COMPONENT.fullmatch(root)
                for root in claim["target_reserved_roots"]
            )
        ):
            raise RuntimeError(f"member-volume claim profile {claim_id!r} is malformed")
    return claims


def load_claim_profile(
    profile_id: str, size_gb: Any, target: Any, path: Path = PROFILES_FILE
) -> dict:
    """The effective profile of a claim-sized profile for one signed claim. Refuses an unknown id,
    a ``size_gb`` outside the profile's bounds (a ``bool`` included), a refused target and a profile
    outside the member-volume policy."""
    claims = _claim_profiles(json.loads(Path(path).read_text("utf-8")))
    claim = claims.get(profile_id) if isinstance(profile_id, str) else None
    if claim is None:
        raise RuntimeError(f"unknown member-volume claim profile {profile_id!r}")
    if (
        type(size_gb) is not int
        or not claim["size_gb_min"] <= size_gb <= claim["size_gb_max"]
    ):
        raise RuntimeError("member-volume claim size is outside its profile's bounds")
    if not claim_target_allowed(target, claim["target_reserved_roots"]):
        raise RuntimeError("member-volume claim target is refused")
    profile = {
        "size_bytes": size_gb << 30,
        "interface": claim["interface"],
        "luks_label": claim["luks_label"],
        "sector_size": claim["sector_size"],
        "quota_project": claim["quota_project"],
        "quota_bytes": size_gb * claim["quota_bytes_per_gb"],
        "quota_inodes": size_gb * claim["quota_inodes_per_gb"],
        "owner_uid": claim["owner_uid"],
        "owner_gid": claim["owner_gid"],
        "directories": [{"name": claim["directory"], "target": target}],
    }
    if (
        any(
            profile[key] < 0
            for key in ("sector_size", "quota_project", "owner_uid", "owner_gid")
        )
        or profile["interface"] != "NVME"
        or profile["luks_label"] != MEMBER_VOLUME_POLICY.label
        or profile["sector_size"] not in MEMBER_VOLUME_POLICY.sector_sizes
    ):
        raise RuntimeError(
            "member-volume profile does not match the member-volume policy"
        )
    return profile


def _canonical_uuid(value: Any) -> bool:
    try:
        return isinstance(value, str) and str(uuid.UUID(value)) == value
    except ValueError:
        return False


def signed_storage(payload: dict) -> tuple[str, Optional[dict]]:
    """The signed launch's storage mode (required on a CPU agent): ``chutefs_default``
    with ``member_volume`` null, or ``member_volume`` with ``{storage_uuid, profile_id}`` of a
    known fixed profile or ``{storage_uuid, profile_id, size_gb, target}`` of a claim-sized one,
    no default volume and no storage-session exchange. Any other shape refuses.
    """
    if "storage_mode" not in payload or "member_volume" not in payload:
        raise RuntimeError("Signed launch carries no storage mode")
    mode = payload["storage_mode"]
    member = payload["member_volume"]
    if mode not in STORAGE_MODES:
        raise RuntimeError("Signed launch names an unknown storage mode")
    if mode != MEMBER_MODE:
        if member is not None:
            raise RuntimeError(
                "Signed launch names a member volume outside member mode"
            )
        return mode, None
    if (
        not isinstance(member, dict)
        or set(member)
        not in (
            _FIXED_MEMBER_KEYS,
            _CLAIM_MEMBER_KEYS,
            _OWNER_MEMBER_KEYS,
            _VAULT_MEMBER_KEYS,
        )
        or not _canonical_uuid(member["storage_uuid"])
        or not isinstance(member["profile_id"], str)
    ):
        raise RuntimeError("Signed launch's member volume is malformed")
    vault = member.get("custody") == VAULT_CUSTODY
    if vault and member.get("key_check") is not None:
        raise RuntimeError("Signed launch's Chutes-managed member volume is malformed")
    if set(member) == _VAULT_MEMBER_KEYS and not vault:
        raise RuntimeError("Signed launch's member volume is malformed (custody)")
    owner = set(member) == _OWNER_MEMBER_KEYS and not vault
    if owner and (
        member["custody"] != OWNER_CUSTODY
        or not (
            member["key_check"] is None
            or (isinstance(member["key_check"], str) and _KEY_CHECK.fullmatch(member["key_check"]))
        )
    ):
        raise RuntimeError("Signed launch's owner-held member volume is malformed")
    claim_sized = set(member) in (
        _CLAIM_MEMBER_KEYS,
        _OWNER_MEMBER_KEYS,
        _VAULT_MEMBER_KEYS,
    )
    if claim_sized:
        load_claim_profile(member["profile_id"], member["size_gb"], member["target"])
    else:
        load_profile(member["profile_id"])
    if (
        payload.get("default_volume_id") is not None
        or payload.get("storage_session_exchange_allowed") is not False
    ):
        raise RuntimeError("A member-volume launch carries default storage")
    signed = {
        "storage_uuid": member["storage_uuid"],
        "profile_id": member["profile_id"],
    }
    if claim_sized:
        signed.update(size_gb=member["size_gb"], target=member["target"])
    if owner:
        signed.update(custody=OWNER_CUSTODY, key_check=member["key_check"])
    if vault:
        signed.update(custody=VAULT_CUSTODY)
    return mode, signed


# ------------------------------------------------------------------------- discovery


@dataclass
class PinnedDevice:
    """One whole NVMe namespace, opened once; cryptsetup gets ``/proc/self/fd/<fd>``."""

    name: str
    fd: int
    rdev: int
    size: int
    # How the capacity is read (``BLKGETSIZE64`` on the pinned fd; a test's stand-in).
    size_of: Optional[Callable[[int], int]] = field(
        default=None, repr=False, compare=False
    )

    @property
    def path(self) -> str:
        return f"/proc/self/fd/{self.fd}"

    def recheck(self) -> None:
        """The pinned fd still names the same block device (``st_rdev``) and, once discovery
        captured it, the same capacity: a geometry change (or a failed
        read of it) refuses ``member_volume_device_changed`` before any format or open.
        """
        try:
            info = os.fstat(self.fd)
        except OSError as exc:
            raise MemberVolumeRefusal("member_volume_device_changed") from exc
        if not stat.S_ISBLK(info.st_mode) or info.st_rdev != self.rdev:
            raise MemberVolumeRefusal("member_volume_device_changed")
        if self.size:
            try:
                size = (self.size_of or _block_size)(self.fd)
            except OSError as exc:
                raise MemberVolumeRefusal("member_volume_device_changed") from exc
            if size != self.size:
                raise MemberVolumeRefusal("member_volume_device_changed")

    def close(self) -> None:
        if self.fd >= 0:
            try:
                os.close(self.fd)
            finally:
                self.fd = -1


def _sysfs_device(entry: Path) -> int:
    major, minor = (
        int(part) for part in (entry / "dev").read_text().strip().split(":")
    )
    return os.makedev(major, minor)


def _mounted_devices(mountinfo: Path) -> set[int]:
    devices = set()
    for line in Path(mountinfo).read_text().splitlines():
        fields = line.split()
        if len(fields) > 2 and ":" in fields[2]:
            major, minor = fields[2].split(":", 1)
            devices.add(os.makedev(int(major), int(minor)))
    return devices


def _block_size(fd: int) -> int:
    return struct.unpack("Q", fcntl.ioctl(fd, BLKGETSIZE64, bytes(8)))[0]


def candidates(
    sys_block: Path = Path("/sys/class/block"),
    mountinfo: Path = Path("/proc/self/mountinfo"),
    root_device: Optional[int] = None,
) -> list[tuple[str, int]]:
    """Whole NVMe namespaces (no ``partition`` attribute) with no partitions, no holders,
    not mounted and not the root filesystem's device."""
    root = os.stat("/").st_dev if root_device is None else root_device
    mounted = _mounted_devices(mountinfo)
    found = []
    for entry in sorted(Path(sys_block).glob("nvme*n*")):
        if not _NAMESPACE.fullmatch(entry.name) or (entry / "partition").exists():
            continue
        if any(
            (child / "partition").exists()
            for child in entry.iterdir()
            if child.is_dir()
        ):
            continue
        holders = entry / "holders"
        if holders.is_dir() and any(holders.iterdir()):
            continue
        device = _sysfs_device(entry)
        if device == root or device in mounted:
            continue
        found.append((entry.name, device))
    return found


INTEGRITY_SUFFIX = "_dif"


def _member_mapping_names(mapper_root: Path) -> list[tuple[str, bool]]:
    """``(storage_uuid, inner)`` for every ``chutes-member-<uuid>`` crypt mapping (``inner``
    False) and every ``chutes-member-<uuid>_dif`` dm-integrity target under one (True).
    """
    try:
        names = sorted(os.listdir(mapper_root))
    except FileNotFoundError:
        return []
    found = []
    for name in names:
        if not name.startswith(MAPPER_PREFIX):
            continue
        rest = name.removeprefix(MAPPER_PREFIX)
        inner = rest.endswith(INTEGRITY_SUFFIX)
        storage_uuid = rest.removesuffix(INTEGRITY_SUFFIX) if inner else rest
        if _canonical_uuid(storage_uuid):
            found.append((storage_uuid, inner))
    return found


def open_mappings(mapper_root: Path = Path("/dev/mapper")) -> list[str]:
    """The storage uuids of every ``chutes-member-<uuid>`` crypt mapping (the outer target that
    ``cryptsetup close`` removes together with its ``_dif`` target)."""
    return [uuid_ for uuid_, inner in _member_mapping_names(mapper_root) if not inner]


def integrity_mappings(mapper_root: Path = Path("/dev/mapper")) -> list[str]:
    """The storage uuids of every ``chutes-member-<uuid>_dif`` dm-integrity target."""
    return [uuid_ for uuid_, inner in _member_mapping_names(mapper_root) if inner]


def member_mappings(mapper_root: Path = Path("/dev/mapper")) -> list[str]:
    """Every storage uuid with any member mapping left, outer or inner (the stop's residue): an
    interrupted open or close can leave the ``_dif`` target without its crypt target, and that
    is an open volume, never proof of absence."""
    return sorted({uuid_ for uuid_, _inner in _member_mapping_names(mapper_root)})


def discover(
    profile: dict,
    *,
    sys_block: Path = Path("/sys/class/block"),
    dev_root: Path = Path("/dev"),
    mountinfo: Path = Path("/proc/self/mountinfo"),
    mapper_root: Path = Path("/dev/mapper"),
    root_device: Optional[int] = None,
    size_of=_block_size,
) -> PinnedDevice:
    """Exactly one candidate of the profile's size, opened ``O_RDWR|O_NOFOLLOW|O_NONBLOCK``
    (not ``O_EXCL``, which would block device-mapper's claim) and pinned by ``st_rdev``.
    """
    if member_mappings(mapper_root):
        raise MemberVolumeRefusal("member_volume_already_open")
    found = candidates(sys_block, mountinfo, root_device)
    if not found:
        raise MemberVolumeRefusal("member_volume_device_absent")
    if len(found) > 1:
        raise MemberVolumeRefusal("member_volume_device_ambiguous")
    name, device = found[0]
    directory = os.open(
        dev_root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    )
    try:
        fd = os.open(
            name,
            os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC,
            dir_fd=directory,
        )
    except OSError as exc:
        raise MemberVolumeRefusal("member_volume_device_changed") from exc
    finally:
        os.close(directory)
    pinned = PinnedDevice(name=name, fd=fd, rdev=device, size=0, size_of=size_of)
    try:
        pinned.recheck()
        try:
            pinned.size = size_of(fd)
        except OSError as exc:
            raise MemberVolumeRefusal("member_volume_device_changed") from exc
    except BaseException:
        pinned.close()
        raise
    if pinned.size != profile["size_bytes"]:
        pinned.close()
        raise MemberVolumeRefusal("member_volume_device_size")
    return pinned


# ------------------------------------------------------------------------- header observation


async def command(argv, secret=None, *, pass_fds=()) -> bytes:
    """One child process; ``secret`` (a bytearray) is written to its stdin, never argv or env."""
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
    out, _err = await process.communicate(bytes(secret) if secret is not None else None)
    if process.returncode:
        raise RuntimeError(f"{argv[0]} {argv[1] if len(argv) > 1 else ''} failed")
    return out


def read_region(device: PinnedDevice) -> bytes:
    """The whole header region (``expected_offset`` bytes) in one pass over the pinned fd."""
    length = MEMBER_VOLUME_POLICY.expected_offset
    region = bytearray()
    while len(region) < length:
        chunk = os.pread(device.fd, length - len(region), len(region))
        if not chunk:
            break
        region += chunk
    if len(region) != length:
        raise MemberVolumeRefusal("member_volume_device_size")
    return bytes(region)


def subsystem_of(region: bytes) -> str:
    raw = region[SUBSYSTEM_OFFSET : SUBSYSTEM_OFFSET + SUBSYSTEM_BYTES].split(b"\0", 1)[
        0
    ]
    try:
        return raw.decode("ascii")
    except UnicodeDecodeError:
        return ""


async def inspect(region: bytes, policy) -> luks_policy.HeaderCopy:
    """A memory copy of the region validated under ``policy`` by ``luksDump`` of the copy."""
    copy = luks_policy.HeaderCopy.from_region(region, policy)
    try:
        dump = await command(luks_policy.dump_argv(copy), pass_fds=(copy.memfd,))
        copy.validate(json.loads(dump))
    except BaseException:
        copy.close()
        raise
    return copy


def _identity(copy: luks_policy.HeaderCopy) -> dict:
    facts = copy.facts
    return {
        "luks_uuid": facts.luks_uuid,
        "luks_header_sha256": facts.header_sha256,
        "luks_header_bytes": facts.header_bytes,
        "luks_integrity": luks_policy.integrity_wire_value(facts),
    }


async def observe(region: bytes) -> Optional[dict]:
    """``None`` for an all-zero region, the parsed identity with label and subsystem, or
    ``{"unparsed": true}``."""
    if region == bytes(len(region)):
        return None
    try:
        copy = await inspect(region, _OBSERVATION_POLICY)
    except (LuksPolicyError, RuntimeError, ValueError):
        return {"unparsed": True}
    try:
        return {
            **_identity(copy),
            "label": copy.binary.label,
            "subsystem": subsystem_of(region),
        }
    finally:
        copy.close()


def observation_refusal(context: dict, observation: Optional[dict]) -> Optional[str]:
    """The agent's own consistency check (mirroring the validator's): ``uninitialized`` admits
    ``None`` and an own parsed header (this label and ``subsystem == storage_uuid``); ``ready``
    admits only a header equal to the pinned identity."""
    state = context.get("state")
    if observation is None:
        return (
            None
            if state == "uninitialized"
            else "member_volume_header_identity_changed"
        )
    if observation == {"unparsed": True} or set(observation) != OBSERVATION_FIELDS:
        return "member_volume_foreign_content"
    if observation["label"] != MEMBER_VOLUME_POLICY.label or observation[
        "subsystem"
    ] != context.get("storage_uuid"):
        return "member_volume_foreign_content"
    if state == "ready":
        if {key: observation[key] for key in _IDENTITY_FIELDS} != context.get(
            "pinned_identity"
        ):
            return "member_volume_header_identity_changed"
        return None
    if state == "uninitialized":
        return None
    return "member_volume_foreign_content"


# ------------------------------------------------------------------------- the filesystem


def read_generation(mount: Path) -> int:
    """The marker in ``<mount>/.chutes-member/generation``: absent means 0; malformed refuses."""
    directory = Path(mount) / MARKER_DIRECTORY
    try:
        info = os.lstat(directory)
    except FileNotFoundError:
        return 0
    if not stat.S_ISDIR(info.st_mode) or (info.st_uid, info.st_gid) != MARKER_OWNER:
        raise MemberVolumeRefusal("member_volume_generation_invalid")
    try:
        fd = os.open(
            directory / MARKER_FILE, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC
        )
    except FileNotFoundError:
        return 0
    except OSError as exc:
        raise MemberVolumeRefusal("member_volume_generation_invalid") from exc
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise MemberVolumeRefusal("member_volume_generation_invalid")
        raw = os.read(fd, _MARKER_MAX_BYTES + 1)
    finally:
        os.close(fd)
    text = raw.decode("ascii", errors="replace").strip()
    if len(raw) > _MARKER_MAX_BYTES or not re.fullmatch(r"[0-9]+", text):
        raise MemberVolumeRefusal("member_volume_generation_invalid")
    return int(text)


def check_generation(disk: int, confirmed: int) -> None:
    """The floor: the marker is ``C`` or ``C+1``, checked before it is advanced."""
    if disk < confirmed:
        raise MemberVolumeRefusal("member_volume_generation_stale")
    if disk > confirmed + 1:
        raise MemberVolumeRefusal("member_volume_generation_invalid")


def _fsync(fd: int) -> None:
    os.fsync(fd)


def write_generation(mount: Path, value: int) -> None:
    """Temporary file, fsync, rename, directory fsync (as ``chutes_vm_guest.mounts`` writes its marker)."""
    directory = Path(mount) / MARKER_DIRECTORY
    if not directory.exists():
        os.mkdir(directory, 0o700)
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


def _chown(fd: int, uid: int, gid: int) -> None:
    os.fchown(fd, uid, gid)


def _reown_top(root: int, name: str, uid: int, gid: int) -> None:
    """Re-own one profile directory's top inode: an ``O_NOFOLLOW`` directory descriptor,
    nothing below it."""
    try:
        fd = os.open(
            name,
            os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
            dir_fd=root,
        )
    except OSError as exc:
        raise MemberVolumeRefusal("member_volume_directory") from exc
    try:
        if not stat.S_ISDIR(os.fstat(fd).st_mode):
            raise MemberVolumeRefusal("member_volume_directory")
        _chown(fd, uid, gid)
    except OSError as exc:
        raise MemberVolumeRefusal("member_volume_directory") from exc
    finally:
        os.close(fd)
    logger.warning(f"member volume directory {name} re-owned to {uid}:{gid}")


def ensure_directories(mount: Path, profile: dict, *, create: bool) -> None:
    """The marker directory (root, 0700) and the profile's directories (owner, 0700), created with
    ``O_NOFOLLOW`` when ``create``; an existing one must be a real directory. The marker must be
    root's; a profile directory of another owner (a container-root placement chowned it)
    has its top inode re-owned through an ``O_NOFOLLOW`` descriptor. Never a tree walk.
    """
    root = os.open(mount, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        wanted = [(MARKER_DIRECTORY, *MARKER_OWNER)] + [
            (entry["name"], profile["owner_uid"], profile["owner_gid"])
            for entry in profile["directories"]
        ]
        for name, uid, gid in wanted:
            try:
                info = os.lstat(name, dir_fd=root)
            except FileNotFoundError:
                if not create:
                    if name == MARKER_DIRECTORY:
                        continue
                    raise MemberVolumeRefusal("member_volume_directory") from None
                os.mkdir(name, 0o700, dir_fd=root)
                fd = os.open(
                    name,
                    os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
                    dir_fd=root,
                )
                try:
                    _chown(fd, uid, gid)
                    os.fchmod(fd, 0o700)
                finally:
                    os.close(fd)
                continue
            if not stat.S_ISDIR(info.st_mode):
                raise MemberVolumeRefusal("member_volume_directory")
            if (info.st_uid, info.st_gid) == (uid, gid):
                continue
            if name == MARKER_DIRECTORY:
                raise MemberVolumeRefusal("member_volume_directory")
            _reown_top(root, name, uid, gid)
    finally:
        os.close(root)


def project_of(fd: int) -> tuple[int, int]:
    raw = bytearray(28)
    fcntl.ioctl(fd, FSGETXATTR, raw, True)
    flags, _extsize, _nextents, project, _cow = struct.unpack("=IIIII", raw[:20])
    return flags, project


def set_project(fd: int, project: int) -> None:
    raw = bytearray(28)
    fcntl.ioctl(fd, FSGETXATTR, raw, True)
    flags, extsize, nextents, _old, cow = struct.unpack("=IIIII", raw[:20])
    fcntl.ioctl(
        fd,
        FSSETXATTR,
        struct.pack(
            "=IIIII8s", flags | PROJINHERIT, extsize, nextents, project, cow, bytes(8)
        ),
    )


def install_quota(mount: Path, profile: dict, *, quota_factory=None) -> None:
    """Each profile root's project id and ``PROJINHERIT`` (one inode each, never a walk) and the
    project's limits, re-set when they differ."""
    project = profile["quota_project"]
    try:
        for entry in profile["directories"]:
            fd = os.open(
                Path(mount) / entry["name"],
                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
            )
            try:
                flags, current = project_of(fd)
                if current != project or not flags & PROJINHERIT:
                    set_project(fd, project)
            finally:
                os.close(fd)
        if quota_factory is None:
            from chutes_agent.runtime_resources import ProjectQuota as quota_factory
        quota = quota_factory(mount)
        installed = quota.read(project)
        limit = (profile["quota_bytes"] + 1023) // 1024 * 1024
        if (
            installed["limit_bytes"] != limit
            or installed["inode_limit"] != profile["quota_inodes"]
        ):
            quota.set_limit(project, profile["quota_bytes"], profile["quota_inodes"])
    except MemberVolumeRefusal:
        raise
    except (OSError, RuntimeError) as exc:
        raise MemberVolumeRefusal("member_volume_quota") from exc


# ------------------------------------------------------------------------- the validator routes


class MemberVolumeApi:
    """The four agent routes under ``/servers/model-a/{server_id}/member-volume/`` with the VM's
    own attested key (mTLS); a response body is never logged."""

    def __init__(self, config, server_id: str):
        self.config = config
        self.server_id = server_id

    async def _post(self, route: str, body: dict) -> tuple[int, Any]:
        from urllib.parse import quote as urlquote

        import httpx
        from chutes_agent.registration import _build_verify, _read_file

        api_url = (self.config.api_url or "").strip().rstrip("/")
        if not api_url:
            raise RuntimeError("CHUTES_API_URL is required for a member volume")
        headers = {}
        if self.config.send_client_cert_header:
            headers["X-Client-Cert"] = urlquote(_read_file(self.config.cert_path))
        async with httpx.AsyncClient(
            base_url=api_url, verify=_build_verify(self.config), timeout=60.0
        ) as client:
            response = await client.post(
                f"/servers/model-a/{self.server_id}/member-volume/{route}",
                json=body,
                headers=headers,
            )
        try:
            payload = response.json()
        except ValueError:
            payload = None
        return response.status_code, payload

    async def nonce(self, body: dict):
        return await self._post("nonce", body)

    async def key(self, body: dict):
        return await self._post("key", body)

    async def confirm(self, body: dict):
        return await self._post("confirm", body)

    async def refusal(self, body: dict):
        return await self._post("refusal", body)


async def luks_quote(config, nonce: str, context_sha256: str) -> dict:
    """The key route's evidence: the quote over ``report_data_nonce("luks", nonce,
    context_sha256) || sha256(SPKI)`` and, on GCP SEV-SNP, the vTPM quote over the same slot.
    """
    from chutes_agent.registration import _maybe_vtpm_quote

    from chutes_guest_services.providers.base import detect_tee_type, get_quote_provider

    from chutes_agent.runtime_events_agent import request_log
    from chutes_guest_common.runtime_event_log import frozen_log

    tee_type = detect_tee_type()
    if tee_type not in ("sev-snp", "tdx"):
        raise RuntimeError("A member volume needs a SEV-SNP or TDX guest")
    slot = report_data_nonce("luks", nonce, context_sha256)
    provider = get_quote_provider(tee_type)
    # Runtime events: the log replays exactly to the register in these quotes.
    async with frozen_log() as runtime_events:
        quote = await provider.get_quote(slot, cert_path=config.cert_path)
        chain = getattr(provider, "last_cert_chain", None)
        vtpm = await _maybe_vtpm_quote(tee_type, slot, config.cert_path)
    body = {
        "nonce": nonce,
        "quote": base64.b64encode(quote).decode("ascii"),
        "tee_type": tee_type,
    }
    if chain:
        body["snp_cert_chain"] = base64.b64encode(chain).decode("ascii")
    if vtpm:
        body["vtpm_quote"] = vtpm
    runtime_events = request_log(runtime_events)
    if runtime_events is not None:
        body["runtime_events"] = runtime_events
    return body


def _refusal_code(payload: Any) -> Optional[str]:
    detail = payload.get("detail") if isinstance(payload, dict) else None
    code = detail.get("code") if isinstance(detail, dict) else None
    return code if code in REFUSAL_CODES else None


def _approval_code(payload: Any) -> Optional[str]:
    """A wait code of the owner's approval: the validator's 409 ``{"detail": {"detail", "code"}}``
    (its fast path or the key service's refusal passed through), or a bare ``{"code"}``.
    """
    if not isinstance(payload, dict):
        return None
    detail = payload.get("detail")
    code = detail.get("code") if isinstance(detail, dict) else payload.get("code")
    return code if code in APPROVAL_WAIT_CODES else None


def _same_geometry(value: Any, geometry: dict) -> bool:
    """The context's ``geometry`` is exactly the signed ``{size_gb, target}`` (the
    size an ``int``, never a ``bool`` or a float of the same value)."""
    return (
        isinstance(value, dict)
        and set(value) == GEOMETRY_FIELDS
        and type(value["size_gb"]) is int
        and type(value["target"]) is str
        and value == geometry
    )


# ------------------------------------------------------------------------- one open volume


@dataclass
class MemberVolume:
    """One member volume of one placement: opened and confirmed before the container exists."""

    storage_uuid: str
    profile_id: str
    config_id: str
    server_id: str
    spki_sha256: str
    profile: dict = field(default_factory=dict)
    device: Optional[PinnedDevice] = None
    copy: Optional[luks_policy.HeaderCopy] = None
    lease_id: Optional[str] = None
    identity: Optional[dict] = None
    generation: Optional[int] = None
    mapped: bool = False
    mounted: bool = False
    # A container-root placement's binds are idmapped.
    idmap: bool = False
    # A claim-sized profile's signed ``{size_gb, target}``; None for a
    # fixed profile.
    geometry: Optional[dict] = None
    # Custody ``owner``: the signed ``key_check`` (None before the first key) and
    # ``key_wait(volume, key_check) -> (K, key_check)``.
    custody: Optional[str] = None
    key_check: Optional[str] = None
    key_wait: Optional[Callable] = field(default=None, repr=False)
    # Custody ``chutes_vault``: the measured release key, the image digest, ``installed_ssh_key()``,
    # ``pin_access(pins, policy_id)`` and ``approval_wait(volume, code, asserted)``, which returns to
    # retry the open and raises when the wait ends.
    vault_key: Optional[str] = field(default=None, repr=False)
    image_digest: Optional[str] = None
    installed_ssh_key: Optional[Callable] = field(default=None, repr=False)
    pin_access: Optional[Callable] = field(default=None, repr=False)
    approval_wait: Optional[Callable] = field(default=None, repr=False)
    # From the key service's verified release of this open (``chutes_vault`` only): the approval's
    # sequence and hash, the service key's ``kid`` and the volume's approval key it names.
    approval_sequence: Optional[int] = None
    approval_sha256: Optional[str] = None
    vault_kid: Optional[str] = None
    approval_key: Optional[str] = None
    # Whether this open formatted the disk (it was blank).
    initialized: bool = False
    # Custody ``owner``: how the owner's key arrived (``prompt`` or ``posted``), set by ``key_wait``'s
    # caller; None before the key arrived.
    key_delivery: Optional[str] = None
    # ``on_release(path)``: awaited when the validator (``validator``) or the key service
    # (``key-vault``) released this open's key, before the key is used (runtime events); an owner's
    # key is recorded by its ``key_wait``.
    on_release: Optional[Callable] = field(default=None, repr=False)
    _context: dict = field(default_factory=dict, repr=False)
    _asserted: dict = field(default_factory=dict, repr=False)
    _recipient: Any = field(default=None, repr=False)
    # Where this open's passphrase came from (``KEY_SOURCE_*``); None before the key arrived.
    _key_source: Optional[str] = field(default=None, repr=False)

    @property
    def vault(self) -> bool:
        return self.custody == VAULT_CUSTODY

    @property
    def owner_held(self) -> bool:
        return self.custody == OWNER_CUSTODY

    @property
    def mapper(self) -> str:
        return MAPPER_PREFIX + self.storage_uuid

    @property
    def root(self) -> Path:
        return VOLUME_ROOT / self.storage_uuid

    @property
    def mount(self) -> Path:
        return self.root / "data"

    def container_args(self) -> list[str]:
        """Per profile directory, a bind with no ``U`` and no ``z``; nothing else enters. A
        container-root placement's binds add ``idmap`` (module docstring)."""
        options = "rw,nosuid,nodev,rprivate" + (",idmap" if self.idmap else "")
        args = []
        for entry in self.profile["directories"]:
            args += [
                "-v",
                f"{self.mount}/{entry['name']}:{entry['target']}:{options}",
            ]
        return args

    def evidence(self) -> dict:
        """The deploy ACK's ``member_volume``."""
        if not self.mounted or self.identity is None:
            raise RuntimeError("The member volume is not mounted")
        return {
            "storage_uuid": self.storage_uuid,
            "lease_id": self.lease_id,
            "luks_uuid": self.identity["luks_uuid"],
            "luks_header_sha256": self.identity["luks_header_sha256"],
            "generation": self.generation,
            "quota_bytes": self.profile["quota_bytes"],
            "mounted": True,
        }

    def initialized_this_boot(self) -> bool:
        """Whether this boot formatted the volume: this open, or an earlier placement's open."""
        return self.initialized or (INITIALIZED_THIS_BOOT_ROOT / self.storage_uuid).exists()

    def custody_record(self) -> dict:
        """The custody this guest attests for the confirmed volume: ``{storage_uuid, custody,
        initialized, kid, approval_sha256, approval_sequence, approval_key, key_check,
        initialized_this_boot, key_source}``. ``kid`` and the approval fields are null unless
        ``chutes_vault``. ``key_check`` (the check the owner's key matched) and ``key_source``
        (``prompt`` or ``posted``: how the owner's key arrived) are null unless ``owner``.
        ``initialized_this_boot`` says whether this boot formatted the volume. The custody must
        match the passphrase's source."""
        if not self.mounted or self.generation is None:
            raise RuntimeError("The member volume is not open and confirmed")
        custody, source = {
            VAULT_CUSTODY: (VAULT_CUSTODY, KEY_SOURCE_SERVICE),
            OWNER_CUSTODY: (OWNER_CUSTODY, KEY_SOURCE_OWNER),
            None: (ESCROW_CUSTODY, KEY_SOURCE_ESCROW),
        }.get(self.custody, (None, None))
        if custody is None or self._key_source != source:
            raise RuntimeError("The member volume's key source is not its custody's")
        vault = custody == VAULT_CUSTODY
        owner = custody == OWNER_CUSTODY
        if owner and (
            self.key_delivery not in KEY_DELIVERIES
            or not (isinstance(self.key_check, str) and _KEY_CHECK.fullmatch(self.key_check))
        ):
            raise RuntimeError("The owner's key arrived without its check or delivery path")
        return {
            "storage_uuid": self.storage_uuid,
            "custody": custody,
            "initialized": self.initialized,
            "kid": self.vault_kid if vault else None,
            "approval_sha256": self.approval_sha256 if vault else None,
            "approval_sequence": self.approval_sequence if vault else None,
            "approval_key": self.approval_key if vault else None,
            "key_check": self.key_check if owner else None,
            "initialized_this_boot": self.initialized_this_boot(),
            "key_source": self.key_delivery if owner else None,
        }

    def member_volume_key(self) -> Optional[dict]:
        """``{storage_uuid, key_check, initialized_this_boot, key_source}`` of an open owner-held
        volume (the runtime statement's ``member_volume_key``); None for another custody or a
        volume that is not open and confirmed."""
        if not self.owner_held or not self.mounted or self.generation is None:
            return None
        record = self.custody_record()
        return {
            name: record[name]
            for name in ("storage_uuid", "key_check", "initialized_this_boot", "key_source")
        }

    async def open(self, api, quote) -> None:
        """Discover, release, initialize or open, fence, confirm. A refusal is reported and
        raised; any failure leaves the volume closed. A claim-sized profile's effective profile
        comes from the signed geometry; a fixed one is ``load_profile``'s. A vault
        volume without its measured inputs touches nothing."""
        if self.vault:
            self._check_vault_inputs()
        if self.geometry is None:
            self.profile = load_profile(self.profile_id)
        elif isinstance(self.geometry, dict) and set(self.geometry) == GEOMETRY_FIELDS:
            self.profile = load_claim_profile(
                self.profile_id, self.geometry["size_gb"], self.geometry["target"]
            )
        else:
            raise RuntimeError("member volume geometry is malformed")
        try:
            await self._open(api, quote)
        except MemberVolumeRefusal as refused:
            await self._report(api, refused.code)
            await self._close_quietly()
            raise
        except BaseException:
            await self._close_quietly()
            raise

    async def _close_quietly(self) -> None:
        try:
            await self.close()
        except Exception as exc:  # noqa: BLE001 - the stop's residue proof reports it
            logger.error(f"member volume {self.storage_uuid} did not close: {exc}")

    async def _report(self, api, code: str) -> None:
        try:
            status, _payload = await api.refusal(
                {
                    "lease_id": self.lease_id,
                    "storage_uuid": self.storage_uuid,
                    "code": code,
                }
            )
            if status != 200:
                logger.error(
                    f"member volume refusal {code} was not recorded (HTTP {status})"
                )
        except Exception as exc:  # noqa: BLE001 - the deploy fails either way
            logger.error(
                f"member volume refusal {code} was not recorded: {type(exc).__name__}"
            )

    async def _open(self, api, quote) -> None:
        self._key_source = None
        self.initialized = False
        self.vault_kid = self.approval_sha256 = self.approval_sequence = None
        self.approval_key = None
        self.device = discover(self.profile)
        region = read_region(self.device)
        observation = await observe(region)
        if observation is None and not (self.vault or self.owner_held):
            # A blank volume needs an attested key; refused before ``nonce``, so no key is leased.
            raise MemberVolumeRefusal("member_volume_escrow_refused")
        while True:
            body = {
                "config_id": self.config_id,
                "storage_uuid": self.storage_uuid,
                "observation": observation,
            }
            if self.vault:
                body.update(await self._assert_open())
                body["context_version"] = VAULT_CONTEXT_VERSION
            status, answer = await api.nonce(body)
            if status != 200:
                code = _refusal_code(answer)
                if code is not None:
                    raise MemberVolumeRefusal(code)
                if await self._approval_pending(answer):
                    continue
                raise RuntimeError(f"member volume nonce refused (HTTP {status})")
            context = self._checked_context(answer, observation)
            self._context = context
            refusal = observation_refusal(context, observation)
            if refusal is not None:
                raise MemberVolumeRefusal(refusal)
            self.device.recheck()
            status, released = await api.key(
                await quote(answer["nonce"], answer["context_sha256"])
            )
            if status != 200 and await self._approval_pending(released):
                continue
            if status != 200 or not isinstance(released, dict):
                raise RuntimeError(f"member volume key refused (HTTP {status})")
            break
        if self.vault:
            passphrase = await self._vault_passphrase(released, context, observation)
        else:
            passphrase = self._checked_release(released, context, observation)
        if passphrase is not None and self.on_release is not None:
            try:
                await self.on_release("key-vault" if self.vault else "validator")
            except BaseException:
                for index in range(len(passphrase)):
                    passphrase[index] = 0
                raise
        if passphrase is None:
            passphrase = await self._owner_passphrase()
        try:
            if observation is None:
                await self._initialize(region, passphrase)
                self.initialized = True
                _mark_initialized_this_boot(self.storage_uuid)
            else:
                await self._open_existing(region, passphrase)
        finally:
            for index in range(len(passphrase)):
                passphrase[index] = 0
        # The floor, read before any directory, quota or marker write (the mount itself may
        # already have replayed the ext4 journal).
        confirmed = context["confirmed_generation"]
        disk = read_generation(self.mount)
        check_generation(disk, confirmed)
        interrupted = observation is not None and context["state"] == "uninitialized"
        ensure_directories(
            self.mount, self.profile, create=observation is None or interrupted
        )
        install_quota(self.mount, self.profile)
        write_generation(self.mount, confirmed + 1)
        body = {
            "lease_id": self.lease_id,
            **self.identity,
            "disk_generation": disk,
            "generation": confirmed + 1,
            "quota_bytes": self.profile["quota_bytes"],
            "quota_inodes": self.profile["quota_inodes"],
        }
        if self.owner_held:
            body["key_check"] = self.key_check
        status, answer = await api.confirm(body)
        if status != 200:
            raise RuntimeError(f"member volume confirm refused (HTTP {status})")
        self.generation = confirmed + 1

    def _checked_context(self, answer: Any, observation: Optional[dict]) -> dict:
        if not isinstance(answer, dict) or set(answer) != {
            "nonce",
            "context",
            "context_sha256",
        }:
            raise RuntimeError("member volume nonce answer is malformed")
        context = answer["context"]
        # A claim-sized profile's context is the fourteen fields plus ``geometry``; a
        # fixed profile's is the fourteen exactly (so a geometry there refuses). A vault open's
        # (version 2) adds the three fields this guest asserted, which must come back verbatim,
        # and the volume's approval key.
        fields = set(CONTEXT_FIELDS)
        if self.geometry is not None:
            fields.add("geometry")
        if self.vault:
            fields.update(VAULT_CONTEXT_FIELDS)
            fields.add(VAULT_APPROVAL_KEY)
        if (
            not isinstance(context, dict)
            or set(context) != fields
            or canonical_sha256(context) != answer["context_sha256"]
            or not isinstance(answer["nonce"], str)
            or not re.fullmatch(r"[0-9a-f]{64}", answer["nonce"])
        ):
            raise RuntimeError("member volume context does not match its commitment")
        expected = {
            "version": VAULT_CONTEXT_VERSION if self.vault else CONTEXT_VERSION,
            "purpose": NONCE_PURPOSE,
            "server_id": self.server_id,
            "storage_uuid": self.storage_uuid,
            "config_id": self.config_id,
            "attested_spki_sha256": self.spki_sha256,
            "profile_id": self.profile_id,
            "observation": observation,
        }
        if self.vault:
            expected.update(self._asserted)
        if any(context.get(key) != value for key, value in expected.items()):
            raise RuntimeError(
                "member volume context names another volume, launch or key"
            )
        if self.vault and not (
            isinstance(context[VAULT_APPROVAL_KEY], str)
            and _APPROVAL_KEY.fullmatch(context[VAULT_APPROVAL_KEY])
        ):
            raise RuntimeError("member volume context's approval key is malformed")
        if self.geometry is not None and not _same_geometry(
            context["geometry"], self.geometry
        ):
            raise RuntimeError("member volume context names another size or target")
        if (
            context["state"] not in ("uninitialized", "ready")
            or type(context["confirmed_generation"]) is not int
        ):
            raise RuntimeError("member volume context state is malformed")
        return context

    def _checked_release(
        self, released: dict, context: dict, observation
    ) -> Optional[bytearray]:
        expected_mode = "initialize" if observation is None else "open"
        if self.owner_held:
            return self._checked_owner_release(released, context, expected_mode)
        passphrase = released.get("passphrase")
        if (
            set(released)
            != {
                "lease_id",
                "mode",
                "confirmed_generation",
                "pinned_identity",
                "passphrase",
            }
            or not isinstance(released["lease_id"], str)
            or not released["lease_id"]
            or released["mode"] != expected_mode
            or released["confirmed_generation"] != context["confirmed_generation"]
            or released["pinned_identity"] != context["pinned_identity"]
            or not isinstance(passphrase, str)
            or not passphrase
        ):
            raise RuntimeError("member volume release answer is malformed")
        self.lease_id = released["lease_id"]
        # The validator's escrow passphrase: it opens a formatted volume, never formats one.
        self._key_source = KEY_SOURCE_ESCROW
        return bytearray(passphrase.encode("ascii"))

    def _checked_owner_release(self, released: dict, context: dict, expected_mode: str) -> None:
        """The owner form: the lease, no passphrase, ``custody: "owner"`` and the volume's
        ``key_check`` (the signed one when the launch signed one; a check set after the launch
        was signed is taken from the release, the validator's answer over this boot's mTLS)."""
        check = released.get("key_check")
        if (
            set(released)
            != {
                "lease_id",
                "mode",
                "confirmed_generation",
                "pinned_identity",
                "custody",
                "key_check",
            }
            or released["custody"] != OWNER_CUSTODY
            or not isinstance(released["lease_id"], str)
            or not released["lease_id"]
            or released["mode"] != expected_mode
            or released["confirmed_generation"] != context["confirmed_generation"]
            or released["pinned_identity"] != context["pinned_identity"]
            or not (check is None or (isinstance(check, str) and _KEY_CHECK.fullmatch(check)))
            or (self.key_check is not None and check != self.key_check)
        ):
            raise RuntimeError("member volume release answer is malformed")
        self.lease_id = released["lease_id"]
        self.key_check = check
        return None

    async def _owner_passphrase(self) -> bytearray:
        """Wait for the owner's key (``key_wait``); its passphrase, and the check it pins."""
        from chutes_guest_common import owner_phrase
        from chutes_guest_common.volume_keys import key_matches

        if self.key_wait is None:
            raise RuntimeError("an owner-held volume needs its owner's key")
        key, check = await self.key_wait(self, self.key_check)
        label = owner_phrase.volume_label(self.storage_uuid)
        if not key_matches(label, key, check) or (
            self.key_check is not None and check != self.key_check
        ):
            raise RuntimeError("the owner's volume key does not match its check")
        self.key_check = check
        self._key_source = KEY_SOURCE_OWNER
        return bytearray(owner_phrase.passphrase(key).encode("ascii"))

    # --------------------------------------------------------------------- Chutes-managed keys

    def _check_vault_inputs(self) -> None:
        """A vault open needs the measured service key, the pulled digest and the owner store."""
        from chutes_agent import vault_release

        try:
            vault_release.service_public_key(self.vault_key)
        except ValueError as exc:
            raise RuntimeError(
                "A Chutes-managed volume opens only on an image that pins the key service's "
                "key (CHUTES_KEY_VAULT_KEY)"
            ) from exc
        if not isinstance(self.image_digest, str) or not _IMAGE_DIGEST.fullmatch(
            self.image_digest
        ):
            raise RuntimeError(
                "A Chutes-managed volume opens only for a pulled image digest"
            )
        if (
            self.geometry is None
            or self.installed_ssh_key is None
            or self.pin_access is None
        ):
            raise RuntimeError("A Chutes-managed volume is a container volume")

    async def _assert_open(self) -> dict:
        """This open's guest-asserted context fields: a fresh X25519 key (its private half
        never leaves this object), the image digest this placement runs, and the hash of the
        owner key installed for it now (None: no key)."""
        from chutes_agent import vault_release

        installed = await self.installed_ssh_key()
        if installed is not None and not (
            isinstance(installed, str) and _KEY_CHECK.fullmatch(installed)
        ):
            raise RuntimeError("the installed owner key hash is malformed")
        self._recipient, public = vault_release.new_recipient()
        self._asserted = {
            "recipient_key": public,
            "image_digest": self.image_digest,
            "ssh_key_sha256": installed,
        }
        return dict(self._asserted)

    async def _approval_pending(self, payload: Any) -> bool:
        """A vault open's wait code (``nonce`` or ``key``): wait, then retry with a fresh nonce,
        key and quote. The wait raises when it ran out or the launch stopped."""
        if not self.vault:
            return False
        code = _approval_code(payload)
        if code is None:
            return False
        self._recipient = None
        if self.approval_wait is None:
            raise RuntimeError(f"member volume is not approved ({code})")
        logger.info(
            f"member volume {self.storage_uuid} awaits its owner's approval ({code})"
        )
        await self.approval_wait(self, code, dict(self._asserted))
        return True

    async def _vault_passphrase(
        self, released: dict, context: dict, observation
    ) -> bytearray:
        """The vault form of the key route's answer, accepted only with the service's release for
        this open and the owner's approval (``vault_release.open_release``). The placement's SSH
        access is pinned to the approved keys before any cryptsetup."""
        from chutes_agent import vault_release
        from chutes_guest_common.owner_key_store import OwnerAccessNotPinned

        expected_mode = "initialize" if observation is None else "open"
        if (
            set(released)
            != {
                "lease_id",
                "mode",
                "confirmed_generation",
                "pinned_identity",
                "custody",
                "release",
            }
            or released["custody"] != VAULT_CUSTODY
            or not isinstance(released["lease_id"], str)
            or not released["lease_id"]
            or released["mode"] != expected_mode
            or released["confirmed_generation"] != context["confirmed_generation"]
            or released["pinned_identity"] != context["pinned_identity"]
        ):
            raise RuntimeError("member volume release answer is malformed")
        self.lease_id = released["lease_id"]
        recipient, self._recipient = self._recipient, None
        if recipient is None:
            raise RuntimeError("member volume release has no open key")
        try:
            opened = vault_release.open_release(
                released["release"],
                recipient_private_key=recipient,
                vault_public_b64url=self.vault_key,
                context_sha256=canonical_sha256(context),
                volume_id=self.storage_uuid,
                image_digest=self._asserted["image_digest"],
                ssh_key_sha256=self._asserted["ssh_key_sha256"],
                approval_key=context[VAULT_APPROVAL_KEY],
            )
        except vault_release.ReleaseRejected as exc:
            raise RuntimeError(f"member volume release refused: {exc}") from exc
        finally:
            del recipient
        try:
            try:
                await self.pin_access(opened.ssh_pins, opened.approval_sha256)
            except OwnerAccessNotPinned as exc:
                raise MemberVolumeRefusal("member_volume_access_not_approved") from exc
            self.approval_sequence = opened.approval["sequence"]
            self.approval_sha256 = opened.approval_sha256
            self.vault_kid = opened.kid
            self.approval_key = opened.approval_key
            self._key_source = KEY_SOURCE_SERVICE
            logger.info(
                f"member volume {self.storage_uuid}: key service release accepted under the "
                f"owner's approval {opened.approval['sequence']} "
                f"({len(opened.approval['images'])} images, "
                f"{len(opened.approval['ssh_keys'])} SSH keys)"
            )
            return vault_release.passphrase(opened.key)
        finally:
            opened.zero()

    async def _initialize(self, region: bytes, passphrase: bytearray) -> None:
        """Only over an all-zero header region, re-read on the pinned fd right before, and only
        with an attested key: the key service's release or the owner's key, never the
        validator's escrow passphrase (refused ``member_volume_escrow_refused`` first).
        """
        if self._key_source not in FORMAT_KEY_SOURCES:
            raise MemberVolumeRefusal("member_volume_escrow_refused")
        self.device.recheck()
        if read_region(self.device) != bytes(len(region)):
            raise MemberVolumeRefusal("member_volume_foreign_content")
        argv = luks_policy.format_argv(self.device.path, MEMBER_VOLUME_POLICY)
        argv[-1:-1] = ["--subsystem", self.storage_uuid]
        try:
            await command(argv, passphrase, pass_fds=(self.device.fd,))
        except RuntimeError as exc:
            raise MemberVolumeRefusal("member_volume_open_failed") from exc
        formatted = read_region(self.device)
        try:
            self.copy = await inspect(formatted, MEMBER_VOLUME_POLICY)
        except (LuksPolicyError, RuntimeError, ValueError) as exc:
            raise MemberVolumeRefusal("member_volume_header_policy") from exc
        if subsystem_of(formatted) != self.storage_uuid:
            raise MemberVolumeRefusal("member_volume_header_policy")
        await self._map(passphrase, failure="member_volume_open_failed")
        try:
            await command(
                ["mkfs.ext4", "-q", "-O", "quota,project", "-m", "0", self._mapped_path]
            )
        except RuntimeError as exc:
            raise MemberVolumeRefusal("member_volume_mount") from exc
        await self._mount(failure="member_volume_mount")
        self.identity = _identity(self.copy)

    async def _open_existing(self, region: bytes, passphrase: bytearray) -> None:
        """``ready``: the copy equal to the pinned identity. ``uninitialized`` with an own parsed
        header: an interrupted initialization, continued only when the passphrase opens it and
        an ext4 mounts (else ``init_interrupted``, never a format)."""
        interrupted = self._context["state"] == "uninitialized"
        try:
            self.copy = await inspect(region, MEMBER_VOLUME_POLICY)
        except (LuksPolicyError, RuntimeError, ValueError) as exc:
            raise MemberVolumeRefusal("member_volume_header_policy") from exc
        identity = _identity(self.copy)
        if not interrupted and identity != self._context["pinned_identity"]:
            raise MemberVolumeRefusal("member_volume_header_identity_changed")
        failure = (
            "member_volume_init_interrupted"
            if interrupted
            else "member_volume_open_failed"
        )
        await self._map(passphrase, failure=failure)
        await self._mount(
            failure=(
                "member_volume_init_interrupted"
                if interrupted
                else "member_volume_mount"
            )
        )
        self.identity = identity

    @property
    def _mapped_path(self) -> str:
        return f"/dev/mapper/{self.mapper}"

    async def _map(self, passphrase: bytearray, *, failure: str) -> None:
        self.device.recheck()
        try:
            await command(
                luks_policy.open_argv(self.device.path, self.mapper, self.copy),
                passphrase,
                pass_fds=(self.device.fd, self.copy.memfd),
            )
        except RuntimeError as exc:
            raise MemberVolumeRefusal(failure) from exc
        self.mapped = True
        try:
            status = await command(
                luks_policy.status_argv(self.mapper, self.copy),
                pass_fds=(self.copy.memfd,),
            )
            crypt_table = await command(luks_policy.crypt_table_argv(self.mapper))
            luks_policy.assert_status(
                status.decode(),
                MEMBER_VOLUME_POLICY,
                self.device.path,
                self.copy.facts,
                crypt_table=crypt_table.decode(),
            )
            table = await command(luks_policy.integrity_table_argv(self.mapper))
            luks_policy.assert_integrity_status(
                table.decode(), MEMBER_VOLUME_POLICY, self.device.path, self.copy.facts
            )
        except (LuksPolicyError, RuntimeError) as exc:
            raise MemberVolumeRefusal("member_volume_open_failed") from exc

    async def _mount(self, *, failure: str) -> None:
        os.makedirs(self.mount, mode=0o700, exist_ok=True)
        try:
            await command(
                [
                    "mount",
                    "-t",
                    "ext4",
                    "-o",
                    "nosuid,nodev,prjquota",
                    self._mapped_path,
                    str(self.mount),
                ]
            )
        except RuntimeError as exc:
            raise MemberVolumeRefusal(failure) from exc
        self.mounted = True

    async def close(self) -> None:
        """Unmount, close the mapping, the copy and the device; idempotent."""
        errors = []
        if self.mounted:
            try:
                await command(["umount", str(self.mount)])
                self.mounted = False
            except RuntimeError as exc:
                errors.append(exc)
        if self.mapped and not self.mounted:
            try:
                await command(["cryptsetup", "close", self.mapper])
                self.mapped = False
            except RuntimeError as exc:
                errors.append(exc)
        if self.copy is not None:
            self.copy.close()
            self.copy = None
        if self.device is not None and not self.mapped:
            self.device.close()
            self.device = None
        if errors:
            raise RuntimeError("member volume close failed")


def mounted_under_root(
    root: Path = VOLUME_ROOT, mountinfo: Path = Path("/proc/self/mountinfo")
):
    """Mount points under the member-volume root (mountinfo field 5)."""
    prefix = str(root).rstrip("/") + "/"
    points = []
    for line in Path(mountinfo).read_text().splitlines():
        fields = line.split()
        if len(fields) > 4 and (fields[4] + "/").startswith(prefix):
            points.append(fields[4])
    return points


def no_volume_open(
    mapper_root: Path = Path("/dev/mapper"),
    root: Path = VOLUME_ROOT,
    mountinfo: Path = Path("/proc/self/mountinfo"),
) -> bool:
    """The stop's proof: no ``chutes-member-*`` mapping (crypt or ``_dif``) and no
    mount under the root."""
    return not member_mappings(mapper_root) and not mounted_under_root(root, mountinfo)


def inventory(mapper_root: Path = Path("/dev/mapper")) -> list[dict]:
    """``member_volumes: [{storage_uuid, open}]`` from the live mappings; a volume of
    which only the ``_dif`` target remains is reported open."""
    return [
        {"storage_uuid": storage_uuid, "open": True}
        for storage_uuid in member_mappings(mapper_root)
    ]


async def close_abandoned(
    mapper_root: Path = Path("/dev/mapper"),
    root: Path = VOLUME_ROOT,
    mountinfo: Path = Path("/proc/self/mountinfo"),
) -> None:
    """Unmount and close a volume a lost agent left open, then remove any orphaned ``_dif`` target.
    Raises when anything remains."""
    for point in sorted(mounted_under_root(root, mountinfo), reverse=True):
        await command(["umount", point])
    for storage_uuid in open_mappings(mapper_root):
        await command(["cryptsetup", "close", MAPPER_PREFIX + storage_uuid])
    for storage_uuid in integrity_mappings(mapper_root):
        if storage_uuid not in open_mappings(mapper_root):
            await command(
                ["dmsetup", "remove", MAPPER_PREFIX + storage_uuid + INTEGRITY_SUFFIX]
            )
    if not no_volume_open(mapper_root, root, mountinfo):
        raise RuntimeError("An abandoned member volume remains open")
