"""Fixed LUKS2 metadata policy and in-memory detached-header handling for guest volumes.

The host owns every byte of a persistent LUKS2 header and can serve different bytes to successive
reads, so every consumer reads the header region once into guest memory (``read_header_region``,
``HeaderCopy``), validates ``luksDump --dump-json-metadata`` of that copy (``validate_metadata``),
opens the data device with ``--header`` on the copy (``open_argv``) and asserts the live mapping
from ``cryptsetup status --header`` on the same copy (``assert_status``) before any mkfs/mount.

Under an integrity policy (``aes-xts-plain64`` with ``hmac(sha256)`` sector tags) the header must
carry exactly the policy's integrity object, ``format_argv`` is the only ``luksFormat``, and both
the crypt target (on the private ``<mapper>_dif`` device) and that device's dm-integrity table
(``assert_integrity_status``) are asserted. Persistent consumers open only
``STORAGE_INTEGRITY_POLICY`` and ``BYOVM_INTEGRITY_POLICY``; ``STORAGE_POLICY``/``BYOVM_POLICY`` are
the non-integrity reference policies.

This module never spawns a process. Consumers pass ``pass_fds=(copy.memfd,)`` to every cryptsetup
call that names ``copy.path``: ``/proc/self/fd/<n>`` names the child's descriptor table.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
import stat
import struct
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from loguru import logger

LUKS2_MAGIC = b"LUKS\xba\xbe"
LUKS2_VERSION = 2
BINARY_HEADER_BYTES = 4096
MIN_HEADER_SIZE = 16384
MAX_HEADER_SIZE = 4194304
SECTOR_BYTES = 512
# The LUKS2 metadata area (binary header + JSON area) a detached-header format pins with
# ``--luks2-metadata-size``: cryptsetup's default and smallest size (LUKS2_HDR_16K_LEN). The
# keyslot area is the rest of the policy's header region (``LuksPolicy.format_keyslots_bytes``,
# ``--luks2-keyslots-size``); cryptsetup takes it in 4 KiB units up to LUKS2_MAX_KEYSLOTS_SIZE.
FORMAT_METADATA_BYTES = MIN_HEADER_SIZE
_KEYSLOTS_ALIGN_BYTES = 4096
_MAX_KEYSLOTS_BYTES = 134217728
_KEY_SIZE_BYTES = 64
_KEYSIZE_BITS = _KEY_SIZE_BYTES * 8
_TOP_LEVEL_KEYS = frozenset({"keyslots", "tokens", "segments", "digests", "config"})
_CONFIG_KEYS = frozenset({"json_size", "keyslots_size"})
# The only integrity algorithm this program admits: its luksDump/status name and the name the
# cryptsetup CLI (and the wire field ``luks_integrity``) uses for it.
INTEGRITY_HMAC_SHA256 = "hmac(sha256)"
_INTEGRITY_WIRE_NAMES = {INTEGRITY_HMAC_SHA256: "hmac-sha256"}
_INTEGRITY_KEY_BYTES = {INTEGRITY_HMAC_SHA256: 32}
# AEAD tag bytes per sector stored by the dm-integrity device under dm-crypt.
_INTEGRITY_TAG_BYTES = {INTEGRITY_HMAC_SHA256: 32}


class LuksPolicyError(RuntimeError):
    """A header, metadata document or live mapping violates the fixed policy."""

    def __init__(self, code: str, detail: str = ""):
        self.code = code
        self.detail = detail
        message = f"luks policy violation: {code}"
        if detail:
            message = f"{message} ({detail})"
        super().__init__(message)


@dataclass(frozen=True)
class LuksPolicy:
    """The only LUKS2 geometry and algorithm set a guest opens.

    ``expected_offset`` is the size of the header region (binary headers, JSON areas and the
    keyslot area); ``data_offset`` is the data segment's offset in the DATA device (``None``:
    the on-disk-header geometry, i.e. ``expected_offset``; a detached header uses 0). The
    ``integrity*`` fields describe LUKS2 authenticated encryption: ``integrity_journal`` is an
    activation choice (``--integrity-no-journal`` when False, only for volumes that are
    re-formatted every boot) and ``integrity_wipe`` a format choice (``--integrity-no-wipe`` when
    False). ``sector_size_for_format``/``pbkdf_for_format``/``pbkdf_force_iterations`` are used
    only by ``format_argv``.

    A detached-header policy describes a volume that is formatted by ``format_argv`` right
    before it is opened, so it admits exactly the sector size it formats with and its header
    region is the exact file size the format is given (``detached_header_bytes``).
    """

    expected_offset: int = 16777216
    sector_sizes: frozenset = frozenset({512, 4096})
    cipher: str = "aes-xts-plain64"
    key_size_bytes: int = _KEY_SIZE_BYTES
    iv_tweak: str = "0"
    max_keyslots: int = 1
    kdf_types: frozenset = frozenset({"argon2id"})
    label: Optional[str] = None
    allow_integrity: bool = False
    max_header_bytes: int = 67108864
    integrity: Optional[str] = None
    integrity_key_bytes: int = 0
    integrity_journal: bool = True
    integrity_wipe: bool = True
    detached_header: bool = False
    data_offset: Optional[int] = None
    sector_size_for_format: int = 4096
    pbkdf_for_format: str = "argon2id"
    pbkdf_force_iterations: Optional[int] = None

    def __post_init__(self) -> None:
        if self.integrity is not None:
            if not self.allow_integrity:
                raise ValueError("an integrity policy must allow the integrity segment")
            if self.integrity not in _INTEGRITY_WIRE_NAMES:
                raise ValueError(f"unsupported integrity algorithm: {self.integrity!r}")
            if self.integrity_key_bytes != _INTEGRITY_KEY_BYTES[self.integrity]:
                raise ValueError("integrity_key_bytes does not match the algorithm")
        elif self.integrity_key_bytes:
            raise ValueError("integrity_key_bytes requires an integrity algorithm")
        if self.data_offset is not None and (
            self.data_offset < 0 or self.data_offset % SECTOR_BYTES
        ):
            raise ValueError("data_offset must be a non-negative multiple of 512")
        if self.sector_size_for_format not in self.sector_sizes:
            raise ValueError("sector_size_for_format is outside sector_sizes")
        if self.pbkdf_for_format not in self.kdf_types:
            raise ValueError("pbkdf_for_format is outside kdf_types")
        if self.detached_header:
            if self.sector_sizes != frozenset({self.sector_size_for_format}):
                raise ValueError(
                    "a detached-header policy admits exactly its sector_size_for_format"
                )
            keyslots = self.format_keyslots_bytes
            if (
                keyslots <= 0
                or keyslots % _KEYSLOTS_ALIGN_BYTES
                or keyslots > _MAX_KEYSLOTS_BYTES
            ):
                raise ValueError(
                    "expected_offset leaves no valid LUKS2 keyslot area for the format"
                )

    @property
    def segment_offset(self) -> int:
        """The data segment's offset in the data device (bytes)."""
        return self.expected_offset if self.data_offset is None else self.data_offset

    @property
    def format_keyslots_bytes(self) -> int:
        """The keyslot area a detached-header format pins: the header region minus both
        metadata copies (``2 * FORMAT_METADATA_BYTES``)."""
        return self.expected_offset - 2 * FORMAT_METADATA_BYTES


STORAGE_POLICY = LuksPolicy(label="chutefs-data", max_keyslots=1)
BYOVM_POLICY = LuksPolicy(label=None, max_keyslots=1)
GPU_INFRA_POLICY = LuksPolicy(label="gpu-infra", max_keyslots=2)
# The only policies persistent consumers open; a header without the integrity segment is refused
# (``segment_integrity``) before any open. New volumes get the tag wipe and the dm-integrity
# journal.
STORAGE_INTEGRITY_POLICY = dataclasses.replace(
    STORAGE_POLICY,
    allow_integrity=True,
    integrity=INTEGRITY_HMAC_SHA256,
    integrity_key_bytes=_INTEGRITY_KEY_BYTES[INTEGRITY_HMAC_SHA256],
)
BYOVM_INTEGRITY_POLICY = dataclasses.replace(
    BYOVM_POLICY,
    allow_integrity=True,
    integrity=INTEGRITY_HMAC_SHA256,
    integrity_key_bytes=_INTEGRITY_KEY_BYTES[INTEGRITY_HMAC_SHA256],
)
# The per-filesystem metadata disk, with STORAGE_INTEGRITY_POLICY's integrity fields. A header
# without the integrity segment or the label is refused, never reformatted (each writer generation
# gets a fresh disk).
METADATA_POLICY = LuksPolicy(
    label="chutefs-metadata",
    max_keyslots=1,
    allow_integrity=True,
    integrity=INTEGRITY_HMAC_SHA256,
    integrity_key_bytes=_INTEGRITY_KEY_BYTES[INTEGRITY_HMAC_SHA256],
    integrity_journal=True,
    integrity_wipe=True,
)
# Per-boot scratch: detached header in guest memory only, random per-boot key (so pbkdf2 with 1000
# iterations), no tag wipe (sectors are written before read) and no journal (re-formatted every
# boot). 4096-byte sectors only: they fit 512- and 4096-byte devices and need 1/8 of the tag space.
EPHEMERAL_INTEGRITY_POLICY = LuksPolicy(
    label="chutes-ephemeral",
    sector_sizes=frozenset({4096}),
    sector_size_for_format=4096,
    max_keyslots=1,
    kdf_types=frozenset({"pbkdf2"}),
    pbkdf_for_format="pbkdf2",
    pbkdf_force_iterations=1000,
    allow_integrity=True,
    integrity=INTEGRITY_HMAC_SHA256,
    integrity_key_bytes=_INTEGRITY_KEY_BYTES[INTEGRITY_HMAC_SHA256],
    integrity_journal=False,
    integrity_wipe=False,
    detached_header=True,
    data_offset=0,
)
# The crypt half of a per-boot scratch whose integrity sits below it, with tags in guest memory
# (``ephemeral_volume.prepare_memory_tagged_volume``): ``aes-xts-plain64`` only, otherwise
# EPHEMERAL_INTEGRITY_POLICY's geometry.
EPHEMERAL_OVER_MEMORY_TAGS_POLICY = dataclasses.replace(
    EPHEMERAL_INTEGRITY_POLICY,
    allow_integrity=False,
    integrity=None,
    integrity_key_bytes=0,
)


@dataclass(frozen=True)
class BinaryHeader:
    """The fields of the 4096-byte LUKS2 binary header this policy binds to."""

    hdr_size: int
    luks_uuid: str
    label: str


@dataclass(frozen=True)
class HeaderFacts:
    """What a validated copy proves about the volume; the identity block source.

    ``integrity`` is the integrity algorithm of the policy the copy validated under (``None``
    for a non-integrity policy); it is reported beside, never inside, the identity block.
    """

    luks_uuid: str
    header_bytes: int
    sector_size: int
    keyslot_ids: tuple
    header_sha256: Optional[str] = None
    integrity: Optional[str] = None


def _cstring(raw: bytes) -> str:
    return raw.split(b"\0", 1)[0].decode("ascii", errors="strict")


def parse_binary_header(region: bytes, policy: LuksPolicy) -> BinaryHeader:
    """Check the in-memory binary header (magic, version, size, UUID) and return its facts."""
    if len(region) < BINARY_HEADER_BYTES:
        raise LuksPolicyError("header_short", f"{len(region)} bytes")
    if region[:6] != LUKS2_MAGIC:
        raise LuksPolicyError("header_magic")
    if struct.unpack_from(">H", region, 6)[0] != LUKS2_VERSION:
        raise LuksPolicyError("header_version")
    hdr_size = struct.unpack_from(">Q", region, 8)[0]
    if not MIN_HEADER_SIZE <= hdr_size <= MAX_HEADER_SIZE:
        raise LuksPolicyError("header_size", str(hdr_size))
    if 2 * hdr_size > policy.expected_offset:
        raise LuksPolicyError("header_size", "exceeds the expected data offset")
    try:
        raw_uuid = _cstring(region[168:208])
        canonical = str(uuid.UUID(raw_uuid))
    except (UnicodeDecodeError, ValueError) as exc:
        raise LuksPolicyError("header_uuid") from exc
    if raw_uuid != canonical:
        raise LuksPolicyError("header_uuid", "not canonical")
    try:
        label = _cstring(region[24:72])
    except UnicodeDecodeError as exc:
        raise LuksPolicyError("label", "undecodable") from exc
    return BinaryHeader(hdr_size=hdr_size, luks_uuid=canonical, label=label)


def read_header_region(read: Callable[[int, int], bytes], policy: LuksPolicy) -> bytes:
    """Read exactly ``policy.expected_offset`` bytes from offset 0 in one call.

    ``read(length, offset)`` is the consumer's ``os.pread`` over its pinned descriptor.
    The read length is the policy constant, never a value taken from the header.
    """
    length = policy.expected_offset
    if not BINARY_HEADER_BYTES <= length <= policy.max_header_bytes:
        raise LuksPolicyError("segment_offset", "policy offset outside bounds")
    region = read(length, 0)
    if not isinstance(region, (bytes, bytearray)) or len(region) != length:
        raise LuksPolicyError("header_short")
    region = bytes(region)
    parse_binary_header(region, policy)
    return region


def _open_private_file(name: str) -> int:
    create = getattr(os, "memfd_create", None)
    if create is not None:
        try:
            return create(name, os.MFD_CLOEXEC)
        except OSError:
            pass
    # Fallback: an unlinked file on a guest tmpfs (guest-private RAM, never the host disk).
    for directory in ("/run", "/dev/shm"):
        try:
            return os.open(directory, os.O_TMPFILE | os.O_RDWR | os.O_CLOEXEC, 0o600)
        except OSError:
            continue
    raise LuksPolicyError("header_copy", "no private memory-backed file is available")


def detached_header_bytes(policy: LuksPolicy) -> int:
    """The exact size of the private file a detached-header ``luksFormat`` writes into.

    cryptsetup 2.8 pre-allocates a ``--header`` file only when it creates it (``src/cryptsetup.c``
    action_luksFormat), so an empty memfd fails (``Device /proc/self/fd/<n> is too small.``). The
    size is the region ``format_argv`` pins, which is ``expected_offset``.
    """
    if not policy.detached_header:
        raise ValueError("only a detached-header policy formats into a private file")
    return 2 * FORMAT_METADATA_BYTES + policy.format_keyslots_bytes


def open_detached_header_file(policy: LuksPolicy, name: str = "luks-ephemeral") -> int:
    """A private memory-backed file (memfd or unlinked guest tmpfs) of ``detached_header_bytes``."""
    size = detached_header_bytes(policy)
    fd = _open_private_file(name)
    try:
        os.ftruncate(fd, size)
    except OSError:
        os.close(fd)
        raise
    return fd


@dataclass
class HeaderCopy:
    """One in-memory copy of the header region, exposed to cryptsetup as a file."""

    policy: LuksPolicy
    region: bytes = field(repr=False)
    memfd: int
    path: str
    binary: BinaryHeader
    facts: Optional[HeaderFacts] = None
    _expected_on_disk: bytes = field(default=b"", repr=False)

    @classmethod
    def from_region(cls, region: bytes, policy: LuksPolicy) -> "HeaderCopy":
        binary = parse_binary_header(region, policy)
        if len(region) != policy.expected_offset:
            raise LuksPolicyError("header_short")
        fd = _open_private_file("luks-header")
        try:
            written = 0
            while written < len(region):
                written += os.pwrite(fd, region[written:], written)
            os.lseek(fd, 0, os.SEEK_SET)
        except OSError:
            os.close(fd)
            raise
        return cls(
            policy=policy,
            region=bytes(region),
            memfd=fd,
            path=f"/proc/self/fd/{fd}",
            binary=binary,
            _expected_on_disk=bytes(region),
        )

    @property
    def luks_uuid(self) -> str:
        return self.binary.luks_uuid

    @property
    def header_bytes(self) -> int:
        return self.policy.expected_offset

    @property
    def header_sha256(self) -> str:
        return hashlib.sha256(self.region).hexdigest()

    def validate(self, document: dict) -> HeaderFacts:
        """Validate a dump of THIS copy; the facts carry the digest of its exact bytes."""
        checked = validate_metadata(document, self.policy, self.binary)
        self.facts = HeaderFacts(
            luks_uuid=checked.luks_uuid,
            header_bytes=self.header_bytes,
            sector_size=checked.sector_size,
            keyslot_ids=checked.keyslot_ids,
            header_sha256=self.header_sha256,
            integrity=checked.integrity,
        )
        return self.facts

    def refresh(self, document: dict) -> HeaderFacts:
        """Re-read the copy after a keyslot operation ran on it and re-validate."""
        size = self.policy.expected_offset
        region = b""
        while len(region) < size:
            chunk = os.pread(self.memfd, size - len(region), len(region))
            if not chunk:
                break
            region += chunk
        if len(region) != size:
            raise LuksPolicyError("header_short", "copy is short after refresh")
        binary = parse_binary_header(region, self.policy)
        if binary.luks_uuid != self.binary.luks_uuid:
            raise LuksPolicyError("header_uuid", "copy UUID changed")
        self.region = region
        self.binary = binary
        return self.validate(document)

    def publish(
        self,
        write: Callable[[bytes, int], int],
        read: Optional[Callable[[int, int], bytes]] = None,
    ) -> bool:
        """Write the copy back to the device at offset 0; return whether the disk had drifted."""
        drifted = False
        if read is not None:
            on_disk = read(self.header_bytes, 0)
            if bytes(on_disk) != self._expected_on_disk:
                drifted = True
                logger.warning(
                    "LUKS header region on the device differs from the guest's copy; "
                    "publishing the validated copy over it"
                )
        written = 0
        while written < len(self.region):
            count = write(self.region[written:], written)
            if not isinstance(count, int) or count <= 0:
                raise LuksPolicyError("publish_short")
            written += count
        self._expected_on_disk = self.region
        return drifted

    def close(self) -> None:
        if self.memfd >= 0:
            try:
                os.close(self.memfd)
            finally:
                self.memfd = -1

    def __enter__(self) -> "HeaderCopy":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


def dump_argv(copy: HeaderCopy) -> list:
    return ["cryptsetup", "luksDump", "--dump-json-metadata", copy.path]


def _int(value: Any, code: str) -> int:
    if isinstance(value, bool):
        raise LuksPolicyError(code, "boolean")
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.isdigit():
        return int(value)
    raise LuksPolicyError(code, f"not an integer: {value!r}")


def _object(value: Any, code: str) -> dict:
    if not isinstance(value, dict):
        raise LuksPolicyError(code, "not an object")
    return value


def _walk_encryption_values(node: Any):
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "encryption":
                yield value
            yield from _walk_encryption_values(value)
    elif isinstance(node, list):
        for value in node:
            yield from _walk_encryption_values(value)


def validate_metadata(
    document: dict, policy: LuksPolicy, binary: BinaryHeader
) -> HeaderFacts:
    """Enforce the fixed policy over a ``luksDump --dump-json-metadata`` document.

    Raises ``LuksPolicyError(code)`` with one stable reason code per rule. The facts
    returned are computed only from the validated document and the binary header.
    """
    document = _object(document, "config_shape")
    if set(document) != _TOP_LEVEL_KEYS:
        raise LuksPolicyError("config_shape", "top-level keys")

    segments = _object(document["segments"], "segments_count")
    if set(segments) != {"0"}:
        raise LuksPolicyError("segments_count", str(sorted(segments)))
    segment = _object(segments["0"], "segment_type")
    if segment.get("type") != "crypt":
        raise LuksPolicyError("segment_type", str(segment.get("type")))
    if segment.get("encryption") != policy.cipher:
        raise LuksPolicyError("segment_cipher", str(segment.get("encryption")))
    if _int(segment.get("offset"), "segment_offset") != policy.segment_offset:
        raise LuksPolicyError("segment_offset", str(segment.get("offset")))
    if segment.get("size") != "dynamic":
        raise LuksPolicyError("segment_size", str(segment.get("size")))
    sector_size = _int(segment.get("sector_size"), "segment_sector_size")
    if sector_size not in policy.sector_sizes:
        raise LuksPolicyError("segment_sector_size", str(sector_size))
    if segment.get("iv_tweak") != policy.iv_tweak:
        raise LuksPolicyError("segment_iv_tweak", str(segment.get("iv_tweak")))
    if "integrity" in segment and not policy.allow_integrity:
        raise LuksPolicyError("segment_integrity")
    if policy.integrity is not None:
        # Exactly the policy's authenticated-encryption object; a header without it (a volume
        # formatted without integrity) is refused here, before any open.
        if "integrity" not in segment:
            raise LuksPolicyError("segment_integrity", "missing")
        if segment.get("integrity") != {
            "type": policy.integrity,
            "journal_encryption": "none",
            "journal_integrity": "none",
        }:
            raise LuksPolicyError("segment_integrity", "type")
    if "flags" in segment:
        raise LuksPolicyError("segment_flags")
    allowed_segment_keys = {
        "type",
        "offset",
        "size",
        "iv_tweak",
        "encryption",
        "sector_size",
    }
    if policy.allow_integrity:
        allowed_segment_keys.add("integrity")
    if set(segment) - allowed_segment_keys:
        raise LuksPolicyError("segment_flags", "unexpected segment keys")

    keyslots = _object(document["keyslots"], "keyslots_count")
    if not 1 <= len(keyslots) <= policy.max_keyslots:
        raise LuksPolicyError("keyslots_count", str(len(keyslots)))
    keyslot_ids = []
    for slot_id, keyslot in keyslots.items():
        if not isinstance(slot_id, str) or not slot_id.isdigit():
            raise LuksPolicyError("keyslots_count", f"slot id {slot_id!r}")
        keyslot_ids.append(int(slot_id))
        keyslot = _object(keyslot, "keyslot_type")
        if keyslot.get("type") != "luks2":
            raise LuksPolicyError("keyslot_type", str(keyslot.get("type")))
        # The keyslot stores the volume key: the encryption key plus, under an integrity
        # policy, the integrity key; the keyslot area itself is still encrypted with the
        # encryption key size alone.
        if (
            _int(keyslot.get("key_size"), "keyslot_key_size")
            != policy.key_size_bytes + policy.integrity_key_bytes
        ):
            raise LuksPolicyError("keyslot_key_size", str(keyslot.get("key_size")))
        area = _object(keyslot.get("area"), "keyslot_area")
        if area.get("type") != "raw":
            raise LuksPolicyError("keyslot_area", str(area.get("type")))
        if area.get("encryption") != policy.cipher:
            raise LuksPolicyError("keyslot_area", str(area.get("encryption")))
        if _int(area.get("key_size"), "keyslot_area") != policy.key_size_bytes:
            raise LuksPolicyError("keyslot_area", "key_size")
        area_offset = _int(area.get("offset"), "keyslot_area")
        area_size = _int(area.get("size"), "keyslot_area")
        if (
            area_offset < 2 * binary.hdr_size
            or area_offset + area_size > policy.expected_offset
        ):
            raise LuksPolicyError("keyslot_area", "outside the keyslot region")
        kdf = _object(keyslot.get("kdf"), "keyslot_kdf")
        if kdf.get("type") not in policy.kdf_types:
            raise LuksPolicyError("keyslot_kdf", str(kdf.get("type")))
        af = _object(keyslot.get("af"), "keyslot_af")
        if af.get("type") != "luks1" or af.get("hash") != "sha256":
            raise LuksPolicyError("keyslot_af")

    digests = _object(document["digests"], "digest_type")
    if not digests:
        raise LuksPolicyError("digest_type", "no digest")
    bound = set()
    for digest in digests.values():
        digest = _object(digest, "digest_type")
        if digest.get("type") != "pbkdf2" or digest.get("hash") != "sha256":
            raise LuksPolicyError("digest_type")
        if digest.get("segments") != ["0"]:
            raise LuksPolicyError("digest_binding", "segments")
        digest_slots = digest.get("keyslots")
        if not isinstance(digest_slots, list) or not set(digest_slots) <= set(keyslots):
            raise LuksPolicyError("digest_binding", "keyslots")
        bound.update(digest_slots)
    if bound != set(keyslots):
        raise LuksPolicyError("digest_binding", "unbound keyslot")

    if document["tokens"] != {}:
        raise LuksPolicyError("tokens_present")

    config = _object(document["config"], "config_shape")
    if "requirements" in config:
        raise LuksPolicyError("requirements_present")
    if "flags" in config:
        raise LuksPolicyError("config_shape", "flags")
    if set(config) != _CONFIG_KEYS:
        raise LuksPolicyError("config_shape", str(sorted(config)))
    json_size = _int(config["json_size"], "config_shape")
    keyslots_size = _int(config["keyslots_size"], "config_shape")
    if json_size + BINARY_HEADER_BYTES != binary.hdr_size:
        raise LuksPolicyError("config_shape", "json_size")
    if 2 * binary.hdr_size + keyslots_size != policy.expected_offset:
        raise LuksPolicyError("config_shape", "keyslots_size")

    if policy.label is not None and binary.label != policy.label:
        raise LuksPolicyError("label", binary.label)

    serialized = json.dumps(document)
    if "cipher_null" in serialized:
        raise LuksPolicyError("null_cipher_string")
    for value in _walk_encryption_values(document):
        if not isinstance(value, str) or "null" in value.lower():
            raise LuksPolicyError("null_cipher_string")

    return HeaderFacts(
        luks_uuid=binary.luks_uuid,
        header_bytes=policy.expected_offset,
        sector_size=sector_size,
        keyslot_ids=tuple(sorted(keyslot_ids)),
        integrity=policy.integrity,
    )


def format_argv(
    device: str,
    policy: LuksPolicy,
    *,
    header_path: Optional[str] = None,
    label: Optional[str] = None,
    key_file: str = "-",
    batch_mode: bool = True,
    wipe: bool = True,
) -> list:
    """The only ``cryptsetup luksFormat`` a consumer may build.

    ``wipe=False`` is for a caller that writes every sector itself right after it (the tag wipe with
    more than one writer).

    Every algorithm and geometry flag comes from the policy; the integrity flags are emitted
    only under an integrity policy. ``label`` defaults to ``policy.label`` (no flag when the
    policy names none). A detached-header policy requires ``header_path`` (the in-memory
    copy) and a non-detached one refuses it; its header geometry is pinned
    (``--luks2-metadata-size``/``--luks2-keyslots-size``, together ``detached_header_bytes``),
    so the file the caller sizes is exactly the header cryptsetup writes.
    """
    if policy.detached_header and not header_path:
        raise ValueError("a detached-header policy requires header_path")
    if header_path and not policy.detached_header:
        raise ValueError("header_path is only valid for a detached-header policy")
    if label is None:
        label = policy.label
    argv = [
        "cryptsetup",
        "luksFormat",
        "--type",
        "luks2",
        "--cipher",
        policy.cipher,
        "--key-size",
        str(policy.key_size_bytes * 8),
        "--sector-size",
        str(policy.sector_size_for_format),
        "--pbkdf",
        policy.pbkdf_for_format,
    ]
    if policy.pbkdf_force_iterations is not None:
        argv.extend(["--pbkdf-force-iterations", str(policy.pbkdf_force_iterations)])
    if label:
        argv.extend(["--label", label])
    if header_path:
        argv.extend(
            [
                "--header",
                header_path,
                "--luks2-metadata-size",
                str(FORMAT_METADATA_BYTES),
                "--luks2-keyslots-size",
                str(policy.format_keyslots_bytes),
            ]
        )
    if policy.data_offset is not None:
        argv.extend(["--offset", str(policy.data_offset // SECTOR_BYTES)])
    if policy.integrity is not None:
        argv.extend(["--integrity", _INTEGRITY_WIRE_NAMES[policy.integrity]])
        if not (policy.integrity_wipe and wipe):
            argv.append("--integrity-no-wipe")
    argv.extend(["--key-file", key_file])
    if batch_mode:
        argv.append("--batch-mode")
    argv.append(device)
    return argv


def integrity_wire_value(facts: HeaderFacts) -> str:
    """The ``luks_integrity`` value a consumer reports for a copy validated under an
    integrity policy (``hmac-sha256``); refuses facts without an integrity algorithm."""
    if facts.integrity not in _INTEGRITY_WIRE_NAMES:
        raise LuksPolicyError("segment_integrity", "facts carry no integrity algorithm")
    return _INTEGRITY_WIRE_NAMES[facts.integrity]


def open_argv(
    device: str,
    mapper: str,
    copy: HeaderCopy,
    *,
    key_file: str = "-",
    readonly: bool = False,
    batch_mode: bool = False,
    journal: bool = True,
) -> list:
    """The only ``cryptsetup open`` a consumer may build: typed, detached header, no host parse.
    ``journal=False`` is for the tag wipe of a volume that holds nothing yet, as in cryptsetup's own."""
    argv = [
        "cryptsetup",
        "open",
        "--type",
        "luks2",
        "--header",
        copy.path,
        "--key-file",
        key_file,
    ]
    if readonly:
        argv.append("--readonly")
    if batch_mode:
        argv.append("--batch-mode")
    policy = getattr(copy, "policy", None)
    if (
        policy is not None
        and policy.integrity is not None
        and not (policy.integrity_journal and journal)
    ):
        # An activation flag, emitted for a no-journal (per-boot) integrity policy and for a tag wipe.
        argv.append("--integrity-no-journal")
    argv.extend([device, mapper])
    return argv


def status_argv(mapper: str, copy: Optional[HeaderCopy] = None) -> list:
    """``cryptsetup status`` for the mapping, with ``--header`` on the validated copy.

    Without ``--header`` libcryptsetup re-reads the header from the host-served device, so the
    host could change the reported lines after the open.
    """
    argv = ["cryptsetup", "status"]
    if copy is not None:
        argv.extend(["--header", copy.path])
    argv.append(f"/dev/mapper/{mapper}")
    return argv


def integrity_table_argv(mapper: str) -> list:
    """``dmsetup table`` of the private dm-integrity device under an integrity mapping."""
    return ["dmsetup", "table", f"{mapper}_dif"]


def crypt_table_argv(mapper: str) -> list:
    """``dmsetup table`` of an integrity mapping's crypt target itself.

    ``assert_status`` reads its device field: the crypt target must sit on ``<mapper>_dif``.
    ``dmsetup`` suppresses a crypt key without ``--showkeys`` (a keyring reference is printed
    as is); the key field is never read or reported.
    """
    return ["dmsetup", "table", mapper]


def _same_block_device(reported: str, expected: str) -> bool:
    if reported == expected:
        return True
    try:
        left = os.stat(reported)
        right = os.stat(expected)
    except OSError:
        return os.path.realpath(reported) == os.path.realpath(expected)
    if left.st_rdev and right.st_rdev:
        return left.st_rdev == right.st_rdev
    return (left.st_dev, left.st_ino) == (right.st_dev, right.st_ino)


def parse_status(text: str) -> dict:
    """Parse ``cryptsetup status`` output into lowercase ``key: value`` pairs."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines or " is active" not in lines[0] or "inactive" in lines[0]:
        raise LuksPolicyError("active_table", "mapping is not active")
    fields = {}
    for line in lines[1:]:
        key, separator, value = line.partition(":")
        if not separator:
            continue
        fields[key.strip().lower()] = value.strip()
    return fields


# The numeric ``cryptsetup status`` lines in both renderings. cryptsetup <= 2.7 prints
# ``keysize: 512 bits``, ``sector size:  4096`` and ``offset:  32768 sectors``; 2.8.0 names every
# unit ("Report all sizes in status and dump command output in the correct units", 2.8.0 release
# notes; 2.8.4 ``src/cryptsetup.c`` action_status): ``512 [bits]``, ``4096 [bytes]`` and
# ``32768 [512-byte units] (16777216 [bytes])``. Only these exact shapes (canonical ASCII
# decimals) are read, and one status is in one rendering throughout (no
# cryptsetup prints ``768 bits`` beside ``4096 [bytes]``).
_STATUS_INT = r"(0|[1-9][0-9]*)"
_STATUS_2_7 = "cryptsetup <= 2.7"
_STATUS_2_8 = "cryptsetup 2.8"
_STATUS_BITS = {
    _STATUS_2_7: re.compile(_STATUS_INT + r" bits"),
    _STATUS_2_8: re.compile(_STATUS_INT + r" \[bits\]"),
}
_STATUS_SECTORS = {
    _STATUS_2_7: re.compile(_STATUS_INT + r" sectors"),
    _STATUS_2_8: re.compile(
        _STATUS_INT + r" \[512-byte units\] \(" + _STATUS_INT + r" \[bytes\]\)"
    ),
}
_STATUS_NUMBER_SHAPES = {
    "keysize": _STATUS_BITS,
    "integrity keysize": _STATUS_BITS,
    "sector size": {
        _STATUS_2_7: re.compile(_STATUS_INT),
        _STATUS_2_8: re.compile(_STATUS_INT + r" \[bytes\]"),
    },
    "offset": _STATUS_SECTORS,
    "size": _STATUS_SECTORS,
}
# The informational lines, read after ``parse_status`` strips them. ``key location`` (2.7 and 2.8)
# is ``keyring`` or ``dm-crypt``. ``integrity tag size`` is printed from 2.7.0 on: 2.7.x prints
# ``"  integrity tag size: %u bytes"`` (``src/cryptsetup.c`` action_status at v2.7.0 and v2.7.5;
# 2.6.x prints no such line), so ``32 bytes``; 2.8.4 prints ``"  integrity tag size: %u [bytes] %s"``
# with ``(inline HW tags)`` or nothing, so ``32 [bytes]`` or ``32 [bytes]  (inline HW tags)``
# (seen on a GCP NVMe disk). The tag size is the policy's here and on the ``_dif`` table, in
# either rendering.
_STATUS_KEY_LOCATIONS = frozenset({"keyring", "dm-crypt"})
_STATUS_TAG_SIZE = {
    _STATUS_2_7: re.compile(_STATUS_INT + r" bytes"),
    _STATUS_2_8: re.compile(_STATUS_INT + r" \[bytes\](?:  \(inline HW tags\))?"),
}
_STATUS_INTEGRITY_KEYS = ("integrity", "integrity keysize", "integrity tag size")


def _status_line(fields: dict, key: str) -> Optional[tuple]:
    """``(number, rendering)`` of a numeric status line, ``None`` when the line is absent."""
    value = fields.get(key)
    if value is None:
        return None
    for rendering, shape in _STATUS_NUMBER_SHAPES[key].items():
        match = shape.fullmatch(value)
        if match is None:
            continue
        number = int(match.group(1))
        if rendering == _STATUS_2_8 and key in ("offset", "size"):
            if int(match.group(2)) != number * SECTOR_BYTES:
                break
        return number, rendering
    raise LuksPolicyError("active_table", f"{key}: {value!r}")


def status_number(fields: dict, key: str) -> Optional[int]:
    """The integer of a numeric ``cryptsetup status`` line, ``None`` when the line is absent.

    ``keysize``/``integrity keysize`` are bits, ``sector size`` bytes, ``offset``/``size``
    512-byte sectors, whichever rendering cryptsetup used; a 2.8 sector line must state the
    same quantity in bytes. Any other shape is an ``active_table`` refusal.
    """
    line = _status_line(fields, key)
    return None if line is None else line[0]


def _assert_status_shape(fields: dict, policy: LuksPolicy) -> Optional[str]:
    """The status text itself, on every consumer path, before any value is compared.

    Every numeric line present (``size`` included) has its exact shape, and all of them, with an
    ``integrity tag size`` line (2.7 and 2.8), are of one rendering. ``key location`` and
    ``integrity tag size`` have their exact shapes, the tag size the policy's AEAD tag. A
    mapping under a policy without integrity carries no integrity line. Returns that one
    rendering (``None`` when no rendered line is present).
    """
    renderings = set()
    for key in _STATUS_NUMBER_SHAPES:
        line = _status_line(fields, key)
        if line is not None:
            renderings.add(line[1])
    location = fields.get("key location")
    if location is not None and location not in _STATUS_KEY_LOCATIONS:
        raise LuksPolicyError("active_table", f"key location: {location!r}")
    if policy.integrity is None:
        for key in _STATUS_INTEGRITY_KEYS:
            if key in fields:
                raise LuksPolicyError("active_table", f"{key}: {fields[key]!r}")
    tag = fields.get("integrity tag size")
    if tag is not None:
        matched = [
            (rendering, shape.fullmatch(tag))
            for rendering, shape in _STATUS_TAG_SIZE.items()
            if shape.fullmatch(tag) is not None
        ]
        if len(matched) != 1 or int(matched[0][1].group(1)) != _INTEGRITY_TAG_BYTES.get(
            policy.integrity
        ):
            raise LuksPolicyError("active_table", f"integrity tag size: {tag!r}")
        renderings.add(matched[0][0])
    if len(renderings) > 1:
        raise LuksPolicyError(
            "active_table", "status mixes the cryptsetup 2.7 and 2.8 renderings"
        )
    return next(iter(renderings), None)


def _expect_status_number(fields: dict, key: str, expected: int) -> None:
    if status_number(fields, key) != expected:
        raise LuksPolicyError("active_table", f"{key}: {fields.get(key)!r}")


def _status_mapper_path(text: str) -> str:
    first = next(line.strip() for line in text.splitlines() if line.strip())
    path = first.split(" ", 1)[0]
    if not path.startswith("/dev/mapper/") or len(path) <= len("/dev/mapper/"):
        raise LuksPolicyError("active_table", "status does not name a mapping")
    return path


def _assert_crypt_table_on(
    table: Optional[str],
    dif_device: str,
    same_device_number: Optional[Callable[[str, str], bool]],
) -> None:
    """``dmsetup table <mapper>`` is one crypt target, starting at 0, whose device field is
    the ``major:minor`` of ``dif_device`` (``/dev/mapper/<mapper>_dif``): the kernel's own
    record that dm-crypt sits on the private dm-integrity device, whatever the status prints.
    Only the device field is reported; the key field is never read."""
    if table is None:
        raise LuksPolicyError("active_table", "crypt table: not read")
    lines = [line.strip() for line in table.splitlines() if line.strip()]
    if len(lines) != 1:
        raise LuksPolicyError("active_table", f"crypt targets: {len(lines)}")
    # <start> <length> crypt <cipher> <key> <iv_offset> <device> <offset> [<#opt> <opt>...]
    parts = lines[0].split()
    if len(parts) < 8 or parts[2] != "crypt":
        raise LuksPolicyError("active_table", "crypt table: not one crypt target")
    if parts[0] != "0":
        raise LuksPolicyError("active_table", "crypt table: target does not start at 0")
    compare = same_device_number or _same_device_number
    if not compare(parts[6], dif_device):
        raise LuksPolicyError("active_table", f"crypt device: {parts[6]!r}")


def _assert_integrity_crypt_status(
    fields: dict,
    text: str,
    policy: LuksPolicy,
    facts: HeaderFacts,
    expected_mode: str,
    *,
    rendering: Optional[str],
    expected_device: Optional[str],
    same_device: Optional[Callable[[str, str], bool]],
    crypt_table: Optional[str],
    same_device_number: Optional[Callable[[str, str], bool]],
) -> None:
    """The crypt half of an integrity mapping: AEAD cipher over the private ``_dif`` device.

    cryptsetup 2.8's ``device:`` line names ``/dev/mapper/<mapper>_dif``; <= 2.7 names the data
    device, which must then be the caller's pinned device (refused without one). The layering is
    proven from the crypt target's kernel table (``_assert_crypt_table_on``).
    """
    expected = {
        "type": "LUKS2",
        "cipher": policy.cipher,
        "mode": expected_mode,
        "integrity": policy.integrity,
    }
    for key, value in expected.items():
        if fields.get(key) != value:
            raise LuksPolicyError("active_table", f"{key}: {fields.get(key)!r}")
    _expect_status_number(fields, "sector size", facts.sector_size)
    crypt_bits = policy.key_size_bytes * 8
    integrity_bits = policy.integrity_key_bytes * 8
    shape = (
        status_number(fields, "keysize"),
        status_number(fields, "integrity keysize"),
    )
    accepted_shapes = {
        (crypt_bits + integrity_bits, None),
        (crypt_bits + integrity_bits, integrity_bits),
        (crypt_bits, integrity_bits),
    }
    if shape not in accepted_shapes:
        raise LuksPolicyError(
            "active_table",
            f"keysize: {(fields.get('keysize'), fields.get('integrity keysize'))!r}",
        )
    # dm-crypt sits on the private dm-integrity device, so the crypt target is expected at
    # offset 0; the data offset itself is asserted on the _dif table.
    offsets = {0, policy.segment_offset // SECTOR_BYTES}
    if status_number(fields, "offset") not in offsets:
        raise LuksPolicyError("active_table", f"offset: {fields.get('offset')!r}")
    dif_device = f"{_status_mapper_path(text)}_dif"
    reported = fields.get("device")
    if rendering == _STATUS_2_8:
        if not reported or (
            reported != dif_device and not _same_block_device(reported, dif_device)
        ):
            raise LuksPolicyError("active_table", f"device: {reported!r}")
    elif rendering == _STATUS_2_7 and expected_device is not None:
        compare = same_device or _same_block_device
        if not reported or not compare(reported, expected_device):
            raise LuksPolicyError("active_table", f"device: {reported!r}")
    elif rendering == _STATUS_2_7:
        raise LuksPolicyError(
            "active_table", f"device: {reported!r} (no pinned data device)"
        )
    else:
        raise LuksPolicyError("active_table", f"device: {reported!r}")
    _assert_crypt_table_on(crypt_table, dif_device, same_device_number)


def assert_status(
    text: str,
    policy: LuksPolicy,
    expected_device: Optional[str],
    facts: HeaderFacts,
    *,
    expected_mode: str = "read/write",
    same_device: Optional[Callable[[str, str], bool]] = None,
    crypt_table: Optional[str] = None,
    same_device_number: Optional[Callable[[str, str], bool]] = None,
) -> dict:
    """Require the live dm-crypt mapping to be exactly what the validated copy describes.

    Under an integrity policy the crypt target must sit on ``/dev/mapper/<mapper>_dif`` (checked on
    ``crypt_table``); ``assert_integrity_status`` then checks the ``_dif`` table. Accepts the
    cryptsetup 2.7 and 2.8 status renderings (``_assert_status_shape``).
    """
    fields = parse_status(text)
    rendering = _assert_status_shape(fields, policy)
    if policy.integrity is not None:
        _assert_integrity_crypt_status(
            fields,
            text,
            policy,
            facts,
            expected_mode,
            rendering=rendering,
            expected_device=expected_device,
            same_device=same_device,
            crypt_table=crypt_table,
            same_device_number=same_device_number,
        )
        return fields
    expected = {
        "type": "LUKS2",
        "cipher": policy.cipher,
        "mode": expected_mode,
    }
    for key, value in expected.items():
        if fields.get(key) != value:
            raise LuksPolicyError("active_table", f"{key}: {fields.get(key)!r}")
    _expect_status_number(fields, "keysize", policy.key_size_bytes * 8)
    _expect_status_number(fields, "sector size", facts.sector_size)
    # The data segment's offset: the header region for an on-disk header (every persistent
    # policy, where segment_offset is expected_offset), 0 for a detached header.
    _expect_status_number(fields, "offset", policy.segment_offset // SECTOR_BYTES)
    if expected_device is not None:
        reported = fields.get("device")
        compare = same_device or _same_block_device
        if not reported or not compare(reported, expected_device):
            raise LuksPolicyError("active_table", f"device: {reported!r}")
    return fields


def _same_device_number(reported: str, expected: str) -> bool:
    """Whether ``major:minor`` names the block device ``expected`` resolves to."""
    try:
        major, minor = (int(part) for part in reported.split(":"))
        info = os.stat(expected)
    except (OSError, ValueError):
        return False
    if not stat.S_ISBLK(info.st_mode):
        return False
    return (os.major(info.st_rdev), os.minor(info.st_rdev)) == (major, minor)


def assert_integrity_status(
    table: str,
    policy: LuksPolicy,
    expected_data_device: str,
    facts: HeaderFacts,
    *,
    same_device: Optional[Callable[[str, str], bool]] = None,
) -> dict:
    """Require the ``<mapper>_dif`` dm-integrity table to be exactly the policy's.

    ``table`` is ``dmsetup table <mapper>_dif`` output: one ``integrity`` target on the pinned
    data device (``major:minor``, compared with ``expected_data_device``), at the policy's data
    offset, with the AEAD tag size and the copy's block size. dm-crypt supplies the tags, so an
    ``internal_hash`` option is refused. The journal mode is an activation choice and is not
    asserted.
    """
    if policy.integrity is None:
        raise LuksPolicyError("active_table", "policy has no integrity algorithm")
    lines = [line.strip() for line in table.splitlines() if line.strip()]
    if len(lines) != 1:
        raise LuksPolicyError("active_table", f"_dif targets: {len(lines)}")
    parts = lines[0].split()
    if len(parts) < 8 or parts[2] != "integrity":
        raise LuksPolicyError("active_table", "_dif target is not integrity")
    try:
        start = int(parts[0])
        offset = int(parts[4])
        tag_size = int(parts[5])
        option_count = int(parts[7])
    except ValueError as exc:
        raise LuksPolicyError("active_table", "_dif table fields") from exc
    options = parts[8:]
    if start != 0 or option_count != len(options):
        raise LuksPolicyError("active_table", "_dif table shape")
    compare = same_device or _same_device_number
    if not compare(parts[3], expected_data_device):
        raise LuksPolicyError("active_table", f"_dif device: {parts[3]!r}")
    if offset != policy.segment_offset // SECTOR_BYTES:
        raise LuksPolicyError("active_table", f"_dif offset: {offset}")
    if tag_size != _INTEGRITY_TAG_BYTES[policy.integrity]:
        raise LuksPolicyError("active_table", f"_dif tag size: {tag_size}")
    values = {}
    for option in options:
        key, _separator, value = option.partition(":")
        if key == "internal_hash":
            raise LuksPolicyError("active_table", "_dif internal_hash present")
        values[key] = value
    if values.get("block_size", str(SECTOR_BYTES)) != str(facts.sector_size):
        raise LuksPolicyError(
            "active_table", f"_dif block_size: {values.get('block_size')!r}"
        )
    return {
        "device": parts[3],
        "offset": offset,
        "tag_size": tag_size,
        "mode": parts[6],
        "options": values,
    }


def identity(facts: HeaderFacts) -> dict:
    """The wire block shared by /luks/attest, /luks/confirm and the BYOVM ready entry."""
    if not facts.header_sha256:
        raise LuksPolicyError("identity", "facts are not bound to a copy")
    return {
        "luks_uuid": facts.luks_uuid,
        "header_sha256": facts.header_sha256,
        "header_bytes": facts.header_bytes,
    }
