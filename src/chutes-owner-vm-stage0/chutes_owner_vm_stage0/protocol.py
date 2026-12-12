"""The stage-0 wire protocol.

Every byte here matches the owner client (the Chutes SDK):

- canonical JSON is ``json.dumps(sort_keys=True, separators=(",", ":"), ensure_ascii=False,
  allow_nan=False)`` in UTF-8; digests are lowercase hex; keys, signatures and other binary values
  are standard padded base64;
- a signed message is Ed25519 over ``<schema>\\n`` ‖ canonical(message − signature), signed with the
  owner claim key (OCK) named in the claim (``claim_key`` = base64 of its SubjectPublicKeyInfo DER);
- ``claim_sha256`` and ``result_sha256`` are sha256 of the canonical document (the claim with its
  signature; the result as served);
- ``source_sha256`` (signed-URL BYOVM) = sha256(canonical ``{type: image, ciphertext_sha256,
  plaintext_sha256, plaintext_bytes, header_sha256}``) of a first claim's image, or null (the seed, an
  unlock, a recovery): the claim names it, the ownership event carries it (in RTMR3 or PCR15 before any
  key), and the keys check refuses a keys message whose source does not hash to it (``image_source_mismatch``). The
  URL and the image key are not in it (the URL is a short-lived grant; the key never leaves the client
  in anything stage 0 extends);
- H(set) = sha256(``chutes-owner-vm/v1/claim-key-set\\0`` ‖ canonical(sorted set)).

A refusal carries one fixed code (``REFUSAL_CODES``, the codes the Chutes validator accepts in the
heartbeat's ``stage0_refusal``) and travels as ``{"refusal": code}`` with a non-2xx status; never text, paths or keys.

Data volumes (data-volumes/v1): ``chutes-owner-vm/v2/keys``
is the v1 keys message plus ``volumes`` (entries of exactly ``VOLUME_ENTRY_KEYS``, each its own 32-byte
key), OCK-signed alike; a v1 message means no volumes. Its answer is ``chutes-owner-vm/v2/claim-result``,
the v1 result plus one ``VOLUME_RESULT_KEYS`` entry per volume. A volume's own outcome
(``VOLUME_REFUSAL_CODES``) is never a refusal of the session.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Optional
from uuid import UUID

PREFIX = "chutes-owner-vm/v1/"
PREFIX_V2 = "chutes-owner-vm/v2/"
CLAIM_SCHEMA = PREFIX + "claim"
KEYS_SCHEMA = PREFIX + "keys"
RESULT_SCHEMA = PREFIX + "claim-result"
# Data volumes (data-volumes/v1): a v2 keys message names the volumes; its result is v2.
KEYS_V2_SCHEMA = PREFIX_V2 + "keys"
RESULT_V2_SCHEMA = PREFIX_V2 + "claim-result"
DATA_VOLUMES_FEATURE = "data-volumes/v1"
VOLUME_GENERATION_LABEL = PREFIX + "volume-generation"
COMMIT_SCHEMA = PREFIX + "commit"
RESCUE_COMMIT_SCHEMA = PREFIX + "rescue-commit"
EVENT_LOG_SCHEMA = PREFIX + "event-log"
OWNERSHIP_EVENT = PREFIX + "ownership-event"
HANDOVER_EVENT = PREFIX + "handover"
RESCUE_EVENT = PREFIX + "rescue"
SNP_HOST_DATA_LABEL = PREFIX + "snp-host-data"
CLAIM_KEY_SET_LABEL = PREFIX + "claim-key-set"
GENERATION_LABEL = PREFIX + "generation"
CLAIM_TOKEN_TYPE = PREFIX + "claim-token"
CLAIM_PURPOSE = PREFIX + "claim"

STAGES = ("locked", "claimed", "ready_for_commit", "rescue", "refused", "handing_over")
CLAIM_MODES = ("first_claim", "unlock", "recover")

# The fixed refusal codes (the Chutes validator's stage-0 refusal codes). The heartbeat
# reports exactly these; the HTTP answer may also carry the HTTP-only codes below.
REFUSAL_CODES = (
    "claim_already_made",
    "claim_token_invalid",
    "claim_signature_invalid",
    "claim_key_unexpected",
    "vm_id_mismatch",
    "volume_initialised",
    "volume_blank",
    "header_mismatch",
    "luks_policy",
    "register_not_baseline",
    "claim_key_mismatch",
    "key_rejected",
    "volume_foreign",
    "generation_stale",
    "fs_counter_regressed",
    "image_fetch_failed",
    "image_header_invalid",
    "image_header_mismatch",
    "image_chunk_invalid",
    "image_truncated",
    "image_too_long",
    "image_trailing_data",
    "image_too_large",
    "image_length_mismatch",
    "image_digest_mismatch",
    "image_incompatible",
    # The keys message's source is not the one the claim (and so the ownership event) named.
    "image_source_mismatch",
    "owner_fs_needs_repair",
    "commit_mismatch",
    "host_data_mismatch",
    # The Chutes validator refused this launch's ready or seal for good (its final form, below),
    # other than vm_mount_generation_stale (a stale volume generation), reported as
    # generation_stale.
    "launch_refused",
    # data-volumes/v1: the data-volume check refuses the session, before any key is used, when a
    # named data volume is not attached or is not in the state its mode needs (the Chutes validator
    # knows these codes too).
    "volume_data_absent",
    "volume_data_blank",
    "volume_data_initialised",
    "volume_data_header_mismatch",
    "volume_data_luks_policy",
)
# Answered on a route, never reported on the heartbeat (the heartbeat's refusal codes exclude them):
# result_not_ready (nothing was refused: try again later), claim_other_boot (a valid claim made for
# another stage 0: its stage0_spki_sha256 names another boot's TLS key) and volume_data_too_many
# (the data-volume discovery found more candidates than data_volumes.max).
HTTP_ONLY_CODES = ("result_not_ready", "claim_other_boot", "volume_data_too_many")
# A data volume's own outcome after its key was used: carried only in the v2 result,
# never a session refusal.
VOLUME_REFUSAL_CODES = (
    "volume_data_key_rejected",
    "volume_data_luks_policy",
    "volume_data_foreign",
    "volume_data_generation_stale",
    "volume_data_initialised",
    "volume_data_unused",
    "volume_data_io_error",
)
VOLUME_MODES = ("first_use", "resume_first_use", "open", "recover")
# A rescue claim opens only volumes that hold a filesystem.
RESCUE_VOLUME_MODES = ("open", "recover")
VOLUME_STATUSES = ("mounted", "open", "closed")
VOLUME_FS_CHECKS = ("clean", "repaired", "needs_repair")
VOLUME_MOUNT_ERRORS = ("path_not_directory", "mount_failed")

ROOT_USER = "root"
MAX_AUTHORIZED_KEYS = 32
MAX_WIREGUARD_PEERS = 8
MAX_KEY_SET = 16
MAX_DOCUMENT_BYTES = 256 * 1024
SSH_KEY_TYPES = frozenset(
    {
        "ssh-ed25519",
        "ssh-rsa",
        "ecdsa-sha2-nistp256",
        "ecdsa-sha2-nistp384",
        "ecdsa-sha2-nistp521",
        "sk-ssh-ed25519@openssh.com",
        "sk-ecdsa-sha2-nistp256@openssh.com",
    }
)

_HEX64 = re.compile(r"[0-9a-f]{64}")
_B64 = re.compile(r"[A-Za-z0-9+/]+={0,2}")

CLAIM_KEYS = frozenset(
    {
        "schema",
        "vm_id",
        "mode",
        "rescue",
        "resume_first_claim",
        "nonce",
        "stage0_spki_sha256",
        "expected_header_sha256",
        "source_sha256",
        "claim_key_set",
        "claim_key",
        "signature",
    }
)
KEYS_KEYS = frozenset(
    {
        "schema",
        "vm_id",
        "boot_id",
        "claim_sha256",
        "generation_floor",
        "source",
        "volume_key",
        "authorized_keys",
        "wireguard_peers",
        "signature",
    }
)
IMAGE_SOURCE_KEYS = frozenset(
    {
        "type",
        "url",
        "ciphertext_sha256",
        "plaintext_sha256",
        "plaintext_bytes",
        "header_sha256",
        "image_key",
    }
)
# What source_sha256 hashes: the image source without its URL and its key.
SOURCE_DIGEST_KEYS = frozenset(
    {
        "type",
        "ciphertext_sha256",
        "plaintext_sha256",
        "plaintext_bytes",
        "header_sha256",
    }
)
COMMIT_KEYS = frozenset({"schema", "result_sha256", "signature"})
RESULT_KEYS = frozenset(
    {
        "schema",
        "vm_id",
        "boot_id",
        "stage0_release",
        "luks_uuid",
        "header_sha256",
        "header_bytes",
        "generation_record",
        "launch_generation",
    }
)
RESULT_KEYS = frozenset(
    {
        "schema",
        "vm_id",
        "boot_id",
        "stage0_release",
        "generation_read",
        "generation_written",
        "luks_uuid",
        "header_sha256",
        "header_bytes",
        "ssh_host_keys",
        "wireguard",
        "image_plaintext_sha256",
        "rescue_host_key",
        "fs_check",
        "fs_counters_ok",
    }
)
# A recovery's result also names what the owner's key opened, so the client re-pins before
# its commit: the generation record stage 0 read and the launch generation (bare metal; else null).
RECOVERY_RESULT_KEYS = RESULT_KEYS | {"generation_record", "launch_generation"}
# data-volumes/v1: the v2 keys message is the v1 message plus ``volumes``; each
# entry carries exactly VOLUME_ENTRY_KEYS. The v2 result is the v1 result plus ``volumes``, one entry
# of exactly VOLUME_RESULT_KEYS per keys entry.
KEYS_V2_KEYS = KEYS_KEYS | {"volumes"}
VOLUME_ENTRY_KEYS = frozenset(
    {
        "volume_id",
        "device_name",
        "mode",
        "expected_header_sha256",
        "volume_key",
        "generation_floor",
        "mount_path",
        "accept_counters",
    }
)
VOLUME_RESULT_KEYS = frozenset(
    {
        "volume_id",
        "device_name",
        "mode",
        "status",
        "refusal",
        "luks_uuid",
        "header_sha256",
        "header_bytes",
        "generation_read",
        "generation_written",
        "generation_record",
        "fs_check",
        "fs_counters_ok",
        "mount_path",
        "mount_error",
    }
)
DATA_DEVICE_PREFIX = "ovol-"

# The mount-path rule (the shared vectors tests/fixtures/owner-vm-volume-mount-paths.v1.json): 2-255
# bytes, absolute, no trailing slash, at most 16 components of [A-Za-z0-9._-]{1,128}, none "." or "..";
# not one of the system directories below, and not under the ones whose contents the owner OS needs or
# hides (a tmpfs over /tmp; /var/run and /var/lock are links into /run). "/lib*/" is the four lib
# directories the exact list names.
MOUNT_PATH_MAX_BYTES = 255
MOUNT_PATH_MAX_COMPONENTS = 16
MOUNT_PATH_REFUSED = frozenset(
    {
        "/",
        "/bin",
        "/boot",
        "/dev",
        "/etc",
        "/lib",
        "/lib32",
        "/lib64",
        "/libx32",
        "/proc",
        "/root",
        "/run",
        "/sbin",
        "/sys",
        "/tmp",
        "/usr",
        "/var",
        "/var/run",
        "/var/lock",
        "/var/tmp",
        "/var/lib",
        "/var/log",
        "/var/cache",
    }
)
MOUNT_PATH_REFUSED_UNDER = (
    "/bin/",
    "/boot/",
    "/dev/",
    "/etc/",
    "/lib/",
    "/lib32/",
    "/lib64/",
    "/libx32/",
    "/proc/",
    "/run/",
    "/sbin/",
    "/sys/",
    "/usr/",
    "/tmp/",
    "/var/tmp/",
    "/var/run/",
    "/var/lock/",
)
_MOUNT_COMPONENT = re.compile(r"[A-Za-z0-9._-]{1,128}")


# The Chutes validator's final refusal of an os_mode ready or a seal: HTTP 409
# with exactly {"detail": {"schema", "code", "final": true}}. Only that form ends stage 0's retries;
# each code maps to the stage-0 refusal it reports.
GUEST_REFUSAL_STATUS = 409
GUEST_REFUSAL_SCHEMA = PREFIX + "guest-refusal"
GUEST_FINAL_CODES = {
    "vm_generation_stale": "launch_refused",
    "vm_guest_authority_ended": "launch_refused",
    "vm_owner_mode_required": "launch_refused",
    "vm_policy_not_installed": "launch_refused",
    "vm_mount_required_missing": "launch_refused",
    "vm_mount_luks_identity_invalid": "launch_refused",
    "vm_mount_luks_identity_changed": "launch_refused",
    "vm_mount_generation_invalid": "launch_refused",
    "vm_mount_generation_stale": "generation_stale",
}


class LaunchRefused(Exception):
    """The Chutes validator refused this launch's ready or seal for good: stage 0 stops retrying and
    reports ``refusal``."""

    def __init__(self, api_code: str):
        self.api_code = api_code
        self.refusal = GUEST_FINAL_CODES[api_code]
        super().__init__(f"the Chutes validator refused this launch: {api_code}")


def final_refusal(status: int, body: bytes):
    """The Chutes validator's code of a final refusal (exactly the 409 form), else None
    (retryable)."""
    if status != GUEST_REFUSAL_STATUS:
        return None
    try:
        document = json.loads(body)
    except (ValueError, UnicodeDecodeError):
        return None
    if not isinstance(document, dict) or set(document) != {"detail"}:
        return None
    detail = document["detail"]
    if (
        not isinstance(detail, dict)
        or set(detail) != {"schema", "code", "final"}
        or detail["schema"] != GUEST_REFUSAL_SCHEMA
        or detail["final"] is not True
        or not isinstance(detail["code"], str)
        or detail["code"] not in GUEST_FINAL_CODES
    ):
        return None
    return detail["code"]


class Refusal(Exception):
    """A refusal with its fixed code. ``status`` is the HTTP status of the answer."""

    def __init__(self, code: str, status: int = 409):
        if code not in REFUSAL_CODES and code not in HTTP_ONLY_CODES:
            raise ValueError(f"unknown stage-0 refusal {code!r}")
        self.code = code
        self.status = status
        super().__init__(f"stage 0 refused: {code}")

    def body(self) -> dict:
        return {"refusal": self.code}


# --- primitives ------------------------------------------------------------------------------------


def canonical(value) -> bytes:
    """The owner client's canonical JSON (the Chutes SDK's)."""
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def b64(data: bytes) -> str:
    return base64.b64encode(bytes(data)).decode("ascii")


def unb64(value, size: Optional[int] = None) -> bytes:
    """Strict standard base64 (the client's ``unb64``); ``size`` pins the decoded length."""
    if not isinstance(value, str) or len(value) > 1 << 20 or not _B64.fullmatch(value):
        raise ValueError("not standard base64 text")
    try:
        raw = base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError):
        raise ValueError("not standard base64 text") from None
    if size is not None and len(raw) != size:
        raise ValueError(f"does not decode to {size} bytes")
    return raw


def _no_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key {key!r}")
        result[key] = value
    return result


def parse_json(raw: bytes):
    """Strict JSON: UTF-8, no NaN/Infinity, no duplicate keys, bounded."""
    if not isinstance(raw, (bytes, bytearray)) or len(raw) > MAX_DOCUMENT_BYTES:
        raise ValueError("document out of bounds")

    def constant(name):
        raise ValueError(f"{name} is not JSON")

    return json.loads(
        bytes(raw).decode("utf-8"),
        parse_constant=constant,
        object_pairs_hook=_no_duplicates,
    )


def is_hex64(value) -> bool:
    return isinstance(value, str) and _HEX64.fullmatch(value) is not None


def canonical_uuid(value) -> bool:
    if not isinstance(value, str):
        return False
    try:
        return str(UUID(value)) == value
    except (ValueError, AttributeError, TypeError):
        return False


def is_int(value, minimum: int = 0) -> bool:
    return type(value) is int and value >= minimum


def valid_mount_path(path) -> bool:
    """The data-volume mount-path rule, checked by every layer alike."""
    if (
        not isinstance(path, str)
        or not path.isascii()
        or not 2 <= len(path) <= MOUNT_PATH_MAX_BYTES
        or not path.startswith("/")
        or path.endswith("/")
    ):
        return False
    components = path[1:].split("/")
    if len(components) > MOUNT_PATH_MAX_COMPONENTS or any(
        component in (".", "..") or not _MOUNT_COMPONENT.fullmatch(component)
        for component in components
    ):
        return False
    return path not in MOUNT_PATH_REFUSED and not path.startswith(
        MOUNT_PATH_REFUSED_UNDER
    )


def data_device_name(volume_id: str) -> str:
    """``ovol-<hex>``: the GCE disk and device name of a data volume."""
    return DATA_DEVICE_PREFIX + UUID(volume_id).hex


def claim_key_set_sha256(key_set) -> str:
    """H(set); the set is a sorted list of distinct SPKI sha256 hex values."""
    if (
        not isinstance(key_set, (list, tuple))
        or not 1 <= len(key_set) <= MAX_KEY_SET
        or any(not is_hex64(item) for item in key_set)
        or list(key_set) != sorted(set(key_set))
    ):
        raise ValueError(
            "a claim key set is a sorted list of distinct SPKI sha256 values"
        )
    return sha256_hex(
        CLAIM_KEY_SET_LABEL.encode("ascii") + b"\0" + canonical(list(key_set))
    )


def signing_bytes(message: dict) -> bytes:
    body = {key: value for key, value in message.items() if key != "signature"}
    return message["schema"].encode("ascii") + b"\n" + canonical(body)


def verify_ed25519(message: dict, public_key) -> bool:
    from cryptography.exceptions import InvalidSignature

    try:
        public_key.verify(unb64(message["signature"], 64), signing_bytes(message))
    except (InvalidSignature, ValueError, KeyError, TypeError):
        return False
    return True


def message_sha256(message: dict) -> str:
    return sha256_hex(canonical(message))


def ed25519_from_spki(der: bytes):
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ed25519

    key = serialization.load_der_public_key(der)
    if not isinstance(key, ed25519.Ed25519PublicKey):
        raise ValueError("the claim key is not an Ed25519 key")
    return key


# --- the claim (claim-check) -----------------------------------------------------------------------


@dataclass(frozen=True)
class Claim:
    vm_id: str
    mode: str
    rescue: bool
    resume_first_claim: bool
    stage0_spki_sha256: str
    expected_header_sha256: Optional[str]
    source_sha256: Optional[str]
    claim_key_set: tuple
    claim_key_set_sha256: str
    claim_key_spki_sha256: str
    public_key: object = field(repr=False, compare=False)
    sha256: str = ""


def parse_claim(raw: bytes) -> Claim:
    """The claim-check's shape and OCK signature. Any shape or signature failure is
    ``claim_signature_invalid``;
    a key outside the set it names is ``claim_key_unexpected``. The binding checks (vm_id, H(set),
    SPKI) are the caller's, against its own identity."""
    bad = Refusal("claim_signature_invalid")
    try:
        message = parse_json(raw)
    except (ValueError, UnicodeDecodeError):
        raise bad from None
    if not isinstance(message, dict) or set(message) != CLAIM_KEYS:
        raise bad
    if message["schema"] != CLAIM_SCHEMA or not canonical_uuid(message["vm_id"]):
        raise bad
    mode, rescue, resume = (
        message["mode"],
        message["rescue"],
        message["resume_first_claim"],
    )
    if mode not in CLAIM_MODES or type(rescue) is not bool or type(resume) is not bool:
        raise bad
    expected = message["expected_header_sha256"]
    if mode == "first_claim" and (expected is not None or rescue):
        raise bad
    # unlock and recover name a LUKS2 header (the pin; for a recovery, the header the client observed)
    if mode in ("unlock", "recover") and (not is_hex64(expected) or resume):
        raise bad
    # A first claim names its image (or null: the seed); an unlock or a recovery names none.
    source_digest = message["source_sha256"]
    if source_digest is not None and (
        mode != "first_claim" or not is_hex64(source_digest)
    ):
        raise bad
    if not is_hex64(message["nonce"]) or not is_hex64(message["stage0_spki_sha256"]):
        raise bad
    try:
        key_set_sha256 = claim_key_set_sha256(message["claim_key_set"])
        key_der = unb64(message["claim_key"])
        public_key = ed25519_from_spki(key_der)
    except (ValueError, TypeError):
        raise bad from None
    if not verify_ed25519(message, public_key):
        raise bad
    spki_sha256 = sha256_hex(key_der)
    if spki_sha256 not in message["claim_key_set"]:
        raise Refusal("claim_key_unexpected")
    return Claim(
        vm_id=message["vm_id"],
        mode=mode,
        rescue=rescue,
        resume_first_claim=resume,
        stage0_spki_sha256=message["stage0_spki_sha256"],
        expected_header_sha256=expected,
        source_sha256=source_digest,
        claim_key_set=tuple(message["claim_key_set"]),
        claim_key_set_sha256=key_set_sha256,
        claim_key_spki_sha256=spki_sha256,
        public_key=public_key,
        sha256=message_sha256(message),
    )


# --- the keys message (the keys check) -------------------------------------------------------------


@dataclass
class ImageSource:
    url: str
    ciphertext_sha256: str
    plaintext_sha256: str
    plaintext_bytes: int
    header_sha256: str
    image_key: bytearray = field(repr=False)


@dataclass
class VolumeKey:
    """One data volume of a v2 keys message."""

    volume_id: str
    device_name: str
    mode: str
    expected_header_sha256: Optional[str]
    generation_floor: int
    mount_path: str
    accept_counters: bool
    volume_key: bytearray = field(repr=False)

    def zero(self) -> None:
        self.volume_key[:] = b"\0" * len(self.volume_key)


@dataclass
class Keys:
    vm_id: str
    boot_id: str
    claim_sha256: str
    generation_floor: int
    source: Optional[object]  # None (unlock, rescue), "seed" or an ImageSource
    volume_key: bytearray = field(repr=False)
    authorized_keys: dict = field(default_factory=dict)
    wireguard_peers: list = field(default_factory=list)
    # data-volumes/v1: the message's version (a v1 message means no volumes) and its volumes.
    version: int = 1
    volumes: list = field(default_factory=list)

    def zero(self) -> None:
        """Zero stage 0's own copies of the keys (best effort). The request body, its base64
        text, the decoded intermediate bytes and what cryptography and cryptsetup hold are immutable or
        foreign copies that stay in memory until reused; after the handover that memory is readable
        only by the owner, who holds these keys. No key is ever logged. Every data volume's key
        is zeroed too."""
        self.volume_key[:] = b"\0" * len(self.volume_key)
        if isinstance(self.source, ImageSource):
            key = self.source.image_key
            key[:] = b"\0" * len(key)
        for volume in self.volumes:
            volume.zero()


def valid_ssh_line(line) -> bool:
    """One OpenSSH public key line ``<type> <base64> [comment]``, no options, no control bytes."""
    if (
        not isinstance(line, str)
        or not 1 <= len(line) <= 16384
        or not line.isprintable()
    ):
        return False
    fields = line.split()
    if len(fields) < 2 or fields[0] not in SSH_KEY_TYPES:
        return False
    try:
        unb64(fields[1])
    except ValueError:
        return False
    return True


def source_sha256(source) -> Optional[str]:
    """The claim's ``source_sha256`` of a parsed keys source: null for the seed or no source (an unlock),
    else sha256(canonical ``{type: image, ciphertext_sha256, plaintext_sha256, plaintext_bytes,
    header_sha256}``)."""
    if source is None or source == "seed":
        return None
    document = {
        "type": "image",
        "ciphertext_sha256": source.ciphertext_sha256,
        "plaintext_sha256": source.plaintext_sha256,
        "plaintext_bytes": source.plaintext_bytes,
        "header_sha256": source.header_sha256,
    }
    if set(document) != SOURCE_DIGEST_KEYS:  # pragma: no cover - a programming error
        raise ValueError("source digest keys differ from the closed set")
    return sha256_hex(canonical(document))


def _parse_source(value, mode: str):
    if mode != "first_claim":
        if value is not None:
            raise ValueError("an unlock carries no source")
        return None
    if value == {"type": "seed"}:
        return "seed"
    if (
        not isinstance(value, dict)
        or set(value) != IMAGE_SOURCE_KEYS
        or value["type"] != "image"
    ):
        raise ValueError("a first claim names the seed or one image")
    url = value["url"]
    if (
        not isinstance(url, str)
        or not url.startswith("https://")
        or len(url) > 8192
        or not url.isprintable()
    ):
        raise ValueError("the image URL is not an https URL")
    for name in ("ciphertext_sha256", "plaintext_sha256", "header_sha256"):
        if not is_hex64(value[name]):
            raise ValueError(f"{name} is not a sha256")
    if not is_int(value["plaintext_bytes"], 1):
        raise ValueError("plaintext_bytes is not a positive integer")
    return ImageSource(
        url=url,
        ciphertext_sha256=value["ciphertext_sha256"],
        plaintext_sha256=value["plaintext_sha256"],
        plaintext_bytes=value["plaintext_bytes"],
        header_sha256=value["header_sha256"],
        image_key=bytearray(unb64(value["image_key"], 32)),
    )


def _parse_volume(item, *, rescue: bool) -> VolumeKey:
    """One v2 keys entry: exactly its keys, ``device_name`` = ``ovol-<hex>`` of its
    ``volume_id``, the mode's header and floor rules, a valid mount path, ``accept_counters`` only with
    ``open``/``recover`` and a 32-byte key. A rescue claim names only ``open``/``recover``.
    """
    if not isinstance(item, dict) or set(item) != VOLUME_ENTRY_KEYS:
        raise ValueError("a volume entry carries exactly its keys")
    volume_id, mode = item["volume_id"], item["mode"]
    if not canonical_uuid(volume_id) or item["device_name"] != data_device_name(
        volume_id
    ):
        raise ValueError("a volume entry names its volume and that volume's device")
    if mode not in (RESCUE_VOLUME_MODES if rescue else VOLUME_MODES):
        raise ValueError("unknown volume mode")
    expected, floor = item["expected_header_sha256"], item["generation_floor"]
    if mode in ("open", "recover"):
        if not is_hex64(expected):
            raise ValueError("open and recover name a LUKS2 header")
    elif expected is not None:
        raise ValueError("a first use names no header")
    if mode == "open":
        floor_ok = is_int(floor, 1)
    elif mode == "recover":
        floor_ok = is_int(floor)
    else:
        floor_ok = is_int(floor) and floor == 0
    if not floor_ok:
        raise ValueError("the volume's generation floor does not fit its mode")
    if not valid_mount_path(item["mount_path"]):
        raise ValueError("the volume's mount path breaks the rule")
    accept = item["accept_counters"]
    if type(accept) is not bool or (accept and mode not in RESCUE_VOLUME_MODES):
        raise ValueError("accept_counters is a boolean, true only for open or recover")
    return VolumeKey(
        volume_id=volume_id,
        device_name=item["device_name"],
        mode=mode,
        expected_header_sha256=expected,
        generation_floor=floor,
        mount_path=item["mount_path"],
        accept_counters=accept,
        volume_key=bytearray(unb64(item["volume_key"], 32)),
    )


def _parse_volumes(
    value, *, rescue: bool, max_volumes: int, os_key: bytearray, into: list
) -> None:
    """The v2 ``volumes`` list into ``into`` (0 to ``max_volumes`` entries, sorted by ``volume_id``,
    each key distinct from the OS key and every other entry's); the caller zeroes ``into`` on failure.
    """
    if not isinstance(value, list) or len(value) > max_volumes:
        raise ValueError("volumes is a list of at most data_volumes.max entries")
    for item in value:
        into.append(_parse_volume(item, rescue=rescue))
    ids = [entry.volume_id for entry in into]
    if ids != sorted(set(ids)):
        raise ValueError("the volumes are sorted by volume_id, each named once")
    keys = [os_key] + [entry.volume_key for entry in into]
    for index, key in enumerate(keys):
        if any(key == other for other in keys[index + 1 :]):
            raise ValueError("every volume key is distinct")


def parse_keys(raw: bytes, claim: Claim, *, boot_id: str, max_volumes: int = 0) -> Keys:
    """The keys check: the keys message, signed by the claiming OCK, naming this boot and this claim. Any
    failure is ``claim_key_mismatch``; a valid message whose source does not hash to the claim's
    ``source_sha256`` (the ownership event's) is ``image_source_mismatch``. Either way the message is
    refused unread: no key is used. A v1 message means no data volumes; a v2 message
    (``chutes-owner-vm/v2/keys``) also names 0 to ``max_volumes`` data volumes.
    """
    bad = Refusal("claim_key_mismatch")
    try:
        message = parse_json(raw)
    except (ValueError, UnicodeDecodeError):
        raise bad from None
    if not isinstance(message, dict):
        raise bad
    schema = message.get("schema")
    if schema == KEYS_SCHEMA:
        version, expected_keys = 1, KEYS_KEYS
    elif schema == KEYS_V2_SCHEMA:
        version, expected_keys = 2, KEYS_V2_KEYS
    else:
        raise bad
    if set(message) != expected_keys:
        raise bad
    if not verify_ed25519(message, claim.public_key):
        raise bad
    if (
        message["vm_id"] != claim.vm_id
        or message["boot_id"] != boot_id
        or message["claim_sha256"] != claim.sha256
        or not is_int(message["generation_floor"])
    ):
        raise bad
    authorized = message["authorized_keys"]
    peers = message["wireguard_peers"]
    source = volume_key = None
    volumes: list = []

    def zero_decoded() -> None:
        if volume_key is not None:
            volume_key[:] = b"\0" * len(volume_key)
        if isinstance(source, ImageSource):
            source.image_key[:] = b"\0" * len(source.image_key)
        for entry in volumes:
            entry.zero()

    try:
        if not isinstance(authorized, dict) or set(authorized) != {ROOT_USER}:
            raise ValueError("v1 carries root keys only")
        lines = authorized[ROOT_USER]
        if (
            not isinstance(lines, list)
            or not 1 <= len(lines) <= MAX_AUTHORIZED_KEYS
            or not all(valid_ssh_line(line) for line in lines)
        ):
            raise ValueError("authorized keys")
        if (
            not isinstance(peers, list)
            or not 1 <= len(peers) <= MAX_WIREGUARD_PEERS
            or len(set(map(str, peers))) != len(peers)
        ):
            raise ValueError("wireguard peers")
        decoded_peers = [unb64(peer, 32) for peer in peers]
        source = _parse_source(message["source"], claim.mode)
        volume_key = bytearray(unb64(message["volume_key"], 32))
        if version == 2:
            _parse_volumes(
                message["volumes"],
                rescue=claim.rescue,
                max_volumes=max_volumes,
                os_key=volume_key,
                into=volumes,
            )
    except (ValueError, TypeError, KeyError):
        zero_decoded()
        raise bad from None
    if source_sha256(source) != claim.source_sha256:
        zero_decoded()
        raise Refusal("image_source_mismatch")
    return Keys(
        vm_id=message["vm_id"],
        boot_id=message["boot_id"],
        claim_sha256=message["claim_sha256"],
        generation_floor=message["generation_floor"],
        source=source,
        volume_key=volume_key,
        authorized_keys={ROOT_USER: list(lines)},
        wireguard_peers=decoded_peers,
        version=version,
        volumes=volumes,
    )


# --- commit / rescue-commit ----------------------------------------------------------------------


def parse_commit(raw: bytes, claim: Claim, *, rescue: bool, result_sha256: str) -> str:
    """The commit or rescue-commit: ``{schema, result_sha256, signature}`` signed by the claiming OCK,
    of the kind the claim asked for and naming this boot's result. Anything else is
    ``commit_mismatch``.
    """
    bad = Refusal("commit_mismatch")
    try:
        message = parse_json(raw)
    except (ValueError, UnicodeDecodeError):
        raise bad from None
    schema = RESCUE_COMMIT_SCHEMA if rescue else COMMIT_SCHEMA
    if (
        not isinstance(message, dict)
        or set(message) != COMMIT_KEYS
        or message["schema"] != schema
    ):
        raise bad
    if claim.rescue != rescue or not verify_ed25519(message, claim.public_key):
        raise bad
    if message["result_sha256"] != result_sha256:
        raise bad
    return message["result_sha256"]


# --- documents stage 0 serves ------------------------------------------------------------------------


def result_document(
    *,
    vm_id: str,
    boot_id: str,
    stage0_release: str,
    generation_read: int,
    generation_written: int,
    luks_uuid: str,
    header_sha256: str,
    header_bytes: int,
    ssh_host_key: str,
    wireguard: dict,
    image_plaintext_sha256: Optional[str],
    rescue_host_key: Optional[str],
    fs_check: Optional[str],
    fs_counters_ok: bool,
    recovery: Optional[dict] = None,
    volumes: Optional[list] = None,
) -> dict:
    """``chutes-owner-vm/v1/claim-result`` with exactly its keys; a recovery's also carries
    ``recovery`` = ``{generation_record, launch_generation}`` (``RECOVERY_RESULT_KEYS``). The answer to
    a v2 keys message (``volumes`` not None, possibly empty) is ``chutes-owner-vm/v2/claim-result``: the
    same keys plus ``volumes``, one entry per keys entry in ``volume_id`` order.
    """
    if generation_written != generation_read + 1:
        raise ValueError("a result writes exactly one generation more than it read")
    if volumes is not None and (
        any(set(entry) != VOLUME_RESULT_KEYS for entry in volumes)
        or [entry["volume_id"] for entry in volumes]
        != sorted({entry["volume_id"] for entry in volumes})
    ):  # pragma: no cover - a programming error
        raise ValueError("volume results differ from their closed set or order")
    document = {
        "schema": RESULT_SCHEMA if volumes is None else RESULT_V2_SCHEMA,
        "vm_id": vm_id,
        "boot_id": boot_id,
        "stage0_release": stage0_release,
        "generation_read": generation_read,
        "generation_written": generation_written,
        "luks_uuid": luks_uuid,
        "header_sha256": header_sha256,
        "header_bytes": header_bytes,
        "ssh_host_keys": [ssh_host_key],
        "wireguard": wireguard,
        "image_plaintext_sha256": image_plaintext_sha256,
        "rescue_host_key": rescue_host_key,
        "fs_check": fs_check,
        "fs_counters_ok": fs_counters_ok,
    }
    if recovery is not None:
        document.update(recovery)
    expected = RESULT_KEYS if recovery is None else RECOVERY_RESULT_KEYS
    if volumes is not None:
        document["volumes"] = [dict(entry) for entry in volumes]
        expected = expected | {"volumes"}
    if set(document) != expected:  # pragma: no cover - a programming error
        raise ValueError("result keys differ from the closed set")
    return document


def status_document(
    *,
    stage: str,
    boot_id: str,
    release: str,
    launch_generation: Optional[int],
    refusal: Optional[str],
) -> dict:
    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage!r}")
    return {
        "stage": stage,
        "boot_id": boot_id,
        "release": release,
        "launch_generation": launch_generation,
        "refusal": refusal,
    }
