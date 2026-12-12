"""Owner-held container volume keys, shared by chutes-provision and chutes-agent.

For a container volume with ``custody: "owner"`` the agent waits, before cryptsetup, for the
owner's key ``K`` (``owner_phrase``): from the owner's client through tokenless ``POST /volume-key``
on chutes-provision (only when the signed ``key_check`` is set and matches), or from the SSH unlock
prompt (``owner_unlock_prompt``), which the agent serves itself.

The services hand a client's key over through ``/run/chutes-volume-keys``, a private guest-memory
tmpfs no container mounts (``0700 root``). Files, all ``0600 root``:

* ``<config_id>.wait``: written by the agent while a placement awaits its volume key: the volume,
  its key label, the ``key_check`` it accepts (null while the volume has none yet: then only the SSH
  prompt can unlock it), the state (``awaiting``, then ``applying`` once the agent took a key, then
  ``applied``) and the deadline.
* ``<config_id>.key``: written by chutes-provision, the 32 raw key bytes of an accepted offer.

Every read-modify-write cycle of either service holds ``fcntl.flock`` on ``.lock``; paths are
opened ``O_NOFOLLOW`` and judged by ``fstat`` (``ImageKeyStore``'s primitives). Nothing here logs.
"""

from __future__ import annotations

import base64
import hmac
import json
import os
import re
from pathlib import Path
from typing import Optional

from chutes_guest_common import owner_phrase
from chutes_guest_common.image_keys import CONFIG_ID_PATTERN, ImageKeyStore
from chutes_guest_common.private_tmpfs import MOUNTINFO

ROOT = Path("/run/chutes-volume-keys")
WAIT_SCHEMA = "chutes.volume-key-wait.v1"
MAX_WAIT_BYTES = 4096
# The request body of POST /volume-key: a config id, a volume id and a 43-character key.
MAX_REQUEST_BYTES = 1024
STATE_AWAITING = "awaiting"
STATE_APPLYING = "applying"
STATE_APPLIED = "applied"
STATES = frozenset({STATE_AWAITING, STATE_APPLYING, STATE_APPLIED})
_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
KEY_CHECK = re.compile(r"[0-9a-f]{64}")
KEY_BYTES = 32


def encode_key(key: bytes) -> str:
    """The wire form of a volume key (``POST /volume-key``'s ``key``): base64url, unpadded."""
    if not isinstance(key, (bytes, bytearray)) or len(key) != KEY_BYTES:
        raise ValueError("a volume key is 32 bytes")
    return base64.urlsafe_b64encode(bytes(key)).decode("ascii").rstrip("=")


def decode_key(value) -> bytes:
    """The 32-byte key of its wire form (padded or not); ``ValueError`` otherwise."""
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]{43}=?", value):
        raise ValueError("a volume key is 43 base64url characters")
    key = base64.urlsafe_b64decode(value.rstrip("=") + "=")
    if len(key) != KEY_BYTES:
        raise ValueError("a volume key is 32 bytes")
    return key


def key_matches(label: str, key, expected) -> bool:
    """Whether ``key`` is the key ``expected`` (a key check) names, in constant time."""
    if not isinstance(expected, str) or not KEY_CHECK.fullmatch(expected):
        return False
    if not isinstance(key, (bytes, bytearray)) or len(key) != KEY_BYTES:
        return False
    return hmac.compare_digest(owner_phrase.key_check(bytes(key), label), expected)


# The outcomes of ``offer_key`` and their HTTP answers on chutes-provision.
ACCEPTED = "accepted"
NO_AWAITING_LAUNCH = "no_awaiting_launch"
KEY_APPLIED = "volume_key_applied"
KEY_INVALID = "volume_key_invalid"
KEY_MISMATCH = "volume_key_mismatch"
KEY_UNSET = "volume_key_unset"


def _valid_wait(document, config_id: str) -> bool:
    return (
        isinstance(document, dict)
        and set(document)
        == {
            "schema",
            "config_id",
            "storage_uuid",
            "label",
            "key_check",
            "state",
            "deadline",
        }
        and document["schema"] == WAIT_SCHEMA
        and document["config_id"] == config_id
        and isinstance(document["storage_uuid"], str)
        and _UUID.fullmatch(document["storage_uuid"]) is not None
        and document["label"] == owner_phrase.volume_label(document["storage_uuid"])
        and (
            document["key_check"] is None
            or (
                isinstance(document["key_check"], str)
                and KEY_CHECK.fullmatch(document["key_check"]) is not None
            )
        )
        and document["state"] in STATES
        and type(document["deadline"]) is int
        and document["deadline"] > 0
    )


class VolumeKeyStore(ImageKeyStore):
    """The hand-off directory (module docstring); ``ImageKeyStore``'s directory, lock and file
    primitives with this module's records."""

    def __init__(
        self, root=ROOT, *, require_private: bool = True, mountinfo: str = MOUNTINFO
    ):
        super().__init__(root, require_private=require_private, mountinfo=mountinfo)

    def _require(self) -> None:
        if not self.available():
            raise RuntimeError(
                f"the volume key hand-off directory {self.root} is not the private tmpfs"
            )

    def key_path(self, config_id: str) -> Path:
        return self._path(config_id, "key")

    def read_wait(self, config_id: str) -> Optional[dict]:
        raw = self._read_bounded(self._path(config_id, "wait"), MAX_WAIT_BYTES)
        if raw is None:
            return None
        try:
            document = json.loads(raw.decode("ascii"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None
        return document if _valid_wait(document, config_id) else None

    def write_wait(self, config_id: str, document: dict) -> None:
        if not _valid_wait(document, config_id):
            raise ValueError("invalid volume key wait record")
        self._write_atomic(
            self._path(config_id, "wait"),
            json.dumps(document, sort_keys=True, separators=(",", ":")).encode("ascii"),
        )

    def discard_locked(self, config_id: str) -> None:
        for suffix in ("key", "wait"):
            path = self._path(config_id, suffix)
            self._unlink(path)
            prefix = f".{path.name}."
            for entry in os.scandir(self.root):
                if (
                    entry.name.startswith(prefix)
                    and entry.name.endswith(".tmp")
                    and not entry.is_dir(follow_symlinks=False)
                ):
                    self._unlink(Path(entry.path))

    # --- the agent's operations ---------------------------------------------------------------

    def open_wait(
        self, config_id: str, storage_uuid: str, key_check: Optional[str], deadline: int
    ) -> None:
        with self.lock():
            self.discard_locked(config_id)
            self.write_wait(
                config_id,
                {
                    "schema": WAIT_SCHEMA,
                    "config_id": config_id,
                    "storage_uuid": storage_uuid,
                    "label": owner_phrase.volume_label(storage_uuid),
                    "key_check": key_check,
                    "state": STATE_AWAITING,
                    "deadline": int(deadline),
                },
            )

    def take_key(self, config_id: str) -> Optional[bytes]:
        """The accepted key once chutes-provision wrote one, else ``None``. It is checked again
        against the record's ``key_check`` (a file that fails is deleted and the wait goes on); on
        success the key file is deleted and the record moves to ``applying``."""
        with self.lock():
            record = self.read_wait(config_id)
            if record is None or record["state"] != STATE_AWAITING:
                raise RuntimeError(
                    "the volume key wait record is missing or not awaiting"
                )
            path = self.key_path(config_id)
            try:
                data = self._read_bounded(path, KEY_BYTES)
            except RuntimeError:
                self._unlink(path)
                return None
            if data is None:
                return None
            self._unlink(path)
            if record["key_check"] is None or not key_matches(
                record["label"], data, record["key_check"]
            ):
                return None
            self.write_wait(config_id, {**record, "state": STATE_APPLYING})
            return data

    def mark(self, config_id: str, state: str) -> None:
        """Move the record to ``state`` (the SSH prompt took a key: ``applying``; opened:
        ``applied``); a missing record is left missing."""
        with self.lock():
            record = self.read_wait(config_id)
            self._unlink(self.key_path(config_id))
            if record is not None:
                self.write_wait(config_id, {**record, "state": state})

    def discard(self, config_id: str) -> None:
        with self.lock():
            self.discard_locked(config_id)


def _wait_outcome(record, now: float) -> Optional[str]:
    if record is None or record["deadline"] <= now:
        return NO_AWAITING_LAUNCH
    if record["state"] != STATE_AWAITING:
        return KEY_APPLIED
    if record["key_check"] is None:
        return KEY_UNSET
    return None


def parse_request(body: bytes) -> Optional[tuple[str, str, str]]:
    """``(config_id, storage_uuid, key)`` of a ``POST /volume-key`` body, else ``None``."""
    if not isinstance(body, (bytes, bytearray)) or len(body) > MAX_REQUEST_BYTES:
        return None
    try:
        document = json.loads(bytes(body).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    if (
        not isinstance(document, dict)
        or set(document) != {"config_id", "storage_uuid", "key"}
        or not all(isinstance(document[name], str) for name in document)
    ):
        return None
    return document["config_id"], document["storage_uuid"], document["key"]


def offer_key(
    store: VolumeKeyStore, config_id, storage_uuid, key, *, now: float
) -> str:
    """chutes-provision's decision on one offered key.

    ``no_awaiting_launch`` (404) for an unknown or malformed placement, another volume, an unusable
    directory or a wait that ended; ``volume_key_applied`` (409) once the agent took a key;
    ``volume_key_unset`` (409) while the volume has no key check yet (only the SSH prompt can set
    its first key); ``volume_key_invalid`` / ``volume_key_mismatch`` (422) for a malformed key or
    one whose check differs; ``accepted`` (202) once written (an identical key again before the
    agent took it is accepted without a rewrite)."""
    if not isinstance(config_id, str) or not CONFIG_ID_PATTERN.fullmatch(config_id):
        return NO_AWAITING_LAUNCH
    if not store.available():
        return NO_AWAITING_LAUNCH
    record = store.read_wait(config_id)
    if record is not None and record["storage_uuid"] != storage_uuid:
        return NO_AWAITING_LAUNCH
    outcome = _wait_outcome(record, now)
    if outcome is not None:
        return outcome
    try:
        raw = decode_key(key)
    except ValueError:
        return KEY_INVALID
    if not key_matches(record["label"], raw, record["key_check"]):
        return KEY_MISMATCH
    with store.lock():
        current = store.read_wait(config_id)
        if current is not None and current["storage_uuid"] != storage_uuid:
            return NO_AWAITING_LAUNCH
        outcome = _wait_outcome(current, now)
        if outcome is not None:
            return outcome
        if current["key_check"] != record["key_check"]:
            return KEY_MISMATCH
        path = store.key_path(config_id)
        if not os.path.lexists(path):
            store._write_atomic(path, raw)
    return ACCEPTED
