"""The guest's side of a Chutes-managed volume key release (custody ``chutes_vault``).

The key service releases a volume key K only to an attested guest in its signed trust catalog, for
this open's X25519 key and for an image digest (and installed SSH key) the owner's latest signed
approval allows; the validator relays the answer and cannot open or alter it. ``open_release``
accepts an answer only when the service signature verifies under the measured
``CHUTES_KEY_VAULT_KEY`` for this envelope, context, volume, ``kid`` and the volume's approval key
(the open context's, version 2: the service checked it is the key sealed into the volume, which is
the only key whose approvals open it), the approval matches this volume, digest and key, and the
envelope opens to a 32-byte key. It returns K (a ``bytearray`` the caller zeroes), the approval
document, its hash, the ``kid`` and the approval key.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any, Optional

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519, x25519

VOLUME_KEY_BYTES = 32
POLICY_ID = hashlib.sha256(b"chutes-key-vault/v1").hexdigest()
SUBJECT_KIND = "volume_key"
KEY_EPOCH = 1
RELEASE_KEYS = frozenset({"envelope", "signature", "approval"})
# The service's own answer also names the admitting catalog entry; a relay may pass it on.
OPTIONAL_RELEASE_KEYS = frozenset({"entry"})
SIGNED_KEYS = frozenset(
    {
        "envelope_sha256",
        "context_sha256",
        "volume_id",
        "kid",
        "approval_sha256",
        "approval_key",
    }
)
APPROVAL_SCHEMA = "chutes-volume-approval/v1"
APPROVAL_KEYS = frozenset(
    {"schema", "volume_id", "owner_id", "sequence", "images", "ssh_keys", "issued_at"}
)
SIGNED_OBJECT_KEYS = frozenset({"document", "signature"})
MAX_IMAGES = 32
MAX_SSH_KEYS = 16
MAX_SEQUENCE = 2**31 - 1
MAX_APPROVAL_BYTES = 32 * 1024
MAX_SSH_LINE_BYTES = 16384
IMAGE_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
HEX64 = re.compile(r"[0-9a-f]{64}")
_B64URL_KEY = re.compile(r"[A-Za-z0-9_-]{43}")


class ReleaseRejected(ValueError):
    """The answer is not a release of this volume to this open (nothing opens)."""


def b64url(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _raw32(value: Any) -> bytes:
    if not isinstance(value, str) or not _B64URL_KEY.fullmatch(value):
        raise ValueError("not a 32-byte key in base64url")
    raw = base64.urlsafe_b64decode(value + "=")
    if len(raw) != 32 or b64url(raw) != value:
        raise ValueError("not a 32-byte key in base64url")
    return raw


def service_public_key(value: Any) -> ed25519.Ed25519PublicKey:
    """The pinned service key (``CHUTES_KEY_VAULT_KEY``): raw Ed25519, base64url, 43 characters."""
    return ed25519.Ed25519PublicKey.from_public_bytes(_raw32(value))


def service_kid(value: str) -> str:
    """The service key id: the first 16 hex of sha256 of the raw public key."""
    return hashlib.sha256(_raw32(value)).hexdigest()[:16]


def new_recipient() -> tuple[x25519.X25519PrivateKey, str]:
    """A fresh per-open X25519 key pair: the private key and the raw public key in base64url."""
    private = x25519.X25519PrivateKey.generate()
    public = private.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw
    )
    return private, b64url(public)


def canonical(value) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("utf-8")


def ssh_line_sha256(line: str) -> str:
    """The owner store's key hash (``owner_key_store.owner_access_key_sha256``)."""
    return hashlib.sha256(line.encode("utf-8")).hexdigest()


def _unique_strings(values: Any, maximum: int) -> bool:
    return (
        isinstance(values, list)
        and len(values) <= maximum
        and all(isinstance(value, str) for value in values)
        and len(set(values)) == len(values)
    )


def checked_approval(approval: Any, volume_id: str) -> tuple[dict, str]:
    """The approval's document and ``approval_sha256``; its shape and volume only (the service
    verified the owner's signature under the approval key sealed into the volume, and signs the
    hash this returns)."""
    if not isinstance(approval, dict) or set(approval) != SIGNED_OBJECT_KEYS:
        raise ReleaseRejected("the approval is not a signed approval")
    document = approval["document"]
    if not isinstance(document, dict) or set(document) != APPROVAL_KEYS:
        raise ReleaseRejected("the approval document has another field set")
    try:
        raw = canonical(document)
    except (TypeError, ValueError) as exc:
        raise ReleaseRejected("the approval document is not canonical JSON") from exc
    images, ssh_keys, sequence = (
        document["images"],
        document["ssh_keys"],
        document["sequence"],
    )
    if (
        len(raw) > MAX_APPROVAL_BYTES
        or document["schema"] != APPROVAL_SCHEMA
        or document["volume_id"] != volume_id
        or not isinstance(document["owner_id"], str)
        or not document["owner_id"]
        or type(sequence) is not int
        or not 1 <= sequence <= MAX_SEQUENCE
        or type(document["issued_at"]) is not int
        or not _unique_strings(images, MAX_IMAGES)
        or not images
        or not all(IMAGE_DIGEST.fullmatch(image) for image in images)
        or not _unique_strings(ssh_keys, MAX_SSH_KEYS)
        or not all(
            line
            and len(line.encode("utf-8")) <= MAX_SSH_LINE_BYTES
            and not any(character in line for character in "\n\r\x00")
            for line in ssh_keys
        )
        or not isinstance(approval["signature"], str)
    ):
        raise ReleaseRejected("the approval is malformed or names another volume")
    return document, hashlib.sha256(raw).hexdigest()


@dataclass
class Opened:
    """An accepted release: K (zero it after use), the approval, its hash, the signed ``kid`` (the
    pinned service key's) and the signed approval key (the volume's)."""

    key: bytearray
    approval: dict
    approval_sha256: str
    kid: str
    approval_key: str

    @property
    def ssh_pins(self) -> list[str]:
        """The approved SSH keys as owner-store pins (sha256 of each exact line)."""
        return sorted({ssh_line_sha256(line) for line in self.approval["ssh_keys"]})

    def zero(self) -> None:
        for index in range(len(self.key)):
            self.key[index] = 0


def open_release(
    release: Any,
    *,
    recipient_private_key: x25519.X25519PrivateKey,
    vault_public_b64url: str,
    context_sha256: str,
    volume_id: str,
    image_digest: str,
    ssh_key_sha256: Optional[str],
    approval_key: str,
) -> Opened:
    """Verify the service-signed release and open K (module docstring); raises
    ``ReleaseRejected`` on any mismatch, before anything opens."""
    from chutes_guest_common.custody_crypto import canonical_sha256
    from chutes_guest_common.custody_crypto import key_id as der_key_id
    from chutes_guest_common.custody_crypto import open_envelope, verify_document

    if (
        not isinstance(release, dict)
        or not RELEASE_KEYS <= set(release) <= RELEASE_KEYS | OPTIONAL_RELEASE_KEYS
    ):
        raise ReleaseRejected("the answer is not a key service release")
    if not isinstance(image_digest, str) or not IMAGE_DIGEST.fullmatch(image_digest):
        raise ReleaseRejected("the asserted image digest is malformed")
    if ssh_key_sha256 is not None and not (
        isinstance(ssh_key_sha256, str) and HEX64.fullmatch(ssh_key_sha256)
    ):
        raise ReleaseRejected("the asserted SSH key hash is malformed")
    try:
        public = service_public_key(vault_public_b64url)
        kid = service_kid(vault_public_b64url)
    except ValueError as exc:
        raise ReleaseRejected("the pinned key service key is malformed") from exc
    try:
        _raw32(approval_key)
    except ValueError as exc:
        raise ReleaseRejected("the volume's approval key is malformed") from exc
    envelope = release["envelope"]
    if not isinstance(envelope, dict):
        raise ReleaseRejected("the release carries no envelope")
    try:
        signed = verify_document(release["signature"], {der_key_id(public): public})
    except Exception as exc:  # noqa: BLE001 - every failure is a rejection
        raise ReleaseRejected("the release is not signed by the key service") from exc
    document, approval_sha256 = checked_approval(release["approval"], volume_id)
    try:
        envelope_sha256 = canonical_sha256(envelope)
    except (TypeError, ValueError) as exc:
        raise ReleaseRejected("the envelope is not canonical JSON") from exc
    if signed != {
        "envelope_sha256": envelope_sha256,
        "context_sha256": context_sha256,
        "volume_id": volume_id,
        "kid": kid,
        "approval_sha256": approval_sha256,
        "approval_key": approval_key,
    }:
        raise ReleaseRejected(
            "the signed release is for another open, volume, envelope, approval or "
            "approval key"
        )
    if image_digest not in document["images"]:
        raise ReleaseRejected("the approval does not name this container image")
    if ssh_key_sha256 is not None and ssh_key_sha256 not in {
        ssh_line_sha256(line) for line in document["ssh_keys"]
    }:
        raise ReleaseRejected("the approval does not name this container's SSH key")
    if (
        envelope.get("envelope_kind") != "release"
        or envelope.get("subject_id") != volume_id
        or envelope.get("subject_kind") != SUBJECT_KIND
        or envelope.get("policy_id") != POLICY_ID
        or envelope.get("key_epoch") != KEY_EPOCH
    ):
        raise ReleaseRejected(
            "the envelope is not a key service release of this volume"
        )
    try:
        volume_key = bytearray(open_envelope(envelope, recipient_private_key))
    except Exception as exc:  # noqa: BLE001
        raise ReleaseRejected(
            "the envelope does not open with this open's key"
        ) from exc
    if len(volume_key) != VOLUME_KEY_BYTES:
        for index in range(len(volume_key)):
            volume_key[index] = 0
        raise ReleaseRejected("the envelope does not hold a volume key")
    return Opened(
        volume_key, document, approval_sha256, signed["kid"], signed["approval_key"]
    )


def passphrase(volume_key: bytearray) -> bytearray:
    """The LUKS passphrase (``ccv1:`` + base64url of K), the escrow keys' shape, in a buffer the
    caller zeroes."""
    encoded = base64.urlsafe_b64encode(bytes(volume_key)).rstrip(b"=")
    return bytearray(b"ccv1:" + encoded)
