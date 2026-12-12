"""Per-volume application-layer encryption of format-4 ChuteFS objects.

The storage node seals format-4 objects at rest, above the LUKS data volume, with a per-volume key
released only to attested storage guests holding a replica (``tracker.fetch_volume_key``): the
validator's, or for a customer-custody volume the customer's authority's. Format-5 objects are
sealed by the client (CFS7, ``chutes_guest_common.chutefs_v5``) and never pass through here.

Container format CFS6 (the only format this module writes or reads):
    MAGIC(4) || attempt_salt(32) || [ len(4, big-endian) || AES-GCM(subkey, nonce=counter, aad) ]*
The last frame is an authenticated terminal frame carrying the plaintext length and the data-frame
count, so whole-frame tail truncation cannot look like a clean EOF. The per-object placement salt is
not stored in the file: the tracker holds it and the reader supplies it on every read, authenticated
only through the AEAD, so the host cannot choose the key derivation. Every sealing attempt draws a
fresh 32-byte attempt salt, stored right after the magic, and derives its own subkey
HKDF-SHA256(volume_key, salt=mix_attempt_salt(placement_salt, attempt_salt),
info="chutefs-object-v6") (chutes_guest_common.chutefs_attempt); frames use a monotonic 12-byte
counter nonce. Two attempts of one object generation therefore never share an AES-GCM (subkey,
nonce) pair.
Every frame's associated data length-prefixes (format, frame type, volume_id, object_id,
attempt_salt) and the frame counter, so a ciphertext served under another object, an altered
attempt salt or a reordered frame fails the AEAD tag instead of decrypting. A reader authenticates
a container against the tracker-anchored (volume_id, object_id, placement salt), not against one
particular attempt: which attempt's bytes count is decided by the receipts the validator commits.

Magic-less v1 and the CFS2, CFS3 and CFS4 containers are refused before any key operation; their
magics stay registered as retired (chutes_guest_common.chutefs_attempt.RETIRED_MAGICS).
"""

from __future__ import annotations

import base64
import os
import struct
from typing import AsyncIterator, Iterator, Optional

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from chutes_guest_common.chutefs_attempt import ATTEMPT_SALT_DOMAIN  # noqa: F401 - re-exported
from chutes_guest_common.chutefs_attempt import (
    ATTEMPT_SALT_BYTES,
    mix_attempt_salt,
    new_attempt_salt,
)

# Plaintext chunk size for streamed object encryption (the ciphertext chunk is +16 for the GCM tag).
CHUNK_SIZE = 1024 * 1024

MAGIC_V6 = b"CFS6"
_SALT_LEN = 32
_HKDF_INFO_V6 = b"chutefs-object-v6"
_AAD_PREFIX_V6 = b"chutefs-object-v6"
_V6_TERMINAL_MAGIC = b"CFS6END!"
# Magic + attempt salt + terminal frame (length prefix + encrypted 24-byte terminal + GCM tag).
_FIXED_CIPHERTEXT_BYTES = len(MAGIC_V6) + ATTEMPT_SALT_BYTES + 4 + 24 + 16
# Per data frame: length prefix + GCM tag.
_FRAME_OVERHEAD_BYTES = 4 + 16
UNSUPPORTED_CONTAINER = "unsupported ChuteFS container"


def _key_bytes(volume_key_b64: str) -> bytes:
    key = base64.b64decode(volume_key_b64)
    if len(key) != 32:
        raise ValueError("volume key must be 32 bytes (AES-256)")
    return key


def _derive_subkey(volume_key: bytes, salt: bytes, info: bytes) -> bytes:
    """HKDF-SHA256 subkey for one sealing attempt; ``salt`` is the mixed per-attempt salt."""
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=salt, info=info).derive(
        volume_key
    )


def new_salt() -> bytes:
    """A fresh per-object 32-byte placement salt (anchored in the tracker, never in the file)."""
    return os.urandom(_SALT_LEN)


def ciphertext_size_for_plaintext(plaintext_size: int) -> int:
    """Exact CFS6 container bytes for a declared plaintext length."""
    if (
        not isinstance(plaintext_size, int)
        or isinstance(plaintext_size, bool)
        or plaintext_size < 0
    ):
        raise ValueError("plaintext size must be a non-negative integer")
    data_frames = (plaintext_size + CHUNK_SIZE - 1) // CHUNK_SIZE
    return (
        _FIXED_CIPHERTEXT_BYTES + plaintext_size + data_frames * _FRAME_OVERHEAD_BYTES
    )


def max_plaintext_for_ciphertext_limit(ciphertext_limit: int) -> int:
    """Largest plaintext whose exact CFS6 container does not exceed ``ciphertext_limit``."""
    if (
        not isinstance(ciphertext_limit, int)
        or isinstance(ciphertext_limit, bool)
        or ciphertext_limit < ciphertext_size_for_plaintext(0)
    ):
        raise ValueError("ciphertext limit cannot hold an empty CFS6 container")
    low = 0
    high = ciphertext_limit
    while low < high:
        candidate = (low + high + 1) // 2
        if ciphertext_size_for_plaintext(candidate) <= ciphertext_limit:
            low = candidate
        else:
            high = candidate - 1
    return low


def _aad_v6(
    volume_id: str, object_id: str, attempt_salt: bytes, counter: int, frame_type: bytes
) -> bytes:
    """Length-prefixed frame associated data; the attempt salt follows the object identity."""

    def field(value: bytes) -> bytes:
        return len(value).to_bytes(4, "big") + value

    return b"".join(
        (
            field(_AAD_PREFIX_V6),
            field(frame_type),
            field(volume_id.encode()),
            field(object_id.encode()),
            field(attempt_salt),
            counter.to_bytes(8, "big"),
        )
    )


def _frame_nonce(counter: int) -> bytes:
    return counter.to_bytes(12, "big")


def _attempt_cipher(key: bytes, salt: bytes, attempt_salt: bytes) -> AESGCM:
    return AESGCM(
        _derive_subkey(key, mix_attempt_salt(salt, attempt_salt), _HKDF_INFO_V6)
    )


async def encrypt_async(
    volume_key_b64: str,
    volume_id: str,
    object_id: str,
    salt: bytes,
    plaintext_chunks: AsyncIterator[bytes],
    *,
    attempt_salt: Optional[bytes] = None,
) -> AsyncIterator[bytes]:
    """Async streaming encrypt of one sealing attempt to the CFS6 container.

    ``salt`` is the tracker's placement salt and is not written into the file. ``attempt_salt`` is
    drawn fresh when not given and is written after the magic. Frame boundaries are fixed plaintext
    chunks, so for one attempt salt the bytes do not depend on how the stream was split.
    """
    key = _key_bytes(volume_key_b64)
    attempt_salt = new_attempt_salt() if attempt_salt is None else attempt_salt
    aes = _attempt_cipher(key, salt, attempt_salt)
    yield MAGIC_V6 + attempt_salt
    counter = 0
    total_plaintext = 0
    buffered = bytearray()
    async for chunk in plaintext_chunks:
        if not chunk:
            continue
        buffered.extend(chunk)
        while len(buffered) >= CHUNK_SIZE:
            plaintext = bytes(buffered[:CHUNK_SIZE])
            del buffered[:CHUNK_SIZE]
            sealed = aes.encrypt(
                _frame_nonce(counter),
                plaintext,
                _aad_v6(volume_id, object_id, attempt_salt, counter, b"data"),
            )
            yield struct.pack(">I", len(sealed)) + sealed
            total_plaintext += len(plaintext)
            counter += 1
    if buffered:
        plaintext = bytes(buffered)
        sealed = aes.encrypt(
            _frame_nonce(counter),
            plaintext,
            _aad_v6(volume_id, object_id, attempt_salt, counter, b"data"),
        )
        yield struct.pack(">I", len(sealed)) + sealed
        total_plaintext += len(plaintext)
        counter += 1
    terminal = struct.pack(">8sQQ", _V6_TERMINAL_MAGIC, total_plaintext, counter)
    sealed_terminal = aes.encrypt(
        _frame_nonce(counter),
        terminal,
        _aad_v6(volume_id, object_id, attempt_salt, counter, b"final"),
    )
    yield struct.pack(">I", len(sealed_terminal)) + sealed_terminal


def _reader_taker(sealed_reader: "Iterator[bytes]"):
    """Return a `take(n)` closure that pulls exactly n bytes (or fewer at EOF) from a byte iterator."""
    buf = bytearray()

    def take(n: int) -> bytes:
        while len(buf) < n:
            try:
                buf.extend(next(sealed_reader))
            except StopIteration:
                break
        out = bytes(buf[:n])
        del buf[:n]
        return out

    return take


def _take_frame(take) -> Optional[bytes]:
    length_bytes = take(4)
    if not length_bytes:
        return None
    if len(length_bytes) != 4:
        raise ValueError("truncated ChuteFS object (bad chunk frame)")
    (length,) = struct.unpack(">I", length_bytes)
    if length < 16 or length > CHUNK_SIZE + 16:
        raise ValueError("invalid ChuteFS frame length")
    sealed = take(length)
    if len(sealed) != length:
        raise ValueError("truncated ChuteFS object (short chunk)")
    return sealed


def _decode_v6(
    aes: AESGCM, take, volume_id: str, object_id: str, attempt_salt: bytes
) -> Iterator[bytes]:
    pending = _take_frame(take)
    if pending is None:
        raise ValueError("truncated ChuteFS CFS6 object (missing terminal frame)")
    counter = 0
    total_plaintext = 0
    while True:
        following = _take_frame(take)
        if following is None:
            terminal = aes.decrypt(
                _frame_nonce(counter),
                pending,
                _aad_v6(volume_id, object_id, attempt_salt, counter, b"final"),
            )
            try:
                magic, expected_total, expected_frames = struct.unpack(
                    ">8sQQ", terminal
                )
            except struct.error as exc:
                raise ValueError("invalid ChuteFS CFS6 terminal frame") from exc
            if (
                magic != _V6_TERMINAL_MAGIC
                or expected_total != total_plaintext
                or expected_frames != counter
            ):
                raise ValueError("ChuteFS CFS6 terminal length/frame mismatch")
            return
        plaintext = aes.decrypt(
            _frame_nonce(counter),
            pending,
            _aad_v6(volume_id, object_id, attempt_salt, counter, b"data"),
        )
        total_plaintext += len(plaintext)
        yield plaintext
        counter += 1
        pending = following


def decrypt_stream(
    volume_key_b64: str,
    sealed_reader: "Iterator[bytes]",
    *,
    volume_id: Optional[str] = None,
    object_id: Optional[str] = None,
    salt: Optional[bytes] = None,
) -> Iterator[bytes]:
    """Decrypt a stored CFS6 object under its tracker-anchored ``(volume_id, object_id, salt)``.

    Any other leading bytes -- no magic (v1), a retired magic (CFS2, CFS3, CFS4) or an unregistered
    value -- raise ``ValueError("unsupported ChuteFS container")`` before any key derivation or AES
    operation. The attempt salt is read from the file; an altered one derives another subkey and
    associated data, so the first frame fails its tag instead of yielding plaintext.
    """
    take = _reader_taker(sealed_reader)
    if take(len(MAGIC_V6)) != MAGIC_V6:
        raise ValueError(UNSUPPORTED_CONTAINER)
    if not (volume_id and object_id and salt):
        raise ValueError(
            "CFS6 ChuteFS object requires the tracker-anchored volume_id, object_id and salt"
        )
    attempt_salt = take(ATTEMPT_SALT_BYTES)
    if len(attempt_salt) != ATTEMPT_SALT_BYTES:
        raise ValueError("truncated ChuteFS CFS6 object (missing attempt salt)")
    aes = _attempt_cipher(_key_bytes(volume_key_b64), salt, attempt_salt)
    yield from _decode_v6(aes, take, volume_id, object_id, attempt_salt)
