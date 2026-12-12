"""CFS7 client-side sealing of ChuteFS object format 5. Storage nodes never receive this key.

Wire: ``CFS7`` || attempt_salt(32) || [uint32 frame length || AES-256-GCM frame]* || terminal
frame. The HKDF salt is ``mix_attempt_salt(placement_salt, attempt_salt)``;
every associated-data field is uint32 length prefixed and binds the object identity, the attempt
salt and the frame counter; the final frame authenticates byte count and frame count. The attempt
salt is ``HMAC-SHA256(content key, "chutefs-cfs7-attempt-v1" || u16be(len) || request_id)``, so an
exact retry reproduces the container while a different plaintext (a different request id) never
shares a (subkey, nonce) pair. Only ``CFS7`` is written or read: every other magic is refused
before any frame is opened. All sizes below are bytes; no plaintext metadata leaves clients.
"""
from __future__ import annotations

import hashlib
import hmac
import struct
from collections.abc import Iterable, Iterator
from uuid import UUID
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from .chutefs_attempt import ATTEMPT_SALT_BYTES, mix_attempt_salt

MAGIC_V7 = b"CFS7"
CHUNK_SIZE = 1024 * 1024
TERMINAL_MAGIC_V7 = b"CFS7END!"
LABEL_V7 = b"chutefs-object-v7"
ATTEMPT_LABEL_V7 = b"chutefs-cfs7-attempt-v1"
# magic(4) + attempt salt(32) + terminal frame (4 + 24 + 16); each data frame adds 4 + 16.
FIXED_OVERHEAD_V7 = 80


def _identity(filesystem_id: str, volume_id: str, object_key: str, key_epoch: int):
    for value in (filesystem_id, volume_id):
        if str(UUID(value)) != value:
            raise ValueError("filesystem and volume ids must be canonical UUIDs")
    if type(key_epoch) is not int or not 1 <= key_epoch <= 0xffffffff:
        raise ValueError("key epoch must be a positive uint32")
    if not object_key.startswith(f"jfs/{filesystem_id}/") or len(object_key.encode()) > 1024:
        raise ValueError("object key is not in this filesystem")
    if any(part in ("", ".", "..") for part in object_key.split("/")) or "\x00" in object_key:
        raise ValueError("object key has unsafe components")
    return filesystem_id, volume_id, object_key, key_epoch


def _fields(values) -> bytes:
    return b"".join(len(value).to_bytes(4, "big") + value for value in values)


def _aad(identity, attempt_salt: bytes, counter: int, frame_type: bytes) -> bytes:
    filesystem_id, volume_id, object_key, key_epoch = identity
    return _fields((LABEL_V7, frame_type, filesystem_id.encode(), volume_id.encode(), object_key.encode(),
                    key_epoch.to_bytes(4, "big"), attempt_salt, counter.to_bytes(8, "big")))


def _cipher(key: bytes, salt: bytes, identity):
    """The per-attempt AEAD; ``salt`` is the 32-byte MIXED salt (placement + attempt)."""
    if not isinstance(key, bytes) or len(key) != 32 or not isinstance(salt, bytes) or len(salt) != 32:
        raise ValueError("content key and anchored salt must each be 32 bytes")
    filesystem_id, volume_id, object_key, key_epoch = identity
    info = _fields((LABEL_V7, filesystem_id.encode(), volume_id.encode(), object_key.encode(),
                    key_epoch.to_bytes(4, "big")))
    return AESGCM(HKDF(algorithm=hashes.SHA256(), length=32, salt=salt, info=info).derive(key))


def cfs7_attempt_salt(key: bytes, request_id: str) -> bytes:
    """The attempt salt of one logical upload: keyed over its request id, so an exact retry
    (the same request id) reproduces the container and any other plaintext never shares it."""
    if not isinstance(key, bytes) or len(key) != 32:
        raise ValueError("content key must be 32 bytes")
    if not isinstance(request_id, str):
        raise ValueError("request id must be a string")
    raw = request_id.encode("utf-8")
    if not 1 <= len(raw) <= 0xffff:
        raise ValueError("request id length is outside u16")
    return hmac.new(key, ATTEMPT_LABEL_V7 + len(raw).to_bytes(2, "big") + raw, hashlib.sha256).digest()


def ciphertext_size_v7(size: int) -> int:
    if type(size) is not int or size < 0 or size > (1 << 63) - 1:
        raise ValueError("plaintext size must be a non-negative int64")
    return FIXED_OVERHEAD_V7 + size + ((size + CHUNK_SIZE - 1) // CHUNK_SIZE) * 20


def encrypt_stream_v7(key: bytes, chunks: Iterable[bytes], *, filesystem_id: str, volume_id: str, object_key: str,
                      key_epoch: int, salt: bytes, attempt_salt: bytes) -> Iterator[bytes]:
    identity = _identity(filesystem_id, volume_id, object_key, key_epoch)
    if not isinstance(attempt_salt, bytes) or len(attempt_salt) != ATTEMPT_SALT_BYTES:
        raise ValueError("attempt salt must be 32 bytes")
    cipher = _cipher(key, mix_attempt_salt(salt, attempt_salt), identity)
    yield MAGIC_V7 + attempt_salt
    buffer = bytearray()
    counter = total = 0
    for chunk in chunks:
        if not isinstance(chunk, bytes):
            raise ValueError("content chunks must be bytes")
        for offset in range(0, len(chunk), CHUNK_SIZE):
            buffer.extend(chunk[offset:offset + CHUNK_SIZE])
            if len(buffer) >= CHUNK_SIZE:
                block = bytes(buffer[:CHUNK_SIZE])
                del buffer[:CHUNK_SIZE]
                sealed = cipher.encrypt(counter.to_bytes(12, "big"), block, _aad(identity, attempt_salt, counter, b"data"))
                yield struct.pack(">I", len(sealed)) + sealed
                counter += 1
                total += len(block)
    if buffer:
        sealed = cipher.encrypt(counter.to_bytes(12, "big"), bytes(buffer), _aad(identity, attempt_salt, counter, b"data"))
        yield struct.pack(">I", len(sealed)) + sealed
        counter += 1
        total += len(buffer)
    terminal = struct.pack(">8sQQ", TERMINAL_MAGIC_V7, total, counter)
    sealed = cipher.encrypt(counter.to_bytes(12, "big"), terminal, _aad(identity, attempt_salt, counter, b"final"))
    yield struct.pack(">I", len(sealed)) + sealed


def decrypt_stream_v7(key: bytes, chunks: Iterable[bytes], *, filesystem_id: str, volume_id: str, object_key: str,
                      key_epoch: int, salt: bytes) -> Iterator[bytes]:
    identity = _identity(filesystem_id, volume_id, object_key, key_epoch)
    source = iter(chunks)
    pending = memoryview(b"")

    def take(size):
        nonlocal pending
        output = bytearray()
        while len(output) < size:
            if not pending:
                try:
                    chunk = next(source)
                except StopIteration:
                    break
                if not isinstance(chunk, bytes):
                    raise ValueError("ciphertext chunks must be bytes")
                pending = memoryview(chunk)
                if not pending:
                    continue
            count = min(size - len(output), len(pending))
            output.extend(pending[:count])
            pending = pending[count:]
        return bytes(output)

    # Every other leading magic is refused before any frame.
    if take(4) != MAGIC_V7:
        raise ValueError("not a CFS7 container")
    attempt_salt = take(ATTEMPT_SALT_BYTES)
    if len(attempt_salt) != ATTEMPT_SALT_BYTES:
        raise ValueError("truncated CFS7 attempt salt")
    cipher = _cipher(key, mix_attempt_salt(salt, attempt_salt), identity)
    counter = total = 0
    prior_short = False
    while True:
        header = take(4)
        if len(header) != 4:
            raise ValueError("CFS7 terminal frame is missing")
        length = struct.unpack(">I", header)[0]
        if length < 16 or length > CHUNK_SIZE + 16:
            raise ValueError("CFS7 frame length outside bounds")
        sealed = take(length)
        if len(sealed) != length:
            raise ValueError("truncated CFS7 frame")
        from cryptography.exceptions import InvalidTag
        try:
            block = cipher.decrypt(counter.to_bytes(12, "big"), sealed, _aad(identity, attempt_salt, counter, b"data"))
        except InvalidTag:
            terminal = cipher.decrypt(counter.to_bytes(12, "big"), sealed, _aad(identity, attempt_salt, counter, b"final"))
            if terminal != struct.pack(">8sQQ", TERMINAL_MAGIC_V7, total, counter) or take(1):
                raise ValueError("CFS7 terminal identity/count/trailing data mismatch")
            return
        if not block or prior_short:
            raise ValueError("noncanonical CFS7 data framing")
        prior_short = len(block) < CHUNK_SIZE
        total += len(block)
        counter += 1
        yield block


def derive_metadata_disk_key(wal_key: bytes, filesystem_id: str) -> bytes:
    if str(UUID(filesystem_id)) != filesystem_id or len(wal_key) != 32:
        raise ValueError("invalid metadata key identity")
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=filesystem_id.encode(), info=b"chutefs-meta-disk").derive(wal_key)
