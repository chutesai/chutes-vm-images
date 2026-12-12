"""Customer images: fetch the owner's AEAD stream and write the plaintext root to ``owner-root``.

The container (the Chutes SDK writes and reads the same format)::

    u32be(len(header)) ‖ header (canonical JSON) ‖ { u8(last) ‖ u32be(len(ciphertext)) ‖ ciphertext }*

The header is ``{schema: chutes-owner-vm/v1/image, plaintext_bytes, plaintext_sha256, chunk_bytes =
4194304, nonce_prefix (8 bytes, hex), os}``; its sha256 is the keys message's ``header_sha256`` and
must match before the first write. Chunk ``i`` is AES-256-GCM under the image key with nonce
``nonce_prefix ‖ u32be(i)`` (derived, never read from the stream) and AAD ``header_sha256 (32 raw
bytes) ‖ u64be(i) ‖ u8(last)``; every chunk but the last carries exactly 4 MiB of plaintext.

Refusals (fixed codes, shared with the Chutes validator and the Chutes SDK's reader): a fetch
that fails ``image_fetch_failed``; a header length out of bounds or a header that is not the
canonical, valid image header ``image_header_invalid``; a header whose sha256 (or plaintext
size and digest) is not the keys message's ``image_header_mismatch``; an image larger than
``owner-root`` ``image_too_large``; a chunk flag, length or tag that is invalid (wrong key, reordered,
flipped flag) or a short chunk before the last ``image_chunk_invalid``; a stream that ends inside a
record or without ``last = 1`` ``image_truncated``; data after the last chunk ``image_trailing_data``;
more plaintext than ``plaintext_bytes`` or too many chunks ``image_too_long``; less plaintext
``image_length_mismatch``; a plaintext or ciphertext digest that differs ``image_digest_mismatch``.
A copied root that is not an ext4 OS root is ``image_incompatible`` (the caller's check).

The fetch (signed-URL BYOVM): the keys message's URL is a V4 signed GET for one pinned
object generation in the environment's GCS image bucket, chosen and signed by the owner's own client.
Stage 0 only connects out, over public TLS: the system CA bundle (Mozilla's set from ca-certificates)
and nothing else, no redirect, no proxy environment. A connection dropped mid-body is
resumed with ``Range: bytes=<received>-`` up to ``FETCH_RESUMES`` times inside the URL's lifetime; a
resumed answer must be the ``206`` of exactly the next byte of the same object (its ``Content-Range``
start, total and ``ETag``), and the running ciphertext digest and the AEAD cover every byte either way.
"""

from __future__ import annotations

import hashlib
import re
import ssl
import struct
from typing import Callable, Iterable, Iterator, Optional

from chutes_owner_vm_stage0 import protocol
from chutes_owner_vm_stage0.protocol import ImageSource, Refusal

IMAGE_SCHEMA = protocol.PREFIX + "image"
CHUNK_BYTES = 4 * 1024 * 1024
TAG_BYTES = 16
MAX_HEADER_BYTES = 4096
MAX_CHUNKS = 2**32 - 1
HEADER_KEYS = frozenset(
    {
        "schema",
        "plaintext_bytes",
        "plaintext_sha256",
        "chunk_bytes",
        "nonce_prefix",
        "os",
    }
)
FETCH_TIMEOUT_SECONDS = 60.0
# A dropped connection is resumed (Range) at most this many times per fetch.
FETCH_RESUMES = 3
# The system CA bundle (ca-certificates); loaded by path, so no SSL_CERT_FILE/SSL_CERT_DIR environment and
# no compiled-in OpenSSL directory of the locked CPython decides what the fetch trusts.
SYSTEM_CA_BUNDLE = "/etc/ssl/certs/ca-certificates.crt"
_CONTENT_RANGE = re.compile(r"bytes ([0-9]+)-([0-9]+)/([0-9]+)")


class _Stream:
    """Exact reads over an iterator of byte chunks; every byte read is hashed (ciphertext sha256)."""

    def __init__(self, chunks: Iterable[bytes]):
        self._chunks: Iterator[bytes] = iter(chunks)
        self._buffer = bytearray()
        self.digest = hashlib.sha256()
        self.total = 0

    def _fill(self, count: int) -> None:
        while len(self._buffer) < count:
            try:
                chunk = next(self._chunks)
            except StopIteration:
                return
            if chunk:
                self._buffer.extend(chunk)

    def read(self, count: int) -> bytes:
        """Up to ``count`` bytes; fewer only at the end of the stream."""
        self._fill(count)
        data = bytes(self._buffer[:count])
        del self._buffer[:count]
        self.digest.update(data)
        self.total += len(data)
        return data

    def read_exact(self, count: int) -> bytes:
        data = self.read(count)
        if len(data) != count:
            raise Refusal("image_truncated")
        return data


def _nonce(prefix: bytes, index: int) -> bytes:
    return prefix + struct.pack(">I", index)


def _aad(header_digest: bytes, index: int, last: bool) -> bytes:
    return header_digest + struct.pack(">QB", index, 1 if last else 0)


def _header(raw: bytes, source: ImageSource) -> dict:
    """The header the keys message names (``image_header_mismatch``), valid and canonical
    (``image_header_invalid``)."""
    if hashlib.sha256(raw).hexdigest() != source.header_sha256:
        raise Refusal("image_header_mismatch")
    bad = Refusal("image_header_invalid")
    try:
        header = protocol.parse_json(raw)
    except (ValueError, UnicodeDecodeError):
        raise bad from None
    if (
        not isinstance(header, dict)
        or set(header) != HEADER_KEYS
        or protocol.canonical(header) != raw
    ):
        raise bad
    if header["schema"] != IMAGE_SCHEMA or header["chunk_bytes"] != CHUNK_BYTES:
        raise bad
    if not protocol.is_int(header["plaintext_bytes"], 1) or not protocol.is_hex64(
        header["plaintext_sha256"]
    ):
        raise bad
    prefix = header["nonce_prefix"]
    if (
        not isinstance(prefix, str)
        or len(prefix) != 16
        or not all(c in "0123456789abcdef" for c in prefix)
    ):
        raise bad
    if -(-header["plaintext_bytes"] // CHUNK_BYTES) > MAX_CHUNKS:
        raise bad
    if (header["plaintext_bytes"], header["plaintext_sha256"]) != (
        source.plaintext_bytes,
        source.plaintext_sha256,
    ):
        raise Refusal("image_header_mismatch")
    return header


def decrypt(
    chunks: Iterable[bytes],
    source: ImageSource,
    *,
    capacity: int,
    write: Callable[[bytes], None],
) -> dict:
    """Read the stream in ``chunks`` and pass each authenticated plaintext chunk to ``write`` in
    order. Returns the header. Raises ``Refusal`` with an ``image_*`` code."""
    from cryptography.exceptions import InvalidTag
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    stream = _Stream(chunks)
    (length,) = struct.unpack(">I", stream.read_exact(4))
    if not 1 <= length <= MAX_HEADER_BYTES:
        raise Refusal("image_header_invalid")
    header = _header(stream.read_exact(length), source)
    if header["plaintext_bytes"] > capacity:
        raise Refusal("image_too_large")
    digest = bytes.fromhex(source.header_sha256)
    prefix = bytes.fromhex(header["nonce_prefix"])
    aead = AESGCM(source.image_key)  # the bytearray itself (Keys.zero clears it)
    plain_digest = hashlib.sha256()
    total, index, seen_last = 0, 0, False
    while True:
        flag = stream.read(1)
        if not flag:
            if not seen_last:
                raise Refusal("image_truncated")
            break
        if seen_last:
            raise Refusal("image_trailing_data")
        if flag[0] not in (0, 1):
            raise Refusal("image_chunk_invalid")
        last = flag[0] == 1
        (size,) = struct.unpack(">I", stream.read_exact(4))
        if not TAG_BYTES < size <= CHUNK_BYTES + TAG_BYTES:
            raise Refusal("image_chunk_invalid")
        if index > MAX_CHUNKS:
            raise Refusal("image_too_long")
        ciphertext = stream.read_exact(size)
        try:
            plain = aead.decrypt(
                _nonce(prefix, index), ciphertext, _aad(digest, index, last)
            )
        except InvalidTag:
            raise Refusal("image_chunk_invalid") from None
        if not last and len(plain) != CHUNK_BYTES:
            raise Refusal("image_chunk_invalid")
        total += len(plain)
        if total > header["plaintext_bytes"]:
            raise Refusal("image_too_long")
        plain_digest.update(plain)
        write(plain)
        index += 1
        seen_last = last
    if total != header["plaintext_bytes"]:
        raise Refusal("image_length_mismatch")
    if plain_digest.hexdigest() != header["plaintext_sha256"]:
        raise Refusal("image_digest_mismatch")
    if stream.digest.hexdigest() != source.ciphertext_sha256:
        raise Refusal("image_digest_mismatch")
    return header


def tls_context(cafile: str = SYSTEM_CA_BUNDLE) -> ssl.SSLContext:
    """Public TLS only: the system CA bundle (the image store is GCS behind public CAs).
    ``cafile`` is the tests' (a local fake store). Integrity comes from the digests and the AEAD,
    never from this channel."""
    return ssl.create_default_context(cafile=cafile)


def _total(response) -> Optional[int]:
    value = response.headers.get("content-length")
    return int(value) if value is not None and value.isdigit() else None


def _resumed(response, received: int, total: Optional[int], etag) -> None:
    """A resumed answer is the 206 of exactly the next byte of the same object."""
    match = _CONTENT_RANGE.fullmatch(response.headers.get("content-range", ""))
    if (
        response.status_code != 206
        or match is None
        or int(match.group(1)) != received
        or (total is not None and int(match.group(3)) != total)
        or response.headers.get("etag") != etag
    ):
        raise Refusal("image_fetch_failed")


def fetch(
    url: str,
    *,
    context: ssl.SSLContext,
    timeout: float = FETCH_TIMEOUT_SECONDS,
    resumes: int = FETCH_RESUMES,
) -> Iterator[bytes]:
    """Stream the signed GET (no redirects, no proxy environment), resuming a dropped connection from the
    next byte; any other failure, or a drop after ``resumes`` resumptions, is ``image_fetch_failed``.
    """
    import httpx

    received, attempts = 0, 0
    total: Optional[int] = None
    etag = None
    try:
        with httpx.Client(
            verify=context, timeout=timeout, follow_redirects=False, trust_env=False
        ) as client:
            while True:
                headers = {"Range": f"bytes={received}-"} if received else {}
                try:
                    with client.stream("GET", url, headers=headers) as response:
                        if received == 0:
                            if response.status_code != 200:
                                raise Refusal("image_fetch_failed")
                            total, etag = _total(response), response.headers.get("etag")
                        else:
                            _resumed(response, received, total, etag)
                        for chunk in response.iter_bytes(1024 * 1024):
                            received += len(chunk)
                            yield chunk
                    return
                except httpx.TransportError:
                    # A dropped connection (a read error, a timeout, a body cut short): resume.
                    attempts += 1
                    if attempts > resumes:
                        raise Refusal("image_fetch_failed") from None
    except httpx.HTTPError:
        raise Refusal("image_fetch_failed") from None
