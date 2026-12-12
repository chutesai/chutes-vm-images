"""The customer-image AEAD stream: every reader rule with its fixed refusal code."""

import hashlib
import json
import os
import struct

import pytest
from chutes_owner_vm_stage0 import image, protocol
from chutes_owner_vm_stage0.protocol import ImageSource, Refusal
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

CHUNK = image.CHUNK_BYTES


def encode(plaintext: bytes, key: bytes, *, mutate=None, prefix=b"\x01" * 8):
    """The Chutes SDK's container (owner_vm_image.encrypt_file), written independently here."""
    header = {
        "schema": "chutes-owner-vm/v1/image",
        "plaintext_bytes": len(plaintext),
        "plaintext_sha256": hashlib.sha256(plaintext).hexdigest(),
        "chunk_bytes": CHUNK,
        "nonce_prefix": prefix.hex(),
        "os": "ubuntu-24.04",
    }
    header_bytes = json.dumps(header, sort_keys=True, separators=(",", ":")).encode()
    digest = hashlib.sha256(header_bytes).digest()
    aead = AESGCM(key)
    chunks = [plaintext[i : i + CHUNK] for i in range(0, len(plaintext), CHUNK)] or [
        b""
    ]
    records = []
    for index, chunk in enumerate(chunks):
        last = index == len(chunks) - 1
        nonce = prefix + struct.pack(">I", index)
        aad = digest + struct.pack(">QB", index, 1 if last else 0)
        records.append([1 if last else 0, aead.encrypt(nonce, chunk, aad)])
    if mutate:
        mutate(records)
    stream = (
        struct.pack(">I", len(header_bytes))
        + header_bytes
        + b"".join(struct.pack(">BI", flag, len(ct)) + ct for flag, ct in records)
    )
    source = ImageSource(
        url="https://store.example/i",
        ciphertext_sha256=hashlib.sha256(stream).hexdigest(),
        plaintext_sha256=header["plaintext_sha256"],
        plaintext_bytes=len(plaintext),
        header_sha256=hashlib.sha256(header_bytes).hexdigest(),
        image_key=bytearray(key),
    )
    return stream, source


def pieces(data: bytes, size: int = 1_000_003):
    return [data[i : i + size] for i in range(0, len(data), size)]


def run(stream, source, capacity=1 << 40):
    out = bytearray()
    header = image.decrypt(pieces(stream), source, capacity=capacity, write=out.extend)
    return header, bytes(out)


@pytest.fixture(scope="module")
def plaintext():
    return os.urandom(2 * CHUNK + 12345)


@pytest.fixture(scope="module")
def key():
    return os.urandom(32)


def test_the_stream_decrypts_in_order(plaintext, key):
    stream, source = encode(plaintext, key)
    header, out = run(stream, source)
    assert out == plaintext
    assert header["plaintext_sha256"] == source.plaintext_sha256


def refusal(stream, source, capacity=1 << 40):
    with pytest.raises(Refusal) as refused:
        run(stream, source, capacity)
    return refused.value.code


def test_a_missing_last_chunk_is_truncated(plaintext, key):
    stream, source = encode(plaintext, key, mutate=lambda r: r.pop())
    source.ciphertext_sha256 = hashlib.sha256(stream).hexdigest()
    assert refusal(stream, source) == "image_truncated"


def test_a_cut_record_is_truncated(plaintext, key):
    stream, source = encode(plaintext, key)
    assert refusal(stream[:-7], source) == "image_truncated"


def test_reordered_chunks_do_not_authenticate(plaintext, key):
    def swap(records):
        records[0], records[1] = records[1], records[0]

    stream, source = encode(plaintext, key, mutate=swap)
    assert refusal(stream, source) == "image_chunk_invalid"


def test_a_wrong_key_does_not_authenticate(plaintext, key):
    stream, source = encode(plaintext, key)
    source.image_key = bytearray(os.urandom(32))
    assert refusal(stream, source) == "image_chunk_invalid"


def test_a_flipped_last_flag_does_not_authenticate(plaintext, key):
    def early_last(records):
        records[0][0] = 1

    stream, source = encode(plaintext, key, mutate=early_last)
    assert refusal(stream, source) == "image_chunk_invalid"

    def no_last(records):
        records[-1][0] = 0

    stream, source = encode(plaintext, key, mutate=no_last)
    assert refusal(stream, source) == "image_chunk_invalid"


def test_data_after_the_last_chunk_is_trailing_data(plaintext, key):
    stream, source = encode(plaintext, key)
    assert refusal(stream + b"\x00", source) == "image_trailing_data"


def test_a_longer_plaintext_than_the_header_is_too_long(key):
    data = os.urandom(CHUNK + 10)
    stream, source = encode(data, key)
    # A header that claims less than the stream carries (re-signed consistently by the owner).
    header_len = struct.unpack(">I", stream[:4])[0]
    header = json.loads(stream[4 : 4 + header_len])
    header["plaintext_bytes"] = CHUNK
    header_bytes = json.dumps(header, sort_keys=True, separators=(",", ":")).encode()
    digest = hashlib.sha256(header_bytes).digest()
    aead = AESGCM(key)
    prefix = bytes.fromhex(header["nonce_prefix"])
    body = b""
    for index, (chunk, last) in enumerate(
        ((data[:CHUNK], False), (data[CHUNK:], True))
    ):
        ct = aead.encrypt(
            prefix + struct.pack(">I", index),
            chunk,
            digest + struct.pack(">QB", index, int(last)),
        )
        body += struct.pack(">BI", int(last), len(ct)) + ct
    stream = struct.pack(">I", len(header_bytes)) + header_bytes + body
    source = ImageSource(
        url="https://x",
        ciphertext_sha256=hashlib.sha256(stream).hexdigest(),
        plaintext_sha256=header["plaintext_sha256"],
        plaintext_bytes=CHUNK,
        header_sha256=hashlib.sha256(header_bytes).hexdigest(),
        image_key=bytearray(key),
    )
    assert refusal(stream, source) == "image_too_long"


def test_a_header_other_than_the_keys_message_names_is_refused_before_any_write(
    plaintext, key
):
    stream, source = encode(plaintext, key)
    source.header_sha256 = "00" * 32
    written = []
    with pytest.raises(Refusal) as refused:
        image.decrypt(pieces(stream), source, capacity=1 << 40, write=written.append)
    assert refused.value.code == "image_header_mismatch"
    assert written == []


def test_a_header_whose_digests_differ_from_the_keys_message_is_refused(plaintext, key):
    stream, source = encode(plaintext, key)
    source.plaintext_sha256 = "11" * 32
    assert refusal(stream, source) == "image_header_mismatch"


def test_a_plaintext_digest_mismatch(plaintext, key):
    stream, source = encode(plaintext, key)
    # Rewrite the header's plaintext digest (and the keys message's) to another value.
    header_len = struct.unpack(">I", stream[:4])[0]
    header = json.loads(stream[4 : 4 + header_len])
    header["plaintext_sha256"] = "22" * 32
    # Encrypt again under the altered header so every chunk authenticates.
    header_bytes = json.dumps(header, sort_keys=True, separators=(",", ":")).encode()
    digest = hashlib.sha256(header_bytes).digest()
    aead = AESGCM(key)
    prefix = bytes.fromhex(header["nonce_prefix"])
    chunks = [plaintext[i : i + CHUNK] for i in range(0, len(plaintext), CHUNK)]
    body = b""
    for index, chunk in enumerate(chunks):
        last = index == len(chunks) - 1
        ct = aead.encrypt(
            prefix + struct.pack(">I", index),
            chunk,
            digest + struct.pack(">QB", index, int(last)),
        )
        body += struct.pack(">BI", int(last), len(ct)) + ct
    stream = struct.pack(">I", len(header_bytes)) + header_bytes + body
    source = ImageSource(
        url="https://x",
        ciphertext_sha256=hashlib.sha256(stream).hexdigest(),
        plaintext_sha256="22" * 32,
        plaintext_bytes=len(plaintext),
        header_sha256=hashlib.sha256(header_bytes).hexdigest(),
        image_key=bytearray(key),
    )
    assert refusal(stream, source) == "image_digest_mismatch"


def test_a_ciphertext_digest_mismatch(plaintext, key):
    stream, source = encode(plaintext, key)
    source.ciphertext_sha256 = "33" * 32
    assert refusal(stream, source) == "image_digest_mismatch"


def test_an_image_larger_than_owner_root_is_too_large(plaintext, key):
    stream, source = encode(plaintext, key)
    assert refusal(stream, source, capacity=len(plaintext) - 1) == "image_too_large"


def test_a_short_chunk_before_the_last_does_not_authenticate_as_valid(key):
    data = os.urandom(CHUNK + 5)
    prefix = b"\x02" * 8
    stream, source = encode(data, key, prefix=prefix)
    # Re-encrypt chunk 0 as a short non-last chunk under the right nonce and AAD.
    header_len = struct.unpack(">I", stream[:4])[0]
    header_bytes = stream[4 : 4 + header_len]
    digest = hashlib.sha256(header_bytes).digest()
    aead = AESGCM(key)
    ct0 = aead.encrypt(
        prefix + struct.pack(">I", 0), data[:100], digest + struct.pack(">QB", 0, 0)
    )
    ct1 = aead.encrypt(
        prefix + struct.pack(">I", 1), data[100:], digest + struct.pack(">QB", 1, 1)
    )
    stream = (
        stream[: 4 + header_len]
        + struct.pack(">BI", 0, len(ct0))
        + ct0
        + struct.pack(">BI", 1, len(ct1))
        + ct1
    )
    source.ciphertext_sha256 = hashlib.sha256(stream).hexdigest()
    assert refusal(stream, source) == "image_chunk_invalid"


def test_a_header_length_out_of_bounds(key):
    stream, source = encode(b"x" * 10, key)
    assert refusal(struct.pack(">I", 0) + stream[4:], source) == "image_header_invalid"
    assert (
        refusal(struct.pack(">I", 5000) + stream[4:], source) == "image_header_invalid"
    )


def test_a_non_canonical_header_is_invalid(key):
    data = b"y" * 10
    stream, source = encode(data, key)
    header_len = struct.unpack(">I", stream[:4])[0]
    header = json.loads(stream[4 : 4 + header_len])
    loose = json.dumps(header, sort_keys=True).encode()  # spaces: not canonical
    stream = struct.pack(">I", len(loose)) + loose + stream[4 + header_len :]
    source.header_sha256 = hashlib.sha256(loose).hexdigest()
    assert refusal(stream, source) == "image_header_invalid"


def test_less_plaintext_than_the_header_is_a_length_mismatch(key):
    data = os.urandom(CHUNK + 10)
    stream, source = encode(data, key)
    header_len = struct.unpack(">I", stream[:4])[0]
    header_bytes = stream[4 : 4 + header_len]
    digest = hashlib.sha256(header_bytes).digest()
    prefix = bytes.fromhex(json.loads(header_bytes)["nonce_prefix"])
    # The first chunk alone, flagged last: every tag verifies, the header's length is not reached.
    ct = AESGCM(key).encrypt(
        prefix + struct.pack(">I", 0), data[:CHUNK], digest + struct.pack(">QB", 0, 1)
    )
    stream = stream[: 4 + header_len] + struct.pack(">BI", 1, len(ct)) + ct
    source.ciphertext_sha256 = hashlib.sha256(stream).hexdigest()
    assert refusal(stream, source) == "image_length_mismatch"


def test_the_tls_context_is_the_system_bundle_only(tmp_path):
    """Public TLS only (the system CA bundle, by path); a missing bundle fails, never a fallback."""
    assert image.SYSTEM_CA_BUNDLE == "/etc/ssl/certs/ca-certificates.crt"
    if os.path.isfile(image.SYSTEM_CA_BUNDLE):
        context = image.tls_context()
        assert context.verify_mode.name == "CERT_REQUIRED"
        assert context.check_hostname is True
        assert context.cert_store_stats()["x509_ca"] > 0
    with pytest.raises(OSError):
        image.tls_context(str(tmp_path / "missing.pem"))


def test_a_failed_fetch_is_image_fetch_failed():
    import ssl

    context = ssl.create_default_context()
    with pytest.raises(Refusal) as refused:
        list(image.fetch("https://[::1]:9/never", context=context, timeout=2))
    assert refused.value.code == "image_fetch_failed"
    assert protocol.REFUSAL_CODES.count("image_fetch_failed") == 1
