"""The CFS7 client-sealed container and its golden vectors.

``cfs7_vectors()`` is the Python producer of ``tests/fixtures/chutefs_cfs7_v1.json``; the ChuteFS
client checks its Go implementation against a byte copy. A CFS5 container is refused unopened.
"""

import hashlib
import json
from pathlib import Path

import pytest
from cryptography.exceptions import InvalidTag
from chutes_guest_common import chutefs_attempt, chutefs_v5
from chutes_guest_common.chutefs_v5 import (
    CHUNK_SIZE,
    cfs7_attempt_salt,
    ciphertext_size_v7,
    decrypt_stream_v7,
    derive_metadata_disk_key,
    encrypt_stream_v7,
)

FIXTURE_PATH = Path(__file__).parents[1] / "fixtures" / "chutefs_cfs7_v1.json"
FILESYSTEM = "11111111-1111-4111-8111-111111111111"
IDENTITY = {
    "filesystem_id": FILESYSTEM,
    "volume_id": "22222222-2222-4222-8222-222222222222",
    "object_key": f"jfs/{FILESYSTEM}/chunks/0/0/1_0_12",
    "key_epoch": 7,
}
KEY = bytes(range(32))
SALT = bytes(range(32, 64))
REQUEST_ID = "3f6b1c2e-8d4a-4f0b-9a7e-5c1d2e3f4a5b"


def seal(plaintext, *, key=KEY, salt=SALT, request_id=REQUEST_ID, identity=None):
    attempt = cfs7_attempt_salt(key, request_id)
    return b"".join(
        encrypt_stream_v7(
            key,
            [plaintext],
            salt=salt,
            attempt_salt=attempt,
            **(identity or IDENTITY),
        )
    )


def open_(container, *, key=KEY, salt=SALT, identity=None):
    return b"".join(
        decrypt_stream_v7(key, [container], salt=salt, **(identity or IDENTITY))
    )


def cfs7_vectors():
    """The golden document (deterministic: fixed key, salts, request id and plaintexts)."""
    vectors = []
    for name, plaintext in (("short", b"private data"), ("empty", b"")):
        attempt = cfs7_attempt_salt(KEY, REQUEST_ID)
        container = seal(plaintext)
        identity = chutefs_v5._identity(**IDENTITY)
        counter = (len(plaintext) + CHUNK_SIZE - 1) // CHUNK_SIZE
        vectors.append(
            {
                "name": name,
                **IDENTITY,
                "key_hex": KEY.hex(),
                "placement_salt_hex": SALT.hex(),
                "request_id": REQUEST_ID,
                "attempt_salt_hex": attempt.hex(),
                "mixed_salt_hex": chutefs_attempt.mix_attempt_salt(SALT, attempt).hex(),
                "plaintext_hex": plaintext.hex(),
                "container_hex": container.hex(),
                "container_sha256": hashlib.sha256(container).hexdigest(),
                "frame0_aad_hex": chutefs_v5._aad(
                    identity, attempt, 0, b"data" if plaintext else b"final"
                ).hex(),
                "terminal_aad_hex": chutefs_v5._aad(
                    identity, attempt, counter, b"final"
                ).hex(),
            }
        )
    return {
        "schema": "chutes.chutefs-cfs7-vectors",
        "version": 1,
        "grammar": {
            "magic": chutefs_v5.MAGIC_V7.decode(),
            "terminal_magic": chutefs_v5.TERMINAL_MAGIC_V7.decode(),
            "chunk_size": CHUNK_SIZE,
            "fixed_ciphertext_bytes": chutefs_v5.FIXED_OVERHEAD_V7,
            "per_data_frame_bytes": 20,
            "attempt_salt_bytes": chutefs_attempt.ATTEMPT_SALT_BYTES,
            "attempt_salt": "HMAC-SHA256(content_key, attempt_label || u16be(len(request_id)) "
            "|| request_id)",
            "attempt_label": chutefs_v5.ATTEMPT_LABEL_V7.decode(),
            "attempt_salt_domain": chutefs_attempt.ATTEMPT_SALT_DOMAIN.decode(),
            "mixed_salt": "sha256(attempt_salt_domain || placement_salt || attempt_salt)",
            "hkdf_info": "field(chutefs-object-v7) || field(filesystem_id) || field(volume_id) "
            "|| field(object_key) || field(u32be key_epoch)",
            "aad": "field(chutefs-object-v7) || field(frame_type) || field(filesystem_id) || "
            "field(volume_id) || field(object_key) || field(u32be key_epoch) || "
            "field(attempt_salt) || field(u64be counter)",
            "nonce": "frame counter, 12 bytes big-endian",
        },
        "vectors": vectors,
    }


def golden():
    return json.loads(FIXTURE_PATH.read_text())


def golden_container():
    return bytes.fromhex(golden()["vectors"][0]["container_hex"])


def test_golden_fixture_is_the_producer_output():
    assert golden() == cfs7_vectors()


def test_golden_seals_and_opens():
    for vector in golden()["vectors"]:
        plaintext = bytes.fromhex(vector["plaintext_hex"])
        container = bytes.fromhex(vector["container_hex"])
        assert container[:4] == b"CFS7"
        assert container[4:36].hex() == vector["attempt_salt_hex"]
        assert seal(plaintext) == container
        assert open_(container) == plaintext
        assert len(container) == ciphertext_size_v7(len(plaintext))


def test_cfs7_uses_the_shared_attempt_salt_rule():
    """CFS7 imports the shared ``mix_attempt_salt`` (the same function object, never a copy)
    and its vectors pin the shared rule."""
    assert chutefs_v5.mix_attempt_salt is chutefs_attempt.mix_attempt_salt
    assert chutefs_v5.ATTEMPT_SALT_BYTES == chutefs_attempt.ATTEMPT_SALT_BYTES == 32
    vector = golden()["vectors"][0]
    attempt = bytes.fromhex(vector["attempt_salt_hex"])
    assert attempt == cfs7_attempt_salt(KEY, REQUEST_ID)
    assert (
        chutefs_attempt.mix_attempt_salt(SALT, attempt).hex()
        == vector["mixed_salt_hex"]
    )
    assert (
        hashlib.sha256(chutefs_attempt.ATTEMPT_SALT_DOMAIN + SALT + attempt).hexdigest()
        == vector["mixed_salt_hex"]
    )


def test_retry_convergence_same_request_id_gives_identical_container():
    plaintext = b"exact retry of one logical upload"
    assert seal(plaintext) == seal(plaintext)
    # Another request id (another plaintext in the store) derives another attempt salt.
    assert seal(plaintext, request_id="another-request") != seal(plaintext)


def test_two_time_pad_negative():
    """Two different plaintexts of equal length under the same placement salt and object key:
    their request ids, and so their attempt salts and subkeys, differ, so the keystreams differ."""
    first, second = b"A" * 64, b"B" * 64
    one = seal(first, request_id="request-one")
    two = seal(second, request_id="request-two")
    body_one, body_two = one[40 : 40 + 64], two[40 : 40 + 64]
    keystream_xor = bytes(a ^ b for a, b in zip(body_one, body_two))
    plaintext_xor = bytes(a ^ b for a, b in zip(first, second))
    assert keystream_xor != plaintext_xor
    assert one[4:36] != two[4:36]


@pytest.mark.parametrize("with_attempt_salt", [True, False])
def test_cfs5_magic_is_refused_before_any_frame(monkeypatch, with_attempt_salt):
    """A CFS5 container (the CFS7 golden with its magic replaced, with and without its 32-byte
    attempt salt) is refused before any frame is opened."""
    container = golden_container()
    forged = b"CFS5" + (container[4:] if with_attempt_salt else container[36:])
    opened = []
    monkeypatch.setattr(
        chutefs_v5,
        "_cipher",
        lambda *args: opened.append(args) or pytest.fail("a frame key was derived"),
    )
    with pytest.raises(ValueError, match="not a CFS7 container"):
        open_(forged)
    assert opened == []
    for magic in (b"CFS6", b"CFS4", b"\x00\x00\x00\x00", b""):
        with pytest.raises(ValueError, match="not a CFS7 container"):
            open_(magic + container[4:])


def test_chutefs_v5_has_no_cfs5_sealer_or_opener():
    """``chutefs_v5`` defines no CFS5 sealer or opener, and CFS5 is a retired magic (allocated,
    never accepted or emitted)."""
    for name in (
        "MAGIC_V5",
        "TERMINAL_MAGIC",
        "ciphertext_size_v5",
        "encrypt_stream_v5",
        "decrypt_stream_v5",
    ):
        assert not hasattr(chutefs_v5, name)
    assert b"CFS5" in chutefs_attempt.RETIRED_MAGICS


@pytest.mark.parametrize(
    "size", [0, 1, 23, CHUNK_SIZE, CHUNK_SIZE + 1, CHUNK_SIZE * 2 + 11]
)
def test_stream_boundaries_and_exact_reservation(size):
    data = b"z" * size
    attempt = cfs7_attempt_salt(KEY, REQUEST_ID)
    sealed = b"".join(
        encrypt_stream_v7(
            KEY,
            (data[i : i + 77777] for i in range(0, len(data), 77777)),
            salt=SALT,
            attempt_salt=attempt,
            **IDENTITY,
        )
    )
    assert len(sealed) == ciphertext_size_v7(size)
    assert (
        b"".join(
            decrypt_stream_v7(
                KEY,
                (sealed[i : i + 8191] for i in range(0, len(sealed), 8191)),
                salt=SALT,
                **IDENTITY,
            )
        )
        == data
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("volume_id", "33333333-3333-4333-8333-333333333333"),
        ("key_epoch", 8),
        ("object_key", IDENTITY["object_key"] + "2"),
    ],
)
def test_identity_substitution_fails(field, value):
    identity = {**IDENTITY, field: value}
    with pytest.raises((ValueError, InvalidTag)):
        open_(golden_container(), identity=identity)


@pytest.mark.parametrize(
    "edit",
    [
        lambda b: b[:-1],
        lambda b: b[:-44],
        lambda b: b + b"x",
        # An unbounded frame length right after the attempt salt.
        lambda b: b[:36] + b"\xff" * 4 + b[40:],
        # A substituted attempt salt derives another subkey and AAD.
        lambda b: b[:4] + bytes(32) + b[36:],
        lambda b: b[:35],
    ],
)
def test_truncation_extra_data_and_unbounded_frames_fail(edit):
    with pytest.raises((ValueError, InvalidTag)):
        open_(edit(golden_container()))


def test_placement_salt_substitution_fails():
    with pytest.raises((ValueError, InvalidTag)):
        open_(golden_container(), salt=bytes(32))


def test_metadata_disk_key_is_domain_and_filesystem_bound():
    one = derive_metadata_disk_key(KEY, IDENTITY["filesystem_id"])
    assert one != KEY and len(one) == 32
    assert one != derive_metadata_disk_key(KEY, "33333333-3333-4333-8333-333333333333")


def test_reused_malicious_salt_cannot_reuse_stream_across_object_identity():
    data = b"sensitive block of equal length"
    other = {**IDENTITY, "object_key": IDENTITY["object_key"] + "-other"}
    first = seal(data)
    second = seal(data, identity=other)
    # Compare the encrypted plaintext, excluding tags: distinct AAD alone is insufficient.
    assert first[40 : 40 + len(data)] != second[40 : 40 + len(data)]


def test_attempt_salt_input_bounds():
    for key, request in ((b"short", "r"), (KEY, ""), (KEY, "x" * 65536), (KEY, None)):
        with pytest.raises(ValueError):
            cfs7_attempt_salt(key, request)
    assert cfs7_attempt_salt(KEY, "x" * 65535)
