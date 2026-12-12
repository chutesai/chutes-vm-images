"""ChuteFS at-rest crypto: the CFS6 container, its per-attempt subkeys and the refused formats.

Every sealing attempt draws a fresh attempt salt, bound into the subkey and every frame's associated
data, so two attempts of one object generation never share an AES-GCM (subkey, nonce) pair; the
placement salt, which the ChuteFS tracker holds (never the file), binds the generation.
"""

import asyncio
import base64
import hashlib
import json
import os
import struct
from pathlib import Path

import pytest
from cryptography.exceptions import InvalidTag
from chutes_guest_common import chutefs_attempt, chutefs_v5

from chutes_storage_node import crypto

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "chutefs_cfs6_v1.json"
# max_plaintext_for_ciphertext_limit(64 GiB); the Chutes validator pins the same literal.
PLAINTEXT_LIMIT_64_GIB = 68718165956


def _key() -> str:
    return base64.b64encode(os.urandom(32)).decode()


def _seal(
    key: str,
    parts,
    salt: bytes,
    *,
    volume: str = "volume",
    obj: str = "object",
    attempt_salt=None,
) -> bytes:
    async def source():
        for part in parts:
            yield part

    async def collect():
        return b"".join(
            [
                chunk
                async for chunk in crypto.encrypt_async(
                    key, volume, obj, salt, source(), attempt_salt=attempt_salt
                )
            ]
        )

    return asyncio.run(collect())


def _open(key: str, blob: bytes, salt, *, volume="volume", obj="object") -> bytes:
    return b"".join(
        crypto.decrypt_stream(
            key, iter([blob]), volume_id=volume, object_id=obj, salt=salt
        )
    )


def _frame_offsets(blob: bytes) -> list[tuple[int, int]]:
    offsets = []
    offset = len(crypto.MAGIC_V6) + chutefs_attempt.ATTEMPT_SALT_BYTES
    while offset < len(blob):
        length = struct.unpack(">I", blob[offset : offset + 4])[0]  # noqa: E203
        end = offset + 4 + length
        offsets.append((offset, end))
        offset = end
    return offsets


def test_cfs6_async_round_trip():
    """CFS6 async encrypt: tracker salt, in-file attempt salt, AAD-bound frames, terminal length."""
    key = _key()
    parts = [b"aaa", b"bbb", b"ccc"]
    salt = crypto.new_salt()
    sealed = _seal(key, parts, salt, volume="vol-1", obj="obj-1")
    assert sealed.startswith(crypto.MAGIC_V6)
    # The placement salt is never in the file; the attempt salt follows the magic.
    assert salt not in sealed
    attempt = sealed[4:36]
    assert len(attempt) == 32 and attempt != salt
    assert _open(key, sealed, salt, volume="vol-1", obj="obj-1") == b"".join(parts)


def test_two_attempts_never_reuse_a_keystream():
    """Two attempts of one generation with equal-length plaintexts never share a keystream.

    With a subkey of HKDF(volume key, placement salt) alone and counter nonces (the CFS4 construction),
    C1 xor C2 == P1 xor P2 would hold in every data frame (CTR keystream reuse).
    """
    key = _key()
    salt = crypto.new_salt()
    first = os.urandom(crypto.CHUNK_SIZE + 137)
    second = os.urandom(crypto.CHUNK_SIZE + 137)
    c1 = _seal(key, [first], salt)
    c2 = _seal(key, [second], salt)
    frames1, frames2 = _frame_offsets(c1), _frame_offsets(c2)
    assert len(frames1) == len(frames2) == 3  # two data frames and the terminal frame
    for index, ((start1, end1), (start2, end2)) in enumerate(
        zip(frames1[:-1], frames2[:-1])
    ):
        body1 = c1[start1 + 4 : end1 - 16]  # noqa: E203 - ciphertext without the tag
        body2 = c2[start2 + 4 : end2 - 16]  # noqa: E203
        chunk = slice(index * crypto.CHUNK_SIZE, (index + 1) * crypto.CHUNK_SIZE)
        cipher_xor = bytes(a ^ b for a, b in zip(body1, body2))
        plain_xor = bytes(a ^ b for a, b in zip(first[chunk], second[chunk]))
        assert cipher_xor != plain_xor
    # C2 read under C1's attempt salt derives another subkey and AAD: the tag fails.
    substituted = c2[:4] + c1[4:36] + c2[36:]
    with pytest.raises(InvalidTag):
        _open(key, substituted, salt)
    assert _open(key, c1, salt) == first and _open(key, c2, salt) == second


def test_cfs6_ciphertext_is_independent_of_transport_chunking():
    """For one injected attempt salt the bytes do not depend on how the stream was split."""
    key = _key()
    salt = crypto.new_salt()
    attempt = chutefs_attempt.new_attempt_salt()
    payload = os.urandom(crypto.CHUNK_SIZE + 137)
    whole = _seal(key, [payload], salt, attempt_salt=attempt)
    fragmented = _seal(
        key,
        [payload[:17], payload[17:500_000], payload[500_000:]],
        salt,
        attempt_salt=attempt,
    )
    assert whole == fragmented
    # Without an injected salt every attempt is distinct.
    assert _seal(key, [payload], salt) != _seal(key, [payload], salt)


def test_altered_attempt_salt_fails_the_tag():
    key = _key()
    salt = crypto.new_salt()
    sealed = _seal(key, [b"attempt-bound"], salt)
    altered = bytearray(sealed)
    altered[10] ^= 0x01
    with pytest.raises(InvalidTag):
        _open(key, bytes(altered), salt)


def test_cfs6_size_formula_is_exact():
    key = _key()
    salt = crypto.new_salt()
    for size in (0, 1, 10, crypto.CHUNK_SIZE, crypto.CHUNK_SIZE + 1):
        sealed = _seal(key, [b"x" * size], salt)
        assert len(sealed) == crypto.ciphertext_size_for_plaintext(size)
        # The magic, each data frame's 4-byte length and 16-byte tag, the terminal frame and the
        # 32-byte attempt salt.
        frames = (size + crypto.CHUNK_SIZE - 1) // crypto.CHUNK_SIZE
        assert len(sealed) == (4 + size + frames * 20 + 4 + 24 + 16) + 32
    assert crypto.ciphertext_size_for_plaintext(0) == 80
    assert crypto.ciphertext_size_for_plaintext(1) == 101
    assert crypto.max_plaintext_for_ciphertext_limit(80) == 0
    with pytest.raises(ValueError, match="empty CFS6 container"):
        crypto.max_plaintext_for_ciphertext_limit(79)


def test_plaintext_limit_for_64_gib_is_pinned():
    """The Chutes validator pins the same literal, so neither side can change it alone."""
    limit = 64 * 1024**3
    assert crypto.max_plaintext_for_ciphertext_limit(limit) == PLAINTEXT_LIMIT_64_GIB
    assert crypto.ciphertext_size_for_plaintext(PLAINTEXT_LIMIT_64_GIB) <= limit
    assert crypto.ciphertext_size_for_plaintext(PLAINTEXT_LIMIT_64_GIB + 1) > limit


def test_attempt_salt_rule_is_the_shared_function():
    assert crypto.ATTEMPT_SALT_DOMAIN is chutefs_attempt.ATTEMPT_SALT_DOMAIN
    assert chutefs_attempt.ATTEMPT_SALT_DOMAIN == b"chutefs-attempt-salt-v1"
    placement, attempt = os.urandom(32), os.urandom(32)
    mixed = chutefs_attempt.mix_attempt_salt(placement, attempt)
    assert (
        mixed
        == hashlib.sha256(b"chutefs-attempt-salt-v1" + placement + attempt).digest()
    )
    assert len(mixed) == 32
    assert chutefs_attempt.mix_attempt_salt(attempt, placement) != mixed
    for bad in (b"", os.urandom(31), os.urandom(33), bytearray(32), "x" * 32, None):
        with pytest.raises(ValueError):
            chutefs_attempt.mix_attempt_salt(bad, attempt)
        with pytest.raises(ValueError):
            chutefs_attempt.mix_attempt_salt(placement, bad)
    assert len(chutefs_attempt.new_attempt_salt()) == 32
    assert chutefs_attempt.new_attempt_salt() != chutefs_attempt.new_attempt_salt()
    # The 32-byte mixed salt keeps the client sealer's 32-byte salt check valid.
    identity = (
        "00000000-0000-0000-0000-000000000001",
        "00000000-0000-0000-0000-000000000002",
        "jfs/00000000-0000-0000-0000-000000000001/chunk",
        1,
    )
    assert chutefs_v5._cipher(os.urandom(32), mixed, identity) is not None


def test_magic_registry_is_unique_and_marks_the_retired_magics():
    magics = chutefs_attempt.CONTAINER_MAGICS
    assert list(magics) == [b"CFS2", b"CFS3", b"CFS4", b"CFS5", b"CFS6", b"CFS7"]
    assert all(len(magic) == 4 and magic.isascii() for magic in magics)
    assert len(set(magics.values())) == len(magics)
    # A CFS5 container is refused; CFS7 is the only format-5 container.
    assert chutefs_attempt.RETIRED_MAGICS == frozenset(
        {b"CFS2", b"CFS3", b"CFS4", b"CFS5"}
    )
    assert chutefs_attempt.RETIRED_MAGICS < set(magics)
    assert crypto.MAGIC_V6 == b"CFS6" and magics[crypto.MAGIC_V6] == "td-v6"
    assert not hasattr(chutefs_v5, "MAGIC_V5") and b"CFS5" in magics
    assert chutefs_v5.MAGIC_V7 == b"CFS7"
    assert magics[b"CFS7"] == "client-v7"
    key = _key()
    salt = crypto.new_salt()
    for magic in chutefs_attempt.RETIRED_MAGICS:
        with pytest.raises(ValueError, match="unsupported ChuteFS container"):
            _open(key, magic + os.urandom(64), salt)
    # The storage node's sealer never emits CFS7 and never reads it.
    assert _seal(key, [b"x"], salt).startswith(b"CFS6")
    with pytest.raises(ValueError, match="unsupported ChuteFS container"):
        _open(key, b"CFS7" + os.urandom(64), salt)


def test_cfs6_vectors_match_fixture():
    document = json.loads(FIXTURE.read_text())
    assert document["schema"] == "chutes.chutefs-cfs6-vectors"
    grammar = document["grammar"]
    assert grammar["magic"].encode() == crypto.MAGIC_V6
    assert grammar["attempt_salt_domain"].encode() == crypto.ATTEMPT_SALT_DOMAIN
    assert grammar["fixed_ciphertext_bytes"] == crypto.ciphertext_size_for_plaintext(0)
    assert len(document["vectors"]) == 3
    for vector in document["vectors"]:
        placement = bytes.fromhex(vector["placement_salt_hex"])
        attempt = bytes.fromhex(vector["attempt_salt_hex"])
        plaintext = bytes.fromhex(vector["plaintext_hex"])
        container = bytes.fromhex(vector["container_hex"])
        assert (
            chutefs_attempt.mix_attempt_salt(placement, attempt).hex()
            == vector["mixed_salt_hex"]
        )
        sealed = _seal(
            vector["volume_key_b64"],
            [plaintext],
            placement,
            volume=vector["volume_id"],
            obj=vector["object_id"],
            attempt_salt=attempt,
        )
        assert sealed == container, vector["name"]
        assert hashlib.sha256(sealed).hexdigest() == vector["container_sha256"]
        assert len(sealed) == crypto.ciphertext_size_for_plaintext(len(plaintext))
        counter = (len(plaintext) + crypto.CHUNK_SIZE - 1) // crypto.CHUNK_SIZE
        first_type = b"data" if plaintext else b"final"
        assert (
            crypto._aad_v6(
                vector["volume_id"], vector["object_id"], attempt, 0, first_type
            ).hex()
            == vector["frame0_aad_hex"]
        )
        assert (
            crypto._aad_v6(
                vector["volume_id"], vector["object_id"], attempt, counter, b"final"
            ).hex()
            == vector["terminal_aad_hex"]
        )
        assert (
            _open(
                vector["volume_key_b64"],
                container,
                placement,
                volume=vector["volume_id"],
                obj=vector["object_id"],
            )
            == plaintext
        )


def _refused_format_blobs():
    """Hand-built v1 and CFS2-CFS4 containers (nothing seals them): leading bytes plus one frame."""
    frame = struct.pack(">I", 32) + os.urandom(32)
    return {
        "v1": os.urandom(8) + frame,
        "CFS2": b"CFS2" + os.urandom(32) + frame,
        "CFS3": b"CFS3" + frame,
        "CFS4": b"CFS4" + frame,
    }


@pytest.mark.parametrize("name", ["v1", "CFS2", "CFS3", "CFS4"])
def test_v1_and_cfs2_to_cfs4_containers_are_refused(name, monkeypatch):
    """CFS6 is the only format-4 container a storage image reads.

    The refusal precedes every key operation: no such blob reaches a decoder or an AES-GCM object.
    """
    constructed = []

    def _refuse(*_args, **_kwargs):
        constructed.append(_args)
        raise AssertionError("no AES or HKDF object may be constructed")

    monkeypatch.setattr(crypto, "AESGCM", _refuse)
    monkeypatch.setattr(crypto, "HKDF", _refuse)
    blob = _refused_format_blobs()[name]
    with pytest.raises(ValueError) as refused:
        b"".join(
            crypto.decrypt_stream(
                _key(),
                iter([blob]),
                volume_id="volume",
                object_id="object",
                salt=crypto.new_salt(),
            )
        )
    assert str(refused.value) == "unsupported ChuteFS container"
    assert constructed == []
    # The module carries no sealer, magic or detector of another container format.
    for removed in (
        "encrypt_stream",
        "MAGIC_V2",
        "MAGIC_V3",
        "MAGIC_V4",
        "is_v4_object",
    ):
        assert not hasattr(crypto, removed)


def test_cfs6_requires_tracker_salt():
    """A CFS6 object cannot be decrypted without the tracker-anchored identity and salt."""
    key = _key()
    salt = crypto.new_salt()
    sealed = _seal(key, [b"secret"], salt, volume="v", obj="o")
    for identity in (
        {"volume_id": "v", "object_id": "o"},
        {"volume_id": "v", "salt": salt},
        {"object_id": "o", "salt": salt},
    ):
        with pytest.raises(ValueError, match="tracker-anchored"):
            b"".join(crypto.decrypt_stream(key, iter([sealed]), **identity))


def test_cfs6_aad_binding_rejects_object_swap():
    """Object A's ciphertext served under object B's id must fail the AEAD tag (no clean swap)."""
    key = _key()
    salt = crypto.new_salt()
    sealed = _seal(key, [b"object-A-plaintext"], salt, volume="vol", obj="obj-A")
    # Correct (volume, object, salt) decrypts.
    assert _open(key, sealed, salt, volume="vol", obj="obj-A") == b"object-A-plaintext"
    # Wrong object_id (host swapped two ciphertext files in one volume) -> AEAD tag failure.
    with pytest.raises(InvalidTag):
        _open(key, sealed, salt, volume="vol", obj="obj-B")
    # Wrong placement salt (rolled back to a prior object incarnation) -> AEAD tag failure.
    with pytest.raises(InvalidTag):
        _open(key, sealed, crypto.new_salt(), volume="vol", obj="obj-A")


def test_cfs6_rejects_whole_frame_tail_truncation():
    key = _key()
    salt = crypto.new_salt()
    sealed = _seal(key, [b"x" * (crypto.CHUNK_SIZE + 5)], salt)
    frames = _frame_offsets(sealed)

    without_terminal = sealed[: frames[-1][0]]
    with pytest.raises(InvalidTag):
        _open(key, without_terminal, salt)

    without_last_data = (
        sealed[: frames[-2][0]] + sealed[frames[-1][0] : frames[-1][1]]  # noqa: E203
    )
    with pytest.raises(InvalidTag):
        _open(key, without_last_data, salt)


def test_cfs6_empty_object_has_authenticated_terminal_frame():
    key = _key()
    salt = crypto.new_salt()
    sealed = _seal(key, [b""], salt)
    assert len(_frame_offsets(sealed)) == 1
    assert _open(key, sealed, salt) == b""


def test_truncated_attempt_salt_is_refused():
    key = _key()
    salt = crypto.new_salt()
    with pytest.raises(ValueError, match="missing attempt salt"):
        _open(key, crypto.MAGIC_V6 + os.urandom(20), salt)


def test_frame_length_is_bounded_before_allocation():
    malformed = (
        crypto.MAGIC_V6 + os.urandom(32) + struct.pack(">I", crypto.CHUNK_SIZE + 17)
    )
    with pytest.raises(ValueError, match="frame length"):
        _open(_key(), malformed, crypto.new_salt())


def test_cfs6_aad_is_length_prefixed_and_injective():
    attempt = os.urandom(32)
    assert crypto._aad_v6("a\x00b", "c", attempt, 1, b"data") != crypto._aad_v6(
        "a", "b\x00c", attempt, 1, b"data"
    )
    # The attempt salt sits right after the object identity fields.
    aad = crypto._aad_v6("v", "o", attempt, 7, b"data")
    assert aad.endswith(
        (32).to_bytes(4, "big") + attempt + (7).to_bytes(8, "big")
    ) and aad != crypto._aad_v6("v", "o", os.urandom(32), 7, b"data")
