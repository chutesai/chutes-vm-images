"""Owner-encrypted images: what an offered image key may cost.

A key (PEM at most 4 KiB) is parsed cheaply and checked against the signed recipient's type, size
and SPKI digest, and only a matching key is fully validated, all outside the hand-off lock, so a
large or non-matching key is refused fast and never holds the lock. Throwaway keys only.
"""

import hashlib
import os
import threading
import time

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from chutes_guest_common import image_keys

CONFIG_ID = "config-enc-1"


def _pem(key, fmt=serialization.PrivateFormat.PKCS8):
    return key.private_bytes(
        serialization.Encoding.PEM, fmt, serialization.NoEncryption()
    ).decode("ascii")


def _spki(key) -> str:
    return hashlib.sha256(
        key.public_key().public_bytes(
            serialization.Encoding.DER,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    ).hexdigest()


@pytest.fixture(scope="module")
def owner_key():
    return rsa.generate_private_key(public_exponent=65537, key_size=4096)


@pytest.fixture(scope="module")
def other_key():
    return rsa.generate_private_key(public_exponent=65537, key_size=4096)


@pytest.fixture(scope="module")
def oversized_key():
    """An RSA key above the allowed 4096 bits whose PEM still fits the 4 KiB body."""
    return rsa.generate_private_key(public_exponent=65537, key_size=4160)


@pytest.fixture
def store(tmp_path):
    root = tmp_path / "image-keys"
    root.mkdir(mode=0o700)
    os.chmod(root, 0o700)
    return image_keys.ImageKeyStore(root, require_private=False)


@pytest.fixture
def awaiting(store, owner_key):
    store.open_wait(CONFIG_ID, _spki(owner_key), 4_000_000_000)
    return store


@pytest.fixture
def loads(monkeypatch):
    """Every ``load_pem_private_key`` call: True when RSA key validation was skipped."""
    calls = []
    real = serialization.load_pem_private_key

    def spy(data, password, **kwargs):
        calls.append(kwargs.get("unsafe_skip_rsa_key_validation", False))
        return real(data, password, **kwargs)

    monkeypatch.setattr(serialization, "load_pem_private_key", spy)
    return calls


def test_the_pem_is_at_most_4_kib_and_an_rsa_4096_pem_fits(owner_key, oversized_key):
    assert image_keys.MAX_KEY_BYTES == 4096
    for fmt in (
        serialization.PrivateFormat.PKCS8,
        serialization.PrivateFormat.TraditionalOpenSSL,
    ):
        assert len(_pem(owner_key, fmt)) < 4096
    assert len(_pem(oversized_key)) < 4096
    with pytest.raises(image_keys.ImageKeyInvalid, match="too large"):
        image_keys.image_key_candidate("A" * 4097)


def test_a_non_matching_key_is_never_fully_validated(awaiting, other_key, loads):
    assert (
        image_keys.offer_key(awaiting, CONFIG_ID, _pem(other_key), now=1.0)
        == image_keys.KEY_MISMATCH
    )
    assert loads == [True]
    assert not awaiting.key_path(CONFIG_ID).exists()


def test_an_oversized_key_is_refused_at_the_size_check_unvalidated(
    awaiting, oversized_key, loads
):
    assert (
        image_keys.offer_key(awaiting, CONFIG_ID, _pem(oversized_key), now=1.0)
        == image_keys.KEY_INVALID
    )
    assert loads == [True]


def test_only_a_matching_key_is_fully_validated(awaiting, owner_key, loads):
    assert (
        image_keys.offer_key(awaiting, CONFIG_ID, _pem(owner_key), now=1.0)
        == image_keys.ACCEPTED
    )
    assert loads == [True, False]
    written = awaiting.key_path(CONFIG_ID).read_bytes()
    assert written.startswith(b"-----BEGIN PRIVATE KEY-----")


def test_a_matching_key_that_fails_full_validation_is_invalid(awaiting, owner_key):
    """Its public half is the recipient's (the SPKI matches), its private half is not consistent:
    the cheap parse cannot tell, the full validation refuses it, and nothing is written.
    """
    numbers = owner_key.private_numbers()
    broken = rsa.RSAPrivateNumbers(
        p=numbers.p,
        q=numbers.q,
        d=numbers.d + 2,
        dmp1=numbers.dmp1,
        dmq1=numbers.dmq1,
        iqmp=numbers.iqmp,
        public_numbers=numbers.public_numbers,
    ).private_key(unsafe_skip_rsa_key_validation=True)
    pem = _pem(broken)
    spki, _data = image_keys.image_key_candidate(pem)
    assert spki == _spki(owner_key)
    assert (
        image_keys.offer_key(awaiting, CONFIG_ID, pem, now=1.0)
        == image_keys.KEY_INVALID
    )
    assert not awaiting.key_path(CONFIG_ID).exists()


def test_a_large_non_matching_key_is_refused_fast_and_never_holds_the_lock(
    awaiting, other_key, oversized_key
):
    """While another holder keeps the hand-off lock (the agent's take_key, say), refused keys are
    still answered at once: their parse and comparison never wait for it or take it."""
    held, release = threading.Event(), threading.Event()

    def holder():
        with awaiting.lock():
            held.set()
            release.wait(30)

    thread = threading.Thread(target=holder)
    thread.start()
    try:
        assert held.wait(5)
        for pem, outcome in (
            (_pem(other_key), image_keys.KEY_MISMATCH),
            (_pem(oversized_key), image_keys.KEY_INVALID),
            ("A" * 4097, image_keys.KEY_INVALID),
            (
                "-----BEGIN PRIVATE KEY-----\nAAAA\n-----END PRIVATE KEY-----\n",
                image_keys.KEY_INVALID,
            ),
        ):
            started = time.monotonic()
            assert image_keys.offer_key(awaiting, CONFIG_ID, pem, now=1.0) == outcome
            # A full RSA-4096 validation alone takes about 0.2 s; a 16384-bit key's takes about
            # 22 s. The cheap path takes milliseconds.
            assert time.monotonic() - started < 0.5, pem[:40]
        assert thread.is_alive() and not release.is_set()
    finally:
        release.set()
        thread.join(10)


def test_a_matching_key_waits_for_the_lock_only_to_recheck_and_write(
    awaiting, owner_key
):
    held, release = threading.Event(), threading.Event()
    result = []

    def holder():
        with awaiting.lock():
            held.set()
            release.wait(30)

    thread = threading.Thread(target=holder)
    thread.start()
    assert held.wait(5)
    offer = threading.Thread(
        target=lambda: result.append(
            image_keys.offer_key(awaiting, CONFIG_ID, _pem(owner_key), now=1.0)
        )
    )
    offer.start()
    time.sleep(0.5)
    # Parsed and validated, now waiting only for the lock to re-check and write.
    assert result == [] and not awaiting.key_path(CONFIG_ID).exists()
    release.set()
    offer.join(10)
    thread.join(10)
    assert result == [image_keys.ACCEPTED] and awaiting.key_path(CONFIG_ID).exists()


def test_the_recheck_under_the_lock_sees_a_wait_that_ended_meanwhile(
    awaiting, owner_key, monkeypatch
):
    """The record read before the parse may be stale by the time the lock is taken: an ended or
    replaced wait is re-checked under the lock and nothing is written."""
    real = image_keys.validated_canonical

    def end_the_wait(data):
        awaiting.discard(CONFIG_ID)
        return real(data)

    monkeypatch.setattr(image_keys, "validated_canonical", end_the_wait)
    assert (
        image_keys.offer_key(awaiting, CONFIG_ID, _pem(owner_key), now=1.0)
        == image_keys.NO_AWAITING_LAUNCH
    )
    assert not awaiting.key_path(CONFIG_ID).exists()

    def new_recipient(data):
        awaiting.open_wait(CONFIG_ID, "f" * 64, 4_000_000_000)
        return real(data)

    awaiting.open_wait(CONFIG_ID, _spki(owner_key), 4_000_000_000)
    monkeypatch.setattr(image_keys, "validated_canonical", new_recipient)
    assert (
        image_keys.offer_key(awaiting, CONFIG_ID, _pem(owner_key), now=1.0)
        == image_keys.KEY_MISMATCH
    )
    assert not awaiting.key_path(CONFIG_ID).exists()


def test_the_agents_recheck_under_the_lock_is_the_cheap_parse(
    awaiting, owner_key, loads
):
    image_keys.offer_key(awaiting, CONFIG_ID, _pem(owner_key), now=1.0)
    loads.clear()
    assert awaiting.take_key(CONFIG_ID, _spki(owner_key)) == awaiting.key_path(
        CONFIG_ID
    )
    assert loads == [True]
