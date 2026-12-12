"""Owner-encrypted images: the image-key hand-off between chutes-provision and chutes-agent
(``chutes_guest_common.image_keys``). Throwaway keys generated per test only.
"""

import hashlib
import os
import stat
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec, ed25519, rsa
from chutes_guest_common import image_keys

CONFIG_ID = "config-enc-1"


def _rsa(bits=3072):
    return rsa.generate_private_key(public_exponent=65537, key_size=bits)


def _pem(key, fmt=serialization.PrivateFormat.PKCS8, encryption=None):
    return key.private_bytes(
        serialization.Encoding.PEM,
        fmt,
        encryption or serialization.NoEncryption(),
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
    return _rsa(3072)


@pytest.fixture
def store(tmp_path):
    root = tmp_path / "image-keys"
    root.mkdir(mode=0o700)
    os.chmod(root, 0o700)
    return image_keys.ImageKeyStore(root, require_private=False)


def _await(store, key, *, deadline=None):
    store.open_wait(CONFIG_ID, _spki(key), deadline or 4_000_000_000)


# --- the allowed keys ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "fmt",
    [
        serialization.PrivateFormat.PKCS8,
        serialization.PrivateFormat.TraditionalOpenSSL,
    ],
)
def test_rsa_3072_and_ec_keys_in_pkcs8_or_traditional_pem_are_accepted(owner_key, fmt):
    spki, canonical = image_keys.image_key_identity(_pem(owner_key, fmt))
    assert spki == _spki(owner_key)
    assert canonical.startswith(b"-----BEGIN PRIVATE KEY-----")
    loaded = serialization.load_pem_private_key(canonical, password=None)
    assert _spki(loaded) == spki
    for curve in (ec.SECP256R1(), ec.SECP384R1()):
        key = ec.generate_private_key(curve)
        assert image_keys.image_key_identity(_pem(key, fmt))[0] == _spki(key)


def test_rsa_4096_is_accepted_and_bytes_input_too():
    key = _rsa(4096)
    assert image_keys.image_key_identity(_pem(key).encode())[0] == _spki(key)


@pytest.mark.parametrize(
    "make",
    [
        lambda: _pem(_rsa(2048)),
        lambda: _pem(ec.generate_private_key(ec.SECP521R1())),
        lambda: _pem(ed25519.Ed25519PrivateKey.generate()),
        # An encrypted key, PKCS#8 and traditional: refused, never decrypted.
        lambda: _pem(
            _rsa(3072),
            encryption=serialization.BestAvailableEncryption(b"throwaway"),
        ),
        lambda: _pem(
            _rsa(3072),
            serialization.PrivateFormat.TraditionalOpenSSL,
            serialization.BestAvailableEncryption(b"throwaway"),
        ),
        # A public key, two keys in one body, an OpenSSH key, garbage, empty, oversized.
        lambda: _rsa(3072)
        .public_key()
        .public_bytes(
            serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
        )
        .decode(),
        lambda: _pem(_rsa(3072)) + _pem(_rsa(3072)),
        lambda: _pem(_rsa(3072), serialization.PrivateFormat.OpenSSH),
        lambda: "-----BEGIN PRIVATE KEY-----\nnot base64 !\n-----END PRIVATE KEY-----\n",
        lambda: "",
        lambda: "A" * (image_keys.MAX_KEY_BYTES + 1),
        lambda: "é" * 10,
        lambda: 7,
    ],
)
def test_every_other_key_is_invalid_and_the_error_never_quotes_it(make):
    value = make()
    with pytest.raises(image_keys.ImageKeyInvalid) as raised:
        image_keys.image_key_identity(value)
    if isinstance(value, str) and len(value) > 40:
        assert value[30:40] not in str(raised.value)


# --- offer_key: the answer codes ------------------------------------------------------------------


def test_no_awaiting_launch_for_unknown_malformed_or_expired_config(store, owner_key):
    pem = _pem(owner_key)
    assert (
        image_keys.offer_key(store, CONFIG_ID, pem, now=1.0)
        == image_keys.NO_AWAITING_LAUNCH
    )
    for bad in ("../x", "", "a/b", ".hidden", None, 7, "x" * 129):
        assert (
            image_keys.offer_key(store, bad, pem, now=1.0)
            == image_keys.NO_AWAITING_LAUNCH
        )
    _await(store, owner_key, deadline=100)
    assert (
        image_keys.offer_key(store, CONFIG_ID, pem, now=100.0)
        == image_keys.NO_AWAITING_LAUNCH
    )
    assert not store.key_path(CONFIG_ID).exists()


def test_accept_writes_the_canonical_key_root_only(store, owner_key):
    _await(store, owner_key)
    pem = _pem(owner_key, serialization.PrivateFormat.TraditionalOpenSSL)
    assert image_keys.offer_key(store, CONFIG_ID, pem, now=1.0) == image_keys.ACCEPTED
    path = store.key_path(CONFIG_ID)
    assert path == store.root / f"{CONFIG_ID}.pem"
    info = os.lstat(path)
    assert stat.S_ISREG(info.st_mode) and stat.S_IMODE(info.st_mode) == 0o600
    assert info.st_uid == os.geteuid()
    data = path.read_bytes()
    assert data.startswith(b"-----BEGIN PRIVATE KEY-----") and data.count(b"BEGIN") == 1
    assert _spki(serialization.load_pem_private_key(data, password=None)) == _spki(
        owner_key
    )
    # The same key again before the agent took it: accepted, not rewritten.
    before = os.stat(path).st_ino
    assert image_keys.offer_key(store, CONFIG_ID, pem, now=2.0) == image_keys.ACCEPTED
    assert os.stat(path).st_ino == before


def test_a_key_of_another_recipient_is_a_mismatch_and_garbage_is_invalid(
    store, owner_key
):
    _await(store, owner_key)
    other = _rsa(3072)
    assert (
        image_keys.offer_key(store, CONFIG_ID, _pem(other), now=1.0)
        == image_keys.KEY_MISMATCH
    )
    assert (
        image_keys.offer_key(store, CONFIG_ID, "not a key", now=1.0)
        == image_keys.KEY_INVALID
    )
    assert not store.key_path(CONFIG_ID).exists()


def test_once_the_agent_took_the_key_every_offer_is_applied(store, owner_key):
    _await(store, owner_key)
    pem = _pem(owner_key)
    assert image_keys.offer_key(store, CONFIG_ID, pem, now=1.0) == image_keys.ACCEPTED
    path = store.take_key(CONFIG_ID, _spki(owner_key))
    assert path == store.key_path(CONFIG_ID) and path.exists()
    assert store.read_wait(CONFIG_ID)["state"] == image_keys.STATE_APPLYING
    assert (
        image_keys.offer_key(store, CONFIG_ID, pem, now=2.0) == image_keys.KEY_APPLIED
    )
    store.release_key(CONFIG_ID)
    assert not path.exists()
    store.mark_applied(CONFIG_ID)
    assert store.read_wait(CONFIG_ID)["state"] == image_keys.STATE_APPLIED
    assert (
        image_keys.offer_key(store, CONFIG_ID, pem, now=3.0) == image_keys.KEY_APPLIED
    )
    assert not path.exists()


# --- the agent's side -----------------------------------------------------------------------------


def test_take_key_revalidates_against_the_agents_signed_recipient(store, owner_key):
    _await(store, owner_key)
    assert store.take_key(CONFIG_ID, _spki(owner_key)) is None
    # A key file chutes-provision never wrote (a different recipient) is deleted, not taken.
    other = _rsa(3072)
    store._write_atomic(store.key_path(CONFIG_ID), _pem(other).encode())
    assert store.take_key(CONFIG_ID, _spki(owner_key)) is None
    assert not store.key_path(CONFIG_ID).exists()
    assert store.read_wait(CONFIG_ID)["state"] == image_keys.STATE_AWAITING
    # A key file with a group/other bit is refused too.
    store._write_atomic(store.key_path(CONFIG_ID), _pem(owner_key).encode())
    os.chmod(store.key_path(CONFIG_ID), 0o640)
    assert store.take_key(CONFIG_ID, _spki(owner_key)) is None
    assert not store.key_path(CONFIG_ID).exists()


def test_take_key_without_an_awaiting_record_fails_closed(store, owner_key):
    with pytest.raises(RuntimeError, match="not awaiting"):
        store.take_key(CONFIG_ID, _spki(owner_key))


def test_open_wait_drops_what_an_earlier_attempt_left(store, owner_key):
    _await(store, owner_key)
    image_keys.offer_key(store, CONFIG_ID, _pem(owner_key), now=1.0)
    _await(store, owner_key)
    assert not store.key_path(CONFIG_ID).exists()
    record = store.read_wait(CONFIG_ID)
    assert record == {
        "schema": image_keys.WAIT_SCHEMA,
        "config_id": CONFIG_ID,
        "recipient_spki_sha256": _spki(owner_key),
        "state": image_keys.STATE_AWAITING,
        "deadline": 4_000_000_000,
    }
    assert stat.S_IMODE(os.lstat(store.root / f"{CONFIG_ID}.wait").st_mode) == 0o600


def test_discard_and_sweep_delete_every_file(store, owner_key):
    _await(store, owner_key)
    image_keys.offer_key(store, CONFIG_ID, _pem(owner_key), now=1.0)
    # A temporary another process's interrupted write left goes too (never another config's).
    (store.root / f".{CONFIG_ID}.pem.4242.tmp").write_text("partial")
    (store.root / ".other-config.pem.4242.tmp").write_text("partial")
    store.discard(CONFIG_ID)
    assert sorted(p.name for p in store.root.iterdir()) == [
        ".lock",
        ".other-config.pem.4242.tmp",
    ]
    (store.root / ".other-config.pem.4242.tmp").unlink()
    _await(store, owner_key)
    image_keys.offer_key(store, CONFIG_ID, _pem(owner_key), now=1.0)
    assert store.sweep() == [f"{CONFIG_ID}.pem", f"{CONFIG_ID}.wait"]
    assert sorted(p.name for p in store.root.iterdir()) == [".lock"]


# --- the directory ----------------------------------------------------------------------------------


def test_the_handoff_directory_is_never_the_container_mounted_secrets_dir():
    root = image_keys.ROOT
    assert root == Path("/run/chutes-image-keys")
    for mounted in (
        "/run/chutes-agent",
        "/run/chutes-agent/secrets",
        "/run/chutes-jobssh",
    ):
        assert not str(root).startswith(mounted + "/") and str(root) != mounted
    store = image_keys.ImageKeyStore()
    assert store.key_path(CONFIG_ID).parent == root


def test_available_requires_a_private_root_only_tmpfs(tmp_path):
    root = tmp_path / "keys"
    root.mkdir(mode=0o700)
    os.chmod(root, 0o700)
    mountinfo = tmp_path / "mountinfo"
    mountinfo.write_text(
        f"40 30 0:41 / {root} rw,nosuid,nodev,noexec,relatime shared:9 - tmpfs tmpfs rw,mode=700\n"
    )
    assert image_keys.ImageKeyStore(root, mountinfo=str(mountinfo)).available()
    # Not a tmpfs mount point, or a mount without noexec: refused, and nothing is offered.
    mountinfo.write_text(
        f"40 30 0:41 / {root} rw,nosuid,nodev,relatime shared:9 - tmpfs tmpfs rw\n"
    )
    store = image_keys.ImageKeyStore(root, mountinfo=str(mountinfo))
    assert not store.available()
    assert (
        image_keys.offer_key(store, CONFIG_ID, "x", now=1.0)
        == image_keys.NO_AWAITING_LAUNCH
    )
    with pytest.raises(RuntimeError, match="not the private tmpfs"):
        store.open_wait(CONFIG_ID, "a" * 64, 10)
    # Group or other access on the root, or no directory at all: refused.
    os.chmod(root, 0o750)
    assert not image_keys.ImageKeyStore(root, require_private=False).available()
    assert not image_keys.ImageKeyStore(
        tmp_path / "absent", require_private=False
    ).available()
