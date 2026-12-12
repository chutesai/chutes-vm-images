"""Owner-encrypted images: the signed ``image_encryption`` claim and the agent's wait for an
owner's image key (``chutes_agent.image_keys``).
"""

import asyncio
import hashlib
import os

import pytest
from chutes_agent import image_keys as waits
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from chutes_guest_common import image_keys as handoff

CONFIG_ID = "config-enc-1"
CONFIG_DIGEST = "sha256:" + "c" * 64


@pytest.fixture(scope="module")
def owner_key():
    return rsa.generate_private_key(public_exponent=65537, key_size=3072)


def _pem(key):
    return key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ).decode("ascii")


def _spki(key):
    return hashlib.sha256(
        key.public_key().public_bytes(
            serialization.Encoding.DER,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    ).hexdigest()


def _claim(key, **overrides):
    return {
        "scheme": "ocicrypt-jwe/v1",
        "config_digest": CONFIG_DIGEST,
        "recipient_spki_sha256": _spki(key),
        **overrides,
    }


def _launch(key):
    return {"config_id": CONFIG_ID, "image_encryption": _claim(key)}


@pytest.fixture
def store(tmp_path):
    root = tmp_path / "image-keys"
    root.mkdir(mode=0o700)
    os.chmod(root, 0o700)
    return handoff.ImageKeyStore(root, require_private=False)


def _files(store):
    return sorted(p.name for p in store.root.iterdir() if p.name != ".lock")


# --- the signed launch claim ------------------------------------------------------------------------


def test_an_absent_claim_is_a_plain_image(owner_key):
    assert waits.signed_image_encryption({}, {}) is None


def test_a_well_formed_claim_is_returned_exactly(owner_key):
    claim = _claim(owner_key)
    assert waits.signed_image_encryption({"image_encryption": claim}, {}) == claim
    assert (
        waits.signed_image_encryption(
            {"image_encryption": claim}, {"image_encryption": dict(claim)}
        )
        == claim
    )


@pytest.mark.parametrize(
    "make",
    [
        lambda claim: None,
        lambda claim: "ocicrypt-jwe/v1",
        lambda claim: [],
        lambda claim: {},
        lambda claim: {k: v for k, v in claim.items() if k != "recipient_spki_sha256"},
        lambda claim: {**claim, "key_state": "applied"},
        lambda claim: {**claim, "scheme": "ocicrypt-jwe/v2"},
        lambda claim: {**claim, "scheme": "pgp"},
        lambda claim: {**claim, "config_digest": "sha256:" + "C" * 64},
        lambda claim: {**claim, "config_digest": "c" * 64},
        lambda claim: {**claim, "config_digest": "sha512:" + "c" * 64},
        lambda claim: {**claim, "config_digest": None},
        lambda claim: {**claim, "recipient_spki_sha256": "A" * 64},
        lambda claim: {**claim, "recipient_spki_sha256": "a" * 63},
        lambda claim: {**claim, "recipient_spki_sha256": 7},
    ],
)
def test_a_null_unknown_or_malformed_claim_refuses_the_deploy(owner_key, make):
    value = make(_claim(owner_key))
    with pytest.raises(RuntimeError, match="image_encryption claim is malformed"):
        waits.signed_image_encryption({"image_encryption": value}, {})


def test_a_body_that_differs_from_the_signed_claim_is_refused(owner_key):
    claim = _claim(owner_key)
    with pytest.raises(
        RuntimeError, match="differs from the signed launch: image_encryption"
    ):
        waits.signed_image_encryption(
            {"image_encryption": claim},
            {"image_encryption": {**claim, "config_digest": "sha256:" + "d" * 64}},
        )
    with pytest.raises(
        RuntimeError, match="differs from the signed launch: image_encryption"
    ):
        waits.signed_image_encryption({}, {"image_encryption": claim})


# --- the wait --------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_wait_registers_awaiting_and_returns_the_accepted_key(
    store, owner_key
):
    keys = waits.ImageKeyWaits(store, poll_seconds=0.02)
    launch = _launch(owner_key)
    task = asyncio.create_task(keys.wait(CONFIG_ID, launch, 60))
    while keys.awaiting_launch(CONFIG_ID) is None:
        await asyncio.sleep(0.01)
    assert keys.awaiting_launch(CONFIG_ID) == launch
    assert keys.awaiting_launch(None) == launch
    (entry,) = keys.heartbeat()
    assert set(entry) == {"config_id", "state", "since", "deadline"}
    assert entry["config_id"] == CONFIG_ID and entry["state"] == "awaiting"
    assert entry["since"].endswith("Z") and entry["deadline"] > entry["since"]
    assert store.read_wait(CONFIG_ID)["state"] == handoff.STATE_AWAITING
    assert (
        handoff.offer_key(store, CONFIG_ID, _pem(owner_key), now=1.0)
        == handoff.ACCEPTED
    )
    path = await asyncio.wait_for(task, 5)
    assert path == store.key_path(CONFIG_ID) and path.is_file()
    assert keys.heartbeat()[0]["state"] == "applied"
    assert keys.awaiting_launch(CONFIG_ID) is None
    # The key channel is closed from here: chutes-provision answers 409.
    assert (
        handoff.offer_key(store, CONFIG_ID, _pem(owner_key), now=2.0)
        == handoff.KEY_APPLIED
    )
    # Deleted after the pull (release), the record says applied, and the launch's end removes all.
    await keys.release(CONFIG_ID)
    assert not path.exists()
    await keys.applied(CONFIG_ID)
    assert store.read_wait(CONFIG_ID)["state"] == handoff.STATE_APPLIED
    await keys.end(CONFIG_ID)
    assert _files(store) == [] and keys.heartbeat() == []


@pytest.mark.asyncio
async def test_a_mismatched_key_is_never_accepted_and_the_wait_continues(
    store, owner_key
):
    keys = waits.ImageKeyWaits(store, poll_seconds=0.02)
    task = asyncio.create_task(keys.wait(CONFIG_ID, _launch(owner_key), 60))
    while keys.awaiting_launch(CONFIG_ID) is None:
        await asyncio.sleep(0.01)
    other = rsa.generate_private_key(public_exponent=65537, key_size=3072)
    assert (
        handoff.offer_key(store, CONFIG_ID, _pem(other), now=1.0)
        == handoff.KEY_MISMATCH
    )
    await asyncio.sleep(0.1)
    assert not task.done() and keys.heartbeat()[0]["state"] == "awaiting"
    keys.abort(CONFIG_ID)
    with pytest.raises(RuntimeError, match="ended while it awaited"):
        await task


@pytest.mark.asyncio
async def test_the_timeout_fails_with_image_key_timeout_and_deletes_the_handoff(
    store, owner_key
):
    keys = waits.ImageKeyWaits(store, poll_seconds=0.02)
    with pytest.raises(waits.ImageKeyFailure) as raised:
        await keys.wait(CONFIG_ID, _launch(owner_key), 0.3)
    assert raised.value.code == "image_key_timeout"
    assert raised.value.ack_fields == {"failure_reason": "image_key_timeout"}
    assert str(raised.value).startswith("image_key_timeout: ")
    assert _files(store) == []
    (entry,) = keys.heartbeat()
    assert entry["state"] == "timeout"
    assert keys.awaiting_launch(CONFIG_ID) is None
    # After the wait ended chutes-provision accepts nothing for it.
    assert (
        handoff.offer_key(store, CONFIG_ID, _pem(owner_key), now=1.0)
        == handoff.NO_AWAITING_LAUNCH
    )
    await keys.end(CONFIG_ID)
    assert keys.heartbeat() == []


@pytest.mark.asyncio
async def test_a_stop_wakes_the_wait_and_its_files_go(store, owner_key):
    keys = waits.ImageKeyWaits(store, poll_seconds=5)
    task = asyncio.create_task(keys.wait(CONFIG_ID, _launch(owner_key), 600))
    while keys.awaiting_launch(CONFIG_ID) is None:
        await asyncio.sleep(0.01)
    keys.abort("another-config")
    await asyncio.sleep(0.05)
    assert not task.done()
    keys.abort(CONFIG_ID)
    with pytest.raises(RuntimeError, match="ended while it awaited"):
        await asyncio.wait_for(task, 2)
    assert _files(store) == [] and keys.heartbeat() == []


@pytest.mark.asyncio
async def test_a_cancelled_wait_deletes_its_files(store, owner_key):
    keys = waits.ImageKeyWaits(store, poll_seconds=0.02)
    task = asyncio.create_task(keys.wait(CONFIG_ID, _launch(owner_key), 600))
    while keys.awaiting_launch(CONFIG_ID) is None:
        await asyncio.sleep(0.01)
    handoff.offer_key(store, CONFIG_ID, _pem(owner_key), now=1.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert _files(store) == []


@pytest.mark.asyncio
async def test_an_unusable_handoff_directory_fails_closed(tmp_path, owner_key):
    keys = waits.ImageKeyWaits(
        handoff.ImageKeyStore(tmp_path / "absent", require_private=False)
    )
    with pytest.raises(RuntimeError, match="not the private tmpfs"):
        await keys.wait(CONFIG_ID, _launch(owner_key), 60)
    assert keys.heartbeat() == []
    # The end of a plain launch on such an image touches nothing and raises nothing.
    await keys.end(CONFIG_ID)
    await keys.sweep()


@pytest.mark.asyncio
async def test_rejected_drops_the_entry_and_finished_entries_age_out(store, owner_key):
    now = [1000.0]
    keys = waits.ImageKeyWaits(store, clock=lambda: now[0], poll_seconds=0.02)
    task = asyncio.create_task(keys.wait(CONFIG_ID, _launch(owner_key), 60))
    while keys.awaiting_launch(CONFIG_ID) is None:
        await asyncio.sleep(0.01)
    handoff.offer_key(store, CONFIG_ID, _pem(owner_key), now=1.0)
    await asyncio.wait_for(task, 5)
    now[0] += waits.FINISHED_RETENTION_SECONDS - 1
    assert keys.heartbeat()[0]["state"] == "applied"
    now[0] += 2
    assert keys.heartbeat() == []
    task = asyncio.create_task(keys.wait(CONFIG_ID, _launch(owner_key), 60))
    while keys.awaiting_launch(CONFIG_ID) is None:
        await asyncio.sleep(0.01)
    handoff.offer_key(store, CONFIG_ID, _pem(owner_key), now=1.0)
    await asyncio.wait_for(task, 5)
    keys.rejected(CONFIG_ID)
    assert keys.heartbeat() == [] and _files(store) == []


@pytest.mark.asyncio
async def test_the_start_sweep_empties_the_handoff(store, owner_key):
    store.open_wait(CONFIG_ID, _spki(owner_key), 4_000_000_000)
    handoff.offer_key(store, CONFIG_ID, _pem(owner_key), now=1.0)
    await waits.ImageKeyWaits(store).sweep()
    assert _files(store) == []
