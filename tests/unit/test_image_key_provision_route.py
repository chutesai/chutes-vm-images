"""Owner-encrypted images: chutes-provision's tokenless, recipient-bound ``POST /image-key``.

No token is read, the body is never echoed or logged, the key lands only in the hand-off directory
(0600), and refused keys hold back only their own source. Throwaway keys only; no test contacts the
host.
"""

import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec, rsa

_PROVISION_SRC = Path(__file__).resolve().parents[2] / "src" / "chutes-provision"
if str(_PROVISION_SRC) not in sys.path:
    sys.path.insert(0, str(_PROVISION_SRC))

from chutes_provision import service  # noqa: E402
from chutes_provision.config import ProvisionConfig  # noqa: E402
from chutes_guest_common import image_keys as handoff  # noqa: E402

SERVER_ID = "chute-server-1"
CONFIG_ID = "config-enc-1"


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


@pytest.fixture
def validator_pem():
    return (
        ec.generate_private_key(ec.SECP256R1())
        .public_key()
        .public_bytes(
            serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
        )
        .decode("ascii")
    )


@pytest.fixture
def keys_root(tmp_path, monkeypatch):
    root = tmp_path / "image-keys"
    root.mkdir(mode=0o700)
    os.chmod(root, 0o700)
    # The route's store refuses anything but the private tmpfs; this test's root is a plain
    # directory, so the mount check is the only part replaced.
    real = handoff.ImageKeyStore

    def store(path, **kwargs):
        return real(path, require_private=False)

    monkeypatch.setattr(handoff, "ImageKeyStore", store)
    return root


def _app(tmp_path, validator_pem, keys_root, *, image_keys=True, clock=None):
    """The app; ``clock`` replaces the limiter's monotonic clock (default: one second further
    on every request, so only the rate-limit cases meet the per-source limit)."""
    config = ProvisionConfig(
        CHUTES_SERVER_ID=SERVER_ID,
        WG_PUBKEY_PATH=str(tmp_path / "wg" / "public"),
        WG_PEER_STATE_PATH=str(tmp_path / "wg" / "peers.json"),
        PROVISION_SENTINEL=str(tmp_path / "sentinel"),
        PROVISION_SECRETS_DIR=str(tmp_path / "secrets"),
        PROVISION_IMAGE_KEY_ROOT=str(keys_root),
    )
    app = service.build_app(config, validator_pem, image_keys=image_keys)
    if image_keys:
        if clock is None:
            ticks = [1000.0]

            def clock():
                ticks[0] += 1.0
                return ticks[0]

        app.state.image_key_limits.clock = clock
    return app


def _client(app, host="198.51.100.7"):
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, client=(host, 40000)),
        base_url="https://test",
    )


def _await(keys_root, key, deadline=4_000_000_000):
    handoff.ImageKeyStore(keys_root, require_private=False).open_wait(
        CONFIG_ID, _spki(key), deadline
    )


async def _post(client, config_id, pem, **kwargs):
    return await client.post(
        "/image-key",
        content=json.dumps({"config_id": config_id, "private_key_pem": pem}),
        headers={"Content-Type": "application/json"},
        **kwargs,
    )


@pytest.mark.asyncio
async def test_the_right_key_is_accepted_tokenless_and_lands_only_in_the_handoff(
    tmp_path, validator_pem, keys_root, owner_key
):
    from loguru import logger

    _await(keys_root, owner_key)
    app = _app(tmp_path, validator_pem, keys_root)
    pem = _pem(owner_key)
    logged = []
    sink = logger.add(lambda message: logged.append(str(message)), level="DEBUG")
    try:
        async with _client(app) as client:
            response = await _post(client, CONFIG_ID, pem)
    finally:
        logger.remove(sink)
    assert response.status_code == 202
    assert all("PRIVATE KEY" not in line for line in logged)
    assert any("image key for config-enc-1: accepted" in line for line in logged)
    assert response.json() == {"status": "accepted"}
    written = keys_root / f"{CONFIG_ID}.pem"
    assert (os.stat(written).st_mode & 0o777) == 0o600
    assert _spki(
        serialization.load_pem_private_key(written.read_bytes(), None)
    ) == _spki(owner_key)
    # Nothing outside the hand-off directory, never the secrets dir, never echoed.
    assert not (tmp_path / "secrets").exists()
    assert "PRIVATE KEY" not in response.text
    body_line = pem.splitlines()[5]
    assert all(body_line not in line for line in logged)


@pytest.mark.asyncio
async def test_mismatch_invalid_unknown_and_applied_answer_their_codes(
    tmp_path, validator_pem, keys_root, owner_key
):
    app = _app(tmp_path, validator_pem, keys_root)
    other = rsa.generate_private_key(public_exponent=65537, key_size=3072)
    async with _client(app) as client:
        response = await _post(client, CONFIG_ID, _pem(owner_key))
        assert (response.status_code, response.json()) == (
            404,
            {"detail": "no_awaiting_launch"},
        )
        response = await _post(client, "../../etc/passwd", _pem(owner_key))
        assert response.status_code == 404
        _await(keys_root, owner_key)
        response = await _post(client, CONFIG_ID, _pem(other))
        assert (response.status_code, response.json()) == (
            422,
            {"detail": "image_key_mismatch"},
        )
        response = await _post(client, CONFIG_ID, "-----BEGIN PRIVATE KEY-----\nAA==\n")
        assert (response.status_code, response.json()) == (
            422,
            {"detail": "image_key_invalid"},
        )
        assert not (keys_root / f"{CONFIG_ID}.pem").exists()
        assert (await _post(client, CONFIG_ID, _pem(owner_key))).status_code == 202
        # The agent takes the key: the channel is closed, 409 from here on.
        handoff.ImageKeyStore(keys_root, require_private=False).take_key(
            CONFIG_ID, _spki(owner_key)
        )
        response = await _post(client, CONFIG_ID, _pem(owner_key))
        assert (response.status_code, response.json()) == (
            409,
            {"detail": "image_key_applied"},
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [
        b"not json",
        b"[]",
        b'{"config_id": "config-enc-1"}',
        b'{"config_id": "config-enc-1", "private_key_pem": 7}',
        b'{"config_id": 7, "private_key_pem": "x"}',
        b'{"config_id": "config-enc-1", "private_key_pem": "x", "token": "t"}',
    ],
)
async def test_a_malformed_body_is_invalid_and_never_echoed(
    tmp_path, validator_pem, keys_root, owner_key, body
):
    _await(keys_root, owner_key)
    app = _app(tmp_path, validator_pem, keys_root)
    async with _client(app) as client:
        response = await client.post(
            "/image-key", content=body, headers={"Content-Type": "application/json"}
        )
    assert (response.status_code, response.json()) == (
        422,
        {"detail": "image_key_invalid"},
    )


@pytest.mark.asyncio
async def test_a_body_above_4_kib_is_refused_before_any_parse(
    tmp_path, validator_pem, keys_root, owner_key, monkeypatch
):
    _await(keys_root, owner_key)
    app = _app(tmp_path, validator_pem, keys_root)
    parsed = []
    monkeypatch.setattr(
        handoff,
        "image_key_candidate",
        lambda pem: parsed.append(pem) or ("0" * 64, b""),
    )
    async with _client(app) as client:
        # 4096 bytes of body pass the cap, one more does not.
        filler = "A" * (
            4096 - len(json.dumps({"config_id": CONFIG_ID, "private_key_pem": ""}))
        )
        assert (await _post(client, CONFIG_ID, filler)).status_code == 422
        response = await _post(client, CONFIG_ID, filler + "A")
    assert (response.status_code, response.json()) == (
        413,
        {"detail": "image_key_invalid"},
    )
    assert len(parsed) == 1
    assert not (keys_root / f"{CONFIG_ID}.pem").exists()


@pytest.mark.asyncio
async def test_more_than_two_requests_per_second_from_one_source_is_429(
    tmp_path, validator_pem, keys_root, owner_key
):
    clock = [1000.0]
    app = _app(tmp_path, validator_pem, keys_root, clock=lambda: clock[0])
    async with _client(app) as client:
        codes = [(await _post(client, CONFIG_ID, "x")).status_code for _ in range(3)]
        assert codes == [404, 404, 429]
        clock[0] += 1.0
        assert (await _post(client, CONFIG_ID, "x")).status_code == 404
    async with _client(app, host="198.51.100.8") as other_source:
        assert (await _post(other_source, CONFIG_ID, "x")).status_code == 404


@pytest.mark.asyncio
async def test_ten_refused_keys_hold_back_that_source_only(
    tmp_path, validator_pem, keys_root, owner_key
):
    """Failures count per (source, launch); there is no per-launch lockout."""
    _await(keys_root, owner_key)
    clock = [1000.0]
    app = _app(tmp_path, validator_pem, keys_root, clock=lambda: clock[0])
    codes = []
    async with _client(app, host="198.51.100.66") as noisy:
        for _ in range(11):
            clock[0] += 1.0
            codes.append((await _post(noisy, CONFIG_ID, "not a key")).status_code)
        assert codes == [422] * 10 + [429]
        # That source waits for this launch, even with the right key...
        clock[0] += 1.0
        assert (await _post(noisy, CONFIG_ID, _pem(owner_key))).status_code == 429
        # ...but its other launches are not held back.
        clock[0] += 1.0
        assert (await _post(noisy, "config-other", "not a key")).status_code == 404
    # Ten refusals from ten sources lock nobody: every source has one.
    for attempt in range(10):
        clock[0] += 1.0
        async with _client(app, host=f"198.51.100.{attempt + 1}") as client:
            assert (await _post(client, CONFIG_ID, "not a key")).status_code == 422
    # The owner's source is never locked out by others.
    clock[0] += 1.0
    async with _client(app, host="203.0.113.1") as owner:
        assert (await _post(owner, CONFIG_ID, _pem(owner_key))).status_code == 202
    # After the window the noisy source is answered again (409: the key is in).
    clock[0] += service.IMAGE_KEY_FAILURE_WINDOW_SECONDS
    async with _client(app, host="198.51.100.66") as noisy:
        handoff.ImageKeyStore(keys_root, require_private=False).take_key(
            CONFIG_ID, _spki(owner_key)
        )
        assert (await _post(noisy, CONFIG_ID, _pem(owner_key))).status_code == 409


@pytest.mark.asyncio
async def test_a_refused_key_is_answered_while_the_handoff_lock_is_held(
    tmp_path, validator_pem, keys_root, owner_key
):
    """The parse and the SPKI comparison need no lock: with the agent holding the hand-off lock, a
    non-matching key is still refused at once."""
    import asyncio
    import threading
    import time

    _await(keys_root, owner_key)
    app = _app(tmp_path, validator_pem, keys_root)
    other = rsa.generate_private_key(public_exponent=65537, key_size=4096)
    held, release = threading.Event(), threading.Event()

    def holder():
        with handoff.ImageKeyStore(keys_root, require_private=False).lock():
            held.set()
            release.wait(30)

    thread = threading.Thread(target=holder)
    thread.start()
    try:
        assert held.wait(5)
        async with _client(app) as client:
            started = time.monotonic()
            response = await asyncio.wait_for(_post(client, CONFIG_ID, _pem(other)), 5)
            elapsed = time.monotonic() - started
        assert (response.status_code, response.json()) == (
            422,
            {"detail": "image_key_mismatch"},
        )
        assert elapsed < 1.0 and not release.is_set()
    finally:
        release.set()
        thread.join(10)


@pytest.mark.asyncio
async def test_only_the_native_service_mounts_the_route(
    tmp_path, validator_pem, keys_root, owner_key, monkeypatch
):
    embedded = _app(tmp_path, validator_pem, keys_root, image_keys=False)
    assert "/image-key" not in {route.path for route in embedded.routes}
    native = _app(tmp_path, validator_pem, keys_root)
    assert "/image-key" in {route.path for route in native.routes}
    built = {}

    def build_app(config, key, **kwargs):
        built.update(kwargs)
        return embedded

    monkeypatch.setattr(service, "build_app", build_app)
    monkeypatch.setattr(service, "_mount_provision_state_tmpfs", lambda: None)
    monkeypatch.setattr(service, "_resolve_server_id", lambda config: SERVER_ID)
    pub = tmp_path / "validator.pub"
    pub.write_text(validator_pem)
    monkeypatch.setenv("CHUTES_VALIDATOR_PUBKEY", str(pub))
    monkeypatch.setenv("WG_PEER_STATE_PATH", str(tmp_path / "wg" / "peers.json"))
    monkeypatch.setattr(
        service, "uvicorn", SimpleNamespace(run=lambda app, **kwargs: None)
    )
    service.run()
    # The native service also attests the placement's member volume custody.
    assert built == {"image_keys": True, "volume_custody": True}


def test_the_route_needs_no_token_and_the_store_is_the_measured_tmpfs():
    config = ProvisionConfig(CHUTES_SERVER_ID=SERVER_ID)
    assert config.image_key_root == "/run/chutes-image-keys"
    assert handoff.ROOT == Path(config.image_key_root)
