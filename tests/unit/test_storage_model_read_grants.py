"""Chutes-private model reads and the cache's share of the volume on the ChuteFS storage node
(CHUTEFS_MODEL_READ_GRANTS, CHUTEFS_MODEL_CACHE_MAX_PERCENT)."""

from __future__ import annotations

import hashlib
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import yaml
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, rsa
from cryptography.x509.oid import NameOID
from httpx import ASGITransport, AsyncClient

from chutes_storage_node import model_reads, models, router, store as store_module
from chutes_storage_node.config import StorageNodeConfig
from chutes_storage_node.router import StorageNodeContext, build_app
from chutes_storage_node.store import ContentStore

REPO = "org/model"
COMMIT = "a" * 40
OTHER = "b" * 40
REQUEST_ID = "00000000-0000-0000-0000-000000000010"
SERVING_SPKI = "5" * 64
CONTENT = b'{"model_type": "test"}'


def _identity(kind: str = "ec"):
    key = (
        ec.generate_private_key(ec.SECP256R1())
        if kind == "ec"
        else rsa.generate_private_key(public_exponent=65537, key_size=2048)
    )
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "peer")])
    now = datetime.now(timezone.utc)
    certificate = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=1))
        .not_valid_after(now + timedelta(days=1))
        .sign(key, hashes.SHA256())
    )
    return SimpleNamespace(
        key_pem=key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        ),
        cert_pem=certificate.public_bytes(serialization.Encoding.PEM).decode(),
    )


def _context(tmp_path, *, grants: bool, peers=None, **config):
    data = tmp_path / "data"
    settings = SimpleNamespace(
        server_id="target",
        max_concurrent_ensures=1,
        min_free_disk_gb=0,
        model_cache_max_bytes=1024**3,
        model_read_grants=grants,
        model_read_grant_ttl_seconds=600,
        **config,
    )
    store = ContentStore(str(data), str(data / "models"), str(data / "objects"))
    peers = peers or {}

    async def peer_cert(server_id):
        return peers.get(server_id)

    tracker = SimpleNamespace(
        consume_model_ensure_capability=AsyncMock(),
        peer_cert=AsyncMock(side_effect=peer_cert),
    )
    ctx = StorageNodeContext(settings, store, tracker)
    ctx.serving_spki_sha256 = SERVING_SPKI
    snapshot = data / "models" / f"models--{REPO.replace('/', '--')}" / "snapshots" / COMMIT
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_bytes(CONTENT)
    return ctx, tracker


async def _get(ctx, *, revision=COMMIT, path="config.json", headers=None):
    async with AsyncClient(
        transport=ASGITransport(app=build_app(ctx)), base_url="https://storage.test"
    ) as client:
        return await client.get(
            "/storage/model/file",
            params={"repo_id": REPO, "revision": revision, "path": path},
            headers=headers or {},
        )


async def _ensure(ctx, tracker, monkeypatch):
    tracker.consume_model_ensure_capability.return_value = {
        "request_id": REQUEST_ID,
        "target_server_id": "target",
        "repo_id": REPO,
        "revision": COMMIT,
        "requested_revision": COMMIT,
        "capability_id": "cap-1",
    }
    monkeypatch.setattr(
        models, "model_capacity_requirement", AsyncMock(return_value=(0, 0, True))
    )
    monkeypatch.setattr(models, "ensure_model", AsyncMock(return_value=True))
    async with AsyncClient(
        transport=ASGITransport(app=build_app(ctx)), base_url="https://storage.test"
    ) as client:
        response = await client.post(
            "/storage/model/ensure",
            json={
                "repo_id": REPO,
                "revision": COMMIT,
                "requested_revision": COMMIT,
                "capability": "cap",
                "request_id": REQUEST_ID,
            },
        )
    assert response.status_code == 200, response.text
    return response.json()


# --- switch off: unchanged -------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_off_reads_stay_public_and_ensure_answers_unchanged(tmp_path, monkeypatch):
    ctx, tracker = _context(tmp_path, grants=False)
    response = await _get(ctx)
    assert response.status_code == 200 and response.content == CONTENT
    answer = await _ensure(ctx, tracker, monkeypatch)
    assert answer == {"present": True, "repo_id": REPO, "revision": COMMIT}


def test_the_switches_default_off_in_the_settings(monkeypatch):
    monkeypatch.setenv("CHUTES_SERVER_ID", "target")
    config = StorageNodeConfig()
    assert config.model_read_grants is False
    assert config.model_cache_max_percent is None
    assert config.model_read_grant_ttl_seconds == 1800
    assert config.model_image_grant_ttl_seconds == 4 * 3600


# --- read grants -----------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_on_a_read_needs_the_grant_its_ensure_returned(tmp_path, monkeypatch):
    ctx, tracker = _context(tmp_path, grants=True)
    opened = []
    real_open = router._open_model_file
    monkeypatch.setattr(
        router,
        "_open_model_file",
        lambda *args: opened.append(args) or real_open(*args),
    )
    refused = await _get(ctx)
    assert refused.status_code == 403
    assert opened == []  # refused before the filesystem: no existence oracle

    answer = await _ensure(ctx, tracker, monkeypatch)
    grant = answer["read_grant"]
    assert model_reads.GRANT_RE.fullmatch(grant)
    assert answer["read_grant_expires_at"] > time.time()

    allowed = await _get(ctx, headers={model_reads.GRANT_HEADER: grant})
    assert allowed.status_code == 200 and allowed.content == CONTENT


@pytest.mark.asyncio
async def test_a_grant_reads_only_its_repo_and_revision(tmp_path, monkeypatch):
    ctx, tracker = _context(tmp_path, grants=True)
    other_snapshot = tmp_path / "data/models" / f"models--{REPO.replace('/', '--')}" / "snapshots" / OTHER
    other_snapshot.mkdir(parents=True)
    (other_snapshot / "config.json").write_bytes(CONTENT)
    grant = (await _ensure(ctx, tracker, monkeypatch))["read_grant"]
    response = await _get(ctx, revision=OTHER, headers={model_reads.GRANT_HEADER: grant})
    assert response.status_code == 403
    other_repo_grant, _ = ctx.model_read_grants.issue("org/other", COMMIT)
    response = await _get(ctx, headers={model_reads.GRANT_HEADER: other_repo_grant})
    assert response.status_code == 403


@pytest.mark.asyncio
async def test_expired_tampered_foreign_and_repeated_grants_are_refused(tmp_path):
    ctx, _tracker = _context(tmp_path, grants=True)
    expired, _ = ctx.model_read_grants.issue(REPO, COMMIT, ttl_seconds=60, now=time.time() - 120)
    foreign, _ = model_reads.ModelReadGrants("target").issue(REPO, COMMIT)
    other_node, _ = model_reads.ModelReadGrants("other-node", key=ctx.model_read_grants._key).issue(
        REPO, COMMIT
    )
    good, _ = ctx.model_read_grants.issue(REPO, COMMIT)
    prefix, expires, nonce, mac = good.split(".")
    extended = ".".join((prefix, str(int(expires) + 3600), nonce, mac))
    flipped = ".".join((prefix, expires, nonce, ("0" if mac[0] != "0" else "1") + mac[1:]))
    for grant in (expired, foreign, other_node, extended, flipped, "cmrg1.x", ""):
        response = await _get(ctx, headers={model_reads.GRANT_HEADER: grant})
        assert response.status_code == 403, grant
    async with AsyncClient(
        transport=ASGITransport(app=build_app(ctx)), base_url="https://storage.test"
    ) as client:
        response = await client.get(
            "/storage/model/file",
            params={"repo_id": REPO, "revision": COMMIT, "path": "config.json"},
            headers=[(model_reads.GRANT_HEADER, good), (model_reads.GRANT_HEADER, good)],
        )
    assert response.status_code == 403
    assert (await _get(ctx, headers={model_reads.GRANT_HEADER: good})).status_code == 200


def test_a_restarted_node_honours_no_old_grant():
    first = model_reads.ModelReadGrants("target")
    grant, _ = first.issue(REPO, COMMIT)
    first.check(grant, REPO, COMMIT)
    with pytest.raises(model_reads.ModelReadRefused):
        model_reads.ModelReadGrants("target").check(grant, REPO, COMMIT)


# --- storage peers ---------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["ec", "rsa"])
@pytest.mark.asyncio
async def test_a_vouched_storage_peer_reads_with_its_signed_request(tmp_path, kind):
    peer = _identity(kind)
    key_path = tmp_path / "peer.key"
    key_path.write_bytes(peer.key_pem)
    ctx, tracker = _context(tmp_path, grants=True, peers={"storage-peer": peer.cert_pem})
    headers = model_reads.peer_read_headers(
        key_path=str(key_path),
        requester_server_id="storage-peer",
        target_server_id="target",
        target_spki_sha256=SERVING_SPKI,
        repo_id=REPO,
        revision=COMMIT,
        path="config.json",
    )
    response = await _get(ctx, headers=headers)
    assert response.status_code == 200 and response.content == CONTENT
    tracker.peer_cert.assert_awaited_with("storage-peer")


@pytest.mark.asyncio
async def test_peer_reads_are_bound_to_signer_target_file_and_time(tmp_path):
    peer, stranger = _identity(), _identity()
    key_path, stranger_key = tmp_path / "peer.key", tmp_path / "stranger.key"
    key_path.write_bytes(peer.key_pem)
    stranger_key.write_bytes(stranger.key_pem)
    ctx, _tracker = _context(tmp_path, grants=True, peers={"storage-peer": peer.cert_pem})

    def headers(**overrides):
        arguments = dict(
            key_path=str(key_path),
            requester_server_id="storage-peer",
            target_server_id="target",
            target_spki_sha256=SERVING_SPKI,
            repo_id=REPO,
            revision=COMMIT,
            path="config.json",
        )
        arguments.update(overrides)
        return model_reads.peer_read_headers(**arguments)

    for bad in (
        headers(key_path=str(stranger_key)),  # not the vouched key
        headers(requester_server_id="unvouched"),  # the validator vouches for nobody by that id
        headers(target_server_id="other-node"),
        headers(target_spki_sha256="6" * 64),
        headers(path="other.json"),
        headers(revision=OTHER),
        headers(now=time.time() - 3600),
        headers(now=time.time() + 3600),
        {**headers(), model_reads.PEER_SIGNATURE_HEADER: "00"},
        {model_reads.PEER_SERVER_HEADER: "storage-peer"},
    ):
        response = await _get(ctx, headers=bad)
        assert response.status_code == 403, bad
    ctx.serving_spki_sha256 = None
    assert (await _get(ctx, headers=headers())).status_code == 403


@pytest.mark.asyncio
async def test_peer_first_fetch_signs_each_read_only_when_on(tmp_path):
    peer = _identity()
    key_path = tmp_path / "self.key"
    key_path.write_bytes(peer.key_pem)
    config = SimpleNamespace(
        key_path=str(key_path), server_id="fetcher", model_read_grants=True
    )
    target = {"server_id": "target", "cert_pubkey_hash": SERVING_SPKI.upper()}
    built = models._peer_read_headers(config, target, REPO, COMMIT, "config.json")
    message = model_reads.peer_read_message(
        requester_server_id="fetcher",
        target_server_id="target",
        target_spki_sha256=SERVING_SPKI,
        repo_id=REPO,
        revision=COMMIT,
        path="config.json",
        ts=int(built[model_reads.PEER_TS_HEADER]),
    )
    assert model_reads.verify_attested_signature(
        peer.cert_pem, message, built[model_reads.PEER_SIGNATURE_HEADER]
    )


# --- the cache's share of the volume ---------------------------------------------------------------


@pytest.mark.asyncio
async def test_cap_is_the_byte_cap_when_no_percent_is_set(tmp_path):
    ctx, _tracker = _context(tmp_path, grants=False)
    ctx.config.model_cache_max_bytes = 123
    assert await ctx.model_cache_cap_bytes() == 123


@pytest.mark.asyncio
async def test_a_set_share_is_the_cap_whatever_the_byte_cap_says(tmp_path, monkeypatch):
    ctx, _tracker = _context(tmp_path, grants=False, model_cache_max_percent=50)
    monkeypatch.setattr(ctx.store, "disk_total_bytes", lambda: 1000)
    for byte_cap in (10**9, 100, 0):
        ctx.config.model_cache_max_bytes = byte_cap
        assert await ctx.model_cache_cap_bytes() == 500


GIB = 1024**3
# The ext4 filesystem on a LUKS2 volume with 32-byte tags per 4096-byte sector: total and available
# bytes (less the root reserve) of an empty one, in GiB, by the disk size in GiB.
FILESYSTEMS = {400: (390, 370), 1000: (976, 926), 4000: (3906, 3707)}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "disk_gib, model_gib, fits",
    [(1000, 306, True), (1000, 475, True), (1000, 704, True), (1000, 730, False),
     (400, 306, False), (4000, 704, True)],
)
async def test_three_quarters_of_the_volume_hold_a_whole_model_image(
    tmp_path, monkeypatch, disk_gib, model_gib, fits
):
    """The GPU host's share: with a 1000 GiB disk the largest model fits with its hash tree, and
    objects keep the rest of the volume."""
    total, available = FILESYSTEMS[disk_gib]
    ctx, _tracker = _context(tmp_path, grants=False, model_cache_max_percent=75)
    ctx.config.model_cache_max_bytes = 100 * GIB
    ctx.config.min_free_disk_gb = 10
    monkeypatch.setattr(ctx.store, "disk_total_bytes", lambda: total * GIB)
    monkeypatch.setattr(ctx.store, "disk_free_bytes", lambda: available * GIB)
    image = model_gib * GIB
    size = image + store_module.model_image_tree_bytes(image)
    assert await ctx.reserve_model_image_capacity("upload", "7" * 64, size) is fits
    # A full cache leaves objects at least 19 % of the volume (194 GiB of a 1000 GiB disk).
    assert available * GIB - await ctx.model_cache_cap_bytes() >= total * GIB * 19 // 100


@pytest.mark.asyncio
async def test_the_share_bounds_downloads_and_eviction(tmp_path, monkeypatch):
    ctx, _tracker = _context(tmp_path, grants=False, model_cache_max_percent=1)
    monkeypatch.setattr(ctx.store, "disk_total_bytes", lambda: 100 * 1024**2)
    # 1 % of 100 MiB is 1 MiB: a 2 MiB download cannot be reserved, whatever the byte cap.
    assert not await ctx.reserve_model_capacity(
        "k", "org/new", 2 * 1024**2, 0, verified_cache_hit=False
    )
    seen = []

    def enforce(max_bytes, headroom, protected):
        seen.append(max_bytes)
        return []

    monkeypatch.setattr(ctx.store, "enforce_model_cache_budget", enforce)
    await ctx.enforce_model_cache_budget()
    assert seen == [1024**2]


@pytest.mark.asyncio
@pytest.mark.parametrize("percent, total_gib, kept_gib", [(None, 1000, 10), (75, 1000, 100), (75, 50, 10)])
async def test_with_a_share_the_cache_leaves_a_tenth_of_the_volume_free(
    tmp_path, monkeypatch, percent, total_gib, kept_gib
):
    """At the heartbeat, for a download and for an image upload. Without a share, and for an object,
    the node's minimum."""
    ctx, _tracker = _context(tmp_path, grants=False, model_cache_max_percent=percent)
    ctx.config.min_free_disk_gb = 10
    kept, size = kept_gib * GIB, 1024**2
    seen = []

    def enforce(max_bytes, headroom, protected):
        seen.append(headroom)
        return []

    monkeypatch.setattr(ctx.store, "enforce_model_cache_budget", enforce)
    monkeypatch.setattr(ctx.store, "disk_total_bytes", lambda: total_gib * GIB)
    await ctx.enforce_model_cache_budget()
    for free, fits in ((kept + size, True), (kept + size - 1, False)):
        monkeypatch.setattr(ctx.store, "disk_free_bytes", lambda: free)
        assert await ctx.reserve_model_capacity("k", "org/new", size, 0, verified_cache_hit=False) is fits
        await ctx.release_model_capacity("k")
        assert await ctx.reserve_model_image_capacity("k", "7" * 64, size) is fits
        await ctx.release_model_capacity("k")
    assert seen == [kept] + 4 * [kept + size]
    monkeypatch.setattr(ctx.store, "disk_free_bytes", lambda: 10 * GIB + size)
    assert await ctx.reserve_capacity("object", size)


@pytest.mark.asyncio
async def test_an_invalid_share_fails_closed(tmp_path):
    for value in (0, 101, True, "50"):
        ctx, _tracker = _context(tmp_path / str(value), grants=False, model_cache_max_percent=value)
        with pytest.raises(ValueError):
            await ctx.model_cache_cap_bytes()


def test_config_bounds_the_share(monkeypatch):
    monkeypatch.setenv("CHUTES_SERVER_ID", "target")
    monkeypatch.setenv("CHUTEFS_MODEL_CACHE_MAX_PERCENT", "80")
    assert StorageNodeConfig().model_cache_max_percent == 80
    for bad in ("0", "101"):
        monkeypatch.setenv("CHUTEFS_MODEL_CACHE_MAX_PERCENT", bad)
        with pytest.raises(Exception):
            StorageNodeConfig()


def test_grant_digest_construction_is_stable():
    grants = model_reads.ModelReadGrants("target", key=b"k" * 32)
    message = model_reads._grant_message("target", REPO, COMMIT, 10, "n" * 32)
    assert hashlib.sha256(message).hexdigest()  # bytes, newline-separated, deterministic
    assert grants._mac(REPO, COMMIT, 10, "n" * 32) == grants._mac(REPO, COMMIT, 10, "n" * 32)


@pytest.mark.parametrize("grants", [False, True])
@pytest.mark.asyncio
async def test_peer_first_fetch_sends_the_signed_read_only_when_on(tmp_path, monkeypatch, grants):
    from chutes_storage_node import integrity

    own = _identity()
    key_path = tmp_path / "self.key"
    key_path.write_bytes(own.key_pem)
    manifest = {
        "commit_hash": COMMIT,
        "files": [
            {
                "path": "config.json",
                "is_lfs": True,
                "sha256": hashlib.sha256(CONTENT).hexdigest(),
                "size": len(CONTENT),
            }
        ],
    }
    seen = []

    class _Content:
        async def iter_chunked(self, _size):
            yield CONTENT

    class _Response:
        status = 200
        content = _Content()

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

    class _Session:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        def get(self, _url, **kwargs):
            seen.append(kwargs)
            return _Response()

    async def _manifest(*_args, **_kwargs):
        return manifest

    monkeypatch.setattr(integrity, "fetch_repo_info", _manifest)
    monkeypatch.setattr(models, "peer_client_ssl_context", lambda *_args: object())
    monkeypatch.setattr(models.aiohttp, "TCPConnector", lambda **_kwargs: object())
    monkeypatch.setattr(models.aiohttp, "ClientSession", lambda **_kwargs: _Session())
    monkeypatch.setattr(models, "_verify_local", AsyncMock(return_value=True))
    data = tmp_path / "data"
    store = ContentStore(str(data), str(data / "models"), str(data / "objects"))
    config = SimpleNamespace(
        api_base=lambda: "https://validator.test",
        ca_path="/validator-ca.crt",
        cert_path="/server.crt",
        key_path=str(key_path),
        server_id="fetcher",
        model_read_grants=grants,
    )
    tracker = SimpleNamespace(peer_cert=AsyncMock(return_value="peer-cert"))
    fetched = await models._fetch_from_peer(
        config,
        tracker,
        store,
        {"server_id": "peer", "host": "peer.test", "port": 8445, "cert_pubkey_hash": SERVING_SPKI},
        REPO,
        COMMIT,
    )
    assert fetched is True
    (kwargs,) = seen
    if not grants:
        assert "headers" not in kwargs
        return
    headers = kwargs["headers"]
    assert headers[model_reads.PEER_SERVER_HEADER] == "fetcher"
    message = model_reads.peer_read_message(
        requester_server_id="fetcher",
        target_server_id="peer",
        target_spki_sha256=SERVING_SPKI,
        repo_id=REPO,
        revision=COMMIT,
        path="config.json",
        ts=int(headers[model_reads.PEER_TS_HEADER]),
    )
    assert model_reads.verify_attested_signature(
        own.cert_pem, message, headers[model_reads.PEER_SIGNATURE_HEADER]
    )


def test_the_sites_storage_inventories_serve_models_only_with_a_grant():
    guest = Path(__file__).resolve().parents[2] / "ansible/guest"
    names = {path.name for path in guest.glob("inventory.storage*-vms.yml")}
    assert names == {
        "inventory.storage-vms.yml", "inventory.storage-snp-vms.yml",
        "inventory.storage-snp-siena-vms.yml", "inventory.storage-snp-turin-vms.yml",
    }
    for name in names:
        values = yaml.safe_load((guest / name).read_text("utf-8"))["all"]["vars"]
        assert values["storage_node"] is True and values["chutefs_model_read_grants"] is True, name
