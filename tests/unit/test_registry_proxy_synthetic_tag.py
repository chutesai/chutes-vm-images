"""The verifying proxy's synthetic tag and the registry session closure of an encrypted image.

The decrypting pull names ``<proxy>/<repo>:<synthetic tag>``; the proxy answers it with the manifest
it fetched upstream by the signed digest, only when ``sha256(bytes) == pinned`` and the manifest's
config descriptor is the signed config digest. A local aiohttp upstream; no network beyond loopback.
"""

import hashlib
import json
from types import SimpleNamespace

import aiohttp
import pytest
from aiohttp import web
from chutes_agent import encrypted_pull
from chutes_agent.registry_contract import validate_registry_session_response
from chutes_agent.registry_proxy import RegistrySigningProxy, SyntheticManifest

REPOSITORY = "owner/private-app"
CONFIG_DIGEST = "sha256:" + "c" * 64
ENCRYPTED = "application/vnd.oci.image.layer.v1.tar+gzip+encrypted"


def _manifest(
    config_digest=CONFIG_DIGEST, media_type="application/vnd.oci.image.manifest.v1+json"
):
    return json.dumps(
        {
            "schemaVersion": 2,
            "mediaType": media_type,
            "config": {
                "mediaType": "application/vnd.oci.image.config.v1+json",
                "digest": config_digest,
                "size": 600,
            },
            "layers": [
                {
                    "mediaType": ENCRYPTED,
                    "digest": "sha256:" + "1" * 64,
                    "size": 10,
                    "annotations": {
                        "org.opencontainers.image.enc.keys.jwe": "e30=",
                        "org.opencontainers.image.enc.pubopts": "e30=",
                    },
                }
            ],
        },
        separators=(",", ":"),
    ).encode()


def _digest(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


@pytest.fixture
def real_aiohttp(monkeypatch):
    # The suite mocks aiohttp.ClientSession for every test (tests/fixtures/http.py).
    monkeypatch.setattr(aiohttp, "ClientSession", aiohttp.client.ClientSession)


async def _upstream(served: dict, seen: list):
    """A registry that serves ``served[path] = (status, headers, body)`` and records requests."""

    async def handle(request):
        seen.append((request.method, request.rel_url.path, dict(request.headers)))
        status, headers, body = served.get(
            request.rel_url.path, (404, {}, b'{"errors":[]}')
        )
        return web.Response(status=status, headers=headers, body=body)

    app = web.Application()
    app.router.add_route("*", "/{tail:.*}", handle)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    return runner, f"127.0.0.1:{runner.addresses[0][1]}"


def _keypair():
    return SimpleNamespace(ss58_address="5Fixture", sign=lambda message: b"signature")


async def _proxy(upstream_host, pinned, config_digest=CONFIG_DIGEST):
    return await RegistrySigningProxy(
        _keypair(),
        upstream_host,
        insecure=True,
        synthetic_manifest=SyntheticManifest(
            repository=REPOSITORY,
            tag=encrypted_pull.synthetic_tag(pinned),
            pinned=pinned,
            config_digest=config_digest,
        ),
    ).start()


@pytest.mark.asyncio
async def test_the_synthetic_tag_serves_the_pinned_manifest_bytes_unchanged(
    real_aiohttp,
):
    manifest = _manifest()
    pinned = _digest(manifest)
    seen = []
    runner, host = await _upstream(
        {
            f"/v2/{REPOSITORY}/manifests/{pinned}": (
                200,
                {"Content-Type": "application/vnd.oci.image.manifest.v1+json"},
                manifest,
            ),
            f"/v2/{REPOSITORY}/blobs/{CONFIG_DIGEST}": (200, {}, b"config-bytes"),
        },
        seen,
    )
    proxy = await _proxy(host, pinned)
    try:
        tag = encrypted_pull.synthetic_tag(pinned)
        assert tag == "pinned-" + pinned.removeprefix("sha256:")
        async with aiohttp.ClientSession() as client:
            url = f"http://{proxy.host}/v2/{REPOSITORY}/manifests/{tag}"
            async with client.get(
                url, headers={"Accept": "application/vnd.oci.image.manifest.v1+json"}
            ) as response:
                assert response.status == 200
                assert await response.read() == manifest
                assert response.headers["Docker-Content-Digest"] == pinned
                assert (
                    response.headers["Content-Type"]
                    == "application/vnd.oci.image.manifest.v1+json"
                )
            async with client.head(url) as response:
                assert response.status == 200
                assert int(response.headers["Content-Length"]) == len(manifest)
            # Every other path is proxied unchanged (a blob of the closure).
            async with client.get(
                f"http://{proxy.host}/v2/{REPOSITORY}/blobs/{CONFIG_DIGEST}"
            ) as response:
                assert await response.read() == b"config-bytes"
    finally:
        await proxy.stop()
        await runner.cleanup()
    # Upstream saw the manifest requested by the signed digest only, never by the tag, with
    # the signing headers and the client's Accept.
    manifest_requests = [path for _m, path, _h in seen if "/manifests/" in path]
    assert set(manifest_requests) == {f"/v2/{REPOSITORY}/manifests/{pinned}"}
    first = next(h for _m, path, h in seen if "/manifests/" in path)
    assert first["X-Chutes-Hotkey"] == "5Fixture"
    assert first["Accept"] == "application/vnd.oci.image.manifest.v1+json"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "served, refusal",
    [
        # Upstream serves other bytes for the pinned digest.
        (lambda m: m + b" ", "has another digest"),
        (lambda m: _manifest(config_digest="sha256:" + "d" * 64), "has another digest"),
    ],
)
async def test_a_manifest_whose_digest_differs_from_the_pinned_one_is_refused(
    real_aiohttp, served, refusal
):
    manifest = _manifest()
    pinned = _digest(manifest)
    runner, host = await _upstream(
        {f"/v2/{REPOSITORY}/manifests/{pinned}": (200, {}, served(manifest))}, []
    )
    proxy = await _proxy(host, pinned)
    try:
        async with aiohttp.ClientSession() as client:
            async with client.get(
                f"http://{proxy.host}/v2/{REPOSITORY}/manifests/"
                f"{encrypted_pull.synthetic_tag(pinned)}"
            ) as response:
                assert response.status == 502
                assert refusal in await response.text()
    finally:
        await proxy.stop()
        await runner.cleanup()


@pytest.mark.asyncio
async def test_a_pinned_manifest_that_names_another_config_or_is_an_index_is_refused(
    real_aiohttp,
):
    other_config = _manifest(config_digest="sha256:" + "d" * 64)
    index = _manifest(media_type="application/vnd.oci.image.index.v1+json")
    for manifest, refusal in (
        (other_config, "names another config"),
        (index, "not an image manifest"),
    ):
        pinned = _digest(manifest)
        runner, host = await _upstream(
            {f"/v2/{REPOSITORY}/manifests/{pinned}": (200, {}, manifest)}, []
        )
        proxy = await _proxy(host, pinned)
        try:
            async with aiohttp.ClientSession() as client:
                async with client.get(
                    f"http://{proxy.host}/v2/{REPOSITORY}/manifests/"
                    f"{encrypted_pull.synthetic_tag(pinned)}"
                ) as response:
                    assert response.status == 502
                    assert refusal in await response.text()
        finally:
            await proxy.stop()
            await runner.cleanup()


@pytest.mark.asyncio
async def test_a_registry_challenge_on_the_pinned_manifest_passes_through(real_aiohttp):
    manifest = _manifest()
    pinned = _digest(manifest)
    challenge = 'Bearer realm="https://registry.test/token",scope="repository:owner/private-app:pull"'
    runner, host = await _upstream(
        {
            f"/v2/{REPOSITORY}/manifests/{pinned}": (
                401,
                {"WWW-Authenticate": challenge},
                b'{"errors":[{"code":"UNAUTHORIZED"}]}',
            )
        },
        [],
    )
    proxy = await _proxy(host, pinned)
    try:
        async with aiohttp.ClientSession() as client:
            url = f"http://{proxy.host}/v2/{REPOSITORY}/manifests/{encrypted_pull.synthetic_tag(pinned)}"
            async with client.get(url) as response:
                assert response.status == 401
                assert response.headers["WWW-Authenticate"] == challenge
            async with client.head(url) as response:
                assert response.status == 401
            async with client.put(url, data=b"{}") as response:
                assert response.status == 405
    finally:
        await proxy.stop()
        await runner.cleanup()


@pytest.mark.asyncio
async def test_without_a_synthetic_manifest_the_tag_path_is_proxied_upstream(
    real_aiohttp,
):
    seen = []
    runner, host = await _upstream(
        {f"/v2/{REPOSITORY}/manifests/latest": (200, {}, b"upstream-tag")}, seen
    )
    proxy = await RegistrySigningProxy(_keypair(), host, insecure=True).start()
    try:
        async with aiohttp.ClientSession() as client:
            async with client.get(
                f"http://{proxy.host}/v2/{REPOSITORY}/manifests/latest"
            ) as response:
                assert await response.read() == b"upstream-tag"
    finally:
        await proxy.stop()
        await runner.cleanup()
    assert [path for _m, path, _h in seen] == [f"/v2/{REPOSITORY}/manifests/latest"]


def test_the_session_closure_admits_encrypted_layer_blobs():
    """The validator's closure lists blob digests, whatever their media type: the encrypted
    layers of an encrypted image are admitted exactly like plaintext ones.
    """
    pinned = _digest(_manifest())
    blobs = sorted({CONFIG_DIGEST, "sha256:" + "1" * 64, "sha256:" + "2" * 64})
    closure = {
        "schema": "chutes.oci-descriptor-closure",
        "version": 1,
        "root_manifest": pinned,
        "manifests": [pinned],
        "blobs": blobs,
        "manifest_tags": [f"sha256-{pinned.removeprefix('sha256:')}.sig"],
        "manifest_tag_digests": {
            f"sha256-{pinned.removeprefix('sha256:')}.sig": pinned,
        },
    }
    payload = {
        "schema": "chutes.registry-session-result",
        "version": 1,
        "token": "session",
        "expires_at": "2026-11-06T00:00:00Z",
        "launch_config_id": "config-enc-1",
        "repository": REPOSITORY,
        "manifest_digest": pinned,
        "descriptor_closure_sha256": hashlib.sha256(
            json.dumps(
                closure,
                ensure_ascii=True,
                allow_nan=False,
                separators=(",", ":"),
                sort_keys=True,
            ).encode("ascii")
        ).hexdigest(),
        "allowed_manifests": [pinned],
        "allowed_blobs": blobs,
        "allowed_manifest_tags": closure["manifest_tags"],
        "manifest_tag_digests": closure["manifest_tag_digests"],
    }
    assert (
        validate_registry_session_response(
            payload, repository=REPOSITORY, manifest_digest=pinned
        )
        == "session"
    )
