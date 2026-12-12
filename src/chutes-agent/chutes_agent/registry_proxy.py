"""Local authentication proxy for the Chutes container registry.

``podman`` and ``cosign`` cannot attach the registry's authentication, so this localhost proxy adds
it: an attested, certificate-bound registry session limited to the signed image's descriptor
closure, or a miner hotkey signature when a keypair is given. Pulls are GET/HEAD only and bodies
stream through verbatim, so blob digests stay intact.

An encrypted image's decrypting pull names a tag (podman refuses ``--decryption-key`` with a digest
destination); the proxy answers that tag with the manifest fetched by the signed digest, once its
hash and config digest match.
"""

import asyncio
import hashlib
import json
import ssl
import time
from pathlib import Path
from typing import NamedTuple, Optional
from urllib.parse import quote as urlquote

import aiohttp
from aiohttp import web
from chutes_agent.config import AgentConfig
from chutes_agent.registry_contract import validate_registry_session_response
from loguru import logger
from multidict import CIMultiDict
from substrateinterface import Keypair

# Hop-by-hop headers (RFC 7230 §6.1) must not be forwarded in either direction.
_HOP_BY_HOP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
}
# Preserve the registry-issued Bearer credential on manifest/blob requests; auth_request validates
# the independent attested session and the upstream still requires its own token.
_DROP_REQUEST = _HOP_BY_HOP | {"host"}
# The synthetic manifest is read whole to check its digest: at most this many bytes (the
# distribution spec's recommended manifest limit).
MAX_MANIFEST_BYTES = 4 * 1024 * 1024
IMAGE_MANIFEST_TYPES = frozenset(
    {
        "application/vnd.oci.image.manifest.v1+json",
        "application/vnd.docker.distribution.manifest.v2+json",
    }
)


class SyntheticManifest(NamedTuple):
    """One tag the proxy maps to a signed manifest digest (the decrypting pull)."""

    repository: str
    tag: str
    pinned: str
    config_digest: str


class RegistrySigningProxy:
    """A localhost reverse proxy that adds the registry authentication to Chutes registry requests."""

    def __init__(
        self,
        keypair: Optional[Keypair],
        upstream_host: str,
        insecure: bool = False,
        bind_host: str = "127.0.0.1",
        *,
        config: Optional[AgentConfig] = None,
        server_id: Optional[str] = None,
        repository: Optional[str] = None,
        manifest_digest: Optional[str] = None,
        config_id: Optional[str] = None,
        synthetic_manifest: Optional[SyntheticManifest] = None,
    ):
        self.keypair = keypair
        self.synthetic_manifest = synthetic_manifest
        self.upstream_host = upstream_host.strip().rstrip("/")
        self.insecure = insecure
        self.upstream_scheme = "http" if insecure else "https"
        self.bind_host = bind_host
        self.config = config
        self.server_id = server_id
        self.repository = repository
        self.manifest_digest = manifest_digest
        self.config_id = config_id
        self.registry_session: Optional[str] = None
        self._refresh_lock = asyncio.Lock()
        self.port: Optional[int] = None
        self._runner: Optional[web.AppRunner] = None
        self._session: Optional[aiohttp.ClientSession] = None

    @property
    def host(self) -> str:
        """The local proxy authority (host:port) to use in image references."""
        if self.port is None:
            raise RuntimeError("registry signing proxy is not started")
        return f"{self.bind_host}:{self.port}"

    def _sign_headers(self) -> dict:
        if self.keypair is None:
            if not self.registry_session:
                raise RuntimeError("attested registry session is unavailable")
            return {
                "X-Chutes-Registry-Session": self.registry_session,
                **(
                    {"X-Chutes-Launch-Config-ID": self.config_id}
                    if self.config and self.config.model_a_enrolled and self.config_id
                    else {}
                ),
            }
        nonce = str(int(time.time()))
        hotkey = self.keypair.ss58_address
        signature = self.keypair.sign(f"{hotkey}:{nonce}:registry".encode()).hex()
        return {
            "X-Chutes-Hotkey": hotkey,
            "X-Chutes-Nonce": nonce,
            "X-Chutes-Signature": signature,
        }

    def _forward_headers(self, request: web.Request) -> CIMultiDict:
        # Keep repeated fields in order (containers/image sends one Accept per media type); the
        # signed headers replace any client copy.
        fwd_headers = CIMultiDict(
            (k, v) for k, v in request.headers.items() if k.lower() not in _DROP_REQUEST
        )
        fwd_headers["Host"] = self.upstream_host
        fwd_headers.update(self._sign_headers())
        return fwd_headers

    async def _request_upstream(
        self, request: web.Request, method: str, target: str, fwd_headers: CIMultiDict
    ) -> aiohttp.ClientResponse:
        session = self._session
        if session is None:
            raise RuntimeError("registry proxy session is unavailable")
        upstream = await session.request(
            method,
            target,
            headers=fwd_headers,
            allow_redirects=False,
            ssl=not self.insecure,
        )
        if (
            self.keypair is None
            and upstream.status == 401
            and (
                request.headers.get("Authorization", "").startswith("Bearer ")
                or not upstream.headers.get("WWW-Authenticate")
            )
        ):
            # An expired attested session answers 401 without a Bearer challenge: refresh it and retry
            # once (a first registry challenge passes through; concurrent requests share the refresh).
            upstream.release()
            async with self._refresh_lock:
                if self.registry_session == fwd_headers.get(
                    "X-Chutes-Registry-Session"
                ):
                    await self._create_attested_session()
            fwd_headers.update(self._sign_headers())
            session = self._session
            if session is None:
                raise RuntimeError("registry proxy session is unavailable")
            upstream = await session.request(
                method,
                target,
                headers=fwd_headers,
                allow_redirects=False,
                ssl=not self.insecure,
            )
        return upstream

    def _synthetic_request(self, request: web.Request) -> Optional[SyntheticManifest]:
        synthetic = self.synthetic_manifest
        if synthetic is None:
            return None
        if (
            request.rel_url.path
            != f"/v2/{synthetic.repository}/manifests/{synthetic.tag}"
        ):
            return None
        return synthetic

    async def _serve_synthetic(
        self, request: web.Request, synthetic: SyntheticManifest
    ) -> web.StreamResponse:
        """The synthetic tag: the manifest fetched upstream BY THE SIGNED DIGEST, served only
        when ``sha256(bytes) == pinned`` and it is an image manifest whose config descriptor
        names the signed config digest, with exactly those bytes (HEAD: the same headers).
        """
        if request.method not in ("GET", "HEAD"):
            return web.Response(status=405, text="registry proxy: pulls only")
        target = (
            f"{self.upstream_scheme}://{self.upstream_host}"
            f"/v2/{synthetic.repository}/manifests/{synthetic.pinned}"
        )
        try:
            upstream = await self._request_upstream(
                request, "GET", target, self._forward_headers(request)
            )
        except (aiohttp.ClientError, RuntimeError) as exc:
            logger.error(
                f"registry proxy upstream error for the pinned manifest: {exc}"
            )
            return web.Response(
                status=502, text=f"registry proxy upstream error: {exc}"
            )
        if upstream.status != 200:
            # A registry challenge (401 + WWW-Authenticate) or a refusal passes through as is.
            if request.method == "HEAD":
                headers = {
                    key: value
                    for key, value in upstream.headers.items()
                    if key.lower() not in _HOP_BY_HOP | {"content-length"}
                }
                upstream.release()
                return web.Response(status=upstream.status, headers=headers)
            return await self._relay(request, upstream)
        try:
            body = bytearray()
            async for chunk in upstream.content.iter_chunked(1 << 16):
                body += chunk
                if len(body) > MAX_MANIFEST_BYTES:
                    break
            content_type = upstream.headers.get("Content-Type", "")
        except aiohttp.ClientError as exc:
            logger.error(f"registry proxy could not read the pinned manifest: {exc}")
            return web.Response(status=502, text="registry proxy upstream error")
        finally:
            upstream.release()
        body = bytes(body)
        refusal = None
        if len(body) > MAX_MANIFEST_BYTES:
            refusal = "the pinned manifest exceeds the manifest size limit"
        elif "sha256:" + hashlib.sha256(body).hexdigest() != synthetic.pinned:
            refusal = "the manifest served for the pinned digest has another digest"
        else:
            try:
                document = json.loads(body)
            except (UnicodeDecodeError, json.JSONDecodeError):
                document = None
            media_type = (
                document.get("mediaType") if isinstance(document, dict) else None
            ) or content_type.split(";", 1)[0].strip()
            config = document.get("config") if isinstance(document, dict) else None
            if media_type not in IMAGE_MANIFEST_TYPES:
                refusal = "the pinned manifest is not an image manifest"
            elif (
                not isinstance(config, dict)
                or config.get("digest") != synthetic.config_digest
            ):
                refusal = "the pinned manifest names another config than the signed one"
        if refusal is not None:
            logger.error(f"registry proxy refused the synthetic tag: {refusal}")
            return web.Response(status=502, text=f"registry proxy: {refusal}")
        return web.Response(
            status=200,
            body=body,
            headers={
                "Content-Type": content_type or media_type,
                "Docker-Content-Digest": synthetic.pinned,
            },
        )

    async def _handle(self, request: web.Request) -> web.StreamResponse:
        synthetic = self._synthetic_request(request)
        if synthetic is not None:
            return await self._serve_synthetic(request, synthetic)
        target = f"{self.upstream_scheme}://{self.upstream_host}{request.rel_url}"
        fwd_headers = self._forward_headers(request)
        try:
            upstream = await self._request_upstream(
                request, request.method, target, fwd_headers
            )
        except (aiohttp.ClientError, RuntimeError) as exc:
            logger.error(
                f"registry proxy upstream error {request.method} {request.rel_url}: {exc}"
            )
            return web.Response(
                status=502, text=f"registry proxy upstream error: {exc}"
            )
        return await self._relay(request, upstream)

    async def _relay(
        self, request: web.Request, upstream: aiohttp.ClientResponse
    ) -> web.StreamResponse:
        resp = web.StreamResponse(status=upstream.status)
        for key, value in upstream.headers.items():
            if key.lower() not in _HOP_BY_HOP:
                resp.headers[key] = value
        await resp.prepare(request)
        try:
            async for chunk in upstream.content.iter_chunked(1 << 16):
                await resp.write(chunk)
        finally:
            upstream.release()
        await resp.write_eof()
        return resp

    async def start(self) -> "RegistrySigningProxy":
        ssl_context = None
        if self.keypair is None:
            await self._create_attested_session()
            if self.config is None:
                raise RuntimeError("Model-B registry proxy configuration is missing")
            ssl_context = ssl.create_default_context(
                cafile=self.config.ca_path if self.config.ca_path else None
            )
            ssl_context.load_cert_chain(self.config.cert_path, self.config.key_path)
        # auto_decompress=False keeps blob bytes verbatim so content digests stay valid.
        self._session = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=None, sock_connect=30, sock_read=600),
            auto_decompress=False,
            connector=(
                aiohttp.TCPConnector(ssl=ssl_context)
                if ssl_context is not None
                else None
            ),
        )
        app = web.Application()
        app.router.add_route("*", "/{tail:.*}", self._handle)
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, self.bind_host, 0)
        await site.start()
        self.port = self._runner.addresses[0][1]
        logger.info(
            f"registry signing proxy on {self.host} -> {self.upstream_scheme}://{self.upstream_host}"
        )
        return self

    async def _create_attested_session(self) -> None:
        if (
            self.config is None
            or not self.server_id
            or not self.repository
            or not self.manifest_digest
            or not self.config.api_url
        ):
            raise RuntimeError(
                "Model-B registry session requires server, repository, digest, and API identity"
            )
        context = ssl.create_default_context(
            cafile=self.config.ca_path if self.config.ca_path else None
        )
        context.load_cert_chain(self.config.cert_path, self.config.key_path)
        headers = {"Content-Type": "application/json"}
        if self.config.compute_type == "gpu":
            try:
                registration = json.loads(
                    Path(self.config.gpu_registration_state_path).read_text(
                        encoding="ascii"
                    )
                )
                runtime_session = json.loads(
                    Path(self.config.gpu_runtime_session_json_path).read_text(
                        encoding="ascii"
                    )
                )
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise RuntimeError(
                    "GPU registry session requires public registration and private session state"
                ) from exc
            if (
                not isinstance(registration, dict)
                or not isinstance(runtime_session, dict)
                or registration.get("server_id") != self.server_id
                or registration.get("management_mode") != "platform"
                or runtime_session.get("server_id") != self.server_id
                or runtime_session.get("owner_hotkey")
                != registration.get("owner_hotkey")
                or runtime_session.get("gpu_uuids") != registration.get("gpu_uuids")
                or runtime_session.get("gpu_identifiers")
                != registration.get("gpu_identifiers")
                or runtime_session.get("allowed_purposes") != ["registry"]
                or not isinstance(runtime_session.get("runtime_session"), str)
                or not runtime_session["runtime_session"]
            ):
                raise RuntimeError(
                    "GPU registry session requires a scoped platform runtime session"
                )
            headers["X-Chutes-Attested-Session"] = runtime_session["runtime_session"]
        if self.config.send_client_cert_header:
            with open(self.config.cert_path, encoding="ascii") as certificate:
                headers["X-Client-Cert"] = urlquote(certificate.read())
            headers["X-Client-Verify"] = "SUCCESS"
        body = {
            "schema": "chutes.registry-session-request",
            "version": 1,
            "repository": self.repository,
            "action": "pull",
            "manifest_digest": self.manifest_digest,
        }
        if self.config.model_a_enrolled:
            if not self.config_id:
                raise RuntimeError(
                    "Model-A registry authority requires the current config_id"
                )
            body["launch_config_id"] = self.config_id
        async with aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(ssl=context)
        ) as client:
            async with client.post(
                f"{self.config.api_url.rstrip('/')}/registry/sessions",
                data=json.dumps(
                    body,
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=True,
                    allow_nan=False,
                ).encode("ascii"),
                headers=headers,
                allow_redirects=False,
            ) as response:
                payload = await response.json()
                if response.status != 200:
                    raise RuntimeError(
                        f"registry session request failed ({response.status})"
                    )
        self.registry_session = validate_registry_session_response(
            payload,
            repository=self.repository,
            manifest_digest=self.manifest_digest,
        )

    async def stop(self) -> None:
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None
        if self._session is not None:
            await self._session.close()
            self._session = None

    async def __aenter__(self) -> "RegistrySigningProxy":
        return await self.start()

    async def __aexit__(self, *_exc) -> None:
        await self.stop()
