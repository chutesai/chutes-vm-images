"""Model images: each declared model as one read-only EROFS image under dm-verity, checked on
every load before the container starts.

A placement's declared models (``model_check.validate_models``: 1 to 4 ``{repo_id, revision,
manifest_sha256}``) are loaded into TD scratch, opened read-only and checked; only then is the
container created, with each model bound read-only at
``/cache/hub/models--<org>--<name>/{blobs,snapshots/<revision>}``.

The model image
---------------
One image per model, named by its ``manifest_sha256``: an EROFS filesystem holding exactly
``models--<org>--<name>/blobs/<sha256>`` and ``models--<org>--<name>/snapshots/<revision>/<path>``
relative links into ``blobs`` (the Hugging Face cache layout ``model_manifest.hf_cache_snapshot``
accepts), padded to whole 4096-byte blocks, and its dm-verity hash tree, written without a
superblock (``--no-superblock``) so every verity parameter is the agent's own: SHA-256, 4096-byte
data and hash blocks, the data block count of the image and ``manifest_sha256`` as the salt. Only
the root hash is taken from the cache entry. The image, the tree and the root hash are untrusted.

Load (every time, a hit or a fresh fill)
----------------------------------------
1. The image and the tree come from the host's ChuteFS storage TD over TLS pinned to the
   certificate the validator vouches for, into TD scratch (``<placement>/models/<manifest>``), each
   bounded by the placement's signed cache budget; the tree must be exactly the size the image's
   block count gives.
2. ``losetup --read-only`` for both, ``veritysetup open`` with the fixed parameters and the entry's
   root hash, then ``mount -t erofs -o ro,nodev,nosuid,noexec /dev/mapper/<name>``.
3. ``model_check.check_and_record(config_id, models, views)``: a full read of every file through
   dm-verity, so every block is checked against that root, and the manifest of what was read must
   be the declared digest. Every later read by the engine is checked against the same root, so
   nobody outside the TD can change or roll back a block after the check.
4. A held image that is refused (geometry, verity, mount or check) or that cannot be read twice in a
   row is dropped from the storage TD and filled again in the same load. One that another upload
   replaced while it was read is opened again. A load opens a model at most ``OPEN_ATTEMPTS`` times
   and downloads it at most once; after that it fails the deploy and records nothing.

Fill (a miss)
-------------
Under the same validator capability, which binds the model's ``manifest_sha256``. The agent lists the repository at the commit on Hugging
Face and downloads every file of it into TD scratch in the cache layout (``blobs/<sha256>`` and the
snapshot's relative links), sending the Chutes-held token, if any, only to ``huggingface.co`` itself
(never on a redirect to another host; a public repository needs none).
It refuses unless the ``chutes-model-manifest/v1`` digest of what it downloaded is the declared one,
then runs ``mkfs.erofs`` and ``veritysetup format`` (fixed argv, no shell) and loads the local
copies as above. Only after the check does it upload the image, the tree and the root hash to the
storage TD, in the background: the container starts without waiting for hundreds of GiB to be
copied. A teardown ends an unfinished upload, and the storage TD discards it.

An interrupted download of one file starts again, up to ``DOWNLOAD_ATTEMPTS`` times: one closed
connection does not cost the whole model.

The token is asked of the validator when a download starts, which it answers only for a model the
storage TD has just reported missing, and forgotten when the last file is there. It lives in this
process's memory only: never logged, never written to disk, never in a subprocess's argv or
environment, never in the container. Nothing secret is logged: no capability, grant, token or key.

The capability
--------------
Every model is opened under a one-use validator capability for the lease and exactly that model
(repository, commit, manifest digest), asked by the lease TD's agent over its attested mTLS
identity before the container exists: ``POST /storage/prod_chute/capability`` for a prod-compat
lease (the models of its signed boot claims), ``POST /storage/gpu_lease/capability`` for a native
per-workload GPU lease (the ``models`` claim of its signed launch). The answer names the storage TD
and the certificate to pin. The storage TD consumes the capability, presenting the same manifest
digest and whether it holds the image, and grants that one image: read, upload and drop.
"""

from __future__ import annotations

import asyncio
import hashlib
import ipaddress
import json
import os
import re
import shutil
import ssl
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Mapping, Optional
from urllib.parse import quote, urljoin, urlsplit

from cryptography import x509
from cryptography.hazmat.primitives import serialization
from loguru import logger

from chutes_agent import model_check
from chutes_guest_common import model_manifest as mm

BLOCK_BYTES = 4096
HASHES_PER_BLOCK = BLOCK_BYTES // 32
# The smallest image: a one-block image would have an empty tree (dm-verity hashes it directly).
MIN_IMAGE_BLOCKS = 2
VERITY_HASH = "sha256"
DM_PREFIX = "chutes-model-"
MOUNT_OPTIONS = "ro,nodev,nosuid,noexec"
BIND_OPTIONS = "ro,nosuid,nodev,noexec"
IMAGE_NAME = "image.erofs"
TREE_NAME = "image.verity"

# The validator routes that issue a model capability to a lease TD's own agent.
PROD_CAPABILITY_PATH = "/storage/prod_chute/capability"
GPU_LEASE_CAPABILITY_PATH = "/storage/gpu_lease/capability"
CAPABILITY_PATHS = frozenset({PROD_CAPABILITY_PATH, GPU_LEASE_CAPABILITY_PATH})
# The route that gives a prod-compat lease the download token; the other kind has none.
DOWNLOAD_TOKEN_PATHS = {PROD_CAPABILITY_PATH: "/storage/prod_chute/download_token"}
IMAGE_ROUTE = "/storage/model_image/"
IMAGE_GRANT_HEADER = "X-ChuteFS-Model-Image-Grant"
IMAGE_BYTES_HEADER = "X-ChuteFS-Image-Bytes"
TREE_BYTES_HEADER = "X-ChuteFS-Tree-Bytes"
ROOT_HASH_HEADER = "X-ChuteFS-Root-Hash"
PARTS = ("image", "tree")

HF_ENDPOINT = "https://huggingface.co"
HF_TOKEN_HOST = "huggingface.co"
# Hosts a download may be redirected to (the LFS and Xet bridges: cdn-lfs*.hf.co,
# cas-bridge.xethub.hf.co, ...), each over https.
HF_REDIRECT_SUFFIXES = ("hf.co", "huggingface.co")
MAX_REDIRECTS = 5
DOWNLOAD_CONCURRENCY = 8
DOWNLOAD_ATTEMPTS = 5
# Before the second attempt, doubled before each later one.
RETRY_DELAY_SECONDS = 5.0
RETRY_STATUSES = frozenset({408, 429, 500, 502, 503, 504})
# One load reads a held image at most this often when the transfer breaks off, and opens a model at
# most this often.
FETCH_ATTEMPTS = 2
OPEN_ATTEMPTS = 3
LISTING_TIMEOUT_SECONDS = 120.0
SOCK_READ_TIMEOUT_SECONDS = 300.0
MAX_ANSWER_BYTES = 256 * 1024
MAX_LISTING_BYTES = 64 * 1024 * 1024
CHUNK_BYTES = 1024 * 1024
# Free space kept on the scratch beyond what a load or fill needs.
FREE_SPACE_MARGIN_BYTES = 1024**3

_HEX64 = re.compile(r"[0-9a-f]{64}")
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}")
_GRANT = re.compile(r"cmig1\.[0-9]{1,12}\.[0-9a-f]{32}\.[0-9a-f]{64}")
_TOKEN = re.compile(r"[\x21-\x7e]{8,1024}")
_LOOP = re.compile(r"/dev/loop[0-9]{1,6}")
_ROOT_HASH_LINE = re.compile(r"^Root hash:\s*([0-9a-f]{64})\s*$", re.MULTILINE)

RunFn = Callable[..., Awaitable[tuple]]


class ModelImageError(RuntimeError):
    """A failed load or fill; the message is a fixed text that never carries a secret."""


class DownloadInterrupted(ModelImageError):
    """A Hugging Face request that may succeed when it is sent again."""


class ModelImageRefused(ModelImageError):
    """A cache entry is refused (geometry, verity, mount or the model check): the storage TD is
    told to drop it."""


class ModelImageUnreadable(ModelImageError):
    """The storage TD did not send a held image whole."""


class ModelImageChanged(ModelImageError):
    """The storage TD no longer holds the image that was opened."""


# --- the image's geometry ----------------------------------------------------------------------


def repo_folder(repo_id: str) -> str:
    return "models--" + mm.validate_repo_id(repo_id).replace("/", "--")


def data_blocks(image_bytes: int) -> int:
    """The image's 4096-byte block count; refused unless whole and at least two blocks."""
    if type(image_bytes) is not int or image_bytes % BLOCK_BYTES or image_bytes < (
        MIN_IMAGE_BLOCKS * BLOCK_BYTES
    ):
        raise ModelImageError("the model image is not a whole number of at least two blocks")
    return image_bytes // BLOCK_BYTES


def expected_tree_bytes(image_bytes: int) -> int:
    """The exact size of the image's superblock-less SHA-256 hash tree (4096-byte blocks)."""
    blocks = data_blocks(image_bytes)
    total = 0
    while blocks > 1:
        blocks = -(-blocks // HASHES_PER_BLOCK)
        total += blocks
    return total * BLOCK_BYTES


@dataclass(frozen=True)
class ImageEntry:
    """A storage TD's entry for one model: the root hash and both sizes (all untrusted)."""

    manifest_sha256: str
    root_hash: str
    image_bytes: int
    tree_bytes: int


def entry_from_answer(answer: Mapping[str, Any], manifest_sha256: str, *, max_bytes: int) -> ImageEntry:
    """The entry a storage TD names, refused unless it is this model's, its root hash 64 hex and
    its sizes the geometry of a whole image within ``max_bytes``."""
    root_hash = answer.get("root_hash")
    image_bytes = answer.get("image_bytes")
    tree_bytes = answer.get("tree_bytes")
    if answer.get("manifest_sha256") != manifest_sha256:
        raise ModelImageError("the storage TD named another model's entry")
    if not isinstance(root_hash, str) or not _HEX64.fullmatch(root_hash):
        raise ModelImageError("the storage TD's root hash is malformed")
    if type(image_bytes) is not int or type(tree_bytes) is not int:
        raise ModelImageError("the storage TD's entry sizes are malformed")
    if tree_bytes != expected_tree_bytes(image_bytes):
        raise ModelImageError("the storage TD's hash tree is not the image's")
    if image_bytes + tree_bytes > max_bytes:
        raise ModelImageError("the model image exceeds the placement's cache budget")
    return ImageEntry(manifest_sha256, root_hash, image_bytes, tree_bytes)


# --- peers and the validator ---------------------------------------------------------------------


@dataclass(frozen=True)
class StoragePeer:
    server_id: str
    host: str
    port: int
    spki_sha256: str
    # sha256 of the vouched certificate's DER: the TLS pin.
    cert_sha256: bytes


def _single_certificate(pem: Any) -> tuple[str, bytes]:
    """The sha256 of the one certificate's DER SPKI and of its DER encoding."""
    if not isinstance(pem, str) or pem.count("-----BEGIN ") != 1:
        raise ModelImageError("the storage certificate is not exactly one certificate")
    try:
        certificates = x509.load_pem_x509_certificates(pem.encode("ascii"))
    except (ValueError, UnicodeError):
        raise ModelImageError("the storage certificate is not exactly one certificate") from None
    if len(certificates) != 1:
        raise ModelImageError("the storage certificate is not exactly one certificate")
    certificate = certificates[0]
    spki = certificate.public_key().public_bytes(
        serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo
    )
    return (
        hashlib.sha256(spki).hexdigest(),
        hashlib.sha256(certificate.public_bytes(serialization.Encoding.DER)).digest(),
    )


def peer_from_document(peer: Any, cert_pem: Any = None) -> StoragePeer:
    """A validator-vouched storage peer whose certificate's SPKI is its ``cert_pubkey_hash``."""
    if not isinstance(peer, Mapping):
        raise ModelImageError("the validator named no storage peer")
    server_id, host, port = peer.get("server_id"), peer.get("host"), peer.get("port")
    pin = peer.get("cert_pubkey_hash")
    if (
        not isinstance(server_id, str)
        or not _ID.fullmatch(server_id)
        or not isinstance(host, str)
        or type(port) is not int
        or not 1 <= port <= 65535
        or not isinstance(pin, str)
        or not _HEX64.fullmatch(pin.lower())
    ):
        raise ModelImageError("the storage peer is malformed")
    try:
        host = str(ipaddress.ip_address(host))
    except ValueError:
        raise ModelImageError("the storage peer host is not an IP address") from None
    spki, cert_sha256 = _single_certificate(
        cert_pem if cert_pem is not None else peer.get("attested_cert")
    )
    if spki != pin.lower():
        raise ModelImageError("the storage certificate differs from the vouched SPKI")
    return StoragePeer(server_id, host, port, spki, cert_sha256)


@dataclass(frozen=True)
class Capability:
    capability: str
    peer: StoragePeer


def capability_from_answer(answer: Any, manifest_sha256: str) -> Capability:
    """The validator's capability answer: the one-use capability, the storage peer and the echoed
    ``manifest_sha256``."""
    if not isinstance(answer, Mapping):
        raise ModelImageError("the capability answer is not an object")
    capability = answer.get("capability")
    if not isinstance(capability, str) or not capability or len(capability) > 512:
        raise ModelImageError("the capability answer carries no capability")
    if answer.get("manifest_sha256") != manifest_sha256:
        raise ModelImageError("the capability binds another manifest")
    return Capability(capability, peer_from_document(answer.get("peer")))


def token_from_answer(answer: Any) -> Optional[str]:
    """The Hugging Face token of the validator's download token answer; None when it holds none."""
    if not isinstance(answer, Mapping) or "hf_token" not in answer:
        raise ModelImageError("the download token answer is malformed")
    token = answer["hf_token"]
    if token is not None and (not isinstance(token, str) or not _TOKEN.fullmatch(token)):
        raise ModelImageError("the Hugging Face token is malformed")
    return token


class ValidatorClient:
    """The vms validator over the agent's attested mTLS identity (the measured validator CA)."""

    def __init__(self, base_url: str, *, ca_path: str, cert_path: str, key_path: str):
        if not ca_path:
            raise ModelImageError("the measured validator CA is required")
        self.base_url = base_url.rstrip("/")
        self.ca_path, self.cert_path, self.key_path = ca_path, cert_path, key_path

    @classmethod
    def from_config(cls, config) -> "ValidatorClient":
        return cls(
            config.resolved_managed_control_url(),
            ca_path=config.ca_path,
            cert_path=config.cert_path,
            key_path=config.key_path,
        )

    def _client(self):
        import httpx

        context = ssl.create_default_context(cafile=self.ca_path)
        context.load_cert_chain(certfile=self.cert_path, keyfile=self.key_path)
        return httpx.AsyncClient(
            base_url=self.base_url, verify=context, timeout=60.0, trust_env=False
        )

    @staticmethod
    def _json(response, what: str) -> Any:
        if response.status_code != 200:
            raise ModelImageError(f"the validator answered HTTP {response.status_code} for {what}")
        if len(response.content) > MAX_ANSWER_BYTES:
            raise ModelImageError(f"the validator's {what} answer exceeds its bound")
        try:
            return response.json()
        except ValueError:
            raise ModelImageError(f"the validator's {what} answer is not JSON") from None

    async def _post(self, path: str, what: str, body: Mapping[str, Any]) -> Any:
        async with self._client() as client:
            response = await client.post(path, json=dict(body))
        return self._json(response, what)

    async def request_capability(self, *, path: str, **model: str) -> Mapping[str, Any]:
        """``POST path`` (the lease kind's route) for one model of the lease: ``lease_id``,
        ``request_id``, ``repo_id``, ``revision`` and ``manifest_sha256``."""
        if path not in CAPABILITY_PATHS:
            raise ModelImageError("no such model capability route")
        return await self._post(path, "model capability", model)

    async def request_download_token(self, *, path: str, **model: str) -> Mapping[str, Any]:
        """The download token for one model, after the storage TD consumed the capability of the same
        ``request_id`` and reported the model missing. The same fields as a capability request."""
        if path not in DOWNLOAD_TOKEN_PATHS.values():
            raise ModelImageError("no such download token route")
        return await self._post(path, "download token", model)


# --- the storage TD ------------------------------------------------------------------------------


async def _bounded_body(response, limit: int) -> bytes:
    body = bytearray()
    async for chunk in response.content.iter_chunked(65536):
        body.extend(chunk)
        if len(body) > limit:
            raise ModelImageError("an answer exceeds its bound")
    return bytes(body)


def _write_all(descriptor: int, chunk: bytes, hasher=None) -> None:
    if hasher is not None:
        hasher.update(chunk)
    view = memoryview(chunk)
    while view:
        written = os.write(descriptor, view)
        if written <= 0:
            raise OSError("short write")
        view = view[written:]


def _create(path: Path, mode: int = 0o644) -> int:
    return os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, mode)


class StorageClient:
    """The storage TD's model image routes over TLS pinned to exactly the vouched certificate."""

    def __init__(self, peer: StoragePeer, *, session=None):
        self.peer = peer
        self._session = session
        self._owned = session is None
        host = f"[{peer.host}]" if ":" in peer.host else peer.host
        self.base = f"https://{host}:{peer.port}"

    async def __aenter__(self) -> "StorageClient":
        if self._session is None:
            import aiohttp

            self._session = aiohttp.ClientSession(
                connector=aiohttp.TCPConnector(ssl=aiohttp.Fingerprint(self.peer.cert_sha256), limit=2),
                auto_decompress=False,
                trust_env=False,
            )
        return self

    async def __aexit__(self, *exc) -> None:
        if self._owned and self._session is not None:
            await self._session.close()

    @staticmethod
    def _timeout(read: bool = True):
        import aiohttp

        return aiohttp.ClientTimeout(total=None, sock_read=SOCK_READ_TIMEOUT_SECONDS if read else None)

    @staticmethod
    def _headers(grant: Optional[str]) -> dict:
        headers = {"Accept-Encoding": "identity"}
        if grant is not None:
            headers[IMAGE_GRANT_HEADER] = grant
        return headers

    async def open(
        self, *, capability: str, request_id: str, repo_id: str, revision: str, manifest_sha256: str
    ) -> Mapping[str, Any]:
        """Consume the capability on the storage TD: its entry for the model (if any) and the
        image grant that reads, uploads and drops it."""
        async with self._session.post(
            self.base + IMAGE_ROUTE + "open",
            json={
                "repo_id": repo_id,
                "revision": revision,
                "manifest_sha256": manifest_sha256,
                "capability": capability,
                "request_id": request_id,
            },
            allow_redirects=False,
            timeout=self._timeout(),
        ) as response:
            raw = await _bounded_body(response, MAX_ANSWER_BYTES)
            if response.status != 200:
                raise ModelImageError(f"the storage TD answered HTTP {response.status} to open")
        try:
            answer = json.loads(raw)
        except ValueError:
            raise ModelImageError("the storage TD's open answer is not JSON") from None
        if (
            not isinstance(answer, dict)
            or type(answer.get("present")) is not bool
            or answer.get("manifest_sha256") != manifest_sha256
            or answer.get("repo_id") != repo_id
            or answer.get("revision") != revision
            or not isinstance(answer.get("grant"), str)
            or not _GRANT.fullmatch(answer["grant"])
        ):
            raise ModelImageError("the storage TD's open answer is malformed")
        return answer

    async def fetch(
        self,
        manifest_sha256: str,
        part: str,
        destination: Path,
        size: int,
        grant: Optional[str],
        root_hash: str,
    ) -> None:
        """Stream one part of the image with ``root_hash`` into ``destination`` (created, never
        followed), refused at the first byte over ``size``. ``ModelImageChanged`` when the storage
        TD holds another image now, ``ModelImageUnreadable`` unless exactly ``size`` bytes come."""
        import aiohttp

        if part not in PARTS:
            raise ModelImageError("no such model image part")
        descriptor = _create(destination, 0o600)
        written = 0
        try:
            async with self._session.get(
                self.base + IMAGE_ROUTE + f"{manifest_sha256}/{part}",
                headers={**self._headers(grant), ROOT_HASH_HEADER: root_hash},
                allow_redirects=False,
                timeout=self._timeout(),
            ) as response:
                if response.status in (404, 409):
                    raise ModelImageChanged("the storage TD no longer holds the image it opened")
                if response.status != 200:
                    raise ModelImageUnreadable(
                        f"the storage TD answered HTTP {response.status} for a part"
                    )
                async for chunk in response.content.iter_chunked(CHUNK_BYTES):
                    written += len(chunk)
                    if written > size:
                        raise ModelImageRefused("the storage TD sent more than the entry's size")
                    await asyncio.to_thread(_write_all, descriptor, chunk)
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            raise ModelImageUnreadable(
                f"the storage TD's answer broke off ({type(exc).__name__})"
            ) from None
        finally:
            os.close(descriptor)
        if written != size:
            raise ModelImageUnreadable("the storage TD sent less than the entry's size")

    async def upload(
        self, manifest_sha256: str, grant: str, image: Path, tree: Path, root_hash: str
    ) -> None:
        image_bytes, tree_bytes = image.stat().st_size, tree.stat().st_size

        async def body():
            for path in (image, tree):
                with open(path, "rb") as handle:
                    while True:
                        chunk = await asyncio.to_thread(handle.read, CHUNK_BYTES)
                        if not chunk:
                            break
                        yield chunk

        headers = {
            **self._headers(grant),
            IMAGE_BYTES_HEADER: str(image_bytes),
            TREE_BYTES_HEADER: str(tree_bytes),
            ROOT_HASH_HEADER: root_hash,
            "Content-Length": str(image_bytes + tree_bytes),
            "Content-Type": "application/octet-stream",
        }
        async with self._session.put(
            self.base + IMAGE_ROUTE + manifest_sha256,
            data=body(),
            headers=headers,
            allow_redirects=False,
            timeout=self._timeout(read=False),
        ) as response:
            await _bounded_body(response, MAX_ANSWER_BYTES)
            if response.status != 200:
                raise ModelImageError(f"the storage TD answered HTTP {response.status} to an upload")

    async def drop(self, manifest_sha256: str, grant: str, root_hash: Optional[str]) -> None:
        """Drop the image with ``root_hash``, not one another upload put in its place; None, for an
        answer that named no usable image, drops what is held."""
        async with self._session.delete(
            self.base + IMAGE_ROUTE + manifest_sha256,
            headers={**self._headers(grant), **({ROOT_HASH_HEADER: root_hash} if root_hash else {})},
            allow_redirects=False,
            timeout=self._timeout(),
        ) as response:
            await _bounded_body(response, MAX_ANSWER_BYTES)
            if response.status != 200:
                raise ModelImageError(f"the storage TD answered HTTP {response.status} to a drop")


StorageFactory = Callable[[StoragePeer], StorageClient]


# --- Hugging Face ----------------------------------------------------------------------------------


def _https_host(url: str) -> str:
    parts = urlsplit(url)
    if parts.scheme != "https" or not parts.hostname or parts.username or parts.password:
        raise ModelImageError("a Hugging Face URL is not plain https")
    return parts.hostname.lower()


def _redirect_allowed(host: str) -> bool:
    return any(host == suffix or host.endswith("." + suffix) for suffix in HF_REDIRECT_SUFFIXES)


class HuggingFaceDownloader:
    """Lists and downloads one repository at one commit. The token, when given, goes only to
    ``huggingface.co`` itself; it is never logged, written or forwarded on a redirect."""

    def __init__(self, token: Optional[str], *, session=None, endpoint: str = HF_ENDPOINT):
        if token is not None and (not isinstance(token, str) or not _TOKEN.fullmatch(token)):
            raise ModelImageError("the Hugging Face token is malformed")
        self._token = token
        self._session = session
        self._owned = session is None
        self.endpoint = endpoint.rstrip("/")

    def __repr__(self) -> str:
        return f"HuggingFaceDownloader(endpoint={self.endpoint!r}, token={'set' if self._token else 'none'})"

    async def __aenter__(self) -> "HuggingFaceDownloader":
        if self._session is None:
            import aiohttp

            self._session = aiohttp.ClientSession(
                connector=aiohttp.TCPConnector(limit=DOWNLOAD_CONCURRENCY + 1),
                auto_decompress=False,
                trust_env=False,
            )
        return self

    async def __aexit__(self, *exc) -> None:
        self._token = None
        if self._owned and self._session is not None:
            await self._session.close()

    def _headers(self, url: str) -> dict:
        headers = {"Accept-Encoding": "identity"}
        if self._token is not None and _https_host(url) == HF_TOKEN_HOST:
            headers["Authorization"] = f"Bearer {self._token}"
        return headers

    async def _get(self, url: str, *, timeout):
        """GET ``url``, following at most ``MAX_REDIRECTS`` redirects to Hugging Face hosts over
        https; the caller enters and closes the returned response."""
        for _ in range(MAX_REDIRECTS + 1):
            host = _https_host(url)
            if host != HF_TOKEN_HOST and not _redirect_allowed(host):
                raise ModelImageError("a download was redirected away from Hugging Face")
            response = await self._session.get(
                url, headers=self._headers(url), allow_redirects=False, timeout=timeout
            )
            if response.status in (301, 302, 303, 307, 308):
                location = response.headers.get("Location")
                response.release()
                if not location:
                    raise ModelImageError("a Hugging Face redirect names no location")
                url = urljoin(url, location)
                continue
            return response
        raise ModelImageError("too many Hugging Face redirects")

    @staticmethod
    def _status_error(status: int, what: str) -> ModelImageError:
        kind = DownloadInterrupted if status in RETRY_STATUSES else ModelImageError
        return kind(f"Hugging Face answered HTTP {status} for {what}")

    async def _attempts(self, what: str, request: Callable[[], Awaitable[Any]]) -> Any:
        """``request()``, sent again after an interruption, up to ``DOWNLOAD_ATTEMPTS`` times. A
        transport error is named by its type only: its text may hold a signed URL."""
        import aiohttp

        delay = RETRY_DELAY_SECONDS
        for attempt in range(1, DOWNLOAD_ATTEMPTS + 1):
            try:
                return await request()
            except (DownloadInterrupted, aiohttp.ClientError, asyncio.TimeoutError) as exc:
                reason = str(exc) if isinstance(exc, DownloadInterrupted) else type(exc).__name__
            if attempt < DOWNLOAD_ATTEMPTS:
                logger.warning(f"{what}: {reason}; attempt {attempt} of {DOWNLOAD_ATTEMPTS}")
                await asyncio.sleep(delay)
                delay *= 2
        raise ModelImageError(f"{what} failed {DOWNLOAD_ATTEMPTS} times: {reason}")

    async def files(self, repo_id: str, revision: str) -> list[tuple[str, int]]:
        """Every file of the commit with its listed size (``/api/models/<repo>/revision/<commit>``
        with blobs). The listing only says what to fetch: the manifest digest decides."""
        return await self._attempts(
            "the Hugging Face listing", lambda: self._files_once(repo_id, revision)
        )

    async def _files_once(self, repo_id: str, revision: str) -> list[tuple[str, int]]:
        import aiohttp

        url = f"{self.endpoint}/api/models/{repo_id}/revision/{revision}?blobs=true"
        response = await self._get(url, timeout=aiohttp.ClientTimeout(total=LISTING_TIMEOUT_SECONDS))
        try:
            raw = await _bounded_body(response, MAX_LISTING_BYTES)
            if response.status != 200:
                raise self._status_error(response.status, "the listing")
        finally:
            response.release()
        try:
            listing = json.loads(raw)
        except ValueError:
            raise ModelImageError("the Hugging Face listing is not JSON") from None
        if not isinstance(listing, dict) or listing.get("sha") != revision:
            raise ModelImageError("the Hugging Face listing is not of the declared commit")
        siblings = listing.get("siblings")
        if not isinstance(siblings, list) or not 1 <= len(siblings) <= mm.MAX_FILES:
            raise ModelImageError("the Hugging Face listing names no files")
        files: dict[str, int] = {}
        for item in siblings:
            path = item.get("rfilename") if isinstance(item, dict) else None
            size = item.get("size") if isinstance(item, dict) else None
            try:
                mm.validate_path(path)
            except mm.ModelManifestError:
                raise ModelImageError("the Hugging Face listing names an unsafe path") from None
            if type(size) is not int or size < 0 or path in files:
                raise ModelImageError("the Hugging Face listing has no exact size for a file")
            files[path] = size
        return sorted(files.items())

    async def download(
        self, repo_id: str, revision: str, path: str, destination: Path, size: int
    ) -> str:
        """One file into ``destination`` (created, never followed); returns its SHA-256. Refused at
        the first byte over the listed size and unless it is exactly that size."""

        async def once() -> str:
            await asyncio.to_thread(destination.unlink, missing_ok=True)
            return await self._download_once(repo_id, revision, path, destination, size)

        return await self._attempts("a Hugging Face download", once)

    async def _download_once(
        self, repo_id: str, revision: str, path: str, destination: Path, size: int
    ) -> str:
        import aiohttp

        url = f"{self.endpoint}/{repo_id}/resolve/{revision}/{quote(path)}"
        descriptor = _create(destination, 0o644)
        hasher = hashlib.sha256()
        written = 0
        try:
            response = await self._get(
                url, timeout=aiohttp.ClientTimeout(total=None, sock_read=SOCK_READ_TIMEOUT_SECONDS)
            )
            try:
                if response.status != 200:
                    raise self._status_error(response.status, "a file")
                async for chunk in response.content.iter_chunked(CHUNK_BYTES):
                    written += len(chunk)
                    if written > size:
                        raise ModelImageError("Hugging Face sent more than a file's listed size")
                    await asyncio.to_thread(_write_all, descriptor, chunk, hasher)
            finally:
                response.release()
        finally:
            os.close(descriptor)
        if written != size:
            raise DownloadInterrupted("Hugging Face sent less than a file's listed size")
        return hasher.hexdigest()


DownloaderFactory = Callable[[Optional[str]], HuggingFaceDownloader]


# --- sources: where entries come from ------------------------------------------------------------


@dataclass
class Opened:
    """One model's cache entry as a source opened it: the entry (None on a miss), why a held one is
    refused as it stands, the grant that reads, uploads and drops it, and what asks for the Hugging
    Face token of a fill."""

    model: dict
    storage: Optional[StorageClient]
    entry: Optional[ImageEntry]
    grant: Optional[str] = field(default=None, repr=False)
    can_fill: bool = False
    refused: Optional[str] = None
    download_token: Optional[Callable[[], Awaitable[Optional[str]]]] = None


class CapabilitySource:
    """Entries under a validator capability that binds the model's manifest digest, from the lease
    kind's route (``path``): load, fill and drop."""

    def __init__(
        self,
        validator,
        lease_id: str,
        *,
        path: str,
        storage_factory: Optional[StorageFactory] = None,
    ):
        if not isinstance(lease_id, str) or not _ID.fullmatch(lease_id):
            raise ModelImageError("the lease id is malformed")
        if path not in CAPABILITY_PATHS:
            raise ModelImageError("no such model capability route")
        self.validator = validator
        self.lease_id = lease_id
        self.path = path
        self.storage_factory = storage_factory or StorageClient
        self._clients: list[StorageClient] = []

    async def open(self, model: dict, *, max_bytes: int) -> Opened:
        names = {key: model[key] for key in ("repo_id", "revision", "manifest_sha256")}
        request = {"lease_id": self.lease_id, "request_id": str(uuid.uuid4()), **names}
        granted = capability_from_answer(
            await self.validator.request_capability(path=self.path, **request),
            model["manifest_sha256"],
        )
        storage = await self.storage_factory(granted.peer).__aenter__()
        self._clients.append(storage)
        answer = await storage.open(
            capability=granted.capability, request_id=request["request_id"], **names
        )
        opened = Opened(model, storage, None, answer["grant"], can_fill=True)
        if answer["present"]:
            try:
                opened.entry = entry_from_answer(
                    answer, model["manifest_sha256"], max_bytes=max_bytes
                )
            except ModelImageError as exc:
                opened.refused = str(exc)

        async def download_token() -> Optional[str]:
            path = DOWNLOAD_TOKEN_PATHS.get(self.path)
            if path is None:
                return None
            return token_from_answer(
                await self.validator.request_download_token(path=path, **request)
            )

        opened.download_token = download_token
        return opened

    async def close(self) -> None:
        for client in self._clients:
            try:
                await client.__aexit__(None, None, None)
            except Exception:  # noqa: BLE001
                pass
        self._clients.clear()


# --- the view ------------------------------------------------------------------------------------


def _label(model: dict) -> str:
    return f"{model['repo_id']}@{model['revision']}"


@dataclass
class LoadedModel:
    model: dict
    directory: Path
    loops: list = field(default_factory=list)
    dm_name: Optional[str] = None
    mounted: bool = False

    @property
    def image(self) -> Path:
        return self.directory / IMAGE_NAME

    @property
    def tree(self) -> Path:
        return self.directory / TREE_NAME

    @property
    def mountpoint(self) -> Path:
        return self.directory / "hub"

    @property
    def repo_root(self) -> Path:
        return self.mountpoint / repo_folder(self.model["repo_id"])


class ModelView:
    """The placement's loaded models under ``root`` (TD scratch): per model an image, its tree, two
    read-only loop devices, a dm-verity device and a read-only EROFS mount."""

    def __init__(self, root: Path, run: RunFn):
        self.root = Path(root)
        self.run = run
        self.loaded: dict[str, LoadedModel] = {}
        self.models: list[dict] = []
        # The upload of the images this load filled, while it runs.
        self.upload: Optional[asyncio.Task] = None

    def directory(self, model: dict) -> Path:
        return self.root / model["manifest_sha256"]

    def prepare(self, model: dict) -> LoadedModel:
        """The model's scratch directory (0700), owned by the view from here on, so a teardown
        removes it whatever happened in it."""
        manifest = model["manifest_sha256"]
        if manifest in self.loaded:
            raise ModelImageError(f"model {_label(model)} is declared twice")
        loaded = LoadedModel(model, self.directory(model))
        loaded.directory.mkdir(mode=0o700)
        self.loaded[manifest] = loaded
        return loaded

    def cache_dirs(self) -> dict[str, Path]:
        """Each model's checked view as ``model_check.check_and_record`` reads it (``<dir>/hub``)."""
        return {manifest: loaded.directory for manifest, loaded in self.loaded.items()}

    async def _attach(self, path: Path) -> str:
        rc, out, _err = await self.run(["losetup", "--find", "--show", "--read-only", str(path)])
        device = (out or "").strip()
        if rc != 0 or not _LOOP.fullmatch(device):
            raise ModelImageError("losetup could not attach a model image read-only")
        return device

    async def open(self, model: dict, root_hash: str) -> LoadedModel:
        """Attach, open under dm-verity with the agent's fixed parameters and ``root_hash``, and mount
        read-only. A verity or mount refusal raises ``ModelImageRefused``."""
        if not isinstance(root_hash, str) or not _HEX64.fullmatch(root_hash):
            raise ModelImageRefused(f"model {_label(model)}: the root hash is malformed")
        loaded = self.loaded.get(model["manifest_sha256"]) or self.prepare(model)
        if loaded.loops or loaded.dm_name is not None or loaded.mounted:
            raise ModelImageError(f"model {_label(model)} is already open")
        image_bytes = loaded.image.stat().st_size
        blocks = data_blocks(image_bytes)
        if loaded.tree.stat().st_size != expected_tree_bytes(image_bytes):
            raise ModelImageRefused(f"model {_label(model)}: the hash tree is not the image's")
        loaded.loops.append(await self._attach(loaded.image))
        loaded.loops.append(await self._attach(loaded.tree))
        name = DM_PREFIX + model["manifest_sha256"][:32]
        rc, _out, _err = await self.run(
            [
                "veritysetup",
                "open",
                "--no-superblock",
                "--format=1",
                f"--hash={VERITY_HASH}",
                f"--data-block-size={BLOCK_BYTES}",
                f"--hash-block-size={BLOCK_BYTES}",
                f"--data-blocks={blocks}",
                f"--salt={model['manifest_sha256']}",
                loaded.loops[0],
                name,
                loaded.loops[1],
                root_hash,
            ]
        )
        if rc != 0:
            raise ModelImageRefused(f"model {_label(model)}: dm-verity refused the image")
        loaded.dm_name = name
        loaded.mountpoint.mkdir(mode=0o755, exist_ok=True)
        rc, _out, _err = await self.run(
            ["mount", "-t", "erofs", "-o", MOUNT_OPTIONS, f"/dev/mapper/{name}", str(loaded.mountpoint)]
        )
        if rc != 0:
            raise ModelImageRefused(f"model {_label(model)}: the verified image does not mount")
        loaded.mounted = True
        return loaded

    def prepare_cache(self, cache_dir: Path, owner: tuple[int, int]) -> None:
        """In the placement's writable ``/cache``: each model's repository directory with ``refs``,
        ``.no_exist`` and the hub's ``.locks`` writable, and the two read-only mount points."""
        hub = Path(cache_dir) / "hub"
        for loaded in self.loaded.values():
            folder = repo_folder(loaded.model["repo_id"])
            for directory in (
                hub,
                hub / ".locks",
                hub / ".locks" / folder,
                hub / folder,
                hub / folder / "refs",
                hub / folder / ".no_exist",
                hub / folder / "blobs",
                hub / folder / "snapshots",
                hub / folder / "snapshots" / loaded.model["revision"],
            ):
                directory.mkdir(mode=0o755, exist_ok=True)
                if directory.is_symlink() or not directory.is_dir():
                    raise ModelImageError("the placement cache holds a link where a model goes")
                os.chown(directory, *owner, follow_symlinks=False)

    def bind_args(self) -> list[str]:
        """Each model's blobs and snapshot, bound read-only over the placement's ``/cache``."""
        args: list[str] = []
        for loaded in self.loaded.values():
            if not loaded.mounted:
                raise ModelImageError("a model is not mounted")
            folder = repo_folder(loaded.model["repo_id"])
            revision = loaded.model["revision"]
            target = f"/cache/hub/{folder}"
            args += [
                "-v",
                f"{loaded.repo_root / 'blobs'}:{target}/blobs:{BIND_OPTIONS}",
                "-v",
                f"{loaded.repo_root / 'snapshots' / revision}:{target}/snapshots/{revision}:{BIND_OPTIONS}",
            ]
        return args

    def env(self) -> dict[str, str]:
        """``CHUTES_MODEL_MANIFESTS`` (the signed models, canonical JSON), offline Hugging Face."""
        return {
            "CHUTES_MODEL_MANIFESTS": model_check.models_json(self.models),
            "HF_HUB_OFFLINE": "1",
            "HF_HOME": "/cache",
        }

    async def end_upload(self) -> None:
        """Stop an unfinished upload; the storage TD keeps only a whole one."""
        upload, self.upload = self.upload, None
        if upload is not None:
            upload.cancel()
            await asyncio.gather(upload, return_exceptions=True)

    async def discard(self, manifest: str) -> bool:
        """Unmount one model, close its verity device, detach its loop devices and remove its scratch
        copies; True when every step succeeded. Never raises."""
        loaded = self.loaded.get(manifest)
        if loaded is None:
            return True
        steps = []
        if loaded.mounted:
            steps.append(("umount", ["umount", str(loaded.mountpoint)]))
        if loaded.dm_name is not None:
            steps.append(("close", ["veritysetup", "close", loaded.dm_name]))
        steps += [("detach", ["losetup", "-d", device]) for device in reversed(loaded.loops)]
        for name, argv in steps:
            try:
                rc, _out, _err = await self.run(argv)
            except Exception:  # noqa: BLE001
                rc = -1
            if rc != 0:
                logger.error(f"model image {manifest[:16]}: {name} failed")
                return False
            if name == "umount":
                loaded.mounted = False
            elif name == "close":
                loaded.dm_name = None
            else:
                loaded.loops.remove(argv[-1])
        try:
            await asyncio.to_thread(shutil.rmtree, loaded.directory)
        except FileNotFoundError:
            pass
        except OSError:
            self.loaded.pop(manifest, None)
            return False
        self.loaded.pop(manifest, None)
        return True

    async def teardown(self) -> bool:
        """End an unfinished upload and discard every model; True when every step succeeded. Never
        raises."""
        await self.end_upload()
        complete = True
        for manifest in reversed(list(self.loaded)):
            complete = await self.discard(manifest) and complete
        return complete


# --- fill --------------------------------------------------------------------------------------


def _free_bytes(path: Path) -> int:
    stats = os.statvfs(path)
    return stats.f_bavail * stats.f_frsize


def _snapshot_link(path: str, digest: str) -> str:
    return "../" * (len(path.split("/")) + 1) + "blobs/" + digest


def _pad(path: Path) -> int:
    size = path.stat().st_size
    padded = max(-(-size // BLOCK_BYTES) * BLOCK_BYTES, MIN_IMAGE_BLOCKS * BLOCK_BYTES)
    if padded != size:
        os.truncate(path, padded)
    return padded


async def fill(
    opened: Opened,
    directory: Path,
    *,
    run: RunFn,
    max_bytes: int,
    downloader_factory: Optional[DownloaderFactory] = None,
) -> str:
    """Download the model, check its manifest digest and build the image and its tree in
    ``directory``; returns the root hash. Nothing is built unless the downloaded files have the
    declared digest."""
    model = opened.model
    manifest = model["manifest_sha256"]
    downloader_factory = downloader_factory or HuggingFaceDownloader
    folder = repo_folder(model["repo_id"])
    source = directory / "src"
    repo = source / folder
    blobs = repo / "blobs"
    snapshot = repo / "snapshots" / model["revision"]
    staging = repo / ".incoming"
    for path in (source, repo, blobs, repo / "snapshots", snapshot, staging):
        path.mkdir(mode=0o755)
    token = await opened.download_token() if opened.download_token is not None else None
    async with downloader_factory(token) as downloader:
        del token
        files = await downloader.files(model["repo_id"], model["revision"])
        total = sum(size for _path, size in files)
        # The download, the image (about as large) and its tree all sit in scratch at once.
        needed = 2 * total + total // 64 + 16 * BLOCK_BYTES * (len(files) + 1)
        if needed > max_bytes:
            raise ModelImageError(f"model {_label(model)} does not fit the placement's cache budget")
        if _free_bytes(directory) < needed + FREE_SPACE_MARGIN_BYTES:
            raise ModelImageError(f"the scratch has no room for model {_label(model)}")
        slots = asyncio.Semaphore(DOWNLOAD_CONCURRENCY)

        async def fetch(index: int, path: str, size: int) -> None:
            async with slots:
                incoming = staging / str(index)
                digest = await downloader.download(
                    model["repo_id"], model["revision"], path, incoming, size
                )
            blob = blobs / digest
            if os.path.lexists(blob):
                incoming.unlink()
            else:
                os.rename(incoming, blob)
            link = snapshot.joinpath(*path.split("/"))
            link.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
            os.symlink(_snapshot_link(path, digest), link)

        tasks = [
            asyncio.ensure_future(fetch(index, path, size))
            for index, (path, size) in enumerate(files)
        ]
        try:
            await asyncio.gather(*tasks)
        except BaseException:
            # No download outlives the fill: the scratch is removed right after.
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
    staging.rmdir()
    try:
        await asyncio.to_thread(
            mm.verify_snapshot,
            snapshot,
            model["repo_id"],
            model["revision"],
            expected_sha256=manifest,
            blobs_root=blobs,
        )
    except mm.ModelManifestError as exc:
        raise ModelImageError(
            f"model {_label(model)}: the downloaded files are not the declared model ({exc.code})"
        ) from None
    image, tree = directory / IMAGE_NAME, directory / TREE_NAME
    # A random UUID would give each machine another root hash for the same files.
    image_uuid = str(uuid.UUID(manifest[:32]))
    rc, _out, _err = await run(
        ["mkfs.erofs", "-T0", "--all-root", "-U", image_uuid, str(image), str(source)]
    )
    if rc != 0:
        raise ModelImageError(f"model {_label(model)}: mkfs.erofs failed")
    image_bytes = await asyncio.to_thread(_pad, image)
    await asyncio.to_thread(shutil.rmtree, source)
    rc, out, _err = await run(
        [
            "veritysetup",
            "format",
            "--no-superblock",
            "--format=1",
            f"--hash={VERITY_HASH}",
            f"--data-block-size={BLOCK_BYTES}",
            f"--hash-block-size={BLOCK_BYTES}",
            f"--salt={manifest}",
            str(image),
            str(tree),
        ]
    )
    found = _ROOT_HASH_LINE.search(out or "")
    if rc != 0 or found is None:
        raise ModelImageError(f"model {_label(model)}: veritysetup format failed")
    if tree.stat().st_size != expected_tree_bytes(image_bytes):
        raise ModelImageError(f"model {_label(model)}: the hash tree is not the image's")
    return found.group(1)


async def _upload_filled(filled: list, source) -> None:
    """Give the storage TD each image this load filled and checked, then close ``source``. The
    cache is only a cache: a failure is logged."""
    try:
        for opened, loaded, root_hash in filled:
            label = _label(opened.model)
            try:
                await opened.storage.upload(
                    opened.model["manifest_sha256"], opened.grant, loaded.image, loaded.tree, root_hash
                )
                logger.info(f"model {label}: the storage TD took the image")
            except Exception as exc:  # noqa: BLE001 - every later load checks the content again
                logger.warning(
                    f"model {label}: the storage TD did not take the image: {type(exc).__name__}"
                )
    finally:
        await source.close()


# --- load ----------------------------------------------------------------------------------------


async def _drop(opened: Optional[Opened]) -> None:
    if opened is None or opened.storage is None or opened.grant is None:
        if opened is not None:
            logger.error(
                f"model {_label(opened.model)} refused; no capability to drop the storage TD's entry"
            )
        return
    try:
        root_hash = opened.entry.root_hash if opened.entry is not None else None
        await opened.storage.drop(opened.model["manifest_sha256"], opened.grant, root_hash)
    except Exception as exc:  # noqa: BLE001
        logger.error(f"model {_label(opened.model)}: the storage TD did not drop it: {type(exc).__name__}")


@dataclass
class _Held:
    """One opened model of a load; ``root_hash`` of the image this load built, None for a held one."""

    opened: Opened
    size: int
    filled_root: Optional[str] = None


async def _fetch_entry(opened: Opened, directory: Path) -> None:
    """Both parts of the opened entry into ``directory``, read again when the transfer breaks off."""
    entry = opened.entry
    for part, size, name in (
        ("image", entry.image_bytes, IMAGE_NAME),
        ("tree", entry.tree_bytes, TREE_NAME),
    ):
        for attempt in range(1, FETCH_ATTEMPTS + 1):
            try:
                await opened.storage.fetch(
                    entry.manifest_sha256, part, directory / name, size, opened.grant, entry.root_hash
                )
                break
            except ModelImageUnreadable as exc:
                if attempt == FETCH_ATTEMPTS:
                    raise
                logger.warning(f"model {_label(opened.model)}: {exc}; reading the {part} again")
                await asyncio.sleep(RETRY_DELAY_SECONDS)
                await asyncio.to_thread((directory / name).unlink, missing_ok=True)


async def _load_one(
    view: ModelView,
    source,
    model: dict,
    *,
    max_bytes: int,
    downloader_factory: Optional[DownloaderFactory],
) -> _Held:
    """Open ``model`` under dm-verity in ``view``: the storage TD's image, or one filled here when it
    holds none or none that can be used."""
    label = _label(model)
    for attempt in range(1, OPEN_ATTEMPTS + 1):
        opened = await source.open(model, max_bytes=max_bytes)
        loaded = view.prepare(model)
        filled_root = None
        if opened.entry is None and opened.refused is None:
            if not opened.can_fill:
                raise ModelImageError(
                    f"model {label} is not in the host's model cache and this launch cannot fill it"
                )
            filled_root = await fill(
                opened,
                loaded.directory,
                run=view.run,
                max_bytes=max_bytes,
                downloader_factory=downloader_factory,
            )
            await view.open(model, filled_root)
        else:
            try:
                if opened.refused is not None:
                    raise ModelImageRefused(opened.refused)
                entry = opened.entry
                if _free_bytes(loaded.directory) < (
                    entry.image_bytes + entry.tree_bytes + FREE_SPACE_MARGIN_BYTES
                ):
                    raise ModelImageError(f"the scratch has no room for model {label}")
                await _fetch_entry(opened, loaded.directory)
                await view.open(model, entry.root_hash)
            except (ModelImageRefused, ModelImageUnreadable, ModelImageChanged) as exc:
                if not isinstance(exc, ModelImageChanged):
                    await _drop(opened)
                if attempt == OPEN_ATTEMPTS:
                    raise
                logger.warning(f"model {label}: the held image is not used ({exc}); opening it again")
                if not await view.discard(model["manifest_sha256"]):
                    raise ModelImageError(f"model {label}: the scratch could not be cleared") from None
                continue
        return _Held(opened, loaded.image.stat().st_size + loaded.tree.stat().st_size, filled_root)
    raise AssertionError("unreachable")


async def load_models(
    *,
    config_id: str,
    models: list[dict],
    root: Path,
    run: RunFn,
    source,
    max_bytes: int,
    store=None,
    downloader_factory: Optional[DownloaderFactory] = None,
    max_workers: Optional[int] = None,
) -> ModelView:
    """Load every declared model into ``root`` (``_load_one``), each open under dm-verity and mounted
    read-only, and run ``model_check.check_and_record`` over the mounted views. A held image the
    check refuses is dropped and filled once. Returns the view, with the upload of the images it
    filled under way (``view.upload``); on any failure everything is torn down and the error raised."""
    models = model_check.validate_models(models)
    if type(max_bytes) is not int or max_bytes <= 0:
        raise ModelImageError("the placement's cache budget is not a positive integer")
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise ModelImageError("the model scratch is not a directory")
    view = ModelView(root, run)
    view.models = models
    held: dict[str, _Held] = {}
    refused_once: set[str] = set()

    async def load(model: dict) -> None:
        manifest = model["manifest_sha256"]
        held.pop(manifest, None)
        used = sum(item.size for item in held.values())
        held[manifest] = await _load_one(
            view, source, model, max_bytes=max_bytes - used, downloader_factory=downloader_factory
        )

    try:
        for model in models:
            await load(model)
        while True:
            try:
                await model_check.check_and_record(
                    config_id, models, view.cache_dirs(), store=store, max_workers=max_workers
                )
                break
            except model_check.ModelCheckRefused as exc:
                manifest = (exc.model or {}).get("manifest_sha256")
                item = held.get(manifest)
                if item is None or item.filled_root is not None:
                    raise
                await _drop(item.opened)
                if manifest in refused_once or not await view.discard(manifest):
                    raise
                refused_once.add(manifest)
                logger.warning(f"model {_label(item.opened.model)}: the held image is refused ({exc})")
                await load(item.opened.model)
    except BaseException:
        await view.teardown()
        await source.close()
        raise
    filled = [
        (item.opened, view.loaded[manifest], item.filled_root)
        for manifest, item in held.items()
        if item.filled_root is not None
    ]
    if filled:
        view.upload = asyncio.create_task(_upload_filled(filled, source))
    else:
        await source.close()
    logger.info(
        f"placement {config_id}: {len(models)} model(s) loaded under dm-verity and checked"
    )
    return view


# --- residue -----------------------------------------------------------------------------------


def _mounts_under(root: Path, mountinfo: str = "/proc/self/mountinfo") -> list[str]:
    prefix = str(root).rstrip("/") + "/"
    found = []
    try:
        lines = Path(mountinfo).read_text().splitlines()
    except OSError:
        return found
    for line in lines:
        fields = line.split()
        if len(fields) > 4:
            point = fields[4].encode().decode("unicode_escape")
            if point.startswith(prefix):
                found.append(point)
    return sorted(found, key=len, reverse=True)


def open_devices(mapper: str = "/dev/mapper") -> list[str]:
    """The model verity devices that are open (any placement's: one placement per TD)."""
    try:
        return sorted(name for name in os.listdir(mapper) if name.startswith(DM_PREFIX))
    except OSError:
        return []


async def teardown_abandoned(root: Path, run: RunFn, *, mountinfo: str = "/proc/self/mountinfo",
                             mapper: str = "/dev/mapper") -> bool:
    """After an agent restart lost the view: unmount everything under ``root``, close every model
    verity device and detach the loop devices backed by files under ``root``. Never raises; True
    when nothing is left."""
    complete = True
    for point in _mounts_under(Path(root), mountinfo):
        rc, _out, _err = await run(["umount", point])
        complete &= rc == 0
    for name in open_devices(mapper):
        rc, _out, _err = await run(["veritysetup", "close", name])
        complete &= rc == 0
    rc, out, _err = await run(["losetup", "--list", "--json", "--output", "NAME,BACK-FILE"])
    if rc == 0:
        try:
            devices = json.loads(out or "{}").get("loopdevices") or []
        except (ValueError, AttributeError):
            devices = []
        prefix = str(root).rstrip("/") + "/"
        for device in devices:
            name, backing = device.get("name"), device.get("back-file") or ""
            if isinstance(name, str) and _LOOP.fullmatch(name) and backing.startswith(prefix):
                rc, _out, _err = await run(["losetup", "-d", name])
                complete &= rc == 0
    else:
        complete = False
    return bool(complete) and not open_devices(mapper)
