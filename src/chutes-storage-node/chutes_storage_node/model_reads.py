"""Chutes-private model reads (``CHUTEFS_MODEL_READ_GRANTS``).

With the switch off, ``GET /storage/model/file`` stays public: model bytes are public Hugging Face
content and every fetcher verifies them against the manifest. With it on, the route serves a read
only for one of two callers, checked before the filesystem is touched (so a refusal is no existence
oracle):

* **A read grant** (``X-ChuteFS-Model-Grant``) this node issued with the answer to a
  ``/storage/model/ensure`` whose validator capability it had just consumed. The grant names this
  node, the repository and the immutable revision, and expires after
  ``CHUTEFS_MODEL_READ_GRANT_TTL_SECONDS``. It is an HMAC under a key generated at process start
  and never written anywhere, so a restart revokes every grant. The node requests no client
  certificate, so the grant is a bearer value: whoever holds it reads that one repo@revision until
  it expires. Grants travel only inside TLS pinned to this node's attested certificate (the
  placement relay, the prod-compat prefill).
* **A storage peer** fetching peer-first (``models._fetch_from_peer``): the request carries the
  peer's server id, a unix timestamp and a signature with the peer's attested TLS key over
  :func:`peer_read_message`, which names this node's server id and serving SPKI, the repository,
  revision, path and timestamp. The node verifies it against the certificate the validator vouches
  for (``GET /storage/peers/cert/{id}``, only for a currently attested storage TD) and accepts a
  timestamp within ``PEER_READ_WINDOW_SECONDS``.

Model images (``/storage/model_image/...``, one dm-verity EROFS image per ``manifest_sha256``) use
their own grant (``X-ChuteFS-Model-Image-Grant``, ``ModelImageGrants``): the node issues it with
the answer to ``/storage/model_image/open``, under a consumed validator capability that binds that
manifest digest. It names this node and the manifest digest, expires after
``CHUTEFS_MODEL_IMAGE_GRANT_TTL_SECONDS``, and authorizes reading, uploading and dropping that one
image. Every image route but ``open`` needs it, whatever ``CHUTEFS_MODEL_READ_GRANTS`` says: an
image can hold a gated model.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import time
from typing import Mapping, Optional

from cryptography import x509
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, ed25519, padding, rsa

GRANT_HEADER = "X-ChuteFS-Model-Grant"
IMAGE_GRANT_HEADER = "X-ChuteFS-Model-Image-Grant"
PEER_SERVER_HEADER = "X-ChuteFS-Peer-Server"
PEER_TS_HEADER = "X-ChuteFS-Peer-Ts"
PEER_SIGNATURE_HEADER = "X-ChuteFS-Peer-Signature"
READ_HEADERS = (GRANT_HEADER, PEER_SERVER_HEADER, PEER_TS_HEADER, PEER_SIGNATURE_HEADER)

GRANT_PREFIX = "cmrg1"
GRANT_SCHEMA = b"chutefs-model-read-grant-v1"
PEER_READ_SCHEMA = "chutefs-model-peer-read-v1"
PEER_READ_WINDOW_SECONDS = 60
DEFAULT_GRANT_TTL_SECONDS = 1800
# As long as the longest load: an image is uploaded, or dropped, hours after it was opened.
DEFAULT_IMAGE_GRANT_TTL_SECONDS = 4 * 3600

# cmrg1.<expires unix seconds>.<32 hex nonce>.<64 hex mac>
GRANT_RE = re.compile(r"cmrg1\.[0-9]{1,12}\.[0-9a-f]{32}\.[0-9a-f]{64}")
IMAGE_GRANT_PREFIX = "cmig1"
IMAGE_GRANT_SCHEMA = b"chutefs-model-image-grant-v1"
IMAGE_GRANT_RE = re.compile(r"cmig1\.[0-9]{1,12}\.[0-9a-f]{32}\.[0-9a-f]{64}")
_MANIFEST_RE = re.compile(r"[0-9a-f]{64}")
_SERVER_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}")
_TS_RE = re.compile(r"[0-9]{1,12}")
_SIGNATURE_RE = re.compile(r"[0-9a-f]{2,2048}")


class ModelReadRefused(Exception):
    """A model read without a valid grant or peer proof (the route answers 403)."""


def _grant_message(
    server_id: str, repo_id: str, revision: str, expires: int, nonce: str
) -> bytes:
    return b"\n".join(
        (
            GRANT_SCHEMA,
            server_id.encode(),
            repo_id.encode(),
            revision.encode(),
            str(expires).encode(),
            nonce.encode(),
        )
    )


class ModelReadGrants:
    """Mint and check this node's read grants under a per-process key."""

    def __init__(self, server_id: str, *, key: Optional[bytes] = None):
        self.server_id = server_id
        self._key = key if key is not None else secrets.token_bytes(32)

    def _mac(self, repo_id: str, revision: str, expires: int, nonce: str) -> str:
        return hmac.new(
            self._key,
            _grant_message(self.server_id, repo_id, revision, expires, nonce),
            hashlib.sha256,
        ).hexdigest()

    def issue(
        self,
        repo_id: str,
        revision: str,
        *,
        ttl_seconds: int = DEFAULT_GRANT_TTL_SECONDS,
        now: Optional[float] = None,
    ) -> tuple[str, int]:
        """A grant for ``repo_id@revision`` and its expiry (unix seconds)."""
        if type(ttl_seconds) is not int or ttl_seconds <= 0:
            raise ValueError("read grant TTL must be a positive integer")
        expires = int(time.time() if now is None else now) + ttl_seconds
        nonce = secrets.token_hex(16)
        return (
            f"{GRANT_PREFIX}.{expires}.{nonce}.{self._mac(repo_id, revision, expires, nonce)}",
            expires,
        )

    def check(
        self, grant: str, repo_id: str, revision: str, *, now: Optional[float] = None
    ) -> None:
        """Raise ``ModelReadRefused`` unless ``grant`` is this node's live grant for exactly
        ``repo_id@revision``."""
        if not isinstance(grant, str) or not GRANT_RE.fullmatch(grant):
            raise ModelReadRefused("malformed read grant")
        _prefix, expires_text, nonce, mac = grant.split(".")
        expires = int(expires_text)
        if not hmac.compare_digest(mac, self._mac(repo_id, revision, expires, nonce)):
            raise ModelReadRefused("read grant does not name this node and repo@revision")
        if int(time.time() if now is None else now) >= expires:
            raise ModelReadRefused("read grant expired")


class ModelImageGrants:
    """Mint and check this node's model image grants under a per-process key."""

    def __init__(self, server_id: str, *, key: Optional[bytes] = None):
        self.server_id = server_id
        self._key = key if key is not None else secrets.token_bytes(32)

    def _mac(self, manifest_sha256: str, expires: int, nonce: str) -> str:
        message = b"\n".join(
            (
                IMAGE_GRANT_SCHEMA,
                self.server_id.encode(),
                manifest_sha256.encode(),
                str(expires).encode(),
                nonce.encode(),
            )
        )
        return hmac.new(self._key, message, hashlib.sha256).hexdigest()

    def issue(
        self,
        manifest_sha256: str,
        *,
        ttl_seconds: int = DEFAULT_IMAGE_GRANT_TTL_SECONDS,
        now: Optional[float] = None,
    ) -> tuple[str, int]:
        """A grant for the model image ``manifest_sha256`` and its expiry (unix seconds)."""
        if not isinstance(manifest_sha256, str) or not _MANIFEST_RE.fullmatch(manifest_sha256):
            raise ValueError("a model image is named by a 64-hex manifest digest")
        if type(ttl_seconds) is not int or ttl_seconds <= 0:
            raise ValueError("model image grant TTL must be a positive integer")
        expires = int(time.time() if now is None else now) + ttl_seconds
        nonce = secrets.token_hex(16)
        return (
            f"{IMAGE_GRANT_PREFIX}.{expires}.{nonce}.{self._mac(manifest_sha256, expires, nonce)}",
            expires,
        )

    def check(self, grant: Optional[str], manifest_sha256: str, *, now: Optional[float] = None) -> None:
        """Raise ``ModelReadRefused`` unless ``grant`` is this node's live grant for exactly the
        model image ``manifest_sha256``."""
        if not isinstance(grant, str) or not IMAGE_GRANT_RE.fullmatch(grant):
            raise ModelReadRefused("malformed model image grant")
        _prefix, expires_text, nonce, mac = grant.split(".")
        expires = int(expires_text)
        if not hmac.compare_digest(mac, self._mac(manifest_sha256, expires, nonce)):
            raise ModelReadRefused("model image grant does not name this node and image")
        if int(time.time() if now is None else now) >= expires:
            raise ModelReadRefused("model image grant expired")


def peer_read_message(
    *,
    requester_server_id: str,
    target_server_id: str,
    target_spki_sha256: str,
    repo_id: str,
    revision: str,
    path: str,
    ts: int,
) -> bytes:
    return "\n".join(
        (
            PEER_READ_SCHEMA,
            requester_server_id,
            target_server_id,
            target_spki_sha256,
            repo_id,
            revision,
            path,
            str(ts),
        )
    ).encode()


def sign_with_attested_key(key_path: str, message: bytes) -> str:
    """Hex signature over ``message`` with this guest's attested TLS key (RSA PKCS#1 v1.5,
    ECDSA or Ed25519, each with SHA-256 where the scheme takes a hash)."""
    with open(key_path, "rb") as file_handle:
        private_key = serialization.load_pem_private_key(file_handle.read(), password=None)
    if isinstance(private_key, rsa.RSAPrivateKey):
        signature = private_key.sign(message, padding.PKCS1v15(), hashes.SHA256())
    elif isinstance(private_key, ec.EllipticCurvePrivateKey):
        signature = private_key.sign(message, ec.ECDSA(hashes.SHA256()))
    elif isinstance(private_key, ed25519.Ed25519PrivateKey):
        signature = private_key.sign(message)
    else:
        raise RuntimeError("Unsupported attested TLS key type for a peer read.")
    return signature.hex()


def verify_attested_signature(cert_pem: str, message: bytes, signature_hex: str) -> bool:
    """Whether ``signature_hex`` verifies over ``message`` under exactly one certificate's key."""
    try:
        certificates = x509.load_pem_x509_certificates(cert_pem.encode("ascii"))
        if len(certificates) != 1:
            return False
        public_key = certificates[0].public_key()
        signature = bytes.fromhex(signature_hex)
        if isinstance(public_key, rsa.RSAPublicKey):
            public_key.verify(signature, message, padding.PKCS1v15(), hashes.SHA256())
        elif isinstance(public_key, ec.EllipticCurvePublicKey):
            public_key.verify(signature, message, ec.ECDSA(hashes.SHA256()))
        elif isinstance(public_key, ed25519.Ed25519PublicKey):
            public_key.verify(signature, message)
        else:
            return False
    except (InvalidSignature, ValueError, TypeError, UnicodeError):
        return False
    return True


def peer_read_headers(
    *,
    key_path: str,
    requester_server_id: str,
    target_server_id: str,
    target_spki_sha256: str,
    repo_id: str,
    revision: str,
    path: str,
    now: Optional[float] = None,
) -> dict[str, str]:
    """The headers a storage peer sends to read one model file from ``target_server_id``."""
    ts = int(time.time() if now is None else now)
    message = peer_read_message(
        requester_server_id=requester_server_id,
        target_server_id=target_server_id,
        target_spki_sha256=target_spki_sha256,
        repo_id=repo_id,
        revision=revision,
        path=path,
        ts=ts,
    )
    return {
        PEER_SERVER_HEADER: requester_server_id,
        PEER_TS_HEADER: str(ts),
        PEER_SIGNATURE_HEADER: sign_with_attested_key(key_path, message),
    }


def single_header(headers, name: str) -> Optional[str]:
    """One header's value; a repeated header is refused."""
    getlist = getattr(headers, "getlist", None)
    values = list(getlist(name)) if getlist is not None else (
        [headers[name]] if name in headers else []
    )
    if len(values) > 1:
        raise ModelReadRefused(f"{name} is repeated")
    return values[0] if values else None


async def check_peer_read(
    headers: Mapping[str, str],
    *,
    peer_cert,
    target_server_id: str,
    target_spki_sha256: Optional[str],
    repo_id: str,
    revision: str,
    path: str,
    now: Optional[float] = None,
) -> str:
    """Verify a storage peer's signed read; returns the peer's server id. ``peer_cert(server_id)``
    returns the validator-vouched PEM (or None)."""
    server_id = single_header(headers, PEER_SERVER_HEADER)
    ts_text = single_header(headers, PEER_TS_HEADER)
    signature = single_header(headers, PEER_SIGNATURE_HEADER)
    if not server_id or not ts_text or not signature:
        raise ModelReadRefused("incomplete peer read headers")
    if (
        not _SERVER_ID_RE.fullmatch(server_id)
        or not _TS_RE.fullmatch(ts_text)
        or not _SIGNATURE_RE.fullmatch(signature)
    ):
        raise ModelReadRefused("malformed peer read headers")
    if not target_spki_sha256:
        raise ModelReadRefused("this node does not know its serving certificate")
    if server_id == target_server_id:
        raise ModelReadRefused("a node does not read from itself")
    ts = int(ts_text)
    current = int(time.time() if now is None else now)
    if abs(current - ts) > PEER_READ_WINDOW_SECONDS:
        raise ModelReadRefused("peer read timestamp outside the window")
    pem = await peer_cert(server_id)
    if not isinstance(pem, str) or not pem:
        raise ModelReadRefused("the validator does not vouch for this storage peer")
    message = peer_read_message(
        requester_server_id=server_id,
        target_server_id=target_server_id,
        target_spki_sha256=target_spki_sha256,
        repo_id=repo_id,
        revision=revision,
        path=path,
        ts=ts,
    )
    if not verify_attested_signature(pem, message, signature):
        raise ModelReadRefused("peer read signature does not verify")
    return server_id
