"""The claim token: anti-race only.

``chutes-owner-vm/v1/claim-token`` is an ES256 compact JWS, header ``{alg: ES256, typ:
chutes-owner-vm/v1/claim-token[, kid: sha256(launch key SPKI DER)]}`` (bare metal sets ``kid``, the
GCP issuer does not), payload exactly ``{iss: "chutes", purpose: "chutes-owner-vm/v1/claim", aud,
vm_id, claim_key_set_sha256, iat, exp, jti}`` with ``exp - iat`` at most 600 s, signed by the
validator launch key. Stage 0 verifies it **without consuming it** against the launch keys baked into
its verity root and requires:

- ``aud`` = its own audience (bare metal: the claims' ``server_id``; GCP: the GCE instance id of its
  own Google-signed AK certificate), compared as decimal text when the issuer wrote a number;
- ``vm_id`` = its own VM id when it knows one (bare metal: the claims' ``vm_workload_id``);
- ``claim_key_set_sha256`` = the expected H(set) when it knows one (bare metal: the signed
  declaration's).

Expiry is advisory (never checked against the guest clock). The token is never evidence, never a
substitute for the OCK signature, and the owner client never checks it.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import re
from pathlib import Path
from typing import Optional

from chutes_owner_vm_stage0 import protocol

MAX_TOKEN_BYTES = 8192
MAX_LIFETIME_SECONDS = 600
PAYLOAD_KEYS = frozenset(
    {"iss", "purpose", "aud", "vm_id", "claim_key_set_sha256", "iat", "exp", "jti"}
)
_COMPACT = re.compile(r"[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+")
_HEX64 = re.compile(r"[0-9a-f]{64}")


class TokenInvalid(Exception):
    """The presented claim token does not admit the caller (answered 401 claim_token_invalid)."""


def _b64url(text: str) -> bytes:
    try:
        return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))
    except (binascii.Error, ValueError):
        raise TokenInvalid("not base64url") from None


def spki_id(public_key) -> str:
    from cryptography.hazmat.primitives import serialization

    return hashlib.sha256(
        public_key.public_bytes(
            serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo
        )
    ).hexdigest()


def load_keys(directory) -> dict:
    """The baked launch keys: every ``*.pub`` P-256 PEM in ``directory``, by SPKI sha256."""
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ec

    keys = {}
    root = Path(directory)
    for path in sorted(root.glob("*.pub")):
        if path.is_symlink() or not path.is_file():
            continue
        key = serialization.load_pem_public_key(path.read_bytes())
        if not isinstance(key, ec.EllipticCurvePublicKey) or not isinstance(
            key.curve, ec.SECP256R1
        ):
            raise ValueError(f"{path.name} is not a P-256 launch key")
        keys[spki_id(key)] = key
    if not keys:
        raise ValueError("no claim-token key is baked")
    return keys


def bearer(authorization: str) -> str:
    scheme, _, value = (authorization or "").partition(" ")
    if scheme != "Bearer" or not value or value != value.strip():
        raise TokenInvalid("no bearer token")
    return value


def verify(
    token: str,
    keys: dict,
    *,
    audience: str,
    vm_id: Optional[str] = None,
    claim_key_set_sha256: Optional[str] = None,
) -> dict:
    """Verify ``token`` (not consumed) and return its payload, or raise ``TokenInvalid``."""
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.hazmat.primitives.asymmetric.utils import encode_dss_signature

    if (
        not isinstance(token, str)
        or len(token) > MAX_TOKEN_BYTES
        or not _COMPACT.fullmatch(token)
    ):
        raise TokenInvalid("not a compact JWS")
    header_text, payload_text, signature_text = token.split(".")
    try:
        header = json.loads(_b64url(header_text))
        payload = json.loads(_b64url(payload_text))
    except (UnicodeDecodeError, ValueError):
        raise TokenInvalid("not JSON") from None
    if not isinstance(header, dict) or header.get("alg") != "ES256":
        raise TokenInvalid("not ES256")
    if header.get("typ") != protocol.CLAIM_TOKEN_TYPE or set(header) - {
        "alg",
        "typ",
        "kid",
    }:
        raise TokenInvalid("not a claim token")
    kid = header.get("kid")
    if kid is not None:
        if not isinstance(kid, str) or not _HEX64.fullmatch(kid) or kid not in keys:
            raise TokenInvalid("unknown key")
        candidates = [keys[kid]]
    else:
        candidates = list(keys.values())
    raw = _b64url(signature_text)
    if len(raw) != 64:
        raise TokenInvalid("not a P-256 signature")
    signature = encode_dss_signature(
        int.from_bytes(raw[:32], "big"), int.from_bytes(raw[32:], "big")
    )
    signed = f"{header_text}.{payload_text}".encode("ascii")
    for key in candidates:
        try:
            key.verify(signature, signed, ec.ECDSA(hashes.SHA256()))
            break
        except InvalidSignature:
            continue
    else:
        raise TokenInvalid("bad signature")
    if not isinstance(payload, dict) or set(payload) != PAYLOAD_KEYS:
        raise TokenInvalid("payload keys differ")
    if payload["iss"] != "chutes" or payload["purpose"] != protocol.CLAIM_PURPOSE:
        raise TokenInvalid("not a claim-purpose token")
    iat, exp = payload["iat"], payload["exp"]
    if (
        type(iat) is not int
        or type(exp) is not int
        or not 0 < exp - iat <= MAX_LIFETIME_SECONDS
    ):
        raise TokenInvalid("lifetime out of bounds")
    aud = payload["aud"]
    if type(aud) is int:
        aud = str(aud)
    if not isinstance(aud, str) or aud != audience:
        raise TokenInvalid("another audience")
    if not protocol.canonical_uuid(payload["vm_id"]):
        raise TokenInvalid("vm_id is not a UUID")
    if vm_id is not None and payload["vm_id"] != vm_id:
        raise TokenInvalid("another VM")
    key_set = payload["claim_key_set_sha256"]
    if not isinstance(key_set, str) or not _HEX64.fullmatch(key_set):
        raise TokenInvalid("claim_key_set_sha256 is not a sha256")
    if claim_key_set_sha256 is not None and key_set != claim_key_set_sha256:
        raise TokenInvalid("another key set")
    if not isinstance(payload["jti"], str) or not 1 <= len(payload["jti"]) <= 128:
        raise TokenInvalid("jti")
    return payload
