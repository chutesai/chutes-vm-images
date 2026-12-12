"""Versioned request-signature helpers shared by the guest services' signers and verifiers.

v2 binds the HTTP **method + path** into the SR25519 signed message and makes the nonce
**single-use** server-side, so a captured read signature (bound only to a purpose) cannot be
replayed to a same-purpose destructive endpoint. The version is selected by the
``X-Chutes-Sig-Version: 2`` header; absent/"1" is v1.

v2 message forms:
  - 3-part signer:  ``v2:{signer}:{METHOD}:{path_with_query}:{nonce}:{body_sha256_or_empty}``
  - 4-part signer:  ``v2:{miner}:{validator}:{METHOD}:{path_with_query}:{nonce}:{body_sha256_or_empty}``

A signer is named by its hotkey, the SS58 address of its Bittensor sr25519 key; ``{miner}`` and
``{validator}`` are the miner's and the Chutes validator's hotkeys.

The v2 nonce is ``{unix_ts}.{random_hex}``: timestamped for the freshness window and unique per
request for the single-use cache.

v3 (``X-Chutes-Sig-Version: 3``) is the Chutes validator's instance-bound validator->instance
signature: ``v3:{miner}:{validator}:{leaf_spki}:{METHOD}:{target}:{nonce}:{body_sha256_or_empty}``,
where ``leaf_spki`` is the sha256 of the DER SubjectPublicKeyInfo of the instance's container leaf,
``target`` the request-target bytes on the wire and the nonce ``{unix_seconds}.{hex16}``. The builder
below is byte-identical to the validator's; the measured ingress gate verifies these signatures in
the guest.
"""

from __future__ import annotations

import secrets
import threading
import time
from typing import Dict, Optional

from chutes_guest_common.constants import SIG_VERSION_V2, SIG_VERSION_V3, V3_BODY_SHA256_HEADER

__all__ = [
    "SIG_VERSION_V2",
    "SIG_VERSION_V3",
    "V3_BODY_SHA256_HEADER",
    "V3_NONCE_RE",
    "generate_v2_nonce",
    "nonce_timestamp",
    "path_with_query",
    "build_v2_message",
    "build_v2_message_mgmt",
    "build_v3_instance_message",
    "verify_v3_instance_signature",
    "SingleUseNonceCache",
]

# The v3 nonce grammar (the validator's nonces: unix seconds, a dot, 16 lower-case hex).
V3_NONCE_RE = r"^[0-9]{1,12}\.[0-9a-f]{16}$"


def generate_v2_nonce() -> str:
    """A v2 nonce: unix seconds (for the age window) + random suffix (per-request uniqueness)."""
    return f"{int(time.time())}.{secrets.token_hex(8)}"


def nonce_timestamp(nonce: str) -> int:
    """Parse the leading unix-seconds timestamp from a v1 (bare int) or v2 (``ts.rand``) nonce.

    Raises ValueError if the nonce has no integer timestamp prefix.
    """
    return int(nonce.split(".", 1)[0])


def path_with_query(path: str, query: str = "") -> str:
    """Reconstruct the signed request target: path plus ``?query`` when a query string is present."""
    return f"{path}?{query}" if query else path


def build_v2_message(
    signer: str, method: str, target: str, nonce: str, body_sha256: Optional[str]
) -> str:
    """3-part v2 signed message (one signer: the miner or a validator)."""
    return f"v2:{signer}:{method.upper()}:{target}:{nonce}:{body_sha256 or ''}"


def build_v2_message_mgmt(
    miner: str,
    validator: str,
    method: str,
    target: str,
    nonce: str,
    body_sha256: Optional[str],
) -> str:
    """4-part v2 signed message (the miner signing a request addressed to one validator)."""
    return (
        f"v2:{miner}:{validator}:{method.upper()}:{target}:{nonce}:{body_sha256 or ''}"
    )


def build_v3_instance_message(
    miner: str,
    validator: str,
    leaf_spki_sha256: str,
    method: str,
    target: str,
    nonce: str,
    body_sha256: Optional[str],
) -> str:
    """Instance-bound v3 message, byte-identical to the validator's builder.

    ``leaf_spki_sha256`` is the sha256 hex of the DER SubjectPublicKeyInfo of the leaf the
    workload serves (the container leaf), ``target`` the request-target exactly as on the request
    line (raw path plus ``?query``) and ``body_sha256`` the sha256 hex of the exact body bytes, or
    ``""``/``None`` when there is no body. The method is upper-cased.
    """
    return (
        f"v3:{miner}:{validator}:{leaf_spki_sha256}:{method.upper()}:{target}:{nonce}:"
        f"{body_sha256 or ''}"
    )


def verify_v3_instance_signature(
    validator_ss58: str, message: str, signature_hex: str
) -> bool:
    """True when ``signature_hex`` is the validator's sr25519 signature over ``message``.

    Malformed input is False, never an exception. ``bittensor_wallet`` is imported here so
    importing this module loads no sr25519 code; a missing package raises ``ImportError``, which
    callers trigger once before they serve.
    """
    from bittensor_wallet import Keypair

    if not isinstance(message, str) or not isinstance(signature_hex, str):
        return False
    try:
        signature = bytes.fromhex(signature_hex)
        return bool(Keypair(ss58_address=validator_ss58).verify(message, signature))
    except (ValueError, TypeError):
        return False


class SingleUseNonceCache:
    """In-memory single-use nonce registry for the guest services (single-process uvicorn).

    A consumed nonce stays recorded until the freshness window would refuse it anyway, so a captured
    v2 signature cannot be replayed within its window. Not persisted across restarts.
    """

    def __init__(self, leeway_seconds: int = 5) -> None:
        self._used: Dict[str, float] = {}
        self._leeway = leeway_seconds
        self._lock = threading.Lock()

    def _prune(self, now: float) -> None:
        expired = [k for k, exp in self._used.items() if exp + self._leeway < now]
        for k in expired:
            del self._used[k]

    def consume(self, key: str, expiry_ts: float) -> bool:
        """Record ``key`` as used until ``expiry_ts``. Returns False if it was already consumed."""
        now = time.time()
        with self._lock:
            self._prune(now)
            if key in self._used:
                return False
            self._used[key] = expiry_ts
            return True
