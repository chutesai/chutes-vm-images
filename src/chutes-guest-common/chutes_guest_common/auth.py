"""Shared authentication utilities for the guest services."""

import time
from functools import lru_cache
from typing import Optional

from bittensor_wallet import Keypair
from fastapi import Header, HTTPException, Request, status
from loguru import logger
from chutes_guest_common.config import AuthConfig
from chutes_guest_common.constants import (
    HOTKEY_HEADER,
    NONCE_HEADER,
    NONCE_MAX_AGE_SECONDS,
    SIG_VERSION_HEADER,
    SIG_VERSION_V2,
    SIGNATURE_HEADER,
)
from chutes_guest_common.sig import (
    SingleUseNonceCache,
    build_v2_message,
    nonce_timestamp,
    path_with_query,
)

# Future-clock tolerance (seconds) applied to nonce timestamps, the same for v1 and v2.
_NONCE_FUTURE_LEEWAY_SECONDS = 5
# Single-use nonce registry for v2 requests (in-memory; the guest services are single-process).
_v2_nonce_cache = SingleUseNonceCache(leeway_seconds=_NONCE_FUTURE_LEEWAY_SECONDS)


@lru_cache(maxsize=2)
def get_keypair(ss58: str) -> Keypair:
    """Helper to load keypairs efficiently."""
    return Keypair(ss58_address=ss58)


def _check_nonce_window(nonce: str) -> None:
    """Enforce the freshness window on a v1 (bare int) or v2 (``ts.rand``) nonce. Raises 401."""
    now = int(time.time())
    try:
        nonce_ts = nonce_timestamp(nonce)
    except (ValueError, TypeError):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="go away (missing)"
        )
    if (
        now - nonce_ts >= NONCE_MAX_AGE_SECONDS
        or nonce_ts > now + _NONCE_FUTURE_LEEWAY_SECONDS
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="go away (missing)"
        )


def _consume_v2_nonce(signer: str, nonce: str) -> None:
    """Enforce single-use for a v2 nonce (replay-proof within the acceptance window). Raises 401."""
    expiry = nonce_timestamp(nonce) + NONCE_MAX_AGE_SECONDS
    if not _v2_nonce_cache.consume(f"{signer}:{nonce}", float(expiry)):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Nonce already used (replay); request a fresh signature.",
        )


def authorize(
    allow_miner: bool = False,
    allow_validator: bool = False,
    purpose: Optional[str] = None,
    require_v2: bool = False,
):
    """A FastAPI dependency that verifies the request signature.

    ``allow_miner`` accepts the miner's hotkey (``MINER_SS58``), ``allow_validator`` a hotkey in
    ``ALLOWED_VALIDATORS``; ``purpose`` is the v1 signed string when there is no body. A v2 request
    (``X-Chutes-Sig-Version: 2``) is verified with the method+path-bound message and its nonce is
    consumed; otherwise the v1 message is verified, unless ``require_v2``.
    """

    def _authorize(
        request: Request,
        hotkey: str | None = Header(None, alias=HOTKEY_HEADER),
        nonce: str | None = Header(None, alias=NONCE_HEADER),
        signature: str | None = Header(None, alias=SIGNATURE_HEADER),
        sig_version: str | None = Header(None, alias=SIG_VERSION_HEADER),
    ):
        settings = AuthConfig()

        # Never log the nonce, the signature or the signing string: a v1 signature is a bearer
        # token for its whole window and guest logs are shipped off the guest.
        logger.info(
            f"Authorizing {request.method} {request.url.path}: {hotkey=} {purpose=} "
            f"{sig_version=} body_hash_present={bool(request.state.body_sha256)}"
        )

        allowed_signers = []
        if allow_miner:
            if not settings.miner_ss58:
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail="Server misconfiguration: miner_ss58 not configured",
                )
            allowed_signers.append(settings.miner_ss58)
        if allow_validator:
            if not settings.allowed_validators:
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail="Server misconfiguration: allowed_validators not configured",
                )
            allowed_signers += settings.allowed_validators
        logger.info(f"{allowed_signers=}")
        if (
            any(not v for v in [hotkey, nonce, signature])
            or hotkey not in allowed_signers
        ):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED, detail="go away (missing)"
            )
        if hotkey is None or nonce is None or signature is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED, detail="go away (missing)"
            )

        is_v2 = sig_version == SIG_VERSION_V2
        if require_v2 and not is_v2:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="This endpoint requires a v2 request signature.",
            )
        # A v2 nonce MUST carry the random suffix (`{ts}.{rand}`); a bare-int nonce would let two
        # same-second requests collide in the single-use cache, so reject it outright.
        if is_v2 and "." not in nonce:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="v2 nonce must be '{ts}.{random}'.",
            )
        _check_nonce_window(nonce)

        if is_v2:
            target = path_with_query(request.url.path, request.url.query)
            signature_string = build_v2_message(
                hotkey, request.method, target, nonce, request.state.body_sha256
            )
        else:
            payload_id: str | None = (
                request.state.body_sha256 if request.state.body_sha256 else purpose
            )
            if payload_id is None:
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Missing payload identifier",
                )
            signature_string = ":".join([hotkey, nonce, payload_id])

        if not get_keypair(hotkey).verify(signature_string, bytes.fromhex(signature)):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid signature",
            )
        # Consume the nonce only AFTER the signature verifies, so an unauthenticated caller cannot
        # burn a legitimate signer's nonce.
        if is_v2:
            _consume_v2_nonce(hotkey, nonce)

    return _authorize
