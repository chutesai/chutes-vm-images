from loguru import logger

from chutes_nvevidence.exceptions import NonceError


def validate_nonce(nonce: str) -> str:
    """Return ``nonce`` (64 hex characters, 32 bytes) in lowercase; raise ``NonceError`` otherwise."""
    nonce = nonce.strip()
    
    if len(nonce) == 0:
        raise NonceError("Nonce cannot be empty")
    
    if len(nonce) != 64:
        raise NonceError(
            f"Nonce must be exactly 64 hex characters (32 bytes), got {len(nonce)} characters. "
            f"Nonce: {nonce}"
        )
    
    try:
        bytes.fromhex(nonce)
    except ValueError as e:
        raise NonceError(f"Nonce must contain only hexadecimal characters (0-9, a-f). Error: {e}")
    
    normalized_nonce = nonce.lower()
    
    logger.debug(f"Validated nonce: {normalized_nonce} (64 hex chars, 32 bytes)")
    
    return normalized_nonce