"""In-guest Intel TDX quote provider (configfs-tsm).

The kernel's TDX guest driver hands the report to the host's quoting service through the
hypervisor, so ``configfs-tsm`` is the only backend and the guest opens no socket for it.
"""

from loguru import logger

from chutes_guest_services.exceptions import TdxQuoteException
from chutes_guest_services.providers.base import (
    SERVER_CERT,
    TSM_PROVIDER_TDX,
    ConfigfsTsmQuoteProvider,
)


class TdxQuoteProvider(ConfigfsTsmQuoteProvider):
    """Async TDX quote provider with cert-hash binding (configfs-tsm only)."""

    EXPECTED_PROVIDER = TSM_PROVIDER_TDX
    TEE_NAME = "TDX"
    _EXC = TdxQuoteException

    async def get_quote(
        self, nonce: str, cert_path: str = SERVER_CERT, *, tag: bytes | None = None
    ) -> bytes:
        """Generate a TDX quote; every failure is a ``TdxQuoteException``."""
        try:
            return await super().get_quote(nonce, cert_path, tag=tag)
        except TdxQuoteException:
            raise
        except Exception as e:
            logger.error(f"Unexpected error generating TDX quote: {e}")
            raise TdxQuoteException(f"Unexpected error generating TDX quote: {e}")
