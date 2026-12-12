import asyncio
import os
import tempfile

from loguru import logger

from chutes_guest_services.exceptions import TdxQuoteException
from chutes_guest_services.providers.base import (
    CONFIGFS_TSM_REPORT_DIR,
    SERVER_CERT,
    TSM_PROVIDER_TDX,
    ConfigfsTsmQuoteProvider,
)

# Intel vsock-QGS helper binary (host port 4050). Fallback for bare-metal GPU TDX hosts that do
# not expose the configfs-tsm interface.
QUOTE_GENERATOR_BINARY = "/usr/bin/tdx-quote-generator"


class TdxQuoteProvider(ConfigfsTsmQuoteProvider):
    """Async TDX quote provider with cert-hash binding: the in-kernel ``configfs-tsm`` interface,
    or the Intel vsock-QGS ``tdx-quote-generator`` binary on hosts without it.
    """

    EXPECTED_PROVIDER = TSM_PROVIDER_TDX
    TEE_NAME = "TDX"
    _EXC = TdxQuoteException

    async def get_quote(
        self, nonce: str, cert_path: str = SERVER_CERT, *, tag: bytes | None = None
    ) -> bytes:
        """Generate a TDX quote: prefer configfs-tsm, fall back to the vsock-QGS binary."""
        try:
            report_data = self._build_report_data(nonce, cert_path, tag=tag)

            if self._configfs_tsm_available():
                logger.debug("Generating TDX quote via configfs-tsm backend")
                return await asyncio.to_thread(
                    self._generate_quote_configfs, report_data
                )

            if os.path.exists(QUOTE_GENERATOR_BINARY):
                logger.debug("Generating TDX quote via tdx-quote-generator (vsock-QGS)")
                return await self._generate_quote_qgs(report_data)

            raise TdxQuoteException(
                "No TDX quote backend available: neither the configfs-tsm interface "
                f"({CONFIGFS_TSM_REPORT_DIR}) nor the quote generator binary "
                f"({QUOTE_GENERATOR_BINARY}) is present."
            )
        except TdxQuoteException:
            raise
        except Exception as e:
            logger.error(f"Unexpected error generating TDX quote: {e}")
            raise TdxQuoteException(f"Unexpected error generating TDX quote: {e}")

    async def _generate_quote_qgs(self, report_data: str) -> bytes:
        """Generate a quote via the Intel vsock-QGS ``tdx-quote-generator`` binary."""
        with tempfile.NamedTemporaryFile(mode="rb", suffix=".bin") as fp:
            result = await asyncio.create_subprocess_exec(
                *[
                    QUOTE_GENERATOR_BINARY,
                    "--report-data",
                    report_data,
                    "--hex",
                    "--output",
                    fp.name,
                ],
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )

            await result.wait()

            if result.returncode == 0:
                if result.stdout is None:
                    raise TdxQuoteException("No stdout from quote command")
                result_output = await result.stdout.read()
                logger.info(
                    f"Successfully generated quote with nonce and cert hash.\n{result_output.decode()}"
                )
                fp.seek(0)
                return fp.read()
            else:
                if result.stderr is None:
                    raise TdxQuoteException("No stderr from quote command")
                result_output = await result.stderr.read()
                logger.error(f"Failed to generate quote: {result_output.decode()}")
                raise TdxQuoteException("Failed to generate quote.")
