"""In-guest AMD SEV-SNP attestation report provider (configfs-tsm).

The guest asks the PSP directly over an encrypted channel the host cannot read or forge, so
``configfs-tsm`` is the only backend: it yields a 1184-byte report with the same report_data
binding as TDX. The VCEK chain comes from ``auxblob`` when the hypervisor provides it (Google
Cloud; ``last_cert_chain``); otherwise the verifier fetches it from AMD KDS.
"""

from chutes_guest_services.exceptions import SnpQuoteException
from chutes_guest_services.providers.base import TSM_PROVIDER_SNP, ConfigfsTsmQuoteProvider


class SnpQuoteProvider(ConfigfsTsmQuoteProvider):
    """Async AMD SEV-SNP report provider with cert-hash binding (configfs-tsm only)."""

    EXPECTED_PROVIDER = TSM_PROVIDER_SNP
    TEE_NAME = "SEV-SNP"
    _EXC = SnpQuoteException
