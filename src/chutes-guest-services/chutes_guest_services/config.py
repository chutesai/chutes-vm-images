"""
Configuration of the attestation service (pydantic-settings).
"""

from __future__ import annotations

import os
from typing import Optional

from pydantic import Field
from pydantic_settings import SettingsConfigDict
from chutes_guest_common.config import ServerConfig


class AttestationServiceConfig(ServerConfig):

    hostname: Optional[str] = os.getenv("HOSTNAME")

    # CPU-only (no-GPU) TEE server: /attest returns the TDX quote or SEV-SNP report plus a CPU
    # benchmark and omits NVIDIA GPU (nvtrust) evidence. False on GPU servers.
    cpu_only: bool = Field(default=False, alias="CPU_ONLY")

    # None (the only value an image template sets): restrict whenever the service is not on the Unix
    # socket (UDS_PATH unset) and always on a CPU_ONLY image. false is a development override.
    public_routes_only: Optional[bool] = Field(default=None, alias="PUBLIC_ROUTES_ONLY")

    @property
    def restrict_to_public_routes(self) -> bool:
        """True when the guest-local routes must be withheld from this listener."""
        if self.public_routes_only is not None:
            return bool(self.public_routes_only)
        return self.uds_path is None or self.cpu_only

    model_config = SettingsConfigDict(
        env_file_encoding="utf-8", case_sensitive=False, extra="ignore"
    )
