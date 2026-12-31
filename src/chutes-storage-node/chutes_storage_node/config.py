"""Runtime configuration for the ChuteFS storage-node service.

Settings come from the measured ``/etc/chutes-storage/storage.env`` and
``/etc/chutes-agent/agent.env``, and from ``/etc/chutes-agent/runtime.env``, which the guest writes
from the host's config volume. Per-guest values stay out of the image, so every storage guest of
one image has the same measurement.
"""

from __future__ import annotations

import os
import re
from typing import Optional

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class StorageNodeConfig(BaseSettings):
    # --- validator / identity ---
    api_url: Optional[str] = Field(default=None, alias="CHUTES_API_URL")
    netuid: int = Field(default=64, alias="NETUID")
    # This storage guest's registered server id and its bare-metal host. LUKS capabilities are bound
    # to this stable identity; a display/VM name is never accepted as a path fallback.
    server_id: str = Field(alias="CHUTES_SERVER_ID")
    host_id: Optional[str] = Field(default=None, alias="CHUTES_HOST_ID")
    running_image_sha256: Optional[str] = Field(
        default=None, alias="CHUTES_RUNNING_IMAGE_SHA256"
    )
    running_image_version: Optional[str] = Field(
        default=None, alias="CHUTES_RUNNING_IMAGE_VERSION"
    )
    running_release_id: Optional[str] = Field(
        default=None, alias="CHUTES_RUNNING_RELEASE_ID"
    )
    process_incarnation: Optional[str] = Field(
        default=None, alias="CHUTES_PROCESS_INCARNATION"
    )
    # --- validator TLS pinning (measured CA -> pinned; else system trust). Verification is always
    # on: there is no switch that turns it off. ---
    ca_path: Optional[str] = Field(default=None, alias="CHUTES_API_CA")
    send_client_cert_header: bool = Field(
        default=False, alias="CHUTES_SEND_CLIENT_CERT_HEADER"
    )

    # --- the attestation-bound serving cert/key (the storage guest's mTLS identity) ---
    cert_path: str = Field(
        default="/etc/attestation-service/certs/server.crt", alias="TLS_CERT_PATH"
    )
    key_path: str = Field(
        default="/etc/attestation-service/certs/server.key", alias="TLS_KEY_PATH"
    )

    # --- on-disk store (the persistent LUKS data volume opened by volume_setup) ---
    data_dir: str = Field(default="/var/lib/chutefs", alias="CHUTEFS_DATA_DIR")
    # In-run re-attestations of the same lease (after a first format, whose integrity tag
    # wipe can outlive the confirm capability, and on a 401/403 at confirm). Measured-only.
    luks_confirm_refresh_attempts: int = Field(
        default=5, ge=1, le=20, alias="CHUTEFS_LUKS_CONFIRM_REFRESH_ATTEMPTS"
    )
    # While mounted, advance the validator-held generation floor this often (the
    # first tick one interval after start). Bounded so no value disables it. Measured-only.
    generation_checkpoint_seconds: int = Field(
        default=3600, ge=300, le=86400, alias="CHUTEFS_GENERATION_CHECKPOINT_SECONDS"
    )

    # --- service ---
    listen_host: str = Field(
        default="0.0.0.0",  # nosec B104 - peer service intentionally listens publicly
        alias="CHUTEFS_LISTEN_HOST",
    )
    listen_port: int = Field(default=8445, alias="CHUTEFS_LISTEN_PORT")
    # How often to re-announce holdings + free disk to the tracker (heartbeat).
    announce_interval_seconds: int = Field(
        default=60, alias="CHUTEFS_ANNOUNCE_INTERVAL"
    )
    # How often to poll the validator for re-replication repair tasks and push held objects to
    # newly-assigned peers. 0 disables the repair executor on this node.
    repair_interval_seconds: int = Field(default=300, alias="CHUTEFS_REPAIR_INTERVAL")
    # Max object size accepted in a single put (streamed; the validator enforces volume quota).
    max_object_bytes: int = Field(
        default=64 * 1024**3,
        ge=80,  # an empty CFS6 container (magic, attempt salt, terminal frame)
        le=9_223_372_036_854_775_807,
        alias="CHUTEFS_MAX_OBJECT_BYTES",
    )
    # Node-side disk guard: refuse object puts / model-ensures (507) when free disk drops below this;
    # capability authorization does not replace local protection from oversized declarations.
    min_free_disk_gb: int = Field(default=10, alias="CHUTEFS_MIN_FREE_DISK_GB")
    # Concurrent capability-authorized model downloads; identical repo@revision requests coalesce.
    max_concurrent_ensures: int = Field(
        default=2, alias="CHUTEFS_MAX_CONCURRENT_ENSURES"
    )
    # Re-fetch a per-volume key after this many seconds (0: cache for the process lifetime).
    key_cache_ttl_seconds: int = Field(default=3600, alias="CHUTEFS_KEY_CACHE_TTL")
    custody_client_enabled: bool = Field(default=False, alias="CHUTEFS_CUSTODY_CLIENT_ENABLED")
    custody_key_cache_ttl_seconds: int = Field(default=300, ge=1, le=300, alias="CHUTEFS_CUSTODY_KEY_CACHE_TTL")
    key_cache_max_entries: int = Field(
        default=256, ge=1, alias="CHUTEFS_KEY_CACHE_MAX_ENTRIES"
    )
    # Public model bytes are a separately bounded, evictable cache. Object ciphertext is never
    # evicted for this budget; min_free_disk_gb remains reserved object headroom.
    model_cache_max_bytes: int = Field(
        default=100 * 1024**3, ge=0, alias="CHUTEFS_MODEL_CACHE_MAX_BYTES"
    )
    # The model cache's share of the data volume. Set: the cap is this percent of the volume's total
    # size instead of the byte cap above, so one image serves hosts of any disk size, and models give
    # way to objects when less than a tenth of the volume is free. Measured-only.
    model_cache_max_percent: Optional[int] = Field(
        default=None, ge=1, le=100, alias="CHUTEFS_MODEL_CACHE_MAX_PERCENT"
    )
    # Chutes-private model reads. Off: GET /storage/model/file is public. On: it serves
    # only a request carrying a read grant this node issued at a capability-consumed ensure of the
    # same repo@revision (X-ChuteFS-Model-Grant), or a storage peer's request signed with its
    # validator-vouched attested key (the peer-first fetch). Measured-only.
    model_read_grants: bool = Field(default=False, alias="CHUTEFS_MODEL_READ_GRANTS")
    model_read_grant_ttl_seconds: int = Field(
        default=1800, ge=60, le=7200, alias="CHUTEFS_MODEL_READ_GRANT_TTL_SECONDS"
    )
    # A model image's grant is issued when the image is opened and used until the end of the load:
    # on a miss the image is uploaded after the whole model was downloaded, built and checked, and a
    # refused image is dropped after a full read. Longer than the longest load. Measured-only.
    model_image_grant_ttl_seconds: int = Field(
        default=4 * 3600, ge=60, le=8 * 3600, alias="CHUTEFS_MODEL_IMAGE_GRANT_TTL_SECONDS"
    )
    inventory_page_size: int = Field(
        default=250, ge=1, le=250, alias="CHUTEFS_INVENTORY_PAGE_SIZE"
    )
    stale_staging_seconds: int = Field(
        default=24 * 3600, ge=0, alias="CHUTEFS_STALE_STAGING_SECONDS"
    )

    @property
    def models_dir(self) -> str:
        return os.path.join(self.data_dir, "models")

    @property
    def objects_dir(self) -> str:
        return os.path.join(self.data_dir, "objects")

    def api_base(self) -> str:
        from pathlib import Path
        from urllib.parse import urlsplit
        value = Path("/etc/chutes-agent/managed-control-url").read_text("ascii").strip()
        parsed = urlsplit(value)
        if (parsed.scheme != "https" or not parsed.hostname or parsed.username
                or parsed.password or parsed.path or parsed.query or parsed.fragment):
            raise RuntimeError("ChuteFS requires the measured HTTPS managed-control origin")
        return value

    @model_validator(mode="after")
    def _validate_pinned_ca(self) -> "StorageNodeConfig":
        self.server_id = self.server_id.strip()
        if not self.server_id:
            raise ValueError(
                "CHUTES_SERVER_ID must identify the registered storage server."
            )
        from chutes_guest_common.config_volume import SERVER_ID

        # Host-supplied (the config volume): one server-id path segment before it names a request.
        if not SERVER_ID.fullmatch(self.server_id):
            raise ValueError("CHUTES_SERVER_ID is not a server id.")
        if self.running_image_sha256 is not None:
            self.running_image_sha256 = self.running_image_sha256.lower()
            if not re.fullmatch(r"[0-9a-f]{64}", self.running_image_sha256):
                raise ValueError("CHUTES_RUNNING_IMAGE_SHA256 must be 64 lowercase hex")
        for field_name in (
            "running_image_version",
            "running_release_id",
            "process_incarnation",
        ):
            value = getattr(self, field_name)
            if value is not None:
                value = value.strip()
                if (
                    not value
                    or len(value) > 256
                    or any(ch in "\r\n\x00" for ch in value)
                ):
                    raise ValueError(f"{field_name} is invalid")
                setattr(self, field_name, value)
        if self.ca_path and not os.path.isfile(self.ca_path):
            raise ValueError(
                f"CHUTES_API_CA points to {self.ca_path}, but no such file exists. The measured "
                "validator CA must be present to pin the validator identity; refusing to start."
            )
        return self

    model_config = SettingsConfigDict(
        env_file_encoding="utf-8", case_sensitive=False, extra="ignore"
    )
