"""Runtime configuration for the chutes-provision service.

All values come from the environment (systemd EnvironmentFile) or runtime metadata; nothing
user-specific is baked into the measured image. The validator public key is measured into the image.
"""

from pathlib import Path
from typing import Optional

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class ProvisionConfig(BaseSettings):
    # True on the GPU guest and BYOVM images: no guest administration.
    workload_only: bool = Field(default=False, alias="PROVISION_WORKLOAD_ONLY")
    # True only on an image with the guest login account (the chutes-provision role bakes it from
    # the image's guest_login). Without it every guest_ops token is refused, so nothing can write a
    # key for that account or add a peer with one.
    guest_login: bool = Field(default=False, alias="PROVISION_GUEST_LOGIN")
    # Resolved at runtime (GCP instance id or hostname) as the agent does; tokens are bound to it.
    server_id: Optional[str] = Field(default=None, alias="CHUTES_SERVER_ID")

    bind_address: str = Field(
        default="0.0.0.0",  # nosec B104 - attested provision is intentionally public.
        alias="PROVISION_BIND_ADDRESS",
    )
    port: int = Field(default=8444, ge=1, le=65535, alias="PROVISION_PORT")

    # The per-boot attestation TLS key bound into the quote's report_data, which the owner pins with
    # chutes-attest; serving with it makes this the attested channel.
    tls_cert_path: str = Field(
        default="/etc/attestation-service/certs/server.crt", alias="TLS_CERT_PATH"
    )
    tls_key_path: str = Field(
        default="/etc/attestation-service/certs/server.key", alias="TLS_KEY_PATH"
    )

    # The validator's launch-config public key (ES256), measured into the image.
    validator_pubkey_path: str = Field(
        default="/etc/chutes-provision/validator.pub", alias="CHUTES_VALIDATOR_PUBKEY"
    )

    ssh_user: str = Field(default="chutes", alias="PROVISION_SSH_USER")

    # On the service's private guest-memory tmpfs, cleared on reboot.
    secrets_dir: str = Field(
        default="/run/chutes-provision/secrets", alias="PROVISION_SECRETS_DIR"
    )

    # Completed-provision sentinel, on the same private tmpfs: the host cannot roll it back and a
    # reboot clears it.
    sentinel_path: str = Field(
        default="/run/chutes-provision/provisioned", alias="PROVISION_SENTINEL"
    )

    # Off: the endpoint seals after the first successful provision.
    allow_reprovision: bool = Field(default=False, alias="PROVISION_ALLOW_REPROVISION")

    # The in-guest WireGuard endpoint (chutes-wireguard.service): its public key is published only
    # over this attested channel and the owner's peer is added here.
    wg_enabled: bool = Field(default=True, alias="PROVISION_WG_ENABLED")
    wg_iface: str = Field(default="wg0", alias="WG_IFACE")
    wg_listen_port: int = Field(default=51820, alias="WG_LISTEN_PORT")
    wg_overlay_server_ip: str = Field(default="10.66.0.1", alias="WG_OVERLAY_SERVER_IP")
    wg_overlay_cidr: str = Field(default="10.66.0.0/24", alias="WG_OVERLAY_CIDR")
    wg_pubkey_path: str = Field(default="/run/chutes-wg/public", alias="WG_PUBKEY_PATH")
    # Peer map shared with chutes-agent (chutes_guest_common.wg_peer_state), on tmpfs; reset
    # whenever chutes-wireguard-up.sh (re)creates the interface.
    wg_peer_state_path: str = Field(
        default="/run/chutes-wg/peers.json", alias="WG_PEER_STATE_PATH"
    )
    # Consumed token jtis for this boot (token.ConsumedJtiRegistry); defaults to consumed-jtis.json
    # beside WG_PEER_STATE_PATH.
    consumed_jti_path: Optional[str] = Field(
        default=None, alias="PROVISION_CONSUMED_JTI_PATH"
    )
    # Expired peers idle this long are reclaimed: every `chutes connect` mints a fresh client key,
    # so a long placement would otherwise exhaust the pool.
    wg_peer_idle_reclaim_seconds: int = Field(
        default=600, ge=1, alias="WG_PEER_IDLE_RECLAIM_SECONDS"
    )
    # Interval of the periodic reclaim of expired peers (besides the lazy one at each /wg/peer).
    wg_peer_reclaim_interval_seconds: int = Field(
        default=60, ge=1, alias="WG_PEER_RECLAIM_INTERVAL_SECONDS"
    )
    # SSH-only gateway peers (capability gateway-peer/v1); needs the ingress table's ssh_only_peers
    # set (chutes-ingress-policy role). The BYOVM guest service turns it off.
    gateway_peer_enabled: bool = Field(default=True, alias="PROVISION_GATEWAY_PEER")
    # <root>/<config_id>/owner-secrets/<name>, written by the workload in its bridge dir.
    owner_secrets_root: str = Field(
        default="/run/chutes-jobssh", alias="PROVISION_OWNER_SECRETS_ROOT"
    )
    # Per-placement owner store <root>/<config_id>/authorized_keys, created by chutes-agent and
    # mounted read-only into the container. Must equal the agent's CHUTES_OWNER_STORE_ROOT.
    owner_store_root: str = Field(
        default="/run/chutes-owner", alias="PROVISION_OWNER_STORE_ROOT"
    )
    # Root-only tmpfs through which POST /image-key hands an image key to chutes-agent. Must equal
    # the agent's CHUTES_IMAGE_KEY_ROOT; not host-injectable.
    image_key_root: str = Field(
        default="/run/chutes-image-keys", alias="PROVISION_IMAGE_KEY_ROOT"
    )
    # Root-only tmpfs through which POST /volume-key hands a volume key to chutes-agent. Must equal
    # the agent's CHUTES_VOLUME_KEY_ROOT; not host-injectable.
    volume_key_root: str = Field(
        default="/run/chutes-volume-keys", alias="PROVISION_VOLUME_KEY_ROOT"
    )

    model_config = SettingsConfigDict(
        env_file_encoding="utf-8", case_sensitive=False, extra="ignore"
    )

    @model_validator(mode="after")
    def _default_consumed_jti_path(self) -> "ProvisionConfig":
        if not self.consumed_jti_path:
            self.consumed_jti_path = str(
                Path(self.wg_peer_state_path).parent / "consumed-jtis.json"
            )
        return self
