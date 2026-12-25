"""Runtime configuration for the chutes-agent.

Runtime placement data comes from bounded configuration or provider metadata.
Control origins, validator CA and launch public keys come from the measured
image. Model A is enrolled from Chutes platform inventory; neither guest configuration
nor a miner's seed (its Bittensor hotkey) grants runtime authority.
"""

import base64
import hashlib
import json
import os
import re
from typing import Any, Optional

from chutes_agent.gpu_claims import parse_exact_gpu_claims
from chutes_agent.gpu_workload_claims import (
    OWNER_WORKLOAD_CLAIMS_SCHEMA,
    WORKLOAD_CLAIMS_SCHEMAS,
    parse_exact_workload_gpu_claims,
)
from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Measured copies of the validator launch-config public key, in resolution order; none is
# host-injectable.
LAUNCH_PUBLIC_KEY_DEFAULT_PATHS = (
    "/etc/chutes-gpu/validator-launch.pub",
    "/etc/chutes-provision/validator.pub",
    "/etc/chutes-agent/validator-launch.pub",
)


class AgentConfig(BaseSettings):
    private_mounts_enabled: bool = Field(default=False, alias="CHUTES_PRIVATE_MOUNTS_ENABLED")
    # True only on sandbox-class images; off on every image this repository builds.
    sandbox_node: bool = Field(default=False, alias="CHUTES_SANDBOX_NODE")

    custody_recipient_enabled: bool = Field(default=False, alias="CHUTES_CUSTODY_RECIPIENT_ENABLED")
    instance_voucher: Optional[str] = Field(default=None, alias="CHUTES_INSTANCE_VOUCHER")
    enrollment_generation: Optional[int] = Field(default=None, alias="CHUTES_INSTANCE_ENROLLMENT_GENERATION")
    model_a_enrolled: bool = False

    def resolved_managed_control_url(self) -> str:
        from pathlib import Path
        from urllib.parse import urlsplit
        value = Path("/etc/chutes-agent/managed-control-url").read_text("ascii").strip()
        parts = urlsplit(value)
        if parts.scheme != "https" or not parts.hostname or parts.username or parts.password or parts.path not in ("", "/") or parts.query or parts.fragment:
            raise RuntimeError("Measured managed control URL must be an HTTPS origin")
        return value.rstrip("/")
    # Runtime API origin; every managed process sets it from the measured image before any request.
    api_url: Optional[str] = Field(default=None, alias="CHUTES_API_URL")
    api_url_metadata_key: str = Field(
        default="chutes-api-url", alias="CHUTES_API_URL_METADATA_KEY"
    )

    # Control-channel origin; set from measured_validator_socket_url, never from host input.
    socket_url: Optional[str] = Field(default=None, alias="CHUTES_SOCKET_URL")
    socket_url_metadata_key: str = Field(
        default="chutes-socket-url", alias="CHUTES_SOCKET_URL_METADATA_KEY"
    )

    # Stable server identifier. When unset it is resolved at runtime from the GCP instance id
    # (gcp-<id>) or the hostname.
    server_id: Optional[str] = Field(default=None, alias="CHUTES_SERVER_ID")
    server_name: Optional[str] = Field(default=None, alias="CHUTES_SERVER_NAME")

    # True on the storage guest: it registers with storage_role and its disk size, and writes the
    # returned luks_quote_nonce for chutes-storage-data-setup.
    storage_role: bool = Field(default=False, alias="CHUTES_STORAGE_ROLE")
    # The persistent ChuteFS data disk (attached by the host with the `chutes-cache` serial).
    # Its raw size is reported as disk_total_gb at registration (read without mounting).
    storage_data_device: str = Field(
        default="/dev/disk/by-id/virtio-chutes-cache", alias="CHUTEFS_DATA_DEVICE"
    )
    # Where chutes-storage-data-setup expects the released luks_quote_nonce (tmpfs).
    luks_quote_nonce_file: str = Field(
        default="/run/chutes/luks-quote-nonce", alias="CHUTES_LUKS_QUOTE_NONCE_FILE"
    )
    # How often the storage agent re-mints a consumed single-use LUKS nonce, so a data-setup retry
    # need not wait for the next re-attestation.
    storage_nonce_watch_seconds: int = Field(
        default=30, alias="CHUTES_STORAGE_NONCE_WATCH_SECONDS"
    )
    # Model B: the one-use launch reservation the validator created.
    launch_reservation: Optional[str] = Field(
        default=None, alias="CHUTES_LAUNCH_RESERVATION"
    )
    reservation_id: Optional[str] = Field(default=None, alias="CHUTES_RESERVATION_ID")
    reservation_sha256: Optional[str] = Field(
        default=None, alias="CHUTES_RESERVATION_SHA256"
    )
    release_target_sha256: Optional[str] = Field(
        default=None, alias="CHUTES_RELEASE_TARGET_SHA256"
    )
    launch_nonce: Optional[str] = Field(default=None, alias="CHUTES_LAUNCH_NONCE")
    boot_generation: Optional[int] = Field(default=None, alias="CHUTES_BOOT_GENERATION")
    launch_profile_id: Optional[str] = Field(
        default=None, alias="CHUTES_LAUNCH_PROFILE_ID"
    )
    compute_type: str = Field(default="cpu", alias="CHUTES_COMPUTE_TYPE")
    management_mode: Optional[str] = Field(default=None, alias="CHUTES_MANAGEMENT_MODE")
    process_incarnation: Optional[str] = Field(
        default=None, alias="CHUTES_PROCESS_INCARNATION"
    )
    running_image_sha256: Optional[str] = Field(
        default=None, alias="CHUTES_RUNNING_IMAGE_SHA256"
    )
    running_image_version: Optional[str] = Field(
        default=None, alias="CHUTES_RUNNING_IMAGE_VERSION"
    )
    running_release_id: Optional[str] = Field(
        default=None, alias="CHUTES_RUNNING_RELEASE_ID"
    )
    gpu_allocation_group_id: Optional[str] = Field(
        default=None, alias="CHUTES_GPU_ALLOCATION_GROUP_ID"
    )
    gpu_allocation_group_generation: Optional[int] = Field(
        default=None, alias="CHUTES_GPU_ALLOCATION_GROUP_GENERATION"
    )
    gpu_reservation_generation: Optional[int] = Field(
        default=None, alias="CHUTES_GPU_RESERVATION_GENERATION"
    )
    assigned_gpu_bdfs_raw: Optional[str] = Field(
        default=None, alias="CHUTES_ASSIGNED_GPU_BDFS"
    )
    assigned_gpu_uuids_raw: Optional[str] = Field(
        default=None, alias="CHUTES_ASSIGNED_GPU_UUIDS"
    )
    assigned_gpu_identifiers_raw: Optional[str] = Field(
        default=None, alias="CHUTES_ASSIGNED_GPU_IDENTIFIERS"
    )
    assigned_gpu_attestation_certificate_sha256s_raw: Optional[str] = Field(
        default=None,
        alias="CHUTES_ASSIGNED_GPU_ATTESTATION_CERTIFICATE_SHA256S",
    )
    gpu_topology_fingerprint: Optional[str] = Field(
        default=None, alias="CHUTES_GPU_TOPOLOGY_FINGERPRINT"
    )
    gpu_profile_id: Optional[str] = Field(default=None, alias="CHUTES_GPU_PROFILE_ID")
    gpu_profile_contract_sha256: Optional[str] = Field(
        default=None, alias="CHUTES_GPU_PROFILE_CONTRACT_SHA256"
    )
    gpu_release_id: Optional[str] = Field(default=None, alias="CHUTES_GPU_RELEASE_ID")
    gpu_qemu_sha256: Optional[str] = Field(default=None, alias="CHUTES_GPU_QEMU_SHA256")
    gpu_tdvf_sha256: Optional[str] = Field(default=None, alias="CHUTES_GPU_TDVF_SHA256")
    gpu_kernel_sha256: Optional[str] = Field(
        default=None, alias="CHUTES_GPU_KERNEL_SHA256"
    )
    gpu_initrd_sha256: Optional[str] = Field(
        default=None, alias="CHUTES_GPU_INITRD_SHA256"
    )
    gpu_mode_cmdline_sha256: Optional[str] = Field(
        default=None, alias="CHUTES_GPU_MODE_CMDLINE_SHA256"
    )
    gpu_reservation_claims_b64: Optional[str] = Field(
        default=None, alias="CHUTES_GPU_RESERVATION_CLAIMS_B64"
    )
    # Lease lineage: set only from the boot gate's verified.env (not on the config-volume allowlist).
    gpu_lease_id: Optional[str] = Field(default=None, alias="CHUTES_GPU_LEASE_ID")
    gpu_lease_generation: Optional[int] = Field(
        default=None, alias="CHUTES_GPU_LEASE_GENERATION"
    )
    gpu_isolation_unit_ids_raw: Optional[str] = Field(
        default=None, alias="CHUTES_GPU_ISOLATION_UNIT_IDS"
    )
    gpu_shape_id: Optional[str] = Field(default=None, alias="CHUTES_GPU_SHAPE_ID")
    gpu_host_id: Optional[str] = Field(default=None, alias="CHUTES_GPU_HOST_ID")
    gpu_host_key_generation: Optional[int] = Field(
        default=None, alias="CHUTES_GPU_HOST_KEY_GENERATION"
    )
    gpu_workload_owner: Optional[str] = Field(
        default=None, alias="CHUTES_GPU_WORKLOAD_OWNER"
    )
    gpu_qemu_package_version: Optional[str] = Field(
        default=None, alias="CHUTES_GPU_QEMU_PACKAGE_VERSION"
    )
    gpu_machine_type: Optional[str] = Field(
        default=None, alias="CHUTES_GPU_MACHINE_TYPE"
    )
    gpu_kernel_measurement_mode: Optional[str] = Field(
        default=None, alias="CHUTES_GPU_KERNEL_MEASUREMENT_MODE"
    )
    gpu_image_sha256: Optional[str] = Field(
        default=None, alias="CHUTES_GPU_IMAGE_SHA256"
    )
    gpu_image_version: Optional[str] = Field(
        default=None, alias="CHUTES_GPU_IMAGE_VERSION"
    )
    gpu_chute_id: Optional[str] = Field(default=None, alias="CHUTES_GPU_CHUTE_ID")
    gpu_job_id: Optional[str] = Field(default=None, alias="CHUTES_GPU_JOB_ID")
    gpu_container_repository: Optional[str] = Field(
        default=None, alias="CHUTES_GPU_CONTAINER_REPOSITORY"
    )
    gpu_container_manifest_digest: Optional[str] = Field(
        default=None, alias="CHUTES_GPU_CONTAINER_MANIFEST_DIGEST"
    )
    gpu_descriptor_closure_sha256: Optional[str] = Field(
        default=None, alias="CHUTES_GPU_DESCRIPTOR_CLOSURE_SHA256"
    )
    gpu_miner_hourly_cost: Optional[float] = Field(
        default=None, alias="CHUTES_MINER_HOURLY_COST"
    )
    gpu_allowed_manifests_b64: Optional[str] = Field(
        default=None, alias="CHUTES_GPU_ALLOWED_MANIFESTS_B64"
    )
    gpu_allowed_blobs_b64: Optional[str] = Field(
        default=None, alias="CHUTES_GPU_ALLOWED_BLOBS_B64"
    )
    gpu_allowed_manifest_tags_b64: Optional[str] = Field(
        default=None, alias="CHUTES_GPU_ALLOWED_MANIFEST_TAGS_B64"
    )
    gpu_manifest_tag_digests_b64: Optional[str] = Field(
        default=None, alias="CHUTES_GPU_MANIFEST_TAG_DIGESTS_B64"
    )
    gpu_verified_state_path: str = Field(
        default="/run/chutes-gpu/verified-claims.json",
        alias="CHUTES_GPU_VERIFIED_STATE",
    )
    gpu_device_readiness_path: str = Field(
        default="/run/chutes-gpu/device-readiness.json",
        alias="CHUTES_GPU_DEVICE_READINESS",
    )
    gpu_workload_binding_path: str = Field(
        default="/run/chutes-gpu/workload-binding.json",
        alias="CHUTES_GPU_WORKLOAD_BINDING",
    )
    netuid: int = Field(default=64, alias="NETUID")
    validator_ss58: Optional[str] = Field(default=None, alias="CHUTES_VALIDATOR_SS58")
    validator_registry: Optional[str] = Field(
        default=None,
        alias="CHUTES_VALIDATOR_REGISTRY",
    )
    measured_validator_api_url: Optional[str] = Field(
        default=None,
        alias="CHUTES_MEASURED_VALIDATOR_API_URL",
    )
    measured_validator_socket_url: Optional[str] = Field(
        default=None,
        alias="CHUTES_MEASURED_VALIDATOR_SOCKET_URL",
    )
    gpu_registration_state_path: str = Field(
        default="/run/chutes-gpu/registration.json",
        alias="CHUTES_GPU_REGISTRATION_STATE",
    )
    # Boot-volatile retry state: the exact nonce and signed request survive response loss.
    gpu_registration_attempt_path: str = Field(
        default="/run/chutes-gpu/registration-attempt.json",
        alias="CHUTES_GPU_REGISTRATION_ATTEMPT_STATE",
    )
    gpu_runtime_session_env_path: str = Field(
        default="/run/chutes-gpu/credentials/runtime-session.env",
        alias="CHUTES_GPU_RUNTIME_SESSION_ENV",
    )
    gpu_runtime_session_json_path: str = Field(
        default="/run/chutes-gpu/credentials/runtime-session.json",
        alias="CHUTES_GPU_RUNTIME_SESSION_JSON",
    )
    gpu_registry_tls_dir: str = Field(
        default="/run/chutes-gpu/registry-tls",
        alias="CHUTES_GPU_REGISTRY_TLS_DIR",
    )
    gpu_legacy_vm_name: Optional[str] = Field(
        default=None,
        alias="CHUTES_GPU_LEGACY_VM_NAME",
    )
    gpu_legacy_migration_id: Optional[str] = Field(
        default=None,
        alias="CHUTES_GPU_LEGACY_MIGRATION_ID",
    )

    # A miner seed; the agent refuses to start when one is present.
    miner_seed: Optional[str] = Field(default=None, alias="CHUTES_MINER_SEED")
    seed_metadata_key: str = Field(
        default="chutes-miner-seed", alias="CHUTES_SEED_METADATA_KEY"
    )
    seed_file: str = Field(default="/etc/chutes/miner-seed", alias="CHUTES_SEED_FILE")

    # The attested TLS identity: its public key is bound into the quote's REPORT_DATA.
    cert_path: str = Field(
        default="/etc/attestation-service/certs/server.crt", alias="TLS_CERT_PATH"
    )
    key_path: str = Field(
        default="/etc/attestation-service/certs/server.key", alias="TLS_KEY_PATH"
    )
    # Measured validator CA: every validator connection is pinned to it and the host config volume
    # cannot override it. Unset only for a plaintext dev validator.
    ca_path: Optional[str] = Field(default=None, alias="CHUTES_API_CA")

    # Send the client certificate as X-Client-Cert, for a validator without an mTLS-terminating
    # ingress. Measured-only.
    send_client_cert_header: bool = Field(
        default=False, alias="CHUTES_SEND_CLIENT_CERT_HEADER"
    )

    # Workload credentials: the per-boot delegation records (and, during `podman run`, the 0600 key
    # env-file), and the measured launch public key every launch token is verified against.
    workload_delegation_dir: str = Field(
        default="/run/chutes-agent/delegations",
        alias="CHUTES_WORKLOAD_DELEGATION_DIR",
    )
    launch_public_key_path: Optional[str] = Field(
        default=None, alias="CHUTES_LAUNCH_PUBLIC_KEY_PATH"
    )

    def resolved_launch_public_key_path(self) -> Optional[str]:
        """The measured launch public key path, or None when no baked copy exists."""

        if self.launch_public_key_path:
            return self.launch_public_key_path
        for candidate in LAUNCH_PUBLIC_KEY_DEFAULT_PATHS:
            if os.path.isfile(candidate):
                return candidate
        return None

    # Runtime re-attestation interval; with the grace below it bounds the watchdog. Measured-only.
    reattest_interval_seconds: int = Field(
        default=600, alias="CHUTES_REATTEST_INTERVAL"
    )
    # GPU registrar: how long a no-verdict re-attestation (transport error, 502/503/504) is retried;
    # must stay below the validator's maximum attestation age. Measured-only.
    gpu_runtime_outage_grace_seconds: int = Field(
        default=900,
        ge=0,
        le=3600,
        alias="CHUTES_GPU_RUNTIME_OUTAGE_GRACE_SECONDS",
    )
    # GPU registrar: interval of the network-free local guard (GPU inventory and CC posture).
    # Measured-only.
    gpu_local_guard_interval_seconds: int = Field(
        default=60,
        ge=10,
        le=300,
        alias="CHUTES_GPU_LOCAL_GUARD_INTERVAL_SECONDS",
    )
    # CPU agent's no-verdict grace. interval + grace + watchdog tick + retirement bound + attempt cap
    # must stay <= 1800 s, below the validator's 2400 s default maximum age. Measured-only.
    cpu_runtime_outage_grace_seconds: int = Field(
        default=900,
        ge=0,
        le=3600,
        alias="CHUTES_CPU_RUNTIME_OUTAGE_GRACE_SECONDS",
    )
    register_retry_seconds: int = Field(
        default=30, alias="CHUTES_REGISTER_RETRY_SECONDS"
    )

    # Chute runner. The cosign public key is baked into the measured image; the registry arrives
    # with each deploy command.
    registry: Optional[str] = Field(default=None, alias="CHUTES_REGISTRY")
    registry_user: Optional[str] = Field(default=None, alias="CHUTES_REGISTRY_USER")
    registry_token: Optional[str] = Field(default=None, alias="CHUTES_REGISTRY_TOKEN")
    cosign_pubkey_path: Optional[str] = Field(
        default="/etc/chutes-agent/cosign.pub", alias="CHUTES_COSIGN_PUBKEY"
    )
    external_host: Optional[str] = Field(default=None, alias="CHUTES_EXTERNAL_HOST")
    # Per-workload /cache root on the encrypted scratch; a deploy is refused unless the scratch is
    # mounted and contains it. Measured-only.
    chute_scratch_mount_path: str = Field(
        default="/var/lib/containers", alias="CHUTES_CHUTE_SCRATCH_MOUNT"
    )
    chute_cache_root: str = Field(
        default="/var/lib/containers/chutes-cache", alias="CHUTES_CHUTE_CACHE_ROOT"
    )
    # Private images: the key wait and the root-only tmpfs the owner's key arrives through (must
    # equal chutes-provision's PROVISION_IMAGE_KEY_ROOT). Measured-only.
    image_key_wait_seconds: int = Field(
        default=1800, ge=60, le=7200, alias="CHUTES_IMAGE_KEY_WAIT_SECONDS"
    )
    image_key_root: str = Field(
        default="/run/chutes-image-keys", alias="CHUTES_IMAGE_KEY_ROOT"
    )
    # Owner-held volume keys: the same pair (PROVISION_VOLUME_KEY_ROOT). Measured-only.
    volume_key_wait_seconds: int = Field(
        default=1800, ge=60, le=7200, alias="CHUTES_VOLUME_KEY_WAIT_SECONDS"
    )
    volume_key_root: str = Field(
        default="/run/chutes-volume-keys", alias="CHUTES_VOLUME_KEY_ROOT"
    )
    # The key service's release-signing key (raw Ed25519, base64url); without it no Chutes-managed
    # volume opens. Measured-only.
    key_vault_key: Optional[str] = Field(default=None, alias="CHUTES_KEY_VAULT_KEY")

    # Prod-compat (``chutes_agent.prod_compat``): the prod validator hotkeys a signed prod_compat
    # claim may name (comma list; empty, the default, turns prod-compat off on this image), prod's
    # API origin and the public hosts the chute container may reach (never a Hugging Face host:
    # the agent loads the checked models itself). The image is the chute's vms build, pulled from
    # the measured vms registry with the measured vms cosign key. Measured-only: none of these is
    # on the config-volume allowlist.
    prod_compat_validator_ss58s_raw: str = Field(
        default="", alias="CHUTES_PROD_COMPAT_VALIDATOR_SS58S"
    )
    prod_compat_api_url: str = Field(
        default="https://api.chutes.ai", alias="CHUTES_PROD_COMPAT_API_URL"
    )
    prod_compat_egress_hosts_raw: str = Field(
        default="api.chutes.ai,proxy.chutes.ai,registry.chutes.ai",
        alias="CHUTES_PROD_COMPAT_EGRESS_HOSTS",
    )

    @property
    def prod_compat_validator_ss58s(self) -> frozenset[str]:
        return frozenset(
            item.strip()
            for item in self.prod_compat_validator_ss58s_raw.split(",")
            if item.strip()
        )

    @property
    def prod_compat_egress_hosts(self) -> tuple[str, ...]:
        return tuple(
            item.strip().lower()
            for item in self.prod_compat_egress_hosts_raw.split(",")
            if item.strip()
        )

    # Model B: DNAT'd external ports reported at registration, e.g. "primary=31000,logging=31001".
    external_ports_raw: Optional[str] = Field(
        default=None, alias="CHUTES_EXTERNAL_PORTS"
    )

    @property
    def external_ports(self) -> Optional[dict]:
        if not self.external_ports_raw:
            return None
        out: dict[str, int] = {}
        for pair in self.external_ports_raw.split(","):
            if "=" not in pair:
                continue
            name, _, value = pair.partition("=")
            value = value.strip()
            if value.isdigit():
                out[name.strip()] = int(value)
        return out or None

    @staticmethod
    def _csv(value: Optional[str]) -> list[str]:
        if not value:
            return []
        return [item for item in value.split(",") if item]

    @property
    def assigned_gpu_bdfs(self) -> list[str]:
        return self._csv(self.assigned_gpu_bdfs_raw)

    @property
    def assigned_gpu_uuids(self) -> list[str]:
        return self._csv(self.assigned_gpu_uuids_raw)

    @property
    def assigned_gpu_identifiers(self) -> list[str]:
        return self._csv(self.assigned_gpu_identifiers_raw)

    @property
    def assigned_gpu_attestation_certificate_sha256s(self) -> list[str]:
        return self._csv(self.assigned_gpu_attestation_certificate_sha256s_raw)

    @property
    def gpu_isolation_unit_ids(self) -> list[str]:
        return self._csv(self.gpu_isolation_unit_ids_raw)

    def _decoded_gpu_claims_document(self) -> Any:
        """The configured claims JSON, or None when absent/undecodable.

        This helper only selects the lineage, so decode failures are swallowed
        here: a malformed value falls through to the V1 parser, which raises.
        """
        encoded = self.gpu_reservation_claims_b64
        if not encoded:
            return None
        try:
            return json.loads(base64.b64decode(encoded, validate=True).decode("ascii"))
        except (ValueError, UnicodeDecodeError, json.JSONDecodeError):
            return None

    def _gpu_claims_are_per_workload(self) -> bool:
        """Lineage dispatch on the claims document's own measured schema."""

        document = self._decoded_gpu_claims_document()
        return (
            isinstance(document, dict)
            and document.get("schema") in WORKLOAD_CLAIMS_SCHEMAS
        )

    @property
    def gpu_reservation_claims(self) -> Optional[dict]:
        encoded = self.gpu_reservation_claims_b64
        if not encoded:
            return None
        try:
            payload = base64.b64decode(encoded, validate=True)
            value = json.loads(payload.decode("ascii"))
        except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(
                "GPU reservation claims are not canonical base64 JSON"
            ) from exc
        if isinstance(value, dict) and value.get("schema") in WORKLOAD_CLAIMS_SCHEMAS:
            try:
                return parse_exact_workload_gpu_claims(value).model_dump(
                    mode="json",
                    exclude_none=True,
                    by_alias=True,
                )
            except ValueError as exc:
                raise ValueError(
                    "GPU workload claims do not match the exact per-workload contract"
                ) from exc
        try:
            return parse_exact_gpu_claims(value).model_dump(
                mode="json",
                exclude_none=True,
                by_alias=True,
            )
        except ValueError as exc:
            raise ValueError(
                "GPU reservation claims do not match the exact V1 contract"
            ) from exc

    @staticmethod
    def _gpu_closure_json(encoded: Optional[str], expected_type: type) -> Any:
        if not encoded:
            raise ValueError("GPU descriptor closure metadata is missing")
        try:
            payload = base64.b64decode(encoded, validate=True)
            value = json.loads(payload.decode("ascii"))
        except (TypeError, ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(
                "GPU descriptor closure metadata is not canonical base64 JSON"
            ) from exc
        canonical = json.dumps(
            value,
            ensure_ascii=True,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("ascii")
        if (
            not isinstance(value, expected_type)
            or base64.b64encode(canonical).decode("ascii") != encoded
        ):
            raise ValueError("GPU descriptor closure metadata is not canonical")
        return value

    @property
    def gpu_allowed_manifests(self) -> list[str]:
        return self._gpu_closure_json(self.gpu_allowed_manifests_b64, list)

    @property
    def gpu_allowed_blobs(self) -> list[str]:
        return self._gpu_closure_json(self.gpu_allowed_blobs_b64, list)

    @property
    def gpu_allowed_manifest_tags(self) -> list[str]:
        return self._gpu_closure_json(self.gpu_allowed_manifest_tags_b64, list)

    @property
    def gpu_manifest_tag_digests(self) -> dict[str, str]:
        return self._gpu_closure_json(self.gpu_manifest_tag_digests_b64, dict)

    # Reach info for `chutes ssh/connect <id>`, set by the host launcher; discovery only, not trust.
    tee_endpoints_raw: Optional[str] = Field(default=None, alias="CHUTES_TEE_ENDPOINTS")

    # In-guest ingress policy: the measured base ruleset marker and the per-workload rule state.
    # Not on the config-volume allowlist.
    ingress_base_policy_path: str = Field(
        default="/etc/chutes-ingress/base.nft", alias="CHUTES_INGRESS_BASE_POLICY_PATH"
    )
    ingress_workload_state_path: str = Field(
        default="/run/chutes-ingress/workload.nft",
        alias="CHUTES_INGRESS_WORKLOAD_STATE_PATH",
    )
    # Must equal chutes-provision's WG_OVERLAY_SERVER_IP (the address chutes-wireguard-up.sh puts
    # on wg0): it is the only address job ports are published on.
    ingress_overlay_ip: str = Field(
        default="10.66.0.1", alias="CHUTES_INGRESS_OVERLAY_IP"
    )
    wg_iface: str = Field(default="wg0", alias="WG_IFACE")
    # The peer map shared with chutes-provision (chutes_guest_common.wg_peer_state), tmpfs.
    wg_peer_state_path: str = Field(
        default="/run/chutes-wg/peers.json", alias="WG_PEER_STATE_PATH"
    )
    # The guest login user. Its authorized_keys (or the provision sentinel) makes this boot
    # unschedulable.
    owner_ssh_user: str = Field(default="chutes", alias="PROVISION_SSH_USER")
    provision_sentinel_path: str = Field(
        default="/run/chutes-provision/provisioned", alias="PROVISION_SENTINEL"
    )
    # Per-placement owner store <root>/<config_id>/authorized_keys, bind-mounted read-only into the
    # job. Must equal chutes-provision's PROVISION_OWNER_STORE_ROOT.
    owner_store_root: str = Field(
        default="/run/chutes-owner", alias="CHUTES_OWNER_STORE_ROOT"
    )

    @property
    def tee_endpoints(self) -> Optional[dict]:
        if not self.tee_endpoints_raw:
            return None
        import json

        try:
            value = json.loads(self.tee_endpoints_raw)
            return value if isinstance(value, dict) else None
        except json.JSONDecodeError:
            return None

    @model_validator(mode="after")
    def _validate_pinned_ca(self) -> "AgentConfig":
        """Fail closed if a pinned CA is configured but missing, rather than fall back to system
        trust."""
        if self.ca_path and not os.path.isfile(self.ca_path):
            raise ValueError(
                f"CHUTES_API_CA points to {self.ca_path}, but no such file exists. The measured "
                "validator CA must be present to pin the validator identity; refusing to start."
            )
        if self.key_vault_key == "":
            self.key_vault_key = None
        if self.key_vault_key is not None:
            from chutes_agent.vault_release import service_public_key

            try:
                service_public_key(self.key_vault_key)
            except ValueError as exc:
                raise ValueError(
                    "CHUTES_KEY_VAULT_KEY must be a raw Ed25519 public key in base64url "
                    "(43 characters)"
                ) from exc
        reservation_values = (
            self.launch_reservation,
            self.reservation_id,
            self.reservation_sha256,
            self.release_target_sha256,
            self.launch_nonce,
            self.boot_generation,
            self.launch_profile_id,
        )
        if any(value is not None for value in reservation_values):
            if not all(value is not None for value in reservation_values):
                raise ValueError("Model-B launch reservation metadata is incomplete")
            if self.miner_seed or (
                os.path.exists(self.seed_file) and os.path.getsize(self.seed_file) > 0
            ):
                raise ValueError("Model-B TDs must not receive a miner seed")
            for field_name in ("reservation_sha256", "release_target_sha256"):
                if not re.fullmatch(r"[0-9a-f]{64}", str(getattr(self, field_name))):
                    raise ValueError(f"{field_name} must be 64 lowercase hex")
            launch_nonce_value = self.launch_nonce
            if not isinstance(launch_nonce_value, str):
                raise ValueError("launch_nonce must be present")
            try:
                launch_nonce = base64.b64decode(launch_nonce_value, validate=True)
            except (TypeError, ValueError) as exc:
                raise ValueError("launch_nonce must be canonical base64") from exc
            if (
                len(launch_nonce) != 32
                or not isinstance(self.boot_generation, int)
                or self.boot_generation < 1
            ):
                raise ValueError("launch nonce or boot generation is invalid")
        gpu_fields = (
            self.management_mode,
            self.gpu_allocation_group_id,
            self.gpu_allocation_group_generation,
            self.gpu_reservation_generation,
            self.assigned_gpu_bdfs_raw,
            self.assigned_gpu_uuids_raw,
            self.assigned_gpu_identifiers_raw,
            self.assigned_gpu_attestation_certificate_sha256s_raw,
            self.gpu_topology_fingerprint,
            self.gpu_profile_id,
            self.gpu_profile_contract_sha256,
            self.gpu_release_id,
            self.gpu_qemu_sha256,
            self.gpu_tdvf_sha256,
            self.gpu_kernel_sha256,
            self.gpu_initrd_sha256,
            self.gpu_mode_cmdline_sha256,
            self.gpu_reservation_claims_b64,
            self.gpu_host_id,
            self.gpu_host_key_generation,
            self.gpu_workload_owner,
            self.gpu_qemu_package_version,
            self.gpu_machine_type,
            self.gpu_kernel_measurement_mode,
            self.gpu_image_sha256,
            self.gpu_image_version,
            self.gpu_allowed_manifests_b64,
            self.gpu_allowed_blobs_b64,
            self.gpu_allowed_manifest_tags_b64,
            self.gpu_manifest_tag_digests_b64,
        )
        workload_lease_fields = (
            self.gpu_lease_id,
            self.gpu_lease_generation,
            self.gpu_isolation_unit_ids_raw,
            self.gpu_shape_id,
        )
        if self.compute_type == "gpu":
            if self._gpu_claims_are_per_workload():
                self._validate_per_workload_gpu_claims()
                return self
            if any(value is not None for value in workload_lease_fields):
                raise ValueError(
                    "V1 GPU reservations cannot carry per-workload lease metadata"
                )
            if any(
                value is None
                for value in (
                    *gpu_fields,
                    self.process_incarnation,
                    self.running_image_sha256,
                    self.running_image_version,
                    self.running_release_id,
                )
            ):
                raise ValueError("GPU launch reservation metadata is incomplete")
            if self.management_mode not in {"platform", "miner"}:
                raise ValueError("GPU management mode is invalid")
            claims = self.gpu_reservation_claims
            if claims is None:
                raise ValueError("GPU reservation claims are missing")
            claims_digest = hashlib.sha256(
                json.dumps(
                    claims,
                    ensure_ascii=True,
                    allow_nan=False,
                    separators=(",", ":"),
                    sort_keys=True,
                ).encode("ascii")
            ).hexdigest()
            expected = {
                "reservation_id": self.reservation_id,
                "host_id": self.gpu_host_id,
                "host_key_generation": self.gpu_host_key_generation,
                "host_boot_generation": self.boot_generation,
                "management_mode": self.management_mode,
                "allocation_group_id": self.gpu_allocation_group_id,
                "allocation_group_generation": self.gpu_allocation_group_generation,
                "reservation_generation": self.gpu_reservation_generation,
                "gpu_bdfs": self.assigned_gpu_bdfs,
                "gpu_uuids": self.assigned_gpu_uuids,
                "gpu_identifiers": self.assigned_gpu_identifiers,
                "gpu_attestation_certificate_sha256s": (
                    self.assigned_gpu_attestation_certificate_sha256s
                ),
                "topology_fingerprint": self.gpu_topology_fingerprint,
                "gpu_release_id": self.gpu_release_id,
                "gpu_profile_id": self.gpu_profile_id,
                "profile_contract_sha256": self.gpu_profile_contract_sha256,
                "measurement_name": self.launch_profile_id,
                "qemu_binary_sha256": self.gpu_qemu_sha256,
                "qemu_package_version": self.gpu_qemu_package_version,
                "machine_type": self.gpu_machine_type,
                "tdvf_sha256": self.gpu_tdvf_sha256,
                "image_sha256": self.gpu_image_sha256,
                "image_version": self.gpu_image_version,
                "kernel_sha256": self.gpu_kernel_sha256,
                "initrd_sha256": self.gpu_initrd_sha256,
                "mode_cmdline_sha256": self.gpu_mode_cmdline_sha256,
                "kernel_measurement_mode": self.gpu_kernel_measurement_mode,
                "release_target_sha256": self.release_target_sha256,
                "server_id": self.server_id,
                "process_incarnation": self.process_incarnation,
                "workload_owner": self.gpu_workload_owner,
                "chute_id": self.gpu_chute_id,
                "job_id": self.gpu_job_id,
                "container_repository": self.gpu_container_repository,
                "container_manifest_digest": self.gpu_container_manifest_digest,
                "descriptor_closure_sha256": self.gpu_descriptor_closure_sha256,
                "allowed_manifests": self.gpu_allowed_manifests,
                "allowed_blobs": self.gpu_allowed_blobs,
                "allowed_manifest_tags": self.gpu_allowed_manifest_tags,
                "manifest_tag_digests": self.gpu_manifest_tag_digests,
                "miner_hourly_cost": self.gpu_miner_hourly_cost,
            }
            if claims_digest != self.reservation_sha256 or any(
                claims.get(key) != value for key, value in expected.items()
            ):
                raise ValueError("GPU config metadata differs from reservation claims")
        elif any(
            value is not None
            for value in (
                *gpu_fields,
                *workload_lease_fields,
                self.gpu_descriptor_closure_sha256,
                self.gpu_miner_hourly_cost,
            )
        ):
            raise ValueError("CPU guests cannot receive GPU reservation metadata")
        return self

    def _validate_per_workload_gpu_claims(self) -> None:
        """gpu_per_workload_td_v1: the env must equal the lease claims. The lease id and generation fill
        the ``reservation_id`` and ``reservation_generation`` slots, as on the wire."""
        claims = self.gpu_reservation_claims
        owner_vm = (
            claims is not None and claims.get("schema") == OWNER_WORKLOAD_CLAIMS_SCHEMA
        )
        container_fields = (
            self.gpu_chute_id,
            self.gpu_job_id,
            self.gpu_container_repository,
            self.gpu_container_manifest_digest,
            self.gpu_descriptor_closure_sha256,
        )
        if owner_vm and any(v is not None for v in container_fields):
            raise ValueError("owner GPU VMs cannot carry container identity metadata")
        required = (
            self.management_mode,
            self.gpu_reservation_generation,
            self.assigned_gpu_bdfs_raw,
            self.assigned_gpu_uuids_raw,
            self.assigned_gpu_identifiers_raw,
            self.gpu_topology_fingerprint,
            self.gpu_profile_id,
            self.gpu_profile_contract_sha256,
            self.gpu_release_id,
            self.gpu_qemu_sha256,
            self.gpu_tdvf_sha256,
            self.gpu_kernel_sha256,
            self.gpu_initrd_sha256,
            self.gpu_mode_cmdline_sha256,
            self.gpu_reservation_claims_b64,
            self.gpu_lease_id,
            self.gpu_lease_generation,
            self.gpu_isolation_unit_ids_raw,
            self.gpu_shape_id,
            self.gpu_host_id,
            self.gpu_host_key_generation,
            self.gpu_workload_owner,
            self.gpu_qemu_package_version,
            self.gpu_machine_type,
            self.gpu_kernel_measurement_mode,
            self.gpu_image_sha256,
            self.gpu_image_version,
            True if owner_vm else self.gpu_chute_id,
            True if owner_vm else self.gpu_container_repository,
            True if owner_vm else self.gpu_container_manifest_digest,
            True if owner_vm else self.gpu_descriptor_closure_sha256,
            self.process_incarnation,
            self.running_image_sha256,
            self.running_image_version,
            self.running_release_id,
        )
        if any(value is None for value in required):
            raise ValueError("GPU workload launch metadata is incomplete")
        legacy_only = (
            self.gpu_allocation_group_id,
            self.gpu_allocation_group_generation,
            self.gpu_allowed_manifests_b64,
            self.gpu_allowed_blobs_b64,
            self.gpu_allowed_manifest_tags_b64,
            self.gpu_manifest_tag_digests_b64,
            self.gpu_miner_hourly_cost,
            self.gpu_legacy_vm_name,
            self.gpu_legacy_migration_id,
        )
        if any(value is not None for value in legacy_only):
            raise ValueError(
                "per-workload TDs cannot carry V1 allocation-group metadata"
            )
        if self.management_mode != "platform":
            raise ValueError("GPU workload management mode must be platform")
        claims = self.gpu_reservation_claims
        if claims is None:
            raise ValueError("GPU reservation claims are missing")
        claims_digest = hashlib.sha256(
            json.dumps(
                claims,
                ensure_ascii=True,
                allow_nan=False,
                separators=(",", ":"),
                sort_keys=True,
            ).encode("ascii")
        ).hexdigest()
        expected = {
            "lease_id": self.gpu_lease_id,
            "lease_generation": self.gpu_lease_generation,
            "isolation_unit_ids": self.gpu_isolation_unit_ids,
            "host_id": self.gpu_host_id,
            "host_key_generation": self.gpu_host_key_generation,
            "host_boot_generation": self.boot_generation,
            "management_mode": self.management_mode,
            "gpu_bdfs": self.assigned_gpu_bdfs,
            "gpu_uuids": self.assigned_gpu_uuids,
            "gpu_identifiers": self.assigned_gpu_identifiers,
            "topology_fingerprint": self.gpu_topology_fingerprint,
            "release_id": self.gpu_release_id,
            "profile_id": self.gpu_profile_id,
            "shape_id": self.gpu_shape_id,
            "profile_contract_sha256": self.gpu_profile_contract_sha256,
            "measurement_name": self.launch_profile_id,
            "qemu_binary_sha256": self.gpu_qemu_sha256,
            "qemu_package_version": self.gpu_qemu_package_version,
            "machine_type": self.gpu_machine_type,
            "tdvf_sha256": self.gpu_tdvf_sha256,
            "image_sha256": self.gpu_image_sha256,
            "image_version": self.gpu_image_version,
            "kernel_sha256": self.gpu_kernel_sha256,
            "initrd_sha256": self.gpu_initrd_sha256,
            "mode_cmdline_sha256": self.gpu_mode_cmdline_sha256,
            "kernel_measurement_mode": self.gpu_kernel_measurement_mode,
            "release_target_sha256": self.release_target_sha256,
            "launch_nonce": self.launch_nonce,
            "server_id": self.server_id,
            "process_incarnation": self.process_incarnation,
            "descriptor_closure_sha256": self.gpu_descriptor_closure_sha256,
        }
        identity = claims.get("workload_identity") or {}
        if owner_vm:
            expected.pop("descriptor_closure_sha256")
            expected["workload_owner_user_id"] = self.gpu_workload_owner
        identity_expected = {
            "workload_owner": self.gpu_workload_owner,
            "chute_id": self.gpu_chute_id,
            "job_id": self.gpu_job_id,
            "container_repository": self.gpu_container_repository,
            "container_manifest_digest": self.gpu_container_manifest_digest,
        }
        if owner_vm:
            identity_expected = {}
        if (
            claims_digest != self.reservation_sha256
            or self.reservation_id != claims.get("lease_id")
            or self.gpu_reservation_generation != claims.get("lease_generation")
            or any(claims.get(key) != value for key, value in expected.items())
            or any(
                identity.get(key) != value for key, value in identity_expected.items()
            )
        ):
            raise ValueError("GPU config metadata differs from workload launch claims")

    model_config = SettingsConfigDict(
        env_file_encoding="utf-8", case_sensitive=False, extra="ignore"
    )
