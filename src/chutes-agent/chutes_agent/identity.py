"""Stable server id and validator origin resolution for the chutes-agent, and the miner seed reader.

``load_seed``/``build_keypair`` read a miner's Bittensor seed (its hotkey); the managed images
never hold one: the agent refuses to start when a seed is present (``service._run``).
"""

import os
from pathlib import Path
from typing import Optional

import httpx
from chutes_agent.config import AgentConfig
from chutes_guest_common.config_volume import SERVER_ID
from loguru import logger
from substrateinterface import Keypair

# The GCE metadata server by its link-local address (no DNS name the network could
# answer); a response counts only when the server identifies itself with Metadata-Flavor: Google.
GCP_METADATA_URL = "http://169.254.169.254/computeMetadata/v1"
_GCP_HEADERS = {"Metadata-Flavor": "Google"}


def _gcp_metadata(path: str) -> Optional[str]:
    """Best-effort read of a GCP instance metadata value; None when unavailable or when the
    response does not carry the GCE metadata server's ``Metadata-Flavor: Google`` header.
    """
    try:
        resp = httpx.get(
            f"{GCP_METADATA_URL}/{path}", headers=_GCP_HEADERS, timeout=3.0
        )
        if resp.status_code == 200 and resp.text.strip():
            if resp.headers.get("Metadata-Flavor") != "Google":
                logger.warning(
                    f"GCP metadata {path} response lacks Metadata-Flavor: Google; ignored"
                )
                return None
            return resp.text.strip()
    except Exception as exc:  # not on GCP, or metadata server unreachable
        logger.debug(f"GCP metadata {path} unavailable: {exc}")
    return None


def load_seed(config: AgentConfig) -> str:
    """Resolve the miner's seed or mnemonic from runtime sources (in priority order)."""
    if config.miner_seed and config.miner_seed.strip():
        logger.info("Using miner seed from environment (CHUTES_MINER_SEED).")
        return config.miner_seed.strip()

    seed = _gcp_metadata(f"instance/attributes/{config.seed_metadata_key}")
    if seed:
        logger.info(
            f"Using miner seed from GCP metadata attribute '{config.seed_metadata_key}'."
        )
        return seed

    if os.path.exists(config.seed_file):
        with open(config.seed_file) as fp:
            seed = fp.read().strip()
        if seed:
            logger.info(f"Using miner seed from {config.seed_file}.")
            return seed

    raise RuntimeError(
        "No miner seed found. Provide CHUTES_MINER_SEED, the GCP metadata attribute "
        f"'{config.seed_metadata_key}', or a non-empty {config.seed_file}."
    )


def build_keypair(seed: str) -> Keypair:
    """Build a substrate Keypair from either a BIP39 mnemonic phrase or a raw hex seed."""
    seed = seed.strip()
    if " " in seed:
        return Keypair.create_from_mnemonic(seed)
    seed_hex = seed if seed.startswith("0x") else f"0x{seed}"
    return Keypair.create_from_seed(seed_hex)


def resolve_api_url(config: AgentConfig) -> str:
    """Resolve the validator API URL: explicit config, then GCP instance metadata."""
    if config.api_url and config.api_url.strip():
        return config.api_url.strip().rstrip("/")
    url = _gcp_metadata(f"instance/attributes/{config.api_url_metadata_key}")
    if url:
        return url.rstrip("/")
    raise RuntimeError(
        "No validator API URL found. Provide CHUTES_API_URL or the GCP metadata attribute "
        f"'{config.api_url_metadata_key}'."
    )


def resolve_socket_url(config: AgentConfig) -> Optional[str]:
    """Resolve the validator socket URL (explicit config, then GCP metadata), or None. Managed
    processes set ``config.socket_url`` from the measured image first.
    """
    if config.socket_url and config.socket_url.strip():
        return config.socket_url.strip().rstrip("/")
    url = _gcp_metadata(f"instance/attributes/{config.socket_url_metadata_key}")
    if url:
        return url.rstrip("/")
    return None


def resolve_server_id(config: AgentConfig) -> str:
    """Resolve a stable server id: explicit config, then GCP instance id, then hostname. An explicit
    id (host-supplied through the config volume) must be one server-id path segment
    (``chutes_guest_common.config_volume.SERVER_ID``); any other value refuses the start."""
    if config.server_id and config.server_id.strip():
        server_id = config.server_id.strip()
        if not SERVER_ID.fullmatch(server_id):
            raise RuntimeError(
                "CHUTES_SERVER_ID is not a server id (letters, digits, '.', '_' and '-', "
                "starting with a letter or digit, at most 128 characters)"
            )
        return server_id
    gcp_id = _gcp_metadata("instance/id")
    if gcp_id:
        return f"gcp-{gcp_id}"
    return os.uname().nodename


def resolve_model_a_server_id(
    config: AgentConfig,
    *,
    runtime_env: Path = Path("/etc/chutes-agent/runtime.env"),
    config_device: Path = Path("/dev/disk/by-label/tdx-config"),
) -> str:
    """The Model-A server id, ``gcp-<instance/id>`` only. Host configuration (``CHUTES_SERVER_ID``,
    a config volume or a ``tdx-config`` disk) or an unanswered metadata server refuses the start.
    """
    if config.server_id is not None:
        raise RuntimeError(
            "Model-A guests must not carry a configured CHUTES_SERVER_ID"
        )
    for path, source in (
        (runtime_env, "an applied host config volume"),
        (config_device, "an attached tdx-config volume"),
    ):
        if os.path.lexists(path):
            raise RuntimeError(f"Model-A guests must not carry {source} ({path})")
    gcp_id = _gcp_metadata("instance/id")
    if not gcp_id:
        raise RuntimeError(
            "Model-A server id requires the GCE metadata instance id (no hostname fallback)"
        )
    return f"gcp-{gcp_id}"
