"""Measured single-validator identity for every agent-bearing image.

The control-socket origin, the validator ss58 and the registry are baked into the measured
``/etc/chutes-agent/agent.env``. Every managed process resolves its validator origins from these
fields, never from host input, and refuses to start when one is absent or ill-formed; the ansible
roles assert the same grammar at build time.
"""

from __future__ import annotations

import re

from chutes_agent.config import AgentConfig

# Bare origin: scheme, host, optional port; no path/query/fragment/userinfo.
MEASURED_SOCKET_ORIGIN_RE = re.compile(r"^wss://[A-Za-z0-9.-]+(:[0-9]+)?$")
MEASURED_API_ORIGIN_RE = re.compile(r"^https://[A-Za-z0-9.-]+(:[0-9]+)?$")
# SS58 (substrate, prefix 42): '5' followed by 47 base58 characters.
VALIDATOR_SS58_RE = re.compile(r"^5[1-9A-HJ-NP-Za-km-z]{47}$")
# host[:port] of the validator registry.
VALIDATOR_REGISTRY_RE = re.compile(r"^[A-Za-z0-9.-]+(?::[0-9]+)?$")


class MeasuredValidatorError(RuntimeError):
    """The measured validator identity is absent or ill-formed; the agent must not start."""


def _require(value: object, pattern: re.Pattern[str], key: str, what: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise MeasuredValidatorError(
            f"measured validator identity is incomplete: {key} ({what}) is absent from the "
            "measured agent.env; refusing to start"
        )
    if not pattern.fullmatch(value):
        raise MeasuredValidatorError(
            f"measured validator identity is ill-formed: {key} ({what}) does not match "
            f"{pattern.pattern!r}; refusing to start"
        )
    return value


def require_measured_validator(config: AgentConfig, *, gpu: bool = False) -> None:
    """Fail closed unless the measured validator identity is complete and well-formed: the socket
    origin (``wss://host[:port]``), ss58 and registry, and with ``gpu=True`` the API origin
    (``https://host[:port]``; CPU guests read ``managed-control-url`` instead).
    """
    _require(
        config.measured_validator_socket_url,
        MEASURED_SOCKET_ORIGIN_RE,
        "CHUTES_MEASURED_VALIDATOR_SOCKET_URL",
        "measured validator socket origin",
    )
    _require(
        config.validator_ss58,
        VALIDATOR_SS58_RE,
        "CHUTES_VALIDATOR_SS58",
        "measured validator ss58",
    )
    _require(
        config.validator_registry,
        VALIDATOR_REGISTRY_RE,
        "CHUTES_VALIDATOR_REGISTRY",
        "measured validator registry",
    )
    if gpu:
        _require(
            config.measured_validator_api_url,
            MEASURED_API_ORIGIN_RE,
            "CHUTES_MEASURED_VALIDATOR_API_URL",
            "measured validator API origin",
        )
