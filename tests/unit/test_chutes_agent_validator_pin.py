"""The chutes-agent pins the Chutes validator's TLS identity and fails closed without it.

src/chutes-agent is put on sys.path the way the guest units' PYTHONPATH (``/opt/chutes-agent``) does;
the tests skip if its dependencies are not installed.
"""

import os
import sys
import tempfile
from pathlib import Path

import pytest

_AGENT_SRC = Path(__file__).resolve().parents[2] / "src" / "chutes-agent"
if str(_AGENT_SRC) not in sys.path:
    sys.path.insert(0, str(_AGENT_SRC))

config_mod = pytest.importorskip("chutes_agent.config")
ValidationError = pytest.importorskip("pydantic").ValidationError
AgentConfig = config_mod.AgentConfig


def test_agent_config_rejects_missing_pinned_ca(monkeypatch):
    """A dangling CHUTES_API_CA must abort rather than silently fall back to system trust."""
    monkeypatch.setenv("CHUTES_API_CA", "/nonexistent/validator-ca.crt")
    with pytest.raises(ValidationError):
        AgentConfig()


def test_agent_config_accepts_present_ca(monkeypatch):
    with tempfile.NamedTemporaryFile(suffix=".crt", delete=False) as fh:
        fh.write(b"-----BEGIN CERTIFICATE-----\nMIIBdummy\n-----END CERTIFICATE-----\n")
        ca_path = fh.name
    try:
        monkeypatch.setenv("CHUTES_API_CA", ca_path)
        assert AgentConfig().ca_path == ca_path
    finally:
        os.unlink(ca_path)


def test_require_pinned_validator_rejects_tls_without_ca(monkeypatch):
    """An https/wss validator endpoint with no pinned CA must refuse to connect (host MITM risk)."""
    service_mod = pytest.importorskip("chutes_agent.service")
    monkeypatch.delenv("CHUTES_API_CA", raising=False)
    cfg = AgentConfig()
    cfg.api_url = "https://api.chutes.ai"
    with pytest.raises(RuntimeError):
        service_mod._require_pinned_validator(cfg, "wss://ws.chutes.ai")


def test_require_pinned_validator_allows_plain_http_dev(monkeypatch):
    """Without a pinned CA, plain http/ws endpoints have no TLS to pin and are accepted (no image
    build reaches this: the measured validator origins are https/wss)."""
    service_mod = pytest.importorskip("chutes_agent.service")
    monkeypatch.delenv("CHUTES_API_CA", raising=False)
    cfg = AgentConfig()
    cfg.api_url = "http://10.0.0.1:8000"
    service_mod._require_pinned_validator(cfg, "ws://10.0.0.1:8080")  # no raise


def test_require_pinned_validator_allows_when_ca_pinned(monkeypatch):
    service_mod = pytest.importorskip("chutes_agent.service")
    with tempfile.NamedTemporaryFile(suffix=".crt", delete=False) as fh:
        fh.write(b"ca")
        ca_path = fh.name
    try:
        monkeypatch.setenv("CHUTES_API_CA", ca_path)
        cfg = AgentConfig()
        cfg.api_url = "https://api.chutes.ai"
        service_mod._require_pinned_validator(cfg, "wss://ws.chutes.ai")  # no raise
    finally:
        os.unlink(ca_path)


def test_require_pinned_validator_rejects_plaintext_api_url_when_ca_pinned(monkeypatch):
    """A build with a pinned CA refuses an http:// validator URL: plaintext would bypass the CA
    pin. The measured origins are https, so the scheme check is defence in depth."""
    service_mod = pytest.importorskip("chutes_agent.service")
    with tempfile.NamedTemporaryFile(suffix=".crt", delete=False) as fh:
        fh.write(b"ca")
        ca_path = fh.name
    try:
        monkeypatch.setenv("CHUTES_API_CA", ca_path)
        cfg = AgentConfig()
        cfg.api_url = "http://api.chutes.ai"
        with pytest.raises(RuntimeError):
            service_mod._require_pinned_validator(cfg, "wss://ws.chutes.ai")
    finally:
        os.unlink(ca_path)


def test_require_pinned_validator_rejects_plaintext_socket_url_when_ca_pinned(
    monkeypatch,
):
    """Same downgrade guard for the control-channel socket URL (ws:// with a pinned CA)."""
    service_mod = pytest.importorskip("chutes_agent.service")
    with tempfile.NamedTemporaryFile(suffix=".crt", delete=False) as fh:
        fh.write(b"ca")
        ca_path = fh.name
    try:
        monkeypatch.setenv("CHUTES_API_CA", ca_path)
        cfg = AgentConfig()
        cfg.api_url = "https://api.chutes.ai"
        with pytest.raises(RuntimeError):
            service_mod._require_pinned_validator(cfg, "ws://ws.chutes.ai")
    finally:
        os.unlink(ca_path)
