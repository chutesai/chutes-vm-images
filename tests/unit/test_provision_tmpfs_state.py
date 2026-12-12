"""chutes-provision state lives on its private guest-memory tmpfs.

Provisioning secrets and the one-shot provision sentinel live under /run/chutes-provision, a private
tmpfs the service mounts before anything else, not on the host-backed scratch disk, where a host
could replay a pre-provision sector state (the scratch tags give no freshness inside a boot). The
agent reads the sentinel there.
"""

from pathlib import Path

import pytest
from chutes_agent.config import AgentConfig
from chutes_agent.runner import provisioned_boot_reason
from chutes_provision import service as provision_service
from chutes_provision.config import ProvisionConfig

ROOT = Path(__file__).resolve().parents[2]


def test_provision_defaults_are_on_the_private_tmpfs(monkeypatch):
    for key in ("PROVISION_SECRETS_DIR", "PROVISION_SENTINEL"):
        monkeypatch.delenv(key, raising=False)
    config = ProvisionConfig(_env_file=None)
    assert config.secrets_dir == "/run/chutes-provision/secrets"
    assert config.sentinel_path == "/run/chutes-provision/provisioned"
    assert provision_service.PROVISION_STATE_ROOT == Path("/run/chutes-provision")
    assert Path(config.secrets_dir).parent == provision_service.PROVISION_STATE_ROOT
    assert Path(config.sentinel_path).parent == provision_service.PROVISION_STATE_ROOT
    # The agent reads the same sentinel (placements are refused on a provisioned boot).
    assert (
        AgentConfig(CHUTES_API_URL="https://v/").provision_sentinel_path
        == config.sentinel_path
    )


def test_agent_refuses_placements_when_the_tmpfs_sentinel_exists(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "chutes_agent.runner._owner_authorized_keys", lambda _user: None
    )
    sentinel = tmp_path / "run-chutes-provision" / "provisioned"
    assert provisioned_boot_reason(str(sentinel), "chutes") is None
    sentinel.parent.mkdir()
    sentinel.write_text("provisioned at 1\n")
    assert "provision sentinel" in provisioned_boot_reason(str(sentinel), "chutes")


class _Stop(RuntimeError):
    pass


def test_service_mounts_its_tmpfs_before_reading_its_configuration(monkeypatch):
    events = []

    def ensure(path, size_bytes, **kwargs):
        events.append(("mount", Path(path), size_bytes, kwargs))
        return True

    monkeypatch.setattr("chutes_guest_common.private_tmpfs.ensure_private_tmpfs", ensure)

    def config():
        events.append(("config",))
        raise _Stop()

    monkeypatch.setattr(provision_service, "ProvisionConfig", config)
    with pytest.raises(_Stop):
        provision_service.run()
    assert events == [
        ("mount", Path("/run/chutes-provision"), 16 * 1024 * 1024, {}),
        ("config",),
    ]


def test_provision_unit_does_not_order_after_the_scratch_disk():
    unit = (
        ROOT / "ansible/guest/roles/chutes-provision/files/chutes-provision.service"
    ).read_text()
    assert "chutes-scratch.service" not in unit
    assert "Wants=network-online.target attestation-service-init.service\n" in unit
    assert "After=network-online.target attestation-service-init.service\n" in unit
    assert "private guest-memory tmpfs" in unit and "encrypted scratch" not in unit


def test_provision_texts_do_not_claim_the_encrypted_scratch():
    for relative in (
        "src/chutes-provision/chutes_provision/service.py",
        "src/chutes-provision/chutes_provision/config.py",
        "src/chutes-provision/chutes_provision/token.py",
    ):
        text = (ROOT / relative).read_text()
        assert "encrypted scratch" not in text.lower(), relative
        assert "/var/lib/containers" not in text, relative
