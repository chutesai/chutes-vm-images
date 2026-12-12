"""chutes_agent.service wires the startup re-apply of persisted workload ingress rules:
the coroutine runs with the configured state path and the runner's podman binary, only on an
image carrying the policy, and before the control channel is constructed."""

import inspect
import sys
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

_AGENT_SRC = Path(__file__).resolve().parents[2] / "src" / "chutes-agent"
if str(_AGENT_SRC) not in sys.path:
    sys.path.insert(0, str(_AGENT_SRC))

from chutes_agent import service  # noqa: E402
from chutes_agent.config import AgentConfig  # noqa: E402


def _config(tmp_path, *, enforced):
    root = tmp_path / ("policy" if enforced else "no-policy")
    root.mkdir()
    marker = root / "base.nft"
    if enforced:
        marker.write_text("table inet chutes_ingress {}\n")
    return AgentConfig(
        CHUTES_API_URL="https://validator.test/",
        CHUTES_INGRESS_BASE_POLICY_PATH=str(marker),
        CHUTES_INGRESS_WORKLOAD_STATE_PATH=str(root / "workload.nft"),
        PROVISION_SENTINEL=str(root / "provision-sentinel"),
        PROVISION_SSH_USER="no-such-user-for-this-test",
    )


class _Runner:
    podman = "/usr/bin/podman-under-test"


@pytest.mark.asyncio
async def test_startup_reapplies_rules_only_on_a_policy_image(tmp_path, monkeypatch):
    reapply = AsyncMock(return_value=True)
    monkeypatch.setattr(
        service.ingress_policy, "reapply_workload_rules_if_present", reapply
    )
    assert (
        await service._prepare_workload_ingress(
            _config(tmp_path, enforced=True), _Runner()
        )
        is True
    )
    reapply.assert_awaited_once_with(
        state_path=str(tmp_path / "policy" / "workload.nft"),
        podman="/usr/bin/podman-under-test",
    )
    reapply.reset_mock()
    assert (
        await service._prepare_workload_ingress(
            _config(tmp_path, enforced=False), _Runner()
        )
        is False
    )
    reapply.assert_not_awaited()


def test_run_prepares_ingress_before_the_control_channel_exists():
    source = inspect.getsource(service._run)
    prepare = source.index("await _prepare_workload_ingress(config, runner)")
    channel = source.index("channel = AgentChannel(")
    assert prepare < channel
    assert "ChuteRunner(" in source[:prepare]


@pytest.mark.asyncio
async def test_agent_start_refuses_placements_after_guest_login_provisioned(
    tmp_path, monkeypatch
):
    """A boot whose guest login account was provisioned is unschedulable; the agent says so
    once at start (error log) and initiates no reboot or teardown. The check reads the
    measured-only PROVISION_SENTINEL path and the guest account (absent here), never anything
    host-injectable."""
    reapply = AsyncMock(return_value=False)
    monkeypatch.setattr(
        service.ingress_policy, "reapply_workload_rules_if_present", reapply
    )
    errors = []
    monkeypatch.setattr(
        service.logger, "error", lambda msg, *a, **k: errors.append(msg)
    )
    config = _config(tmp_path, enforced=True)
    assert await service._prepare_workload_ingress(config, _Runner()) is False
    assert errors == []
    Path(config.provision_sentinel_path).write_text("provisioned at 1\n")
    assert await service._prepare_workload_ingress(config, _Runner()) is False
    assert len(errors) == 1 and "placements are refused" in errors[0]
    assert "provision sentinel" in errors[0]
    reapply.assert_awaited()  # the rules re-apply still runs; nothing else happens
    assert config.provision_sentinel_path.endswith("provision-sentinel")
    # The sentinel lives on chutes-provision's private tmpfs.
    assert AgentConfig(CHUTES_API_URL="https://v/").provision_sentinel_path == (
        "/run/chutes-provision/provisioned"
    )
    assert (
        AgentConfig(CHUTES_API_URL="https://v/").owner_store_root == "/run/chutes-owner"
    )
