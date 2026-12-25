"""A deploy that fails after the fence releases the fence it stamped.

``flush_all`` refuses unless every expected identity matches the stamp, so ``_abandon_placement``
passes both signed generations; without them the stamp, the workload rules and the bridge and
owner-store directories would survive a failed deploy until stop.
"""

import json
from types import SimpleNamespace

import pytest
from chutes_agent import custody_recipient
from chutes_agent import runner as runner_module
from chutes_agent import wg_peers
from chutes_agent.runner import ChuteRunner
from loguru import logger
from chutes_guest_common.wg_peer_state import PeerState

CONFIG = "5b3c2e9e-2c39-4f36-9f8b-1a0a8f6c2d11"
PEER = "cGVlci1wdWJsaWMta2V5LXBlZXItcHVibGljLWtleTA="


class FakeHost:
    """Records every command; answers the container probe, wg and nft."""

    def __init__(self, peers):
        self.peers = set(peers)
        self.calls = []

    async def run(self, command, **_kwargs):
        self.calls.append(list(command))
        if command[1:3] == ["container", "exists"]:
            return 1, "", ""  # the failed deploy left no container
        if command[:3] == ["wg", "show", "wg0"] and command[3] == "peers":
            return 0, "".join(f"{peer}\n" for peer in sorted(self.peers)), ""
        if command[:2] == ["wg", "set"] and command[-1] == "remove":
            self.peers.discard(command[4])
            return 0, "", ""
        if command[0] == "nft":
            return 0, "", ""
        raise AssertionError(f"unexpected command {command}")


def _stamped_state(path, *, generation=1, enrollment=1):
    state = PeerState(path)
    state.save(
        {
            "version": 2,
            "placed_at": 1700000000,
            "placed_config_id": CONFIG,
            "placed_generation": generation,
            "placed_enrollment_generation": enrollment,
            "placement_binding": None,
            "ssh_enabled": True,
            "interface_ready": True,
            "peers": {
                PEER: {
                    "ip": "10.66.0.2",
                    "jti": "jti-1",
                    "exp": 4102444800,
                    "added_at": 1700000001,
                }
            },
        }
    )
    return state


@pytest.fixture
def harness(monkeypatch, tmp_path):
    host = FakeHost([PEER])
    monkeypatch.setattr(runner_module, "_run", host.run)
    bridge_root = tmp_path / "jobssh"
    monkeypatch.setattr(runner_module, "JOBSSH_BRIDGE_ROOT", str(bridge_root))
    monkeypatch.setattr(custody_recipient, "remove", lambda _config_id: None)

    async def retire(_runner, _config_id):
        return None

    monkeypatch.setattr(custody_recipient, "retire_requester_capability", retire)
    owner_root = tmp_path / "owners"
    (owner_root / CONFIG).mkdir(parents=True)
    (bridge_root / CONFIG).mkdir(parents=True)
    ingress_state = tmp_path / "ingress" / "workload.nft"
    ingress_state.parent.mkdir()
    ingress_state.write_text("workload rules\n")
    peer_path = tmp_path / "wg" / "peers.json"
    unlocks_ended = []

    async def end_volume_unlock(config_id):
        unlocks_ended.append(config_id)

    async def stop_prod_compat_placement(config_id):
        return None

    async def teardown_models(config_id, resource=None):
        return True

    runner = SimpleNamespace(
        podman="podman",
        config=SimpleNamespace(
            wg_iface="wg0",
            wg_peer_state_path=str(peer_path),
            ingress_workload_state_path=str(ingress_state),
            owner_store_root=str(owner_root),
        ),
        _gpu_owner_binding=lambda _config_id: None,
        _end_volume_unlock=end_volume_unlock,
        _stop_prod_compat_placement=stop_prod_compat_placement,
        _teardown_models=teardown_models,
    )
    errors = []
    sink = logger.add(lambda message: errors.append(str(message)), level="ERROR")
    yield SimpleNamespace(
        host=host,
        runner=runner,
        unlocks_ended=unlocks_ended,
        peer_path=peer_path,
        owner=owner_root / CONFIG,
        bridge=bridge_root / CONFIG,
        ingress_state=ingress_state,
        errors=errors,
    )
    logger.remove(sink)


@pytest.mark.asyncio
async def test_a_failed_deploy_releases_the_fence_it_stamped(harness):
    state = _stamped_state(harness.peer_path)
    launch = {"placement_generation": 1, "enrollment_generation": 1}
    await ChuteRunner._abandon_placement(harness.runner, CONFIG, launch)
    after = state.load()
    assert after["placed_config_id"] is None
    assert after["placed_generation"] is None
    assert after["placed_enrollment_generation"] is None
    assert after["placed_at"] is None
    assert after["peers"] == {}
    assert harness.host.peers == set()
    assert [
        "nft",
        "flush",
        "set",
        "inet",
        "chutes_ingress",
        "workload_tcp",
    ] in harness.host.calls
    assert not harness.ingress_state.exists()
    assert not harness.owner.exists()
    assert not harness.bridge.exists()
    assert harness.unlocks_ended == [CONFIG]
    assert harness.errors == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "launch",
    [
        {"placement_generation": 2, "enrollment_generation": 1},
        {"placement_generation": 1, "enrollment_generation": 2},
        {},
    ],
    ids=["other-placement-generation", "other-enrollment-generation", "no-generations"],
)
async def test_a_stamp_of_another_placement_is_refused_logged_and_kept(harness, launch):
    state = _stamped_state(harness.peer_path)
    before = json.loads(harness.peer_path.read_text())
    await ChuteRunner._abandon_placement(harness.runner, CONFIG, launch)  # never raises
    assert json.loads(harness.peer_path.read_text()) == before
    assert state.load()["placed_config_id"] == CONFIG
    assert harness.host.peers == {PEER}
    assert not any(call[0] == "nft" for call in harness.host.calls)
    assert harness.ingress_state.exists()
    assert harness.owner.exists() and harness.bridge.exists()
    (line,) = harness.errors
    assert "could not release the placement fence" in line
    assert (
        CONFIG in line
        and "refusing WireGuard cleanup for a different placement" in line
    )


@pytest.mark.asyncio
async def test_flush_all_without_the_generations_leaves_the_stamp_behind(harness):
    """``flush_all`` without the generations refuses a generation-stamped fence (the real flush)."""
    state = _stamped_state(harness.peer_path)
    with pytest.raises(RuntimeError, match="different placement"):
        await wg_peers.flush_all(
            "wg0",
            str(harness.peer_path),
            clear_placement=True,
            expected_config_id=CONFIG,
            expected_binding=None,
        )
    assert state.load()["placed_config_id"] == CONFIG


@pytest.mark.asyncio
async def test_a_still_existing_container_keeps_the_fence_until_stop(
    harness, monkeypatch
):
    _stamped_state(harness.peer_path)

    async def container_present(command, **_kwargs):
        harness.host.calls.append(list(command))
        return 0, "", ""

    monkeypatch.setattr(runner_module, "_run", container_present)
    await ChuteRunner._abandon_placement(
        harness.runner, CONFIG, {"placement_generation": 1, "enrollment_generation": 1}
    )
    # The SSH unlock prompt ends first; the fence stays while the container exists.
    assert harness.unlocks_ended == [CONFIG]
    assert harness.host.calls == [["podman", "container", "exists", f"chute-{CONFIG}"]]
    assert PeerState(harness.peer_path).load()["placed_config_id"] == CONFIG


def test_deploy_passes_its_verified_launch():
    import inspect

    source = inspect.getsource(ChuteRunner._deploy_one)
    assert "await self._abandon_placement(config_id, launch)" in source
    abandon = inspect.getsource(ChuteRunner._abandon_placement)
    assert 'expected_generation=launch.get("placement_generation")' in abandon
    assert (
        'expected_enrollment_generation=launch.get("enrollment_generation")' in abandon
    )
    assert "except Exception:\n            return" not in abandon
