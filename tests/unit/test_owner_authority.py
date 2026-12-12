import os
import fcntl
from types import SimpleNamespace

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from chutes_agent.wg_peers import flush_all
from chutes_provision.service import _ssh_host_key_fingerprints
from chutes_guest_common.owner_key_store import write_owner_store_key
from chutes_guest_common import wg_service
from chutes_guest_common.wg_peer_state import PeerState, PeerStateError, empty_state, placement_rejection


def _placed_state():
    return {
        **empty_state(),
        "interface_ready": True,
        "placed_at": 100,
        "placed_config_id": "placement-b",
        "placed_generation": 2,
        "placed_enrollment_generation": 3,
        "ssh_enabled": True,
    }


def test_missing_and_corrupt_state_never_become_idle(tmp_path):
    state = PeerState(tmp_path / "peers.json")
    with pytest.raises(PeerStateError):
        state.load()
    state.path.write_text("{")
    with pytest.raises(PeerStateError):
        state.load()


def test_same_config_wrong_generation_and_idle_claimless_scope_are_denied():
    current = _placed_state()
    claims = {"scope": "workload_owner", "config_id": "placement-b", "placement_generation": 2,
              "enrollment_generation": 3, "iat": 101}
    assert placement_rejection(claims, current, 60) is None
    assert placement_rejection({**claims, "placement_generation": 1}, current, 60)
    assert placement_rejection({"iat": 101}, {**empty_state(), "interface_ready": True}, 60)
    assert placement_rejection(claims, {**current, "interface_ready": False}, 60)


@pytest.mark.asyncio
async def test_stale_stop_never_touches_new_placement_or_kernel(tmp_path):
    state = PeerState(tmp_path / "peers.json")
    current = _placed_state()
    with state.lock():
        state.save(current)

    async def forbidden(_argv):
        raise AssertionError("stale stop touched the kernel")

    with pytest.raises(RuntimeError, match="different placement"):
        await flush_all("wg0", str(state.path), True, forbidden,
                        expected_config_id="placement-a", expected_generation=1,
                        expected_enrollment_generation=3)
    assert state.load() == current


@pytest.mark.asyncio
async def test_failed_peer_removal_retains_placement_and_evidence(tmp_path):
    state = PeerState(tmp_path / "peers.json")
    current = _placed_state()
    current["peers"] = {"old-peer": {"ip": "10.66.0.2"}}
    with state.lock():
        state.save(current)

    async def failed_remove(argv):
        return (0, "old-peer\n", "") if argv[1] == "show" else (1, "", "failed")

    with pytest.raises(RuntimeError, match="could not prove"):
        await flush_all("wg0", str(state.path), True, failed_remove,
                        expected_config_id="placement-b", expected_generation=2,
                        expected_enrollment_generation=3)
    assert state.load() == current


def test_initial_key_preserves_mounted_inode_and_refuses_conflicting_replay(tmp_path):
    store = tmp_path / "placement-a"
    store.mkdir()
    keyfile = store / "authorized_keys"
    keyfile.touch()
    inode = keyfile.stat().st_ino
    write_owner_store_key("ssh-ed25519 initial", str(tmp_path), "placement-a", seed=True)
    write_owner_store_key("ssh-ed25519 initial", str(tmp_path), "placement-a", seed=True)
    assert keyfile.stat().st_ino == inode
    assert (store / ".provisioned").exists()
    with pytest.raises(ValueError, match="conflicts"):
        write_owner_store_key("ssh-ed25519 other", str(tmp_path), "placement-a", seed=True)


def test_fingerprint_reader_rejects_fifo_symlink_and_retired_placement(tmp_path):
    active = tmp_path / "placement-b"
    active.mkdir()
    old = tmp_path / "placement-a"
    old.mkdir()
    key = Ed25519PrivateKey.generate().public_key().public_bytes(
        serialization.Encoding.OpenSSH, serialization.PublicFormat.OpenSSH
    )
    (active / "ssh_host_ed25519_key.pub").write_bytes(key)
    (old / "ssh_host_rsa_key.pub").write_bytes(key)
    os.mkfifo(active / "ssh_host_rsa_key.pub")
    (active / "ssh_host_ecdsa_key.pub").symlink_to("/dev/zero")
    result = _ssh_host_key_fingerprints("placement-b", ssh_enabled=True, bridge_root=str(tmp_path))
    assert len(result) == 1
    assert result[0]["public_key"] == key.decode()
    assert _ssh_host_key_fingerprints("placement-b", ssh_enabled=False, bridge_root=str(tmp_path)) == []


def test_same_boot_wireguard_restart_holds_shared_lock_and_preserves_b(tmp_path, monkeypatch):
    state = PeerState(tmp_path / "peers.json")
    current = _placed_state()
    current["peers"] = {"old-peer": {"ip": "10.66.0.2"}}
    with state.lock():
        state.save(current)
    monkeypatch.setenv("WG_DIR", str(tmp_path))
    monkeypatch.setenv("WG_PEER_STATE_PATH", str(state.path))
    monkeypatch.setattr(wg_service, "_keypair", lambda _directory: tmp_path / "private")
    commands = []

    def fake_kernel(argv, **_kwargs):
        commands.append(argv)
        fd = os.open(state.lock_path, os.O_RDWR)
        try:
            with pytest.raises(BlockingIOError):
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            os.close(fd)
        snapshot = state.load()
        assert snapshot["placed_config_id"] == "placement-b"
        assert snapshot["placed_generation"] == 2
        assert snapshot["interface_ready"] is False
        return SimpleNamespace(returncode=0, stdout=b"", stderr=b"")

    monkeypatch.setattr(wg_service, "_run", fake_kernel)
    wg_service.service_action("start")
    after = state.load()
    assert after == {**current, "peers": {}}
    assert ["ip", "link", "delete", "dev", "wg0"] in commands


def test_restart_with_lost_map_does_not_recreate_idle_authority(tmp_path, monkeypatch):
    state = PeerState(tmp_path / "peers.json")
    state.path.with_name("peers.json.initialized").touch()
    monkeypatch.setenv("WG_DIR", str(tmp_path))
    monkeypatch.setenv("WG_PEER_STATE_PATH", str(state.path))
    monkeypatch.setattr(wg_service, "_run", lambda *_args, **_kwargs: SimpleNamespace(returncode=1))
    with pytest.raises(PeerStateError):
        wg_service.service_action("start")
    assert not state.path.exists()
