"""chutes_guest_common.wg_peer_state: the persisted WireGuard peer map (crash safety, a missing or
corrupt map refused as placement authority, one peer per jti, live allowed-ips union, expired-idle
reclaim, placement fence)."""

import json
import os
import stat

import pytest
from chutes_guest_common import wg_peer_state as wps

CIDR = "10.66.0.0/24"
SERVER_IP = "10.66.0.1"


def _state(tmp_path):
    return wps.PeerState(tmp_path / "wg" / "peers.json")


def test_save_is_atomic_and_load_refuses_a_missing_or_corrupt_file(
    tmp_path, monkeypatch
):
    """A missing, truncated or wrongly shaped map is never read as an idle one: ``load`` raises
    ``PeerStateError``. ``save`` replaces the file through a unique temporary file."""
    state = _state(tmp_path)
    with pytest.raises(wps.PeerStateError, match="unavailable"):
        state.load()  # missing file
    state.path.parent.mkdir(parents=True)
    state.path.write_text(
        '{"version": 2, "placed_at": null, "peers": {"a": {"ip"'
    )  # truncated
    with pytest.raises(wps.PeerStateError, match="corrupt"):
        state.load()
    state.path.write_text('{"version": 7, "peers": []}')  # wrong shape
    with pytest.raises(wps.PeerStateError, match="unexpected shape"):
        state.load()

    replaced = []
    real_replace = os.replace

    def spy(src, dst):
        replaced.append((os.path.basename(src), os.path.basename(dst)))
        return real_replace(src, dst)

    monkeypatch.setattr(wps.os, "replace", spy)
    doc = wps.empty_state()
    wps.allocate(doc, "pk1=", "jti-1", 4102444800, CIDR, SERVER_IP, [], now=10)
    state.save(doc)
    ((source, target),) = replaced
    assert source.startswith("peers.json.") and source.endswith(".tmp")
    assert target == "peers.json"
    assert sorted(path.name for path in state.path.parent.iterdir()) == ["peers.json"]
    assert stat.S_IMODE(state.path.stat().st_mode) == 0o600
    assert stat.S_IMODE(state.path.parent.stat().st_mode) == 0o700
    assert json.loads(state.path.read_text()) == doc
    assert state.load() == doc

    with pytest.raises(ValueError):
        state.save({**wps.empty_state(), "peers": "nope"})
    # Version 1 is never written.
    with pytest.raises(ValueError):
        state.save({"version": 1, "placed_at": None, "peers": {}})
    assert state.load() == doc


def test_lock_serialises_read_modify_write(tmp_path):
    state = _state(tmp_path)
    state.save(wps.empty_state())
    with state.lock():
        doc = state.load()
        doc["placed_at"] = 5
        doc["placed_config_id"] = "cfg"
        state.save(doc)
    assert state.load()["placed_at"] == 5
    assert state.lock_path.exists()


def test_allocate_unions_live_allowed_ips(tmp_path):
    doc = wps.empty_state()
    # Simulated crash after `wg set` handed out .2 but before save(): the kernel still holds it.
    ip = wps.allocate(
        doc, "pk1=", "jti-1", 4102444800, CIDR, SERVER_IP, {"10.66.0.2"}, now=1
    )
    assert ip == "10.66.0.3"
    assert doc["peers"]["pk1="] == {
        "ip": "10.66.0.3",
        "jti": "jti-1",
        "exp": 4102444800,
        "added_at": 1,
    }
    # The server address itself is never allocated.
    doc = wps.empty_state()
    assert wps.allocate(doc, "pk1=", "j", 1, CIDR, SERVER_IP, [], now=1) == "10.66.0.2"


def test_allocate_one_peer_per_jti_and_idempotent_pubkey(tmp_path):
    doc = wps.empty_state()
    first = wps.allocate(doc, "pk1=", "jti-1", 100, CIDR, SERVER_IP, [], now=1)
    again = wps.allocate(doc, "pk1=", "jti-1", 200, CIDR, SERVER_IP, [], now=2)
    assert first == again == "10.66.0.2"
    assert doc["peers"]["pk1="]["exp"] == 200  # refreshed token exp
    with pytest.raises(
        wps.PeerConflict, match="already bound to a different WireGuard peer"
    ):
        wps.allocate(doc, "pk2=", "jti-1", 100, CIDR, SERVER_IP, [], now=3)
    assert "pk2=" not in doc["peers"]
    assert (
        wps.allocate(doc, "pk2=", "jti-2", 100, CIDR, SERVER_IP, [], now=3)
        == "10.66.0.3"
    )


def test_reclaim_expired_idle_removes_only_expired_and_idle():
    now = 1_000_000
    doc = wps.empty_state()
    doc["peers"] = {
        "expired-idle=": {
            "ip": "10.66.0.2",
            "jti": "a",
            "exp": now - 10,
            "added_at": 1,
        },
        "expired-never=": {
            "ip": "10.66.0.3",
            "jti": "b",
            "exp": now - 10,
            "added_at": 1,
        },
        "expired-live=": {
            "ip": "10.66.0.4",
            "jti": "c",
            "exp": now - 10,
            "added_at": 1,
        },
        "unexpired-idle=": {
            "ip": "10.66.0.5",
            "jti": "d",
            "exp": now + 10,
            "added_at": 1,
        },
    }
    handshakes = {
        "expired-idle=": now - 700,
        "expired-live=": now - 30,
        "unexpired-idle=": 0,
    }
    assert wps.expired_idle_peers(doc, handshakes, now, idle_after=600) == [
        "expired-idle=",
        "expired-never=",
    ]
    wps.drop_peers(doc, ["expired-idle=", "expired-never="])
    assert set(doc["peers"]) == {"expired-live=", "unexpired-idle="}


def test_pool_exhaustion_reclaims_then_raises():
    now = 1_000_000
    doc = wps.empty_state()
    for i in range(2, 255):  # .2 .. .254 -> pool full
        doc["peers"][f"pk{i}="] = {
            "ip": f"10.66.0.{i}",
            "jti": f"j{i}",
            "exp": now - 5,
            "added_at": 1,
        }
    with pytest.raises(wps.PoolExhausted):
        wps.allocate(doc, "new=", "jnew", now + 100, CIDR, SERVER_IP, [], now=now)
    # Reclaim (all expired, none handshaken recently) frees the pool.
    reclaim = wps.expired_idle_peers(doc, {"pk2=": now - 5}, now)
    assert "pk2=" not in reclaim and len(reclaim) == 252
    wps.drop_peers(doc, reclaim)
    assert (
        wps.allocate(doc, "new=", "jnew", now + 100, CIDR, SERVER_IP, [], now=now)
        == "10.66.0.3"
    )


def test_placement_fence_uses_iat_with_leeway():
    assert wps.token_predates_placement(100, None, 60) is False
    assert wps.token_predates_placement(100, 150, 60) is False  # inside leeway
    assert wps.token_predates_placement(100, 161, 60) is True
    assert (
        wps.token_predates_placement(None, 161, 60) is True
    )  # fail closed on a bad iat
    assert wps.token_predates_placement("abc", 161, 60) is True


def test_placement_binding_requires_the_placed_config_id():
    """Once placed, only a workload_owner token carrying the placed config_id passes; with nothing
    placed only a guest_ops token without the claim passes (a bound token on an idle map is a
    former owner's). A non-string claim fails closed in both states, and a map whose interface is
    not ready refuses every token."""
    assert wps.token_config_mismatch(None, None) is False
    assert wps.token_config_mismatch("cfg", None) is True
    assert wps.token_config_mismatch(3, None) is True
    assert wps.token_config_mismatch("", None) is True
    assert wps.token_config_mismatch(None, "cfg") is True
    assert wps.token_config_mismatch("other", "cfg") is True
    assert wps.token_config_mismatch(3, "cfg") is True
    assert wps.token_config_mismatch("cfg", "cfg") is False
    owner = {"scope": "workload_owner"}
    ops = {"scope": "guest_ops"}
    placed = {
        **wps.empty_state(),
        "placed_at": 1000,
        "placed_config_id": "cfg",
        "interface_ready": True,
    }
    assert (
        wps.placement_rejection({**owner, "iat": 1000, "config_id": "cfg"}, placed, 60)
        is None
    )
    assert (
        wps.placement_rejection({**owner, "iat": 900, "config_id": "cfg"}, placed, 60)
        == "provisioning token predates workload placement"
    )
    assert (
        wps.placement_rejection({**owner, "iat": 1000}, placed, 60)
        == "provisioning token is not bound to the placed workload"
    )
    assert (
        wps.placement_rejection({**owner, "iat": 1000, "config_id": "x"}, placed, 60)
        == "provisioning token is not bound to the placed workload"
    )
    # A guest_ops token never reaches a placed workload, whatever it carries.
    for claims in ({**ops, "iat": 1000}, {**ops, "iat": 1000, "config_id": "cfg"}):
        assert (
            wps.placement_rejection(claims, placed, 60)
            == "provisioning token does not authorize this access scope"
        )
    # Idle map (no stamp, e.g. after stop): a workload_owner token is refused for its scope; a
    # guest_ops claim set that names a workload is refused with its own reason, whatever its iat;
    # the claim-less idle ops token passes.
    idle = {**wps.empty_state(), "interface_ready": True}
    assert (
        wps.placement_rejection({**owner, "iat": 1000, "config_id": "cfg"}, idle, 60)
        == "provisioning token does not authorize this access scope"
    )
    for claims in (
        {**ops, "iat": 1000, "config_id": "cfg"},
        {**ops, "iat": 1, "config_id": 3},
    ):
        assert (
            wps.placement_rejection(claims, idle, 60)
            == "provisioning token is bound to a workload that is not placed"
        )
    assert wps.placement_rejection({**ops, "iat": 1}, idle, 60) is None
    # An interface that is not ready is no placement authority at all.
    for state in (wps.empty_state(), {**placed, "interface_ready": False}):
        for claims in ({**ops, "iat": 1}, {**owner, "iat": 1000, "config_id": "cfg"}):
            assert (
                wps.placement_rejection(claims, state, 60)
                == "WireGuard placement authority is not ready"
            )


def test_state_shape_carries_the_placement_identity(tmp_path):
    state = _state(tmp_path)
    assert wps.empty_state() == {
        "version": 2,
        "placed_at": None,
        "placed_config_id": None,
        "placed_generation": None,
        "placed_enrollment_generation": None,
        "placement_binding": None,
        "ssh_enabled": False,
        "interface_ready": False,
        "peers": {},
    }
    assert state.reset(placed_at=5, placed_config_id="cfg")["placed_config_id"] == "cfg"
    assert state.load()["placed_config_id"] == "cfg"
    # A version-1 map without the identity key reads as an unbound version-2 map whose interface
    # is not ready (no token is admitted until the WireGuard service brings it up again).
    state.path.write_text('{"version": 1, "placed_at": null, "peers": {}}')
    loaded = state.load()
    assert loaded["version"] == 2 and loaded["placed_config_id"] is None
    assert loaded["interface_ready"] is False
    # A stamp without its identity, or a non-string identity, is a malformed map: refused on load
    # and on save.
    for document in (
        '{"version": 1, "placed_at": 5, "peers": {}}',
        '{"version": 2, "placed_at": 5, "placed_config_id": 7, "interface_ready": true,'
        ' "ssh_enabled": false, "peers": {}}',
    ):
        state.path.write_text(document)
        with pytest.raises(wps.PeerStateError, match="unexpected shape"):
            state.load()
    with pytest.raises(ValueError):
        state.save({**wps.empty_state(), "placed_at": 5, "placed_config_id": 7})


def test_acquire_release_holds_the_flock_across_the_handle(tmp_path):
    import fcntl

    state = _state(tmp_path)
    fd = state.acquire()
    other = os.open(state.lock_path, os.O_RDWR)
    try:
        with pytest.raises(BlockingIOError):
            fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state.release(fd)
        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)  # free again
        fcntl.flock(other, fcntl.LOCK_UN)
    finally:
        os.close(other)


def test_wg_show_parsers():
    allowed = "pk1=\t10.66.0.2/32\npk2=\t10.66.0.3/32 fd00::1/128\npk3=\t(none)\n"
    assert wps.parse_wg_allowed_ips(allowed) == {"10.66.0.2", "10.66.0.3", "fd00::1"}
    assert wps.parse_wg_latest_handshakes("pk1=\t1700000000\npk2=\t0\nbroken\n") == {
        "pk1=": 1700000000,
        "pk2=": 0,
    }
    assert wps.parse_wg_peers("pk1=\npk2=\n\n") == ["pk1=", "pk2="]
