"""The guest attests a container volume's custody to the owner's client: the record's shape and
placement binding (``chutes_guest_common.wg_peer_state``), the agent's record and clear, the
tokened ``/provision/status``, and a real ``MemberVolume``'s custody end to end.

Throwaway keys only; nothing contacts a host.
"""

from __future__ import annotations

from types import SimpleNamespace

import httpx
import pytest
import test_vault_volume_keys as tv
from chutes_agent import wg_peers
from chutes_agent.runner import ChuteRunner
from chutes_guest_common import wg_peer_state
from chutes_guest_common.wg_peer_state import PeerState
from test_member_volume_agent import (  # noqa: F401 - fixtures
    OWNER_CHECK,
    STORAGE_UUID,
    _Api,
    _claim_context,
    _claim_volume,
    _quote,
    claim_guest,
    guest,
    header_region,
    owner,
)

from tests.unit import test_gateway_peer as gw
from tests.unit.test_gateway_peer import keypair  # noqa: F401

service = gw.service
CONFIG_ID = gw.CONFIG_ID
GENERATION = {"placement_generation": 4, "enrollment_generation": 2}
PUBLIC_STATUS_KEYS = {
    "provisioned",
    "allow_reprovision",
    "server_id",
    "ssh_host_keys",
    "wireguard",
    "capabilities",
}
PLACEMENT_STATUS_KEYS = {
    "placed_config_id",
    "placement_generation",
    "enrollment_generation",
    "placement_binding",
}


def _record(custody="chutes_escrow", **changes):
    record = {
        "storage_uuid": STORAGE_UUID,
        "custody": custody,
        "initialized": False,
        "kid": None,
        "approval_sha256": None,
        "approval_sequence": None,
        "approval_key": None,
        "key_check": None,
        "initialized_this_boot": changes.get("initialized", False) is True,
        "key_source": None,
    }
    if custody == "owner":
        record.update(key_check=OWNER_CHECK, key_source="posted")
    if custody == "chutes_vault":
        record.update(
            kid="0123456789abcdef",
            approval_sha256="e" * 64,
            approval_sequence=3,
            approval_key=tv.APPROVAL_KEY,
        )
    record.update(changes)
    return record


def _v1(record):
    """What a ``volume-custody/v1`` client reads as ``member_volume``: the record's first six
    fields (the approval key is served on its own as ``member_volume_approval_key``, the owner key's
    facts as ``member_volume_key``)."""
    return {k: record[k] for k in wg_peer_state.VOLUME_CUSTODY_V1_FIELDS}


def _key_facts(record):
    """``member_volume_key``: an owner record's storage_uuid, key_check, initialized_this_boot and
    key_source; None for another custody."""
    if record["custody"] != "owner":
        return None
    return {
        k: record[k]
        for k in ("storage_uuid", "key_check", "initialized_this_boot", "key_source")
    }


async def _fence(config, fake, config_id=CONFIG_ID, **generation):
    """The agent's fence of ``config_id`` on a ready map (the real ``wg_peers.fence_placement``)."""
    return await wg_peers.fence_placement(
        config.wg_peer_state_path,
        "wg0",
        config_id,
        runner=fake.agent_run,
        ssh_enabled=True,
        **(generation or GENERATION),
    )


async def _clear_placement(config, fake, config_id=CONFIG_ID, **generation):
    generation = generation or GENERATION
    await wg_peers.flush_all(
        "wg0",
        config.wg_peer_state_path,
        clear_placement=True,
        runner=fake.agent_run,
        expected_config_id=config_id,
        expected_generation=generation["placement_generation"],
        expected_enrollment_generation=generation["enrollment_generation"],
    )


def _ready(tmp_path):
    config = gw._config(tmp_path)
    PeerState(config.wg_peer_state_path).reset(interface_ready=True)
    return config, gw.FakeGuest()


def _app(config, public_pem, *, volume_custody=True):
    app = service.build_app(config, public_pem, volume_custody=volume_custody)
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="https://test"
    )


def _token(private_pem, jti="jti-1", config_id=CONFIG_ID, **claims):
    return gw._auth(
        gw._mint(private_pem, jti=jti, config_id=config_id, **{**GENERATION, **claims})
    )


# ------------------------------------------------------------------------- the record


def test_the_custody_record_has_its_exact_shape():
    for good in (
        _record(),
        _record("owner", initialized=True),
        _record("chutes_vault", initialized=True),
    ):
        assert wg_peer_state.valid_volume_custody(good), good
    for bad in (
        {**_record(), "extra": 1},
        {k: v for k, v in _record().items() if k != "kid"},
        _record(storage_uuid=STORAGE_UUID.upper()),
        _record(storage_uuid="volume-1"),
        _record("chutes_managed"),
        _record(initialized=1),
        _record(initialized=None),
        _record("owner", kid="0123456789abcdef"),
        _record(approval_sequence=1),
        _record("chutes_vault", kid=None),
        _record("chutes_vault", kid="0123456789ABCDEF"),
        _record("chutes_vault", kid="0123456789abcde"),
        _record("chutes_vault", approval_sha256="E" * 64),
        _record("chutes_vault", approval_sha256=None),
        _record("chutes_vault", approval_sequence=True),
        _record("chutes_vault", approval_sequence=0),
        _record("chutes_vault", approval_sequence="3"),
        _record("chutes_vault", approval_sequence=None),
        _record("chutes_vault", approval_key=None),
        _record("chutes_vault", approval_key="short"),
        _record("chutes_vault", approval_key=tv.APPROVAL_KEY + "A"),
        _record("owner", approval_key=tv.APPROVAL_KEY),
        _v1(_record("chutes_vault")),
        _record(initialized_this_boot=None),
        _record(initialized=True, initialized_this_boot=False),
        _record(key_check=OWNER_CHECK),
        _record(key_source="posted"),
        _record("chutes_vault", key_source="prompt"),
        _record("owner", key_check=None),
        _record("owner", key_check=OWNER_CHECK.upper()),
        _record("owner", key_source=None),
        _record("owner", key_source="typed"),
        [],
        None,
    ):
        assert not wg_peer_state.valid_volume_custody(bad), bad


def test_a_record_is_bound_to_the_placement_it_names(tmp_path):
    state = PeerState(tmp_path / "peers.json")
    placed = {
        **wg_peer_state.empty_state(),
        "placed_at": 1_795_000_000,
        "placed_config_id": CONFIG_ID,
        "placed_generation": 4,
        "interface_ready": True,
    }
    assert wg_peer_state.placement_volume_custody(placed) is None
    for config_id, generation, record in (
        ("config-2", 4, _record()),
        (CONFIG_ID, 5, _record()),
        (CONFIG_ID, None, _record()),
        (CONFIG_ID, 4, _record(custody="chutes_managed")),
    ):
        with pytest.raises(ValueError):
            wg_peer_state.stamp_volume_custody(
                dict(placed), config_id, generation, record
            )
    wg_peer_state.stamp_volume_custody(placed, CONFIG_ID, 4, _record("owner"))
    state.save(placed)
    loaded = state.load()
    assert wg_peer_state.placement_volume_custody(loaded) == _record("owner")
    assert loaded["member_volume"] == {
        "config_id": CONFIG_ID,
        "placement_generation": 4,
        "volume": _record("owner"),
    }
    # A map carrying the record of another placement (or of none) is never persisted.
    for changed in (
        {"placed_config_id": "config-2"},
        {"placed_generation": 5},
        {"placed_at": None, "placed_config_id": None, "placed_generation": None},
    ):
        with pytest.raises(ValueError, match="malformed"):
            state.save({**loaded, **changed})
    # Read directly, a record that names another placement shows nothing.
    assert (
        wg_peer_state.placement_volume_custody({**loaded, "placed_config_id": "other"})
        is None
    )
    assert not wg_peer_state.drop_volume_custody(loaded, "config-2")
    assert wg_peer_state.drop_volume_custody(loaded, CONFIG_ID)
    assert "member_volume" not in loaded and not wg_peer_state.drop_volume_custody(
        loaded
    )


@pytest.mark.asyncio
async def test_the_agent_records_under_the_lock_and_a_cleared_placement_drops_it(
    tmp_path,
):
    config, fake = _ready(tmp_path)
    path = config.wg_peer_state_path
    state = PeerState(path)
    with pytest.raises(RuntimeError, match="not recorded"):
        await wg_peers.record_volume_custody(path, CONFIG_ID, 4, _record())  # idle map
    assert await _fence(config, fake)
    with pytest.raises(RuntimeError, match="not recorded"):
        await wg_peers.record_volume_custody(path, "config-2", 4, _record())
    with pytest.raises(RuntimeError, match="not recorded"):
        await wg_peers.record_volume_custody(path, CONFIG_ID, 4, {"custody": "owner"})
    await wg_peers.record_volume_custody(path, CONFIG_ID, 4, _record("chutes_vault"))
    assert wg_peer_state.placement_volume_custody(state.load()) == _record(
        "chutes_vault"
    )
    # Another placement's clear leaves it; a redelivered fence of this one keeps it.
    assert not await wg_peers.clear_volume_custody(path, "config-2")
    assert not await _fence(config, fake)
    assert wg_peer_state.placement_volume_custody(state.load()) == _record(
        "chutes_vault"
    )
    assert await wg_peers.clear_volume_custody(path, CONFIG_ID)
    assert "member_volume" not in state.load()
    assert not await wg_peers.clear_volume_custody(path)
    # Recorded again, then the placement is cleared: the record goes in the same save, and the
    # next placement starts without one.
    await wg_peers.record_volume_custody(path, CONFIG_ID, 4, _record())
    await _clear_placement(config, fake)
    assert "member_volume" not in state.load()
    assert await _fence(
        config, fake, "config-2", placement_generation=5, enrollment_generation=2
    )
    assert wg_peer_state.placement_volume_custody(state.load()) is None
    with pytest.raises(RuntimeError, match="not recorded"):
        await wg_peers.record_volume_custody(path, CONFIG_ID, 4, _record())


# ------------------------------------------------------------------------- the status


@pytest.mark.asyncio
async def test_the_tokened_status_attests_the_custody_and_the_tokenless_never_does(
    tmp_path, keypair  # noqa: F811
):
    private_pem, public_pem = keypair
    config, fake = _ready(tmp_path)
    await _fence(config, fake)
    path = config.wg_peer_state_path
    async with _app(config, public_pem) as client:
        public = await client.get("/provision/status")
        before = await client.get("/provision/status", headers=_token(private_pem))
        await wg_peers.record_volume_custody(
            path, CONFIG_ID, 4, _record("chutes_vault")
        )
        after = await client.get(
            "/provision/status", headers=_token(private_pem, "jti-2")
        )
        gateway = await client.get(
            "/provision/status", headers=_token(private_pem, "jti-3", overlay="ssh")
        )
        public_after = await client.get("/provision/status")
        # The placement ends and another begins: its token reads no record, the old one is fenced.
        await _clear_placement(config, fake)
        await _fence(
            config, fake, "config-2", placement_generation=5, enrollment_generation=2
        )
        other = await client.get(
            "/provision/status",
            headers=_token(private_pem, "jti-4", "config-2", placement_generation=5),
        )
        stale = await client.get(
            "/provision/status", headers=_token(private_pem, "jti-5")
        )
    for answer in (public, public_after):
        assert answer.status_code == 200, answer.text
        assert set(answer.json()) == PUBLIC_STATUS_KEYS
        assert answer.json()["capabilities"] == [
            "gateway-peer/v1",
            "volume-custody/v1",
            "volume-custody/v2",
            "volume-custody/v3",
        ]
        assert STORAGE_UUID not in answer.text
    assert before.status_code == 200, before.text
    assert set(before.json()) == PUBLIC_STATUS_KEYS | PLACEMENT_STATUS_KEYS | {
        "member_volume",
        "member_volume_approval_key",
        "member_volume_key",
    }
    assert before.json()["member_volume"] is None
    assert before.json()["member_volume_approval_key"] is None
    assert before.json()["member_volume_key"] is None
    # A volume-custody/v1 client reads the record it always did; the approval key is beside it.
    assert after.json()["member_volume"] == _v1(_record("chutes_vault"))
    assert after.json()["member_volume_approval_key"] == tv.APPROVAL_KEY
    assert after.json()["member_volume_key"] is None  # not an owner-held volume
    assert after.json()["placed_config_id"] == CONFIG_ID
    assert gateway.json() == after.json()
    assert other.status_code == 200, other.text
    assert other.json()["placed_config_id"] == "config-2"
    assert other.json()["member_volume"] is None and STORAGE_UUID not in other.text
    assert other.json()["member_volume_approval_key"] is None
    assert stale.status_code == 401


@pytest.mark.asyncio
async def test_an_embedding_without_volume_custody_keeps_the_base_status(
    tmp_path, keypair  # noqa: F811
):
    private_pem, public_pem = keypair
    config, fake = _ready(tmp_path)
    await _fence(config, fake)
    await wg_peers.record_volume_custody(
        config.wg_peer_state_path, CONFIG_ID, 4, _record("owner")
    )
    async with _app(config, public_pem, volume_custody=False) as client:
        public = await client.get("/provision/status")
        full = await client.get("/provision/status", headers=_token(private_pem))
    assert public.json()["capabilities"] == ["gateway-peer/v1"]
    assert set(full.json()) == PUBLIC_STATUS_KEYS | PLACEMENT_STATUS_KEYS
    assert STORAGE_UUID not in full.text


# ------------------------------------------------------------------------- end to end


def _opening(kind, claim_guest):  # noqa: F811
    """The fake validator (relaying the key service's answer for a vault volume), the real volume
    and the custody it must attest, per custody."""
    if kind == "chutes_vault":
        api = tv._VaultApi()
        volume, _record_ = tv._vault_volume()
        expected = {
            **tv.VAULT_RECORD,
            "approval_sha256": tv._approval_sha256(api.approval),
        }
        return api, volume, expected
    if kind == "owner":
        expected = _record("owner", initialized=True)
        return (
            _Api(_claim_context(), custody="owner"),
            _claim_volume(owner=True),
            expected,
        )
    # A formatted escrow volume (an interrupted initialization of its own header) still opens.
    claim_guest["disk"].write_bytes(header_region())
    return _Api(_claim_context()), _claim_volume(), _record()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["chutes_vault", "owner", "chutes_escrow"])
async def test_an_opened_volumes_custody_reaches_the_owners_token_only(
    tmp_path, keypair, claim_guest, kind  # noqa: F811
):
    private_pem, public_pem = keypair
    config, fake = _ready(tmp_path)
    await _fence(config, fake)
    api, volume, expected = _opening(kind, claim_guest)
    await volume.open(api, _quote)
    assert api.routes()[-1] == "confirm"
    runner = object.__new__(ChuteRunner)
    runner.config = SimpleNamespace(wg_peer_state_path=config.wg_peer_state_path)
    runner._member_volumes = {CONFIG_ID: volume}
    await runner._record_volume_custody(CONFIG_ID, dict(GENERATION), volume)
    async with _app(config, public_pem) as client:
        public = await client.get("/provision/status")
        full = await client.get("/provision/status", headers=_token(private_pem))
        await runner._close_member_volume(CONFIG_ID)
        closed = await client.get(
            "/provision/status", headers=_token(private_pem, "jti-2")
        )
    assert "member_volume" not in public.json() and STORAGE_UUID not in public.text
    assert full.json()["member_volume"] == _v1(expected)
    assert full.json()["member_volume_approval_key"] == expected["approval_key"]
    assert full.json()["member_volume_key"] == _key_facts(expected)
    assert full.json()["member_volume"]["custody"] == kind
    # The volume closed: no custody is attested for it.
    assert runner._member_volumes == {} and not volume.mounted
    assert closed.json()["member_volume"] is None
    assert closed.json()["member_volume_key"] is None


@pytest.mark.asyncio
async def test_a_custody_the_map_refuses_closes_the_opened_volume(
    tmp_path, claim_guest  # noqa: F811
):
    config, _fake = _ready(tmp_path)  # idle: no placement to record for
    api, volume, _expected = _opening("owner", claim_guest)
    await volume.open(api, _quote)
    runner = object.__new__(ChuteRunner)
    runner.config = SimpleNamespace(wg_peer_state_path=config.wg_peer_state_path)
    with pytest.raises(RuntimeError, match="not recorded"):
        await runner._record_volume_custody(CONFIG_ID, dict(GENERATION), volume)
    assert not volume.mounted and not volume.mapped and volume.device is None


# ------------------------------------------------------------------------- volume-custody/v3


@pytest.mark.asyncio
async def test_an_applied_owner_key_answers_409_with_its_custody_facts(
    tmp_path, keypair, monkeypatch
):
    """``POST /volume-key`` after the key was applied: 409 ``volume_key_applied`` with
    ``member_volume_key`` (null until the agent records the opened volume's custody)."""
    import json

    from chutes_guest_common import volume_keys as handoff

    _private_pem, public_pem = keypair
    root = tmp_path / "volume-keys"
    root.mkdir(mode=0o700)
    config = gw._config(tmp_path, PROVISION_VOLUME_KEY_ROOT=str(root))
    PeerState(config.wg_peer_state_path).reset(interface_ready=True)
    fake = gw.FakeGuest()
    await _fence(config, fake)
    real = handoff.VolumeKeyStore
    monkeypatch.setattr(
        handoff, "VolumeKeyStore", lambda path, **kw: real(path, require_private=False)
    )
    store = real(root, require_private=False)
    store.open_wait(CONFIG_ID, STORAGE_UUID, OWNER_CHECK, 4_000_000_000)
    store.mark(CONFIG_ID, handoff.STATE_APPLIED)
    app = service.build_app(config, public_pem, image_keys=True, volume_custody=True)
    body = json.dumps(
        {"config_id": CONFIG_ID, "storage_uuid": STORAGE_UUID, "key": handoff.encode_key(bytes(32))}
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, client=("198.51.100.7", 40000)),
        base_url="https://test",
    ) as client:
        applying = await client.post("/volume-key", content=body)
        await wg_peers.record_volume_custody(
            config.wg_peer_state_path, CONFIG_ID, 4, _record("owner", initialized=True)
        )
        applied = await client.post("/volume-key", content=body)
    assert applying.status_code == 409
    assert applying.json() == {"detail": "volume_key_applied", "member_volume_key": None}
    assert applied.status_code == 409
    assert applied.json() == {
        "detail": "volume_key_applied",
        "member_volume_key": {
            "storage_uuid": STORAGE_UUID,
            "key_check": OWNER_CHECK,
            "initialized_this_boot": True,
            "key_source": "posted",
        },
    }


@pytest.mark.asyncio
async def test_a_service_without_volume_custody_keeps_the_409_body(
    tmp_path, keypair, monkeypatch
):
    import json

    from chutes_guest_common import volume_keys as handoff

    _private_pem, public_pem = keypair
    root = tmp_path / "volume-keys"
    root.mkdir(mode=0o700)
    config = gw._config(tmp_path, PROVISION_VOLUME_KEY_ROOT=str(root))
    PeerState(config.wg_peer_state_path).reset(interface_ready=True)
    real = handoff.VolumeKeyStore
    monkeypatch.setattr(
        handoff, "VolumeKeyStore", lambda path, **kw: real(path, require_private=False)
    )
    store = real(root, require_private=False)
    store.open_wait(CONFIG_ID, STORAGE_UUID, OWNER_CHECK, 4_000_000_000)
    store.mark(CONFIG_ID, handoff.STATE_APPLIED)
    app = service.build_app(config, public_pem, image_keys=True)
    body = json.dumps(
        {"config_id": CONFIG_ID, "storage_uuid": STORAGE_UUID, "key": handoff.encode_key(bytes(32))}
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, client=("198.51.100.7", 40000)),
        base_url="https://test",
    ) as client:
        answer = await client.post("/volume-key", content=body)
    assert (answer.status_code, answer.json()) == (409, {"detail": "volume_key_applied"})


def test_initialized_this_boot_outlives_the_placement_that_formatted(tmp_path, monkeypatch):
    from chutes_agent import member_volume as mv

    monkeypatch.setattr(mv, "INITIALIZED_THIS_BOOT_ROOT", tmp_path / "initialized")
    volume = mv.MemberVolume.__new__(mv.MemberVolume)
    volume.storage_uuid = STORAGE_UUID
    volume.initialized = False
    assert not volume.initialized_this_boot()
    mv._mark_initialized_this_boot(STORAGE_UUID)
    assert volume.initialized_this_boot()
    assert (tmp_path / "initialized" / STORAGE_UUID).stat().st_mode & 0o777 == 0o600
