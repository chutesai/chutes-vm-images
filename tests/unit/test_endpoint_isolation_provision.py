"""Guest-enforced endpoint isolation: no owner access of any kind.

Once the agent's fence stamps a placement ``isolated``, chutes-provision refuses every
provisioning-token route with 403 whatever the token, burns no jti and reaches neither ``wg`` nor
the ``ssh_only_peers`` set; the image-key channel works until the key is applied.
"""

import time

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric import ec
from chutes_guest_common import image_keys as handoff
from chutes_guest_common.wg_peer_state import PeerState, empty_state

from tests.unit import test_gateway_peer as gw
from tests.unit.test_encrypted_image_launch import _pem, _spki
from tests.unit.test_encrypted_launch_gateway_peer import (  # noqa: F401
    _image_key,
    _native_app,
    keys_root,
    owner_key,
)
from tests.unit.test_gateway_peer import guest, keypair  # noqa: F401

service = gw.service
wg_peers = gw.wg_peers
CONFIG_ID = gw.CONFIG_ID


def _idle_map(config, peers=None) -> PeerState:
    state = PeerState(config.wg_peer_state_path)
    state.save({**empty_state(), "interface_ready": True, "peers": peers or {}})
    return state


async def _fence_isolated(config, guest, **kwargs):  # noqa: F811
    return await wg_peers.fence_placement(
        config.wg_peer_state_path,
        "wg0",
        CONFIG_ID,
        runner=guest.agent_run,
        isolated=True,
        **kwargs,
    )


@pytest.mark.asyncio
async def test_the_fence_removes_every_peer_and_stamps_the_placement_isolated(
    tmp_path, guest  # noqa: F811
):
    config = gw._config(tmp_path)
    now = int(time.time())
    state = _idle_map(
        config,
        peers={
            gw.KEY_A: gw._peer("10.66.0.2", now + 600),
            gw.KEY_B: gw._peer("10.66.0.3", now + 600, "ssh"),
        },
    )
    guest.peers = {gw.KEY_A: "10.66.0.2", gw.KEY_B: "10.66.0.3"}
    guest.ssh_only = {"10.66.0.3"}
    assert await _fence_isolated(config, guest) is True
    after = state.load()
    assert after["isolated"] is True and after["placed_config_id"] == CONFIG_ID
    assert after["ssh_enabled"] is False and after["peers"] == {}
    assert guest.peers == {} and guest.ssh_only == set()
    # A redelivery of the same placement is a no-op only with the same isolation.
    assert await _fence_isolated(config, guest) is False
    with pytest.raises(RuntimeError, match="placement replay conflicts"):
        await wg_peers.fence_placement(
            config.wg_peer_state_path, "wg0", CONFIG_ID, runner=guest.agent_run
        )


@pytest.mark.asyncio
async def test_an_isolated_placement_never_has_ssh(tmp_path, guest):  # noqa: F811
    config = gw._config(tmp_path)
    state = _idle_map(config)
    with pytest.raises(RuntimeError, match="never has SSH"):
        await _fence_isolated(config, guest, ssh_enabled=True)
    assert state.load()["placed_config_id"] is None and "isolated" not in state.load()


@pytest.mark.asyncio
async def test_every_token_route_is_refused_on_an_isolated_placement(
    tmp_path, keypair, guest, keys_root  # noqa: F811
):
    private_pem, public_pem = keypair
    config = gw._config(tmp_path, PROVISION_IMAGE_KEY_ROOT=str(keys_root))
    _idle_map(config)
    await _fence_isolated(config, guest)
    guest.calls.clear()
    owner = gw._auth(gw._mint(private_pem, jti="owner-1"))
    gateway = gw._auth(gw._mint(private_pem, jti="gateway-1", overlay="ssh"))
    app = _native_app(config, public_pem)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="https://test"
    ) as client:
        public = await client.get("/provision/status")
        answers = {
            "owner peer": await client.post(
                "/wg/peer", json={"client_pubkey": gw.KEY_A}, headers=owner
            ),
            "gateway peer": await client.post(
                "/wg/peer", json={"client_pubkey": gw.KEY_B}, headers=gateway
            ),
            "provision": await client.post(
                "/provision",
                json={"ssh_authorized_key": gw._ssh_pubkey()},
                headers=owner,
            ),
            "owner secrets": await client.get(
                "/provision/owner-secrets", headers=owner
            ),
            "status with a token": await client.get("/provision/status", headers=owner),
            "gateway status": await client.get("/provision/status", headers=gateway),
        }
    assert public.status_code == 200 and public.json()["provisioned"] is False
    for name, answer in answers.items():
        assert (answer.status_code, answer.json()["detail"]) == (
            403,
            service.ISOLATED_ENDPOINT_REFUSED,
        ), name
    # Nothing reached wg or the SSH-only set, no key was written and no jti was burnt.
    assert guest.calls == [] and guest.peers == {} and guest.ssh_only == set()
    assert PeerState(config.wg_peer_state_path).load()["peers"] == {}
    owner_keys = tmp_path / "owner" / CONFIG_ID / "authorized_keys"
    assert not owner_keys.exists() or owner_keys.read_bytes() == b""
    consumed = tmp_path / "wg" / "consumed-jtis.json"
    assert not consumed.exists() or "owner-1" not in consumed.read_text()


@pytest.mark.asyncio
async def test_the_image_key_is_delivered_until_it_is_applied(
    tmp_path, keypair, guest, keys_root, owner_key  # noqa: F811
):
    """The narrow image-key channel stays open on an isolated placement while its launch awaits
    its key (tokenless, recipient-bound) and refuses once the key was applied."""
    private_pem, public_pem = keypair
    config = gw._config(tmp_path, PROVISION_IMAGE_KEY_ROOT=str(keys_root))
    _idle_map(config)
    await _fence_isolated(config, guest)
    store = handoff.ImageKeyStore(keys_root)
    store.open_wait(CONFIG_ID, _spki(owner_key), 4_000_000_000)
    owner = gw._auth(gw._mint(private_pem))
    app = _native_app(config, public_pem)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="https://test"
    ) as client:
        wrong = await client.post(
            "/image-key",
            content=_image_key(_pem(ec.generate_private_key(ec.SECP256R1()))),
            headers={"Content-Type": "application/json"},
        )
        accepted = await client.post(
            "/image-key",
            content=_image_key(_pem(owner_key)),
            headers={"Content-Type": "application/json"},
        )
        # The agent takes the key into its decrypting pull and marks it applied.
        assert store.take_key(CONFIG_ID, _spki(owner_key)) is not None
        store.release_key(CONFIG_ID)
        store.mark_applied(CONFIG_ID)
        after = await client.post(
            "/image-key",
            content=_image_key(_pem(owner_key)),
            headers={**owner, "Content-Type": "application/json"},
        )
        peer = await client.post(
            "/wg/peer", json={"client_pubkey": gw.KEY_A}, headers=owner
        )
    assert (wrong.status_code, wrong.json()) == (422, {"detail": "image_key_mismatch"})
    assert (accepted.status_code, accepted.json()) == (202, {"status": "accepted"})
    assert (after.status_code, after.json()) == (409, {"detail": handoff.KEY_APPLIED})
    assert peer.status_code == 403
    assert not any(call[0] == "wg-set" for call in guest.calls)


@pytest.mark.asyncio
async def test_the_stop_drops_the_isolation_with_the_placement(
    tmp_path, guest  # noqa: F811
):
    config = gw._config(tmp_path)
    state = _idle_map(config)
    await _fence_isolated(config, guest)
    await wg_peers.flush_all(
        "wg0",
        config.wg_peer_state_path,
        clear_placement=True,
        runner=guest.agent_run,
        expected_config_id=CONFIG_ID,
    )
    after = state.load()
    assert "isolated" not in after and after["placed_config_id"] is None


@pytest.mark.parametrize(
    "document",
    [
        {"isolated": False, "placed_config_id": CONFIG_ID, "placed_at": 1},
        {"isolated": "true", "placed_config_id": CONFIG_ID, "placed_at": 1},
        {"isolated": True},
    ],
)
def test_the_isolation_stamp_is_true_and_only_beside_a_placement(tmp_path, document):
    state = PeerState(tmp_path / "peers.json")
    with pytest.raises(ValueError, match="malformed"):
        state.save({**empty_state(), "interface_ready": True, **document})
    state.save(
        {
            **empty_state(),
            "interface_ready": True,
            "isolated": True,
            "placed_config_id": CONFIG_ID,
            "placed_at": 1,
        }
    )
    assert state.load()["isolated"] is True
