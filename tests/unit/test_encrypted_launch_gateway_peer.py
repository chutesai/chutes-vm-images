"""An encrypted container image's launch together with an SSH-only gateway peer (a restricted
WireGuard peer that reaches only the job sshd): the guest keeps both rules for one placement.

Throwaway keys only; no test contacts the host.
"""

import asyncio
import json
import time
from unittest.mock import patch

import httpx
import pytest
from chutes_agent import egress
from chutes_agent import image_keys as waits
from chutes_agent import ingress_policy
from cryptography.hazmat.primitives.asymmetric import ec
from chutes_guest_common import image_keys as handoff

from tests.unit import test_gateway_peer as gw
from tests.unit.test_chute_runner_signed_body import harness_env  # noqa: F401
from tests.unit.test_chute_runner_signed_body import (
    IngressPlane,
    _body,
    _publishes,
    _token,
)
from tests.unit.test_encrypted_image_launch import (
    REPOSITORY,
    EncryptedHarness,
    _claim,
    _pem,
    _spki,
    _until_awaiting,
)
from tests.unit.test_gateway_peer import guest, keypair  # noqa: F401

service = gw.service
# The placed job is the encrypted launch ("config-1" in both suites).
CONFIG_ID = gw.CONFIG_ID
JOB_SSHD = [{"port": 2202, "proto": "tcp"}]
OWNER_SSH = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAICombinedCaseOwnerKey owner@fixture"


@pytest.fixture
def owner_key():
    # EC P-256: an allowed image-key recipient type (chutes_guest_common.image_keys), fast to
    # generate.
    return ec.generate_private_key(ec.SECP256R1())


@pytest.fixture
def keys_root(tmp_path, monkeypatch):
    """The hand-off directory on a plain temporary directory; only the private-mount check of
    the store that chutes-provision builds is replaced.
    """
    root = tmp_path / "image-keys"
    root.mkdir(mode=0o700)
    real = handoff.ImageKeyStore
    monkeypatch.setattr(
        handoff, "ImageKeyStore", lambda path, **_kw: real(path, require_private=False)
    )
    return root


def _native_app(config, public_pem):
    """chutes-provision as ``run()`` builds it, the limiter's clock one second further on
    every request.
    """
    app = service.build_app(config, public_pem, image_keys=True, volume_custody=True)
    ticks = [1000.0]

    def clock():
        ticks[0] += 1.0
        return ticks[0]

    app.state.image_key_limits.clock = clock
    return app


def _image_key(pem):
    return json.dumps({"config_id": CONFIG_ID, "private_key_pem": pem})


# --- chutes-provision ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_an_ssh_only_peer_beside_an_awaiting_image_key_on_the_native_service(
    tmp_path, keypair, guest, keys_root, owner_key  # noqa: F811
):
    private_pem, public_pem = keypair
    config = gw._config(tmp_path, PROVISION_IMAGE_KEY_ROOT=str(keys_root))
    # Placed with SSH (ssh_enabled), as the agent's fence stamps it.
    state = gw._place(config)
    store = handoff.ImageKeyStore(keys_root)
    store.open_wait(CONFIG_ID, _spki(owner_key), 4_000_000_000)
    ssh = gw._auth(gw._mint(private_pem, overlay="ssh"))
    wrong = ec.generate_private_key(ec.SECP256R1())
    app = _native_app(config, public_pem)
    transport = httpx.ASGITransport(app=app, client=("198.51.100.7", 40000))
    async with httpx.AsyncClient(
        transport=transport, base_url="https://test"
    ) as client:
        status = await client.get("/provision/status")
        peer = await client.post(
            "/wg/peer", json={"client_pubkey": gw.KEY_A}, headers=ssh
        )
        secrets = await client.get("/provision/owner-secrets", headers=ssh)
        provision = await client.post(
            "/provision", json={"ssh_authorized_key": gw._ssh_pubkey()}, headers=ssh
        )
        mismatch = await client.post(
            "/image-key",
            content=_image_key(_pem(wrong)),
            headers={**ssh, "Content-Type": "application/json"},
        )
        still_awaiting = store.read_wait(CONFIG_ID)
        key_after_mismatch = store.key_path(CONFIG_ID).exists()
        accepted = await client.post(
            "/image-key",
            content=_image_key(_pem(owner_key)),
            headers={"Content-Type": "application/json"},
        )
    assert status.json()["capabilities"] == [
        "gateway-peer/v1",
        "volume-custody/v1",
        "volume-custody/v2",
        "volume-custody/v3",
    ]
    # The SSH-only peer joins while the launch awaits its key; its address is restricted
    # before it exists on the interface.
    assert peer.status_code == 200, peer.text
    assert peer.json()["overlay"] == "ssh"
    assert guest.calls == [("nft-add", "10.66.0.2"), ("wg-set", gw.KEY_A, "10.66.0.2")]
    # Every other token route refuses the SSH-only token.
    for refused in (secrets, provision):
        assert (refused.status_code, refused.json()["detail"]) == (403, gw.REFUSED)
    # /image-key reads no token: the SSH-only bearer neither opens nor closes it, and a key
    # that is not the signed recipient's is a mismatch with nothing handed to the agent.
    assert (mismatch.status_code, mismatch.json()) == (
        422,
        {"detail": "image_key_mismatch"},
    )
    assert still_awaiting["state"] == handoff.STATE_AWAITING
    assert key_after_mismatch is False
    # The owner's key is accepted tokenless beside the gateway peer, whose restriction stays.
    assert (accepted.status_code, accepted.json()) == (202, {"status": "accepted"})
    assert store.key_path(CONFIG_ID).exists()
    assert guest.ssh_only == {"10.66.0.2"}
    assert state.load()["peers"][gw.KEY_A]["overlay"] == "ssh"
    assert not (tmp_path / "secrets").exists()


def test_the_native_service_runs_the_periodic_reclaim_beside_the_image_key_route(
    tmp_path, keypair, guest, keys_root  # noqa: F811
):
    """One ``build_app``: the gateway peers' lifespan (the periodic reclaim) and the image-key
    route in one app. An expired SSH-only peer that still handshakes leaves wg, the set and the map
    while ``/image-key`` answers (no launch awaits here: 404)."""
    from starlette.testclient import TestClient

    _private_pem, public_pem = keypair
    config = gw._config(
        tmp_path,
        WG_PEER_RECLAIM_INTERVAL_SECONDS=1,
        PROVISION_IMAGE_KEY_ROOT=str(keys_root),
    )
    now = int(time.time())
    state = gw._place(config, peers={gw.KEY_A: gw._peer("10.66.0.2", now - 1, "ssh")})
    guest.peers = {gw.KEY_A: "10.66.0.2"}
    guest.ssh_only = {"10.66.0.2"}
    guest.handshakes = {gw.KEY_A: now}
    app = _native_app(config, public_pem)
    with TestClient(app, base_url="https://test") as client:
        answer = client.post(
            "/image-key",
            content=_image_key(_pem(ec.generate_private_key(ec.SECP256R1()))),
            headers={"Content-Type": "application/json"},
        )
        deadline = time.monotonic() + 10
        while gw.KEY_A in state.load()["peers"] and time.monotonic() < deadline:
            time.sleep(0.1)
    assert (answer.status_code, answer.json()) == (
        404,
        {"detail": "no_awaiting_launch"},
    )
    assert state.load()["peers"] == {}
    assert guest.peers == {} and guest.ssh_only == set()


# --- chutes-agent --------------------------------------------------------------------------


class _Ingress(IngressPlane):
    """The ingress plane, recording the fence's and the flush's keyword arguments too."""

    def __init__(self):
        super().__init__()
        self.fence_kwargs = None
        self.flush_kwargs = None

    async def fence_placement(self, path, iface, config_id, *, preflight, **kwargs):
        self.fence_kwargs = dict(kwargs)
        await super().fence_placement(path, iface, config_id, preflight=preflight)

    async def flush_all(self, *args, **kwargs):
        self.flush_kwargs = dict(kwargs)
        await super().flush_all(*args, **kwargs)


class _NoContainer(EncryptedHarness):
    """``podman container exists`` answers 1 (no container): a deploy that failed before any
    pull releases its fence (``_abandon_placement``)."""

    async def run(self, cmd, *args, **kwargs):
        if cmd[1:3] == ["container", "exists"]:
            self.calls.append(list(cmd))
            return 1, "", ""
        return await super().run(cmd, *args, **kwargs)


def _ssh_body(launch_signer, key, *, config_id=CONFIG_ID, job_ports=None, ports=None):
    """An encrypted launch placed with SSH: the job sshd is its signed job port 2202."""
    job_ports = JOB_SSHD if job_ports is None else job_ports
    claims = {"ports": ports} if ports is not None else {}
    token = _token(
        launch_signer,
        config_id,
        container_repository=REPOSITORY,
        image_encryption=_claim(key),
        job_ports=job_ports,
        ssh_enabled=True,
        owner_ssh_public_key=OWNER_SSH,
        **claims,
    )
    return _body(
        launch_signer,
        config_id,
        token=token,
        image=f"{REPOSITORY}:tag",
        job_ports=job_ports,
        **claims,
    )


@pytest.mark.asyncio
async def test_an_encrypted_ssh_launch_is_fenced_with_its_job_sshd_before_it_awaits_its_key(
    harness_env, tmp_path, attested_identity, launch_signer, owner_key  # noqa: F811
):
    harness = EncryptedHarness(tmp_path, attested_identity, launch_signer)
    harness.ingress = _Ingress()
    deploy = asyncio.create_task(harness.deploy(_ssh_body(launch_signer, owner_key)))
    await _until_awaiting(harness)
    # While it awaits: fenced with SSH (a gateway peer's /wg/peer passes the fence and the
    # "placed with SSH" check), the job sshd's rule installed, nothing pulled.
    assert harness.ingress.calls == [
        ("verify_base_policy",),
        ("verify_overlay_address", "10.66.0.1"),
        ("fence_placement", CONFIG_ID),
        ("apply_workload_rules", ((2202, "tcp"),)),
    ]
    assert harness.ingress.fence_kwargs["ssh_enabled"] is True
    assert harness.pulls() == []
    assert (
        handoff.offer_key(harness.store, CONFIG_ID, _pem(owner_key), now=1.0)
        == handoff.ACCEPTED
    )
    assert (await asyncio.wait_for(deploy, 10))["status"] == "deployed"
    # Only the job sshd is published (on the overlay address); the logging port is not.
    assert _publishes(harness.podman_run()) == ["10.66.0.1:2202:2202/tcp"]
    relay = harness.runner._egress[CONFIG_ID]
    assert egress.forwards_logging(relay.launch) is False
    assert relay.launch["ssh_enabled"] is True
    assert 8001 in ingress_policy.reserved_ports(relay.launch)


@pytest.mark.asyncio
async def test_an_encrypted_ssh_launch_never_takes_8001_as_a_job_port(
    harness_env, tmp_path, attested_identity, launch_signer, owner_key  # noqa: F811
):
    """Signed chute ports other than 8000/8001: 8001 as a job port beside the
    job sshd is refused before the fence and before the key wait."""
    harness = EncryptedHarness(tmp_path, attested_identity, launch_signer)
    harness.ingress = _Ingress()
    body = _ssh_body(
        launch_signer,
        owner_key,
        ports={"primary": 9000, "logging": 9001},
        job_ports=[*JOB_SSHD, {"port": 8001, "proto": "tcp"}],
    )
    # Bounded: were 8001 accepted, the deploy would await its key and must fail, not wait 1800 s.
    with patch.object(harness.runner, "_image_key_wait_seconds", lambda: 0.3):
        with pytest.raises(RuntimeError, match="job port 8001 collides"):
            await asyncio.wait_for(harness.deploy(body), 10)
    assert harness.ingress.calls == []
    assert harness.runner._image_keys.heartbeat() == []
    assert harness.pulls() == []


@pytest.mark.asyncio
async def test_a_key_timeout_releases_the_fence_that_admitted_gateway_peers(
    harness_env, tmp_path, attested_identity, launch_signer, owner_key  # noqa: F811
):
    """A key that never comes: the deploy fails with image_key_timeout, nothing is pulled and
    the placement's fence is released (``wg_peers.flush_all``), a gateway peer added during the
    wait included."""
    harness = _NoContainer(tmp_path, attested_identity, launch_signer)
    harness.ingress = _Ingress()
    with patch.object(harness.runner, "_image_key_wait_seconds", lambda: 0.3):
        with pytest.raises(waits.ImageKeyFailure) as raised:
            await harness.deploy(_ssh_body(launch_signer, owner_key))
    assert raised.value.code == "image_key_timeout"
    assert harness.pulls() == []
    calls = harness.ingress.calls
    assert calls.index(("fence_placement", CONFIG_ID)) < calls.index(("flush_all",))
    assert harness.ingress.flush_kwargs["clear_placement"] is True
    assert harness.ingress.flush_kwargs["expected_config_id"] == CONFIG_ID
    assert sorted(p.name for p in harness.store.root.iterdir()) == [".lock"]
