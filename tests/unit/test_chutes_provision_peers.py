"""chutes-provision peer hygiene over the ASGI app: token gating, one peer per jti, the persisted
peer map, the placement fence, expired-idle reclaim and the owner-secrets read-out limits. A renter
is the user whose workload is placed on the guest.

src/chutes-provision is put on sys.path as the guest unit's PYTHONPATH (``/opt/chutes-provision``)
does; the file is skipped without pyjwt[crypto] and httpx (``CHUTES_REQUIRE_PROVISION_TESTS``,
BUILD.md).
"""

import asyncio
import base64
import concurrent.futures
import fcntl
import hashlib
import importlib
import json
import os
import stat
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

import pytest

_PROVISION_SRC = Path(__file__).resolve().parents[2] / "src" / "chutes-provision"
if str(_PROVISION_SRC) not in sys.path:
    sys.path.insert(0, str(_PROVISION_SRC))
_AGENT_SRC = Path(__file__).resolve().parents[2] / "src" / "chutes-agent"
if str(_AGENT_SRC) not in sys.path:
    sys.path.insert(0, str(_AGENT_SRC))


def _require_or_skip(name: str):
    if os.environ.get("CHUTES_REQUIRE_PROVISION_TESTS") == "1":
        return importlib.import_module(name)  # a missing dependency is a failure
    return pytest.importorskip(name)


jwt = _require_or_skip("jwt")
httpx = _require_or_skip("httpx")
token_mod = _require_or_skip("chutes_provision.token")
service = _require_or_skip("chutes_provision.service")
ec = _require_or_skip("cryptography.hazmat.primitives.asymmetric.ec")
serialization = _require_or_skip("cryptography.hazmat.primitives.serialization")

from chutes_agent import wg_peers  # noqa: E402
from chutes_provision.config import ProvisionConfig  # noqa: E402
from chutes_guest_common.wg_peer_state import PeerState, empty_state  # noqa: E402

SERVER_ID = "chute-abc123"
PUBKEY_A = base64.b64encode(b"\x01" * 32).decode()  # a 32-byte WireGuard public key
PUBKEY_B = base64.b64encode(b"\x02" * 32).decode()


@pytest.fixture
def keypair():
    private_key = ec.generate_private_key(ec.SECP256R1())
    private_pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    public_pem = private_key.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    return private_pem, public_pem.decode()


def _consumed(config) -> dict:
    """The consumed-jti registry of the test's config (persisted for the boot beside
    the peer map, so each test's tmp_path holds its own; absent until the first consume).
    """
    path = Path(config.consumed_jti_path)
    if not path.exists():
        return {}
    return json.loads(path.read_text())["jtis"]


def _mint(
    private_pem,
    *,
    jti="jti-1",
    server_id=SERVER_ID,
    ttl=1800,
    purpose="provision",
    iat=None,
    config_id=None,
    scope=None,
    ops_id="ops-1",
    cert_spki_sha256="0" * 64,
    enrollment_generation=None,
):
    """A validator-signed provision token as the Chutes validator mints it: ``workload_owner``
    scope (with the placed ``config_id``) or, without a config_id, a boot-bound ``guest_ops`` token
    (``ops_id``, ``cert_spki_sha256``, ``enrollment_generation``).
    """
    now = int(time.time())
    payload = {
        "iss": "chutes",
        "iat": now if iat is None else iat,
        "exp": (now if iat is None else iat) + ttl,
        "purpose": purpose,
        "server_id": server_id,
        "jti": jti,
        "scope": scope or ("workload_owner" if config_id is not None else "guest_ops"),
    }
    if config_id is not None:
        payload["config_id"] = config_id  # minted for a placed workload
    if payload["scope"] == "guest_ops":
        payload["ops_id"] = ops_id
        payload["cert_spki_sha256"] = cert_spki_sha256
        payload["enrollment_generation"] = (
            1 if enrollment_generation is None else enrollment_generation
        )
    elif enrollment_generation is not None:
        payload["enrollment_generation"] = enrollment_generation
    return jwt.encode(payload, private_pem, algorithm="ES256")


def _owner_store(config, config_id):
    """Create the per-placement owner store the way the agent's preflight does: a root-owned
    dir with an empty 0644 authorized_keys the container sees read-only."""
    store = Path(config.owner_store_root) / config_id
    store.mkdir(parents=True, exist_ok=True)
    path = store / "authorized_keys"
    if not path.exists():
        path.write_bytes(b"")
    os.chmod(path, 0o644)
    return path


def _ssh_pubkey(comment="owner"):
    """A real OpenSSH ed25519 public key line (the /provision validator loads the key)."""
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    public = Ed25519PrivateKey.generate().public_key()
    line = public.public_bytes(
        serialization.Encoding.OpenSSH, serialization.PublicFormat.OpenSSH
    )
    return f"{line.decode()} {comment}"


def _canonical(key):
    """The key as /provision stores it: type and base64 blob, without the comment."""
    return " ".join(key.split()[:2])


# The refusal of a token whose scope does not fit the map: a workload_owner token on an idle map,
# a guest_ops token on a placed one (``placement_rejection`` checks the scope before the binding).
_WRONG_SCOPE = "provisioning token does not authorize this access scope"
# The agent empties the ingress table's SSH-only peer set once every peer is gone.
_SSH_ONLY_FLUSH = ["nft", "flush", "set", "inet", "chutes_ingress", "ssh_only_peers"]


@pytest.fixture
def ops_boot(monkeypatch):
    """The boot binding of a guest_ops token (``_assert_guest_ops_binding``: the saved
    enrollment's generation and this boot's attested SPKI, read from the guest's /run) holds;
    records the jti of every guest_ops token it was asked to check."""
    checked = []

    def bound(claims, _config):
        assert claims["scope"] == "guest_ops"
        checked.append(claims["jti"])

    monkeypatch.setattr(service, "_assert_guest_ops_binding", bound)
    return checked


def _ready(config):
    """An idle, ready map (the locked start helper has brought the interface up)."""
    return PeerState(config.wg_peer_state_path).reset(interface_ready=True)


def _placed(config, config_id, placed_at=None, peers=None, store=True):
    """Stamp the map the way the agent's fence does and create that workload's bridge dir and
    owner store. The map is a ``STATE_VERSION`` document with the interface ready (``PeerState.save``
    refuses a version-1 map)."""
    from chutes_guest_common.wg_peer_state import empty_state

    state = PeerState(config.wg_peer_state_path)
    state.save(
        {
            **empty_state(),
            "placed_at": int(time.time()) if placed_at is None else placed_at,
            "placed_config_id": config_id,
            "peers": peers or {},
            "interface_ready": True,
            "ssh_enabled": False,
        }
    )
    (Path(config.owner_secrets_root) / config_id / "owner-secrets").mkdir(
        parents=True, exist_ok=True
    )
    if store:
        _owner_store(config, config_id)
    return state


class FakeWg:
    """Stands in for `wg set/show` on the guest's WireGuard interface."""

    def __init__(self):
        self.peers = {}  # pubkey -> ip
        self.handshakes = {}
        self.set_fail = False
        self.show_fail = False
        self.removed = []

    def set_peer(self, config, pubkey, ip):
        if self.set_fail:
            raise subprocess.CalledProcessError(
                1, ["wg"], stderr="Unable to modify interface"
            )
        self.peers[pubkey] = ip

    def remove_peer(self, config, pubkey):
        self.removed.append(pubkey)
        self.peers.pop(pubkey, None)

    def show(self, config, subcommand):
        if self.show_fail:
            raise subprocess.CalledProcessError(1, ["wg"], stderr="No such device")
        if subcommand == "allowed-ips":
            return "".join(f"{pk}\t{ip}/32\n" for pk, ip in self.peers.items())
        if subcommand == "latest-handshakes":
            return "".join(f"{pk}\t{self.handshakes.get(pk, 0)}\n" for pk in self.peers)
        if subcommand == "peers":
            return "".join(f"{pk}\n" for pk in self.peers)
        raise AssertionError(subcommand)


@pytest.fixture
def wg(monkeypatch):
    fake = FakeWg()
    monkeypatch.setattr(service, "_wg_set_peer", fake.set_peer)
    monkeypatch.setattr(service, "_wg_remove_peer", fake.remove_peer)
    monkeypatch.setattr(service, "_wg_show", fake.show)
    return fake


def _config(tmp_path, **extra):
    """An image with the guest login (the guest_ops paths below) unless ``extra`` says otherwise."""
    (tmp_path / "wg").mkdir(exist_ok=True)
    (tmp_path / "wg" / "public").write_text("SERVERPUB=\n")
    extra.setdefault("PROVISION_GUEST_LOGIN", "true")
    return ProvisionConfig(
        CHUTES_SERVER_ID=SERVER_ID,
        WG_PUBKEY_PATH=str(tmp_path / "wg" / "public"),
        WG_PEER_STATE_PATH=str(tmp_path / "wg" / "peers.json"),
        PROVISION_SENTINEL=str(tmp_path / "sentinel"),
        PROVISION_SECRETS_DIR=str(tmp_path / "secrets"),
        PROVISION_OWNER_SECRETS_ROOT=str(tmp_path / "jobssh"),
        PROVISION_OWNER_STORE_ROOT=str(tmp_path / "owner"),
        **extra,
    )


def _client(config, public_pem):
    app = service.build_app(config, public_pem)
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="https://test"
    )


def _auth(token):
    return {"Authorization": f"Bearer {token}"}


@pytest.mark.asyncio
async def test_wg_peer_requires_valid_token_401(tmp_path, keypair, wg):
    private_pem, public_pem = keypair
    config = _config(tmp_path)
    async with _client(config, public_pem) as client:
        body = {"client_pubkey": PUBKEY_A}
        r = await client.post("/wg/peer", json=body)
        assert (
            r.status_code == 401 and "missing provisioning token" in r.json()["detail"]
        )
        r = await client.post(
            "/wg/peer", json=body, headers=_auth(_mint(private_pem, server_id="other"))
        )
        assert (
            r.status_code == 401 and "not bound to this instance" in r.json()["detail"]
        )
        r = await client.post(
            "/wg/peer", json=body, headers=_auth(_mint(private_pem, ttl=-3600))
        )
        assert r.status_code == 401
        r = await client.post(
            "/wg/peer", json=body, headers=_auth(_mint(private_pem, purpose="launch"))
        )
        assert r.status_code == 401 and "not a provisioning token" in r.json()["detail"]
    assert wg.peers == {}
    assert not PeerState(config.wg_peer_state_path).path.exists()


@pytest.mark.asyncio
async def test_wg_peer_503_when_wireguard_down(tmp_path, keypair, wg):
    private_pem, public_pem = keypair
    config = _config(tmp_path)
    os.unlink(config.wg_pubkey_path)
    async with _client(config, public_pem) as client:
        r = await client.post(
            "/wg/peer",
            json={"client_pubkey": PUBKEY_A},
            headers=_auth(_mint(private_pem)),
        )
    assert r.status_code == 503
    wg.show_fail = True
    config = _config(tmp_path)
    async with _client(config, public_pem) as client:
        r = await client.post(
            "/wg/peer",
            json={"client_pubkey": PUBKEY_A},
            headers=_auth(_mint(private_pem)),
        )
    assert r.status_code == 503


@pytest.mark.asyncio
async def test_wg_set_failure_500(tmp_path, keypair, wg, ops_boot):
    private_pem, public_pem = keypair
    wg.set_fail = True
    config = _config(tmp_path)
    _ready(config)
    async with _client(config, public_pem) as client:
        r = await client.post(
            "/wg/peer",
            json={"client_pubkey": PUBKEY_A},
            headers=_auth(_mint(private_pem)),
        )
    assert r.status_code == 500 and "failed to add WireGuard peer" in r.json()["detail"]
    # Nothing persisted for a peer the interface never accepted.
    assert PeerState(config.wg_peer_state_path).load()["peers"] == {}


@pytest.mark.asyncio
async def test_wg_peer_same_pubkey_same_token_is_idempotent(
    tmp_path, keypair, wg, ops_boot
):
    private_pem, public_pem = keypair
    config = _config(tmp_path)
    _ready(config)
    token = _mint(private_pem)
    async with _client(config, public_pem) as client:
        first = await client.post(
            "/wg/peer", json={"client_pubkey": PUBKEY_A}, headers=_auth(token)
        )
        second = await client.post(
            "/wg/peer", json={"client_pubkey": PUBKEY_A}, headers=_auth(token)
        )
    assert first.status_code == second.status_code == 200
    assert (
        first.json()["overlay_client_ip"]
        == second.json()["overlay_client_ip"]
        == "10.66.0.2"
    )
    assert (
        first.json()["server_pubkey"] == "SERVERPUB="
        and first.json()["overlay_cidr"] == "10.66.0.0/24"
    )
    assert wg.peers == {PUBKEY_A: "10.66.0.2"}
    state = PeerState(config.wg_peer_state_path).load()
    assert state["peers"][PUBKEY_A]["ip"] == "10.66.0.2"
    assert state["peers"][PUBKEY_A]["jti"] == "jti-1"
    # The guest_ops token's boot binding was checked.
    assert set(ops_boot) == {"jti-1"}


@pytest.mark.asyncio
async def test_wg_peer_one_peer_per_jti_409(tmp_path, keypair, wg, ops_boot):
    private_pem, public_pem = keypair
    config = _config(tmp_path)
    _ready(config)
    token = _mint(private_pem)
    async with _client(config, public_pem) as client:
        assert (
            await client.post(
                "/wg/peer", json={"client_pubkey": PUBKEY_A}, headers=_auth(token)
            )
        ).status_code == 200
        r = await client.post(
            "/wg/peer", json={"client_pubkey": PUBKEY_B}, headers=_auth(token)
        )
        assert r.status_code == 409
        assert (
            r.json()["detail"]
            == "provisioning token already bound to a different WireGuard peer"
        )
        # A different token (fresh jti) may add a second key.
        r = await client.post(
            "/wg/peer",
            json={"client_pubkey": PUBKEY_B},
            headers=_auth(_mint(private_pem, jti="jti-2")),
        )
        assert r.status_code == 200 and r.json()["overlay_client_ip"] == "10.66.0.3"
    assert wg.peers == {PUBKEY_A: "10.66.0.2", PUBKEY_B: "10.66.0.3"}


@pytest.mark.asyncio
async def test_wg_peer_rejects_token_minted_before_placement_401(tmp_path, keypair, wg):
    private_pem, public_pem = keypair
    config = _config(tmp_path)
    now = int(time.time())
    _placed(config, "cfg", placed_at=now)
    old = _mint(private_pem, iat=now - 120, config_id="cfg")
    fresh = _mint(
        private_pem, jti="jti-fresh", iat=now - 30, config_id="cfg"
    )  # inside the 60 s leeway
    detail = "provisioning token predates workload placement"
    async with _client(config, public_pem) as client:
        r = await client.post(
            "/wg/peer", json={"client_pubkey": PUBKEY_A}, headers=_auth(old)
        )
        assert r.status_code == 401 and r.json()["detail"] == detail
        r = await client.get("/provision/owner-secrets", headers=_auth(old))
        assert r.status_code == 401 and r.json()["detail"] == detail
        r = await client.post(
            "/provision",
            json={"ssh_authorized_key": _ssh_pubkey()},
            headers=_auth(old),
        )
        assert r.status_code == 401 and r.json()["detail"] == detail
        # A rejected pre-placement token has not consumed its jti registry slot for /provision.
        assert "jti-1" not in _consumed(config)
        r = await client.post(
            "/wg/peer", json={"client_pubkey": PUBKEY_A}, headers=_auth(fresh)
        )
        assert r.status_code == 200
        r = await client.get("/provision/owner-secrets", headers=_auth(fresh))
        assert r.status_code == 200 and r.json() == {
            "server_id": SERVER_ID,
            "secrets": {},
        }
    assert wg.peers == {PUBKEY_A: "10.66.0.2"}


@pytest.mark.asyncio
async def test_placed_td_accepts_only_tokens_bound_to_the_placed_config(
    tmp_path, keypair, wg, ops_boot
):
    """The placement binding closes the leeway window: on a placed guest a token minted for no
    workload (an idle guest's guest_ops token, whatever its iat: refused for its scope) or for
    another config_id is refused on every token-gated endpoint; only a token carrying the placed
    config_id passes. Before placement the guest_ops token (no claim, bound to the boot) passes."""
    private_pem, public_pem = keypair
    config = _config(tmp_path)
    _ready(config)
    now = int(time.time())
    detail = "provisioning token is not bound to the placed workload"
    async with _client(config, public_pem) as client:
        # Idle guest: a claim-less guest_ops token is accepted.
        r = await client.post(
            "/wg/peer",
            json={"client_pubkey": PUBKEY_A},
            headers=_auth(_mint(private_pem, jti="idle")),
        )
        assert r.status_code == 200
        _placed(config, "cfg-B", placed_at=now)
        unbound = _mint(private_pem, jti="j-unbound", iat=now)  # inside the leeway
        other = _mint(private_pem, jti="j-other", iat=now, config_id="cfg-A")
        bound = _mint(private_pem, jti="j-bound", iat=now, config_id="cfg-B")
        for token, refusal in ((unbound, _WRONG_SCOPE), (other, detail)):
            r = await client.post(
                "/wg/peer", json={"client_pubkey": PUBKEY_B}, headers=_auth(token)
            )
            assert r.status_code == 401 and r.json()["detail"] == refusal
            r = await client.get("/provision/owner-secrets", headers=_auth(token))
            assert r.status_code == 401 and r.json()["detail"] == refusal
            r = await client.post(
                "/provision",
                json={"ssh_authorized_key": _ssh_pubkey()},
                headers=_auth(token),
            )
            assert r.status_code == 401 and r.json()["detail"] == refusal
        assert "j-unbound" not in _consumed(config)
        assert "j-other" not in _consumed(config)
        r = await client.post(
            "/wg/peer", json={"client_pubkey": PUBKEY_B}, headers=_auth(bound)
        )
        assert r.status_code == 200
        r = await client.get("/provision/owner-secrets", headers=_auth(bound))
        assert r.status_code == 200
    assert PUBKEY_B in wg.peers


def _agent_runner(fake):
    async def run(cmd):
        if cmd[:2] == ["wg", "show"]:
            return 0, "".join(f"{pk}\n" for pk in fake.peers), ""
        if cmd[:2] == ["wg", "set"] and cmd[-1] == "remove":
            fake.peers.pop(cmd[4], None)
            return 0, "", ""
        if cmd == _SSH_ONLY_FLUSH:
            return 0, "", ""
        raise AssertionError(cmd)

    return run


@pytest.mark.asyncio
async def test_pre_placement_token_racing_the_fence_is_refused_under_the_lock(
    tmp_path, keypair, wg, monkeypatch, ops_boot
):
    """A guest_ops token minted 5 min before placement hammers /wg/peer; the agent's
    fence lands between the request's early fence check and its locked peer add. The locked add
    re-runs the fence on the stamped map, which refuses the guest_ops scope: 401, no peer in the
    kernel, none in the map.
    """
    private_pem, public_pem = keypair
    config = _config(tmp_path)
    _ready(config)
    now = int(time.time())
    old = _mint(private_pem, iat=now - 300)
    real_wg_info = service._wg_info
    agent_run = _agent_runner(wg)

    def racing_wg_info(cfg):
        # Runs after _verify (fence seen open) and before _add_peer_locked: the agent's fence
        # completes in its own thread/loop, exactly as the separate chutes-agent process would.
        with concurrent.futures.ThreadPoolExecutor(1) as pool:
            pool.submit(
                lambda: asyncio.run(
                    wg_peers.fence_placement(
                        config.wg_peer_state_path, "wg0", "cfg-1", runner=agent_run
                    )
                )
            ).result()
        return real_wg_info(cfg)

    monkeypatch.setattr(service, "_wg_info", racing_wg_info)
    async with _client(config, public_pem) as client:
        r = await client.post(
            "/wg/peer", json={"client_pubkey": PUBKEY_A}, headers=_auth(old)
        )
    # The early check passed on the idle map (the boot binding was checked there).
    assert ops_boot == ["jti-1"]
    assert r.status_code == 401
    assert r.json()["detail"] == _WRONG_SCOPE
    assert wg.peers == {}
    state = PeerState(config.wg_peer_state_path).load()
    assert state["peers"] == {} and state["placed_config_id"] == "cfg-1"


@pytest.mark.asyncio
async def test_wg_peer_waits_for_the_agent_flush_and_never_leaves_a_hidden_peer(
    tmp_path, keypair, wg, ops_boot
):
    """flush_all holds the shared lock from the kernel listing to the save: a /wg/peer that
    arrives between `wg show peers` and the save blocks, then lands in both the kernel and the
    map (never a kernel peer the map does not know)."""
    private_pem, public_pem = keypair
    config = _config(tmp_path)
    _ready(config)
    state = PeerState(config.wg_peer_state_path)
    fresh = _mint(private_pem, jti="j2")
    pending = {}
    async with _client(config, public_pem) as client:
        r = await client.post(
            "/wg/peer",
            json={"client_pubkey": PUBKEY_B},
            headers=_auth(_mint(private_pem, jti="j1")),
        )
        assert r.status_code == 200 and wg.peers == {PUBKEY_B: "10.66.0.2"}

        async def run(cmd):
            if cmd[:2] == ["wg", "show"]:
                listing = "".join(f"{pk}\n" for pk in wg.peers)
                pending["task"] = asyncio.create_task(
                    client.post(
                        "/wg/peer",
                        json={"client_pubkey": PUBKEY_A},
                        headers=_auth(fresh),
                    )
                )
                await asyncio.sleep(0.2)
                assert not pending["task"].done(), "peer add ran inside the flush"
                fd = os.open(state.lock_path, os.O_RDWR)
                try:
                    with pytest.raises(BlockingIOError):
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                finally:
                    os.close(fd)
                return 0, listing, ""
            if cmd[:2] == ["wg", "set"] and cmd[-1] == "remove":
                wg.peers.pop(cmd[4], None)
                return 0, "", ""
            if cmd == _SSH_ONLY_FLUSH:
                return 0, "", ""
            raise AssertionError(cmd)

        removed = await wg_peers.flush_all(
            "wg0", config.wg_peer_state_path, clear_placement=True, runner=run
        )
        r = await pending["task"]
    assert removed == 1
    assert r.status_code == 200 and r.json()["overlay_client_ip"] == "10.66.0.2"
    assert wg.peers == {PUBKEY_A: "10.66.0.2"}
    assert set(state.load()["peers"]) == {PUBKEY_A}


@pytest.mark.asyncio
async def test_wg_peer_state_survives_app_recreation(tmp_path, keypair, wg, ops_boot):
    private_pem, public_pem = keypair
    config = _config(tmp_path)
    _ready(config)
    async with _client(config, public_pem) as client:
        r = await client.post(
            "/wg/peer",
            json={"client_pubkey": PUBKEY_A},
            headers=_auth(_mint(private_pem)),
        )
        assert r.json()["overlay_client_ip"] == "10.66.0.2"
    # Service restart: a new app, same file. Same pubkey -> same ip; a new pubkey never receives .2.
    async with _client(config, public_pem) as client:
        r = await client.post(
            "/wg/peer",
            json={"client_pubkey": PUBKEY_A},
            headers=_auth(_mint(private_pem, jti="jti-r")),
        )
        assert r.json()["overlay_client_ip"] == "10.66.0.2"
        r = await client.post(
            "/wg/peer",
            json={"client_pubkey": PUBKEY_B},
            headers=_auth(_mint(private_pem, jti="jti-b")),
        )
        assert r.json()["overlay_client_ip"] == "10.66.0.3"


@pytest.mark.asyncio
async def test_wg_peer_never_reissues_a_live_kernel_address(
    tmp_path, keypair, wg, ops_boot
):
    """Crash between `wg set` and save(): the kernel holds .2 for a peer the file forgot."""
    private_pem, public_pem = keypair
    config = _config(tmp_path)
    _ready(config)
    wg.peers["LOST=" + "L" * 38] = "10.66.0.2"
    async with _client(config, public_pem) as client:
        r = await client.post(
            "/wg/peer",
            json={"client_pubkey": PUBKEY_A},
            headers=_auth(_mint(private_pem)),
        )
    assert r.status_code == 200 and r.json()["overlay_client_ip"] == "10.66.0.3"


@pytest.mark.asyncio
async def test_wg_peer_refuses_a_missing_or_corrupt_state_file_503(
    tmp_path, keypair, wg, ops_boot
):
    """A missing or corrupt peer map is no placement authority: /wg/peer answers 503, adds no
    peer and leaves the file as it found it (only the WireGuard service's first start in a boot
    initializes the map)."""
    private_pem, public_pem = keypair
    config = _config(tmp_path)
    state_path = Path(config.wg_peer_state_path)
    async with _client(config, public_pem) as client:
        for contents in (None, "{garbage"):
            if contents is not None:
                state_path.write_text(contents)
            r = await client.post(
                "/wg/peer",
                json={"client_pubkey": PUBKEY_A},
                headers=_auth(_mint(private_pem)),
            )
            assert r.status_code == 503
            assert r.json()["detail"] == "WireGuard placement authority is unavailable"
            assert wg.peers == {}
    assert state_path.read_text() == "{garbage"
    assert ops_boot == []


@pytest.mark.asyncio
async def test_agent_flush_is_visible_to_provision(tmp_path, keypair, wg, ops_boot):
    """The running chutes-provision app observes the agent's flush and fence through the shared
    file: one client/app for the whole scenario (a per-process map would keep B's stale address
    and would not see the stamp)."""
    private_pem, public_pem = keypair
    config = _config(tmp_path)
    _ready(config)
    calls = []

    async def fake_run(cmd, **_):
        calls.append(cmd)
        if cmd[:2] == ["wg", "show"]:
            return 0, wg.show(config, "peers"), ""
        if cmd[:2] == ["wg", "set"] and cmd[-1] == "remove":
            wg.peers.pop(cmd[4], None)
            return 0, "", ""
        if cmd == _SSH_ONLY_FLUSH:
            return 0, "", ""
        raise AssertionError(cmd)

    async with _client(config, public_pem) as client:
        for pk, jti in ((PUBKEY_A, "a"), (PUBKEY_B, "b")):
            assert (
                await client.post(
                    "/wg/peer",
                    json={"client_pubkey": pk},
                    headers=_auth(_mint(private_pem, jti=jti)),
                )
            ).status_code == 200
        assert wg.peers == {PUBKEY_A: "10.66.0.2", PUBKEY_B: "10.66.0.3"}

        removed = await wg_peers.flush_all(
            "wg0", config.wg_peer_state_path, clear_placement=True, runner=fake_run
        )
        assert removed == 2 and wg.peers == {}
        assert calls[-1] == _SSH_ONLY_FLUSH
        assert PeerState(config.wg_peer_state_path).load() == {
            **empty_state(),
            "interface_ready": True,
        }
        # Same live app: B re-adds from a clean pool (a stale per-process map would answer .3).
        r = await client.post(
            "/wg/peer",
            json={"client_pubkey": PUBKEY_B},
            headers=_auth(_mint(private_pem, jti="c")),
        )
        assert r.status_code == 200 and r.json()["overlay_client_ip"] == "10.66.0.2"
        assert wg.peers == {PUBKEY_B: "10.66.0.2"}

        # Same live app: the agent's fence stamps the map -> a guest_ops token like the one that
        # just worked (minted for no workload, before the stamp) is refused for its scope; a token
        # bound to the placement passes.
        now = int(time.time())
        assert (
            await wg_peers.fence_placement(
                config.wg_peer_state_path, "wg0", "cfg-1", runner=fake_run, now=now
            )
            is True
        )
        assert wg.peers == {}
        r = await client.post(
            "/wg/peer",
            json={"client_pubkey": PUBKEY_B},
            headers=_auth(_mint(private_pem, jti="d", iat=now - 120)),
        )
        assert r.status_code == 401
        assert r.json()["detail"] == _WRONG_SCOPE
        assert wg.peers == {}
        r = await client.post(
            "/wg/peer",
            json={"client_pubkey": PUBKEY_B},
            headers=_auth(_mint(private_pem, jti="e", iat=now, config_id="cfg-1")),
        )
        assert r.status_code == 200 and wg.peers == {PUBKEY_B: "10.66.0.2"}


@pytest.mark.asyncio
async def test_wg_peer_pool_exhausted_reclaims_expired_idle_then_503(
    tmp_path, keypair, wg, ops_boot
):
    private_pem, public_pem = keypair
    config = _config(tmp_path)
    now = int(time.time())
    state = PeerState(config.wg_peer_state_path)
    doc = {**empty_state(), "interface_ready": True}
    for i in range(2, 255):
        pk = f"P{i:03d}" + "x" * 38 + "="
        pk = pk[:43] + "="
        doc["peers"][pk] = {
            "ip": f"10.66.0.{i}",
            "jti": f"j{i}",
            "exp": now + 3600,
            "added_at": 1,
        }
        wg.peers[pk] = f"10.66.0.{i}"
    state.save(doc)
    async with _client(config, public_pem) as client:
        # Every token unexpired -> nothing reclaimable -> 503.
        r = await client.post(
            "/wg/peer",
            json={"client_pubkey": PUBKEY_A},
            headers=_auth(_mint(private_pem)),
        )
        assert (
            r.status_code == 503
            and r.json()["detail"] == "overlay address pool exhausted"
        )
        # Expire two idle peers (never handshaken): they are reclaimed, one address is reused.
        doc = state.load()
        expired = sorted(doc["peers"])[:2]
        for pk in expired:
            doc["peers"][pk]["exp"] = now - 5
        state.save(doc)
        r = await client.post(
            "/wg/peer",
            json={"client_pubkey": PUBKEY_A},
            headers=_auth(_mint(private_pem, jti="new")),
        )
        assert r.status_code == 200
        assert sorted(wg.removed) == sorted(expired)
        assert r.json()["overlay_client_ip"] in {
            doc["peers"][pk]["ip"] for pk in expired
        }
        after = state.load()
        assert not (set(expired) & set(after["peers"])) and PUBKEY_A in after["peers"]


@pytest.mark.asyncio
async def test_expired_peer_with_recent_handshake_is_kept(
    tmp_path, keypair, wg, ops_boot
):
    private_pem, public_pem = keypair
    config = _config(tmp_path)
    now = int(time.time())
    live = "LIVE" + "l" * 38 + "="
    live = live[:43] + "="
    PeerState(config.wg_peer_state_path).save(
        {
            **empty_state(),
            "interface_ready": True,
            "peers": {
                live: {"ip": "10.66.0.2", "jti": "old", "exp": now - 5, "added_at": 1}
            },
        }
    )
    wg.peers[live] = "10.66.0.2"
    wg.handshakes[live] = now - 20
    async with _client(config, public_pem) as client:
        r = await client.post(
            "/wg/peer",
            json={"client_pubkey": PUBKEY_A},
            headers=_auth(_mint(private_pem)),
        )
    assert r.status_code == 200 and r.json()["overlay_client_ip"] == "10.66.0.3"
    assert wg.removed == [] and live in wg.peers


@pytest.mark.asyncio
async def test_owner_secrets_requires_token_and_reads_only_regular_files(
    tmp_path, keypair, wg, ops_boot
):
    private_pem, public_pem = keypair
    config = _config(tmp_path)
    _placed(config, "config-1")
    token = _mint(private_pem, config_id="config-1")
    drop = tmp_path / "jobssh" / "config-1" / "owner-secrets"
    (drop / "jupyter_token").write_text("tok-123")
    (drop / ".hidden").write_text("nope")
    (drop / "ab").write_text("ok")
    (drop / "back\\slash").write_text("nope")
    os.symlink("/etc/hostname", drop / "hostlink")
    (drop / "subdir").mkdir()
    os.mkfifo(drop / "fifo")
    (tmp_path / "jobssh" / "not-a-dir").write_text("x")
    # A previous workload's leftovers (never served: only the placed config_id is read).
    stale = tmp_path / "jobssh" / "config-0" / "owner-secrets"
    stale.mkdir(parents=True)
    (stale / "jupyter_token").write_text("previous-owner-token")
    async with _client(config, public_pem) as client:
        r = await client.get("/provision/owner-secrets")
        assert r.status_code == 401
        r = await client.get(
            "/provision/owner-secrets",
            headers=_auth(_mint(private_pem, server_id="other")),
        )
        assert r.status_code == 401
        r = await client.get("/provision/owner-secrets", headers=_auth(token))
        assert r.status_code == 200
        assert r.json() == {
            "server_id": SERVER_ID,
            "secrets": {"ab": "ok", "jupyter_token": "tok-123"},
        }
        # re-readable (not single-use): the same token works again
        assert (
            await client.get("/provision/owner-secrets", headers=_auth(token))
        ).status_code == 200
        (drop / "big").write_bytes(b"x" * 4097)
        r = await client.get("/provision/owner-secrets", headers=_auth(token))
        assert r.status_code == 422 and r.json()["detail"] == "owner secret too large"
        (drop / "big").unlink()
        for i in range(33):
            (drop / f"s{i}").write_text("v")
        r = await client.get("/provision/owner-secrets", headers=_auth(token))
        assert r.status_code == 422 and r.json()["detail"] == "owner secret too large"
        # Nothing placed -> the placement-bound workload_owner token is refused (it belongs to the
        # ended placement) and a claim-less idle guest_ops token is served nothing, whatever lies
        # under the root.
        PeerState(config.wg_peer_state_path).reset(interface_ready=True)
        r = await client.get("/provision/owner-secrets", headers=_auth(token))
        assert r.status_code == 401
        assert r.json()["detail"] == _WRONG_SCOPE
        r = await client.get(
            "/provision/owner-secrets", headers=_auth(_mint(private_pem, jti="idle"))
        )
        assert r.status_code == 200 and r.json()["secrets"] == {}
        assert set(ops_boot) == {"idle"}
    # Nothing was written by the read-out.
    assert sorted(p.name for p in drop.iterdir() if p.name.startswith("s")) == sorted(
        f"s{i}" for i in range(33)
    ) + ["subdir"]


def test_owner_secrets_read_never_follows_a_symlink_swapped_after_the_check(tmp_path):
    """The workload flips owner-secrets/<name> between a regular file and a symlink to a
    root-readable guest file while the guest reads; the fd-based read-out judges the opened
    object (fstat), so the guest file's bytes can never be returned."""
    root = tmp_path / "jobssh"
    drop = root / "cfg" / "owner-secrets"
    drop.mkdir(parents=True)
    target = tmp_path / "guest_private_key"
    target.write_text("GUEST-PRIVATE")
    name = drop / "jupyter_token"
    name.write_text("benign")
    stop = threading.Event()

    def flip():
        i = 0
        while not stop.is_set():
            tmp = drop / f".flip{i % 2}"
            if i % 2:
                os.symlink(target, tmp)
            else:
                tmp.write_text("benign")
            os.replace(tmp, name)
            i += 1

    thread = threading.Thread(target=flip)
    thread.start()
    seen = set()
    try:
        for _ in range(3000):
            try:
                out = service._read_owner_secrets(str(root), "cfg")
            except service.HTTPException:
                continue
            seen.add(out.get("jupyter_token"))
    finally:
        stop.set()
        thread.join()
    assert "GUEST-PRIVATE" not in seen
    assert seen <= {"benign", None}
    # Static shapes: a symlinked bridge dir / drop dir / entry and a hard-linked file are refused.
    os.symlink(tmp_path, root / "linked-cfg")
    assert service._read_owner_secrets(str(root), "linked-cfg") == {}
    (root / "cfg2").mkdir()
    os.symlink(drop, root / "cfg2" / "owner-secrets")
    assert service._read_owner_secrets(str(root), "cfg2") == {}
    (root / "cfg3" / "owner-secrets").mkdir(parents=True)
    os.link(target, root / "cfg3" / "owner-secrets" / "hard")
    (root / "cfg3" / "owner-secrets" / "plain").write_text("p")
    assert service._read_owner_secrets(str(root), "cfg3") == {"plain": "p"}
    assert service._read_owner_secrets(str(root), None) == {}
    assert service._read_owner_secrets(str(root), "../cfg") == {}


def test_owner_store_key_write_is_in_place_and_never_follows_symlinks(tmp_path):
    """The placed owner's key is rewritten in place into the agent-created store (the inode
    the read-only container mount holds), only for the placed config_id; a missing store, a
    symlink/FIFO at the file, a hard-linked file or a symlinked store dir is refused (OSError),
    nothing outside the store is touched, and the per-placement marker follows a write.
    """
    root = tmp_path / "owner"
    victim = tmp_path / "victim"
    victim.write_text("ORIGINAL")
    (root / "cfg-live").mkdir(parents=True)
    (root / "cfg-old").mkdir(parents=True)
    path = root / "cfg-live" / "authorized_keys"
    path.write_bytes(b"")
    inode = path.stat().st_ino
    assert service._write_owner_store_key(
        "ssh-ed25519 K", str(root), "cfg-live"
    ) == str(path)
    assert path.read_text() == "ssh-ed25519 K\n" and path.stat().st_ino == inode
    assert stat.S_IMODE(path.stat().st_mode) == 0o644
    assert service._owner_store_provisioned(str(root), "cfg-live")
    assert not service._owner_store_provisioned(str(root), "cfg-old")
    assert not service._owner_store_provisioned(str(root), None)
    assert not (root / "cfg-old" / "authorized_keys").exists()
    # A re-provision rewrites in place (set, not append).
    service._write_owner_store_key("ssh-ed25519 K2", str(root), "cfg-live")
    assert path.read_text() == "ssh-ed25519 K2\n" and path.stat().st_ino == inode
    # Missing store (the agent did not create it): refused, nothing created.
    with pytest.raises(OSError):
        service._write_owner_store_key("ssh-ed25519 K", str(root), "cfg-old")
    assert not (root / "cfg-old" / "authorized_keys").exists()
    with pytest.raises(OSError):
        service._write_owner_store_key("ssh-ed25519 K", str(root), "cfg-absent")
    # Planted symlink / FIFO / hard link at the name: refused, the target untouched.
    path.unlink()
    os.symlink(victim, path)
    with pytest.raises(OSError):
        service._write_owner_store_key("ssh-ed25519 K", str(root), "cfg-live")
    assert victim.read_text() == "ORIGINAL"
    path.unlink()
    os.mkfifo(path)
    with pytest.raises(OSError):
        service._write_owner_store_key("ssh-ed25519 K", str(root), "cfg-live")
    path.unlink()
    os.link(victim, path)
    with pytest.raises(OSError):
        service._write_owner_store_key("ssh-ed25519 K", str(root), "cfg-live")
    assert victim.read_text() == "ORIGINAL"
    # A symlinked store dir is never entered.
    os.symlink(tmp_path, root / "cfg-link")
    (tmp_path / "authorized_keys").write_text("x")
    with pytest.raises(OSError):
        service._write_owner_store_key("ssh-ed25519 K", str(root), "cfg-link")
    assert (tmp_path / "authorized_keys").read_text() == "x"


PUBLIC_STATUS_KEYS = {
    "provisioned",
    "allow_reprovision",
    "server_id",
    "ssh_host_keys",
    "wireguard",
    # ["gateway-peer/v1"] where SSH-only gateway peers are offered (the peer of a token with
    # ``overlay: "ssh"``, which reaches only the job sshd).
    "capabilities",
}
# The tokened payload adds exactly these.
PLACEMENT_STATUS_KEYS = {
    "placed_config_id",
    "placement_generation",
    "enrollment_generation",
    "placement_binding",
}


@pytest.mark.asyncio
async def test_provision_status_publishes_no_secrets(tmp_path, keypair, wg):
    """Tokenless status: the six public keys only (on a ready map)."""
    _private_pem, public_pem = keypair
    config = _config(tmp_path)
    _ready(config)
    drop = tmp_path / "jobssh" / "config-1" / "owner-secrets"
    drop.mkdir(parents=True)
    (drop / "jupyter_token").write_text("tok-123")
    async with _client(config, public_pem) as client:
        r = await client.get("/provision/status")
    assert r.status_code == 200
    assert set(r.json()) == PUBLIC_STATUS_KEYS
    assert "tok-123" not in r.text


@pytest.mark.asyncio
async def test_provision_status_placement_fields_require_a_verified_token(
    tmp_path, keypair, wg
):
    """The placement identifiers are withheld from tokenless callers; a verified, fenced
    workload-owner token bound to the placement receives them; a wrong-scope, pre-placement or
    other-workload token is refused (401)."""
    private_pem, public_pem = keypair
    config = _config(tmp_path)
    now = int(time.time())
    _placed(config, "config-1", placed_at=now - 300)
    async with _client(config, public_pem) as client:
        r = await client.get("/provision/status")
        assert r.status_code == 200
        assert set(r.json()) == PUBLIC_STATUS_KEYS
        assert not PLACEMENT_STATUS_KEYS & set(r.json())
        # A guest_ops-scoped token on a placed map: wrong scope.
        r = await client.get(
            "/provision/status",
            headers=_auth(_mint(private_pem, jti="ops", iat=now - 100)),
        )
        assert r.status_code == 401 and "scope" in r.json()["detail"]
        # A workload-owner token minted before the placement: fenced.
        r = await client.get(
            "/provision/status",
            headers=_auth(
                _mint(private_pem, jti="pre", iat=now - 600, config_id="config-1")
            ),
        )
        assert r.status_code == 401 and "predates" in r.json()["detail"]
        # A token bound to another workload: not the placed one.
        r = await client.get(
            "/provision/status",
            headers=_auth(
                _mint(private_pem, jti="other", iat=now - 100, config_id="config-2")
            ),
        )
        assert r.status_code == 401
        # The bound token: the full payload (re-readable: the jti is not consumed).
        bound = _mint(private_pem, jti="bound", iat=now - 100, config_id="config-1")
        for _ in range(2):
            r = await client.get("/provision/status", headers=_auth(bound))
            assert r.status_code == 200, r.text
            assert set(r.json()) == PUBLIC_STATUS_KEYS | PLACEMENT_STATUS_KEYS
            assert r.json()["placed_config_id"] == "config-1"
        # A malformed bearer is refused, never treated as tokenless.
        r = await client.get("/provision/status", headers=_auth("not-a-token"))
        assert r.status_code == 401


@pytest.mark.asyncio
async def test_provision_status_token_fence_applies(tmp_path, keypair, wg):
    """A former renter's unspent token after its placement ended is refused on the idle map."""
    private_pem, public_pem = keypair
    config = _config(tmp_path)
    now = int(time.time())
    _placed(config, "cfg-A", placed_at=now - 600)
    unspent = _mint(private_pem, jti="a-unspent", iat=now - 300, config_id="cfg-A")
    async with _client(config, public_pem) as client:
        r = await client.get("/provision/status", headers=_auth(unspent))
        assert r.status_code == 200 and r.json()["placed_config_id"] == "cfg-A"
        _ready(config)  # the agent's stop cleared the placement
        r = await client.get("/provision/status", headers=_auth(unspent))
        # The fence checks the scope first: a workload_owner token on an idle map is refused as
        # a scope mismatch (guest_ops is the only scope an idle map admits).
        assert r.status_code == 401 and "scope" in r.json()["detail"]
        r = await client.get("/provision/status")
        assert r.status_code == 200 and set(r.json()) == PUBLIC_STATUS_KEYS


@pytest.mark.asyncio
async def test_provision_status_has_no_tokenless_placement_switch(
    tmp_path, keypair, wg, monkeypatch
):
    """The placement identifiers are never published tokenlessly, whatever the settings: the config
    has no such switch and a ``PROVISION_STATUS_TOKENLESS_PLACEMENT`` setting is ignored."""
    _private_pem, public_pem = keypair
    assert "status_tokenless_placement" not in ProvisionConfig.model_fields
    monkeypatch.setenv("PROVISION_STATUS_TOKENLESS_PLACEMENT", "true")
    config = _config(tmp_path, PROVISION_STATUS_TOKENLESS_PLACEMENT="true")
    assert not hasattr(config, "status_tokenless_placement")
    _placed(config, "config-1")
    async with _client(config, public_pem) as client:
        r = await client.get("/provision/status")
    assert r.status_code == 200
    assert set(r.json()) == PUBLIC_STATUS_KEYS
    assert not PLACEMENT_STATUS_KEYS & set(r.json())
    root = Path(__file__).resolve().parents[2]
    for relative in (
        "src/chutes-provision/chutes_provision/config.py",
        "src/chutes-provision/chutes_provision/service.py",
        "ansible/guest/roles/chutes-provision/files/provision.env",
    ):
        text = (root / relative).read_text(encoding="utf-8")
        assert "PROVISION_STATUS_TOKENLESS_PLACEMENT" not in text, relative


@pytest.mark.asyncio
async def test_provision_status_guest_ops_token_on_idle_map_returns_null_placement(
    tmp_path, keypair, wg, monkeypatch
):
    """The idle guest-login path (a boot-bound guest_ops token on an idle map) receives the full
    payload, with the four placement keys present and null."""
    private_pem, public_pem = keypair
    config = _config(tmp_path)
    _ready(config)
    monkeypatch.setattr(
        service, "_assert_guest_ops_binding", lambda _claims, _config: None
    )
    async with _client(config, public_pem) as client:
        r = await client.get(
            "/provision/status", headers=_auth(_mint(private_pem, jti="ops-idle"))
        )
    assert r.status_code == 200, r.text
    assert set(r.json()) == PUBLIC_STATUS_KEYS | PLACEMENT_STATUS_KEYS
    assert all(r.json()[key] is None for key in PLACEMENT_STATUS_KEYS)


@pytest.mark.asyncio
async def test_provision_status_workload_owner_token_on_idle_map_is_refused(
    tmp_path, keypair, wg
):
    private_pem, public_pem = keypair
    config = _config(tmp_path)
    _ready(config)
    async with _client(config, public_pem) as client:
        r = await client.get(
            "/provision/status",
            headers=_auth(_mint(private_pem, jti="owner-idle", config_id="cfg-X")),
        )
    assert r.status_code == 401
    # placement_rejection refuses the scope before the workload binding on an idle map.
    assert "does not authorize this access scope" in r.json()["detail"]


@pytest.mark.asyncio
async def test_provision_status_requires_a_ready_interface(tmp_path, keypair, wg):
    _private_pem, public_pem = keypair
    config = _config(tmp_path)
    PeerState(config.wg_peer_state_path).reset()  # interface not ready
    async with _client(config, public_pem) as client:
        r = await client.get("/provision/status")
    assert r.status_code == 503


def test_secret_name_rules():
    """/provision secret names accept a backslash; the workload-chosen owner-secret names
    additionally refuse one (the SDK's rule).
    """
    for name in ("jupyter_token", "a\\b"):
        assert service.valid_provision_secret_name(name)
        service.ProvisionRequest(secrets={name: "v"})
    for bad in ("", ".", "..", "a/b", ".hidden", "a\x00b", None, 3):
        assert not service.valid_provision_secret_name(bad), bad
        assert not service.valid_owner_secret_name(bad), bad
    assert service.valid_owner_secret_name("jupyter_token")
    assert not service.valid_owner_secret_name("a\\b")
    with pytest.raises(ValueError):
        service.ProvisionRequest(secrets={"../x": "v"})


# --- chutes-provision against a failing agent fence (the real fence_placement and flock over the
# fake `wg`, whose peer removals fail) ---


def _failing_agent_runner(fake, gate=None):
    """`wg show` lists the fake's peers (and lets the test interleave a request while the fence
    holds the lock); every `wg set ... remove` fails."""

    async def run(cmd):
        if cmd[:2] == ["wg", "show"]:
            listing = "".join(f"{pk}\n" for pk in fake.peers)
            if gate is not None:
                await gate()
            return 0, listing, ""
        if cmd[:2] == ["wg", "set"] and cmd[-1] == "remove":
            return 1, "", "Unable to modify interface: No such device"
        raise AssertionError(cmd)

    return run


@pytest.mark.asyncio
async def test_wg_peer_racing_a_failing_fence_blocks_then_sees_the_restored_map(
    tmp_path, keypair, wg, ops_boot
):
    """A /wg/peer issued between the fence's `wg show` and its failing `wg set` blocks on the
    flock, then proceeds against the restored, unstamped map; no stamped or torn state is ever
    visible."""
    private_pem, public_pem = keypair
    config = _config(tmp_path)
    _ready(config)
    state = PeerState(config.wg_peer_state_path)
    pending = {}
    async with _client(config, public_pem) as client:
        r = await client.post(
            "/wg/peer",
            json={"client_pubkey": PUBKEY_B},
            headers=_auth(_mint(private_pem, jti="j1")),
        )
        assert r.status_code == 200 and wg.peers == {PUBKEY_B: "10.66.0.2"}

        async def gate():
            pending["task"] = asyncio.create_task(
                client.post(
                    "/wg/peer",
                    json={"client_pubkey": PUBKEY_A},
                    headers=_auth(_mint(private_pem, jti="j2")),
                )
            )
            await asyncio.sleep(0.2)
            assert not pending["task"].done(), "peer add ran inside the fence"
            fd = os.open(state.lock_path, os.O_RDWR)
            try:
                with pytest.raises(BlockingIOError):
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            finally:
                os.close(fd)
            # The stamp is on disk while the fence works (stamp first) ...
            assert json.loads(state.path.read_text())["placed_config_id"] == "cfg-1"

        with pytest.raises(RuntimeError, match="placement fence failed"):
            await wg_peers.fence_placement(
                config.wg_peer_state_path,
                "wg0",
                "cfg-1",
                runner=_failing_agent_runner(wg, gate),
            )
        r = await pending["task"]
    # ... but the failed fence restored the pre-fence map: no stamp, B still there, A added.
    assert r.status_code == 200 and r.json()["overlay_client_ip"] == "10.66.0.3"
    doc = state.load()
    assert doc["placed_at"] is None and doc["placed_config_id"] is None
    assert set(doc["peers"]) == {PUBKEY_A, PUBKEY_B}
    assert wg.peers == {PUBKEY_B: "10.66.0.2", PUBKEY_A: "10.66.0.3"}
    # The lock is free again.
    fd = os.open(state.lock_path, os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


@pytest.mark.asyncio
async def test_pre_placement_token_after_a_failed_fence_is_still_governed_by_the_previous_stamp(
    tmp_path, keypair, wg
):
    """Workload cfg-A is placed (its owner's peer on wg0); cfg-B's fence fails, refused before any
    change because cfg-A's placement has not been torn down. The map keeps cfg-A's stamp and
    peer: a cfg-A token still passes, a cfg-B token and an unbound token are still refused."""
    private_pem, public_pem = keypair
    config = _config(tmp_path)
    placed_at = int(time.time()) - 600
    _placed(config, "cfg-A", placed_at=placed_at)
    async with _client(config, public_pem) as client:
        r = await client.post(
            "/wg/peer",
            json={"client_pubkey": PUBKEY_A},
            headers=_auth(_mint(private_pem, jti="a1", config_id="cfg-A")),
        )
        assert r.status_code == 200 and wg.peers == {PUBKEY_A: "10.66.0.2"}
        with pytest.raises(
            RuntimeError, match="previous WireGuard placement has not completed teardown"
        ):
            await wg_peers.fence_placement(
                config.wg_peer_state_path,
                "wg0",
                "cfg-B",
                runner=_failing_agent_runner(wg),
            )
        doc = PeerState(config.wg_peer_state_path).load()
        assert doc["placed_config_id"] == "cfg-A" and doc["placed_at"] == placed_at
        assert set(doc["peers"]) == {PUBKEY_A} and wg.peers == {PUBKEY_A: "10.66.0.2"}
        r = await client.post(
            "/wg/peer",
            json={"client_pubkey": PUBKEY_A},
            headers=_auth(_mint(private_pem, jti="a2", config_id="cfg-A")),
        )
        assert r.status_code == 200 and r.json()["overlay_client_ip"] == "10.66.0.2"
        r = await client.post(
            "/wg/peer",
            json={"client_pubkey": PUBKEY_B},
            headers=_auth(_mint(private_pem, jti="b1", config_id="cfg-B")),
        )
        assert r.status_code == 401
        assert (
            r.json()["detail"]
            == "provisioning token is not bound to the placed workload"
        )
        r = await client.post(
            "/wg/peer",
            json={"client_pubkey": PUBKEY_B},
            headers=_auth(_mint(private_pem, jti="u1")),
        )
        assert r.status_code == 401 and r.json()["detail"] == _WRONG_SCOPE
    assert PUBKEY_B not in wg.peers


# --- /provision is one locked section (fence -> sentinel -> jti -> writes -> sentinel) ---


@pytest.fixture
def guest_home(tmp_path, monkeypatch):
    """The guest login account's home under tmp_path (the real _write_authorized_key runs)."""
    home = tmp_path / "home" / "chutes"
    home.mkdir(parents=True)
    monkeypatch.setattr(
        service.pwd,
        "getpwnam",
        lambda _user: types.SimpleNamespace(
            pw_dir=str(home), pw_uid=os.getuid(), pw_gid=os.getgid()
        ),
    )
    return home


def _placed_key_path(config, config_id):
    """Where a provision for the placed workload lands the owner's key (the owner store)."""
    return Path(config.owner_store_root) / config_id / "authorized_keys"


def _lock_is_held(state):
    fd = os.open(state.lock_path, os.O_RDWR)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(fd, fcntl.LOCK_UN)
        return False
    finally:
        os.close(fd)


def _fence_in_thread(config, fake, config_id):
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        return pool.submit(
            lambda: asyncio.run(
                wg_peers.fence_placement(
                    config.wg_peer_state_path,
                    "wg0",
                    config_id,
                    runner=_agent_runner(fake),
                )
            )
        ).result()


def _after_the_unlocked_check(monkeypatch, action):
    """Run ``action`` once, right after /provision's unlocked token check (its first,
    non-consuming verification) and before its locked section takes the peer-map lock: the
    agent's fence completes there, in its own thread, as the separate chutes-agent process
    would. Returns the list that receives ``action``'s result."""
    real_verify = service.verify_provision_token
    results = []

    def verify(token, *args, consume=True, **kwargs):
        claims = real_verify(token, *args, consume=consume, **kwargs)
        if not consume and not results:
            results.append(action())
        return claims

    monkeypatch.setattr(service, "verify_provision_token", verify)
    return results


@pytest.mark.asyncio
async def test_provision_racing_the_fence_is_refused_under_the_lock(
    tmp_path, keypair, wg, guest_home, monkeypatch, ops_boot
):
    """Interleaving: an idle guest's guest_ops token passes the unlocked token check; the real
    agent fence for cfg-1 lands before the request's locked section. The locked section re-runs
    the fence on the stamped map, which refuses the guest_ops scope: 401, no guest-account write,
    no key in cfg-1's dir, no sentinel, jti not consumed. The renter's cfg-1-bound token then
    provisions normally.
    """
    private_pem, public_pem = keypair
    config = _config(tmp_path)
    _ready(config)
    now = int(time.time())
    stale = _mint(private_pem, jti="stale", iat=now - 300)

    def fence_lands():
        landed = _fence_in_thread(config, wg, "cfg-1")
        _owner_store(config, "cfg-1")  # the agent's preflight creates it under the lock
        return landed

    landed = _after_the_unlocked_check(monkeypatch, fence_lands)
    renter_key = _ssh_pubkey("renter")
    async with _client(config, public_pem) as client:
        r = await client.post(
            "/provision",
            json={"ssh_authorized_key": _ssh_pubkey("stale-miner")},
            headers=_auth(stale),
        )
        assert landed == [True]
        assert r.status_code == 401
        assert r.json()["detail"] == _WRONG_SCOPE
        assert ops_boot == []  # refused by the fence before the boot binding
        assert not (guest_home / ".ssh" / "authorized_keys").exists()
        assert (
            _placed_key_path(config, "cfg-1").read_bytes() == b""
        )  # the store stays empty
        assert not service._owner_store_provisioned(config.owner_store_root, "cfg-1")
        assert not Path(config.sentinel_path).exists()
        assert "stale" not in _consumed(config)
        r = await client.post(
            "/provision",
            json={"ssh_authorized_key": renter_key},
            headers=_auth(
                _mint(private_pem, jti="renter", iat=now + 1, config_id="cfg-1")
            ),
        )
        assert r.status_code == 200, r.text
        assert landed == [True]  # the fence landed once
        assert (
            _placed_key_path(config, "cfg-1").read_text()
            == _canonical(renter_key) + "\n"
        )
        assert "renter" in _consumed(config)
        # Only the placed store received the key; the guest account and the sentinel are
        # untouched by a placed owner.
        others = [
            p
            for p in Path(config.owner_store_root).glob("*/authorized_keys")
            if p != _placed_key_path(config, "cfg-1")
        ]
        assert others == []
        assert not (guest_home / ".ssh").exists()
        assert not Path(config.sentinel_path).exists()


@pytest.mark.asyncio
async def test_previous_renter_token_racing_a_new_placement_is_refused(
    tmp_path, keypair, wg, guest_home, monkeypatch
):
    """Reusable guest: workload cfg-A stopped (map idle); A's owner still holds a token
    bound to cfg-A and provisions while cfg-B is placed (the fence lands between the request's
    unlocked token check and its locked section). 401 'not bound', nothing written, jti kept."""
    private_pem, public_pem = keypair
    config = _config(tmp_path)
    _ready(config)
    now = int(time.time())
    # Minted inside the leeway of cfg-B's stamp, so the refusal is the binding, not the iat.
    stale = _mint(private_pem, jti="a-old", iat=now, config_id="cfg-A")
    landed = _after_the_unlocked_check(
        monkeypatch, lambda: _fence_in_thread(config, wg, "cfg-B")
    )
    async with _client(config, public_pem) as client:
        r = await client.post(
            "/provision",
            json={"ssh_authorized_key": _ssh_pubkey("owner-a")},
            headers=_auth(stale),
        )
    assert landed == [True]
    assert r.status_code == 401
    assert (
        r.json()["detail"] == "provisioning token is not bound to the placed workload"
    )
    assert not (guest_home / ".ssh").exists()
    assert not list(Path(config.owner_secrets_root).glob("*/authorized_keys"))
    assert not list(Path(config.owner_store_root).glob("*/.provisioned"))
    assert not Path(config.sentinel_path).exists()
    assert "a-old" not in _consumed(config)


@pytest.mark.asyncio
async def test_provision_waits_for_the_agent_fence_and_never_writes_into_the_new_placement(
    tmp_path, keypair, wg, guest_home, ops_boot
):
    """LOCK_NB variant: a /provision issued while fence_placement is mid-`wg show` (holding the
    flock) blocks (the task is not done and LOCK_EX|LOCK_NB from another descriptor fails), then
    completes with 401 once the fence has stamped the map."""
    private_pem, public_pem = keypair
    config = _config(tmp_path)
    state = PeerState(config.wg_peer_state_path)
    state.reset(interface_ready=True)
    stale = _mint(private_pem, jti="stale", iat=int(time.time()) - 300)
    pending = {}
    async with _client(config, public_pem) as client:

        async def run(cmd):
            if cmd[:2] == ["wg", "show"]:
                pending["task"] = asyncio.create_task(
                    client.post(
                        "/provision",
                        json={"ssh_authorized_key": _ssh_pubkey("stale")},
                        headers=_auth(stale),
                    )
                )
                await asyncio.sleep(0.3)
                assert not pending["task"].done(), "provision ran inside the fence"
                assert _lock_is_held(state)
                return 0, "", ""
            if cmd[:2] == ["wg", "set"] or cmd == _SSH_ONLY_FLUSH:
                return 0, "", ""
            raise AssertionError(cmd)

        assert (
            await wg_peers.fence_placement(
                config.wg_peer_state_path, "wg0", "cfg-1", runner=run
            )
            is True
        )
        r = await pending["task"]
    assert r.status_code == 401 and r.json()["detail"] == _WRONG_SCOPE
    assert not (guest_home / ".ssh").exists()
    assert not Path(config.sentinel_path).exists()
    assert "stale" not in _consumed(config)
    assert not _lock_is_held(state)


@pytest.mark.asyncio
async def test_provision_holds_the_peer_map_lock_across_its_writes(
    tmp_path, keypair, wg, guest_home, monkeypatch, ops_boot
):
    """Positive paths: every write and the sentinel run while the flock is held (LOCK_NB fails).
    Placed map + bound token -> the owner store write only (fenced map's config_id); idle map ->
    guest account, secrets and the sentinel."""
    private_pem, public_pem = keypair
    config = _config(tmp_path)
    state = _placed(config, "cfg-1")
    observed = {}
    for name in ("_write_authorized_key", "_write_secrets", "_write_sentinel"):
        real = getattr(service, name)

        def wrapped(*args, _real=real, _name=name, **kwargs):
            observed[_name] = _lock_is_held(state)
            return _real(*args, **kwargs)

        monkeypatch.setattr(service, name, wrapped)
    real_store_write = service._write_owner_store_key

    def store_write(pubkey, root, placed_config_id):
        observed["_write_owner_store_key"] = (_lock_is_held(state), placed_config_id)
        return real_store_write(pubkey, root, placed_config_id)

    monkeypatch.setattr(service, "_write_owner_store_key", store_write)
    owner_key, idle_key = _ssh_pubkey("owner"), _ssh_pubkey("idle")
    async with _client(config, public_pem) as client:
        r = await client.post(
            "/provision",
            json={"ssh_authorized_key": owner_key},
            headers=_auth(_mint(private_pem, config_id="cfg-1")),
        )
        assert r.status_code == 200, r.text
        assert observed == {"_write_owner_store_key": (True, "cfg-1")}
        assert (
            _placed_key_path(config, "cfg-1").read_text()
            == _canonical(owner_key) + "\n"
        )
        assert r.json()["placed_config_id"] == "cfg-1"
        assert not _lock_is_held(state)
        # Idle path.
        observed.clear()
        state.reset(interface_ready=True)
        r = await client.post(
            "/provision",
            json={
                "ssh_authorized_key": idle_key,
                "secrets": {"tok": "v"},
            },
            headers=_auth(_mint(private_pem, jti="idle")),
        )
    assert r.status_code == 200, r.text
    assert observed == {
        "_write_authorized_key": True,
        "_write_secrets": True,
        "_write_sentinel": True,
    }
    assert (guest_home / ".ssh" / "authorized_keys").read_text() == _canonical(
        idle_key
    ) + "\n"
    assert r.json()["placed_config_id"] is None
    assert ops_boot == ["idle"]
    assert not _lock_is_held(state)


@pytest.mark.asyncio
async def test_provision_fence_refusal_does_not_consume_the_jti(
    tmp_path, keypair, wg, guest_home, ops_boot
):
    """401 under a stamped map burns nothing: after the agent clears the placement
    (flush_all clear_placement=True with the placement's identity, i.e. stop) the same token is
    accepted."""
    private_pem, public_pem = keypair
    config = _config(tmp_path)
    now = int(time.time())
    _placed(config, "cfg-1", placed_at=now)
    token = _mint(private_pem, jti="keep", iat=now - 300)
    key = _ssh_pubkey("idle")
    async with _client(config, public_pem) as client:
        r = await client.post(
            "/provision",
            json={"ssh_authorized_key": key},
            headers=_auth(token),
        )
        assert r.status_code == 401 and r.json()["detail"] == _WRONG_SCOPE
        assert "keep" not in _consumed(config)
        assert not Path(config.sentinel_path).exists()
        await wg_peers.flush_all(
            "wg0",
            config.wg_peer_state_path,
            clear_placement=True,
            runner=_agent_runner(wg),
            expected_config_id="cfg-1",
        )
        r = await client.post(
            "/provision",
            json={"ssh_authorized_key": key},
            headers=_auth(token),
        )
        assert r.status_code == 200, r.text
        assert "keep" in _consumed(config)
        assert (
            guest_home / ".ssh" / "authorized_keys"
        ).read_text() == _canonical(key) + "\n"
        assert Path(config.sentinel_path).exists()


@pytest.mark.asyncio
async def test_provision_write_failure_leaves_no_sentinel_and_releases_the_lock(
    tmp_path, keypair, wg, guest_home, monkeypatch, ops_boot
):
    """Fail-closed negative: a write inside the section raises OSError -> 500, no sentinel,
    no placed-dir key, and the next request acquires the lock (no leak)."""
    private_pem, public_pem = keypair
    config = _config(tmp_path)
    state = PeerState(config.wg_peer_state_path)
    state.reset(interface_ready=True)

    def boom(_dir, _secrets):
        raise OSError("disk full")

    monkeypatch.setattr(service, "_write_secrets", boom)
    async with _client(config, public_pem) as client:
        r = await client.post(
            "/provision",
            json={
                "ssh_authorized_key": _ssh_pubkey("idle"),
                "secrets": {"tok": "v"},
            },
            headers=_auth(_mint(private_pem, jti="w1")),
        )
        assert r.status_code == 500
        assert r.json()["detail"].startswith("provisioning write failed")
        assert not Path(config.sentinel_path).exists()
        assert not _lock_is_held(state)
        monkeypatch.setattr(service, "_write_secrets", lambda d, s: list(s))
        r = await client.post(
            "/provision",
            json={"secrets": {"tok": "v"}},
            headers=_auth(_mint(private_pem, jti="w2")),
        )
        assert r.status_code == 200, r.text
        assert Path(config.sentinel_path).exists()
        # Placed path: a missing owner store (the agent never created it) is a 500 too, with no
        # marker and no guest-account write.
        _placed(config, "cfg-1", store=False)
        r = await client.post(
            "/provision",
            json={"ssh_authorized_key": _ssh_pubkey("renter")},
            headers=_auth(_mint(private_pem, jti="w3", config_id="cfg-1")),
        )
        assert r.status_code == 500
        assert r.json()["detail"].startswith("provisioning write failed")
        assert not _placed_key_path(config, "cfg-1").exists()
        assert not service._owner_store_provisioned(config.owner_store_root, "cfg-1")
        assert not _lock_is_held(state)


@pytest.mark.asyncio
async def test_provision_does_not_block_the_event_loop_on_the_peer_map_lock(
    tmp_path, keypair, wg, guest_home, ops_boot
):
    """While an agent flush_all holds the flock and a /provision waits for it, GET /health
    still answers: the locked section runs in a worker thread, never on the event loop.
    """
    private_pem, public_pem = keypair
    config = _config(tmp_path)
    PeerState(config.wg_peer_state_path).reset(interface_ready=True)
    token = _mint(private_pem, jti="h1")
    seen = {}
    async with _client(config, public_pem) as client:

        async def run(cmd):
            if cmd[:2] == ["wg", "show"]:
                seen["provision"] = asyncio.create_task(
                    client.post(
                        "/provision",
                        json={"ssh_authorized_key": _ssh_pubkey("owner")},
                        headers=_auth(token),
                    )
                )
                await asyncio.sleep(0.2)
                assert not seen["provision"].done()
                health = await asyncio.wait_for(client.get("/health"), timeout=5)
                seen["health"] = health.status_code
                return 0, "", ""
            if cmd == _SSH_ONLY_FLUSH:
                return 0, "", ""
            raise AssertionError(cmd)

        await wg_peers.flush_all(
            "wg0", config.wg_peer_state_path, clear_placement=True, runner=run
        )
        r = await seen["provision"]
    assert seen["health"] == 200
    assert r.status_code == 200, r.text


# --- A placed workload's owner reaches only its container; the guest login is for idle guests ---


@pytest.mark.asyncio
async def test_placed_workload_provision_writes_only_the_placement_store_and_never_the_guest_account(
    tmp_path, keypair, wg, guest_home
):
    private_pem, public_pem = keypair
    config = _config(tmp_path)
    _placed(config, "config-1")
    tenant_key = _ssh_pubkey("tenant-one")
    async with _client(config, public_pem) as client:
        r = await client.post(
            "/provision",
            json={"ssh_authorized_key": tenant_key},
            headers=_auth(_mint(private_pem, jti="t1", config_id="config-1")),
        )
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["authorized_keys"] == str(_placed_key_path(config, "config-1"))
        assert body["placed_config_id"] == "config-1" and body["reprovision"] is False
        assert "jobssh_authorized_keys" not in body
        assert (
            _placed_key_path(config, "config-1").read_text()
            == _canonical(tenant_key) + "\n"
        )
        assert not (guest_home / ".ssh").exists()  # no guest root for a placed owner
        assert not Path(
            config.sentinel_path
        ).exists()  # the per-boot sentinel is untouched
        assert not Path(config.secrets_dir).exists()
        assert service._owner_store_provisioned(config.owner_store_root, "config-1")
        # The bridge dir received nothing from root (the store is mounted over it read-only).
        assert not (
            Path(config.owner_secrets_root) / "config-1" / "authorized_keys"
        ).exists()
        # One-shot per placement: a second provision for the same placement is 409 (measured
        # default), like the guest-account path.
        r = await client.post(
            "/provision",
            json={"ssh_authorized_key": _ssh_pubkey("again")},
            headers=_auth(_mint(private_pem, jti="t1b", config_id="config-1")),
        )
        assert r.status_code == 409
        assert (
            _placed_key_path(config, "config-1").read_text()
            == _canonical(tenant_key) + "\n"
        )


@pytest.mark.asyncio
async def test_second_tenant_on_the_same_boot_provisions_after_reassignment(
    tmp_path, keypair, wg, guest_home
):
    """Cross-tenant isolation: tenant 1 provisions config-1; the agent stops it (peers and
    placement cleared, its store removed) and places config-2; tenant 2's bound token gets 200
    (no 409), its store holds only its key, config-1's store is gone, the guest account was
    never written."""
    private_pem, public_pem = keypair
    config = _config(tmp_path)
    _placed(config, "config-1")
    tenant_one, tenant_two = _ssh_pubkey("tenant-one"), _ssh_pubkey("tenant-two")
    async with _client(config, public_pem) as client:
        r = await client.post(
            "/provision",
            json={"ssh_authorized_key": tenant_one},
            headers=_auth(_mint(private_pem, jti="t1", config_id="config-1")),
        )
        assert r.status_code == 200, r.text
        # stop(): flush + clear placement (with the placement's identity), and the runner
        # removes config-1's store.
        await wg_peers.flush_all(
            "wg0",
            config.wg_peer_state_path,
            clear_placement=True,
            runner=_agent_runner(wg),
            expected_config_id="config-1",
        )
        import shutil

        shutil.rmtree(Path(config.owner_store_root) / "config-1")
        r = await client.get("/provision/status")
        assert (
            r.json()["provisioned"] is False
        )  # idle again: nothing provisioned this boot
        _placed(config, "config-2")
        r = await client.get("/provision/status")
        assert r.json()["provisioned"] is False  # config-2's store is unprovisioned
        r = await client.post(
            "/provision",
            json={"ssh_authorized_key": tenant_two},
            headers=_auth(_mint(private_pem, jti="t2", config_id="config-2")),
        )
        assert r.status_code == 200, r.text
        assert (
            _placed_key_path(config, "config-2").read_text()
            == _canonical(tenant_two) + "\n"
        )
        assert not (Path(config.owner_store_root) / "config-1").exists()
        assert sorted(p.name for p in Path(config.owner_store_root).iterdir()) == [
            "config-2"
        ]
        assert not (guest_home / ".ssh").exists()
        assert not Path(config.sentinel_path).exists()
        r = await client.get("/provision/status")
        assert r.json()["provisioned"] is True
        # tenant 1's token (bound to config-1) is refused on config-2's placement.
        r = await client.post(
            "/provision",
            json={"ssh_authorized_key": tenant_one},
            headers=_auth(_mint(private_pem, jti="t1-again", config_id="config-1")),
        )
        assert r.status_code == 401
        assert (
            r.json()["detail"]
            == "provisioning token is not bound to the placed workload"
        )
        assert (
            _placed_key_path(config, "config-2").read_text()
            == _canonical(tenant_two) + "\n"
        )


@pytest.mark.asyncio
async def test_placed_workload_provision_rejects_guest_secrets(
    tmp_path, keypair, wg, guest_home
):
    private_pem, public_pem = keypair
    config = _config(tmp_path)
    _placed(config, "config-1")
    async with _client(config, public_pem) as client:
        for body in (
            {"ssh_authorized_key": _ssh_pubkey("t"), "secrets": {"tok": "v"}},
            {"secrets": {"tok": "v"}},
        ):
            r = await client.post(
                "/provision",
                json=body,
                headers=_auth(_mint(private_pem, jti="s1", config_id="config-1")),
            )
            assert r.status_code == 400
            assert (
                r.json()["detail"]
                == "guest secrets are not available for a placed workload"
            )
    assert "s1" not in _consumed(config)
    assert _placed_key_path(config, "config-1").read_bytes() == b""
    assert not Path(config.secrets_dir).exists()
    assert not (guest_home / ".ssh").exists()
    assert not Path(config.sentinel_path).exists()


@pytest.mark.asyncio
async def test_idle_td_provision_keeps_the_guest_account_path_and_global_sentinel(
    tmp_path, keypair, wg, guest_home, ops_boot
):
    """A guest_ops provision on an idle guest (the maintenance login): the guest account
    key (set, not append), the secrets in the service's secrets dir, the per-boot sentinel, 409
    afterwards (measured default), status.provisioned true; no owner store is touched."""
    private_pem, public_pem = keypair
    config = _config(tmp_path)
    assert config.allow_reprovision is False
    PeerState(config.wg_peer_state_path).reset(interface_ready=True)
    owner_key = _ssh_pubkey("owner")
    async with _client(config, public_pem) as client:
        r = await client.post(
            "/provision",
            json={
                "ssh_authorized_key": owner_key,
                "secrets": {"tok": "v"},
            },
            headers=_auth(_mint(private_pem, jti="i1")),
        )
        assert r.status_code == 200, r.text
        assert ops_boot == ["i1"]
        body = r.json()
        assert body["authorized_keys"] == str(guest_home / ".ssh" / "authorized_keys")
        assert body["secrets"] == ["tok"] and body["placed_config_id"] is None
        assert (
            guest_home / ".ssh" / "authorized_keys"
        ).read_text() == _canonical(owner_key) + "\n"
        assert (Path(config.secrets_dir) / "tok").read_text() == "v"
        assert Path(config.sentinel_path).exists()
        assert not Path(config.owner_store_root).exists()
        assert (await client.get("/provision/status")).json()["provisioned"] is True
        r = await client.post(
            "/provision",
            json={"ssh_authorized_key": _ssh_pubkey("other")},
            headers=_auth(_mint(private_pem, jti="i2")),
        )
        assert r.status_code == 409 and "one-shot" in r.json()["detail"]
        assert (
            guest_home / ".ssh" / "authorized_keys"
        ).read_text() == _canonical(owner_key) + "\n"


@pytest.mark.asyncio
async def test_provision_status_reports_the_placement_marker_when_placed(
    tmp_path, keypair, wg, guest_home
):
    """The SDK skips /provision when status.provisioned is true, so for a placed workload that is
    the per-placement marker: a stale per-boot sentinel does not lock the placed owner out, and
    the placed owner's provision never sets the sentinel.
    """
    private_pem, public_pem = keypair
    config = _config(tmp_path)
    Path(config.sentinel_path).write_text("provisioned at 1\n")
    _placed(config, "config-1")
    async with _client(config, public_pem) as client:
        assert (await client.get("/provision/status")).json()["provisioned"] is False
        r = await client.post(
            "/provision",
            json={"ssh_authorized_key": _ssh_pubkey("renter")},
            headers=_auth(_mint(private_pem, jti="p1", config_id="config-1")),
        )
        assert r.status_code == 200, r.text
        assert (await client.get("/provision/status")).json()["provisioned"] is True
        PeerState(config.wg_peer_state_path).reset(interface_ready=True)
        assert (await client.get("/provision/status")).json()[
            "provisioned"
        ] is True  # sentinel


# --- a placement-bound token is refused on an idle map ---------------
# A placement-bound token is a workload_owner token (a guest_ops token naming a workload fails
# verification), so on an idle map ``placement_rejection`` refuses it for its scope.


def _boot_taint(config):
    """The agent's taint check as `_deploy_one`/agent start run it (the `guest_home` fixture
    patches `pwd.getpwnam`, which the runner shares)."""
    from chutes_agent.runner import provisioned_boot_reason

    return provisioned_boot_reason(config.sentinel_path, config.ssh_user)


@pytest.mark.asyncio
async def test_placement_bound_token_is_refused_on_an_idle_map(
    tmp_path, keypair, wg, guest_home
):
    """A former renter's unspent placement-bound token on an idle map is refused by /provision,
    /wg/peer and /provision/owner-secrets: nothing is written and the jti is not burnt."""
    private_pem, public_pem = keypair
    config = _config(tmp_path)
    state = PeerState(config.wg_peer_state_path)
    idle = _ready(config)
    now = int(time.time())
    stale = _mint(private_pem, jti="renterA-unspent", iat=now - 600, config_id="cfg-A")
    key = _ssh_pubkey("former-renter")
    async with _client(config, public_pem) as client:
        r = await client.post(
            "/provision",
            json={"ssh_authorized_key": key},
            headers=_auth(stale),
        )
        assert r.status_code == 401 and r.json()["detail"] == _WRONG_SCOPE
        assert not (guest_home / ".ssh").exists()
        assert not Path(config.sentinel_path).exists()
        assert not Path(config.owner_store_root).exists()
        assert not Path(config.secrets_dir).exists()
        assert _boot_taint(config) is None
        assert "renterA-unspent" not in _consumed(config)
        r = await client.post(
            "/wg/peer", json={"client_pubkey": PUBKEY_A}, headers=_auth(stale)
        )
        assert r.status_code == 401 and r.json()["detail"] == _WRONG_SCOPE
        assert wg.peers == {}
        r = await client.get("/provision/owner-secrets", headers=_auth(stale))
        assert r.status_code == 401 and r.json()["detail"] == _WRONG_SCOPE
        assert (await client.get("/provision/status")).json()["provisioned"] is False
        # Fail closed on a malformed claim (refused by the token check itself), and on a fresh
        # bound token (the iat is irrelevant).
        for token, refusal in (
            (
                _mint(private_pem, jti="shape", iat=now, config_id=3),
                "workload-owner token has no valid placement identity",
            ),
            (_mint(private_pem, jti="fresh", iat=now, config_id="cfg-A"), _WRONG_SCOPE),
        ):
            r = await client.post(
                "/provision",
                json={"ssh_authorized_key": key},
                headers=_auth(token),
            )
            assert r.status_code == 401 and r.json()["detail"] == refusal
            r = await client.post(
                "/wg/peer", json={"client_pubkey": PUBKEY_A}, headers=_auth(token)
            )
            assert r.status_code == 401 and r.json()["detail"] == refusal
    assert state.load() == idle
    assert wg.peers == {} and not (guest_home / ".ssh").exists()
    assert not Path(config.sentinel_path).exists() and _boot_taint(config) is None
    assert _consumed(config) == {}


@pytest.mark.asyncio
async def test_former_renter_token_is_refused_after_its_placement_stopped(
    tmp_path, keypair, wg, guest_home
):
    """End to end on one live app: the token a renter minted during a placement and did not spend
    is refused everywhere once the agent's stop clears the placement, and by a later placement."""
    private_pem, public_pem = keypair
    config = _config(tmp_path)
    now = int(time.time())
    _placed(config, "cfg-A", placed_at=now - 600)
    # Minted during the placement (after the stamp), never spent.
    unspent = _mint(private_pem, jti="a-unspent", iat=now - 300, config_id="cfg-A")
    renter_a, renter_b = _ssh_pubkey("renter-a"), _ssh_pubkey("renter-b")
    async with _client(config, public_pem) as client:
        r = await client.post(
            "/provision",
            json={"ssh_authorized_key": renter_a},
            headers=_auth(_mint(private_pem, jti="a-spent", config_id="cfg-A")),
        )
        assert r.status_code == 200 and r.json()["placed_config_id"] == "cfg-A"
        r = await client.post(
            "/wg/peer", json={"client_pubkey": PUBKEY_A}, headers=_auth(unspent)
        )
        assert r.status_code == 200 and wg.peers == {PUBKEY_A: "10.66.0.2"}

        # stop_instance: the agent flushes the peers and clears the placement it names.
        assert (
            await wg_peers.flush_all(
                "wg0",
                config.wg_peer_state_path,
                clear_placement=True,
                runner=_agent_runner(wg),
                expected_config_id="cfg-A",
            )
            == 1
        )
        assert wg.peers == {}
        doc = PeerState(config.wg_peer_state_path).load()
        assert doc["placed_config_id"] is None and doc["peers"] == {}
        # ... and removes the placement's owner store with the bridge dir (runner.stop()).
        store = Path(config.owner_store_root) / "cfg-A"
        for name in (".provisioned", "authorized_keys"):
            (store / name).unlink()
        store.rmdir()

        for method, path, body in (
            ("POST", "/provision", {"ssh_authorized_key": renter_a}),
            ("POST", "/wg/peer", {"client_pubkey": PUBKEY_A}),
            ("GET", "/provision/owner-secrets", None),
        ):
            r = await client.request(method, path, json=body, headers=_auth(unspent))
            assert r.status_code == 401, (path, r.text)
            assert r.json()["detail"] == _WRONG_SCOPE
        assert wg.peers == {} and PeerState(config.wg_peer_state_path).load() == doc
        assert not (guest_home / ".ssh").exists()
        assert not Path(config.sentinel_path).exists()
        assert _boot_taint(config) is None
        assert "a-unspent" not in _consumed(config)
        assert not list(Path(config.owner_store_root).glob("*/.provisioned"))

        # The next tenant: A's token is refused on the placed map too (minted before B's stamp,
        # so the iat fence fires first; a fresh cfg-A token would be 'not bound'), and B's token
        # provisions B's store only.
        _placed(config, "cfg-B")
        r = await client.post(
            "/provision",
            json={"ssh_authorized_key": renter_a},
            headers=_auth(unspent),
        )
        assert r.status_code == 401
        assert r.json()["detail"] == "provisioning token predates workload placement"
        r = await client.post(
            "/provision",
            json={"ssh_authorized_key": renter_a},
            headers=_auth(_mint(private_pem, jti="a-fresh", config_id="cfg-A")),
        )
        assert r.status_code == 401
        assert (
            r.json()["detail"]
            == "provisioning token is not bound to the placed workload"
        )
        r = await client.post(
            "/provision",
            json={"ssh_authorized_key": renter_b},
            headers=_auth(_mint(private_pem, jti="b1", config_id="cfg-B")),
        )
        assert r.status_code == 200, r.text
        assert (
            _placed_key_path(config, "cfg-B").read_text()
            == _canonical(renter_b) + "\n"
        )
        assert not (guest_home / ".ssh").exists()
        assert not Path(config.sentinel_path).exists()


@pytest.mark.asyncio
async def test_idle_ops_token_without_a_claim_keeps_the_guest_login_path(
    tmp_path, keypair, wg, guest_home, ops_boot
):
    """An idle guest's guest_ops token (no config_id claim: only a workload_owner token carries
    one), bound to this boot, still takes the guest-login path on the same idle map that refuses
    a bound token: /wg/peer adds the peer, /provision writes the guest account and the per-boot
    sentinel (the boot is then tainted)."""
    private_pem, public_pem = keypair
    config = _config(tmp_path)
    _ready(config)
    now = int(time.time())
    ops = _mint(private_pem, jti="miner-ops", iat=now - 600)
    key = _ssh_pubkey("miner-ops")
    async with _client(config, public_pem) as client:
        r = await client.post(
            "/wg/peer",
            json={"client_pubkey": PUBKEY_B},
            headers=_auth(_mint(private_pem, jti="miner-peer", iat=now - 600)),
        )
        assert r.status_code == 200 and wg.peers == {PUBKEY_B: "10.66.0.2"}
        r = await client.post(
            "/provision",
            json={"ssh_authorized_key": key},
            headers=_auth(ops),
        )
        assert r.status_code == 200, r.text
        assert set(ops_boot) == {"miner-peer", "miner-ops"}
        assert r.json()["placed_config_id"] is None
        assert (
            guest_home / ".ssh" / "authorized_keys"
        ).read_text() == _canonical(key) + "\n"
        assert Path(config.sentinel_path).exists()
        assert "miner-ops" in _consumed(config)
        assert _boot_taint(config) is not None
        assert not Path(config.owner_store_root).exists()
        # The discriminator is the token's scope: a bound (workload_owner) token on this very
        # map is refused.
        r = await client.post(
            "/wg/peer",
            json={"client_pubkey": PUBKEY_A},
            headers=_auth(_mint(private_pem, jti="bound", iat=now, config_id="cfg-A")),
        )
        assert r.status_code == 401 and r.json()["detail"] == _WRONG_SCOPE
        assert wg.peers == {PUBKEY_B: "10.66.0.2"}


# --- An image without the guest login account (PROVISION_GUEST_LOGIN=false) ---


@pytest.mark.asyncio
async def test_without_the_guest_login_every_guest_ops_token_is_refused(
    tmp_path, keypair, wg, guest_home, ops_boot
):
    """On an idle boot of an image without the guest login, a guest_ops token is refused (403) on
    every token route before its boot binding is checked: no key for the account, no WireGuard
    peer, no sentinel, its jti not consumed. The tokenless status still answers."""
    private_pem, public_pem = keypair
    config = _config(tmp_path, PROVISION_GUEST_LOGIN="false")
    assert config.guest_login is False
    _ready(config)
    token = _mint(private_pem, jti="ops-no-login")
    async with _client(config, public_pem) as client:
        provision = await client.post(
            "/provision",
            json={"ssh_authorized_key": _ssh_pubkey("operator")},
            headers=_auth(token),
        )
        peer = await client.post(
            "/wg/peer", json={"client_pubkey": PUBKEY_A}, headers=_auth(token)
        )
        status = await client.get("/provision/status", headers=_auth(token))
        secrets = await client.get("/provision/owner-secrets", headers=_auth(token))
        public = await client.get("/provision/status")
    for answer in (provision, peer, status, secrets):
        assert answer.status_code == 403, answer.text
        assert answer.json()["detail"] == service.GUEST_LOGIN_ABSENT
    assert public.status_code == 200 and public.json()["provisioned"] is False
    assert ops_boot == []
    assert not (guest_home / ".ssh").exists()
    assert wg.peers == {}
    assert PeerState(config.wg_peer_state_path).load()["peers"] == {}
    assert not Path(config.sentinel_path).exists()
    assert "ops-no-login" not in _consumed(config)


@pytest.mark.asyncio
async def test_without_the_guest_login_the_placed_owner_keeps_its_access(
    tmp_path, keypair, wg, guest_home
):
    """The owner's own access does not use the guest login: on the same image a workload_owner
    token for the placed workload provisions its job sshd's store and adds its peer."""
    private_pem, public_pem = keypair
    config = _config(tmp_path, PROVISION_GUEST_LOGIN="false")
    _placed(config, "cfg-1")
    key = _ssh_pubkey("renter")
    async with _client(config, public_pem) as client:
        provision = await client.post(
            "/provision",
            json={"ssh_authorized_key": key},
            headers=_auth(_mint(private_pem, jti="renter", config_id="cfg-1")),
        )
        peer = await client.post(
            "/wg/peer",
            json={"client_pubkey": PUBKEY_A},
            headers=_auth(_mint(private_pem, jti="renter-peer", config_id="cfg-1")),
        )
    assert provision.status_code == 200, provision.text
    assert _placed_key_path(config, "cfg-1").read_text() == _canonical(key) + "\n"
    assert peer.status_code == 200, peer.text
    assert wg.peers == {PUBKEY_A: "10.66.0.2"}
    assert not (guest_home / ".ssh").exists()
    assert not Path(config.sentinel_path).exists()


def test_the_guest_login_is_off_unless_the_image_bakes_it():
    """Fail-closed: without PROVISION_GUEST_LOGIN=true the service has no guest login. The role
    writes the image's guest_login on every image that is not workload-only, and installs the
    account only with it."""
    assert ProvisionConfig(CHUTES_SERVER_ID=SERVER_ID).guest_login is False
    assert ProvisionConfig(CHUTES_SERVER_ID=SERVER_ID, PROVISION_GUEST_LOGIN="true").guest_login
    import yaml

    tasks = yaml.safe_load(
        (
            Path(__file__).resolve().parents[2]
            / "ansible/guest/roles/chutes-provision/tasks/main.yml"
        ).read_text("utf-8")
    )
    (bake,) = [t for t in tasks if t.get("name") == "Bake whether the image carries the guest login"]
    line = bake["ansible.builtin.lineinfile"]
    assert line["path"] == "/etc/chutes-provision/provision.env"
    assert line["regexp"] == "^PROVISION_GUEST_LOGIN="
    assert line["line"] == (
        "PROVISION_GUEST_LOGIN={{ 'true' if guest_login | default(false) | bool else 'false' }}"
    )
    assert bake["when"] == "not (chutes_provision_workload_only | default(false) | bool)"
    (login,) = [t for t in tasks if t.get("ansible.builtin.include_tasks") == "guest-login.yml"]
    assert login["when"] == "guest_login | default(false) | bool"


@pytest.mark.asyncio
async def test_without_the_guest_login_a_guest_ops_token_on_a_placed_guest_is_refused(
    tmp_path, keypair, wg, guest_home, ops_boot
):
    """On a placed boot of such an image the fence refuses a guest_ops token for its scope (401)
    before anything else: no key, no peer, no sentinel, no consumed jti."""
    private_pem, public_pem = keypair
    config = _config(tmp_path, PROVISION_GUEST_LOGIN="false")
    _placed(config, "cfg-1")
    token = _mint(private_pem, jti="ops-placed")
    async with _client(config, public_pem) as client:
        provision = await client.post(
            "/provision",
            json={"ssh_authorized_key": _ssh_pubkey("operator")},
            headers=_auth(token),
        )
        peer = await client.post(
            "/wg/peer", json={"client_pubkey": PUBKEY_A}, headers=_auth(token)
        )
    for answer in (provision, peer):
        assert answer.status_code == 401, answer.text
        assert answer.json()["detail"] == _WRONG_SCOPE
    assert ops_boot == []
    assert not (guest_home / ".ssh").exists()
    assert _placed_key_path(config, "cfg-1").read_bytes() == b""
    assert wg.peers == {}
    assert not Path(config.sentinel_path).exists()
    assert "ops-placed" not in _consumed(config)


# --- runtime events (chutes-runtime-events/v1) ---------------------------------------------------


@pytest.fixture
def runtime_events(tmp_path, monkeypatch):
    """An image with runtime events whose agent initialized this boot's log over a fake RTMR3."""
    from chutes_guest_common import runtime_event_log
    from chutes_guest_common import runtime_events as rt

    from tests.unit.test_runtime_event_log import BOOT_RTMR3, FakeRegister, ready

    capability = tmp_path / "runtime-events.json"
    capability.write_text(json.dumps({"protocol": rt.PROTOCOL}))
    monkeypatch.setattr(runtime_event_log, "CAPABILITY_PATH", capability)
    boot = tmp_path / "boot_id"
    boot.write_text("boot-1\n")
    monkeypatch.setattr(runtime_event_log, "BOOT_ID_PATH", boot)
    backend = FakeRegister("rtmr3", BOOT_RTMR3)
    store = runtime_event_log.Store("rtmr3", backend=backend, state_dir=tmp_path / "events")
    store.initialize()
    store.extend(rt.AGENT_READY, ready())
    monkeypatch.setattr(
        runtime_event_log,
        "existing",
        lambda *a, **k: runtime_event_log.Store(
            "rtmr3", backend=backend, state_dir=tmp_path / "events"
        ),
    )
    return store, backend


@pytest.mark.asyncio
async def test_guest_ops_enters_the_runtime_register_before_the_key_is_written(
    tmp_path, keypair, wg, guest_home, ops_boot, runtime_events, monkeypatch
):
    """The guest-ops event is extended under the peer-map lock before the guest login's key is
    written: at the write the register already holds it, and a verifier refuses the boot."""
    from chutes_guest_common import runtime_events as rt

    store, backend = runtime_events
    seen = []
    original = service._write_authorized_key

    def write(user, key):
        seen.append(store.document()["events"][-1]["label"])
        return original(user, key)

    monkeypatch.setattr(service, "_write_authorized_key", write)
    private_pem, public_pem = keypair
    config = _config(tmp_path)
    _ready(config)
    key = _ssh_pubkey("operator")
    async with _client(config, public_pem) as client:
        r = await client.post(
            "/provision", json={"ssh_authorized_key": key}, headers=_auth(_mint(private_pem, jti="op-1"))
        )
    assert r.status_code == 200, r.text
    assert seen == [rt.GUEST_OPS]
    document = store.document()
    body = json.loads(base64.b64decode(document["events"][-1]["body_b64"]))
    assert body["jti_sha256"] == hashlib.sha256(b"op-1").hexdigest()
    # The key as /provision writes it (type and blob, the comment dropped).
    assert body["ssh_key_sha256"] == hashlib.sha256(_canonical(key).encode()).hexdigest()
    assert body["enrollment_generation"] == 1 and body["secrets"] is False
    with pytest.raises(rt.RuntimeEventsRefused) as refused:
        rt.verify_log(
            document,
            register="rtmr3",
            baseline=document["baseline"],
            quoted=backend.read().hex(),
        )
    assert refused.value.code == "guest_ops_seen"


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["register", "no-log"])
async def test_guest_ops_is_refused_when_the_register_does_not_take_it(
    tmp_path, keypair, wg, guest_home, ops_boot, runtime_events, monkeypatch, failure
):
    """No event, no write: a refusing register or a missing log answers 503 and leaves no key,
    secret or sentinel."""
    from chutes_guest_common import runtime_event_log

    store, backend = runtime_events
    if failure == "register":
        backend.fail = True
    else:
        def missing(*_a, **_k):
            raise runtime_event_log.RegisterError("no runtime event log exists this boot")

        monkeypatch.setattr(runtime_event_log, "existing", missing)
    private_pem, public_pem = keypair
    config = _config(tmp_path)
    _ready(config)
    async with _client(config, public_pem) as client:
        r = await client.post(
            "/provision",
            json={"ssh_authorized_key": _ssh_pubkey("operator")},
            headers=_auth(_mint(private_pem, jti="op-2")),
        )
    assert r.status_code == 503
    assert not (guest_home / ".ssh" / "authorized_keys").exists()
    assert not Path(config.sentinel_path).exists()
    assert len(store.document()["events"]) == 1


@pytest.mark.asyncio
async def test_a_placed_owners_provision_records_no_guest_ops(
    tmp_path, keypair, wg, runtime_events
):
    """Only the idle guest-login path is guest access; a placed owner's key adds no event."""
    store, _backend = runtime_events
    private_pem, public_pem = keypair
    config = _config(tmp_path)
    _placed(config, "cfg-A", placed_at=int(time.time()) - 60)
    async with _client(config, public_pem) as client:
        r = await client.post(
            "/provision",
            json={"ssh_authorized_key": _ssh_pubkey("renter")},
            headers=_auth(_mint(private_pem, jti="renter-1", config_id="cfg-A")),
        )
    assert r.status_code == 200, r.text
    assert len(store.document()["events"]) == 1
