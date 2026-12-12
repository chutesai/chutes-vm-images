"""The SSH-only gateway peer (a WireGuard peer that reaches only the placed job's sshd, TCP 2202)
and the guest-side reclaim.

src/chutes-provision, src/chutes-agent and src/chutes-guest-common are put on sys.path, so the file
runs without an install; chutes-provision's deps are skipped when absent
(``CHUTES_REQUIRE_PROVISION_TESTS``).
"""

import asyncio
import base64
import importlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
for _src in ("chutes-provision", "chutes-agent", "chutes-guest-common"):
    if str(_REPO / "src" / _src) not in sys.path:
        sys.path.insert(0, str(_REPO / "src" / _src))


def _require_or_skip(name: str):
    if os.environ.get("CHUTES_REQUIRE_PROVISION_TESTS") == "1":
        return importlib.import_module(name)
    return pytest.importorskip(name)


jwt = _require_or_skip("jwt")
httpx = _require_or_skip("httpx")
token_mod = _require_or_skip("chutes_provision.token")
service = _require_or_skip("chutes_provision.service")
ec = _require_or_skip("cryptography.hazmat.primitives.asymmetric.ec")
serialization = _require_or_skip("cryptography.hazmat.primitives.serialization")

from chutes_agent import wg_peers  # noqa: E402
from chutes_provision.config import ProvisionConfig  # noqa: E402
from chutes_guest_common import wg_peer_state  # noqa: E402
from chutes_guest_common.wg_peer_state import (  # noqa: E402
    PeerConflict,
    PeerState,
    PeerStateError,
    allocate,
    empty_state,
    expired_idle_peers,
)

SERVER_ID = "chute-gw1"
CONFIG_ID = "config-1"
KEY_A = base64.b64encode(b"\x0a" * 32).decode()
KEY_B = base64.b64encode(b"\x0b" * 32).decode()
KEY_C = base64.b64encode(b"\x0c" * 32).decode()
REFUSED = "an SSH-only gateway token cannot provision keys or read owner secrets"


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


def _mint(private_pem, *, jti="jti-1", ttl=900, iat=None, drop=(), **claims) -> str:
    """A workload-owner token for the placed job, as the Chutes validator mints it; ``overlay="ssh"`` for
    the SSH-only gateway token."""
    now = int(time.time()) if iat is None else iat
    payload = {
        "iss": "chutes",
        "iat": now,
        "exp": now + ttl,
        "purpose": "provision",
        "scope": "workload_owner",
        "server_id": SERVER_ID,
        "jti": jti,
        "config_id": CONFIG_ID,
    }
    payload.update(claims)
    for name in drop:
        payload.pop(name)
    return jwt.encode(payload, private_pem, algorithm="ES256")


def _auth(token):
    return {"Authorization": f"Bearer {token}"}


class FakeGuest:
    """`wg set/show` on the guest's WireGuard interface and `nft` on ssh_only_peers, in call order."""

    def __init__(self):
        self.peers = {}  # pubkey -> ip
        self.handshakes = {}
        self.ssh_only = set()
        self.calls = []
        self.nft_fail = False
        self.wg_set_fail = False
        self.wg_remove_fail = set()

    def set_peer(self, _config, pubkey, ip):
        self.calls.append(("wg-set", pubkey, ip))
        if self.wg_set_fail:
            raise subprocess.CalledProcessError(
                1, ["wg"], stderr="Unable to modify interface"
            )
        self.peers[pubkey] = ip

    def remove_peer(self, _config, pubkey):
        self.calls.append(("wg-remove", pubkey))
        if pubkey in self.wg_remove_fail:
            raise subprocess.CalledProcessError(
                1, ["wg"], stderr="Unable to modify interface"
            )
        self.peers.pop(pubkey, None)

    def show(self, _config, subcommand):
        if subcommand == "allowed-ips":
            return "".join(f"{pk}\t{ip}/32\n" for pk, ip in self.peers.items())
        if subcommand == "latest-handshakes":
            return "".join(f"{pk}\t{self.handshakes.get(pk, 0)}\n" for pk in self.peers)
        raise AssertionError(subcommand)

    def nft_add(self, ip):
        self.calls.append(("nft-add", ip))
        if self.nft_fail:
            raise subprocess.CalledProcessError(
                1, ["nft"], stderr="No such file or directory"
            )
        self.ssh_only.add(ip)

    def nft_remove(self, ip):
        self.calls.append(("nft-remove", ip))
        if self.nft_fail:
            raise subprocess.CalledProcessError(
                1, ["nft"], stderr="No such file or directory"
            )
        self.ssh_only.discard(ip)

    async def agent_run(self, cmd, **_):
        """The agent's runner: `wg show/set` and the set flush."""
        self.calls.append(tuple(cmd))
        if cmd[:2] == ["wg", "show"]:
            return 0, "".join(f"{pk}\n" for pk in self.peers), ""
        if cmd[:2] == ["wg", "set"] and cmd[-1] == "remove":
            if cmd[4] in self.wg_remove_fail:
                return 1, "", "Unable to modify interface"
            self.peers.pop(cmd[4], None)
            return 0, "", ""
        if cmd == ["nft", "flush", "set", "inet", "chutes_ingress", "ssh_only_peers"]:
            if self.nft_fail:
                return 1, "", "Error: No such file or directory"
            self.ssh_only = set()
            return 0, "", ""
        raise AssertionError(cmd)


@pytest.fixture
def guest(monkeypatch):
    fake = FakeGuest()
    monkeypatch.setattr(service, "_wg_set_peer", fake.set_peer)
    monkeypatch.setattr(service, "_wg_remove_peer", fake.remove_peer)
    monkeypatch.setattr(service, "_wg_show", fake.show)
    monkeypatch.setattr(service, "_nft_ssh_only_add", fake.nft_add)
    monkeypatch.setattr(service, "_nft_ssh_only_remove", fake.nft_remove)
    return fake


def _config(tmp_path, **extra):
    (tmp_path / "wg").mkdir(exist_ok=True)
    (tmp_path / "wg" / "public").write_text("SERVERPUB=\n")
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


def _place(config, peers=None, placed_at=None) -> PeerState:
    """The map as the agent's fence stamps it for the placed job, plus its bridge dir and store."""
    state = PeerState(config.wg_peer_state_path)
    state.save(
        {
            **empty_state(),
            "placed_at": int(time.time()) - 60 if placed_at is None else placed_at,
            "placed_config_id": CONFIG_ID,
            "interface_ready": True,
            "ssh_enabled": True,
            "peers": peers or {},
        }
    )
    (Path(config.owner_secrets_root) / CONFIG_ID / "owner-secrets").mkdir(
        parents=True, exist_ok=True
    )
    store = Path(config.owner_store_root) / CONFIG_ID
    store.mkdir(parents=True, exist_ok=True)
    (store / "authorized_keys").write_bytes(b"")
    os.chmod(store / "authorized_keys", 0o644)
    return state


def _client(config, public_pem):
    app = service.build_app(config, public_pem)
    return app, httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="https://test"
    )


def _ssh_pubkey():
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    public = Ed25519PrivateKey.generate().public_key()
    return public.public_bytes(
        serialization.Encoding.OpenSSH, serialization.PublicFormat.OpenSSH
    ).decode()


# --- the token claim ------------------------------------------------------------------------


def test_a_token_without_overlay_is_full_access_and_ssh_is_accepted(keypair):
    private_pem, public_pem = keypair
    full = token_mod.verify_provision_token(
        _mint(private_pem), public_pem, SERVER_ID, consume=False
    )
    assert "overlay" not in full
    ssh = token_mod.verify_provision_token(
        _mint(private_pem, overlay="ssh"), public_pem, SERVER_ID, consume=False
    )
    assert ssh["overlay"] == "ssh" and ssh["config_id"] == CONFIG_ID


@pytest.mark.parametrize("value", ["full", "", "SSH", None, 1, ["ssh"], {"ssh": True}])
def test_an_unknown_overlay_value_is_refused(keypair, value):
    private_pem, public_pem = keypair
    with pytest.raises(token_mod.TokenError, match="unknown overlay access"):
        token_mod.verify_provision_token(
            _mint(private_pem, overlay=value), public_pem, SERVER_ID, consume=False
        )


def test_an_ssh_overlay_is_refused_on_a_guest_ops_token(keypair):
    private_pem, public_pem = keypair
    token = _mint(
        private_pem,
        overlay="ssh",
        scope="guest_ops",
        ops_id="ops-1",
        cert_spki_sha256="0" * 64,
        enrollment_generation=1,
        drop=("config_id",),
    )
    with pytest.raises(token_mod.TokenError, match="must name a placed workload"):
        token_mod.verify_provision_token(token, public_pem, SERVER_ID, consume=False)


@pytest.mark.asyncio
async def test_an_unknown_overlay_is_401_at_every_route(tmp_path, keypair, guest):
    private_pem, public_pem = keypair
    config = _config(tmp_path)
    _place(config)
    token = _mint(private_pem, overlay="full")
    _app, client = _client(config, public_pem)
    async with client:
        for method, path, body in (
            ("POST", "/wg/peer", {"client_pubkey": KEY_A}),
            ("GET", "/provision/status", None),
            ("GET", "/provision/owner-secrets", None),
            ("POST", "/provision", {"ssh_authorized_key": _ssh_pubkey()}),
        ):
            r = await client.request(method, path, json=body, headers=_auth(token))
            assert r.status_code == 401, (path, r.text)
            assert r.json()["detail"] == "token names an unknown overlay access"
    assert guest.calls == []


# --- the status capability ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_status_names_the_gateway_peer_capability(tmp_path, keypair, guest):
    private_pem, public_pem = keypair
    config = _config(tmp_path)
    _place(config)
    _app, client = _client(config, public_pem)
    async with client:
        public = await client.get("/provision/status")
        full = await client.get("/provision/status", headers=_auth(_mint(private_pem)))
        ssh = await client.get(
            "/provision/status",
            headers=_auth(_mint(private_pem, jti="j2", overlay="ssh")),
        )
    for answer in (public, full, ssh):
        assert answer.status_code == 200, answer.text
        assert answer.json()["capabilities"] == ["gateway-peer/v1"]
    # The SSH-only token reads the status like any placed owner's token (the placement ids).
    assert ssh.json()["placed_config_id"] == CONFIG_ID
    assert ssh.json() == full.json()


@pytest.mark.asyncio
async def test_without_gateway_peers_the_capability_is_absent_and_ssh_peers_refused(
    tmp_path, keypair, guest
):
    """The owner-VM embedding (its own VM policy, no ssh_only_peers set) offers no SSH-only
    peer: no capability, and an SSH-only token is refused at /wg/peer before any change.
    """
    private_pem, public_pem = keypair
    config = _config(tmp_path, PROVISION_GATEWAY_PEER=False)
    _place(config)
    _app, client = _client(config, public_pem)
    async with client:
        status = await client.get("/provision/status")
        refused = await client.post(
            "/wg/peer",
            json={"client_pubkey": KEY_A},
            headers=_auth(_mint(private_pem, overlay="ssh")),
        )
        full = await client.post(
            "/wg/peer",
            json={"client_pubkey": KEY_B},
            headers=_auth(_mint(private_pem, jti="j2")),
        )
    assert status.json()["capabilities"] == []
    assert refused.status_code == 403
    assert refused.json()["detail"] == "this guest offers no SSH-only gateway peer"
    assert full.status_code == 200 and "overlay" not in full.json()
    assert guest.calls == [("wg-set", KEY_B, "10.66.0.2")]


def test_the_owner_vm_embedding_turns_gateway_peers_off():
    text = (
        _REPO / "src" / "chutes-vm-guest" / "chutes_vm_guest" / "service.py"
    ).read_text()
    start = text.index("def provisioning_app(self):")
    assert (
        "PROVISION_GATEWAY_PEER=False,"
        in text[start : text.index("build_app(config, key)", start)]
    )
    assert ProvisionConfig(CHUTES_SERVER_ID="x").gateway_peer_enabled is True


# --- /wg/peer -------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_an_ssh_token_adds_a_restricted_peer_before_wg_set(
    tmp_path, keypair, guest
):
    private_pem, public_pem = keypair
    config = _config(tmp_path)
    state = _place(config)
    token = _mint(private_pem, overlay="ssh")
    _app, client = _client(config, public_pem)
    async with client:
        r = await client.post(
            "/wg/peer", json={"client_pubkey": KEY_A}, headers=_auth(token)
        )
    assert r.status_code == 200, r.text
    assert r.json() == {
        "server_pubkey": "SERVERPUB=",
        "listen_port": 51820,
        "overlay_server_ip": "10.66.0.1",
        "overlay_cidr": "10.66.0.0/24",
        "overlay_client_ip": "10.66.0.2",
        "overlay": "ssh",
    }
    # The restriction is in place before the peer exists on the interface.
    assert guest.calls == [("nft-add", "10.66.0.2"), ("wg-set", KEY_A, "10.66.0.2")]
    assert guest.ssh_only == {"10.66.0.2"}
    entry = state.load()["peers"][KEY_A]
    assert entry["overlay"] == "ssh" and entry["ip"] == "10.66.0.2"
    assert entry["jti"] == "jti-1"


@pytest.mark.asyncio
async def test_a_full_peer_answer_and_entry_carry_no_overlay(tmp_path, keypair, guest):
    private_pem, public_pem = keypair
    config = _config(tmp_path)
    state = _place(config)
    _app, client = _client(config, public_pem)
    async with client:
        r = await client.post(
            "/wg/peer", json={"client_pubkey": KEY_A}, headers=_auth(_mint(private_pem))
        )
    assert r.status_code == 200
    assert set(r.json()) == {
        "server_pubkey",
        "listen_port",
        "overlay_server_ip",
        "overlay_cidr",
        "overlay_client_ip",
    }
    assert guest.calls == [("wg-set", KEY_A, "10.66.0.2")]
    assert set(state.load()["peers"][KEY_A]) == {"ip", "jti", "exp", "added_at"}


@pytest.mark.asyncio
@pytest.mark.parametrize("first", ["ssh", "full"])
async def test_a_key_re_presented_with_another_overlay_is_409(
    tmp_path, keypair, guest, first
):
    private_pem, public_pem = keypair
    config = _config(tmp_path)
    state = _place(config)
    ssh = {"overlay": "ssh"}
    first_claims, second_claims = (ssh, {}) if first == "ssh" else ({}, ssh)
    _app, client = _client(config, public_pem)
    async with client:
        r = await client.post(
            "/wg/peer",
            json={"client_pubkey": KEY_A},
            headers=_auth(_mint(private_pem, **first_claims)),
        )
        assert r.status_code == 200
        before = state.load()
        calls = list(guest.calls)
        r = await client.post(
            "/wg/peer",
            json={"client_pubkey": KEY_A},
            headers=_auth(_mint(private_pem, jti="jti-2", **second_claims)),
        )
    assert r.status_code == 409
    assert (
        r.json()["detail"]
        == "WireGuard peer is already bound to a different overlay access"
    )
    assert state.load() == before and guest.calls == calls


@pytest.mark.asyncio
async def test_a_fresh_ssh_token_extends_exp_and_keeps_the_address(
    tmp_path, keypair, guest
):
    private_pem, public_pem = keypair
    config = _config(tmp_path)
    state = _place(config)
    now = int(time.time())
    _app, client = _client(config, public_pem)
    async with client:
        first = await client.post(
            "/wg/peer",
            json={"client_pubkey": KEY_A},
            headers=_auth(_mint(private_pem, overlay="ssh", iat=now, ttl=900)),
        )
        second = await client.post(
            "/wg/peer",
            json={"client_pubkey": KEY_A},
            headers=_auth(
                _mint(private_pem, jti="jti-2", overlay="ssh", iat=now + 30, ttl=900)
            ),
        )
    assert (
        first.json()["overlay_client_ip"]
        == second.json()["overlay_client_ip"]
        == "10.66.0.2"
    )
    entry = state.load()["peers"][KEY_A]
    assert entry["exp"] == now + 930 and entry["jti"] == "jti-2"
    assert guest.peers == {KEY_A: "10.66.0.2"} and guest.ssh_only == {"10.66.0.2"}


@pytest.mark.asyncio
async def test_a_set_failure_never_adds_a_new_ssh_peer(tmp_path, keypair, guest):
    private_pem, public_pem = keypair
    config = _config(tmp_path)
    state = _place(config)
    guest.nft_fail = True
    _app, client = _client(config, public_pem)
    async with client:
        r = await client.post(
            "/wg/peer",
            json={"client_pubkey": KEY_A},
            headers=_auth(_mint(private_pem, overlay="ssh")),
        )
    assert r.status_code == 503
    assert r.json()["detail"] == "the SSH-only gateway peer could not be restricted"
    assert guest.peers == {} and ("wg-set", KEY_A, "10.66.0.2") not in guest.calls
    assert state.load()["peers"] == {}


@pytest.mark.asyncio
async def test_a_set_failure_removes_a_re_presented_ssh_peer_and_never_extends_it(
    tmp_path, keypair, guest
):
    private_pem, public_pem = keypair
    config = _config(tmp_path)
    state = _place(config)
    now = int(time.time())
    _app, client = _client(config, public_pem)
    async with client:
        r = await client.post(
            "/wg/peer",
            json={"client_pubkey": KEY_A},
            headers=_auth(_mint(private_pem, overlay="ssh", iat=now, ttl=900)),
        )
        assert r.status_code == 200
        guest.nft_fail = True
        r = await client.post(
            "/wg/peer",
            json={"client_pubkey": KEY_A},
            headers=_auth(
                # A later token (an SSH-only token lives at most 15 minutes).
                _mint(private_pem, jti="jti-2", overlay="ssh", iat=now + 30, ttl=900)
            ),
        )
    assert r.status_code == 503
    # Off the interface; the set could not be updated either, so the entry keeps the address
    # reserved with its old token, for the reclaim to finish at that exp.
    assert KEY_A not in guest.peers and ("wg-remove", KEY_A) in guest.calls
    entry = state.load()["peers"][KEY_A]
    assert entry["jti"] == "jti-1" and entry["exp"] == now + 900
    guest.nft_fail = False
    doc = state.load()
    doc["peers"][KEY_A]["exp"] = now - 1
    state.save(doc)
    app, client = _client(config, public_pem)
    async with client:
        assert await app.state.reclaim_wg_peers() == 1
    assert state.load()["peers"] == {} and guest.ssh_only == set()


@pytest.mark.asyncio
async def test_a_wg_set_failure_takes_the_new_address_out_of_the_set(
    tmp_path, keypair, guest
):
    private_pem, public_pem = keypair
    config = _config(tmp_path)
    state = _place(config)
    guest.wg_set_fail = True
    _app, client = _client(config, public_pem)
    async with client:
        r = await client.post(
            "/wg/peer",
            json={"client_pubkey": KEY_A},
            headers=_auth(_mint(private_pem, overlay="ssh")),
        )
    assert r.status_code == 500
    assert guest.calls == [
        ("nft-add", "10.66.0.2"),
        ("wg-set", KEY_A, "10.66.0.2"),
        ("nft-remove", "10.66.0.2"),
    ]
    assert guest.ssh_only == set() and state.load()["peers"] == {}


# --- the refusals ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_an_ssh_token_is_403_on_every_other_token_route(tmp_path, keypair, guest):
    private_pem, public_pem = keypair
    config = _config(tmp_path)
    _place(config)
    drop = Path(config.owner_secrets_root) / CONFIG_ID / "owner-secrets"
    (drop / "jupyter_token").write_text("tok-123")
    token = _mint(private_pem, overlay="ssh")
    app, client = _client(config, public_pem)
    async with client:
        provision = await client.post(
            "/provision",
            json={"ssh_authorized_key": _ssh_pubkey()},
            headers=_auth(token),
        )
        secrets = await client.get("/provision/owner-secrets", headers=_auth(token))
        with pytest.raises(service.HTTPException) as memory:
            await app.state.provision_vm_keys(
                service.ProvisionRequest(ssh_authorized_key=_ssh_pubkey()),
                f"Bearer {token}",
            )
        # The same token still reaches /provision/status and /wg/peer.
        status = await client.get("/provision/status", headers=_auth(token))
        peer = await client.post(
            "/wg/peer", json={"client_pubkey": KEY_A}, headers=_auth(token)
        )
    for answer in (provision, secrets):
        assert answer.status_code == 403 and answer.json() == {"detail": REFUSED}
    assert memory.value.status_code == 403 and memory.value.detail == REFUSED
    assert status.status_code == 200 and peer.status_code == 200
    # Nothing written, no jti consumed.
    assert (
        Path(config.owner_store_root) / CONFIG_ID / "authorized_keys"
    ).read_bytes() == b""
    assert not (Path(config.owner_store_root) / CONFIG_ID / ".provisioned").exists()
    assert not Path(config.consumed_jti_path).exists()


# --- the peer map ---------------------------------------------------------------------------


def test_allocate_records_and_keeps_the_overlay():
    state = empty_state()
    ip = allocate(
        state, KEY_A, "j1", 100, "10.66.0.0/24", "10.66.0.1", [], 1, overlay="ssh"
    )
    assert state["peers"][KEY_A] == {
        "ip": ip,
        "jti": "j1",
        "exp": 100,
        "added_at": 1,
        "overlay": "ssh",
    }
    # A fresh token extends exp and keeps the address.
    assert (
        allocate(
            state, KEY_A, "j2", 200, "10.66.0.0/24", "10.66.0.1", [], 2, overlay="ssh"
        )
        == ip
    )
    assert state["peers"][KEY_A]["exp"] == 200 and state["peers"][KEY_A]["jti"] == "j2"
    with pytest.raises(PeerConflict, match="different overlay access"):
        allocate(state, KEY_A, "j3", 300, "10.66.0.0/24", "10.66.0.1", [], 3)
    full = allocate(state, KEY_B, "j4", 300, "10.66.0.0/24", "10.66.0.1", [], 3)
    assert "overlay" not in state["peers"][KEY_B]
    with pytest.raises(PeerConflict, match="different overlay access"):
        allocate(
            state, KEY_B, "j5", 300, "10.66.0.0/24", "10.66.0.1", [], 3, overlay="ssh"
        )
    assert state["peers"][KEY_A]["exp"] == 200 and full != ip
    with pytest.raises(ValueError, match="unknown overlay"):
        allocate(
            state, KEY_C, "j6", 300, "10.66.0.0/24", "10.66.0.1", [], 3, overlay="full"
        )


def test_an_ssh_peer_is_reclaimable_at_exp_whatever_its_handshakes():
    now = 1_000_000
    state = empty_state()
    state["peers"] = {
        "ssh-expired": {
            "ip": "10.66.0.2",
            "jti": "a",
            "exp": now - 1,
            "added_at": 1,
            "overlay": "ssh",
        },
        "ssh-live": {
            "ip": "10.66.0.3",
            "jti": "b",
            "exp": now + 60,
            "added_at": 1,
            "overlay": "ssh",
        },
        "full-expired-active": {
            "ip": "10.66.0.4",
            "jti": "c",
            "exp": now - 1,
            "added_at": 1,
        },
        "full-expired-idle": {
            "ip": "10.66.0.5",
            "jti": "d",
            "exp": now - 1,
            "added_at": 1,
        },
        "full-live-idle": {
            "ip": "10.66.0.6",
            "jti": "e",
            "exp": now + 60,
            "added_at": 1,
        },
    }
    handshakes = {
        "ssh-expired": now - 5,
        "ssh-live": now - 5,
        "full-expired-active": now - 5,
        "full-expired-idle": now - 700,
    }
    assert sorted(expired_idle_peers(state, handshakes, now, 600)) == [
        "full-expired-idle",
        "ssh-expired",
    ]


def test_a_peer_entry_with_an_unknown_overlay_is_not_authority(tmp_path):
    state = PeerState(tmp_path / "peers.json")
    doc = {**empty_state(), "interface_ready": True}
    doc["peers"] = {
        KEY_A: {
            "ip": "10.66.0.2",
            "jti": "j",
            "exp": 1,
            "added_at": 1,
            "overlay": "full",
        }
    }
    with pytest.raises(ValueError, match="malformed"):
        state.save(doc)
    (tmp_path / "peers.json").write_text(json.dumps(doc))
    with pytest.raises(PeerStateError):
        state.load()
    assert wg_peer_state.ssh_only({"overlay": "ssh"}) and not wg_peer_state.ssh_only({})


# --- reclaim --------------------------------------------------------------------------------


def _peer(ip, exp, overlay=None, jti=None):
    entry = {"ip": ip, "jti": jti or f"jti-{ip}", "exp": exp, "added_at": 1}
    if overlay:
        entry["overlay"] = overlay
    return entry


@pytest.mark.asyncio
async def test_the_lazy_reclaim_removes_an_expired_ssh_peer_that_still_handshakes(
    tmp_path, keypair, guest
):
    private_pem, public_pem = keypair
    config = _config(tmp_path)
    now = int(time.time())
    state = _place(
        config,
        peers={
            KEY_A: _peer("10.66.0.2", now - 5, "ssh"),
            KEY_B: _peer("10.66.0.3", now - 5),
        },
    )
    guest.peers = {KEY_A: "10.66.0.2", KEY_B: "10.66.0.3"}
    guest.ssh_only = {"10.66.0.2"}
    guest.handshakes = {KEY_A: now - 10, KEY_B: now - 10}
    _app, client = _client(config, public_pem)
    async with client:
        r = await client.post(
            "/wg/peer", json={"client_pubkey": KEY_C}, headers=_auth(_mint(private_pem))
        )
    assert r.status_code == 200
    # The SSH-only peer left wg first, then the set; the active full peer is kept.
    assert guest.calls[:2] == [("wg-remove", KEY_A), ("nft-remove", "10.66.0.2")]
    assert set(state.load()["peers"]) == {KEY_B, KEY_C}
    assert guest.ssh_only == set() and KEY_A not in guest.peers


@pytest.mark.asyncio
async def test_the_periodic_reclaim_pass(tmp_path, keypair, guest):
    _private_pem, public_pem = keypair
    config = _config(tmp_path)
    now = int(time.time())
    keys = {
        name: base64.b64encode(bytes([i]) * 32).decode()
        for i, name in enumerate(
            (
                "ssh-expired",
                "ssh-live",
                "full-expired-active",
                "full-expired-idle",
                "full-live",
            ),
            1,
        )
    }
    state = _place(
        config,
        peers={
            keys["ssh-expired"]: _peer("10.66.0.2", now - 1, "ssh"),
            keys["ssh-live"]: _peer("10.66.0.3", now + 600, "ssh"),
            keys["full-expired-active"]: _peer("10.66.0.4", now - 1),
            keys["full-expired-idle"]: _peer("10.66.0.5", now - 1),
            keys["full-live"]: _peer("10.66.0.6", now + 600),
        },
    )
    guest.peers = {key: state.load()["peers"][key]["ip"] for key in keys.values()}
    guest.ssh_only = {"10.66.0.2", "10.66.0.3"}
    guest.handshakes = {key: now - 5 for key in keys.values()}
    guest.handshakes[keys["full-expired-idle"]] = now - 700
    app, client = _client(config, public_pem)
    async with client:
        assert await app.state.reclaim_wg_peers() == 2
        assert await app.state.reclaim_wg_peers() == 0
    remaining = set(state.load()["peers"])
    assert remaining == {
        keys["ssh-live"],
        keys["full-expired-active"],
        keys["full-live"],
    }
    assert set(guest.peers) == remaining
    assert guest.ssh_only == {"10.66.0.3"}
    assert ("nft-remove", "10.66.0.2") in guest.calls
    assert ("nft-remove", "10.66.0.5") not in guest.calls


@pytest.mark.asyncio
async def test_a_failed_removal_keeps_the_entry_for_the_next_pass(
    tmp_path, keypair, guest
):
    _private_pem, public_pem = keypair
    config = _config(tmp_path)
    now = int(time.time())
    state = _place(config, peers={KEY_A: _peer("10.66.0.2", now - 1, "ssh")})
    guest.peers = {KEY_A: "10.66.0.2"}
    guest.ssh_only = {"10.66.0.2"}
    app, client = _client(config, public_pem)
    async with client:
        guest.wg_remove_fail = {KEY_A}
        assert await app.state.reclaim_wg_peers() == 0
        # Still on the interface: its restriction stays.
        assert guest.ssh_only == {"10.66.0.2"} and KEY_A in state.load()["peers"]
        guest.wg_remove_fail = set()
        guest.nft_fail = True
        assert await app.state.reclaim_wg_peers() == 0
        # Off the interface, but the address stays reserved until the set is updated.
        assert KEY_A not in guest.peers and KEY_A in state.load()["peers"]
        guest.nft_fail = False
        assert await app.state.reclaim_wg_peers() == 1
    assert state.load()["peers"] == {} and guest.ssh_only == set()


@pytest.mark.asyncio
async def test_the_periodic_reclaim_skips_a_map_that_is_not_ready(
    tmp_path, keypair, guest
):
    _private_pem, public_pem = keypair
    config = _config(tmp_path)
    now = int(time.time())
    state = _place(config, peers={KEY_A: _peer("10.66.0.2", now - 1, "ssh")})
    doc = state.load()
    doc["interface_ready"] = False
    state.save(doc)
    app, client = _client(config, public_pem)
    async with client:
        assert await app.state.reclaim_wg_peers() == 0
    assert guest.calls == [] and KEY_A in state.load()["peers"]


def test_the_server_runs_the_periodic_reclaim(tmp_path, keypair, guest):
    from starlette.testclient import TestClient

    _private_pem, public_pem = keypair
    config = _config(tmp_path, WG_PEER_RECLAIM_INTERVAL_SECONDS=1)
    assert ProvisionConfig(CHUTES_SERVER_ID="x").wg_peer_reclaim_interval_seconds == 60
    now = int(time.time())
    state = _place(config, peers={KEY_A: _peer("10.66.0.2", now - 1, "ssh")})
    guest.peers = {KEY_A: "10.66.0.2"}
    guest.ssh_only = {"10.66.0.2"}
    guest.handshakes = {KEY_A: now}
    app = service.build_app(config, public_pem)
    with TestClient(app):
        deadline = time.monotonic() + 10
        while KEY_A in state.load()["peers"] and time.monotonic() < deadline:
            time.sleep(0.1)
    assert state.load()["peers"] == {}
    assert guest.peers == {} and guest.ssh_only == set()


# --- the agent's fence and flush ------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_fence_empties_the_ssh_only_set_after_the_peers(tmp_path):
    guest = FakeGuest()
    state = PeerState(tmp_path / "peers.json")
    state.save(
        {
            **empty_state(),
            "interface_ready": True,
            "peers": {KEY_A: _peer("10.66.0.2", 1, "ssh")},
        }
    )
    guest.peers = {KEY_A: "10.66.0.2"}
    guest.ssh_only = {"10.66.0.2"}
    assert await wg_peers.fence_placement(
        str(state.path), "wg0", CONFIG_ID, runner=guest.agent_run
    )
    assert guest.calls == [
        ("wg", "show", "wg0", "peers"),
        ("wg", "set", "wg0", "peer", KEY_A, "remove"),
        ("nft", "flush", "set", "inet", "chutes_ingress", "ssh_only_peers"),
    ]
    assert guest.ssh_only == set() and state.load()["peers"] == {}


@pytest.mark.asyncio
async def test_the_fence_fails_closed_when_the_set_cannot_be_emptied(tmp_path):
    guest = FakeGuest()
    guest.nft_fail = True
    state = PeerState(tmp_path / "peers.json")
    state.save(
        {
            **empty_state(),
            "interface_ready": True,
            "peers": {KEY_A: _peer("10.66.0.2", 1, "ssh")},
        }
    )
    guest.peers = {KEY_A: "10.66.0.2"}
    with pytest.raises(RuntimeError, match="could not empty the SSH-only peer set"):
        await wg_peers.fence_placement(
            str(state.path), "wg0", CONFIG_ID, runner=guest.agent_run
        )
    after = state.load()
    assert after["placed_config_id"] is None and after["peers"] == {}


@pytest.mark.asyncio
async def test_flush_all_empties_the_set_only_once_every_peer_is_gone(tmp_path):
    guest = FakeGuest()
    state = PeerState(tmp_path / "peers.json")
    doc = {
        **empty_state(),
        "interface_ready": True,
        "placed_at": 1,
        "placed_config_id": CONFIG_ID,
        "peers": {KEY_A: _peer("10.66.0.2", 1, "ssh"), KEY_B: _peer("10.66.0.3", 1)},
    }
    state.save(doc)
    guest.peers = {KEY_A: "10.66.0.2", KEY_B: "10.66.0.3"}
    guest.ssh_only = {"10.66.0.2"}
    # A removal fails: the restriction must stay for the peer that may remain.
    guest.wg_remove_fail = {KEY_A}
    with pytest.raises(RuntimeError, match="could not prove peer absence"):
        await wg_peers.flush_all(
            "wg0", str(state.path), True, guest.agent_run, expected_config_id=CONFIG_ID
        )
    assert not [c for c in guest.calls if c[0] == "nft"]
    assert guest.ssh_only == {"10.66.0.2"} and set(state.load()["peers"]) == {KEY_A}
    # The set flush fails: the pass fails closed and keeps the placement.
    guest.wg_remove_fail = set()
    guest.nft_fail = True
    with pytest.raises(RuntimeError, match="could not prove peer absence"):
        await wg_peers.flush_all(
            "wg0", str(state.path), True, guest.agent_run, expected_config_id=CONFIG_ID
        )
    assert state.load()["placed_config_id"] == CONFIG_ID
    guest.nft_fail = False
    guest.calls.clear()
    assert (
        await wg_peers.flush_all(
            "wg0", str(state.path), True, guest.agent_run, expected_config_id=CONFIG_ID
        )
        == 0
    )
    assert guest.calls[-1] == (
        "nft",
        "flush",
        "set",
        "inet",
        "chutes_ingress",
        "ssh_only_peers",
    )
    assert guest.ssh_only == set() and state.load()["placed_config_id"] is None


# --- the real nft commands ------------------------------------------------------------------


def test_the_set_commands_are_fixed_and_the_removal_is_idempotent(monkeypatch):
    calls = []
    monkeypatch.setattr(
        service.subprocess, "run", lambda argv, **kwargs: calls.append((argv, kwargs))
    )
    service._nft_ssh_only_add("10.66.0.7")
    service._nft_ssh_only_remove("10.66.0.7")
    element = [
        "element",
        "inet",
        "chutes_ingress",
        "ssh_only_peers",
        "{",
        "10.66.0.7",
        "}",
    ]
    assert [argv for argv, _ in calls] == [
        ["nft", "add", *element],
        ["nft", "add", *element, ";", "delete", *element],
    ]
    assert all(kwargs["check"] is True for _, kwargs in calls)


def test_the_set_removal_is_idempotent_on_a_real_nft(tmp_path):
    """Runs under an unprivileged user + network namespace where nft is available (skipped
    otherwise): removing an absent address succeeds, an added one is gone."""
    probe = (
        subprocess.run(
            ["unshare", "-rn", "nft", "list", "ruleset"], capture_output=True, text=True
        )
        if _has("unshare") and _has("nft")
        else None
    )
    if probe is None or probe.returncode != 0:
        pytest.skip("no nft in a user/network namespace here")
    script = tmp_path / "set.sh"
    script.write_text(
        "set -e\n"
        "nft add table inet chutes_ingress\n"
        "nft add set inet chutes_ingress ssh_only_peers '{ type ipv4_addr; }'\n"
        f"{sys.executable} -c 'import sys; sys.path[:0] = sys.argv[1:]; "
        "from chutes_provision import service as s; "
        's._nft_ssh_only_remove("10.66.0.9"); s._nft_ssh_only_add("10.66.0.9"); '
        's._nft_ssh_only_add("10.66.0.9"); s._nft_ssh_only_add("10.66.0.10"); '
        's._nft_ssh_only_remove("10.66.0.9"); s._nft_ssh_only_remove("10.66.0.9")\' '
        + " ".join(
            str(_REPO / "src" / name) for name in ("chutes-provision", "chutes-guest-common")
        )
        + "\nnft -j list set inet chutes_ingress ssh_only_peers\n"
    )
    result = subprocess.run(
        ["unshare", "-rn", "bash", str(script)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    listing = json.loads(result.stdout.strip().splitlines()[-1])
    sets = [item["set"] for item in listing["nftables"] if "set" in item]
    assert sets[0].get("elem") == ["10.66.0.10"]


def _has(tool: str) -> bool:
    import shutil

    return shutil.which(tool) is not None


def test_the_periodic_loop_survives_a_failing_pass(
    tmp_path, keypair, monkeypatch, guest
):
    _private_pem, public_pem = keypair
    config = _config(tmp_path, WG_PEER_RECLAIM_INTERVAL_SECONDS=1)
    now = int(time.time())
    state = _place(config, peers={KEY_A: _peer("10.66.0.2", now - 1, "ssh")})
    guest.peers = {KEY_A: "10.66.0.2"}
    passes = []

    def failing(*_args):
        passes.append(1)
        raise RuntimeError("an unexpected failure inside one pass")

    monkeypatch.setattr(service, "expired_idle_peers", failing)

    async def scenario():
        app = service.build_app(config, public_pem)
        async with app.router.lifespan_context(app):
            await asyncio.sleep(2.6)

    asyncio.run(scenario())
    assert len(passes) >= 2  # the loop kept running after a pass raised
    assert KEY_A in state.load()["peers"]


@pytest.mark.parametrize("action", ["start", "stop"])
def test_a_wireguard_restart_empties_the_set_after_dropping_the_peers(
    tmp_path, monkeypatch, action
):
    from types import SimpleNamespace

    from chutes_guest_common import wg_service

    state = PeerState(tmp_path / "peers.json")
    state.save(
        {
            **empty_state(),
            "interface_ready": True,
            "peers": {KEY_A: _peer("10.66.0.2", 1, "ssh")},
        }
    )
    monkeypatch.setenv("WG_DIR", str(tmp_path))
    monkeypatch.setenv("WG_PEER_STATE_PATH", str(state.path))
    monkeypatch.setattr(wg_service, "_keypair", lambda _directory: tmp_path / "private")
    commands = []

    def kernel(argv, **_kwargs):
        commands.append(argv)
        if argv[0] == "nft":
            # The peers are gone from the map before their restriction is lifted.
            assert state.load()["peers"] == {}
            return SimpleNamespace(returncode=1, stdout=b"", stderr=b"no such table")
        return SimpleNamespace(returncode=0, stdout=b"", stderr=b"")

    monkeypatch.setattr(wg_service, "_run", kernel)
    wg_service.service_action(action)
    flush = ["nft", "flush", "set", "inet", "chutes_ingress", "ssh_only_peers"]
    assert commands.index(flush) > commands.index(
        ["ip", "link", "delete", "dev", "wg0"]
    )
    assert state.load()["peers"] == {}


# --- SSH-only gateway peers: token lifetime, jobs without SSH, failed map saves ---


@pytest.mark.parametrize(
    "ttl, accepted", [(900, True), (960, True), (961, False), (3600, False)]
)
def test_an_ssh_token_lives_at_most_fifteen_minutes(keypair, ttl, accepted):
    """The guest-side revoke rests on the token's lifetime, so the guest bounds it itself
    (``exp - iat`` at most 900 s plus the 60 s clock leeway); a full token is not bounded here.
    """
    private_pem, public_pem = keypair
    token = _mint(private_pem, overlay="ssh", ttl=ttl)
    if accepted:
        claims = token_mod.verify_provision_token(
            token, public_pem, SERVER_ID, consume=False
        )
        assert claims["overlay"] == "ssh"
    else:
        with pytest.raises(token_mod.TokenError, match="at most 15 minutes"):
            token_mod.verify_provision_token(
                token, public_pem, SERVER_ID, consume=False
            )
    full = token_mod.verify_provision_token(
        _mint(private_pem, ttl=3600), public_pem, SERVER_ID, consume=False
    )
    assert "overlay" not in full


@pytest.mark.asyncio
async def test_a_job_placed_without_ssh_takes_no_ssh_only_peer(
    tmp_path, keypair, guest
):
    """An SSH-only peer exists to reach the job sshd; on a job placed without SSH the guest
    refuses it (409) before any address, set or WireGuard change. A full peer is unaffected.
    """
    private_pem, public_pem = keypair
    config = _config(tmp_path)
    state = _place(config)
    document = state.load()
    document["ssh_enabled"] = False
    state.save(document)
    _app, client = _client(config, public_pem)
    async with client:
        refused = await client.post(
            "/wg/peer",
            json={"client_pubkey": KEY_A},
            headers=_auth(_mint(private_pem, overlay="ssh")),
        )
        full = await client.post(
            "/wg/peer",
            json={"client_pubkey": KEY_B},
            headers=_auth(_mint(private_pem, jti="jti-2")),
        )
    assert refused.status_code == 409, refused.text
    assert (
        refused.json()["detail"]
        == "an SSH-only gateway peer needs a job placed with SSH"
    )
    assert full.status_code == 200, full.text
    assert guest.calls == [("wg-set", KEY_B, "10.66.0.2")]
    assert list(state.load()["peers"]) == [KEY_B]


@pytest.mark.asyncio
@pytest.mark.parametrize("overlay", ["ssh", None])
async def test_a_new_peer_whose_map_save_fails_leaves_wireguard_again(
    tmp_path, keypair, guest, monkeypatch, overlay
):
    """A peer the map does not hold would escape every reclaim (the periodic pass reads the
    map), so when the save fails after `wg set` the new peer leaves WireGuard, and its address
    the set, before the request fails."""
    private_pem, public_pem = keypair
    config = _config(tmp_path)
    _place(config)
    claims = {"overlay": overlay} if overlay else {}

    def failing_save(self, state):
        raise PeerStateError("wg placement authority could not be written")

    monkeypatch.setattr(PeerState, "save", failing_save)
    _app, client = _client(config, public_pem)
    async with client:
        r = await client.post(
            "/wg/peer",
            json={"client_pubkey": KEY_A},
            headers=_auth(_mint(private_pem, **claims)),
        )
    assert r.status_code == 503, r.text
    assert guest.peers == {} and guest.ssh_only == set()
    removal = [("wg-remove", KEY_A)] + (
        [("nft-remove", "10.66.0.2")] if overlay else []
    )
    assert guest.calls[-len(removal) :] == removal


@pytest.mark.asyncio
async def test_a_re_presented_peer_whose_map_save_fails_keeps_its_saved_entry(
    tmp_path, keypair, guest, monkeypatch
):
    """A re-presented peer is not removed when the save fails: the map keeps the entry as
    saved before, with its earlier ``exp``, so the reclaim still governs it."""
    private_pem, public_pem = keypair
    config = _config(tmp_path)
    now = int(time.time())
    state = _place(
        config,
        peers={
            KEY_A: {
                "ip": "10.66.0.2",
                "jti": "jti-0",
                "exp": now + 60,
                "added_at": now,
                "overlay": "ssh",
            }
        },
    )
    guest.peers[KEY_A] = "10.66.0.2"
    guest.ssh_only.add("10.66.0.2")
    real_save = PeerState.save

    def failing_save(self, document):
        raise PeerStateError("wg placement authority could not be written")

    monkeypatch.setattr(PeerState, "save", failing_save)
    _app, client = _client(config, public_pem)
    async with client:
        r = await client.post(
            "/wg/peer",
            json={"client_pubkey": KEY_A},
            headers=_auth(_mint(private_pem, overlay="ssh")),
        )
    monkeypatch.setattr(PeerState, "save", real_save)
    assert r.status_code == 503, r.text
    assert guest.peers == {KEY_A: "10.66.0.2"} and guest.ssh_only == {"10.66.0.2"}
    assert ("wg-remove", KEY_A) not in guest.calls
    assert state.load()["peers"][KEY_A]["exp"] == now + 60


def test_an_older_token_never_shortens_a_peers_life():
    """re-presenting an older, still valid token keeps the later ``exp`` (and its ``jti``)."""
    state = empty_state()
    now = int(time.time())
    allocate(
        state,
        KEY_A,
        "jti-new",
        now + 900,
        "10.66.0.0/24",
        "10.66.0.1",
        set(),
        now,
        overlay="ssh",
    )
    allocate(
        state,
        KEY_A,
        "jti-old",
        now + 300,
        "10.66.0.0/24",
        "10.66.0.1",
        set(),
        now,
        overlay="ssh",
    )
    assert state["peers"][KEY_A]["exp"] == now + 900
    assert state["peers"][KEY_A]["jti"] == "jti-new"
    allocate(
        state,
        KEY_A,
        "jti-newer",
        now + 960,
        "10.66.0.0/24",
        "10.66.0.1",
        set(),
        now,
        overlay="ssh",
    )
    assert (state["peers"][KEY_A]["exp"], state["peers"][KEY_A]["jti"]) == (
        now + 960,
        "jti-newer",
    )
