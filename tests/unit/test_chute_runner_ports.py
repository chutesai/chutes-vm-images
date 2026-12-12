"""Job-port publication and the in-guest ingress policy preflight in the chute runner.

Every `nft` / `ip` / `wg` / `podman` invocation goes through the patched ``chutes_agent.runner._run``
seam and is recorded, so the tests pin the exact argv: overlay-bound `-p` with the declared
protocol, and a deploy refused before any pull when the policy, the overlay address, the rule
install, the protocol or a colliding port is wrong.
"""

import asyncio
import fcntl
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
_AGENT_SRC = REPO_ROOT / "src" / "chutes-agent"
if str(_AGENT_SRC) not in sys.path:
    sys.path.insert(0, str(_AGENT_SRC))

from chutes_agent import ingress_policy  # noqa: E402
from chutes_agent import wg_peers  # noqa: E402
from chutes_agent import runner as runner_mod  # noqa: E402
from chutes_agent.config import AgentConfig  # noqa: E402
from chutes_agent.runner import ChuteRunner  # noqa: E402
from chutes_guest_common.wg_peer_state import PeerState, empty_state  # noqa: E402

from tests.unit import native_runner_testkit as native  # noqa: E402
from tests.unit.test_chute_runner_peer_env import _identity_kwargs  # noqa: E402

FIXTURE = REPO_ROOT / "tests" / "fixtures" / "cpu_job_ingress_contract_v1.json"
FIXTURE_SHA256 = "6b8d1121741f34779b8343510b80caa674baa208ab4a437bad7ee47f51713de0"
OVERLAY_IP = "10.66.0.1"


def _table_json(
    tcp=(),
    udp=(),
    *,
    marker=ingress_policy.MARKER,
    policy="drop",
    hooks=("input", "forward", "prerouting"),
):
    items = [
        {"metainfo": {"version": "1.1.3", "json_schema_version": 1}},
        {
            "table": {
                "family": "inet",
                "name": "chutes_ingress",
                "handle": 1,
                "comment": marker,
            }
        },
    ]
    for name, elems in (
        ("validator_tcp", [8000, 8001, 8002]),
        ("bootstrap_tcp", [8443, 8444]),
        ("owner_only_tcp", [22, 2202]),
        ("workload_tcp", sorted(tcp)),
        ("workload_udp", sorted(udp)),
        ("ssh_only_peers", []),
    ):
        entry = {
            "family": "inet",
            "name": name,
            "table": "chutes_ingress",
            "type": "ipv4_addr" if name == "ssh_only_peers" else "inet_service",
            "handle": 2,
        }
        if elems:
            entry["elem"] = elems
        items.append({"set": entry})
    for hook in hooks:
        items.append(
            {
                "chain": {
                    "family": "inet",
                    "table": "chutes_ingress",
                    "name": "overlay_guard" if hook == "prerouting" else hook,
                    "handle": 3,
                    "type": "filter",
                    "hook": hook,
                    "prio": -150 if hook == "prerouting" else 0,
                    # The overlay guard is an accept-policy chain with one drop rule.
                    "policy": "accept" if hook == "prerouting" else policy,
                }
            }
        )
    return json.dumps({"nftables": items})


_WG0 = {
    "ifname": "wg0",
    "linkinfo": {"info_kind": "tun"},
    "addr_info": [{"local": OVERLAY_IP, "prefixlen": 24}],
}
_ETH0 = {"ifname": "eth0", "addr_info": [{"local": "203.0.113.10", "prefixlen": 24}]}
_ROUTES = [
    {"dst": "default", "dev": "eth0"},
    {"dst": "10.66.0.0/24", "dev": "wg0"},
    {"dst": "203.0.113.0/24", "dev": "eth0"},
]


class FakeHost:
    """Records every subprocess argv and answers nft/ip/wg/podman like a policy-carrying guest."""

    def __init__(
        self, tmp_path, *, overlay_present=True, table_rc=0, load_rc=0, wg_rc=0
    ):
        self.calls = []
        self.tmp_path = tmp_path
        self.hooks = ("input", "forward", "prerouting")
        self.overlay_present = overlay_present
        self.table_rc = table_rc
        self.load_rc = load_rc
        self.wg_rc = wg_rc
        self.wg_show_rc = 0  # A failing kernel listing
        self.wg_fail_peers = set()  # Removals that fail for these pubkeys only
        self.tcp = set()
        self.udp = set()
        self.kernel_peers = set()
        self.containers = []
        self.podman = native.Podman()

    def _apply(self, path):
        text = Path(path).read_text()
        for line in text.splitlines():
            if line.startswith("flush set inet chutes_ingress workload_tcp"):
                self.tcp = set()
            elif line.startswith("flush set inet chutes_ingress workload_udp"):
                self.udp = set()
            elif line.startswith("add element inet chutes_ingress workload_tcp"):
                self.tcp = {int(p) for p in line.split("{")[1].split("}")[0].split(",")}
            elif line.startswith("add element inet chutes_ingress workload_udp"):
                self.udp = {int(p) for p in line.split("{")[1].split("}")[0].split(",")}

    async def run(self, cmd, env=None, input_bytes=None):
        self.calls.append(list(cmd))
        tool = os.path.basename(cmd[0])
        if tool == "nft":
            if cmd[1:3] == ["-j", "list"]:
                if self.table_rc:
                    return self.table_rc, "", "Error: No such file or directory"
                return 0, _table_json(self.tcp, self.udp, hooks=self.hooks), ""
            if cmd[1] == "-f":
                if self.load_rc:
                    return self.load_rc, "", "Error: syntax error"
                self._apply(cmd[2])
                return 0, "", ""
            if cmd[1:3] == ["flush", "set"]:
                if cmd[-1] == "workload_tcp":
                    self.tcp = set()
                elif cmd[-1] == "workload_udp":
                    self.udp = set()
                elif cmd[-1] != "ssh_only_peers":
                    raise AssertionError(f"unexpected nft argv {cmd}")
                return 0, "", ""
            raise AssertionError(f"unexpected nft argv {cmd}")
        if tool == "ip":
            # wg0 is the wireguard-go TUN device carrying the overlay
            # address, no other link is numbered inside the overlay, and its routes leave via wg0.
            if cmd[1:3] == ["-j", "-d"]:
                if not self.overlay_present:
                    return 1, "", 'Device "wg0" does not exist.'
                return 0, json.dumps([_WG0]), ""
            if cmd[1:5] == ["-j", "-4", "addr", "show"]:
                return 0, json.dumps([_WG0, _ETH0]), ""
            if cmd[1:5] == ["-j", "-4", "route", "show"]:
                return 0, json.dumps(_ROUTES), ""
            raise AssertionError(f"unexpected ip argv {cmd}")
        if tool == "wg":
            if cmd[1] == "show":
                if self.wg_show_rc:
                    return (
                        self.wg_show_rc,
                        "",
                        "Unable to access interface: No such device",
                    )
                return 0, "\n".join(sorted(self.kernel_peers)) + "\n", ""
            if cmd[1] == "set" and cmd[-1] == "remove":
                if self.wg_rc or cmd[4] in self.wg_fail_peers:
                    return (
                        self.wg_rc or 1,
                        "",
                        "Unable to modify interface: No such device",
                    )
                self.kernel_peers.discard(cmd[4])
                return 0, "", ""
            raise AssertionError(f"unexpected wg argv {cmd}")
        if tool == "podman" and cmd[1:3] == ["ps", "--filter"]:
            return 0, "\n".join(self.containers) + "\n", ""
        return self.podman.answer(cmd)

    def argv(self, *prefix):
        return [c for c in self.calls if c[: len(prefix)] == list(prefix)]


def _config(host, **extra):
    """Agent config for the guest under test: the real attested certificate/key, the baked
    validator launch public key, the ingress policy marker and the WireGuard peer map under
    tmp_path.
    """

    tmp_path = host.tmp_path
    scratch = tmp_path / "scratch"
    scratch.mkdir(exist_ok=True)
    marker = tmp_path / "base.nft"
    marker.write_text("table inet chutes_ingress {}\n")
    if not (tmp_path / "wg" / "peers.json").exists():
        _write_peers(tmp_path / "wg" / "peers.json", {}, None)
    return AgentConfig(
        CHUTES_API_URL="https://validator.test/",
        **host.identity_kwargs,
        CHUTES_COSIGN_PUBKEY=str(tmp_path / "cosign.pub"),
        CHUTES_EXTERNAL_HOST="203.0.113.10",
        CHUTES_CHUTE_SCRATCH_MOUNT=str(scratch),
        CHUTES_CHUTE_CACHE_ROOT=str(scratch / "chutes-cache"),
        CHUTES_INGRESS_BASE_POLICY_PATH=str(marker),
        CHUTES_INGRESS_WORKLOAD_STATE_PATH=str(tmp_path / "ingress" / "workload.nft"),
        WG_PEER_STATE_PATH=str(tmp_path / "wg" / "peers.json"),
        PROVISION_SENTINEL=str(tmp_path / "provision-sentinel"),
        CHUTES_OWNER_STORE_ROOT=str(tmp_path / "owner"),
        **extra,
    )


@pytest.fixture
def guest(monkeypatch, tmp_path, attested_identity, launch_signer):
    monkeypatch.setattr(runner_mod, "_scratch_is_mounted", lambda _path: True)
    monkeypatch.setattr(runner_mod, "JOBSSH_BRIDGE_ROOT", str(tmp_path / "jobssh"))
    monkeypatch.setattr(runner_mod, "_owner_authorized_keys", lambda _user: None)
    host = FakeHost(tmp_path)
    # Every deploy carries a validator-signed launch token verified against the baked
    # launch public key, and the runner issues the workload leaf from the attested identity.
    host.identity_kwargs = _identity_kwargs(tmp_path, attested_identity, launch_signer)
    host.launch_signer = launch_signer
    with native.native_runtime(tmp_path):
        yield host


def _deploy_data(job_ports, ports=None, **extra):
    """A deploy body that agrees with the signed dispatch claims of ``_signed``: the
    runner refuses a body field that differs from the token."""
    data = {
        "config_id": "config-1",
        "chute_id": "chute-1",
        "image": "docker.io/org/image:tag",
        "image_digest": "sha256:" + "a" * 64,
        "registry": "registry.test",
        "registry_insecure": False,
        "token": "launch-token",  # signed for the runner's server by _deploy
        "validator": "validator-hotkey",
        "ref_str": "app:chute",
        "ports": ports or {"primary": 8000, "logging": 8001},
        "tee": True,
        "job_ports": job_ports,
    }
    data.update(extra)
    return data


def _signed(host, runner, data):
    """Replace the placeholder token with one the validator launch key signed for this runner's
    server, config, chute and job; the token signs the body's ``ports`` / ``job_ports``, so the
    ingress preflight runs on the signed values.
    """
    for key, value in native.native_body_fields(
        runner.server_id, data["config_id"]
    ).items():
        data.setdefault(key, value)
    if data.get("token") == "launch-token":
        data["token"] = host.launch_signer.token(
            config_id=data["config_id"],
            server_id=runner.server_id,
            chute_id=data.get("chute_id", "chute-1"),
            job_id=data.get("job_id"),
            ports=data["ports"],
            job_ports=data["job_ports"],
            **native.native_token_claims(),
        )
    return data


def _host_like(guest, **kwargs):
    """A fresh FakeHost that carries the guest fixture's attested identity and launch signer."""
    host = FakeHost(guest.tmp_path, **kwargs)
    host.identity_kwargs = guest.identity_kwargs
    host.launch_signer = guest.launch_signer
    return host


async def _deploy(runner, host, data):
    _signed(host, runner, data)
    with (
        patch("chutes_agent.runner._run", host.run),
        patch.object(
            runner,
            "_resolve_digest",
            AsyncMock(return_value="docker.io/org/image@sha256:" + "a" * 64),
        ),
        patch.object(runner, "_cosign_verify", AsyncMock()),
        patch.object(runner, "_external_host", AsyncMock(return_value="203.0.113.10")),
    ):
        return await runner.deploy(data)


def _podman_run(host):
    """The workload container command (``podman --cgroup-manager=cgroupfs create``)."""
    return native.workload_container(host.calls)


def _started(host):
    """Whether any image pull ran or a workload container was created or started."""
    return native.container_started(host.calls)


async def _stop(runner, host, config_id):
    with patch("chutes_agent.runner._run", host.run):
        return await runner.stop(native.stop_body(runner.server_id, config_id))


def _env(podman_run):
    return {
        v.split("=", 1)[0]: v.split("=", 1)[1]
        for i, v in enumerate(podman_run)
        if i > 0 and podman_run[i - 1] == "-e"
    }


def _publishes(podman_run):
    return [v for i, v in enumerate(podman_run) if i > 0 and podman_run[i - 1] == "-p"]


@pytest.mark.asyncio
async def test_udp_job_port_is_published_as_udp_on_overlay_address(tmp_path, guest):
    runner = ChuteRunner(_config(guest), None, "td", owner_hotkey="hk")
    await _deploy(runner, guest, _deploy_data([{"port": 9999, "proto": "udp"}]))
    podman_run = _podman_run(guest)
    publishes = _publishes(podman_run)
    assert "10.66.0.1:9999:9999/udp" in publishes
    assert _env(podman_run)["CHUTES_PORT_UDP_9999"] == "9999"
    # No chute port is published (the measured ingress gate holds them); the job port is
    # the only publication and never on all addresses
    assert publishes == ["10.66.0.1:9999:9999/udp"]
    assert not any(p.startswith("9999:") for p in publishes)
    assert guest.udp == {9999} and guest.tcp == set()


@pytest.mark.asyncio
async def test_tcp_and_http_job_ports_publish_as_tcp(tmp_path, guest):
    runner = ChuteRunner(_config(guest), None, "td", owner_hotkey="hk")
    await _deploy(
        runner,
        guest,
        _deploy_data([{"port": 8888, "proto": "http"}, {"port": 2202, "proto": "TCP"}]),
    )
    podman_run = _podman_run(guest)
    publishes = _publishes(podman_run)
    assert "10.66.0.1:8888:8888/tcp" in publishes
    assert "10.66.0.1:2202:2202/tcp" in publishes
    env = _env(podman_run)
    assert env["CHUTES_PORT_HTTP_8888"] == "8888"  # the name keeps the declared proto
    assert env["CHUTES_PORT_TCP_2202"] == "2202"
    assert "CHUTES_PORT_TCP_8888" not in env
    assert guest.tcp == {2202, 8888}


@pytest.mark.asyncio
async def test_policy_rules_are_installed_before_pull_and_run(tmp_path, guest):
    config = _config(guest)
    runner = ChuteRunner(config, None, "td", owner_hotkey="hk")
    await _deploy(runner, guest, _deploy_data([{"port": 8888, "proto": "http"}]))
    state_path = config.ingress_workload_state_path
    # The overlay check reads wg0's link kind (``-d``) and proves the
    # overlay's addresses and routes before the fence.
    expected = [
        ["nft", "-j", "list", "table", "inet", "chutes_ingress"],
        ["ip", "-j", "-d", "addr", "show", "dev", "wg0"],
        ["ip", "-j", "-4", "addr", "show"],
        ["ip", "-j", "-4", "route", "show", "table", "all"],
        ["wg", "show", "wg0", "peers"],
        # The fence empties the SSH-only gateway peers' set once every peer is gone.
        ["nft", "flush", "set", "inet", "chutes_ingress", "ssh_only_peers"],
        ["nft", "-f", state_path],
        ["nft", "-j", "list", "table", "inet", "chutes_ingress"],
    ]
    calls = [c for c in guest.calls if os.path.basename(c[0]) in ("nft", "ip", "wg")]
    assert calls == expected
    pull_index = next(i for i, c in enumerate(guest.calls) if c[1:2] == ["pull"])
    run_index = next(i for i, c in enumerate(guest.calls) if c[2:3] == ["create"])
    last_policy = max(i for i, c in enumerate(guest.calls) if c in expected)
    assert last_policy < pull_index < run_index
    assert Path(state_path).read_text() == (
        "flush set inet chutes_ingress workload_tcp\n"
        "flush set inet chutes_ingress workload_udp\n"
        "add element inet chutes_ingress workload_tcp { 8888 }\n"
    )
    assert (Path(state_path).stat().st_mode & 0o777) == 0o600


@pytest.mark.asyncio
async def test_missing_base_policy_fails_deploy_before_pull(tmp_path, guest):
    guest.table_rc = 1
    runner = ChuteRunner(_config(guest), None, "td", owner_hotkey="hk")
    with pytest.raises(RuntimeError, match="ingress policy is not installed"):
        await _deploy(runner, guest, _deploy_data([{"port": 8888, "proto": "http"}]))
    assert not [c for c in guest.calls if "podman" in os.path.basename(c[0])]
    assert not _started(guest)


@pytest.mark.asyncio
async def test_incomplete_base_table_fails_deploy(tmp_path, guest, monkeypatch):
    runner = ChuteRunner(_config(guest), None, "td", owner_hotkey="hk")

    async def accept_policy(cmd, **_):
        guest.calls.append(list(cmd))
        return 0, _table_json(policy="accept"), ""

    with pytest.raises(RuntimeError, match="ingress policy is not installed"):
        with patch("chutes_agent.runner._run", accept_policy):
            await runner.deploy(_signed(guest, runner, _deploy_data([])))
    assert all(c[0] == "nft" for c in guest.calls)


@pytest.mark.asyncio
async def test_missing_overlay_guard_fails_deploy_before_pull(tmp_path, guest):
    """The live table lacks the prerouting overlay guard: the deploy is refused before any pull,
    since without the guard the overlay address is reachable through the NIC once netavark has
    DNATed the packet."""
    guest.hooks = ("input", "forward")
    runner = ChuteRunner(_config(guest), None, "td", owner_hotkey="hk")
    with pytest.raises(RuntimeError, match="in-guest ingress policy is not installed"):
        await _deploy(runner, guest, _deploy_data([{"port": 8888, "proto": "http"}]))
    assert not _started(guest)
    assert not guest.argv("wg")
    # The parser/requirement itself: the guard must be a prerouting filter hook with policy accept.
    summary = ingress_policy.parse_table(
        _table_json(hooks=("input", "forward", "prerouting"))
    )
    assert summary["hooks"] == {
        "input": "drop",
        "forward": "drop",
        "prerouting": "accept",
    }
    assert ingress_policy._table_is_complete(summary)
    assert ingress_policy.REQUIRED_HOOKS == {
        "input": "drop",
        "forward": "drop",
        "prerouting": "accept",
    }
    without = ingress_policy.parse_table(_table_json(hooks=("input", "forward")))
    assert not ingress_policy._table_is_complete(without)
    wrong_policy = json.loads(_table_json())
    for item in wrong_policy["nftables"]:
        if "chain" in item and item["chain"]["hook"] == "prerouting":
            item["chain"]["policy"] = "drop"
    assert not ingress_policy._table_is_complete(
        ingress_policy.parse_table(wrong_policy)
    )


@pytest.mark.asyncio
async def test_missing_overlay_address_fails_deploy_before_pull(tmp_path, guest):
    guest.overlay_present = False
    runner = ChuteRunner(_config(guest), None, "td", owner_hotkey="hk")
    with pytest.raises(RuntimeError, match="does not carry 10.66.0.1"):
        await _deploy(runner, guest, _deploy_data([{"port": 8888, "proto": "http"}]))
    assert not _started(guest)

    async def wrong_address(cmd, **_):
        guest.calls.append(list(cmd))
        if cmd[0] == "ip":
            other = {**_WG0, "addr_info": [{"local": "10.66.0.9", "prefixlen": 24}]}
            return 0, json.dumps([other]), ""
        return await FakeHost.run(guest, cmd)

    with pytest.raises(RuntimeError, match="does not carry 10.66.0.1"):
        with patch("chutes_agent.runner._run", wrong_address):
            await runner.deploy(_signed(guest, runner, _deploy_data([])))


@pytest.mark.asyncio
async def test_workload_rule_install_failure_fails_deploy_before_run(tmp_path, guest):
    guest.load_rc = 1
    runner = ChuteRunner(_config(guest), None, "td", owner_hotkey="hk")
    with pytest.raises(RuntimeError, match="failed to install workload ingress rules"):
        await _deploy(runner, guest, _deploy_data([{"port": 8888, "proto": "http"}]))
    assert not _started(guest)


@pytest.mark.asyncio
async def test_reverify_mismatch_after_install_fails_deploy(tmp_path, guest):
    runner = ChuteRunner(_config(guest), None, "td", owner_hotkey="hk")
    original_apply = guest._apply
    guest._apply = lambda path: (original_apply(path), guest.tcp.add(4444))[0]
    with pytest.raises(RuntimeError, match="failed to install workload ingress rules"):
        await _deploy(runner, guest, _deploy_data([{"port": 8888, "proto": "http"}]))
    assert not _started(guest)


@pytest.mark.asyncio
async def test_reserved_chute_ports_are_derived_from_deploy_ports(tmp_path, guest):
    runner = ChuteRunner(_config(guest), None, "td", owner_hotkey="hk")
    with pytest.raises(RuntimeError, match="collides with a reserved chute port"):
        await _deploy(
            runner,
            guest,
            _deploy_data(
                [{"port": 8002, "proto": "tcp"}],
                ports={"primary": 8000, "logging": 8001, "attestation": 8002},
            ),
        )
    assert guest.calls == []  # refused before any nft/ip/wg/podman call
    # 8002 is a static member of the base table's validator_tcp set, so it is refused even
    # when the deploy's ports declare no attestation port: the validator set and the job-port set
    # stay disjoint.
    with pytest.raises(
        RuntimeError, match="job port 8002 collides with a reserved chute port"
    ):
        await _deploy(
            runner,
            guest,
            _deploy_data(
                [{"port": 8002, "proto": "tcp"}],
                ports={"primary": 8000, "logging": 8001},
            ),
        )
    assert guest.calls == []
    assert ingress_policy.ALWAYS_RESERVED_JOB_PORTS == frozenset({8002})
    assert ingress_policy.reserved_ports(
        {"ports": {"primary": 8000, "logging": 8001}}
    ) == {
        8000,
        8001,
        8002,
    }
    # The gate: with the constant emptied the reservation is deploy-derived only.
    assert ingress_policy.reserved_ports(
        {"ports": {"primary": 8000, "logging": 8001}}, always_reserved=frozenset()
    ) == {8000, 8001}
    # A neighbouring port is still a legal job port on the same deploy.
    await _deploy(
        runner,
        guest,
        _deploy_data(
            [{"port": 8003, "proto": "tcp"}], ports={"primary": 8000, "logging": 8001}
        ),
    )
    assert "10.66.0.1:8003:8003/tcp" in _publishes(_podman_run(guest))


@pytest.mark.parametrize("proto", ["sctp", None, 6, "", "TCP/UDP"])
@pytest.mark.asyncio
async def test_invalid_proto_is_refused(tmp_path, guest, proto):
    runner = ChuteRunner(_config(guest), None, "td", owner_hotkey="hk")
    # A non-string proto is a malformed signed dispatch claim, refused before the ingress
    # normalizer; a string outside {tcp, udp, http} is refused by the normalizer.
    expected = (
        "job port proto must be tcp, udp or http"
        if isinstance(proto, str)
        else "launch token dispatch claims are missing or malformed: job_ports"
    )
    with pytest.raises(RuntimeError, match=expected):
        await _deploy(runner, guest, _deploy_data([{"port": 8888, "proto": proto}]))
    assert guest.calls == []
    with pytest.raises(RuntimeError, match="job port proto must be tcp, udp or http"):
        ingress_policy.normalize_job_ports(
            [{"port": 8888, "proto": proto}], frozenset()
        )


@pytest.mark.asyncio
async def test_placement_never_mirrors_the_guest_login_key(tmp_path, guest):
    """The job bridge dir is mounted for any job port, but the job sshd's authorized_keys is the
    root-owned per-placement owner store mounted read-only over it (empty at placement), never a
    copy of the guest login account's key. No job ports: no bridge dir, no store mount."""
    runner = ChuteRunner(_config(guest), None, "td", owner_hotkey="hk")
    await _deploy(
        runner, guest, _deploy_data([{"port": 8888, "proto": "http"}])
    )  # no 2202
    podman_run = _podman_run(guest)
    bridge = tmp_path / "jobssh" / "config-1"
    store = tmp_path / "owner" / "config-1" / "authorized_keys"
    mounts = [
        v for i, v in enumerate(podman_run) if i > 0 and podman_run[i - 1] == "-v"
    ]
    assert f"{bridge}:/run/chutes-jobssh" in mounts
    assert f"{store}:/run/chutes-jobssh/authorized_keys:ro" in mounts
    assert mounts.index(f"{bridge}:/run/chutes-jobssh") < mounts.index(
        f"{store}:/run/chutes-jobssh/authorized_keys:ro"
    )
    assert (bridge.stat().st_mode & 0o7777) == 0o1777
    assert (
        sorted(p.name for p in bridge.iterdir()) == []
    )  # nothing mirrored into the bridge
    assert store.is_file() and store.read_bytes() == b""
    assert (store.stat().st_mode & 0o777) == 0o644
    assert (store.parent.stat().st_mode & 0o777) == 0o755
    # No job ports -> no bridge dir, no store mount (the store dir itself is still created at
    # placement and removed at stop). The next placement follows the previous one's teardown
    # (the fence refuses a placement beside a retained one).
    assert (await _stop(runner, guest, "config-1"))["status"] == "stopped"
    guest.calls.clear()
    await _deploy(runner, guest, _deploy_data([], config_id="config-2"))
    assert not (tmp_path / "jobssh" / "config-2").exists()
    assert not any(":/run/chutes-jobssh" in v for v in _podman_run(guest))


@pytest.mark.asyncio
async def test_deploy_is_refused_when_the_guest_login_was_provisioned_this_boot(
    tmp_path, guest, monkeypatch
):
    """Fail-closed negative: the provision sentinel, or an authorized_keys in the guest login
    account, means a principal holds guest root on this boot -> the deploy is refused before the
    fence stamps anything, no pull, no run; the boot is unschedulable until rebooted."""
    config = _config(guest)
    state = _write_peers(config.wg_peer_state_path, {}, None)
    runner = ChuteRunner(config, None, "td", owner_hotkey="hk")
    Path(config.provision_sentinel_path).write_text("provisioned at 1\n")
    with pytest.raises(
        RuntimeError, match="guest login account was provisioned this boot"
    ):
        await _deploy(runner, guest, _deploy_data([{"port": 8888, "proto": "http"}]))
    assert not _started(guest)
    assert state.load()["placed_at"] is None
    assert not (tmp_path / "owner" / "config-1").exists()
    assert not (tmp_path / "jobssh" / "config-1").exists()
    Path(config.provision_sentinel_path).unlink()
    # The account key alone (sentinel lost) is evidence too.
    keys = tmp_path / "home" / "chutes" / ".ssh" / "authorized_keys"
    keys.parent.mkdir(parents=True)
    keys.write_bytes(b"ssh-ed25519 AAAA miner\n")
    monkeypatch.setattr(runner_mod, "_owner_authorized_keys", lambda _u: keys)
    guest.calls.clear()
    with pytest.raises(
        RuntimeError, match="guest login account was provisioned this boot"
    ):
        await _deploy(runner, guest, _deploy_data([{"port": 8888, "proto": "http"}]))
    # Refused inside the fence's preflight (under the lock, before the stamp): the abandon path
    # runs its best-effort flush (`wg show` only; nothing to remove), never a pull or a run.
    assert guest.argv("wg", "set") == []
    assert not _started(guest)
    assert state.load()["placed_at"] is None


@pytest.mark.asyncio
async def test_provisioned_boot_check_and_owner_store_run_under_the_peer_map_lock(
    tmp_path, guest
):
    """Interleaving on the real flock: a /provision-like writer holds the peer-map lock and
    writes the sentinel while the deploy's fence waits for it; the fence's preflight (under the
    same lock) then sees the sentinel and refuses. In the clean case the owner store exists before
    the stamp is visible."""
    import threading

    config = _config(guest)
    state = _write_peers(config.wg_peer_state_path, {}, None)
    runner = ChuteRunner(config, None, "td", owner_hotkey="hk")
    holding = threading.Event()
    release = threading.Event()

    def writer():
        with state.lock():
            holding.set()
            release.wait(5)
            Path(config.provision_sentinel_path).write_text("provisioned at 1\n")

    thread = threading.Thread(target=writer)
    thread.start()
    holding.wait(5)
    task = asyncio.ensure_future(
        _deploy(runner, guest, _deploy_data([{"port": 8888, "proto": "http"}]))
    )
    await asyncio.sleep(0.3)
    assert not task.done()  # blocked behind the writer's lock hold
    release.set()
    thread.join(5)
    with pytest.raises(
        RuntimeError, match="guest login account was provisioned this boot"
    ):
        await task
    assert state.load()["placed_at"] is None
    assert not (tmp_path / "owner" / "config-1").exists()
    # Clean boot: the store is created under the lock, before the stamp is written.
    Path(config.provision_sentinel_path).unlink()
    observed = {}
    real_run = guest.run

    async def observing_run(cmd, **kw):
        if cmd[:2] == ["wg", "show"]:
            observed["store_at_show"] = (
                tmp_path / "owner" / "config-1" / "authorized_keys"
            ).is_file()
            observed["stamp_at_show"] = json.loads(state.path.read_text())[
                "placed_config_id"
            ]
        return await real_run(cmd, **kw)

    guest.run = observing_run  # type: ignore[assignment]
    guest.calls.clear()
    await _deploy(runner, guest, _deploy_data([{"port": 8888, "proto": "http"}]))
    assert observed == {"store_at_show": True, "stamp_at_show": "config-1"}


@pytest.mark.asyncio
async def test_stop_then_next_placement_leaves_no_previous_owner_material(
    tmp_path, guest
):
    """Cross-tenant isolation: stop() retires tenant 1's delegation record, peers, bridge dir and
    owner store, so tenant 2 on the same boot gets an empty store of its own."""
    config = _config(guest)
    runner = ChuteRunner(config, None, "td", owner_hotkey="hk")
    await _deploy(
        runner,
        guest,
        _deploy_data([{"port": 8888, "proto": "http"}], config_id="config-1"),
    )
    store1 = tmp_path / "owner" / "config-1" / "authorized_keys"
    store1.write_bytes(
        b"ssh-ed25519 AAAA tenant-one\n"
    )  # what /provision writes in place
    (tmp_path / "owner" / "config-1" / ".provisioned").write_text("")
    bridge1 = tmp_path / "jobssh" / "config-1"
    state = _write_peers(
        config.wg_peer_state_path, {"peerU1=": "10.66.0.2"}, 1_700_000_000, "config-1"
    )
    guest.kernel_peers = {"peerU1="}
    guest.calls.clear()
    assert (await _stop(runner, guest, "config-1"))["status"] == "stopped"
    assert not store1.parent.exists() and not bridge1.exists()
    assert state.load()["placed_config_id"] is None and guest.kernel_peers == set()
    assert not Path(
        config.provision_sentinel_path
    ).exists()  # never touched by a placed owner
    guest.calls.clear()
    await _deploy(
        runner,
        guest,
        _deploy_data([{"port": 8888, "proto": "http"}], config_id="config-2"),
    )
    store2 = tmp_path / "owner" / "config-2" / "authorized_keys"
    assert store2.read_bytes() == b""
    assert not (tmp_path / "owner" / "config-2" / ".provisioned").exists()
    assert sorted(p.name for p in (tmp_path / "owner").iterdir()) == ["config-2"]
    assert not (tmp_path / "jobssh" / "config-1").exists()
    assert sorted(p.name for p in (tmp_path / "jobssh" / "config-2").iterdir()) == []
    # A redelivery of config-2 keeps its store (the owner's key survives a container restart).
    store2.write_bytes(b"ssh-ed25519 BBBB tenant-two\n")
    guest.calls.clear()
    await _deploy(
        runner,
        guest,
        _deploy_data([{"port": 8888, "proto": "http"}], config_id="config-2"),
    )
    assert store2.read_bytes() == b"ssh-ed25519 BBBB tenant-two\n"
    assert f"{store2}:/run/chutes-jobssh/authorized_keys:ro" in _podman_run(guest)


def test_ensure_owner_store_replaces_anything_that_is_not_a_plain_file(tmp_path):
    root = tmp_path / "owner"
    victim = tmp_path / "victim"
    victim.write_text("ORIGINAL")
    (root / "cfg").mkdir(parents=True)
    os.symlink(victim, root / "cfg" / "authorized_keys")
    path = runner_mod._ensure_owner_store(str(root), "cfg")
    assert path == str(root / "cfg" / "authorized_keys")
    assert not os.path.islink(path) and Path(path).read_bytes() == b""
    assert victim.read_text() == "ORIGINAL"
    os.symlink(tmp_path, root / "cfg-link")
    runner_mod._ensure_owner_store(str(root), "cfg-link")
    assert (root / "cfg-link").is_dir() and not (root / "cfg-link").is_symlink()
    assert not (tmp_path / "authorized_keys").exists()
    Path(path).write_bytes(b"keep\n")
    runner_mod._ensure_owner_store(str(root), "cfg")
    assert Path(path).read_bytes() == b"keep\n"


def _write_peers(path, peers, placed_at, placed_config_id=None):
    """The version-2 peer map with ``interface_ready`` (the WireGuard service is up); a placed
    map carries the signed generations of the testkit's launches."""
    state = PeerState(path)
    placed = placed_config_id is not None
    state.save(
        {
            **empty_state(),
            "interface_ready": True,
            "placed_at": placed_at,
            "placed_config_id": placed_config_id,
            "placed_generation": native.PLACEMENT_GENERATION if placed else None,
            "placed_enrollment_generation": (
                native.ENROLLMENT_GENERATION if placed else None
            ),
            "peers": {
                pub: {"ip": ip, "jti": f"jti-{i}", "exp": 4102444800, "added_at": 1}
                for i, (pub, ip) in enumerate(peers.items())
            },
        }
    )
    return state


def _idle_map():
    return {**empty_state(), "interface_ready": True}


@pytest.mark.asyncio
async def test_first_placement_flushes_pre_placement_peers_and_stamps_placed_at(
    tmp_path, guest
):
    config = _config(guest)
    state = _write_peers(
        config.wg_peer_state_path, {"peerA=": "10.66.0.2", "peerB=": "10.66.0.3"}, None
    )
    guest.kernel_peers = {
        "peerA=",
        "peerB=",
        "lostC=",
    }  # lostC is in the kernel, not the file
    runner = ChuteRunner(config, None, "td", owner_hotkey="hk")
    await _deploy(runner, guest, _deploy_data([{"port": 8888, "proto": "http"}]))
    removals = guest.argv("wg", "set", "wg0", "peer")
    assert [c[4] for c in removals] == ["lostC=", "peerA=", "peerB="]
    after = state.load()
    assert after["peers"] == {}
    assert isinstance(after["placed_at"], int) and after["placed_at"] > 0
    assert after["placed_config_id"] == "config-1"


@pytest.mark.asyncio
async def test_redelivered_deploy_of_the_placed_config_does_not_flush(tmp_path, guest):
    """The map already carries this config_id: the owner's live tunnel survives the retry."""
    config = _config(guest)
    state = _write_peers(
        config.wg_peer_state_path, {"peerA=": "10.66.0.2"}, 1_700_000_000, "config-1"
    )
    guest.kernel_peers = {"peerA="}
    runner = ChuteRunner(config, None, "td", owner_hotkey="hk")
    await _deploy(runner, guest, _deploy_data([{"port": 8888, "proto": "http"}]))
    assert guest.argv("wg", "set") == []
    assert guest.argv("wg", "show") == []
    assert state.load()["peers"]["peerA="]["ip"] == "10.66.0.2"
    assert state.load()["placed_at"] == 1_700_000_000
    assert state.load()["placed_config_id"] == "config-1"


@pytest.mark.asyncio
async def test_new_config_id_after_unstopped_placement_is_refused_until_teardown(
    tmp_path, guest
):
    """Workload B placed beside an unstopped workload A (A's owner peer and stamp still in the
    map) is refused before any mutation, and placed once A's identity-bound teardown has run.
    """
    config = _config(guest)
    state = _write_peers(
        config.wg_peer_state_path, {"ownerA=": "10.66.0.2"}, 1_700_000_000, "config-A"
    )
    guest.kernel_peers = {"ownerA="}
    runner = ChuteRunner(config, None, "td", owner_hotkey="hk")
    with pytest.raises(
        RuntimeError, match="previous WireGuard placement has not completed teardown"
    ):
        await _deploy(
            runner,
            guest,
            _deploy_data([{"port": 8888, "proto": "http"}], config_id="config-B"),
        )
    assert guest.argv("wg", "set") == []
    assert guest.kernel_peers == {"ownerA="}
    assert not _started(guest)
    after = state.load()
    assert set(after["peers"]) == {"ownerA="}
    assert (after["placed_config_id"], after["placed_at"]) == (
        "config-A",
        1_700_000_000,
    )
    # A's teardown (its own identity) flushes its owner; then B is placed.
    assert (await _stop(runner, guest, "config-A"))["status"] == "stopped"
    assert guest.kernel_peers == set()
    await _deploy(
        runner,
        guest,
        _deploy_data([{"port": 8888, "proto": "http"}], config_id="config-B"),
    )
    after = state.load()
    assert after["peers"] == {}
    assert after["placed_config_id"] == "config-B"
    assert after["placed_at"] > 1_700_000_000


@pytest.mark.asyncio
async def test_failed_deploy_after_fence_clears_placement_rules_and_bridge_dir(
    tmp_path, monkeypatch, guest
):
    """apply_workload_rules fails after the fence stamped the placement: the deploy is refused
    and nothing of the placement survives (no stamp, no rule file, no bridge dir)."""
    monkeypatch.setattr(runner_mod, "_scratch_is_mounted", lambda _p: True)
    monkeypatch.setattr(runner_mod, "JOBSSH_BRIDGE_ROOT", str(tmp_path / "jobssh"))
    monkeypatch.setattr(runner_mod, "_owner_authorized_keys", lambda _u: None)
    host = _host_like(guest, load_rc=1)
    config = _config(guest)
    state = _write_peers(config.wg_peer_state_path, {"minerX=": "10.66.0.2"}, None)
    host.kernel_peers = {"minerX="}
    runner = ChuteRunner(config, None, "td", owner_hotkey="hk")
    with pytest.raises(RuntimeError, match="failed to install workload ingress rules"):
        await _deploy(runner, host, _deploy_data([{"port": 8888, "proto": "http"}]))
    after = state.load()
    assert after == _idle_map()
    assert "minerX=" not in host.kernel_peers  # the fence did flush before failing
    assert not Path(config.ingress_workload_state_path).exists()
    assert not (tmp_path / "jobssh" / "config-1").exists()
    assert not native.container_created(host.calls)

    # A container-create failure after the pull is rolled back the same way.
    host = _host_like(guest)
    real_run = host.run

    async def run_fails(cmd, **kw):
        if len(cmd) > 2 and cmd[2] == "create":
            host.calls.append(list(cmd))
            return 125, "", "Error: OCI runtime error"
        return await real_run(cmd, **kw)

    host.run = run_fails  # type: ignore[assignment]
    with pytest.raises(RuntimeError, match=r"podman create failed \(exit 125\)"):
        await _deploy(runner, host, _deploy_data([{"port": 8888, "proto": "http"}]))
    assert state.load()["placed_at"] is None
    assert not (tmp_path / "jobssh" / "config-1").exists()


@pytest.mark.asyncio
async def test_fence_stamps_first_and_holds_the_peer_map_lock_across_the_flush(
    tmp_path, guest
):
    """Atomicity of the fence against chutes-provision: while the flush lists and removes the
    kernel peers the shared lock is held (a concurrent /wg/peer blocks until the stamped map is
    persisted), and the stamp is already on disk when `wg show` runs (an add that raced ahead of
    the stamp is listed and removed)."""
    config = _config(guest)
    state = _write_peers(config.wg_peer_state_path, {"peerA=": "10.66.0.2"}, None)
    guest.kernel_peers = {"peerA="}
    observed = {}
    real_run = guest.run

    async def observing_run(cmd, **kw):
        if cmd[:2] == ["wg", "show"]:
            fd = os.open(state.lock_path, os.O_RDWR)
            try:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    observed["lock_free"] = True
                    fcntl.flock(fd, fcntl.LOCK_UN)
                except BlockingIOError:
                    observed["lock_free"] = False
            finally:
                os.close(fd)
            observed["stamp_during_show"] = json.loads(state.path.read_text())
        return await real_run(cmd, **kw)

    guest.run = observing_run  # type: ignore[assignment]
    runner = ChuteRunner(config, None, "td", owner_hotkey="hk")
    await _deploy(runner, guest, _deploy_data([{"port": 8888, "proto": "http"}]))
    assert observed["lock_free"] is False
    assert observed["stamp_during_show"]["placed_config_id"] == "config-1"
    assert observed["stamp_during_show"]["placed_at"] is not None
    assert guest.kernel_peers == set()
    assert state.load()["peers"] == {}


@pytest.mark.asyncio
async def test_bridge_dir_is_recreated_and_nothing_is_written_through_a_planted_symlink(
    tmp_path, guest
):
    """A previous container of this config_id planted <bridge>/authorized_keys -> a guest file
    (and a symlinked owner-secrets dir): the redeploy starts from an empty bridge dir, root
    writes nothing into it (the authorized_keys the container sees is the read-only owner store
    mount) and a planted link in the owner store is replaced, never followed."""
    config = _config(guest)
    victim = tmp_path / "guest_victim_file"
    victim.write_text("ORIGINAL")
    bridge = tmp_path / "jobssh" / "config-1"
    bridge.mkdir(parents=True)
    os.symlink(victim, bridge / "authorized_keys")
    os.symlink(tmp_path, bridge / "owner-secrets")
    (bridge / "stale_host_key.pub").write_text("ssh-ed25519 OLD\n")
    store_dir = tmp_path / "owner" / "config-1"
    store_dir.mkdir(parents=True)
    os.symlink(victim, store_dir / "authorized_keys")
    runner = ChuteRunner(config, None, "td", owner_hotkey="hk")
    await _deploy(runner, guest, _deploy_data([{"port": 8888, "proto": "http"}]))
    assert victim.read_text() == "ORIGINAL"
    assert sorted(p.name for p in bridge.iterdir()) == []
    assert (bridge.stat().st_mode & 0o7777) == 0o1777
    assert not (store_dir / "authorized_keys").is_symlink()
    assert (store_dir / "authorized_keys").read_bytes() == b""


@pytest.mark.asyncio
async def test_stale_bridge_dirs_of_other_workloads_are_removed_at_placement(
    tmp_path, guest
):
    """Workload A's bridge dir (owner secrets, host keys) does not survive B's placement, so a
    secret A published can never be served to B's owner; a dir of a container this runner still
    runs is kept."""
    config = _config(guest)
    root = tmp_path / "jobssh"
    (root / "config-A" / "owner-secrets").mkdir(parents=True)
    (root / "config-A" / "owner-secrets" / "jupyter_token").write_text("A-secret")
    (tmp_path / "owner" / "config-A").mkdir(parents=True)
    (tmp_path / "owner" / "config-A" / "authorized_keys").write_text(
        "ssh-ed25519 AAAA a\n"
    )
    (root / "config-live").mkdir()
    os.symlink(tmp_path, root / "config-link")  # never followed, never removed
    runner = ChuteRunner(config, None, "td", owner_hotkey="hk")
    runner._containers["config-live"] = "chute-config-live"
    await _deploy(
        runner,
        guest,
        _deploy_data([{"port": 8888, "proto": "http"}], config_id="config-B"),
    )
    assert not (root / "config-A").exists()
    assert (root / "config-live").is_dir()
    assert (root / "config-link").is_symlink() and tmp_path.is_dir()
    assert (root / "config-B").is_dir()
    # The owner store root is swept the same way.
    assert not (tmp_path / "owner" / "config-A").exists()
    assert (tmp_path / "owner" / "config-B" / "authorized_keys").is_file()


@pytest.mark.asyncio
async def test_stop_clears_workload_rules_and_flushes_peers(tmp_path, guest):
    config = _config(guest)
    runner = ChuteRunner(config, None, "td", owner_hotkey="hk")
    await _deploy(runner, guest, _deploy_data([{"port": 8888, "proto": "http"}]))
    # The placed owner's peers, added after the stamp.
    state = _write_peers(
        config.wg_peer_state_path,
        {"peerA=": "10.66.0.2", "peerB=": "10.66.0.3"},
        1_700_000_000,
        "config-1",
    )
    guest.kernel_peers = {"peerA=", "peerB="}
    bridge = tmp_path / "jobssh" / "config-1"
    assert bridge.is_dir()
    guest.calls.clear()
    result = await _stop(runner, guest, "config-1")
    # The stop proves the container's absence and its residue cleanup.
    assert result == {
        "status": "stopped",
        "container_absent": True,
        "security_cleanup_complete": True,
        "detail": "chute-config-1",
    }
    assert [c[4] for c in guest.argv("wg", "set", "wg0", "peer")] == [
        "peerA=",
        "peerB=",
    ]
    flushes = guest.argv("nft", "flush", "set", "inet", "chutes_ingress")
    # The peer flush empties the SSH-only peers' set, then the workload rules are cleared.
    assert [c[-1] for c in flushes] == [
        "ssh_only_peers",
        "workload_tcp",
        "workload_udp",
    ]
    assert guest.tcp == set() and guest.udp == set()
    assert not Path(config.ingress_workload_state_path).exists()
    after = state.load()
    assert after == _idle_map()
    assert not bridge.exists()  # the owner's bridge dir does not outlive the workload

    # A stop whose peer removal fails (wg is gone) fails closed: the placement and the remaining
    # peer stay recorded, the stop raises (teardown stays pending), and its retry completes once
    # wg answers again.
    _write_peers(
        config.wg_peer_state_path, {"peerZ=": "10.66.0.4"}, 1_700_000_000, "config-1"
    )
    guest.kernel_peers = {"peerZ="}
    guest.wg_rc = 1
    with pytest.raises(RuntimeError, match="could not prove peer absence"):
        await _stop(runner, guest, "config-1")
    pending = state.load()
    assert set(pending["peers"]) == {"peerZ="}
    assert pending["placed_config_id"] == "config-1"
    guest.wg_rc = 0
    assert (await _stop(runner, guest, "config-1"))["status"] == "stopped"
    assert state.load() == _idle_map()
    assert guest.kernel_peers == set()


@pytest.mark.asyncio
async def test_agent_startup_reapplies_workload_rules_for_running_container(
    tmp_path, guest
):
    state_path = tmp_path / "ingress" / "workload.nft"
    state_path.parent.mkdir()
    state_path.write_text(
        "flush set inet chutes_ingress workload_tcp\n"
        "flush set inet chutes_ingress workload_udp\n"
        "add element inet chutes_ingress workload_tcp { 8888 }\n"
    )
    guest.containers = ["chute-x"]
    assert (
        await ingress_policy.reapply_workload_rules_if_present(
            guest.run, guest.run, str(state_path)
        )
        is True
    )
    assert ["nft", "-f", str(state_path)] in guest.calls
    assert guest.tcp == {8888}
    # No container: the stale file is removed and both sets flushed.
    guest.containers = []
    guest.calls.clear()
    assert (
        await ingress_policy.reapply_workload_rules_if_present(
            guest.run, guest.run, str(state_path)
        )
        is False
    )
    assert not state_path.exists()
    assert [c[-1] for c in guest.argv("nft", "flush", "set")] == [
        "workload_tcp",
        "workload_udp",
    ]
    assert guest.tcp == set()


def test_wg_peers_imports_without_provision_on_sys_path():
    env = dict(
        os.environ,
        PYTHONPATH=f"{REPO_ROOT / 'src' / 'chutes-agent'}:{REPO_ROOT / 'src' / 'chutes-guest-common'}",
        PYTHONDONTWRITEBYTECODE="1",
    )
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import chutes_agent.wg_peers, chutes_agent.ingress_policy, sys; "
            "assert not any('chutes_provision' in m for m in sys.modules)",
        ],
        env=env,
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
    )
    assert result.returncode == 0, result.stderr


def test_ingress_contract_fixture_publish_args_and_rules_match():
    raw = FIXTURE.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == FIXTURE_SHA256
    fixture = json.loads(raw)
    assert raw == (json.dumps(fixture, sort_keys=True, indent=2) + "\n").encode("ascii")
    normalized = ingress_policy.normalize_job_ports(
        fixture["job_ports"],
        ingress_policy.reserved_ports({"ports": fixture["chute_ports"]}),
    )
    assert (
        ingress_policy.publish_args(normalized, fixture["overlay_ip"])
        == fixture["publish_args"]
    )
    # The fixture also pins a loopback publication shape, which the runner does not emit (the byte
    # copies other Chutes repositories keep pin the whole file).
    assert (
        ingress_policy.publish_args(normalized, "127.0.0.1")
        == fixture["publish_args_unenforced"]
    )
    assert ingress_policy.render_workload_rules(normalized) == fixture["workload_rules"]
    assert ingress_policy.env_pairs(normalized) == fixture["env"]
    assert fixture["owner_secrets_response"] == {
        "server_id": "chute-fixture",
        "secrets": {"jupyter_token": "fixture-token"},
    }


def test_publish_args_never_binds_all_addresses():
    with pytest.raises(RuntimeError):
        ingress_policy.publish_args(((8888, "http"),), "0.0.0.0")  # nosec B104
    with pytest.raises(RuntimeError):
        ingress_policy.publish_args(((8888, "http"),), "")


# --- The placement fence fails closed when a pre-placement peer cannot be removed ---


def _no_container_started(host):
    """No pull, no container: the only podman call is the abandon path's existence probe (a
    failed launch whose container exists keeps its fence until stop)."""
    assert not _started(host)
    podman_calls = [c[1:] for c in host.calls if os.path.basename(c[0]) == "podman"]
    assert podman_calls == [["container", "exists", "chute-config-1"]]


@pytest.mark.asyncio
async def test_deploy_is_refused_when_pre_placement_peer_removal_fails(tmp_path, guest):
    """`wg set ... remove` fails for the previous principal's peer: the deploy is refused before
    any pull/run, the placement is abandoned (no stamp), no workload rule file and no bridge dir
    exist, and the peer is still on the interface: nothing runs beside it."""
    host = _host_like(guest, wg_rc=1)
    config = _config(host)
    state = _write_peers(config.wg_peer_state_path, {"minerX=": "10.66.0.2"}, None)
    host.kernel_peers = {"minerX="}
    runner = ChuteRunner(config, None, "td", owner_hotkey="hk")
    with pytest.raises(RuntimeError, match="placement fence failed"):
        await _deploy(runner, host, _deploy_data([{"port": 8888, "proto": "http"}]))
    _no_container_started(host)
    after = state.load()
    assert after["placed_at"] is None and after["placed_config_id"] is None
    assert host.kernel_peers == {"minerX="}
    assert host.tcp == set() and host.udp == set()
    assert not Path(config.ingress_workload_state_path).exists()
    assert not (tmp_path / "jobssh" / "config-1").exists()


@pytest.mark.asyncio
async def test_deploy_is_refused_when_wg_show_fails_during_the_fence(tmp_path, guest):
    """The kernel listing is unknown: a peer the map lost cannot be proven removed, so the fence
    must not claim a clean placement."""
    host = _host_like(guest)
    host.wg_show_rc = 1
    config = _config(host)
    state = _write_peers(config.wg_peer_state_path, {}, None)
    host.kernel_peers = {"lostC="}  # in the kernel, not in the map
    runner = ChuteRunner(config, None, "td", owner_hotkey="hk")
    with pytest.raises(RuntimeError, match="could not list the WireGuard peers"):
        await _deploy(runner, host, _deploy_data([{"port": 8888, "proto": "http"}]))
    _no_container_started(host)
    assert state.load()["placed_at"] is None
    assert host.kernel_peers == {"lostC="}


@pytest.mark.asyncio
async def test_failed_fence_is_retried_and_succeeds_on_the_next_deploy_of_the_same_config_id(
    tmp_path, guest
):
    """A transient wg failure is not sticky: the map was restored, so a redelivery of the same
    config_id re-fences (re-attempts the removal) instead of short-circuiting."""
    host = _host_like(guest, wg_rc=1)
    config = _config(host)
    state = _write_peers(config.wg_peer_state_path, {"minerX=": "10.66.0.2"}, None)
    host.kernel_peers = {"minerX="}
    runner = ChuteRunner(config, None, "td", owner_hotkey="hk")
    with pytest.raises(RuntimeError, match="placement fence failed"):
        await _deploy(runner, host, _deploy_data([{"port": 8888, "proto": "http"}]))
    host.wg_rc = 0
    host.calls.clear()
    result = await _deploy(
        runner, host, _deploy_data([{"port": 8888, "proto": "http"}])
    )
    assert result["status"] == "deployed"
    assert ["wg", "set", "wg0", "peer", "minerX=", "remove"] in host.calls
    assert host.kernel_peers == set()
    after = state.load()
    assert after["peers"] == {} and after["placed_config_id"] == "config-1"
    assert isinstance(after["placed_at"], int)
    assert _podman_run(host)


@pytest.mark.asyncio
async def test_partial_fence_failure_keeps_only_the_unremoved_peer_in_the_map(tmp_path):
    """Fence level: two peers, one removal fails -> the map keeps exactly the failed one under
    the previous stamp (none here), never the new one; a retry re-attempts the removal.
    """
    state = PeerState(str(tmp_path / "peers.json"))
    _write_peers(state.path, {"okA=": "10.66.0.2", "badB=": "10.66.0.3"}, None)
    kernel = {"okA=", "badB="}
    calls = []

    async def wg(cmd):
        calls.append(cmd)
        if cmd[1] == "show":
            return 0, "".join(k + "\n" for k in sorted(kernel)), ""
        if cmd[4] == "badB=":
            return 1, "", "Unable to modify interface: No such device"
        kernel.discard(cmd[4])
        return 0, "", ""

    with pytest.raises(RuntimeError, match="could not remove 1 pre-placement"):
        await wg_peers.fence_placement(
            str(state.path), "wg0", "cfg-new", runner=wg, now=100
        )
    doc = state.load()
    assert set(doc["peers"]) == {"badB="}
    assert doc["peers"]["badB="]["ip"] == "10.66.0.3"
    assert doc["placed_at"] is None and doc["placed_config_id"] is None
    assert kernel == {"badB="}
    n = len(calls)
    with pytest.raises(RuntimeError, match="placement fence failed"):
        await wg_peers.fence_placement(
            str(state.path), "wg0", "cfg-new", runner=wg, now=101
        )
    assert ["wg", "set", "wg0", "peer", "badB=", "remove"] in calls[n:]
    # A previous placement's stamp (workload A ended without stop) is kept, never the new one:
    # the fence refuses a placement beside a retained one before any mutation.
    _write_peers(state.path, {"badB=": "10.66.0.3"}, 1_700_000_000, "cfg-A")
    n = len(calls)
    with pytest.raises(
        RuntimeError, match="previous WireGuard placement has not completed"
    ):
        await wg_peers.fence_placement(
            str(state.path), "wg0", "cfg-B", runner=wg, now=102
        )
    assert calls[n:] == []
    doc = state.load()
    assert doc["placed_config_id"] == "cfg-A" and doc["placed_at"] == 1_700_000_000
    assert set(doc["peers"]) == {"badB="}


@pytest.mark.asyncio
async def test_exception_inside_the_fence_leaves_no_stamp(tmp_path, guest):
    """A missing `wg` binary (FileNotFoundError from the runner) inside the fence: the deploy is
    refused, the map is not stamped for a workload that never ran, nothing runs."""
    host = _host_like(guest)
    real_run = host.run

    async def run(cmd, **kw):
        if cmd[:2] == ["wg", "set"]:
            host.calls.append(list(cmd))
            raise FileNotFoundError("wg")
        return await real_run(cmd, **kw)

    host.run = run  # type: ignore[assignment]
    config = _config(host)
    state = _write_peers(config.wg_peer_state_path, {"minerX=": "10.66.0.2"}, None)
    host.kernel_peers = {"minerX="}
    runner = ChuteRunner(config, None, "td", owner_hotkey="hk")
    with pytest.raises(RuntimeError, match="placement fence failed"):
        await _deploy(runner, host, _deploy_data([{"port": 8888, "proto": "http"}]))
    _no_container_started(host)
    after = state.load()
    assert after["placed_at"] is None and after["placed_config_id"] is None
    # Fence level: an unexpected exception after the stamp restores the pre-fence document (an
    # idle map: only an idle map is stamped for a new placement).
    state2 = PeerState(str(tmp_path / "peers2.json"))
    _write_peers(state2.path, {"p=": "10.66.0.2"}, None)
    stamped = {}

    async def boom(cmd):
        stamped.update(json.loads(state2.path.read_text()))
        raise ValueError("unexpected")

    with pytest.raises(ValueError):
        await wg_peers.fence_placement(
            str(state2.path), "wg0", "cfg-B", runner=boom, now=5
        )
    assert (stamped["placed_config_id"], stamped["placed_at"]) == ("cfg-B", 5)
    doc = state2.load()
    assert doc["placed_config_id"] is None and doc["placed_at"] is None
    assert set(doc["peers"]) == {"p="}


def test_encrypted_image_launch_reserves_the_container_logging_port():
    """An owner-encrypted image's launch never publishes the container's logging port 8001 as a
    job port, even when its signed chute ports are others (the gate refuses to forward to 8001; a
    job port must not reopen it). A plain launch may use 8001 as a job port then."""

    ports = {"primary": 9000, "logging": 9001}
    encrypted = {
        "ports": ports,
        "image_encryption": {
            "scheme": "ocicrypt-jwe/v1",
            "config_digest": "sha256:" + "d" * 64,
            "recipient_spki_sha256": "e" * 64,
        },
    }
    assert ingress_policy.reserved_ports({"ports": ports}) == {9000, 9001, 8002}
    assert ingress_policy.reserved_ports(encrypted) == {9000, 9001, 8001, 8002}
    with pytest.raises(
        RuntimeError, match="job port 8001 collides with a reserved chute port"
    ):
        ingress_policy.normalize_job_ports(
            [{"port": 8001, "proto": "tcp"}], ingress_policy.reserved_ports(encrypted)
        )
    assert ingress_policy.normalize_job_ports(
        [{"port": 8001, "proto": "tcp"}],
        ingress_policy.reserved_ports({"ports": ports}),
    ) == ((8001, "tcp"),)
    # The usual signed ports: 8001 is reserved for both.
    assert ingress_policy.reserved_ports(
        {**encrypted, "ports": {"primary": 8000, "logging": 8001}}
    ) == ingress_policy.reserved_ports({"ports": {"primary": 8000, "logging": 8001}})


# --- runtime events (chutes-runtime-events/v1) ---------------------------------------------------


def _runtime_store(tmp_path):
    from chutes_guest_common import runtime_event_log
    from chutes_guest_common import runtime_events as rt
    from tests.unit.test_runtime_event_log import BOOT_RTMR3, FakeRegister, ready

    backend = FakeRegister("rtmr3", BOOT_RTMR3)
    store = runtime_event_log.Store("rtmr3", backend=backend, state_dir=tmp_path / "events")
    store.initialize()
    store.extend(rt.AGENT_READY, ready())
    runtime_event_log.activate(store)
    return store, backend


def _labels(store):
    from chutes_guest_common import runtime_events as rt

    return [item["label"].removeprefix(rt.PREFIX) for item in store.document()["events"]]


@pytest.mark.asyncio
async def test_runtime_events_record_each_placement_before_it_runs_and_its_teardown(
    tmp_path, guest
):
    """With runtime events the placement enters the register under the fence, before the pull;
    stop records the teardown; the next tenant's placement follows; a redelivery adds nothing."""
    from chutes_guest_common import runtime_event_log
    from chutes_guest_common import runtime_events as rt

    store, backend = _runtime_store(tmp_path)
    try:
        config = _config(guest)
        runner = ChuteRunner(config, None, "td", owner_hotkey="hk")
        await _deploy(runner, guest, _deploy_data([], config_id="config-1"))
        assert _labels(store) == ["agent-ready", "placement"]
        await _deploy(runner, guest, _deploy_data([], config_id="config-1"))
        assert _labels(store) == ["agent-ready", "placement"]
        assert (await _stop(runner, guest, "config-1"))["status"] == "stopped"
        await _deploy(runner, guest, _deploy_data([], config_id="config-2"))
        assert _labels(store) == ["agent-ready", "placement", "teardown", "placement"]
        state = rt.verify_log(
            store.document(),
            register="rtmr3",
            baseline=store.document()["baseline"],
            quoted=backend.read().hex(),
        )
        assert state.current["config_id"] == "config-2" and state.earlier_placements == 1
        assert state.current["container_manifest_digest"].startswith("sha256:")
    finally:
        runtime_event_log.activate(None)


@pytest.mark.asyncio
async def test_runtime_events_refuse_a_deploy_after_guest_ops_before_the_stamp(tmp_path, guest):
    """An operator guest login recorded in this boot's register refuses the deploy inside the
    fence's preflight: no stamp, no pull, no run, no placement event."""
    from chutes_guest_common import runtime_event_log
    from chutes_guest_common import runtime_events as rt

    store, _backend = _runtime_store(tmp_path)
    try:
        store.extend(
            rt.GUEST_OPS,
            {
                "boot_id": "b",
                "server_id": "td",
                "enrollment_generation": 1,
                "jti_sha256": "02" * 32,
                "ssh_key_sha256": None,
                "secrets": False,
            },
        )
        config = _config(guest)
        state = _write_peers(config.wg_peer_state_path, {}, None)
        runner = ChuteRunner(config, None, "td", owner_hotkey="hk")
        with pytest.raises(RuntimeError, match="guest_ops_seen"):
            await _deploy(runner, guest, _deploy_data([{"port": 8888, "proto": "http"}]))
        assert not _started(guest)
        assert state.load()["placed_at"] is None
        assert _labels(store) == ["agent-ready", "guest-ops"]
    finally:
        runtime_event_log.activate(None)
