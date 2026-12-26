"""The sandbox namespace and its table.

The fake-host tests run everywhere. The semantic tests need root, ``ip`` and ``nft`` and create a
scratch network namespace; without root they are skipped with a reason and reported "not run".
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import uuid
from pathlib import Path

import pytest
from chutes_sandbox import network
from chutes_sandbox.errors import NamespaceFailed, ReadbackMismatch

from .fakes import FakeTD, payload

REPO = Path(__file__).resolve().parents[3]
TEMPLATE = REPO / "ansible/guest/roles/sandbox-node/templates/sbx_egress.nft.j2"
SANDBOX_ID = payload()["sandbox_id"]
NAME = f"sbx-{SANDBOX_ID}"


def test_the_rendered_table_equals_the_template():
    from jinja2 import Environment, StrictUndefined

    rendered = (
        Environment(undefined=StrictUndefined, keep_trailing_newline=True)
        .from_string(TEMPLATE.read_text("utf-8"))
        .render()
    )
    assert rendered == network.TABLE_TEXT


def test_every_chain_closes_on_its_own_line():
    """nft -f refuses a rule followed by ``}`` on the same line."""
    for line in network.TABLE_TEXT.splitlines():
        stripped = line.strip()
        assert (
            stripped == "}" or not stripped.endswith("}") or stripped.endswith("{")
        ), line
    assert {"reject": {"type": "icmpx", "expr": "port-unreachable"}} in [
        expression
        for item in network.EXPECTED_RULESET
        for expression in item.get("rule", {}).get("expr", [])
    ]


def test_the_table_is_the_design_table():
    text = network.TABLE_TEXT
    # The only IPv6 rules keep ::1 local, beside each 127.0.0.0/8 rule
    assert [line.strip() for line in text.splitlines() if "ip6" in line] == [
        "ip6 daddr ::1 return",
        "ip6 daddr ::1 accept",
    ]
    assert "ip daddr 127.0.0.0/8 return" in text
    assert (
        "meta l4proto { tcp, udp } th dport 53 counter dnat ip to 127.0.0.53:53" in text
    )
    assert "meta l4proto tcp counter dnat ip to 127.0.0.1:15001" in text
    assert "meta l4proto udp counter reject" in text
    assert text.count("policy drop") == 1
    assert 'iifname "lo"' not in text and "oifname" not in text  # never all of lo


IN_NS = ["nsenter", f"--net=/run/netns/{NAME}", "--"]


def test_setup_commands_disable_ipv6_before_lo_comes_up():
    """Before lo comes up, IPv6 is off for ``all`` and ``default`` and on for ``lo`` alone, in that
    order (``all`` writes every interface's value, so ``lo`` comes last).
    """
    commands = network.setup_commands(SANDBOX_ID, "/etc/chutes-sandbox/sbx_egress.nft")
    assert commands[0] == ["ip", "netns", "add", NAME]
    lo_up = commands.index([*IN_NS, "ip", "link", "set", "lo", "up"])
    ipv6 = [i for i, c in enumerate(commands) if any("disable_ipv6" in a for a in c)]
    assert ipv6 and max(ipv6) < lo_up
    set_before = [a for c in commands[:lo_up] for a in c if "disable_ipv6=" in a]
    assert set_before == [
        "net.ipv6.conf.all.disable_ipv6=1",
        "net.ipv6.conf.default.disable_ipv6=1",
        "net.ipv6.conf.lo.disable_ipv6=0",
    ]
    assert [
        *IN_NS,
        "ip",
        "route",
        "add",
        "local",
        "0.0.0.0/0",
        "dev",
        "lo",
        "table",
        "local",
    ] in commands
    assert commands[-1] == [*IN_NS, "nft", "-f", "/etc/chutes-sandbox/sbx_egress.nft"]
    assert any(
        "net.ipv4.ip_unprivileged_port_start=0" in arg for c in commands for arg in c
    )


def test_every_namespace_command_enters_the_namespace_by_its_netns_file():
    """After ``ip netns add`` every setup and read-back command runs through ``nsenter
    --net=/run/netns/<name>`` (network namespace only), never ``ip -n`` or ``ip netns exec`` (each a
    copy of the mount namespace per command)."""
    commands = network.setup_commands(SANDBOX_ID, "/etc/chutes-sandbox/sbx_egress.nft")
    assert [c[:3] for c in commands[1:]] == [IN_NS] * (len(commands) - 1)
    assert len(commands) == 5
    assert network.in_namespace(NAME, "nft", "-j", "list", "ruleset") == [
        *IN_NS,
        "nft",
        "-j",
        "list",
        "ruleset",
    ]
    for command in commands:
        assert command[:3] != ["ip", "netns", "exec"] and command[:2] != ["ip", "-n"]


@pytest.mark.asyncio
async def test_the_read_back_runs_five_commands_in_the_namespace(tmp_path):
    """The links with their addresses (``addr``, formerly ``link``), both route tables, the
    ruleset and the four sysctls in one ``sysctl -n`` (in ``SYSCTLS``' order), each through
    ``nsenter``."""
    td = FakeTD(tmp_path)
    await network.create_namespace(td.host, SANDBOX_ID)
    td.calls.clear()
    readback = await network.readback_namespace(td.host, SANDBOX_ID)
    assert readback["sysctls"] == network.SYSCTLS
    assert td.calls == [
        [*IN_NS, "ip", "-j", "addr", "show"],
        [*IN_NS, "ip", "-4", "-j", "route", "show", "table", "all"],
        [*IN_NS, "ip", "-6", "-j", "route", "show", "table", "all"],
        [*IN_NS, "nft", "-j", "list", "ruleset"],
        [*IN_NS, "sysctl", "-n", *network.SYSCTLS],
    ]


@pytest.mark.asyncio
async def test_a_namespace_that_is_not_there_fails_the_read_back(tmp_path):
    """nsenter opens ``/run/netns/<name>`` first: a namespace never made (or deleted) is
    ``namespace_failed``, as ``ip -n`` refused it."""
    td = FakeTD(tmp_path)
    with pytest.raises(NamespaceFailed):
        await network.readback_namespace(td.host, SANDBOX_ID)


@pytest.mark.asyncio
@pytest.mark.parametrize("lines", [3, 5])
async def test_a_sysctl_read_back_with_a_value_missing_or_extra_is_a_mismatch(
    tmp_path, lines
):
    td = FakeTD(tmp_path)
    original_netns = td._in_netns

    def in_netns(argv):
        result = original_netns(argv)
        if argv[:2] == ["sysctl", "-n"]:
            values = result.stdout.splitlines()
            values = values[:lines] if lines < len(values) else [*values, "1"]
            result.stdout = "".join(value + "\n" for value in values)
        return result

    td._in_netns = in_netns
    with pytest.raises(ReadbackMismatch):
        await network.create_namespace(td.host, SANDBOX_ID)


@pytest.mark.asyncio
async def test_create_and_read_back_on_the_fake_host(tmp_path):
    td = FakeTD(tmp_path)
    readback = await network.create_namespace(td.host, SANDBOX_ID)
    assert readback["netns"] == NAME
    assert NAME in td.netns


@pytest.mark.asyncio
@pytest.mark.parametrize("extra", ["link", "route", "rule", "sysctl", "ipv6"])
async def test_an_extra_interface_route_rule_or_sysctl_fails(tmp_path, extra):
    td = FakeTD(tmp_path)
    original_ip_json = td._ip_json
    original_netns = td._in_netns

    def ip_json(argv):
        value = json.loads(original_ip_json(argv))
        if extra == "link" and "addr" in argv:  # Links read with addresses
            value.append({"ifname": "eth0", "flags": ["UP"]})
        if extra == "route" and "route" in argv and "-6" not in argv:
            value.append({"type": "unicast", "dst": "10.0.0.0/8", "dev": "lo"})
        if extra == "ipv6" and "-6" in argv:
            # Lo's ::1 routes are admitted; any other IPv6 route is not
            value.append({"type": "unicast", "dst": "2001:db8::/32", "dev": "lo"})
        return json.dumps(value)

    def in_netns(argv):
        result = original_netns(argv)
        if extra == "rule" and argv[:2] == ["nft", "-j"]:
            ruleset = json.loads(result.stdout)
            ruleset["nftables"].append(
                {
                    "rule": {
                        "family": "inet",
                        "table": "sbx_egress",
                        "chain": "filter_out",
                        "handle": 99,
                        "expr": [{"accept": None}],
                    }
                }
            )
            result.stdout = json.dumps(ruleset)
        if extra == "sysctl" and argv[:2] == ["sysctl", "-n"]:
            # one IPv6 switch reads back otherwise than set (``all`` on)
            values = result.stdout.splitlines()
            values[argv[2:].index("net.ipv6.conf.all.disable_ipv6")] = "0"
            result.stdout = "".join(value + "\n" for value in values)
        return result

    td._ip_json = ip_json
    td._in_netns = in_netns
    with pytest.raises(ReadbackMismatch):
        await network.create_namespace(td.host, SANDBOX_ID)


@pytest.mark.asyncio
async def test_a_failing_command_is_namespace_failed(tmp_path):
    td = FakeTD(tmp_path)
    td.fail("ip netns add")
    with pytest.raises(NamespaceFailed):
        await network.create_namespace(td.host, SANDBOX_ID)


def test_counters_read_the_reject_and_final_drop():
    items = []
    for item in network.EXPECTED_RULESET:
        item = json.loads(json.dumps(item))
        rule = item.get("rule")
        if rule and rule["chain"] == "filter_out":
            for expression in rule["expr"]:
                if "counter" in expression:
                    expression["counter"] = {
                        "packets": 7 if any("reject" in e for e in rule["expr"]) else 3,
                        "bytes": 1,
                    }
        items.append(item)
    assert network.counters({"nftables": items}) == {"udp_drops": 7, "icmp_drops": 3}
    assert network.normalise_ruleset({"nftables": items}) == network.EXPECTED_RULESET


# --- root-only semantic tests ----------------------------------------------------------------

ROOT_TOOLS = os.geteuid() == 0 and shutil.which("ip") and shutil.which("nft")
root_only = pytest.mark.skipif(
    not ROOT_TOOLS,
    reason="not run: needs root, ip and nft (a scratch network namespace)",
)


@pytest.fixture
def scratch_netns(tmp_path):
    sandbox_id = str(uuid.uuid4())
    name = network.netns_name(sandbox_id)
    table = tmp_path / "sbx_egress.nft"
    table.write_text(network.TABLE_TEXT)
    for argv in network.setup_commands(sandbox_id, str(table)):
        subprocess.run(argv, check=True)
    try:
        yield name
    finally:
        subprocess.run(["ip", "netns", "delete", name], check=False)


def _in(name, code, timeout=10):
    return subprocess.run(
        ["ip", "netns", "exec", name, sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=timeout,
    )


@root_only
def test_root_the_real_readback_equals_the_expected_state(scratch_netns):
    routes = json.loads(
        subprocess.run(
            ["ip", "-n", scratch_netns, "-4", "-j", "route", "show", "table", "all"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    assert {network._route_key(r) for r in routes} == network.EXPECTED_ROUTES
    ruleset = json.loads(
        subprocess.run(
            ["ip", "netns", "exec", scratch_netns, "nft", "-j", "list", "ruleset"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    assert network.normalise_ruleset(ruleset) == network.EXPECTED_RULESET


ROOT_NSENTER = ROOT_TOOLS and shutil.which("nsenter") and shutil.which("sysctl")


@pytest.mark.skipif(
    not ROOT_NSENTER,
    reason="not run: needs root, ip, nft, nsenter and sysctl (a scratch network namespace)",
)
def test_root_nsenter_reads_what_ip_netns_exec_reads(scratch_netns):
    """On a real kernel: the namespace made by ``setup_commands`` (nsenter)
    reads back through ``nsenter --net=`` exactly as through ``ip -n`` and ``ip netns exec`` (the
    forms before): the same links, routes and ruleset (handles and counters aside), and the four
    sysctls set, in one ``sysctl -n``, one value per line in the keys' order."""

    def out(argv):
        return subprocess.run(argv, capture_output=True, text=True, check=True).stdout

    def through_ip(*argv):
        return ["ip", "-n", scratch_netns, *argv]

    def through_exec(*argv):
        return ["ip", "netns", "exec", scratch_netns, *argv]

    def through_nsenter(*argv):
        return network.in_namespace(scratch_netns, *argv)

    for argv in (
        ("-j", "link", "show"),
        ("-j", "addr", "show"),
        ("-4", "-j", "route", "show", "table", "all"),
        ("-6", "-j", "route", "show", "table", "all"),
    ):
        before = json.loads(out(through_ip(*argv)) or "[]")
        assert json.loads(out(through_nsenter("ip", *argv)) or "[]") == before, argv
    before = network.normalise_ruleset(
        json.loads(out(through_exec("nft", "-j", "list", "ruleset")))
    )
    after = network.normalise_ruleset(
        json.loads(out(through_nsenter("nft", "-j", "list", "ruleset")))
    )
    assert after == before and after
    one_by_one = [
        out(through_exec("sysctl", "-n", key)).strip() for key in network.SYSCTLS
    ]
    together = out(through_nsenter("sysctl", "-n", *network.SYSCTLS)).splitlines()
    assert together == one_by_one == list(network.SYSCTLS.values())
    # nsenter's command runs in the scratch namespace, not in the test's own
    inside = out(through_nsenter("readlink", "/proc/self/ns/net")).strip()
    assert inside == out(through_exec("readlink", "/proc/self/ns/net")).strip()
    assert inside != os.readlink("/proc/self/ns/net")


@pytest.mark.skipif(
    not ROOT_NSENTER,
    reason="not run: needs root, ip, nft, nsenter and sysctl (a scratch network namespace)",
)
def test_root_a_sysctl_write_with_an_unknown_key_fails_the_command(scratch_netns):
    """A ``sysctl -w`` of several keys fails as a whole when one cannot be written, so a merged
    setup command never passes with a switch unset."""
    result = subprocess.run(
        network.in_namespace(
            scratch_netns,
            "sysctl",
            "-q",
            "-w",
            "net.ipv6.conf.all.disable_ipv6=1",
            "net.ipv4.no_such_key_sc4p2=1",
        ),
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0, result


@root_only
def test_root_dns_to_any_address_reaches_the_td_resolver(scratch_netns):
    code = (
        "import socket\n"
        "s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.bind(('127.0.0.53', 53))\n"
        "c = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); c.settimeout(3)\n"
        "c.sendto(b'q', ('8.8.8.8', 53))\n"
        "data, peer = s.recvfrom(64); s.sendto(b'a', peer)\n"
        "print(c.recvfrom(64)[0].decode())\n"
    )
    assert _in(scratch_netns, code).stdout.strip() == "a"


@root_only
def test_root_tcp_to_a_public_address_lands_on_the_broker(scratch_netns):
    code = (
        "import socket\n"
        "b = socket.socket(); b.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)\n"
        "b.bind(('127.0.0.1', 15001)); b.listen()\n"
        "c = socket.create_connection(('93.184.216.34', 443), timeout=3)\n"
        "conn, _ = b.accept(); raw = conn.getsockopt(socket.SOL_IP, 80, 16)\n"
        "print(socket.inet_ntoa(raw[4:8]), int.from_bytes(raw[2:4], 'big'))\n"
    )
    assert _in(scratch_netns, code).stdout.split() == ["93.184.216.34", "443"]


@root_only
def test_root_other_udp_is_rejected(scratch_netns):
    code = (
        "import socket\n"
        "c = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); c.settimeout(3)\n"
        "c.connect(('8.8.8.8', 123)); c.send(b'x')\n"
        "try:\n    c.recv(8)\nexcept ConnectionRefusedError:\n    print('refused')\n"
        "except OSError as e:\n    print(type(e).__name__)\n"
    )
    assert _in(scratch_netns, code).stdout.strip() == "refused"


@root_only
def test_root_loopback_servers_stay_local_and_reserved_ports_are_taken(scratch_netns):
    code = (
        "import socket\n"
        "s = socket.socket(); s.bind(('127.0.0.1', 80)); s.listen()\n"
        "c = socket.create_connection(('127.0.0.1', 80), timeout=3); s.accept()\n"
        "r = socket.socket(); r.bind(('127.0.0.1', 15001)); r.listen()\n"
        "t = socket.socket()\n"
        "try:\n    t.bind(('127.0.0.1', 15001)); print('bound')\n"
        "except OSError as e:\n    print(e.errno)\n"
    )
    import errno

    assert _in(scratch_netns, code).stdout.strip() == str(errno.EADDRINUSE)
    assert socket.AF_INET


# The runner table (the relay DNAT to the measured endpoint) -------------------------

RUNNER_TEMPLATE = (
    REPO / "ansible/guest/roles/sandbox-node/templates/sbx_egress_runner.nft.j2"
)
API = {"address": "198.51.100.10", "port": 9443}


def test_the_rendered_runner_table_equals_the_template():
    from jinja2 import Environment, StrictUndefined

    for trim in (False, True):
        rendered = (
            Environment(
                undefined=StrictUndefined, keep_trailing_newline=True, trim_blocks=trim
            )
            .from_string(RUNNER_TEMPLATE.read_text("utf-8"))
            .render(sandbox_api_endpoint="198.51.100.10:9443")
        )
        assert rendered == network.runner_table_text(API)


def test_the_rendered_unanswered_table_equals_the_template():
    """A static file: it holds no template expression, and it is the runtime's own table."""
    template = REPO / (
        "ansible/guest/roles/sandbox-node/templates/sbx_egress_unanswered.nft.j2"
    )
    text = template.read_text("utf-8")
    assert "{{" not in text and "{%" not in text
    assert text == network.unanswered_table_text()


def test_the_runner_table_adds_one_rule_ahead_of_the_broker_dnat():
    v1 = network.TABLE_TEXT.splitlines()
    runner = network.runner_table_text(API).splitlines()
    added = [line for line in runner if line not in v1]
    assert added == [
        "    ip daddr 198.51.100.10 tcp dport 9443 counter dnat ip to 127.0.0.1:15002"
    ]
    assert runner.index(added[0]) + 1 == runner.index(
        "    meta l4proto tcp counter dnat ip to 127.0.0.1:15001"
    )
    assert [line for line in runner if line != added[0]] == v1


def test_the_expected_runner_ruleset_is_v1_plus_the_relay_rule():
    assert network.expected_ruleset() == network.EXPECTED_RULESET
    v1 = network.EXPECTED_RULESET
    runner = network.expected_ruleset(API)
    assert len(runner) == len(v1) + 1
    extra = [item for item in runner if item not in v1]
    assert len(extra) == 1
    expr = extra[0]["rule"]["expr"]
    assert expr[0]["match"]["right"] == "198.51.100.10"
    assert expr[1]["match"]["right"] == 9443
    assert expr[-1] == {"dnat": {"family": "ip", "addr": "127.0.0.1", "port": 15002}}
    broker = next(
        index
        for index, item in enumerate(runner)
        if item.get("rule", {}).get("expr", [{}])[-1].get("dnat", {}).get("port")
        == 15001
    )
    assert runner[broker - 1] is extra[0] or runner[broker - 1] == extra[0]


@pytest.mark.asyncio
async def test_a_runner_namespace_loads_and_reads_back_the_runner_table(tmp_path):
    td = FakeTD(tmp_path)
    readback = await network.create_namespace(td.host, SANDBOX_ID, api_endpoint=API)
    assert readback["netns"] == NAME
    assert td.loaded_tables == [str(td.paths.etc_sandbox / "sbx_egress_runner.nft")]


@pytest.mark.asyncio
async def test_a_v1_namespace_never_loads_the_runner_table(tmp_path):
    td = FakeTD(tmp_path)
    await network.create_namespace(td.host, SANDBOX_ID)
    assert td.loaded_tables == [str(td.paths.etc_sandbox / "sbx_egress.nft")]


@pytest.mark.asyncio
async def test_a_runner_readback_without_the_relay_rule_fails(tmp_path):
    td = FakeTD(tmp_path)
    td.ruleset = {
        "nftables": [{"metainfo": {"version": "1.1.3"}}]
        + json.loads(json.dumps(network.EXPECTED_RULESET))
    }
    with pytest.raises(ReadbackMismatch):
        await network.create_namespace(td.host, SANDBOX_ID, api_endpoint=API)


@pytest.mark.asyncio
async def test_a_runner_readback_to_another_endpoint_fails(tmp_path):
    td = FakeTD(tmp_path)
    await network.create_namespace(td.host, SANDBOX_ID, api_endpoint=API)
    with pytest.raises(ReadbackMismatch):
        await network.readback_namespace(
            td.host, SANDBOX_ID, api_endpoint={"address": "198.51.100.11", "port": 9443}
        )


@pytest.mark.asyncio
async def test_a_v1_readback_of_the_runner_table_fails(tmp_path):
    td = FakeTD(tmp_path)
    await network.create_namespace(td.host, SANDBOX_ID, api_endpoint=API)
    with pytest.raises(ReadbackMismatch):
        await network.readback_namespace(td.host, SANDBOX_ID)


# IPv6 loopback only ---------------------------------------------------------

HOSTS_FILE = REPO / "ansible/guest/roles/sandbox-node/files/hosts"


def test_the_hosts_file_names_localhost_on_both_loopbacks_as_docker_does():
    assert HOSTS_FILE.read_text("utf-8") == (
        "127.0.0.1 localhost sandbox\n::1 localhost ip6-localhost ip6-loopback\n"
    )


def test_the_sysctls_turn_ipv6_on_for_lo_alone():
    assert network.SYSCTLS == {
        "net.ipv6.conf.all.disable_ipv6": "1",
        "net.ipv6.conf.default.disable_ipv6": "1",
        "net.ipv6.conf.lo.disable_ipv6": "0",
        "net.ipv4.ip_unprivileged_port_start": "0",
    }
    assert list(network.SYSCTLS).index("net.ipv6.conf.all.disable_ipv6") < list(
        network.SYSCTLS
    ).index("net.ipv6.conf.lo.disable_ipv6")


def test_the_expected_rulesets_keep_ipv6_loopback_and_nothing_else_of_ipv6():
    """Both tables (v1 and the runner's) accept IPv6 only to ::1; every other IPv6 packet meets
    filter_out's policy drop (UDP its reject): no rule names another IPv6 address or accepts by
    interface."""
    for ruleset in (
        network.EXPECTED_RULESET,
        network.expected_ruleset({"address": "198.51.100.10", "port": 9443}),
    ):
        ip6 = [
            (item["rule"]["chain"], item["rule"]["expr"])
            for item in ruleset
            if "ip6" in json.dumps(item)
        ]
        loopback6 = {
            "match": {
                "op": "==",
                "left": {"payload": {"protocol": "ip6", "field": "daddr"}},
                "right": "::1",
            }
        }
        assert ip6 == [
            ("nat_out", [loopback6, {"return": None}]),
            ("filter_out", [loopback6, {"accept": None}]),
        ]
        chains = [item["chain"] for item in ruleset if "chain" in item]
        assert [c["policy"] for c in chains if c["name"] == "filter_out"] == ["drop"]
        accepts = [
            item["rule"]["expr"]
            for item in ruleset
            if "rule" in item
            and item["rule"]["chain"] == "filter_out"
            and {"accept": None} in item["rule"]["expr"]
        ]
        assert len(accepts) == 3  # established/related, 127.0.0.0/8, ::1
    assert "ip6 daddr ::1 accept" in RUNNER_TEMPLATE.read_text("utf-8")


def _readback_with(tmp_path, change):
    td = FakeTD(tmp_path)
    original = td._ip_json

    def ip_json(argv):
        return json.dumps(change(argv, json.loads(original(argv))))

    td._ip_json = ip_json
    return td


@pytest.mark.asyncio
async def test_the_read_back_holds_lo_to_127_0_0_1_and_1_exactly(tmp_path):
    td = FakeTD(tmp_path)
    readback = await network.create_namespace(td.host, SANDBOX_ID)
    assert readback["sysctls"]["net.ipv6.conf.lo.disable_ipv6"] == "0"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [
        "no_ipv6_loopback",
        "link_local",
        "global_v6",
        "extra_v4",
        "v6_scope_global",
        "twice",
    ],
)
async def test_any_other_address_on_lo_or_none_of_1_fails(tmp_path, case):
    def change(argv, value):
        if "addr" not in argv:
            return value
        info = value[0]["addr_info"]
        if case == "no_ipv6_loopback":
            value[0]["addr_info"] = [a for a in info if a["family"] == "inet"]
        elif case == "link_local":
            info.append(
                {
                    "family": "inet6",
                    "local": "fe80::1",
                    "prefixlen": 64,
                    "scope": "link",
                }
            )
        elif case == "global_v6":
            info.append(
                {
                    "family": "inet6",
                    "local": "2001:db8::5",
                    "prefixlen": 64,
                    "scope": "global",
                }
            )
        elif case == "extra_v4":
            info.append(
                {
                    "family": "inet",
                    "local": "10.9.0.1",
                    "prefixlen": 8,
                    "scope": "global",
                }
            )
        elif case == "v6_scope_global":
            info[1]["scope"] = "global"
        elif case == "twice":
            info.append(dict(info[1]))
        return value

    td = _readback_with(tmp_path, change)
    with pytest.raises(ReadbackMismatch, match="lo holds the addresses"):
        await network.create_namespace(td.host, SANDBOX_ID)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "routes, admitted",
    [
        ([("local", "::1", "local", "lo")], True),
        ([("local", "::1", "local", "lo"), (None, "::1", None, "lo")], True),
        ([], False),
        ([(None, "::1", None, "lo")], False),
        ([("local", "::1", "local", "lo"), ("local", "::1", "local", "lo")], False),
        ([("local", "::1", "local", "lo"), (None, "default", None, "lo")], False),
        ([("local", "::1", "local", "lo"), (None, "fe80::/64", None, "lo")], False),
        ([("local", "::1", "local", "eth0")], False),
        (
            [("local", "::1", "local", "lo"), ("local", "2001:db8::1", "local", "lo")],
            False,
        ),
    ],
)
async def test_the_ipv6_routes_are_los_1_only(tmp_path, routes, admitted):
    """Every IPv6 route is on lo and names ::1: its ``local`` route always, a ``main``-table one
    (iproute2 omits ``type`` unicast and ``table`` main) admitted, nothing else."""

    def change(argv, value):
        if "-6" not in argv:
            return value
        out = []
        for kind, dst, table, dev in routes:
            route = {"dst": dst, "dev": dev, "protocol": "kernel"}
            if kind is not None:
                route["type"] = kind
            if table is not None:
                route["table"] = table
            out.append(route)
        return out

    td = _readback_with(tmp_path, change)
    if admitted:
        await network.create_namespace(td.host, SANDBOX_ID)
    else:
        with pytest.raises(ReadbackMismatch, match="the namespace IPv6 routes are"):
            await network.create_namespace(td.host, SANDBOX_ID)


@root_only
def test_root_ipv6_loopback_works_and_no_other_ipv6_leaves(scratch_netns):
    """On a real kernel, the namespace ``setup_commands`` makes: lo holds exactly 127.0.0.1/8 and
    ::1/128, every IPv6 route is lo's ::1, a server bound on [::1] is reached on [::1], and a
    connect or send to any other IPv6 address fails ENETUNREACH (no IPv6 path out), while IPv4
    keeps its path (a TCP connect elsewhere still lands on the broker's address)."""
    addrs = json.loads(
        subprocess.run(
            ["ip", "-n", scratch_netns, "-j", "addr", "show"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    assert [a["ifname"] for a in addrs] == ["lo"]
    assert {
        (i["family"], i["local"], i["prefixlen"], i["scope"])
        for i in addrs[0]["addr_info"]
    } == network.LOOPBACK_ADDRESSES
    routes6 = json.loads(
        subprocess.run(
            ["ip", "-n", scratch_netns, "-6", "-j", "route", "show", "table", "all"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    keys = {network._route_key(r) for r in routes6}
    assert network.EXPECTED_ROUTES6 <= keys <= network.ADMITTED_ROUTES6
    assert all(r["dev"] == "lo" for r in routes6)
    probe = _in(
        scratch_netns,
        "import errno, json, socket\n"
        "out = {}\n"
        "s = socket.socket(socket.AF_INET6); s.bind(('::1', 0)); s.listen(1)\n"
        "c = socket.create_connection(('::1', s.getsockname()[1]), timeout=3)\n"
        "a, peer = s.accept(); c.sendall(b'ping'); out['echo'] = a.recv(4).decode()\n"
        "out['peer'] = peer[0]\n"
        "for name, family, kind, target in (\n"
        "        ('tcp6', socket.AF_INET6, socket.SOCK_STREAM, ('2001:db8::1', 80)),\n"
        "        ('udp6', socket.AF_INET6, socket.SOCK_DGRAM, ('2001:db8::1', 53)),\n"
        "        ('tcp4', socket.AF_INET, socket.SOCK_STREAM, ('192.0.2.1', 80))):\n"
        "    x = socket.socket(family, kind); x.settimeout(3)\n"
        "    try:\n"
        "        x.connect(target) if kind == socket.SOCK_STREAM else x.sendto(b'x', target)\n"
        "        out[name] = 'sent'\n"
        "    except OSError as e:\n"
        "        out[name] = errno.errorcode[e.errno]\n"
        "print(json.dumps(out))\n",
    )
    assert probe.returncode == 0, probe.stderr
    assert json.loads(probe.stdout) == {
        "echo": "ping",
        "peer": "::1",
        "tcp6": "ENETUNREACH",
        "udp6": "ENETUNREACH",
        # IPv4 keeps its path: the broker's DNAT (nothing listens in this namespace)
        "tcp4": "ECONNREFUSED",
    }
