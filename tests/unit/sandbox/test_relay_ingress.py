"""The model relay port of a variant run's runner (TCP 18443) in the sandbox class's own relay
ingress: the sandbox-node role's ``templates/sbx_relay_ingress.nft.j2``, rendered on the image
that sets ``sandbox_relay_ingress_from`` (the standard TDX sandbox site image) and loaded at boot by
``chutes-sandbox-relay-ingress.service`` after the base ingress policy.

The relay ingress adds the port to the base policy's static ``validator_tcp`` set and loads its own
table (``inet chutes_sandbox_relay``): ``relay_input`` drops the port from anywhere but loopback and
the member network, ``relay_origin_guard`` drops every flow the relay's marked sockets start. No
chain of the base policy is edited, so it holds over any base ruleset that has that set, the
input chain of policy drop and the flushable workload sets and chains: every test renders the
base ruleset from the ``chutes-ingress-policy`` role this tree carries, with the site inventory's
values, and none depends on a relay rule in it.

The namespace tests load the rulesets in throwaway user and network namespaces (``unshare -rn``)
and skip, visibly, where that is not available. Function-based tests.
"""

from __future__ import annotations

import asyncio
import copy
import ipaddress
import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

import jinja2
import jinja2.meta
import pytest
import yaml
from chutes_sandboxd import runner_link

REPO = Path(__file__).resolve().parents[3]
GUEST = REPO / "ansible" / "guest"
INGRESS_ROLE = GUEST / "roles" / "chutes-ingress-policy"
ROLE = GUEST / "roles" / "sandbox-node"
TEMPLATE = "sbx_relay_ingress.nft.j2"
SITE = "inventory.sandbox-tdx-gcp-vms.yml"
UNIT = "chutes-sandbox-relay-ingress.service"
DROP_IN = "40-sandbox-relay-ingress.conf"
RELAY_FILE = "/etc/chutes-sandbox/relay-ingress.nft"


def _site_vars() -> dict:
    return yaml.safe_load((GUEST / SITE).read_text("utf-8"))["all"]["vars"]


# The site's member network, as its inventory names it (one of its platform endpoint networks).
SITE_NETWORK = _site_vars()["sandbox_relay_ingress_from"]


def _inventory_vars(name: str) -> dict:
    return yaml.safe_load((GUEST / name).read_text("utf-8"))["all"]["vars"]


def _environment(directory: Path, trim_blocks: bool) -> jinja2.Environment:
    return jinja2.Environment(
        loader=jinja2.FileSystemLoader(str(directory)),
        undefined=jinja2.StrictUndefined,
        keep_trailing_newline=True,
        trim_blocks=trim_blocks,
    )


def _render_base(variables: dict, trim_blocks: bool = True) -> str:
    """The base ingress policy as the build renders it for ``variables`` (an inventory's)."""
    defaults = yaml.safe_load((INGRESS_ROLE / "defaults" / "main.yml").read_text())
    defaults.setdefault("storage_node", False)
    environment = _environment(INGRESS_ROLE / "templates", trim_blocks)
    return environment.get_template("base.nft.j2").render(**{**defaults, **variables})


def _render_relay(network: str, trim_blocks: bool = True) -> str:
    environment = _environment(ROLE / "templates", trim_blocks)
    return environment.get_template(TEMPLATE).render(sandbox_relay_ingress_from=network)


def _site_rulesets() -> tuple[str, str]:
    site = _inventory_vars(SITE)
    return _render_base(site), _render_relay(site["sandbox_relay_ingress_from"])


def _statements(text: str) -> list[str]:
    return [
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]


def _tasks() -> list:
    return yaml.safe_load((ROLE / "tasks" / "main.yml").read_text("utf-8"))


# --- the rendered relay ingress -----------------------------------------------------------------


def test_the_relay_ingress_is_the_port_its_source_restriction_and_its_guard():
    """The set element, then the table: loopback and the member network pass, the port is
    dropped from anywhere else, and a marked socket's own flows are dropped; the only statement
    that names the base policy adds the port to its validator_tcp set (no chain of it is
    edited). Rendered the same with ansible's trim_blocks and without."""
    network = _inventory_vars(SITE)["sandbox_relay_ingress_from"]
    rendered = _render_relay(network)
    assert rendered == _render_relay(network, trim_blocks=False)
    assert runner_link.RELAY_PORT == 18443 and runner_link.RELAY_MARK == 0x00018443
    assert runner_link.RELAY_TABLE == "chutes_sandbox_relay"
    assert _statements(rendered) == [
        "add element inet chutes_ingress validator_tcp { 18443 }",
        "destroy table inet chutes_sandbox_relay",
        "table inet chutes_sandbox_relay {",
        "chain relay_input {",
        "type filter hook input priority filter - 10; policy accept;",
        'iifname "lo" accept',
        f"ip saddr {network} tcp dport 18443 accept",
        "tcp dport 18443 counter drop",
        "}",
        "chain relay_origin_guard {",
        "type filter hook output priority filter; policy accept;",
        "meta mark 0x00018443 ct direction original counter drop",
        "}",
        "}",
    ]
    assert [s for s in _statements(rendered) if "chutes_ingress" in s] == [
        "add element inet chutes_ingress validator_tcp { 18443 }"
    ]
    source = (ROLE / "templates" / TEMPLATE).read_text("utf-8")
    environment = jinja2.Environment()
    assert jinja2.meta.find_undeclared_variables(environment.parse(source)) == {
        "sandbox_relay_ingress_from"
    }


@pytest.mark.parametrize(
    "inventory", sorted(path.name for path in GUEST.glob("inventory.sandbox-*.yml"))
)
def test_no_sandbox_image_puts_the_relay_port_in_the_base_policy(inventory):
    """The base ingress policy every sandbox image renders carries no relay port and no relay
    chain: the port is the relay ingress's alone, whichever base role the tree carries.
    """
    variables = _inventory_vars(inventory)
    assert "chutes_ingress_relay_from" not in variables
    rendered = _render_base(variables)
    assert "18443" not in rendered and "relay" not in rendered


@pytest.mark.parametrize(
    "inventory", sorted(path.name for path in GUEST.glob("inventory.*.yml"))
)
def test_only_the_tdx_sandbox_site_image_sets_the_relay_ingress(inventory):
    """A variant run's runner binds a standard TDX member (the variant's TEEs are TDX; a variant
    member is never a runner), so only the TDX sandbox site inventory sets the member network,
    one of its platform endpoint networks; every other image renders no relay ingress.
    """
    variables = _inventory_vars(inventory)
    relay_from = variables.get("sandbox_relay_ingress_from", "")
    if inventory == SITE:
        assert relay_from != ""
        assert relay_from in variables["sandbox_platform_endpoint_cidrs"]
        assert ipaddress.IPv4Network(relay_from).is_private
    else:
        assert relay_from == "", inventory
    assert (
        yaml.safe_load((ROLE / "defaults" / "main.yml").read_text())[
            "sandbox_relay_ingress_from"
        ]
        == ""
    )


def _relay_gate() -> list[str]:
    (task,) = [
        task
        for task in _tasks()
        if task["name"]
        == "Admit the model relay port only where a variant run's runner can run"
    ]
    return task["ansible.builtin.assert"]["that"]


def _holds(conditions: list[str], variables: dict) -> bool:
    """Ansible conditions over ``variables`` (ansible's ``bool`` filter as test_snp_image's)."""
    environment = jinja2.Environment(undefined=jinja2.StrictUndefined)
    environment.filters["bool"] = lambda value: (
        value
        if isinstance(value, bool)
        else str(value).strip().lower() in ("1", "on", "true", "yes")
    )
    return all(
        bool(environment.compile_expression(condition)(**variables))
        for condition in conditions
    )


@pytest.mark.parametrize(
    "inventory, edits, admitted",
    [
        ("inventory.sandbox-tdx-gcp-vms.yml", {}, True),
        ("inventory.sandbox-snp-gcp-vms.yml", {}, True),  # sets none
        ("inventory.sandbox-openshell-tdx-gcp-vms.yml", {}, True),  # sets none
        (
            "inventory.sandbox-tdx-gcp-vms.yml",
            {"sandbox_relay_ingress_from": "0.0.0.0/0"},
            False,
        ),
        (
            "inventory.sandbox-snp-gcp-vms.yml",
            {"sandbox_relay_ingress_from": SITE_NETWORK},
            False,
        ),
        (
            "inventory.sandbox-openshell-tdx-gcp-vms.yml",
            {"sandbox_relay_ingress_from": SITE_NETWORK},
            False,
        ),
        # the base ingress policy role never carries the relay port
        (
            "inventory.sandbox-tdx-gcp-vms.yml",
            {"chutes_ingress_relay_from": SITE_NETWORK},
            False,
        ),
    ],
)
def test_the_sandbox_role_refuses_the_relay_port_on_any_other_image(
    inventory, edits, admitted
):
    variables = {**_inventory_vars(inventory), **edits}
    assert _holds(_relay_gate(), variables) is admitted


def test_the_role_installs_the_relay_ingress_on_that_image_only():
    """The measured file under /etc/chutes-sandbox, checked to load over the base ruleset (a dry
    run on the build VM), its unit and the agent's requirement on it (which starts the unit in the
    agent's boot transaction; the role enables nothing): each task only where the image sets the
    member network, after the base policy's file is there."""
    tasks = _tasks()
    names = [task["name"] for task in tasks]
    relay = [
        "Read the base ingress policy the relay ingress extends",
        "Refuse a relay ingress without the base ingress policy",
        "Install the relay ingress",
        "Check the relay ingress loads over the base ruleset (dry run, no kernel change)",
        "Install the relay ingress unit and the agent's requirement on it",
    ]
    start = names.index(relay[0])
    assert names[start : start + len(relay)] == relay
    for name in relay:
        assert tasks[names.index(name)]["when"] == "sandbox_relay_ingress_from != ''"
    stat = tasks[names.index(relay[0])]["ansible.builtin.stat"]
    assert stat["path"] == "/etc/chutes-ingress/base.nft"
    template = tasks[names.index(relay[2])]["ansible.builtin.template"]
    assert template == {
        "src": TEMPLATE,
        "dest": "{{ sandbox_etc }}/relay-ingress.nft",
        "owner": "root",
        "group": "root",
        "mode": "0644",
    }
    defaults = yaml.safe_load((ROLE / "defaults" / "main.yml").read_text())
    assert f"{defaults['sandbox_etc']}/relay-ingress.nft" == RELAY_FILE
    check = tasks[names.index(relay[3])]["ansible.builtin.command"]["argv"]
    assert check[:3] == [
        "sh",
        "-c",
        'cat /etc/chutes-ingress/base.nft "$1" | nft -c -f -',
    ]
    assert check[3:] == ["sh", "{{ sandbox_etc }}/relay-ingress.nft"]
    install = tasks[names.index(relay[4])]
    assert install["loop"] == [
        {"src": UNIT, "dest": f"/etc/systemd/system/{UNIT}"},
        {
            "src": DROP_IN,
            "dest": f"/etc/systemd/system/chutes-agent.service.d/{DROP_IN}",
        },
    ]
    assert not any("ansible.builtin.systemd" in task for task in tasks)


def _unit(name: str) -> dict:
    sections: dict = {}
    current = None
    for raw in (ROLE / "files" / name).read_text("utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            current = sections.setdefault(line[1:-1], [])
            continue
        key, _, value = line.partition("=")
        current.append((key, value))
    return sections


def _values(unit: dict, section: str, key: str) -> list[str]:
    return [value for name, value in unit[section] if name == key]


def test_the_unit_loads_the_file_after_the_base_policy_and_before_the_agent():
    """Loaded once the base policy is live and before networking and the agent (whose drop-in
    requires it, so the agent's boot transaction starts it; it is not enabled), at boot only, a
    failure powering the TD off as the base policy's does."""
    unit = _unit(UNIT)
    assert set(unit) == {"Unit", "Service"}
    assert _values(unit, "Unit", "DefaultDependencies") == ["no"]
    assert _values(unit, "Unit", "Requires") == ["chutes-ingress-policy.service"]
    (after,) = _values(unit, "Unit", "After")
    assert "chutes-ingress-policy.service" in after.split()
    (before,) = _values(unit, "Unit", "Before")
    assert {"network-pre.target", "chutes-agent.service"} <= set(before.split())
    assert _values(unit, "Unit", "AssertPathExists") == [RELAY_FILE]
    assert _values(unit, "Unit", "RefuseManualStop") == ["yes"]
    assert _values(unit, "Unit", "FailureAction") == ["poweroff-force"]
    assert _values(unit, "Service", "Type") == ["oneshot"]
    assert _values(unit, "Service", "RemainAfterExit") == ["yes"]
    assert _values(unit, "Service", "ExecStart") == [f"/usr/sbin/nft -f {RELAY_FILE}"]
    drop_in = _unit(DROP_IN)
    assert drop_in == {"Unit": [("Requires", UNIT), ("After", UNIT)]}


def test_systemd_analyze_verifies_the_unit(tmp_path):
    analyze = shutil.which("systemd-analyze")
    if analyze is None:
        pytest.skip("not run: systemd-analyze is absent")
    host_units = Path("/usr/lib/systemd/system")
    if not (host_units / "sysinit.target").exists():
        pytest.skip("not run: the host has no systemd unit tree to verify against")
    root = tmp_path / "root"
    units = root / "etc/systemd/system"
    units.mkdir(parents=True)
    shutil.copytree(host_units, root / "usr/lib/systemd/system", symlinks=True)
    shutil.copy(ROLE / "files" / UNIT, units / UNIT)
    for stub in ("chutes-ingress-policy.service", "chutes-agent.service"):
        (units / stub).write_text("[Service]\nType=oneshot\nExecStart=/usr/sbin/nft\n")
    (units / "chutes-agent.service.d").mkdir()
    shutil.copy(ROLE / "files" / DROP_IN, units / "chutes-agent.service.d" / DROP_IN)
    nft = root / "usr/sbin/nft"
    nft.parent.mkdir(parents=True, exist_ok=True)
    nft.write_text("#!/bin/sh\n")
    nft.chmod(0o755)
    result = subprocess.run(
        [analyze, "verify", f"--root={root}", UNIT, "chutes-agent.service"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0 and not result.stderr.strip(), result.stderr


# --- loaded in a network namespace --------------------------------------------------------------


def _namespace(script: str, *rulesets: str) -> subprocess.CompletedProcess:
    """``script`` (Python, this interpreter) in a throwaway user and network namespace with
    ``lo`` up and ``rulesets`` loaded in order, each by its own ``nft -f``; skipped, visibly,
    where nft, ip or unshare is missing or no user namespace can be made."""
    for tool in ("nft", "ip", "unshare"):
        if shutil.which(tool) is None:
            pytest.skip(f"{tool} is not installed")
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as work:
        loads = ""
        for index, ruleset in enumerate(rulesets):
            path = Path(work) / f"{index}.nft"
            path.write_text(ruleset)
            loads += f"nft -f {path} && "
        program = Path(work) / "probe.py"
        program.write_text(script)
        result = subprocess.run(
            [
                "unshare",
                "-rn",
                "sh",
                "-c",
                f"ip link set lo up && {loads}{sys.executable} -I -B {program}",
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )
    if result.returncode != 0 and "Operation not permitted" in result.stderr:
        pytest.skip("no user and network namespace here")
    return result


def test_the_relay_ingress_loads_over_the_base_ruleset_in_one_dry_run():
    """The build's check (``nft -c`` of the base ruleset and the relay ingress together), here
    in a throwaway namespace; and the relay ingress alone, without the base policy's set, does
    not load."""
    base, relay = _site_rulesets()
    for tool in ("nft", "unshare"):
        if shutil.which(tool) is None:
            pytest.skip(f"{tool} is not installed")
    result = subprocess.run(
        ["unshare", "-rn", "nft", "-c", "-f", "-"],
        input=base + relay,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if result.returncode != 0 and "Operation not permitted" in result.stderr:
        pytest.skip("no user namespace for nft -c here")
    assert result.returncode == 0, result.stderr
    alone = subprocess.run(
        ["unshare", "-rn", "nft", "-c", "-f", "-"],
        input=relay,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert alone.returncode != 0


LISTENER = textwrap.dedent(
    """
    import socket, sys, threading
    def serve(port):
        s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("0.0.0.0", port)); s.listen(8)
        while True:
            c, _a = s.accept(); c.sendall(f"PORT-{port}\\n".encode()); c.close()
    for p in map(int, sys.argv[1:]):
        threading.Thread(target=serve, args=(p,), daemon=True).start()
    print("listening", flush=True)
    threading.Event().wait()
    """
)

PROBE = textwrap.dedent(
    """
    import socket, sys
    label, host = sys.argv[1], sys.argv[2]
    for port in map(int, sys.argv[3:]):
        try:
            s = socket.create_connection((host, port), timeout=1.5)
            data = s.recv(32).decode().strip(); s.close()
            print(f"RESULT {label} {port} CONNECTED", flush=True)
        except socket.timeout:
            print(f"RESULT {label} {port} DROPPED", flush=True)
        except OSError as e:
            print(f"RESULT {label} {port} ERROR {e.errno}", flush=True)
    """
)

# Runs INSIDE the TD's namespace (uid 0 in a user namespace; no real root): a peer on the member
# network (the site's, host 5; the TD is host 10) and a peer on another network (192.168.100.1),
# each in its own namespace on a veth.
PATH_SCRIPT = textwrap.dedent(
    """
    #!/bin/bash
    set -eu
    D="$1"; PY="$2"; MODE="$3"; TD="$4"; PEER="$5"; LEN="$6"
    LS=
    unshare -n sleep 60 & MEMBER=$!
    unshare -n sleep 60 & OTHER=$!
    trap 'kill $MEMBER $OTHER $LS 2>/dev/null || true' EXIT
    sleep 0.3
    ip link set lo up
    ip link add eth0 type veth peer name meth
    ip link set meth netns $MEMBER
    ip addr add "$TD/$LEN" dev eth0; ip link set eth0 up
    ip link add eth1 type veth peer name oeth
    ip link set oeth netns $OTHER
    ip addr add 192.168.100.10/24 dev eth1; ip link set eth1 up
    nsenter -t $MEMBER -n sh -c "ip link set lo up; ip addr add $PEER/$LEN dev meth; \\
        ip link set meth up"
    nsenter -t $OTHER -n sh -c 'ip link set lo up; ip addr add 192.168.100.1/24 dev oeth; \\
        ip link set oeth up'
    "$PY" "$D/listener.py" 18443 8000 & LS=$!
    sleep 0.5
    nft -f "$D/base.nft"
    if [ "$MODE" != base ]; then nft -f "$D/relay.nft"; fi
    echo "SETUP ok"
    probe_all() {
        nsenter -t $MEMBER -n "$PY" "$D/probe.py" "member$1" "$TD" 18443 8000
        nsenter -t $OTHER -n "$PY" "$D/probe.py" "other$1" 192.168.100.10 18443 8000
        "$PY" "$D/probe.py" "loopback$1" 127.0.0.1 18443
        "$PY" "$D/probe.py" "self$1" "$TD" 18443
    }
    probe_all ""
    if [ "$MODE" = flush ]; then
        # what the agent and the placement fence may flush, then the relay ingress loaded again
        nft flush set inet chutes_ingress workload_tcp
        nft flush set inet chutes_ingress workload_udp
        nft flush set inet chutes_ingress ssh_only_peers
        nft flush chain inet chutes_ingress workload_input
        nft flush chain inet chutes_ingress workload_forward
        probe_all "-flushed"
        nft -f "$D/relay.nft"
        nft -j list set inet chutes_ingress validator_tcp
        echo
        probe_all "-reloaded"
    fi
    """
).lstrip()


def _path(tmp_path: Path, mode: str) -> tuple[dict, str]:
    for tool in ("unshare", "nsenter", "nft", "ip"):
        if shutil.which(tool) is None:
            pytest.skip(f"{tool} is not installed")
    base, relay = _site_rulesets()
    (tmp_path / "base.nft").write_text(base)
    (tmp_path / "relay.nft").write_text(relay)
    (tmp_path / "listener.py").write_text(LISTENER)
    (tmp_path / "probe.py").write_text(PROBE)
    script = tmp_path / "relay-path.sh"
    script.write_text(PATH_SCRIPT)
    network = ipaddress.IPv4Network(SITE_NETWORK)
    addresses = [str(network[10]), str(network[5]), str(network.prefixlen)]
    result = subprocess.run(
        ["unshare", "-rn", "bash", str(script), str(tmp_path), sys.executable, mode]
        + addresses,
        capture_output=True,
        text=True,
        timeout=180,
    )
    if "SETUP ok" not in result.stdout:
        if "Operation not permitted" in result.stderr:
            pytest.skip("no user and network namespaces here")
        raise AssertionError(result.stderr[-2000:])
    assert result.returncode == 0, result.stderr[-2000:]
    outcomes = {}
    for line in result.stdout.splitlines():
        if line.startswith("RESULT "):
            _, label, port, outcome = line.split()[:4]
            outcomes[(label, int(port))] = outcome
    return outcomes, result.stdout


ADMITTED = {
    ("member", 18443): "CONNECTED",
    ("member", 8000): "CONNECTED",
    ("other", 18443): "DROPPED",
    ("other", 8000): "CONNECTED",
    ("loopback", 18443): "CONNECTED",
    ("self", 18443): "CONNECTED",
}


def test_the_nic_admits_the_relay_port_from_the_member_network_only(tmp_path):
    """Over the site's base ruleset with the relay ingress loaded: the member network reaches the
    port; another network does not (it still reaches a validator port, so the drop is the
    port's); the TD itself reaches it over loopback."""
    outcomes, _ = _path(tmp_path, "relay")
    assert outcomes == ADMITTED


def test_the_base_ruleset_alone_admits_no_relay_port(tmp_path):
    """The base policy does not carry the port: without the relay ingress neither network
    reaches it (the relay ingress is what admits it)."""
    outcomes, _ = _path(tmp_path, "base")
    assert outcomes[("member", 18443)] == "DROPPED"
    assert outcomes[("other", 18443)] == "DROPPED"
    assert outcomes[("member", 8000)] == "CONNECTED"
    assert outcomes[("loopback", 18443)] == "CONNECTED"


def test_the_relay_ingress_survives_every_flush_the_agent_may_make(tmp_path):
    """The agent flushes the workload sets (and may flush the workload chains), the placement
    fence the SSH-only peers: the port stays admitted from the member network only. Loading the
    file again (a restart) leaves the set's one element and the one table."""
    outcomes, stdout = _path(tmp_path, "flush")
    for suffix in ("", "-flushed", "-reloaded"):
        assert {
            (label, port): outcome
            for (label, port), outcome in outcomes.items()
            if label.endswith(suffix) and (suffix or "-" not in label)
        } == {(label + suffix, port): v for (label, port), v in ADMITTED.items()}
    listing = next(
        json.loads(line)
        for line in stdout.splitlines()
        if line.startswith('{"nftables"')
    )
    (found,) = [item["set"] for item in listing["nftables"] if "set" in item]
    assert found["elem"] == [8000, 8001, 8002, 18443]


# Run in the namespace: sandboxd's own listener on the relay port (``open_relay_listener``, its
# mark) and an accepted connection's reply, which must pass; then the listener and the accepted
# connection turned into clients the two ways a holder can (a shutdown of the listener; a
# disconnect, connect(AF_UNSPEC), of the accepted connection, which then takes an ephemeral port),
# each trying to reach another local listener.
GUARD_PROBE = r"""
import ctypes, json, socket, sys
sys.path[:0] = ["@SRC@/chutes-sandboxd", "@SRC@/chutes-sandbox-common"]
from chutes_sandboxd import runner_link
target = socket.create_server(("127.0.0.1", 0))
port = target.getsockname()[1]
out = {}
relay = runner_link.open_relay_listener("127.0.0.1")
client = socket.create_connection(("127.0.0.1", runner_link.RELAY_PORT), timeout=2)
conn, _ = relay.accept()
out["marks"] = [s.getsockopt(socket.SOL_SOCKET, socket.SO_MARK) for s in (relay, conn)]
conn.sendall(b"reply")
out["reply"] = client.recv(5).decode()
relay.shutdown(socket.SHUT_RDWR)
relay.settimeout(2)
try:
    relay.connect(("127.0.0.1", port))
    out["listener"] = "connected"
except OSError as exc:
    out["listener"] = type(exc).__name__
unspec = (ctypes.c_char * 16)()
libc = ctypes.CDLL(None, use_errno=True)
out["disconnect"] = libc.connect(conn.fileno(), unspec, 16)
conn.settimeout(2)
try:
    conn.connect(("127.0.0.1", port))
    out["accepted"] = "connected"
except OSError as exc:
    out["accepted"] = type(exc).__name__
out["source_port"] = conn.getsockname()[1]
print(json.dumps(out))
""".replace(
    "@SRC@", str(REPO / "src")
)


def test_the_guard_drops_every_flow_a_relay_socket_starts():
    """In a namespace holding the site's base ruleset and the relay ingress: sandboxd's listener
    and the connection accepted on it carry the relay mark; the accepted connection's reply
    passes; a shut-down listener (from the relay port) and a disconnected accepted connection
    (from an ephemeral port) reach nothing. The same probe over the base ruleset alone connects
    both ways (the hole the guard closes)."""
    base, relay = _site_rulesets()
    result = _namespace(GUARD_PROBE, base, relay)
    assert result.returncode == 0, result.stderr
    out = json.loads(result.stdout)
    assert out["marks"] == [runner_link.RELAY_MARK] * 2, out
    assert out["reply"] == "reply" and out["disconnect"] == 0, out
    assert out["listener"] in ("TimeoutError", "PermissionError"), out
    assert out["accepted"] in ("TimeoutError", "PermissionError"), out
    unguarded = _namespace(GUARD_PROBE, base)
    assert unguarded.returncode == 0, unguarded.stderr
    out = json.loads(unguarded.stdout)
    assert (out["listener"], out["accepted"]) == ("connected", "connected"), out
    assert out["source_port"] != runner_link.RELAY_PORT  # why a port match would not do


READ_BACK = r"""
import asyncio, json, subprocess, sys
sys.path[:0] = ["@SRC@/chutes-sandboxd", "@SRC@/chutes-sandbox-common"]
from chutes_sandboxd import runner_link
networks = @NETWORKS@
out = {}
for name, command in (("table", runner_link.RELAY_GUARD_COMMAND),
                      ("set", runner_link.RELAY_ADMIT_COMMAND)):
    run = subprocess.run(list(command), capture_output=True, text=True)
    out[name] = json.loads(run.stdout) if run.returncode == 0 else None
out["read"] = asyncio.run(runner_link.read_relay_guard(networks=networks))
print(json.dumps(out))
""".replace(
    "@SRC@", str(REPO / "src")
)


def _read_back(*rulesets: str) -> dict:
    networks = _inventory_vars(SITE)["sandbox_platform_endpoint_cidrs"]
    script = READ_BACK.replace("@NETWORKS@", repr(list(networks)))
    result = _namespace(script, *rulesets)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_the_relay_ingress_reads_back_as_sandboxd_requires_it():
    """sandboxd's read (``read_relay_guard``: the table to ``relay_guard_problem`` over the
    measured platform networks, the set to ``relay_admit_problem``) accepts what the site's
    rulesets load, and refuses any other verdict, mark, port, source network, extra or missing
    rule or chain, hook or policy, an object other than a chain or rule in the table, and a set
    without the port."""
    base, relay = _site_rulesets()
    out = _read_back(base, relay)
    assert out["read"] is None, out["read"]
    table, admitted = out["table"], out["set"]
    networks = _inventory_vars(SITE)["sandbox_platform_endpoint_cidrs"]
    assert runner_link.relay_guard_problem(table, networks) is None
    assert runner_link.relay_guard_problem(table) is None
    assert runner_link.relay_admit_problem(admitted) is None

    def edited(edit, networks=networks) -> str | None:
        changed = copy.deepcopy(table)
        edit(changed["nftables"])
        return runner_link.relay_guard_problem(changed, networks)

    def rules(items, chain):
        return [
            item["rule"]
            for item in items
            if "rule" in item and item["rule"]["chain"] == chain
        ]

    def chain(items, name):
        return next(
            item["chain"]
            for item in items
            if "chain" in item and item["chain"]["name"] == name
        )

    guard = "relay_origin_guard"
    source = "relay_input"

    def table_item(items):
        return next(item["table"] for item in items if "table" in item)

    refusals = [
        # a dormant table lists its chains and rules but registers no hook
        lambda items: table_item(items).__setitem__("flags", "dormant"),
        lambda items: table_item(items).__setitem__("flags", ["dormant"]),
        lambda items: table_item(items).__setitem__("comment", "x"),
        lambda items: items.remove({"table": table_item(items)}),
        lambda items: rules(items, guard)[0]["expr"].__setitem__(-1, {"accept": None}),
        lambda items: rules(items, guard)[0]["expr"][0]["match"].__setitem__(
            "right", 18444
        ),
        lambda items: items.append(
            {"rule": {**rules(items, guard)[0], "expr": [{"accept": None}]}}
        ),
        lambda items: [items.remove(i) for i in list(items) if "rule" in i],
        lambda items: chain(items, guard).__setitem__("hook", "input"),
        lambda items: chain(items, guard).__setitem__("policy", "drop"),
        lambda items: chain(items, source).__setitem__("hook", "prerouting"),
        lambda items: items.remove({"rule": rules(items, source)[2]}),
        lambda items: rules(items, source)[2]["expr"].__setitem__(-1, {"accept": None}),
        lambda items: rules(items, source)[1]["expr"][1]["match"].__setitem__(
            "right", 18444
        ),
        lambda items: rules(items, source)[0]["expr"][0]["match"].__setitem__(
            "right", "eth0"
        ),
        lambda items: items.append(
            {"rule": {**rules(items, source)[0], "expr": [{"accept": None}]}}
        ),
        lambda items: items.append(
            {"chain": {**chain(items, source), "name": "relay_more"}}
        ),
        lambda items: items.append(
            {"set": {"family": "inet", "table": "chutes_sandbox_relay", "name": "x"}}
        ),
        lambda items: [
            items.remove(i)
            for i in list(items)
            if ("chain" in i and i["chain"]["name"] == source)
            or ("rule" in i and i["rule"]["chain"] == source)
        ],
    ]
    for refusal in refusals:
        assert edited(refusal) is not None

    def anywhere(items):
        rules(items, source)[1]["expr"][0]["match"]["right"] = {
            "prefix": {"addr": "0.0.0.0", "len": 0}
        }

    # Any network but a measured platform network is refused; the structure alone is not enough.
    assert "not a platform network" in edited(anywhere)
    assert edited(anywhere, networks=None) is None
    assert edited(lambda items: None, networks=[]) is not None
    assert runner_link.relay_guard_problem({}) is not None
    assert runner_link.relay_guard_problem(None) is not None
    without = copy.deepcopy(admitted)
    for item in without["nftables"]:
        if "set" in item:
            item["set"]["elem"] = [8000, 8001, 8002]
    assert runner_link.relay_admit_problem(without) is not None
    assert runner_link.relay_admit_problem({}) is not None


def test_sandboxd_reads_no_relay_ingress_over_the_base_ruleset_alone():
    """Over the base ruleset alone (the relay ingress not loaded, or its table flushed away),
    ``read_relay_guard`` names what is missing; sandboxd then makes no relay listener.
    """
    base, relay = _site_rulesets()
    out = _read_back(base)
    assert out["read"] == "table inet chutes_sandbox_relay is not loaded"
    assert out["table"] is None
    assert runner_link.relay_admit_problem(out["set"]) is not None
    flushed = _read_back(
        base, relay, "flush chain inet chutes_sandbox_relay relay_input\n"
    )
    assert flushed["read"] == (
        "the relay port's source restriction does not hold exactly its three rules"
    )


def test_sandboxd_refuses_a_dormant_relay_table():
    """A table set ``dormant`` keeps its chains and rules in the listing but registers no hook
    (neither the source restriction nor the guard is in effect): the read-back refuses it.
    """
    base, relay = _site_rulesets()
    out = _read_back(
        base, relay, "add table inet chutes_sandbox_relay { flags dormant; }\n"
    )
    assert out["read"] == "the relay guard's table carries flags or other settings"
    (table,) = [item["table"] for item in out["table"]["nftables"] if "table" in item]
    assert "flags" in table


def test_the_runner_link_holds_the_restriction_to_the_measured_platform_networks():
    """The runner link reads the relay ingress over its handover material's platform endpoint
    networks (measured, bound to the signed session by their digest)."""
    material = {"platform_endpoints": {"cidrs": ["192.0.2.0/24", "198.51.100.0/24"]}}
    assert runner_link.platform_networks(material) == [
        "192.0.2.0/24",
        "198.51.100.0/24",
    ]
    assert runner_link.platform_networks({"platform_endpoints": {}}) == []
    assert runner_link.platform_networks({}) == []


def test_read_relay_guard_reports_a_missing_nft(monkeypatch):
    async def missing(*args, **kwargs):
        raise FileNotFoundError("nft")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", missing)
    assert (
        asyncio.run(runner_link.read_relay_guard(networks=["192.0.2.0/24"]))
        == "the relay guard cannot be read (no nft)"
    )
