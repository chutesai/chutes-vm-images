"""The composed packet path of the in-guest ingress policy, in throwaway network namespaces (no
root: `unshare -rn`): the guest ruleset from the role template, an "L0" namespace on the NIC side,
a "container" namespace behind `podman0` and an "owner" namespace on `wg0`.

The NIC side reaches no overlay-published job port and no container validator port; a full wg0
peer reaches every job port; an SSH-only gateway peer reaches only the job sshd; the container's
log server on 8001 is reached by neither peer nor the NIC.
"""

import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import jinja2
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
ROLE = REPO_ROOT / "ansible" / "guest" / "roles" / "chutes-ingress-policy"
_AGENT_SRC = REPO_ROOT / "src" / "chutes-agent"
if str(_AGENT_SRC) not in sys.path:
    sys.path.insert(0, str(_AGENT_SRC))

from chutes_agent import ingress_policy  # noqa: E402

REQUIRE = os.environ.get("CHUTES_REQUIRE_NETNS_TESTS") == "1"

LISTENER = textwrap.dedent("""
    import socket, sys, threading
    where = sys.argv[1]
    def serve(port):
        s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("0.0.0.0", port)); s.listen(8)
        while True:
            c, _a = s.accept()
            c.sendall(f"HELLO-FROM-{where}-PORT-{port}\\n".encode()); c.close()
    def serve_udp(port):
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.bind(("0.0.0.0", port))
        while True:
            _data, peer = s.recvfrom(64)
            s.sendto(f"HELLO-FROM-{where}-UDP-{port}".encode(), peer)
    for p in sys.argv[2:]:
        target, port = (serve_udp, int(p[1:])) if p.startswith("u") else (serve, int(p))
        threading.Thread(target=target, args=(port,), daemon=True).start()
    print("listening", flush=True)
    threading.Event().wait()
    """)

# probe.py LABEL HOST PORT [SOURCE] [udp|options]: a TCP connect (or one UDP datagram and its answer)
# from SOURCE when given; with "options" its IPv4 headers carry the shortest options there are.
PROBE = textwrap.dedent("""
    import socket, sys
    label, host, port = sys.argv[1], sys.argv[2], int(sys.argv[3])
    source = sys.argv[4] if len(sys.argv) > 4 and sys.argv[4] else None
    udp = len(sys.argv) > 5 and sys.argv[5] == "udp"
    options = len(sys.argv) > 5 and sys.argv[5] == "options"
    try:
        if udp:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.settimeout(2.0)
            s.bind((source or "0.0.0.0", 0)); s.sendto(b"ping", (host, port))
            data = s.recv(64).decode().strip(); s.close()
        else:
            s = socket.socket(); s.settimeout(2.0)
            if options:
                s.setsockopt(socket.IPPROTO_IP, socket.IP_OPTIONS, b"\\x01" * 4)
            if source:
                s.bind((source, 0))
            s.connect((host, port))
            data = s.recv(64).decode().strip(); s.close()
        print(f"RESULT {label} CONNECTED {data}")
    except socket.timeout:
        print(f"RESULT {label} DROPPED")
    except OSError as e:
        print(f"RESULT {label} ERROR {e.errno}")
    """)

# hold.py PORT|uPORT...: a server that keeps each flow open, pushes "PUSH n" on it every 0.2 s
# and answers every message with "ECHO <message>" (the flows an inherited address could carry).
HOLD_SERVER = textwrap.dedent("""
    import socket, sys, threading, time
    def hold(c):
        def push():
            n = 0
            while True:
                n += 1
                try:
                    c.sendall(f"PUSH {n}\\n".encode())
                except OSError:
                    return
                time.sleep(0.2)
        threading.Thread(target=push, daemon=True).start()
        while True:
            try:
                data = c.recv(64)
            except OSError:
                return
            if not data:
                return
            try:
                c.sendall(b"ECHO " + data)
            except OSError:
                return
    def serve(port):
        s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("0.0.0.0", port)); s.listen(8)
        while True:
            c, _a = s.accept()
            threading.Thread(target=hold, args=(c,), daemon=True).start()
    def serve_udp(port):
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.bind(("0.0.0.0", port))
        peers = set()
        def push():
            n = 0
            while True:
                n += 1
                for peer in list(peers):
                    try:
                        s.sendto(f"PUSH {n}".encode(), peer)
                    except OSError:
                        pass
                time.sleep(0.2)
        threading.Thread(target=push, daemon=True).start()
        while True:
            data, peer = s.recvfrom(64)
            peers.add(peer)
            s.sendto(b"ECHO " + data, peer)
    for p in sys.argv[1:]:
        target, port = (serve_udp, int(p[1:])) if p.startswith("u") else (serve, int(p))
        threading.Thread(target=target, args=(port,), daemon=True).start()
    threading.Event().wait()
    """)

# holder.py LABEL HOST PORT SOURCE tcp|udp DIR: opens a flow from SOURCE and proves it carries both
# ways (DIR/held-LABEL), waits for DIR/go-LABEL (the address has joined ssh_only_peers), then
# reports whether the server's pushes still arrive and whether a message is still answered.
HOLDER = textwrap.dedent("""
    import os, select, socket, sys, time
    label, host, port, source, proto, d = sys.argv[1:7]
    port = int(port)
    def recv_for(s, seconds):
        end, data = time.time() + seconds, b""
        while True:
            left = end - time.time()
            if left <= 0:
                return data
            ready, _w, _x = select.select([s], [], [], left)
            if not ready:
                return data
            try:
                chunk = s.recv(4096)
            except OSError:
                return data
            if not chunk:
                return data
            data += chunk
    try:
        if proto == "tcp":
            s = socket.create_connection((host, port), timeout=3.0, source_address=(source, 0))
        else:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.bind((source, 0)); s.connect((host, port))
        s.send(b"one")
        first = recv_for(s, 2.0)
        held = b"ECHO one" in first and b"PUSH" in first
        with open(f"{d}/held-{label}", "w") as f:
            f.write("1" if held else "0")
        if not held:
            print(f"RESULT {label}_held FAILED {first!r}"); sys.exit(0)
        print(f"RESULT {label}_held OK", flush=True)
        end = time.time() + 30
        while not os.path.exists(f"{d}/go-{label}") and time.time() < end:
            time.sleep(0.05)
        recv_for(s, 0.5)  # what was already on its way
        window = recv_for(s, 1.5)
        print(f"RESULT {label}_push {'SEEN' if b'PUSH' in window else 'NONE'}")
        s.send(b"two")
        answer = recv_for(s, 1.5)
        print(f"RESULT {label}_echo {'CONNECTED ECHO-two' if b'ECHO two' in answer else 'DROPPED'}")
    except OSError as e:
        with open(f"{d}/held-{label}", "w") as f:
            f.write("0")
        print(f"RESULT {label}_held ERROR {e.errno}")
    """)

SET_COMMAND = textwrap.dedent("""
    import sys
    from chutes_provision import service
    getattr(service, sys.argv[1])(sys.argv[2])
    """)

# netavark-shaped publication for `-p 10.66.0.1:8002:8002/tcp -p 10.66.0.1:8888:8888/tcp` (overlay
# bound job ports) and `-p 8000:8000` (a validator port on all addresses: the guest publishes no
# chute port, so this is a stray publish the base table must not forward). No ingress-interface
# match anywhere; filter chains accept by default.
NETAVARK = textwrap.dedent("""
    table inet netavark {
        chain PREROUTING {
            type nat hook prerouting priority dstnat; policy accept;
            fib daddr type local jump NETAVARK-HOSTPORT-DNAT
        }
        chain OUTPUT {
            type nat hook output priority -100; policy accept;
            fib daddr type local jump NETAVARK-HOSTPORT-DNAT
        }
        chain NETAVARK-HOSTPORT-DNAT {
            ip daddr 10.66.0.1 tcp dport 8002 dnat ip to 10.88.0.5:8002
            ip daddr 10.66.0.1 tcp dport 8888 dnat ip to 10.88.0.5:8888
            ip daddr 10.66.0.1 tcp dport 2202 dnat ip to 10.88.0.5:2202
            ip daddr 10.66.0.1 udp dport 9999 dnat ip to 10.88.0.5:9999
            ip daddr 10.66.0.1 tcp dport 7777 dnat ip to 10.88.0.5:7777
            ip daddr 10.66.0.1 udp dport 7778 dnat ip to 10.88.0.5:7778
            tcp dport 8000 dnat ip to 10.88.0.5:8000
        }
        chain POSTROUTING {
            type nat hook postrouting priority srcnat; policy accept;
            ip saddr 10.88.0.0/16 ip daddr != 10.88.0.0/16 masquerade
        }
        chain FORWARD {
            type filter hook forward priority filter; policy accept;
            ct state invalid drop
            ip daddr 10.88.0.0/16 ct state established,related accept
            ip saddr 10.88.0.0/16 accept
        }
    }
    """)

SCRIPT = textwrap.dedent("""
    #!/bin/bash
    # Runs INSIDE the guest namespace (uid 0 in a user namespace; no real root).
    set -eu
    D="$1"
    PY="$2"
    SRC="$3"
    SSH_ONLY="$4"
    unshare -n sleep 120 & L0=$!
    unshare -n sleep 120 & CT=$!
    unshare -n sleep 120 & OW=$!
    sleep 0.3
    trap 'kill $L0 $CT $OW 2>/dev/null; pkill -P $$ 2>/dev/null || true' EXIT

    ip link add eth0 type veth peer name l0eth
    ip link set l0eth netns $L0
    ip link add podman0 type bridge
    ip link add veth0 type veth peer name ceth
    ip link set veth0 master podman0
    ip link set ceth netns $CT
    ip link add wg0 type veth peer name oweth
    ip link set oweth netns $OW

    ip addr add 192.168.100.10/24 dev eth0; ip link set eth0 up
    ip addr add 10.88.0.1/16 dev podman0; ip link set podman0 up; ip link set veth0 up
    ip addr add 10.66.0.1/24 dev wg0; ip link set wg0 up
    ip link set lo up
    sysctl -qw net.ipv4.ip_forward=1

    nsenter -t $L0 -n sh -c 'ip link set lo up; ip addr add 192.168.100.1/24 dev l0eth; \
        ip link set l0eth up; ip route add 10.66.0.1/32 via 192.168.100.10'
    nsenter -t $CT -n sh -c 'ip link set lo up; ip link set ceth name eth0; \
        ip addr add 10.88.0.5/16 dev eth0; ip link set eth0 up; ip route add default via 10.88.0.1'
    nsenter -t $OW -n sh -c 'ip link set lo up; ip addr add 10.66.0.2/24 dev oweth; ip link set oweth up; \
        ip addr add 10.66.0.3/24 dev oweth'

    nsenter -t $CT -n "$PY" "$D/listener.py" CONTAINER 8000 8002 8888 2202 u9999 & LS=$!
    # Guest listeners: the guest login sshd's :22 and the provisioning port.
    "$PY" "$D/listener.py" GUEST 22 8444 & GS=$!
    sleep 0.5

    nft -f "$D/base.nft"
    nft -f "$D/workload.nft"
    nft -f "$D/netavark.nft"
    echo "SETUP ok"

    probe() { nsenter -t "$1" -n "$PY" "$D/probe.py" "$2" "$3" "$4" "${5:-}" "${6:-}"; }
    # chutes-provision's own set commands (set.py FUNCTION ADDRESS).
    set_cmd() {
        PYTHONPATH="$SRC/src/chutes-provision:$SRC/src/chutes-guest-common${PYTHONPATH:+:$PYTHONPATH}" \
            "$PY" "$D/set.py" "$@"
    }
    probe $L0 nic_to_overlay_8002 10.66.0.1 8002
    probe $L0 nic_to_overlay_8888 10.66.0.1 8888
    probe $OW owner_to_overlay_8002 10.66.0.1 8002 10.66.0.2
    probe $OW owner_to_overlay_8888 10.66.0.1 8888 10.66.0.2
    probe $L0 nic_to_nic_8000 192.168.100.10 8000
    probe $L0 nic_to_nic_8888 192.168.100.10 8888
    probe $CT container_to_overlay_8002 10.66.0.1 8002
    guard=$(nft list chain inet chutes_ingress overlay_guard 2>/dev/null | grep -o 'packets [0-9]*' || echo absent)
    echo "GUARD $guard"
    ip_options() { nft list table inet chutes_ip_options 2>/dev/null | grep -o 'packets [0-9]*' || echo absent; }
    echo "OPTIONS_BEFORE $(ip_options)"
    probe $L0 nic_guest_8444 192.168.100.10 8444
    probe $L0 nic_guest_8444_options 192.168.100.10 8444 "" options
    probe $OW owner_to_overlay_8888_options 10.66.0.1 8888 10.66.0.2 options
    echo "OPTIONS_AFTER $(ip_options)"
    echo "TCPSET $(nft list set inet chutes_ingress workload_tcp | tr -d '\\n' | grep -o 'elements = {[^}]*}')"
    if [ "$SSH_ONLY" = 2 ]; then
        # Flows the address carried before it joined ssh_only_peers (a reclaimed
        # full peer's address handed to an SSH-only peer): to the container (TCP 7777, UDP 7778)
        # and to the guest itself (TCP 7779); a full peer's flow (10.66.0.2) is the control.
        nsenter -t $CT -n "$PY" "$D/hold.py" 7777 u7778 & HC=$!
        "$PY" "$D/hold.py" 7779 & HG=$!
        sleep 0.5
        HOLDERS=""
        for spec in "inh_tcp 7777 10.66.0.3 tcp" "inh_udp 7778 10.66.0.3 udp" \
                    "inh_guest 7779 10.66.0.3 tcp" "full_tcp 7777 10.66.0.2 tcp"; do
            set -- $spec
            nsenter -t $OW -n "$PY" "$D/holder.py" "$1" 10.66.0.1 "$2" "$3" "$4" "$D" > "$D/out-$1" 2>&1 &
            HOLDERS="$HOLDERS $!"
        done
        for label in inh_tcp inh_udp inh_guest full_tcp; do
            for _ in $(seq 1 100); do [ -f "$D/held-$label" ] && break; sleep 0.1; done
        done
        set_cmd _nft_ssh_only_add 10.66.0.3
        for label in inh_tcp inh_udp inh_guest full_tcp; do touch "$D/go-$label"; done
        for pid in $HOLDERS; do wait $pid || true; done
        cat "$D"/out-*
        probe $OW inh_job_2202 10.66.0.1 2202 10.66.0.3
        probe $OW inh_fresh_7777 10.66.0.1 7777 10.66.0.3
        kill $HC $HG 2>/dev/null || true
    fi
    if [ "$SSH_ONLY" = 1 ]; then
        set_cmd _nft_ssh_only_add 10.66.0.3
        echo "SSHSET $(nft list set inet chutes_ingress ssh_only_peers | tr -d '\\n' | grep -o 'elements = {[^}]*}')"
        for who in full:10.66.0.2 ssh:10.66.0.3; do
            name=${who%%:*}; src=${who#*:}
            probe $OW ${name}_guest_22 10.66.0.1 22 $src
            probe $OW ${name}_guest_8444 10.66.0.1 8444 $src
            probe $OW ${name}_job_2202 10.66.0.1 2202 $src
            probe $OW ${name}_job_8002 10.66.0.1 8002 $src
            probe $OW ${name}_job_8888 10.66.0.1 8888 $src
            probe $OW ${name}_job_udp_9999 10.66.0.1 9999 $src udp
        done
        set_cmd _nft_ssh_only_remove 10.66.0.3
        set_cmd _nft_ssh_only_remove 10.66.0.3
        probe $OW removed_job_8888 10.66.0.1 8888 10.66.0.3
        probe $OW removed_guest_22 10.66.0.1 22 10.66.0.3
    fi
    if [ "$SSH_ONLY" = 3 ]; then
        # An encrypted image's launch placed with SSH, with an SSH-only gateway peer: the
        # container's runtime log server listens on 8001 and the guest's ingress gate on its
        # logging port 8001 (a validator port). Neither peer, nor the NIC, reaches the container's
        # 8001: it is no job port of the launch (workload.nft) and nothing publishes it. Owner
        # and NIC also get a route to the container bridge, so a packet can try it directly.
        nsenter -t $CT -n "$PY" "$D/listener.py" CONTAINER 8001 & LE=$!
        "$PY" "$D/listener.py" GUEST 8001 & GE=$!
        nsenter -t $OW -n ip route add 10.88.0.0/16 via 10.66.0.1
        nsenter -t $L0 -n ip route add 10.88.0.0/16 via 192.168.100.10
        sleep 0.5
        set_cmd _nft_ssh_only_add 10.66.0.3
        echo "SSHSET $(nft list set inet chutes_ingress ssh_only_peers | tr -d '\\n' | grep -o 'elements = {[^}]*}')"
        for who in full:10.66.0.2 ssh:10.66.0.3; do
            name=${who%%:*}; src=${who#*:}
            probe $OW ${name}_job_2202 10.66.0.1 2202 $src
            probe $OW ${name}_ct_2202 10.88.0.5 2202 $src
            probe $OW ${name}_overlay_8001 10.66.0.1 8001 $src
            probe $OW ${name}_ct_8001 10.88.0.5 8001 $src
            probe $OW ${name}_guest_8444 10.66.0.1 8444 $src
        done
        probe $L0 nic_guest_8001 192.168.100.10 8001
        probe $L0 nic_ct_8001 10.88.0.5 8001
        kill $LE $GE 2>/dev/null || true
    fi
    kill $LS $GS 2>/dev/null || true
    """).lstrip()


def _render_base() -> str:
    defaults = yaml.safe_load((ROLE / "defaults" / "main.yml").read_text())
    defaults.setdefault("storage_node", False)
    env = jinja2.Environment(
        loader=jinja2.FileSystemLoader(str(ROLE / "templates")),
        undefined=jinja2.StrictUndefined,
        keep_trailing_newline=True,
    )
    return env.get_template("base.nft.j2").render(**defaults)


def _prerequisite(problem: str) -> None:
    if REQUIRE:
        pytest.fail(f"CHUTES_REQUIRE_NETNS_TESTS=1 but {problem}")
    pytest.skip(problem)


@pytest.fixture(scope="module")
def netns_tools():
    for tool in ("unshare", "nsenter", "nft", "ip", "sysctl"):
        if shutil.which(tool) is None:
            _prerequisite(f"{tool} is not installed")
    try:
        result = subprocess.run(
            ["unshare", "-rn", "nft", "list", "ruleset"],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        _prerequisite(f"user/network namespaces unavailable: {exc}")
    if result.returncode != 0:
        _prerequisite(
            f"user/network namespaces unavailable: {result.stderr.strip()[:200]}"
        )
    return True


def _run_packet_path(
    tmp_path,
    base_nft: str,
    *,
    ssh_only: bool = False,
    inherit: bool = False,
    encrypted: bool = False,
    job_ports=None,
) -> dict:
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "base.nft").write_text(base_nft)
    # The job's ports as the runner installs them: 2202 is the job sshd's (ssh=True), 9999 UDP.
    # 7777/7778 (the container) and 7779 (the guest) carry the held flows of the inherited-address
    # case.
    if job_ports is None:
        job_ports = (
            (8002, "tcp"),
            (8888, "http"),
            (2202, "tcp"),
            (9999, "udp"),
            (7777, "tcp"),
            (7778, "udp"),
            (7779, "tcp"),
        )
    workload = ingress_policy.render_workload_rules(job_ports)
    (tmp_path / "workload.nft").write_text(workload)
    (tmp_path / "netavark.nft").write_text(NETAVARK)
    (tmp_path / "listener.py").write_text(LISTENER)
    (tmp_path / "probe.py").write_text(PROBE)
    (tmp_path / "set.py").write_text(SET_COMMAND)
    (tmp_path / "hold.py").write_text(HOLD_SERVER)
    (tmp_path / "holder.py").write_text(HOLDER)
    script = tmp_path / "packet-path.sh"
    script.write_text(SCRIPT)
    result = subprocess.run(
        [
            "unshare",
            "-rn",
            "bash",
            str(script),
            str(tmp_path),
            sys.executable,
            str(REPO_ROOT),
            "3" if encrypted else "2" if inherit else "1" if ssh_only else "0",
        ],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "SETUP ok" in result.stdout, result.stdout + result.stderr
    outcome: dict = {}
    for line in result.stdout.splitlines():
        if line.startswith("RESULT "):
            _r, label, verdict, *rest = line.split()
            outcome[label] = (verdict, " ".join(rest))
        elif line.startswith("GUARD packets "):
            outcome["guard_packets"] = int(line.split()[-1])
        elif line.startswith("GUARD "):
            outcome["guard_packets"] = None
        elif line.startswith("OPTIONS_"):
            label, *found = line.split()
            outcome[label.lower()] = int(found[1]) if len(found) == 2 else None
        elif line.startswith("TCPSET "):
            outcome["workload_tcp"] = line[len("TCPSET ") :]
        elif line.startswith("SSHSET "):
            outcome["ssh_only_peers"] = line[len("SSHSET ") :]
    return outcome


@pytest.fixture(scope="module")
def packet_path(netns_tools, tmp_path_factory):
    return _run_packet_path(
        tmp_path_factory.mktemp("guest"), _render_base(), ssh_only=True
    )


def test_an_ssh_only_gateway_peer_reaches_the_job_sshd_only(packet_path):
    """From the SSH-only peer's address only the container's published job sshd (TCP 2202)
    answers: not the guest's :22 or 8444 (input chain), not the TCP or UDP job ports (forward)."""
    assert packet_path["ssh_only_peers"] == "elements = { 10.66.0.3 }", packet_path
    assert packet_path["ssh_job_2202"] == (
        "CONNECTED",
        "HELLO-FROM-CONTAINER-PORT-2202",
    ), packet_path
    for label in (
        "ssh_guest_22",
        "ssh_guest_8444",
        "ssh_job_8002",
        "ssh_job_8888",
        "ssh_job_udp_9999",
    ):
        assert packet_path[label][0] == "DROPPED", (label, packet_path)


def test_a_full_peer_still_reaches_every_owner_port(packet_path):
    expected = {
        "full_guest_22": "HELLO-FROM-GUEST-PORT-22",
        "full_guest_8444": "HELLO-FROM-GUEST-PORT-8444",
        "full_job_2202": "HELLO-FROM-CONTAINER-PORT-2202",
        "full_job_8002": "HELLO-FROM-CONTAINER-PORT-8002",
        "full_job_8888": "HELLO-FROM-CONTAINER-PORT-8888",
        "full_job_udp_9999": "HELLO-FROM-CONTAINER-UDP-9999",
    }
    for label, greeting in expected.items():
        assert packet_path[label] == ("CONNECTED", greeting), (label, packet_path)


def test_a_removed_ssh_only_address_is_a_full_peer_again(packet_path):
    """chutes-provision's removal (run twice: the second finds nothing and still succeeds)."""
    assert packet_path["removed_job_8888"] == (
        "CONNECTED",
        "HELLO-FROM-CONTAINER-PORT-8888",
    ), packet_path
    assert packet_path["removed_guest_22"] == (
        "CONNECTED",
        "HELLO-FROM-GUEST-PORT-22",
    ), packet_path


def test_nic_cannot_reach_overlay_published_job_port_8002(packet_path):
    """8002 is in the static validator_tcp set and can also be an overlay-published job port (on
    a chute < 0.6.0, or through the runner's reservation gate). The guard drops the NIC packet to
    10.66.0.1:8002 before DNAT."""
    assert "8002" in packet_path["workload_tcp"]
    assert packet_path["nic_to_overlay_8002"][0] == "DROPPED", packet_path


def test_nic_cannot_reach_any_overlay_published_job_port(packet_path):
    assert packet_path["nic_to_overlay_8888"][0] == "DROPPED", packet_path
    # ... and not on the NIC address either (no DNAT there; the input chain accepts workload
    # ports from wg0 only).
    assert packet_path["nic_to_nic_8888"][0] in ("DROPPED", "ERROR"), packet_path
    assert packet_path["guard_packets"] >= 2, packet_path


def test_owner_over_wg0_reaches_job_ports_and_replies_pass(packet_path):
    """Positive control: the owner's SYN arrives on wg0 (not guarded), is DNATed to the container,
    and the container's reply (bridge -> overlay peer, an overlay daddr on podman0) passes the
    guard's `ct state new` exemption and the forward chain's established accept."""
    assert packet_path["owner_to_overlay_8002"] == (
        "CONNECTED",
        "HELLO-FROM-CONTAINER-PORT-8002",
    ), packet_path
    assert packet_path["owner_to_overlay_8888"] == (
        "CONNECTED",
        "HELLO-FROM-CONTAINER-PORT-8888",
    ), packet_path


def test_nic_dnat_to_a_container_validator_port_is_not_forwarded(packet_path):
    """A NIC packet DNATed to the container's 8000 by an all-address publish is dropped by the
    forward chain; the measured ingress gate is the chute ports' only listener."""
    assert packet_path["nic_to_nic_8000"][0] == "DROPPED", packet_path


def test_container_cannot_reach_the_overlay_address(packet_path):
    """Container -> overlay (new flow from the bridge) is dropped by the guard too."""
    assert packet_path["container_to_overlay_8002"][0] == "DROPPED", packet_path


def test_tcp_with_ipv4_options_is_dropped(packet_path):
    """To the guest and to what it forwards; every connection without options passes uncounted."""
    assert packet_path["options_before"] == 0, packet_path
    assert packet_path["nic_guest_8444"] == (
        "CONNECTED",
        "HELLO-FROM-GUEST-PORT-8444",
    ), packet_path
    assert packet_path["nic_guest_8444_options"][0] == "DROPPED", packet_path
    assert packet_path["owner_to_overlay_8888_options"][0] == "DROPPED", packet_path
    assert packet_path["options_after"] >= 2, packet_path


def test_without_its_table_tcp_with_ipv4_options_passes(netns_tools, tmp_path):
    rendered = _render_base()
    start = rendered.index("table inet chutes_ip_options {")
    end = rendered.index("\n}\n", start) + len("\n}\n")
    outcome = _run_packet_path(tmp_path / "options", rendered[:start] + rendered[end:])
    assert outcome["options_after"] is None, outcome
    assert outcome["nic_guest_8444_options"] == (
        "CONNECTED",
        "HELLO-FROM-GUEST-PORT-8444",
    ), outcome
    assert outcome["owner_to_overlay_8888_options"] == (
        "CONNECTED",
        "HELLO-FROM-CONTAINER-PORT-8888",
    ), outcome


VALIDATOR_FORWARD_ACCEPT = (
    '        oifname { "podman*", "cni-podman*" } tcp dport @validator_tcp accept\n'
)


def test_without_the_guard_only_the_validator_forward_accept_reaches_8002(
    netns_tools, tmp_path
):
    """Without the overlay guard the NIC packet to 10.66.0.1:8002 is still dropped, because the
    forward chain accepts no validator port; a forward accept of them would let it through.
    """
    rendered = _render_base()
    assert VALIDATOR_FORWARD_ACCEPT not in rendered
    start = rendered.index("    chain overlay_guard {")
    end = rendered.index("    }\n", start) + len("    }\n")
    without_guard = rendered[:start] + rendered[end:]
    table = without_guard.index("\ntable inet chutes_ingress {")
    assert "hook prerouting" not in without_guard[table:]
    outcome = _run_packet_path(tmp_path / "no-guard", without_guard)
    assert outcome["nic_to_overlay_8002"][0] == "DROPPED", outcome
    assert outcome["nic_to_overlay_8888"][0] == "DROPPED", outcome
    assert outcome["owner_to_overlay_8002"][0] == "CONNECTED", outcome
    assert outcome["guard_packets"] is None
    anchor = '        iifname "wg0" oifname'
    forward_accept = without_guard.replace(anchor, VALIDATOR_FORWARD_ACCEPT + anchor, 1)
    assert forward_accept.count(VALIDATOR_FORWARD_ACCEPT) == 1
    outcome = _run_packet_path(tmp_path / "forward-accept", forward_accept)
    assert outcome["nic_to_overlay_8002"] == (
        "CONNECTED",
        "HELLO-FROM-CONTAINER-PORT-8002",
    ), outcome


SSH_ONLY_FORWARD = (
    '        iifname "wg0" ip saddr @ssh_only_peers tcp dport != 2202 drop\n'
    '        iifname "wg0" ip saddr @ssh_only_peers meta l4proto != tcp drop\n'
)


def test_a_forward_drop_of_all_ssh_only_traffic_would_cut_the_job_sshd(
    netns_tools, tmp_path
):
    """Why the forward chain lets TCP 2202 through: a placed job's sshd is the container's
    published 2202 (netavark DNATs 10.66.0.1:2202 to it before the forward chain), so dropping
    everything an SSH-only peer forwards would leave it nothing to reach."""
    rendered = _render_base()
    forward = rendered.index("    chain forward {")
    assert rendered.index(SSH_ONLY_FORWARD, forward) > forward
    drop_all = rendered[:forward] + rendered[forward:].replace(
        SSH_ONLY_FORWARD, '        iifname "wg0" ip saddr @ssh_only_peers drop\n', 1
    )
    outcome = _run_packet_path(tmp_path / "drop-all", drop_all, ssh_only=True)
    assert outcome["ssh_job_2202"][0] == "DROPPED", outcome
    assert outcome["full_job_2202"] == (
        "CONNECTED",
        "HELLO-FROM-CONTAINER-PORT-2202",
    ), outcome


@pytest.fixture(scope="module")
def inherited(netns_tools, tmp_path_factory):
    return _run_packet_path(
        tmp_path_factory.mktemp("inherit"), _render_base(), inherit=True
    )


def test_an_ssh_only_address_inherits_no_flow_it_carried_before(inherited):
    """A full peer's address handed to an SSH-only peer carries none of the flows the full peer
    had open, in either direction; it still reaches the job sshd and nothing new."""
    for label in ("inh_tcp", "inh_udp", "inh_guest", "full_tcp"):
        assert inherited[f"{label}_held"] == ("OK", ""), (label, inherited)
    for label in ("inh_tcp", "inh_udp", "inh_guest"):
        assert inherited[f"{label}_push"] == ("NONE", ""), (label, inherited)
        assert inherited[f"{label}_echo"] == ("DROPPED", ""), (label, inherited)
    assert inherited["full_tcp_push"] == ("SEEN", ""), inherited
    assert inherited["full_tcp_echo"] == ("CONNECTED", "ECHO-two"), inherited
    assert inherited["inh_job_2202"] == (
        "CONNECTED",
        "HELLO-FROM-CONTAINER-PORT-2202",
    ), inherited
    assert inherited["inh_fresh_7777"][0] == "DROPPED", inherited


def _ssh_only_drops_after_the_conntrack_accept(rendered: str) -> str:
    """The table with the SSH-only drops after the conntrack accept (input: after the ICMP
    accepts; forward: after `ct state invalid drop`) and nothing toward the peer.
    """
    drops = [
        '        iifname "wg0" ip saddr @ssh_only_peers tcp dport != 2202 drop\n',
        '        iifname "wg0" ip saddr @ssh_only_peers meta l4proto != tcp drop\n',
    ]
    egress = [
        '        oifname "wg0" ip daddr @ssh_only_peers tcp sport != 2202 drop\n',
        '        oifname "wg0" ip daddr @ssh_only_peers meta l4proto != tcp drop\n',
    ]
    for line in drops + egress:
        rendered = rendered.replace(line, "")
    assert "@ssh_only_peers" not in rendered
    rendered = rendered.replace(
        "        ip6 nexthdr icmpv6 accept\n",
        "        ip6 nexthdr icmpv6 accept\n" + "".join(drops),
        1,
    )
    forward = rendered.index("    chain forward {")
    return rendered[:forward] + rendered[forward:].replace(
        "        ct state invalid drop\n",
        "        ct state invalid drop\n" + "".join(drops),
        1,
    )


def test_ssh_only_drops_after_the_conntrack_accept_let_inherited_flows_through(
    netns_tools, tmp_path
):
    """Why the SSH-only drops precede the conntrack accept: placed after it, with nothing toward
    the peer, they let the inherited flows through both ways."""
    late_drops = _ssh_only_drops_after_the_conntrack_accept(_render_base())
    assert late_drops.count("@ssh_only_peers") == 4
    outcome = _run_packet_path(tmp_path / "late-drops", late_drops, inherit=True)
    for label in ("inh_tcp", "inh_udp"):
        assert outcome[f"{label}_held"] == ("OK", ""), (label, outcome)
        assert outcome[f"{label}_push"] == ("SEEN", ""), (label, outcome)
        assert outcome[f"{label}_echo"] == ("CONNECTED", "ECHO-two"), (label, outcome)
    assert outcome["inh_fresh_7777"][0] == "DROPPED", outcome


# The signed launch of an owner-encrypted image placed with SSH, its chute ports other than
# 8000/8001: the logging port 8001 stays reserved.
ENCRYPTED_LAUNCH = {
    "ports": {"primary": 9000, "logging": 9001},
    "image_encryption": {
        "scheme": "ocicrypt-jwe/v1",
        "config_digest": "sha256:" + "d" * 64,
        "recipient_spki_sha256": "e" * 64,
    },
    "ssh_enabled": True,
}


@pytest.fixture(scope="module")
def encrypted_ssh_only(netns_tools, tmp_path_factory):
    reserved = ingress_policy.reserved_ports(ENCRYPTED_LAUNCH)
    assert 8001 in reserved
    with pytest.raises(RuntimeError, match="job port 8001 collides"):
        ingress_policy.normalize_job_ports([{"port": 8001, "proto": "tcp"}], reserved)
    job_ports = ingress_policy.normalize_job_ports(
        [{"port": 2202, "proto": "tcp"}, {"port": 8888, "proto": "http"}], reserved
    )
    return _run_packet_path(
        tmp_path_factory.mktemp("encrypted"),
        _render_base(),
        encrypted=True,
        job_ports=job_ports,
    )


def test_an_encrypted_launch_with_an_ssh_only_peer_keeps_the_logging_port_closed(
    encrypted_ssh_only,
):
    """An encrypted launch with an SSH-only peer: the peer reaches only the job sshd, and no one
    reaches the container's 8001, which is no job port of an encrypted launch."""
    outcome = encrypted_ssh_only
    assert outcome["ssh_only_peers"] == "elements = { 10.66.0.3 }", outcome
    assert "8001" not in outcome["workload_tcp"], outcome
    for name in ("ssh", "full"):
        for label in (f"{name}_job_2202", f"{name}_ct_2202"):
            assert outcome[label] == (
                "CONNECTED",
                "HELLO-FROM-CONTAINER-PORT-2202",
            ), (label, outcome)
        assert outcome[f"{name}_ct_8001"][0] == "DROPPED", (name, outcome)
    for label in ("ssh_overlay_8001", "ssh_guest_8444"):
        assert outcome[label][0] == "DROPPED", (label, outcome)
    assert outcome["full_overlay_8001"] == (
        "CONNECTED",
        "HELLO-FROM-GUEST-PORT-8001",
    ), outcome
    assert outcome["full_guest_8444"] == (
        "CONNECTED",
        "HELLO-FROM-GUEST-PORT-8444",
    ), outcome
    assert outcome["nic_guest_8001"] == (
        "CONNECTED",
        "HELLO-FROM-GUEST-PORT-8001",
    ), outcome
    assert outcome["nic_ct_8001"][0] == "DROPPED", outcome
