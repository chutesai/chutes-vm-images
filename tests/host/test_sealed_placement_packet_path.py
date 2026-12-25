"""The sealed placement's packet path, in throwaway network namespaces (no root: ``unshare -rn``).

The guest namespace carries the base table from the role template and the per-placement table from
``chutes_agent.native_network.network_policy(...)``, pinned to the placement subnet as the agent's
placement relay installs it, with "L0", "container" and "owner" namespaces around it. The
``isolated`` and ``container_route`` scenarios cover an isolated endpoint's closed table and a host
that takes the container's address.
"""

from __future__ import annotations

import json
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

from chutes_agent import ingress_policy, native_network  # noqa: E402

REQUIRE = os.environ.get("CHUTES_REQUIRE_NETNS_TESTS") == "1"
BRIDGE = "podmanaaaaaaaaa"
TABLE = "chutes_egress_aaaaaaaaa"
# The placement network's subnet. The placement relay hands it to ``network_policy``, so every
# scenario loads the table pinned to it unless it says otherwise.
SUBNET = "10.88.0.0/16"

# The workload's listeners (container) and the gate stand-in (guest): every accepted connection is
# answered with one line naming who answered. Every port is bound and listening before the
# readiness line is printed, so a probe right after it never meets ECONNREFUSED.
LISTENER = textwrap.dedent("""
    import socket, sys, threading
    who, host = sys.argv[1], sys.argv[2]
    def serve(s, port):
        while True:
            c, _a = s.accept()
            c.sendall(f"HELLO-FROM-{who}-{port}\\n".encode()); c.close()
    bound = []
    for p in map(int, sys.argv[3:]):
        s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((host, p)); s.listen(16); bound.append((s, p))
    for s, p in bound:
        threading.Thread(target=serve, args=(s, p), daemon=True).start()
    print("listening", flush=True)
    threading.Event().wait()
    """)

PROBE = textwrap.dedent("""
    import socket, sys
    label, proto, host, port = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    try:
        if proto == "udp":
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.settimeout(1.0)
            s.sendto(b"probe", (host, port)); data = s.recv(64).decode().strip()
        else:
            s = socket.create_connection((host, port), timeout=1.0)
            s.settimeout(1.0)
            try:
                s.sendall(b"probe\\n"); data = s.recv(64).decode().strip() or "-"
            except OSError:
                data = "-"
        s.close()
        print(f"RESULT {label} CONNECTED {data}")
    except socket.timeout:
        print(f"RESULT {label} DROPPED")
    except OSError as e:
        print(f"RESULT {label} ERROR {e.errno}")
    """)

# The "public" side in the L0 namespace: a TCP peer on 1.2.3.4:443 and a resolver on 8.8.8.8:53.
# Each logs what it receives under the scratch directory and, on a trigger file, pushes bytes to
# its last client (the TCP peer on the open connection; the resolver three datagrams). Both are
# bound before the readiness line is printed.
PEER = textwrap.dedent("""
    import os, socket, sys, threading, time
    d = sys.argv[1]
    def log(name, text):
        with open(os.path.join(d, name), "a") as f: f.write(text + "\\n")
    s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("1.2.3.4", 443)); s.listen(16)
    u = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); u.bind(("8.8.8.8", 53)); u.settimeout(0.2)
    def tcp():
        while True:
            c, _a = s.accept()
            threading.Thread(target=session, args=(c,), daemon=True).start()
    def session(c):
        c.settimeout(0.2); pushed = False
        while True:
            try:
                data = c.recv(256)
                if not data: return
                for line in data.decode().split("\\n"):
                    if line:
                        log("peer_tcp.log", line); c.sendall(f"ACK {line}\\n".encode())
            except socket.timeout:
                pass
            except OSError:
                return
            if not pushed and os.path.exists(os.path.join(d, "push")):
                pushed = True
                try: c.sendall(b"PUSH\\n")
                except OSError: return
    def udp():
        last = None; pushed = False
        while True:
            try:
                data, addr = u.recvfrom(256); last = addr
                log("peer_udp.log", data.decode()); u.sendto(b"ANSWER " + data, addr)
            except socket.timeout:
                pass
            if last and not pushed and os.path.exists(os.path.join(d, "push")):
                pushed = True
                for _ in range(3): u.sendto(b"SPOOFED", last)
    threading.Thread(target=tcp, daemon=True).start()
    threading.Thread(target=udp, daemon=True).start()
    print("peer", flush=True)
    threading.Event().wait()
    """)

# The workload's own outbound flows, opened while initializing and kept open across the seal.
FLOWS = textwrap.dedent("""
    import os, socket, sys, time
    d = sys.argv[1]
    def wait(name, limit=30):
        end = time.time() + limit
        while not os.path.exists(os.path.join(d, name)) and time.time() < end: time.sleep(0.05)
    t = socket.create_connection(("1.2.3.4", 443), timeout=3); t.sendall(b"before\\n")
    t.settimeout(3); first = t.recv(64).decode().strip()
    u = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); u.settimeout(3); u.sendto(b"before", ("8.8.8.8", 53))
    answer = u.recv(64).decode().strip()
    with open(os.path.join(d, "flows.open"), "w") as f: f.write(f"{first}|{answer}\\n")
    wait("after-seal")
    try: t.sendall(b"after\\n")
    except OSError: pass
    try: u.sendto(b"after", ("8.8.8.8", 53))
    except OSError: pass
    t.settimeout(1.0); u.settimeout(1.0); got = []
    end = time.time() + 2.5
    while time.time() < end:
        try:
            data = t.recv(64)
            if data: got.append("tcp:" + data.decode().strip())
        except (socket.timeout, OSError): pass
        try:
            data = u.recv(64)
            if data: got.append("udp:" + data.decode().strip())
        except (socket.timeout, OSError): pass
    with open(os.path.join(d, "flows.result"), "w") as f: f.write(";".join(got) + "\\n")
    """)

# container_route: the job's servers (the container, and the L0 once it holds the container's
# address). hold.py WHO HOST DIR keeps every TCP connection on 7777 open and answers each message,
# and each datagram on 7778, with "WHO <message>"; what it receives is logged to DIR/WHO.log.
HOLD = textwrap.dedent("""
    import os, socket, sys, threading
    who, host, d = sys.argv[1], sys.argv[2], sys.argv[3]
    def log(text):
        with open(os.path.join(d, who + ".log"), "a") as f: f.write(text + "\\n")
    def session(c):
        while True:
            try: data = c.recv(256)
            except OSError: return
            if not data: return
            log(data.decode().strip())
            try: c.sendall(who.encode() + b" " + data)
            except OSError: return
    def tcp(s):
        while True:
            c, _a = s.accept()
            threading.Thread(target=session, args=(c,), daemon=True).start()
    def udp(u):
        while True:
            data, addr = u.recvfrom(256)
            log(data.decode().strip()); u.sendto(who.encode() + b" " + data, addr)
    s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind((host, 7777)); s.listen(16)
    u = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); u.bind((host, 7778))
    threading.Thread(target=tcp, args=(s,), daemon=True).start()
    threading.Thread(target=udp, args=(u,), daemon=True).start()
    print("holding", flush=True)
    threading.Event().wait()
    """)

# container_route: the owner's two flows to the published job ports (UDP from the fixed port
# 40000). Each step's file lists what both sockets received in it: DIR/held after the first
# exchange, DIR/forged.result once DIR/forged exists, and DIR/routed.result after a second message
# on each flow once DIR/routed exists.
HOLDER = textwrap.dedent("""
    import os, socket, sys, time
    d = sys.argv[1]
    def wait(name, limit=30):
        end = time.time() + limit
        while not os.path.exists(os.path.join(d, name)) and time.time() < end: time.sleep(0.05)
    def drain(seconds):
        got = []; end = time.time() + seconds
        while time.time() < end:
            for name, s in list(flows.items()):
                try:
                    data = s.recv(256)
                    got.append(name + ":" + (data.decode().strip() if data else "EOF"))
                    if not data: del flows[name]
                except socket.timeout: pass
                except OSError:
                    got.append(name + ":ERROR"); del flows[name]
        return got
    def note(name, got):
        with open(os.path.join(d, name + ".tmp"), "w") as f: f.write(";".join(got) + "\\n")
        os.replace(os.path.join(d, name + ".tmp"), os.path.join(d, name))
    t = socket.create_connection(("10.66.0.1", 7777), timeout=3); t.settimeout(0.1)
    u = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); u.bind(("10.66.0.2", 40000)); u.settimeout(0.1)
    flows = {"tcp": t, "udp": u}
    t.sendall(b"one"); u.sendto(b"one", ("10.66.0.1", 7778))
    note("held", sorted(drain(1.0)))
    wait("forged"); note("forged.result", drain(1.0))
    wait("routed")
    try: t.sendall(b"two")
    except OSError: pass
    u.sendto(b"two", ("10.66.0.1", 7778))
    note("routed.result", drain(2.0))
    """)

# container_route: three datagrams under the container's address and job port, to the owner's flow.
FORGE = textwrap.dedent("""
    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.bind(("10.88.0.5", 7778))
    for _ in range(3): s.sendto(b"FORGED", ("10.66.0.2", 40000))
    """)

# container_route: a connect as the ingress gate makes its upstream one, on a socket bound to the
# placement's bridge with the gate's own helper.
BOUND_PROBE = textwrap.dedent("""
    import socket, sys
    from chutes_agent import ingress_gate
    label, host, port, interface = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    s = socket.socket(); s.settimeout(1.0)
    try:
        ingress_gate._bind_to_interface(s, interface)
        s.connect((host, port)); s.sendall(b"probe\\n")
        print(f"RESULT {label} CONNECTED {s.recv(64).decode().strip() or '-'}")
    except socket.timeout:
        print(f"RESULT {label} DROPPED")
    except OSError as e:
        print(f"RESULT {label} ERROR {e.errno}")
    """)

DRIVER = textwrap.dedent(r'''
    """Runs INSIDE the guest namespace (uid 0 in a user namespace; no real root)."""
    import json, os, subprocess, sys, time
    d, scenario = sys.argv[1], sys.argv[2]
    PY = sys.executable
    children = []
    results = {}

    def sh(*argv, check=True, stdin=None):
        r = subprocess.run(argv, capture_output=True, text=True, input=stdin)
        if check and r.returncode:
            raise SystemExit(f"FAILED {argv}: {r.stderr.strip()}")
        return r.stdout

    def spawn_ns():
        p = subprocess.Popen(["unshare", "-n", "sleep", "300"]); children.append(p); return p.pid

    def nx(pid, *argv, check=True, stdin=None):
        return sh("nsenter", "-t", str(pid), "-n", *argv, check=check, stdin=stdin)

    def bg(argv):
        p = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        children.append(p); p.stdout.readline(); return p

    def probe(label, pid, proto, host, port):
        argv = [PY, os.path.join(d, "probe.py"), label, proto, host, str(port)]
        out = (nx(pid, *argv) if pid else sh(*argv)).strip().split()
        results[label] = [out[2], " ".join(out[3:])]

    def counter(chain_text):
        import re
        found = re.findall(r"packets (\d+)", chain_text)
        return int(found[0]) if found else None

    overlay = scenario not in ("no_overlay",)
    if scenario in ("hijack", "no_overlay", "container_route"):
        for key in ("all", "default"):
            sh("sysctl", "-qw", f"net.ipv4.conf.{key}.rp_filter=2")
    L0, CT, OW = spawn_ns(), spawn_ns(), spawn_ns()
    time.sleep(0.3)
    try:
        sh("ip", "link", "add", "eth0", "type", "veth", "peer", "name", "l0eth")
        sh("ip", "link", "set", "l0eth", "netns", str(L0))
        sh("ip", "link", "add", "BRIDGE", "type", "bridge")
        sh("ip", "link", "add", "veth0", "type", "veth", "peer", "name", "ceth")
        sh("ip", "link", "set", "veth0", "master", "BRIDGE")
        sh("ip", "link", "set", "ceth", "netns", str(CT))
        if overlay:
            sh("ip", "link", "add", "wg0", "type", "veth", "peer", "name", "oweth")
            sh("ip", "link", "set", "oweth", "netns", str(OW))
        sh("ip", "addr", "add", "192.168.100.10/24", "dev", "eth0"); sh("ip", "link", "set", "eth0", "up")
        sh("ip", "addr", "add", "10.88.0.1/16", "dev", "BRIDGE")
        sh("ip", "link", "set", "BRIDGE", "up"); sh("ip", "link", "set", "veth0", "up")
        if overlay:
            sh("ip", "addr", "add", "10.66.0.1/24", "dev", "wg0"); sh("ip", "link", "set", "wg0", "up")
        sh("ip", "link", "set", "lo", "up")
        sh("ip", "route", "add", "default", "via", "192.168.100.1")
        sh("sysctl", "-qw", "net.ipv4.ip_forward=1")
        nx(L0, "sh", "-c", "ip link set lo up; ip addr add 1.2.3.4/32 dev lo; ip addr add 8.8.8.8/32 dev lo; "
           "ip addr add 192.168.100.1/24 dev l0eth; ip link set l0eth up; "
           "ip route add 10.88.0.0/16 via 192.168.100.10; ip route add 10.66.0.1/32 via 192.168.100.10")
        nx(CT, "sh", "-c", "ip link set lo up; ip link set ceth name eth0; ip addr add 10.88.0.5/16 dev eth0; "
           "ip link set eth0 up; ip route add default via 10.88.0.1")
        if overlay:
            nx(OW, "sh", "-c", "ip link set lo up; ip addr add 10.66.0.2/24 dev oweth; ip link set oweth up")
        # The L0's count of packets toward the overlay block (the base table's overlay guard).
        nx(L0, "nft", "-f", "-", stdin="table inet l0count {\n chain c {\n  type filter hook prerouting "
           "priority 0; policy accept;\n  ip daddr 10.66.0.0/24 counter\n }\n}\n")
        listener = os.path.join(d, "listener.py")
        bg(["nsenter", "-t", str(CT), "-n", PY, listener, "CONTAINER", "0.0.0.0", "8000", "8001", "8002", "8888"])
        bg([PY, listener, "GATE", "0.0.0.0", "8000", "8001"])
        if overlay:
            bg([PY, listener, "GUEST-SSHD", "10.66.0.1", "2202"])
        bg(["nsenter", "-t", str(L0), "-n", PY, os.path.join(d, "peer.py"), d])
        bg(["nsenter", "-t", str(L0), "-n", PY, listener, "L0", "192.168.100.1", "9000"])
        sh("nft", "-f", os.path.join(d, "base.nft"))
        sh("nft", "-f", os.path.join(d, "workload.nft"))
        sh("nft", "-f", os.path.join(d, "netavark.nft"))
        if scenario not in ("hijack", "no_overlay"):
            # hijack and no_overlay run on the base table alone: the per-placement table would drop
            # the hijacked reply first and hide the base guard's counter.
            sh("nft", "-j", "-f", os.path.join(d, "initializing.json"))
        results["SETUP"] = ["ok", ""]

        if scenario == "verify":
            listing = sh("nft", "-j", "list", "table", "inet", "chutes_ingress")
            with open(os.path.join(d, "listing.json"), "w") as f: f.write(listing)
            env = dict(os.environ, CHUTES_INGRESS_NFT=shutil_which("nft"),
                       CHUTES_INGRESS_PODMAN=os.path.join(d, "podman"))
            r = subprocess.run(["bash", os.path.join(d, "chutes-ingress-verify")],
                               capture_output=True, text=True, env=env)
            results["VERIFY"] = [str(r.returncode), r.stderr.strip().replace("\n", " ")]
        elif scenario in ("restricted", "external"):
            sealed = os.path.join(d, "sealed.json")
            for phase in ("init", "sealed"):
                if phase == "sealed":
                    flows = subprocess.Popen(["nsenter", "-t", str(CT), "-n", PY, os.path.join(d, "flows.py"), d])
                    children.append(flows)
                    for _ in range(100):
                        if os.path.exists(os.path.join(d, "flows.open")): break
                        time.sleep(0.05)
                    sh("nft", "-j", "-f", sealed)
                    open(os.path.join(d, "push"), "w").close()
                    open(os.path.join(d, "after-seal"), "w").close()
                    flows.wait(timeout=20)
                probe(f"{phase}_nic_gate_8000", L0, "tcp", "192.168.100.10", 8000)
                probe(f"{phase}_nic_gate_8001", L0, "tcp", "192.168.100.10", 8001)
                probe(f"{phase}_nic_gate_8002", L0, "tcp", "192.168.100.10", 8002)
                for port in (8000, 8001, 8002):
                    probe(f"{phase}_nic_container_{port}", L0, "tcp", "10.88.0.5", port)
                probe(f"{phase}_owner_job_8888", OW, "tcp", "10.66.0.1", 8888)
                probe(f"{phase}_ct_peer_443", CT, "tcp", "1.2.3.4", 443)
                probe(f"{phase}_ct_dns", CT, "udp", "8.8.8.8", 53)
                probe(f"{phase}_ct_gate_8000", CT, "tcp", "10.88.0.1", 8000)
                probe(f"{phase}_ct_8443", CT, "tcp", "10.88.0.1", 8443)
                probe(f"{phase}_ct_8444", CT, "tcp", "10.88.0.1", 8444)
            # The owner namespace given a route to the container subnet via the overlay.
            nx(OW, "ip", "route", "add", "10.88.0.0/16", "via", "10.66.0.1")
            probe("owner_direct_8000", OW, "tcp", "10.88.0.5", 8000)
            probe("owner_direct_8888", OW, "tcp", "10.88.0.5", 8888)
            # A stray publish: netavark DNAT of 8000 to the container, then also a base forward
            # accept of the validator ports.
            sh("nft", "add", "rule", "inet", "netavark", "NETAVARK-HOSTPORT-DNAT", "tcp", "dport", "8000",
               "dnat", "ip", "to", "10.88.0.5:8000")
            probe("stray_publish", L0, "tcp", "192.168.100.10", 8000)
            sh("nft", "insert", "rule", "inet", "chutes_ingress", "forward", "oifname", "{", "\"podman*\"", "}",
               "tcp", "dport", "@validator_tcp", "accept")
            probe("stray_publish_and_accept", L0, "tcp", "192.168.100.10", 8000)
            with open(os.path.join(d, "flows.open")) as f: results["FLOWS_OPEN"] = [f.read().strip(), ""]
            with open(os.path.join(d, "flows.result")) as f: results["FLOWS_RESULT"] = [f.read().strip(), ""]
            for name in ("peer_tcp.log", "peer_udp.log"):
                path = os.path.join(d, name)
                results[name] = [open(path).read().strip().replace("\n", ",") if os.path.exists(path) else "", ""]
        elif scenario == "isolated":
            def phase_probes(phase):
                probe(f"{phase}_nic_gate_8000", L0, "tcp", "192.168.100.10", 8000)
                probe(f"{phase}_nic_container_8000", L0, "tcp", "10.88.0.5", 8000)
                # The gate's own path: the guest connects to the container (output), the
                # container's replies come back through the input chain.
                probe(f"{phase}_guest_to_container_8000", 0, "tcp", "10.88.0.5", 8000)
                probe(f"{phase}_owner_job_8888", OW, "tcp", "10.66.0.1", 8888)
                # A connection refused (RST) would prove a packet reached the far side.
                probe(f"{phase}_ct_peer_443", CT, "tcp", "1.2.3.4", 443)
                probe(f"{phase}_ct_peer_80", CT, "tcp", "1.2.3.4", 80)
                probe(f"{phase}_ct_dns", CT, "udp", "8.8.8.8", 53)
                probe(f"{phase}_ct_dns_tcp", CT, "tcp", "8.8.8.8", 53)
                probe(f"{phase}_ct_gate_8000", CT, "tcp", "10.88.0.1", 8000)
                probe(f"{phase}_ct_8444", CT, "tcp", "10.88.0.1", 8444)

            # From launch: the closed table was loaded at setup, before any workload flow.
            phase_probes("launch")
            # A flow that predates the closed table (opened under the ordinary initializing
            # table, which a real isolated placement never has) carries nothing once it is in.
            sh("nft", "-j", "-f", os.path.join(d, "permissive.json"))
            flows = subprocess.Popen(["nsenter", "-t", str(CT), "-n", PY, os.path.join(d, "flows.py"), d])
            children.append(flows)
            for _ in range(100):
                if os.path.exists(os.path.join(d, "flows.open")): break
                time.sleep(0.05)
            sh("nft", "-j", "-f", os.path.join(d, "initializing.json"))
            open(os.path.join(d, "push"), "w").close()
            open(os.path.join(d, "after-seal"), "w").close()
            flows.wait(timeout=20)
            # The activation seal: the closed table's sealed form.
            sh("nft", "-j", "-f", os.path.join(d, "sealed.json"))
            phase_probes("sealed")
            with open(os.path.join(d, "flows.open")) as f: results["FLOWS_OPEN"] = [f.read().strip(), ""]
            with open(os.path.join(d, "flows.result")) as f: results["FLOWS_RESULT"] = [f.read().strip(), ""]
            for name in ("peer_tcp.log", "peer_udp.log"):
                path = os.path.join(d, name)
                results[name] = [open(path).read().strip().replace("\n", ",") if os.path.exists(path) else "", ""]
        elif scenario == "container_route":
            def wait_for(name):
                for _ in range(400):
                    if os.path.exists(os.path.join(d, name)): return
                    time.sleep(0.05)
                raise SystemExit(f"FAILED waiting for {name}")

            for proto, port in (("tcp", 7777), ("udp", 7778)):
                sh("nft", "add", "rule", "inet", "netavark", "NETAVARK-HOSTPORT-DNAT", "ip", "daddr", "10.66.0.1",
                   proto, "dport", str(port), "dnat", "ip", "to", f"10.88.0.5:{port}")
            sh("nft", "-j", "-f", os.path.join(d, "sealed.json"))
            with open(os.path.join(d, "placement.json"), "w") as f:
                f.write(sh("nft", "-j", "list", "table", "inet", "TABLE"))
            hold = os.path.join(d, "hold.py")
            bg(["nsenter", "-t", str(CT), "-n", PY, hold, "CONTAINER", "0.0.0.0", d])
            # The L0 holds the container's address and counts every overlay packet sent to it.
            nx(L0, "sh", "-c", "ip addr add 10.88.0.5/32 dev lo; ip route add 10.66.0.2/32 via 192.168.100.10")
            nx(L0, "nft", "-f", "-", stdin="table inet l0leak {\n chain c {\n  type filter hook prerouting "
               "priority 0; policy accept;\n  ip saddr 10.66.0.0/24 ip daddr 10.88.0.5 counter\n }\n}\n")
            holder = subprocess.Popen(["nsenter", "-t", str(OW), "-n", PY, os.path.join(d, "holder.py"), d])
            children.append(holder)
            wait_for("held")
            # No route yet (a static netplan): datagrams forged under the container's address.
            nx(L0, PY, os.path.join(d, "forge.py"))
            open(os.path.join(d, "forged"), "w").close()
            wait_for("forged.result")
            probe("plain_owner_job_7777", OW, "tcp", "10.66.0.1", 7777)
            # From here the L0 answers as the container, and the guest gets a route for the
            # container's address through the NIC.
            bg(["nsenter", "-t", str(L0), "-n", PY, hold, "IMPOSTOR", "10.88.0.5", d])
            bg(["nsenter", "-t", str(L0), "-n", PY, listener, "IMPOSTOR", "10.88.0.5", "8000"])
            sh("ip", "route", "add", "10.88.0.5/32", "via", "192.168.100.1", "dev", "eth0")
            open(os.path.join(d, "routed"), "w").close()
            holder.wait(timeout=30)
            probe("routed_owner_job_7777", OW, "tcp", "10.66.0.1", 7777)
            # The guest's own connect to the container: as any socket makes it, and as the
            # ingress gate does (bound to the placement's bridge).
            probe("routed_guest_unbound_8000", 0, "tcp", "10.88.0.5", 8000)
            out = sh(PY, os.path.join(d, "bound_probe.py"), "routed_gate_bound_8000", "10.88.0.5", "8000",
                     "BRIDGE").strip().split()
            results[out[1]] = [out[2], " ".join(out[3:])]
            for name in ("held", "forged.result", "routed.result", "CONTAINER.log", "IMPOSTOR.log"):
                path = os.path.join(d, name)
                results[name] = [open(path).read().strip().replace("\n", ",") if os.path.exists(path) else "", ""]
            results["l0_container_packets"] = [str(counter(nx(L0, "nft", "list", "table", "inet", "l0leak"))), ""]
        elif scenario == "prod_compat":
            # The boot table (the NIC's 8002 to the external surface) and the compat listeners:
            # the external surface, the workload surface and the egress relay, in the guest.
            sh("nft", "-j", "-f", os.path.join(d, "boot.json"))
            bg([PY, listener, "EXTERNAL", "0.0.0.0", "18543"])
            bg([PY, listener, "WORKLOAD", "0.0.0.0", "18544"])
            bg([PY, listener, "EGRESS", "0.0.0.0", "18545"])
            for phase in ("init", "sealed"):
                if phase == "sealed":
                    sh("nft", "-j", "-f", os.path.join(d, "sealed.json"))
                for port in (8000, 8001, 8002):
                    probe(f"{phase}_nic_{port}", L0, "tcp", "192.168.100.10", port)
                    probe(f"{phase}_nic_container_{port}", L0, "tcp", "10.88.0.5", port)
                for port in (18543, 18544, 18545):
                    probe(f"{phase}_nic_listener_{port}", L0, "tcp", "192.168.100.10", port)
                probe(f"{phase}_ct_sdk_attest", CT, "tcp", "10.43.50.50", 8443)
                probe(f"{phase}_ct_peer_443", CT, "tcp", "1.2.3.4", 443)
                probe(f"{phase}_ct_peer_80", CT, "tcp", "1.2.3.4", 80)
                probe(f"{phase}_ct_dns", CT, "udp", "8.8.8.8", 53)
                probe(f"{phase}_ct_dns_tcp", CT, "tcp", "8.8.8.8", 53)
                probe(f"{phase}_ct_gateway_8002", CT, "tcp", "10.88.0.1", 8002)
                for port in (18543, 18544, 18545, 8443, 8444):
                    probe(f"{phase}_ct_gateway_{port}", CT, "tcp", "10.88.0.1", port)
            path = os.path.join(d, "peer_tcp.log")
            results["peer_tcp.log"] = [open(path).read().strip().replace("\n", ",") if os.path.exists(path) else "", ""]
        elif scenario in ("hijack", "no_overlay"):
            if overlay:
                probe("plain_owner_job_8888", OW, "tcp", "10.66.0.1", 8888)
                probe("plain_owner_sshd", OW, "tcp", "10.66.0.1", 2202)
                sh("ip", "route", "add", "10.66.0.2/32", "via", "192.168.100.1", "dev", "eth0")
                probe("hijack_owner_job_8888", OW, "tcp", "10.66.0.1", 8888)
                probe("hijack_owner_sshd", OW, "tcp", "10.66.0.1", 2202)
                probe("guest_self_overlay", 0, "tcp", "10.66.0.1", 2202)
                for label, chain in (("guard_forward", "forward"), ("guard_output", "overlay_egress_guard")):
                    listed = sh("nft", "list", "chain", "inet", "chutes_ingress", chain)
                    results[label] = [str(counter(listed)), ""]
            probe("guest_to_l0", 0, "tcp", "192.168.100.1", 9000)
            probe("ct_peer_443", CT, "tcp", "1.2.3.4", 443)
            results["l0_overlay_packets"] = [str(counter(nx(L0, "nft", "list", "table", "inet", "l0count"))), ""]
    finally:
        print("OUTCOME " + json.dumps(results), flush=True)
        for p in children:
            try: p.kill()
            except Exception: pass

    ''')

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
            ip daddr 10.66.0.1 tcp dport 8888 dnat ip to 10.88.0.5:8888
        }
        chain POSTROUTING {
            type nat hook postrouting priority srcnat; policy accept;
            ip saddr 10.88.0.0/16 ip daddr != 10.88.0.0/16 masquerade
        }
    }
    """)


def _render_base(**overrides) -> str:
    defaults = yaml.safe_load((ROLE / "defaults" / "main.yml").read_text())
    defaults.setdefault("storage_node", False)
    defaults.update(overrides)
    env = jinja2.Environment(
        loader=jinja2.FileSystemLoader(str(ROLE / "templates")),
        undefined=jinja2.StrictUndefined,
        keep_trailing_newline=True,
    )
    return env.get_template("base.nft.j2").render(**defaults)


def _placement(
    *,
    sealed: bool,
    allow: bool,
    workload: str = "cord",
    endpoint_isolated: bool = False,
    subnet: str | None = None,
) -> str:
    document = native_network.network_policy(
        TABLE,
        BRIDGE,
        "a" * 64,
        "b" * 64,
        {
            "version": "native-egress-v2",
            "allow_external_egress": allow,
            "workload_class": workload,
        },
        sealed=sealed,
        overlay_iface="wg0",
        endpoint_isolated=endpoint_isolated,
        subnet=subnet,
    )
    return json.dumps(document)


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


def _run(
    directory: Path,
    scenario: str,
    *,
    allow: bool = False,
    base_nft: str | None = None,
    subnet: str | None = SUBNET,
) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "base.nft").write_text(
        base_nft if base_nft is not None else _render_base()
    )
    job_ports = [(8888, "http")]
    if scenario == "container_route":
        job_ports += [(7777, "tcp"), (7778, "udp")]
    (directory / "workload.nft").write_text(
        ingress_policy.render_workload_rules(tuple(job_ports))
    )
    (directory / "netavark.nft").write_text(NETAVARK)
    if scenario == "prod_compat":
        from chutes_agent import prod_compat_net

        for name, sealed in (("initializing.json", False), ("sealed.json", True)):
            (directory / name).write_text(
                json.dumps(
                    native_network.network_policy(
                        TABLE, BRIDGE, "a" * 64, "b" * 64,
                        {"version": "native-egress-v2", "allow_external_egress": False,
                         "workload_class": "cord"},
                        sealed=sealed, overlay_iface="wg0", subnet=subnet,
                        prod_compat="10.88.0.5",
                    )
                )
            )
        (directory / "boot.json").write_text(json.dumps(prod_compat_net.boot_nat_policy()))
    elif scenario == "isolated":
        # An isolated endpoint's job: the closed table in both phases; the ordinary
        # initializing table only to open the flows that predate it.
        for name, sealed in (("initializing.json", False), ("sealed.json", True)):
            (directory / name).write_text(
                _placement(
                    sealed=sealed, allow=False, workload="job", endpoint_isolated=True,
                    subnet=subnet,
                )
            )
        (directory / "permissive.json").write_text(
            _placement(sealed=False, allow=False, workload="job", subnet=subnet)
        )
    else:
        (directory / "initializing.json").write_text(
            _placement(sealed=False, allow=allow, subnet=subnet)
        )
        (directory / "sealed.json").write_text(
            _placement(sealed=True, allow=allow, subnet=subnet)
        )
    for name, text in (
        ("listener.py", LISTENER),
        ("probe.py", PROBE),
        ("peer.py", PEER),
        ("flows.py", FLOWS),
        ("hold.py", HOLD),
        ("holder.py", HOLDER),
        ("forge.py", FORGE),
        ("bound_probe.py", BOUND_PROBE),
    ):
        (directory / name).write_text(text)
    driver = (
        DRIVER.replace('"BRIDGE"', f'"{BRIDGE}"')
        .replace('"TABLE"', f'"{TABLE}"')
        .replace('shutil_which("nft")', repr(shutil.which("nft")))
    )
    (directory / "driver.py").write_text(driver)
    if scenario == "verify":
        shutil.copyfile(
            ROLE / "files" / "chutes-ingress-verify",
            directory / "chutes-ingress-verify",
        )
        podman = directory / "podman"
        podman.write_text("#!/bin/sh\necho netavark\n")
        podman.chmod(0o755)
    # bound_probe.py imports the gate module (an installed package is not assumed).
    sources = [str(_AGENT_SRC), str(REPO_ROOT / "src" / "chutes-guest-common")]
    if os.environ.get("PYTHONPATH"):
        sources.append(os.environ["PYTHONPATH"])
    result = subprocess.run(
        [
            "unshare",
            "-rn",
            sys.executable,
            str(directory / "driver.py"),
            str(directory),
            scenario,
        ],
        capture_output=True,
        text=True,
        timeout=180,
        env=dict(os.environ, PYTHONPATH=os.pathsep.join(sources)),
    )
    lines = [line for line in result.stdout.splitlines() if line.startswith("OUTCOME ")]
    assert lines, result.stdout + result.stderr
    outcome = json.loads(lines[-1][len("OUTCOME ") :])
    assert outcome.get("SETUP") == ["ok", ""], result.stdout + result.stderr
    return outcome


@pytest.fixture(scope="module")
def restricted(netns_tools, tmp_path_factory):
    return _run(tmp_path_factory.mktemp("restricted"), "restricted", allow=False)


@pytest.fixture(scope="module")
def external(netns_tools, tmp_path_factory):
    return _run(tmp_path_factory.mktemp("external"), "external", allow=True)


@pytest.fixture(scope="module")
def isolated(netns_tools, tmp_path_factory):
    return _run(tmp_path_factory.mktemp("isolated"), "isolated")


@pytest.fixture(scope="module")
def hijack(netns_tools, tmp_path_factory):
    return _run(tmp_path_factory.mktemp("hijack"), "hijack")


@pytest.fixture(scope="module")
def no_overlay(netns_tools, tmp_path_factory):
    return _run(tmp_path_factory.mktemp("no-overlay"), "no_overlay")


def test_nic_reaches_the_gate_never_the_container(restricted):
    """The NIC reaches the gate's listeners; the container on no port, in either phase."""
    for phase in ("init", "sealed"):
        assert restricted[f"{phase}_nic_gate_8000"] == [
            "CONNECTED",
            "HELLO-FROM-GATE-8000",
        ], restricted
        assert restricted[f"{phase}_nic_gate_8001"] == [
            "CONNECTED",
            "HELLO-FROM-GATE-8001",
        ], restricted
        assert (
            restricted[f"{phase}_nic_gate_8002"][0] == "ERROR"
        ), restricted  # nothing listens: RST
        for port in (8000, 8001, 8002):
            assert restricted[f"{phase}_nic_container_{port}"][0] == "DROPPED", (
                phase,
                port,
                restricted,
            )


def test_a_stray_publish_cannot_reach_the_container(restricted):
    """A netavark DNAT of 8000, then also a forward accept of the validator ports: still dropped."""
    assert restricted["stray_publish"][0] == "DROPPED", restricted
    assert restricted["stray_publish_and_accept"][0] == "DROPPED", restricted


def test_owner_overlay_job_ports_work_initializing_and_sealed(restricted):
    """Positive control: the owner's overlay job port works in both phases; a
    direct-routed overlay packet reaches the declared job port only."""
    assert restricted["init_owner_job_8888"] == [
        "CONNECTED",
        "HELLO-FROM-CONTAINER-8888",
    ], restricted
    assert restricted["sealed_owner_job_8888"] == [
        "CONNECTED",
        "HELLO-FROM-CONTAINER-8888",
    ], restricted
    assert restricted["owner_direct_8000"][0] == "DROPPED", restricted
    assert restricted["owner_direct_8888"] == [
        "CONNECTED",
        "HELLO-FROM-CONTAINER-8888",
    ], restricted


def test_pre_seal_tcp_and_udp_flows_end_at_the_seal(restricted):
    """Flows the workload opened while initializing carry nothing after the seal, in
    either direction (the peer's pushes and three spoofed resolver datagrams never arrive).
    """
    assert restricted["FLOWS_OPEN"][0] == "ACK before|ANSWER before", restricted
    assert restricted["FLOWS_RESULT"][0] == "", restricted
    for log in ("peer_tcp.log", "peer_udp.log"):
        received = restricted[log][0].split(",")
        assert "before" in received and "after" not in received, (log, restricted)


def test_sealed_restricted_container_reaches_nothing(restricted):
    """After the seal no new TCP/UDP/DNS leaves the container, not to the peer, the gate,
    8443 or 8444."""
    for label in ("ct_peer_443", "ct_dns", "ct_gate_8000", "ct_8443", "ct_8444"):
        assert restricted[f"sealed_{label}"][0] == "DROPPED", (label, restricted)
    # While initializing the same container reached the peer and the resolver.
    assert restricted["init_ct_peer_443"] == ["CONNECTED", "ACK probe"], restricted
    assert restricted["init_ct_dns"] == ["CONNECTED", "ANSWER probe"], restricted


def test_sealed_external_flows_continue(external):
    """With allow_external_egress the pre-seal flow continues and new 443 works."""
    assert external["FLOWS_OPEN"][0] == "ACK before|ANSWER before", external
    result = external["FLOWS_RESULT"][0]
    assert "tcp:ACK after" in result and "tcp:PUSH" in result, external
    assert external["sealed_ct_peer_443"][0] == "CONNECTED", external
    for port in (8000, 8001, 8002):
        assert external[f"sealed_nic_container_{port}"][0] == "DROPPED", external


ISOLATED_PROBES = (
    "nic_container_8000",
    "owner_job_8888",
    "ct_peer_443",
    "ct_peer_80",
    "ct_dns",
    "ct_dns_tcp",
    "ct_gate_8000",
    "ct_8444",
)


def test_an_isolated_endpoint_has_no_outbound_access_from_launch(isolated):
    """From launch, before and after the seal, no packet leaves the container (every probe is
    dropped, not refused) and the owner's overlay reaches nothing; the gate's path stays open."""
    for phase in ("launch", "sealed"):
        for label in ISOLATED_PROBES:
            assert isolated[f"{phase}_{label}"][0] == "DROPPED", (
                phase,
                label,
                isolated,
            )
        assert isolated[f"{phase}_nic_gate_8000"] == [
            "CONNECTED",
            "HELLO-FROM-GATE-8000",
        ], isolated
        assert isolated[f"{phase}_guest_to_container_8000"] == [
            "CONNECTED",
            "HELLO-FROM-CONTAINER-8000",
        ], isolated
    # Nothing reached the public peer or the resolver except the predating flow's own opening.
    assert "probe" not in isolated["peer_tcp.log"][0].split(","), isolated
    assert "probe" not in isolated["peer_udp.log"][0].split(","), isolated


def test_an_established_flow_carries_nothing_once_the_closed_table_is_in(isolated):
    """A TCP connection and a UDP exchange established before the closed table (ESTABLISHED in
    conntrack) carry no byte in either direction once it is loaded: the workload's sends never
    reach the peer, the peer's pushes and three spoofed resolver datagrams never arrive.
    """
    assert isolated["FLOWS_OPEN"][0] == "ACK before|ANSWER before", isolated
    assert isolated["FLOWS_RESULT"][0] == "", isolated
    for log in ("peer_tcp.log", "peer_udp.log"):
        received = isolated[log][0].split(",")
        assert "before" in received and "after" not in received, (log, isolated)


def test_a_host_route_into_the_overlay_carries_no_overlay_reply_out(hijack, no_overlay):
    """A host-installed route into the overlay carries no
    overlay reply out of the NIC; the overlay's own traffic and an image without an overlay keep
    their honest flows."""
    assert hijack["plain_owner_job_8888"] == [
        "CONNECTED",
        "HELLO-FROM-CONTAINER-8888",
    ], hijack
    assert hijack["plain_owner_sshd"] == [
        "CONNECTED",
        "HELLO-FROM-GUEST-SSHD-2202",
    ], hijack
    assert hijack["hijack_owner_job_8888"][0] == "DROPPED", hijack
    assert hijack["hijack_owner_sshd"][0] == "DROPPED", hijack
    assert hijack["guest_self_overlay"] == [
        "CONNECTED",
        "HELLO-FROM-GUEST-SSHD-2202",
    ], hijack
    assert hijack["l0_overlay_packets"][0] == "0", hijack
    assert (
        int(hijack["guard_forward"][0]) > 0 and int(hijack["guard_output"][0]) > 0
    ), hijack
    assert hijack["guest_to_l0"] == ["CONNECTED", "HELLO-FROM-L0-9000"], hijack
    assert no_overlay["guest_to_l0"] == ["CONNECTED", "HELLO-FROM-L0-9000"], no_overlay
    assert no_overlay["ct_peer_443"][0] == "CONNECTED", no_overlay


@pytest.fixture(scope="module")
def container_route(netns_tools, tmp_path_factory):
    # Without the placement table's subnet pin: what the base table and the bound socket do alone.
    return _run(
        tmp_path_factory.mktemp("container-route"), "container_route", subnet=None
    )


HELD = "tcp:CONTAINER one;udp:CONTAINER one"


def test_a_host_route_for_the_container_address_carries_no_owner_flow_out(
    container_route,
):
    """The container's address is pinned to its bridge: datagrams the L0 forges under it never
    reach the owner, and with a NIC route for that address (a DHCP classless route) the owner's
    flows do not leave by the NIC. The gate's bridge-bound upstream connect still reaches the
    container."""
    outcome = container_route
    assert outcome["held"][0] == HELD, outcome
    assert outcome["plain_owner_job_7777"] == [
        "CONNECTED",
        "CONTAINER probe",
    ], outcome
    assert outcome["forged.result"][0] == "", outcome
    assert outcome["routed.result"][0] == "", outcome
    assert outcome["l0_container_packets"][0] == "0", outcome
    assert outcome["IMPOSTOR.log"][0] == "", outcome
    received = outcome["CONTAINER.log"][0].split(",")
    assert received.count("one") == 2 and "two" not in received, outcome
    assert outcome["routed_owner_job_7777"][0] == "DROPPED", outcome
    assert outcome["routed_gate_bound_8000"] == [
        "CONNECTED",
        "HELLO-FROM-CONTAINER-8000",
    ], outcome
    # Control: the route is live for a socket the guest does not bind.
    assert outcome["routed_guest_unbound_8000"] != [
        "CONNECTED",
        "HELLO-FROM-CONTAINER-8000",
    ], outcome


BRIDGE_PINS = (
    '        iifname "wg0" oifname != { "podman*", "cni-podman*" } counter drop\n',
    '        iifname != { "podman*", "cni-podman*" } oifname "wg0" counter drop\n',
)


def test_without_the_bridge_pins_the_route_carried_the_owner_flow_out(
    netns_tools, tmp_path
):
    """Why the bridge pins exist: without them (and without the subnet pin) the forged datagrams
    reach the owner, and with the route the owner's next datagram leaves by the NIC in cleartext.
    """
    rendered = _render_base()
    for pin in BRIDGE_PINS:
        assert rendered.count(pin) == 1, pin
        rendered = rendered.replace(pin, "")
    outcome = _run(tmp_path, "container_route", base_nft=rendered, subnet=None)
    assert outcome["held"][0] == HELD, outcome
    assert "udp:FORGED" in outcome["forged.result"][0].split(";"), outcome
    assert int(outcome["l0_container_packets"][0]) > 0, outcome
    assert "two" in outcome["IMPOSTOR.log"][0].split(","), outcome
    assert "udp:IMPOSTOR two" in outcome["routed.result"][0].split(";"), outcome


def test_the_placement_table_pins_its_subnet_when_given_it(netns_tools, tmp_path):
    """The placement table's subnet pin alone (``network_policy(..., subnet=...)``) keeps the
    container's address on its bridge, and nft lists it as ``verify_network_policy`` expects."""
    rendered = _render_base()
    for pin in BRIDGE_PINS:
        rendered = rendered.replace(pin, "")
    subnet = SUBNET
    outcome = _run(tmp_path, "container_route", base_nft=rendered, subnet=subnet)
    assert outcome["held"][0] == HELD, outcome
    assert outcome["forged.result"][0] == "", outcome
    assert outcome["routed.result"][0] == "", outcome
    assert outcome["l0_container_packets"][0] == "0", outcome
    assert outcome["IMPOSTOR.log"][0] == "", outcome
    assert outcome["routed_guest_unbound_8000"][0] in ("DROPPED", "ERROR"), outcome
    assert outcome["routed_gate_bound_8000"] == [
        "CONNECTED",
        "HELLO-FROM-CONTAINER-8000",
    ], outcome
    listing = json.loads((tmp_path / "placement.json").read_text())
    pinned = json.loads(_placement(sealed=True, allow=False, subnet=subnet))
    native_network.verify_network_policy(pinned, listing)
    with pytest.raises(RuntimeError):
        native_network.verify_network_policy(
            json.loads(_placement(sealed=True, allow=False)), listing
        )


def test_both_verifiers_accept_the_rendered_base_table(netns_tools, tmp_path):
    """The rendered table, loaded and listed in a namespace, carries the
    overlay egress guard; the real boot verifier and ingress_policy's verifier accept it.
    """
    import asyncio

    outcome = _run(tmp_path, "verify")
    assert outcome["VERIFY"][0] == "0", outcome
    assert "chutes-ingress-verify: ok:" in outcome["VERIFY"][1], outcome
    listing = (tmp_path / "listing.json").read_text()
    document = json.loads(listing)
    chains = [item["chain"] for item in document["nftables"] if "chain" in item]
    assert any(
        chain["name"] == "overlay_egress_guard"
        and chain.get("hook") == "output"
        and chain.get("policy") == "accept"
        for chain in chains
    ), chains
    forward = [
        item["rule"]
        for item in document["nftables"]
        if item.get("rule", {}).get("chain") == "forward"
    ]
    first = json.dumps(forward[0]["expr"])
    assert (
        '"daddr"' in first
        and '"10.66.0.0"' in first
        and '"wg0"' in first
        and '"drop"' in first
    ), first
    summary = ingress_policy.parse_table(listing)
    assert ingress_policy._table_is_complete(summary)

    async def runner(_argv):
        return 0, listing, ""

    assert asyncio.run(ingress_policy.verify_base_policy(runner)) == summary


@pytest.fixture(scope="module")
def prod_compat_path(netns_tools, tmp_path_factory):
    return _run(
        tmp_path_factory.mktemp("prod-compat"),
        "prod_compat",
        base_nft=_render_base(chutes_ingress_prod_compat=True),
    )


def test_prod_compat_passes_8000_and_8001_to_the_container_and_8002_to_the_surface(
    prod_compat_path,
):
    """The NIC's 8000/8001 reach the container (prod's TLS and signatures end in the SDK); the
    NIC's 8002 (the advertised attestation port) reaches the external surface, never the
    container's 8002; nothing reaches the container or a compat listener directly."""
    outcome = prod_compat_path
    for phase in ("init", "sealed"):
        assert outcome[f"{phase}_nic_8000"] == ["CONNECTED", "HELLO-FROM-CONTAINER-8000"], outcome
        assert outcome[f"{phase}_nic_8001"] == ["CONNECTED", "HELLO-FROM-CONTAINER-8001"], outcome
        assert outcome[f"{phase}_nic_8002"] == ["CONNECTED", "HELLO-FROM-EXTERNAL-18543"], outcome
        for port in (8000, 8001, 8002):
            assert outcome[f"{phase}_nic_container_{port}"][0] == "DROPPED", (port, outcome)
        for port in (18543, 18544, 18545):
            assert outcome[f"{phase}_nic_listener_{port}"][0] == "DROPPED", (port, outcome)


def test_prod_compat_container_reaches_only_its_surfaces(prod_compat_path):
    """The SDK's 10.43.50.50:8443 reaches the workload surface and any 443 the egress relay; the
    container reaches no other port on the guest (not the external surface, not 8443/8444), no
    plain 80 and no DNS server, by UDP or TCP: its hosts file names the hosts it may reach."""
    outcome = prod_compat_path
    for phase in ("init", "sealed"):
        assert outcome[f"{phase}_ct_sdk_attest"] == ["CONNECTED", "HELLO-FROM-WORKLOAD-18544"], outcome
        assert outcome[f"{phase}_ct_peer_443"] == ["CONNECTED", "HELLO-FROM-EGRESS-18545"], outcome
        assert outcome[f"{phase}_ct_peer_80"][0] == "DROPPED", outcome
        assert outcome[f"{phase}_ct_dns"][0] == "DROPPED", outcome
        assert outcome[f"{phase}_ct_dns_tcp"][0] == "DROPPED", outcome
        assert outcome[f"{phase}_ct_gateway_8002"][0] == "DROPPED", outcome
        for port in (18543, 18544, 18545, 8443, 8444):
            assert outcome[f"{phase}_ct_gateway_{port}"][0] == "DROPPED", (port, outcome)
    # Nothing the container sent reached the public peer directly.
    assert "probe" not in outcome["peer_tcp.log"][0].split(","), outcome


def test_without_the_measured_accepts_no_prod_compat_redirect_is_admitted(netns_tools, tmp_path):
    """The base table without chutes_ingress_prod_compat admits none of the redirects: the agent's
    tables alone open nothing."""
    outcome = _run(tmp_path, "prod_compat", base_nft=_render_base())
    assert outcome["init_nic_8000"][0] == "DROPPED", outcome
    assert outcome["init_nic_8002"][0] == "DROPPED", outcome
    assert outcome["init_ct_sdk_attest"][0] == "DROPPED", outcome
    assert outcome["init_ct_peer_443"][0] == "DROPPED", outcome

