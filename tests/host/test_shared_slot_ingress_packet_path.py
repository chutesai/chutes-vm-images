"""Shared-slot ports through the in-guest ingress policy, in throwaway network namespaces (no
root: ``unshare -rn``): a slot range (``chutes_ingress_slot_tcp``, set only by the sandbox class)
admits exactly its ports, an image without one admits no slot port, and 8001 is a validator port
on every image.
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
REQUIRE = os.environ.get("CHUTES_REQUIRE_NETNS_TESTS") == "1"

LISTENER = textwrap.dedent("""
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
    """)

PROBE = textwrap.dedent("""
    import socket, sys
    host = sys.argv[1]
    for port in map(int, sys.argv[2:]):
        try:
            s = socket.create_connection((host, port), timeout=1.5)
            data = s.recv(32).decode().strip(); s.close()
            print(f"RESULT {port} CONNECTED {data}")
        except socket.timeout:
            print(f"RESULT {port} DROPPED")
        except OSError as e:
            print(f"RESULT {port} ERROR {e.errno}")
    """)

SCRIPT = textwrap.dedent("""
    #!/bin/bash
    # Runs INSIDE the guest namespace (uid 0 in a user namespace; no real root).
    set -eu
    D="$1"; PY="$2"; shift 2
    unshare -n sleep 60 & API=$!
    sleep 0.3
    trap 'kill $API 2>/dev/null; pkill -P $$ 2>/dev/null || true' EXIT
    ip link add eth0 type veth peer name apieth
    ip link set apieth netns $API
    ip addr add 192.168.100.10/24 dev eth0; ip link set eth0 up; ip link set lo up
    nsenter -t $API -n sh -c 'ip link set lo up; ip addr add 192.168.100.1/24 dev apieth; \
        ip link set apieth up'
    "$PY" "$D/listener.py" "$@" & LS=$!
    sleep 0.5
    nft -f "$D/base.nft"
    echo "SETUP ok"
    nsenter -t $API -n "$PY" "$D/probe.py" 192.168.100.10 "$@"
    kill $LS 2>/dev/null || true
    """).lstrip()

# image -> (chutes_ingress_slot_tcp, {port: admitted})
IMAGES = {
    "tdx_shared": ("8100-8116", {8001: True, 8100: True, 8116: True, 8117: False}),
    "sev-snp_shared": ("8100-8180", {8001: True, 8100: True, 8180: True, 8181: False}),
    "isolated": ("", {8001: True, 8100: False}),
}


def _render(slot_tcp: str) -> str:
    defaults = yaml.safe_load((ROLE / "defaults" / "main.yml").read_text())
    defaults.setdefault("storage_node", False)
    defaults.update(chutes_ingress_slot_tcp=slot_tcp)
    env = jinja2.Environment(
        loader=jinja2.FileSystemLoader(str(ROLE / "templates")),
        undefined=jinja2.StrictUndefined,
        keep_trailing_newline=True,
        trim_blocks=True,  # as ansible.builtin.template renders it
    )
    return env.get_template("base.nft.j2").render(**defaults)


def _prerequisite(problem: str) -> None:
    if REQUIRE:
        pytest.fail(f"CHUTES_REQUIRE_NETNS_TESTS=1 but {problem}")
    pytest.skip(problem)


@pytest.fixture(scope="module")
def netns_tools():
    for tool in ("unshare", "nsenter", "nft", "ip"):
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


@pytest.mark.parametrize("image", sorted(IMAGES))
def test_the_nic_reaches_each_slot_port_of_the_images_shapes_and_8001(
    netns_tools, tmp_path, image
):
    slot_tcp, expected = IMAGES[image]
    (tmp_path / "base.nft").write_text(_render(slot_tcp))
    (tmp_path / "listener.py").write_text(LISTENER)
    (tmp_path / "probe.py").write_text(PROBE)
    script = tmp_path / "slot-ports.sh"
    script.write_text(SCRIPT)
    ports = [str(port) for port in expected]
    result = subprocess.run(
        ["unshare", "-rn", "bash", str(script), str(tmp_path), sys.executable, *ports],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "SETUP ok" in result.stdout, result.stdout + result.stderr
    outcome = {}
    for line in result.stdout.splitlines():
        if line.startswith("RESULT "):
            _r, port, verdict, *rest = line.split()
            outcome[int(port)] = (verdict, " ".join(rest))
    for port, admitted in expected.items():
        if admitted:
            assert outcome[port] == ("CONNECTED", f"PORT-{port}"), (port, outcome)
        else:
            assert outcome[port] == ("DROPPED", ""), (port, outcome)
