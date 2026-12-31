"""The owner images' and stage 0's packet rules (chutes_vm_guest.policy) in a throwaway network namespace (no
root: ``unshare -rn``): installed and read back as ``install_policy`` does, then TCP connections to the two
listeners with and without IPv4 options.
"""

import json
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
REQUIRE = os.environ.get("CHUTES_REQUIRE_NETNS_TESTS") == "1"
SOURCES = [
    str(ROOT / "src" / name)
    for name in ("chutes-vm-guest", "chutes-agent", "chutes-guest-common")
]

SCRIPT = textwrap.dedent("""
    import asyncio, json, socket, subprocess, sys, threading
    from chutes_vm_guest.policy import install_policy

    def sh(*argv):
        subprocess.run(argv, check=True)

    outside = subprocess.Popen(["unshare", "-n", "sleep", "60"])
    while not subprocess.run(["nsenter", "-t", str(outside.pid), "-n", "ip", "-o", "link"],
                             capture_output=True, text=True).stdout.count("\\n") == 1:
        pass
    sh("ip", "link", "add", "nic", "type", "veth", "peer", "name", "peer")
    sh("ip", "link", "set", "peer", "netns", str(outside.pid))
    sh("ip", "addr", "add", "10.9.0.1/24", "dev", "nic")
    sh("ip", "link", "set", "nic", "up")
    sh("ip", "link", "set", "lo", "up")
    sh("nsenter", "-t", str(outside.pid), "-n", "sh", "-c",
       "ip addr add 10.9.0.2/24 dev peer; ip link set peer up")
    for port in (8443, 8444, 8080):
        listener = socket.create_server(("0.0.0.0", port))
        def serve(listener=listener):
            while True:
                listener.accept()[0].close()
        threading.Thread(target=serve, daemon=True).start()
    probe = (
        "import socket, sys\\n"
        "s = socket.socket(); s.settimeout(1.5)\\n"
        "if sys.argv[2] == 'options': s.setsockopt(socket.IPPROTO_IP, socket.IP_OPTIONS, bytes([1] * 4))\\n"
        "try: s.connect(('10.9.0.1', int(sys.argv[1]))); print('open')\\n"
        "except OSError: print('closed')\\n"
    )
    def connect(port, how):
        return subprocess.run(["nsenter", "-t", str(outside.pid), "-n", sys.executable, "-c", probe, str(port), how],
                              capture_output=True, text=True, check=True).stdout.strip()
    answers = {"before": {f"{port}-{how}": connect(port, how) for port in (8443, 8444) for how in ("plain", "options")}}
    for sealed in (False, True):
        asyncio.run(install_policy(sealed, sealed=sealed))
        answers["sealed" if sealed else "initializing"] = {
            f"{port}-{how}": connect(port, how) for port in (8443, 8444, 8080) for how in ("plain", "options")
        }
    # What the handover does with the table.
    sh("nft", "delete", "table", "inet", "chutes_vm")
    answers["handover"] = subprocess.run(["nft", "list", "tables"], capture_output=True, text=True).stdout.strip()
    outside.kill()
    print("ANSWERS " + json.dumps(answers))
    """)


@pytest.fixture(scope="module")
def answers():
    missing = [
        tool
        for tool in ("unshare", "nsenter", "nft", "ip")
        if shutil.which(tool) is None
    ]
    if (
        missing
        or subprocess.run(
            ["unshare", "-rn", "nft", "list", "ruleset"], capture_output=True
        ).returncode
    ):
        problem = f"network namespaces or tools are unavailable: {missing}"
        pytest.fail(problem) if REQUIRE else pytest.skip(problem)
    result = subprocess.run(
        ["unshare", "-rn", sys.executable, "-c", SCRIPT],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(SOURCES)},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    (line,) = [
        line for line in result.stdout.splitlines() if line.startswith("ANSWERS ")
    ]
    return json.loads(line.removeprefix("ANSWERS "))


@pytest.mark.parametrize("phase", ["initializing", "sealed"])
def test_the_listeners_refuse_only_tcp_with_ipv4_options(answers, phase):
    assert set(answers["before"].values()) == {"open"}, answers
    assert answers[phase] == {
        "8443-plain": "open",
        "8444-plain": "open",
        "8080-plain": "closed",
        "8443-options": "closed",
        "8444-options": "closed",
        "8080-options": "closed",
    }, answers


def test_the_handover_leaves_no_rule_behind(answers):
    assert answers["handover"] == "", answers
