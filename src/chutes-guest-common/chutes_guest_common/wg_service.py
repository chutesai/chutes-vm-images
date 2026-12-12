"""WireGuard lifecycle under the same lock as placement and provisioning."""

import argparse
import contextlib
import ipaddress
import os
import re
import stat
import subprocess
import time
from pathlib import Path

from chutes_guest_common.wg_peer_state import PeerState, PeerStateError, empty_state


def _run(
    argv: list[str], *, input: bytes | None = None, check: bool = True, capture: bool = True
):
    result = subprocess.run(
        argv,
        input=input,
        check=False,
        stdout=subprocess.PIPE if capture else subprocess.DEVNULL,
        # The daemon inherits the service journal, never a pipe held open for run().
        stderr=subprocess.PIPE if capture else None,
        env={**os.environ, "LOG_LEVEL": "error"} if argv[0] == "wireguard-go" else None,
        timeout=30,
    )
    if check and result.returncode:
        detail = (result.stderr or b"").decode("utf-8", errors="replace")
        # wg can echo malformed key-file contents in these diagnostics. Keep only
        # the error description, and never log stdout (genkey returns a secret).
        if any(marker in detail for marker in (
            "Key is not ", "Found trailing character in key file"
        )):
            # Malformed key data can span lines; redact the whole diagnostic.
            detail = "WireGuard rejected key-file contents [redacted]"
        detail = re.sub(r"[A-Za-z0-9+/]{43}=", "[redacted key]", detail)[:2048].strip()
        operation = " ".join(argv[:2])
        raise PeerStateError(
            f"{operation} failed (exit {result.returncode}): "
            f"{detail or 'see service journal'}"
        )
    return result


def _keypair(directory: Path) -> Path:
    key_path = directory / "private"
    try:
        fd = os.open(key_path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    except FileNotFoundError:
        key = _run(["wg", "genkey"]).stdout
        fd = os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        try:
            os.write(fd, key)
            os.fsync(fd)
        finally:
            os.close(fd)
    else:
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > 128:
                raise PeerStateError("invalid WireGuard key file")
            key = os.read(fd, 129)
        finally:
            os.close(fd)
    public = _run(["wg", "pubkey"], input=key).stdout
    fd = os.open(directory / "public", os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    try:
        os.write(fd, public)
        os.fsync(fd)
    finally:
        os.close(fd)
    return key_path


def service_action(action: str) -> None:
    directory = Path(os.environ.get("WG_DIR", "/run/chutes-wg"))
    iface = os.environ.get("WG_IFACE", "wg0")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,15}", iface):
        raise ValueError("invalid WireGuard interface")
    state = PeerState(os.environ.get("WG_PEER_STATE_PATH", str(directory / "peers.json")))
    marker = state.path.with_name(state.path.name + ".initialized")
    with state.lock():
        try:
            current = state.load()
        except PeerStateError:
            # Only the first fresh-boot start establishes empty authority. Losing a previously
            # initialized map must never turn a running or restarted service into an idle one.
            exists = _run(["ip", "link", "show", "dev", iface], check=False).returncode == 0
            if action != "start" or os.path.lexists(state.path) or os.path.lexists(marker) or exists:
                _run(["ip", "link", "set", "dev", iface, "down"], check=False)
                raise
            current = empty_state()
        current["interface_ready"] = False
        state.save(current)
        marker_fd = os.open(marker, os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        os.close(marker_fd)
        exists = _run(["ip", "link", "show", "dev", iface], check=False).returncode == 0
        if exists:
            _run(["ip", "link", "set", "dev", iface, "down"])
            _run(["ip", "link", "delete", "dev", iface])
        current["peers"] = {}
        state.save(current)
        # No peer is left: the SSH-only peers' addresses go too (the measured ingress
        # table's set; an image without that table has nothing to empty).
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            _run(["nft", "flush", "set", "inet", "chutes_ingress", "ssh_only_peers"], check=False)
        if action == "stop":
            return
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        key_path = _keypair(directory)
        address = ipaddress.ip_interface(
            f"{os.environ.get('WG_OVERLAY_SERVER_IP', '10.66.0.1')}/"
            f"{os.environ.get('WG_OVERLAY_CIDR_BITS', '24')}"
        )
        listen_port = int(os.environ.get("WG_LISTEN_PORT", "51820"))
        if not 1 <= listen_port <= 65535:
            raise ValueError("invalid WireGuard listen port")
        try:
            # The userspace daemon must not retain a pipe that run() waits to drain.
            _run(["wireguard-go", iface], capture=False)
            deadline = time.monotonic() + 5
            while _run(["ip", "link", "show", "dev", iface], check=False).returncode != 0:
                if time.monotonic() >= deadline:
                    raise PeerStateError("WireGuard interface did not appear")
                time.sleep(0.1)
            _run(["wg", "set", iface, "private-key", str(key_path), "listen-port", str(listen_port)])
            _run(["ip", "addr", "replace", str(address), "dev", iface])
            _run(["ip", "link", "set", "dev", iface, "up"])
            if _run(["wg", "show", iface, "peers"]).stdout.strip():
                raise PeerStateError("WireGuard restarted with unexpected peers")
            current["interface_ready"] = True
            state.save(current)
        except BaseException:
            with contextlib.suppress(Exception):
                _run(["ip", "link", "set", "dev", iface, "down"], check=False)
            raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("start", "stop"))
    service_action(parser.parse_args().action)


if __name__ == "__main__":
    main()
