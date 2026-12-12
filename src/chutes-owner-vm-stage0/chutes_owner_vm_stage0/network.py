"""Stage-0 networking that the owner OS keeps across switch-root.

- **The boot's netplan** ``/run/netplan/60-chutes-vm.yaml``, ``critical: true`` (networkd never takes
  the address away): bare metal, the static address, gateway and DNS of the verified config disk;
  GCP, DHCP on the primary NIC matched by MAC, written at the handover for the owner OS. Stage 0's own
  GCP boot network is the image's ``/etc/systemd/network/05-owner-vm-stage0-gcp.network`` (DHCPv4 on
  the gVNIC, by its driver), so the primary NIC is the one its lease gave the default route; before
  any route it is the one gVNIC. The netplan is written with its own mode 0600 (netplan
  warns about a wider file). Stage 0 never changes the umask of a ``netplan generate``: a
  process-wide ``umask 077`` around it makes the generated ``.network`` files unreadable to
  systemd-network, which drops the lease.
- **Kernel WireGuard** ``wg0``: 10.66.0.1/24, port 51820, MTU 1280, one peer per owner key with a
  /32 in 10.66.0.0/24. The private key reaches ``wg`` on stdin only (26.04's AppArmor ``wg``
  profile reads key files only under ``/etc/wireguard``; stage 0 also loads no AppArmor profile). The
  interface and its key persist in the kernel across switch-root; no owner ``.network`` matches it.
"""

from __future__ import annotations

import ipaddress
import os
from pathlib import Path
from typing import Optional

import yaml  # type: ignore[import-untyped]

OWNER_NETPLAN = Path("/run/netplan/60-chutes-vm.yaml")
WG_INTERFACE = "wg0"
WG_PORT = 51820
WG_MTU = 1280
OVERLAY_SERVER_IP = "10.66.0.1"
OVERLAY_PREFIX = 24
FIRST_PEER_HOST = 2
# The GCE gVNIC's kernel driver (an owner VM's instance has exactly one gVNIC interface).
GCP_NIC_DRIVER = "gve"
ROUTE_FILE = Path("/proc/net/route")
SYS_NET = Path("/sys/class/net")


def write_netplan(document: dict, path: Path = OWNER_NETPLAN) -> None:
    """Write the owner's /run netplan with mode 0600 set on the file itself (never via umask)."""
    data = yaml.safe_dump(document, sort_keys=True).encode("utf-8")
    path.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    fd = os.open(
        temporary,
        os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW | os.O_CLOEXEC,
        0o600,
    )
    try:
        os.fchmod(fd, 0o600)
        view = memoryview(data)
        while view:
            view = view[os.write(fd, view) :]
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(temporary, path)


def static_netplan(address: str, gateway: str, dns: str) -> dict:
    """Bare metal: the verified config disk's address (``a.b.c.d/24``), gateway and DNS."""
    interface = ipaddress.IPv4Interface(address)
    if (
        interface.network.prefixlen != 24
        or ipaddress.IPv4Address(gateway) not in interface.network
    ):
        raise ValueError("the static address is not a /24 with its gateway inside")
    return {
        "network": {
            "version": 2,
            "renderer": "networkd",
            "ethernets": {
                "any-ethernet": {
                    "match": {"name": "en*"},
                    "addresses": [str(interface)],
                    "routes": [
                        {"to": "default", "via": str(ipaddress.IPv4Address(gateway))}
                    ],
                    "nameservers": {"addresses": [str(ipaddress.IPv4Address(dns))]},
                    "critical": True,
                }
            },
        }
    }


def dhcp_netplan(mac: str) -> dict:
    """GCP: DHCP on the gVNIC, matched by its MAC address."""
    mac = mac.strip().lower()
    if len(mac.split(":")) != 6 or any(len(part) != 2 for part in mac.split(":")):
        raise ValueError("not a MAC address")
    return {
        "network": {
            "version": 2,
            "renderer": "networkd",
            "ethernets": {
                "primary": {
                    "match": {"macaddress": mac},
                    "dhcp4": True,
                    "critical": True,
                }
            },
        }
    }


def nic_driver(name: str, sys_net: Path = SYS_NET) -> Optional[str]:
    """The kernel driver bound to a NIC's device (``device/driver``); None for a virtual link."""
    try:
        return Path(os.readlink(sys_net / name / "device" / "driver")).name
    except OSError:
        return None


def primary_nic(
    route_file: Path = ROUTE_FILE,
    sys_net: Path = SYS_NET,
    driver: str = GCP_NIC_DRIVER,
) -> tuple:
    """``(interface, mac)`` of the IPv4 default route; with no default route yet (no lease), the one
    NIC bound to ``driver``. Refused when neither names exactly one NIC."""

    def mac(name: str) -> str:
        return (sys_net / name / "address").read_text(encoding="ascii").strip()

    for line in route_file.read_text(encoding="ascii").splitlines()[1:]:
        fields = line.split()
        if len(fields) >= 2 and fields[1] == "00000000":
            return fields[0], mac(fields[0])
    nics = sorted(
        entry.name
        for entry in sys_net.iterdir()
        if nic_driver(entry.name, sys_net) == driver
    )
    if len(nics) != 1:
        raise RuntimeError(
            f"no IPv4 default route and {len(nics)} NICs bound to {driver}"
        )
    return nics[0], mac(nics[0])


def peer_addresses(peers: list) -> list:
    """``[{public_key, address}]``: the owner's keys in order on 10.66.0.2/32, .3/32, ..."""
    from chutes_owner_vm_stage0.protocol import b64

    return [
        {"public_key": b64(key), "address": f"10.66.0.{FIRST_PEER_HOST + index}/32"}
        for index, key in enumerate(peers)
    ]


def server_key():
    """A fresh X25519 WireGuard server key for this boot: (private bytes, public base64)."""
    from chutes_owner_vm_stage0.protocol import b64
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey

    key = X25519PrivateKey.generate()
    private = bytearray(
        key.private_bytes(
            serialization.Encoding.Raw,
            serialization.PrivateFormat.Raw,
            serialization.NoEncryption(),
        )
    )
    public = b64(
        key.public_key().public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw
        )
    )
    return private, public


async def configure_wireguard(private_key: bytearray, peers: list, run_command) -> None:
    """Kernel ``wg0`` with the boot's server key (stdin) and the owner's peers."""
    from chutes_owner_vm_stage0.protocol import b64

    exists = await run_command(["ip", "link", "show", "dev", WG_INTERFACE], check=False)
    if exists.returncode != 0:
        await run_command(
            ["ip", "link", "add", "dev", WG_INTERFACE, "type", "wireguard"]
        )
    argv = [
        "wg",
        "set",
        WG_INTERFACE,
        "private-key",
        "/dev/stdin",
        "listen-port",
        str(WG_PORT),
    ]
    for peer in peer_addresses(peers):
        argv += ["peer", peer["public_key"], "allowed-ips", peer["address"]]
    await run_command(argv, stdin=(b64(private_key) + "\n").encode("ascii"))
    await run_command(
        [
            "ip",
            "address",
            "replace",
            f"{OVERLAY_SERVER_IP}/{OVERLAY_PREFIX}",
            "dev",
            WG_INTERFACE,
        ]
    )
    await run_command(
        ["ip", "link", "set", "dev", WG_INTERFACE, "mtu", str(WG_MTU), "up"]
    )


def wireguard_block(public_key: str, peers: list) -> dict:
    return {
        "server_public_key": public_key,
        "listen_port": WG_PORT,
        "overlay_server_ip": OVERLAY_SERVER_IP,
        "peers": peer_addresses(peers),
    }


def netplan_for_gcp(route_file: Path = ROUTE_FILE, sys_net: Path = SYS_NET) -> dict:
    """The owner OS's netplan: DHCP on the primary NIC (``primary_nic``), matched by its MAC."""
    _name, mac = primary_nic(route_file, sys_net)
    return dhcp_netplan(mac)
