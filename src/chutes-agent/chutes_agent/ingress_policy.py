"""Per-workload ingress rules and overlay-scoped port publication for the chute runner.

The measured base policy (``table inet chutes_ingress``) accepts a job port only from the owner
overlay interface (``wg0``) and only when the port is in a ``workload_*`` set; this module is the
only writer of those sets. Before a deploy it verifies the base table is live and ``wg0`` is the only
way into the overlay, then installs and verifies the job ports, which the runner publishes on the
overlay address only. Any failure raises before ``podman pull``.

The chute ports are never published: requests reach the workload only through the measured ingress
gate, which alone serves TLS with the key the validator pins, and the base table forwards no
validator port to a container.
"""

from __future__ import annotations

import ipaddress
import json
import os
from pathlib import Path
from typing import Awaitable, Callable, Iterable, Optional

from loguru import logger

BASE_POLICY_PATH = "/etc/chutes-ingress/base.nft"
TABLE = ("inet", "chutes_ingress")
MARKER = "chutes-ingress-base-v1"
WORKLOAD_STATE_PATH = "/run/chutes-ingress/workload.nft"
VALID_PROTOS = frozenset({"tcp", "udp", "http"})
# ssh_only_peers: the overlay addresses of SSH-only gateway peers (chutes-provision fills it; the
# placement fence flushes it with the peers, chutes_agent.wg_peers), restricted to the job sshd.
REQUIRED_SETS = frozenset(
    {
        "validator_tcp",
        "bootstrap_tcp",
        "owner_only_tcp",
        "workload_tcp",
        "workload_udp",
        "ssh_only_peers",
    }
)
SSH_ONLY_SET = "ssh_only_peers"
# Hooks the base table must carry and their policies; the prerouting overlay guard accepts, and its
# rule drops new overlay flows that did not arrive on wg0/lo, before netavark's DNAT.
REQUIRED_HOOKS = {"input": "drop", "forward": "drop", "prerouting": "accept"}
# 8002 is a static member of the base table's ``validator_tcp`` set, so it is never a job port, even
# for a chute that declares no attestation port.
ALWAYS_RESERVED_JOB_PORTS: frozenset[int] = frozenset({8002})

Runner = Callable[[list], Awaitable[tuple]]

JobPorts = tuple[tuple[int, str], ...]


def _default_runner() -> Runner:
    from chutes_agent import runner as runner_mod

    return runner_mod._run


def enforced(config) -> bool:
    """True when this image carries the measured base policy (the marker file on the verity root)."""
    return os.path.isfile(config.ingress_base_policy_path)


def reserved_ports(
    launch: dict, always_reserved: frozenset[int] = ALWAYS_RESERVED_JOB_PORTS
) -> frozenset[int]:
    """The ports no job may use: the verified launch's signed chute ports (the ingress gate's
    listeners and the attestation port), ``always_reserved``, and for an encrypted image 8001, whose
    log server its ingress gate does not forward to.
    """
    ports = launch.get("ports") or {}
    reserved = {int(ports.get("primary", 8000)), int(ports.get("logging", 8001))}
    attestation = ports.get("attestation")
    if attestation:
        reserved.add(int(attestation))
    if launch.get("image_encryption") is not None:
        from chutes_agent.ingress_gate import UPSTREAM_PORTS

        reserved.add(UPSTREAM_PORTS[1])
    return frozenset(reserved | set(always_reserved))


def normalize_job_ports(
    job_ports: Optional[Iterable], reserved: frozenset[int]
) -> JobPorts:
    """Validate the declared ``job_ports`` into sorted ``(port, proto)`` pairs. ``proto`` must be a
    ``str`` in {tcp, udp, http}, case-insensitive (``http`` is kept, so the harness reports
    ``CHUTES_PORT_HTTP_<port>``); a port colliding with a chute port is refused.
    """
    normalized: set[tuple[int, str]] = set()
    for entry in job_ports or []:
        if not isinstance(entry, dict):
            raise RuntimeError("job port entry must be an object with port and proto")
        proto = entry.get("proto")
        if not isinstance(proto, str) or proto.lower() not in VALID_PROTOS:
            raise RuntimeError("job port proto must be tcp, udp or http")
        try:
            port = int(entry["port"])
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError("job port must be an integer") from exc
        if isinstance(entry["port"], bool) or not 1 <= port <= 65535:
            raise RuntimeError(f"job port {entry['port']!r} is out of range")
        if port in reserved:
            raise RuntimeError(f"job port {port} collides with a reserved chute port")
        normalized.add((port, proto.lower()))
    return tuple(sorted(normalized))


def publish_proto(proto: str) -> str:
    """The podman publication protocol for a declared proto (``http`` is TCP on the wire)."""
    return "udp" if proto == "udp" else "tcp"


def publish_args(job_ports: JobPorts, host_ip: str) -> list[str]:
    """``-p <host_ip>:<port>:<port>/<tcp|udp>`` for every job port; never an all-address publish."""
    if not host_ip or host_ip in (
        "0.0.0.0",
        "::",
        "[::]",
    ):  # nosec B104 - refusing the wildcard
        raise RuntimeError(
            "job ports must be published on the overlay or loopback address"
        )
    args: list[str] = []
    for port, proto in job_ports:
        args += ["-p", f"{host_ip}:{port}:{port}/{publish_proto(proto)}"]
    return args


def env_pairs(job_ports: JobPorts) -> dict[str, str]:
    """``CHUTES_PORT_<DECLARED PROTO>_<port>=<port>`` for the harness's activation port_mappings."""
    return {
        f"CHUTES_PORT_{proto.upper()}_{port}": str(port) for port, proto in job_ports
    }


def render_workload_rules(job_ports: JobPorts) -> str:
    """Deterministic nft script that replaces the contents of the two workload sets."""
    family, table = TABLE
    tcp = sorted({port for port, proto in job_ports if publish_proto(proto) == "tcp"})
    udp = sorted({port for port, proto in job_ports if proto == "udp"})
    text = (
        f"flush set {family} {table} workload_tcp\n"
        f"flush set {family} {table} workload_udp\n"
    )
    if tcp:
        text += f"add element {family} {table} workload_tcp {{ {', '.join(map(str, tcp))} }}\n"
    if udp:
        text += f"add element {family} {table} workload_udp {{ {', '.join(map(str, udp))} }}\n"
    return text


def _expected_sets(job_ports: JobPorts) -> dict[str, set[int]]:
    return {
        "workload_tcp": {
            port for port, proto in job_ports if publish_proto(proto) == "tcp"
        },
        "workload_udp": {port for port, proto in job_ports if proto == "udp"},
    }


def _list_table_cmd() -> list[str]:
    family, table = TABLE
    return ["nft", "-j", "list", "table", family, table]


def parse_table(document: object) -> dict:
    """Reduce ``nft -j list table`` output to {marker, hooks: {chain: policy}, sets: {name: {elems}}}
    (port elements as ints, ssh_only_peers addresses as strings)."""
    if isinstance(document, (str, bytes)):
        document = json.loads(document)
    items = document.get("nftables", []) if isinstance(document, dict) else []
    family, table = TABLE
    summary: dict = {"marker": None, "hooks": {}, "sets": {}}
    for item in items:
        if not isinstance(item, dict):
            continue
        if "table" in item:
            entry = item["table"]
            if entry.get("family") == family and entry.get("name") == table:
                summary["marker"] = entry.get("comment")
        elif "chain" in item:
            entry = item["chain"]
            if entry.get("family") != family or entry.get("table") != table:
                continue
            if entry.get("hook") in REQUIRED_HOOKS and entry.get("type") == "filter":
                summary["hooks"][entry["hook"]] = entry.get("policy")
        elif "set" in item:
            entry = item["set"]
            if entry.get("family") != family or entry.get("table") != table:
                continue
            elems: set = set()
            for elem in entry.get("elem") or []:
                if isinstance(elem, (int, str)) and not isinstance(elem, bool):
                    elems.add(elem)
                elif isinstance(elem, dict) and isinstance(
                    elem.get("elem", {}).get("val"), int
                ):
                    elems.add(elem["elem"]["val"])
            summary["sets"][entry.get("name")] = elems
    return summary


def _table_is_complete(summary: dict) -> bool:
    if summary.get("marker") != MARKER:
        return False
    hooks = summary.get("hooks", {})
    if any(hooks.get(hook) != policy for hook, policy in REQUIRED_HOOKS.items()):
        return False
    return REQUIRED_SETS <= set(summary.get("sets", {}))


async def _read_table(nft_runner: Runner) -> dict:
    rc, out, err = await nft_runner(_list_table_cmd())
    if rc != 0:
        raise RuntimeError(
            "in-guest ingress policy is not installed (table inet chutes_ingress): "
            f"{err.strip()[:200]}"
        )
    try:
        return parse_table(out)
    except (json.JSONDecodeError, AttributeError, TypeError) as exc:
        raise RuntimeError(
            "in-guest ingress policy is not installed (table inet chutes_ingress): unparseable"
        ) from exc


async def verify_base_policy(nft_runner: Optional[Runner] = None) -> dict:
    """RuntimeError unless the measured base table (marker, drop hooks, overlay guard, six sets)
    is live."""
    nft_runner = nft_runner or _default_runner()
    summary = await _read_table(nft_runner)
    if not _table_is_complete(summary):
        raise RuntimeError(
            "in-guest ingress policy is not installed (table inet chutes_ingress)"
        )
    return summary


async def verify_overlay_address(
    ip_runner: Optional[Runner] = None,
    iface: str = "wg0",
    overlay_ip: str = "10.66.0.1",
) -> None:
    """RuntimeError unless ``iface`` is the wireguard-go TUN device carrying ``overlay_ip`` and every
    route into the overlay network leaves through ``iface``, so owner traffic never leaves the guest
    outside WireGuard."""
    ip_runner = ip_runner or _default_runner()
    message = (
        f"owner overlay interface {iface} does not carry {overlay_ip} on the wireguard-go TUN "
        "device; refusing to publish job ports"
    )
    rc, out, _err = await ip_runner(["ip", "-j", "-d", "addr", "show", "dev", iface])
    if rc != 0:
        raise RuntimeError(message)
    try:
        links = json.loads(out or "[]")
    except json.JSONDecodeError as exc:
        raise RuntimeError(message) from exc
    overlay = None
    for link in links if isinstance(links, list) else []:
        if not isinstance(link, dict):
            continue
        linkinfo = link.get("linkinfo")
        if not isinstance(linkinfo, dict) or linkinfo.get("info_kind") != "tun":
            continue
        for info in link.get("addr_info") or []:
            if isinstance(info, dict) and info.get("local") == overlay_ip:
                overlay = _overlay_network(overlay_ip, info.get("prefixlen"))
                break
        if overlay is not None:
            break
    if overlay is None:
        raise RuntimeError(message)
    await _verify_overlay_routing(ip_runner, iface, overlay)


def _overlay_network(
    overlay_ip: str, prefixlen: object
) -> Optional[ipaddress.IPv4Network]:
    if type(prefixlen) is not int or not 1 <= prefixlen <= 32:
        return None
    try:
        network = ipaddress.ip_interface(f"{overlay_ip}/{prefixlen}").network
    except ValueError:
        return None
    return network if isinstance(network, ipaddress.IPv4Network) else None


def _route_destination(dst: object) -> Optional[ipaddress.IPv4Network]:
    if dst == "default":
        return ipaddress.IPv4Network("0.0.0.0/0")
    if not isinstance(dst, str):
        return None
    try:
        return ipaddress.IPv4Network(dst, strict=False)
    except ValueError:
        return None


def _route_devices(route: dict) -> list:
    nexthops = route.get("nexthops")
    if isinstance(nexthops, list) and nexthops:
        return [hop.get("dev") if isinstance(hop, dict) else None for hop in nexthops]
    return [route.get("dev")]


async def _ip_json(ip_runner: Runner, command: list, refusal: str) -> list:
    rc, out, _err = await ip_runner(command)
    if rc != 0:
        raise RuntimeError(refusal)
    try:
        parsed = json.loads(out or "[]")
    except json.JSONDecodeError as exc:
        raise RuntimeError(refusal) from exc
    if not isinstance(parsed, list):
        raise RuntimeError(refusal)
    return parsed


async def _verify_overlay_routing(
    ip_runner: Runner, iface: str, overlay: ipaddress.IPv4Network
) -> None:
    unproven = (
        f"could not prove that the owner overlay {overlay} is routed only through {iface}; "
        "refusing to publish job ports"
    )
    links = await _ip_json(ip_runner, ["ip", "-j", "-4", "addr", "show"], unproven)
    for link in links:
        if not isinstance(link, dict):
            raise RuntimeError(unproven)
        if link.get("ifname") == iface:
            continue
        for info in link.get("addr_info") or []:
            if not isinstance(info, dict):
                raise RuntimeError(unproven)
            try:
                local = ipaddress.ip_address(info.get("local"))
            except ValueError:
                raise RuntimeError(unproven) from None
            if local in overlay:
                raise RuntimeError(
                    f"a link other than {iface} carries an address inside the owner overlay "
                    f"{overlay}; refusing to publish job ports"
                )
    routes = await _ip_json(
        ip_runner, ["ip", "-j", "-4", "route", "show", "table", "all"], unproven
    )
    connected = False
    for route in routes:
        if not isinstance(route, dict):
            raise RuntimeError(unproven)
        destination = _route_destination(route.get("dst"))
        if destination is None:
            raise RuntimeError(unproven)
        if not destination.subnet_of(overlay):
            continue
        if any(device != iface for device in _route_devices(route)):
            raise RuntimeError(
                f"a route into the owner overlay {overlay} ({destination}) does not leave "
                f"through {iface}; refusing to publish job ports"
            )
        connected = connected or destination == overlay
    if not connected:
        raise RuntimeError(
            f"the owner overlay {overlay} has no route through {iface}; refusing to publish "
            "job ports"
        )


def _write_state(state_path: str, text: str) -> None:
    path = Path(state_path)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="ascii") as fh:
        fh.write(text)
    os.chmod(path, 0o600)


async def _load_and_verify(
    nft_runner: Runner, state_path: str, expected: dict[str, set[int]]
) -> None:
    rc, _out, err = await nft_runner(["nft", "-f", state_path])
    if rc != 0:
        raise RuntimeError(
            f"failed to install workload ingress rules: {err.strip()[:400]}"
        )
    summary = await _read_table(nft_runner)
    if not _table_is_complete(summary):
        raise RuntimeError(
            "failed to install workload ingress rules: base table incomplete"
        )
    for name, ports in expected.items():
        if summary["sets"].get(name) != ports:
            raise RuntimeError(
                f"failed to install workload ingress rules: set {name} holds "
                f"{sorted(summary['sets'].get(name, set()))}, expected {sorted(ports)}"
            )


async def apply_workload_rules(
    job_ports: JobPorts,
    nft_runner: Optional[Runner] = None,
    state_path: str = WORKLOAD_STATE_PATH,
) -> None:
    """Replace the workload sets with ``job_ports`` (persisted for re-apply) and verify them."""
    nft_runner = nft_runner or _default_runner()
    _write_state(state_path, render_workload_rules(job_ports))
    await _load_and_verify(nft_runner, state_path, _expected_sets(job_ports))


async def clear_workload_rules(
    nft_runner: Optional[Runner] = None, state_path: str = WORKLOAD_STATE_PATH
) -> None:
    """Flush both workload sets (``nft flush set ...``) and drop the persisted rule file."""
    nft_runner = nft_runner or _default_runner()
    family, table = TABLE
    try:
        os.unlink(state_path)
    except FileNotFoundError:
        pass
    for name in ("workload_tcp", "workload_udp"):
        rc, _out, err = await nft_runner(["nft", "flush", "set", family, table, name])
        if rc != 0:
            raise RuntimeError(
                f"failed to clear workload ingress rules: {err.strip()[:400]}"
            )


async def reapply_workload_rules_if_present(
    nft_runner: Optional[Runner] = None,
    podman_runner: Optional[Runner] = None,
    state_path: str = WORKLOAD_STATE_PATH,
    podman: str = "podman",
) -> bool:
    """Agent startup: re-install the persisted workload rules under a running chute container (a
    policy reload empties the sets); otherwise remove the stale file and flush the sets. Returns True
    when rules were re-applied.
    """
    nft_runner = nft_runner or _default_runner()
    podman_runner = podman_runner or _default_runner()
    rc, out, err = await podman_runner(
        [podman, "ps", "--filter", "name=chute-", "--format", "{{.Names}}"]
    )
    if rc != 0:
        raise RuntimeError(
            f"podman ps failed while re-applying ingress rules: {err.strip()[:200]}"
        )
    running = [name for name in out.split() if name.strip().startswith("chute-")]
    if running and os.path.isfile(state_path):
        rc, _out, err = await nft_runner(["nft", "-f", state_path])
        if rc != 0:
            raise RuntimeError(
                f"failed to re-apply workload ingress rules: {err.strip()[:400]}"
            )
        summary = await _read_table(nft_runner)
        if not _table_is_complete(summary):
            raise RuntimeError(
                "failed to re-apply workload ingress rules: base table incomplete"
            )
        logger.info(f"re-applied workload ingress rules for {', '.join(running)}")
        return True
    if not running:
        await clear_workload_rules(nft_runner, state_path)
    return False
