#!/usr/bin/env python3
"""Render the sandbox class's measured configuration on the build host.

Writes into ``--out`` (copied into the image under ``/etc/chutes-sandbox`` by the sandbox-node
role):

* ``platform-endpoints.json``: ``chutes.sandbox-platform-endpoints.v1 {schema, names, cidrs}``,
  sorted, canonical JSON. The build is refused unless the names and CIDRs cover every required
  host: the managed-control origin, the validator socket origin, the validator registry,
  ``metadata.google.internal`` and the mirror endpoint. A name is covered when it equals
  or lies under a platform name; an IPv4 literal when it lies in a platform CIDR.
* ``dns-upstreams.json``: the pinned DoT resolvers, canonical JSON.
* ``mirror.json``: ``{endpoint, repository_prefix: "sandbox/"}``.
* ``api-endpoint.json``: canonical ``{address, port}``, sandbox-api's VPC listener that a runner
TD's relay
  may reach. The address is an IPv4 literal (the runner reaches sandbox-api by IP, without DNS);
  every role's image carries the file, and only role ``runner`` reads it into its session.
* ``egress-manifest.json``: canonical ``[{path, sha256}]`` of the regular files of
  ``chutes_sandbox_egress`` and ``chutes_sandbox_common`` as installed under
  ``/opt/chutes-sandbox`` (paths relative to it), sorted by path, ``__pycache__`` and ``*.pyc``
  excluded; ``egress_service_sha256`` is the sha256 of these bytes.
* ``platform-shapes.json``: canonical ``[{machine_type, provider: "gcp", tee_type, vcpus}]``,
  ascending by ``vcpus`` then machine type, the member shapes the image is built for: one image per
  TEE carries every shape it is predicted for, isolated and shared alike. The shapes are the build's
  prediction rows (``--shapes``, ``gcp_prediction_rows``: ``"VCPUS=MACHINE_TYPE"`` or, naming the
  disk topology the row is predicted over, ``"VCPUS=MACHINE_TYPE:TOPOLOGY"``). The build is refused
  unless every ``(tee_type, machine_type)`` is a member shape (``SHAPES``, the shared module's
  ``SHAPES_V4``), ``vcpus`` is that shape's, a topology named is that shape's, a TDX shape with a
  disk topology names it (``TOPOLOGY_NAMED``: ``"8=c3-standard-8:pd1"``, never
  ``"8=c3-standard-8"``), and no shape or CPU count is listed twice. The agent picks the row for its
  CPU count and refuses a command whose TD is another TEE or a CPU count no row names.

The build is also refused unless the image's ingress policy accepts exactly its shared slots' ports
(``--ingress-slot-tcp``, the ``chutes_ingress_slot_tcp`` the chutes-ingress-policy role rendered):
slot ``i`` of a shared shape serves its sandboxd on ``8100 + i``, so a shape table with a shared
shape needs ``8100-<8100 + its largest slots_max - 1>`` over member v2's rows (every claim's;
TDX ``c3-standard-8``: ``8100-8116``; SEV-SNP ``n2d-standard-32``:
``8100-8180``), and one without needs none (``""``).

Standard library plus the repository's own shared plan module (``--source-root``/
``chutes-sandbox-common``). Usage::

    sandbox_measured_config.py --out DIR --source-root REPO/src --names JSON --cidrs JSON \\
        --upstreams JSON --mirror HOST:PORT --required JSON --api-endpoint ADDRESS:PORT \\
        --tee-type tdx|sev-snp --shapes '["4=c3-standard-4", "8=c3-standard-8:pd1"]' \\
        --ingress-slot-tcp 8100-8116
"""

from __future__ import annotations

import argparse
import hashlib
import ipaddress
import json
import sys
from pathlib import Path
from urllib.parse import urlsplit

MANIFEST_PACKAGES = (
    ("chutes-sandbox-egress/chutes_sandbox_egress", "chutes_sandbox_egress"),
    ("chutes-sandbox-common/chutes_sandbox_common", "chutes_sandbox_common"),
)
REQUIRED_NAMES = ("metadata.google.internal",)
# (tee_type, machine_type) -> (vcpus, disk topology): session v4's member shapes, isolated and
# shared (sandbox_session.SHAPES_V4's vcpus and topology; the shared module needs
# cryptography, which the build host's python3 may lack).
SHAPES = {
    ("tdx", "c3-standard-4"): (4, None),
    ("sev-snp", "n2d-standard-4"): (4, None),
    ("tdx", "c3-standard-8"): (8, "pd1"),
    ("sev-snp", "n2d-standard-32"): (32, "pd1"),
}
MAX_SHAPES = 8
# The TEEs whose rows name their shape's disk topology. A TDX member's RTMR0 is its disk
# topology's (the attached scratch disk adds a boot option), and the build predicts each row over
# the profile its topology names: a shared TDX row without ":pd1" would be predicted and signed
# boot-disk-only (cpu-gcp-tdx-<v>-8vcpu) while the image's shape table offers the shared shape and
# opens its slot ports, so no pd1 capture or pin could ever match it. SEV-SNP rows name no
# topology until a shared capture shows the data disk moves a pinned PCR.
TOPOLOGY_NAMED = ("tdx",)
# A shared shape's slots_max on a member v2, every claim's (SHAPES_MEMBER_V2, refitted
# for SLOT_CONTROL_BYTES_V2), and slot i's sandboxd port base (SLOT_PORT_BASE).
# A member v1's wider range (28 and 120 slots) would admit ports no member v2 slot serves.
SLOTS_MAX = {
    ("tdx", "c3-standard-8"): 17,
    ("sev-snp", "n2d-standard-32"): 81,
}
SLOT_PORT_BASE = 8100


class ConfigError(ValueError):
    pass


def _plans(source_root: Path):
    root = str(source_root / "chutes-sandbox-common")
    if root not in sys.path:
        sys.path.insert(0, root)
    from chutes_sandbox_common import sandbox_egress_plan

    return sandbox_egress_plan


def host_of(value: str) -> str:
    """The host of a URL (``wss://h:p``), an endpoint (``h:p``) or a bare host."""
    if "://" in value:
        host = urlsplit(value).hostname
    else:
        host = value.rsplit(":", 1)[0] if value.count(":") == 1 else value
    if not host:
        raise ConfigError(f"no host in {value!r}")
    return host.lower().rstrip(".")


def covered(host: str, document: dict) -> bool:
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return any(
            host == name or host.endswith("." + name) for name in document["names"]
        )
    return any(address in ipaddress.ip_network(cidr) for cidr in document["cidrs"])


def manifest(source_root: Path) -> bytes:
    entries = []
    for source, destination in MANIFEST_PACKAGES:
        base = source_root / source
        for path in sorted(base.rglob("*")):
            relative = path.relative_to(base)
            if not path.is_file() or path.is_symlink():
                continue
            if "__pycache__" in relative.parts or path.suffix == ".pyc":
                continue
            entries.append(
                {
                    "path": f"{destination}/{relative.as_posix()}",
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            )
    entries.sort(key=lambda entry: entry["path"])
    return json.dumps(
        entries, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode()


def api_endpoint(value: str) -> dict:
    """``ADDRESS:PORT`` as ``{address, port}``: an IPv4 literal and a TCP port."""
    address, _, port = value.rpartition(":")
    try:
        ipaddress.IPv4Address(address)
    except ValueError as exc:
        raise ConfigError("the API endpoint is IPV4ADDRESS:PORT") from exc
    if not port.isdigit() or not 1 <= int(port) <= 65535 or port != str(int(port)):
        raise ConfigError("the API endpoint's port is 1..65535")
    return {"address": address, "port": int(port)}


def platform_shape(tee_type: str, row: str) -> dict:
    """One ``platform-shapes.json`` row from a prediction row ``VCPUS=MACHINE_TYPE[:TOPOLOGY]``:
    a member shape of ``SHAPES``, its vCPUs and, when named, its topology, which a TDX shape
    with a topology must name (``TOPOLOGY_NAMED``)."""
    if not isinstance(row, str) or row.count("=") != 1:
        raise ConfigError(f"a shape row is VCPUS=MACHINE_TYPE[:TOPOLOGY], not {row!r}")
    count, _, rest = row.partition("=")
    machine_type, separator, topology = rest.partition(":")
    if not count.isdigit() or count != str(int(count)):
        raise ConfigError(f"the shape row {row!r} names no vCPU count")
    vcpus = int(count)
    if (tee_type, machine_type) not in SHAPES:
        raise ConfigError(f"{machine_type} is not a {tee_type} member shape")
    shape_vcpus, shape_topology = SHAPES[(tee_type, machine_type)]
    if vcpus != shape_vcpus:
        raise ConfigError(f"{machine_type} has {shape_vcpus} vCPUs")
    if separator and topology != shape_topology:
        raise ConfigError(
            f"{machine_type}'s disk topology is {shape_topology}, not {topology!r}"
        )
    if not separator and shape_topology is not None and tee_type in TOPOLOGY_NAMED:
        raise ConfigError(
            f"the {tee_type} row {row!r} names no disk topology: {machine_type} is predicted "
            f"over its {shape_topology} topology ({vcpus}={machine_type}:{shape_topology})"
        )
    return {
        "machine_type": machine_type,
        "provider": "gcp",
        "tee_type": tee_type,
        "vcpus": vcpus,
    }


def platform_shapes(tee_type: str, rows: list) -> list:
    """``platform-shapes.json``'s document: 1..8 member shapes of one TEE, ascending by vCPUs
    then machine type, no shape and no CPU count twice (the agent picks its row by CPU count).
    """
    if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_SHAPES:
        raise ConfigError(f"the image names 1 to {MAX_SHAPES} member shapes")
    shapes = sorted(
        (platform_shape(tee_type, row) for row in rows),
        key=lambda shape: (shape["vcpus"], shape["machine_type"]),
    )
    counts = [shape["vcpus"] for shape in shapes]
    if len(set(counts)) != len(counts):
        raise ConfigError("two member shapes of the image have one CPU count")
    return shapes


def slot_tcp(tee_type: str, rows: list) -> str:
    """The ingress policy's slot port range for the image's shapes (the module docstring):
    ``"LOW-HIGH"``, or ``""`` when no shape is shared."""
    counts = [
        SLOTS_MAX[(tee_type, shape["machine_type"])]
        for shape in platform_shapes(tee_type, rows)
        if (tee_type, shape["machine_type"]) in SLOTS_MAX
    ]
    if not counts:
        return ""
    return f"{SLOT_PORT_BASE}-{SLOT_PORT_BASE + max(counts) - 1}"


def render(
    *,
    source_root: Path,
    names: list,
    cidrs: list,
    upstreams: list,
    mirror: str,
    required: list,
    api: str,
    tee_type: str,
    shapes: list,
    ingress_slot_tcp: str,
) -> dict[str, bytes]:
    plans = _plans(source_root)
    shape_table = platform_shapes(tee_type, shapes)
    expected = slot_tcp(tee_type, shapes)
    if ingress_slot_tcp != expected:
        raise ConfigError(
            f"the ingress policy's slot ports (chutes_ingress_slot_tcp) are "
            f"{ingress_slot_tcp!r}; the image's shapes need {expected!r}"
        )
    try:
        document = plans.platform_endpoints_document(names, cidrs)
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    if sorted(set(cidrs)) != sorted(cidrs) or len(set(cidrs)) != len(cidrs):
        raise ConfigError("platform CIDRs are listed once each")
    endpoint_host = host_of(mirror)
    if mirror.count(":") != 1 or not mirror.rsplit(":", 1)[1].isdigit():
        raise ConfigError("the mirror endpoint is host:port")
    try:
        # The agent routes to the mirror's address to find its own; the guest
        # resolves no name, so the endpoint is an IPv4 literal.
        ipaddress.IPv4Address(endpoint_host)
    except ValueError as exc:
        raise ConfigError("the mirror endpoint is IPV4ADDRESS:PORT") from exc
    hosts = [host_of(value) for value in [*required, *REQUIRED_NAMES] if value] + [
        endpoint_host
    ]
    missing = [host for host in hosts if not covered(host, document)]
    if missing:
        raise ConfigError(f"the platform endpoints do not cover {missing}")
    if not isinstance(upstreams, list) or not 1 <= len(upstreams) <= 4:
        raise ConfigError("1 to 4 DNS upstreams")
    for upstream in upstreams:
        if (
            set(upstream) != {"address", "port", "server_name"}
            or upstream["port"] != 853
        ):
            raise ConfigError("a DNS upstream is {address, port: 853, server_name}")
        if not plans.address_is_public(upstream["address"], document):
            raise ConfigError(f"DNS upstream {upstream['address']} is not public")
        if not plans.is_hostname(upstream["server_name"]):
            raise ConfigError(f"DNS upstream server name {upstream['server_name']!r}")
    endpoint = api_endpoint(api)
    return {
        "platform-endpoints.json": plans.canonical(document),
        "dns-upstreams.json": plans.canonical(upstreams),
        "mirror.json": json.dumps(
            {"endpoint": mirror, "repository_prefix": "sandbox/"}, sort_keys=True
        ).encode(),
        "egress-manifest.json": manifest(source_root),
        "api-endpoint.json": plans.canonical(endpoint),
        "platform-shapes.json": plans.canonical(shape_table),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--names", required=True)
    parser.add_argument("--cidrs", required=True)
    parser.add_argument("--upstreams", required=True)
    parser.add_argument("--mirror", required=True)
    parser.add_argument("--required", required=True)
    parser.add_argument("--api-endpoint", required=True)
    parser.add_argument("--tee-type", required=True)
    parser.add_argument("--shapes", required=True)
    parser.add_argument("--ingress-slot-tcp", required=True)
    args = parser.parse_args(argv)
    try:
        files = render(
            source_root=args.source_root,
            names=json.loads(args.names),
            cidrs=json.loads(args.cidrs),
            upstreams=json.loads(args.upstreams),
            mirror=args.mirror,
            required=json.loads(args.required),
            api=args.api_endpoint,
            tee_type=args.tee_type,
            shapes=json.loads(args.shapes),
            ingress_slot_tcp=args.ingress_slot_tcp,
        )
    except (ConfigError, ValueError) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    args.out.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (args.out / name).write_bytes(data)
    return 0


if __name__ == "__main__":
    sys.exit(main())
