"""Measured parser of the host-authored per-guest config volume.

The untrusted bare-metal host writes every guest's config disk (the host launcher's config-volume
producer). The guest never installs anything from that disk as configuration:
``apply-config-volume.sh`` hands each entry to this module, which

* reads it with a bounded, non-following read (``O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC``; the entry
  must be one regular file with exactly one link, within its byte bound);
* parses it against the honest producer's exact grammar; and
* writes the guest's own canonical output (the host's bytes never reach ``/etc/netplan``).

Any other shape is refused: the CLI exits 2 with one stderr line naming the entry and the rule
(never the value), and the unit's ``FailureAction=poweroff-force`` powers the guest off before
networking.

The grammar is exactly the producer's:

* ``network-config.yaml`` (16 KiB): the producer's netplan document: ``network.version`` 2, the
  single ethernet ``any-ethernet`` matched on ``name: "en*"``, one IPv4 ``/24`` interface address
  (not the network or broadcast address), one ``{to: default, via: <IPv4 in that /24, not the
  address>}`` route, exactly one nameserver IP literal (no IPv6 zone id) and an optional ``search``
  list of multi-label DNS domains; no other key; no YAML anchor, alias, explicit tag or duplicate
  key. The interface network never overlaps the owner overlay (``OWNER_OVERLAY_NETWORK``: a NIC
  numbered there would carry overlay replies out of the guest in cleartext), nor a loopback,
  link-local, multicast, reserved or ``0.0.0.0/8`` network.
* ``hostname`` (256 bytes): one RFC 1123 label after at most one trailing newline.
* every allow-listed ``chutes-*`` entry (1 MiB): printable ASCII after at most one trailing newline,
  non-empty, no surrounding whitespace, no backslash and no leading quote (each ``VAR=value`` line
  reads back as exactly its value through systemd's ``EnvironmentFile=`` parser, the file's
  consumer); ``CHUTES_EXTERNAL_HOST`` one IP literal (no IPv6 zone id)
  or one DNS name of at most 253 characters (the producer's grammar), ``CHUTES_EXTERNAL_PORTS``
  unique ``name=port`` pairs, ``CHUTES_TEE_ENDPOINTS`` the producer's five-key JSON object. The
  allow-list itself stays in the shell script (``is_allowed``); this module checks that each
  variable is the shell's normalisation of its file name and that no two entries name one variable.

Standard library and PyYAML only.
"""

from __future__ import annotations

import argparse
import contextlib
import ipaddress
import json
import os
import re
import stat
import sys
import tempfile
from typing import Iterable, Sequence

import yaml

NETWORK_CONFIG_ENTRY = "network-config.yaml"
HOSTNAME_ENTRY = "hostname"

NETWORK_CONFIG_LIMIT = 16 * 1024
HOSTNAME_LIMIT = 256
RUNTIME_ENTRY_LIMIT = 1024 * 1024

# A server id as the validator mints them (``chute-<hex>``, ``vm-<uuid>``, ``gcp-<digits>`` and the
# like): one URL path segment of letters, digits, dots, underscores and hyphens that starts with a
# letter or digit, at most 128 characters. A guest checks a host-supplied CHUTES_SERVER_ID against it
# before the id names anything, and still quotes it as one path segment in validator request paths.
SERVER_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")

# The host launcher's tap-mode port names.
ALLOWED_REACHABILITY_PORT_NAMES = (
    "primary",
    "logging",
    "attestation",
    "storage",
    "metadata",
)
# The host launcher's CHUTES_TEE_ENDPOINTS document (json.dumps of exactly these keys).
TEE_ENDPOINT_KEYS = ("host", "attest_port", "provision_port", "ssh_port", "wg_port")
TEE_ENDPOINT_PORT_KEYS = TEE_ENDPOINT_KEYS[1:]
# The owner WireGuard overlay on wg0 (wg_service, chutes_provision, the ingress role and the agent
# use the same value; test_config_volume_helper.py pins them equal).
OWNER_OVERLAY_NETWORK = ipaddress.IPv4Network("10.66.0.0/24")
# RFC 1122 "this network" (0.0.0.0/8); ipaddress flags only 0.0.0.0 itself as unspecified.
_THIS_NETWORK = ipaddress.IPv4Network("0.0.0.0/8")

# One path component as the shell passes it (the glob ``chutes-*`` plus the two fixed names).
_ENTRY_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,254}")
_RUNTIME_VARIABLE = re.compile(r"CHUTES_[A-Z0-9_]+")
_HOSTNAME_LABEL = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?")
# The producer's CHUTES_EXTERNAL_HOST: an IP literal or a DNS name of at most 253 characters.
_DNS_NAME = re.compile(
    r"(?=.{1,253}\Z)(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)*"
    r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
)
# The producer's CHUTES_VM_DNS_SEARCH: multi-label domains.
_SEARCH_DOMAIN = re.compile(
    r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
    r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)+"
)
_PORT = re.compile(r"[1-9][0-9]{0,4}")
_STRING_TAG = "tag:yaml.org,2002:str"
# The IPv6 zone-id separator: ``ipaddress`` accepts "fe80::1%<almost any text>", and netplan refuses
# a zone id in a nameserver.
_ZONE_ID = "%"


class ConfigVolumeError(ValueError):
    """A config-volume entry outside the producer's grammar. The text never carries the value."""

    def __init__(self, entry: str, rule: str) -> None:
        super().__init__(f"{entry}: {rule}")
        self.entry = entry
        self.rule = rule


def _label(name: object) -> str:
    """An entry name fit for a log line (the host chooses file names)."""

    if isinstance(name, str) and _ENTRY_NAME.fullmatch(name):
        return name
    return "<entry>"


def read_entry(root: str | os.PathLike[str], name: str, limit: int) -> bytes:
    """Read one config-volume entry: one regular single-link file within ``limit`` bytes.

    The open never follows a symbolic link (``O_NOFOLLOW``) and never blocks on a FIFO
    (``O_NONBLOCK``); a directory, FIFO, device node, symbolic link (dangling or not), hard-linked or
    oversized entry is refused.
    """

    label = _label(name)
    if label != name:
        raise ConfigVolumeError(label, "an entry name must be one path component")
    path = os.path.join(os.fspath(root), name)
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
    try:
        descriptor = os.open(path, flags)
    except OSError:
        raise ConfigVolumeError(
            name,
            "is not openable as a regular file (absent, a symbolic link or unreadable)",
        ) from None
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode):
            raise ConfigVolumeError(name, "is not a regular file")
        if info.st_nlink != 1:
            raise ConfigVolumeError(
                name, "must be a regular file with exactly one link"
            )
        if info.st_size > limit:
            raise ConfigVolumeError(name, f"exceeds its {limit}-byte bound")
        chunks = []
        remaining = limit + 1
        while remaining > 0:
            chunk = os.read(descriptor, remaining)
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        data = b"".join(chunks)
        if len(data) > limit:
            raise ConfigVolumeError(name, f"exceeds its {limit}-byte bound")
        return data
    finally:
        os.close(descriptor)


def _ascii(data: bytes, entry: str) -> str:
    try:
        return data.decode("ascii")
    except UnicodeDecodeError:
        raise ConfigVolumeError(entry, "is not ASCII") from None


def _strip_one_newline(text: str) -> str:
    return text[:-1] if text.endswith("\n") else text


class _YamlShapeError(yaml.YAMLError):
    """A YAML construct the producer never writes."""


class _ExactLoader(yaml.SafeLoader):
    """SafeLoader that types every scalar as a string and refuses anchors, aliases, explicit tags,
    complex or duplicate mapping keys (the producer's heredoc uses none of them)."""

    def compose_node(self, parent, index):
        event = self.peek_event()
        if (
            isinstance(event, yaml.AliasEvent)
            or getattr(event, "anchor", None) is not None
        ):
            raise _YamlShapeError("YAML anchors and aliases are not accepted")
        if getattr(event, "tag", None) not in (None, "!"):
            raise _YamlShapeError("explicit YAML tags are not accepted")
        return super().compose_node(parent, index)

    def resolve(self, kind, value, implicit):
        # No implicit typing: the producer's values are all strings to this parser (``version: 2``
        # reads "2"), so no YAML 1.1 coercion (sexagesimal ints, booleans, nulls) applies.
        if kind is yaml.ScalarNode:
            return _STRING_TAG
        return super().resolve(kind, value, implicit)

    def construct_mapping(self, node, deep=False):
        if isinstance(node, yaml.MappingNode):
            seen = set()
            for key_node, _value_node in node.value:
                if not isinstance(key_node, yaml.ScalarNode):
                    raise _YamlShapeError("mapping keys must be plain scalars")
                if key_node.value in seen:
                    raise _YamlShapeError("duplicate mapping keys are not accepted")
                seen.add(key_node.value)
        return super().construct_mapping(node, deep=deep)


def _netplan_error(rule: str) -> ConfigVolumeError:
    return ConfigVolumeError(NETWORK_CONFIG_ENTRY, rule)


def _exact_mapping(
    value: object, where: str, required: Sequence[str], optional: Sequence[str] = ()
) -> dict:
    if not isinstance(value, dict):
        raise _netplan_error(f"{where} must be a mapping")
    keys = set(value)
    if not set(required) <= keys or not keys <= set(required) | set(optional):
        expected = ", ".join(required)
        if optional:
            expected += " (optional: " + ", ".join(optional) + ")"
        raise _netplan_error(f"{where} must hold exactly the keys {expected}")
    return value


def _one_item(value: object, where: str) -> str:
    if not isinstance(value, list) or len(value) != 1 or not isinstance(value[0], str):
        raise _netplan_error(f"{where} must be a list of exactly one value")
    return value[0]


def _interface_address(text: str) -> ipaddress.IPv4Interface:
    try:
        interface = ipaddress.IPv4Interface(text)
    except ValueError:
        raise _netplan_error(
            "the interface address must be an IPv4 /24 address"
        ) from None
    if "/" not in text or str(interface) != text or interface.network.prefixlen != 24:
        raise _netplan_error(
            "the interface address must be one canonical IPv4 /24 address"
        )
    if interface.ip in (
        interface.network.network_address,
        interface.network.broadcast_address,
    ):
        raise _netplan_error(
            "the interface address cannot be the network or broadcast address"
        )
    if interface.network.overlaps(OWNER_OVERLAY_NETWORK):
        raise _netplan_error(
            f"the interface network cannot overlap the owner overlay {OWNER_OVERLAY_NETWORK}"
        )
    address = interface.ip
    if (
        address in _THIS_NETWORK
        or address.is_loopback
        or address.is_link_local
        or address.is_multicast
        or address.is_reserved
    ):
        raise _netplan_error(
            "the interface address cannot be a loopback, link-local, multicast, reserved or "
            "0.0.0.0/8 address"
        )
    return interface


def _gateway(text: str, interface: ipaddress.IPv4Interface) -> ipaddress.IPv4Address:
    try:
        gateway = ipaddress.IPv4Address(text)
    except ValueError:
        raise _netplan_error(
            "the default route's gateway must be an IPv4 address"
        ) from None
    if (
        str(gateway) != text
        or gateway not in interface.network
        or gateway == interface.ip
    ):
        raise _netplan_error(
            "the default route's gateway must lie in the interface's /24 and differ from its address"
        )
    return gateway


def _load_yaml(data: bytes) -> object:
    text = _ascii(data, NETWORK_CONFIG_ENTRY)
    try:
        return yaml.load(text, Loader=_ExactLoader)
    except _YamlShapeError as exc:
        raise _netplan_error(str(exc)) from None
    except yaml.YAMLError:
        raise _netplan_error("is not one well-formed YAML document") from None


def render_netplan(data: bytes) -> bytes:
    """Validate the host's netplan document and return the guest's own canonical rendering.

    Accepts exactly the producer's shape; the output is ``yaml.safe_dump`` (sorted keys) of
    the validated values, so it is byte-deterministic and carries none of the host's bytes.
    """

    document = _load_yaml(data)
    root = _exact_mapping(document, "the document", ("network",))
    network = _exact_mapping(root["network"], "network", ("version", "ethernets"))
    if network["version"] != "2":
        raise _netplan_error("network.version must be 2")
    ethernets = _exact_mapping(
        network["ethernets"], "network.ethernets", ("any-ethernet",)
    )
    interface_block = _exact_mapping(
        ethernets["any-ethernet"],
        "the any-ethernet interface",
        ("match", "addresses", "routes", "nameservers"),
    )
    match = _exact_mapping(interface_block["match"], "match", ("name",))
    if match["name"] != "en*":
        raise _netplan_error('match must be exactly {name: "en*"}')
    interface = _interface_address(_one_item(interface_block["addresses"], "addresses"))
    routes = interface_block["routes"]
    if not isinstance(routes, list) or len(routes) != 1:
        raise _netplan_error("routes must be a list of exactly one route")
    route = _exact_mapping(routes[0], "the route", ("to", "via"))
    if route["to"] != "default":
        raise _netplan_error("the only route must be the default route")
    if not isinstance(route["via"], str):
        raise _netplan_error("the default route's gateway must be an IPv4 address")
    gateway = _gateway(route["via"], interface)
    nameservers = _exact_mapping(
        interface_block["nameservers"], "nameservers", ("addresses",), ("search",)
    )
    nameserver_text = _one_item(nameservers["addresses"], "nameservers.addresses")
    if _ZONE_ID in nameserver_text:
        raise _netplan_error(
            "the nameserver must be one IP address literal without an IPv6 zone id"
        )
    try:
        nameserver = ipaddress.ip_address(nameserver_text)
    except ValueError:
        raise _netplan_error("the nameserver must be one IP address literal") from None
    resolver: dict = {"addresses": [str(nameserver)]}
    if "search" in nameservers:
        search = nameservers["search"]
        if (
            not isinstance(search, list)
            or not search
            or not all(
                isinstance(item, str) and _SEARCH_DOMAIN.fullmatch(item)
                for item in search
            )
        ):
            raise _netplan_error("nameservers.search must list multi-label DNS domains")
        resolver["search"] = list(search)
    canonical = {
        "network": {
            "version": 2,
            "ethernets": {
                "any-ethernet": {
                    "match": {"name": "en*"},
                    "addresses": [str(interface)],
                    "routes": [{"to": "default", "via": str(gateway)}],
                    "nameservers": resolver,
                }
            },
        }
    }
    return yaml.safe_dump(canonical, sort_keys=True, default_flow_style=False).encode(
        "ascii"
    )


def validate_hostname(data: bytes) -> str:
    """The host's ``hostname`` entry as one RFC 1123 label (1-63 letters, digits, inner hyphens)."""

    text = _strip_one_newline(_ascii(data, HOSTNAME_ENTRY))
    if not _HOSTNAME_LABEL.fullmatch(text):
        raise ConfigVolumeError(
            HOSTNAME_ENTRY,
            "must be one RFC 1123 label (1-63 letters, digits or inner hyphens)",
        )
    return text


def _scalar(data: bytes, entry: str) -> str:
    """One runtime value, written as ``VAR=value``: every line must parse back to exactly its value.

    systemd's ``EnvironmentFile=`` parser (systemd.exec(5)) treats a backslash as an escape and a
    leading quote as the start of a span that may cover later lines, while the script reads the file
    line by line; a value with neither reads identically both ways.
    """

    text = _strip_one_newline(_ascii(data, entry))
    if not text:
        raise ConfigVolumeError(entry, "is empty")
    if any(not 0x20 <= ord(character) <= 0x7E for character in text):
        raise ConfigVolumeError(entry, "must be printable ASCII on one line")
    if text[0] == " " or text[-1] == " ":
        raise ConfigVolumeError(entry, "carries surrounding whitespace")
    if "\\" in text:
        raise ConfigVolumeError(
            entry, "carries a backslash (an escape to systemd's EnvironmentFile parser)"
        )
    if text[0] in "'\"":
        raise ConfigVolumeError(
            entry,
            "starts with a quote (a quoted span to systemd's EnvironmentFile parser)",
        )
    return text


def _is_host(value: object) -> bool:
    if (
        not isinstance(value, str)
        or not value
        or len(value) > 253
        or value != value.strip()
        or _ZONE_ID in value
    ):
        return False
    try:
        ipaddress.ip_address(value)
        return True
    except ValueError:
        return _DNS_NAME.fullmatch(value) is not None


def _check_external_host(value: str, entry: str) -> None:
    if not _is_host(value):
        raise ConfigVolumeError(
            entry,
            "must be one IP literal (no IPv6 zone id) or one DNS name of at most 253 characters",
        )


def _check_external_ports(value: str, entry: str) -> None:
    names = set()
    for pair in value.split(","):
        name, separator, port = pair.partition("=")
        if (
            not separator
            or name not in ALLOWED_REACHABILITY_PORT_NAMES
            or name in names
            or not _PORT.fullmatch(port)
            or int(port) > 65535
        ):
            raise ConfigVolumeError(
                entry,
                "must be comma-separated name=port pairs with unique names from "
                + ", ".join(ALLOWED_REACHABILITY_PORT_NAMES)
                + " and ports 1..65535",
            )
        names.add(name)


class _DuplicateKey(ValueError):
    pass


def _unique_object(pairs: Iterable[tuple[str, object]]) -> dict:
    document: dict = {}
    for key, value in pairs:
        if key in document:
            raise _DuplicateKey(key)
        document[key] = value
    return document


def _refuse_constant(_constant: str) -> object:
    raise ValueError("non-finite JSON constant")


def _check_tee_endpoints(value: str, entry: str) -> None:
    rule = (
        "must be one JSON object with exactly host (one IP literal without an IPv6 zone id or one "
        "DNS name) and the integer "
        "ports attest_port, provision_port, ssh_port, wg_port in 1..65535"
    )
    try:
        document = json.loads(
            value, object_pairs_hook=_unique_object, parse_constant=_refuse_constant
        )
    except ValueError:
        raise ConfigVolumeError(entry, rule) from None
    if type(document) is not dict or set(document) != set(TEE_ENDPOINT_KEYS):
        raise ConfigVolumeError(entry, rule)
    if not _is_host(document["host"]):
        raise ConfigVolumeError(entry, rule)
    for key in TEE_ENDPOINT_PORT_KEYS:
        port = document[key]
        if type(port) is not int or not 1 <= port <= 65535:
            raise ConfigVolumeError(entry, rule)


_VALUE_GRAMMARS = {
    "CHUTES_EXTERNAL_HOST": _check_external_host,
    "CHUTES_EXTERNAL_PORTS": _check_external_ports,
    "CHUTES_TEE_ENDPOINTS": _check_tee_endpoints,
}


def _normalised_variable(name: str) -> str:
    """The shell's ``tr 'a-z-' 'A-Z_'`` of an entry name."""

    return "".join(
        "_" if c == "-" else (c.upper() if "a" <= c <= "z" else c) for c in name
    )


def runtime_env(
    root: str | os.PathLike[str], entries: Sequence[tuple[str, str]]
) -> str:
    """The agent runtime environment (``VAR=value`` lines) for the allow-listed entries.

    ``entries`` are the ``(file name, VAR)`` pairs the shell's allow-list kept, in its order. Every
    entry is read with ``read_entry`` (1 MiB) and must be one canonical printable value that
    systemd's ``EnvironmentFile=`` parser reads back unchanged (``_scalar``); the reachability keys
    must also match the producer's grammars. Two entries naming one variable are refused.
    """

    variables = set()
    for name, variable in entries:
        label = _label(name)
        if label != name or not _RUNTIME_VARIABLE.fullmatch(variable or ""):
            raise ConfigVolumeError(label, "is not a config-volume runtime entry")
        if _normalised_variable(name) != variable:
            raise ConfigVolumeError(
                label, "does not normalise to the variable it was passed for"
            )
        if variable in variables:
            raise ConfigVolumeError(label, f"names {variable} a second time")
        variables.add(variable)
    lines = []
    for name, variable in entries:
        value = _scalar(read_entry(root, name, RUNTIME_ENTRY_LIMIT), name)
        check = _VALUE_GRAMMARS.get(variable)
        if check is not None:
            check(value, name)
        lines.append(f"{variable}={value}\n")
    return "".join(lines)


def _write_private(path: str, data: bytes) -> None:
    """Replace ``path`` atomically with a 0600 file holding ``data``."""

    directory = os.path.dirname(os.path.abspath(path))
    descriptor, temporary = tempfile.mkstemp(dir=directory, prefix=".config-volume-")
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temporary)
        raise


def _entry_pair(argument: str) -> tuple[str, str]:
    name, separator, variable = argument.partition("=")
    if not separator:
        raise ConfigVolumeError(_label(name), "is not a name=VARIABLE pair")
    return name, variable


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m chutes_guest_common.config_volume",
        description="Parse the host-authored config volume (exit 2 on refusal).",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    netplan = commands.add_parser(
        "netplan", help="render the guest's own netplan document"
    )
    netplan.add_argument("root")
    netplan.add_argument("output")
    hostname = commands.add_parser(
        "hostname", help="print the validated hostname label"
    )
    hostname.add_argument("root")
    runtime = commands.add_parser(
        "runtime-env", help="write the agent runtime environment"
    )
    runtime.add_argument("root")
    runtime.add_argument("output")
    runtime.add_argument("entries", nargs="*", metavar="NAME=VARIABLE")
    arguments = parser.parse_args(argv)
    try:
        if arguments.command == "netplan":
            rendered = render_netplan(
                read_entry(arguments.root, NETWORK_CONFIG_ENTRY, NETWORK_CONFIG_LIMIT)
            )
            _write_private(arguments.output, rendered)
        elif arguments.command == "hostname":
            label = validate_hostname(
                read_entry(arguments.root, HOSTNAME_ENTRY, HOSTNAME_LIMIT)
            )
            sys.stdout.write(label + "\n")
        else:
            pairs = [_entry_pair(item) for item in arguments.entries]
            _write_private(
                arguments.output, runtime_env(arguments.root, pairs).encode("ascii")
            )
    except ConfigVolumeError as exc:
        print(f"config-volume: refused {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
