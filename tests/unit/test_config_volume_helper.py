"""The measured config-volume parser (chutes_guest_common.config_volume).

The host's netplan document, bounded non-following entry reads, the reachability grammars and the
hostname label at unit level: the shapes the host launcher writes are accepted and re-rendered
byte-deterministically, every other shape is refused without echoing the value.
"""

import json
import os
import subprocess
import sys
import uuid
from pathlib import Path

import pytest
import yaml
from chutes_guest_common import config_volume as cv

_TREE = Path(__file__).resolve().parents[2]

_TAP = ("192.168.100.16", "192.168.100.1", "8.8.8.8")
_USER_NAT = ("10.0.2.15", "10.0.2.2", "10.0.2.3")
_SEARCH = ("example.internal", "td.example.org")
# Five 63-character labels: a 319-character domain. Neither the producer nor the host launcher bounds
# the total, so the renderer does not either.
_LONG_DOMAIN = ".".join(["a" * 63] * 5)


def producer_document(ip, gateway, dns, search=()):
    """The exact network-config.yaml text the host launcher writes."""

    lines = [
        "network:",
        "  version: 2",
        "  ethernets:",
        "    any-ethernet:",
        "      match:",
        '        name: "en*"',
        "      addresses:",
        f"        - {ip}/24",
        "      routes:",
        "        - to: default",
        f"          via: {gateway}",
        "      nameservers:",
        "        addresses:",
        f"          - {dns}",
    ]
    if search:
        lines.append("        search:")
        lines.extend(f"          - {domain}" for domain in search)
    return ("\n".join(lines) + "\n").encode("ascii")


def _expected(ip, gateway, dns, search=()):
    resolver = {"addresses": [dns]}
    if search:
        resolver["search"] = list(search)
    return {
        "network": {
            "version": 2,
            "ethernets": {
                "any-ethernet": {
                    "match": {"name": "en*"},
                    "addresses": [f"{ip}/24"],
                    "routes": [{"to": "default", "via": gateway}],
                    "nameservers": resolver,
                }
            },
        }
    }


@pytest.mark.parametrize("addressing", [_TAP, _USER_NAT], ids=["tap", "user-nat"])
@pytest.mark.parametrize("search", [(), _SEARCH], ids=["no-search", "search"])
def test_honest_producer_documents_render_byte_deterministically(addressing, search):
    document = producer_document(*addressing, search)
    rendered = cv.render_netplan(document)
    assert rendered == cv.render_netplan(document)
    assert yaml.safe_load(rendered) == _expected(*addressing, search)
    # The output is the guest's own canonical rendering, never the host's bytes.
    assert rendered != document
    assert rendered == yaml.safe_dump(
        _expected(*addressing, search), sort_keys=True, default_flow_style=False
    ).encode("ascii")
    # Key order and quoting of the input do not change the output.
    reordered = yaml.safe_dump(
        yaml.safe_load(document), sort_keys=False, default_flow_style=True
    ).encode("ascii")
    assert cv.render_netplan(reordered) == rendered


@pytest.mark.parametrize(
    "dns",
    ["0.0.0.0", "2001:db8::53", "1:2:3:4:5:6:7:8", "fe80::1"],
    ids=["unspecified", "ipv6", "ipv6-sexagesimal-lookalike", "link-local"],
)
def test_every_nameserver_literal_the_host_launcher_admits_renders(dns):
    rendered = yaml.safe_load(cv.render_netplan(producer_document(*_TAP[:2], dns)))
    nameservers = rendered["network"]["ethernets"]["any-ethernet"]["nameservers"]
    assert nameservers == {"addresses": [dns]}


def test_long_multi_label_search_domains_render():
    assert len(_LONG_DOMAIN) > 253
    rendered = yaml.safe_load(
        cv.render_netplan(producer_document(*_TAP, (_LONG_DOMAIN, "b.c")))
    )
    search = rendered["network"]["ethernets"]["any-ethernet"]["nameservers"]["search"]
    assert search == [_LONG_DOMAIN, "b.c"]


def _honest_tree():
    return yaml.safe_load(producer_document(*_TAP, _SEARCH))


def _mutated(mutate):
    tree = _honest_tree()
    mutate(tree)
    return yaml.safe_dump(tree, sort_keys=False).encode("ascii")


def _interface(tree):
    return tree["network"]["ethernets"]["any-ethernet"]


_HOSTILE_MUTATIONS = {
    "bridges": lambda t: t["network"].update(bridges={"br0": {"interfaces": []}}),
    "bonds": lambda t: t["network"].update(bonds={"bond0": {"interfaces": []}}),
    "vlans": lambda t: t["network"].update(
        vlans={"podman9": {"id": 9, "link": "any-ethernet"}}
    ),
    "tunnels": lambda t: t["network"].update(
        tunnels={"wg0": {"mode": "wireguard", "key": "x", "peers": [{"keys": {}}]}}
    ),
    "wifis": lambda t: t["network"].update(wifis={"wl0": {}}),
    "vrfs": lambda t: t["network"].update(vrfs={"vrf0": {"table": 10}}),
    "modems": lambda t: t["network"].update(modems={"m0": {}}),
    "set-name": lambda t: _interface(t).update({"set-name": "wg0"}),
    "match-podman": lambda t: _interface(t).update(match={"name": "podman*"}),
    "match-macaddress": lambda t: _interface(t).update(
        match={"macaddress": "52:54:00:12:34:56"}
    ),
    "match-extra-key": lambda t: _interface(t)["match"].update(driver="virtio_net"),
    "second-ethernet": lambda t: t["network"]["ethernets"].update(
        x={
            "match": {"macaddress": "52:54:00:12:34:56"},
            "set-name": "wg0",
            "addresses": ["10.66.0.2/24"],
        }
    ),
    "renamed-ethernet": lambda t: t["network"].update(
        ethernets={"eth9": t["network"]["ethernets"]["any-ethernet"]}
    ),
    "two-addresses": lambda t: _interface(t)["addresses"].append("192.168.100.17/24"),
    "no-address": lambda t: _interface(t).update(addresses=[]),
    "slash-16": lambda t: _interface(t).update(addresses=["192.168.100.16/16"]),
    "slash-32": lambda t: _interface(t).update(addresses=["192.168.100.16/32"]),
    "no-prefix": lambda t: _interface(t).update(addresses=["192.168.100.16"]),
    "netmask-form": lambda t: _interface(t).update(
        addresses=["192.168.100.16/255.255.255.0"]
    ),
    "network-address": lambda t: _interface(t).update(addresses=["192.168.100.0/24"]),
    "broadcast-address": lambda t: _interface(t).update(
        addresses=["192.168.100.255/24"]
    ),
    "ipv6-address": lambda t: _interface(t).update(addresses=["2001:db8::16/64"]),
    "gateway-outside": lambda t: _interface(t)["routes"][0].update(via="10.0.0.1"),
    "gateway-is-address": lambda t: _interface(t)["routes"][0].update(
        via="192.168.100.16"
    ),
    "two-routes": lambda t: _interface(t)["routes"].append(
        {"to": "10.66.0.0/24", "via": "192.168.100.1"}
    ),
    "overlay-route": lambda t: _interface(t).update(
        routes=[{"to": "10.66.0.0/24", "via": "192.168.100.1"}]
    ),
    "route-extra-key": lambda t: _interface(t)["routes"][0].update(metric=5),
    "dhcp4": lambda t: _interface(t).update(dhcp4=True),
    "renderer": lambda t: t["network"].update(renderer="NetworkManager"),
    "version-1": lambda t: t["network"].update(version=1),
    "unknown-top-key": lambda t: t.update(extra={}),
    "unknown-network-key": lambda t: t["network"].update(extra={}),
    "unknown-interface-key": lambda t: _interface(t).update(mtu=9000),
    "unknown-nameserver-key": lambda t: _interface(t)["nameservers"].update(
        options=["x"]
    ),
    "nameserver-hostname": lambda t: _interface(t)["nameservers"].update(
        addresses=["resolver.example"]
    ),
    "two-nameservers": lambda t: _interface(t)["nameservers"].update(
        addresses=["8.8.8.8", "1.1.1.1"]
    ),
    # A zone-id nameserver (the real netplan writer refuses it as well).
    "nameserver-zone-id": lambda t: _interface(t)["nameservers"].update(
        addresses=["fe80::1%ens3"]
    ),
    "nameserver-zone-id-with-a-space": lambda t: _interface(t)["nameservers"].update(
        addresses=["fe80::1%a 8.8.4.4"]
    ),
    "no-nameserver": lambda t: _interface(t)["nameservers"].update(addresses=[]),
    "missing-nameservers": lambda t: _interface(t).pop("nameservers"),
    "single-label-search": lambda t: _interface(t)["nameservers"].update(
        search=["validator-host"]
    ),
    "underscore-search": lambda t: _interface(t)["nameservers"].update(
        search=["bad_domain.internal"]
    ),
    "empty-search": lambda t: _interface(t)["nameservers"].update(search=[]),
    "null-search": lambda t: _interface(t)["nameservers"].update(search=None),
    # The NIC numbered inside the owner overlay (its connected /24 competes
    # with wg0's) and the special-purpose ranges no L0 bridge uses.
    "overlay-nic-address": lambda t: _interface(t).update(
        addresses=["10.66.0.2/24"], routes=[{"to": "default", "via": "10.66.0.254"}]
    ),
    "overlay-server-address": lambda t: _interface(t).update(
        addresses=["10.66.0.1/24"], routes=[{"to": "default", "via": "10.66.0.7"}]
    ),
    "loopback-address": lambda t: _interface(t).update(
        addresses=["127.0.0.5/24"], routes=[{"to": "default", "via": "127.0.0.1"}]
    ),
    "link-local-address": lambda t: _interface(t).update(
        addresses=["169.254.169.5/24"],
        routes=[{"to": "default", "via": "169.254.169.1"}],
    ),
    "multicast-address": lambda t: _interface(t).update(
        addresses=["224.0.0.5/24"], routes=[{"to": "default", "via": "224.0.0.1"}]
    ),
    "this-network-address": lambda t: _interface(t).update(
        addresses=["0.0.0.5/24"], routes=[{"to": "default", "via": "0.0.0.1"}]
    ),
    "reserved-address": lambda t: _interface(t).update(
        addresses=["240.0.0.5/24"], routes=[{"to": "default", "via": "240.0.0.1"}]
    ),
    "limited-broadcast-network": lambda t: _interface(t).update(
        addresses=["255.255.255.5/24"],
        routes=[{"to": "default", "via": "255.255.255.1"}],
    ),
}

_SPECIAL_RANGE_RULES = {
    "overlay-nic-address": "owner overlay 10.66.0.0/24",
    "overlay-server-address": "owner overlay 10.66.0.0/24",
    "loopback-address": "loopback, link-local, multicast, reserved",
    "link-local-address": "loopback, link-local, multicast, reserved",
    "multicast-address": "loopback, link-local, multicast, reserved",
    "this-network-address": "0.0.0.0/8",
    "reserved-address": "loopback, link-local, multicast, reserved",
    "limited-broadcast-network": "loopback, link-local, multicast, reserved",
}


@pytest.mark.parametrize(
    "mutation", sorted(_SPECIAL_RANGE_RULES), ids=sorted(_SPECIAL_RANGE_RULES)
)
def test_the_nic_is_never_numbered_inside_the_overlay_or_a_special_range(mutation):
    with pytest.raises(cv.ConfigVolumeError, match=_SPECIAL_RANGE_RULES[mutation]):
        cv.render_netplan(_mutated(_HOSTILE_MUTATIONS[mutation]))


@pytest.mark.parametrize(
    "address,gateway",
    [
        ("10.66.1.16/24", "10.66.1.1"),
        ("10.65.255.16/24", "10.65.255.1"),
        ("172.16.5.16/24", "172.16.5.1"),
        ("100.64.0.16/24", "100.64.0.1"),
        ("203.0.113.16/24", "203.0.113.1"),
    ],
    ids=["above-overlay", "below-overlay", "rfc1918-172", "shared-cgnat", "public"],
)
def test_bridges_outside_the_overlay_and_the_special_ranges_render(address, gateway):
    ip = address.split("/")[0]
    rendered = yaml.safe_load(
        cv.render_netplan(producer_document(ip, gateway, "8.8.8.8"))
    )
    interface = rendered["network"]["ethernets"]["any-ethernet"]
    assert interface["addresses"] == [address]
    assert interface["routes"] == [{"to": "default", "via": gateway}]


def test_the_overlay_constant_equals_every_measured_overlay_source():
    """The renderer's OWNER_OVERLAY_NETWORK is the overlay wg0 is brought up with: wg_service's
    WG_OVERLAY_SERVER_IP/WG_OVERLAY_CIDR_BITS defaults, chutes_provision's WG_OVERLAY_CIDR, the
    agent's CHUTES_INGRESS_OVERLAY_IP and the ingress role's chutes_ingress_overlay_cidr.
    """
    import ipaddress

    from chutes_agent.config import AgentConfig
    from chutes_provision.config import ProvisionConfig

    wg_service = (_TREE / "src/chutes-guest-common/chutes_guest_common/wg_service.py").read_text()
    assert "os.environ.get('WG_OVERLAY_SERVER_IP', '10.66.0.1')" in wg_service
    assert "os.environ.get('WG_OVERLAY_CIDR_BITS', '24')" in wg_service
    server = ipaddress.ip_interface("10.66.0.1/24")
    assert server.network == cv.OWNER_OVERLAY_NETWORK
    provision = ProvisionConfig.model_fields
    assert (
        ipaddress.ip_network(provision["wg_overlay_cidr"].default)
        == cv.OWNER_OVERLAY_NETWORK
    )
    assert ipaddress.ip_address(provision["wg_overlay_server_ip"].default) == server.ip
    agent_ip = AgentConfig.model_fields["ingress_overlay_ip"].default
    assert ipaddress.ip_address(agent_ip) == server.ip
    defaults = yaml.safe_load(
        (
            _TREE / "ansible/guest/roles/chutes-ingress-policy/defaults/main.yml"
        ).read_text()
    )
    assert (
        ipaddress.ip_network(defaults["chutes_ingress_overlay_cidr"])
        == cv.OWNER_OVERLAY_NETWORK
    )


@pytest.mark.parametrize(
    "mutation", sorted(_HOSTILE_MUTATIONS), ids=sorted(_HOSTILE_MUTATIONS)
)
def test_every_other_netplan_shape_is_refused(mutation):
    with pytest.raises(cv.ConfigVolumeError) as refused:
        cv.render_netplan(_mutated(_HOSTILE_MUTATIONS[mutation]))
    assert refused.value.entry == "network-config.yaml"


_RAW_HOSTILE = {
    "duplicate-key": (
        b"network:\n  version: 2\n  version: 2\n  ethernets: {}\n",
        "duplicate mapping keys",
    ),
    "duplicate-interface": (
        producer_document(*_TAP).replace(
            b"    any-ethernet:\n", b"    any-ethernet: {}\n    any-ethernet:\n", 1
        ),
        "duplicate mapping keys",
    ),
    "alias-bomb": (
        b'a: &a ["x","x","x","x","x","x","x","x","x"]\n'
        b"b: &b [*a,*a,*a,*a,*a,*a,*a,*a,*a]\n"
        b"c: &c [*b,*b,*b,*b,*b,*b,*b,*b,*b]\n"
        b"network: [*c,*c,*c,*c,*c,*c,*c,*c,*c]\n",
        "anchors and aliases",
    ),
    "anchor-only": (
        producer_document(*_TAP).replace(b"  version: 2", b"  version: &v 2"),
        "anchors and aliases",
    ),
    "merge-key": (
        b"network:\n  <<: {version: 2}\n  ethernets: {}\n",
        "exactly the keys",
    ),
    "explicit-tag": (
        producer_document(*_TAP).replace(b"  version: 2", b"  version: !!int 2"),
        "explicit YAML tags",
    ),
    "python-tag": (b"!!python/object/apply:os.system ['id']\n", "explicit YAML tags"),
    "complex-key": (b"? [network]\n: x\n", "plain scalars"),
    "non-mapping": (b"- network\n", "must be a mapping"),
    "empty": (b"", "must be a mapping"),
    "two-documents": (
        producer_document(*_TAP) + b"---\n" + producer_document(*_TAP),
        "well-formed",
    ),
    "not-yaml": (b"network: [\n", "well-formed"),
    "non-ascii": (producer_document(*_TAP).replace(b"en*", b"en\xc3\xa9"), "ASCII"),
}


@pytest.mark.parametrize("case", sorted(_RAW_HOSTILE), ids=sorted(_RAW_HOSTILE))
def test_yaml_constructs_the_producer_never_writes_are_refused(case):
    document, rule = _RAW_HOSTILE[case]
    with pytest.raises(cv.ConfigVolumeError, match=rule):
        cv.render_netplan(document)


# --- read_entry: bounded, non-following reads -------------------------------------------------


def test_read_entry_reads_a_regular_single_link_file(tmp_path):
    (tmp_path / "chutes-server-id").write_bytes(b"server-1")
    assert cv.read_entry(tmp_path, "chutes-server-id", 64) == b"server-1"
    (tmp_path / "exact").write_bytes(b"x" * 64)
    assert cv.read_entry(tmp_path, "exact", 64) == b"x" * 64


def _symlink(tmp_path):
    target = tmp_path / "guest-file"
    target.write_bytes(b"guest secret")
    (tmp_path / "entry").symlink_to(target)


def _dangling(tmp_path):
    (tmp_path / "entry").symlink_to(tmp_path / "absent")


def _hard_link(tmp_path):
    (tmp_path / "entry").write_bytes(b"value")
    os.link(tmp_path / "entry", tmp_path / "chutes-other")


def _fifo(tmp_path):
    os.mkfifo(tmp_path / "entry")


def _directory(tmp_path):
    (tmp_path / "entry").mkdir()


def _oversized(tmp_path):
    (tmp_path / "entry").write_bytes(b"x" * 65)


_UNSAFE_ENTRIES = {
    "symlink": (_symlink, "symbolic link"),
    "dangling-symlink": (_dangling, "symbolic link"),
    "hard-link": (_hard_link, "exactly one link"),
    "fifo": (_fifo, "not a regular file"),
    "directory": (_directory, "not a regular file"),
    "oversized": (_oversized, "64-byte bound"),
    "absent": (lambda _tmp_path: None, "absent"),
}


@pytest.mark.parametrize("case", sorted(_UNSAFE_ENTRIES), ids=sorted(_UNSAFE_ENTRIES))
def test_read_entry_refuses_unsafe_entries_without_following_or_blocking(
    tmp_path, case
):
    make, rule = _UNSAFE_ENTRIES[case]
    make(tmp_path)
    with pytest.raises(cv.ConfigVolumeError, match=rule) as refused:
        cv.read_entry(tmp_path, "entry", 64)
    assert "guest secret" not in str(refused.value)


@pytest.mark.parametrize("name", ["../etc/passwd", "a/b", "", ".", "..", "-x", "x\n"])
def test_read_entry_takes_one_path_component(tmp_path, name):
    with pytest.raises(cv.ConfigVolumeError, match="one path component"):
        cv.read_entry(tmp_path, name, 64)


# --- hostname -----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "hostname",
    [
        "chute-"
        + "0123456789abcdef" * 2,  # an incarnation name (uuid4().hex), 38 characters
        "chute-stor01234567",  # storage guest, 18 characters
        "chute-gpu"
        + "0123456789abcdef" * 2,  # a GPU guest, 41 characters
        "chute-"
        + str(uuid.UUID(int=0x123456789ABCDEF)),  # metadata guest, 42 characters
        "a",
        "a" * 63,
    ],
)
@pytest.mark.parametrize("newline", [b"", b"\n"], ids=["bare", "trailing-lf"])
def test_honest_hostnames_are_one_rfc1123_label(hostname, newline):
    assert cv.validate_hostname(hostname.encode("ascii") + newline) == hostname


def test_the_metadata_hostname_form_is_forty_two_characters():
    assert len("chute-" + str(uuid.uuid4())) == 42


@pytest.mark.parametrize(
    "value",
    [
        b"a/;e id;#",
        b"a.b",
        b"a" * 64,
        b"",
        b"\n",
        b"x\r",
        b"x\r\n",
        b"a\nb\n",
        b"x\n\n",
        b"-lead",
        b"trail-",
        b"under_score",
        b"sp ace",
        b"caf\xc3\xa9",
        b"x\x00",
    ],
)
def test_every_other_hostname_is_refused(value):
    with pytest.raises(cv.ConfigVolumeError) as refused:
        cv.validate_hostname(value)
    assert refused.value.entry == "hostname"


# --- runtime.env values -------------------------------------------------------------------------

_ENDPOINTS = {
    "host": "203.0.113.7",
    "attest_port": 31003,
    "provision_port": 31004,
    "ssh_port": 2202,
    "wg_port": 31006,
}


def _runtime(tmp_path, values):
    """values: {file name: bytes}; the variable is the shell's normalisation of the name."""

    entries = []
    for name, value in values.items():
        (tmp_path / name).write_bytes(value)
        entries.append((name, name.upper().replace("-", "_")))
    return cv.runtime_env(tmp_path, entries)


_HONEST_VALUES = {
    "chutes-server-id": [b"9f0c6b3c-2f4c-4b8e-9d55-0a6f3c1e7b21"],
    "chutes-external-host": [
        b"203.0.113.7",
        b"2001:db8::7",
        b"l0-host.example.net",
        b"l0host",
    ],
    "chutes-external-ports": [
        b"primary=31000,logging=31001,attestation=31002",
        b"primary=31000,logging=31001,attestation=31002,storage=31007",
        b"primary=31000,logging=31001,attestation=31002,metadata=31007",
        b"primary=65535",
    ],
    "chutes-tee-endpoints": [
        json.dumps(_ENDPOINTS).encode("ascii"),
        json.dumps({**_ENDPOINTS, "host": "l0-host.example.net"}).encode("ascii"),
        json.dumps({**_ENDPOINTS, "host": "2001:db8::7"}).encode("ascii"),
    ],
    "chutes-gpu-signed-claims-envelope-b64": [b"eyJhIjoxfQ==" * 4096],
}


@pytest.mark.parametrize(
    "name,value",
    [(name, value) for name, values in _HONEST_VALUES.items() for value in values],
)
@pytest.mark.parametrize("newline", [b"", b"\n"], ids=["printf", "echo"])
def test_honest_host_launcher_values_are_forwarded(tmp_path, name, value, newline):
    variable = name.upper().replace("-", "_")
    rendered = _runtime(tmp_path, {name: value + newline})
    assert rendered == f"{variable}={value.decode('ascii')}\n"


_HOSTILE_VALUES = {
    "chutes-external-host": [
        b"evil;id",
        b"a b",
        b"a" * 254,
        b"-lead",
        b"",
        b"a..b",
        b"host_name.example",
        b"http://h.example",
        # ipaddress accepts any IPv6 scope without "%" or "/", so a zone id could
        # carry near-arbitrary printable text past the "one IP literal" rule.
        b"::1%evil;id",
        b"fe80::1%a b",
        b"fe80::1%$(id)",
        b"::1%`id`",
        b"1::%'q'",
        b'fe80::1%"x"',
        b"fe80::1%eth0",
    ],
    "chutes-external-ports": [
        b"primary=0",
        b"primary=65536",
        b"ssh=22",
        b"primary=1,primary=2",
        b"primary=01",
        b"primary=1;x",
        b"primary=1,",
        b"primary",
        b"=1",
        b"primary=1 ,logging=2",
    ],
    "chutes-tee-endpoints": [
        b"not json",
        b"[]",
        json.dumps({k: v for k, v in _ENDPOINTS.items() if k != "wg_port"}).encode(),
        json.dumps({**_ENDPOINTS, "health_port": 1}).encode(),
        json.dumps({**_ENDPOINTS, "attest_port": True}).encode(),
        json.dumps({**_ENDPOINTS, "attest_port": "1"}).encode(),
        json.dumps({**_ENDPOINTS, "attest_port": 1.0}).encode(),
        json.dumps({**_ENDPOINTS, "attest_port": 0}).encode(),
        json.dumps({**_ENDPOINTS, "ssh_port": 65536}).encode(),
        json.dumps({**_ENDPOINTS, "host": "evil;id"}).encode(),
        json.dumps({**_ENDPOINTS, "host": 7}).encode(),
        json.dumps({**_ENDPOINTS, "host": "fe80::1%`id`;x"}).encode(),
        json.dumps({**_ENDPOINTS, "host": "fe80::1%eth0"}).encode(),
        b'{"host": "a.example", "host": "b.example", "attest_port": 1, '
        b'"provision_port": 1, "ssh_port": 1, "wg_port": 1}',
        b'{"host": "a.example", "attest_port": NaN, "provision_port": 1, '
        b'"ssh_port": 1, "wg_port": 1}',
        b'{"host": "a.example", "attest_port": Infinity, "provision_port": 1, '
        b'"ssh_port": 1, "wg_port": 1}',
    ],
    "chutes-server-id": [
        b"a\nb",
        b"a\n\n",
        b"a\r",
        b"a\r\n",
        b"a\x00b",
        b"caf\xc3\xa9",
        b"\x80",
        b" padded",
        b"padded ",
        b"tab\there",
        b"",
        b"\n",
    ],
}


@pytest.mark.parametrize(
    "name,value",
    [(name, value) for name, values in _HOSTILE_VALUES.items() for value in values],
)
def test_every_other_runtime_value_is_refused(tmp_path, name, value):
    with pytest.raises(cv.ConfigVolumeError) as refused:
        _runtime(tmp_path, {name: value})
    assert refused.value.entry == name


def test_two_entries_normalising_to_one_variable_are_refused(tmp_path):
    (tmp_path / "chutes-server-id").write_bytes(b"server-a")
    (tmp_path / "CHUTES-SERVER-ID").write_bytes(b"server-b")
    with pytest.raises(cv.ConfigVolumeError, match="a second time"):
        cv.runtime_env(
            tmp_path,
            [
                ("CHUTES-SERVER-ID", "CHUTES_SERVER_ID"),
                ("chutes-server-id", "CHUTES_SERVER_ID"),
            ],
        )


@pytest.mark.parametrize(
    "pair",
    [
        ("chutes-server-id", "CHUTES_API_CA"),
        ("chutes-server-id", "chutes_server_id"),
        ("../chutes-server-id", "CHUTES_SERVER_ID"),
        ("chutes-server-id", ""),
    ],
)
def test_runtime_entries_must_be_the_shells_normalised_pairs(tmp_path, pair):
    (tmp_path / "chutes-server-id").write_bytes(b"server-a")
    with pytest.raises(cv.ConfigVolumeError):
        cv.runtime_env(tmp_path, [pair])


def test_runtime_entries_use_the_bounded_reader(tmp_path):
    target = tmp_path / "guest-file"
    target.write_bytes(b"guest secret")
    (tmp_path / "chutes-external-host").symlink_to(target)
    with pytest.raises(cv.ConfigVolumeError, match="symbolic link"):
        cv.runtime_env(tmp_path, [("chutes-external-host", "CHUTES_EXTERNAL_HOST")])
    (tmp_path / "chutes-server-id").write_bytes(b"x" * (cv.RUNTIME_ENTRY_LIMIT + 1))
    with pytest.raises(cv.ConfigVolumeError, match="bound"):
        cv.runtime_env(tmp_path, [("chutes-server-id", "CHUTES_SERVER_ID")])


def test_reachability_port_names_are_the_host_launchers():
    assert cv.ALLOWED_REACHABILITY_PORT_NAMES == (
        "primary",
        "logging",
        "attestation",
        "storage",
        "metadata",
    )
    assert cv.TEE_ENDPOINT_KEYS == tuple(_ENDPOINTS)


# --- CLI ------------------------------------------------------------------------------------------


def test_cli_netplan_writes_the_canonical_rendering_0600(tmp_path):
    root = tmp_path / "volume"
    root.mkdir()
    (root / "network-config.yaml").write_bytes(producer_document(*_TAP, _SEARCH))
    output = tmp_path / "netplan" / "60-chutes-config.yaml"
    output.parent.mkdir()
    assert cv.main(["netplan", str(root), str(output)]) == 0
    assert output.read_bytes() == cv.render_netplan(producer_document(*_TAP, _SEARCH))
    assert (output.stat().st_mode & 0o777) == 0o600
    assert sorted(os.listdir(output.parent)) == ["60-chutes-config.yaml"]


def test_cli_hostname_prints_the_label(tmp_path, capsys):
    (tmp_path / "hostname").write_bytes(b"chute-abc\n")
    assert cv.main(["hostname", str(tmp_path)]) == 0
    assert capsys.readouterr().out == "chute-abc\n"


def test_cli_runtime_env_writes_the_lines_0600(tmp_path):
    root = tmp_path / "volume"
    root.mkdir()
    (root / "chutes-server-id").write_bytes(b"server-1")
    (root / "chutes-external-ports").write_bytes(b"primary=31000")
    output = tmp_path / "runtime.env"
    output.write_bytes(b"")
    assert (
        cv.main(
            [
                "runtime-env",
                str(root),
                str(output),
                "chutes-server-id=CHUTES_SERVER_ID",
                "chutes-external-ports=CHUTES_EXTERNAL_PORTS",
            ]
        )
        == 0
    )
    assert output.read_text() == (
        "CHUTES_SERVER_ID=server-1\nCHUTES_EXTERNAL_PORTS=primary=31000\n"
    )
    assert (output.stat().st_mode & 0o777) == 0o600


@pytest.mark.parametrize(
    "command,files,secret",
    [
        (["hostname"], {"hostname": b"evil;id-SECRET"}, "evil;id-SECRET"),
        (
            ["runtime-env", "OUT", "chutes-external-host=CHUTES_EXTERNAL_HOST"],
            {"chutes-external-host": b"evil;id-SECRET"},
            "evil;id-SECRET",
        ),
        (
            ["netplan", "OUT"],
            {"network-config.yaml": b"network: {version: SECRET-1}\n"},
            "SECRET",
        ),
    ],
    ids=["hostname", "runtime-env", "netplan"],
)
def test_cli_refusal_exits_2_and_never_echoes_the_value(
    tmp_path, capsys, command, files, secret
):
    root = tmp_path / "volume"
    root.mkdir()
    for name, value in files.items():
        (root / name).write_bytes(value)
    output = tmp_path / "out"
    argv = [command[0], str(root)] + [
        str(output) if item == "OUT" else item for item in command[1:]
    ]
    assert cv.main(argv) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("config-volume: refused ")
    assert captured.err.count("\n") == 1
    assert secret not in captured.err
    assert not output.exists()


def test_module_runs_as_a_python_entry_point(tmp_path):
    (tmp_path / "hostname").write_bytes(b"chute-abc\n")
    env = dict(
        os.environ,
        PYTHONPATH=str(_TREE / "src/chutes-guest-common"),
        PYTHONDONTWRITEBYTECODE="1",
    )
    ok = subprocess.run(
        [sys.executable, "-m", "chutes_guest_common.config_volume", "hostname", str(tmp_path)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert (ok.returncode, ok.stdout) == (0, "chute-abc\n"), ok.stderr
    (tmp_path / "hostname").write_bytes(b"a/;e id;#\n")
    refused = subprocess.run(
        [sys.executable, "-m", "chutes_guest_common.config_volume", "hostname", str(tmp_path)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert refused.returncode == 2
    assert "e id" not in refused.stderr
