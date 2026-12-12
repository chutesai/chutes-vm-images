"""Job ports are published only when ``wg0`` is the wireguard-go TUN.

The measured nft rules accept owner and job ports by interface name (``iifname "wg0"``), so a dummy,
veth or renamed NIC named ``wg0`` must not pass. The overlay must also be routed through ``wg0``
alone, or owner overlay replies could leave the guest through the NIC in cleartext.
"""

import json

import pytest
from chutes_agent import ingress_policy

OVERLAY = "10.66.0.1"

_ADDR_DEV = ["ip", "-j", "-d", "addr", "show", "dev"]
_ALL_ADDR = ["ip", "-j", "-4", "addr", "show"]
_ALL_ROUTES = ["ip", "-j", "-4", "route", "show", "table", "all"]


def _link(kind, *, address=OVERLAY, ifname="wg0", prefixlen=24):
    link = {
        "ifindex": 7,
        "ifname": ifname,
        "addr_info": [{"family": "inet", "local": address, "prefixlen": prefixlen}],
    }
    if kind is not None:
        link["linkinfo"] = {"info_kind": kind}
    return link


def _nic(address="192.168.100.16", prefixlen=24, ifname="ens3"):
    return {
        "ifindex": 2,
        "ifname": ifname,
        "addr_info": [{"family": "inet", "local": address, "prefixlen": prefixlen}],
    }


# An honest managed guest (tap addressing): loopback, the NIC, a podman bridge and wg0.
HONEST_ADDRESSES = [
    {
        "ifname": "lo",
        "addr_info": [{"family": "inet", "local": "127.0.0.1", "prefixlen": 8}],
    },
    _nic(),
    {
        "ifname": "podman0",
        "addr_info": [{"family": "inet", "local": "10.88.0.1", "prefixlen": 16}],
    },
    _link("tun"),
]
HONEST_ROUTES = [
    {"dst": "default", "gateway": "192.168.100.1", "dev": "ens3", "protocol": "static"},
    {"dst": "10.66.0.0/24", "dev": "wg0", "protocol": "kernel", "scope": "link"},
    {"dst": "10.88.0.0/16", "dev": "podman0", "protocol": "kernel", "scope": "link"},
    {"dst": "192.168.100.0/24", "dev": "ens3", "protocol": "kernel", "scope": "link"},
    {"type": "local", "dst": "10.66.0.1", "dev": "wg0", "table": "local"},
    {"type": "broadcast", "dst": "10.66.0.255", "dev": "wg0", "table": "local"},
    {"type": "local", "dst": "192.168.100.16", "dev": "ens3", "table": "local"},
    {"type": "local", "dst": "127.0.0.1", "dev": "lo", "table": "local"},
]


def _runner(links, rc=0, calls=None, *, addresses=None, routes=None):
    """A fake ``ip``: the per-device address query answers ``links``; the all-link address and
    route listings answer the honest guest's unless the test passes its own."""

    addresses = HONEST_ADDRESSES if addresses is None else addresses
    routes = HONEST_ROUTES if routes is None else routes

    async def run(command):
        if calls is not None:
            calls.append(list(command))
        if command[:6] == _ADDR_DEV or command[:5] == [
            "ip",
            "-j",
            "addr",
            "show",
            "dev",
        ]:
            return rc, json.dumps(links), ""
        if command == _ALL_ADDR:
            return 0, json.dumps(addresses), ""
        if command == _ALL_ROUTES:
            return 0, json.dumps(routes), ""
        raise AssertionError(f"unexpected command {command}")

    return run


@pytest.mark.asyncio
async def test_the_wireguard_go_tun_carrying_the_overlay_address_is_accepted():
    calls = []
    await ingress_policy.verify_overlay_address(_runner([_link("tun")], calls=calls))
    assert calls == [_ADDR_DEV + ["wg0"], _ALL_ADDR, _ALL_ROUTES]


@pytest.mark.parametrize(
    "links",
    [
        [_link("dummy")],
        [_link("veth")],
        [_link("vlan")],
        [_link(None)],
        [{**_link("tun"), "linkinfo": "tun"}],
        [{**_link(None), "linkinfo": {"info_kind": "wireguard"}}],
    ],
    ids=[
        "dummy",
        "veth",
        "vlan",
        "no-linkinfo",
        "malformed-linkinfo",
        "kernel-wireguard",
    ],
)
@pytest.mark.asyncio
async def test_a_non_tun_wg0_carrying_the_overlay_address_is_refused(links):
    with pytest.raises(
        RuntimeError, match="does not carry 10.66.0.1 on the wireguard-go TUN"
    ):
        await ingress_policy.verify_overlay_address(_runner(links))


@pytest.mark.parametrize(
    "links,rc,out",
    [
        ([_link("tun", address="10.66.0.9")], 0, None),
        ([{**_link("tun"), "addr_info": []}], 0, None),
        ([], 0, None),
        ([_link("tun")], 1, None),
        (None, 0, "not json"),
        (None, 0, '{"ifname": "wg0"}'),
    ],
    ids=[
        "tun-other-address",
        "tun-no-address",
        "no-link",
        "ip-failed",
        "not-json",
        "not-a-list",
    ],
)
@pytest.mark.asyncio
async def test_a_missing_overlay_address_is_still_refused(links, rc, out):
    async def run(_command):
        return rc, out if out is not None else json.dumps(links), ""

    with pytest.raises(RuntimeError, match="refusing to publish job ports"):
        await ingress_policy.verify_overlay_address(run)


@pytest.mark.asyncio
async def test_the_configured_interface_and_address_are_honoured():
    calls = []
    wg9 = _link("tun", address="10.77.0.1", ifname="wg9")
    await ingress_policy.verify_overlay_address(
        _runner(
            [wg9],
            calls=calls,
            addresses=[_nic(), wg9],
            routes=[
                {"dst": "default", "gateway": "192.168.100.1", "dev": "ens3"},
                {"dst": "10.77.0.0/24", "dev": "wg9", "scope": "link"},
                # The default overlay is not wg9's: a NIC route there is no concern of this check.
                {"dst": "10.66.0.0/24", "dev": "ens3", "scope": "link"},
            ],
        ),
        iface="wg9",
        overlay_ip="10.77.0.1",
    )
    assert calls == [_ADDR_DEV + ["wg9"], _ALL_ADDR, _ALL_ROUTES]


# --- the overlay is routed through wg0 alone -------------------------------------------------

_DHCP_GATEWAY = "192.168.100.1"

_LEAKING_ADDRESSES = {
    # A NIC numbered inside the overlay competes with wg0's /24.
    "nic-inside-the-overlay": [*HONEST_ADDRESSES[:1], _nic("10.66.0.2"), _link("tun")],
    "nic-host-address-in-the-overlay": [
        *HONEST_ADDRESSES,
        _nic("10.66.0.77", prefixlen=32, ifname="ens4"),
    ],
}

_LEAKING_ROUTES = {
    # A host DHCP server's RFC 3442 classless routes: two /25s beat wg0's /24 by longest prefix.
    "dhcp-classless-halves": HONEST_ROUTES
    + [
        {
            "dst": "10.66.0.0/25",
            "gateway": _DHCP_GATEWAY,
            "dev": "ens3",
            "protocol": "dhcp",
        },
        {
            "dst": "10.66.0.128/25",
            "gateway": _DHCP_GATEWAY,
            "dev": "ens3",
            "protocol": "dhcp",
        },
    ],
    "host-route-to-one-peer": HONEST_ROUTES
    + [
        {
            "dst": "10.66.0.2",
            "gateway": _DHCP_GATEWAY,
            "dev": "ens3",
            "protocol": "dhcp",
        }
    ],
    "competing-connected-route": HONEST_ROUTES
    + [{"dst": "10.66.0.0/24", "dev": "ens3", "protocol": "kernel", "scope": "link"}],
    "overlay-route-in-another-table": HONEST_ROUTES
    + [
        {"dst": "10.66.0.0/24", "gateway": _DHCP_GATEWAY, "dev": "ens3", "table": "100"}
    ],
    "multipath-with-a-nic-hop": HONEST_ROUTES
    + [
        {
            "dst": "10.66.0.0/26",
            "nexthops": [
                {"dev": "wg0", "weight": 1},
                {"gateway": _DHCP_GATEWAY, "dev": "ens3", "weight": 1},
            ],
        }
    ],
    "deviceless-blackhole": HONEST_ROUTES
    + [{"type": "blackhole", "dst": "10.66.0.0/28", "table": "local"}],
}


@pytest.mark.parametrize(
    "addresses", list(_LEAKING_ADDRESSES.values()), ids=list(_LEAKING_ADDRESSES)
)
@pytest.mark.asyncio
async def test_an_overlay_address_on_another_link_is_refused(addresses):
    with pytest.raises(
        RuntimeError,
        match="a link other than wg0 carries an address inside the owner overlay 10.66.0.0/24",
    ):
        await ingress_policy.verify_overlay_address(
            _runner([_link("tun")], addresses=addresses)
        )


@pytest.mark.parametrize(
    "routes", list(_LEAKING_ROUTES.values()), ids=list(_LEAKING_ROUTES)
)
@pytest.mark.asyncio
async def test_a_route_into_the_overlay_off_wg0_is_refused(routes):
    with pytest.raises(
        RuntimeError,
        match="a route into the owner overlay 10.66.0.0/24 .* does not leave through wg0",
    ):
        await ingress_policy.verify_overlay_address(
            _runner([_link("tun")], routes=routes)
        )


@pytest.mark.asyncio
async def test_an_overlay_without_its_connected_route_on_wg0_is_refused():
    routes = [route for route in HONEST_ROUTES if route["dst"] != "10.66.0.0/24"]
    with pytest.raises(
        RuntimeError, match="owner overlay 10.66.0.0/24 has no route through wg0"
    ):
        await ingress_policy.verify_overlay_address(
            _runner([_link("tun")], routes=routes)
        )


@pytest.mark.parametrize(
    "routes",
    [
        HONEST_ROUTES
        + [
            {
                "dst": "10.0.0.0/8",
                "gateway": _DHCP_GATEWAY,
                "dev": "ens3",
                "protocol": "dhcp",
            }
        ],
        HONEST_ROUTES
        + [
            {
                "dst": "10.66.0.0/16",
                "gateway": _DHCP_GATEWAY,
                "dev": "ens3",
                "protocol": "dhcp",
            }
        ],
        HONEST_ROUTES + [{"dst": "10.66.1.0/24", "dev": "ens3", "scope": "link"}],
    ],
    ids=[
        "less-specific-10-slash-8",
        "less-specific-10-66-slash-16",
        "adjacent-slash-24",
    ],
)
@pytest.mark.asyncio
async def test_less_specific_and_adjacent_routes_are_accepted(routes):
    """wg0's connected /24 wins the longest-prefix match over a less specific route."""

    await ingress_policy.verify_overlay_address(_runner([_link("tun")], routes=routes))


@pytest.mark.asyncio
async def test_the_user_nat_guest_is_accepted():
    addresses = [HONEST_ADDRESSES[0], _nic("10.0.2.15"), _link("tun")]
    routes = [
        {"dst": "default", "gateway": "10.0.2.2", "dev": "ens3"},
        {"dst": "10.0.2.0/24", "dev": "ens3", "scope": "link"},
        {"dst": "10.66.0.0/24", "dev": "wg0", "scope": "link"},
        {"type": "local", "dst": "10.66.0.1", "dev": "wg0", "table": "local"},
    ]
    await ingress_policy.verify_overlay_address(
        _runner([_link("tun")], addresses=addresses, routes=routes)
    )


@pytest.mark.parametrize(
    "failing",
    [
        "addresses",
        "routes",
        "addresses-not-json",
        "routes-not-a-list",
        "route-without-dst",
    ],
)
@pytest.mark.asyncio
async def test_an_unprovable_routing_table_is_refused(failing):
    async def run(command):
        if command[:6] == _ADDR_DEV:
            return 0, json.dumps([_link("tun")]), ""
        if command == _ALL_ADDR:
            if failing == "addresses":
                return 1, "", "boom"
            if failing == "addresses-not-json":
                return 0, "not json", ""
            return 0, json.dumps(HONEST_ADDRESSES), ""
        if command == _ALL_ROUTES:
            if failing == "routes":
                return 1, "", "boom"
            if failing == "routes-not-a-list":
                return 0, json.dumps({"dst": "default"}), ""
            if failing == "route-without-dst":
                return 0, json.dumps(HONEST_ROUTES + [{"dev": "ens3"}]), ""
            return 0, json.dumps(HONEST_ROUTES), ""
        raise AssertionError(command)

    with pytest.raises(
        RuntimeError,
        match="could not prove that the owner overlay 10.66.0.0/24 is routed only through wg0",
    ):
        await ingress_policy.verify_overlay_address(run)


@pytest.mark.parametrize("prefixlen", [None, "24", 0, 33, True])
@pytest.mark.asyncio
async def test_an_overlay_address_without_a_usable_prefix_is_refused(prefixlen):
    link = _link("tun")
    link["addr_info"] = [{"family": "inet", "local": OVERLAY, "prefixlen": prefixlen}]
    with pytest.raises(RuntimeError, match="does not carry 10.66.0.1"):
        await ingress_policy.verify_overlay_address(_runner([link]))
