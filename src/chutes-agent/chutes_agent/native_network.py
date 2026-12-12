"""Measured per-placement nftables policy, installed before the container starts and swapped
atomically at activation.

After activation, a placement whose signed policy forbids external egress forwards nothing into or
out of its bridge except a job's declared ports on the owner's WireGuard overlay; the swap drops
both legs of every pre-seal flow, whatever conntrack says. An isolated endpoint gets the closed
table in every phase, from before its container exists. With the placement subnet known, a packet
for the subnet on another interface is dropped.
"""

from __future__ import annotations

import ipaddress

DNS_SERVER = "8.8.8.8"
DENIED_IPV4 = (
    "0.0.0.0/8", "10.0.0.0/8", "100.64.0.0/10", "127.0.0.0/8",
    "169.254.0.0/16", "172.16.0.0/12", "192.0.0.0/24", "192.0.2.0/24",
    "192.88.99.0/24", "192.168.0.0/16", "198.18.0.0/15", "198.51.100.0/24",
    "203.0.113.0/24", "224.0.0.0/4", "240.0.0.0/4",
)
# IPv6 permits only global unicast, excluding protocol assignments, documentation,
# and 6to4 (which could translate a public-looking address into private IPv4).
DENIED_IPV6 = ("2001::/23", "2001:db8::/32", "2002::/16", "3fff::/20")


def _match(left, right, op="=="):
    return {"match": {"op": op, "left": left, "right": right}}


def _destination(cidr, *, unequal=False):
    network = ipaddress.ip_network(cidr)
    return _match({"payload": {"protocol": "ip" if network.version == 4 else "ip6", "field": "daddr"}},
                  {"prefix": {"addr": str(network.network_address), "len": network.prefixlen}},
                  "!=" if unequal else "==")


def external_egress(policy, *, sealed, endpoint_isolated=False):
    """Whether the phase's table lets the workload open outbound connections: initializing placements
    may (DNS and 80/443 to public addresses), sealed ones only under ``allow_external_egress``, an
    isolated endpoint never."""
    if endpoint_isolated and policy["allow_external_egress"] is not False:
        raise ValueError("an isolated endpoint's egress policy must forbid external egress")
    return not endpoint_isolated and (not sealed or policy["allow_external_egress"])


def network_policy(
    table,
    bridge,
    identity_digest,
    policy_digest,
    policy,
    *,
    sealed,
    overlay_iface="wg0",
    endpoint_isolated=False,
    subnet=None,
):
    """Produce an atomic nft JSON transaction; all names come from placement hashes.

    ``overlay_iface`` is the only interface whose packets may enter the bridge as new flows (a job's
    declared ports). ``endpoint_isolated`` selects the closed table. With ``subnet`` the table drops
    packets for the subnet that leave or arrive by another interface (loopback excepted).
    """
    if endpoint_isolated is not False and endpoint_isolated is not True:
        raise ValueError("endpoint_isolated must be a bool")
    pins = {}
    if subnet is not None:
        network = ipaddress.ip_network(subnet)
        if network.version != 4 or network.prefixlen > 30:
            raise ValueError("placement subnet must be an IPv4 network")
        prefix = {
            "prefix": {"addr": str(network.network_address), "len": network.prefixlen}
        }
        into = _match({"payload": {"protocol": "ip", "field": "daddr"}}, prefix)
        out_of = _match({"payload": {"protocol": "ip", "field": "saddr"}}, prefix)

        def not_by(key, *names):
            return [_match({"meta": {"key": key}}, name, "!=") for name in names]

        pins = {
            "forward": [into, *not_by("oifname", bridge), {"drop": None}],
            "output": [into, *not_by("oifname", bridge, "lo"), {"drop": None}],
            "prerouting": [out_of, *not_by("iifname", bridge, "lo"), {"drop": None}],
        }
    external = external_egress(policy, sealed=sealed, endpoint_isolated=endpoint_isolated)
    phase = "sealed" if sealed else "initializing"
    marker = f"{identity_digest}:{policy_digest}:{phase}{':isolated' if endpoint_isolated else ''}"
    commands = [{"destroy": {"table": {"family": "inet", "name": table}}},
                {"add": {"table": {"family": "inet", "name": table, "comment": marker}}}]
    all_public = sealed and external and policy["workload_class"] == "job"
    reply = _match({"ct": {"key": "direction"}}, "reply")
    from_bridge = _match({"meta": {"key": "iifname"}}, bridge)
    to_bridge = _match({"meta": {"key": "oifname"}}, bridge)
    hooks = ("input", "forward")
    if pins:
        hooks += ("output", "prerouting")
    for chain in hooks:
        commands.append({"add": {"chain": {"family": "inet", "table": table, "name": chain,
                                              "type": "filter", "hook": chain, "prio": -190,
                                              "policy": "accept"}}})
        if chain == "input":
            # The gate's connections to the container: only their replies come back.
            expressions = [
                [from_bridge, reply, {"accept": None}],
                [from_bridge, {"drop": None}],
            ]
        elif chain != "forward":
            expressions = []
        elif endpoint_isolated:
            # An isolated endpoint forwards nothing from or into the bridge, in any phase.
            expressions = [[from_bridge, {"drop": None}], [to_bridge, {"drop": None}]]
        else:
            # From the bridge: a reply bypasses the outbound rules only toward the overlay.
            expressions = [
                [
                    from_bridge,
                    reply,
                    _match({"meta": {"key": "oifname"}}, overlay_iface),
                    {"accept": None},
                ]
            ]
            # No new workload connection to *any* guest listener is authorized. DNS goes
            # directly to the measured public resolver; container DNS proxying is disabled.
            if external:
                expressions.extend(
                    [
                        [from_bridge, _destination(cidr), {"drop": None}]
                        for cidr in DENIED_IPV4 + DENIED_IPV6
                    ]
                )
                expressions.append(
                    [
                        from_bridge,
                        _destination("2000::/3", unequal=True),
                        {"drop": None},
                    ]
                )
                if all_public:
                    expressions.append([from_bridge, {"accept": None}])
                else:
                    expressions.extend(
                        [
                            [
                                from_bridge,
                                _match(
                                    {"payload": {"protocol": "ip", "field": "daddr"}},
                                    DNS_SERVER,
                                ),
                                _match(
                                    {
                                        "payload": {
                                            "protocol": protocol,
                                            "field": "dport",
                                        }
                                    },
                                    53,
                                ),
                                {"accept": None},
                            ]
                            for protocol in ("udp", "tcp")
                        ]
                    )
                    expressions.extend(
                        [
                            [
                                from_bridge,
                                _match(
                                    {"payload": {"protocol": "tcp", "field": "dport"}},
                                    port,
                                ),
                                {"accept": None},
                            ]
                            for port in (80, 443)
                        ]
                    )
            expressions.append([from_bridge, {"drop": None}])
            # Into the bridge: overlay packets (the base table filters their ports) and, until a
            # restricted seal, replies to the workload's own flows; at the seal pre-seal flows drop.
            expressions.append(
                [
                    to_bridge,
                    _match({"meta": {"key": "iifname"}}, overlay_iface),
                    {"accept": None},
                ]
            )
            if external:
                expressions.append([to_bridge, reply, {"accept": None}])
            expressions.append([to_bridge, {"drop": None}])
        if chain in pins:
            expressions.insert(0, pins[chain])
        for index, expression in enumerate(expressions):
            commands.append(
                {
                    "add": {
                        "rule": {
                            "family": "inet",
                            "table": table,
                            "chain": chain,
                            "comment": f"chutes:{chain}:{index}",
                            "expr": expression,
                        }
                    }
                }
            )
    return {"nftables": commands}


def verify_network_policy(expected, installed):
    """Compare complete rule expressions and ordering, not just hooks/comments/counts."""
    wanted = [entry["add"] for entry in expected["nftables"] if "add" in entry]
    actual = [entry for entry in installed.get("nftables", []) if "metainfo" not in entry]
    if len(wanted) != len(actual):
        raise RuntimeError("native egress policy inventory differs")

    def inventory(entries):
        objects, rules = {}, {}
        for entry in entries:
            if not isinstance(entry, dict) or len(entry) != 1:
                raise RuntimeError("native egress policy object is malformed")
            kind, value = next(iter(entry.items()))
            if kind not in {"table", "chain", "rule"} or not isinstance(value, dict):
                raise RuntimeError("native egress policy contains an unexpected object")
            value = {key: item for key, item in value.items() if key != "handle"}
            if kind == "rule":
                rules.setdefault(value.get("chain"), []).append(value)
            else:
                key = kind, value.get("name")
                if key in objects:
                    raise RuntimeError("native egress policy contains a duplicate object")
                objects[key] = value
        return objects, rules

    # nft may list all chains before their rules: compare per-chain order, ignoring object order and
    # handles. Every other field matters, flags included (a dormant table enforces nothing).
    if inventory(wanted) != inventory(actual):
        raise RuntimeError("native egress policy content or rule order differs")
