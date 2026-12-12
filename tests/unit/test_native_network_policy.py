"""Local policy behavior tests. No namespace, nft, network or container commands run."""
import copy
import ipaddress
import json
from types import SimpleNamespace

import pytest

from chutes_agent.egress import PlacementEgress
from chutes_agent.native_network import network_policy, verify_network_policy


def policy(*, sealed, allow=False, workload="cord", **kwargs):
    return network_policy(
        "chutes_egress_a",
        "podmana",
        "a" * 64,
        "b" * 64,
        {"allow_external_egress": allow, "workload_class": workload},
        sealed=sealed,
        **kwargs,
    )


def verdict(
    document,
    destination,
    port,
    *,
    protocol="tcp",
    chain="forward",
    direction="original",
    iif="podmana",
    oif="eth0",
    source="10.89.0.2",
):
    """Small packet evaluator for the emitted subset, independently checking policy intent.

    ``iif``/``oif`` are the packet's input and output interfaces: by default a packet the workload
    sends from its bridge toward a NIC (models the two legs separately). ``source`` is
    its IPv4 source address (only the subnet pins match on it).
    """
    address = ipaddress.ip_address(destination)
    for command in document["nftables"]:
        rule = command.get("add", {}).get("rule")
        if not rule or rule["chain"] != chain:
            continue
        matched = True
        for expression in rule["expr"]:
            if "match" not in expression:
                if matched:
                    return next(iter(expression))
                break
            match = expression["match"]
            left, right = match["left"], match["right"]
            subject = address
            if "meta" in left:
                value = iif if left["meta"]["key"] == "iifname" else oif
            elif "ct" in left:
                value = direction
            else:
                payload = left["payload"]
                family = "ip" if address.version == 4 else "ip6"
                if payload["protocol"] not in (family, protocol):
                    matched = False
                    break
                if payload["field"] == "saddr":
                    subject = ipaddress.ip_address(source)
                value = str(subject) if payload["field"] in ("daddr", "saddr") else port
            if isinstance(right, dict) and "prefix" in right:
                prefix = right["prefix"]
                equal = subject in ipaddress.ip_network(f'{prefix["addr"]}/{prefix["len"]}')
            else:
                equal = value == right
            if equal != (match["op"] == "=="):
                matched = False
                break
    return "accept"  # base chain policy for unrelated interfaces


@pytest.mark.parametrize("destination", ["10.1.2.3", "127.0.0.1", "169.254.169.254", "100.64.1.1",
    "172.16.2.3", "192.168.2.3", "198.18.1.1", "224.0.0.1", "0.0.0.0", "::1", "fe80::1",
    "fd00::1", "ff02::1", "::ffff:10.0.0.1", "2002:0a00:0001::1", "2001:db8::1", "64:ff9b::a00:1"])
@pytest.mark.parametrize("sealed,allow,workload", [(False, False, "cord"), (True, True, "cord"), (True, True, "job"), (True, False, "job")])
def test_nonpublic_destinations_are_denied_in_every_phase(destination, sealed, allow, workload):
    assert verdict(policy(sealed=sealed, allow=allow, workload=workload), destination, 443) == "drop"


def test_phase_ports_dns_and_ipv6_public_destinations():
    initializing = policy(sealed=False, allow=True, workload="job")
    cord = policy(sealed=True, allow=True)
    job = policy(sealed=True, allow=True, workload="job")
    for document in (initializing, cord):
        assert verdict(document, "1.1.1.1", 443) == "accept"
        assert verdict(document, "2606:4700:4700::1111", 80) == "accept"
        assert verdict(document, "1.1.1.1", 12345) == "drop"
        assert verdict(document, "1.1.1.1", 53, protocol="udp") == "drop"
        assert verdict(document, "8.8.8.8", 53, protocol="udp") == "accept"
        assert verdict(document, "8.8.8.8", 53, protocol="tcp") == "accept"
    assert verdict(job, "1.1.1.1", 12345, protocol="udp") == "accept"
    assert verdict(job, "2606:4700:4700::1111", 12345) == "accept"


PHASES = {
    "initializing": dict(sealed=False),
    "sealed_cord_external": dict(sealed=True, allow=True),
    "sealed_job_external": dict(sealed=True, allow=True, workload="job"),
    "sealed_restricted": dict(sealed=True),
    "sealed_restricted_job": dict(sealed=True, workload="job"),
}


def test_seal_stops_original_direction_sessions_but_preserves_only_overlay_replies():
    """Only replies toward the overlay bypass the outbound rules."""
    documents = {name: policy(**phase) for name, phase in PHASES.items()}
    for name, document in documents.items():
        assert (
            verdict(document, "10.66.0.2", 443, direction="reply", oif="wg0")
            == "accept"
        ), name
        assert verdict(document, "10.1.2.3", 443, direction="reply") == "drop", name
        assert (
            verdict(document, "192.168.100.1", 8000, direction="reply") == "drop"
        ), name
    for name in (
        "initializing",
        "sealed_cord_external",
        "sealed_restricted",
        "sealed_restricted_job",
    ):
        assert (
            verdict(documents[name], "1.1.1.1", 12345, direction="reply") == "drop"
        ), name
    assert (
        verdict(documents["sealed_job_external"], "1.1.1.1", 12345, direction="reply")
        == "accept"
    )
    for name in ("sealed_restricted", "sealed_restricted_job"):
        assert (
            verdict(documents[name], "1.1.1.1", 443, direction="reply") == "drop"
        ), name
        assert (
            verdict(documents[name], "8.8.8.8", 53, protocol="udp", direction="reply")
            == "drop"
        ), name
    sealed = documents["sealed_restricted"]
    assert verdict(sealed, "1.1.1.1", 443, direction="original") == "drop"
    assert verdict(sealed, "8.8.8.8", 53, protocol="udp") == "drop"
    assert verdict(sealed, "10.66.0.1", 8444, chain="input") == "drop"
    assert (
        verdict(sealed, "10.66.0.1", 8444, chain="input", direction="reply") == "accept"
    )


def test_inbound_leg_per_phase():
    """Into the bridge, only the overlay and (unsealed or external) replies."""
    for name, phase in PHASES.items():
        document = policy(**phase)
        external = not phase["sealed"] or phase.get("allow", False)
        nic_in = dict(iif="eth0", oif="podmana")
        assert verdict(document, "10.88.0.2", 8000, **nic_in) == "drop", name
        assert (
            verdict(document, "10.88.0.2", 8000, protocol="udp", **nic_in) == "drop"
        ), name
        expected = "accept" if external else "drop"
        assert (
            verdict(document, "10.88.0.2", 40000, direction="reply", **nic_in)
            == expected
        ), name
        for direction in ("original", "reply"):
            assert (
                verdict(
                    document,
                    "10.88.0.2",
                    8888,
                    direction=direction,
                    iif="wg0",
                    oif="podmana",
                )
                == "accept"
            )
        verify_network_policy(document, kernel_listing(document))
    rendered = json.dumps(policy(sealed=True, overlay_iface="tun9"))
    assert "tun9" in rendered and "wg0" not in rendered
    assert "wg0" in json.dumps(policy(sealed=True))


def kernel_listing(document):
    items = [copy.deepcopy(item["add"]) for item in document["nftables"] if "add" in item]
    # Kernel may enumerate chains before all rules and adds opaque handles.
    items.sort(key=lambda item: "rule" in item)
    for index, item in enumerate(items):
        next(iter(item.values()))["handle"] = index + 1
    return {"nftables": [{"metainfo": {"json_schema_version": 1}}, *items]}


@pytest.mark.parametrize("change", ["dormant", "order", "rule", "extra"])
def test_readback_rejects_content_order_and_table_activation_drift(change):
    expected = policy(sealed=False)
    found = kernel_listing(expected)
    verify_network_policy(expected, found)
    rules = [item["rule"] for item in found["nftables"] if "rule" in item]
    if change == "dormant":
        found["nftables"][1]["table"]["flags"] = ["dormant"]
    elif change == "order":
        rules[0]["expr"], rules[1]["expr"] = rules[1]["expr"], rules[0]["expr"]
    elif change == "rule":
        rules[-1]["expr"][-1] = {"accept": None}
    else:
        found["nftables"].append({"rule": copy.deepcopy(rules[0])})
    with pytest.raises(RuntimeError):
        verify_network_policy(expected, found)


# --- the placement's subnet pinned to its bridge -------------------------------------------------

SUBNET = "10.89.0.0/24"


def _rules(document, chain):
    return [
        item["add"]["rule"]["expr"]
        for item in document["nftables"]
        if item.get("add", {}).get("rule", {}).get("chain") == chain
    ]


def _chains(document):
    return [
        (item["add"]["chain"]["name"], item["add"]["chain"]["hook"])
        for item in document["nftables"]
        if "chain" in item.get("add", {})
    ]


def test_the_placement_subnet_is_pinned_to_its_bridge_in_every_phase():
    """Every table (each phase, the isolated endpoint's too) drops a packet into the placement's
    subnet that leaves by another interface and one that arrives on another interface under a
    subnet address; other traffic is untouched."""
    phases = {**PHASES, **{f"isolated_{k}": v for k, v in ISOLATED_PHASES.items()}}
    for name, phase in phases.items():
        pinned, plain = policy(**phase, subnet=SUBNET), policy(**phase)
        # An owner flow after the publication's DNAT, routed to the NIC by a host route.
        for direction in ("original", "reply"):
            routed = dict(direction=direction, iif="wg0", oif="eth0")
            assert verdict(pinned, "10.89.0.2", 8888, **routed) == "drop", name
            assert verdict(plain, "10.89.0.2", 8888, **routed) == "accept", name
        # The guest's own packets (the output hook).
        out = dict(chain="output", iif="")
        assert verdict(pinned, "10.89.0.2", 8000, oif="eth0", **out) == "drop", name
        assert verdict(pinned, "10.89.0.2", 8000, oif="podmana", **out) == "accept"
        assert verdict(pinned, "10.89.0.1", 8000, oif="lo", **out) == "accept"
        assert verdict(pinned, "10.89.1.2", 8000, oif="eth0", **out) == "accept"
        assert verdict(pinned, "1.1.1.1", 443, oif="eth0", **out) == "accept"
        # A packet under an address of the subnet (the prerouting hook).
        pre = dict(chain="prerouting", oif="")
        assert verdict(pinned, "10.66.0.2", 40000, iif="eth0", **pre) == "drop", name
        assert verdict(pinned, "10.66.0.2", 40000, iif="wg0", **pre) == "drop", name
        assert verdict(pinned, "10.66.0.2", 40000, iif="podmana", **pre) == "accept"
        assert (
            verdict(pinned, "10.89.0.1", 8000, iif="lo", source="10.89.0.1", **pre)
            == "accept"
        )
        assert (
            verdict(pinned, "10.66.0.2", 40000, iif="eth0", source="10.89.1.2", **pre)
            == "accept"
        )
        # The rest is the unpinned table: its chains first, its rules in their order.
        assert _chains(plain) == [("input", "input"), ("forward", "forward")]
        assert _chains(pinned) == _chains(plain) + [
            ("output", "output"),
            ("prerouting", "prerouting"),
        ]
        assert _rules(pinned, "input") == _rules(plain, "input")
        assert _rules(pinned, "forward")[1:] == _rules(plain, "forward")
        assert _rules(plain, "output") == _rules(plain, "prerouting") == []
        assert len(_rules(pinned, "output")) == len(_rules(pinned, "prerouting")) == 1
        assert pinned["nftables"][:2] == plain["nftables"][:2]
        verify_network_policy(pinned, kernel_listing(pinned))


@pytest.mark.parametrize(
    "change", ["unpinned", "bridge", "subnet", "verdict", "order", "hook"]
)
def test_readback_rejects_a_tampered_subnet_pin(change):
    """A pinned table passes its own readback; one without the pins, or with a pin naming
    another interface or subnet, accepting, out of place or on another hook, does not.
    """
    expected = policy(sealed=True, subnet=SUBNET)
    found = kernel_listing(expected)
    verify_network_policy(expected, found)
    rules = {
        chain: [
            item["rule"]
            for item in found["nftables"]
            if item.get("rule", {}).get("chain") == chain
        ]
        for chain in ("forward", "output", "prerouting")
    }
    if change == "unpinned":
        found = kernel_listing(policy(sealed=True))
    elif change == "bridge":
        rules["output"][0]["expr"][1]["match"]["right"] = "eth0"
    elif change == "subnet":
        rules["prerouting"][0]["expr"][0]["match"]["right"]["prefix"]["len"] = 25
    elif change == "verdict":
        rules["forward"][0]["expr"][-1] = {"accept": None}
    elif change == "order":
        first, second = rules["forward"][:2]
        first["expr"], second["expr"] = second["expr"], first["expr"]
    else:
        for item in found["nftables"]:
            if item.get("chain", {}).get("name") == "prerouting":
                item["chain"]["hook"] = "postrouting"
    with pytest.raises(RuntimeError):
        verify_network_policy(expected, found)
    # ... and an unpinned expectation refuses a pinned table.
    with pytest.raises(RuntimeError):
        verify_network_policy(policy(sealed=True), kernel_listing(expected))


def test_the_subnet_is_optional_and_must_be_an_ipv4_network():
    for phase in PHASES.values():
        assert policy(**phase, subnet=None) == policy(**phase)
    for subnet in ("10.89.0.5/24", "10.89.0.2/32", "10.89.0.0/31", "fd00::/64", "x"):
        with pytest.raises(ValueError):
            policy(sealed=True, subnet=subnet)
    assert policy(sealed=True, subnet="10.89.0.0/30") != policy(sealed=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("isolated", [False, True])
async def test_the_relay_installs_and_observes_the_table_pinned_to_its_subnet(isolated):
    """The placement relay hands the placement network's subnet to both of its tables, the one it
    installs (each phase) and the one it expects at every observation. A table without the pins,
    or pinned to another subnet, is not its policy; a relay that does not know its subnet
    installs and verifies nothing."""
    relay = object.__new__(PlacementEgress)
    relay.table, relay.bridge = "chutes_egress_a", "podmana"
    relay.identity_digest, relay.digest = "a" * 64, "b" * 64
    relay.policy = {"allow_external_egress": False, "workload_class": "job"}
    relay.web_runner = SimpleNamespace(sites={"live"})
    relay.overlay_iface = "wg0"
    relay.endpoint_isolated = isolated
    relay.subnet = SUBNET
    kernel = {}

    async def gate_is_active():
        return True

    async def command(argv, input_bytes=None):
        if argv[:3] == ["nft", "-j", "-f"]:
            kernel["table"] = kernel_listing(json.loads(input_bytes))
            return ""
        assert argv == ["nft", "-j", "list", "table", "inet", relay.table]
        return json.dumps(kernel["table"])

    relay._gate_is_active, relay._command = gate_is_active, command
    for state, sealed in (("initializing", False), ("sealed", True)):
        relay.state = state
        phase = dict(sealed=sealed, workload="job", endpoint_isolated=isolated)
        pinned = kernel_listing(policy(**phase, subnet=SUBNET))
        await relay._install_network_policy(sealed=sealed)
        assert kernel["table"] == pinned
        assert [name for name, _hook in _chains(policy(**phase, subnet=SUBNET))] == [
            "input",
            "forward",
            "output",
            "prerouting",
        ]
        assert (await relay.observe())["policy_verified"] is True
        for other in (policy(**phase), policy(**phase, subnet="10.89.1.0/24")):
            kernel["table"] = kernel_listing(other)
            with pytest.raises(RuntimeError, match="native egress policy"):
                await relay.observe()
        kernel["table"] = pinned
        relay.subnet = None
        with pytest.raises(RuntimeError, match="no known subnet"):
            await relay.observe()
        kernel.clear()
        with pytest.raises(RuntimeError, match="no known subnet"):
            await relay._install_network_policy(sealed=sealed)
        assert kernel == {}
        relay.subnet = SUBNET


@pytest.mark.asyncio
async def test_fresh_observation_refuses_removed_kernel_policy_or_dead_relay():
    relay = object.__new__(PlacementEgress)
    relay.state, relay.table, relay.bridge = "sealed", "chutes_egress_a", "podmana"
    relay.identity_digest, relay.digest = "a" * 64, "b" * 64
    relay.policy = {"allow_external_egress": False, "workload_class": "cord"}
    relay.web_runner = SimpleNamespace(sites={"live"})
    relay.overlay_iface = "wg0"
    relay.endpoint_isolated = False
    relay.subnet = SUBNET
    gate_active = [True]

    async def gate_is_active():
        return gate_active[0]

    relay._gate_is_active = gate_is_active
    current = kernel_listing(policy(sealed=True, subnet=SUBNET))
    async def read(_argv):
        return json.dumps(current)
    relay._command = read
    observed = await relay.observe()
    assert observed["policy_verified"] is True and observed["external_egress"] is False
    # A dead ingress gate fails the observation (deployment ack, telemetry).
    gate_active[0] = False
    with pytest.raises(RuntimeError, match="ingress gate"):
        await relay.observe()
    gate_active[0] = True
    current["nftables"].pop()
    with pytest.raises(RuntimeError):
        await relay.observe()
    relay.web_runner.sites.clear()
    with pytest.raises(RuntimeError, match="not ready"):
        await relay.observe()


# --- an isolated endpoint: the closed table from before launch -----------------------------------


ISOLATED_PHASES = {
    "initializing": dict(sealed=False, workload="job", endpoint_isolated=True),
    "sealed": dict(sealed=True, workload="job", endpoint_isolated=True),
}


@pytest.mark.parametrize("phase", sorted(ISOLATED_PHASES))
def test_an_isolated_endpoint_forwards_nothing_in_any_phase(phase):
    """No outbound access from launch: in both phases nothing leaves or enters the bridge through
    the forward path (no DNS, no 80/443, no overlay flow, no reply of any earlier flow)."""
    document = policy(**ISOLATED_PHASES[phase])
    for direction in ("original", "reply"):
        for destination, port, protocol in (
            ("8.8.8.8", 53, "udp"),
            ("8.8.8.8", 53, "tcp"),
            ("1.1.1.1", 443, "tcp"),
            ("1.1.1.1", 80, "tcp"),
            ("2606:4700:4700::1111", 443, "tcp"),
            ("10.66.0.2", 443, "tcp"),
        ):
            for oif in ("eth0", "wg0"):
                assert (
                    verdict(
                        document,
                        destination,
                        port,
                        protocol=protocol,
                        direction=direction,
                        oif=oif,
                    )
                    == "drop"
                ), (phase, direction, destination, oif)
        for iif in ("eth0", "wg0"):
            assert (
                verdict(
                    document, "10.88.0.2", 8888, direction=direction, iif=iif, oif="podmana"
                )
                == "drop"
            ), (phase, direction, iif)
    # The gate's connections to the container still get their replies (the input chain).
    assert verdict(document, "10.66.0.1", 8000, chain="input", direction="reply") == "accept"
    assert verdict(document, "10.66.0.1", 8444, chain="input") == "drop"
    forward = [
        item["add"]["rule"]["expr"]
        for item in document["nftables"]
        if item.get("add", {}).get("rule", {}).get("chain") == "forward"
    ]
    assert [expression[-1] for expression in forward] == [{"drop": None}, {"drop": None}]
    table = document["nftables"][1]["add"]["table"]
    assert table["comment"].endswith(
        ("sealed" if ISOLATED_PHASES[phase]["sealed"] else "initializing") + ":isolated"
    )
    verify_network_policy(document, kernel_listing(document))


def test_the_isolated_table_differs_from_every_other_table_and_needs_restricted_policy():
    from chutes_agent.native_network import external_egress

    isolated = policy(sealed=False, workload="job", endpoint_isolated=True)
    for phase in PHASES.values():
        with pytest.raises(RuntimeError):
            verify_network_policy(isolated, kernel_listing(policy(**phase)))
    with pytest.raises(ValueError, match="must forbid external egress"):
        policy(sealed=True, allow=True, workload="job", endpoint_isolated=True)
    with pytest.raises(ValueError, match="bool"):
        policy(sealed=False, workload="job", endpoint_isolated=1)
    restricted = {"allow_external_egress": False, "workload_class": "job"}
    allowed = {"allow_external_egress": True, "workload_class": "job"}
    assert external_egress(restricted, sealed=False) is True
    assert external_egress(restricted, sealed=True) is False
    assert external_egress(allowed, sealed=True) is True
    for sealed in (False, True):
        assert external_egress(restricted, sealed=sealed, endpoint_isolated=True) is False


@pytest.mark.asyncio
async def test_an_isolated_relay_observes_its_closed_table_in_both_phases():
    relay = object.__new__(PlacementEgress)
    relay.table, relay.bridge = "chutes_egress_a", "podmana"
    relay.identity_digest, relay.digest = "a" * 64, "b" * 64
    relay.policy = {"allow_external_egress": False, "workload_class": "job"}
    relay.web_runner = SimpleNamespace(sites={"live"})
    relay.overlay_iface = "wg0"
    relay.endpoint_isolated = True
    relay.subnet = SUBNET

    async def gate_is_active():
        return True

    relay._gate_is_active = gate_is_active
    for state, sealed in (("initializing", False), ("sealed", True)):
        relay.state = state
        current = kernel_listing(
            policy(
                sealed=sealed, workload="job", endpoint_isolated=True, subnet=SUBNET
            )
        )

        async def read(_argv, current=current):
            return json.dumps(current)

        relay._command = read
        observed = await relay.observe()
        assert observed["policy_verified"] is True
        assert observed["external_egress"] is False
        # The ordinary restricted table installed in its place is refused.
        ordinary = kernel_listing(
            policy(sealed=sealed, workload="job", subnet=SUBNET)
        )

        async def read_ordinary(_argv, ordinary=ordinary):
            return json.dumps(ordinary)

        relay._command = read_ordinary
        with pytest.raises(RuntimeError):
            await relay.observe()
