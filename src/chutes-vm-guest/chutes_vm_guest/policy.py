"""Native application UID egress; owner ingress is WireGuard-only for VM apps.

The output rules match only sockets of UID 1000, the application account (the owner's SSH shells
share it): unsealed, or sealed with external egress, it reaches public addresses only; sealed
without it, only reply packets leave. Other UIDs are accepted, so this limits what the application
itself connects to (docs/cpu-byovm.md), not what leaves on its behalf: DNS lookups, for one, go out
from systemd-resolved to the measured ``dns_server`` even when the application is sealed.

TCP over IPv4 whose IP header carries options is dropped before anything reads them, as in the managed images'
base.nft: nothing in the image and no peer of it sends such packets. In stage 0 the rule goes with this table at the
handover; the owner's system loads its own rules.
"""
import asyncio
import json
from chutes_agent.native_network import _match,_destination,DENIED_IPV4,DENIED_IPV6,verify_network_policy


def policy_document(external,*,sealed):
    table="chutes_vm"
    commands=[{"destroy":{"table":{"family":"inet","name":table}}},{"add":{"table":{"family":"inet","name":table,"comment":"sealed" if sealed else "initializing"}}}]
    # After fragments are put together (-400), before everything else.
    commands.append({"add":{"chain":{"family":"inet","table":table,"name":"prerouting","type":"filter","hook":"prerouting","prio":-310,"policy":"accept"}}})
    options=[_match({"payload":{"protocol":"ip","field":"protocol"}},"tcp"),_match({"payload":{"protocol":"ip","field":"hdrlength"}},5,">"),{"drop":None}]
    commands.append({"add":{"rule":{"family":"inet","table":table,"chain":"prerouting","comment":"vm:prerouting:0","expr":options}}})
    for chain,policy in (("input","drop"),("forward","drop"),("output","accept")):
        commands.append({"add":{"chain":{"family":"inet","table":table,"name":chain,"type":"filter","hook":chain,"prio":-195,"policy":policy}}})
        rules=[]
        if chain=="input":
            rules=[[_match({"meta":{"key":"iifname"}},"lo"),{"accept":None}],[_match({"meta":{"key":"iifname"}},"wg0"),{"accept":None}],[_match({"ct":{"key":"direction"}},"reply"),{"accept":None}]]
            for port in (8443,8444):rules.append([_match({"payload":{"protocol":"tcp","field":"dport"}},port),{"accept":None}])
            rules.append([_match({"payload":{"protocol":"udp","field":"dport"}},51820),{"accept":None}])
        elif chain=="output":
            rules=[[_match({"ct":{"key":"direction"}},"reply"),{"accept":None}]]
            if not sealed or external:
                rules.extend([[_destination(cidr),{"drop":None}] for cidr in DENIED_IPV4+DENIED_IPV6])
                rules.append([_destination("2000::/3",unequal=True),{"drop":None}])
                rules.append([{"accept":None}])
            else:rules.append([{"drop":None}])
            rules=[[_match({"meta":{"key":"skuid"}},1000),*r] for r in rules]
        for index,expr in enumerate(rules):
            commands.append({"add":{"rule":{"family":"inet","table":table,"chain":chain,"comment":f"vm:{chain}:{index}","expr":expr}}})
    return {"nftables":commands}


async def install_policy(external,*,sealed):
    document=policy_document(external,sealed=sealed)
    process=await asyncio.create_subprocess_exec("nft","-j","-f","-",stdin=asyncio.subprocess.PIPE,stdout=asyncio.subprocess.PIPE,stderr=asyncio.subprocess.PIPE)
    await process.communicate(json.dumps(document).encode())
    if process.returncode:raise RuntimeError("VM network policy could not be installed")
    process=await asyncio.create_subprocess_exec("nft","-j","list","table","inet","chutes_vm",stdout=asyncio.subprocess.PIPE,stderr=asyncio.subprocess.PIPE)
    out,_=await process.communicate()
    if process.returncode:raise RuntimeError("VM network policy inventory unavailable")
    verify_network_policy(document,json.loads(out))
