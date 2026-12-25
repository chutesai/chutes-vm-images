"""Prod-compat wiring: the signed boot claims and their grant, the signed dispatch and the prod
launch JWT, the pull of the vms build, the prod-compat network tables, the SNI egress relay, the
runner (models loaded and checked before the container, its env and binds, the placement
statement, teardown) and the shared evidence slot (``chutes_agent.prod_compat``,
``chutes_agent.prod_compat_net``).

Nothing here touches hardware, a registry, prod or the network beyond loopback.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import inspect
import json
import os
import ssl
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import jinja2
import pytest
import yaml
from bittensor_wallet import Keypair as BittensorKeypair
from chutes_agent import native_network, prod_compat, prod_compat_net
from chutes_agent import runner as runner_mod
from chutes_agent import service as service_mod
from chutes_agent.config import AgentConfig
from chutes_agent.gpu_workload_claims import (
    GpuProdCompatClaimsV1,
    canonical_workload_gpu_claim_bytes,
    parse_exact_workload_gpu_claims,
)
from chutes_agent.prod_compat import CompatForbidden
from chutes_agent.runner import ChuteRunner
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, padding, rsa

REPO = Path(__file__).resolve().parents[2]
FIXTURES = REPO / "tests" / "fixtures"
# Test-only seeds (never a real key).
PROD_VALIDATOR = BittensorKeypair.create_from_seed("0x" + "a1" * 32).ss58_address
TD_MINER = BittensorKeypair.create_from_seed("0x" + "c3" * 32).ss58_address
OTHER = BittensorKeypair.create_from_seed("0x" + "b2" * 32).ss58_address
REVISION = "0123456789abcdef0123456789abcdef01234567"
JWT = "eyJhbGciOiJFUzI1NiJ9.eyJzdWIiOiJjb25maWctMSJ9.c2lnbmF0dXJl"
JWT_SHA256 = hashlib.sha256(JWT.encode()).hexdigest()
PROD_CONFIG_ID = "6f1e2d3c-4b5a-4968-8776-655443322110"
DIGEST = "sha256:" + "ab" * 32
VMS_REGISTRY = "vms-registry.example.org"
CODE_SHA256 = hashlib.sha256(b"chute module source").hexdigest()
BUILD_SHA256 = hashlib.sha256(b"published build manifest").hexdigest()
MANIFEST = "7e82cbf906c8d5a89293d48b8104c68c4d4e1b6cafe89647daa6f56d37528e3f"
MODEL = {"repo_id": "Qwen/Qwen4-35B-A3B-NVFP4", "revision": REVISION, "manifest_sha256": MANIFEST}
DRAFT = {"repo_id": "Qwen/Qwen4-draft", "revision": "f" * 40, "manifest_sha256": "1" * 64}
MODELS = [MODEL, DRAFT]


def _prod_compat_object(**changes):
    document = {
        "schema": "chutes.gpu-prod-compat-claims.v1",
        "version": 1,
        "prod_validator_ss58": PROD_VALIDATOR,
        "prod_miner_ss58": TD_MINER,
        "models": [dict(model) for model in MODELS],
        "code_sha256": CODE_SHA256,
        "build_manifest_sha256": BUILD_SHA256,
    }
    document.update(changes)
    return {key: value for key, value in document.items() if value is not ...}


def _chute_claims(**prod_compat_changes):
    """The frozen per-workload claims fixture as a chute (no job) with a prod_compat object."""
    claims = deepcopy(
        json.loads((FIXTURES / "gpu_workload_launch_claims_v1.json").read_text())["claims"]
    )
    identity = claims["workload_identity"]
    for name in ("job_id", "job_method"):
        identity.pop(name, None)
    identity["job_ports"] = []
    claims["prod_compat"] = _prod_compat_object(**prod_compat_changes)
    return claims


# --- the signed boot claims --------------------------------------------------------------------


def test_the_prod_compat_object_is_optional_and_signed_into_the_claims():
    plain = deepcopy(_chute_claims())
    del plain["prod_compat"]
    parsed_plain = parse_exact_workload_gpu_claims(plain)
    assert parsed_plain.prod_compat is None
    assert "prod_compat" not in parsed_plain.model_dump(mode="json", exclude_none=True, by_alias=True)
    parsed = parse_exact_workload_gpu_claims(_chute_claims())
    dump = parsed.model_dump(mode="json", exclude_none=True, by_alias=True)
    assert dump["prod_compat"] == _prod_compat_object()
    # The object is inside the canonical bytes the vms launch key signs.
    assert canonical_workload_gpu_claim_bytes(parsed) != canonical_workload_gpu_claim_bytes(
        parsed_plain
    )
    assert parsed.prod_compat.models == MODELS
    assert parsed.prod_compat.code_sha256 == CODE_SHA256
    assert parsed.prod_compat.build_manifest_sha256 == BUILD_SHA256


@pytest.mark.parametrize(
    "changes",
    [
        {"schema": "chutes.gpu-prod-compat-claims.v2"},
        {"version": 2},
        {"version": "1"},
        {"version": True},
        {"extra": 1},
        # The superseded single-model fields are not part of the claims.
        {"model_repo": "Qwen/Qwen4-35B-A3B-NVFP4", "model_revision": REVISION},
        # models, code_sha256 and build_manifest_sha256 are required and exact.
        {"models": ...},
        {"models": None},
        {"models": []},
        {"models": [MODEL] * 2},
        {"models": [MODEL, {**MODEL, "revision": "f" * 40, "manifest_sha256": "2" * 64}]},
        {"models": [DRAFT, MODEL]},
        {"models": [dict(MODEL, repo_id=f"o/m{i}") for i in range(5)]},
        {"models": [{**MODEL, "extra": 1}]},
        {"models": [{**MODEL, "revision": "main"}]},
        {"models": [{**MODEL, "repo_id": "a/b/c"}]},
        {"models": [{**MODEL, "manifest_sha256": MANIFEST.upper()}]},
        {"code_sha256": ...},
        {"code_sha256": CODE_SHA256.upper()},
        {"code_sha256": CODE_SHA256 + "\n"},
        {"build_manifest_sha256": ...},
        {"build_manifest_sha256": "ab" * 31},
        {"prod_validator_ss58": "not-an-address"},
        {"prod_miner_ss58": PROD_VALIDATOR},
        {"prod_validator_ss58": ...},
    ],
)
def test_malformed_prod_compat_claims_are_refused(changes):
    with pytest.raises(ValueError):
        parse_exact_workload_gpu_claims(_chute_claims(**changes))


def test_a_prod_compat_workload_is_never_a_job():
    claims = _chute_claims()
    claims["workload_identity"]["job_id"] = "job-1"
    with pytest.raises(ValueError, match="never a job"):
        parse_exact_workload_gpu_claims(claims)
    claims = _chute_claims()
    claims["workload_identity"]["job_ports"] = [{"port": 8888, "proto": "tcp"}]
    with pytest.raises(ValueError, match="never a job"):
        parse_exact_workload_gpu_claims(claims)
    claims = _chute_claims()
    claims["prod_compat"] = None
    with pytest.raises(ValueError):
        parse_exact_workload_gpu_claims(claims)


# --- the grant ----------------------------------------------------------------------------------


def test_prod_compat_is_granted_only_to_an_allow_listed_validator():
    claims = parse_exact_workload_gpu_claims(_chute_claims()).model_dump(
        mode="json", exclude_none=True, by_alias=True
    )
    grant = prod_compat.resolve_prod_compat(claims, {PROD_VALIDATOR, OTHER})
    assert grant == prod_compat.ProdCompatGrant(
        prod_validator_ss58=PROD_VALIDATOR,
        prod_miner_ss58=TD_MINER,
        code_sha256=CODE_SHA256,
        build_manifest_sha256=BUILD_SHA256,
        models=tuple(MODELS),
    )
    assert grant.models_list() == MODELS
    # No object: no grant, whatever the allow-list.
    assert prod_compat.resolve_prod_compat({}, {PROD_VALIDATOR}) is None
    assert prod_compat.resolve_prod_compat(None, {PROD_VALIDATOR}) is None
    # An object this image does not admit is refused, never silently ignored.
    for allowed in (set(), {OTHER}):
        with pytest.raises(CompatForbidden):
            prod_compat.resolve_prod_compat(claims, allowed)
    with pytest.raises(CompatForbidden):
        prod_compat.resolve_prod_compat(
            {"prod_compat": {**claims["prod_compat"], "version": 2}}, {PROD_VALIDATOR}
        )


def test_the_allow_list_and_prod_endpoints_are_measured_only():
    config = AgentConfig(CHUTES_API_URL="https://v/")
    assert config.prod_compat_validator_ss58s == frozenset()
    assert config.prod_compat_api_url == "https://api.chutes.ai"
    # No Hugging Face host: the agent loads the checked models, the container reads them offline.
    assert config.prod_compat_egress_hosts == ("api.chutes.ai", "proxy.chutes.ai", "registry.chutes.ai")
    assert not any(prod_compat_net.names_hugging_face(host) for host in config.prod_compat_egress_hosts)
    # The image is the vms build, so no setting names another registry or signing key.
    for name in ("prod_compat_registry", "prod_compat_root_signing_key_path",
                 "prod_compat_root_signing_key_sha256"):
        assert not hasattr(config, name), name
    configured = AgentConfig(
        CHUTES_API_URL="https://v/",
        CHUTES_PROD_COMPAT_VALIDATOR_SS58S=f" {PROD_VALIDATOR},,{OTHER} ",
    )
    assert configured.prod_compat_validator_ss58s == {PROD_VALIDATOR, OTHER}
    # The host's config volume can set none of them.
    script = (
        REPO / "ansible/guest/roles/chutes-config-volume/files/apply-config-volume.sh"
    ).read_text()
    assert "CHUTES_PROD_COMPAT" not in script
    env = (REPO / "ansible/guest/roles/chutes-agent/files/agent.env").read_text()
    assert "\nCHUTES_PROD_COMPAT_VALIDATOR_SS58S=\n" in env
    assert "\nCHUTES_PROD_COMPAT_EGRESS_HOSTS=api.chutes.ai,proxy.chutes.ai,registry.chutes.ai\n" in env
    role = REPO / "ansible/guest/roles/chutes-agent"
    for text in (env, (role / "tasks/main.yml").read_text(), (role / "defaults/main.yml").read_text()):
        for absent in ("ROOT_SIGNING_KEY", "root_signing_key", "PROD_COMPAT_REGISTRY",
                       "prod-root-signing-key", "huggingface", "hf.co"):
            assert absent not in text, absent

# --- the signed dispatch and the prod launch JWT --------------------------------------------------


def _grant(**changes):
    values = dict(
        prod_validator_ss58=PROD_VALIDATOR,
        prod_miner_ss58=TD_MINER,
        code_sha256=CODE_SHA256,
        build_manifest_sha256=BUILD_SHA256,
        models=tuple(dict(model) for model in MODELS),
    )
    values.update(changes)
    return prod_compat.ProdCompatGrant(**values)


def _payload(**changes):
    payload = {
        "prod_compat": True,
        "prod_launch_config_id": PROD_CONFIG_ID,
        "prod_launch_jwt_sha256": JWT_SHA256,
        "validator_ss58": PROD_VALIDATOR,
        "registry": VMS_REGISTRY,
        "registry_insecure": False,
        "job_ports": [],
        "ports": {"primary": 8000, "logging": 8001, "attestation": 8002},
        "code_sha256": CODE_SHA256,
        "models": [dict(model) for model in MODELS],
    }
    payload.update(changes)
    return {key: value for key, value in payload.items() if value is not ...}


def _dispatch(payload=None, data=None, grant=..., registry=VMS_REGISTRY):
    return prod_compat.signed_prod_dispatch(
        _payload() if payload is None else payload,
        {"prod_launch_jwt": JWT} if data is None else data,
        _grant() if grant is ... else grant,
        measured_registry=registry,
    )


def test_a_prod_compat_dispatch_carries_its_signed_identity():
    assert _dispatch() == {
        "prod_compat": True,
        "prod_launch_config_id": PROD_CONFIG_ID,
        "prod_launch_jwt_sha256": JWT_SHA256,
    }
    assert _dispatch(data={"prod_launch_jwt": JWT, "prod_compat": True,
                           "prod_launch_config_id": PROD_CONFIG_ID}) is not None
    # An ordinary deploy on an ordinary boot.
    assert _dispatch(payload={"validator_ss58": OTHER}, data={}, grant=None) is None


@pytest.mark.parametrize(
    ("payload", "data", "grant"),
    [
        # A prod-compat boot runs only prod-compat deploys, and the reverse.
        ({"validator_ss58": OTHER}, {}, _grant()),
        (_payload(), {"prod_launch_jwt": JWT}, None),
        ({"prod_launch_jwt_sha256": JWT_SHA256}, {}, None),
        ({}, {"prod_launch_jwt": JWT}, None),
        # The claim is a strict boolean, and the body never contradicts it.
        (_payload(prod_compat=1), {"prod_launch_jwt": JWT}, _grant()),
        (_payload(), {"prod_launch_jwt": JWT, "prod_compat": False}, _grant()),
        # The JWT must hash to the signed digest.
        (_payload(), {}, _grant()),
        (_payload(), {"prod_launch_jwt": JWT + "x"}, _grant()),
        (_payload(), {"prod_launch_jwt": "not a jwt"}, _grant()),
        (_payload(prod_launch_jwt_sha256=JWT_SHA256.upper()), {"prod_launch_jwt": JWT}, _grant()),
        (_payload(prod_launch_jwt_sha256=...), {"prod_launch_jwt": JWT}, _grant()),
        # The config id is signed and well-formed.
        (_payload(prod_launch_config_id="../x"), {"prod_launch_jwt": JWT}, _grant()),
        (_payload(prod_launch_config_id=...), {"prod_launch_jwt": JWT}, _grant()),
        (_payload(), {"prod_launch_jwt": JWT, "prod_launch_config_id": "other"}, _grant()),
        # The granted prod validator and the measured vms registry, nothing else.
        (_payload(validator_ss58=OTHER), {"prod_launch_jwt": JWT}, _grant()),
        (_payload(registry="registry.example.org"), {"prod_launch_jwt": JWT}, _grant()),
        (_payload(registry="registry.chutes.ai"), {"prod_launch_jwt": JWT}, _grant()),
        (_payload(registry_insecure=True), {"prod_launch_jwt": JWT}, _grant()),
        # The boot claims' code hash and models, exactly.
        (_payload(code_sha256=...), {"prod_launch_jwt": JWT}, _grant()),
        (_payload(code_sha256="cd" * 32), {"prod_launch_jwt": JWT}, _grant()),
        (_payload(code_sha256=CODE_SHA256.upper()), {"prod_launch_jwt": JWT}, _grant()),
        (_payload(models=...), {"prod_launch_jwt": JWT}, _grant()),
        (_payload(models=[MODEL]), {"prod_launch_jwt": JWT}, _grant()),
        (_payload(models=[DRAFT, MODEL]), {"prod_launch_jwt": JWT}, _grant()),
        (_payload(models=[{**MODEL, "manifest_sha256": "2" * 64}, DRAFT]), {"prod_launch_jwt": JWT}, _grant()),
        (_payload(), {"prod_launch_jwt": JWT}, _grant(code_sha256="cd" * 32)),
        (_payload(), {"prod_launch_jwt": JWT}, _grant(models=(MODEL,))),
        # A chute, never a job or an encrypted image.
        (_payload(job_ports=[{"port": 1, "proto": "tcp"}]), {"prod_launch_jwt": JWT}, _grant()),
        (_payload(job_id="job-1"), {"prod_launch_jwt": JWT}, _grant()),
        (_payload(image_encryption={"scheme": "x"}), {"prod_launch_jwt": JWT}, _grant()),
        # The two ports the placement table passes through.
        (_payload(ports={"primary": 9000, "logging": 8001}), {"prod_launch_jwt": JWT}, _grant()),
        (_payload(ports={"primary": 8000, "logging": 9001}), {"prod_launch_jwt": JWT}, _grant()),
        (_payload(ports=...), {"prod_launch_jwt": JWT}, _grant()),
    ],
)
def test_a_mismatched_or_malformed_prod_dispatch_is_refused(payload, data, grant):
    with pytest.raises(CompatForbidden):
        _dispatch(payload=payload, data=data, grant=grant)


def test_a_prod_dispatch_needs_a_measured_vms_registry():
    for registry in ("", None, "registry.chutes.ai"):
        with pytest.raises(CompatForbidden):
            _dispatch(registry=registry)


def test_the_jwt_check_is_exact():
    assert prod_compat.require_prod_launch_jwt(JWT, JWT_SHA256) == JWT
    for jwt, digest in (
        (JWT, hashlib.sha256((JWT + "\n").encode()).hexdigest()),
        (JWT + "\n", hashlib.sha256((JWT + "\n").encode()).hexdigest()),
        ("a.b.c" * 4000, hashlib.sha256(("a.b.c" * 4000).encode()).hexdigest()),
        (None, JWT_SHA256),
        (JWT, None),
    ):
        with pytest.raises(CompatForbidden):
            prod_compat.require_prod_launch_jwt(jwt, digest)


def _dispatch_runner(grant):
    runner = ChuteRunner.__new__(ChuteRunner)
    runner.config = SimpleNamespace(
        validator_ss58="5" + "V" * 47,
        validator_registry=VMS_REGISTRY,
    )
    runner._prod_compat = grant
    return runner


def _runner_payload(**changes):
    payload = {
        "validator_ss58": PROD_VALIDATOR,
        "registry": VMS_REGISTRY,
        "registry_insecure": False,
        "container_repository": "chutes/qwen4",
        "container_manifest_digest": DIGEST,
        "ref_str": "chute:chute",
        "ports": {"primary": 8000, "logging": 8001},
        "job_ports": [],
        "prod_compat": True,
        "prod_launch_config_id": PROD_CONFIG_ID,
        "prod_launch_jwt_sha256": JWT_SHA256,
        "code_sha256": CODE_SHA256,
        "models": [dict(model) for model in MODELS],
    }
    payload.update(changes)
    return payload


def _runner_body(payload):
    return {
        "validator": payload["validator_ss58"],
        "registry": payload["registry"],
        "registry_insecure": payload["registry_insecure"],
        "image": f"{payload['container_repository']}:latest",
        "image_digest": payload["container_manifest_digest"],
        "ref_str": payload["ref_str"],
        "ports": payload["ports"],
        "job_ports": payload["job_ports"],
        "tee": True,
        "prod_launch_jwt": JWT,
    }


def test_the_runner_takes_the_prod_validator_in_place_of_the_baked_vms_one():
    payload = _runner_payload()
    signed = _dispatch_runner(_grant())._signed_dispatch(payload, _runner_body(payload))
    assert signed["validator_ss58"] == PROD_VALIDATOR
    assert signed["prod_launch_config_id"] == PROD_CONFIG_ID
    assert signed["prod_compat"] is True
    assert "prod_launch_jwt" not in signed  # the JWT never enters the launch record
    # Not granted: refused, and the baked vms identity still binds an ordinary launch.
    with pytest.raises(RuntimeError, match="not granted"):
        _dispatch_runner(None)._signed_dispatch(payload, _runner_body(payload))
    # A dispatch whose code or models differ from the boot claims' never reaches a pull.
    for changes in ({"code_sha256": "cd" * 32}, {"models": [MODEL]}):
        changed = _runner_payload(**changes)
        with pytest.raises(RuntimeError, match="from the boot claims"):
            _dispatch_runner(_grant())._signed_dispatch(changed, _runner_body(changed))
    ordinary = _runner_payload(prod_compat=False)
    for name in ("prod_launch_config_id", "prod_launch_jwt_sha256"):
        del ordinary[name]
    body = _runner_body(ordinary)
    del body["prod_launch_jwt"]
    with pytest.raises(RuntimeError, match="measured validator identity"):
        _dispatch_runner(None)._signed_dispatch(ordinary, body)
    with pytest.raises(RuntimeError, match="only prod-compat deploys"):
        _dispatch_runner(_grant())._signed_dispatch(ordinary, body)


def test_only_an_official_chute_gets_the_kernels_maximum_of_processes():
    from chutes_guest_common.native_runtime import OFFICIAL_CHUTE_PIDS_LIMIT, PIDS_LIMIT

    payload = _runner_payload()
    official = _dispatch_runner(_grant())._signed_dispatch(payload, _runner_body(payload))
    for limit in (PIDS_LIMIT, OFFICIAL_CHUTE_PIDS_LIMIT):
        ChuteRunner._require_process_limit({"runtime": {"pids_limit": limit}}, official)
    ChuteRunner._require_process_limit({"runtime": {"pids_limit": PIDS_LIMIT}}, {})
    with pytest.raises(RuntimeError, match="only an official chute"):
        ChuteRunner._require_process_limit({"runtime": {"pids_limit": OFFICIAL_CHUTE_PIDS_LIMIT}}, {})
    source = inspect.getsource(ChuteRunner)
    assert source.index("self._signed_dispatch(payload, data)") < source.index("self._require_process_limit(")


# --- network tables -----------------------------------------------------------------------------

SUBNET = "10.89.3.0/24"
CONTAINER = "10.89.3.2"


def _compat_table(**changes):
    arguments = dict(
        sealed=False, overlay_iface="wg0", subnet=SUBNET, prod_compat=CONTAINER
    )
    arguments.update(changes)
    return native_network.network_policy(
        "chutes_egress_x", "podmanx", "a" * 64, "b" * 64,
        {"version": "native-egress-v2", "allow_external_egress": False, "workload_class": "cord"},
        **arguments,
    )


def _rules(document, chain):
    return [
        entry["add"]["rule"]["expr"]
        for entry in document["nftables"]
        if "rule" in entry.get("add", {}) and entry["add"]["rule"]["chain"] == chain
    ]


def test_the_compat_table_passes_only_8000_and_8001_to_the_container():
    document = _compat_table()
    nat = _rules(document, "compat_nat")
    dnats = [rule[-1]["dnat"] for rule in nat if "dnat" in rule[-1]]
    assert dnats == [
        {"family": "ip", "addr": CONTAINER, "port": 8000},
        {"family": "ip", "addr": CONTAINER, "port": 8001},
    ]
    redirects = [rule[-1]["redirect"]["port"] for rule in nat if "redirect" in rule[-1]]
    assert redirects == [prod_compat_net.WORKLOAD_SURFACE_PORT, prod_compat_net.EGRESS_RELAY_PORT]
    # Every redirect marks its connection; the SDK address is matched exactly.
    assert all(prod_compat_net.set_mark() in rule for rule in nat)
    assert '"10.43.50.50"' in json.dumps(nat[0]) and '8443' in json.dumps(nat[0])
    # Into the bridge: only the marked passthrough to the container's 8000/8001, then replies.
    forward = _rules(document, "forward")
    into = [rule for rule in forward if {"match": {"op": "==", "left": {"meta": {"key": "oifname"}}, "right": "podmanx"}} in rule]
    accepted_ports = [
        item["match"]["right"]
        for rule in into
        if rule[-1] == {"accept": None}
        for item in rule
        if "match" in item and item["match"]["left"] == {"payload": {"protocol": "tcp", "field": "dport"}}
    ]
    assert accepted_ports == [8000, 8001]
    # Every accept of a new flow, into the bridge or from it to a guest listener, is a marked
    # DNAT'd one; the base table checks the same (defence in depth).
    mark = prod_compat_net.has_mark()
    translated = {"match": {"op": "in", "left": {"ct": {"key": "status"}}, "right": "dnat"}}
    reply = {"match": {"op": "==", "left": {"ct": {"key": "direction"}}, "right": "reply"}}
    for chain in ("input", "forward"):
        for rule in _rules(document, chain):
            if rule[-1] != {"accept": None} or reply in rule:
                continue
            assert mark in rule and translated in rule, (chain, rule)
    replies = [rule for rule in forward if reply in rule and rule[-1] == {"accept": None}]
    from_bridge = {"match": {"op": "==", "left": {"meta": {"key": "iifname"}}, "right": "podmanx"}}
    assert [rule for rule in replies if from_bridge in rule] == [[from_bridge, reply, mark, {"accept": None}]]
    assert '"right": 8002' not in json.dumps(_rules(document, "compat_nat"))
    assert '"port": 8002' not in json.dumps(document)
    # The two phases differ only in their marker.
    sealed = _compat_table(sealed=True)
    assert document["nftables"][2:] == sealed["nftables"][2:]
    assert document["nftables"][1] != sealed["nftables"][1]


@pytest.mark.parametrize("sealed", [False, True])
def test_an_official_chute_opens_no_connection_out_of_the_guest_in_either_phase(sealed):
    """No DNS either: its hosts file names the allowed hosts, whose port 443 is the relay."""
    document = _compat_table(sealed=sealed)
    from_bridge = {"match": {"op": "==", "left": {"meta": {"key": "iifname"}}, "right": "podmanx"}}
    reply = {"match": {"op": "==", "left": {"ct": {"key": "direction"}}, "right": "reply"}}
    out = [rule for rule in _rules(document, "forward") if from_bridge in rule]
    assert [rule[-1] for rule in out if reply not in rule] == [{"drop": None}]
    assert '"right": 53' not in json.dumps(document) and "8.8.8.8" not in json.dumps(document)


def test_the_container_resolves_exactly_the_allowed_hosts_and_asks_no_dns_server():
    hosts = AgentConfig().prod_compat_egress_hosts
    assert prod_compat_net.container_host_args(hosts) == [
        "--add-host=api.chutes.ai:10.43.50.50",
        "--add-host=proxy.chutes.ai:10.43.50.50",
        "--add-host=registry.chutes.ai:10.43.50.50",
        "--dns=127.0.0.1",
    ]
    for bad in ((), ("",), ("*.chutes.ai",), ("10.0.0.1",), ("a b.chutes.ai",)):
        with pytest.raises((ValueError, prod_compat_net.EgressRefused)):
            prod_compat_net.container_host_args(bad)


def test_the_compat_table_needs_its_subnet_and_is_never_isolated():
    for changes in ({"subnet": None}, {"endpoint_isolated": True}, {"prod_compat": "10.1.1.1"}):
        with pytest.raises(ValueError):
            _compat_table(**changes)


def test_the_boot_table_sends_the_nics_8002_to_the_external_surface():
    document = prod_compat_net.boot_nat_policy()
    (rule,) = [entry["add"]["rule"] for entry in document["nftables"] if "rule" in entry.get("add", {})]
    assert rule["expr"][-1] == {"redirect": {"port": prod_compat_net.EXTERNAL_SURFACE_PORT}}
    assert prod_compat_net.set_mark() in rule["expr"]
    assert {"match": {"op": "==", "left": {"payload": {"protocol": "tcp", "field": "dport"}},
                      "right": prod_compat_net.ADVERTISED_ATTESTATION_PORT}} in rule["expr"]


@pytest.mark.asyncio
async def test_the_boot_table_is_verified_after_it_is_loaded():
    calls = []
    expected = prod_compat_net.boot_nat_policy()

    async def run(argv, input_bytes=None):
        calls.append(argv)
        if argv[:3] == ["nft", "-j", "list"]:
            listed = [
                {next(iter(entry["add"])): entry["add"][next(iter(entry["add"]))]}
                for entry in expected["nftables"] if "add" in entry
            ]
            return 0, json.dumps({"nftables": listed}), ""
        return 0, "", ""

    await prod_compat_net.install_boot_nat(run)
    assert calls[0] == ["nft", "-j", "-f", "-"]

    async def wrong(argv, input_bytes=None):
        if argv[:3] == ["nft", "-j", "list"]:
            return 0, json.dumps({"nftables": []}), ""
        return 0, "", ""

    with pytest.raises(RuntimeError):
        await prod_compat_net.install_boot_nat(wrong)


def _render_base(**overrides):
    role = REPO / "ansible/guest/roles/chutes-ingress-policy"
    defaults = yaml.safe_load((role / "defaults/main.yml").read_text())
    defaults.setdefault("storage_node", False)
    defaults.update(overrides)
    env = jinja2.Environment(
        loader=jinja2.FileSystemLoader(str(role / "templates")),
        undefined=jinja2.StrictUndefined,
        keep_trailing_newline=True,
    )
    return env.get_template("base.nft.j2").render(**defaults)


def test_the_passthrough_ports_are_the_chutes_own():
    assert prod_compat_net.PASSTHROUGH_PORTS == (
        prod_compat.PROD_PRIMARY_PORT,
        prod_compat.PROD_LOGGING_PORT,
    )


def test_the_measured_accepts_match_the_agents_mark_and_ports_and_only_the_gpu_image_has_them():
    defaults = yaml.safe_load(
        (REPO / "ansible/guest/roles/chutes-ingress-policy/defaults/main.yml").read_text()
    )
    assert defaults["chutes_ingress_prod_compat"] is False
    assert int(defaults["chutes_ingress_prod_compat_mark"], 16) == prod_compat_net.PROD_COMPAT_CT_MARK
    assert defaults["chutes_ingress_prod_compat_external_port"] == prod_compat_net.EXTERNAL_SURFACE_PORT
    assert defaults["chutes_ingress_prod_compat_workload_port"] == prod_compat_net.WORKLOAD_SURFACE_PORT
    assert defaults["chutes_ingress_prod_compat_egress_port"] == prod_compat_net.EGRESS_RELAY_PORT
    plain, compat = _render_base(), _render_base(chutes_ingress_prod_compat=True)
    assert "ct mark" not in plain
    added = [line.strip() for line in compat.splitlines() if "ct mark" in line]
    assert added == [
        'iifname != { "podman*", "cni-podman*" } ct mark 0x50434d31 ct status dnat tcp dport 18543 accept',
        'iifname { "podman*", "cni-podman*" } ct mark 0x50434d31 ct status dnat tcp dport { 18544, 18545 } accept',
        'oifname { "podman*", "cni-podman*" } ct mark 0x50434d31 ct status dnat tcp dport { 8000, 8001 } accept',
    ]
    # Removing the added lines (and their comments) gives the plain table back.
    assert [line for line in compat.splitlines() if "ct mark" not in line and "Prod-compat" not in line
            and "marked. The NIC" not in line and "container's 10.43.50.50" not in line] == plain.splitlines()
    playbook = yaml.safe_load((REPO / "ansible/guest/playbooks/gpu-tee-vm.yml").read_text())
    includes = [
        task["vars"]
        for play in playbook
        for task in play.get("tasks", []) or []
        if isinstance(task, dict)
        and task.get("ansible.builtin.include_role", {}).get("name") == "chutes-ingress-policy"
    ]
    assert includes and all(item.get("chutes_ingress_prod_compat") is True for item in includes)
    cpu = (REPO / "ansible/guest/playbooks/cpu-tee-vm.yml").read_text()
    assert "chutes_ingress_prod_compat" not in cpu


# --- the SNI egress relay -----------------------------------------------------------------------


def _client_hello(server_name):
    incoming, outgoing = ssl.MemoryBIO(), ssl.MemoryBIO()
    context = ssl.create_default_context()
    client = context.wrap_bio(incoming, outgoing, server_hostname=server_name)
    with pytest.raises(ssl.SSLWantReadError):
        client.do_handshake()
    return outgoing.read()


def test_the_client_hello_names_its_server():
    hello = _client_hello("huggingface.co")
    assert prod_compat_net.parse_client_hello_sni(hello) == "huggingface.co"
    assert prod_compat_net.parse_client_hello_sni(hello[:10]) is None
    assert prod_compat_net.parse_client_hello_sni(hello[:-1]) is None
    for bad in (b"GET / HTTP/1.1\r\n\r\n", b"\x17\x03\x03\x00\x05hello", b"\x16\x03\x03\x00\x05\x02\x00\x00\x01\x00"):
        with pytest.raises(prod_compat_net.EgressRefused):
            prod_compat_net.parse_client_hello_sni(bad)


def test_the_allow_list_matches_names_and_strict_subdomains():
    allowed = ("api.chutes.ai", "*.hf.co", "huggingface.co")
    assert prod_compat_net.host_allowed("api.chutes.ai", allowed)
    assert prod_compat_net.host_allowed("cas-bridge.xethub.hf.co", allowed)
    for host in ("hf.co", "other-hf.co", "api.chutes.ai.example.com", "chutes.ai", "xhuggingface.co"):
        assert not prod_compat_net.host_allowed(host, allowed), host
    assert prod_compat_net.normalize_host("HuggingFace.co.") == "huggingface.co"
    for bad in ("1.2.3.4", "localhost", "a..b", "-a.b", "a_b.c", "", None):
        with pytest.raises(prod_compat_net.EgressRefused):
            prod_compat_net.normalize_host(bad)


async def _upstream_server(received):
    async def handle(reader, writer):
        data = await reader.read(65536)
        received.append(data)
        writer.write(b"UPSTREAM:" + str(len(data)).encode())
        await writer.drain()
        writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    return server, server.sockets[0].getsockname()[1]


@pytest.mark.asyncio
async def test_the_relay_connects_only_allowed_names_to_their_own_public_address():
    received, resolved = [], []
    server, upstream_port = await _upstream_server(received)

    async def resolver(host, port):
        resolved.append((host, port))
        return ["10.0.0.9", "93.184.216.34"] if host != "private.chutes.ai" else ["10.0.0.9"]

    async def connector(address, port):
        assert (address, port) == ("93.184.216.34", 443)
        return await asyncio.open_connection("127.0.0.1", upstream_port)

    relay = prod_compat_net.EgressRelay(
        ("api.chutes.ai", "*.chutes.ai"), "127.0.0.1", resolver=resolver, connector=connector
    )
    port = await relay.start("127.0.0.1", 0)

    async def attempt(name):
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        hello = _client_hello(name)
        writer.write(hello)
        await writer.drain()
        answer = await asyncio.wait_for(reader.read(), 5)
        writer.close()
        return hello, answer

    try:
        hello, answer = await attempt("api.chutes.ai")
        assert answer == b"UPSTREAM:" + str(len(hello)).encode()
        assert received == [hello]
        for name in ("example.com", "private.chutes.ai", "huggingface.co", "cas-bridge.xethub.hf.co"):
            _hello, answer = await attempt(name)
            assert answer == b""
        assert received == [hello]
        assert ("example.com", 443) not in resolved
    finally:
        await relay.close()
        server.close()
        await server.wait_closed()


@pytest.mark.asyncio
async def test_the_relay_answers_only_the_placement_container():
    relay = prod_compat_net.EgressRelay(("api.chutes.ai",), "10.89.3.2")
    reader = asyncio.StreamReader()
    with pytest.raises(prod_compat_net.EgressRefused):
        await relay.admitted_host(reader, ("127.0.0.1", 5000))
    with pytest.raises(ValueError):
        prod_compat_net.EgressRelay((), "10.89.3.2")


@pytest.mark.parametrize(
    "hosts",
    [
        ("api.chutes.ai", "huggingface.co"),
        ("hf.co",),
        ("*.hf.co",),
        ("*.huggingface.co",),
        ("cas-bridge.xethub.hf.co",),
        ("cdn-lfs-us-1.hf.co",),
        ("HuggingFace.co.",),
        ("*.xethub.hf.co",),
    ],
)
def test_the_container_relay_never_admits_a_hugging_face_host(hosts):
    with pytest.raises(ValueError, match="Hugging Face"):
        prod_compat_net.EgressRelay(hosts, "10.89.3.2")
    for host in ("api.chutes.ai", "*.chutes.ai", "proxy.chutes.ai", "hf.com", "nothf.co.uk"):
        assert not prod_compat_net.names_hugging_face(host), host


# --- the runner ---------------------------------------------------------------------------------


def _compat_runner(tmp_path, grant=..., **config):
    runner = ChuteRunner.__new__(ChuteRunner)
    values = dict(
        prod_compat_api_url="https://api.chutes.ai",
        prod_compat_egress_hosts=("api.chutes.ai",),
        prod_compat_validator_ss58s=frozenset({PROD_VALIDATOR}),
        validator_registry=VMS_REGISTRY,
        cert_path=str(tmp_path / "server.crt"),
        external_host="203.0.113.7",
        external_ports={"primary": 31000, "logging": 31001, "attestation": 31002},
    )
    values.update(config)
    runner.config = SimpleNamespace(**values)
    runner.server_id = "vm-1"
    runner.podman = "podman"
    runner._prod_compat = _grant() if grant is ... else grant
    runner._prod_compat_boot = None
    runner._prod_compat_sites = {}
    runner._runtime = {}
    runner._native_logs = {}
    runner._model_views = {}
    runner._gpu_cdi_devices = ["nvidia.com/gpu=GPU-0a1b2c3d-0000-4000-8000-000000000001"]
    runner._gpu_claims = None
    runner.prod_compat_root = tmp_path / "prod-compat"
    return runner


class _View:
    """A loaded model view as ``model_images.ModelView`` presents it to the runner."""

    def __init__(self, models):
        self.models = [dict(model) for model in models]
        self.torn_down = 0

    def env(self):
        from chutes_agent import model_check

        return {
            "CHUTES_MODEL_MANIFESTS": model_check.models_json(self.models),
            "HF_HUB_OFFLINE": "1",
            "HF_HOME": "/cache",
        }

    def bind_args(self):
        return ["-v", "/scratch/models/x/hub/blobs:/cache/hub/m/blobs:ro,nosuid,nodev,noexec"]

    async def teardown(self):
        self.torn_down += 1
        return True


def _compat_service(runner):
    """A bound placement on a compat service with fake backends (no hardware)."""
    identity = prod_compat.generate_compat_identity(
        reserved_spki_sha256s={hashlib.sha256(b"vms").hexdigest()}
    )

    async def never(*_args, **_kwargs):
        raise AssertionError("no evidence expected")

    service = prod_compat.CompatService(
        prod_compat.CompatSettings(
            identity=identity,
            allowed_validator_ss58=PROD_VALIDATOR,
            assigned_gpu_uuids=("GPU-0a1b2c3d-0000-4000-8000-000000000001",),
            reserved_spki_sha256s=frozenset({hashlib.sha256(b"vms").hexdigest()}),
            evidence_name="vm-1",
            external_host="203.0.113.7",
            attestation_port=31002,
        ),
        prod_compat.CompatBackends(
            quote=never, evidence=never, devices=never, forward=never,
            gate=prod_compat.EvidenceGate(),
        ),
    )
    service.bind_placement(prod_compat.Placement(deployment_id=PROD_CONFIG_ID, container_address="10.89.3.2"))
    runner._prod_compat_boot = {"service": service}
    return service


def _container_harness(tmp_path, monkeypatch, runner, *, fail=None):
    calls, env_files, seen = [], {}, {}

    async def fake_run(argv, env=None, input_bytes=None):
        calls.append(list(argv))
        if "create" in argv:
            seen["facts_at_create"] = runner._prod_compat_boot["service"].facts
            for index, item in enumerate(argv):
                if item == "--env-file":
                    env_files[argv[index + 1]] = Path(argv[index + 1]).read_text()
            if fail == "create":
                return 125, "", "create failed"
        if argv[1:2] == ["inspect"]:
            return 0, json.dumps([{"State": {"Running": False}}]), ""
        if argv[1:2] == ["start"]:
            seen["facts_at_start"] = runner._prod_compat_boot["service"].facts
        return 0, "", ""

    class Resource:
        def bind_writable_layer(self, row):
            pass

    class Collector:
        def __init__(self, resource, config, shipping_allowed):
            self.shipping_allowed = shipping_allowed

        def start(self):
            pass

    import chutes_agent.native_logs as native_logs

    monkeypatch.setattr(runner_mod, "_run", fake_run)
    monkeypatch.setattr(native_logs, "NativeLogCollector", Collector)
    runner._runtime["cfg-1"] = Resource()
    key_env = tmp_path / "delegations" / "cfg-1.key.env"
    key_env.parent.mkdir(exist_ok=True)
    key_env.write_text("CHUTES_TEE_TLS_KEY=secret-leaf\n")
    return calls, env_files, seen, key_env


def _compat_launch(**changes):
    launch = {
        "prod_compat": True,
        "prod_launch_config_id": PROD_CONFIG_ID,
        "prod_launch_jwt_sha256": JWT_SHA256,
        "ref_str": "chute:chute",
        "validator_ss58": PROD_VALIDATOR,
        "chute_id": "0f9e8d7c-6b5a-4938-8271-605f4e3d2c1b",
        "code_sha256": CODE_SHA256,
        "models": [dict(model) for model in MODELS],
    }
    launch.update(changes)
    return launch


async def _run_container(runner, launch, key_env, jwt=JWT):
    await runner._run_prod_compat_container(
        {"prod_launch_jwt": jwt}, launch=launch, config_id="cfg-1", container="chute-cfg-1",
        cmd=["podman", "create"], api_url="https://api.chutes.ai", external_host="203.0.113.7",
        adv_primary=31000, adv_logging=31001, digest_ref=f"{VMS_REGISTRY}/chutes/qwen4@" + DIGEST,
        key_env_file=key_env,
    )


@pytest.mark.asyncio
async def test_the_prod_container_runs_as_a_miners_pod_would(tmp_path, monkeypatch):
    runner = _compat_runner(tmp_path)
    service = _compat_service(runner)
    runner._model_views["cfg-1"] = _View(MODELS)
    calls, env_files, seen, key_env = _container_harness(tmp_path, monkeypatch, runner)
    launch = _compat_launch()
    await _run_container(runner, launch, key_env)
    create = calls[0]
    assert create[-10:] == [
        f"{VMS_REGISTRY}/chutes/qwen4@" + DIGEST, "chutes", "run", "chute:chute",
        "--port", "8000", "--miner-ss58", TD_MINER, "--validator-ss58", PROD_VALIDATOR,
    ]
    assert "CHUTES_API_URL=https://api.chutes.ai" in create
    assert "CHUTES_PORT_PRIMARY=31000" in create and "CHUTES_EXTERNAL_HOST=203.0.113.7" in create
    # The chute's production launch protocol.
    assert "CHUTES_PROD_COMPAT=1" in create
    # NCCL as in the pod: loopback bootstrap, no network adapter; GPU to GPU over NVLink stays on.
    for item in ("NCCL_SOCKET_IFNAME=lo", "NCCL_SOCKET_FAMILY=AF_INET", "NCCL_IB_DISABLE=1"):
        assert create[create.index(item) - 1] == "-e"
    assert not any(item.startswith("NCCL_P2P_DISABLE=") for item in create)
    # The signed code hash and the checked models, offline: the chute reads only the binds.
    assert f"CHUTES_CODE_SHA256={CODE_SHA256}" in create
    assert "HF_HUB_OFFLINE=1" in create and "HF_HOME=/cache" in create
    manifests = next(item for item in create if item.startswith("CHUTES_MODEL_MANIFESTS="))
    assert json.loads(manifests.split("=", 1)[1]) == MODELS
    for absent in ("CHUTES_TEE_TLS_CERT", "CHUTES_API_CA_B64", "CHUTES_CONTROL_SOCKET", "HF_TOKEN",
                   "HUGGING_FACE_HUB_TOKEN"):
        assert not any(item.startswith(absent + "=") for item in create), absent
    # Only the launch env-file, carrying the prod JWT; never the vms leaf key file.
    assert list(env_files.values()) == [f"CHUTES_LAUNCH_JWT={JWT}\n"]
    assert str(key_env) not in create
    assert ["podman", "start", "chute-cfg-1"] in calls
    assert runner._native_logs["cfg-1"].shipping_allowed is False
    # The placement is stated once the container exists, before it starts, from the verified
    # placement: the signed config, chute, digest, code and models, the boot claims' build.
    assert seen["facts_at_create"] is None
    assert seen["facts_at_start"] == prod_compat.PlacementFacts(
        deployment_id=PROD_CONFIG_ID,
        chute_id=launch["chute_id"],
        image_digest=DIGEST,
        code_sha256=CODE_SHA256,
        build_manifest_sha256=BUILD_SHA256,
        models=tuple(MODELS),
    )
    statement = service.placement_statement("ab" * 32)
    assert statement["models"] == MODELS and statement["models_checked"] is True
    # A JWT that is not the signed one never reaches podman.
    calls.clear()
    with pytest.raises(CompatForbidden):
        await _run_container(runner, launch, key_env, jwt=JWT + "x")
    assert calls == []


@pytest.mark.asyncio
async def test_the_statement_names_the_verified_launchs_models_never_the_bodys(tmp_path, monkeypatch):
    runner = _compat_runner(tmp_path)
    service = _compat_service(runner)
    runner._model_views["cfg-1"] = _View(MODELS)
    calls, _env_files, seen, key_env = _container_harness(tmp_path, monkeypatch, runner)
    launch = _compat_launch()
    await runner._run_prod_compat_container(
        {"prod_launch_jwt": JWT, "models": [MODEL], "code_sha256": "cd" * 32, "HF_TOKEN": "x",
         "chute_id": "other", "image_digest": "sha256:" + "cd" * 32},
        launch=launch, config_id="cfg-1", container="chute-cfg-1", cmd=["podman", "create"],
        api_url="https://api.chutes.ai", external_host="203.0.113.7", adv_primary=31000,
        adv_logging=31001, digest_ref=f"{VMS_REGISTRY}/chutes/qwen4@" + DIGEST, key_env_file=key_env,
    )
    facts = service.facts
    assert facts.models == tuple(MODELS) and facts.code_sha256 == CODE_SHA256
    assert facts.chute_id == launch["chute_id"] and facts.image_digest == DIGEST
    # The container's code hash is the signed one too, and no body field reaches its env.
    create = calls[0]
    assert [item for item in create if item.startswith("CHUTES_CODE_SHA256=")] == [
        f"CHUTES_CODE_SHA256={CODE_SHA256}"
    ]
    assert not any(item.startswith("HF_TOKEN=") for item in create)


@pytest.mark.asyncio
async def test_no_container_and_no_statement_without_checked_models(tmp_path, monkeypatch):
    runner = _compat_runner(tmp_path)
    service = _compat_service(runner)
    calls, _env_files, _seen, key_env = _container_harness(tmp_path, monkeypatch, runner)
    # No loaded view: the declared models were never checked.
    with pytest.raises(RuntimeError, match="not loaded and checked"):
        await _run_container(runner, _compat_launch(), key_env)
    assert calls == [] and service.facts is None
    # A launch without a signed code hash never starts on a prod-compat boot.
    runner._model_views["cfg-1"] = _View(MODELS)
    with pytest.raises(RuntimeError, match="code_sha256"):
        await _run_container(runner, _compat_launch(code_sha256=None), key_env)
    assert calls == [] and service.facts is None
    # The statement itself is never set for a placement whose models were not checked.
    runner._model_views.clear()
    with pytest.raises(RuntimeError, match="not checked"):
        runner._state_prod_compat_placement(
            "cfg-1", _compat_launch(), runner._prod_compat, f"{VMS_REGISTRY}/chutes/qwen4@" + DIGEST
        )
    assert service.facts is None
    runner._model_views["cfg-1"] = _View(MODELS)
    # podman create fails: nothing is stated.
    calls, _env_files, _seen, key_env = _container_harness(tmp_path, monkeypatch, runner, fail="create")
    with pytest.raises(Exception):
        await _run_container(runner, _compat_launch(), key_env)
    assert service.facts is None


def test_a_prod_compat_placement_checks_the_boot_claims_models(tmp_path):
    runner = _compat_runner(tmp_path)
    # The signed dispatch repeats them; even a launch record naming others never replaces them.
    assert runner._declared_models(_compat_launch(models=[MODEL])) == MODELS
    assert runner._declared_models({"models": [DRAFT]}) == [DRAFT]
    assert runner._declared_models({}) == []
    with pytest.raises(RuntimeError, match="not granted"):
        _compat_runner(tmp_path, grant=None)._declared_models(_compat_launch())


@pytest.mark.asyncio
async def test_models_load_before_the_container_from_the_right_source(tmp_path, monkeypatch):
    from chutes_agent import model_images

    loads = []

    class Resource:
        root = tmp_path / "placement"
        policy = {"scratch": {"cache_bytes": 7 * 1024**3}}
        workload_identity = SimpleNamespace(owner=lambda: (os.getuid(), os.getgid()))

        def model_scratch(self):
            directory = self.root / "models"
            directory.mkdir(parents=True, exist_ok=True)
            return directory

    view = _View(MODELS)
    prepared = []
    view.prepare_cache = lambda cache, owner: prepared.append((cache, owner))

    async def load_models(**kwargs):
        loads.append(kwargs)
        return view

    monkeypatch.setattr(model_images, "load_models", load_models)
    monkeypatch.setattr(model_images.ValidatorClient, "from_config", classmethod(lambda cls, config: "validator"))
    runner = _compat_runner(tmp_path)
    runner._gpu_claims = {"schema": "chutes.gpu-workload-launch-claims.v1", "lease_id": "lease-1",
                          "host_id": "host-1"}
    monkeypatch.setattr(runner_mod, "_is_workload_claims", lambda claims: claims is not None)
    runner._runtime["cfg-1"] = Resource()
    # A lease id anywhere in the launch record is never the one used: the signed boot claims'.
    launch = {**_compat_launch(models=[MODEL]), "lease_id": "body-lease"}
    assert await runner._load_models("cfg-1", launch) is view
    (kwargs,) = loads
    assert kwargs["models"] == MODELS  # the boot claims'
    assert kwargs["config_id"] == "cfg-1" and kwargs["max_bytes"] == 7 * 1024**3
    assert isinstance(kwargs["source"], model_images.CapabilitySource)
    assert kwargs["source"].lease_id == "lease-1"
    # A prod-compat lease asks the prod chute route, never the native one.
    assert kwargs["source"].path == "/storage/prod_chute/capability"
    assert runner._model_views["cfg-1"] is view
    assert prepared == [(Resource.root / "cache", (os.getuid(), os.getgid()))]
    # A native launch: its signed models, under capabilities from the native lease route.
    loads.clear()
    native = _compat_runner(tmp_path, grant=None)
    native._gpu_claims = runner._gpu_claims
    native._runtime["cfg-1"] = Resource()
    await native._load_models("cfg-1", {"models": [DRAFT], "lease_id": "body-lease"})
    assert loads[0]["models"] == [DRAFT]
    assert isinstance(loads[0]["source"], model_images.CapabilitySource)
    assert loads[0]["source"].path == "/storage/gpu_lease/capability"
    assert loads[0]["source"].lease_id == "lease-1"
    # A launch that is not on a per-workload GPU lease never loads models.
    native._gpu_claims = None
    monkeypatch.setattr(runner_mod, "_is_workload_claims", lambda claims: False)
    with pytest.raises(RuntimeError, match="GPU workload TD"):
        await native._load_models("cfg-1", {"models": [DRAFT]})
    native._gpu_claims = runner._gpu_claims
    monkeypatch.setattr(runner_mod, "_is_workload_claims", lambda claims: claims is not None)
    # No declared model: nothing loads.
    loads.clear()
    assert await native._load_models("cfg-2", {}) is None and loads == []
    # A refusal fails the deploy.

    async def refuse(**kwargs):
        raise model_images.ModelImageRefused("model x refused")

    monkeypatch.setattr(model_images, "load_models", refuse)
    runner._runtime["cfg-3"] = Resource()
    with pytest.raises(RuntimeError, match="model load refused"):
        await runner._load_models("cfg-3", _compat_launch())
    assert "cfg-3" not in runner._model_views
    from chutes_agent import model_check

    async def check_refuses(**kwargs):
        raise model_check.ModelCheckRefused("model x refused: model_mismatch")

    monkeypatch.setattr(model_images, "load_models", check_refuses)
    with pytest.raises(RuntimeError, match="model check refused"):
        await runner._load_models("cfg-3", _compat_launch())
    native._runtime["cfg-3"] = Resource()
    with pytest.raises(RuntimeError, match="model check refused"):
        await native._load_models("cfg-3", {"models": [DRAFT]})
    assert "cfg-3" not in runner._model_views and "cfg-3" not in native._model_views


@pytest.mark.asyncio
async def test_teardown_unmounts_before_the_scratch_goes(tmp_path, monkeypatch):
    from chutes_agent import model_images

    runner = _compat_runner(tmp_path)
    view = _View(MODELS)
    runner._model_views["cfg-1"] = view
    abandoned = []

    async def teardown_abandoned(root, run):
        abandoned.append(root)
        return True

    monkeypatch.setattr(model_images, "teardown_abandoned", teardown_abandoned)
    resource = SimpleNamespace(root=tmp_path / "placement")
    assert await runner._teardown_models("cfg-1", resource) is True
    assert view.torn_down == 1 and "cfg-1" not in runner._model_views
    assert abandoned == [tmp_path / "placement" / "models"]

    async def stuck(root, run):
        return False

    monkeypatch.setattr(model_images, "teardown_abandoned", stuck)
    assert await runner._teardown_models("cfg-1", resource) is False
    stop = inspect.getsource(ChuteRunner._stop_locked)
    assert stop.index("_teardown_models(config_id, resource)") < stop.index("shutil.rmtree, resource.root")
    assert stop.index('"rm", "-f"') < stop.index("_teardown_models(")
    residue = inspect.getsource(ChuteRunner._prove_no_residue)
    assert "model_images.open_devices()" in residue


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "claims, mode, switches",
    [
        ({}, "none", 0),
        ({"expected_guest_nvswitch_slots": [f"0000:c{i}:00.0" for i in range(1, 5)]}, "protected-pcie", 4),
    ],
)
async def test_the_boot_surface_starts_only_when_granted(tmp_path, monkeypatch, claims, mode, switches):
    from cryptography import x509
    from cryptography.x509.oid import NameOID
    from datetime import datetime, timedelta, timezone

    assert await _compat_runner(tmp_path, grant=None).start_prod_compat() is False
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "vms")])
    now = datetime.now(timezone.utc)
    cert = (
        x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
        .serial_number(1).not_valid_before(now).not_valid_after(now + timedelta(days=1))
        .sign(key, hashes.SHA256())
    )
    (tmp_path / "server.crt").write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    runner = _compat_runner(tmp_path)
    runner._gpu_claims = {"gpu_uuids": ["GPU-0a1b2c3d-0000-4000-8000-000000000001"], **claims}
    tables, asked = [], []
    default_evidence = prod_compat.default_evidence

    def evidence(name, **kwargs):
        asked.append(kwargs)
        return default_evidence(name, **kwargs)

    monkeypatch.setattr(prod_compat, "default_evidence", evidence)

    async def install(run):
        tables.append("installed")

    async def remove(run):
        tables.append("removed")

    monkeypatch.setattr(prod_compat_net, "install_boot_nat", install)
    monkeypatch.setattr(prod_compat_net, "remove_boot_nat", remove)
    monkeypatch.setattr(prod_compat_net, "EXTERNAL_SURFACE_PORT", 0)
    assert await runner.start_prod_compat() is True
    boot = runner._prod_compat_boot
    compat = x509.load_pem_x509_certificate((tmp_path / "prod-compat/identity/compat.crt").read_bytes())
    key = prod_compat.spki_sha256(compat)
    assert boot["service"].settings.purpose == f"vms_td_attest:203.0.113.7:31002:{key}"
    assert boot["service"].settings.allowed_validator_ss58 == PROD_VALIDATOR
    # The switches of the signed claims: what is collected, and what an answer has to cover.
    assert boot["service"].settings.nvswitch_count == switches
    assert asked == [{"multi_gpu_mode": mode, "nvswitch_count": switches}]
    assert (tmp_path / "prod-compat" / "identity" / "compat.key").stat().st_mode & 0o777 == 0o600
    await runner.stop_prod_compat()
    assert tables == ["installed", "removed"] and runner._prod_compat_boot is None


def test_a_boot_claiming_prod_compat_this_image_does_not_admit_refuses(tmp_path):
    runner = _compat_runner(tmp_path, prod_compat_validator_ss58s=frozenset())
    runner._gpu_claims = parse_exact_workload_gpu_claims(_chute_claims()).model_dump(
        mode="json", exclude_none=True, by_alias=True
    )
    with pytest.raises(RuntimeError, match="prod-compat boot refused"):
        runner._resolve_prod_compat()
    runner.config.prod_compat_validator_ss58s = frozenset({PROD_VALIDATOR})
    assert runner._resolve_prod_compat().prod_miner_ss58 == TD_MINER


def test_the_external_surface_starts_before_the_control_channel():
    source = inspect.getsource(service_mod._run)
    assert source.index("await runner.start_prod_compat()") < source.index("channel = AgentChannel(")
    fenced = inspect.getsource(ChuteRunner._deploy_fenced)
    # The vms build is pulled like a vms-native image (the registry proxy and the measured vms
    # cosign key); the models are loaded and checked after the image is verified and before
    # anything else; a failure tears them down.
    assert not hasattr(ChuteRunner, "_prod_compat_pull")
    pull = fenced[fenced.index('encryption = launch.get("image_encryption")'):fenced.index("_cosign_verify(")]
    assert "if compat" not in pull and "_prod_compat_pull" not in fenced
    assert fenced.index("RegistrySigningProxy(") < fenced.index("_cosign_verify(")
    assert fenced.index("_cosign_verify(") < fenced.index("_load_models(config_id, launch)")
    # The read-only model binds after the /cache bind; no ingress gate for a prod-compat launch.
    assert fenced.index("_load_models(config_id, launch)") < fenced.index("container_args()")
    assert fenced.index("container_args()") < fenced.index("model_view.bind_args()")
    assert fenced.index("model_view.bind_args()") < fenced.index("_run_workload_container(")
    assert fenced.index("_start_prod_compat_placement(") < fenced.index("relay.start_gate(")
    # A failed deploy whose container never existed tears the model images down.
    abandon = inspect.getsource(ChuteRunner._abandon_placement)
    assert abandon.index("if rc != 1:") < abandon.index("_teardown_models(")
    container = inspect.getsource(ChuteRunner._run_prod_compat_container)
    assert container.index("bind_writable_layer") < container.index("_state_prod_compat_placement(")
    assert container.index("_state_prod_compat_placement(") < container.index('"start", container')


# --- one evidence slot ------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_compat_and_agent_collections_share_one_slot(monkeypatch):
    from chutes_agent import registration
    from chutes_guest_services.providers import nvtrust

    monkeypatch.setattr(prod_compat, "_SHARED_GATE", prod_compat.EvidenceGate(queue_timeout=5))
    state = {"active": 0, "max": 0}

    async def hold():
        state["active"] += 1
        state["max"] = max(state["max"], state["active"])
        await asyncio.sleep(0.05)
        state["active"] -= 1

    class Provider:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        async def get_evidence(self, name, nonce, gpu_ids=None, **kwargs):
            await hold()
            return json.dumps([{"certificate": "x"} for _ in gpu_ids])

    monkeypatch.setattr(nvtrust, "NvEvidenceProvider", Provider)
    gate = prod_compat.shared_evidence_gate()

    async def compat_collection():
        async with gate.slot():
            await hold()

    await asyncio.gather(
        compat_collection(),
        registration._gpu_evidence("vm-1", "ab" * 32, ["GPU-1"]),
        compat_collection(),
        registration._gpu_evidence("vm-1", "cd" * 32, ["GPU-1"]),
    )
    assert state["max"] == 1


@pytest.mark.asyncio
async def test_the_provider_asks_the_collector_for_prods_mode(monkeypatch):
    from chutes_guest_services.exceptions import NvTrustException
    from chutes_guest_services.providers import nvtrust

    seen = []

    async def last_line(self, argv, timeout):
        seen.append(argv)
        return json.dumps([{"certificate": "x", "evidence": "y"}])

    monkeypatch.setattr(nvtrust.NvEvidenceProvider, "_last_output_line", last_line)
    monkeypatch.setattr(nvtrust.NvEvidenceProvider, "_filter_evidence", lambda self, raw, ids: raw)
    provider = nvtrust.NvEvidenceProvider()
    await provider.get_evidence("vm", "ab" * 32, ["GPU-1"], ppcie_mode_off=True)
    await provider.get_evidence("vm", "ab" * 32, ["GPU-1"])
    assert seen[0][-1] == "--ppcie-mode-off" and "--ppcie-mode-off" not in seen[1]
    for kwargs in ({"multi_gpu_mode": "nvle", "ppcie_mode_off": True},
                   {"multi_gpu_mode": "protected-pcie", "nvswitch_count": 4, "ppcie_mode_off": True},
                   {"ppcie_mode_off": 1}):
        with pytest.raises(NvTrustException):
            await provider.get_evidence("vm", "ab" * 32, ["GPU-1"], **kwargs)
