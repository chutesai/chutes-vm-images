"""The runner plan for provider
``chutes`` names five hosts, each on 443, so the runner VM fetches Chutes' measurement list, the
evidence and the listing, NVIDIA's GPU verdict and Intel's collateral itself. Only a runner's plan
changes: ``PROVIDER_HOSTS`` and the openrouter and oracle plans keep their bytes, and the
console, agent and grader roles are never held to the runner plans.

Covered here: the plan (``runner_plan``), its rule (``_runner_plan_ok``) through session v2 and
the runner branch of ``_v3_egress_ok`` (sessions v3 and v4), sandboxd's start check
(``payload.RUNNER_PLANS``), the plan grammar and the broker's matcher on every sandbox inventory's
platform endpoints, and where the runner-only names are reached from. Function-based tests.
"""

from __future__ import annotations

import ast
import copy
import json
from pathlib import Path

import pytest
import yaml
from chutes_sandbox import payload as start_payload
from chutes_sandbox.errors import BodyInvalid
from chutes_sandbox_common import sandbox_egress_plan as plans
from chutes_sandbox_common import sandbox_session as ss

from .fakes import START_V4, FakeTD

REPO = Path(__file__).resolve().parents[3]
FIXTURES = REPO / "tests" / "fixtures"
GUEST = REPO / "ansible" / "guest"
MODULE = REPO / "src/chutes-sandbox-common/chutes_sandbox_common/sandbox_session.py"
PAYLOAD = REPO / "src/chutes-sandbox/chutes_sandbox/payload.py"
SESSIONS_V2 = {
    item["name"]: item
    for item in json.loads((FIXTURES / "sandbox_session_v2_runner.json").read_text())[
        "sessions"
    ]
}
SESSIONS_V3 = {
    item["name"]: item
    for item in json.loads((FIXTURES / "sandbox_session_v3.json").read_text())[
        "sessions"
    ]
}
SESSIONS_V4 = {
    item["name"]: item
    for item in json.loads((FIXTURES / "sandbox_session_v4.json").read_text())[
        "sessions"
    ]
}

CHUTES_HOSTS = [
    "api.chutes.ai",
    "api.trustedservices.intel.com",
    "certificates.trustedservices.intel.com",
    "llm.chutes.ai",
    "nras.attestation.nvidia.com",
]
SCHEMA = "chutes.sandbox-egress-plan.v1"


def _plan(allow: list) -> dict:
    return {"schema": SCHEMA, "setup": None, "agent": {"allow": allow}, "grading": None}


CHUTES_PLAN = _plan([{"host": host, "ports": [443]} for host in CHUTES_HOSTS])
# The earlier plans: openrouter's and the oracle's are unchanged; the one-host chutes plan is
# refused (no compatibility for development runs).
OPENROUTER_PLAN = _plan([{"host": "openrouter.ai", "ports": [443]}])
ORACLE_PLAN = _plan([])
# A QA run whose judge is on the other provider reaches both providers' hosts.
DUAL_PLAN = _plan(
    [{"host": host, "ports": [443]} for host in sorted([*CHUTES_HOSTS, "openrouter.ai"])]
)
ONE_HOST_CHUTES_PLAN = _plan([{"host": "llm.chutes.ai", "ports": [443]}])
# The canonical sha256 of each runner plan (a runner session's ``plan_sha256``). At 920e4233 the
# chutes plan's was 03bbe6cff5f0f78d5dd9961d5d237d894a705bb1e232488e5b70f2801807b3c0; the
# openrouter and oracle digests are unchanged.
PLAN_SHA256 = {
    "chutes": "77f687606f4315847f4ce3602597527195619146c7031b2c2a923e7be9318782",
    "openrouter": "89ed78a43a464a3756d99470cf56d352bfe87b9e764e51801ec52bf1efbdea40",
    None: "dc3abe2bb0714eaaa47b20e65a7d23443941c474340a9c50ab21481e2fbdc3f4",
}
ONE_HOST_CHUTES_PLAN_SHA256 = (
    "03bbe6cff5f0f78d5dd9961d5d237d894a705bb1e232488e5b70f2801807b3c0"
)


def _rules(hosts, ports=(443,)) -> list:
    return [{"host": host, "ports": list(ports)} for host in hosts]


def _with_chutes_rule(index: int, **changes) -> dict:
    plan = copy.deepcopy(CHUTES_PLAN)
    plan["agent"]["allow"][index].update(changes)
    return plan


# Every runner plan the rule refuses, by name: each passes the plan grammar or fails it, but none
# is ``runner_plan(p)`` for a provider or None.
REFUSED = {
    "one_host_chutes": ONE_HOST_CHUTES_PLAN,
    "chutes_hosts_unsorted": _plan(_rules(reversed(CHUTES_HOSTS))),
    "chutes_hosts_rotated": _plan(_rules(CHUTES_HOSTS[1:] + CHUTES_HOSTS[:1])),
    "chutes_without_api": _plan(_rules(CHUTES_HOSTS[1:])),
    "chutes_without_nras": _plan(_rules(CHUTES_HOSTS[:-1])),
    "chutes_without_intel_crl": _plan(
        _rules([h for h in CHUTES_HOSTS if not h.startswith("certificates.")])
    ),
    "chutes_and_pypi": _plan(_rules(CHUTES_HOSTS + ["pypi.org"])),
    # The sorted union of both providers' hosts is the dual-provider plan (accepted;
    # which run may carry it is ``runner_plan_refusal``'s); any other order or subset is refused.
    "openrouter_before_chutes": _plan(_rules(["openrouter.ai"] + CHUTES_HOSTS)),
    "chutes_and_openrouter_without_nras": _plan(
        _rules(sorted(CHUTES_HOSTS[:-1] + ["openrouter.ai"]))
    ),
    "chutes_host_twice": _plan(_rules(CHUTES_HOSTS + ["nras.attestation.nvidia.com"])),
    "chutes_port_80": _with_chutes_rule(1, ports=[80]),
    "chutes_ports_443_and_80": _with_chutes_rule(0, ports=[443, 80]),
    "chutes_ports_omitted": _plan(
        [{"host": host} for host in CHUTES_HOSTS]  # [443] by default in matching only
    ),
    "chutes_port_float": _with_chutes_rule(2, ports=[443.0]),
    "chutes_port_bool": _with_chutes_rule(3, ports=[True]),
    "chutes_port_string": _with_chutes_rule(4, ports=["443"]),
    "chutes_ports_int": _with_chutes_rule(0, ports=443),
    "chutes_host_upper_case": _with_chutes_rule(0, host="API.chutes.ai"),
    "chutes_host_trailing_dot": _with_chutes_rule(3, host="llm.chutes.ai."),
    "chutes_wildcard": _plan(_rules(["*.chutes.ai"] + CHUTES_HOSTS[1:])),
    "any_host": _plan(_rules(["*"])),
    "chutes_rule_extra_key": _with_chutes_rule(0, phase="agent"),
    "chutes_rules_as_mapping": _plan({"api.chutes.ai": [443]}),
    "chutes_rule_as_list": _plan([["api.chutes.ai", [443]]]),
    "allow_null": _plan(None),
    "openrouter_and_api": _plan(_rules(["api.chutes.ai", "openrouter.ai"])),
    "openrouter_port_80": _plan(_rules(["openrouter.ai"], ports=(80,))),
    "chutes_with_setup": {**CHUTES_PLAN, "setup": {"allow": []}},
    "chutes_with_grading": {**CHUTES_PLAN, "grading": {"allow": []}},
    "chutes_other_schema": {**CHUTES_PLAN, "schema": "chutes.sandbox-egress-plan.v2"},
    "chutes_extra_key": {**CHUTES_PLAN, "note": None},
    "chutes_agent_extra_key": {
        **CHUTES_PLAN,
        "agent": {**CHUTES_PLAN["agent"], "deny": []},
    },
}


def _vars(inventory: Path) -> dict:
    return yaml.safe_load(inventory.read_text("utf-8"))["all"]["vars"]


def _platform(inventory: Path) -> dict:
    vars_ = _vars(inventory)
    return plans.platform_endpoints_document(
        vars_["sandbox_platform_endpoint_names"],
        vars_["sandbox_platform_endpoint_cidrs"],
    )


# The sandbox inventories that bake their platform endpoints (the vms site's; the twins take them
# from the build's endpoints overlay).
INVENTORIES = sorted(
    path
    for path in GUEST.glob("inventory.sandbox-*.yml")
    if "sandbox_platform_endpoint_names" in _vars(path)
)


def test_the_site_inventories_bake_their_platform_endpoints():
    assert [path.name for path in INVENTORIES] == [
        "inventory.sandbox-openshell-tdx-gcp-vms.yml",
        "inventory.sandbox-snp-gcp-vms.yml",
        "inventory.sandbox-tdx-gcp-vms.yml",
    ]


# --- the plan ------------------------------------------------------------------------------------


def test_the_chutes_runner_plan_is_the_five_hosts_sorted_each_on_443():
    plan = ss.runner_plan("chutes")
    assert plan == CHUTES_PLAN
    hosts = [rule["host"] for rule in plan["agent"]["allow"]]
    assert hosts == sorted(set(hosts)) == CHUTES_HOSTS
    assert all(rule["ports"] == [443] for rule in plan["agent"]["allow"])
    assert list(ss.RUNNER_PLAN_HOSTS["chutes"]) == CHUTES_HOSTS


def test_the_openrouter_and_oracle_runner_plans_keep_their_bytes():
    assert ss.canonical(ss.runner_plan("openrouter")) == ss.canonical(OPENROUTER_PLAN)
    assert ss.canonical(ss.runner_plan(None)) == ss.canonical(ORACLE_PLAN)


def test_each_runner_plans_canonical_sha256_is_pinned():
    """The digests a runner session's ``plan_sha256`` carries (for the copies' checks)."""
    assert {
        provider: ss.canonical_sha256(ss.runner_plan(provider))
        for provider in (*ss.PROVIDERS, None)
    } == PLAN_SHA256
    assert ss.canonical_sha256(ONE_HOST_CHUTES_PLAN) == ONE_HOST_CHUTES_PLAN_SHA256
    assert ss.canonical(ss.runner_plan("chutes")) == (
        b'{"agent":{"allow":[{"host":"api.chutes.ai","ports":[443]},'
        b'{"host":"api.trustedservices.intel.com","ports":[443]},'
        b'{"host":"certificates.trustedservices.intel.com","ports":[443]},'
        b'{"host":"llm.chutes.ai","ports":[443]},'
        b'{"host":"nras.attestation.nvidia.com","ports":[443]}]},'
        b'"grading":null,"schema":"chutes.sandbox-egress-plan.v1","setup":null}'
    )


def test_the_provider_hosts_are_unchanged_and_each_in_its_runner_plan():
    """J6 (``PROVIDER_HOSTS`` at the model-call rule) reads the model host; it stays one name per
    provider, and each runner plan contains it."""
    assert ss.PROVIDER_HOSTS == {
        "chutes": "llm.chutes.ai",
        "openrouter": "openrouter.ai",
    }
    assert ss.PROVIDERS == ("chutes", "openrouter")
    assert tuple(ss.RUNNER_PLAN_HOSTS) == ss.PROVIDERS
    for provider, hosts in ss.RUNNER_PLAN_HOSTS.items():
        assert ss.PROVIDER_HOSTS[provider] in hosts
        assert list(hosts) == sorted(set(hosts))
    assert ss.RUNNER_PLAN_HOSTS["openrouter"] == ("openrouter.ai",)


def test_an_unknown_provider_has_no_runner_plan():
    with pytest.raises(KeyError):
        ss.runner_plan("unknown-provider")


@pytest.mark.parametrize("inventory", INVENTORIES, ids=lambda path: path.name)
@pytest.mark.parametrize("provider", [*ss.PROVIDERS, None])
def test_each_runner_plan_passes_the_plan_grammar_on_every_sandbox_inventory(
    inventory, provider
):
    """Five of the 64 rules a phase allows, and none of the names is a platform endpoint."""
    platform = _platform(inventory)
    plan = ss.runner_plan(provider)
    assert plans.validate_plan(plan, platform) == plan
    for rule in plan["agent"]["allow"]:
        assert not plans.is_platform_name(rule["host"], platform)
    assert len(plan["agent"]["allow"]) <= plans.MAX_RULES_PER_PHASE


@pytest.mark.parametrize("inventory", INVENTORIES, ids=lambda path: path.name)
def test_the_broker_admits_exactly_the_five_chutes_hosts_on_443(inventory):
    platform = _platform(inventory)
    plan = ss.runner_plan("chutes")
    for index, host in enumerate(CHUTES_HOSTS):
        assert plans.dns_decision(plan, "agent", host, platform) is None
        assert plans.match(plan, "agent", host, 443, platform) == (index, None)
        assert plans.match(plan, "agent", host, 80, platform) == (None, "not_allowed")
        for phase in ("bootstrap", "setup", "grading", "closed"):
            assert plans.match(plan, phase, host, 443, platform)[0] is None
    for other in ("openrouter.ai", "pypi.org", "chutes.ai", "x.api.chutes.ai"):
        assert plans.match(plan, "agent", other, 443, platform) == (
            None,
            "not_allowed",
        )
    for name in platform["names"]:
        assert plans.match(plan, "agent", name, 443, platform) == (
            None,
            "platform_endpoint",
        )


# --- _runner_plan_ok -------------------------------------------------------------------------------


@pytest.mark.parametrize("provider", [*ss.PROVIDERS, None])
def test_the_rule_accepts_each_runner_plan(provider):
    ss._runner_plan_ok(ss.runner_plan(provider), "plan")


@pytest.mark.parametrize("model, judge", [("chutes", "openrouter"), ("openrouter", "chutes")])
def test_the_rule_accepts_the_dual_provider_plan_either_way(model, judge):
    plan = ss.runner_plan(model, judge)
    assert plan == DUAL_PLAN
    ss._runner_plan_ok(plan, "plan")
    # A judge on the model's own provider changes nothing.
    assert ss.runner_plan(model, model) == ss.runner_plan(model)


@pytest.mark.parametrize("name", sorted(REFUSED))
def test_the_rule_refuses_every_other_runner_plan_as_a_session_error(name):
    """Equality on canonical JSON: never a TypeError, and no one-host chutes form."""
    with pytest.raises(ss.SessionError):
        ss._runner_plan_ok(copy.deepcopy(REFUSED[name]), "plan")


def test_the_rule_refuses_values_that_are_not_json():
    for allow in ({"api.chutes.ai"}, [object()]):
        with pytest.raises(ss.SessionError):
            ss._runner_plan_ok(_plan(allow), "plan")


# --- session v2 (role runner only) ---------------------------------------------------------------


def _digest(plan) -> str:
    """The plan's canonical sha256, or a stand-in when it has none (a float, a set)."""
    try:
        return ss.canonical_sha256(plan)
    except (TypeError, ValueError):
        return "0" * 64


def _v2(plan) -> dict:
    session = copy.deepcopy(SESSIONS_V2["runner_model_run"]["session"])
    session["egress"]["plan"] = plan
    session["egress"]["plan_sha256"] = _digest(plan)
    return session


def test_the_v2_model_run_vector_carries_the_chutes_runner_plan():
    vector = SESSIONS_V2["runner_model_run"]
    session = vector["session"]
    assert session["egress"]["plan"] == ss.runner_plan("chutes")
    assert ss.validate_session_v2(session) is session
    assert ss.verify_session_signature(
        session, vector["signature"], session["keys"]["issuer_cert_pem"]
    )


@pytest.mark.parametrize("provider", [*ss.PROVIDERS, None])
def test_session_v2_takes_each_runner_plan(provider):
    ss.validate_session_v2(_v2(ss.runner_plan(provider)))


@pytest.mark.parametrize("name", sorted(REFUSED))
def test_session_v2_refuses_every_other_runner_plan(name):
    with pytest.raises(ss.SessionError, match="session.egress.plan"):
        ss.validate_session_v2(_v2(copy.deepcopy(REFUSED[name])))


# --- sessions v3 and v4: the runner branch of _v3_egress_ok, and the other roles ----------------


def _with_plan(session: dict, plan) -> dict:
    session = copy.deepcopy(session)
    session["egress"]["plan"] = plan
    session["egress"]["plan_sha256"] = _digest(plan)
    session["egress"]["policy_sha256"] = ss.egress_policy_sha256(session)
    return session


RUNNERS_V3 = sorted(name for name in SESSIONS_V3 if name.startswith("runner_"))
OTHERS_V3 = sorted(name for name in SESSIONS_V3 if not name.startswith("runner_"))
RUNNERS_V4 = sorted(name for name in SESSIONS_V4 if "_runner_" in name)
OTHERS_V4 = sorted(name for name in SESSIONS_V4 if "_runner_" not in name)


def test_the_v3_and_v4_vectors_cover_every_role():
    assert RUNNERS_V3 == ["runner_sev-snp", "runner_tdx"]
    assert {SESSIONS_V3[name]["session"]["role"] for name in OTHERS_V3} == set(ss.ROLES)
    assert RUNNERS_V4 == ["isolated_runner_sev-snp", "isolated_runner_tdx"]
    assert {SESSIONS_V4[name]["session"]["role"] for name in OTHERS_V4} == set(ss.ROLES)


@pytest.mark.parametrize(
    "version,name", [(3, n) for n in RUNNERS_V3] + [(4, n) for n in RUNNERS_V4]
)
def test_each_runner_vector_v3_v4_carries_a_runner_plan_and_validates(version, name):
    vectors = SESSIONS_V3 if version == 3 else SESSIONS_V4
    session = vectors[name]["session"]
    assert session["egress"]["plan"] in (
        ss.runner_plan(provider) for provider in (*ss.PROVIDERS, None)
    )
    ss.validate_any_session(session)


@pytest.mark.parametrize("provider", [*ss.PROVIDERS, None])
@pytest.mark.parametrize(
    "version,name", [(3, n) for n in RUNNERS_V3] + [(4, n) for n in RUNNERS_V4]
)
def test_the_runner_branch_takes_each_runner_plan(version, name, provider):
    vectors = SESSIONS_V3 if version == 3 else SESSIONS_V4
    session = _with_plan(vectors[name]["session"], ss.runner_plan(provider))
    validate = ss.validate_session_v3 if version == 3 else ss.validate_session_v4
    validate(session)


@pytest.mark.parametrize(
    "plan_name",
    [
        "one_host_chutes",
        "chutes_hosts_unsorted",
        "chutes_without_api",
        "chutes_and_pypi",
        "chutes_port_80",
        "any_host",
    ],
)
@pytest.mark.parametrize(
    "version,name", [(3, n) for n in RUNNERS_V3] + [(4, n) for n in RUNNERS_V4]
)
def test_the_runner_branch_refuses_other_plans(version, name, plan_name):
    vectors = SESSIONS_V3 if version == 3 else SESSIONS_V4
    session = _with_plan(vectors[name]["session"], copy.deepcopy(REFUSED[plan_name]))
    validate = ss.validate_session_v3 if version == 3 else ss.validate_session_v4
    with pytest.raises(ss.SessionError, match="session.egress.plan"):
        validate(session)


@pytest.mark.parametrize(
    "plan",
    [
        ss.runner_plan("chutes"),
        ONE_HOST_CHUTES_PLAN,
        REFUSED["chutes_and_pypi"],
        REFUSED["any_host"],
    ],
    ids=["chutes_runner_plan", "one_host_chutes", "chutes_and_pypi", "any_host"],
)
@pytest.mark.parametrize(
    "version,name", [(3, n) for n in OTHERS_V3] + [(4, n) for n in OTHERS_V4]
)
def test_console_agent_and_grader_sessions_are_not_held_to_the_runner_plans(
    version, name, plan
):
    """The other roles' plans are sandbox-api's per-set plan (R): the v3 check takes any
    mapping for them, before and after S1."""
    vectors = SESSIONS_V3 if version == 3 else SESSIONS_V4
    session = vectors[name]["session"]
    assert session["role"] != ss.RUNNER_ROLE
    validate = ss.validate_session_v3 if version == 3 else ss.validate_session_v4
    validate(_with_plan(session, copy.deepcopy(plan)))


# --- sandboxd's start check (payload.py) ---------------------------------------------------------


def test_sandboxd_runner_plans_are_the_four_runner_plans():
    assert start_payload.RUNNER_PLANS == (CHUTES_PLAN, OPENROUTER_PLAN, DUAL_PLAN, ORACLE_PLAN)
    assert ss.runner_plans() == start_payload.RUNNER_PLANS


def _validate(vector: dict, td: FakeTD) -> dict:
    from chutes_sandbox.measured import load_measured

    measured = load_measured(td.paths.etc_sandbox, td.paths.certs_d)
    tee, shape_class = vector["tee"], vector["shape_class"]
    registration = START_V4["registrations"][tee][shape_class]
    shape = next(
        row
        for row in START_V4["platform_shapes"][tee]
        if ss.SHAPES_V4[(tee, row["machine_type"])]["class"] == shape_class
    )
    claims = {item["name"]: item["claim"] for item in START_V4["claims"]["valid"]}
    claim = claims.get(vector["member"]) if vector["member"] else None
    return start_payload.validate_payload(
        vector["payload"],
        server_id=registration["server_id"],
        registration=registration,
        mirror=measured.mirror,
        platform=measured.platform,
        client_spki_sha256=measured.client_spki_sha256,
        shape=shape,
        member=(
            None
            if claim is None
            else {
                "member_id": claim["member_id"],
                "trust_domain": claim["trust_domain"],
            }
        ),
    )


def _vector(name: str, plan) -> dict:
    vector = copy.deepcopy(
        next(item for item in START_V4["payloads"]["valid"] if item["name"] == name)
    )
    vector["payload"]["egress_plan"] = copy.deepcopy(plan)
    return vector


RUNNER_STARTS = ["runner_model_run_tdx", "runner_oracle_run_snp"]
OTHER_STARTS = [
    item["name"]
    for item in START_V4["payloads"]["valid"]
    if item["payload"]["role"] != ss.RUNNER_ROLE
]


def test_the_model_run_start_vector_carries_the_chutes_runner_plan():
    (vector,) = [
        item
        for item in START_V4["payloads"]["valid"]
        if item["name"] == "runner_model_run_tdx"
    ]
    assert vector["payload"]["egress_plan"] == CHUTES_PLAN


@pytest.mark.parametrize("provider", [*ss.PROVIDERS, None])
@pytest.mark.parametrize("name", RUNNER_STARTS)
def test_sandboxd_starts_a_runner_with_each_runner_plan(tmp_path, name, provider):
    vector = _vector(name, ss.runner_plan(provider))
    assert _validate(vector, FakeTD(tmp_path, tee=vector["tee"])) is vector["payload"]


@pytest.mark.parametrize(
    "plan_name",
    [
        "one_host_chutes",
        "chutes_hosts_unsorted",
        "chutes_hosts_rotated",
        "chutes_without_nras",
        "chutes_and_pypi",
        "openrouter_before_chutes",
        "chutes_ports_443_and_80",
        "chutes_ports_omitted",
        "openrouter_and_api",
    ],
)
@pytest.mark.parametrize("name", RUNNER_STARTS)
def test_sandboxd_refuses_a_runner_with_another_plan(tmp_path, name, plan_name):
    """Each of these passes the plan grammar; only the runner check refuses it."""
    vector = _vector(name, REFUSED[plan_name])
    td = FakeTD(tmp_path, tee=vector["tee"])
    from chutes_sandbox.measured import load_measured

    platform = load_measured(td.paths.etc_sandbox, td.paths.certs_d).platform
    plans.validate_plan(vector["payload"]["egress_plan"], platform)
    with pytest.raises(BodyInvalid, match="runner plan"):
        _validate(vector, td)


@pytest.mark.parametrize(
    "plan",
    [ss.runner_plan("chutes"), ONE_HOST_CHUTES_PLAN, REFUSED["chutes_and_pypi"]],
    ids=["chutes_runner_plan", "one_host_chutes", "chutes_and_pypi"],
)
@pytest.mark.parametrize("name", OTHER_STARTS)
def test_sandboxd_never_compares_a_console_agent_or_grader_plan_with_the_runner_plans(
    tmp_path, name, plan
):
    vector = _vector(name, plan)
    assert vector["payload"]["role"] in ss.ROLES
    assert _validate(vector, FakeTD(tmp_path, tee=vector["tee"])) is vector["payload"]


# --- where the runner-only names are reached from --------------------------------------------------


def _enclosing_calls(tree: ast.AST, callee: str) -> list:
    """``(enclosing function, inside the body of an ``if runner:``)`` for every call of
    ``callee`` in ``tree``."""
    parents = {
        child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)
    }
    found = []
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == callee
        ):
            continue
        function, in_runner_branch, child = None, False, node
        while child in parents:
            parent = parents[child]
            if (
                isinstance(parent, ast.If)
                and ast.unparse(parent.test) == "runner"
                and child in parent.body
            ):
                in_runner_branch = True
            if isinstance(parent, ast.FunctionDef) and function is None:
                function = parent.name
            child = parent
        found.append((function, in_runner_branch))
    return sorted(found)


def test_the_runner_plan_rule_is_reached_only_from_runner_branches():
    """``_runner_plan_ok`` runs in ``validate_session_v2`` (role runner only) and in the
    ``if runner:`` branch of ``_v3_egress_ok``; ``RUNNER_PLAN_HOSTS`` is read by ``runner_plan``
    alone."""
    tree = ast.parse(MODULE.read_text("utf-8"))
    assert _enclosing_calls(tree, "_runner_plan_ok") == [
        ("_v3_egress_ok", True),
        ("validate_session_v2", False),
    ]
    readers = {
        function.name
        for function in ast.walk(tree)
        if isinstance(function, ast.FunctionDef)
        for node in ast.walk(function)
        if isinstance(node, ast.Name) and node.id == "RUNNER_PLAN_HOSTS"
    }
    assert readers == {"runner_plan"}
    v2 = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "validate_session_v2"
    )
    assert "session['role'] == RUNNER_ROLE" in ast.unparse(v2)


def test_sandboxd_compares_only_a_runner_start_with_the_runner_plans():
    """``payload.py`` builds ``RUNNER_PLANS`` from ``runner_plans`` and reads it once, under
    ``not runner or``; nothing else in the sandbox packages calls ``runner_plan``/``runner_plans``
    or reads ``RUNNER_PLAN_HOSTS``."""
    tree = ast.parse(PAYLOAD.read_text("utf-8"))
    uses = [
        ast.unparse(node)
        for node in ast.walk(tree)
        if isinstance(node, ast.BoolOp)
        and any(
            isinstance(value, ast.Compare)
            and any(
                isinstance(c, ast.Name) and c.id == "RUNNER_PLANS"
                for c in value.comparators
            )
            for value in node.values
        )
    ]
    assert uses == ["not runner or payload['egress_plan'] in RUNNER_PLANS"]
    readers = []
    for package in (
        "chutes-sandbox",
        "chutes-sandboxd",
        "chutes-sandbox-egress",
        "chutes-sandbox-member",
        "chutes-sandbox-common",
    ):
        for path in sorted((REPO / "src" / package).rglob("*.py")):
            text = path.read_text("utf-8")
            if (
                "runner_plan(" in text
                or "runner_plans(" in text
                or "RUNNER_PLAN_HOSTS" in text
            ):
                readers.append(path.relative_to(REPO).as_posix())
    assert sorted(readers) == [
        "src/chutes-sandbox-common/chutes_sandbox_common/sandbox_session.py",
        "src/chutes-sandbox/chutes_sandbox/payload.py",
    ]
