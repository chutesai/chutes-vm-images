"""Runtime events per image class.

The capability (``chutes_runtime_events``) is explicit in every site and sandbox inventory: on for
the six site container classes, off for the four site storage classes and for every sandbox
inventory (the OpenShell variant included). A class with the capability off carries no capability
file, quotes the same vTPM PCRs, serves the same attestation front byte for byte and extends no
runtime register after boot: sandbox members are verified against their boot-chain RTMR3.
"""

import asyncio
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from jinja2 import Environment, StrictUndefined

ROOT = Path(__file__).resolve().parents[2]
GUEST = ROOT / "ansible/guest"
FRONT = GUEST / "roles/attestation-service/templates/chutes-cpu-attestation.conf.j2"

SITE_CONTAINERS = {
    "inventory.cpu-vms.yml",
    "inventory.tdx-gcp-vms.yml",
    "inventory.snp-gcp-vms.yml",
    "inventory.snp-vms.yml",
    "inventory.snp-turin-vms.yml",
    "inventory.snp-siena-vms.yml",
}
SITE_STORAGE = {
    "inventory.storage-vms.yml",
    "inventory.storage-snp-vms.yml",
    "inventory.storage-snp-turin-vms.yml",
    "inventory.storage-snp-siena-vms.yml",
}


def _vars(path: Path) -> dict:
    return yaml.safe_load(path.read_text())["all"]["vars"]


def _sandbox_inventories() -> list[Path]:
    return sorted(GUEST.glob("inventory.sandbox-*.yml"))


def test_the_capability_is_explicit_per_class():
    for name in SITE_CONTAINERS:
        assert _vars(GUEST / name)["chutes_runtime_events"] is True, name
    for name in SITE_STORAGE:
        assert _vars(GUEST / name)["chutes_runtime_events"] is False, name
    sandboxes = _sandbox_inventories()
    assert {path.name for path in sandboxes} >= {
        "inventory.sandbox-tdx-gcp.yml",
        "inventory.sandbox-snp-gcp.yml",
        "inventory.sandbox-tdx-gcp-vms.yml",
        "inventory.sandbox-snp-gcp-vms.yml",
        "inventory.sandbox-openshell-tdx-gcp-vms.yml",
    }
    for path in sandboxes:
        variables = _vars(path)
        assert variables["sandbox_node"] is True, path.name
        assert variables["chutes_runtime_events"] is False, path.name
    site = {path.name for path in GUEST.glob("inventory.*-vms.yml")}
    assert site - SITE_CONTAINERS - SITE_STORAGE == {
        path.name for path in sandboxes if path.name.endswith("-vms.yml")
    }


def _bool(value) -> bool:
    return str(value).strip().lower() in ("true", "yes", "1")


def test_the_generic_default_excludes_sandbox_storage_and_non_cpu_images():
    expression = yaml.safe_load((GUEST / "playbooks/group_vars/all.yml").read_text())[
        "chutes_runtime_events"
    ]
    environment = Environment(undefined=StrictUndefined)
    environment.filters["bool"] = _bool

    def default(**variables) -> bool:
        return _bool(environment.from_string(expression).render(**variables))

    assert default(cpu_only=True)
    assert not default(cpu_only=True, sandbox_node=True)
    assert not default(cpu_only=True, storage_node=True)
    assert not default(cpu_only=False)


def _render_front(template: str, **variables) -> str:
    environment = Environment(undefined=StrictUndefined, trim_blocks=True)
    return environment.from_string(template).render(**variables)


def _pre_route_template(template: str) -> str:
    """The front as it was before the runtime events route: the template without its leading
    Jinja comment and ``set``, and without the two expressions that name the route."""
    without_header = re.sub(r"\A\{#-.*?-#\}\n\{%-.*?-%\}\n", "", template, flags=re.S)
    assert without_header != template
    stripped = without_header.replace(
        "{{ ' and the runtime event log' if runtime_events_route else '' }}", ""
    ).replace("{{ '|runtime-events/event-log' if runtime_events_route else '' }}", "")
    assert "runtime" not in stripped
    return stripped


@pytest.mark.parametrize(
    "variables",
    [
        {"tee_type": "tdx", "provider": "gcp"},
        {"tee_type": "sev-snp", "provider": "gcp"},
        {"tee_type": "tdx", "provider": "bare-metal"},
        {"tee_type": "sev-snp", "provider": "bare-metal"},
    ],
)
@pytest.mark.parametrize("flag", [False, "False", "false", None])
def test_with_the_capability_off_the_front_renders_as_before(variables, flag):
    template = FRONT.read_text()
    context = dict(variables)
    if flag is not None:
        context["chutes_runtime_events"] = flag
    rendered = _render_front(template, **context)
    assert rendered == _render_front(_pre_route_template(template), **variables)
    assert "runtime" not in rendered


def test_the_front_matches_the_committed_pre_route_file_when_history_is_present():
    """With git history, the flag-off rendering equals the template as committed before the route."""
    if not (ROOT / ".git").exists():
        pytest.skip("no git history in this tree")
    log = subprocess.run(
        ["git", "-C", str(ROOT), "log", "--format=%H %P", "-S", "runtime_events_route", "--", str(FRONT)],
        capture_output=True,
        text=True,
    )
    commits = [line.split() for line in log.stdout.splitlines() if line.strip()]
    if log.returncode != 0 or not commits:
        pytest.skip("the route's commit is not in this history")
    # The oldest commit that changes the route's occurrences adds it, unless it has no parent here:
    # a root commit, or a shallow clone's boundary (git reports it without parents, as if it added
    # every line it holds). Either way the template before the route is not in this history.
    added, *parents = commits[-1]
    if not parents:
        pytest.skip(
            f"no pre-route history in this repo: the commit that adds the route ({added}) has no "
            "parent here (a root commit or a shallow clone's boundary), so the front is not compared"
        )
    before = subprocess.run(
        ["git", "-C", str(ROOT), "show", f"{added}^:{FRONT.relative_to(ROOT)}"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    for variables in ({"tee_type": "tdx"}, {"tee_type": "sev-snp", "provider": "gcp"}):
        assert _render_front(FRONT.read_text(), chutes_runtime_events=False, **variables) == (
            _render_front(before, **variables)
        )


def test_the_capability_and_pcr15_quoter_tasks_run_only_with_the_flag():
    agent = yaml.safe_load((GUEST / "roles/chutes-agent/tasks/main.yml").read_text())
    by_name = {task.get("name"): task for task in agent}
    install = by_name["Install the measured runtime events capability"]
    assert install["when"] == "chutes_runtime_events | default(false) | bool"
    absent = by_name["Leave no runtime events capability on an image without it"]
    assert absent["when"] == "not (chutes_runtime_events | default(false) | bool)"
    assert absent["ansible.builtin.file"]["state"] == "absent"
    quoter = yaml.safe_load((GUEST / "roles/vtpm-quoter/tasks/main.yml").read_text())
    pcr_tasks = [task for task in quoter if "PCR" in str(task.get("name", ""))]
    assert pcr_tasks
    for task in pcr_tasks:
        assert task["when"] == "chutes_runtime_events | default(false) | bool", task["name"]


# --- nothing extends a runtime register after boot without the capability ----------------------


@pytest.fixture
def no_capability(tmp_path, monkeypatch):
    """An image without the capability whose registers refuse any use."""
    from chutes_guest_common import runtime_event_log as log

    monkeypatch.setattr(log, "CAPABILITY_PATH", tmp_path / "absent.json")
    monkeypatch.setattr(log, "STATE_DIR", tmp_path / "state")
    touched = []

    def refuse(*args, **kwargs):
        touched.append(args)
        raise AssertionError("a runtime register was used without the capability")

    monkeypatch.setattr(log.TdxRtmr3, "extend", refuse)
    monkeypatch.setattr(log.TdxRtmr3, "read", refuse)
    monkeypatch.setattr(log.VtpmPcr15, "extend", refuse)
    monkeypatch.setattr(log.VtpmPcr15, "read", refuse)
    monkeypatch.setattr(log, "tpm_transact", refuse)
    previous = log.current()
    log.activate(None)
    yield touched
    log.activate(previous)


def test_the_agent_records_nothing_without_the_capability(no_capability):
    from chutes_agent import runtime_events_agent as agent
    from chutes_guest_common import runtime_event_log as log

    config = SimpleNamespace(cert_path="/nonexistent")
    for tee, model_b in (("tdx", True), ("tdx", False), ("sev-snp", False), ("sev-snp", True)):
        assert asyncio.run(agent.start(config, "chute-0123", model_b=model_b)) is None
    assert log.current() is None
    agent.record_placement({"config_id": "c"}, "chute-0123")
    asyncio.run(agent.record_key_release("c", "volume-key", None, "validator"))
    asyncio.run(agent.record_teardown("c", "stop"))
    asyncio.run(agent.retire_open_placement())
    assert asyncio.run(agent.open_placement_body()) is None

    async def frozen():
        async with log.frozen_log() as document:
            return document

    assert asyncio.run(frozen()) is None
    assert agent.request_log(None) is None
    assert no_capability == []
    assert not (Path(log.STATE_DIR)).exists()


def test_chutes_provision_extends_nothing_without_the_capability(no_capability):
    """The guest-ops hook returns before any store or register on an image without runtime events."""
    source = (ROOT / "src/chutes-provision/chutes_provision/service.py").read_text()
    hook = source[source.index("def _record_guest_ops") :]
    hook = hook[: hook.index("\n    def ", 10)]
    assert hook.index("if not runtime_event_log.capability():\n                return") < hook.index(
        "runtime_event_log.existing()"
    )
    from chutes_guest_common import runtime_event_log as log

    assert log.capability() is False
    with pytest.raises(log.RegisterError):
        log.existing()
    assert no_capability == []


def test_no_other_guest_code_extends_a_runtime_register():
    """Only the runtime event log (behind the capability) and the boot chain's measured extender
    (rtmr3-extend.service, before the agent starts) extend RTMR3; only the log and owner-VM stage 0
    (its own image) extend PCR15. The sandbox runtime extends nothing."""
    extenders = []
    roots = [ROOT / "src", ROOT / "external/chutes-sandbox-runtime/src"]
    for root in roots:
        if not root.exists():
            continue
        for path in root.rglob("*.py"):
            if "/tests/" in str(path):
                continue
            text = path.read_text(errors="replace")
            if re.search(r"tdx-rtmr-extend|TPM_CC_PCR_EXTEND|PCR_Extend|rtmr[0-9]?:sha384\"\)\.write", text):
                extenders.append(path.relative_to(ROOT).as_posix())
    allowed = {
        "src/chutes-guest-common/chutes_guest_common/runtime_event_log.py",
    }
    stage0 = {path for path in extenders if path.startswith("src/chutes-owner-vm-stage0/")}
    assert set(extenders) - stage0 <= allowed, extenders
