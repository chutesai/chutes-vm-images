"""The sandbox class's wiring in the shared CPU build: the ingress policy role accepts a shared shape's
slot ports (and memberd's) and nothing else changes for an image without one, and the GCP provenance
prepare task passes the sandbox build's own inputs (the SEV-SNP platform policy, the lower-layer
record, the OCI runtimes record and every prediction row) on sandbox builds only.

File and template tests over ``roles/chutes-ingress-policy`` and ``playbooks/cpu-tee-vm.yml``.
Function-based tests.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import jinja2
import pytest
import yaml

REPO = Path(__file__).resolve().parents[3]
GUEST = REPO / "ansible" / "guest"
ROLE = GUEST / "roles" / "chutes-ingress-policy"
DEFAULTS = yaml.safe_load((ROLE / "defaults" / "main.yml").read_text(encoding="utf-8"))
PLAYBOOK = GUEST / "playbooks" / "cpu-tee-vm.yml"
PROVENANCE_TASK = "Prepare unsigned canonical GCP provenance from the build-time prediction"

# Per shape, the slot port range the image's role passes (chutes_ingress_slot_tcp: slot i's
# sandboxd on 8100 + i, i < slots_max; test_measured_config ties each range to the image's
# shapes), "" for an image with no shared shape.
SLOT_PORT_SHAPES = {
    "isolated": "",
    "tdx_c3-standard-8": "8100-8116",
    "sev-snp_n2d-standard-32": "8100-8180",
}


def _render(_trim_blocks: bool = False, **overrides) -> str:
    environment = jinja2.Environment(
        loader=jinja2.FileSystemLoader(str(ROLE / "templates")),
        undefined=jinja2.StrictUndefined,
        keep_trailing_newline=True,
        trim_blocks=_trim_blocks,
    )
    variables = dict(DEFAULTS)
    variables.setdefault("storage_node", False)
    variables.update(overrides)
    return environment.get_template("base.nft.j2").render(**variables)


def _statements(text: str) -> list[str]:
    return [
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]


def _nft_check(rendered: str) -> None:
    """The rendered ruleset parses (a dry run in a throwaway namespace, where nft is present)."""
    try:
        result = subprocess.run(
            ["unshare", "-rn", "nft", "-c", "-f", "-"],
            input=rendered,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return
    if result.returncode != 0 and "Operation not permitted" not in result.stderr:
        pytest.fail(f"nft -c rejected the rendered ruleset: {result.stderr}")


@pytest.mark.parametrize("trim_blocks", [False, True], ids=["jinja", "ansible"])
@pytest.mark.parametrize("shape", sorted(SLOT_PORT_SHAPES))
def test_an_image_with_a_shared_shape_admits_each_slots_port_and_memberds(
    shape, trim_blocks
):
    """A shared shape's image accepts each slot's sandboxd port (8100 + i, up to the shape's
    slots_max) and memberd's 8001 on the NIC with the validator ports' rule: no source or
    interface match, input chain only, never forwarded. An image without one renders byte for
    byte the ruleset it renders by default. Both renderings (ansible's template module trims
    blocks) agree."""

    ports = SLOT_PORT_SHAPES[shape]
    rendered = _render(chutes_ingress_slot_tcp=ports, _trim_blocks=trim_blocks)
    assert rendered == _render(chutes_ingress_slot_tcp=ports, _trim_blocks=not trim_blocks)
    statements = _statements(rendered)
    assert "elements = { 8000, 8001, 8002 }" in statements
    validator = statements.index("tcp dport @validator_tcp accept")
    if not ports:
        assert rendered == _render()
        assert "slot_tcp" not in rendered
        return
    start = statements.index("set slot_tcp {")
    assert statements[start + 1 : start + 5] == [
        "type inet_service",
        "flags interval",
        f"elements = {{ {ports} }}",
        "}",
    ]
    assert statements[validator + 1] == "tcp dport @slot_tcp accept"
    assert [s for s in statements if "@slot_tcp" in s] == ["tcp dport @slot_tcp accept"]
    input_chain = statements.index("type filter hook input priority filter; policy drop;")
    forward_chain = statements.index(
        "type filter hook forward priority filter; policy drop;"
    )
    assert input_chain < validator < forward_chain
    kept = statements[:start] + statements[start + 5 : validator + 1] + statements[validator + 2 :]
    assert kept == _statements(_render())
    _nft_check(rendered)


@pytest.mark.parametrize(
    "inventory",
    sorted(path.name for path in GUEST.glob("inventory.sandbox-*.yml")),
)
def test_each_sandbox_inventorys_slot_ports_render_as_a_shape_of_its_own(inventory):
    """The slot range each sandbox inventory sets is one the role renders: the shared shape's
    range, or none for the isolated-only variant."""

    variables = yaml.safe_load((GUEST / inventory).read_text(encoding="utf-8"))["all"]["vars"]
    ports = variables.get("chutes_ingress_slot_tcp", "")
    assert ports in SLOT_PORT_SHAPES.values(), (inventory, ports)
    rendered = _render(chutes_ingress_slot_tcp=ports)
    assert ("set slot_tcp {" in _statements(rendered)) is bool(ports)


def _environment() -> jinja2.Environment:
    environment = jinja2.Environment()
    environment.filters["bool"] = lambda value: (
        value
        if isinstance(value, bool)
        else str(value).strip().lower() in {"yes", "on", "1", "true"}
    )
    environment.filters["ternary"] = lambda value, yes, no: yes if value else no
    environment.filters["splitext"] = os.path.splitext
    environment.filters["dirname"] = os.path.dirname
    return environment


def _evaluate(expression, variables: dict):
    text = str(expression).strip()
    if text.startswith("{{") and text.endswith("}}"):
        text = text[2:-2]
    return _environment().compile_expression(text)(**variables)


def _provenance_task() -> dict:
    plays = yaml.safe_load(PLAYBOOK.read_text(encoding="utf-8"))
    tasks = [task for play in plays for task in play.get("tasks", [])]
    (task,) = [task for task in tasks if task.get("name") == PROVENANCE_TASK]
    return task


def _options(**variables) -> dict:
    """The GCP provenance prepare task's options as the playbook renders them for ``variables``."""

    base = "/build/images/cpu-gcp/1.0.0"
    variables = {
        "final_img_path": f"{base}.qcow2",
        "gce_firmware_index_path": "/build/gce-firmware-index.json",
        "repo_root": "/repo",
        "vm_version": "1.0.0",
        "debug_build": "false",
        "debug_logging": "false",
        **variables,
    }
    task = _provenance_task()
    for name, expression in task.get("vars", {}).items():
        variables[name] = _evaluate(expression, variables)
    argv = _evaluate(task["ansible.builtin.command"]["argv"], variables)
    options, index = {}, 0
    while index < len(argv):
        item = argv[index]
        if item.startswith("--") and index + 1 < len(argv) and not argv[index + 1].startswith("--"):
            options[item] = argv[index + 1]
            index += 2
        else:
            options[item] = None
            index += 1
    return options


def test_the_platform_policy_inputs_go_with_sandbox_sev_snp_builds_only():
    platform = ("--snp-policy", "--snp-expected-vmpl", "--snp-min-tcb")
    for variables in (
        {"tee_type": "sev-snp"},
        {"tee_type": "sev-snp", "sandbox_node": False},
        {"tee_type": "tdx", "sandbox_node": True},
    ):
        assert not set(platform) & set(_options(**variables)), variables
    # A sandbox SEV-SNP build: GCP N2D's guest policy and VMPL 0 by default.
    sandbox = _options(tee_type="sev-snp", sandbox_node=True)
    assert sandbox["--processor-model"] == "Milan"
    assert sandbox["--snp-policy"] == "0x30000"
    assert sandbox["--snp-expected-vmpl"] == "0"
    assert "--snp-min-tcb" not in sandbox
    # The inventory's values, when it sets them.
    overridden = _options(
        tee_type="sev-snp",
        sandbox_node="true",
        snp_processor_model="Genoa",
        snp_guest_policy="0x70000",
        snp_expected_vmpl=1,
        snp_min_tcb="bootloader=7,tee=0,snp=23,microcode=72",
    )
    assert overridden["--processor-model"] == "Genoa"
    assert overridden["--snp-policy"] == "0x70000"
    assert overridden["--snp-expected-vmpl"] == "1"
    assert overridden["--snp-min-tcb"] == "bootloader=7,tee=0,snp=23,microcode=72"


@pytest.mark.parametrize("tee_type", ["tdx", "sev-snp"])
def test_the_sandbox_records_and_every_row_go_with_sandbox_builds_only(tee_type):
    """A sandbox build's provenance takes every prediction row (``--gcp-topology all``), its
    lower-layer record and, for the standard image, its OCI runtimes record (the OpenShell variant
    has no gVisor runtime); no other build passes any of them."""

    base = "/build/images/cpu-gcp/1.0.0"
    sandbox_only = ("--gcp-topology", "--sandbox-lower-layers", "--sandbox-oci-runtimes")
    for variables in ({}, {"sandbox_node": False}):
        options = _options(tee_type=tee_type, **variables)
        assert not set(sandbox_only) & set(options), variables
    standard = _options(tee_type=tee_type, sandbox_node=True)
    assert standard["--gcp-topology"] == "all"
    assert standard["--sandbox-lower-layers"] == f"{base}.sandbox-lower-layers.json"
    assert standard["--sandbox-oci-runtimes"] == f"{base}.sandbox-oci-runtimes.json"
    variant = _options(tee_type=tee_type, sandbox_node=True, sandbox_openshell=True)
    assert variant["--gcp-topology"] == "all"
    assert variant["--sandbox-lower-layers"] == f"{base}.sandbox-lower-layers.json"
    assert "--sandbox-oci-runtimes" not in variant
