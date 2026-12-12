"""Which images record chutes-runtime-events/v1, and what the build installs for them."""

from pathlib import Path

import pytest
import yaml
from jinja2 import Environment, StrictUndefined

ROOT = Path(__file__).resolve().parents[2]
GUEST = ROOT / "ansible/guest"


def _environment():
    environment = Environment(undefined=StrictUndefined)
    environment.filters["bool"] = lambda value: (
        value if isinstance(value, bool) else str(value).lower() in {"true", "yes", "1"}
    )
    return environment


def _enabled(variables: dict) -> bool:
    expression = yaml.safe_load((GUEST / "playbooks/group_vars/all.yml").read_text())[
        "chutes_runtime_events"
    ]
    text = _environment().from_string(expression).render(**variables).strip()
    return text == "True"


@pytest.mark.parametrize(
    "inventory,expected",
    [
        ("inventory.cpu-vms.yml", True),
        ("inventory.tdx-gcp-vms.yml", True),
        ("inventory.snp-gcp-vms.yml", True),
        ("inventory.snp-vms.yml", True),
        ("inventory.snp-turin-vms.yml", True),
        ("inventory.snp-siena-vms.yml", True),
        ("inventory.storage-vms.yml", False),
        ("inventory.storage-snp-vms.yml", False),
        ("inventory.sandbox-tdx-gcp-vms.yml", False),
        ("inventory.sandbox-snp-gcp-vms.yml", False),
    ],
)
def test_the_managed_container_classes_record_runtime_events(inventory, expected):
    variables = yaml.safe_load((GUEST / inventory).read_text())["all"]["vars"]
    assert _enabled(variables) is expected


def test_gpu_and_owner_classes_do_not():
    assert _enabled({}) is False
    assert _enabled({"cpu_only": False}) is False
    assert _enabled({"cpu_only": True, "sandbox_node": "true"}) is False


def test_the_agent_role_installs_the_exact_capability_or_none():
    tasks = yaml.safe_load((GUEST / "roles/chutes-agent/tasks/main.yml").read_text())
    install = next(t for t in tasks if t["name"] == "Install the measured runtime events capability")
    assert install["when"] == "chutes_runtime_events | default(false) | bool"
    copy = install["ansible.builtin.copy"]
    assert copy["dest"] == "/etc/chutes-runtime-events.json"
    assert copy["content"] == '{"protocol":"chutes-runtime-events/v1"}'
    assert copy["mode"] == "0644" and copy["owner"] == "root"
    absent = next(
        t for t in tasks if t["name"] == "Leave no runtime events capability on an image without it"
    )
    assert absent["ansible.builtin.file"] == {
        "path": "/etc/chutes-runtime-events.json",
        "state": "absent",
    }


def test_the_gcp_quoter_selects_pcr15_with_runtime_events():
    tasks = yaml.safe_load((GUEST / "roles/vtpm-quoter/tasks/main.yml").read_text())
    names = [t["name"] for t in tasks]
    select = next(t for t in tasks if t["name"] == "Quote PCR15 beside PCR0-9 (runtime events)")
    assert select["when"] == "chutes_runtime_events | default(false) | bool"
    assert select["ansible.builtin.command"]["argv"][-1] == "0,1,2,3,4,5,6,7,8,9,15"
    assert names.index("Stage the vTPM quoter source") < names.index(select["name"])
    assert names.index(select["name"]) < names.index("Build the static vTPM quoter binary")
    removal = next(t for t in tasks if t["name"] == "Remove the PCR selection tool (runtime events)")
    assert removal["ansible.builtin.file"] == {
        "path": "/usr/local/src/vtpm-quoter-pcrs.py",
        "state": "absent",
    }
    from importlib import util

    spec = util.spec_from_file_location(
        "pcrs", GUEST / "roles/owner-vm-stage0/files/owner-vm-stage0-quoter-pcrs.py"
    )
    module = util.module_from_spec(spec)
    spec.loader.exec_module(module)
    source = (GUEST / "roles/vtpm-quoter/files/vtpm-quote/main.go").read_text()
    selected = module.select(source, module.parse_pcrs("0,1,2,3,4,5,6,7,8,9,15"))
    assert "PCRs: []int{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15}" in selected
