"""vms.chutes.ai site SEV-SNP bare metal: one committed inventory pair per processor family.

Every family inventory (Genoa, Turin, Siena) equals Genoa's apart from ``build_env`` and
``snp_processor_model``, and the playbook's prepare-phase provenance task, run with each
inventory's committed values, writes a provenance naming exactly that family's measurement matrix.
"""

import hashlib
import importlib.util
import os
import re
from pathlib import Path

import pytest
import yaml
from cpu_build_identity_testkit import write_cpu_build_identity
from jinja2 import Environment, StrictUndefined

ROOT = Path(__file__).resolve().parents[2]
GUEST = ROOT / "ansible" / "guest"
PLAYBOOK = GUEST / "playbooks" / "cpu-tee-vm.yml"
HOST_GROUP_VARS = GUEST / "playbooks" / "group_vars" / "host.yml"
PREPARE_TASK = "Prepare unsigned canonical CPU provenance for independent reproduction"
SITE_SS58 = "5CahiA67yj2nq5nVKeF1KXsdjJ8NLYS44uzXKZGcYCDgXDBR"
SITE_LABEL = "1.14.0+vms13"
VCPUS = (1, 2, 4, 8)
# family -> (chute inventory, storage inventory, release channel)
FAMILIES = {
    "Genoa": ("inventory.snp-vms.yml", "inventory.storage-snp-vms.yml", "vms-genoa"),
    "Turin": (
        "inventory.snp-turin-vms.yml",
        "inventory.storage-snp-turin-vms.yml",
        "vms-turin",
    ),
    "Siena": (
        "inventory.snp-siena-vms.yml",
        "inventory.storage-snp-siena-vms.yml",
        "vms-siena",
    ),
}
ROLE_INVENTORIES = {
    (family, role): names[index]
    for family, names in FAMILIES.items()
    for index, role in enumerate(("chute", "storage"))
}
# What a family inventory may set differently from the Genoa inventory of its role.
FAMILY_KEYS = {"build_env", "snp_processor_model"}


def _load_script(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "guest-tools" / "scripts" / filename
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


provenance_script = _load_script(
    "guest_image_provenance_site_snp_families", "guest-image-provenance.py"
)


def _document(name: str) -> dict:
    return yaml.safe_load((GUEST / name).read_text(encoding="utf-8"))["all"]


def _environment() -> Environment:
    environment = Environment(undefined=StrictUndefined)
    environment.filters["bool"] = lambda value: (
        value
        if isinstance(value, bool)
        else str(value).strip().lower() in {"yes", "on", "1", "true"}
    )
    environment.filters["ternary"] = lambda value, yes, no: yes if value else no
    environment.filters["splitext"] = os.path.splitext
    return environment


def _evaluate(expression, variables: dict):
    """One Ansible value the way the task uses it: a lone ``{{ expression }}`` is the native value."""

    if not isinstance(expression, str):
        return expression
    text = expression.strip()
    if text.startswith("{{") and text.endswith("}}") and text.count("{{") == 1:
        return _environment().compile_expression(text[2:-2])(**variables)
    return _environment().from_string(expression).render(**variables)


def _prepare_task() -> dict:
    found = [
        task
        for play in yaml.safe_load(PLAYBOOK.read_text(encoding="utf-8"))
        for task in play.get("tasks", [])
        if task.get("name") == PREPARE_TASK
    ]
    assert len(found) == 1
    return found[0]


def _build_variables(name: str, img_dir: Path) -> dict:
    """The build host's values for ``name``: its committed all.vars, its localhost host vars (the
    site label outranks group_vars/all.yml's VERSION) and group_vars/host.yml's image path.
    """

    document = _document(name)
    variables = dict(document["vars"])
    variables.update(document["children"]["host"]["hosts"]["localhost"])
    variables.pop("ansible_connection")
    variables["repo_root"] = str(ROOT)
    variables["img_dir"] = str(img_dir)
    host_vars = yaml.safe_load(HOST_GROUP_VARS.read_text(encoding="utf-8"))
    variables["final_img_path"] = _evaluate(host_vars["final_img_path"], variables)
    return variables


def _launch_contract(base: str) -> dict:
    contract = {
        "firmware_sha256": "a" * 64,
        "vcpu_type": "EPYC-v4",
        "vmm_type": "QEMU",
        "policy": 0x30000,
        "tool": {
            "name": "sev-snp-measure",
            "version": "fixture",
            "wheel_sha256": "c" * 64,
            "binary_sha256": "d" * 64,
        },
        "expected_vmpl": 0,
        "id_key_digest": None,
    }
    for sidecar, suffix in (
        ("kernel", ".vmlinuz"),
        ("initrd", ".initrd"),
        ("cmdline", ".snp-cmdline"),
    ):
        payload = f"site SNP {sidecar} fixture".encode()
        Path(base + suffix).write_bytes(payload)
        contract[sidecar + "_sha256"] = hashlib.sha256(payload).hexdigest()
    return contract


def _prepare_provenance(name: str, img_dir: Path) -> tuple[dict, list[str], Path]:
    """Run the playbook's prepare-phase provenance task with ``name``'s committed values over one
    fixed set of build outputs (the same bytes for every family); return the written document.
    """

    variables = _build_variables(name, img_dir)
    image = Path(variables["final_img_path"])
    image.parent.mkdir(parents=True)
    image.write_bytes(b"one site SEV-SNP image for every family")
    write_cpu_build_identity(image)
    base = str(image.with_suffix(""))
    Path(base + ".snp-measurements").write_text(
        "".join(
            f"vcpus={vcpus}\t{chr(ord('A') + index) * 96}\n"
            for index, vcpus in enumerate(VCPUS)
        )
    )
    Path(base + ".snp-launch-contract.json").write_bytes(
        provenance_script.canonical_bytes(_launch_contract(base))
    )
    task = _prepare_task()
    assert all(_evaluate("{{ " + when + " }}", variables) for when in task["when"])
    for key, expression in task["vars"].items():
        variables[key] = _evaluate(expression, variables)
    argv = _evaluate(task["ansible.builtin.command"]["argv"], variables)
    assert isinstance(argv, list) and argv[:3] == [
        "python3",
        str(ROOT / "guest-tools/scripts/guest-image-provenance.py"),
        "--prepare-only",
    ]
    assert provenance_script.main(argv[1:]) == 0
    output = Path(base + ".provenance.json")
    return provenance_script.load_cpu_provenance(output), argv, image


def test_every_site_snp_family_has_its_chute_and_storage_inventory():
    """Genoa, Turin and Siena each commit a chute and a storage inventory with their model; every
    bare-metal SEV-SNP inventory with the site identity is one of the six; no two inventories share
    a build_env (each family's images get their own directory)."""

    for (family, role), name in ROLE_INVENTORIES.items():
        variables = _document(name)["vars"]
        assert variables["snp_processor_model"] == family, name
        assert variables["tee_type"] == "sev-snp", name
        assert variables.get("provider", "bare-metal") == "bare-metal", name
        assert bool(variables.get("storage_node", False)) is (role == "storage"), name
        assert variables["validator"] == SITE_SS58, name
        assert variables["debug_build"] is False, name
    site_snp, build_envs = [], []
    for path in sorted(GUEST.glob("inventory.*.yml")):
        variables = _document(path.name)["vars"]
        build_envs.append(variables["build_env"])
        if (
            variables.get("tee_type") == "sev-snp"
            and variables.get("provider", "bare-metal") == "bare-metal"
            and variables.get("cpu_only") is True
            and variables.get("validator") == SITE_SS58
        ):
            site_snp.append(path.name)
    assert site_snp == sorted(ROLE_INVENTORIES.values())
    assert len(build_envs) == len(set(build_envs))


@pytest.mark.parametrize(
    ("family", "role"),
    [(family, role) for family in ("Turin", "Siena") for role in ("chute", "storage")],
)
def test_a_family_inventory_is_genoas_apart_from_build_env_and_the_model(family, role):
    """One image's inputs: the Turin and Siena inventories set every key, group and host exactly as
    Genoa's inventory of the same role, apart from build_env and snp_processor_model."""

    genoa = _document(ROLE_INVENTORIES[("Genoa", role)])
    other = _document(ROLE_INVENTORIES[(family, role)])
    assert {k: v for k, v in other.items() if k != "vars"} == {
        k: v for k, v in genoa.items() if k != "vars"
    }
    assert set(other["vars"]) == set(genoa["vars"])
    for key in sorted(set(genoa["vars"]) - FAMILY_KEYS):
        assert other["vars"][key] == genoa["vars"][key], key
    assert other["vars"]["snp_processor_model"] == family
    assert other["vars"]["build_env"] == genoa["vars"]["build_env"].replace(
        "-vms", f"-{family.lower()}-vms"
    )


def test_the_prepare_phase_writes_each_familys_provenance(tmp_path):
    """The playbook's prepare task, evaluated with each inventory's committed values: the family's
    processor model reaches the provenance tool, the document names exactly the family's
    1/2/4/8-vCPU matrix under the site label, and the documents of one role are otherwise equal
    across the three families (the same image, sidecars and launch contract)."""

    documents = {}
    for (family, role), name in ROLE_INVENTORIES.items():
        document, argv, image = _prepare_provenance(name, tmp_path / name)
        assert argv[argv.index("--processor-model") + 1] == family
        assert argv[argv.index("--role") + 1] == role
        assert argv[argv.index("--version") + 1] == SITE_LABEL
        assert image.name == f"{SITE_LABEL}.qcow2"
        assert image.parent.name == _document(name)["vars"]["build_env"]
        prefix = "storage" if role == "storage" else "cpu"
        assert [entry["name"] for entry in document["measurements"]] == [
            f"{prefix}-baremetal-snp-{family.lower()}-{SITE_LABEL}-{vcpus}vcpu"
            for vcpus in VCPUS
        ]
        assert document["role"] == role and document["tee_type"] == "sev-snp"
        assert document["provider"] == "bare-metal"
        assert document["version"] == SITE_LABEL
        assert document["build_flags"] == {"debug_build": False, "debug_logging": False}
        documents[(family, role)] = document
    for role in ("chute", "storage"):
        genoa = documents[("Genoa", role)]
        for family in ("Turin", "Siena"):
            other = documents[(family, role)]
            assert other["image"] == genoa["image"]
            assert [m["vcpus"] for m in other["measurements"]] == list(VCPUS)
            assert [m["values"] for m in other["measurements"]] == [
                m["values"] for m in genoa["measurements"]
            ]
            assert {k: v for k, v in other.items() if k != "measurements"} == {
                k: v for k, v in genoa.items() if k != "measurements"
            }
            assert other["measurements"] != genoa["measurements"]


def test_only_inventories_set_the_processor_model():
    """The inventory's ``all.vars`` value is the effective one: no playbook group_vars or
    host_vars file, role vars or defaults file, play or task ``vars`` or ``set_fact`` under
    ansible/guest sets ``snp_processor_model`` (playbook group_vars and role vars would outrank an
    inventory group var, so a family's provenance could silently become another family's).
    """

    setters = sorted(
        str(path.relative_to(GUEST))
        for path in GUEST.rglob("*.yml")
        if not (path.parent == GUEST and path.name.startswith("inventory."))
        and re.search(
            r"^\s*-?\s*snp_processor_model\s*:", path.read_text(encoding="utf-8"), re.M
        )
    )
    assert setters == []
    for path in sorted(GUEST.rglob("*.yaml")):
        assert "snp_processor_model:" not in path.read_text(encoding="utf-8"), path


def test_the_playbook_default_family_is_never_what_a_site_build_relies_on():
    """A site SEV-SNP inventory states its family; a change to the playbook's default (Genoa) does
    not move any site family's provenance."""

    task = _prepare_task()
    assert (
        "(snp_processor_model | default('Genoa'))"
        in task["vars"]["reproduction_measurement_args"]
    )
    variables = {
        "tee_type": "sev-snp",
        "final_img_path": "/x/1.14.0+vms1.qcow2",
        "snp_measure_vcpus": "1 2 4 8",
    }
    for family in FAMILIES:
        name = ROLE_INVENTORIES[(family, "chute")]
        given = {
            **variables,
            "snp_processor_model": _document(name)["vars"]["snp_processor_model"],
        }
        for key, expression in task["vars"].items():
            given[key] = _evaluate(expression.replace("'Genoa'", "'Milan'"), given)
        args = given["reproduction_measurement_args"]
        assert args[args.index("--processor-model") + 1] == family
