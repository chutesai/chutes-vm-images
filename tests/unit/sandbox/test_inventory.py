"""The sandbox inventories and the TEE predicates, rendered over every inventory before (the
base expressions, verbatim) and after (the committed files). There is one sandbox inventory per TEE:
TDX, and SEV-SNP (test_snp_image.py)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from jinja2 import Environment, StrictUndefined

REPO = Path(__file__).resolve().parents[3]
GUEST = REPO / "ansible" / "guest"
GROUP_VARS = GUEST / "playbooks" / "group_vars" / "all.yml"
PLAYBOOK = GUEST / "playbooks" / "cpu-tee-vm.yml"
SANDBOX = GUEST / "inventory.sandbox-tdx-gcp.yml"
SANDBOX_SNP = GUEST / "inventory.sandbox-snp-gcp.yml"
# The vms.chutes.ai sandbox site's twins of the two (the site identity committed;
# tests/unit/sandbox/test_site_inventory_guard.py holds them to their twins).
SANDBOX_SITES = (
    GUEST / "inventory.sandbox-tdx-gcp-vms.yml",
    GUEST / "inventory.sandbox-snp-gcp-vms.yml",
)
# The OpenShell variant's site image: the TDX site inventory with the variant's own keys
# (test_the_openshell_variant_is_the_tdx_site_plus_the_variant).
SANDBOX_VARIANT = GUEST / "inventory.sandbox-openshell-tdx-gcp-vms.yml"
SANDBOXES = (SANDBOX, SANDBOX_SNP, *SANDBOX_SITES, SANDBOX_VARIANT)
ORDINARY = sorted(
    path for path in GUEST.glob("inventory.*.yml") if path not in SANDBOXES
)
# The base (b7b36b1a) expressions, verbatim.
BASE_OWNER_CONNECT = (
    "{{ (cpu_only | default(false)) or\n   (user_instance | default(false)) }}"
)
BASE_ATTESTATION_USER_FACING = "{{ owner_connect }}"


def _bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value == 1
    return str(value).strip().lower() in ("yes", "on", "1", "true")


def _lookup(plugin: str, path: str) -> str:
    """Ansible's file lookup, for the expressions that read a committed file (vars/cpu-release.yml
    reads ansible/guest/VERSION); ``playbook_dir`` "P" stands for the real playbook directory."""
    assert plugin == "ansible.builtin.file"
    return (GUEST / "playbooks" / Path(path).relative_to("P")).read_text("utf-8")


def _render(expression: str, **variables) -> str:
    environment = Environment(undefined=StrictUndefined)
    environment.filters["bool"] = _bool
    environment.globals["lookup"] = _lookup
    return environment.from_string(expression).render(**variables)


def _vars(path: Path) -> dict:
    return yaml.safe_load(path.read_text("utf-8"))["all"]["vars"]


def _owner_connect_expression() -> str:
    return yaml.safe_load(GROUP_VARS.read_text("utf-8"))["owner_connect"]


def _attestation_user_facing_expression() -> str:
    plays = yaml.safe_load(PLAYBOOK.read_text("utf-8"))
    play = next(
        play for play in plays if play["name"].startswith("Setup attestation-service")
    )
    return play["vars"]["attestation_user_facing"]


def _context(path: Path, **extra) -> dict:
    variables = _vars(path)
    context = {
        key: variables[key]
        for key in ("cpu_only", "user_instance", "sandbox_node")
        if key in variables
    }
    context.update(extra)
    return context


@pytest.mark.parametrize("inventory", ORDINARY, ids=lambda path: path.name)
def test_every_ordinary_inventory_renders_todays_values(inventory):
    context = _context(inventory)
    assert "sandbox_node" not in context
    before = _render(BASE_OWNER_CONNECT, **context)
    after = _render(_owner_connect_expression(), **context)
    assert after == before
    assert _render(
        _attestation_user_facing_expression(), owner_connect=after
    ) == _render(BASE_ATTESTATION_USER_FACING, owner_connect=before)


@pytest.mark.parametrize("override", ["false", "true", False, True])
@pytest.mark.parametrize("inventory", ORDINARY, ids=lambda path: path.name)
def test_an_extra_vars_owner_connect_override_keeps_todays_value(inventory, override):
    """``-e owner_connect=false`` replaces the group variable: the attestation front renders the
    override exactly as before on every ordinary inventory."""
    context = _context(inventory)
    assert _render(
        _attestation_user_facing_expression(), owner_connect=override, **context
    ) == _render(BASE_ATTESTATION_USER_FACING, owner_connect=override)


@pytest.mark.parametrize("sandbox", SANDBOXES, ids=lambda path: path.name)
def test_the_sandbox_inventory_has_no_owner_access_and_keeps_the_quote_front(sandbox):
    context = _context(sandbox)
    owner_connect = _render(_owner_connect_expression(), **context)
    assert yaml.safe_load(owner_connect) is False
    facing = _render(
        _attestation_user_facing_expression(), owner_connect=owner_connect, **context
    )
    assert yaml.safe_load(facing) is True
    # Even an extra-vars owner_connect=true cannot give the sandbox class owner access through
    # the front: the front stays on, and owner_connect stays the group variable's false.
    assert _render(
        _attestation_user_facing_expression(), owner_connect="false", **context
    ) == ("True")


def test_the_sandbox_inventory_mirrors_tdx_gcp_plus_the_class():
    sandbox = _vars(SANDBOX)
    tdx = _vars(GUEST / "inventory.tdx-gcp.yml")
    added = {
        "sandbox_node",
        "gcp_prediction_rows",
        "verity_scratch_part_mb",
        # The shared shape's slot ports
        "chutes_ingress_slot_tcp",
        # No runtime events: members are verified against their boot-chain RTMR3
        "chutes_runtime_events",
    }
    assert set(sandbox) == set(tdx) | added
    assert sandbox["chutes_runtime_events"] is False
    for key in tdx:
        if key == "build_env":
            continue
        assert sandbox[key] == tdx[key], key
    assert sandbox["build_env"] == "sandbox-gcp-tdx"
    assert sandbox["sandbox_node"] is True
    assert sandbox["cpu_only"] is True
    assert sandbox["tee_type"] == "tdx" and sandbox["provider"] == "gcp"
    assert sandbox["attestation_standalone"] is True
    assert sandbox["debug_build"] is False
    # The isolated and the shared shape, one image
    assert sandbox["gcp_prediction_rows"] == ["4=c3-standard-4", "8=c3-standard-8:pd1"]
    assert sandbox["chutes_ingress_slot_tcp"] == "8100-8116"


def test_the_openshell_variant_is_the_tdx_site_plus_the_variant():
    """The variant inventory is the TDX site inventory but for its build_env, the variant's switch,
    the isolated shape alone (no slot ports) and NVIDIA's telemetry name among the platform endpoint
    names."""
    variant = _vars(SANDBOX_VARIANT)
    site = _vars(SANDBOX_SITES[0])
    # Neither the slot ports nor the model relay port: a variant member is never a runner.
    site_only = {"chutes_ingress_slot_tcp", "sandbox_relay_ingress_from"}
    assert set(variant) == (set(site) | {"sandbox_openshell"}) - site_only
    changed = {"build_env", "gcp_prediction_rows", "sandbox_platform_endpoint_names"}
    for key in set(site) - changed - site_only:
        assert variant[key] == site[key], key
    assert variant["build_env"] == "sandbox-openshell-gcp-tdx-vms"
    assert variant["sandbox_openshell"] is True and variant["sandbox_node"] is True
    assert variant["tee_type"] == "tdx"
    assert variant["gcp_prediction_rows"] == ["4=c3-standard-4"]
    assert variant["sandbox_platform_endpoint_names"] == sorted(
        site["sandbox_platform_endpoint_names"] + ["telemetry.data.nvidia.com"]
    )
    for path in GUEST.glob("inventory.*.yml"):
        assert ("sandbox_openshell" in _vars(path)) is (
            path == SANDBOX_VARIANT
        ), path.name


def test_the_scratch_partition_is_the_census_value():
    """Only the sandbox inventories set the scratch size, to the census's
    recorded partition (31 GiB = 31744 MiB); the TEE default is unchanged and no external scratch
    disk is used."""
    for sandbox in SANDBOXES:
        text = sandbox.read_text("utf-8")
        assert _vars(sandbox)["verity_scratch_part_mb"] == 31744, sandbox.name
        assert "verity_external_scratch" not in text, sandbox.name
    defaults = yaml.safe_load(
        (GUEST / "roles/dm-verity/defaults/main.yml").read_text("utf-8")
    )
    assert defaults["verity_scratch_part_mb"] == 20480
    for path in GUEST.rglob("*.yml"):
        if "sandbox" in path.as_posix() and path not in SANDBOXES:
            assert "verity_scratch_part_mb" not in path.read_text("utf-8"), path


def test_only_the_sandbox_inventory_sets_sandbox_node():
    for path in GUEST.glob("inventory.*.yml"):
        assert ("sandbox_node" in _vars(path)) is (path in SANDBOXES), path.name
    for path in (GUEST / "overlays").glob("*.yml"):
        assert "sandbox_node" not in path.read_text("utf-8"), path.name


# The census-sized scratch partition ------------------------------

DM_VERITY = GUEST / "roles" / "dm-verity"
S12_MAX_SCRATCH_MB = 64 * 1024
# The vms site's managed GCP inventories (the merged vms line).
SITE_GCP_SCRATCH = ("inventory.snp-gcp-vms.yml", "inventory.tdx-gcp-vms.yml")


def _verity_defaults() -> dict:
    return yaml.safe_load((DM_VERITY / "defaults" / "main.yml").read_text("utf-8"))


def _grow_expression() -> str:
    tasks = yaml.safe_load((DM_VERITY / "tasks" / "main.yml").read_text("utf-8"))
    found = []

    def walk(items):
        for item in items:
            if not isinstance(item, dict):
                continue
            if str(item.get("name", "")).startswith("Grow the raw image"):
                found.append(item["ansible.builtin.command"])
            for key in ("block", "rescue", "always"):
                walk(item.get(key) or [])

    walk(tasks)
    (command,) = found
    return command


def test_only_the_sandbox_inventory_may_size_the_scratch_and_within_s12():
    """The scratch partition is overridden only in our class inventories (the census sets the
    value; until it is recorded the TEE default stands), never above 64 GiB.
    """
    default = _verity_defaults()["verity_scratch_part_mb"]
    assert default == 20480  # the TEE default is unchanged
    for path in ORDINARY:
        if path.name in SITE_GCP_SCRATCH:
            # The managed GCP site images size their own scratch
            # (tests/unit/sandbox/test_site_inventory_guard.py holds the value), within 64 GiB.
            effective = _vars(path)["verity_scratch_part_mb"]
            assert (
                isinstance(effective, int)
                and default <= effective <= S12_MAX_SCRATCH_MB
            )
            continue
        assert "verity_scratch_part_mb" not in _vars(path), path.name
    for sandbox in SANDBOXES:
        effective = _vars(sandbox).get("verity_scratch_part_mb", default)
        assert isinstance(effective, int) and default <= effective <= S12_MAX_SCRATCH_MB


@pytest.mark.parametrize("sandbox", SANDBOXES, ids=lambda path: path.name)
def test_the_image_grows_by_the_sandbox_scratch_partition(sandbox):
    """The dm-verity role appends the inventory's scratch size to the raw image (no external
    scratch disk in the sandbox class)."""
    defaults = _verity_defaults()
    variables = {**defaults, **_vars(sandbox)}
    assert not _bool(variables.get("verity_external_scratch", False))
    rendered = _render(
        _grow_expression(),
        verity_hash_part_mb=variables["verity_hash_part_mb"],
        verity_scratch_part_mb=variables["verity_scratch_part_mb"],
        verity_external_scratch=variables["verity_external_scratch"],
        verity_raw_path="/tmp/raw",
    )
    grown = int(rendered.split("+", 1)[1].split("M", 1)[0])
    assert grown == (
        variables["verity_hash_part_mb"] + variables["verity_scratch_part_mb"] + 16
    )


def _row_names(tee: str, rows: list, version: str) -> list:
    """The provenance row names a sandbox build writes for its prediction rows (``--gcp-topology
    all``: each row named by its own topology; SEV-SNP's carries the processor model).
    """
    names = []
    for row in rows:
        count, _, rest = row.partition("=")
        topology = rest.partition(":")[2]
        prefix = "cpu-gcp-tdx" if tee == "tdx" else "cpu-gcp-snp-milan"
        names.append(
            f"{prefix}-{version}-{count}vcpu" + (f"-{topology}" if topology else "")
        )
    return names


def test_the_shared_shape_images_take_a_new_release_label():
    """Each sandbox image line takes a new release label, so no pin name is reused with other
    values: none of the new images' rows is a measurement name of the committed step-1 pin set or
    of an earlier line (the labels below, newest first). The CPU playbook builds only with the
    build-input lock of that label."""
    version = yaml.safe_load((GUEST / "vars/cpu-release.yml").read_text("utf-8"))[
        "sandbox_release"
    ]
    assert version == "1.25.3"
    step1 = json.loads((REPO / "tests/fixtures/sandbox_pin_set_v2.json").read_bytes())
    step1_names = {
        pin["measurement_name"]
        for release in step1["releases"]
        for pin in release["pins"]
    }
    assert step1_names == {"cpu-gcp-tdx-1.14.0-4vcpu", "cpu-gcp-snp-milan-1.14.0-4vcpu"}
    new = {
        name
        for path in (SANDBOX, SANDBOX_SNP)
        for name in _row_names(
            _vars(path)["tee_type"], _vars(path)["gcp_prediction_rows"], version
        )
    }
    assert new == {
        "cpu-gcp-tdx-1.25.3-4vcpu",
        "cpu-gcp-tdx-1.25.3-8vcpu-pd1",
        "cpu-gcp-snp-milan-1.25.3-4vcpu",
        "cpu-gcp-snp-milan-1.25.3-32vcpu",
    }
    assert not step1_names & new
    m5a_names = {
        "cpu-gcp-tdx-1.24.0-4vcpu",
        "cpu-gcp-tdx-1.24.0-8vcpu-pd1",
        "cpu-gcp-snp-milan-1.24.0-4vcpu",
        "cpu-gcp-snp-milan-1.24.0-32vcpu",
    }
    assert not m5a_names & new
    m4_names = {
        "cpu-gcp-tdx-1.23.0-4vcpu",
        "cpu-gcp-tdx-1.23.0-8vcpu-pd1",
        "cpu-gcp-snp-milan-1.23.0-4vcpu",
        "cpu-gcp-snp-milan-1.23.0-32vcpu",
    }
    assert not m4_names & new
    m34_names = {
        "cpu-gcp-tdx-1.22.3-4vcpu",
        "cpu-gcp-tdx-1.22.3-8vcpu-pd1",
        "cpu-gcp-snp-milan-1.22.3-4vcpu",
        "cpu-gcp-snp-milan-1.22.3-32vcpu",
    }
    assert not m34_names & new
    m32_names = {
        "cpu-gcp-tdx-1.22.2-4vcpu",
        "cpu-gcp-tdx-1.22.2-8vcpu-pd1",
        "cpu-gcp-snp-milan-1.22.2-4vcpu",
        "cpu-gcp-snp-milan-1.22.2-32vcpu",
    }
    assert not m32_names & new
    m31_names = {
        "cpu-gcp-tdx-1.22.1-4vcpu",
        "cpu-gcp-tdx-1.22.1-8vcpu-pd1",
        "cpu-gcp-snp-milan-1.22.1-4vcpu",
        "cpu-gcp-snp-milan-1.22.1-32vcpu",
    }
    assert not m31_names & new
    m3_names = {
        "cpu-gcp-tdx-1.22.0-4vcpu",
        "cpu-gcp-tdx-1.22.0-8vcpu-pd1",
        "cpu-gcp-snp-milan-1.22.0-4vcpu",
        "cpu-gcp-snp-milan-1.22.0-32vcpu",
    }
    assert not m3_names & new
    m2_names = {
        "cpu-gcp-tdx-1.21.0-4vcpu",
        "cpu-gcp-tdx-1.21.0-8vcpu-pd1",
        "cpu-gcp-snp-milan-1.21.0-4vcpu",
        "cpu-gcp-snp-milan-1.21.0-32vcpu",
    }
    assert not m2_names & new
    e2ee_names = {
        "cpu-gcp-tdx-1.20.0-4vcpu",
        "cpu-gcp-tdx-1.20.0-8vcpu-pd1",
        "cpu-gcp-snp-milan-1.20.0-4vcpu",
        "cpu-gcp-snp-milan-1.20.0-32vcpu",
    }
    assert not e2ee_names & new
    r9_r6_names = {
        "cpu-gcp-tdx-1.19.0-4vcpu",
        "cpu-gcp-tdx-1.19.0-8vcpu-pd1",
        "cpu-gcp-snp-milan-1.19.0-4vcpu",
        "cpu-gcp-snp-milan-1.19.0-32vcpu",
    }
    assert not r9_r6_names & new
    r8_r5_names = {
        "cpu-gcp-tdx-1.18.0-4vcpu",
        "cpu-gcp-tdx-1.18.0-8vcpu-pd1",
        "cpu-gcp-snp-milan-1.18.0-4vcpu",
        "cpu-gcp-snp-milan-1.18.0-32vcpu",
    }
    assert not r8_r5_names & new
    r7_r4_names = {
        "cpu-gcp-tdx-1.17.0-4vcpu",
        "cpu-gcp-tdx-1.17.0-8vcpu-pd1",
        "cpu-gcp-snp-milan-1.17.0-4vcpu",
        "cpu-gcp-snp-milan-1.17.0-32vcpu",
    }
    assert not r7_r4_names & new
    r6_r3_names = {
        "cpu-gcp-tdx-1.16.0-4vcpu",
        "cpu-gcp-tdx-1.16.0-8vcpu-pd1",
        "cpu-gcp-snp-milan-1.16.0-4vcpu",
        "cpu-gcp-snp-milan-1.16.0-32vcpu",
    }
    assert not r6_r3_names & new
    r5_r2_names = {
        "cpu-gcp-tdx-1.15.0-4vcpu",
        "cpu-gcp-tdx-1.15.0-8vcpu-pd1",
        "cpu-gcp-snp-milan-1.15.0-4vcpu",
        "cpu-gcp-snp-milan-1.15.0-32vcpu",
    }
    assert not r5_r2_names & new
    lock = json.loads(
        (REPO / f"guest-tools/build-inputs/cpu-{version}.json").read_bytes()
    )
    assert lock["source_identity"] == version
    release = yaml.safe_load((GUEST / "vars/cpu-release.yml").read_text("utf-8"))
    template = release["cpu_build_inputs_lock_path"]
    sandbox = _render(template, playbook_dir="P", sandbox_node=True, **release)
    assert sandbox == f"P/../../../guest-tools/build-inputs/cpu-{version}.json"
    shared = (GUEST / "VERSION").read_text().strip()
    assert shared != version
    other = _render(template, playbook_dir="P", sandbox_node=False, **release)
    assert other == f"P/../../../guest-tools/build-inputs/cpu-{shared}.json"


def test_the_sandbox_inventories_carry_the_sandbox_release_label():
    """The sandbox images take vars/cpu-release.yml's sandbox_release as their label (and the
    lock of that label), not ansible/guest/VERSION: each sandbox inventory sets vm_version on
    the build host to it, the OpenShell variant with its own -os<N> suffix; no other inventory sets
    sandbox_node."""
    release = yaml.safe_load((GUEST / "vars/cpu-release.yml").read_text("utf-8"))
    label = release["sandbox_release"]
    for path in SANDBOXES:
        document = yaml.safe_load(path.read_text("utf-8"))["all"]
        host = document["children"]["host"]["hosts"]["localhost"]
        if path == SANDBOX_VARIANT:
            # the variant's own -os<N> suffix, as its inventory sets it
            suffix = host["vm_version"][len(label) :]
            assert host["vm_version"].startswith(label), path.name
            assert suffix[:3] == "-os" and suffix[3:].isdigit(), path.name
            assert not suffix[3:].startswith("0"), path.name
        else:
            assert host["vm_version"] == label, path.name
        assert "vm_version" not in document["vars"], path.name


def test_the_playbook_binds_a_sandbox_build_to_the_committed_sandbox_lock(tmp_path):
    """cpu-tee-vm.yml's first play requires the lock of the committed sandbox_release for a
    sandbox build (read from the committed vars file, so an extra-var cannot re-point it) and
    the lock of ansible/guest/VERSION for every other build."""
    import os

    plays = yaml.safe_load(PLAYBOOK.read_text("utf-8"))
    task = next(
        task
        for task in plays[0]["tasks"]
        if task.get("name")
        == "Require this checkout's tooling and its committed CPU build-input lock"
    )
    that = task["ansible.builtin.assert"]["that"]
    environment = Environment(undefined=StrictUndefined)
    environment.filters["bool"] = _bool
    environment.filters["realpath"] = os.path.realpath
    environment.filters["from_yaml"] = yaml.safe_load
    environment.globals["lookup"] = lambda kind, path: Path(path).read_text("utf-8")
    playbooks = str(GUEST / "playbooks")
    lock = playbooks + "/../../../guest-tools/build-inputs/cpu-{}.json"
    release = yaml.safe_load((GUEST / "vars/cpu-release.yml").read_text("utf-8"))
    shared = (GUEST / "VERSION").read_text().strip()

    def holds(**variables):
        base = {"playbook_dir": playbooks, "repo_root": playbooks + "/../../.."}
        return all(
            environment.compile_expression(item)(**base, **variables) for item in that
        )

    sandbox_lock = lock.format(release["sandbox_release"])
    assert holds(sandbox_node=True, cpu_build_inputs_lock_path=sandbox_lock)
    assert not holds(sandbox_node=True, cpu_build_inputs_lock_path=lock.format(shared))
    assert holds(sandbox_node=False, cpu_build_inputs_lock_path=lock.format(shared))
    assert not holds(sandbox_node=False, cpu_build_inputs_lock_path=sandbox_lock)
    assert holds(cpu_build_inputs_lock_path=lock.format(shared))
    copy = tmp_path / Path(sandbox_lock).name
    copy.write_bytes(Path(sandbox_lock).read_bytes())
    assert not holds(sandbox_node=True, cpu_build_inputs_lock_path=str(copy))
    lock_bytes = json.loads(Path(sandbox_lock).read_bytes())
    assert lock_bytes["source_identity"] == release["sandbox_release"]
