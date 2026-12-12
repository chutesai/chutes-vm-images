"""The sandbox class's AMD SEV-SNP image.

The sandbox-node role admits tee_type tdx and sev-snp, installs the RTMR3 drop-in on TDX only,
loads sev-guest on SEV-SNP and refuses an SEV-SNP build whose platform policy is not explicit;
``ansible/guest/inventory.sandbox-snp-gcp.yml`` is the snp-gcp
image plus the class, with the SNP platform policy set explicitly; ``tools/sandbox-image/build.sh
--tee tdx|sev-snp`` selects the inventory, the output environment and the default row.
Function-based tests.
"""

from __future__ import annotations

import json
import os
import subprocess
import warnings
from pathlib import Path

import pytest
import yaml
from jinja2 import Environment, StrictUndefined

REPO = Path(__file__).resolve().parents[3]
# The images' outputs are named after the sandbox release label (<version>.qcow2).
GUEST_VERSION = yaml.safe_load(
    (REPO / "ansible/guest/vars/cpu-release.yml").read_text("utf-8")
)["sandbox_release"]
GUEST = REPO / "ansible" / "guest"
ROLE = GUEST / "roles" / "sandbox-node"
PLAYBOOK = GUEST / "playbooks" / "cpu-tee-vm.yml"
BUILD = REPO / "tools" / "sandbox-image" / "build.sh"
SNP_ASSETS = REPO / "tests" / "assets" / "snp"
SANDBOX_TDX = GUEST / "inventory.sandbox-tdx-gcp.yml"
SANDBOX_SNP = GUEST / "inventory.sandbox-snp-gcp.yml"
INVENTORIES = {"tdx": SANDBOX_TDX, "sev-snp": SANDBOX_SNP}
UNITS = ("chutes-sandboxd@", "chutes-sandboxd-warm@", "chutes-sandbox-egress@")
RTMR3_DROP_IN = "30-require-rtmr3.conf"
BOOT_GATE_DROP_IN = "30-require-boot-hardening.conf"
MODULES_LOAD = "/etc/modules-load.d/chutes-sandbox.conf"
# The SEV-SNP platform policy GCP N2D reports (tests/assets/snp/gcp-report*.bin) and the dev floor
# of the existing GCP SNP offer pins.
SNP_POLICY = {
    "snp_processor_model": "Milan",
    "snp_guest_policy": "0x30000",
    "snp_expected_vmpl": 0,
    "snp_min_tcb": "bootloader=4,tee=0,snp=29,microcode=222",
}
DEV_FLOOR = {"bootloader": 4, "tee": 0, "snp": 29, "microcode": 222}
# The values the sandbox endpoints overlay and the validator CA would supply (any defined value).
OVERLAY = {
    "sandbox_platform_endpoint_names": ["sandbox-api.example"],
    "sandbox_platform_endpoint_cidrs": ["198.51.100.10/32"],
    "sandbox_dns_upstreams": [],
    "sandbox_mirror_endpoint": "198.51.100.10:5002",
    "sandbox_api_endpoint": "198.51.100.10:9443",
    "chutes_sandbox_client_cert_src": "/inputs/sandbox-api-client.crt",
    "chutes_validator_ca_src": "/inputs/validator-ca.crt",
}


def _bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value == 1
    return str(value).strip().lower() in ("yes", "on", "1", "true")


def _environment() -> Environment:
    environment = Environment(undefined=StrictUndefined)
    environment.filters["bool"] = _bool
    environment.filters["to_json"] = json.dumps  # ansible's to_json, its default form
    return environment


def _evaluate(expression: str, variables: dict):
    """An ansible condition or a ``{{ ... }}`` value, as an expression over ``variables``."""
    text = str(expression).strip()
    if text.startswith("{{") and text.endswith("}}"):
        text = text[2:-2]
    return _environment().compile_expression(text)(**variables)


def _vars(path: Path) -> dict:
    return yaml.safe_load(path.read_text("utf-8"))["all"]["vars"]


def _tasks() -> list[dict]:
    return yaml.safe_load((ROLE / "tasks" / "main.yml").read_text("utf-8"))


def _class_assertion() -> list[str]:
    (gate,) = [
        task
        for task in _tasks()
        if task["name"].startswith("Require the sandbox class build")
    ]
    return gate["ansible.builtin.assert"]["that"]


def _with_owner_connect(variables: dict) -> dict:
    """``variables`` with the group's owner_connect rendered over them."""
    group = yaml.safe_load(
        (GUEST / "playbooks" / "group_vars" / "all.yml").read_text("utf-8")
    )
    owner_connect = yaml.safe_load(
        _environment().from_string(group["owner_connect"]).render(**variables)
    )
    return {**variables, "owner_connect": owner_connect}


def _build_variables(tee: str) -> dict:
    """A sandbox build of ``tee``: its inventory, the overlay and the group's owner_connect."""
    return _with_owner_connect({**_vars(INVENTORIES[tee]), **OVERLAY})


def _build_input_refusals(variables: dict) -> dict[str, list[str]]:
    """The role's build-input assertions, the assert tasks it runs before anything else: each
    one that runs for ``variables`` (its ``when`` holds) -> the conditions that fail.
    """
    refusals = {}
    for task in _tasks():
        module = task.get("ansible.builtin.assert")
        if module is None:
            break
        conditions = task.get("when", [])
        conditions = conditions if isinstance(conditions, list) else [conditions]
        if all(_evaluate(condition, variables) for condition in conditions):
            refusals[task["name"]] = [
                condition
                for condition in module["that"]
                if not _evaluate(condition, variables)
            ]
    return refusals


def _installed(variables: dict) -> dict[str, dict]:
    """Every file the role's copy tasks install for ``variables``: destination -> its source
    path or inline content (tasks with a computed loop, the package copy, are left out).
    """
    defaults = yaml.safe_load((ROLE / "defaults" / "main.yml").read_text("utf-8"))
    variables = {
        **defaults,
        **variables,
        "role_path": str(ROLE),
        "playbook_dir": str(GUEST / "playbooks"),
        "sandbox_staging": {"path": "/staging"},
    }
    installed = {}
    for task in _tasks():
        module = task.get("ansible.builtin.copy")
        if module is None:
            continue
        conditions = task.get("when", [])
        conditions = conditions if isinstance(conditions, list) else [conditions]
        if not all(_evaluate(condition, variables) for condition in conditions):
            continue
        items = task.get("loop", [None])
        if not isinstance(items, list):
            continue
        for item in items:
            context = {**variables, "item": item}
            destination = _environment().from_string(module["dest"]).render(**context)
            source = module.get("src")
            installed[destination] = {
                "src": (
                    None
                    if source is None
                    else _environment().from_string(source).render(**context)
                ),
                "content": module.get("content"),
            }
    return installed


# The role --------------------------------------------------------------------------------------


@pytest.mark.parametrize("tee", ["tdx", "sev-snp"])
def test_the_role_admits_each_sandbox_inventory(tee):
    variables = _build_variables(tee)
    assert variables["owner_connect"] is False
    for condition in _class_assertion():
        assert _evaluate(condition, variables) is True, condition


@pytest.mark.parametrize(
    ("tee", "admitted"),
    [
        ("tdx", True),
        ("sev-snp", True),
        ("snp", False),
        ("amd-snp", False),
        ("TDX", False),
        ("sev_snp", False),
        ("", False),
        ("sgx", False),
        (None, False),
    ],
)
def test_the_role_admits_tdx_and_sev_snp_only(tee, admitted):
    """The class assertion over a TDX sandbox build with only tee_type changed (None: unset):
    tdx and sev-snp pass, and anything else fails the TEE condition alone."""
    variables = _build_variables("tdx")
    if tee is None:
        variables.pop("tee_type")
    else:
        variables["tee_type"] = tee
    conditions = _class_assertion()
    failed = [
        condition for condition in conditions if not _evaluate(condition, variables)
    ]
    tee_conditions = [condition for condition in conditions if "tee_type" in condition]
    assert len(tee_conditions) == 1
    assert failed == ([] if admitted else tee_conditions)


CLASS_GATE = (
    "Require the sandbox class build (no owner access, the 8443 quote front kept)"
)
SNP_POLICY_GATE = "Require the explicit SEV-SNP platform policy (SEV-SNP only)"


@pytest.mark.parametrize("tee", ["tdx", "sev-snp"])
def test_each_sandbox_inventory_passes_the_build_input_gates(tee):
    """Both sandbox inventories pass every build-input assertion; the SEV-SNP policy one runs
    on SEV-SNP only (a TDX image signs no snp_platform_policy)."""
    refusals = _build_input_refusals(_build_variables(tee))
    expected = {CLASS_GATE: []}
    if tee == "sev-snp":
        expected[SNP_POLICY_GATE] = []
    assert refusals == expected


@pytest.mark.parametrize("value", ["unset", "", None], ids=["unset", "empty", "null"])
@pytest.mark.parametrize("key", sorted(SNP_POLICY))
def test_a_sandbox_snp_build_needs_each_platform_policy_value_explicit(key, value):
    """The platform-policy rule holds by construction, not by the inventory alone: a sandbox SEV-SNP
    build whose overlay or extra vars unset or empty one snp_* value is refused before the prepare
    task could fall back to its default or chutes-attest's baseline floor."""
    variables = _build_variables("sev-snp")
    if value == "unset":
        variables.pop(key)
    else:
        variables[key] = value
    refusals = _build_input_refusals(variables)
    assert refusals[CLASS_GATE] == []
    (refused,) = refusals[SNP_POLICY_GATE]
    assert key in refused


def test_the_snp_gcp_inventory_switched_to_the_class_by_hand_is_refused():
    """``-i inventory.snp-gcp.yml -e sandbox_node=true`` plus the overlay and one row passes the
    class assertion but sets no platform policy: every snp_* condition refuses it."""
    variables = _with_owner_connect(
        {
            **_vars(GUEST / "inventory.snp-gcp.yml"),
            **OVERLAY,
            "sandbox_node": True,
            "gcp_prediction_rows": ["4=n2d-standard-4"],
        }
    )
    refusals = _build_input_refusals(variables)
    assert refusals[CLASS_GATE] == []
    named = [
        [key for key in SNP_POLICY if key in refused]
        for refused in refusals[SNP_POLICY_GATE]
    ]
    assert sorted(named) == sorted([key] for key in SNP_POLICY)


@pytest.mark.parametrize("tee", ["tdx", "sev-snp"])
def test_the_boot_gate_drop_in_guards_both_units_on_both_tees(tee):
    installed = _installed(_build_variables(tee))
    for unit in UNITS:
        drop_in = installed[f"/etc/systemd/system/{unit}.service.d/{BOOT_GATE_DROP_IN}"]
        assert Path(drop_in["src"]).resolve() == (
            GUEST / "roles" / "security" / "files" / BOOT_GATE_DROP_IN
        )


def test_the_rtmr3_drop_in_is_installed_on_tdx_only():
    tdx = _installed(_build_variables("tdx"))
    snp = _installed(_build_variables("sev-snp"))
    for unit in UNITS:
        destination = f"/etc/systemd/system/{unit}.service.d/{RTMR3_DROP_IN}"
        assert Path(tdx[destination]["src"]).resolve() == (
            GUEST / "roles" / "rtmr3-measure" / "files" / "rtmr3-require.conf"
        )
        assert destination not in snp
    assert not any(RTMR3_DROP_IN in destination for destination in snp)


@pytest.mark.parametrize("tee", ["tdx", "sev-snp"])
def test_the_rtmr3_drop_in_follows_the_playbooks_rtmr3_play(tee):
    """The drop-in requires rtmr3-extend.service, which only the rtmr3-measure play installs: the
    role installs it exactly when the playbook includes that role for the build's TEE.
    """
    plays = yaml.safe_load(PLAYBOOK.read_text("utf-8"))
    (include,) = [
        task
        for play in plays
        for task in play.get("tasks", [])
        if task.get("ansible.builtin.include_role", {}).get("name") == "rtmr3-measure"
    ]
    variables = _build_variables(tee)
    measured = _evaluate(include["when"], variables)
    installed = _installed(variables)
    assert measured is (tee == "tdx")
    for unit in UNITS:
        destination = f"/etc/systemd/system/{unit}.service.d/{RTMR3_DROP_IN}"
        assert (destination in installed) is measured


def test_sev_guest_is_loaded_at_boot_on_sev_snp_only():
    snp = _installed(_build_variables("sev-snp"))
    assert snp[MODULES_LOAD] == {"src": None, "content": "sev-guest\n"}
    assert MODULES_LOAD not in _installed(_build_variables("tdx"))
    # the agent's TEE check reads that module's device node
    from chutes_sandbox.measured import TEE_DEVICE_NODES

    assert TEE_DEVICE_NODES["sev-snp"] == "/dev/sev-guest"


def test_the_role_renders_the_snp_member_shape():
    (render,) = [
        task for task in _tasks() if task["name"].startswith("Render and check")
    ]
    argv = render["ansible.builtin.command"]["argv"]
    variables = _build_variables("sev-snp")
    rendered = {
        flag: _environment().from_string(argv[argv.index(flag) + 1]).render(**variables)
        for flag in ("--tee-type", "--shapes")
    }
    # The isolated and the shared SEV-SNP shape, one image
    assert rendered == {
        "--tee-type": "sev-snp",
        "--shapes": json.dumps(["4=n2d-standard-4", "32=n2d-standard-32"]),
    }
    from chutes_sandbox_common import sandbox_session as ss

    assert ss.SHAPES_V3[("sev-snp", "n2d-standard-4")] == 4
    assert ss.SHAPES_V4[("sev-snp", "n2d-standard-4")]["vcpus"] == 4
    assert ss.SHAPES_V4[("sev-snp", "n2d-standard-32")]["vcpus"] == 32
    assert ss.TSC_PROTECTION_V3["sev-snp"] == "none"


# The inventory ---------------------------------------------------------------------------------


def test_the_snp_inventory_is_snp_gcp_plus_the_class():
    sandbox = _vars(SANDBOX_SNP)
    snp_gcp = _vars(GUEST / "inventory.snp-gcp.yml")
    added = {
        "sandbox_node",
        "gcp_prediction_rows",
        "verity_scratch_part_mb",
        # The shared shape's slot ports
        "chutes_ingress_slot_tcp",
        # No runtime events: members are verified against their boot-chain RTMR3
        "chutes_runtime_events",
        *SNP_POLICY,
    }
    assert set(sandbox) == set(snp_gcp) | added
    assert sandbox["chutes_runtime_events"] is False
    for key in snp_gcp:
        if key == "build_env":
            continue
        assert sandbox[key] == snp_gcp[key], key
    assert sandbox["build_env"] == "sandbox-gcp-snp"
    assert sandbox["sandbox_node"] is True
    assert sandbox["cpu_only"] is True
    assert sandbox["tee_type"] == "sev-snp" and sandbox["provider"] == "gcp"
    assert sandbox["attestation_standalone"] is True
    assert sandbox["debug_build"] is False
    # The isolated and the shared shape; the GCP checks kept the 32-vCPU row (no n2d-standard-16
    # fallback), and the SEV-SNP row names no topology
    assert sandbox["gcp_prediction_rows"] == ["4=n2d-standard-4", "32=n2d-standard-32"]
    assert sandbox["chutes_ingress_slot_tcp"] == "8100-8180"


def test_the_two_sandbox_inventories_differ_only_by_tee():
    tdx = _vars(SANDBOX_TDX)
    snp = _vars(SANDBOX_SNP)
    assert set(snp) == set(tdx) | set(SNP_POLICY)
    differing = {key for key in tdx if tdx[key] != snp[key]}
    # the shapes, and so the shared shape's slot ports, are the TEE's
    assert differing == {
        "tee_type",
        "build_env",
        "gcp_prediction_rows",
        "chutes_ingress_slot_tcp",
    }
    assert snp["verity_scratch_part_mb"] == tdx["verity_scratch_part_mb"] == 31744


def test_the_snp_inventory_sets_the_platform_policy_explicitly():
    sandbox = _vars(SANDBOX_SNP)
    assert {key: sandbox[key] for key in SNP_POLICY} == SNP_POLICY
    assert not any(key.startswith("snp_") for key in _vars(SANDBOX_TDX))


def _prepare_task() -> dict:
    plays = yaml.safe_load(PLAYBOOK.read_text("utf-8"))
    (task,) = [
        task
        for play in plays
        for task in play.get("tasks", [])
        if task.get("name")
        == "Prepare unsigned canonical GCP provenance from the build-time prediction"
    ]
    return task


def _provenance_script():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "k4_guest_image_provenance",
        REPO / "guest-tools" / "scripts" / "guest-image-provenance.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_prepare_task_signs_the_inventorys_policy_with_no_baseline_lookup(
    monkeypatch,
):
    """With every value explicit the prepared provenance's
    ``snp_platform_policy`` needs no chutes-attest import for the TCB baseline."""
    variables = {
        **_build_variables("sev-snp"),
        "gce_firmware_index_path": "/build/gce-firmware-index.json",
        # the task's own value: final_img_path | splitext | first
        "reproduction_base": "/build/images/sandbox-gcp-snp/1.15.0",
    }
    task = _prepare_task()
    for name in (
        "reproduction_is_snp",
        "reproduction_snp_platform_policy_args",
        "reproduction_measurement_args",
    ):
        variables[name] = _evaluate(task["vars"][name], variables)
    arguments = variables["reproduction_measurement_args"]
    flags = {
        flag: arguments[arguments.index(flag) + 1]
        for flag in (
            "--processor-model",
            "--snp-policy",
            "--snp-expected-vmpl",
            "--snp-min-tcb",
        )
    }
    assert flags == {
        "--processor-model": "Milan",
        "--snp-policy": "0x30000",
        "--snp-expected-vmpl": "0",
        "--snp-min-tcb": "bootloader=4,tee=0,snp=29,microcode=222",
    }
    provenance = _provenance_script()

    def no_lookup():
        raise AssertionError("the build looked up chutes-attest's baseline")

    monkeypatch.setattr(provenance, "_snp_policy_module", no_lookup)
    block = provenance.gcp_snp_platform_policy(
        processor_model=flags["--processor-model"],
        policy=provenance.parse_snp_policy(flags["--snp-policy"]),
        expected_vmpl=int(flags["--snp-expected-vmpl"]),
        min_tcb=provenance.parse_min_tcb(flags["--snp-min-tcb"]),
    )
    assert block == {
        "processor_model": "Milan",
        "policy": 0x30000,
        "expected_vmpl": 0,
        "min_tcb": DEV_FLOOR,
    }


def test_the_platform_policy_is_what_gcp_n2d_reports():
    """The real GCP N2D reports (byte copies of chutes-api tests/assets/snp/) show the
    inventory's policy and VMPL, report the dev floor as their TCB, and chain to the Milan ARK.
    """
    from chutes_attest import snp_verify
    from chutes_attest.snp_quote import parse_snp_report

    provenance = _provenance_script()
    sandbox = _vars(SANDBOX_SNP)
    policy = provenance.parse_snp_policy(sandbox["snp_guest_policy"])
    floor = provenance.parse_min_tcb(sandbox["snp_min_tcb"])
    assert floor == DEV_FLOOR
    for name in ("gcp-report.bin", "gcp-report-2.bin"):
        report = parse_snp_report((SNP_ASSETS / name).read_bytes())
        assert report.policy == policy, name
        assert report.vmpl == sandbox["snp_expected_vmpl"], name
        assert report.reported_tcb_parts == floor, name
        assert not report.debug_enabled, name
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the real VCEK's serial 0
        _vcek, _ask, ark = snp_verify.parse_ghcb_cert_table(
            (SNP_ASSETS / "gcp-aux.bin").read_bytes()
        )
        assert snp_verify._pin_ark(ark, sandbox["snp_processor_model"]) == "Milan"


# tools/sandbox-image/build.sh --tee ------------------------------------------------------------


def _build(*arguments):
    return subprocess.run(
        ["bash", str(BUILD), *arguments],
        capture_output=True,
        text=True,
        cwd="/",
        env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"},
    )


def _checkout(tmp_path: Path, inventories=tuple(INVENTORIES.values())) -> Path:
    source = tmp_path / "chutes-vm-images"
    (source / "ansible" / "guest").mkdir(parents=True)
    for inventory in inventories:
        (source / "ansible" / "guest" / inventory.name).write_text("all: {}\n")
    git = ["git", "-C", str(source), "-c", "user.name=t"]
    git += ["-c", "user.email=t@example.invalid"]
    for step in (["init", "-q"], ["add", "-A"], ["commit", "-q", "-m", "x"]):
        subprocess.run(git + step, check=True, capture_output=True)
    return source


def _arguments(tmp_path: Path, source: Path, *tee: str) -> list[str]:
    for name in ("identity.yml", "endpoints.yml", "python.tar.gz", "firmware.json"):
        (tmp_path / name).write_text("x\n")
    (tmp_path / "ref").write_text("reference-build-1\n")
    return [
        *tee,
        "--source",
        str(source),
        "--out",
        str(tmp_path / "out"),
        "--overlay",
        str(tmp_path / "identity.yml"),
        "--overlay",
        str(tmp_path / "endpoints.yml"),
        "--python-archive",
        str(tmp_path / "python.tar.gz"),
        "--firmware-index",
        str(tmp_path / "firmware.json"),
        "--reference-build",
        str(tmp_path / "ref"),
        "--dry-run",
    ]


def _extra_vars(argv: list[str]) -> list[str]:
    return [argv[i + 1] for i, value in enumerate(argv) if value == "-e"]


@pytest.mark.parametrize("tee", ["tdx", "sev-snp"])
def test_the_tee_selects_the_inventory_and_the_default_row(tmp_path, tee):
    source = _checkout(tmp_path)
    result = _build(*_arguments(tmp_path, source, "--tee", tee))
    assert result.returncode == 0, result.stderr
    argv = result.stdout.splitlines()
    assert argv[5:8] == ["-i", INVENTORIES[tee].name, "playbooks/cpu-tee-vm.yml"]
    rows = _vars(INVENTORIES[tee])["gcp_prediction_rows"]
    assert _extra_vars(argv)[-1] == json.dumps({"gcp_prediction_rows": rows})
    # The TEE's isolated and shared shapes
    shapes = {
        "tdx": ["4=c3-standard-4", "8=c3-standard-8:pd1"],
        "sev-snp": ["4=n2d-standard-4", "32=n2d-standard-32"],
    }
    assert rows == shapes[tee]


@pytest.mark.parametrize("tee", ["tdx", "sev-snp"])
def test_explicit_prediction_rows_replace_the_tees_default(tmp_path, tee):
    source = _checkout(tmp_path)
    rows = '["4=n2d-standard-4", "8=n2d-standard-8"]'
    result = _build(
        *_arguments(tmp_path, source, "--tee", tee), "--prediction-rows", rows
    )
    assert result.returncode == 0, result.stderr
    assert _extra_vars(result.stdout.splitlines())[-1] == (
        '{"gcp_prediction_rows": ' + rows + "}"
    )


@pytest.mark.parametrize(
    "tee",
    [(), ("--tee", "snp"), ("--tee", "amd-snp"), ("--tee", "TDX"), ("--tee", "sgx")],
    ids=["none", "snp", "amd-snp", "TDX", "sgx"],
)
def test_the_build_kit_refuses_a_missing_or_unknown_tee(tmp_path, tee):
    source = _checkout(tmp_path)
    result = _build(*_arguments(tmp_path, source, *tee))
    assert result.returncode == 2
    assert result.stdout == ""
    assert "usage: build.sh --tee tdx|sev-snp" in result.stderr


def test_the_build_kit_refuses_an_empty_tee(tmp_path):
    source = _checkout(tmp_path)
    result = _build(*_arguments(tmp_path, source, "--tee", ""))
    assert result.returncode != 0 and result.stdout == ""


def test_the_tee_names_the_inventory_the_checkout_must_carry(tmp_path):
    source = _checkout(tmp_path, inventories=(SANDBOX_TDX,))
    assert _build(*_arguments(tmp_path, source, "--tee", "tdx")).returncode == 0
    result = _build(*_arguments(tmp_path, source, "--tee", "sev-snp"))
    assert result.returncode == 1
    assert "not a chutes-vm-images checkout" in result.stderr


@pytest.mark.parametrize(("tee", "other"), [("tdx", "sev-snp"), ("sev-snp", "tdx")])
def test_the_tee_selects_the_output_environment(tmp_path, tee, other):
    """The build's outputs are out/image/<build_env>: a leftover of that environment
    refuses the TEE's build, and the other TEE's environment does not."""
    source = _checkout(tmp_path)
    environment = _vars(INVENTORIES[tee])["build_env"]
    assert environment == {"tdx": "sandbox-gcp-tdx", "sev-snp": "sandbox-gcp-snp"}[tee]
    os.makedirs(source / "out" / "image" / environment)  # empty: still clean
    result = _build(*_arguments(tmp_path, source, "--tee", tee))
    assert result.returncode == 1
    assert f"out/image/{environment} exists" in result.stderr
    assert _build(*_arguments(tmp_path, source, "--tee", other)).returncode == 0


# tools/sandbox-image/build.sh after the playbook ----------------------------------- A real GCP
# build leaves the prepare phase's checkpoint <version>-prepared.qcow2 beside the final
# <version>.qcow2 (staging TDX r4, 2026-10-31: "expected one qcow2"). Fakes stand in for
# ansible-playbook (it writes the build environment's outputs) and guestfish (it records the image
# it was given and hands back the root's dbx).

_FAKE_PLAYBOOK = """#!/bin/bash
set -eu
case " $* " in *sandbox-snp-gcp*) env=sandbox-gcp-snp ;; *) env=sandbox-gcp-tdx ;; esac
out=../../out/image/$env
mkdir -p "$out"
printf final > "$out/{version}.qcow2"
printf prepared > "$out/{version}-prepared.qcow2"
for extra in ${FAKE_EXTRA_IMAGES:-}; do printf extra > "$out/$extra"; done
printf 'dbx\\n' > "$out/dbxupdate_x64.bin"
"""

_FAKE_GUESTFISH = """#!/bin/bash
set -eu
printf '%s\\n' "$*" >> "$FAKE_LOG"
case " $* " in
  *" findfs-label chutes-root"*) echo /dev/sda1 ;;
  *" download "*) printf 'dbx\\n' > "${@: -1}" ;;
esac
"""


def _fake_bin(tmp_path: Path) -> Path:
    fake = tmp_path / "bin"
    fake.mkdir()
    playbook = _FAKE_PLAYBOOK.replace("{version}", GUEST_VERSION)
    for name, body in (("ansible-playbook", playbook), ("guestfish", _FAKE_GUESTFISH)):
        (fake / name).write_text(body)
        (fake / name).chmod(0o755)
    return fake


def _real_build(tmp_path: Path, tee: str, **env: str):
    source = _checkout(tmp_path)
    arguments = [a for a in _arguments(tmp_path, source, "--tee", tee) if a != "--dry-run"]
    return subprocess.run(
        ["bash", str(BUILD), *arguments],
        capture_output=True,
        text=True,
        cwd="/",
        env={
            "PATH": f"{_fake_bin(tmp_path)}:/usr/bin:/bin",
            "LANG": "C.UTF-8",
            "FAKE_LOG": str(tmp_path / "guestfish.log"),
            **env,
        },
    )


@pytest.mark.parametrize("tee", ["tdx", "sev-snp"])
def test_the_build_seals_the_final_image_beside_the_prepared_checkpoint(tmp_path, tee):
    result = _real_build(tmp_path, tee)
    assert result.returncode == 0, result.stderr
    out = tmp_path / "out"
    calls = (tmp_path / "guestfish.log").read_text().splitlines()
    assert len(calls) == 2
    assert all(
        call.startswith(f"--ro -a {out}/{GUEST_VERSION}.qcow2 run :") for call in calls
    )
    assert (out / "dbxupdate_x64.root.bin").read_text() == "dbx\n"
    sums = (out / "SHA256SUMS.outputs").read_text()
    assert (
        f"  {GUEST_VERSION}.qcow2\n" in sums
        and f"  {GUEST_VERSION}-prepared.qcow2\n" in sums
    )


def test_the_build_still_refuses_two_final_images(tmp_path):
    result = _real_build(tmp_path, "tdx", FAKE_EXTRA_IMAGES="9.9.9.qcow2")
    assert result.returncode == 1
    assert "expected one final qcow2" in result.stderr
    assert not (tmp_path / "guestfish.log").exists()
