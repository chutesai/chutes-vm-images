"""``tools/sandbox-image/build.sh --tee tdx --site vms --variant openshell``: the OpenShell
variant's site image.

The variant selects its own inventory (``inventory.sandbox-openshell-tdx-gcp-vms.yml``) and output
environment (``sandbox-openshell-gcp-tdx-vms``, the inventory's ``build_env``), keeps every
``--site`` rule (no overlay, extra var or prediction rows; the staged inputs as data only) and is a
TDX site build only. Function-based tests; the build itself is faked, nothing is built.
"""

from __future__ import annotations

import json

import pytest

from .test_site_build import (
    _FAKE_GUESTFISH,
    _FAKE_PLAYBOOK,
    GUEST,
    REFERENCE,
    _checkout,
    _class_assertion,
    _evaluate,
    _extra_vars,
    _inputs,
    _run,
    _vars,
    _with_owner_connect,
)

INVENTORY = "inventory.sandbox-openshell-tdx-gcp-vms.yml"
ENVIRONMENT = "sandbox-openshell-gcp-tdx-vms"
STANDARD = "inventory.sandbox-tdx-gcp-vms.yml"


def _variant_checkout(tmp_path):
    return _checkout(
        tmp_path,
        {
            name: (GUEST / name).read_text("utf-8")
            for name in (INVENTORY, STANDARD, "inventory.sandbox-tdx-gcp.yml")
        },
    )


def _arguments(tmp_path, source, *extra, tee="tdx", site=("--site", "vms")):
    return [
        "--tee",
        tee,
        *site,
        "--variant",
        "openshell",
        "--source",
        str(source),
        "--out",
        str(tmp_path / "out"),
        *_inputs(tmp_path),
        *extra,
    ]


def test_the_variant_selects_its_inventory_and_passes_only_the_staged_inputs(tmp_path):
    source = _variant_checkout(tmp_path)
    result = _run(*_arguments(tmp_path, source, "--dry-run"))
    assert result.returncode == 0, result.stderr
    argv = result.stdout.splitlines()
    assert argv[5:8] == ["-i", INVENTORY, "playbooks/cpu-tee-vm.yml"]
    assert _extra_vars(argv) == [
        "auto_approve=true",
        json.dumps({"guest_python_archive_src": str(tmp_path / "python.tar.gz")}),
        json.dumps({"gce_firmware_index_path": str(tmp_path / "firmware.json")}),
        json.dumps({"gcp_reference_build": REFERENCE}),
    ]
    variables = _vars(GUEST / INVENTORY)
    assert variables["build_env"] == ENVIRONMENT
    assert variables["sandbox_openshell"] is True
    # The standard site build is unchanged by the option's existence.
    standard = [
        a
        for a in _arguments(tmp_path, source, "--dry-run")
        if a not in ("--variant", "openshell")
    ]
    assert _run(*standard).stdout.splitlines()[5:7] == ["-i", STANDARD]


def test_the_variants_output_environment_is_its_inventorys(tmp_path):
    """Its leftover refuses the variant build; the standard site image's does not."""
    source = _variant_checkout(tmp_path)
    (source / "out" / "image" / "sandbox-gcp-tdx-vms").mkdir(parents=True)
    assert _run(*_arguments(tmp_path, source, "--dry-run")).returncode == 0
    (source / "out" / "image" / ENVIRONMENT).mkdir(parents=True)
    result = _run(*_arguments(tmp_path, source, "--dry-run"))
    assert result.returncode == 1
    assert f"out/image/{ENVIRONMENT} exists" in result.stderr


def test_the_variant_build_moves_its_environment_out_of_the_checkout(tmp_path):
    fake = tmp_path / "bin"
    fake.mkdir()
    for name, body in (
        ("ansible-playbook", _FAKE_PLAYBOOK),
        ("guestfish", _FAKE_GUESTFISH),
    ):
        (fake / name).write_text(body)
        (fake / name).chmod(0o755)
    source = _variant_checkout(tmp_path)
    result = _run(*_arguments(tmp_path, source), path=f"{fake}:/usr/bin:/bin")
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "out" / "1.14.0.qcow2").read_text() == "final"
    assert not (source / "out" / "image" / ENVIRONMENT).exists()


@pytest.mark.parametrize(
    ("tee", "site"),
    [("sev-snp", ("--site", "vms")), ("tdx", ())],
    ids=["sev-snp", "no-site"],
)
def test_the_variant_is_a_tdx_site_build_only(tmp_path, tee, site):
    source = _variant_checkout(tmp_path)
    extra = () if site else ("--overlay", str(tmp_path / "overlay.yml"))
    arguments = _arguments(tmp_path, source, *extra, "--dry-run", tee=tee, site=site)
    result = _run(*arguments)
    assert result.returncode == 2 and result.stdout == ""
    assert (
        "--variant openshell is built with --tee tdx --site vms only" in result.stderr
    )


@pytest.mark.parametrize("variant", ["OpenShell", "openshell-v2", "standard", "x"])
def test_an_unknown_variant_is_refused(tmp_path, variant):
    source = _variant_checkout(tmp_path)
    arguments = _arguments(tmp_path, source, "--dry-run")
    arguments[arguments.index("openshell")] = variant
    result = _run(*arguments)
    assert result.returncode == 2 and result.stdout == ""
    assert "usage: build.sh --tee tdx|sev-snp" in result.stderr


@pytest.mark.parametrize(
    "extra",
    [
        ("--overlay", "OVERLAY"),
        ("--extra-var", "identity_dir=/srv/identity"),
        ("--prediction-rows", '["4=c3-standard-4"]'),
    ],
    ids=["overlay", "extra-var", "prediction-rows"],
)
def test_the_variant_keeps_the_site_refusals(tmp_path, extra):
    source = _variant_checkout(tmp_path)
    flag, value = extra
    value = str(tmp_path / "overlay.yml") if value == "OVERLAY" else value
    result = _run(*_arguments(tmp_path, source, flag, value, "--dry-run"))
    assert result.returncode == 2 and result.stdout == ""
    assert "--site vms takes no" in result.stderr


def test_the_variant_inventory_alone_meets_the_class_gate():
    variables = _with_owner_connect(_vars(GUEST / INVENTORY))
    assert variables["owner_connect"] is False
    for condition in _class_assertion():
        assert _evaluate(condition, variables) is True, condition
