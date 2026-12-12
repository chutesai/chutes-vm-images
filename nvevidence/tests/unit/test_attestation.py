"""GPU-only collection keeps NVIDIA's own Protected-PCIe guard.

The ``none`` collection calls ``get_evidence()`` with no options and exactly one GPU verifier, so
the SDK default ``ppcie_mode=True`` applies. ``ppcie_mode=False`` would disable the local verifier's
refusal of a Protected-PCIe fabric (``lv/cc_admin.py:303-306``) and let GPU-only evidence of a
PPCIe fabric be collected.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from chutes_nvevidence import cli
from chutes_nvevidence.attestation import NvClient

NONCE = "ab" * 32
PACKAGE = Path(__file__).resolve().parents[2] / "chutes_nvevidence"


def test_gpu_only_collection_keeps_the_sdk_default_ppcie_guard(stub_attestation):
    evidence = NvClient().gather_evidence("td-1", NONCE)

    assert evidence == stub_attestation.script["gpu"]
    verifiers = [call for call in stub_attestation.calls if call[0] == "add_verifier"]
    assert verifiers == [
        (
            "add_verifier",
            stub_attestation_devices("GPU"),
            stub_environment("REMOTE"),
            "",
            "",
        )
    ]
    (collection,) = [
        call for call in stub_attestation.calls if call[0] == "get_evidence"
    ]
    # No options at all: the SDK's own default ppcie_mode=True (refuses a PPCIe fabric).
    assert collection[1] is None
    assert [call for call in stub_attestation.calls if call[0] == "set_nonce"] == [
        ("set_nonce", NONCE)
    ]
    assert ("set_claims_version", "3.0") in stub_attestation.calls


def stub_attestation_devices(name):
    from nv_attestation_sdk import attestation

    return getattr(attestation.Devices, name)


def stub_environment(name):
    from nv_attestation_sdk import attestation

    return getattr(attestation.Environment, name)


def test_the_bare_invocation_prints_the_gpu_list_unchanged(stub_attestation):
    result = CliRunner().invoke(cli.app, ["--name", "td-1", "--nonce", NONCE])

    assert result.exit_code == 0, result.output
    assert (
        json.loads(result.output.strip().splitlines()[-1])
        == stub_attestation.script["gpu"]
    )


def test_a_ppcie_fabric_refused_by_the_sdk_guard_fails_the_collection(stub_attestation):
    # The LV guard raises inside the SDK; the SDK's remote wrapper returns [] on an Exception.
    stub_attestation.script["gpu"] = []
    result = CliRunner().invoke(cli.app, ["--name", "td-1", "--nonce", NONCE])
    assert result.exit_code == 1
    assert "[" not in result.stdout


@pytest.mark.parametrize("raised", [SystemExit(), SystemExit(0), RuntimeError("nvml")])
def test_any_collector_exit_or_error_is_exit_one_without_a_document(
    stub_attestation, raised
):
    stub_attestation.script["gpu"] = raised
    result = CliRunner().invoke(cli.app, ["--name", "td-1", "--nonce", NONCE])
    assert result.exit_code == 1
    assert "certificate" not in result.stdout


def test_no_collection_path_disables_the_ppcie_guard_for_gpu_only_evidence():
    """The only ppcie_mode=False collections are the two rounds of the fabric run."""

    tree = ast.parse((PACKAGE / "attestation.py").read_text(encoding="utf-8"))
    functions = {
        node.name: node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
    }
    for name, node in functions.items():
        options = [
            ast.unparse(keyword.value)
            for call in ast.walk(node)
            if isinstance(call, ast.Call)
            and ast.unparse(call.func).endswith("get_evidence")
            for keyword in call.keywords
        ]
        if name == "gather_fabric_evidence":
            assert options == ["{'ppcie_mode': False}", "{'ppcie_mode': False}"]
        else:
            assert options == [], (name, options)
