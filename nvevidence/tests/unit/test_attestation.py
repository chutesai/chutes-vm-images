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
    """The only ppcie_mode=False collections are the two rounds of the fabric run and the explicit
    prod-compat opt-in of the GPU-only run (``ppcie_mode_off``, default off, which
    ``test_gpu_only_collection_keeps_the_sdk_default_ppcie_guard`` keeps)."""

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
        elif name == "gather_evidence":
            assert options == ["{'ppcie_mode': False}"], options
            (branch,) = [
                node for node in ast.walk(node)
                if isinstance(node, ast.If) and ast.unparse(node.test) == "ppcie_mode_off"
            ]
            assert "ppcie_mode" in ast.unparse(branch.body[-1])
            assert ast.unparse(functions["gather_evidence"].args.kw_defaults[0]) == "False"
        else:
            assert options == [], (name, options)


def test_the_prod_mode_collects_gpu_only_with_ppcie_mode_false(stub_attestation):
    """``--ppcie-mode-off`` (the prod-compat path): one GPU verifier, ``ppcie_mode=False``."""

    result = CliRunner().invoke(
        cli.app, ["--name", "td-1", "--nonce", NONCE, "--ppcie-mode-off"]
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout.strip().splitlines()[-1]) == stub_attestation.script["gpu"]
    verifiers = [call for call in stub_attestation.calls if call[0] == "add_verifier"]
    assert [call[1] for call in verifiers] == [stub_attestation_devices("GPU")]
    (collection,) = [call for call in stub_attestation.calls if call[0] == "get_evidence"]
    assert collection[1] == {"ppcie_mode": False}


def test_the_prod_mode_is_only_for_gpu_only_collection(stub_attestation):
    result = CliRunner().invoke(
        cli.app,
        [
            "--name", "td-1", "--nonce", NONCE, "--ppcie-mode-off",
            "--multi-gpu-mode", "protected-pcie", "--nvswitch-count", "4",
        ],
    )
    assert result.exit_code != 0
    assert not [call for call in stub_attestation.calls if call[0] == "get_evidence"]


def test_every_collection_holds_the_guest_wide_evidence_lock(stub_attestation, monkeypatch):
    """No two collections in the guest overlap: the lock is held around the SDK calls."""

    import contextlib

    events = []

    @contextlib.contextmanager
    def recorder():
        events.append("lock")
        stub_attestation.calls.append(("lock",))
        yield
        stub_attestation.calls.append(("unlock",))
        events.append("unlock")

    monkeypatch.setattr(cli, "evidence_lock", recorder)
    result = CliRunner().invoke(cli.app, ["--name", "td-1", "--nonce", NONCE])
    assert result.exit_code == 0, result.output
    names = [call[0] for call in stub_attestation.calls]
    assert names.index("lock") < names.index("get_evidence") < names.index("unlock")
    assert events == ["lock", "unlock"]


def test_the_evidence_lock_is_exclusive_across_processes(tmp_path):
    import fcntl
    import os

    from chutes_nvevidence import nvswitch_state

    path = tmp_path / "evidence.lock"
    with nvswitch_state.evidence_lock(path):
        other = os.open(path, os.O_RDONLY)
        try:
            with pytest.raises(BlockingIOError):
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            os.close(other)
    other = os.open(path, os.O_RDONLY)
    try:
        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
    finally:
        os.close(other)
