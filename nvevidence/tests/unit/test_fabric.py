"""One fabric collection under one nonce.

``--multi-gpu-mode protected-pcie --nvswitch-count m`` runs the GPU round with
``ppcie_mode=False``, then ``clear_verifiers()``, the SWITCH verifier and the switch round with
``ppcie_mode=False`` on the same SDK singleton and the ONE static nonce, the switch round (and only
it) inside the NSCQ lock, and prints ONE bundle line. An SDK ``SystemExit`` (even with code 0 or
``None``), an empty GPU list or a switch list of any other length is exit 1 with no line; a count
without the mode, or the mode without a count, is a usage error; the bare invocation runs the
single registered command.
"""

from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from chutes_nvevidence import attestation as attestation_module
from chutes_nvevidence import cli

NONCE = "cd" * 32
SWITCH = {"certificate": "c3dpdGNo", "evidence": "cmVwb3J0"}


def _run(*args):
    return CliRunner().invoke(cli.app, ["--name", "td-9", "--nonce", NONCE, *args])


@pytest.fixture
def lock_recorder(monkeypatch, stub_attestation):
    events = []

    class Recorder:
        def __enter__(self):
            events.append("lock")
            stub_attestation.calls.append(("lock",))

        def __exit__(self, *_exc):
            events.append("unlock")
            stub_attestation.calls.append(("unlock",))
            return False

    monkeypatch.setattr(attestation_module, "nscq_lock", lambda: Recorder())
    return events


def test_a_fabric_run_collects_gpus_then_switches_under_one_nonce(
    stub_attestation, lock_recorder
):
    stub_attestation.script["switch"] = [
        dict(SWITCH, evidence=f"r{index}") for index in range(4)
    ]

    result = _run("--multi-gpu-mode", "protected-pcie", "--nvswitch-count", "4")

    assert result.exit_code == 0, result.output
    lines = [line for line in result.stdout.splitlines() if line.strip()]
    assert len(lines) == 1
    bundle = json.loads(lines[0])
    assert bundle == {
        "schema": "chutes.nvidia-fabric-evidence",
        "version": 1,
        "gpus": stub_attestation.script["gpu"],
        "nvswitches": stub_attestation.script["switch"],
    }
    calls = stub_attestation.calls
    assert [call for call in calls if call[0] == "set_nonce"] == [("set_nonce", NONCE)]
    collections = [call for call in calls if call[0] == "get_evidence"]
    devices = stub_attestation_devices()
    assert collections == [
        ("get_evidence", {"ppcie_mode": False}, (devices.GPU,)),
        ("get_evidence", {"ppcie_mode": False}, (devices.SWITCH,)),
    ]
    order = [call[0] for call in calls if call[0] != "set_name"]
    assert order == [
        "set_nonce",
        "set_claims_version",
        "add_verifier",
        "get_evidence",
        "clear_verifiers",
        "add_verifier",
        "lock",
        "get_evidence",
        "unlock",
    ]
    # The GPU round and all NRAS traffic stay outside the NSCQ lock.
    assert lock_recorder == ["lock", "unlock"]


def stub_attestation_devices():
    from nv_attestation_sdk import attestation

    return attestation.Devices


@pytest.mark.parametrize(
    "switch_answer",
    [
        SystemExit(),
        SystemExit(0),
        SystemExit(1),
        RuntimeError("nscq"),
        [],
        [SWITCH] * 3,
        [SWITCH] * 5,
        {"certificate": "x"},
    ],
    ids=[
        "exit-none",
        "exit-0",
        "exit-1",
        "error",
        "empty",
        "short",
        "long",
        "not-a-list",
    ],
)
def test_a_failed_or_short_switch_round_is_exit_one_without_a_bundle(
    stub_attestation, lock_recorder, switch_answer
):
    stub_attestation.script["switch"] = switch_answer
    result = _run("--multi-gpu-mode", "protected-pcie", "--nvswitch-count", "4")
    assert result.exit_code == 1
    assert "chutes.nvidia-fabric-evidence" not in result.stdout


@pytest.mark.parametrize("gpu_answer", [[], SystemExit(), SystemExit(0)])
def test_an_empty_or_exited_gpu_round_is_exit_one(
    stub_attestation, lock_recorder, gpu_answer
):
    stub_attestation.script["gpu"] = gpu_answer
    stub_attestation.script["switch"] = [SWITCH] * 4
    result = _run("--multi-gpu-mode", "protected-pcie", "--nvswitch-count", "4")
    assert result.exit_code == 1
    assert "chutes.nvidia-fabric-evidence" not in result.stdout


@pytest.mark.parametrize(
    "args",
    [
        ("--nvswitch-count", "4"),
        ("--multi-gpu-mode", "protected-pcie"),
        ("--multi-gpu-mode", "nvle"),
        ("--multi-gpu-mode", "none", "--nvswitch-count", "4"),
        ("--multi-gpu-mode", "protected-pcie", "--nvswitch-count", "0"),
        ("--multi-gpu-mode", "protected-pcie", "--nvswitch-count", "65"),
    ],
)
def test_count_and_mode_come_together_or_the_invocation_is_a_usage_error(
    stub_attestation, args
):
    result = _run(*args)
    assert result.exit_code == 2, result.output
    assert not any(call[0] == "get_evidence" for call in stub_attestation.calls)


def test_the_collector_registers_exactly_one_command():
    """The options live on the single command, so the bare invocation runs it."""

    assert len(cli.app.registered_commands) == 1
    assert cli.app.registered_commands[0].name == "gather-evidence"
    assert set(cli.MULTI_GPU_MODES) == {"none", "protected-pcie"}
