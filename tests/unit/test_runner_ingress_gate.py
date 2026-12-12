"""The runner fronts every placement with the measured ingress gate.

The deploy vectors drive the real ``ChuteRunner.deploy`` through the signed-body harness; the
restart vectors drive the real ``retire_interrupted_placement`` and ``_stop_locked`` with a fake
systemctl/podman/nft and every absolute root redirected into ``tmp_path``.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import test_chute_runner_signed_body as signed_body_harness
from chutes_agent import custody_recipient, egress, ingress_gate, ingress_policy, mounts
from chutes_agent import runner as runner_module
from chutes_agent import runtime_resources, workload_credentials
from chutes_agent.lifecycle import LifecycleJournal
from chutes_agent.runner import ChuteRunner
from cryptography import x509
from test_chute_runner_signed_body import Harness, _body, _publishes, _Relay, _token

pytestmark = pytest.mark.asyncio
harness_env = signed_body_harness.harness_env


def _spki(pem: bytes) -> str:
    return workload_credentials.spki_sha256(x509.load_pem_x509_certificate(pem))


async def test_no_chute_port_is_published(
    harness_env, tmp_path, attested_identity, launch_signer
):
    harness = Harness(tmp_path, attested_identity, launch_signer)
    ports = {"primary": 8000, "logging": 8001, "attestation": 8002}
    job_ports = [{"port": 8888, "proto": "http"}]
    token = _token(launch_signer, ports=ports, job_ports=job_ports)
    await harness.deploy(
        _body(launch_signer, token=token, ports=ports, job_ports=job_ports)
    )
    create = harness.podman_run()
    published = _publishes(create)
    for chute_port in ("8000", "8001", "8002"):
        assert not any(
            value.split("/")[0].endswith(f":{chute_port}") for value in published
        ), published
    # The job port is published on the owner overlay address only (every
    # agent-bearing image carries the measured ingress policy; there is no loopback path).
    assert published == ["10.66.0.1:8888:8888/tcp"]


class _Recording(_Relay):
    events: list = []
    fail_gate = False

    async def start(self):
        self.events.append("relay.start")

    def container_args(self):
        self.events.append("relay.container_args")
        return []

    async def start_gate(self, **kwargs):
        self.events.append("relay.start_gate")
        self.gate = dict(kwargs)
        if self.fail_gate:
            raise RuntimeError("placement ingress gate failed to start")


async def test_gate_starts_before_the_container_and_names_the_measured_leaf(
    harness_env, tmp_path, attested_identity, launch_signer
):
    for fail in (False, True):
        events: list = []
        _Recording.events, _Recording.fail_gate = events, fail
        harness = Harness(
            tmp_path / ("fail" if fail else "ok"),
            attested_identity,
            launch_signer,
            CHUTES_VALIDATOR_SS58="validator-hotkey",
        )
        runner = harness.runner
        issued = {}
        original_issue = runner._issue_workload_credential

        def issue(*args, **kwargs):
            events.append("issue")
            issued["pair"] = original_issue(*args, **kwargs)
            return issued["pair"]

        capabilities = []

        async def prepare(_runner, _launch, spki):
            events.append("custody")
            capabilities.append(spki)
            return []

        original_run = runner._run_workload_container

        async def run_container(*args, **kwargs):
            events.append("run")
            return await original_run(*args, **kwargs)

        with (
            patch("chutes_agent.egress.PlacementEgress", _Recording),
            patch.object(runner, "_issue_workload_credential", issue),
            patch.object(runner, "_run_workload_container", run_container),
            patch(
                "chutes_agent.custody_recipient.prepare_requester_capability", prepare
            ),
            patch("test_chute_runner_signed_body._Relay", _Recording),
        ):
            if fail:
                with pytest.raises(RuntimeError, match="ingress gate"):
                    await harness.deploy(_body(launch_signer))
            else:
                await harness.deploy(_body(launch_signer))
        container_pem, _issuer, _key_file, measured_pem, measured_key = issued["pair"]
        relay = runner._egress["config-1"]
        assert (
            relay.kwargs["cert_pem"] == measured_pem
            and relay.kwargs["key_pem"] == measured_key
        )
        assert relay.kwargs["container_leaf_cert"] == container_pem != measured_pem
        assert relay.gate == {
            "ports": {"primary": 8000, "logging": 8001},
            "validator_ss58": "validator-hotkey",
            "miner_ss58": "miner-hotkey",
        }
        if fail:
            assert events == [
                "issue",
                "relay.start",
                "relay.container_args",
                "relay.start_gate",
            ]
            assert not any(call[2:3] == ["create"] for call in harness.calls)
            directory = Path(harness.config.workload_delegation_dir)
            assert (
                list(directory.glob("config-1*")) == []
            )  # no record or key env-file is written
        else:
            assert events == [
                "issue",
                "relay.start",
                "relay.container_args",
                "relay.start_gate",
                "custody",
                "run",
            ]
            assert capabilities == [_spki(measured_pem)]


class _Systemd:
    """A fake systemctl + podman + nft for the restart path; records every argv."""

    def __init__(self, *, sweep_rc=0):
        self.calls = []
        self.sweep_rc = sweep_rc

    async def run(self, command, **_kwargs):
        self.calls.append(list(command))
        if command[:2] == ["systemctl", "stop"]:
            return (self.sweep_rc if "*" in command[2] else 0), "", ""
        verb = command[1:3]
        if verb == ["container", "exists"]:
            return 1, "", ""
        if verb == ["network", "ls"]:
            return 0, "[]", ""
        if command[:4] == ["nft", "-j", "list", "tables"]:
            return 0, json.dumps({"nftables": []}), ""
        if verb == ["volume", "ls"]:
            return 0, "", ""
        if verb == ["ps", "-a"]:
            return 0, "[]", ""
        raise AssertionError(f"unexpected command {command}")


def _operation():
    return {
        "server_id": "server-1",
        "config_id": "5b3c2e9e-2c39-4f36-9f8b-1a0a8f6c2d11",
        "enrollment_generation": 2,
        "placement_generation": 1,
        "operation_id": "op-1",
    }


def _restart_runner(monkeypatch, tmp_path, systemd):
    import asyncio

    monkeypatch.setattr(runner_module, "_run", systemd.run)
    monkeypatch.setattr(runner_module, "JOBSSH_BRIDGE_ROOT", str(tmp_path / "jobssh"))
    monkeypatch.setattr(
        runtime_resources, "NATIVE_RUNTIME_STATE_ROOT", tmp_path / "native-runtime"
    )
    monkeypatch.setattr(egress, "ROOT", tmp_path / "egress")
    monkeypatch.setattr(ingress_gate, "GATE_CREDENTIAL_ROOT", tmp_path / "gates")

    async def nothing(*_args, **_kwargs):
        return None

    monkeypatch.setattr(mounts, "cleanup_abandoned", nothing)
    monkeypatch.setattr(ingress_policy, "enforced", lambda _config: False)
    monkeypatch.setattr(custody_recipient, "remove", lambda _config_id: None)
    monkeypatch.setattr(custody_recipient, "retire_requester_capability", nothing)
    runner = ChuteRunner.__new__(ChuteRunner)
    runner.podman = "podman"
    runner.server_id = "server-1"
    runner.config = SimpleNamespace(
        chute_scratch_mount_path=str(tmp_path / "scratch"),
        chute_cache_root=str(tmp_path / "cache"),
        workload_delegation_dir=str(tmp_path / "delegations"),
        owner_store_root=str(tmp_path / "owners"),
    )
    runner._containers, runner._native_telemetry, runner._native_logs = {}, {}, {}
    runner._private_mounts, runner._runtime, runner._egress = {}, {}, {}
    runner._member_volumes = {}
    runner._statement_launches = {}
    runner._lifecycle_lock = asyncio.Lock()
    runner._lifecycle = LifecycleJournal(tmp_path / "lifecycle.json", 2)
    runner._lifecycle.begin(_operation())
    return runner


async def test_agent_start_sweeps_every_gate(monkeypatch, tmp_path):
    systemd = _Systemd()
    runner = _restart_runner(monkeypatch, tmp_path, systemd)
    gates = tmp_path / "gates"
    for name in ("0123abcd5", "fedcba987"):
        (gates / name).mkdir(parents=True)
        (gates / name / "gate.key").write_text("key")
    # An active lifecycle tuple and no relay: the sweep empties the credential root, then the
    # retirement's stop reaches cleanup_abandoned with the gate already gone and completes.
    await runner.retire_interrupted_placement()
    assert systemd.calls[0] == ["systemctl", "stop", "chutes-ingress-gate@*.service"]
    assert list(gates.iterdir()) == []
    digest9 = egress.placement_names(_operation())[0][:9]
    stop = ["systemctl", "stop", f"chutes-ingress-gate@{digest9}.service"]
    assert stop in systemd.calls
    assert systemd.calls.index(stop) > systemd.calls.index(
        ["podman", "container", "exists", f"chute-{_operation()['config_id']}"]
    )
    assert runner._lifecycle.state["active"] is None
    # A sweep failure raises: no control channel opens without it, and nothing is stopped.
    systemd = _Systemd(sweep_rc=1)
    runner = _restart_runner(monkeypatch, tmp_path / "again", systemd)
    with pytest.raises(RuntimeError, match="ingress gate sweep failed"):
        await runner.retire_interrupted_placement()
    assert systemd.calls == [["systemctl", "stop", "chutes-ingress-gate@*.service"]]
    assert runner._lifecycle.state["active"] is not None
