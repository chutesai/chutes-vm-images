"""Failed container starts retain actionable diagnostics without delegated secrets."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from chutes_agent import native_logs, runner
from chutes_agent.podman_errors import failure


@pytest.mark.parametrize("operation", ["create", "start"])
@pytest.mark.asyncio
async def test_container_failure_reports_redacted_stderr(
    operation, monkeypatch, tmp_path
):
    token = "signed-launch-token"
    private_key = "delegated-private-key-base64"
    key_file = tmp_path / "key.env"
    key_file.write_text(f"CHUTES_TEE_TLS_KEY={private_key}\n")
    subject = object.__new__(runner.ChuteRunner)
    # The AgentConfig fields _run_workload_container reads (job ports publish on the overlay).
    subject.config = SimpleNamespace(ca_path=None, ingress_overlay_ip="10.66.0.1")
    subject.owner_hotkey = "owner-hotkey"
    subject.podman = "podman"
    subject._gpu_cdi_devices = []
    subject._native_logs = {}
    subject._runtime = {"cfg": SimpleNamespace(bind_writable_layer=lambda row: None)}
    # The argv entrypoint / validator come from the verified launch dict, passed in.
    launch = {
        "ssh_enabled": False,
        "ref_str": "app:chute",
        "validator_ss58": "validator",
    }
    collector = SimpleNamespace(start=Mock())
    shipping = []

    def build_collector(resource, config, *, shipping_allowed):
        # The runner passes the custody log decision (no custody context: True).
        shipping.append(shipping_allowed)
        return collector

    monkeypatch.setattr(native_logs, "NativeLogCollector", build_collector)
    calls = []

    async def execute(command):
        calls.append(command)
        if command[1] == operation:
            return (
                125,
                "",
                f"\x1b[31mOCI mount: permission denied\x1b[0m\n{token} {private_key}",
            )
        if command[1] == "inspect":
            return 0, json.dumps([{}]), ""
        return 0, "", ""

    monkeypatch.setattr(runner, "_run", execute)
    with pytest.raises(RuntimeError) as raised:
        await subject._run_workload_container(
            {"token": token, "validator": "validator", "ref_str": "app:chute"},
            launch=launch,
            config_id="cfg",
            container="chute-cfg",
            cmd=["podman", "create"],
            api_url="https://validator.example",
            external_host="host.example",
            adv_primary=8000,
            adv_logging=8001,
            adv_attestation=None,
            digest_ref="image@sha256:" + "a" * 64,
            workload_cert_pem=b"public leaf",
            issuer_cert_pem=b"public issuer",
            key_env_file=key_file,
            job_ports=[],
        )
    error = str(raised.value)
    assert (
        f"podman {operation} failed (exit 125): OCI mount: permission denied" in error
    )
    assert token not in error and private_key not in error
    assert "\x1b" not in error and "\n" not in error
    assert [call[1] for call in calls] == (
        ["create"] if operation == "create" else ["create", "inspect", "start"]
    )
    # The collector is built only once the container exists (the start case), shipping allowed.
    assert shipping == ([] if operation == "create" else [True])


@pytest.mark.parametrize("size", [4096, 65537])
def test_diagnostic_bound_is_applied_after_secret_redaction(tmp_path, size):
    path = tmp_path / "key.env"
    private_key = "private-key-material"
    path.write_text(f"CHUTES_TEE_TLS_KEY={private_key}\n")
    detail = "a" * 2040 + private_key + "\u00e9" * size
    error = str(failure("start", 125, detail, launch_token="token", key_env_file=path))
    assert private_key not in error
    assert len(error.encode("utf-8")) <= 2080


def test_missing_redaction_material_withholds_untrusted_diagnostic(tmp_path):
    error = str(
        failure(
            "start",
            125,
            "potential private material",
            launch_token="token",
            key_env_file=tmp_path / "absent.env",
        )
    )
    assert "potential private material" not in error
    assert "credential redaction unavailable" in error


def test_private_pem_and_other_jwt_are_redacted(tmp_path):
    path = tmp_path / "key.env"
    path.write_text("CHUTES_TEE_TLS_KEY=known-key\n")
    detail = "OCI error: -----BEGIN PRIVATE KEY-----\nsecret\n-----END PRIVATE KEY----- eyJ0eXAiOiA.e30.c2ln"
    error = str(failure("create", 125, detail, launch_token="token", key_env_file=path))
    assert "OCI error" in error
    assert "secret" not in error and "eyJ0eXAiOiA" not in error
