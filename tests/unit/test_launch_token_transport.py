"""The launch JWT reaches the container through a 0600 env-file, never -e.

The ``podman create`` argv is visible in ``/proc/<pid>/cmdline``, so the token goes through its own
``<component>.launch.env``, which exists only while ``podman create`` reads it.
"""

import json
import os
import stat
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from chutes_agent import native_logs, runner, workload_credentials
from chutes_agent.workload_credentials import CredentialIssuanceError

TOKEN = "eyJhbGciOiJFUzI1NiJ9.eyJzdWIiOiJsYXVuY2gifQ.c2lnbmF0dXJlLWJ5dGVz"
PRIVATE_KEY = "delegated-private-key-base64"
CONFIG = "5b3c2e9e-2c39-4f36-9f8b-1a0a8f6c2d11"


def _subject(tmp_path):
    subject = object.__new__(runner.ChuteRunner)
    # The AgentConfig fields _run_workload_container reads (job ports publish on the overlay).
    subject.config = SimpleNamespace(ca_path=None, ingress_overlay_ip="10.66.0.1")
    subject.owner_hotkey = "owner-hotkey"
    subject.podman = "podman"
    subject._gpu_cdi_devices = []
    subject._native_logs = {}
    subject._runtime = {CONFIG: SimpleNamespace(bind_writable_layer=lambda row: None)}
    return subject


async def _run_container(subject, key_file, **overrides):
    arguments = dict(
        launch={
            "ssh_enabled": False,
            "ref_str": "app:chute",
            "validator_ss58": "validator",
        },
        config_id=CONFIG,
        container=f"chute-{CONFIG}",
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
    arguments.update(overrides)
    await subject._run_workload_container(
        {"token": TOKEN, "validator": "validator", "ref_str": "app:chute"}, **arguments
    )


@pytest.fixture
def podman(monkeypatch, tmp_path):
    """A recording podman that snapshots every --env-file when ``create`` runs."""
    state = SimpleNamespace(calls=[], snapshots={}, fail=None)

    async def execute(command):
        state.calls.append(list(command))
        verb = command[1]
        if verb == "create":
            for index, word in enumerate(command):
                if word == "--env-file":
                    path = Path(command[index + 1])
                    state.snapshots[str(path)] = (
                        path.read_text("ascii"),
                        stat.S_IMODE(path.stat().st_mode),
                    )
        if state.fail == verb:
            return 125, "", f"failure mentioning {TOKEN} and {PRIVATE_KEY}"
        if verb == "inspect":
            return 0, json.dumps([{}]), ""
        return 0, "", ""

    monkeypatch.setattr(runner, "_run", execute)
    monkeypatch.setattr(
        native_logs,
        "NativeLogCollector",
        lambda *_args, **_kwargs: SimpleNamespace(start=Mock()),
    )
    return state


@pytest.fixture
def key_file(tmp_path):
    path = tmp_path / f"{CONFIG}.env"
    path.write_text(f"CHUTES_TEE_TLS_KEY={PRIVATE_KEY}\n")
    path.chmod(0o600)
    return path


@pytest.mark.asyncio
async def test_the_token_is_on_no_argv_and_reaches_podman_through_its_own_env_file(
    tmp_path, podman, key_file
):
    await _run_container(_subject(tmp_path), key_file)
    create = next(call for call in podman.calls if call[1] == "create")
    assert not any(TOKEN in word for call in podman.calls for word in call)
    assert not any(word.startswith("CHUTES_LAUNCH_JWT=") for word in create)
    env_files = [create[i + 1] for i, word in enumerate(create) if word == "--env-file"]
    launch_file = tmp_path / f"{CONFIG}.launch.env"
    assert env_files == [str(key_file), str(launch_file)]  # the key file first
    content, mode = podman.snapshots[str(launch_file)]
    assert content == f"CHUTES_LAUNCH_JWT={TOKEN}\n"
    assert mode == 0o600
    # Both env-files precede the image reference.
    assert create.index(env_files[-1]) < create.index("image@sha256:" + "a" * 64)
    assert not launch_file.exists()  # gone after create/start
    assert key_file.exists()  # the key file's unlink stays with _deploy_fenced


@pytest.mark.asyncio
@pytest.mark.parametrize("failing", ["create", "start"])
async def test_the_launch_file_is_removed_after_a_failing_create_or_start(
    tmp_path, podman, key_file, failing
):
    podman.fail = failing
    with pytest.raises(RuntimeError) as raised:
        await _run_container(_subject(tmp_path), key_file)
    assert not (tmp_path / f"{CONFIG}.launch.env").exists()
    # The diagnostic still redacts the token and the key file's value.
    assert TOKEN not in str(raised.value) and PRIVATE_KEY not in str(raised.value)
    assert f"podman {failing} failed" in str(raised.value)


@pytest.mark.parametrize("token", ["a\nb", "a\rb", "a\x00b", "", "café", None])
def test_a_token_that_cannot_be_one_env_line_is_refused_before_writing(tmp_path, token):
    with pytest.raises(CredentialIssuanceError):
        workload_credentials.write_launch_env_file(str(tmp_path), CONFIG, token)
    assert list(tmp_path.iterdir()) == []


def test_the_launch_file_is_one_0600_line(tmp_path):
    path = workload_credentials.write_launch_env_file(str(tmp_path), CONFIG, TOKEN)
    assert path == tmp_path / f"{CONFIG}.launch.env"
    assert path.read_text("ascii") == f"CHUTES_LAUNCH_JWT={TOKEN}\n"
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    with pytest.raises(CredentialIssuanceError):
        workload_credentials.write_launch_env_file(str(tmp_path), "../escape", TOKEN)


def test_retirement_and_the_startup_sweep_remove_a_leftover_launch_file(tmp_path):
    leftover = workload_credentials.write_launch_env_file(str(tmp_path), CONFIG, TOKEN)
    assert workload_credentials.retire_delegation(str(tmp_path), CONFIG) is True
    assert not leftover.exists()
    leftover = workload_credentials.write_launch_env_file(str(tmp_path), CONFIG, TOKEN)
    report = workload_credentials.sweep_delegations(str(tmp_path), [CONFIG])
    assert f"{CONFIG}.launch.env" in report.removed_env_files
    assert not leftover.exists()


def test_every_remaining_minus_e_pair_is_public():
    import inspect

    source = inspect.getsource(runner.ChuteRunner._run_workload_container)
    assert '"CHUTES_LAUNCH_JWT": data["token"]' not in source
    assert "workload_credentials.write_launch_env_file(" in source
    assert "launch_env_file.unlink(missing_ok=True)" in source
