import base64
import contextlib
import hashlib
import json
import os
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec, padding
from cryptography.x509.oid import ExtensionOID, NameOID

_AGENT_SRC = Path(__file__).resolve().parents[2] / "src" / "chutes-agent"
if str(_AGENT_SRC) not in sys.path:
    sys.path.insert(0, str(_AGENT_SRC))

from chutes_agent import runner as runner_mod  # noqa: E402
from chutes_agent import workload_credentials as wc  # noqa: E402
from chutes_agent.config import AgentConfig  # noqa: E402
from chutes_agent.gpu_workload_claims import WORKLOAD_CLAIMS_SCHEMA  # noqa: E402
from chutes_agent.runner import ChuteRunner  # noqa: E402

from tests.unit import native_runner_testkit as native  # noqa: E402

SERVER_ID = "td-server"
DIGEST = "sha256:" + "a" * 64


def _scratch_kwargs(tmp_path):
    """Config keys placing the encrypted scratch and the chute cache root under tmp_path."""
    scratch = tmp_path / "scratch"
    scratch.mkdir(exist_ok=True)
    return {
        "CHUTES_CHUTE_SCRATCH_MOUNT": str(scratch),
        "CHUTES_CHUTE_CACHE_ROOT": str(scratch / "chutes-cache"),
    }


def _guest_kwargs(tmp_path):
    """Config keys placing the per-placement owner store and the provision sentinel under tmp_path."""
    return {
        "CHUTES_OWNER_STORE_ROOT": str(tmp_path / "owner"),
        "PROVISION_SENTINEL": str(tmp_path / "provision-sentinel"),
    }


def _identity_kwargs(tmp_path, attested_identity, launch_signer):
    """Config keys for the real attested identity, the launch key and the delegation dir."""
    return {
        "TLS_CERT_PATH": str(attested_identity.cert_path),
        "TLS_KEY_PATH": str(attested_identity.key_path),
        "CHUTES_LAUNCH_PUBLIC_KEY_PATH": str(launch_signer.public_key_path),
        "CHUTES_WORKLOAD_DELEGATION_DIR": str(tmp_path / "delegations"),
    }


@pytest.fixture
def scratch_mounted(monkeypatch):
    """Stand in for chutes-scratch.service: the configured scratch path is a mountpoint."""
    monkeypatch.setattr(runner_mod, "_scratch_is_mounted", lambda _path: True)


@pytest.fixture(autouse=True)
def native_runtime(monkeypatch, tmp_path):
    """The native runtime collaborators of a deploy (``native_runner_testkit``), and the guest
    roots it writes redirected into tmp_path; no guest login account holds a key."""
    monkeypatch.setattr(runner_mod, "_owner_authorized_keys", lambda _user: None)
    monkeypatch.setattr(runner_mod, "JOBSSH_BRIDGE_ROOT", str(tmp_path / "jobssh"))

    # The base table is live; the fence runs only the deploy's preflight.
    async def _live(*_args, **_kwargs):
        return {}

    async def _fence(_path, _iface, _config_id, *_args, preflight=None, **_kwargs):
        if preflight is not None:
            preflight()
        return True

    for name in ("verify_base_policy", "verify_overlay_address"):
        monkeypatch.setattr(runner_mod.ingress_policy, name, _live)
    for name in ("apply_workload_rules", "clear_workload_rules"):
        monkeypatch.setattr(runner_mod.ingress_policy, name, AsyncMock())
    monkeypatch.setattr(runner_mod.wg_peers, "fence_placement", _fence)
    monkeypatch.setattr(runner_mod.wg_peers, "flush_all", AsyncMock())
    with native.native_runtime(tmp_path):
        yield


def _cache_mounts(podman_run):
    return [
        value
        for index, value in enumerate(podman_run)
        if index > 0 and podman_run[index - 1] == "-v" and ":/cache" in value
    ]


def _publishes(podman_run):
    return [
        value
        for index, value in enumerate(podman_run)
        if index > 0 and podman_run[index - 1] == "-p"
    ]


def _assert_placement_cache(runner, config_id, podman_run, tmp_path):
    """The chute's /cache is the placement's quota-enforced cache directory on the encrypted
    scratch (``RuntimeResources``), the only mount at /cache; never the image's /app."""
    resource = runner._runtime[config_id]
    cache = resource.root / "cache"
    assert _cache_mounts(podman_run) == [f"{cache}:/cache:rw"]
    assert cache.is_dir() and cache.is_relative_to(
        tmp_path / "scratch" / "native-runtime"
    )
    assert not any(
        value.endswith(":/app") or ":/app:" in value
        for index, value in enumerate(podman_run)
        if index > 0 and podman_run[index - 1] == "-v"
    )


def _env_values(podman_run):
    """Every ``-e KEY=value`` pair of the podman run command (the key never travels this way)."""
    return {
        value.split("=", 1)[0]: value.split("=", 1)[1]
        for index, value in enumerate(podman_run)
        if index > 0 and podman_run[index - 1] == "-e"
    }


def _recording_run():
    """An ``_run`` double (``native_runner_testkit.Podman``) that snapshots both --env-files of
    ``podman create`` (the leaf key's and the launch JWT's); each is unlinked once the container is
    created and started."""
    recorded = {}
    podman = native.Podman()

    def snapshot(name, path):
        recorded[f"{name}_path"] = path
        recorded[f"{name}_mode"] = path.stat().st_mode & 0o777
        recorded[name] = dict(
            line.split("=", 1) for line in path.read_text().splitlines() if line
        )

    async def fake_run(cmd, *args, **kwargs):
        if "--env-file" in cmd:
            key_file, launch_file = (
                Path(cmd[index + 1])
                for index, value in enumerate(cmd)
                if value == "--env-file"
            )
            snapshot("env_file", key_file)
            snapshot("launch_env_file", launch_file)
        return podman.answer(cmd)

    run = AsyncMock(side_effect=fake_run)
    return run, recorded


def _cpu_config(tmp_path, attested_identity, launch_signer, **overrides):
    return AgentConfig(
        CHUTES_API_URL="https://validator.test/",
        CHUTES_COSIGN_PUBKEY=str(tmp_path / "cosign.pub"),
        CHUTES_EXTERNAL_HOST="203.0.113.10",
        **_identity_kwargs(tmp_path, attested_identity, launch_signer),
        **{**_scratch_kwargs(tmp_path), **_guest_kwargs(tmp_path), **overrides},
    )


def _cpu_runner(tmp_path, attested_identity, launch_signer, **overrides):
    config = _cpu_config(tmp_path, attested_identity, launch_signer, **overrides)
    return ChuteRunner(config, None, SERVER_ID, owner_hotkey="miner-hotkey")


def _deploy_patches(runner, run, digest_ref="docker.io/org/image@" + DIGEST):
    return (
        patch("chutes_agent.runner._run", run),
        patch.object(runner, "_resolve_digest", AsyncMock(return_value=digest_ref)),
        patch.object(runner, "_cosign_verify", AsyncMock()),
        patch.object(runner, "_external_host", AsyncMock(return_value="203.0.113.10")),
    )


def _token(launch_signer, config_id, server_id=SERVER_ID, **claims):
    """A launch token carrying the native-placement claims (``native_runner_testkit``)."""
    return launch_signer.token(
        config_id=config_id,
        server_id=server_id,
        **{**native.native_token_claims(), **claims},
    )


def _cpu_deploy(launch_signer, config_id="config-cache", **overrides):
    """A deploy body that agrees with the signed dispatch claims ``LaunchSigner.token`` emits:
    the runner refuses any field that differs from the token, so the body
    mirrors ``LAUNCH_DISPATCH_DEFAULTS`` (managed deploys are always ``tee: True``), and with the
    native-placement fields ``_verified_launch_identity`` requires.
    """
    payload = {
        "config_id": config_id,
        "chute_id": "chute-1",
        "image": "docker.io/org/image:tag",
        "image_digest": DIGEST,
        "registry": "registry.test",
        "registry_insecure": False,
        "token": _token(launch_signer, config_id),
        "validator": "validator-hotkey",
        "ref_str": "app:chute",
        "ports": {"primary": 8000, "logging": 8001},
        "job_ports": [],
        "tee": True,
        **native.native_body_fields(SERVER_ID, config_id),
    }
    payload.update(overrides)
    return payload


def _leaf(env_values) -> x509.Certificate:
    return x509.load_pem_x509_certificate(
        base64.b64decode(env_values["CHUTES_TEE_TLS_CERT"])
    )


def _claims(leaf: x509.Certificate) -> dict:
    extension = leaf.extensions.get_extension_for_oid(
        x509.ObjectIdentifier(wc.DELEGATION_EXTENSION_OID)
    )
    return json.loads(extension.value.value)


def _assert_no_agent_private_key(env_values, env_file, agent_spki):
    """No -e value and no env-file value decodes to a PRIVATE key with the agent SPKI."""
    for source in (env_values, env_file):
        for value in source.values():
            try:
                raw = base64.b64decode(value, validate=True)
            except Exception:  # noqa: BLE001 - not base64: not key material
                continue
            try:
                private_key = serialization.load_pem_private_key(raw, password=None)
            except Exception:  # noqa: BLE001 - not a private key
                continue
            spki = private_key.public_key().public_bytes(
                serialization.Encoding.DER,
                serialization.PublicFormat.SubjectPublicKeyInfo,
            )
            assert (
                hashlib.sha256(spki).hexdigest() != agent_spki
            ), "the agent's boot key reached the container"


@pytest.mark.asyncio
async def test_cpu_chute_receives_validator_context_without_forgeable_host_id(
    tmp_path, scratch_mounted, attested_identity, launch_signer
):
    runner = _cpu_runner(tmp_path, attested_identity, launch_signer)
    run, recorded = _recording_run()
    token = _token(launch_signer, "config-1")

    patches = _deploy_patches(runner, run)
    with patches[0], patches[1], patches[2], patches[3]:
        await runner.deploy(_cpu_deploy(launch_signer, "config-1", token=token))

    podman_run = native.workload_container(call.args[0] for call in run.await_args_list)
    # A retry after a start that failed post storage creation must be able to reuse the name.
    assert podman_run[1:3] == ["--cgroup-manager=cgroupfs", "create"]
    assert "--replace" in podman_run
    assert podman_run.index("--replace") < podman_run.index("--name")
    # No chute port is published (the measured ingress gate listens on the signed chute ports), no
    # job port either, and no nft/ip/wg runs (the native_runtime fixture stubs the ingress checks
    # and the fence).
    assert _publishes(podman_run) == []
    assert runner._egress["config-1"].gate == {
        "ports": {"primary": 8000, "logging": 8001},
        "validator_ss58": "validator-hotkey",
        "miner_ss58": "miner-hotkey",
    }
    assert not any(
        call.args[0][0] in ("nft", "ip", "wg") for call in run.await_args_list
    )
    # The entrypoint and the validator identity in the argv are
    # the signed values (the token's ref_str / validator_ss58), not the body's.
    assert podman_run[podman_run.index("run") + 1] == "app:chute"
    assert podman_run[podman_run.index("--validator-ss58") + 1] == "validator-hotkey"
    env_values = _env_values(podman_run)
    assert "CHUTES_HOST_ID" not in env_values
    assert env_values["CHUTES_API_URL"] == "https://validator.test"
    # The launch JWT reaches the container only through its own 0600 env-file
    # (the file's one line), never the podman argv; the file is gone once the container started.
    assert "CHUTES_LAUNCH_JWT" not in env_values
    assert token not in " ".join(podman_run)
    assert recorded["launch_env_file"] == {"CHUTES_LAUNCH_JWT": token}
    assert recorded["launch_env_file_mode"] == 0o600
    assert not recorded["launch_env_file_path"].exists()
    # The container receives a delegated leaf, never the agent's boot key (which travels only
    # as the public issuer cert); the leaf's private key arrives through --env-file.
    assert env_values["CHUTES_TEE_TLS_CERT"]
    assert "CHUTES_TEE_TLS_KEY" not in env_values
    assert recorded["env_file"].keys() == {"CHUTES_TEE_TLS_KEY"}
    leaf = _leaf(env_values)
    assert (
        leaf.subject.get_attributes_for_oid(NameOID.COMMON_NAME)[0].value
        == "chute-config-1"
    )
    assert (
        base64.b64decode(env_values["CHUTES_TEE_TLS_ISSUER_CERT"])
        == attested_identity.cert_pem
    )
    _assert_no_agent_private_key(
        env_values, recorded["env_file"], attested_identity.spki_sha256
    )
    _assert_no_agent_private_key(
        env_values, recorded["launch_env_file"], attested_identity.spki_sha256
    )
    assert "CHUTES_API_KEY" not in env_values
    assert "CHUTEFS_VOLUME_ID" not in env_values
    assert "CHUTEFS_STORAGE_SESSION" not in env_values
    assert "CHUTEFS_STORAGE_REFRESH" not in env_values
    assert env_values["HF_XET_FIXED_DOWNLOAD_CONCURRENCY"] == "16"
    assert env_values["TOKIO_WORKER_THREADS"] == "8"
    assert "HF_HUB_DISABLE_XET" not in env_values
    assert "HF_HUB_ENABLE_HF_TRANSFER" not in env_values
    assert podman_run[podman_run.index("--miner-ss58") + 1] == "miner-hotkey"
    # The runner provides the cache behind HF_HOME on the encrypted scratch: the placement's
    # quota-enforced cache directory; no per-workload chutes-cache/<config_id> directory is created.
    assert env_values["HF_HOME"] == "/cache"
    assert env_values["CIVITAI_HOME"] == "/cache/civitai"
    _assert_placement_cache(runner, "config-1", podman_run, tmp_path)
    assert not (tmp_path / "scratch" / "chutes-cache" / "config-1").exists()


@pytest.mark.asyncio
async def test_cpu_chute_receives_delegated_leaf_not_agent_key(
    tmp_path, scratch_mounted, attested_identity, launch_signer
):
    """On a per-chute direct-boot CPU guest: the leaf chains to the agent cert, binds the launch, and
    the private key is delivered only through a 0600 env-file that is gone after podman run.
    """
    runner = _cpu_runner(
        tmp_path,
        attested_identity,
        launch_signer,
        CHUTES_PROCESS_INCARNATION="incarnation-0001",
    )
    run, recorded = _recording_run()
    token = _token(launch_signer, "config-leaf", user_id="owner-a", job_id="job-9")
    patches = _deploy_patches(runner, run)
    with patches[0], patches[1], patches[2], patches[3]:
        await runner.deploy(_cpu_deploy(launch_signer, "config-leaf", token=token))

    podman_run = native.workload_container(call.args[0] for call in run.await_args_list)
    env_values = _env_values(podman_run)
    leaf = _leaf(env_values)
    issuer = attested_identity.certificate
    # Chained to the attested cert, not self-signed, and not CA-capable.
    assert leaf.issuer == issuer.subject
    assert wc.spki_sha256(leaf) != attested_identity.spki_sha256
    issuer.public_key().verify(
        leaf.signature,
        leaf.tbs_certificate_bytes,
        padding.PKCS1v15(),
        leaf.signature_hash_algorithm,
    )
    assert (
        leaf.extensions.get_extension_for_oid(ExtensionOID.BASIC_CONSTRAINTS).value.ca
        is False
    )
    assert isinstance(leaf.public_key(), ec.EllipticCurvePublicKey)
    claims = _claims(leaf)
    assert claims["config_id"] == "config-leaf"
    assert claims["user_id"] == "owner-a"
    assert claims["job_id"] == "job-9"
    assert claims["chute_id"] == "chute-1"
    assert claims["server_id"] == SERVER_ID
    assert claims["container_repository"] == "docker.io/org/image"
    assert claims["container_manifest_digest"] == DIGEST
    assert claims["issuer_spki_sha256"] == attested_identity.spki_sha256
    assert claims["launch_token_sha256"] == hashlib.sha256(token.encode()).hexdigest()
    assert claims["process_incarnation"] == "incarnation-0001"
    assert claims["lease_id"] is None and claims["lease_generation"] is None
    assert claims["delegation_serial"] == leaf.serial_number == 1
    # The key: only through the env-file, 0600, gone after podman run; matches the leaf.
    assert "CHUTES_TEE_TLS_KEY" not in env_values
    assert recorded["env_file_mode"] == 0o600
    assert not recorded["env_file_path"].exists()
    leaf_key = serialization.load_pem_private_key(
        base64.b64decode(recorded["env_file"]["CHUTES_TEE_TLS_KEY"]), password=None
    )
    assert leaf_key.public_key().public_numbers() == leaf.public_key().public_numbers()
    _assert_no_agent_private_key(
        env_values, recorded["env_file"], attested_identity.spki_sha256
    )
    # The delegation record carries public facts only.
    record = json.loads((tmp_path / "delegations" / "config-leaf.json").read_text())
    assert record == {
        "config_id": "config-leaf",
        "serial": 1,
        "spki_sha256": wc.spki_sha256(leaf),
        "claims_sha256": claims_digest(claims),
        "issued_at": claims["issued_at"],
    }
    assert "KEY" not in (tmp_path / "delegations" / "config-leaf.json").read_text()
    assert not list((tmp_path / "delegations").glob("*.env"))


def claims_digest(claims: dict) -> str:
    return wc.claims_sha256(wc.WorkloadDelegationClaimsV1.model_validate(claims))


def _workload_gpu_runner(tmp_path, attested_identity, launch_signer):
    config = AgentConfig(
        CHUTES_API_URL="https://validator.test/",
        CHUTES_COSIGN_PUBKEY=str(tmp_path / "cosign.pub"),
        CHUTES_EXTERNAL_HOST="203.0.113.11",
        CHUTES_GPU_WORKLOAD_BINDING=str(tmp_path / "workload.json"),
        **_identity_kwargs(tmp_path, attested_identity, launch_signer),
        **_scratch_kwargs(tmp_path),
        **_guest_kwargs(tmp_path),
    )
    runner = ChuteRunner(config, None, "gpu-server", owner_hotkey="miner-hotkey")
    runner._gpu_cdi_devices = ["nvidia.com/gpu=GPU-UUID-1"]
    return runner


@pytest.mark.asyncio
async def test_platform_gpu_chute_receives_only_launch_jwt_and_attested_mtls(
    tmp_path, scratch_mounted, attested_identity, launch_signer
):
    runner = _workload_gpu_runner(tmp_path, attested_identity, launch_signer)
    runner._gpu_claims = {
        "chute_id": "chute-1",
        "job_id": None,
        "server_id": "gpu-server",
        "reservation_id": "reservation-1",
        "container_repository": "org/image",
        "container_manifest_digest": DIGEST,
    }
    run, recorded = _recording_run()
    token = _token(launch_signer, "config-gpu", server_id="gpu-server")
    patches = _deploy_patches(runner, run, digest_ref=f"docker.io/org/image@{DIGEST}")
    with patches[0], patches[1], patches[2], patches[3]:
        await runner.deploy(
            {
                "config_id": "config-gpu",
                "chute_id": "chute-1",
                "job_id": None,
                "reservation_id": "reservation-1",
                "gpu_launch_reservation_id": "reservation-1",
                # The body agrees with the token's signed dispatch claims.
                "image": "docker.io/org/image:tag",
                "image_digest": DIGEST,
                "registry": "registry.test",
                "registry_insecure": False,
                "job_ports": [],
                "token": token,
                "validator": "validator-hotkey",
                "ref_str": "app:chute",
                "ports": {"primary": 8000, "logging": 8001},
                "tee": True,
                "env_type": "tee",
                "compute_type": "gpu",
                **native.native_body_fields("gpu-server", "config-gpu"),
            }
        )

    podman_run = native.workload_container(call.args[0] for call in run.await_args_list)
    # A retry after a start that failed post storage creation must be able to reuse the name.
    assert podman_run[1:3] == ["--cgroup-manager=cgroupfs", "create"]
    assert "--replace" in podman_run
    assert podman_run.index("--replace") < podman_run.index("--name")
    env_values = _env_values(podman_run)
    # The launch JWT only through its own env-file, never the podman argv.
    assert "CHUTES_LAUNCH_JWT" not in env_values
    assert recorded["launch_env_file"] == {"CHUTES_LAUNCH_JWT": token}
    assert env_values["CHUTES_API_URL"] == "https://validator.test"
    # A delegated leaf (issuer == the agent cert), the key only via --env-file.
    leaf = _leaf(env_values)
    assert _claims(leaf)["issuer_spki_sha256"] == attested_identity.spki_sha256
    assert wc.spki_sha256(leaf) != attested_identity.spki_sha256
    assert "CHUTES_TEE_TLS_KEY" not in env_values
    assert set(recorded["env_file"]) == {"CHUTES_TEE_TLS_KEY"}
    _assert_no_agent_private_key(
        env_values, recorded["env_file"], attested_identity.spki_sha256
    )
    # Reservation-keyed claims (``chutes.gpu-signed-launch-claims``) carry no lease lineage.
    assert _claims(leaf)["lease_id"] is None
    # The SDK enumerates/attests exactly the assigned devices from this variable and posts them as
    # the launch-config claim's `gpus`; without it the Chutes validator rejects the claim (422).
    assert env_values["CHUTES_NVIDIA_DEVICES"] == ",".join(
        device.split("=", 1)[1]
        for index, device in enumerate(podman_run)
        if index > 0 and podman_run[index - 1] == "--device"
    )
    assert env_values["CHUTES_NVIDIA_DEVICES"].startswith("GPU-")
    # Exactly one bind mount at /cache, the placement's directory on the scratch; never /app.
    _assert_placement_cache(runner, "config-gpu", podman_run, tmp_path)
    for forbidden in (
        "CHUTES_HOST_ID",
        "CHUTES_API_KEY",
        "CHUTEFS_VOLUME_ID",
        "CHUTEFS_STORAGE_SESSION",
        "CHUTEFS_STORAGE_REFRESH",
    ):
        assert forbidden not in env_values


@pytest.mark.asyncio
async def test_platform_gpu_chute_leaf_binds_lease_generation(
    tmp_path, scratch_mounted, attested_identity, launch_signer
):
    """Per-workload GPU guest: the leaf carries the lease lineage and the JWT job_id must agree
    with the payload's."""
    runner = _workload_gpu_runner(tmp_path, attested_identity, launch_signer)
    runner.config.compute_type = "gpu"
    runner._gpu_claims = {
        "schema": WORKLOAD_CLAIMS_SCHEMA,
        "lease_id": "lease-workload-0001",
        "lease_generation": 3,
        "host_boot_generation": 1,
        "server_id": "gpu-server",
        "process_incarnation": "gpu-incarnation",
        "workload_identity": {
            "chute_id": "chute-1",
            "job_id": "job-7",
            # The workload identity pins the exact (registry-qualified) repository.
            "container_repository": "docker.io/org/image",
            "container_manifest_digest": DIGEST,
        },
    }
    run, recorded = _recording_run()
    token = _token(
        launch_signer, "config-lease", server_id="gpu-server", job_id="job-7"
    )
    deploy = {
        "config_id": "config-lease",
        "chute_id": "chute-1",
        "job_id": "job-7",
        **native.native_body_fields("gpu-server", "config-lease"),
        "lease_id": "lease-workload-0001",
        "lease_generation": 3,
        # The body agrees with the token's signed dispatch claims.
        "image": "docker.io/org/image:tag",
        "image_digest": DIGEST,
        "registry": "registry.test",
        "registry_insecure": False,
        "job_ports": [],
        "token": token,
        "validator": "validator-hotkey",
        "ref_str": "app:chute",
        "ports": {"primary": 8000, "logging": 8001},
        "tee": True,
        "env_type": "tee",
        "compute_type": "gpu",
    }
    patches = _deploy_patches(runner, run, digest_ref=f"docker.io/org/image@{DIGEST}")
    with patches[0], patches[1], patches[2], patches[3]:
        await runner.deploy(deploy)
    podman_run = native.workload_container(call.args[0] for call in run.await_args_list)
    claims = _claims(_leaf(_env_values(podman_run)))
    assert claims["lease_id"] == "lease-workload-0001"
    assert claims["lease_generation"] == 3
    assert claims["job_id"] == "job-7"
    # GPU guests bind the lease generation, not a CPU launch-reservation incarnation.
    assert claims["process_incarnation"] is None

    # A payload whose job_id disagrees with the verified token is refused before any pull.
    run2, _recorded = _recording_run()
    patches = _deploy_patches(runner, run2, digest_ref=f"docker.io/org/image@{DIGEST}")
    with patches[0], patches[1] as resolve, patches[2], patches[3]:
        with pytest.raises(
            RuntimeError, match="launch token does not match this deploy: job_id"
        ):
            await runner.deploy(
                {**deploy, "config_id": "config-lease", "job_id": None}
                | {
                    "token": _token(
                        launch_signer,
                        "config-lease",
                        server_id="gpu-server",
                        job_id=None,
                    ),
                    "job_id": "job-7",
                }
            )
    # A bound GPU runner may `podman inspect` its sole container first; nothing is pulled or run.
    assert not native.container_started(call.args[0] for call in run2.await_args_list)
    assert resolve.await_count == 0


@pytest.mark.asyncio
async def test_deploy_refuses_without_the_encrypted_scratch_mount(
    tmp_path, monkeypatch, attested_identity, launch_signer
):
    """No dm-crypt scratch at the configured mountpoint means no deploy: the runner must
    never create the cache on the verity root's overlay, and nothing (no pull, no podman run,
    no directory) happens before the refusal."""
    monkeypatch.setattr(runner_mod, "_scratch_is_mounted", lambda _path: False)
    runner = _cpu_runner(tmp_path, attested_identity, launch_signer)
    run = native.podman_mock()
    patches = _deploy_patches(runner, run)
    with patches[0], patches[1] as resolve, patches[2], patches[3]:
        with pytest.raises(RuntimeError, match="scratch is not mounted"):
            await runner.deploy(_cpu_deploy(launch_signer))
    assert run.await_count == 0
    assert resolve.await_count == 0
    assert not (tmp_path / "scratch" / "chutes-cache").exists()
    # The native placement (and its cache) is prepared only after the scratch check.
    assert not (tmp_path / "scratch" / "native-runtime").exists()
    assert runner._runtime == {}
    assert "config-cache" not in runner._containers


@pytest.mark.asyncio
async def test_deploy_refuses_a_cache_root_outside_the_scratch(
    tmp_path, scratch_mounted, attested_identity, launch_signer
):
    (tmp_path / "scratch").mkdir(exist_ok=True)
    config = AgentConfig(
        CHUTES_API_URL="https://validator.test/",
        CHUTES_COSIGN_PUBKEY=str(tmp_path / "cosign.pub"),
        CHUTES_EXTERNAL_HOST="203.0.113.10",
        CHUTES_CHUTE_SCRATCH_MOUNT=str(tmp_path / "scratch"),
        # A sibling that merely shares the prefix string is still outside the mount.
        CHUTES_CHUTE_CACHE_ROOT=str(tmp_path / "scratch-elsewhere" / "chutes-cache"),
        **_identity_kwargs(tmp_path, attested_identity, launch_signer),
    )
    runner = ChuteRunner(config, None, SERVER_ID, owner_hotkey="miner-hotkey")
    run = native.podman_mock()
    patches = _deploy_patches(runner, run)
    with patches[0], patches[1], patches[2], patches[3]:
        with pytest.raises(RuntimeError, match="outside the encrypted scratch"):
            await runner.deploy(_cpu_deploy(launch_signer))
    assert run.await_count == 0
    assert not (tmp_path / "scratch-elsewhere").exists()


@pytest.mark.parametrize("config_id", ["../escape", "a/b", "", ".hidden", "x" * 129])
@pytest.mark.asyncio
async def test_deploy_refuses_a_config_id_that_is_not_one_path_component(
    tmp_path, scratch_mounted, config_id, attested_identity, launch_signer
):
    runner = _cpu_runner(tmp_path, attested_identity, launch_signer)
    run = native.podman_mock()
    patches = _deploy_patches(runner, run)
    with patches[0], patches[1], patches[2], patches[3]:
        with pytest.raises(RuntimeError, match="single path component"):
            await runner.deploy(_cpu_deploy(launch_signer, config_id=config_id))
    assert run.await_count == 0
    assert not (tmp_path / "scratch" / "chutes-cache").exists()
    assert not (tmp_path / "scratch" / "native-runtime").exists()
    assert runner._runtime == {}


@pytest.mark.asyncio
async def test_stop_removes_the_per_workload_cache_and_tolerates_a_missing_one(
    tmp_path, scratch_mounted, attested_identity, launch_signer
):
    runner = _cpu_runner(tmp_path, attested_identity, launch_signer)
    run = native.podman_mock()
    patches = _deploy_patches(runner, run)
    with patches[0], patches[1], patches[2], patches[3]:
        await runner.deploy(_cpu_deploy(launch_signer))
    # The cache the chute actually used: the placement's quota-bound /cache under its
    # RuntimeResources root on the encrypted scratch (the mount _assert_placement_cache checks).
    resource = runner._runtime["config-cache"]
    placement_root, state_root = resource.root, resource.state_root
    native_cache = placement_root / "cache"
    assert native_cache.is_dir() and native_cache.is_relative_to(
        tmp_path / "scratch" / "native-runtime"
    )
    (native_cache / "hub" / "models--org--model").mkdir(parents=True)
    (native_cache / "hub" / "models--org--model" / "weights.bin").write_bytes(b"w" * 16)
    assert state_root.is_dir()
    # A per-config cache directory on the scratch: the stop removes it too (runner.py's
    # inline residue removal under CHUTES_CHUTE_CACHE_ROOT).
    cache_dir = tmp_path / "scratch" / "chutes-cache" / "config-cache"
    (cache_dir / "hub" / "models--org--model").mkdir(parents=True)
    (cache_dir / "hub" / "models--org--model" / "weights.bin").write_bytes(b"w" * 16)

    with patch("chutes_agent.runner._run", run):
        result = await runner.stop(native.stop_body(SERVER_ID, "config-cache"))
    # The stop proves the container's absence and its residue cleanup.
    assert result == {
        "status": "stopped",
        "container_absent": True,
        "security_cleanup_complete": True,
        "detail": "chute-config-cache",
    }
    # The placement's cache goes with its root, and the root's control state with it.
    assert not native_cache.exists()
    assert not placement_root.exists()
    assert not state_root.exists()
    assert "config-cache" not in runner._runtime
    assert not cache_dir.exists()
    assert (tmp_path / "scratch" / "chutes-cache").is_dir()
    assert "config-cache" not in runner._containers

    # A second stop (or a stop for a workload that never deployed) is not an error, and a
    # stop never needs the scratch check: teardown must always be able to proceed.
    with patch("chutes_agent.runner._run", run):
        again = await runner.stop(native.stop_body(SERVER_ID, "config-cache"))
        never = await runner.stop(native.stop_body(SERVER_ID, "config-never-deployed"))
    assert again["status"] == "stopped"
    assert never["status"] == "stopped"
    assert not native_cache.exists()
    assert not placement_root.exists()
    assert not cache_dir.exists()
    # A stop names an exact config_id of this server: a path-like id is refused before any
    # podman call, never treated as a removable path.
    calls = run.await_count
    with patch("chutes_agent.runner._run", run):
        with pytest.raises(RuntimeError, match="exact valid config_id"):
            await runner.stop(native.stop_body(SERVER_ID, "../never-deployed"))
    assert run.await_count == calls


@pytest.mark.asyncio
async def test_stop_retires_delegation_record(
    tmp_path, scratch_mounted, attested_identity, launch_signer
):
    runner = _cpu_runner(tmp_path, attested_identity, launch_signer)
    run = native.podman_mock()
    patches = _deploy_patches(runner, run)
    with patches[0], patches[1], patches[2], patches[3]:
        await runner.deploy(_cpu_deploy(launch_signer, "config-retire"))
    record = tmp_path / "delegations" / "config-retire.json"
    assert record.exists()
    with patch("chutes_agent.runner._run", run):
        await runner.stop(native.stop_body(SERVER_ID, "config-retire"))
    assert not record.exists()
    # The serial counter survives retirement: no serial is reused on this boot key.
    with patches[0], patches[1], patches[2], patches[3]:
        await runner.deploy(_cpu_deploy(launch_signer, "config-next"))
    created = native.created_containers(call.args[0] for call in run.await_args_list)
    leaf = _leaf(_env_values(created[-1]))
    # Each placement consumes a serial pair (container leaf W odd, measured leaf G = W+1),
    # so the first placement held 1 and 2 and the next container leaf is 3.
    assert leaf.serial_number == 3


@pytest.mark.asyncio
async def test_deploy_fails_closed_when_issuance_fails(
    tmp_path, scratch_mounted, attested_identity, launch_signer
):
    """An unreadable issuer key refuses the deploy before podman run and leaves no record."""
    runner = _cpu_runner(tmp_path, attested_identity, launch_signer)
    attested_identity.key_path.write_bytes(b"not a key")
    run = native.podman_mock()
    patches = _deploy_patches(runner, run)
    with patches[0], patches[1], patches[2], patches[3]:
        with pytest.raises(RuntimeError, match="workload credential issuance refused"):
            await runner.deploy(_cpu_deploy(launch_signer, "config-fail"))
    assert not native.container_created(call.args[0] for call in run.await_args_list)
    assert not (tmp_path / "delegations" / "config-fail.json").exists()
    assert not list((tmp_path / "delegations").glob("*.env"))
    assert "config-fail" not in runner._containers


@pytest.mark.asyncio
async def test_deploy_fails_closed_on_unverifiable_jwt(
    tmp_path, scratch_mounted, attested_identity, launch_signer
):
    """A token signed by another key, an opaque token, or one naming another server, config or
    chute is refused before any image pull."""
    runner = _cpu_runner(tmp_path, attested_identity, launch_signer)
    other = ec.generate_private_key(ec.SECP256R1())
    cases = {
        "not from the measured validator": launch_signer.token(
            config_id="config-bad", server_id=SERVER_ID, private_key=other
        ),
        "not a compact JWS": "opaque-launch-jwt",
        "does not match this deploy: sub": launch_signer.token(
            config_id="config-other", server_id=SERVER_ID
        ),
        "does not match this deploy: server_id": launch_signer.token(
            config_id="config-bad", server_id="another-td"
        ),
        "does not match this deploy: chute_id": launch_signer.token(
            config_id="config-bad", server_id=SERVER_ID, chute_id="chute-other"
        ),
    }
    for expected, token in cases.items():
        run = native.podman_mock()
        patches = _deploy_patches(runner, run)
        with patches[0], patches[1] as resolve, patches[2], patches[3]:
            with pytest.raises(RuntimeError, match=expected):
                await runner.deploy(
                    _cpu_deploy(launch_signer, "config-bad", token=token)
                )
        assert run.await_count == 0, expected
        assert resolve.await_count == 0, expected
    assert not (tmp_path / "delegations").exists() or not list(
        (tmp_path / "delegations").glob("*.json")
    )


@pytest.mark.asyncio
async def test_deploy_fails_closed_without_launch_public_key(
    tmp_path, scratch_mounted, attested_identity, launch_signer, monkeypatch
):
    monkeypatch.setattr(
        "chutes_agent.config.LAUNCH_PUBLIC_KEY_DEFAULT_PATHS",
        (str(tmp_path / "absent-1.pub"), str(tmp_path / "absent-2.pub")),
    )
    runner = _cpu_runner(tmp_path, attested_identity, launch_signer)
    runner.config.launch_public_key_path = None
    run = native.podman_mock()
    patches = _deploy_patches(runner, run)
    with patches[0], patches[1], patches[2], patches[3]:
        with pytest.raises(
            RuntimeError, match="no measured validator launch public key"
        ):
            await runner.deploy(_cpu_deploy(launch_signer, "config-nokey"))
    assert run.await_count == 0


@pytest.mark.asyncio
async def test_runner_start_sweeps_orphaned_env_files_and_records(
    tmp_path, attested_identity, launch_signer
):
    delegations = tmp_path / "delegations"
    delegations.mkdir()
    (delegations / "config-crashed.env").write_text("CHUTES_TEE_TLS_KEY=leftover\n")
    (delegations / "config-gone.json").write_text("{}")
    (delegations / "config-live.json").write_text("{}")
    runner = _cpu_runner(tmp_path, attested_identity, launch_signer)
    # Construction removes key files unconditionally; records wait for the container inventory.
    assert not (delegations / "config-crashed.env").exists()
    assert (delegations / "config-gone.json").exists()
    with patch.object(
        runner,
        "running_status",
        AsyncMock(return_value={"containers": ["config-live"]}),
    ):
        await runner.sweep_delegations()
    assert not (delegations / "config-gone.json").exists()
    assert (delegations / "config-live.json").exists()
    assert os.listdir(delegations) == ["config-live.json"]


@pytest.mark.asyncio
async def test_deploy_without_api_url_refuses_before_issuance(
    tmp_path, scratch_mounted, attested_identity, launch_signer
):
    """Configuration refusals run before issuance: no record, no key env-file, no podman run."""
    config = AgentConfig(
        CHUTES_COSIGN_PUBKEY=str(tmp_path / "cosign.pub"),
        CHUTES_EXTERNAL_HOST="203.0.113.10",
        **_identity_kwargs(tmp_path, attested_identity, launch_signer),
        **_scratch_kwargs(tmp_path),
        **_guest_kwargs(tmp_path),
    )
    runner = ChuteRunner(config, None, SERVER_ID, owner_hotkey="miner-hotkey")
    run = native.podman_mock()
    patches = _deploy_patches(runner, run)
    with patches[0], patches[1], patches[2], patches[3]:
        with pytest.raises(RuntimeError, match="CHUTES_API_URL is required"):
            await runner.deploy(_cpu_deploy(launch_signer, "config-nourl"))
    delegations = tmp_path / "delegations"
    assert not delegations.exists() or os.listdir(delegations) == []
    assert not native.container_created(call.args[0] for call in run.await_args_list)
    assert "config-nourl" not in runner._containers


@pytest.mark.asyncio
async def test_deploy_without_owner_hotkey_refuses_before_issuance(
    tmp_path, scratch_mounted, attested_identity, launch_signer
):
    """A runner without ``owner_hotkey`` (the miner's ss58 address, which the ingress gate and
    the chute's ``--miner-ss58`` carry) refuses the deploy before issuance."""
    config = _cpu_config(tmp_path, attested_identity, launch_signer)
    runner = ChuteRunner(config, None, SERVER_ID, owner_hotkey=None)
    run = native.podman_mock()
    patches = _deploy_patches(runner, run)
    with patches[0], patches[1], patches[2], patches[3]:
        with pytest.raises(RuntimeError, match="owner hotkey is unavailable"):
            await runner.deploy(_cpu_deploy(launch_signer, "config-noowner"))
    delegations = tmp_path / "delegations"
    assert not delegations.exists() or os.listdir(delegations) == []
    assert not native.container_created(call.args[0] for call in run.await_args_list)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["relay_start", "podman_run"])
async def test_deploy_failure_after_issuance_retires_record_and_key_file(
    tmp_path, scratch_mounted, attested_identity, launch_signer, failure
):
    """Any failure between issuance and a running container (the placement relay cannot start, or
    the container command fails) removes the delegation record and the 0600 key env-file. The
    quota-enforced placement directories are prepared before issuance.
    """
    runner = _cpu_runner(tmp_path, attested_identity, launch_signer)
    if failure == "podman_run":
        run, recorded = _recording_run()
        recording = run.side_effect

        async def _pull_ok_create_fails(cmd, *args, **kwargs):
            rc, out, err = await recording(cmd, *args, **kwargs)
            created = len(cmd) > 2 and cmd[2] == "create"
            return (1, out, "device setup failed") if created else (rc, out, err)

        run.side_effect = _pull_ok_create_fails
        expected = pytest.raises(
            RuntimeError, match=r"podman create failed \(exit 1\): device setup failed"
        )
        extra = contextlib.nullcontext()
    else:
        run, recorded = _recording_run()
        expected = pytest.raises(OSError, match="relay bridge is unavailable")
        extra = patch.object(
            native.Relay,
            "start",
            AsyncMock(side_effect=OSError("relay bridge is unavailable")),
        )
    patches = _deploy_patches(runner, run)
    with patches[0], patches[1], patches[2], patches[3], extra:
        with expected:
            await runner.deploy(_cpu_deploy(launch_signer, "config-midway"))
    delegations = tmp_path / "delegations"
    assert not (delegations / "config-midway.json").exists()
    assert not list(delegations.glob("*.env"))
    if failure == "podman_run":
        # The key file existed exactly for the container command and is gone afterwards, as is
        # the launch JWT's.
        assert recorded["env_file_mode"] == 0o600
        assert not recorded["env_file_path"].exists()
        assert not recorded["launch_env_file_path"].exists()
    else:
        assert not native.container_created(
            call.args[0] for call in run.await_args_list
        )
    assert "config-midway" not in runner._containers
    # The consumed serials are never reused: the failed placement held the pair 1/2 (the
    # container leaf W and the measured leaf G = W+1), so the next container leaf is serial 3.
    run_ok = native.podman_mock()
    patches = _deploy_patches(runner, run_ok)
    with patches[0], patches[1], patches[2], patches[3]:
        await runner.deploy(_cpu_deploy(launch_signer, "config-after"))
    leaf = _leaf(
        _env_values(
            native.workload_container(c.args[0] for c in run_ok.await_args_list)
        )
    )
    assert leaf.serial_number == 3
    assert (delegations / "config-after.json").exists()
