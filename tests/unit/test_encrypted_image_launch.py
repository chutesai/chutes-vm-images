"""Encrypted container images: an encrypted image's launch through the real ``ChuteRunner.deploy``
(the signed-body harness, with the image-key hand-off on a temporary root-only directory).

Before any pull the placement awaits its owner's key; the decrypted image must match the signed
config digest and the pinned repository digest.
"""

import asyncio
import hashlib
import json
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from chutes_agent import image_keys as waits
from chutes_agent import runner as runner_mod
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from chutes_guest_common import image_keys as handoff

from tests.unit.test_agent_channel_command_dedupe import _channel
from tests.unit.test_chute_runner_peer_env import DIGEST
from tests.unit.test_chute_runner_signed_body import harness_env  # noqa: F401
from tests.unit.test_chute_runner_signed_body import Harness, _body, _token

CONFIG_ID = "config-1"
CONFIG_DIGEST = "sha256:" + "c" * 64
PROXY_HOST = "127.0.0.1:5999"
REPOSITORY = "org/image"


@pytest.fixture(scope="module")
def owner_key():
    return rsa.generate_private_key(public_exponent=65537, key_size=3072)


def _pem(key):
    return key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ).decode("ascii")


def _spki(key):
    return hashlib.sha256(
        key.public_key().public_bytes(
            serialization.Encoding.DER,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    ).hexdigest()


def _claim(key):
    return {
        "scheme": "ocicrypt-jwe/v1",
        "config_digest": CONFIG_DIGEST,
        "recipient_spki_sha256": _spki(key),
    }


class _Proxy:
    instances: list = []

    def __init__(self, keypair, registry, **kwargs):
        self.kwargs = dict(kwargs)
        self.host = PROXY_HOST
        self.stopped = False
        _Proxy.instances.append(self)

    async def start(self):
        return self

    async def stop(self):
        self.stopped = True


class EncryptedHarness(Harness):
    """The signed-body harness over a registry-relative repository (the proxy path), with the
    image-key hand-off on a temporary directory and podman's inspection of the decrypted image.
    """

    def __init__(self, tmp_path, attested_identity, launch_signer, **overrides):
        super().__init__(tmp_path, attested_identity, launch_signer, **overrides)
        root = tmp_path / "image-keys"
        root.mkdir(mode=0o700, exist_ok=True)
        os.chmod(root, 0o700)
        self.store = handoff.ImageKeyStore(root, require_private=False)
        self.runner._image_keys = waits.ImageKeyWaits(self.store, poll_seconds=0.02)
        self.image_id = CONFIG_DIGEST
        self.repo_digests = [f"{PROXY_HOST}/{REPOSITORY}@sha256:{'9' * 64}", None]
        self.pull_result = (0, "", "")
        self.key_present_during_pull = None
        _Proxy.instances = []

    async def run(self, cmd, *args, **kwargs):
        if cmd[1:2] == ["pull"]:
            self.calls.append(list(cmd))
            key = (
                cmd[cmd.index("--decryption-key") + 1]
                if "--decryption-key" in cmd
                else None
            )
            self.key_present_during_pull = key is not None and os.path.exists(key)
            return self.pull_result
        if cmd[1:3] == ["image", "inspect"] and len(cmd) == 4:
            self.calls.append(list(cmd))
            digests = [
                f"{PROXY_HOST}/{REPOSITORY}@{DIGEST}" if entry is None else entry
                for entry in self.repo_digests
            ]
            return (
                0,
                json.dumps(
                    [
                        {
                            "Id": self.image_id.removeprefix("sha256:"),
                            "RepoDigests": digests,
                        }
                    ]
                ),
                "",
            )
        return await super().run(cmd, *args, **kwargs)

    async def deploy(self, body, **kwargs):
        with patch.object(runner_mod, "RegistrySigningProxy", _Proxy):
            return await super().deploy(body, **kwargs)


def _encrypted_body(launch_signer, key, **claims):
    token = _token(
        launch_signer,
        container_repository=REPOSITORY,
        image_encryption=_claim(key),
        **claims,
    )
    return _body(launch_signer, token=token, image=f"{REPOSITORY}:tag")


async def _until_awaiting(harness):
    for _ in range(500):
        if harness.runner._image_keys.awaiting_launch(CONFIG_ID) is not None:
            return
        await asyncio.sleep(0.01)
    raise AssertionError("the deploy never awaited its image key")


@pytest.mark.asyncio
async def test_an_encrypted_launch_awaits_its_key_then_pulls_decrypting_and_applies(
    harness_env, tmp_path, attested_identity, launch_signer, owner_key  # noqa: F811
):
    harness = EncryptedHarness(tmp_path, attested_identity, launch_signer)
    deploy = asyncio.create_task(
        harness.deploy(_encrypted_body(launch_signer, owner_key))
    )
    await _until_awaiting(harness)
    # Nothing is pulled while the placement awaits its key.
    assert harness.pulls() == []
    # The heartbeat: the deploy holds the lifecycle lock, so the wait alone (bare liveness).
    status = await asyncio.wait_for(harness.runner.running_status(), 2)
    assert set(status) == {"image_keys"}
    (entry,) = status["image_keys"]
    assert (entry["config_id"], entry["state"]) == (CONFIG_ID, "awaiting")
    record = harness.store.read_wait(CONFIG_ID)
    assert record["recipient_spki_sha256"] == _spki(owner_key)
    assert (
        handoff.offer_key(harness.store, CONFIG_ID, _pem(owner_key), now=1.0)
        == "accepted"
    )
    result = await asyncio.wait_for(deploy, 10)
    assert result["status"] == "deployed"
    (pull,) = harness.pulls()
    key_path = str(harness.store.key_path(CONFIG_ID))
    assert pull == [
        harness.runner.podman,
        "pull",
        "--tls-verify=false",
        "--decryption-key",
        key_path,
        f"{PROXY_HOST}/{REPOSITORY}:pinned-{DIGEST.removeprefix('sha256:')}",
    ]
    assert harness.key_present_during_pull is True
    assert not os.path.exists(key_path)
    (proxy,) = _Proxy.instances
    assert proxy.stopped
    assert proxy.kwargs["synthetic_manifest"] == runner_mod.SyntheticManifest(
        repository=REPOSITORY,
        tag=f"pinned-{DIGEST.removeprefix('sha256:')}",
        pinned=DIGEST,
        config_digest=CONFIG_DIGEST,
    )
    # Index 0 is never read: the pinned digest was the second entry.
    harness.resolve_digest.assert_not_awaited()
    assert harness.cosign.await_args.args[0] == f"{PROXY_HOST}/{REPOSITORY}@{DIGEST}"
    assert _argv_image(harness.podman_run()) == f"{PROXY_HOST}/{REPOSITORY}@{DIGEST}"
    launch = harness.runner._statement_launches[CONFIG_ID]
    assert launch["image_encryption"] == _claim(owner_key)
    assert harness.store.read_wait(CONFIG_ID)["state"] == handoff.STATE_APPLIED
    assert harness.runner._image_keys.heartbeat()[0]["state"] == "applied"
    # The channel is closed for this launch from here on.
    assert (
        handoff.offer_key(harness.store, CONFIG_ID, _pem(owner_key), now=2.0)
        == handoff.KEY_APPLIED
    )


def _argv_image(podman_run):
    return podman_run[podman_run.index("chutes") - 1]


@pytest.mark.asyncio
async def test_a_decrypted_image_whose_id_differs_from_the_signed_config_is_rejected(
    harness_env, tmp_path, attested_identity, launch_signer, owner_key  # noqa: F811
):
    harness = EncryptedHarness(tmp_path, attested_identity, launch_signer)
    harness.image_id = "sha256:" + "d" * 64
    deploy = asyncio.create_task(
        harness.deploy(_encrypted_body(launch_signer, owner_key))
    )
    await _until_awaiting(harness)
    handoff.offer_key(harness.store, CONFIG_ID, _pem(owner_key), now=1.0)
    with pytest.raises(waits.ImageKeyFailure) as raised:
        await asyncio.wait_for(deploy, 10)
    assert raised.value.code == "image_key_rejected"
    harness.cosign.assert_not_awaited()
    assert harness.delegation_records() == []
    assert not os.path.exists(harness.store.key_path(CONFIG_ID))
    assert harness.runner._image_keys.heartbeat() == []


@pytest.mark.asyncio
async def test_repodigests_without_the_pinned_manifest_are_refused(
    harness_env, tmp_path, attested_identity, launch_signer, owner_key  # noqa: F811
):
    harness = EncryptedHarness(tmp_path, attested_identity, launch_signer)
    harness.repo_digests = [f"{PROXY_HOST}/{REPOSITORY}@sha256:{'9' * 64}"]
    deploy = asyncio.create_task(
        harness.deploy(_encrypted_body(launch_signer, owner_key))
    )
    await _until_awaiting(harness)
    handoff.offer_key(harness.store, CONFIG_ID, _pem(owner_key), now=1.0)
    with pytest.raises(RuntimeError, match="do not include validator-pinned " + DIGEST):
        await asyncio.wait_for(deploy, 10)
    harness.cosign.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stderr, code",
    [
        (
            "decrypting layer sha256:x: no suitable key unwrapper found",
            "image_key_rejected",
        ),
        ('layer 1 does not match config\'s DiffID "sha256:y"', "image_key_rejected"),
        ("pinging container registry: connection refused", None),
    ],
)
async def test_a_failed_decrypting_pull_deletes_the_key_and_names_its_reason(
    harness_env,  # noqa: F811
    tmp_path,
    attested_identity,
    launch_signer,
    owner_key,
    stderr,
    code,  # noqa: F811
):
    harness = EncryptedHarness(tmp_path, attested_identity, launch_signer)
    harness.pull_result = (125, "", stderr)
    deploy = asyncio.create_task(
        harness.deploy(_encrypted_body(launch_signer, owner_key))
    )
    await _until_awaiting(harness)
    handoff.offer_key(harness.store, CONFIG_ID, _pem(owner_key), now=1.0)
    with pytest.raises(RuntimeError) as raised:
        await asyncio.wait_for(deploy, 10)
    assert getattr(raised.value, "code", None) == code
    assert harness.key_present_during_pull is True
    assert sorted(p.name for p in harness.store.root.iterdir()) == [".lock"]


@pytest.mark.asyncio
async def test_no_key_times_out_with_nothing_pulled_and_the_ledger_clean(
    harness_env, tmp_path, attested_identity, launch_signer, owner_key  # noqa: F811
):
    harness = EncryptedHarness(tmp_path, attested_identity, launch_signer)
    with patch.object(harness.runner, "_image_key_wait_seconds", lambda: 0.3):
        with pytest.raises(waits.ImageKeyFailure) as raised:
            await harness.deploy(_encrypted_body(launch_signer, owner_key))
    assert raised.value.code == "image_key_timeout"
    assert harness.pulls() == [] and _Proxy.instances == []
    ledger = tmp_path / "run-native-runtime" / "images.json"
    assert not ledger.exists() or json.loads(ledger.read_text()) == []
    assert sorted(p.name for p in harness.store.root.iterdir()) == [".lock"]
    (entry,) = harness.runner._image_keys.heartbeat()
    assert entry["state"] == "timeout"
    # The heartbeat outside the lock carries the inventory plus the timeout entry.
    with patch.object(
        harness.runner,
        "_running_status_locked",
        AsyncMock(return_value={"containers": []}),
    ):
        status = await harness.runner.running_status()
    assert status["containers"] == [] and status["image_keys"][0]["state"] == "timeout"


@pytest.mark.asyncio
async def test_a_stop_wakes_a_deploy_that_awaits_its_key(
    harness_env, tmp_path, attested_identity, launch_signer, owner_key  # noqa: F811
):
    harness = EncryptedHarness(tmp_path, attested_identity, launch_signer)
    deploy = asyncio.create_task(
        harness.deploy(_encrypted_body(launch_signer, owner_key))
    )
    await _until_awaiting(harness)
    stopped = AsyncMock(return_value={"status": "stopped"})
    with patch.object(harness.runner, "_stop_locked", stopped):
        result = await asyncio.wait_for(
            harness.runner.stop({"config_id": CONFIG_ID, "server_id": "x"}), 5
        )
    assert result == {"status": "stopped"}
    with pytest.raises(RuntimeError, match="ended while it awaited its image key"):
        await deploy
    assert harness.pulls() == []
    assert sorted(p.name for p in harness.store.root.iterdir()) == [".lock"]


@pytest.mark.asyncio
async def test_an_encrypted_launch_on_the_direct_pull_path_is_refused_before_waiting(
    harness_env, tmp_path, attested_identity, launch_signer, owner_key  # noqa: F811
):
    harness = EncryptedHarness(tmp_path, attested_identity, launch_signer)
    token = _token(
        launch_signer,
        registry="dev-registry.test:5000",
        registry_insecure=True,
        container_repository=REPOSITORY,
        image_encryption=_claim(owner_key),
    )
    body = _body(
        launch_signer,
        token=token,
        image=f"{REPOSITORY}:tag",
        registry="dev-registry.test:5000",
        registry_insecure=True,
    )
    with pytest.raises(
        RuntimeError, match="only through the agent's verifying registry proxy"
    ):
        await harness.deploy(body)
    assert harness.pulls() == [] and harness.runner._image_keys.heartbeat() == []
    assert harness.store.read_wait(CONFIG_ID) is None


@pytest.mark.asyncio
async def test_a_malformed_claim_refuses_the_deploy_before_any_podman_call(
    harness_env, tmp_path, attested_identity, launch_signer, owner_key  # noqa: F811
):
    harness = EncryptedHarness(tmp_path, attested_identity, launch_signer)
    for claim in (None, {**_claim(owner_key), "scheme": "ocicrypt-jwe/v9"}):
        token = _token(
            launch_signer, container_repository=REPOSITORY, image_encryption=claim
        )
        with pytest.raises(RuntimeError, match="image_encryption claim is malformed"):
            await harness.deploy(
                _body(launch_signer, token=token, image=f"{REPOSITORY}:tag")
            )
    assert harness.calls == []


@pytest.mark.asyncio
async def test_a_plain_launch_keeps_its_signed_values_pull_and_heartbeat(
    harness_env, tmp_path, attested_identity, launch_signer  # noqa: F811
):
    harness = Harness(tmp_path, attested_identity, launch_signer)
    body = _body(launch_signer)
    verified = harness.runner._verified_launch_identity(body)
    assert "image_encryption" not in verified
    await harness.deploy(body)
    (pull,) = harness.pulls()
    assert (
        "--decryption-key" not in pull and pull[-1] == "docker.io/org/image@" + DIGEST
    )
    assert "image_encryption" not in harness.runner._statement_launches[CONFIG_ID]
    harness.resolve_digest.assert_awaited_once()
    with patch.object(
        harness.runner,
        "_running_status_locked",
        AsyncMock(return_value={"containers": ["x"]}),
    ):
        assert await harness.runner.running_status() == {"containers": ["x"]}


@pytest.mark.asyncio
async def test_the_deploy_ack_carries_the_failure_reason():
    async def handler(command, data):
        raise waits.ImageKeyFailure("image_key_timeout", "no image key was accepted")

    channel = _channel(handler)
    await channel._handle_command(
        {
            "command": "deploy_chute",
            "command_id": "deploy-1",
            "data": {"config_id": "c"},
        }
    )
    (call,) = channel.sio.emit.await_args_list
    event, ack = call.args
    assert event == "agent_command_ack"
    assert ack["status"] == "error"
    assert ack["failure_reason"] == "image_key_timeout"
    assert ack["detail"].startswith("image_key_timeout: ")
    # Any other failure's ack carries no failure_reason.

    async def plain(command, data):
        raise RuntimeError("podman pull failed")

    channel = _channel(plain)
    await channel._handle_command(
        {
            "command": "deploy_chute",
            "command_id": "deploy-2",
            "data": {"config_id": "c"},
        }
    )
    (call,) = channel.sio.emit.await_args_list
    assert "failure_reason" not in call.args[1]


def test_the_measured_wait_is_bounded(tmp_path, attested_identity, launch_signer):
    from tests.unit.test_chute_runner_peer_env import _cpu_config

    config = _cpu_config(tmp_path, attested_identity, launch_signer)
    assert config.image_key_wait_seconds == 1800
    assert config.image_key_root == "/run/chutes-image-keys"
    for value in (59, 7201):
        with pytest.raises(ValueError):
            _cpu_config(
                tmp_path,
                attested_identity,
                launch_signer,
                CHUTES_IMAGE_KEY_WAIT_SECONDS=value,
            )
    runner = runner_mod.ChuteRunner(config, None, "server", owner_hotkey="hotkey")
    assert runner._image_key_wait_seconds() == 1800
    runner.config = type("Config", (), {"image_key_wait_seconds": 5})()
    with pytest.raises(RuntimeError, match="out of its bounds"):
        runner._image_key_wait_seconds()


@pytest.mark.asyncio
async def test_a_runner_built_without_init_creates_its_waits_on_first_use():
    """Suites build ``ChuteRunner.__new__`` runners; their stop and heartbeat reach the waits."""
    runner = runner_mod.ChuteRunner.__new__(runner_mod.ChuteRunner)
    runner.config = SimpleNamespace()
    created = runner._key_waits()
    assert created is runner._key_waits() and runner._image_keys is created
    assert created.store.root == handoff.ROOT
    created.abort()
    # No hand-off tmpfs on this host: the end of a launch touches nothing.
    await created.end(CONFIG_ID)
    assert created.heartbeat() == []


@pytest.mark.asyncio
async def test_an_encrypted_launch_ships_no_container_output_and_a_plain_one_ships_it(
    harness_env,  # noqa: F811
    tmp_path,
    attested_identity,
    launch_signer,
    owner_key,
    monkeypatch,
):
    """The agent never ships an encrypted image's container output (its log collector is built
    with shipping off); a plain launch's collector keeps shipping."""
    import tests.unit.test_chute_runner_signed_body as signed_body

    built = []

    class Recorder:
        def __init__(self, *args, **kwargs):
            built.append(kwargs)

        def start(self):
            return None

    monkeypatch.setattr(signed_body, "_Started", Recorder)
    harness = EncryptedHarness(tmp_path / "encrypted", attested_identity, launch_signer)
    deploy = asyncio.create_task(
        harness.deploy(_encrypted_body(launch_signer, owner_key))
    )
    await _until_awaiting(harness)
    handoff.offer_key(harness.store, CONFIG_ID, _pem(owner_key), now=1.0)
    assert (await asyncio.wait_for(deploy, 10))["status"] == "deployed"
    assert [kw["shipping_allowed"] for kw in built if "shipping_allowed" in kw] == [
        False
    ]
    built.clear()
    plain = Harness(tmp_path / "plain", attested_identity, launch_signer)
    assert (await plain.deploy(_body(launch_signer)))["status"] == "deployed"
    assert [kw["shipping_allowed"] for kw in built if "shipping_allowed" in kw] == [
        True
    ]


@pytest.mark.asyncio
async def test_an_encrypted_launch_gate_forwards_no_logging_port_and_a_plain_one_does(
    harness_env, tmp_path, attested_identity, launch_signer, owner_key  # noqa: F811
):
    """An encrypted launch's gate is written without a logging upstream and a plain launch's gate
    forwards logging; the container's 8001 is a reserved job port for the encrypted launch."""
    from chutes_agent import egress, ingress_policy

    harness = EncryptedHarness(tmp_path / "encrypted", attested_identity, launch_signer)
    deploy = asyncio.create_task(
        harness.deploy(_encrypted_body(launch_signer, owner_key))
    )
    await _until_awaiting(harness)
    handoff.offer_key(harness.store, CONFIG_ID, _pem(owner_key), now=1.0)
    assert (await asyncio.wait_for(deploy, 10))["status"] == "deployed"
    relay = harness.runner._egress[CONFIG_ID]
    assert relay.launch["image_encryption"] == _claim(owner_key)
    assert egress.forwards_logging(relay.launch) is False
    assert relay.gate["ports"] == relay.launch["ports"]
    assert 8001 in ingress_policy.reserved_ports(relay.launch)
    plain = Harness(tmp_path / "plain", attested_identity, launch_signer)
    assert (await plain.deploy(_body(launch_signer)))["status"] == "deployed"
    relay = plain.runner._egress[CONFIG_ID]
    assert "image_encryption" not in relay.launch
    assert egress.forwards_logging(relay.launch) is True
