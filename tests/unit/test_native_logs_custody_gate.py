"""On the agent, the verified custody policy decides native log shipping.

``custody_recipient.prepare`` returns a ``CustodyPreparation`` (podman arguments, strings only,
and the verified policy's ``support_log_access``); the runner adds the arguments and
hands the flag to ``NativeLogCollector``, which never ships when the policy denies it, whatever
the validator answers. Launches without a custody context rely on the validator's gate.
"""

import asyncio
import json
import os
from types import SimpleNamespace

import pytest
import test_chute_runner_signed_body as signed_body
from chutes_agent import custody_recipient, native_logs
from chutes_agent.custody_recipient import CustodyPreparation, log_shipping
from test_chute_runner_signed_body import Harness, _body, harness_env  # noqa: F401

SECRET_ARGS = [
    "-v",
    "/run/chutes-agent/secrets/config-1:/run/chutes/secrets:ro",
    "-e",
    "CHUTES_SEALED_SECRETS_DIR=/run/chutes/secrets",
]


class Recorder:
    """Stands in for NativeLogCollector and NativeTelemetry; records the collector's flag."""

    built = []

    def __init__(self, *args, **kwargs):
        Recorder.built.append((args, kwargs))

    def start(self):
        return None


@pytest.mark.asyncio
@pytest.mark.parametrize("flag,shipping", [(False, False), (True, True), (None, True)])
async def test_prepare_result_reaches_the_runner_argv_and_the_collector(
    harness_env,  # noqa: F811 - the shared runner harness fixture
    monkeypatch,
    tmp_path,
    attested_identity,
    launch_signer,
    flag,
    shipping,
):
    async def prepare(_runner, _launch, _digest):
        return CustodyPreparation(args=list(SECRET_ARGS), support_log_access=flag)

    monkeypatch.setattr(custody_recipient, "prepare", prepare)
    monkeypatch.setattr(signed_body, "_Started", Recorder)
    Recorder.built = []
    harness = Harness(tmp_path, attested_identity, launch_signer)
    result = await harness.deploy(_body(launch_signer))
    assert result["status"] == "deployed"
    argv = harness.podman_run()
    # The podman argv holds only strings, and the preparation's arguments verbatim.
    assert all(isinstance(value, str) for value in argv)
    start = argv.index(SECRET_ARGS[1]) - 1
    assert argv[start : start + len(SECRET_ARGS)] == SECRET_ARGS
    collectors = [
        kwargs for _args, kwargs in Recorder.built if "shipping_allowed" in kwargs
    ]
    assert collectors == [{"shipping_allowed": shipping}]
    # The flag is kept per placement only until the collector is built.
    assert "config-1" not in log_shipping(harness.runner)


def _collector(tmp_path, **kwargs):
    (tmp_path / "logs").mkdir(exist_ok=True)
    state_root = tmp_path / "state"
    state_root.mkdir(exist_ok=True)
    resource = SimpleNamespace(
        root=tmp_path,
        state_root=state_root,
        placement_binding=None,
        identity={
            "server_id": "s",
            "config_id": "c",
            "enrollment_generation": 1,
            "placement_generation": 2,
            "operation_id": "op",
        },
        policy={"logs": {"segment_bytes": 64, "retained_segments": 5}},
    )
    return native_logs.NativeLogCollector(resource, SimpleNamespace(), **kwargs)


def test_denying_policy_starts_the_collector_stopped(tmp_path):
    stopped = _collector(tmp_path, shipping_allowed=False)
    assert stopped.state["stopped"] is True
    assert json.loads(stopped.checkpoint.read_text())["stopped"] is True


def test_denying_policy_stops_a_restored_checkpoint(tmp_path):
    shipping = _collector(tmp_path)
    assert shipping.state["stopped"] is False
    restored = _collector(tmp_path, shipping_allowed=False)
    assert restored.state["stopped"] is True
    assert restored.state["stream_id"] == shipping.state["stream_id"]


def test_stopped_collector_never_posts_even_if_the_validator_would_accept(tmp_path):
    collector = _collector(tmp_path, shipping_allowed=False)
    collector.path.write_bytes(b"2026-09-11T12:00:00.000000001Z stdout F line\n")
    posted = []

    class Client:
        async def post(self, *args, **kwargs):
            posted.append(args)
            raise AssertionError("a denied collector shipped")

    collector.client = Client()

    async def run():
        collector.start()
        await asyncio.sleep(0.05)
        collector.closed = True
        collector.task.cancel()
        try:
            await collector.task
        except asyncio.CancelledError:
            pass

    asyncio.run(run())
    assert posted == []
    # Local capture remains for bounded owner reads.
    assert (collector.directory / "_chute.log").read_text() == "line\n"


def _policy(*, support_log_access, generation=1, owner="owner"):
    return SimpleNamespace(
        support_log_access=support_log_access,
        policy_generation=generation,
        owner_id=owner,
    )


def _prepare_without_secrets(monkeypatch, tmp_path, policy):
    """``prepare`` for a launch that releases no secret. The agent runs as root and gives the
    secret directory to the container's user; without root the test records those ownership
    calls instead (the directory is still created)."""
    chowns = []
    if os.geteuid() != 0:
        monkeypatch.setattr(
            custody_recipient.os,
            "fchown",
            lambda _fd, uid, gid: chowns.append((uid, gid)),
        )
    monkeypatch.setattr(custody_recipient, "STATE_ROOT", tmp_path)
    monkeypatch.setattr(custody_recipient, "ROOT", tmp_path / "secrets")
    monkeypatch.setattr(custody_recipient, "is_private_tmpfs", lambda _path: True)
    monkeypatch.setattr(
        custody_recipient,
        "workload_claims",
        lambda *_args, **_kwargs: {"config_id": "config-1"},
    )
    loaded = []

    async def load_policy():
        loaded.append(True)
        return policy

    async def recipient(*_args):
        return SimpleNamespace(
            client=SimpleNamespace(policy=None, load_policy=load_policy)
        )

    monkeypatch.setattr(custody_recipient, "workload_recipient", recipient)
    runner = SimpleNamespace(config=SimpleNamespace(custody_recipient_enabled=True))
    launch = {
        "config_id": "config-1",
        "user_id": "owner",
        "code_sha256": "c" * 64,
        "container_manifest_digest": "sha256:" + "d" * 64,
        "custody": {
            "code_sha256": "c" * 64,
            "policy_id": "a" * 64,
            "policy_generation": 1,
            "secrets": [],
            "sealed_secret_ids": [],
        },
    }
    result = asyncio.run(
        custody_recipient.prepare(runner, launch, launch["container_manifest_digest"])
    )
    assert (tmp_path / "secrets" / "config-1").is_dir()
    if os.geteuid() != 0:
        # The empty directory alone is chowned, to the container's user.
        assert chowns == [(1000, 1000)]
    return result, loaded


@pytest.mark.parametrize("allowed", [False, True])
def test_prepare_loads_the_policy_when_no_secret_is_released(
    monkeypatch, tmp_path, allowed
):
    result, loaded = _prepare_without_secrets(
        monkeypatch, tmp_path, _policy(support_log_access=allowed)
    )
    assert loaded == [True]
    assert isinstance(result, CustodyPreparation)
    assert result.support_log_access is allowed
    assert all(isinstance(value, str) for value in result.args)
    assert result.args[-1] == "CHUTES_SEALED_SECRETS_DIR=/run/chutes/secrets"


@pytest.mark.parametrize(
    "policy",
    [
        _policy(support_log_access=True, generation=2),
        _policy(support_log_access=True, owner="other"),
    ],
)
def test_prepare_refuses_another_policy_generation_or_owner(
    monkeypatch, tmp_path, policy
):
    with pytest.raises(RuntimeError, match="relaunch required"):
        _prepare_without_secrets(monkeypatch, tmp_path, policy)


def test_launch_without_custody_context_defers_to_the_validator_gate():
    runner = SimpleNamespace(config=SimpleNamespace())
    result = asyncio.run(
        custody_recipient.prepare(runner, {"custody": None}, "sha256:x")
    )
    assert result == CustodyPreparation(args=[], support_log_access=None)


def test_deny_shipping_stops_a_running_collector_and_keeps_local_capture(tmp_path):
    """A denying private-mount policy verified after the collector started
    stops shipping (the checkpoint records it); the loop drops the pending batch and never
    posts again; local capture remains."""
    collector = _collector(tmp_path)
    assert collector.state["stopped"] is False
    collector.deny_shipping()
    assert collector.state["stopped"] is True
    assert json.loads(collector.checkpoint.read_text())["stopped"] is True
    collector.deny_shipping()  # idempotent
    collector.path.write_bytes(b"2026-09-11T12:00:00.000000001Z stdout F line\n")
    posted = []

    class Client:
        async def post(self, *args, **kwargs):
            posted.append(args)
            raise AssertionError("a denied collector shipped")

    collector.client = Client()

    async def run():
        collector.start()
        await asyncio.sleep(0.05)
        collector.closed = True
        collector.task.cancel()
        try:
            await collector.task
        except asyncio.CancelledError:
            pass

    asyncio.run(run())
    assert posted == []
    assert collector.state["pending"] is None
    assert (collector.directory / "_chute.log").read_text() == "line\n"
    # A restored checkpoint stays stopped even when the launch policy allowed shipping.
    assert _collector(tmp_path, shipping_allowed=True).state["stopped"] is True
