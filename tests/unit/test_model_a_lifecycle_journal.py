"""The lifecycle journal: operation order, replays and agent restarts within one boot."""
import json
import stat
import sys
import asyncio
from pathlib import Path
from unittest.mock import AsyncMock
from types import SimpleNamespace
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "chutes-agent"))
from chutes_agent.lifecycle import LifecycleJournal


def operation(config="a", generation=1):
    return {"server_id": "gcp-1", "config_id": config, "enrollment_generation": 2,
        "placement_generation": generation, "operation_id": f"op-{config}", "token": "signed-a"}


def test_stopped_deploy_cannot_resurrect_after_agent_restart(tmp_path):
    path = tmp_path / "lifecycle.json"
    journal = LifecycleJournal(path, 2)
    journal.begin(operation())
    journal.stopped(operation(), security_cleanup_complete=True)
    recovered = LifecycleJournal(path, 2)
    with pytest.raises(RuntimeError, match="already stopped"):
        recovered.begin(operation())


def test_conflicting_replay_and_stale_stop_preserve_new_owner(tmp_path):
    journal = LifecycleJournal(tmp_path / "lifecycle.json", 2)
    journal.begin(operation())
    with pytest.raises(RuntimeError, match="changed its payload"):
        journal.begin({**operation(), "token": "other-signed-data"})
    journal.stopped(operation(), security_cleanup_complete=True)
    newer = operation("b", 2)
    journal.begin(newer)
    assert (
        journal.stopped(operation(), security_cleanup_complete=True)["status"]
        == "stale"
    )
    assert journal.state["active"]["config_id"] == "b"


def test_corrupt_or_foreign_journal_is_not_idle(tmp_path):
    path = tmp_path / "lifecycle.json"
    path.write_text(json.dumps({"version": 1, "enrollment_generation": 9, "revision": 0, "terminal_generation": 0}))
    with pytest.raises(RuntimeError, match="another enrollment"):
        LifecycleJournal(path, 2)


@pytest.mark.asyncio
async def test_duplicate_after_restart_requires_live_relay(tmp_path):
    from chutes_agent.runner import ChuteRunner
    path = tmp_path / "lifecycle.json"
    journal = LifecycleJournal(path, 2)
    journal.begin(operation())
    runner = object.__new__(ChuteRunner)
    runner._deploy_lock = asyncio.Lock()
    runner._lifecycle = LifecycleJournal(path, 2)
    # The restarted agent rebuilt the runtime resources but holds no egress relay for "a".
    runner._runtime = {"a": SimpleNamespace()}
    runner._egress = {}
    runner._verified_launch_identity = lambda data: data
    runner._running_status_locked = AsyncMock(return_value={"containers": ["a"], "all_containers": ["chute-a"]})
    with pytest.raises(RuntimeError, match="lost placement enforcement; teardown required"):
        await runner.deploy(operation())
    assert runner._lifecycle.state["active"]["config_id"] == "a"


@pytest.mark.asyncio
async def test_restart_cleanup_failure_retains_custody(tmp_path):
    from chutes_agent.runner import ChuteRunner
    runner = object.__new__(ChuteRunner)
    runner._lifecycle = LifecycleJournal(tmp_path / "lifecycle.json", 2)
    runner._lifecycle.begin(operation())
    order = []

    async def sweep():
        order.append("sweep")

    async def stop(_data):
        order.append("stop")
        raise RuntimeError("container absence unknown")

    # The ingress gates are swept before the interrupted placement's stop.
    runner.sweep_ingress_gates = AsyncMock(side_effect=sweep)
    runner.stop = AsyncMock(side_effect=stop)
    await runner.retire_interrupted_placement()
    assert runner._lifecycle.state["active"]["config_id"] == "a"
    runner.stop.assert_awaited_once_with(runner._lifecycle.state["active"])
    runner.sweep_ingress_gates.assert_awaited_once_with()
    assert order == ["sweep", "stop"]


@pytest.mark.asyncio
async def test_managed_ssh_seeds_the_signed_key_read_only_on_the_enforced_path(monkeypatch, tmp_path):
    """The fence's preflight seeds the owner store with the signed owner key before the container
    is built, and the container gets the managed flag, that store as a read-only mount and its
    job port on the owner overlay address only."""
    from chutes_agent import runner as module
    from chutes_agent import runtime_resources
    runner = object.__new__(module.ChuteRunner)
    runner.config = SimpleNamespace(
        owner_store_root=str(tmp_path / "owners"),
        ca_path=None,
        chute_scratch_mount_path=str(tmp_path / "scratch"),
        wg_iface="wg0",
        wg_peer_state_path=str(tmp_path / "wg" / "peers.json"),
        ingress_overlay_ip="10.66.0.1",
        ingress_workload_state_path=str(tmp_path / "ingress" / "workload.nft"),
    )
    runner.podman = "podman"
    runner._runtime = {}
    runner._containers = {}
    runner._gpu_cdi_devices = []
    runner.owner_hotkey = "platform-accounting"
    runner._chute_cache_dir = lambda config_id: str(tmp_path / "cache")
    runner._garbage_collect_managed_images = AsyncMock()
    plane = []
    runner._refuse_provisioned_boot = lambda: plane.append("refuse_provisioned_boot")
    key = "ssh-ed25519 signed-key-fixture"
    # The runner reads ports/job_ports/ref_str/validator_ss58 from the verified launch dict.
    launch = {
        "config_id": "a",
        "ssh_enabled": True,
        "owner_ssh_public_key": key,
        "ports": {"primary": 8000, "logging": 8001},
        "job_ports": [{"port": 8888, "proto": "http"}],
        "ref_str": "chute:job",
        "validator_ss58": "validator",
    }
    runner._verified_launch_identity = lambda data: launch
    monkeypatch.setattr(module, "JOBSSH_BRIDGE_ROOT", str(tmp_path / "bridge"))
    # Quota/cgroup work is outside this vector's subject.
    monkeypatch.setattr(
        runtime_resources, "RuntimeResources", lambda launch, scratch: SimpleNamespace(prepare=lambda: None)
    )

    async def verify_base_policy():
        plane.append("verify_base_policy")

    async def verify_overlay_address(*, iface, overlay_ip):
        plane.append(("verify_overlay_address", iface, overlay_ip))

    async def fence_placement(_path, _iface, config_id, *, preflight, **_kwargs):
        preflight()  # wg_peers.fence_placement runs it under the peer-map lock, before the stamp
        plane.append(("fence_placement", config_id))

    async def apply_workload_rules(job_ports, **_kwargs):
        plane.append(("apply_workload_rules", tuple(job_ports)))

    monkeypatch.setattr(module.ingress_policy, "verify_base_policy", verify_base_policy)
    monkeypatch.setattr(module.ingress_policy, "verify_overlay_address", verify_overlay_address)
    monkeypatch.setattr(module.ingress_policy, "apply_workload_rules", apply_workload_rules)
    monkeypatch.setattr(module.wg_peers, "fence_placement", fence_placement)
    calls = []

    async def run(cmd, *_args, **_kwargs):
        calls.append(list(cmd))
        # Stop at the post-create inspection: the writable layer, the logs and the start are
        # outside this vector's subject.
        return (1, "", "") if cmd[1:2] == ["inspect"] else (0, "", "")

    monkeypatch.setattr(module, "_run", run)
    command = []

    async def deploy_fenced(data, job_ports, launch_seen):
        # Seeded by the preflight, inside the fence, before the container is built.
        store = Path(runner._owner_store_path("a"))
        assert store.read_text() == key + "\n"
        assert stat.S_IMODE(store.stat().st_mode) == 0o644
        assert (store.parent / ".provisioned").is_file()
        with pytest.raises(RuntimeError, match="Created container cannot be inspected"):
            await runner._run_workload_container(
                data,
                launch=launch_seen,
                config_id="a",
                container="chute-a",
                cmd=command,
                api_url="https://validator.example",
                external_host="",
                adv_primary=8000,
                adv_logging=8001,
                adv_attestation=None,
                digest_ref="image@sha256:" + "a" * 64,
                workload_cert_pem=b"fixture-cert",
                issuer_cert_pem=b"fixture-issuer",
                key_env_file=tmp_path / "key.env",
                job_ports=job_ports,
            )
        return {"status": "deployed"}

    runner._deploy_fenced = deploy_fenced
    async with asyncio.Lock():
        body = {
            "config_id": "a",
            "job_ports": [{"port": 8888, "proto": "http"}],
            "token": "signed-token",
            "ref_str": "chute:job",
            "validator": "validator",
        }
        assert await runner._deploy_one(body) == {"status": "deployed"}
    assert plane == [
        "verify_base_policy",
        ("verify_overlay_address", "wg0", "10.66.0.1"),
        "refuse_provisioned_boot",
        ("fence_placement", "a"),
        ("apply_workload_rules", ((8888, "http"),)),
    ]
    # The container create (the argv below), then the inspection this vector stops at.
    assert calls == [command, ["podman", "inspect", "chute-a"]]
    assert "CHUTES_SSH_AUTHORIZED_KEYS_MANAGED=1" in command
    assert f"{runner._owner_store_path('a')}:/run/chutes-jobssh/authorized_keys:ro" in command
    assert [value for i, value in enumerate(command) if i and command[i - 1] == "-p"] == [
        "10.66.0.1:8888:8888/tcp"
    ]
    assert not any("127.0.0.1" in value for value in command)
