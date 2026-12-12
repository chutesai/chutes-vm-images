"""The agent mounts its private run-state tmpfs before any run-state access.

``/run/chutes-agent`` already holds agent state when later code runs, so the tmpfs must be mounted
as the first statement of ``_run()``: a later mount would shadow that state.
"""

import asyncio
import inspect
import os
from pathlib import Path

import pytest
from chutes_agent import runner as runner_mod
from chutes_agent import service as service_mod
from chutes_agent.config import AgentConfig


class _Stop(RuntimeError):
    pass


def test_agent_mounts_the_tmpfs_before_any_run_state_access(monkeypatch, tmp_path):
    events = []
    state_root = tmp_path / "run-chutes-agent"

    def ensure(path, size_bytes, *, mode, gid):
        events.append(("mount", Path(path), size_bytes, mode, gid))
        Path(path).mkdir(parents=True, exist_ok=True)
        return True

    monkeypatch.setattr("chutes_guest_common.private_tmpfs.ensure_private_tmpfs", ensure)
    monkeypatch.setattr(service_mod, "AGENT_STATE_ROOT", state_root)
    chowned = []
    monkeypatch.setattr(
        os, "chown", lambda path, uid, gid: chowned.append((Path(path), uid, gid))
    )

    def first_access(*_args, **_kwargs):
        events.append(("config",))
        raise _Stop()

    # AgentConfig() is the first run-state consumer; everything after it (resolve_server_id,
    # the registration-state read) follows it in _run().
    monkeypatch.setattr(service_mod, "AgentConfig", first_access)
    with pytest.raises(_Stop):
        asyncio.run(service_mod._run())

    assert events[0][0] == "mount" and events[1] == ("config",)
    _kind, path, size, mode, _gid = events[0]
    assert path == state_root and size == 64 * 2**20 and mode == 0o750
    for name in ("secrets", "native-runtime"):
        directory = state_root / name
        assert directory.is_dir()
        assert (directory.stat().st_mode & 0o777) == 0o700
        assert (directory, 0, 0) in chowned


def test_mount_is_the_first_statement_of_run_and_precedes_every_run_state_read():
    source = inspect.getsource(service_mod._run)
    body = source.split(":", 1)[1].strip().splitlines()
    assert body[0].strip() == "await asyncio.to_thread(_mount_agent_state_tmpfs)"
    mount = source.index("_mount_agent_state_tmpfs")
    for later in (
        "resolve_server_id(config)",
        'Path("/run/chutes-agent/model-a-registration.json")',
        "ChuteRunner(",
    ):
        assert mount < source.index(later), later


def test_run_state_resolves_under_the_mounted_tmpfs():
    root = Path("/run/chutes-agent")
    assert service_mod.AGENT_STATE_ROOT == root
    assert (
        Path(AgentConfig.model_fields["workload_delegation_dir"].default).parent == root
    )
    runner_source = inspect.getsource(runner_mod)
    assert 'LifecycleJournal("/run/chutes-agent/lifecycle.json"' in runner_source
    registration = inspect.getsource(service_mod._run)
    assert 'Path("/run/chutes-agent/model-a-registration.json")' in registration
    helper = inspect.getsource(service_mod._mount_agent_state_tmpfs)
    assert 'grp.getgrnam("tdx-attest")' in helper and "mode=0o750" in helper
