"""Actual pidfd identity fencing with disposable local processes, no mount operations."""

import os
import subprocess
import sys
import pytest
from chutes_agent import mounts


def test_abandoned_helper_identity_cannot_signal_reused_or_changed_process(monkeypatch):
    monkeypatch.setattr(mounts, "HELPER", sys.executable)
    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        identity = mounts._process_identity(process.pid)
        assert identity["pid"] == process.pid
        with pytest.raises(RuntimeError, match="reused or changed"):
            mounts._retire_process(
                {**identity, "start_ticks": identity["start_ticks"] + 1}
            )
        assert process.poll() is None
        mounts._retire_process(identity)
        assert process.wait(timeout=2) < 0
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=2)


def test_non_helper_executable_never_receives_cleanup_signal(monkeypatch):
    monkeypatch.setattr(mounts, "HELPER", "/not/the/measured/helper")
    with pytest.raises(RuntimeError, match="executable differs"):
        mounts._process_identity(os.getpid())
