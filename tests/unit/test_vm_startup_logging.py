"""Host-visible startup diagnostics never forward private guest content."""

import os
import stat
from types import SimpleNamespace

import pytest
from chutes_vm_guest import boot, service


def serial_sink(monkeypatch, mode=stat.S_IFCHR):
    writes, opens, closes = [], [], []

    def open_device(path, flags):
        opens.append((path, flags))
        return 1001

    monkeypatch.setattr(boot.os, "open", open_device)
    monkeypatch.setattr(boot.os, "fstat", lambda _: SimpleNamespace(st_mode=mode))
    monkeypatch.setattr(boot.os, "write", lambda fd, payload: writes.append(payload))
    monkeypatch.setattr(boot.os, "close", closes.append)
    return writes, opens, closes


def test_fixed_stage_uses_nonblocking_serial_without_log_payload(monkeypatch):
    writes, opens, closes = serial_sink(monkeypatch)
    boot.startup_status("gpu.evidence")
    assert writes == [b"Chutes VM startup: gpu.evidence\n"]
    assert opens[0][0] == "/dev/ttyS0"
    assert opens[0][1] & os.O_NONBLOCK
    assert opens[0][1] & os.O_NOFOLLOW
    assert closes == [1001]


@pytest.mark.parametrize("value", ["private-owner-key", "boot.ready\nsecret", {}, None])
def test_unknown_or_injected_stage_never_reaches_serial(monkeypatch, value):
    writes, opens, _ = serial_sink(monkeypatch)
    boot.startup_status(value)
    assert writes == opens == []


def test_regular_file_cannot_receive_startup_output(monkeypatch):
    writes, _, closes = serial_sink(monkeypatch, stat.S_IFREG)
    boot.startup_status("boot.start")
    assert writes == []
    assert closes == [1001]


@pytest.mark.parametrize("operation", ["open", "write", "close"])
def test_unavailable_serial_does_not_change_admission(monkeypatch, operation):
    serial_sink(monkeypatch)

    def unavailable(*_):
        raise OSError("serial unavailable")

    monkeypatch.setattr(boot.os, operation, unavailable)
    boot.startup_status("boot.start")


def test_boot_failure_reports_no_exception_or_claim_text(monkeypatch, capsys):
    stages = []
    monkeypatch.setattr(service, "startup_status", stages.append)
    monkeypatch.setattr("sys.argv", ["chutes-vm-guest", "boot-gate"])

    def fail():
        raise ValueError("owner passphrase and signed transport credential")

    monkeypatch.setattr(service, "run_boot_gate", fail)
    with pytest.raises(SystemExit) as error:
        service.main()
    assert error.value.code == 79
    assert stages == ["startup.failed"]
    assert "passphrase" not in repr(capsys.readouterr())
