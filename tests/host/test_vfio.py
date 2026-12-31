"""Tests for VFIO PCI cleanup and binding helpers."""

import io
from unittest.mock import patch

import pytest
from chutes.guest.vfio import (
    _get_bound_driver,
    bind_explicit_devices_to_vfio,
    gpus_at_start,
    has_stale_vfio_devices,
    in_flight_pci_tasks,
    note_gpus_at_start,
    pci_operations_wedged,
    unbind_stale_vfio_devices,
    wait_pci_operations_idle,
)

# --- _get_bound_driver ---


@patch("os.path.realpath", return_value="/sys/bus/pci/drivers/vfio-pci")
@patch("os.path.islink", return_value=True)
def test_get_bound_driver_returns_driver_name(mock_islink, mock_realpath):
    assert _get_bound_driver("0000:b8:00.0") == "vfio-pci"
    mock_islink.assert_called_once_with("/sys/bus/pci/devices/0000:b8:00.0/driver")


@patch("os.path.islink", return_value=False)
def test_get_bound_driver_returns_none_when_unbound(mock_islink):
    assert _get_bound_driver("0000:b8:00.0") is None


# --- has_stale_vfio_devices ---


@patch("chutes.guest.vfio._get_bound_driver")
def test_has_stale_vfio_devices_true(mock_driver):
    mock_driver.side_effect = [None, "vfio-pci", None]
    assert has_stale_vfio_devices(["0000:a:00.0", "0000:b:00.0", "0000:c:00.0"])


@patch("chutes.guest.vfio._get_bound_driver", return_value=None)
def test_has_stale_vfio_devices_false(mock_driver):
    assert not has_stale_vfio_devices(["0000:a:00.0", "0000:b:00.0"])


# --- unbind_stale_vfio_devices ---


@patch("chutes.guest.vfio._sysfs_write")
@patch("chutes.guest.vfio._get_bound_driver", return_value="nvidia")
def test_unbind_noop_when_not_vfio(mock_driver, mock_write):
    """Devices not on vfio-pci are left bound."""
    unbind_stale_vfio_devices(["0000:b8:00.0"])
    mock_write.assert_not_called()


@patch("chutes.guest.vfio._sysfs_write", return_value=True)
@patch("chutes.guest.vfio._get_bound_driver", return_value="vfio-pci")
def test_unbind_writes_unbind_and_clears_override(mock_driver, mock_write):
    """Devices on vfio-pci are unbound and their driver_override is cleared."""
    unbind_stale_vfio_devices(["0000:b8:00.0"])

    calls = [(c[0][0], c[0][1]) for c in mock_write.call_args_list]
    assert ("/sys/bus/pci/drivers/vfio-pci/unbind", "0000:b8:00.0") in calls
    assert ("/sys/bus/pci/devices/0000:b8:00.0/driver_override", "") in calls


@patch("chutes.guest.vfio._sysfs_write", return_value=True)
@patch("chutes.guest.vfio._get_bound_driver")
def test_unbind_handles_multiple_devices(mock_driver, mock_write):
    """Every vfio-pci device is unbound; other devices are skipped."""
    mock_driver.side_effect = ["vfio-pci", "vfio-pci", None]

    devices = ["0000:b8:00.0", "0000:b9:00.0", "0000:ba:00.0"]
    unbind_stale_vfio_devices(devices)

    written = [(c[0][0], c[0][1]) for c in mock_write.call_args_list]
    assert ("/sys/bus/pci/drivers/vfio-pci/unbind", "0000:b8:00.0") in written
    assert ("/sys/bus/pci/drivers/vfio-pci/unbind", "0000:b9:00.0") in written
    assert ("/sys/bus/pci/devices/0000:b8:00.0/driver_override", "") in written
    assert ("/sys/bus/pci/devices/0000:b9:00.0/driver_override", "") in written
    assert all("0000:ba:00.0" not in str(c) for c in written)


@patch("chutes.guest.vfio._sysfs_write", return_value=False)
@patch("chutes.guest.vfio._get_bound_driver", return_value="vfio-pci")
def test_unbind_warns_on_timeout(mock_driver, mock_write, capsys):
    """A timed-out unbind warns, does not raise and keeps the override."""
    failed = unbind_stale_vfio_devices(["0000:b8:00.0"])

    captured = capsys.readouterr()
    assert "timed out" in captured.out
    assert mock_write.call_count == 1
    assert failed == 1


# --- bind_explicit_devices_to_vfio: each device is verified bound ---


@patch("chutes.guest.vfio.load_vfio_modules")
@patch("chutes.guest.vfio.bind_device_to_vfio")
@patch("chutes.guest.vfio._is_vfio_bound", return_value=True)
def test_bind_prints_success_when_all_bound(mock_bound, mock_bind, mock_load, capsys):
    bind_explicit_devices_to_vfio(["0000:dc:00.0", "0000:dd:00.0"])
    out = capsys.readouterr().out
    assert "0000:dc:00.0 → vfio-pci" in out
    assert "0000:dd:00.0 → vfio-pci" in out


@patch("chutes.guest.vfio.load_vfio_modules")
@patch("chutes.guest.vfio.bind_device_to_vfio")
@patch("chutes.guest.vfio.time.sleep")
@patch("chutes.guest.vfio._is_vfio_bound")
def test_bind_succeeds_after_retry(
    mock_bound, mock_sleep, mock_bind, mock_load, capsys
):
    # Not bound on the first check (still settling after reset), bound on retry.
    mock_bound.side_effect = [False, True, True]
    bind_explicit_devices_to_vfio(["0000:dc:00.0"])
    assert "0000:dc:00.0 → vfio-pci" in capsys.readouterr().out


@patch("chutes.guest.vfio.load_vfio_modules")
@patch("chutes.guest.vfio.bind_device_to_vfio")
@patch("chutes.guest.vfio._is_vfio_bound", return_value=False)
@patch("chutes.guest.vfio._get_bound_driver", return_value="nvidia")
@patch("chutes.guest.vfio.time.sleep")
@patch("chutes.guest.vfio.time.time", side_effect=[0, 0, 100])
def test_bind_raises_when_device_never_binds(
    mock_time, mock_sleep, mock_driver, mock_bound, mock_bind, mock_load
):
    # A device that never lands on vfio-pci aborts with its driver named, before QEMU fails to
    # open its vfio-dev.
    with pytest.raises(
        RuntimeError, match=r"Failed to bind.*0000:dc:00.0.*driver=nvidia"
    ):
        bind_explicit_devices_to_vfio(["0000:dc:00.0"])


# --- pci_operations_wedged ---


@patch(
    "subprocess.run",
    return_value=type(
        "R",
        (),
        {
            "returncode": 0,
            "stdout": "D     bash -c echo 0000:12:00.0 > /sys/bus/pci/drivers/vfio-pci/unbind\n",
        },
    )(),
)
def test_pci_operations_wedged_detects_vfio_unbind(mock_run):
    assert pci_operations_wedged()


@patch(
    "subprocess.run",
    return_value=type(
        "R",
        (),
        {
            "returncode": 0,
            "stdout": "D     /usr/local/bin/nvidia-gpu-tools --set-cc-mode=on\n",
        },
    )(),
)
def test_pci_operations_wedged_detects_gpu_tools(mock_run):
    assert pci_operations_wedged()


@patch(
    "subprocess.run",
    return_value=type(
        "R",
        (),
        {"returncode": 0, "stdout": "S     sleep 1\n"},
    )(),
)
def test_pci_operations_wedged_false_when_no_d_state_pci_tasks(mock_run):
    assert not pci_operations_wedged()


def _ps(stdout):
    return patch(
        "subprocess.run",
        return_value=type("R", (), {"returncode": 0, "stdout": stdout})(),
    )


def test_an_unbind_waiting_for_the_devices_last_user_counts_in_any_state():
    """vfio_pci_remove waits for an exiting TD in an interruptible sleep (S) with the device
    lock held, after the driver link is gone; an SBR started then blocks behind it."""

    waiting = (
        "STAT COMMAND\n"
        "S    sudo bash -c echo 0000:19:00.0 > /sys/bus/pci/drivers/vfio-pci/unbind\n"
        "S    /usr/bin/bash -c echo 0000:19:00.0 > /sys/bus/pci/drivers/vfio-pci/unbind\n"
    )
    with _ps(waiting):
        assert pci_operations_wedged()
        assert len(in_flight_pci_tasks()) == 2


def test_an_unbind_waiting_for_another_device_blocks_only_that_device():
    """One GPU's hanging unbind must not stop the reset or the launch of the next GPU."""

    waiting = "S    bash -c echo 0000:19:00.0 > /sys/bus/pci/drivers/vfio-pci/unbind\n"
    with _ps(waiting):
        assert pci_operations_wedged(["0000:19:00.0", "0000:1a:00.0"])
        assert not pci_operations_wedged(["0000:5a:00.0"])
        assert wait_pci_operations_idle(timeout_secs=1, devices=["0000:5a:00.0"])
        assert pci_operations_wedged()
    # In uninterruptible sleep the whole PCI subsystem may hang.
    for stuck in (
        waiting.replace("S ", "D "),
        "D    nvidia-gpu-tools --gpu-bdf=0000:19:00.0\n",
    ):
        with _ps(stuck):
            assert pci_operations_wedged(["0000:5a:00.0"])


@pytest.mark.parametrize("device_id", ["0x2bb5", "0x2335", None])
@pytest.mark.parametrize(
    "stuck",
    [
        "D    bash -c echo 0000:19:00.0 > /sys/bus/pci/drivers/vfio-pci/unbind\n",
        "D    python3 /usr/bin/nvidia-gpu-tools --set-cc-mode=on --gpu-bdf=0000:19:00.0\n",
    ],
)
def test_what_is_stuck_on_an_rtx_pro_6000_holds_up_only_that_gpu(stuck, device_id):
    """It has no NVSwitch and serves a guest alone. An H200 or an unknown GPU holds up the host."""

    def read(path, *_args, **_keywords):
        assert path == "/sys/bus/pci/devices/0000:19:00.0/device"
        if device_id is None:
            raise FileNotFoundError(path)
        return io.StringIO(f"{device_id}\n")

    with _ps(stuck), patch("builtins.open", read):
        assert pci_operations_wedged(["0000:19:00.0"])
        assert pci_operations_wedged(["0000:19:00.0", "0000:5a:00.0"])
        assert pci_operations_wedged()
        assert pci_operations_wedged(["0000:5a:00.0"]) is (device_id != "0x2bb5")


@pytest.mark.parametrize("noted", [[], ["0000:19:00.0", "0000:5a:00.0"]])
def test_a_tool_that_hangs_on_a_gpu_that_is_gone_holds_up_only_that_gpu(noted):
    """Only a host whose GPUs are tied to no other has the note of its boot's first inventory."""

    stuck = "D    python3 /usr/bin/nvidia-gpu-tools --reset-with-flr --gpu-bdf=0000:19:00.0\n"
    with (
        _ps(stuck),
        patch("builtins.open", side_effect=FileNotFoundError),
        patch("chutes.guest.vfio.gpus_at_start", return_value=noted),
    ):
        assert pci_operations_wedged(["0000:19:00.0"])
        assert pci_operations_wedged()
        assert pci_operations_wedged(["0000:5a:00.0"]) is (not noted)


def test_the_note_of_the_first_inventory_is_kept_and_a_broken_one_says_nothing(
    tmp_path, capsys
):
    note = tmp_path / "gpus-at-start.json"
    assert gpus_at_start(note) == []
    note_gpus_at_start(["b", "a"], note)
    note_gpus_at_start(["a"], note)
    assert gpus_at_start(note) == ["a", "b"]
    for text in ("{", "{}", "[1]"):
        note.write_text(text)
        assert gpus_at_start(note) == []
    (tmp_path / "file").write_text("")
    note_gpus_at_start(["a"], tmp_path / "file" / "note.json")
    assert "can't note the GPUs" in capsys.readouterr().out


def test_an_exited_unbind_writer_a_running_gpu_tool_and_a_viewer_do_not_count():
    idle = (
        "STAT COMMAND\n"
        "Z    bash -c echo 0000:19:00.0 > /sys/bus/pci/drivers/vfio-pci/unbind\n"
        "S    /usr/local/bin/nvidia-gpu-tools --query-ppcie-mode --gpu-bdf=0000:19:00.0\n"
        "Ss   /usr/lib/systemd/systemd-journald\n"
        "S+   grep vfio-pci/unbind\n"
        "S    watch ps -eo stat,args | grep vfio-pci/unbind\n"
    )
    with _ps(idle):
        assert not pci_operations_wedged()


@patch("chutes.guest.vfio.pci_operations_wedged", side_effect=[True, True, False])
@patch("chutes.guest.vfio.time.sleep")
def test_wait_pci_operations_idle_returns_when_tasks_clear(mock_sleep, mock_wedged):
    assert wait_pci_operations_idle(timeout_secs=10)


@patch("chutes.guest.vfio.pci_operations_wedged", return_value=True)
@patch("chutes.guest.vfio.time.sleep")
@patch("chutes.guest.vfio.time.time", side_effect=[0, 0, 100])
def test_wait_pci_operations_idle_times_out(mock_time, mock_sleep, mock_wedged):
    assert not wait_pci_operations_idle(timeout_secs=10)
