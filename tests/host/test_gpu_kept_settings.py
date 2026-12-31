"""The settings GPUs and NVSwitches keep across resets, against the host's baseline: the first inventory.

A SYNTHETIC H200 board (``test_gpu_ppcie_inventory.Board``) that also answers NVIDIA's knob query and
the driver's ECC and firmware view.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from types import SimpleNamespace

import pytest
from chutes.guest import vfio
from chutes.guest.gpu import allocation, kept_settings
from test_gpu_ppcie_inventory import GPU_BDFS, SWITCH_BDFS, Board

DEFAULTS = {
    1: "1",
    5: "1",
    6: "0",
    8: "0",
    10: "0",
    11: "invalid",
    35: "0",
    36: "0",
    45: "0",
}
NAMES = {
    5: "CCD_ALLOW_INB",
    6: "CCD",
    8: "CCM",
    10: "BAR0_DECOUPLER",
    36: "FORCE_RESET_COUPLING",
    45: "PPCIE",
}


def _without_sudo(command, expected):
    """The command itself. ``expected``: whether ``sudo`` has to be in front of it, None where either is
    right."""

    behind_sudo = command[0] == "sudo"
    assert expected in (None, behind_sudo), command
    return list(command[1:] if behind_sudo else command)


class SettingsBoard(Board):
    behind_sudo = None

    def __init__(self, tmp_path, **keywords):
        super().__init__(tmp_path, **keywords)
        self.knobs = {bdf: dict(DEFAULTS) for bdf in [*self.gpus, *self.switches]}
        self.ecc = {bdf: ["Enabled", "Enabled"] for bdf in self.gpus}
        self.vbios = {bdf: "96.00.DA.00.11" for bdf in self.gpus}

    def run(self, command, **keywords):
        return self(_without_sudo(command, self.behind_sudo), **keywords)

    def __call__(self, command, **keywords):
        command = list(command)
        if command[:2] == ["nvidia-gpu-tools", "--query-prc-knobs"]:
            self.calls.append(command)
            bdf = command[-1].split("=", 1)[1]
            if bdf in self.failing:
                return SimpleNamespace(returncode=1, stdout="", stderr="tool failed\n")
            lines = [f"2026-12-24,10:00:00.000 INFO     GPU {bdf} PRC knobs:"] + [
                f"2026-12-24,10:00:00.001 INFO       PRC_KNOB_ID_{NAMES.get(number, number)} "
                f"{number} ({number:#x}) = {value}"
                for number, value in self.knobs[bdf].items()
            ]
            return SimpleNamespace(
                returncode=0,
                stdout="NVIDIA GPU Tools version x\n",
                stderr="\n".join(lines) + "\n",
            )
        if command[0] == "nvidia-smi" and "ecc.mode.current" in command[1]:
            self.calls.append(command)
            rows = "".join(
                f"{bdf.upper()}, {', '.join(self.ecc[bdf])}, {self.vbios[bdf]}, G520.0280.00.05\n"
                for bdf in self.gpus
            )
            return SimpleNamespace(returncode=0, stdout=rows, stderr="")
        return super().__call__(command, **keywords)


def _inventory(board, path, **keywords):
    note = (path or board.sysfs).with_name("gpus-at-start.json")
    board.behind_sudo = keywords.get("left_out") is not None
    try:
        return allocation.prepare_nvidia_inventory_runtime(
            **{
                "sysfs_root": board.sysfs,
                "runner": board.run,
                "kept_settings_path": path,
                "gpus_at_start_path": note,
                **keywords,
            }
        )
    finally:
        board.behind_sudo = None


@pytest.mark.parametrize("tenancy", [None, "spt"])
def test_the_first_inventory_records_the_baseline_and_an_equal_host_passes(
    tmp_path, tenancy
):
    board = SettingsBoard(tmp_path)
    path = tmp_path / "state" / "gpu-kept-settings.json"
    _inventory(board, path, fabric_tenancy=tenancy)
    recorded = json.loads(path.read_text())
    assert recorded["schema"] == kept_settings.SCHEMA
    assert set(recorded["devices"]) == {*GPU_BDFS, *SWITCH_BDFS}
    # What our own starts write is no part of it.
    assert set(recorded["devices"][SWITCH_BDFS[0]]) == {"1", "5", "11", "35", "36"}
    assert recorded["devices"][GPU_BDFS[0]]["ecc.mode.pending"] == "Enabled"
    assert path.stat().st_mode & 0o777 == 0o600
    before = path.read_bytes()
    for bdf in board.knobs:
        board.knobs[bdf].update({6: "1", 8: "1", 10: "2", 45: "1"})
    _inventory(board, path, fabric_tenancy=tenancy)
    assert path.read_bytes() == before


def test_the_settings_are_read_before_any_mode_switch(tmp_path):
    board = SettingsBoard(tmp_path, switch_ppcie_on=SWITCH_BDFS)
    _inventory(board, tmp_path / "baseline.json", fabric_tenancy="spt")
    queries = [
        index for index, call in enumerate(board.calls) if "--query-prc-knobs" in call
    ]
    switches = [
        index
        for index, call in enumerate(board.calls)
        if "--set-ppcie-mode=off" in call
    ]
    assert len(queries) == 12 and max(queries) < min(switches)
    assert not any("--query-ecc-state" in call for call in board.calls)


@pytest.mark.parametrize(
    ("change", "bdf", "setting", "expected"),
    [
        (
            lambda b: b.knobs[GPU_BDFS[3]].update({36: "1"}),
            GPU_BDFS[3],
            "36",
            ["0", "1"],
        ),
        (
            lambda b: b.knobs[SWITCH_BDFS[1]].update({5: "0"}),
            SWITCH_BDFS[1],
            "5",
            ["1", "0"],
        ),
        (lambda b: b.knobs[GPU_BDFS[0]].pop(35), GPU_BDFS[0], "35", ["0", None]),
        (
            lambda b: b.ecc[GPU_BDFS[7]].__setitem__(1, "Disabled"),
            GPU_BDFS[7],
            "ecc.mode.pending",
            ["Enabled", "Disabled"],
        ),
        (
            lambda b: b.vbios.update({GPU_BDFS[2]: "96.00.A5.00.01"}),
            GPU_BDFS[2],
            "vbios_version",
            ["96.00.DA.00.11", "96.00.A5.00.01"],
        ),
    ],
    ids=["gpu-knob", "switch-knob", "missing-knob", "ecc", "older-firmware"],
)
def test_any_kept_difference_fails_the_inventory(
    tmp_path, change, bdf, setting, expected
):
    board = SettingsBoard(tmp_path)
    path = tmp_path / "baseline.json"
    _inventory(board, path)
    before = path.read_bytes()
    change(board)
    with pytest.raises(allocation.GpuAllocationFailure) as error:
        _inventory(board, path)
    assert error.value.code == "gpu_kept_settings_changed"
    assert error.value.evidence == {"changed": {bdf: {setting: expected}}}
    assert path.read_bytes() == before  # the next boot finds it again


def test_an_unreadable_device_or_baseline_fails_closed(tmp_path):
    board = SettingsBoard(tmp_path)
    path = tmp_path / "baseline.json"
    board.failing = {GPU_BDFS[1]}
    with pytest.raises(allocation.GpuAllocationFailure) as error:
        _inventory(board, path)
    assert error.value.code == "gpu_kept_settings_unreadable" and not path.exists()
    board.failing = set()
    path.write_text("{}")
    with pytest.raises(allocation.GpuAllocationFailure) as error:
        _inventory(board, path)
    assert error.value.code == "gpu_kept_settings_unreadable"


def test_other_gpus_and_callers_without_a_baseline_are_not_asked(tmp_path):
    board = SettingsBoard(tmp_path)
    _inventory(board, None)
    assert not any("--query-prc-knobs" in call for call in board.calls)
    (tmp_path / "rtx").mkdir()
    rtx = SettingsBoard(tmp_path / "rtx", device_id="2bb5", switches=())
    path = tmp_path / "rtx.json"
    _inventory(rtx, path)
    assert not path.exists()
    assert not any("--query-prc-knobs" in call for call in rtx.calls)


class IdleGpu:
    """One idle GPU's ECC mode behind NVIDIA's tool; a write takes effect at the next reset."""

    def __init__(self, *, ecc, writable=True, readable=True):
        self.ecc, self.pending = ecc, ecc
        self.writable, self.readable, self.calls = writable, readable, []
        self.behind_sudo = set()

    def __call__(self, command, **_keywords):
        self.behind_sudo.add(command[0] == "sudo")
        command = _without_sudo(command, None)
        assert command[0] == "nvidia-gpu-tools"
        assert command[-1] == f"--gpu-bdf={GPU_BDFS[0]}"
        options = command[1:-1]
        self.calls.append(options)
        if "--force-ecc-on-after-reset" in options and self.writable:
            self.pending = True
        if any("reset" in o and not o.startswith("--force") for o in options):
            self.ecc = self.pending
        state = f"ECC is {'enabled' if self.ecc else 'disabled'}\n"
        known = "--query-ecc-state" in options and self.readable
        return SimpleNamespace(returncode=0, stdout="", stderr=state if known else "")


@pytest.fixture
def ecc_baseline(tmp_path):
    path = tmp_path / "gpu-kept-settings.json"
    _inventory(SettingsBoard(tmp_path), path)
    return path


OFF = ["--set-cc-mode=off", "--reset-after-cc-mode-switch"]
READ = ["--query-ecc-state"]


def test_ecc_that_is_on_is_read_and_never_written(ecc_baseline):
    gpu = IdleGpu(ecc=True)
    assert not kept_settings.restore_ecc(GPU_BDFS[0], ecc_baseline, runner=gpu)
    assert gpu.calls == [OFF, READ]


def test_ecc_that_a_guest_left_off_is_on_again_after_one_reset(ecc_baseline):
    gpu = IdleGpu(ecc=False)
    assert kept_settings.restore_ecc(GPU_BDFS[0], ecc_baseline, runner=gpu)
    assert gpu.calls == [
        OFF,
        READ,
        ["--force-ecc-on-after-reset"],
        ["--reset-with-flr"],
        READ,
    ]


@pytest.mark.parametrize(
    "gpu, code",
    [
        ({"ecc": False, "writable": False}, "gpu_kept_settings_changed"),
        ({"ecc": True, "readable": False}, "gpu_kept_settings_unreadable"),
    ],
)
def test_ecc_that_stays_off_or_cannot_be_read_fails_the_reset(ecc_baseline, gpu, code):
    with pytest.raises(allocation.GpuAllocationFailure) as failed:
        kept_settings.restore_ecc(GPU_BDFS[0], ecc_baseline, runner=IdleGpu(**gpu))
    assert failed.value.code == code


def test_only_the_baselines_value_is_ever_written(tmp_path, ecc_baseline):
    document = json.loads(ecc_baseline.read_text())
    document["devices"][GPU_BDFS[0]]["ecc.mode.current"] = "Disabled"
    ecc_baseline.write_text(json.dumps(document))
    for path in (ecc_baseline, tmp_path / "absent.json"):
        gpu = IdleGpu(ecc=False)
        with pytest.raises(allocation.GpuAllocationFailure):
            kept_settings.restore_ecc(GPU_BDFS[0], path, runner=gpu)
        assert gpu.calls == []


def test_a_reset_restores_ecc_only_when_the_caller_asks(ecc_baseline):
    device = {"bdf": GPU_BDFS[0], "pci_device_id": "2335"}
    recorded = json.loads(ecc_baseline.read_text())["devices"][GPU_BDFS[0]]

    class Gpu(IdleGpu):
        def __call__(self, command, **keywords):
            if command[1] == "--query-prc-knobs":
                lines = [
                    f"PRC_KNOB_ID_X {n} ({int(n):#x}) = {v}"
                    for n, v in recorded.items()
                    if n.isdigit()
                ]
                return SimpleNamespace(returncode=0, stdout="\n".join(lines), stderr="")
            return super().__call__(command, **keywords)

    for asked in (False, True):
        gpu = Gpu(ecc=False)
        assert (
            allocation._kept_settings_failure(
                [device], ecc_baseline, runner=gpu, restore_ecc=asked
            )
            is None
        )
        assert gpu.ecc is asked
        assert bool(gpu.calls) is asked


class RtxBoard(SettingsBoard):
    """Eight RTX PRO 6000: ``ecc`` is what the driver shows, ``tool`` what NVIDIA's tool reads."""

    def __init__(self, tmp_path):
        super().__init__(tmp_path, device_id="2bb5", switches=())
        self.tool = {bdf: "enabled" for bdf in self.gpus}

    def __call__(self, command, **keywords):
        if list(command)[1] == "--query-ecc-state":
            self.calls.append(list(command))
            state = self.tool[command[-1].split("=", 1)[1]]
            return SimpleNamespace(returncode=0, stdout="", stderr=f"ECC is {state}\n")
        return super().__call__(command, **keywords)


@pytest.fixture
def rtx(tmp_path, monkeypatch):
    monkeypatch.setattr(vfio, "_sysfs_write", lambda *_a, **_k: True)
    (tmp_path / "rtx").mkdir()
    return RtxBoard(tmp_path / "rtx"), tmp_path / "rtx.json"


def test_an_rtx_pro_6000_host_that_restores_ecc_records_nothing_but_ecc(rtx):
    board, path = rtx
    _inventory(board, path, restore_ecc=True)
    assert json.loads(path.read_text())["devices"] == {
        bdf: {"ecc.mode.current": "Enabled", "ecc.mode.pending": "Enabled"}
        for bdf in GPU_BDFS
    }
    names = [
        call[1] if call[0] == "nvidia-gpu-tools" else call[0] for call in board.calls
    ]
    # Read with the confidential mode off, before the driver holds the GPUs; no knobs, no write.
    assert names.count("--query-ecc-state") == 8
    assert max(i for i, name in enumerate(names) if name == "--query-cc-mode") < min(
        i for i, name in enumerate(names) if name == "--query-ecc-state"
    )
    assert max(
        i for i, name in enumerate(names) if name == "--query-ecc-state"
    ) < names.index("modprobe")
    assert not {"--query-prc-knobs", "--force-ecc-on-after-reset"} & set(names)
    # A new firmware is no difference here, ECC off is one.
    board.vbios = dict.fromkeys(GPU_BDFS, "98.02.99.00.01")
    _inventory(board, path, restore_ecc=True)
    board.tool[GPU_BDFS[2]], board.ecc[GPU_BDFS[2]] = "disabled", [
        "Disabled",
        "Disabled",
    ]
    with pytest.raises(allocation.GpuAllocationFailure) as error:
        _inventory(board, path, restore_ecc=True)
    assert error.value.code == "gpu_ecc_off"
    assert error.value.evidence["bdf"] == GPU_BDFS[2]


@pytest.mark.parametrize(
    ("driver", "tool", "code"),
    [
        ("Enabled", "disabled", None),
        ("Enabled", "unknown", None),
        ("Disabled", "enabled", "gpu_ecc_off"),
        ("[N/A]", "disabled", "gpu_ecc_unreadable"),
    ],
)
def test_the_driver_decides_and_a_tool_that_reads_otherwise_never_gets_to_restore(
    rtx, driver, tool, code
):
    board, path = rtx
    board.tool[GPU_BDFS[5]], board.ecc[GPU_BDFS[5]] = tool, [driver, driver]
    left_out = {}
    _inventory(board, path, restore_ecc=True, left_out=left_out)
    assert {bdf: reason.split(":")[0] for bdf, reason in left_out.items()} == (
        {GPU_BDFS[5]: code} if code else {}
    )
    others = {bdf for bdf in GPU_BDFS if bdf != GPU_BDFS[5]}
    assert set(json.loads(path.read_text())["devices"]) == others
    # So the reset after a lease leaves this GPU alone, and the others' ECC is put back.
    for bdf, touched in ((GPU_BDFS[5], False), (GPU_BDFS[0], True)):
        gpu = IdleGpu(ecc=False)
        device = {"bdf": bdf, "pci_device_id": "2bb5"}
        assert (
            allocation._kept_settings_failure(
                [device], path, runner=gpu, restore_ecc=True
            )
            is None
        )
        assert bool(gpu.calls) is gpu.ecc is touched


def test_without_the_restore_an_rtx_pro_6000_host_runs_the_same_commands(rtx, tmp_path):
    board, path = rtx
    _inventory(board, path)
    assert not path.exists()
    (tmp_path / "plain").mkdir()
    plain = RtxBoard(tmp_path / "plain")
    allocation.prepare_nvidia_inventory_runtime(sysfs_root=plain.sysfs, runner=plain)
    assert board.calls == plain.calls
    assert not any("ecc" in part for call in plain.calls for part in call)


def test_a_reset_restores_the_ecc_of_an_rtx_pro_6000_and_of_no_other_kind(rtx):
    board, path = rtx
    _inventory(board, path, restore_ecc=True)
    for device_id, restored in (("2bb5", True), ("2BB5", True), ("2901", False)):
        for asked in (False, True):
            gpu = IdleGpu(ecc=False)
            device = {"bdf": GPU_BDFS[0], "pci_device_id": device_id}
            assert (
                allocation._kept_settings_failure(
                    [device], path, runner=gpu, restore_ecc=asked
                )
                is None
            )
            assert gpu.ecc is (asked and restored)
            assert bool(gpu.calls) is (asked and restored)


def test_an_h200_inventory_reads_no_ecc_with_the_tool_even_where_it_is_restored(
    tmp_path,
):
    board = SettingsBoard(tmp_path)
    _inventory(board, tmp_path / "baseline.json", restore_ecc=True)
    assert not any("--query-ecc-state" in call for call in board.calls)
    with pytest.raises(ValueError, match="baseline"):
        _inventory(board, None, restore_ecc=True)


def test_the_ecc_restore_is_off_unless_named():
    import inspect

    for function in (
        allocation.reset_lease_subset,
        allocation.prepare_nvidia_inventory_runtime,
    ):
        assert inspect.signature(function).parameters["restore_ecc"].default is False
    with pytest.raises(ValueError, match="baseline"):
        allocation.reset_lease_subset({}, qemu_absent=True, restore_ecc=True)


class StartingBoard(SettingsBoard):
    """The board right after a boot: no driver holds a device; a write takes effect at the next reset."""

    def __init__(self, tmp_path, *, off=(), takes=True, readable=True, **keywords):
        super().__init__(tmp_path, **keywords)
        for bdf in off:
            self.ecc[bdf] = ["Disabled", "Disabled"]
        self.takes, self.readable, self.loaded = takes, readable, False
        self.deaf = self.killed_at = None
        self.boot_id = tmp_path / "boot_id"
        self.reboot("11111111-1111-4111-8111-111111111111")

    def reboot(self, boot_id):
        self.boot_id.write_text(boot_id + "\n")
        self.loaded = False
        self.calls.clear()
        for bdf in self.gpus:
            (self.sysfs / bdf / "driver").unlink(missing_ok=True)

    def __call__(self, command, **keywords):
        command = list(command)
        if command == ["modprobe", "nvidia"]:
            self.loaded = True
        option = command[1] if len(command) > 1 else ""
        if option not in (
            "--query-ecc-state",
            "--force-ecc-on-after-reset",
            "--reset-with-flr",
        ):
            return super().__call__(command, **keywords)
        assert not self.loaded, "the host driver is already on the GPUs"
        self.calls.append(command)
        if option == self.killed_at:
            raise KeyboardInterrupt
        bdf = command[-1].split("=", 1)[1]
        ecc = self.ecc[bdf]
        if option == "--force-ecc-on-after-reset" and self.takes:
            ecc[1] = "Enabled"
        if option == "--reset-with-flr" and bdf != self.deaf:
            ecc[0] = ecc[1]
        known = option == "--query-ecc-state" and self.readable
        return SimpleNamespace(
            returncode=0,
            stdout="",
            stderr=f"ECC is {ecc[0].lower()}\n" if known else "",
        )

    def start(self, path, **keywords):
        _inventory(
            self,
            path,
            **{"restore_ecc": True, "boot_id_path": self.boot_id, **keywords},
        )

    def written(self):
        return [
            c[-1].split("=", 1)[1]
            for c in self.calls
            if "--force-ecc-on-after-reset" in c
        ]


@pytest.fixture
def started(tmp_path):
    """A board with a recorded baseline, booted again with some GPUs' ECC off."""

    path = tmp_path / "state" / "gpu-kept-settings.json"
    (tmp_path / "first").mkdir()
    _inventory(SettingsBoard(tmp_path / "first"), path)

    def boot(**keywords):
        (tmp_path / "again").mkdir()
        return StartingBoard(tmp_path / "again", **keywords), path

    return boot


@pytest.mark.parametrize("tenancy", [None, "spt"])
@pytest.mark.parametrize("off", [GPU_BDFS[5:6], GPU_BDFS])
def test_ecc_left_off_before_the_boot_is_on_again_before_the_driver_is_loaded(
    started, tenancy, off
):
    board, path = started(off=off, switch_ppcie_on=SWITCH_BDFS if tenancy else ())
    before = path.read_bytes()
    board.start(path, fabric_tenancy=tenancy)
    assert board.written() == off
    assert all(ecc == ["Enabled", "Enabled"] for ecc in board.ecc.values())
    assert path.read_bytes() == before
    mark = path.with_name(kept_settings.RESTORED_AT_START)
    assert json.loads(mark.read_text()) == {
        "boot_id": "11111111-1111-4111-8111-111111111111",
        "gpus": off,
        "confirmed": True,
    }
    # After every mode switch: the tool refuses the read in Protected PCIe mode.
    reads = [i for i, c in enumerate(board.calls) if "--query-ecc-state" in c]
    switches = [i for i, c in enumerate(board.calls) if "--set-ppcie-mode=off" in c]
    assert len(switches) == (4 if tenancy else 0)
    assert max(switches, default=-1) < min(reads)
    board.reboot("22222222-2222-4222-8222-222222222222")
    board.start(path, fabric_tenancy=tenancy)
    assert board.written() == []


def test_a_start_with_ecc_on_everywhere_reads_and_writes_nothing(started):
    board, path = started()
    board.start(path)
    assert board.written() == []
    assert sum("--query-ecc-state" in call for call in board.calls) == 8
    assert not any("--reset-with-flr" in call for call in board.calls)
    assert not path.with_name(kept_settings.RESTORED_AT_START).exists()


def _refused(board, path, gpus):
    """A start that is refused for these GPUs before the host driver is loaded."""

    board.loaded = False
    board.calls.clear()
    with pytest.raises(allocation.GpuAllocationFailure) as failed:
        board.start(path)
    assert failed.value.code == "gpu_kept_settings_changed"
    assert "settings kept across resets differ from the baseline on" in str(
        failed.value
    )
    assert set(failed.value.evidence["changed"]) == set(gpus)
    assert ["modprobe", "nvidia"] not in board.calls
    return board.written()


def test_ecc_that_does_not_hold_closes_the_host_and_is_written_once_in_a_boot(started):
    board, path = started(off=GPU_BDFS[2:4], takes=False)
    assert _refused(board, path, GPU_BDFS[2:4]) == GPU_BDFS[2:3]
    assert _refused(board, path, GPU_BDFS[2:4]) == []
    board.reboot("22222222-2222-4222-8222-222222222222")
    board.takes = True
    board.start(path)
    assert board.written() == GPU_BDFS[2:4]


@pytest.mark.parametrize("held", [False, True])
def test_a_write_that_shows_only_after_another_reset_stays_refused_in_its_boot(
    started, held
):
    """A GPU that reads on later in the boot did not hold the write, and serves nobody before the next."""

    board, path = started(off=GPU_BDFS[2:3])
    late = board.deaf = GPU_BDFS[2]
    assert _refused(board, path, [late]) == [late]
    board.deaf = None
    board.ecc[late] = [
        "Enabled",
        "Enabled",
    ]  # as after the reset of the inventory's fallback
    if held:
        (board.sysfs.parent / "drivers" / "nvidia").mkdir(parents=True, exist_ok=True)
        (board.sysfs / late / "driver").symlink_to(
            board.sysfs.parent / "drivers" / "nvidia"
        )
    assert _refused(board, path, [late]) == []
    board.reboot("22222222-2222-4222-8222-222222222222")
    board.start(path)
    assert board.written() == []


@pytest.mark.parametrize("option", ["--force-ecc-on-after-reset", "--reset-with-flr"])
def test_an_agent_killed_during_the_write_leaves_the_host_closed_for_the_boot(
    started, option
):
    board, path = started(off=GPU_BDFS[4:6])
    board.killed_at = option
    with pytest.raises(KeyboardInterrupt):
        board.start(path)
    board.killed_at = None
    for ecc in board.ecc.values():
        ecc[:] = ["Enabled", "Enabled"]
    assert _refused(board, path, GPU_BDFS[4:6]) == []
    board.reboot("22222222-2222-4222-8222-222222222222")
    board.start(path)
    assert board.written() == []


@pytest.mark.parametrize("held", [False, True])
def test_an_agent_that_starts_again_after_the_restore_goes_on(started, held):
    board, path = started(off=GPU_BDFS[:2])
    board.start(path)
    board.loaded = False
    board.calls.clear()
    if held:
        (board.sysfs.parent / "drivers" / "nvidia").mkdir(parents=True, exist_ok=True)
        (board.sysfs / GPU_BDFS[0] / "driver").symlink_to(
            board.sysfs.parent / "drivers" / "nvidia"
        )
    board.start(path)
    assert not any("--query-ecc-state" in call for call in board.calls)
    assert board.written() == []


def test_ecc_that_is_off_again_in_the_same_boot_is_not_written_again(started):
    board, path = started(off=GPU_BDFS[:1])
    board.start(path)
    board.loaded = False
    board.calls.clear()
    board.ecc[GPU_BDFS[0]] = ["Disabled", "Disabled"]
    with pytest.raises(allocation.GpuAllocationFailure) as failed:
        board.start(path)
    assert set(failed.value.evidence["changed"]) == {GPU_BDFS[0]}
    assert board.written() == []


@pytest.mark.parametrize("failing", [1, 2])
def test_a_note_that_cannot_be_written(started, monkeypatch, failing):
    """Without the first note nothing is written on a GPU; without the second the host stays closed."""

    board, path = started(off=GPU_BDFS[:1])
    real, calls = kept_settings._write, []

    def write(target, document):
        calls.append(document)
        if len(calls) == failing:
            raise OSError("no space left on the device")
        real(target, document)

    monkeypatch.setattr(kept_settings, "_write", write)
    with pytest.raises(allocation.GpuAllocationFailure) as failed:
        board.start(path)
    assert failed.value.code == "gpu_kept_settings_changed"
    assert board.written() == ([] if failing == 1 else GPU_BDFS[:1])
    monkeypatch.undo()
    if failing == 2:
        assert _refused(board, path, GPU_BDFS[:1]) == []


@pytest.mark.parametrize("bdf", [GPU_BDFS[1], SWITCH_BDFS[2]])
def test_nothing_is_written_when_another_setting_differs(started, bdf):
    board, path = started(off=GPU_BDFS[:1])
    board.knobs[bdf][36] = "1"
    with pytest.raises(allocation.GpuAllocationFailure) as failed:
        board.start(path)
    assert set(failed.value.evidence["changed"]) == {GPU_BDFS[0], bdf}
    assert not any("--query-ecc-state" in call for call in board.calls)


@pytest.mark.parametrize("bdf", [GPU_BDFS[7], SWITCH_BDFS[3]])
@pytest.mark.parametrize("driver", ["nvidia", "vfio-pci"])
def test_no_gpu_is_asked_or_reset_while_a_driver_holds_a_device(started, driver, bdf):
    board, path = started(off=GPU_BDFS[:1])
    held = board.sysfs.parent / "drivers" / driver
    held.mkdir(parents=True, exist_ok=True)
    (board.sysfs / bdf / "driver").symlink_to(held)
    with pytest.raises(allocation.GpuAllocationFailure):
        board.start(path)
    assert not any("--query-ecc-state" in call for call in board.calls)
    assert board.written() == []


@pytest.mark.parametrize("off", [[], GPU_BDFS[:1]])
def test_a_mode_that_cannot_be_read_is_left_to_the_drivers_view(started, off):
    board, path = started(off=off, readable=False)
    if off:
        with pytest.raises(allocation.GpuAllocationFailure) as failed:
            board.start(path)
        assert failed.value.code == "gpu_kept_settings_changed"
    else:
        board.start(path)
    assert board.written() == []


@pytest.mark.parametrize("off", [[], GPU_BDFS[:1]])
@pytest.mark.parametrize("text", ["{", "[]", "{}", '{"boot_id": "x", "gpus": 1}'])
def test_a_note_that_cannot_be_read_closes_the_host(started, off, text):
    board, path = started(off=off)
    path.with_name(kept_settings.RESTORED_AT_START).write_text(text)
    with pytest.raises(allocation.GpuAllocationFailure) as failed:
        board.start(path)
    assert failed.value.code == "gpu_kept_settings_unreadable"
    assert board.written() == [] and ["modprobe", "nvidia"] not in board.calls


def test_a_start_writes_only_the_baselines_value(started, tmp_path):
    board, path = started(off=GPU_BDFS[:1])
    board.start(tmp_path / "joins" / "gpu-kept-settings.json")  # records what it finds
    assert board.written() == []
    board.reboot("22222222-2222-4222-8222-222222222222")
    board.start(tmp_path / "joins" / "gpu-kept-settings.json")
    assert board.written() == []


def test_the_restore_at_the_start_is_off_unless_named(started):
    board, path = started(off=GPU_BDFS[:1])
    with pytest.raises(allocation.GpuAllocationFailure) as failed:
        _inventory(board, path)
    assert failed.value.code == "gpu_kept_settings_changed"
    assert not any("--query-ecc-state" in call for call in board.calls)
    with pytest.raises(ValueError, match="baseline"):
        allocation.prepare_nvidia_inventory_runtime(restore_ecc=True)


class OneByOneBoard(StartingBoard):
    """Eight RTX PRO 6000 right after a boot, each for a guest of its own.

    The host driver takes every GPU that isn't kept from it. NVIDIA's tool never answers for a GPU in
    ``hanging``. The driver doesn't list one in ``unseen``, and one in ``fatal`` makes ``nvidia-smi``
    fail unless another GPU is asked for alone. ``printed`` changes each answer with a row of ``BROKEN``.
    """

    printed = None

    def __init__(self, tmp_path, monkeypatch):
        self.kept_off, self.writes, self.writable = set(), [], True
        self.hanging, self.unseen, self.fatal = set(), set(), set()
        super().__init__(tmp_path, device_id="2bb5", switches=())
        monkeypatch.setattr(vfio, "_sysfs_write", self.write)

    def reboot(self, boot_id):
        super().reboot(boot_id)
        self.kept_off.clear()
        self.writes.clear()

    def write(self, path, value, timeout=10):
        self.writes.append((path, value))
        if self.writable and path.endswith("/driver_override"):
            assert value == "none"
            self.kept_off.add(path.split("/")[-2])
        elif self.writable:
            assert path == "/sys/bus/pci/drivers/nvidia/unbind"
            assert value in self.kept_off, "the driver could take it again"
            (self.sysfs / value / "driver").unlink()
        return self.writable

    def held(self):
        return [bdf for bdf in self.gpus if (self.sysfs / bdf / "driver").is_symlink()]

    def __call__(self, command, **keywords):
        command = list(command)
        bdf = command[-1].split("=", 1)[-1]
        answer = SimpleNamespace(returncode=0, stdout="", stderr="")
        if command[0] == "nvidia-gpu-tools" and bdf in self.hanging:
            self.calls.append(command)
            raise subprocess.TimeoutExpired(command, keywords["timeout"])
        if command[1].startswith("--set-cc-mode=off") and bdf not in self.failing:
            self.calls.append(command)
            return answer
        if command == ["modprobe", "nvidia"]:
            nvidia = self.sysfs.parent / "drivers" / "nvidia"
            for gpu in self.gpus:
                driver = self.sysfs / gpu / "driver"
                if gpu not in self.kept_off and not driver.is_symlink():
                    driver.symlink_to(nvidia)
        if command[0] != "nvidia-smi":
            return super().__call__(command, **keywords)
        listed = [gpu for gpu in self.held() if gpu not in self.unseen | self.fatal]
        query = command
        if command[-1].startswith("--id="):
            listed, query = [gpu for gpu in listed if gpu == bdf], command[:-1]
            answer.returncode, answer.stdout = 6, "No devices were found\n"
        elif self.fatal & set(self.held()):
            listed = []
            answer.returncode, answer.stdout = 255, "Unable to determine the handle\n"
        if not listed:
            self.calls.append(command)
            return answer
        everyone, self.gpus = self.gpus, listed
        try:
            answer = super().__call__(query, **keywords)
        finally:
            self.gpus = everyone
        self.calls[-1] = command
        if self.printed and BROKEN in listed and query[1].startswith("--query-gpu="):
            fields = query[1].split("=", 1)[1].split(",")
            rows = answer.stdout.splitlines()
            answer.returncode, answer.stdout = self.printed(
                fields, rows, listed.index(BROKEN)
            )
        return answer


SECOND = "22222222-2222-4222-8222-222222222222"
BROKEN = GPU_BDFS[3]


def _in_place(field, text):
    """``nvidia-smi`` prints ``text`` where a value of ``BROKEN`` belongs."""

    def printed(fields, rows, place):
        if field in fields:
            row = rows[place].split(", ")
            row[fields.index(field)] = text
            rows[place] = ", ".join(row)
        return 0, "".join(f"{row}\n" for row in rows)

    return printed


def _cut(characters, code=0):
    """``nvidia-smi`` stops in the row of ``BROKEN``."""

    def printed(_fields, rows, place):
        whole = "".join(f"{row}\n" for row in rows[:place])
        return code, whole + rows[place][:characters]

    return printed


def _ends(code, message, rows_too=False):
    """``nvidia-smi`` prints ``message`` and ends with ``code``."""

    def printed(_fields, rows, _place):
        return code, "".join(f"{row}\n" for row in rows if rows_too) + message

    return printed


def _only(field, printed):
    """``printed`` in no other answer than the one with ``field``."""

    return lambda fields, rows, place: (
        printed(fields, rows, place)
        if field in fields
        else (0, "".join(f"{row}\n" for row in rows))
    )


def _prints(printed):
    return lambda board: setattr(board, "printed", printed)


INVALID, UNREADABLE = "nvidia_inventory_invalid", "gpu_kept_settings_unreadable"
UNSEEN = "gpu_inventory_partial"
WARNING = "WARNING: infoROM is corrupted at gpu\n"
LOST = f"Unable to determine the handle for GPU {BROKEN.upper()}: GPU is lost\n"
PRINTED = [
    (f"{field}={text}", _in_place(field, text), code)
    for field, code in (
        ("memory.total", INVALID),
        ("name", INVALID),
        ("uuid", INVALID),
        ("index", INVALID),
        ("pci.bus_id", INVALID),
        ("ecc.mode.current", "gpu_ecc_unreadable"),
    )
    for text in ("[N/A]", "[Unknown Error]", "[GPU is lost]", "ERR!", "")
] + [
    ("no-memory", _in_place("memory.total", "0"), INVALID),
    ("no-row", _cut(0), UNSEEN),
    ("cut-in-the-bus-id", _cut(10), UNSEEN),
    ("cut-in-the-uuid", _cut(30), INVALID),
    ("cut-in-the-name", _cut(70), INVALID),
    ("cut-in-the-memory", _cut(-2), INVALID),
    ("cut-and-failed", _cut(-2, code=1), INVALID),
    ("lost", _ends(15, "Unable to determine the handle: GPU is lost\n"), UNSEEN),
    ("lost-with-its-address", _ends(15, LOST), INVALID),
    ("failed-with-whole-rows", _ends(15, "", rows_too=True), INVALID),
    ("failed-after-the-rows", _ends(14, WARNING, rows_too=True), INVALID),
    ("a-warning-below-the-rows", _ends(0, WARNING, rows_too=True), INVALID),
    ("ecc-query-failed", _only("ecc.mode.current", _ends(15, "lost\n")), UNREADABLE),
    ("ecc-query-cut", _only("ecc.mode.current", _cut(30)), UNREADABLE),
]


@pytest.fixture
def one_by_one(tmp_path, monkeypatch):
    """Eight GPUs with a recorded baseline, right after the next boot."""

    board = OneByOneBoard(tmp_path, monkeypatch)
    path = tmp_path / "state" / "gpu-kept-settings.json"
    left_out = {}
    board.start(path, left_out=left_out)
    assert left_out == {} and board.writes == [] and board.written() == []
    assert set(json.loads(path.read_text())["devices"]) == set(GPU_BDFS)
    board.reboot(SECOND)
    return board, path


def test_each_rtx_pro_6000_gets_its_ecc_back_before_the_driver_once_in_a_boot(
    one_by_one,
):
    board, path = one_by_one
    off = [GPU_BDFS[2], GPU_BDFS[6]]
    for bdf in off:
        board.ecc[bdf] = ["Disabled", "Disabled"]
    before, left_out = path.read_bytes(), {}
    # The board refuses these commands once the driver is loaded.
    board.start(path, left_out=left_out)
    assert board.written() == off and left_out == {} and board.held() == GPU_BDFS
    assert all(ecc == ["Enabled", "Enabled"] for ecc in board.ecc.values())
    assert path.read_bytes() == before
    # Off again in the same boot: no second write, and only this GPU is left out.
    board.loaded = False
    board.calls.clear()
    board.ecc[off[0]] = ["Disabled", "Disabled"]
    board.start(path, left_out=left_out)
    assert board.written() == []
    assert set(left_out) == {off[0]} and "gpu_ecc_off" in left_out[off[0]]
    assert board.held() == [bdf for bdf in GPU_BDFS if bdf != off[0]]
    # The next boot repairs it.
    board.reboot("33333333-3333-4333-8333-333333333333")
    left_out.clear()
    board.start(path, left_out=left_out)
    assert board.written() == off[:1] and left_out == {}


def _ecc_off(board):
    board.ecc[BROKEN] = ["Disabled", "Disabled"]


def _ecc_stays_off(board):
    _ecc_off(board)
    board.takes = False


@pytest.mark.parametrize(
    ("breaks", "code", "new_host"),
    [
        (lambda b: b.failing.add(BROKEN), "inventory_command_failed", False),
        (lambda b: b.hanging.add(BROKEN), "inventory_command_failed", False),
        (_ecc_stays_off, "gpu_kept_settings_changed", False),
        (_ecc_off, "gpu_ecc_off", True),
        (lambda b: b.unseen.add(BROKEN), "gpu_inventory_partial", False),
        (lambda b: b.fatal.add(BROKEN), "gpu_inventory_partial", False),
        *[(_prints(printed), code, False) for _name, printed, code in PRINTED],
    ],
    ids=[
        "tool-fails",
        "tool-hangs",
        "ecc-stays-off",
        "new-host-ecc-off",
        "not-listed",
        "driver-cannot-open-it",
        *[name for name, _printed, _code in PRINTED],
    ],
)
def test_one_gpu_that_cannot_serve_is_left_out_alone_with_its_reason(
    one_by_one, monkeypatch, breaks, code, new_host
):
    board, path = one_by_one
    if new_host:
        path.unlink()
    breaks(board)
    left_out = {}
    board.start(path, left_out=left_out)
    others = [bdf for bdf in GPU_BDFS if bdf != BROKEN]
    assert set(left_out) == {BROKEN} and left_out[BROKEN].startswith(f"{code}: ")
    assert board.kept_off == {BROKEN} and board.held() == others
    assert allocation._nvml_display_function_bdfs(runner=board) == others
    assert set(json.loads(path.read_text())["devices"]) >= set(others)
    assert (BROKEN in json.loads(path.read_text())["devices"]) is not new_host
    # Nothing is written on or reset for the others.
    for option in ("--set-cc-mode=off", "--force-ecc-on-after-reset"):
        assert {c[-1] for c in board.calls if option in c} <= {f"--gpu-bdf={BROKEN}"}
    # The report has the seven others, and the later checks go on beside the eighth.
    monkeypatch.setattr(allocation, "detect_nvswitches", lambda: [])
    snapshot = allocation.discover_physical_snapshot(
        sysfs_root=board.sysfs, runner=board
    )
    assert [item["physical_bdf"] for item in snapshot["devices"]] == others
    verify = allocation.verify_physical_snapshot_static
    verify(snapshot, sysfs_root=board.sysfs, quarantined_bdfs=set())
    with pytest.raises(allocation.GpuAllocationFailure):
        verify(snapshot, sysfs_root=board.sysfs)


def _smi(board):
    return [call for call in board.calls if call[0] == "nvidia-smi"]


def test_the_row_with_the_error_is_the_reason_and_that_gpu_is_not_reset(one_by_one):
    board, path = one_by_one
    board.printed = _in_place("memory.total", "[Unknown Error]")
    left_out = {}
    board.start(path, left_out=left_out)
    assert left_out[BROKEN].endswith("Server Edition, [Unknown Error]'")
    assert not any("--set-cc-mode=off" in call for call in board.calls)
    asked = [call[-1] for call in _smi(board) if "index" in call[1]]
    assert asked[1:] == [f"--id={bdf}" for bdf in GPU_BDFS if bdf != BROKEN]


INVENTORY, ECC = "index", "ecc.mode.current"


def _once(query, printed):
    """``printed`` in the first answer to the inventory's or the ECC query, and no error in any other."""

    answers = []

    def first(fields, rows, place):
        answers.extend([query] if query in fields else [])
        now = query in fields and len(answers) == 1
        return (printed if now else _ends(0, "", rows_too=True))(fields, rows, place)

    return first


def _without_the_row(_fields, rows, place):
    return 0, "".join(f"{row}\n" for row in [*rows[:place], *rows[place + 1 :]])


@pytest.mark.parametrize(
    ("query", "printed", "code"),
    [
        *[
            (INVENTORY, _in_place(field, text), INVALID)
            for field in ("memory.total", "name", "uuid", "index", "pci.bus_id")
            for text in ("[Unknown Error]", "[GPU is lost]")
        ],
        (INVENTORY, _cut(30, code=1), INVALID),
        (INVENTORY, _ends(15, LOST), INVALID),
        (INVENTORY, _ends(14, LOST, rows_too=True), INVALID),
        (ECC, _in_place(ECC, "[Unknown Error]"), "gpu_ecc_unreadable"),
        (ECC, _in_place("pci.bus_id", "[Unknown Error]"), "invalid_bdf"),
        (ECC, _without_the_row, "gpu_ecc_unreadable"),
        (ECC, _cut(30, code=1), UNREADABLE),
        (ECC, _ends(15, LOST), UNREADABLE),
        (ECC, _ends(14, LOST, rows_too=True), UNREADABLE),
    ],
)
def test_an_error_counts_although_the_same_gpu_answers_well_right_after(
    one_by_one, monkeypatch, query, printed, code
):
    board, path = one_by_one
    board.printed = _once(query, printed)
    left_out = {}
    board.start(path, left_out=left_out)
    others = [bdf for bdf in GPU_BDFS if bdf != BROKEN]
    assert set(left_out) == {BROKEN} and left_out[BROKEN].startswith(f"{code}: ")
    assert board.kept_off == {BROKEN} and board.held() == others
    assert not any("--set-cc-mode=off" in call for call in board.calls)
    monkeypatch.setattr(allocation, "detect_nvswitches", lambda: [])
    report = allocation.discover_physical_snapshot(sysfs_root=board.sysfs, runner=board)
    assert [item["physical_bdf"] for item in report["devices"]] == others


@pytest.mark.parametrize("query", [INVENTORY, ECC])
def test_a_failure_that_names_no_gpu_is_logged_and_each_gpu_answers_for_itself(
    one_by_one, caplog, query
):
    board, path = one_by_one
    board.printed = _once(query, _ends(15, "Unable to determine the handle\n"))
    left_out = {}
    board.start(path, left_out=left_out)
    asked = [call[-1] for call in _smi(board) if query in call[1]]
    assert asked[1:] == [f"--id={bdf}" for bdf in GPU_BDFS] and left_out == {}
    assert "Unable to determine the handle" in caplog.text


@pytest.mark.parametrize(
    ("code", "stderr", "out", "asked"),
    [(15, LOST, {BROKEN}, 9), (0, "sudo: unable to resolve host\n", set(), 2)],
)
def test_stderr_counts_only_where_the_program_failed(
    one_by_one, code, stderr, out, asked
):
    board, path = one_by_one

    def run(command, **keywords):
        answer = board.run(command, **keywords)
        if "nvidia-smi" in command and len(_smi(board)) == 1:
            answer.returncode, answer.stderr = code, stderr
            answer.stdout = "" if code else answer.stdout
        return answer

    left_out = {}
    board.start(path, left_out=left_out, runner=run)
    assert set(left_out) == out and len(_smi(board)) == asked


def test_a_host_whose_gpus_all_answer_is_asked_for_all_at_once(one_by_one):
    board, path = one_by_one
    board.start(path, left_out={})
    assert len(_smi(board)) == 2
    assert not any(call[-1].startswith("--id=") for call in board.calls)


def test_a_gpu_whose_error_begins_after_the_checks_is_left_out_at_the_next_try(
    one_by_one, monkeypatch
):
    board, path = one_by_one
    monkeypatch.setattr(allocation, "detect_nvswitches", lambda: [])
    left_out = {}
    board.start(path, left_out=left_out)
    board.printed = _in_place("memory.total", "[GPU is lost]")
    with pytest.raises(allocation.GpuAllocationFailure):
        allocation.discover_physical_snapshot(sysfs_root=board.sysfs, runner=board)
    assert left_out == {}
    board.loaded = False
    board.start(path, left_out=left_out)
    snapshot = allocation.discover_physical_snapshot(
        sysfs_root=board.sysfs, runner=board
    )
    assert set(left_out) == {BROKEN} and len(snapshot["devices"]) == 7


def test_two_such_gpus_keep_a_reason_of_their_own(one_by_one):
    board, path = one_by_one
    unseen = GPU_BDFS[5]
    board.unseen.add(unseen)
    error = _in_place("memory.total", "[Unknown Error]")

    def printed(fields, rows, place):
        # Only once the other GPU was reset.
        reset = any("--set-cc-mode=off" in call for call in board.calls)
        return (error if reset else _in_place("none", ""))(fields, rows, place)

    board.printed = printed
    left_out = {}
    board.start(path, left_out=left_out)
    assert {bdf: reason.split(":")[0] for bdf, reason in left_out.items()} == {
        BROKEN: INVALID,
        unseen: UNSEEN,
    }
    assert board.held() == [bdf for bdf in GPU_BDFS if bdf not in left_out]


def test_a_host_whose_every_gpu_is_listed_with_an_error_fails(one_by_one):
    board, path = one_by_one
    broken = "0, {}, GPU-00000000-0000-4000-8000-000000000000, NVIDIA X1, [N/A]\n"

    def run(command, **keywords):
        if "--query-gpu=index,pci.bus_id,uuid,name,memory.total" not in command:
            return board.run(command, **keywords)
        rows = "".join(broken.format(bdf) for bdf in GPU_BDFS if bdf in command[-1])
        return SimpleNamespace(returncode=0, stdout=rows or "\n", stderr="")

    with pytest.raises(allocation.GpuAllocationFailure) as failed:
        board.start(path, left_out={}, runner=run)
    assert failed.value.code == "gpu_inventory_empty"


@pytest.mark.parametrize(
    "breaks",
    [
        lambda b: b.failing.add(BROKEN),
        lambda b: b.unseen.add(BROKEN),
        lambda b: b.fatal.add(BROKEN),
        _prints(_in_place("memory.total", "[Unknown Error]")),
        _prints(_ends(15, "Unable to determine the handle: GPU is lost\n")),
        _ecc_off,
    ],
)
def test_without_the_callers_word_one_such_gpu_fails_the_whole_host(one_by_one, breaks):
    board, path = one_by_one
    path.unlink()
    breaks(board)
    with pytest.raises(allocation.GpuAllocationFailure):
        board.start(path)
    assert board.writes == []


def test_a_host_without_a_gpu_that_can_serve_or_be_kept_from_the_driver_fails(
    one_by_one,
):
    board, path = one_by_one
    board.failing = {BROKEN}
    board.writable = False
    with pytest.raises(allocation.GpuAllocationFailure) as failed:
        board.start(path, left_out={})
    assert failed.value.code == "gpu_inventory_transition_failed"
    board.writable, board.failing = True, set(GPU_BDFS)
    with pytest.raises(allocation.GpuAllocationFailure) as failed:
        board.start(path, left_out={})
    assert failed.value.code == "gpu_inventory_empty"
    assert GPU_BDFS[0] in str(failed.value)
    assert ["modprobe", "nvidia"] not in board.calls


def test_a_tool_that_cannot_read_this_gpus_ecc_costs_nobody_a_gpu(
    tmp_path, monkeypatch
):
    board = OneByOneBoard(tmp_path, monkeypatch)
    board.readable = False
    path, left_out = tmp_path / "gpu-kept-settings.json", {}
    board.start(path, left_out=left_out)
    assert left_out == {} and board.held() == GPU_BDFS and not path.exists()
    gpu = IdleGpu(ecc=False)
    device = {"bdf": GPU_BDFS[0], "pci_device_id": "2bb5"}
    assert (
        allocation._kept_settings_failure([device], path, runner=gpu, restore_ecc=True)
        is None
    )
    assert gpu.calls == []
    # Then ECC that a guest leaves off takes that GPU out, and nothing is written.
    board.reboot(SECOND)
    _ecc_off(board)
    board.start(path, left_out=left_out)
    assert set(left_out) == {BROKEN} and board.written() == []


def test_a_gpu_that_was_left_out_joins_the_baseline_once_it_serves(
    one_by_one,
):
    board, path = one_by_one
    path.unlink()
    _ecc_off(board)
    board.start(path, left_out={})
    assert BROKEN not in json.loads(path.read_text())["devices"]
    board.reboot("33333333-3333-4333-8333-333333333333")
    board.ecc[BROKEN] = ["Enabled", "Enabled"]
    left_out = {}
    board.start(path, left_out=left_out)
    assert left_out == {} and board.held() == GPU_BDFS and board.written() == []
    assert set(json.loads(path.read_text())["devices"]) == set(GPU_BDFS)


# --- a tool that never ends ---

ENDLESS = """#!{python}
import ctypes, os, sys, time
folder = {folder!r}
if os.environ["ENDLESS"] not in sys.argv or sys.argv[-1] != "--gpu-bdf={bdf}":
    print("ECC is enabled", file=sys.stderr)
    sys.exit(0)
libc = ctypes.CDLL(None, use_errno=True)
libc.ptrace.argtypes = [ctypes.c_long] * 4
libc.prctl(0x59616D61, ctypes.c_ulong(-1), 0, 0, 0)  # anybody may trace it
me = os.getpid()
r, w = os.pipe()
if os.fork() == 0:
    for fd in (0, 1, 2):
        os.close(fd)
    traced = libc.ptrace(0x4206, me, 0, 0) == 0  # PTRACE_SEIZE
    os.write(w, b"y" if traced else b"n")
    end = time.time() + 20
    while time.time() < end and not os.path.exists(folder + "/let-go"):
        time.sleep(0.05)
    os._exit(0)
if os.read(r, 1) != b"y":
    open(folder + "/cannot", "w").close()
    sys.exit(1)
with open(folder + "/pid", "w") as handle:
    handle.write(str(me))
time.sleep(60)
"""


class EndlessTool:
    """NVIDIA's tool for one GPU as in uninterruptible sleep. SIGKILL doesn't end it for the process that
    started it: another one traces it and holds back its end. ``sudo`` starts it as its child.
    """

    LIMIT = 1.0

    def __init__(self, folder, monkeypatch, option):
        self.folder = folder
        for name, text in (
            (
                "nvidia-gpu-tools",
                ENDLESS.format(
                    python=sys.executable, folder=str(folder), bdf=GPU_BDFS[3]
                ),
            ),
            ("sudo", '#!/bin/bash\n"$@"\nexit $?\n'),
        ):
            (folder / name).write_text(text)
            (folder / name).chmod(0o755)
        monkeypatch.setenv("PATH", f"{folder}:{os.environ['PATH']}")
        monkeypatch.setenv("ENDLESS", option)

    def __call__(self, command, **keywords):
        try:
            return subprocess.run(command, **{**keywords, "timeout": self.LIMIT})
        except subprocess.TimeoutExpired:
            if (self.folder / "cannot").exists():
                pytest.skip("no process may trace another one here")
            raise

    def still_there(self):
        """Whether the caller got back while the tool hung, and the end of it."""
        if (self.folder / "cannot").exists():
            pytest.skip("no process may trace another one here")
        pid = int((self.folder / "pid").read_text())
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        (self.folder / "let-go").touch()
        os.kill(pid, signal.SIGKILL)
        return True


@pytest.fixture
def endless(tmp_path, monkeypatch):
    def tool(option):
        (tmp_path / "bin").mkdir()
        return EndlessTool(tmp_path / "bin", monkeypatch, option)

    return tool


@pytest.mark.parametrize("option", ["--query-cc-mode", "--query-ecc-state"])
def test_a_tool_that_never_ends_costs_a_start_its_gpu_and_only_the_time_limit(
    one_by_one, endless, option
):
    board, path = one_by_one
    path.unlink()  # one question for its ECC, not a second one before it
    tool, everything = endless(option), board.run

    def run(command, **keywords):
        if option in command and command[-1] == f"--gpu-bdf={BROKEN}":
            assert command[0] == "sudo"
            return tool(command, **keywords)
        return everything(command, **keywords)

    left_out = {}
    board.start(path, left_out=left_out, runner=run)
    assert tool.still_there()
    assert set(left_out) == {BROKEN}
    assert board.kept_off == {BROKEN} and len(board.held()) == 7


@pytest.mark.parametrize("option", ["--set-cc-mode=off", "--query-ecc-state"])
def test_a_tool_that_never_ends_costs_the_reset_after_a_lease_only_the_time_limit(
    one_by_one, endless, option
):
    _board, path = one_by_one
    tool = endless(option)
    device = {"bdf": BROKEN, "pci_device_id": "2bb5"}
    failure = allocation._kept_settings_failure(
        [device], path, runner=tool, restore_ecc=True
    )
    assert tool.still_there()
    assert failure.code == "gpu_kept_settings_unreadable"


@pytest.mark.parametrize(
    ("device_id", "behind_sudo"), [("2bb5", {True}), ("2335", {False})]
)
def test_only_an_ecc_only_gpu_is_reset_behind_sudo(
    ecc_baseline, monkeypatch, device_id, behind_sudo
):
    monkeypatch.setattr(kept_settings, "read_knobs", lambda *a, **k: {})
    monkeypatch.setattr(kept_settings, "check", lambda *a, **k: None)
    gpu = IdleGpu(ecc=False)
    device = {"bdf": GPU_BDFS[0], "pci_device_id": device_id}
    assert (
        allocation._kept_settings_failure(
            [device], ecc_baseline, runner=gpu, restore_ecc=True
        )
        is None
    )
    assert gpu.ecc and gpu.behind_sudo == behind_sudo


def test_the_first_inventory_of_a_boot_notes_every_gpu_and_a_later_one_keeps_it(
    one_by_one,
):
    board, path = one_by_one
    note = path.with_name("gpus-at-start.json")
    note.unlink()  # /run is empty after a boot
    board.failing.add(BROKEN)
    left_out = {}
    board.start(path, left_out=left_out)
    assert set(left_out) == {BROKEN} and vfio.gpus_at_start(note) == GPU_BDFS
    # The agent starts again when that GPU is gone from the bus.
    (board.sysfs / BROKEN).rename(board.sysfs.parent / "gone")
    board.gpus = [bdf for bdf in board.gpus if bdf != BROKEN]
    board.loaded = False
    board.start(path, left_out={})
    assert vfio.gpus_at_start(note) == GPU_BDFS


def test_a_host_of_another_kind_notes_no_gpus(started):
    board, path = started()
    board.start(path)
    assert not path.with_name("gpus-at-start.json").exists()
