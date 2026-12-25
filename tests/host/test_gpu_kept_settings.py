"""The settings GPUs and NVSwitches keep across resets, against the host's baseline: the first inventory.

A SYNTHETIC H200 board (``test_gpu_ppcie_inventory.Board``) that also answers NVIDIA's knob query and
the driver's ECC and firmware view.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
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


class SettingsBoard(Board):
    def __init__(self, tmp_path, **keywords):
        super().__init__(tmp_path, **keywords)
        self.knobs = {bdf: dict(DEFAULTS) for bdf in [*self.gpus, *self.switches]}
        self.ecc = {bdf: ["Enabled", "Enabled"] for bdf in self.gpus}
        self.vbios = {bdf: "96.00.DA.00.11" for bdf in self.gpus}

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
    return allocation.prepare_nvidia_inventory_runtime(
        sysfs_root=board.sysfs, runner=board, kept_settings_path=path, **keywords
    )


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

    def __call__(self, command, **_keywords):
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


def test_the_ecc_restore_is_off_unless_named():
    import inspect

    assert (
        inspect.signature(allocation.reset_lease_subset)
        .parameters["restore_ecc"]
        .default
        is False
    )
    with pytest.raises(ValueError, match="baseline"):
        allocation.reset_lease_subset({}, qemu_absent=True, restore_ecc=True)
