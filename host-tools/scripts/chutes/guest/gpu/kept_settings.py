"""The settings a Hopper GPU or NVSwitch keeps across resets and reboots, compared with a baseline.

A guest's root can change some of them (NVIDIA's Product Reconfiguration knobs, ECC), and no reset
puts them back. The baseline is taken at the first inventory that finds none, when the host joins;
from then on every difference is a failure and the device serves nobody until an operator has looked.
To accept a wanted change (new firmware, a replaced board), the operator removes the baseline file.

The knobs are read with ``nvidia-gpu-tools --query-prc-knobs``, which changes nothing. ECC is no knob:
the host driver reads it at the first inventory. Where a caller asks for it, ECC that a guest left off
is put back: by :func:`restore_ecc` between two guests, and by :func:`restore_ecc_at_start` before the
first inventory of a boot. Of an :data:`ECC_ONLY_DEVICE_IDS` GPU the baseline has nothing but ECC, only
on a host that restores it, and only where NVIDIA's tool and the host driver both read it on
(:func:`check_ecc`).
"""

from __future__ import annotations

import csv
import json
import logging
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable

LOG = logging.getLogger(__name__)
SCHEMA = "chutes.gpu-kept-settings.v1"
# Beside the baseline: the boot in which ECC was last written before the first inventory, on which
# GPUs, and whether all of them read on afterwards.
RESTORED_AT_START = "gpu-ecc-restored-at-start.json"
# Written by our own mode switches (the tool's set_cc_mode and set_ppcie_mode); the devices sign the
# resulting mode at every start.
LAUNCH_KNOBS = frozenset({2, 4, 6, 8, 10, 34, 45})
DRIVER_FIELDS = (
    "ecc.mode.current",
    "ecc.mode.pending",
    "vbios_version",
    "inforom.image",
)
ECC_FIELDS = DRIVER_FIELDS[:2]
# The RTX PRO 6000 Blackwell Server Edition. NVIDIA's tool reads ECC at one register address on every
# generation, so for this chip the driver's answer decides, and the tool's is needed only to restore.
ECC_ONLY_DEVICE_IDS = frozenset({"2bb5"})
_ECC_LINE = re.compile(r"\bECC is (enabled|disabled)\s*$", re.MULTILINE)
_KNOB_LINE = re.compile(
    r"\bPRC_KNOB_ID_[A-Z0-9_]+ ([0-9]+) \(0x[0-9a-f]+\) = (\S+)\s*$", re.MULTILINE
)


def _failure(code: str, message: str, evidence: dict[str, Any] | None = None):
    from chutes.guest.gpu.allocation import GpuAllocationFailure

    return GpuAllocationFailure(code, message, evidence=evidence)


def _output(command: list[str], runner: Callable[..., Any]) -> str:
    try:
        result = runner(
            command, capture_output=True, text=True, timeout=120, check=False
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise _failure(
            "gpu_kept_settings_unreadable", f"could not execute {' '.join(command)}"
        ) from exc
    if result.returncode != 0:
        raise _failure(
            "gpu_kept_settings_unreadable",
            f"{' '.join(command)} failed with rc={result.returncode}",
            {"stderr": (result.stderr or "")[-2000:]},
        )
    # The tool logs to stderr.
    return f"{result.stdout or ''}\n{result.stderr or ''}"


def read_knobs(
    bdf: str, *, runner: Callable[..., Any] = subprocess.run
) -> dict[str, str]:
    """One device's knobs by number, without those our own starts write."""

    output = _output(
        ["nvidia-gpu-tools", "--query-prc-knobs", f"--gpu-bdf={bdf}"], runner
    )
    found = _KNOB_LINE.findall(output)
    knobs = {
        number: value for number, value in found if int(number) not in LAUNCH_KNOBS
    }
    if not knobs or len({number for number, _value in found}) != len(found):
        raise _failure(
            "gpu_kept_settings_unreadable", f"no exact list of settings for {bdf}"
        )
    return knobs


def read_driver_view(
    bdf: str | None = None, *, runner: Callable[..., Any] = subprocess.run
) -> dict[str, dict[str, str]]:
    """ECC mode and firmware versions of every GPU the host driver sees, or of one, by canonical BDF."""

    fields = ",".join(("pci.bus_id", *DRIVER_FIELDS))
    command = ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader"]
    output = _output([*command, f"--id={bdf}"] if bdf else command, runner)
    return driver_view(output.splitlines())


def driver_view(lines: list[str]) -> dict[str, dict[str, str]]:
    """:func:`read_driver_view` of the lines that ``nvidia-smi`` printed."""

    from chutes.guest.gpu.allocation import canonical_bdf

    view = {}
    for row in csv.reader(line for line in lines if line.strip()):
        values = [item.strip() for item in row]
        if len(values) != len(DRIVER_FIELDS) + 1:
            raise _failure(
                "gpu_kept_settings_unreadable", "nvidia-smi returned a malformed row"
            )
        view[canonical_bdf(values[0])] = dict(zip(DRIVER_FIELDS, values[1:]))
    return view


def _load(path: Path) -> dict[str, dict[str, str]] | None:
    try:
        document = json.loads(path.read_text(encoding="ascii"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        raise _failure(
            "gpu_kept_settings_unreadable", f"the baseline {path} is unreadable"
        ) from exc
    devices = document.get("devices") if isinstance(document, dict) else None
    if document.get("schema") != SCHEMA or not isinstance(devices, dict) or not devices:
        raise _failure(
            "gpu_kept_settings_unreadable", f"the baseline {path} is not canonical"
        )
    return devices


def _save(path: Path, devices: dict[str, dict[str, str]]) -> None:
    _write(path, {"schema": SCHEMA, "devices": devices})


def _write(path: Path, document: dict[str, Any]) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="ascii") as handle:
            json.dump(document, handle, sort_keys=True, indent=1)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def differences(
    baseline: dict[str, dict[str, str]], current: dict[str, dict[str, str]]
) -> dict[str, dict[str, list[str | None]]]:
    """``{bdf: {setting: [expected, found]}}`` over the settings ``current`` read."""

    changed: dict[str, dict[str, list[str | None]]] = {}
    for bdf, settings in current.items():
        expected = baseline.get(bdf, {})
        # Only one reader's settings are present between reboots: compare that reader's part.
        driver = any(name in DRIVER_FIELDS for name in settings)
        knobs = any(name not in DRIVER_FIELDS for name in settings)
        names = set(settings) | {
            name for name in expected if (driver if name in DRIVER_FIELDS else knobs)
        }
        device = {
            name: [expected.get(name), settings.get(name)]
            for name in sorted(names)
            if expected.get(name) != settings.get(name)
        }
        if device:
            changed[bdf] = device
    return changed


def _tool(bdf: str, *arguments: str, runner: Callable[..., Any]) -> str:
    return _output(["nvidia-gpu-tools", *arguments, f"--gpu-bdf={bdf}"], runner)


def ecc_is_on(bdf: str, *, runner: Callable[..., Any] = subprocess.run) -> bool:
    """One GPU's ECC mode as NVIDIA's tool reads it; the confidential mode must be off."""

    states = _ECC_LINE.findall(_tool(bdf, "--query-ecc-state", runner=runner))
    if len(states) != 1:
        raise _failure("gpu_kept_settings_unreadable", f"no exact ECC state for {bdf}")
    return states[0] == "enabled"


def ecc_at_start(
    bdf: str,
    path: str | Path,
    *,
    boot_id: str,
    idle: bool,
    runner: Callable[..., Any] = subprocess.run,
) -> bool | None:
    """One :data:`ECC_ONLY_DEVICE_IDS` GPU before the host driver is loaded: its ECC is put back as
    :func:`restore_ecc_at_start` does it, with a note of its own, then read with NVIDIA's tool.
    ``None`` where the tool can't read it: the driver's answer decides (:func:`check_ecc`). A tool that
    doesn't end is this GPU's failure.
    """

    note = f"gpu-ecc-restored-at-start-{bdf}.json"
    restore_ecc_at_start(
        {}, [bdf], path, boot_id=boot_id, idle=idle, note=note, runner=runner
    )
    try:
        return ecc_is_on(bdf, runner=runner)
    except RuntimeError as exc:
        if isinstance(exc.__cause__, subprocess.TimeoutExpired):
            raise
        LOG.warning("NVIDIA's tool can't read ECC of GPU %s: %s", bdf, exc)
        return None


def check_ecc(
    bdf: str, tool: bool | None, driver: dict[str, str], path: str | Path
) -> None:
    """Fail unless the host driver reads one GPU's ECC on, now and after its next reset.

    ``tool`` is what :func:`ecc_at_start` read. A GPU that both read on goes into the baseline, so
    ECC is restored from then on. One that only the driver reads on serves without that.
    """

    current = {name: driver.get(name, "") for name in ECC_FIELDS}
    if set(current.values()) != {"Enabled"}:
        off = "Disabled" in current.values()
        raise _failure(
            "gpu_ecc_off" if off else "gpu_ecc_unreadable",
            f"the host driver reads ECC of GPU {bdf} as {current['ecc.mode.current']!r}, "
            f"after its next reset {current['ecc.mode.pending']!r}",
            {"bdf": bdf, "driver": current, "tool": tool},
        )
    devices = _load(Path(path)) or {}
    if tool and bdf not in devices:
        _save(Path(path), {**devices, bdf: current})


def in_baseline(bdf: str, path: str | Path) -> bool:
    """Whether the baseline has a GPU."""

    return bdf in (_load(Path(path)) or {})


def restore_ecc(
    bdf: str, path: str | Path, *, runner: Callable[..., Any] = subprocess.run
) -> bool:
    """Put a GPU's ECC back to the baseline's "Enabled" between two guests; whether it had to be written.

    Only for an idle GPU: the read needs confidential mode off (the next start switches it on again)
    and clears the GPU's memory. ECC is written only when the read shows it off, and only if the
    baseline has it on. A write that does not hold is a failure.
    """

    expected = (_load(Path(path)) or {}).get(bdf, {}).get("ecc.mode.current")
    if expected != "Enabled":
        raise _failure(
            "gpu_kept_settings_unreadable",
            f"the baseline {path} does not have ECC on for {bdf}: {expected!r}",
        )
    _tool(bdf, "--set-cc-mode=off", "--reset-after-cc-mode-switch", runner=runner)
    if ecc_is_on(bdf, runner=runner):
        return False
    _write_ecc_on(bdf, runner=runner)
    return True


def _write_ecc_on(bdf: str, *, runner: Callable[..., Any]) -> None:
    LOG.warning("GPU %s came back from a guest with ECC off; writing it on", bdf)
    _tool(bdf, "--force-ecc-on-after-reset", runner=runner)
    _tool(bdf, "--reset-with-flr", runner=runner)
    if not ecc_is_on(bdf, runner=runner):
        raise _failure(
            "gpu_kept_settings_changed",
            f"ECC of {bdf} stays off after it was written",
            {"changed": {bdf: {"ecc.mode.current": ["Enabled", "Disabled"]}}},
        )


def restore_ecc_at_start(
    knobs: dict[str, dict[str, str]],
    gpu_bdfs: list[str],
    path: str | Path,
    *,
    boot_id: str,
    idle: bool,
    note: str = RESTORED_AT_START,
    runner: Callable[..., Any] = subprocess.run,
) -> None:
    """Put ECC back on every GPU that the last guest before this boot left with ECC off.

    A lease of the whole board ends in a reboot and not in a reset, so this is the first moment after
    it. Only for the first inventory of a boot, with the GPUs' confidential and Protected PCIe modes
    off; ``idle`` says that no driver holds a device. ``knobs`` is what :func:`read_knobs` found on
    every device. Nothing is written when one of them differs from the baseline (that inventory fails
    anyway), where the baseline does not have ECC on, or a second time in one boot; :func:`check`
    compares every setting afterwards. Once something was written, every GPU has to read on right
    after its reset: otherwise this start and every later one of the same boot fail here, whatever
    the GPU reads after another reset.
    """

    mark = Path(path).with_name(note)
    if _restored_in(mark, boot_id) or not idle:
        return
    baseline = _load(Path(path))
    if baseline is None or differences(baseline, knobs):
        return
    try:
        off = [
            bdf
            for bdf in gpu_bdfs
            if baseline.get(bdf, {}).get("ecc.mode.current") == "Enabled"
            and not ecc_is_on(bdf, runner=runner)
        ]
        if not off:
            return
        # On disk before the first write: an agent that is killed from here on leaves it unconfirmed.
        document = {"boot_id": boot_id, "gpus": off, "confirmed": False}
        _write(mark, document)
    except (RuntimeError, OSError) as exc:
        LOG.warning("ECC was not put back before the first inventory: %s", exc)
        return
    try:
        for bdf in off:
            _write_ecc_on(bdf, runner=runner)
        _write(mark, {**document, "confirmed": True})
    except (RuntimeError, OSError) as exc:
        raise _unconfirmed(off) from exc


def _restored_in(mark: Path, boot_id: str) -> bool:
    """Whether ECC was written in this boot and read on; a write without that reading fails."""

    try:
        document = json.loads(mark.read_text(encoding="ascii"))
        written, gpus = document["boot_id"], sorted(document["gpus"])
    except FileNotFoundError:
        return False
    except (OSError, ValueError, LookupError, TypeError) as exc:
        raise _failure(
            "gpu_kept_settings_unreadable",
            f"the note of ECC written at a start is unreadable: {mark}",
        ) from exc
    if written != boot_id:
        return False
    if document.get("confirmed") is not True:
        raise _unconfirmed(gpus)
    return True


def _unconfirmed(gpus: list[str]):
    return _failure(
        "gpu_kept_settings_changed",
        f"settings kept across resets differ from the baseline on {sorted(gpus)}: ECC was written "
        "in this boot and did not read on; these GPUs serve nobody before the next boot",
        {"changed": {bdf: {"ecc.mode.current": ["Enabled", None]} for bdf in gpus}},
    )


def check(
    current: dict[str, dict[str, str]], path: str | Path, *, first_inventory: bool
) -> None:
    """Compare with the baseline at ``path``; the first inventory records it when there is none."""

    path = Path(path)
    baseline = _load(path)
    if baseline is None:
        if not first_inventory:
            raise _failure(
                "gpu_kept_settings_unreadable", f"there is no baseline at {path}"
            )
        _save(path, current)
        return
    changed = differences(baseline, current)
    if changed:
        raise _failure(
            "gpu_kept_settings_changed",
            f"settings kept across resets differ from the baseline on {sorted(changed)}",
            {"changed": changed},
        )
