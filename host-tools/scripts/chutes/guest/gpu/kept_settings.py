"""The settings a Hopper GPU or NVSwitch keeps across resets and reboots, compared with a baseline.

A guest's root can change some of them (NVIDIA's Product Reconfiguration knobs, ECC), and no reset
puts them back. The baseline is taken at the first inventory that finds none, when the host joins;
from then on every difference is a failure and the device serves nobody until an operator has looked.
To accept a wanted change (new firmware, a replaced board), the operator removes the baseline file.

The knobs are read with ``nvidia-gpu-tools --query-prc-knobs``, which changes nothing. ECC is no knob:
the host driver reads it at the first inventory, and :func:`restore_ecc`, where a caller asks for it,
between two guests.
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
# Written by our own mode switches (the tool's set_cc_mode and set_ppcie_mode); the devices sign the
# resulting mode at every start.
LAUNCH_KNOBS = frozenset({2, 4, 6, 8, 10, 34, 45})
DRIVER_FIELDS = (
    "ecc.mode.current",
    "ecc.mode.pending",
    "vbios_version",
    "inforom.image",
)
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
    *, runner: Callable[..., Any] = subprocess.run
) -> dict[str, dict[str, str]]:
    """ECC mode and firmware versions of every GPU the host driver sees, by canonical BDF."""

    from chutes.guest.gpu.allocation import canonical_bdf

    fields = ("pci.bus_id", *DRIVER_FIELDS)
    output = _output(
        ["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader"],
        runner,
    )
    view = {}
    for row in csv.reader(line for line in output.splitlines() if line.strip()):
        values = [item.strip() for item in row]
        if len(values) != len(fields):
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
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="ascii") as handle:
            json.dump(
                {"schema": SCHEMA, "devices": devices},
                handle,
                sort_keys=True,
                indent=1,
            )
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


def _ecc_is_on(bdf: str, *, runner: Callable[..., Any]) -> bool:
    states = _ECC_LINE.findall(_tool(bdf, "--query-ecc-state", runner=runner))
    if len(states) != 1:
        raise _failure("gpu_kept_settings_unreadable", f"no exact ECC state for {bdf}")
    return states[0] == "enabled"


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
    if _ecc_is_on(bdf, runner=runner):
        return False
    LOG.warning("GPU %s came back from a guest with ECC off; writing it on", bdf)
    _tool(bdf, "--force-ecc-on-after-reset", runner=runner)
    _tool(bdf, "--reset-with-flr", runner=runner)
    if not _ecc_is_on(bdf, runner=runner):
        raise _failure(
            "gpu_kept_settings_changed",
            f"ECC of {bdf} stays off after it was written",
            {"changed": {bdf: {"ecc.mode.current": ["Enabled", "Disabled"]}}},
        )
    return True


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
