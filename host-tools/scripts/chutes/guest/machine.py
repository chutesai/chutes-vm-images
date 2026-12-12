"""One builder for every QEMU ``-machine`` string and every board ``-global``.

Every launch path and predictor shape takes its ``-machine`` value from :func:`machine_option` and
its ``-global`` lines from :data:`BOARD_GLOBALS`, so the host agent can pin both on a running QEMU
(:func:`live_machine_options` followed by exactly :data:`BOARD_GLOBALS`). ``i8042=off`` removes the
PS/2 controller the initramfs emergency shell would use. The emulated board comes from the
committed ``board-model.26.04.json``, validated at import; it shapes the ACPI tables, so any board
change changes the predicted measurements.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

MACHINE_HARDENING_OPTIONS: tuple[str, ...] = ("i8042=off",)
SNP_MACHINE_TYPE = "q35"
TEE_TYPES: tuple[str, ...] = ("tdx", "sev-snp")
# The live (tee, memory-backend id) shapes; None: NUMA launches bind per-node backends.
_LIVE_MACHINE_SHAPES: tuple[tuple[str, str | None], ...] = (
    ("tdx", None),
    ("tdx", "mem0"),
    ("sev-snp", "ram0"),
)

BOARD_MODEL_SCHEMA = "chutes.board-model.v1"
BOARD_MODEL_PATH = Path(__file__).with_name("board-model.26.04.json")
# The closed allowlists, in their only admitted order.
BOARD_MACHINE_OPTION_ALLOWLIST: tuple[str, ...] = (
    "hpet=off",
    "pit=off",
    "sata=off",
    "smbus=off",
    "vmport=off",
)
BOARD_GLOBAL_ALLOWLIST: tuple[str, ...] = (
    "ICH9-LPC.enable_tco=off",
    "apic-common.vapic=off",
)
BOARD_BINDINGS: tuple[str, ...] = ("tables+kernel", "configuration")
_RECORD_KEYS = frozenset(
    {"schema", "version", "qemu", "machine_options", "globals", "devices"}
)
_QEMU_KEYS = frozenset({"package", "package_version", "machine_family"})
_DEVICE_KEYS = {
    "removed": frozenset({"id", "device", "status", "by", "binding"}),
    "kept": frozenset({"id", "device", "status", "reason"}),
    "absent": frozenset({"id", "device", "status", "by"}),
}


class BoardModelError(ValueError):
    """The board record does not load or breaks the board model grammar."""


@dataclass(frozen=True)
class BoardModel:
    """The validated board record, its file digest and the two lists the builders emit."""

    record: dict
    sha256: str
    machine_options: tuple[str, ...]
    board_globals: tuple[str, ...]


def _ordered_subset(values: object, allowlist: tuple[str, ...], what: str) -> tuple:
    if not isinstance(values, list) or any(
        not isinstance(value, str) for value in values
    ):
        raise BoardModelError(f"board record {what} must be a list of strings")
    for value in values:
        if value not in allowlist:
            raise BoardModelError(
                f"board record {what} {value!r} is outside the closed allowlist"
            )
    if len(set(values)) != len(values):
        raise BoardModelError(f"board record {what} carries a duplicate")
    if values != [value for value in allowlist if value in values]:
        raise BoardModelError(f"board record {what} are not in the allowlist's order")
    return tuple(values)


def _nonempty(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def load_board_model(path: Path | str | None = None) -> BoardModel:
    """Read and validate the board record (``None``: :data:`BOARD_MODEL_PATH`, looked up now)."""

    source = Path(BOARD_MODEL_PATH if path is None else path)
    try:
        payload = source.read_bytes()
        record = json.loads(payload)
    except (OSError, ValueError) as exc:
        raise BoardModelError(f"board record {source} does not load: {exc}") from exc
    if not isinstance(record, dict) or set(record) != _RECORD_KEYS:
        raise BoardModelError(
            "board record keys must be exactly the board model's keys"
        )
    if record["schema"] != BOARD_MODEL_SCHEMA or record["version"] != 1:
        raise BoardModelError(f"board record is not {BOARD_MODEL_SCHEMA} version 1")
    qemu = record["qemu"]
    if (
        not isinstance(qemu, dict)
        or set(qemu) != _QEMU_KEYS
        or qemu["package"] != "qemu-system-x86"
        or qemu["machine_family"] != "pc-q35"
        or not _nonempty(qemu["package_version"])
    ):
        raise BoardModelError(
            "board record qemu must be {package qemu-system-x86, package_version, "
            "machine_family pc-q35}"
        )
    machine_options = _ordered_subset(
        record["machine_options"], BOARD_MACHINE_OPTION_ALLOWLIST, "machine_options"
    )
    board_globals = _ordered_subset(
        record["globals"], BOARD_GLOBAL_ALLOWLIST, "globals"
    )
    knobs = set(machine_options) | set(board_globals)
    devices = record["devices"]
    if not isinstance(devices, list) or not devices:
        raise BoardModelError("board record devices must be a non-empty list")
    seen: set[str] = set()
    named: set[str] = set()
    for device in devices:
        if not isinstance(device, dict) or device.get("status") not in _DEVICE_KEYS:
            raise BoardModelError(
                "board record device status must be removed, kept or absent"
            )
        status = device["status"]
        if set(device) != _DEVICE_KEYS[status]:
            raise BoardModelError(
                f"board record {status} device {device.get('id')!r} must carry exactly "
                f"{sorted(_DEVICE_KEYS[status])}"
            )
        if not _nonempty(device["id"]) or not _nonempty(device["device"]):
            raise BoardModelError("board record device id and device must be named")
        if device["id"] in seen:
            raise BoardModelError(f"board record device {device['id']} is duplicated")
        seen.add(device["id"])
        if status == "kept":
            if not _nonempty(device["reason"]):
                raise BoardModelError(f"kept device {device['id']} needs a reason")
            continue
        if not _nonempty(device["by"]):
            raise BoardModelError(f"{status} device {device['id']} needs its by")
        named.add(device["by"])
        if status == "removed":
            if device["by"] not in knobs:
                raise BoardModelError(
                    f"removed device {device['id']} names {device['by']!r}, which the "
                    "record does not carry"
                )
            if device["binding"] not in BOARD_BINDINGS:
                raise BoardModelError(
                    f"removed device {device['id']} binding must be one of "
                    f"{list(BOARD_BINDINGS)}"
                )
            if device["binding"] == "tables+kernel" and device["by"] != "hpet=off":
                raise BoardModelError(
                    "only the HPET (hpet=off) is bound by the tables and the kernel"
                )
    orphans = sorted(knobs - named)
    if orphans:
        raise BoardModelError(f"board record knobs {orphans} remove no recorded device")
    return BoardModel(
        record=record,
        sha256=hashlib.sha256(payload).hexdigest(),
        machine_options=machine_options,
        board_globals=board_globals,
    )


# A record that does not load fails every importer.
_BOARD_MODEL = load_board_model()
BOARD_MACHINE_OPTIONS: tuple[str, ...] = _BOARD_MODEL.machine_options
BOARD_GLOBALS: tuple[str, ...] = _BOARD_MODEL.board_globals


def board_model() -> BoardModel:
    """The board record this module loaded at import (its parsed record and its sha256)."""

    return _BOARD_MODEL


def board_global_args() -> list[str]:
    """``-global <value>`` for each board global, in the record's order (after ``-machine``)."""

    argv: list[str] = []
    for value in BOARD_GLOBALS:
        argv.extend(["-global", value])
    return argv


def machine_option(
    machine_type: str,
    *,
    tee: str,
    measurement: bool = False,
    memory_backend: str | None = None,
) -> str:
    """Return the exact ``-machine`` value for one launch or predictor shape."""

    if not isinstance(machine_type, str) or not machine_type or "," in machine_type:
        raise ValueError("machine_type must be a bare QEMU machine name")
    if tee not in TEE_TYPES:
        raise ValueError(f"unsupported tee for the machine option: {tee!r}")
    if memory_backend is not None and (
        not memory_backend or "," in memory_backend or "=" in memory_backend
    ):
        raise ValueError("memory_backend must be a bare object id")
    parts = [machine_type]
    if tee == "tdx":
        parts.append("kernel_irqchip=split")
    parts.extend(MACHINE_HARDENING_OPTIONS)
    parts.extend(BOARD_MACHINE_OPTIONS)
    if memory_backend is not None:
        parts.append(f"memory-backend={memory_backend}")
    if measurement:
        # SEV-SNP keeps the live pic default: the MADT depends on it.
        parts.append("smm=off,pic=off" if tee == "tdx" else "smm=off")
    elif tee == "tdx":
        parts.append("confidential-guest-support=tdx")
    else:
        parts.append("confidential-guest-support=sev0")
    return ",".join(parts)


def live_machine_options(machine_type: str) -> frozenset[str]:
    """The closed set of live ``-machine`` strings for one machine name over both tees.

    The union lets the host agent pin a running QEMU without knowing its tee.
    """

    options: set[str] = set()
    for tee, backend in _LIVE_MACHINE_SHAPES:
        options.add(machine_option(machine_type, tee=tee, memory_backend=backend))
    return frozenset(options)
