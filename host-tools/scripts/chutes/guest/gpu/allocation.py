"""Canonical local GPU allocation groups and group-scoped reset operations.

The whole-fabric GPU path assigns all of a host's GPUs (and NVSwitches, when its profile passes them
through) to one guest (:func:`discover_group`, :func:`reset_assigned_group`). The per-workload path
gives each lease its own subset of the host's raw physical snapshot
(:func:`discover_physical_snapshot`, :func:`subset_assignment_from_snapshot`,
:func:`reset_lease_subset`). Callers: the host agent and the host launcher.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import logging
import os
import re
import secrets
import stat
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterable
from uuid import UUID

from chutes.guest.detection import (
    _PCI_DEVICE_NVSWITCH,
    detect_numa_node_count,
    detect_nvswitches,
    get_gpu_models_from_lspci,
)
from chutes.guest.gpu.profiles import (
    GPU_PROFILES,
    flr_listed_first,
    lease_reset_args,
    platform_host_profile,
    read_reset_method,
)
from chutes.guest.gpu_tdx_profiles import (
    GpuTdxLaunchProfile,
    effective_multi_gpu_mode,
    load_gpu_tdx_launch_contract,
)
from chutes.guest.vfio import GPUS_AT_START, note_gpus_at_start

LOG = logging.getLogger(__name__)

ALLOCATION_SCHEMA = "chutes.local-gpu-allocation-group"
ALLOCATION_VERSION = 1
# RTX devices can expose sysfs before their firmware is ready for a new VFIO owner, so teardown
# waits after its SBR (as SBR_SETTLE_SECS in passthrough.py).
LEASE_RESET_SETTLE_SECS = 30
# VFIO release of a CC-mode RTX GPU can outlast the default 45 s unbind window.
LEASE_UNBIND_TIMEOUT_SECS = 180.0
LEASE_UNBIND_LATE_GRACE_SECS = 60
_BDF_RE = re.compile(r"^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$")
_GPU_UUID_RE = re.compile(
    r"^GPU-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"
)
_GROUP_KEYS = {
    "reported_profile_id",
    "model",
    "host_numa_nodes",
    "devices",
    "nvswitches",
    "infiniband_devices",
    "nvlink_edges",
    "fabrics",
    "topology_fingerprint",
}
_DEVICE_KEYS = {
    "bdf",
    "uuid",
    "gpu_identifier",
    "model",
    "vram_mib",
    "pci_vendor_id",
    "pci_device_id",
    "iommu_group",
    "iommu_members",
    "reset_domain",
    "reset_members",
    "numa_node",
    "original_driver",
    "attestation_certificate_sha256",
}
_FABRIC_DEVICE_KEYS = {
    "bdf",
    "pci_vendor_id",
    "pci_device_id",
    "iommu_group",
    "iommu_members",
    "reset_domain",
    "reset_members",
    "original_driver",
}


class GpuAllocationFailure(RuntimeError):
    def __init__(
        self,
        code: str,
        message: str,
        *,
        evidence: dict[str, Any] | None = None,
    ):
        super().__init__(message)
        self.code = code
        self.evidence = evidence or {}


def canonical_json_bytes(value: dict[str, Any]) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=True,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("ascii")


def canonical_sha256(value: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    document: dict[str, Any] = {}
    for key, value in pairs:
        if key in document:
            raise ValueError(f"duplicate GPU assignment key: {key}")
        document[key] = value
    return document


def canonical_bdf(value: str) -> str:
    value = value.strip().lower()
    if re.fullmatch(r"[0-9a-f]{8}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", value):
        value = value[-12:]
    if not _BDF_RE.fullmatch(value):
        raise GpuAllocationFailure("invalid_bdf", f"invalid PCI BDF: {value!r}")
    return value


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="ascii").strip()
    except OSError as exc:
        raise GpuAllocationFailure(
            "sysfs_inventory_incomplete", f"cannot read required GPU sysfs field {path}"
        ) from exc


def _driver(path: Path) -> str:
    driver = path / "driver"
    if not driver.is_symlink():
        return "none"
    return driver.resolve().name


def _domain_members(path: Path) -> list[str]:
    members = []
    try:
        entries = path.iterdir()
    except OSError as exc:
        raise GpuAllocationFailure(
            "sysfs_inventory_incomplete", f"cannot enumerate PCI domain {path}"
        ) from exc
    for item in entries:
        try:
            members.append(canonical_bdf(item.name))
        except GpuAllocationFailure:
            continue
    return sorted(set(members))


def _iommu(path: Path, bdf: str) -> tuple[int, list[str]]:
    link = path / "iommu_group"
    if not link.is_symlink():
        raise GpuAllocationFailure(
            "iommu_group_missing", f"GPU {bdf} has no IOMMU group"
        )
    try:
        group = int(link.resolve().name)
    except (OSError, ValueError) as exc:
        raise GpuAllocationFailure(
            "iommu_group_invalid", f"GPU {bdf} IOMMU group is invalid"
        ) from exc
    members = _domain_members(link.resolve() / "devices")
    if bdf not in members:
        raise GpuAllocationFailure(
            "iommu_membership_mismatch", f"GPU {bdf} is absent from its IOMMU group"
        )
    return group, members


def _reset_domain(path: Path, bdf: str) -> tuple[str, list[str]]:
    try:
        real = path.resolve(strict=True)
    except OSError as exc:
        raise GpuAllocationFailure(
            "reset_domain_missing", f"GPU {bdf} sysfs hierarchy is unavailable"
        ) from exc
    parent = real.parent
    while parent.name and not _BDF_RE.fullmatch(parent.name.lower()):
        if parent.parent == parent:
            break
        parent = parent.parent
    if not _BDF_RE.fullmatch(parent.name.lower()):
        raise GpuAllocationFailure(
            "reset_domain_missing", f"GPU {bdf} has no canonical upstream bridge"
        )
    bridge = canonical_bdf(parent.name)
    members = _domain_members(parent)
    if bdf not in members:
        members.append(bdf)
        members.sort()
    return f"sbr:{bridge}", members


def _run(
    command: list[str],
    *,
    timeout: int = 30,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> str:
    try:
        result = runner(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise GpuAllocationFailure(
            "inventory_command_failed", f"could not execute {' '.join(command)}"
        ) from exc
    if result.returncode != 0:
        raise GpuAllocationFailure(
            "inventory_command_failed",
            f"{' '.join(command)} failed with rc={result.returncode}",
            evidence={"stderr": (result.stderr or "")[-2000:]},
        )
    return result.stdout


_INVENTORY_QUERY = (
    "nvidia-smi",
    "--query-gpu=index,pci.bus_id,uuid,name,memory.total",
    "--format=csv,noheader,nounits",
)


def _inventory_row(line: str) -> dict[str, Any]:
    fields = [item.strip() for item in line.split(",", 4)]
    if len(fields) != 5:
        raise GpuAllocationFailure(
            "nvidia_inventory_invalid", "nvidia-smi returned a malformed GPU row"
        )
    index, bdf, uuid, model, vram = fields
    bdf = canonical_bdf(bdf)
    if uuid.startswith("GPU-"):
        uuid = f"GPU-{uuid[4:].lower()}"
    if not index.isdigit() or not _GPU_UUID_RE.fullmatch(uuid):
        raise GpuAllocationFailure(
            "nvidia_inventory_invalid",
            f"nvidia-smi returned invalid identity for {bdf}",
        )
    try:
        vram_mib = int(vram)
    except ValueError as exc:
        raise GpuAllocationFailure(
            "nvidia_inventory_invalid",
            f"nvidia-smi returned invalid VRAM for {bdf}",
        ) from exc
    return {
        "index": int(index),
        "bdf": bdf,
        "uuid": uuid,
        "model": model,
        "vram_mib": vram_mib,
    }


def _nvidia_inventory(
    *,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> list[dict[str, Any]]:
    output = _run([*_INVENTORY_QUERY], runner=runner)
    devices = [_inventory_row(line) for line in output.splitlines()]
    devices.sort(key=lambda item: str(item["bdf"]))
    if not devices:
        raise GpuAllocationFailure("gpu_inventory_empty", "no NVIDIA GPUs were found")
    return devices


def _attestation_certificate_identities(
    *,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> dict[str, str]:
    ordered_uuids = [
        item["uuid"]
        for item in sorted(
            _nvidia_inventory(runner=runner), key=lambda item: item["index"]
        )
    ]
    output = _run(
        [
            "chutes-nvevidence",
            "--name",
            "chutes-inventory",
            "--nonce",
            secrets.token_hex(32),
        ],
        timeout=180,
        runner=runner,
    )
    try:
        lines = [line for line in output.splitlines() if line.strip()]
        evidence = json.loads(lines[-1])
        if (
            not isinstance(evidence, list)
            or not evidence
            or len(evidence) != len(ordered_uuids)
        ):
            raise ValueError("evidence count differs from NVML UUID order")
        identities = {}
        for gpu_uuid, item in zip(ordered_uuids, evidence, strict=True):
            if not isinstance(item, dict) or not isinstance(
                item.get("certificate"), str
            ):
                raise ValueError("evidence certificate is missing")
            certificate = base64.b64decode(item["certificate"], validate=True)
            if not certificate:
                raise ValueError("evidence certificate is empty")
            identities[gpu_uuid] = hashlib.sha256(certificate).hexdigest()
    except (IndexError, ValueError, TypeError, json.JSONDecodeError) as exc:
        raise GpuAllocationFailure(
            "gpu_attestation_identity_invalid",
            "NVIDIA evidence payload has no exact per-device certificate identity",
        ) from exc
    if len(identities) != len(ordered_uuids):
        raise GpuAllocationFailure(
            "gpu_attestation_identity_invalid",
            "NVML UUIDs are not unique in NVIDIA evidence",
        )
    return identities


def _qemu_upstream_version(
    *,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> str:
    output = _run(["qemu-system-x86_64", "--version"], runner=runner)
    match = re.search(r"version\s+([0-9]+\.[0-9]+\.[0-9]+)", output)
    if not match:
        raise GpuAllocationFailure(
            "qemu_identity_unknown", "cannot parse installed QEMU upstream version"
        )
    return match.group(1)


def _select_profile(
    nvidia_devices: list[dict[str, Any]],
    profile_id: str | None,
    *,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> GpuTdxLaunchProfile:
    contract = load_gpu_tdx_launch_contract()
    if profile_id:
        try:
            return contract.by_id(profile_id)
        except ValueError as exc:
            raise GpuAllocationFailure("gpu_profile_unsupported", str(exc)) from exc
    models = get_gpu_models_from_lspci([item["bdf"] for item in nvidia_devices])
    model_names = set(models.values())
    qemu_version = _qemu_upstream_version(runner=runner)
    matches = [
        item
        for item in contract.profiles
        if item.model in model_names
        and item.gpu_count == len(nvidia_devices)
        and item.document["qemu"]["upstream_version"] == qemu_version
    ]
    if len(matches) != 1:
        raise GpuAllocationFailure(
            "gpu_profile_ambiguous",
            "actual GPU/QEMU inventory does not resolve one characterized signed profile",
            evidence={
                "models": sorted(model_names),
                "qemu_upstream_version": qemu_version,
                "matches": [item.profile_id for item in matches],
            },
        )
    return matches[0]


def _pci_device_id(
    bdf: str,
    *,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> str:
    output = _run(["lspci", "-Dnns", bdf], runner=runner)
    match = re.search(r"\[10de:([0-9a-fA-F]{4})\]", output)
    if not match:
        raise GpuAllocationFailure(
            "pci_identity_mismatch", f"GPU {bdf} is not an NVIDIA PCI function"
        )
    return match.group(1).lower()


def _nvlink_edges(
    nvidia_devices: list[dict[str, Any]],
    *,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> list[dict[str, Any]]:
    output = _run(["nvidia-smi", "topo", "-m"], runner=runner)
    by_index = {item["index"]: item["uuid"] for item in nvidia_devices}
    edges: list[dict[str, Any]] = []
    for line in output.splitlines():
        fields = line.split()
        match = re.fullmatch(r"GPU([0-9]+)", fields[0]) if fields else None
        if not match:
            continue
        source_index = int(match.group(1))
        if source_index not in by_index:
            continue
        for target_index in sorted(by_index):
            column = target_index + 1
            if column >= len(fields):
                continue
            link = re.fullmatch(r"NV([0-9]+)", fields[column])
            if not link or source_index >= target_index:
                continue
            source_uuid, target_uuid = sorted(
                (by_index[source_index], by_index[target_index])
            )
            edges.append(
                {
                    "source_uuid": source_uuid,
                    "target_uuid": target_uuid,
                    "link_count": int(link.group(1)),
                }
            )
    return sorted(
        edges,
        key=lambda item: (
            item["source_uuid"],
            item["target_uuid"],
            item["link_count"],
        ),
    )


def _fabrics(
    uuids: list[str],
    edges: list[dict[str, Any]],
    nvswitch_bdfs: list[str],
) -> list[dict[str, Any]]:
    expected_edges = len(uuids) * (len(uuids) - 1) // 2
    if len(edges) != expected_edges:
        raise GpuAllocationFailure(
            "gpu_fabric_disconnected",
            "whole-fabric profile requires a complete NVLink/NVSwitch GPU graph",
            evidence={
                "expected_edges": expected_edges,
                "observed_edges": len(edges),
            },
        )
    adjacency: dict[str, set[str]] = {uuid: set() for uuid in uuids}
    for edge in edges:
        adjacency[edge["source_uuid"]].add(edge["target_uuid"])
        adjacency[edge["target_uuid"]].add(edge["source_uuid"])
    components = []
    remaining = set(uuids)
    while remaining:
        root = min(remaining)
        stack = [root]
        component = set()
        while stack:
            item = stack.pop()
            if item in component:
                continue
            component.add(item)
            stack.extend(adjacency[item] - component)
        remaining -= component
        members = sorted(component)
        identity = {
            "gpu_uuids": members,
            "nvswitch_bdfs": nvswitch_bdfs,
        }
        components.append(
            {
                "fabric_id": canonical_sha256(identity),
                **identity,
            }
        )
    if len(components) != 1 or components[0]["gpu_uuids"] != sorted(uuids):
        raise GpuAllocationFailure(
            "gpu_fabric_disconnected",
            "whole-fabric allocation is split across disconnected components",
        )
    return components


# --- per-workload GPU inventory: the raw physical snapshot (raw facts, no profile selection) ---

_IDENTIFIER_TOKEN_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


def _nvidia_display_function_bdfs(sysfs: Path) -> list[str]:
    """Every NVIDIA display-class PCI function under ``sysfs`` (sorted canonical BDFs)."""

    return sorted(
        canonical_bdf(path.name)
        for path in sysfs.iterdir()
        if _BDF_RE.fullmatch(path.name.lower())
        and _sysfs_pci_hex(path, "vendor", 4) == "10de"
        and (_sysfs_pci_hex(path, "class", 6) or "").startswith("03")
    )


def _nvidia_nvswitch_bdfs(sysfs: Path) -> list[str]:
    """Every NVSwitch function (``10de:22a3``, LS10) under ``sysfs`` (sorted canonical BDFs)."""

    return sorted(
        canonical_bdf(path.name)
        for path in sysfs.iterdir()
        if _BDF_RE.fullmatch(path.name.lower())
        and _sysfs_pci_hex(path, "vendor", 4) == "10de"
        and _sysfs_pci_hex(path, "device", 4) == _PCI_DEVICE_NVSWITCH
    )


def _require_switch_flr_first(sysfs: Path, switch_bdfs: list[str]) -> None:
    """Step 0 for the NVSwitches an ``spt`` inventory resets (read-only, before any tool call).

    ``--reset-after-ppcie-mode-switch`` resets through sysfs, which takes the kernel's first listed
    ``reset_method``, so each switch must list ``flr`` first, as each guarded GPU must.
    """

    for bdf in switch_bdfs:
        reset_method = read_reset_method(bdf, sysfs_root=sysfs)
        if not flr_listed_first(reset_method):
            raise GpuAllocationFailure(
                "gpu_flr_required",
                f"NVSwitch {bdf} does not list flr first in its sysfs reset_method; "
                "the spt host inventory refuses before any GPU tool call or driver load",
                evidence={"bdf": bdf, "reset_method": reset_method},
            )


def _switch_ppcie_off(
    switch_bdfs: list[str],
    *,
    runner: Callable[..., subprocess.CompletedProcess],
) -> list[str]:
    """Step 1b of an ``spt`` inventory: Protected PCIe off on every NVSwitch; returns the switched.

    An spt host never passes its NVSwitches through, so nothing else resets the PPCIe mode a
    Protected-PCIe boot (or the board's previous owner) left on them. Each PPCIe-on switch gets the
    GPU path's arguments: ``--set-ppcie-mode=off --reset-after-ppcie-mode-switch`` (the tool resets
    through sysfs, never with ``--reset-with-sbr``, and fails unless the re-read mode is off). A
    failed query or switch fails the inventory. Each switch turned off is logged to stderr.
    """

    switched = []
    for bdf in switch_bdfs:
        if not _ppcie_mode_is_on(bdf, runner=runner):
            continue
        _run(
            [
                "nvidia-gpu-tools",
                "--set-ppcie-mode=off",
                "--reset-after-ppcie-mode-switch",
                f"--gpu-bdf={bdf}",
            ],
            timeout=180,
            runner=runner,
        )
        print(
            f"GPU inventory: NVSwitch {bdf} had Protected PCIe on; set it off with a "
            "sysfs reset (spt host)",
            file=sys.stderr,
        )
        switched.append(bdf)
    return switched


def _cc_mode_is_on(
    bdf: str,
    *,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> bool:
    """Query one GPU's CC mode through nvidia-gpu-tools (it logs to stderr)."""

    command = ["nvidia-gpu-tools", "--query-cc-mode", f"--gpu-bdf={bdf}"]
    try:
        result = runner(
            command, capture_output=True, text=True, timeout=60, check=False
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise GpuAllocationFailure(
            "inventory_command_failed", f"could not execute {' '.join(command)}"
        ) from exc
    if result.returncode != 0:
        raise GpuAllocationFailure(
            "inventory_command_failed",
            f"{' '.join(command)} failed with rc={result.returncode}",
            evidence={"stderr": (result.stderr or "")[-2000:]},
        )
    output = f"{result.stdout or ''}\n{result.stderr or ''}"
    return "CC mode is on" in output


def _ppcie_capable_device_id(device_id: str | None) -> bool:
    """Whether a PCI device id resolves only to ``supports_ppcie`` host profiles.

    nvidia-gpu-tools exits 1 on a PPCIe query for any non-Hopper GPU; unknown ids get no query.
    """

    if device_id is None:
        return False
    matching = [
        profile
        for profile in GPU_PROFILES.values()
        if profile.matches_device_id(device_id)
    ]
    return bool(matching) and all(profile.supports_ppcie for profile in matching)


def _ppcie_mode_is_on(
    bdf: str,
    *,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> bool:
    """Query one PPCIe-capable GPU's or NVSwitch's Protected-PCIe mode (the tool logs to stderr)."""

    command = ["nvidia-gpu-tools", "--query-ppcie-mode", f"--gpu-bdf={bdf}"]
    try:
        result = runner(
            command, capture_output=True, text=True, timeout=60, check=False
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise GpuAllocationFailure(
            "inventory_command_failed", f"could not execute {' '.join(command)}"
        ) from exc
    if result.returncode != 0:
        raise GpuAllocationFailure(
            "inventory_command_failed",
            f"{' '.join(command)} failed with rc={result.returncode}",
            evidence={"stderr": (result.stderr or "")[-2000:]},
        )
    output = f"{result.stdout or ''}\n{result.stderr or ''}"
    return "PPCIe mode is on" in output


def _flr_first_required_device_id(device_id: str | None) -> bool:
    """Whether any ``GPU_PROFILES`` entry matching a PCI device id requires ``flr`` first.

    An unknown id matches nothing; an unreadable id is refused by :func:`_require_flr_first`.
    """

    if device_id is None:
        return False
    return any(
        profile.inventory_requires_flr_first
        for profile in GPU_PROFILES.values()
        if profile.matches_device_id(device_id)
    )


def _require_flr_first(sysfs: Path, gpu_bdfs: list[str], *, every_gpu: bool) -> None:
    """Step 0 of the first inventory: the FLR-first guard (read-only sysfs, before any tool call).

    Each display function of an ``inventory_requires_flr_first`` profile (with ``every_gpu``, an SNP
    GPU host: every one) must list ``flr`` first in ``reset_method``, because the CC/PPCIe-off
    resets take the kernel's first listed method. An unreadable file or device id is refused.
    """

    for bdf in gpu_bdfs:
        if not every_gpu:
            device_id = _sysfs_pci_hex(sysfs / bdf, "device", 4)
            if device_id is None:
                raise GpuAllocationFailure(
                    "gpu_flr_required",
                    f"GPU {bdf}'s PCI device id cannot be read, so the FLR-first guard "
                    "cannot tell whether it applies; the host inventory refuses before any "
                    "GPU tool call or driver load",
                    evidence={"bdf": bdf, "pci_device_id": None},
                )
            if not _flr_first_required_device_id(device_id):
                continue
        reset_method = read_reset_method(bdf, sysfs_root=sysfs)
        if not flr_listed_first(reset_method):
            raise GpuAllocationFailure(
                "gpu_flr_required",
                f"GPU {bdf} does not list flr first in its sysfs reset_method; "
                "the host inventory refuses before any GPU tool call or driver load",
                evidence={"bdf": bdf, "reset_method": reset_method},
            )


_FABRIC_MANAGER_STOPPED_STATES = frozenset({"inactive", "failed", "unknown"})


def fabric_manager_active(
    *,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> bool:
    """Whether the host ``nvidia-fabricmanager`` unit is in any running state."""

    command = ["systemctl", "is-active", "nvidia-fabricmanager"]
    try:
        result = runner(
            command, capture_output=True, text=True, timeout=30, check=False
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise GpuAllocationFailure(
            "inventory_command_failed", f"could not execute {' '.join(command)}"
        ) from exc
    return (result.stdout or "").strip() not in _FABRIC_MANAGER_STOPPED_STATES


def _prepare_fabric_tenancy(
    fabric_tenancy: str,
    fabric_client: Any,
    *,
    runner: Callable[..., subprocess.CompletedProcess],
) -> list[dict[str, Any]] | None:
    """Step 1: the tenancy pre-checks, before any GPU tool call or driver load.

    ``spt``: Fabric Manager must not run. ``partitioned``: FM answers in Shared NVSwitch mode and
    every active partition is deactivated while the GPUs are driverless (FM User Guide p.68, p.74);
    the confirmed list is the table.
    """

    if fabric_tenancy == "spt":
        if fabric_manager_active(runner=runner):
            raise GpuAllocationFailure(
                "fabric_manager_unexpected",
                "an spt host runs no Fabric Manager, but nvidia-fabricmanager is running",
            )
        return None
    if fabric_client is None:
        from chutes.guest.gpu.fabric_partitions import FabricPartitionClient

        fabric_client = FabricPartitionClient()
    with fabric_client:
        partitions = fabric_client.wait_until_ready()
        for partition in [item for item in partitions if item["is_active"]]:
            partitions = fabric_client.deactivate(partition["partition_id"])
    still_active = [item["partition_id"] for item in partitions if item["is_active"]]
    if still_active:
        raise GpuAllocationFailure(
            "fabric_partition_deactivation_failed",
            "a fabric partition is still active after the boot's deactivation pass",
            evidence={"active_partition_ids": still_active},
        )
    return [
        {
            "partition_id": item["partition_id"],
            "physical_ids": list(item["physical_ids"]),
        }
        for item in sorted(partitions, key=lambda item: item["partition_id"])
    ]


def _behind_sudo(
    runner: Callable[..., subprocess.CompletedProcess],
) -> Callable[..., subprocess.CompletedProcess]:
    """``runner`` with ``sudo`` in front of every command. A tool in uninterruptible sleep doesn't end at
    its time limit and Python waits for the process it started: that is ``sudo``, which does end.
    """

    return lambda command, **options: runner(["sudo", *command], **options)


def _noting(
    runner: Callable[..., subprocess.CompletedProcess], lines: list[str]
) -> Callable[..., subprocess.CompletedProcess]:
    """``runner`` that adds the lines a command prints to ``lines``, also where it ends with an error."""

    def run(command, **options):
        result = runner(command, **options)
        failed = result.stderr if result.returncode else ""
        for output in (result.stdout, failed):
            lines.extend((output or "").splitlines(keepends=True))
        return result

    return run


@contextmanager
def _on_its_own(bdf: str, left_out: dict[str, str] | None):
    """What fails in here is this GPU's failure alone where ``left_out`` is given, else the host's."""

    try:
        yield
    except GpuAllocationFailure as exc:
        if left_out is None:
            raise
        left_out[bdf] = f"{exc.code}: {exc}"


def _leave_out(
    sysfs: Path, gpu_bdfs: list[str], left_out: dict[str, str] | None
) -> list[str]:
    """``gpu_bdfs`` without the GPUs in ``left_out``, which no driver holds or gets from here on.

    The host fails when no GPU remains, or when one can't be taken from its driver: the host driver
    isn't loaded or asked beside a GPU that may block it.
    """

    from chutes.guest.vfio import _sysfs_write

    if not left_out:
        return gpu_bdfs
    remaining = [bdf for bdf in gpu_bdfs if bdf not in left_out]
    if not remaining:
        raise GpuAllocationFailure(
            "gpu_inventory_empty", f"no GPU of this host can serve: {left_out}"
        )
    for bdf in gpu_bdfs:
        if bdf in remaining:
            continue
        driver, override = _driver(sysfs / bdf), sysfs / bdf / "driver_override"
        unbind = f"/sys/bus/pci/drivers/{driver}/unbind"
        done = _sysfs_write(str(override), "none", timeout=5) and (
            driver == "none" or _sysfs_write(unbind, bdf, timeout=10)
        )
        if not done:
            raise GpuAllocationFailure(
                "gpu_inventory_transition_failed",
                f"GPU {bdf} can't serve and can't be kept from its driver: {left_out[bdf]}",
            )
    return remaining


def prepare_nvidia_inventory_runtime(
    *,
    sysfs_root: str | Path = "/sys/bus/pci/devices",
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    fabric_tenancy: str | None = None,
    fabric_client: Any = None,
    flr_first_every_gpu: bool = False,
    kept_settings_path: str | Path | None = None,
    restore_ecc: bool = False,
    boot_id_path: str | Path = "/proc/sys/kernel/random/boot_id",
    left_out: dict[str, str] | None = None,
    gpus_at_start_path: str | Path = GPUS_AT_START,
) -> list[dict[str, Any]] | None:
    """Make idle GPUs host-readable for inventory, once per boot, before they are parked.

    Order: the FLR-first guard (:func:`_require_flr_first`; on an ``spt`` host also every NVSwitch,
    :func:`_require_switch_flr_first`), the tenancy pre-checks (:func:`_prepare_fabric_tenancy`),
    on an ``spt`` host PPCIe off on every NVSwitch (:func:`_switch_ppcie_off`), then the GPUs'
    CC/PPCIe off and NVML discovery. The host RM cannot attach a CC-on GPU, so a failed first read
    switches every idle GPU CC-off with an FLR and retries. With ``kept_settings_path``, the settings
    Hopper GPUs and NVSwitches keep across resets must equal that baseline
    (:mod:`~chutes.guest.gpu.kept_settings`), before any mode switch. ``restore_ecc`` names a host that
    puts ECC back: here where a guest left it off, once per boot and before the host driver is loaded
    (:func:`~chutes.guest.gpu.kept_settings.restore_ecc_at_start`), and in the reset after a lease. Of an
    :data:`~chutes.guest.gpu.kept_settings.ECC_ONLY_DEVICE_IDS` GPU the baseline has only the ECC mode, and
    each GPU is restored and checked on its own. Returns the confirmed Shared-NVSwitch partition table for
    ``partitioned``, else ``None``.

    ``left_out`` is for a host whose VMs have one GPU each and no NVSwitch. A GPU that fails NVIDIA's
    tool, isn't seen by the host driver, is listed by it with an error in place of a value or doesn't have
    ECC on gets its reason in there and no driver, and the inventory goes on with the others. Without it,
    one such GPU fails the inventory. A tool that never ends costs its GPU only its time limit, unless it
    still holds the GPU's kernel lock: then the GPU can't be kept from the host driver, whose start would
    hang there, and the host fails. Every GPU of the boot, left out or not, is noted in
    ``gpus_at_start_path`` (:func:`~chutes.guest.vfio.gpus_at_start`).
    """

    from chutes.guest.gpu import kept_settings

    if restore_ecc and kept_settings_path is None:
        raise ValueError("restore_ecc needs the baseline of the kept settings")

    if fabric_tenancy not in (None, "spt", "partitioned"):
        raise ValueError(f"unknown fabric tenancy {fabric_tenancy!r}")
    sysfs = Path(sysfs_root)
    try:
        gpu_bdfs = _nvidia_display_function_bdfs(sysfs)
    except OSError as exc:
        raise GpuAllocationFailure(
            "gpu_inventory_transition_failed",
            "cannot enumerate NVIDIA PCI functions for host inventory",
        ) from exc
    if not gpu_bdfs:
        raise GpuAllocationFailure(
            "gpu_inventory_empty", "no NVIDIA display functions were found"
        )
    if left_out is not None:
        runner = _behind_sudo(runner)
        note_gpus_at_start(gpu_bdfs, gpus_at_start_path)
    _require_flr_first(sysfs, gpu_bdfs, every_gpu=flr_first_every_gpu)
    try:
        switch_bdfs = _nvidia_nvswitch_bdfs(sysfs) if fabric_tenancy == "spt" else []
    except OSError as exc:
        raise GpuAllocationFailure(
            "gpu_inventory_transition_failed",
            "cannot enumerate NVSwitch PCI functions for host inventory",
        ) from exc
    _require_switch_flr_first(sysfs, switch_bdfs)
    kept = (
        _kept_settings(sysfs, gpu_bdfs, runner=runner)
        if kept_settings_path is not None
        else {}
    )
    table = (
        _prepare_fabric_tenancy(fabric_tenancy, fabric_client, runner=runner)
        if fabric_tenancy is not None
        else None
    )
    _switch_ppcie_off(switch_bdfs, runner=runner)
    # The host RM cannot attach a CC-on function and NVML silently omits it, so switch CC off first
    # (FLR, never SBR).
    for bdf in gpu_bdfs:
        with _on_its_own(bdf, left_out):
            if _cc_mode_is_on(bdf, runner=runner):
                _run(
                    [
                        "nvidia-gpu-tools",
                        "--set-cc-mode=off",
                        "--reset-after-cc-mode-switch",
                        f"--gpu-bdf={bdf}",
                    ],
                    timeout=180,
                    runner=runner,
                )
            # Same for PPCIe mode (Hopper only), reset with the kernel's first listed method, never SBR.
            if _ppcie_capable_device_id(
                _sysfs_pci_hex(sysfs / bdf, "device", 4)
            ) and _ppcie_mode_is_on(bdf, runner=runner):
                _run(
                    [
                        "nvidia-gpu-tools",
                        "--set-ppcie-mode=off",
                        "--reset-after-ppcie-mode-switch",
                        f"--gpu-bdf={bdf}",
                    ],
                    timeout=180,
                    runner=runner,
                )
    if restore_ecc:
        _restore_ecc_at_start(
            sysfs, gpu_bdfs, kept, kept_settings_path, boot_id_path, runner=runner
        )
    # With the confidential mode off, and before the driver holds the GPU.
    ecc = {}
    for bdf in gpu_bdfs if restore_ecc else ():
        if bdf in (left_out or {}) or not _ecc_only_device_id(
            _sysfs_pci_hex(sysfs / bdf, "device", 4)
        ):
            continue
        with _on_its_own(bdf, left_out):
            ecc[bdf] = kept_settings.ecc_at_start(
                bdf,
                kept_settings_path,
                boot_id=_kernel_boot_id(boot_id_path),
                idle=_driver(sysfs / bdf) == "none",
                runner=runner,
            )
    gpu_bdfs = _leave_out(sysfs, gpu_bdfs, left_out)
    _run(["modprobe", "nvidia"], runner=runner)
    _run(["udevadm", "settle", "--timeout=30"], runner=runner)
    # NVML must cover every display function sysfs shows, or the fallback transition runs.
    try:
        observed_bdfs = (
            _nvml_display_function_bdfs(runner=runner)
            if left_out is None
            else _seen_by_driver(gpu_bdfs, left_out, runner=runner)
        )
    except GpuAllocationFailure:
        observed_bdfs = []
    gpu_bdfs = _leave_out(sysfs, gpu_bdfs, left_out)
    if observed_bdfs == gpu_bdfs:
        _check_first_inventory_settings(
            kept, kept_settings_path, ecc, left_out, runner=runner
        )
        _leave_out(sysfs, gpu_bdfs, left_out)
        return table

    for bdf in gpu_bdfs:
        if left_out is not None and bdf in observed_bdfs:
            continue
        with _on_its_own(bdf, left_out):
            _run(
                [
                    "nvidia-gpu-tools",
                    "--set-cc-mode=off",
                    "--reset-after-cc-mode-switch",
                    f"--gpu-bdf={bdf}",
                ],
                timeout=180,
                runner=runner,
            )
    gpu_bdfs = _leave_out(sysfs, gpu_bdfs, left_out)
    _run(["udevadm", "settle", "--timeout=30"], runner=runner)
    _run(["modprobe", "nvidia"], runner=runner)
    _run(["udevadm", "settle", "--timeout=30"], runner=runner)
    if left_out is not None:
        seen = _seen_by_driver(gpu_bdfs, left_out, runner=runner)
        for bdf in sorted({*gpu_bdfs} - {*seen, *left_out}):
            left_out[bdf] = "gpu_inventory_partial: the host driver doesn't see it"
        gpu_bdfs = _leave_out(sysfs, gpu_bdfs, left_out)
    observed_bdfs = _nvml_display_function_bdfs(runner=runner)
    if observed_bdfs != gpu_bdfs:
        raise GpuAllocationFailure(
            "gpu_inventory_partial",
            "NVML inventory does not cover every NVIDIA display function "
            "after CC-off recovery",
            evidence={"expected_bdfs": gpu_bdfs, "observed_bdfs": observed_bdfs},
        )
    _check_first_inventory_settings(
        kept, kept_settings_path, ecc, left_out, runner=runner
    )
    _leave_out(sysfs, gpu_bdfs, left_out)
    return table


def _ecc_only_device_id(device_id: str | None) -> bool:
    """Whether ECC is the only kept setting that the baseline has of this kind of GPU."""

    from chutes.guest.gpu.kept_settings import ECC_ONLY_DEVICE_IDS

    return (device_id or "").lower() in ECC_ONLY_DEVICE_IDS


def _kept_settings(
    sysfs: Path,
    gpu_bdfs: list[str],
    *,
    runner: Callable[..., subprocess.CompletedProcess],
) -> dict[str, dict[str, str]]:
    """The kept settings of the host's Hopper GPUs and their NVSwitches; none for other GPUs."""

    from chutes.guest.gpu import kept_settings

    hopper = [
        bdf
        for bdf in gpu_bdfs
        if _ppcie_capable_device_id(_sysfs_pci_hex(sysfs / bdf, "device", 4))
    ]
    if not hopper:
        return {}
    return {
        bdf: kept_settings.read_knobs(bdf, runner=runner)
        for bdf in [*hopper, *_nvidia_nvswitch_bdfs(sysfs)]
    }


def _restore_ecc_at_start(
    sysfs: Path,
    gpu_bdfs: list[str],
    kept: dict[str, dict[str, str]],
    path: str | Path,
    boot_id_path: str | Path,
    *,
    runner: Callable[..., subprocess.CompletedProcess],
) -> None:
    """ECC back on before the host driver meets the GPUs; not once a driver holds one of them.

    Fails for the rest of a boot in which ECC was written and did not read on.
    """

    from chutes.guest.gpu import kept_settings

    hopper = [bdf for bdf in gpu_bdfs if bdf in kept]
    if not hopper:
        return
    kept_settings.restore_ecc_at_start(
        kept,
        hopper,
        path,
        boot_id=_kernel_boot_id(boot_id_path),
        idle=all(_driver(sysfs / bdf) == "none" for bdf in kept),
        runner=runner,
    )


def _check_first_inventory_settings(
    kept: dict[str, dict[str, str]],
    path: str | Path | None,
    ecc: dict[str, bool | None],
    left_out: dict[str, str] | None,
    *,
    runner: Callable[..., subprocess.CompletedProcess],
) -> None:
    """Compare the settings read before the mode switches, with what the host driver shows now, and
    ``ecc``, the mode NVIDIA's tool read of each GPU of which the baseline has only that: these each
    on its own. Where ``left_out`` is given and the driver's answer for all fails, each is asked alone,
    unless that answer already shows it with an error.
    """

    from chutes.guest.gpu import kept_settings

    if not (kept or ecc) or path is None:
        return
    lines: list[str] = []
    view = None
    try:
        view = kept_settings.read_driver_view(runner=_noting(runner, lines))
    except GpuAllocationFailure as exc:
        if kept or left_out is None:
            raise
        LOG.warning("each GPU is asked for its ECC alone: %s: %r", exc, lines)
    if kept:
        current = {bdf: {**knobs, **view.get(bdf, {})} for bdf, knobs in kept.items()}
        kept_settings.check(current, path, first_inventory=True)
    for bdf, on in ecc.items():
        if bdf not in (left_out or {}):
            with _on_its_own(bdf, left_out):
                shown = view
                if shown is None:
                    if own := _lines_of(bdf, lines, ecc):
                        listed = kept_settings.driver_view(own).get(bdf, {})
                        kept_settings.check_ecc(bdf, None, listed, path)
                    shown = kept_settings.read_driver_view(bdf, runner=runner)
                kept_settings.check_ecc(bdf, on, shown.get(bdf, {}), path)


def _nvml_display_function_bdfs(
    *,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> list[str]:
    """The sorted canonical BDFs NVML currently enumerates."""

    return sorted(item["bdf"] for item in _nvidia_inventory(runner=runner))


def _listed_in_full(lines: list[str]) -> list[str]:
    """The GPUs in ``nvidia-smi``'s rows; none unless each value of each row is one and no row is cut."""

    try:
        devices = [_inventory_row(line) for line in lines]
        for device in devices:
            _raw_gpu_identifier(device["model"])
    except GpuAllocationFailure:
        return []
    cut = not "".join(lines).endswith("\n")
    if cut or any(item["vram_mib"] < 1 for item in devices):
        return []
    return sorted(item["bdf"] for item in devices)


def _lines_of(bdf: str, lines: list[str], gpu_bdfs: Iterable[str]) -> list[str]:
    """What ``nvidia-smi`` says of one GPU: each line with its address, else each row without the address of
    any GPU. No line where the driver doesn't list it."""

    return [line for line in lines if bdf in line.lower()] or [
        line
        for line in lines
        if line.count(",") > 3 and not any(gpu in line.lower() for gpu in gpu_bdfs)
    ]


def _seen_by_driver(
    gpu_bdfs: list[str],
    left_out: dict[str, str],
    *,
    runner: Callable[..., subprocess.CompletedProcess],
) -> list[str]:
    """The GPUs that the host driver answers for in full. Where the answer for all at once isn't whole,
    each is asked alone: one that the driver can't open makes ``nvidia-smi`` fail for all of them. One that
    an answer shows with an error gets what it shows as the reason in ``left_out``. The answer for all counts
    in this too: a GPU with an error in it isn't asked again.
    """

    def ask(*options: str) -> tuple[list[str], bool]:
        lines: list[str] = []
        try:
            _run([*_INVENTORY_QUERY, *options], runner=_noting(runner, lines))
        except GpuAllocationFailure:
            return lines, False
        return lines, True

    lines, ended = ask()
    if ended and _listed_in_full(lines) == gpu_bdfs:
        return gpu_bdfs
    LOG.warning("each GPU is asked alone, the answer for all isn't whole: %r", lines)
    seen = []
    for bdf in gpu_bdfs:
        own = _lines_of(bdf, lines, gpu_bdfs)
        if not own or _listed_in_full(own) == [bdf]:
            own, ended = ask(f"--id={bdf}")
            if not _lines_of(bdf, own, gpu_bdfs):
                continue
            if ended and _listed_in_full(own) == [bdf]:
                seen.append(bdf)
                continue
        listed = f"the host driver lists it as {''.join(own).strip()[:300]!r}"
        left_out[bdf] = f"nvidia_inventory_invalid: {listed}"
    return seen


PARKED_GPU_DRIVER = "vfio-pci"
PARK_SETTLE_SECS = 30


def parked_gpu_bdfs(*, sysfs_root: str | Path = "/sys/bus/pci/devices") -> list[str]:
    """NVIDIA display functions currently bound to vfio-pci (with no lease, the parked idle set)."""

    sysfs = Path(sysfs_root)
    try:
        bdfs = _nvidia_display_function_bdfs(sysfs)
    except OSError as exc:
        raise GpuAllocationFailure(
            "gpu_static_topology_drift", "cannot enumerate live PCI devices"
        ) from exc
    return [bdf for bdf in bdfs if _driver(sysfs / bdf) == PARKED_GPU_DRIVER]


def legacy_parked_functions(
    *, sysfs_root: str | Path = "/sys/bus/pci/devices"
) -> list[str]:
    """NVIDIA GPU and NVSwitch functions currently bound to vfio-pci (sorted canonical BDFs).

    Whole-fabric discovery and claims refuse while this is non-empty, so no host NVIDIA driver meets
    a function reset in this boot.
    """

    sysfs = Path(sysfs_root)
    gpus = parked_gpu_bdfs(sysfs_root=sysfs)
    try:
        switches = [
            canonical_bdf(path.name)
            for path in sysfs.iterdir()
            if _BDF_RE.fullmatch(path.name.lower())
            and _sysfs_pci_hex(path, "vendor", 4) == "10de"
            and _sysfs_pci_hex(path, "device", 4) == _PCI_DEVICE_NVSWITCH
        ]
    except OSError as exc:
        raise GpuAllocationFailure(
            "gpu_static_topology_drift", "cannot enumerate live PCI devices"
        ) from exc
    return sorted(
        {
            *gpus,
            *(bdf for bdf in switches if _driver(sysfs / bdf) == PARKED_GPU_DRIVER),
        }
    )


def _kernel_boot_id(path: str | Path) -> str:
    """The kernel boot id, normalized as the host agent reads it."""

    try:
        value = Path(path).read_text(encoding="ascii").strip().lower()
        return str(UUID(value))
    except (OSError, ValueError) as exc:
        raise GpuAllocationFailure(
            "host_boot_id_unavailable", "kernel boot_id is unavailable or malformed"
        ) from exc


def park_idle_gpu_cohort(
    snapshot: dict[str, Any],
    *,
    sysfs_root: str | Path = "/sys/bus/pci/devices",
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    settle_seconds: float = PARK_SETTLE_SECS,
    park_nvswitches: bool = False,
) -> dict[str, Any]:
    """Park every GPU of a fresh snapshot on vfio-pci and record that restore target.

    ``park_nvswitches`` (an ``spt`` host, whose guests never hold a switch) parks the NVSwitches too,
    so that the host's NVIDIA driver serves no device a guest's GPU is linked to.

    The host RM meets a GPU only once per boot (the discovery NVML pass): handing a GPU a guest ran
    on back to it can reset the host (RTX PRO 6000). The rewrite re-derives the topology fingerprint
    with :func:`snapshot_topology_fingerprint`.
    """

    from chutes.guest.vfio import _get_bound_driver, _sysfs_write

    devices = snapshot.get("devices")
    if not isinstance(devices, list) or not devices:
        raise GpuAllocationFailure(
            "gpu_park_failed", "snapshot has no GPU devices to park"
        )
    _run(["modprobe", "vfio-pci"], runner=runner)
    sysfs = Path(sysfs_root)
    parked_bdfs = [device["physical_bdf"] for device in devices]
    if park_nvswitches:
        parked_bdfs += [switch["bdf"] for switch in snapshot.get("nvswitches") or []]
    for bdf in parked_bdfs:
        driver = _get_bound_driver(bdf)
        if driver == PARKED_GPU_DRIVER:
            continue
        if not _sysfs_write(
            str(sysfs / bdf / "driver_override"), PARKED_GPU_DRIVER, timeout=5
        ):
            raise GpuAllocationFailure(
                "gpu_park_failed",
                f"could not set the vfio-pci driver override for GPU {bdf}",
            )
        if driver and not _sysfs_write(
            f"/sys/bus/pci/drivers/{driver}/unbind", bdf, timeout=10
        ):
            raise GpuAllocationFailure(
                "gpu_park_failed", f"could not unbind GPU {bdf} from {driver}"
            )
        if not _sysfs_write("/sys/bus/pci/drivers_probe", bdf, timeout=10):
            raise GpuAllocationFailure(
                "gpu_park_failed", f"could not probe GPU {bdf} onto vfio-pci"
            )
    deadline = time.monotonic() + settle_seconds
    pending = parked_bdfs
    while True:
        pending = [
            bdf for bdf in pending if _get_bound_driver(bdf) != PARKED_GPU_DRIVER
        ]
        if not pending or time.monotonic() >= deadline:
            break
        time.sleep(1)
    if pending:
        raise GpuAllocationFailure(
            "gpu_park_failed",
            "GPU(s) did not bind to vfio-pci for the parked GPU set",
            evidence={"pending": pending},
        )
    for device in devices:
        device["original_driver"] = PARKED_GPU_DRIVER
    snapshot["topology_fingerprint"] = snapshot_topology_fingerprint(snapshot)
    return snapshot


def _static_gpu_facts(path: Path, bdf: str) -> dict[str, Any]:
    vendor_id = _sysfs_pci_hex(path, "vendor", 4)
    device_id = _sysfs_pci_hex(path, "device", 4)
    pci_class = _sysfs_pci_hex(path, "class", 6)
    if vendor_id is None or device_id is None or pci_class is None:
        raise GpuAllocationFailure(
            "gpu_static_topology_drift",
            f"GPU {bdf} has no canonical driverless PCI identity",
        )
    iommu_group, iommu_members = _iommu(path, bdf)
    reset_domain, reset_members = _reset_domain(path, bdf)
    upstream_bridge, upstream_members = _upstream_bridge(path, bdf)
    try:
        numa_node = int(_read(path / "numa_node"))
    except ValueError as exc:
        raise GpuAllocationFailure(
            "gpu_static_topology_drift", f"GPU {bdf} NUMA node is invalid"
        ) from exc
    return {
        "physical_bdf": bdf,
        "pci_class": pci_class,
        "pci_vendor_id": vendor_id,
        "pci_device_id": device_id,
        "iommu_group": iommu_group,
        "iommu_members": iommu_members,
        "reset_domain": reset_domain,
        "reset_members": reset_members,
        "upstream_bridge": upstream_bridge,
        "upstream_members": upstream_members,
        "numa_node": numa_node,
        "driver": _driver(path),
    }


def verify_physical_snapshot_static(
    snapshot: dict[str, Any],
    *,
    vfio_owned_bdfs: set[str] | None = None,
    sysfs_root: str | Path = "/sys/bus/pci/devices",
    quarantined_bdfs: set[str] | None = None,
) -> dict[str, Any]:
    """Verify driverless PCI/domain facts against one durable GPU inventory snapshot.

    NVML cannot see a GPU bound to vfio-pci, so this re-reads only what sysfs shows (identity, NUMA,
    IOMMU/reset/upstream domains, NVSwitch placement, driver custody); UUID, VRAM, driver version
    and NVLink facts are refreshed only by :func:`discover_physical_snapshot`.

    ``quarantined_bdfs`` is for a host whose VMs have one GPU each and no NVSwitch: these GPUs may be
    gone or without their driver, and a GPU that the snapshot doesn't have was left out of it. Nobody
    gets either kind, and the others are verified as always.
    """

    if not isinstance(snapshot, dict) or any(
        not isinstance(snapshot.get(field), list)
        for field in ("devices", "nvswitches", "fabric_components")
    ):
        raise GpuAllocationFailure(
            "gpu_static_topology_drift", "durable GPU snapshot is non-canonical"
        )
    owned = {canonical_bdf(item) for item in (vfio_owned_bdfs or set())}
    sysfs = Path(sysfs_root)
    try:
        entries = list(sysfs.iterdir())
    except OSError as exc:
        raise GpuAllocationFailure(
            "gpu_static_topology_drift", "cannot enumerate live PCI devices"
        ) from exc

    observed_gpu_bdfs = sorted(
        canonical_bdf(path.name)
        for path in entries
        if _BDF_RE.fullmatch(path.name.lower())
        and _sysfs_pci_hex(path, "vendor", 4) == "10de"
        and (_sysfs_pci_hex(path, "class", 6) or "").startswith("03")
    )
    expected_devices = sorted(
        snapshot["devices"], key=lambda item: str(item.get("physical_bdf"))
    )
    if quarantined_bdfs is not None:
        expected_devices = [
            item
            for item in expected_devices
            if item.get("physical_bdf") not in quarantined_bdfs
        ]
        reported = {item.get("physical_bdf") for item in expected_devices}
        observed_gpu_bdfs = [bdf for bdf in observed_gpu_bdfs if bdf in reported]
    expected_gpu_bdfs = [item.get("physical_bdf") for item in expected_devices]
    if observed_gpu_bdfs != expected_gpu_bdfs:
        raise GpuAllocationFailure(
            "gpu_static_topology_drift",
            "driverless NVIDIA GPU function set differs from the durable snapshot",
            evidence={
                "expected_gpu_bdfs": expected_gpu_bdfs,
                "observed_gpu_bdfs": observed_gpu_bdfs,
            },
        )

    devices = []
    for prior in expected_devices:
        bdf = prior["physical_bdf"]
        observed = _static_gpu_facts(sysfs / bdf, bdf)
        expected = {
            "physical_bdf": bdf,
            "pci_vendor_id": prior["pci_vendor_id"],
            "pci_device_id": prior["pci_device_id"],
            "iommu_group": prior["iommu_group"],
            "iommu_members": prior["iommu_members"],
            "reset_domain": prior["reset_domain"],
            "reset_members": prior["reset_members"],
            "upstream_bridge": prior["upstream_bridge"],
            "upstream_members": prior["upstream_members"],
            "numa_node": prior["numa_node"],
        }
        observed_static = {key: observed[key] for key in expected}
        if observed_static != expected:
            raise GpuAllocationFailure(
                "gpu_static_topology_drift",
                f"GPU {bdf} driverless PCI/domain facts changed",
                evidence={"expected": expected, "observed": observed_static},
            )
        allowed_drivers = {prior["original_driver"]}
        if bdf in owned:
            allowed_drivers.add("vfio-pci")
        if observed["driver"] not in allowed_drivers:
            raise GpuAllocationFailure(
                "gpu_static_topology_drift",
                f"GPU {bdf} driver custody changed to {observed['driver']}",
            )
        devices.append(observed)

    observed_switch_bdfs = sorted(canonical_bdf(item) for item in detect_nvswitches())
    expected_switches = sorted(snapshot["nvswitches"], key=lambda item: item["bdf"])
    if observed_switch_bdfs != [item["bdf"] for item in expected_switches]:
        raise GpuAllocationFailure(
            "gpu_static_topology_drift",
            "driverless NVSwitch function set differs from the durable snapshot",
        )
    nvswitches = []
    for prior in expected_switches:
        bdf = prior["bdf"]
        path = sysfs / bdf
        iommu_group, _ = _iommu(path, bdf)
        reset_domain, _ = _reset_domain(path, bdf)
        upstream_bridge, _ = _upstream_bridge(path, bdf)
        observed = {
            "bdf": bdf,
            "iommu_group": iommu_group,
            "reset_domain": reset_domain,
            "upstream_bridge": upstream_bridge,
        }
        if observed != prior:
            raise GpuAllocationFailure(
                "gpu_static_topology_drift",
                f"NVSwitch {bdf} driverless PCI/domain facts changed",
            )
        nvswitches.append(observed)

    ancillary = []
    for prior in sorted(
        snapshot.get("ancillary_devices") or [], key=lambda x: x["bdf"]
    ):
        bdf = prior["bdf"]
        path = sysfs / bdf
        pci_class = _sysfs_pci_hex(path, "class", 6)
        vendor_id = _sysfs_pci_hex(path, "vendor", 4)
        device_id = _sysfs_pci_hex(path, "device", 4)
        iommu_group, _ = _iommu(path, bdf)
        reset_domain, _ = _reset_domain(path, bdf)
        upstream_bridge, _ = _upstream_bridge(path, bdf)
        observed = {
            "bdf": bdf,
            "kind": "bridge" if (pci_class or "").startswith("0604") else "endpoint",
            "pci_class": pci_class,
            "pci_vendor_id": vendor_id,
            "pci_device_id": device_id,
            "original_driver": prior["original_driver"],
            "iommu_group": iommu_group,
            "reset_domain": reset_domain,
            "upstream_bridge": upstream_bridge,
        }
        if observed != prior:
            raise GpuAllocationFailure(
                "gpu_static_topology_drift",
                f"ancillary PCI function {bdf} driverless facts changed",
            )
        live_driver = _driver(path)
        allowed_drivers = {prior["original_driver"]}
        if bdf in owned and prior["kind"] == "endpoint":
            allowed_drivers.add("vfio-pci")
        if live_driver not in allowed_drivers:
            raise GpuAllocationFailure(
                "gpu_static_topology_drift",
                f"ancillary PCI function {bdf} driver custody changed to {live_driver}",
            )
        ancillary.append(observed)

    result: dict[str, Any] = {
        "devices": devices,
        "nvswitches": nvswitches,
        "fabric_components": snapshot["fabric_components"],
        "topology_fingerprint": snapshot.get("topology_fingerprint"),
    }
    if ancillary:
        result["ancillary_devices"] = ancillary
    for key in ("fabric_tenancy", "fabric_partitions"):
        if key in snapshot:
            result[key] = snapshot[key]
    return result


def _nvidia_driver_version(
    *,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> str:
    output = _run(
        [
            "nvidia-smi",
            "--query-gpu=driver_version",
            "--format=csv,noheader",
        ],
        runner=runner,
    )
    versions = sorted({line.strip() for line in output.splitlines() if line.strip()})
    if len(versions) != 1 or not re.fullmatch(r"[A-Za-z0-9_.+-]{1,128}", versions[0]):
        raise GpuAllocationFailure(
            "nvidia_inventory_invalid",
            "nvidia-smi did not report one canonical driver version",
        )
    return versions[0]


def _raw_gpu_identifier(model: str) -> str:
    """Normalized model tag: tokens after the vendor up to the first numbered one.

    "NVIDIA B200" -> "b200"; "NVIDIA RTX PRO 6000 Blackwell Server Edition" -> "rtxpro6000".
    """

    tokens = [token.lower() for token in model.split() if token]
    if tokens and tokens[0] == "nvidia":
        tokens = tokens[1:]
    kept: list[str] = []
    for token in tokens:
        kept.append(token)
        if any(character.isdigit() for character in token):
            break
    identifier = "".join(kept)
    if not _IDENTIFIER_TOKEN_RE.fullmatch(identifier):
        raise GpuAllocationFailure(
            "gpu_identifier_invalid",
            f"GPU model {model!r} yields no canonical identifier",
        )
    return identifier


def _endpoint_members(bridge: Path, bdf: str) -> list[str]:
    """Every leaf PCI function beneath one bridge (the SBR blast surface)."""

    members: set[str] = set()
    stack = [bridge]
    while stack:
        node = stack.pop()
        try:
            children = [
                child
                for child in node.iterdir()
                if _BDF_RE.fullmatch(child.name.lower()) and child.is_dir()
            ]
        except OSError as exc:
            raise GpuAllocationFailure(
                "sysfs_inventory_incomplete",
                f"cannot enumerate upstream PCI domain below {bridge}",
            ) from exc
        stack.extend(children)
        if node is not bridge and not children:
            members.add(canonical_bdf(node.name))
    if bdf not in members:
        members.add(bdf)
    return sorted(members)


def _upstream_bridge(path: Path, bdf: str) -> tuple[str, list[str]]:
    """The endpoint's immediate upstream PCI/SBR bridge and its leaf endpoints.

    Not the root-port subtree: on switched PCIe hosts that would fold unrelated ports into one
    domain.
    """

    try:
        real = path.resolve(strict=True)
    except OSError as exc:
        raise GpuAllocationFailure(
            "upstream_bridge_missing", f"GPU {bdf} sysfs hierarchy is unavailable"
        ) from exc
    bridge_path = real.parent
    if not _BDF_RE.fullmatch(bridge_path.name.lower()):
        raise GpuAllocationFailure(
            "upstream_bridge_missing", f"GPU {bdf} has no upstream PCI bridge"
        )
    bridge = canonical_bdf(bridge_path.name)
    return f"pcie:{bridge}", _endpoint_members(bridge_path, bdf)


def _fabric_components(
    uuids: list[str],
    edges: list[dict[str, Any]],
    nvswitch_bdfs: list[str],
) -> list[dict[str, Any]]:
    """Connected components over NVLink edges; PCIe-only GPUs are singletons.

    NVSwitches with more than one component are ambiguous, so discovery refuses.
    """

    adjacency: dict[str, set[str]] = {uuid: set() for uuid in uuids}
    for edge in edges:
        source = edge["source_uuid"]
        target = edge["target_uuid"]
        if source not in adjacency or target not in adjacency:
            raise GpuAllocationFailure(
                "gpu_fabric_ambiguous",
                "NVLink edge references a GPU outside the observed inventory",
            )
        adjacency[source].add(target)
        adjacency[target].add(source)
    components: list[list[str]] = []
    remaining = set(uuids)
    while remaining:
        root = min(remaining)
        stack = [root]
        component: set[str] = set()
        while stack:
            item = stack.pop()
            if item in component:
                continue
            component.add(item)
            stack.extend(adjacency[item] - component)
        remaining -= component
        components.append(sorted(component))
    if nvswitch_bdfs and len(components) != 1:
        raise GpuAllocationFailure(
            "gpu_fabric_ambiguous",
            "NVSwitches cannot be attributed across multiple NVLink components",
        )
    documents = []
    for members in components:
        switches = sorted(nvswitch_bdfs) if nvswitch_bdfs else []
        identity = {"gpu_uuids": members, "nvswitch_bdfs": switches}
        documents.append({"fabric_id": canonical_sha256(identity), **identity})
    return sorted(documents, key=lambda item: str(item["fabric_id"]))


def _sysfs_pci_hex(path: Path, name: str, width: int) -> str | None:
    try:
        raw = (path / name).read_text(encoding="ascii").strip()
    except OSError:
        return None
    if not raw.startswith("0x"):
        return None
    value = raw[2:].lower().rjust(width, "0")
    if len(value) != width or any(ch not in "0123456789abcdef" for ch in value):
        return None
    return value


def _discover_ancillary_devices(
    sysfs: Path,
    devices: list[dict[str, Any]],
    nvswitches: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Raw facts for every domain member that is neither a GPU nor an NVSwitch (siblings, bridges).

    ``bridge`` (class 0604xx) is tracked only; parking an ``endpoint`` is the validator's decision.
    Domain identity comes from sysfs, else from the listing that referenced the member.
    """

    known = {item["physical_bdf"] for item in devices} | {
        item["bdf"] for item in nvswitches
    }
    referenced: dict[str, dict[str, Any]] = {}
    axes = (
        ("iommu_group", "iommu_members"),
        ("reset_domain", "reset_members"),
        ("upstream_bridge", "upstream_members"),
    )
    for device in devices:
        for id_field, members_field in axes:
            for member in device[members_field]:
                if member in known:
                    continue
                entry = referenced.setdefault(member, {})
                existing = entry.get(id_field)
                if existing is not None and existing != device[id_field]:
                    raise GpuAllocationFailure(
                        "gpu_ancillary_domain_ambiguous",
                        f"ancillary PCI function {member} is listed under two "
                        f"different {id_field} identities",
                    )
                entry[id_field] = device[id_field]
    ancillary = []
    for bdf in sorted(referenced):
        path = sysfs / bdf
        if not path.is_dir():
            raise GpuAllocationFailure(
                "gpu_ancillary_missing",
                f"ancillary PCI function {bdf} is a domain member but absent "
                "from sysfs",
            )
        pci_class = _sysfs_pci_hex(path, "class", 6)
        vendor_id = _sysfs_pci_hex(path, "vendor", 4)
        device_id = _sysfs_pci_hex(path, "device", 4)
        if pci_class is None or vendor_id is None or device_id is None:
            raise GpuAllocationFailure(
                "gpu_ancillary_identity_invalid",
                f"ancillary PCI function {bdf} has no canonical class/vendor/"
                "device identity",
            )
        listed = referenced[bdf]
        try:
            iommu_group: int | None
            iommu_group, _ = _iommu(path, bdf)
        except GpuAllocationFailure:
            iommu_group = listed.get("iommu_group")
        try:
            reset_domain, _ = _reset_domain(path, bdf)
        except GpuAllocationFailure:
            reset_domain = listed.get("reset_domain")
        try:
            upstream_bridge, _ = _upstream_bridge(path, bdf)
        except GpuAllocationFailure:
            upstream_bridge = listed.get("upstream_bridge")
        # Where the member was listed, its own domain identity must be the listing domain.
        for id_field in ("iommu_group", "reset_domain", "upstream_bridge"):
            observed = {
                "iommu_group": iommu_group,
                "reset_domain": reset_domain,
                "upstream_bridge": upstream_bridge,
            }[id_field]
            if id_field in listed and observed != listed[id_field]:
                observed = listed[id_field]
            if id_field == "iommu_group":
                iommu_group = observed
            elif id_field == "reset_domain":
                reset_domain = observed
            else:
                upstream_bridge = observed
        if iommu_group is None or reset_domain is None or upstream_bridge is None:
            raise GpuAllocationFailure(
                "gpu_ancillary_domain_invalid",
                f"ancillary PCI function {bdf} has no resolvable domain identity",
            )
        ancillary.append(
            {
                "bdf": bdf,
                "kind": "bridge" if pci_class.startswith("0604") else "endpoint",
                "pci_class": pci_class,
                "pci_vendor_id": vendor_id,
                "pci_device_id": device_id,
                "original_driver": _driver(path),
                "iommu_group": int(iommu_group),
                "reset_domain": str(reset_domain),
                "upstream_bridge": str(upstream_bridge),
            }
        )
    return ancillary


_SMI_GPU_SECTION_RE = re.compile(
    r"^GPU\s+([0-9A-Fa-f]{4,8}:[0-9A-Fa-f]{2}:[0-9A-Fa-f]{2}\.[0-7])\s*$"
)
_SMI_MODULE_ID_RE = re.compile(r"^\s+Module ID\s*:\s*(\S+)\s*$")


def _nvidia_module_ids(
    *,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> dict[str, int]:
    """Each GPU's ``nvidia-smi -q`` "Module ID" by canonical BDF (partitioned only).

    On HGX H100 and later it is FM's GPU physical id (FM User Guide p.52; NVIDIA HGX Shared NVSwitch
    passthrough guide), not in PCI order. Read while the host RM is loaded, before parking.
    """

    output = _run(["nvidia-smi", "-q"], timeout=120, runner=runner)
    module_ids: dict[str, int] = {}
    sections: set[str] = set()
    current: str | None = None
    for line in output.splitlines():
        header = _SMI_GPU_SECTION_RE.match(line)
        if header:
            current = canonical_bdf(header.group(1))
            if current in sections:
                raise GpuAllocationFailure(
                    "nvidia_inventory_invalid",
                    f"nvidia-smi -q lists GPU {current} twice",
                )
            sections.add(current)
            continue
        match = _SMI_MODULE_ID_RE.match(line)
        if match is None or current is None:
            continue
        value = match.group(1)
        if current in module_ids or not value.isdigit():
            raise GpuAllocationFailure(
                "nvidia_inventory_invalid",
                f"nvidia-smi -q reports no single canonical module id for GPU {current}",
                evidence={"module_id": value},
            )
        module_ids[current] = int(value)
    return module_ids


def _tile_components(uuids: list[str]) -> list[dict[str, Any]]:
    """One single-GPU fabric component per GPU, no switch (``spt`` and ``partitioned`` hosts).

    NVLink peers may cross tiles; they stay raw facts in ``nvlink_peer_uuids``.
    """

    documents = []
    for uuid in uuids:
        identity = {"gpu_uuids": [uuid], "nvswitch_bdfs": []}
        documents.append({"fabric_id": canonical_sha256(identity), **identity})
    return sorted(documents, key=lambda item: str(item["fabric_id"]))


def _ppcie_fabric_failure(message: str, **evidence: Any) -> GpuAllocationFailure:
    return GpuAllocationFailure("gpu_ppcie_fabric_invalid", message, evidence=evidence)


def _protected_pcie_plan(profile: Any) -> tuple[int, int]:
    """(GPU count, NVSwitch count) of a ``protected-pcie`` platform profile; else ValueError."""

    counts = tuple(getattr(profile, "candidate_gpu_counts", ()) or ())
    switch_count = getattr(profile, "nvswitch_count", None)
    if (
        effective_multi_gpu_mode(profile) != "protected-pcie"
        or getattr(profile, "fabric_tenancy", None) is not None
        or len(counts) != 1
        or not isinstance(switch_count, int)
        or isinstance(switch_count, bool)
        or switch_count < 1
    ):
        raise ValueError(
            f"GPU platform profile {getattr(profile, 'profile_id', None)} is not a "
            "protected-pcie profile with one GPU count and an NVSwitch count"
        )
    return counts[0], switch_count


def _protected_pcie_components(
    sysfs: Path,
    devices: list[dict[str, Any]],
    nvswitch_bdfs: list[str],
    profile: Any,
) -> list[dict[str, Any]]:
    """The one fabric component of a ``protected-pcie`` board, named from PCI facts.

    A Protected-PCIe host runs no Fabric Manager (the guest does), so the host's NVLink graph
    through the NVSwitches is untrained and :func:`_fabric_components` would find one singleton
    per GPU. The component is instead the whole board as PCI shows it, and any other count
    refuses (``gpu_ppcie_fabric_invalid``):

    * exactly the profile's one GPU count of GPUs, all of one PCI device id that resolves to one
      ``supports_ppcie`` host profile, each with the profile's ``gpu_identifier``;
    * exactly ``nvswitch_count`` NVSwitch functions (``10de:22a3``), lspci and sysfs agreeing.

    NVLink edges stay raw facts (``nvlink_peer_uuids``). The component has the edge path's form,
    ``{fabric_id, gpu_uuids, nvswitch_bdfs}``; the guest Fabric Manager, NSCQ and the switch
    evidence still close the fabric.
    """

    gpu_count, switch_count = _protected_pcie_plan(profile)
    gpu_bdfs = [item["physical_bdf"] for item in devices]
    if len(devices) != gpu_count:
        raise _ppcie_fabric_failure(
            f"a protected-pcie {profile.profile_id} board has exactly {gpu_count} GPUs; "
            f"the host reports {len(devices)}",
            expected_gpu_count=gpu_count,
            gpu_bdfs=gpu_bdfs,
        )
    device_ids = sorted({str(item["pci_device_id"]) for item in devices})
    identifiers = sorted({str(item["gpu_identifier"]) for item in devices})
    try:
        host_profile = platform_host_profile(devices)
    except ValueError:
        host_profile = None
    if (
        host_profile is None
        or not host_profile.supports_ppcie
        or len(device_ids) != 1
        or identifiers != [profile.gpu_identifier]
    ):
        raise _ppcie_fabric_failure(
            f"the GPUs are not {gpu_count} Protected-PCIe {profile.gpu_identifier} GPUs "
            "of one PCI device id",
            pci_device_ids=device_ids,
            gpu_identifiers=identifiers,
        )
    switches = sorted(nvswitch_bdfs)
    try:
        sysfs_switches = _nvidia_nvswitch_bdfs(sysfs)
    except OSError as exc:
        raise _ppcie_fabric_failure(
            "cannot enumerate the NVSwitch PCI functions in sysfs"
        ) from exc
    if len(switches) != switch_count or sysfs_switches != switches:
        raise _ppcie_fabric_failure(
            f"a protected-pcie {profile.profile_id} board has exactly {switch_count} "
            f"NVSwitch functions (10de:{_PCI_DEVICE_NVSWITCH}); lspci reports "
            f"{len(switches)} and sysfs {len(sysfs_switches)}",
            expected_nvswitch_count=switch_count,
            nvswitch_bdfs=switches,
            sysfs_nvswitch_bdfs=sysfs_switches,
        )
    identity = {
        "gpu_uuids": sorted(item["gpu_uuid"] for item in devices),
        "nvswitch_bdfs": switches,
    }
    return [{"fabric_id": canonical_sha256(identity), **identity}]


def _reported_partitions(
    fabric_partitions: list[dict[str, Any]], module_ids: set[int]
) -> list[dict[str, Any]]:
    """The FM table's partitions whose GPUs are all reported; the rest omitted, logged."""

    reported = []
    for partition in sorted(fabric_partitions, key=lambda item: item["partition_id"]):
        physical_ids = sorted(int(item) for item in partition["physical_ids"])
        if not set(physical_ids) <= module_ids:
            print(
                f"GPU inventory omits fabric partition {partition['partition_id']}: "
                f"physical ids {physical_ids} name a GPU the host does not report",
                file=sys.stderr,
            )
            continue
        reported.append(
            {
                "partition_id": int(partition["partition_id"]),
                "physical_ids": physical_ids,
            }
        )
    return reported


def discover_physical_snapshot(
    *,
    sysfs_root: str | Path = "/sys/bus/pci/devices",
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    fabric_tenancy: str | None = None,
    fabric_partitions: list[dict[str, Any]] | None = None,
    protected_pcie_profile: Any = None,
) -> dict[str, Any]:
    """Discover the complete raw physical GPU snapshot: the host's GPU inventory.

    Every NVIDIA GPU and NVSwitch with its IOMMU, reset and upstream domains and NVLink components,
    as raw facts; admission is the validator's. With ``fabric_tenancy`` every GPU is a tile, and
    ``partitioned`` adds ``nvlink_module_id`` and the confirmed ``fabric_partitions`` table. With
    ``protected_pcie_profile`` (the host's ``protected-pcie`` L0 profile) the one fabric component
    comes from PCI facts (:func:`_protected_pcie_components`), not from NVLink edges; the snapshot
    keeps the base form.
    """

    if fabric_tenancy not in (None, "spt", "partitioned"):
        raise ValueError(f"unknown fabric tenancy {fabric_tenancy!r}")
    if protected_pcie_profile is not None:
        if fabric_tenancy is not None:
            raise ValueError("a protected-pcie L0 profile carries no fabric tenancy")
        _protected_pcie_plan(protected_pcie_profile)
    if (fabric_tenancy == "partitioned") != (fabric_partitions is not None):
        raise ValueError(
            "a partition table is given exactly for a partitioned first inventory"
        )
    nvidia_devices = _nvidia_inventory(runner=runner)
    driver_version = _nvidia_driver_version(runner=runner)
    edges = _nvlink_edges(nvidia_devices, runner=runner)
    peers: dict[str, set[str]] = {item["uuid"]: set() for item in nvidia_devices}
    for edge in edges:
        peers[edge["source_uuid"]].add(edge["target_uuid"])
        peers[edge["target_uuid"]].add(edge["source_uuid"])
    sysfs = Path(sysfs_root)
    devices = []
    for observed in nvidia_devices:
        bdf = observed["bdf"]
        uuid = observed["uuid"]
        path = sysfs / bdf
        iommu_group, iommu_members = _iommu(path, bdf)
        reset_domain, reset_members = _reset_domain(path, bdf)
        upstream_bridge, upstream_members = _upstream_bridge(path, bdf)
        try:
            numa_node = int(_read(path / "numa_node"))
        except ValueError as exc:
            raise GpuAllocationFailure(
                "gpu_numa_invalid", f"GPU {bdf} NUMA node is invalid"
            ) from exc
        devices.append(
            {
                "gpu_uuid": uuid,
                "physical_bdf": bdf,
                "gpu_identifier": _raw_gpu_identifier(observed["model"]),
                "model": observed["model"],
                "vram_mib": observed["vram_mib"],
                "pci_vendor_id": "10de",
                "pci_device_id": _pci_device_id(bdf, runner=runner),
                "driver_version": driver_version,
                "original_driver": _driver(path),
                "iommu_group": iommu_group,
                "iommu_members": iommu_members,
                "reset_domain": reset_domain,
                "reset_members": reset_members,
                "upstream_bridge": upstream_bridge,
                "upstream_members": upstream_members,
                "numa_node": numa_node,
                "nvlink_peer_uuids": sorted(peers[uuid]),
            }
        )
    devices.sort(key=lambda item: str(item["physical_bdf"]))
    if fabric_tenancy == "partitioned":
        module_by_bdf = _nvidia_module_ids(runner=runner)
        module_ids = [module_by_bdf.get(item["physical_bdf"]) for item in devices]
        if any(item is None or not 1 <= item <= 8 for item in module_ids) or len(
            set(module_ids)
        ) != len(module_ids):
            raise GpuAllocationFailure(
                "nvidia_inventory_invalid",
                "a partitioned host reports a unique module id 1..8 for every GPU",
                evidence={
                    "module_ids": {
                        item["physical_bdf"]: module_by_bdf.get(item["physical_bdf"])
                        for item in devices
                    }
                },
            )
        for device, module_id in zip(devices, module_ids):
            device["nvlink_module_id"] = module_id
    nvswitch_bdfs = sorted(canonical_bdf(item) for item in detect_nvswitches())
    nvswitches = []
    for bdf in nvswitch_bdfs:
        path = sysfs / bdf
        iommu_group, _ = _iommu(path, bdf)
        reset_domain, _ = _reset_domain(path, bdf)
        upstream_bridge, _ = _upstream_bridge(path, bdf)
        nvswitches.append(
            {
                "bdf": bdf,
                "iommu_group": iommu_group,
                "reset_domain": reset_domain,
                "upstream_bridge": upstream_bridge,
            }
        )
    uuids = sorted(item["uuid"] for item in nvidia_devices)
    ancillary_devices = _discover_ancillary_devices(sysfs, devices, nvswitches)
    if protected_pcie_profile is not None:
        components = _protected_pcie_components(
            sysfs, devices, nvswitch_bdfs, protected_pcie_profile
        )
    elif fabric_tenancy is None:
        components = _fabric_components(uuids, edges, nvswitch_bdfs)
    else:
        components = _tile_components(uuids)
    snapshot: dict[str, Any] = {
        "devices": devices,
        "nvswitches": nvswitches,
        "fabric_components": components,
    }
    if ancillary_devices:
        snapshot["ancillary_devices"] = ancillary_devices
    if fabric_tenancy is not None:
        snapshot["fabric_tenancy"] = fabric_tenancy
    if fabric_partitions is not None:
        snapshot["fabric_partitions"] = _reported_partitions(
            fabric_partitions, {item["nvlink_module_id"] for item in devices}
        )
    snapshot["topology_fingerprint"] = snapshot_topology_fingerprint(snapshot)
    return snapshot


def snapshot_topology_fingerprint(snapshot: dict[str, Any]) -> str:
    """The GPU inventory snapshot's topology fingerprint over its physical projection.

    The host agent and the validator compute the same projection; it excludes the fingerprint field.
    """

    projection = {
        "devices": snapshot["devices"],
        "nvswitches": snapshot["nvswitches"],
        "fabric_components": snapshot["fabric_components"],
    }
    if snapshot.get("ancillary_devices"):
        projection["ancillary_devices"] = snapshot["ancillary_devices"]
    for key in ("fabric_tenancy", "fabric_partitions"):
        if snapshot.get(key) is not None:
            projection[key] = snapshot[key]
    return canonical_sha256(projection)


# --- per-lease subset assignments -----------------------------------------------------------------
#
# A lease names catalog units (GPUs with the domains and fabric components they share, never split
# between leases); its subset must be exactly their union. The subset has the whole-fabric group's
# shape plus the upstream-bridge domain, so the assigned-group consumers work per lease.

LEASE_SUBSET_SCHEMA = "chutes.local-gpu-lease-subset"
LEASE_SUBSET_VERSION = 1
_LEASE_SUBSET_KEYS = {
    "schema",
    "version",
    "isolation_unit_ids",
    "snapshot_topology_fingerprint",
    "subset_digest",
    "group",
}
_LEASE_SUBSET_GROUP_KEYS = {
    "devices",
    "nvswitches",
    "infiniband_devices",
    "fabrics",
    "topology_fingerprint",
}
# Present only when the closure has ancillary members, so other subsets keep their bytes.
_LEASE_SUBSET_GROUP_KEYS_ANCILLARY = _LEASE_SUBSET_GROUP_KEYS | {"ancillary_devices"}
_LEASE_SUBSET_ANCILLARY_KEYS = {
    "bdf",
    "kind",
    "pci_class",
    "pci_vendor_id",
    "pci_device_id",
    "original_driver",
    "iommu_group",
    "reset_domain",
    "upstream_bridge",
}
_PCI_CLASS_HEX_RE = re.compile(r"^[0-9a-f]{6}$")
_PCI_ID_HEX_RE = re.compile(r"^[0-9a-f]{4}$")
_DRIVER_NAME_RE = re.compile(r"^[A-Za-z0-9_.+-]+$")
_LEASE_SUBSET_DEVICE_KEYS = (_DEVICE_KEYS - {"attestation_certificate_sha256"}) | {
    "upstream_bridge",
    "upstream_members",
}
# A partitioned host's subset devices carry ``nvlink_module_id`` (all or none).
_LEASE_SUBSET_DEVICE_KEYS_MODULE = _LEASE_SUBSET_DEVICE_KEYS | {"nvlink_module_id"}
_LEASE_SUBSET_NVSWITCH_KEYS = {"bdf", "iommu_group", "reset_domain", "upstream_bridge"}
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


def _gpu_subset_digest(devices: list[dict[str, Any]]) -> str:
    """The canonical digest over sorted ``uuid|bdf`` pairs (the Chutes validator's too)."""

    pairs = sorted(f"{item['uuid']}|{item['bdf']}" for item in devices)
    return canonical_sha256({"pairs": pairs})


def validate_lease_subset_assignment(document: dict[str, Any]) -> dict[str, Any]:
    """Validate one durable per-lease subset assignment document."""

    if (
        not isinstance(document, dict)
        or set(document) != _LEASE_SUBSET_KEYS
        or document["schema"] != LEASE_SUBSET_SCHEMA
        or document["version"] != LEASE_SUBSET_VERSION
    ):
        raise GpuAllocationFailure(
            "lease_subset_invalid", "GPU lease subset envelope is not canonical"
        )
    unit_ids = document["isolation_unit_ids"]
    if (
        not isinstance(unit_ids, list)
        or not unit_ids
        or any(
            not isinstance(item, str) or not _SHA256_HEX_RE.fullmatch(item)
            for item in unit_ids
        )
        or unit_ids != sorted(set(unit_ids))
    ):
        raise GpuAllocationFailure(
            "lease_subset_invalid", "GPU lease subset unit identity is not canonical"
        )
    if not isinstance(
        document["snapshot_topology_fingerprint"], str
    ) or not _SHA256_HEX_RE.fullmatch(document["snapshot_topology_fingerprint"]):
        raise GpuAllocationFailure(
            "lease_subset_invalid",
            "GPU lease subset snapshot fingerprint is not canonical",
        )
    group = document["group"]
    if not isinstance(group, dict) or set(group) not in (
        _LEASE_SUBSET_GROUP_KEYS,
        _LEASE_SUBSET_GROUP_KEYS_ANCILLARY,
    ):
        raise GpuAllocationFailure(
            "lease_subset_invalid", "GPU lease subset group fields are not canonical"
        )
    devices = group["devices"]
    if not isinstance(devices, list) or not devices:
        raise GpuAllocationFailure(
            "lease_subset_invalid", "GPU lease subset has no devices"
        )
    for device in devices:
        if not isinstance(device, dict) or set(device) not in (
            _LEASE_SUBSET_DEVICE_KEYS,
            _LEASE_SUBSET_DEVICE_KEYS_MODULE,
        ):
            raise GpuAllocationFailure(
                "lease_subset_invalid",
                "GPU lease subset device fields are not canonical",
            )
        canonical_bdf(device["bdf"])
        if not _GPU_UUID_RE.fullmatch(device["uuid"]):
            raise GpuAllocationFailure(
                "lease_subset_invalid", "GPU lease subset UUID is not canonical"
            )
        for field in ("iommu_members", "reset_members", "upstream_members"):
            values = device[field]
            if values != sorted(set(values)) or device["bdf"] not in values:
                raise GpuAllocationFailure(
                    "lease_subset_invalid",
                    f"GPU lease subset {device['bdf']} has invalid {field}",
                )
    bdfs = [item["bdf"] for item in devices]
    uuids = sorted(item["uuid"] for item in devices)
    if bdfs != sorted(set(bdfs)) or len(set(uuids)) != len(uuids):
        raise GpuAllocationFailure(
            "lease_subset_invalid",
            "GPU lease subset devices are not sorted unique",
        )
    carrying = ["nvlink_module_id" in item for item in devices]
    if any(carrying):
        module_ids = [item.get("nvlink_module_id") for item in devices]
        if (
            not all(carrying)
            or any(type(item) is not int or not 1 <= item <= 8 for item in module_ids)
            or len(set(module_ids)) != len(module_ids)
        ):
            raise GpuAllocationFailure(
                "lease_subset_invalid",
                "GPU lease subset module ids must be on every device, 1..8 and unique",
            )
    nvswitches = group["nvswitches"]
    if not isinstance(nvswitches, list) or any(
        not isinstance(item, dict) or set(item) != _LEASE_SUBSET_NVSWITCH_KEYS
        for item in nvswitches
    ):
        raise GpuAllocationFailure(
            "lease_subset_invalid",
            "GPU lease subset NVSwitch fields are not canonical",
        )
    switch_bdfs = [item["bdf"] for item in nvswitches]
    if switch_bdfs != sorted(set(switch_bdfs)) or set(switch_bdfs) & set(bdfs):
        raise GpuAllocationFailure(
            "lease_subset_invalid",
            "GPU lease subset NVSwitches are not sorted unique and disjoint",
        )
    if group["infiniband_devices"] != []:
        raise GpuAllocationFailure(
            "lease_subset_invalid",
            "GPU lease subsets carry no InfiniBand devices",
        )
    fabrics = group["fabrics"]
    if not isinstance(fabrics, list) or not fabrics:
        raise GpuAllocationFailure(
            "lease_subset_invalid", "GPU lease subset has no fabric components"
        )
    fabric_uuids: list[str] = []
    fabric_switches: list[str] = []
    for fabric in fabrics:
        if (
            not isinstance(fabric, dict)
            or set(fabric) != {"fabric_id", "gpu_uuids", "nvswitch_bdfs"}
            or fabric["fabric_id"]
            != canonical_sha256(
                {
                    "gpu_uuids": fabric["gpu_uuids"],
                    "nvswitch_bdfs": fabric["nvswitch_bdfs"],
                }
            )
        ):
            raise GpuAllocationFailure(
                "lease_subset_invalid",
                "GPU lease subset fabric component identity is not canonical",
            )
        fabric_uuids.extend(fabric["gpu_uuids"])
        fabric_switches.extend(fabric["nvswitch_bdfs"])
    if sorted(fabric_uuids) != uuids or len(set(fabric_uuids)) != len(fabric_uuids):
        raise GpuAllocationFailure(
            "lease_subset_invalid",
            "GPU lease subset fabric components must partition the lease GPUs",
        )
    if sorted(set(fabric_switches)) != switch_bdfs:
        raise GpuAllocationFailure(
            "lease_subset_invalid",
            "GPU lease subset fabric NVSwitches differ from the subset NVSwitches",
        )
    ancillary_entries = group.get("ancillary_devices", [])
    if "ancillary_devices" in group and (
        not isinstance(ancillary_entries, list) or not ancillary_entries
    ):
        raise GpuAllocationFailure(
            "lease_subset_invalid",
            "GPU lease subset ancillary_devices must be absent or non-empty",
        )
    for entry in ancillary_entries:
        if (
            not isinstance(entry, dict)
            or set(entry) != _LEASE_SUBSET_ANCILLARY_KEYS
            or entry.get("kind") not in ("endpoint", "bridge")
            or not isinstance(entry.get("pci_class"), str)
            or not _PCI_CLASS_HEX_RE.fullmatch(entry["pci_class"])
            or (entry["kind"] == "bridge") != entry["pci_class"].startswith("0604")
            or any(
                not isinstance(entry.get(field), str)
                or not _PCI_ID_HEX_RE.fullmatch(entry[field])
                for field in ("pci_vendor_id", "pci_device_id")
            )
            or not isinstance(entry.get("original_driver"), str)
            or not _DRIVER_NAME_RE.fullmatch(entry["original_driver"])
            or type(entry.get("iommu_group")) is not int
            or not isinstance(entry.get("reset_domain"), str)
            or not isinstance(entry.get("upstream_bridge"), str)
        ):
            raise GpuAllocationFailure(
                "lease_subset_invalid",
                "GPU lease subset ancillary custody is not canonical",
            )
        canonical_bdf(entry["bdf"])
    ancillary_subset_bdfs = [entry["bdf"] for entry in ancillary_entries]
    if ancillary_subset_bdfs != sorted(set(ancillary_subset_bdfs)) or (
        set(ancillary_subset_bdfs) & (set(bdfs) | set(switch_bdfs))
    ):
        raise GpuAllocationFailure(
            "lease_subset_invalid",
            "GPU lease subset ancillary custody must be sorted unique and "
            "disjoint from GPUs and NVSwitches",
        )
    devices_by_prefix = {item["bdf"].rsplit(".", 1)[0]: item for item in devices}
    for entry in ancillary_entries:
        if entry["kind"] != "endpoint":
            continue
        sibling = devices_by_prefix.get(entry["bdf"].rsplit(".", 1)[0])
        if (
            sibling is None
            or entry["iommu_group"] != sibling["iommu_group"]
            or entry["reset_domain"] != sibling["reset_domain"]
            or entry["upstream_bridge"] != sibling["upstream_bridge"]
        ):
            raise GpuAllocationFailure(
                "lease_subset_invalid",
                "GPU lease subset parked endpoint must be a same-device "
                "sibling with domain identity EQUAL to its GPU's",
            )
    fingerprint_document = {
        key: value for key, value in group.items() if key != "topology_fingerprint"
    }
    if group["topology_fingerprint"] != canonical_sha256(fingerprint_document):
        raise GpuAllocationFailure(
            "lease_subset_invalid",
            "GPU lease subset fingerprint does not match canonical fields",
        )
    if document["subset_digest"] != _gpu_subset_digest(devices):
        raise GpuAllocationFailure(
            "lease_subset_invalid",
            "GPU lease subset digest does not match its device subset",
        )
    return document


def _named_catalog_units(
    catalog_units: list[dict[str, Any]],
    isolation_unit_ids: list[str],
) -> list[dict[str, Any]]:
    units_by_id: dict[str, dict[str, Any]] = {}
    for unit in catalog_units:
        if not isinstance(unit, dict) or not isinstance(unit.get("unit_id"), str):
            raise GpuAllocationFailure(
                "catalog_unit_invalid", "GPU catalog unit has no canonical identity"
            )
        units_by_id[unit["unit_id"]] = unit
    if (
        not isinstance(isolation_unit_ids, list)
        or not isolation_unit_ids
        or any(not isinstance(item, str) for item in isolation_unit_ids)
        or isolation_unit_ids != sorted(set(isolation_unit_ids))
    ):
        raise GpuAllocationFailure(
            "lease_subset_invalid",
            "lease isolation unit ids must be sorted unique and non-empty",
        )
    named = []
    for unit_id in isolation_unit_ids:
        if unit_id not in units_by_id:
            raise GpuAllocationFailure(
                "catalog_unit_unknown",
                f"lease names isolation unit {unit_id} outside the catalog",
            )
        named.append(units_by_id[unit_id])
    return named


def _whole_board_units(
    snapshot: dict[str, Any],
    named_units: list[dict[str, Any]],
    profile: Any,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The snapshot and units of a whole-board lease on a host that reports single GPUs.

    An ``spt`` host reports every GPU as its own component and no switch in any. A
    ``protected-pcie`` lease takes all of them and the board's NVSwitches: its one component is
    the one the board has in a ``protected-pcie`` host's report
    (:func:`_protected_pcie_components`), and its units are the single-GPU units plus the
    switches' domains. Anything but the whole board as the profile states it is refused.
    """

    gpu_count, switch_count = _protected_pcie_plan(profile)
    try:
        devices = list(snapshot["devices"])
        switches = sorted(snapshot["nvswitches"], key=lambda item: item["bdf"])
        single = all(
            len(component["gpu_uuids"]) == 1 and not component["nvswitch_bdfs"]
            for component in snapshot["fabric_components"]
        )
        identifiers = {str(item["gpu_identifier"]) for item in devices}
        host_profile = platform_host_profile(devices)
    except (KeyError, TypeError, ValueError) as exc:
        raise _ppcie_fabric_failure(
            "the snapshot's GPUs and NVSwitches are not one Protected-PCIe board"
        ) from exc
    if (
        snapshot.get("fabric_tenancy") != "spt"
        or not single
        or not host_profile.supports_ppcie
        or identifiers != {profile.gpu_identifier}
        or len(devices) != gpu_count
        or len(switches) != switch_count
        or len(named_units) != gpu_count
        or any(len(unit.get("gpu_bdfs") or []) != 1 for unit in named_units)
    ):
        raise _ppcie_fabric_failure(
            f"a whole-board lease takes the {gpu_count} single {profile.gpu_identifier} GPUs of "
            f"an spt host and its {switch_count} NVSwitches",
            fabric_tenancy=snapshot.get("fabric_tenancy"),
            gpu_count=len(devices),
            nvswitch_count=len(switches),
            named_unit_count=len(named_units),
        )
    identity = {
        "gpu_uuids": sorted(item["gpu_uuid"] for item in devices),
        "nvswitch_bdfs": [item["bdf"] for item in switches],
    }
    board = {"fabric_id": canonical_sha256(identity), **identity}
    units = [{**unit, "fabric_ids": [board["fabric_id"]]} for unit in named_units]
    units.append(
        {
            "gpu_bdfs": [],
            "gpu_uuids": [],
            "iommu_groups": [item["iommu_group"] for item in switches],
            "reset_domains": [item["reset_domain"] for item in switches],
            "upstream_bridges": [item["upstream_bridge"] for item in switches],
            "fabric_ids": [board["fabric_id"]],
        }
    )
    return {**snapshot, "fabric_components": [board]}, units


def subset_assignment_from_snapshot(
    snapshot: dict[str, Any],
    gpu_bdfs: list[str],
    *,
    catalog_units: list[dict[str, Any]],
    isolation_unit_ids: list[str],
    whole_board_profile: Any = None,
) -> dict[str, Any]:
    """Build one per-lease subset assignment from the physical snapshot.

    The lease BDFs plus their domain members and fabric components must equal exactly the union of
    the named catalog units. ``whole_board_profile`` is the ``protected-pcie`` profile of a lease
    that takes the whole board of an ``spt`` host (:func:`_whole_board_units`).
    """

    requested = sorted({canonical_bdf(item) for item in gpu_bdfs})
    if not requested:
        raise GpuAllocationFailure(
            "lease_subset_invalid", "lease subset requires at least one GPU BDF"
        )
    named_units = _named_catalog_units(catalog_units, isolation_unit_ids)
    if whole_board_profile is not None:
        snapshot, named_units = _whole_board_units(
            snapshot, named_units, whole_board_profile
        )
    try:
        union_bdfs = sorted(bdf for unit in named_units for bdf in unit["gpu_bdfs"])
        union_uuids = sorted(uuid for unit in named_units for uuid in unit["gpu_uuids"])
        union_iommu = {
            int(item) for unit in named_units for item in unit["iommu_groups"]
        }
        union_reset = {
            str(item) for unit in named_units for item in unit["reset_domains"]
        }
        union_upstream = {
            str(item) for unit in named_units for item in unit["upstream_bridges"]
        }
        union_fabrics = {
            str(item) for unit in named_units for item in unit["fabric_ids"]
        }
        union_ancillary = sorted(
            {
                str(item)
                for unit in named_units
                for item in unit.get("ancillary_bdfs") or []
            }
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise GpuAllocationFailure(
            "catalog_unit_invalid", "GPU catalog unit domain closure is not canonical"
        ) from exc
    if len(set(union_bdfs)) != len(union_bdfs) or len(set(union_uuids)) != len(
        union_uuids
    ):
        raise GpuAllocationFailure(
            "catalog_unit_invalid", "named GPU catalog units overlap"
        )
    if requested != union_bdfs:
        raise GpuAllocationFailure(
            "lease_subset_mismatch",
            "lease BDFs are not exactly the union of the named catalog units",
            evidence={"requested": requested, "unit_union": union_bdfs},
        )
    try:
        devices_by_bdf = {item["physical_bdf"]: item for item in snapshot["devices"]}
        switches_by_bdf = {item["bdf"]: item for item in snapshot["nvswitches"]}
        components = list(snapshot["fabric_components"])
        snapshot_fingerprint = snapshot["topology_fingerprint"]
    except (KeyError, TypeError) as exc:
        raise GpuAllocationFailure(
            "lease_subset_invalid", "physical snapshot is not canonical"
        ) from exc

    member_closure: set[str] = set()
    subset_devices = []
    for bdf in requested:
        device = devices_by_bdf.get(bdf)
        if device is None:
            raise GpuAllocationFailure(
                "lease_subset_mismatch",
                f"lease GPU {bdf} is absent from the physical snapshot",
            )
        member_closure.update(device["iommu_members"])
        member_closure.update(device["reset_members"])
        member_closure.update(device["upstream_members"])
        subset_devices.append(
            {
                "bdf": device["physical_bdf"],
                "uuid": device["gpu_uuid"],
                "gpu_identifier": device["gpu_identifier"],
                "model": device["model"],
                "vram_mib": device["vram_mib"],
                "pci_vendor_id": device["pci_vendor_id"],
                "pci_device_id": device["pci_device_id"],
                "iommu_group": device["iommu_group"],
                "iommu_members": list(device["iommu_members"]),
                "reset_domain": device["reset_domain"],
                "reset_members": list(device["reset_members"]),
                "upstream_bridge": device["upstream_bridge"],
                "upstream_members": list(device["upstream_members"]),
                "numa_node": device["numa_node"],
                "original_driver": device["original_driver"],
            }
        )
        if "nvlink_module_id" in device:
            subset_devices[-1]["nvlink_module_id"] = device["nvlink_module_id"]
    subset_uuids = sorted(item["uuid"] for item in subset_devices)
    if subset_uuids != union_uuids:
        raise GpuAllocationFailure(
            "lease_subset_mismatch",
            "lease GPU UUIDs are not exactly the union of the named catalog units",
        )

    containing = [
        component
        for component in components
        if set(component["gpu_uuids"]) & set(subset_uuids)
    ]
    for component in containing:
        if not set(component["gpu_uuids"]).issubset(subset_uuids):
            raise GpuAllocationFailure(
                "lease_subset_mismatch",
                "lease splits a fabric component across foreign GPUs",
                evidence={"fabric_id": component["fabric_id"]},
            )
        member_closure.update(component["nvswitch_bdfs"])
    subset_fabric_ids = sorted(str(item["fabric_id"]) for item in containing)
    if subset_fabric_ids != sorted(union_fabrics):
        raise GpuAllocationFailure(
            "lease_subset_mismatch",
            "containing fabric components differ from the named catalog units",
        )

    subset_switch_bdfs = sorted(bdf for bdf in member_closure if bdf in switches_by_bdf)
    ancillary_by_bdf = {
        item["bdf"]: item for item in snapshot.get("ancillary_devices") or []
    }
    unresolved = member_closure - set(requested) - set(subset_switch_bdfs)
    closure_endpoints: list[str] = []
    closure_bridges: list[str] = []
    foreign = []
    for bdf in sorted(unresolved):
        entry = ancillary_by_bdf.get(bdf)
        if entry is None:
            foreign.append(bdf)
        elif entry["kind"] == "bridge":
            closure_bridges.append(bdf)
        else:
            closure_endpoints.append(bdf)
    if foreign:
        raise GpuAllocationFailure(
            "lease_subset_mismatch",
            "lease domain member closure escapes the named catalog units",
            evidence={"unresolved_members": foreign},
        )
    # Parkable endpoints must be exactly the union of the named units' ancillary_bdfs.
    if closure_endpoints != union_ancillary:
        raise GpuAllocationFailure(
            "lease_subset_mismatch",
            "lease ancillary endpoints differ from the named catalog units",
            evidence={
                "closure_endpoints": closure_endpoints,
                "unit_ancillary": union_ancillary,
            },
        )
    # And each endpoint's full PCI identity must equal the unit's digested identity.
    for unit in named_units:
        unit_ancillary = sorted(unit.get("ancillary_bdfs") or [])
        expected_digest = unit.get("ancillary_identity_sha256")
        if not unit_ancillary:
            if expected_digest is not None:
                raise GpuAllocationFailure(
                    "catalog_unit_invalid",
                    "GPU catalog unit carries an ancillary identity digest "
                    "without parked endpoints",
                )
            continue
        if not isinstance(expected_digest, str):
            raise GpuAllocationFailure(
                "catalog_unit_invalid",
                "GPU catalog unit parked endpoints lack their identity digest",
            )
        observed_digest = canonical_sha256(
            {
                "ancillary_devices": [
                    {
                        "bdf": ancillary_by_bdf[bdf]["bdf"],
                        "kind": ancillary_by_bdf[bdf]["kind"],
                        "pci_class": ancillary_by_bdf[bdf]["pci_class"],
                        "pci_vendor_id": ancillary_by_bdf[bdf]["pci_vendor_id"],
                        "pci_device_id": ancillary_by_bdf[bdf]["pci_device_id"],
                    }
                    for bdf in unit_ancillary
                ]
            }
        )
        if observed_digest != expected_digest:
            raise GpuAllocationFailure(
                "lease_subset_mismatch",
                "lease ancillary identity differs from the named catalog units",
                evidence={"unit_id": unit.get("unit_id")},
            )
    subset_ancillary = [
        dict(ancillary_by_bdf[bdf])
        for bdf in sorted([*closure_endpoints, *closure_bridges])
    ]
    subset_switches = [dict(switches_by_bdf[bdf]) for bdf in subset_switch_bdfs]

    subset_iommu = {int(item["iommu_group"]) for item in subset_devices} | {
        int(item["iommu_group"]) for item in subset_switches
    }
    subset_reset = {str(item["reset_domain"]) for item in subset_devices} | {
        str(item["reset_domain"]) for item in subset_switches
    }
    subset_upstream = {str(item["upstream_bridge"]) for item in subset_devices} | {
        str(item["upstream_bridge"]) for item in subset_switches
    }
    if (
        subset_iommu != union_iommu
        or subset_reset != union_reset
        or subset_upstream != union_upstream
    ):
        raise GpuAllocationFailure(
            "lease_subset_mismatch",
            "lease collision domains are not exactly the union of the "
            "named catalog units",
            evidence={
                "iommu": sorted(subset_iommu ^ union_iommu),
                "reset": sorted(subset_reset ^ union_reset),
                "upstream": sorted(subset_upstream ^ union_upstream),
            },
        )

    group: dict[str, Any] = {
        "devices": subset_devices,
        "nvswitches": subset_switches,
        "infiniband_devices": [],
        "fabrics": [
            {
                "fabric_id": component["fabric_id"],
                "gpu_uuids": list(component["gpu_uuids"]),
                "nvswitch_bdfs": list(component["nvswitch_bdfs"]),
            }
            for component in sorted(containing, key=lambda item: str(item["fabric_id"]))
        ],
    }
    if subset_ancillary:
        group["ancillary_devices"] = subset_ancillary
    group["topology_fingerprint"] = canonical_sha256(group)
    document = {
        "schema": LEASE_SUBSET_SCHEMA,
        "version": LEASE_SUBSET_VERSION,
        "isolation_unit_ids": list(isolation_unit_ids),
        "snapshot_topology_fingerprint": snapshot_fingerprint,
        "subset_digest": _gpu_subset_digest(subset_devices),
        "group": group,
    }
    return validate_lease_subset_assignment(document)


def observe_lease_subset(
    subset: dict[str, Any],
    *,
    sysfs_root: str | Path = "/sys/bus/pci/devices",
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> dict[str, Any]:
    """Re-observe one per-lease subset's PCI/IOMMU/reset/upstream placement.

    The recomputed group fingerprint lets the caller detect drift before a reset.
    """

    subset = validate_lease_subset_assignment(subset)
    expected = subset["group"]
    sysfs = Path(sysfs_root)
    devices = []
    for prior in expected["devices"]:
        bdf = prior["bdf"]
        path = sysfs / bdf
        if not path.is_dir():
            raise GpuAllocationFailure(
                "assigned_device_missing",
                f"leased GPU {bdf} disappeared while ownership was non-idle",
            )
        iommu_group, iommu_members = _iommu(path, bdf)
        reset_domain, reset_members = _reset_domain(path, bdf)
        upstream_bridge, upstream_members = _upstream_bridge(path, bdf)
        try:
            numa_node = int(_read(path / "numa_node"))
        except ValueError as exc:
            raise GpuAllocationFailure(
                "gpu_numa_invalid", f"leased GPU {bdf} NUMA node is invalid"
            ) from exc
        devices.append(
            {
                **prior,
                "pci_device_id": _pci_device_id(bdf, runner=runner),
                "iommu_group": iommu_group,
                "iommu_members": iommu_members,
                "reset_domain": reset_domain,
                "reset_members": reset_members,
                "upstream_bridge": upstream_bridge,
                "upstream_members": upstream_members,
                "numa_node": numa_node,
            }
        )
    switches = []
    for prior in expected["nvswitches"]:
        bdf = prior["bdf"]
        path = sysfs / bdf
        if not path.is_dir():
            raise GpuAllocationFailure(
                "assigned_fabric_device_missing",
                f"leased NVSwitch {bdf} disappeared while ownership was non-idle",
            )
        iommu_group, _ = _iommu(path, bdf)
        reset_domain, _ = _reset_domain(path, bdf)
        upstream_bridge, _ = _upstream_bridge(path, bdf)
        switches.append(
            {
                **prior,
                "iommu_group": iommu_group,
                "reset_domain": reset_domain,
                "upstream_bridge": upstream_bridge,
            }
        )
    observed = {
        **expected,
        "devices": devices,
        "nvswitches": switches,
    }
    if "ancillary_devices" in expected:
        # Every fact is re-read from live sysfs; only original_driver is copied (the signed restore
        # target: the live driver is vfio-pci while parked).
        ancillary = []
        for prior in expected["ancillary_devices"]:
            bdf = prior["bdf"]
            path = sysfs / bdf
            if not path.is_dir():
                raise GpuAllocationFailure(
                    "assigned_device_missing",
                    f"leased ancillary PCI function {bdf} disappeared while "
                    "ownership was non-idle",
                )
            pci_class = _sysfs_pci_hex(path, "class", 6)
            vendor_id = _sysfs_pci_hex(path, "vendor", 4)
            device_id = _sysfs_pci_hex(path, "device", 4)
            if pci_class is None or vendor_id is None or device_id is None:
                raise GpuAllocationFailure(
                    "gpu_ancillary_identity_invalid",
                    f"leased ancillary PCI function {bdf} has no canonical "
                    "live class/vendor/device identity",
                )
            iommu_group, _ = _iommu(path, bdf)
            reset_domain, _ = _reset_domain(path, bdf)
            upstream_bridge, _ = _upstream_bridge(path, bdf)
            ancillary.append(
                {
                    "bdf": bdf,
                    "kind": "bridge" if pci_class.startswith("0604") else "endpoint",
                    "pci_class": pci_class,
                    "pci_vendor_id": vendor_id,
                    "pci_device_id": device_id,
                    "original_driver": prior["original_driver"],
                    "iommu_group": int(iommu_group),
                    "reset_domain": str(reset_domain),
                    "upstream_bridge": str(upstream_bridge),
                }
            )
        observed["ancillary_devices"] = ancillary
    observed["topology_fingerprint"] = canonical_sha256(
        {key: value for key, value in observed.items() if key != "topology_fingerprint"}
    )
    return observed


def reset_lease_subset(
    subset: dict[str, Any],
    *,
    qemu_absent: bool,
    sysfs_root: str | Path = "/sys/bus/pci/devices",
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    gpu_tools: str = "nvidia-gpu-tools",
    platform_profile: Any = None,
    fabric_partition: dict[str, Any] | None = None,
    fabric_client: Any = None,
    kept_settings_path: str | Path | None = None,
    restore_ecc: bool = False,
) -> dict[str, Any]:
    """Reset and reprobe exactly one lease's subset and verify its original identity.

    The reset plan (:func:`~chutes.guest.gpu.profiles.lease_reset_args` per domain, one flat list)
    is fixed before any mutation and returned as ``reset_args``; later exceptions carry it as
    ``planned_reset_args``. A ``partitioned`` lease's partition is deactivated first; the unbind and
    reset run regardless and a deactivation failure is raised after them. With
    ``kept_settings_path``, a Hopper device whose kept settings differ from that baseline fails the
    reset the same way, after the devices are back on their drivers. ``restore_ecc`` also puts ECC back
    on where a guest left it off (:func:`~chutes.guest.gpu.kept_settings.restore_ecc`), on Hopper GPUs
    and :data:`~chutes.guest.gpu.kept_settings.ECC_ONLY_DEVICE_IDS`.
    """

    if restore_ecc and kept_settings_path is None:
        raise ValueError("restore_ecc needs the kept-settings baseline")
    if not qemu_absent:
        raise GpuAllocationFailure(
            "qemu_identity_ambiguous",
            "leased GPU subset cannot reset while exact QEMU absence is unproven",
        )
    subset = validate_lease_subset_assignment(subset)
    expected = subset["group"]
    current_before_reset = observe_lease_subset(
        subset,
        sysfs_root=sysfs_root,
        runner=runner,
    )
    if current_before_reset != expected:
        raise GpuAllocationFailure(
            "topology_changed_before_reset",
            "live lease-subset topology changed; refusing unbind/SBR",
            evidence={
                "expected_fingerprint": expected["topology_fingerprint"],
                "current_fingerprint": current_before_reset["topology_fingerprint"],
            },
        )
    tenancy = getattr(platform_profile, "fabric_tenancy", None)
    if fabric_partition is not None and tenancy != "partitioned":
        raise GpuAllocationFailure(
            "lease_subset_invalid",
            "a fabric partition is given only for a partitioned platform profile",
        )

    try:
        profile = platform_host_profile(expected["devices"])
    except ValueError as exc:
        raise GpuAllocationFailure(
            "gpu_profile_unsupported",
            "lease subset devices do not resolve to exactly one GPU profile",
            evidence={
                "pci_device_ids": sorted(
                    {str(item["pci_device_id"]) for item in expected["devices"]}
                )
            },
        ) from exc
    reset_domains: dict[str, str] = {}
    for device in [*expected["devices"], *expected["nvswitches"]]:
        reset_domains.setdefault(device["reset_domain"], device["bdf"])
    # Every domain must plan the same argument list.
    plans = {
        tuple(
            lease_reset_args(
                profile, platform_profile, representative, sysfs_root=sysfs_root
            )
        )
        for representative in reset_domains.values()
    }
    if len(plans) != 1:
        raise GpuAllocationFailure(
            "lease_subset_invalid",
            "the lease's reset domains would plan different reset arguments",
            evidence={"planned": sorted(list(plan) for plan in plans)},
        )
    plan = list(next(iter(plans)))
    try:
        return _reset_planned_lease_subset(
            subset,
            plan=plan,
            profile=profile,
            reset_domains=reset_domains,
            sysfs_root=sysfs_root,
            runner=runner,
            gpu_tools=gpu_tools,
            tenancy=tenancy,
            fabric_partition=fabric_partition,
            fabric_client=fabric_client,
            kept_settings_path=kept_settings_path,
            restore_ecc=restore_ecc,
        )
    except GpuAllocationFailure as exc:
        exc.evidence = {**(exc.evidence or {}), "planned_reset_args": list(plan)}
        raise
    except Exception as exc:
        exc.planned_reset_args = list(plan)  # type: ignore[attr-defined]
        raise


def _lease_nvlink_module_ids(devices: list[dict[str, Any]]) -> list[int] | None:
    """The lease's NVLink module ids, sorted; ``None`` unless every device has an integer one."""

    values = [item.get("nvlink_module_id") for item in devices]
    module_ids = [
        value
        for value in values
        if isinstance(value, int) and not isinstance(value, bool)
    ]
    if not module_ids or len(module_ids) != len(values):
        return None
    return sorted(module_ids)


def _deactivate_lease_partition(
    expected: dict[str, Any],
    fabric_partition: dict[str, Any] | None,
    fabric_client: Any,
) -> GpuAllocationFailure | None:
    """Deactivate a ``partitioned`` lease's partition; return the failure instead of raising.

    FM's live list must still map the partition id to exactly the lease's module ids, so a mid-boot
    FM table change cannot deactivate a co-tenant's partition.
    """

    module_ids = _lease_nvlink_module_ids(expected["devices"])
    if module_ids is None:
        return GpuAllocationFailure(
            "fabric_partition_deactivation_failed",
            "a partitioned lease reached teardown without an NVLink module id on every "
            "device; no fabric partition was deactivated",
            evidence={"fabric_partition": fabric_partition, "module_ids": None},
        )
    if (
        not isinstance(fabric_partition, dict)
        or sorted(fabric_partition.get("physical_ids") or []) != module_ids
    ):
        return GpuAllocationFailure(
            "fabric_partition_deactivation_failed",
            "a partitioned lease reached teardown without its resolved fabric partition",
            evidence={"fabric_partition": fabric_partition, "module_ids": module_ids},
        )
    partition_id = fabric_partition.get("partition_id")
    try:
        if fabric_client is None:
            from chutes.guest.gpu.fabric_partitions import FabricPartitionClient

            fabric_client = FabricPartitionClient()
        with fabric_client:
            live = fabric_client.supported_partitions()
            entry = next(
                (item for item in live if item["partition_id"] == partition_id), None
            )
            if entry is None or entry["physical_ids"] != module_ids:
                return GpuAllocationFailure(
                    "fabric_partition_deactivation_failed",
                    f"fabric partition {partition_id} no longer names the lease's GPUs "
                    "in the live list; it was not deactivated",
                    evidence={
                        "partition_id": partition_id,
                        "module_ids": module_ids,
                        "live_physical_ids": (
                            None if entry is None else entry["physical_ids"]
                        ),
                    },
                )
            fabric_client.deactivate(partition_id)
    except GpuAllocationFailure as exc:
        return GpuAllocationFailure(
            "fabric_partition_deactivation_failed",
            f"fabric partition {partition_id} was not verified inactive: {exc}",
            evidence={"partition_id": partition_id, "cause": exc.code},
        )
    except (
        Exception
    ) as exc:  # noqa: BLE001 - every outcome of the untrusted FM is typed
        return GpuAllocationFailure(
            "fabric_partition_deactivation_failed",
            f"fabric partition {partition_id} deactivation raised {type(exc).__name__}",
            evidence={"partition_id": partition_id, "cause": type(exc).__name__},
        )
    return None


def _kept_settings_failure(
    devices: list[dict[str, Any]],
    path: str | Path | None,
    *,
    runner: Callable[..., subprocess.CompletedProcess],
    restore_ecc: bool = False,
) -> GpuAllocationFailure | None:
    """The failure of a lease's devices against the kept-settings baseline, returned instead of raised
    so that the devices go back to their drivers first."""

    if path is None:
        return None
    from chutes.guest.gpu import kept_settings

    bdfs = [
        item["bdf"]
        for item in devices
        if item.get("pci_device_id") is None  # an NVSwitch entry records none
        or _ppcie_capable_device_id(str(item["pci_device_id"]))
    ]
    try:
        if bdfs:
            kept_settings.check(
                {bdf: kept_settings.read_knobs(bdf, runner=runner) for bdf in bdfs},
                path,
                first_inventory=False,
            )
        for item in devices if restore_ecc else ():
            device_id = item.get("pci_device_id")
            # Of an ECC-only GPU the baseline has something only where NVIDIA's tool can read its ECC.
            if _ppcie_capable_device_id(device_id):
                kept_settings.restore_ecc(item["bdf"], path, runner=runner)
            elif _ecc_only_device_id(device_id) and kept_settings.in_baseline(
                item["bdf"], path
            ):
                kept_settings.restore_ecc(
                    item["bdf"], path, runner=_behind_sudo(runner)
                )
    except GpuAllocationFailure as exc:
        return exc
    return None


def _reset_planned_lease_subset(
    subset: dict[str, Any],
    *,
    plan: list[str],
    profile: Any,
    reset_domains: dict[str, str],
    sysfs_root: str | Path,
    runner: Callable[..., subprocess.CompletedProcess],
    gpu_tools: str,
    tenancy: str | None,
    fabric_partition: dict[str, Any] | None,
    fabric_client: Any,
    kept_settings_path: str | Path | None = None,
    restore_ecc: bool = False,
) -> dict[str, Any]:
    """The body of :func:`reset_lease_subset` after the plan; the wrapper attaches it to errors."""

    from chutes.guest.vfio import (
        _get_bound_driver,
        _sysfs_write,
        pci_operations_wedged,
        unbind_stale_vfio_devices,
        wait_pci_operations_idle,
    )

    expected = subset["group"]
    ancillary_endpoints = [
        item
        for item in expected.get("ancillary_devices", [])
        if item.get("kind") == "endpoint"
    ]
    # Reset only domains of the lease's GPUs and NVSwitches; abort before any mutation otherwise.
    reserved_reset_domains = {
        item["reset_domain"] for item in [*expected["devices"], *expected["nvswitches"]]
    }
    reserved_iommu_groups = {
        item["iommu_group"] for item in [*expected["devices"], *expected["nvswitches"]]
    }
    reserved_upstream = {
        item["upstream_bridge"]
        for item in [*expected["devices"], *expected["nvswitches"]]
    }
    for endpoint in ancillary_endpoints:
        if (
            endpoint["reset_domain"] not in reserved_reset_domains
            or endpoint["iommu_group"] not in reserved_iommu_groups
            or endpoint["upstream_bridge"] not in reserved_upstream
        ):
            raise GpuAllocationFailure(
                "lease_subset_invalid",
                f"parked endpoint {endpoint['bdf']} names a physical domain "
                "outside the lease's reserved closure",
            )
    # The scrub is not held behind FM: the reset runs whatever the deactivation outcome.
    deactivation_failure = (
        _deactivate_lease_partition(expected, fabric_partition, fabric_client)
        if tenancy == "partitioned"
        else None
    )
    assigned_devices = [
        *expected["devices"],
        *expected["nvswitches"],
        *ancillary_endpoints,
    ]
    bdfs = [item["bdf"] for item in assigned_devices]
    if pci_operations_wedged(bdfs):
        raise GpuAllocationFailure(
            "pci_operations_wedged",
            "an unfinished vfio-pci unbind or D-state PCI operation prevents "
            "lease-subset reset",
        )
    # vfio-pci releases a CC-mode GPU only after its close-time reset, which with a 128 GiB BAR can
    # exceed the default 45 s window: allow 180 s, then accept a late completion. The driver link
    # goes before vfio-pci waits for the device's last user (an exiting TD holds it until it is
    # destroyed), so a late completion is one whose unbind writer has also returned.
    failed = unbind_stale_vfio_devices(
        bdfs, per_device_timeout=LEASE_UNBIND_TIMEOUT_SECS
    )
    if failed:
        deadline = time.monotonic() + LEASE_UNBIND_LATE_GRACE_SECS
        while time.monotonic() < deadline and (
            any(_get_bound_driver(bdf) == "vfio-pci" for bdf in bdfs)
            or pci_operations_wedged(bdfs)
        ):
            time.sleep(1)
        failed = sum(1 for bdf in bdfs if _get_bound_driver(bdf) == "vfio-pci")
    if failed or not wait_pci_operations_idle(timeout_secs=90, devices=bdfs):
        raise GpuAllocationFailure(
            "vfio_unbind_ambiguous",
            "lease-subset VFIO unbind did not complete exactly",
            evidence={
                "still_bound": [
                    bdf for bdf in bdfs if _get_bound_driver(bdf) == "vfio-pci"
                ]
            },
        )
    for domain, representative in sorted(reset_domains.items()):
        command = [
            "sudo",
            gpu_tools,
            *plan,
            f"--gpu-bdf={representative}",
        ]
        _run(command, timeout=120, runner=runner)
        if pci_operations_wedged(bdfs):
            raise GpuAllocationFailure(
                "sbr_wedged",
                f"reset domain {domain} wedged during SBR",
            )
    time.sleep(LEASE_RESET_SETTLE_SECS)
    settings_failure = _kept_settings_failure(
        [*expected["devices"], *expected["nvswitches"]],
        kept_settings_path,
        runner=runner,
        restore_ecc=restore_ecc,
    )
    sysfs = Path(sysfs_root)
    # NVSwitches always return to vfio-pci: host driver init of a unit reset by SBR in the same boot
    # resets the host. Switch entries record no driver, so the check below skips them.
    switch_bdfs = {item["bdf"] for item in expected["nvswitches"]}
    for device in assigned_devices:
        bdf = device["bdf"]
        path = sysfs / bdf
        if not path.is_dir():
            raise GpuAllocationFailure(
                "device_missing_after_reset", f"GPU {bdf} disappeared after SBR"
            )
        # Keep an explicit vfio-pci restore target (a parked inventory); clear any other override.
        recorded = "vfio-pci" if bdf in switch_bdfs else device["original_driver"]
        driver_override = "vfio-pci" if recorded == "vfio-pci" else ""
        if not _sysfs_write(str(path / "driver_override"), driver_override, timeout=5):
            raise GpuAllocationFailure(
                "driver_override_restore_failed",
                f"could not set restore driver override for leased PCI device {bdf}",
            )
        if not _sysfs_write("/sys/bus/pci/drivers_probe", bdf, timeout=10):
            raise GpuAllocationFailure(
                "driver_reprobe_failed", f"could not reprobe leased PCI device {bdf}"
            )
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        if all(
            _get_bound_driver(item["bdf"])
            == (None if item["original_driver"] == "none" else item["original_driver"])
            for item in [*expected["devices"], *ancillary_endpoints]
        ):
            break
        # A GPU still re-enumerating after its reset can miss the first drivers_probe.
        for item in [*expected["devices"], *ancillary_endpoints]:
            wanted = (
                None if item["original_driver"] == "none" else item["original_driver"]
            )
            if wanted is not None and _get_bound_driver(item["bdf"]) != wanted:
                _sysfs_write("/sys/bus/pci/drivers_probe", item["bdf"], timeout=10)
        time.sleep(1)
    else:
        raise GpuAllocationFailure(
            "original_driver_not_restored",
            "one or more leased GPUs did not return to their original driver",
            evidence={
                item["bdf"]: _get_bound_driver(item["bdf"]) or "none"
                for item in [*expected["devices"], *ancillary_endpoints]
            },
        )
    current = observe_lease_subset(
        subset,
        sysfs_root=sysfs_root,
        runner=runner,
    )
    if current != expected:
        raise GpuAllocationFailure(
            "topology_changed_after_reset",
            "lease-subset topology changed across reset",
            evidence={
                "expected_fingerprint": expected["topology_fingerprint"],
                "current_fingerprint": current["topology_fingerprint"],
            },
        )
    if deactivation_failure is not None:
        raise deactivation_failure
    if settings_failure is not None:
        raise settings_failure
    return {
        "qemu_absent": True,
        "reset_succeeded": True,
        "original_drivers_restored": True,
        "gpu_bdfs": bdfs,
        "gpu_uuids": sorted(item["uuid"] for item in current["devices"]),
        "topology_fingerprint": current["topology_fingerprint"],
        "evidence": {
            "reset_domains": sorted(reset_domains),
            "subset_digest": subset["subset_digest"],
        },
        "reset_args": list(plan),
    }


def discover_group(
    profile_id: str | None = None,
    *,
    sysfs_root: str | Path = "/sys/bus/pci/devices",
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> dict[str, Any]:
    """Discover one exact current-profile whole-fabric group.

    Refused before any NVML call while an NVIDIA function is on vfio-pci
    (:func:`legacy_parked_functions`): discovery needs every function on its host driver.
    """

    parked = legacy_parked_functions(sysfs_root=sysfs_root)
    if parked:
        raise GpuAllocationFailure(
            "gpu_group_parked_until_reboot",
            f"whole-fabric discovery refused: {len(parked)} NVIDIA function(s) are "
            "bound to vfio-pci (a parked whole-fabric group, per-workload parked GPUs or a "
            "VFIO owner); whole-fabric discovery needs every function on its host driver",
            evidence={"parked_functions": parked},
        )
    nvidia_devices = _nvidia_inventory(runner=runner)
    certificate_identities = _attestation_certificate_identities(runner=runner)
    profile = _select_profile(nvidia_devices, profile_id, runner=runner)
    profile.require_whole_fabric(len(nvidia_devices))
    sysfs = Path(sysfs_root)
    devices = []
    for observed in nvidia_devices:
        bdf = observed["bdf"]
        path = sysfs / bdf
        device_id = _pci_device_id(bdf, runner=runner)
        if device_id not in profile.pci_device_ids:
            raise GpuAllocationFailure(
                "gpu_profile_mismatch",
                f"GPU {bdf} device id {device_id} is outside profile {profile.profile_id}",
            )
        iommu_group, iommu_members = _iommu(path, bdf)
        reset_domain, reset_members = _reset_domain(path, bdf)
        try:
            numa_node = int(_read(path / "numa_node"))
        except ValueError as exc:
            raise GpuAllocationFailure(
                "gpu_numa_invalid", f"GPU {bdf} NUMA node is invalid"
            ) from exc
        devices.append(
            {
                "bdf": bdf,
                "uuid": observed["uuid"],
                "gpu_identifier": profile.expected_gpu_identifiers[0],
                "model": observed["model"],
                "vram_mib": observed["vram_mib"],
                "pci_vendor_id": "10de",
                "pci_device_id": device_id,
                "iommu_group": iommu_group,
                "iommu_members": iommu_members,
                "reset_domain": reset_domain,
                "reset_members": reset_members,
                "numa_node": numa_node,
                "original_driver": _driver(path),
                "attestation_certificate_sha256": certificate_identities.get(
                    observed["uuid"], ""
                ),
            }
        )
    devices.sort(key=lambda item: item["bdf"])
    if any(item["vram_mib"] != profile.document["vram_mib"] for item in devices):
        raise GpuAllocationFailure(
            "gpu_vram_mismatch",
            "GPU VRAM inventory does not match the signed profile",
        )
    expected_nodes = profile.document["topology"]["gpu_numa_nodes"]
    host_numa_nodes = detect_numa_node_count()
    if host_numa_nodes != profile.document["topology"]["host_numa_nodes"]:
        raise GpuAllocationFailure(
            "gpu_host_numa_mismatch",
            "host NUMA node count does not match the signed GPU profile",
        )
    if expected_nodes and [item["numa_node"] for item in devices] != expected_nodes:
        raise GpuAllocationFailure(
            "gpu_topology_unsupported",
            "GPU NUMA placement does not match the signed profile",
        )
    switch_bdfs = (
        [canonical_bdf(item) for item in detect_nvswitches()]
        if profile.document["policy"]["passthrough_nvswitches"]
        else []
    )
    nvswitches = []
    for bdf in switch_bdfs:
        path = sysfs / bdf
        iommu_group, iommu_members = _iommu(path, bdf)
        reset_domain, reset_members = _reset_domain(path, bdf)
        nvswitches.append(
            {
                "bdf": bdf,
                "pci_vendor_id": "10de",
                "pci_device_id": _read(path / "device").removeprefix("0x").lower(),
                "iommu_group": iommu_group,
                "iommu_members": iommu_members,
                "reset_domain": reset_domain,
                "reset_members": reset_members,
                "original_driver": _driver(path),
            }
        )
    infiniband_devices: list[dict[str, Any]] = []
    if profile.document["topology"]["infiniband_count"] != 0:
        raise GpuAllocationFailure(
            "gpu_infiniband_profile_unsupported",
            "signed profile requires InfiniBand devices but no exact assigned VF set exists",
        )
    edges = _nvlink_edges(nvidia_devices, runner=runner)
    uuids = sorted(item["uuid"] for item in devices)
    group = {
        "reported_profile_id": profile.profile_id,
        "model": profile.model,
        "host_numa_nodes": host_numa_nodes,
        "devices": devices,
        "nvswitches": sorted(nvswitches, key=lambda item: item["bdf"]),
        "infiniband_devices": infiniband_devices,
        "nvlink_edges": edges,
        "fabrics": _fabrics(uuids, edges, switch_bdfs),
    }
    group["topology_fingerprint"] = canonical_sha256(group)
    return validate_group(group)


def validate_group(group: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(group, dict) or set(group) != _GROUP_KEYS:
        raise GpuAllocationFailure(
            "allocation_schema_invalid", "GPU group fields are not canonical"
        )
    devices = group["devices"]
    if (
        not isinstance(group["host_numa_nodes"], int)
        or isinstance(group["host_numa_nodes"], bool)
        or group["host_numa_nodes"] < 1
    ):
        raise GpuAllocationFailure(
            "allocation_schema_invalid", "host_numa_nodes is invalid"
        )
    if not isinstance(devices, list) or not devices:
        raise GpuAllocationFailure(
            "allocation_schema_invalid", "GPU group has no devices"
        )
    for device in devices:
        if not isinstance(device, dict) or set(device) != _DEVICE_KEYS:
            raise GpuAllocationFailure(
                "allocation_schema_invalid", "GPU device fields are not canonical"
            )
        canonical_bdf(device["bdf"])
        if not _GPU_UUID_RE.fullmatch(device["uuid"]):
            raise GpuAllocationFailure(
                "allocation_schema_invalid", "GPU UUID is not canonical"
            )
        if not re.fullmatch(r"[0-9a-f]{64}", device["attestation_certificate_sha256"]):
            raise GpuAllocationFailure(
                "allocation_schema_invalid",
                "GPU attestation certificate identity is not canonical",
            )
        for field in ("iommu_members", "reset_members"):
            values = device[field]
            if values != sorted(set(values)) or device["bdf"] not in values:
                raise GpuAllocationFailure(
                    "allocation_schema_invalid",
                    f"GPU {device['bdf']} has invalid {field}",
                )
    bdfs = [item["bdf"] for item in devices]
    if bdfs != sorted(set(bdfs)):
        raise GpuAllocationFailure(
            "allocation_schema_invalid", "GPU devices are not sorted unique BDFs"
        )
    nvswitches = group["nvswitches"]
    infiniband = group["infiniband_devices"]
    for item in [*nvswitches, *infiniband]:
        if not isinstance(item, dict) or set(item) != _FABRIC_DEVICE_KEYS:
            raise GpuAllocationFailure(
                "allocation_schema_invalid",
                "fabric-device fields are not canonical",
            )
        canonical_bdf(item["bdf"])
        for field in ("iommu_members", "reset_members"):
            values = item[field]
            if values != sorted(set(values)) or item["bdf"] not in values:
                raise GpuAllocationFailure(
                    "allocation_schema_invalid",
                    f"fabric device {item['bdf']} has invalid {field}",
                )
    fabric_bdfs = [item["bdf"] for item in [*nvswitches, *infiniband]]
    if fabric_bdfs != sorted(set(fabric_bdfs)):
        raise GpuAllocationFailure(
            "allocation_schema_invalid", "fabric devices are not sorted unique"
        )
    allowed_bdfs = set(bdfs) | set(fabric_bdfs)
    domain_devices = [*devices, *nvswitches, *infiniband]
    by_bdf = {item["bdf"]: item for item in domain_devices}
    iommu_memberships: dict[int, tuple[str, ...]] = {}
    reset_memberships: dict[str, tuple[str, ...]] = {}
    for item in domain_devices:
        if not set(item["iommu_members"]).issubset(allowed_bdfs) or not set(
            item["reset_members"]
        ).issubset(allowed_bdfs):
            raise GpuAllocationFailure(
                "unsafe_pci_domain",
                "IOMMU/reset domain contains an unassigned PCI function",
                evidence={
                    "bdf": item["bdf"],
                    "iommu_members": item["iommu_members"],
                    "reset_members": item["reset_members"],
                },
            )
        iommu_members = tuple(item["iommu_members"])
        reset_members = tuple(item["reset_members"])
        if (
            item["iommu_group"] in iommu_memberships
            and iommu_memberships[item["iommu_group"]] != iommu_members
        ):
            raise GpuAllocationFailure(
                "iommu_membership_mismatch",
                "equal IOMMU group IDs report contradictory membership",
            )
        if (
            item["reset_domain"] in reset_memberships
            and reset_memberships[item["reset_domain"]] != reset_members
        ):
            raise GpuAllocationFailure(
                "reset_membership_mismatch",
                "equal reset-domain IDs report contradictory membership",
            )
        iommu_memberships[item["iommu_group"]] = iommu_members
        reset_memberships[item["reset_domain"]] = reset_members
        if any(
            by_bdf[member]["iommu_group"] != item["iommu_group"]
            or tuple(by_bdf[member]["iommu_members"]) != iommu_members
            for member in item["iommu_members"]
        ):
            raise GpuAllocationFailure(
                "iommu_membership_mismatch",
                "IOMMU domain membership is not reciprocal",
            )
        if any(
            by_bdf[member]["reset_domain"] != item["reset_domain"]
            or tuple(by_bdf[member]["reset_members"]) != reset_members
            for member in item["reset_members"]
        ):
            raise GpuAllocationFailure(
                "reset_membership_mismatch",
                "reset-domain membership is not reciprocal",
            )
    uuids = sorted(item["uuid"] for item in devices)
    edges = group["nvlink_edges"]
    expected_edges = len(uuids) * (len(uuids) - 1) // 2
    if len(edges) != expected_edges:
        raise GpuAllocationFailure(
            "gpu_fabric_disconnected",
            "whole-fabric NVLink graph is incomplete",
        )
    edge_pairs = {
        (item["source_uuid"], item["target_uuid"])
        for item in edges
        if isinstance(item, dict)
    }
    expected_pairs = {
        (source, target)
        for index, source in enumerate(uuids)
        for target in uuids[index + 1 :]
    }
    if edge_pairs != expected_pairs:
        raise GpuAllocationFailure(
            "gpu_fabric_disconnected",
            "whole-fabric NVLink graph does not connect every GPU pair",
        )
    fabrics = group["fabrics"]
    expected_fabric_identity = {
        "gpu_uuids": uuids,
        "nvswitch_bdfs": [item["bdf"] for item in nvswitches],
    }
    if (
        not isinstance(fabrics, list)
        or len(fabrics) != 1
        or fabrics[0].get("gpu_uuids") != uuids
        or fabrics[0].get("nvswitch_bdfs") != expected_fabric_identity["nvswitch_bdfs"]
        or fabrics[0].get("fabric_id") != canonical_sha256(expected_fabric_identity)
    ):
        raise GpuAllocationFailure(
            "gpu_fabric_disconnected",
            "one canonical fabric must contain every assigned GPU",
        )
    fingerprint_document = {
        key: value for key, value in group.items() if key != "topology_fingerprint"
    }
    if group["topology_fingerprint"] != canonical_sha256(fingerprint_document):
        raise GpuAllocationFailure(
            "allocation_fingerprint_mismatch",
            "GPU topology fingerprint does not match canonical fields",
        )
    return group


def assignment_document(group: dict[str, Any]) -> dict[str, Any]:
    group = validate_group(group)
    contract = load_gpu_tdx_launch_contract()
    return {
        "schema": ALLOCATION_SCHEMA,
        "version": ALLOCATION_VERSION,
        "profile_contract_sha256": contract.digest_sha256,
        "group": group,
    }


def validate_assignment(document: dict[str, Any]) -> dict[str, Any]:
    if (
        not isinstance(document, dict)
        or set(document) != {"schema", "version", "profile_contract_sha256", "group"}
        or document["schema"] != ALLOCATION_SCHEMA
        or document["version"] != ALLOCATION_VERSION
    ):
        raise GpuAllocationFailure(
            "allocation_schema_invalid", "GPU assignment envelope is not canonical"
        )
    contract = load_gpu_tdx_launch_contract()
    if document["profile_contract_sha256"] != contract.digest_sha256:
        raise GpuAllocationFailure(
            "profile_contract_mismatch",
            "GPU assignment profile contract differs from packaged signed contract",
        )
    group = validate_group(document["group"])
    try:
        profile = contract.by_id(group["reported_profile_id"])
    except ValueError as exc:
        raise GpuAllocationFailure("gpu_profile_unsupported", str(exc)) from exc
    profile.require_whole_fabric(len(group["devices"]))
    profile_document = profile.document
    identifiers = {item["gpu_identifier"] for item in group["devices"]}
    device_ids = {item["pci_device_id"] for item in group["devices"]}
    topology = profile_document["topology"]
    if (
        group["model"] != profile.model
        or identifiers != set(profile.expected_gpu_identifiers)
        or not device_ids.issubset(set(profile.pci_device_ids))
        or any(
            item["vram_mib"] != profile_document["vram_mib"]
            for item in group["devices"]
        )
        or group["host_numa_nodes"] != topology["host_numa_nodes"]
        or len(group["nvswitches"]) != topology["nvswitch_count"]
        or len(group["infiniband_devices"]) != topology["infiniband_count"]
        or any(
            item["link_count"] != topology["nvlink_links_per_pair"]
            for item in group["nvlink_edges"]
        )
    ):
        raise GpuAllocationFailure(
            "gpu_profile_mismatch",
            "assignment hardware identity differs from signed profile",
        )
    observed_nodes = [item["numa_node"] for item in group["devices"]]
    if (
        topology["kind"] == "numa-pxb" and observed_nodes != topology["gpu_numa_nodes"]
    ) or (topology["kind"] == "flat" and topology["gpu_numa_nodes"]):
        raise GpuAllocationFailure(
            "gpu_topology_unsupported",
            "assignment flat/PXB topology differs from signed profile",
        )
    return document


def load_assignment(path: str | Path) -> dict[str, Any]:
    assignment_path = Path(path)
    try:
        metadata = os.lstat(assignment_path)
        if (
            not stat.S_ISREG(metadata.st_mode)
            or stat.S_ISLNK(metadata.st_mode)
            or metadata.st_nlink != 1
            or metadata.st_mode & 0o077
            or (os.geteuid() == 0 and metadata.st_uid != 0)
        ):
            raise ValueError("GPU assignment file metadata is not root-private")
        document = json.loads(
            assignment_path.read_text(encoding="ascii"),
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=lambda value: (_ for _ in ()).throw(
                ValueError(f"invalid JSON constant: {value}")
            ),
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise GpuAllocationFailure(
            "allocation_schema_invalid", f"cannot read GPU assignment {path}"
        ) from exc
    return validate_assignment(document)


def load_lease_subset_assignment(path: str | Path) -> dict[str, Any]:
    """Load one root-private per-workload lease subset from disk."""

    assignment_path = Path(path)
    try:
        metadata = os.lstat(assignment_path)
        if (
            not stat.S_ISREG(metadata.st_mode)
            or stat.S_ISLNK(metadata.st_mode)
            or metadata.st_nlink != 1
            or metadata.st_mode & 0o077
            or (os.geteuid() == 0 and metadata.st_uid != 0)
        ):
            raise ValueError("GPU assignment file metadata is not root-private")
        document = json.loads(
            assignment_path.read_text(encoding="ascii"),
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=lambda value: (_ for _ in ()).throw(
                ValueError(f"invalid JSON constant: {value}")
            ),
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise GpuAllocationFailure(
            "lease_subset_invalid", f"cannot read GPU lease subset {path}"
        ) from exc
    return validate_lease_subset_assignment(document)


def write_assignment(path: str | Path, document: dict[str, Any]) -> None:
    document = validate_assignment(document)
    _write_assignment_bytes(path, document)


def write_lease_subset_assignment(path: str | Path, document: dict[str, Any]) -> None:
    """Atomically write one validated per-lease subset assignment document."""

    document = validate_lease_subset_assignment(document)
    _write_assignment_bytes(path, document)


def _write_assignment_bytes(path: str | Path, document: dict[str, Any]) -> None:
    destination = Path(path)
    destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp")
    descriptor = os.open(
        temporary,
        os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
        0o600,
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(canonical_json_bytes(document) + b"\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
        directory = os.open(destination.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def verify_current_group(
    assignment: dict[str, Any],
    *,
    sysfs_root: str | Path = "/sys/bus/pci/devices",
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> dict[str, Any]:
    assignment = validate_assignment(assignment)
    expected = assignment["group"]
    current = discover_group(
        expected["reported_profile_id"],
        sysfs_root=sysfs_root,
        runner=runner,
    )
    exact_fields = (
        "topology_fingerprint",
        "reported_profile_id",
        "model",
        "host_numa_nodes",
        "devices",
        "nvswitches",
        "infiniband_devices",
        "nvlink_edges",
        "fabrics",
    )
    if any(current[field] != expected[field] for field in exact_fields):
        raise GpuAllocationFailure(
            "gpu_evidence_mismatch",
            "current GPU BDF/UUID/IOMMU/reset/fabric topology differs from assignment",
            evidence={
                "expected_fingerprint": expected["topology_fingerprint"],
                "current_fingerprint": current["topology_fingerprint"],
            },
        )
    return current


def observe_assigned_group(
    assignment: dict[str, Any],
    *,
    sysfs_root: str | Path = "/sys/bus/pci/devices",
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> dict[str, Any]:
    """Re-observe PCI/IOMMU/reset placement while GPUs are bound to VFIO."""

    assignment = validate_assignment(assignment)
    expected = assignment["group"]
    sysfs = Path(sysfs_root)
    devices = []
    for prior in expected["devices"]:
        bdf = prior["bdf"]
        path = sysfs / bdf
        if not path.is_dir():
            raise GpuAllocationFailure(
                "assigned_device_missing",
                f"assigned GPU {bdf} disappeared while ownership was non-idle",
            )
        iommu_group, iommu_members = _iommu(path, bdf)
        reset_domain, reset_members = _reset_domain(path, bdf)
        try:
            numa_node = int(_read(path / "numa_node"))
        except ValueError as exc:
            raise GpuAllocationFailure(
                "gpu_numa_invalid", f"assigned GPU {bdf} NUMA node is invalid"
            ) from exc
        devices.append(
            {
                **prior,
                "pci_device_id": _pci_device_id(bdf, runner=runner),
                "iommu_group": iommu_group,
                "iommu_members": iommu_members,
                "reset_domain": reset_domain,
                "reset_members": reset_members,
                "numa_node": numa_node,
            }
        )

    def observe_fabric_devices(
        values: list[dict[str, Any]], label: str
    ) -> list[dict[str, Any]]:
        observed_values = []
        for prior in values:
            bdf = prior["bdf"]
            path = sysfs / bdf
            if not path.is_dir():
                raise GpuAllocationFailure(
                    "assigned_fabric_device_missing",
                    f"assigned {label} {bdf} disappeared while ownership was non-idle",
                )
            iommu_group, iommu_members = _iommu(path, bdf)
            reset_domain, reset_members = _reset_domain(path, bdf)
            observed_values.append(
                {
                    **prior,
                    "iommu_group": iommu_group,
                    "iommu_members": iommu_members,
                    "reset_domain": reset_domain,
                    "reset_members": reset_members,
                }
            )
        return observed_values

    switches = observe_fabric_devices(expected["nvswitches"], "NVSwitch")
    infiniband = observe_fabric_devices(
        expected["infiniband_devices"], "InfiniBand device"
    )
    observed = {
        **expected,
        "host_numa_nodes": detect_numa_node_count(),
        "devices": devices,
        "nvswitches": switches,
        "infiniband_devices": infiniband,
    }
    observed["topology_fingerprint"] = canonical_sha256(
        {key: value for key, value in observed.items() if key != "topology_fingerprint"}
    )
    return validate_group(observed)


def _validate_scan_assignment(assignment: dict[str, Any]) -> dict[str, Any]:
    """Validate a whole-fabric assignment or a per-lease subset for a process scan."""

    if isinstance(assignment, dict) and assignment.get("schema") == LEASE_SUBSET_SCHEMA:
        return validate_lease_subset_assignment(assignment)
    return validate_assignment(assignment)


def _assignment_scan_items(assignment: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        *assignment["group"]["devices"],
        *assignment["group"]["nvswitches"],
        *assignment["group"]["infiniband_devices"],
        # A foreign descriptor on a parked endpoint blocks teardown like a GPU's; bridges have none.
        *[
            item
            for item in assignment["group"].get("ancillary_devices", [])
            if item.get("kind") == "endpoint"
        ],
    ]


def _assignment_vfio_cdev_nodes(
    items: list[dict[str, Any]],
    *,
    sysfs_root: str | Path,
) -> dict[str, str]:
    """Exact VFIO cdev node (``/dev/vfio/devices/<cdev>``) -> assigned BDF (iommufd custody)."""

    nodes: dict[str, str] = {}
    for item in items:
        bdf = item["bdf"]
        try:
            names = os.listdir(Path(sysfs_root) / bdf / "vfio-dev")
        except OSError:
            continue
        for name in sorted(names):
            nodes[f"/dev/vfio/devices/{name}"] = bdf
    return nodes


def lease_vfio_device_nodes(
    assignment: dict[str, Any],
    *,
    sysfs_root: str | Path = "/sys/bus/pci/devices",
) -> dict[str, str]:
    """Assigned BDF -> VFIO device node for custody evidence: the cdev node, else the group node."""

    assignment = _validate_scan_assignment(assignment)
    items = _assignment_scan_items(assignment)
    cdev_nodes = _assignment_vfio_cdev_nodes(items, sysfs_root=sysfs_root)
    by_bdf: dict[str, str] = {}
    for node in sorted(cdev_nodes):
        by_bdf.setdefault(cdev_nodes[node], node)
    return {
        item["bdf"]: by_bdf.get(item["bdf"], f"/dev/vfio/{item['iommu_group']}")
        for item in items
    }


def _process_start_ticks(stat_path: Path) -> int | None:
    """The kernel starttime (clock ticks) from /proc/<pid>/stat, or None."""

    try:
        raw = stat_path.read_text(encoding="ascii", errors="replace")
    except OSError:
        return None
    try:
        fields = raw.rsplit(")", 1)[1].split()
        return int(fields[19])
    except (IndexError, ValueError):
        return None


def assigned_group_process_owners(
    assignment: dict[str, Any],
    *,
    proc_root: str | Path = "/proc",
    sysfs_root: str | Path = "/sys/bus/pci/devices",
) -> list[dict[str, Any]]:
    """Return every process that owns an assigned BDF or VFIO handle.

    Reasons are device-scoped (``vfio_cdev:<bdf>``, ``vfio:<group>``, ``bdf:<bdf>``) or fail closed
    (``*_permission_denied``). A bare ``/dev/iommu`` fd is only corroborating metadata, so another
    lease's QEMU is never blocked or killed.
    """

    assignment = _validate_scan_assignment(assignment)
    items = _assignment_scan_items(assignment)
    assigned = {item["bdf"] for item in items}
    iommu_groups = {str(item["iommu_group"]) for item in items}
    cdev_nodes = _assignment_vfio_cdev_nodes(items, sysfs_root=sysfs_root)
    owners: list[dict[str, Any]] = []
    for cmdline_path in Path(proc_root).glob("[0-9]*/cmdline"):
        pid = cmdline_path.parent.name
        if pid == str(os.getpid()):
            continue
        try:
            raw = cmdline_path.read_bytes()
        except PermissionError:
            owners.append({"pid": pid, "reason": "cmdline_permission_denied"})
            continue
        except OSError:
            continue
        argv = [item.decode("utf-8", "replace") for item in raw.split(b"\0") if item]
        command_text = "\0".join(argv).lower()
        matched_bdfs = {bdf for bdf in assigned if bdf in command_text}
        reasons = [f"bdf:{bdf}" for bdf in sorted(matched_bdfs)]
        matched_cdevs: set[str] = set()
        matched_groups: set[str] = set()
        holds_iommufd = False
        fd_dir = cmdline_path.parent / "fd"
        try:
            descriptors = list(fd_dir.iterdir())
        except (FileNotFoundError, ProcessLookupError):
            descriptors = []
        except PermissionError:
            reasons.append("fd_permission_denied")
            descriptors = []
        for descriptor in descriptors:
            try:
                target = os.readlink(descriptor)
            except OSError:
                continue
            if target == "/dev/iommu":
                holds_iommufd = True
            elif target in cdev_nodes:
                bdf = cdev_nodes[target]
                reasons.append(f"vfio_cdev:{bdf}")
                matched_bdfs.add(bdf)
                matched_cdevs.add(target)
            elif (
                target.startswith("/dev/vfio/")
                and target.rsplit("/", 1)[-1] in iommu_groups
            ):
                group_id = target.rsplit("/", 1)[-1]
                reasons.append(f"vfio:{group_id}")
                matched_groups.add(group_id)
        if reasons:
            owners.append(
                {
                    "pid": pid,
                    "argv0": argv[0] if argv else "",
                    "reasons": sorted(set(reasons)),
                    "matched_bdfs": sorted(matched_bdfs),
                    "matched_cdevs": sorted(matched_cdevs),
                    "matched_groups": sorted(matched_groups),
                    "iommufd": holds_iommufd,
                    "start_ticks": _process_start_ticks(cmdline_path.parent / "stat"),
                }
            )
    return owners


def assigned_group_qemu_absent(
    assignment: dict[str, Any],
    *,
    proc_root: str | Path = "/proc",
    sysfs_root: str | Path = "/sys/bus/pci/devices",
) -> bool:
    return not assigned_group_process_owners(
        assignment,
        proc_root=proc_root,
        sysfs_root=sysfs_root,
    )


def reset_assigned_group(
    assignment: dict[str, Any],
    *,
    qemu_absent: bool,
    sysfs_root: str | Path = "/sys/bus/pci/devices",
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    gpu_tools: str = "nvidia-gpu-tools",
    boot_id_path: str | Path = "/proc/sys/kernel/random/boot_id",
) -> dict[str, Any]:
    """Reset only the assigned group, park it on vfio-pci until the host reboots, and prove
    its identity without NVML.

    No NVIDIA driver may initialise a function reset in this boot. An SBR profile refuses before any
    write while an assigned function is bound to a host driver.
    """

    if not qemu_absent:
        raise GpuAllocationFailure(
            "qemu_identity_ambiguous",
            "assigned GPU group cannot reset while exact QEMU absence is unproven",
        )
    assignment = validate_assignment(assignment)
    expected = assignment["group"]
    current_before_reset = observe_assigned_group(
        assignment,
        sysfs_root=sysfs_root,
        runner=runner,
    )
    if current_before_reset != expected:
        raise GpuAllocationFailure(
            "topology_changed_before_reset",
            "live assigned-group topology changed; refusing unbind/SBR",
            evidence={
                "expected_fingerprint": expected["topology_fingerprint"],
                "current_fingerprint": current_before_reset["topology_fingerprint"],
            },
        )
    from chutes.guest.vfio import (
        _get_bound_driver,
        _sysfs_write,
        pci_operations_wedged,
        unbind_stale_vfio_devices,
        wait_pci_operations_idle,
    )

    assigned_devices = [
        *expected["devices"],
        *expected["nvswitches"],
        *expected["infiniband_devices"],
    ]
    bdfs = [item["bdf"] for item in assigned_devices]
    if pci_operations_wedged(bdfs):
        raise GpuAllocationFailure(
            "pci_operations_wedged",
            "an unfinished vfio-pci unbind or D-state PCI operation prevents "
            "group-scoped reset",
        )
    failed = unbind_stale_vfio_devices(bdfs)
    if failed or not wait_pci_operations_idle(timeout_secs=90, devices=bdfs):
        raise GpuAllocationFailure(
            "vfio_unbind_ambiguous",
            "assigned-device VFIO unbind did not complete exactly",
            evidence={"failed_devices": failed},
        )
    profile = GPU_PROFILES[expected["model"]]
    sysfs = Path(sysfs_root)
    if "--reset-with-sbr" in profile.get_sbr_reset_args():
        bound = {
            item["bdf"]: driver
            for item in assigned_devices
            if (driver := _driver(sysfs / item["bdf"])) != "none"
        }
        if bound:
            named = ", ".join(
                f"{bdf} on {driver}" for bdf, driver in sorted(bound.items())
            )
            raise GpuAllocationFailure(
                "sbr_under_host_driver",
                f"whole-fabric reset refused before any reset: the {expected['model']} profile "
                f"resets with an SBR and {len(bound)} assigned function(s) are bound to a "
                f"host driver ({named}); the whole-fabric path SBRs only unbound functions, "
                "since a host driver meeting a function SBR'd in the same boot triggers a host "
                "reset",
                evidence=bound,
            )
    reset_domains: dict[str, str] = {}
    for device in assigned_devices:
        reset_domains.setdefault(device["reset_domain"], device["bdf"])
    for domain, representative in sorted(reset_domains.items()):
        command = [
            "sudo",
            gpu_tools,
            *profile.get_sbr_reset_args(),
            f"--gpu-bdf={representative}",
        ]
        _run(command, timeout=120, runner=runner)
        if pci_operations_wedged(bdfs):
            raise GpuAllocationFailure(
                "sbr_wedged",
                f"reset domain {domain} wedged during SBR",
            )
    time.sleep(2)
    # Park on vfio-pci: drivers_probe binds only a function without a driver, so unbind first.
    _run(["modprobe", "vfio-pci"], runner=runner)
    for device in assigned_devices:
        bdf = device["bdf"]
        path = sysfs / bdf
        if not path.is_dir():
            raise GpuAllocationFailure(
                "device_missing_after_reset", f"GPU {bdf} disappeared after SBR"
            )
        driver = _get_bound_driver(bdf)
        if not _sysfs_write(
            str(path / "driver_override"), PARKED_GPU_DRIVER, timeout=5
        ):
            raise GpuAllocationFailure(
                "driver_override_park_failed",
                f"could not set the vfio-pci driver override for assigned PCI device {bdf}",
            )
        if (
            driver
            and driver != PARKED_GPU_DRIVER
            and not _sysfs_write(
                f"/sys/bus/pci/drivers/{driver}/unbind", bdf, timeout=10
            )
        ):
            raise GpuAllocationFailure(
                "host_driver_unbind_failed",
                f"could not unbind assigned PCI device {bdf} from {driver}",
            )
        if not _sysfs_write("/sys/bus/pci/drivers_probe", bdf, timeout=10):
            raise GpuAllocationFailure(
                "driver_reprobe_failed",
                f"could not probe assigned PCI device {bdf} onto vfio-pci",
            )
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        pending = [
            item["bdf"]
            for item in assigned_devices
            if _get_bound_driver(item["bdf"]) != PARKED_GPU_DRIVER
        ]
        if not pending:
            break
        # A function still re-enumerating after its reset can miss the first probe.
        for bdf in pending:
            _sysfs_write("/sys/bus/pci/drivers_probe", bdf, timeout=10)
        time.sleep(1)
    else:
        raise GpuAllocationFailure(
            "original_driver_not_restored",
            "one or more assigned functions did not bind vfio-pci, the parked restore target",
            evidence={
                item["bdf"]: _get_bound_driver(item["bdf"]) or "none"
                for item in assigned_devices
            },
        )
    # Identity from sysfs and lspci: NVML cannot see a parked function.
    current = observe_assigned_group(
        assignment,
        sysfs_root=sysfs_root,
        runner=runner,
    )
    if current != expected:
        raise GpuAllocationFailure(
            "gpu_evidence_mismatch",
            "assigned-group topology changed across the reset",
            evidence={
                "expected_fingerprint": expected["topology_fingerprint"],
                "current_fingerprint": current["topology_fingerprint"],
            },
        )
    return {
        "qemu_absent": True,
        "reset_succeeded": True,
        "original_drivers_restored": True,
        "gpu_bdfs": bdfs,
        "gpu_uuids": sorted(item["uuid"] for item in expected["devices"]),
        "topology_fingerprint": expected["topology_fingerprint"],
        "evidence": {
            "reset_domains": sorted(reset_domains),
            "profile_id": expected["reported_profile_id"],
            "restore_target": PARKED_GPU_DRIVER,
            "parked_until_reboot": True,
            "host_boot_id": _kernel_boot_id(boot_id_path),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Exact GPU allocation-group operations"
    )
    subcommands = parser.add_subparsers(dest="command", required=True)
    discover = subcommands.add_parser("discover")
    discover.add_argument("--profile")
    discover.add_argument("--output", required=True)
    reset = subcommands.add_parser("reset")
    reset.add_argument("--assignment", required=True)
    arguments = parser.parse_args()
    try:
        if arguments.command == "discover":
            group = discover_group(arguments.profile)
            write_assignment(arguments.output, assignment_document(group))
            return 0
        document = load_assignment(arguments.assignment)
        reset_assigned_group(
            document,
            qemu_absent=assigned_group_qemu_absent(document),
        )
        return 0
    except GpuAllocationFailure as exc:
        print(f"{exc.code}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
