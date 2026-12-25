"""Check assigned GPUs, fabric and CC state; collect boot evidence; build assigned-only CDI.

The boot evidence is a collection smoke test under a per-boot nonce the host never learns: nothing
here verifies it cryptographically and it never leaves the guest. The GPUs are attested only by the
registration (a fresh validator nonce, NRAS appraisal by the validator).
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import json
import os
import re
import secrets
import subprocess  # nosec B404
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import yaml  # type: ignore[import-untyped]
from chutes_agent import gpu_cc_state
from chutes_agent.gpu_cc_state import GpuCcStateError
from chutes_agent.gpu_claims import parse_exact_signed_gpu_claims
from chutes_agent.gpu_workload_claims import (
    SIGNED_WORKLOAD_CLAIMS_SCHEMAS,
    WORKLOAD_CLAIMS_SCHEMAS,
    expected_guest_device_view,
    parse_exact_signed_workload_gpu_claims,
)

LEGACY_SIGNED_CLAIMS_SCHEMA = "chutes.gpu-signed-launch-claims"
READINESS_SCHEMA = "chutes.gpu-device-readiness"
# Version 3 (both lineages): no boot evidence; ``boot_nonce_sha256`` names the collection nonce.
READINESS_VERSION = 3
# One deadline per fabric gate, from the first fabric step; the FM start never waits on a systemd
# job, and every poll stays inside the unit's 600 s.
FABRIC_READY_TIMEOUT_S = 180
FABRIC_POLL_INTERVAL_S = 2
FABRIC_MANAGER_UNIT = "nvidia-fabricmanager.service"
# The LS10 NVSwitch PCI function (vendor, device) as sysfs prints it.
NVSWITCH_PCI_ID = ("0x10de", "0x22a3")
PCI_DEVICES_ROOT = Path("/sys/bus/pci/devices")
_FABRIC_READY_STATUSES = frozenset({"success", "nvml_success"})
# GPUs of the ``pcie_only`` launch profiles (equality checked by
# tests/unit/test_gpu_fabric_tenancy_guest.py); they have no NVLink fabric to register with.
PCIE_ONLY_GPU_IDENTIFIERS = frozenset({"rtxpro6000"})

_BDF_RE = re.compile(r"^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$")
_UUID_RE = re.compile(
    r"^GPU-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"
)


class GpuDeviceGateError(RuntimeError):
    """``gpu_uuids``: the claimed GPUs that the check names, where it can tell."""

    def __init__(self, *args: object, gpu_uuids: Sequence[str] = ()) -> None:
        super().__init__(*args)
        self.gpu_uuids = tuple(gpu_uuids)


class GpuEccOffError(GpuDeviceGateError):
    """The driver read the ECC mode of a claimed GPU, and it is off now or at the next reset."""


class GpuDriverVersionError(GpuDeviceGateError):
    """The driver that runs is not the image's."""


class GpuFabricError(GpuDeviceGateError):
    """The links between the GPUs, or the manager of them, are not as the measured profile says."""


def _run(
    argv: list[str],
    *,
    timeout: int = 180,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> str:
    try:
        result = runner(
            argv,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise GpuDeviceGateError(f"could not execute {argv[0]}") from exc
    if result.returncode != 0:
        raise GpuDeviceGateError(
            f"{argv[0]} failed with rc={result.returncode}: "
            f"{(result.stderr or result.stdout)[-2000:]}"
        )
    return result.stdout


def canonical_bdf(value: str) -> str:
    normalized = value.strip().lower()
    if re.fullmatch(r"[0-9a-f]{8}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", normalized):
        normalized = normalized[-12:]
    if not _BDF_RE.fullmatch(normalized):
        raise GpuDeviceGateError(f"invalid NVIDIA PCI BDF: {value!r}")
    return normalized


def canonical_uuid(value: str) -> str:
    normalized = value.strip()
    if normalized.startswith("GPU-"):
        normalized = f"GPU-{normalized[4:].lower()}"
    if not _UUID_RE.fullmatch(normalized):
        raise GpuDeviceGateError(f"invalid NVIDIA GPU UUID: {value!r}")
    return normalized


def parse_nvidia_inventory(output: str) -> list[dict[str, str]]:
    devices: list[dict[str, str]] = []
    for line in output.splitlines():
        if not line.strip():
            continue
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 4:
            raise GpuDeviceGateError("nvidia-smi returned a malformed inventory row")
        devices.append(
            {
                "bdf": canonical_bdf(fields[0]),
                "uuid": canonical_uuid(fields[1]),
                "driver_version": fields[2],
                "model": fields[3],
            }
        )
    devices.sort(key=lambda item: item["bdf"])
    if not devices or len({item["uuid"] for item in devices}) != len(devices):
        raise GpuDeviceGateError(
            "NVIDIA inventory is empty or contains duplicate UUIDs"
        )
    return devices


def parse_fabric_state(output: str) -> dict[str, tuple[str, str]]:
    result: dict[str, tuple[str, str]] = {}
    for line in output.splitlines():
        if not line.strip():
            continue
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 3:
            raise GpuDeviceGateError("nvidia-smi returned malformed fabric state")
        result[canonical_uuid(fields[0])] = (fields[1], fields[2])
    return result


def fabric_manager_state(
    *,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> str:
    """The raw ``systemctl is-active`` word of nvidia-fabricmanager. An inactive state is a valid
    answer (only ``protected-pcie`` runs the guest FM), so only execution failures raise.
    """

    try:
        result = runner(
            ["systemctl", "is-active", "nvidia-fabricmanager"],
            check=False,
            capture_output=True,
            text=True,
            timeout=180,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise GpuDeviceGateError("could not execute systemctl") from exc
    return result.stdout.strip()


def fabric_manager_active(
    *,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> bool:
    """Whether nvidia-fabricmanager is ACTIVE right now."""

    return fabric_manager_state(runner=runner) == "active"


def start_fabric_manager(
    *,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> None:
    """Request the guest FM start without waiting on the systemd job (the gate is its only
    starter: every GPU image ships the unit installed and disabled)."""

    _run(["systemctl", "start", "--no-block", FABRIC_MANAGER_UNIT], runner=runner)


def read_fabric_state() -> dict[str, tuple[str, str]]:
    return parse_fabric_state(
        _run(
            [
                "nvidia-smi",
                "--query-gpu=uuid,fabric.state,fabric.status",
                "--format=csv,noheader",
            ]
        )
    )


def fabric_deviation(
    fabric_state: dict[str, tuple[str, str]], gpu_uuids: list[str]
) -> Optional[str]:
    """The first claimed GPU whose fabric registration is not complete (GPU + raw values)."""

    for uuid in gpu_uuids:
        state, status = fabric_state.get(uuid, ("", ""))
        if state.lower() != "completed" or status.lower() not in _FABRIC_READY_STATUSES:
            return (
                f"NVIDIA fabric is not ready for reserved device {uuid}: "
                f"state {state!r}, status {status!r}"
            )
    return None


def _normalized_model(model: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", model.lower().removeprefix("nvidia"))


def registered_fabric_deviation(
    fabric_state: dict[str, tuple[str, str]],
    gpu_uuids: list[str],
    inventory: list[dict[str, str]],
) -> Optional[str]:
    """The deviation, if any, under a ``none`` record: a claimed GPU that is not PCIe-only (unknown
    models included) must not report its NVLink fabric registration complete, since a single-GPU
    passthrough host runs no Fabric Manager. The refusal names the GPU and the raw values.
    """

    models = {item["uuid"]: _normalized_model(item["model"]) for item in inventory}
    for uuid in gpu_uuids:
        model = models.get(uuid, "")
        if any(identifier in model for identifier in PCIE_ONLY_GPU_IDENTIFIERS):
            continue
        state, status = fabric_state.get(uuid, ("", ""))
        if state.lower() == "completed" and status.lower() in _FABRIC_READY_STATUSES:
            return (
                f"NVIDIA fabric registered for device {uuid} under a multi-GPU "
                f"mode none record: state {state!r}, status {status!r}"
            )
    return None


def _monotonic() -> float:
    return time.monotonic()


def _sleep(seconds: float) -> None:
    time.sleep(seconds)


def await_fabric(
    multi_gpu_mode: str, gpu_uuids: list[str], *, started: float
) -> tuple[dict[str, tuple[str, str]], bool]:
    """Stage ``gpu.fabric``: the fabric snapshot and FM state ``validate_devices`` judges.

    ``none`` reads once. ``protected-pcie`` starts the guest FM once and polls until it is active and
    every claimed GPU is registered; ``nvle`` polls the registrations and fails on an active guest
    FM. Both end at ``FABRIC_READY_TIMEOUT_S`` from ``started``, naming the last deviation.
    """

    if multi_gpu_mode == "none":
        return read_fabric_state(), fabric_manager_active()
    if multi_gpu_mode == "protected-pcie":
        start_fabric_manager()
    elif multi_gpu_mode != "nvle":
        raise GpuDeviceGateError(f"unknown multi-GPU mode {multi_gpu_mode!r}")
    while True:
        manager = fabric_manager_state()
        fabric = read_fabric_state()
        deviation = fabric_deviation(fabric, gpu_uuids)
        if multi_gpu_mode == "protected-pcie":
            if manager == "failed":
                raise GpuDeviceGateError("the guest NVIDIA Fabric Manager failed")
            if manager == "active" and deviation is None:
                return fabric, True
            if manager != "active":
                deviation = f"the guest NVIDIA Fabric Manager is {manager!r}"
        else:
            if manager == "active":
                raise GpuDeviceGateError(
                    "the guest NVIDIA Fabric Manager is active under the nvle profile "
                    "(the host Fabric Manager owns the NVLink fabric)"
                )
            if deviation is None:
                return fabric, False
        if _monotonic() - started >= FABRIC_READY_TIMEOUT_S:
            raise GpuDeviceGateError(
                f"NVIDIA fabric not ready within {FABRIC_READY_TIMEOUT_S}s "
                f"({multi_gpu_mode}): {deviation}"
            )
        _sleep(FABRIC_POLL_INTERVAL_S)


def guest_nvswitch_functions(root: Optional[Path] = None) -> list[str]:
    """Every guest PCI function with the LS10 NVSwitch id, as sorted canonical BDFs."""

    functions = []
    for device in sorted((root or PCI_DEVICES_ROOT).iterdir()):
        try:
            vendor = (device / "vendor").read_text(encoding="ascii").strip().lower()
            model = (device / "device").read_text(encoding="ascii").strip().lower()
        except (OSError, UnicodeDecodeError) as exc:
            raise GpuDeviceGateError(
                f"guest PCI function {device.name} is unreadable"
            ) from exc
        if (vendor, model) == NVSWITCH_PCI_ID:
            functions.append(canonical_bdf(device.name))
    return sorted(functions)


def _nvswitch_state(expected_count: int) -> list[dict[str, Any]]:
    return gpu_cc_state._provider_nvswitch_state(expected_count)


def check_guest_nvswitches(
    claims: dict[str, Any],
    multi_gpu_mode: str,
    nvswitch_count: int,
    *,
    started: float,
) -> None:
    """Stage ``gpu.nvswitch``: no guest NVSwitch for ``none``/``nvle``; for ``protected-pcie``
    exactly the signed slots, with NSCQ reporting all ``nvswitch_count`` switches ``LOCKED``
    within the fabric deadline."""

    functions = guest_nvswitch_functions()
    if multi_gpu_mode != "protected-pcie":
        if functions:
            raise GpuDeviceGateError(
                f"guest NVSwitch functions {functions} are visible under the "
                f"{multi_gpu_mode} profile"
            )
        return
    slots = [
        canonical_bdf(slot)
        for slot in claims.get("expected_guest_nvswitch_slots") or []
    ]
    if len(slots) != nvswitch_count or functions != slots:
        raise GpuDeviceGateError(
            f"guest NVSwitch functions {functions} differ from the signed slots {slots}"
        )
    while True:
        try:
            switches = _nvswitch_state(nvswitch_count)
            unlocked = [
                item
                for item in switches
                if item.get("tnvl_status") != gpu_cc_state.NSCQ_TNVL_LOCKED
            ]
            if len(switches) != nvswitch_count:
                deviation = (
                    f"NSCQ reported {len(switches)} of {nvswitch_count} NVSwitches"
                )
            elif unlocked:
                raw = unlocked[0].get("tnvl_status")
                deviation = (
                    f"NVSwitch {unlocked[0].get('uuid')} TNVL status {raw!r} "
                    f"({gpu_cc_state.NSCQ_TNVL_STATES.get(raw, 'unknown')}), not LOCKED"
                )
            else:
                return
        # A failed read (the reader exits 1 on any NSCQ error) is not-ready until the deadline.
        except Exception as exc:  # noqa: BLE001
            deviation = f"NSCQ switch state unavailable: {exc}"
        if _monotonic() - started >= FABRIC_READY_TIMEOUT_S:
            raise GpuDeviceGateError(
                f"NVSwitches not locked within {FABRIC_READY_TIMEOUT_S}s: {deviation}"
            )
        _sleep(FABRIC_POLL_INTERVAL_S)


def parse_verified_launch_state(document: Any) -> tuple[dict[str, Any], str]:
    """Parse the signed verified-state envelope into exact claims by its schema; any other schema
    fails closed."""

    if not isinstance(document, dict):
        raise GpuDeviceGateError("verified GPU launch state must be an object")
    schema = document.get("schema")
    if schema in SIGNED_WORKLOAD_CLAIMS_SCHEMAS:
        workload_envelope = parse_exact_signed_workload_gpu_claims(document)
        return (
            workload_envelope.claims.model_dump(
                mode="json", exclude_none=True, by_alias=True
            ),
            workload_envelope.claims_sha256,
        )
    if schema == LEGACY_SIGNED_CLAIMS_SCHEMA:
        envelope = parse_exact_signed_gpu_claims(document)
        return (
            envelope.claims.model_dump(mode="json", exclude_none=True, by_alias=True),
            envelope.claims_sha256,
        )
    raise GpuDeviceGateError("verified GPU launch state schema is unknown")


def boot_nonce_sha256(boot_nonce: str) -> str:
    """sha256 of the 32 raw bytes of a boot nonce (the SPDM nonce of the boot evidence)."""

    return hashlib.sha256(bytes.fromhex(boot_nonce)).hexdigest()


def device_readiness_document(
    claims: dict[str, Any],
    qualified: list[str],
    boot_nonce_digest: str,
) -> dict[str, Any]:
    """Readiness document version 3 with only its own lineage's keys and ``boot_nonce_sha256``,
    which matches the serial log to the collection without exposing the nonce."""

    lineage = (
        {
            "lease_id": claims["lease_id"],
            "lease_generation": claims["lease_generation"],
        }
        if claims.get("schema") in WORKLOAD_CLAIMS_SCHEMAS
        else {"reservation_id": claims["reservation_id"]}
    )
    return {
        "schema": READINESS_SCHEMA,
        "version": READINESS_VERSION,
        **lineage,
        "gpu_bdfs": claims["gpu_bdfs"],
        "gpu_uuids": claims["gpu_uuids"],
        "qualified_cdi_devices": qualified,
        "topology_fingerprint": claims["topology_fingerprint"],
        "boot_nonce_sha256": boot_nonce_digest,
    }


def validate_devices(
    claims: dict[str, Any],
    source_manifest: dict[str, Any],
    inventory: list[dict[str, str]],
    fabric_state: dict[str, tuple[str, str]],
    *,
    fabric_manager_active: bool,
) -> None:
    if claims.get("schema") in WORKLOAD_CLAIMS_SCHEMAS:
        # The guest sees no host BDFs: the device at expected_guest_pci_slots[i] must carry the UUID
        # the claims pair with the i-th smallest host BDF.
        try:
            expected_view = expected_guest_device_view(claims)
        except ValueError as exc:
            raise GpuDeviceGateError(str(exc)) from exc
        actual = [(item["bdf"], item["uuid"]) for item in inventory]
        expected = [
            (item["guest_pci_slot"], item["gpu_uuid"]) for item in expected_view
        ]
        if actual != expected:
            seen = {item["uuid"] for item in inventory}
            raise GpuDeviceGateError(
                "visible NVIDIA guest-slot/UUID inventory differs from the "
                "signed workload slot map",
                gpu_uuids=[uuid for uuid in claims["gpu_uuids"] if uuid not in seen],
            )
    else:
        actual_bdfs = [item["bdf"] for item in inventory]
        actual_uuids = sorted(item["uuid"] for item in inventory)
        if actual_bdfs != claims["gpu_bdfs"] or actual_uuids != claims["gpu_uuids"]:
            raise GpuDeviceGateError(
                "visible NVIDIA BDF/UUID inventory differs from the signed reservation"
            )
    expected_driver = source_manifest["nvidia_driver_version"]
    if any(item["driver_version"] != expected_driver for item in inventory):
        raise GpuDriverVersionError(
            "visible NVIDIA driver differs from the measured artifact source identity"
        )
    # Per-workload claims name the profile ``profile_id``, V1 claims ``gpu_profile_id``.
    profile = source_manifest["profiles"][
        (
            claims["profile_id"]
            if claims.get("schema") in WORKLOAD_CLAIMS_SCHEMAS
            else claims["gpu_profile_id"]
        )
    ]
    expected_identifiers = set(profile["expected_gpu_identifiers"])
    if set(claims["gpu_identifiers"]) != expected_identifiers:
        raise GpuDeviceGateError(
            "signed GPU identifiers differ from the measured profile"
        )
    normalized_models = {_normalized_model(item["model"]) for item in inventory}
    if any(
        not any(identifier.replace("_", "") in model for model in normalized_models)
        for identifier in expected_identifiers
    ):
        raise GpuDeviceGateError(
            "visible NVIDIA model differs from the signed GPU identifiers"
        )
    # The guest FM runs only under protected-pcie; nvle (host FM) and none must see it inactive, and
    # nvle still needs every GPU registered. An unexpectedly active manager fails closed too.
    mode = profile.get("multi_gpu_mode")
    if mode not in {"none", "protected-pcie", "nvle"}:
        raise GpuDeviceGateError("measured GPU profile carries no valid multi-GPU mode")
    if mode == "protected-pcie":
        if not fabric_manager_active:
            raise GpuFabricError("NVIDIA Fabric Manager is not active")
    elif fabric_manager_active:
        raise GpuFabricError(
            "NVIDIA Fabric Manager is active but the measured profile "
            f"(multi-GPU mode {mode}) must run without it"
        )
    if mode in {"protected-pcie", "nvle"}:
        deviation = fabric_deviation(fabric_state, claims["gpu_uuids"])
        if deviation is not None:
            raise GpuFabricError(deviation)
    else:
        deviation = registered_fabric_deviation(
            fabric_state, claims["gpu_uuids"], inventory
        )
        if deviation is not None:
            raise GpuFabricError(deviation)


def require_ecc(output: str, gpu_uuids: list[str]) -> None:
    """Every claimed GPU runs with ECC on and keeps it on at its next reset.

    ``output`` is ``nvidia-smi``'s UUID, current and pending ECC mode. A GPU keeps the mode across
    resets and guests, and root in a guest may change it, so an earlier guest could have left it off.
    """

    modes: dict[str, tuple[str, str]] = {}
    off, unreadable = [], []
    for line in output.splitlines():
        if not line.strip():
            continue
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 3:
            raise GpuDeviceGateError("nvidia-smi returned a malformed ECC mode")
        modes[canonical_uuid(fields[0])] = (fields[1], fields[2])
    for uuid in gpu_uuids:
        current, pending = modes.get(uuid, ("", ""))
        text = f"device {uuid}: current {current!r}, pending {pending!r}"
        if "Disabled" in (current, pending):
            off.append((uuid, text))
        elif (current, pending) != ("Enabled", "Enabled"):
            unreadable.append((uuid, text))
    if off:
        raise GpuEccOffError(
            "ECC is not on for " + "; ".join(text for _, text in off),
            gpu_uuids=[uuid for uuid, _ in off],
        )
    if unreadable:
        raise GpuDeviceGateError(
            "the ECC mode can't be read: " + "; ".join(text for _, text in unreadable),
            gpu_uuids=[uuid for uuid, _ in unreadable],
        )


async def collect_boot_evidence(
    server_id: str,
    boot_nonce: str,
    gpu_uuids: list[str],
    *,
    multi_gpu_mode: str = "none",
    nvswitch_count: int = 0,
) -> list[dict[str, Any]]:
    """Collect the boot evidence under ``boot_nonce`` (a smoke test; nothing verifies it here):
    GPUs and switches for ``protected-pcie``, GPUs only otherwise. Returns the GPU items.
    """

    from chutes_agent.registration import _gpu_evidence, _gpu_fabric_evidence

    if multi_gpu_mode == "protected-pcie":
        evidence, _switches = await _gpu_fabric_evidence(
            server_id, boot_nonce, gpu_uuids, nvswitch_count
        )
    else:
        evidence = await _gpu_evidence(server_id, boot_nonce, gpu_uuids)
    if not isinstance(evidence, list):
        raise GpuDeviceGateError("NVIDIA evidence is not a device list")
    return evidence


def validate_evidence(
    claims: dict[str, Any],
    evidence: list[dict[str, Any]],
) -> None:
    if len(evidence) != len(claims["gpu_uuids"]):
        raise GpuDeviceGateError(
            "NVIDIA evidence count differs from the assigned UUID set"
        )
    observed: list[str] = []
    for item in evidence:
        if not isinstance(item, dict) or not isinstance(item.get("certificate"), str):
            raise GpuDeviceGateError("NVIDIA evidence certificate is missing")
        try:
            certificate = base64.b64decode(item["certificate"], validate=True)
        except (TypeError, ValueError) as exc:
            raise GpuDeviceGateError(
                "NVIDIA evidence certificate is not canonical base64"
            ) from exc
        observed.append(hashlib.sha256(certificate).hexdigest())
    if sorted(observed) != claims["gpu_attestation_certificate_sha256s"]:
        raise GpuDeviceGateError(
            "NVIDIA evidence certificate identities differ from the reservation"
        )


def _nvml_index_uuids() -> list[str]:
    """Visible NVIDIA UUIDs in raw NVML enumeration order (never sorted)."""

    import pynvml

    pynvml.nvmlInit()
    try:
        values = []
        for index in range(pynvml.nvmlDeviceGetCount()):
            raw = pynvml.nvmlDeviceGetUUID(pynvml.nvmlDeviceGetHandleByIndex(index))
            values.append(
                canonical_uuid(raw.decode() if isinstance(raw, bytes) else str(raw))
            )
        return values
    finally:
        pynvml.nvmlShutdown()


def bind_workload_evidence(
    claims: dict[str, Any],
    evidence: list[dict[str, Any]],
    nvml_index_uuids: list[str],
) -> None:
    """Check the evidence and UUID input before registration: the visible UUID set must equal the
    claims, and certificate material must be well-formed, unique and complete. The SDK's items carry
    no UUID; the provider orders them by claimed UUID before signing."""

    if sorted(nvml_index_uuids) != claims["gpu_uuids"]:
        raise GpuDeviceGateError("NVML inventory differs from the assigned UUID set")
    if len(evidence) != len(nvml_index_uuids):
        raise GpuDeviceGateError(
            "NVIDIA evidence count differs from the visible device set"
        )
    observed_certificates: set[str] = set()
    for gpu_uuid, item in zip(nvml_index_uuids, evidence, strict=True):
        if not isinstance(item, dict) or not isinstance(item.get("certificate"), str):
            raise GpuDeviceGateError("NVIDIA evidence certificate is missing")
        try:
            certificate = base64.b64decode(item["certificate"], validate=True)
        except (TypeError, ValueError) as exc:
            raise GpuDeviceGateError(
                "NVIDIA evidence certificate is not canonical base64"
            ) from exc
        certificate_sha256 = hashlib.sha256(certificate).hexdigest()
        if certificate_sha256 in observed_certificates:
            raise GpuDeviceGateError(
                f"NVIDIA evidence repeats a certificate identity at {gpu_uuid}"
            )
        observed_certificates.add(certificate_sha256)


def assigned_cdi_document(
    generated: dict[str, Any],
    assigned_uuids: list[str],
) -> tuple[dict[str, Any], list[str]]:
    if not isinstance(generated, dict) or generated.get("kind") != "nvidia.com/gpu":
        raise GpuDeviceGateError("generated CDI document has the wrong device kind")
    devices = generated.get("devices")
    if not isinstance(devices, list):
        raise GpuDeviceGateError("generated CDI document has no device list")
    by_name: dict[str, dict[str, Any]] = {}
    for item in devices:
        if not isinstance(item, dict) or not isinstance(item.get("name"), str):
            raise GpuDeviceGateError("generated CDI device entry is malformed")
        name = item["name"]
        if name in by_name:
            raise GpuDeviceGateError("generated CDI document contains duplicate names")
        by_name[name] = item
    assigned = set(assigned_uuids)
    unknown = set(by_name) - assigned - {"all"}
    missing = assigned - set(by_name)
    if unknown or missing:
        raise GpuDeviceGateError(
            f"generated CDI UUID set differs from reservation "
            f"(missing={sorted(missing)}, unknown={sorted(unknown)})"
        )
    filtered = {
        **generated,
        "devices": [by_name[uuid] for uuid in assigned_uuids],
    }
    qualified = [f"nvidia.com/gpu={uuid}" for uuid in assigned_uuids]
    if any(name.endswith("=all") for name in qualified):
        raise GpuDeviceGateError("assigned-only CDI inventory cannot contain all")
    filtered = normalize_cdi_document_for_runtime(filtered)
    return filtered, qualified


# The pinned podman's CDI library loads 0.6.0; nvidia-ctk stamps versions under newer rules, so the
# document is reduced to the 0.6.0 schema by allow-list. Anything outside it fails closed.
RUNTIME_MAX_CDI_VERSION = "0.6.0"
_CDI_SPEC_KEYS = {"cdiVersion", "kind", "annotations", "devices", "containerEdits"}
_CDI_DEVICE_KEYS = {"name", "annotations", "containerEdits"}
_CDI_EDIT_KEYS = {"env", "deviceNodes", "hooks", "mounts"}
# CDI 0.7.0 additions the assigned GPU never needs: group injection for non-world-writable
# nodes (only the DRM nodes carry one) and Intel RDT. Dropping them cannot widen access.
_CDI_EDIT_KEYS_DROPPED = {"additionalGids", "intelRdt"}
_CDI_DEVICE_NODE_KEYS = {
    "path",
    "hostPath",
    "type",
    "major",
    "minor",
    "fileMode",
    "permissions",
    "uid",
    "gid",
}
_CDI_MOUNT_KEYS = {"hostPath", "containerPath", "options", "type"}
_CDI_HOOK_KEYS = {"hookName", "path", "args", "env", "timeout"}


def _cdi_version_tuple(value: Any) -> tuple[int, ...]:
    if not isinstance(value, str) or not re.fullmatch(r"\d+\.\d+\.\d+", value):
        raise GpuDeviceGateError(
            f"generated CDI document has a malformed cdiVersion: {value!r}"
        )
    return tuple(int(part) for part in value.split("."))


def _normalize_cdi_edits(edits: Any, where: str) -> dict[str, Any]:
    if edits is None:
        return {}
    if not isinstance(edits, dict):
        raise GpuDeviceGateError(
            f"generated CDI {where} containerEdits is not a mapping"
        )
    unknown = set(edits) - _CDI_EDIT_KEYS - _CDI_EDIT_KEYS_DROPPED
    if unknown:
        raise GpuDeviceGateError(
            f"generated CDI {where} containerEdits uses fields outside the runtime schema: "
            f"{sorted(unknown)}"
        )
    normalized: dict[str, Any] = {}
    for key, allowed in (
        ("deviceNodes", _CDI_DEVICE_NODE_KEYS),
        ("mounts", _CDI_MOUNT_KEYS),
        ("hooks", _CDI_HOOK_KEYS),
    ):
        items = edits.get(key)
        if items is None:
            continue
        if not isinstance(items, list) or not all(
            isinstance(item, dict) for item in items
        ):
            raise GpuDeviceGateError(f"generated CDI {where} {key} is malformed")
        for item in items:
            extra = set(item) - allowed
            if extra:
                raise GpuDeviceGateError(
                    f"generated CDI {where} {key} entry uses fields outside the runtime "
                    f"schema: {sorted(extra)}"
                )
        normalized[key] = items
    if edits.get("env") is not None:
        if not isinstance(edits["env"], list):
            raise GpuDeviceGateError(f"generated CDI {where} env is malformed")
        normalized["env"] = edits["env"]
    return normalized


def _minimum_cdi_version(document: dict[str, Any]) -> str:
    """The CDI 0.6.x library's minimum-required-version rules for a 0.6.0-schema document."""
    edits = [document.get("containerEdits") or {}] + [
        device.get("containerEdits") or {} for device in document["devices"]
    ]
    kind = document.get("kind") or ""
    vendor, _, klass = kind.partition("/")
    if document.get("annotations") or any(
        device.get("annotations") for device in document["devices"]
    ):
        return "0.6.0"
    if vendor and "." in klass:
        return "0.6.0"
    if any(not device["name"][:1].isalpha() for device in document["devices"]):
        return "0.5.0"
    if any(
        node.get("hostPath") for edit in edits for node in edit.get("deviceNodes") or []
    ):
        return "0.5.0"
    if any(mount.get("type") for edit in edits for mount in edit.get("mounts") or []):
        return "0.4.0"
    return "0.3.0"


def normalize_cdi_document_for_runtime(document: dict[str, Any]) -> dict[str, Any]:
    unknown = set(document) - _CDI_SPEC_KEYS
    if unknown:
        raise GpuDeviceGateError(
            f"generated CDI document uses top-level fields outside the runtime schema: {sorted(unknown)}"
        )
    generated_version = _cdi_version_tuple(document.get("cdiVersion"))
    devices = []
    for device in document["devices"]:
        extra = set(device) - _CDI_DEVICE_KEYS
        if extra:
            raise GpuDeviceGateError(
                f"generated CDI device uses fields outside the runtime schema: {sorted(extra)}"
            )
        entry = {"name": device["name"]}
        if device.get("annotations"):
            entry["annotations"] = device["annotations"]
        entry["containerEdits"] = _normalize_cdi_edits(
            device.get("containerEdits"), f"device {device['name']}"
        )
        devices.append(entry)
    normalized: dict[str, Any] = {"cdiVersion": None, "kind": document["kind"]}
    if document.get("annotations"):
        normalized["annotations"] = document["annotations"]
    normalized["devices"] = devices
    normalized["containerEdits"] = _normalize_cdi_edits(
        document.get("containerEdits"), "spec"
    )
    version = _minimum_cdi_version(normalized)
    if _cdi_version_tuple(version) > _cdi_version_tuple(RUNTIME_MAX_CDI_VERSION):
        raise GpuDeviceGateError(
            f"assigned CDI document needs CDI {version}, above the runtime's {RUNTIME_MAX_CDI_VERSION}"
        )
    # Never stamp a version below what the toolkit itself required for the same content set;
    # only a document that dropped newer fields moves down.
    normalized["cdiVersion"] = version
    if generated_version <= _cdi_version_tuple(RUNTIME_MAX_CDI_VERSION):
        normalized["cdiVersion"] = max(
            (version, document["cdiVersion"]), key=_cdi_version_tuple
        )
    return normalized


def _atomic_json(path: Path, document: dict[str, Any], mode: int = 0o600) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o755)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        os.fchmod(descriptor, mode)
        with os.fdopen(descriptor, "w", encoding="ascii") as handle:
            json.dump(
                document,
                handle,
                ensure_ascii=True,
                allow_nan=False,
                separators=(",", ":"),
                sort_keys=True,
            )
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


def generate_assigned_cdi(
    claims: dict[str, Any],
    *,
    destination: Path,
    generated_path: Path,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> list[str]:
    command = [
        "nvidia-ctk",
        "cdi",
        "generate",
        "--device-name-strategy=uuid",
        # Otherwise the toolkit adds additionalGIDs (CDI 0.7.0) for the DRM nodes.
        "--feature-flag=no-additional-gids-for-device-nodes",
        f"--output={generated_path}",
    ]
    for uuid in claims["gpu_uuids"]:
        command.append(f"--device-id={uuid}")
    _run(command, runner=runner)
    try:
        generated = yaml.safe_load(generated_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise GpuDeviceGateError("cannot parse generated NVIDIA CDI document") from exc
    document, qualified = assigned_cdi_document(generated, claims["gpu_uuids"])
    _atomic_json(destination, document, mode=0o644)
    generated_path.unlink(missing_ok=True)
    print(
        "assigned CDI written: "
        f"{destination} cdiVersion={document.get('cdiVersion')} "
        f"devices={[item.get('name') for item in document.get('devices', [])]} "
        f"generated_cdiVersion={generated.get('cdiVersion')}",
        flush=True,
    )
    return qualified


# The measured containers.conf pins ``cdi_spec_dirs`` to /var/run/cdi; the gate proves neither CDI
# default directory holds another spec.
DEFAULT_CDI_OUTPUT = Path("/var/run/cdi/nvidia.json")
DEFAULT_CDI_DIRECTORIES: tuple[Path, ...] = (Path("/etc/cdi"), Path("/var/run/cdi"))


def _same_path(candidate: Path, output: Path) -> bool:
    try:
        return candidate.resolve() == output.resolve()
    except OSError:
        return False


def require_clean_cdi_directories(
    output: Path,
    *,
    default_directories: tuple[Path, ...] = DEFAULT_CDI_DIRECTORIES,
) -> None:
    """Fail closed unless the only CDI specification the runtime can resolve is ``output``.

    A previously written ``output`` (a gate re-run in the same boot) is not "extra"; anything
    else in a default directory or next to ``output`` is.
    """
    for directory in default_directories:
        if not directory.exists():
            continue
        extras = sorted(
            str(path) for path in directory.iterdir() if not _same_path(path, output)
        )
        if extras:
            raise GpuDeviceGateError(
                f"untrusted extra CDI specification exists in {directory}: {extras}"
            )
    output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    extras = sorted(
        str(path) for path in output.parent.iterdir() if not _same_path(path, output)
    )
    if extras:
        raise GpuDeviceGateError(
            f"assigned CDI directory contains extra specifications: {extras}"
        )


def load_verified_state(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    try:
        envelope_document = json.loads(path.read_text(encoding="ascii"))
        claims, _claims_sha256 = parse_verified_launch_state(envelope_document)
        source = json.loads(
            Path("/etc/chutes-gpu/artifact-source.json").read_text(encoding="ascii")
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise GpuDeviceGateError("verified GPU launch state is unavailable") from exc
    return claims, source


def check_devices(
    claims: dict[str, Any],
    source_manifest: dict[str, Any],
    *,
    stage: Callable[[str], None],
    fabric_reader: Optional[Callable[..., tuple]] = None,
    ecc: bool = False,
) -> str:
    """Every check of the visible GPUs against the signed claims and the measured record, then the boot
    evidence; the nonce of that evidence. ``fabric_reader`` takes the place of ``await_fabric`` in a
    guest that starts its Fabric Manager itself (an owner VM's stage 0). ``ecc`` also requires ECC on
    every GPU (``require_ecc``)."""

    stage("gpu.inventory")
    inventory = parse_nvidia_inventory(
        _run(
            [
                "nvidia-smi",
                "--query-gpu=pci.bus_id,uuid,driver_version,name",
                "--format=csv,noheader",
            ]
        )
    )
    stage("gpu.fabric")
    # One deadline, counted from here, bounds the fabric and switch polls.
    cc_mode, cc_switches = gpu_cc_state.measured_fabric_posture(claims, source_manifest)
    fabric_started = _monotonic()
    fabric, fabric_active = (fabric_reader or await_fabric)(
        cc_mode, claims["gpu_uuids"], started=fabric_started
    )
    stage("gpu.identity")
    validate_devices(
        claims,
        source_manifest,
        inventory,
        fabric,
        fabric_manager_active=fabric_active,
    )
    if ecc:
        stage("gpu.ecc")
        require_ecc(
            _run(
                [
                    "nvidia-smi",
                    "--query-gpu=uuid,ecc.mode.current,ecc.mode.pending",
                    "--format=csv,noheader",
                ]
            ),
            claims["gpu_uuids"],
        )
    stage("gpu.nvswitch")
    check_guest_nvswitches(claims, cc_mode, cc_switches, started=fabric_started)
    # The record's CC posture (switch state or per-GPU NVLE state) is checked before any evidence.
    stage("gpu.cc_state")
    cc_reading = gpu_cc_state.read_guest_cc_state(
        multi_gpu_mode=cc_mode,
        nvswitch_count=cc_switches,
        gpu_uuids=claims["gpu_uuids"],
    )
    gpu_cc_state.require_expected_cc_state(
        cc_reading,
        multi_gpu_mode=cc_mode,
        nvswitch_count=cc_switches,
        gpu_uuids=claims["gpu_uuids"],
    )
    stage("gpu.evidence")
    # A per-boot random nonce the host never learns (never the
    # host-known claims_sha256); the evidence stays in the guest.
    boot_nonce = secrets.token_hex(32)
    evidence = asyncio.run(
        collect_boot_evidence(
            claims["server_id"],
            boot_nonce,
            claims["gpu_uuids"],
            multi_gpu_mode=cc_mode,
            nvswitch_count=cc_switches,
        )
    )
    stage("gpu.evidence_binding")
    if claims.get("schema") in WORKLOAD_CLAIMS_SCHEMAS:
        bind_workload_evidence(claims, evidence, _nvml_index_uuids())
    else:
        validate_evidence(claims, evidence)
    return boot_nonce


def main(
    argv: list[str] | None = None,
    *,
    report_stage: Callable[[str], None] | None = None,
) -> int:
    from chutes_agent import gpu_start_failure

    step = "gpu.launch"

    def stage(name: str) -> None:
        nonlocal step
        step = name
        gpu_start_failure.note(step)
        if report_stage is not None:
            report_stage(name)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verified-state",
        type=Path,
        default=Path("/run/chutes-gpu/verified-claims.json"),
    )
    parser.add_argument(
        "--source-manifest",
        type=Path,
        default=Path("/etc/chutes-gpu/artifact-source.json"),
    )
    parser.add_argument(
        "--cdi-output",
        type=Path,
        default=DEFAULT_CDI_OUTPUT,
    )
    parser.add_argument(
        "--readiness-output",
        type=Path,
        default=Path("/run/chutes-gpu/device-readiness.json"),
    )
    args = parser.parse_args(argv)
    gpu_start_failure.note(step)
    try:
        envelope_document = json.loads(args.verified_state.read_text(encoding="ascii"))
        claims, _claims_sha256 = parse_verified_launch_state(envelope_document)
        source_manifest = json.loads(args.source_manifest.read_text(encoding="ascii"))
        # A GPU keeps its ECC mode, and the root of a VM that had it before may have turned it off.
        boot_nonce = check_devices(claims, source_manifest, stage=stage, ecc=True)
        stage("gpu.cdi")
        require_clean_cdi_directories(args.cdi_output)
        generated = args.readiness_output.with_name("nvidia-generated.yaml")
        qualified = generate_assigned_cdi(
            claims,
            destination=args.cdi_output,
            generated_path=generated,
        )
        _atomic_json(
            args.readiness_output,
            device_readiness_document(claims, qualified, boot_nonce_sha256(boot_nonce)),
        )
        stage("gpu.ready")
    except (
        GpuDeviceGateError,
        GpuCcStateError,
        OSError,
        UnicodeDecodeError,
        json.JSONDecodeError,
        ValueError,
    ) as exc:
        gpu_start_failure.note(step, exc)
        print(f"GPU device/CDI gate failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    # Run as a program this file is another module than the one the rest imports, with error classes of its
    # own, and ``failure_code`` would not know them.
    from chutes_agent.gpu_devices import main as run

    raise SystemExit(run())
