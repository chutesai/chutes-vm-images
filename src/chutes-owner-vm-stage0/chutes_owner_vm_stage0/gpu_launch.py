"""The signed launch of an owner VM with GPUs, and what stage 0 proves of the GPUs before the claim.

A GPU stage 0 boots on a GPU lease. Its config disk carries the lease's signed claims
(``chutes.gpu-workload-launch-claims.v2``) in the form every GPU guest gets, so the checks are the ones
the GPU guests share:

1. ``verified_launch`` (the boot gate, before networking): the signature, this boot's kernel command line
   and root, and the measured record of this image (``SOURCE``: its GPU profiles, driver release and
   launch key).
2. ``check_gpus`` (``owner-vm-gpu.service``, after the driver holds every GPU): the visible GPUs are the
   claimed ones in their slots, ECC is on, confidential mode is the profile's, a whole board's links are
   up and its NVSwitches locked, and NVIDIA's evidence can be collected. The unit leaves its result
   (``record_result``); a step that failed is told to the Chutes validator before the VM resets.
3. The registration sends the evidence of GPUs and switches to the Chutes validator
   (``backend_bm.BareMetalBackend.register``). Then the GPUs accept work.
4. ``evidence``: the owner's client reads the same evidence on 8443, fresh under its own nonce and this
   boot's TLS key, before it sends the claim.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from chutes_agent.gpu_start_failure import (
    CODES,
    REGISTRATION_FAILED,  # noqa: F401 - backend_bm
    failure_code,  # noqa: F401 - gpu
)

SOURCE = Path("/etc/chutes-gpu/artifact-source.json")
# As on the GPU guests' owner route; the owner's client waits a little longer.
EVIDENCE_TIMEOUT_S = 110
_NONCE = re.compile(r"[0-9a-f]{64}")
_REQUESTS = asyncio.Semaphore(2)


RESULT = "gpu-result.json"  # in the secret tmpfs


def record_result(directory: Path, failure: Optional[str]) -> None:
    """What ``owner-vm-gpu.service`` found, for the serving process: a failure code, or None."""
    descriptor = os.open(
        directory / RESULT,
        os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW | os.O_CLOEXEC,
        0o600,
    )
    with os.fdopen(descriptor, "w", encoding="ascii") as handle:
        json.dump({"failure": failure}, handle)


def start_failure(directory: Path) -> Optional[str]:
    """The recorded failure code, or None once the GPUs were proven. Without a result it raises."""
    from chutes_vm_guest.boot import read_regular

    result = json.loads(read_regular(str(directory / RESULT), 256))
    if set(result) != {"failure"} or result["failure"] not in (
        None,
        *CODES,
    ):
        raise ValueError("the GPU check left no result")
    return result["failure"]


def in_image() -> bool:
    """Whether this image is a GPU stage 0: its measured root has the GPU record."""
    return SOURCE.is_file()


def verified_launch(root: Path, settings: dict) -> tuple:
    """(claims, envelope, registration settings) of the GPU launch on the config disk at ``root``."""
    from chutes_agent import gpu_boot_gate as gate
    from chutes_agent.gpu_cc_state import load_artifact_source
    from chutes_agent.gpu_workload_claims import OWNER_WORKLOAD_CLAIMS_SCHEMA
    from chutes_vm_guest.boot import read_regular

    command_line = read_regular("/proc/cmdline", 8192).decode("ascii")
    key_id = load_artifact_source(SOURCE)["launch_public_key_id"]
    _mode, envelope, environment = gate.verify_boot(
        command_line=command_line,
        config_dir=root,
        public_key_path=Path(settings["launch_key_directory"]) / f"{key_id}.pub",
        source_manifest_path=SOURCE,
        kernel_lock=gate.KERNEL_LOCK_TOKENS,
    )
    claims = envelope["claims"]
    if claims["schema"] != OWNER_WORKLOAD_CLAIMS_SCHEMA:
        raise ValueError("a GPU stage 0 starts owner VMs only")
    if envelope["launch_public_key_epoch"] < settings["minimum_key_epoch"]:
        raise ValueError("the launch key epoch is below the measured minimum")
    if f"verity.roothash={claims['verity_root_hash']}" not in command_line.split():
        raise ValueError("the claims name another root")
    return claims, envelope, environment


def launch_age(claims: dict) -> dict:
    """How old the launch is at the boot gate, and the monotonic clock then. The gate has just found the wall
    clock within the launch's times, or this VM would reset."""
    issued = datetime.fromisoformat(claims["issued_at"])
    age = datetime.now(timezone.utc) - issued
    return {"seconds": int(age.total_seconds()), "uptime": int(time.monotonic())}


def check_gpus(claims: dict, *, stage: Callable[[str], None]) -> None:
    """The device gate of every GPU guest, with this stage's own Fabric Manager. Raises on a deviation."""
    from chutes_agent import gpu_devices
    from chutes_agent.gpu_cc_state import load_artifact_source
    from chutes_owner_vm_stage0 import gpu

    def fabric(mode, _uuids, *, started):  # gpu.start has waited for the links
        active = gpu.fabric_manager_active()
        if mode == "protected-pcie" and not active:
            raise gpu.GpuError("the Fabric Manager is not active")
        return gpu_devices.read_fabric_state(), active

    gpu_devices.check_devices(
        claims, load_artifact_source(SOURCE), stage=stage, fabric_reader=fabric, ecc=True
    )


async def evidence(claims: dict, spki_sha256: str, nonce: str) -> dict:
    """The ``chutes.gpu-owner-evidence.v1`` document for the owner's client. ``ValueError`` for a nonce
    that is not 32 bytes of lowercase hex."""
    from chutes_agent.owner_evidence import evidence_document
    from chutes_vm_guest.gpu import placement_binding

    if not _NONCE.fullmatch(nonce):
        raise ValueError("the nonce is 32 bytes of lowercase hex")
    if _REQUESTS.locked():
        raise RuntimeError("the GPU evidence is being collected")
    async with _REQUESTS:
        try:
            return await asyncio.wait_for(
                evidence_document(
                    claims, placement_binding(claims, spki_sha256), nonce
                ),
                timeout=EVIDENCE_TIMEOUT_S,
            )
        except Exception as exc:  # NVIDIA's library raises its own errors
            raise RuntimeError(f"no GPU evidence: {type(exc).__name__}") from exc
