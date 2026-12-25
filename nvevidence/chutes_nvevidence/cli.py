import json
import sys
from typing import Optional

import typer
from loguru import logger

from chutes_nvevidence.attestation import NvClient
from chutes_nvevidence.nvswitch_state import evidence_lock
from chutes_nvevidence.exceptions import NonceError
from chutes_nvevidence.util import validate_nonce

app = typer.Typer(no_args_is_help=True)

# ``none`` (default): GPU evidence only, keeping the SDK's Protected-PCIe refusal; ``nvle`` placements
# use it too. ``protected-pcie``: one fabric run (GPUs, then NVSwitches) under one nonce.
MULTI_GPU_MODES = ("none", "protected-pcie")
FABRIC_EVIDENCE_SCHEMA = "chutes.nvidia-fabric-evidence"
FABRIC_EVIDENCE_VERSION = 1
MAX_NVSWITCHES = 64


def _collect(
    client: NvClient,
    name: str,
    nonce: str,
    multi_gpu_mode: str,
    nvswitch_count,
    ppcie_mode_off: bool = False,
):
    """The document to print, or ``None`` on any collection failure (an SDK ``SystemExit`` too).
    Every collection holds the guest-wide evidence lock, so no two runs (the GPU registrar's, the
    agent's, the attestation service's) overlap."""

    try:
        validate_nonce(nonce)
        with evidence_lock():
            return _collect_locked(
                client, name, nonce, multi_gpu_mode, nvswitch_count, ppcie_mode_off
            )
    except NonceError as e:
        logger.error(f"Invalid nonce: {e}")
    except SystemExit as e:
        # NVIDIA's collectors exit the process on some failures (even with code 0).
        logger.error(f"NVIDIA evidence collection exited: {e.code!r}")
    except Exception as e:
        logger.error(f"Failed to gather GPU evidence:\n{e}")
    return None


def _collect_locked(
    client: NvClient, name, nonce, multi_gpu_mode, nvswitch_count, ppcie_mode_off
):
    """``_collect`` under the evidence lock."""
    if multi_gpu_mode == "protected-pcie":
        gpus, nvswitches = client.gather_fabric_evidence(name, nonce)
        if not isinstance(gpus, list) or not gpus:
            logger.error("Failed to gather GPU evidence: No evidence returned")
            return None
        if not isinstance(nvswitches, list) or len(nvswitches) != nvswitch_count:
            logger.error(
                "Failed to gather NVSwitch evidence: expected "
                f"{nvswitch_count} switch items, got "
                f"{len(nvswitches) if isinstance(nvswitches, list) else 'none'}"
            )
            return None
        return {
            "schema": FABRIC_EVIDENCE_SCHEMA,
            "version": FABRIC_EVIDENCE_VERSION,
            "gpus": gpus,
            "nvswitches": nvswitches,
        }
    if ppcie_mode_off:
        evidence = client.gather_evidence(name, nonce, ppcie_mode_off=True)
    else:
        evidence = client.gather_evidence(name, nonce)
    if not evidence or (isinstance(evidence, list) and len(evidence) == 0):
        logger.error("Failed to gather GPU evidence: No evidence returned")
        return None
    return evidence


def gather_nv_evidence(
    name: str = typer.Option(..., help="Name of the node"),
    nonce: str = typer.Option(..., help="The nonce to include in the evidence"),
    multi_gpu_mode: str = typer.Option(
        "none",
        "--multi-gpu-mode",
        help="none (GPU-only) or protected-pcie (GPUs and NVSwitches under one nonce)",
    ),
    nvswitch_count: Optional[int] = typer.Option(
        None,
        "--nvswitch-count",
        help="Exact number of NVSwitches (required with, and only with, protected-pcie)",
    ),
    ppcie_mode_off: bool = typer.Option(
        False,
        "--ppcie-mode-off",
        help="GPU-only collection with ppcie_mode=False, prod's mode (only with mode none)",
    ),
):
    if multi_gpu_mode not in MULTI_GPU_MODES:
        raise typer.BadParameter(
            f"--multi-gpu-mode must be one of {', '.join(MULTI_GPU_MODES)}"
        )
    if (multi_gpu_mode == "protected-pcie") != (nvswitch_count is not None):
        raise typer.BadParameter(
            "--nvswitch-count is required with, and only with, --multi-gpu-mode protected-pcie"
        )
    if nvswitch_count is not None and not 1 <= nvswitch_count <= MAX_NVSWITCHES:
        raise typer.BadParameter(f"--nvswitch-count must be in 1..{MAX_NVSWITCHES}")
    if ppcie_mode_off and multi_gpu_mode != "none":
        raise typer.BadParameter("--ppcie-mode-off is only for --multi-gpu-mode none")
    document = _collect(
        NvClient(), name, nonce, multi_gpu_mode, nvswitch_count, ppcie_mode_off
    )
    if document is None:
        sys.exit(1)
    print(json.dumps(document))
    sys.exit(0)


app.command(name="gather-evidence", help="Gather Nvidia GPU evidence.")(
    gather_nv_evidence
)

if __name__ == "__main__":
    app()
