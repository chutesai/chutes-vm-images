#!/usr/bin/env python3
"""Regenerate the golden predictor-input lock.

``tests/host/golden/gpu_platform_measurement_inputs_v1.json`` records the sha256 of the canonical
JSON of ``build_measurement_platform_gpu_qemu_shape(...)`` (the complete QEMU input of the ACPI dump
and the predictor) for every active shape of the committed contract, for the RTX PRO 6000 TDX
profile's two 1-GPU shapes (from the byte-frozen contract that has them active) and for the
test-local templates the ACPI surrogate tables serve. The lock pins predictor input to prediction across
source changes without running the predictor.

Before a builder change, run with ``--committed-only --output <scratch file>``; apply the change and
run without options: the RTX PRO 6000 TDX entries must come out byte-identical. From the repository
root:

    python tests/fixtures/regenerate_gpu_platform_measurement_golden.py [--check]
        [--committed-only] [--output PATH]
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

FIXTURES = Path(__file__).resolve().parent
REPO_ROOT = FIXTURES.parents[1]
GOLDEN = (
    REPO_ROOT / "tests" / "host" / "golden" / "gpu_platform_measurement_inputs_v1.json"
)
FIXTURE_CONTRACT = FIXTURES / "gpu_platform_profile_contract_v1.json"
RTXPRO_1GPU_CONTRACT = FIXTURES / "gpu_platform_profile_contract_rtxpro_1gpu_v1.json"
SCHEMA = "chutes.gpu-platform-measurement-inputs-golden.v1"
RTXPRO_TDX_PROFILE = "rtxpro6000se-8gpu-008"
# The RTX PRO 6000 TDX profile admits only its two 1-GPU shapes (in the frozen contract), both kept
# in full, as is every committed active shape.
REPRESENTATIVE_SHAPES = (
    f"{RTXPRO_TDX_PROFILE}/{RTXPRO_TDX_PROFILE}-1gpu-n0",
    f"{RTXPRO_TDX_PROFILE}/{RTXPRO_TDX_PROFILE}-1gpu-n1",
)
FIXTURE_TEMPLATE = ("b200-8gpu", "b200-8gpu-8gpu-n00001111")
EIGHT_GPU_SLOTS = (
    "0000:81:00.0",
    "0000:82:00.0",
    "0000:83:00.0",
    "0000:84:00.0",
    "0000:a1:00.0",
    "0000:a2:00.0",
    "0000:a3:00.0",
    "0000:a4:00.0",
)
# Test-local 8-GPU candidates of the inactive committed profiles (never canonical): vCPUs =
# host CPUs - the 4-CPU reserve, RAM = the per-GPU VRAM x 8 and BAR2 = the characterized
# Region-2 size per GPU of ``chutes.guest.gpu.profiles`` (H200Profile: 128 CPUs, 141 GiB,
# 256 GiB; B300Profile: 192 CPUs, 288 GiB, 512 GiB); scratch as the B200 fixture template.
CANDIDATE_SHAPES = {
    "h200-8gpu": {
        "vcpus": 124,
        "memory_mib": 8 * 141 * 1024,
        "mmio64_mib": 8 * 262144,
        "scratch_gb": 2800,
    },
    "b300-8gpu": {
        "vcpus": 188,
        "memory_mib": 8 * 288 * 1024,
        "mmio64_mib": 8 * 524288,
        "scratch_gb": 2800,
    },
}
CANDIDATE_MEASUREMENT_VERSION = "1.14.0"

sys.path[:] = [
    entry for entry in sys.path if entry and Path(entry).resolve() != FIXTURES
]
_HOST_SCRIPTS = REPO_ROOT / "host-tools" / "scripts"
if str(_HOST_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_HOST_SCRIPTS))

from chutes.guest.gpu_launch import (  # noqa: E402
    GpuLaunchIdentity,
    GpuLaunchPaths,
    build_measurement_platform_gpu_qemu_shape,
)
from chutes.guest.gpu_tdx_profiles import (  # noqa: E402
    PLATFORM_PROFILE_PATH,
    PLATFORM_PROFILE_SCHEMA,
    PLATFORM_PROFILE_SCHEMA_VERSION,
    canonical_profile_bytes,
    load_gpu_platform_profile_contract,
    platform_guest_nvswitch_slot_map,
)
from chutes.guest.tdx_profiles import load_tdx_launch_contract  # noqa: E402

# The renderer's fixed paths; the direct-boot inputs are per render and never reach the
# measurement sections, so fixed placeholders stand in for them.
MEASUREMENT_PATHS = GpuLaunchPaths(
    image="/output/root.raw",
    config="/output/config.raw",
    scratch="/output/scratch.raw",
    gpu_infra=None,
    kernel="/prediction-inputs/gpu.vmlinuz",
    initrd="/prediction-inputs/gpu.initrd",
    cmdline="management_mode=platform",
    firmware="/prediction-inputs/artifacts/firmware/OVMF.inteltdx.fd",
)


def measurement_identity(profile_id: str, shape_id: str) -> GpuLaunchIdentity:
    """The renderer's measurement identity of one shape."""

    return GpuLaunchIdentity(
        process_name=f"gpu-measure-{profile_id}-{shape_id}-platform",
        pidfile="/output/qemu.pid",
        logfile="/output/qemu.log",
        guest_cid=109,
        mac="52:54:00:12:34:56",
        tap="measurement",
    )


def synthetic_bdfs(shape: Any) -> tuple[list[str], list[str]]:
    """The renderer's synthetic GPU BDFs and a shape's NVSwitch BDFs right after them."""

    gpu_bdfs = [f"0000:{index:02x}:00.0" for index in range(1, shape.gpu_count + 1)]
    switch_count = len(shape.guest_nvswitch_slot_map)
    nvswitch_bdfs = [
        f"0000:{shape.gpu_count + index:02x}:00.0"
        for index in range(1, switch_count + 1)
    ]
    return gpu_bdfs, nvswitch_bdfs


def measurement_document(profile: Any, shape: Any) -> dict[str, Any]:
    """``build_measurement_platform_gpu_qemu_shape`` for one shape with the renderer's inputs.

    A shape without NVSwitch slots passes no NVSwitch argument to the builder.
    """

    gpu_bdfs, nvswitch_bdfs = synthetic_bdfs(shape)
    switch_arguments: dict[str, Any] = {}
    if nvswitch_bdfs:
        switch_arguments = {
            "nvswitch_bdfs": nvswitch_bdfs,
            "expected_guest_nvswitch_slots": list(shape.guest_nvswitch_slot_map),
        }
    return build_measurement_platform_gpu_qemu_shape(
        profile=profile,
        shape_id=shape.shape_id,
        gpu_bdfs=gpu_bdfs,
        gpu_numa_nodes=list(shape.gpu_numa_nodes),
        expected_guest_pci_slots=list(shape.guest_pci_slot_map),
        machine_type=load_tdx_launch_contract().machine_type,
        paths=MEASUREMENT_PATHS,
        identity=measurement_identity(profile.profile_id, shape.shape_id),
        **switch_arguments,
    )


def document_sha256(document: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_profile_bytes(document)).hexdigest()


def candidate_contract_document(profile_id: str) -> dict[str, Any]:
    """A test-local contract whose only profile is the committed inactive ``profile_id``
    made ACTIVE with one 8-GPU shape (a ``protected-pcie`` profile's shape carries the
    NVSwitch slot plan of its ``nvswitch_count``)."""

    committed = json.loads(PLATFORM_PROFILE_PATH.read_text(encoding="ascii"))
    (base,) = [
        item for item in committed["profiles"] if item["profile_id"] == profile_id
    ]
    profile = copy.deepcopy(base)
    shape_id = f"{profile_id}-8gpu-n00001111"
    shape = {
        "shape_id": shape_id,
        "gpu_count": 8,
        "guest_pci_slot_map": list(EIGHT_GPU_SLOTS),
        "measurement_name": (
            f"gpu-platform-tdx-{CANDIDATE_MEASUREMENT_VERSION}-{shape_id}"
        ),
        **CANDIDATE_SHAPES[profile_id],
    }
    if profile.get("multi_gpu_mode") == "protected-pcie":
        shape["guest_nvswitch_slot_map"] = list(
            platform_guest_nvswitch_slot_map(profile["nvswitch_count"])
        )
    profile.update(status="active", shapes=[shape])
    return {
        "schema": PLATFORM_PROFILE_SCHEMA,
        "version": PLATFORM_PROFILE_SCHEMA_VERSION,
        "profiles": [profile],
        "unsupported_profiles": [],
    }


def load_candidate_profile(profile_id: str, workdir: Path) -> Any:
    """The validated candidate profile (the host loader parses the written contract)."""

    path = workdir / f"{profile_id}-candidate-contract.json"
    path.write_bytes(canonical_profile_bytes(candidate_contract_document(profile_id)))
    return load_gpu_platform_profile_contract(path).by_id(profile_id)


def committed_entries() -> list[tuple[Any, Any]]:
    contract = load_gpu_platform_profile_contract()
    return [
        (profile, shape)
        for profile in contract.profiles
        if profile.status == "active"
        for shape in profile.shapes
    ]


def rtxpro_1gpu_entries() -> list[tuple[Any, Any]]:
    """The RTX PRO 6000 TDX profile's two 1-GPU shapes, from the byte-frozen contract."""

    profile = load_gpu_platform_profile_contract(RTXPRO_1GPU_CONTRACT).by_id(
        RTXPRO_TDX_PROFILE
    )
    return [(profile, shape) for shape in profile.shapes]


def template_entries(workdir: Path) -> list[tuple[Any, Any]]:
    fixture_profile_id, fixture_shape_id = FIXTURE_TEMPLATE
    fixture = load_gpu_platform_profile_contract(FIXTURE_CONTRACT).by_id(
        fixture_profile_id
    )
    entries = [(fixture, fixture.shape_for(fixture_shape_id))]
    # A profile the committed contract makes active has its committed shapes instead.
    active = {
        profile.profile_id
        for profile in load_gpu_platform_profile_contract().profiles
        if profile.status == "active"
    }
    for profile_id in sorted(set(CANDIDATE_SHAPES) - active):
        candidate = load_candidate_profile(profile_id, workdir)
        (shape,) = candidate.shapes
        entries.append((candidate, shape))
    return entries


def golden_document(*, committed_only: bool = False) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="gpu-measurement-golden-") as workdir:
        entries = [(profile, shape, True) for profile, shape in committed_entries()]
        entries.extend(
            (profile, shape, False) for profile, shape in rtxpro_1gpu_entries()
        )
        if not committed_only:
            entries.extend(
                (profile, shape, True)
                for profile, shape in template_entries(Path(workdir))
            )
        shapes: dict[str, Any] = {}
        documents: dict[str, Any] = {}
        for profile, shape, keep in entries:
            key = f"{profile.profile_id}/{shape.shape_id}"
            if key in shapes:
                raise ValueError(f"duplicate golden entry: {key}")
            document = measurement_document(profile, shape)
            shapes[key] = {"sha256": document_sha256(document)}
            if keep or key in REPRESENTATIVE_SHAPES:
                documents[key] = document
    missing = sorted(set(REPRESENTATIVE_SHAPES) - set(documents))
    if missing:
        # A named representative missing from the committed contract means this producer is
        # stale; it fails instead of writing a smaller lock.
        raise ValueError(f"representative shapes are not committed: {missing}")
    return {
        "schema": SCHEMA,
        "contract_sha256": load_gpu_platform_profile_contract().digest_sha256,
        "shapes": shapes,
        "documents": documents,
    }


def render(document: dict[str, Any]) -> bytes:
    return (
        json.dumps(
            document, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False
        )
        + "\n"
    ).encode("ascii")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check", action="store_true", help="compare, never write (exit 1 when stale)"
    )
    parser.add_argument(
        "--committed-only",
        action="store_true",
        help="only the committed contract's active shapes (the before-change snapshot)",
    )
    parser.add_argument("--output", type=Path, default=GOLDEN)
    args = parser.parse_args()
    expected = render(golden_document(committed_only=args.committed_only))
    if args.check:
        if not args.output.is_file() or args.output.read_bytes() != expected:
            print(f"stale: {args.output}", file=sys.stderr)
            return 1
        print(f"ok: {args.output}")
        return 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(expected)
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
