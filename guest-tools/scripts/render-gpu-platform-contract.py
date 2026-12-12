#!/usr/bin/env python3
"""Render a ``chutes.gpu-platform-profile-contract.v1`` document in canonical bytes.

Every active profile's shapes are regenerated from its per-GPU-count sizing and native application
allocation, times every admissible host NUMA layout of that count (``--gpus-per-node``). A shape's
id spells its layout and its ``guest_pci_slot_map`` is that layout's NUMA/PXB plan; a
``protected-pcie`` profile's shapes also carry ``guest_nvswitch_slot_map``. An SEV-SNP document
renders one flat shape per GPU count (``<profile id>-<n>gpu-flat``, root-port slots from
``0000:01:00.0``, no NUMA layout).

    render-gpu-platform-contract.py --contract <path> [--gpus-per-node 4,4] [--check]

``--check`` exits 1 unless the file already holds the rendered bytes; without it the file is
rewritten in place.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
HOST_SCRIPTS = REPO_ROOT / "host-tools" / "scripts"
if str(HOST_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(HOST_SCRIPTS))

from chutes.guest.gpu_tdx_profiles import (  # noqa: E402
    canonical_profile_bytes,
    effective_multi_gpu_mode,
    load_gpu_platform_profile_contract,
    platform_flat_guest_pci_slot_map,
    platform_flat_shape_id,
    platform_guest_nvswitch_slot_map,
    platform_guest_pci_slot_map,
    platform_numa_layouts,
    platform_shape_id,
)

_SIZING_KEYS = ("vcpus", "memory_mib", "scratch_gb", "mmio64_mib")
_NATIVE_ALLOCATION_KEYS = (
    "application_cpu_millis",
    "application_memory_bytes",
    "cache_bytes",
)


def _measurement_prefix(shape: dict, shape_id_hint: str) -> str:
    name = shape["measurement_name"]
    if not name.endswith(f"-{shape_id_hint}"):
        raise ValueError(f"measurement name {name} does not end with {shape_id_hint}")
    return name[: -len(shape_id_hint)]


def _sizing_by_count(profile: dict) -> tuple[dict[int, dict], str]:
    sizing: dict[int, dict] = {}
    prefix = None
    for shape in profile["shapes"]:
        count = shape["gpu_count"]
        values = {key: shape[key] for key in _SIZING_KEYS}
        native = set(_NATIVE_ALLOCATION_KEYS).intersection(shape)
        if native:
            if native != set(_NATIVE_ALLOCATION_KEYS):
                raise ValueError(
                    f"{shape['shape_id']}: native application allocation is incomplete"
                )
            values.update({key: shape[key] for key in _NATIVE_ALLOCATION_KEYS})
        if sizing.setdefault(count, values) != values:
            raise ValueError(
                f"{profile['profile_id']}: {count}-GPU shapes disagree on sizing"
            )
        current = _measurement_prefix(shape, shape["shape_id"])
        if prefix not in (None, current):
            raise ValueError(f"{profile['profile_id']}: mixed measurement prefixes")
        prefix = current
    if prefix is None:
        raise ValueError(f"{profile['profile_id']}: active profile without shapes")
    return sizing, prefix


def _render_flat_profile(profile: dict) -> dict:
    """One flat shape per GPU count of an SEV-SNP profile."""

    sizing, prefix = _sizing_by_count(profile)
    shapes = []
    for count in sorted(sizing):
        shape_id = platform_flat_shape_id(profile["profile_id"], count)
        shapes.append(
            {
                "shape_id": shape_id,
                "gpu_count": count,
                **sizing[count],
                "guest_pci_slot_map": list(platform_flat_guest_pci_slot_map(count)),
                "measurement_name": f"{prefix}{shape_id}",
            }
        )
    shapes.sort(key=lambda shape: shape["shape_id"])
    return {**profile, "shapes": shapes}


def render_profile(
    profile: dict, gpus_per_node: tuple[int, int], tee_type: str = "tdx"
) -> dict:
    if profile["status"] != "active" or not profile["shapes"]:
        return profile
    if tee_type == "sev-snp":
        return _render_flat_profile(profile)
    sizing, prefix = _sizing_by_count(profile)
    switch_plan = (
        list(platform_guest_nvswitch_slot_map(profile.get("nvswitch_count")))
        if effective_multi_gpu_mode(profile) == "protected-pcie"
        else None
    )
    shapes = []
    for count in sorted(sizing):
        for layout in platform_numa_layouts(count, gpus_per_node):
            shape_id = platform_shape_id(profile["profile_id"], layout)
            shape = {
                "shape_id": shape_id,
                "gpu_count": count,
                **sizing[count],
                "guest_pci_slot_map": list(platform_guest_pci_slot_map(layout)),
                "measurement_name": f"{prefix}{shape_id}",
            }
            if switch_plan is not None:
                shape["guest_nvswitch_slot_map"] = list(switch_plan)
            shapes.append(shape)
    shapes.sort(key=lambda shape: shape["shape_id"])
    return {**profile, "shapes": shapes}


def render(document: dict, gpus_per_node: tuple[int, int]) -> bytes:
    tee_type = document.get("tee_type", "tdx")
    if tee_type not in {"tdx", "sev-snp"}:
        raise ValueError(f"unsupported platform document tee_type {tee_type!r}")
    rendered = {
        **document,
        "profiles": [
            render_profile(profile, gpus_per_node, tee_type)
            for profile in document["profiles"]
        ],
    }
    return canonical_profile_bytes(rendered)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", required=True, type=Path)
    parser.add_argument("--gpus-per-node", default="4,4")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    gpus_per_node = tuple(int(item) for item in args.gpus_per_node.split(","))
    document = json.loads(args.contract.read_text(encoding="ascii"))
    rendered = render(document, gpus_per_node)
    if args.check:
        if args.contract.read_bytes() != rendered:
            print(
                f"{args.contract}: not the rendered canonical contract", file=sys.stderr
            )
            return 1
        print(f"{args.contract}: up to date")
        return 0
    args.contract.write_bytes(rendered)
    contract = load_gpu_platform_profile_contract(args.contract)
    print(f"{args.contract}: {contract.digest_sha256}")
    for profile in contract.profiles:
        print(f"  {profile.profile_id} {profile.status} shapes={len(profile.shapes)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
