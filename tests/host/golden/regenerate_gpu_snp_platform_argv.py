"""Hand-run producer of ``gpu_snp_platform_argv_v1.json``: the live QEMU argv of every vector shape
of the SEV-SNP GPU launch, over the committed SEV-SNP platform document with its one profile made
active with one synthetic flat shape per GPU count 1..8 (never a hardware claim).

Run by hand for an argv change, from the repository root:

    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=host-tools/scripts \\
        python tests/host/golden/regenerate_gpu_snp_platform_argv.py
"""

from __future__ import annotations

import copy
import hashlib
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "host-tools/scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "host-tools/scripts"))

from chutes.guest.gpu_launch import (  # noqa: E402
    GpuLaunchIdentity,
    GpuLaunchPaths,
    build_live_platform_gpu_qemu_argv,
)
from chutes.guest.gpu_tdx_profiles import (  # noqa: E402
    SNP_PLATFORM_PROFILE_PATH,
    canonical_profile_bytes,
    load_gpu_platform_profile_contract,
    platform_flat_guest_pci_slot_map,
    platform_flat_shape_id,
)

GOLDEN = Path(__file__).with_name("gpu_snp_platform_argv_v1.json")
SCHEMA = "chutes.gpu-snp-platform-argv-golden.v1"
VERSION = "1.14.0"
COUNTS = tuple(range(1, 9))
# Synthetic per-GPU sizes (the committed TDX RTX PRO 6000 shapes' per-GPU sizes, pairwise
# distinct vCPU counts across the flat shapes).
VCPUS_PER_GPU = 14
MEMORY_MIB_PER_GPU = 114688
MMIO64_MIB_PER_GPU = 131072
SCRATCH_GB = 2048
INPUTS = {
    "qemu_binary": "/usr/bin/qemu-system-x86_64",
    "machine_type": "pc-q35-10.2",
    "host_bdfs": [
        "0000:17:00.0",
        "0000:2a:00.0",
        "0000:3d:00.0",
        "0000:50:00.0",
        "0000:9b:00.0",
        "0000:ae:00.0",
        "0000:c1:00.0",
        "0000:d4:00.0",
    ],
    "host_numa_nodes": [0, 0, 0, 0, 1, 1, 1, 1],
    "paths": {
        "image": "/output/root.raw",
        "config": "/output/config.raw",
        "scratch": "/output/scratch.raw",
        "gpu_infra": None,
        "kernel": "/output/vmlinuz",
        "initrd": "/output/initrd",
        "cmdline": "root=/dev/mapper/verity-root ro management_mode=platform",
        "firmware": "/output/OVMF.amdsev.1g.fd",
    },
    "identity": {
        "process_name": "gpu-workload-test",
        "pidfile": "/output/qemu.pid",
        "logfile": "/output/qemu.log",
        "guest_cid": 109,
        "mac": "52:54:00:12:34:56",
        "tap": "vmtaptest",
    },
}


def flat_shape(profile_id: str, count: int) -> dict:
    shape_id = platform_flat_shape_id(profile_id, count)
    return {
        "shape_id": shape_id,
        "gpu_count": count,
        "vcpus": VCPUS_PER_GPU * count,
        "memory_mib": MEMORY_MIB_PER_GPU * count,
        "scratch_gb": SCRATCH_GB,
        "mmio64_mib": MMIO64_MIB_PER_GPU * count,
        "guest_pci_slot_map": list(platform_flat_guest_pci_slot_map(count)),
        "measurement_name": f"gpu-platform-snp-{VERSION}-{shape_id}",
    }


def vector_document() -> dict:
    """The committed SEV-SNP document with its one profile made active (1..8 GPUs)."""

    document = json.loads(SNP_PLATFORM_PROFILE_PATH.read_bytes())
    document = copy.deepcopy(document)
    (profile,) = document["profiles"]
    profile["status"] = "active"
    profile["shapes"] = [flat_shape(profile["profile_id"], count) for count in COUNTS]
    return document


def argv_sha256(argv: list[str]) -> str:
    """The argv digest the host launcher compares with ``--expected-argv-sha256`` before a GPU
    launch (SHA-256 of the NUL-joined argv)."""

    return hashlib.sha256(b"\0".join(item.encode("utf-8") for item in argv)).hexdigest()


def shape_argvs(document: dict, inputs: dict) -> dict[str, list[str]]:
    with tempfile.TemporaryDirectory() as scratch:
        path = Path(scratch) / "gpu-platform-launch-profiles.sev-snp.vector.json"
        path.write_bytes(canonical_profile_bytes(document))
        load_gpu_platform_profile_contract.cache_clear()
        try:
            contract = load_gpu_platform_profile_contract(path)
        finally:
            load_gpu_platform_profile_contract.cache_clear()
    (profile,) = contract.profiles
    result = {}
    for shape in profile.shapes:
        count = shape.gpu_count
        result[shape.shape_id] = build_live_platform_gpu_qemu_argv(
            qemu_binary=inputs["qemu_binary"],
            profile=profile,
            shape_id=shape.shape_id,
            gpu_bdfs=list(inputs["host_bdfs"][:count]),
            gpu_numa_nodes=list(inputs["host_numa_nodes"][:count]),
            expected_guest_pci_slots=list(shape.guest_pci_slot_map),
            machine_type=inputs["machine_type"],
            paths=GpuLaunchPaths(**inputs["paths"]),
            identity=GpuLaunchIdentity(**inputs["identity"]),
        )
    return result


def golden_document() -> dict:
    document = vector_document()
    return {
        "schema": SCHEMA,
        "producer": "tests/host/golden/regenerate_gpu_snp_platform_argv.py",
        "document": document,
        "document_sha256": hashlib.sha256(
            canonical_profile_bytes(document)
        ).hexdigest(),
        "inputs": INPUTS,
        "shapes": {
            shape_id: {"argv": argv, "argv_sha256": argv_sha256(argv)}
            for shape_id, argv in shape_argvs(document, INPUTS).items()
        },
    }


def render(document: dict) -> bytes:
    return (json.dumps(document, indent=1, sort_keys=True) + "\n").encode("ascii")


def main() -> int:
    GOLDEN.write_bytes(render(golden_document()))
    print(f"wrote {GOLDEN.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
