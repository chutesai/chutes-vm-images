"""``gpu-platform-launch-profiles.rtxpro6000.json``: one RTX PRO 6000 per VM, eight VMs at once on a server
with 2 x 32 cores of two threads each, 1 TiB of memory and one 3.84 TB data disk beside the system's.

An image serves exactly the active profiles of its contract, and a release needs a hardware proof of every
one of their shapes. So the images for this card carry this document in place of the H200's
``gpu-platform-launch-profiles.json``, and neither card's release waits for the other's proofs.
"""

import importlib.util
import json
from pathlib import Path

import pytest
from chutes.guest.gpu_tdx_profiles import (
    PLATFORM_PROFILE_PATH,
    effective_multi_gpu_mode,
    load_gpu_platform_profile_contract,
)

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests/fixtures"
RTXPRO = PLATFORM_PROFILE_PATH.with_name("gpu-platform-launch-profiles.rtxpro6000.json")
CHARACTERIZED = FIXTURES / "gpu_platform_profile_contract_rtxpro_1gpu_v1.json"
PROFILE = "rtxpro6000-8gpu"
GUESTS = 8

# MemTotal is what a kernel shows of 1 TiB. The disk space is what ext4 with 5 % kept for root leaves of a
# 3,840,755,982,336-byte disk.
HOST_THREADS = 128
HOST_MEMORY_GIB = 1005
HOST_DISK_GIB = 3340
# What stays with the host (the node agent's defaults) and the storage VM with its data disk.
HOST_KEEPS = {"threads": 4, "memory": 8, "overhead": 4}
STORAGE_VM = {"threads": 4, "memory": 8, "disk": 40 + 400}
# The TDX module's own map of the memory: 1/256.
TDX_MEMORY_GIB = 4
# Guest images in two versions, boot stages and customers' images.
IMAGES_GIB = 300


def _load(path):
    load_gpu_platform_profile_contract.cache_clear()
    try:
        return load_gpu_platform_profile_contract(path)
    finally:
        load_gpu_platform_profile_contract.cache_clear()


def _script(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def profile():
    return _load(RTXPRO).by_id(PROFILE)


def test_the_two_documents_have_the_same_cards_and_no_active_profile_in_common():
    renderer = _script(
        "render_contract", ROOT / "guest-tools/scripts/render-gpu-platform-contract.py"
    )
    ours = json.loads(RTXPRO.read_text(encoding="ascii"))
    assert renderer.render(ours, (4, 4)) == RTXPRO.read_bytes()
    theirs = json.loads(PLATFORM_PROFILE_PATH.read_text(encoding="ascii"))

    def active(document):
        return {p["profile_id"] for p in document["profiles"] if p["shapes"]}

    assert active(ours) == {PROFILE} and PROFILE not in active(theirs)
    for mine, other in zip(ours["profiles"], theirs["profiles"], strict=True):
        if mine["profile_id"] != PROFILE:
            assert mine == {**other, "shapes": [], "status": "inactive"}


def test_one_gpu_for_each_vm(profile):
    # NVIDIA supports this card in confidential mode with one GPU for each VM only.
    assert profile.candidate_gpu_counts == (1,)
    assert effective_multi_gpu_mode(profile) == "none"
    assert [shape.shape_id for shape in profile.shapes] == [
        f"{PROFILE}-1gpu-n0",
        f"{PROFILE}-1gpu-n1",
    ]
    assert {shape.gpu_numa_nodes for shape in profile.shapes} == {(0,), (1,)}


def test_eight_of_them_fit_beside_the_host_and_the_storage_vm(profile):
    (size,) = {
        (item.vcpus, item.memory_mib, item.scratch_gb) for item in profile.shapes
    }
    threads, memory, disk = size[0], size[1] / 1024, size[2]
    left = {
        "threads": HOST_THREADS
        - HOST_KEEPS["threads"]
        - STORAGE_VM["threads"]
        - GUESTS * threads,
        "memory": HOST_MEMORY_GIB
        - HOST_KEEPS["memory"]
        - TDX_MEMORY_GIB
        - STORAGE_VM["memory"]
        - HOST_KEEPS["overhead"]
        - GUESTS * (memory + HOST_KEEPS["overhead"]),
        "disk": HOST_DISK_GIB - STORAGE_VM["disk"] - IMAGES_GIB - GUESTS * disk,
    }
    assert left == {"threads": 8, "memory": 53, "disk": 40}


def test_what_is_measured_equals_the_characterized_shapes(profile):
    """The predictor's input is the one of ``rtxpro6000se-8gpu-008``: same threads, memory, slots and BARs. A
    quote matched its prediction while TDX GPU guests still had a vsock device; without that device no quote
    of this card exists yet. The working disk is not measured.
    """

    golden = _script(
        "measurement_golden",
        FIXTURES / "regenerate_gpu_platform_measurement_golden.py",
    )
    known = _load(CHARACTERIZED).by_id("rtxpro6000se-8gpu-008")
    for shape, before in zip(profile.shapes, known.shapes, strict=True):
        ours = json.dumps(golden.measurement_document(profile, shape), sort_keys=True)
        theirs = golden.measurement_document(known, before)
        assert json.loads(ours.replace(PROFILE, "rtxpro6000se-8gpu-008")) == theirs
        assert (shape.scratch_gb, before.scratch_gb) == (320, 2048)
