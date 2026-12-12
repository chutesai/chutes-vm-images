"""Prepare unqualified GPU resource candidates from the per-GPU worker budget.

A candidate is not a profile of a signed GPU launch contract and carries no measurement: a build
and qualification must supply both before the Chutes validator admits it. The budget
gives each GPU an equal share of the guest's vCPUs minus 2 (at most 4 per GPU) and of
its RAM minus 6 GiB then 80% (capped by the GPU's VRAM); ``seedless=True`` omits the
VRAM cap.
"""

import copy

GIB = 1024**3


def legacy_application_budget(*, guest_vcpus, guest_memory_bytes, total_gpus,
                              gpu_vram_bytes, workload_gpu_count, seedless=False):
    for value in (guest_vcpus, guest_memory_bytes, total_gpus, gpu_vram_bytes, workload_gpu_count):
        if type(value) is not int or value < 1:
            raise ValueError("GPU inventory must contain positive exact integers")
    if workload_gpu_count > total_gpus:
        raise ValueError("Workload exceeds the GPU inventory")
    cpu = guest_vcpus - 2
    ram = guest_memory_bytes // GIB - 6
    if cpu < 1 or ram < 1:
        raise ValueError("GPU inventory has no allocatable CPU/RAM")
    per_cpu = 1 if cpu <= total_gpus else min(4, cpu // total_gpus)
    per_ram = 1 if ram <= total_gpus else (ram * 4) // (5 * total_gpus)
    if not seedless:
        per_ram = min(gpu_vram_bytes // GIB, per_ram)
    return {"application_cpu_millis": per_cpu * workload_gpu_count * 1000,
            "application_memory_bytes": per_ram * workload_gpu_count * GIB}


def resource_candidate(shape, *, application_cpu_millis, application_memory_bytes,
                       application_disk_bytes, image_store_bytes, cache_bytes=500 * GIB):
    values = (application_cpu_millis, application_memory_bytes, application_disk_bytes, image_store_bytes, cache_bytes)
    if any(type(value) is not int or value < 1 for value in values):
        raise ValueError("Candidate budgets must be positive exact integers")
    proposed = copy.deepcopy(shape)
    proposed.update(application_cpu_millis=application_cpu_millis,
                    application_memory_bytes=application_memory_bytes, cache_bytes=cache_bytes)
    minimum = sum((value + 1023) // 1024 * 1024 for value in (
        application_disk_bytes, image_store_bytes, cache_bytes, 1200 * 1024**2
    )) + GIB
    return {"schema": "chutes.native-gpu-resource-candidate.v1", "activation_eligible": False,
        "measurement_qualified": False, "source_shape": proposed,
        "minimum_guest_vcpus": (application_cpu_millis + 999) // 1000 + 1,
        "minimum_guest_memory_bytes": application_memory_bytes + 4 * GIB,
        "minimum_usable_scratch_bytes": minimum,
        "required_action": "Build and qualify a new profile with observed usable capacity; existing measurements are not reused."}
