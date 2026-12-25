"""Canonical, dependency-free native workload resource contract.

The Chutes validator snapshots this document before a launch reservation; guests accept only
its signed bytes. Application limits never include platform overhead.
"""

import hashlib
import json

VERSION = "native-runtime-v1"
GIB = 1024**3
MIB = 1024**2
CONTROL_VCPUS = 1
CONTROL_MEMORY_BYTES = 4 * GIB
CONTROL_SCRATCH_BYTES = GIB
CONTROL_SCRATCH_INODES = 4096
LOG_SEGMENT_BYTES = 200 * MIB
LOG_SEGMENTS = 5
LOG_BYTES = LOG_SEGMENT_BYTES * (LOG_SEGMENTS + 1)
CPU_CACHE_BYTES = 20 * GIB
GPU_CACHE_BYTES = 500 * GIB
# A whole-guest CPU placement: the application gets the guest's vCPUs and MemTotal; the control
# services keep priority by cgroup weight and memory protection, not by a reserve.
WHOLE_GUEST = "whole-guest"
# The processes and threads a placement may have. One of Chutes' official chutes may have the kernel's
# own maximum (PID_MAX_LIMIT): its pods carry no limit.
PIDS_LIMIT = 4096
OFFICIAL_CHUTE_PIDS_LIMIT = 4194304


def _positive(value, name, *, zero=False):
    if type(value) is not int or value < (0 if zero else 1) or value > 2**63 - 1:
        raise ValueError(f"Invalid native runtime {name}")
    return value


def digest(policy):
    return hashlib.sha256(json.dumps(policy, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def compile_runtime_policy(*, application_cpu_millis, application_memory_bytes,
                           application_disk_bytes, guest_vcpus, guest_memory_bytes,
                           scratch_capacity_bytes, image_store_bytes, compute_type,
                           cache_bytes=None, whole_guest=False, pids_limit=PIDS_LIMIT):
    if compute_type not in {"cpu", "gpu"}:
        raise ValueError("Unknown native compute type")
    if type(whole_guest) is not bool or (whole_guest and compute_type != "cpu"):
        raise ValueError("Invalid native runtime allocation")
    if type(pids_limit) is not int or pids_limit not in (
        (PIDS_LIMIT, OFFICIAL_CHUTE_PIDS_LIMIT) if compute_type == "gpu" else (PIDS_LIMIT,)
    ):
        raise ValueError("Invalid native runtime process limit")
    values = dict(application_cpu_millis=application_cpu_millis,
                  application_memory_bytes=application_memory_bytes,
                  application_disk_bytes=application_disk_bytes, guest_vcpus=guest_vcpus,
                  guest_memory_bytes=guest_memory_bytes,
                  scratch_capacity_bytes=scratch_capacity_bytes, image_store_bytes=image_store_bytes)
    for name, value in values.items():
        _positive(value, name)
    cache_bytes = (CPU_CACHE_BYTES if compute_type == "cpu" else GPU_CACHE_BYTES) if cache_bytes is None else _positive(cache_bytes, "cache_bytes")
    if whole_guest:
        if application_cpu_millis != guest_vcpus * 1000 or application_memory_bytes != guest_memory_bytes:
            raise ValueError("Whole-guest allocation must be the guest's own CPUs and memory")
    elif guest_vcpus < (application_cpu_millis + 999) // 1000 + CONTROL_VCPUS:
        raise ValueError("Guest CPU shape cannot preserve application CPU plus control reserve")
    elif guest_memory_bytes < application_memory_bytes + CONTROL_MEMORY_BYTES:
        raise ValueError("Guest memory shape cannot preserve application RAM plus control reserve")
    required = sum((value + 1023) // 1024 * 1024 for value in (
        application_disk_bytes, cache_bytes, image_store_bytes, LOG_BYTES
    )) + CONTROL_SCRATCH_BYTES
    if scratch_capacity_bytes < required:
        raise ValueError("Guest scratch cannot preserve application disk and platform budgets")
    application = {"cpu_millis": application_cpu_millis, "memory_bytes": application_memory_bytes,
                   "writable_bytes": application_disk_bytes}
    if whole_guest:
        # Only a whole-guest policy names its allocation: a reserved policy's bytes are unchanged.
        application["allocation"] = WHOLE_GUEST
    return {
        "version": VERSION,
        "application": application,
        "guest": {"vcpus": guest_vcpus, "memory_bytes": guest_memory_bytes,
                  "control_vcpus": 0 if whole_guest else CONTROL_VCPUS},
        "scratch": {"capacity_bytes": scratch_capacity_bytes, "workload_bytes": application_disk_bytes,
                    "cache_bytes": cache_bytes, "image_store_bytes": image_store_bytes,
                    "logs_bytes": LOG_BYTES, "control_reserve_bytes": CONTROL_SCRATCH_BYTES,
                    "control_reserve_inodes": CONTROL_SCRATCH_INODES,
                    "inode_allocation": "proportional-v1"},
        "runtime": {"shm_bytes": 16 * GIB, "pids_limit": pids_limit, "swap_bytes": 0,
                    "ipc_lock": compute_type == "gpu"},
        "logs": {"segment_bytes": LOG_SEGMENT_BYTES, "retained_segments": LOG_SEGMENTS,
                 "raw_capture_bytes": LOG_SEGMENT_BYTES},
    }


def validate_runtime_policy(policy, expected_digest=None):
    try:
        a, g, s, r = (policy[key] for key in ("application", "guest", "scratch", "runtime"))
        allocation = a.get("allocation") if isinstance(a, dict) else None
        if allocation not in (None, WHOLE_GUEST):
            raise ValueError("Unknown native runtime allocation")
        rebuilt = compile_runtime_policy(application_cpu_millis=a["cpu_millis"],
            application_memory_bytes=a["memory_bytes"], application_disk_bytes=a["writable_bytes"],
            guest_vcpus=g["vcpus"], guest_memory_bytes=g["memory_bytes"],
            scratch_capacity_bytes=s["capacity_bytes"], image_store_bytes=s["image_store_bytes"],
            compute_type="gpu" if r["ipc_lock"] is True else "cpu", cache_bytes=s["cache_bytes"],
            whole_guest=allocation == WHOLE_GUEST, pids_limit=r["pids_limit"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Native runtime policy is missing or invalid") from exc
    if digest(policy) != digest(rebuilt) or (expected_digest is not None and digest(policy) != expected_digest):
        raise ValueError("Native runtime policy or digest differs from the canonical contract")
    return rebuilt
