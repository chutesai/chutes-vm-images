"""Synthetic CPU benchmark for CPU-only TEE servers (standard library only).

The inputs are deterministic (fixed buffer sizes and PRNG seed); the scores are throughput, so their
magnitude reflects the host while the result's shape is stable. Each micro-benchmark is time-boxed
to ``budget_s`` seconds.
"""

import hashlib
import math
import os
import random
from time import perf_counter
from typing import Callable

# Result schema version (see the CpuBenchmarkResult response model).
BENCHMARK_SCHEMA_VERSION = 1

# Wall-clock budget per micro-benchmark. Four micro-benchmarks => ~2s total.
DEFAULT_BUDGET_S = 0.5

# A megabyte is 1,000,000 bytes (decimal) for every *_mb_s / MB/s figure below.
BYTES_PER_MB = 1_000_000
# A gibibyte for RAM reporting (RAM is conventionally sized in powers of two).
BYTES_PER_GIB = 1024**3

# Deterministic input: a small seeded pattern tiled up to the working-set size.
_BENCHMARK_SEED = 1_234_567
_PATTERN_BYTES = 64 * 1024

# Memory working set: larger than typical last-level caches so the copy hits
# DRAM and measures sustained memory bandwidth rather than cache bandwidth.
_MEMORY_BUFFER_BYTES = 32 * 1024 * 1024
# sha256 input chunk, hashed repeatedly.
_HASH_BUFFER_BYTES = 4 * 1024 * 1024

# Per-batch iteration counts. Sized so a single batch takes a few milliseconds,
# amortising the per-batch clock read in the timing harness.
_INT_BATCH = 200_000
_FLOAT_BATCH = 100_000

_MASK64 = 0xFFFFFFFFFFFFFFFF

# Weighted geometric mean: scale-invariant across Mops/s and MB/s, and one weak dimension lowers
# the score instead of being masked.
_WEIGHT_INT = 0.30
_WEIGHT_FLOAT = 0.30
_WEIGHT_MEMORY = 0.25
_WEIGHT_HASH = 0.15

# Geometric mean is undefined at zero; clamp components to a tiny positive floor.
_SCORE_FLOOR = 1e-9


def _measure(work: Callable[[], int], budget_s: float) -> float:
    """Run ``work`` repeatedly for ``budget_s`` seconds and return units/second.

    ``work`` performs one batch and returns the number of units it completed
    (loop iterations or bytes moved). At least one batch always runs.
    """
    total_units = 0
    start = perf_counter()
    deadline = start + budget_s
    while perf_counter() < deadline:
        total_units += work()
    elapsed = perf_counter() - start
    if elapsed <= 0:
        return 0.0
    return total_units / elapsed


def _integer_work() -> int:
    """Tight integer-arithmetic loop; returns the iteration count."""
    acc = 0
    for i in range(_INT_BATCH):
        acc = (acc + i) * 2_654_435_761
        acc ^= acc >> 17
        acc &= _MASK64
    return _INT_BATCH


def _float_work() -> int:
    """Tight floating-point loop (mul/add/sqrt); returns the iteration count."""
    acc = 1.0
    for i in range(_FLOAT_BATCH):
        acc = acc * 1.000_000_1 + 0.5
        acc = math.sqrt(acc) + (i & 7) * 0.5
    return _FLOAT_BATCH


def _make_buffer(size: int, seed: int) -> bytearray:
    """Build a deterministic ``size``-byte buffer by tiling a seeded pattern."""
    pattern = random.Random(seed).randbytes(_PATTERN_BYTES)  # nosec B311 - reproducible benchmark input
    repeats = (size + len(pattern) - 1) // len(pattern)
    return bytearray((pattern * repeats)[:size])


def _total_ram_bytes() -> int:
    """Total physical RAM in bytes, via POSIX sysconf (Linux/guest target)."""
    page_size = os.sysconf("SC_PAGE_SIZE")
    phys_pages = os.sysconf("SC_PHYS_PAGES")
    return page_size * phys_pages


def composite_score(
    int_score: float,
    float_score: float,
    memory_bandwidth_mb_s: float,
    hash_score: float,
) -> float:
    """Weighted geometric mean of the sub-scores (see weighting notes above)."""
    components = (
        (int_score, _WEIGHT_INT),
        (float_score, _WEIGHT_FLOAT),
        (memory_bandwidth_mb_s, _WEIGHT_MEMORY),
        (hash_score, _WEIGHT_HASH),
    )
    log_sum = 0.0
    for value, weight in components:
        log_sum += weight * math.log(max(value, _SCORE_FLOOR))
    return round(math.exp(log_sum), 3)


def run_cpu_benchmark(budget_s: float = DEFAULT_BUDGET_S) -> dict[str, float | int]:
    """Run the CPU benchmark and return the result dict (see CpuBenchmarkResult); ``budget_s`` is
    the wall-clock budget per micro-benchmark."""
    started_at = perf_counter()

    int_score = round(_measure(_integer_work, budget_s) / BYTES_PER_MB, 3)
    float_score = round(_measure(_float_work, budget_s) / BYTES_PER_MB, 3)

    src = _make_buffer(_MEMORY_BUFFER_BYTES, _BENCHMARK_SEED)
    dst = bytearray(_MEMORY_BUFFER_BYTES)

    def _memory_work() -> int:
        # bytearray slice-assignment is a C-level memcpy; count bytes read+written
        # (STREAM Copy convention) so the figure reflects total memory traffic.
        dst[:] = src
        return 2 * _MEMORY_BUFFER_BYTES

    memory_bandwidth_mb_s = round(_measure(_memory_work, budget_s) / BYTES_PER_MB, 3)

    hash_data = bytes(_make_buffer(_HASH_BUFFER_BYTES, _BENCHMARK_SEED + 1))

    def _hash_work() -> int:
        hashlib.sha256(hash_data).digest()
        return _HASH_BUFFER_BYTES

    hash_score = round(_measure(_hash_work, budget_s) / BYTES_PER_MB, 3)

    duration_ms = int(round((perf_counter() - started_at) * 1000))

    return {
        "schema_version": BENCHMARK_SCHEMA_VERSION,
        "cpu_cores": os.cpu_count() or 1,
        "ram_gb": round(_total_ram_bytes() / BYTES_PER_GIB),
        "int_score": int_score,
        "float_score": float_score,
        "memory_bandwidth_mb_s": memory_bandwidth_mb_s,
        "hash_score": hash_score,
        "composite_score": composite_score(
            int_score, float_score, memory_bandwidth_mb_s, hash_score
        ),
        "duration_ms": duration_ms,
    }
