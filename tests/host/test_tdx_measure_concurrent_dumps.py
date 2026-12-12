"""Concurrent tdx-measure ACPI dumps do not clash on the dump container's name.

Each dump container is named after its run's private output directory, so the predictor can run
its 16 profiles at once. Needs root, Docker and the contract's dump image build
(``CHUTES_REQUIRE_BUILD_TESTS``); ``CHUTES_TEST_TDX_MEASURE_BINARY`` names a prebuilt binary.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
UNIT_DIR = ROOT / "tests/unit"
if str(UNIT_DIR) not in sys.path:
    sys.path.insert(0, str(UNIT_DIR))
import build_gate_testkit as gate  # noqa: E402

PREDICTOR = ROOT / "guest-tools/scripts/tdx-predict-measurements.py"
BUILD = ROOT / "guest-tools/scripts/build-tdx-measure.sh"
FIRMWARE = ROOT / "firmware/OVMF.inteltdx.fd"
PREFIX = "acpi-tables-generator-"
RUNS = ("1vcpu-8g", "2vcpu-16g", "4vcpu-32g", "8vcpu-64g")


def _predictor():
    spec = importlib.util.spec_from_file_location("tdx_predict_concurrent", PREDICTOR)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _binary(tmp_path: Path) -> Path:
    override = os.environ.get("CHUTES_TEST_TDX_MEASURE_BINARY", "")
    if override:
        return Path(override)
    output = tmp_path / "tool/tdx-measure"
    built = subprocess.run(
        ["bash", str(BUILD), str(output)],
        capture_output=True,
        text=True,
        check=False,
        timeout=1800,
    )
    assert built.returncode == 0, built.stdout[-2000:] + built.stderr[-4000:]
    return output


def _watch(stop: threading.Event, seen: dict) -> None:
    while not stop.is_set():
        listed = subprocess.run(
            ["docker", "ps", "--format", "{{.Names}}"],
            capture_output=True,
            text=True,
            check=False,
        )
        names = {n for n in listed.stdout.split() if n.startswith(PREFIX)}
        seen["names"] |= names
        seen["peak"] = max(seen["peak"], len(names))
        time.sleep(0.05)


def test_concurrent_acpi_dumps_run_at_once_under_distinct_container_names(tmp_path):
    gate.require_root()
    gate.require_tools("docker", "bash", "getent")
    if subprocess.run(["docker", "info"], capture_output=True, check=False).returncode:
        gate.unavailable("the Docker daemon is not reachable")
    predictor = _predictor()
    from chutes.guest.tdx_profiles import load_tdx_launch_contract

    contract = load_tdx_launch_contract()
    binary = _binary(tmp_path)
    metadata = {}
    for profile_id in RUNS:
        work = tmp_path / f"cpu-{profile_id}"
        work.mkdir()
        document = predictor.metadata_document(
            contract=contract,
            profile=contract.by_id(profile_id),
            role="cpu",
            firmware=FIRMWARE,
            kernel=Path("/dev/null"),
            initrd=Path("/dev/null"),
            cmdline="",
            work_dir=work,
        )
        metadata[profile_id] = work / "metadata.json"
        metadata[profile_id].write_text(json.dumps(document, indent=2, sort_keys=True))
    command = [
        "--platform-only",
        "--direct-boot",
        "true",
        "--json",
        "--create-acpi-tables",
        f"ubuntu:{contract.ubuntu_release}",
        contract.qemu_package_version,
    ]
    # One run first, alone, as the predictor does: it builds or confirms the dump image.
    first = subprocess.run(
        [str(binary), *command, str(metadata[RUNS[0]])],
        capture_output=True,
        text=True,
        check=False,
        timeout=1800,
    )
    assert first.returncode == 0, first.stderr[-4000:]

    seen = {"names": set(), "peak": 0}
    stop = threading.Event()
    watcher = threading.Thread(target=_watch, args=(stop, seen), daemon=True)
    watcher.start()
    try:
        processes = {
            profile_id: subprocess.Popen(
                [str(binary), *command, str(metadata[profile_id])],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            for profile_id in RUNS
        }
        results = {}
        for profile_id, process in processes.items():
            stdout, stderr = process.communicate(timeout=1800)
            results[profile_id] = (process.returncode, stdout, stderr)
    finally:
        stop.set()
        watcher.join(timeout=10)

    for profile_id, (code, stdout, stderr) in results.items():
        assert code == 0, (profile_id, stderr[-3000:])
        values = json.loads(stdout[stdout.rfind("\n{") + 1 :])
        assert set(values) == {"mrtd", "rtmr0"}, (profile_id, values)
        assert (tmp_path / f"cpu-{profile_id}/acpi_tables.bin").stat().st_size > 0
    # The dump containers ran at the same time, each under its own name.
    assert seen["peak"] >= 2, seen
    assert len(seen["names"]) >= 2, seen
    assert all(name != PREFIX.rstrip("-") for name in seen["names"]), seen
    # The same shape always yields the same tables and values, concurrent or not.
    _, again_out, _ = results[RUNS[0]]
    assert json.loads(first.stdout[first.stdout.rfind("\n{") + 1 :]) == json.loads(
        again_out[again_out.rfind("\n{") + 1 :]
    )
