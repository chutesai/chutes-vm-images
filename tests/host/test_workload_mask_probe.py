"""The computed mask set covers every path to a PCI function on a real kernel.

In an unprivileged user/net/mount/pid namespace, ``workload_mask_args("cpu", ...)`` is applied
over a fresh sysfs as an OCI runtime applies masked paths; no PCI function's ``config`` then opens
and ``devices/system/cpu/online`` still reads.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
MASKS_MODULE = REPO_ROOT / "src" / "chutes-agent" / "chutes_agent" / "workload_masks.py"
REQUIRE = os.environ.get("CHUTES_REQUIRE_NETNS_TESTS") == "1"

PROBE = textwrap.dedent("""
    import importlib.util, json, os, subprocess, sys
    from pathlib import Path

    scratch, module_path = Path(sys.argv[1]), sys.argv[2]

    def run(*argv):
        subprocess.run(list(argv), check=True, capture_output=True)

    def opens(path):
        try:
            with open(path, "rb") as stream:
                stream.read(64)
            return True
        except OSError:
            return False

    run("mount", "-t", "tmpfs", "tmpfs", str(scratch))
    sysfs, procfs = scratch / "sys", scratch / "proc"
    sysfs.mkdir()
    procfs.mkdir()
    run("mount", "-t", "sysfs", "sysfs", str(sysfs))
    run("mount", "-t", "proc", "proc", str(procfs))
    functions = sysfs / "bus" / "pci" / "devices"
    configs = sorted(
        os.path.realpath(entry / "config") for entry in functions.iterdir()
    ) if functions.is_dir() else []
    readable_before = [path for path in configs if opens(path)]

    spec = importlib.util.spec_from_file_location("workload_masks", module_path)
    masks = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(masks)
    args = masks.workload_mask_args("cpu", sys_root=str(sysfs))

    def probe_path(container_path):
        for prefix, base in (("/sys/", sysfs), ("/proc/", procfs)):
            if container_path.startswith(prefix):
                return base / container_path[len(prefix):]
        raise AssertionError(container_path)

    directories, files, absent = [], [], []
    for arg in args:
        if arg.startswith("--security-opt=mask="):
            targets = arg.split("=", 2)[2].split(":")
        else:
            targets = [arg.split("destination=", 1)[1].split(",", 1)[0]]
        for container_path in targets:
            target = probe_path(container_path)
            if target.is_dir():
                run("mount", "-t", "tmpfs", "-o", "ro", "tmpfs", str(target))
                directories.append(target)
            elif target.exists():
                run("mount", "--bind", "/dev/null", str(target))
                files.append(target)
            else:
                absent.append(container_path)

    print(json.dumps({
        "args": args,
        "configs": configs,
        "readable_before": readable_before,
        "readable_after": [path for path in configs if opens(path)],
        "directories": {str(d): os.listdir(d) for d in directories},
        "files": {str(f): len(open(f, "rb").read()) for f in files},
        "absent": absent,
        "cpu_online": (sysfs / "devices" / "system" / "cpu" / "online").read_text().strip(),
    }))
    """)


def _prerequisite(problem: str) -> None:
    if REQUIRE:
        pytest.fail(f"CHUTES_REQUIRE_NETNS_TESTS=1 but {problem}")
    pytest.skip(problem)


@pytest.fixture(scope="module")
def mask_namespace():
    for tool in ("unshare", "mount"):
        if shutil.which(tool) is None:
            _prerequisite(f"{tool} is not installed")
    try:
        result = subprocess.run(
            ["unshare", "-rnmpf", "--propagation", "private", "true"],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        _prerequisite(f"user/mount/pid namespaces unavailable: {exc}")
    if result.returncode != 0:
        _prerequisite(
            f"user/mount/pid namespaces unavailable: {result.stderr.strip()[:200]}"
        )
    return True


def test_the_masks_hide_every_pci_function_and_keep_the_cpu_topology(
    mask_namespace, tmp_path
):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    probe = tmp_path / "probe.py"
    probe.write_text(PROBE)
    result = subprocess.run(
        [
            "unshare",
            "-rnmpf",
            "--propagation",
            "private",
            sys.executable,
            str(probe),
            str(scratch),
            str(MASKS_MODULE),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    if (
        result.returncode != 0
        and "mount" in result.stderr
        and "permission" in result.stderr.lower()
    ):
        _prerequisite(
            f"sysfs/procfs mounts refused in the namespace: {result.stderr[-300:]}"
        )
    assert result.returncode == 0, result.stderr[-2000:]
    report = json.loads(result.stdout.strip().splitlines()[-1])
    if not report["readable_before"]:
        _prerequisite(
            "this kernel exposes no readable PCI function configuration space"
        )
    # (a) no recorded function's configuration space opens under the masks.
    assert report["readable_after"] == [], report["readable_after"]
    # (b) every masked directory lists empty and every masked file reads nothing.
    assert report["directories"] and all(
        listing == [] for listing in report["directories"].values()
    ), report["directories"]
    assert all(size == 0 for size in report["files"].values()), report["files"]
    # (c) the CPU topology a workload needs still reads.
    assert report["cpu_online"]
    # The probe computed the real set: the colon-free element and a tmpfs per ':'-named root.
    assert report["args"][0].startswith("--security-opt=mask=")
    assert all(arg.endswith(",notmpcopyup") for arg in report["args"][1:]), report[
        "args"
    ]
    # The probe's namespace-private scratch left nothing behind on the host.
    assert list(scratch.iterdir()) == []
