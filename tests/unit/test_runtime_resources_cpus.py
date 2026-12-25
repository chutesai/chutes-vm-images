"""The CPUs of a native workload (``runtime_resources.workload_cpus``): the signed count, never CPU 0,
an equal share of every NUMA node of the guest; and its signed process limit."""

import json
from types import SimpleNamespace

import pytest
from chutes_agent import runtime_resources
from chutes_guest_common.native_runtime import compile_runtime_policy, digest

GIB = 1024**3


def _numa(tmp_path, *cpulists):
    root = tmp_path / "node"
    for index, cpulist in enumerate(cpulists):
        (root / f"node{index}").mkdir(parents=True)
        (root / f"node{index}" / "cpulist").write_text(cpulist + "\n")
    (root / "possible").parent.mkdir(exist_ok=True)
    (root / "possible").write_text("0-1\n")
    return root


@pytest.mark.parametrize(
    "count, cpulists, expected",
    [
        # The 8-GPU H200 guest: two sockets of 60 CPUs, GPUs 0 to 3 on the first, 4 to 7 on the second.
        (32, ("0-59", "60-119"), "1-16,60-75"),
        (33, ("0-59", "60-119"), "1-17,60-75"),
        # One node: CPUs 1 to the count, as for every one-GPU and CPU guest.
        (1, ("0-3",), "1"),
        (2, ("0-3",), "1-2"),
        (13, ("0-13",), "1-13"),
        # A node with fewer CPUs than its share: the others make up the count.
        (6, ("0-1", "2-9"), "1-6"),
        (4, ("0,2,4,6", "1,3,5,7"), "1-4"),
        # A node without CPUs holds none; eleven nodes sort by number, not by name.
        (3, ("0-7", ""), "1-3"),
        (10, ("0", *(str(cpu) for cpu in range(1, 11))), "1-10"),
        # No usable NUMA description.
        (4, (), "1-4"),
        (4, ("0-2",), "1-4"),
    ],
)
def test_the_cpus_are_shared_over_the_nodes(tmp_path, count, cpulists, expected):
    assert runtime_resources.workload_cpus(count, numa_nodes=_numa(tmp_path, *cpulists)) == expected


@pytest.mark.parametrize("text", ["1-16,60-75", "0", "0-3", "1,3,5-7"])
def test_the_format_is_the_kernels(text):
    assert runtime_resources._format_cpus(runtime_resources._cpu_list(text + "\n")) == text


def _resource(tmp_path, monkeypatch, **limits):
    policy = compile_runtime_policy(
        application_cpu_millis=32000,
        application_memory_bytes=1424 * GIB,
        application_disk_bytes=100 * GIB,
        guest_vcpus=120,
        guest_memory_bytes=1792 * GIB,
        scratch_capacity_bytes=2048 * GIB,
        image_store_bytes=60 * GIB,
        compute_type="gpu",
        cache_bytes=1536 * GIB,
        **limits,
    )
    launch = {
        "server_id": "server", "config_id": "config", "enrollment_generation": 1,
        "placement_generation": 1, "operation_id": "op",
        "runtime_policy": json.loads(json.dumps(policy)), "runtime_policy_sha256": digest(policy),
    }
    monkeypatch.setattr(
        runtime_resources.os, "statvfs", lambda *_: SimpleNamespace(f_files=2**27)
    )
    return runtime_resources.RuntimeResources(
        launch, tmp_path, quota=SimpleNamespace(), numa_nodes=_numa(tmp_path, "0-59", "60-119")
    )


def test_a_placement_installs_the_shared_cpus_under_its_signed_quota(tmp_path, monkeypatch):
    resource = _resource(tmp_path, monkeypatch)
    assert resource.controls["cpu.max"] == "3200000 100000"
    assert resource.controls["cpuset.cpus"] == "1-16,60-75"


def test_the_signed_process_limit_reaches_the_cgroup_and_the_container(tmp_path, monkeypatch):
    """An official chute's policy has the kernel's maximum, any other 4096; nothing else is valid."""
    for limits, expected in (({}, "4096"), ({"pids_limit": 4194304}, "4194304")):
        root = tmp_path / expected
        root.mkdir()
        resource = _resource(root, monkeypatch, **limits)
        assert resource.controls["pids.max"] == expected
        arguments = resource.container_args()
        assert arguments[arguments.index("--pids-limit") + 1] == expected
    with pytest.raises(ValueError, match="process limit"):
        _resource(tmp_path, monkeypatch, pids_limit=8192)
