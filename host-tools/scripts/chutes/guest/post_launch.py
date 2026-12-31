"""Post-launch QEMU vCPU/IOthread pinning to host NUMA-local CPUs.

Pinning applies to QEMU's own threads and ends with the process; host-wide CPU power tuning is
``chutes.host.tune``.
"""

from __future__ import annotations

import os
import re
import subprocess
import time

from chutes.guest.vfio import gpus_at_start

# Cores per node that no GPU guest is pinned to.
HOST_CORES_PER_NODE = 2


def expand_cpulist(raw: str) -> list[int]:
    """Expand a sysfs cpulist string (e.g. '0-47,96-143') to CPU IDs."""
    cpus: list[int] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            cpus.extend(range(int(lo), int(hi) + 1))
        else:
            cpus.append(int(part))
    return [cpu for cpu in cpus if cpu != 0]


def host_node_cpus(host_node: int) -> list[int]:
    """Return logical CPUs on a host NUMA node, excluding CPU 0."""
    path = f"/sys/devices/system/node/node{host_node}/cpulist"
    try:
        with open(path) as f:
            return expand_cpulist(f.read())
    except OSError:
        return []


def _run_root(cmd: list[str], **kwargs) -> subprocess.CompletedProcess:
    if os.geteuid() == 0:
        return subprocess.run(cmd, **kwargs)
    return subprocess.run(["sudo", *cmd], **kwargs)


def _read_pidfile(pidfile: str) -> int | None:
    try:
        with open(pidfile) as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return None


def find_qemu_pid(*, pidfile: str) -> int | None:
    """Resolve the QEMU PID from the launch pidfile, or None.

    No pgrep fallback: it could pin an unrelated process's threads.
    """
    pid = _read_pidfile(pidfile)
    if pid is not None and os.path.exists(f"/proc/{pid}"):
        return pid
    return None


def _vcpu_thread_ids(pid: int) -> list[tuple[int, int]]:
    """Return (vcpu_index, thread_id) pairs sorted by vcpu index."""
    result = subprocess.run(
        ["ps", "-T", "-p", str(pid)],
        capture_output=True,
        text=True,
        check=False,
    )
    threads: list[tuple[int, int]] = []
    for line in result.stdout.splitlines():
        match = re.search(r"^\s*\d+\s+(\d+).*\bCPU (\d+)/KVM\b", line)
        if match:
            threads.append((int(match.group(2)), int(match.group(1))))
    threads.sort(key=lambda item: item[0])
    return threads


def _vcpu_thread_ids_wchan_fallback(pid: int) -> list[int]:
    """Fallback: threads with wchan '0' (KVM vCPU run loop)."""
    tids: list[int] = []
    task_dir = f"/proc/{pid}/task"
    try:
        for tid_name in os.listdir(task_dir):
            wchan_path = f"{task_dir}/{tid_name}/wchan"
            try:
                with open(wchan_path) as f:
                    if f.read().strip() == "0":
                        tids.append(int(tid_name))
            except OSError:
                continue
    except OSError:
        return []
    return sorted(tids)


def _iothread_ids(pid: int) -> list[int]:
    result = subprocess.run(
        ["ps", "-T", "-p", str(pid)],
        capture_output=True,
        text=True,
        check=False,
    )
    tids: list[int] = []
    for line in result.stdout.splitlines():
        match = re.search(r"^\s*\d+\s+(\d+).*iothread", line)
        if match:
            tids.append(int(match.group(1)))
    return tids


def host_gpu_bdfs(root: str = "/sys/bus/pci/devices") -> list[str]:
    """Every NVIDIA GPU of the host, sorted, from sysfs alone (NVSwitches are bridges)."""
    found = []
    try:
        names = os.listdir(root)
    except OSError:
        return []
    for name in names:
        try:
            with open(f"{root}/{name}/vendor") as f:
                vendor = f.read().strip()
            with open(f"{root}/{name}/class") as f:
                pci_class = f.read().strip()
        except OSError:
            continue
        if vendor == "0x10de" and pci_class[:6] in {"0x0300", "0x0302"}:
            found.append(name)
    return sorted(found)


def host_node_cores(
    host_node: int, root: str = "/sys/devices/system/cpu"
) -> list[list[int]]:
    """The node's cores as lists of their logical CPUs, without the core of CPU 0."""
    cores: list[list[int]] = []
    seen: set[int] = set()
    for cpu in host_node_cpus(host_node):
        if cpu in seen:
            continue
        path = f"{root}/cpu{cpu}/topology/thread_siblings_list"
        try:
            with open(path) as f:
                raw = f.read().strip()
        except OSError:
            return []
        threads = expand_cpulist(raw)
        if not threads:
            return []
        seen.update(threads)
        if raw.replace("-", ",").split(",")[0] != "0":
            cores.append(sorted(threads))
    return cores


def gpu_slot_cpus(
    cores: list[list[int]], *, vcpus_per_node: int, slots: list[int], slot_count: int
) -> list[int]:
    """The node's CPUs that belong to a guest's GPUs, one per vCPU; empty when there is no plan.

    Every GPU of the host owns the same number of CPUs on each node, whether it is rented or
    not, so two guests never share one while every size has the same vCPUs per GPU. A GPU's CPUs
    fill whole cores: only guests of a fixed pair of GPUs share a core, one on each node.
    ``HOST_CORES_PER_NODE`` cores stay free for the host (storage, QEMU's own threads, network).
    """
    if not slots or vcpus_per_node % len(slots) or not cores:
        return []
    share = vcpus_per_node // len(slots)
    width = min(len(core) for core in cores)
    used = -(-slot_count * share // width)
    if used + HOST_CORES_PER_NODE > len(cores):
        return []
    order = [cpu for core in cores[:used] for cpu in core[:width]]
    own = [cpu for slot in slots for cpu in order[slot * share : (slot + 1) * share]]
    split = {cpu for core in cores for cpu in core if not set(core[:width]) <= set(own)}
    # The guest isn't told which vCPUs share a core: its first ones get different cores, and the
    # thread whose core belongs to a neighbour as well goes to the node's last vCPU.
    thread = {cpu: index for core in cores for index, cpu in enumerate(core)}
    return sorted(own, key=lambda cpu: (cpu in split, thread[cpu]))


def _node_targets(
    host_nodes: list[int],
    node_cpus: dict[int, list[int]],
    *,
    vcpus_per_node: int,
    guest_gpus: list[str],
) -> dict[int, list[str]] | None:
    """``taskset`` lists by node, one per vCPU of the node; None for a guest with the whole host.

    A CPU chosen from the vCPU index alone is the same one for every guest of a size. That is
    right only for a guest that has every GPU, or fills its nodes on a host whose GPUs are
    unknown.

    A GPU's CPUs go by its place among the host's GPUs. Where the boot's first inventory noted them,
    that is their place there: when one drops off the bus, the next guest must not get the CPUs of a
    running one.
    """
    host_gpus = gpus_at_start() or host_gpu_bdfs()
    if host_gpus:
        alone = set(guest_gpus) == set(host_gpus)
    else:
        alone = any(
            2 * vcpus_per_node > len(node_cpus.get(node, [])) for node in host_nodes
        )
    if alone or not all(node_cpus.get(node) for node in host_nodes):
        return None
    slots = sorted(host_gpus.index(bdf) for bdf in guest_gpus if bdf in host_gpus)
    plan = {}
    for node in host_nodes:
        own = gpu_slot_cpus(
            host_node_cores(node),
            vcpus_per_node=vcpus_per_node,
            slots=slots if len(slots) == len(guest_gpus) else [],
            slot_count=len(host_gpus),
        )
        if not own:
            print("  No CPUs of its own for this guest: the scheduler spreads it")
            return {
                node: [",".join(map(str, node_cpus[node]))] * vcpus_per_node
                for node in host_nodes
            }
        plan[node] = [str(cpu) for cpu in own]
    return plan


def pin_qemu_threads(
    pid: int,
    *,
    vcpus_total: int,
    host_nodes: list[int],
    guest_gpus: list[str],
) -> None:
    """Pin QEMU vCPU (and IOthread) threads to host NUMA-local CPUs."""
    if not host_nodes:
        print("  Warning: no host NUMA nodes for thread pinning")
        return

    num_guest_nodes = len(host_nodes)
    vcpus_per_node = vcpus_total // num_guest_nodes
    node_cpus = {node: host_node_cpus(node) for node in host_nodes}

    vcpu_threads = _vcpu_thread_ids(pid)
    if not vcpu_threads:
        print("  Falling back to wchan-based vCPU detection...")
        fallback_tids = _vcpu_thread_ids_wchan_fallback(pid)
        vcpu_threads = list(enumerate(fallback_tids))

    targets = _node_targets(
        host_nodes, node_cpus, vcpus_per_node=vcpus_per_node, guest_gpus=guest_gpus
    )
    pinned = 0
    for vcpu_id, tid in vcpu_threads:
        guest_node = vcpu_id // vcpus_per_node
        if guest_node >= num_guest_nodes:
            guest_node = num_guest_nodes - 1
        host_node = host_nodes[guest_node]
        cpus = node_cpus.get(host_node, [])
        if not cpus:
            continue
        if targets is None:
            target = str(cpus[vcpu_id % len(cpus)])
        else:
            target = targets[host_node][vcpu_id % vcpus_per_node]
        result = _run_root(
            ["taskset", "-pc", target, str(tid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        if result.returncode == 0:
            pinned += 1

    print(
        f"  Pinned {pinned} vCPU thread(s) across {num_guest_nodes} NUMA nodes "
        f"({vcpus_per_node} vCPUs/node, avoiding CPU0)"
    )

    iothread_tids = _iothread_ids(pid)
    if not iothread_tids:
        return

    node0_cpus = node_cpus.get(host_nodes[0], [])
    if not node0_cpus:
        return

    iot_start = max(0, len(node0_cpus) - len(iothread_tids) - 1)
    iot_pinned = 0
    for iot_idx, tid in enumerate(iothread_tids):
        target_cpu = node0_cpus[iot_start + iot_idx]
        result = _run_root(
            ["taskset", "-pc", str(target_cpu), str(tid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        if result.returncode == 0:
            iot_pinned += 1
    print(f"  Pinned {iot_pinned} IOthread(s) to dedicated pCPUs")


def apply_post_launch_tuning(
    *,
    pidfile: str,
    vcpus_total: int,
    host_nodes: list[int],
    pin_threads: bool,
    guest_gpus: list[str],
) -> None:
    """Pin QEMU vCPU/IOthread threads to host NUMA-local CPUs after launch."""
    if not pin_threads:
        return

    print("Pinning vCPU threads to host NUMA nodes...")
    time.sleep(3)
    pid = find_qemu_pid(pidfile=pidfile)
    if pid is None:
        print("  Warning: could not find QEMU PID for thread pinning")
        return
    pin_qemu_threads(
        pid,
        vcpus_total=vcpus_total,
        host_nodes=host_nodes,
        guest_gpus=guest_gpus,
    )
