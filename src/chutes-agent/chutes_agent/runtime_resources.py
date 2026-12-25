"""Measured guest cgroup and project-quota enforcement for native placements.

Production accepts only the mounted encrypted Podman scratch filesystem.
"""

import ctypes
import fcntl
import hashlib
import json
import os
from pathlib import Path
import stat
import struct

from chutes_agent.workload_identity import (
    SSHD_PRIVSEP_TARGET,
    WorkloadIdentity,
    check_id_range,
    placement_key,
)
from chutes_guest_common.native_runtime import WHOLE_GUEST, digest, validate_runtime_policy

# Native-runtime control state (image ledger, per-placement manifests, checkpoints) lives on the
# agent's private tmpfs; the quota-limited workload directories stay on the scratch disk.
NATIVE_RUNTIME_STATE_ROOT = Path("/run/chutes-agent/native-runtime")

FSGETXATTR = 0x801C581F
FSSETXATTR = 0x401C5820
PROJINHERIT = 0x200
PRJQUOTA = 2
Q_SETQUOTA = 0x800008
Q_GETQUOTA = 0x800007

# Podman's image-copy directory (also TMPDIR), outside the 0700 graph root and mode 0711:
# runc opens container-root mount points here from inside the user namespace.
IMAGE_COPY_DIRECTORY_NAME = "tmp"
IMAGE_COPY_DIRECTORY_MODE = 0o711

# The guest's NUMA nodes: node<N>/cpulist, the CPUs of node N.
NUMA_NODES = Path("/sys/devices/system/node")

# A whole-guest job uses every vCPU, so the workload tree's CPU weight drops below the default 100
# and the agent, attestation service and ingress gates outrank it. Reserved placements leave it unset.
WHOLE_GUEST_WORKLOAD_CPU_WEIGHT = "10"


def _cpu_list(text):
    """The CPUs of a kernel list format string such as ``0-59,120``."""
    cpus = []
    for part in text.strip().split(","):
        if part:
            first, _, last = part.partition("-")
            cpus += range(int(first), int(last or first) + 1)
    return cpus


def _format_cpus(cpus):
    """The kernel's list format of ``cpus``, as ``cpuset.cpus`` reads back."""
    ranges = []
    for cpu in sorted(cpus):
        if ranges and cpu == ranges[-1][1] + 1:
            ranges[-1][1] = cpu
        else:
            ranges.append([cpu, cpu])
    return ",".join(str(a) if a == b else f"{a}-{b}" for a, b in ranges)


def workload_cpus(count, *, numa_nodes=NUMA_NODES):
    """The ``cpuset.cpus`` of a workload with ``count`` CPUs: never CPU 0, which stays with the
    control services, and an equal share of every NUMA node. The GPUs of a multi-GPU guest hang off
    several nodes, and each one's transfers and NCCL threads run on the CPUs of its own node. A
    guest with one node gets CPUs 1 to ``count``."""
    nodes = []
    for path in sorted(Path(numa_nodes).glob("node[0-9]*/cpulist"), key=lambda p: int(p.parent.name[4:])):
        nodes.append([cpu for cpu in _cpu_list(path.read_text()) if cpu != 0])
    chosen = []
    while len(chosen) < count and any(nodes):
        for node in nodes:
            if node and len(chosen) < count:
                chosen.append(node.pop(0))
    if len(chosen) < count:
        chosen = range(1, count + 1)
    return _format_cpus(chosen)


def image_copy_directory(scratch):
    """Podman's image-copy directory and TMPDIR on the scratch mounted at ``scratch``."""
    return Path(scratch) / IMAGE_COPY_DIRECTORY_NAME


def guest_memory_bytes(meminfo="/proc/meminfo"):
    memory = None
    for line in Path(meminfo).read_text().splitlines():
        if line.startswith("MemTotal:"):
            memory = int(line.split()[1]) * 1024
            break
    if memory is None or memory <= 0:
        raise RuntimeError("Actual guest memory is unavailable")
    return memory


def observed_native_resources(scratch, *, meminfo="/proc/meminfo"):
    """Actual guest-visible resources, never an L0 assertion or rounded capacity."""
    root = Path(scratch).resolve(strict=True)
    quota = ProjectQuota(root)
    quota.read(100)  # Prove the required kernel quota interface is usable.
    memory = guest_memory_bytes(meminfo)
    usage = os.statvfs(root)
    return {"guest_vcpus": os.cpu_count() or 1, "guest_memory_bytes": memory,
            "scratch_capacity_bytes": usage.f_blocks * usage.f_frsize}


def save_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w") as handle:
        json.dump(value, handle, sort_keys=True, separators=(",", ":"))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    directory = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


class QuotaBlock(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint64) for name in (
        "bhardlimit", "bsoftlimit", "curspace", "ihardlimit", "isoftlimit", "curinodes", "btime", "itime"
    )] + [("valid", ctypes.c_uint32)]


class ProjectQuota:
    def __init__(self, root, *, mountinfo="/proc/self/mountinfo"):
        self.root = Path(root).resolve(strict=True)
        if not os.path.ismount(self.root):
            raise RuntimeError("Native resource enforcement requires mounted encrypted scratch")
        self.device = None
        for line in Path(mountinfo).read_text().splitlines():
            before, after = line.split(" - ", 1)
            left, right = before.split(), after.split()
            if left[4] == str(self.root):
                if right[0] != "ext4" or "prjquota" not in (left[5] + "," + right[2]).split(","):
                    raise RuntimeError("Encrypted scratch lacks ext4 project quota enforcement")
                if not right[1].startswith("/dev/mapper/"):
                    raise RuntimeError("Scratch is not an encrypted mapper device")
                self.device = right[1]
        if self.device is None:
            raise RuntimeError("Scratch mount identity is unavailable")
        self.libc = ctypes.CDLL(None, use_errno=True)
        self.libc.quotactl.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p]
        self.libc.quotactl.restype = ctypes.c_int

    def _call(self, command, project, block):
        rc = self.libc.quotactl((command << 8) | PRJQUOTA, os.fsencode(self.device), project, ctypes.byref(block))
        if rc != 0:
            raise OSError(ctypes.get_errno(), "Project quota operation failed")

    def set_limit(self, project, limit, inode_limit):
        block = QuotaBlock()
        block.bhardlimit = block.bsoftlimit = (limit + 1023) // 1024
        block.ihardlimit = block.isoftlimit = inode_limit
        block.valid = 1 | 4  # QIF_BLIMITS | QIF_ILIMITS: preserve usage counters.
        self._call(Q_SETQUOTA, project, block)
        installed = self.read(project)
        if (installed["limit_bytes"] != (limit + 1023) // 1024 * 1024
                or installed["inode_limit"] != inode_limit):
            raise RuntimeError("Project quota limit was not installed")

    def read(self, project):
        block = QuotaBlock()
        self._call(Q_GETQUOTA, project, block)
        return {"limit_bytes": int(block.bhardlimit) * 1024, "used_bytes": int(block.curspace),
                "inodes": int(block.curinodes), "inode_limit": int(block.ihardlimit)}

    def assign(self, directory, project):
        directory = Path(directory)
        resolved = directory.resolve(strict=True)
        if not resolved.is_relative_to(self.root) or directory.is_symlink():
            raise RuntimeError("Quota target escaped encrypted scratch")
        for base, directories, files in os.walk(resolved, followlinks=False):
            for path in [Path(base)] + [Path(base) / name for name in files]:
                info = path.lstat()
                # Only directories and regular files: opening a leftover FIFO blocks forever, a device
                # may act on open, and neither answers FS_IOC_FSGETXATTR.
                if not (stat.S_ISDIR(info.st_mode) or stat.S_ISREG(info.st_mode)):
                    continue
                fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK)
                try:
                    raw = bytearray(28)
                    fcntl.ioctl(fd, FSGETXATTR, raw, True)
                    flags, extsize, nextents, _old, cow = struct.unpack("=IIIII", raw[:20])
                    flags = flags | PROJINHERIT if stat.S_ISDIR(info.st_mode) else flags
                    replacement = struct.pack("=IIIII8s", flags, extsize, nextents, project, cow, bytes(8))
                    fcntl.ioctl(fd, FSSETXATTR, replacement)
                finally:
                    os.close(fd)
            directories[:] = [name for name in directories if not (Path(base) / name).is_symlink()]


def native_runtime_state_root(*, create=False):
    """The tmpfs directory of native-runtime control state (``create``: made 0700 when absent)."""
    root = Path(NATIVE_RUNTIME_STATE_ROOT)
    if create:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
    return root


class RuntimeResources:
    def __init__(self, launch, scratch, *, quota=None, cgroup_root="/sys/fs/cgroup", state_base=None,
                 numa_nodes=NUMA_NODES):
        self.policy = validate_runtime_policy(launch.get("runtime_policy"), launch.get("runtime_policy_sha256"))
        self.identity = {key: launch[key] for key in (
            "server_id", "config_id", "enrollment_generation", "placement_generation", "operation_id")}
        self.policy_sha256 = digest(self.policy)
        self.placement_binding = launch.get("placement_binding")
        self.scratch = Path(scratch).resolve(strict=True)
        self.quota = quota if quota is not None else ProjectQuota(self.scratch)
        self.key = placement_key(self.identity)
        # A container-root placement's scratch is owned by the container's root.
        self.workload_identity = WorkloadIdentity.for_launch(launch)
        self.root = self.scratch / "native-runtime" / self.key
        # Control state (manifest, log/telemetry checkpoints) on guest-memory tmpfs.
        self.state_root = Path(state_base if state_base is not None else NATIVE_RUNTIME_STATE_ROOT) / self.key
        self.cgroup_base = Path(cgroup_root) / "chutes-workloads"
        self.cgroup = self.cgroup_base / self.key
        self.projects = {name: 1000 + int(hashlib.sha256((self.key + name).encode()).hexdigest()[:7], 16)
                         for name in ("workload", "cache", "logs")}
        self.projects["image_store"] = 100  # One guest-owned image pool, never private volume data.
        capacity = os.statvfs(self.scratch)
        inode_capacity = capacity.f_files - self.policy["scratch"]["control_reserve_inodes"]
        total_budget = sum(self.policy["scratch"][name + "_bytes"] for name in self.projects)
        self.inode_limits = {name: inode_capacity * self.policy["scratch"][name + "_bytes"] // total_budget
                             for name in self.projects}
        if inode_capacity <= 0 or any(limit <= 0 for limit in self.inode_limits.values()):
            raise RuntimeError("Scratch cannot preserve control and workload inode budgets")
        a = self.policy["application"]
        self.whole_guest = a.get("allocation") == WHOLE_GUEST
        if self.whole_guest:
            # The whole guest: no CPU quota, every CPU (CPU 0 included) and no memory limit below
            # the guest's own, so the job's limit is the VM and never a number it cannot reach.
            last_cpu = self.policy["guest"]["vcpus"] - 1
            self.controls = {"cpu.max": "max 100000", "cpuset.cpus": "0" if last_cpu == 0 else f"0-{last_cpu}",
                "memory.max": "max", "memory.swap.max": "0", "memory.oom.group": "1",
                "pids.max": str(self.policy["runtime"]["pids_limit"])}
            self.tree_controls = {"cpu.weight": WHOLE_GUEST_WORKLOAD_CPU_WEIGHT}
        else:
            self.controls = {"cpu.max": f"{a['cpu_millis'] * 100} 100000",
                "cpuset.cpus": workload_cpus((a["cpu_millis"] + 999) // 1000, numa_nodes=numa_nodes),
                "memory.max": str(a["memory_bytes"]), "memory.swap.max": "0", "memory.oom.group": "1",
                "pids.max": str(self.policy["runtime"]["pids_limit"])}
            self.tree_controls = {}

    def prepare(self):
        if (os.cpu_count() or 0) < self.policy["guest"]["vcpus"]:
            raise RuntimeError("Guest exposes fewer CPUs than the signed resource shape")
        if guest_memory_bytes() < self.policy["guest"]["memory_bytes"]:
            raise RuntimeError("Actual guest memory is below the signed resource snapshot")
        container_root = self.workload_identity.container_root
        if container_root:
            check_id_range(self.workload_identity.id_base)
        fs = os.statvfs(self.scratch)
        minimum_scratch = sum((self.policy["scratch"][name] + 1023) // 1024 * 1024 for name in (
            "workload_bytes", "cache_bytes", "image_store_bytes", "logs_bytes"
        )) + self.policy["scratch"]["control_reserve_bytes"]
        if fs.f_blocks * fs.f_frsize < minimum_scratch:
            raise RuntimeError("Actual scratch cannot preserve all signed resource budgets")
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.state_root.mkdir(mode=0o700, parents=True, exist_ok=True)
        manifest = self.state_root / "identity.json"
        document = {"identity": self.identity, "policy": self.policy, "policy_sha256": self.policy_sha256,
                    "placement_binding": self.placement_binding,
                    "projects": self.projects, "inode_limits": self.inode_limits}
        if container_root:
            # The container id base is recorded with the placement, so a restarted agent
            # finds the same range.
            document["container_id_base"] = self.workload_identity.id_base
        if manifest.exists() and json.loads(manifest.read_text()) != document:
            raise RuntimeError("Native resource directory belongs to another policy")
        if not manifest.exists():
            for name in ("workload", "cache", "logs"):
                existing = self.quota.read(self.projects[name])
                if existing["used_bytes"] or existing["inodes"]:
                    raise RuntimeError("Project identity collides with retained scratch custody")
        save_json(manifest, document)
        for name in ("workload", "cache", "logs"):
            directory = self.root / name
            directory.mkdir(mode=0o755, exist_ok=True)
            self.quota.set_limit(self.projects[name], self.policy["scratch"][name + "_bytes"], self.inode_limits[name])
            self.quota.assign(directory, self.projects[name])
            if name != "logs":
                os.chown(directory, *self.workload_identity.owner())
        if container_root:
            # /tmp as on any system (root-owned, 1777): apt's _apt sandbox and other container users
            # write their temporary files there.
            os.chmod(self.root / "workload", 0o1777)
            privsep = self._sshd_privsep()
            privsep.mkdir(mode=0o755, exist_ok=True)
            os.chown(privsep, *self.workload_identity.owner())
            os.chmod(privsep, 0o755)
        images = self.scratch / "storage"
        images.mkdir(mode=0o700, exist_ok=True)
        # Assigned with the image store, so its quota charges a pull's staged blobs.
        copies = image_copy_directory(self.scratch)
        copies.mkdir(mode=IMAGE_COPY_DIRECTORY_MODE, exist_ok=True)
        self.quota.set_limit(100, self.policy["scratch"]["image_store_bytes"], self.inode_limits["image_store"])
        self.quota.assign(images, 100)
        self.quota.assign(copies, 100)
        os.chmod(copies, IMAGE_COPY_DIRECTORY_MODE)
        # The caller holds the lifecycle lock: no other placement can change these controls.
        parent = self.cgroup_base.parent
        required = {"cpu", "cpuset", "memory", "pids"}
        if not required.issubset(set((parent / "cgroup.controllers").read_text().split())):
            raise RuntimeError("Required cgroup v2 controllers are unavailable")
        (parent / "cgroup.subtree_control").write_text("+cpu +cpuset +memory +pids")
        self.cgroup_base.mkdir(exist_ok=True)
        (self.cgroup_base / "cgroup.subtree_control").write_text("+cpu +cpuset +memory +pids")
        for name, value in self.tree_controls.items():
            (self.cgroup_base / name).write_text(value)
        self.cgroup.mkdir(exist_ok=True)
        (self.cgroup / "cpuset.mems").write_text((parent / "cpuset.mems.effective").read_text().strip())
        for name, value in self.controls.items():
            (self.cgroup / name).write_text(value)
        if not self.verify()["policy_verified"]:
            raise RuntimeError("Native runtime controls could not be read back")

    def _sshd_privsep(self):
        """An empty directory owned by the container's root, bound read-only at /run/sshd."""
        return self.root / "sshd-privsep"

    def model_scratch(self):
        """The agent-only directory (0700, never bound into the container) that holds the
        placement's model images, their trees and fill downloads, charged to the signed cache
        budget's project quota."""
        directory = self.root / "models"
        directory.mkdir(mode=0o700, exist_ok=True)
        if directory.is_symlink() or not directory.is_dir():
            raise RuntimeError("Model scratch is not a directory")
        os.chmod(directory, 0o700)
        self.quota.assign(directory, self.projects["cache"])
        return directory

    def container_args(self):
        p = self.policy
        extra = []
        if self.workload_identity.container_root:
            extra = ["-v", f"{self._sshd_privsep()}:{SSHD_PRIVSEP_TARGET}:ro"]
        # A whole-guest container's only bound is its placement cgroup: the whole VM.
        limits = [] if self.whole_guest else [
            "--cpus", str(p["application"]["cpu_millis"] / 1000),
            "--memory", str(p["application"]["memory_bytes"]),
            "--memory-swap", str(p["application"]["memory_bytes"])]
        return ["--cgroup-parent", "/chutes-workloads/" + self.key, *limits,
            "--pids-limit", str(p["runtime"]["pids_limit"]),
            "--shm-size", str(p["runtime"]["shm_bytes"]),
            "--log-driver", "k8s-file", "--log-opt", "max-size=" + str(p["logs"]["raw_capture_bytes"]),
            "--log-opt", "path=" + str(self.root / "logs" / "raw.log"),
            "-v", f"{self.root / 'workload'}:/tmp:rw", "-v", f"{self.root / 'cache'}:/cache:rw",
            "-v", f"{self.root / 'logs'}:/run/chutes-native-logs:ro",
            "-e", "CHUTES_NATIVE_LOG_PATH=/run/chutes-native-logs/_chute.log", *extra]

    def bind_writable_layer(self, inspect):
        if inspect.get("State", {}).get("Running"):
            raise RuntimeError(
                "Container started before its writable quota was installed"
            )
        data = inspect.get("GraphDriver", {}).get("Data", {})
        images = self.scratch / "storage"
        directories = []
        for name in ("UpperDir", "WorkDir"):
            value = data.get(name)
            if not isinstance(value, str) or not value:
                raise RuntimeError(
                    f"Podman did not expose {name} for quota enforcement"
                )
            directory = Path(value)
            if not directory.is_absolute():
                raise RuntimeError(f"Podman {name} is not an absolute directory")
            try:
                resolved = directory.resolve(strict=True)
            except (OSError, ValueError) as exc:
                raise RuntimeError(
                    f"Podman {name} is unavailable for quota enforcement"
                ) from exc
            if (
                resolved != directory
                or not resolved.is_dir()
                or resolved == images
                or not resolved.is_relative_to(images)
            ):
                raise RuntimeError(
                    f"Podman {name} is not an unaliased directory in encrypted image storage"
                )
            directories.append(resolved)
        if (
            directories[0] == directories[1]
            or directories[0].parent != directories[1].parent
        ):
            raise RuntimeError(
                "Podman writable and work directories do not belong to the same layer"
            )
        # Validate both before changing either. OverlayFS creates copy-up inodes
        # in WorkDir, then links/renames them into UpperDir; ext4 PROJINHERIT
        # rejects that operation when their project IDs differ.
        for directory in directories:
            self.quota.assign(directory, self.projects["workload"])

    def verify(self):
        verified = True
        quotas = {}
        try:
            for name, expected in self.controls.items():
                if (self.cgroup / name).read_text().strip() != expected:
                    verified = False
            for name, expected in self.tree_controls.items():
                if (self.cgroup_base / name).read_text().strip() != expected:
                    verified = False
            for name, project in self.projects.items():
                value = self.quota.read(project)
                quotas[name] = value
                if value["limit_bytes"] != (self.policy["scratch"][name + "_bytes"] + 1023) // 1024 * 1024:
                    verified = False
                if value["used_bytes"] > value["limit_bytes"]:
                    verified = False
                if value["inode_limit"] != self.inode_limits[name] or value["inodes"] > value["inode_limit"]:
                    verified = False
        except (OSError, ValueError):
            verified = False
        return {"policy_sha256": self.policy_sha256, "policy_verified": verified, "quotas": quotas}

    def metrics(self):
        result = self.verify()
        for file, key in (("memory.current", "memory_current_bytes"), ("memory.peak", "memory_peak_bytes"),
                          ("pids.current", "pids_current")):
            try:
                result[key] = int((self.cgroup / file).read_text())
            except (OSError, ValueError):
                result[key] = None
        for file, prefix in (("cpu.stat", "cpu_"), ("memory.events", "memory_")):
            try:
                for line in (self.cgroup / file).read_text().splitlines():
                    key, value = line.split()
                    if key in {"usage_usec", "throttled_usec", "nr_throttled", "oom", "oom_kill", "max"}:
                        result[prefix + key] = int(value)
            except (OSError, ValueError):
                result[prefix + "unknown"] = True
        usage = os.statvfs(self.scratch)
        result["scratch_free_bytes"] = usage.f_bavail * usage.f_frsize
        result["scratch_free_inodes"] = usage.f_favail
        result["disk_pressure"] = (
            result["scratch_free_bytes"] < self.policy["scratch"]["control_reserve_bytes"]
            or result["scratch_free_inodes"] < self.policy["scratch"]["control_reserve_inodes"]
        )
        return result

    def cleanup_cgroup(self):
        if self.cgroup.exists():
            events = (self.cgroup / "cgroup.events").read_text()
            if "populated 1" in events:
                raise RuntimeError("Workload cgroup still contains processes")
            for path in sorted(self.cgroup.rglob("*"), reverse=True):
                if path.is_dir():
                    path.rmdir()
            self.cgroup.rmdir()
