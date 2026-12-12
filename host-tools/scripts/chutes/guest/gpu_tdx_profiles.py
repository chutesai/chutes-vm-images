"""Canonical direct-boot GPU launch profile contracts.

Three signed documents beside this module: ``gpu-tdx-launch-profiles.json`` (whole-fabric path,
``load_gpu_tdx_launch_contract``), ``gpu-platform-launch-profiles.json`` (per-workload shapes,
``load_gpu_platform_profile_contract``) and ``gpu-platform-launch-profiles.sev-snp.json`` (the
SEV-SNP document of the same grammar, ``tee_type: "sev-snp"``, flat shapes only).
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from chutes.guest.gpu.profiles import GPU_PROFILES

PROFILE_PATH = Path(__file__).with_name("gpu-tdx-launch-profiles.json")
PROFILE_SCHEMA = "chutes.gpu-tdx-launch-profiles"
PROFILE_SCHEMA_VERSION = 1
# The whole-fabric path's management modes: platform (the guest runs the Chutes agent) and miner
# (the host's miner runs k3s in the guest). Images this repository builds admit only platform.
MANAGEMENT_MODES = ("platform", "miner")
PLATFORM_PROFILE_PATH = Path(__file__).with_name("gpu-platform-launch-profiles.json")
# Each TEE's launches load only their own document.
SNP_PLATFORM_PROFILE_PATH = Path(__file__).with_name(
    "gpu-platform-launch-profiles.sev-snp.json"
)
PLATFORM_TEE_TYPES = ("tdx", "sev-snp")
PLATFORM_PROFILE_PATHS_BY_TEE = {
    "tdx": PLATFORM_PROFILE_PATH,
    "sev-snp": SNP_PLATFORM_PROFILE_PATH,
}
PLATFORM_PROFILE_SCHEMA = "chutes.gpu-platform-profile-contract.v1"
PLATFORM_PROFILE_SCHEMA_VERSION = 1
# No platform-contract profile has a miner-mode measurement.
PLATFORM_MANAGEMENT_MODES = ("platform",)
DEVICE_ORDER = (
    "root",
    "network",
    "config",
    "scratch",
    "gpu-infra:miner-only",
    "vsock",
    "iommufd",
    "pxb:profile-order",
    "vfio:assigned-order",
    "fw_cfg:profile-order",
    "option-rom:profile",
)
_PROFILE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")
_PCI_ID_RE = re.compile(r"^[0-9a-f]{4}$")
_TOP_LEVEL_KEYS = {
    "schema",
    "version",
    "allocation_policy",
    "management_modes",
    "device_order",
    "profiles",
    "unsupported_profiles",
}
_PROFILE_KEYS = {
    "id",
    "model",
    "pci_vendor_id",
    "pci_device_ids",
    "expected_gpu_identifiers",
    "gpu_count",
    "vram_mib",
    "allocation",
    "host",
    "guest",
    "qemu",
    "firmware",
    "topology",
    "pci",
    "smbios",
    "fw_cfg",
    "option_roms",
    "policy",
}


@dataclass(frozen=True)
class GpuTdxLaunchProfile:
    profile_id: str
    model: str
    gpu_count: int
    expected_gpu_identifiers: tuple[str, ...]
    pci_device_ids: tuple[str, ...]
    vcpus: int
    memory_mib: int
    smp: str
    document: dict[str, Any]

    def require_whole_fabric(self, gpu_count: int) -> None:
        if gpu_count != self.gpu_count:
            raise ValueError(
                f"profile {self.profile_id} is an indivisible {self.gpu_count}-GPU "
                f"whole fabric; requested partial group of {gpu_count}"
            )

    def measurement_name(self, *, version: str, management_mode: str) -> str:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._+-]{0,127}", version):
            raise ValueError("GPU image version is invalid")
        if management_mode not in MANAGEMENT_MODES:
            raise ValueError("GPU management_mode must be platform or miner")
        return f"gpu-baremetal-tdx-{version}-{self.profile_id}-{management_mode}"


@dataclass(frozen=True)
class GpuTdxLaunchContract:
    canonical_bytes: bytes
    digest_sha256: str
    management_modes: tuple[str, ...]
    device_order: tuple[str, ...]
    profiles: tuple[GpuTdxLaunchProfile, ...]
    unsupported_profiles: tuple[GpuTdxLaunchProfile, ...]
    document: dict[str, Any]

    def by_id(self, profile_id: str) -> GpuTdxLaunchProfile:
        for profile in self.profiles:
            if profile.profile_id == profile_id:
                return profile
        if any(
            profile.profile_id == profile_id for profile in self.unsupported_profiles
        ):
            raise ValueError(
                f"GPU TDX launch profile {profile_id} is uncharacterized and cannot be selected"
            )
        raise ValueError(f"unknown GPU TDX launch profile: {profile_id}")


def _require_exact_keys(value: Any, expected: set[str], path: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != expected:
        actual = set(value) if isinstance(value, dict) else set()
        raise ValueError(
            f"{path} must contain exactly {sorted(expected)} "
            f"(missing={sorted(expected - actual)}, unknown={sorted(actual - expected)})"
        )
    return value


def _positive_int(value: Any, path: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{path} must be a positive integer")
    return value


def _nonnegative_int(value: Any, path: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{path} must be a non-negative integer")
    return value


def _string(value: Any, path: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or any(ord(character) < 0x20 for character in value)
    ):
        raise ValueError(f"{path} must be a non-empty printable string")
    return value


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    document: dict[str, Any] = {}
    for key, value in pairs:
        if key in document:
            raise ValueError(f"duplicate GPU launch-profile key: {key}")
        document[key] = value
    return document


def canonical_profile_bytes(document: dict[str, Any]) -> bytes:
    return (
        json.dumps(
            document,
            allow_nan=False,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("ascii")
        + b"\n"
    )


def _validate_profile(
    value: Any,
    *,
    index: int,
    seen_ids: set[str],
) -> GpuTdxLaunchProfile:
    path = f"profiles[{index}]"
    profile = _require_exact_keys(value, _PROFILE_KEYS, path)
    profile_id = profile["id"]
    if (
        not isinstance(profile_id, str)
        or not _PROFILE_ID_RE.fullmatch(profile_id)
        or profile_id in seen_ids
    ):
        raise ValueError(f"{path}.id is invalid or duplicated")
    seen_ids.add(profile_id)
    model = _string(profile["model"], f"{path}.model")
    characterized = GPU_PROFILES.get(model)
    if characterized is None:
        raise ValueError(f"{path}.model is not a characterized GPU profile")

    if profile["pci_vendor_id"] != "10de":
        raise ValueError(f"{path}.pci_vendor_id must be NVIDIA 10de")
    pci_device_ids = profile["pci_device_ids"]
    if (
        not isinstance(pci_device_ids, list)
        or not pci_device_ids
        or any(
            not isinstance(value, str) or not _PCI_ID_RE.fullmatch(value)
            for value in pci_device_ids
        )
        or pci_device_ids != sorted(set(pci_device_ids))
        or pci_device_ids
        != sorted(value.lower() for value in characterized.pci_device_ids)
    ):
        raise ValueError(
            f"{path}.pci_device_ids do not match the characterized profile"
        )
    identifiers = profile["expected_gpu_identifiers"]
    if (
        not isinstance(identifiers, list)
        or not identifiers
        or identifiers != sorted(set(identifiers))
        or any(
            not isinstance(value, str)
            or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", value)
            for value in identifiers
        )
    ):
        raise ValueError(f"{path}.expected_gpu_identifiers are invalid")
    gpu_count = _positive_int(profile["gpu_count"], f"{path}.gpu_count")
    if gpu_count != 8:
        raise ValueError(
            f"{path} must represent the characterized eight-GPU whole fabric"
        )
    if (
        _positive_int(profile["vram_mib"], f"{path}.vram_mib")
        != characterized.vram_gb * 1024
    ):
        raise ValueError(f"{path}.vram_mib does not match the characterized profile")

    allocation = _require_exact_keys(
        profile["allocation"],
        {"kind", "groups", "devices_per_group", "allow_partial"},
        f"{path}.allocation",
    )
    _positive_int(allocation["groups"], f"{path}.allocation.groups")
    _positive_int(
        allocation["devices_per_group"],
        f"{path}.allocation.devices_per_group",
    )
    if allocation != {
        "kind": "whole-fabric",
        "groups": 1,
        "devices_per_group": gpu_count,
        "allow_partial": False,
    }:
        raise ValueError(f"{path}.allocation must be one indivisible whole fabric")

    host = _require_exact_keys(
        profile["host"],
        {"logical_cpus", "sockets", "reserved_logical_cpus"},
        f"{path}.host",
    )
    if (
        host["logical_cpus"] != characterized.host_cpus
        or host["sockets"] != characterized.host_sockets
        or host["reserved_logical_cpus"] != characterized.host_reserved_cpus
    ):
        raise ValueError(f"{path}.host does not match characterized CPU topology")
    guest = _require_exact_keys(
        profile["guest"],
        {"vcpus", "memory_mib", "smp"},
        f"{path}.guest",
    )
    expected_memory_mib = gpu_count * characterized.ram_per_gpu_gb * 1024
    if (
        guest["vcpus"] != characterized.vcpus
        or guest["memory_mib"] != expected_memory_mib
        or guest["smp"] != characterized.smp_topology
    ):
        raise ValueError(f"{path}.guest does not match characterized CPU/RAM shape")

    qemu = _require_exact_keys(
        profile["qemu"],
        {
            "distribution",
            "upstream_version",
            "binary",
            "package",
            "package_version",
            "machine_type",
            "cpu",
            "predictor_cpu",
        },
        f"{path}.qemu",
    )
    for field, item in qemu.items():
        _string(item, f"{path}.qemu.{field}")
    if (
        qemu["binary"] != "qemu-system-x86_64"
        or qemu["package"] != "qemu-system-x86"
        or not re.fullmatch(r"pc-q35-[0-9]+\.[0-9]+", qemu["machine_type"])
        or qemu["cpu"] != "host,-avx10"
        or qemu["predictor_cpu"] != "max,phys-bits=46"
    ):
        raise ValueError(f"{path}.qemu is not the canonical direct-TDX identity")

    firmware = _require_exact_keys(
        profile["firmware"],
        {"filename"},
        f"{path}.firmware",
    )
    if firmware["filename"] != characterized.firmware_filename:
        raise ValueError(f"{path}.firmware does not match the characterized TDVF")

    topology = _require_exact_keys(
        profile["topology"],
        {
            "kind",
            "host_numa_nodes",
            "gpu_numa_nodes",
            "nvswitch_count",
            "infiniband_count",
            "nvlink_links_per_pair",
        },
        f"{path}.topology",
    )
    if topology["kind"] not in {"flat", "numa-pxb"}:
        raise ValueError(f"{path}.topology.kind is invalid")
    if topology["host_numa_nodes"] is not None:
        _positive_int(topology["host_numa_nodes"], f"{path}.topology.host_numa_nodes")
    if not isinstance(topology["gpu_numa_nodes"], list) or any(
        not isinstance(node, int) or isinstance(node, bool) or node < 0
        for node in topology["gpu_numa_nodes"]
    ):
        raise ValueError(f"{path}.topology.gpu_numa_nodes is invalid")
    for field in ("nvswitch_count", "infiniband_count"):
        _nonnegative_int(topology[field], f"{path}.topology.{field}")
    _positive_int(
        topology["nvlink_links_per_pair"],
        f"{path}.topology.nvlink_links_per_pair",
    )
    if topology["kind"] == "numa-pxb":
        if (
            topology["host_numa_nodes"] != 2
            or len(topology["gpu_numa_nodes"]) != gpu_count
            or any(node not in {0, 1} for node in topology["gpu_numa_nodes"])
        ):
            raise ValueError(f"{path}.topology is not a complete two-node PXB layout")
    elif topology["gpu_numa_nodes"]:
        raise ValueError(f"{path}.topology flat mode must omit device NUMA placement")

    pci = _require_exact_keys(
        profile["pci"],
        {
            "root_port_start",
            "root_slot_start",
            "pxb_bus_start",
            "pxb_bus_stride",
            "pxb_root_slot_start",
            "gpu_bar_mib",
            "use_gpu_bar_fw_cfg",
        },
        f"{path}.pci",
    )
    for field in (
        "root_port_start",
        "root_slot_start",
        "pxb_bus_start",
        "pxb_bus_stride",
        "pxb_root_slot_start",
        "gpu_bar_mib",
    ):
        _positive_int(pci[field], f"{path}.pci.{field}")
    if (
        pci["gpu_bar_mib"] != characterized.bar_size_mb
        or pci["use_gpu_bar_fw_cfg"] is not characterized.use_ovmf_mmio_fw_cfg
    ):
        raise ValueError(f"{path}.pci does not match characterized BAR policy")

    smbios = profile["smbios"]
    if not isinstance(smbios, list) or any(
        not isinstance(item, str) or not item for item in smbios
    ):
        raise ValueError(f"{path}.smbios must be an exact string list")
    fw_cfg = profile["fw_cfg"]
    expected_fw_cfg = (
        [
            f"name=opt/ovmf/X-PciMmio64Mb{item},string={characterized.bar_size_mb}"
            for item in range(1, gpu_count + 1)
        ]
        if characterized.use_ovmf_mmio_fw_cfg
        else []
    )
    if fw_cfg != expected_fw_cfg:
        raise ValueError(f"{path}.fw_cfg does not match characterized BAR inputs")
    if profile["option_roms"] != {"virtio_net": "", "vfio_gpu_romfile": None}:
        raise ValueError(f"{path}.option_roms do not match the characterized launch")

    policy = _require_exact_keys(
        profile["policy"],
        {
            "cc_mode",
            "ppcie_mode",
            "passthrough_nvswitches",
            "passthrough_infiniband",
            "fabric_manager_required",
            "host_bridge_policy",
            "reset_args",
        },
        f"{path}.policy",
    )
    expected_policy = {
        "cc_mode": "on",
        "ppcie_mode": "off",
        "passthrough_nvswitches": False,
        "passthrough_infiniband": False,
        "fabric_manager_required": True,
        "host_bridge_policy": "exclude-cx7-smdl-sw_mng",
        "reset_args": ["--reset-with-sbr", "--reset-after-cc-mode-switch"],
    }
    if policy != expected_policy:
        raise ValueError(
            f"{path}.policy does not match characterized whole-fabric behavior"
        )

    return GpuTdxLaunchProfile(
        profile_id=profile_id,
        model=model,
        gpu_count=gpu_count,
        expected_gpu_identifiers=tuple(identifiers),
        pci_device_ids=tuple(pci_device_ids),
        vcpus=guest["vcpus"],
        memory_mib=guest["memory_mib"],
        smp=guest["smp"],
        document=profile,
    )


@lru_cache(maxsize=1)
def load_gpu_tdx_launch_contract(path: Path = PROFILE_PATH) -> GpuTdxLaunchContract:
    raw = path.read_bytes()
    try:
        document = json.loads(
            raw.decode("ascii"),
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=lambda value: (_ for _ in ()).throw(
                ValueError(f"invalid JSON constant: {value}")
            ),
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid GPU TDX launch-profile JSON: {path}") from exc
    root = _require_exact_keys(document, _TOP_LEVEL_KEYS, "GPU launch contract")
    if (
        root["schema"] != PROFILE_SCHEMA
        or not isinstance(root["version"], int)
        or isinstance(root["version"], bool)
        or root["version"] != PROFILE_SCHEMA_VERSION
    ):
        raise ValueError("unsupported GPU TDX launch-profile contract")
    if root["allocation_policy"] != "whole-fabric":
        raise ValueError("GPU TDX allocation policy must be whole-fabric")
    if root["management_modes"] != list(MANAGEMENT_MODES):
        raise ValueError("GPU TDX management modes must be platform then miner")
    if root["device_order"] != list(DEVICE_ORDER):
        raise ValueError("GPU TDX device order is not canonical")
    raw_profiles = root["profiles"]
    if not isinstance(raw_profiles, list) or not raw_profiles:
        raise ValueError("GPU TDX profiles must be a non-empty list")
    seen_ids: set[str] = set()
    profiles = tuple(
        _validate_profile(item, index=index, seen_ids=seen_ids)
        for index, item in enumerate(raw_profiles)
    )
    unsupported_values = root["unsupported_profiles"]
    if not isinstance(unsupported_values, list):
        raise ValueError("unsupported GPU TDX profiles must be a list")
    unsupported_profiles = []
    for index, item in enumerate(unsupported_values):
        if not isinstance(item, dict) or set(item) != _PROFILE_KEYS | {
            "status",
            "reason",
        }:
            raise ValueError(
                f"unsupported_profiles[{index}] must contain exact profile/status fields"
            )
        if (
            item["status"] != "uncharacterized"
            or not isinstance(item["reason"], str)
            or not item["reason"]
        ):
            raise ValueError(
                f"unsupported_profiles[{index}] must explain uncharacterized status"
            )
        profile_document = {
            key: value for key, value in item.items() if key not in {"status", "reason"}
        }
        unsupported_profiles.append(
            _validate_profile(
                profile_document,
                index=len(raw_profiles) + index,
                seen_ids=seen_ids,
            )
        )
    canonical = canonical_profile_bytes(root)
    return GpuTdxLaunchContract(
        canonical_bytes=canonical,
        digest_sha256=hashlib.sha256(canonical).hexdigest(),
        management_modes=MANAGEMENT_MODES,
        device_order=DEVICE_ORDER,
        profiles=profiles,
        unsupported_profiles=tuple(unsupported_profiles),
        document=root,
    )


# --- chutes.gpu-platform-profile-contract.v1 (gpu_per_workload_td_v1) ------------------

_PLATFORM_TOP_LEVEL_KEYS = {"schema", "version", "profiles", "unsupported_profiles"}
# Only in the SEV-SNP document; absent means TDX (an explicit "tdx" is refused).
_PLATFORM_TOP_LEVEL_OPTIONAL_KEYS = {"tee_type"}
_PLATFORM_MEASUREMENT_PREFIX_BY_TEE = {
    "tdx": "gpu-platform-tdx-",
    "sev-snp": "gpu-platform-snp-",
}
_PLATFORM_PROFILE_KEYS = {
    "profile_id",
    "model",
    "gpu_identifier",
    "status",
    "pcie_only",
    "fabric_manager_required",
    "candidate_gpu_counts",
    "shapes",
}
_PLATFORM_SHAPE_KEYS = {
    "shape_id",
    "gpu_count",
    "vcpus",
    "memory_mib",
    "scratch_gb",
    "mmio64_mib",
    "guest_pci_slot_map",
    "measurement_name",
}
_NATIVE_ALLOCATION_KEYS = {"application_cpu_millis", "application_memory_bytes", "cache_bytes"}
# Optional fabric keys, omitted when absent so they never enter the bytes or digests of a profile
# without them (an absent fabric_tenancy means exclusive).
_PLATFORM_PROFILE_OPTIONAL_KEYS = {"multi_gpu_mode", "nvswitch_count", "fabric_tenancy"}
_PLATFORM_SHAPE_OPTIONAL_KEYS = {"guest_nvswitch_slot_map"}
_PLATFORM_IDENTIFIER_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_PLATFORM_MEASUREMENT_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]{0,255}$")
_GUEST_BDF_RE = re.compile(r"^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$")


# TDX platform shapes: one pxb-pcie per host NUMA node carrying a GPU; the Kth GPU on node N sits at
# guest 0000:<128+32N+K>:00.0, so guest_pci_slot_map pins the per-GPU node layout.
PLATFORM_HOST_NUMA_NODES = (0, 1)
PLATFORM_PXB_BUS_START = 128
PLATFORM_PXB_BUS_STRIDE = 32
PLATFORM_PXB_ROOT_SLOT_START = 0x18
# Root ports take addresses 0x1..0x1f: at most 31 GPUs before the next expander's bus range.
PLATFORM_PXB_ROOT_PORTS_PER_NODE = PLATFORM_PXB_BUS_STRIDE - 1
_PLATFORM_LAYOUT_SLOT_RE = re.compile(r"^0000:([0-9a-f]{2}):00\.0$")

# Effective multi-GPU mode: multi_gpu_mode if set, else none (PCIe-only) or nvle. protected-pcie
# passes the NVSwitches through one more expander (guest bus 0xc0). Pinned by the fabric vectors
# fixture.
MULTI_GPU_MODES = ("none", "protected-pcie", "nvle")
NVLE_BASEBOARD_GPU_COUNT = 8
# Optional fabric tenancy: spt (one GPU per TD, no host FM) or partitioned (Shared NVSwitch
# partitions); absent means exclusive. Rules in _validate_platform_tenancy.
FABRIC_TENANCIES = ("spt", "partitioned")
NVLE_PARTITION_GPU_COUNTS = frozenset({2, 4, 8})
PLATFORM_NVSWITCH_PXB_BUS = PLATFORM_PXB_BUS_START + PLATFORM_PXB_BUS_STRIDE * 2
PLATFORM_NVSWITCH_PXB_ROOT_SLOT = PLATFORM_PXB_ROOT_SLOT_START + 2
PLATFORM_NVSWITCH_MAX = PLATFORM_PXB_ROOT_PORTS_PER_NODE


def platform_guest_nvswitch_slot_map(nvswitch_count: Any) -> tuple[str, ...]:
    """The fixed guest slot plan of ``nvswitch_count`` passed-through NVSwitches."""

    if (
        not isinstance(nvswitch_count, int)
        or isinstance(nvswitch_count, bool)
        or not 1 <= nvswitch_count <= PLATFORM_NVSWITCH_MAX
    ):
        raise ValueError(
            "NVSwitch count must be an integer in "
            f"1..{PLATFORM_NVSWITCH_MAX} for the switch plan"
        )
    return tuple(
        f"0000:{PLATFORM_NVSWITCH_PXB_BUS + index:02x}:00.0"
        for index in range(1, nvswitch_count + 1)
    )


def effective_multi_gpu_mode(profile: Any) -> str:
    """``protected-pcie`` when explicit, else ``none`` for ``pcie_only`` or an ``spt``
    tenancy, else ``nvle`` (a ``partitioned`` tenancy included)."""

    if isinstance(profile, dict):
        explicit, pcie_only = profile.get("multi_gpu_mode"), profile.get("pcie_only")
        tenancy = profile.get("fabric_tenancy")
    else:
        explicit = getattr(profile, "multi_gpu_mode", None)
        pcie_only = getattr(profile, "pcie_only", None)
        tenancy = getattr(profile, "fabric_tenancy", None)
    if explicit is not None:
        if explicit != "protected-pcie":
            raise ValueError(
                "explicit multi_gpu_mode must be protected-pcie; none and nvle are implied"
            )
        return explicit
    if not isinstance(pcie_only, bool):
        raise ValueError("GPU platform profile pcie_only must be a boolean")
    if tenancy is not None and tenancy not in FABRIC_TENANCIES:
        raise ValueError(
            "GPU platform profile fabric_tenancy must be spt or partitioned"
        )
    return "none" if pcie_only or tenancy == "spt" else "nvle"


def platform_pxb_bus_number(numa_node: int) -> int:
    """Guest root bus number of the expander for one host NUMA node."""

    if numa_node not in PLATFORM_HOST_NUMA_NODES:
        raise ValueError(
            f"GPU platform host NUMA node {numa_node} is not characterized"
        )
    return PLATFORM_PXB_BUS_START + PLATFORM_PXB_BUS_STRIDE * numa_node


def _require_platform_layout(gpu_numa_nodes: Any) -> tuple[int, ...]:
    layout = tuple(gpu_numa_nodes)
    if (
        not layout
        or any(
            isinstance(node, bool)
            or not isinstance(node, int)
            or node not in PLATFORM_HOST_NUMA_NODES
            for node in layout
        )
        or list(layout) != sorted(layout)
        or any(
            layout.count(node) > PLATFORM_PXB_ROOT_PORTS_PER_NODE
            for node in set(layout)
        )
    ):
        raise ValueError(
            "GPU platform NUMA layout must be a non-empty non-decreasing list of "
            f"host nodes {list(PLATFORM_HOST_NUMA_NODES)} with at most "
            f"{PLATFORM_PXB_ROOT_PORTS_PER_NODE} GPUs per node"
        )
    return layout


def platform_guest_pci_slot_map(gpu_numa_nodes: Any) -> tuple[str, ...]:
    """The deterministic NUMA/PXB guest slot plan for one per-GPU node layout.

    ``gpu_numa_nodes`` (attach order, host BDFs ascending) must be non-decreasing, which keeps the
    plan strictly ascending: guest position is the guest slot.
    """

    layout = _require_platform_layout(gpu_numa_nodes)
    rank: dict[int, int] = {}
    slots: list[str] = []
    for node in layout:
        rank[node] = rank.get(node, 0) + 1
        slots.append(f"0000:{platform_pxb_bus_number(node) + rank[node]:02x}:00.0")
    return tuple(slots)


def platform_guest_numa_layout(guest_pci_slot_map: Any) -> tuple[int, ...]:
    """Decode the per-GPU host-node layout a platform slot map pins.

    Raises ``ValueError`` unless the map is ``platform_guest_pci_slot_map`` of an admissible layout.
    """

    if not isinstance(guest_pci_slot_map, (list, tuple)) or not guest_pci_slot_map:
        raise ValueError("GPU platform guest slot map must be a non-empty list")
    layout: list[int] = []
    for slot in guest_pci_slot_map:
        match = (
            _PLATFORM_LAYOUT_SLOT_RE.fullmatch(slot) if isinstance(slot, str) else None
        )
        if match is None:
            raise ValueError(
                f"GPU platform guest slot {slot!r} is not an expander slot"
            )
        bus = int(match.group(1), 16)
        node, rank = divmod(bus - PLATFORM_PXB_BUS_START, PLATFORM_PXB_BUS_STRIDE)
        if (
            bus < PLATFORM_PXB_BUS_START
            or node not in PLATFORM_HOST_NUMA_NODES
            or rank == 0
        ):
            raise ValueError(
                f"GPU platform guest slot {slot} is outside the expander plan"
            )
        layout.append(node)
    if tuple(guest_pci_slot_map) != platform_guest_pci_slot_map(layout):
        raise ValueError(
            "GPU platform guest slot map is not the deterministic NUMA/PXB plan "
            "of its node layout"
        )
    return tuple(layout)


# A per-workload SEV-SNP GPU guest is flat (QEMU 10.2.1 wedges an SNP guest across two guest-memfd
# backends): root ports on pcie.0 slot 0x8, so GPU f sits at guest 0000:0<f+1>:00.0. Flat shape
# ids end in -<n>gpu-flat and layout ids in -n<digits>, so no shape is both.
PLATFORM_FLAT_MAX_GPUS = 8
PLATFORM_FLAT_ROOT_SLOT = 0x8
# Only sev-snp profile ids carry this marker, so the two documents' ids are disjoint.
PLATFORM_SNP_PROFILE_MARKER = "-snp-"


def platform_flat_guest_pci_slot_map(gpu_count: Any) -> tuple[str, ...]:
    """The flat SEV-SNP guest slot plan of ``gpu_count`` GPUs: ``0000:01:00.0`` upward."""

    if (
        not isinstance(gpu_count, int)
        or isinstance(gpu_count, bool)
        or not 1 <= gpu_count <= PLATFORM_FLAT_MAX_GPUS
    ):
        raise ValueError(
            "GPU platform flat plan needs an integer GPU count in "
            f"1..{PLATFORM_FLAT_MAX_GPUS}"
        )
    return tuple(f"0000:{index:02x}:00.0" for index in range(1, gpu_count + 1))


def platform_flat_shape_id(profile_id: str, gpu_count: int) -> str:
    """The exact flat shape id of one (profile, GPU count): one flat shape per count."""

    return f"{profile_id}-{gpu_count}gpu-flat"


def platform_shape_plan_form(
    profile_id: str,
    gpu_count: int,
    shape_id: Any,
    guest_pci_slot_map: Any,
) -> tuple[int, ...] | None:
    """The plan-form rule: ``None`` for a flat-form shape, else its layout.

    A flat id must carry exactly the flat slot map; any other shape decodes through
    ``platform_guest_numa_layout``.
    """

    if shape_id == platform_flat_shape_id(profile_id, gpu_count):
        if not isinstance(guest_pci_slot_map, (list, tuple)) or tuple(
            guest_pci_slot_map
        ) != platform_flat_guest_pci_slot_map(gpu_count):
            raise ValueError(
                "GPU platform flat shape slot map is not the flat guest plan"
            )
        return None
    return platform_guest_numa_layout(guest_pci_slot_map)


def platform_numa_layout_suffix(gpu_numa_nodes: Any) -> str:
    """The shape-id suffix that spells one layout, e.g. ``n0011``."""

    return "n" + "".join(str(node) for node in _require_platform_layout(gpu_numa_nodes))


def platform_shape_id(profile_id: str, gpu_numa_nodes: Any) -> str:
    """The exact shape id of one (profile, GPU count, node layout)."""

    layout = _require_platform_layout(gpu_numa_nodes)
    return f"{profile_id}-{len(layout)}gpu-{platform_numa_layout_suffix(layout)}"


def platform_numa_layouts(
    gpu_count: int,
    gpus_per_node: tuple[int, ...] | list[int],
) -> tuple[tuple[int, ...], ...]:
    """Every admissible non-decreasing layout of ``gpu_count`` GPUs, ordered by shape id.

    ``gpus_per_node[N]`` is how many GPUs host node N carries.
    """

    if len(gpus_per_node) != len(PLATFORM_HOST_NUMA_NODES) or any(
        isinstance(count, bool) or not isinstance(count, int) or count < 0
        for count in gpus_per_node
    ):
        raise ValueError("GPU platform host layout needs one GPU count per host node")
    if type(gpu_count) is not int or gpu_count < 1:
        raise ValueError("GPU platform layouts need a positive GPU count")
    layouts = []
    for node0 in range(gpu_count + 1):
        node1 = gpu_count - node0
        if node0 <= gpus_per_node[0] and node1 <= gpus_per_node[1]:
            layouts.append((0,) * node0 + (1,) * node1)
    return tuple(
        sorted(layouts, key=lambda layout: platform_numa_layout_suffix(layout))
    )


@dataclass(frozen=True)
class GpuPlatformShape:
    shape_id: str
    gpu_count: int
    vcpus: int
    memory_mib: int
    scratch_gb: int
    mmio64_mib: int
    guest_pci_slot_map: tuple[str, ...]
    gpu_numa_nodes: tuple[int, ...]
    fw_cfg: tuple[str, ...]
    measurement_name: str
    document: dict[str, Any]
    # The signed NVSwitch guest slots (protected-pcie shapes only).
    guest_nvswitch_slot_map: tuple[str, ...] = ()
    # A flat-form (SEV-SNP) shape: no host-node layout and no fw_cfg.
    flat_form: bool = False


@dataclass(frozen=True)
class GpuPlatformProfile:
    profile_id: str
    model: str
    gpu_identifier: str
    status: str
    pcie_only: bool
    fabric_manager_required: bool
    candidate_gpu_counts: tuple[int, ...]
    shapes: tuple[GpuPlatformShape, ...]
    management_modes: tuple[str, ...]
    document: dict[str, Any]
    # As signed (None when absent); see effective_multi_gpu_mode.
    multi_gpu_mode: str | None = None
    nvswitch_count: int | None = None
    tee_type: str = "tdx"
    # The signed fabric tenancy (None = exclusive).
    fabric_tenancy: str | None = None

    def shape_for(self, shape_id: str) -> GpuPlatformShape:
        """The exact admitted shape; inactive/unknown shapes reject, never round."""

        if self.status != "active":
            raise ValueError(
                f"GPU platform profile {self.profile_id} is inactive: no "
                "measured shape exists, so launch claims referencing it "
                "are rejected"
            )
        for shape in self.shapes:
            if shape.shape_id == shape_id:
                return shape
        raise ValueError(
            f"GPU platform profile {self.profile_id} publishes no shape "
            f"{shape_id}; requests are never rounded to another shape"
        )

    def shape_for_layout(self, gpu_numa_nodes: Any) -> GpuPlatformShape:
        """The exact admitted shape of one per-GPU host-node layout; an unpublished split rejects.

        SEV-SNP shapes are flat and resolve by ``shape_for_count``.
        """

        if self.tee_type == "sev-snp":
            raise ValueError(
                f"GPU platform profile {self.profile_id} is SEV-SNP: its flat shapes "
                "resolve by GPU count, never by a NUMA layout"
            )
        layout = _require_platform_layout(gpu_numa_nodes)
        return self.shape_for(platform_shape_id(self.profile_id, layout))

    def shape_for_count(self, gpu_count: int) -> GpuPlatformShape:
        """The exact admitted flat shape of ``gpu_count`` GPUs (SEV-SNP only)."""

        if self.tee_type != "sev-snp":
            raise ValueError(
                f"GPU platform profile {self.profile_id} is TDX: its shapes resolve by "
                "NUMA layout, never by GPU count alone"
            )
        if (
            not isinstance(gpu_count, int)
            or isinstance(gpu_count, bool)
            or not 1 <= gpu_count <= PLATFORM_FLAT_MAX_GPUS
        ):
            raise ValueError(
                "GPU platform flat shapes need an integer GPU count in "
                f"1..{PLATFORM_FLAT_MAX_GPUS}"
            )
        return self.shape_for(platform_flat_shape_id(self.profile_id, gpu_count))


@dataclass(frozen=True)
class GpuPlatformProfileContract:
    canonical_bytes: bytes
    digest_sha256: str
    profiles: tuple[GpuPlatformProfile, ...]
    unsupported_profiles: tuple[dict[str, str], ...]
    document: dict[str, Any]
    # "sev-snp" for the SEV-SNP document, else "tdx" (key absent).
    tee_type: str = "tdx"

    def by_id(self, profile_id: str) -> GpuPlatformProfile:
        """The one schedulable profile; unsupported/inactive/unknown reject."""

        for entry in self.unsupported_profiles:
            if entry["profile_id"] == profile_id:
                raise ValueError(
                    f"GPU platform profile {profile_id} is unsupported: "
                    f"{entry['reason']}"
                )
        for profile in self.profiles:
            if profile.profile_id == profile_id:
                if profile.status != "active":
                    raise ValueError(
                        f"GPU platform profile {profile_id} is inactive and "
                        "admits no measured shapes"
                    )
                return profile
        raise ValueError(f"unknown GPU platform profile: {profile_id}")


def _validate_platform_shape(
    value: Any,
    *,
    path: str,
    profile_id: str,
    tee_type: str = "tdx",
) -> GpuPlatformShape:
    native = _NATIVE_ALLOCATION_KEYS.intersection(value) if isinstance(value, dict) else set()
    if native and native != _NATIVE_ALLOCATION_KEYS:
        raise ValueError(f"{path} native application allocation is incomplete")
    optional = (
        _PLATFORM_SHAPE_OPTIONAL_KEYS.intersection(value)
        if isinstance(value, dict)
        else set()
    )
    shape = _require_exact_keys(value, _PLATFORM_SHAPE_KEYS | native | optional, path)
    shape_id = shape["shape_id"]
    if not isinstance(shape_id, str) or not _PROFILE_ID_RE.fullmatch(shape_id):
        raise ValueError(f"{path}.shape_id is invalid")
    gpu_count = _positive_int(shape["gpu_count"], f"{path}.gpu_count")
    if gpu_count > 64:
        raise ValueError(f"{path}.gpu_count exceeds the platform bound")
    # A flat-form shape has no guest NUMA nodes, host-node layout or fw_cfg.
    flat_form = shape_id == platform_flat_shape_id(profile_id, gpu_count)
    vcpus = _positive_int(shape["vcpus"], f"{path}.vcpus")
    if vcpus > 4096:
        raise ValueError(f"{path}.vcpus exceeds QEMU vCPU integer limits")
    if not flat_form and vcpus % len(PLATFORM_HOST_NUMA_NODES) != 0:
        raise ValueError(
            f"{path}.vcpus does not split evenly across the "
            f"{len(PLATFORM_HOST_NUMA_NODES)} guest NUMA nodes"
        )
    memory_mib = _positive_int(shape["memory_mib"], f"{path}.memory_mib")
    scratch_gb = _positive_int(shape["scratch_gb"], f"{path}.scratch_gb")
    if native:
        app_cpu = _positive_int(shape["application_cpu_millis"], f"{path}.application_cpu_millis")
        app_memory = _positive_int(shape["application_memory_bytes"], f"{path}.application_memory_bytes")
        cache = _positive_int(shape["cache_bytes"], f"{path}.cache_bytes")
        if app_cpu + 1000 > vcpus * 1000 or app_memory + 4 * 1024**3 > memory_mib * 1024**2:
            raise ValueError(f"{path} guest shape cannot preserve application allocation and control reserve")
        if cache >= scratch_gb * 1024**3:
            raise ValueError(f"{path} cache allocation cannot consume all guest scratch")
    mmio64_mib = _positive_int(shape["mmio64_mib"], f"{path}.mmio64_mib")
    if mmio64_mib % gpu_count != 0:
        raise ValueError(
            f"{path}.mmio64_mib is not an exact per-GPU BAR aperture multiple"
        )
    slot_map = shape["guest_pci_slot_map"]
    layout: tuple[int, ...] | None
    try:
        layout = platform_shape_plan_form(profile_id, gpu_count, shape_id, slot_map)
    except ValueError as exc:
        if flat_form:
            raise ValueError(
                f"{path}.guest_pci_slot_map is not the flat guest plan: {exc}"
            ) from exc
        raise ValueError(
            f"{path}.guest_pci_slot_map is not the deterministic NUMA/PXB plan: {exc}"
        ) from exc
    if layout is None:
        layout = ()
    else:
        if len(layout) != gpu_count:
            raise ValueError(f"{path}.guest_pci_slot_map does not cover every GPU")
        if shape_id != platform_shape_id(profile_id, layout):
            raise ValueError(
                f"{path}.shape_id does not spell its GPU count and node layout "
                f"(expected {platform_shape_id(profile_id, layout)})"
            )
    measurement_name = shape["measurement_name"]
    if (
        not isinstance(measurement_name, str)
        or not _PLATFORM_MEASUREMENT_NAME_RE.fullmatch(measurement_name)
        or not measurement_name.startswith(
            _PLATFORM_MEASUREMENT_PREFIX_BY_TEE[tee_type]
        )
        or not measurement_name.endswith(f"-{shape_id}")
    ):
        raise ValueError(f"{path}.measurement_name is not the platform identity")
    switch_slots: tuple[str, ...] = ()
    if "guest_nvswitch_slot_map" in shape:
        raw_switch_slots = shape["guest_nvswitch_slot_map"]
        if not isinstance(raw_switch_slots, list) or not raw_switch_slots:
            raise ValueError(f"{path}.guest_nvswitch_slot_map must be a non-empty list")
        try:
            plan = platform_guest_nvswitch_slot_map(len(raw_switch_slots))
        except ValueError as exc:
            raise ValueError(f"{path}.guest_nvswitch_slot_map: {exc}") from exc
        if tuple(raw_switch_slots) != plan:
            raise ValueError(
                f"{path}.guest_nvswitch_slot_map is not the fixed NVSwitch slot plan"
            )
        switch_slots = plan
    per_gpu_bar_mib = mmio64_mib // gpu_count
    # No fw_cfg for a flat-form shape: the SEV-SNP GPU firmware sizes the 64-bit window itself.
    fw_cfg = (
        ()
        if flat_form
        else tuple(
            f"name=opt/ovmf/X-PciMmio64Mb{index},string={per_gpu_bar_mib}"
            for index in range(1, gpu_count + 1)
        )
    )
    return GpuPlatformShape(
        shape_id=shape_id,
        gpu_count=gpu_count,
        vcpus=vcpus,
        memory_mib=memory_mib,
        scratch_gb=scratch_gb,
        mmio64_mib=mmio64_mib,
        guest_pci_slot_map=tuple(slot_map),
        gpu_numa_nodes=layout,
        fw_cfg=fw_cfg,
        measurement_name=measurement_name,
        document=shape,
        guest_nvswitch_slot_map=switch_slots,
        flat_form=flat_form,
    )


def _validate_platform_profile_entry(
    value: Any,
    *,
    index: int,
    tee_type: str = "tdx",
) -> GpuPlatformProfile:
    path = f"profiles[{index}]"
    optional = (
        _PLATFORM_PROFILE_OPTIONAL_KEYS.intersection(value)
        if isinstance(value, dict)
        else set()
    )
    profile = _require_exact_keys(value, _PLATFORM_PROFILE_KEYS | optional, path)
    profile_id = profile["profile_id"]
    if not isinstance(profile_id, str) or not _PROFILE_ID_RE.fullmatch(profile_id):
        raise ValueError(f"{path}.profile_id is invalid")
    model = _string(profile["model"], f"{path}.model")
    gpu_identifier = profile["gpu_identifier"]
    if not isinstance(gpu_identifier, str) or not _PLATFORM_IDENTIFIER_RE.fullmatch(
        gpu_identifier
    ):
        raise ValueError(f"{path}.gpu_identifier is invalid")
    status = profile["status"]
    if status not in {"active", "inactive"}:
        raise ValueError(f"{path}.status must be active or inactive")
    pcie_only = profile["pcie_only"]
    fabric_manager_required = profile["fabric_manager_required"]
    if not isinstance(pcie_only, bool) or not isinstance(fabric_manager_required, bool):
        raise ValueError(f"{path} fabric policy flags must be booleans")
    if pcie_only and fabric_manager_required:
        raise ValueError(f"{path} is PCIe-only and cannot require a fabric manager")
    counts = profile["candidate_gpu_counts"]
    if (
        not isinstance(counts, list)
        or not counts
        or any(
            not isinstance(item, int) or isinstance(item, bool) or not 1 <= item <= 64
            for item in counts
        )
        or counts != sorted(set(counts))
    ):
        raise ValueError(f"{path}.candidate_gpu_counts are invalid")
    raw_shapes = profile["shapes"]
    if not isinstance(raw_shapes, list) or len(raw_shapes) > 64:
        raise ValueError(f"{path}.shapes must be a bounded list")
    shapes = tuple(
        _validate_platform_shape(
            item,
            path=f"{path}.shapes[{shape_index}]",
            profile_id=profile_id,
            tee_type=tee_type,
        )
        for shape_index, item in enumerate(raw_shapes)
    )
    if status == "inactive" and shapes:
        raise ValueError(f"{path} is inactive and admits no shapes")
    if status == "active" and not shapes:
        raise ValueError(f"{path} is active and requires at least one shape")
    # The shape id spells (GPU count, node layout), so unique ids mean unique layouts.
    shape_ids = [shape.shape_id for shape in shapes]
    shape_counts = [shape.gpu_count for shape in shapes]
    if shape_ids != sorted(set(shape_ids)):
        raise ValueError(f"{path}.shapes must be sorted unique by shape id")
    if any(count not in counts for count in shape_counts):
        raise ValueError(f"{path}.shapes must stay inside the candidate GPU counts")
    fabric_tenancy = _validate_platform_tenancy(profile, shapes, counts, path=path)
    multi_gpu_mode, nvswitch_count = _validate_platform_fabric(
        profile, shapes, counts, path=path
    )
    return GpuPlatformProfile(
        profile_id=profile_id,
        model=model,
        gpu_identifier=gpu_identifier,
        status=status,
        pcie_only=pcie_only,
        fabric_manager_required=fabric_manager_required,
        candidate_gpu_counts=tuple(counts),
        shapes=shapes,
        management_modes=PLATFORM_MANAGEMENT_MODES,
        document=profile,
        multi_gpu_mode=multi_gpu_mode,
        nvswitch_count=nvswitch_count,
        tee_type=tee_type,
        fabric_tenancy=fabric_tenancy,
    )


def _validate_platform_tenancy(
    profile: dict[str, Any],
    shapes: tuple[GpuPlatformShape, ...],
    counts: list[int],
    *,
    path: str,
) -> str | None:
    """The fabric-tenancy rules T1-T4 of one profile (the Chutes validator applies the same).

    T1: ``spt`` is not PCIe-only, carries no ``nvswitch_count``, requires no host Fabric
    Manager, admits exactly one GPU per guest and every shape is one GPU without a switch
    slot map.
    T2: ``partitioned`` is not PCIe-only, carries no ``nvswitch_count``, requires the host
    Fabric Manager and admits counts within :data:`NVLE_PARTITION_GPU_COUNTS`.
    T3: a ``protected-pcie`` profile never carries a tenancy.
    T4: an explicit ``exclusive`` (or any value but ``spt``/``partitioned``) is refused.
    """

    if "fabric_tenancy" not in profile:
        return None
    tenancy = profile["fabric_tenancy"]
    if tenancy == "exclusive":
        raise ValueError(
            f"{path}.fabric_tenancy exclusive is non-canonical: an exclusive profile "
            "omits the key (rule T4)"
        )
    if tenancy not in FABRIC_TENANCIES:
        raise ValueError(f"{path}.fabric_tenancy must be spt or partitioned")
    if "multi_gpu_mode" in profile:
        raise ValueError(
            f"{path} is protected-pcie and never carries a fabric tenancy (rule T3)"
        )
    if tenancy == "spt":
        if (
            profile["pcie_only"]
            or profile["fabric_manager_required"]
            or "nvswitch_count" in profile
        ):
            raise ValueError(
                f"{path} is spt: not PCIe-only, no host fabric manager and no "
                "nvswitch_count (rule T1)"
            )
        if counts != [1]:
            raise ValueError(
                f"{path} is spt and admits exactly one GPU per TD (rule T1)"
            )
        if any(
            shape.gpu_count != 1 or shape.guest_nvswitch_slot_map for shape in shapes
        ):
            raise ValueError(
                f"{path} is spt: every shape is one GPU without an NVSwitch slot map "
                "(rule T1)"
            )
        return tenancy
    if (
        profile["pcie_only"]
        or not profile["fabric_manager_required"]
        or "nvswitch_count" in profile
    ):
        raise ValueError(
            f"{path} is partitioned: not PCIe-only, the host fabric manager required "
            "and no nvswitch_count (rule T2)"
        )
    if not set(counts) <= NVLE_PARTITION_GPU_COUNTS:
        raise ValueError(
            f"{path} is partitioned and admits only partition sizes "
            f"{sorted(NVLE_PARTITION_GPU_COUNTS)} (rule T2)"
        )
    return tenancy


def _validate_platform_fabric(
    profile: dict[str, Any],
    shapes: tuple[GpuPlatformShape, ...],
    counts: list[int],
    *,
    path: str,
) -> tuple[str | None, int | None]:
    """The protected-pcie and the nvle rules of one profile."""

    explicit = profile.get("multi_gpu_mode")
    if "multi_gpu_mode" in profile and explicit != "protected-pcie":
        raise ValueError(
            f"{path}.multi_gpu_mode must be protected-pcie; none and nvle are implied"
        )
    nvswitch_count = profile.get("nvswitch_count")
    if "nvswitch_count" in profile and (
        not isinstance(nvswitch_count, int)
        or isinstance(nvswitch_count, bool)
        or not 1 <= nvswitch_count <= 64
    ):
        raise ValueError(f"{path}.nvswitch_count must be an integer in 1..64")
    mode = effective_multi_gpu_mode(profile)
    switch_maps = [shape.guest_nvswitch_slot_map for shape in shapes]
    if mode != "protected-pcie" and ("nvswitch_count" in profile or any(switch_maps)):
        raise ValueError(
            f"{path} NVSwitch fields exist only on a protected-pcie profile"
        )
    if mode == "protected-pcie":
        if profile["pcie_only"] or profile["fabric_manager_required"]:
            raise ValueError(
                f"{path} is protected-pcie: not PCIe-only and no host fabric manager"
            )
        if nvswitch_count is None:
            raise ValueError(f"{path} is protected-pcie and requires nvswitch_count")
        try:
            plan = platform_guest_nvswitch_slot_map(nvswitch_count)
        except ValueError as exc:
            raise ValueError(f"{path}.nvswitch_count: {exc}") from exc
        if len(counts) != 1:
            raise ValueError(
                f"{path} is protected-pcie and admits exactly one (whole-fabric) GPU count"
            )
        if any(
            shape.gpu_count != counts[0] or shape.guest_nvswitch_slot_map != plan
            for shape in shapes
        ):
            raise ValueError(
                f"{path} protected-pcie shapes attach the whole fabric at the NVSwitch "
                "slot plan"
            )
    elif mode == "nvle":
        if not profile["fabric_manager_required"]:
            raise ValueError(f"{path} is nvle and requires the host fabric manager")
        # Without a tenancy an nvle profile admits only the whole baseboard (a
        # partitioned tenancy's counts are rule T2's).
        if "fabric_tenancy" not in profile and counts != [NVLE_BASEBOARD_GPU_COUNT]:
            raise ValueError(
                f"{path} is nvle and admits exactly the "
                f"{NVLE_BASEBOARD_GPU_COUNT}-GPU baseboard"
            )
    return explicit, nvswitch_count


def _validate_platform_tee_document(
    tee_type: str,
    profiles: tuple[GpuPlatformProfile, ...],
) -> None:
    """Bind every shape's plan form to the document's TEE and apply the SEV-SNP rules.

    A ``sev-snp`` profile is PCIe-only without fabric keys or Fabric Manager, has flat shapes with
    distinct vCPU counts and a ``-snp-`` id; a TDX document admits only layout-form shapes.
    """

    snp = tee_type == "sev-snp"
    for index, profile in enumerate(profiles):
        path = f"profiles[{index}]"
        if (PLATFORM_SNP_PROFILE_MARKER in profile.profile_id) != snp:
            raise ValueError(
                f"{path}.profile_id: a sev-snp document's profile ids carry the -snp- "
                "marker and a TDX document's never do (the two documents' profile ids "
                "are disjoint)"
            )
        if any(shape.flat_form != snp for shape in profile.shapes):
            raise ValueError(
                f"{path}: a sev-snp document admits only flat-form shapes and a TDX "
                "document only NUMA/PXB layout-form shapes"
            )
        if not snp:
            continue
        if (
            not profile.pcie_only
            or profile.fabric_manager_required
            or profile.multi_gpu_mode is not None
            or profile.nvswitch_count is not None
        ):
            raise ValueError(
                f"{path}: a sev-snp profile is PCIe-only (effective mode none) with no "
                "fabric keys and no host fabric manager"
            )
        vcpus = [shape.vcpus for shape in profile.shapes]
        if len(vcpus) != len(set(vcpus)):
            raise ValueError(
                f"{path}: a sev-snp profile's shapes need pairwise distinct vCPU counts"
            )


def platform_profile_contract_path(tee_type: str) -> Path:
    """The path rule: the committed platform document of one TEE."""

    try:
        return PLATFORM_PROFILE_PATHS_BY_TEE[tee_type]
    except KeyError:
        raise ValueError(
            f"no GPU platform profile contract exists for TEE {tee_type!r}"
        ) from None


def load_gpu_platform_profile_contract_for_tee(
    tee_type: str,
) -> GpuPlatformProfileContract:
    """The committed platform document of ``tee_type``; its own TEE must match."""

    contract = load_gpu_platform_profile_contract(
        platform_profile_contract_path(tee_type)
    )
    if contract.tee_type != tee_type:
        raise ValueError(
            f"GPU platform profile contract is a {contract.tee_type} document, not "
            f"the {tee_type} document"
        )
    return contract


# Both committed documents under either call form.
@lru_cache(maxsize=4)
def load_gpu_platform_profile_contract(
    path: Path = PLATFORM_PROFILE_PATH,
) -> GpuPlatformProfileContract:
    """Load and validate a platform profile document (TDX by default, or the SEV-SNP one).

    The bytes must be the canonical compact encoding (``canonical_profile_bytes``).
    """

    raw = path.read_bytes()
    try:
        document = json.loads(
            raw.decode("ascii"),
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=lambda value: (_ for _ in ()).throw(
                ValueError(f"invalid JSON constant: {value}")
            ),
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid GPU platform profile-contract JSON: {path}") from exc
    optional = (
        _PLATFORM_TOP_LEVEL_OPTIONAL_KEYS.intersection(document)
        if isinstance(document, dict)
        else set()
    )
    root = _require_exact_keys(
        document, _PLATFORM_TOP_LEVEL_KEYS | optional, "GPU platform contract"
    )
    if "tee_type" in root and root["tee_type"] != "sev-snp":
        raise ValueError(
            "GPU platform contract tee_type must be sev-snp; a TDX document omits it"
        )
    tee_type = root.get("tee_type", "tdx")
    if (
        root["schema"] != PLATFORM_PROFILE_SCHEMA
        or not isinstance(root["version"], int)
        or isinstance(root["version"], bool)
        or root["version"] != PLATFORM_PROFILE_SCHEMA_VERSION
    ):
        raise ValueError("unsupported GPU platform profile contract")
    canonical = canonical_profile_bytes(root)
    if canonical != raw:
        raise ValueError(
            "GPU platform profile contract is not in canonical compact bytes"
        )
    raw_profiles = root["profiles"]
    if not isinstance(raw_profiles, list) or not raw_profiles:
        raise ValueError("GPU platform profiles must be a non-empty list")
    profiles = tuple(
        _validate_platform_profile_entry(item, index=index, tee_type=tee_type)
        for index, item in enumerate(raw_profiles)
    )
    _validate_platform_tee_document(tee_type, profiles)
    raw_unsupported = root["unsupported_profiles"]
    if not isinstance(raw_unsupported, list):
        raise ValueError("unsupported GPU platform profiles must be a list")
    unsupported: list[dict[str, str]] = []
    for index, item in enumerate(raw_unsupported):
        entry = _require_exact_keys(
            item,
            {"profile_id", "reason"},
            f"unsupported_profiles[{index}]",
        )
        if not isinstance(entry["profile_id"], str) or not _PROFILE_ID_RE.fullmatch(
            entry["profile_id"]
        ):
            raise ValueError(f"unsupported_profiles[{index}].profile_id is invalid")
        _string(entry["reason"], f"unsupported_profiles[{index}].reason")
        unsupported.append(
            {"profile_id": entry["profile_id"], "reason": entry["reason"]}
        )
    profile_ids = [profile.profile_id for profile in profiles]
    unsupported_ids = [entry["profile_id"] for entry in unsupported]
    if profile_ids != sorted(set(profile_ids)) or unsupported_ids != sorted(
        set(unsupported_ids)
    ):
        raise ValueError("GPU platform profiles must be sorted and unique")
    if set(profile_ids) & set(unsupported_ids):
        raise ValueError(
            "a GPU platform profile cannot be both admitted and unsupported"
        )
    return GpuPlatformProfileContract(
        canonical_bytes=canonical,
        digest_sha256=hashlib.sha256(canonical).hexdigest(),
        profiles=profiles,
        unsupported_profiles=tuple(unsupported),
        document=root,
        tee_type=tee_type,
    )
