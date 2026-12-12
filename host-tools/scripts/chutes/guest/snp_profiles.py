"""The SEV-SNP launch contract (``chutes.snp-launch-profiles.v1``) of managed CPU guests.

``snp-launch-profiles.26.04.json`` pins the firmware, QEMU, machine type, CPU, board record digest,
the profile matrix and each role's device list. The live CPU is host-independent
(``EPYC-v4,phys-bits=48``): the address width moves OVMF's 64-bit aperture, and the SEV-SNP CPUID
table that carries it is unmeasured. The devices move the platform tables the checking firmware
compares, so a launch must equal its role's list. Standard library only: the host agent imports
this module and ``chutes.guest.machine`` alone.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROFILE_PATH = Path(__file__).with_name("snp-launch-profiles.26.04.json")
SCHEMA = "chutes.snp-launch-profiles.v1"
ROLES: tuple[str, ...] = ("chute", "storage")
# Each role's volumes in their only admitted order (--image, --config-volume, --storage-volume,
# --cache-volume).
ROLE_VOLUMES: dict[str, tuple[str, ...]] = {
    "chute": ("root", "config", "scratch"),
    "storage": ("root", "config", "scratch", "cache"),
}
VOLUME_FORMATS = frozenset({"qcow2", "raw"})
# The CPU variant of the checking firmware (amd-sev-checked).
FIRMWARE_FILENAME = "OVMF.amdsev.fd"
_TOP_LEVEL_KEYS = frozenset(
    {
        "schema",
        "version",
        "firmware",
        "qemu",
        "board_model_sha256",
        "profiles",
        "roles",
    }
)
_QEMU_KEYS = frozenset(
    {
        "package",
        "package_version",
        "binary_sha256",
        "machine_type",
        "cpu",
        "predictor_cpu",
    }
)
_PROFILE_KEYS = frozenset({"id", "vcpus", "memory_mib"})
_PROFILE_ID_RE = re.compile(r"^[1-9][0-9]*vcpu-[1-9][0-9]*g$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_MACHINE_TYPE_RE = re.compile(r"^pc-q35-[0-9]+\.[0-9]+$")
_CPU_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.=,-]*$")
_MEMORY_RE = re.compile(r"^([1-9][0-9]*)([GM])$")


class SnpLaunchContractError(ValueError):
    """The SEV-SNP launch contract does not load, breaks its grammar, or refuses a launch."""


@dataclass(frozen=True, order=True)
class SnpLaunchProfile:
    """One approved SEV-SNP resource shape (a member of the TDX matrix)."""

    vcpus: int
    memory_mib: int
    profile_id: str

    @property
    def memory_arg(self) -> str:
        return f"{self.memory_mib}M"


@dataclass(frozen=True)
class SnpRoleDevices:
    """One role's live device list: the network and the ordered (volume, format) pairs."""

    network_type: str
    net_queues: int
    volumes: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class SnpLaunchContract:
    """The validated SEV-SNP launch contract (``sha256``: the file's bytes)."""

    document: dict[str, Any]
    sha256: str
    qemu_package: str
    qemu_package_version: str
    qemu_binary_sha256: str
    machine_type: str
    cpu: str
    predictor_cpu: str
    board_model_sha256: str
    firmware: dict[str, dict[str, str]]
    profiles: tuple[SnpLaunchProfile, ...]
    roles: dict[str, SnpRoleDevices]

    def by_id(self, profile_id: str) -> SnpLaunchProfile:
        for profile in self.profiles:
            if profile.profile_id == profile_id:
                return profile
        raise SnpLaunchContractError(f"unknown SEV-SNP launch profile: {profile_id}")

    def exact(self, *, vcpus: int, memory_mib: int) -> SnpLaunchProfile:
        for profile in self.profiles:
            if profile.vcpus == vcpus and profile.memory_mib == memory_mib:
                return profile
        raise SnpLaunchContractError(
            f"unapproved SEV-SNP launch shape: {vcpus} vCPU/{memory_mib} MiB "
            "(not a profile of the SEV-SNP launch contract)"
        )

    def select(
        self, *, requested_vcpus: int, requested_memory_mib: int
    ) -> SnpLaunchProfile:
        """The least over-provisioned profile: the smallest of the chosen vCPU class."""

        _positive_int(requested_vcpus, "requested_vcpus")
        _positive_int(requested_memory_mib, "requested_memory_mib")
        candidates = [
            profile
            for profile in self.profiles
            if profile.vcpus >= requested_vcpus
            and profile.memory_mib >= requested_memory_mib
        ]
        if not candidates:
            raise SnpLaunchContractError(
                "no approved SEV-SNP launch profile satisfies "
                f"{requested_vcpus} vCPU/{requested_memory_mib} MiB"
            )
        return min(
            candidates,
            key=lambda profile: (
                profile.vcpus - requested_vcpus,
                profile.memory_mib - requested_memory_mib,
                profile.vcpus,
                profile.memory_mib,
            ),
        )

    def role(self, role: str) -> SnpRoleDevices:
        if role not in self.roles:
            raise SnpLaunchContractError(
                f"SEV-SNP launch role {role!r} is outside the SEV-SNP launch contract "
                f"(roles {list(ROLES)})"
            )
        return self.roles[role]

    def firmware_filename(self, role: str) -> str:
        self.role(role)
        return self.firmware[role]["filename"]

    def require_devices(
        self,
        role: str,
        *,
        network_type: str,
        net_queues: int | None,
        volumes: Mapping[str, str],
    ) -> SnpRoleDevices:
        """Refuse a device section off the role's list (``volumes``: name -> format).

        ``net_queues`` ``None`` skips the queue check (the host agent has no queue setting).
        """

        expected = self.role(role)
        if network_type != expected.network_type:
            raise SnpLaunchContractError(
                f"a managed SEV-SNP {role} launch requires {expected.network_type} "
                f"networking (the SEV-SNP launch contract), got {network_type!r}"
            )
        if net_queues is not None and net_queues != expected.net_queues:
            raise SnpLaunchContractError(
                f"a managed SEV-SNP {role} launch requires {expected.net_queues} network "
                f"queues (the SEV-SNP launch contract), got {net_queues!r}"
            )
        wanted = dict(expected.volumes)
        actual = dict(volumes)
        missing = [name for name in wanted if name not in actual]
        extra = sorted(name for name in actual if name not in wanted)
        if missing or extra:
            raise SnpLaunchContractError(
                f"a managed SEV-SNP {role} launch attaches exactly the volumes "
                f"{list(wanted)} (the SEV-SNP launch contract); missing {missing}, "
                f"extra {extra}"
            )
        for name, volume_format_ in wanted.items():
            if actual[name] != volume_format_:
                raise SnpLaunchContractError(
                    f"a managed SEV-SNP {role} launch attaches its {name} volume as "
                    f"{volume_format_} (the SEV-SNP launch contract), got {actual[name]!r}"
                )
        return expected


def volume_format(path: str | None) -> str:
    """The block format the argv builder infers for a volume (``chutes.guest.qemu``'s rule)."""

    if path and str(path).lower().endswith(".qcow2"):
        return "qcow2"
    return "raw"


def parse_memory_mib(value: str) -> int:
    match = _MEMORY_RE.fullmatch(str(value).strip().upper())
    if match is None:
        raise SnpLaunchContractError(
            "memory must be a positive integer with G or M suffix"
        )
    amount = int(match.group(1))
    return amount * (1024 if match.group(2) == "G" else 1)


def _positive_int(value: Any, field: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise SnpLaunchContractError(f"{field} must be a positive integer")
    return value


def _nonempty(value: Any) -> bool:
    return isinstance(value, str) and bool(value) and value == value.strip()


def _validate_firmware(value: Any) -> dict[str, dict[str, str]]:
    if not isinstance(value, dict) or set(value) != set(ROLES):
        raise SnpLaunchContractError(
            f"SEV-SNP firmware must name exactly the roles {list(ROLES)}"
        )
    for role in ROLES:
        entry = value[role]
        if not isinstance(entry, dict) or set(entry) != {"filename", "pin"}:
            raise SnpLaunchContractError(
                f"SEV-SNP firmware for {role} must carry exactly filename and pin"
            )
        if entry["filename"] != FIRMWARE_FILENAME:
            raise SnpLaunchContractError(
                f"SEV-SNP {role} firmware must be the CPU checking firmware "
                f"{FIRMWARE_FILENAME}"
            )
        if entry["pin"] != f"firmware/{FIRMWARE_FILENAME}.sha256":
            raise SnpLaunchContractError(
                f"SEV-SNP {role} firmware pin must be firmware/{FIRMWARE_FILENAME}.sha256"
            )
    return {role: dict(value[role]) for role in ROLES}


def _validate_qemu(value: Any) -> dict[str, str]:
    if not isinstance(value, dict) or set(value) != _QEMU_KEYS:
        raise SnpLaunchContractError(
            f"SEV-SNP qemu contract must contain exactly {sorted(_QEMU_KEYS)}"
        )
    if any(not _nonempty(item) for item in value.values()):
        raise SnpLaunchContractError(
            "SEV-SNP qemu contract values must be non-empty strings"
        )
    if value["package"] != "qemu-system-x86":
        raise SnpLaunchContractError("SEV-SNP qemu package must be qemu-system-x86")
    if not _SHA256_RE.fullmatch(value["binary_sha256"]):
        raise SnpLaunchContractError(
            "SEV-SNP qemu binary_sha256 must be 64 lowercase hex characters"
        )
    if not _MACHINE_TYPE_RE.fullmatch(value["machine_type"]):
        raise SnpLaunchContractError(
            "SEV-SNP qemu machine_type must pin a versioned pc-q35 machine"
        )
    for key in ("cpu", "predictor_cpu"):
        if not _CPU_RE.fullmatch(value[key]):
            raise SnpLaunchContractError(f"SEV-SNP qemu {key} is not a QEMU CPU model")
    return value


def _validate_profiles(value: Any) -> tuple[SnpLaunchProfile, ...]:
    if not isinstance(value, list) or not value:
        raise SnpLaunchContractError("SEV-SNP launch profiles must be a non-empty list")
    profiles: list[SnpLaunchProfile] = []
    seen_ids: set[str] = set()
    seen_shapes: set[tuple[int, int]] = set()
    for index, item in enumerate(value):
        if not isinstance(item, dict) or set(item) != _PROFILE_KEYS:
            raise SnpLaunchContractError(
                f"SEV-SNP launch profile {index} must contain exactly "
                f"{sorted(_PROFILE_KEYS)}"
            )
        vcpus = _positive_int(item["vcpus"], f"profiles[{index}].vcpus")
        memory_mib = _positive_int(item["memory_mib"], f"profiles[{index}].memory_mib")
        profile_id = item["id"]
        if not isinstance(profile_id, str) or not _PROFILE_ID_RE.fullmatch(profile_id):
            raise SnpLaunchContractError(f"profiles[{index}].id is invalid")
        if memory_mib % 1024 or profile_id != f"{vcpus}vcpu-{memory_mib // 1024}g":
            raise SnpLaunchContractError(
                f"profiles[{index}].id does not encode its exact shape"
            )
        if profile_id in seen_ids or (vcpus, memory_mib) in seen_shapes:
            raise SnpLaunchContractError(
                f"profiles[{index}] duplicates an approved launch shape"
            )
        seen_ids.add(profile_id)
        seen_shapes.add((vcpus, memory_mib))
        profiles.append(
            SnpLaunchProfile(vcpus=vcpus, memory_mib=memory_mib, profile_id=profile_id)
        )
    if profiles != sorted(profiles, key=lambda item: (item.vcpus, item.memory_mib)):
        raise SnpLaunchContractError(
            "SEV-SNP launch profiles must be ordered by vCPU then memory"
        )
    return tuple(profiles)


def _validate_roles(value: Any) -> dict[str, SnpRoleDevices]:
    if not isinstance(value, dict) or set(value) != set(ROLES):
        raise SnpLaunchContractError(f"SEV-SNP roles must be exactly {list(ROLES)}")
    roles: dict[str, SnpRoleDevices] = {}
    for role in ROLES:
        entry = value[role]
        if not isinstance(entry, dict) or set(entry) != {"network", "volumes"}:
            raise SnpLaunchContractError(
                f"SEV-SNP role {role} must carry exactly network and volumes"
            )
        network = entry["network"]
        if (
            not isinstance(network, dict)
            or set(network) != {"type", "queues"}
            or network["type"] != "tap"
        ):
            raise SnpLaunchContractError(
                f"SEV-SNP role {role} network must be exactly {{type: tap, queues}}"
            )
        queues = _positive_int(network["queues"], f"roles.{role}.network.queues")
        if queues > 256:
            raise SnpLaunchContractError(
                f"roles.{role}.network.queues must be in 1..256"
            )
        volumes = entry["volumes"]
        if not isinstance(volumes, list) or any(
            not isinstance(item, dict) or set(item) != {"name", "format"}
            for item in volumes
        ):
            raise SnpLaunchContractError(
                f"SEV-SNP role {role} volumes must be a list of {{name, format}}"
            )
        names = tuple(item["name"] for item in volumes)
        if names != ROLE_VOLUMES[role]:
            raise SnpLaunchContractError(
                f"SEV-SNP role {role} volumes must be exactly {list(ROLE_VOLUMES[role])}, "
                "in that order"
            )
        if any(item["format"] not in VOLUME_FORMATS for item in volumes):
            raise SnpLaunchContractError(
                f"SEV-SNP role {role} volume formats must be one of "
                f"{sorted(VOLUME_FORMATS)}"
            )
        roles[role] = SnpRoleDevices(
            network_type=network["type"],
            net_queues=queues,
            volumes=tuple((item["name"], item["format"]) for item in volumes),
        )
    return roles


def load(path: Path | str | None = None) -> SnpLaunchContract:
    """Read and validate the launch contract (``None``: :data:`PROFILE_PATH`, looked up now).

    ``board_model_sha256`` must equal the shipped board record's digest; a ``BoardModelError``
    propagates.
    """

    source = Path(PROFILE_PATH if path is None else path)
    try:
        payload = source.read_bytes()
        document = json.loads(payload)
    except (OSError, ValueError) as exc:
        raise SnpLaunchContractError(
            f"SEV-SNP launch contract {source} does not load: {exc}"
        ) from exc
    if not isinstance(document, dict) or set(document) != _TOP_LEVEL_KEYS:
        raise SnpLaunchContractError(
            f"SEV-SNP launch contract must contain exactly {sorted(_TOP_LEVEL_KEYS)}"
        )
    if (
        document["schema"] != SCHEMA
        or type(document["version"]) is not int
        or document["version"] != 1
    ):
        raise SnpLaunchContractError(
            f"SEV-SNP launch contract is not {SCHEMA} version 1"
        )
    firmware = _validate_firmware(document["firmware"])
    qemu = _validate_qemu(document["qemu"])
    board_model_sha256 = document["board_model_sha256"]
    if not isinstance(board_model_sha256, str) or not _SHA256_RE.fullmatch(
        board_model_sha256
    ):
        raise SnpLaunchContractError(
            "SEV-SNP board_model_sha256 must be 64 lowercase hex characters"
        )
    profiles = _validate_profiles(document["profiles"])
    roles = _validate_roles(document["roles"])
    from chutes.guest.machine import load_board_model

    board = load_board_model()
    if board_model_sha256 != board.sha256:
        raise SnpLaunchContractError(
            "the SEV-SNP launch contract's board_model_sha256 "
            f"{board_model_sha256} differs from the shipped board record's {board.sha256} "
            "(chutes.guest.machine): refusing every managed SEV-SNP launch"
        )
    return SnpLaunchContract(
        document=document,
        sha256=hashlib.sha256(payload).hexdigest(),
        qemu_package=qemu["package"],
        qemu_package_version=qemu["package_version"],
        qemu_binary_sha256=qemu["binary_sha256"],
        machine_type=qemu["machine_type"],
        cpu=qemu["cpu"],
        predictor_cpu=qemu["predictor_cpu"],
        board_model_sha256=board_model_sha256,
        firmware=firmware,
        profiles=profiles,
        roles=roles,
    )
