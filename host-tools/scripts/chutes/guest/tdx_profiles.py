"""Canonical bare-metal Intel TDX direct-boot launch profiles.

``tdx-launch-profiles.json`` is the measured CPU/storage contract (Ubuntu 26.04's QEMU) that the
host launcher and the offline predictor both read. Another host release (25.10) has a sibling
``tdx-launch-profiles.<release>.json`` that re-pins only the QEMU identity.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

PROFILE_PATH = Path(__file__).with_name("tdx-launch-profiles.json")
PROFILE_SCHEMA_VERSION = 2
# Upstream QEMU version of each supported host release; a contract's QEMU version names its release.
SUPPORTED_QEMU_BY_OS = {
    "25.10": "10.1.0",
    "26.04": "10.2.1",
}
HOST_RELEASE_CONTRACT_PATHS = {
    "25.10": PROFILE_PATH.with_name("tdx-launch-profiles.25.10.json"),
    "26.04": PROFILE_PATH,
}
_QEMU_PACKAGE_VERSION_RE = re.compile(r"^(?:[0-9]+:)?([0-9]+\.[0-9]+\.[0-9]+)\+")
# Equal to guest-image-provenance.py's VERSION_RE (pinned by tests/host/test_tdx_profiles.py).
IMAGE_VERSION_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]{0,127}")
# The only qemu fields a per-release sibling may change.
_RELEASE_SPECIFIC_QEMU_KEYS = {"package_version", "binary_sha256", "machine_type"}
_PROFILE_ID_RE = re.compile(r"^[1-9][0-9]*vcpu-[1-9][0-9]*g$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_MEMORY_RE = re.compile(r"^([1-9][0-9]*)([GM])$")
_EXPECTED_TOP_LEVEL_KEYS = {"schema_version", "boot_mode", "qemu", "profiles"}
_EXPECTED_QEMU_KEYS = {
    "package",
    "package_version",
    "binary_sha256",
    "machine_type",
    "cpu",
    "predictor_cpu",
    "smbios_type4",
}
_EXPECTED_PROFILE_KEYS = {"id", "vcpus", "memory_mib"}


@dataclass(frozen=True, order=True)
class TdxLaunchProfile:
    """One approved measured resource shape."""

    vcpus: int
    memory_mib: int
    profile_id: str

    @property
    def memory_arg(self) -> str:
        return f"{self.memory_mib}M"

    @property
    def memory_gib(self) -> int:
        if self.memory_mib % 1024:
            raise ValueError(f"profile {self.profile_id} memory is not a whole GiB")
        return self.memory_mib // 1024

    @property
    def smp_arg(self) -> str:
        return f"{self.vcpus},sockets=1,cores={self.vcpus},threads=1"


@dataclass(frozen=True)
class TdxLaunchContract:
    """Validated immutable direct-boot/QEMU contract."""

    canonical_bytes: bytes
    digest_sha256: str
    qemu_package: str
    qemu_package_version: str
    qemu_binary_sha256: str
    machine_type: str
    cpu: str
    predictor_cpu: str
    smbios_type4: str
    profiles: tuple[TdxLaunchProfile, ...]
    firmware: dict[str, str] | None = None

    @property
    def ubuntu_release(self) -> str:
        """The one supported host release whose QEMU build this contract pins."""

        return contract_ubuntu_release(self)

    def by_id(self, profile_id: str) -> TdxLaunchProfile:
        for profile in self.profiles:
            if profile.profile_id == profile_id:
                return profile
        raise ValueError(f"unknown TDX launch profile: {profile_id}")

    def exact(self, *, vcpus: int, memory_mib: int) -> TdxLaunchProfile:
        for profile in self.profiles:
            if profile.vcpus == vcpus and profile.memory_mib == memory_mib:
                return profile
        raise ValueError(f"unapproved TDX launch shape: {vcpus} vCPU/{memory_mib} MiB")

    def select(
        self, *, requested_vcpus: int, requested_memory_mib: int
    ) -> TdxLaunchProfile:
        """Return the least over-provisioned approved shape."""

        _validate_positive_int(requested_vcpus, "requested_vcpus")
        _validate_positive_int(requested_memory_mib, "requested_memory_mib")
        candidates = [
            profile
            for profile in self.profiles
            if profile.vcpus >= requested_vcpus
            and profile.memory_mib >= requested_memory_mib
        ]
        if not candidates:
            raise ValueError(
                "no approved TDX launch profile satisfies "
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

    def measurement_name(self, *, role: str, version: str, profile_id: str) -> str:
        if role not in {"cpu", "storage", "metadata"}:
            raise ValueError("TDX measurement role must be cpu or storage")
        if not isinstance(version, str) or not IMAGE_VERSION_RE.fullmatch(version):
            raise ValueError("TDX image version is not a provenance image version")
        self.by_id(profile_id)
        return f"{role}-baremetal-tdx-{version}-{profile_id}"


def contract_ubuntu_release(contract: Any) -> str:
    """Return the supported Ubuntu release (``"26.04"``) whose QEMU a contract pins.

    Raises ``ValueError`` when the package version is not a Debian version or is
    not the single QEMU build of exactly one supported release.
    """

    match = _QEMU_PACKAGE_VERSION_RE.match(str(contract.qemu_package_version))
    if match is None:
        raise ValueError("launch contract QEMU package version is not a Debian version")
    releases = [
        release
        for release, upstream in SUPPORTED_QEMU_BY_OS.items()
        if upstream == match.group(1)
    ]
    if len(releases) != 1:
        raise ValueError(
            "launch contract QEMU package is not one supported Ubuntu release's build"
        )
    return releases[0]


def parse_memory_mib(value: str) -> int:
    match = _MEMORY_RE.fullmatch(str(value).strip().upper())
    if match is None:
        raise ValueError("memory must be a positive integer with G or M suffix")
    amount = int(match.group(1))
    return amount * (1024 if match.group(2) == "G" else 1)


def _validate_positive_int(value: Any, field: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{field} must be a positive integer")
    return value


def _load_document(path: Path) -> tuple[dict[str, Any], bytes]:
    raw = path.read_bytes()
    try:
        document = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid TDX launch profile JSON: {path}") from exc
    expected = _EXPECTED_TOP_LEVEL_KEYS | (
        {"firmware"}
        if isinstance(document, dict) and document.get("schema_version") == 2
        else set()
    )
    if not isinstance(document, dict) or set(document) != expected:
        raise ValueError(
            f"TDX launch contract must contain exactly {sorted(_EXPECTED_TOP_LEVEL_KEYS)}"
        )
    canonical = (
        json.dumps(
            document,
            allow_nan=False,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("ascii")
        + b"\n"
    )
    return document, canonical


def _validate_firmware(value: Any) -> dict[str, str]:
    keys = {"filename", "sha256", "edk2_tag", "edk2_commit"}
    if not isinstance(value, dict) or set(value) != keys:
        raise ValueError(
            "TDX firmware must contain filename, sha256, edk2_tag, edk2_commit"
        )
    if value["filename"] != "OVMF.inteltdx.fd" or not _SHA256_RE.fullmatch(
        str(value["sha256"])
    ):
        raise ValueError("TDX firmware filename or expected digest is invalid")
    if not isinstance(value["edk2_tag"], str) or not value["edk2_tag"]:
        raise ValueError("TDX firmware source tag is required")
    if (
        value["edk2_commit"] != "not-declared"
        and re.fullmatch(r"[0-9a-f]{40}", str(value["edk2_commit"])) is None
    ):
        raise ValueError(
            "TDX firmware source commit must be exact or explicitly not-declared"
        )
    return value


def require_firmware_digest(contract: TdxLaunchContract, path: Path) -> str:
    if contract.firmware is None:
        raise ValueError("TDX launch contract pins no firmware digest (schema_version 1)")
    with path.open("rb") as handle:
        actual = hashlib.file_digest(handle, "sha256").hexdigest()
    if actual != contract.firmware["sha256"]:
        raise ValueError(
            "firmware bytes differ from the expected launch contract digest"
        )
    return actual


def _validate_qemu(value: Any) -> dict[str, str]:
    if not isinstance(value, dict) or set(value) != _EXPECTED_QEMU_KEYS:
        raise ValueError(
            f"TDX qemu contract must contain exactly {sorted(_EXPECTED_QEMU_KEYS)}"
        )
    if any(not isinstance(item, str) or not item for item in value.values()):
        raise ValueError("TDX qemu contract values must be non-empty strings")
    if not _SHA256_RE.fullmatch(value["binary_sha256"]):
        raise ValueError("TDX qemu binary_sha256 must be 64 lowercase hex characters")
    if "," in value["machine_type"]:
        raise ValueError("TDX qemu machine_type must be a versioned machine name")
    if not value["machine_type"].startswith("pc-q35-"):
        raise ValueError("TDX qemu machine_type must pin a versioned Q35 machine")
    if not value["smbios_type4"].startswith("type=4,"):
        raise ValueError("TDX qemu smbios_type4 must configure SMBIOS Type 4")
    return value


def _validate_profiles(value: Any) -> tuple[TdxLaunchProfile, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError("TDX launch profiles must be a non-empty list")
    profiles: list[TdxLaunchProfile] = []
    seen_ids: set[str] = set()
    seen_shapes: set[tuple[int, int]] = set()
    for index, item in enumerate(value):
        if not isinstance(item, dict) or set(item) != _EXPECTED_PROFILE_KEYS:
            raise ValueError(
                f"TDX launch profile {index} must contain exactly "
                f"{sorted(_EXPECTED_PROFILE_KEYS)}"
            )
        profile_id = item["id"]
        vcpus = _validate_positive_int(item["vcpus"], f"profiles[{index}].vcpus")
        memory_mib = _validate_positive_int(
            item["memory_mib"], f"profiles[{index}].memory_mib"
        )
        if not isinstance(profile_id, str) or not _PROFILE_ID_RE.fullmatch(profile_id):
            raise ValueError(f"profiles[{index}].id is invalid")
        if profile_id != f"{vcpus}vcpu-{memory_mib // 1024}g" or memory_mib % 1024:
            raise ValueError(f"profiles[{index}].id does not encode its exact shape")
        if profile_id in seen_ids or (vcpus, memory_mib) in seen_shapes:
            raise ValueError(f"profiles[{index}] duplicates an approved launch shape")
        profiles.append(
            TdxLaunchProfile(
                profile_id=profile_id,
                vcpus=vcpus,
                memory_mib=memory_mib,
            )
        )
        seen_ids.add(profile_id)
        seen_shapes.add((vcpus, memory_mib))
    expected_order = sorted(
        profiles, key=lambda profile: (profile.vcpus, profile.memory_mib)
    )
    if profiles != expected_order:
        raise ValueError("TDX launch profiles must be ordered by vCPU then memory")
    return tuple(profiles)


@lru_cache(maxsize=1)
def load_tdx_launch_contract(path: Path = PROFILE_PATH) -> TdxLaunchContract:
    document, canonical = _load_document(path)
    if type(document["schema_version"]) is not int or document[
        "schema_version"
    ] not in {1, PROFILE_SCHEMA_VERSION}:
        raise ValueError("unsupported TDX launch profile schema_version")
    if document["boot_mode"] != "direct":
        raise ValueError("Model-B TDX launch contract must require direct boot")
    qemu = _validate_qemu(document["qemu"])
    return TdxLaunchContract(
        canonical_bytes=canonical,
        digest_sha256=hashlib.sha256(canonical).hexdigest(),
        qemu_package=qemu["package"],
        qemu_package_version=qemu["package_version"],
        qemu_binary_sha256=qemu["binary_sha256"],
        machine_type=qemu["machine_type"],
        cpu=qemu["cpu"],
        predictor_cpu=qemu["predictor_cpu"],
        smbios_type4=qemu["smbios_type4"],
        profiles=_validate_profiles(document["profiles"]),
        firmware=(
            _validate_firmware(document["firmware"])
            if document["schema_version"] == 2
            else None
        ),
    )


def _release_invariant_view(contract: TdxLaunchContract) -> dict[str, Any]:
    document = json.loads(contract.canonical_bytes)
    document["qemu"] = {
        key: value
        for key, value in document["qemu"].items()
        if key not in _RELEASE_SPECIFIC_QEMU_KEYS
    }
    return document


def load_tdx_launch_contract_for_release(
    release: str, path: Path | None = None
) -> TdxLaunchContract:
    """Return the launch contract for one supported host release.

    Not cached separately, so clearing :func:`load_tdx_launch_contract`'s cache resets both. A
    sibling must pin its release's QEMU and equal the CPU/storage contract in everything else.
    """

    if release not in HOST_RELEASE_CONTRACT_PATHS:
        raise ValueError(
            f"no TDX launch contract for host release {release!r}; supported "
            f"releases: {sorted(HOST_RELEASE_CONTRACT_PATHS)}"
        )
    base = load_tdx_launch_contract()
    selected = path or HOST_RELEASE_CONTRACT_PATHS[release]
    contract = base if selected == PROFILE_PATH else load_tdx_launch_contract(selected)
    if contract.ubuntu_release != release:
        raise ValueError(
            f"TDX launch contract for host release {release} pins the QEMU build of "
            f"Ubuntu {contract.ubuntu_release}"
        )
    if _release_invariant_view(contract) != _release_invariant_view(base):
        raise ValueError(
            f"TDX launch contract for host release {release} differs from the "
            "CPU/storage contract beyond the QEMU package version, binary digest "
            "and machine type"
        )
    return contract
