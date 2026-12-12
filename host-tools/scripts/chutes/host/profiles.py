"""Host profile registry: per-Ubuntu-version confidential-computing host setup parameters.

Each supported (TEE, Ubuntu version) pair is one profile subclass: Intel TDX profiles in
``HOST_PROFILES`` for ``setup_host``, AMD SEV-SNP profiles in ``SNP_HOST_PROFILES`` for
``setup_snp_host``. The setup functions contain no OS-version branching; ``resolve_profile``
selects the registry by ``tee_type`` (default: from the CPU vendor) and the row by Ubuntu version.
"""

import subprocess
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

UBUNTU_2510_INTEL_DCAP_VERSION = "1.26.100.1-noble1"
UBUNTU_2604_CPU_KERNEL = "7.0.0-30-generic"
# The AMD SEV-SNP host kernel. AMD-SB-3016 (CVE-2023-20585) needs the SEV firmware fix and the
# IOMMU SNP erratum's maximum-size Event/PPR logs (torvalds/linux 58c0ac6125d8, 1f44aab79bac);
# Ubuntu 7.0.0-38 carries the backport, and without it guest reports lack mitigation bit 2.
UBUNTU_2604_SNP_KERNEL = "7.0.0-38-generic"
UBUNTU_2604_SNP_KERNEL_SNAPSHOT = "https://snapshot.ubuntu.com/ubuntu/20261020T200000Z"
UBUNTU_2604_QEMU_VERSION = "1:10.2.1+ds-1ubuntu3.2"
UBUNTU_2604_QEMU_SHA256 = (
    "0cd4112a8f0cb891eb7c10e8df38c9dfeec8c7389bb22db6aa425f0d6fe733dc"
)


@dataclass
class PPA:
    """Launchpad PPA descriptor with pinning priority.

    ``suite`` overrides the host codename for a PPA without packages for the running release.
    """

    team: str
    name: str
    signing_key: str
    pin_priority: int = 4000
    suite: str | None = None

    @property
    def uri(self) -> str:
        return f"ppa:{self.team}/{self.name}"


@dataclass
class APTRepo:
    """Generic (non-Launchpad) APT repository, such as Intel's download.01.org."""

    name: str
    uri: str
    suite: str
    components: str
    signing_key_url: str
    pin_priority: int = 4000


@dataclass
class KernelAptSource:
    """A frozen snapshot.ubuntu.com suite that supplies only a profile's exact pinned kernel.

    A pinned kernel may predate the release's own. Everything else from this source is pinned to -1.
    """

    name: str
    uri: str
    suites: str
    components: str
    packages: tuple[str, ...]
    keyring: str = "/usr/share/keyrings/ubuntu-archive-keyring.gpg"


@dataclass
class OvmfFirmware:
    """SNP host OVMF (``OVMF.amdsev.fd``): the committed, source-built checking firmware.

    Built by ``firmware/build-firmware.sh`` (``amd-sev-checked``, ``cpu``) and committed with its
    pin. ``fd_sha256`` is the pin as read; every consumer refuses an undeclared pin by name.
    """

    fd_sha256: str
    filename: str = "OVMF.amdsev.fd"


@dataclass
class RustTool:
    """A virtee attestation CLI installed via ``cargo install``, for host verification only.

    Neither tool is on the SNP launch path; the version is pinned for a reproducible toolchain.
    """

    crate: str
    version: str
    bin_name: str


class HostProfile(ABC):
    """Base class for Ubuntu-version-specific TDX host setup."""

    @property
    def tee_type(self) -> str:
        """TEE provider this profile targets ('tdx' | 'sev-snp'); TDX by default."""
        return "tdx"

    @property
    @abstractmethod
    def name(self) -> str:
        """Ubuntu version string (e.g. '26.04')."""
        ...

    @property
    @abstractmethod
    def codename(self) -> str:
        """Ubuntu release codename (e.g. 'resolute')."""
        ...

    @property
    def ppas(self) -> list[PPA]:
        """PPAs to add before installing packages."""
        return []

    @property
    def repos(self) -> list[APTRepo]:
        """Third-party APT repos (non-PPA) to add before installing packages."""
        return []

    @property
    @abstractmethod
    def kernel_package(self) -> str:
        """Metapackage for the TDX-capable kernel."""
        ...

    @property
    def kernel_apt_source(self) -> "KernelAptSource | None":
        """Optional pinned APT source of ``kernel_package`` (``None``: the release archive)."""
        return None

    @property
    @abstractmethod
    def packages(self) -> list[str]:
        """All apt packages to install (QEMU, attestation, etc.)."""
        ...

    @property
    def grub_cmdline_additions(self) -> list[str]:
        """Extra kernel parameters for GRUB_CMDLINE_LINUX_DEFAULT."""
        return ["nohibernate"]

    def describe(self) -> str:
        """Human-readable summary for logging."""
        return f"Ubuntu {self.name} ({self.codename})"


class Ubuntu2510Profile(HostProfile):
    """Ubuntu 25.10 (Questing) — native TDX kernel, attestation via Intel DCAP repo."""

    @property
    def name(self) -> str:
        return "25.10"

    @property
    def codename(self) -> str:
        return "questing"

    @property
    def repos(self) -> list[APTRepo]:
        # Intel publishes no questing suite; noble packages are ABI-compatible.
        return [
            APTRepo(
                name="intel-sgx",
                uri="https://download.01.org/intel-sgx/sgx_repo/ubuntu/",
                suite="noble",
                components="main",
                signing_key_url="https://download.01.org/intel-sgx/sgx_repo/ubuntu/intel-sgx-deb.key",
            ),
        ]

    @property
    def kernel_package(self) -> str:
        return "linux-image-generic"

    @property
    def packages(self) -> list[str]:
        # DCAP 1.27 needs Node.js >=22.13 and Questing has 20, so 1.26 is the newest usable.
        dcap = UBUNTU_2510_INTEL_DCAP_VERSION
        return [
            "qemu-system-x86=1:10.1.0+ds-5ubuntu2.7",
            f"intel-tee-pccs-admin-tool={dcap}",
            f"libsgx-ae-id-enclave={dcap}",
            f"libsgx-ae-tdqe={dcap}",
            f"sgx-dcap-pccs={dcap}",
            f"tdx-qgs={dcap}",
            f"libsgx-dcap-default-qpl={dcap}",
            f"libsgx-pce-logic={dcap}",
            f"libsgx-ra-network={dcap}",
            f"libsgx-ra-uefi={dcap}",
            f"libsgx-tdx-logic={dcap}",
            f"sgx-ra-service={dcap}",
            f"sgx-pck-id-retrieval-tool={dcap}",
        ]

    @property
    def grub_cmdline_additions(self) -> list[str]:
        return ["nohibernate", "kvm_intel.tdx=1", "modprobe.blacklist=nouveau"]


class Ubuntu2604Profile(HostProfile):
    """Ubuntu 26.04 (Resolute) — native TDX kernel and QEMU 10.2, attestation via Intel DCAP repo."""

    @property
    def name(self) -> str:
        return "26.04"

    @property
    def codename(self) -> str:
        return "resolute"

    @property
    def ppas(self) -> list[PPA]:
        return []

    @property
    def repos(self) -> list[APTRepo]:
        # Intel's SGX/DCAP repository: sgx-dcap-pccs, tdx-qgs, libsgx-dcap-default-qpl.
        return [
            APTRepo(
                name="intel-sgx",
                uri="https://download.01.org/intel-sgx/sgx_repo/ubuntu/",
                suite="resolute",
                components="main",
                signing_key_url="https://download.01.org/intel-sgx/sgx_repo/ubuntu/intel-sgx-deb.key",
            ),
        ]

    @property
    def kernel_package(self) -> str:
        # The kernel this GPU host profile was qualified with, not 26.04's own 7.0.0-x.
        return "linux-image-6.17.0-35-generic"

    @property
    def kernel_apt_source(self) -> "KernelAptSource | None":
        # 6.17.0-35 is absent from the resolute archive, so it comes from a frozen snapshot suite.
        return KernelAptSource(
            name="ubuntu-kernel-snapshot",
            uri="https://snapshot.ubuntu.com/ubuntu/20260601T000000Z",
            suites="questing questing-updates",
            components="main",
            packages=(
                "linux-image-6.17.0-35-generic",
                "linux-image-unsigned-6.17.0-35-generic",
                "linux-modules-6.17.0-35-generic",
                "linux-modules-extra-6.17.0-35-generic",
                "linux-headers-6.17.0-35-generic",
                "linux-headers-6.17.0-35",
            ),
        )

    @property
    def packages(self) -> list[str]:
        return [
            "qemu-system-x86=1:10.2.1+ds-1ubuntu3.2",
            "ovmf-inteltdx",
            "sgx-dcap-pccs",
            "tdx-qgs",
            "libsgx-dcap-default-qpl",
            "sgx-ra-service",
            "sgx-pck-id-retrieval-tool",
        ]

    @property
    def grub_cmdline_additions(self) -> list[str]:
        return ["nohibernate", "kvm_intel.tdx=1", "modprobe.blacklist=nouveau"]


class Ubuntu2604CpuProfile(Ubuntu2604Profile):
    """Native Resolute CPU host kernel; the GPU host profile keeps its characterized kernel."""

    @property
    def kernel_package(self) -> str:
        return f"linux-image-{UBUNTU_2604_CPU_KERNEL}"

    @property
    def kernel_apt_source(self) -> KernelAptSource:
        return KernelAptSource(
            name="ubuntu-cpu-kernel-snapshot",
            uri="https://snapshot.ubuntu.com/ubuntu/20260901T000000Z",
            suites="resolute resolute-updates",
            components="main",
            packages=(
                f"linux-image-{UBUNTU_2604_CPU_KERNEL}",
                f"linux-image-unsigned-{UBUNTU_2604_CPU_KERNEL}",
                f"linux-modules-{UBUNTU_2604_CPU_KERNEL}",
                f"linux-modules-extra-{UBUNTU_2604_CPU_KERNEL}",
                f"linux-headers-{UBUNTU_2604_CPU_KERNEL}",
                "linux-headers-7.0.0-30",
                "qemu-system-x86",
                "qemu-system-common",
                "qemu-system-data",
                "qemu-utils",
                "ovmf-inteltdx",
                "ovmf-amdsev",
            ),
        )


class SnpHostProfile(HostProfile):
    """Base class for Ubuntu-version-specific AMD SEV-SNP host setup.

    Adds the pinned distro QEMU (package version and binary digest), the host OVMF (``ovmf``) and
    the virtee CLIs (``snp_tools``). No SGX/DCAP/QGS/PCCS: the guest gets its report from the PSP.
    """

    @property
    def tee_type(self) -> str:
        return "sev-snp"

    @property
    def qemu_package_version(self) -> str | None:
        return None

    @property
    def qemu_binary_sha256(self) -> str | None:
        return None

    @property
    @abstractmethod
    def ovmf(self) -> OvmfFirmware:
        """The committed SNP host OVMF firmware the host launcher boots, with its pin as read."""
        ...

    @property
    def rust_min_version(self) -> str:
        """Minimum rustc the virtee CLIs need."""
        return "1.85.0"

    @property
    def snp_tools(self) -> list[RustTool]:
        """virtee attestation CLIs to install for host verification (``snphost ok``)."""
        return [
            RustTool(crate="snphost", version="0.7.0", bin_name="snphost"),
            RustTool(crate="snpguest", version="0.10.0", bin_name="snpguest"),
        ]


class Ubuntu2604SnpProfile(SnpHostProfile):
    """Ubuntu 26.04 LTS (Resolute) — AMD SEV-SNP host (EPYC "Genoa"/Zen4+).

    The only SNP host profile. Requires the BIOS "SEV-ES ASID Space Limit" to reserve ASIDs for
    ES/SNP.
    """

    @property
    def name(self) -> str:
        return "26.04"

    @property
    def codename(self) -> str:
        return "resolute"

    @property
    def kernel_package(self) -> str:
        return f"linux-image-{UBUNTU_2604_SNP_KERNEL}"

    @property
    def kernel_apt_source(self) -> KernelAptSource:
        # The snapshot with the SNP kernel's packages (and the same pinned QEMU).
        cpu = Ubuntu2604CpuProfile().kernel_apt_source
        kernel = UBUNTU_2604_SNP_KERNEL
        return KernelAptSource(
            name="ubuntu-snp-kernel-snapshot",
            uri=UBUNTU_2604_SNP_KERNEL_SNAPSHOT,
            suites=cpu.suites,
            components=cpu.components,
            packages=(
                f"linux-image-{kernel}",
                f"linux-image-unsigned-{kernel}",
                f"linux-modules-{kernel}",
                f"linux-modules-extra-{kernel}",
                f"linux-headers-{kernel}",
                f"linux-headers-{kernel.removesuffix('-generic')}",
                *(p for p in cpu.packages if not p.startswith("linux-")),
            ),
        )

    @property
    def packages(self) -> list[str]:
        # amd64-microcode ships the Genoa SEV firmware the CCP driver requests; minimal roots
        # would otherwise fall back to the BIOS's.
        return [
            "cpuid",
            "msr-tools",
            f"qemu-system-x86={self.qemu_package_version}",
            "amd64-microcode=3.20251202.1ubuntu2",
        ]

    @property
    def grub_cmdline_additions(self) -> list[str]:
        return ["nohibernate", "kvm_amd.sev_snp=1"]

    @property
    def qemu_package_version(self) -> str:
        return UBUNTU_2604_QEMU_VERSION

    @property
    def qemu_binary_sha256(self) -> str:
        return UBUNTU_2604_QEMU_SHA256

    @property
    def ovmf(self) -> OvmfFirmware:
        # Lazy: refuses nothing on access; the installer refuses an undeclared pin.
        return OvmfFirmware(
            fd_sha256=(
                Path(__file__).resolve().parents[4] / "firmware/OVMF.amdsev.fd.sha256"
            )
            .read_text(encoding="ascii")
            .strip(),
        )


# Intel TDX profiles, keyed by Ubuntu version (consumed by setup_host).
HOST_PROFILES: dict[str, HostProfile] = {
    "25.10": Ubuntu2510Profile(),
    "26.04": Ubuntu2604Profile(),
}

# AMD SEV-SNP profiles, keyed by Ubuntu version (consumed by setup_snp_host).
SNP_HOST_PROFILES: dict[str, HostProfile] = {
    "26.04": Ubuntu2604SnpProfile(),
}

_TEE_REGISTRIES: dict[str, dict[str, HostProfile]] = {
    "tdx": HOST_PROFILES,
    "sev-snp": SNP_HOST_PROFILES,
}

# CPU vendor_id (/proc/cpuinfo) -> the confidential-computing provider it supports.
_VENDOR_TEE_TYPE: dict[str, str] = {
    "AuthenticAMD": "sev-snp",
    "GenuineIntel": "tdx",
}


def detect_ubuntu_version() -> str:
    """Detect the running Ubuntu version via lsb_release."""
    result = subprocess.run(
        ["lsb_release", "-rs"],
        capture_output=True,
        text=True,
        timeout=10,
    )
    if result.returncode != 0:
        raise RuntimeError(
            "Failed to detect Ubuntu version via lsb_release. "
            "Is this an Ubuntu system?"
        )
    return result.stdout.strip()


def detect_cpu_vendor() -> str:
    """Return the CPU ``vendor_id`` from /proc/cpuinfo (e.g. 'AuthenticAMD')."""
    with open("/proc/cpuinfo") as f:
        for line in f:
            if line.startswith("vendor_id"):
                return line.split(":", 1)[1].strip()
    raise RuntimeError("Could not determine CPU vendor_id from /proc/cpuinfo")


def detect_tee_type() -> str:
    """Infer the confidential-computing provider from the CPU vendor."""
    vendor = detect_cpu_vendor()
    tee_type = _VENDOR_TEE_TYPE.get(vendor)
    if tee_type is None:
        raise RuntimeError(
            f"CPU vendor '{vendor}' has no supported confidential-computing provider. "
            f"Supported vendors: {sorted(_VENDOR_TEE_TYPE)}"
        )
    return tee_type


def resolve_profile(
    version: str | None = None,
    tee_type: str | None = None,
    *,
    compute_type: str = "cpu",
) -> HostProfile:
    """Resolve a host profile for the given (or detected) TEE provider and Ubuntu version.

    Without ``tee_type`` the CPU vendor decides; without ``version`` lsb_release does. Raises
    ValueError if either is unsupported.
    """
    if compute_type not in {"cpu", "gpu"}:
        raise ValueError("compute_type must be cpu or gpu")
    if tee_type is None:
        tee_type = detect_tee_type()

    registry = _TEE_REGISTRIES.get(tee_type)
    if registry is None:
        raise ValueError(
            f"Unsupported TEE type: {tee_type}. "
            f"Supported: {list(_TEE_REGISTRIES.keys())}"
        )

    if version is None:
        version = detect_ubuntu_version()

    profile = registry.get(version)
    if profile is None:
        raise ValueError(
            f"Unsupported Ubuntu version for {tee_type}: {version}. "
            f"Supported: {list(registry.keys())}"
        )
    if tee_type == "tdx" and version == "26.04" and compute_type == "cpu":
        return Ubuntu2604CpuProfile()
    return profile
