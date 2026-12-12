from types import SimpleNamespace
from unittest.mock import patch

import chutes.host.profiles as host_profiles
import chutes.host.setup as host_setup
import pytest
from chutes.host.profiles import (
    SNP_HOST_PROFILES,
    Ubuntu2604CpuProfile,
    Ubuntu2604SnpProfile,
    resolve_profile,
)
from chutes.host.setup import _install_snp_tools, _verify_packaged_snp_qemu


@pytest.mark.parametrize(
    ("tee_type", "kernel", "snapshot"),
    [
        ("tdx", "7.0.0-30-generic", "20260901T000000Z"),
        ("sev-snp", "7.0.0-38-generic", "20261020T200000Z"),
    ],
)
def test_cpu_host_uses_native_2604_stack(tee_type, kernel, snapshot):
    profile = resolve_profile("26.04", tee_type, compute_type="cpu")
    assert profile.kernel_package == f"linux-image-{kernel}"
    assert "qemu-system-x86=1:10.2.1+ds-1ubuntu3.2" in profile.packages
    assert profile.kernel_apt_source.suites == "resolute resolute-updates"
    assert profile.kernel_apt_source.uri.endswith(f"/{snapshot}")
    assert profile.kernel_package in profile.kernel_apt_source.packages


def test_snp_host_kernel_carries_the_sb3016_iommu_erratum():
    """AMD-SB-3016's OS update: the 512 KiB IOMMU logs of Ubuntu 7.0.0-38 (7.0.0-30 lacks them).

    Only the SEV-SNP host runs 7.0.0-38; the TDX CPU host runs 7.0.0-30, and the SNP kernel's
    pinned source serves the pinned QEMU and names no 7.0.0-30 package.
    """
    snp = Ubuntu2604SnpProfile()
    cpu = Ubuntu2604CpuProfile()
    assert host_profiles.UBUNTU_2604_SNP_KERNEL == "7.0.0-38-generic"
    assert host_profiles.UBUNTU_2604_CPU_KERNEL == "7.0.0-30-generic"
    assert cpu.kernel_package == "linux-image-7.0.0-30-generic"
    source = snp.kernel_apt_source
    assert source.name != cpu.kernel_apt_source.name
    assert source.uri == "https://snapshot.ubuntu.com/ubuntu/20261020T200000Z"
    assert "linux-headers-7.0.0-38" in source.packages
    assert "linux-modules-7.0.0-38-generic" in source.packages
    assert not any("7.0.0-30" in package for package in source.packages)
    assert {"qemu-system-x86", "qemu-utils", "ovmf-amdsev"} <= set(source.packages)
    assert SNP_HOST_PROFILES["26.04"].kernel_package == snp.kernel_package


def test_gpu_host_keeps_the_characterized_kernel():
    profile = resolve_profile("26.04", "tdx", compute_type="gpu")
    assert profile.kernel_package == "linux-image-6.17.0-35-generic"
    assert profile.kernel_apt_source.suites == "questing questing-updates"
    assert not isinstance(profile, Ubuntu2604CpuProfile)


def test_snp_minimal_host_includes_platform_firmware():
    assert "amd64-microcode=3.20251202.1ubuntu2" in Ubuntu2604SnpProfile().packages
    assert not any(
        package.startswith("amd64-microcode")
        for package in Ubuntu2604CpuProfile().packages
    )


def test_snp_rust_tools_install_their_own_c_linker():
    with patch("chutes.host.setup._run") as run:
        _install_snp_tools([], "/opt/rust/cargo/bin/cargo", {})
    run.assert_called_once_with(
        ["apt", "install", "--yes", "build-essential", "libssl-dev", "pkg-config"]
    )


@pytest.mark.parametrize("mismatch", [None, "package", "digest", "feature"])
def test_snp_packaged_qemu_checks_exact_selected_bytes(mismatch):
    profile = Ubuntu2604SnpProfile()
    with (
        patch(
            "chutes.host.setup.shutil.which", return_value="/usr/bin/qemu-system-x86_64"
        ),
        patch(
            "chutes.host.setup.subprocess.run",
            return_value=SimpleNamespace(
                stdout=(
                    "wrong" if mismatch == "package" else profile.qemu_package_version
                )
            ),
        ),
        patch(
            "chutes.host.setup._sha256_file",
            return_value=(
                "0" * 64 if mismatch == "digest" else profile.qemu_binary_sha256
            ),
        ),
        patch(
            "chutes.host.setup._qemu_exposes_snp", return_value=mismatch != "feature"
        ),
    ):
        if mismatch:
            with pytest.raises(RuntimeError):
                _verify_packaged_snp_qemu(profile)
        else:
            assert _verify_packaged_snp_qemu(profile) == "/usr/bin/qemu-system-x86_64"


def test_snp_profiles_pin_the_distro_qemu_and_refuse_2404():
    """Every SNP L0 runs the digest-pinned distro QEMU.

    Only 26.04 has an SNP profile, so the -sandbox pre-flight never meets an unpinned QEMU built
    from source without seccomp, and no source-build path exists.
    """
    assert set(SNP_HOST_PROFILES) == {"26.04"}
    for profile in SNP_HOST_PROFILES.values():
        version = profile.qemu_package_version
        assert isinstance(version, str) and version
        digest = profile.qemu_binary_sha256
        assert isinstance(digest, str) and len(digest) == 64
        assert int(digest, 16) >= 0 and digest == digest.lower()
        assert f"qemu-system-x86={version}" in profile.packages
        assert not hasattr(profile, "qemu_build")
    with pytest.raises(
        ValueError, match="Unsupported Ubuntu version for sev-snp: 24.04"
    ):
        resolve_profile("24.04", "sev-snp")
    assert not hasattr(host_profiles, "QemuSourceBuild")
    assert not hasattr(host_profiles, "Ubuntu2404SnpProfile")
    assert not hasattr(host_setup, "_build_and_install_qemu")
