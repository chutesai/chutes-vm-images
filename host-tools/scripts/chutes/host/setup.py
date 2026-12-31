"""Confidential-computing host setup for the L0 (the Chutes host image).

The L0 build (not in this repository) calls these functions; this module has no command line, and
messages that name an option (``--image-build``, ``--build-inputs-lock``,
``--storage-qemu-binary``) name the L0 build's. ``setup_host`` sets up an Intel TDX host and
``setup_snp_host`` an AMD SEV-SNP host; every OS-version difference lives in the profile.
"""

import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.parse
from dataclasses import dataclass
from pathlib import Path

from chutes.guest.gpu.fabric_partitions import (
    FM_CMD_UNIX_SOCKET_PATH,
    FM_SOCKET_DIRECTORY,
    FM_UNIX_SOCKET_PATH,
)
from chutes.guest.gpu.tools import authorized_gpu_admin_wheel
from chutes.host import build_inputs
from chutes.host.profiles import (
    PPA,
    APTRepo,
    HostProfile,
    KernelAptSource,
    OvmfFirmware,
    RustTool,
    SnpHostProfile,
)

# The value of an undeclared SEV-SNP firmware pin (``firmware/<name>.sha256``); every reader
# refuses it by name.
SNP_FIRMWARE_PIN_NOT_DECLARED = "not-declared"

# Fabric Manager must match the guest image's NVIDIA driver (a mismatch fails NVLink init with Xid
# errors). Only the B200 and B300 hosts install it, and no build-inputs lock class is one of them;
# before such a host runs guests with nvidia_pkg_version (ansible/guest/playbooks/group_vars/all.yml),
# this pin has to be that version, too.
FM_DRIVER_BRANCH = "595"
FM_PKG_VERSION = "595.71.05-0ubuntu0.26.04.1"
NVLSM_PKG_VERSION = "2025.10.12-1"
# The FM SDK (libnvfm and headers), installed on ``partitioned`` hosts only (FM p.71). "FM p.N" is
# a page of NVIDIA's Fabric Manager User Guide.
FM_SDK_PACKAGE = f"nvidia-fabricmanager-dev-{FM_DRIVER_BRANCH}"
FM_SDK_HEADER_DIRECTORY = "/usr/include"
FM_SDK_TYPES_HEADER = "nv_fm_types.h"
FM_CONFIG_PATH = "/usr/share/nvidia/nvswitch/fabricmanager.cfg"
NVLSM_CONFIG_PATH = "/usr/share/nvidia/nvswitch/nvlsm.conf"
# One root-owned socket for FM<->NVLSM (FM p.32, p.36-38, p.68): the bare path in
# fabricmanager.cfg's FM_SM_IPC_INTERFACE, ``unix:<path>`` in nvlsm.conf's grpc_mgr plug-in.
FM_SM_IPC_SOCKET_PATH = FM_SOCKET_DIRECTORY + "/fm-sm-ipc.socket"
FM_SOCKET_TMPFILES_PATH = "/etc/tmpfiles.d/chutes-fabricmanager.conf"
NVIDIA_HOST_DRIVER_VERSION = "595.112.13-1ubuntu1"
NVIDIA_HOST_DRIVER_PACKAGES = (
    "nvidia-headless-open",
    "nvidia-headless-no-dkms-open",
    "nvidia-dkms-open",
    "nvidia-kernel-common",
    "nvidia-kernel-source-open",
    "nvidia-firmware",
    "nvidia-modprobe",
    "libnvidia-compute",
    # libnvidia-compute needs it at the same version.
    "libnvidia-decode",
    "libnvidia-cfg1",
    "libnvidia-gpucomp",
    "nvidia-persistenced",
)
GPU_HOST_PACKAGES = (
    "pciutils",
    "kmod",
    "python3-venv",
    "dkms",
    *(
        f"{package}={NVIDIA_HOST_DRIVER_VERSION}"
        for package in NVIDIA_HOST_DRIVER_PACKAGES
    ),
    "libibumad3",
    "infiniband-diags",
    "rdma-core",
)
CUDA_KEYRING_VERSION = "1.1-1"
CUDA_KEYRING_SHA256 = "f7f474b5f6a4adf987aa587920df00e713285958ef6a913dda1945a544a3099e"
CUDA_REPOSITORY_RELEASE = {
    # NVIDIA publishes no ubuntu2510 repository.
    "25.10": "2604",
    "26.04": "2604",
}


def _configure_cuda_repository(profile: HostProfile) -> None:
    """Install the exact NVIDIA repository descriptor before pinned package resolution."""

    release = CUDA_REPOSITORY_RELEASE.get(profile.name)
    if release is None:
        raise ValueError(f"no pinned CUDA repository for Ubuntu {profile.name}")
    url = (
        "https://developer.download.nvidia.com/compute/cuda/repos/"
        f"ubuntu{release}/x86_64/cuda-keyring_{CUDA_KEYRING_VERSION}_all.deb"
    )
    destination = f"/var/tmp/cuda-keyring_{CUDA_KEYRING_VERSION}_all.deb"
    _run(
        [
            "curl",
            "-fsSL",
            "--retry",
            "5",
            "--retry-all-errors",
            "--connect-timeout",
            "30",
            "-o",
            destination,
            url,
        ]
    )
    if _sha256_file(destination) != CUDA_KEYRING_SHA256:
        raise RuntimeError("CUDA repository keyring package failed sha256 verification")
    _run(["dpkg", "-i", destination])
    _write_system_file(
        "/etc/apt/preferences.d/chutes-gpu-host-lock",
        (
            f"Package: nvidia-fabricmanager-{FM_DRIVER_BRANCH}\n"
            f"Pin: version {FM_PKG_VERSION}\n"
            "Pin-Priority: 1001\n\n"
            "Package: nvlsm\n"
            f"Pin: version {NVLSM_PKG_VERSION}\n"
            "Pin-Priority: 1001\n\n"
            "Package: " + " ".join(NVIDIA_HOST_DRIVER_PACKAGES) + "\n"
            f"Pin: version {NVIDIA_HOST_DRIVER_VERSION}\n"
            "Pin-Priority: 1001\n"
        ),
    )


def _run(cmd: list[str], **kwargs):
    """Run a command, printing it first. Raises on failure."""
    print(f"  $ {' '.join(cmd)}")
    subprocess.run(cmd, check=True, **kwargs)


def _filter_nvidia_packages_index(packages: Path, inrelease: Path) -> None:
    """Drop the five known malformed records of NVIDIA's ubuntu2604 Packages index.

    Runs after an authenticated update with cache generation deferred; only the local copy is
    edited, and every other record stays byte-for-byte intact.
    """
    original = packages.read_bytes()
    checksums = re.search(
        rb"^SHA256:\n((?:[ \t].*\n)+)", inrelease.read_bytes(), re.MULTILINE
    )
    if checksums is None:
        raise RuntimeError("NVIDIA InRelease has no SHA256 section")
    entries = [
        line.split()
        for line in checksums[1].splitlines()
        if line.split()[-1:] == [b"Packages"]
    ]
    expected = [
        hashlib.sha256(original).hexdigest().encode(),
        str(len(original)).encode(),
        b"Packages",
    ]
    if entries != [expected]:
        raise RuntimeError("NVIDIA Packages does not match authenticated InRelease")

    records = original.split(b"\n\n")
    malformed = [
        record
        for record in records
        if record.strip() and not re.search(rb"^Package: \S+", record, re.MULTILINE)
    ]
    if not malformed:
        return
    filenames = (
        "nvidia-firmware_615.71.09nvidia-headless-no-dkms-open_615.71.09-2ubuntu1_amd64.deb",
        "nvidia-headless-no-dkms_615.71.09-2ubuntu1_amnvidia-headless-open_615.nvidia-headless_615.71.09-2ubuntu1_amd64.deb",
        "nvidia-kernel-common_615.nvidia-kernel-source-open_615.71.09-2ubuntu1_amd64.deb",
        "nvidia-kernel-source_615.71.09-2ubuntu1_amd64nvidia-kernel-source_615.nvidia-modprobe_615.71.09nvidia-open_615.71.09-2ubuntu1_amd64.deb",
        "nvidia-xconfig_615.71.09-nvlink5_615.71.09-2ubuntu1_amd64.deb",
    )
    empty_hashes = b"\n".join(
        name + b": " + hashlib.new(algorithm, b"").hexdigest().encode()
        for name, algorithm in (
            (b"MD5sum", "md5"),
            (b"SHA1", "sha1"),
            (b"SHA256", "sha256"),
            (b"SHA512", "sha512"),
        )
    )
    known = {
        b"Filename: ./" + filename.encode() + b"\nSize: 0\n" + empty_hashes
        for filename in filenames
    }
    if len(malformed) != 5 or set(malformed) != known:
        raise RuntimeError(
            "NVIDIA index corruption differs from the five known records"
        )
    filtered = b"\n\n".join(record for record in records if record not in known)
    replacement = None
    try:
        with tempfile.NamedTemporaryFile(dir=packages.parent, delete=False) as output:
            replacement = Path(output.name)
            os.fchmod(output.fileno(), 0o644)
            output.write(filtered)
        replacement.replace(packages)
    finally:
        if replacement is not None:
            replacement.unlink(missing_ok=True)
    print(
        "  NVIDIA index recovery: removed exactly five empty malformed records; valid entries unchanged."
    )


def _update_package_index(*, nvidia_index_recovery: bool = False) -> None:
    command = ["apt", "-o", "Acquire::ForceIPv4=true", "-o", "Acquire::Retries=5"]
    try:
        _run([*command, "update"])
    except subprocess.CalledProcessError as error:
        if not nvidia_index_recovery or error.returncode != 100:
            raise
        # Only parsing is deferred: any download or signature error still fails.
        _run(
            [
                *command,
                "-o",
                "pkgCacheFile::Generate=false",
                "-o",
                "APT::Update::Error-Mode=any",
                "update",
            ]
        )
        prefix = Path(
            "/var/lib/apt/lists/developer.download.nvidia.com_compute_cuda_repos_ubuntu2604_x86%5f64"
        )
        _filter_nvidia_packages_index(
            Path(str(prefix) + "_Packages"), Path(str(prefix) + "_InRelease")
        )
        _run(["apt-cache", "gencaches"])


def _add_repo(repo: APTRepo):
    """Add a generic APT repository with its signing key, DEB822 sources and pin file."""
    print(f"  Adding repo: {repo.name} ({repo.uri})")
    keyring_path = f"/etc/apt/keyrings/{repo.name}.asc"
    sources_file = f"/etc/apt/sources.list.d/{repo.name}.sources"

    _run(["sudo", "mkdir", "-p", "/etc/apt/keyrings"])
    _run(["sudo", "curl", "-fsSL", "-o", keyring_path, repo.signing_key_url])

    sources_content = (
        f"Types: deb\n"
        f"URIs: {repo.uri}\n"
        f"Suites: {repo.suite}\n"
        f"Components: {repo.components}\n"
        f"Signed-By: {keyring_path}\n"
    )
    _write_system_file(sources_file, sources_content)

    pin_file = f"/etc/apt/preferences.d/{repo.name}-pin-{repo.pin_priority}"
    pin_content = (
        f"Package: *\n"
        f"Pin: origin download.01.org\n"
        f"Pin-Priority: {repo.pin_priority}\n"
    )
    _write_system_file(pin_file, pin_content)


def _add_ppa(ppa: PPA, codename: str):
    """Add an APT PPA and pin its packages at the configured priority.

    With ppa.suite set the sources entry is written directly: add-apt-repository would detect the
    wrong suite.
    """
    suite = ppa.suite or codename

    if ppa.suite:
        print(f"  Adding PPA: {ppa.uri} (pinned to suite {suite})")
        _add_ppa_manual(ppa, suite)
    else:
        print(f"  Adding PPA: {ppa.uri}")
        _run(["sudo", "add-apt-repository", "-y", ppa.uri])

    distro_id = f"LP-PPA-{ppa.team}-{ppa.name}"
    pin_file = (
        f"/etc/apt/preferences.d/kobuk-tdx-{ppa.team}-{ppa.name}-pin-{ppa.pin_priority}"
    )
    pin_content = (
        f"Package: *\n"
        f"Pin: release o={distro_id}\n"
        f"Pin-Priority: {ppa.pin_priority}\n"
    )
    _write_system_file(pin_file, pin_content)

    unattended_file = f"/etc/apt/apt.conf.d/99unattended-upgrades-kobuk-{ppa.name}"
    unattended_content = (
        f"Unattended-Upgrade::Allowed-Origins {{\n"
        f'  "{distro_id}:{suite}";\n'
        f"}};\n"
        f'Unattended-Upgrade::Allow-downgrade "true";\n'
    )
    _write_system_file(unattended_file, unattended_content)


def _add_ppa_manual(ppa: PPA, suite: str):
    """Write a DEB822 sources entry for a PPA with a specific suite, replacing stale entries."""
    sources_file = f"/etc/apt/sources.list.d/kobuk-{ppa.team}-{ppa.name}.sources"
    keyring_path = f"/etc/apt/keyrings/kobuk-{ppa.team}-{ppa.name}.asc"

    _remove_stale_ppa_sources(ppa)

    _run(["sudo", "mkdir", "-p", "/etc/apt/keyrings"])
    _fetch_signing_key(ppa.signing_key, keyring_path)

    sources_content = (
        f"Types: deb\n"
        f"URIs: https://ppa.launchpadcontent.net/{ppa.team}/{ppa.name}/ubuntu/\n"
        f"Suites: {suite}\n"
        f"Components: main\n"
        f"Signed-By: {keyring_path}\n"
    )
    _write_system_file(sources_file, sources_content)


def _fetch_signing_key(fingerprint: str, dest: str):
    """Download a GPG signing key from keyserver.ubuntu.com, armored as served (apt accepts it)."""
    url = f"https://keyserver.ubuntu.com/pks/lookup" f"?op=get&search=0x{fingerprint}"
    print(f"  Fetching signing key {fingerprint[:16]}...")
    subprocess.run(
        ["sudo", "curl", "-fsSL", "-o", dest, url],
        check=True,
    )


def _remove_stale_ppa_sources(ppa: PPA):
    """Remove any existing apt sources entries for this PPA."""
    import glob as globmod

    patterns = [
        f"/etc/apt/sources.list.d/*{ppa.team}*{ppa.name}*",
    ]
    for pattern in patterns:
        for path in globmod.glob(pattern):
            print(f"  Removing stale PPA source: {path}")
            _run(["sudo", "rm", "-f", path])


def _write_system_file(path: str, content: str):
    """Write content to a root-owned system file via tee."""
    _run(
        ["sudo", "tee", path],
        input=content.encode(),
        stdout=subprocess.DEVNULL,
    )


def _add_kernel_apt_source(source: KernelAptSource):
    """Add a frozen APT suite that may satisfy only the profile's pinned kernel packages.

    The source is pinned at -1 and the named kernel packages at 1001 (they may downgrade the
    release's kernel). The snapshot.ubuntu.com suite uses the stock archive keyring.
    """
    print(f"  Adding pinned kernel source: {source.name} ({source.uri})")
    sources_content = (
        f"Types: deb\n"
        f"URIs: {source.uri}\n"
        f"Suites: {source.suites}\n"
        f"Components: {source.components}\n"
        f"Signed-By: {source.keyring}\n"
        # Snapshots do not always keep command-not-found data; only Packages is needed.
        f"Targets: Packages\n"
    )
    _write_system_file(
        f"/etc/apt/sources.list.d/{source.name}.sources", sources_content
    )

    host = urllib.parse.urlparse(source.uri).hostname or ""
    pin_content = (
        f"Package: *\n"
        f"Pin: origin {host}\n"
        f"Pin-Priority: -1\n"
        f"\n"
        f"Package: {' '.join(source.packages)}\n"
        f"Pin: origin {host}\n"
        f"Pin-Priority: 1001\n"
    )
    _write_system_file(f"/etc/apt/preferences.d/{source.name}-pin", pin_content)


def _get_kernel_version(kernel_package: str) -> str:
    """Resolve the concrete kernel version a package name selects.

    A pinned name (``linux-image-6.17.0-35-generic``) is parsed; a metapackage is resolved via
    ``apt show``.
    """
    pinned = re.match(r"linux-image-(\d+\.\d+\.\d+-\d+-\S+)", kernel_package)
    if pinned:
        return pinned.group(1)
    result = subprocess.run(
        ["apt", "show", kernel_package],
        capture_output=True,
        text=True,
    )
    match = re.search(
        r"Depends:.*linux-image-([^,\s]+)",
        result.stdout,
    )
    if not match:
        raise RuntimeError(
            f"Could not determine kernel version from {kernel_package}. "
            f"apt show output:\n{result.stdout}"
        )
    return match.group(1)


def _grub_set_kernel(kernel_version: str):
    """Set the given kernel as the default boot entry via grub-editenv.

    Without the Advanced options submenu (a flat kernel list) MID is empty and saved_entry is KID.
    """
    print(f"  Setting default kernel: {kernel_version}")
    grub_cfg = "/boot/grub/grub.cfg"

    # MID: awk '/Advanced options for Ubuntu/{print $(NF-1)}' | cut -d\' -f2
    mid_raw = subprocess.run(
        ["awk", "/Advanced options for Ubuntu/{print $(NF-1)}", grub_cfg],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    first_mid_line = mid_raw.split("\n", 1)[0] if mid_raw else ""
    if first_mid_line:
        mid = subprocess.run(
            ["cut", "-d'", "-f2"],
            input=first_mid_line,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    else:
        mid = ""

    # KID: awk "/with Linux $KERNELVER/"'{print $(NF-1)}' | cut -d\' -f2 | head -n1
    kid_raw = subprocess.run(
        ["awk", f"/with Linux {kernel_version}/{{print $(NF-1)}}", grub_cfg],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    first_kid_line = kid_raw.split("\n", 1)[0] if kid_raw else ""
    if not first_kid_line:
        raise RuntimeError(
            f"Could not find kernel {kernel_version} in grub.cfg menu entries"
        )
    kid = subprocess.run(
        ["cut", "-d'", "-f2"],
        input=first_kid_line,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if not kid:
        raise RuntimeError(f"Could not parse grub menu id for kernel {kernel_version}")

    saved_entry = f"{mid}>{kid}" if mid else kid

    grub_default_cfg = "/etc/default/grub.d/99-tdx-kernel.cfg"
    _write_system_file(
        grub_default_cfg,
        "GRUB_DEFAULT=saved\nGRUB_SAVEDEFAULT=true\n",
    )
    _run(
        [
            "sudo",
            "grub-editenv",
            "/boot/grub/grubenv",
            "set",
            f"saved_entry={saved_entry}",
        ],
    )
    _run(["sudo", "update-grub"])


def _grub_update_cmdline(additions: list[str], reinstall_bootloader: bool = True):
    """Append parameters to GRUB_CMDLINE_LINUX if not already present.

    ``update-grub`` applies the change; ``reinstall_bootloader`` also refreshes the on-disk
    bootloader with ``grub-install --no-nvram``.
    """
    grub_file = "/etc/default/grub"
    with open(grub_file, "r") as f:
        content = f.read()

    modified = False
    for param in additions:
        if param in content:
            print(f"  GRUB cmdline already contains '{param}', skipping")
            continue
        print(f"  Adding '{param}' to GRUB cmdline")
        content = re.sub(
            r'(GRUB_CMDLINE_LINUX="[^"]*)',
            rf"\1 {param}",
            content,
        )
        modified = True

    if modified:
        _write_system_file(grub_file, content)
        _run(["sudo", "update-grub"])
        if reinstall_bootloader:
            # --no-nvram keeps EFI boot order. Best-effort: update-grub already applied the cmdline,
            # and grub-install fails where it cannot detect a device (builder VM, legacy BIOS).
            rc = subprocess.run(["sudo", "grub-install", "--no-nvram"]).returncode
            if rc != 0:
                print(
                    f"  Warning: grub-install --no-nvram failed (rc={rc}); the kernel cmdline was "
                    f"applied via update-grub. Skipping bootloader reinstall (no install device / "
                    f"legacy BIOS / image build)."
                )


_BLACKWELL_HGX_GPU_IDS = ("10de:2901", "10de:3182")  # B200, B300


def _detect_blackwell_hgx_gpus() -> bool:
    """Return True if any B200/B300 GPUs are present on this host."""
    try:
        output = subprocess.run(
            ["lspci", "-Dnn"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        return any(
            gpu_id in line
            for line in output.stdout.splitlines()
            for gpu_id in _BLACKWELL_HGX_GPU_IDS
        )
    except (subprocess.TimeoutExpired, OSError):
        return False


def _fm_config_value(text: str, key: str, value: str) -> str:
    """Set ``key=value`` in an FM ``KEY=VALUE`` config, replacing or appending the key."""

    pattern = rf"^{re.escape(key)}\s*=.*$"
    if re.search(pattern, text, flags=re.MULTILINE):
        return re.sub(pattern, f"{key}={value}", text, flags=re.MULTILINE)
    return text.rstrip() + f"\n{key}={value}\n"


def _configure_partitioned_fabric_manager() -> None:
    """Shared NVSwitch mode on root-owned Unix sockets (FM p.30-38, p.67-68).

    The FM API, FM's internal IPC and the FM<->NVLSM channel move off TCP onto sockets in a
    directory tmpfiles.d keeps root-owned 0700. Both config files are required.
    """

    for path in (FM_CONFIG_PATH, NVLSM_CONFIG_PATH):
        if not os.path.exists(path):
            raise RuntimeError(
                f"{path} is missing; a partitioned L0 cannot configure Shared NVSwitch mode"
            )
    with open(FM_CONFIG_PATH) as handle:
        original = handle.read()
    updated = original
    for key, value in (
        ("FABRIC_MODE", "1"),
        ("FM_CMD_UNIX_SOCKET_PATH", FM_CMD_UNIX_SOCKET_PATH),
        ("UNIX_SOCKET_PATH", FM_UNIX_SOCKET_PATH),
        ("FM_SM_IPC_INTERFACE", FM_SM_IPC_SOCKET_PATH),
    ):
        updated = _fm_config_value(updated, key, value)
    if updated != original:
        _write_system_file(FM_CONFIG_PATH, updated)
    print(f"  ✓ {FM_CONFIG_PATH}: Shared NVSwitch mode on root-owned Unix sockets")
    with open(NVLSM_CONFIG_PATH) as handle:
        original = handle.read()
    line = f"plugin_options grpc_mgr --grpc_server_address unix:{FM_SM_IPC_SOCKET_PATH}"
    pattern = r"^\s*plugin_options\s+grpc_mgr\b.*$"
    if re.search(pattern, original, flags=re.MULTILINE):
        updated = re.sub(pattern, line, original, flags=re.MULTILINE)
    else:
        updated = original.rstrip() + f"\n{line}\n"
    if updated != original:
        _write_system_file(NVLSM_CONFIG_PATH, updated)
    print(f"  ✓ {NVLSM_CONFIG_PATH}: grpc_mgr plug-in on the FM<->NVLSM socket")
    _write_system_file(
        FM_SOCKET_TMPFILES_PATH, f"d {FM_SOCKET_DIRECTORY} 0700 root root -\n"
    )


_FM_DEFINE_RE = re.compile(r"^\s*#\s*define\s+(\w+)\s+(.+?)\s*$", re.MULTILINE)
_FM_ENUM_RE = re.compile(r"^\s*(FM_ST_[A-Z0-9_]+)\s*=\s*(-?\d+)\s*,?", re.MULTILINE)


def check_fm_sdk_header(header_directory: str | None = None) -> None:
    """Require the in-tree FM client's SDK values to equal the pinned SDK header's.

    A difference or a missing header aborts the host image build.
    """

    from chutes.guest.gpu import fabric_partitions as fm

    path = os.path.join(
        header_directory or FM_SDK_HEADER_DIRECTORY, FM_SDK_TYPES_HEADER
    )
    try:
        with open(path, encoding="utf-8") as handle:
            text = handle.read()
    except OSError as exc:
        raise RuntimeError(f"the pinned FM SDK header {path} is missing") from exc
    defines = {name: body for name, body in _FM_DEFINE_RE.findall(text)}
    enum = {name: int(value) for name, value in _FM_ENUM_RE.findall(text)}
    mismatches: dict[str, tuple] = {}
    for name, value in fm.FM_HEADER_DEFINES.items():
        match = re.fullmatch(r"\(?\s*(-?\d+)\s*\)?", defines.get(name, ""))
        if match is None or int(match.group(1)) != value:
            mismatches[name] = (value, defines.get(name))
    for name, value in fm.FM_RETURN_CODES.items():
        if enum.get(name) != value:
            mismatches[name] = (value, enum.get(name))
    macro = re.search(
        r"#\s*define\s+MAKE_FM_PARAM_VERSION\s*\(\s*(\w+)\s*,\s*(\w+)\s*\)\s*(.+)",
        text,
    )
    if (
        macro is None
        or not re.search(rf"sizeof\s*\(\s*{macro.group(1)}\s*\)", macro.group(3))
        or not re.search(
            rf"\(?\s*{macro.group(2)}\s*\)?\s*<<\s*{fm.FM_PARAM_VERSION_SHIFT}(?![0-9])",
            macro.group(3),
        )
    ):
        mismatches["MAKE_FM_PARAM_VERSION"] = (
            fm.FM_PARAM_VERSION_SHIFT,
            macro.group(0) if macro else None,
        )
    for alias, expected in fm.FM_PARAM_VERSION_MACROS.items():
        body, seen = defines.get(alias), set()
        while body is not None and re.fullmatch(r"\w+", body) and body not in seen:
            seen.add(body)
            body = defines.get(body)
        call = re.fullmatch(
            r"MAKE_FM_PARAM_VERSION\s*\(\s*(\w+)\s*,\s*(\d+)\s*\)", body or ""
        )
        if call is None or (call.group(1), int(call.group(2))) != tuple(expected):
            mismatches[alias] = (tuple(expected), body)
    if mismatches:
        raise RuntimeError(
            f"the FM SDK header {path} disagrees with the in-tree FM client: {mismatches}"
        )
    print(f"  ✓ {path}: the in-tree FM client's SDK values match the pinned header")


def _setup_host_fabric_manager(
    *,
    required: bool = False,
    activate_runtime: bool = True,
    fabric_tenancy: str | None = None,
):
    """Install and configure Fabric Manager for B200/B300 HGX hosts.

    Blackwell NVSwitches are not PCIe devices: FM manages them through the host's ConnectX-7
    bridge PFs. An ``spt`` image always takes the no-FM branch (which only disables
    nvidia-persistenced) and a ``partitioned`` image adds the FM SDK; otherwise the profile and
    GPU detection choose.
    """
    if fabric_tenancy not in (None, "spt", "partitioned"):
        raise ValueError(f"unknown fabric tenancy {fabric_tenancy!r}")
    if fabric_tenancy == "spt" or (
        fabric_tenancy is None and not required and not _detect_blackwell_hgx_gpus()
    ):
        # nvidia-persistenced loads the nvidia module past the blacklist, leaving CC-on GPUs on a
        # failed driver; keep it off unless the profile needs Fabric Manager.
        _run(["systemctl", "disable", "nvidia-persistenced.service"])
        if activate_runtime:
            subprocess.run(
                ["systemctl", "stop", "nvidia-persistenced.service"],
                check=False,
            )
            # Dependents first: nvidia_uvm alone keeps the base module pinned.
            for module in ("nvidia_uvm", "nvidia_drm", "nvidia_modeset", "nvidia"):
                subprocess.run(["rmmod", module], check=False)
        print(
            "  spt L0 — host nvidia-persistenced disabled; no Fabric Manager stack"
            if fabric_tenancy == "spt"
            else "  No B200/B300 GPUs detected — host nvidia-persistenced disabled; "
            "skipping Fabric Manager setup"
        )
        return

    print("  Installing profile-required B200/B300 host Fabric Manager stack...")

    # FM reaches the CX7 bridge PFs through ib_umad, so it loads before fabricmanager.
    ib_umad_conf = "/etc/modules-load.d/ib_umad.conf"
    ib_umad_content = (
        "# Required for B200/B300 Fabric Manager CX7 bridge communication\nib_umad\n"
    )
    already_current = False
    if os.path.exists(ib_umad_conf):
        with open(ib_umad_conf) as f:
            if f.read() == ib_umad_content:
                print(f"  {ib_umad_conf} already up to date")
                already_current = True
    if not already_current:
        _write_system_file(ib_umad_conf, ib_umad_content)
        print(f"  ✓ {ib_umad_conf} written")

    if activate_runtime:
        _run(["modprobe", "ib_umad"])

    # The version-pinned FM package: the metapackage pulls the newest FM, which may not match the
    # guest driver.
    fm_pkg = f"nvidia-fabricmanager-{FM_DRIVER_BRANCH}"
    fm_pkg_pinned = f"{fm_pkg}={FM_PKG_VERSION}"

    # A mismatched installed FM would make apt fail with Conflicts; the operator removes it.
    try:
        dpkg_out = subprocess.run(
            ["dpkg-query", "-W", "-f", "${db:Status-Abbrev} ${Package}\n"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        stale_fm = [
            line.split()[1]
            for line in dpkg_out.stdout.splitlines()
            if line.startswith("ii")
            and line.split()[1].startswith("nvidia-fabricmanager")
            and line.split()[1] != fm_pkg
        ]
        if stale_fm:
            raise RuntimeError(
                f"Mismatched Fabric Manager package(s) installed: {', '.join(stale_fm)}\n"
                f"Required: {fm_pkg_pinned}\n"
                f"Please remove the old package(s) first:\n"
                f"  sudo apt remove -y {' '.join(stale_fm)}\n"
                f"Then re-run setup."
            )
    except (subprocess.TimeoutExpired, OSError, IndexError):
        pass

    # Exact version, as the guest role pins its NVIDIA packages.
    _run(
        [
            "apt",
            "install",
            "--yes",
            "--allow-downgrades",
            fm_pkg_pinned,
            f"nvlsm={NVLSM_PKG_VERSION}",
            *(
                (f"{FM_SDK_PACKAGE}={FM_PKG_VERSION}",)
                if fabric_tenancy == "partitioned"
                else ()
            ),
            *GPU_HOST_PACKAGES,
        ]
    )
    print(f"  ✓ Fabric Manager {FM_PKG_VERSION} installed")
    if fabric_tenancy == "partitioned":
        check_fm_sdk_header()

    # Blackwell multi-GPU passthrough in CC mode needs PARTITION_RAIL_POLICY=symmetric (the default
    # greedy disables CC).
    fm_cfg = "/usr/share/nvidia/nvswitch/fabricmanager.cfg"
    if os.path.exists(fm_cfg):
        with open(fm_cfg) as f:
            original = f.read()
        updated = re.sub(
            r"^PARTITION_RAIL_POLICY\s*=.*$",
            "PARTITION_RAIL_POLICY=symmetric",
            original,
            flags=re.MULTILINE,
        )
        if "PARTITION_RAIL_POLICY" not in original:
            updated = original.rstrip() + "\nPARTITION_RAIL_POLICY=symmetric\n"
        if updated != original:
            _write_system_file(fm_cfg, updated)
            print(f"  ✓ {fm_cfg}: PARTITION_RAIL_POLICY set to symmetric")
        else:
            print(f"  {fm_cfg}: PARTITION_RAIL_POLICY already configured")
    else:
        print(
            f"  Warning: {fm_cfg} not found after install — FM may not be configured correctly"
        )
    if fabric_tenancy == "partitioned":
        _configure_partitioned_fabric_manager()
        if activate_runtime:
            _run(["systemd-tmpfiles", "--create", FM_SOCKET_TMPFILES_PATH])

    _run(["systemctl", "enable", "nvidia-fabricmanager"])
    nvlsm_available = (
        subprocess.run(
            ["systemctl", "list-unit-files", "nvlsm.service", "--no-legend"],
            check=False,
            capture_output=True,
            text=True,
        ).returncode
        == 0
    )
    if nvlsm_available:
        _run(["systemctl", "enable", "nvlsm"])
    if not activate_runtime:
        print(
            "  Fabric Manager/NVLSM packaged and enabled; runtime activation deferred "
            "until the GPU target host boots"
        )
        return

    already_running = (
        subprocess.run(
            ["systemctl", "is-active", "--quiet", "nvidia-fabricmanager"],
            check=False,
        ).returncode
        == 0
    )

    if already_running:
        print(
            "  nvidia-fabricmanager.service already running — restarting to pick up config changes"
        )
        _run(["systemctl", "restart", "nvidia-fabricmanager"])
    else:
        _run(["systemctl", "start", "nvidia-fabricmanager"])
    if nvlsm_available:
        _run(["systemctl", "restart", "nvlsm"])
    _run(["systemctl", "is-active", "--quiet", "nvidia-fabricmanager"])
    if nvlsm_available:
        _run(["systemctl", "is-active", "--quiet", "nvlsm"])
    print("  ✓ nvidia-fabricmanager.service enabled and running")


def _blacklist_gpu_drivers():
    """Blacklist nouveau and nvidia kernel modules on the host; GPUs bind to vfio-pci at launch.

    Includes ``nova_core`` (recent kernels), which would claim a GPU re-enumerated by the CC-mode
    reset.
    """
    blacklist_path = "/etc/modprobe.d/blacklist-gpu-host.conf"
    blacklist_content = (
        "# GPU drivers must not load on VFIO passthrough hosts.\n"
        "# GPUs are configured via nvidia-gpu-tools and bound to vfio-pci at launch.\n"
        "blacklist nouveau\n"
        "blacklist nova_core\n"
        "blacklist nvidiafb\n"
        "blacklist nvidia\n"
        "blacklist nvidia_drm\n"
        "blacklist nvidia_modeset\n"
        "blacklist nvidia_uvm\n"
        "options nouveau modeset=0\n"
        # A passed-through Blackwell RTX device that vfio-pci puts in D3 while idle resets the
        # host (HPE servers).
        "options vfio-pci disable_idle_d3=1\n"
    )
    already_current = False
    if os.path.exists(blacklist_path):
        with open(blacklist_path, "r") as f:
            if f.read() == blacklist_content:
                print(f"  {blacklist_path} already up to date")
                already_current = True

    if not already_current:
        _write_system_file(blacklist_path, blacklist_content)
        _run(["sudo", "update-initramfs", "-u"])
        print(f"  ✓ GPU driver blacklist installed ({blacklist_path})")

    # Unload auto-loaded GPU drivers now (best effort); the per-device unbind at launch covers the
    # rest.
    result = subprocess.run(
        ["lsmod"],
        capture_output=True,
        text=True,
    )
    loaded = {line.split()[0] for line in result.stdout.splitlines()[1:]}
    for mod in ("nouveau", "nova_core", "nvidiafb"):
        if mod in loaded:
            print(f"  Unloading {mod} module (currently loaded)...")
            subprocess.run(["sudo", "rmmod", mod], check=False)
            print(f"  ✓ {mod} unloaded")


def _configure_qcnl(conf_path: str = "/etc/sgx_default_qcnl.conf"):
    """Set QCNL's use_secure_cert to false so QGS reaches the local self-signed PCCS.

    The file allows comments and trailing commas, so it is patched by regex, not parsed.
    """
    import re as _re

    if not os.path.exists(conf_path):
        print(f"  {conf_path} not found — QCNL not installed yet, skipping")
        return

    with open(conf_path) as f:
        original = f.read()

    updated = _re.sub(
        r'"use_secure_cert"\s*:\s*true',
        '"use_secure_cert": false',
        original,
    )

    if updated == original:
        print(f"  {conf_path} already has use_secure_cert=false")
        return

    print(f"  Patching {conf_path}: use_secure_cert → false")
    _write_system_file(conf_path, updated)


def _configure_qgs_socket(conf_path: str = "/etc/qgs.conf", *, restart: bool = True):
    """Keep QGS on its Unix socket file (its default, mode 0660): QEMU asks there for the guests' quotes.

    With a port it would listen on vsock, where every guest with a vsock device could reach it.
    ``restart=False`` (a locked image build) leaves qgsd stopped, so no PCCS database is created in
    the build VM.
    """
    import re as _re

    if not os.path.exists(conf_path):
        print(f"  {conf_path} not found — QGS not installed yet, skipping")
        return

    with open(conf_path) as f:
        original = f.read()

    updated = _re.sub(r"^\s*(port\s*=.*)$", r"#\1", original, flags=_re.MULTILINE)

    if updated == original:
        print(f"  {conf_path} names no port: QGS uses its socket file")
        return

    print(f"  Configuring {conf_path}: no vsock port, QGS uses its socket file")
    _write_system_file(conf_path, updated)
    if restart:
        _run(["sudo", "systemctl", "restart", "qgsd"])
    else:
        print("  locked image build: qgsd is not restarted (it starts on the L0 host)")


def _add_user_to_kvm():
    """Add the invoking (non-root) user to the kvm group."""
    user = os.environ.get("SUDO_USER") or os.environ.get("USER")
    if not user or user == "root":
        print("  Skipping kvm group (running as root with no SUDO_USER)")
        return
    print(f"  Adding {user} to kvm group")
    _run(["sudo", "usermod", "-aG", "kvm", user])


def _ensure_pccs_node_modules(
    pccs_dir: str = "/opt/intel/sgx-dcap-pccs", *, locked: "LockedBuild | None" = None
):
    """Run npm install in the PCCS directory when node_modules are absent.

    sgx-dcap-pccs runs it only during interactive debconf. In lock mode npm installs Intel's
    lockfile from the lock's registry, and each prebuilt binary the lockfile does not cover
    (sqlite3) comes from its staged, digest-checked tarball.
    """
    node_modules = os.path.join(pccs_dir, "node_modules")
    if os.path.isdir(node_modules):
        print(f"  {pccs_dir}/node_modules already present, skipping npm install")
        return

    package_json = os.path.join(pccs_dir, "package.json")
    if not os.path.exists(package_json):
        print(
            f"  {pccs_dir}/package.json not found — sgx-dcap-pccs not installed, skipping"
        )
        return

    print(f"  node_modules missing in {pccs_dir}, running npm install...")
    if locked is None:
        _run(["npm", "install", "--prefer-offline"], cwd=pccs_dir)
    else:
        _locked_npm_install(locked, pccs_dir)
    print("  ✓ PCCS node_modules installed")


def _snp_gpu_machine_type(qemu_package_version: str | None) -> str:
    """The versioned q35 machine of the SNP host's pinned distro QEMU (``pc-q35-N.M``)."""

    match = re.fullmatch(
        r"(?:[0-9]+:)?([0-9]+)\.([0-9]+)\.[0-9].*", qemu_package_version or ""
    )
    if match is None:
        raise ValueError("SEV-SNP host QEMU package version names no machine type")
    return f"pc-q35-{match.group(1)}.{match.group(2)}"


def _gpu_profile_document(profile: HostProfile, profile_id: str) -> dict:
    """Resolve a target-specific platform profile or a whole-fabric GPU profile."""

    from chutes.guest.gpu_tdx_profiles import (
        load_gpu_platform_profile_contract,
        load_gpu_tdx_launch_contract,
    )
    from chutes.guest.tdx_profiles import load_tdx_launch_contract_for_release

    if profile.tee_type == "sev-snp":
        # Only an active profile of the SEV-SNP platform document (no whole-fabric fallback).
        from chutes.guest.gpu_launch import PLATFORM_SNP_QEMU_CPU
        from chutes.guest.gpu_tdx_profiles import (
            load_gpu_platform_profile_contract_for_tee,
        )

        snp_contract = load_gpu_platform_profile_contract_for_tee("sev-snp")
        snp_profile = next(
            (
                item
                for item in snp_contract.profiles
                if item.profile_id == profile_id and item.status == "active"
            ),
            None,
        )
        if snp_profile is None:
            raise ValueError(
                f"GPU profile {profile_id} is not an ACTIVE profile of the SEV-SNP "
                "platform document; an SEV-SNP GPU L0 has no whole-fabric fallback"
            )
        return {
            "id": snp_profile.profile_id,
            "tee_type": "sev-snp",
            "platform_profile_contract_sha256": snp_contract.digest_sha256,
            "qemu": {
                "distribution": f"ubuntu:{profile.name}",
                "binary": "qemu-system-x86_64",
                "binary_sha256": profile.qemu_binary_sha256,
                "package": "qemu-system-x86",
                "package_version": profile.qemu_package_version,
                "machine_type": _snp_gpu_machine_type(profile.qemu_package_version),
                "cpu": PLATFORM_SNP_QEMU_CPU,
            },
            "policy": _profile_policy(False, snp_profile),
        }

    platform_contract = load_gpu_platform_profile_contract()
    platform_profile = next(
        (
            item
            for item in platform_contract.profiles
            if item.profile_id == profile_id and item.status == "active"
        ),
        None,
    )
    if platform_profile is None:
        return load_gpu_tdx_launch_contract().by_id(profile_id).document

    # A platform GPU profile launches with its host release's QEMU.
    launch_contract = load_tdx_launch_contract_for_release(profile.name)
    expected_qemu = (
        f"{launch_contract.qemu_package}={launch_contract.qemu_package_version}"
    )
    if expected_qemu not in profile.packages:
        raise ValueError(
            f"GPU platform profile {profile_id} requires exact host package "
            f"{expected_qemu}, not Ubuntu {profile.name}"
        )
    return {
        "id": platform_profile.profile_id,
        "platform_profile_contract_sha256": platform_contract.digest_sha256,
        "qemu": {
            "distribution": f"ubuntu:{profile.name}",
            "binary": "qemu-system-x86_64",
            "binary_sha256": launch_contract.qemu_binary_sha256,
            "package": launch_contract.qemu_package,
            "package_version": launch_contract.qemu_package_version,
            "machine_type": launch_contract.machine_type,
            "cpu": launch_contract.cpu,
            "predictor_cpu": launch_contract.predictor_cpu,
        },
        "policy": _profile_policy(
            platform_profile.fabric_manager_required, platform_profile
        ),
    }


def _profile_policy(fabric_manager_required: bool, platform_profile) -> dict:
    """The profile document's policy; ``fabric_tenancy`` only when the profile has one."""

    policy: dict = {"fabric_manager_required": fabric_manager_required}
    tenancy = getattr(platform_profile, "fabric_tenancy", None)
    if tenancy is not None:
        policy["fabric_tenancy"] = tenancy
    return policy


def _is_fabric_manager_package(spec: str) -> bool:
    name = spec.split("=", 1)[0]
    return name.startswith("nvidia-fabricmanager") or name == "nvlsm"


def gpu_l0_package_specs(
    profile: HostProfile,
    profile_id: str,
) -> tuple[dict, tuple[str, ...]]:
    """Return the explicit GPU profile and exact/non-floating host package request."""

    gpu_profile = _gpu_profile_document(profile, profile_id)
    expected_distribution = f"ubuntu:{profile.name}"
    if gpu_profile["qemu"]["distribution"] != expected_distribution:
        raise ValueError(
            f"GPU profile {profile_id} requires "
            f"{gpu_profile['qemu']['distribution']}, not {expected_distribution}"
        )
    fabric_manager_required = gpu_profile["policy"]["fabric_manager_required"]
    if not isinstance(fabric_manager_required, bool):
        raise ValueError("GPU L0 profile Fabric Manager policy must be boolean")
    profile_packages = [
        package
        for package in profile.packages
        if package.split("=", 1)[0] != gpu_profile["qemu"]["package"]
    ]
    profile_packages.append(
        f"{gpu_profile['qemu']['package']}={gpu_profile['qemu']['package_version']}"
    )
    tenancy = gpu_profile["policy"].get("fabric_tenancy")
    if fabric_manager_required:
        profile_packages.extend(
            (
                f"nvidia-fabricmanager-{FM_DRIVER_BRANCH}={FM_PKG_VERSION}",
                f"nvlsm={NVLSM_PKG_VERSION}",
            )
        )
        if tenancy == "partitioned":
            profile_packages.append(f"{FM_SDK_PACKAGE}={FM_PKG_VERSION}")
    profile_packages.extend(GPU_HOST_PACKAGES)
    if tenancy == "spt" and any(
        _is_fabric_manager_package(item) for item in profile_packages
    ):
        raise ValueError(
            f"GPU profile {profile_id} is spt: its L0 installs no Fabric Manager or "
            "NVLSM package"
        )
    return gpu_profile, tuple(profile_packages)


def require_same_gpu_l0_packages(
    profile: HostProfile, profile_id: str, others: tuple[str, ...]
) -> None:
    """One host image for several GPU layouts: they must need the same packages, QEMU and firmware."""

    def needs(item: str) -> tuple:
        document, packages = gpu_l0_package_specs(profile, item)
        return (
            sorted(packages),
            document["qemu"],
            document["policy"]["fabric_manager_required"],
            document.get("platform_profile_contract_sha256"),
        )

    expected = needs(profile_id)
    for other in others:
        if needs(other) != expected:
            raise ValueError(
                f"GPU profiles {profile_id} and {other} need different host packages and "
                "cannot share one host image"
            )


def _install_launch_artifact(source: str, kind: str, digest: str, filename: str) -> str:
    if not os.path.isfile(source) or _sha256_file(source) != digest:
        raise RuntimeError(
            f"{kind} source {source} does not match required sha256 {digest}"
        )
    directory = f"/opt/chutes/launch-contracts/{kind}/{digest}"
    destination = os.path.join(directory, filename)
    os.makedirs(directory, mode=0o755, exist_ok=True)
    if not os.path.isfile(destination) or _sha256_file(destination) != digest:
        temporary = destination + ".tmp"
        shutil.copyfile(source, temporary)
        os.chmod(temporary, 0o755 if kind == "qemu" else 0o644)
        os.replace(temporary, destination)
    if _sha256_file(destination) != digest:
        raise RuntimeError(f"installed {kind} artifact failed post-copy verification")
    return destination


def _package_cpu_l0_launch_contracts(release: str) -> None:
    """The chute, storage and metadata roles of a CPU L0 share one exact QEMU and firmware."""
    from pathlib import Path

    from chutes.guest.tdx_profiles import (
        load_tdx_launch_contract,
        load_tdx_launch_contract_for_release,
        require_firmware_digest,
    )

    contract = load_tdx_launch_contract_for_release(release)
    binary = shutil.which("qemu-system-x86_64")
    if binary is None:
        raise RuntimeError("CPU L0 contract QEMU is missing")
    qemu = _install_launch_artifact(
        binary, "qemu", contract.qemu_binary_sha256, "qemu-system-x86_64"
    )
    source = Path(_snp_firmware_dir()) / "OVMF.inteltdx.fd"
    firmware_sha = require_firmware_digest(contract, source)
    firmware = _install_launch_artifact(
        str(source), "firmware", firmware_sha, "OVMF.inteltdx.fd"
    )
    role = {
        "qemu_binary": qemu,
        "qemu_binary_sha256": contract.qemu_binary_sha256,
        "qemu_package": contract.qemu_package,
        "qemu_package_version": contract.qemu_package_version,
        "machine_type": contract.machine_type,
        "firmware": firmware,
        "firmware_sha256": firmware_sha,
    }
    manifest = {
        "schema": "chutes.l0-launch-artifacts",
        "version": 1,
        "roles": {"chute": role, "storage": role, "metadata": role},
    }
    os.makedirs("/etc/chutes", exist_ok=True)
    temporary = "/etc/chutes/l0-launch-artifacts.json.tmp"
    with open(temporary, "w", encoding="ascii") as handle:
        json.dump(
            manifest, handle, sort_keys=True, separators=(",", ":"), ensure_ascii=True
        )
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.chmod(temporary, 0o644)
    os.replace(temporary, "/etc/chutes/l0-launch-artifacts.json")


def _write_gpu_l0_launch_artifacts(manifest: dict) -> None:
    os.makedirs("/etc/chutes", mode=0o755, exist_ok=True)
    temporary = "/etc/chutes/l0-launch-artifacts.json.tmp"
    with open(temporary, "w", encoding="ascii") as output:
        json.dump(manifest, output, sort_keys=True, separators=(",", ":"))
        output.write("\n")
        output.flush()
        os.fsync(output.fileno())
    os.chmod(temporary, 0o644)
    os.replace(temporary, "/etc/chutes/l0-launch-artifacts.json")


def _pinned_firmware_digest(filename: str) -> str:
    """The committed sha256 pin of one SEV-SNP firmware; an undeclared pin refuses by name."""

    digest = (
        Path(_snp_firmware_dir(), f"{filename}.sha256")
        .read_text(encoding="ascii")
        .strip()
    )
    if digest == SNP_FIRMWARE_PIN_NOT_DECLARED:
        raise RuntimeError(
            f"SEV-SNP firmware pin firmware/{filename}.sha256 is not-declared: {filename} "
            "is declared only by the firmware build step; no launch contract is packaged"
        )
    return digest


def _package_gpu_l0_launch_contracts(
    gpu_profile: dict,
    *,
    storage_qemu_binary: str | None,
    storage_tdvf: str | None,
    gpu_tdvf: str | None,
) -> None:
    """Install the exact QEMU and firmware bytes of a GPU L0's two launch roles.

    The roles are the GPU guest and the storage sibling (the storage guest beside the GPU guests);
    ``/etc/chutes/l0-launch-artifacts.json`` records them.
    """

    from pathlib import Path

    from chutes.guest.tdx_profiles import (
        load_tdx_launch_contract,
        require_firmware_digest,
    )

    if gpu_profile.get("tee_type") == "sev-snp":
        # One distro QEMU for both roles; the storage sibling takes the CPU SNP firmware.
        if storage_qemu_binary or storage_tdvf or gpu_tdvf:
            raise ValueError(
                "SEV-SNP GPU L0 roles use the L0's one QEMU and the two committed "
                "firmwares; TDX role inputs are refused"
            )
        installed_qemu = shutil.which(gpu_profile["qemu"]["binary"])
        if installed_qemu is None:
            raise RuntimeError("selected GPU profile QEMU binary is unavailable")
        qemu_sha = gpu_profile["qemu"]["binary_sha256"]
        qemu_path = _install_launch_artifact(
            installed_qemu, "qemu", qemu_sha, "qemu-system-x86_64"
        )
        firmware_dir = _snp_firmware_dir()
        installed = {}
        for filename in ("OVMF.amdsev.fd", "OVMF.amdsev.1g.fd"):
            digest = _pinned_firmware_digest(filename)
            installed[filename] = (
                _install_launch_artifact(
                    os.path.join(firmware_dir, filename), "firmware", digest, filename
                ),
                digest,
            )
        qemu_identity = {
            "qemu_binary": qemu_path,
            "qemu_binary_sha256": qemu_sha,
            "qemu_package": gpu_profile["qemu"]["package"],
            "qemu_package_version": gpu_profile["qemu"]["package_version"],
            "machine_type": gpu_profile["qemu"]["machine_type"],
        }
        storage_path, storage_sha = installed["OVMF.amdsev.fd"]
        gpu_path, gpu_sha = installed["OVMF.amdsev.1g.fd"]
        _write_gpu_l0_launch_artifacts(
            {
                "schema": "chutes.l0-launch-artifacts",
                "version": 1,
                "gpu_admin_tools": authorized_gpu_admin_wheel(),
                "roles": {
                    "storage": {
                        **qemu_identity,
                        "firmware": storage_path,
                        "firmware_sha256": storage_sha,
                    },
                    "gpu": {
                        "profile_id": gpu_profile["id"],
                        "qemu_distribution": gpu_profile["qemu"]["distribution"],
                        **qemu_identity,
                        "cpu": gpu_profile["qemu"]["cpu"],
                        "firmware": gpu_path,
                        "firmware_filename": "OVMF.amdsev.1g.fd",
                        "firmware_sha256": gpu_sha,
                    },
                },
            }
        )
        return

    installed_qemu = shutil.which(gpu_profile["qemu"]["binary"])
    if installed_qemu is None:
        raise RuntimeError("selected GPU profile QEMU binary is unavailable")
    gpu_qemu_sha = _sha256_file(installed_qemu)
    expected_gpu_qemu_sha = gpu_profile["qemu"].get("binary_sha256")
    if expected_gpu_qemu_sha is not None and gpu_qemu_sha != expected_gpu_qemu_sha:
        raise RuntimeError(
            "selected GPU platform profile QEMU bytes differ from the exact "
            "CPU-TDX launch contract"
        )
    # The storage role is measured against the CPU/storage contract whatever the host release.
    # Where the host QEMU differs, the caller supplies the storage binary or the role is recorded
    # as omitted; host QEMU bytes never stand in for it.
    storage_contract = load_tdx_launch_contract()
    storage_role_omitted = None
    if (
        storage_qemu_binary is None
        and gpu_qemu_sha != storage_contract.qemu_binary_sha256
    ):
        requirement = (
            "--storage-qemu-binary must name the exact storage contract binary "
            f"(sha256 {storage_contract.qemu_binary_sha256}, "
            f"{storage_contract.qemu_package}={storage_contract.qemu_package_version})"
        )
        if (
            "platform_profile_contract_sha256" not in gpu_profile
            or storage_tdvf is not None
        ):
            raise RuntimeError(
                "selected GPU profile uses a different QEMU than active CPU/storage; "
                + requirement
            )
        storage_role_omitted = {
            "reason": (
                "host QEMU is not the CPU/storage contract binary and no "
                "--storage-qemu-binary was supplied; a platform profile launches "
                "no storage sibling, so no storage role is packaged"
            ),
            "host_qemu_binary_sha256": gpu_qemu_sha,
            "required_qemu_binary_sha256": storage_contract.qemu_binary_sha256,
            "required_qemu_package": storage_contract.qemu_package,
            "required_qemu_package_version": storage_contract.qemu_package_version,
            "required_machine_type": storage_contract.machine_type,
        }
        print(
            "  NOTE: no storage role packaged for this GPU L0 "
            f"({storage_role_omitted['reason']}; {requirement} to package one)"
        )
    gpu_qemu_path = _install_launch_artifact(
        installed_qemu,
        "qemu",
        gpu_qemu_sha,
        "qemu-system-x86_64",
    )
    default_firmware = os.path.join(_snp_firmware_dir(), "OVMF.inteltdx.fd")
    gpu_firmware_source = gpu_tdvf or default_firmware
    storage_role = None
    if storage_role_omitted is None:
        storage_qemu_path = _install_launch_artifact(
            storage_qemu_binary or installed_qemu,
            "qemu",
            storage_contract.qemu_binary_sha256,
            "qemu-system-x86_64",
        )
        storage_firmware_source = storage_tdvf or default_firmware
        storage_firmware_sha = require_firmware_digest(
            storage_contract, Path(storage_firmware_source)
        )
        storage_firmware_path = _install_launch_artifact(
            storage_firmware_source,
            "firmware",
            storage_firmware_sha,
            "OVMF.inteltdx.fd",
        )
        storage_role = {
            "qemu_binary": storage_qemu_path,
            "qemu_binary_sha256": storage_contract.qemu_binary_sha256,
            "qemu_package": storage_contract.qemu_package,
            "qemu_package_version": storage_contract.qemu_package_version,
            "machine_type": storage_contract.machine_type,
            "firmware": storage_firmware_path,
            "firmware_sha256": storage_firmware_sha,
        }
    gpu_firmware_sha = require_firmware_digest(
        storage_contract, Path(gpu_firmware_source)
    )
    gpu_firmware_path = _install_launch_artifact(
        gpu_firmware_source,
        "firmware",
        gpu_firmware_sha,
        "OVMF.inteltdx.fd",
    )
    accepted_gpu_admin_wheel = authorized_gpu_admin_wheel()
    manifest = {
        "schema": "chutes.l0-launch-artifacts",
        "version": 1,
        "gpu_admin_tools": accepted_gpu_admin_wheel,
        "roles": {
            "storage": storage_role,
            "gpu": {
                "profile_id": gpu_profile["id"],
                "qemu_distribution": gpu_profile["qemu"]["distribution"],
                "qemu_binary": gpu_qemu_path,
                "qemu_binary_sha256": gpu_qemu_sha,
                "qemu_package": gpu_profile["qemu"]["package"],
                "qemu_package_version": gpu_profile["qemu"]["package_version"],
                "machine_type": gpu_profile["qemu"]["machine_type"],
                "cpu": gpu_profile["qemu"]["cpu"],
                "predictor_cpu": gpu_profile["qemu"]["predictor_cpu"],
                "firmware": gpu_firmware_path,
                "firmware_filename": "OVMF.inteltdx.fd",
                "firmware_sha256": gpu_firmware_sha,
            },
        },
    }
    if storage_role_omitted is not None:
        manifest["storage_role_omitted"] = storage_role_omitted
    _write_gpu_l0_launch_artifacts(manifest)


# ─────────────────────────────────────────────────────────────────────────────
# Lock mode (--build-inputs-lock): every package comes from the lock's snapshot or is a staged,
# digest-checked lock entry in build_inputs.STAGE_DIR.
# ─────────────────────────────────────────────────────────────────────────────

DKMS_UNSIGNED_DROPIN = "/etc/dkms/framework.conf.d/zz-chutes-unsigned-modules.conf"
DKMS_UNSIGNED_CONTENT = (
    "# Written by the L0 image build (the same drop-in as the gpu role's): DKMS\n"
    "# signs no module, so no build makes a signing key. Nothing on an L0 host enrolls such a key\n"
    "# or enforces module signatures, so module loading is unchanged.\n"
    'try_sign_modules="false"\n'
)
VERIFY_DKMS_UNSIGNED = "guest-tools/scripts/verify-dkms-unsigned.py"
# The only variables cargo sees in lock mode (env -i). SOURCE_DATE_EPOCH keeps the vendored
# OpenSSL's build time out of snphost and snpguest.
LOCKED_RUST_ENV_KEYS = (
    "PATH",
    "HOME",
    "CARGO_HOME",
    "CARGO_TARGET_DIR",
    "RUSTFLAGS",
    "SOURCE_DATE_EPOCH",
)
# The build's fixed epoch, the same value the guest images' dm-verity build uses.
BUILD_EPOCH_DEFAULTS = "ansible/guest/roles/dm-verity/defaults/main.yml"
_BUILD_EPOCH_RE = re.compile(r"verity_source_date_epoch:[ \t]*([0-9]+)[ \t]*")
_CONCRETE_KERNEL_RELEASE_RE = re.compile(r"[0-9]+\.[0-9]+\.[0-9]+-[0-9]+-[a-z0-9]+")


@dataclass(frozen=True)
class LockedBuild:
    """One lock-mode build: the validated lock, the build's class and its optional mirror."""

    document: dict
    cls: str
    mirror: str | None = None
    stage: str = build_inputs.STAGE_DIR

    @property
    def snapshot_base(self) -> str:
        return build_inputs.snapshot_base(self.document, self.mirror)

    @property
    def debs(self) -> list[dict]:
        return self.document["classes"][self.cls]["debs"]

    def deb_path(self, entry: dict) -> str:
        return os.path.join(self.stage, "debs", entry["url"].rsplit("/", 1)[1])

    def rust_set(self) -> dict:
        name = self.document["classes"][self.cls].get("rust")
        if name is None:
            raise RuntimeError(
                f"the build-inputs lock's class {self.cls} pins no Rust set"
            )
        return self.document["rust"][name]


def _repo_root() -> str:
    return os.path.dirname(_snp_firmware_dir())


def _locked_build(
    lock_path: str | None,
    mirror: str | None,
    *,
    profile: HostProfile,
    compute_type: str,
    gpu_profile_id: str | None,
    image_build: bool,
) -> LockedBuild | None:
    """Load and select the lock (lock mode) and re-check every staged object before any package is installed."""

    if lock_path is None:
        if mirror is not None:
            raise ValueError("--build-inputs-mirror requires --build-inputs-lock")
        return None
    if not image_build:
        raise ValueError("--build-inputs-lock requires --image-build")
    if profile.ppas:
        raise ValueError("a locked image build admits no PPA")
    document = build_inputs.load(lock_path)
    cls = build_inputs.select_class(
        document,
        tee_type=profile.tee_type,
        compute_type=compute_type,
        gpu_profile=gpu_profile_id,
        ubuntu_release=profile.name,
    )
    if mirror is not None:
        build_inputs.parse_mirror(mirror)
    stage = build_inputs.STAGE_DIR
    objects = build_inputs.verify_staged(document, cls, stage)
    print(
        f"  lock mode: class {cls}; {len(objects)} staged objects match the lock (sha256) "
        f"before any package is installed; snapshot {document['apt_snapshot']['url']}"
        + (f" through {mirror}" if mirror else "")
    )
    return LockedBuild(document, cls, mirror, stage)


def _write_snapshot_sources(locked: LockedBuild, apt_dir: str = "/etc/apt") -> None:
    """Before the first apt update: the base image's archive URIs name the lock's snapshot; no other source exists."""

    sources_dir = os.path.join(apt_dir, "sources.list.d")
    entries = sorted(os.listdir(sources_dir))
    if entries != ["ubuntu.sources"]:
        raise RuntimeError(
            f"a locked image build starts from the base image's one source file, not {entries}"
        )
    legacy = os.path.join(apt_dir, "sources.list")
    if os.path.exists(legacy):
        with open(legacy, encoding="utf-8") as handle:
            active = [
                line
                for line in handle.read().splitlines()
                if line.strip() and not line.lstrip().startswith("#")
            ]
        if active:
            raise RuntimeError(f"{legacy} has active source lines: {active}")
    path = os.path.join(sources_dir, "ubuntu.sources")
    with open(path, encoding="utf-8") as handle:
        text = build_inputs.snapshot_sources(
            handle.read(),
            target=locked.snapshot_base,
            accept=build_inputs.CLOUD_IMAGE_URIS,
        )
    _write_system_file(path, text)
    print(
        f"  ✓ {path} names {locked.snapshot_base} (no third-party source, key or pin)"
    )


def _require_snapshot_version(name: str, version: str) -> None:
    result = subprocess.run(
        ["apt-cache", "show", "--no-all-versions", f"{name}={version}"],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0 or f"Version: {version}" not in result.stdout:
        raise RuntimeError(
            f"{name}={version} resolves neither at the lock's snapshot nor as a lock entry"
        )


def _locked_install_request(
    locked: LockedBuild, requested: list[str]
) -> tuple[list[str], list[str]]:
    """apt install arguments of a locked build, and the locked packages the request did not name.

    A requested package the lock pins becomes its staged deb (an exact version in the request must be the
    lock's); every other locked deb of the class joins the same transaction, so apt resolves their Ubuntu
    dependencies from the snapshot; an exact version the lock does not pin must resolve at the snapshot.
    """

    locked_debs = {entry["name"]: entry for entry in locked.debs}
    arguments, named = [], set()
    for item in requested:
        name, _, version = item.partition("=")
        entry = locked_debs.get(name)
        if entry is None:
            if version:
                _require_snapshot_version(name, version)
            arguments.append(item)
            continue
        if version and version != entry["version"]:
            raise RuntimeError(
                f"{item}: the build-inputs lock pins {name} {entry['version']}"
            )
        arguments.append(locked.deb_path(entry))
        named.add(name)
    unrequested = [entry["name"] for entry in locked.debs if entry["name"] not in named]
    arguments.extend(locked.deb_path(locked_debs[name]) for name in unrequested)
    return arguments, unrequested


def _locked_apt_install(
    locked: LockedBuild, apt: list[str], requested: list[str]
) -> None:
    """One install transaction from the staged debs and the snapshot; apt's usual auto/manual marks kept."""

    arguments, unrequested = _locked_install_request(locked, requested)
    _run([*apt, "install", "--yes", "--allow-downgrades", *arguments])
    if unrequested:
        # Naming a dependency's deb file marked it manual; restore apt's auto mark.
        _run(["apt-mark", "auto", *unrequested])
    ours = [
        entry["name"]
        for entry in locked.debs
        if entry["url"].startswith(build_inputs.BESIDE_LOCK)
    ]
    if ours:
        # A later Ubuntu version sorts above ours and would replace it.
        _run(["apt-mark", "hold", *ours])


def _write_dkms_unsigned_dropin() -> None:
    """Before dkms is installed, so no dkms run of the build makes a key or signs a module."""

    os.makedirs(os.path.dirname(DKMS_UNSIGNED_DROPIN), mode=0o755, exist_ok=True)
    _write_system_file(DKMS_UNSIGNED_DROPIN, DKMS_UNSIGNED_CONTENT)
    print(f"  ✓ {DKMS_UNSIGNED_DROPIN}: DKMS signs no module")


def _dkms_kernels(root: str = "/") -> list[str]:
    """Every kernel release DKMS built modules for (installed or in the DKMS tree)."""

    modules = os.path.join(root, "lib/modules")
    kernels = {
        os.path.relpath(path, modules).split(os.sep)[0]
        for path in glob.glob(os.path.join(modules, "*/updates/dkms"))
        if os.path.isdir(path)
    }
    tree = os.path.join(root, "var/lib/dkms")
    for path in glob.glob(os.path.join(tree, "*/*/*/*/module")):
        kernels.add(os.path.relpath(path, tree).split(os.sep)[2])
    return sorted(
        kernel for kernel in kernels if _CONCRETE_KERNEL_RELEASE_RE.fullmatch(kernel)
    )


def _verify_dkms_unsigned(selected_kernel: str) -> None:
    """verify-dkms-unsigned.py for every DKMS kernel (the selected one among them)."""

    kernels = _dkms_kernels()
    if selected_kernel not in kernels:
        raise RuntimeError(
            f"DKMS built no module for the selected kernel {selected_kernel} (DKMS kernels: {kernels})"
        )
    script = os.path.join(_repo_root(), VERIFY_DKMS_UNSIGNED)
    for kernel in kernels:
        _run([sys.executable, "-B", script, "--kernel", kernel])


def _locked_npm_install(locked: LockedBuild, pccs_dir: str, root: str = "/") -> None:
    prebuilts = [
        locked.document["npm_prebuilts"][name]
        for name in locked.document["classes"][locked.cls]["npm_prebuilts"]
    ]
    env = dict(os.environ)
    for prebuilt in prebuilts:
        # prebuild-install 7 looks here for <name>'s release tarball before downloading.
        key = re.sub(r"[^A-Za-z0-9]", "_", prebuilt["name"]).lstrip("_")
        env[f"npm_config_{key}_local_prebuilds"] = os.path.join(locked.stage, "npm")
    registry = build_inputs.mirror_url(build_inputs.NPM_REGISTRY, locked.mirror)
    _run(
        [
            "npm",
            "install",
            "--prefer-offline",
            "--no-audit",
            "--no-fund",
            "--no-update-notifier",
            "--registry",
            registry,
        ],
        cwd=pccs_dir,
        env=env,
    )
    for prebuilt in prebuilts:
        installed = os.path.join(root, prebuilt["installed"])
        if (
            not os.path.isfile(installed)
            or _sha256_file(installed) != prebuilt["member_sha256"]
        ):
            raise RuntimeError(
                f"{installed} is not the lock's {prebuilt['name']} {prebuilt['version']} prebuilt "
                f"({prebuilt['member_sha256']})"
            )
        print(
            f"  ✓ {installed} = the lock's prebuilt binary {prebuilt['member_sha256']}"
        )


SNP_FIRMWARE_PINS = "etc/chutes/snp-firmware-pins.json"
SNP_FIRMWARE_PINS_SCHEMA = "chutes.l0-snp-firmware-pins"


def _install_locked_sev_firmware(locked: LockedBuild, root: str = "/") -> list[dict]:
    """Install the class's pinned AMD SEV firmware releases (the lock's ``firmware``) and record them.

    Each pinned .sbin goes to the firmware loader's override directory
    (usr/lib/firmware/updates/amd/), which the loader searches before /lib/firmware, so the distro's
    copy stays as packaged. etc/chutes/snp-firmware-pins.json records one pin per installed name.
    """

    names = locked.document["classes"][locked.cls].get("firmware", [])
    pins = []
    for name in names:
        entry = locked.document["firmware"][name]
        staged = os.path.join(locked.stage, "firmware", entry["url"].rsplit("/", 1)[1])
        data = build_inputs.sev_firmware_member(staged, entry)
        for path in build_inputs.sev_firmware_installed(entry):
            installed = os.path.join(root, path)
            os.makedirs(os.path.dirname(installed), mode=0o755, exist_ok=True)
            if os.path.lexists(installed):
                raise RuntimeError(f"{installed} exists before the lock's SEV firmware")
            with open(installed, "xb") as handle:
                handle.write(data)
            os.chmod(installed, 0o644)
            if _sha256_file(installed) != entry["member_sha256"]:
                raise RuntimeError(
                    f"{installed} is not the lock's {name} {entry['version']}"
                )
            print(
                f"  ✓ {installed} = AMD SEV firmware {entry['version']} ({entry['member_sha256']})"
            )
            pins.append(
                {
                    "name": name,
                    "version": entry["version"],
                    "path": "/" + path,
                    "sha256": entry["member_sha256"],
                    **build_inputs.sev_firmware_pin(entry, path),
                }
            )
    if pins:
        record = os.path.join(root, SNP_FIRMWARE_PINS)
        os.makedirs(os.path.dirname(record), mode=0o755, exist_ok=True)
        document = {"schema": SNP_FIRMWARE_PINS_SCHEMA, "version": 1, "pins": pins}
        with open(record, "w", encoding="ascii") as handle:
            handle.write(json.dumps(document, indent=2, sort_keys=True) + "\n")
        os.chmod(record, 0o644)
        print(f"  ✓ {record} records {', '.join(p['path'] for p in pins)}")
    return pins


def _build_source_date_epoch() -> str:
    """The build's fixed epoch (``verity_source_date_epoch`` in the dm-verity role's defaults); refuses without one."""

    path = os.path.join(_repo_root(), BUILD_EPOCH_DEFAULTS)
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            match = _BUILD_EPOCH_RE.fullmatch(line.rstrip("\n"))
            if match:
                return match.group(1)
    raise RuntimeError(
        f"{path} names no verity_source_date_epoch: the locked Rust build needs the build's fixed epoch"
    )


def _locked_rust_env(locked: LockedBuild) -> dict[str, str]:
    env = {
        "PATH": f"{_RUST_ROOT}/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        "HOME": "/root",
        "CARGO_HOME": os.path.join(_RUST_ROOT, "cargo"),
        "CARGO_TARGET_DIR": os.path.join(locked.stage, "cargo-target"),
        "RUSTFLAGS": f"--remap-path-prefix={locked.stage}=/l0-lock --remap-path-prefix={_RUST_ROOT}=/rust",
        "SOURCE_DATE_EPOCH": _build_source_date_epoch(),
    }
    assert tuple(env) == LOCKED_RUST_ENV_KEYS  # nosec B101 (the fixed list)
    return env


def _env_i(env: dict[str, str]) -> list[str]:
    return ["env", "-i", *(f"{key}={value}" for key, value in env.items())]


def _install_locked_rust_toolchain(locked: LockedBuild) -> tuple[str, dict[str, str]]:
    """The pinned toolchain's rustc, cargo and rust-std (install.sh) into /opt/rust; no rustup, no index."""

    import tomllib

    rust = locked.rust_set()
    stage_rust = os.path.join(locked.stage, "rust")
    manifest_path = os.path.join(
        stage_rust, rust["channel_manifest"]["url"].rsplit("/", 1)[1]
    )
    with open(manifest_path, "rb") as handle:
        manifest = tomllib.load(handle)
    for component in rust["components"]:
        target = manifest["pkg"][component["name"]]["target"][rust["target"]]
        if (target.get("xz_url"), target.get("xz_hash")) != (
            component["url"],
            component["sha256"],
        ):
            raise RuntimeError(
                f"rust component {component['name']} is not its channel manifest's {rust['target']} entry"
            )
    if os.path.lexists(_RUST_ROOT):
        raise RuntimeError(
            f"{_RUST_ROOT} exists: a locked build installs the pinned toolchain fresh"
        )
    unpack = os.path.join(locked.stage, "rust-unpack")
    os.makedirs(unpack, mode=0o755)
    for component in rust["components"]:
        tarball = os.path.join(stage_rust, component["url"].rsplit("/", 1)[1])
        _run(["tar", "-xJf", tarball, "-C", unpack, "--no-same-owner"])
        top = os.path.join(
            unpack, f"{component['name']}-{rust['version']}-{rust['target']}"
        )
        _run(
            [
                "bash",
                os.path.join(top, "install.sh"),
                f"--prefix={_RUST_ROOT}",
                "--disable-ldconfig",
            ]
        )
    env = _locked_rust_env(locked)
    version = subprocess.run(
        [*_env_i(env), os.path.join(_RUST_ROOT, "bin", "rustc"), "--version"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    if not version.startswith(f"rustc {rust['version']} "):
        raise RuntimeError(
            f"the installed toolchain is {version.strip()!r}, not rustc {rust['version']}"
        )
    print(f"  ✓ {version.strip()} from the pinned channel manifest")
    return os.path.join(_RUST_ROOT, "bin", "cargo"), env


def _vendor_locked_crates(locked: LockedBuild) -> None:
    """The verified crates as a vendored directory source; cargo re-checks each against Cargo.lock."""

    rust = locked.rust_set()
    crates = os.path.join(locked.stage, "crates")
    vendor = os.path.join(locked.stage, "vendor")
    source = os.path.join(locked.stage, "src")
    for directory, entries in ((vendor, rust["crates"]), (source, rust["tools"])):
        os.makedirs(directory, mode=0o755)
        for entry in entries:
            with tarfile.open(
                os.path.join(crates, entry["url"].rsplit("/", 1)[1]), "r:gz"
            ) as archive:
                archive.extractall(directory, filter="data")
            crate_dir = os.path.join(directory, f"{entry['name']}-{entry['version']}")
            if not os.path.isfile(os.path.join(crate_dir, "Cargo.toml")):
                raise RuntimeError(
                    f"{entry['name']} {entry['version']}: the crate has no Cargo.toml"
                )
            if directory == vendor:
                with open(
                    os.path.join(crate_dir, ".cargo-checksum.json"),
                    "w",
                    encoding="ascii",
                ) as handle:
                    json.dump({"files": {}, "package": entry["sha256"]}, handle)
    cargo_home = os.path.join(_RUST_ROOT, "cargo")
    os.makedirs(cargo_home, mode=0o755, exist_ok=True)
    with open(os.path.join(cargo_home, "config.toml"), "w", encoding="ascii") as handle:
        handle.write(
            "[source.crates-io]\n"
            'replace-with = "l0-locked"\n\n'
            "[source.l0-locked]\n"
            f'directory = "{vendor}"\n\n'
            "[net]\n"
            "offline = true\n"
        )
    print(f"  ✓ {len(rust['crates'])} verified crates vendored in {vendor}")


def _install_locked_snp_tools(
    locked: LockedBuild, tools: list[RustTool], cargo: str, env: dict[str, str]
) -> None:
    """snphost/snpguest from the pinned crates, offline and locked, untracked (no usr/local/.crates*)."""

    _run(["apt", "install", "--yes", "build-essential", "libssl-dev", "pkg-config"])
    pinned = {entry["name"]: entry for entry in locked.rust_set()["tools"]}
    if sorted(pinned) != sorted(tool.crate for tool in tools):
        raise RuntimeError(
            f"the lock pins the tools {sorted(pinned)}, the profile installs {[t.crate for t in tools]}"
        )
    _vendor_locked_crates(locked)
    for tool in tools:
        entry = pinned[tool.crate]
        if entry["version"] != tool.version:
            raise RuntimeError(
                f"{tool.crate}: the lock pins {entry['version']}, the profile {tool.version}"
            )
        dest = f"/usr/local/bin/{tool.bin_name}"
        if os.path.lexists(dest):
            raise RuntimeError(
                f"{dest} exists: a locked build installs only the pinned rebuild"
            )
        crate_dir = os.path.join(locked.stage, "src", f"{tool.crate}-{tool.version}")
        print(
            f"  cargo install --path {crate_dir} (offline, locked, no-track) -> {dest}"
        )
        _run(
            [
                *_env_i(env),
                cargo,
                "install",
                "--path",
                crate_dir,
                "--offline",
                "--locked",
                "--no-track",
                "--root",
                "/usr/local",
            ]
        )
        if not os.path.isfile(dest):
            raise RuntimeError(f"cargo install produced no {dest}")


def setup_host(
    profile: HostProfile,
    noninteractive: bool = False,
    *,
    compute_type: str = "cpu",
    gpu_profile_id: str | None = None,
    storage_qemu_binary: str | None = None,
    storage_tdvf: str | None = None,
    gpu_tdvf: str | None = None,
    image_build: bool = False,
    build_inputs_lock: str | None = None,
    build_inputs_mirror: str | None = None,
):
    """Execute TDX host setup using the given profile (root required).

    The numbered steps are marked in the body. ``noninteractive=True`` sets
    DEBIAN_FRONTEND=noninteractive and runs the sgx-dcap-pccs npm install the skipped debconf hook
    would run. ``build_inputs_lock`` (requires ``image_build``) installs only from the lock's
    snapshot and staged, digest-checked debs, and does not restart qgsd.
    """
    if compute_type not in {"cpu", "gpu"}:
        raise ValueError("compute_type must be cpu or gpu")
    if compute_type == "gpu" and not gpu_profile_id:
        raise ValueError("GPU host setup requires an explicit gpu_profile_id")
    if compute_type == "cpu" and (
        gpu_profile_id or storage_qemu_binary or storage_tdvf or gpu_tdvf
    ):
        raise ValueError("GPU launch-contract inputs are invalid for CPU host setup")
    locked = _locked_build(
        build_inputs_lock,
        build_inputs_mirror,
        profile=profile,
        compute_type=compute_type,
        gpu_profile_id=gpu_profile_id,
        image_build=image_build,
    )
    gpu_profile = None
    gpu_packages = None
    if compute_type == "gpu":
        gpu_profile, gpu_packages = gpu_l0_package_specs(
            profile,
            str(gpu_profile_id),
        )
        if locked is not None:
            require_same_gpu_l0_packages(
                profile,
                str(gpu_profile_id),
                build_inputs.class_gpu_profiles(locked.document, locked.cls),
            )
    fabric_manager_required = bool(
        gpu_profile is not None
        and gpu_profile["policy"]["fabric_manager_required"] is True
    )

    print(f"\n{'=' * 60}")
    print(
        f"  TDX Host Setup: {profile.describe()} compute_type={compute_type}"
        + (f" gpu_profile={gpu_profile_id}" if gpu_profile_id else "")
    )
    print(f"{'=' * 60}\n")

    if os.geteuid() != 0:
        print("Error: this script must be run as root (sudo).", file=sys.stderr)
        sys.exit(1)

    if noninteractive:
        os.environ["DEBIAN_FRONTEND"] = "noninteractive"

    # 1. PPAs
    if profile.ppas:
        print("Step 1: Adding APT PPAs...")
        _run(
            [
                "apt",
                "-o",
                "Acquire::ForceIPv4=true",
                "-o",
                "Acquire::Retries=5",
                "update",
            ]
        )
        _run(
            [
                "apt",
                "-o",
                "Acquire::ForceIPv4=true",
                "-o",
                "Acquire::Retries=5",
                "install",
                "--yes",
                "software-properties-common",
                "gawk",
            ]
        )
        for ppa in profile.ppas:
            _add_ppa(ppa, profile.codename)
    else:
        print("Step 1: No PPAs needed for this profile")

    # 1b. Generic APT repos
    if locked is not None:
        # Lock mode: the lock's snapshot is the only source.
        _write_snapshot_sources(locked)
    else:
        for repo in profile.repos:
            _add_repo(repo)
        for source in (profile.kernel_apt_source, profile.qemu_apt_source):
            if source is not None:
                _add_kernel_apt_source(source)
        if compute_type == "gpu":
            _configure_cuda_repository(profile)

    # 2. apt update
    print("\nStep 2: Updating package index...")
    _update_package_index(
        nvidia_index_recovery=image_build and compute_type == "gpu" and locked is None
    )
    if locked is not None:
        build_inputs.check_inreleases(locked.document, locked.snapshot_base)

    # 3. Install kernel + packages
    print(f"\nStep 3: Installing kernel ({profile.kernel_package}) and packages...")
    profile_packages = list(gpu_packages or profile.packages)
    requested_kernel_version = _get_kernel_version(profile.kernel_package)
    if compute_type == "gpu":
        # Bind DKMS to the concrete kernel: the moving linux-headers-generic metapackage can lock
        # across pockets against the cloud image's linux-headers-virtual.
        profile_packages.append(f"linux-headers-{requested_kernel_version}")
    all_packages = [profile.kernel_package] + profile_packages
    apt_command = ["apt", "-o", "Acquire::ForceIPv4=true", "-o", "Acquire::Retries=5"]
    if locked is not None:
        if compute_type == "gpu":
            _write_dkms_unsigned_dropin()
        _locked_apt_install(locked, apt_command, all_packages)
    else:
        _run(apt_command + ["install", "--yes", "--allow-downgrades"] + all_packages)

    kernel_version = _get_kernel_version(profile.kernel_package)
    if kernel_version != requested_kernel_version:
        raise RuntimeError(
            "kernel package candidate changed during installation: "
            f"{requested_kernel_version} -> {kernel_version}"
        )
    print(f"  Kernel version resolved: {kernel_version}")

    # Not every kernel build ships linux-modules-extra separately.
    modules_extra = f"linux-modules-extra-{kernel_version}"
    print(f"  Ensuring {modules_extra} is installed...")
    result = subprocess.run(
        [
            "apt",
            "-o",
            "Acquire::ForceIPv4=true",
            "-o",
            "Acquire::Retries=5",
            "install",
            "--yes",
            "--allow-downgrades",
            modules_extra,
        ],
    )
    if result.returncode != 0:
        print(f"  {modules_extra} not available (may be built into the kernel package)")
    if compute_type == "gpu":
        # The host agent's GPU inventory loads this open module explicitly, so DKMS must have built
        # it for the selected kernel.
        _run(["modinfo", "-k", kernel_version, "nvidia"])
        for package in NVIDIA_HOST_DRIVER_PACKAGES:
            result = subprocess.run(
                ["dpkg-query", "-W", "-f=${Version}", package],
                capture_output=True,
                text=True,
                check=True,
            )
            if result.stdout != NVIDIA_HOST_DRIVER_VERSION:
                raise RuntimeError(
                    f"{package} version {result.stdout!r} does not match "
                    f"{NVIDIA_HOST_DRIVER_VERSION}"
                )
        nvidia_smi = shutil.which("nvidia-smi")
        if not nvidia_smi or not os.access(nvidia_smi, os.X_OK):
            raise RuntimeError("exact NVIDIA package closure omitted nvidia-smi")
        if locked is not None:
            _verify_dkms_unsigned(kernel_version)

    if noninteractive:
        _ensure_pccs_node_modules(locked=locked)

    # 4. Set kernel as default boot
    print(f"\nStep 4: Setting kernel {kernel_version} as default boot target...")
    _grub_set_kernel(kernel_version)

    # 5. GRUB cmdline
    print("\nStep 5: Updating GRUB cmdline...")
    _grub_update_cmdline(profile.grub_cmdline_additions)

    if compute_type == "gpu":
        print("\nStep 5b: Blacklisting nouveau/nvidia drivers on host...")
        _blacklist_gpu_drivers()
        print("\nStep 5c: Configuring host Fabric Manager (B200/B300)...")
        _setup_host_fabric_manager(
            required=fabric_manager_required,
            activate_runtime=not image_build,
            fabric_tenancy=(gpu_profile or {}).get("policy", {}).get("fabric_tenancy"),
        )

    # 6. QGS socket file
    print("\nStep 6: Configuring QGS for its socket file...")
    _configure_qgs_socket(restart=locked is None)

    # 7. QCNL self-signed cert
    print("\nStep 7: Configuring QCNL to accept local PCCS self-signed cert...")
    _configure_qcnl()

    # 8. kvm group
    print("\nStep 8: Configuring kvm group...")
    _add_user_to_kvm()

    # 9. Host dependencies (repo CLIs + nvidia-gpu-tools)
    print("\nStep 9: Installing dependencies...")
    if compute_type == "gpu":
        install_dependencies()
    else:
        _symlink_host_bin_tools()
    if gpu_profile is not None:
        _package_gpu_l0_launch_contracts(
            gpu_profile,
            storage_qemu_binary=storage_qemu_binary,
            storage_tdvf=storage_tdvf,
            gpu_tdvf=gpu_tdvf,
        )
    else:
        _package_cpu_l0_launch_contracts(profile.name)

    print(f"\n{'=' * 60}")
    print("  TDX host setup complete. Reboot to load the new kernel.")
    print(f"{'=' * 60}\n")


# ─────────────────────────────────────────────────────────────────────────────
# AMD SEV-SNP host setup
# ─────────────────────────────────────────────────────────────────────────────


# Rust toolchain root for the virtee CLIs (rustup stable, or the lock's pinned toolchain).
_RUST_ROOT = "/opt/rust"

# Concrete kernel version, e.g. "7.0.0-38-generic".
_CONCRETE_KERNEL_RE = re.compile(r"linux-image-(\d+\.\d+\.\d+-\d+-\w+)")


def _sha256_file(path: str) -> str:
    """Return the hex SHA-256 of a file, read in chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_concrete_kernel_version(kernel_package: str) -> str:
    """Resolve a kernel package to its concrete version (e.g. '7.0.0-38-generic').

    A metapackage is followed down its ``linux-image-*`` dependencies (``apt-cache depends``).
    """
    pkg = kernel_package
    seen: set[str] = set()
    for _ in range(8):
        if pkg in seen:
            break
        seen.add(pkg)
        out = subprocess.run(
            ["apt-cache", "depends", pkg],
            capture_output=True,
            text=True,
        ).stdout
        concrete = _CONCRETE_KERNEL_RE.search(out)
        if concrete:
            return concrete.group(1)
        meta = re.search(r"linux-image-[^\s|<>]+", out)
        if not meta:
            break
        pkg = meta.group(0)
    raise RuntimeError(
        f"Could not resolve a concrete kernel version from '{kernel_package}'. "
        f"Last package inspected: '{pkg}'."
    )


def _snp_firmware_dir() -> str:
    """Repo-root ``firmware/`` dir, resolved exactly as the host launcher resolves it."""
    scripts_dir = os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    )
    return os.path.normpath(os.path.join(scripts_dir, "..", "..", "firmware"))


def _qemu_exposes_snp(qemu_bin: str) -> bool:
    """True if the QEMU binary exposes the ``sev-snp-guest`` object (needs >= 9.1)."""
    if not (os.path.isabs(qemu_bin) and os.path.exists(qemu_bin)) and not shutil.which(
        qemu_bin
    ):
        return False
    result = subprocess.run(
        [qemu_bin, "-object", "help"],
        capture_output=True,
        text=True,
    )
    return "sev-snp-guest" in (result.stdout + result.stderr)


def _install_ovmf_amdsev(ovmf: OvmfFirmware) -> str:
    """Verify the committed checking firmware in place against its pin; return its path.

    ``firmware/OVMF.amdsev.fd`` is the path the host launcher resolves, so nothing is copied.
    """
    pin = f"firmware/{ovmf.filename}.sha256"
    if ovmf.fd_sha256 == SNP_FIRMWARE_PIN_NOT_DECLARED:
        raise RuntimeError(
            f"SEV-SNP firmware pin {pin} is not-declared: the source-built "
            f"{ovmf.filename} is declared only by the firmware build step; this L0 cannot "
            "place it"
        )
    if not re.fullmatch(r"[0-9a-f]{64}", ovmf.fd_sha256):
        raise RuntimeError(f"SEV-SNP firmware pin {pin} is not a sha256 digest")
    dest = os.path.join(_snp_firmware_dir(), ovmf.filename)
    if os.path.islink(dest) or not os.path.isfile(dest):
        raise RuntimeError(f"the committed SEV-SNP firmware {dest} is missing")
    actual = _sha256_file(dest)
    if actual != ovmf.fd_sha256:
        raise RuntimeError(
            f"{ovmf.filename} sha256 mismatch: got {actual}, expected {ovmf.fd_sha256} "
            f"({pin})"
        )
    print(f"  ✓ {dest} verified in place against {pin}")
    return dest


def _rust_env() -> dict[str, str]:
    """Environment that points cargo/rustc at the out-of-tree rustup toolchain."""
    env = os.environ.copy()
    env["RUSTUP_HOME"] = os.path.join(_RUST_ROOT, "rustup")
    env["CARGO_HOME"] = os.path.join(_RUST_ROOT, "cargo")
    env["PATH"] = (
        os.path.join(_RUST_ROOT, "cargo", "bin") + os.pathsep + env.get("PATH", "")
    )
    return env


def _install_rust_toolchain(min_version: str) -> tuple[str, dict[str, str]]:
    """Install (or reuse) rustup's stable toolchain under /opt/rust; return cargo and its env."""
    env = _rust_env()
    cargo = os.path.join(_RUST_ROOT, "cargo", "bin", "cargo")
    if os.path.exists(cargo):
        print(f"  rust toolchain already present at {_RUST_ROOT}; reusing")
        return cargo, env

    print(f"  Installing rustup stable toolchain (>= {min_version}) to {_RUST_ROOT}...")
    _run(["mkdir", "-p", _RUST_ROOT])
    with tempfile.TemporaryDirectory() as tmp:
        init = os.path.join(tmp, "rustup-init.sh")
        _run(
            [
                "curl",
                "--proto",
                "=https",
                "--tlsv1.2",
                "-sSf",
                "-o",
                init,
                "https://sh.rustup.rs",
            ]
        )
        _run(
            [
                "sh",
                init,
                "-y",
                "--no-modify-path",
                "--profile",
                "minimal",
                "--default-toolchain",
                "stable",
            ],
            env=env,
        )
    if not os.path.exists(cargo):
        raise RuntimeError(f"rustup install did not produce cargo at {cargo}")
    return cargo, env


def _ensure_msr_module():
    """Load and persist the ``msr`` module: snphost's SME/SNP/RMP checks read ``/dev/cpu/*/msr``."""
    _run(["modprobe", "msr"])
    _write_system_file("/etc/modules-load.d/msr.conf", "msr\n")


def _install_snp_tools(tools: list[RustTool], cargo: str, env: dict[str, str]):
    """cargo-install (``--locked``) the virtee CLIs into /usr/local/bin, skipping installed ones."""
    _run(["apt", "install", "--yes", "build-essential", "libssl-dev", "pkg-config"])
    for tool in tools:
        dest = f"/usr/local/bin/{tool.bin_name}"
        if os.path.exists(dest):
            print(f"  {tool.bin_name} already installed at {dest}; skipping")
            continue
        print(f"  cargo install {tool.crate} {tool.version} -> {dest}")
        _run(
            [
                cargo,
                "install",
                tool.crate,
                "--version",
                tool.version,
                "--root",
                "/usr/local",
                "--locked",
            ],
            env=env,
        )


def _verify_packaged_snp_qemu(profile: SnpHostProfile) -> str:
    """Verify the distro QEMU selected by PATH, not just SNP feature presence."""
    binary = shutil.which("qemu-system-x86_64")
    if not binary or not profile.qemu_binary_sha256 or not profile.qemu_package_version:
        raise RuntimeError(
            "SNP distro QEMU requires a package version and binary digest"
        )
    package = subprocess.run(
        ["dpkg-query", "--show", "--showformat=${Version}", "qemu-system-x86"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if package != profile.qemu_package_version:
        raise RuntimeError("SNP QEMU package version does not match the host profile")
    if _sha256_file(binary) != profile.qemu_binary_sha256:
        raise RuntimeError("SNP QEMU binary digest does not match the host profile")
    if not _qemu_exposes_snp(binary):
        raise RuntimeError("Pinned distro QEMU does not expose sev-snp-guest")
    return binary


# The BIOS and kernel SEV-SNP enablement checks, printed as a host-setup pre-flight.
SNP_ENABLEMENT_PREFLIGHT = (
    "SEV-SNP enablement pre-flight: after reboot the host must report "
    "kvm_amd.sev_snp=Y (/sys/module/kvm_amd/parameters/sev_snp), SMEE enabled in the "
    "BIOS, a non-trivial BIOS SEV-ES ASID limit (the ASIDs every SNP guest needs; "
    "'SEV-SNP enabled (ASIDs 0-0)' means none reserved), and TSME off; none of these "
    "can be applied from the OS."
)


def setup_snp_host(
    profile: SnpHostProfile,
    noninteractive: bool = False,
    *,
    compute_type: str = "cpu",
    gpu_profile_id: str | None = None,
    image_build: bool = False,
    build_inputs_lock: str | None = None,
    build_inputs_mirror: str | None = None,
):
    """Execute AMD SEV-SNP host setup using the given profile (root required).

    The numbered steps are marked in the body. No SGX/DCAP/QGS/PCCS. A reboot is required, and SNP
    init needs the BIOS "SEV-ES ASID Space Limit" set. ``compute_type="gpu"`` adds ``setup_host``'s
    TEE-agnostic GPU steps (no QGS/PCCS or Fabric Manager). ``build_inputs_lock`` works as in
    ``setup_host`` and builds the virtee tools offline from the lock's crates.
    """
    if compute_type not in {"cpu", "gpu"}:
        raise ValueError("compute_type must be cpu or gpu")
    if compute_type == "gpu" and not gpu_profile_id:
        raise ValueError("SEV-SNP GPU host setup requires an explicit gpu_profile_id")
    if compute_type == "cpu" and gpu_profile_id:
        raise ValueError("a GPU profile is invalid for CPU SEV-SNP host setup")
    locked = _locked_build(
        build_inputs_lock,
        build_inputs_mirror,
        profile=profile,
        compute_type=compute_type,
        gpu_profile_id=gpu_profile_id,
        image_build=image_build,
    )
    gpu = compute_type == "gpu"
    gpu_profile = None
    gpu_packages = None
    if gpu:
        gpu_profile, gpu_packages = gpu_l0_package_specs(profile, str(gpu_profile_id))
    print(f"\n{'=' * 60}")
    print(
        f"  AMD SEV-SNP Host Setup: {profile.describe()}"
        + (f" compute_type=gpu gpu_profile={gpu_profile_id}" if gpu else "")
    )
    print(f"{'=' * 60}\n")
    if gpu:
        print(SNP_ENABLEMENT_PREFLIGHT)

    if os.geteuid() != 0:
        print("Error: this script must be run as root (sudo).", file=sys.stderr)
        sys.exit(1)

    if noninteractive:
        os.environ["DEBIAN_FRONTEND"] = "noninteractive"

    # 1. PPAs / repos
    if profile.ppas:
        print("Step 1: Adding APT PPAs...")
        _run(["apt", "update"])
        _run(["apt", "install", "--yes", "software-properties-common", "gawk"])
        for ppa in profile.ppas:
            _add_ppa(ppa, profile.codename)
    else:
        print("Step 1: No PPAs needed for this profile")
    if locked is not None:
        _write_snapshot_sources(locked)
    else:
        for repo in profile.repos:
            _add_repo(repo)

    # 2. apt update
    if locked is None:
        for source in (profile.kernel_apt_source, profile.qemu_apt_source):
            if source is not None:
                _add_kernel_apt_source(source)
        if gpu:
            _configure_cuda_repository(profile)
    print("\nStep 2: Updating package index...")
    if gpu and locked is None:
        _update_package_index(nvidia_index_recovery=image_build)
    else:
        _run(["apt", "update"])
    if locked is not None:
        build_inputs.check_inreleases(locked.document, locked.snapshot_base)

    # 3. Install kernel + packages
    print(f"\nStep 3: Installing kernel ({profile.kernel_package}) and packages...")
    all_packages = [profile.kernel_package] + list(gpu_packages or profile.packages)
    if gpu:
        # Bind DKMS to the concrete kernel, as setup_host does.
        requested_kernel_version = _resolve_concrete_kernel_version(
            profile.kernel_package
        )
        all_packages.append(f"linux-headers-{requested_kernel_version}")
    if locked is not None:
        if gpu:
            _write_dkms_unsigned_dropin()
        _locked_apt_install(locked, ["apt"], all_packages)
    else:
        _run(["apt", "install", "--yes", "--allow-downgrades"] + all_packages)

    kernel_version = _resolve_concrete_kernel_version(profile.kernel_package)
    print(f"  Kernel version resolved: {kernel_version}")
    if gpu and kernel_version != requested_kernel_version:
        raise RuntimeError(
            "kernel package candidate changed during installation: "
            f"{requested_kernel_version} -> {kernel_version}"
        )

    modules_extra = f"linux-modules-extra-{kernel_version}"
    print(f"  Ensuring {modules_extra} is installed...")
    result = subprocess.run(
        ["apt", "install", "--yes", "--allow-downgrades", modules_extra],
    )
    if result.returncode != 0:
        print(f"  {modules_extra} not available (may be built into the kernel package)")
    if gpu:
        # The exact NVIDIA driver closure, as setup_host checks it.
        _run(["modinfo", "-k", kernel_version, "nvidia"])
        for package in NVIDIA_HOST_DRIVER_PACKAGES:
            result = subprocess.run(
                ["dpkg-query", "-W", "-f=${Version}", package],
                capture_output=True,
                text=True,
                check=True,
            )
            if result.stdout != NVIDIA_HOST_DRIVER_VERSION:
                raise RuntimeError(
                    f"{package} version {result.stdout!r} does not match "
                    f"{NVIDIA_HOST_DRIVER_VERSION}"
                )
        nvidia_smi = shutil.which("nvidia-smi")
        if not nvidia_smi or not os.access(nvidia_smi, os.X_OK):
            raise RuntimeError("exact NVIDIA package closure omitted nvidia-smi")
        if locked is not None:
            _verify_dkms_unsigned(kernel_version)

    # 4. The profile's pinned distro QEMU (installed in step 3; no source build).
    print("\nStep 4: Verifying the pinned distro QEMU with sev-snp-guest support...")
    _verify_packaged_snp_qemu(profile)

    # 5. SNP host OVMF firmware
    print("\nStep 5: Verifying the committed SNP host OVMF (OVMF.amdsev.fd)...")
    _install_ovmf_amdsev(profile.ovmf)
    if locked is not None:
        # 5b. Lock mode: the class's pinned AMD SEV firmware (the ccp driver loads it before
        # SNP_INIT).
        print("\nStep 5b: Installing the lock's pinned AMD SEV firmware...")
        _install_locked_sev_firmware(locked)

    # 6. Host verification tooling (snphost/snpguest) and the msr module.
    print("\nStep 6: Installing virtee verification CLIs (snphost/snpguest)...")
    if locked is not None:
        cargo, rust_env = _install_locked_rust_toolchain(locked)
        _install_locked_snp_tools(locked, profile.snp_tools, cargo, rust_env)
    else:
        cargo, rust_env = _install_rust_toolchain(profile.rust_min_version)
        _install_snp_tools(profile.snp_tools, cargo, rust_env)
    _ensure_msr_module()

    # 7. Set kernel as default boot
    print(f"\nStep 7: Setting kernel {kernel_version} as default boot target...")
    _grub_set_kernel(kernel_version)

    # 8. GRUB cmdline (no bootloader reinstall: grub-install fails on legacy-BIOS hosts)
    print("\nStep 8: Updating GRUB cmdline...")
    _grub_update_cmdline(profile.grub_cmdline_additions, reinstall_bootloader=False)

    if gpu:
        # setup_host's steps 5b/5c: the GPU driver blacklist and the no-FM branch.
        print("\nStep 8b: Blacklisting nouveau/nvidia drivers on host...")
        _blacklist_gpu_drivers()
        print("\nStep 8c: Host Fabric Manager (none on an SEV-SNP GPU L0)...")
        _setup_host_fabric_manager(required=False, activate_runtime=not image_build)

    # 9. kvm group
    print("\nStep 9: Configuring kvm group...")
    _add_user_to_kvm()

    # 10. Host-tools CLI symlinks (no nvidia-gpu-tools on a CPU SNP host)
    if gpu:
        print("\nStep 10: Installing dependencies (CLIs + nvidia-gpu-tools)...")
        install_dependencies()
        print("\nStep 11: Packaging the SEV-SNP GPU L0 role launch contracts...")
        _package_gpu_l0_launch_contracts(
            gpu_profile,
            storage_qemu_binary=None,
            storage_tdvf=None,
            gpu_tdvf=None,
        )
    else:
        print("\nStep 10: Linking host-tools CLIs into /usr/local/bin...")
        _symlink_host_bin_tools()

    print(f"\n{'=' * 60}")
    print(f"  SEV-SNP host setup complete. Reboot to load kernel {kernel_version}.")
    print("  After reboot verify: sudo dmesg | grep -iE 'SEV-SNP|RMP table'")
    print("  and: cat /sys/module/kvm_amd/parameters/sev_snp  (expect Y)")
    print("  If 'SEV-SNP enabled (ASIDs 0-0)' / 'min SEV-ES ASID = 1': set the BIOS")
    print("  'SEV-ES ASID Space Limit' to reserve ASIDs (cannot be set from the OS).")
    print(f"{'=' * 60}\n")


def _symlink_host_bin_tools() -> None:
    """Symlink host-tools/bin executables into /usr/local/bin/.

    ``host-tools/bin`` is an L0 component not in this repository; without it the step only warns.
    """
    scripts_dir = os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    )
    bin_dir = os.path.join(os.path.dirname(scripts_dir), "bin")

    if not os.path.isdir(bin_dir):
        print(f"  Warning: {bin_dir} not found, skipping CLI symlinks")
        return

    for tool in os.listdir(bin_dir):
        src = os.path.join(bin_dir, tool)
        dst = f"/usr/local/bin/{tool}"
        if not os.access(src, os.X_OK):
            continue
        if os.path.lexists(dst):
            if os.path.islink(dst):
                os.remove(dst)
            else:
                print(f"  Warning: {dst} exists and is not a symlink, skipping")
                continue
        print(f"  Linking {tool} -> {dst}")
        os.symlink(os.path.abspath(src), dst)


def install_dependencies() -> None:
    """Symlink host-tools/bin into /usr/local/bin and ensure nvidia-gpu-tools is available.

    A missing CLI is installed from the bundled wheel under ``host-tools/scripts/gpu-tools/`` (an L0
    component not in this repository). Must run as root.
    """
    if os.geteuid() != 0:
        print("Error: install_dependencies must run as root (sudo).", file=sys.stderr)
        sys.exit(1)

    print("\n=== Install dependencies ===\n")
    _symlink_host_bin_tools()
    print("\nEnsuring nvidia-gpu-tools (bundled wheel if missing)...")
    from chutes.guest.gpu.tools import ensure_gpu_tools_available

    ensure_gpu_tools_available()
    print("\nDone.\n")
