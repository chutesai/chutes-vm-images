#!/usr/bin/env python3
"""The development-only provisioned-base checkpoint of cpu-tee-vm.yml and gpu-tee-vm.yml.

With ``-e build_checkpoint=dev`` (development identities only) the build guest's disk at the
checkpoint cut, after Common Setup and the pinned-runtime play (GPU: after the gpu play and its
pinned-runtime play), is kept in a root-only store under a key over every input the code before the
cut reads. A later build with the same key resumes from it and writes a signed development build
record. Production builds never set the mode and never read the store.

The store is ``<store>/<key>/{base.qcow2, checkpoint.json}`` (root:root 0700, files 0444); entries
are written under ``<store>/.tmp-<key>-<pid>/`` and renamed into place. The build-checkpoint role's
tasks call the subcommands; each prints one JSON document.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import glob
import grp
import hashlib
import importlib.util
import json
import os
import platform
import pwd
import re
import shutil
import socket
import ssl
import stat
import subprocess  # nosec B404
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
KEY_SCHEMA = "chutes.build-checkpoint-key.v1"
ENTRY_SCHEMA = "chutes.build-checkpoint.v1"
RECORD_SCHEMA = "chutes.dev-build-record.v1"
# A GPU build phase has no provenance or CPU build identity, so its record has its own schema (dev only,
# no consumer).
GPU_RECORD_SCHEMA = "chutes.dev-gpu-build-record.v1"
# Bump when the cut, commit or resume procedure changes, so every key changes (the code is hashed too).
PROCEDURE_VERSION = "cut-b.3"
# Units that write the root on every boot. The cut masks them so the resume boot runs none; they are
# unmasked afterwards with their cut-time enablement and never started. Each value names the trace.
RESUME_MASKED_UNITS = {
    "dmesg.service": (
        "its ExecStartPre savelog rotates /var/log/dmesg on every boot (WantedBy=multi-user.target): "
        "var/log/dmesg.0"
    ),
    "systemd-update-done.service": (
        "rewrites etc/.updated and var/.updated with /usr's mtime (ConditionNeedsUpdate=|/etc |/var: "
        "the common role and the pinned runtime changed /usr after the first boot)"
    ),
}
# Units the pinned-runtime play retires (stops, disables, masks). The cut requires them masked and
# stopped; the resume must find them still masked and never started (dockerd's start writes the root).
RESUME_RETIRED_UNITS = {
    "docker.service": (
        "retired before the cut (masked, disabled, stopped); dockerd's start writes "
        "var/lib/docker/buildkit/cache.db and var/lib/docker/volumes/metadata.db"
    ),
    "docker.socket": (
        "retired before the cut (masked, disabled, stopped); docker.service Requires= it, and a "
        "listening socket would start dockerd on a connection to /run/docker.sock"
    ),
}
# tmpfiles.d configs whose boot-only ("!") lines would create root paths a scratch build never has.
# The cut masks each with a /dev/null link in /etc/tmpfiles.d for the resume boot; the resume removes it.
RESUME_MASKED_TMPFILES = {
    "podman.conf": {
        "reason": (
            "usr/lib/tmpfiles.d/podman.conf (the pinned Podman package): 'D! /var/lib/containers/storage/tmp' "
            "and 'D! /var/lib/cni/networks' create var/lib/containers and var/lib/cni on every boot"
        ),
        "traces": ("/var/lib/cni", "/var/lib/containers"),
    },
}
# NVIDIA units the gpu role enables after the only scratch boot. Package units are masked at the cut and
# unmasked after the resume, like RESUME_MASKED_UNITS.
GPU_RESUME_MASKED_UNITS = {
    **RESUME_MASKED_UNITS,
    "nvidia-persistenced.service": (
        "enabled by the gpu role after the scratch boot (roles/gpu/tasks/device-setup.yml 'Enable "
        "nvidia-persistenced for next boot'); started during the build before the cut, not by the role, in "
        "both paths alike; a resume boot would start it again (the package's unit file)"
    ),
    "nvidia-fabricmanager.service": (
        "enabled by the gpu role after the scratch boot (roles/gpu/tasks/device-setup.yml 'Configure NVIDIA "
        "Fabric Manager'); started during the build before the cut, not by the role, in both paths alike; "
        "a resume boot would start it again (the package's unit file)"
    ),
}
# Unit files the gpu role copies into /etc/systemd/system, where ``systemctl mask`` refuses them: the cut
# disables them and the resume re-enables them (no --now).
GPU_RESUME_DISABLED_UNITS = {
    "nvidia-persistenced-config.service": (
        "copied into /etc/systemd/system and enabled by the gpu role after the scratch boot, never started in a "
        "scratch build; a resume boot would start and fail it (nvidia-persistenced-config.sh: no NVIDIA GPU is "
        "bound in the build VM)"
    ),
    "nvidia-fabricmanager-mask.service": (
        "copied into /etc/systemd/system and enabled by the gpu role after the scratch boot, never started in a "
        "scratch build; without an NVSwitch a resume boot's start runs `systemctl mask --runtime "
        "nvidia-fabricmanager`, which outlives the cut's persistent unmask"
    ),
}
UNIT_CLASSES = {
    "cpu": {
        "masked": RESUME_MASKED_UNITS,
        "disabled": {},
        "retired": RESUME_RETIRED_UNITS,
    },
    "gpu": {
        "masked": GPU_RESUME_MASKED_UNITS,
        "disabled": GPU_RESUME_DISABLED_UNITS,
        "retired": RESUME_RETIRED_UNITS,
    },
}
# The enablement (UnitFileState) a writer unit may have at the cut; any other refuses the cut.
UNMASKED_STATES = ("disabled", "enabled", "indirect", "static")
# FragmentPath: the cut refuses a masked-set unit whose file is under /etc/systemd/system or /run (mask
# refuses it there) and a disabled-set unit whose file is not /etc/systemd/system/<name>.
UNIT_PROPERTIES = (
    "Id",
    "LoadState",
    "UnitFileState",
    "ActiveState",
    "ActiveEnterTimestampMonotonic",
    "InactiveExitTimestampMonotonic",
    "FragmentPath",
)
# The local unit files' directory (the disabled set's) and the directories a masked-set unit's file may not be in.
LOCAL_UNIT_DIRECTORY = "/etc/systemd/system/"
NOT_PACKAGE_UNIT_DIRECTORIES = (LOCAL_UNIT_DIRECTORY, "/run/")
# A unit that has not been started in this boot: inactive, never active, never left inactive.
ACTIVITY_PROPERTIES = (
    "ActiveState",
    "ActiveEnterTimestampMonotonic",
    "InactiveExitTimestampMonotonic",
)
PINNED_RUNTIME_PLAY = "Install the pinned runtime before the checkpoint cut"
CUT = {
    "after_play": PINNED_RUNTIME_PLAY,
    "play_index": 4,
    "shutdown": "virsh shutdown, clean",
    "resume_boot_masked_units": sorted(RESUME_MASKED_UNITS),
    "resume_boot_retired_units": sorted(RESUME_RETIRED_UNITS),
    "resume_boot_masked_tmpfiles": sorted(RESUME_MASKED_TMPFILES),
}
# gpu-tee-vm.yml's checkpoint cut follows its own pinned-runtime play, after the gpu play.
GPU_PINNED_RUNTIME_PLAY = "Install the pinned runtime after the NVIDIA closure"
GPU_CUT = {
    "after_play": GPU_PINNED_RUNTIME_PLAY,
    "play_index": 5,
    "shutdown": "virsh shutdown, clean",
    "resume_boot_masked_units": sorted(GPU_RESUME_MASKED_UNITS),
    "resume_boot_disabled_units": sorted(GPU_RESUME_DISABLED_UNITS),
    "resume_boot_retired_units": sorted(RESUME_RETIRED_UNITS),
    "resume_boot_masked_tmpfiles": sorted(RESUME_MASKED_TMPFILES),
}
CUTS = {"cpu": CUT, "gpu": GPU_CUT}
# NVIDIA's live CUDA index, the flat apt source the locked cuda-keyring deb installs. It is not
# snapshotted, so the key binds its InRelease's sha256 and the cut commits only if the guest's copy matches.
NVIDIA_APT_SOURCE = "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu{major}{minor}/x86_64/"
UNDEFINED = "__build_checkpoint_undefined__"
KEY_RE = re.compile(r"[0-9a-f]{64}\Z")
ENTRY_FILES = ("base.qcow2", "checkpoint.json")
MARKER = "BUILD-CHECKPOINT"

# The variables the code before the cut reads, keyed by resolved value so an inline -e is bound too.
# ALLOWED_UNKEYED names the rest.
KEYED_VARIABLES = (
    # rendered values
    "apt_mirror",
    "effective_apt_mirror_url",
    # the build-time apt fetch URL (run-vm and the common role write it into the guest's sources and lists)
    "apt_fetch_base_url",
    "effective_apt_fetch_url",
    "base_img_resize",
    "ubuntu_base_image_url",
    "ubuntu_base_image_sha256",
    "system_packages",
    "ubuntu_major",
    "ubuntu_minor",
    "guest_hwe_kernel_version",
    "guest_native_kernel_release",
    "guest_native_kernel_version",
    # a class's packaged kernel (version, package URLs and digests), which run-vm installs before the first boot
    "guest_packaged_kernel",
    "cpu_only",
    "provider",
    "chutes_byovm",
    "swap_disable",
    "timezone",
    "ipv6_enabled",
    "build_vm_ram",
    "build_vm_vcpus",
    "build_vm_mac",
    "debug_build",
    "gpu_artifact",
    "libvirt_image_dir",
    # the build VM's address, the cache switches
    "build_vm_ip",
    "no_cache",
    "build_apt_cache_dir",
    # the file-naming variables (their contents are keyed under "files")
    "guest_kernel_bzimage_src",
    "guest_kernel_lock_path",
    "ssh_public_key_path",
    "cpu_build_inputs_lock_path",
    # every other variable the code before the checkpoint cut references
    "ansible_path_apt_conf",
    "base_img_path",
    "build_env",
    "build_img_path",
    "gpu_build_binding_sha256",
    "gpu_img_path",
    "img_dir",
    "prepared_img_path",
    "ssh_private_key_path",
    "user_data_file",
    "vm_name",
    "vnc_port",
    "vm_version",
    "final_img_path",
    # the checkpoint mode's own inputs
    "build_checkpoint",
    "build_checkpoint_admitted",
    "build_checkpoint_store",
    # the resolved inputs and conditions of the pinned runtime
    "cosign_version",
    "cosign_amd64_deb_sha256",
    "podman_package_version",
    "podman_package_base_url",
    "podman_amd64_deb_sha256",
    "chutes_ingress_min_nft_version",
    "owner_connect",
    "guest_python_archive_sha256",
    "guest_python_expected_sha256",
    # the CPython archive's path (its content is keyed under "files")
    "guest_python_archive_src",
    # the GPU class lock the CPython digest lookup reads (content keyed under "files"; unset in a CPU build)
    "gpu_build_inputs_manifest_src",
    # what those roles' support files derive from (run-vm's defaults: charts_dir, logfile and
    # cloud_init_dir from repo_root, user_data_file from cloud_init_dir)
    "repo_root",
    "cloud_init_dir",
    # the GPU plays' resolved values before the cut (a default out of scope at the lookup resolves to the
    # sentinel; roles/gpu is hashed as code) and the NVIDIA evidence runtime's archive path and owner digest
    "nvidia_pkg_version",
    "cuda_version",
    "nvidia_container_toolkit_version",
    "nvlsm_version",
    "gpu_required_driver_packages",
    "gpu_required_driver_support_packages",
    "gpu_required_container_packages",
    "gpu_nvidia_repo_base_url",
    "manage_nvidia_drivers",
    "skip_cuda",
    "blacklist_nvidia_drm",
    "reboot_on_driver_upgrade",
    "nvevidence_python_archive_src",
    "nvevidence_python_archive_sha256",
    "nvevidence_python_expected_sha256",
)
# Controller files named by a keyed variable, hashed by content ("--file NAME=PATH"; the role renders
# each path in Ansible, so ssh_public_key_path is expanded as its lookup expands it).
KEYED_FILES = {
    "guest_kernel_lock": "guest_kernel_lock_path",
    "guest_kernel_bzimage": "guest_kernel_bzimage_src",
    "builder_ssh_public_key": "ssh_public_key_path",
    "cpu_build_inputs_lock": "cpu_build_inputs_lock_path",
    "guest_python_archive": "guest_python_archive_src",
    "gpu_build_inputs_manifest": "gpu_build_inputs_manifest_src",
    # the NVIDIA evidence runtime's CPython 3.12 archive (installed before the checkpoint cut)
    "nvevidence_python_archive": "nvevidence_python_archive_src",
}
# Fixed controller files the code before the checkpoint cut reads.
FIXED_FILES = {"libvirt_qemu_conf": "/etc/libvirt/qemu.conf"}
# with_fileglob runs on the controller: the matching paths are what common deletes in the guest.
FILEGLOBS = {"apt_proxy_conf": "/etc/apt/apt.conf.d/*proxy*"}
# Code, relative to the repository: every file under these directories (bytecode excluded; an
# absent optional directory is keyed as absent) and these files.
CODE_DIRS = (
    "ansible/guest/roles/run-vm",
    "ansible/guest/roles/common",
    "ansible/guest/roles/build-checkpoint",
    "ansible/guest/handlers",
    "ansible/guest/playbooks/group_vars",
    # cosign's role whole, and the defaults (out of scope at the lookup) of every role whose task files the
    # pinned-runtime play includes and that has any (guest-services has none); chutes-ingress-policy's
    # hold the keyed chutes_ingress_min_nft_version
    "ansible/guest/roles/cosign",
    "ansible/guest/roles/chutes-agent/defaults",
    "ansible/guest/roles/chutes-ingress-policy/defaults",
    "ansible/guest/roles/chutes-provision/defaults",
    # the gpu role whole (tasks, defaults and the unit files and scripts it copies)
    "ansible/guest/roles/gpu",
)
OPTIONAL_CODE_DIRS = (
    "ansible/guest/playbooks/host_vars",
    "ansible/guest/group_vars",
    "ansible/guest/host_vars",
)
CODE_FILES = (
    "guest-tools/scripts/build-checkpoint.py",
    "guest-tools/scripts/apt-archive-cache.py",
    "ansible/guest/playbooks/cpu-tee-vm.yml",
    "ansible/guest/vars/cpu-release.yml",
    "ansible/guest/ansible.cfg",
    "ansible/guest/VERSION",
    # the lock render's inputs: the guest virtualenv's lock (with its pyproject) and the renderer
    "src/poetry.lock",
    "src/pyproject.toml",
    "guest-tools/scripts/poetry-lock-requirements.py",
    # the task files the pinned-runtime play includes
    "ansible/guest/roles/guest-services/tasks/install-guest-pinned-runtime.yml",
    "ansible/guest/roles/guest-services/tasks/install-guest-services-deps.yml",
    "ansible/guest/roles/guest-services/tasks/install-guest-runtime.yml",
    "ansible/guest/roles/chutes-agent/tasks/firewall-dependency.yml",
    "ansible/guest/roles/chutes-agent/tasks/container-runtime.yml",
    "ansible/guest/roles/chutes-provision/tasks/wireguard.yml",
    # the GPU playbook, the DKMS check the gpu role runs by `script`, the NVIDIA evidence
    # runtime's task files and lock, and both committed GPU class locks
    "ansible/guest/playbooks/gpu-tee-vm.yml",
    "guest-tools/scripts/verify-dkms-unsigned.py",
    "ansible/guest/roles/guest-services/tasks/install-nvevidence-pinned-runtime.yml",
    "ansible/guest/roles/guest-services/tasks/install-nvevidence-cli.yml",
    "nvevidence/poetry.lock",
    "guest-tools/build-inputs/gpu-1.14.0.json",
    "guest-tools/build-inputs/gpu-snp-1.14.0.json",
)
# Directories Ansible loads beside each inventory file (for every host, the build guest included): hashed
# whole, or keyed as absent. An inventory directory's are in its hashed tree; the playbook's are code.
INVENTORY_VAR_DIRS = ("group_vars", "host_vars")
# The environment the code before the checkpoint cut reads (the role passes Ansible's env lookups).
# DEBUG: run-vm's default debug reads it.
KEYED_ENV = ("NO_CACHE", "CHUTES_BUILD_APT_CACHE_DIR", "DEBUG")
# Builder packages whose versions the key binds.
HOST_PACKAGES = (
    "cloud-image-utils",
    "dhcpcd-base",
    "e2fsprogs",
    "genisoimage",
    "isc-dhcp-client",
    "libguestfs-tools",
    "libguestfs0",
    "libvirt-daemon",
    "libvirt-daemon-system",
    "libvirt0",
    "ovmf",
    "qemu-system-x86",
    "qemu-utils",
    "seabios",
    "supermin",
    "virtinst",
)
# Unkeyed names the code before the cut reads, each with its reason. An extra-var of any of them refuses
# the lookup (inventories and vars files are hashed whole), so each value comes from this run.
ALLOWED_UNKEYED = {
    # registered results
    "_common_apt_scratch": "registered: the cache branch's temporary directory",
    "_common_apt_seed": "registered: the cache branch's seed output",
    "_run_vm_apt_scratch": "registered: the cache branch's temporary directory",
    "_run_vm_apt_seed_log": "registered: the cache branch's seed log",
    "_run_vm_apt_store": "registered: the cache branch's store output",
    "_run_vm_kernel_download": "registered: the packaged kernel's downloads (checked against the keyed digests)",
    "_run_vm_kernel_scratch": "registered: the packaged kernel's temporary directory",
    "_build_checkpoint_names": "registered: this tool's names output",
    "_build_checkpoint_guest_names": "registered: this tool's names output (the build guest's scope)",
    "_build_checkpoint_guest_scope": "registered: this tool's guest-scope output",
    "_build_checkpoint_lookup": "registered: this tool's lookup output",
    "_build_checkpoint_stage": "registered: this tool's stage output",
    "_build_checkpoint_overlay": "registered: this tool's overlay output",
    "_build_checkpoint_commit": "registered: this tool's commit output",
    "_build_checkpoint_inrelease_cut": "registered: the guest's InRelease digests at the cut",
    "_build_checkpoint_boot": "registered: this tool's boot-report output",
    "_build_checkpoint_shutdown": "registered: the guest's shutdown wait",
    "_build_checkpoint_running": "registered: the guest's start wait",
    "_build_checkpoint_units_cut": "registered: the guest's systemctl show of the writer units at the cut",
    "_build_checkpoint_units_checked": "registered: this tool's resume-units output at the cut",
    "_build_checkpoint_units_resumed": "registered: the guest's systemctl show after the resume boot",
    "_build_checkpoint_units_unmasked": "registered: the guest's systemctl show after the unmask",
    "_build_checkpoint_units_report": "registered: this tool's resume-units output after the unmask",
    "_build_checkpoint_tmpfiles_cut": "registered: the guest's tmpfiles writers at the cut",
    "_build_checkpoint_tmpfiles_resumed": "registered: the guest's tmpfiles writers after the resume boot",
    "_build_checkpoint_tmpfiles_unmasked": "registered: the guest's tmpfiles writers after the unmask",
    "_build_checkpoint_tmpfiles_report": "registered: this tool's resume-tmpfiles output after the unmask",
    # the shared cut.yml and unmask.yml
    "_build_checkpoint_unit_sets": "registered: this tool's units output (the class's resume unit sets)",
    "_build_checkpoint_enabled_start": "registered: the guest's enabled units at its scratch boot (a GPU miss)",
    "_build_checkpoint_enabled_cut": "registered: the guest's enabled units at the cut and their show (a GPU miss)",
    "_build_checkpoint_enabled_report": "registered: this tool's enabled-units output (a GPU miss)",
    "_build_checkpoint_commit_gpu": "registered: this tool's commit output (a GPU miss)",
    "apparmor_enabled": "registered: a guest stat",
    "apparmor_status": "registered: a guest command",
    "apt_files_to_remove": "registered: a guest find",
    "benchmarked_mirror": (
        "registered: the common role's mirror benchmark, which runs only with an empty apt_mirror: "
        "never in this mode (play 1's admission, the lookup and guest-scope refuse an empty or "
        "unresolved apt_mirror, require_set_apt_mirror)"
    ),
    "benchmarked_mirror_host": (
        "registered: run-vm's mirror benchmark (keyed via effective_apt_mirror_url), which runs only "
        "with an empty apt_mirror: never in this mode (require_set_apt_mirror)"
    ),
    "br_module_check": "registered: a guest command",
    "br_module_load": "registered: a guest modprobe",
    "build_image": "registered: a host stat of the keyed build_img_path",
    "cosign_download": "registered: the cosign .deb download (its keyed sha256 checked)",
    "cosign_install": "registered: the cosign .deb install",
    "cosign_version_output": "registered: the installed cosign's version",
    "gpu_img_stat": "registered: a host stat of the keyed gpu_img_path",
    "guest_kernel_divert": "registered: a guest dpkg-divert",
    "guest_kernel_staged": "registered: a guest stat",
    "kvm_check": "registered: kvm-ok (keyed as builder.virt_type)",
    "lambda_file_backup": "registered: a guest stat",
    "lambda_version_file": "registered: a guest stat",
    "modprobe_result": "registered: a guest modprobe",
    "overlay_result": "registered: a guest modprobe",
    "prepared_img_stat": "registered: a host stat of the keyed prepared_img_path",
    "reservation_result": "registered: virsh net-update",
    "guest_pinned_runtime_dir": "registered: the pinned runtime's guest staging directory (a tempfile)",
    "guest_python_archive": "registered: a guest stat of the staged CPython archive (checked against the keyed digest)",
    "sysctl_result": "registered: a guest sysctl",
    "virt_install_result": "registered: virt-install",
    "virt_start_result": "registered: virsh start",
    "virtqemud_restart": "registered: the libvirt restart handler",
    "vm_exists": "registered: virsh list",
    "vm_running": "registered: virsh list",
    # loop variables
    "item": "loop variable",
    # set_fact results derived from keyed values or from facts
    "build_checkpoint_hit": "set_fact: the lookup result of the key",
    "build_checkpoint_key": "set_fact: the key itself",
    "build_checkpoint_manifest": "set_fact: the key's manifest",
    "build_checkpoint_inrelease": "set_fact: the InRelease digests of the cut",
    "build_checkpoint_guest_scope": (
        "set_fact: the build guest's resolved keyed values and the digests of the files they name "
        "(this tool's guest-scope output)"
    ),
    "build_checkpoint_resume_units": (
        "set_fact: the writer units' enablement at the cut (this tool's resume-units output, or "
        "checkpoint.json's on a hit)"
    ),
    "lambda_packages_list": "set_fact: from the guest's package facts",
    "qemu_group": "set_fact: from the keyed /etc/libvirt/qemu.conf",
    "qemu_user": "set_fact: from the keyed /etc/libvirt/qemu.conf",
    "start_img_path": "set_fact: from gpu_img_stat and the keyed no_cache, gpu_img_path, prepared_img_path",
    "virt_type": "set_fact: from kvm-ok (keyed as builder.virt_type; boot-report requires them equal)",
    # task and block vars derived from keyed values
    "guest_kernel_diverted_image": "block var: from the keyed kernel release variables",
    "guest_kernel_lock": "block var: the keyed guest_kernel_lock_path's content",
    "guest_kernel_locked_image": "block var: from the keyed kernel release variables",
    "guest_kernel_release_of_class": "block var: from the keyed cpu_only, ubuntu_major and kernel versions",
    "_build_checkpoint_result": "task var: this tool's lookup or commit output",
    "_build_checkpoint_variables": "task var: this tool's names output",
    "_build_checkpoint_staged": "task var: libvirt_image_dir/vm_name-base.qcow2 (keyed parts)",
    "_build_checkpoint_tool": "task var: this tool's path under playbook_dir",
    "guest_runtime_archive_dir": "task var: the pinned runtime's staging dir (guest_pinned_runtime_dir)",
    "guest_runtime_lock_dir": "task var: the pinned runtime's staging dir (guest_pinned_runtime_dir)",
    # Ansible magic and fact variables
    "ansible_distribution": "fact: gathered by Common Setup",
    "ansible_facts": "fact: gathered and package facts",
    "ansible_playbook_python": "magic: the controller interpreter (keyed as builder.python)",
    "ansible_version": "magic: ansible-core (keyed as builder.ansible_core)",
    "groups": "magic: inventory groups",
    "hostvars": "magic: host variables",
    "playbook_dir": "magic: the playbook directory (code under it is hashed)",
}
# Unkeyed names only the GPU code before the cut reads, refused as extra-vars like ALLOWED_UNKEYED.
GPU_ALLOWED_UNKEYED: dict[str, str] = {
    # registered results of the gpu role (roles/gpu/tasks/device-setup.yml)
    "dkms_verify": "registered: the guest's dkms status check",
    "docker_daemon_json": "registered: a guest stat",
    "docker_runtime_configure": "registered: the guest's nvidia-ctk runtime configure",
    "driver_install": "registered: the guest's exact NVIDIA closure install",
    "nvidia_container_toolkit_packages": "registered: the guest's dpkg-query of the toolkit",
    "nvidia_lkca_stat": "registered: a guest stat",
    "nvidia_package_versions": "registered: the guest's dpkg-query of the closure",
    "nvidia_packages": "registered: the guest's installed CUDA/NVIDIA package list",
    "nvidia_support_package_versions": "registered: the guest's dpkg-query of the support packages",
    "target_driver_installed": "registered: the guest's dpkg -s of nvidia-dkms-open",
    # registered results of the NVIDIA evidence runtime
    # (roles/guest-services/tasks/install-nvevidence-pinned-runtime.yml)
    "nvevidence_pinned_runtime_dir": "registered: the evidence runtime's guest staging directory (a tempfile)",
    "nvevidence_python_archive": (
        "registered: a guest stat of the staged CPython 3.12 archive (checked against the keyed digest)"
    ),
    "nvevidence_python_archive_dir": "registered: the CPython 3.12 archive's guest directory (a tempfile)",
    # block vars and loop variables
    "nvidia_required_packages": "block var: the closure's names at the keyed nvidia_pkg_version",
    "nvidia_locked_packages": "block var: literal names, filenames and sha256s (roles/gpu, hashed as code)",
    "nvidia_support_locked_packages": (
        "block var: literal names, filenames and sha256s (roles/gpu, hashed as code)"
    ),
    "package": (
        "loop variable: the Jinja for loop over the keyed gpu_required_driver_support_packages (the version pin)"
    ),
    # facts
    "ansible_kernel": (
        "fact: the build guest's running kernel release (the headers, the DKMS target, the DKMS check's "
        "--kernel), equal to the keyed guest_native_kernel_release on both paths (the locked bzImage has the "
        "archive kernel's release)"
    ),
}
ALL_ALLOWED_UNKEYED = {**ALLOWED_UNKEYED, **GPU_ALLOWED_UNKEYED}


class CheckpointError(RuntimeError):
    """A refusal: the build stops."""


def _canonical(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(8 * 1024 * 1024)
            if not chunk:
                return digest.hexdigest()
            digest.update(chunk)


def _today() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# --- the key ---------------------------------------------------------------------------------------


def _repo_name(path: Path, repo_root: Path) -> str:
    resolved = path.resolve()
    return (
        str(resolved.relative_to(repo_root))
        if resolved.is_relative_to(repo_root)
        else str(resolved)
    )


def _tree_files(directory: Path) -> list[Path]:
    files = []
    for path in sorted(directory.rglob("*")):
        if "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        if path.is_symlink():
            raise CheckpointError(f"a symlink in keyed code is refused: {path}")
        if path.is_file():
            files.append(path)
    return files


def code_digests(repo_root: Path) -> dict[str, str]:
    code: dict[str, str] = {}
    for name in CODE_DIRS + OPTIONAL_CODE_DIRS:
        directory = repo_root / name
        if not directory.is_dir():
            if name in CODE_DIRS:
                raise CheckpointError(f"keyed code directory missing: {directory}")
            code[name + "/"] = "absent"
            continue
        for path in _tree_files(directory):
            code[str(path.relative_to(repo_root))] = sha256_file(path)
    for name in CODE_FILES:
        path = repo_root / name
        if not path.is_file() or path.is_symlink():
            raise CheckpointError(f"keyed code file missing: {path}")
        code[name] = sha256_file(path)
    return code


def _source_digests(paths: list[str], kind: str, repo_root: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for raw in paths:
        path = Path(raw)
        if not path.is_absolute():
            raise CheckpointError(f"{kind} {raw!r} is not an absolute path")
        if path.is_dir():
            for member in _tree_files(path):
                out[f"{kind}:{_repo_name(member, repo_root)}"] = sha256_file(member)
        elif path.is_file():
            out[f"{kind}:{_repo_name(path, repo_root)}"] = sha256_file(path)
        else:
            raise CheckpointError(f"{kind} {raw} is not a file or directory")
    return out


def _inventory_var_digests(paths: list[str], repo_root: Path) -> dict[str, str]:
    """INVENTORY_VAR_DIRS beside every inventory file source (a secondary inventory's host_vars/
    could otherwise set the build guest's variables unhashed).
    """
    out: dict[str, str] = {}
    for raw in paths:
        path = Path(raw)
        if not path.is_file():
            continue  # a directory source's own variable directories are in its tree
        for name in INVENTORY_VAR_DIRS:
            directory = path.parent / name
            if not directory.is_dir():
                out[f"inventory_vars:{_repo_name(directory, repo_root)}/"] = "absent"
                continue
            out[f"inventory_vars:{_repo_name(directory, repo_root)}/"] = "present"
            for member in _tree_files(directory):
                out[f"inventory_vars:{_repo_name(member, repo_root)}"] = sha256_file(
                    member
                )
    return out


def file_digests(files: dict[str, str]) -> dict[str, str]:
    if set(files) != set(KEYED_FILES):
        raise CheckpointError(
            f"--file names {sorted(files)} are not the keyed files {sorted(KEYED_FILES)}"
        )
    out = {}
    for name, value in sorted(files.items()):
        if not value:
            out[name] = "unset"
            continue
        path = Path(value)
        if not path.is_file():
            raise CheckpointError(f"keyed file {name} ({value}) is not a file")
        out[name] = sha256_file(path)
    for name, value in sorted(FIXED_FILES.items()):
        path = Path(value)
        out[name] = sha256_file(path) if path.is_file() else "absent"
    return out


def builder_facts(ansible_core: str, virt_type: str | None = None) -> dict[str, Any]:
    # dpkg-query exits 1 when a package is unknown; it still prints every installed one.
    listing = subprocess.run(  # nosec B603 B607
        ["dpkg-query", "-W", "-f=${Package}\t${Status}\t${Version}\n", *HOST_PACKAGES],
        capture_output=True,
        text=True,
        check=False,
    )
    packages = dict.fromkeys(HOST_PACKAGES, "absent")
    for line in listing.stdout.splitlines():
        name, status, version = (line.split("\t") + ["", ""])[:3]
        if name in packages and status.endswith(" installed"):
            packages[name] = version
    galaxy = shutil.which("ansible-galaxy")
    if galaxy is None:
        raise CheckpointError(
            "ansible-galaxy is not on PATH (collection versions are keyed)"
        )
    listing = subprocess.run(  # nosec B603
        [galaxy, "collection", "list", "--format", "json"],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    if listing.returncode != 0:
        raise CheckpointError(
            f"ansible-galaxy collection list failed: {listing.stderr[-500:]}"
        )
    collections = {}
    for path, members in sorted(json.loads(listing.stdout or "{}").items()):
        for name, info in sorted(members.items()):
            collections[f"{path}/{name}"] = info.get("version")
    model = ""
    with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.startswith("model name"):
                model = line.split(":", 1)[1].strip()
                break
    if virt_type is None:
        kvm_ok = shutil.which("kvm-ok")
        rc = (
            subprocess.run(
                [kvm_ok], capture_output=True, check=False
            ).returncode  # nosec B603
            if kvm_ok
            else 1
        )
        virt_type = "kvm" if rc == 0 else "qemu"
    return {
        "ansible_core": ansible_core,
        "collections": collections,
        "python": {"executable": sys.executable, "version": sys.version},
        "packages": packages,
        "cpu_model": model,
        "host_kernel_release": platform.release(),
        "virt_type": virt_type,
    }


# --- the GPU class ---------------------------------------------------------------------------------


def ansible_true(value: Any) -> bool:
    """Ansible's ``| bool`` of a resolved value (the sentinel and every other string are false)."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value == 1
    return isinstance(value, str) and value.strip().lower() in (
        "yes",
        "on",
        "1",
        "true",
        "y",
        "t",
    )


def unit_class(values: dict[str, Any]) -> str:
    """The class of a key's resolved values: ``gpu`` for a gpu-tee-vm.yml build (``gpu_artifact``, which
    gpu-tee-vm.yml's first play requires and cpu-tee-vm.yml's refuses), else ``cpu``."""
    return "gpu" if ansible_true(values.get("gpu_artifact")) else "cpu"


# gpu_build_binding_sha256 changes with every commit and before the cut only host-side run-vm tasks and
# the GPU creator read it, so the key binds its form (a 64-hex digest); any other value is keyed as is.
FORM_KEYED = {"gpu_build_binding_sha256": "sha256-hex-form"}


def keyed_value(name: str, value: Any) -> Any:
    """A resolved value as the key and the build guest's scope bind it (the one form rule)."""
    if name in FORM_KEYED and isinstance(value, str) and KEY_RE.match(value):
        return FORM_KEYED[name]
    return value


def nvidia_source(values: dict[str, Any]) -> str:
    """The URL of NVIDIA's CUDA apt source the locked keyring installs, for the key's Ubuntu release."""
    major, minor = str(values.get("ubuntu_major", "")), str(
        values.get("ubuntu_minor", "")
    )
    if not (re.fullmatch(r"[0-9]{2}", major) and re.fullmatch(r"[0-9]{2}", minor)):
        raise CheckpointError(
            f"the GPU key needs the Ubuntu release (ubuntu_major {major!r}, ubuntu_minor {minor!r}) to name "
            "NVIDIA's index"
        )
    return NVIDIA_APT_SOURCE.format(major=major, minor=minor)


# apt's URItoFileName quotes these (QuoteString), every control, space and non-ASCII byte too, as %xx.
APT_QUOTED = frozenset('\\|{}[]<>"^~_=!@#$%^&*')


def nvidia_list_name(source: str) -> str:
    """apt's /var/lib/apt/lists name of a flat source's InRelease (URItoFileName: no scheme, apt's
    QuoteString, then '/' -> '_'): ``x86_64`` is ``x86%5f64``."""
    path = re.sub(r"^[a-z]+://", "", source + "InRelease").encode()
    quoted = "".join(
        (
            f"%{byte:02x}"
            if chr(byte) in APT_QUOTED or byte <= 0x20 or byte >= 0x7F
            else chr(byte)
        )
        for byte in path
    )
    return quoted.replace("/", "_")


def fetch_nvidia_inrelease(url: str, attempts: int = 3) -> bytes:
    """NVIDIA's InRelease over HTTPS with the system's trust store; a failed fetch refuses the lookup."""
    if not url.startswith("https://"):
        raise CheckpointError(f"NVIDIA's index is fetched over HTTPS only, not {url}")
    context = ssl.create_default_context()
    error: Exception | None = None
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(  # nosec B310: a fixed https:// URL
                url, timeout=60, context=context
            ) as response:
                if response.status != 200:
                    raise CheckpointError(f"{url} answered HTTP {response.status}")
                body = response.read()
            if not body.startswith(b"-----BEGIN PGP SIGNED MESSAGE-----"):
                raise CheckpointError(f"{url} is not a signed InRelease")
            return body
        except (OSError, CheckpointError) as exc:
            error = exc
            time.sleep(2 * (attempt + 1) if attempt + 1 < attempts else 0)
    raise CheckpointError(
        f"cannot fetch NVIDIA's index {url} (a GPU key binds it): {error}"
    )


def nvidia_index(values: dict[str, Any], fetch=None) -> tuple[str, list[str]]:
    """The key's ``nvidia_index`` (the sha256 of NVIDIA's InRelease; ``absent`` for a CPU build) and its
    report lines (the URL, the digest and the InRelease's Date)."""
    if unit_class(values) != "gpu":
        return "absent", []
    url = nvidia_source(values) + "InRelease"
    body = (fetch or fetch_nvidia_inrelease)(url)
    digest = hashlib.sha256(body).hexdigest()
    date = next(
        (
            line.split(":", 1)[1].strip()
            for line in body.decode("utf-8", errors="replace").splitlines()
            if line.startswith("Date:")
        ),
        "none",
    )
    return digest, [
        f"{MARKER} nvidia_index {digest} {url} Date: {date} (the cut commits only over this InRelease)"
    ]


def build_manifest(
    *,
    repo_root: Path,
    values: dict[str, Any],
    files: dict[str, str],
    env: dict[str, str],
    inventory_sources: list[str],
    extra_vars_files: list[str],
    ansible_config: str,
    builder: dict[str, Any],
    utc_day: str,
    nvidia_index: str = "absent",
) -> dict[str, Any]:
    if set(values) != set(KEYED_VARIABLES):
        missing = sorted(set(KEYED_VARIABLES) - set(values))
        extra = sorted(set(values) - set(KEYED_VARIABLES))
        raise CheckpointError(
            f"resolved values do not match the keyed variables: missing {missing}, extra {extra}"
        )
    if unit_class(values) == "gpu":
        if not KEY_RE.match(str(nvidia_index)):
            raise CheckpointError(
                f"a GPU key binds NVIDIA's index (the sha256 of its InRelease), not {nvidia_index!r}"
            )
    elif nvidia_index != "absent":
        raise CheckpointError(
            "only a GPU key binds NVIDIA's index (a CPU build installs nothing from it)"
        )
    if set(env) != set(KEYED_ENV):
        raise CheckpointError(
            f"env {sorted(env)} is not the keyed environment {sorted(KEYED_ENV)}"
        )
    if not inventory_sources:
        raise CheckpointError("no inventory source")
    sources = _source_digests(inventory_sources, "inventory", repo_root)
    sources.update(_inventory_var_digests(inventory_sources, repo_root))
    sources.update(_source_digests(extra_vars_files, "extra_vars_file", repo_root))
    if ansible_config:
        sources.update(_source_digests([ansible_config], "ansible_config", repo_root))
    else:
        sources["ansible_config"] = "none"
    return {
        "schema": KEY_SCHEMA,
        "procedure_version": PROCEDURE_VERSION,
        "utc_day": utc_day,
        "code": code_digests(repo_root),
        "sources": sources,
        "values": {name: keyed_value(name, values[name]) for name in sorted(values)},
        "files": file_digests(files),
        "fileglobs": {
            name: sorted(glob.glob(pattern))
            for name, pattern in sorted(FILEGLOBS.items())
        },
        "env": {
            "NO_CACHE": env["NO_CACHE"],
            "CHUTES_BUILD_APT_CACHE_DIR_set": bool(env["CHUTES_BUILD_APT_CACHE_DIR"]),
            "CHUTES_BUILD_APT_CACHE_DIR": env["CHUTES_BUILD_APT_CACHE_DIR"],
            "DEBUG": env["DEBUG"],
        },
        "builder": builder,
        "nvidia_index": nvidia_index,
    }


def key_of(manifest: dict[str, Any]) -> str:
    return _digest(manifest)


def component_lines(manifest: dict[str, Any]) -> list[str]:
    """One log line per key component: ``BUILD-CHECKPOINT component <section>/<name> <sha256>``."""
    lines = []
    for section in sorted(manifest):
        value = manifest[section]
        if isinstance(value, dict):
            for name in sorted(value):
                lines.append(
                    f"{MARKER} component {section}/{name} {_digest(value[name])}"
                )
        else:
            lines.append(f"{MARKER} component {section} {_digest(value)}")
    return lines


# The key binds a full run. A tag, skip-tag, start-at-task, step or limit selection could leave work
# before the cut out yet commit under the full run's key, so the lookup refuses any selection.
FULL_RUN = {
    "tags": ["all"],
    "skip_tags": [],
    "start_at_task": "",
    "step": False,
    "subset": "",
}


def require_full_run(selection: Any) -> None:
    if not isinstance(selection, dict) or set(selection) != set(FULL_RUN):
        raise CheckpointError(
            f"the run's selection {selection!r} does not name exactly {sorted(FULL_RUN)}"
        )
    partial = {
        name: selection[name]
        for name in sorted(FULL_RUN)
        if _canonical(selection[name]) != _canonical(FULL_RUN[name])
    }
    if partial:
        raise CheckpointError(
            "build_checkpoint needs a full run (every play, task and host): a tag, skip-tag, "
            "start-at-task, step or limit selection can leave pre-cut work out of the checkpoint a "
            f"full run's key would name; this run selects {partial}"
        )


def refuse_internal_extra_vars(names: list[str]) -> None:
    internal = sorted(
        name
        for name in names
        if name in ALL_ALLOWED_UNKEYED
        or name.startswith("_build_checkpoint")
        or name == "build_checkpoint_admitted"
    )
    if internal:
        raise CheckpointError(
            "an extra-var sets a name the pre-cut code derives itself (the key does not bind it): "
            + ", ".join(internal)
        )


# The development gates read cpu_build_identity (a set_fact) and build_checkpoint_admitted; an
# extra-var outranks a set_fact, so the gates refuse a run whose extra-vars set either.
GATE_FACTS = ("build_checkpoint_admitted", "cpu_build_identity")
# The gates' own task vars and registers use this prefix; an extra-var outranks them too, so the gates
# refuse any extra-var with it.
GATE_HELPER_PREFIX = "_build_checkpoint"


def refuse_gate_extra_vars(names: list[str]) -> None:
    forged = sorted(set(names) & set(GATE_FACTS))
    helpers = sorted({name for name in names if name.startswith(GATE_HELPER_PREFIX)})
    refusals = []
    if forged:
        refusals.append(
            "an extra-var sets a fact cpu-tee-vm.yml's first play derives for the development gates "
            "(the build checkpoint's admission and in-run GCP signing read the recorded identity, never "
            "an extra-var): " + ", ".join(forged)
        )
    if helpers:
        refusals.append(
            f"an extra-var sets a {GATE_HELPER_PREFIX}* variable of the development gates' and the keyed "
            "checkpoint's own tasks (a task var or a register, over which an extra-var has precedence): "
            + ", ".join(helpers)
        )
    if refusals:
        raise CheckpointError("; ".join(refusals))


# With an empty apt_mirror, run-vm and the common role each pick a mirror by benchmark after the key
# and the guest scope are taken, so the mode requires a set apt_mirror.


def require_set_apt_mirror(values: dict[str, Any], scope: str) -> None:
    if not isinstance(values, dict):
        raise CheckpointError(
            f"{scope}'s resolved values are not a mapping: {values!r}"
        )
    mirror = values.get("apt_mirror", UNDEFINED)
    if mirror == UNDEFINED or not mirror:
        resolved = (
            "does not define apt_mirror (the roles' default is empty)"
            if mirror == UNDEFINED
            else f"resolves apt_mirror to {mirror!r}"
        )
        raise CheckpointError(
            f"{scope} {resolved}: build_checkpoint needs a set apt_mirror. Automatic mirror selection "
            "is refused: run-vm and the common role would each pick the fastest public mirror by a "
            "benchmark that neither the key nor the build guest's scope binds, so a hit could resume over "
            "another mirror's apt sources"
        )


# --- the build guest's scope ------------------------------------------------------------------------
# The guest plays can resolve KEYED_VARIABLES differently (guest group or host vars). Common Setup's
# first task resolves them again; a miss commits that scope, a hit refuses unless it is the entry's.


def guest_scope(values: dict[str, Any], files: dict[str, str]) -> dict[str, Any]:
    if set(values) != set(KEYED_VARIABLES):
        missing = sorted(set(KEYED_VARIABLES) - set(values))
        extra = sorted(set(values) - set(KEYED_VARIABLES))
        raise CheckpointError(
            f"the build guest's values do not match the keyed variables: missing {missing}, extra {extra}"
        )
    # The guest plays' checkpoint tasks (the InRelease check of Cleanup VM state) run only where the
    # guest resolves the mode itself: the mode set for the controller's plays alone is refused.
    if values["build_checkpoint"] != "dev":
        raise CheckpointError(
            f"the build guest resolves build_checkpoint to {values['build_checkpoint']!r}, not 'dev' "
            "(set the mode for every host: -e build_checkpoint=dev)"
        )
    # The common role would select the guest's mirror by benchmark after this scope is taken.
    require_set_apt_mirror(values, "the build guest")
    return {
        "values": {name: keyed_value(name, values[name]) for name in sorted(values)},
        "files": file_digests(files),
    }


def require_guest_scope(scope: Any) -> dict[str, Any]:
    """The guest scope exactly as guest_scope builds it."""
    files = set(KEYED_FILES) | set(FIXED_FILES)
    if (
        not isinstance(scope, dict)
        or set(scope) != {"values", "files"}
        or not isinstance(scope["values"], dict)
        or set(scope["values"]) != set(KEYED_VARIABLES)
        or not isinstance(scope["files"], dict)
        or set(scope["files"]) != files
    ):
        raise CheckpointError(
            "the build guest's scope does not hold exactly values (the keyed variables) and files "
            f"({sorted(files)}): {str(scope)[:300]}"
        )
    # Only guest_scope builds a scope, and it refuses this; a commit or an entry without it is not one.
    require_set_apt_mirror(scope["values"], "the build guest's scope")
    return scope


def scope_lines(scope: dict[str, Any]) -> list[str]:
    """One log line per guest-scope component: ``BUILD-CHECKPOINT guest <section>/<name> <sha256>``."""
    return [
        f"{MARKER} guest {section}/{name} {_digest(scope[section][name])}"
        for section in ("values", "files")
        for name in sorted(scope[section])
    ]


def check_guest_scope(
    store: Path, key: str, scope: dict[str, Any], uid: int = 0, gid: int = 0
) -> dict[str, Any]:
    """A hit: the build guest must resolve exactly the entry's guest scope."""
    entry = load_entry(store, key, uid, gid)
    kept = entry["guest_scope"]
    differ = [
        f"{section}/{name}"
        for section in ("values", "files")
        for name in sorted(set(kept[section]) | set(scope[section]))
        if _digest(kept[section].get(name)) != _digest(scope[section].get(name))
    ]
    if differ:
        raise CheckpointError(
            "the build guest resolves the checkpoint's inputs otherwise than the build that created it "
            f"(a variable or file that applies to the guest only): {', '.join(differ)}; "
            "a hit never resumes over pre-cut work done with other inputs"
        )
    return entry


# --- the resume boot's writer units ----------------------------------------------------------------


def unit_sets(cls: str) -> dict[str, Any]:
    """The class's resume unit sets (``units`` prints them for cut.yml and unmask.yml): the writers the checkpoint cut
    masks, the units it disables, the retired units it requires masked, and every unit ``systemctl show``
    reads, sorted."""
    if cls not in UNIT_CLASSES:
        raise CheckpointError(f"unknown unit class {cls!r} (cpu or gpu)")
    sets = UNIT_CLASSES[cls]
    return {
        "class": cls,
        "masked": sorted(sets["masked"]),
        "disabled": sorted(sets["disabled"]),
        "retired": sorted(sets["retired"]),
        "show": sorted({*sets["masked"], *sets["disabled"], *sets["retired"]}),
    }


def _parse_show_blocks(text: str) -> dict[str, dict[str, str]]:
    """One block per unit of ``systemctl show --property=<UNIT_PROPERTIES>``, exactly those properties."""
    units: dict[str, dict[str, str]] = {}
    for block in re.split(r"\n[ \t]*\n", text.strip()):
        properties: dict[str, str] = {}
        for line in block.splitlines():
            name, sep, value = line.partition("=")
            if not sep or name in properties:
                raise CheckpointError(f"not a systemctl show line: {line!r}")
            properties[name] = value
        if set(properties) != set(UNIT_PROPERTIES):
            raise CheckpointError(
                f"systemctl show properties {sorted(properties)} are not {sorted(UNIT_PROPERTIES)}"
            )
        if properties["Id"] in units:
            raise CheckpointError(f"systemctl show names {properties['Id']} twice")
        units[properties["Id"]] = properties
    return units


def parse_unit_show(text: str, cls: str = "cpu") -> dict[str, dict[str, str]]:
    """``systemctl show --property=<UNIT_PROPERTIES> -- <the class's sets>``: one block per unit, exactly
    those properties, exactly the class's units (``unit_sets(cls)["show"]``)."""
    units = _parse_show_blocks(text) if text.strip() else {}
    named = set(unit_sets(cls)["show"])
    if set(units) != named:
        raise CheckpointError(
            f"systemctl show names {sorted(units)}, not the writer units {sorted(named)}"
        )
    return units


def require_unit_states(states: Any, cls: str = "cpu") -> dict[str, str]:
    """The enablement at the checkpoint cut: exactly the class's masked and disabled sets, each masked-set writer
    unmasked, each disabled-set unit enabled."""
    sets = UNIT_CLASSES[cls] if cls in UNIT_CLASSES else unit_sets(cls)
    named = set(sets["masked"]) | set(sets["disabled"])
    if not isinstance(states, dict) or set(states) != named:
        raise CheckpointError(
            f"the writer units' enablement {states!r} does not name exactly {sorted(named)}"
        )
    bad = {
        name: state
        for name, state in states.items()
        if (
            state != "enabled"
            if name in sets["disabled"]
            else state not in UNMASKED_STATES
        )
    }
    if bad:
        raise CheckpointError(
            f"writer units with an enablement other than {list(UNMASKED_STATES)} (masked set) or "
            f"enabled (disabled set): {bad}"
        )
    return dict(sorted(states.items()))


def _masked(properties: dict[str, str]) -> bool:
    return (properties["LoadState"], properties["UnitFileState"]) == (
        "masked",
        "masked",
    )


def _never_started(properties: dict[str, str]) -> bool:
    return (
        properties["ActiveState"] == "inactive"
        and properties["ActiveEnterTimestampMonotonic"] == "0"
        and properties["InactiveExitTimestampMonotonic"] == "0"
    )


def resume_units(
    phase: str, show: str, expected: dict[str, str] | None = None, cls: str = "cpu"
) -> dict[str, str]:
    """Check the class's units around the resume boot; returns the enablement at the checkpoint cut.

    ``cut``: writers loaded, unmasked and package-owned; disabled-set units enabled, never started, in
    /etc/systemd/system; retired units masked and stopped. ``resumed`` and ``unmasked``: the expected
    mask or enablement, and none started in this boot.
    """
    sets = UNIT_CLASSES[cls] if cls in UNIT_CLASSES else unit_sets(cls)
    units = parse_unit_show(show, cls)
    retired = {name: units[name] for name in sets["retired"]}
    writers = {name: units[name] for name in sets["masked"]}
    disabled = {name: units[name] for name in sets["disabled"]}
    if phase == "cut":
        not_loaded = {
            n: p["LoadState"]
            for n, p in {**writers, **disabled}.items()
            if p["LoadState"] != "loaded"
        }
        if not_loaded:
            raise CheckpointError(f"writer units not loaded at the cut: {not_loaded}")
        local = {
            n: p["FragmentPath"]
            for n, p in writers.items()
            if not p["FragmentPath"]
            or p["FragmentPath"].startswith(NOT_PACKAGE_UNIT_DIRECTORIES)
        }
        if local:
            raise CheckpointError(
                "masked-set units whose unit file is not a package's (under /etc/systemd/system or /run, "
                f"where systemctl mask refuses, or none): {local}"
            )
        wrong = {
            n: (p["UnitFileState"], p["FragmentPath"], _never_started(p))
            for n, p in disabled.items()
            if p["UnitFileState"] != "enabled"
            or p["FragmentPath"] != LOCAL_UNIT_DIRECTORY + n
            or not _never_started(p)
        }
        if wrong:
            raise CheckpointError(
                "disabled-set units not enabled, never started and in /etc/systemd/system/<name> at the cut "
                f"(UnitFileState, FragmentPath, never started): {wrong}"
            )
        not_retired = {
            n: (p["LoadState"], p["UnitFileState"], p["ActiveState"])
            for n, p in retired.items()
            if not _masked(p) or p["ActiveState"] != "inactive"
        }
        if not_retired:
            raise CheckpointError(
                f"retired units not masked and stopped at the cut: {not_retired}"
            )
        return require_unit_states(
            {n: p["UnitFileState"] for n, p in {**writers, **disabled}.items()}, cls
        )
    if phase not in ("resumed", "unmasked"):
        raise CheckpointError(f"unknown phase {phase!r}")
    states = require_unit_states(expected, cls)
    started = {
        name: {k: p[k] for k in ACTIVITY_PROPERTIES}
        for name, p in units.items()
        if not _never_started(p)
    }
    if started:
        raise CheckpointError(
            f"writer units started in the resume boot ({phase}): {started}"
        )
    unretired = {
        n: (p["LoadState"], p["UnitFileState"])
        for n, p in retired.items()
        if not _masked(p)
    }
    if unretired:
        raise CheckpointError(f"retired units not masked ({phase}): {unretired}")
    if phase == "resumed":
        unmasked = {
            n: (p["LoadState"], p["UnitFileState"])
            for n, p in writers.items()
            if not _masked(p)
        }
        if unmasked:
            raise CheckpointError(
                f"writer units not masked for the resume boot: {unmasked}"
            )
        enabled = {
            n: (p["LoadState"], p["UnitFileState"])
            for n, p in disabled.items()
            if (p["LoadState"], p["UnitFileState"]) != ("loaded", "disabled")
        }
        if enabled:
            raise CheckpointError(
                f"disabled-set units not disabled for the resume boot: {enabled}"
            )
        return states
    now = {n: (units[n]["LoadState"], units[n]["UnitFileState"]) for n in states}
    want = {n: ("loaded", state) for n, state in states.items()}
    if now != want:
        raise CheckpointError(
            f"the writer units after the unmask are {now}, not the cut's {want}"
        )
    return states


# A unit enabled between the scratch boot and the cut and never started would start only in a resume
# boot, so it must be in the class's masked or disabled set.
ENABLED_SHOW_PROPERTIES = (
    "Id",
    "ActiveState",
    "ActiveEnterTimestampMonotonic",
    "InactiveExitTimestampMonotonic",
    "FragmentPath",
)


def parse_enabled_listing(text: str) -> list[str]:
    """``systemctl list-unit-files --state=enabled --no-legend``: the unit names, each listed as enabled."""
    units = []
    for line in text.splitlines():
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) < 2 or fields[1] != "enabled":
            raise CheckpointError(f"not an enabled unit-file line: {line!r}")
        units.append(fields[0])
    if len(units) != len(set(units)):
        raise CheckpointError("the enabled-unit listing names a unit twice")
    return sorted(units)


def enabled_units(cls: str, report: Any) -> dict[str, Any]:
    """The GPU miss's check at the checkpoint cut (``report``: the start listing, the checkpoint cut's
    listing and a ``systemctl show`` of exactly the units enabled in between). Refuses a unit enabled in
    between and never started that is in neither the class's masked nor its disabled set."""
    if cls != "gpu":
        raise CheckpointError("the enabled-unit check is a GPU checkpoint miss's")
    if not isinstance(report, dict) or set(report) != {"start", "cut", "show"}:
        raise CheckpointError(f"not an enabled-unit report: {str(report)[:300]}")
    start = parse_enabled_listing(report["start"])
    cut = parse_enabled_listing(report["cut"])
    new = sorted(set(cut) - set(start))
    show = report["show"]
    blocks: dict[str, dict[str, str]] = {}
    if show.strip():
        for block in re.split(r"\n[ \t]*\n", show.strip()):
            properties = dict(line.partition("=")[::2] for line in block.splitlines())
            if set(properties) != set(ENABLED_SHOW_PROPERTIES):
                raise CheckpointError(
                    f"systemctl show properties {sorted(properties)} are not {sorted(ENABLED_SHOW_PROPERTIES)}"
                )
            blocks[properties["Id"]] = properties
    if sorted(blocks) != new:
        raise CheckpointError(
            f"the show names {sorted(blocks)}, not the units enabled since the scratch boot {new}"
        )
    sets = UNIT_CLASSES[cls]
    covered = set(sets["masked"]) | set(sets["disabled"])
    rows = {}
    missing = {}
    for name in new:
        p = blocks[name]
        never = _never_started(p)
        place = (
            "masked"
            if name in sets["masked"]
            else ("disabled" if name in sets["disabled"] else "none")
        )
        rows[name] = {
            "never_started": never,
            "set": place,
            "FragmentPath": p["FragmentPath"],
        }
        if never and name not in covered:
            missing[name] = p["FragmentPath"]
    lines = [
        f"{MARKER} enabled units: {len(start)} at the scratch boot, {len(cut)} at the cut, {len(new)} in between"
    ] + [
        f"{MARKER} enabled in between: {name} never_started={row['never_started']} set={row['set']} "
        f"FragmentPath={row['FragmentPath']}"
        for name, row in rows.items()
    ]
    if missing:
        raise CheckpointError(
            "units enabled between the scratch boot and the cut and never started are in no GPU resume set "
            "(a resume boot would start them; add each to the masked set (a package unit file) or the "
            f"disabled set (/etc/systemd/system/<name>)): {missing}; "
            + " | ".join(lines)
        )
    return {"start": start, "cut": cut, "between": rows, "lines": lines}


TMPFILES_DIRS = ("usr/lib", "etc", "run")


def resume_tmpfiles(phase: str, state: Any) -> dict[str, Any]:
    """Check RESUME_MASKED_TMPFILES around the resume boot from the role's reader report: the /etc mask
    is a /dev/null link only in the ``resumed`` phase, and in no phase does a trace path exist."""
    if phase not in ("cut", "resumed", "unmasked"):
        raise CheckpointError(f"unknown phase {phase!r}")
    if not isinstance(state, dict) or set(state) != {"confs", "traces"}:
        raise CheckpointError(f"not a tmpfiles report: {state!r}")
    confs, traces = state["confs"], state["traces"]
    if not isinstance(confs, dict) or set(confs) != set(RESUME_MASKED_TMPFILES):
        raise CheckpointError(
            f"the tmpfiles report names {sorted(confs) if isinstance(confs, dict) else confs!r}, "
            f"not {sorted(RESUME_MASKED_TMPFILES)}"
        )
    want_traces = sorted(
        path for spec in RESUME_MASKED_TMPFILES.values() for path in spec["traces"]
    )
    if not isinstance(traces, dict) or sorted(traces) != want_traces:
        raise CheckpointError(
            f"the tmpfiles report's paths {traces!r} are not {want_traces}"
        )
    etc_wanted = "link:/dev/null" if phase == "resumed" else "absent"
    for name, kinds in confs.items():
        if not isinstance(kinds, dict) or set(kinds) != set(TMPFILES_DIRS):
            raise CheckpointError(f"the tmpfiles report for {name} is {kinds!r}")
        found = {d: kinds[d] for d in TMPFILES_DIRS}
        want = {"usr/lib": "file", "etc": etc_wanted, "run": "absent"}
        if found != want:
            raise CheckpointError(f"tmpfiles.d/{name} ({phase}) is {found}, not {want}")
    present = sorted(path for path, exists in traces.items() if exists is not False)
    if present:
        raise CheckpointError(
            f"paths of the masked tmpfiles writers exist ({phase}): {present}"
        )
    return {"masked": sorted(confs), "etc": etc_wanted, "traces_absent": want_traces}


# --- the store -------------------------------------------------------------------------------------


def _require(path: Path, kind: str, mode: int, uid: int, gid: int) -> os.stat_result:
    try:
        info = os.lstat(path)
    except FileNotFoundError as exc:
        raise CheckpointError(f"{path} does not exist") from exc
    is_kind = (
        stat.S_ISDIR(info.st_mode) if kind == "dir" else stat.S_ISREG(info.st_mode)
    )
    if not is_kind:
        raise CheckpointError(
            f"{path} is not a {'directory' if kind == 'dir' else 'regular file'}"
        )
    if (info.st_uid, info.st_gid) != (uid, gid) or stat.S_IMODE(info.st_mode) != mode:
        raise CheckpointError(
            f"{path} is {info.st_uid}:{info.st_gid} {stat.S_IMODE(info.st_mode):04o}, not {uid}:{gid} {mode:04o}"
        )
    return info


def require_store(store: Path, uid: int = 0, gid: int = 0) -> None:
    _require(store, "dir", 0o700, uid, gid)


def purge_tmp(store: Path) -> list[str]:
    purged = []
    for path in sorted(store.glob(".tmp-*")):
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink()
        purged.append(path.name)
    return purged


def load_entry(store: Path, key: str, uid: int = 0, gid: int = 0) -> dict[str, Any]:
    """The entry ``<store>/<key>`` exactly as commit writes it, or a refusal."""
    if not KEY_RE.match(key):
        raise CheckpointError(f"not a key: {key!r}")
    entry = store / key
    _require(entry, "dir", 0o700, uid, gid)
    names = sorted(os.listdir(entry))
    if names != sorted(ENTRY_FILES):
        raise CheckpointError(f"{entry} holds {names}, not {sorted(ENTRY_FILES)}")
    _require(entry / "base.qcow2", "file", 0o444, uid, gid)
    _require(entry / "checkpoint.json", "file", 0o444, uid, gid)
    record = json.loads((entry / "checkpoint.json").read_text())
    if record.get("schema") != ENTRY_SCHEMA:
        raise CheckpointError(f"{entry}/checkpoint.json is not {ENTRY_SCHEMA}")
    if record.get("key_sha256") != key:
        raise CheckpointError(
            f"{entry}/checkpoint.json key_sha256 {record.get('key_sha256')!r} is not the key {key}"
        )
    if key_of(record.get("key_manifest")) != key:
        raise CheckpointError(
            f"{entry}/checkpoint.json's key manifest does not hash to the key {key}"
        )
    if not KEY_RE.match(str(record.get("image_sha256", ""))):
        raise CheckpointError(f"{entry}/checkpoint.json has no image_sha256")
    key_manifest = record["key_manifest"]
    key_day = key_manifest.get("utc_day") if isinstance(key_manifest, dict) else None
    if not isinstance(key_day, str) or record.get("created_utc_day") != key_day:
        raise CheckpointError(
            f"{entry}/checkpoint.json was created on {record.get('created_utc_day')!r}, "
            f"not its key's UTC day {key_day!r}"
        )
    values = key_manifest.get("values")
    if not isinstance(values, dict):
        raise CheckpointError(f"{entry}/checkpoint.json's key manifest has no values")
    cls = unit_class(values)
    require_unit_states(record.get("resume_unit_enablement"), cls)
    if record.get("cut") != CUTS[cls]:
        raise CheckpointError(
            f"{entry}/checkpoint.json's cut is not this procedure's {cls} cut"
        )
    require_guest_scope(record.get("guest_scope"))
    return record


def require_key_day(record: dict[str, Any], today: str | None = None) -> str:
    """A checkpoint is used only on its key's UTC day (stage and record both check): resumed on a later
    day, Persistent= daily timers could catch up and write state a fresh build of that day lacks."""
    day = today or _today()
    key_day = record["key_manifest"]["utc_day"]
    if day != key_day:
        raise CheckpointError(
            f"the checkpoint's UTC day is {key_day} and today is {day}: a checkpoint is used only on its "
            "key's UTC day (no cross-day reuse), so this hit does not resume or complete"
        )
    return day


def lookup(
    store: Path, key: str, uid: int = 0, gid: int = 0
) -> tuple[str, dict[str, Any] | None, list[str]]:
    if not KEY_RE.match(key):
        raise CheckpointError(f"not a key: {key!r}")
    require_store(store, uid, gid)
    purged = purge_tmp(store)
    if not os.path.lexists(store / key):
        return "miss", None, purged
    return "hit", load_entry(store, key, uid, gid), purged


def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _fsync_file(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def sparse_copy(source: Path, destination: Path) -> None:
    subprocess.run(  # nosec B603 B607
        ["cp", "--sparse=always", "--", str(source), str(destination)],
        check=True,
        capture_output=True,
    )
    _fsync_file(destination)


def stage(
    store: Path,
    key: str,
    staged: Path,
    owner: int,
    group: int,
    uid: int = 0,
    gid: int = 0,
) -> dict[str, Any]:
    """Copy the entry's base.qcow2 to ``staged``; its sha256 must be the entry's before it is used, and
    it is staged only on the key's UTC day (checked after the copy, right before the resume boot).
    """
    require_store(store, uid, gid)
    record = load_entry(store, key, uid, gid)
    tmp = staged.parent / f".{staged.name}.tmp-{os.getpid()}"
    started = time.monotonic()
    try:
        sparse_copy(store / key / "base.qcow2", tmp)
        digest = sha256_file(tmp)
        if digest != record["image_sha256"]:
            raise CheckpointError(
                f"the staged copy's sha256 {digest} is not checkpoint.json's image_sha256 {record['image_sha256']}"
            )
        require_key_day(record)
        os.chown(tmp, owner, group)
        os.chmod(tmp, 0o444)
        os.replace(tmp, staged)
    finally:
        if tmp.exists():
            tmp.unlink()
    return {
        "staged": str(staged),
        "image_sha256": digest,
        "image_bytes": staged.stat().st_size,
        "seconds": round(time.monotonic() - started, 3),
    }


def _identity(path: Path) -> dict[str, Any]:
    identity = json.loads(path.read_text())
    source = identity.get("source") or {}
    return {
        "commit": source.get("commit"),
        "tree_clean": source.get("tree_clean"),
        "repository": source.get("repository"),
        "dev_identity": identity.get("dev_identity"),
    }


def _load_identity_tool():
    """cpu-build-identity.py, whose checkout checks the GPU creator uses."""
    path = Path(__file__).resolve().with_name("cpu-build-identity.py")
    spec = importlib.util.spec_from_file_location("_build_checkpoint_identity", path)
    if spec is None or spec.loader is None:
        raise CheckpointError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def gpu_creator(
    *,
    binding: Path,
    binding_sha256: str,
    repo_root: Path,
    playbook_dir: Path,
    build_output_dir: Path,
) -> dict[str, Any]:
    """Who made a GPU entry (and, for a hit's record, the hit): the checkout's commit and clean flag
    with the verified build binding, which must name an overlay (the dev posture) and no owner
    application. A tree that is not clean refuses."""
    if not KEY_RE.match(str(binding_sha256)):
        raise CheckpointError(f"not a binding digest: {binding_sha256!r}")
    if not binding.is_file() or binding.is_symlink():
        raise CheckpointError(f"the GPU build binding {binding} is not a regular file")
    if sha256_file(binding) != binding_sha256:
        raise CheckpointError(
            f"the GPU build binding beside the image {binding} is not the preimage play 1 verified "
            f"({binding_sha256})"
        )
    document = json.loads(binding.read_bytes())
    if not isinstance(document, dict) or "owner_application" in document:
        raise CheckpointError(
            "the GPU build binding records an owner application: owner builds take no checkpoint"
        )
    overlays = document.get("extra_vars_sha256")
    if (
        not isinstance(overlays, list)
        or not overlays
        or not all(KEY_RE.match(str(digest)) for digest in overlays)
    ):
        raise CheckpointError(
            "the GPU build binding names no overlay (extra_vars_sha256): only the dev posture takes a "
            "checkpoint"
        )
    identity = _load_identity_tool()
    root = identity.repository_root(repo_root)
    identity.require_playbook_checkout(root, playbook_dir)
    commit_id = identity.source_commit(root)
    findings = identity.tree_findings(root, build_output_dir)
    if findings:
        raise CheckpointError(
            f"the checkout {root} is not clean ({'; '.join(findings)}): the pipeline's git gate made it "
            "clean, so it changed during the build"
        )
    return {
        "commit": commit_id,
        "tree_clean": True,
        "repository": identity.REPOSITORY,
        "dev_identity": True,
        "build_binding_sha256": binding_sha256,
        "extra_vars_sha256": list(overlays),
    }


def commit(
    *,
    store: Path,
    key: str,
    manifest: dict[str, Any],
    inrelease: dict[str, str],
    resume_units: dict[str, str],
    guest: dict[str, Any],
    disk: Path,
    staged: Path,
    owner: int,
    group: int,
    identity: Path | None = None,
    gpu: dict[str, Any] | None = None,
    uid: int = 0,
    gid: int = 0,
    builder_name: str | None = None,
    today: str | None = None,
) -> dict[str, Any]:
    """At a miss's cut, make the build disk the staged copy and store it as the key's entry with the
    build guest's scope. A GPU build commits only when the guest's NVIDIA InRelease is the key's."""
    if key_of(manifest) != key:
        raise CheckpointError("the manifest does not hash to the key")
    if not inrelease or not all(KEY_RE.match(str(v)) for v in inrelease.values()):
        raise CheckpointError("no InRelease digests recorded at the cut")
    cls = unit_class(manifest["values"])
    if (identity is None) == (gpu is None) or (gpu is not None) != (cls == "gpu"):
        raise CheckpointError(
            f"a {cls} commit takes the "
            + (
                "GPU binding (--gpu-binding)"
                if cls == "gpu"
                else "build identity (--identity)"
            )
        )
    nvidia_list = None
    if cls == "gpu":
        nvidia_list = nvidia_list_name(nvidia_source(manifest["values"]))
        if nvidia_list not in inrelease:
            raise CheckpointError(
                f"the GPU build guest holds no InRelease of NVIDIA's source ({nvidia_list}) at the cut"
            )
    resume_units = require_unit_states(resume_units, cls)
    guest = require_guest_scope(guest)
    require_store(store, uid, gid)
    if os.path.lexists(store / key):
        raise CheckpointError(f"{store / key} exists: a miss never replaces an entry")
    creator = gpu_creator(**gpu) if gpu is not None else _identity(identity)
    started = time.monotonic()
    os.rename(disk, staged)
    os.chown(staged, owner, group)
    os.chmod(staged, 0o444)
    image_sha256 = sha256_file(staged)
    result: dict[str, Any] = {
        "staged": str(staged),
        "image_sha256": image_sha256,
        "image_bytes": staged.stat().st_size,
    }
    day = today or _today()
    if day != manifest["utc_day"]:
        result.update(
            result="not-committed",
            reason=f"the cut's UTC day {day} is not the key's {manifest['utc_day']}",
            seconds=round(time.monotonic() - started, 3),
        )
        return result
    if nvidia_list is not None and inrelease[nvidia_list] != manifest["nvidia_index"]:
        result.update(
            result="not-committed",
            reason=(
                f"the cut's NVIDIA InRelease {inrelease[nvidia_list]} is not the key's nvidia_index "
                f"{manifest['nvidia_index']} (NVIDIA republished its index during the build)"
            ),
            seconds=round(time.monotonic() - started, 3),
        )
        return result
    purge_tmp(store)
    tmp = store / f".tmp-{key}-{os.getpid()}"
    os.mkdir(tmp, 0o700)
    os.chown(tmp, uid, gid)
    os.chmod(tmp, 0o700)
    entry = {
        "schema": ENTRY_SCHEMA,
        "key_sha256": key,
        "key_manifest": manifest,
        "image_sha256": image_sha256,
        "image_bytes": staged.stat().st_size,
        "cut": CUTS[cls],
        "created_utc_day": manifest["utc_day"],
        "created_at": _now(),
        "creator": {**creator, "builder": builder_name or socket.gethostname()},
        "procedure_version": PROCEDURE_VERSION,
        "inrelease_sha256": dict(sorted(inrelease.items())),
        "resume_unit_enablement": resume_units,
        "guest_scope": guest,
    }
    try:
        sparse_copy(staged, tmp / "base.qcow2")
        copied = sha256_file(tmp / "base.qcow2")
        if copied != image_sha256:
            raise CheckpointError(
                f"the store copy's sha256 {copied} is not the staged copy's {image_sha256}"
            )
        (tmp / "checkpoint.json").write_text(
            json.dumps(entry, indent=1, sort_keys=True) + "\n"
        )
        _fsync_file(tmp / "checkpoint.json")
        for name in ENTRY_FILES:
            os.chown(tmp / name, uid, gid)
            os.chmod(tmp / name, 0o444)
        _fsync_dir(tmp)
        os.rename(tmp, store / key)
        _fsync_dir(store)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    result.update(
        result="committed", entry=entry, seconds=round(time.monotonic() - started, 3)
    )
    return result


def overlay(staged: Path, disk: Path, owner: int, group: int) -> dict[str, Any]:
    if os.path.lexists(disk):
        raise CheckpointError(
            f"{disk} exists: the overlay is created on a removed build disk"
        )
    if not staged.is_absolute() or not staged.is_file():
        raise CheckpointError(
            f"the staged copy {staged} is not an absolute path to a file"
        )
    tmp = disk.parent / f".{disk.name}.tmp-{os.getpid()}"
    try:
        subprocess.run(  # nosec B603 B607
            [
                "qemu-img",
                "create",
                "-q",
                "-f",
                "qcow2",
                "-F",
                "qcow2",
                "-b",
                str(staged),
                str(tmp),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        os.chown(tmp, owner, group)
        os.chmod(tmp, 0o644)
        os.rename(tmp, disk)
    finally:
        if tmp.exists():
            tmp.unlink()
    info = json.loads(
        subprocess.run(  # nosec B603 B607
            ["qemu-img", "info", "-U", "--output=json", str(disk)],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    )
    if (
        info.get("backing-filename") != str(staged)
        or info.get("backing-filename-format") != "qcow2"
    ):
        raise CheckpointError(f"{disk} is not a qcow2 overlay of {staged}: {info}")
    return {
        "disk": str(disk),
        "backing": info["backing-filename"],
        "format": info.get("format"),
    }


def boot_report(
    vm_name: str,
    disk: Path,
    staged: Path,
    user: str,
    group: str,
    proc: Path = Path("/proc"),
) -> dict[str, Any]:
    """The build VM's QEMU runs as the QEMU user and group with the overlay open and the staged copy
    open read-only (QEMU reads the bytes stage or commit checked)."""
    pidfile = Path(f"/run/libvirt/qemu/{vm_name}.pid")
    pid = int(pidfile.read_text().strip())
    status = {}
    for line in (proc / str(pid) / "status").read_text().splitlines():
        name, _, value = line.partition(":")
        status[name] = value.split()
    uids = {pwd.getpwuid(int(v)).pw_name for v in status["Uid"]}
    gids = {grp.getgrgid(int(v)).gr_name for v in status["Gid"]}
    if uids != {user} or gids != {group}:
        raise CheckpointError(
            f"QEMU pid {pid} runs as {sorted(uids)}:{sorted(gids)}, not {user}:{group}"
        )
    opened: dict[str, list[str]] = {}
    for fd in sorted((proc / str(pid) / "fd").iterdir(), key=lambda p: int(p.name)):
        try:
            target = os.readlink(fd)
        except OSError:
            continue
        if target in (str(disk), str(staged)):
            flags = 0
            for line in (proc / str(pid) / "fdinfo" / fd.name).read_text().splitlines():
                if line.startswith("flags:"):
                    flags = int(line.split()[1], 8)
            opened.setdefault(target, []).append(
                "ro" if flags & os.O_ACCMODE == os.O_RDONLY else "rw"
            )
    if str(disk) not in opened:
        raise CheckpointError(f"QEMU pid {pid} has no open {disk}")
    if opened.get(str(staged), []) == [] or "rw" in opened[str(staged)]:
        raise CheckpointError(
            f"QEMU pid {pid} does not have the staged copy {staged} open read-only: {opened}"
        )
    info = os.stat(staged)
    owner = (pwd.getpwuid(info.st_uid).pw_name, grp.getgrgid(info.st_gid).gr_name)
    if owner != (user, group) or stat.S_IMODE(info.st_mode) != 0o444:
        raise CheckpointError(
            f"{staged} is {owner} {stat.S_IMODE(info.st_mode):04o}, not {user}:{group} 0444"
        )
    return {
        "pid": pid,
        "user": user,
        "group": group,
        "open": {path: modes for path, modes in sorted(opened.items())},
        "staged_owner": f"{owner[0]}:{owner[1]}",
        "staged_mode": "0444",
    }


# --- the dev build record --------------------------------------------------------------------------


def _load_provenance_tool():
    path = Path(__file__).resolve().with_name("guest-image-provenance.py")
    spec = importlib.util.spec_from_file_location("_build_checkpoint_provenance", path)
    if spec is None or spec.loader is None:
        raise CheckpointError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _artifacts(directories: list[Path], base: Path) -> dict[str, str]:
    record_name = f"{base.name}.dev-build-record.json"
    paths: dict[str, Path] = {}
    for directory in directories:
        for path in sorted(directory.iterdir()):
            if not path.is_file() or path.is_symlink():
                continue
            # The host-side prepared image and (GPU) its binding marker: absent on a hit (run-vm skips the
            # preparation), so never an output of a checkpoint-resumed build.
            if path.name.endswith(
                ("-prepared.qcow2", "-prepared.qcow2.gpu-build-binding.sha256")
            ) or path.name.startswith(record_name):
                continue
            if path.name in paths:
                raise CheckpointError(f"two artifacts named {path.name}")
            paths[path.name] = path
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        digests = dict(zip(paths, pool.map(sha256_file, paths.values())))
    return dict(sorted(digests.items()))


def record(
    *,
    store: Path,
    key: str,
    base: Path,
    version: str,
    signing_key: Path,
    artifact_dirs: list[Path],
    cosign_binary: str = "cosign",
    uid: int = 0,
    gid: int = 0,
    builder_name: str | None = None,
) -> dict[str, Any]:
    entry = load_entry(store, key, uid, gid)
    require_key_day(entry)
    provenance = Path(f"{base}.provenance.json")
    signature = Path(f"{provenance}.sig")
    for path in (provenance, signature):
        if not path.is_file() or path.is_symlink():
            raise CheckpointError(
                f"{path} is missing: the record follows the in-run provenance signature"
            )
    if "COSIGN_PASSWORD" not in os.environ:
        raise CheckpointError(
            "COSIGN_PASSWORD is not in the signing environment: refusing before signing"
        )
    identity = _identity(Path(f"{base}.build-identity.json"))
    if identity["dev_identity"] is not True:
        raise CheckpointError("the build identity is not a development identity")
    artifacts = _artifacts([base.parent, *artifact_dirs], base)
    name = builder_name or socket.gethostname()
    document = {
        "schema": RECORD_SCHEMA,
        "build_mode": "checkpoint-resumed",
        "version": version,
        "build": {
            "commit": identity["commit"],
            "tree_clean": identity["tree_clean"],
            "repository": identity["repository"],
            "dev_identity": True,
        },
        "checkpoint": {
            "key_sha256": key,
            "key_manifest": entry["key_manifest"],
            "image_sha256": entry["image_sha256"],
            "image_bytes": entry["image_bytes"],
            "cut": entry["cut"],
            "created_utc_day": entry["created_utc_day"],
            "created_at": entry["created_at"],
            "creator": entry["creator"],
            "procedure_version": entry["procedure_version"],
            "inrelease_sha256": entry["inrelease_sha256"],
            "resume_unit_enablement": entry["resume_unit_enablement"],
        },
        "builder": {"name": name, "single_builder_dev": True},
        "reproduction": "none",
        "signer": f"dev provenance key on {name}",
        "provenance_sha256": artifacts[provenance.name],
        "artifacts": artifacts,
        "written_at": _now(),
    }
    output = Path(f"{base}.dev-build-record.json")
    output_signature = Path(f"{output}.sig")
    for path in (output, output_signature):
        if os.path.lexists(path):
            raise CheckpointError(f"{path} exists")
    tool = _load_provenance_tool()
    tool.write_atomic(
        output, (json.dumps(document, indent=1, sort_keys=True) + "\n").encode()
    )
    try:
        tool.sign_provenance(
            output, output_signature, signing_key, cosign_binary=cosign_binary
        )
    except BaseException:
        output.unlink(missing_ok=True)
        output_signature.unlink(missing_ok=True)
        raise
    return {
        "record": str(output),
        "record_sha256": sha256_file(output),
        "signature": str(output_signature),
        "provenance_sha256": document["provenance_sha256"],
        "artifacts": len(artifacts),
    }


def record_gpu(
    *,
    store: Path,
    key: str,
    base: Path,
    version: str,
    signing_key: Path,
    binding_sha256: str,
    repo_root: Path,
    playbook_dir: Path,
    build_output_dir: Path,
    cosign_binary: str = "cosign",
    uid: int = 0,
    gid: int = 0,
    builder_name: str | None = None,
) -> dict[str, Any]:
    """Write and sign the record of a GPU checkpoint hit (``chutes.dev-gpu-build-record.v1``; dev only,
    no consumer): the entry, the hit's creator, the binding, manifest and overlay digests and every
    playbook output's digest. Refuses without COSIGN_PASSWORD before writing anything."""
    entry = load_entry(store, key, uid, gid)
    require_key_day(entry)
    if unit_class(entry["key_manifest"]["values"]) != "gpu":
        raise CheckpointError(f"the entry {key} is not a GPU checkpoint")
    if "COSIGN_PASSWORD" not in os.environ:
        raise CheckpointError(
            "COSIGN_PASSWORD is not in the signing environment: refusing before signing"
        )
    binding = Path(f"{base}.build-binding.json")
    build = gpu_creator(
        binding=binding,
        binding_sha256=binding_sha256,
        repo_root=repo_root,
        playbook_dir=playbook_dir,
        build_output_dir=build_output_dir,
    )
    source_manifest = Path(f"{base}.source-manifest.json")
    if not source_manifest.is_file() or source_manifest.is_symlink():
        raise CheckpointError(f"{source_manifest} is missing")
    source_sha256 = sha256_file(source_manifest)
    bound_source = json.loads(binding.read_bytes()).get("source_manifest_sha256")
    if bound_source != source_sha256:
        raise CheckpointError(
            f"the source manifest {source_manifest} ({source_sha256}) is not the binding's ({bound_source})"
        )
    artifacts = _artifacts([base.parent], base)
    name = builder_name or socket.gethostname()
    document = {
        "schema": GPU_RECORD_SCHEMA,
        "build_mode": "checkpoint-resumed",
        "version": version,
        "build": build,
        "checkpoint": {
            "key_sha256": key,
            "key_manifest": entry["key_manifest"],
            "image_sha256": entry["image_sha256"],
            "image_bytes": entry["image_bytes"],
            "cut": entry["cut"],
            "created_utc_day": entry["created_utc_day"],
            "created_at": entry["created_at"],
            "creator": entry["creator"],
            "procedure_version": entry["procedure_version"],
            "inrelease_sha256": entry["inrelease_sha256"],
            "nvidia_index": entry["key_manifest"]["nvidia_index"],
            "resume_unit_enablement": entry["resume_unit_enablement"],
        },
        "binding": {
            "build_binding_sha256": binding_sha256,
            "source_manifest_sha256": source_sha256,
            "extra_vars_sha256": build["extra_vars_sha256"],
        },
        "builder": {"name": name, "single_builder_dev": True},
        "single_builder_dev": True,
        "reproduction": "none",
        "signer": f"dev provenance key on {name}",
        "artifacts": artifacts,
        "written_at": _now(),
    }
    output = Path(f"{base}.dev-build-record.json")
    output_signature = Path(f"{output}.sig")
    for path in (output, output_signature):
        if os.path.lexists(path):
            raise CheckpointError(f"{path} exists")
    tool = _load_provenance_tool()
    tool.write_atomic(
        output, (json.dumps(document, indent=1, sort_keys=True) + "\n").encode()
    )
    try:
        tool.sign_provenance(
            output, output_signature, signing_key, cosign_binary=cosign_binary
        )
    except BaseException:
        output.unlink(missing_ok=True)
        output_signature.unlink(missing_ok=True)
        raise
    return {
        "record": str(output),
        "record_sha256": sha256_file(output),
        "signature": str(output_signature),
        "image_sha256": artifacts.get(f"{base.name}.qcow2"),
        "artifacts": len(artifacts),
    }


# --- command line ----------------------------------------------------------------------------------


def _ids(owner: str, group: str) -> tuple[int, int]:
    return pwd.getpwnam(owner).pw_uid, grp.getgrnam(group).gr_gid


def _files(pairs: list[str]) -> dict[str, str]:
    files: dict[str, str] = {}
    for pair in pairs:
        name, sep, value = pair.partition("=")
        if not sep or name in files:
            raise CheckpointError(f"bad or repeated --file {pair!r}")
        files[name] = value
    return files


def _lookup_command(args: argparse.Namespace) -> dict[str, Any]:
    payload = json.load(sys.stdin)
    require_full_run(payload["selection"])
    refuse_internal_extra_vars(list(payload["extra_var_names"]))
    require_set_apt_mirror(payload["values"], "the controller")
    index, index_lines = nvidia_index(payload["values"])
    manifest = build_manifest(
        repo_root=Path(args.repo_root).resolve(),
        values=payload["values"],
        files=_files(args.file),
        env=payload["env"],
        inventory_sources=list(payload["inventory_sources"]),
        extra_vars_files=list(payload["extra_vars_files"]),
        ansible_config=payload["config_file"],
        builder=builder_facts(args.ansible_version),
        utc_day=_today(),
        nvidia_index=index,
    )
    key = key_of(manifest)
    result, entry, purged = lookup(Path(args.store), key)
    lines = [f"{MARKER} {result} key={key}"]
    if entry is not None:
        lines.append(
            f"{MARKER} entry created {entry['created_at']} by {entry['creator']['commit']} "
            f"(tree_clean {entry['creator']['tree_clean']}) image_sha256 {entry['image_sha256']}"
        )
    lines += [f"{MARKER} purged {name}" for name in purged]
    lines += index_lines
    lines += component_lines(manifest)
    return {
        "result": result,
        "key_sha256": key,
        "manifest": manifest,
        "entry": entry,
        "lines": lines,
    }


def _gpu_creator_args(args: argparse.Namespace) -> dict[str, Any]:
    missing = [
        option
        for option, value in (
            ("--gpu-binding-sha256", args.gpu_binding_sha256),
            ("--repo-root", args.repo_root),
            ("--playbook-dir", args.playbook_dir),
            ("--build-output-dir", args.build_output_dir),
        )
        if not value
    ]
    if missing:
        raise CheckpointError(f"--gpu-binding needs {', '.join(missing)}")
    return {
        "binding": Path(args.gpu_binding),
        "binding_sha256": args.gpu_binding_sha256,
        "repo_root": Path(args.repo_root),
        "playbook_dir": Path(args.playbook_dir),
        "build_output_dir": Path(args.build_output_dir),
    }


def _guest_scope_command(args: argparse.Namespace) -> dict[str, Any]:
    scope = guest_scope(json.load(sys.stdin)["values"], _files(args.file))
    digest = _digest(scope)
    if args.phase == "hit":
        check_guest_scope(Path(args.store), args.key, scope)
        line = f"{MARKER} guest scope {digest} is the entry's (key {args.key})"
    else:
        line = f"{MARKER} guest scope {digest} (a miss: committed with the entry at the cut)"
    return {
        "guest_scope": scope,
        "sha256": digest,
        "lines": [line, *scope_lines(scope)],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("names")
    p = sub.add_parser("lookup")
    p.add_argument("--store", required=True)
    p.add_argument("--repo-root", required=True)
    p.add_argument("--ansible-version", required=True)
    p.add_argument("--file", action="append", default=[])
    p = sub.add_parser("guest-scope")
    p.add_argument("--phase", required=True, choices=("miss", "hit"))
    p.add_argument("--store", required=True)
    p.add_argument("--key", required=True)
    p.add_argument("--file", action="append", default=[])
    p = sub.add_parser("stage")
    p.add_argument("--store", required=True)
    p.add_argument("--key", required=True)
    p.add_argument("--staged", required=True)
    p.add_argument("--owner", required=True)
    p.add_argument("--group", required=True)
    p = sub.add_parser("units")
    p.add_argument("--class", dest="unit_class", required=True, choices=("cpu", "gpu"))
    p = sub.add_parser("resume-units")
    p.add_argument("--phase", required=True, choices=("cut", "resumed", "unmasked"))
    p.add_argument("--class", dest="unit_class", required=True, choices=("cpu", "gpu"))
    p = sub.add_parser("enabled-units")
    p.add_argument("--class", dest="unit_class", required=True, choices=("cpu", "gpu"))
    p = sub.add_parser("resume-tmpfiles")
    p.add_argument("--phase", required=True, choices=("cut", "resumed", "unmasked"))
    p = sub.add_parser("commit")
    p.add_argument("--store", required=True)
    p.add_argument("--key", required=True)
    p.add_argument("--disk", required=True)
    p.add_argument("--staged", required=True)
    p.add_argument("--owner", required=True)
    p.add_argument("--group", required=True)
    creator = p.add_mutually_exclusive_group(required=True)
    creator.add_argument("--identity")
    creator.add_argument("--gpu-binding")
    p.add_argument("--gpu-binding-sha256")
    p.add_argument("--repo-root")
    p.add_argument("--playbook-dir")
    p.add_argument("--build-output-dir")
    p = sub.add_parser("overlay")
    p.add_argument("--staged", required=True)
    p.add_argument("--disk", required=True)
    p.add_argument("--owner", required=True)
    p.add_argument("--group", required=True)
    p = sub.add_parser("boot-report")
    p.add_argument("--vm-name", required=True)
    p.add_argument("--disk", required=True)
    p.add_argument("--staged", required=True)
    p.add_argument("--owner", required=True)
    p.add_argument("--group", required=True)
    p.add_argument("--virt-type", required=True)
    p.add_argument("--keyed-virt-type", required=True)
    sub.add_parser("gate-extra-vars")
    p = sub.add_parser("record")
    p.add_argument("--store", required=True)
    p.add_argument("--key", required=True)
    p.add_argument("--base", required=True)
    p.add_argument("--version", required=True)
    p.add_argument("--signing-key", required=True, type=Path)
    p.add_argument("--artifact-dir", action="append", default=[])
    p.add_argument("--cosign-binary", default="cosign")
    p = sub.add_parser("record-gpu")
    p.add_argument("--store", required=True)
    p.add_argument("--key", required=True)
    p.add_argument("--base", required=True)
    p.add_argument("--version", required=True)
    p.add_argument("--signing-key", required=True, type=Path)
    p.add_argument("--gpu-binding-sha256", required=True)
    p.add_argument("--repo-root", required=True)
    p.add_argument("--playbook-dir", required=True)
    p.add_argument("--build-output-dir", required=True)
    p.add_argument("--cosign-binary", default="cosign")
    args = parser.parse_args(argv)
    try:
        if args.command == "names":
            out: Any = list(KEYED_VARIABLES)
        elif args.command == "lookup":
            out = _lookup_command(args)
        elif args.command == "guest-scope":
            out = _guest_scope_command(args)
        elif args.command == "stage":
            out = stage(
                Path(args.store),
                args.key,
                Path(args.staged),
                *_ids(args.owner, args.group),
            )
        elif args.command == "units":
            out = unit_sets(args.unit_class)
        elif args.command == "resume-units":
            payload = json.load(sys.stdin)
            out = resume_units(
                args.phase, payload["show"], payload.get("expected"), args.unit_class
            )
        elif args.command == "enabled-units":
            out = enabled_units(args.unit_class, json.load(sys.stdin))
        elif args.command == "resume-tmpfiles":
            out = resume_tmpfiles(args.phase, json.load(sys.stdin))
        elif args.command == "commit":
            gpu = _gpu_creator_args(args) if args.gpu_binding else None
            payload = json.load(sys.stdin)
            out = commit(
                store=Path(args.store),
                key=args.key,
                manifest=payload["manifest"],
                inrelease=payload["inrelease_sha256"],
                resume_units=payload["resume_unit_enablement"],
                guest=payload["guest_scope"],
                disk=Path(args.disk),
                staged=Path(args.staged),
                owner=_ids(args.owner, args.group)[0],
                group=_ids(args.owner, args.group)[1],
                identity=Path(args.identity) if args.identity else None,
                gpu=gpu,
            )
        elif args.command == "overlay":
            out = overlay(
                Path(args.staged), Path(args.disk), *_ids(args.owner, args.group)
            )
        elif args.command == "gate-extra-vars":
            names = json.load(sys.stdin)["extra_var_names"]
            if not isinstance(names, list) or not all(
                isinstance(n, str) for n in names
            ):
                raise CheckpointError(
                    f"extra_var_names is not a list of names: {names!r}"
                )
            refuse_gate_extra_vars(names)
            out = {
                "lines": [
                    f"{MARKER} gate: no extra-var sets {', '.join(GATE_FACTS)} "
                    f"or a {GATE_HELPER_PREFIX}* variable ({len(names)} extra-var names checked)"
                ]
            }
        elif args.command == "boot-report":
            if args.virt_type != args.keyed_virt_type:
                raise CheckpointError(
                    f"virt_type {args.virt_type} is not the keyed {args.keyed_virt_type}"
                )
            out = boot_report(
                args.vm_name, Path(args.disk), Path(args.staged), args.owner, args.group
            )
        elif args.command == "record-gpu":
            out = record_gpu(
                store=Path(args.store),
                key=args.key,
                base=Path(args.base),
                version=args.version,
                signing_key=args.signing_key,
                binding_sha256=args.gpu_binding_sha256,
                repo_root=Path(args.repo_root),
                playbook_dir=Path(args.playbook_dir),
                build_output_dir=Path(args.build_output_dir),
                cosign_binary=args.cosign_binary,
            )
        else:
            out = record(
                store=Path(args.store),
                key=args.key,
                base=Path(args.base),
                version=args.version,
                signing_key=args.signing_key,
                artifact_dirs=[Path(d) for d in args.artifact_dir if d],
                cosign_binary=args.cosign_binary,
            )
    except (
        RuntimeError,
        ValueError,
        KeyError,
        OSError,
        subprocess.CalledProcessError,
    ) as exc:
        print(f"{MARKER} refused: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(out, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
