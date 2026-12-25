"""The stage-0 kernel's modules (Ubuntu 26.04 ships no linux-modules-extra): stage 0
takes its kernel and every module from the pinned archive kernel the common role installs, and the build
fails, right after the install, when a module stage 0 or the owner OS needs is missing from that tree
(owner-vm-stage0-kernel-modules.py)."""

import importlib.util
import os

import pytest
import yaml

from .conftest import REPO_ROOT

ROLE = REPO_ROOT / "ansible/guest/roles/owner-vm-stage0"
SCRIPT = ROLE / "files/owner-vm-stage0-kernel-modules.py"
RELEASE = "7.0.0-30-generic"


def _load():
    spec = importlib.util.spec_from_file_location("ovm_kernel_modules", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


modules = _load()


def _tree(tmp_path, *, loadable=None, builtin=None):
    """A kernel module tree as linux-modules-<release> and depmod leave it."""
    root = tmp_path / "root"
    base = root / "usr/lib/modules" / RELEASE
    base.mkdir(parents=True)
    loadable = (
        loadable
        if loadable is not None
        else {
            "dm_crypt": "kernel/drivers/md/dm-crypt.ko.zst",
            "dm_integrity": "kernel/drivers/md/dm-integrity.ko.zst",
            "wireguard": "kernel/drivers/net/wireguard/wireguard.ko.zst",
            "br_netfilter": "kernel/net/bridge/br_netfilter.ko.zst",
            "xt_MASQUERADE": "kernel/net/netfilter/xt_MASQUERADE.ko.zst",
            "gve": "kernel/drivers/net/ethernet/google/gve/gve.ko.zst",
        }
    )
    builtin = (
        builtin
        if builtin is not None
        else ["kernel/drivers/acpi/button.ko", "kernel/drivers/virtio/virtio_pci.ko"]
    )
    lines = []
    for path in loadable.values():
        (base / path).parent.mkdir(parents=True, exist_ok=True)
        (base / path).write_bytes(b"\x28\xb5\x2f\xfd module")
        lines.append(f"{path}:")
    (base / "modules.dep").write_text("\n".join(lines) + "\n")
    (base / "modules.builtin").write_text("\n".join(builtin) + "\n")
    return root


def test_every_required_module_built_in_or_present_passes(tmp_path, capsys):
    root = _tree(tmp_path)
    wanted = ["button", "virtio_pci", "dm-crypt", "dm_integrity", "wireguard", "gve"]
    assert modules.missing(root, RELEASE, wanted) == []
    argv = ["--release", RELEASE, "--root", str(root), *wanted]
    assert modules.main(argv) == 0
    assert capsys.readouterr().out.strip() == (
        f"owner-vm-stage0 kernel modules: 6 required, all present in {RELEASE}"
    )


def test_a_missing_module_fails_the_build(tmp_path, capsys):
    root = _tree(tmp_path)
    base = root / "usr/lib/modules" / RELEASE
    # Listed by modules.dep but its file is gone; listed with an empty file; never shipped.
    (base / "kernel/drivers/net/wireguard/wireguard.ko.zst").unlink()
    (base / "kernel/net/bridge/br_netfilter.ko.zst").write_bytes(b"")
    problems = modules.missing(
        root, RELEASE, ["wireguard", "br_netfilter", "overlay", "xt_MASQUERADE"]
    )
    assert problems == [
        "wireguard: modules.dep names kernel/drivers/net/wireguard/wireguard.ko.zst, which is absent",
        "br_netfilter: kernel/net/bridge/br_netfilter.ko.zst is not a non-empty regular file",
        f"overlay: neither built into {RELEASE} nor in its modules.dep",
    ]
    assert modules.main(["--release", RELEASE, "--root", str(root), "overlay"]) == 1
    assert "overlay: neither built into" in capsys.readouterr().err
    # A link where the module file should be is not the module.
    os.symlink("/dev/null", base / "kernel/drivers/net/wireguard/wireguard.ko.zst")
    assert modules.missing(root, RELEASE, ["wireguard"]) == [
        "wireguard: kernel/drivers/net/wireguard/wireguard.ko.zst is not a non-empty regular file"
    ]


def test_a_kernel_without_its_module_tree_fails(tmp_path):
    assert modules.missing(tmp_path, RELEASE, ["button"]) == [
        f"{RELEASE}: no modules.dep (the kernel's module tree is not installed)"
    ]
    root = _tree(tmp_path)
    assert modules.missing(root, "7.0.0-31-generic", ["button"]) == [
        "7.0.0-31-generic: no modules.dep (the kernel's module tree is not installed)"
    ]


def test_the_required_set_covers_stage0_and_the_owner_os():
    defaults = yaml.safe_load((ROLE / "defaults/main.yml").read_text())
    required = set(defaults["owner_vm_stage0_kernel_modules"])
    for group in (
        {"button"},  # the ACPI power button
        {"dm_mod", "dm_crypt", "dm_integrity", "dm_verity", "hmac", "sha256", "xts"},
        {"wireguard"},
        {"overlay", "bridge", "br_netfilter", "veth", "nf_tables", "nft_compat"},
        {"nf_nat", "nf_conntrack", "xt_conntrack", "xt_MASQUERADE", "xt_addrtype"},
        {"xt_nat", "xt_tcpudp", "ip_tables", "iptable_nat", "vxlan", "ip_vs"},
        {"virtio_pci", "virtio_blk", "virtio_scsi", "virtio_net", "scsi_mod", "sd_mod"},
        {"nvme", "nvme_core", "gve"},
        {"tdx_guest", "sev_guest", "tsm_report"},
    ):
        assert group <= required, group - required
    assert len(defaults["owner_vm_stage0_kernel_modules"]) == len(required)


def test_stage0_takes_its_modules_from_the_pinned_kernel_package_and_checks_them():
    tasks = yaml.safe_load((ROLE / "tasks/main.yml").read_text())
    names = [task["name"] for task in tasks]
    text = (ROLE / "tasks/main.yml").read_text()
    # No package outside the pinned kernel: 26.04 has no linux-modules-extra (named in comments only).
    for path in (
        ROLE / "tasks/main.yml",
        REPO_ROOT / "ansible/guest/playbooks/owner-vm-stage0.yml",
        ROLE / "defaults/main.yml",
    ):
        assert not [
            line
            for line in path.read_text().splitlines()
            if "linux-modules-extra" in line and not line.lstrip().startswith("#")
        ], path
    read = names.index("Read the stage-0 kernel's module package version")
    pinned = names.index(
        "Require the stage-0 kernel's modules from the pinned kernel package"
    )
    check = names.index(
        "Require every module stage 0 and the owner OS need in the stage-0 kernel"
    )
    tools = names.index(
        "Install stage 0's tools"
    )
    purge = names.index(
        "Purge services, setuid helpers and sudo the stage-0 allowlist does not admit"
    )
    assert tools < read < pinned < check < purge
    assert tasks[read]["ansible.builtin.command"]["argv"] == [
        "dpkg-query",
        "--showformat=${Version}",
        "--show",
        "linux-modules-{{ guest_native_kernel_release }}",
    ]
    assert tasks[pinned]["ansible.builtin.assert"]["that"] == [
        "owner_vm_stage0_modules_package.stdout == guest_native_kernel_version"
    ]
    script = tasks[check]["ansible.builtin.script"]
    assert script["cmd"].split()[:3] == [
        "owner-vm-stage0-kernel-modules.py",
        "--release",
        "{{",
    ]
    assert "guest_native_kernel_release" in script["cmd"]
    assert "owner_vm_stage0_kernel_modules" in script["cmd"]
    assert script["executable"] == "/usr/bin/python3"
    assert os.access(SCRIPT, os.X_OK)
    # The same list is the allowlist assertion's (checked again at the end of the build guest).
    policy = " ".join(text.split("      kernel_modules: >-\n")[1].split("pinned_venvs")[0].split())
    assert policy.startswith(
        "{{ owner_vm_stage0_kernel_modules + (['nvidia', 'nvidia_uvm'] if (owner_vm_stage0_gpu |"
    )


@pytest.mark.parametrize(
    "entry, name",
    [
        ("kernel/drivers/md/dm-crypt.ko.zst", "dm_crypt"),
        ("kernel/net/netfilter/xt_MASQUERADE.ko.xz", "xt_MASQUERADE"),
        ("kernel/drivers/acpi/button.ko", "button"),
        ("kernel/fs/overlayfs/overlay.ko.gz", "overlay"),
    ],
)
def test_module_names_follow_modprobe(entry, name):
    assert modules.module_name(entry) == name
