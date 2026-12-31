"""Tests for chutes.guest.__main__ (the host launcher) and the qemu command builders."""

import io
import re
import subprocess
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import chutes.guest.__main__ as guest_main
import chutes.guest.qemu as guest_qemu
import pytest
from chutes.guest.isolation import NO_NEW_PRIVILEGES, PRIVATE_RUN
from chutes.guest.qemu import build_base_cmd, build_base_cmd_snp, build_network


# What every launch puts before QEMU's own command.
PREFIX = [*NO_NEW_PRIVILEGES, *PRIVATE_RUN]
N = len(PREFIX)


def _args(**overrides):
    """A Namespace with every attribute launch_vm reads (CPU, no GPU passthrough)."""
    base = dict(
        image="/tmp/fake.img",
        pass_gpus=False,
        foreground=True,
        config_volume=None,
        cache_volume=None,
        storage_volume=None,
        ssh_port=10022,
        ssh=False,
        network_type="user",
        net_iface=None,
        net_queues=4,
        instance_id=None,
        mem=None,
        vcpus=None,
        guest_cid=3,
        mac=None,
        tee_type="tdx",
        tdx_profile=None,
        snp_cpu_type="EPYC-v4",
        snp_policy="0x30000",
        host_data=None,
        id_block=None,
        id_auth=None,
        kernel=None,
        initrd=None,
        append=None,
        readonly_root=False,
        machine_type=None,
        gpu_assignment=None,
        gpu_profile=None,
        gpu_shape=None,
        gpu_guest_pci_slot=[],
    )
    base.update(overrides)
    return Namespace(**base)


# The CPU launch tests patch the shared subprocess.run, which the -sandbox probe of
# chutes.guest.detection would also receive; they patch the probe by name instead.
@patch("chutes.guest.__main__.require_qemu_sandbox_support")
@patch("chutes.guest.__main__.verify_host_qemu_supported")
@patch("chutes.guest.__main__.subprocess.run")
@patch("chutes.guest.__main__.prepare_assigned_group")
@patch("chutes.guest.__main__.add_volumes")
@patch("chutes.guest.__main__.build_network")
@patch(
    "chutes.guest.__main__.build_base_cmd",
    return_value=["qemu-system-x86_64", "-version"],
)
def test_launch_vm_returns_qemu_nonzero(
    _mock_base,
    _mock_net,
    _mock_vol,
    _mock_pt,
    mock_run,
    _mock_qemu_check,
    mock_probe,
):
    mock_run.return_value = MagicMock(returncode=1)
    assert guest_main.launch_vm(_args()) == 1
    mock_probe.assert_called_once_with("qemu-system-x86_64")


@pytest.mark.parametrize(
    "argv, refusal, prepared",
    [
        (["-name", "gpu"], "argv differs", 1),
        (["-device", "vhost-vsock-pci,guest-cid=17"], "serves all virtual devices", 0),
    ],
)
def test_gpu_launch_refuses_a_command_before_the_start(argv, refusal, prepared):
    group = {
        "reported_profile_id": "b200-8gpu",
        "model": "B200",
        "devices": [{"bdf": "0000:01:00.0", "numa_node": 0}],
    }
    launch_profile = SimpleNamespace(
        model="B200",
        memory_mib=1024,
        vcpus=4,
        smp="4,sockets=1,cores=4,threads=1",
        document={
            "qemu": {
                "machine_type": "pc-q35-10.2",
                "cpu": "host,-kvm-steal-time",
            },
            "firmware": {"filename": "OVMF.inteltdx.fd"},
        },
    )
    profile = SimpleNamespace(
        name="B200",
        vram_gb=192,
        enable_numa_topology=False,
        enable_post_launch_tuning=False,
    )
    args = _args(
        pass_gpus=True,
        gpu_assignment="/run/gpu-assignment.json",
        gpu_profile="b200-8gpu",
        launch_role="gpu",
        expected_argv_sha256="0" * 64,
        qemu_binary="/opt/qemu",
        qemu_sha256="1" * 64,
        machine_type="pc-q35-10.2",
        firmware="/opt/tdvf",
        firmware_sha256="2" * 64,
        process_name="chutes-td-gpu-test",
        readonly_root=True,
        config_volume="/run/config.qcow2",
        storage_volume="/run/scratch.raw",
        cache_volume=None,
        network_type="tap",
        net_iface="vmtap0",
        kernel="/run/vmlinuz",
        initrd="/run/initrd",
        append=(
            "root=/dev/mapper/verity-root "
            f"verity.roothash={'a' * 64} fastboot ro management_mode=platform"
        ),
    )
    with (
        patch(
            "chutes.guest.__main__.load_assignment",
            return_value={"group": group},
        ),
        patch(
            "chutes.guest.gpu_tdx_profiles.load_gpu_tdx_launch_contract",
            return_value=SimpleNamespace(by_id=lambda _profile: launch_profile),
        ),
        patch.dict(guest_main.GPU_PROFILES, {"B200": profile}),
        patch(
            "chutes.guest.__main__.detect_host_mem_gb",
            return_value=4096,
        ),
        patch("chutes.guest.__main__.verify_host_qemu_supported"),
        patch("chutes.guest.__main__._sha256_file", return_value="2" * 64),
        patch(
            "chutes.guest.__main__.build_live_gpu_qemu_argv",
            return_value=["/opt/qemu", *argv],
        ),
        patch("chutes.guest.__main__.prepare_assigned_group") as prepare,
        patch("chutes.guest.__main__.subprocess.run") as run,
        pytest.raises(ValueError, match=refusal),
    ):
        guest_main.launch_vm(args)
    run.assert_not_called()
    assert prepare.call_count == prepared


@patch("chutes.guest.__main__.has_ended", new=lambda pid: False)
def test_stop_existing_vm_refuses_recycled_unrelated_pid(tmp_path):
    pidfile = tmp_path / "td.pid"
    pidfile.write_text("4242")
    real_open = open

    def controlled_open(path, *args, **kwargs):
        if str(path) == "/proc/4242/cmdline":
            return io.BytesIO(b"/usr/bin/unrelated\x00--worker")
        return real_open(path, *args, **kwargs)

    with (
        patch("builtins.open", controlled_open),
        patch("chutes.guest.__main__.os.kill") as kill,
    ):
        assert guest_main.stop_existing_vm(str(pidfile)) is False

    kill.assert_called_once_with(4242, 0)
    assert pidfile.exists()


def test_stop_existing_vm_removes_stale_dead_pidfile(tmp_path):
    pidfile = tmp_path / "td.pid"
    pidfile.write_text("4242")

    with patch(
        "chutes.guest.__main__.os.kill",
        side_effect=ProcessLookupError,
    ):
        assert guest_main.stop_existing_vm(str(pidfile)) is True

    assert not pidfile.exists()


@patch("chutes.guest.__main__.has_ended", new=lambda pid: False)
def test_stop_existing_vm_retains_pidfile_for_unkillable_exact_qemu(tmp_path):
    pidfile = tmp_path / "td.pid"
    pidfile.write_text("4242")
    real_open = open

    def controlled_open(path, *args, **kwargs):
        if str(path) == "/proc/4242/cmdline":
            return io.BytesIO(
                b"qemu-system-x86_64\x00-pidfile\x00" + str(pidfile).encode() + b"\x00"
            )
        return real_open(path, *args, **kwargs)

    ticks = iter(range(100, 1000, 100))
    with (
        patch("builtins.open", controlled_open),
        patch("chutes.guest.__main__.os.kill") as kill,
        patch(
            "chutes.guest.__main__.time.monotonic",
            side_effect=lambda: next(ticks),
        ),
        patch("chutes.guest.__main__.time.sleep"),
    ):
        assert guest_main.stop_existing_vm(str(pidfile)) is False

    assert pidfile.exists()
    assert any(
        call.args == (4242, guest_main.signal.SIGTERM) for call in kill.call_args_list
    )
    assert any(
        call.args == (4242, guest_main.signal.SIGKILL) for call in kill.call_args_list
    )


def test_user_network_ssh_forward_is_loopback_only():
    command = []
    build_network(
        command,
        network_type="user",
        net_iface=None,
        ssh_port=10022,
    )
    netdev = command[command.index("-netdev") + 1]
    assert "hostfwd=tcp:127.0.0.1:10022-:22" in netdev


def test_tap_network_disables_unmeasured_option_rom():
    command = []
    build_network(
        command,
        network_type="tap",
        net_iface="vmtap0",
        ssh_port=10022,
    )
    device = command[command.index("-device") + 1]
    assert "romfile=" in device


def _base_cmd(readonly_root):
    return build_base_cmd(
        mem="8G",
        smp_topology="4,sockets=1,cores=4,threads=1",
        process_name="chutes-td-test",
        cpu_args="host",
        firmware="/tmp/OVMF.inteltdx.fd",
        img_path="/tmp/root.qcow2",
        foreground=True,
        pidfile="/tmp/test.pid",
        logfile="/tmp/test.log",
        readonly_root=readonly_root,
    )


def _base_cmd_snp(readonly_root):
    return build_base_cmd_snp(
        mem="8G",
        vcpus=4,
        process_name="chutes-td-test",
        cpu_args="EPYC-v4",
        firmware="/tmp/OVMF.amdsev.fd",
        img_path="/tmp/root.qcow2",
        foreground=True,
        pidfile="/tmp/test.pid",
        logfile="/tmp/test.log",
        readonly_root=readonly_root,
    )


def _root_drive(cmd):
    return next(
        v for k, v in zip(cmd, cmd[1:]) if k == "-drive" and "virtio-disk0" in v
    )


def test_root_disk_writable_by_default():
    """Generic diagnostics stay explicit; production launchers pass readonly-root."""
    for cmd in (_base_cmd(False), _base_cmd_snp(False)):
        drive = _root_drive(cmd)
        assert "readonly=on" not in drive
        assert "file.locking=off" not in drive


def test_root_disk_readonly_with_flag():
    """--readonly-root (CPU per-chute launcher) shares one dm-verity base image lock-free."""
    for cmd in (_base_cmd(True), _base_cmd_snp(True)):
        drive = _root_drive(cmd)
        assert "readonly=on" in drive
        assert "file.locking=off" in drive


def test_root_disk_has_explicit_bootindex():
    for cmd in (_base_cmd(False), _base_cmd_snp(False)):
        root_device = next(
            value
            for key, value in zip(cmd, cmd[1:])
            if key == "-device" and "drive=virtio-disk0" in value
        )
        assert "bootindex=0" in root_device


def test_snp_direct_kernel_omits_conflicting_root_disk_bootindex():
    cmd = build_base_cmd_snp(
        mem="8G",
        vcpus=4,
        process_name="chutes-td-test",
        cpu_args="EPYC-v4",
        firmware="/tmp/OVMF.amdsev.fd",
        img_path="/tmp/root.qcow2",
        foreground=True,
        pidfile="/tmp/test.pid",
        logfile="/tmp/test.log",
        kernel="/tmp/vmlinuz",
        initrd="/tmp/initrd.img",
        append="root=/dev/mapper/verity-root ro",
        readonly_root=True,
    )
    root_device = next(
        value
        for key, value in zip(cmd, cmd[1:])
        if key == "-device" and "drive=virtio-disk0" in value
    )

    assert "bootindex=" not in root_device


def test_tdx_direct_kernel_uses_versioned_machine_and_omits_bootindex():
    cmd = build_base_cmd(
        mem="16384M",
        smp_topology="4,sockets=1,cores=4,threads=1",
        process_name="chutes-td-test",
        cpu_args="host,-avx10",
        firmware="/tmp/OVMF.inteltdx.fd",
        img_path="/tmp/root.qcow2",
        foreground=True,
        pidfile="/tmp/test.pid",
        logfile="/tmp/test.log",
        readonly_root=True,
        machine_type="pc-q35-10.1",
        smbios_type4="type=4,processor-id=1",
        kernel="/tmp/vmlinuz",
        initrd="/tmp/initrd.img",
        append="root=/dev/mapper/verity-root ro",
    )
    root_device = next(
        value
        for key, value in zip(cmd, cmd[1:])
        if key == "-device" and "drive=virtio-disk0" in value
    )

    # The emulated board's options and -global lines.
    assert cmd[cmd.index("-machine") + 1] == (
        "pc-q35-10.1,kernel_irqchip=split,i8042=off,hpet=off,pit=off,sata=off,"
        "smbus=off,vmport=off,memory-backend=mem0,confidential-guest-support=tdx"
    )
    machine_index = cmd.index("-machine")
    assert cmd[machine_index + 2 : machine_index + 6] == [
        "-global",
        "ICH9-LPC.enable_tco=off",
        "-global",
        "apic-common.vapic=off",
    ]
    assert "-no-reboot" in cmd  # live launch: a guest reset ends QEMU
    assert cmd[cmd.index("-smbios") + 1] == "type=4,processor-id=1"
    assert cmd[cmd.index("-kernel") + 1] == "/tmp/vmlinuz"
    assert cmd[cmd.index("-initrd") + 1] == "/tmp/initrd.img"
    assert "bootindex=" not in root_device


def test_snp_launch_skips_tdx_qemu_gate_and_host_vsock():
    args = _args(tee_type="sev-snp", instance_id="snp-slot", guest_cid=44)
    with (
        patch("chutes.guest.__main__.verify_host_qemu_supported") as verify_qemu,
        patch("chutes.guest.__main__.require_qemu_sandbox_support") as probe,
        patch(
            "chutes.guest.__main__.build_base_cmd_snp",
            return_value=["qemu-system-x86_64"],
        ) as build_snp,
        patch("chutes.guest.__main__.build_network"),
        patch("chutes.guest.__main__.add_volumes"),
        patch(
            "chutes.guest.__main__.subprocess.run",
            return_value=MagicMock(returncode=0),
        ) as run_qemu,
    ):
        assert guest_main.launch_vm(args) == 0

    verify_qemu.assert_not_called()
    probe.assert_called_once_with("qemu-system-x86_64")
    # SEV-SNP never carries a vsock device (no host QGS relay).
    assert not any(
        token.startswith("vhost-vsock-pci") for token in run_qemu.call_args.args[0]
    )
    assert run_qemu.call_args.args[0][: N + 2] == [
        *PREFIX,
        "numactl",
        "--interleave=all",
    ]
    kwargs = build_snp.call_args.kwargs
    assert kwargs["process_name"] == "chutes-td-snp-slot"
    assert kwargs["pidfile"].endswith("/tdx-td-snp-slot.pid")
    assert kwargs["firmware"].endswith("/firmware/OVMF.amdsev.fd")


def test_tdx_cpu_launch_keeps_per_instance_identity_and_unique_network_values():
    args = _args(
        tee_type="tdx",
        instance_id="cpu-slot",
        guest_cid=99,
        mem="12G",
        vcpus=4,
    )
    with (
        patch("chutes.guest.__main__.verify_host_qemu_supported") as verify_qemu,
        patch("chutes.guest.__main__.require_qemu_sandbox_support") as probe,
        patch(
            "chutes.guest.__main__.build_base_cmd",
            return_value=["qemu-system-x86_64"],
        ) as build_tdx,
        patch("chutes.guest.__main__.build_network") as build_net,
        patch("chutes.guest.__main__.add_volumes"),
        patch(
            "chutes.guest.__main__.subprocess.run",
            return_value=MagicMock(returncode=0),
        ) as run_qemu,
    ):
        assert guest_main.launch_vm(args) == 0

    verify_qemu.assert_called_once_with(
        require_measured_contract=False,
        qemu_binary="qemu-system-x86_64",
        expected_sha256=None,
        expected_machine_type=None,
    )
    probe.assert_called_once_with("qemu-system-x86_64")
    assert run_qemu.call_args.args[0][: N + 2] == [
        *PREFIX,
        "numactl",
        "--interleave=all",
    ]
    build_kwargs = build_tdx.call_args.kwargs
    assert build_kwargs["process_name"] == "chutes-td-cpu-slot"
    assert build_kwargs["pidfile"].endswith("/tdx-td-cpu-slot.pid")
    assert build_kwargs["firmware"].endswith("/firmware/OVMF.inteltdx.fd")
    assert build_kwargs["mem"] == "12G"
    assert build_kwargs["smp_topology"] == "4,sockets=1,cores=4,threads=1"
    assert build_net.call_args.kwargs["mac"] == guest_main._derive_mac("cpu-slot")
    # cpu_only TDX launches carry no vhost-vsock-pci: the guest quotes
    # through configfs-tsm and refuses the vsock transports; --guest-cid stays accepted.
    assert args.guest_cid == 99
    assert not any(
        token.startswith("vhost-vsock-pci") for token in run_qemu.call_args.args[0]
    )


def test_tdx_profile_launch_passes_direct_boot_contract():
    args = _args(
        tee_type="tdx",
        tdx_profile="4vcpu-16g",
        instance_id="cpu-slot",
        mem="16G",
        vcpus=4,
        kernel="/tmp/vmlinuz",
        initrd="/tmp/initrd",
        append="root=/dev/mapper/verity-root ro",
        network_type="tap",
        net_iface="vmtap0",
    )
    with (
        patch("chutes.guest.__main__.verify_host_qemu_supported") as verify_qemu,
        patch("chutes.guest.__main__.require_qemu_sandbox_support") as probe,
        patch("chutes.guest.tdx_profiles.require_firmware_digest"),
        patch(
            "chutes.guest.__main__.build_base_cmd",
            return_value=["qemu-system-x86_64"],
        ) as build_tdx,
        patch("chutes.guest.__main__.build_network"),
        patch("chutes.guest.__main__.add_volumes"),
        patch(
            "chutes.guest.__main__.subprocess.run",
            return_value=MagicMock(returncode=0),
        ),
    ):
        assert guest_main.launch_vm(args) == 0

    verify_qemu.assert_called_once_with(
        require_measured_contract=True,
        qemu_binary="qemu-system-x86_64",
        expected_sha256=None,
        expected_machine_type=None,
    )
    probe.assert_called_once_with("qemu-system-x86_64")
    kwargs = build_tdx.call_args.kwargs
    # The 26.04 CPU launch contract's machine type and direct boot.
    assert kwargs["machine_type"] == "pc-q35-10.2"
    assert kwargs["kernel"] == "/tmp/vmlinuz"
    assert kwargs["initrd"] == "/tmp/initrd"
    assert kwargs["append"].endswith(" ro")


# --- The fail-closed -sandbox pre-flight on the exec'd binary ---

_QEMU_VERSION_LINE = (
    "QEMU emulator version 10.2.1 (Debian 1:10.2.1+ds-1ubuntu3.4+chutes2)\n"
)


def _recording_run(probe_returncode=0, probe_stdout=_QEMU_VERSION_LINE):
    """A subprocess.run stand-in: answers the -sandbox probe, "starts" QEMU otherwise."""
    calls = []

    def run(argv, *args, **kwargs):
        calls.append(list(argv))
        if argv[-1:] == ["-version"] and "-sandbox" in argv:
            return subprocess.CompletedProcess(
                argv, probe_returncode, stdout=probe_stdout, stderr=""
            )
        return subprocess.CompletedProcess(argv, 0)

    return run, calls


@pytest.mark.parametrize("refused", [False, True], ids=["accepted", "refused"])
@pytest.mark.parametrize("tee", ["tdx_role_binary", "snp"])
def test_launch_probes_the_exec_binary_for_sandbox_support(tee, refused):
    from chutes.guest.qemu import QEMU_SANDBOX_OPTION

    if tee == "snp":
        args = _args(tee_type="sev-snp", instance_id="snp-slot")
        binary = "qemu-system-x86_64"  # build_base_cmd_snp execs the PATH default
    else:
        args = _args(
            tee_type="tdx", instance_id="cpu-slot", qemu_binary="/opt/role/qemu"
        )
        binary = "/opt/role/qemu"  # the role-scoped --qemu-binary
    run, calls = _recording_run(probe_returncode=1 if refused else 0)
    with (
        patch("chutes.guest.__main__.verify_host_qemu_supported"),
        patch("chutes.guest.detection.subprocess.run", run),
        patch("chutes.guest.__main__.print_vm_status"),
    ):
        if refused:
            with pytest.raises(ValueError, match="does not accept -sandbox"):
                guest_main.launch_vm(args)
        else:
            assert guest_main.launch_vm(args) == 0
    probe = [binary, "-sandbox", QEMU_SANDBOX_OPTION, "-version"]
    assert calls[0] == probe
    if refused:
        assert calls == [probe]  # no QEMU process was started
    else:
        assert len(calls) == 2
        launched = calls[1]
        assert launched[N : N + 3] == ["numactl", "--interleave=all", binary]
        assert launched[launched.index("-sandbox") + 1] == QEMU_SANDBOX_OPTION


def test_sandbox_probe_refuses_missing_hanging_or_versionless_binaries():
    from chutes.guest import detection

    def missing(*args, **kwargs):
        raise FileNotFoundError("qemu-system-x86_64")

    def hanging(argv, *args, **kwargs):
        raise subprocess.TimeoutExpired(argv, 10)

    for run in (
        missing,
        hanging,
        _recording_run(probe_stdout="")[0],
        _recording_run(probe_returncode=1)[0],
    ):
        with (
            patch("chutes.guest.detection.subprocess.run", run),
            pytest.raises(ValueError, match="refusing to launch"),
        ):
            detection.require_qemu_sandbox_support("/usr/bin/qemu-system-x86_64")
    with patch("chutes.guest.detection.subprocess.run", _recording_run()[0]):
        assert detection.require_qemu_sandbox_support("/usr/bin/qemu") is None


def test_a_gpu_launch_has_the_same_sandbox_and_asks_its_own_binary_for_it():
    probe = MagicMock()
    result, run, _pin = _platform_launch(_platform_gpu_args(), probe=probe)
    assert result == 0
    probe.assert_called_once_with("/opt/qemu")
    launched = run.call_args.args[0]
    assert launched[launched.index("-sandbox") + 1] == guest_qemu.QEMU_SANDBOX_OPTION


# --- The GPU platform launch: the shape's NUMA/PXB topology ---

_FIXTURE_CONTRACT = (
    Path(__file__).resolve().parents[1]
    / "fixtures/gpu_platform_profile_contract_v1.json"
)


def _platform_gpu_args(**overrides):
    values = dict(
        pass_gpus=True,
        gpu_assignment="/run/gpu-assignment.json",
        gpu_profile="rtxpro6000-8gpu",
        gpu_shape="rtxpro6000-8gpu-1gpu-n0",
        gpu_guest_pci_slot=["0000:81:00.0"],
        launch_role="gpu",
        expected_argv_sha256=None,
        qemu_binary="/opt/qemu",
        qemu_sha256="1" * 64,
        machine_type="pc-q35-10.2",
        firmware="/opt/tdvf",
        firmware_sha256="2" * 64,
        process_name="chutes-td-gpu-test",
        readonly_root=True,
        config_volume="/run/config.qcow2",
        storage_volume="/run/scratch.raw",
        cache_volume=None,
        network_type="tap",
        net_iface="vmtap0",
        kernel="/run/vmlinuz",
        initrd="/run/initrd",
        append=(
            "root=/dev/mapper/verity-root "
            f"verity.roothash={'a' * 64} fastboot ro management_mode=platform"
        ),
        foreground=False,
        instance_id="abc123def456",
    )
    values.update(overrides)
    return _args(**values)


def _platform_launch(args, probe=None, *, gpu_numa_node=0, host_nodes=(0, 1)):
    """Run launch_vm on the platform path with every host read patched."""

    from chutes.guest.gpu_tdx_profiles import load_gpu_platform_profile_contract

    contract = load_gpu_platform_profile_contract(_FIXTURE_CONTRACT)
    group = {
        "devices": [
            {"bdf": "0000:17:00.0", "numa_node": gpu_numa_node, "pci_device_id": "2bb5"}
        ]
    }
    run = MagicMock(return_value=MagicMock(returncode=0))
    pin = MagicMock()

    def require_host():
        if list(host_nodes) != [0, 1]:
            raise ValueError("this host reports another NUMA layout")
        return [0, 1]

    with (
        patch(
            "chutes.guest.__main__.require_qemu_sandbox_support", probe or MagicMock()
        ),
        patch(
            "chutes.guest.__main__.load_lease_subset_assignment",
            return_value={"group": group},
        ),
        patch(
            "chutes.guest.gpu_tdx_profiles.load_gpu_platform_profile_contract",
            return_value=contract,
        ),
        patch(
            "chutes.guest.__main__.require_platform_numa_host", side_effect=require_host
        ),
        patch("chutes.guest.__main__.use_numa_topology", return_value=True),
        patch("chutes.guest.__main__.host_numa_nodes", return_value=list(host_nodes)),
        patch("chutes.guest.__main__.detect_host_mem_gb", return_value=4096),
        patch("chutes.guest.__main__.verify_host_qemu_supported"),
        patch("chutes.guest.__main__._sha256_file", return_value="2" * 64),
        patch("chutes.guest.__main__.subprocess.run", run),
        patch("chutes.guest.__main__.apply_post_launch_tuning", pin),
        patch("chutes.guest.__main__.print_vm_status"),
    ):
        result = guest_main.launch_vm(args)
    return result, run, pin


def test_platform_gpu_launch_realizes_the_shape_numa_pxb_topology_and_pins():
    result, run, pin = _platform_launch(_platform_gpu_args())
    assert result == 0
    argv = run.call_args.args[0]
    # Guest NUMA topology binds memory per node; no numactl prefix.
    assert argv[: N + 1] == [*PREFIX, "/opt/qemu"]
    assert argv[argv.index("-smp") + 1] == "14,sockets=2,cores=7,threads=1"
    assert (
        "memory-backend-ram,id=mem-node0,size=57344M,host-nodes=0,policy=bind" in argv
    )
    assert (
        "memory-backend-ram,id=mem-node1,size=57344M,host-nodes=1,policy=bind" in argv
    )
    assert "node,nodeid=1,memdev=mem-node1" in argv
    assert "pxb-pcie,bus_nr=128,id=pxb_numa0,numa_node=0,bus=pcie.0,addr=0x18" in argv
    assert (
        "pcie-root-port,port=16,chassis=1,id=rp1,bus=pxb_numa0,addr=0x1,hotplug=off"
        in argv
    )
    assert "vfio-pci,host=0000:17:00.0,bus=rp1,addr=0x0,iommufd=iommufd0" in argv
    # The emulated board's options and -global lines.
    assert argv[argv.index("-machine") + 1] == (
        "pc-q35-10.2,kernel_irqchip=split,i8042=off,hpet=off,pit=off,sata=off,"
        "smbus=off,vmport=off,confidential-guest-support=tdx"
    )
    machine_index = argv.index("-machine")
    assert argv[machine_index + 2 : machine_index + 6] == [
        "-global",
        "ICH9-LPC.enable_tco=off",
        "-global",
        "apic-common.vapic=off",
    ]
    assert "-no-reboot" in argv
    # Pinning uses the host-node list the shape is measured for.
    pin.assert_called_once_with(
        pidfile="/run/chutes/tds/tdx-td-abc123def456.pid",
        vcpus_total=14,
        host_nodes=[0, 1],
        pin_threads=True,
        guest_gpus=["0000:17:00.0"],
    )


def test_platform_gpu_launch_refuses_an_assignment_on_the_wrong_node():
    with pytest.raises(
        ValueError, match="NUMA layout .* differs from the signed shape"
    ):
        _platform_launch(_platform_gpu_args(), gpu_numa_node=1)


def test_platform_gpu_launch_refuses_claims_with_a_flat_slot_map():
    with pytest.raises(ValueError, match="expected_guest_pci_slots"):
        _platform_launch(_platform_gpu_args(gpu_guest_pci_slot=["0000:01:00.0"]))


def test_platform_gpu_launch_refuses_a_host_without_the_measured_numa_nodes():
    with pytest.raises(ValueError, match="another NUMA layout"):
        _platform_launch(_platform_gpu_args(), host_nodes=(0,))


# --- The SEV-SNP launch under its contract, and the SNP GPU parser rule ---

_SNP_ROLE_QEMU = "/opt/role/qemu-system-x86_64"
_SNP_ROLE_FIRMWARE = "/opt/role/OVMF.amdsev.fd"
_SNP_ROLE_DIGESTS = {_SNP_ROLE_QEMU: "1" * 64, _SNP_ROLE_FIRMWARE: "2" * 64}


def _snp_storage_args(**overrides):
    # A SEV-SNP storage-guest launch under the role's launch contract: its profile, the storage
    # CPU and the storage role's device list.
    values = dict(
        tee_type="sev-snp",
        launch_role="storage",
        instance_id="storage-host",
        image="/run/chutes/storage.qcow2",
        config_volume="/run/chutes/config.qcow2",
        storage_volume="/run/chutes/scratch.raw",
        cache_volume="/run/chutes/chutefs-data.raw",
        snp_profile="4vcpu-16g",
        snp_cpu_type="EPYC-v4,phys-bits=48",
        mem="16G",
        vcpus=4,
        kernel="/run/chutes/storage.vmlinuz",
        initrd="/run/chutes/storage.initrd",
        append="root=/dev/mapper/verity-root ro",
        readonly_root=True,
        network_type="tap",
        net_iface="vmtap7",
        foreground=False,
        qemu_binary=_SNP_ROLE_QEMU,
        qemu_sha256=_SNP_ROLE_DIGESTS[_SNP_ROLE_QEMU],
        firmware=_SNP_ROLE_FIRMWARE,
        firmware_sha256=_SNP_ROLE_DIGESTS[_SNP_ROLE_FIRMWARE],
        machine_type="pc-q35-10.2",
    )
    values.update(overrides)
    return _args(**values)


def _snp_storage_launch(args, digests=None):
    table = _SNP_ROLE_DIGESTS if digests is None else digests

    def digest(path):
        if path not in table:
            raise FileNotFoundError(path)
        return table[path]

    run = MagicMock(return_value=MagicMock(returncode=0))
    with (
        patch("chutes.guest.__main__.require_qemu_sandbox_support") as probe,
        patch("chutes.guest.__main__.verify_host_qemu_supported") as verify_tdx,
        patch("chutes.guest.__main__._sha256_file", side_effect=digest),
        patch("chutes.guest.__main__.subprocess.run", run),
        patch("chutes.guest.__main__.print_vm_status"),
    ):
        try:
            result = guest_main.launch_vm(args)
        finally:
            verify_tdx.assert_not_called()
    return result, run, probe


def test_snp_storage_role_launch_runs_the_contract_qemu_firmware_and_machine():
    from chutes.guest.machine import live_machine_options, machine_option

    result, run, probe = _snp_storage_launch(_snp_storage_args())
    assert result == 0
    argv = run.call_args.args[0]
    assert argv[N : N + 3] == ["numactl", "--interleave=all", _SNP_ROLE_QEMU]
    assert argv[argv.index("-bios") + 1] == _SNP_ROLE_FIRMWARE
    machine = argv[argv.index("-machine") + 1]
    assert machine == machine_option(
        "pc-q35-10.2", tee="sev-snp", memory_backend="ram0"
    )
    # The emulated board's options.
    assert machine == (
        "pc-q35-10.2,i8042=off,hpet=off,pit=off,sata=off,smbus=off,vmport=off,"
        "memory-backend=ram0,confidential-guest-support=sev0"
    )
    assert machine in live_machine_options("pc-q35-10.2")
    # The storage CPU, never the parser's bare EPYC-v4.
    assert argv[argv.index("-cpu") + 1] == "EPYC-v4,phys-bits=48"
    # The SNP storage guest carries one -sandbox, probed on the exec'd binary.
    assert argv.count("-sandbox") == 1
    probe.assert_called_once_with(_SNP_ROLE_QEMU)
    # vmport=off is the board's, on every shape; the storage guest carries it exactly once,
    # with the board's -global lines.
    assert machine.split(",").count("vmport=off") == 1
    machine_index = argv.index("-machine")
    assert argv[machine_index + 2 : machine_index + 6] == [
        "-global",
        "ICH9-LPC.enable_tco=off",
        "-global",
        "apic-common.vapic=off",
    ]


@pytest.mark.parametrize(
    "digests",
    [
        {**_SNP_ROLE_DIGESTS, _SNP_ROLE_QEMU: "f" * 64},
        {**_SNP_ROLE_DIGESTS, _SNP_ROLE_FIRMWARE: "f" * 64},
        {_SNP_ROLE_FIRMWARE: "2" * 64},
        {_SNP_ROLE_QEMU: "1" * 64},
    ],
    ids=["qemu-mismatch", "firmware-mismatch", "qemu-missing", "firmware-missing"],
)
def test_snp_contract_digest_mismatch_refuses_before_qemu(digests):
    with pytest.raises(ValueError, match="role-scoped SEV-SNP") as refused:
        _snp_storage_launch(_snp_storage_args(), digests=digests)
    assert "does not match" in str(refused.value) or "unavailable" in str(refused.value)


def test_snp_partial_role_contract_is_refused_before_qemu():
    for missing in ("qemu_sha256", "firmware", "machine_type"):
        with pytest.raises(ValueError, match="requires qemu binary/hash"):
            _snp_storage_launch(_snp_storage_args(**{missing: None}))


def test_snp_contract_less_launch_keeps_the_path_qemu_and_bare_q35():
    """The contract-less CPU SNP launch: no contract, no digest read, the snapshot argv identity."""
    args = _args(tee_type="sev-snp", instance_id="snp-slot")
    with (
        patch("chutes.guest.__main__._sha256_file") as digest,
        patch("chutes.guest.__main__.require_qemu_sandbox_support") as probe,
        patch(
            "chutes.guest.__main__.build_base_cmd_snp",
            return_value=["qemu-system-x86_64"],
        ) as build_snp,
        patch("chutes.guest.__main__.build_network"),
        patch("chutes.guest.__main__.add_volumes"),
        patch(
            "chutes.guest.__main__.subprocess.run",
            return_value=MagicMock(returncode=0),
        ),
    ):
        assert guest_main.launch_vm(args) == 0
    digest.assert_not_called()
    probe.assert_called_once_with("qemu-system-x86_64")
    kwargs = build_snp.call_args.kwargs
    assert kwargs["qemu_binary"] == "qemu-system-x86_64"
    assert kwargs["machine_type"] == "q35"
    assert kwargs["firmware"].endswith("/firmware/OVMF.amdsev.fd")


def _parse_only(argv, monkeypatch):
    """Run main()'s parser; launch_vm is replaced so nothing starts."""
    monkeypatch.setattr("sys.argv", ["chutes.guest", *argv])
    launched = MagicMock(return_value=0)
    with (
        patch.object(guest_main, "stop_existing_vm", return_value=True),
        patch.object(guest_main, "_ensure_runtime_dir"),
        patch.object(guest_main, "launch_vm", launched),
    ):
        result = guest_main.main()
    return result, launched


_SNP_GPU_CLI = [
    "--image",
    "/run/gpu.qcow2",
    "--tee-type",
    "sev-snp",
    "--pass-gpus",
    "--gpu-assignment",
    "/run/gpu-assignment.json",
    "--gpu-profile",
    "rtxpro6000-snp-8gpu",
    "--launch-role",
    "gpu",
    "--expected-argv-sha256",
    "0" * 64,
    "--qemu-binary",
    "/opt/snp/qemu-system-x86_64",
    "--qemu-sha256",
    "1" * 64,
    "--firmware",
    "/opt/snp/OVMF.amdsev.1g.fd",
    "--firmware-sha256",
    "2" * 64,
    "--machine-type",
    "pc-q35-10.2",
    "--readonly-root",
    "--config-volume",
    "/run/config.qcow2",
    "--storage-volume",
    "/run/scratch.raw",
    "--network-type",
    "tap",
    "--net-iface",
    "vmtap0",
    "--kernel",
    "/run/vmlinuz",
    "--initrd",
    "/run/initrd",
    "--append",
    "root=/dev/mapper/verity-root ro management_mode=platform",
    "--instance-id",
    "abc123def456",
]


def test_pass_gpus_with_sev_snp_requires_a_gpu_shape(monkeypatch, capsys):
    with pytest.raises(SystemExit):
        _parse_only(_SNP_GPU_CLI, monkeypatch)
    assert "--pass-gpus with --tee-type sev-snp requires --gpu-shape" in (
        capsys.readouterr().err
    )
    result, launched = _parse_only(
        [
            *_SNP_GPU_CLI,
            "--gpu-shape",
            "rtxpro6000-snp-8gpu-1gpu-flat",
            "--gpu-guest-pci-slot",
            "0000:01:00.0",
        ],
        monkeypatch,
    )
    assert result == 0
    (args,) = launched.call_args.args
    assert (args.tee_type, args.gpu_shape) == (
        "sev-snp",
        "rtxpro6000-snp-8gpu-1gpu-flat",
    )


# --- --systemd-scope starts the daemonized QEMU in its own transient scope ---


def _launched(args, result=None):
    with (
        patch("chutes.guest.__main__.verify_host_qemu_supported"),
        patch("chutes.guest.__main__.require_qemu_sandbox_support"),
        patch(
            "chutes.guest.__main__.build_base_cmd",
            return_value=[
                "qemu-system-x86_64",
                "-daemonize",
                "-pidfile",
                "/run/chutes/tds/tdx-td-cpu-slot.pid",
                "-m",
                "12G",
                "-smp",
                "4,sockets=1",
            ],
        ),
        patch("chutes.guest.__main__.build_network"),
        patch("chutes.guest.__main__.add_volumes"),
        patch("chutes.guest.__main__.secrets.token_hex", return_value="0a1b2c3d"),
        patch(
            "chutes.guest.__main__.subprocess.run",
            return_value=result or MagicMock(returncode=0, stdout=""),
        ) as run_qemu,
    ):
        returncode = guest_main.launch_vm(args)
    (call,) = run_qemu.call_args_list
    return returncode, call


def _launched_argv(args):
    returncode, call = _launched(args)
    assert returncode == 0
    # Every program of the launch command, QEMU included, starts with the call filter.
    assert call.kwargs.pop("preexec_fn") is guest_main.limit_calls
    if getattr(args, "systemd_scope", False):
        assert call.kwargs == {
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
            "text": True,
            "errors": "replace",
        }
    else:
        assert call.kwargs == {"stderr": subprocess.STDOUT}
    return call.args[0]


def test_systemd_scope_runs_the_daemonized_qemu_in_its_own_transient_scope():
    shape = dict(
        tee_type="tdx", instance_id="cpu-slot", mem="12G", vcpus=4, foreground=False
    )
    plain = _launched_argv(_args(**shape))
    scoped = _launched_argv(_args(**shape, systemd_scope=True))
    # systemd-run --scope registers the scope, moves itself into it and execs the unchanged
    # command line, so QEMU (and its -daemonize child) live in
    # chutes-tds.slice/chutes-td-cpu-slot-<nonce>.scope, never in the caller's service cgroup.
    assert scoped == [
        "systemd-run",
        "--scope",
        "--quiet",
        "--collect",
        "--expand-environment=no",
        "--slice=chutes-tds.slice",
        "--unit=chutes-td-cpu-slot-0a1b2c3d",
        "--description=Chutes TD cpu-slot",
        # Shutdown order: the host agent stops first, then the TD, then the data mount.
        "--property=Before=chutes-l0-launch.service",
        "--property=RequiresMountsFor=/var/lib/chutes",
        # 12 GiB, a 32nd part of them and 8 GiB; four vCPUs and 256.
        f"--property=MemoryMax={20864 * 1024 * 1024}",
        "--property=TasksMax=260",
        "--property=DevicePolicy=closed",
        "--property=DeviceAllow=/dev/kvm rw",
        "--",
        *plain,
    ]
    assert plain[:N] == PREFIX
    assert plain[N : N + 3] == ["numactl", "--interleave=all", "qemu-system-x86_64"]


def test_a_failed_scoped_launch_reports_systemd_runs_error_on_stderr(capsys):
    # The host agent logs the launcher's stdout at debug only; its launch error carries stderr.
    refused = "Failed to start transient scope unit: Unit chutes-td-cpu-slot-0a1b2c3d.scope already exists."
    args = _args(
        tee_type="tdx", instance_id="cpu-slot", foreground=False, systemd_scope=True
    )
    returncode, _ = _launched(
        args, subprocess.CompletedProcess([], 1, stdout=refused + "\n")
    )
    assert returncode == 1
    captured = capsys.readouterr()
    assert refused in captured.out
    assert captured.err.splitlines()[-2:] == [
        "Error: systemd-run scope or QEMU failed (exit 1):",
        refused,
    ]


def test_a_failed_scoped_launch_repeats_only_the_output_tail(capsys):
    noise = "x" * (guest_main.SCOPE_FAILURE_TAIL * 2)
    args = _args(
        tee_type="tdx", instance_id="cpu-slot", foreground=False, systemd_scope=True
    )
    returncode, _ = _launched(
        args, subprocess.CompletedProcess([], 3, stdout=noise + "\nqemu: boom\n")
    )
    assert returncode == 3
    err = capsys.readouterr().err
    assert err.rstrip().endswith("qemu: boom")
    assert len(err) < guest_main.SCOPE_FAILURE_TAIL + 200


def test_systemd_scope_unit_names_are_unique_per_launch_of_one_instance():
    first, second = (guest_main.systemd_scope_prefix("stor4174112d") for _ in range(2))
    units = [
        next(arg for arg in prefix if arg.startswith("--unit="))
        for prefix in (first, second)
    ]
    assert all(
        re.fullmatch(r"--unit=chutes-td-stor4174112d-[0-9a-f]{8}", unit)
        for unit in units
    )
    assert units[0] != units[1]
    assert first[-1] == second[-1] == "--"


@pytest.mark.parametrize(
    "argv",
    [
        ["--image", "/run/td.qcow2", "--systemd-scope"],
        [
            "--image",
            "/run/td.qcow2",
            "--instance-id",
            "cpu-slot",
            "--foreground",
            "--systemd-scope",
        ],
    ],
    ids=["no-instance-id", "foreground"],
)
def test_systemd_scope_requires_an_instance_and_a_daemonized_launch(
    argv, monkeypatch, capsys
):
    with pytest.raises(SystemExit):
        _parse_only(argv, monkeypatch)
    assert "--systemd-scope requires --instance-id and a daemonized launch" in (
        capsys.readouterr().err
    )


def test_systemd_scope_is_parsed_only_when_requested(monkeypatch):
    base = ["--image", "/run/td.qcow2", "--instance-id", "cpu-slot"]
    result, launched = _parse_only([*base, "--systemd-scope"], monkeypatch)
    assert result == 0 and launched.call_args.args[0].systemd_scope is True
    result, launched = _parse_only(base, monkeypatch)
    assert result == 0 and launched.call_args.args[0].systemd_scope is False
