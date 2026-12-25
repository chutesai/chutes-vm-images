import base64
import hashlib
import importlib.util
import json
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "guest-tools/scripts/tdx-predict-measurements.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("tdx_predict_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


predictor = _load_script()


def test_quote_measurements_extracts_independent_golden_values(tmp_path):
    quote = bytearray(636)
    struct.pack_into("<HHI", quote, 0, 4, 2, 0x81)
    report = memoryview(quote)[48:632]
    report[136:184] = bytes.fromhex("11" * 48)
    for index, offset in enumerate((328, 376, 424, 472), start=2):
        report[offset : offset + 48] = bytes.fromhex(f"{index:02x}" * 48)
    path = tmp_path / "quote.bin"
    path.write_bytes(quote)

    expected = {
        "mrtd": "11" * 48,
        "RTMR0": "02" * 48,
        "RTMR1": "03" * 48,
        "RTMR2": "04" * 48,
        "RTMR3": "05" * 48,
    }
    assert predictor.quote_measurements(path) == expected

    service_path = tmp_path / "quote.json"
    service_path.write_text(json.dumps(base64.b64encode(quote).decode()))
    assert predictor.quote_measurements(service_path) == expected


def test_storage_qemu_shape_preserves_role_specific_device_order():
    contract = predictor.load_tdx_launch_contract()
    profile = contract.by_id("2vcpu-8g")

    shape = predictor.qemu_shape(contract, profile, "storage")

    assert shape["smp"] == "2,sockets=1,cores=2,threads=1"
    assert shape["memory"] == "8192M"
    assert shape["objects"] == [
        (
            "memory-backend-file,id=mem0,size=8192M,"
            "mem-path=/output/guest-memory,reserve=off,discard-data=on"
        )
    ]
    assert shape["serial"] == "null"
    assert shape["devices"] == [
        "virtio-blk-pci,drive=virtio-disk0",
        (
            "virtio-net-pci,netdev=n0,mac=52:54:00:12:34:56,"
            "mq=on,vectors=10,mrg_rxbuf=on,romfile="
        ),
        "virtio-blk-pci,drive=virtio-config",
        "virtio-blk-pci,drive=virtio-cache,serial=chutes-cache,num-queues=4",
        "virtio-blk-pci,drive=virtio-storage,serial=chutes-storage,num-queues=4",
    ]
    # No vhost-vsock-pci on the cpu_only shape, and the pinned machine grammar.
    assert not any(device.startswith("vhost-vsock-pci") for device in shape["devices"])
    # The emulated board's options and globals.
    assert shape["machine"] == (
        f"{contract.machine_type},kernel_irqchip=split,i8042=off,hpet=off,pit=off,"
        "sata=off,smbus=off,vmport=off,memory-backend=mem0,smm=off,pic=off"
    )
    assert shape["globals"] == ["ICH9-LPC.enable_tco=off", "apic-common.vapic=off"]


@pytest.mark.parametrize(
    ("role", "owner_vm"),
    [("cpu", False), ("storage", False), ("metadata", False), ("cpu", True)],
)
def test_every_cpu_tdx_qemu_shape_carries_the_board(role, owner_vm):
    """Every CPU TDX predictor shape (chute, storage, metadata, owner) carries the board's machine
    options and its globals, as the live argv does."""

    contract = predictor.load_tdx_launch_contract()
    shape = predictor.qemu_shape(
        contract, contract.by_id("2vcpu-8g"), role, owner_vm=owner_vm
    )
    parts = shape["machine"].split(",")
    assert parts[parts.index("i8042=off") + 1 : parts.index("i8042=off") + 6] == [
        "hpet=off",
        "pit=off",
        "sata=off",
        "smbus=off",
        "vmport=off",
    ]
    assert shape["globals"] == ["ICH9-LPC.enable_tco=off", "apic-common.vapic=off"]


def test_largest_profile_preserves_ram_shape_without_committing_host_memory():
    contract = predictor.load_tdx_launch_contract()

    shape = predictor.qemu_shape(contract, contract.by_id("8vcpu-64g"), "cpu")

    assert shape["memory"] == "65536M"
    assert shape["objects"] == [
        (
            "memory-backend-file,id=mem0,size=65536M,"
            "mem-path=/output/guest-memory,reserve=off,discard-data=on"
        )
    ]


@pytest.mark.parametrize("count", [0, 1, 16])
def test_owner_prediction_matches_live_fixed_scsi_controller_for_any_mount_count(count):
    from uuid import UUID

    from chutes.guest.qemu import add_volumes, build_base_cmd, build_network

    contract = predictor.load_tdx_launch_contract()
    profile = contract.by_id("2vcpu-8g")
    command = build_base_cmd(
        mem=profile.memory_arg,
        smp_topology=profile.smp_arg,
        process_name="owner-fixture",
        cpu_args=contract.cpu,
        firmware="/firmware.fd",
        img_path="/root.qcow2",
        foreground=True,
        pidfile="/qemu.pid",
        logfile="/qemu.log",
        readonly_root=True,
        machine_type=contract.machine_type,
        kernel="/vmlinuz",
        initrd="/initrd",
        append="root=/dev/mapper/verity-root ro",
    )
    build_network(
        command,
        network_type="tap",
        net_iface="fixture",
        ssh_port=10022,
        net_queues=4,
        mac="52:54:00:12:34:56",
    )
    add_volumes(
        command,
        config_volume="/config.qcow2",
        cache_volume=None,
        storage_volume="/scratch.raw",
        owner_vm=True,
        vm_data_volumes=[f"{UUID(int=i)}=/data/{i}.raw" for i in range(count)],
    )
    live_devices = [
        command[i + 1] for i, item in enumerate(command[:-1]) if item == "-device"
    ]
    # Persistent LUNs vary; every other device including scratch is byte-identical.
    measured_devices = [
        device
        for device in live_devices
        if not device.startswith("scsi-hd,drive=vm-data-")
    ]
    shape = predictor.qemu_shape(contract, profile, "cpu", owner_vm=True)
    assert shape["devices"] == measured_devices
    assert (
        len(
            [
                device
                for device in shape["devices"]
                if device.startswith("virtio-scsi-pci,")
            ]
        )
        == 1
    )
    assert not any("addr=0x7" in device for device in shape["devices"])
    ordinary = predictor.qemu_shape(contract, profile, "cpu")
    assert ordinary["devices"] == [
        "virtio-blk-pci,drive=virtio-disk0",
        "virtio-net-pci,netdev=n0,mac=52:54:00:12:34:56,mq=on,vectors=10,mrg_rxbuf=on,romfile=",
        "virtio-blk-pci,drive=virtio-config",
        "virtio-blk-pci,drive=virtio-storage,serial=chutes-storage,num-queues=4",
    ]
    assert shape["drives"] == ordinary["drives"]
    # Live/predicted machine parity: the live builder differs only in the tail; the board's
    # options and -global lines are on both.
    assert command[command.index("-machine") + 1] == (
        f"{contract.machine_type},kernel_irqchip=split,i8042=off,hpet=off,pit=off,"
        "sata=off,smbus=off,vmport=off,memory-backend=mem0,"
        "confidential-guest-support=tdx"
    )
    machine_index = command.index("-machine")
    assert command[machine_index + 2 : machine_index + 6] == [
        "-global",
        shape["globals"][0],
        "-global",
        shape["globals"][1],
    ]
    assert "-no-reboot" in command


@pytest.mark.parametrize("role", ["gpu", "storage", "metadata"])
def test_owner_prediction_rejects_other_role_shapes(role):
    contract = predictor.load_tdx_launch_contract()
    with pytest.raises(ValueError, match="owner shape"):
        predictor.qemu_shape(contract, contract.by_id("2vcpu-8g"), role, owner_vm=True)


@pytest.mark.parametrize("owner", [False, True])
def test_normal_builder_selects_owner_prediction_only_for_owner_images(owner):
    import yaml
    from jinja2.nativetypes import NativeEnvironment

    plays = yaml.safe_load(
        (REPO_ROOT / "ansible/guest/playbooks/cpu-tee-vm.yml").read_text()
    )
    task = next(
        task
        for play in plays
        for task in play.get("tasks", [])
        if task.get("name")
        == "Predict the complete Model-B TDX direct-boot matrix offline"
    )
    environment = NativeEnvironment()
    environment.filters["bool"] = bool
    arguments = task["vars"]["_tdx_prediction_args"]
    rendered = environment.from_string(task["ansible.builtin.command"]["argv"]).render(
        _tdx_prediction_args=arguments, chutes_byovm=owner
    )
    assert rendered == arguments + (["--owner-vm"] if owner else [])


def test_measurement_values_distinguish_boot_and_runtime_rtmr3():
    predicted = {
        "mrtd": "A" * 96,
        "rtmr0": "B" * 96,
        "rtmr1": "C" * 96,
        "rtmr2": "D" * 96,
    }

    values = predictor.measurement_values(predicted, "E" * 96)

    assert values["boot_rtmrs"]["RTMR3"] == "0" * 96
    assert values["runtime_rtmrs"]["RTMR3"] == "E" * 96
    assert values["boot_rtmrs"]["RTMR0"] == values["runtime_rtmrs"]["RTMR0"]


def _platform_fixture(tmp_path):
    """Complete platform-only predictor inputs for the committed contract."""

    contract = predictor.load_gpu_platform_profile_contract()
    active = [profile for profile in contract.profiles if profile.status == "active"]
    image = tmp_path / "gpu.qcow2"
    kernel = tmp_path / "gpu.vmlinuz"
    initrd = tmp_path / "gpu.initrd"
    roothash = tmp_path / "gpu.roothash"
    rtmr3_platform = tmp_path / "gpu.rtmr3.platform"
    tool = tmp_path / "tdx-measure"
    for path, payload in (
        (image, b"image"),
        (kernel, b"kernel"),
        (initrd, b"initrd"),
        (tool, b"tool"),
    ):
        path.write_bytes(payload)
    roothash.write_text("a" * 64)
    rtmr3_platform.write_text("B" * 96)
    cmdline = tmp_path / "gpu.tdx-cmdline.platform"
    cmdline.write_text("management_mode=platform\n")
    metadata_dir = tmp_path / "metadata"
    metadata_dir.mkdir()
    environments = []
    for profile in active:
        environment_dir = tmp_path / f"env-{profile.profile_id}"
        environment_dir.mkdir()
        qemu_binary = environment_dir / "qemu-system-x86_64"
        firmware = environment_dir / "OVMF.inteltdx.fd"
        qemu_binary.write_bytes(profile.profile_id.encode())
        firmware.write_bytes((REPO_ROOT / "firmware/OVMF.inteltdx.fd").read_bytes())
        environments.append(
            {
                "profile_id": profile.profile_id,
                "qemu_binary": str(qemu_binary),
                "firmware": str(firmware),
                "firmware_filename": "OVMF.inteltdx.fd",
                "qemu_package": "qemu-system-x86",
                "qemu_package_version": "1:10.1.0+ds-5ubuntu2.7",
                "qemu_distribution": "ubuntu:25.10",
                "machine_type": "pc-q35-10.1",
                "cpu": predictor.PLATFORM_QEMU_CPU,
                "predictor_cpu": predictor.PLATFORM_QEMU_PREDICTOR_CPU,
            }
        )
        for shape in profile.shapes:
            bdfs = [f"0000:{index:02x}:00.0" for index in range(1, shape.gpu_count + 1)]
            # A protected-pcie shape's switches take the synthetic BDFs after the GPUs, as
            # gpu-prediction-inputs.py renders them.
            switch_bdfs = [
                f"0000:{shape.gpu_count + index:02x}:00.0"
                for index in range(1, len(shape.guest_nvswitch_slot_map) + 1)
            ]
            metadata_path = (
                metadata_dir / f"{profile.profile_id}-{shape.shape_id}-platform.json"
            )
            metadata = {
                "boot_config": {
                    "cpus": shape.vcpus,
                    "memory": f"{shape.memory_mib}M",
                    "bios": str(firmware.resolve()),
                    "acpi_tables": str(metadata_path.with_suffix(".acpi-tables.bin")),
                    "smbios_tables": str(
                        metadata_path.with_suffix(".smbios-tables.bin")
                    ),
                    "firmware_profile": "edk2-stable202605",
                    "qemu": predictor.build_measurement_platform_gpu_qemu_shape(
                        profile=profile,
                        shape_id=shape.shape_id,
                        gpu_bdfs=bdfs,
                        gpu_numa_nodes=list(shape.gpu_numa_nodes),
                        expected_guest_pci_slots=list(shape.guest_pci_slot_map),
                        machine_type="pc-q35-10.1",
                        paths=predictor.GpuLaunchPaths(
                            image="/output/root.raw",
                            config="/output/config.raw",
                            scratch="/output/scratch.raw",
                            gpu_infra=None,
                            kernel=str(kernel.resolve()),
                            initrd=str(initrd.resolve()),
                            cmdline="management_mode=platform",
                            firmware=str(firmware.resolve()),
                        ),
                        identity=predictor.GpuLaunchIdentity(
                            process_name=(
                                f"gpu-measure-{profile.profile_id}-"
                                f"{shape.shape_id}-platform"
                            ),
                            pidfile="/output/qemu.pid",
                            logfile="/output/qemu.log",
                            guest_cid=109,
                            mac="52:54:00:12:34:56",
                            tap="measurement",
                        ),
                        nvswitch_bdfs=switch_bdfs,
                        expected_guest_nvswitch_slots=list(
                            shape.guest_nvswitch_slot_map
                        ),
                    ),
                },
                "direct": {
                    "kernel": str(kernel.resolve()),
                    "initrd": str(initrd.resolve()),
                    "cmdline": "management_mode=platform",
                },
            }
            metadata_path.write_text(json.dumps(metadata))
    environment_path = tmp_path / "environments.json"
    environment_path.write_text(
        json.dumps(
            {
                "schema": "chutes.gpu-prediction-environments",
                "version": 2,
                "profiles": environments,
            }
        )
    )
    output = tmp_path / "platform-prediction.json"
    argv = [
        "tdx-predict-measurements.py",
        "--role",
        "gpu",
        "--version",
        "1.11.0",
        "--image",
        str(image),
        "--kernel",
        str(kernel),
        "--initrd",
        str(initrd),
        "--verity-roothash",
        str(roothash),
        "--gpu-rtmr3-platform",
        str(rtmr3_platform),
        "--tdx-measure-binary",
        str(tool),
        "--gpu-metadata-dir",
        str(metadata_dir),
        "--gpu-launch-environments",
        str(environment_path),
        "--output",
        str(output),
    ]
    return contract, active, metadata_dir, output, argv


def _fake_platform_measure(monkeypatch):
    # One distinct MRTD per (profile, shape) row of the layout-pinned fixture contract.
    predicted_rows = iter(range(1, 256))

    def predicted(**_kwargs):
        row = next(predicted_rows)
        return {
            "mrtd": f"{row:02X}" * 48,
            "rtmr0": "A" * 96,
            "rtmr1": "B" * 96,
            "rtmr2": "C" * 96,
        }

    monkeypatch.setattr(predictor, "run_tdx_measure", predicted)


def test_gpu_platform_predictor_builds_active_profile_by_shape_matrix(
    tmp_path, monkeypatch
):
    contract, active, _metadata_dir, output, argv = _platform_fixture(tmp_path)
    _fake_platform_measure(monkeypatch)

    args = predictor.parse_args(argv)
    result = predictor.build_matrix(args)

    expected_rows = [
        (profile.profile_id, shape.shape_id)
        for profile in active
        for shape in profile.shapes
    ]
    assert result["schema_version"] == 4
    assert result["profile_contract_sha256"] is None
    assert result["platform_profile_contract_sha256"] == contract.digest_sha256
    assert set(result["artifacts"]["cmdline_sha256"]) == {"platform"}
    assert [
        (entry["profile_id"], entry["shape_id"]) for entry in result["measurements"]
    ] == expected_rows
    assert all(
        entry["management_mode"] == "platform" for entry in result["measurements"]
    )
    assert all(
        entry["name"]
        == f"gpu-baremetal-tdx-1.11.0-{entry['profile_id']}-{entry['shape_id']}-platform"
        for entry in result["measurements"]
    )
    # The inactive profile contributes zero entries.
    inactive_ids = {
        profile.profile_id
        for profile in contract.profiles
        if profile.status != "active"
    }
    assert inactive_ids
    assert not inactive_ids & {entry["profile_id"] for entry in result["measurements"]}
    assert result["hardware_evidence"] == []
    output.write_bytes(predictor.PROVENANCE.canonical_bytes(result))
    loaded = predictor.PROVENANCE.load_predicted_gpu_platform_measurements(
        output,
        version="1.11.0",
        require_hardware_evidence=False,
    )
    assert loaded == result


def test_gpu_platform_predictor_fails_on_missing_shape_metadata(tmp_path, monkeypatch):
    _contract, active, metadata_dir, _output, argv = _platform_fixture(tmp_path)
    _fake_platform_measure(monkeypatch)
    victim = active[-1]
    shape = victim.shapes[-1]
    (metadata_dir / f"{victim.profile_id}-{shape.shape_id}-platform.json").unlink()

    args = predictor.parse_args(argv)
    with pytest.raises(ValueError, match="missing per-shape metadata"):
        predictor.build_matrix(args)


def test_gpu_platform_predictor_refuses_a_dump_cpu_other_than_the_predictor_cpu_as_intel(
    tmp_path, monkeypatch
):
    # Metadata and validator both from a builder whose dump CPU dropped the vendor: the shapes
    # agree, the published predictor_cpu link does not.
    from chutes.guest import gpu_launch

    monkeypatch.setattr(
        gpu_launch,
        "PLATFORM_QEMU_PREDICTOR_DUMP_CPU",
        gpu_launch.PLATFORM_QEMU_PREDICTOR_CPU,
    )
    _contract, _active, _metadata_dir, _output, argv = _platform_fixture(tmp_path)
    _fake_platform_measure(monkeypatch)

    with pytest.raises(ValueError, match="predictor CPU as GenuineIntel"):
        predictor.build_matrix(predictor.parse_args(argv))


def test_gpu_platform_predictor_rejects_miner_metadata_and_miner_cmdline(
    tmp_path, monkeypatch
):
    _contract, active, metadata_dir, _output, argv = _platform_fixture(tmp_path)
    _fake_platform_measure(monkeypatch)
    stray = metadata_dir / f"{active[0].profile_id}-miner.json"
    stray.write_text("{}")

    args = predictor.parse_args(argv)
    with pytest.raises(ValueError, match="only per-shape platform metadata"):
        predictor.build_matrix(args)

    stray.unlink()
    (tmp_path / "gpu.tdx-cmdline.miner").write_text("management_mode=miner\n")
    with pytest.raises(ValueError, match="refuses a miner cmdline"):
        predictor.build_matrix(args)


def _cpu_predictor_args(tmp_path, role="cpu"):
    image = tmp_path / f"{role}.qcow2"
    firmware = tmp_path / "OVMF.inteltdx.fd"
    kernel = tmp_path / f"{role}.vmlinuz"
    initrd = tmp_path / f"{role}.initrd"
    cmdline = tmp_path / f"{role}.tdx-cmdline"
    rtmr3 = tmp_path / f"{role}.rtmr3"
    tool = tmp_path / "tdx-measure"
    for path, payload in (
        (image, b"image"),
        (firmware, (REPO_ROOT / "firmware/OVMF.inteltdx.fd").read_bytes()),
        (kernel, b"kernel"),
        (initrd, b"initrd"),
        (tool, b"tool"),
    ):
        path.write_bytes(payload)
    cmdline.write_text("console=ttyS0 ro\n")
    rtmr3.write_text("D" * 96)
    roothash = tmp_path / f"{role}.roothash"
    roothash.write_text("e" * 64)
    return predictor.parse_args(
        [
            "tdx-predict-measurements.py",
            "--role",
            role,
            "--version",
            "1.8.0",
            "--profile",
            "2vcpu-16g",
            "--image",
            str(image),
            "--firmware",
            str(firmware),
            "--kernel",
            str(kernel),
            "--initrd",
            str(initrd),
            "--cmdline",
            str(cmdline),
            "--rtmr3",
            str(rtmr3),
            "--verity-roothash",
            str(roothash),
            "--tdx-measure-binary",
            str(tool),
            "--work-dir",
            str(tmp_path / "work"),
            "--output",
            str(tmp_path / "out.json"),
        ]
    )


def _predicted(**_kwargs):
    return {"mrtd": "1" * 96, "rtmr0": "A" * 96, "rtmr1": "B" * 96, "rtmr2": "C" * 96}


def test_cpu_predictor_dumps_acpi_with_the_contracts_release_and_exact_qemu_version(
    tmp_path, monkeypatch
):
    calls = []

    def recording(**kwargs):
        calls.append(kwargs)
        return _predicted()

    monkeypatch.setattr(predictor, "run_tdx_measure", recording)
    args = _cpu_predictor_args(tmp_path)

    result = predictor.build_matrix(args)

    # The CPU/storage contract is the 26.04 / QEMU 10.2 identity:
    # the ACPI dump container must run exactly that build, not tdx-measure's
    # per-release default or a hard-coded distribution.
    assert [call["distribution"] for call in calls] == ["ubuntu:26.04"]
    assert [call["package_version"] for call in calls] == ["1:10.2.1+ds-1ubuntu3.2"]
    assert result["launch_contract"]["machine_type"] == "pc-q35-10.2"
    assert result["launch_contract"]["qemu_package_version"] == (
        "1:10.2.1+ds-1ubuntu3.2"
    )
    assert result["measurements"][0]["name"] == "cpu-baremetal-tdx-1.8.0-2vcpu-16g"


def test_cpu_predictor_follows_a_repinned_contract_release(tmp_path, monkeypatch):
    from chutes.guest.tdx_profiles import load_tdx_launch_contract_for_release

    calls = []

    def recording(**kwargs):
        calls.append(kwargs)
        return _predicted()

    monkeypatch.setattr(predictor, "run_tdx_measure", recording)
    monkeypatch.setattr(
        predictor,
        "load_tdx_launch_contract",
        lambda: load_tdx_launch_contract_for_release("26.04"),
    )
    args = _cpu_predictor_args(tmp_path, role="storage")

    result = predictor.build_matrix(args)

    assert [call["distribution"] for call in calls] == ["ubuntu:26.04"]
    assert [call["package_version"] for call in calls] == ["1:10.2.1+ds-1ubuntu3.2"]
    assert result["launch_contract"]["machine_type"] == "pc-q35-10.2"


def test_run_tdx_measure_passes_distribution_and_package_version_to_the_tool(
    tmp_path, monkeypatch
):
    recorded = {}

    def fake_run(command, **kwargs):
        recorded["command"] = command
        return SimpleNamespace(
            returncode=0,
            stdout=json.dumps(
                {
                    "mrtd": "1" * 96,
                    "rtmr0": "A" * 96,
                    "rtmr1": "B" * 96,
                    "rtmr2": "C" * 96,
                }
            ),
            stderr="",
        )

    monkeypatch.setattr(predictor.subprocess, "run", fake_run)
    metadata = tmp_path / "metadata.json"
    metadata.write_text("{}")

    predictor.run_tdx_measure(
        binary=tmp_path / "tdx-measure",
        metadata=metadata,
        patch_kernel=False,
        distribution="ubuntu:26.04",
        package_version="1:10.2.1+ds-1ubuntu3.2",
    )

    command = recorded["command"]
    index = command.index("--create-acpi-tables")
    assert command[index + 1 : index + 3] == ["ubuntu:26.04", "1:10.2.1+ds-1ubuntu3.2"]
    assert command[-1] == str(metadata)


# The ACPI dump Dockerfile of guest-tools/tdx-measure (chutesai/chutes-tdx-measure at the pinned
# commit) decides the predicted tables: the file is pinned byte for byte, and its instruction text
# (comment lines dropped, as docker build drops them) separately.
TDX_ACPI_DUMP_DOCKERFILE_SHA256 = (
    "41f5372b45db43984bc9d7259c89ff6b0f19500a6f03ed03dd8bfbe5639bc6a7"
)
TDX_ACPI_DUMP_INSTRUCTIONS_SHA256 = (
    "59aae008f1c2da24c9d9ae0a5b1b6ee0923c4ca12ab9fc49c687bf6b39cbe62b"
)


def test_the_tdx_acpi_dump_dockerfile_is_pinned():
    import hashlib

    data = (
        REPO_ROOT / "guest-tools/tdx-measure/Dockerfile.qemu-acpi-dump"
    ).read_bytes()
    assert hashlib.sha256(data).hexdigest() == TDX_ACPI_DUMP_DOCKERFILE_SHA256


def test_the_tdx_acpi_dump_instructions_are_pinned():
    import hashlib

    text = (REPO_ROOT / "guest-tools/tdx-measure/Dockerfile.qemu-acpi-dump").read_text(
        encoding="utf-8"
    )
    instructions = "".join(
        line + "\n"
        for line in text.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    )
    assert (
        hashlib.sha256(instructions.encode("utf-8")).hexdigest()
        == TDX_ACPI_DUMP_INSTRUCTIONS_SHA256
    )


# --- The parallel profile matrix (function tests with a stub tdx-measure binary) ---

STUB_TDX_MEASURE = r'''#!{python}
"""A stub tdx-measure: logs its start and end, sleeps its profile's delay, fails its profile on request
and prints the four SHA-384 values derived from its profile id, as the real tool's --json does."""
import hashlib, json, os, sys, time
metadata = sys.argv[-1]
profile = os.path.basename(os.path.dirname(metadata)).split("-", 1)[1]
log = os.environ["TDX_STUB_LOG"]
def event(kind):
    with open(log, "a") as handle:
        handle.write(f"{{kind}} {{profile}} {{time.monotonic():.6f}}\n")
assert sys.argv[1:5] == ["--direct-boot", "true", "--json", "--create-acpi-tables"], sys.argv
json.load(open(metadata))
event("start")
time.sleep(json.loads(os.environ.get("TDX_STUB_DELAYS", "{{}}")).get(profile, 0.0))
event("end")
if profile == os.environ.get("TDX_STUB_FAIL"):
    print(f"stub: profile {{profile}} failed", file=sys.stderr)
    sys.exit(3)
keys = ("mrtd", "rtmr0", "rtmr1", "rtmr2")
print(json.dumps({{k: hashlib.sha384(f"{{k}}:{{profile}}".encode()).hexdigest() for k in keys}}))
'''


def _stub_matrix_args(tmp_path, monkeypatch, *, delays=None, fail=None):
    args = _cpu_predictor_args(tmp_path)
    args.profile = None  # the whole contract matrix
    stub = tmp_path / "stub-tdx-measure"
    stub.write_text(STUB_TDX_MEASURE.format(python=sys.executable))
    stub.chmod(0o755)
    args.tdx_measure_binary = stub
    log = tmp_path / "stub.log"
    monkeypatch.setenv("TDX_STUB_LOG", str(log))
    monkeypatch.setenv("TDX_STUB_DELAYS", json.dumps(delays or {}))
    if fail:
        monkeypatch.setenv("TDX_STUB_FAIL", fail)
    else:
        monkeypatch.delenv("TDX_STUB_FAIL", raising=False)
    return args, log


def _stub_events(log):
    events = {}
    for line in log.read_text().splitlines():
        kind, profile, at = line.split()
        events.setdefault(profile, {})[kind] = float(at)
    return events


def _max_concurrency(events):
    edges = sorted(
        [(e["start"], 1) for e in events.values()]
        + [(e["end"], -1) for e in events.values() if "end" in e]
    )
    running = peak = 0
    for _, step in edges:
        running += step
        peak = max(peak, running)
    return peak


def _contract_ids():
    from chutes.guest.tdx_profiles import load_tdx_launch_contract

    return [profile.profile_id for profile in load_tdx_launch_contract().profiles]


def test_cpu_matrix_runs_the_first_profile_alone_then_a_bounded_pool_in_contract_order(
    tmp_path, monkeypatch
):
    ids = _contract_ids()
    assert len(ids) == 16
    # The later a profile is in the contract, the sooner it finishes: completion order is the
    # reverse of the contract's, so the result order cannot come from completion.
    delays = {pid: 0.04 * (len(ids) - index) for index, pid in enumerate(ids)}
    delays[ids[0]] = 0.3
    args, log = _stub_matrix_args(tmp_path, monkeypatch, delays=delays)

    result = predictor.build_matrix(args)

    assert [m["profile_id"] for m in result["measurements"]] == ids
    for measurement in result["measurements"]:
        pid = measurement["profile_id"]
        expected = hashlib.sha384(f"mrtd:{pid}".encode()).hexdigest().upper()
        assert measurement["values"]["mrtd"] == expected, pid
        assert measurement["values"]["runtime_rtmrs"]["RTMR0"] == (
            hashlib.sha384(f"rtmr0:{pid}".encode()).hexdigest().upper()
        )
        assert measurement["name"] == f"cpu-baremetal-tdx-1.8.0-{pid}"
    events = _stub_events(log)
    assert sorted(events) == sorted(ids)
    # The first profile ran alone: every other profile started after it ended.
    assert all(events[pid]["start"] >= events[ids[0]]["end"] for pid in ids[1:])
    # The rest ran concurrently, at most MATRIX_WORKERS at once.
    peak = _max_concurrency({pid: events[pid] for pid in ids[1:]})
    assert 2 <= peak <= predictor.MATRIX_WORKERS == 8, peak
    finished = sorted(ids[1:], key=lambda pid: events[pid]["end"])
    assert finished != ids[1:]  # they did not finish in contract order


@pytest.mark.parametrize(
    "answer, workers",
    [
        ('[["driver-type","io.containerd.snapshotter.v1"]]', 1),
        ('[["Backing Filesystem","extfs"]]', predictor.MATRIX_WORKERS),
        (FileNotFoundError("docker"), predictor.MATRIX_WORKERS),
    ],
)
def test_the_containerd_image_store_measures_one_profile_at_a_time(
    monkeypatch, answer, workers
):
    def docker(argv, **_options):
        assert argv[:2] == ["docker", "info"]
        if isinstance(answer, Exception):
            raise answer
        return SimpleNamespace(stdout=answer)

    monkeypatch.setattr(predictor.subprocess, "run", docker)
    assert predictor.dump_workers() == workers


@pytest.mark.parametrize("failing", ["1vcpu-8g", "2vcpu-8g", "8vcpu-64g"])
def test_cpu_matrix_fails_when_any_one_profile_fails(tmp_path, monkeypatch, failing):
    ids = _contract_ids()
    delays = {pid: 0.15 for pid in ids}
    args, log = _stub_matrix_args(tmp_path, monkeypatch, delays=delays, fail=failing)
    output = args.output

    with pytest.raises(RuntimeError, match=f"tdx-measure failed for .*cpu-{failing}"):
        predictor.build_matrix(args)
    events = _stub_events(log)
    if failing == ids[0]:
        # The first profile runs alone: its failure stops the matrix before any other starts.
        assert sorted(events) == [failing]
    else:
        assert failing in events and _max_concurrency(events) >= 2
    assert not output.exists()


def test_cpu_matrix_main_writes_no_document_when_a_profile_fails(tmp_path, monkeypatch):
    args, _ = _stub_matrix_args(tmp_path, monkeypatch, fail="4vcpu-32g")
    monkeypatch.setattr(predictor, "parse_args", lambda argv: args)

    with pytest.raises(RuntimeError, match="cpu-4vcpu-32g"):
        predictor.main(["tdx-predict-measurements.py"])
    assert not args.output.exists()
    assert not list(args.output.parent.glob(f".{args.output.name}.*.tmp"))


def test_run_profile_matrix_keeps_order_bounds_the_pool_and_raises_the_first_failure():
    import threading
    import time

    lock = threading.Lock()
    state = {"running": 0, "peak": 0, "started": []}

    def predict(item):
        with lock:
            state["running"] += 1
            state["peak"] = max(state["peak"], state["running"])
            state["started"].append(item)
        time.sleep(0.02 * (10 - item))
        with lock:
            state["running"] -= 1
        if item in (6, 4):
            raise ValueError(f"profile {item}")
        return {"item": item}

    with pytest.raises(ValueError, match="profile 4"):
        predictor.run_profile_matrix(list(range(10)), predict, workers=3)
    assert state["peak"] <= 3
    assert state["started"][0] == 0

    state.update(running=0, peak=0, started=[])
    ok = predictor.run_profile_matrix(
        list(range(7)), lambda item: {"item": item}, workers=3
    )
    assert ok == [{"item": item} for item in range(7)]
    assert predictor.run_profile_matrix([], predict) == []


# --- The parallel GPU platform matrix (function tests with a stub tdx-measure binary) ---

STUB_GPU_TDX_MEASURE = r'''#!{python}
"""A stub tdx-measure for the GPU platform matrix: logs its start and end, sleeps its shape's delay, fails its
shape on request, writes the metadata's ACPI and SMBIOS table files as the real tool does, and prints a log
line and then the four SHA-384 values derived from its shape, as the real tool's --json does."""
import hashlib, json, os, sys, time
metadata = sys.argv[-1]
row = os.path.basename(metadata).removesuffix("-platform.json")
log = os.environ["TDX_STUB_LOG"]
def event(kind):
    with open(log, "a") as handle:
        handle.write(f"{{kind}} {{row}} {{time.monotonic():.6f}}\n")
assert sys.argv[1:5] == ["--direct-boot", "true", "--json", "--create-acpi-tables"], sys.argv
document = json.load(open(metadata))
event("start")
time.sleep(json.loads(os.environ.get("TDX_STUB_DELAYS", "{{}}")).get(row, 0.0))
event("end")
if row == os.environ.get("TDX_STUB_FAIL"):
    print(f"stub: shape {{row}} failed", file=sys.stderr)
    sys.exit(3)
for key in ("acpi_tables", "smbios_tables"):
    with open(document["boot_config"][key], "wb") as handle:
        handle.write(hashlib.sha256(f"{{key}}:{{row}}".encode()).digest())
print(f"stub tdx-measure: {{row}} measured")
keys = ("mrtd", "rtmr0", "rtmr1", "rtmr2")
print(json.dumps({{k: hashlib.sha384(f"{{k}}:{{row}}".encode()).hexdigest() for k in keys}}))
'''


def _vsock_mode(tmp_path, monkeypatch, mode):
    """The host's vsock mode for new network namespaces as gpu_dump_workers reads it (None: absent)."""
    path = tmp_path / "child_ns_mode"
    if mode is not None:
        path.write_text(f"{mode}\n")
    monkeypatch.setattr(predictor, "VSOCK_CHILD_NS_MODE", path)


# The shipped contract has three shapes, too few to show a bounded pool, so the pool tests run
# on a test-only multi-GPU contract (24 layouts, not a release input); the two-shape ordering runs on
# the byte-frozen RTX PRO 6000 1-GPU contract (its two 1-GPU shapes, not a release input).
MULTI_GPU_CONTRACT = (
    REPO_ROOT / "tests/fixtures/gpu_platform_profile_contract_retired_multi_gpu_v1.json"
)
MULTI_GPU_CONTRACT_SHA256 = (
    "f8c7903c722b20c087fa8ab7704c05c99cb9a611519c5f82add59734ce9b296f"
)
SHIPPED_CONTRACT_SHA256 = (
    "8b5763136a39dd5efce1a3b09a06597b27f54cac820fb313133aea929e1f6ff5"
)
SHIPPED_PLATFORM_ROWS = [
    "h200-8gpu-h200-8gpu-8gpu-n00001111",
    "h200-8gpu-spt-h200-8gpu-spt-1gpu-n0",
    "h200-8gpu-spt-h200-8gpu-spt-1gpu-n1",
]
RTXPRO_1GPU_CONTRACT = (
    REPO_ROOT / "tests/fixtures/gpu_platform_profile_contract_rtxpro_1gpu_v1.json"
)
RTXPRO_1GPU_CONTRACT_SHA256 = (
    "fe0ec67a01657959044a11597883da8ebfcda63d81cdc074050bd37b33ed3e96"
)
RTXPRO_1GPU_PLATFORM_ROWS = [
    "rtxpro6000se-8gpu-008-rtxpro6000se-8gpu-008-1gpu-n0",
    "rtxpro6000se-8gpu-008-rtxpro6000se-8gpu-008-1gpu-n1",
]


def _platform_contract(monkeypatch, contract):
    """The contract the predictor (and _platform_fixture) loads: "shipped", "rtxpro_1gpu" or
    "multi_gpu".

    Returns the loaded contract after checking its bytes against their pin.
    """
    if contract == "shipped":
        loaded = predictor.load_gpu_platform_profile_contract()
        assert loaded.digest_sha256 == SHIPPED_CONTRACT_SHA256
        return loaded
    path, digest = {
        "rtxpro_1gpu": (RTXPRO_1GPU_CONTRACT, RTXPRO_1GPU_CONTRACT_SHA256),
        "multi_gpu": (MULTI_GPU_CONTRACT, MULTI_GPU_CONTRACT_SHA256),
    }[contract]
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == digest
    loaded = predictor.load_gpu_platform_profile_contract(path)
    assert loaded.digest_sha256 == digest
    monkeypatch.setattr(predictor, "load_gpu_platform_profile_contract", lambda: loaded)
    return loaded


def _gpu_stub_matrix(
    tmp_path,
    monkeypatch,
    *,
    delays=None,
    fail=None,
    vsock="local",
    contract="multi_gpu",
):
    """A contract's platform fixture with the stub as its tdx-measure binary.

    ``contract`` is "multi_gpu" (the test-only contract's 24 layouts, the pool tests' subject),
    "rtxpro_1gpu" (the frozen RTX PRO 6000 contract's two 1-GPU shapes) or "shipped" (the committed
    contract's shapes). ``vsock`` is the host's vsock mode for
    new namespaces: "local" lets the shapes' dumps, which all carry the launch's vhost-vsock device,
    run at once.
    """
    loaded = _platform_contract(monkeypatch, contract)
    fixture_contract, active, metadata_dir, output, argv = _platform_fixture(tmp_path)
    assert fixture_contract.digest_sha256 == loaded.digest_sha256
    _vsock_mode(tmp_path, monkeypatch, vsock)
    tool = Path(argv[argv.index("--tdx-measure-binary") + 1])
    tool.write_text(STUB_GPU_TDX_MEASURE.format(python=sys.executable))
    tool.chmod(0o755)
    log = tmp_path / "stub.log"
    monkeypatch.setenv("TDX_STUB_LOG", str(log))
    monkeypatch.setenv("TDX_STUB_DELAYS", json.dumps(delays or {}))
    if fail:
        monkeypatch.setenv("TDX_STUB_FAIL", fail)
    else:
        monkeypatch.delenv("TDX_STUB_FAIL", raising=False)
    rows = [
        f"{profile.profile_id}-{shape.shape_id}"
        for profile in active
        for shape in profile.shapes
    ]
    return SimpleNamespace(
        active=active,
        metadata_dir=metadata_dir,
        output=output,
        argv=argv,
        log=log,
        rows=rows,
    )


def _metadata_digests(metadata_dir):
    return {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(metadata_dir.iterdir())
    }


def _serial_dump_matrix(items, predict, dump_environment, workers=None):
    """The serial path: every shape's tdx-measure run in contract order, one at a time."""
    return [predict(item) for item in items]


def test_gpu_platform_matrix_runs_the_first_shape_alone_then_a_bounded_pool_in_contract_order(
    tmp_path, monkeypatch
):
    stub = _gpu_stub_matrix(tmp_path, monkeypatch)
    rows = stub.rows
    assert len(rows) == 24
    # The later a shape is in the contract, the sooner it finishes: completion order is the reverse of
    # the contract's, so the result order cannot come from completion.
    delays = {row: 0.03 * (len(rows) - index) for index, row in enumerate(rows)}
    delays[rows[0]] = 0.3
    monkeypatch.setenv("TDX_STUB_DELAYS", json.dumps(delays))

    result = predictor.build_matrix(predictor.parse_args(stub.argv))

    assert [(m["profile_id"], m["shape_id"]) for m in result["measurements"]] == [
        (p.profile_id, s.shape_id) for p in stub.active for s in p.shapes
    ]
    for measurement, row in zip(result["measurements"], rows, strict=True):
        values = measurement["values"]
        assert (
            values["mrtd"] == hashlib.sha384(f"mrtd:{row}".encode()).hexdigest().upper()
        )
        for rtmr in ("rtmr0", "rtmr1", "rtmr2"):
            assert values["runtime_rtmrs"][rtmr.upper()] == (
                hashlib.sha384(f"{rtmr}:{row}".encode()).hexdigest().upper()
            )
            assert (
                values["boot_rtmrs"][rtmr.upper()]
                == values["runtime_rtmrs"][rtmr.upper()]
            )
        assert values["runtime_rtmrs"]["RTMR3"] == "B" * 96
        assert values["boot_rtmrs"]["RTMR3"] == "0" * 96
        assert measurement["name"] == f"gpu-baremetal-tdx-1.11.0-{row}-platform"
    events = _stub_events(stub.log)
    assert sorted(events) == sorted(rows)
    # The first shape ran alone: every other shape started after it ended.
    assert all(events[row]["start"] >= events[rows[0]]["end"] for row in rows[1:])
    # The rest ran concurrently, at most MATRIX_WORKERS at once.
    peak = _max_concurrency({row: events[row] for row in rows[1:]})
    assert 2 <= peak <= predictor.MATRIX_WORKERS == 8, peak
    finished = sorted(rows[1:], key=lambda row: events[row]["end"])
    assert finished != rows[1:]  # they did not finish in contract order


def test_gpu_platform_matrix_serial_and_parallel_documents_are_byte_equal(
    tmp_path, monkeypatch
):
    stub = _gpu_stub_matrix(tmp_path, monkeypatch)
    delays = {
        row: 0.02 * (len(stub.rows) - index) for index, row in enumerate(stub.rows)
    }
    monkeypatch.setenv("TDX_STUB_DELAYS", json.dumps(delays))
    generated = (".acpi-tables.bin", ".smbios-tables.bin")
    inputs = _metadata_digests(stub.metadata_dir)
    assert not [name for name in inputs if name.endswith(generated)]

    runs = {}
    for label in ("parallel", "serial"):
        for path in stub.metadata_dir.iterdir():
            if path.name.endswith(generated):
                path.unlink()
        stub.output.unlink(missing_ok=True)
        stub.log.unlink(missing_ok=True)
        with monkeypatch.context() as patch:
            if label == "serial":
                patch.setattr(predictor, "run_dump_matrix", _serial_dump_matrix)
            assert predictor.main(stub.argv) == 0
        runs[label] = (
            stub.output.read_bytes(),
            _metadata_digests(stub.metadata_dir),
            _max_concurrency(_stub_events(stub.log)),
        )

    parallel, serial = runs["parallel"], runs["serial"]
    assert (
        parallel[2] >= 2 and serial[2] == 1
    )  # the two paths really differ in concurrency
    assert parallel[0] == serial[0]  # the prediction document, byte for byte
    assert parallel[1] == serial[1]  # every per-shape metadata, ACPI and SMBIOS file
    assert {name for name in parallel[1] if name.endswith(generated)} == {
        f"{row}-platform{suffix}" for row in stub.rows for suffix in generated
    }
    # The inputs are unchanged and each shape's tables are its own (no run wrote another's file).
    for name, digest in inputs.items():
        assert parallel[1][name] == digest
    for row in stub.rows:
        for key, suffix in (
            ("acpi_tables", generated[0]),
            ("smbios_tables", generated[1]),
        ):
            assert (
                parallel[1][f"{row}-platform{suffix}"]
                == hashlib.sha256(
                    hashlib.sha256(f"{key}:{row}".encode()).digest()
                ).hexdigest()
            )


@pytest.mark.parametrize("position", [0, 1, 4, -1])
def test_gpu_platform_matrix_fails_when_any_one_shape_fails(
    tmp_path, monkeypatch, position
):
    stub = _gpu_stub_matrix(tmp_path, monkeypatch)
    failing = stub.rows[position]
    delays = {row: 0.15 for row in stub.rows}
    monkeypatch.setenv("TDX_STUB_DELAYS", json.dumps(delays))
    monkeypatch.setenv("TDX_STUB_FAIL", failing)

    with pytest.raises(
        RuntimeError, match=f"tdx-measure failed for .*{failing}-platform.json"
    ):
        predictor.main(stub.argv)
    assert not stub.output.exists()
    assert not list(stub.output.parent.glob(f".{stub.output.name}.*.tmp"))
    events = _stub_events(stub.log)
    if position == 0:
        # The first shape runs alone: its failure stops the matrix before any other starts.
        assert sorted(events) == [failing]
    else:
        assert failing in events and _max_concurrency(events) >= 2
    if position in (1, 4):
        # The pool cancels the shapes it has not started: fewer than all 24 ran.
        assert len(events) < len(stub.rows)


@pytest.mark.parametrize("contract", ["shipped", "multi_gpu"])
def test_gpu_platform_matrix_validates_every_shape_before_any_tool_runs(
    tmp_path, monkeypatch, contract
):
    stub = _gpu_stub_matrix(tmp_path, monkeypatch, contract=contract)
    last = stub.metadata_dir / f"{stub.rows[-1]}-platform.json"
    metadata = json.loads(last.read_text())
    metadata["boot_config"]["cpus"] += 1
    last.write_text(json.dumps(metadata))

    with pytest.raises(ValueError, match="contradicts platform shape"):
        predictor.build_matrix(predictor.parse_args(stub.argv))
    assert not stub.log.exists()  # no shape was measured


@pytest.mark.parametrize("contract", ["shipped", "multi_gpu"])
def test_gpu_platform_matrix_dumps_each_shape_with_its_profiles_environment(
    tmp_path, monkeypatch, contract
):
    stub = _gpu_stub_matrix(tmp_path, monkeypatch, contract=contract)
    calls = []

    def recording(**kwargs):
        calls.append(
            (kwargs["metadata"].name, kwargs["distribution"], kwargs["package_version"])
        )
        return _predicted()

    monkeypatch.setattr(predictor, "run_tdx_measure", recording)
    predictor.build_matrix(predictor.parse_args(stub.argv))

    assert sorted(calls) == sorted(
        (f"{row}-platform.json", "ubuntu:25.10", "1:10.1.0+ds-5ubuntu2.7")
        for row in stub.rows
    )


def test_run_dump_matrix_runs_one_dump_environment_at_a_time_in_item_order():
    import threading
    import time

    lock = threading.Lock()
    spans = {}
    items = [("a", 0), ("b", 0), ("a", 1), ("a", 2), ("b", 1), ("a", 3), ("b", 2)]

    def predict(item):
        start = time.monotonic()
        time.sleep(0.05 if item[1] == 0 else 0.02)
        with lock:
            spans[item] = (start, time.monotonic())
        return {"item": item}

    result = predictor.run_dump_matrix(
        items, predict, dump_environment=lambda item: (item[0], "v")
    )

    assert result == [{"item": item} for item in items]
    group_a = [item for item in items if item[0] == "a"]
    group_b = [item for item in items if item[0] == "b"]
    # The group of the first item runs first and wholly before the other group starts.
    assert max(spans[item][1] for item in group_a) <= min(
        spans[item][0] for item in group_b
    )
    # Within each group the first item runs alone, the rest after it.
    for group in (group_a, group_b):
        assert all(spans[item][0] >= spans[group[0]][1] for item in group[1:])


def test_run_dump_matrix_stops_before_a_later_group_when_a_shape_fails():
    started = []

    def predict(item):
        started.append(item)
        if item == ("a", 2):
            raise RuntimeError("shape a2 failed")
        return {"item": item}

    items = [("a", 0), ("b", 0), ("a", 1), ("a", 2), ("b", 1)]
    with pytest.raises(RuntimeError, match="shape a2 failed"):
        predictor.run_dump_matrix(
            items, predict, dump_environment=lambda item: (item[0], "v")
        )
    assert not [item for item in started if item[0] == "b"]
    assert (
        predictor.run_dump_matrix([], predict, dump_environment=lambda item: item) == []
    )


@pytest.mark.parametrize(
    "contract, shapes",
    [("shipped", len(SHIPPED_PLATFORM_ROWS)), ("rtxpro_1gpu", 2), ("multi_gpu", 24)],
)
def test_every_gpu_platform_shape_dump_carries_the_launchs_vhost_vsock_device(
    tmp_path, monkeypatch, contract, shapes
):
    """Why the pool gates its concurrency: each shape's dump realizes the same host-wide guest CID."""
    _platform_contract(monkeypatch, contract)
    _contract, active, metadata_dir, _output, _argv = _platform_fixture(tmp_path)
    devices = [
        json.loads(path.read_text())["boot_config"]["qemu"]["devices"]
        for path in sorted(metadata_dir.glob("*-platform.json"))
    ]
    assert len(devices) == sum(len(profile.shapes) for profile in active) == shapes
    for shape_devices in devices:
        assert [d for d in shape_devices if d.startswith("vhost-vsock-pci,")] == [
            "vhost-vsock-pci,guest-cid=109,bus=pcie.0,addr=0x6"
        ]


@pytest.mark.parametrize("mode", ["global", None, "garbage"])
def test_gpu_platform_matrix_runs_one_dump_at_a_time_when_new_namespaces_share_vsock_cids(
    tmp_path, monkeypatch, mode, capfd
):
    stub = _gpu_stub_matrix(tmp_path, monkeypatch, vsock=mode)
    delays = {row: 0.01 for row in stub.rows}
    monkeypatch.setenv("TDX_STUB_DELAYS", json.dumps(delays))

    assert predictor.main(stub.argv) == 0
    serial = stub.output.read_bytes()
    events = _stub_events(stub.log)
    assert sorted(events) == sorted(stub.rows)
    assert _max_concurrency(events) == 1
    started = sorted(stub.rows, key=lambda row: events[row]["start"])
    assert started == stub.rows  # one at a time, in the contract's order
    assert "24 shapes, at most 1 tdx-measure dump(s) at once" in capfd.readouterr().err

    # The same document as with local vsock namespaces, where the dumps run at once.
    stub.output.unlink()
    stub.log.unlink()
    for path in stub.metadata_dir.iterdir():
        if path.name.endswith((".acpi-tables.bin", ".smbios-tables.bin")):
            path.unlink()
    _vsock_mode(tmp_path, monkeypatch, "local")
    assert predictor.main(stub.argv) == 0
    assert stub.output.read_bytes() == serial
    assert _max_concurrency(_stub_events(stub.log)) >= 2
    assert "24 shapes, at most 8 tdx-measure dump(s) at once" in capfd.readouterr().err


def test_gpu_platform_matrix_measures_the_shipped_contracts_shapes(
    tmp_path, monkeypatch
):
    """The shipped contract's matrix is its active profiles' shapes, bound to its digest."""

    stub = _gpu_stub_matrix(tmp_path, monkeypatch, contract="shipped")
    assert stub.rows == SHIPPED_PLATFORM_ROWS
    assert predictor.main(stub.argv) == 0
    document = json.loads(stub.output.read_bytes())
    assert document["platform_profile_contract_sha256"] == SHIPPED_CONTRACT_SHA256
    assert [
        f"{m['profile_id']}-{m['shape_id']}" for m in document["measurements"]
    ] == SHIPPED_PLATFORM_ROWS


def test_gpu_platform_matrix_measures_the_rtxpro_1gpu_contracts_two_shapes(
    tmp_path, monkeypatch, capfd
):
    """The RTX PRO 6000 1-GPU contract's matrix is the 8-GPU host's two 1-GPU shapes, in contract
    order.

    The first shape runs alone, as in every matrix, and the second after it; the document binds that
    contract and is byte-identical to the serial path's.
    """
    stub = _gpu_stub_matrix(tmp_path, monkeypatch, contract="rtxpro_1gpu")
    assert stub.rows == RTXPRO_1GPU_PLATFORM_ROWS
    # The second shape would finish first if both ran at once.
    delays = {stub.rows[0]: 0.1, stub.rows[1]: 0.01}
    monkeypatch.setenv("TDX_STUB_DELAYS", json.dumps(delays))

    runs = {}
    for label in ("parallel", "serial"):
        for path in stub.metadata_dir.iterdir():
            if path.name.endswith((".acpi-tables.bin", ".smbios-tables.bin")):
                path.unlink()
        stub.output.unlink(missing_ok=True)
        stub.log.unlink(missing_ok=True)
        with monkeypatch.context() as patch:
            if label == "serial":
                patch.setattr(predictor, "run_dump_matrix", _serial_dump_matrix)
            assert predictor.main(stub.argv) == 0
        runs[label] = (
            stub.output.read_bytes(),
            _stub_events(stub.log),
            capfd.readouterr().err,
        )

    parallel, serial = runs["parallel"], runs["serial"]
    assert parallel[0] == serial[0]  # the prediction document, byte for byte
    document = json.loads(parallel[0])
    assert document["platform_profile_contract_sha256"] == RTXPRO_1GPU_CONTRACT_SHA256
    assert [
        f"{m['profile_id']}-{m['shape_id']}" for m in document["measurements"]
    ] == RTXPRO_1GPU_PLATFORM_ROWS
    assert [m["name"] for m in document["measurements"]] == [
        f"gpu-baremetal-tdx-1.11.0-{row}-platform" for row in RTXPRO_1GPU_PLATFORM_ROWS
    ]
    events = parallel[1]
    assert sorted(events) == sorted(RTXPRO_1GPU_PLATFORM_ROWS)
    first, second = RTXPRO_1GPU_PLATFORM_ROWS
    assert events[second]["start"] >= events[first]["end"]
    assert "GPU platform matrix: 2 shapes, at most 8 tdx-measure dump(s) at once" in (
        parallel[2]
    )


def test_gpu_dump_workers_follow_the_vsock_device_and_the_hosts_namespace_mode(
    tmp_path, monkeypatch
):
    vsock = [
        "virtio-blk-pci,drive=x",
        "vhost-vsock-pci,guest-cid=109,bus=pcie.0,addr=0x6",
    ]
    plain = ["virtio-blk-pci,drive=x", "vfio-pci,host=0000:01:00.0"]
    for mode, with_vsock in (("local", 8), ("global", 1), (None, 1), ("", 1)):
        _vsock_mode(tmp_path, monkeypatch, mode)
        assert predictor.gpu_dump_workers([plain, vsock]) == with_vsock, mode
        # Shapes whose dumps realize no vhost-vsock device share no CID: the pool, whatever the mode.
        assert (
            predictor.gpu_dump_workers([plain, plain]) == predictor.MATRIX_WORKERS == 8
        )
    (tmp_path / "child_ns_mode").write_bytes(b"\xff")
    assert predictor.gpu_dump_workers([vsock]) == 1


@pytest.mark.parametrize(
    "profile_id, shape_id, switches",
    [
        ("h200-8gpu", "h200-8gpu-8gpu-n00001111", 4),
        ("h200-8gpu-spt", "h200-8gpu-spt-1gpu-n0", 0),
        ("h200-8gpu-spt", "h200-8gpu-spt-1gpu-n1", 0),
    ],
)
def test_an_owner_gpu_prediction_attaches_every_device_of_the_shape(
    tmp_path, monkeypatch, profile_id, shape_id, switches
):
    files = {}
    for name, text in {
        "image": "image",
        "firmware": "firmware",
        "kernel": "kernel",
        "initrd": "initrd",
        "cmdline": "ro management_mode=platform efi=noruntime\n",
        "verity_roothash": "a" * 64,
        "rtmr3": "0" * 96,
        "tdx_measure_binary": "tool",
        "gpu_launch_environments": "{}",
    }.items():
        files[name] = tmp_path / name
        files[name].write_text(text)
    environment = {
        "firmware_sha256": predictor.sha256_file(files["firmware"]),
        "_firmware_path": str(files["firmware"]),
        "_distribution": "ubuntu:26.04",
        "qemu_package_version": "1",
        "machine_type": "pc-q35-10.2",
    }
    seen = []
    monkeypatch.setattr(
        predictor,
        "_load_gpu_platform_environments",
        lambda _path, _profiles: {profile_id: environment},
    )

    def measure(**kwargs):
        seen.append(json.loads(kwargs["metadata"].read_text()))
        return {name: "AB" * 48 for name in ("mrtd", "rtmr0", "rtmr1", "rtmr2")}

    monkeypatch.setattr(predictor, "run_tdx_measure", measure)
    result = predictor.build_owner_gpu_measurement(
        SimpleNamespace(
            **files,
            gpu_profile_id=profile_id,
            gpu_shape_id=shape_id,
            work_dir=tmp_path / "work",
            version="1.22.9",
            patch_kernel=False,
        )
    )
    contract = predictor.load_gpu_platform_profile_contract()
    shape = contract.by_id(profile_id).shape_for(shape_id)
    assert len(shape.guest_nvswitch_slot_map) == switches
    (metadata,) = seen
    devices = json.dumps(metadata["boot_config"]["qemu"])
    for index in range(1, shape.gpu_count + switches + 1):
        assert f"0000:{index:02x}:00.0" in devices
    assert f"0000:{shape.gpu_count + switches + 1:02x}:00.0" not in devices
    assert [m["shape_id"] for m in result["measurements"]] == [shape_id]
