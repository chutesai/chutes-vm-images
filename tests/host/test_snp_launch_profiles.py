"""The SEV-SNP launch contract (``snp-launch-profiles.26.04.json``) and ``chutes.guest``'s managed
launch: a managed CPU/storage SEV-SNP launch (the role-scoped storage guest on an SEV-SNP GPU L0 is
"the sibling") takes the contract's machine, CPU and firmware and is refused before QEMU runs off
its sizes and device lists; owner and GPU launches keep their argv.
"""

from __future__ import annotations

import copy
import hashlib
import json
from argparse import Namespace
from pathlib import Path
from unittest.mock import MagicMock, patch

import chutes.guest.__main__ as guest_main
import pytest
from chutes.guest import machine, snp_profiles
from chutes.guest.isolation import NO_NEW_PRIVILEGES, PRIVATE_RUN
from chutes.guest.machine import machine_option
from chutes.guest.qemu import _block_format
from chutes.guest.snp_profiles import SnpLaunchContractError
from chutes.host.profiles import UBUNTU_2604_QEMU_SHA256, UBUNTU_2604_QEMU_VERSION

from tests.host.test_gpu_snp_platform_launch import _argv_without_board

# What every launch puts before QEMU's own command.
PREFIX = [*NO_NEW_PRIVILEGES, *PRIVATE_RUN]
N = len(PREFIX)

ROOT = Path(__file__).resolve().parents[2]
GUEST = ROOT / "host-tools/scripts/chutes/guest"
CONTRACT = GUEST / "snp-launch-profiles.26.04.json"
BOARD_RECORD = GUEST / "board-model.26.04.json"
TDX_CONTRACT = GUEST / "tdx-launch-profiles.json"
SNP_GPU_ARGV_GOLDEN = ROOT / "tests/host/golden/gpu_snp_platform_argv_v1.json"
# The SEV-SNP GPU argv golden's digest: the CPU launch contract moves no GPU argv.
SNP_GPU_ARGV_GOLDEN_SHA256 = (
    "831cd1b55b857283f953980bf2ecf202fa337c552f5ca1218a9e55e303412a31"
)
LIVE_CPU = "EPYC-v4,phys-bits=48"
PREDICTOR_CPU = "EPYC-v4,phys-bits=48,guest-phys-bits=48"
BOARD = "hpet=off,pit=off,sata=off,smbus=off,vmport=off"
ROLE_QEMU = "/opt/role/qemu-system-x86_64"
ROLE_FIRMWARE = "/opt/role/OVMF.amdsev.fd"
ROLE_DIGESTS = {ROLE_QEMU: "1" * 64, ROLE_FIRMWARE: "2" * 64}
# The owner (--owner-vm) CPU SEV-SNP argv snapshot, produced by the same arguments as
# _owner_args, without the board's options and -global lines (the test takes them out before
# comparing).
OWNER_SNAPSHOT_ARGV = [
    *PREFIX,
    "numactl",
    "--interleave=all",
    "qemu-system-x86_64",
    "-accel",
    "kvm",
    "-m",
    "16384M",
    "-smp",
    "4",
    "-name",
    "chutes-td-owner-host,process=chutes-td-owner-host,debug-threads=on",
    "-cpu",
    "EPYC-v4",
    "-machine",
    "q35,i8042=off,memory-backend=ram0,confidential-guest-support=sev0",
    "-object",
    "memory-backend-memfd,id=ram0,size=16384M,share=true,prealloc=false",
    "-object",
    "sev-snp-guest,id=sev0,cbitpos=51,reduced-phys-bits=1,policy=0x30000,kernel-hashes=on",
    "-bios",
    "<REPO>/host-tools/scripts/../../firmware/OVMF.amdsev.fd",
    "-nodefaults",
    "-no-user-config",
    "-vga",
    "none",
    "-no-reboot",
    "-sandbox",
    "on,obsolete=deny,resourcecontrol=deny",
    "-kernel",
    "/run/chutes/owner.vmlinuz",
    "-initrd",
    "/run/chutes/owner.initrd",
    "-append",
    "root=/dev/mapper/verity-root ro",
    "-nographic",
    "-serial",
    "file:/run/chutes/tds/tdx-guest-td-owner-host.log",
    "-daemonize",
    "-pidfile",
    "/run/chutes/tds/tdx-td-owner-host.pid",
    "-run-with",
    "user=1879048237:1879048237",
    "-drive",
    "file=/run/chutes/owner.qcow2,if=none,id=virtio-disk0,cache=none,aio=threads,"
    "format=qcow2,readonly=on,file.locking=off",
    "-device",
    "virtio-blk-pci,drive=virtio-disk0",
    "-netdev",
    "tap,id=n0,ifname=vmtap9,script=no,downscript=no,vhost=off,vnet_hdr=off,queues=4",
    "-device",
    "virtio-net-pci,netdev=n0,mac=52:54:00:18:79:0c,mq=on,vectors=10,mrg_rxbuf=on,romfile=",
    "-drive",
    "file=/run/chutes/config.qcow2,if=none,id=virtio-config,cache=none,format=qcow2,"
    "readonly=on",
    "-device",
    "virtio-blk-pci,drive=virtio-config",
    "-drive",
    "file=/run/chutes/scratch.raw,if=none,id=virtio-storage,cache=none,aio=threads,"
    "format=raw,discard=on,detect-zeroes=on",
    "-device",
    "virtio-scsi-pci,id=vm-data-scsi,romfile=",
    "-drive",
    "file=/run/chutes/vm-data-1.raw,if=none,"
    "id=vm-data-00000000-0000-0000-0000-000000000001,cache=none,aio=threads,format=raw,"
    "discard=on,detect-zeroes=on",
    "-device",
    "scsi-hd,drive=virtio-storage,bus=vm-data-scsi.0,channel=0,scsi-id=0,lun=0,"
    "serial=chutes-storage,device_id=chutes-storage,vendor=QEMU,product=QEMU HARDDISK,"
    "bootindex=-1",
    "-device",
    "scsi-hd,drive=vm-data-00000000-0000-0000-0000-000000000001,bus=vm-data-scsi.0,"
    "channel=0,scsi-id=0,lun=1,serial=ab36e78dea780fcd2153,device_id=ab36e78dea780fcd2153,"
    "vendor=QEMU,product=QEMU HARDDISK,bootindex=-1",
]


def _document() -> dict:
    return json.loads(CONTRACT.read_text())


# --- the committed contract ------------------------------------------------------------------


def test_the_committed_contract_is_the_snp_launch_contract():
    document = _document()
    assert list(document) == [
        "schema",
        "version",
        "firmware",
        "qemu",
        "board_model_sha256",
        "profiles",
        "roles",
    ]
    assert document["schema"] == "chutes.snp-launch-profiles.v1"
    assert document["version"] == 1
    firmware = {"filename": "OVMF.amdsev.fd", "pin": "firmware/OVMF.amdsev.fd.sha256"}
    assert document["firmware"] == {"chute": firmware, "storage": firmware}
    assert (ROOT / firmware["pin"]).is_file()
    assert document["qemu"] == {
        "package": "qemu-system-x86",
        "package_version": UBUNTU_2604_QEMU_VERSION,
        "binary_sha256": UBUNTU_2604_QEMU_SHA256,
        "machine_type": "pc-q35-10.2",
        "cpu": LIVE_CPU,
        "predictor_cpu": PREDICTOR_CPU,
    }
    # The 16 profiles of the TDX matrix (1/2/4/8 vCPU x 8/16/32/64 GiB), in its order.
    tdx = json.loads(TDX_CONTRACT.read_text())
    assert document["profiles"] == tdx["profiles"]
    assert [item["id"] for item in document["profiles"]] == [
        f"{vcpus}vcpu-{gib}g" for vcpus in (1, 2, 4, 8) for gib in (8, 16, 32, 64)
    ]
    base = [
        {"name": "root", "format": "qcow2"},
        {"name": "config", "format": "qcow2"},
        {"name": "scratch", "format": "raw"},
    ]
    assert document["roles"] == {
        "chute": {"network": {"type": "tap", "queues": 4}, "volumes": base},
        "storage": {
            "network": {"type": "tap", "queues": 4},
            "volumes": [*base, {"name": "cache", "format": "raw"}],
        },
    }
    contract = snp_profiles.load()
    assert contract.sha256 == hashlib.sha256(CONTRACT.read_bytes()).hexdigest()
    assert (contract.machine_type, contract.cpu, contract.predictor_cpu) == (
        "pc-q35-10.2",
        LIVE_CPU,
        PREDICTOR_CPU,
    )
    assert contract.qemu_package_version == UBUNTU_2604_QEMU_VERSION
    assert contract.qemu_binary_sha256 == UBUNTU_2604_QEMU_SHA256
    assert len(contract.profiles) == 16
    assert contract.firmware_filename("chute") == "OVMF.amdsev.fd"
    assert contract.firmware_filename("storage") == "OVMF.amdsev.fd"


def test_the_contract_carries_the_committed_board_records_digest():
    digest = hashlib.sha256(BOARD_RECORD.read_bytes()).hexdigest()
    assert _document()["board_model_sha256"] == digest
    assert machine.board_model().sha256 == digest
    assert snp_profiles.load().board_model_sha256 == digest


def test_load_refuses_a_changed_digest_or_a_changed_record(tmp_path, monkeypatch):
    # A contract naming another digest.
    document = _document()
    document["board_model_sha256"] = "0" * 64
    scratch = tmp_path / "snp-launch-profiles.26.04.json"
    scratch.write_text(json.dumps(document))
    with pytest.raises(SnpLaunchContractError, match="board_model_sha256"):
        snp_profiles.load(scratch)
    # The shipped record changed (still a valid record): the committed contract refuses.
    record = json.loads(BOARD_RECORD.read_text())
    for device in record["devices"]:
        if device["id"] == "B4":
            device["reason"] = device["reason"] + " (changed)"
    changed = tmp_path / "board-model.26.04.json"
    changed.write_text(json.dumps(record, indent=2) + "\n")
    monkeypatch.setattr(machine, "BOARD_MODEL_PATH", changed)
    assert machine.load_board_model().sha256 != document["board_model_sha256"]
    with pytest.raises(SnpLaunchContractError, match="differs from the shipped board"):
        snp_profiles.load()
    # A record that does not load at all refuses as well (its BoardModelError).
    changed.write_bytes(b"{not json")
    with pytest.raises(machine.BoardModelError):
        snp_profiles.load()


def test_exact_select_and_by_id():
    contract = snp_profiles.load()
    assert contract.exact(vcpus=4, memory_mib=16384).profile_id == "4vcpu-16g"
    assert contract.by_id("8vcpu-64g").memory_arg == "65536M"
    for vcpus, memory_mib in ((3, 8192), (4, 10240), (16, 65536), (1, 4096)):
        with pytest.raises(SnpLaunchContractError, match="unapproved SEV-SNP launch"):
            contract.exact(vcpus=vcpus, memory_mib=memory_mib)
    with pytest.raises(SnpLaunchContractError, match="unknown SEV-SNP launch profile"):
        contract.by_id("3vcpu-8g")
    # The smallest profile of the chosen vCPU class that covers the request.
    for request, chosen in (
        ((1, 1), "1vcpu-8g"),
        ((3, 9000), "4vcpu-16g"),
        ((2, 16384), "2vcpu-16g"),
        ((5, 70000 // 2), "8vcpu-64g"),
        ((8, 65536), "8vcpu-64g"),
    ):
        selected = contract.select(
            requested_vcpus=request[0], requested_memory_mib=request[1]
        )
        assert selected.profile_id == chosen, request
    for vcpus, memory_mib in ((9, 1), (1, 65537)):
        with pytest.raises(SnpLaunchContractError, match="no approved SEV-SNP"):
            contract.select(requested_vcpus=vcpus, requested_memory_mib=memory_mib)
    with pytest.raises(SnpLaunchContractError, match="positive integer"):
        contract.select(requested_vcpus=0, requested_memory_mib=8192)


CHUTE_VOLUMES = {"root": "qcow2", "config": "qcow2", "scratch": "raw"}
STORAGE_VOLUMES = {**CHUTE_VOLUMES, "cache": "raw"}


def test_require_devices_accepts_exactly_each_roles_list():
    contract = snp_profiles.load()
    for role, volumes in (("chute", CHUTE_VOLUMES), ("storage", STORAGE_VOLUMES)):
        devices = contract.require_devices(
            role, network_type="tap", net_queues=4, volumes=volumes
        )
        assert devices.volumes == tuple(volumes.items())
        # The host agent has no queue setting: it passes none.
        contract.require_devices(
            role, network_type="tap", net_queues=None, volumes=volumes
        )


@pytest.mark.parametrize(
    ("role", "network_type", "net_queues", "volumes", "message"),
    [
        ("chute", "user", 4, CHUTE_VOLUMES, "tap networking"),
        ("storage", "user", None, STORAGE_VOLUMES, "tap networking"),
        ("chute", "tap", 2, CHUTE_VOLUMES, "4 network queues"),
        ("storage", "tap", 8, STORAGE_VOLUMES, "4 network queues"),
        ("chute", "tap", 4, {"root": "qcow2", "config": "qcow2"}, "missing"),
        ("storage", "tap", 4, CHUTE_VOLUMES, "missing \\['cache'\\]"),
        ("chute", "tap", 4, STORAGE_VOLUMES, "extra \\['cache'\\]"),
        ("chute", "tap", 4, {**CHUTE_VOLUMES, "vm-data": "raw"}, "extra"),
        ("chute", "tap", 4, {**CHUTE_VOLUMES, "scratch": "qcow2"}, "scratch volume"),
        ("storage", "tap", 4, {**STORAGE_VOLUMES, "root": "raw"}, "root volume"),
        ("storage", "tap", 4, {**STORAGE_VOLUMES, "cache": "qcow2"}, "cache volume"),
        ("metadata", "tap", 4, STORAGE_VOLUMES, "outside the SEV-SNP launch contract"),
    ],
)
def test_require_devices_refuses_every_off_list_section(
    role, network_type, net_queues, volumes, message
):
    with pytest.raises(SnpLaunchContractError, match=message):
        snp_profiles.load().require_devices(
            role, network_type=network_type, net_queues=net_queues, volumes=volumes
        )


def test_volume_format_is_the_argv_builders_rule():
    for path in (
        "/a/b.qcow2",
        "/a/b.QCOW2",
        "/a/b.raw",
        "/a/b",
        "/a/b.qcow2.raw",
        "/dev/nvme0n1p3",
        "",
        None,
    ):
        assert snp_profiles.volume_format(path) == _block_format(path), path


def _mutations():
    document = _document()

    def mutated(change):
        copied = copy.deepcopy(document)
        change(copied)
        return copied

    yield "unknown key", mutated(lambda d: d.update(extra=1))
    yield "missing key", mutated(lambda d: d.pop("roles"))
    yield "wrong schema", mutated(
        lambda d: d.update(schema="chutes.snp-launch-profiles.v2")
    )
    yield "boolean version", mutated(lambda d: d.update(version=True))
    yield "firmware role missing", mutated(lambda d: d["firmware"].pop("storage"))
    yield "gpu firmware", mutated(
        lambda d: d["firmware"]["chute"].update(filename="OVMF.amdsev.1g.fd")
    )
    yield "pin elsewhere", mutated(
        lambda d: d["firmware"]["storage"].update(pin="OVMF.amdsev.fd.sha256")
    )
    yield "qemu key missing", mutated(lambda d: d["qemu"].pop("predictor_cpu"))
    yield "qemu digest", mutated(lambda d: d["qemu"].update(binary_sha256="ABC"))
    yield "bare q35", mutated(lambda d: d["qemu"].update(machine_type="q35"))
    yield "another package", mutated(lambda d: d["qemu"].update(package="qemu-kvm"))
    yield "cpu with a space", mutated(lambda d: d["qemu"].update(cpu="EPYC v4"))
    yield "board digest", mutated(lambda d: d.update(board_model_sha256="1234"))
    yield "profiles reordered", mutated(lambda d: d["profiles"].reverse())
    yield "profile id", mutated(lambda d: d["profiles"][0].update(id="1vcpu-16g"))
    yield "duplicate profile", mutated(
        lambda d: d["profiles"].insert(1, copy.deepcopy(d["profiles"][0]))
    )
    yield "fractional GiB", mutated(lambda d: d["profiles"][0].update(memory_mib=8000))
    yield "role missing", mutated(lambda d: d["roles"].pop("chute"))
    yield "metadata role", mutated(
        lambda d: d["roles"].update(metadata=copy.deepcopy(d["roles"]["storage"]))
    )
    yield "user network", mutated(
        lambda d: d["roles"]["chute"]["network"].update(type="user")
    )
    yield "no queues", mutated(
        lambda d: d["roles"]["chute"]["network"].update(queues=0)
    )
    yield "too many queues", mutated(
        lambda d: d["roles"]["storage"]["network"].update(queues=257)
    )
    yield "volumes reordered", mutated(
        lambda d: d["roles"]["chute"]["volumes"].reverse()
    )
    yield "storage without cache", mutated(
        lambda d: d["roles"]["storage"]["volumes"].pop()
    )
    yield "chute with cache", mutated(
        lambda d: d["roles"]["chute"]["volumes"].append(
            {"name": "cache", "format": "raw"}
        )
    )
    yield "unknown format", mutated(
        lambda d: d["roles"]["chute"]["volumes"][2].update(format="vmdk")
    )
    yield "volume key", mutated(
        lambda d: d["roles"]["chute"]["volumes"][0].update(serial="x")
    )


@pytest.mark.parametrize(
    ("label", "document"), list(_mutations()), ids=[label for label, _ in _mutations()]
)
def test_each_grammar_defect_refuses_at_load(tmp_path, label, document):
    scratch = tmp_path / "snp-launch-profiles.26.04.json"
    scratch.write_text(json.dumps(document))
    with pytest.raises(SnpLaunchContractError):
        snp_profiles.load(scratch)


def test_an_unreadable_contract_refuses_at_load(tmp_path):
    with pytest.raises(SnpLaunchContractError, match="does not load"):
        snp_profiles.load(tmp_path / "absent.json")
    broken = tmp_path / "broken.json"
    broken.write_bytes(b"[1, 2")
    with pytest.raises(SnpLaunchContractError, match="does not load"):
        snp_profiles.load(broken)


# --- chutes.guest's managed SEV-SNP launch --------------------------------------------------


def _managed_args(role: str = "chute", **overrides):
    values = dict(
        image=f"/run/chutes/{role}.qcow2",
        pass_gpus=False,
        foreground=False,
        config_volume="/run/chutes/config.qcow2",
        cache_volume="/run/chutes/chutefs-data.raw" if role == "storage" else None,
        storage_volume="/run/chutes/scratch.raw",
        ssh_port=10022,
        ssh=False,
        network_type="tap",
        net_iface="vmtap7",
        net_queues=4,
        instance_id=f"{role}-host",
        mem="16G",
        vcpus=4,
        guest_cid=44,
        mac=None,
        tee_type="sev-snp",
        tdx_profile=None,
        snp_profile="4vcpu-16g",
        snp_cpu_type=None,
        snp_policy="0x30000",
        host_data=None,
        id_block=None,
        id_auth=None,
        kernel=f"/run/chutes/{role}.vmlinuz",
        initrd=f"/run/chutes/{role}.initrd",
        append="root=/dev/mapper/verity-root ro",
        readonly_root=True,
        machine_type=None,
        qemu_binary=None,
        qemu_sha256=None,
        firmware=None,
        firmware_sha256=None,
        gpu_assignment=None,
        gpu_profile=None,
        gpu_shape=None,
        gpu_guest_pci_slot=[],
        launch_role=role,
        owner_vm=False,
        vm_data_volume=[],
    )
    values.update(overrides)
    return Namespace(**values)


def _sibling_args(**overrides):
    values = dict(
        qemu_binary=ROLE_QEMU,
        qemu_sha256=ROLE_DIGESTS[ROLE_QEMU],
        firmware=ROLE_FIRMWARE,
        firmware_sha256=ROLE_DIGESTS[ROLE_FIRMWARE],
        machine_type="pc-q35-10.2",
        snp_cpu_type=LIVE_CPU,
    )
    values.update(overrides)
    return _managed_args("storage", **values)


def _owner_args(**overrides):
    values = dict(
        image="/run/chutes/owner.qcow2",
        cache_volume=None,
        net_iface="vmtap9",
        instance_id="owner-host",
        mem="16384M",
        guest_cid=45,
        snp_profile=None,
        snp_cpu_type="EPYC-v4",
        kernel="/run/chutes/owner.vmlinuz",
        initrd="/run/chutes/owner.initrd",
        launch_role="chute",
        owner_vm=True,
        vm_data_volume=[
            "00000000-0000-0000-0000-000000000001=/run/chutes/vm-data-1.raw"
        ],
    )
    values.update(overrides)
    return _managed_args("chute", **values)


def _launch(args):
    """Run ``launch_vm`` with QEMU faked; return (result, the executed argv or None, build)."""

    run = MagicMock(return_value=MagicMock(returncode=0))
    build = MagicMock(wraps=guest_main.build_base_cmd_snp)

    def digest(path):
        if path not in ROLE_DIGESTS:
            raise FileNotFoundError(path)
        return ROLE_DIGESTS[path]

    with (
        patch.object(guest_main, "require_qemu_sandbox_support"),
        patch.object(
            guest_main,
            "verify_host_qemu_supported",
            side_effect=AssertionError("the TDX-only gate"),
        ),
        patch.object(guest_main, "_sha256_file", side_effect=digest),
        patch.object(guest_main.subprocess, "run", run),
        patch.object(guest_main, "build_base_cmd_snp", build),
        patch.object(guest_main, "print_vm_status"),
        patch.object(guest_main, "use_numa_topology", return_value=False),
        patch.object(guest_main, "detect_gpu_numa_nodes", return_value=[]),
    ):
        try:
            result = guest_main.launch_vm(args)
        except ValueError:
            assert not run.called, "QEMU ran before the refusal"
            assert not build.called, "an argv was built before the refusal"
            raise
    argv = run.call_args.args[0] if run.called else None
    return result, argv, build


def _flag(argv, flag):
    return argv[argv.index(flag) + 1]


@pytest.mark.parametrize("role", ["chute", "storage"])
def test_a_managed_launch_takes_the_contracts_machine_cpu_and_firmware(role):
    result, argv, _build = _launch(_managed_args(role))
    assert result == 0
    assert argv[:N] == PREFIX
    assert argv[N : N + 3] == ["numactl", "--interleave=all", "qemu-system-x86_64"]
    assert _flag(argv, "-machine") == machine_option(
        "pc-q35-10.2", tee="sev-snp", memory_backend="ram0"
    )
    assert _flag(argv, "-machine") == (
        f"pc-q35-10.2,i8042=off,{BOARD},memory-backend=ram0,"
        "confidential-guest-support=sev0"
    )
    assert _flag(argv, "-cpu") == LIVE_CPU
    assert _flag(argv, "-bios") == guest_main._firmware_path("OVMF.amdsev.fd")
    assert _flag(argv, "-bios").endswith("/firmware/OVMF.amdsev.fd")
    assert _flag(argv, "-smp") == "4" and _flag(argv, "-m") == "16G"
    serials = [item for item in argv if "serial=chutes-cache" in item]
    assert len(serials) == (1 if role == "storage" else 0)
    assert any("queues=4" in item for item in argv if item.startswith("tap,"))


def test_an_explicit_cpu_equal_to_the_contracts_is_accepted_and_another_refused():
    result, argv, _build = _launch(_managed_args(snp_cpu_type=LIVE_CPU))
    assert result == 0 and _flag(argv, "-cpu") == LIVE_CPU
    with pytest.raises(ValueError, match="differs from the SEV-SNP launch contract"):
        _launch(_managed_args(snp_cpu_type="EPYC-v4"))


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"mem": "10G"}, "requires 4 vCPU/16384M"),
        ({"vcpus": 3}, "requires 4 vCPU/16384M"),
        ({"snp_profile": "4vcpu-8g"}, "requires 4 vCPU/8192M"),
        ({"snp_profile": "3vcpu-8g"}, "unknown SEV-SNP launch profile"),
        ({"mem": None, "vcpus": None}, "requires 4 vCPU/16384M"),
    ],
)
def test_an_off_contract_size_refuses_before_qemu(overrides, message):
    with pytest.raises(ValueError, match=message):
        _launch(_managed_args(**overrides))


@pytest.mark.parametrize(
    ("role", "overrides", "message"),
    [
        ("chute", {"network_type": "user", "net_iface": None}, "tap networking"),
        ("chute", {"net_queues": 2}, "4 network queues"),
        ("storage", {"net_queues": 8}, "4 network queues"),
        ("chute", {"config_volume": None}, "missing \\['config'\\]"),
        ("chute", {"storage_volume": None}, "missing \\['scratch'\\]"),
        ("storage", {"cache_volume": None}, "missing \\['cache'\\]"),
        ("chute", {"cache_volume": "/run/chutes/extra.raw"}, "extra \\['cache'\\]"),
        ("chute", {"storage_volume": "/run/chutes/scratch.qcow2"}, "scratch volume"),
        ("storage", {"image": "/run/chutes/storage.raw"}, "root volume"),
        ("storage", {"cache_volume": "/run/chutes/data.qcow2"}, "cache volume"),
        ("metadata", {}, "outside the SEV-SNP launch contract"),
    ],
)
def test_every_off_list_device_case_refuses_before_qemu(role, overrides, message):
    with pytest.raises(ValueError, match=message):
        _launch(_managed_args(role, **overrides))


def test_the_role_scoped_storage_sibling_is_a_contract_launch():
    result, argv, _build = _launch(_sibling_args())
    assert result == 0
    # Its release contract's QEMU and firmware (digest-checked), the machine and CPU.
    assert argv[N + 2] == ROLE_QEMU
    assert _flag(argv, "-bios") == ROLE_FIRMWARE
    assert _flag(argv, "-machine") == machine_option(
        "pc-q35-10.2", tee="sev-snp", memory_backend="ram0"
    )
    assert _flag(argv, "-cpu") == LIVE_CPU


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"machine_type": "pc-q35-10.1"}, "machine type pc-q35-10.1 differs"),
        ({"snp_cpu_type": "EPYC-v4"}, "CPU EPYC-v4 differs"),
        # A sibling without --snp-cpu-type (the parser's bare EPYC-v4).
        ({"snp_cpu_type": None}, "CPU EPYC-v4 differs"),
        ({"snp_profile": None}, "requires --snp-profile"),
        ({"network_type": "user", "net_iface": None}, "tap networking"),
        ({"cache_volume": None}, "missing \\['cache'\\]"),
        ({"mem": "8G"}, "requires 4 vCPU/16384M"),
    ],
)
def test_a_role_scoped_storage_sibling_off_the_contract_refuses_before_qemu(
    overrides, message
):
    with pytest.raises(ValueError, match=message):
        _launch(_sibling_args(**overrides))


def test_the_sibling_keeps_its_release_contract_digest_checks():
    # The digest checks run first.
    with pytest.raises(ValueError, match="role-scoped SEV-SNP QEMU binary"):
        _launch(_sibling_args(qemu_sha256="f" * 64))


def test_the_role_scoped_snp_gpu_argv_golden_is_unchanged():
    # The CPU launch contract moves no SEV-SNP GPU argv: the golden keeps its digest.
    assert (
        hashlib.sha256(SNP_GPU_ARGV_GOLDEN.read_bytes()).hexdigest()
        == SNP_GPU_ARGV_GOLDEN_SHA256
    )


def test_an_owner_snp_launch_keeps_its_snapshot_argv():
    # An --owner-vm SEV-SNP launch stays outside the launch contract: the owner's SCSI controller
    # and data volume are on no role's device list.
    result, argv, _build = _launch(_owner_args())
    assert result == 0
    observed = [item.replace(str(ROOT), "<REPO>") for item in argv]
    # One token differs from the snapshot for every --owner-vm launch: the host-side serial
    # sink (unmeasured) discards instead of writing a log file (chutes.guest.qemu.serial_sink).
    snapshot_log = "file:/run/chutes/tds/tdx-guest-td-owner-host.log"
    assert OWNER_SNAPSHOT_ARGV.count(snapshot_log) == 1
    expected = [
        "null" if item == snapshot_log else item for item in OWNER_SNAPSHOT_ARGV
    ]
    assert _argv_without_board(observed) == expected


# --- the parser --------------------------------------------------------------------------------


def _parse(argv, monkeypatch):
    monkeypatch.setattr("sys.argv", ["chutes.guest", *argv])
    launched = MagicMock(return_value=0)
    with (
        patch.object(guest_main, "stop_existing_vm", return_value=True),
        patch.object(guest_main, "_ensure_runtime_dir"),
        patch.object(guest_main, "launch_vm", launched),
    ):
        result = guest_main.main()
    return result, launched


_CLI = [
    "--image",
    "/run/chutes/storage.qcow2",
    "--tee-type",
    "sev-snp",
    "--instance-id",
    "storage-host",
    "--mem",
    "8G",
    "--vcpus",
    "4",
    "--network-type",
    "tap",
    "--net-iface",
    "vmtap7",
    "--config-volume",
    "/run/chutes/config.qcow2",
    "--storage-volume",
    "/run/chutes/scratch.raw",
    "--readonly-root",
    "--kernel",
    "/run/chutes/storage.vmlinuz",
    "--initrd",
    "/run/chutes/storage.initrd",
    "--append",
    "root=/dev/mapper/verity-root ro",
]
_SCOPED = [
    "--qemu-binary",
    ROLE_QEMU,
    "--qemu-sha256",
    "1" * 64,
    "--firmware",
    ROLE_FIRMWARE,
    "--firmware-sha256",
    "2" * 64,
    "--machine-type",
    "pc-q35-10.2",
]


def test_the_parser_admits_the_managed_shapes(monkeypatch):
    # A CPU SEV-SNP storage guest names its launch-contract role without a role-scoped contract.
    result, launched = _parse(
        [
            *_CLI,
            "--cache-volume",
            "/run/chutes/chutefs-data.raw",
            "--launch-role",
            "storage",
            "--snp-profile",
            "4vcpu-8g",
        ],
        monkeypatch,
    )
    assert result == 0
    (args,) = launched.call_args.args
    assert (args.launch_role, args.snp_profile, args.snp_cpu_type) == (
        "storage",
        "4vcpu-8g",
        None,
    )
    # The role-scoped sibling with its profile and the CPU.
    result, launched = _parse(
        [
            *_CLI,
            *_SCOPED,
            "--cache-volume",
            "/run/chutes/chutefs-data.raw",
            "--launch-role",
            "storage",
            "--snp-profile",
            "4vcpu-8g",
            "--snp-cpu-type",
            LIVE_CPU,
        ],
        monkeypatch,
    )
    assert result == 0
    (args,) = launched.call_args.args
    assert args.snp_cpu_type == LIVE_CPU
    # A contract-less chute launch without a profile still parses.
    result, launched = _parse(list(_CLI), monkeypatch)
    assert result == 0
    assert launched.call_args.args[0].snp_profile is None


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (
            ["--cache-volume", "/run/chutes/d.raw", "--launch-role", "storage"],
            "an SEV-SNP storage launch requires --snp-profile",
        ),
        (
            [
                *_SCOPED,
                "--cache-volume",
                "/run/chutes/d.raw",
                "--launch-role",
                "storage",
            ],
            "an SEV-SNP storage launch requires --snp-profile",
        ),
        (
            ["--snp-profile", "4vcpu-8g", "--owner-vm"],
            "never --pass-gpus or --owner-vm",
        ),
        (["--launch-role", "metadata", "--snp-profile", "4vcpu-8g"], "role-scoped"),
    ],
)
def test_the_parser_refuses_off_contract_snp_shapes(
    extra, message, monkeypatch, capsys
):
    with pytest.raises(SystemExit):
        _parse([*_CLI, *extra], monkeypatch)
    assert message in capsys.readouterr().err


def test_the_parser_refuses_a_profile_without_direct_boot_or_on_tdx(
    monkeypatch, capsys
):
    without_kernel = [item for item in _CLI]
    index = without_kernel.index("--kernel")
    del without_kernel[index : index + 2]
    with pytest.raises(SystemExit):
        _parse([*without_kernel, "--snp-profile", "4vcpu-8g"], monkeypatch)
    assert "managed SEV-SNP profiles require --kernel" in capsys.readouterr().err
    tdx = [item if item != "sev-snp" else "tdx" for item in _CLI]
    with pytest.raises(SystemExit):
        _parse([*tdx, "--snp-profile", "4vcpu-8g"], monkeypatch)
    assert "--snp-profile is supported only with --tee-type sev-snp" in (
        capsys.readouterr().err
    )
