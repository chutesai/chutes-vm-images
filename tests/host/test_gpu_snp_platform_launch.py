"""Per-workload SEV-SNP GPU placements on the host: the SEV-SNP argv, document loader and
refusals, and snapshots that keep the existing TDX and CPU SNP launches byte-identical (the board
aside). ``tests/host/golden/regenerate_gpu_snp_platform_argv.py`` writes the golden argv lock by
hand; the suite never runs it.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import inspect
import json
from argparse import Namespace
from pathlib import Path
from unittest.mock import MagicMock, patch

import chutes.guest.__main__ as guest_main
import pytest
from chutes.guest.gpu_launch import (
    PLATFORM_QEMU_PREDICTOR_CPU,
    PLATFORM_QEMU_PREDICTOR_DUMP_CPU,
    PLATFORM_SNP_QEMU_CPU,
    PLATFORM_SNP_QEMU_PREDICTOR_CPU,
    GpuLaunchIdentity,
    GpuLaunchPaths,
    build_gpu_qemu_sections,
    build_live_gpu_qemu_argv,
    build_live_platform_gpu_qemu_argv,
    build_measurement_platform_gpu_qemu_shape,
    build_platform_gpu_qemu_sections,
)
from chutes.guest.gpu_tdx_profiles import (
    PLATFORM_PROFILE_PATH,
    SNP_PLATFORM_PROFILE_PATH,
    canonical_profile_bytes,
    load_gpu_platform_profile_contract,
    load_gpu_platform_profile_contract_for_tee,
    load_gpu_tdx_launch_contract,
    platform_flat_guest_pci_slot_map,
    platform_flat_shape_id,
    platform_profile_contract_path,
    platform_shape_plan_form,
)
from chutes.guest.machine import live_machine_options, machine_option
from chutes.guest.tdx_profiles import load_tdx_launch_contract

from tests.host.test_gpu_platform_profiles import (
    RTXPRO_1GPU_CONTRACT,
    RTXPRO_TDX_1GPU_SHAPE_IDS,
    MULTI_GPU_CONTRACT,
    MULTI_GPU_CONTRACT_SHA256,
    SHIPPED_CONTRACT_SHA256,
)
from tests.host.test_guest_main import _platform_gpu_args, _platform_launch

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = ROOT / "tests/host/golden/gpu_snp_platform_argv_v1.json"
PRODUCER = ROOT / "tests/host/golden/regenerate_gpu_snp_platform_argv.py"
TDX_FIXTURE_CONTRACT = ROOT / "tests/fixtures/gpu_platform_profile_contract_v1.json"
SNP_PROFILE = "rtxpro6000-snp-8gpu"
VERSION = "1.14.0"
COUNTS = tuple(range(1, 9))
MACHINE = "pc-q35-10.2"
# The emulated board's options (vmport=off is the board's) on every SEV-SNP string.
SNP_MACHINE = (
    "pc-q35-10.2,i8042=off,hpet=off,pit=off,sata=off,smbus=off,vmport=off,"
    "memory-backend=ram0,confidential-guest-support=sev0"
)
# The board's machine options and -global lines. The snapshot is compared with the board
# taken out: an existing argv or section moves only with the board record.
BOARD_OPTIONS = ",hpet=off,pit=off,sata=off,smbus=off,vmport=off"
BOARD_GLOBALS = ["ICH9-LPC.enable_tco=off", "apic-common.vapic=off"]
BOARD_GLOBAL_ARGS = ["-global", BOARD_GLOBALS[0], "-global", BOARD_GLOBALS[1]]
SNP_OBJECT = (
    "sev-snp-guest,id=sev0,cbitpos=51,reduced-phys-bits=1,policy=0x30000,"
    "kernel-hashes=on"
)
# The committed SEV-SNP document (inactive, ``shapes: []``).
COMMITTED_SNP_DOCUMENT_SHA256 = (
    "6d3b3a1d5419891b4640e59113fd2b90d354db3797ff0d02571ce4aa68475088"
)

# --- the characterization snapshot ----------------------------------------------------------

# The RTX PRO 6000 1-GPU TDX document's digest (the RTX PRO 6000 TDX profile's two 1-GPU shapes,
# the five inactive fabric-tenancy profiles; the committed document until the H200 profile became
# the active one): a literal, never a reference to another pin.
SNAPSHOT_TDX_DOCUMENT_SHA256 = (
    "fe0ec67a01657959044a11597883da8ebfcda63d81cdc074050bd37b33ed3e96"
)
RTXPRO_TDX = "rtxpro6000se-8gpu-008"
# shape id -> (sha256 of the NUL-joined live argv, sha256 of the canonical measurement
# sections), both computed with the fixed inputs below. The RTX PRO 6000 1-GPU document carries the
# two 1-GPU entries, the test-local multi-GPU contract all 24.
SNAPSHOT_TDX_SHAPES = {
    "rtxpro6000se-8gpu-008-1gpu-n0": (
        "16b71fddb7f727c08e657f6d01cc6c86e277c58ba5ea568182a983961e912a95",
        "646c055b35cb255a21a367b7042d59d68243c49ec7474dac7bfd7516df4b4a1a",
    ),
    "rtxpro6000se-8gpu-008-1gpu-n1": (
        "410274385cdb3bd22f316cedb77087f6701ac3c2a482d9d2b0501c01a14910a1",
        "4e01722567c48295191d5aeb00b542431380880414d4823a135748c97a63ea82",
    ),
    "rtxpro6000se-8gpu-008-2gpu-n00": (
        "9eb619042dc9473a9c15c980701ea2c07716f90867853734b1f5b7ad60995973",
        "5bf1f86a1fdce5ac3fda251e3a19fc0f7164a8cfa4d668fb86092fa08040e913",
    ),
    "rtxpro6000se-8gpu-008-2gpu-n01": (
        "de3bbd634ffc4e32dc7509c9aa63f40bc74a310b791f813130d71fa0380243d1",
        "49f6fece192f461d8390072198f239ce88e7124012c318def3324cc6e14bddf4",
    ),
    "rtxpro6000se-8gpu-008-2gpu-n11": (
        "74044f11e3463d50b5d5ae1cc5ccec8e795925be7c0ca91b43460585226c6c1c",
        "9f08e2407e36104035abb34ebb0b3ca80f889b1c8ab55ccd2545347f6cf71c73",
    ),
    "rtxpro6000se-8gpu-008-3gpu-n000": (
        "cf60e8e6ca3617ddcb253d84fcb0920f833e1d26534a0aed8b3ea7f43f5e5b99",
        "274dfc0c9efc0144205c6b4597e15b7e634b4064de7dfed086ae4f869188759a",
    ),
    "rtxpro6000se-8gpu-008-3gpu-n001": (
        "f13b85eeae0b6853d8ab7f1e6eebbe1a3c3d9bbf6c8bdd90623ca027bbbad5c6",
        "2a8302da2b854a63d81d74eb3e6432be2b91f12d2c92cd5f60c285df885ed854",
    ),
    "rtxpro6000se-8gpu-008-3gpu-n011": (
        "6b2f64deee23c6ddb974ebbbf96da5190a79a1a426704d35bdbdc97ebb8c510d",
        "02bbdd7db1c2ecbf10560dd711ccca22473915e66a47c5172520f98501b35d70",
    ),
    "rtxpro6000se-8gpu-008-3gpu-n111": (
        "0105e6e143202cf1f400d86a988d6b9df7e8424cadfcc17ccd51831333cdd42c",
        "db9d774890479a102e93acffb1e8faf9388e42383f5521979a8d1040d22bb36c",
    ),
    "rtxpro6000se-8gpu-008-4gpu-n0000": (
        "278f00d38ba200e77fd2f725efef004cba25a0fb81b186aedb7bdeba14af0191",
        "d583137b54f12371942aa39d0c1ff8c124fbd5543274c031c81c749d05f2a7c7",
    ),
    "rtxpro6000se-8gpu-008-4gpu-n0001": (
        "d4a133711c9a78a53dfc03c9b1d1fbda9988d142173e7febe944ade1d1633233",
        "e04dd83d944c15589b7ab9a2efd0b89827bfa0e71daff20446d1f8b5f72efc44",
    ),
    "rtxpro6000se-8gpu-008-4gpu-n0011": (
        "999aeadc5165e6e473f10c1299b3e1bc191d5a44193505cdd72eedfab83cf905",
        "28f509b9947ee6a17d870cc3fb26b56c0594936e7a7feed75b717a6a38ac4cf9",
    ),
    "rtxpro6000se-8gpu-008-4gpu-n0111": (
        "8708eba3245349ea540b65ba3a65e9404e3a7db4001fe0ca0a959a3df2260392",
        "0a60b72c08510442d957bdb219978549ace29ffba536ff6f5edcf7210a482ff1",
    ),
    "rtxpro6000se-8gpu-008-4gpu-n1111": (
        "3d7c1aa09eee59597942d617140d5b6b3ac9c82f0c3ce42da91b465ebad104ca",
        "76c7ec4b3e791a76b5d09162086141246442d30ac75e29fd5460b2b546390816",
    ),
    "rtxpro6000se-8gpu-008-5gpu-n00001": (
        "2fe68aaf374b75dbf66acb185d792c220d089916496b9f6705efb003d6a2cc3a",
        "81339ba075a21c790fc7409d640616af11ba7c3ee879fa045d87effb226e3a33",
    ),
    "rtxpro6000se-8gpu-008-5gpu-n00011": (
        "fceb77a3e5b291570d91648ea1fe80747b914d47b8b0b94b1946de84ec6a6b3c",
        "7554921b645093c313c5a36965ad4a3a14dff84bd0cfeadc89c5cab9de389bfc",
    ),
    "rtxpro6000se-8gpu-008-5gpu-n00111": (
        "87f1bf76a8a8c500924b25ae246e9898f18c9aba3c2e63781d4bc6dce5945e12",
        "17e025a4eb7d1f0e1bd72ad7c7d9638f171c6d9d45730a942a8891bf8d72a5e7",
    ),
    "rtxpro6000se-8gpu-008-5gpu-n01111": (
        "e390ef5caba2671cddfd3f99de37d501d181d22eef3eb9ef21d6a8067cb2bb38",
        "4319751b2d40e38fe98c8725b81168bcb06811811642666b6a26fdaf102b0fec",
    ),
    "rtxpro6000se-8gpu-008-6gpu-n000011": (
        "6254ae8685ef1d5b45d0e6dd413a2f91e4af9afe09463ce304d70ea560b99f2d",
        "e7c562a918a969528deb1084f73c6aa6a119f73d35f9b33624d63bcbdde94c85",
    ),
    "rtxpro6000se-8gpu-008-6gpu-n000111": (
        "05624de0afadffd1d1e305044fb58fb48dc1967d15fd9b2b3aef88c173fa5e5a",
        "db52697e624af7fc04ccc18fd1611caf512efb950cc13f7862a4e3feea0ea72c",
    ),
    "rtxpro6000se-8gpu-008-6gpu-n001111": (
        "62ac4244ea1727cea48b2cc0f9edfbed6ef7c2870bde94d7d47110c5099ed002",
        "6ad8e0dba4c4c46956049a786e78ce79d58fda0d52d5bde2eedfa7cea583edae",
    ),
    "rtxpro6000se-8gpu-008-7gpu-n0000111": (
        "4c413df7e4bd5a99a92100e9f416bd3c352ebaa1c8cdb15e06319f6d71e2eca1",
        "876fcafe5dec6cf9348b4e6b929b598bf43e6c98c522a32dea6a83a6ed0ad9c4",
    ),
    "rtxpro6000se-8gpu-008-7gpu-n0001111": (
        "c1fee1e4a5557f4011f4555ef7a725910b86e4512e8f9602c2b40af5f2807057",
        "cdea07fb48df59529c8126a1ff338b0594ed4e475d6dddf3a47dc8ee26d7e466",
    ),
    "rtxpro6000se-8gpu-008-8gpu-n00001111": (
        "1121058104a8add711030135d6592d091fa1c24ac37bf75af17136afde678d59",
        "067da3edd402e03db22b5dcf680fef1fc801b82db3430693d6e64ee3a0c2de44",
    ),
}
NODE0_BDFS = ["0000:17:00.0", "0000:2a:00.0", "0000:3d:00.0", "0000:50:00.0"]
NODE1_BDFS = ["0000:9b:00.0", "0000:ae:00.0", "0000:c1:00.0", "0000:d4:00.0"]
TDX_PATHS = GpuLaunchPaths(
    image="/output/root.raw",
    config="/output/config.raw",
    scratch="/output/scratch.raw",
    gpu_infra=None,
    kernel="/output/vmlinuz",
    initrd="/output/initrd",
    cmdline="root=/dev/mapper/verity-root ro management_mode=platform",
    firmware="/output/OVMF.inteltdx.fd",
)
SNP_PATHS = dataclasses.replace(TDX_PATHS, firmware="/output/OVMF.amdsev.1g.fd")
IDENTITY = GpuLaunchIdentity(
    process_name="gpu-workload-test",
    pidfile="/output/qemu.pid",
    logfile="/output/qemu.log",
    guest_cid=109,
    mac="52:54:00:12:34:56",
    tap="vmtaptest",
)
# The contract-less CPU SNP launch argv of chutes.guest.__main__.launch_vm, with the repository
# root replaced by <REPO>.
SNAPSHOT_CPU_SNP_ARGV = [
    "numactl",
    "--interleave=all",
    "qemu-system-x86_64",
    "-accel",
    "kvm",
    "-m",
    "16G",
    "-smp",
    "4",
    "-name",
    "chutes-td-storage-host,process=chutes-td-storage-host,debug-threads=on",
    "-cpu",
    "EPYC-v4",
    "-machine",
    "q35,i8042=off,memory-backend=ram0,confidential-guest-support=sev0",
    "-object",
    "memory-backend-memfd,id=ram0,size=16G,share=true,prealloc=false",
    "-object",
    "sev-snp-guest,id=sev0,cbitpos=51,reduced-phys-bits=1,policy=0x30000,kernel-hashes=on",
    "-bios",
    "<REPO>/host-tools/scripts/../../firmware/OVMF.amdsev.fd",
    "-nodefaults",
    "-vga",
    "none",
    "-no-reboot",
    "-sandbox",
    "on,obsolete=deny,resourcecontrol=deny",
    "-kernel",
    "/run/chutes/storage.vmlinuz",
    "-initrd",
    "/run/chutes/storage.initrd",
    "-append",
    "root=/dev/mapper/verity-root ro",
    "-nographic",
    "-serial",
    "file:/run/chutes/tds/tdx-guest-td-storage-host.log",
    "-daemonize",
    "-pidfile",
    "/run/chutes/tds/tdx-td-storage-host.pid",
    "-drive",
    "file=/run/chutes/storage.qcow2,if=none,id=virtio-disk0,cache=none,aio=threads,"
    "format=qcow2,readonly=on,file.locking=off",
    "-device",
    "virtio-blk-pci,drive=virtio-disk0",
    "-netdev",
    "tap,id=n0,ifname=vmtap7,script=no,downscript=no,vhost=on,queues=4",
    "-device",
    "virtio-net-pci,netdev=n0,mac=52:54:00:e5:ac:db,mq=on,vectors=10,mrg_rxbuf=on,romfile=",
    "-drive",
    "file=/run/chutes/config.qcow2,if=none,id=virtio-config,cache=none,format=qcow2,"
    "readonly=on",
    "-device",
    "virtio-blk-pci,drive=virtio-config",
    "-drive",
    "file=/run/chutes/scratch.raw,if=none,id=virtio-storage,cache=none,aio=threads,"
    "format=raw,discard=on,detect-zeroes=on",
    "-device",
    "virtio-blk-pci,drive=virtio-storage,serial=chutes-storage,num-queues=4",
]


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _argv_sha256(argv: list[str]) -> str:
    return _sha256(b"\0".join(item.encode("utf-8") for item in argv))


def _tdx_bdfs(layout):
    node0, node1 = iter(NODE0_BDFS), iter(NODE1_BDFS)
    return [next(node0) if node == 0 else next(node1) for node in layout]


def _argv_without_board(argv: list[str]) -> list[str]:
    """``argv`` with the board's options and -global lines taken out (asserted present)."""

    index = argv.index("-machine")
    assert argv[index + 1].count(BOARD_OPTIONS) == 1
    assert argv[index + 2 : index + 6] == BOARD_GLOBAL_ARGS
    assert argv.count("-global") == 2
    return [
        *argv[: index + 1],
        argv[index + 1].replace(BOARD_OPTIONS, "", 1),
        *argv[index + 6 :],
    ]


def _sections_without_board(sections: dict) -> dict:
    """Measurement sections with the board's options and globals taken out (asserted present).

    The dump CPU's vendor token is taken out too (asserted present): the snapshot records the CPU
    without it, and below QEMU's AMD 1 TiB RAM move (from about 978 GiB of RAM, asserted not
    reached) the token changes no dumped table.
    """

    assert sections["machine"].count(BOARD_OPTIONS) == 1
    assert sections["globals"] == BOARD_GLOBALS
    assert sections["cpu"] == PLATFORM_QEMU_PREDICTOR_DUMP_CPU
    assert int(sections["memory"].removesuffix("M")) < 978 * 1024
    return {
        **sections,
        "machine": sections["machine"].replace(BOARD_OPTIONS, "", 1),
        "globals": [],
        "cpu": PLATFORM_QEMU_PREDICTOR_CPU,
    }


def test_the_committed_tdx_document_bytes_and_digest_are_pinned():
    assert _sha256(PLATFORM_PROFILE_PATH.read_bytes()) == SHIPPED_CONTRACT_SHA256
    contract = load_gpu_platform_profile_contract()
    assert contract.digest_sha256 == SHIPPED_CONTRACT_SHA256
    assert _sha256(RTXPRO_1GPU_CONTRACT.read_bytes()) == SNAPSHOT_TDX_DOCUMENT_SHA256
    assert contract.tee_type == "tdx" and "tee_type" not in contract.document
    by_tee = load_gpu_platform_profile_contract_for_tee("tdx")
    assert by_tee.canonical_bytes == contract.canonical_bytes


def _observed_tdx_shapes(contract) -> dict:
    machine_type = load_tdx_launch_contract().machine_type
    observed = {}
    for profile in contract.profiles:
        if profile.status != "active":
            continue
        assert profile.profile_id == RTXPRO_TDX and profile.tee_type == "tdx"
        for shape in profile.shapes:
            assert not shape.flat_form
            kwargs = dict(
                profile=profile,
                shape_id=shape.shape_id,
                gpu_bdfs=_tdx_bdfs(shape.gpu_numa_nodes),
                gpu_numa_nodes=list(shape.gpu_numa_nodes),
                expected_guest_pci_slots=list(shape.guest_pci_slot_map),
                machine_type=machine_type,
                paths=TDX_PATHS,
                identity=IDENTITY,
            )
            live = build_live_platform_gpu_qemu_argv(
                qemu_binary="/opt/qemu/qemu-system-x86_64", **kwargs
            )
            sections = build_measurement_platform_gpu_qemu_shape(**kwargs)
            assert "tee_object" not in sections
            # Equal to the snapshot once the board record's options and -global
            # lines are taken out.
            observed[shape.shape_id] = (
                _argv_sha256(_argv_without_board(live)),
                _sha256(canonical_profile_bytes(_sections_without_board(sections))),
            )
    return observed


def test_every_rtxpro_tdx_shape_keeps_its_snapshot_live_argv_and_sections():
    observed = _observed_tdx_shapes(
        load_gpu_platform_profile_contract(RTXPRO_1GPU_CONTRACT)
    )
    assert tuple(observed) == RTXPRO_TDX_1GPU_SHAPE_IDS
    assert observed == {
        key: SNAPSHOT_TDX_SHAPES[key] for key in RTXPRO_TDX_1GPU_SHAPE_IDS
    }
    # The multi-GPU contract's 24 shapes keep every snapshot value.
    assert _sha256(MULTI_GPU_CONTRACT.read_bytes()) == MULTI_GPU_CONTRACT_SHA256
    multi_gpu = _observed_tdx_shapes(
        load_gpu_platform_profile_contract(MULTI_GPU_CONTRACT)
    )
    assert multi_gpu == SNAPSHOT_TDX_SHAPES


def _cpu_snp_args(**overrides):
    values = dict(
        image="/run/chutes/storage.qcow2",
        pass_gpus=False,
        foreground=False,
        config_volume="/run/chutes/config.qcow2",
        cache_volume=None,
        storage_volume="/run/chutes/scratch.raw",
        ssh_port=10022,
        ssh=False,
        network_type="tap",
        net_iface="vmtap7",
        net_queues=4,
        instance_id="storage-host",
        mem="16G",
        vcpus=4,
        guest_cid=44,
        mac=None,
        tee_type="sev-snp",
        tdx_profile=None,
        snp_cpu_type="EPYC-v4",
        snp_policy="0x30000",
        host_data=None,
        id_block=None,
        id_auth=None,
        kernel="/run/chutes/storage.vmlinuz",
        initrd="/run/chutes/storage.initrd",
        append="root=/dev/mapper/verity-root ro",
        readonly_root=True,
        machine_type=None,
        gpu_assignment=None,
        gpu_profile=None,
        gpu_shape=None,
        gpu_guest_pci_slot=[],
        launch_role="chute",
    )
    values.update(overrides)
    return Namespace(**values)


def test_the_contract_less_cpu_snp_launch_argv_is_byte_identical_to_the_snapshot():
    run = MagicMock(return_value=MagicMock(returncode=0))
    with (
        patch("chutes.guest.__main__.require_qemu_sandbox_support") as probe,
        patch("chutes.guest.__main__.verify_host_qemu_supported") as verify_tdx,
        patch("chutes.guest.__main__._sha256_file") as digest,
        patch("chutes.guest.__main__.subprocess.run", run),
        patch("chutes.guest.__main__.print_vm_status"),
        patch("chutes.guest.__main__.use_numa_topology", return_value=False),
        patch("chutes.guest.__main__.detect_gpu_numa_nodes", return_value=[]),
    ):
        assert guest_main.launch_vm(_cpu_snp_args()) == 0
    argv = [item.replace(str(ROOT), "<REPO>") for item in run.call_args.args[0]]
    # The snapshot argv plus exactly the board (its options and -global lines).
    assert _argv_without_board(argv) == SNAPSHOT_CPU_SNP_ARGV
    assert argv[argv.index("-machine") + 1] == (
        "q35,i8042=off,hpet=off,pit=off,sata=off,smbus=off,vmport=off,"
        "memory-backend=ram0,confidential-guest-support=sev0"
    )
    probe.assert_called_once_with("qemu-system-x86_64")
    verify_tdx.assert_not_called()
    digest.assert_not_called()  # no contract, no digest read


# --- the SEV-SNP vector document (the committed document made active) --------------------


def _flat_shape(count: int, *, profile_id: str = SNP_PROFILE) -> dict:
    shape_id = platform_flat_shape_id(profile_id, count)
    return {
        "shape_id": shape_id,
        "gpu_count": count,
        "vcpus": 14 * count,
        "memory_mib": 114688 * count,
        "scratch_gb": 2048,
        "mmio64_mib": 131072 * count,
        "guest_pci_slot_map": list(platform_flat_guest_pci_slot_map(count)),
        "measurement_name": f"gpu-platform-snp-{VERSION}-{shape_id}",
    }


def _vector_document(counts=COUNTS) -> dict:
    document = copy.deepcopy(json.loads(SNP_PLATFORM_PROFILE_PATH.read_bytes()))
    (profile,) = document["profiles"]
    profile["status"] = "active"
    profile["shapes"] = [_flat_shape(count) for count in counts]
    return document


def _load(document: dict, tmp_path: Path, name: str = "contract.json"):
    path = tmp_path / name
    path.write_bytes(canonical_profile_bytes(document))
    load_gpu_platform_profile_contract.cache_clear()
    try:
        return load_gpu_platform_profile_contract(path)
    finally:
        load_gpu_platform_profile_contract.cache_clear()


def _snp_profile(tmp_path, counts=COUNTS):
    contract = _load(_vector_document(counts), tmp_path)
    return contract, contract.by_id(SNP_PROFILE)


def _snp_kwargs(profile, count: int, **overrides):
    values = dict(
        profile=profile,
        shape_id=platform_flat_shape_id(SNP_PROFILE, count),
        gpu_bdfs=(NODE0_BDFS + NODE1_BDFS)[:count],
        gpu_numa_nodes=([0] * 4 + [1] * 4)[:count],
        expected_guest_pci_slots=list(platform_flat_guest_pci_slot_map(count)),
        machine_type=MACHINE,
        paths=SNP_PATHS,
        identity=IDENTITY,
    )
    values.update(overrides)
    return values


def _values(argv: list[str], flag: str) -> list[str]:
    return [value for key, value in zip(argv, argv[1:]) if key == flag]


# --- the SEV-SNP argv and its refusals ---------------------------------------------------


@pytest.mark.parametrize("count", [1, 2, 8])
def test_the_snp_argv_carries_exactly_the_contract_tokens(tmp_path, count):
    _contract, profile = _snp_profile(tmp_path)
    argv = build_live_platform_gpu_qemu_argv(
        qemu_binary="/usr/bin/qemu-system-x86_64", **_snp_kwargs(profile, count)
    )
    memory = f"{114688 * count}M"
    assert argv[0] == "/usr/bin/qemu-system-x86_64"
    assert _values(argv, "-accel") == ["kvm"]
    assert _values(argv, "-m") == [memory]
    assert _values(argv, "-smp") == [str(14 * count)]  # bare, no sockets topology
    assert _values(argv, "-cpu") == ["EPYC-v4,phys-bits=48"] == [PLATFORM_SNP_QEMU_CPU]
    assert _values(argv, "-object") == [
        SNP_OBJECT,
        f"memory-backend-memfd,id=ram0,size={memory},share=true,prealloc=false",
        "iommufd,id=iommufd0",
    ]
    assert argv[argv.index("-cpu") + 2 : argv.index("-cpu") + 4] == [
        "-object",
        SNP_OBJECT,
    ]
    assert _values(argv, "-machine") == [SNP_MACHINE]
    assert SNP_MACHINE in live_machine_options(MACHINE)
    assert SNP_MACHINE == machine_option(MACHINE, tee="sev-snp", memory_backend="ram0")
    # The board's -global lines right after -machine.
    machine_index = argv.index("-machine")
    assert argv[machine_index + 2 : machine_index + 6] == BOARD_GLOBAL_ARGS
    assert _values(argv, "-bios") == ["/output/OVMF.amdsev.1g.fd"]
    assert "-no-reboot" in argv and "-daemonize" in argv
    devices = _values(argv, "-device")
    assert devices[:4] == [
        "virtio-blk-pci,drive=virtio-disk0,bus=pcie.0,addr=0x2",
        "virtio-net-pci,netdev=n0,mac=52:54:00:12:34:56,mq=on,vectors=10,"
        "mrg_rxbuf=on,romfile=,bus=pcie.0,addr=0x3",
        "virtio-blk-pci,drive=virtio-config,bus=pcie.0,addr=0x4",
        "virtio-blk-pci,drive=virtio-storage,serial=chutes-storage,num-queues=4,"
        "bus=pcie.0,addr=0x5",
    ]
    expected_ports = []
    for index, bdf in enumerate((NODE0_BDFS + NODE1_BDFS)[:count]):
        address = "0x8" if index == 0 else f"0x8.0x{index:x}"
        multifunction = ",multifunction=on" if index == 0 else ""
        expected_ports.extend(
            [
                f"pcie-root-port,port={16 + index},chassis={index + 1},id=rp{index + 1},"
                f"bus=pcie.0{multifunction},addr={address},hotplug=off",
                f"vfio-pci,host={bdf},bus=rp{index + 1},addr=0x0,iommufd=iommufd0",
            ]
        )
    assert devices[4:] == expected_ports
    # The iommufd object precedes the first VFIO endpoint (the TDX assembly order).
    assert argv.index("iommufd,id=iommufd0") < argv.index(expected_ports[1])
    for flag in ("-numa", "-smbios", "-fw_cfg", "-sandbox"):
        assert flag not in argv, flag
    joined = "\n".join(argv)
    for token in ("tdx-guest", "vhost-vsock-pci", "kernel_irqchip", "pxb-pcie"):
        assert token not in joined, token


def test_the_snp_sections_carry_the_seam_and_the_tdx_sections_never_do(tmp_path):
    _contract, profile = _snp_profile(tmp_path)
    sections = build_platform_gpu_qemu_sections(
        **_snp_kwargs(profile, 2), measurement=False
    )
    assert sections["tee_object"] == SNP_OBJECT
    assert sections["numa"] == [] and sections["fw_cfg"] == []
    assert sections["smbios"] == [] and sections["smp"] == "28"
    assert sections["computed_guest_pci_slots"] == ["0000:01:00.0", "0000:02:00.0"]
    assert sections["gpu_device_offset"] == 4
    tdx_profile = load_gpu_platform_profile_contract(RTXPRO_1GPU_CONTRACT).by_id(
        RTXPRO_TDX
    )
    tdx_shape = tdx_profile.shapes[0]
    tdx_sections = build_platform_gpu_qemu_sections(
        profile=tdx_profile,
        shape_id=tdx_shape.shape_id,
        gpu_bdfs=_tdx_bdfs(tdx_shape.gpu_numa_nodes),
        gpu_numa_nodes=list(tdx_shape.gpu_numa_nodes),
        expected_guest_pci_slots=list(tdx_shape.guest_pci_slot_map),
        machine_type=MACHINE,
        paths=TDX_PATHS,
        identity=IDENTITY,
        measurement=False,
    )
    assert "tee_object" not in tdx_sections


def test_computed_slots_shape_and_claims_must_agree(tmp_path):
    _contract, profile = _snp_profile(tmp_path)
    # Claims naming the NUMA/PXB plan for a flat shape.
    with pytest.raises(ValueError, match="expected_guest_pci_slots"):
        build_live_platform_gpu_qemu_argv(
            qemu_binary="/qemu",
            **_snp_kwargs(profile, 1, expected_guest_pci_slots=["0000:81:00.0"]),
        )
    with pytest.raises(ValueError, match="expected_guest_pci_slots"):
        build_live_platform_gpu_qemu_argv(
            qemu_binary="/qemu",
            **_snp_kwargs(
                profile, 2, expected_guest_pci_slots=["0000:02:00.0", "0000:01:00.0"]
            ),
        )
    # A shape whose signed map is not the flat plan (a loader bypass) never launches.
    shape = profile.shape_for_count(2)
    tampered = dataclasses.replace(
        profile,
        shapes=(
            dataclasses.replace(
                shape, guest_pci_slot_map=("0000:01:00.0", "0000:03:00.0")
            ),
        ),
    )
    with pytest.raises(ValueError, match="signed guest PCI slot map"):
        build_live_platform_gpu_qemu_argv(
            qemu_binary="/qemu", **_snp_kwargs(tampered, 2)
        )


def test_a_flat_shape_never_resolves_by_numa_layout(tmp_path):
    _contract, profile = _snp_profile(tmp_path)
    assert profile.tee_type == "sev-snp"
    assert profile.shape_for_count(4).shape_id == "rtxpro6000-snp-8gpu-4gpu-flat"
    with pytest.raises(ValueError, match="resolve by GPU count"):
        profile.shape_for_layout([0])
    with pytest.raises(ValueError, match="never rounded"):
        _snp_profile(tmp_path, counts=(1, 2))[1].shape_for_count(3)
    for count in (0, 9, True):
        with pytest.raises(ValueError, match="1..8"):
            profile.shape_for_count(count)
    tdx_profile = load_gpu_platform_profile_contract(RTXPRO_1GPU_CONTRACT).by_id(
        RTXPRO_TDX
    )
    with pytest.raises(ValueError, match="never by GPU count"):
        tdx_profile.shape_for_count(1)
    # A flat shape under a TDX profile record, or a layout shape under an SEV-SNP one,
    # never reaches the topology builder (the plan form is bound to the document's TEE).
    with pytest.raises(ValueError, match="plan form does not match"):
        build_live_platform_gpu_qemu_argv(
            qemu_binary="/qemu",
            **_snp_kwargs(dataclasses.replace(profile, tee_type="tdx"), 1),
        )


@pytest.mark.parametrize("count", [1, 8])
def test_an_snp_shape_has_a_predictor_only_measurement_shape(tmp_path, count):
    """An SEV-SNP GPU shape's measurement shape serves the platform-table predictor only; its
    memory, SMP, NUMA, devices, fw_cfg and SMBIOS equal the live sections'."""

    _contract, profile = _snp_profile(tmp_path)
    live = build_platform_gpu_qemu_sections(
        **_snp_kwargs(profile, count), measurement=False
    )
    predicted = build_measurement_platform_gpu_qemu_shape(**_snp_kwargs(profile, count))
    memory = f"{114688 * count}M"
    assert predicted["machine"] == machine_option(
        MACHINE, tee="sev-snp", measurement=True, memory_backend="ram0"
    )
    assert predicted["machine"] == SNP_MACHINE.replace(
        ",confidential-guest-support=sev0", ",smm=off"
    )
    assert predicted["cpu"] == PLATFORM_SNP_QEMU_PREDICTOR_CPU
    assert (
        PLATFORM_SNP_QEMU_PREDICTOR_CPU == PLATFORM_SNP_QEMU_CPU + ",guest-phys-bits=48"
    )
    assert (predicted["accel"], live["accel"]) == ("tcg", "kvm")
    assert predicted["objects"] == [
        f"memory-backend-file,id=ram0,size={memory},mem-path=/output/guest-memory,"
        "reserve=off,discard-data=on",
        "iommufd,id=iommufd0",
    ]
    assert "tee_object" not in predicted and live["tee_object"] == SNP_OBJECT
    assert predicted["netdevs"] == ["hubport,id=n0,hubid=0"]
    assert predicted["serial"] == "null"
    assert predicted["globals"] == live["globals"] == BOARD_GLOBALS
    for key in ("memory", "smp", "numa", "devices", "fw_cfg", "smbios"):
        assert predicted[key] == live[key], key
    surrogates = [
        device for device in predicted["acpi_devices"] if device.startswith("pci-")
    ]
    assert len(surrogates) == count
    assert all(
        device.startswith(
            "pci-testdev,membar=131072M,membar-backed=off,x-rtxpro6000se=on,"
        )
        for device in surrogates
    )


def test_the_whole_fabric_builder_refuses_snp():
    whole_fabric = load_gpu_tdx_launch_contract().profiles[0]
    kwargs = dict(
        profile=whole_fabric,
        management_mode="platform",
        gpu_bdfs=[
            f"0000:{index:02x}:00.0" for index in range(1, whole_fabric.gpu_count + 1)
        ],
        gpu_numa_nodes=list(
            whole_fabric.document["topology"]["gpu_numa_nodes"]
            or [0] * whole_fabric.gpu_count
        ),
        paths=TDX_PATHS,
        identity=IDENTITY,
    )
    with pytest.raises(ValueError, match="whole-fabric GPU builder is TDX-only"):
        build_live_gpu_qemu_argv(qemu_binary="/qemu", tee_type="sev-snp", **kwargs)
    with pytest.raises(ValueError, match="whole-fabric GPU builder is TDX-only"):
        build_gpu_qemu_sections(tee_type="sev-snp", measurement=True, **kwargs)
    # On TDX the keyword changes nothing.
    assert build_live_gpu_qemu_argv(
        qemu_binary="/qemu", tee_type="tdx", **kwargs
    ) == build_live_gpu_qemu_argv(qemu_binary="/qemu", **kwargs)


def test_snp_placements_are_never_owner_vms(tmp_path):
    _contract, profile = _snp_profile(tmp_path)
    for paths in (
        dataclasses.replace(SNP_PATHS, owner_vm=True),
        dataclasses.replace(SNP_PATHS, vm_data_volumes=("/run/data.raw",)),
    ):
        with pytest.raises(ValueError, match="never owner VMs"):
            build_live_platform_gpu_qemu_argv(
                qemu_binary="/qemu", **_snp_kwargs(profile, 1, paths=paths)
            )


# --- chutes.guest's SEV-SNP GPU branch ----------------------------------------------------

SNP_QEMU = "/opt/snp/qemu-system-x86_64"
SNP_FIRMWARE = "/opt/snp/OVMF.amdsev.1g.fd"
DIGESTS = {SNP_QEMU: "1" * 64, SNP_FIRMWARE: "2" * 64}


def _snp_gpu_args(count: int = 1, **overrides):
    values = dict(
        tee_type="sev-snp",
        gpu_profile=SNP_PROFILE,
        gpu_shape=platform_flat_shape_id(SNP_PROFILE, count),
        gpu_guest_pci_slot=list(platform_flat_guest_pci_slot_map(count)),
        qemu_binary=SNP_QEMU,
        qemu_sha256=DIGESTS[SNP_QEMU],
        firmware=SNP_FIRMWARE,
        firmware_sha256=DIGESTS[SNP_FIRMWARE],
        machine_type=MACHINE,
    )
    values.update(overrides)
    return _platform_gpu_args(**values)


def _snp_gpu_launch(args, contract, *, count: int = 1, digests=None):
    """launch_vm on an SEV-SNP GPU host with four NUMA nodes, every host read patched."""

    group = {
        "devices": [
            {"bdf": bdf, "numa_node": 2, "pci_device_id": "2bb5"}
            for bdf in (NODE0_BDFS + NODE1_BDFS)[:count]
        ]
    }
    loaded_paths = []

    def loader(path):
        loaded_paths.append(path)
        return contract

    def require_host():
        raise AssertionError("an SEV-SNP GPU launch never requires the NUMA host")

    table = DIGESTS if digests is None else digests
    run = MagicMock(return_value=MagicMock(returncode=0))
    pin = MagicMock()
    with (
        patch(
            "chutes.guest.__main__.load_lease_subset_assignment",
            return_value={"group": group},
        ),
        patch(
            "chutes.guest.gpu_tdx_profiles.load_gpu_platform_profile_contract",
            side_effect=loader,
        ),
        patch(
            "chutes.guest.__main__.require_platform_numa_host", side_effect=require_host
        ),
        patch("chutes.guest.__main__.use_numa_topology", return_value=True),
        patch("chutes.guest.__main__.host_numa_nodes", return_value=[0, 1, 2, 3]),
        patch("chutes.guest.__main__.detect_gpu_numa_nodes", return_value=[2]),
        patch("chutes.guest.__main__.detect_host_mem_gb", return_value=4096),
        patch("chutes.guest.__main__.verify_host_qemu_supported") as verify_tdx,
        patch("chutes.guest.__main__._sha256_file", side_effect=lambda p: table[p]),
        patch("chutes.guest.__main__.subprocess.run", run),
        patch("chutes.guest.__main__.apply_post_launch_tuning", pin),
        patch("chutes.guest.__main__.print_vm_status"),
    ):
        result = guest_main.launch_vm(args)
    verify_tdx.assert_not_called()
    return result, run, pin, loaded_paths


@pytest.mark.parametrize("count", [1, 3])
def test_an_snp_platform_launch_loads_the_snp_document_and_runs_its_contract(
    tmp_path, count
):
    contract, profile = _snp_profile(tmp_path)
    expected = build_live_platform_gpu_qemu_argv(
        qemu_binary=SNP_QEMU,
        profile=profile,
        shape_id=platform_flat_shape_id(SNP_PROFILE, count),
        gpu_bdfs=(NODE0_BDFS + NODE1_BDFS)[:count],
        gpu_numa_nodes=[2] * count,
        expected_guest_pci_slots=list(platform_flat_guest_pci_slot_map(count)),
        machine_type=MACHINE,
        paths=dataclasses.replace(
            SNP_PATHS,
            image="/tmp/fake.img",
            config="/run/config.qcow2",
            scratch="/run/scratch.raw",
            kernel="/run/vmlinuz",
            initrd="/run/initrd",
            cmdline=_platform_gpu_args().append,
            firmware=SNP_FIRMWARE,
        ),
        identity=GpuLaunchIdentity(
            process_name="chutes-td-gpu-test",
            pidfile="/run/chutes/tds/tdx-td-abc123def456.pid",
            logfile="/run/chutes/tds/tdx-guest-td-abc123def456.log",
            guest_cid=3,
            mac=guest_main._derive_mac("abc123def456"),
            tap="vmtap0",
        ),
    )
    args = _snp_gpu_args(count, expected_argv_sha256=_argv_sha256(expected))
    result, run, pin, loaded = _snp_gpu_launch(args, contract, count=count)
    assert result == 0
    # The SEV-SNP document by path, never the TDX file.
    assert loaded == [SNP_PLATFORM_PROFILE_PATH]
    launched = run.call_args.args[0]
    # Flat guest: the numactl interleave over the GPUs' node, no guest NUMA pinning.
    assert launched[:2] == ["numactl", "--interleave=2"]
    assert launched[2:] == expected
    assert launched[2] == SNP_QEMU
    assert _values(launched, "-bios") == [SNP_FIRMWARE]
    assert _values(launched, "-machine") == [SNP_MACHINE]
    pin.assert_not_called()


@pytest.mark.parametrize("which", [SNP_QEMU, SNP_FIRMWARE])
def test_an_snp_gpu_contract_digest_mismatch_refuses_before_qemu(tmp_path, which):
    contract, _profile = _snp_profile(tmp_path)
    digests = {**DIGESTS, which: "f" * 64}
    with pytest.raises(ValueError, match="does not match the measured launch contract"):
        _snp_gpu_launch(_snp_gpu_args(), contract, digests=digests)


def test_the_loaded_document_tee_must_equal_the_tee_type(tmp_path):
    snp_contract, _profile = _snp_profile(tmp_path)
    tdx_contract = _load(
        json.loads(TDX_FIXTURE_CONTRACT.read_bytes()), tmp_path, "tdx.json"
    )
    # A TDX document served for --tee-type sev-snp ...
    with pytest.raises(ValueError, match="is a tdx document, not the sev-snp document"):
        _snp_gpu_launch(_snp_gpu_args(), tdx_contract)
    # ... and an SEV-SNP document for --tee-type tdx are refused before any topology work.
    with pytest.raises(ValueError, match="is a sev-snp document, not the tdx document"):
        with patch(
            "chutes.guest.gpu_tdx_profiles.load_gpu_platform_profile_contract",
            return_value=snp_contract,
        ):
            _platform_launch_with_loader(_platform_gpu_args())


def _platform_launch_with_loader(args):
    """test_guest_main's TDX platform launch without its own loader patch."""

    run = MagicMock(return_value=MagicMock(returncode=0))
    group = {
        "devices": [{"bdf": "0000:17:00.0", "numa_node": 0, "pci_device_id": "2bb5"}]
    }
    with (
        patch(
            "chutes.guest.__main__.load_lease_subset_assignment",
            return_value={"group": group},
        ),
        patch("chutes.guest.__main__.require_platform_numa_host", return_value=[0, 1]),
        patch("chutes.guest.__main__.use_numa_topology", return_value=True),
        patch("chutes.guest.__main__.host_numa_nodes", return_value=[0, 1]),
        patch("chutes.guest.__main__.detect_host_mem_gb", return_value=4096),
        patch("chutes.guest.__main__.verify_host_qemu_supported"),
        patch("chutes.guest.__main__._sha256_file", return_value="2" * 64),
        patch("chutes.guest.__main__.subprocess.run", run),
        patch("chutes.guest.__main__.apply_post_launch_tuning"),
        patch("chutes.guest.__main__.print_vm_status"),
    ):
        return guest_main.launch_vm(args)


def test_a_tdx_shape_refuses_a_four_node_host():
    with pytest.raises(ValueError, match="another NUMA layout"):
        _platform_launch(_platform_gpu_args(), host_nodes=(0, 1, 2, 3))


def test_the_platform_path_never_reads_a_document_firmware_name():
    source = inspect.getsource(guest_main.launch_vm)
    assert '"firmware_filename"' not in source
    # The platform path always runs the role-scoped --firmware; without one it refuses.
    with pytest.raises(ValueError, match="requires the role-scoped firmware contract"):
        _platform_launch(_platform_gpu_args(firmware=None, firmware_sha256=None))


def test_the_path_rule_names_one_document_per_tee():
    assert platform_profile_contract_path("tdx") == PLATFORM_PROFILE_PATH
    assert platform_profile_contract_path("sev-snp") == SNP_PLATFORM_PROFILE_PATH
    assert SNP_PLATFORM_PROFILE_PATH.parent == PLATFORM_PROFILE_PATH.parent
    with pytest.raises(ValueError, match="no GPU platform profile contract"):
        platform_profile_contract_path("snp")


# --- the host loader: the SEV-SNP document and its contract --------------------------------


def test_the_committed_snp_document_loads_inactive_and_canonical():
    raw = SNP_PLATFORM_PROFILE_PATH.read_bytes()
    assert _sha256(raw) == COMMITTED_SNP_DOCUMENT_SHA256
    contract = load_gpu_platform_profile_contract_for_tee("sev-snp")
    assert contract.canonical_bytes == raw
    assert contract.tee_type == "sev-snp" and contract.document["tee_type"] == "sev-snp"
    (profile,) = contract.profiles
    assert (profile.profile_id, profile.status, profile.shapes) == (
        SNP_PROFILE,
        "inactive",
        (),
    )
    assert profile.model == "NVIDIA RTX PRO 6000 Blackwell Server Edition"
    assert profile.gpu_identifier == "rtxpro6000"
    assert profile.candidate_gpu_counts == COUNTS
    assert profile.pcie_only and not profile.fabric_manager_required
    assert (profile.multi_gpu_mode, profile.nvswitch_count) == (None, None)
    assert [entry["profile_id"] for entry in contract.unsupported_profiles] == [
        "b200-8gpu",
        "b300-8gpu",
        "h200-8gpu",
    ]
    reasons = {e["profile_id"]: e["reason"] for e in contract.unsupported_profiles}
    assert reasons == {
        "b200-8gpu": "SEV-SNP nvle is refused",
        "b300-8gpu": "SEV-SNP nvle is refused",
        "h200-8gpu": "SEV-SNP Protected PCIe is refused",
    }
    with pytest.raises(ValueError, match="inactive"):
        contract.by_id(SNP_PROFILE)
    with pytest.raises(ValueError, match="unsupported"):
        contract.by_id("b200-8gpu")
    # The two committed documents' admitted profile ids are disjoint.
    tdx = load_gpu_platform_profile_contract_for_tee("tdx")
    assert not {p.profile_id for p in tdx.profiles} & {SNP_PROFILE}


def test_an_active_snp_document_admits_one_flat_shape_per_count(tmp_path):
    contract, profile = _snp_profile(tmp_path)
    assert contract.tee_type == "sev-snp"
    for shape in profile.shapes:
        assert shape.flat_form
        assert shape.gpu_numa_nodes == () and shape.fw_cfg == ()
        assert shape.guest_pci_slot_map == platform_flat_guest_pci_slot_map(
            shape.gpu_count
        )
        assert shape.shape_id == platform_flat_shape_id(SNP_PROFILE, shape.gpu_count)
        assert shape.measurement_name == f"gpu-platform-snp-{VERSION}-{shape.shape_id}"
    # Odd vCPU counts are admissible: a flat guest has no NUMA split.
    odd = _vector_document(counts=(1,))
    odd["profiles"][0]["shapes"][0]["vcpus"] = 15
    assert _load(odd, tmp_path, "odd.json").profiles[0].shapes[0].vcpus == 15


def _mutated(mutation):
    document = _vector_document(counts=(1, 2))
    mutation(document)
    return document


def _profile0(document):
    return document["profiles"][0]


def _shape0(document):
    return document["profiles"][0]["shapes"][0]


def _other_profile_id(document):
    """A TDX-style profile id (no -snp- marker) with self-consistent flat shapes."""

    profile = _profile0(document)
    profile["profile_id"] = "rtxpro6000-8gpu"
    profile["shapes"] = [
        _flat_shape(count, profile_id="rtxpro6000-8gpu") for count in (1, 2)
    ]


def _nine_gpu_shape(document):
    shape_id = platform_flat_shape_id(SNP_PROFILE, 9)
    _profile0(document).update(
        candidate_gpu_counts=list(range(1, 10)),
        shapes=[
            {
                **_flat_shape(1),
                "shape_id": shape_id,
                "gpu_count": 9,
                "vcpus": 126,
                "mmio64_mib": 131072 * 9,
                "guest_pci_slot_map": [f"0000:{i:02x}:00.0" for i in range(1, 10)],
                "measurement_name": f"gpu-platform-snp-{VERSION}-{shape_id}",
            }
        ],
    )


def _layout_shape(document):
    shape_id = f"{SNP_PROFILE}-1gpu-n0"
    _profile0(document)["shapes"] = [
        {
            **_flat_shape(1),
            "shape_id": shape_id,
            "guest_pci_slot_map": ["0000:81:00.0"],
            "measurement_name": f"gpu-platform-snp-{VERSION}-{shape_id}",
        }
    ]


# name -> (mutation of the two-shape vector document, the refusal it must meet)
SNP_REFUSALS = {
    "protected-pcie fabric keys": (
        lambda d: _profile0(d).update(
            multi_gpu_mode="protected-pcie", nvswitch_count=4
        ),
        "protected-pcie",
    ),
    "nvswitch_count alone": (
        lambda d: _profile0(d).update(nvswitch_count=4),
        "NVSwitch fields exist only",
    ),
    "pcie_only false": (
        lambda d: _profile0(d).update(pcie_only=False, fabric_manager_required=True),
        "nvle",
    ),
    "a host fabric manager": (
        lambda d: _profile0(d).update(fabric_manager_required=True),
        "cannot require a fabric manager",
    ),
    "a tenancy key": (
        lambda d: _profile0(d).update(fabric_tenancy="shared"),
        # fabric_tenancy is a known key: its value check refuses it.
        "fabric_tenancy must be spt or partitioned",
    ),
    "repeated vCPUs": (
        lambda d: _profile0(d)["shapes"][1].update(vcpus=14),
        "pairwise distinct vCPU",
    ),
    "a flat map under a layout id": (
        lambda d: _shape0(d).update(
            shape_id=f"{SNP_PROFILE}-1gpu-n0",
            measurement_name=f"gpu-platform-snp-{VERSION}-{SNP_PROFILE}-1gpu-n0",
        ),
        "not the deterministic NUMA/PXB plan",
    ),
    "a PXB map under a flat id": (
        lambda d: _shape0(d).update(guest_pci_slot_map=["0000:81:00.0"]),
        "not the flat guest plan",
    ),
    "a skipped flat slot": (
        lambda d: _shape0(d).update(guest_pci_slot_map=["0000:02:00.0"]),
        "not the flat guest plan",
    ),
    "a flat id of another profile": (
        lambda d: _shape0(d).update(
            shape_id="rtxpro6000-snp-other-1gpu-flat",
            measurement_name=(
                f"gpu-platform-snp-{VERSION}-rtxpro6000-snp-other-1gpu-flat"
            ),
        ),
        "not the deterministic NUMA/PXB plan",
    ),
    "a TDX measurement name": (
        lambda d: _shape0(d).update(
            measurement_name=f"gpu-platform-tdx-{VERSION}-{SNP_PROFILE}-1gpu-flat"
        ),
        "measurement_name is not the platform identity",
    ),
    "a name of another shape": (
        lambda d: _shape0(d).update(
            measurement_name=f"gpu-platform-snp-{VERSION}-{SNP_PROFILE}-2gpu-flat"
        ),
        "measurement_name is not the platform identity",
    ),
    "fw_cfg present": (
        lambda d: _shape0(d).update(
            fw_cfg=["name=opt/ovmf/X-PciMmio64Mb1,string=131072"]
        ),
        "must contain exactly",
    ),
    "a TDX profile id": (_other_profile_id, "-snp- marker"),
    "a PXB layout shape": (_layout_shape, "only flat-form shapes"),
    "a nine-GPU flat shape": (_nine_gpu_shape, "not the flat guest plan"),
    "an explicit tdx tee_type": (
        lambda d: d.update(tee_type="tdx"),
        "tee_type must be sev-snp",
    ),
}


@pytest.mark.parametrize("name", sorted(SNP_REFUSALS))
def test_the_snp_document_refuses_off_contract_content(tmp_path, name):
    mutation, message = SNP_REFUSALS[name]
    with pytest.raises(ValueError, match=message):
        _load(_mutated(mutation), tmp_path)


def test_the_tdx_document_refuses_snp_content(tmp_path):
    tdx = json.loads(TDX_FIXTURE_CONTRACT.read_bytes())
    assert _load(tdx, tmp_path, "fixture.json").tee_type == "tdx"
    # tee_type inside the TDX document: explicit "tdx" is non-canonical, and "sev-snp"
    # turns it into an SEV-SNP document its TDX profiles cannot satisfy.
    for value in ("tdx", "sev-snp"):
        mutated = {**copy.deepcopy(tdx), "tee_type": value}
        with pytest.raises(ValueError):
            _load(mutated, tmp_path, f"tee-{value}.json")
    # A flat-form shape in a TDX document (the twin of the PXB map in an SNP document).
    flat = copy.deepcopy(tdx)
    profile = next(p for p in flat["profiles"] if p["profile_id"] == "rtxpro6000-8gpu")
    shape_id = platform_flat_shape_id("rtxpro6000-8gpu", 1)
    profile["shapes"] = [
        {
            **profile["shapes"][0],
            "shape_id": shape_id,
            "guest_pci_slot_map": ["0000:01:00.0"],
            "measurement_name": f"gpu-platform-tdx-1.12.0-{shape_id}",
        }
    ]
    with pytest.raises(ValueError, match="only flat-form shapes"):
        _load(flat, tmp_path, "tdx-flat.json")
    # An SNP-marked profile id in a TDX document.
    marked = copy.deepcopy(tdx)
    inactive = next(p for p in marked["profiles"] if p["status"] == "inactive")
    inactive["profile_id"] = "zz-snp-8gpu"
    with pytest.raises(ValueError, match="-snp- marker"):
        _load(marked, tmp_path, "tdx-marked.json")


def test_the_plan_form_rule_decides_by_the_exact_flat_id():
    flat_id = platform_flat_shape_id(SNP_PROFILE, 2)
    assert flat_id == "rtxpro6000-snp-8gpu-2gpu-flat"
    assert platform_flat_guest_pci_slot_map(2) == ("0000:01:00.0", "0000:02:00.0")
    assert (
        platform_shape_plan_form(
            SNP_PROFILE, 2, flat_id, ["0000:01:00.0", "0000:02:00.0"]
        )
        is None
    )
    layout_id = f"{SNP_PROFILE}-2gpu-n01"
    assert platform_shape_plan_form(
        SNP_PROFILE, 2, layout_id, ["0000:81:00.0", "0000:a1:00.0"]
    ) == (0, 1)
    # A flat map under a layout id keeps the NUMA/PXB decode message ...
    with pytest.raises(ValueError, match="is outside the expander plan"):
        platform_shape_plan_form(
            SNP_PROFILE, 2, layout_id, ["0000:01:00.0", "0000:02:00.0"]
        )
    # ... and a PXB map under a flat id is not the flat plan.
    with pytest.raises(ValueError, match="not the flat guest plan"):
        platform_shape_plan_form(
            SNP_PROFILE, 2, flat_id, ["0000:81:00.0", "0000:a1:00.0"]
        )
    with pytest.raises(ValueError, match="1..8"):
        platform_flat_guest_pci_slot_map(9)


# --- the golden SEV-SNP argv lock ----------------------------------------------------------


def _golden() -> dict:
    if not GOLDEN.is_file():
        pytest.fail(
            f"missing {GOLDEN.relative_to(ROOT)}: run {PRODUCER.relative_to(ROOT)} by "
            "hand (the suite never generates it)"
        )
    return json.loads(GOLDEN.read_bytes())


def test_snp_argv_golden(tmp_path):
    golden = _golden()
    assert golden["schema"] == "chutes.gpu-snp-platform-argv-golden.v1"
    assert (ROOT / golden["producer"]) == PRODUCER and PRODUCER.is_file()
    # The golden's vector document is the committed SEV-SNP document made active.
    assert golden["document"] == _vector_document()
    raw = canonical_profile_bytes(golden["document"])
    assert _sha256(raw) == golden["document_sha256"]
    contract = _load(golden["document"], tmp_path, "golden.json")
    (profile,) = contract.profiles
    inputs = golden["inputs"]
    assert set(golden["shapes"]) == {
        platform_flat_shape_id(SNP_PROFILE, count) for count in COUNTS
    }
    for shape in profile.shapes:
        count = shape.gpu_count
        argv = build_live_platform_gpu_qemu_argv(
            qemu_binary=inputs["qemu_binary"],
            profile=profile,
            shape_id=shape.shape_id,
            gpu_bdfs=list(inputs["host_bdfs"][:count]),
            gpu_numa_nodes=list(inputs["host_numa_nodes"][:count]),
            expected_guest_pci_slots=list(shape.guest_pci_slot_map),
            machine_type=inputs["machine_type"],
            paths=GpuLaunchPaths(**inputs["paths"]),
            identity=GpuLaunchIdentity(**inputs["identity"]),
        )
        entry = golden["shapes"][shape.shape_id]
        assert argv == entry["argv"], (
            f"stale {GOLDEN.relative_to(ROOT)} for {shape.shape_id}: rerun "
            f"{PRODUCER.relative_to(ROOT)} only for an intended argv change"
        )
        assert _argv_sha256(argv) == entry["argv_sha256"]
