import json
from pathlib import Path

import pytest
from chutes.guest.gpu_tdx_profiles import PROFILE_PATH as GPU_PROFILE_PATH
from chutes.guest.gpu_tdx_profiles import load_gpu_tdx_launch_contract
from chutes.guest.tdx_profiles import (
    HOST_RELEASE_CONTRACT_PATHS,
    IMAGE_VERSION_RE,
    PROFILE_PATH,
    SUPPORTED_QEMU_BY_OS,
    contract_ubuntu_release,
    load_tdx_launch_contract,
    load_tdx_launch_contract_for_release,
    parse_memory_mib,
)
from types import SimpleNamespace


def test_committed_tdx_launch_contract_is_canonical_and_complete():
    contract = load_tdx_launch_contract()

    assert contract.machine_type == "pc-q35-10.2"
    assert contract.qemu_package_version == "1:10.2.1+ds-1ubuntu3.4+chutes2"
    assert len(contract.profiles) == 16
    assert contract.profiles[0].profile_id == "1vcpu-8g"
    assert contract.profiles[-1].profile_id == "8vcpu-64g"
    assert contract.digest_sha256
    assert (
        contract.digest_sha256
        == "08217208a8b96b58b4b0afc627a1cbca47a3c069277ed282c4db59cec19f6189"
    )

    document = json.loads(PROFILE_PATH.read_text())
    canonical = (
        json.dumps(
            document,
            allow_nan=False,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        )
        + "\n"
    )
    assert contract.canonical_bytes == canonical.encode("ascii")


def test_cpu_storage_contract_is_the_2604_release_contract():
    # The default CPU/storage contract is the 26.04 release contract.
    contract = load_tdx_launch_contract_for_release("26.04")
    assert contract is load_tdx_launch_contract()
    assert contract.ubuntu_release == "26.04"
    assert HOST_RELEASE_CONTRACT_PATHS["26.04"] == PROFILE_PATH
    assert SUPPORTED_QEMU_BY_OS == {"25.10": "10.1.0", "26.04": "10.2.1"}


def test_2604_release_contract_repins_only_the_qemu_identity():
    base = load_tdx_launch_contract_for_release("25.10")
    contract = load_tdx_launch_contract_for_release("26.04")

    assert contract.ubuntu_release == "26.04"
    assert contract.machine_type == "pc-q35-10.2"
    assert contract.qemu_package_version == "1:10.2.1+ds-1ubuntu3.4+chutes2"
    assert contract.qemu_binary_sha256 == (
        "6136264dbcdab882eb0cc04862507f1ffafb19853a9ce332ac6a9825c56f22d1"
    )
    assert contract.digest_sha256 == (
        "08217208a8b96b58b4b0afc627a1cbca47a3c069277ed282c4db59cec19f6189"
    )
    assert contract.digest_sha256 != base.digest_sha256
    # Everything but the QEMU identity is the CPU/storage contract.
    assert contract.profiles == base.profiles
    assert contract.qemu_package == base.qemu_package
    assert contract.cpu == base.cpu
    assert contract.predictor_cpu == base.predictor_cpu
    assert contract.smbios_type4 == base.smbios_type4
    document = json.loads(HOST_RELEASE_CONTRACT_PATHS["26.04"].read_text())
    base_document = json.loads(HOST_RELEASE_CONTRACT_PATHS["25.10"].read_text())
    assert {k: v for k, v in document.items() if k != "qemu"} == {
        k: v for k, v in base_document.items() if k != "qemu"
    }
    assert {
        key
        for key in document["qemu"]
        if document["qemu"][key] != base_document["qemu"][key]
    } == {"package_version", "binary_sha256", "machine_type"}


def test_release_contract_loader_rejects_unknown_releases():
    with pytest.raises(ValueError, match="no TDX launch contract for host release"):
        load_tdx_launch_contract_for_release("24.04")


def test_the_2510_sibling_keeps_its_identity():
    # The 25.10 sibling keeps its own QEMU identity and digest.
    contract = load_tdx_launch_contract_for_release("25.10")
    assert contract.digest_sha256 == (
        "474d239383d86326d2f82a976dd5f2bf6ef7be580773e226ff9a8ab446cc2e57"
    )
    assert contract.machine_type == "pc-q35-10.1"


@pytest.mark.parametrize(
    ("version", "expected"),
    [
        ("1:10.1.0+ds-5ubuntu2.7", "25.10"),
        ("1:10.2.1+ds-1ubuntu3.4+chutes2", "26.04"),
        ("1:10.2.1+ds-1ubuntu4", "26.04"),
    ],
)
def test_contract_release_follows_the_qemu_upstream_version(version, expected):
    assert (
        contract_ubuntu_release(SimpleNamespace(qemu_package_version=version))
        == expected
    )


@pytest.mark.parametrize(
    ("version", "match"),
    [
        ("1:9.2.1+ds-1ubuntu4", "not one supported Ubuntu release"),
        ("latest", "not a Debian version"),
    ],
)
def test_contract_release_rejects_unsupported_qemu_builds(version, match):
    with pytest.raises(ValueError, match=match):
        contract_ubuntu_release(SimpleNamespace(qemu_package_version=version))


def _sibling(tmp_path, mutate):
    document = json.loads(HOST_RELEASE_CONTRACT_PATHS["26.04"].read_text())
    mutate(document)
    path = tmp_path / "tdx-launch-profiles.26.04.json"
    path.write_text(json.dumps(document))
    return path


def _drop_shape(document):
    document["profiles"].pop()


def _change_cpu(document):
    document["qemu"]["cpu"] = "host"


def _repin_to_2510(document):
    document["qemu"]["package_version"] = "1:10.1.0+ds-5ubuntu2.7"


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (_drop_shape, "beyond the QEMU package version"),
        (_change_cpu, "beyond the QEMU package version"),
        (_repin_to_2510, "pins the QEMU build of Ubuntu 25.10"),
    ],
)
def test_release_sibling_may_only_repin_the_qemu_identity(tmp_path, mutate, match):
    path = _sibling(tmp_path, mutate)
    load_tdx_launch_contract.cache_clear()
    try:
        with pytest.raises(ValueError, match=match):
            load_tdx_launch_contract_for_release("26.04", path)
    finally:
        load_tdx_launch_contract.cache_clear()


@pytest.mark.parametrize(
    ("requested_vcpus", "requested_memory", "expected"),
    [
        (1, "1G", "1vcpu-8g"),
        (1, "9G", "1vcpu-16g"),
        (2, "32G", "2vcpu-32g"),
        (3, "17G", "4vcpu-32g"),
        (8, "33G", "8vcpu-64g"),
    ],
)
def test_profile_selection_rounds_up_both_dimensions(
    requested_vcpus, requested_memory, expected
):
    contract = load_tdx_launch_contract()

    profile = contract.select(
        requested_vcpus=requested_vcpus,
        requested_memory_mib=parse_memory_mib(requested_memory),
    )

    assert profile.profile_id == expected


def test_profile_selection_rejects_unserviceable_shape():
    contract = load_tdx_launch_contract()

    with pytest.raises(ValueError, match="no approved TDX launch profile"):
        contract.select(requested_vcpus=9, requested_memory_mib=8192)

    with pytest.raises(ValueError, match="no approved TDX launch profile"):
        contract.select(requested_vcpus=8, requested_memory_mib=65537)


def test_contract_rejects_duplicate_shape(tmp_path):
    document = json.loads(PROFILE_PATH.read_text())
    document["profiles"].append(dict(document["profiles"][-1]))
    path = tmp_path / "profiles.json"
    path.write_text(json.dumps(document))

    load_tdx_launch_contract.cache_clear()
    try:
        with pytest.raises(ValueError, match="duplicates an approved launch shape"):
            load_tdx_launch_contract(Path(path))
    finally:
        load_tdx_launch_contract.cache_clear()


def test_measurement_name_binds_memory_profile():
    contract = load_tdx_launch_contract()

    assert (
        contract.measurement_name(
            role="storage",
            version="1.9.0",
            profile_id="2vcpu-16g",
        )
        == "storage-baremetal-tdx-1.9.0-2vcpu-16g"
    )


def test_gpu_launch_contract_is_canonical_whole_fabric_only():
    contract = load_gpu_tdx_launch_contract()

    assert [profile.profile_id for profile in contract.profiles] == [
        "b200-8gpu",
        "b200-xeon6-8gpu-qemu10-2-numa",
        "b200-xeon6-8gpu-qemu10-1-flat",
    ]
    assert all(profile.gpu_count == 8 for profile in contract.profiles)
    assert contract.by_id("b200-8gpu").vcpus == 176
    assert contract.by_id("b200-xeon6-8gpu-qemu10-1-flat").vcpus == 272
    assert (
        contract.by_id("b200-xeon6-8gpu-qemu10-1-flat").document["topology"]["kind"]
        == "flat"
    )
    assert (
        contract.by_id("b200-xeon6-8gpu-qemu10-2-numa").document["topology"]["kind"]
        == "numa-pxb"
    )
    assert [profile.profile_id for profile in contract.unsupported_profiles] == [
        "b300-8gpu"
    ]
    with pytest.raises(ValueError, match="uncharacterized"):
        contract.by_id("b300-8gpu")
    assert contract.management_modes == ("platform", "miner")
    assert contract.canonical_bytes == (
        json.dumps(
            json.loads(GPU_PROFILE_PATH.read_text()),
            allow_nan=False,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("ascii")
        + b"\n"
    )

    with pytest.raises(ValueError, match="partial group"):
        contract.by_id("b200-8gpu").require_whole_fabric(4)


@pytest.mark.parametrize(
    "mutation",
    ["missing", "unknown", "partial", "boolean-version", "boolean-groups"],
)
def test_gpu_launch_contract_rejects_noncanonical_profiles(tmp_path, mutation):
    document = json.loads(GPU_PROFILE_PATH.read_text())
    if mutation == "missing":
        del document["profiles"][0]["policy"]
    elif mutation == "unknown":
        document["profiles"][0]["legacy"] = True
    elif mutation == "partial":
        document["profiles"][0]["allocation"]["devices_per_group"] = 4
    elif mutation == "boolean-version":
        document["version"] = True
    else:
        document["profiles"][0]["allocation"]["groups"] = True
    path = tmp_path / "gpu-profiles.json"
    path.write_text(json.dumps(document))

    load_gpu_tdx_launch_contract.cache_clear()
    try:
        with pytest.raises(ValueError):
            load_gpu_tdx_launch_contract(path)
    finally:
        load_gpu_tdx_launch_contract.cache_clear()


# A release label of the form the *-vms inventories set as vm_version (inventory.cpu-vms.yml).
SITE_RELEASE_LABEL = "1.14.0+vms1"


def _provenance_version_re():
    import importlib.util

    path = (
        Path(__file__).resolve().parents[2]
        / "guest-tools/scripts/guest-image-provenance.py"
    )
    spec = importlib.util.spec_from_file_location("_gip_tdx_profiles_version", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module.VERSION_RE


def test_tdx_row_names_take_a_site_release_label():
    """The bare-metal TDX predictor names every row through measurement_name, whose version
    grammar is the signed provenance's (guest-image-provenance VERSION_RE, pinned equal): the cpu
    and storage rows of every profile take a label such as 1.14.0+vms1, an X.Y.Z works, and a
    version outside the grammar is refused."""
    assert IMAGE_VERSION_RE.pattern == _provenance_version_re().pattern.strip("^$")
    contract = load_tdx_launch_contract()
    assert contract.profiles
    for role in ("cpu", "storage"):
        for profile in contract.profiles:
            for version in (SITE_RELEASE_LABEL, "1.14.0"):
                assert (
                    contract.measurement_name(
                        role=role, version=version, profile_id=profile.profile_id
                    )
                    == f"{role}-baremetal-tdx-{version}-{profile.profile_id}"
                )
    for version in ("", "+vms1", "1.14.0 vms1", "1.14.0/vms1", "1" * 129, None):
        with pytest.raises(ValueError, match="not a provenance image version"):
            contract.measurement_name(
                role="cpu", version=version, profile_id=contract.profiles[0].profile_id
            )
