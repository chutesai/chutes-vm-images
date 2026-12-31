"""Exact whole-fabric discovery, passthrough, and reset contracts."""

import base64
import hashlib
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from chutes.guest import passthrough, vfio
from chutes.guest.gpu.allocation import (
    GpuAllocationFailure,
    _attestation_certificate_identities,
    assigned_group_process_owners,
    assigned_group_qemu_absent,
    assignment_document,
    canonical_sha256,
    reset_assigned_group,
    validate_assignment,
    validate_group,
)

UUIDS = [f"GPU-00000000-0000-0000-0000-{index:012x}" for index in range(1, 9)]
BDFS = [f"0000:{index:02x}:00.0" for index in range(1, 9)]


def _group(profile_id="b200-8gpu", model="B200"):
    devices = [
        {
            "bdf": bdf,
            "uuid": uuid,
            "gpu_identifier": "b200",
            "model": "NVIDIA B200",
            "vram_mib": 196608,
            "pci_vendor_id": "10de",
            "pci_device_id": "2901",
            "iommu_group": index,
            "iommu_members": [bdf],
            "reset_domain": "sbr:0000:00:01.0",
            "reset_members": list(BDFS),
            "numa_node": 0 if index <= 4 else 1,
            "original_driver": "nvidia",
            "attestation_certificate_sha256": f"{index:064x}",
        }
        for index, (bdf, uuid) in enumerate(zip(BDFS, UUIDS, strict=True), start=1)
    ]
    fabric_identity = {"gpu_uuids": sorted(UUIDS), "nvswitch_bdfs": []}
    group = {
        "reported_profile_id": profile_id,
        "model": model,
        "host_numa_nodes": 2,
        "devices": devices,
        "nvswitches": [],
        "infiniband_devices": [],
        "nvlink_edges": [
            {
                "source_uuid": source,
                "target_uuid": target,
                "link_count": 18,
            }
            for index, source in enumerate(sorted(UUIDS))
            for target in sorted(UUIDS)[index + 1 :]
        ],
        "fabrics": [
            {
                "fabric_id": canonical_sha256(fabric_identity),
                **fabric_identity,
            }
        ],
    }
    group["topology_fingerprint"] = canonical_sha256(group)
    return group


def test_canonical_group_fingerprint_binds_exact_topology():
    group = validate_group(_group())
    assert group["topology_fingerprint"] == canonical_sha256(
        {key: value for key, value in group.items() if key != "topology_fingerprint"}
    )


def test_real_evidence_shape_binds_nvml_uuid_to_certificate_identity():
    certificate_one = base64.b64encode(b"device-certificate-one").decode()
    certificate_two = base64.b64encode(b"device-certificate-two").decode()

    def runner(command, **_kwargs):
        if command[0] == "nvidia-smi":
            return SimpleNamespace(
                returncode=0,
                stdout=(
                    "0, 0000:01:00.0, "
                    "GPU-00000000-0000-0000-0000-000000000001, "
                    "NVIDIA B200, 196608\n"
                    "1, 0000:02:00.0, "
                    "GPU-00000000-0000-0000-0000-000000000002, "
                    "NVIDIA B200, 196608\n"
                ),
                stderr="",
            )
        return SimpleNamespace(
            returncode=0,
            stdout=(
                "tool log\n"
                f'[{{"certificate":"{certificate_one}","evidence":"ZTE=",'
                '"arch":"BLACKWELL"},'
                f'{{"certificate":"{certificate_two}","evidence":"ZTI=",'
                '"arch":"BLACKWELL"}]\n'
            ),
            stderr="",
        )

    identities = _attestation_certificate_identities(runner=runner)
    assert identities == {
        "GPU-00000000-0000-0000-0000-000000000001": hashlib.sha256(
            b"device-certificate-one"
        ).hexdigest(),
        "GPU-00000000-0000-0000-0000-000000000002": hashlib.sha256(
            b"device-certificate-two"
        ).hexdigest(),
    }
    changed = _group()
    changed["devices"][0]["iommu_group"] = 999
    with pytest.raises(GpuAllocationFailure, match="fingerprint"):
        validate_group(changed)


def test_assignment_rejects_uncharacterized_b300():
    group = _group("b300-8gpu", "B300")
    group["devices"] = [
        {
            **item,
            "gpu_identifier": "b300",
            "model": "NVIDIA B300",
            "vram_mib": 294912,
            "pci_device_id": "3182",
        }
        for item in group["devices"]
    ]
    group["topology_fingerprint"] = canonical_sha256(
        {key: value for key, value in group.items() if key != "topology_fingerprint"}
    )
    document = assignment_document(_group())
    document["group"] = group
    with pytest.raises(GpuAllocationFailure, match="uncharacterized"):
        validate_assignment(document)


def test_whole_fabric_rejects_disconnected_or_degraded_edges():
    disconnected = _group()
    disconnected["nvlink_edges"].pop()
    disconnected["topology_fingerprint"] = canonical_sha256(
        {
            key: value
            for key, value in disconnected.items()
            if key != "topology_fingerprint"
        }
    )
    with pytest.raises(GpuAllocationFailure, match="incomplete"):
        validate_group(disconnected)

    degraded = _group()
    degraded["nvlink_edges"][0]["link_count"] = 1
    degraded["topology_fingerprint"] = canonical_sha256(
        {key: value for key, value in degraded.items() if key != "topology_fingerprint"}
    )
    document = {
        **assignment_document(_group()),
        "group": degraded,
    }
    with pytest.raises(GpuAllocationFailure, match="signed profile"):
        validate_assignment(document)

    arbitrary_fabric = _group()
    arbitrary_fabric["fabrics"][0]["fabric_id"] = "f" * 64
    arbitrary_fabric["topology_fingerprint"] = canonical_sha256(
        {
            key: value
            for key, value in arbitrary_fabric.items()
            if key != "topology_fingerprint"
        }
    )
    with pytest.raises(GpuAllocationFailure, match="fabric"):
        validate_group(arbitrary_fabric)


def test_iommu_and_reset_domains_reject_unassigned_functions():
    group = _group()
    group["devices"][0]["iommu_members"].append("0000:ff:00.0")
    group["devices"][0]["iommu_members"].sort()
    group["topology_fingerprint"] = canonical_sha256(
        {key: value for key, value in group.items() if key != "topology_fingerprint"}
    )
    with pytest.raises(GpuAllocationFailure, match="unassigned"):
        validate_group(group)

    contradictory = _group()
    contradictory["devices"][1]["iommu_group"] = contradictory["devices"][0][
        "iommu_group"
    ]
    contradictory["topology_fingerprint"] = canonical_sha256(
        {
            key: value
            for key, value in contradictory.items()
            if key != "topology_fingerprint"
        }
    )
    with pytest.raises(GpuAllocationFailure, match="contradictory"):
        validate_group(contradictory)


def test_passthrough_uses_only_explicit_assigned_group():
    assignment = assignment_document(_group())
    prepared = {}
    topology = {}

    def capture_prepare(gpus, switches, ib_devices, profile, reset_domains):
        prepared.update(
            gpus=list(gpus),
            switches=list(switches),
            ib=list(ib_devices),
            profile=profile.name,
            reset_domains=dict(reset_domains),
        )

    def capture_topology(command, gpus, switches, ib_devices, profile):
        topology.update(
            gpus=list(gpus),
            switches=list(switches),
            ib=list(ib_devices),
            profile=profile.name,
        )

    command = []
    with (
        patch(
            "chutes.guest.passthrough.verify_current_group",
            return_value=assignment["group"],
        ),
        patch("chutes.guest.passthrough._prepare_devices", capture_prepare),
        patch("chutes.guest.passthrough._build_pci_topology", capture_topology),
        patch("chutes.guest.passthrough.use_numa_topology", return_value=True),
    ):
        result = passthrough.setup_passthrough(command, assignment)

    assert prepared["gpus"] == BDFS
    assert prepared["switches"] == []
    assert prepared["ib"] == []
    assert topology == {
        "gpus": BDFS,
        "switches": [],
        "ib": [],
        "profile": "B200",
    }
    assert command == ["-object", "iommufd,id=iommufd0"]
    assert result["topology_fingerprint"] == assignment["group"]["topology_fingerprint"]


def test_reset_is_group_scoped_and_has_no_global_rescan(tmp_path, monkeypatch):
    """The reset group is parked on vfio-pci (every override written ``vfio-pci``, never cleared
    for a reprobe to the host driver) and its identity is proven without NVML."""

    assignment = assignment_document(_group())
    for bdf in BDFS:
        (tmp_path / bdf).mkdir()
    boot_id = tmp_path / "boot_id"
    boot_id.write_text("6F1C3E0A-5D2B-4C1E-9A7F-0B8D2E4F6A13\n")
    commands = []

    def runner(command, **_kwargs):
        commands.append(command)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("chutes.guest.gpu.allocation.time.sleep", lambda _value: None)
    with (
        patch("chutes.guest.vfio.pci_operations_wedged", return_value=False),
        patch("chutes.guest.vfio.unbind_stale_vfio_devices", return_value=0),
        patch("chutes.guest.vfio.wait_pci_operations_idle", return_value=True),
        patch("chutes.guest.vfio._sysfs_write", return_value=True) as write,
        patch("chutes.guest.vfio._get_bound_driver", return_value="vfio-pci"),
        patch(
            "chutes.guest.gpu.allocation.verify_current_group",
            side_effect=AssertionError("the whole-fabric reset must not run NVML discovery"),
        ),
        patch(
            "chutes.guest.gpu.allocation.observe_assigned_group",
            return_value=assignment["group"],
        ),
    ):
        result = reset_assigned_group(
            assignment,
            qemu_absent=True,
            sysfs_root=tmp_path,
            runner=runner,
            boot_id_path=boot_id,
        )

    reset_commands = [item for item in commands if "nvidia-gpu-tools" in " ".join(item)]
    assert len(reset_commands) == 1
    assert reset_commands[0][-1] == f"--gpu-bdf={BDFS[0]}"
    assert commands.index(reset_commands[0]) < commands.index(["modprobe", "vfio-pci"])
    assert all("/sys/bus/pci/rescan" not in " ".join(item) for item in commands)
    overrides = [
        call.args[1]
        for call in write.call_args_list
        if call.args[0].endswith("/driver_override")
    ]
    assert overrides == ["vfio-pci"] * len(BDFS)
    probed = [
        call.args[1]
        for call in write.call_args_list
        if call.args[0] == "/sys/bus/pci/drivers_probe"
    ]
    assert probed == BDFS
    assert result["gpu_bdfs"] == BDFS
    assert result["original_drivers_restored"] is True
    assert result["evidence"] == {
        "reset_domains": ["sbr:0000:00:01.0"],
        "profile_id": "b200-8gpu",
        "restore_target": "vfio-pci",
        "parked_until_reboot": True,
        "host_boot_id": "6f1c3e0a-5d2b-4c1e-9a7f-0b8d2e4f6a13",
    }


def test_reset_refuses_without_exact_qemu_absence():
    with pytest.raises(GpuAllocationFailure, match="absence"):
        reset_assigned_group(assignment_document(_group()), qemu_absent=False)


def test_reset_rechecks_live_topology_before_any_unbind():
    assignment = assignment_document(_group())
    changed = {
        **assignment["group"],
        "topology_fingerprint": "f" * 64,
    }
    with (
        patch(
            "chutes.guest.gpu.allocation.observe_assigned_group",
            return_value=changed,
        ),
        patch("chutes.guest.vfio.unbind_stale_vfio_devices") as unbind,
        pytest.raises(GpuAllocationFailure, match="changed"),
    ):
        reset_assigned_group(assignment, qemu_absent=True)
    unbind.assert_not_called()


def test_sysfs_write_rejects_nonzero_command_status():
    with patch(
        "chutes.guest.vfio.subprocess.run",
        return_value=SimpleNamespace(returncode=1),
    ):
        assert vfio._sysfs_write("/sys/fake", "1") is False


def test_qemu_absence_scan_rejects_only_assigned_vfio_devices(tmp_path):
    assignment = assignment_document(_group())
    process = tmp_path / "123"
    process.mkdir()
    (process / "cmdline").write_bytes(
        b"qemu-system-x86_64\0-device\0" + f"vfio-pci,host={BDFS[0]}".encode() + b"\0"
    )
    assert not assigned_group_qemu_absent(assignment, proc_root=tmp_path)
    (process / "cmdline").write_bytes(
        b"qemu-system-x86_64\0-device\0vfio-pci,host=0000:ff:00.0\0"
    )
    assert assigned_group_qemu_absent(assignment, proc_root=tmp_path)

    # A bare /dev/iommu fd is corroborating metadata, never an ownership
    # reason: another lease's iommufd-mode QEMU neither blocks nor is killed
    # by an unrelated teardown.
    owner = tmp_path / "456"
    (owner / "fd").mkdir(parents=True)
    (owner / "cmdline").write_bytes(b"other-process\0")
    (owner / "fd" / "3").symlink_to("/dev/iommu")
    assert assigned_group_process_owners(assignment, proc_root=tmp_path) == []
    assert assigned_group_qemu_absent(assignment, proc_root=tmp_path)

    sysfs = tmp_path / "sysfs"
    vfio_dev = sysfs / BDFS[0] / "vfio-dev"
    vfio_dev.mkdir(parents=True)
    (vfio_dev / "vfio7").mkdir()
    (owner / "fd" / "4").symlink_to("/dev/vfio/devices/vfio7")
    owners = assigned_group_process_owners(
        assignment, proc_root=tmp_path, sysfs_root=sysfs
    )
    assert [item["pid"] for item in owners] == ["456"]
    assert owners[0]["reasons"] == [f"vfio_cdev:{BDFS[0]}"]
    assert owners[0]["matched_cdevs"] == ["/dev/vfio/devices/vfio7"]
    assert owners[0]["matched_bdfs"] == [BDFS[0]]
    assert owners[0]["iommufd"] is True


def test_lease_reset_runs_no_sbr_behind_an_unbind_still_waiting_for_the_td(
    tmp_path, monkeypatch
):
    """The driver link goes before vfio-pci waits for the device's last user, so a timed-out
    unbind of a device an exiting TD still holds reads "unbound". The late grace waits for the
    writer instead and the reset then fails closed: no nvidia-gpu-tools behind the held device
    lock, where it would block until the TD is gone."""

    from chutes.guest.gpu import allocation

    device = {
        "bdf": "0000:19:00.0",
        "reset_domain": "sbr:0000:17:01.0",
        "iommu_group": 7,
        "upstream_bridge": "0000:17:01.0",
        "original_driver": "vfio-pci",
    }
    subset = {"group": {"devices": [device], "nvswitches": [], "ancillary_devices": []}}
    writer = {"in_flight": False}
    clock = {"now": 0.0}

    def unbind(bdfs, **_kwargs):
        # The per-device window expired; the write still blocks in the kernel.
        writer["in_flight"] = True
        return len(bdfs)

    def advance(seconds):
        clock["now"] += seconds

    task = "S bash -c echo 0000:19:00.0 > /sys/bus/pci/drivers/vfio-pci/unbind"
    commands = []
    monkeypatch.setattr(vfio, "unbind_stale_vfio_devices", unbind)
    monkeypatch.setattr(vfio, "_get_bound_driver", lambda _bdf: None)
    monkeypatch.setattr(
        vfio, "in_flight_pci_tasks", lambda _devices: [task] if writer["in_flight"] else []
    )
    monkeypatch.setattr(vfio.time, "time", lambda: clock["now"])
    monkeypatch.setattr(vfio.time, "sleep", advance)
    monkeypatch.setattr(allocation.time, "monotonic", lambda: clock["now"])
    monkeypatch.setattr(allocation.time, "sleep", advance)

    with pytest.raises(GpuAllocationFailure) as failure:
        allocation._reset_planned_lease_subset(
            subset,
            plan=["--reset-with-sbr", "--reset-after-ppcie-mode-switch"],
            profile=None,
            reset_domains={"sbr:0000:17:01.0": "0000:19:00.0"},
            sysfs_root=tmp_path,
            runner=lambda command, **_kwargs: commands.append(command),
            gpu_tools="/usr/local/bin/nvidia-gpu-tools",
            tenancy=None,
            fabric_partition=None,
            fabric_client=None,
        )

    assert failure.value.code == "vfio_unbind_ambiguous"
    assert commands == []
    # the whole late grace and the idle wait were spent on the unfinished writer
    assert clock["now"] >= allocation.LEASE_UNBIND_LATE_GRACE_SECS + 90


def test_a_hanging_unbind_stops_only_its_own_gpus_launch(monkeypatch):
    class Reached(BaseException):
        pass

    def next_step(_devices):
        raise Reached

    monkeypatch.setattr(passthrough, "has_stale_vfio_devices", next_step)
    task = "S    bash -c echo 0000:19:00.0 > /sys/bus/pci/drivers/vfio-pci/unbind\n"
    profile = SimpleNamespace(should_passthrough_nvswitches=lambda _count: False)
    answer = SimpleNamespace(returncode=0, stdout=task)
    with patch.object(vfio.subprocess, "run", return_value=answer):
        for gpu, end in (("0000:5a:00.0", Reached), ("0000:19:00.0", RuntimeError)):
            with pytest.raises(end):
                passthrough._prepare_devices(
                    [gpu], [], [], profile, {}, check_fabric_manager=False
                )


@pytest.mark.parametrize("hanging, runs", [("0000:19:00.0", True), ("0000:5a:00.0", False)])
def test_a_hanging_unbind_stops_only_its_own_gpus_reset(tmp_path, monkeypatch, hanging, runs):
    """The reset of GPU 5a while an unbind waits: another GPU's does not hold it up."""
    from chutes.guest.gpu import allocation

    class Reached(BaseException):
        pass

    def reset(command, **_kwargs):
        commands.append(command)
        raise Reached

    device = {
        "bdf": "0000:5a:00.0",
        "reset_domain": "sbr:0000:58:01.0",
        "iommu_group": 9,
        "upstream_bridge": "0000:58:01.0",
        "original_driver": "vfio-pci",
    }
    commands = []
    task = f"S    bash -c echo {hanging} > /sys/bus/pci/drivers/vfio-pci/unbind\n"
    monkeypatch.setattr(vfio, "unbind_stale_vfio_devices", lambda _bdfs, **_k: 0)
    monkeypatch.setattr(vfio, "_get_bound_driver", lambda _bdf: None)
    with (
        patch.object(
            vfio.subprocess, "run", return_value=SimpleNamespace(returncode=0, stdout=task)
        ),
        pytest.raises(Reached if runs else GpuAllocationFailure) as end,
    ):
        allocation._reset_planned_lease_subset(
            {"group": {"devices": [device], "nvswitches": [], "ancillary_devices": []}},
            plan=["--reset-with-sbr"],
            profile=None,
            reset_domains={device["reset_domain"]: device["bdf"]},
            sysfs_root=tmp_path,
            runner=reset,
            gpu_tools="/usr/local/bin/nvidia-gpu-tools",
            tenancy="spt",
            fabric_partition=None,
            fabric_client=None,
        )
    assert len(commands) == runs
    if not runs:
        assert end.value.code == "pci_operations_wedged"
