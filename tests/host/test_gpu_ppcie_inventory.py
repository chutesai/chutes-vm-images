"""The first inventory of an HGX H200 board under the two H200 L0 profiles.

``protected-pcie`` (``h200-8gpu``): the host runs no Fabric Manager, so its NVLink graph through
the NVSwitches is untrained; ``discover_physical_snapshot(protected_pcie_profile=...)`` names the
one fabric component from PCI facts (the profile's GPU count of one Protected-PCIe-capable device
id plus ``nvswitch_count`` 10de:22a3 functions) and keeps the NVLink edges as raw facts.

``spt`` (``h200-8gpu-spt``): ``prepare_nvidia_inventory_runtime(fabric_tenancy="spt")`` turns
Protected PCIe off on every NVSwitch a previous boot left PPCIe-on, with the GPU path's tool
arguments and FLR-first guard.

Every board is SYNTHETIC: sysfs under tmp_path and every host command answered by ``Board``.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from types import SimpleNamespace

import pytest
from chutes.guest.gpu import allocation
from chutes.guest.gpu_tdx_profiles import load_gpu_platform_profile_contract

GPU_BDFS = [
    "0000:18:00.0",
    "0000:2a:00.0",
    "0000:3a:00.0",
    "0000:5d:00.0",
    "0000:9a:00.0",
    "0000:ab:00.0",
    "0000:ba:00.0",
    "0000:db:00.0",
]
SWITCH_BDFS = ["0000:c1:00.0", "0000:c2:00.0", "0000:c3:00.0", "0000:c4:00.0"]
MODELS = {
    "2335": "NVIDIA H200",
    "2901": "NVIDIA B200",
    "2bb5": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
}
NVML_QUERY = [
    "nvidia-smi",
    "--query-gpu=index,pci.bus_id,uuid,name,memory.total",
    "--format=csv,noheader,nounits",
]
FM_ACTIVE = ["systemctl", "is-active", "nvidia-fabricmanager"]


def _uuid(bdf: str) -> str:
    return f"GPU-00000000-0000-4000-8000-0000000000{bdf[5:7]}"


def _set_off(bdf: str) -> list[str]:
    return [
        "nvidia-gpu-tools",
        "--set-ppcie-mode=off",
        "--reset-after-ppcie-mode-switch",
        f"--gpu-bdf={bdf}",
    ]


def _query(bdf: str, mode: str = "ppcie") -> list[str]:
    return ["nvidia-gpu-tools", f"--query-{mode}-mode", f"--gpu-bdf={bdf}"]


class Board:
    """sysfs and host commands of one SYNTHETIC board; every command lands in ``calls``."""

    def __init__(
        self,
        tmp_path,
        *,
        device_id="2335",
        gpus=GPU_BDFS,
        switches=SWITCH_BDFS,
        device_ids=None,
        nvlink="none",
        switch_ppcie_on=(),
        switch_reset_methods=None,
        failing=(),
    ):
        self.calls: list[list[str]] = []
        self.gpus = sorted(gpus)
        self.switches = sorted(switches)
        self.device_ids = {bdf: device_id for bdf in self.gpus} | dict(device_ids or {})
        self.nvlink = nvlink
        self.switch_ppcie_on = set(switch_ppcie_on)
        self.switch_reset_methods = {bdf: "flr bus" for bdf in self.switches} | dict(
            switch_reset_methods or {}
        )
        self.failing = set(failing)
        self.sysfs = self._build(tmp_path)

    def _build(self, tmp_path):
        sys_root = tmp_path / "sys"
        devices_dir = sys_root / "bus/pci/devices"
        devices_dir.mkdir(parents=True)
        groups_root = sys_root / "kernel/iommu_groups"
        nvidia_driver = sys_root / "bus/pci/drivers/nvidia"
        nvidia_driver.mkdir(parents=True)
        root = sys_root / "devices/pci0000:00"
        root.mkdir(parents=True)
        functions = [
            (bdf, self.device_ids[bdf], "0x030200", 0 if index < 4 else 1, "flr bus")
            for index, bdf in enumerate(self.gpus)
        ] + [
            (bdf, "22a3", "0x068000", 1, self.switch_reset_methods[bdf])
            for bdf in self.switches
        ]
        for index, (bdf, device_id, pci_class, numa, reset_method) in enumerate(
            functions
        ):
            bridge = root / f"0000:00:{index + 1:02x}.0"
            bridge.mkdir()
            device_dir = bridge / bdf
            device_dir.mkdir()
            (device_dir / "numa_node").write_text(f"{numa}\n")
            (device_dir / "class").write_text(f"{pci_class}\n")
            (device_dir / "vendor").write_text("0x10de\n")
            (device_dir / "device").write_text(f"0x{device_id}\n")
            if reset_method is not None:
                (device_dir / "reset_method").write_text(f"{reset_method}\n")
            if bdf in self.gpus:
                (device_dir / "driver").symlink_to(nvidia_driver)
            group_dir = groups_root / str(40 + index)
            (group_dir / "devices").mkdir(parents=True)
            (group_dir / "devices" / bdf).symlink_to(device_dir)
            (device_dir / "iommu_group").symlink_to(group_dir)
            (devices_dir / bdf).symlink_to(device_dir)
        return devices_dir

    def _linked(self, row: int, column: int) -> bool:
        if self.nvlink == "full":
            return True
        if self.nvlink == "partial":
            return {row, column} == {0, 1}
        return False

    def __call__(self, command, **_kwargs):
        command = list(command)
        self.calls.append(command)
        ok = SimpleNamespace(returncode=0, stdout="", stderr="")
        if command[0] == "nvidia-gpu-tools":
            bdf = command[-1].split("=", 1)[1]
            if bdf in self.failing:
                return SimpleNamespace(returncode=1, stdout="", stderr="tool failed\n")
            if bdf in self.switches:
                if "--query-ppcie-mode" in command:
                    mode = "on" if bdf in self.switch_ppcie_on else "off"
                    return SimpleNamespace(
                        returncode=0,
                        stdout="",
                        stderr=f"NvSwitch {bdf} NVSwitch_gen3 0x22a3 PPCIe mode is {mode}\n",
                    )
                assert command == _set_off(bdf), command
                self.switch_ppcie_on.discard(bdf)
                return ok
            if "--query-cc-mode" in command:
                return SimpleNamespace(
                    returncode=0, stdout="", stderr=f"GPU {bdf} CC mode is off\n"
                )
            if "--query-ppcie-mode" in command:
                assert self.device_ids[bdf] == "2335", command
                return SimpleNamespace(
                    returncode=0, stdout="", stderr=f"GPU {bdf} PPCIe mode is off\n"
                )
            raise AssertionError(f"unexpected GPU mode switch {command}")
        if command[:2] == ["modprobe", "nvidia"] or command[0] == "udevadm":
            return ok
        if command == FM_ACTIVE:
            return SimpleNamespace(returncode=3, stdout="inactive\n", stderr="")
        if command == NVML_QUERY:
            rows = "".join(
                f"{index}, {bdf.upper()}, {_uuid(bdf)}, "
                f"{MODELS[self.device_ids[bdf]]}, 143771\n"
                for index, bdf in enumerate(self.gpus)
            )
            return SimpleNamespace(returncode=0, stdout=rows, stderr="")
        if command[:2] == ["nvidia-smi", "--query-gpu=driver_version"]:
            return SimpleNamespace(
                returncode=0, stdout="595.71.05\n" * len(self.gpus), stderr=""
            )
        if command == ["nvidia-smi", "topo", "-m"]:
            lines = ["\t" + "\t".join(f"GPU{i}" for i in range(len(self.gpus)))]
            for row in range(len(self.gpus)):
                cells = [
                    (
                        "X"
                        if row == column
                        else ("NV18" if self._linked(row, column) else "SYS")
                    )
                    for column in range(len(self.gpus))
                ]
                lines.append("\t".join([f"GPU{row}", *cells]))
            return SimpleNamespace(
                returncode=0, stdout="\n".join(lines) + "\n", stderr=""
            )
        if command[:2] == ["lspci", "-Dnns"]:
            bdf = command[2]
            return SimpleNamespace(
                returncode=0,
                stdout=f"{bdf} 3D controller [0302]: NVIDIA Corporation Device "
                f"[10de:{self.device_ids[bdf]}]\n",
                stderr="",
            )
        raise AssertionError(f"unexpected host command {command}")


RTXPRO_1GPU_CONTRACT = (
    Path(__file__).resolve().parents[1]
    / "fixtures"
    / "gpu_platform_profile_contract_rtxpro_1gpu_v1.json"
)


def _profile(profile_id: str, path: Path | None = None):
    """A TDX platform profile by a status-agnostic scan (as the host's agent finds it), from the
    committed contract or ``path``."""

    load_gpu_platform_profile_contract.cache_clear()
    contract = (
        load_gpu_platform_profile_contract()
        if path is None
        else load_gpu_platform_profile_contract(path)
    )
    (profile,) = [item for item in contract.profiles if item.profile_id == profile_id]
    return profile


def _discover(board, monkeypatch, *, lspci_switches=None, **keywords):
    switches = board.switches if lspci_switches is None else lspci_switches
    monkeypatch.setattr(allocation, "detect_nvswitches", lambda: list(switches))
    return allocation.discover_physical_snapshot(
        sysfs_root=board.sysfs, runner=board, **keywords
    )


# --- protected-pcie: the PCI-derived fabric component --------------------------------------


def test_the_committed_h200_8gpu_profile_is_the_ppcie_plan():
    profile = _profile("h200-8gpu")
    assert profile.multi_gpu_mode == "protected-pcie"
    assert allocation._protected_pcie_plan(profile) == (8, 4)


def test_an_untrained_ppcie_board_is_one_component_of_eight_gpus_and_four_switches(
    tmp_path, monkeypatch
):
    board = Board(tmp_path)
    snapshot = _discover(
        board, monkeypatch, protected_pcie_profile=_profile("h200-8gpu")
    )
    (component,) = snapshot["fabric_components"]
    identity = {
        "gpu_uuids": sorted(_uuid(bdf) for bdf in GPU_BDFS),
        "nvswitch_bdfs": SWITCH_BDFS,
    }
    assert component == {
        "fabric_id": allocation.canonical_sha256(identity),
        **identity,
    }
    # No NVLink: the edges stay raw (empty) facts; the snapshot keeps the base form.
    assert all(device["nvlink_peer_uuids"] == [] for device in snapshot["devices"])
    assert [item["bdf"] for item in snapshot["nvswitches"]] == SWITCH_BDFS
    assert set(snapshot) == {
        "devices",
        "nvswitches",
        "fabric_components",
        "topology_fingerprint",
    }
    assert snapshot["topology_fingerprint"] == allocation.snapshot_topology_fingerprint(
        snapshot
    )


def test_the_edge_path_refuses_the_same_untrained_board(tmp_path, monkeypatch):
    """Without the profile the board is eight NVLink singletons beside four switches."""

    with pytest.raises(allocation.GpuAllocationFailure) as failure:
        _discover(Board(tmp_path), monkeypatch)
    assert failure.value.code == "gpu_fabric_ambiguous"


def test_a_trained_board_gives_the_edge_paths_component(tmp_path, monkeypatch):
    edges = _discover(Board(tmp_path / "edges", nvlink="full"), monkeypatch)
    ppcie = _discover(
        Board(tmp_path / "ppcie", nvlink="full"),
        monkeypatch,
        protected_pcie_profile=_profile("h200-8gpu"),
    )
    assert ppcie == edges
    assert all(len(device["nvlink_peer_uuids"]) == 7 for device in ppcie["devices"])


def _units(snapshot, components):
    """One catalog unit per component: its GPUs' domains and its switches'."""

    switches = {item["bdf"]: item for item in snapshot["nvswitches"]}
    units = []
    for index, component in enumerate(components):
        members = [
            item
            for item in snapshot["devices"]
            if item["gpu_uuid"] in component["gpu_uuids"]
        ]
        held = members + [switches[bdf] for bdf in component["nvswitch_bdfs"]]
        units.append(
            {
                "unit_id": f"{index:064x}",
                "gpu_bdfs": sorted(item["physical_bdf"] for item in members),
                "gpu_uuids": sorted(item["gpu_uuid"] for item in members),
                "iommu_groups": sorted(item["iommu_group"] for item in held),
                "reset_domains": sorted(item["reset_domain"] for item in held),
                "upstream_bridges": sorted(item["upstream_bridge"] for item in held),
                "fabric_ids": [component["fabric_id"]],
            }
        )
    return units


def test_a_whole_board_leased_on_an_spt_host_is_the_board_of_a_ppcie_host(
    tmp_path, monkeypatch
):
    """The same devices, switches, domains and component, from eight single units or from one."""

    profile = _profile("h200-8gpu")
    ppcie = _discover(
        Board(tmp_path / "ppcie"), monkeypatch, protected_pcie_profile=profile
    )
    single = _discover(Board(tmp_path / "spt"), monkeypatch, fabric_tenancy="spt")
    assert len(single["fabric_components"]) == 8
    groups = []
    for snapshot, whole_board in ((ppcie, None), (single, profile)):
        units = _units(snapshot, snapshot["fabric_components"])
        subset = allocation.subset_assignment_from_snapshot(
            snapshot,
            GPU_BDFS,
            catalog_units=units,
            isolation_unit_ids=[unit["unit_id"] for unit in units],
            whole_board_profile=whole_board,
        )
        assert len(subset["isolation_unit_ids"]) == len(units)
        groups.append(subset["group"])
    assert groups[0] == groups[1]
    assert [item["bdf"] for item in groups[1]["nvswitches"]] == SWITCH_BDFS


@pytest.mark.parametrize(
    ("board", "tenancy", "named"),
    [
        pytest.param({"gpus": GPU_BDFS[:7]}, "spt", 7, id="7-gpus"),
        pytest.param({"gpus": [*GPU_BDFS, "0000:ee:00.0"]}, "spt", 8, id="8-of-9-gpus"),
        pytest.param({"switches": SWITCH_BDFS[:3]}, "spt", 8, id="3-switches"),
        pytest.param({"device_id": "2901"}, "spt", 8, id="another-gpu"),
        pytest.param({}, "spt", 7, id="a-unit-left-out"),
        pytest.param({}, None, 8, id="no-tenancy"),
    ],
)
def test_a_whole_board_lease_takes_exactly_the_profiles_board(
    tmp_path, monkeypatch, board, tenancy, named
):
    snapshot = _discover(Board(tmp_path, **board), monkeypatch, fabric_tenancy="spt")
    if tenancy is None:
        del snapshot["fabric_tenancy"]
    units = _units(snapshot, snapshot["fabric_components"])[:named]
    with pytest.raises(allocation.GpuAllocationFailure) as failure:
        allocation.subset_assignment_from_snapshot(
            snapshot,
            [bdf for unit in units for bdf in unit["gpu_bdfs"]],
            catalog_units=units,
            isolation_unit_ids=[unit["unit_id"] for unit in units],
            whole_board_profile=_profile("h200-8gpu"),
        )
    assert failure.value.code == "gpu_ppcie_fabric_invalid"


def test_a_partial_nvlink_graph_stays_a_raw_fact(tmp_path, monkeypatch):
    snapshot = _discover(
        Board(tmp_path, nvlink="partial"),
        monkeypatch,
        protected_pcie_profile=_profile("h200-8gpu"),
    )
    (component,) = snapshot["fabric_components"]
    assert len(component["gpu_uuids"]) == 8 and len(component["nvswitch_bdfs"]) == 4
    peers = {
        device["physical_bdf"]: device["nvlink_peer_uuids"]
        for device in snapshot["devices"]
    }
    assert peers[GPU_BDFS[0]] == [_uuid(GPU_BDFS[1])]
    assert peers[GPU_BDFS[1]] == [_uuid(GPU_BDFS[0])]
    assert all(peers[bdf] == [] for bdf in GPU_BDFS[2:])


@pytest.mark.parametrize(
    ("board", "lspci_switches", "evidence_key"),
    [
        pytest.param({"gpus": GPU_BDFS[:7]}, None, "expected_gpu_count", id="7-gpus"),
        pytest.param(
            {"gpus": [*GPU_BDFS, "0000:ee:00.0"]},
            None,
            "expected_gpu_count",
            id="9-gpus",
        ),
        pytest.param(
            {"switches": SWITCH_BDFS[:3]}, None, "expected_nvswitch_count", id="3-sw"
        ),
        pytest.param(
            {"switches": [*SWITCH_BDFS, "0000:c5:00.0"]},
            None,
            "expected_nvswitch_count",
            id="5-switches",
        ),
        pytest.param({"switches": []}, None, "expected_nvswitch_count", id="0-sw"),
        pytest.param(
            {}, SWITCH_BDFS[:3], "expected_nvswitch_count", id="lspci-misses-one"
        ),
        pytest.param(
            {"switches": [*SWITCH_BDFS, "0000:c5:00.0"]},
            SWITCH_BDFS,
            "expected_nvswitch_count",
            id="sysfs-shows-a-fifth",
        ),
        pytest.param({"device_id": "2901"}, None, "pci_device_ids", id="b200-gpus"),
        pytest.param(
            {"device_ids": {GPU_BDFS[5]: "2901"}}, None, "pci_device_ids", id="mixed"
        ),
        pytest.param({"device_id": "2bb5"}, None, "pci_device_ids", id="rtx-gpus"),
    ],
)
def test_any_other_board_fails_closed(
    tmp_path, monkeypatch, board, lspci_switches, evidence_key
):
    with pytest.raises(allocation.GpuAllocationFailure) as failure:
        _discover(
            Board(tmp_path, nvlink="full", **board),
            monkeypatch,
            lspci_switches=lspci_switches,
            protected_pcie_profile=_profile("h200-8gpu"),
        )
    assert failure.value.code == "gpu_ppcie_fabric_invalid"
    assert evidence_key in failure.value.evidence


def test_a_gpu_identifier_other_than_the_profiles_fails_closed(tmp_path, monkeypatch):
    other = dataclasses.replace(_profile("h200-8gpu"), gpu_identifier="h100")
    with pytest.raises(allocation.GpuAllocationFailure) as failure:
        _discover(Board(tmp_path), monkeypatch, protected_pcie_profile=other)
    assert failure.value.code == "gpu_ppcie_fabric_invalid"
    assert failure.value.evidence["gpu_identifiers"] == ["h200"]


@pytest.mark.parametrize(
    "profile_id",
    ["h200-8gpu-spt", "rtxpro6000-8gpu", "rtxpro6000se-8gpu-008", "b200-8gpu"],
)
def test_only_a_protected_pcie_profile_is_taken_before_any_command(
    tmp_path, monkeypatch, profile_id
):
    board = Board(tmp_path)
    with pytest.raises(ValueError, match="not a protected-pcie profile"):
        _discover(board, monkeypatch, protected_pcie_profile=_profile(profile_id))
    assert board.calls == []


def test_a_protected_pcie_profile_with_a_tenancy_is_refused(tmp_path, monkeypatch):
    board = Board(tmp_path)
    with pytest.raises(ValueError, match="carries no fabric tenancy"):
        _discover(
            board,
            monkeypatch,
            protected_pcie_profile=_profile("h200-8gpu"),
            fabric_tenancy="spt",
        )
    assert board.calls == []


def test_the_active_rtx_profile_keeps_pcie_singletons(tmp_path, monkeypatch):
    """The rtxpro6000se-8gpu-008 profile (active in the RTX PRO 6000 1-GPU contract) is
    PCIe-only: its first inventory passes no profile, and the edge path still gives one
    switchless singleton per GPU."""

    profile = _profile("rtxpro6000se-8gpu-008", RTXPRO_1GPU_CONTRACT)
    assert profile.status == "active"
    with pytest.raises(ValueError):
        allocation._protected_pcie_plan(profile)
    board = Board(tmp_path, device_id="2bb5", switches=[])
    assert (
        allocation.prepare_nvidia_inventory_runtime(
            sysfs_root=board.sysfs, runner=board
        )
        is None
    )
    snapshot = _discover(board, monkeypatch)
    assert len(snapshot["fabric_components"]) == 8
    assert all(
        len(item["gpu_uuids"]) == 1 and item["nvswitch_bdfs"] == []
        for item in snapshot["fabric_components"]
    )


# --- spt: PPCIe off on every NVSwitch at the first inventory --------------------------------


def _gpu_steps(board):
    steps = []
    for bdf in board.gpus:
        steps.append(_query(bdf, "cc"))
        if board.device_ids[bdf] == "2335":
            steps.append(_query(bdf))
    return steps + [["modprobe", "nvidia"], ["udevadm", "settle", "--timeout=30"]]


def test_an_spt_host_turns_its_ppcie_on_switches_off_before_the_gpu_steps(
    tmp_path, capsys
):
    on = SWITCH_BDFS[1:3]
    board = Board(tmp_path, switch_ppcie_on=on)
    assert (
        allocation.prepare_nvidia_inventory_runtime(
            sysfs_root=board.sysfs, runner=board, fabric_tenancy="spt"
        )
        is None
    )
    switch_steps = []
    for bdf in SWITCH_BDFS:
        switch_steps.append(_query(bdf))
        if bdf in on:
            switch_steps.append(_set_off(bdf))
    assert board.calls == [FM_ACTIVE, *switch_steps, *_gpu_steps(board), NVML_QUERY]
    assert board.switch_ppcie_on == set()
    assert not any("--reset-with-sbr" in call for call in board.calls)
    # Each switch turned off is recorded (stderr, the journal of the host's agent); the others not.
    err = capsys.readouterr().err
    for bdf in SWITCH_BDFS:
        assert (f"NVSwitch {bdf} had Protected PCIe on" in err) is (bdf in on)


def test_an_spt_host_whose_switches_are_off_only_queries_them(tmp_path):
    board = Board(tmp_path)
    allocation.prepare_nvidia_inventory_runtime(
        sysfs_root=board.sysfs, runner=board, fabric_tenancy="spt"
    )
    assert board.calls == [
        FM_ACTIVE,
        *[_query(bdf) for bdf in SWITCH_BDFS],
        *_gpu_steps(board),
        NVML_QUERY,
    ]


@pytest.mark.parametrize("reset_method", ["bus flr", "bus", None])
def test_an_spt_switch_without_flr_first_refuses_before_any_command(
    tmp_path, reset_method
):
    board = Board(
        tmp_path,
        switch_ppcie_on=SWITCH_BDFS,
        switch_reset_methods={SWITCH_BDFS[2]: reset_method},
    )
    with pytest.raises(allocation.GpuAllocationFailure) as failure:
        allocation.prepare_nvidia_inventory_runtime(
            sysfs_root=board.sysfs, runner=board, fabric_tenancy="spt"
        )
    assert failure.value.code == "gpu_flr_required"
    assert failure.value.evidence == {
        "bdf": SWITCH_BDFS[2],
        "reset_method": reset_method,
    }
    assert board.calls == []


@pytest.mark.parametrize("on", [False, True])
def test_a_failing_switch_tool_call_fails_the_spt_inventory_before_the_driver(
    tmp_path, on
):
    board = Board(
        tmp_path,
        switch_ppcie_on=SWITCH_BDFS[:1] if on else (),
        failing=SWITCH_BDFS[:1],
    )
    with pytest.raises(allocation.GpuAllocationFailure) as failure:
        allocation.prepare_nvidia_inventory_runtime(
            sysfs_root=board.sysfs, runner=board, fabric_tenancy="spt"
        )
    assert failure.value.code == "inventory_command_failed"
    assert board.calls == [FM_ACTIVE, _query(SWITCH_BDFS[0])]


def test_a_failing_switch_set_fails_the_spt_inventory_before_the_driver(tmp_path):
    board = Board(tmp_path, switch_ppcie_on=SWITCH_BDFS[:1])
    real = board.__call__

    def failing_set(command, **kwargs):
        if command == _set_off(SWITCH_BDFS[0]):
            board.calls.append(list(command))
            return SimpleNamespace(returncode=1, stdout="", stderr="mode unchanged\n")
        return real(command, **kwargs)

    with pytest.raises(allocation.GpuAllocationFailure) as failure:
        allocation.prepare_nvidia_inventory_runtime(
            sysfs_root=board.sysfs, runner=failing_set, fabric_tenancy="spt"
        )
    assert failure.value.code == "inventory_command_failed"
    assert board.calls == [FM_ACTIVE, _query(SWITCH_BDFS[0]), _set_off(SWITCH_BDFS[0])]
    assert ["modprobe", "nvidia"] not in board.calls


def test_only_an_spt_inventory_touches_the_switches(tmp_path):
    """No tenancy (the protected-pcie layout: its launch sets each switch's modes) touches no
    switch, even with PPCIe on and no FLR first."""

    board = Board(
        tmp_path,
        switch_ppcie_on=SWITCH_BDFS,
        switch_reset_methods={bdf: "bus" for bdf in SWITCH_BDFS},
    )
    allocation.prepare_nvidia_inventory_runtime(sysfs_root=board.sysfs, runner=board)
    assert board.calls == [*_gpu_steps(board), NVML_QUERY]
    assert board.switch_ppcie_on == set(SWITCH_BDFS)


def test_an_spt_host_without_nvswitch_functions_makes_no_switch_call(tmp_path):
    board = Board(tmp_path, device_id="2901", switches=[])
    allocation.prepare_nvidia_inventory_runtime(
        sysfs_root=board.sysfs, runner=board, fabric_tenancy="spt"
    )
    assert board.calls == [FM_ACTIVE, *_gpu_steps(board), NVML_QUERY]


def test_an_spt_inventory_after_the_switch_step_reports_eight_tiles(
    tmp_path, monkeypatch
):
    board = Board(tmp_path, switch_ppcie_on=SWITCH_BDFS)
    allocation.prepare_nvidia_inventory_runtime(
        sysfs_root=board.sysfs, runner=board, fabric_tenancy="spt"
    )
    snapshot = _discover(board, monkeypatch, fabric_tenancy="spt")
    assert snapshot["fabric_tenancy"] == "spt"
    assert len(snapshot["fabric_components"]) == 8
    assert all(item["nvswitch_bdfs"] == [] for item in snapshot["fabric_components"])
    assert [item["bdf"] for item in snapshot["nvswitches"]] == SWITCH_BDFS
