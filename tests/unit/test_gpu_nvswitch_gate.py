"""The device gate's fabric and NVSwitch stages.

The real ``gpu_devices.main`` runs every stage over fake host-facing seams that record every call,
and a fake clock bounds the one fabric deadline. No test touches a GPU, an NVSwitch, NVML, a Fabric
Manager or systemd.
"""

import base64
import json
from pathlib import Path

import gpu_cc_state_fakes
import pytest
from chutes_agent import gpu_devices
from chutes_agent import registration as registration_module
from chutes_agent.gpu_devices import validate_devices

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
NVSWITCH_SLOTS = [f"0000:c{index}:00.0" for index in range(1, 5)]
SWITCH_UUIDS = [
    f"SWX-0000000{index}-0000-0000-0000-00000000000{index}" for index in range(1, 5)
]
MODELS = {
    "none": ("NVIDIA RTX PRO 6000 Blackwell Server Edition", "rtxpro6000", "0x2bb5"),
    "protected-pcie": ("NVIDIA H200", "h200", "0x2335"),
    "nvle": ("NVIDIA B200", "b200", "0x2901"),
}
IN_PROGRESS = ("In Progress", "N/A")
COMPLETED = ("Completed", "Success")


class Gate:
    """One device-gate run for a measured ``mode`` record with scripted host answers."""

    def __init__(
        self,
        tmp_path,
        monkeypatch,
        mode,
        *,
        fabric=(COMPLETED,),
        manager=("inactive",),
        switches=((3, 3, 3, 3),),
        switch_functions=None,
        deadline=10,
    ):
        model, identifier, device_id = MODELS[mode]
        fixture = json.loads(
            (FIXTURES / "gpu_workload_launch_claims_v1.json").read_text(
                encoding="ascii"
            )
        )
        claims = dict(fixture["claims"])
        claims["profile_id"] = f"test-{mode}"
        claims["gpu_identifiers"] = [identifier] * len(claims["gpu_uuids"])
        count = 4 if mode == "protected-pcie" else 0
        if mode == "protected-pcie":
            claims["expected_guest_nvswitch_slots"] = list(NVSWITCH_SLOTS)
        self.claims = claims
        self.events = []
        self.stages = []
        self.snapshots = []
        self.now = 0.0
        self._fabric = [
            {uuid: state for uuid in claims["gpu_uuids"]} for state in fabric
        ]
        self._manager = list(manager)
        self._switches = [list(statuses) for statuses in switches]

        source = {
            "nvidia_driver_version": "595.71.05",
            "profiles": {
                claims["profile_id"]: {
                    "status": "active",
                    "multi_gpu_mode": mode,
                    "nvswitch_count": count,
                    "expected_gpu_identifiers": [identifier],
                }
            },
        }
        self.verified = tmp_path / "verified-claims.json"
        self.verified.write_text(json.dumps({"schema": "stub"}), encoding="ascii")
        self.source = tmp_path / "artifact-source.json"
        self.source.write_text(json.dumps(source), encoding="ascii")
        self.readiness = tmp_path / "device-readiness.json"
        view = [
            (item["guest_pci_slot"], item["gpu_uuid"])
            for item in gpu_devices.expected_guest_device_view(claims)
        ]
        self.inventory = "\n".join(
            f"{slot}, {uuid}, 595.71.05, {model}" for slot, uuid in view
        )
        sysfs = tmp_path / "pci"
        for slot, _uuid in view:
            self._function(sysfs, slot, device_id)
        for slot in (
            NVSWITCH_SLOTS[:count] if switch_functions is None else switch_functions
        ):
            self._function(sysfs, slot, "0x22a3")
        sysfs.mkdir(exist_ok=True)

        monkeypatch.setattr(
            gpu_devices,
            "parse_verified_launch_state",
            lambda _document: (claims, "c" * 64),
        )
        monkeypatch.setattr(gpu_devices, "_run", self._run)
        monkeypatch.setattr(gpu_devices, "fabric_manager_state", self._manager_state)
        monkeypatch.setattr(gpu_devices, "_monotonic", lambda: self.now)
        monkeypatch.setattr(gpu_devices, "_sleep", self._sleep)
        monkeypatch.setattr(gpu_devices, "FABRIC_READY_TIMEOUT_S", deadline)
        monkeypatch.setattr(gpu_devices, "PCI_DEVICES_ROOT", sysfs)
        monkeypatch.setattr(gpu_devices, "_nvswitch_state", self._nscq)
        monkeypatch.setattr(gpu_devices, "validate_devices", self._validate)
        monkeypatch.setattr(
            gpu_devices, "_nvml_index_uuids", lambda: list(claims["gpu_uuids"])
        )
        monkeypatch.setattr(
            gpu_devices, "require_clean_cdi_directories", lambda _output: None
        )
        monkeypatch.setattr(
            gpu_devices,
            "generate_assigned_cdi",
            lambda _claims, **_kwargs: [
                f"nvidia.com/gpu={uuid}" for uuid in claims["gpu_uuids"]
            ],
        )
        monkeypatch.setattr(registration_module, "_gpu_evidence", self._gpu_evidence)
        monkeypatch.setattr(
            registration_module, "_gpu_fabric_evidence", self._fabric_evidence
        )
        self.ecc = ("Enabled", "Enabled")
        self.cc_reads = gpu_cc_state_fakes.install(
            monkeypatch, mode=mode, nvswitch_count=count or None
        )

    @staticmethod
    def _function(sysfs, bdf, device_id):
        function = sysfs / bdf
        function.mkdir(parents=True)
        (function / "vendor").write_text("0x10de\n", encoding="ascii")
        (function / "device").write_text(f"{device_id}\n", encoding="ascii")

    def _run(self, argv, **_kwargs):
        if argv[:2] == [
            "nvidia-smi",
            "--query-gpu=pci.bus_id,uuid,driver_version,name",
        ]:
            return self.inventory
        if argv[:2] == ["nvidia-smi", "--query-gpu=uuid,fabric.state,fabric.status"]:
            snapshot = self._fabric.pop(0) if len(self._fabric) > 1 else self._fabric[0]
            self.events.append(("fabric", snapshot[self.claims["gpu_uuids"][0]][0]))
            return "\n".join(
                f"{uuid}, {state}, {status}"
                for uuid, (state, status) in snapshot.items()
            )
        if argv[:2] == [
            "nvidia-smi",
            "--query-gpu=uuid,ecc.mode.current,ecc.mode.pending",
        ]:
            return "\n".join(
                f"{uuid}, {self.ecc[0]}, {self.ecc[1]}"
                for uuid in self.claims["gpu_uuids"]
            )
        if argv == ["systemctl", "start", "--no-block", "nvidia-fabricmanager.service"]:
            self.events.append(("fm-start",))
            return ""
        raise AssertionError(f"unexpected host command {argv}")

    def _manager_state(self, **_kwargs):
        state = self._manager.pop(0) if len(self._manager) > 1 else self._manager[0]
        self.events.append(("fm-state", state))
        return state

    def _sleep(self, seconds):
        self.events.append(("sleep", seconds))
        self.now += seconds
        if self.now > 600:  # the unit's TimeoutStartSec: a poll must never outlive it
            raise AssertionError("the fabric poll outlived the unit's 600 s")

    def _nscq(self, expected_count):
        statuses = (
            self._switches.pop(0) if len(self._switches) > 1 else self._switches[0]
        )
        self.events.append(("nscq", expected_count, tuple(statuses)))
        return [
            {"uuid": uuid, "tnvl_status": status}
            for uuid, status in zip(SWITCH_UUIDS, statuses)
        ]

    def _validate(self, claims, source, inventory, fabric_state, **kwargs):
        self.snapshots.append((dict(fabric_state), kwargs["fabric_manager_active"]))
        self.events.append(("validate",))
        return validate_devices(claims, source, inventory, fabric_state, **kwargs)

    def _items(self, gpu_uuids):
        return [
            {"certificate": base64.b64encode(uuid.encode()).decode("ascii")}
            for uuid in gpu_uuids
        ]

    async def _gpu_evidence(self, _server_id, _nonce, gpu_uuids):
        self.events.append(("evidence", "gpu-only"))
        return self._items(gpu_uuids)

    async def _fabric_evidence(self, _server_id, _nonce, gpu_uuids, nvswitch_count):
        self.events.append(("evidence", "fabric", nvswitch_count))
        return self._items(gpu_uuids), [{"evidence": "switch"}] * nvswitch_count

    def run(self):
        return gpu_devices.main(
            [
                "--verified-state",
                str(self.verified),
                "--source-manifest",
                str(self.source),
                "--cdi-output",
                str(self.readiness.with_name("cdi") / "assigned.yaml"),
                "--readiness-output",
                str(self.readiness),
            ],
            report_stage=self.stages.append,
        )

    def count(self, name):
        return sum(1 for event in self.events if event[0] == name)


STAGES = [
    "gpu.inventory",
    "gpu.fabric",
    "gpu.identity",
    "gpu.ecc",
    "gpu.nvswitch",
    "gpu.cc_state",
    "gpu.evidence",
    "gpu.evidence_binding",
    "gpu.cdi",
    "gpu.ready",
]


# --- protected-pcie: one non-blocking FM start, poll to active + completed -------------


def test_protected_pcie_starts_the_guest_fm_once_and_validates_the_completed_snapshot(
    tmp_path, monkeypatch
):
    gate = Gate(
        tmp_path,
        monkeypatch,
        "protected-pcie",
        fabric=(IN_PROGRESS, COMPLETED),
        manager=("activating", "active"),
    )

    assert gate.run() == 0
    assert gate.count("fm-start") == 1
    assert gate.events.index(("fm-start",)) < gate.events.index(("validate",))
    assert gate.events[0] == ("fm-start",)  # the request precedes the first poll
    assert gate.count("fabric") == 2 and gate.count("validate") == 1
    assert gate.snapshots == [
        ({uuid: COMPLETED for uuid in gate.claims["gpu_uuids"]}, True)
    ]
    assert ("sleep", 2) in gate.events
    # stage order; PPCIe collects its boot evidence in fabric mode.
    assert gate.stages == STAGES
    assert ("evidence", "fabric", 4) in gate.events
    assert ("evidence", "gpu-only") not in gate.events


def test_a_failed_guest_fm_ends_the_gate_at_once(tmp_path, monkeypatch, capsys):
    gate = Gate(
        tmp_path,
        monkeypatch,
        "protected-pcie",
        fabric=(IN_PROGRESS,),
        manager=("activating", "failed"),
    )

    assert gate.run() == 1
    assert gate.stages[-1] == "gpu.fabric" and gate.count("validate") == 0
    assert gate.count("fm-state") == 2 and gate.now == 2
    assert "Fabric Manager failed" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("fabric", "manager", "named"),
    [
        pytest.param(
            (IN_PROGRESS,), ("active",), "state 'In Progress'", id="fabric-never-done"
        ),
        pytest.param((COMPLETED,), ("activating",), "'activating'", id="fm-never-up"),
    ],
)
def test_the_fabric_deadline_ends_the_gate_naming_the_deviation(
    tmp_path, monkeypatch, capsys, fabric, manager, named
):
    gate = Gate(tmp_path, monkeypatch, "protected-pcie", fabric=fabric, manager=manager)

    assert gate.run() == 1
    assert gate.stages[-1] == "gpu.fabric" and gate.count("validate") == 0
    assert gate.now >= 10 and gate.count("fm-start") == 1
    error = capsys.readouterr().err
    assert "not ready within 10s" in error and named in error
    if fabric == (IN_PROGRESS,):
        assert gate.claims["gpu_uuids"][0] in error


@pytest.mark.parametrize("mode", ["none", "nvle"])
def test_fabric_less_and_nvle_records_never_start_the_guest_fm(
    tmp_path, monkeypatch, mode
):
    gate = Gate(tmp_path, monkeypatch, mode)

    assert gate.run() == 0
    assert gate.count("fm-start") == 0
    assert gate.stages == STAGES
    assert ("evidence", "gpu-only") in gate.events


def test_none_reads_the_fabric_once(tmp_path, monkeypatch):
    gate = Gate(tmp_path, monkeypatch, "none", fabric=(IN_PROGRESS,))

    assert gate.run() == 0
    assert gate.count("fabric") == 1 and gate.count("fm-state") == 1
    assert gate.count("sleep") == 0


# --- guest NVSwitch functions ---------------------------------------------------------


@pytest.mark.parametrize("mode", ["none", "nvle"])
def test_a_visible_nvswitch_function_fails_a_switchless_record_at_gpu_nvswitch(
    tmp_path, monkeypatch, capsys, mode
):
    gate = Gate(tmp_path, monkeypatch, mode, switch_functions=["0000:c1:00.0"])

    assert gate.run() == 1
    assert gate.stages[-1] == "gpu.nvswitch"
    assert gate.cc_reads == [] and gate.count("evidence") == 0
    assert "0000:c1:00.0" in capsys.readouterr().err


@pytest.mark.parametrize(
    "functions",
    [
        pytest.param(NVSWITCH_SLOTS[:3], id="three-of-four"),
        pytest.param(NVSWITCH_SLOTS + ["0000:c5:00.0"], id="a-fifth-switch"),
        pytest.param(
            ["0000:c1:00.0", "0000:c2:00.0", "0000:c3:00.0", "0000:d4:00.0"],
            id="a-foreign-slot",
        ),
        pytest.param([], id="none-visible"),
    ],
)
def test_ppcie_switch_functions_must_be_exactly_the_signed_slots(
    tmp_path, monkeypatch, capsys, functions
):
    gate = Gate(
        tmp_path,
        monkeypatch,
        "protected-pcie",
        manager=("active",),
        switch_functions=functions,
    )

    assert gate.run() == 1
    assert gate.stages[-1] == "gpu.nvswitch"
    assert gate.count("nscq") == 0 and gate.cc_reads == []
    assert "differ from the signed slots" in capsys.readouterr().err


def test_an_nscq_count_other_than_the_record_s_fails_the_gate(
    tmp_path, monkeypatch, capsys
):
    gate = Gate(
        tmp_path,
        monkeypatch,
        "protected-pcie",
        manager=("active",),
        switches=((3, 3, 3),),
    )

    assert gate.run() == 1
    assert gate.stages[-1] == "gpu.nvswitch"
    assert "NSCQ reported 3 of 4 NVSwitches" in capsys.readouterr().err


# --- the NSCQ TNVL state is polled to LOCKED within the fabric deadline ---------------


def test_switches_that_lock_on_the_second_read_pass(tmp_path, monkeypatch):
    gate = Gate(
        tmp_path,
        monkeypatch,
        "protected-pcie",
        manager=("active",),
        switches=((1, 3, 3, 3), (3, 3, 3, 3)),
    )

    assert gate.run() == 0
    assert [event for event in gate.events if event[0] == "nscq"] == [
        ("nscq", 4, (1, 3, 3, 3)),
        ("nscq", 4, (3, 3, 3, 3)),
    ]
    assert gate.stages == STAGES


@pytest.mark.parametrize("stuck", [1, -1, 2, 0])
def test_a_switch_stuck_below_locked_fails_the_gate_naming_it(
    tmp_path, monkeypatch, capsys, stuck
):
    gate = Gate(
        tmp_path,
        monkeypatch,
        "protected-pcie",
        manager=("active",),
        switches=((3, stuck, 3, 3),),
    )

    assert gate.run() == 1
    assert gate.stages[-1] == "gpu.nvswitch" and gate.cc_reads == []
    error = capsys.readouterr().err
    assert SWITCH_UUIDS[1] in error and f"TNVL status {stuck}" in error
    assert "not locked within 10s" in error


def test_an_nscq_reader_failure_is_retried_until_the_deadline(
    tmp_path, monkeypatch, capsys
):
    gate = Gate(tmp_path, monkeypatch, "protected-pcie", manager=("active",))
    reads = []

    def failing(expected_count):
        reads.append(expected_count)
        raise RuntimeError("chutes-nvswitch-state exited 1")

    monkeypatch.setattr(gpu_devices, "_nvswitch_state", failing)

    assert gate.run() == 1
    assert len(reads) > 1 and set(reads) == {4}
    assert "NSCQ switch state unavailable" in capsys.readouterr().err


# --- nvle: the host FM owns the fabric; the guest FM never starts ----------------------


def test_nvle_polls_the_fabric_to_completed_without_starting_the_guest_fm(
    tmp_path, monkeypatch
):
    gate = Gate(tmp_path, monkeypatch, "nvle", fabric=(IN_PROGRESS, COMPLETED))

    assert gate.run() == 0
    assert gate.count("fm-start") == 0
    assert gate.count("fabric") == 2 and gate.count("validate") == 1
    assert gate.snapshots == [
        ({uuid: COMPLETED for uuid in gate.claims["gpu_uuids"]}, False)
    ]
    assert gate.stages == STAGES
    assert gate.cc_reads[0]["gpu_uuids"] == gate.claims["gpu_uuids"]


def test_nvle_accepts_nvml_success_like_success(tmp_path, monkeypatch):
    gate = Gate(tmp_path, monkeypatch, "nvle", fabric=(("Completed", "NVML_SUCCESS"),))

    assert gate.run() == 0
    assert gate.count("fabric") == 1


def test_an_active_guest_fm_under_nvle_ends_the_gate(tmp_path, monkeypatch, capsys):
    gate = Gate(
        tmp_path,
        monkeypatch,
        "nvle",
        fabric=(IN_PROGRESS,),
        manager=("inactive", "active"),
    )

    assert gate.run() == 1
    assert gate.stages[-1] == "gpu.fabric" and gate.count("validate") == 0
    assert gate.count("fm-start") == 0
    assert "active under the nvle profile" in capsys.readouterr().err


def test_an_nvle_fabric_never_completed_fails_at_the_deadline(
    tmp_path, monkeypatch, capsys
):
    gate = Gate(tmp_path, monkeypatch, "nvle", fabric=(IN_PROGRESS,))

    assert gate.run() == 1
    assert gate.stages[-1] == "gpu.fabric" and gate.now >= 10
    error = capsys.readouterr().err
    assert "not ready within 10s (nvle)" in error
    assert gate.claims["gpu_uuids"][0] in error and "'In Progress'" in error


# --- validate_devices' FM rule keys on the record's mode ------------------------------


@pytest.mark.parametrize(
    ("mode", "manager", "fabric", "passes"),
    [
        pytest.param("none", ("inactive",), (IN_PROGRESS,), True, id="none-inactive"),
        pytest.param("none", ("active",), (COMPLETED,), False, id="none-fm-active"),
        pytest.param("nvle", ("inactive",), (COMPLETED,), True, id="nvle-inactive"),
        pytest.param(
            "protected-pcie", ("active",), (COMPLETED,), True, id="ppcie-active"
        ),
    ],
)
def test_the_guest_fm_rule_keys_on_the_measured_mode(
    tmp_path, monkeypatch, mode, manager, fabric, passes
):
    gate = Gate(tmp_path, monkeypatch, mode, manager=manager, fabric=fabric)

    assert gate.run() == (0 if passes else 1)
    if not passes:
        assert gate.stages[-1] == "gpu.identity"
    assert gate.snapshots[0][1] is (manager[-1] == "active")


# --- ECC: a GPU keeps its mode across guests ---------------------------------------------------


@pytest.mark.parametrize("mode", ["none", "protected-pcie"])
@pytest.mark.parametrize(
    "ecc",
    [("Disabled", "Enabled"), ("Enabled", "Disabled"), ("[N/A]", "[N/A]")],
    ids=["off", "off-at-the-next-reset", "unreadable"],
)
def test_a_gpu_without_ecc_stops_the_containers_guest_before_any_evidence(
    tmp_path, monkeypatch, capsys, mode, ecc
):
    ready = (
        {"fabric": (COMPLETED,), "manager": ("active",)}
        if mode == "protected-pcie"
        else {}
    )
    gate = Gate(tmp_path, monkeypatch, mode, **ready)
    gate.ecc = ecc
    assert gate.run() == 1
    assert gate.stages[-1] == "gpu.ecc"
    assert gate.count("evidence") == 0
    said = capsys.readouterr().err
    unreadable = ecc == ("[N/A]", "[N/A]")
    assert ("ECC is not on for device" in said) is not unreadable
    assert ("can't be read" in said) is unreadable


def test_one_gpu_without_ecc_or_missing_from_the_answer_is_enough():
    uuids = [f"GPU-0000000{index}-0000-4000-8000-000000000000" for index in range(8)]
    rows = [f"{uuid}, Enabled, Enabled" for uuid in uuids]
    gpu_devices.require_ecc("\n".join(rows) + "\n", uuids)
    with pytest.raises(gpu_devices.GpuDeviceGateError, match=uuids[-1]) as missing:
        gpu_devices.require_ecc("\n".join(rows[:-1]), uuids)
    assert missing.value.gpu_uuids == (uuids[-1],)
    assert not isinstance(missing.value, gpu_devices.GpuEccOffError)
    rows[5] = f"{uuids[5]}, Enabled, Disabled"
    with pytest.raises(gpu_devices.GpuDeviceGateError, match=uuids[5]):
        gpu_devices.require_ecc("\n".join(rows), uuids)
    with pytest.raises(gpu_devices.GpuDeviceGateError, match="malformed"):
        gpu_devices.require_ecc(f"{uuids[0]}, Enabled", uuids[:1])


def test_only_a_mode_that_was_read_is_off_and_every_such_gpu_is_named():
    uuids = [f"GPU-0000000{index}-0000-4000-8000-000000000000" for index in range(8)]
    modes = {uuid: "Enabled, Enabled" for uuid in uuids}
    modes[uuids[1]], modes[uuids[2]] = "[N/A], [N/A]", "Enabled, [Unknown Error]"

    def ask():
        gpu_devices.require_ecc("\n".join(f"{uuid}, {mode}" for uuid, mode in modes.items()), uuids)

    with pytest.raises(gpu_devices.GpuDeviceGateError) as unreadable:
        ask()
    assert not isinstance(unreadable.value, gpu_devices.GpuEccOffError)
    assert unreadable.value.gpu_uuids == (uuids[1], uuids[2])
    # A GPU that is off counts more than one that gave no answer.
    modes[uuids[5]], modes[uuids[7]] = "Disabled, Disabled", "Enabled, Disabled"
    with pytest.raises(gpu_devices.GpuEccOffError) as off:
        ask()
    assert off.value.gpu_uuids == (uuids[5], uuids[7])
