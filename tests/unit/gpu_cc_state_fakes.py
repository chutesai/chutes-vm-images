"""Test doubles for the measured guest CC-state reads.

``install`` replaces only the host-facing seams of ``chutes_agent.gpu_cc_state`` (the measured
artifact source, the NVML reader and the GPUs-ready set), so the posture requirement itself runs at
every read site, and records the arguments of every read.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Callable, Optional

from chutes_agent import gpu_cc_state

FIXTURE = (
    Path(__file__).resolve().parents[1] / "fixtures" / "gpu_guest_cc_state_v1.json"
)
VECTORS = {
    vector["name"]: vector for vector in json.loads(FIXTURE.read_text())["vectors"]
}
COMPLIANT = {
    "none": "none-compliant",
    "protected-pcie": "protected-pcie-compliant",
    "nvle": "nvle-compliant",
}
DEFAULT_SWITCHES = {"none": 0, "protected-pcie": 4, "nvle": 0}


def compliant_document(mode: str = "none") -> dict[str, Any]:
    return copy.deepcopy(VECTORS[COMPLIANT[mode]]["document"])


def state_from_document(
    document: dict[str, Any], nvle: Optional[dict[str, int]] = None
) -> gpu_cc_state.GuestCcState:
    return gpu_cc_state.GuestCcState(
        environment=document["environment"],
        cc_feature=document["cc_feature"],
        dev_tools_mode=document["dev_tools_mode"],
        multi_gpu_mode=document["multi_gpu_mode"],
        gpus_ready_state=document["gpus_ready_state"],
        nvswitches=tuple(dict(item) for item in document["nvswitches"]),
        nvle=nvle,
    )


def compliant_state(mode: str, gpu_uuids) -> gpu_cc_state.GuestCcState:
    nvle = {uuid: 1 for uuid in gpu_uuids} if mode == "nvle" else None
    return state_from_document(compliant_document(mode), nvle)


class _EveryProfile(dict):
    """A measured ``profiles`` map that resolves any profile id to one record."""

    def __init__(self, record: dict[str, Any]):
        super().__init__()
        self._record = record

    def get(self, key, default=None):
        return dict(self._record)


def measured_source(mode: str = "none", nvswitch_count: Optional[int] = None) -> dict:
    count = DEFAULT_SWITCHES[mode] if nvswitch_count is None else nvswitch_count
    return {
        "profiles": _EveryProfile(
            {
                "status": "active",
                "multi_gpu_mode": mode,
                "nvswitch_count": count,
                "expected_gpu_identifiers": ["fixture"],
            }
        )
    }


class RecordedReads(list):
    """The recorded reads (compares as a plain list); ``ready_sets`` counts the GPUs-ready sets
    the code under test made; the NVML set itself is stubbed."""

    def __init__(self) -> None:
        super().__init__()
        self.ready_sets = 0


def install(
    monkeypatch,
    *,
    mode: str = "none",
    nvswitch_count: Optional[int] = None,
    states: Optional[list[gpu_cc_state.GuestCcState]] = None,
    reader: Optional[Callable[..., gpu_cc_state.GuestCcState]] = None,
) -> RecordedReads:
    """Patch the measured source, the NVML reader and the ready set; return the recorded reads.

    ``states`` scripts successive readings (compliant for the mode once exhausted); ``reader``
    replaces the reading entirely (it receives the reader's keyword arguments).
    """

    reads = RecordedReads()
    scripted = list(states or [])
    source = measured_source(mode, nvswitch_count)
    monkeypatch.setattr(gpu_cc_state, "load_artifact_source", lambda path=None: source)

    def read(
        *, multi_gpu_mode, nvswitch_count, gpu_uuids, nvml=None, nvswitch_reader=None
    ):
        reads.append(
            {
                "multi_gpu_mode": multi_gpu_mode,
                "nvswitch_count": nvswitch_count,
                "gpu_uuids": list(gpu_uuids),
            }
        )
        if reader is not None:
            return reader(
                multi_gpu_mode=multi_gpu_mode,
                nvswitch_count=nvswitch_count,
                gpu_uuids=gpu_uuids,
            )
        if scripted:
            return scripted.pop(0)
        return compliant_state(multi_gpu_mode, gpu_uuids)

    monkeypatch.setattr(gpu_cc_state, "read_guest_cc_state", read)

    def set_ready(nvml=None):
        reads.ready_sets += 1

    monkeypatch.setattr(gpu_cc_state, "set_gpus_ready_state", set_ready)
    return reads
