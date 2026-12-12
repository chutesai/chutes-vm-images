#!/usr/bin/env python3
"""Regenerate ``tests/fixtures/gpu_guest_cc_state_v1.json``.

The vectors pin the guest confidential-compute document ``chutes.gpu-guest-cc-state`` v1 that the
measured guest signs into every GPU registration and runtime re-attestation: its key set, the NVML
and NSCQ value maps, the posture of each effective multi-GPU mode and its compliant and deviating
readings. ``outcome`` is the guest's verdict and ``api`` the Chutes validator's over the document
alone; the per-GPU NVLE state is guest-local, so an NVLE deviation is invisible to the validator.
The expectations are hand-authored and self-checked against ``chutes_agent.gpu_cc_state`` before
anything is written.

Run from the repository root:

    python tests/fixtures/regenerate_gpu_guest_cc_state_fixture.py [--check]

With ``--check`` it verifies the fixture and writes nothing.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any, Optional

FIXTURES = Path(__file__).resolve().parent
REPO_ROOT = FIXTURES.parents[1]
FIXTURE_NAME = "gpu_guest_cc_state_v1.json"

sys.path[:] = [entry for entry in sys.path if Path(entry or ".").resolve() != FIXTURES]
_AGENT = REPO_ROOT / "src" / "chutes-agent"
if str(_AGENT) not in sys.path:
    sys.path.insert(0, str(_AGENT))

from chutes_agent import gpu_cc_state  # noqa: E402

DOCUMENT_SCHEMA = "chutes.gpu-guest-cc-state"
DOCUMENT_VERSION = 1
DOCUMENT_KEYS = [
    "schema",
    "version",
    "environment",
    "cc_feature",
    "dev_tools_mode",
    "multi_gpu_mode",
    "gpus_ready_state",
    "nvswitches",
]
# wire key -> (NVML field, integer -> value); pynvml NVML_CC_* constants.
NVML_FIELDS = {
    "environment": ("environment", {0: "unavailable", 1: "sim", 2: "prod"}),
    "cc_feature": ("ccFeature", {0: "disabled", 1: "enabled"}),
    "dev_tools_mode": ("devToolsMode", {0: "off", 1: "on"}),
    "multi_gpu_mode": ("multiGpuMode", {0: "none", 1: "protected-pcie", 2: "nvle"}),
    "gpus_ready_state": ("gpus_ready_state", {0: "not-ready", 1: "ready"}),
}
NSCQ_TNVL_STATUS = {
    -1: "unknown",
    0: "disabled",
    1: "enabled",
    2: "failure",
    3: "locked",
}
ADMITTED_TNVL_STATUS = 3
POSTURES = {
    "none": {
        "environment": "prod",
        "cc_feature": "enabled",
        "dev_tools_mode": "off",
        "multi_gpu_mode": "none",
    },
    "protected-pcie": {
        "environment": "prod",
        "cc_feature": "disabled",
        "dev_tools_mode": "off",
        "multi_gpu_mode": "protected-pcie",
    },
    "nvle": {
        "environment": "prod",
        "cc_feature": "enabled",
        "dev_tools_mode": "off",
        "multi_gpu_mode": "nvle",
    },
}
RECORDS = {
    "none": {"multi_gpu_mode": "none", "nvswitch_count": 0},
    "protected-pcie": {"multi_gpu_mode": "protected-pcie", "nvswitch_count": 4},
    "nvle": {"multi_gpu_mode": "nvle", "nvswitch_count": 0},
}
# Synthetic identities: one RTX-like GPU, an H200-like 8-GPU PPCIe baseboard with 4 switches
# and a B200-like 8-GPU NVLink-encrypted baseboard.
NONE_GPUS = ["GPU-00000001-6000-4e1c-9a7d-000000000001"]
PPCIE_GPUS = [f"GPU-{index:08x}-0200-4e1c-9a7d-{index:012x}" for index in range(1, 9)]
NVLE_GPUS = [f"GPU-{index:08x}-b200-4e1c-9a7d-{index:012x}" for index in range(1, 9)]
SWITCHES = [f"SWX-{index:08x}-5a19-4c0d-8e21-{index:012x}" for index in range(1, 5)]
CLAIMED = {"none": NONE_GPUS, "protected-pcie": PPCIE_GPUS, "nvle": NVLE_GPUS}


def _nvml(
    environment: int = 2,
    cc_feature: int = 1,
    dev_tools_mode: int = 0,
    multi_gpu_mode: int = 0,
    ready: int = 0,
    *,
    nvlink_info: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Consistent NVML answers: the checked state, the settings (rc 0) and the ready state."""

    return {
        "binding": "13.580",
        "state": {
            "environment": environment,
            "ccFeature": cc_feature,
            "devToolsMode": dev_tools_mode,
        },
        "settings_return": 0,
        "settings": {
            "environment": environment,
            "ccFeature": cc_feature,
            "devToolsMode": dev_tools_mode,
            "multiGpuMode": multi_gpu_mode,
        },
        "gpus_ready_state": ready,
        "nvlink_info": nvlink_info,
    }


def _nvle_links(**overrides: dict[str, Any]) -> dict[str, Any]:
    """Every claimed B200-like GPU answering ``isNvleEnabled 1``; ``gpu4=...`` overrides."""

    links = {uuid: {"isNvleEnabled": 1} for uuid in NVLE_GPUS}
    for name, answer in overrides.items():
        links[NVLE_GPUS[int(name.removeprefix("gpu")) - 1]] = answer
    return links


def _switches(*statuses: int, uuids: Optional[list[str]] = None) -> dict[str, Any]:
    uuids = SWITCHES[: len(statuses)] if uuids is None else uuids
    return {
        "nvswitches": [
            {"uuid": uuid, "tnvl_status": status}
            for uuid, status in zip(uuids, statuses)
        ]
    }


PPCIE_NVML = _nvml(cc_feature=0, multi_gpu_mode=1)
NVLE_NVML = _nvml(multi_gpu_mode=2, nvlink_info=_nvle_links())
LOCKED = _switches(3, 3, 3, 3)


def _vector(
    name: str,
    record: str,
    outcome: str,
    *,
    nvml: Optional[dict[str, Any]] = None,
    nscq: Optional[dict[str, Any]] = None,
    document: Optional[dict[str, Any]] = None,
    nvle: Optional[dict[str, Any]] = None,
    deviation: Optional[dict[str, Any]] = None,
    claimed: Optional[list[str]] = None,
) -> dict[str, Any]:
    return {
        "name": name,
        "record": record,
        "claimed_gpu_uuids": list(CLAIMED[record] if claimed is None else claimed),
        "nvml": copy.deepcopy(nvml),
        "nscq": copy.deepcopy(nscq),
        "document": copy.deepcopy(document),
        "nvle": copy.deepcopy(nvle),
        "outcome": outcome,
        "deviation": deviation,
    }


def _hand_authored_vectors() -> list[dict[str, Any]]:
    none_document = _derive_document(_nvml(), None)
    nvle_document = _derive_document(NVLE_NVML, None)
    switch = {"uuid": SWITCHES[0], "tnvl_status": 3}
    vectors = [
        # --- compliant readings -----------------------------------------------------
        _vector("none-compliant", "none", "accepted", nvml=_nvml()),
        _vector("none-compliant-ready", "none", "accepted", nvml=_nvml(ready=1)),
        _vector(
            "protected-pcie-compliant",
            "protected-pcie",
            "accepted",
            nvml=PPCIE_NVML,
            nscq=LOCKED,
        ),
        _vector("nvle-compliant", "nvle", "accepted", nvml=NVLE_NVML),
        # --- none record ------------------
        _vector(
            "none-dev-tools-on",
            "none",
            "refused-posture",
            nvml=_nvml(dev_tools_mode=1),
            deviation={"key": "dev_tools_mode", "nvml": 1},
        ),
        _vector(
            "none-cc-feature-disabled",
            "none",
            "refused-posture",
            nvml=_nvml(cc_feature=0),
            deviation={"key": "cc_feature", "nvml": 0},
        ),
        _vector(
            "none-environment-sim",
            "none",
            "refused-posture",
            nvml=_nvml(environment=1),
            deviation={"key": "environment", "nvml": 1},
        ),
        _vector(
            "none-environment-unavailable",
            "none",
            "refused-posture",
            nvml=_nvml(environment=0),
            deviation={"key": "environment", "nvml": 0},
        ),
        _vector(
            "none-multi-gpu-mode-protected-pcie",
            "none",
            "refused-posture",
            nvml=_nvml(multi_gpu_mode=1),
            deviation={"key": "multi_gpu_mode", "nvml": 1},
        ),
        _vector(
            "none-protected-pcie-posture",
            "none",
            "refused-posture",
            nvml=PPCIE_NVML,
            deviation={"key": "cc_feature", "nvml": 0},
        ),
        _vector(
            "none-nvle-posture",
            "none",
            "refused-posture",
            nvml=_nvml(multi_gpu_mode=2),
            deviation={"key": "multi_gpu_mode", "nvml": 2},
        ),
        _vector(
            "none-unknown-environment",
            "none",
            "refused-posture",
            nvml=_nvml(environment=7),
            deviation={"key": "environment", "nvml": 7},
        ),
        _vector(
            "none-unknown-cc-feature",
            "none",
            "refused-posture",
            nvml=_nvml(cc_feature=4),
            deviation={"key": "cc_feature", "nvml": 4},
        ),
        _vector(
            "none-unknown-dev-tools-mode",
            "none",
            "refused-posture",
            nvml=_nvml(dev_tools_mode=9),
            deviation={"key": "dev_tools_mode", "nvml": 9},
        ),
        _vector(
            "none-unknown-multi-gpu-mode",
            "none",
            "refused-posture",
            nvml=_nvml(multi_gpu_mode=3),
            deviation={"key": "multi_gpu_mode", "nvml": 3},
        ),
        _vector(
            "none-unknown-ready-state",
            "none",
            "refused-posture",
            nvml=_nvml(ready=5),
            deviation={"key": "gpus_ready_state", "nvml": 5},
        ),
        _vector(
            "none-settings-nonzero-return-zeroed-struct",
            "none",
            "refused-read",
            # NVML_ERROR_ARGUMENT_VERSION_MISMATCH; the struct stays zeroed, which an
            # unchecked read would take for the compliant multiGpuMode NONE.
            nvml=dict(_nvml(), settings_return=25, settings=None),
            deviation={"call": "nvmlSystemGetConfComputeSettings", "return": 25},
        ),
        _vector(
            "none-settings-state-disagreement",
            "none",
            "refused-read",
            nvml=dict(
                _nvml(),
                settings={
                    "environment": 2,
                    "ccFeature": 0,
                    "devToolsMode": 0,
                    "multiGpuMode": 0,
                },
            ),
            deviation={
                "call": "nvmlSystemGetConfComputeSettings",
                "field": "ccFeature",
            },
        ),
        _vector(
            "none-with-a-switch",
            "none",
            "refused-posture",
            document=dict(none_document, nvswitches=[switch]),
            deviation={"key": "nvswitches", "count": 1},
        ),
        # --- protected-pcie record ----------------------------
        _vector(
            "protected-pcie-cc-feature-enabled",
            "protected-pcie",
            "refused-posture",
            nvml=_nvml(multi_gpu_mode=1),
            nscq=LOCKED,
            deviation={"key": "cc_feature", "nvml": 1},
        ),
        _vector(
            "protected-pcie-dev-tools-on",
            "protected-pcie",
            "refused-posture",
            nvml=_nvml(cc_feature=0, dev_tools_mode=1, multi_gpu_mode=1),
            nscq=LOCKED,
            deviation={"key": "dev_tools_mode", "nvml": 1},
        ),
        *(
            _vector(
                f"protected-pcie-switch-tnvl-{NSCQ_TNVL_STATUS[status]}",
                "protected-pcie",
                "refused-posture",
                nvml=PPCIE_NVML,
                nscq=_switches(3, status, 3, 3),
                deviation={"nvswitch": SWITCHES[1], "tnvl_status": status},
            )
            for status in (-1, 0, 1, 2)
        ),
        _vector(
            "protected-pcie-three-switches",
            "protected-pcie",
            "refused-posture",
            nvml=PPCIE_NVML,
            nscq=_switches(3, 3, 3),
            deviation={"key": "nvswitches", "count": 3},
        ),
        _vector(
            "protected-pcie-duplicate-switch-uuid",
            "protected-pcie",
            "refused-posture",
            nvml=PPCIE_NVML,
            nscq=_switches(
                3, 3, 3, 3, uuids=[SWITCHES[0], SWITCHES[0], SWITCHES[1], SWITCHES[2]]
            ),
            deviation={"key": "nvswitches", "duplicate": SWITCHES[0]},
        ),
        _vector(
            "protected-pcie-none-posture-with-switches",
            "protected-pcie",
            "refused-posture",
            nvml=_nvml(),
            nscq=LOCKED,
            deviation={"key": "cc_feature", "nvml": 1},
        ),
        _vector(
            "protected-pcie-nvle-posture",
            "protected-pcie",
            "refused-posture",
            nvml=_nvml(multi_gpu_mode=2),
            nscq=LOCKED,
            deviation={"key": "cc_feature", "nvml": 1},
        ),
        _vector(
            "protected-pcie-switch-reader-failure",
            "protected-pcie",
            "refused-read",
            nvml=PPCIE_NVML,
            nscq={"error": "chutes-nvswitch-state exited 1"},
            deviation={"call": "chutes-nvswitch-state"},
        ),
        # --- nvle record ------------------------
        _vector(
            "nvle-multi-gpu-mode-none",
            "nvle",
            "refused-posture",
            nvml=_nvml(nvlink_info=_nvle_links()),
            deviation={"key": "multi_gpu_mode", "nvml": 0},
        ),
        _vector(
            "nvle-multi-gpu-mode-protected-pcie",
            "nvle",
            "refused-posture",
            nvml=_nvml(multi_gpu_mode=1, nvlink_info=_nvle_links()),
            deviation={"key": "multi_gpu_mode", "nvml": 1},
        ),
        _vector(
            "nvle-protected-pcie-posture",
            "nvle",
            "refused-posture",
            nvml=_nvml(cc_feature=0, multi_gpu_mode=1, nvlink_info=_nvle_links()),
            deviation={"key": "cc_feature", "nvml": 0},
        ),
        _vector(
            "nvle-cc-feature-disabled",
            "nvle",
            "refused-posture",
            nvml=_nvml(cc_feature=0, multi_gpu_mode=2, nvlink_info=_nvle_links()),
            deviation={"key": "cc_feature", "nvml": 0},
        ),
        _vector(
            "nvle-dev-tools-on",
            "nvle",
            "refused-posture",
            nvml=_nvml(dev_tools_mode=1, multi_gpu_mode=2, nvlink_info=_nvle_links()),
            deviation={"key": "dev_tools_mode", "nvml": 1},
        ),
        _vector(
            "nvle-with-switches",
            "nvle",
            "refused-posture",
            document=dict(nvle_document, nvswitches=[switch]),
            nvle={uuid: 1 for uuid in NVLE_GPUS},
            deviation={"key": "nvswitches", "count": 1},
        ),
        *(
            _vector(
                f"nvle-gpu-nvle-{value}",
                "nvle",
                "refused-posture",
                nvml=_nvml(
                    multi_gpu_mode=2,
                    nvlink_info=_nvle_links(gpu4={"isNvleEnabled": value}),
                ),
                deviation={"gpu": NVLE_GPUS[3], "isNvleEnabled": value},
            )
            for value in (0, 2)
        ),
        _vector(
            "nvle-gpu-not-supported",
            "nvle",
            "refused-read",
            nvml=_nvml(
                multi_gpu_mode=2,
                nvlink_info=_nvle_links(gpu4={"error": "NOT_SUPPORTED"}),
            ),
            deviation={"gpu": NVLE_GPUS[3], "error": "NOT_SUPPORTED"},
        ),
        _vector(
            "nvle-gpu-argument-version-mismatch",
            "nvle",
            "refused-read",
            nvml=_nvml(
                multi_gpu_mode=2,
                nvlink_info=_nvle_links(gpu4={"error": "ARGUMENT_VERSION_MISMATCH"}),
            ),
            deviation={"gpu": NVLE_GPUS[3], "error": "ARGUMENT_VERSION_MISMATCH"},
        ),
        _vector(
            "nvle-binding-without-nvlink-info",
            "nvle",
            "refused-read",
            nvml=dict(NVLE_NVML, binding="12.550"),
            deviation={"gpu": NVLE_GPUS[0], "binding": "12.550"},
        ),
        _vector(
            "nvle-unknown-gpu-uuid",
            "nvle",
            "refused-read",
            nvml=_nvml(
                multi_gpu_mode=2,
                nvlink_info=_nvle_links(gpu8={"handle_error": "NOT_FOUND"}),
            ),
            deviation={"gpu": NVLE_GPUS[7], "error": "NOT_FOUND"},
        ),
        _vector(
            "nvle-partial-nvle-map",
            "nvle",
            "refused-posture",
            document=nvle_document,
            nvle={uuid: 1 for uuid in NVLE_GPUS[:7]},
            deviation={"key": "nvle", "missing": [NVLE_GPUS[7]]},
        ),
        _vector(
            "nvle-empty-nvle-map",
            "nvle",
            "refused-posture",
            document=nvle_document,
            nvle={},
            deviation={"key": "nvle", "missing": list(NVLE_GPUS)},
        ),
    ]
    return vectors


def _derive_document(
    nvml: dict[str, Any], nscq: Optional[dict[str, Any]]
) -> dict[str, Any]:
    """The wire document a reading yields (this file's own vocabulary)."""

    values = dict(nvml["state"])
    values["multiGpuMode"] = nvml["settings"]["multiGpuMode"]
    values["gpus_ready_state"] = nvml["gpus_ready_state"]
    document: dict[str, Any] = {"schema": DOCUMENT_SCHEMA, "version": DOCUMENT_VERSION}
    for key, (nvml_field, table) in NVML_FIELDS.items():
        document[key] = table.get(values[nvml_field], "unknown")
    switches = (nscq or {}).get("nvswitches") or []
    document["nvswitches"] = sorted(
        (dict(item) for item in switches), key=lambda item: item["uuid"]
    )
    return {key: document[key] for key in DOCUMENT_KEYS}


def _api_verdict(record: str, document: dict[str, Any]) -> str:
    """The Chutes validator's posture rule over the document alone (no per-GPU NVLE)."""

    record_value = RECORDS[record]
    if any(document[key] != value for key, value in POSTURES[record].items()):
        return "refuse"
    if document["gpus_ready_state"] not in {"not-ready", "ready"}:
        return "refuse"
    switches = document["nvswitches"]
    if record != "protected-pcie":
        return "refuse" if switches else "accept"
    uuids = [item["uuid"] for item in switches]
    if len(switches) != record_value["nvswitch_count"] or len(set(uuids)) != len(uuids):
        return "refuse"
    if any(item["tnvl_status"] != ADMITTED_TNVL_STATUS for item in switches):
        return "refuse"
    return "accept"


def _reads_to_a_document(vector: dict[str, Any]) -> bool:
    nvml = vector["nvml"]
    if nvml["settings_return"] != 0 or nvml["settings"] is None:
        return False
    settings = nvml["settings"]
    if any(
        settings[field] != nvml["state"][field]
        for field in ("environment", "ccFeature", "devToolsMode")
    ):
        return False
    if vector["record"] == "protected-pcie" and "error" in (vector["nscq"] or {}):
        return False
    if vector["record"] == "nvle":
        if nvml["binding"] != "13.580":
            return False
        links = nvml["nvlink_info"] or {}
        if any("isNvleEnabled" not in links.get(uuid, {}) for uuid in NVLE_GPUS):
            return False
    return True


def build_fixture() -> dict[str, Any]:
    vectors = _hand_authored_vectors()
    for vector in vectors:
        if vector["nvml"] is not None:
            if vector["nscq"] is not None and vector["record"] != "protected-pcie":
                raise SystemExit(
                    f"{vector['name']}: only a protected-pcie read reads NSCQ"
                )
            if _reads_to_a_document(vector):
                vector["document"] = _derive_document(
                    vector["nvml"],
                    vector["nscq"] if vector["record"] == "protected-pcie" else None,
                )
            if (vector["document"] is None) != (vector["outcome"] == "refused-read"):
                raise SystemExit(
                    f"{vector['name']}: read outcome and document disagree"
                )
        elif vector["document"] is None or vector["outcome"] != "refused-posture":
            raise SystemExit(
                f"{vector['name']}: a document-only vector needs a document"
            )
        vector["api"] = (
            None
            if vector["document"] is None
            else _api_verdict(vector["record"], vector["document"])
        )
    names = [vector["name"] for vector in vectors]
    if len(names) != len(set(names)):
        raise SystemExit("vector names are not unique")
    return {
        "schema": "chutes.gpu-guest-cc-state-vectors",
        "version": 1,
        "document": {
            "schema": DOCUMENT_SCHEMA,
            "version": DOCUMENT_VERSION,
            "keys": list(DOCUMENT_KEYS),
        },
        "nvml_values": {
            key: {str(number): value for number, value in table.items()}
            for key, (_field, table) in NVML_FIELDS.items()
        },
        "nvml_fields": {key: field for key, (field, _table) in NVML_FIELDS.items()},
        "nscq_tnvl_status": {
            str(number): value for number, value in NSCQ_TNVL_STATUS.items()
        },
        "admitted_tnvl_status": ADMITTED_TNVL_STATUS,
        "postures": copy.deepcopy(POSTURES),
        "records": copy.deepcopy(RECORDS),
        "vectors": vectors,
    }


def _state(vector: dict[str, Any]) -> gpu_cc_state.GuestCcState:
    document = vector["document"]
    nvle = vector["nvle"]
    raw: dict[str, Any] = {}
    nvml = vector["nvml"]
    if nvml is not None:
        values = dict(nvml["state"])
        values["multiGpuMode"] = nvml["settings"]["multiGpuMode"]
        values["gpus_ready_state"] = nvml["gpus_ready_state"]
        raw = {key: values[field] for key, (field, _table) in NVML_FIELDS.items()}
        if vector["record"] == "nvle":
            nvle = {
                uuid: answer["isNvleEnabled"]
                for uuid, answer in (nvml["nvlink_info"] or {}).items()
            }
    return gpu_cc_state.GuestCcState(
        environment=document["environment"],
        cc_feature=document["cc_feature"],
        dev_tools_mode=document["dev_tools_mode"],
        multi_gpu_mode=document["multi_gpu_mode"],
        gpus_ready_state=document["gpus_ready_state"],
        nvswitches=tuple(dict(item) for item in document["nvswitches"]),
        nvle=nvle,
        raw=raw,
    )


def self_check(fixture: dict[str, Any]) -> None:
    """The vectors agree with ``chutes_agent.gpu_cc_state``."""

    if tuple(fixture["document"]["keys"]) != gpu_cc_state.WIRE_KEYS:
        raise SystemExit("document key set differs from gpu_cc_state.WIRE_KEYS")
    if (DOCUMENT_SCHEMA, DOCUMENT_VERSION) != (
        gpu_cc_state.GUEST_CC_STATE_SCHEMA,
        gpu_cc_state.GUEST_CC_STATE_VERSION,
    ):
        raise SystemExit("document schema/version differ from gpu_cc_state")
    if {key: table for key, (_f, table) in NVML_FIELDS.items()} != (
        gpu_cc_state.VOCABULARIES
    ):
        raise SystemExit("NVML value maps differ from gpu_cc_state.VOCABULARIES")
    if NSCQ_TNVL_STATUS != gpu_cc_state.NSCQ_TNVL_STATES or ADMITTED_TNVL_STATUS != (
        gpu_cc_state.NSCQ_TNVL_LOCKED
    ):
        raise SystemExit("NSCQ TNVL map differs from gpu_cc_state")
    if POSTURES != gpu_cc_state.EXPECTED_POSTURES:
        raise SystemExit("postures differ from gpu_cc_state.EXPECTED_POSTURES")
    for vector in fixture["vectors"]:
        if vector["document"] is None:
            continue
        state = _state(vector)
        if gpu_cc_state.wire_document(state) != vector["document"]:
            raise SystemExit(f"{vector['name']}: wire_document differs")
        record = fixture["records"][vector["record"]]
        try:
            gpu_cc_state.require_expected_cc_state(
                state,
                multi_gpu_mode=record["multi_gpu_mode"],
                nvswitch_count=record["nvswitch_count"],
                gpu_uuids=vector["claimed_gpu_uuids"],
            )
        except gpu_cc_state.GpuCcStateError:
            accepted = False
        else:
            accepted = True
        if accepted != (vector["outcome"] == "accepted"):
            raise SystemExit(f"{vector['name']}: gpu_cc_state accepted={accepted}")
        if vector["outcome"] == "accepted" and vector["api"] != "accept":
            raise SystemExit(f"{vector['name']}: a compliant reading the Chutes validator refuses")


def render(fixture: dict[str, Any]) -> bytes:
    return (
        json.dumps(fixture, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    ).encode("ascii")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--check", action="store_true", help="verify the fixture; write nothing"
    )
    args = parser.parse_args(argv)
    fixture = build_fixture()
    self_check(fixture)
    payload = render(fixture)
    path = FIXTURES / FIXTURE_NAME
    if args.check:
        current = path.read_bytes() if path.is_file() else None
        if current != payload:
            print(f"MISMATCH {path}")
            return 1
        print(f"ok {path}")
    else:
        path.write_bytes(payload)
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
