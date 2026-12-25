"""The GPU device gate (``chutes_agent.gpu_devices``): device checks, boot evidence and a CDI
specification for the assigned GPUs only."""

import base64
import hashlib
import json
import re
import subprocess
from pathlib import Path

import pytest
from chutes_agent.gpu_claims import canonical_gpu_claim_bytes, parse_exact_gpu_claims
from chutes_agent.gpu_devices import (
    GpuDeviceGateError,
    GpuFabricError,
    assigned_cdi_document,
    bind_workload_evidence,
    boot_nonce_sha256,
    device_readiness_document,
    fabric_manager_active,
    parse_nvidia_inventory,
    parse_verified_launch_state,
    require_clean_cdi_directories,
    validate_devices,
)

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"

UUIDS = [f"GPU-00000000-0000-0000-0000-{index:012x}" for index in range(1, 3)]
BDFS = [f"0000:{index:02x}:00.0" for index in range(1, 3)]


def _v1_claims() -> dict:
    return json.loads((FIXTURES / "gpu_launch_claims_v1.json").read_text())


def _workload_fixture() -> dict:
    return json.loads(
        (FIXTURES / "gpu_workload_launch_claims_v1.json").read_text(encoding="ascii")
    )


def _v1_envelope(claims: dict) -> dict:
    canonical = canonical_gpu_claim_bytes(parse_exact_gpu_claims(claims))
    return {
        "schema": "chutes.gpu-signed-launch-claims",
        "version": 1,
        "algorithm": "ES256",
        "key_id": "ab" * 32,
        "key_epoch": 1,
        "claims": claims,
        "claims_sha256": hashlib.sha256(canonical).hexdigest(),
        "signature": base64.b64encode(b"\x01" * 70).decode("ascii"),
    }


def test_assigned_cdi_removes_all_and_keeps_exact_uuid_names():
    generated = {
        "cdiVersion": "0.8.0",
        "kind": "nvidia.com/gpu",
        "devices": [
            {"name": "all", "containerEdits": {}},
            *[
                {"name": uuid, "containerEdits": {"env": [f"GPU={uuid}"]}}
                for uuid in UUIDS
            ],
        ],
    }

    document, qualified = assigned_cdi_document(generated, UUIDS)

    assert [item["name"] for item in document["devices"]] == UUIDS
    assert qualified == [f"nvidia.com/gpu={uuid}" for uuid in UUIDS]
    assert all(not item.endswith("=all") for item in qualified)


def test_assigned_cdi_rejects_index_aliases():
    generated = {
        "kind": "nvidia.com/gpu",
        "devices": [
            {"name": UUIDS[0]},
            {"name": UUIDS[1]},
            {"name": "0"},
        ],
    }
    with pytest.raises(GpuDeviceGateError, match="unknown"):
        assigned_cdi_document(generated, UUIDS)


def test_device_gate_requires_exact_bdf_uuid_driver_and_fabric():
    # A version-3 artifact-source record in protected-pcie mode: the guest Fabric Manager runs
    # and every GPU must be registered with the fabric.
    inventory = parse_nvidia_inventory(
        "\n".join(
            f"{bdf}, {uuid}, 595.71.05, NVIDIA H200"
            for bdf, uuid in zip(BDFS, UUIDS, strict=True)
        )
    )
    claims = {
        "gpu_bdfs": BDFS,
        "gpu_uuids": UUIDS,
        "gpu_identifiers": ["h200", "h200"],
        "gpu_profile_id": "h200-test",
    }
    source = {
        "nvidia_driver_version": "595.71.05",
        "profiles": {
            "h200-test": {
                "status": "active",
                "multi_gpu_mode": "protected-pcie",
                "nvswitch_count": 4,
                "expected_gpu_identifiers": ["h200"],
            }
        },
    }

    validate_devices(
        claims,
        source,
        inventory,
        {uuid: ("Completed", "Success") for uuid in UUIDS},
        fabric_manager_active=True,
    )

    inventory[0]["driver_version"] = "610.0"
    with pytest.raises(GpuDeviceGateError, match="driver"):
        validate_devices(
            claims,
            source,
            inventory,
            {uuid: ("Completed", "Success") for uuid in UUIDS},
            fabric_manager_active=True,
        )


def _rtx_inputs():
    inventory = parse_nvidia_inventory(
        "\n".join(
            f"{bdf}, {uuid}, 595.71.05, " "NVIDIA RTX PRO 6000 Blackwell Server Edition"
            for bdf, uuid in zip(BDFS, UUIDS, strict=True)
        )
    )
    claims = {
        "gpu_bdfs": BDFS,
        "gpu_uuids": UUIDS,
        "gpu_identifiers": ["rtxpro6000", "rtxpro6000"],
        "gpu_profile_id": "rtxpro6000-8gpu",
    }
    source = {
        "nvidia_driver_version": "595.71.05",
        "profiles": {
            "rtxpro6000-8gpu": {
                "status": "active",
                "multi_gpu_mode": "none",
                "nvswitch_count": 0,
                "expected_gpu_identifiers": ["rtxpro6000"],
            }
        },
    }
    return claims, source, inventory


def test_fabric_manager_gate_fails_closed_in_both_directions():
    """The guest Fabric Manager (FM) rule keys on the measured record's multi-GPU mode."""

    claims, source, inventory = _rtx_inputs()
    record = source["profiles"]["rtxpro6000-8gpu"]
    completed = {uuid: ("Completed", "Success") for uuid in UUIDS}

    # none (PCIe-only): the guest Fabric Manager must be inactive.
    validate_devices(claims, source, inventory, {}, fabric_manager_active=False)
    with pytest.raises(GpuFabricError, match="must run without it"):
        validate_devices(claims, source, inventory, {}, fabric_manager_active=True)

    # protected-pcie: the guest Fabric Manager must be active and every GPU registered.
    record.update(multi_gpu_mode="protected-pcie", nvswitch_count=4)
    with pytest.raises(GpuFabricError, match="not active"):
        validate_devices(
            claims, source, inventory, completed, fabric_manager_active=False
        )
    validate_devices(claims, source, inventory, completed, fabric_manager_active=True)
    with pytest.raises(GpuFabricError, match="fabric is not ready"):
        validate_devices(claims, source, inventory, {}, fabric_manager_active=True)

    # nvle: the host FM manages the NVLink fabric, so the guest FM stays inactive
    # while every GPU's fabric registration must still be complete.
    record.update(multi_gpu_mode="nvle", nvswitch_count=0)
    validate_devices(claims, source, inventory, completed, fabric_manager_active=False)
    validate_devices(
        claims,
        source,
        inventory,
        {uuid: ("Completed", "NVML_SUCCESS") for uuid in UUIDS},
        fabric_manager_active=False,
    )
    with pytest.raises(GpuFabricError, match="must run without it"):
        validate_devices(
            claims, source, inventory, completed, fabric_manager_active=True
        )
    with pytest.raises(GpuFabricError, match="fabric is not ready"):
        validate_devices(
            claims,
            source,
            inventory,
            {UUIDS[0]: ("Completed", "Success"), UUIDS[1]: ("In Progress", "N/A")},
            fabric_manager_active=False,
        )

    # A record without a valid mode (a bare fabric_manager_required flag, an unknown mode) fails closed.
    for broken in ({"fabric_manager_required": False}, {"multi_gpu_mode": "nvlink"}):
        source["profiles"]["rtxpro6000-8gpu"] = {
            "expected_gpu_identifiers": ["rtxpro6000"],
            **broken,
        }
        with pytest.raises(GpuDeviceGateError, match="no valid multi-GPU mode"):
            validate_devices(
                claims, source, inventory, completed, fabric_manager_active=False
            )


def test_fabric_manager_probe_reports_inactive_without_raising():
    def runner(argv, **kwargs):
        assert argv == ["systemctl", "is-active", "nvidia-fabricmanager"]
        return subprocess.CompletedProcess(argv, 3, stdout="inactive\n", stderr="")

    assert fabric_manager_active(runner=runner) is False

    def active_runner(argv, **kwargs):
        return subprocess.CompletedProcess(argv, 0, stdout="active\n", stderr="")

    assert fabric_manager_active(runner=active_runner) is True

    def broken_runner(argv, **kwargs):
        raise OSError("no systemctl")

    with pytest.raises(GpuDeviceGateError, match="systemctl"):
        fabric_manager_active(runner=broken_runner)


def test_parse_verified_launch_state_dispatches_on_envelope_schema():
    fixture = _workload_fixture()
    claims, claims_sha256 = parse_verified_launch_state(fixture["signed_envelope"])
    assert claims == fixture["claims"]
    assert claims_sha256 == fixture["signed_envelope"]["claims_sha256"]

    v1_claims = _v1_claims()
    v1_envelope = _v1_envelope(v1_claims)
    parsed, parsed_sha256 = parse_verified_launch_state(v1_envelope)
    assert parsed == v1_claims
    assert parsed_sha256 == v1_envelope["claims_sha256"]

    with pytest.raises(GpuDeviceGateError, match="schema is unknown"):
        parse_verified_launch_state(
            {**fixture["signed_envelope"], "schema": "chutes.gpu-signed.v9"}
        )
    with pytest.raises(GpuDeviceGateError, match="must be an object"):
        parse_verified_launch_state([fixture["signed_envelope"]])

    # Each envelope schema accepts only its own claims lineage: cross-carried
    # claims fail the exact model closed in both directions.
    with pytest.raises(ValueError):
        parse_verified_launch_state(
            {**fixture["signed_envelope"], "schema": "chutes.gpu-signed-launch-claims"}
        )
    with pytest.raises(ValueError):
        parse_verified_launch_state(
            {
                **v1_envelope,
                "schema": "chutes.gpu-signed-workload-launch-claims.v1",
            }
        )


def test_device_readiness_document_is_lineage_versioned_and_byte_stable():
    """Readiness version 3 in both lineages: no boot evidence, and ``boot_nonce_sha256``
    names the per-boot collection nonce."""

    digest = boot_nonce_sha256("11" * 32)
    assert digest == hashlib.sha256(b"\x11" * 32).hexdigest()
    v1_claims = _v1_claims()
    qualified = [f"nvidia.com/gpu={uuid}" for uuid in v1_claims["gpu_uuids"]]

    v1_document = device_readiness_document(v1_claims, qualified, digest)
    assert v1_document == {
        "schema": "chutes.gpu-device-readiness",
        "version": 3,
        "reservation_id": v1_claims["reservation_id"],
        "gpu_bdfs": v1_claims["gpu_bdfs"],
        "gpu_uuids": v1_claims["gpu_uuids"],
        "qualified_cdi_devices": qualified,
        "topology_fingerprint": v1_claims["topology_fingerprint"],
        "boot_nonce_sha256": digest,
    }

    workload_claims = _workload_fixture()["claims"]
    workload_qualified = [
        f"nvidia.com/gpu={uuid}" for uuid in workload_claims["gpu_uuids"]
    ]
    workload_document = device_readiness_document(
        workload_claims, workload_qualified, digest
    )
    assert workload_document == {
        "schema": "chutes.gpu-device-readiness",
        "version": 3,
        "lease_id": workload_claims["lease_id"],
        "lease_generation": workload_claims["lease_generation"],
        "gpu_bdfs": workload_claims["gpu_bdfs"],
        "gpu_uuids": workload_claims["gpu_uuids"],
        "qualified_cdi_devices": workload_qualified,
        "topology_fingerprint": workload_claims["topology_fingerprint"],
        "boot_nonce_sha256": digest,
    }
    assert "reservation_id" not in workload_document
    assert "lease_id" not in v1_document and "lease_generation" not in (v1_document)
    assert "evidence" not in v1_document and "evidence" not in workload_document


def _workload_source(claims: dict) -> dict:
    return {
        "nvidia_driver_version": "595.71.05",
        "profiles": {
            claims["profile_id"]: {
                "status": "active",
                "multi_gpu_mode": "none",
                "nvswitch_count": 0,
                "expected_gpu_identifiers": ["rtxpro6000"],
            }
        },
    }


def _guest_inventory(rows: list[tuple[str, str]]):
    """A REALISTIC guest view: NVIDIA devices at their GUEST PCI slots."""

    return parse_nvidia_inventory(
        "\n".join(
            f"{bdf}, {uuid}, 595.71.05, " "NVIDIA RTX PRO 6000 Blackwell Server Edition"
            for bdf, uuid in rows
        )
    )


def test_device_gate_validates_workload_lease_claims_by_profile_id():
    claims = _workload_fixture()["claims"]
    source = _workload_source(claims)
    # The guest sees its assigned UUIDs at the shape's deterministic guest
    # slots, never at the claims' physical host BDFs.
    inventory = _guest_inventory(
        list(zip(claims["expected_guest_pci_slots"], claims["gpu_uuids"], strict=True))
    )

    validate_devices(claims, source, inventory, {}, fabric_manager_active=False)

    with pytest.raises(GpuDeviceGateError, match="identifiers differ"):
        validate_devices(
            {**claims, "gpu_identifiers": ["b200", "b200"]},
            source,
            inventory,
            {},
            fabric_manager_active=False,
        )
    inventory[0]["uuid"] = "GPU-00000009-aaaa-bbbb-cccc-dddddddd0009"
    with pytest.raises(GpuDeviceGateError, match="differs from the signed"):
        validate_devices(claims, source, inventory, {}, fabric_manager_active=False)


def test_workload_device_gate_rejects_host_bdf_shaped_inventory():
    """A guest view at the claims' host BDFs is a mapping violation.

    Comparing the guest bus against physical host BDFs would pass only for an
    inventory no real guest can present.
    """

    claims = _workload_fixture()["claims"]
    inventory = _guest_inventory(
        list(zip(claims["gpu_bdfs"], claims["gpu_uuids"], strict=True))
    )
    with pytest.raises(GpuDeviceGateError, match="workload slot map"):
        validate_devices(
            claims, _workload_source(claims), inventory, {}, fabric_manager_active=False
        )


def test_workload_device_gate_rejects_every_positional_violation():
    claims = _workload_fixture()["claims"]
    source = _workload_source(claims)
    slots = claims["expected_guest_pci_slots"]
    uuids = claims["gpu_uuids"]

    # Device at the wrong guest slot.
    wrong_slot = _guest_inventory([("0000:05:00.0", uuids[0]), (slots[1], uuids[1])])
    with pytest.raises(GpuDeviceGateError, match="workload slot map"):
        validate_devices(claims, source, wrong_slot, {}, fabric_manager_active=False)

    # Reordered devices: both UUIDs present, swapped across the slots.
    reordered = _guest_inventory([(slots[0], uuids[1]), (slots[1], uuids[0])])
    with pytest.raises(GpuDeviceGateError, match="workload slot map"):
        validate_devices(claims, source, reordered, {}, fabric_manager_active=False)

    # Extra visible device beyond the assigned set.
    extra = _guest_inventory(
        [
            (slots[0], uuids[0]),
            (slots[1], uuids[1]),
            ("0000:03:00.0", "GPU-00000009-aaaa-bbbb-cccc-dddddddd0009"),
        ]
    )
    with pytest.raises(GpuDeviceGateError, match="workload slot map"):
        validate_devices(claims, source, extra, {}, fabric_manager_active=False)

    # Missing device.
    missing = _guest_inventory([(slots[0], uuids[0])])
    with pytest.raises(GpuDeviceGateError, match="workload slot map"):
        validate_devices(claims, source, missing, {}, fabric_manager_active=False)

    # Right slots, wrong UUID at one of them.
    wrong_uuid = _guest_inventory(
        [(slots[0], uuids[0]), (slots[1], "GPU-00000009-aaaa-bbbb-cccc-dddddddd0009")]
    )
    with pytest.raises(GpuDeviceGateError, match="workload slot map"):
        validate_devices(claims, source, wrong_uuid, {}, fabric_manager_active=False)


def test_workload_device_gate_rekeys_aligned_tuples_by_host_bdf_rank():
    """UUID sort order != host BDF order: the slot plan follows BDF rank.

    The claims arrays are aligned on the sorted UUIDs, but QEMU attaches the leased host BDFs in
    ascending order, so a uuid[0] on the larger host BDF appears at the second guest slot.
    """

    claims = dict(_workload_fixture()["claims"])
    claims["gpu_bdfs"] = ["0000:2a:00.0", "0000:17:00.0"]
    uuids = claims["gpu_uuids"]
    slots = claims["expected_guest_pci_slots"]
    source = _workload_source(claims)

    correct = _guest_inventory([(slots[0], uuids[1]), (slots[1], uuids[0])])
    validate_devices(claims, source, correct, {}, fabric_manager_active=False)

    naive = _guest_inventory([(slots[0], uuids[0]), (slots[1], uuids[1])])
    with pytest.raises(GpuDeviceGateError, match="workload slot map"):
        validate_devices(claims, source, naive, {}, fabric_manager_active=False)


def test_bind_workload_evidence_is_positional_per_device():
    """Fresh guest evidence covers the exact visible UUID set with unique certs."""

    claims = _workload_fixture()["claims"]
    certificates = [b"cert-one", b"cert-two"]
    evidence = [
        {"certificate": base64.b64encode(item).decode("ascii")} for item in certificates
    ]
    nvml_order = list(claims["gpu_uuids"])

    bind_workload_evidence(claims, evidence, nvml_order)

    with pytest.raises(GpuDeviceGateError, match="assigned UUID set"):
        bind_workload_evidence(
            claims,
            evidence,
            [nvml_order[0], "GPU-00000009-aaaa-bbbb-cccc-dddddddd0009"],
        )

    with pytest.raises(GpuDeviceGateError, match="evidence count"):
        bind_workload_evidence(claims, evidence[:1], nvml_order)

    with pytest.raises(GpuDeviceGateError, match="certificate is missing"):
        bind_workload_evidence(claims, [evidence[0], {"certificate": 7}], nvml_order)

    with pytest.raises(GpuDeviceGateError, match="repeats a certificate identity"):
        bind_workload_evidence(claims, [evidence[0], evidence[0]], nvml_order)


def test_cdi_gate_rejects_every_extra_spec(tmp_path):
    defaults = tmp_path / "default-cdi"
    assigned = tmp_path / "assigned"
    defaults.mkdir()
    (defaults / "evil.json").write_text("{}")
    with pytest.raises(GpuDeviceGateError, match="untrusted extra"):
        require_clean_cdi_directories(
            assigned / "nvidia.json",
            default_directories=(defaults,),
        )
    (defaults / "evil.json").unlink()
    assigned.mkdir()
    (assigned / "extra.json").write_text("{}")
    with pytest.raises(GpuDeviceGateError, match="extra specifications"):
        require_clean_cdi_directories(
            assigned / "nvidia.json",
            default_directories=(defaults,),
        )


def test_cdi_gate_tolerates_only_its_own_output_in_the_dynamic_default(tmp_path):
    # The assigned spec lives in a CDI default directory (podman reads specs from the
    # defaults), so the gate must accept its own earlier output there and nothing else.
    static = tmp_path / "etc-cdi"
    dynamic = tmp_path / "run-cdi"
    output = dynamic / "nvidia.json"
    require_clean_cdi_directories(output, default_directories=(static, dynamic))
    assert dynamic.is_dir()
    output.write_text("{}")
    require_clean_cdi_directories(output, default_directories=(static, dynamic))
    (dynamic / "nvidia.yaml").write_text("{}")
    with pytest.raises(GpuDeviceGateError, match="untrusted extra"):
        require_clean_cdi_directories(output, default_directories=(static, dynamic))
    (dynamic / "nvidia.yaml").unlink()
    static.mkdir()
    (static / "all.yaml").write_text("{}")
    with pytest.raises(GpuDeviceGateError, match="untrusted extra"):
        require_clean_cdi_directories(output, default_directories=(static, dynamic))


def test_cdi_default_output_is_a_podman_default_directory():
    from chutes_agent.gpu_devices import DEFAULT_CDI_DIRECTORIES, DEFAULT_CDI_OUTPUT

    assert DEFAULT_CDI_OUTPUT.parent in DEFAULT_CDI_DIRECTORIES
    assert DEFAULT_CDI_OUTPUT.suffix == ".json"


def _generated_spec(**edits_extra):
    device_edits = {
        "deviceNodes": [{"path": "/dev/nvidia0", "hostPath": "/dev/nvidia0"}],
        **edits_extra,
    }
    return {
        "cdiVersion": "0.7.0",
        "kind": "nvidia.com/gpu",
        "devices": [
            {
                "name": "GPU-00000001-aaaa-bbbb-cccc-dddddddd0001",
                "containerEdits": device_edits,
            },
            {
                "name": "all",
                "containerEdits": {"deviceNodes": [{"path": "/dev/nvidia0"}]},
            },
        ],
        "containerEdits": {
            "env": ["NVIDIA_VISIBLE_DEVICES=void"],
            "deviceNodes": [{"path": "/dev/nvidiactl", "hostPath": "/dev/nvidiactl"}],
            "hooks": [
                {
                    "hookName": "createContainer",
                    "path": "/usr/bin/nvidia-cdi-hook",
                    "args": ["nvidia-cdi-hook", "update-ldcache"],
                    "env": ["NVIDIA_CTK_DEBUG=false"],
                }
            ],
            "mounts": [
                {
                    "hostPath": "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
                    "containerPath": "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
                    "options": ["ro", "nosuid", "nodev", "bind"],
                }
            ],
            "additionalGids": [44],
        },
    }


def test_assigned_cdi_document_is_reduced_to_the_runtime_schema():
    from chutes_agent.gpu_devices import RUNTIME_MAX_CDI_VERSION, assigned_cdi_document

    # The toolkit stamps 0.7.0 for the group injection; the runtime document stays at 0.6.0 or below.
    generated = _generated_spec(additionalGids=[44], intelRdt={"closID": "x"})
    document, qualified = assigned_cdi_document(
        generated, ["GPU-00000001-aaaa-bbbb-cccc-dddddddd0001"]
    )
    assert qualified == ["nvidia.com/gpu=GPU-00000001-aaaa-bbbb-cccc-dddddddd0001"]
    assert document["cdiVersion"] == "0.5.0"
    assert tuple(map(int, document["cdiVersion"].split("."))) <= tuple(
        map(int, RUNTIME_MAX_CDI_VERSION.split("."))
    )
    assert [d["name"] for d in document["devices"]] == [
        "GPU-00000001-aaaa-bbbb-cccc-dddddddd0001"
    ]
    assert "additionalGids" not in document["containerEdits"]
    assert "additionalGids" not in document["devices"][0]["containerEdits"]
    assert "intelRdt" not in document["devices"][0]["containerEdits"]
    assert document["containerEdits"]["hooks"][0]["env"] == ["NVIDIA_CTK_DEBUG=false"]
    assert document["containerEdits"]["mounts"][0]["options"] == [
        "ro",
        "nosuid",
        "nodev",
        "bind",
    ]
    assert (
        document["devices"][0]["containerEdits"]["deviceNodes"][0]["hostPath"]
        == "/dev/nvidia0"
    )


def test_assigned_cdi_document_keeps_a_toolkit_stamp_within_the_runtime_range():
    from chutes_agent.gpu_devices import assigned_cdi_document

    generated = _generated_spec()
    del generated["containerEdits"]["additionalGids"]
    generated["cdiVersion"] = "0.6.0"
    document, _ = assigned_cdi_document(
        generated, ["GPU-00000001-aaaa-bbbb-cccc-dddddddd0001"]
    )
    assert document["cdiVersion"] == "0.6.0"


def test_assigned_cdi_document_fails_closed_on_fields_outside_the_runtime_schema():
    from chutes_agent.gpu_devices import assigned_cdi_document

    generated = _generated_spec(futureField={"x": 1})
    with pytest.raises(GpuDeviceGateError, match="outside the runtime schema"):
        assigned_cdi_document(generated, ["GPU-00000001-aaaa-bbbb-cccc-dddddddd0001"])
    generated = _generated_spec()
    generated["containerEdits"]["mounts"][0]["future"] = True
    with pytest.raises(GpuDeviceGateError, match="outside the runtime schema"):
        assigned_cdi_document(generated, ["GPU-00000001-aaaa-bbbb-cccc-dddddddd0001"])
    generated = _generated_spec()
    generated["newTopLevel"] = 1
    with pytest.raises(GpuDeviceGateError, match="top-level fields outside"):
        assigned_cdi_document(generated, ["GPU-00000001-aaaa-bbbb-cccc-dddddddd0001"])


def test_generate_assigned_cdi_disables_additional_gids(tmp_path):
    import json as _json

    from chutes_agent.gpu_devices import generate_assigned_cdi

    generated_path = tmp_path / "nvidia-generated.yaml"
    commands = []

    def runner(command, **kwargs):
        commands.append(command)
        generated_path.write_text(_json.dumps(_generated_spec()))
        return subprocess.CompletedProcess(command, 0, "", "")

    claims = {"gpu_uuids": ["GPU-00000001-aaaa-bbbb-cccc-dddddddd0001"]}
    qualified = generate_assigned_cdi(
        claims,
        destination=tmp_path / "out" / "nvidia.json",
        generated_path=generated_path,
        runner=runner,
    )
    assert qualified == ["nvidia.com/gpu=GPU-00000001-aaaa-bbbb-cccc-dddddddd0001"]
    assert "--feature-flag=no-additional-gids-for-device-nodes" in commands[0]
    assert "--device-id=GPU-00000001-aaaa-bbbb-cccc-dddddddd0001" in commands[0]
    written = _json.loads((tmp_path / "out" / "nvidia.json").read_text())
    assert (
        written["cdiVersion"] == "0.5.0"
        and "additionalGids" not in written["containerEdits"]
    )


# --- Stage gpu.cc_state before gpu.evidence ------


def _only_ecc(gpu_uuids):
    """``nvidia-smi`` for a gate whose inventory is patched: it answers the question for ECC alone."""

    def run(argv):
        if "--query-gpu=uuid,ecc.mode.current,ecc.mode.pending" in argv:
            return "\n".join(f"{uuid}, Enabled, Enabled" for uuid in gpu_uuids)
        return ""

    return run


def _gate_harness(tmp_path, monkeypatch, nvml_spec: dict, *, mode: str = "none"):
    """Drive ``gpu_devices.main`` to its CC-state stage with a fake ``pynvml`` module.

    Every earlier stage is stubbed; the CC-state stage runs the real reader against the fake
    binding (the committed CC-state vector's NVML answers) and the measured v3 record.
    """

    import sys

    from chutes_agent import gpu_devices

    from tests.unit.test_gpu_cc_state import fake_nvml

    claims = {
        "schema": "chutes.gpu-workload-launch-claims.v1",
        "profile_id": "rtxpro6000-8gpu",
        "server_id": "gpu-server",
        "gpu_uuids": list(UUIDS),
    }
    source = {
        "profiles": {
            "rtxpro6000-8gpu": {
                "status": "active",
                "multi_gpu_mode": mode,
                "nvswitch_count": 4 if mode == "protected-pcie" else 0,
                "expected_gpu_identifiers": ["rtxpro6000"],
            }
        }
    }
    verified = tmp_path / "verified-claims.json"
    verified.write_text(json.dumps({"schema": "stub"}), encoding="ascii")
    source_path = tmp_path / "artifact-source.json"
    source_path.write_text(json.dumps(source), encoding="ascii")
    calls, stages, evidence = [], [], []
    monkeypatch.setitem(sys.modules, "pynvml", fake_nvml(nvml_spec, calls))
    monkeypatch.setattr(
        gpu_devices, "parse_verified_launch_state", lambda _doc: (claims, "c" * 64)
    )
    monkeypatch.setattr(gpu_devices, "_run", _only_ecc(claims["gpu_uuids"]))
    monkeypatch.setattr(gpu_devices, "parse_nvidia_inventory", lambda _out: [])
    monkeypatch.setattr(gpu_devices, "parse_fabric_state", lambda _out: {})
    monkeypatch.setattr(gpu_devices, "fabric_manager_active", lambda: False)
    # The fabric and NVSwitch stages pass for these CC-state vectors.
    monkeypatch.setattr(
        gpu_devices, "await_fabric", lambda _mode, _uuids, *, started: ({}, False)
    )
    monkeypatch.setattr(gpu_devices, "guest_nvswitch_functions", lambda root=None: [])
    monkeypatch.setattr(gpu_devices, "validate_devices", lambda *_a, **_k: None)

    async def collect(*args, **kwargs):
        evidence.append(args)
        raise GpuDeviceGateError("evidence stub stops the positive control here")

    monkeypatch.setattr(gpu_devices, "collect_boot_evidence", collect)

    def run():
        return gpu_devices.main(
            [
                "--verified-state",
                str(verified),
                "--source-manifest",
                str(source_path),
                "--cdi-output",
                str(tmp_path / "cdi" / "assigned.yaml"),
                "--readiness-output",
                str(tmp_path / "device-readiness.json"),
            ],
            report_stage=stages.append,
        )

    return run, calls, stages, evidence


def _cc_vector(name: str) -> dict:
    fixture = json.loads((FIXTURES / "gpu_guest_cc_state_v1.json").read_text())
    return next(item for item in fixture["vectors"] if item["name"] == name)["nvml"]


@pytest.mark.parametrize(
    "vector",
    [
        "none-dev-tools-on",
        "none-multi-gpu-mode-protected-pcie",
        "none-settings-nonzero-return-zeroed-struct",
        "none-settings-state-disagreement",
    ],
)
def test_the_gate_stops_at_gpu_cc_state_before_any_evidence(
    tmp_path, monkeypatch, capsys, vector
):
    """DevTools on, PPCIe mode on a ``none`` record, a failed settings fill
    and a settings/state disagreement exit 1 at ``gpu.cc_state``; the evidence provider is
    never called."""

    run, calls, stages, evidence = _gate_harness(
        tmp_path, monkeypatch, _cc_vector(vector)
    )
    assert run() == 1
    assert stages == [
        "gpu.inventory",
        "gpu.fabric",
        "gpu.identity",
        "gpu.ecc",
        "gpu.nvswitch",
        "gpu.cc_state",
    ]
    assert evidence == []
    assert calls[0] == ("nvmlInit",) and calls[-1] == ("nvmlShutdown",)
    assert "GPU device/CDI gate failed" in capsys.readouterr().err


def test_a_compliant_cc_state_reaches_the_evidence_stage(tmp_path, monkeypatch):
    run, _calls, stages, evidence = _gate_harness(
        tmp_path, monkeypatch, _cc_vector("none-compliant")
    )
    assert run() == 1  # the evidence stub stops the drive
    assert stages[-2:] == ["gpu.cc_state", "gpu.evidence"]
    assert len(evidence) == 1


def test_the_gate_reads_the_posture_of_the_measured_record(tmp_path, monkeypatch):
    """A compliant ``none`` reading on an ``nvle`` record is refused at ``gpu.cc_state``."""

    spec = _cc_vector("none-compliant")
    spec["nvlink_info"] = {uuid: {"isNvleEnabled": 1} for uuid in UUIDS}
    run, calls, stages, evidence = _gate_harness(
        tmp_path, monkeypatch, spec, mode="nvle"
    )
    assert run() == 1
    assert stages[-1] == "gpu.cc_state" and evidence == []
    # The nvle record reads NVLink information for exactly the claimed GPUs.
    assert [call[1] for call in calls if call[0] == "nvmlDeviceGetNvLinkInfo"] == UUIDS


# --- per-boot nonce, readiness v3, the full stage order ---------------------------------------


def _complete_gate_run(tmp_path, monkeypatch):
    """Drive the real ``gpu_devices.main`` to ``gpu.ready`` for the committed workload claims.

    Only the host-facing seams are stubbed (nvidia-smi, the FM probe, the NVML CC reading, the
    collector's NVTrust call and the CDI writer).
    """

    import sys

    from chutes_agent import gpu_devices
    from chutes_agent import registration as registration_module

    from tests.unit.test_gpu_cc_state import fake_nvml

    fixture = _workload_fixture()
    claims = fixture["claims"]
    verified = tmp_path / "verified-claims.json"
    verified.write_text(json.dumps(fixture["signed_envelope"]), encoding="ascii")
    source_path = tmp_path / "artifact-source.json"
    source_path.write_text(json.dumps(_workload_source(claims)), encoding="ascii")
    readiness = tmp_path / "device-readiness.json"
    stages: list[str] = []
    nonces: list[str] = []
    qualified = [f"nvidia.com/gpu={uuid}" for uuid in claims["gpu_uuids"]]
    monkeypatch.setitem(
        sys.modules, "pynvml", fake_nvml(_cc_vector("none-compliant"), [])
    )
    monkeypatch.setattr(gpu_devices, "_run", _only_ecc(claims["gpu_uuids"]))
    monkeypatch.setattr(gpu_devices, "parse_nvidia_inventory", lambda _out: [])
    monkeypatch.setattr(gpu_devices, "parse_fabric_state", lambda _out: {})
    monkeypatch.setattr(gpu_devices, "fabric_manager_active", lambda: False)
    monkeypatch.setattr(gpu_devices, "validate_devices", lambda *_a, **_k: None)
    # The real NVSwitch stage over an empty guest sysfs.
    (tmp_path / "pci").mkdir()
    monkeypatch.setattr(gpu_devices, "PCI_DEVICES_ROOT", tmp_path / "pci")

    async def gpu_evidence(server_id, nonce, gpu_uuids):
        assert server_id == claims["server_id"] and gpu_uuids == claims["gpu_uuids"]
        nonces.append(nonce)
        return [
            {"certificate": base64.b64encode(uuid.encode()).decode("ascii")}
            for uuid in gpu_uuids
        ]

    monkeypatch.setattr(registration_module, "_gpu_evidence", gpu_evidence)
    monkeypatch.setattr(
        gpu_devices, "_nvml_index_uuids", lambda: list(claims["gpu_uuids"])
    )
    monkeypatch.setattr(gpu_devices, "require_clean_cdi_directories", lambda _o: None)
    monkeypatch.setattr(
        gpu_devices, "generate_assigned_cdi", lambda _claims, **_kw: list(qualified)
    )

    def run():
        return gpu_devices.main(
            [
                "--verified-state",
                str(verified),
                "--source-manifest",
                str(source_path),
                "--cdi-output",
                str(tmp_path / "cdi" / "assigned.yaml"),
                "--readiness-output",
                str(readiness),
            ],
            report_stage=stages.append,
        )

    return run, stages, nonces, readiness, fixture, qualified


def test_every_boot_collects_under_a_fresh_random_nonce_never_the_claims_digest(
    tmp_path, monkeypatch
):
    """Two gate runs collect under two different 64-hex nonces, neither the
    host-known ``claims_sha256`` nor the launch nonce; each readiness document names only the
    digest of its own boot's nonce (version 3, byte-stable, no evidence)."""

    run, _stages, nonces, readiness, fixture, qualified = _complete_gate_run(
        tmp_path, monkeypatch
    )
    claims = fixture["claims"]
    written = []
    for _boot in range(2):
        assert run() == 0
        written.append(readiness.read_bytes())

    assert len(nonces) == 2 and nonces[0] != nonces[1]
    for nonce in nonces:
        assert re.fullmatch(r"[0-9a-f]{64}", nonce)
        assert nonce != fixture["signed_envelope"]["claims_sha256"]
        assert nonce != claims.get("launch_nonce")
    for nonce, document in zip(nonces, written, strict=True):
        expected = {
            "schema": "chutes.gpu-device-readiness",
            "version": 3,
            "lease_id": claims["lease_id"],
            "lease_generation": claims["lease_generation"],
            "gpu_bdfs": claims["gpu_bdfs"],
            "gpu_uuids": claims["gpu_uuids"],
            "qualified_cdi_devices": qualified,
            "topology_fingerprint": claims["topology_fingerprint"],
            "boot_nonce_sha256": hashlib.sha256(bytes.fromhex(nonce)).hexdigest(),
        }
        canonical = json.dumps(
            expected, ensure_ascii=True, separators=(",", ":"), sort_keys=True
        )
        assert document == canonical.encode("ascii") + b"\n"
        assert nonce.encode("ascii") not in document


def test_the_gate_reaches_gpu_ready_through_cc_state_before_the_boot_evidence(
    tmp_path, monkeypatch
):
    """The full stage order of a passing gate: the CC-state stage
    runs before the boot evidence, ``gpu.ready`` last."""

    run, stages, _nonces, _readiness, _fixture, _qualified = _complete_gate_run(
        tmp_path, monkeypatch
    )
    assert run() == 0
    assert stages == [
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
