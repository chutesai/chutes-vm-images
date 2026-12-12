"""Local-first runtime re-attestation.

``runtime_reattest_once`` runs the network-free checks (the GPU inventory compare and the required
CC-state reading) before the nonce GET, so a deviating guest is refused before any request. No test
touches NVML, NSCQ, a TDX device or the network.
"""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import gpu_cc_state_fakes
import httpx
import pytest
from chutes_agent import gpu_cc_state, registration
from chutes_agent.gpu_workload_claims import expected_guest_device_view
from chutes_guest_common.report_data_tags import report_data_nonce

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
NONCE = "a" * 64
CONTEXT_SHA256 = "b" * 64


def _workload_claims() -> dict:
    flow = json.loads((FIXTURES / "gpu_workload_registration_v3_flow.json").read_text())
    return deepcopy(flow["request"]["quote_commitment"]["claims"])


def _config(claims: dict) -> SimpleNamespace:
    return SimpleNamespace(
        launch_reservation=None,
        api_url="https://validator.invalid",
        compute_type="gpu",
        cert_path="synthetic-certificate",
        key_path="synthetic-key",
        ca_path=None,
        send_client_cert_header=False,
        storage_role=False,
        assigned_gpu_uuids=list(claims["gpu_uuids"]),
        gpu_reservation_claims=claims,
    )


@pytest.fixture
def order(monkeypatch):
    """Record every step of one re-attestation in call order."""

    claims = _workload_claims()
    seen = SimpleNamespace(steps=[], posts=[], claims=claims, clients=0)
    view = [
        (item["guest_pci_slot"], item["gpu_uuid"])
        for item in expected_guest_device_view(claims)
    ]
    seen.inventory = list(view)

    def inventory():
        seen.steps.append("inventory")
        return list(seen.inventory)

    monkeypatch.setattr(registration, "_actual_gpu_inventory", inventory)
    monkeypatch.setattr(
        registration,
        "_actual_gpu_uuids",
        lambda: pytest.fail("the workload lineage compares (slot, uuid) pairs"),
    )
    monkeypatch.setattr(registration, "detect_tee_type", lambda: "tdx")
    monkeypatch.setattr(registration, "_build_verify", lambda _config: True)

    async def no_vtpm(*_args):
        return None

    monkeypatch.setattr(registration, "_maybe_vtpm_quote", no_vtpm)

    async def quote(nonce, *, cert_path):
        seen.steps.append("quote")
        return b"synthetic-quote"

    monkeypatch.setattr(
        registration, "get_quote_provider", lambda _: SimpleNamespace(get_quote=quote)
    )

    async def gpu_evidence(server_id, nonce, gpu_uuids):
        seen.steps.append(("evidence", nonce, list(gpu_uuids)))
        return [{"evidence": "gpu"}]

    async def fabric_evidence(server_id, nonce, gpu_uuids, nvswitch_count):
        seen.steps.append(("fabric", nonce, list(gpu_uuids), nvswitch_count))
        return [{"evidence": "gpu"}], [
            {"certificate": f"c{i}", "evidence": f"e{i}"} for i in range(nvswitch_count)
        ]

    monkeypatch.setattr(registration, "_gpu_evidence", gpu_evidence)
    monkeypatch.setattr(registration, "_gpu_fabric_evidence", fabric_evidence)

    async def http(request):
        if request.method == "GET":
            seen.steps.append("nonce")
            return httpx.Response(
                200, json={"nonce": NONCE, "context_sha256": CONTEXT_SHA256}
            )
        seen.steps.append("post")
        seen.posts.append(json.loads(request.read()))
        return httpx.Response(200, json={"status": "verified"})

    client = httpx.AsyncClient
    transport = httpx.MockTransport(http)

    def make_client(**kwargs):
        seen.clients += 1
        return client(
            **{key: value for key, value in kwargs.items() if key != "verify"},
            transport=transport,
        )

    monkeypatch.setattr(registration.httpx, "AsyncClient", make_client)

    def install(mode="none", **kwargs):
        reads = gpu_cc_state_fakes.install(monkeypatch, mode=mode, **kwargs)
        real = gpu_cc_state.read_guest_cc_state

        def recording(**arguments):
            seen.steps.append("cc_state")
            return real(**arguments)

        monkeypatch.setattr(gpu_cc_state, "read_guest_cc_state", recording)
        return reads

    seen.install = install
    return seen


@pytest.mark.asyncio
async def test_the_local_checks_precede_the_nonce_get(order):
    """Inventory compare and CC-state read, then nonce, quote, evidence, POST."""

    reads = order.install()
    await registration.runtime_reattest_once(_config(order.claims), "td-1")
    slot = report_data_nonce("runtime-gpu", NONCE, CONTEXT_SHA256)
    assert order.steps == [
        "inventory",
        "cc_state",
        "nonce",
        "quote",
        ("evidence", slot, order.claims["gpu_uuids"]),
        "post",
    ]
    (body,) = order.posts
    assert body["gpu_cc_state"] == gpu_cc_state_fakes.compliant_document("none")
    assert "nvswitch_evidence" not in body
    assert [read["gpu_uuids"] for read in reads] == [order.claims["gpu_uuids"]]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change",
    [
        {"dev_tools_mode": "on"},
        {"cc_feature": "disabled"},
        {"multi_gpu_mode": "protected-pcie"},
        {"environment": "sim"},
    ],
)
async def test_a_deviating_td_is_refused_before_the_nonce_get(order, change):
    """The refusal happens before any HTTP client exists."""

    document = {**gpu_cc_state_fakes.compliant_document("none"), **change}
    order.install(states=[gpu_cc_state_fakes.state_from_document(document)])
    with pytest.raises(gpu_cc_state.GpuCcStateError):
        await registration.runtime_reattest_once(_config(order.claims), "td-1")
    assert order.steps == ["inventory", "cc_state"]
    assert order.clients == 0 and order.posts == []


@pytest.mark.asyncio
async def test_a_changed_inventory_is_refused_before_the_cc_read_and_the_network(order):
    """The workload lineage compares positions: a swapped pair is refused first."""

    order.install()
    order.inventory = [
        (order.inventory[1][0], order.inventory[0][1]),
        (order.inventory[0][0], order.inventory[1][1]),
    ] + order.inventory[2:]
    with pytest.raises(gpu_cc_state.GpuCcStateError, match="inventory"):
        await registration.runtime_reattest_once(_config(order.claims), "td-1")
    assert order.steps == ["inventory"]
    assert order.clients == 0


@pytest.mark.asyncio
async def test_a_protected_pcie_body_carries_one_fabric_run_under_the_runtime_nonce(
    order,
):
    """GPU and switch evidence of one fabric run under the runtime evidence nonce."""

    reads = order.install(mode="protected-pcie")
    await registration.runtime_reattest_once(_config(order.claims), "td-1")
    slot = report_data_nonce("runtime-gpu", NONCE, CONTEXT_SHA256)
    assert ("fabric", slot, order.claims["gpu_uuids"], 4) in order.steps
    assert not any(
        isinstance(step, tuple) and step[0] == "evidence" for step in order.steps
    )
    (body,) = order.posts
    assert body["nvswitch_evidence"] == [
        {"certificate": f"c{i}", "evidence": f"e{i}"} for i in range(4)
    ]
    assert body["gpu_cc_state"] == gpu_cc_state_fakes.compliant_document(
        "protected-pcie"
    )
    assert reads[0]["nvswitch_count"] == 4


@pytest.mark.asyncio
async def test_an_nvle_body_carries_the_nvle_posture_and_no_switch_evidence(order):
    """GPU-only evidence, the ``nvle`` posture, the claimed UUIDs read."""

    reads = order.install(mode="nvle")
    await registration.runtime_reattest_once(_config(order.claims), "td-1")
    (body,) = order.posts
    assert "nvswitch_evidence" not in body
    assert body["gpu_cc_state"] == gpu_cc_state_fakes.compliant_document("nvle")
    assert [read["gpu_uuids"] for read in reads] == [order.claims["gpu_uuids"]]
    assert reads[0]["multi_gpu_mode"] == "nvle"


@pytest.mark.asyncio
async def test_a_cpu_reattestation_reads_no_gpu_state(order):
    order.install()
    config = _config(order.claims)
    config.compute_type = "cpu"
    await registration.runtime_reattest_once(config, "td-1")
    assert "inventory" not in order.steps and "cc_state" not in order.steps
    (body,) = order.posts
    assert "gpu_cc_state" not in body and "gpu_evidence" not in body


def _bundle(gpus: int, switches: int) -> str:
    return json.dumps(
        {
            "schema": "chutes.nvidia-fabric-evidence",
            "version": 1,
            "gpus": [{"evidence": f"g{i}"} for i in range(gpus)],
            "nvswitches": [
                {"certificate": f"c{i}", "evidence": f"e{i}"} for i in range(switches)
            ],
        }
    )


@pytest.mark.asyncio
async def test_the_fabric_helper_runs_one_protected_pcie_collection(monkeypatch):
    """``_gpu_fabric_evidence`` = one provider fabric run, split into (GPU, switch) items."""

    from chutes_guest_services.providers import nvtrust

    calls = []

    async def get_evidence(self, name, nonce, gpu_ids=None, **options):
        calls.append((name, nonce, list(gpu_ids), options))
        return _bundle(len(gpu_ids), options["nvswitch_count"])

    monkeypatch.setattr(nvtrust.NvEvidenceProvider, "__enter__", lambda self: self)
    monkeypatch.setattr(nvtrust.NvEvidenceProvider, "__exit__", lambda *_: False)
    monkeypatch.setattr(nvtrust.NvEvidenceProvider, "get_evidence", get_evidence)
    gpus, switches = await registration._gpu_fabric_evidence(
        "td-1", "ab" * 32, ["GPU-1", "GPU-2"], 4
    )
    assert calls == [
        (
            "td-1",
            "ab" * 32,
            ["GPU-1", "GPU-2"],
            {"multi_gpu_mode": "protected-pcie", "nvswitch_count": 4},
        )
    ]
    assert gpus == [{"evidence": "g0"}, {"evidence": "g1"}]
    assert len(switches) == 4


@pytest.mark.asyncio
async def test_the_fabric_helper_refuses_a_bundle_of_other_cardinality(monkeypatch):
    from chutes_guest_services.providers import nvtrust

    async def short(self, name, nonce, gpu_ids=None, **options):
        return _bundle(1, options["nvswitch_count"])

    monkeypatch.setattr(nvtrust.NvEvidenceProvider, "__enter__", lambda self: self)
    monkeypatch.setattr(nvtrust.NvEvidenceProvider, "__exit__", lambda *_: False)
    monkeypatch.setattr(nvtrust.NvEvidenceProvider, "get_evidence", short)
    with pytest.raises(RuntimeError, match="exact GPU and NVSwitch sets"):
        await registration._gpu_fabric_evidence(
            "td-1", "ab" * 32, ["GPU-1", "GPU-2"], 4
        )
