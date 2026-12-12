"""The NVIDIA evidence provider's fabric methods.

``get_evidence`` collects GPU-only for ``none`` and ``nvle`` and with ``--multi-gpu-mode
protected-pcie`` for a fabric, each under its time and output bounds; ``get_nvswitch_state``
returns the NSCQ reader's raw statuses unjudged. No test runs a subprocess, NVML or NSCQ.
"""

from __future__ import annotations

import asyncio
import json

import pytest

from chutes_guest_services.exceptions import NvTrustException
from chutes_guest_services.providers import nvtrust
from chutes_guest_services.providers.nvtrust import NvEvidenceProvider, fabric_evidence_items

FIRST = "GPU-d52bd152-0847-8ba8-ca49-e07ec1f002e6"
SECOND = "GPU-d1cddac2-cd11-95ee-dcfe-291ce243bf32"
NONCE = "ef" * 32
SWITCHES = [{"certificate": f"c{index}", "evidence": f"e{index}"} for index in range(4)]


class _Process:
    def __init__(self, stdout: bytes, stderr: bytes = b"", returncode: int = 0):
        self.stdout = asyncio.StreamReader()
        self.stdout.feed_data(stdout)
        self.stdout.feed_eof()
        self.stderr = asyncio.StreamReader()
        self.stderr.feed_data(stderr)
        self.stderr.feed_eof()
        self._returncode = returncode
        self.returncode = None

    async def wait(self):
        self.returncode = self._returncode
        return self.returncode

    def kill(self):
        self.returncode = -9


def _answer(stdout: bytes, stderr: bytes = b"", returncode: int = 0) -> tuple:
    return (stdout, stderr, returncode)


@pytest.fixture
def harness(monkeypatch):
    runs = []
    timeouts = []
    answers = []

    async def fake_exec(*argv, **kwargs):
        runs.append((list(argv), kwargs))
        # Built inside the running loop (StreamReader binds the current loop).
        return _Process(*answers.pop(0))

    real_wait_for = asyncio.wait_for

    async def recording_wait_for(awaitable, timeout):
        timeouts.append(timeout)
        return await real_wait_for(awaitable, timeout)

    monkeypatch.setattr(nvtrust.asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(nvtrust.asyncio, "wait_for", recording_wait_for)
    provider = NvEvidenceProvider()
    monkeypatch.setattr(provider, "_get_gpu_ids", lambda: [SECOND, FIRST])
    return provider, runs, timeouts, answers


def _gpu_list():
    return [{"evidence": "second"}, {"evidence": "first"}]


@pytest.mark.parametrize("mode", ["none", "nvle"])
def test_none_and_nvle_run_the_bare_gpu_only_collector_under_90s(harness, mode):
    provider, runs, timeouts, answers = harness
    answers.append(_answer(b"log line\n" + json.dumps(_gpu_list()).encode() + b"\n"))

    raw = asyncio.run(
        provider.get_evidence("td", NONCE, [FIRST, SECOND], multi_gpu_mode=mode)
    )

    assert runs[0][0] == ["chutes-nvevidence", "--name", "td", "--nonce", NONCE]
    assert runs[0][1]["cwd"] == "/var/log/attestation-service"
    assert timeouts == [nvtrust.EVIDENCE_TIMEOUT_S] == [90]
    assert json.loads(raw) == [{"evidence": "first"}, {"evidence": "second"}]
    assert fabric_evidence_items(raw, mode) == (
        [{"evidence": "first"}, {"evidence": "second"}],
        [],
    )


def test_the_default_call_is_the_bare_gpu_only_invocation(harness):
    provider, runs, timeouts, answers = harness
    answers.append(_answer(json.dumps(_gpu_list()).encode()))
    asyncio.run(provider.get_evidence("td", NONCE))
    assert runs[0][0] == ["chutes-nvevidence", "--name", "td", "--nonce", NONCE]
    assert timeouts == [90]


def test_a_fabric_run_uses_one_collection_under_180s_and_reorders_the_gpus(harness):
    provider, runs, timeouts, answers = harness
    bundle = {
        "schema": "chutes.nvidia-fabric-evidence",
        "version": 1,
        "gpus": _gpu_list(),
        "nvswitches": SWITCHES,
    }
    answers.append(_answer(b"sdk log\n" + json.dumps(bundle).encode() + b"\n"))

    raw = asyncio.run(
        provider.get_evidence(
            "td",
            NONCE,
            [FIRST, SECOND],
            multi_gpu_mode="protected-pcie",
            nvswitch_count=4,
        )
    )

    assert runs[0][0] == [
        "chutes-nvevidence",
        "--name",
        "td",
        "--nonce",
        NONCE,
        "--multi-gpu-mode",
        "protected-pcie",
        "--nvswitch-count",
        "4",
    ]
    assert len(runs) == 1  # GPUs and switches from one collection (one nonce)
    assert timeouts == [nvtrust.FABRIC_EVIDENCE_TIMEOUT_S] == [180]
    gpus, switches = fabric_evidence_items(raw, "protected-pcie")
    assert gpus == [{"evidence": "first"}, {"evidence": "second"}]
    assert switches == SWITCHES


@pytest.mark.parametrize(
    "mutate",
    [
        lambda bundle: bundle["nvswitches"].pop(),
        lambda bundle: bundle["nvswitches"].append(SWITCHES[0]),
        lambda bundle: bundle.update(schema="chutes.nvidia-evidence"),
        lambda bundle: bundle.update(version=2),
        lambda bundle: bundle.update(gpus=[]),
        lambda bundle: bundle.update(extra=True),
        lambda bundle: bundle["nvswitches"][0].update(arch="LS10"),
        lambda bundle: bundle["nvswitches"][0].update(evidence=""),
    ],
)
def test_a_noncanonical_or_short_bundle_is_refused(harness, mutate):
    provider, _runs, _timeouts, answers = harness
    bundle = {
        "schema": "chutes.nvidia-fabric-evidence",
        "version": 1,
        "gpus": _gpu_list(),
        "nvswitches": [dict(item) for item in SWITCHES],
    }
    mutate(bundle)
    answers.append(_answer(json.dumps(bundle).encode()))
    with pytest.raises(NvTrustException):
        asyncio.run(
            provider.get_evidence(
                "td",
                NONCE,
                [FIRST, SECOND],
                multi_gpu_mode="protected-pcie",
                nvswitch_count=4,
            )
        )


@pytest.mark.parametrize(
    ("mode", "count"),
    [
        ("protected-pcie", 0),
        ("protected-pcie", 65),
        ("none", 4),
        ("nvle", 2),
        ("ppcie", 0),
    ],
)
def test_mode_and_count_are_checked_before_any_collection(harness, mode, count):
    provider, runs, _timeouts, _answers = harness
    with pytest.raises(NvTrustException):
        asyncio.run(
            provider.get_evidence(
                "td", NONCE, multi_gpu_mode=mode, nvswitch_count=count
            )
        )
    assert runs == []


@pytest.mark.parametrize("mode", ["none", "protected-pcie"])
def test_the_4mib_output_bound_holds_for_every_mode(harness, mode):
    provider, _runs, _timeouts, answers = harness
    answers.append(_answer(b"x" * (4 * 1024 * 1024 + 1)))
    with pytest.raises(NvTrustException):
        asyncio.run(
            provider.get_evidence(
                "td",
                NONCE,
                multi_gpu_mode=mode,
                nvswitch_count=4 if mode == "protected-pcie" else 0,
            )
        )


def test_a_failed_collector_is_refused(harness):
    provider, _runs, _timeouts, answers = harness
    answers.append(_answer(b"", b"collector failed", returncode=1))
    with pytest.raises(NvTrustException):
        asyncio.run(provider.get_evidence("td", NONCE))


def test_nvswitch_state_runs_the_reader_and_returns_raw_statuses(harness):
    provider, runs, timeouts, answers = harness
    document = {
        "schema": "chutes.nvswitch-state",
        "version": 1,
        "nvswitches": [
            {"uuid": "SWX-1", "tnvl_status": 3},
            {"uuid": "SWX-2", "tnvl_status": 1},
        ],
    }
    answers.append(_answer(json.dumps(document).encode() + b"\n"))

    switches = asyncio.run(provider.get_nvswitch_state(2))

    assert runs[0][0] == ["chutes-nvswitch-state", "--expected-count", "2"]
    assert timeouts == [nvtrust.NVSWITCH_STATE_TIMEOUT_S] == [90]
    # Raw and unjudged: the consumers admit tnvl_status == 3 only.
    assert switches == document["nvswitches"]


@pytest.mark.parametrize(
    "mutate",
    [
        lambda document: document["nvswitches"].pop(),
        lambda document: document["nvswitches"].reverse(),
        lambda document: document["nvswitches"][0].update(tnvl_status="3"),
        lambda document: document["nvswitches"][0].update(tnvl_status=True),
        lambda document: document["nvswitches"][1].update(uuid="SWX-1"),
        lambda document: document.update(schema="chutes.nvswitch"),
        lambda document: document.update(version=True),
        lambda document: document["nvswitches"][0].update(locked=True),
    ],
)
def test_a_noncanonical_nvswitch_state_is_refused(harness, mutate):
    provider, _runs, _timeouts, answers = harness
    document = {
        "schema": "chutes.nvswitch-state",
        "version": 1,
        "nvswitches": [
            {"uuid": "SWX-1", "tnvl_status": 3},
            {"uuid": "SWX-2", "tnvl_status": 3},
        ],
    }
    mutate(document)
    answers.append(_answer(json.dumps(document).encode()))
    with pytest.raises(NvTrustException):
        asyncio.run(provider.get_nvswitch_state(2))


def test_fabric_items_refuse_the_other_form():
    with pytest.raises(NvTrustException):
        fabric_evidence_items(json.dumps(_gpu_list()), "protected-pcie")
    with pytest.raises(NvTrustException):
        fabric_evidence_items(
            json.dumps({"schema": "chutes.nvidia-fabric-evidence"}), "none"
        )
