"""``runtime_reattest_once`` quotes the report_data tag-table slot (``runtime-cpu`` over the
validator's nonce, ``runtime-gpu`` over the nonce and the nonce-context commitment) and hands the
same slot to the NVIDIA evidence and the vTPM quoter."""

from types import SimpleNamespace

import gpu_cc_state_fakes
import httpx
import pytest
from chutes_agent import registration
from chutes_guest_common.report_data_tags import report_data_nonce

NONCE = "a" * 64
CONTEXT_SHA256 = "b" * 64
GPU_UUIDS = ["GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"]


def _config(*, compute_type="cpu"):
    return SimpleNamespace(
        launch_reservation=None,
        api_url="https://validator.invalid",
        compute_type=compute_type,
        cert_path="synthetic-certificate",
        key_path="synthetic-key",
        ca_path=None,
        send_client_cert_header=False,
        storage_role=False,
        assigned_gpu_uuids=list(GPU_UUIDS),
        # The local-first CC-state check reads the measured record of the claims.
        gpu_reservation_claims={
            "schema": "chutes.gpu-launch-reservation",
            "gpu_profile_id": "rtxpro6000",
            "gpu_uuids": list(GPU_UUIDS),
        },
    )


@pytest.fixture
def wire(monkeypatch):
    """Nonce/attestation round trip over a MockTransport; the quote provider and vTPM spied."""
    seen = SimpleNamespace(quotes=[], vtpm=[], posts=[], gpu_evidence=[])
    monkeypatch.setattr(registration, "detect_tee_type", lambda: "tdx")
    monkeypatch.setattr(registration, "_build_verify", lambda _: True)

    async def vtpm(tee_type, nonce, cert_path):
        seen.vtpm.append((tee_type, nonce, cert_path))
        return None

    monkeypatch.setattr(registration, "_maybe_vtpm_quote", vtpm)

    async def quote(nonce, *, cert_path):
        seen.quotes.append((nonce, cert_path))
        return b"synthetic-quote"

    monkeypatch.setattr(
        registration, "get_quote_provider", lambda _: SimpleNamespace(get_quote=quote)
    )
    monkeypatch.setattr(registration, "_actual_gpu_uuids", lambda: list(GPU_UUIDS))
    seen.cc_reads = gpu_cc_state_fakes.install(monkeypatch)

    async def gpu_evidence(server_id, nonce, gpu_uuids):
        seen.gpu_evidence.append((server_id, nonce, list(gpu_uuids)))
        return [{"evidence": "synthetic"}]

    monkeypatch.setattr(registration, "_gpu_evidence", gpu_evidence)

    async def http(request):
        if request.method == "GET":
            assert request.url.path == "/servers/td-1/nonce"
            return httpx.Response(
                200, json={"nonce": NONCE, "context_sha256": CONTEXT_SHA256}
            )
        assert request.url.path == "/servers/td-1/attestation"
        seen.posts.append((dict(request.headers), request.read()))
        return httpx.Response(200, json={"status": "verified"})

    seen.handler = http

    async def dispatch(request):
        return await seen.handler(request)

    client = httpx.AsyncClient
    transport = httpx.MockTransport(dispatch)
    monkeypatch.setattr(
        registration.httpx,
        "AsyncClient",
        lambda **kwargs: client(
            **{key: value for key, value in kwargs.items() if key != "verify"},
            transport=transport,
        ),
    )
    return seen


@pytest.mark.asyncio
async def test_cpu_reattest_quotes_the_tagged_slot(wire):
    result = await registration.runtime_reattest_once(_config(), "td-1")
    assert result == {"status": "verified"}
    slot = report_data_nonce("runtime-cpu", NONCE)
    assert slot != NONCE
    assert wire.quotes == [(slot, "synthetic-certificate")]
    # The nonce header names the validator's nonce record; only the evidence slot is tagged.
    [(headers, _body)] = wire.posts
    assert headers["x-chutes-nonce"] == NONCE
    assert wire.gpu_evidence == []


@pytest.mark.asyncio
async def test_gpu_reattest_quotes_the_tagged_slot_and_nvidia_nonce(wire):
    result = await registration.runtime_reattest_once(
        _config(compute_type="gpu"), "td-1"
    )
    assert result == {"status": "verified"}
    slot = report_data_nonce("runtime-gpu", NONCE, CONTEXT_SHA256)
    assert slot not in (NONCE, report_data_nonce("runtime-cpu", NONCE))
    assert wire.quotes == [(slot, "synthetic-certificate")]
    # The NVIDIA evidence nonce is the same slot as the quote's.
    assert wire.gpu_evidence == [("td-1", slot, GPU_UUIDS)]
    [(headers, body)] = wire.posts
    assert headers["x-chutes-nonce"] == NONCE
    assert b'"gpu_evidence"' in body
    assert b'"gpu_cc_state"' in body and b'"nvswitch_evidence"' not in body


@pytest.mark.asyncio
async def test_vtpm_receives_the_slot(wire):
    await registration.runtime_reattest_once(_config(), "td-1")
    assert wire.vtpm == [
        ("tdx", report_data_nonce("runtime-cpu", NONCE), "synthetic-certificate")
    ]
    wire.vtpm.clear()
    await registration.runtime_reattest_once(_config(compute_type="gpu"), "td-1")
    assert wire.vtpm == [
        (
            "tdx",
            report_data_nonce("runtime-gpu", NONCE, CONTEXT_SHA256),
            "synthetic-certificate",
        )
    ]


@pytest.mark.asyncio
async def test_gpu_reattest_still_requires_the_context_commitment(wire):
    """The GPU derivation needs the validator's context commitment: a nonce response without it is
    refused before any quote is generated.
    """

    async def http(request):
        if request.method == "GET":
            return httpx.Response(200, json={"nonce": NONCE})
        raise AssertionError(
            "no attestation may be posted without a context commitment"
        )

    wire.handler = http
    with pytest.raises(RuntimeError, match="context commitment"):
        await registration.runtime_reattest_once(_config(compute_type="gpu"), "td-1")
    assert wire.quotes == []
