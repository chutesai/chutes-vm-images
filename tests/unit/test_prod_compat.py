"""The prod-compat attestation surfaces (``chutes_agent.prod_compat``).

The prod side is a client that signs, connects and reads as prod does: the request headers, the TLS
peer certificate read from the streamed response, and the report data of the quote. The SDK side is
the chutes-vm-sdk evidence server's request. Quotes are the synthetic TDX v4 fixture with
the report_data the backend was asked for; nothing here touches hardware.
"""

from __future__ import annotations

import asyncio
import base64
import dataclasses
import hashlib
import json
import ssl
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pytest
from aiohttp.test_utils import TestClient, TestServer
from bittensor_wallet import Keypair as BittensorKeypair
from chutes_agent import prod_compat
from chutes_agent.prod_compat import (
    CompatAuthError,
    CompatBackends,
    CompatDomainError,
    CompatForbidden,
    CompatRequestError,
    CompatService,
    CompatSettings,
    EvidenceBusy,
    EvidenceGate,
    ForwardedResponse,
    Placement,
)
from chutes_guest_services.models import DeviceInfo
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding
from cryptography.x509.oid import ExtendedKeyUsageOID
from fixtures.tdx_synthetic import build_synthetic_tdx_v4_quote
from loguru import logger

# Test-only seeds (never a real key).
VALIDATOR_SEED = "0x" + "a1" * 32
OTHER_SEED = "0x" + "b2" * 32
GPUS = (
    "GPU-0a1b2c3d-0000-4000-8000-000000000001",
    "GPU-0a1b2c3d-0000-4000-8000-000000000002",
)
VMS_SPKI = hashlib.sha256(b"vms attested spki").hexdigest()
LEAF_G_SPKI = hashlib.sha256(b"leaf G spki").hexdigest()
DEPLOYMENT_ID = "6f1e2d3c-4b5a-4968-8776-655443322110"
E2E_PUBKEY = "e2e-public-key-fixture"
# The TD's advertised host and attestation port, as registered with prod.
EXTERNAL_HOST = "203.0.113.7"
ATTESTATION_PORT = 31002


# --- the prod and SDK side -------------------------------------------------------------------


def _prod_sign_request(keypair, payload=None, purpose=None):
    """Prod's signed request headers."""
    ss58 = keypair.ss58_address
    nonce = str(int(time.time()))
    headers = {"X-Chutes-Hotkey": ss58, "X-Chutes-Nonce": nonce}
    payload_string = None
    if payload is not None:
        if isinstance(payload, dict):
            headers["Content-Type"] = "application/json"
            payload_string = json.dumps(payload)
        else:
            payload_string = str(payload)
        payload_hash = hashlib.sha256(payload_string.encode()).hexdigest()
    else:
        payload_hash = purpose or ""
    signature_string = f"{ss58}:{nonce}:{payload_hash}"
    headers["X-Chutes-Signature"] = keypair.sign(signature_string.encode()).hex()
    return headers, payload_string


def _spki_of(cert):
    """The hash of the certificate's public key, as prod pins it."""
    der = cert.public_key().public_bytes(
        encoding=serialization.Encoding.DER,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    return hashlib.sha256(der).hexdigest()


def _purpose(identity):
    """The purpose prod signs: the endpoint, and the key of the certificate it presents."""
    spki = _spki_of(x509.load_pem_x509_certificate(identity.cert_pem))
    return f"vms_td_attest:{EXTERNAL_HOST}:{ATTESTATION_PORT}:{spki}"


def _prod_bound_value(nonce, evidence):
    """The first half of a quote's report data, as prod and the public verifiers compute it from VM
    image 1.6.0 on: over the evidence texts of the answer, and its workload when it states one."""
    parts = [bytes.fromhex(nonce)]
    if "workload" in evidence:
        workload = evidence["workload"]
        assert list(workload) == ["image_digest", "chute_id", "config_id"]
        parts.append(bytes.fromhex(workload["image_digest"].split(":")[1]))
        parts += [
            hashlib.sha256(workload[name].encode()).digest() for name in ("chute_id", "config_id")
        ]
    parts += [
        hashlib.sha256(evidence[name].encode()).digest()
        for name in ("gpu_evidence", "nvswitch_evidence")
    ]
    return hashlib.sha256(b"".join(parts)).hexdigest()


def _prod_report_data(quote_b64):
    """The bound value and the certificate hash of a TDX v4 quote's report data."""
    raw = base64.b64decode(quote_b64)
    assert int.from_bytes(raw[4:8], "little") == 0x81
    report_data = raw[48 + 520 : 48 + 584].hex().upper()
    return report_data[:64].lower(), report_data[64:128].lower()


def _unverified_tls():
    context = ssl.create_default_context()
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE
    return context


async def _prod_stream(url, *, headers, params):
    """A streamed fetch: the peer certificate of
    the TLS session that served the body, the raw body and the response headers."""
    async with httpx.AsyncClient(verify=_unverified_tls(), timeout=30.0) as session:
        async with session.stream("GET", url, headers=headers, params=params) as resp:
            ssl_object = resp.extensions["network_stream"].get_extra_info("ssl_object")
            cert = x509.load_der_x509_certificate(ssl_object.getpeercert(binary_form=True))
            body = await resp.aread()
            return resp.status_code, dict(resp.headers), body, cert


def _sdk_runtime_nonce(nonce, claim_sha256=""):
    """chutes SDK prod_launch.report_nonce: the report_data nonce it asks for."""
    return hashlib.sha256((nonce + E2E_PUBKEY + claim_sha256).encode()).hexdigest()


# --- fixtures --------------------------------------------------------------------------------


def _validator():
    return BittensorKeypair.create_from_seed(VALIDATOR_SEED)


def _device(gpu, memory=96 * 1024**3):
    return DeviceInfo(
        uuid=prod_compat.sanitized_gpu_id(gpu),
        name="NVIDIA RTX PRO 6000 Blackwell Server Edition",
        memory=memory,
        major=12,
        minor=0,
        clock_rate=2617 * 1000,
        ecc=True,
        model_short_ref="edition",
    )


class _Hardware:
    """Fake quote/evidence/devices recording what each call was asked for."""

    def __init__(self, identity, *, bind_spki=None, hold=None, switches=0):
        self.identity = identity
        self.switches = switches
        self.bind_spki = bind_spki
        self.hold = hold
        self.quote_calls = []
        self.evidence_calls = []
        self.active = 0
        self.max_active = 0

    async def _work(self):
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            if self.hold is not None:
                await self.hold.wait()
            await asyncio.sleep(0)
        finally:
            self.active -= 1

    async def quote(self, bound_value):
        self.quote_calls.append(bound_value)
        await self._work()
        spki = self.bind_spki or self.identity.spki_sha256
        quote = bytearray(build_synthetic_tdx_v4_quote())
        quote[48 + 520 : 48 + 584] = bytes.fromhex(bound_value) + bytes.fromhex(spki)
        return bytes(quote)

    async def evidence(self, nonce, gpus):
        self.evidence_calls.append((nonce, tuple(gpus)))
        await self._work()

        def items(names):
            return json.dumps(
                [
                    {"certificate": base64.b64encode(name.encode()).decode(), "evidence": nonce}
                    for name in names
                ]
            )

        return items(gpus), items(f"switch-{index}" for index in range(self.switches))

    async def devices(self):
        return [_device(GPUS[1]), _device(GPUS[0])]


@pytest.fixture(scope="module")
def identity():
    return prod_compat.generate_compat_identity(reserved_spki_sha256s={VMS_SPKI})


def _service(
    identity,
    hardware,
    *,
    forward=None,
    gate=None,
    placement=True,
    stated=False,
    address="127.0.0.1",
    switches=0,
):
    async def no_forward(address, endpoint, params):
        raise AssertionError("no forward expected")

    settings = CompatSettings(
        identity=identity,
        allowed_validator_ss58=_validator().ss58_address,
        assigned_gpu_uuids=GPUS,
        reserved_spki_sha256s=frozenset({VMS_SPKI}),
        evidence_name="td-test",
        external_host=EXTERNAL_HOST,
        attestation_port=ATTESTATION_PORT,
        nvswitch_count=switches,
    )
    service = CompatService(
        settings,
        CompatBackends(
            quote=hardware.quote,
            evidence=hardware.evidence,
            devices=hardware.devices,
            forward=forward or no_forward,
            gate=gate or EvidenceGate(),
        ),
    )
    if placement:
        service.bind_placement(
            Placement(
                deployment_id=DEPLOYMENT_ID,
                container_address=address,
                reserved_spki_sha256s=frozenset({LEAF_G_SPKI}),
            )
        )
    if stated:
        service.state_placement(_facts())
    return service


CLAIMS = {prod_compat.PROD_COMPAT_CLAIM: True}


CODE_SHA256 = hashlib.sha256(b"chute module source").hexdigest()
BUILD_SHA256 = hashlib.sha256(b"published build manifest").hexdigest()
MODELS = (
    {"repo_id": "Qwen/Qwen4-35B-A3B-NVFP4", "revision": "0123456789abcdef0123456789abcdef01234567",
     "manifest_sha256": "7e82cbf906c8d5a89293d48b8104c68c4d4e1b6cafe89647daa6f56d37528e3f"},
)
IMAGE_DIGEST = "sha256:" + "ab" * 32
CHUTE_ID = "0f9e8d7c-6b5a-4938-8271-605f4e3d2c1b"


def _grant(**changes):
    values = dict(
        prod_validator_ss58=_validator().ss58_address,
        prod_miner_ss58=BittensorKeypair.create_from_seed(OTHER_SEED).ss58_address,
        code_sha256=CODE_SHA256,
        build_manifest_sha256=BUILD_SHA256,
        models=MODELS,
    )
    values.update(changes)
    return prod_compat.ProdCompatGrant(**values)


async def _external_site(service, tmp_path):
    paths = prod_compat.write_identity(service.settings.identity, tmp_path / "compat")
    runner = await prod_compat.start_site(
        prod_compat.build_external_app(_grant(), service),
        "127.0.0.1",
        0,
        prod_compat.server_ssl_context(paths),
    )
    return runner, f"https://127.0.0.1:{runner.addresses[0][1]}"


def _nonce():
    return hashlib.sha256(str(time.monotonic_ns()).encode()).hexdigest()


# --- launch claim ----------------------------------------------------------------------------


def test_only_an_exact_true_claim_is_prod_compat(identity):
    assert prod_compat.prod_compat_requested({prod_compat.PROD_COMPAT_CLAIM: True})
    assert not prod_compat.prod_compat_requested({})
    assert not prod_compat.prod_compat_requested({prod_compat.PROD_COMPAT_CLAIM: False})
    for value in (1, "true", None, {}):
        with pytest.raises(ValueError):
            prod_compat.prod_compat_requested({prod_compat.PROD_COMPAT_CLAIM: value})
    service = _service(identity, _Hardware(identity))
    for claims in ({}, {prod_compat.PROD_COMPAT_CLAIM: False}):
        with pytest.raises(CompatForbidden):
            prod_compat.build_external_app(claims, service)
        with pytest.raises(CompatForbidden):
            prod_compat.build_workload_app(claims, service)
    # The external surface needs the boot's grant, for the validator the settings name.
    with pytest.raises(CompatForbidden):
        prod_compat.build_external_app(None, service)
    other = _grant(
        prod_validator_ss58=BittensorKeypair.create_from_seed(OTHER_SEED).ss58_address,
        prod_miner_ss58=_validator().ss58_address,
    )
    with pytest.raises(CompatForbidden):
        prod_compat.build_external_app(other, service)
    prod_compat.build_external_app(_grant(), service)


# --- identity and the domain guard -----------------------------------------------------------


def test_compat_spki_is_prods_public_key_hash_and_distinct_from_the_vms_spki(identity, tmp_path):
    cert = x509.load_pem_x509_certificate(identity.cert_pem)
    assert identity.spki_sha256 == _spki_of(cert)
    assert identity.spki_sha256 != VMS_SPKI
    assert cert.subject == cert.issuer
    assert ExtendedKeyUsageOID.SERVER_AUTH in cert.extensions.get_extension_for_class(
        x509.ExtendedKeyUsage
    ).value
    # A restart in the same boot reloads the same key (prod pinned it); a fresh boot makes a new one.
    reloaded, paths = prod_compat.load_or_generate_identity(
        tmp_path / "boot", reserved_spki_sha256s={VMS_SPKI}
    )
    again, _ = prod_compat.load_or_generate_identity(
        tmp_path / "boot", reserved_spki_sha256s={VMS_SPKI}
    )
    assert again.spki_sha256 == reloaded.spki_sha256 != identity.spki_sha256
    assert paths.key.stat().st_mode & 0o777 == 0o600
    assert paths.key.parent.stat().st_mode & 0o777 == 0o700


def test_an_identity_on_a_reserved_spki_is_refused(identity, tmp_path):
    with pytest.raises(CompatDomainError):
        prod_compat.require_distinct_identity(identity, {identity.spki_sha256})
    with pytest.raises(CompatDomainError):
        prod_compat.require_distinct_identity(identity, set())
    prod_compat.write_identity(identity, tmp_path / "boot")
    with pytest.raises(CompatDomainError):
        prod_compat.load_or_generate_identity(
            tmp_path / "boot", reserved_spki_sha256s={identity.spki_sha256}
        )
    service = _service(identity, _Hardware(identity), placement=False)
    with pytest.raises(CompatDomainError):
        service.bind_placement(
            Placement(
                deployment_id=DEPLOYMENT_ID,
                container_address="10.89.0.2",
                reserved_spki_sha256s=frozenset({identity.spki_sha256}),
            )
        )
    assert service.placement is None


def test_the_domain_guard_refuses_any_reserved_or_foreign_spki_binding(identity):
    nonce = "ab" * 32
    compat = identity.spki_sha256
    good = prod_compat.compat_report_data(nonce, compat)
    assert good == bytes.fromhex(nonce) + bytes.fromhex(compat)
    prod_compat.require_compat_domain(
        good, compat_spki_sha256=compat, reserved_spki_sha256s={VMS_SPKI}
    )
    vms = bytes.fromhex(nonce) + bytes.fromhex(VMS_SPKI)
    other = bytes.fromhex(nonce) + bytes(32)
    cases = [
        (vms, compat, {VMS_SPKI}),  # binds the vms attested SPKI
        (other, compat, {VMS_SPKI}),  # binds neither
        (good, compat, set()),  # no reserved hash known
        (good, compat, {compat}),  # the compat SPKI is itself reserved
        (good[:63], compat, {VMS_SPKI}),  # not 64 bytes
        (vms, VMS_SPKI, {VMS_SPKI}),  # a caller naming the vms SPKI as "compat"
    ]
    for report_data, claimed, reserved in cases:
        with pytest.raises(CompatDomainError):
            prod_compat.require_compat_domain(
                report_data, compat_spki_sha256=claimed, reserved_spki_sha256s=reserved
            )


@pytest.mark.asyncio
async def test_no_quote_is_requested_or_released_outside_the_compat_domain(identity):
    # The provider bound the vms SPKI instead of the compat one: nothing leaves the guest.
    hardware = _Hardware(identity, bind_spki=VMS_SPKI)
    service = _service(identity, hardware)
    with pytest.raises(CompatDomainError):
        await prod_compat.collect_attestation(service, "cd" * 32)
    assert len(hardware.quote_calls) == 1
    # A placement leaf named as the compat SPKI never gets as far as the provider.
    hardware = _Hardware(identity)
    service = _service(identity, hardware, placement=False)
    # Bypasses bind_placement's own refusal to show the per-request guard.
    service.placement = Placement(
        deployment_id=DEPLOYMENT_ID,
        container_address="10.89.0.2",
        reserved_spki_sha256s=frozenset({identity.spki_sha256}),
    )
    with pytest.raises(CompatDomainError):
        await prod_compat.collect_attestation(service, "cd" * 32)
    assert hardware.quote_calls == [] and hardware.evidence_calls == []


def test_quote_report_data_reads_prods_offsets():
    quote = build_synthetic_tdx_v4_quote()
    assert prod_compat.quote_report_data(quote).hex() == (
        "6162636431323334" + "00" * 56
    )
    v5 = bytearray(quote[:48]) + bytearray((2).to_bytes(2, "little") + (584).to_bytes(4, "little"))
    v5 += quote[48 : 48 + 584] + quote[632:]
    v5[0:2] = (5).to_bytes(2, "little")
    assert prod_compat.quote_report_data(bytes(v5)) == quote[568:632]
    snp = bytearray(1184)
    snp[0x50:0x90] = bytes(range(64))
    assert prod_compat.quote_report_data(bytes(snp)) == bytes(range(64))
    for bad in (b"", bytes(100), bytes(quote[:600]), bytes([6, 0]) + quote[2:]):
        with pytest.raises(CompatDomainError):
            prod_compat.quote_report_data(bad)


# --- nonce and request format ---------------------------------------------------------------


def test_only_a_64_hex_nonce_is_accepted():
    assert prod_compat.validate_quote_nonce("AB" * 32) == "ab" * 32
    for bad in ("ab" * 31, "ab" * 33, "zz" * 32, " " + "ab" * 32, "ab" * 32 + "\n",
                "0x" + "ab" * 31, None, 7, "ab" * 16 + " " + "ab" * 15 + "a"):
        with pytest.raises(CompatRequestError):
            prod_compat.validate_quote_nonce(bad)


@pytest.mark.asyncio
async def test_workload_attest_refuses_malformed_requests_before_any_collection(identity):
    hardware = _Hardware(identity)
    service = _service(identity, hardware, stated=True)
    app = prod_compat.build_workload_app(CLAIMS, service)
    async with TestClient(TestServer(app)) as client:
        for params in (
            {},
            {"nonce": "ab" * 31},
            {"nonce": "xy" * 32},
            [("nonce", "ab" * 32), ("nonce", "cd" * 32)],
            {"nonce": "ab" * 32, "name": "td"},
            {"nonce": "ab" * 32, "gpu_ids": "GPU-ffffffff-0000-4000-8000-000000000009"},
        ):
            response = await client.get("/server/attest", params=params)
            assert response.status == 400, params
        response = await client.get(
            "/server/attest", params={"nonce": "ab" * 32}, data=b"x"
        )
        assert response.status == 400
        assert (await client.post("/server/attest", params={"nonce": "ab" * 32})).status == 405
        assert (await client.get("/attest", params={"nonce": "ab" * 32})).status == 404
        assert (await client.get("/server/nvtrust/evidence")).status == 404
    assert hardware.quote_calls == [] and hardware.evidence_calls == []


@pytest.mark.asyncio
async def test_workload_surface_answers_only_the_placement_container(identity):
    hardware = _Hardware(identity)
    for service in (
        _service(identity, hardware, address="10.89.0.2"),
        _service(identity, hardware, placement=False),
    ):
        app = prod_compat.build_workload_app(CLAIMS, service)
        async with TestClient(TestServer(app)) as client:
            for path in ("/server/attest", "/server/devices", "/elsewhere"):
                response = await client.get(path, params={"nonce": "ab" * 32})
                assert response.status == 403
    assert hardware.quote_calls == []


# --- GPUs ---------------------------------------------------------------------------------


def test_gpu_selection_accepts_only_assigned_gpus_in_any_sek8s_form():
    first, second = GPUS
    assert prod_compat.select_gpus([], GPUS) == GPUS
    assert prod_compat.select_gpus([""], GPUS) == GPUS
    assert prod_compat.select_gpus([f"{second},{first}"], GPUS) == (second, first)
    assert prod_compat.select_gpus(
        [prod_compat.sanitized_gpu_id(first), second.upper().replace("GPU-", "")], GPUS
    ) == (first, second)
    assert prod_compat.select_gpus([first.upper()], GPUS) == (first,)
    for values in (
        ["GPU-ffffffff-0000-4000-8000-000000000009"],
        [f"{first},{first}"],
        [first, prod_compat.sanitized_gpu_id(first)],
        ["0"],
        ["GPU-0a1b2c3d"],
        [",".join([first] * 65)],
    ):
        with pytest.raises(CompatRequestError):
            prod_compat.select_gpus(values, GPUS)


def test_device_info_is_the_sek8s_shape_in_request_order():
    documents = prod_compat.device_info_documents(
        [_device(GPUS[1]), _device(GPUS[0]).model_dump()], GPUS
    )
    assert [doc["uuid"] for doc in documents] == [
        prod_compat.sanitized_gpu_id(gpu) for gpu in GPUS
    ]
    assert all(set(doc) == set(prod_compat.DEVICE_INFO_FIELDS) for doc in documents)
    assert all("-" not in doc["uuid"] and len(doc["uuid"]) == 32 for doc in documents)
    # Prod reads clock_rate / 1000 as MHz.
    assert documents[0]["clock_rate"] / 1000 == 2617
    with pytest.raises(prod_compat.ProdCompatError):
        prod_compat.device_info_documents([_device(GPUS[0])], GPUS)
    with pytest.raises(prod_compat.ProdCompatError):
        prod_compat.device_info_documents(
            [_device(GPUS[0]), _device(GPUS[0]), _device(GPUS[1])], GPUS
        )


@pytest.mark.asyncio
async def test_workload_devices_and_attest_carry_exactly_the_assigned_gpus(identity):
    hardware = _Hardware(identity)
    service = _service(identity, hardware, stated=True)
    app = prod_compat.build_workload_app(CLAIMS, service)
    async with TestClient(TestServer(app)) as client:
        response = await client.get("/server/devices", params={"gpu_ids": ",".join(GPUS)})
        assert response.status == 200
        devices = await response.json()
        assert [item["uuid"] for item in devices] == [
            prod_compat.sanitized_gpu_id(gpu) for gpu in GPUS
        ]
        # A quote for the container covers all of its GPUs, also when it names one.
        for params in ({}, {"gpu_ids": GPUS[1]}, {"gpu_ids": ",".join(reversed(GPUS))}):
            response = await client.get("/server/attest", params={"nonce": "ab" * 32, **params})
            assert response.status == 200
            assert len(json.loads((await response.json())["gpu_evidence"])) == len(GPUS)
    assert hardware.evidence_calls == [("ab" * 32, GPUS)] * 3


# --- validator signatures --------------------------------------------------------------------


def test_prods_request_signature_verifies_and_nothing_else_does(identity):
    validator = _validator()
    allowed = validator.ss58_address
    purpose = _purpose(identity)
    headers, _ = _prod_sign_request(validator, purpose=purpose)

    def verify(candidate, **kwargs):
        return prod_compat.verify_validator_signature(
            candidate, allowed_ss58=allowed, purpose=purpose, **kwargs
        )

    assert verify(headers) == allowed
    now = int(headers["X-Chutes-Nonce"])

    def refused(candidate, **kwargs):
        with pytest.raises(CompatAuthError):
            verify(candidate, **kwargs)

    # Bad signature: another key's, a flipped byte, another purpose, non-hex.
    other, _ = _prod_sign_request(BittensorKeypair.create_from_seed(OTHER_SEED), purpose=purpose)
    refused({**headers, "X-Chutes-Signature": other["X-Chutes-Signature"]})
    flipped = bytearray.fromhex(headers["X-Chutes-Signature"])
    flipped[0] ^= 1
    refused({**headers, "X-Chutes-Signature": flipped.hex()})
    refused(_prod_sign_request(validator, purpose="tee")[0])
    refused(_prod_sign_request(validator, payload={"nonce": "x"})[0])
    refused({**headers, "X-Chutes-Signature": "zz" * 64})
    # Another purpose, another TD's host or port, the endpoint without a key, and another key.
    refused(_prod_sign_request(validator, purpose="attest")[0])
    spki = identity.spki_sha256
    endpoint = f"vms_td_attest:{EXTERNAL_HOST}:{ATTESTATION_PORT}"
    another = prod_compat.generate_compat_identity(reserved_spki_sha256s={VMS_SPKI})
    for signed in (
        f"vms_td_attest:{EXTERNAL_HOST}:31003:{spki}",
        f"vms_td_attest:203.0.113.8:{ATTESTATION_PORT}:{spki}",
        endpoint,
        f"{endpoint}:",
        f"{endpoint}:{spki.upper()}",
        _purpose(another),
    ):
        refused(_prod_sign_request(validator, purpose=signed)[0])
    # Nor is a purpose without a key ever verified against, whoever names it.
    keyless, _ = _prod_sign_request(validator, purpose=endpoint)
    with pytest.raises(CompatAuthError):
        prod_compat.verify_validator_signature(keyless, allowed_ss58=allowed, purpose=endpoint)
    with pytest.raises(CompatAuthError):
        prod_compat.verify_validator_signature(headers, allowed_ss58=allowed, purpose="attest")
    # Nor is another purpose, whoever names it.
    named, _ = _prod_sign_request(validator, purpose="attest")
    with pytest.raises(CompatAuthError):
        prod_compat.verify_validator_signature(named, allowed_ss58=allowed, purpose="attest")
    # Wrong ss58: a valid signature by a key that is not the allowed validator.
    refused(other)
    refused({**headers, "X-Chutes-Hotkey": other["X-Chutes-Hotkey"]})
    # Stale and future: prod's own +-600 s window.
    verify(headers, now=now + 600)
    refused(headers, now=now + 601)
    verify(headers, now=now - 600)
    refused(headers, now=now - 601)
    # The nonce is part of the signed message.
    refused({**headers, "X-Chutes-Nonce": str(now - 1)})
    # Missing or malformed headers.
    for name in ("X-Chutes-Hotkey", "X-Chutes-Nonce", "X-Chutes-Signature"):
        refused({key: value for key, value in headers.items() if key != name})
    refused({**headers, "X-Chutes-Nonce": f"{now}.0"})
    refused({**headers, "X-Chutes-Nonce": "1" * 13})


def test_the_purpose_names_the_advertised_endpoint_and_the_compat_key(identity):
    spki = identity.spki_sha256
    assert prod_compat.vms_td_attest_purpose(EXTERNAL_HOST, ATTESTATION_PORT, spki) == _purpose(identity)
    assert _service(identity, _Hardware(identity)).settings.purpose == _purpose(identity)
    assert (
        prod_compat.vms_td_attest_purpose("td.example.org", 1, spki)
        == f"vms_td_attest:td.example.org:1:{spki}"
    )
    for host, port in (("", 1), ("a b", 1), ("203.0.113.7", 0), ("203.0.113.7", 65536),
                       ("203.0.113.7", "31002"), ("203.0.113.7", True), (None, 1)):
        with pytest.raises(ValueError):
            prod_compat.vms_td_attest_purpose(host, port, spki)
    for key in ("", None, spki[:-1], spki.upper(), spki + "0", spki + "\n"):
        with pytest.raises(ValueError):
            prod_compat.vms_td_attest_purpose(EXTERNAL_HOST, ATTESTATION_PORT, key)


@pytest.mark.asyncio
async def test_external_routes_refuse_unsigned_and_foreign_requests(identity, tmp_path):
    hardware = _Hardware(identity)
    service = _service(identity, hardware)
    runner, base = await _external_site(service, tmp_path)
    try:
        foreign, _ = _prod_sign_request(
            BittensorKeypair.create_from_seed(OTHER_SEED), purpose=_purpose(identity)
        )
        signed, _ = _prod_sign_request(_validator(), purpose=_purpose(identity))
        stale = {**signed, "X-Chutes-Nonce": str(int(time.time()) - 700)}
        # Signed for another certificate at the same endpoint.
        another = prod_compat.generate_compat_identity(reserved_spki_sha256s={VMS_SPKI})
        other_key, _ = _prod_sign_request(_validator(), purpose=_purpose(another))
        async with httpx.AsyncClient(verify=_unverified_tls()) as client:
            for path in (
                "/server/attest",
                f"/service/chute-service-{DEPLOYMENT_ID}/verify",
                f"/service/chute-service-{DEPLOYMENT_ID}/evidence",
            ):
                for headers in ({}, foreign, stale, other_key):
                    response = await client.get(
                        base + path, headers=headers, params={"nonce": "ab" * 32}
                    )
                    assert response.status_code == 401, (path, headers.keys())
                    assert response.json() == {"detail": "unauthorized"}
            # Signed, but not a route of this placement.
            for path in (
                "/service/chute-service-other/verify",
                f"/service/chute-service-{DEPLOYMENT_ID}/logs",
                "/server/devices",
                "/server/nvtrust/evidence",
            ):
                response = await client.get(base + path, headers=signed)
                assert response.status_code == 404, path
    finally:
        await runner.cleanup()
    assert hardware.quote_calls == []


@pytest.mark.asyncio
async def test_external_health_is_prods_probe_answer_and_nothing_else(identity, tmp_path):
    hardware = _Hardware(identity)
    service = _service(identity, hardware)
    runner, base = await _external_site(service, tmp_path)
    try:
        async with httpx.AsyncClient(verify=_unverified_tls()) as client:
            response = await client.get(base + "/health")
            assert response.status_code == 200
            assert response.json() == {"status": "healthy"}
            assert "X-Signature" not in response.headers
            # Unsigned access is only the fixed probe body: no query, no other method.
            assert (await client.get(base + "/health", params={"nonce": "ab" * 32})).status_code == 400
            assert (await client.post(base + "/health")).status_code == 405
            assert (await client.get(base + "/health/x")).status_code == 404
    finally:
        await runner.cleanup()
    assert hardware.quote_calls == []


# --- response shapes as prod parses them ------------------------------------------------------


@pytest.mark.asyncio
async def test_server_attest_is_what_prod_registration_verifies(identity, tmp_path):
    hardware = _Hardware(identity)
    service = _service(identity, hardware)
    runner, base = await _external_site(service, tmp_path)
    try:
        nonce = _nonce()  # prod's generate_nonce(): secrets.token_hex(32)
        headers, _ = _prod_sign_request(_validator(), purpose=_purpose(identity))
        status, response_headers, body, cert = await _prod_stream(
            f"{base}/server/attest", headers=headers, params={"nonce": nonce}
        )
    finally:
        await runner.cleanup()
    assert status == 200
    data = json.loads(body)
    # Prod isn't the container, so the answer states no workload.
    assert list(data) == ["quote", "gpu_evidence", "nvswitch_evidence", "miner_ss58"]
    # A host class without NVSwitches: an empty list, whose length prod compares with the class's 0.
    assert data["nvswitch_evidence"] == "[]"
    # The miner this TD serves (its signed boot claims): prod registers it only under that hotkey.
    assert data["miner_ss58"] == _grant().prod_miner_ss58
    bound_value, cert_hash = _prod_report_data(data["quote"])
    # The quote binds the nonce with the evidence, and the certificate the answer came over, which
    # prod pins.
    assert bound_value == _prod_bound_value(nonce, data)
    assert cert_hash == _spki_of(cert) == identity.spki_sha256
    assert cert_hash != VMS_SPKI
    gpu_evidence = json.loads(data["gpu_evidence"])
    assert isinstance(gpu_evidence, list) and len(gpu_evidence) == len(GPUS)
    assert hardware.evidence_calls == [(nonce, GPUS)]
    # X-Signature: RSA-PKCS1v15-SHA256 over the exact body with the attested key.
    cert.public_key().verify(
        base64.b64decode(response_headers["x-signature"]),
        body,
        padding.PKCS1v15(),
        hashes.SHA256(),
    )
    assert "x-chutes-hotkey" not in response_headers


def test_the_external_surface_states_only_a_valid_granted_miner(identity):
    service = _service(identity, _Hardware(identity))
    with pytest.raises(ValueError):
        prod_compat.build_external_app(_grant(prod_miner_ss58="not-an-ss58"), service)


@pytest.mark.asyncio
async def test_the_workload_surface_answers_as_sek8s_does(identity):
    """The container's /server/attest is the sek8s answer: quote, evidence and the workload."""
    service = _service(identity, _Hardware(identity), stated=True)
    app = prod_compat.build_workload_app(CLAIMS, service)
    async with TestClient(TestServer(app)) as client:
        response = await client.get("/server/attest", params={"nonce": "AB" * 32})
        document = await response.json()
    assert list(document) == ["quote", "gpu_evidence", "nvswitch_evidence", "workload"]
    assert document["workload"] == {
        "image_digest": IMAGE_DIGEST,
        "chute_id": CHUTE_ID,
        "config_id": DEPLOYMENT_ID,
    }
    bound_value, cert_hash = _prod_report_data(document["quote"])
    assert bound_value == _prod_bound_value("ab" * 32, document)
    assert cert_hash == identity.spki_sha256


# --- the bound value: sek8s' own, byte for byte -------------------------------------------------

BIND_WORKLOAD = {
    "image_digest": "sha256:" + "ab" * 32,
    "chute_id": "0f9e8d7c-6b5a-4938-8271-605f4e3d2c1b",
    "config_id": "6f1e2d3c-4b5a-4968-8776-655443322110",
}
BIND_GPU = '[{"certificate": "Zw==", "evidence": "Z3B1"}]'
BIND_SWITCH = '[{"certificate": "cw==", "evidence": "c3dpdGNo"}]'


# Values of sek8s' bind_nonce (sek8s 9cc25b07, src/sek8s/sek8s/workload/digest.py) for these inputs.
@pytest.mark.parametrize(
    "nonce, workload, gpu, switch, value",
    [
        ("11" * 32, BIND_WORKLOAD, BIND_GPU, BIND_SWITCH,
         "d37a59acc2e63725d91e7adec424ac0886bf5a1790469fe4a08bd8cb01e96ee9"),
        ("11" * 32, BIND_WORKLOAD, BIND_GPU, "[]",
         "253008ea1bde9b141ecab6d832bbb451c1cc070fb306cbc55afa83215f1838fc"),
        ("11" * 32, None, BIND_GPU, BIND_SWITCH,
         "95a2de28ac5e84df2039275a6383e87e08a9d8c7a0485fb38006261bd53ef72d"),
        ("11" * 32, None, BIND_GPU, "[]",
         "f497e4a5d140dca34682bf3ba364cdee18bbc6a030dba604e542ad5d9f64753a"),
        ("AB" * 32, BIND_WORKLOAD, BIND_GPU, BIND_SWITCH,
         "c226aaa3570f7feb69f7098e87c7446110c5f30c1a25f2ca5a278ee662f0eb3c"),
        ("AB" * 32, None, "[]", "[]",
         "24fc8647471ed0f2caadc0c94373efb2ea88ee77fb330fe91a60e9410d5bf98f"),
    ],
)
def test_the_bound_value_is_sek8s_own(nonce, workload, gpu, switch, value):
    assert prod_compat.bind_nonce(nonce, workload, gpu, switch) == value
    evidence = {"gpu_evidence": gpu, "nvswitch_evidence": switch}
    if workload is not None:
        evidence["workload"] = workload
    assert _prod_bound_value(nonce, evidence) == value


def _made_evidence(count: int, evidence_bytes: int, arch: str | None = None) -> str:
    """NVIDIA evidence as the collector gives it (the item list as JSON), of made-up bytes."""

    def made(name: str, length: int) -> str:
        blocks = (hashlib.sha256(f"{name} {n}".encode()).digest() for n in range(length // 32 + 1))
        return base64.b64encode(b"".join(blocks)[:length]).decode()

    return json.dumps(
        [
            {
                "certificate": made(f"certificate {arch} {index}", 4827),
                "evidence": made(f"evidence {arch} {index}", evidence_bytes),
                **({"arch": arch} if arch else {}),
            }
            for index in range(count)
        ]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "gpus, switches, value",
    [
        # Eight H200 with their four switches, and one RTX PRO 6000 without any.
        (
            _made_evidence(8, 4276, "HOPPER"),
            _made_evidence(4, 2170),
            "0c668aa468354725ab5d04af67b11fdc8d06e8934391f6cbebd732d022abc425",
        ),
        (
            _made_evidence(1, 4138, "BLACKWELL"),
            "[]",
            "bfac7f7f644435908ae9973e91f87c2793cd102b57eb112357f604539728681a",
        ),
    ],
)
async def test_a_whole_answer_binds_what_sek8s_would(identity, gpus, switches, value):
    """Made-up evidence of the real size and form; the values are what sek8s' bind_nonce gives for it."""
    hardware = _Hardware(identity)
    count = len(json.loads(gpus))

    async def evidence(nonce, asked):
        assert (nonce, len(asked)) == ("5a" * 32, count)
        return gpus, switches

    service = _service(identity, hardware, placement=False)
    service.settings = dataclasses.replace(
        service.settings,
        assigned_gpu_uuids=tuple(f"GPU-0a1b2c3d-0000-4000-8000-{i:012d}" for i in range(count)),
        nvswitch_count=len(json.loads(switches)),
    )
    service.backends = dataclasses.replace(service.backends, evidence=evidence)
    service.bind_placement(
        Placement(deployment_id=BIND_WORKLOAD["config_id"], container_address="127.0.0.1")
    )
    service.state_placement(
        _facts(
            deployment_id=BIND_WORKLOAD["config_id"],
            chute_id=BIND_WORKLOAD["chute_id"],
            image_digest=BIND_WORKLOAD["image_digest"],
        )
    )
    document = await prod_compat.collect_attestation(service, "5a" * 32, for_container=True)
    assert hardware.quote_calls == [value]
    assert list(document) == ["quote", "gpu_evidence", "nvswitch_evidence", "workload"]
    assert (document["gpu_evidence"], document["nvswitch_evidence"]) == (gpus, switches)
    assert document["workload"] == BIND_WORKLOAD


def test_the_bound_value_changes_with_every_input_and_needs_well_formed_ones():
    base = prod_compat.bind_nonce("11" * 32, BIND_WORKLOAD, BIND_GPU, BIND_SWITCH)
    changed = [
        prod_compat.bind_nonce("22" * 32, BIND_WORKLOAD, BIND_GPU, BIND_SWITCH),
        prod_compat.bind_nonce("11" * 32, None, BIND_GPU, BIND_SWITCH),
        prod_compat.bind_nonce("11" * 32, BIND_WORKLOAD, BIND_GPU + " ", BIND_SWITCH),
        prod_compat.bind_nonce("11" * 32, BIND_WORKLOAD, BIND_GPU, "[]"),
        *(
            prod_compat.bind_nonce(
                "11" * 32, {**BIND_WORKLOAD, name: value}, BIND_GPU, BIND_SWITCH
            )
            for name, value in (
                ("image_digest", "sha256:" + "cd" * 32),
                ("chute_id", BIND_WORKLOAD["config_id"]),
                ("config_id", BIND_WORKLOAD["chute_id"]),
            )
        ),
    ]
    assert len({base, *changed}) == len(changed) + 1
    with pytest.raises(CompatRequestError):
        prod_compat.bind_nonce("11" * 31, BIND_WORKLOAD, BIND_GPU, BIND_SWITCH)
    for digest in ("", "ab" * 32, "sha256:abc", "md5:" + "ab" * 32, "sha256:" + "AB" * 32, None):
        with pytest.raises(prod_compat.ProdCompatError):
            prod_compat.bind_nonce(
                "11" * 32, {**BIND_WORKLOAD, "image_digest": digest}, BIND_GPU, BIND_SWITCH
            )
    for value in ("ab" * 31, "AB" * 32, "", None):
        with pytest.raises(CompatDomainError):
            prod_compat.compat_report_data(value, VMS_SPKI)


@pytest.mark.asyncio
@pytest.mark.parametrize("for_container", [True, False])
async def test_no_caller_chooses_the_bytes_a_quote_carries(identity, for_container):
    """Whatever 32 bytes are asked for, the quote is over their hash with the evidence, and the
    evidence is collected for them first."""
    order = []

    class Hardware(_Hardware):
        async def quote(self, bound_value):
            order.append("quote")
            return await super().quote(bound_value)

        async def evidence(self, nonce, gpus):
            order.append("evidence")
            return await super().evidence(nonce, gpus)

    hardware = Hardware(identity)
    service = _service(identity, hardware, stated=True)
    for nonce in ("00" * 32, VMS_SPKI, identity.spki_sha256):
        document = await prod_compat.collect_attestation(service, nonce, for_container=for_container)
        assert ("workload" in document) is for_container
        assert hardware.evidence_calls[-1] == (nonce, GPUS)
        assert hardware.quote_calls[-1] == _prod_bound_value(nonce, document) != nonce
    assert order == ["evidence", "quote"] * 3


@pytest.mark.asyncio
async def test_the_container_gets_no_evidence_without_its_stated_workload(identity):
    hardware = _Hardware(identity)
    service = _service(identity, hardware)
    app = prod_compat.build_workload_app(CLAIMS, service)
    async with TestClient(TestServer(app)) as client:
        response = await client.get("/server/attest", params={"nonce": "ab" * 32})
        assert response.status == 409
        assert await response.json() == {"detail": "placement_not_ready"}
    assert hardware.quote_calls == [] and hardware.evidence_calls == []

    # Nor when its placement ends, or another begins, while the evidence is collected.
    for after in (lambda: None, lambda: _bind_again(service)):
        service = _service(identity, hardware, stated=True)

        async def evidence(nonce, gpus):
            service.unbind_placement()
            after()
            return await hardware.evidence(nonce, gpus)

        service.backends = dataclasses.replace(service.backends, evidence=evidence)
        with pytest.raises(prod_compat.PlacementNotReady):
            await prod_compat.collect_attestation(service, "ab" * 32, for_container=True)
    assert hardware.quote_calls == []

    # Nor when that happens while the quote is made.
    for after in (lambda: None, lambda: _bind_again(service)):
        service = _service(identity, hardware, stated=True)

        async def quote(bound_value):
            made = await hardware.quote(bound_value)
            service.unbind_placement()
            after()
            return made

        service.backends = dataclasses.replace(service.backends, quote=quote)
        with pytest.raises(prod_compat.PlacementNotReady):
            await prod_compat.collect_attestation(service, "ab" * 32, for_container=True)
    assert len(hardware.quote_calls) == 2


@pytest.mark.asyncio
async def test_an_ended_placement_leaves_no_answer_behind(identity):
    service = _service(identity, _Hardware(identity), stated=True)
    asked = time.monotonic()
    document = await prod_compat.collect_attestation(service, "ab" * 32, for_container=True)
    service.remember_collected(document)
    assert service.collected_since(document, asked)
    service.unbind_placement()
    _bind_again(service)
    assert not service.collected_since(document, asked)


def _bind_again(service):
    service.bind_placement(
        Placement(deployment_id=DEPLOYMENT_ID, container_address="127.0.0.1")
    )
    service.state_placement(_facts())


@pytest.mark.asyncio
@pytest.mark.parametrize("gpu_ids", [(), (GPUS[1],)])
async def test_a_protected_pcie_td_answers_with_every_switch(identity, gpu_ids):
    """Prod matches the length of the switch list with the host class's NVSwitches and appraises it
    with the GPU evidence under one nonce, whichever GPUs were asked for."""
    hardware = _Hardware(identity, switches=4)
    service = _service(identity, hardware, switches=4)
    nonce = "ab" * 32
    document = await prod_compat.collect_attestation(service, nonce, gpu_ids)
    assert isinstance(document["nvswitch_evidence"], str)
    switches = json.loads(document["nvswitch_evidence"])
    assert len(switches) == 4 and {item["evidence"] for item in switches} == {nonce}
    assert len({item["certificate"] for item in switches}) == 4
    assert len(json.loads(document["gpu_evidence"])) == len(gpu_ids or GPUS)


@pytest.mark.asyncio
@pytest.mark.parametrize("collected, passed_through", [(0, 4), (3, 4), (5, 4), (4, 0)])
async def test_an_answer_that_does_not_cover_the_switches_is_refused(
    identity, collected, passed_through
):
    service = _service(identity, _Hardware(identity, switches=collected), switches=passed_through)
    with pytest.raises(prod_compat.ProdCompatError, match="does not cover the TD's NVSwitches"):
        await prod_compat.collect_attestation(service, "ab" * 32)


@pytest.mark.asyncio
@pytest.mark.parametrize("raw", ["", "{}", "null", '[{"evidence": "x"}]', '["x"]'])
async def test_malformed_switch_evidence_is_refused(identity, raw):
    hardware = _Hardware(identity)

    async def evidence(nonce, gpus):
        return (await hardware.evidence(nonce, gpus))[0], raw

    service = _service(identity, hardware, switches=1)
    service.backends = dataclasses.replace(service.backends, evidence=evidence)
    with pytest.raises(prod_compat.ProdCompatError):
        await prod_compat.collect_attestation(service, "ab" * 32)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode, switches", [("protected-pcie", 4), ("none", 0)])
async def test_the_collector_gives_gpus_and_switches_of_one_run(monkeypatch, mode, switches):
    from chutes_guest_services.providers import nvtrust

    asked = []

    class Provider:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        async def get_evidence(self, name, nonce, gpu_ids=None, **kwargs):
            asked.append(kwargs)
            gpus = [{"certificate": gpu, "evidence": nonce} for gpu in gpu_ids]
            if mode == "none":
                return json.dumps(gpus)
            return json.dumps({
                "schema": nvtrust.FABRIC_EVIDENCE_SCHEMA,
                "gpus": gpus,
                "nvswitches": [{"certificate": f"s{i}", "evidence": nonce} for i in range(switches)],
            })

    monkeypatch.setattr(nvtrust, "NvEvidenceProvider", Provider)
    evidence = prod_compat.default_evidence("td", multi_gpu_mode=mode, nvswitch_count=switches)
    gpus, collected = map(json.loads, await evidence("ab" * 32, GPUS))
    assert [item["certificate"] for item in gpus] == list(GPUS)
    assert [item["certificate"] for item in collected] == [f"s{i}" for i in range(switches)]
    assert asked == [
        {"multi_gpu_mode": mode, "nvswitch_count": switches, "ppcie_mode_off": mode == "none"}
    ]


@pytest.mark.asyncio
async def test_chute_verify_and_evidence_are_what_prod_parses(identity, tmp_path):
    """Prod -> external /service/... -> the container's 8002 (the SDK, which calls the workload
    /server/attest with sha256(nonce + e2e_pubkey), at the claim with the claim body's hash
    appended) -> what prod parses."""

    hardware = _Hardware(identity)
    stored = {"nonce": _nonce()}  # the SDK's validator nonce for /verify
    claim_sha256 = hashlib.sha256(b'{"the":"claim"}').hexdigest()
    forwarded = []
    sdk = {}

    async def sdk_container(address, endpoint, params):
        forwarded.append((address, endpoint, dict(params)))
        verify = endpoint == "verify"
        bound = (
            _sdk_runtime_nonce(stored["nonce"], claim_sha256)
            if verify
            else _sdk_runtime_nonce(params["nonce"])
        )
        response = await sdk["client"].get(
            "/server/attest", params={"nonce": bound, "gpu_ids": ",".join(GPUS)}
        )
        answer = {"evidence": await response.json()}
        body = json.dumps(answer if verify else {**answer, **params}).encode()
        return ForwardedResponse(status=200, content_type="application/json", body=body)

    service = _service(identity, hardware, forward=sdk_container, stated=True)
    workload_app = prod_compat.build_workload_app(CLAIMS, service)
    runner, base = await _external_site(service, tmp_path)
    try:
        async with TestClient(TestServer(workload_app)) as client:
            sdk["client"] = client
            results = {}
            third_party = _nonce()
            for endpoint, params in (("verify", None), ("evidence", {"nonce": third_party})):
                headers, _ = _prod_sign_request(_validator(), purpose=_purpose(identity))
                results[endpoint] = await _prod_stream(
                    f"{base}/service/chute-service-{DEPLOYMENT_ID}/{endpoint}",
                    headers=headers,
                    params=params,
                )
    finally:
        await runner.cleanup()
    assert [item[:2] for item in forwarded] == [
        ("127.0.0.1", "verify"),
        ("127.0.0.1", "evidence"),
    ]
    assert forwarded[0][2] == {} and forwarded[1][2] == {"nonce": third_party}
    for endpoint, bound in (
        ("verify", stored["nonce"] + E2E_PUBKEY + claim_sha256),
        ("evidence", third_party + E2E_PUBKEY),
    ):
        status, headers, body, cert = results[endpoint]
        assert status == 200
        data = json.loads(body)
        bound_value, cert_hash = _prod_report_data(data["evidence"]["quote"])
        gpu_evidence = json.loads(data["evidence"]["gpu_evidence"])
        # sha256(nonce + e2e_pubkey + claim_sha256), the last only at a claim, with the workload and
        # the evidence; the GPUs are challenged with it alone.
        challenge = hashlib.sha256(bound.encode()).hexdigest()
        assert bound_value == _prod_bound_value(challenge, data["evidence"])
        assert {item["evidence"] for item in gpu_evidence} == {challenge}
        assert data["evidence"]["workload"]["config_id"] == DEPLOYMENT_ID
        assert cert_hash == _spki_of(cert) == identity.spki_sha256
        assert len(gpu_evidence) == len(GPUS)
        cert.public_key().verify(
            base64.b64decode(headers["x-signature"]), body, padding.PKCS1v15(), hashes.SHA256()
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ["verify", "evidence"])
async def test_only_evidence_collected_for_the_call_is_signed_whatever_the_chute_answers(
    identity, tmp_path, endpoint
):
    """The signature says what this guest knows. The chute's answer picks the evidence; a placement
    statement, other fields, another status, or evidence from an earlier call are not passed on."""
    hardware, asked, sdk = _Hardware(identity), _nonce(), {}

    async def collect():
        response = await sdk["client"].get("/server/attest", params={"nonce": _sdk_runtime_nonce(asked)})
        return await response.json()

    async def container(address, endpoint, params):
        status, document = await answer()
        body = document if isinstance(document, bytes) else json.dumps(document).encode()
        return ForwardedResponse(status=status, content_type="text/html", body=body)

    service = _service(identity, hardware, forward=container)
    service.state_placement(_facts())
    runner, base = await _external_site(service, tmp_path)
    statement = {**service.placement_statement(asked), "chute_id": "another-chute"}
    params = {"nonce": asked} if endpoint == "evidence" else None

    async def call():
        headers, _ = _prod_sign_request(_validator(), purpose=_purpose(identity))
        return await _prod_stream(
            f"{base}/service/chute-service-{DEPLOYMENT_ID}/{endpoint}", headers=headers, params=params
        )

    try:
        async with TestClient(TestServer(prod_compat.build_workload_app(CLAIMS, service))) as client:
            sdk["client"] = client
            earlier = await collect()

            async def changed():
                return {"evidence": {**await collect(), "quote": earlier["quote"][:-4] + "AAAA"}}

            async def other_workload():
                fresh = await collect()
                stated = {**fresh["workload"], "chute_id": "another-chute"}
                return {"evidence": {**fresh, "workload": stated}}

            async def no_workload():
                fresh = await collect()
                return {"evidence": {k: v for k, v in fresh.items() if k != "workload"}}

            refused = {
                "a placement statement": lambda: _done(200, statement),
                "a statement as the evidence": lambda: _done(200, {"evidence": statement}),
                "evidence from an earlier call": lambda: _done(200, {"evidence": earlier}),
                "another status": lambda: _done(418, {"evidence": earlier}),
                "not JSON": lambda: _done(200, b"<html>"),
                "a list": lambda: _done(200, [1]),
            }
            for name, answer in refused.items():
                status, headers, body, _cert = await call()
                assert (status, json.loads(body)) == (502, {"detail": "chute evidence service unavailable"}), name
                assert "x-signature" not in headers, name

            for altered in (changed, other_workload, no_workload):

                async def answer(altered=altered):
                    return 200, await altered()

                assert (await call())[0] == 502, altered.__name__

            # Its own fresh evidence, with everything around it left out.
            async def answer():
                extra = {**statement, "nonce": "chosen by the chute", "X-Signature": "x"}
                return 200, {**extra, "evidence": await collect()}

            status, headers, body, cert = await call()
    finally:
        await runner.cleanup()
    assert status == 200 and headers["content-type"].startswith("application/json")
    document = json.loads(body)
    assert set(document) == ({"evidence", "nonce"} if endpoint == "evidence" else {"evidence"})
    assert document.get("nonce", asked) == asked
    assert set(document["evidence"]) == {"quote", "gpu_evidence", "nvswitch_evidence", "workload"}
    assert {"x-chutes-hotkey", "x-chutes-nonce", "x-chutes-signature"}.isdisjoint(headers)
    cert.public_key().verify(
        base64.b64decode(headers["x-signature"]), body, padding.PKCS1v15(), hashes.SHA256()
    )


async def _done(status, document):
    return status, document


@pytest.mark.asyncio
async def test_a_malformed_evidence_nonce_is_refused_before_the_chute_is_asked(identity, tmp_path):
    runner, base = await _external_site(_service(identity, _Hardware(identity)), tmp_path)
    try:
        headers, _ = _prod_sign_request(_validator(), purpose=_purpose(identity))
        status, _h, _b, _c = await _prod_stream(
            f"{base}/service/chute-service-{DEPLOYMENT_ID}/evidence",
            headers=headers,
            params={"nonce": "not-hex"},
        )
    finally:
        await runner.cleanup()
    assert status == 400


# --- concurrency -----------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_one_collection_at_a_time_and_a_bounded_queue(identity):
    hold = asyncio.Event()
    hardware = _Hardware(identity, hold=hold)
    service = _service(identity, hardware, gate=EvidenceGate(queue_timeout=0.2), stated=True)
    first = asyncio.create_task(prod_compat.collect_attestation(service, "ab" * 32))
    while not hardware.evidence_calls:
        await asyncio.sleep(0)
    with pytest.raises(EvidenceBusy):
        await prod_compat.collect_attestation(service, "cd" * 32)
    app = prod_compat.build_workload_app(CLAIMS, service)
    async with TestClient(TestServer(app)) as client:
        response = await client.get("/server/attest", params={"nonce": "ef" * 32})
        assert response.status == 503
        assert response.headers["Retry-After"] == "5"
    hold.set()
    await first
    assert hardware.evidence_calls == [("ab" * 32, GPUS)] and len(hardware.quote_calls) == 1

    # Queued requests within the timeout all complete, never two collections at once.
    hardware = _Hardware(identity)
    service = _service(identity, hardware, gate=EvidenceGate(queue_timeout=5))
    results = await asyncio.gather(
        *(prod_compat.collect_attestation(service, f"{index:02x}" * 32) for index in range(6))
    )
    assert len(results) == 6 and hardware.max_active == 1
    with pytest.raises(ValueError):
        EvidenceGate(concurrency=0)


# --- logging ---------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_nothing_secret_is_logged(identity, tmp_path):
    lines = []
    sink = logger.add(lambda message: lines.append(str(message)), level="DEBUG")
    hardware = _Hardware(identity)
    service = _service(identity, hardware)
    runner, base = await _external_site(service, tmp_path)
    nonce = _nonce()
    headers, _ = _prod_sign_request(_validator(), purpose=_purpose(identity))
    try:
        await _prod_stream(f"{base}/server/attest", headers=headers, params={"nonce": nonce})
        refused = {**headers, "X-Chutes-Nonce": str(int(time.time()) - 700)}
        await _prod_stream(f"{base}/server/attest", headers=refused, params={"nonce": nonce})
    finally:
        await runner.cleanup()
        logger.remove(sink)
    text = "\n".join(lines)
    assert "prod-compat GET /server/attest" in text
    (bound_value,) = hardware.quote_calls
    for secret in (
        nonce,
        bound_value,
        headers["X-Chutes-Signature"],
        identity.key_pem.decode().splitlines()[1],
    ):
        assert secret not in text
    assert hardware.evidence_calls == [(nonce, GPUS)]


def test_settings_refuse_malformed_inputs(identity):
    base = dict(
        identity=identity,
        allowed_validator_ss58=_validator().ss58_address,
        assigned_gpu_uuids=GPUS,
        reserved_spki_sha256s=frozenset({VMS_SPKI}),
        evidence_name="td",
        external_host=EXTERNAL_HOST,
        attestation_port=ATTESTATION_PORT,
    )
    CompatSettings(**base)
    for change in (
        {"allowed_validator_ss58": "not-an-address"},
        {"assigned_gpu_uuids": ()},
        {"assigned_gpu_uuids": (GPUS[0], GPUS[0])},
        {"assigned_gpu_uuids": (GPUS[0].upper(),)},
        {"assigned_gpu_uuids": list(GPUS)},
        {"evidence_name": ""},
        {"external_host": ""},
        {"attestation_port": 0},
        {"attestation_port": None},
        {"nvswitch_count": -1},
        {"nvswitch_count": None},
        {"nvswitch_count": True},
    ):
        with pytest.raises(ValueError):
            CompatSettings(**{**base, **change})
    with pytest.raises(CompatDomainError):
        CompatSettings(**{**base, "reserved_spki_sha256s": frozenset()})
    for placement in (
        {"deployment_id": "../x", "container_address": "10.89.0.2"},
        {"deployment_id": DEPLOYMENT_ID, "container_address": "::1"},
    ):
        with pytest.raises(ValueError):
            Placement(**placement)
    assert datetime.now(timezone.utc) < x509.load_pem_x509_certificate(
        identity.cert_pem
    ).not_valid_after_utc


# --- the placement statement ------------------------------------------------------------------

# The fields prod requires of the placement statement.
PROD_PLACEMENT_FIELDS = (
    "schema",
    "nonce",
    "deployment_id",
    "chute_id",
    "image_digest",
    "code_sha256",
    "build_manifest_sha256",
    "models",
    "models_checked",
)


def _facts(**changes):
    values = dict(
        deployment_id=DEPLOYMENT_ID,
        chute_id=CHUTE_ID,
        image_digest=IMAGE_DIGEST,
        code_sha256=CODE_SHA256,
        build_manifest_sha256=BUILD_SHA256,
        models=MODELS,
    )
    values.update(changes)
    return prod_compat.PlacementFacts(**values)


@pytest.mark.asyncio
async def test_the_placement_statement_waits_for_checked_models_and_the_container(identity, tmp_path):
    hardware = _Hardware(identity)
    service = _service(identity, hardware)
    runner, base = await _external_site(service, tmp_path)
    nonce = _nonce()
    try:
        headers, _ = _prod_sign_request(_validator(), purpose=_purpose(identity))
        # Bound, but the models are not yet checked and the container not yet created.
        status, _headers, body, _cert = await _prod_stream(
            f"{base}/server/placement", headers=headers, params={"nonce": nonce}
        )
        assert status == 409 and json.loads(body) == {"detail": "placement_not_ready"}
        service.state_placement(_facts())
        status, response_headers, body, cert = await _prod_stream(
            f"{base}/server/placement", headers=headers, params={"nonce": nonce}
        )
        assert status == 200
        statement = json.loads(body)
        assert tuple(statement) == PROD_PLACEMENT_FIELDS
        assert statement == {
            "schema": "chutes.vms-td-placement.v1",
            "nonce": nonce,
            "deployment_id": DEPLOYMENT_ID,
            "chute_id": CHUTE_ID,
            "image_digest": IMAGE_DIGEST,
            "code_sha256": CODE_SHA256,
            "build_manifest_sha256": BUILD_SHA256,
            "models": list(MODELS),
            "models_checked": True,
        }
        # Over the pinned compat key, body-signed like every other answer.
        assert _spki_of(cert) == identity.spki_sha256
        cert.public_key().verify(
            base64.b64decode(response_headers["x-signature"]), body, padding.PKCS1v15(), hashes.SHA256()
        )
        # The nonce is echoed exactly as sent.
        upper = nonce.upper()
        status, _headers, body, _cert = await _prod_stream(
            f"{base}/server/placement", headers=headers, params={"nonce": upper}
        )
        assert status == 200 and json.loads(body)["nonce"] == upper
        # Once the placement is unbound (stop, failed start), it is not ready again.
        service.unbind_placement()
        status, _headers, body, _cert = await _prod_stream(
            f"{base}/server/placement", headers=headers, params={"nonce": nonce}
        )
        assert status == 409
    finally:
        await runner.cleanup()
    assert hardware.quote_calls == []


@pytest.mark.asyncio
async def test_the_placement_statement_refuses_unsigned_foreign_and_malformed_requests(identity, tmp_path):
    service = _service(identity, _Hardware(identity))
    service.state_placement(_facts())
    runner, base = await _external_site(service, tmp_path)
    try:
        signed, _ = _prod_sign_request(_validator(), purpose=_purpose(identity))
        foreign, _ = _prod_sign_request(BittensorKeypair.create_from_seed(OTHER_SEED), purpose=_purpose(identity))
        other_purpose, _ = _prod_sign_request(_validator(), purpose="attest")
        stale = {**signed, "X-Chutes-Nonce": str(int(time.time()) - 700)}
        async with httpx.AsyncClient(verify=_unverified_tls()) as client:
            for headers in ({}, foreign, other_purpose, stale):
                response = await client.get(
                    base + "/server/placement", headers=headers, params={"nonce": _nonce()}
                )
                assert response.status_code == 401 and response.json() == {"detail": "unauthorized"}
            for params in ({}, {"nonce": "ab" * 31}, {"nonce": _nonce(), "x": "1"}):
                response = await client.get(base + "/server/placement", headers=signed, params=params)
                assert response.status_code == 400, params
            repeated = await client.get(
                base + "/server/placement?nonce=" + _nonce() + "&nonce=" + _nonce(), headers=signed
            )
            assert repeated.status_code == 400
            assert (await client.post(base + "/server/placement", headers=signed)).status_code == 405
    finally:
        await runner.cleanup()


def test_placement_facts_are_exact_and_only_for_the_bound_placement(identity):
    service = _service(identity, _Hardware(identity))
    with pytest.raises(RuntimeError):
        service.state_placement(_facts(deployment_id="another-deployment"))
    unbound = _service(identity, _Hardware(identity), placement=False)
    with pytest.raises(RuntimeError):
        unbound.state_placement(_facts())
    with pytest.raises(prod_compat.PlacementNotReady):
        unbound.placement_statement(_nonce())
    second = {**MODELS[0], "repo_id": "AAA/first"}
    for change in (
        {"image_digest": "ab" * 32},
        {"image_digest": "sha256:" + "AB" * 32},
        {"code_sha256": "x"},
        {"build_manifest_sha256": CODE_SHA256.upper()},
        {"models": ()},
        {"models": (MODELS[0], second)},  # not sorted
        {"models": ({**MODELS[0], "extra": 1},)},
        {"chute_id": "../x"},
    ):
        with pytest.raises(ValueError):
            _facts(**change)
    service.state_placement(_facts())
    with pytest.raises(CompatRequestError):
        service.placement_statement("not-a-nonce")
