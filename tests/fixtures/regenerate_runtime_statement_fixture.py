#!/usr/bin/env python3
"""Regenerate ``tests/fixtures/runtime_statement_v1.json``.

The frozen evidence-v2 vector: one ``chutes.instance-evidence.v2`` bundle over a signed runtime
statement, with its quote, DCAP verdict, release receipt and intent, the negatives each verifier
must refuse, the release-status overlays, the placement-identity generations and a fabric vector.
Every key, certificate, quote, verdict, receipt and signature in it is synthetic and test-only; it
is never a trust root. The output is deterministic.

Run from the repository root:

    python tests/fixtures/regenerate_runtime_statement_fixture.py [--check]

With ``--check`` it verifies the fixture and writes nothing.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import copy
import hashlib
import json
import struct
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

FIXTURES = Path(__file__).resolve().parent
REPO_ROOT = FIXTURES.parents[1]
FIXTURE_NAME = "runtime_statement_v1.json"

sys.path[:] = [
    entry for entry in sys.path if entry and Path(entry).resolve() != FIXTURES
]
for _package in ("chutes-guest-common", "chutes-agent"):
    _path = str(REPO_ROOT / "src" / _package)
    if _path not in sys.path:
        sys.path.insert(0, _path)

from chutes_agent.workload_credentials import (  # noqa: E402
    WorkloadDelegationClaimsV1,
    build_workload_leaf,
)
from cryptography import x509  # noqa: E402
from cryptography.hazmat.primitives import hashes, serialization  # noqa: E402
from cryptography.hazmat.primitives.asymmetric import ec  # noqa: E402
from cryptography.hazmat.primitives.asymmetric.ed25519 import (  # noqa: E402
    Ed25519PrivateKey,
)
from cryptography.x509.oid import NameOID  # noqa: E402
from chutes_guest_common import report_data_tags  # noqa: E402
from chutes_guest_common.runtime_statement import (  # noqa: E402
    canonical,
    cert_identity,
    nvidia_statement_nonce,
    statement_report_data_nonce,
    validate_runtime_evidence,
)

SCHEMA = "chutes.runtime-statement-vector.v1"
LABEL = "chutes synthetic test-only"
_P256_ORDER = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551
# Every certificate is valid 2026-01-01 .. 2099-12-31 (verify_runtime_leaf reads the wall clock).
NOT_BEFORE = datetime(2026, 1, 1, tzinfo=timezone.utc)
NOT_AFTER = datetime(2099, 12, 31, 23, 59, 59, tzinfo=timezone.utc)
LEAF_ISSUED = datetime(2026, 1, 2, tzinfo=timezone.utc)
ISSUED_AT = datetime(2026, 6, 1, tzinfo=timezone.utc)
VERIFICATION_TIME = ISSUED_AT + timedelta(seconds=60)
RECEIPT_CREATED = "2026-05-01T00:00:00.000000Z"
# TDX TD attributes, little-endian memory order as dcap-qvl serialises them: SEPT_VE_DISABLE
# (bit 28) set, DEBUG (bit 0) clear.
TD_ATTRIBUTES = (1 << 28).to_bytes(8, "little")
TD_ATTRIBUTES_DEBUG = ((1 << 28) | 1).to_bytes(8, "little")


def _digest(label: str) -> bytes:
    return hashlib.sha256(f"{LABEL}: {label}".encode("ascii")).digest()


def _hex(label: str) -> str:
    return _digest(label).hex()


def _hex96(label: str) -> str:
    return (_digest(label) + _digest(label + " (2)")[:16]).hex().upper()


def _ec_key(label: str) -> ec.EllipticCurvePrivateKey:
    scalar = int.from_bytes(_digest(label), "big") % (_P256_ORDER - 1) + 1
    return ec.derive_private_key(scalar, ec.SECP256R1())


def _pem_key(key) -> str:
    return key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ).decode("ascii")


def _pem_public(key) -> str:
    return (
        key.public_key()
        .public_bytes(
            serialization.Encoding.PEM,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        .decode("ascii")
    )


def _pem_cert(cert: x509.Certificate) -> str:
    return cert.public_bytes(serialization.Encoding.PEM).decode("ascii")


@contextlib.contextmanager
def _deterministic_certificate_signing():
    """RFC 6979 ECDSA for every certificate built inside the block (the real leaf builder included),
    so the vector is reproducible byte for byte; restored on exit."""
    original = x509.CertificateBuilder.sign

    def sign(self, private_key, algorithm, backend=None, **kwargs):
        if isinstance(private_key, ec.EllipticCurvePrivateKey):
            kwargs.setdefault("ecdsa_deterministic", True)
        return original(self, private_key, algorithm, backend, **kwargs)

    x509.CertificateBuilder.sign = sign
    try:
        yield
    finally:
        x509.CertificateBuilder.sign = original


def _agent_certificate(key, common_name: str) -> x509.Certificate:
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, common_name)])
    return (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(1)
        .not_valid_before(NOT_BEFORE)
        .not_valid_after(NOT_AFTER)
        .sign(key, hashes.SHA256())
    )


def _leaf(agent_cert, agent_key, leaf_key, workload: dict, generation: dict, server):
    claims = WorkloadDelegationClaimsV1(
        config_id=workload["config_id"],
        chute_id=workload["chute_id"],
        user_id=workload["owner"],
        job_id=workload["job_id"],
        server_id=server,
        container_repository=workload["container_repository"],
        container_manifest_digest=workload["container_manifest_digest"],
        launch_token_sha256=_hex("launch token " + workload["config_id"]),
        issuer_spki_sha256=cert_identity(_pem_cert(agent_cert))[1],
        delegation_serial=2,
        lease_id=generation["lease_id"],
        lease_generation=generation["lease_generation"],
        process_incarnation=generation["process_incarnation"],
        issued_at=LEAF_ISSUED.strftime("%Y-%m-%dT%H:%M:%SZ"),
    )
    return build_workload_leaf(
        issuer_certificate=agent_cert,
        issuer_private_key=agent_key,
        leaf_public_key=leaf_key.public_key(),
        claims=claims,
        now=LEAF_ISSUED,
    )


def _sign_statement(key, statement: dict) -> str:
    signature = key.sign(
        canonical(statement), ec.ECDSA(hashes.SHA256(), deterministic_signing=True)
    )
    return base64.b64encode(signature).decode("ascii")


def _bind(statement: dict, *, tagged: bool = True) -> str:
    """Set the statement's binding; returns the slot. ``tagged=False`` builds the untagged
    slot ``sha256(nonce || sha256(statement - binding))`` (the ``untagged_slot`` negative only)."""
    if tagged:
        slot = statement_report_data_nonce(statement)
    else:
        body = json.loads(canonical(statement))
        body.pop("binding", None)
        slot = hashlib.sha256(
            bytes.fromhex(body["caller_nonce"])
            + hashlib.sha256(canonical(body)).digest()
        ).hexdigest()
    statement["binding"] = {
        "report_data_nonce": slot,
        "report_data_protocol": "runtime-statement",
    }
    return slot


def build_tdx_v4_quote(
    measurements: dict, report_data: bytes, *, attributes=TD_ATTRIBUTES, version=4
) -> bytes:
    """The synthetic quote-v4 layout of ``tests/fixtures/tdx_synthetic.py`` plus TD attributes:
    a 48-byte header, the 584-byte TD report and a signature-data length/body. Parser evidence
    only: no Intel signature."""
    signature = _digest("quote signature body") * 2
    quote = bytearray(636 + len(signature))
    struct.pack_into(
        "<HHI16s20s",
        quote,
        0,
        version,
        2,
        0x81,
        bytes.fromhex("939A7233F79C4CA9940A0DB3957F0607"),
        bytes(20),
    )
    report = 48
    quote[report + 120 : report + 128] = attributes
    quote[report + 136 : report + 184] = bytes.fromhex(measurements["mrtd"])
    for index in range(4):
        start = report + 328 + index * 48
        quote[start : start + 48] = bytes.fromhex(measurements[f"rtmr{index}"])
    quote[report + 520 : report + 584] = report_data
    struct.pack_into("<I", quote, 632, len(signature))
    quote[636:] = signature
    return bytes(quote)


def dcap_verdict(measurements: dict, report_data: bytes, *, attributes=TD_ATTRIBUTES):
    """The TD10-shaped JSON a stubbed ``dcap_qvl.verify_with_root_ca(...).to_json()`` returns."""
    return {
        "status": "UpToDate",
        "advisory_ids": [],
        "report": {
            "TD10": {
                "td_attributes": attributes.hex(),
                "mr_td": measurements["mrtd"],
                **{f"rt_mr{index}": measurements[f"rtmr{index}"] for index in range(4)},
                "report_data": report_data.hex(),
            }
        },
    }


def _quote_pair(measurements, slot, agent_spki, **kwargs):
    report_data = bytes.fromhex(slot) + bytes.fromhex(agent_spki)
    attributes = kwargs.get("attributes", TD_ATTRIBUTES)
    raw = build_tdx_v4_quote(measurements, report_data, **kwargs)
    return (
        base64.b64encode(raw).decode("ascii"),
        dcap_verdict(measurements, report_data, attributes=attributes),
    )


def project_placement_identity(statement: dict, server_id: str) -> dict:
    """The reference projection (chutes-attest's rule): the top-level identity plus every
    non-null statement generation field; ``server_id`` comes from the serving leaf's claims.
    """
    return {
        "schema": "chutes.cpu-placement.v1",
        "server_id": server_id,
        "config_id": statement["workload"]["config_id"],
        "instance_id": statement["workload"]["instance_id"],
        "deployment_model": statement["platform"]["deployment_model"],
        "cert_spki_sha256": statement["keys"]["agent_spki_sha256"],
        "serving_spki_sha256": statement["keys"]["serving_spki_sha256"],
        "generation": {
            key: value
            for key, value in sorted(statement["generation"].items())
            if value is not None
        },
    }


def _opaque(prefix: str, index: int) -> str:
    return base64.b64encode(
        f"{LABEL}: {prefix} {index} (opaque; no parser reads it)".encode("ascii")
    ).decode("ascii")


def _receipt(platform: dict, pin: dict, receipt_key, l0_key) -> tuple[dict, dict]:
    """A v2 receipt envelope (``receipt_signature.version: 2`` over the v2 message
    ``receipt_id || created_at || "\\n" || sha256(canonical(transparency))``, as the Chutes
    validator signs it) whose document carries the full key set; the digest and the Ed25519
    envelope signature are genuine under the test-only receipt key, the L0 block verifies under
    the vector's test-only publisher registry, and the provenance/reproduction records are
    test-only placeholders (the consumers stub ``verify_receipt``)."""
    l0_public = base64.b64encode(
        l0_key.public_key().public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw
        )
    ).decode("ascii")
    l0_key_id = _hex("l0 publisher key id")
    manifest = {
        "schema": "chutes.l0-bootstrap",
        "version": 2,
        "channel": "c3-test-channel",
        "tee_type": "tdx",
        "compute_type": "cpu",
        "key_id": l0_key_id,
        "key_epoch": 1,
        "generation": 1,
        "l0_version": "26.04.0-c3",
        "issued_at": "2026-04-30T00:00:00Z",
        "expires_at": "2026-05-06T00:00:00Z",
        "squashfs": {"sha256": _hex("l0 squashfs")},
        "kernel": {"sha256": _hex("l0 kernel")},
        "initrd": {"sha256": _hex("l0 initrd")},
        "cmdline": {"sha256": _hex("l0 cmdline")},
    }
    encoded = canonical(manifest)
    signed_manifest = {
        "manifest": manifest,
        "signature": base64.b64encode(l0_key.sign(encoded)).decode("ascii"),
    }
    registry = {
        "schema": "chutes.l0-publisher-keys",
        "version": 1,
        "keys": [
            {
                "key_id": l0_key_id,
                "epoch": 1,
                "public_key": l0_public,
                "enabled": True,
                "not_before": "2026-01-01T00:00:00Z",
                "not_after": "2099-12-31T00:00:00Z",
            }
        ],
    }
    placeholder = canonical({"test_only": "placeholder record, not cosign-signed"})
    placeholder_text = placeholder.decode("ascii") + "\n"
    document = {
        "schema": "chutes.release-receipt.v1",
        "version": 1,
        "release_id": platform["release_id"],
        "channel": "c3-test-channel",
        "tee_type": "tdx",
        "compute_type": "cpu",
        "supersedes_receipt_id": None,
        "source": {"status": "not-declared"},
        "build_inputs": {"status": "not-declared"},
        "artifacts": [
            {
                "role": "chute",
                "url": None,
                "sha256": platform["image_sha256"],
                "kernel_sha256": None,
                "initrd_sha256": None,
                "cmdline_sha256": None,
                "debug": False,
                "version": platform["image_version"],
                "verity_roothash": None,
                "rootfs_manifest_sha256": None,
            }
        ],
        "l0": {
            "version": manifest["l0_version"],
            "squashfs_sha256": manifest["squashfs"]["sha256"],
            "generation": manifest["generation"],
            "manifest_digest": hashlib.sha256(encoded).hexdigest(),
            "key_id": l0_key_id,
            "key_epoch": 1,
            "signed_manifest": signed_manifest,
            "storage_closure_present": False,
            "storage_closure_exempt": True,
        },
        "launch_profiles": [
            {
                "role": "chute",
                "measurement_name": pin["name"],
                "profile_id": pin["name"],
                "shape_id": None,
                "vcpus": 1,
                "memory_mib": 8192,
                "machine_type": None,
                "gpu_count": 0,
                "expected_gpus": [],
            }
        ],
        "expected_measurements": [pin],
        "provenance": [
            {
                "role": "chute",
                "schema_version": 4,
                "payload": placeholder_text,
                "signature": "TEST-ONLY-NOT-A-COSIGN-SIGNATURE",
                "signer_key_id": None,
                "payload_sha256": hashlib.sha256(
                    placeholder_text.encode("ascii")
                ).hexdigest(),
            }
        ],
        "reproduction": {"matched": True, "records": []},
        "qualification": {
            "status": "hardware-qualified",
            "bundles": [],
            "records": [
                {
                    "role": "chute",
                    "measurement_name": pin["name"],
                    "status": "hardware-captured",
                }
            ],
        },
        "posture": {
            "debug": False,
            "rc": False,
            "dev_overrides_applied": False,
            "unsigned_debug": False,
        },
    }
    receipt_id = hashlib.sha256(
        json.dumps(
            document,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("ascii")
        + b"\n"
    ).hexdigest()
    receipt_key_id = hashlib.sha256(
        receipt_key.public_key().public_bytes(
            serialization.Encoding.DER,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    ).hexdigest()
    transparency = {"mode": "none", "entries": []}
    transparency_sha256 = hashlib.sha256(
        json.dumps(
            transparency,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("ascii")
        + b"\n"
    ).hexdigest()
    envelope_message = (
        receipt_id + RECEIPT_CREATED + "\n" + transparency_sha256
    ).encode("ascii")
    receipt = {
        "receipt_id": receipt_id,
        "document": document,
        "created_at": RECEIPT_CREATED,
        "receipt_signature": {
            "key_id": receipt_key_id,
            "algorithm": "ed25519",
            "version": 2,
            "signature": base64.b64encode(receipt_key.sign(envelope_message)).decode(
                "ascii"
            ),
        },
        "transparency": transparency,
    }
    return receipt, registry


# What the agent emits for every bare-metal CPU and platform-GPU placement:
# ``enrollment_generation`` is the agent's fixed 1 (chutes_agent/service.py) and
# ``placement_generation`` the signed launch's 1 (the Chutes validator signs CPU and GPU
# launches with 1), so a real provisioning token's generation claims equal the verified identity's.
MODEL_B_GENERATIONS = {"enrollment_generation": 1, "placement_generation": 1}


def _generation(**values) -> dict:
    base = {
        "workload_process_incarnation": None,
        "boot_generation": None,
        "enrollment_generation": None,
        "placement_generation": None,
        "process_incarnation": None,
        "attestation_id": None,
        "lease_id": None,
        "lease_generation": None,
        "launch_reservation_id": None,
    }
    base.update(values)
    return base


def build_vector() -> dict:
    with _deterministic_certificate_signing():
        return _build_vector()


def _build_vector() -> dict:
    agent_key, leaf_key = _ec_key("agent key"), _ec_key("serving leaf key")
    agent_cert = _agent_certificate(agent_key, "synthetic-c3-agent")
    agent_pem = _pem_cert(agent_cert)
    agent_spki = cert_identity(agent_pem)[1]
    receipt_key = Ed25519PrivateKey.from_private_bytes(_digest("receipt signing key"))
    l0_key = Ed25519PrivateKey.from_private_bytes(_digest("l0 publisher key"))
    server_id = "c3-server"
    caller_nonce = _hex("caller nonce")
    measurement_name = "c3-chute-tdx-1vcpu-8g"
    platform = {
        "tee_type": "tdx",
        "provider": "bare-metal",
        "deployment_model": "model-b",
        "release_id": "c3-release-0001",
        "release_target_sha256": _hex("release target"),
        "measurement_name": measurement_name,
        "image_sha256": _hex("chute image"),
        "image_version": "1.14.0",
        "profile_id": measurement_name,
    }
    measurements = {
        "mrtd": _hex96("mrtd"),
        "rtmr0": _hex96("rtmr0"),
        "rtmr1": _hex96("rtmr1"),
        "rtmr2": _hex96("rtmr2"),
        "rtmr3": _hex96("runtime rtmr3"),
    }
    pin = {
        "name": measurement_name,
        "role": "chute",
        "tee_type": "tdx",
        "provider": "bare-metal",
        "origin": "hardware-captured",
        "reproduced": True,
        "image_sha256": platform["image_sha256"],
        "config_fingerprint": _hex("pin config fingerprint"),
        "mrtd": measurements["mrtd"],
        "rtmr0": measurements["rtmr0"],
        "rtmr1": measurements["rtmr1"],
        "rtmr2": measurements["rtmr2"],
        "boot_rtmr3": None,
        "runtime_rtmr3": measurements["rtmr3"],
        **{
            name: None
            for name in (
                "measurement",
                "policy",
                "min_tcb",
                "expected_vmpl",
                "processor_model",
                "id_key_digest",
                "vtpm_pcrs",
                "vtpm_security_flags",
            )
        },
    }
    workload = {
        "kind": "chute",
        "config_id": "c3-config",
        "instance_id": "c3-instance",
        "chute_id": "c3-chute",
        "job_id": None,
        "owner": "c3-owner",
        "container_manifest_digest": "sha256:" + _hex("container manifest"),
        "descriptor_closure_sha256": None,
        "code_sha256": _hex("delivered chute source"),
        "validator_ss58": "5C3SyntheticValidatorHotkeyTestOnly",
        "container_repository": "registry.test/c3/chute",
    }
    generation = _generation(
        workload_process_incarnation="c3-workload-process",
        boot_generation=3,
        **MODEL_B_GENERATIONS,
        process_incarnation="c3-process",
        launch_reservation_id="c3-reservation",
    )
    leaf = _leaf(agent_cert, agent_key, leaf_key, workload, generation, server_id)
    leaf_pem = _pem_cert(leaf)
    _, leaf_spki, leaf_digest = cert_identity(leaf_pem)
    statement = {
        "schema": "chutes.runtime-statement.v1",
        "version": 1,
        "issued_at": ISSUED_AT.isoformat(),
        "expires_at": (ISSUED_AT + timedelta(seconds=120)).isoformat(),
        "caller_nonce": caller_nonce,
        "platform": platform,
        "workload": workload,
        "generation": generation,
        "keys": {
            "agent_spki_sha256": agent_spki,
            "serving_spki_sha256": leaf_spki,
            "serving_certificate_sha256": leaf_digest,
            "e2e_pubkey": base64.b64encode(_digest("ml-kem e2e public key") * 4).decode(
                "ascii"
            ),
        },
        "gpu": None,
        "posture": {
            "debug_attribute": None,
            "dev_flags": [],
            "serving_key_is_agent_key": False,
            "statement_key_exported_to_workload": False,
        },
    }
    slot = _bind(statement)
    quote, verdict = _quote_pair(measurements, slot, agent_spki)
    receipt, registry = _receipt(platform, pin, receipt_key, l0_key)
    event_log = f"{LABEL}: CCEL event log (the replay is stubbed in every test of this vector)"
    event_log = event_log.encode("ascii")
    bundle = {
        "schema": "chutes.instance-evidence.v2",
        "version": 2,
        "instance_id": workload["instance_id"],
        "tee_type": "tdx",
        "provider": "bare-metal",
        "deployment_model": "model-b",
        "quote": quote,
        "snp_cert_chain": None,
        "vtpm_quote": None,
        "nvidia_evidence": [],
        "nvswitch_evidence": [],
        "event_log": base64.b64encode(event_log).decode("ascii"),
        "event_log_sha256": hashlib.sha256(event_log).hexdigest(),
        "statement": statement,
        "statement_signature": _sign_statement(agent_key, statement),
        "agent_certificate": agent_pem,
        "serving_certificate": leaf_pem,
        "receipt_id": receipt["receipt_id"],
        "measurement_name": measurement_name,
        "relay": "validator",
        "release_status": "active",
        "superseded_by_release_id": None,
    }
    intent = {
        "receipt_ids": [receipt["receipt_id"]],
        "owner": workload["owner"],
        "chute_id": workload["chute_id"],
        "config_id": workload["config_id"],
        "instance_id": workload["instance_id"],
        "container_manifest_digest": workload["container_manifest_digest"],
    }
    vector = {
        "schema": SCHEMA,
        "version": 1,
        "test_only": (
            "Synthetic evidence-v2 vector of the runtime statement. Every key (the *_key_pem fields and the "
            "receipt/L0 keys derived from fixed public labels), certificate, quote, DCAP verdict "
            "and signature is test-only; never a trust root; no product code reads this file."
        ),
        "producer": "sek8s/tests/fixtures/regenerate_runtime_statement_fixture.py",
        "agent_cert_pem": agent_pem,
        "agent_key_pem": _pem_key(agent_key),
        "leaf_cert_pem": leaf_pem,
        "leaf_key_pem": _pem_key(leaf_key),
        "caller_nonce": caller_nonce,
        "verification_time": VERIFICATION_TIME.isoformat(),
        "statement": statement,
        "statement_signature": bundle["statement_signature"],
        "bundle": bundle,
        "quote": quote,
        "dcap_verdict": verdict,
        "receipt": receipt,
        "receipt_public_key_pem": _pem_public(receipt_key),
        "l0_publisher_registry": registry,
        "intent": intent,
        "report_data_slot": slot,
        "expected_placement_identity": project_placement_identity(statement, server_id),
    }
    vector["snapshot_generations"] = _snapshot_generations()
    vector["negatives"] = _negatives(
        bundle, statement, measurements, agent_key, agent_spki, workload, generation
    )
    vector["release_status_variants"] = {
        "active": {"release_status": "active", "superseded_by_release_id": None},
        "superseded": {
            "release_status": "superseded",
            "superseded_by_release_id": "c3-release-0002",
        },
        "retired": {
            "release_status": "retired",
            "superseded_by_release_id": "c3-release-0002",
        },
        "direct": {
            "release_status": None,
            "superseded_by_release_id": None,
            "relay": "direct",
            "receipt_id": None,
        },
    }
    vector["fabric_variant"] = _fabric_variant(
        bundle, agent_cert, agent_key, agent_spki, measurements, caller_nonce
    )
    vector["isolated_variant"] = _isolated_variant(
        bundle, agent_key, agent_spki, measurements, caller_nonce, intent
    )
    _self_check(vector)
    return vector


def _snapshot_generations() -> dict:
    """For each deployment model (a Model B lease, a Model B reservation, Model A), the generation
    fields that identify one placement (``snapshot_generation``) beside the full generation block
    the agent emits for it (``statement_generation``); every snapshot value equals the statement's."""
    lease = _generation(
        workload_process_incarnation="c3-lease-workload-process",
        boot_generation=5,
        **MODEL_B_GENERATIONS,
        process_incarnation="c3-lease-process",
        lease_id="c3-lease",
        lease_generation=2,
        launch_reservation_id="c3-lease",
    )
    reservation = _generation(
        workload_process_incarnation="c3-workload-process",
        boot_generation=3,
        **MODEL_B_GENERATIONS,
        process_incarnation="c3-process",
        launch_reservation_id="c3-reservation",
    )
    model_a = _generation(
        workload_process_incarnation="c3-model-a-workload-process",
        boot_generation=4,
        enrollment_generation=4,
        placement_generation=7,
        process_incarnation="c3-model-a-workload-process",
    )
    keys = {
        "lease": (
            "lease_id",
            "lease_generation",
            "boot_generation",
            "process_incarnation",
            "workload_process_incarnation",
        ),
        "reservation": (
            "launch_reservation_id",
            "boot_generation",
            "process_incarnation",
            "workload_process_incarnation",
        ),
        "model_a": (
            "enrollment_generation",
            "placement_generation",
            "boot_generation",
            "workload_process_incarnation",
        ),
    }
    statements = {"lease": lease, "reservation": reservation, "model_a": model_a}
    return {
        model: {
            "deployment_model": "model-a" if model == "model_a" else "model-b",
            "provider": "gcp" if model == "model_a" else "bare-metal",
            "snapshot_generation": {key: statements[model][key] for key in keys[model]},
            "statement_generation": statements[model],
        }
        for model in ("lease", "reservation", "model_a")
    }


def _negatives(bundle, statement, measurements, agent_key, agent_spki, workload, gen):
    negatives = {}

    def entry(description, value, check, *, verdict=None, detail=None):
        item = {
            "description": description,
            "bundle": value,
            "expected_failed_check": check,
        }
        if verdict is not None:
            item["dcap_verdict"] = verdict
        if detail is not None:
            item["expected_detail_contains"] = detail
        return item

    tampered = copy.deepcopy(bundle)
    tampered["statement"]["workload"]["owner"] = "c3-attacker"
    negatives["tampered_owner"] = entry(
        "statement workload.owner changed after the agent signed it",
        tampered,
        "runtime_evidence",
        detail="EVIDENCE_BINDING",
    )

    # A throwaway identity: its own agent key/certificate and a serving leaf it delegated, the
    # statement re-keyed, re-bound and re-signed under it; the quote still names the real agent.
    foreign_key = _ec_key("throwaway foreign agent key")
    foreign_cert = _agent_certificate(foreign_key, "synthetic-c3-agent")
    foreign_pem = _pem_cert(foreign_cert)
    foreign_spki = cert_identity(foreign_pem)[1]
    foreign_leaf = _pem_cert(
        _leaf(
            foreign_cert,
            foreign_key,
            _ec_key("throwaway serving leaf key"),
            workload,
            gen,
            "c3-server",
        )
    )
    foreign = copy.deepcopy(bundle)
    foreign_statement = foreign["statement"]
    _, foreign_leaf_spki, foreign_leaf_digest = cert_identity(foreign_leaf)
    foreign_statement["keys"].update(
        agent_spki_sha256=foreign_spki,
        serving_spki_sha256=foreign_leaf_spki,
        serving_certificate_sha256=foreign_leaf_digest,
    )
    _bind(foreign_statement)
    foreign.update(
        statement_signature=_sign_statement(foreign_key, foreign_statement),
        agent_certificate=foreign_pem,
        serving_certificate=foreign_leaf,
    )
    negatives["foreign_agent_key"] = entry(
        "a throwaway agent certificate/key whose SPKI differs from report_data bytes 32..63",
        foreign,
        "statement_binding",
    )

    other_spki = foreign_spki
    mismatch = copy.deepcopy(bundle)
    quote, verdict = _quote_pair(
        measurements, statement["binding"]["report_data_nonce"], other_spki
    )
    mismatch["quote"] = quote
    negatives["report_data_spki_mismatch"] = entry(
        "the quote's report_data names another key (sha256 of a foreign SPKI)",
        mismatch,
        "statement_binding",
        verdict=verdict,
    )

    wrong = dict(measurements, rtmr2=_hex96("a different rtmr2"))
    measured = copy.deepcopy(bundle)
    quote, verdict = _quote_pair(
        wrong, statement["binding"]["report_data_nonce"], agent_spki
    )
    measured["quote"] = quote
    negatives["wrong_measurements"] = entry(
        "a genuine-looking quote whose RTMR2 differs from the receipt's expected measurements",
        measured,
        "measurements",
        verdict=verdict,
    )

    debug = copy.deepcopy(bundle)
    quote, verdict = _quote_pair(
        measurements,
        statement["binding"]["report_data_nonce"],
        agent_spki,
        attributes=TD_ATTRIBUTES_DEBUG,
    )
    debug["quote"] = quote
    negatives["debug_attributes"] = entry(
        "TD attributes with the DEBUG bit (bit 0) set",
        debug,
        "not_debug",
        verdict=verdict,
    )

    old = copy.deepcopy(bundle)
    quote, verdict = _quote_pair(
        measurements, statement["binding"]["report_data_nonce"], agent_spki, version=3
    )
    old["quote"] = quote
    negatives["quote_v3"] = entry(
        "a quote with header version 3 (only TDX quote v4 is parsed)",
        old,
        "runtime_evidence",
        verdict=verdict,
        detail="Unsupported quote version 3",
    )

    untagged = copy.deepcopy(bundle)
    untagged_slot = _bind(untagged["statement"], tagged=False)
    untagged["statement_signature"] = _sign_statement(agent_key, untagged["statement"])
    quote, verdict = _quote_pair(measurements, untagged_slot, agent_spki)
    untagged["quote"] = quote
    negatives["untagged_slot"] = entry(
        "the base-era untagged slot sha256(nonce || sha256(statement - binding)), re-signed",
        untagged,
        "runtime_evidence",
        verdict=verdict,
        detail="EVIDENCE_BINDING",
    )

    unsigned = copy.deepcopy(bundle)
    unsigned.pop("statement_signature")
    negatives["missing_signature"] = entry(
        "no statement_signature", unsigned, "runtime_evidence"
    )
    return negatives


def _fabric_variant(bundle, agent_cert, agent_key, agent_spki, measurements, nonce):
    """One GPU statement over the own synthetic GPU items (chutes-attest's canonical
    ``{certificate, evidence, arch}`` shape) and four opaque switch items ``{certificate,
    evidence}``, bound, signed and quoted like the base vector. Every other bundle is GPU-less.
    """
    gpu_items = [
        {
            "certificate": _opaque("GPU attestation certificate", index),
            "evidence": _opaque("GPU evidence", index),
            "arch": "HOPPER",
        }
        for index in range(8)
    ]
    switch_items = [
        {
            "certificate": _opaque("NVSwitch certificate", index),
            "evidence": _opaque("NVSwitch evidence", index),
        }
        for index in range(4)
    ]
    measurement_name = "c3-gpu-tdx-h200-8gpu"
    workload = {
        **bundle["statement"]["workload"],
        "config_id": "c3-gpu-config",
        "instance_id": "c3-gpu-instance",
        "chute_id": "c3-gpu-chute",
    }
    generation = _generation(
        workload_process_incarnation="c3-gpu-workload-process",
        boot_generation=5,
        **MODEL_B_GENERATIONS,
        process_incarnation="c3-gpu-process",
        lease_id="c3-gpu-lease",
        lease_generation=2,
        launch_reservation_id="c3-gpu-lease",
    )
    leaf_key = _ec_key("gpu serving leaf key")
    leaf_pem = _pem_cert(
        _leaf(agent_cert, agent_key, leaf_key, workload, generation, "c3-gpu-server")
    )
    _, leaf_spki, leaf_digest = cert_identity(leaf_pem)
    statement = copy.deepcopy(bundle["statement"])
    statement.pop("binding")
    statement["platform"].update(
        measurement_name=measurement_name,
        profile_id="h200-8gpu",
        image_sha256=_hex("gpu image"),
    )
    statement["workload"] = workload
    statement["generation"] = generation
    statement["keys"].update(
        serving_spki_sha256=leaf_spki,
        serving_certificate_sha256=leaf_digest,
        e2e_pubkey=None,
    )
    statement["gpu"] = {
        "gpu_uuids": sorted(
            "GPU-%08x-0000-4000-8000-%012x" % (index, index) for index in range(1, 9)
        ),
        "assigned_device_certificate_sha256s": sorted(
            hashlib.sha256(base64.b64decode(item["certificate"])).hexdigest()
            for item in gpu_items
        ),
        "nvidia_nonce": nvidia_statement_nonce(statement),
        "nvidia_evidence_sha256": hashlib.sha256(canonical(gpu_items)).hexdigest(),
        "nvswitch_evidence_sha256": hashlib.sha256(canonical(switch_items)).hexdigest(),
    }
    slot = _bind(statement)
    quote, verdict = _quote_pair(measurements, slot, agent_spki)
    fabric = {
        **copy.deepcopy(bundle),
        "instance_id": workload["instance_id"],
        "quote": quote,
        "nvidia_evidence": gpu_items,
        "nvswitch_evidence": switch_items,
        "statement": statement,
        "statement_signature": _sign_statement(agent_key, statement),
        "serving_certificate": leaf_pem,
        "measurement_name": measurement_name,
    }

    def negative(description, value, code):
        return {
            "description": description,
            "bundle": value,
            "expected_failed_check": "runtime_evidence",
            "expected_code": code,
        }

    missing, extra, altered = (copy.deepcopy(fabric) for _ in range(3))
    missing["nvswitch_evidence"].pop()
    extra["nvswitch_evidence"].append(
        {
            "certificate": _opaque("NVSwitch certificate", 99),
            "evidence": _opaque("NVSwitch evidence", 99),
        }
    )
    altered["nvswitch_evidence"][0]["evidence"] = _opaque(
        "altered NVSwitch evidence", 0
    )
    without_gpu = copy.deepcopy(bundle)
    without_gpu["nvswitch_evidence"] = [switch_items[0]]
    return {
        "description": (
            "GPU statement (8 synthetic HOPPER items) with four opaque switch items; the "
            "switch digest sits in the statement's gpu block"
        ),
        "caller_nonce": nonce,
        "bundle": fabric,
        "dcap_verdict": verdict,
        "report_data_slot": slot,
        "negatives": {
            "switch_item_missing": negative(
                "a switch item removed after signing",
                missing,
                "EVIDENCE_NVIDIA_BINDING",
            ),
            "switch_item_extra": negative(
                "a switch item added after signing", extra, "EVIDENCE_NVIDIA_BINDING"
            ),
            "switch_item_altered": negative(
                "a switch item's evidence altered after signing",
                altered,
                "EVIDENCE_NVIDIA_BINDING",
            ),
            "switch_list_without_gpu": negative(
                "a GPU-less bundle carrying one switch item",
                without_gpu,
                "EVIDENCE_UNEXPECTED_GPU",
            ),
        },
    }


ISOLATED_NETUID = 120


def _isolated_variant(bundle, agent_key, agent_spki, measurements, nonce, intent):
    """The base statement with ``workload.isolated_netuid = 120``, re-bound,
    re-signed and quoted (its own synthetic quote pair), the base intent pinning the field, and
    four negatives (the field stripped, re-tagged 120 -> 59, ``null`` and ``true`` after
    signing) that every documented verifier refuses."""
    statement = copy.deepcopy(bundle["statement"])
    statement.pop("binding")
    statement["workload"]["isolated_netuid"] = ISOLATED_NETUID
    slot = _bind(statement)
    quote, verdict = _quote_pair(measurements, slot, agent_spki)
    isolated = {
        **copy.deepcopy(bundle),
        "quote": quote,
        "statement": statement,
        "statement_signature": _sign_statement(agent_key, statement),
    }

    def negative(description, mutate):
        value = copy.deepcopy(isolated)
        mutate(value["statement"]["workload"])
        return {
            "description": description,
            "bundle": value,
            "expected_failed_check": "runtime_evidence",
        }

    return {
        "description": (
            "the base statement isolated for netuid 120 (workload.isolated_netuid), bound, signed "
            "and quoted like the base; the intent pins the field (isolation_intent)"
        ),
        "caller_nonce": nonce,
        "bundle": isolated,
        "dcap_verdict": verdict,
        "report_data_slot": slot,
        "intent": {**copy.deepcopy(intent), "isolated_netuid": ISOLATED_NETUID},
        "negatives": {
            "isolation_stripped": negative(
                "the isolation field removed after signing",
                lambda workload: workload.pop("isolated_netuid"),
            ),
            "isolation_retagged": negative(
                "the isolation field re-tagged 120 -> 59 after signing",
                lambda workload: workload.update(isolated_netuid=59),
            ),
            "isolation_null": negative(
                "the isolation field set to null after signing",
                lambda workload: workload.update(isolated_netuid=None),
            ),
            "isolation_bool": negative(
                "the isolation field set to true after signing",
                lambda workload: workload.update(isolated_netuid=True),
            ),
        },
    }


def _self_check(vector: dict) -> None:
    """Refuse to write a vector whose positive parts do not verify or whose slot is not the
    table's tagged slot (the producer never emits an inconsistent vector)."""
    now = datetime.fromisoformat(vector["verification_time"])
    nonce = vector["caller_nonce"]
    statement = vector["statement"]
    body = {key: value for key, value in statement.items() if key != "binding"}
    tagged = report_data_tags.report_data_nonce(
        "runtime-statement", nonce, hashlib.sha256(canonical(body)).hexdigest()
    )
    assert (
        vector["report_data_slot"]
        == tagged
        == statement["binding"]["report_data_nonce"]
    )
    raw = base64.b64decode(vector["quote"])
    assert (
        raw[48 + 520 : 48 + 584].hex()
        == tagged + statement["keys"]["agent_spki_sha256"]
    )
    validate_runtime_evidence(vector["bundle"], nonce, now=now)
    for overlay in vector["release_status_variants"].values():
        validate_runtime_evidence({**vector["bundle"], **overlay}, nonce, now=now)
    validate_runtime_evidence(vector["fabric_variant"]["bundle"], nonce, now=now)
    isolated = vector["isolated_variant"]
    validate_runtime_evidence(isolated["bundle"], isolated["caller_nonce"], now=now)
    assert (
        isolated["bundle"]["statement"]["workload"]["isolated_netuid"]
        == ISOLATED_NETUID
    )
    for name, item in isolated["negatives"].items():
        try:
            validate_runtime_evidence(item["bundle"], isolated["caller_nonce"], now=now)
        except Exception:  # noqa: BLE001 - every negative must be refused, by any check
            continue
        raise AssertionError(f"isolated_variant negative {name} verified")
    for name in (
        "foreign_agent_key",
        "report_data_spki_mismatch",
        "wrong_measurements",
    ):
        validate_runtime_evidence(vector["negatives"][name]["bundle"], nonce, now=now)


def render(vector: dict) -> bytes:
    return (
        json.dumps(vector, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    ).encode("ascii")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--check", action="store_true", help="verify the fixture; write nothing"
    )
    args = parser.parse_args(argv)
    payload = render(build_vector())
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
