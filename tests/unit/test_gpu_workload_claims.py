"""Strict in-guest parsing for the per-workload GPU launch claims contract."""

from __future__ import annotations

import base64
import hashlib
import json
from copy import deepcopy
from pathlib import Path

import pytest
from chutes_agent.gpu_claims import parse_exact_gpu_claims
from chutes_agent.gpu_workload_claims import (
    GPU_WORKLOAD_CLAIM_FIXTURE_SHA256,
    GPU_WORKLOAD_CLAIM_MODEL_FIELDS,
    canonical_workload_gpu_claim_bytes,
    expected_guest_device_view,
    parse_exact_per_workload_launch_claims,
    parse_exact_signed_workload_gpu_claims,
    parse_exact_workload_gpu_claims,
    parse_exact_workload_lease_identity,
    verify_signed_workload_gpu_claims,
    workload_gpu_subset_digest,
)

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def _claims_fixture() -> dict:
    return json.loads(
        (FIXTURES / "gpu_workload_launch_claims_v1.json").read_text(encoding="ascii")
    )


def _v1_claims_fixture() -> dict:
    return json.loads(
        (FIXTURES / "gpu_launch_claims_v1.json").read_text(encoding="ascii")
    )


def test_workload_claims_fixture_parses_exactly_with_pinned_digest():
    document = _claims_fixture()
    claims = parse_exact_workload_gpu_claims(document["claims"])

    dump = claims.model_dump(mode="json", exclude_none=True, by_alias=True)
    assert dump == document["claims"]
    # The frozen fixture carries neither the optional ``ancillary_bdfs`` (sibling PCI functions
    # the host launcher holds for the lease) nor the optional fabric fields, each byte-invisible
    # when absent (canonical serialization excludes None).
    assert GPU_WORKLOAD_CLAIM_MODEL_FIELDS - {
        "ancillary_bdfs",
        "expected_guest_nvswitch_slots",
        "expected_multi_gpu_mode",
        "prod_compat",
    } == set(document["claims"])
    assert (
        hashlib.sha256(canonical_workload_gpu_claim_bytes(claims)).hexdigest()
        == GPU_WORKLOAD_CLAIM_FIXTURE_SHA256
    )
    assert claims.subset_digest == workload_gpu_subset_digest(
        claims.gpu_uuids, claims.gpu_bdfs
    )
    assert claims.capability == "gpu_per_workload_td_v1"
    assert claims.management_mode == "platform"
    # config_id and instance_id are never bound at reservation time.
    assert not {"config_id", "instance_id"} & set(document["claims"])


@pytest.mark.parametrize(
    ("mutation", "match"),
    [
        (lambda doc: doc.update(capability="gpu_sev_snp_v1"), "Input should be"),
        (lambda doc: doc.update(management_mode="miner"), "Input should be"),
        (lambda doc: doc.update(compute_type="cpu"), "Input should be"),
        (
            lambda doc: doc.update(subset_digest="0" * 64),
            "subset digest does not match",
        ),
        (
            lambda doc: doc.update(gpu_bdfs=list(reversed(doc["gpu_bdfs"]))),
            "subset digest does not match",
        ),
        (
            lambda doc: doc.update(
                gpu_attestation_certificate_sha256s=["0" * 64, "1" * 64]
            ),
            "Extra inputs",
        ),
        (
            lambda doc: doc.update(
                expected_guest_pci_slots=doc["expected_guest_pci_slots"][:1]
            ),
            "aligned equal-length",
        ),
        (
            lambda doc: doc.update(gpu_uuids=list(reversed(doc["gpu_uuids"]))),
            "sorted unique canonical UUIDs",
        ),
        (
            lambda doc: doc.update(
                isolation_unit_ids=list(reversed(doc["isolation_unit_ids"]))
            ),
            "sorted unique sha256",
        ),
        (
            lambda doc: doc.update(expires_at=doc["issued_at"]),
            "expiry must follow issuance",
        ),
        (lambda doc: doc.update(version=2), "version must be integer 1"),
        (lambda doc: doc.update(version="1"), "version must be integer 1"),
        (lambda doc: doc.update(version=True), "version must be integer 1"),
        (lambda doc: doc.update(config_id="config-1"), "Extra inputs"),
        (lambda doc: doc.update(instance_id="instance-1"), "Extra inputs"),
        (lambda doc: doc.update(allocation_group_id="group-1"), "Extra inputs"),
        (lambda doc: doc.pop("workload_identity"), "Field required"),
        (lambda doc: doc.pop("release_target_sha256"), "Field required"),
    ],
)
def test_workload_claims_negatives_fail_closed(mutation, match):
    document = deepcopy(_claims_fixture()["claims"])
    mutation(document)
    with pytest.raises(ValueError, match=match):
        parse_exact_workload_gpu_claims(document)


@pytest.mark.parametrize(
    ("mutation", "match"),
    [
        (
            lambda doc: doc.update(topology_fingerprint="xyz"),
            "digest must be lowercase sha256",
        ),
        (lambda doc: doc.update(host_boot_id="nope"), "canonical UUID"),
        (
            lambda doc: doc.update(gpu_bdfs=[doc["gpu_bdfs"][0]] * 2),
            "unique canonical BDFs",
        ),
        (
            lambda doc: doc.update(gpu_identifiers=["RTX-PRO", "rtxpro6000"]),
            "canonical form",
        ),
        (
            lambda doc: doc.update(
                gpu_attestation_certificate_sha256s=["0" * 64, "0" * 64]
            ),
            "Extra inputs",
        ),
        (
            lambda doc: doc.update(host_id="bad id!"),
            "identifier has an invalid format",
        ),
        (
            lambda doc: doc.update(process_incarnation="!"),
            "process_incarnation has an invalid format",
        ),
        (
            lambda doc: doc.update(launch_nonce="not-base64!"),
            "canonical base64",
        ),
        (
            lambda doc: doc.update(
                launch_nonce=base64.b64encode(b"short").decode("ascii")
            ),
            "exactly 32 bytes",
        ),
        (
            lambda doc: doc["workload_identity"].update(version=2),
            "version must be integer 1",
        ),
        (
            lambda doc: doc["workload_identity"].update(
                container_manifest_digest="sha256:zz"
            ),
            "manifest is not canonical",
        ),
        (
            lambda doc: doc["workload_identity"].update(
                image_ref="registry.chutes.ai/other/image:1.4.2"
            ),
            "image reference is not canonical",
        ),
        (
            lambda doc: doc["workload_identity"].update(
                container_repository="Not/Canonical"
            ),
            "repository is not canonical",
        ),
        (
            lambda doc: doc["workload_identity"].update(workload_owner="bad owner!"),
            "invalid identifier",
        ),
    ],
)
def test_workload_claims_field_validators_fail_closed(mutation, match):
    document = deepcopy(_claims_fixture()["claims"])
    mutation(document)
    with pytest.raises(ValueError, match=match):
        parse_exact_workload_gpu_claims(document)


def test_subset_digest_requires_aligned_non_empty_tuples():
    with pytest.raises(ValueError, match="aligned and non-empty"):
        workload_gpu_subset_digest([], [])
    with pytest.raises(ValueError, match="aligned and non-empty"):
        workload_gpu_subset_digest(["GPU-00000001-aaaa-bbbb-cccc-dddddddd0001"], [])


def test_signed_envelope_field_validators_fail_closed():
    document = _claims_fixture()["signed_envelope"]

    bad_identity = deepcopy(document)
    bad_identity["claims_sha256"] = "xyz"
    with pytest.raises(ValueError, match="must be lowercase sha256"):
        parse_exact_signed_workload_gpu_claims(bad_identity)

    short_signature = deepcopy(document)
    short_signature["signature"] = base64.b64encode(b"short").decode("ascii")
    with pytest.raises(ValueError, match="canonical DER ECDSA"):
        parse_exact_signed_workload_gpu_claims(short_signature)

    bad_version = deepcopy(document)
    bad_version["version"] = 2
    with pytest.raises(ValueError, match="version must be integer 1"):
        parse_exact_signed_workload_gpu_claims(bad_version)

    with pytest.raises(ValueError, match="must be an object"):
        parse_exact_signed_workload_gpu_claims("not-an-object")


def test_v1_and_workload_claims_never_cross_parse():
    v1 = _v1_claims_fixture()
    workload = _claims_fixture()["claims"]
    with pytest.raises(ValueError):
        parse_exact_workload_gpu_claims(v1)
    with pytest.raises(ValueError):
        parse_exact_gpu_claims(workload)


def test_schema_dispatch_never_lets_v1_claims_authorize_per_workload():
    workload = _claims_fixture()["claims"]
    parsed = parse_exact_per_workload_launch_claims(workload)
    assert parsed == parse_exact_workload_gpu_claims(workload)

    with pytest.raises(
        ValueError, match="cannot authorize a gpu_per_workload_td_v1 launch"
    ):
        parse_exact_per_workload_launch_claims(_v1_claims_fixture())
    with pytest.raises(
        ValueError, match="cannot authorize a gpu_per_workload_td_v1 launch"
    ):
        parse_exact_per_workload_launch_claims(
            {"schema": "chutes.td-launch-reservation"}
        )
    with pytest.raises(ValueError, match="must be an object"):
        parse_exact_per_workload_launch_claims("not-an-object")


def test_signed_envelope_fixture_parses_and_verifies_against_launch_key():
    document = _claims_fixture()
    envelope = parse_exact_signed_workload_gpu_claims(document["signed_envelope"])
    assert (
        envelope.model_dump(mode="json", exclude_none=True, by_alias=True)
        == document["signed_envelope"]
    )
    assert envelope.claims_sha256 == GPU_WORKLOAD_CLAIM_FIXTURE_SHA256

    spki = base64.b64decode(document["launch_public_key_spki_b64"])
    claims = verify_signed_workload_gpu_claims(
        document["signed_envelope"],
        launch_public_key_spki_der=spki,
        expected_launch_public_key_id=document["signed_envelope"][
            "launch_public_key_id"
        ],
        expected_launch_public_key_epoch=document["signed_envelope"][
            "launch_public_key_epoch"
        ],
    )
    assert claims == envelope.claims


def test_signed_envelope_negatives_fail_closed():
    document = _claims_fixture()["signed_envelope"]

    tampered = deepcopy(document)
    tampered["claims"]["scratch_gb"] = 701
    with pytest.raises(ValueError, match="digest differs from canonical claims"):
        parse_exact_signed_workload_gpu_claims(tampered)

    bad_digest = deepcopy(document)
    bad_digest["claims_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="digest differs from canonical claims"):
        parse_exact_signed_workload_gpu_claims(bad_digest)

    bad_signature = deepcopy(document)
    bad_signature["signature"] = "not-base64!"
    with pytest.raises(ValueError, match="canonical base64"):
        parse_exact_signed_workload_gpu_claims(bad_signature)

    bad_epoch = deepcopy(document)
    bad_epoch["launch_public_key_epoch"] = 0
    with pytest.raises(ValueError, match="greater than or equal to 1"):
        parse_exact_signed_workload_gpu_claims(bad_epoch)

    v1_schema = deepcopy(document)
    v1_schema["schema"] = "chutes.gpu-signed-launch-claims"
    with pytest.raises(ValueError, match="Input should be"):
        parse_exact_signed_workload_gpu_claims(v1_schema)


def test_signed_envelope_verification_negatives_fail_closed():
    document = _claims_fixture()
    envelope = document["signed_envelope"]
    spki = base64.b64decode(document["launch_public_key_spki_b64"])
    key_id = envelope["launch_public_key_id"]

    forged = deepcopy(envelope)
    forged["signature"] = base64.b64encode(bytes(70)).decode("ascii")
    with pytest.raises(ValueError, match="signature is invalid"):
        verify_signed_workload_gpu_claims(
            forged,
            launch_public_key_spki_der=spki,
            expected_launch_public_key_id=key_id,
            expected_launch_public_key_epoch=1,
        )

    with pytest.raises(ValueError, match="measured launch key identity"):
        verify_signed_workload_gpu_claims(
            envelope,
            launch_public_key_spki_der=spki,
            expected_launch_public_key_id="0" * 64,
            expected_launch_public_key_epoch=1,
        )

    with pytest.raises(ValueError, match="measured launch key epoch"):
        verify_signed_workload_gpu_claims(
            envelope,
            launch_public_key_spki_der=spki,
            expected_launch_public_key_id=key_id,
            expected_launch_public_key_epoch=2,
        )

    with pytest.raises(ValueError, match="launch public key is invalid"):
        verify_signed_workload_gpu_claims(
            envelope,
            launch_public_key_spki_der=b"not-a-key",
            expected_launch_public_key_id=key_id,
            expected_launch_public_key_epoch=1,
        )

    wrong_key_envelope = deepcopy(envelope)
    wrong_key_envelope["launch_public_key_id"] = "0" * 64
    with pytest.raises(ValueError, match="measured launch key identity"):
        verify_signed_workload_gpu_claims(
            wrong_key_envelope,
            launch_public_key_spki_der=spki,
            expected_launch_public_key_id="0" * 64,
            expected_launch_public_key_epoch=1,
        )


def test_lease_identity_fixture_parses_exactly():
    document = json.loads(
        (FIXTURES / "gpu_workload_lease_identity_v1.json").read_text(encoding="ascii")
    )
    identity = parse_exact_workload_lease_identity(document)
    assert (
        identity.model_dump(mode="json", exclude_none=True, by_alias=True) == document
    )
    # config_id and instance_id stay null until the workload-launch token binds
    # them; they are simply absent from the reserved-time document.
    assert identity.config_id is None and identity.instance_id is None
    assert identity.job_id == "job-workload-1"
    claims = parse_exact_workload_gpu_claims(_claims_fixture()["claims"])
    assert identity.lease_id == claims.lease_id
    assert identity.isolation_unit_ids == claims.isolation_unit_ids
    assert identity.gpu_uuids == claims.gpu_uuids
    assert identity.host_boot_id == claims.host_boot_id
    assert identity.host_boot_generation == claims.host_boot_generation


@pytest.mark.parametrize(
    ("mutation", "match"),
    [
        (lambda doc: doc.update(version=2), "version must be integer 1"),
        (lambda doc: doc.update(allocation_group_id="group-1"), "Extra inputs"),
        (
            lambda doc: doc.update(config_id=None),
            "field set is not canonical",
        ),
        (
            lambda doc: doc.update(gpu_uuids=list(reversed(doc["gpu_uuids"]))),
            "sorted unique canonical UUIDs",
        ),
        (
            lambda doc: doc.update(
                isolation_unit_ids=list(reversed(doc["isolation_unit_ids"]))
            ),
            "sorted unique sha256",
        ),
        (lambda doc: doc.update(host_boot_id="nope"), "canonical UUID"),
        (
            lambda doc: doc.update(process_incarnation="!"),
            "process_incarnation has an invalid format",
        ),
        (
            lambda doc: doc.update(attestation_id="bad id!"),
            "identifier has an invalid format",
        ),
    ],
)
def test_lease_identity_negatives_fail_closed(mutation, match):
    document = json.loads(
        (FIXTURES / "gpu_workload_lease_identity_v1.json").read_text(encoding="ascii")
    )
    mutation(document)
    with pytest.raises(ValueError, match=match):
        parse_exact_workload_lease_identity(document)


def test_expected_guest_device_view_rekeys_aligned_tuples_by_host_bdf_rank():
    """The guest view pairs each sequential slot with its rank-matched UUID."""

    claims = _claims_fixture()["claims"]
    view = expected_guest_device_view(claims)
    # Fixture BDFs are already ascending, so ranks match the claim indices.
    assert view == [
        {
            "guest_pci_slot": claims["expected_guest_pci_slots"][index],
            "gpu_uuid": claims["gpu_uuids"][index],
        }
        for index in range(2)
    ]

    # uuid[0] on the larger host BDF: the plan swaps the guest pairing.
    swapped = {**claims, "gpu_bdfs": list(reversed(claims["gpu_bdfs"]))}
    swapped_view = expected_guest_device_view(swapped)
    assert [item["gpu_uuid"] for item in swapped_view] == [
        claims["gpu_uuids"][1],
        claims["gpu_uuids"][0],
    ]
    assert [item["guest_pci_slot"] for item in swapped_view] == list(
        claims["expected_guest_pci_slots"]
    )


def test_expected_guest_device_view_negatives_fail_closed():
    claims = _claims_fixture()["claims"]

    with pytest.raises(ValueError, match="aligned equal-length"):
        expected_guest_device_view(
            {**claims, "expected_guest_pci_slots": ["0000:01:00.0"]}
        )

    with pytest.raises(ValueError, match="must be unique"):
        expected_guest_device_view({**claims, "gpu_bdfs": [claims["gpu_bdfs"][0]] * 2})

    # The slot map must be the strictly ascending attach order the host launcher
    # enforces before QEMU; anything else cannot form a deterministic plan.
    with pytest.raises(ValueError, match="ascending attach order"):
        expected_guest_device_view(
            {
                **claims,
                "expected_guest_pci_slots": list(
                    reversed(claims["expected_guest_pci_slots"])
                ),
            }
        )

    with pytest.raises(ValueError, match="aligned equal-length"):
        expected_guest_device_view({**claims, "gpu_uuids": []})
