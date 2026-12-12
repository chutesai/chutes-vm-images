#!/usr/bin/env python3
"""Regenerate the gpu_per_workload_td_v1 wire-fixture set for the platform contract.

The set is one consistent lease: ``gpu_platform_profile_contract_v1.json`` (rendered by
``guest-tools/scripts/render-gpu-platform-contract.py``) pins the admitted shapes, and every other
fixture embeds that contract's digest, the 2-GPU shape ``rtxpro6000-8gpu-2gpu-n00`` and the values
derived from them. The claims are signed with the synthetic, test-only fixture launch key
``gpu_workload_fixture_launch_key.pem``.

Run from the repository root:

    PYTHONPATH=src/chutes-guest-services:src/chutes-guest-common \\
        python tests/fixtures/regenerate_gpu_workload_fixtures.py [--fixtures-dir <dir>]

It rewrites the set in ``--fixtures-dir`` (default: this directory) in place from that directory's
previous set and prints every fixture's sha256. ``--bootstrap-manifest`` (with ``--storage-closure``,
``--generation`` and ``--resign-only``) serves only a GPU L0 bootstrap manifest bundle kept outside
this repository.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec

FIXTURES = Path(__file__).resolve().parent
REPO_ROOT = FIXTURES.parents[1]
# This directory holds pytest fixture modules (http.py, env.py, ...) that shadow
# stdlib packages when it leads sys.path, as it does when this file is executed.
sys.path[:] = [
    entry for entry in sys.path if entry and Path(entry).resolve() != FIXTURES
]
for _path in (REPO_ROOT / "host-tools" / "scripts", REPO_ROOT / "src" / "chutes-agent"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from chutes.guest.gpu_tdx_profiles import (  # noqa: E402
    load_gpu_platform_profile_contract,
)
from chutes_agent.gpu_registration_v2 import build_quote_commitment  # noqa: E402

KEY_NAME = "gpu_workload_fixture_launch_key.pem"
CONTRACT_NAME = "gpu_platform_profile_contract_v1.json"
PROFILE_ID = "rtxpro6000-8gpu"
LAYOUT = (0, 0)  # host BDFs 0000:17:00.0 and 0000:2a:00.0 both sit on node 0
MODEL_ORDER = (
    "gpu_workload_launch_claims_v1.json",
    "gpu_workload_lease_v1.json",
    "gpu_workload_lease_identity_v1.json",
)
BUNDLES = (
    "gpu_inventory_report_v2.json",
    "gpu_isolation_unit_catalog_v1.json",
    "gpu_workload_launch_command_v1.json",
    "gpu_workload_registration_v3_flow.json",
    "gpu_workload_lifecycle_v1.json",
    "gpu_ancillary_topology_v1.json",
)
ALL = (*MODEL_ORDER, *BUNDLES, CONTRACT_NAME)
# The L0 bootstrap manifest bundle (``gpu_l0_bootstrap_manifest_v3.json``, kept in the
# Chutes validator's and miner's sources, not here) also embeds a contract digest; it is
# publisher-signed (Ed25519), so only ``--bootstrap-manifest`` rebases and re-signs it.
OPTIONAL_BUNDLES: tuple[str, ...] = ()


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=True, allow_nan=False, separators=(",", ":"), sort_keys=True
    ).encode("ascii")


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def refresh_lifecycle_digests(bundle: dict) -> dict:
    """Rebind the authored physical-domain field and its dependent digest chain."""
    catalog = load("gpu_isolation_unit_catalog_v1.json")["catalog_pcie"]
    fields = {"iommu_groups": "iommu", "reset_domains": "reset", "upstream_bridges": "upstream_bridge", "fabric_ids": "fabric"}
    physical_by_outcome = {}
    for key, value in bundle.items():
        if key.startswith("physical_result_"):
            units = [unit for unit in catalog["units"] if set(unit["gpu_bdfs"]).issubset(value["gpu_bdfs"])]
            value["collision_domains"] = sorted({f"{kind}:{item}" for unit in units for field, kind in fields.items() for item in unit[field]})
            physical_by_outcome[value["outcome"]] = canonical_sha256(value)
    receipts = {}
    for key, value in bundle.items():
        if key.startswith("reset_receipt_"):
            value["result_sha256"] = physical_by_outcome[value["outcome"]]
            receipts[value["receipt_id"]] = canonical_sha256(value)
    bundle["release_ack"]["result_sha256"] = physical_by_outcome["released"]
    ack_hash = canonical_sha256(bundle["release_ack"])
    for frontier in bundle["accepted_frontiers"] + bundle["quarantined_frontiers"]:
        if "physical_result_sha256" in frontier:
            frontier["physical_result_sha256"] = physical_by_outcome[frontier["result_outcome"]]
        if "receipt_sha256" in frontier:
            frontier["receipt_sha256"] = receipts[frontier["receipt_id"]]
        if "local_release_ack_sha256" in frontier:
            frontier["local_release_ack_sha256"] = ack_hash
    for event in bundle["recovery_events"]:
        if event["state"] == "completed":
            event["reset_result_sha256"] = physical_by_outcome["released"]
            event["receipt_sha256"] = receipts[event["receipt_id"]]
            event["local_release_ack_sha256"] = ack_hash
    return bundle


FIXTURES_DIR = FIXTURES


def load(name: str) -> Any:
    return json.loads((FIXTURES_DIR / name).read_text(encoding="ascii"))


def dump(name: str, document: Any, *, sort_keys: bool) -> None:
    (FIXTURES_DIR / name).write_bytes(
        (json.dumps(document, indent=2, sort_keys=sort_keys) + "\n").encode("ascii")
    )


def compliant_cc_state_document(name: str) -> dict[str, Any]:
    """A compliant reading's wire document from ``gpu_guest_cc_state_v1.json``."""

    document = load("gpu_guest_cc_state_v1.json")
    vectors = {vector["name"]: vector for vector in document["vectors"]}
    vector = vectors[name]
    if vector["outcome"] != "accepted" or vector["document"] is None:
        raise ValueError(f"{name} is not a compliant CC-state reading")
    return vector["document"]


def release_target_sha256(claims: dict[str, Any]) -> str:
    """The ``chutes.gpu-workload-release-target`` digest from the claims' own fields."""

    return canonical_sha256(
        {
            "schema": "chutes.gpu-workload-release-target",
            "version": 1,
            "release_id": claims["release_id"],
            "compute_type": "gpu",
            "tee_type": "tdx",
            "management_mode": "platform",
            "capability": "gpu_per_workload_td_v1",
            "profile_id": claims["profile_id"],
            "shape_id": claims["shape_id"],
            "profile_contract_sha256": claims["profile_contract_sha256"],
            "measurement_name": claims["measurement_name"],
            "qemu_binary_sha256": claims["qemu_binary_sha256"],
            "qemu_package_version": claims["qemu_package_version"],
            "machine_type": claims["machine_type"],
            "tdvf_sha256": claims["tdvf_sha256"],
            "image_sha256": claims["image_sha256"],
            "image_version": claims["image_version"],
            "kernel_sha256": claims["kernel_sha256"],
            "initrd_sha256": claims["initrd_sha256"],
            "mode_cmdline_sha256": claims["mode_cmdline_sha256"],
            "kernel_measurement_mode": claims["kernel_measurement_mode"],
        }
    )


def load_or_create_key() -> ec.EllipticCurvePrivateKey:
    key_path = FIXTURES_DIR / KEY_NAME
    if key_path.exists():
        key = serialization.load_pem_private_key(key_path.read_bytes(), password=None)
        if not isinstance(key, ec.EllipticCurvePrivateKey):
            raise ValueError("fixture launch key must be a P-256 EC key")
        return key
    key = ec.generate_private_key(ec.SECP256R1())
    key_path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    return key


def sign(
    key: ec.EllipticCurvePrivateKey, claims: dict[str, Any], envelope: dict[str, Any]
) -> dict[str, Any]:
    spki = key.public_key().public_bytes(
        serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo
    )
    # RFC 6979 deterministic ECDSA: regenerating the set reproduces the bytes.
    signature = key.sign(
        canonical_bytes(claims), ec.ECDSA(hashes.SHA256(), deterministic_signing=True)
    )
    envelope["claims"] = claims
    envelope["claims_sha256"] = canonical_sha256(claims)
    envelope["signature"] = base64.b64encode(signature).decode("ascii")
    envelope["launch_public_key_id"] = hashlib.sha256(spki).hexdigest()
    return envelope


def remap(value: Any, mapping: dict[Any, Any]) -> Any:
    """Replace every scalar/list value that equals an old identity, recursively."""

    if isinstance(value, dict):
        return {key: remap(item, mapping) for key, item in value.items()}
    if isinstance(value, list):
        for old, new in mapping.items():
            if isinstance(old, tuple) and value == list(old):
                return list(new)
        return [remap(item, mapping) for item in value]
    if isinstance(value, str) and value in mapping:
        return mapping[value]
    return value


def nvlink_catalog_units(
    report: dict[str, Any], units: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Re-derive the ``catalog_nvlink`` units from ``report_nvlink``.

    The host's rule: a unit of a component with NVSwitches lists the switches' IOMMU groups, reset
    domains and upstream bridges beside its GPUs' (as
    ``chutes.guest.gpu.allocation.subset_assignment_from_snapshot`` collects them), and ``unit_id``
    is the digest of the canonical identity document the Chutes validator also derives. Each unit
    keeps its GPU membership; every domain list is recomputed from the report.
    """

    devices = {device["gpu_uuid"]: device for device in report["devices"]}
    switches = {switch["bdf"]: switch for switch in report["nvswitches"]}
    components = {
        component["fabric_id"]: component for component in report["fabric_components"]
    }
    derived = []
    for unit in units:
        members = [devices[uuid] for uuid in unit["gpu_uuids"]]
        fabric_ids = sorted(
            {
                component["fabric_id"]
                for component in components.values()
                if set(component["gpu_uuids"]) & set(unit["gpu_uuids"])
            }
        )
        switch_bdfs = {
            bdf
            for device in members
            for key in ("iommu_members", "reset_members", "upstream_members")
            for bdf in device[key]
            if bdf in switches
        } | {
            bdf
            for fabric_id in fabric_ids
            for bdf in components[fabric_id]["nvswitch_bdfs"]
        }
        unit_switches = [switches[bdf] for bdf in sorted(switch_bdfs)]
        identity = {
            "gpu_uuids": sorted(device["gpu_uuid"] for device in members),
            "gpu_bdfs": sorted(device["physical_bdf"] for device in members),
            "iommu_groups": sorted(
                {device["iommu_group"] for device in members}
                | {switch["iommu_group"] for switch in unit_switches}
            ),
            "reset_domains": sorted(
                {device["reset_domain"] for device in members}
                | {switch["reset_domain"] for switch in unit_switches}
            ),
            "upstream_bridges": sorted(
                {device["upstream_bridge"] for device in members}
                | {switch["upstream_bridge"] for switch in unit_switches}
            ),
            "fabric_ids": fabric_ids,
        }
        derived.append(
            {
                **identity,
                "numa_nodes": sorted({device["numa_node"] for device in members}),
                "unit_id": canonical_sha256(identity),
            }
        )
    return sorted(derived, key=lambda item: item["unit_id"])


def catalog_shapes(profile) -> list[dict[str, Any]]:
    return [
        {
            "shape_id": shape.shape_id,
            "profile_id": profile.profile_id,
            "gpu_count": shape.gpu_count,
            "vcpus": shape.vcpus,
            "memory_mib": shape.memory_mib,
            "scratch_gb": shape.scratch_gb,
            "guest_pci_slot_map": list(shape.guest_pci_slot_map),
            "mmio64_mib": shape.mmio64_mib,
            "measurement_name_platform": shape.measurement_name,
        }
        for shape in profile.shapes
    ]


def resign_bootstrap_manifest(
    path: Path,
    mapping: dict[Any, Any],
    *,
    storage_closure: dict[str, Any] | None = None,
    generation: int | None = None,
) -> None:
    """Rebase a publisher-signed L0 bootstrap manifest bundle onto the regenerated contract.

    The bundle verifies against its own ``publisher_public_key_b64``; the
    synthetic Ed25519 publisher key is created beside the bundle on first use
    (deterministic signatures, so regeneration reproduces the bytes).  The
    optional ``storage_closure``/``generation`` overrides are applied after the
    identity remap and before signing (they derive a closure-bearing bundle,
    such as ``gpu_l0_bootstrap_manifest_v3_storage.json``, from a copy of the
    closure-free one placed beside the same publisher key).
    """

    from cryptography.hazmat.primitives.asymmetric import ed25519

    key_path = path.with_name("gpu_l0_bootstrap_fixture_publisher_key.pem")
    if key_path.exists():
        key = serialization.load_pem_private_key(key_path.read_bytes(), password=None)
    else:
        key = ed25519.Ed25519PrivateKey.generate()
        key_path.write_bytes(
            key.private_bytes(
                serialization.Encoding.PEM,
                serialization.PrivateFormat.PKCS8,
                serialization.NoEncryption(),
            )
        )
    bundle = remap(json.loads(path.read_text(encoding="ascii")), mapping)
    manifest = bundle["signed_manifest_v3"]["manifest"]
    if storage_closure is not None:
        manifest["storage_closure"] = storage_closure
    if generation is not None:
        manifest["generation"] = generation
    bundle["signed_manifest_v3"]["signature"] = base64.b64encode(
        key.sign(canonical_bytes(manifest))
    ).decode("ascii")
    bundle["publisher_public_key_b64"] = base64.b64encode(
        key.public_key().public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw
        )
    ).decode("ascii")
    path.write_bytes(
        (json.dumps(bundle, indent=2, sort_keys=True) + "\n").encode("ascii")
    )
    print(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name} (re-signed)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures-dir", type=Path, default=FIXTURES)
    parser.add_argument(
        "--bootstrap-manifest",
        type=Path,
        default=None,
        help=(
            "also rebase and re-sign a gpu_l0_bootstrap_manifest_v3.json bundle kept outside "
            "this repository, in the Chutes validator's or miner's sources (Ed25519, synthetic "
            "publisher key created beside it as gpu_l0_bootstrap_fixture_publisher_key.pem)"
        ),
    )
    parser.add_argument(
        "--storage-closure",
        type=Path,
        default=None,
        help=(
            "JSON file whose parsed document becomes manifest.storage_closure of the "
            "--bootstrap-manifest bundle before it is re-signed"
        ),
    )
    parser.add_argument(
        "--generation",
        type=int,
        default=None,
        help="override manifest.generation of the --bootstrap-manifest bundle before signing",
    )
    parser.add_argument(
        "--resign-only",
        action="store_true",
        help=(
            "only re-sign --bootstrap-manifest (no identity remap); never rewrite the "
            "--fixtures-dir fixture set"
        ),
    )
    args = parser.parse_args()
    global FIXTURES_DIR
    FIXTURES_DIR = args.fixtures_dir.resolve()

    storage_closure = (
        json.loads(args.storage_closure.read_text(encoding="ascii"))
        if args.storage_closure is not None
        else None
    )
    if args.resign_only:
        if args.bootstrap_manifest is None:
            parser.error("--resign-only requires --bootstrap-manifest")
        resign_bootstrap_manifest(
            args.bootstrap_manifest,
            {},
            storage_closure=storage_closure,
            generation=args.generation,
        )
        return 0
    if (storage_closure is not None or args.generation is not None) and (
        args.bootstrap_manifest is None
    ):
        parser.error("--storage-closure/--generation require --bootstrap-manifest")

    contract = load_gpu_platform_profile_contract(FIXTURES_DIR / CONTRACT_NAME)
    profile = contract.by_id(PROFILE_ID)
    shape = profile.shape_for_layout(LAYOUT)
    key = load_or_create_key()

    claims_doc = load("gpu_workload_launch_claims_v1.json")
    old_claims = claims_doc["claims"]
    old_envelope = claims_doc["signed_envelope"]
    # Self-checks against the previous set before rewriting anything. The
    # previous release target is not checked: the regenerated set derives it
    # from the claims (release_target_sha256).
    assert canonical_sha256(old_claims) == old_envelope["claims_sha256"], "claims canon"
    ancillary = load("gpu_ancillary_topology_v1.json")
    assert (
        canonical_sha256(ancillary["claims_with_ancillary"])
        == ancillary["claims_with_ancillary_sha256"]
    ), "ancillary canon"

    old = {
        "contract": old_claims["profile_contract_sha256"],
        "shape": old_claims["shape_id"],
        "slots": tuple(old_claims["expected_guest_pci_slots"]),
        "measurement": old_claims["measurement_name"],
        "claims_sha256": old_envelope["claims_sha256"],
        "target": old_claims["release_target_sha256"],
        "key_id": old_envelope["launch_public_key_id"],
    }

    def rebase(claims: dict[str, Any]) -> dict[str, Any]:
        claims = dict(claims)
        claims["shape_id"] = shape.shape_id
        claims["expected_guest_pci_slots"] = list(shape.guest_pci_slot_map)
        claims["measurement_name"] = shape.measurement_name
        claims["profile_contract_sha256"] = contract.digest_sha256
        claims["release_target_sha256"] = release_target_sha256(claims)
        return claims

    new_claims = rebase(old_claims)
    envelope = sign(key, new_claims, dict(old_envelope))
    commitment = dict(claims_doc["quote_commitment_v2"])
    commitment.update(
        build_quote_commitment(
            2,
            reservation_sha256=envelope["claims_sha256"],
            release_target_sha256=new_claims["release_target_sha256"],
            launch_nonce=new_claims["launch_nonce"],
            attested_spki_sha256=commitment["attested_spki_sha256"],
            claims=new_claims,
        )
    )
    claims_doc["claims"] = new_claims
    claims_doc["signed_envelope"] = envelope
    claims_doc["quote_commitment_v2"] = commitment
    claims_doc["launch_public_key_spki_b64"] = base64.b64encode(
        key.public_key().public_bytes(
            serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo
        )
    ).decode("ascii")
    dump("gpu_workload_launch_claims_v1.json", claims_doc, sort_keys=False)

    mapping: dict[Any, Any] = {
        old["contract"]: contract.digest_sha256,
        old["shape"]: shape.shape_id,
        old["slots"]: tuple(shape.guest_pci_slot_map),
        old["measurement"]: shape.measurement_name,
        old["claims_sha256"]: envelope["claims_sha256"],
        old["target"]: new_claims["release_target_sha256"],
        old["key_id"]: envelope["launch_public_key_id"],
    }

    for name in ("gpu_workload_lease_v1.json", "gpu_workload_lease_identity_v1.json"):
        dump(name, remap(load(name), mapping), sort_keys=False)
    for name in ("gpu_inventory_report_v2.json", "gpu_workload_lifecycle_v1.json"):
        document = remap(load(name), mapping)
        if name == "gpu_workload_lifecycle_v1.json":
            document = refresh_lifecycle_digests(document)
        dump(name, document, sort_keys=True)

    command = remap(load("gpu_workload_launch_command_v1.json"), mapping)
    command["command"]["claims_envelope"] = envelope
    dump("gpu_workload_launch_command_v1.json", command, sort_keys=True)

    flow = remap(load("gpu_workload_registration_v3_flow.json"), mapping)
    flow["request"]["quote_commitment"] = commitment
    # The TD-signed request carries the required guest CC-state
    # document; the rtxpro6000 lease is a ``none`` placement, so it is the compliant ``none``
    # reading of gpu_guest_cc_state_v1.json (this directory's byte copy).
    flow["request"]["gpu_cc_state"] = compliant_cc_state_document("none-compliant")
    dump("gpu_workload_registration_v3_flow.json", flow, sort_keys=True)

    ancillary = remap(ancillary, mapping)
    ancillary["claims_with_ancillary"] = rebase(ancillary["claims_with_ancillary"])
    ancillary["claims_with_ancillary_sha256"] = canonical_sha256(
        ancillary["claims_with_ancillary"]
    )
    dump("gpu_ancillary_topology_v1.json", ancillary, sort_keys=True)

    catalog = load("gpu_isolation_unit_catalog_v1.json")
    catalog["catalog_pcie"]["shapes"] = catalog_shapes(profile)
    catalog["catalog_nvlink"]["shapes"] = catalog_shapes(contract.by_id("b200-8gpu"))
    # The NVLink unit names its switches' domains.
    catalog["catalog_nvlink"]["units"] = nvlink_catalog_units(
        load("gpu_inventory_report_v2.json")["report_nvlink"],
        catalog["catalog_nvlink"]["units"],
    )
    dump("gpu_isolation_unit_catalog_v1.json", catalog, sort_keys=True)

    for name in OPTIONAL_BUNDLES:
        if (FIXTURES_DIR / name).exists():
            dump(name, remap(load(name), mapping), sort_keys=True)
    if args.bootstrap_manifest is not None:
        resign_bootstrap_manifest(
            args.bootstrap_manifest,
            mapping,
            storage_closure=storage_closure,
            generation=args.generation,
        )

    print(f"contract {contract.digest_sha256} shape {shape.shape_id}")
    print(
        f"claims_sha256 {envelope['claims_sha256']} launch_public_key_id {envelope['launch_public_key_id']}"
    )
    for name in (*ALL, *OPTIONAL_BUNDLES):
        if (FIXTURES_DIR / name).exists():
            print(
                f"{hashlib.sha256((FIXTURES_DIR / name).read_bytes()).hexdigest()}  {name}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
