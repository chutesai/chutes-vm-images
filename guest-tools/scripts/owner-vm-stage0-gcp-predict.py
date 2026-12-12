#!/usr/bin/env python3
"""The owner-VM stage 0's GCP prediction.

Runs ``gcp-predict-measurements.py predict`` unchanged, with the posture taken from a
``chutes.owner-vm-stage0-build-identity`` v1 sidecar (validated in full; a production identity's
anchors must be the committed production anchors) and bound to it by the sidecar's sha256. A TDX
stage 0 predicts only the owner VM's topologies: ``pd1`` (boot disk + ``owner-os``) and ``pd2`` (plus
one data volume, only beside its size's ``pd1`` row), with their boot-order variants as RTMR0
alternatives. guest-image-provenance.py's managed loader refuses these predictions.

Usage: owner-vm-stage0-gcp-predict.py predict <gcp-predict-measurements.py predict arguments>
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import Any, Mapping, Optional

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import owner_vm_stage0_anchors as production_anchors  # noqa: E402

# The checkout whose committed anchor files a production identity is re-checked against. The
# prediction runs as root, so the files are read directly, never through git.
ANCHOR_ROOT = SCRIPTS.parent.parent

STAGE0_BUILD_IDENTITY_SCHEMA = "chutes.owner-vm-stage0-build-identity"
BUILD_IDENTITY_KIND = "owner-vm-stage0"
_HEX64 = re.compile(r"[0-9a-f]{64}")
_STAGE0_RELEASE_RE = re.compile(r"s0-[0-9A-Za-z][0-9A-Za-z.-]{0,62}")
_COMMIT_RE = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")


def _load_predictor():
    spec = importlib.util.spec_from_file_location(
        "owner_vm_stage0_gcp_predictor", SCRIPTS / "gcp-predict-measurements.py"
    )
    module = importlib.util.module_from_spec(spec)
    if spec.loader is None:
        raise ImportError("the GCP predictor cannot be loaded")
    spec.loader.exec_module(module)
    return module


predictor = _load_predictor()


class Stage0IdentityError(ValueError):
    pass


def _fail(message: str) -> None:
    raise Stage0IdentityError(message)


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_identity_bytes(document: Mapping[str, Any]) -> bytes:
    """The bytes the recorder (cpu-build-identity.py canonical_bytes) writes for a build-identity
    document: sorted keys, no spaces, ASCII, one trailing newline.
    """
    return (
        json.dumps(
            document,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("ascii")
        + b"\n"
    )


def _refuse_repeated_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    document: dict[str, Any] = {}
    for key, value in pairs:
        if key in document:
            _fail(f"the stage-0 build identity repeats the key {key!r}")
        document[key] = value
    return document


def _refuse_constant(name: str) -> Any:
    raise Stage0IdentityError(
        f"the stage-0 build identity carries the non-JSON constant {name}"
    )


def _is_hex64(value: Any) -> bool:
    return isinstance(value, str) and _HEX64.fullmatch(value) is not None


def validate_stage0_identity(sidecar: Mapping[str, Any], tee_type: str) -> None:
    """The full ``chutes.owner-vm-stage0-build-identity`` v1 grammar, for a GCP prediction of
    ``tee_type``: a GCP identity of that TEE, a channel that agrees with dev_identity (development and
    true, or production and false), the claim-token keys sorted and distinct, no bare-metal anchor.
    """
    if set(sidecar) != {
        "schema",
        "version",
        "source",
        "build_inputs_sha256",
        "stage0",
        "trust_anchors",
        "dev_identity",
    }:
        _fail("the stage-0 build identity does not carry exactly its keys")
    source = sidecar["source"]
    if (
        not isinstance(source, dict)
        or set(source) != {"repository", "commit", "tree_clean"}
        or source["repository"] not in ("chutes-vm-images", "sek8s")
        or not isinstance(source["commit"], str)
        or _COMMIT_RE.fullmatch(source["commit"]) is None
        or not isinstance(source["tree_clean"], bool)
    ):
        _fail("the stage-0 build identity's source is not valid")
    if not _is_hex64(sidecar["build_inputs_sha256"]):
        _fail("the stage-0 build identity's build_inputs_sha256 is not a sha256")
    stage0 = sidecar["stage0"]
    if (
        not isinstance(stage0, dict)
        or set(stage0) != {"release", "backend", "tee_type", "channel"}
        or not isinstance(stage0["release"], str)
        or _STAGE0_RELEASE_RE.fullmatch(stage0["release"]) is None
    ):
        _fail("the stage-0 build identity's stage0 block is not valid")
    if stage0["backend"] != "gcp" or stage0["tee_type"] != tee_type:
        _fail(
            f"the stage-0 build identity is a {stage0['backend']} {stage0['tee_type']} build, "
            f"not the GCP {tee_type} this prediction is for"
        )
    if (stage0["channel"], sidecar["dev_identity"]) not in (
        ("development", True),
        ("production", False),
    ):
        _fail(
            "a stage-0 build identity is a development identity (channel development, dev_identity "
            "true) or a production one (channel production, dev_identity false)"
        )
    if stage0["channel"] == "production" and source["tree_clean"] is not True:
        _fail("a production stage-0 build identity is of a clean tree")
    anchors = sidecar["trust_anchors"]
    if not isinstance(anchors, dict) or set(anchors) != {
        "claim_token_keys",
        "launch_public_key_id",
        "launch_public_key_sha256",
        "api_ca_sha256",
        "managed_control_url",
    }:
        _fail(
            "the stage-0 build identity's trust anchors do not carry exactly their keys"
        )
    keys = anchors["claim_token_keys"]
    if (
        not isinstance(keys, list)
        or not keys
        or any(
            not isinstance(key, dict)
            or set(key) != {"key_id", "sha256"}
            or not _is_hex64(key["key_id"])
            or not _is_hex64(key["sha256"])
            for key in keys
        )
    ):
        _fail("the stage-0 build identity names no valid claim-token key")
    ids = [key["key_id"] for key in keys]
    if ids != sorted(set(ids)):
        _fail(
            "the stage-0 build identity's claim-token keys are not sorted and distinct"
        )
    if any(
        anchors[name] is not None
        for name in (
            "launch_public_key_id",
            "launch_public_key_sha256",
            "api_ca_sha256",
            "managed_control_url",
        )
    ):
        _fail("a GCP stage-0 build identity names no bare-metal anchor")


def _anchor_file(root: Path, relative: str) -> Optional[bytes]:
    path = root / relative
    return path.read_bytes() if path.is_file() else None


def require_production_anchors(anchors: Mapping[str, Any], root: Path) -> None:
    """A production identity's anchors are on no dev-anchor deny list and are exactly the
    gcp block of the production anchor reference (both committed under ``root``)."""
    try:
        production_anchors.require_production_anchors(
            anchors,
            "gcp",
            reference=_anchor_file(root, production_anchors.REFERENCE_PATH),
            deny_list=_anchor_file(root, production_anchors.DENY_LIST_PATH),
        )
    except production_anchors.AnchorError as exc:
        raise Stage0IdentityError(str(exc)) from exc


def stage0_posture(
    identity: bytes,
    debug_build: bool,
    tee_type: str,
    anchor_root: Optional[Path] = None,
) -> dict[str, Any]:
    """The posture of a stage-0 build: development, or production for a production identity of a
    non-debug build, bound to its identity file's own digest. Only the exact bytes the recorder writes
    are read. A production identity (debug or not) is refused unless its anchors are the site's
    (``anchor_root``'s committed anchor files; this checkout's by default).
    """
    try:
        sidecar = json.loads(
            identity.decode("ascii"),
            object_pairs_hook=_refuse_repeated_keys,
            parse_constant=_refuse_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise Stage0IdentityError(
            f"the stage-0 build identity is not JSON: {exc}"
        ) from exc
    if (
        not isinstance(sidecar, dict)
        or sidecar.get("schema") != STAGE0_BUILD_IDENTITY_SCHEMA
        or type(sidecar.get("version")) is not int
        or sidecar["version"] != 1
        or not isinstance(sidecar.get("dev_identity"), bool)
    ):
        _fail(
            f"not a {STAGE0_BUILD_IDENTITY_SCHEMA} v1 sidecar with a boolean dev_identity"
        )
    if identity != canonical_identity_bytes(sidecar):
        _fail(
            "the stage-0 build identity is not the canonical JSON its recorder writes "
            "(sorted keys, no spaces, ASCII, one trailing newline)"
        )
    if tee_type not in ("tdx", "sev-snp"):
        _fail("a stage-0 build identity is read for a named TEE")
    validate_stage0_identity(sidecar, tee_type)
    if sidecar["stage0"]["channel"] == "production":
        require_production_anchors(
            sidecar["trust_anchors"],
            ANCHOR_ROOT if anchor_root is None else anchor_root,
        )
    development = bool(debug_build) or sidecar["dev_identity"]
    return {
        "debug_build": bool(debug_build),
        "dev_identity": sidecar["dev_identity"],
        "posture": "development" if development else "production",
        "build_identity_kind": BUILD_IDENTITY_KIND,
        "build_identity_schema": STAGE0_BUILD_IDENTITY_SCHEMA,
        "build_identity_sha256": _sha256_hex(identity),
    }


# The owner VM's disk topologies on GCP TDX: boot + owner-os = pd1, and with its one data volume
# (at most one per VM) pd2.
OWNER_VM_TDX_TOPOLOGY = "pd1"
OWNER_VM_TDX_TOPOLOGIES = (OWNER_VM_TDX_TOPOLOGY, "pd2")


def require_owner_vm_rows(rows: list, tee_type: str) -> None:
    """TDX rows carry an owner VM's topology (``pd1``, or ``pd2`` with its data volume); SEV-SNP rows
    none. A ``pd2`` row needs its size's ``pd1`` row, so no prediction lacks a size's zero-volume
    template."""
    if tee_type != "tdx":
        return
    if any(len(row) != 3 or row[2] not in OWNER_VM_TDX_TOPOLOGIES for row in rows):
        _fail(
            "a GCP TDX stage 0 predicts the owner VM's topologies only: name every row "
            "VCPUS=c3-standard-N:pd1 (owner-os) or VCPUS=c3-standard-N:pd2 (owner-os and one "
            "data volume) (gcp_prediction_rows)"
        )
    sizes = {(row[0], row[1]) for row in rows if row[2] == OWNER_VM_TDX_TOPOLOGY}
    missing = sorted(
        f"{row[0]}={row[1]}"
        for row in rows
        if row[2] != OWNER_VM_TDX_TOPOLOGY and (row[0], row[1]) not in sizes
    )
    if missing:
        _fail(
            "a GCP TDX stage 0 predicts a pd2 row only beside its size's pd1 row (the size's "
            f"zero-volume template): add {', '.join(name + ':pd1' for name in missing)}"
        )


def main(argv: Optional[list[str]] = None) -> int:
    args = predictor.build_parser().parse_args(argv)
    if args.command != "predict":
        print(
            "owner-vm-stage0-gcp-predict: only predict (inputs is the predictor's own)",
            file=sys.stderr,
        )
        return 2
    try:
        require_owner_vm_rows(args.row, args.tee_type)
        rtmr3 = None
        if args.rtmr3 is not None:
            rtmr3 = (
                predictor._read(args.rtmr3, "the RTMR3 prediction")
                .decode("ascii", "replace")
                .strip()
            )
        tee_type = args.tee_type
        secure_boot = (
            args.secure_boot or ("on" if tee_type == "sev-snp" else "off")
        ) == "on"
        document = predictor.predict(
            inputs=json.loads(predictor._read(args.inputs, "the inputs manifest")),
            tee_type=tee_type,
            secure_boot=secure_boot,
            dbx_update=predictor._read(args.dbx_update, "the dbx update"),
            index_bytes=predictor._read(args.firmware_index, "the firmware index"),
            reference_uefi=args.reference_build,
            posture=stage0_posture(
                predictor._read(args.build_identity, "the stage-0 build identity"),
                args.debug_build,
                tee_type,
            ),
            era=args.era,
            rows=args.row,
            rtmr3=rtmr3,
            profiles_root=args.profiles_root,
            boot_order_variants=True,
        )
        document["inputs"]["owner_vm_stage0_predictor"] = _sha256_hex(
            Path(__file__).resolve().read_bytes()
        )
        args.out.write_bytes(predictor.canonical_bytes(document))
        print(
            f"prediction_sha256 {_sha256_hex(predictor.canonical_bytes(document))}",
            file=sys.stderr,
        )
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"owner-vm-stage0-gcp-predict: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
