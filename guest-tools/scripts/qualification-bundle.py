#!/usr/bin/env python3
"""Produce (and verify) a role's ``chutes.qualification-bundle.v1`` from signed capture evidence.

``produce`` turns bare-metal capture evidence into the ``hardware-captured`` rows the Chutes validator
accepts. It refuses unless the role's provenance verifies under ``--public-key`` and is a non-debug,
non-development bare-metal build; every evidence file verifies under ``--capture-public-key`` and
passes the renderer's checks (at least three samples per row); the expected values from
``--receipt`` equal the signed provenance row and the enforced policy; and every sample re-verifies
offline from its kept collateral. ``verify`` re-checks a signed bundle against the same inputs. The
tool never starts a VM or contacts a host and signs only with the capture signer's key.

Each row names its earliest sample's evidence digests and verifier and carries the capture signer's
signature; ``<output>.evidence.json`` names every sample's evidence. The receipt is not authenticated
here: the validator recomputes each row's ``measurement_values_sha256`` from its own pins.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.util
import json
import os
import re
import subprocess  # nosec B404 - fixed argv; each value a distinct field
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from types import ModuleType
from typing import Any

SCHEMA = "chutes.qualification-bundle.v1"
STATUS = "hardware-captured"
# The evidence digests the validator requires a captured row to name per TEE type, and where the
# capture evidence keeps each one (``capture.raw``).
EVIDENCE_DIGESTS = {
    "tdx": ("quote_sha256", "ccel_sha256", "ccel_replay_sha256"),
    "sev-snp": ("report_sha256",),
}
# The pin values a receipt publishes per expected measurement and a capture binds.
RECEIPT_PIN_VALUE_FIELDS = (
    "mrtd",
    "rtmr0",
    "rtmr1",
    "rtmr2",
    "boot_rtmr3",
    "runtime_rtmr3",
    "measurement",
    "policy",
    "min_tcb",
    "expected_vmpl",
    "processor_model",
    "id_key_digest",
    "vtpm_pcrs",
    "vtpm_security_flags",
)
ROW_KEYS = {
    tee_type: frozenset(
        {
            "measurement_name",
            "status",
            *digests,
            "capture_signer_spki_sha256",
            "verifier",
            "image_sha256",
            "measurement_values_sha256",
            "capture_signature",
        }
    )
    for tee_type, digests in EVIDENCE_DIGESTS.items()
}
HEX64 = re.compile(r"^[0-9a-f]{64}$")
MINIMUM_SAMPLES = 3
EVIDENCE_SCHEMA = "chutes.qualification-evidence.v1"
CAPTURE_SIGNERS_SCHEMA = "chutes.release-capture-signers.v1"


def _load_script(filename: str) -> ModuleType:
    path = Path(__file__).with_name(filename)
    name = f"_qualification_{filename.replace('-', '_').removesuffix('.py')}"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


RENDERER = _load_script("render-tee-measurements.py")
PROVENANCE = RENDERER.PROVENANCE
CONTRACT = _load_script("reproduction_contract.py")


def canonical_bytes(document: Any) -> bytes:
    return PROVENANCE.canonical_bytes(document)


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _digest(value: Any, what: str) -> str:
    if not isinstance(value, str) or not HEX64.fullmatch(value) or len(set(value)) == 1:
        raise ValueError(f"{what} must be a real lowercase SHA-256 digest")
    return value


def _strict_json(path: Path, what: str) -> Any:
    RENDERER._require_regular(path, what)
    try:
        return json.loads(
            path.read_bytes().decode("ascii"),
            object_pairs_hook=PROVENANCE._reject_duplicate_keys,
            parse_constant=lambda value: (_ for _ in ()).throw(
                ValueError(f"non-finite JSON value {value}")
            ),
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{what} is not strict ASCII JSON: {path}") from exc


# --- inputs ------------------------------------------------------------------------------------


def load_provenance(
    path: Path, signature: Path, public_key: Path, *, cosign_binary: str
) -> dict[str, Any]:
    """The role's signed provenance: verified under the provenance key, bare-metal, non-debug,
    never the development identity."""
    RENDERER.verify_signature(
        path,
        signature,
        public_key,
        cosign_binary=cosign_binary,
        what="image provenance",
    )
    provenance = PROVENANCE.load_cpu_provenance(path)
    if provenance["provider"] != "bare-metal":
        raise ValueError(
            "qualification bundles are produced for bare-metal provenance only"
        )
    if provenance["tee_type"] not in EVIDENCE_DIGESTS:
        raise ValueError(f"unsupported TEE type {provenance['tee_type']!r}")
    if provenance["build_flags"]["debug_build"]:
        raise ValueError("a debug image is never hardware-qualified")
    identity = provenance.get("build_identity")
    if not isinstance(identity, dict) or identity.get("dev_identity") is not False:
        raise ValueError(
            "the provenance must declare a production build identity (dev_identity false)"
        )
    return provenance


def capture_signer_spki_sha256(public_key: Path, provenance_public_key: Path) -> str:
    """The capture signer's SPKI digest; the provenance key is never a capture signer."""
    RENDERER._require_regular(public_key, "capture signer public key")
    spki = CONTRACT.p256_spki_sha256(
        public_key.read_bytes(), "capture signer public key"
    )
    if spki == CONTRACT.p256_spki_sha256(
        provenance_public_key.read_bytes(), "provenance public key"
    ):
        raise ValueError("the provenance key is never a capture signer")
    return spki


def require_registered_capture_signer(registry: Path, spki: str) -> None:
    """The capture key is one of the validator's capture signers
    (``chutes.release-capture-signers.v1``)."""
    document = _strict_json(registry, "capture-signer registry")
    if (
        not isinstance(document, dict)
        or document.get("schema") != CAPTURE_SIGNERS_SCHEMA
        or document.get("version") != 1
        or not isinstance(document.get("signers"), list)
    ):
        raise ValueError(f"not a {CAPTURE_SIGNERS_SCHEMA} registry: {registry}")
    registered = {
        CONTRACT.p256_spki_sha256(entry["public_key_pem"], "capture signer public key")
        for entry in document["signers"]
        if isinstance(entry, dict) and isinstance(entry.get("public_key_pem"), str)
    }
    if spki not in registered:
        raise ValueError("the capture public key is not in the capture-signer registry")


def load_receipt_values(
    path: Path, provenance: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    """name -> the expected values from the receipt's ``expected_measurements`` for this role and
    image, each equal to the signed provenance row's. A served receipt must name its document's
    digest; a bare document is accepted."""
    root = _strict_json(path, "receipt")
    if not isinstance(root, dict):
        raise ValueError("receipt root must be an object")
    document = root.get("document", root)
    if "document" in root and root.get("receipt_id") != sha256_bytes(
        canonical_bytes(document)
    ):
        raise ValueError("receipt_id is not the digest of the receipt document")
    if (
        not isinstance(document, dict)
        or document.get("schema") != "chutes.release-receipt.v1"
        or document.get("tee_type") != provenance["tee_type"]
        or not isinstance(document.get("expected_measurements"), list)
    ):
        raise ValueError("not a chutes.release-receipt.v1 document of this TEE type")
    names = [row["name"] for row in provenance["measurements"]]
    entries: dict[str, dict[str, Any]] = {}
    for entry in document["expected_measurements"]:
        if not isinstance(entry, dict):
            raise ValueError("receipt expected_measurements entries must be objects")
        if entry.get("role") != provenance["role"] or entry.get("name") not in names:
            continue
        if entry["name"] in entries:
            raise ValueError(f"the receipt names {entry['name']!r} twice")
        entries[entry["name"]] = entry
    if sorted(entries) != sorted(names):
        raise ValueError(
            "the receipt does not pin exactly this role's measurements: missing "
            f"{sorted(set(names) - set(entries))}"
        )
    values: dict[str, dict[str, Any]] = {}
    for row in provenance["measurements"]:
        entry = entries[row["name"]]
        if (
            entry.get("image_sha256") != provenance["image"]["sha256"]
            or entry.get("tee_type") != provenance["tee_type"]
            or entry.get("provider") != "bare-metal"
        ):
            raise ValueError(
                f"receipt entry {row['name']!r} names another image, TEE or provider"
            )
        missing = [field for field in RECEIPT_PIN_VALUE_FIELDS if field not in entry]
        if missing:
            raise ValueError(f"receipt entry {row['name']!r} lacks {missing}")
        signed = row["values"]
        if provenance["tee_type"] == "tdx":
            expected = {
                "mrtd": signed["mrtd"],
                "rtmr0": signed["boot_rtmrs"]["RTMR0"],
                "rtmr1": signed["boot_rtmrs"]["RTMR1"],
                "rtmr2": signed["boot_rtmrs"]["RTMR2"],
                "boot_rtmr3": signed["boot_rtmrs"]["RTMR3"],
                "runtime_rtmr3": signed["runtime_rtmrs"]["RTMR3"],
            }
        else:
            expected = {"measurement": signed["measurement"]}
            policy = (provenance.get("launch_contract") or {}).get("policy")
            if policy is not None:
                expected["policy"] = policy
        expected.update(vtpm_pcrs=None, vtpm_security_flags=None)
        differs = sorted(
            field for field, value in expected.items() if entry[field] != value
        )
        if differs:
            raise ValueError(
                f"receipt entry {row['name']!r} differs from the signed provenance: {differs}"
            )
        values[row["name"]] = {
            "name": row["name"],
            "tee_type": entry["tee_type"],
            "provider": entry["provider"],
            **{field: entry[field] for field in RECEIPT_PIN_VALUE_FIELDS},
        }
    return values


def measurement_values_sha256(values: dict[str, Any]) -> str:
    """The canonical bytes' SHA-256, the digest the validator recomputes from its pins."""
    return sha256_bytes(canonical_bytes(values))


def _captured_at(document: dict[str, Any]) -> datetime:
    return datetime.fromisoformat(
        document["capture"]["captured_at"].replace("Z", "+00:00")
    )


def reverify_sample(document: dict[str, Any], row: dict[str, Any], path: Path) -> None:
    """Re-check one sample offline from what it kept, as at its capture time."""
    raw = document["capture"]["raw"]
    verifier = document["verification"]["verifier"]
    if "collateral" not in raw:
        raise ValueError(
            f"{path}: the capture kept no collateral (capture with a tool that keeps it)"
        )
    captured = _captured_at(document)
    if document["tee_type"] == "tdx":
        from chutes_attest import tdx_verify

        quote = base64.b64decode(raw["quote"], validate=True)
        try:
            verdict = tdx_verify.verify_tdx_quote_with_collateral(
                quote, raw["collateral"], now=int(captured.timestamp())
            )
        except (tdx_verify.TdxQuoteRejected, tdx_verify.VerifierUnavailable) as exc:
            raise ValueError(f"{path}: the kept quote does not verify: {exc}") from exc
        if not verdict.passed:
            raise ValueError(f"{path}: the kept quote fails the TDX policy")
        td10 = verdict.td10
        registers = {
            name: str(td10.get(key) or "").upper()
            for name, key in (
                ("mrtd", "mr_td"),
                ("RTMR0", "rt_mr0"),
                ("RTMR1", "rt_mr1"),
                ("RTMR2", "rt_mr2"),
                ("RTMR3", "rt_mr3"),
            )
        }
        values = row["values"]
        if (
            registers["mrtd"] != values["mrtd"]
            or {key: registers[key] for key in ("RTMR0", "RTMR1", "RTMR2", "RTMR3")}
            != values["runtime_rtmrs"]
        ):
            raise ValueError(f"{path}: the Intel-verified registers are not the row's")
        if verdict.collateral_sha256 != verifier["collateral_sha256"]:
            raise ValueError(f"{path}: the kept collateral is not the verifier's")
        ccel = RENDERER.CCEL
        replay = ccel.event_document(
            ccel.parse_event_log(base64.b64decode(raw["ccel_event_log"], validate=True))
        )
        if canonical_bytes(replay) != canonical_bytes(raw["ccel_replay"]):
            raise ValueError(
                f"{path}: the CCEL replay does not recompute from the kept log"
            )
        return
    from chutes_attest import snp_verify
    from chutes_attest.snp_quote import parse_snp_report

    result = snp_verify.verify_snp_report_offline(
        parse_snp_report(base64.b64decode(raw["report"], validate=True)),
        model=document["security"]["processor_model"],
        collateral=raw["collateral"],
        at=captured,
    )
    if not result.valid:
        raise ValueError(
            f"{path}: the kept report does not verify: {'; '.join(result.errors)}"
        )
    if result.collateral_sha256 != verifier["collateral_sha256"]:
        raise ValueError(f"{path}: the kept collateral is not the verifier's")


def load_samples(
    provenance: dict[str, Any],
    evidence: list[Path],
    signatures: list[Path],
    capture_public_key: Path,
    *,
    cosign_binary: str,
    minimum_samples: int = MINIMUM_SAMPLES,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, dict[str, str]]]:
    """Every sample verified under the capture signer's key, checked by the renderer, closed
    over the provenance (``minimum_samples`` or more distinct boots per row, three by default) and
    re-verified offline. Also returns each sample's evidence record (by nonce)."""
    if not evidence or len(evidence) != len(signatures):
        raise ValueError("every --evidence needs exactly one --evidence-signature")
    rows = {row["name"]: row for row in provenance["measurements"]}
    documents, custody = [], {}
    for path, signature in zip(evidence, signatures, strict=True):
        RENDERER.verify_signature(
            path,
            signature,
            capture_public_key,
            cosign_binary=cosign_binary,
            what="capture evidence",
        )
        document = RENDERER.load_evidence(path)
        if document["provider"] != "bare-metal":
            raise ValueError(f"{path}: not bare-metal capture evidence")
        if document["security"]["debug"] is not False or document["security"]["rc"]:
            raise ValueError(f"{path}: a debug or RC capture never qualifies a release")
        verifier = document["verification"].get("verifier")
        if verifier is None:
            raise ValueError(
                f"{path}: the capture names no verifier (capture with a tool that records "
                "verification.verifier)"
            )
        RENDERER.validate_capture_verifier(
            verifier,
            tee_type=document["tee_type"],
            path=f"{path}:verification.verifier",
        )
        name = document["measurement"]["name"]
        if name not in rows:
            raise ValueError(f"{path}: {name} is not a row of this provenance")
        reverify_sample(document, rows[name], path)
        documents.append(document)
        custody[document["capture"]["nonce"]] = {
            "captured_at": document["capture"]["captured_at"],
            "evidence_sha256": sha256_bytes(path.read_bytes()),
            "signature_sha256": sha256_bytes(signature.read_bytes()),
        }
    closed = RENDERER.close_evidence(
        provenance,
        documents,
        minimum_samples=minimum_samples,
        single_boot_ok=minimum_samples < MINIMUM_SAMPLES,
    )
    return closed, custody


def evidence_manifest(
    bundle_payload: bytes,
    samples: dict[str, list[dict[str, Any]]],
    custody: dict[str, dict[str, str]],
) -> dict[str, Any]:
    """The evidence manifest of a bundle: every sample's evidence and signature digest per row."""
    return {
        "schema": EVIDENCE_SCHEMA,
        "version": 1,
        "bundle_sha256": sha256_bytes(bundle_payload),
        "rows": {
            name: sorted(
                (custody[sample["capture"]["nonce"]] for sample in documents),
                key=lambda item: (item["captured_at"], item["evidence_sha256"]),
            )
            for name, documents in sorted(samples.items())
        },
    }


# --- rows --------------------------------------------------------------------------------------


def _check_policy(entry: dict[str, Any], security: dict[str, Any], name: str) -> None:
    """SEV-SNP: the policy the pin publishes is the policy every sample's capture enforced."""
    differs = sorted(
        field
        for field in (
            "policy",
            "expected_vmpl",
            "processor_model",
            "min_tcb",
            "id_key_digest",
        )
        if entry[field] != security[field]
    )
    if differs:
        raise ValueError(
            f"{name}: the pinned SNP policy differs from the captures' {differs}"
        )


def unsigned_row(
    provenance: dict[str, Any],
    name: str,
    samples: list[dict[str, Any]],
    values: dict[str, Any],
    capture_signer_spki: str,
) -> dict[str, Any]:
    """The row of ``name`` without its capture signature: the first sample by capture time
    names the evidence and its verifier."""
    tee_type = provenance["tee_type"]
    if tee_type == "sev-snp":
        _check_policy(values, samples[0]["security"], name)
    sample = sorted(
        samples,
        key=lambda item: (item["capture"]["captured_at"], item["capture"]["nonce"]),
    )[0]
    raw = sample["capture"]["raw"]
    return {
        "measurement_name": name,
        "status": STATUS,
        **{
            field: _digest(raw[field], f"{name} {field}")
            for field in EVIDENCE_DIGESTS[tee_type]
        },
        "capture_signer_spki_sha256": capture_signer_spki,
        "verifier": dict(sample["verification"]["verifier"]),
        "image_sha256": provenance["image"]["sha256"],
        "measurement_values_sha256": measurement_values_sha256(values),
    }


def _cosign(arguments: list[str], *, cosign_binary: str) -> None:
    process = subprocess.run(  # nosec B603
        [cosign_binary, *arguments],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    if process.returncode != 0:
        detail = (process.stderr or process.stdout or "").strip()
        raise ValueError(f"cosign {arguments[0]} failed: {detail[-1000:]}")


def sign_row(
    row: dict[str, Any],
    signing_key: Path,
    capture_public_key: Path,
    *,
    cosign_binary: str,
) -> dict[str, Any]:
    """``row`` with the capture signer's signature over its canonical bytes, verified under the
    capture signer's public key before it is returned (the key pair must match)."""
    with tempfile.TemporaryDirectory(prefix="chutes-qualification-row-") as scratch:
        payload = Path(scratch) / "row.json"
        signature = Path(scratch) / "row.sig"
        payload.write_bytes(canonical_bytes(row))
        PROVENANCE.sign_provenance(
            payload, signature, signing_key, cosign_binary=cosign_binary
        )
        RENDERER.verify_signature(
            payload,
            signature,
            capture_public_key,
            cosign_binary=cosign_binary,
            what="capture row",
        )
        value = signature.read_text(encoding="ascii").strip()
    if not value:
        raise ValueError("cosign wrote an empty capture signature")
    return {**row, "capture_signature": value}


def check_bundle(
    bundle: dict[str, Any],
    provenance: dict[str, Any],
    values: dict[str, dict[str, Any]],
    capture_signer_spki: str,
) -> None:
    """The bundle is exactly what the validator accepts for this role: every provenance row once,
    each hardware-captured with its TEE type's evidence, the capture signer, a verifier, this
    image and its expected values (the capture signature is checked by ``verify``)."""
    if set(bundle) != {"schema", "version", "dev_overlays_applied", "records"} or (
        bundle["schema"],
        bundle["version"],
        bundle["dev_overlays_applied"],
    ) != (SCHEMA, 1, False):
        raise ValueError(f"not a production {SCHEMA} document")
    tee_type = provenance["tee_type"]
    names = [row["name"] for row in provenance["measurements"]]
    rows = bundle["records"]
    if (
        not isinstance(rows, list)
        or [
            row.get("measurement_name") if isinstance(row, dict) else None
            for row in rows
        ]
        != names
    ):
        raise ValueError(
            "the bundle must cover exactly the role's measurements, in order"
        )
    for row in rows:
        name = row["measurement_name"]
        if set(row) != ROW_KEYS[tee_type] or row["status"] != STATUS:
            raise ValueError(
                f"{name}: not a hardware-captured {tee_type} row (keys {sorted(row)})"
            )
        for field in EVIDENCE_DIGESTS[tee_type]:
            _digest(row[field], f"{name} {field}")
        RENDERER.validate_capture_verifier(
            row["verifier"], tee_type=tee_type, path=f"{name}.verifier"
        )
        if (
            row["capture_signer_spki_sha256"] != capture_signer_spki
            or row["image_sha256"] != provenance["image"]["sha256"]
            or row["measurement_values_sha256"]
            != measurement_values_sha256(values[name])
        ):
            raise ValueError(
                f"{name}: names another capture signer, image or expected values"
            )
        if (
            not isinstance(row["capture_signature"], str)
            or not row["capture_signature"].strip()
        ):
            raise ValueError(f"{name}: no capture signature")


def produce(args: argparse.Namespace) -> dict[str, Any]:
    if args.output.exists() or args.output.is_symlink():
        raise ValueError(f"refusing to overwrite {args.output}")
    provenance = load_provenance(
        args.provenance,
        args.provenance_signature,
        args.public_key,
        cosign_binary=args.cosign_binary,
    )
    spki = capture_signer_spki_sha256(args.capture_public_key, args.public_key)
    if args.capture_signers is not None:
        require_registered_capture_signer(args.capture_signers, spki)
    manifest_path = Path(f"{args.output}.evidence.json")
    if manifest_path.exists() or manifest_path.is_symlink():
        raise ValueError(f"refusing to overwrite {manifest_path}")
    values = load_receipt_values(args.receipt, provenance)
    samples, custody = load_samples(
        provenance,
        args.evidence,
        args.evidence_signature,
        args.capture_public_key,
        cosign_binary=args.cosign_binary,
        minimum_samples=args.minimum_samples,
    )
    rows = [
        sign_row(
            unsigned_row(
                provenance, row["name"], samples[row["name"]], values[row["name"]], spki
            ),
            args.signing_key,
            args.capture_public_key,
            cosign_binary=args.cosign_binary,
        )
        for row in provenance["measurements"]
    ]
    bundle = {
        "schema": SCHEMA,
        "version": 1,
        "dev_overlays_applied": False,
        "records": rows,
    }
    check_bundle(bundle, provenance, values, spki)
    payload = canonical_bytes(bundle)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for target, content in (
        (args.output, payload),
        (manifest_path, canonical_bytes(evidence_manifest(payload, samples, custody))),
    ):
        descriptor = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        with os.fdopen(descriptor, "wb") as output:
            output.write(content)
            output.flush()
            os.fsync(output.fileno())
    return bundle


def verify(args: argparse.Namespace) -> dict[str, Any]:
    """Verify a provenance-key-signed bundle: its signature, its rows against the provenance and
    receipt, the kept evidence (re-verified offline) and every capture signature."""
    provenance = load_provenance(
        args.provenance,
        args.provenance_signature,
        args.public_key,
        cosign_binary=args.cosign_binary,
    )
    RENDERER.verify_signature(
        args.bundle,
        args.bundle_signature,
        args.public_key,
        cosign_binary=args.cosign_binary,
        what="qualification bundle",
    )
    bundle = _strict_json(args.bundle, "qualification bundle")
    if not isinstance(bundle, dict) or args.bundle.read_bytes() != canonical_bytes(
        bundle
    ):
        raise ValueError("the qualification bundle is not canonical JSON")
    spki = capture_signer_spki_sha256(args.capture_public_key, args.public_key)
    if args.capture_signers is not None:
        require_registered_capture_signer(args.capture_signers, spki)
    values = load_receipt_values(args.receipt, provenance)
    check_bundle(bundle, provenance, values, spki)
    samples, custody = load_samples(
        provenance,
        args.evidence,
        args.evidence_signature,
        args.capture_public_key,
        cosign_binary=args.cosign_binary,
        minimum_samples=args.minimum_samples,
    )
    manifest = _strict_json(args.evidence_manifest, "evidence manifest")
    if manifest != evidence_manifest(args.bundle.read_bytes(), samples, custody):
        raise ValueError(
            "the kept evidence is not the bundle's (the evidence manifest differs)"
        )
    for row in bundle["records"]:
        name = row["measurement_name"]
        expected = unsigned_row(provenance, name, samples[name], values[name], spki)
        if {key: value for key, value in row.items() if key != "capture_signature"} != (
            expected
        ):
            raise ValueError(f"{name}: the row is not its earliest kept sample's")
    with tempfile.TemporaryDirectory(prefix="chutes-qualification-verify-") as scratch:
        for index, row in enumerate(bundle["records"]):
            payload = Path(scratch) / f"row-{index}.json"
            signature = Path(scratch) / f"row-{index}.sig"
            payload.write_bytes(
                canonical_bytes(
                    {
                        key: value
                        for key, value in row.items()
                        if key != "capture_signature"
                    }
                )
            )
            signature.write_text(row["capture_signature"], encoding="ascii")
            RENDERER.verify_signature(
                payload,
                signature,
                args.capture_public_key,
                cosign_binary=args.cosign_binary,
                what=f"capture signature of {row['measurement_name']}",
            )
    return bundle


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("produce", "verify"):
        command = sub.add_parser(action)
        command.add_argument("--provenance", type=Path, required=True)
        command.add_argument("--provenance-signature", type=Path, required=True)
        command.add_argument(
            "--public-key",
            type=Path,
            required=True,
            help="the provenance signing public key",
        )
        command.add_argument(
            "--capture-public-key",
            type=Path,
            required=True,
            help="the capture signer's public key (P-256, never the provenance key)",
        )
        command.add_argument(
            "--receipt",
            type=Path,
            required=True,
            help="the receipt of the release whose loaded pins name this image (its "
            "expected_measurements are the values each row binds)",
        )
        command.add_argument("--cosign-binary", default="cosign")
        command.add_argument(
            "--capture-signers",
            type=Path,
            help="the validator's capture-signer registry: the capture key must be in it",
        )
        command.add_argument("--evidence", type=Path, action="append", required=True)
        command.add_argument(
            "--minimum-samples",
            type=int,
            choices=range(1, 10),
            default=MINIMUM_SAMPLES,
            help="distinct cold boots each row requires (1-9; default 3)",
        )
        command.add_argument(
            "--evidence-signature", type=Path, action="append", required=True
        )
    produce_parser = sub.choices["produce"]
    produce_parser.add_argument(
        "--signing-key",
        type=Path,
        required=True,
        help="the capture signer's cosign key, by path (0600, outside the repository; "
        "COSIGN_PASSWORD from the environment)",
    )
    produce_parser.add_argument("--output", type=Path, required=True)
    verify_parser = sub.choices["verify"]
    verify_parser.add_argument("--bundle", type=Path, required=True)
    verify_parser.add_argument("--bundle-signature", type=Path, required=True)
    verify_parser.add_argument(
        "--evidence-manifest",
        type=Path,
        help="the evidence manifest produce wrote (default: <bundle>.evidence.json)",
    )
    return parser


def main(argv: list[str]) -> int:
    parser = build_parser()
    args = parser.parse_args(argv[1:])
    try:
        if args.action == "produce":
            bundle = produce(args)
            target = args.output
        else:
            if args.evidence_manifest is None:
                args.evidence_manifest = Path(f"{args.bundle}.evidence.json")
            bundle = verify(args)
            target = args.bundle
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    digest = sha256_bytes(canonical_bytes(bundle))
    print(f"QUALIFICATION_BUNDLE={target}")
    print(f"QUALIFICATION_BUNDLE_SHA256={digest}")
    print(f"ROWS={len(bundle['records'])}")
    if args.action == "produce":
        print(f"EVIDENCE_MANIFEST={target}.evidence.json")
        print(
            "next: the provenance key's holder signs the bundle, offline "
            "(cosign sign-blob --yes --tlog-upload=false --key <provenance key> ...), then "
            "qualification-bundle.py verify"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
