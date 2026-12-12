#!/usr/bin/env python3
"""Cryptographically verify GPU TDX quotes and replay their raw CCEL logs.

TDX quotes are judged under the Chutes validator's TDX policy (chutes-attest) with the dcap-qvl
version it uses. The SEV-SNP twin verifies one captured SNP attestation report per predicted
measurement (AMD's pinned root, the VCEK chain and report signature, through chutes-attest's SNP
verifier) and requires MEASUREMENT = the prediction, VMPL 0 and POLICY = the launch contract's.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
CHUTES_ATTEST_SRC = REPO_ROOT / "src" / "chutes-attest"
if str(CHUTES_ATTEST_SRC) not in sys.path:
    sys.path.insert(0, str(CHUTES_ATTEST_SRC))


def _load_script(name: str):
    path = Path(__file__).with_name(name)
    spec = importlib.util.spec_from_file_location(f"_chutes_{name}", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load evidence helper {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


CCEL = _load_script("tdx-ccel.py")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_audited_dcap_qvl() -> None:
    """Exactly the audited dcap-qvl version (``chutes_attest.tdx_policy.DCAP_QVL_AUDITED_VERSION``).

    No requirements file pins dcap-qvl for guest-tools, so the version is asserted at runtime before
    any quote is judged.
    """
    from chutes_attest.tdx_policy import DCAP_QVL_AUDITED_VERSION

    try:
        import dcap_qvl  # type: ignore[import-untyped]
    except ImportError as exc:
        raise RuntimeError(
            f"guest-tools require dcap-qvl {DCAP_QVL_AUDITED_VERSION} to verify TDX quotes"
        ) from exc
    installed = getattr(dcap_qvl, "__version__", None)
    if installed != DCAP_QVL_AUDITED_VERSION:
        raise RuntimeError(
            f"guest-tools require dcap-qvl {DCAP_QVL_AUDITED_VERSION} (the validator's audited "
            f"version); the interpreter has {installed!r}"
        )


async def verify_dcap_quote(path: Path) -> dict[str, str]:
    """Verify the quote under chutes-attest's TDX policy and return DCAP-authenticated registers.

    Intel signature (pinned root), fresh collateral, the audited module-identity TCB fallback and the
    shared verdict (UpToDate, no advisories, production TD attributes, not debug), with no relaxation.
    """
    values, _verifier, _collateral = await verify_dcap_quote_with_verifier(
        path, require_collateral=False
    )
    return values


async def verify_dcap_quote_with_verifier(
    path: Path, *, require_collateral: bool = True
) -> tuple[dict[str, str], dict[str, Any], Optional[str]]:
    """``verify_dcap_quote`` plus the identity of the verifier that decided it and the collateral
    it decided under (canonical JSON text, kept with a bare-metal capture's evidence):
    ``{"tool": "dcap-qvl", "version": <the audited dcap-qvl>, "collateral_sha256": <the
    canonical digest of the Intel collateral the verdict used>}``. ``require_collateral`` refuses
    a verdict whose collateral has no digest."""

    quote = CCEL.read_artifact(
        path,
        wrapper_key="quote",
        max_bytes=CCEL.MAX_QUOTE_BYTES,
    )
    if len(quote) < 636:
        raise ValueError("GPU TDX quote is truncated")
    # Imported past the truncation guard: tests and tools load this script without dcap-qvl.
    _require_audited_dcap_qvl()
    from chutes_attest.tdx_verify import (
        TdxQuoteRejected,
        VerifierUnavailable,
        verify_tdx_quote_bytes,
    )

    try:
        verdict = await verify_tdx_quote_bytes(quote)
    except VerifierUnavailable as exc:
        raise RuntimeError(
            f"GPU TDX quote verification could not complete: {exc}"
        ) from exc
    except TdxQuoteRejected as exc:
        raise ValueError(
            f"GPU TDX quote failed Intel DCAP verification: {exc}"
        ) from exc
    if not verdict.passed:
        refused = "; ".join(
            f"{check.name}: {check.detail}"
            for check in verdict.checks
            if not check.passed
        )
        raise ValueError(f"GPU TDX quote fails the validator's TDX policy: {refused}")
    report = verdict.td10
    values = {
        "mrtd": (report.get("mr_td") or "").upper(),
        "RTMR0": (report.get("rt_mr0") or "").upper(),
        "RTMR1": (report.get("rt_mr1") or "").upper(),
        "RTMR2": (report.get("rt_mr2") or "").upper(),
        "RTMR3": (report.get("rt_mr3") or "").upper(),
    }
    parsed = CCEL.quote_rtmrs(path)
    if any(
        values[name] != parsed[name] for name in ("RTMR0", "RTMR1", "RTMR2", "RTMR3")
    ):
        raise ValueError("DCAP-authenticated RTMRs do not match the raw quote")
    if any(
        len(value) != 96
        or any(character not in "0123456789ABCDEF" for character in value)
        for value in values.values()
    ):
        raise ValueError("DCAP verifier returned malformed TDX measurements")
    import dcap_qvl  # type: ignore[import-untyped]
    from chutes_attest import __version__ as chutes_attest_version

    collateral = getattr(verdict, "collateral_sha256", None)
    collateral_json = getattr(verdict, "collateral_json", None)
    if require_collateral and (
        not isinstance(collateral, str)
        or len(collateral) != 64
        or any(character not in "0123456789abcdef" for character in collateral)
        or not isinstance(collateral_json, str)
    ):
        raise RuntimeError("the TDX verifier named no digest of the collateral it used")
    # dcap-qvl decides the signature; chutes-attest's policy (and, on the audited fallback,
    # its module-identity TCB resolution) decides the verdict.
    version = f"{dcap_qvl.__version__}+chutes-attest.{chutes_attest_version}"
    if getattr(verdict, "fallback", False):
        version += ".fallback"
    verifier = {
        "tool": "dcap-qvl",
        "version": version,
        "collateral_sha256": collateral,
    }
    return values, verifier, collateral_json


def _canonical_bytes(value: dict[str, Any]) -> bytes:
    return (
        json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("ascii")
        + b"\n"
    )


def _write_atomic(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as output:
            output.write(payload)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


async def verify_gpu_hardware_evidence(
    prediction: dict[str, Any],
    evidence_dir: Path,
    *,
    write_replays: bool,
) -> list[dict[str, str]]:
    """Verify every quote and CCEL against prediction; return immutable descriptors."""

    if not evidence_dir.is_dir() or evidence_dir.is_symlink():
        raise ValueError("GPU hardware evidence directory is unavailable")
    descriptors: list[dict[str, str]] = []
    for measurement in prediction["measurements"]:
        name = measurement["name"]
        quote_path = evidence_dir / f"{name}.quote"
        ccel_path = evidence_dir / f"{name}.ccel"
        replay_path = evidence_dir / f"{name}.ccel-replay.json"
        for path in (quote_path, ccel_path):
            if not path.is_file() or path.is_symlink():
                raise ValueError(f"GPU hardware evidence file is unavailable: {path}")
        verified = await verify_dcap_quote(quote_path)
        expected = measurement["values"]["runtime_rtmrs"]
        if verified["mrtd"] != measurement["values"]["mrtd"] or any(
            verified[register] != expected[register] for register in expected
        ):
            raise ValueError(f"GPU quote does not match offline prediction for {name}")
        raw_ccel = CCEL.read_artifact(
            ccel_path,
            wrapper_key="event_log",
            max_bytes=CCEL.MAX_EVENT_LOG_BYTES,
        )
        replay = CCEL.event_document(CCEL.parse_event_log(raw_ccel))
        replay["quote_rtmrs"] = CCEL.quote_rtmrs(quote_path)
        if any(
            replay["replayed_rtmrs"][register] != verified[register]
            for register in ("RTMR0", "RTMR1", "RTMR2")
        ):
            raise ValueError(f"GPU CCEL replay does not match quote for {name}")
        replay_payload = _canonical_bytes(replay)
        if write_replays:
            _write_atomic(replay_path, replay_payload)
        elif (
            not replay_path.is_file()
            or replay_path.is_symlink()
            or replay_path.read_bytes() != replay_payload
        ):
            raise ValueError(
                f"GPU CCEL replay receipt is absent or stale: {replay_path}"
            )
        descriptors.append(
            {
                "measurement_name": name,
                "quote_sha256": sha256_file(quote_path),
                "ccel_sha256": sha256_file(ccel_path),
                "ccel_replay_sha256": hashlib.sha256(replay_payload).hexdigest(),
            }
        )
    return descriptors


def verify_gpu_hardware_evidence_sync(
    prediction: dict[str, Any],
    evidence_dir: Path,
    *,
    write_replays: bool,
) -> list[dict[str, str]]:
    return asyncio.run(
        verify_gpu_hardware_evidence(
            prediction,
            evidence_dir,
            write_replays=write_replays,
        )
    )


# A raw SEV-SNP attestation report is 1184 bytes (configfs-TSM ``outblob``); bound the read.
MAX_SNP_REPORT_BYTES = 4096


async def verify_snp_report_evidence(path: Path, *, processor_model: str) -> Any:
    """Verify one captured SNP report and return the parsed, authenticated report.

    chutes-attest's SNP verifier: the ARK pinned for ``processor_model``, VCEK <- ASK <- ARK from
    AMD KDS, the VCEK productName binding, VLEK refusal, the ECDSA-P384 report signature, the TCB
    binding, CRL and the debug gate.
    """

    raw = path.read_bytes()
    if not raw or len(raw) > MAX_SNP_REPORT_BYTES:
        raise ValueError(f"SNP report is empty or oversized: {path}")
    from chutes_attest.quote import QuoteParseError
    from chutes_attest.snp_quote import parse_snp_report
    from chutes_attest.snp_verify import verify_snp_report

    try:
        report = parse_snp_report(raw)
    except QuoteParseError as exc:
        raise ValueError(f"SNP report is malformed: {path}: {exc}") from exc
    result = await verify_snp_report(report, model=processor_model)
    if not result.valid:
        raise ValueError(
            f"SNP report failed AMD verification: {path}: {'; '.join(result.errors)}"
        )
    return report


async def verify_gpu_snp_hardware_evidence(
    prediction: dict[str, Any],
    evidence_dir: Path,
) -> list[dict[str, str]]:
    """Verify one captured SNP report per SEV-SNP GPU measurement, in prediction order."""

    if not evidence_dir.is_dir() or evidence_dir.is_symlink():
        raise ValueError("GPU hardware evidence directory is unavailable")
    measurements = prediction["measurements"]
    names = [measurement["name"] for measurement in measurements]
    stray = sorted(
        path.name
        for path in evidence_dir.glob("*.report")
        if path.name[: -len(".report")] not in names
    )
    if stray:
        raise ValueError(
            f"SNP GPU evidence carries reports of no predicted measurement: {stray}"
        )
    policy = prediction["launch_contract"]["policy"]
    descriptors: list[dict[str, str]] = []
    for measurement in measurements:
        name = measurement["name"]
        report_path = evidence_dir / f"{name}.report"
        if not report_path.is_file() or report_path.is_symlink():
            raise ValueError(
                f"GPU hardware evidence file is unavailable: {report_path}"
            )
        report = await verify_snp_report_evidence(
            report_path, processor_model=prediction["processor_model"]
        )
        if report.measurement != measurement["values"]["measurement"]:
            raise ValueError(f"SNP report does not match offline prediction for {name}")
        if report.vmpl != 0:
            raise ValueError(f"SNP report for {name} is not a VMPL 0 report")
        if report.policy != policy:
            raise ValueError(
                f"SNP report policy for {name} differs from the launch contract"
            )
        descriptors.append(
            {"measurement_name": name, "report_sha256": sha256_file(report_path)}
        )
    return descriptors


def verify_gpu_snp_hardware_evidence_sync(
    prediction: dict[str, Any],
    evidence_dir: Path,
) -> list[dict[str, str]]:
    return asyncio.run(verify_gpu_snp_hardware_evidence(prediction, evidence_dir))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction", required=True, type=Path)
    parser.add_argument("--evidence-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--tee-type",
        choices=("tdx", "sev-snp"),
        default="tdx",
        help="sev-snp: verify <name>.report SNP reports instead of quotes and CCEL",
    )
    args = parser.parse_args()
    try:
        prediction = json.loads(args.prediction.read_text(encoding="ascii"))
        if (
            not isinstance(prediction, dict)
            or not isinstance(prediction.get("measurements"), list)
            or prediction.get("hardware_evidence") != []
        ):
            raise ValueError("prediction is not an unverified GPU predictor output")
        if args.tee_type == "sev-snp":
            if prediction.get("schema_version") != 5:
                raise ValueError(
                    "SEV-SNP evidence requires the schema-version 5 prediction"
                )
            descriptors = verify_gpu_snp_hardware_evidence_sync(
                prediction, args.evidence_dir
            )
        else:
            descriptors = verify_gpu_hardware_evidence_sync(
                prediction,
                args.evidence_dir,
                write_replays=True,
            )
        _write_atomic(
            args.output,
            _canonical_bytes(
                {
                    "schema": "chutes.gpu-hardware-verification",
                    "version": 1,
                    "prediction_sha256": sha256_file(args.prediction),
                    "hardware_evidence": descriptors,
                }
            ),
        )
    except (OSError, ValueError, RuntimeError) as exc:
        # RuntimeError: the verifier could not decide (unaudited dcap-qvl, stale or unreachable
        # collateral); a clean refusal, never a verdict.
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
