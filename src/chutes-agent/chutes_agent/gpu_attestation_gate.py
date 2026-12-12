"""Generate and locally bind a pre-service TDX quote (or SEV-SNP report) to signed GPU claims.

The binding is local and unsigned: report_data must be ``claims_sha256 || serving-key SPKI
sha256`` (on TDX with the extended runtime RTMR3; on SEV-SNP at VMPL 0 with DEBUG clear). The quote
and document stay under ``/run/chutes-gpu`` and never leave the guest; the validator attests the
guest at registration under its own nonce.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import struct
import sys
import tempfile
from pathlib import Path
from typing import Any

from chutes_agent.gpu_boot_gate import measured_gpu_tee_type
from chutes_agent.gpu_claims import parse_exact_signed_gpu_claims
from chutes_agent.gpu_workload_claims import (
    SIGNED_WORKLOAD_CLAIMS_SCHEMA,
    parse_exact_signed_workload_gpu_claims,
)

from chutes_guest_services.providers.base import compute_cert_pubkey_hash
from chutes_guest_services.providers.snp import SnpQuoteProvider
from chutes_guest_services.providers.tdx import TdxQuoteProvider

RTMR3_PATH = Path("/sys/class/misc/tdx_guest/measurements/rtmr3:sha384")
LEGACY_SIGNED_CLAIMS_SCHEMA = "chutes.gpu-signed-launch-claims"
PRE_SERVICE_ATTESTATION_SCHEMA = "chutes.gpu-pre-service-attestation"
PRE_SERVICE_ATTESTATION_VERSION_V1 = 1
PRE_SERVICE_ATTESTATION_VERSION_V2 = 2
PRE_SERVICE_ATTESTATION_VERSION_V3 = 3
SOURCE_MANIFEST_PATH = Path("/etc/chutes-gpu/artifact-source.json")
# The raw SEV-SNP attestation report (AMD SEV-SNP ABI; the configfs-TSM outblob).
SNP_REPORT_BYTES = 1184
SNP_REPORT_VERSIONS = frozenset({2, 3, 5})
SNP_POLICY_DEBUG_BIT = 1 << 19


class GpuAttestationGateError(RuntimeError):
    pass


def bind_pre_service_quote(
    quote: bytes,
    *,
    nonce_sha256: str,
    cert_spki_sha256: str,
    runtime_rtmr3: bytes,
) -> dict[str, str]:
    """Locally bind a pre-service TDX quote: report_data and RTMR3 only (no signature check).
    The validator never receives the quote."""

    if (
        len(nonce_sha256) != 64
        or len(cert_spki_sha256) != 64
        or len(runtime_rtmr3) != 48
    ):
        raise GpuAttestationGateError("pre-service quote inputs are malformed")
    if len(quote) < 636:
        raise GpuAttestationGateError("pre-service TDX quote is truncated")
    version, _attestation_key_type, tee_type = struct.unpack_from("<HHI", quote, 0)
    if version != 4 or tee_type != 0x81:
        raise GpuAttestationGateError("pre-service evidence is not a TDX v4 quote")
    report = quote[48:632]
    report_rtmr3 = report[472:520]
    report_data = report[520:584]
    expected_report_data = bytes.fromhex(nonce_sha256 + cert_spki_sha256)
    if report_data != expected_report_data:
        raise GpuAttestationGateError(
            "pre-service TDX quote is not bound to signed claims and serving key"
        )
    if report_rtmr3 != runtime_rtmr3 or report_rtmr3 == bytes(48):
        raise GpuAttestationGateError(
            "pre-service TDX quote does not contain the extended runtime RTMR3"
        )
    return {
        "nonce_sha256": nonce_sha256,
        "cert_spki_sha256": cert_spki_sha256,
        "rtmr3": report_rtmr3.hex().upper(),
    }


def bind_pre_service_snp_report(
    report: bytes,
    *,
    nonce_sha256: str,
    cert_spki_sha256: str,
) -> dict[str, Any]:
    """Locally bind a pre-service SEV-SNP report: REPORT_DATA, VMPL 0 and DEBUG clear only (no
    signature check); the report never leaves the guest."""

    if len(nonce_sha256) != 64 or len(cert_spki_sha256) != 64:
        raise GpuAttestationGateError("pre-service report inputs are malformed")
    if len(report) != SNP_REPORT_BYTES:
        raise GpuAttestationGateError("pre-service SEV-SNP report is not 1184 bytes")
    version = struct.unpack_from("<I", report, 0x00)[0]
    policy = struct.unpack_from("<Q", report, 0x08)[0]
    vmpl = struct.unpack_from("<I", report, 0x30)[0]
    if version not in SNP_REPORT_VERSIONS:
        raise GpuAttestationGateError("pre-service evidence is not an SEV-SNP report")
    if report[0x50:0x90] != bytes.fromhex(nonce_sha256 + cert_spki_sha256):
        raise GpuAttestationGateError(
            "pre-service SEV-SNP report is not bound to signed claims and serving key"
        )
    if vmpl != 0:
        raise GpuAttestationGateError(
            "pre-service SEV-SNP report is not a VMPL 0 report"
        )
    if policy & SNP_POLICY_DEBUG_BIT:
        raise GpuAttestationGateError(
            "pre-service SEV-SNP guest policy allows debugging"
        )
    return {
        "nonce_sha256": nonce_sha256,
        "cert_spki_sha256": cert_spki_sha256,
        "snp": {
            "measurement": report[0x90:0xC0].hex().upper(),
            "policy": policy,
            "vmpl": vmpl,
        },
    }


def resolve_gpu_tee_type(
    source_manifest: Path = SOURCE_MANIFEST_PATH, *, device_root: Path = Path("/")
) -> str:
    """The measured source manifest's TEE, which must be the guest device node's."""

    try:
        return measured_gpu_tee_type(source_manifest, device_root=device_root)
    except (OSError, ValueError, RuntimeError) as exc:
        raise GpuAttestationGateError(f"GPU guest TEE is unresolved: {exc}") from exc


def _atomic_write(path: Path, payload: bytes, mode: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        os.fchmod(descriptor, mode)
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


def parse_attestation_lineage(document: Any) -> tuple[str, dict[str, Any]]:
    """(nonce, lineage) of the verified envelope: version 1 with ``reservation_id`` for V1 envelopes,
    version 2 with ``lease_id``/``lease_generation`` for workload envelopes; other schemas fail."""

    schema = document.get("schema") if isinstance(document, dict) else None
    if schema == SIGNED_WORKLOAD_CLAIMS_SCHEMA:
        try:
            workload_envelope = parse_exact_signed_workload_gpu_claims(document)
        except ValueError as exc:
            raise GpuAttestationGateError(
                "verified signed GPU claims are unavailable"
            ) from exc
        return workload_envelope.claims_sha256, {
            "version": PRE_SERVICE_ATTESTATION_VERSION_V2,
            "lease_id": workload_envelope.claims.lease_id,
            "lease_generation": workload_envelope.claims.lease_generation,
        }
    if schema == LEGACY_SIGNED_CLAIMS_SCHEMA:
        try:
            envelope = parse_exact_signed_gpu_claims(document)
        except ValueError as exc:
            raise GpuAttestationGateError(
                "verified signed GPU claims are unavailable"
            ) from exc
        return envelope.claims_sha256, {
            "version": PRE_SERVICE_ATTESTATION_VERSION_V1,
            "reservation_id": envelope.claims.reservation_id,
        }
    raise GpuAttestationGateError("verified GPU launch state schema is unknown")


async def generate_and_verify(
    *,
    verified_state: Path,
    cert_path: Path,
    rtmr3_path: Path,
    quote_output: Path,
    result_output: Path,
    tee_type: str = "tdx",
) -> None:
    try:
        document = json.loads(verified_state.read_text(encoding="ascii"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise GpuAttestationGateError(
            "verified signed GPU claims are unavailable"
        ) from exc
    nonce, lineage = parse_attestation_lineage(document)
    cert_hash = compute_cert_pubkey_hash(str(cert_path)).lower()
    if tee_type == "sev-snp":
        # The V1 allocation-group lineage is TDX only; the SNP binding is document v3.
        if lineage.get("version") != PRE_SERVICE_ATTESTATION_VERSION_V2:
            raise GpuAttestationGateError("the V1 GPU claims lineage is TDX-only")
        report = await SnpQuoteProvider().get_quote(nonce, cert_path=str(cert_path))
        snp_result = bind_pre_service_snp_report(
            report, nonce_sha256=nonce, cert_spki_sha256=cert_hash
        )
        lineage = {**lineage, "version": PRE_SERVICE_ATTESTATION_VERSION_V3}
        _atomic_write(quote_output, report, 0o600)
        _atomic_write(
            result_output,
            json.dumps(
                {
                    "schema": PRE_SERVICE_ATTESTATION_SCHEMA,
                    **lineage,
                    **snp_result,
                },
                ensure_ascii=True,
                allow_nan=False,
                separators=(",", ":"),
                sort_keys=True,
            ).encode("ascii")
            + b"\n",
            0o600,
        )
        return
    if tee_type != "tdx":
        raise GpuAttestationGateError(f"unsupported GPU guest TEE {tee_type!r}")
    try:
        runtime_rtmr3 = rtmr3_path.read_bytes()
    except OSError as exc:
        raise GpuAttestationGateError("runtime RTMR3 is unavailable") from exc
    quote = await TdxQuoteProvider().get_quote(nonce, cert_path=str(cert_path))
    result = bind_pre_service_quote(
        quote,
        nonce_sha256=nonce,
        cert_spki_sha256=cert_hash,
        runtime_rtmr3=runtime_rtmr3,
    )
    _atomic_write(quote_output, quote, 0o600)
    _atomic_write(
        result_output,
        json.dumps(
            {
                "schema": PRE_SERVICE_ATTESTATION_SCHEMA,
                **lineage,
                **result,
            },
            ensure_ascii=True,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("ascii")
        + b"\n",
        0o600,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verified-state",
        type=Path,
        default=Path("/run/chutes-gpu/verified-claims.json"),
    )
    parser.add_argument(
        "--cert",
        type=Path,
        default=Path("/etc/attestation-service/certs/server.crt"),
    )
    parser.add_argument("--rtmr3", type=Path, default=RTMR3_PATH)
    parser.add_argument(
        "--quote-output",
        type=Path,
        default=Path("/run/chutes-gpu/pre-service-quote.bin"),
    )
    parser.add_argument(
        "--result-output",
        type=Path,
        default=Path("/run/chutes-gpu/pre-service-attestation.json"),
    )
    parser.add_argument("--source-manifest", type=Path, default=SOURCE_MANIFEST_PATH)
    args = parser.parse_args(argv)
    try:
        asyncio.run(
            generate_and_verify(
                verified_state=args.verified_state,
                cert_path=args.cert,
                rtmr3_path=args.rtmr3,
                quote_output=args.quote_output,
                result_output=args.result_output,
                tee_type=resolve_gpu_tee_type(args.source_manifest),
            )
        )
    except (GpuAttestationGateError, OSError, ValueError) as exc:
        print(f"GPU attestation gate failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
