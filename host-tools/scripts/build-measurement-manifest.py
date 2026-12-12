#!/usr/bin/env python3
"""build-measurement-manifest.py - assemble and (optionally) sign the expected-measurements
manifest that a user verifies with `chutes-attest`.

For a TDX image (--tee-type tdx, the default) the manifest pins MRTD + RTMR0-3 of one build:

  - RTMR3 comes from the offline predictor (rtmr3-predict.py, written next to the image as
    <image>.rtmr3 by the dm-verity role) -- bound to this exact build artifact.
  - MRTD + RTMR0-2 come from `tdx-measure` on bare-metal. On GCP, MRTD is the value Google
    endorses for its firmware build, RTMR1-2 are predicted from the sealed disk
    (gcp-predict-measurements.py), and RTMR0 depends on the machine shape and firmware build
    (docs/gcp-images.md#prediction). --firmware-reference records the source for audit.

For a SEV-SNP image (--tee-type sev-snp) it pins the launch measurement (--snp-measurement, from
snp-measure.py), the guest policy, the processor model, the minimum TCB and the expected VMPL; on
GCP also the vTPM PCRs 4, 7, 8 and 9 (--vtpm-pcr) and the AK security flags.

Signing is cosign keyless (sigstore): a short-lived Fulcio cert and an entry in the public Rekor
log. The signature shows which identity signed; the values are the signer's statement, which a
rebuild from this repository checks.

The JSON schema matches chutes_attest.manifest.MeasurementManifest, so the output is consumed
directly by `chutes-attest verify --manifest <out> [--manifest-bundle <out>.cosign.bundle ...]`.

Usage:
  build-measurement-manifest.py --image chutes-cpu-tee --image-version <version> --provider gcp \
    --mrtd <hex> --rtmr0 <hex> --rtmr1 <hex> --rtmr2 <hex> --rtmr3-file image.rtmr3 \
    --firmware-reference gcp-confidential-vm-firmware --out measurements.json [--sign]
"""

import argparse
import json
import shlex
import shutil
import subprocess  # nosec B404 - invokes the trusted cosign binary with fixed args
import sys
from pathlib import Path

_MEASUREMENT_HEX_LEN = 96  # 48 bytes (SHA-384) as hex
# GCP SEV-SNP vTPM image identity: PCR4 (shim, GRUB), PCR7 (Secure Boot state), PCR8 (GRUB
# commands, cmdline with verity.roothash), PCR9 (kernel, initrd). The validator requires this set.
GCP_SNP_VTPM_PCR_SET = ("4", "7", "8", "9")
# A GCP TDX manifest may pin the validator's identity-token key ids (sha256 of the ES256 SPKI DER);
# grammar: chutes_attest.model_a_identity.validate_identity_key_ids.
_IDENTITY_KEY_ID_HEX_LEN = 64
_MAX_IDENTITY_KEY_IDS = 8
# Such a manifest also carries this mr_owner_binding marker, so an older verifier refuses it
# instead of ignoring the key ids.
_MR_OWNER_BINDING = "model-a-identity"


def _normalize(value: str) -> str:
    return value.strip().upper()


def _validate_measurement(name: str, value: str) -> None:
    if len(value) != _MEASUREMENT_HEX_LEN or any(
        c not in "0123456789ABCDEF" for c in value
    ):
        raise ValueError(
            f"{name} must be {_MEASUREMENT_HEX_LEN} hex chars (48 bytes); got {len(value)!r}"
        )


def _is_snp(tee_type: str) -> bool:
    return tee_type in ("sev-snp", "snp", "amd-snp")


def build_manifest(args: argparse.Namespace) -> dict:
    base = {
        "schema_version": 1,
        "image": args.image,
        "image_version": args.image_version,
        "provider": args.provider,
        "tee_type": "sev-snp" if _is_snp(args.tee_type) else "tdx",
        "description": args.description,
        "firmware_reference": args.firmware_reference,
    }
    identity_key_ids = _parse_identity_key_ids(args)
    if _is_snp(args.tee_type):
        if identity_key_ids:
            raise ValueError(
                "--gcp-tdx-identity-key-id is valid only with --provider gcp --tee-type tdx"
            )
        return {**base, "snp": _build_snp_measurement(args)}

    missing = [n for n in ("mrtd", "rtmr0", "rtmr1", "rtmr2") if not getattr(args, n)]
    if missing or not (args.rtmr3 or args.rtmr3_file):
        raise ValueError(
            "--tee-type tdx requires --mrtd/--rtmr0/--rtmr1/--rtmr2 and (--rtmr3 or --rtmr3-file); "
            f"missing: {missing or ['rtmr3']}"
        )
    rtmr3 = args.rtmr3 if args.rtmr3 else Path(args.rtmr3_file).read_text().strip()
    measurements = {
        "mrtd": _normalize(args.mrtd),
        "rtmr0": _normalize(args.rtmr0),
        "rtmr1": _normalize(args.rtmr1),
        "rtmr2": _normalize(args.rtmr2),
        "rtmr3": _normalize(rtmr3),
    }
    for name, value in measurements.items():
        _validate_measurement(name, value)
    if identity_key_ids:
        if args.provider != "gcp":
            raise ValueError(
                "--gcp-tdx-identity-key-id is valid only with --provider gcp --tee-type tdx"
            )
        return {
            **base,
            "measurements": {
                **measurements,
                "td_identity": {"mr_owner_binding": _MR_OWNER_BINDING},
            },
            "gcp_tdx": {"identity_key_ids": identity_key_ids},
        }
    return {**base, "measurements": measurements}


def _parse_identity_key_ids(args: argparse.Namespace) -> list:
    """Parse repeated --gcp-tdx-identity-key-id HEX64 (lower-cased, distinct, at most 8)."""
    key_ids: list[str] = []
    for value in getattr(args, "gcp_tdx_identity_key_id", None) or []:
        key_id = value.strip().lower()
        if len(key_id) != _IDENTITY_KEY_ID_HEX_LEN or any(
            c not in "0123456789abcdef" for c in key_id
        ):
            raise ValueError(
                "--gcp-tdx-identity-key-id must be 64 hex chars (the sha256 of the launch "
                f"key's SPKI DER); got {len(key_id)!r} chars"
            )
        if key_id in key_ids:
            raise ValueError("--gcp-tdx-identity-key-id names a key id more than once")
        key_ids.append(key_id)
    if len(key_ids) > _MAX_IDENTITY_KEY_IDS:
        raise ValueError(
            f"--gcp-tdx-identity-key-id accepts at most {_MAX_IDENTITY_KEY_IDS} key ids"
        )
    return key_ids


def _parse_vtpm_pcrs(args: argparse.Namespace) -> dict:
    """Parse repeated --vtpm-pcr IDX=HEX64 pairs into {index(str): sha256 hex}."""
    pcrs: dict[str, str] = {}
    for pair in args.vtpm_pcr or []:
        idx, sep, value = pair.partition("=")
        value = _normalize(value)
        if (
            not sep
            or not idx.strip().isdigit()
            or len(value) != 64
            or any(c not in "0123456789ABCDEF" for c in value)
        ):
            raise ValueError(
                f"--vtpm-pcr must be IDX=HEX64 (sha256), e.g. 8=<64 hex chars>; got {pair!r}"
            )
        if idx.strip() in pcrs:
            raise ValueError(f"--vtpm-pcr names PCR {idx.strip()} more than once")
        pcrs[idx.strip()] = value
    return pcrs


def _parse_vtpm_security_flags(args: argparse.Namespace) -> dict:
    """Parse repeated --vtpm-security-flag TAG=BOOL pairs without naming undocumented tags."""
    flags: dict[str, bool] = {}
    for pair in args.vtpm_security_flag or []:
        tag, sep, raw_value = pair.partition("=")
        tag = tag.strip()
        normalized_value = raw_value.strip().lower()
        if (
            not sep
            or tag not in {"2", "3", "4", "5"}
            or normalized_value not in {"true", "false"}
            or tag in flags
        ):
            raise ValueError(
                "--vtpm-security-flag must provide each tag 2, 3, 4, and 5 exactly once "
                "as TAG=true|false"
            )
        flags[tag] = normalized_value == "true"
    if flags and set(flags) != {"2", "3", "4", "5"}:
        raise ValueError(
            "--vtpm-security-flag must provide exactly tags 2, 3, 4, and 5"
        )
    return flags


def _build_snp_measurement(args: argparse.Namespace) -> dict:
    """Assemble the AMD SEV-SNP measurement block (launch digest, policy, min-TCB).

    On GCP the launch digest covers only Google firmware, so the vTPM PCRs 4/7/8/9 are required:
    PCR8/9 identify the image, and PCR4/7 stop a replaced bootloader replaying them.
    """
    if not args.snp_measurement:
        raise ValueError(
            "--snp-measurement is required for --tee-type sev-snp (compute it with snp-measure.py)"
        )
    measurement = _normalize(args.snp_measurement)
    _validate_measurement("snp measurement", measurement)
    min_tcb = {
        "bootloader": args.min_tcb_bootloader,
        "tee": args.min_tcb_tee,
        "snp": args.min_tcb_snp,
        "microcode": args.min_tcb_microcode,
    }
    # Turin carries five TCB components (fmc first), other models four
    # (chutes_attest.snp_policy.tcb_components).
    if args.processor_model == "Turin":
        min_tcb = {"fmc": args.min_tcb_fmc, **min_tcb}
    elif args.min_tcb_fmc is not None:
        raise ValueError("--min-tcb-fmc is Turin-only (family 19h has no FMC SPL)")
    if any(
        not isinstance(value, int) or isinstance(value, bool) or not 0 <= value <= 255
        for value in min_tcb.values()
    ):
        raise ValueError(
            "all four --min-tcb-{bootloader,tee,snp,microcode} values (plus --min-tcb-fmc "
            "for Turin) are required as integers in 0..255"
        )
    if (
        not isinstance(args.expected_vmpl, int)
        or isinstance(args.expected_vmpl, bool)
        or args.expected_vmpl not in range(4)
    ):
        raise ValueError("--expected-vmpl is required as an integer in 0..3")
    vtpm_pcrs = _parse_vtpm_pcrs(args)
    vtpm_security_flags = _parse_vtpm_security_flags(args)
    if args.provider == "gcp" and set(vtpm_pcrs) != set(GCP_SNP_VTPM_PCR_SET):
        missing = [index for index in GCP_SNP_VTPM_PCR_SET if index not in vtpm_pcrs]
        unknown = sorted(set(vtpm_pcrs) - set(GCP_SNP_VTPM_PCR_SET), key=int)
        raise ValueError(
            "--provider gcp with --tee-type sev-snp requires exactly --vtpm-pcr 4, 7, 8 and 9 "
            f"(missing PCR {', '.join(missing) or 'none'}; unknown PCR "
            f"{', '.join(unknown) or 'none'}): the GCP SNP measurement attests only Google "
            "firmware, so image identity must be pinned via the GCE vTPM PCRs PCR4 (boot "
            "applications), PCR7 (Secure Boot state), PCR8 (cmdline) and PCR9 (kernel/initrd)."
        )
    if args.provider == "gcp" and not vtpm_security_flags:
        raise ValueError(
            "--provider gcp with --tee-type sev-snp requires "
            "--vtpm-security-flag for exactly tags 2, 3, 4, and 5"
        )
    if args.provider != "gcp" and vtpm_pcrs:
        raise ValueError(
            "--vtpm-pcr is GCP-only (bare-metal SNP binds image identity in the launch "
            "measurement itself via direct-kernel-boot kernel-hashes)."
        )
    if args.provider != "gcp" and vtpm_security_flags:
        raise ValueError("--vtpm-security-flag is GCP-only")
    snp = {
        "measurement": measurement,
        "policy": int(str(args.snp_policy), 0),
        "processor_model": args.processor_model,
        "min_tcb": min_tcb,
        "expected_vmpl": args.expected_vmpl,
    }
    if vtpm_pcrs:
        snp["vtpm_pcrs"] = vtpm_pcrs
        snp["vtpm_security_flags"] = vtpm_security_flags
    if args.id_key_digest:
        id_key_digest = _normalize(args.id_key_digest)
        _validate_measurement("id_key_digest", id_key_digest)
        snp["id_key_digest"] = id_key_digest
    return snp


def sign_manifest(out: Path) -> Path:
    cosign = shutil.which("cosign")
    if not cosign:
        raise RuntimeError(
            "cosign not found on PATH; install cosign to sign the manifest "
            "(https://docs.sigstore.dev/cosign/installation)"
        )
    bundle = out.with_name(out.name + ".cosign.bundle")
    # cosign runs the OIDC flow (interactive or an ambient CI token).
    cmd = [cosign, "sign-blob", "--yes", "--bundle", str(bundle), str(out)]
    proc = subprocess.run(cmd)  # nosec B603 - fixed argv, no shell
    if proc.returncode != 0:
        raise RuntimeError("cosign sign-blob failed")
    return bundle


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--image", required=True, help="Image family/name, e.g. chutes-cpu-tee."
    )
    parser.add_argument(
        "--image-version", required=True, help="Image version (the build's vm_version)."
    )
    parser.add_argument("--provider", required=True, choices=["gcp", "bare-metal"])
    parser.add_argument(
        "--tee-type",
        default="tdx",
        choices=["tdx", "sev-snp"],
        help="TEE type (default tdx).",
    )
    parser.add_argument("--description", default=None)
    parser.add_argument(
        "--firmware-reference",
        default=None,
        help="Where MRTD/RTMR0 come from (e.g. gcp-confidential-vm-firmware) for audit.",
    )
    # Required only for --tee-type tdx.
    parser.add_argument("--mrtd")
    parser.add_argument("--rtmr0")
    parser.add_argument("--rtmr1")
    parser.add_argument("--rtmr2")
    parser.add_argument("--rtmr3", help="RTMR3 hex.")
    parser.add_argument(
        "--rtmr3-file", help="Path to the <image>.rtmr3 file from rtmr3-predict."
    )
    # Required only for --tee-type sev-snp.
    parser.add_argument(
        "--snp-measurement", help="SNP launch measurement (96 hex) from snp-measure.py."
    )
    parser.add_argument(
        "--snp-policy", default="0x30000", help="SNP guest policy (DEBUG must be off)."
    )
    parser.add_argument(
        "--processor-model", default="Genoa", help="AMD model: Genoa|Milan|Siena|Turin."
    )
    parser.add_argument("--min-tcb-bootloader", type=int, default=None)
    parser.add_argument("--min-tcb-tee", type=int, default=None)
    parser.add_argument("--min-tcb-snp", type=int, default=None)
    parser.add_argument("--min-tcb-microcode", type=int, default=None)
    parser.add_argument(
        "--min-tcb-fmc", type=int, default=None, help="Turin only: the FMC SPL floor."
    )
    parser.add_argument(
        "--expected-vmpl",
        type=int,
        default=None,
        help="Observed SNP report VMPL (required, integer 0..3).",
    )
    parser.add_argument(
        "--id-key-digest", default=None, help="Optional owner id-block digest (96 hex)."
    )
    parser.add_argument(
        "--vtpm-pcr",
        action="append",
        default=[],
        metavar="IDX=HEX64",
        help=(
            "Pinned GCE vTPM PCR (repeatable), e.g. --vtpm-pcr 8=<sha256>. --tee-type sev-snp "
            "--provider gcp REQUIRES exactly PCR4, PCR7, PCR8 and PCR9 (GCP SNP image identity: "
            "boot applications, Secure Boot state, cmdline, kernel/initrd); GCP-only."
        ),
    )
    parser.add_argument(
        "--vtpm-security-flag",
        action="append",
        default=[],
        metavar="TAG=BOOL",
        help=(
            "Expected signed GCE AK flag value (repeat for exactly numeric tags 2, 3, 4, and 5), "
            "e.g. --vtpm-security-flag 2=true. REQUIRED for GCP SNP; GCP-only."
        ),
    )
    parser.add_argument(
        "--gcp-tdx-identity-key-id",
        action="append",
        default=[],
        metavar="HEX64",
        help=(
            "GCP TDX only (repeatable, at most 8): a validator launch key id (sha256 of its "
            "SPKI DER) anchoring the validator-signed Model A (GCP) identity token. A manifest naming "
            "key ids admits the instance's non-zero MROWNER only when such a token, bound to the "
            "attested TLS key, binds it; it also carries "
            "measurements.td_identity.mr_owner_binding, so a verifier that does not know that "
            "marker refuses the manifest."
        ),
    )
    parser.add_argument("--out", required=True, help="Output manifest path (JSON).")
    parser.add_argument(
        "--sign",
        action="store_true",
        help="cosign keyless sign-blob -> rekor; writes <out>.cosign.bundle.",
    )
    args = parser.parse_args(argv[1:])

    try:
        manifest = build_manifest(args)
    except (ValueError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    out = Path(args.out)
    # Sorted keys: the same inputs yield byte-identical manifests.
    out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"wrote manifest: {out}")

    if args.sign:
        try:
            bundle = sign_manifest(out)
        except RuntimeError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        # Each file name is one shell word in the printed recipe.
        print(
            f"signed: {bundle}\n"
            "publish the manifest + bundle; users verify with:\n"
            f"  chutes-attest verify --host <ip> --manifest {shlex.quote(out.name)} "
            f"--manifest-bundle {shlex.quote(bundle.name)} --manifest-identity <id> "
            "--manifest-oidc-issuer <issuer>"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
