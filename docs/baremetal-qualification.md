# Bare-metal hardware qualification

A bare-metal CPU release (SEV-SNP or TDX, chute and storage roles) is hardware-qualified when every
measurement row of its signed provenance has been captured from real boots on a host and bundled,
per role, with the evidence. This page describes the capture, the bundle and what a qualified row
proves.

## Tools

| Tool | Does |
|---|---|
| `guest-tools/scripts/baremetal-capture-measurements.py` | one capture of a booted capture guest: the quote or report must close over the signed provenance row; the evidence is signed by the capture signer |
| `guest-tools/scripts/qualification-bundle.py` | `produce`: one role's `chutes.qualification-bundle.v1` from the signed captures, each row signed by the capture signer; `verify`: re-checks the provenance-key-signed bundle against the kept evidence |

Neither tool starts a VM, signs with the provenance key or contacts the Chutes validator. The
capture guests are booted on an L0 host (the Chutes host image) with the production launch of the
row's shape; that host tooling is not in this repository.

## Inputs

- The release's signed provenance for both roles and the provenance public key.
- The receipt of the release already active with the same image bytes (the bootstrap release). Its
  `expected_measurements` are the pin values each row binds.
- The capture signer's key and public key. The Chutes validator accepts captures only from
  registered capture-signer keys; a copy of that registry (`capture-signers.json`) lets the
  producer refuse an unregistered key before it signs anything.
- `cosign`, and a Python with chutes-attest's dependencies, including the pinned `dcap-qvl` 0.5.3.

## Procedure

Per host and per role (chute, then storage):

1. **Capture.** Boot every row's shape at least three times and capture each boot (three is the
   default floor; `produce` and `verify` take `--minimum-samples N`, 1 to 9, to require N
   distinct boots per row instead). Each sample is
   kept as `captures/<role>/<measurement>/s<k>/{evidence.json,evidence.sig,measurements.json}`;
   `evidence.json` keeps the raw quote and CCEL (TDX) or report (SEV-SNP) and the collateral the
   sample was verified under. Keep the whole directory: `verify` re-checks it. One capture, with
   `D=captures/chute/<measurement>/s<k>`:

   ```bash
   guest-tools/scripts/baremetal-capture-measurements.py --host <capture guest address> \
     --tee-type tdx --rc false --measurement-name <the provenance row's name> \
     --provenance P --provenance-signature P.sig --public-key provenance.pub \
     --signing-key <capture signer key> --measurements-output $D/measurements.json \
     --evidence-output $D/evidence.json --signature-output $D/evidence.sig
   ```

   An SEV-SNP capture adds `--processor-model`, `--snp-policy`, `--min-tcb` and `--expected-vmpl`.
   [measurements.md](measurements.md#pins) describes what the capture
   checks.

2. **Produce the bundle.** This re-verifies every capture offline and signs each row with the capture
   signer.

   ```bash
   guest-tools/scripts/qualification-bundle.py produce --provenance P --provenance-signature P.sig \
     --public-key provenance.pub --capture-public-key capture-signer.pub \
     --capture-signers capture-signers.json \
     --receipt bootstrap-receipt.json --signing-key <capture signer key> \
     $(for d in captures/chute/*/s*; do echo --evidence $d/evidence.json --evidence-signature $d/evidence.sig; done) \
     --output chute.qualification.json
   ```

   Beside the bundle it writes `chute.qualification.json.evidence.json`
   (`chutes.qualification-evidence.v1`): every sample's evidence and signature digest.

3. **Sign the bundle with the provenance key.** The provenance key's holder does this:

   ```bash
   cosign sign-blob --yes --tlog-upload=false --key <provenance key> \
     --output-signature chute.qualification.json.sig chute.qualification.json
   ```

4. **Verify** the signed bundle against the same inputs and the kept evidence:

   ```bash
   guest-tools/scripts/qualification-bundle.py verify --provenance P --provenance-signature P.sig \
     --public-key provenance.pub --capture-public-key capture-signer.pub \
     --capture-signers capture-signers.json --receipt bootstrap-receipt.json \
     $(for d in captures/chute/*/s*; do echo --evidence $d/evidence.json --evidence-signature $d/evidence.sig; done) \
     --bundle chute.qualification.json --bundle-signature chute.qualification.json.sig
   ```

   It reads the evidence manifest from `<bundle>.evidence.json` unless `--evidence-manifest` names it.
   Every sample is re-verified offline, the manifest must name exactly these samples, and each row must
   equal the one its earliest sample produces, with a capture signature that verifies.

5. **Publish.** The qualified release carries the same image bytes as the bootstrap release, with
   both roles' reproduction records and both signed bundles. A user checks it with chutes-attest's
   receipt mode, which requires hardware capture by default (`require_hardware_qualified`).

## Offline signatures

Every signature in this procedure is made (`cosign sign-blob --tlog-upload=false`) and checked
(`cosign verify-blob --insecure-ignore-tlog`) offline, by the tools, the provenance key's holder and
the Chutes validator; none is uploaded to a transparency log.

## What a row proves

- **Recomputing `collateral_sha256`.** `verify` recomputes it from the kept collateral; anyone holding
  the captures can do the same:
  - TDX: the SHA-256 of the canonical JSON text of the kept Intel collateral (dcap-qvl
    `QuoteCollateralV3`), plus a newline.
  - SEV-SNP: the SHA-256 of the canonical JSON, plus a newline, of
    `{"ark_sha256", "ask_sha256", "crl_sha256", "vcek_sha256"}`, each the SHA-256 of the kept DER.
- **Re-verification.** TDX: the quote under the kept collateral as at the capture time
  (`chutes_attest.tdx_verify.verify_tdx_quote_with_collateral`), its registers equal to the row, and the
  CCEL replay recomputed. SEV-SNP: the report under the kept VCEK, ASK, ARK and CRL
  (`chutes_attest.snp_verify.verify_snp_report_offline`).
- **Verifier identity.** TDX rows name `dcap-qvl` with version `0.5.3+chutes-attest.<version>`, and
  `.fallback` when chutes-attest's module-identity fallback (valid only for that pinned `dcap-qvl`)
  decided the verdict. SEV-SNP rows name `chutes-attest.snp_verify` with the chutes-attest package
  version. The validator and chutes-attest refuse any other tool for the TEE type.
- **The receipt input.** The producer takes the receipt as given; the validator recomputes every
  row's `measurement_values_sha256` from the pins it has loaded and refuses a row built from an
  edited receipt.
- **Distinct boots.** Samples must differ in nonce and TLS identity (the guest's TLS key is per
  boot, in tmpfs). The tools do not compare the SEV-SNP REPORT_ID across samples.
- **Client agreement.** chutes-attest checks a captured row as the validator does: its TEE type's
  evidence and verifier, the artifact's image, the expected values the receipt publishes, a signer
  that is never the provenance key and, given the capture-signer registry, the row's capture
  signature.
- **The capture guest.** A capture guest boots exactly what the host boots for a slot of the row's
  shape (device set, firmware, CPU, machine, memory, kernel, initrd, command line and drive
  options), so its TDX ACPI tables or SEV-SNP platform-table set are the production ones; only
  unmeasured details (the QEMU pidfile, serial log, process name, a host-only capture network and
  the MAC) differ. The row's measurements bind the kernel, initrd and command line (with its
  dm-verity root hash) that booted. An SEV-SNP row names vCPUs only, because the launch digest does
  not depend on memory; a TDX row names its profile's memory.
