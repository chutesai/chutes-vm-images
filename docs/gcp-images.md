# GCP images

The GCP inventories (`inventory.tdx-gcp.yml`, `inventory.snp-gcp.yml`) build Confidential VM images
that disk-boot through Google's firmware and their own GRUB. Their prepare phase runs no TDX matrix
or SEV-SNP launch-digest play: it predicts the image's registers from the sealed disk
(`gcp-predict-measurements.py`) and prepares unsigned provenance from that prediction.
[gcp-platform-profiles/](../guest-tools/gcp-platform-profiles/README.md) holds the machine-type profiles and the
UEFI-defaults eras the prediction uses.

## Firmware index

`gce_firmware_index_path` names the firmware index, a `chutes.gce-firmware-index.v1` document
listing Google-endorsed GCE firmware builds (per build: `uefi_sha384`, endorsement digest, SVN,
SEV-SNP launch measurements per vCPU count, TDX MRTDs, `cfv_sha384`). Its values come from Google's
signed launch endorsements ([google/gce-tcb-verifier](https://github.com/google/gce-tcb-verifier);
`src/chutes-attest/chutes_attest/gce_endorsement.py` verifies one). No build tool in this repository
writes the index (`tests/fixtures/owner_vm_pd2/gce-firmware-index-624ac419.json` is a one-build
example): the prediction takes it as given and records its digest, and the Chutes validator verifies
the endorsements it names.

## Prediction

GCP TDX image identity is MRTD, RTMR0, RTMR1, RTMR2 and RTMR3 bound to the signed image provenance.
The build predicts RTMR1-3 from the sealed disk, and RTMR0 per machine shape as a signed template
(the shape's platform profile in `gcp-platform-profiles/`, the UEFI-defaults era and the image's
`dbx`). RTMR0 also depends on the firmware build, so it is checked by derivation ([Render](#render)).

GCP SEV-SNP images bind image identity through Google's vTPM. The build predicts PCR4 (shim, GRUB),
PCR7 (Secure Boot state, the era's PK, KEK and db, and the image's `dbx`), PCR8 (GRUB commands and
the kernel command line with `verity.roothash`) and PCR9 (kernel, initrd) from the sealed disk and
signs them into provenance. The launch measurement is Google's firmware. Under an `endorsed` pin the
validator admits it when Google endorses it for the pin's vCPU count at or above the SVN floor; under
an `exact` pin only as its reference build. PCR0 is checked against GCE's firmware statement
(`gce-pcr0-v1`) for that build's SVN; PCR1-3, 5 and 6 are not compared. The capture refuses an
instance with Secure Boot off unless `--allow-secure-boot-off` is passed.

GCP image provenance is never generated from a capture (`--captured-measurements` is refused with
`--provider gcp`). The prepare phase writes it from the prediction and the firmware index
(`guest-image-provenance.py --prepare-only --provider gcp --predicted-gcp-measurements
<V>.gcp-prediction.json --gce-firmware-index <index>`), embedding the build's own
`<V>.build-identity.json`, and the two-builder reproduction signs it
([reproducible-releases.md](reproducible-releases.md)).

## Capture

`guest-tools/scripts/gcp-capture-measurements.py` cross-checks a live GCP Confidential VM against the
release's signed image provenance and the build's prediction (`--provenance`,
`--provenance-signature`, `--public-key`, `--prediction`; the prediction's sha256 must be the
provenance's `gcp_prediction_sha256`): its exact `gcloud compute instances describe --format=json`
identity, the fresh nonce/TLS channel binding and the provider hardware evidence. A capture defines
no value: its sample's measurement is the signed provenance row, and what it observed is recorded
beside it (`gcp_observed`).

- TDX: DCAP, raw quote agreement, CCEL replay for boot RTMR0-2 (CCEL RTMR3 still zero), the replayed
  RTMR1/RTMR2 event lists against the prediction's, RTMR0 against the row's signed template at the
  CCEL's own CFV event, and the separately extended offline RTMR3 artifact. QEMU `fw_cfg` platform
  files are kept when GCP exposes them but are not required.
- SEV-SNP: the AMD chain and current revocation state, the Google AK chain, signed instance
  identity, security flags, the vTPM quote and its event log (`/vtpm/event-log`). The log's SHA-256
  replay must equal every quoted PCR0-PCR9, its PCR4/PCR7/PCR8/PCR9 event lists the prediction's,
  and its PCR0 events GCE's firmware statement.

The capture checks only the provider expectations passed as `--expected-*`; it does not load a
release policy's network, subnetwork, tag, CPU-platform and vTPM profile.

For each cold boot, save a new instance description and run the capture. The identity arguments are
repeated so that a stale description, another instance, another address or an address of the
other kind fails. A TDX
chute capture in the internal-address form (the instance has no external address, `--host` and
`--expected-internal-ip` are its one `networkIP`, and the capture runs from a host on the instance's
VPC network; use `--role storage` and the storage image inputs for ChuteFS):

```bash
python3 guest-tools/scripts/gcp-capture-measurements.py \
  --host "$INTERNAL_IP" --tee-type tdx --role chute \
  --version "$VERSION" --vcpus 4 --image-sha256 "$IMAGE_SHA256" --rc false \
  --provenance "$PROVENANCE" --provenance-signature "$PROVENANCE.sig" \
  --public-key "$RELEASE_PUBLIC_KEY" --prediction "$PREDICTION" \
  --expected-runtime-rtmr3-file "$RTMR3_FILE" \
  --instance-description "$INSTANCE_JSON" \
  --expected-project-id "$PROJECT_ID" --expected-zone "$ZONE" \
  --expected-instance-name "$INSTANCE" --expected-instance-id "$INSTANCE_ID" \
  --expected-machine-type c3-standard-4 --expected-internal-ip "$INTERNAL_IP" \
  --measurements-output "$SAMPLE/measurements.json" \
  --evidence-output "$SAMPLE/evidence.json" \
  --signature-output "$SAMPLE/evidence.sig" \
  --signing-key "$CAPTURE_SIGNING_KEY"
```

For GCP SEV-SNP use `--tee-type sev-snp`, `--vcpus 2`, `--expected-machine-type n2d-standard-2`, and
supply the measured release policy: `--processor-model Milan`, `--snp-policy`, `--min-tcb`,
`--expected-vmpl`, optional `--id-key-digest`, and exactly one `--vtpm-security-flag TAG=true|false`
for each tag 2, 3, 4 and 5. The capture-signed values must be the approved policy for that image. A
row whose signed values carry `snp_platform_policy` supplies the processor model, policy, VMPL and
TCB floor itself: the live report is checked against them, and a flag that differs is refused.

The external-address form is the same command with `--host "$EXTERNAL_IP"` and
`--expected-external-ip "$EXTERNAL_IP"` (the instance's one external address); passing both address
flags, or neither, is refused before any connection.

## Render

The renderer admits an RTMR0 only through the signed index: it takes `--prediction` and
`--gce-firmware-index`. It admits a sample of an `endorsed` row on any endorsed build at or above
the row's SVN floor whose CFV and template give the observed RTMR0, and a sample of an `exact` row
only on its reference build with its literal RTMR0. Each pin's description records its sampled
placements and builds.

GCP SEV-SNP pins the vTPM PCR4/7/8/9 predicted at build time and the four security flags of Google's
AK extension (ASN.1 tags 2-5) as the first capture observed them; samples of one pin must agree on
Secure Boot.

Every pin needs three signed samples (`minimum_samples >= 3`) with distinct nonces and TLS
identities, stable across them, and revoked names can never be restored by a render. Without
`--evidence-public-key` the renderer verifies capture signatures with the release key. Keep the
signing keys outside the checkout.

Render the three cold-boot samples into a full measurement document:

```bash
python3 guest-tools/scripts/render-tee-measurements.py \
  --provenance "$PROVENANCE" --provenance-signature "$PROVENANCE.sig" \
  --public-key "$RELEASE_PUBLIC_KEY" --evidence-public-key "$CAPTURE_SIGNER_PUBLIC_KEY" \
  --evidence "$BOOT1/evidence.json" --evidence-signature "$BOOT1/evidence.sig" \
  --evidence "$BOOT2/evidence.json" --evidence-signature "$BOOT2/evidence.sig" \
  --evidence "$BOOT3/evidence.json" --evidence-signature "$BOOT3/evidence.sig" \
  --prediction "$PREDICTION" --gce-firmware-index "$GCE_FIRMWARE_INDEX" \
  --input "$CURRENT_TEE_MEASUREMENTS" --output "$CANDIDATE_TEE_MEASUREMENTS"
```

`--prediction` and `--gce-firmware-index` are GCP-only: a bare-metal render passes neither.

## Data-disk topologies

A GCP TDX VM created with one blank persistent NVMe data disk (topology `pd1`) measures another
RTMR0 ([Disk topologies](../guest-tools/gcp-platform-profiles/README.md#disk-topologies)). Its rows re-predict the
same sealed disk over the `-pd1` profiles (`gcp-predict-measurements.py predict … --row
4=c3-standard-4:pd1 --row 8=c3-standard-8:pd1`) as separate provenance
(`guest-image-provenance.py … --gcp-topology pd1`, rows `cpu-gcp-tdx-<version>-<n>vcpu-pd1`). The
capture derives the topology from `--instance-description` and refuses any other extra disk.

## Export

Export either GCP image without changing its immutable TEE feature tag:

```bash
host-tools/scripts/export-gce-image.sh --tee-type tdx /path/to/image.qcow2 /path/to/output
host-tools/scripts/export-gce-image.sh --tee-type sev-snp /path/to/image.qcow2 /path/to/output
```

`export-gce-image.sh` needs the build's `dbxupdate_x64.bin` and `<V>.gcp-prediction.json` beside the
qcow2. It refuses an update that is not a well-formed signed `EFI_VARIABLE_AUTHENTICATION_2` whose
digests are the prediction's `dbx_update_sha256` and `dbx_payload_sha256`; `gcp_prediction.py`
defines the exact checks, and the signature and chain are the firmware's to verify. It publishes the
update as `<V>.dbxupdate_x64.bin` and prints the `images create` line with
`--forbidden-database-file=<that file>` (the form Canonical's stock images carry). The firmware
replaces Google's default `dbx` with its payload, so every boot measures the `dbx` the prediction
names ([what that `dbx` holds](../guest-tools/gcp-platform-profiles/README.md#what-is-recorded)). It also prints the
minimum instance-create flags (TDX: `TDX_CAPABLE`, `c3-standard-4`, balanced Persistent Disk over
NVMe; SEV-SNP: `SEV_SNP_CAPABLE`, `n2d-standard-2`, AMD Milan) and refuses to overwrite an existing
archive.
