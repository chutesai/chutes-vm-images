# GCP platform profiles and the UEFI-defaults era

A GCP Confidential VM's measured boot mixes events of the Chutes image with events of Google's
platform. The platform events do not depend on the image, so they are recorded here once per machine
type, from **stock** images that anyone can boot. The build-time predictor
(`guest-tools/scripts/gcp-predict-measurements.py`) combines them with the image's own predicted events;
`guest-tools/scripts/gcp-platform-profile.py` captures, validates and re-derives them.

## What is recorded

- **TDX RTMR0** carries, before the first boot application runs, the TD HOB, the configuration volume
  (CFV) of the running Google firmware, the Secure Boot variables, a separator, three ACPI tables and the
  boot options. The TD HOB, the ACPI digests, `Boot0001` and `Boot0000` depend on the machine type: they
  are a **profile**. The CFV comes from the Google-endorsed firmware binary (the Chutes validator derives
  it from Google's signed endorsement); the image contributes `Boot0002` (from its `BOOTX64.CSV` and GPT),
  the Secure Boot posture and shim's `SbatLevel`. The `dbx` comes from the image too: it is created with
  its sealed root's signed `dbx` update (an `EFI_VARIABLE_AUTHENTICATION_2`) as its `dbx` initial state,
  which replaces the era's Google default, and masks `secureboot-db.service`, so every boot, the first
  included, measures the update's payload. The signed RTMR0 template is the profile's and the image's
  events around one CFV slot.
- **The UEFI-defaults era** holds Google's default PK, KEK, db and `dbx` for new instances. An image's
  TDX RTMR0 and SEV-SNP vTPM PCR7 take the era's PK, KEK and db; its `dbx` initial state replaces the
  default `dbx` (which only an image without one measures). When Google changes its defaults, a new era
  means a re-prediction and a re-signed release, never a rebuild.
- **SEV-SNP** needs no machine-type profile: PCR4/7/8/9 do not depend on the shape and the boot options
  live in unpinned PCR1. It needs only the era.

The image's `dbx` is the signed update's list (371 SHA-256 hashes, 191 of them newer than the era
default). It does not carry the era default's three revoked X.509 certificates (Canonical Ltd. Secure
Boot Signing, Cisco Virtual UEFI SubCA, Debian Secure Boot Signer) or its three hashes absent from the
update, the same posture as Canonical's stock images. The attested chain is unaffected: the pinned
PCR4/RTMR1 fix shim and GRUB exactly. TDX runs with Secure Boot off (the `dbx` is measured, not
enforced), SEV-SNP with it on. [The GCP export](../../docs/gcp-images.md#export) describes how the image's `dbx`
initial state is registered.

## Layout

| path | schema | content |
|---|---|---|
| `profiles/tdx-<machine-type>.json` | `chutes.gcp-platform-profile.v1` | the measured content only: `profile_id`, `tee_type`, `machine_type`, `boot_disk_interface`, `boot_device_path_prefix`, `td_hob_digest`, `acpi_digests` (three), `boot0001` and `boot0000` (load options; their digests and `BootOrder` are recomputed), `uefi_defaults_era` |
| `profiles/tdx-<machine-type>-pd1.json` | `chutes.gcp-platform-profile.v1` | the same shape with one data disk attached at create: the one-disk content plus `topology` (`pd1`) and `boot0002`, the data disk's firmware load option |
| `profiles/tdx-<machine-type>-acpi<n>[-pd1].json` | `chutes.gcp-platform-profile.v1` | an ACPI host variant of the profile without `-acpi<n>`: the same content with `acpi_variant` (`acpi<n>`) and the three ACPI digests a host generation serves |
| `profiles/tdx-<machine-type>-acpi<n>-{pd2,pd2-attached,pd1-detached}.json` | `chutes.gcp-platform-profile.v1` | an owner VM's data-volume layouts: `pd2` (created with the volume) and its boot-order variants, each with its data disks' options under their own numbers |
| `eras/<era>.json` | `chutes.gcp-uefi-era.v1` | Google's default PK, KEK, db and `dbx` values, each with its sha256 |
| `qualifications/<subject>.stock.json` | `chutes.gcp-platform-stock-qualification.v1` | the stock observations of one profile or era; its status is derived, never stored |
| `qualifications/<profile_id>.image.json` | `chutes.gcp-platform-image-confirmation.v1` | the images whose own signed captures showed the profile's firmware events; never a build input |
| `schema/` | | JSON Schema of the four documents (`gcp-platform-profile.py` enforces them exactly) |

`profile_sha256` and `era_sha256` are the sha256 of a file's canonical JSON (sorted keys, no whitespace).
They are what the RTMR0 template, the prediction and the signed provenance carry. No profile or era file
carries a qualification, an evidence path or an observation, so recording a qualification or an image
confirmation never changes a hashed input or a prediction.

## Status

The status is derived from the stock record each time it is read:

- a **profile** is `stock-qualified` when at least two `stock-capture` observations from two zones each
  re-derive its content byte for byte;
- an **era** is qualified in two halves: PK/KEK/db by at least two `stock-capture` observations from two
  zones of any stock image, and the default `dbx` by at least two from two zones of images whose
  `images describe` read-back shows no initial Secure Boot state (`image_initial_state: none`). An image
  that sets one (Canonical's stock images set `dbxs`) measures its own `dbx`, so its observation
  qualifies PK/KEK/db only;
- otherwise, or when any observation re-derives other content, or the record names other content
  (`subject_sha256`), the status is `provisional`. A `study-raw-log` observation is kept in its record
  but never counts.

A development-posture build (the play's `debug_build` or the build-identity sidecar's `dev_identity`
true) accepts a provisional profile or era and records `provisional` in its prediction; a
production-posture build refuses it.

Every committed profile and the era `gce-2026-10` are **stock-qualified**, except
`tdx-c3-standard-22` (its record holds no stock capture) and `tdx-c3-standard-4-acpi2-pd1` (one
zone), which are **provisional**. The stock boots ran
Canonical's `ubuntu-2404-noble-amd64-v20260918` in
us-central1-a, -b and -c (TDX shapes and SEV-SNP `n2d-standard-2`/`-4`; the `acpi4` data-volume layouts
also in us-east1-c) and, for the era's default `dbx`,
`rocky-linux-10-v20260910`, a public image with no initial Secure Boot state. Every observation's raw log
is committed under `tests/fixtures/gcp_platform_profiles/` and listed in its `SHA256SUMS`.

## Disk topologies

The firmware enumerates every disk as a boot option, so a data disk changes RTMR0. A profile without
`topology` is the boot disk alone. With one blank persistent NVMe data disk attached at create (`pd1`),
the data disk becomes `Boot0002` ("UEFI nvme_card-pd 2": `Boot0001`'s device path on NVMe namespace 2),
the image's fallback option moves to `Boot0003` (the same load option bytes, so the same digest),
`BootOrder` becomes `0003,0001,0002,0000`, and the options are measured in that order: one more RTMR0
event and another `BootOrder`. The TD HOB, the CFV, the Secure Boot variables, the ACPI tables, MRTD,
RTMR1 and RTMR2 do not move. A `pd1` profile is the one-disk profile with `topology: pd1` and `boot0002`
added. Re-derive one with `gcp-platform-profile.py capture profile --topology pd1`.

The rule holds per data disk. An owner VM with its `owner-os` disk and one data volume (`pd2`) has the
firmware options `Boot0002` and `Boot0003` (namespaces 2 and 3), the image's option at `Boot0004` and
`BootOrder` `0004,0001,0002,0003,0000`; a `pd2` profile adds `boot0003` to the `pd1` content. Only the
`acpi3` and `acpi4` host generations (below) have `pd2` profiles, `tdx-c3-standard-{4,8}-acpi{3,4}-pd2`;
there is no base `pd2` profile. A `pd2` row is predicted over the size's ACPI-variant `pd2` profiles: the
first in variant order is the row's template and every other one an RTMR0 alternative, checked to differ
from the template in the ACPI tables only (`check_acpi_sibling`). A production posture predicts only
stock-qualified ones and refuses the row when none is.

GCE's firmware keeps a VM's boot options from one boot to the next, so a layout also records the order in
which the data disks first appeared: a data disk keeps its first number, a new one takes the lowest free
number before `Boot0000`. One data volume therefore gives two more layouts. Every load option keeps its
bytes (and so its digest), so only `BootOrder` differs from the create-time layout
(`check_boot_order_variant`):

| layout | how a VM gets there | `BootOrder` | data options |
|---|---|---|---|
| `pd2-attached` | created `pd1`, the volume attached later | `0003,0001,0002,0004,0000` | `boot0002`, `boot0004` (namespace 3) |
| `pd1-detached` | created `pd2`, the volume detached, booted without it | `0004,0001,0002,0000` | `boot0002` |

The four layouts are closed: re-attaching after a detach gives `pd2` again, detaching an attached-later
volume gives `pd1`. The boot-order variants are profiled for the `acpi3` hosts
(`tdx-c3-standard-{4,8}-acpi3-{pd2-attached,pd1-detached}`) and the `acpi4` hosts
(`tdx-c3-standard-{4,8}-acpi4-{pd2-attached,pd1-detached}`, stock boots of 2026-12-12 in us-central1-c and
us-east1-c on Google's build 0ab78da0); other hosts fail closed with these layouts. An owner VM's stage-0
prediction carries each as an RTMR0 alternative (a `pd2` row's `pd2-attached` of its template and of each
ACPI alternative, a `pd1` row's `pd1-detached` beside the ACPI alternative it varies). A base profile's
boot-order variant is refused, `gcp-predict-measurements.py` itself never predicts one, and a production
posture leaves out any that is not stock-qualified.

## ACPI host variants

Google's c3 TDX hosts do not all serve a VM the same ACPI tables, and RTMR0 measures them (three
`ACPI DATA` events). Four generations are recorded:

| variant | tables | firmware build |
|---|---|---|
| (base) | FADT revision 2, DSDT revision 1 | `53c558fe…` |
| `acpi2` | FADT revision 6, DSDT revision 2 with `\_SB.ADEN` 0, another SSDT | `53c558fe…` |
| `acpi3` | as `acpi2`, with `\_SB.ADEN` 1 | `624ac419…` (another MRTD) |
| `acpi4` | as `acpi3`, with another `\_SB.PCI0` resource template (DSDT 7538 bytes) and the firmware's TPM SSDT rebuilt | `0ab78da0…` (MRTD `8fd75eca…`) |

A variant moves only the three ACPI digests: the TD HOB, the boot options (with or without data disks),
RTMR1 and RTMR2 are the base profile's, and a host serves the same tables with or without a data disk. So
a variant is recorded as the base profile with `acpi_variant` and its own `acpi_digests`, named
`tdx-<machine-type>-acpi<n>[-<topology>]`, captured like any profile:

```bash
guest-tools/scripts/gcp-platform-profile.py capture profile \
  --log ccel.bin --machine-type c3-standard-4 --era gce-2026-10 --acpi-variant acpi3
```

The predictor gives each TDX row one RTMR0 template per committed variant of its machine type and
topology (`rtmr0_alternatives`, beside the row's own `rtmr0_template`), after checking that the variant
differs from its base profile in the ACPI tables only. The signed provenance carries them as the row's
`gcp_rtmr0_alternatives`, the rendered pins carry them beside `gcp_rtmr0_template`, and a quote's RTMR0
must be the row's template or one of these, each at an endorsed build's CFV. A production-posture build
predicts only stock-qualified variants (a provisional one is left out, so its hosts fail closed); a
development build records it as provisional.

The committed variants are `tdx-c3-standard-{4,8}-acpi3`, `tdx-c3-standard-{4,8}-acpi3-pd1`,
`tdx-c3-standard-{4,8}-acpi4`, `tdx-c3-standard-{4,8}-acpi4-pd1` and `tdx-c3-standard-4-acpi2-pd1`.
`acpi2` has no profile without a data disk and none for c3-standard-8, so a VM on such a host fails
closed. The `acpi4` profiles have stock captures from us-central1-a and us-central1-c VMs (the
c3-standard-8 ones from us-central1-c on 2026-12-11 and us-central1-a on 2026-12-12; Google's host
registry lists every `acpi4` host under us-central1-c). The `acpi4` data-volume layouts
`tdx-c3-standard-{4,8}-acpi4-{pd2,pd2-attached}` have stock captures of 2026-12-12 from us-central1-c and
us-east1-c VMs (and, for `tdx-c3-standard-8-acpi4-pd2`, us-central1-a); a `pd2` row carries them as the
alternatives of its `acpi3` template. An image's firmware index must list a
variant's firmware build before its MRTD is admitted (`acpi3`: `624ac419…`, `acpi4`: `0ab78da0…`).

## Re-deriving a profile or the era

The re-derivation commands are `gcp-platform-profile.py capture` and
`gcp-platform-profile.py verify --evidence-dir`. Two stock boots in two zones re-derive a shape's
profile: boot any stock image on the machine type (no Chutes image is involved), read its CCEL
(`/sys/firmware/acpi/tables/data/CCEL`) and run

```bash
guest-tools/scripts/gcp-platform-profile.py capture profile \
  --log ccel.bin --machine-type c3-standard-4 --era gce-2026-10
```

The output must equal `profiles/tdx-c3-standard-4.json` byte for byte. The era comes from any boot's
PK/KEK/db and, for its default `dbx`, from the log of an image with no initial state:

```bash
guest-tools/scripts/gcp-platform-profile.py capture era \
  --log binary_bios_measurements --era gce-2026-10 --image-initial-state none
```

Record each boot as a `stock-capture` observation (`log_sha256`, the stock image, its
`image_initial_state` as read back, the zone, the date and the firmware build its SP800-155 record names)
and keep its raw log. Then

```bash
guest-tools/scripts/gcp-platform-profile.py verify --evidence-dir <the raw logs>
```

re-derives every profile and the era from each observation's raw log (matched by `log_sha256`) and prints
the derived status. A difference between two boots of one shape is a placement-dependent firmware event:
record it before anything is committed.

## A new shape or era

- **A new shape** needs two stock boots in two zones, its profile and its stock record. The images are
  then re-predicted (no rebuild: the predictor reads the sealed disk and the profile), the release record
  is re-signed and the pins are re-rendered. One machine type per vCPU class per image.
- **A new era** (Google changed its defaults for new instances) is a new `eras/<era>.json`, its stock
  record, the profiles re-pointed to it, a re-prediction and a re-signed release.

## Image confirmations

`gcp-platform-profile.py confirm` appends an image confirmation after an image's own signed, replayed
capture showed the profile's firmware events. It touches no hashed file.
`qualifications/tdx-c3-standard-4.image.json` and `tdx-c3-standard-8.image.json` each hold six
confirmations from two builds of one TDX image name: three fresh first boots per shape and build (two in
us-central1-a, one in us-central1-b), whose signed captures re-derived the profile byte for byte; the
provenance digest tells the two builds apart. A confirmation shows that a Chutes image's own boots
measured the profile's firmware events; it is not a release qualification and does not change the
profile's status. `tdx-c3-standard-22` has none.
