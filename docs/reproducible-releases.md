# Reproducible guest releases

A guest release is built by two builders from the same commit and inputs. Each builder signs a
canonical record of its build; the records are compared, and a matched comparison is signed and
required before the release provenance is finalized. This document states what those records bind
and how they are produced and compared.

## Pins and checks

| Stage | What is pinned and checked |
| --- | --- |
| Source identity | `build-record.py` checks the exact clean Git commit, source manifest, generated allowlist, frozen input lock and base-image digest supplied by each builder. The GPU source stage regenerates its source manifest and refuses a tree that changed. A CPU builder supplies the source manifest and generated allowlist itself: `cpu-artifact-workflow.py` builds no CPU source archive. |
| Root filesystem | Sorted staging preserves modes, numeric ownership, hardlinks, symlinks and extended attributes, fixes timestamps and refuses known runtime identity/cache/log/bytecode state. ext4 creation fixes UUID/hash seed, features, inode geometry, initialization, superblock and inode times. |
| Disk sealing | Root reconstruction occurs before dm-verity. Boot ext4 is reconstructed after final GRUB edits. Fresh sparse GPT assembly derives disk/partition GUIDs, clears gaps and checks CRC/extent geometry. The final qcow2 uses explicit `compat=1.1` and replaces the final image only on success. The EFI and BIOS partitions are the base image's bytes, not reconstructed filesystems. |
| GCE export | `host-tools/scripts/export-gce-image.sh` writes the archive metadata and gzip header with the build's frozen epoch (`verity_source_date_epoch`). |
| TDVF | The committed `OVMF.inteltdx.fd` SHA-256 is `01731a86fa3665caccaa4a1906cdd9276b0a53fc5921dbcc70970219ac942169`. CPU, storage, GPU packaging and prediction consume that pin. `OVMF.inteltdx.fd.provenance.json` declares the edk2 tag `edk2-stable202605` and commit `b03a21a63e3bd001f52c527e5a57feddb53a690b`; `firmware/tdvf-rebuild/rebuild-ovmf-inteltdx.sh` pins the source, the Ubuntu 24.04 toolchain of snapshot `20260620T000000Z` (gcc-13 13.3.0) and the build command and compares its output byte for byte with the committed file; a rebuild with that toolchain matched it. The TDX firmware has no build lock: its provenance keeps `build_container_digest` and `toolchain_lock` `not-declared` and `reproduced: false`, and the TDX launch contract records `edk2_commit: not-declared`. |
| QEMU | Per-release binary/package identities are pinned. Frozen CPU apt sources include the QEMU/OVMF packages. `locked-tool-inputs.py` verifies existing exact binary and `.deb` bytes plus package/version. Explicit `--download` fetches an exact locked version; it never installs. The helper is a build-host input capture step; host setup never runs it. Build environment digests are supplied by each builder: each names the environment, with its filesystem and archive tools, that the builder declares it ran. |
| SNP | The CPU SNP firmware is the `cpu` variant of the checking firmware `amd-sev-checked`, built from edk2 source by `firmware/build-reproducible.py`. Its record `firmware/OVMF.amdsev.fd.provenance.json` says `source: source-built` and `reproduced: true` with its two build records, and every reader refuses an undeclared pin by name. Bare-metal provenance v2 (GPU v5) binds the firmware, CPU/VMM type, policy with DEBUG clear, kernel, initrd, command line, the measurement tool's name and version, the lock's wheel and executable digests, `expected_vmpl` 0 and `id_key_digest` null. The default `sev-snp-measure.lock.json` is `not-declared` and refuses prediction; the CPU and storage guests' bare-metal SEV-SNP site inventories name the declared `sev-snp-measure.vms.lock.json`. |
| Build containers | The firmware toolchain image, both guest-kernel build containers (`chutes-guest-boot/<image>@sha256:…`) and the SEV-SNP dump image (`chutes-tdx-measure/qemu-acpi-dump-snp@sha256:…`) are reproducible images named by digest. Each builds to that digest from its Dockerfile and `.args` under a digest-pinned BuildKit with `rewrite-timestamp`, and runs with `--pull=never`. |
| TDX prediction | The native platform topology renderer carries explicit BDF/NUMA/slot layout and checks the expected firmware. `ccel-diff.py` compares ordered SHA-384 event chains and reports the first difference; it does not authenticate an event log or verify a quote. |
| Build comparison | Canonical two-builder records bind source, inputs, environment, overlays and complete artifact maps; the binding and development posture are derived from the build's artifacts. Each builder signs its own record with its own cosign key (`builder_public_key_sha256`), and every verifier requires the two record signatures to verify under two distinct keys of the builder-key registry (`chutes.release-builder-keys.v1`), each entry's `builder_id` equal to its record's, neither key the one that verifies the comparison. Same builder ID or key, differing inputs, missing coverage, stale artifacts, wrapper tampering and development publication are refused. Matched records can be signed offline; mismatches are kept unsigned. The registry names keys, not organisations, and is the release operator's input. |
| Publication | GPU/CPU finalization verifies the signed comparison before it signs provenance. The GPU static qualification is not release provenance. Release activation is the Chutes validator's decision. |

## Canonical records and the staged flow

All build/reproduction payloads are sorted compact ASCII JSON with exactly one
trailing newline. `reproduction_contract.py` defines the exact source and
`build_inputs.toolchain` fields the Chutes validator also checks.

The toolchain names real identities of the tools the build ran, never a
placeholder (`reproduction_contract.validate_toolchain`; the Chutes validator
applies the same rule). Every field has a kind and a shape:

| Kind | Fields | Shape |
| --- | --- | --- |
| digest | `qemu.binary_sha256`, `qemu.deb_sha256`, `firmware.sha256`, `tdx_measure_image_digest`, `sev_snp_measure.wheel_sha256` | 64 lowercase hex, not all zeros and not the SHA-256 of empty input |
| commit | `firmware.edk2_commit`, `tdx_measure_commit` | 40 lowercase hex, not all zeros and not the SHA-1 of empty input |
| package | `qemu.package` | a Debian package name |
| package version | `qemu.package_version` | a Debian version (`[epoch:]` then a digit) |
| filename | `firmware.filename` | a file name or an absolute path, no `.` or `..` segment |
| edk2 tag | `firmware.edk2_tag` | `edk2-stable` and six digits |
| tool version | `sev_snp_measure.version` | a PEP 440 release |
| reconstructor version | `rootfs_reconstructor_version` | `reconstruct-rootfs.py`'s `VERSION` or the 40-hex source commit |

No name, version, tag or commit may be a placeholder word such as `not-declared`, `unknown` or
`n/a` (`TOOLCHAIN_PLACEHOLDERS` in `reproduction_contract.py`). The one exception is a bare-metal
TDX record's `firmware.edk2_commit`, which is `not-declared`, as the TDX launch contract records it.

Every class names `qemu` (the build guest's QEMU), `firmware` and
`rootfs_reconstructor_version`. On bare metal, `firmware` is the edk2 firmware
the prediction folds in, with its `edk2_tag` and `edk2_commit`. On GCP it is
the firmware the build guest booted (`/usr/share/seabios/bios-256k.bin`), which
has no edk2 identity, so a GCP record's `firmware` has no `edk2_tag` or
`edk2_commit`. The measurement tool is the class's own, keyed by the prepared
provenance's `tee_type` and `provider`:

| Class (`tee_type`, `provider`) | Measurement tool fields |
| --- | --- |
| `tdx`, `bare-metal` (chute, storage, GPU) | `tdx_measure_image_digest` and `tdx_measure_commit` (the last commit that changed the source it builds: the `guest-tools/tdx-measure` link, the `external/chutes-tdx-measure` submodule or `build-tdx-measure.sh`). `build-record.py` requires the digest to be the `RUST_IMAGE` digest that `guest-tools/scripts/build-tdx-measure.sh` pins in the checkout. |
| `sev-snp`, `bare-metal` (chute, storage, GPU) | `sev_snp_measure` (`version` and `wheel_sha256` of the locked wheel) |
| `tdx` or `sev-snp`, `gcp` | none: the GCP prediction runs neither tool |

A class's record leaves out the tool it does not have instead of filling it with
a placeholder. `build-record.py` refuses a record naming another class's tool,
and the Chutes validator refuses it against the release's signed provenance.

Build records cover
`qcow2`, `kernel`, `initrd`, `cmdline`, `rootfs_manifest`, `verity_roothash`,
`provenance`, and `predicted_measurements`. `verity_roothash` contains the root hash
itself; other artifact values are SHA-256 hashes of complete files. Comparison
includes every artifact key on both sides; it never drops optional artifacts.

The workflow:

1. Prepare two clean independent workspaces from the release commit and exact inputs, and keep
   outputs outside the checkout. A release builder keeps no local exclude patterns
   (`.git/info/exclude`, `core.excludesFile`) and no git-ignored files under `ansible/guest/` or the
   source trees the image roles copy. `build-record.py` honours local excludes, but a CPU build's
   `tree_clean` does not, and the Chutes validator refuses `tree_clean: false` outside the
   development posture. `cpu-build-identity.py ignored-copied-files --repository-root .` lists such
   files. Start every build with `PYTHONDONTWRITEBYTECODE=1`
   ([build command](building-images.md#build-command)).
2. Build with the guest playbook, started with `PYTHONDONTWRITEBYTECODE=1`. A CPU/storage build
   writes unsigned canonical provenance by default (`cpu_pipeline_phase=prepare`). For a GPU image the
   release operator writes it once, after the hardware evidence was collected, with
   `guest-image-provenance.py --prepare-only` and the arguments `gpu-artifact-workflow.py finalize`
   passes ([build guide, GPU release step](building-images.md#stages)). Both builders record this file
   and do not check the hardware evidence themselves; `finalize` checks it again, recomputes these bytes
   and requires them to equal the records'.
3. Invoke `build-record.py --inputs <identities.json> --repository-root <checkout>
   --source-manifest <manifest> --generated-allowlist <allowlist> --build-lock
   <lock> --base-image <base> --artifact NAME=PATH ... [--build-binding <GPU
   preimage>] --signing-key <builder.key> --builder-public-key <builder.pub>
   --signature-output <builder.json.sig> --output <builder.json>` once per builder, each with its
   own cosign key pair. The input identities name the environment, source and tools the build ran;
   the tool derives the binding, the development posture and the artifact digests itself, checks
   the declared source against the provenance and signs the record.
   A GCP image boots its sealed `/boot` through GRUB rather than a
   direct-boot sidecar, so its prepare phase writes the record's kernel, initrd
   and command line from the sealed disk, and each builder passes the GCP set:
   `--artifact qcow2=<base>.qcow2 --artifact kernel=<base>.gcp-kernel --artifact
   initrd=<base>.gcp-initrd --artifact cmdline=<base>.gcp-cmdline --artifact
   rootfs_manifest=<base>.rootfs-manifest.json --artifact
   verity_roothash=<base>.qcow2.roothash --artifact
   provenance=<base>.provenance.json --artifact
   predicted_measurements=<base>.gcp-prediction.json`. The prediction embeds the
   digests of its inputs manifest, the dbx update and payload, and the firmware index, so a
   matched comparison shows both builders predicted the same registers from the same disk and
   index.
4. Run `reproduction-record.py compare --record <a.json> --record-signature
   <a.json.sig> --record <b.json> --record-signature <b.json.sig> --builder-keys
   <registry.json> --output <reproduction.json> --signature-output
   <reproduction.sig> --signing-key <key>`. Each record signature must verify under
   the registry key the record names (whose `builder_id` is the record's) before
   anything is written. A mismatch exits 3 and keeps an unsigned terminal
   comparison. A matching record is signed with cosign key mode and no tlog upload.
5. Finalize CPU/storage with `cpu-artifact-workflow.py finalize --image …
   --provenance … --reproduction … --reproduction-signature … --public-key …
   --builder-keys <registry.json> --signing-key … --signature-output …`; GPU
   `finalize` (`--reproduction-builder-keys`) additionally requires its real
   hardware evidence. Supply the matched comparison, its signature and the
   independently trusted verification key.
6. Release publication takes the per-role reproduction payload and signature and
   verifies the builder records with the registry: two distinct registered keys,
   neither the key that verifies the comparison. Public verification uses an
   externally trusted key, never an embedded key accepted because it accompanies
   the record.

`reproduction-record.py verify` and `verify-release-reproduction.py` check existing records and
signatures offline.
