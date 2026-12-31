# guest-tools

The tools and inputs of the guest image builds. The [build guide](../docs/building-images.md) says
how to run them; the [repository README](../README.md#layout) lays out the rest of the repository.

Run the scripts from the repository root with the repository's virtual environment (`make venv`);
the ones that import `chutes.guest` (the launch contracts) need `PYTHONPATH=host-tools/scripts`.
Names with hyphens are commands; names with underscores are modules other scripts load by path.

## Scripts

### Build helpers the recipe runs

The playbooks and the GPU workflow run these on the build host.

- `apt-archive-cache.py`: the optional build-host package cache; it keeps a cached `.deb` only when
  its SHA256 is the package index's.
- `apt-fetch-split.py`: fetches the pinned apt snapshot through an optional mirror
  (`apt_fetch_base_url`) and keeps that URL out of the sealed image.
- `build-checkpoint.py`: the development-only provisioned-base checkpoint.
- `cpu-build-identity.py`: the build identity of a managed CPU-family image and of a stage 0;
  `ignored-copied-files` lists the git-ignored files in the trees the image roles copy.
- `reassemble-disk.py`: reassembles the GPT partitions into a fresh sparse disk with
  version-derived GUIDs.
- `reconstruct-rootfs.py`: normalizes a stopped root and reconstructs a deterministic ext4 or
  squashfs. Stage 0 also carries it as a seed tool.
- `normalize-shadow-dates.py`: normalizes the password-change dates of a stopped root's
  `etc/shadow`. Stage 0 also carries it as a seed tool.
- `remove-other-kernels.sh`: leaves one kernel in a finished Google Cloud or CPU owner image.
- `verify-dkms-unsigned.py`: fails a GPU build whose DKMS made a signing key or signed a module.
- `poetry-lock-requirements.py`: renders the hash-locked dependencies of a Poetry lock for pip.
  Images carry it to install the guest's Python environment.
- `gpu-resolved-build-inputs.py`: checks that a GPU build's resolved build inputs are the committed
  lock byte for byte.
- `gpu-source-manifest.py`: the GPU build's canonical source, build-input and key identity.
- `gpu-artifact-source.py`: the canonical measured source identity of a GPU guest version.
- `git_source_index.py`: selects deterministic source inputs from the Git index.
- `build-tdx-measure.sh`: builds the TDX predictor (`tdx-measure/`) in its digest-pinned Rust
  image.

### Measurement prediction

- `tdx-predict-measurements.py`: the bare-metal TDX direct-boot measurement matrix.
- `rtmr3-predict.py`: RTMR3 of a dm-verity image, offline.
- `tdx-ccel.py`: parses and replays the TDX event log the CCEL table references. TDX images carry it
  as `/usr/local/bin/tdx-ccel`.
- `snp-measure.py`: the SEV-SNP launch measurement of a size class, under a tool lock.
- `snp-launch-contract.py`: the exact launch inputs behind a bare-metal SEV-SNP measurement matrix.
- `snp-platform-tables.py`: the SEV-SNP platform-table predictor's driver.
- `gcp-predict-measurements.py`: a GCP image's measured boot, predicted at build time.
- `gcp_prediction.py`: the GCP prediction model.
- `gcp-platform-profile.py`: the GCP per-shape platform profiles and the UEFI-defaults era.
- `owner-vm-stage0-gcp-predict.py`: the stage-0 GCP prediction.
- `owner_vm_stage0_anchors.py`: the development-anchor deny list and the stage-0 production anchor
  check.
- `vm-artifact-measure.py`: plans, and with `--execute` runs, an owner image's measurement against a
  verified platform contract.
- `extract-acpi.sh`: a generic Q35 ACPI dump for firmware diagnostics; it refuses to run without
  `CHUTES_ALLOW_NON_PRODUCTION_ACPI_DUMP=1`.

### Provenance and release records

- `guest-image-provenance.py`: generates and signs image provenance.
- `build-record.py`: a builder's signed build record.
- `reproduction_contract.py`: the canonical build-lock and build-record rules.
- `reproduction-record.py`: compares two builder records and signs a matched comparison.
- `verify-release-reproduction.py`: verifies a release's reproduction before any upload or
  activation request.
- `locked-tool-inputs.py`: records exact package and binary inputs; `--download` fetches an exact
  locked version and never installs.
- `cpu-artifact-workflow.py`: the CPU and storage finalization gate over two build records.
- `gpu-artifact-workflow.py`: the GPU stages, from `source` and `build` to `finalize`.

### Capture and qualification

These run against live hardware.

- `baremetal-capture-measurements.py`: signed bare-metal measurement evidence.
- `gcp-capture-measurements.py`: captures, authenticates and signs one measurement sample.
- `gpu-hardware-capture.py`: one real TDX quote and CCEL log for a predicted GPU row.
- `gpu-evidence.py`: verifies GPU TDX quotes and replays their CCEL logs.
- `qualification-bundle.py`: produces and verifies a role's qualification bundle from signed
  captures.
- `render-tee-measurements.py`: verifies signed provenance and captures and merges their pins into
  the Chutes validator's measurement document.
- `tdx-capture-pins.py`: renders TDX measurements as the Chutes validator's flat pin entries.
- `snp-matrix-pins.py`: renders the SEV-SNP pin matrix from signed provenance.
- `render-gpu-platform-contract.py`: renders the GPU platform profile contract in canonical bytes
  (`--check` checks the committed one).
- `gpu-prediction-inputs.py`: the GPU prediction inputs of one L0 release's squashfs.
- `ccel-diff.py`: the first difference between two CCEL event chains.

## Inputs

- `build-inputs/`: the CPU, GPU and guest-kernel build-input locks and the pinned snapshot
  `InRelease` files. The kernel locks link into `external/chutes-guest-boot`.
- `requirements/`: the `sev-snp-measure` tool locks and the hash-pinned requirements file.
- `site-trust/`: the site's public trust files (the validator CA, the launch public key and the
  chute image signing key).
- `sbx-site-trust/`: the sandbox site's public trust files: the CA certificate, sandboxd's client
  certificate and the public keys that verify chute images and launch configurations.
- `owner-vm-stage0-anchors/`: the development-anchor deny list and the stage-0 production reference.
- `gcp-platform-profiles/`: the GCP platform profiles and UEFI-defaults eras
  ([README](gcp-platform-profiles/README.md)).
- `snp-platform-tables.26.04.json`: the declared SEV-SNP platform-table transcripts.
- `kernel/`, `tdx-measure/`: links into the chutes-guest-boot and chutes-tdx-measure submodules:
  the guest-kernel build and the TDX predictor.
- `image/`: the build outputs (untracked).
