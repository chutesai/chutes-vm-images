# chutes-vm-images

The source of the Chutes confidential guest images: the CPU and storage guests, the GPU guest, the
sandbox class, the owner-VM stage 0 and the bring-your-own-VM (BYOVM) images, for Intel TDX and AMD
SEV-SNP, on bare metal and on Google Cloud Confidential VMs. It also holds the tools that predict
each image's measurements.

A guest image's measurements are a function of the bytes this repository puts into it. From a
commit of this repository and the inputs its locks pin, you can rebuild an image, recompute its
measurements, and compare them with the [measurements Chutes publishes](#published-measurements)
and with what your own instance attests.

## Start here

- **Check a measurement.** [Published measurements](#published-measurements) says where Chutes
  publishes each image's signed manifest and how to fetch it;
  [docs/measurements.md](docs/measurements.md) says what each image's measured boot covers and how
  its pins are made. [chutes-attest](https://github.com/chutesai/chutes-attest) checks an instance's
  evidence against the manifest.
- **Rebuild an image.** [Get the source](#get-the-source), then follow
  [docs/building-images.md](docs/building-images.md): the build host, and every image class's
  command, inputs and outputs. [Reproduce an image](#reproduce-an-image) says what to compare, and
  [docs/reproducible-releases.md](docs/reproducible-releases.md) how a release's two builder
  records are made and compared.
- **Build a BYOVM image.** [docs/cpu-byovm.md](docs/cpu-byovm.md) describes the image, its
  measurement and its runtime; its build is in
  [docs/building-images.md](docs/building-images.md#byovm-images), and
  [examples/byovm](examples/byovm/README.md) is a reference GPU application. The
  [vms SDK](https://github.com/chutesai/chutes-vm-sdk) measures, signs and registers it.
- **Change the code.** [BUILD.md](BUILD.md) sets up the development environment and runs the tests
  and checks; [docs/development-builds.md](docs/development-builds.md) covers development images.
  The [layout](#layout) says where each part lives.

## Terms

- **Chutes validator**: Chutes' control plane. It registers hosts and guests, verifies their
  attestation and issues launch reservations. It is not in this repository.
- **chute**: a Chutes workload, the container a user deploys. A chute guest is the CPU or GPU
  guest that runs chutes.
- **miner**: the operator of a host that runs Chutes guests (a Bittensor subnet 64 miner).
- **ChuteFS**: Chutes' encrypted object filesystem. The storage guests serve its objects.
- **the site**: the Chutes deployment at vms.chutes.ai. The inventories whose names carry `-vms`
  carry its values.
- **L0**: the Chutes host image that bare-metal hosts boot. It runs the host agent and the host
  launcher, which start the guests. This repository holds the host launcher and the L0's host setup
  code (`chutes.host`), not the L0 image recipe or the host agent. A guest's measurements depend on
  the QEMU binary and firmware the L0 runs it with; the launch-profile contracts in
  `host-tools/scripts/chutes/guest/` pin both by sha256.
- **host launcher**: `python3 -m chutes.guest` (`host-tools/scripts/chutes/`), the code on the L0
  that turns a launch request into QEMU arguments. It is here because the measurement predictions
  depend on it.
- **host agent**: the service on the L0 that registers the host with the Chutes validator and asks
  the host launcher to start and stop guests. It is not in this repository.
- **TD**: a trust domain, Intel TDX's name for a confidential guest. Text that also covers
  SEV-SNP says "guest".
- **Model A / Model B**: how a guest registers. Model A is a Chutes-enrolled Google Cloud
  Confidential VM; it registers with a one-use enrollment voucher from its instance metadata.
  Model B is a bare-metal guest the host launcher starts by direct kernel boot; it registers with
  a one-use launch reservation from the Chutes validator.
- **managed image**: an image Chutes builds and runs for its own workloads (the CPU, storage and
  GPU guests), as opposed to an owner's image.
- **owner VM**: a confidential VM that runs its owner's software instead of a managed image. There
  are two kinds: a stage-0 owner VM, whose operating system the owner administers as root
  ([docs/owner-vm.md](docs/owner-vm.md)), and a BYOVM VM, which boots a BYOVM image.
- **stage 0**: the measured image a stage-0 owner VM boots first. It attests, takes the owner's
  claim, unlocks the owner's encrypted volume and hands the machine over to the owner's own
  operating system.
- **BYOVM**: a bring-your-own-VM image, which an owner builds from this repository with their own
  application, then measures, signs and registers with Chutes ([docs/cpu-byovm.md](docs/cpu-byovm.md)).
- **vms SDK**: the vms client library and `chutes` command line
  ([chutesai/chutes-vm-sdk](https://github.com/chutesai/chutes-vm-sdk)). Its `chutes vm` commands measure,
  sign and register owner images and check an owner VM's evidence before they give it a key.

## Get the source

```bash
git clone --recursive https://github.com/chutesai/chutes-vm-images.git
```

In a clone made without `--recursive`, run `git submodule update --init` before anything else: the
boot chain, the predictor, the verifier and the sandbox runtime are in the
[external repositories](#external-repositories).

## Image classes

With the committed locks:

| Class | Inventories | Status |
|---|---|---|
| CPU chute guest, bare-metal TDX | `inventory.cpu.yml`; site: `inventory.cpu-vms.yml` | Rebuilds end to end, to its predicted measurements |
| CPU chute guest, bare-metal SEV-SNP | `inventory.snp.yml`; site: `inventory.snp-vms.yml` (AMD Genoa), `inventory.snp-turin-vms.yml`, `inventory.snp-siena-vms.yml` | The site inventories rebuild end to end. `inventory.snp.yml` keeps the `not-declared` `sev-snp-measure` lock and stops at its launch measurement unless the build passes `-e snp_measure_tool_lock=<declared lock>` |
| ChuteFS storage guest, bare-metal TDX and SEV-SNP | `inventory.storage.yml`, `inventory.storage-snp.yml`; site: `inventory.storage-vms.yml`, `inventory.storage-snp-vms.yml`, `inventory.storage-snp-turin-vms.yml`, `inventory.storage-snp-siena-vms.yml` | As the chute guest of the same TEE. Only the storage guests install the storage node (`src/chutes-storage-node`) |
| CPU chute guest, Google Cloud TDX and SEV-SNP | `inventory.tdx-gcp.yml`, `inventory.snp-gcp.yml`; site: `inventory.tdx-gcp-vms.yml`, `inventory.snp-gcp-vms.yml` | Rebuilds end to end. The build also takes a GCE firmware index, which no tool here writes |
| GPU guest, bare-metal TDX | `inventory.tdx-vms-gpu.yml` | Rebuilds end to end. Its prediction reads the QEMU and firmware of the L0 release the guest runs on |
| GPU guest, bare-metal SEV-SNP | `inventory.snp-vms-gpu.yml` | Refuses to build: no SEV-SNP GPU shape is committed, and its default `sev-snp-measure` lock is `not-declared` |
| Sandbox class, Google Cloud TDX and SEV-SNP | `inventory.sandbox-*.yml` | Built by `tools/sandbox-image/build.sh`. Its packages, and the document that describes the class, are in `external/chutes-sandbox-runtime`. Bare-metal sandboxes are not built |
| Owner-VM stage 0, bare-metal TDX and SEV-SNP, Google Cloud TDX and SEV-SNP | `inventory.cpu.yml`, `inventory.snp.yml`, `inventory.tdx-gcp.yml`, `inventory.snp-gcp.yml` with `playbooks/owner-vm-stage0.yml` | Rebuilds end to end, to its predicted measurements. The bare-metal SEV-SNP build stops at its launch measurement unless it passes `-e snp_measure_tool_lock=<declared lock>` |
| CPU BYOVM, bare-metal TDX and SEV-SNP | `inventory.cpu.yml`, `inventory.snp.yml` with `playbooks/cpu-byovm.yml` | Built by its owner from their application and inputs. The SEV-SNP build stops at its launch measurement unless it passes `-e snp_measure_tool_lock=<declared lock>` |
| GPU BYOVM, bare-metal TDX | `inventory.tdx-vms-gpu.yml` through `gpu-artifact-workflow.py build --owner-vm` | Built by its owner from their application and inputs |

Release labels: the CPU-family images carry `ansible/guest/VERSION` (1.22.10) unless their inventory
sets one; the site inventories set `1.14.0+vms14`, or `1.15.0` for the Intel TDX storage guest. The
GPU guest carries `1.15.0`, the sandbox
class carries `sandbox_release` (1.25.6) and a stage 0 its `owner_vm_stage0_release` (`s0-...`).

The site's managed images carry no guest login (no account with passwordless sudo on the guest's
own sshd), and its chute guests keep their container scratch's integrity tags in guest memory. Any
build with `private_mounts` (the private ChuteFS mounts client, off by default) refuses to build: the
`chutes-mount` helper is not in this repository, and the CPU build-input lock leaves it
`not-declared`.

## Published measurements

Chutes publishes the signed measurement manifest of each image it offers in its trust catalog,
`https://vms.chutes.ai/api/compute/trust-catalog`. Each entry's manifest names the image and its
version and carries the expected measurements; "Get the manifest" in
[chutes-attest's README](https://github.com/chutesai/chutes-attest#get-the-manifest) shows how to
fetch an entry and verify it. The build identity of a managed CPU-family image or a stage 0 names the
chutes-vm-images commit it was built from (below). [docs/releases.md](docs/releases.md) says what
changed in a release and names the tag to rebuild an image from.

## Reproduce an image

A managed CPU-family image (CPU, storage) and an owner-VM stage 0 record their build
identity: the repository (`chutes-vm-images`), the commit, whether the tree was clean, the digest
of the build-input lock it used and the trust anchors it baked. A BYOVM build records none; its
owner measures and signs it. The GPU image installs its build binding at
`/etc/chutes-gpu/build-binding.json`: the digests of its source manifest, which lists every
tracked file of the checkout by digest, and of its build inputs. Rebuild from that commit, in a clean checkout, with the
same inventory and the inputs the lock pins, and compare your outputs and predicted measurements
with the published ones and with your instance's evidence (the verifier is
[chutes-attest](https://github.com/chutesai/chutes-attest)). A release is built by two builders
from the same commit and inputs, each signing its record with its own registered key, and the two
records must match; the builder-key registry names keys, not organisations.
[docs/reproducible-releases.md](docs/reproducible-releases.md) describes the records and
how they are compared.

## External repositories

Five Chutes repositories are git submodules under `external/`. The commit each submodule
records is the pin: GitHub shows it as `external/<repository> @ <commit>`, a link to that commit. The
paths the build reads are committed symlinks into them, so the recipe and the tools keep their
paths.

| Submodule | Why it is here | Paths that link into it |
|---|---|---|
| [`external/chutes-guest-boot`](https://github.com/chutesai/chutes-guest-boot) | The measured boot chain: the firmware builds and the guest kernel recipe and locks | `firmware/`, `guest-tools/kernel/`, `guest-tools/build-inputs/kernel-*.json` |
| [`external/chutes-tdx-measure`](https://github.com/chutesai/chutes-tdx-measure) | The TDX measurement predictor (its `platform-predictor/`) | `guest-tools/tdx-measure/` |
| [`external/chutes-attest`](https://github.com/chutesai/chutes-attest) | The verifier, which the capture, render and provenance tools import | `src/chutes-attest/` (its package, licence, notice, README and `pyproject.toml`) |
| [`external/chutes-key-vault`](https://github.com/chutesai/chutes-key-vault) | The key service, for the test that the guest's key release and the service agree | `src/chutes-key-vault/chutes_key_vault/`, `tests/fixtures/key-vault-guest-common/` |
| [`external/chutes-sandbox-runtime`](https://github.com/chutesai/chutes-sandbox-runtime) | The sandbox class's packages, which the `sandbox-node` role installs, their tests and fixtures, and the document that describes the class (`docs/sandbox-class.md`) | `src/chutes-sandbox*/`; the helpers and fixtures of the sandbox tests kept here, under `tests/unit/sandbox/` and `tests/fixtures/` |

The linked paths keep their upstream READMEs and comments, whose commands and links refer to the
upstream repository's layout. `make verify` checks that every submodule is checked out at its
recorded commit; a build's identity records the tree as not clean when one is not (see
[docs/measurements.md](docs/measurements.md#build-identity)).

## Layout

| Group | Path | Contents |
|---|---|---|
| Recipe | `ansible/guest/playbooks/` | `cpu-tee-vm.yml` (the CPU, storage and sandbox guests, bare metal and Google Cloud; the CPU BYOVM image through `cpu-byovm.yml`), `gpu-tee-vm.yml` (the GPU guest; the GPU owner image through `gpu-byovm.yml`), `owner-vm-stage0.yml`; `group_vars/` (shared settings: release label, kernel and NVIDIA pins, build-host paths) and `lookup_plugins/` (`templated_extra_vars`, which lists the extra-vars holding a Jinja template, which the builds refuse) |
| | `ansible/guest/roles/` | The image's software, hardening, sealing and the build VM itself ([by purpose](ansible/guest/README.md#roles)) |
| | `ansible/guest/inventory.*.yml` | One inventory per image ([inventories](docs/building-images.md#inventories)); `-vms` in the name marks the site's |
| | `ansible/guest/vars/`, `ansible/guest/VERSION` | The CPU-family pins (base image, kernel, Podman, build-input lock) and release label |
| Inputs | `guest-tools/build-inputs/` | The build-input locks: every package snapshot, archive and toolchain a build reads, by sha256 |
| | `guest-tools/site-trust/`, `guest-tools/sbx-site-trust/`, `guest-tools/owner-vm-stage0-anchors/` | The trust anchors the images bake: the site's and the sandbox site's public trust files, and stage 0's development deny list and production reference |
| | `guest-tools/gcp-platform-profiles/`, `guest-tools/snp-platform-tables.26.04.json`, `guest-tools/requirements/` | Prediction inputs: the GCP platform profiles, the declared SEV-SNP platform tables, the `sev-snp-measure` locks |
| | `firmware/`, `guest-tools/kernel/`, `guest-tools/build-inputs/kernel-*.json` | The measured boot chain: links into `external/chutes-guest-boot` |
| | `examples/byovm/` | A reference GPU owner application |
| Container image | `gpu-ready/` | The ready-made container image for rented GPUs on the site: Ubuntu with PyTorch and CUDA ([README](gpu-ready/README.md)) |
| Guest packages | `src/pyproject.toml`, `src/poetry.lock` | The guest's Python environment: runtime dependencies only, copied into images |
| | `src/chutes-agent/` | The agent inside the managed guests: it attests and registers the guest, holds the control channel, runs each placed workload as a Podman container and re-attests |
| | `src/chutes-guest-services/` | The attestation service, which produces the guest's hardware evidence |
| | `src/chutes-guest-common/` | Modules the guest packages share: request signatures, attested custody release, the LUKS2 volume policy, the host-written config volume, the owner WireGuard overlay and owner-held keys |
| | `src/chutes-provision/` | The provisioning service of guests with owner access: over the attested TLS channel it installs the owner's SSH key and WireGuard peer, delivers image and volume keys and reads the secrets a workload published for its owner |
| | `src/chutes-storage-node/` | The ChuteFS storage node, installed only in storage guests |
| | `src/chutes-vm-guest/` | The measured owner integration of the BYOVM images, which stage 0 also uses |
| | `src/chutes-owner-vm-stage0/` | The stage-0 service |
| | `src/chutes-sandbox*` | The sandbox class's packages: links into `external/chutes-sandbox-runtime` |
| | `nvevidence/` | The NVIDIA GPU evidence command-line tool the GPU guest runs |
| Tools | `guest-tools/scripts/` | Build, prediction, provenance and capture tools ([index by purpose](guest-tools/README.md)) |
| | `guest-tools/tdx-measure/` | The TDX measurement predictor: a link to `external/chutes-tdx-measure/platform-predictor` |
| | `src/chutes-attest/` | The verifier the capture, render and provenance tools import: links into `external/chutes-attest` |
| | `host-tools/scripts/chutes/` | The host launcher (`chutes.guest`): the launch contract (QEMU arguments, launch profiles, the board model), which the predictions use; and the L0's host setup code (`chutes.host`) |
| | `host-tools/scripts/build-measurement-manifest.py`, `host-tools/scripts/export-gce-image.sh` | The expected-measurements manifest of a build, and the Google Compute Engine image export |
| | `tools/sandbox-image/` | The sandbox-class image build (`build.sh`) |
| External | `external/` | The [external repositories](#external-repositories), as submodules |
| Development | `pyproject.toml`, `poetry.lock` | The development environment (tests and lint); never copied into an image |
| | `Makefile`, `scripts/`, `.github/` | `make venv`, `make test`, `make verify` ([BUILD.md](BUILD.md)); `no_skips.py` (the no-skip rule of `make test`) and `install-cosign.sh` (the pinned cosign CI installs); CI |
| | `tests/` | `unit`, `host`, `owner_vm_stage0` and `tooling` tests, with their fixtures |
| | `src/chutes-key-vault/chutes_key_vault/` | The key service's package, for the guest/key-service parity test: a link into `external/chutes-key-vault` |
| | `out/` | Build outputs (`out/image/`) and run-vm's cloud-init scratch (`out/run-vm/`), ignored by git |
| Docs | `docs/` | [Releases](docs/releases.md), [building images](docs/building-images.md), [the build host](docs/build-host.md), [development builds](docs/development-builds.md), [measurements, provenance and pins](docs/measurements.md), [reproducible releases](docs/reproducible-releases.md), [the GCP images](docs/gcp-images.md), [owner VMs](docs/owner-vm.md) and [the stage-0 protocol](docs/owner-vm-protocol.md), [BYOVM images](docs/cpu-byovm.md), [the GPU guest](docs/tee-gpu-vm-guide.md), [host launch](docs/host-launch.md) (QEMU confinement and the emulated board), [access configuration verification](docs/verify-access-config.md), [guest time and freshness](docs/guest-time-and-freshness.md), [bare-metal qualification](docs/baremetal-qualification.md) |
| | `LICENSE`, `NOTICE`, `LICENSES/` | The licence, and the licence texts of the third-party parts `NOTICE` lists |

## Licence

[PolyForm Shield 1.0.0](https://polyformproject.org/licenses/shield/1.0.0) (`LICENSE`): any use,
including commercial, except providing a product that competes with the software or with any
product Chutes or its affiliates provide using the software. The parts that come from other
projects keep their licence: the GPU evidence tool (`nvevidence/`, MIT), the edk2 patches and
firmware builds (BSD-2-Clause-Patent, with the OpenSSL and LZMA code they contain), the kernel
patches (GPL-2.0-only), the TDX predictor (`guest-tools/tdx-measure/`, Apache-2.0), the BIP-39
wordlist (MIT) and the published certificates and test vectors; `NOTICE` lists each one.
