# Building images

How to build every Chutes guest image class in this repository and predict its measurements: the
CPU and storage guests (`ansible/guest/playbooks/cpu-tee-vm.yml`), the GPU guest
(`guest-tools/scripts/gpu-artifact-workflow.py`), the owner-VM stage 0 and the BYOVM images. The
tools it runs, and the tools that capture, render and pin measurements, are indexed in
[guest-tools/README.md](../guest-tools/README.md). Terms (L0, host launcher, chute, ChuteFS, the
site) are defined in the [root README](../README.md#terms).

Reference: [build-host.md](build-host.md) (the build host),
[development-builds.md](development-builds.md) (development builds),
[measurements.md](measurements.md) (measurements, provenance and pins),
[gcp-images.md](gcp-images.md) (the GCP images) and
[reproducible-releases.md](reproducible-releases.md) (the two-builder reproduction).
[BUILD.md](../BUILD.md) covers the development environment and the tests.

## What a build establishes

- A build from a clean checkout of one commit, with the inputs its locks pin, reproduces the image
  and its predicted measurements. A managed CPU-family image records the commit, lock and trust
  anchors in its build identity.
- The build writes unsigned provenance. A release also needs two builders' matching signed records
  ([reproducible-releases.md](reproducible-releases.md)) and signed captures from real targets
  ([measurements.md](measurements.md#pins)).
- Hardware qualification is a separate step on real hosts
  ([baremetal-qualification.md](baremetal-qualification.md)).
- With the committed locks, any `private_mounts` build, an SEV-SNP build without a declared
  `sev-snp-measure` lock and the SEV-SNP GPU guest refuse to build.

## Build host

`cpu-tee-vm.yml` and `gpu-tee-vm.yml` seal the image on the build host, so the host needs the tools
below as well as the libvirt/QEMU stack that runs the build VM. [build-host.md](build-host.md)
covers the build VM, build speed, the optional package cache and snapshot mirror, and recovery from
a failed build.

| Need | Used by | Notes |
|---|---|---|
| KVM + libvirt (`virt-install`, `virsh`), `qemu-img`, the libvirt `default` NAT network | `roles/run-vm` | The build VM is libvirt domain `tdx-build` with a fixed MAC, address and disk, so one build runs per host at a time ([build VM](build-host.md#build-vm)). |
| `~/.ssh/id_ed25519` + `.pub` | `roles/run-vm` (`ssh_public_key_path`, `ssh_private_key_path`) | Reaches the transient build VM only; nothing of it is baked. |
| `ansible-core` with `community.general` and `ansible.posix` | every playbook | The first play of `cpu-tee-vm.yml` runs `guest-tools/scripts/cpu-build-identity.py` with Ansible's own interpreter (`ansible_playbook_python`), using its `cryptography` and PyYAML, and the build host's `git`. |
| `initramfs-tools` (`lsinitramfs`, `unmkinitramfs`) | `roles/dm-verity` | Regenerates the sealed initramfs, removes the `.random-seed` member Ubuntu's overlayroot hook writes and checks the unpacked fail-closed scripts against the role sources. |
| `zstd` | `roles/dm-verity` | Only when the guest's veritysetup has neither `--error-as-corruption` nor `--panic-on-error`: the role then decompresses the class kernel's `dm-verity.ko.zst` to confirm it carries `panic_on_error`. Every 26.04 class has the flag. |
| `virt-customize` (`libguestfs-tools`) | `roles/run-vm` | Offline preparation of the base cloud image before the first boot. |
| docker (rootless is fine) | `guest-tools/scripts/build-tdx-measure.sh` | Builds the predictor (`guest-tools/tdx-measure/`, from the chutes-tdx-measure submodule) in `rust:1.88.0-bookworm@sha256:af306cfa…` with `cargo build --locked`; every bare-metal TDX build of `cpu-tee-vm.yml` runs it. `-e tdx_measure_cache_dir=<dir>` reuses a built binary whose stored sha256 matches. The GPU `predict` stage takes a prebuilt binary (`--tdx-measure`). |
| `cosign` | `guest-image-provenance.py`, `cpu-artifact-workflow.py`, `gpu-artifact-workflow.py qualify\|finalize`, the record tools | Signs and verifies provenance, records and the static qualification. |
| Python 3.12 with this repository's dependencies (`make venv`) | every `guest-tools/scripts/*.py` | Run with `PYTHONPATH=host-tools/scripts` the scripts that import `chutes.guest` (the launch contracts). `gpu-artifact-workflow.py build` reads each `--extra-vars-file` overlay with PyYAML. |
| Outbound HTTPS to the apt mirror | build VM | Every class pins snapshot `20260901T000000Z`. |

## CPU-family images

`ansible/guest/playbooks/cpu-tee-vm.yml` builds the CPU and storage guests, on bare metal and on
Google Cloud. `ansible/guest/vars/cpu-release.yml` pins the Ubuntu 26.04 cloud image
(`release-20260823`) and Podman `5.7.0+ds2-3build1` by digest. Every image runs the kernel
`7.0.0-56.56`. That is newer than the apt snapshot, so its packages are pinned one by one. The sandbox
class pins them itself (`sandbox_kernel`, below). For every other class `native_kernel_packages` in
`ansible/guest/playbooks/group_vars/all.yml` has them, and `roles/common` installs them from those files:
the build VM boots the snapshot's kernel, and the last play removes that one from the finished Google Cloud
and CPU owner images (`guest-tools/scripts/remove-other-kernels.sh`), whose `/boot` holds the class kernel
alone. The
CPU build-input lock `guest-tools/build-inputs/cpu-1.22.10.json` pins the
CPython 3.13 archive, the Go toolchain and the guest-kernel build lock. It leaves the `chutes-mount`
helper `not-declared`, so a managed build with `private_mounts` (off by default) refuses to build.

The CPU-family images take their release label (`vm_version`) from `ansible/guest/VERSION` (1.22.10)
unless the inventory sets one, as the site inventories do (below).

### Inventories

The inventory selects the image; the playbook is the same for every image of a family.

| Inventory | `build_env` | Image |
|---|---|---|
| `inventory.cpu.yml` | `cpu` | Bare-metal TDX chute guest (direct boot) |
| `inventory.storage.yml` | `storage` | Bare-metal TDX ChuteFS storage guest (`storage_node: true`, which installs the storage node package `src/chutes-storage-node`) |
| `inventory.snp.yml` | `snp` | Bare-metal SEV-SNP chute guest (direct boot) |
| `inventory.storage-snp.yml` | `storage-snp` | Bare-metal SEV-SNP storage guest |
| `inventory.tdx-gcp.yml` | `cpu-gcp-tdx` | GCP TDX Confidential VM image (disk boot through a static `grub.cfg`) |
| `inventory.snp-gcp.yml` | `snp-gcp` | GCP SEV-SNP Confidential VM image (disk boot) |

`inventory.snp.yml` and `inventory.storage-snp.yml` keep the `not-declared` `sev-snp-measure` lock
(`guest-tools/requirements/sev-snp-measure.lock.json`), so their builds stop at the launch
measurement unless they pass `-e snp_measure_tool_lock=<declared lock>`; their `-vms` twins name a
declared lock.

The storage guest of a GPU host sets two measured options (`roles/storage-node/defaults/main.yml`):
`chutefs_model_cache_max_percent`, the share of the data volume that may hold model images (with it,
models are deleted when less than a tenth of the volume is free; without it the cache is capped at
100 GiB), and `chutefs_model_read_grants`, which serves a model file only to a holder of the node's own
grant or to another storage node. The site's storage inventories set the second one, and the Intel one,
which GPU hosts run, the first one (75). A model image always needs the grant.

These inventories bake the Chutes production validator identity (`wss://ws.chutes.ai`,
`registry.chutes.ai`). Each site inventory (its name carries `-vms`) builds its base inventory's
image for the site with the site validator's identity and managed-control URL, its own `build_env`
and the site's release label: the `vm_version` the site's images carry (`1.14.0+vms14`, and
`1.15.0` for the Intel TDX storage guest), which names
the image files, verity salt, provenance version and measurements. The build-input lock stays keyed
on `VERSION`. `guest-tools/site-trust/` holds the site's public trust files. The site inventories
also set:

- `chutes_send_client_cert_header: false`: the site validator's TLS front verifies the guest's
  attested client certificate itself.
- `guest_login_enabled: false`: the image has no guest login, the account with passwordless sudo on
  the guest's own sshd (:22). The owner's own access (the job's sshd on :2202 over WireGuard, the
  image and volume keys) does not use it.
- `scratch_memory_tags: true`, in the six chute-guest inventories (bare-metal TDX, the three
  bare-metal SEV-SNP families, GCP TDX and GCP SEV-SNP) and the GPU inventories: the container
  scratch keeps its integrity tags in guest memory. The storage inventories run no container and
  keep their scratch on disk alone.
- `chutefs_model_read_grants: true`, in the storage inventories. The guest images that read models
  from such a node send the grant.
- Bare-metal SEV-SNP: the firmware `firmware/OVMF.amdsev.fd`, the launch policy and processor model,
  and the declared lock `sev-snp-measure.vms.lock.json`. `inventory.snp-vms.yml` and
  `inventory.storage-snp-vms.yml` build for AMD Genoa; their `-turin-` and `-siena-` variants differ
  only in `build_env` and `snp_processor_model`. Each processor family is its own release channel of
  the site (`vms-genoa`, `vms-turin`, `vms-siena`).
- Google Cloud: the custody recipient (the agent receives a workload's secrets, released to the
  attested guest, before it starts the container), the key vault's release public key and a larger
  scratch partition.

The GPU inventories are site inventories as well ([GPU guest](#gpu-guest)).

The sandbox class builds through the same playbook (`sandbox_node: true`, the `sandbox-node` role
and the `inventory.sandbox-*.yml` inventories) with its own release label, `sandbox_release` in
`vars/cpu-release.yml`, and the build-input lock of that label; `tools/sandbox-image/build.sh` runs
its build. Its packages, and the document that describes the class, are in
`external/chutes-sandbox-runtime`.

The sandbox images run Ubuntu's signed kernel `7.0.0-56.56` as packaged (`sandbox_kernel` in
`vars/cpu-release.yml`). It is newer than the apt snapshot of the other packages, so its packages are
pinned one by one. `roles/run-vm` installs them offline before the build VM's first boot, removes the
base image's kernel with its modules, headers and metapackages, and refuses a disk that is not left
with exactly this kernel.

A sandbox offers TCP and UDP. `/etc/modprobe.d/chutes-sandbox-protocols.conf` refuses every other protocol
module a socket call can load through the families of the sandbox's seccomp profile, and the build checks that
list against the kernel's `modules.alias`: a kernel that lists a further one stops the build until the file
refuses it or the role keeps it.

A debug image comes from `debug_build: true` in an overlay outside the checkout and is named
`<VERSION>-debug.qcow2`. A TDX debug build also sets `force_dm_verity: true`, which `rtmr3-measure`
requires.

### Trust inputs

Pass each as a path. A file inside the checkout must be committed: an untracked one marks the tree
unclean (the [build identity](measurements.md#build-identity)). The site's trust files are committed
in `guest-tools/site-trust/`; a rebuild of a site image passes those, and any other build passes its
own.

| Variable | Consumed by | Required when |
|---|---|---|
| `chutes_validator_ca_src` | `roles/chutes-agent` (the validator TLS CA baked into the guest) | every non-debug build |
| `chutes_cosign_pubkey_src` | `roles/chutes-agent` (the chute image signature root) | every build |
| `chutes_validator_pubkey_src` | `roles/chutes-agent` (the validator launch-config public key, baked at `/etc/chutes-agent/validator-launch.pub`), and `roles/chutes-provision` when `owner_connect` is true | every build with chutes-agent |
| `chutes_managed_control_url` | `roles/chutes-agent` (the HTTPS origin, `https://host[:port]`, of the Chutes validator API the agent calls, baked at `/etc/chutes-agent/managed-control-url`) | every build with chutes-agent (the `*-vms` inventories commit it) |
| `guest_python_archive_src` | `roles/guest-services` (the CPython 3.13 archive, checked against the lock's `cpython-3.13-archive` entry) | every build |
| `guest_kernel_bzimage_src` | `roles/common` (the reproduced [guest kernel](#guest-kernel), checked against the `expected_sha256` of `guest-tools/build-inputs/kernel-7.0.0-56.56.json`) | every managed bare-metal build, which refuses without it (GCP builds and owner builds, BYOVM and stage 0, keep Ubuntu's kernel) |
| `provenance_cosign_key_src` | the in-run signing step (`cpu_pipeline_phase=sign-in-run` only) | a development build that signs in-run; the default `prepare` phase never reads it |
| `gce_firmware_index_path` | the GCP prepare phase | every GCP build ([firmware index](gcp-images.md#firmware-index)) |

### Build command

`$TRUST` holds the trust files under the names `guest-tools/site-trust/` uses (`validator-ca.crt`,
`validator-launch.pub`, `chute-image-cosign.pub`): that directory for a site image, a directory
outside the checkout for any other build. `$INPUTS` is a directory outside the checkout that holds
the other out-of-tree inputs.

```bash
cd ansible/guest
PYTHONDONTWRITEBYTECODE=1 NO_CACHE=true ansible-playbook -i inventory.cpu.yml playbooks/cpu-tee-vm.yml \
  -e auto_approve=true \
  -e chutes_validator_ca_src="$TRUST/validator-ca.crt" \
  -e chutes_validator_pubkey_src="$TRUST/validator-launch.pub" \
  -e chutes_cosign_pubkey_src="$TRUST/chute-image-cosign.pub" \
  -e chutes_managed_control_url=https://<validator API origin> \
  -e guest_python_archive_src="$INPUTS/cpython-3.13.tar.gz" \
  -e guest_kernel_bzimage_src="$INPUTS/kernel/vmlinuz-7.0.0-56-generic"
```

Use `-i inventory.storage.yml` or another of the [inventories](#inventories) for the other classes
(same trust inputs; GCP adds `-e gce_firmware_index_path=<index>` and needs no bzImage).

`NO_CACHE=true` discards the prepared-image cache, which a managed non-debug build requires;
`auto_approve=true` skips the confirmation pause. `PYTHONDONTWRITEBYTECODE=1` stops Python from
writing a `__pycache__` beside the playbooks' lookup plugin before the first play records the build
identity; such a file makes the identity record `tree_clean: false`.
`cpu-build-identity.py ignored-copied-files --repository-root .` lists ignored files a checkout
already holds.

The build writes unsigned canonical `<V>.provenance.json` for the two-builder reproduction
(`cpu_pipeline_phase=prepare`, the default) and needs no signing key.
`cpu-artifact-workflow.py finalize` signs it once a matched, signed comparison exists
([reproducible-releases.md](reproducible-releases.md)). In-run signing and `--allow-development`
are development options ([development-builds.md](development-builds.md)).

### Guest kernel

`guest_kernel_bzimage_src` (a GPU build's `--kernel-bzimage`) is the kernel the lock
`guest-tools/build-inputs/kernel-7.0.0-56.56.json` declares. It is rebuilt from the Ubuntu source package
`linux_7.0.0-56.56.dsc` (with the two files
the lock names, in one directory) and the official `linux-modules` and `linux-image` debs of
`7.0.0-56-generic`. First build the lock's toolchain image with `make toolchain` in
[chutes-guest-boot](https://github.com/chutesai/chutes-guest-boot); both modes run it by digest with
`--pull=never --network=none`. From the repository root:

```bash
LOCK=guest-tools/build-inputs/kernel-7.0.0-56.56.json
python3 guest-tools/kernel/build-reproducible.py --mode inputs --lock $LOCK --source <source dir> \
  --modules-deb <linux-modules deb> --image-deb <linux-image deb> --output "$INPUTS/kernel-inputs"
python3 guest-tools/kernel/build-reproducible.py --mode reproduce --lock $LOCK --source <source dir> \
  --inputs "$INPUTS/kernel-inputs" --output "$INPUTS/kernel"
```

`--mode reproduce` writes `vmlinuz-7.0.0-56-generic` and refuses a bzImage whose digest is not the
lock's.

Every image refuses the SCTP and SMC kernel modules (`/etc/modprobe.d/chutes-no-sctp-smc.conf`), so a
customer's container in a managed guest can't open an SCTP or SMC socket. In an owner VM with a stage 0
([owner-vm.md](owner-vm.md)) this holds until the handover; the owner's system has module settings of its own.

## GPU guest

The GPU guest is one platform-only dm-verity image that runs one GPU workload per guest (the L0
capability `gpu_per_workload_td_v1`; [tee-gpu-vm-guide.md](tee-gpu-vm-guide.md) describes the
guest). It builds for bare-metal TDX with `inventory.tdx-vms-gpu.yml`. The SEV-SNP recipe
(`inventory.snp-vms-gpu.yml`, `--tee-type sev-snp`) is in the tree, but its contract
`gpu-platform-launch-profiles.sev-snp.json` has no active profile and `snp-platform-tables.26.04.json`
has no GPU section, so an SEV-SNP GPU build stops when it seals the image ("no SEV-SNP GPU shape is
committed"). Both GPU inventories bake the vms.chutes.ai site validator's identity. The TDX
inventory also names the Chutes production validator (`chutes_prod_compat_validator_ss58s`): a guest
whose signed boot claims name it runs an official Chutes chute instead of an owner's workload.

`gpu-artifact-workflow.py` builds it: it runs `playbooks/gpu-tee-vm.yml` with the inventory and passes
`-e vm_version=1.15.0`, the only `vm_version` the GPU playbook and the `gpu-artifact` role admit. The
workflow writes a build binding, a JSON record of the build's source manifest, its build inputs and
any extra-vars overlay or owner application, and the image installs it at
`/etc/chutes-gpu/build-binding.json`. A build whose binding names an overlay or an owner application
gets no release provenance. The workflow derives the binding from the overlays it passes and refuses
an overlay that sets a pipeline argument ([development-builds.md](development-builds.md)); a direct
`ansible-playbook` build supplies its own binding, which is then the builder's statement.

### Source contract

`playbooks/gpu-tee-vm.yml` and `roles/gpu-artifact/tasks/main.yml` refuse a build that breaks any of
these:

- `vm_version == 1.15.0`, the GPU guest's release label, which the workflow passes (`ansible/guest/VERSION`
  is the CPU line's 1.22.10);
- the Ubuntu 26.04 base and `apt_mirror == https://snapshot.ubuntu.com/ubuntu/20260901T000000Z`;
- `debug_build` false, `force_dm_verity`, `verity_external_scratch`, `rtmr3_gpu_platform_only` (TDX)
  and `no_cache == 'true'`;
- a build binding: `gpu-artifact-workflow.py` writes the canonical preimage (`gpu_build_binding_src`)
  and its digest, and the image installs it at `/etc/chutes-gpu/build-binding.json`, so the sealed
  root names the source manifest, the build inputs and any overlay. A direct `ansible-playbook`
  build supplies its own preimage;
- the NVIDIA driver `595.112.13-1ubuntu1`, the container toolkit `1.19.1-1`, and the GPU inventories'
  validator identity and managed-control origin.

| Input | Role |
|---|---|
| `guest-tools/build-inputs/gpu-1.15.0.json`, `gpu-snp-1.15.0.json` | build-input locks (TDX, SEV-SNP): `apt_snapshot` and every deb, image and archive digest; `gpu-resolved-build-inputs.py` checks the resolved manifest against them |
| `host-tools/scripts/chutes/guest/gpu-platform-launch-profiles.json` (SEV-SNP: `gpu-platform-launch-profiles.sev-snp.json`) | the platform profile contract (`chutes.gpu-platform-profile-contract.v1`), installed into the guest at `/etc/chutes-gpu/gpu-platform-launch-profiles.json`. The TDX document's active profiles are `h200-8gpu`, with the 8-GPU Protected-PCIe shape `h200-8gpu-8gpu-n00001111`, and `h200-8gpu-spt`, one GPU per VM, with the shapes `h200-8gpu-spt-1gpu-n0` and `h200-8gpu-spt-1gpu-n1`; the SEV-SNP document has none |
| `host-tools/scripts/chutes/guest/gpu-platform-launch-profiles.rtxpro6000.json` | the contract of the images for the RTX PRO 6000 (Intel TDX): one GPU per VM. They are built from a commit that has this document in place of `gpu-platform-launch-profiles.json` and no other change |
| `ansible/guest/roles/rtmr3-measure/files/tdx-measure-gpu-platform.json` | the RTMR3 measured-path list of the platform chain |
| `guest-tools/tdx-measure/` | the predictor source: a link to `external/chutes-tdx-measure/platform-predictor`, the `chutesai/chutes-tdx-measure` submodule at the commit this repository records; `CHUTES-UPSTREAM.md` lists its changes from upstream |

The apt snapshot must agree in the build-input lock (`apt_snapshot`), the inventory (`apt_mirror`)
and the assert in `roles/gpu-artifact/tasks/main.yml`. A kernel past what that snapshot holds needs
its packages in `native_kernel_packages`; without them the build VM has "no available installation
candidate". The build VM keeps running the base image's kernel: the driver is built for the class's
kernel by name, after the headers of every other kernel are purged.

### Stages

The stages are `gpu-artifact-workflow.py` commands, run in order from a clean checkout. `$SOURCE` is
the `source` stage's output directory, `$GUEST` the build's output directory
(`out/image/gpu`; SEV-SNP: `out/image/gpu-snp`), `$TRUST` the trust files of the
[build command](#build-command) and `$V` the version (`1.15.0`).

1. **source**: `gpu-artifact-workflow.py source --launch-public-key $TRUST/validator-launch.pub
   --launch-key-epoch 1 --output $SOURCE` writes the source manifest and the resolved build-input
   manifest (`gpu-1.15.0.source-manifest.json`, `gpu-1.15.0.resolved-build-inputs.json`). It hashes
   the tree: any change between `source` and `build` fails the build.
2. Check that the tree is clean: `git status --porcelain` is empty and
   `cpu-build-identity.py ignored-copied-files --repository-root .` names no file.
3. **build**: `gpu-artifact-workflow.py build --validator-ca $TRUST/validator-ca.crt
   --launch-public-key $TRUST/validator-launch.pub --launch-key-epoch 1 --cosign-public-key
   $TRUST/chute-image-cosign.pub --build-inputs $SOURCE/gpu-1.15.0.resolved-build-inputs.json
   --source-manifest $SOURCE/gpu-1.15.0.source-manifest.json --kernel-bzimage <the class kernel
   lock's reproduced bzImage> --python-archive <the CPython 3.13 archive>
   --nvevidence-python-archive <the CPython 3.12.4 archive>`, run with `PYTHONDONTWRITEBYTECODE=1`.
   Output: `$GUEST/$V.qcow2`, `.qcow2.roothash`, `.vmlinuz`, `.initrd`, `.tdx-cmdline.platform`,
   `.rtmr3.platform`, `.source-manifest.json`. The platform sidecar of a TDX build without
   [diagnostics](development-builds.md#gpu-diagnostics) is exactly the nine-token line
   `root=/dev/mapper/verity-root verity.roothash=<hash> fastboot panic=1 systemd.import_credentials=no systemd.ssh_auto=no ro management_mode=platform efi=noruntime`;
   an SEV-SNP GPU sidecar would add one `chutes.platform_tables=<set>` token from
   `guest-tools/snp-platform-tables.26.04.json`; that file has no GPU section, so the build refuses
   at this step.
4. **prediction inputs**: needs the `filesystem.squashfs` of the exact L0 release the guest will boot
   on (the prediction depends on the QEMU and firmware bytes it ships). `gpu-prediction-inputs.py
   --l0-squashfs <L0>/filesystem.squashfs --kernel $GUEST/$V.vmlinuz --initrd $GUEST/$V.initrd
   --platform-cmdline $GUEST/$V.tdx-cmdline.platform --output <inputs dir>` refuses an existing
   output directory, validates the embedded host manifest, the packaged QEMU/TDVF bytes and the
   contract named by its `qemu_distribution`, and writes `launch-environments.json`, `metadata/` and
   `input-binding.json`. A new L0 release (new QEMU/TDVF bytes or contract) needs new prediction
   inputs and a new prediction: the guest artifacts can be reused, the qualification cannot.
5. **predict**: `gpu-artifact-workflow.py predict --image $GUEST/$V.qcow2 --kernel … --initrd …
   --roothash $GUEST/$V.qcow2.roothash --rtmr3-platform $GUEST/$V.rtmr3.platform --tdx-measure
   <pinned binary> --metadata-dir <inputs>/metadata --launch-environments
   <inputs>/launch-environments.json --output <predictions>/gpu-$V.predicted-measurements.json`
   (the active profile's shapes). An SEV-SNP build uses `snp-predict` (`--image --kernel
   --initrd --cmdline --roothash --ovmf --snp-launch-contract --snp-measure-tool-lock
   --launch-environments --processor-model --output`): one launch digest per active shape.
6. **qualify** (static, non-release): `gpu-artifact-workflow.py qualify --image … --prediction …
   --source-manifest $GUEST/$V.source-manifest.json --target-profile-id h200-8gpu
   --signing-key <cosign key> --output <qdir>/gpu-$V.static-qualification.json --signature-output
   <…>.sig`, with `COSIGN_PASSWORD` read from a file (`IFS= read -r`). The [static
   qualification](measurements.md#gpu-static-qualification) is not release provenance, and its
   signing key is not a provenance key: a validator trusts only the provenance keys it is
   configured with. `cosign verify-blob --key <qualification public key> --signature
   gpu-$V.static-qualification.json.sig --insecure-ignore-tlog gpu-$V.static-qualification.json`
   verifies it.
7. **Release.** After every shape has real target quote/CCEL (or SEV-SNP report) evidence,
   `capture --prediction … --measurement-name … --cert … --output …` records one target capture and
   `evidence --prediction … --evidence-dir …` checks the set. The release operator then prepares the
   provenance once, with the arguments `finalize` passes plus `--prepare-only`:

   ```bash
   guest-image-provenance.py --prepare-only --role gpu --provider bare-metal --tee-type tdx \
     --debug-build false --debug-logging false --image $GUEST/$V.qcow2 \
     --predicted-gpu-measurements <prediction> --version 1.15.0 \
     --source-manifest $GUEST/$V.source-manifest.json --source-manifest-sha256 <its sha256> \
     --gpu-hardware-evidence-dir <evidence dir> --output <dir>/$V.provenance.json
   ```

   Each builder checks that this file names its own image, prediction and source manifest, and signs
   a build record over it with `build-record.py`
   ([reproducible-releases.md](reproducible-releases.md), step 3). `reproduce --record …
   --record-signature … --builder-keys … --output … --signature-output … --signing-key …` compares
   the two records. `finalize --image … --prediction … --source-manifest … --evidence-dir …
   --reproduction … --reproduction-signature … --reproduction-public-key …
   --reproduction-builder-keys … --signing-key … --output … --signature-output …` writes signed
   schema-v4 provenance (SEV-SNP: v5).

## Owner-VM stage 0

[owner-vm.md](owner-vm.md) describes stage 0 and the owner VMs that boot it. One playbook,
`playbooks/owner-vm-stage0.yml`, builds every backend by inventory: bare-metal TDX or SEV-SNP and GCP
SEV-SNP or TDX. It never runs `cpu-tee-vm.yml`, chutes-agent, chutes-provision, the attestation
service or `guest-login.yml` (sudo). From `ansible/guest`:

```bash
NO_CACHE=true PYTHONDONTWRITEBYTECODE=1 ansible-playbook -i inventory.cpu.yml     playbooks/owner-vm-stage0.yml -e @inputs.yml   # bare-metal TDX
NO_CACHE=true PYTHONDONTWRITEBYTECODE=1 ansible-playbook -i inventory.snp.yml     playbooks/owner-vm-stage0.yml -e @inputs.yml   # bare-metal SEV-SNP
NO_CACHE=true PYTHONDONTWRITEBYTECODE=1 ansible-playbook -i inventory.snp-gcp.yml playbooks/owner-vm-stage0.yml -e @inputs.yml   # GCP SEV-SNP
NO_CACHE=true PYTHONDONTWRITEBYTECODE=1 ansible-playbook -i inventory.tdx-gcp.yml playbooks/owner-vm-stage0.yml -e @inputs.yml   # GCP TDX
```

`-e owner_vm_stage0_gpu=true` on the bare-metal TDX command builds the stage 0 of a VM with NVIDIA GPUs
([owner-vm.md](owner-vm.md#a-vm-with-nvidia-gpus)). It boots the locked line of the GPU owner images
([cpu-byovm.md](cpu-byovm.md)), and the build predicts no measurements for it: `tdx-predict-measurements.py --role gpu --owner-vm` does, once per GPU shape.

`PYTHONDONTWRITEBYTECODE=1` keeps Ansible from writing bytecode under `ansible/guest`, which the build
identity would record as an unclean tree and a production stage 0 refuses (see the
[build command](#build-command)).

Every play carries the owner class (`owner_vm_stage0`, `chutes_byovm`, `chutes_owner_kernel_lockdown`,
`cpu_only`, `owner_connect: false`, `verity_external_scratch: true`, `debug_build: false`) and its own
`build_env` (`owner-vm-stage0-tdx`, `-gpu-tdx`, `-snp`, `-gcp-snp` or `-gcp-tdx`), so outputs never share a
managed class's directory. Before the build VM starts, the first play refuses:

- a release name that does not match `s0-...`, or a backend other than bare metal or GCP (an
  inventory without `provider` is bare metal);
- a build without `NO_CACHE=true` or with a build checkpoint;
- an override of any class value (an extra-var outranks a play var, so each is asserted), a CPython
  digest other than the committed lock's, and an extra-var whose name or value is a Jinja template;
- an extra-var that names a value the build derives itself (the build identity, the checkpoint and
  CPython digest checks, the dm-verity, vTPM quoter and kernel-lock facts, and the registers the
  stage-0 and seed roles' gates compare).

`cpu-tee-vm.yml` and `gpu-tee-vm.yml` refuse `owner_vm_stage0`: only this playbook selects the class.

| Input | Backend | Meaning |
|---|---|---|
| `owner_vm_stage0_release` | all | the release name in the catalog (`s0-...`, e.g. `s0-2604.1`) |
| `owner_vm_claim_token_key_srcs` | all (GCP must set it) | P-256 public keys (PEM) that sign claim tokens; bare metal defaults to `[chutes_validator_pubkey_src]` |
| `chutes_managed_control_url`, `chutes_vm_api_ca_src` | bare metal | the Chutes validator's origin and CA for the attested client (registration, heartbeat, `ready`, `seal`) |
| `chutes_vm_launch_key_id`, `chutes_validator_pubkey_src` | bare metal | the validator launch key that signs the launch claims on the config disk |
| `guest_python_archive_src` | all | the locked CPython archive (its digest comes from the lock) |
| `nvevidence_python_archive_src` | a GPU stage 0 | the CPython 3.12 archive of NVIDIA's evidence runtime (its digest comes from the GPU guest's lock) |
| `apt_mirror` | all | the pinned apt snapshot (the seed is part of the measured root) |
| `apt_fetch_base_url` | all (optional) | a build-time mirror of that snapshot; the build fetches through it and seals `apt_mirror`; not a build input |
| `owner_vm_stage0_channel` | all | `development` (the default) or `production` ([production builds](#production-builds)) |
| `gce_firmware_index_path` | GCP | a `chutes.gce-firmware-index.v1` firmware index (required); `gcp_prediction_rows`, `gcp_uefi_defaults_era`, `gcp_reference_build`, `gcp_secure_boot` optional. GCP TDX rows name an owner VM's topology: `4=c3-standard-4:pd1`, `8=c3-standard-8:pd1`, and for an owner VM with a data volume also `4=c3-standard-4:pd2`, `8=c3-standard-8:pd2`, each beside its size's pd1 row |
| `snp_ovmf_path`, `snp_launch_policy`, `snp_measure_tool`, `snp_measure_tool_lock` | bare-metal SNP | the firmware, launch policy and `sev-snp-measure` tool of the launch-digest matrix and launch contract; the lock must be a declared one (`inventory.snp.yml` keeps the `not-declared` default, which refuses; the site uses `guest-tools/requirements/sev-snp-measure.vms.lock.json`) |

### Stage-0 outputs

- Every build writes `<base>.build-identity.json` (`chutes.owner-vm-stage0-build-identity` v1, from
  `cpu-build-identity.py owner-vm-stage0` in the first play): the checkout's commit and clean flag,
  the committed lock's digest, the release, backend, TEE and channel, the claim-token keys and, on
  bare metal, the launch key and the Chutes validator's CA and origin. The stage-0 role refuses to
  bake anything that differs from it.
- Bare metal: the sealed qcow2 with its direct-boot sidecars (`.vmlinuz`, `.initrd`,
  `.tdx-cmdline`/`.snp-cmdline`, checksums), and the TDX direct-boot prediction
  (`tdx-predict-measurements.py --owner-vm`, whose RTMR3 is the register's boot-time baseline) or
  the SNP launch matrix and launch contract.
- GCP: the sealed disk with the static GCP `grub.cfg`, the sealed `.gcp-kernel`/`.gcp-initrd`/
  `.gcp-cmdline`, the root's `dbxupdate_x64.bin`, `.gcp-inputs.json` and `.gcp-prediction.json`
  from `owner-vm-stage0-gcp-predict.py`. Its GCP TDX rows are the owner VM's topologies: `pd1`
  (boot plus the `owner-os` NVMe disk, whatever the disk's name or size) and `pd2` (with one data
  volume); the prediction adds the boot-order variants as RTMR0 alternatives. The publication step
  only exports (`export-gce-image.sh`) and uploads.

### Production builds

The site's stage 0 (vms.chutes.ai) is built from the same commit with its own keys and
`-e owner_vm_stage0_channel=production`. `cpu-build-identity.py owner-vm-stage0` then requires a
clean tree and records `dev_identity: false`; a development build records `dev_identity: true`.
A production identity's anchors must be the site's, by two committed files in
`guest-tools/owner-vm-stage0-anchors/` (read by `guest-tools/scripts/owner_vm_stage0_anchors.py`):

- `dev-anchors.json` (`chutes.owner-vm-stage0-dev-anchors` v2): the development stack's anchors,
  each by digest only (key ids, key and CA file digests, CA certificate digests, control origins,
  validator hosts and ss58s, `send_client_cert_header`). A production identity naming any of them
  is refused. The managed CPU-family images read the same list: a managed build with any dev
  anchor records `dev_identity: true`.
- `production-reference.json` (`chutes.owner-vm-stage0-production-anchors` v1): its `backends` map
  `gcp` and `bare-metal` to exactly the `trust_anchors` block a production identity of that
  backend records. A production identity's `trust_anchors` must equal its backend's block; a
  reference in `state: none`, a missing file or a backend the reference does not name refuses the
  production build.

The identity tool reads both from `HEAD` (the working copy must equal it), and the GCP prediction
tool re-checks a production identity against its own checkout's files. A consumer of the label
compares a stage-0 identity's anchors with the reference rather than relying on `dev_identity`
alone.

## BYOVM images

[cpu-byovm.md](cpu-byovm.md) describes the BYOVM images, their measurement and their runtime. A
BYOVM image records no build identity and no managed provenance: the owner measures it with
`guest-tools/scripts/vm-artifact-measure.py` and signs it with `chutes vm sign` from the
[vms SDK](https://github.com/chutesai/chutes-vm-sdk) ([cpu-byovm.md](cpu-byovm.md#measure)).

### CPU BYOVM image

`playbooks/cpu-byovm.yml` runs `cpu-tee-vm.yml` (the CPU direct-boot and dm-verity pipeline) with
`chutes_byovm: true` and the `chutes-vm-guest` role, on bare metal: `inventory.cpu.yml` builds the
TDX image, `inventory.snp.yml` the SEV-SNP one, which also needs
`-e snp_measure_tool_lock=<declared lock>`:

```bash
cd ansible/guest
PYTHONDONTWRITEBYTECODE=1 NO_CACHE=true ansible-playbook -i inventory.cpu.yml playbooks/cpu-byovm.yml \
  -e @/path/to/owner-build.yml
```

The owner overlay (`owner-build.yml`) carries the inputs the `chutes-vm-guest` role's first task
asserts, the CPython archive and the [trust inputs](#trust-inputs):

- `chutes_vm_application_src` with its `chutes_vm_application_sha256`, which
  `python3 ansible/guest/roles/chutes-vm-guest/files/validate-application-entrypoint.py --application-dir DIR`
  prints, and `chutes_vm_application_entrypoint` (below `/opt/application/`). A file that its group or others
  can write is refused, and Ubuntu's default umask creates files like that: `chmod -R go-w DIR` first;
- `chutes_managed_control_url`, `chutes_vm_api_ca_src`, `chutes_validator_pubkey_src` (the launch
  public key, which also verifies provisioning tokens), `chutes_vm_launch_key_id` and
  `chutes_vm_launch_key_epoch`;
- `guest_python_archive_src` with its `guest_python_archive_sha256`;
- optionally the measured `chutes_vm_ssh_enabled`, which must match the signed artifact's
  capability. The kernel lock is on ([kernel lockdown](cpu-byovm.md#kernel-lockdown)).

### GPU owner image

`gpu-artifact-workflow.py build --owner-vm` (TDX only) selects `playbooks/gpu-byovm.yml`, which
composes the GPU build with the owner VM integration. It keeps the locked Ubuntu 26.04 base and the
archive kernel (an owner build does not install the locked bzImage and refuses `--kernel-bzimage`),
the NVIDIA driver, NVML and NVIDIA evidence packages, and takes both CPython archives with the
digests its overlay supplies. The driver supplies `libcuda`; the build installs no CUDA toolkit,
PyTorch or other application framework, so the owner provides any application runtime in the
application directory.

```bash
PYTHONDONTWRITEBYTECODE=1 python3 guest-tools/scripts/gpu-artifact-workflow.py build \
  --owner-vm --application-dir /absolute/path/to/owner-application \
  --application-entrypoint /opt/application/run \
  --validator-ca "$TRUST/validator-ca.crt" \
  --launch-public-key "$TRUST/validator-launch.pub" --launch-key-epoch 1 \
  --cosign-public-key "$TRUST/chute-image-cosign.pub" \
  --build-inputs "$SOURCE/gpu-1.15.0.resolved-build-inputs.json" \
  --source-manifest "$SOURCE/gpu-1.15.0.source-manifest.json" \
  --python-archive /absolute/path/to/cpython-3.13-install_only_stripped.tar.gz \
  --nvevidence-python-archive /absolute/path/to/cpython-3.12.4-install_only_stripped.tar.gz \
  --extra-vars-file /absolute/path/to/owner-build.yml
```

The owner overlay (`owner-build.yml`) supplies the two archives' digests
(`guest_python_archive_sha256`, `nvevidence_python_archive_sha256`), `chutes_managed_control_url`
and the validator identity, `chutes_vm_ssh_enabled` when owner SSH is needed and, for private
ChuteFS, `private_mounts: true` with `private_mount_binary_path` and `private_mount_binary_sha256`.
Debug, serial-journal and client-certificate-header options stay false. The CPU owner switch
`chutes_owner_kernel_lockdown` is refused here: a GPU owner build that sets it true stops at the
first play, because the DKMS-built NVIDIA modules are not signed by a key the TD kernel trusts.

The application directory must hold only the application's files. The builder refuses symlinks,
hardlinks, special files, traversal and writable or privileged modes, and binds the bytes and modes
into the build binding. [cpu-byovm.md](cpu-byovm.md#gpu-owner-vms) describes the guest
at run time.

Outputs land in `out/image/gpu-byovm/1.15.0.*`, with the direct-boot sidecars and a
`.qcow2.build-mode` owner marker. These are owner artifacts: continue with the vms SDK's
`chutes vm measure`, `sign`, `register`, `upload` and `publish`
([chutes-vm-sdk](https://github.com/chutesai/chutes-vm-sdk)); the managed `predict`, `qualify` and
`finalize` stages refuse an image with the marker.

## Outputs

The build boots a transient build VM, installs the guest roles in it, then seals the root with
dm-verity and predicts the measurements on the build host.
`ansible-playbook -i <inventory> playbooks/cpu-tee-vm.yml --list-tasks` lists the plays in order.

Outputs land in `out/image/<build_env>/` (`img_dir/build_env` in `group_vars/host.yml`),
named after `vm_version` (`ansible/guest/VERSION` unless the inventory sets a release label):

| File | Producer | Meaning |
|---|---|---|
| `<V>.qcow2`, `<V>.qcow2.sha256` | finalize + dm-verity + checksum step | the sealed image |
| `<V>.qcow2.roothash` | dm-verity role | verity root hash (also in the command line) |
| `<V>.vmlinuz`, `<V>.initrd` (+ `.sha256`) | dm-verity role | direct-boot kernel and the scrubbed initramfs |
| `<V>.tdx-cmdline` / `<V>.snp-cmdline` (each + `.sha256`) | dm-verity role | the exact [measured command line](measurements.md#measured-command-line), e.g. `root=/dev/mapper/verity-root verity.roothash=<hash> fastboot panic=1 systemd.import_credentials=no systemd.ssh_auto=no ro` (GPU platform sidecars append ` management_mode=platform efi=noruntime`; managed CPU images, and a CPU owner image unless built with `chutes_owner_kernel_lockdown: false`, append the managed kernel tokens ` lockdown=integrity module.sig_enforce=1` right after `ro`, never a managed GPU image; that CPU owner image, except the owner-VM stage 0, then appends ` module_blacklist=vfio,uio,nouveau sysctl.kernel.kexec_load_disabled=1`; debug builds then append ` console=ttyS0,115200n8`) |
| `<V>.rtmr3` | dm-verity role (`rtmr3-predict.py`) | predicted RTMR3 including the root-hash extend |
| `<V>.tdx-measurements.json` | `tdx-predict-measurements.py` | the predicted matrix (1/2/4/8 vCPU × 8/16/32/64 GiB) for `--role cpu\|storage` |
| `<V>.build-identity.json` | `cpu-build-identity.py` (first play, managed builds only) | the [build identity](measurements.md#build-identity) (`chutes.cpu-build-identity` v1) the provenance embeds as `build_identity` |
| `<V>.rootfs-manifest.json` | `deterministic-seal` role (`reconstruct-rootfs.py`) | the sealed root's file manifest the provenance checks |
| `<V>.provenance.json` (+ `.sig` once signed) | `guest-image-provenance.py` | schema-2 image provenance |
| `<V>.snp-measurement`, `<V>.snp-measurements`, `<V>.snp-launch-contract.json` | SEV-SNP plays | offline launch digests (default class / per-vCPU matrix) and the launch inputs the provenance binds |
| `<V>.gcp-inputs.json`, `<V>.gcp-prediction.json` | GCP prepare phase (`gcp-predict-measurements.py`) | the sealed disk's digest manifest and the prediction (`chutes.gcp-measurement-prediction.v1`; PCR7/RTMR0 from the payload of the root's signed `dbx` update, which every boot measures) |
| `dbxupdate_x64.bin` | GCP prepare phase | the sealed root's signed `dbx` update (`/usr/share/secureboot/updates/dbx/dbxupdate_x64.bin`, byte for byte; its sha256 the prediction's `dbx_update_sha256`): the image's `dbx` initial state, which the exporter checks and registers ([gcp-images.md](gcp-images.md#export)) |
| `<V>.gcp-kernel`, `<V>.gcp-initrd`, `<V>.gcp-cmdline` | GCP prepare phase | the sealed `/boot` pair and the command line of its static `grub.cfg` (one entry, no `grubenv`), checked against the prediction |
| `<V>.dev-build-record.json` (+ `.sig`) | `build-checkpoint.py record` | a checkpoint-resumed development build's signed record ([development-builds.md](development-builds.md#checkpoint-builds)) |

## Verify

`make venv && make test && make verify` runs every hardware-free check ([BUILD.md](../BUILD.md)
lists the tools they need).
`PYTHONPATH=host-tools/scripts .venv/bin/python guest-tools/scripts/render-gpu-platform-contract.py --contract host-tools/scripts/chutes/guest/gpu-platform-launch-profiles.json --check`
checks the GPU contract. On a KVM build host, two builds from one commit produce identical `.initrd`
and `.tdx-cmdline`, `lsinitramfs <initrd> | grep -cx .random-seed` prints `0`, and the offline
re-prediction reproduces `<V>.tdx-measurements.json` byte for byte:

```bash
V=$(cat ansible/guest/VERSION)   # or the inventory's vm_version, e.g. 1.14.0+vms14
python3 guest-tools/scripts/tdx-predict-measurements.py \
  --image out/image/cpu/$V.qcow2 --firmware firmware/OVMF.inteltdx.fd \
  --kernel out/image/cpu/$V.vmlinuz --initrd out/image/cpu/$V.initrd \
  --cmdline out/image/cpu/$V.tdx-cmdline --verity-roothash out/image/cpu/$V.qcow2.roothash \
  --rtmr3 out/image/cpu/$V.rtmr3 --tdx-measure-binary guest-tools/tdx-measure/target/chutes/tdx-measure \
  --role cpu --version $V --work-dir out/tdx-work --output out/$V.tdx-measurements.json
```

It reads the launch contract from `host-tools/scripts/chutes/guest/tdx-launch-profiles.json`
(Ubuntu 26.04, QEMU `1:10.2.1+ds-1ubuntu3.4+chutes2`, `pc-q35-10.2`, 16 profiles) and passes that release and
package version to `tdx-measure`. With one `--profile`, `--verified-quote <quote>` also compares the
prediction with a real quote from a host of that release. An SEV-SNP build's pins are rendered from
its signed provenance with `snp-matrix-pins.py` ([Pins](measurements.md#pins)).

## Release

A release is built by two builders from one commit; each signs a record of its build, and
`finalize` signs the provenance only with a signed, matched comparison of the two records
([reproducible-releases.md](reproducible-releases.md)). Pins come from the prediction and the signed
provenance and are checked by signed captures from real targets ([Pins](measurements.md#pins); GCP:
[gcp-images.md](gcp-images.md)). [The release rule](measurements.md#release-rule) says when a version must change.
