# Measurements, provenance and pins

What a guest build records about itself, what its measured boot covers on Intel TDX and AMD SEV-SNP,
and how release pins are made. The GCP images are in [gcp-images.md](gcp-images.md); the builds are in the
[build guide](building-images.md).

## Build identity

Before the build VM starts, the first play of every managed CPU-family build runs
`cpu-build-identity.py`, which writes `<V>.build-identity.json` with:

- the commit and `tree_clean` of the checkout;
- the digest of the CPU build-input lock at that commit;
- the trust anchors the chutes-agent role bakes: launch key id and digest, validator CA and cosign
  key digests, managed-control origin, validator ss58, socket origin and registry;
- `dev_identity`.

The owner-VM stage 0 records its own identity (`cpu-build-identity.py owner-vm-stage0`,
[owner-vm.md](owner-vm.md)). A BYOVM build records none; its owner measures it with
`vm-artifact-measure.py`.

`tree_clean` is false when the checkout has a modified tracked file, an untracked file outside
`out/`, a git-ignored file in a tree an image role copies, git state that changes what
git reports (replace refs, alternates, grafts, shallow history, local filters) or a submodule not at
its recorded commit. Only the committed `.gitignore` rules count; `cpu-build-identity.py` lists the
exact rules. `dev_identity` is true when `tree_clean` is false, when the effective validator identity
differs from the committed inventory, or when a baked anchor is on the deny list
`guest-tools/owner-vm-stage0-anchors/dev-anchors.json`; the tool names the reasons on stderr.

`guest-image-provenance.py` embeds the identity as `build_identity` and refuses a non-debug image
whose sealed root does not carry exactly the recorded anchor files. A release's provenance therefore
names the validator identity the image trusts, its lock and whether its tree was clean.

## Measured command line

Every image's measured command line carries `panic=1 systemd.import_credentials=no systemd.ssh_auto=no`
between `fastboot` and `ro`, because the host controls launch inputs outside the launch measurement:

- `systemd.import_credentials=no`: systemd imports no credentials from SMBIOS Type 11 strings or
  `fw_cfg opt/io.systemd.credentials/*`.
- `systemd.ssh_auto=no`, with `systemd-ssh-generator` and `systemd-debug-generator` masked
  (`roles/security`): a host-added `vhost-vsock-pci` device gets no sshd.
- `panic=1`: a verity I/O error or initramfs panic reboots, and the host launcher's `-no-reboot`
  stops the guest.

The measured `chutes-boot-hardening-gate.service` powers the guest off when credentials were
imported, a token is missing, repeated or re-valued, a generator is unmasked or an `sshd-*` unit was
generated. The GPU mode gate, the provenance validators, `vm-artifact-measure.py` and the Chutes
validator's owner-artifact check enforce the same tokens.

Managed CPU images (chute, storage, GCP) also carry `lockdown=integrity module.sig_enforce=1`
after `ro`. A CPU owner image carries them unless built with `chutes_owner_kernel_lockdown: false`, and
after them `module_blacklist=vfio,uio,nouveau sysctl.kernel.kexec_load_disabled=1`; the stage-0 image of
an owner-administered VM carries the first two alone. A managed GPU image carries none of them: its
DKMS-built NVIDIA modules are not signed by a key the guest kernel trusts. A GPU owner image with the
switch has all four after `efi=noruntime`, and its boot check (`chutes_vm_guest.gpu`, the measured
`kernel_lock` in `/etc/chutes-vm/config.json`) accepts exactly that line. The gate (`MANAGED_KERNEL_TOKENS`) requires each token present at most once and in force
(`/sys/kernel/security/lockdown` selects `integrity` or `confidentiality`, `sig_enforce` reads `Y`),
and `kernel.kexec_load_disabled` and `kernel.unprivileged_bpf_disabled` to read `1`.

The sidecar tokens are exact: the launcher and the guest gates hash the sidecar. OVMF direct boot
prefixes `initrd=initrd ` to the guest-visible line; the guest gates strip exactly that token,
nothing else.

## Intel TDX

Bare-metal CPU and storage guests, the GPU guest and the owner VMs direct-boot the exported
kernel, initrd and dm-verity command line (TDX through the committed `firmware/OVMF.inteltdx.fd`).
Only GCP images disk-boot (through Google's firmware and their own GRUB). The virtual platform is
committed in `host-tools/scripts/chutes/guest/tdx-launch-profiles.json`; the host launcher and the
offline predictor both read it.

The build exports `.vmlinuz`, `.initrd` and `.tdx-cmdline` and predicts the 16-profile matrix with
`guest-tools/tdx-measure` before any target boots; a target's DCAP quote is checked against the
pins, never used to make them. The [build guide](building-images.md#verify) shows the offline re-prediction.

Changing TDVF, QEMU, the launch contract, the kernel, initramfs or command line, the dm-verity root
or a measured service input requires a new image version, a newly predicted matrix, signed
provenance and pins.

## AMD SEV-SNP

### Firmware

Bare-metal SEV-SNP guests use `firmware/OVMF.amdsev.fd` and direct-kernel boot. That firmware is the
`cpu` variant of the checking firmware `amd-sev-checked`, built from source (`OVMF.amdsev.1g.fd` is
its `gpu` variant); no distribution package is installed. `firmware/build-reproducible.py` builds
edk2 `edk2-stable202605` (`OvmfPkg/AmdSev/AmdSevX64.dsc`) in a digest-pinned container with the
build flags of `firmware/reproduction-lock.amdsev-checked-cpu.json` and `-gpu.json` and the four
patches under `firmware/patches/amd-sev-checked/`:

- FW-1, the QEMU kernel loader verifies every blob it reads against the launch-measured hashes
  page (the kernel, the initrd and the command line against their measured hashes) and refuses
  every other named boot blob (any other `etc/boot/` name, such as `shim`), a blob whose hash is
  missing from that page and an IGVM data blob;
- FW-2, no boot-manager fallback after a direct boot and an empty `grub.efi`;
- FW-3, no device's option ROM runs in a confidential guest;
- FW-4, the platform-table check below.

Each lock is declared (`--mode declare`) from two build records with equal output digests, each
signed by its builder's key (two distinct keys of the builder registry); `--mode reproduce` rebuilds
a variant and requires the declared digest. The `cpu` variant is committed at
`firmware/OVMF.amdsev.fd` beside its pin `firmware/OVMF.amdsev.fd.sha256`, the `gpu` variant at
`firmware/OVMF.amdsev.1g.fd`, and every reader refuses an undeclared pin by name (host setup's
installer, `snp-launch-contract.py`, the playbook's digest check and the SEV-SNP GPU host's firmware
check). The firmware-input record `firmware/OVMF.amdsev.fd.provenance.json`
(`chutes.firmware-input.v1`) says `source: source-built`, names the patches with their digests, the
build flags and `platform_table_guard: ovmf-fwcfg-transcript-v1`, and records `reproduced: true` with
the firmware's digest, the build container, the toolchain lock and the two build records, taken from
the declared lock. `OVMF.amdsev.1g.fd` has its own record of the same form.

The kernel, initrd and dm-verity command line are folded into the one-shot launch measurement: the
launch digest covers the firmware volume and the kernel-hashes table. FW-2 removes the GRUB/disk
fallback in source: a kernel that returns, or no kernel, ends in a dead loop. The build emits a
per-vCPU measurement matrix for the 1/2/4/8-vCPU classes; [pins](#pins) are rendered from its signed
provenance.

### Platform tables

The checking firmware's FW-4 folds the host's ACPI tables (the `etc/table-loader` script and every
`QEMU_LOADER_ALLOCATE` blob, in loader order: the bytes TDX folds into RTMR0) into a transcript.
When the launch-measured command line carries the `chutes.platform_tables=<set>` token, it boots only
when that transcript is a member of its one token; otherwise (another table set, two tokens or a
malformed token) it prints one refusal line on COM1 and dead-loops before any table is installed, so
no kernel, report, registration or secret follows. A missing or malformed loader script and a
command line the firmware cannot read refuse the same way. A command line without the token boots
with its tables unchecked; no enforced release has one, because the Chutes validator refuses an
enforcement claim whose measured line does not carry exactly the rendered token.

The token comes from the committed transcripts `guest-tools/snp-platform-tables.26.04.json`,
declared from two builders' equal records for the chute and storage roles over every profile of the
SEV-SNP launch contract. `guest-tools/scripts/snp-platform-tables.py` predicts each role's
transcripts by running the declared dump image (`guest-tools/tdx-measure/Dockerfile.qemu-acpi-dump-snp`,
local QEMU source only, `--pull=never --network=none`) over the shapes of the SEV-SNP launch contract
`host-tools/scripts/chutes/guest/snp-launch-profiles.26.04.json` (the firmware per role, the QEMU
tuple, the board record's digest, the 16 profiles of the TDX matrix and each role's device list).
`chutes.guest` refuses a managed SEV-SNP argv whose size, machine type, CPU or device sections differ
from that contract before QEMU runs. An owner (`--owner-vm`) SEV-SNP launch stays outside it and
boots the checking firmware without a token, so its tables stay unchecked. Every managed bare-metal
SEV-SNP sidecar carries its role's token before the console token, the line stays within 2033 bytes,
and the SEV-SNP launch contract records `platform_tables` (enforcement, firmware digest, command
line, transcripts, token), from which the Chutes validator decides a release's activation. SMBIOS
and the memory map (e820) stay host data.

### Measurement tool

`guest-tools/scripts/snp-measure.py` runs `sev-snp-measure` only under a tool lock
(`snp_measure_tool_lock`). The default lock, `guest-tools/requirements/sev-snp-measure.lock.json`, is
`not-declared`: `snp-measure.py` and `snp-launch-contract.py` refuse it, so `inventory.snp.yml`,
`inventory.storage-snp.yml` and `inventory.snp-vms-gpu.yml` stop at the launch measurement. The
other bare-metal SEV-SNP `-vms` inventories use `sev-snp-measure.vms.lock.json`, the hash-pinned
0.0.13 install (`sev-snp-measure.vms.requirements.txt`). A declared lock pins the console-script executable
(`binary_sha256`) and its version; `wheel_sha256` is declarative. Because pip's console script is the
same for every version, the lock also pins the installed distribution (`distribution_sha256`, over
every file its RECORD lists). The requirements file pins the dependencies at install.
`snp-measure.py tool-lock --tool <sev-snp-measure> --wheel-sha256 <sha256>` prints the lock of an
install. The launch contract records the lock's version and digests with `expected_vmpl: 0` and
`id_key_digest: null`, so signed SNP provenance (CPU v2, GPU v5) names the exact predictor
executable, and every bare-metal SNP pin must equal the signed VMPL and ID-key digest.

## Guest kernel

Managed bare-metal images replace the official `/boot/vmlinuz-<release>` with a bzImage rebuilt from
the Ubuntu source package by `guest-tools/kernel/build-reproducible.py`
([build](building-images.md#guest-kernel)): the official configuration, the official module certificate and
nine patches (`guest-tools/kernel/patches/`, each for a confidential guest: on TDX a user-mode `CPUID`
in the hypervisor range answers zeros; on SEV-SNP a user-mode `VMMCALL` is refused, an intercepted
`RDTSC` faults and a user-mode `CPUID` takes its topology fields and XSAVE size from values cached
when each CPU came online; no kvm-clock on TDX or with Secure TSC; no shared steal-time, async
page-fault or EOI page; AML never maps usable RAM; KVM's hypervisor identity or none; no forced HPET
or host-chosen RCBA). Its digest is checked against the declared kernel build lock
(`guest-tools/build-inputs/kernel-*.json`, declared from two builders' equal records; a managed build
refuses an undeclared lock). GCP and owner images keep Ubuntu's kernel.

## Emulated board

Every guest on a bare-metal host boots QEMU's q35 board without the devices
`host-tools/scripts/chutes/guest/board-model.26.04.json` removes, as
[host-launch.md](host-launch.md#the-emulated-board) describes.

## GPU static qualification

`gpu_per_workload_td_v1` separates static qualification from release. After the platform
profile/shape matrix is predicted, `gpu-artifact-workflow.py qualify` creates and signs
`chutes.gpu-static-qualification/v1`. The document binds the exact guest image, dm-verity/direct
boot artifacts, QEMU/TDVF launch environment, source/build inputs, launch key, committed profile
contract and target profile. It contains no quote/CCEL evidence and declares itself ineligible for
activation and ordinary scheduling; it is not release provenance and the release parsers refuse it.
It is for a target qualification boot with ordinary scheduling disabled.

After every proposed shape has fresh target evidence, the `evidence` and `finalize`
[stages](building-images.md#stages) run. `finalize` emits GPU release provenance only after the complete live
evidence verifies; the release parser refuses a provenance document with an incomplete evidence
matrix.

## Release rule

Never reuse a version or measurement name after a measured input changes. `ansible/guest/VERSION` is
one value for every CPU class, so bump it (or the inventory's release label) with any measured
change.

## Pins

Bare-metal TDX pins come from the predicted document. Render the validator's flat pin fragment with
`tdx-capture-pins.py` (`--role cpu` or `storage`; `--role gpu` also needs the signed provenance and
hardware evidence):

```bash
python3 guest-tools/scripts/tdx-capture-pins.py \
  --captured-measurements /path/to/$V.tdx-measurements.json \
  --role cpu \
  --provider bare-metal \
  --tee-type tdx \
  --version $V \
  --image-sha256 "$IMAGE_SHA256" \
  --debug false \
  --output /path/to/tdx-$V-flat-pins.yaml
```

Live captures cross-check them (`ccel-diff.py` compares event logs) and do not define them. SEV-SNP
pins come from the signed provenance (`snp-matrix-pins.py --provenance --signature --public-key
--policy --min-tcb --expected-vmpl`). The nested validator schema is rendered from three signed
captures per row (`render-tee-measurements.py`):

- `baremetal-capture-measurements.py` (`gcp-capture-measurements.py` with `provider=bare-metal`)
  verifies the signed image provenance, selects one exact provenance row, then requires the live TDX
  quote/CCEL or SEV-SNP report to close over it. Bare-metal TDX requires the complete committed QEMU
  `fw_cfg` platform-file set.
- `render-tee-measurements.py` verifies the image-provenance signature with the release key
  (`--public-key`) and each capture-evidence signature with the capture signer's key
  (`--evidence-public-key`; without it, the release key). It requires three samples with distinct
  nonces and TLS boot identities for every provenance row, refuses any unstable identity or policy,
  and emits the nested validator schema only after exact closure. A bare-metal render is the
  [GCP render](gcp-images.md#render) without `--prediction` and `--gce-firmware-index`.

For a multi-row bare-metal provenance, capture three boots per row and pass every
evidence/signature pair to one render. The renderer keeps `revoked_measurements` and refuses a
revoked name. Keep the signing keys outside the checkout.
