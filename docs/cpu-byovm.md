# Bring-your-own-VM images

A bring-your-own-VM (BYOVM) image is a confidential VM image an owner builds from this repository
with their own application, then measures, signs, registers and publishes with Chutes. Its measured
owner integration (the `chutes-vm-guest` role) registers the VM with attested evidence, mounts its
disks and runs the application. CPU images run on Intel TDX and AMD SEV-SNP bare metal, GPU images
on Intel TDX. Owner VMs on Google Cloud use the owner-VM stage 0 instead ([owner-vm.md](owner-vm.md)).
The [README's Terms](../README.md#terms) define the Chutes validator, the L0, the host launcher,
chutes and owner VMs.

## Build

[building-images.md](building-images.md#byovm-images) builds the CPU image
(`ansible/guest/playbooks/cpu-byovm.yml`, through the CPU direct-boot/dm-verity pipeline and the
`chutes-vm-guest` role) and the [GPU owner image](building-images.md#gpu-owner-image), with the
inputs the owner's overlay carries.

- The CPU image installs a measured UID-1000 application unit and VM lifecycle, and disables the
  generic container agent, guest administration, generic scratch formatter and alternative
  network/config services.
- The reference application and owner SSH run as `chutes-vm-app`; owner access does not grant guest
  administration.

### Kernel lockdown

The CPU owner build (`cpu-byovm.yml`) locks the kernel. The image's measured command line carries, after
`ro`:

- `lockdown=integrity module.sig_enforce=1`, as every managed CPU image does: the guest loads only
  modules signed by the packaged Ubuntu kernel's key, under lockdown's integrity restrictions, so a
  DKMS, out-of-tree or self-built module does not load. A kernel without lockdown or module-signature
  support fails its boot at the measured boot gate, which checks that both are in force;
- `module_blacklist=vfio,uio,nouveau sysctl.kernel.kexec_load_disabled=1`: no module that hands a
  device to user space, and no second start of the same signed kernel without the lock. Lockdown covers
  neither.

A Chutes validator that takes customers' images accepts only this line, and only the kernels it lists.
With `-e chutes_owner_kernel_lockdown=false` the line carries none of the four, and the owner can
install modules normally, for a host of the owner's own.

The GPU owner build refuses the switch at its first play: the lock needs NVIDIA modules signed by the
kernel's vendor, and the build installs DKMS-built ones, which no key the TD kernel trusts has signed.
Every owner image, with or without the switch, boots with `kernel.kexec_load_disabled=1` and
`kernel.unprivileged_bpf_disabled=1`, checked by the boot gate.

### The kernel

A CPU BYOVM build runs Ubuntu's signed kernel exactly as packaged: `native_kernel_packages` in
`ansible/guest/playbooks/group_vars/all.yml`, `7.0.0-56.56`. It is newer than the apt snapshot of the
other packages, so its packages are pinned one by one, and the build compares the installed kernel
file with `vmlinuz_sha256`. A Chutes validator starts a customer's image only with a kernel it lists by
that digest, so move to a newer kernel once the validator lists it. The stage-0 image of an
owner-administered VM (`owner-vm-stage0.yml`) runs the same kernel. Neither build installs the managed
guest kernel built from `guest-tools/kernel/`. The VM boots QEMU's minimal
board ([The emulated board](host-launch.md#the-emulated-board)). The archive kernel does not carry
the guest-kernel patch `0009-k-j-no-forced-hpet-or-host-chosen-rcba.patch`
(`guest-tools/kernel/patches/<kernel version>/`), whose three changes refuse a forced HPET and never
map the root-complex register block (RCBA) a host-presented chipset reports, so on it the board's
missing HPET is configuration only. An owner who needs those changes builds the image's kernel with
that patch.

## Measure

`guest-tools/scripts/vm-artifact-measure.py` (the helper below) takes `--artifact-dir DIR
--platform-contract FILE --tee-type tdx|sev-snp --shapes 2:8192,4:16384 --receipt-key PEM` plus the
optional verification inputs `--provenance-key PEM`, `--cosign PATH`, `--l0-publisher-keys FILE`,
`--transparency-checkpoint FILE`, `--transparency-entries FILE` and the default-off owner relaxation
`--allow-receipt-without-transparency`.

- It verifies the platform contract (the platforms, release receipts and pins that
  `chutes vm platform-contracts` downloads from the Chutes validator) before it plans anything
  (below).
- By default it emits a JSON command/input plan and runs no predictor. `--execute` runs the
  installed offline predictor interfaces, then writes canonical `provenance.json` without
  overwriting an existing file.
- It installs no dependencies, builds no image and signs no document.

The owner build also writes `<V>.owner-image.json` beside the image: its TEE, guest integration and SSH.

Prepare `root.qcow2`, `kernel`, `initrd`, `cmdline` (exact UTF-8, no trailing newline),
`verity-roothash`, and TDX `rtmr3`. `artifact.json` has exactly `name`, `artifact_version`,
`guest_integration_version` (`1.1.0`, the image's own `chutes_vm_guest.INTEGRATION_VERSION`; the
guest refuses to start under another), `ssh`, `allowed_custody_policy_ids` (the custody policies under which
the VM's private ChuteFS mounts may have their keys released; a custody policy, signed by the
volume's owner, names the key-custody service that holds those keys). `tools.json` names the absolute
`firmware` path and, for a GPU image, `qemu` (optional for a CPU image: no predictor runs it). TDX also names `tdx_measure_binary` and its owner-approved
`tdx_measure_binary_sha256`; SNP names `snp_measure_binary` and `snp_tool_lock`. Execution compares
firmware/QEMU against the authenticated receipt build record and checks the SNP wheel/version/executable
lock or the owner-pinned TDX executable plus installed platform contract.

**The owner command line.** `vm-artifact-measure.py` and the Chutes validator's owner registration
both require the `cmdline` to be exactly a line this repository's owner image build emits, word for
word and in order: the dm-verity role's measured line
(`ansible/guest/roles/dm-verity/tasks/main.yml`) for `cpu-byovm.yml` and `gpu-byovm.yml`. Words are
separated by single spaces, `[ …]` marks an optional element and `<verity_root_hash>` is the
artifact's `verity-roothash`:

```text
CPU (TDX and SEV-SNP):
root=/dev/mapper/verity-root verity.roothash=<verity_root_hash> fastboot panic=1 systemd.import_credentials=no systemd.ssh_auto=no ro[ lockdown=integrity module.sig_enforce=1[ module_blacklist=vfio,uio,nouveau sysctl.kernel.kexec_load_disabled=1]]

GPU (TDX):
root=/dev/mapper/verity-root verity.roothash=<verity_root_hash> fastboot panic=1 systemd.import_credentials=no systemd.ssh_auto=no ro management_mode=platform efi=noruntime[ lockdown=integrity module.sig_enforce=1 module_blacklist=vfio,uio,nouveau sysctl.kernel.kexec_load_disabled=1]
```

The optional words are the owner's kernel lockdown (above). The owner builds refuse their debug
switches (the `chutes-vm-guest` role, which both owner builds run, refuses `debug_build`, and the GPU
owner composition refuses `gpu_debug_console`), so no owner line carries a console. Owners have no
custom kernel parameters. The measured owner command line is exactly this grammar, so no other word
reaches the kernel, the initramfs or systemd from the measured line.

Every other line is refused at registration, by the Chutes validator
(`vm_artifact_cmdline_unhardened` or `vm_artifact_provenance_invalid`) and by the helper, whose
message names the failed check: the lexical rule (printable-ASCII words separated by single spaces,
no quote, backslash or bare `--`, at most 2033 bytes), no word whose key starts with `SYSTEMD_`,
exactly one `verity.roothash=`, `root=` and hardening token (and on GPU exactly one
`efi=noruntime`), no boot override, then the exact grammar.

A CPU owner line carries no `efi=noruntime`; the 26.04 owner image runs systemd 259, which reads
no `SystemdOptions` EFI variable.

### The root image

`root.qcow2` must be a plain qcow2 version-3 image as `qemu-img convert -O qcow2 -o compat=1.1`
writes it: no backing file, external data file, encryption, internal snapshots or bitmaps, only the
feature-name table as a header extension, and a virtual size of at most 1 TiB (the host's root-image
policy).

- The Chutes validator's `publish` refuses anything else with 400 `vm_artifact_root_image_invalid`
  (its `reason` names the rule).
- The host re-checks the staged root at first staging and on every reuse and refuses the launch
  with `vm_artifact_root_image_invalid`, so QEMU never opens a reference a tenant header carries.
- A version-2 (`compat=0.10`) image is refused; convert it with `-o compat=1.1`. Images are never
  rewritten: the signed `root_sha256` stays the artifact identity.

### The platform contract

The helper verifies the platform contract itself before any plan or predictor runs:

- the receipt envelope every contract platform serves (`receipt_envelope`, envelope version 2 only;
  a versionless envelope is refused) under the owner's `--receipt-key`, and the receipt digest;
- the receipt's signed release identity: its `channel`, `release_id`, `tee_type` and
  `compute_type` must be the contract's `channel`, the platform's `source_release_id`, the TEE and
  the compute type being measured, so a genuine receipt of another channel or release is refused;
- every served pin against the signed `expected_measurements`.

A hardware-qualified receipt whose posture flags are all false also needs full receipt verification
through chutes-attest 0.2.0 or newer with the owner's five trust inputs:

- the receipt key;
- the platform provenance key (`--provenance-key`);
- the L0 publisher registry (`--l0-publisher-keys`: the publisher keys of the L0);
- in chain mode, a transparency checkpoint saved earlier (`--transparency-checkpoint`) and/or the
  combined pages of `GET /releases/receipts/log` (`--transparency-entries`).

A receipt in transparency mode `none` passes only with `--allow-receipt-without-transparency`. Any
other posture-clean receipt that is not `dev-static` gets the same full verification when
`--provenance-key` is given. Each trust-input file must be an existing regular file, not a symlink:
the receipt key on every path, the other four on the full path, each checked before anything reads
it. Every refusal names its check before any plan runs; success prints a one-line summary on
stderr.

The helper needs `cryptography` in the interpreter that runs it (`chutes vm measure`, a command of
the [vms SDK](https://github.com/chutesai/chutes-vm-sdk), runs it with the SDK's interpreter); full
verification also needs chutes-attest with its dependencies (installed, or this checkout's
`src/chutes-attest`) and cosign. The receipt key and the other trust inputs come from the owner,
never from the Chutes validator.

## Runtime

The guest serves `/vm/identity` on its attested TLS listener to a holder of the validator-minted
provisioning token: the owner, artifact, generation and mount digest, and the signed claims. The
SDK pins the hardware-backed guest identity and compares it with the owner's deployment intent
before it delivers keys.

After attested registration:

- A startup or runtime exception sends only `app_unit_state=failed`, `mounts_ok=false`, the
  generation and the uptime through the attested heartbeat, with a five-second reporting deadline,
  then the guest powers the VM off. A typed persistent-mount refusal adds one fixed `mount_failure`
  code (`generation_stale`, `generation_invalid`, `generation_marker_invalid`, `filesystem_missing`,
  `luks_policy` or `volume_state_unavailable`). Exception text, keys, mount paths and application
  output are never sent. An unavailable Chutes validator cannot prevent local cleanup and poweroff.
- The guest heartbeats every 30 seconds. The Chutes validator's heartbeat deadline runs from the
  registration, the ready or the last accepted heartbeat: 90 seconds, or the
  `heartbeat_deadline_s` its replies name, at most 15 minutes. The guest counts it on its own clock
  from before each request.
- A heartbeat that gets no answer (no connection, a timeout, a 5xx or 429 status), or that fails
  for local resource exhaustion (`EMFILE`, `ENFILE`, `ENOBUFS` or `ENOMEM`, which a client holding
  connections to the public listeners can cause), is retried after 1, 2, 4, 8, 16 and then every 30
  seconds, re-running a due re-attestation and the service checks before it, until that deadline.
  The application keeps running meanwhile. At the deadline the guest ends the service, reports the
  failure and powers the VM off.
- Every other heartbeat failure ends the service and powers the VM off at once. A refused heartbeat
  or re-attestation, an inactive application or SSH service and a failed mount check also report
  the failure. A desired state other than `running` powers the VM off without a failure report. The
  startup steps (the volume-state and ready calls, mount preparation, service start) are not
  retried.
- Failures before authenticated registration end through the ordinary launch and heartbeat expiry.

The two public listeners (8443 attestation, 8444 provisioning) close a connection that does not
complete its TLS handshake and request within 5 seconds, buffer at most 64 KiB in each direction,
and size the service's descriptor limit to its memory (`LimitNOFILE=65536`, lowered to one
descriptor per 96 KiB of an eighth of the VM's memory, never below 1024), so held connections meet
the retried `EMFILE` before the OOM killer. An invalid provisioning request gets a fixed 422 that
does not repeat the input; a request without a valid provisioning token gets 401 at once.

## Disks

Persistent disks are host-local allocations, encrypted and integrity-tagged with keys that stay in
guest memory:

- **Header.** The LUKS2 header metadata is validated in guest memory before every open (one
  `aes-xts-plain64` segment with `hmac(sha256)` per-sector integrity tags at the default offset; no
  null cipher, tokens or reencryption), the data device is opened through that in-memory copy, the
  live crypt mapping and its dm-integrity table are asserted before mkfs/mount, and the header
  digest is pinned by the Chutes validator on first ready; any later change fails readiness. Every
  persistent disk is integrity-tagged; a volume without integrity tags is refused, never opened.
- **Integrity.** Each sector is checked against a key the VM holds. A disk keeps one key for life
  and its tags carry no version, so a sector's earlier valid contents, from this boot or any earlier
  boot or launch, still verify: a selective replay that keeps the generation marker is not
  detected. There is no Merkle or sequence root over the volume.
- **Rollback.** The guest reads the validator-held generation before it writes: a whole-volume
  restore older than the most recent ready launch's generation write is refused, and the most recent
  launch's writes after its ready are not fenced. The marker lives in a root-owned immutable
  `.chutes-vm` directory in the volume root (owners see it; removing it as root inside the VM makes
  the volume unmountable).
- **First format.** An interrupted first format of a never-readied disk is re-initialised; a
  readied disk is never auto-erased.
- **Scratch.** Scratch occupies explicit ranges of the allocated disk, each a per-boot LUKS2
  authenticated-encryption volume whose header exists only in guest memory: confidentiality and
  per-sector authenticity with a per-boot key, but no freshness inside a boot. A same-sector
  replay is not detected, so a sector's earlier contents from the same boot verify until the VM
  reboots. Metadata errors remount it read-only.
- **Memory.** The VM identity key and runtime control state are kept on guest-memory tmpfs
  (`/run/chutes-vm`).
- **Layout.** The owner SCSI controller carries scratch on LUN 0 and persistent disks on LUNs 1
  through 16, so the measured PCI topology stays fixed as persistent mounts change.
- **Lifecycle.** Stop/relaunch keeps host-local data disks and creates a fresh guest identity.
  Continuity across an in-place guest reboot is not provided.

## GPU owner VMs

`guest-tools/scripts/gpu-artifact-workflow.py build --owner-vm` builds a TDX owner image with the
pinned GPU driver and the same measured owner integration, from the application's immutable
directory ([GPU owner image](building-images.md#gpu-owner-image)). The reference application is in
`examples/byovm/gpu`; it includes a driver-only GPU operation and does not add a CUDA toolkit.

GPU measurement uses the version-2 platform contract and artifact provenance. Add `--compute-type
gpu`, `--gpu-profile-id` and `--gpu-shape-id` to `vm-artifact-measure.py`, and select the exact
profile and shape from the verified platform contract, including their CPU, RAM, scratch, MMIO and
PCI resources: CPU/RAM values alone do not identify a GPU layout. The VM boots with signed GPU
workload claims bound to its GPU lease (`lease_id`, `lease_generation`) and passes the same GPU boot
gate as a managed GPU guest. The application and SSH units run with `PrivateDevices=yes` and
receive only the verified assigned GPU devices. The lifecycle service mounts scratch, persistent and
private ChuteFS volumes in the guest's initial mount namespace before it starts those units, and
refuses to run in a private mount namespace.

A GPU owner VM (TDX only) boots the same minimal board with the Ubuntu archive kernel, which does
not carry patch 0009 either ([The kernel](#the-kernel)). Its measured command line is the GPU
owner line above, with exactly one `efi=noruntime`.

CPU and GPU owner artifacts use the normal measure, sign, register, resumable upload and publish
commands.

## Network policy

- **On the host.** The L0 installs its own network policy on every owner VM's tap, CPU and GPU,
  before QEMU starts; the guest cannot change it. Traffic must come from the VM's own MAC and IPv4
  address (no IPv6, no DHCP). Replies and the same-host storage and metadata connections pass;
  other traffic to private, loopback, link-local and other non-public IPv4 ranges is dropped unless
  the host's configuration allows that network; public destinations pass. The host's own services
  are unreachable from the VM.
- **In the guest.** `allow_external_egress=false` is the guest's own nftables control (the host
  cannot tell the guest's control traffic from application egress). It matches only packets of
  sockets owned by UID 1000, the application account, and accepts every other UID's, so a request
  the application makes of a guest service under another UID is outside it. In particular a name
  lookup handed to systemd-resolved leaves from the resolver's account to the measured resolver
  (`dns_server`), so `allow_external_egress=false` does not close name resolution as a low-rate
  channel out of and into the VM.
- **Loopback.** The same rule covers `127.0.0.0/8` and `::1`, with or without external egress: the application
  account cannot open a connection to them, because the guest's own services listen there. Processes of the
  application talk to each other over a Unix socket or a pipe. What the application listens on is reachable
  through the owner's tunnel.
