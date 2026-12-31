# GPU guests

The GPU confidential-computing posture of a Chutes GPU guest per multi-GPU mode and the SEV-SNP and
HGX sub-baseboard placements. Every GPU guest boots the emulated board described in
[host-launch.md](host-launch.md#the-emulated-board). The commands below run in a shell inside the
guest: on an SSH-enabled GPU owner VM, `chutes vm ssh` of the
[vms SDK](https://github.com/chutesai/chutes-vm-sdk) opens one as the application user
(`chutes-vm-app`); GPU platform guests offer no shell.

A GPU guest offers no root login over SSH. The `verify-access-config` tool ships only on CPU TDX
images, not on GPU images ([verify-access-config.md](verify-access-config.md)).

## GPU verification

Confirm the GPU is visible and the driver is loaded:

```bash
nvidia-smi
```

Check the confidential compute configuration:

```bash
nvidia-smi conf-compute -q
```

The expected posture follows the placement's multi-GPU mode, which the platform
contract signed by the Chutes validator fixes for the GPU profile. The measured guest
reads it before any evidence leaves the TD, at registration, at every runtime
re-attestation and every 60 seconds, and powers the TD off on any deviation.
Each GPU profile has a `status` in the committed launch-profile contract
(`host-tools/scripts/chutes/guest/gpu-platform-launch-profiles.json`, and
`gpu-platform-launch-profiles.sev-snp.json` for SEV-SNP): an `inactive` profile has
no measured shape, and the host launcher refuses a launch on it. The whole-baseboard
B200 profiles in `gpu-tdx-launch-profiles.json` have no `status` field, and the host
launcher starts no guest on them.

- **PCIe-only GPUs** (for example the RTX PRO 6000; mode `none`): confidential
  computing on in the production environment, developer tools off and no
  multi-GPU mode. GPU-only evidence that device-signs Protected PCIe or the
  multi-GPU (MPT) mode is refused. The Intel TDX RTX PRO 6000 profile
  `rtxpro6000se-8gpu-008` is `inactive`, with no shape. NVIDIA
  supports this part for single-GPU passthrough (SPT) only, and its driver
  reports multi-GPU mode `nvle` for a TD that holds more than one GPU, which this
  posture refuses. The images for this card carry a contract of their own,
  `gpu-platform-launch-profiles.rtxpro6000.json`. Its one active profile is the Intel TDX
  `rtxpro6000-8gpu`: one GPU per VM, with one shape per processor of the host. The
  SEV-SNP profile `rtxpro6000-snp-8gpu` is `inactive` and has no measured shape.
- **HGX H200 8-GPU baseboards** (mode `protected-pcie`; `h200-8gpu` is active in
  the committed contract, one 8-GPU shape that also passes the four NVSwitches;
  `h200-8gpu-spt` is active too, with one GPU per VM and mode `none`):
  Protected PCIe runs with `CC State: OFF` and
  is still a protected mode, but it is supported only with attested NVSwitches and a
  verified topology: the TD collects the evidence of every GPU and every NVSwitch
  under one nonce, NVIDIA's Remote Attestation Service verifies both, every GPU and
  every switch must device-sign the Protected-PCIe mode (and every switch its lock),
  and the signed topology must close on exactly the attested GPUs and switches, which
  the TD also reads as locked.
- **HGX B200 8-GPU baseboards** (mode `nvle`): NVLink-encrypted multi-GPU
  confidential computing on NVIDIA's Blackwell multi-GPU model: CC on for every GPU,
  NVLink encryption enabled on every GPU, every GPU device-signs the multi-GPU (MPT)
  mode, and the lease is the whole baseboard and the whole node; the host Fabric
  Manager and the NVSwitches stay outside the trust boundary because the GPUs
  encrypt their NVLink traffic, so no switch evidence exists.

In every mode `CPU CC Capabilities` reads `INTEL TDX`, and `CC GPUs Ready State:
Ready` is set only after the TD's registration succeeded.

## SEV-SNP GPU placements

A per-workload GPU placement may also run on a bare-metal AMD SEV-SNP host. Everything
above describes Intel TDX GPU VMs; an SEV-SNP GPU VM differs in these ways:

- **Admission: mode `none` only.** The SEV-SNP platform document admits only PCIe-only GPUs in
  single-GPU passthrough mode `none` (SPT): the RTX PRO 6000 Blackwell Server Edition profile
  `rtxpro6000-snp-8gpu`. Protected PCIe (HGX H200) and NVLink-encrypted `nvle` (HGX
  B200/B300) placements are refused on SEV-SNP. The profile is `inactive` in the committed
  contract. The host processor family is AMD EPYC Genoa only.
- **Flat guest topology.** The assigned GPUs sit at `0000:01:00.0` … `0000:0<n>:00.0`, one per
  PCIe root port on the guest's root bus (shape ids end in `-<n>gpu-flat`), with no guest NUMA
  nodes or expander bridges; the guest's CPU confidential-computing capability is AMD
  SEV-SNP instead of Intel TDX. The GPU's own confidential-computing posture is the `none`
  posture described under [GPU verification](#gpu-verification).
- **Firmware.** The guest boots the 1G-page `AmdSevX64` firmware `OVMF.amdsev.1g.fd`. It is the
  checking build: the `gpu` variant of the `amd-sev-checked` firmware built from source and
  reproduced by two builders (chutesai/chutes-guest-boot). Its provenance says
  `source: source-built` and `reproduced: true` beside its two build records, each signed by its
  builder's key.
- **What the launch digest covers.** The AMD PSP launch digest covers the firmware, the vCPU
  state, the kernel, the initrd and the command line carrying the dm-verity root hash,
  `efi=noruntime` and the platform-table token `chutes.platform_tables=<set>`. It does not cover
  the host-authored ACPI, SMBIOS and fw_cfg platform tables themselves; SMBIOS and the memory map
  (e820) stay host data.
- **Platform tables.** For a release whose signed launch contract proves the checking firmware's
  enforcement (a `platform_tables` object with enforcement `ovmf-fwcfg-transcript-v1`, one of
  the two checked firmware digests and the token the command line carries), the firmware admits
  only the predicted ACPI tables, before any is installed, and otherwise stops the guest before
  its kernel starts. The committed transcripts have no GPU section, so no SEV-SNP GPU release
  carries a token: its served manifest says `platform_tables_measured: false`, and
  `chutes-attest` reports the `platform_tables` row as SKIPPED with that reason (chutes-attest
  does not verify the enforcement).
- **Verification.** `chutes-attest` verifies an SEV-SNP GPU instance from its `/snp/report`
  (the AMD VCEK certificate chain, the launch measurement, the signed policy and the platform
  policy) and then runs the same owner GPU step as on TDX: the token-gated
  `/gpu/owner-evidence` fetch over the pinned channel, presented only after every earlier check
  passed, and the fresh NVIDIA verdict. `--require-gpu` fails for an SEV-SNP manifest without a
  `gpu` block.

## HGX sub-baseboard placements

The committed contract also lists HGX sub-baseboard profiles (single-GPU `spt` tiles of H200, B200
and B300, and Blackwell `partitioned` 2-, 4- and 8-GPU partitions). The H200 `spt` tile
`h200-8gpu-spt` is active in the committed contract: one GPU per TD (mode `none`, CC on), one 1-GPU
shape per host NUMA node, with the NVSwitches left on the host with Protected PCIe off. All the
others are `inactive`: the host launcher refuses a launch on them.

One H200 host image serves both active profiles, `h200-8gpu` and `h200-8gpu-spt`. Its build profile
lists them, and the signed L0 document that a host boots names the one in use, so a host changes
between eight GPUs in one TD and one GPU per TD with a new signed document and a reboot. Its saved
configuration stays the same.
