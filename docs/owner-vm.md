# Owner VMs

This page covers the owner VMs that boot stage 0: confidential CPU VMs (bare-metal Intel TDX or
AMD SEV-SNP, or Google Cloud SEV-SNP or TDX) whose operating system the owner administers as root.
(BYOVM images, the other kind of owner VM, are in [cpu-byovm.md](cpu-byovm.md).) Chutes publishes
only **stage 0**: a measured kernel, initrd, command line and dm-verity root that attests, takes
the owner's claim, unlocks the owner's LUKS2 volume and hands the machine over to the owner's own
OS with `systemctl soft-reboot`. After the handover nothing attests what the owner runs. The owner
picks one of two unlock modes when creating the VM, fixed for its life:

- **Claim keys.** The owner's client (the [vms SDK](https://github.com/chutesai/chutes-vm-sdk)) checks
  the evidence and an exact ownership event log before it sends the volume key, so it gives the key
  only to a genuine, approved stage 0 that nobody else claimed.
- **Unlock over SSH** ([owner-vm-protocol.md](owner-vm-protocol.md#unlock-over-ssh-ssh-phrasev1)).
  The owner has no claim key: the owner types a phrase into an SSH session that reaches stage 0
  through Chutes' SSH gateway, and stage 0 derives the volume key from it. The owner relies on that
  gateway to connect the session to the attested stage 0, which reports the session's SSH host key
  on its attested TLS channel.

The owner's client reads each stage-0 release and its expected measurements from the catalog: the
signed list of stage-0 releases Chutes publishes.

| Piece | Where |
|---|---|
| Build composition | `ansible/guest/playbooks/owner-vm-stage0.yml` |
| Stage-0 units, settings, masks, allowlist assertion | `ansible/guest/roles/owner-vm-stage0/` |
| The NVIDIA driver of a GPU stage 0 | `ansible/guest/roles/owner-vm-stage0-gpu/` |
| The owner-OS seed (Ubuntu 26.04) | `ansible/guest/roles/owner-vm-seed/` |
| The stage-0 service | `src/chutes-owner-vm-stage0/chutes_owner_vm_stage0/` |
| Tests | `tests/owner_vm_stage0/` |
| Shared pieces | `roles/dm-verity`, `roles/vtpm-quoter`, `guest-tools/scripts/cpu-build-identity.py`, `guest-tools/scripts/owner-vm-stage0-gcp-predict.py` (see [Shared pieces](#shared-pieces)) |

## Build

[building-images.md](building-images.md#owner-vm-stage-0) builds stage 0: the commands for each
backend, the inputs, what the first play refuses, the outputs and the site's production builds.

## The image

In order, the build runs run-vm, common, guest-services with its locked runtime (stage 0 runs on
`/opt/chutes-guest/venv` and serves its evidence with the guest services' quote providers), the
seed, stage 0, its
own vTPM quoter (GCP SEV-SNP only, PCRs 0-9 and 15), the GCP dbx masks, lock-accounts,
disable-console, security, rtmr3-measure (TDX), cleanup, `owner-vm-stage0-reproducible.py` (removes
or sorts the five files that otherwise differ between builds) and the **allowlist assertion as the
last step inside the build guest**, then finalize, dm-verity and the predictions. A GCP TDX stage 0
has no quoter.

- **Packages.** The stage-0 role installs `cryptsetup-bin`, `e2fsprogs`, `wireguard-tools`,
  `nftables`, `nvme-cli`, `netplan.io`, `dmsetup`, `ca-certificates` (the image fetch's only trust)
  and `openssh-server` (only for stage 0's own rescue and unlock sshd units; the package's units are
  masked). It purges `snapd`, `sudo`, `sudo-rs`, `polkitd`, `pkexec`, `udisks2`, `cloud-init`,
  `rsyslog`, `cron`, the Google agents and other services.
- **Image fetch.** Stage 0 fetches an owner image from a GCS signed URL over public TLS and trusts
  only the public CAs of the system bundle (`ca-certificates`).
- **Kernel.** Stage 0's kernel and every module come from the class's pinned archive kernel
  (`linux-image-<release>` and `linux-modules-<release>`). `owner-vm-stage0-kernel-modules.py`
  requires every module of `owner_vm_stage0_kernel_modules` (the ACPI button, dm-crypt/-integrity/
  -verity with their ciphers, WireGuard, Docker's overlay, bridge, iptables-nft and conntrack set,
  virtio and SCSI, NVMe and gVNIC, the TEE guest interfaces) to be built in or present.
- **Settings.** `/etc/chutes-owner-vm/stage0.json` (measured): release, backend, TEE, kernel
  release, the claim-token key directory, the seed path, on bare metal the Chutes validator's
  endpoint, its CA and the launch-key directory, and the data-volume feature.

| Unit | Role |
|---|---|
| `owner-vm-stage0.service` | the service; `Requires=run-chutes\x2dvm.mount`; `Restart=no`, `FailureAction=reboot-force`; never powers off on a refusal |
| `run-chutes\x2dvm.mount` | the secret tmpfs `/run/chutes-vm` (0700): TLS key, verified claims, claimed marker, RTMR3 baseline |
| `owner-vm-boot-gate.service` | bare metal: verify the config disk before networking (`FailureAction=reboot-force`) |
| `05-owner-vm-stage0-gcp.network` | GCP only: DHCPv4 on the gVNIC (no IPv6LL, RA, DHCPv6 or LLDP; `KeepConfiguration=dynamic-on-stop`); bare metal's boot gate writes a static netplan instead |
| `owner-vm-handover-run.service` | the late soft-reboot step that carries `/run` into the owner root ([Handover](owner-vm-protocol.md#handover)) |
| `owner-vm-rescue-sshd.service`, `owner-vm-unlock-sshd.service` | never enabled; started only for rescue and for unlock over SSH, on 10.66.0.1:22 |

### The allowlist assertion

`roles/owner-vm-stage0/files/owner-vm-stage0-allowlist.py` runs last in the build guest, after two
deny-by-default passes (one disables every enabled unit the allowlist does not name, one masks every
unit outside the allowlist and the base set that could start before the claim). It fails the build,
one line per violation, unless:

- the enabled units are exactly the stage-0 allowlist, and every unit that can start before the
  claim (`default.target`'s closure, what its sockets, timers and paths trigger, D-Bus activation
  and udev `SYSTEMD_WANTS`) is on it, in the base set, masked or absent;
- stage 0's packet rules drop TCP over IPv4 whose IP header carries options, before its listeners open and until the
  handover removes its table; the owner's system then has only its own packet rules and module settings, so it
  can load modules that stage 0 refuses;
- before the claim the only network listeners are stage 0's TCP 8443/8444 and the kernel WireGuard
  UDP 51820 (plus systemd-networkd's DHCP client sockets); a live image's `ss -lntupH` capture is
  checked with `owner-vm-stage0-allowlist --policy <policy> --listeners <capture>`;
- consoles, emergency and rescue shells, `ssh`/`sshd`, AppArmor and every `systemd-pcr*` and
  `systemd-tpm2-setup*` unit are masked, so nothing but stage 0 extends PCR15;
- the root has no Chutes agent, provisioning or attestation-service unit, no sudoers entry, no
  `authorized_keys` and no private key where an operational key could live; every setuid file is on
  the base list; the guest venv is exactly its lock's install;
- the ACPI power button powers stage 0 off (`systemd-logind` and `dbus.socket` present, the
  power-switch udev rule, `HandlePowerKey=poweroff`): the host's graceful Stop is QMP
  `system_powerdown`;
- the settings, the seed and the claim-token keys exist, and the module tree carries every
  required module.

### The seed

`roles/owner-vm-seed` bootstraps Ubuntu 26.04 (`mmdebstrap --variant=minbase` from the pinned
`apt_mirror`) with systemd, systemd-networkd/-resolved/-timesyncd, netplan, openssh-server, Docker
(`docker.io`), AppArmor userspace and base tools; no Chutes agent, cloud-init, Google agent or
kernel. Offline edits only: networkd enabled, gettys masked, an empty machine-id, no host keys, the
public archive as apt source, root's shell bash with a `*` password. All Python bytecode is removed before the
seal (the owner OS compiles its own at run time). It is sealed as a deterministic ext4 (label
`owner-root`) at `/usr/share/chutes-owner-vm/seed.ext4` with `seed.json`, inside the measured verity
root, and the seed builder (`mmdebstrap` and what its install added) is purged from the stage-0
root.

## A VM with NVIDIA GPUs

A GPU stage 0 (`owner_vm_stage0_gpu=true`, bare metal TDX) is an image of its own. It carries one NVIDIA
driver release, the one whose modules Ubuntu signed for the stage-0 kernel (role defaults
`owner_vm_stage0_gpu_modules`), so it can differ from the GPU guest's:

- **Kernel modules** `nvidia` and `nvidia-uvm` as Ubuntu built and signed them, so `module.sig_enforce=1` stays on
  and no module is built or signed here. A new stage-0 kernel needs its own module package and driver release.
- **Programs, libraries and GPU firmware** of the same release, unpacked from NVIDIA's packages (pinned by digest)
  into the one directory `/usr/lib/chutes-nvidia`.
- **The measured GPU record** `/etc/chutes-gpu/artifact-source.json`, as in the GPU guest: the GPU profiles of the
  platform contract, the driver release and the launch key. Its presence makes the image a GPU stage 0.
- **NVIDIA's evidence runtime** of the GPU guest (`/opt/chutes-nvevidence`).

The GPUs are proven before anyone sends a key:

1. **The boot gate** verifies the signed launch of a GPU lease (`chutes.gpu-workload-launch-claims.v2`) against this
   boot's kernel command line and root and against the measured record. The owner-VM rules are the CPU ones; the OS
   volume may have up to 1 TB with one GPU and 4 TB with more.
2. **`owner-vm-gpu.service`** loads the driver, creates the device nodes and starts `nvidia-persistenced` (with
   NVSwitches also the Fabric Manager, and waits for the links). Then it runs the device gate of the GPU guest: the
   claimed GPUs in their slots, ECC on, the profile's confidential mode, every NVSwitch locked, evidence collected.
   The serial console names the step that runs, and nothing else. A step that fails is told to the Chutes validator
   by its code (`gpu_missing`, `gpu_driver_failed`, `gpu_links_down`, `gpu_mode_wrong`, `gpu_ecc_off`,
   `gpu_ecc_unreadable`, `gpu_evidence_failed`, `gpu_registration_failed`), then the VM resets. A failure of the boot gate has no code.
   The steps end two minutes before the launch does and after 24 minutes at most, so the validator hears the code before
   it ends the launch itself. The boot gate notes how old the launch is, and from then on only the monotonic clock
   counts. The steps always get seven minutes, because the gate's clock can be wrong within the launch's times.
3. **The registration** sends the evidence of GPUs and NVSwitches to the Chutes validator. It is repeated while the
   launch is valid when the validator does not answer. Once it is done the GPUs accept work.
4. **The owner's client** reads fresh evidence on `/gpu/owner-evidence` ([protocol](owner-vm-protocol.md#listeners-and-messages))
   before its claim.

The first claim formats the disk, which writes integrity tags over all of it. On a GPU VM eight writers do that, the phase
names each tenth percent, and the heartbeat tells the validator when the disk is prepared (`disk`: `preparing`, `ready`).

At the handover the owner's system gets the directory read-only at the same path. Two
units in `/run` cross the soft-reboot (three with NVSwitches, the Fabric Manager's too): `chutes-nvidia-persistenced.service` keeps running, because a GPU in
confidential mode needs a reset once its last user closes it, and `chutes-nvidia-setup.service` runs `ldconfig` and
describes the GPUs for containers (`/run/cdi/nvidia.yaml`). The directory's mount stays through a soft-reboot of the
owner's system. In an image with `lvm2`, `blk-availability.service` unmounts every device-mapper mount when it stops, so
a drop-in in `/run` makes its stop do nothing.

**The owner's system** needs no NVIDIA package: `nvidia-smi` is on the `PATH` (`/usr/local/bin`) and programs find
`libcuda.so.1` and the other libraries. Stage 0 writes two things into the root, `/etc/ld.so.conf.d/00-chutes-nvidia.conf`
and that link, and only when they are missing; a root that takes neither (a full disk) still starts.

- **Another NVIDIA driver in the image** stays installed and unused: the libraries of `/usr/lib/chutes-nvidia` come
  first, whatever version the image has, and its `nvidia-persistenced` and `nvidia-fabricmanager` are masked for the
  boot. A program that sets its own library path to the image's old driver finds a version that doesn't match.
- **Containers** get the GPUs with `--device nvidia.com/gpu=all`. Docker before 28.2 needs
  `{"features": {"cdi": true}}` in `/etc/docker/daemon.json`. Podman run as root with a user range of its own
  (`--userns`, `--uidmap`) isn't supported with the GPUs.

The owner's root has the driver's full rights: it can change the GPU's settings and reach its registers through
the driver. The kernel lockdown does not prevent that.

## Protocol

The stage-0 protocol (`chutes-owner-vm/v1`), with its listeners, claim checks, event log, keys,
the owner volume, data volumes and the handover, is in [owner-vm-protocol.md](owner-vm-protocol.md).

## Compatibility of owner systems

- **Required**: x86_64 and one ext4 root filesystem holding what the first claim checks
  (`image_incompatible` otherwise): `/etc/os-release` (or `/usr/lib/os-release`),
  `/usr/lib/systemd/systemd`, the systemd-networkd unit and `/usr/sbin/sshd`. Supported targets:
  Ubuntu 26.04 (the seed), Ubuntu 24.04, Debian 13.
- **The stage-0 kernel and command line govern the owner OS**: `lockdown=integrity
  module.sig_enforce=1` (only the stage-0 kernel's signed modules load: no DKMS or out-of-tree
  module), `panic=1`, `systemd.ssh_auto=no`, `systemd.import_credentials=no`. Kernel packages the
  owner installs are never booted.
- **Sysctls stage 0 set stay in force** until the owner's own `systemd-sysctl` sets them:
  `kernel.kexec_load_disabled=1` and `kernel.unprivileged_bpf_disabled=1` (one-way for the boot),
  `kernel.panic=10`, `kernel.panic_on_oops=1`, `kernel.sysrq=0`, `kernel.ctrl-alt-del=0`,
  `kernel.core_pattern=|/bin/false`, `fs.suid_dumpable=0`.
- **The power key**: graceful Stop is the ACPI power button. The owner OS must keep logind with
  `HandlePowerKey=poweroff` (the default) and its bus; otherwise every Stop waits 120 s and the VM is
  killed. The seed is checked at build time; an imported image is checked only by the owner.
- **Debian 13 with Docker**: Debian's `docker.io` 26 AppArmor profile denies unix sockets under this
  kernel. Run containers with `--security-opt apparmor=unconfined`.
- **AppArmor in the owner OS** works as usual (profiles are loaded by the owner's own
  `apparmor.service`).

## Shared pieces

- `roles/vtpm-quoter`: its `--reset-lockout` mode (TPM2_DictionaryAttackLockReset with the empty
  lockout auth) is the only path that resets the dictionary-attack lockout; the quote and the
  certificate read never do. Stage 0's GCP backend runs it once at service start, before the AK read
  and before either listener; a failure is logged.
- `roles/dm-verity`: the GCP install gate also admits `owner_vm_stage0` with
  `chutes_owner_kernel_lockdown` (the static GCP grub with the owner kernel line). Only the stage-0
  playbook sets both flags.
- `guest-tools/scripts/cpu-build-identity.py owner-vm-stage0`: the stage-0 identity (same source,
  lock and checkout rules as the managed one).
- `guest-tools/scripts/owner-vm-stage0-gcp-predict.py`: the stage-0 GCP prediction, which only
  `owner-vm-stage0.yml` runs, through the managed predictor `gcp-predict-measurements.py`.
- `guest-tools/scripts/guest-image-provenance.py`: the managed prediction loader refuses a stage-0
  prediction's marks (`build_identity_kind`/`_schema`/`_sha256`, `inputs.owner_vm_stage0_predictor`).

## Tests

`tests/owner_vm_stage0/` holds function tests (fake register, tools, volume and platform). `make
test` runs them with the rest of the suite; on their own, after `make venv`:

```bash
PYTHONPATH=src/chutes-vm-guest:src/chutes-owner-vm-stage0:src/chutes-attest:src/chutes-key-vault:tests/unit:. \
    poetry run pytest -q tests/owner_vm_stage0
```

`test_ovm_wire_sdk.py` serves the real stage-0 apps over TLS and drives them with the vms SDK's
owner-VM client in the SDK's own test world; it runs only when `CHUTES_SDK_ROOT` names a checkout of
the vms SDK (chutesai/chutes-vm-sdk) and the SDK's dependencies are importable, and is skipped
otherwise.
