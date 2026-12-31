# Releases

What changed in each release of the site's images, and the tag each image is built from.

## 1.15.0

The GPU guest and the Intel TDX storage guest carry this label. The CPU guests, the AMD SEV-SNP storage guest and the
Google Cloud images keep `1.14.0+vms14`.

### Guests

- **Evidence of official Chutes chutes:** a GPU guest that runs one answers in the form of sek8s images from
  1.6.0 on, so the same rules verify both. The quote binds the caller's nonce with the GPU and NVSwitch evidence
  of the answer. For the chute's own container it also binds the image digest, the chute and the launch config,
  which the answer names as `workload`.
- **RTX PRO 6000:** the images for this card have a contract of their own,
  `gpu-platform-launch-profiles.rtxpro6000.json`, with one GPU, 14 vCPUs and 112 GiB of memory per VM
  ([the GPU guest](tee-gpu-vm-guide.md)).
- **Storage:** models may take up to 75% of the data volume. When less than a tenth of it is free, the models
  used longest ago are deleted to make room for objects.
- **Owner VMs with GPUs:** their stage 0 has the NVIDIA driver 595.112.13.
- **Measurements:** both guests have measurements of their own for this release, in the
  [trust catalog](../README.md#published-measurements). Pin these to accept them.

### Hosts

- **QEMU** serves all virtual devices itself and reads no configuration file of the host.
- **NVIDIA driver:** GPU hosts have 595.112.13, the version of the GPU guests.
- **ECC:** an H200 host that restores ECC also does so before the first inventory of a boot, where the last guest
  left it off. If a GPU's ECC doesn't read on after that, the host leases none of its GPUs until the next boot.
- **RTX PRO 6000 hosts** check each GPU on its own. ECC that a guest left off is put back before the host driver is
  loaded at a start, and after a lease. A GPU without ECC, or one that fails NVIDIA's tool or driver, stays out until
  the next boot, and the host leases the others. Only a tool that hangs at a start and still holds its GPU keeps the
  whole host from leasing until the next boot.
- **Processor cores:** every GPU of a host has CPUs of its own on each node, and a guest runs on those of its
  GPUs.
- **Whole boards:** a host that leases its H200 GPUs one by one can also lease the whole board to one guest, in
  Protected PCIe mode.
- **Unbinding a GPU:** an unbind that waits for its device's last user holds up only that device.

## 1.14.0+vms14

### Guests

- **Kernel:** Ubuntu 26.04's kernel 7.0.0-56.56. The managed bare-metal guests boot it rebuilt from Ubuntu's
  source with the patches in `guest-tools/kernel/patches/7.0.0-56.56/`. The Google Cloud guests and every owner
  image boot Ubuntu's own signed build. The Google Cloud guests carry no other kernel.
- **Kernel modules:** the images refuse SCTP, SMC, the vsock transports and the VM Generation ID driver. A
  customer's container can't open an SCTP or SMC socket. The files that refuse them are among the measured
  files ([access configuration](verify-access-config.md)).
- **Network:** the managed guests drop TCP packets over IPv4 whose IP header carries options.
- **Owner VMs with a stage 0:** stage 0 refuses the same modules and drops the same packets until the
  handover. The owner's system then has module settings and packet rules of its own.
- **GPU guests on Intel TDX:** the guest has no vsock device, and quotes go through the kernel's configfs-tsm
  only.

### Hosts

- **QEMU** runs as a user of its own for each guest, with limits on memory, tasks and devices
  ([QEMU confinement](host-launch.md#qemu-confinement)).
- **Kernel:** every Ubuntu 26.04 host runs 7.0.0-56.
- **Quotes:** the quote service listens on a socket file, and QEMU asks it there.

## Rebuild an image

Check out the tag of the image you want, with its submodules, and follow `docs/building-images.md` of that tag.

| Image | Inventory in `ansible/guest/` | Tag |
|---|---|---|
| GPU guest for NVIDIA H200, Intel TDX | `inventory.tdx-vms-gpu.yml` | `1.15.0` |
| GPU guest for NVIDIA RTX PRO 6000, Intel TDX | `inventory.tdx-vms-gpu.yml` | `1.15.0-rtxpro6000` |
| Storage guest, Intel TDX | `inventory.storage-vms.yml` | `1.15.0` |

The receipts of the `1.14.0+vms14` images name commits that aren't in this repository, so those images can't be
checked against their source here.

The host image that starts the bare-metal guests ([L0](../README.md#terms)) can't be rebuilt from this
repository, which holds the host launcher but not the image's recipe or the host agent. Only a GPU guest's
prediction needs an L0 image: it reads QEMU and the firmware out of it.
