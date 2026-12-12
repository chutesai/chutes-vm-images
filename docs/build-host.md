# Build host

A guest build runs on a KVM host with libvirt; the [build guide](building-images.md#build-host) lists the tools it
needs. This page covers the build VM, build speed, the optional package cache and snapshot mirror,
and recovery from a failed build.

## Build VM

`roles/run-vm` boots the build VM as libvirt domain `tdx-build` (`vm_name` in
`playbooks/group_vars/host.yml`): 8 vCPUs, 16384 MiB, fixed MAC `52:54:00:60:a6:0a` and a static
DHCP reservation `192.168.122.176` the role adds to the `default` network
(`roles/run-vm/defaults/main.yml`). The build disk is the fixed
`/var/lib/libvirt/images/tdx-guest.qcow2`, so one build runs per host at a time.

## Speed

- **Root size.** Every class grows the base image by `12G` (`base_img_resize`; CPU:
  `ansible/guest/vars/cpu-release.yml`, GPU: run-vm's default). The build fails, naming
  `base_img_resize`, when less than 2 GiB is free; raise it with `-e base_img_resize=<size>` (a GPU
  owner build: in its `--extra-vars-file` overlay). Seal time follows the partition size.
- **One build per host boot, or reboot between builds.** The image's `BOOT`/`UEFI` partition
  labels make systemd unmount an Ubuntu cloud build host's `/boot` and `/boot/efi` when the
  dm-verity role's loop device detaches. The next libguestfs call then fails ("supermin exited
  with error status 1").
- **Run a release's two builders on separate hosts.** run-vm's fixed `tdx-build` domain, MAC,
  address and disk path allow one build per host.
- **Disks.** Put `out/` (the build outputs) and `/var/lib/libvirt/images` on fast local disks, each its
  own file system. Do not use an md (mdadm RAID) array: the build guest's initramfs hook writes the
  build host's array UUIDs into the sealed initrd (`etc/mdadm/mdadm.conf`), so two RAID hosts build
  different images.

## Package cache

Optional. `CHUTES_BUILD_APT_CACHE_DIR=<dir>` (or `-e build_apt_cache_dir=<dir>`), an absolute
directory outside the checkout, keeps the downloaded `.deb` archives. Before the first install the
build keeps a cached file only when its SHA256 is the package index's (`apt-archive-cache.py`). The
seal empties `var/cache/apt/archives` and no record names the cache, so the image is the same with
or without it.

## Snapshot mirror

Optional. `-e apt_fetch_base_url=<url>` fetches the pinned snapshot through a mirror whose path ends
with the snapshot's `/ubuntu/<T>`. Every `InRelease` fetched through it must equal the bytes pinned
in `build-inputs/apt-snapshot-inrelease.json` (`apt-fetch-split.py verify-fetch`). The exact Podman
package, a file of the same snapshot, is downloaded through it too and checked against its pinned
SHA256. The seal rewrites the sources to `apt_mirror` and refuses a root that names the mirror's
host; no record or measurement names the URL.

## Recover from a failed build

```bash
virsh destroy tdx-build; virsh undefine --nvram tdx-build
rm -f /var/lib/libvirt/images/tdx-guest.qcow2 out/image/<build_env>/<V>-prepared.qcow2*
```

Then rerun with `NO_CACHE=true`. A GPU build also removes its source-manifest partials under
`out/image/gpu`, deletes the `source` output directory and reruns `source`.
