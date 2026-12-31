# Host launch

The host launcher (`python3 -m chutes.guest`, in `host-tools/scripts/chutes/`) starts every guest on
a bare-metal host: the chute, storage and metadata guests, CPU and GPU, on Intel TDX and AMD
SEV-SNP, and the owner VMs. This page describes how it confines QEMU and the board QEMU emulates.
The [README's Terms](../README.md#terms) define the L0 and the host launcher.

## QEMU confinement

Every guest's QEMU starts the same way: chute, storage and metadata guests and owner VMs, CPU and GPU,
on TDX and SEV-SNP.

- **User.** QEMU opens its disks, TAP, sockets and devices as root and then changes to a numeric user
  of its own, one per running guest (`-run-with user=`), with no capability and with `no_new_privs`. A
  TDX guest's QEMU has the quote service's group, because it opens that service's socket at every quote.
- **System calls.** `-sandbox on,obsolete=deny,resourcecontrol=deny` is QEMU's seccomp filter for its
  default and obsolete system-call sets and its scheduler/affinity (resource-control) calls. NUMA
  placement uses `numactl` and bound memory backends, not those calls. `spawn=deny` and
  `elevateprivileges=deny` are withheld because QEMU installs the filter before `-daemonize` forks and
  before it changes its user. A second filter, from the launcher, leaves UNIX sockets as the only socket
  family and refuses io_uring, System V IPC and POSIX message queues.
- **Files.** QEMU starts in a mount namespace of its own whose `/run` holds only the guests' folder, the
  quote service's and, while a measurement capture is made, the capture's. The rest of the file system is the host's, under the guest user's permissions.
  For the references a tenant's qcow2 header can carry, the root-image policy
  ([cpu-byovm.md](cpu-byovm.md#the-root-image)) is the control.
- **Limits.** With `--systemd-scope`, QEMU runs in a systemd scope that limits its memory and tasks and
  lists the device files it may open. A host that runs the host agent starts guests in no other way.
- **Virtual devices.** QEMU serves all virtual devices itself.
- **Network.** A guest's TAP has one form: frames go through QEMU itself.
  The launcher refuses a TAP that does not belong to root or that a process still holds.
- **Checks.** Before the start, the launcher runs the exact binary the argv execs (`--qemu-binary`,
  otherwise `qemu-system-x86_64`) with the `-sandbox` option above and `-version`, and refuses the launch
  if that fails. After the start, it reads each QEMU thread's user,
  groups, capabilities and filters, the TAP's form and the scope's limits back from the kernel, and
  stops the guest when one is not as launched.

`--foreground`, for development, keeps the caller's user and skips the checks after the start. A host
that runs the host agent refuses it.

## The emulated board

Every chute, storage and metadata guest (CPU and GPU, bare-metal TDX and SEV-SNP) and every owner
VM on a bare-metal host boots QEMU's q35 board with no HPET, PIT (with its PC speaker), ICH9 SATA
controller, ICH9 SMBus (with its SPD EEPROMs), TCO watchdog or kvmvapic, and with vmport off.

- **One record, one builder.** `host-tools/scripts/chutes/guest/board-model.26.04.json`
  (`chutes.board-model.v1`) names every board device as removed, kept with its reason, or absent.
  A removed device names the `-machine` option (`hpet=off`, `pit=off`, `sata=off`, `smbus=off`,
  `vmport=off`) or the `-global` (`ICH9-LPC.enable_tco=off`, `apic-common.vapic=off`) that removes
  it. One builder (`chutes.guest.machine`) produces every `-machine` string and `-global` from the
  record; the host launcher refuses to adopt a QEMU whose `-machine` value or `-global` sequence
  differs, and refuses to start when the record does not load or, on bare-metal SEV-SNP, when the
  SEV-SNP launch-profile contract's `board_model_sha256` differs.
- **What binds each removal.** The HPET's absence is bound by the ACPI tables (measured into RTMR0
  on bare-metal TDX, checked by the firmware on bare-metal SEV-SNP for a release that proves the
  checking firmware's enforcement) together with the managed guest kernel (the patch
  `0009-k-j-no-forced-hpet-or-host-chosen-rcba.patch`), which adopts no HPET the tables do not
  describe, even one a chipset quirk would take from a modified QEMU's Intel LPC id, and never maps
  the root-complex register block a host-presented chipset offers; owner VMs boot the Ubuntu archive
  kernel, so on them the HPET's timer is configuration ([The kernel](cpu-byovm.md#the-kernel)).
  Every other removal is configuration, not a guarantee against a host running a modified QEMU,
  which can present devices the tables do not describe.
- **What stays.** Each kept device carries its reason in the record: the q35 host bridge and the
  ICH9 LPC bridge, the ACPI fixed-hardware blocks and the ACPI PM timer (the firmware's timer and
  the SEV-SNP calibration reference, so its `acpi_pm` clocksource stays a host-backed fallback), the
  RTC, the IOAPIC (and on SEV-SNP the i8259 PIC), fw_cfg with its DMA, COM1 (the firmware's banner
  and refusal line), the CPU, memory and ACPI PCI hot-plug blocks (the last one's presence keeps
  native PCIe hot-plug withheld in the root bus's `_OSC`), the PCIe root ports and expanders the
  GPUs sit behind, and the argv's own disks, network and GPUs.
- **Pins.** The removals change the platform tables, so the TDX measurements (RTMR0) and the
  SEV-SNP table transcripts are derived from the record's builder and pinned at the build step; an
  owner re-measures its artifact against the rebuilt platform contract.

## QEMU on SEV-SNP hosts

SEV-SNP hosts run Ubuntu 26.04 with its pinned kernel and Chutes' own package
`qemu-system-x86=1:10.2.1+ds-1ubuntu3.4+chutes2`, checked by package version and binary digest; the
sandbox probe runs against that binary.
