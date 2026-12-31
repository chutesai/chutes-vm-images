# Access configuration verification

`verify-access-config` ships only on CPU TDX images: the bare-metal TDX chute and storage guests,
the Google Cloud TDX image, the stage-0 TDX images and the CPU BYOVM TDX images.
SEV-SNP images (which have no RTMRs) and GPU images (whose measured paths come from a JSON
manifest), GPU owner images included, do not carry it. It runs in a shell inside the guest and
checks the files that control access to the guest against RTMR3.

## What is measured

Every CPU TDX image boots a read-only dm-verity root. At systemd stage, once that root is
mounted and before networking, the attestation service or the agent start,
`rtmr3-extend.service` runs `rtmr3-extend-runtime`, which:

1. requires RTMR3 to be in its initial all-zero state;
2. hashes every regular file under the paths in `/etc/tdx-measure.conf` (directories walked
   recursively, symlinks skipped, the per-boot SSH host keys excluded, all entries sorted),
   checks each canonical file against the SHA-384 baseline in
   `/etc/tdx-rtmr3-expected-hashes`, and extends RTMR3 with each file's SHA-384;
3. extends RTMR3 with the SHA-384 of the one `verity.roothash` on the kernel command line;
4. compares the hardware RTMR3 with the value it computed.

Any failure powers the TD off (`FailureAction=poweroff-force`), and the attestation service and
the agent require the unit. The baseline is written onto the root before the root is sealed (the
dm-verity role re-bakes it after its last measured files are installed), so the verity root hash
covers it, and step 3 binds that root hash into RTMR3. There is no initramfs stage,
and a TDX debug build keeps the verity root (`force_dm_verity`).

The measured paths include:

| Path | What it controls |
|---|---|
| `/etc/ssh/` | SSH daemon configuration (the per-boot host keys are excluded) |
| `/etc/pam.d/`, `/etc/security/` | PAM authentication stack and login policy |
| `/root/.ssh/` | SSH public keys granted root access |
| `/etc/passwd`, `/etc/shadow` | Account definitions and password hashes |
| `/etc/sudoers`, `/etc/sudoers.d/` | Privilege escalation rules |
| `/etc/nsswitch.conf`, `/etc/login.defs`, `/etc/shells` | Name-service and login policy |
| `/etc/default/grub` | GRUB defaults (read only when GRUB boots the disk) |
| `/etc/nginx/conf.d/` | The measured nginx attestation front of managed CPU images (owner images have none) |
| `/usr/local/bin/verify-access-config`, `/usr/local/bin/tdx-ccel` | The access-verification tools |
| `/usr/local/bin/tdx-rtmr-extend`, `/usr/local/sbin/rtmr3-extend-runtime`, the RTMR3 unit and drop-ins | The measurement implementation and its service ordering |
| the boot-hardening gate, its unit and drop-ins, `/etc/modprobe.d/chutes-no-vsock.conf`, `/etc/modprobe.d/chutes-no-sctp-smc.conf`, `/etc/modprobe.d/chutes-no-vmgenid.conf` | Fail-closed boot hardening |

The image's `/etc/tdx-measure.conf` (in the repository:
`ansible/guest/roles/rtmr3-measure/files/tdx-measure-cpu.conf`) is the authoritative list.

## Run

```bash
verify-access-config
```

The tool does the following in order:

1. **Session info**: current time and last boot time, which is not attested
   (see [Boot time](#boot-time))
2. **SSH authorized keys**: fingerprint and comment for every authorized key
3. **SSH daemon configuration**: authentication settings, permitted login methods
4. **PAM SSH authentication stack**: active PAM auth entries for the SSH service
5. **Console access configuration**: the live kernel command line from `/proc/cmdline` and its
   `systemd.mask=` entries; `/etc/default/grub` shown as informational only (GRUB reads it only
   when it boots the disk, as on Google Cloud TDX; direct-boot TDs never read it); and the live
   systemd state of every getty/serial console service. The step fails if any console is running
6. **User accounts**: all accounts with interactive shells
7. **Password status**: lock state for every account in `/etc/shadow`
8. **Sudo rules**: all sudo grants
9. **RTMR3 replay**: computes the expected RTMR3 from the current on-disk state with the
   runtime extender's chain (the measured files, then the one `verity.roothash` of
   `/proc/cmdline`; a command line without exactly one is an error), then reads RTMR3 from a TDX
   quote generated locally in the guest and compares

## Results

**`✓ PASS`**: the files on disk match the RTMR3 replay computed in this guest, and no
interactive console service is running. This is an in-guest consistency check: the quote the
tool reads is generated and parsed inside the same guest and is not verified (no signature,
certificate-chain or collateral check), so a PASS is only as trustworthy as the guest software
that prints it. Hardware-rooted verification requires `chutes-attest` against the validator's
pinned measurements: it verifies the quote and compares its measurements, RTMR3 included, with the
values pinned for the image.

**`✗ FAIL (RTMR3 mismatch)`**: the current filesystem does not match the RTMR3 of the local
quote: a file in the measured set differs from what the runtime extender measured at boot. The
output includes per-file SHA-384 hashes to help identify which file changed.
**Treat the VM as compromised and do not continue the session.**

**`✗ FAIL (console active)`**: an interactive getty or serial console service is
running. A correctly built image runs none. **Treat the VM as compromised and do not
continue the session.**

**`ERROR`**: the tool could not complete the comparison (for example a missing TDX quote
generator, a non-TDX environment, or a kernel command line without exactly one
`verity.roothash`). No PASS was obtained; verify with `chutes-attest` instead.

Run `verify-access-config` at the **start of every session** as a quick in-guest check, and use
`chutes-attest` against the validator's pinned measurements for the hardware-rooted answer. RTMR3
is re-measured from scratch on every boot, so repeat both after any reboot.

## Boot time

RTMR3 tells you **what** was measured, not **when** the VM was booted. The boot time shown by
`verify-access-config` is read from the kernel and is **not** cryptographically attested.

Note the boot time when you first connect:

```bash
uptime -s        # e.g.  2026-05-11 10:30:45
```

If this value changes between checks, the VM was rebooted during your session. A reboot is not
itself a security event: RTMR3 is re-measured from the same image at every boot. However you
should:

1. Re-run `verify-access-config` and `chutes-attest` after the reboot
2. Note whether you expected the reboot
