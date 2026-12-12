# Guest time and freshness

A guest's wall clock is host-controlled: the boot gates run before any network time source, the
QEMU launchers pass no `-rtc` option (the RTC is the host clock), and the images synchronise
against unauthenticated NTP (`ansible/guest/roles/common/tasks/system.yml`, `pool.ntp.org`) after
boot. Every validity window a guest judges with that clock is therefore **advisory**. Freshness is
decided by the Chutes validator's state and, on TDX, by the guest's monotonic runtime-attestation
fence. This page lists the windows, what each protects, the controls that do not depend on them,
and where freshness is decided.

## Advisory windows

Each check below except the placement fence carries the marker comment
`# Advisory window: the validator's nonce, one-use and lease state is the freshness authority (docs/guest-time-and-freshness.md).`
(checked by `tests/unit/test_guest_time_advisory.py`).

| Window | Where | Clock | What it protects |
|---|---|---|---|
| GPU launch claims `issued_at <= now < expires_at` | `chutes_agent/gpu_boot_gate.py` `verify_boot` (the GPU boot gate; `main()` passes no `now`) | host RTC, pre-network | Nothing on its own: the gate's value is the signature, the measured key, the command-line and profile binding. A replayed, expired envelope still cannot register: the validator's one-use reservation/lease and runtime nonce decide. |
| BYOVM signed launch claims `issued <= now < expires`, lifetime <= 900 s | `chutes_vm_guest/claims.py` `parse_exact_signed_vm_claims` (called from `boot.py` without `now`) | host RTC, pre-network | The same: the envelope is bound to one reservation and one launch nonce that the validator consumes once. |
| Launch token `exp` | `chutes_agent/workload_credentials.py` `verify_launch_jwt` | guest wall clock | The token arrives only over the validator-pinned deploy channel; the placement, its lease and the delegated leaf are the validator's state. The expiry check stays, as defence in depth. |
| Provisioning token `iat`/`exp` (60 s leeway) | `chutes_provision/token.py` `verify_provision_token` | guest wall clock (PyJWT `datetime.now`) | Backed by single use: consumed jtis are recorded for the rest of the boot in a root-only tmpfs registry beside the WireGuard peer map (`/run/chutes-wg/consumed-jtis.json`); it survives a service restart, not a reboot, and is never pruned by the clock, so stepping the clock cannot revive a consumed token. |
| Placement fence `placed_at` | `chutes_guest_common/wg_peer_state.py` | guest wall clock | The `config_id`, generation and binding checks refuse every token the time comparison would. |

Of the guest's single-use caches, only the provisioning-token registry is boot-persistent.

## Clock-independent controls

No guest-side secret or state is released on a window alone. Registration consumes a one-use
reservation or voucher at the validator, every runtime re-attestation answers a fresh single-use
nonce from the validator, GPU leases and storage keys are released by the validator against its own
lease and nonce state, and provisioning is gated by the attested TLS channel, the placement fence
and the single-use registry. Stepping the guest clock forward or back therefore gains the host
nothing beyond what the validator would refuse anyway. NTP configuration is not a security control.

## Authoritative freshness sources

- **Validator state.** The validator's single-use nonces, one-use reservations, vouchers and
  leases, and its bound on the age of a guest's last successful runtime attestation, all judged on
  the validator's own clock. Past that bound the validator stops accepting the guest.
- **The guest's monotonic fence (TDX).** The CPU agent re-attests every 600 s, retries a no-verdict
  failure for at most 900 s of monotonic time, and ends the agent (exit 78, the unit powers the TD
  off) on a decided refusal (401/403/404/409/410) or when no attestation succeeded for 600 + 900 s
  since its per-boot anchor. On TDX the monotonic clock is the TDX-module TSC, which the host does
  not control after TD creation, so a genuine TD stops serving at most about 1615 s after its
  anchor. The GPU registrar applies the same no-verdict grace to GPU TDs.

## SEV-SNP without Secure TSC

The SEV-SNP image classes configure no Secure TSC. There `time.monotonic()` and every sleep rest on
hypervisor-supplied time, so the guest-side fence and the 300 s after which a chute guest forgets
a learned storage peer (in the measured relay through which a chute reaches the storage guests,
`RELAY_PEER_TTL_SECONDS` in `chutes_agent/egress.py`) are advisory as well; the validator's age
bound, judged on the validator's clock, is the backstop.

## Revocation

- A measurement is revoked by a tombstone in the published measurement document's
  `revoked_measurements` list, never by deleting its pin. `render-tee-measurements.py` keeps the
  list whole and refuses to add a name that has been revoked. Never remove a tombstone.
- A retired release fails verification once its `retired` status is served: chutes-attest's
  `release_active` check refuses it, and the validator serves that status with the instance
  evidence it relays to chutes-attest (`--evidence-url`) and in its public release read.
