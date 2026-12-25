# Owner-VM stage-0 protocol

The owner-VM stage 0 ([owner-vm.md](owner-vm.md)) in detail: its protocol (`chutes-owner-vm/v1`),
with the listeners, the claim and its checks, the event log and the keys, then the owner volume,
data volumes and the handover. Module names without a package are in
`src/chutes-owner-vm-stage0/chutes_owner_vm_stage0/`.

## Listeners and messages

| Listener | Routes | Authorisation |
|---|---|---|
| 8443 | TDX `/tdx/quote`; SEV-SNP `/snp/report`, `/snp/cert-chain`; GCP SEV-SNP also `/vtpm/quote` | none; REPORTDATA = sha256(public-quote tag ‖ nonce) ‖ sha256(SPKI) |
| 8443 | `/owner-vm/v1/event-log`, `/owner-vm/v1/status` | none |
| 8443 | `/vm/identity` (bare metal: the validator-signed launch claims) | claim token |
| 8443 | `/gpu/owner-evidence?nonce=` (GPU stage 0 only): `chutes.gpu-owner-evidence.v1`, NVIDIA's evidence of the VM's GPUs and NVSwitches under sha256(`chutes-gpu-owner-v1\0` ‖ nonce ‖ sha256(SPKI)), as GPU BYOVM guests serve it; 409: retry | claim token |
| 8444 | `/owner-vm/v1/{volume, claim, keys, progress, result, commit, rescue-commit}` | claim token, and the owner's claim key (OCK) signature on claim, keys and commits |
| 8444 | `GET /owner-vm/v2/volumes` (the OS volume and the attached data volumes) | claim token |
| 8444 | `/owner-vm/v1/ssh-unlock` ([Unlock over SSH](#unlock-over-ssh-ssh-phrasev1)) | claim token |

One per-boot TLS key serves both listeners; the owner pins it from the verified evidence.

- **Encodings.** Canonical JSON (`json.dumps(sort_keys=True, separators=(",", ":"),
  ensure_ascii=False, allow_nan=False)`, UTF-8), lowercase hex, padded standard base64, Ed25519 over
  `<schema>\n` ‖ canonical(body without `signature`); `claim_sha256`/`result_sha256` = sha256 of the
  canonical document; H(set) = sha256(`chutes-owner-vm/v1/claim-key-set\0` ‖ canonical(sorted set)).
- **Refusals.** An error is a non-2xx answer whose body is exactly `{"refusal": "<code>"}`. The
  codes are `REFUSAL_CODES` in `protocol.py`, which the heartbeat also reports, and the HTTP-only
  `result_not_ready`, `claim_other_boot` and `volume_data_too_many`. A transient condition (the
  Chutes validator or the register did not take the commit) is a 503 without a code: the client
  retries.
- **Claim token** (`token.py`). ES256 compact JWS, `typ` `chutes-owner-vm/v1/claim-token`, optional
  `kid`, payload exactly `{iss, purpose, aud, vm_id, claim_key_set_sha256, iat, exp, jti}`,
  `exp - iat <= 600`, never consumed. `aud` is the server id (bare metal) or the GCE instance id
  that stage 0 reads from its own AK certificate's CN (on TDX from the vTPM's NV index `0x01c10000`;
  the vTPM is never evidence on TDX). A wrong token is 401 `claim_token_invalid`.
- **Checks** (`service.py`, in this order). *claim-once*: one claim per boot. *claim-check*: schema,
  OCK signature, the claim key in the set, `stage0_spki_sha256` (a valid claim made for another
  boot's TLS key is `claim_other_boot`), `vm_id`, H(set) against the token and the launch.
  *volume-check*: the volume state against the mode (`first_claim`, `unlock` or `recover`) and the
  header copy against `expected_header_sha256`. *ownership-event*: the register at its baseline,
  then **the ownership event** `chutes-owner-vm/v1/ownership` over `{vm_id, stage0_release,
  claim_key_set_sha256, claim_key_spki_sha256, boot_id, stage0_spki_sha256, claim_sha256,
  source_sha256}`, before any key or root. `source_sha256` is sha256 of the canonical `{type: image,
  ciphertext_sha256, plaintext_sha256, plaintext_bytes, header_sha256}` of a first claim's image, or
  null (the seed, an unlock, a recovery). Five refusals before ownership-event refuse the boot; after
  it only a restart resets it.
- **Event log** (`events.py`). `{schema, register, algorithm, baseline, events: [{label, digest,
  body_b64}]}`; digest = H(`<label>\0` ‖ canonical(body)), extended as register = H(register ‖
  digest). TDX (bare metal and GCP): RTMR3, SHA-384, baseline recorded at the service's first start
  after `rtmr3-extend.service`. GCP SEV-SNP: vTPM PCR15, SHA-256, baseline zero. Bare-metal SEV-SNP
  has no register and no log (404); its binding is the per-launch HOST_DATA
  sha256(`chutes-owner-vm/v1/snp-host-data\0` ‖ H(set) ‖ vm_id (16 bytes) ‖ u64be(launch
  generation)), which stage 0 compares with its own report before it listens
  (`host_data_mismatch` otherwise).
- **Keys** (`chutes-owner-vm/v1/keys`). Accepted from the claiming session only, bound to `boot_id`
  and `claim_sha256`: the volume key, root's SSH keys, 1-8 WireGuard peers, the generation floor and
  the first-claim source (`seed` or an `image` with its URL, digests and image key). A source that
  does not hash to the claim's `source_sha256` is `image_source_mismatch`, refused before any key is
  used or anything is fetched.
- **Data volumes** (feature `data-volumes/v1`, at most one per VM). `chutes-owner-vm/v2/keys` is
  the v1 keys message plus `volumes` (entries of exactly `VOLUME_ENTRY_KEYS`, each with its own
  32-byte key); a v1 message means no volumes. Its answer is `chutes-owner-vm/v2/claim-result`, the
  v1 result plus one `VOLUME_RESULT_KEYS` entry per volume. See [Data volumes](#data-volumes).
- **Image fetch** (`image.py`). An outbound GET of the keys message's URL, a V4 signed URL of one
  pinned generation in a GCS bucket, over public TLS only (the system CA bundle), no redirect, no
  proxy environment. A dropped connection is resumed with `Range: bytes=<received>-` up to three
  times; a resumed answer must be the 206 of exactly that byte of the same object (`Content-Range`
  start and total, `ETag`). The ciphertext digest and the AEAD cover every byte either way.
- **Result** (`chutes-owner-vm/v1/claim-result`, a closed key set). Generations read and written,
  the LUKS UUID and header pins, the host key, the WireGuard block (server key, port 51820,
  10.66.0.1, peers from 10.66.0.2), the image plaintext digest, and in rescue the rescue host key,
  `fs_check` and `fs_counters_ok`.
- **Recovery** (`mode: recover`). For an owner client restored from a backup taken before its first
  claim. The claim names the header the client observed on `GET volume` (`expected_header_sha256`)
  and runs the four checks (claim-once to ownership-event) like any claim. The volume key must open the header (a wrong key is `key_rejected`
  with nothing read or mapped); then it proceeds as an unlock. Its result also carries
  `generation_record` and `launch_generation` (bare metal; null elsewhere), so the client re-pins
  before its commit.
- **Keys and logs.** Stage 0 clears its own key buffers after use. Immutable copies of the request
  stay in process memory until it is reused; after the handover only the owner, who holds the keys,
  can read that memory. No key, token, URL or claim is logged; `httpx` and `httpcore` log at
  WARNING, because an image URL is a signed read grant.
- **Commit / rescue-commit.** OCK-signed `{result_sha256}`; idempotent. Bare metal first seals guest
  authority with the Chutes validator (`ready` with the `os` mount entry at its new generation, or
  `seal`), then the handover or rescue event is extended, then the handover or rescue starts. The
  Chutes validator's final refusal of `ready` or `seal` (HTTP 409 with exactly
  `{"detail": {"schema": "chutes-owner-vm/v1/guest-refusal", "code", "final": true}}`) ends the
  retries: stage 0 refuses that commit and every later one with `generation_stale` (a stale volume
  generation) or `launch_refused` (any other final code), reports it in its status and heartbeats,
  extends nothing and hands nothing over. Any other failure stays a retryable 503.

## Unlock over SSH (`ssh-phrase/v1`)

An owner who chose "Unlock over SSH" when creating the VM on the site (vms.chutes.ai) has no claim
keys. The site confirms the VM with `claim_key_set_sha256 = H(document)` (the claim-key-set label
over the canonical object
`{mode: "ssh-phrase/v1", ssh_authorized_keys: [key], gateway_wireguard_key: key}`), which the claim
token binds, so a strict claim of that VM is `claim_key_unexpected` and the mode is fixed for its
life (`ssh_unlock.py`). The gateway is the Chutes SSH gateway: the WireGuard peer, named by
`gateway_wireguard_key`, through which the site's SSH session reaches the VM.

- `POST /owner-vm/v1/ssh-unlock` (8444, claim token) `{schema, vm_id, document}`. The boot's first
  call extends `chutes-owner-vm/v1/ssh-unlock-event` `{vm_id, boot_id, document_sha256}` (and sets
  the claim marker), brings wg0 up with only the gateway's peer at 10.66.0.2/32 (until the handover
  only TCP 22 from it passes) and starts `owner-vm-unlock-sshd.service` on 10.66.0.1:22 (a per-boot
  Ed25519 host key, root with the document's keys, the prompt as `ForceCommand`, nothing forwarded).
  Later calls are idempotent; `GET` reads the state.
- The prompt (`chutes_guest_common/owner_unlock_prompt.py`). On a blank disk stage 0 generates a 24-word
  phrase, shows it once and asks for three of its words; the first claim then runs from the seed
  with a volume key derived from the phrase and the VM id. On a LUKS2 disk an invalid phrase is
  refused before any disk access and a wrong one (`phrase_wrong`) keeps the boot locked: 5 attempts
  per session, a 30 s delay per attempt after 10 wrong ones in a boot, never a wipe.
- Then bare metal's `ready`, the handover event and the soft-reboot, once the gateway has read the
  owner OS's host key with `GET` (at most 30 s). wg0 keeps the gateway's peer in the owner OS.

## The owner volume

- **Format and open** (`volume.py`). The BYOVM integrity policy (LUKS2 aes-xts-plain64 +
  hmac(sha256), journal, argon2id, one keyslot, 16 MiB header, 4 KiB sectors) through
  `chutes_guest_common.luks_policy`; the header region is read once into memory, validated and handed to
  cryptsetup as the detached header; the key reaches cryptsetup only on stdin. Bare metal finds the
  disk by the declaration's `volume_id` SCSI serial; GCP by the disk named `owner-os`, never the
  boot disk. A mapping is used only if its device number is the kernel's for that mapping name.
- **Layout and record** (`record.py`). `owner-os` holds at [0, 4 KiB)
  `chutes-owner-vm/v1/generation\0` ‖ canonical `{vm_id, generation, stage0_release, written_at,
  ext4_kbytes_written, jbd2_sequence}`; `owner-root` is a dm-linear device over it from 1 MiB.
- **First claim.** Format, record 1, the seed block-copied (or the owner's image streamed through
  the AEAD reader `image.py`: AES-256-GCM in 4 MiB chunks, each bound to the header, its index and
  whether it is the last), `e2fsck -fp`, `resize2fs`, `tune2fs -U random`, then the offline integration
  ([Handover](#handover)).
- **Resumed first claim** (`resume_first_claim`). A new claim of a new boot that restarts the
  client's own interrupted first claim. This VM's generation-1 record means the format completed
  and the claim restarts from it; a zero record region restarts it from the format; any other
  record, or a record region that cannot be read, is `volume_initialised` and nothing is formatted.
  An interruption between the header write and the tag wipe's first block is refused like one
  during the header write.
- **Unlock.** The record must be this VM's and at least the floor; the ext4 lifetime-writes counter
  and journal sequence must not have gone back (`fs_counter_regressed`); `e2fsck -p`; record G+1
  with the post-check counters.
- **Rescue.** Record G+1 first, then `e2fsck -n` (report only); an unreadable superblock is
  reported, never refused. After the rescue-commit the secrets are dropped, `owner-root` is mounted
  read-write at `/mnt/owner` only if it was clean, and `owner-vm-rescue-sshd.service` starts with the
  keys message's SSH keys.

## Data volumes

`GET /owner-vm/v2/volumes` answers the OS volume as `os` and the attached data disks as `data`
(`data_volume.py`). On GCP the data disks are the whole-disk NVMe namespaces named `ovol-<32 hex>`,
never the boot disk or `owner-os`; more of them than the settings allow is `volume_data_too_many`
before any header is read. Discovery is never evidence.

- **The data-volume check** runs before any key is used: every keys entry must resolve to exactly
  one such disk, distinct from `owner-os` and from every other entry, in a state that fits its mode
  (`first_use`, `resume_first_use`, `open` or `recover`). A failure here refuses the session
  (`volume_data_absent`, `volume_data_blank`, `volume_data_initialised`,
  `volume_data_header_mismatch` or `volume_data_luks_policy`).
- **The data-volume step** runs after the OS volume. Each volume runs under its own handler and ends
  `mounted`, `open` or `closed`; its own outcome (`VOLUME_REFUSAL_CODES`) is reported in its result
  entry and never refuses the session. `first_use` formats and writes record 1 only after the
  filesystem exists; `open` and `recover` check the record, floor, superblock and counters, run
  `e2fsck -p` and write G+1; `recover` never formats.
- **Mount.** Each clean volume is mounted at its `mount_path` inside the prepared owner root before
  the handover. A rescue mounts a clean volume at `/mnt/volumes/<volume_id>` after the
  rescue-commit.

## Handover

At every unlock (`handover.prepare_root`): mount `owner-root` at `/run/nextroot`, bind stage 0's
module tree read-only at `usr/lib/modules/<release>`, and write the login keys
`/run/chutes-owner/ssh/<user>` (0600, owned by that user) and the boot's netplan.

At a first claim the integration (`integrate.py`) edits the mounted root offline (nothing from the
owner volume is executed): fstab with every active line commented and the one `owner-root` line,
other network configuration moved aside and networkd enabled, cloud-init disabled, Google agents
masked, an sshd drop-in `00-chutes-owner-vm.conf` (ListenAddress 10.66.0.1, root by key only,
`AuthorizedKeysFile /run/chutes-owner/ssh/%u`), kernel packages pinned to -1 with
`update-grub`/`grub-install`/`update-initramfs` diverted, an empty machine-id and a fresh Ed25519
host key.

After the commit (`handover.finish`): unmount `/run/chutes-vm` (every stage-0 secret at once),
delete the `chutes_vm` nft table, write `/run/chutes-owner-vm/handover.json`, `systemctl
soft-reboot`. Kernel wg0 (10.66.0.1/24, port 51820, MTU 1280), addresses, routes, dm mappings and
`/run` persist into the owner OS. A `reboot` or a crash returns to stage 0 (the owner unlocks
again); `poweroff` stops the VM. On GCP the owner's networkd takes over the lease's address and
routes from the handover netplan; stage 0's own `.network` file never reaches the owner OS.

What the handover takes care of:

1. **Logins.** The networkd drop-in carries only `ManageForeignRoutingPolicyRules=no`;
   `ManageForeignRoutes=no` would leave the NIC configuring and stall logins.
2. **AppArmor and systemd's sockets.** AppArmor mediates an AF_UNIX peer by the socket's bound path,
   and the soft-reboot would otherwise leave the sockets PID 1 bound in stage 0 on a detached mount,
   where AppArmor denies confined daemons. `owner-vm-handover-run.service` runs last in the
   soft-reboot transaction and moves the prepared root out of `/run`, then stage 0's `/run` mount
   into it (`MS_MOVE`), so the sockets resolve as `/run/...` in the owner OS. Stage 0 itself loads
   no AppArmor profile.
3. **D-Bus.** `dbus.socket`, `dbus.service` and `systemd-logind.service` are stopped before the
   switch, so the owner's PID 1 does not wait out sd-bus's authentication timeout.
4. **journald for Ubuntu 24.04.** Stage 0 sets `FileDescriptorStorePreserve=no` for journald and
   stops the three journal sockets before the switch, which 24.04's systemd 255 requires.
5. **Smaller points.** The `/run` netplan is written 0600 explicitly; wg0's private key goes to
   `wg set ... private-key /dev/stdin`; an imported fstab keeps only the `owner-root` line active.
