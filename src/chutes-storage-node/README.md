# chutes-storage-node

The ChuteFS storage node, which runs in the Chutes storage guest (Intel TDX and AMD SEV-SNP). It
opens the guest's persistent, attestation-keyed LUKS data volume, serves model files and encrypted
objects over TLS with the guest's attested certificate, and replicates objects between storage
guests.

## Guarantees

- The validator releases the data volume's passphrase only after it re-verifies a fresh quote or
  report of this guest; the node opens the volume only from a header copy it read once into guest
  memory and validated against a fixed policy (`chutes_guest_common.luks_policy`).
- Objects are sealed on top of the LUKS2 authenticated encryption of the data volume. The node
  seals format-4 objects itself with a per-volume AES-256 key (AES-GCM, container `CFS6`).
  Format-5 objects arrive sealed by the client (`CFS7`, `chutes_guest_common.chutefs_v5`); the
  node stores and serves that ciphertext and never receives its key.
- Clients pin the node's attested certificate, which the validator vouches for; the node
  authorises callers by validator grants and capabilities, not by a TLS client certificate.
- Model files the node fetches, from a peer storage guest or from Hugging Face, are verified
  against the validator's per-file manifest.

## Install

The storage guest's role (`ansible/guest/roles/storage-node`) copies `chutes_storage_node/` to
`/opt/chutes-storage-node` and runs it from the guest virtualenv `/opt/chutes-guest/venv` with
`PYTHONPATH=/opt/chutes-storage-node`. It imports the quote providers of `src/chutes-guest-services`
and the shared modules of `src/chutes-guest-common`, which every guest image installs; the root
`poetry.lock` pins its dependencies. No other image class carries it.

| Unit | Command |
|---|---|
| `chutes-storage-data-setup.service` | `python -m chutes_storage_node.volume_setup` |
| `chutes-storage-node.service` | `python -m chutes_storage_node.service`, on port 8445 |

Settings come from `/etc/chutes-storage/storage.env` (measured), `/etc/chutes-agent/agent.env` and
`/etc/chutes-agent/runtime.env` (`config.py`).

For development, `make test` at the repository root puts this directory on `PYTHONPATH`.

## Test

The tests are in the repository's `tests/` directory; `make test` at the repository root runs
them (for example `tests/unit/test_storage_traversal.py` and
`tests/unit/test_storage_volume_generation.py`).

## Layout

| Module | What it is |
|---|---|
| `service.py` | The entry point: the TLS API, the tracker heartbeat and the background tasks |
| `volume_setup.py` | Opens the attestation-keyed LUKS data volume (`chutes-storage-data-setup.service`) |
| `router.py` | The HTTP API and its caller authorisation |
| `tracker.py` | The client of the validator's storage and LUKS routes |
| `store.py`, `publication.py`, `recovery.py`, `worker.py` | The on-disk content store, crash-safe publication and its recovery |
| `crypto.py`, `custody.py`, `reseal.py` | Format-4 object sealing, customer-custody volume keys and re-sealing |
| `models.py`, `integrity.py`, `hf_download.py` | Model distribution and verification against the validator's manifest |
| `peer_auth.py` | Pinned TLS between storage guests |
| `config.py` | Settings, read from the environment |

## Licence

PolyForm Shield 1.0.0 (the repository's `LICENSE`).
