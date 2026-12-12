# chutes-guest-common

Modules shared by the services inside Chutes confidential guests: the attestation service
(`src/chutes-guest-services`), the storage node (`src/chutes-storage-node`), the guest agent
(`src/chutes-agent`), the provisioning service (`src/chutes-provision`), the
bring-your-own-VM (BYOVM) guest service (`src/chutes-vm-guest`) and the owner-VM stage 0
(`src/chutes-owner-vm-stage0`). They cover request signatures, attested custody release, the
guests' LUKS2 volume policy, the host-written config volume, the owner WireGuard overlay and
owner-held keys.

In attested custody release, a guest proves its measured identity with a fresh hardware quote to a
custody authority (the key-custody service a volume's owner names, with its signing keys, in a
policy the owner signs) and receives the key sealed to a one-use key it holds only in memory.

## Install

The guest images copy `chutes_guest_common` to `/opt/chutes-guest/src/chutes-guest-common` and
expose it to the virtualenv `/opt/chutes-guest/venv`, whose dependencies `src/poetry.lock` pins
(`ansible/guest/roles/guest-services/tasks/install-guest-services.yml`). For development,
`make venv` at the repository root installs it with every dependency the root
`poetry.lock` pins; this directory's `pyproject.toml` does not list every module the package
imports (`cryptography`, `aiohttp` and PyYAML among them).

## Copies

`custody_contracts.py`, `custody_crypto.py`, `report_data_tags.py`, `owner_phrase.py`,
`__init__.py` and `bip39_english.txt` are also carried by the key service
([chutes-key-vault](https://github.com/chutesai/chutes-key-vault)); the tests in
`tests/unit/key_vault/` require the copies in `tests/fixtures/key-vault-guest-common/` to be
byte-identical to these files.

`report_data_tags.py` and `runtime_statement.py` have the same code (comments and docstrings
aside) as `report_data_tags.py` and `statement.py` of the verifier in `src/chutes-attest`.

## Layout

| Module | What it is |
|---|---|
| `sig.py`, `auth.py`, `constants.py` | Request signatures (v1, v2, v3), nonce freshness and single use, the FastAPI authorization dependency |
| `server.py`, `config.py`, `asgi_limits.py` | The services' FastAPI server base, settings and request-body bound |
| `report_data_tags.py` | Domain tags for the nonce slot of a quote's `report_data` |
| `runtime_statement.py` | The signed runtime statement and its verification |
| `custody_contracts.py`, `custody_crypto.py`, `custody_client.py`, `custody_recipient.py` | Attested custody release: wire models, signed documents and sealed envelopes, the authority transport, the recipient |
| `owner_phrase.py`, `owner_unlock_prompt.py`, `owner_key_store.py`, `volume_keys.py`, `image_keys.py` | Owner-held keys: the recovery phrase, the SSH unlock prompt, owner SSH keys, volume and encrypted-image keys |
| `luks_policy.py`, `ephemeral_volume.py`, `vm_volumes.py` | The fixed LUKS2 policy with in-memory header copies, per-boot scratch volumes, BYOVM disk identifiers |
| `config_volume.py` | The parser of the host-written per-guest config volume |
| `wg_peer_state.py`, `wg_service.py` | The owner WireGuard overlay's peer map and lifecycle |
| `private_tmpfs.py`, `private_mounts.py` | Guest-memory tmpfs roots; private-mount wire models |
| `chutefs_attempt.py`, `chutefs_v5.py` | ChuteFS sealing salts and container magics; client-side `CFS7` sealing |
| `native_runtime.py` | The native workload resource policy |

## Licence

PolyForm Shield 1.0.0 (the repository's `LICENSE`); `bip39_english.txt` is the BIP-39 English
wordlist under the MIT License (see `NOTICE`).
