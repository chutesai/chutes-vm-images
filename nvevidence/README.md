# chutes-nvevidence

Collects NVIDIA confidential-computing evidence inside a Chutes GPU guest. `chutes-nvevidence`
asks NVIDIA's attestation SDK (`nv-attestation-sdk`) for the attestation reports of the GPUs passed
through to the guest, and on a Protected-PCIe fabric of its NVSwitches too, under a nonce the caller
supplies. `chutes-nvswitch-state` prints the raw TNVL (trusted NVLink) mode that NVIDIA's NSCQ
library reports for every passed-through NVSwitch.
The guest's NVIDIA evidence provider
(`src/chutes-guest-services/chutes_guest_services/providers/nvtrust.py`) runs both.

## Guarantees

- The nonce is exactly 32 bytes (64 hex characters); every report of one run carries it.
- The default mode (`--multi-gpu-mode none`) collects GPU evidence only, with the SDK's default
  `ppcie_mode`, so NVIDIA's local verifier refuses a Protected-PCIe fabric instead of collecting
  GPU-only evidence from it.
- `--multi-gpu-mode protected-pcie --nvswitch-count N` collects the GPUs and exactly `N` NVSwitches
  in one run under one nonce and prints one document:
  `{"schema": "chutes.nvidia-fabric-evidence", "version": 1, "gpus": [...], "nvswitches": [...]}`.
- Any collection failure, including the SDK exiting the process, exits with status 1.
- `chutes-nvswitch-state` prints its one line only when every NSCQ call returned success and it
  read an integer status for exactly the expected number of distinct switches; otherwise it exits
  1 with nothing on stdout. It reports the raw values and does not judge them.
- Both tools hold the guest-local lock `/run/lock/chutes-nvevidence-nscq.lock` while they use NSCQ,
  so a fabric collection and a switch-state read never run concurrently.

The tools collect evidence; they do not verify it.

## Install

The GPU guest image copies `chutes_nvevidence/` to `/opt/chutes-nvevidence`, installs the
dependencies `poetry.lock` pins, with hash checking, into a virtualenv of its own on a
digest-pinned CPython 3.12, and installs the launchers `/usr/local/bin/chutes-nvevidence` and
`/usr/local/bin/chutes-nvswitch-state`
(`ansible/guest/roles/guest-services/tasks/install-nvevidence-cli.yml`).

For development, `poetry install` installs the package and the `chutes-nvevidence` command; the
state reader runs as `poetry run python -m chutes_nvevidence.nvswitch_state`.

## Use

In the GPU guest:

```bash
chutes-nvevidence --name gpu-node --nonce "$(openssl rand -hex 32)"
chutes-nvevidence --name gpu-node --nonce "$NONCE" --multi-gpu-mode protected-pcie --nvswitch-count 4
chutes-nvswitch-state --expected-count 4
```

The document is one JSON line, the last line on stdout.

## Test

```bash
poetry run pytest tests/unit
```

The unit tests replace NVIDIA's SDK with a recording stub; they need no GPU, NVSwitch or network.

## Layout

| Path | What it is |
|---|---|
| `chutes_nvevidence/cli.py` | The `chutes-nvevidence` command |
| `chutes_nvevidence/attestation.py` | The SDK calls of both collection modes |
| `chutes_nvevidence/nvswitch_state.py` | The NSCQ state reader and the NSCQ lock |
| `tests/unit/` | Unit tests against the SDK stub |

## Licence

MIT (`LICENSE`).
