# chutes-owner-vm-stage0

The stage-0 service of owner VMs whose operating system the owner administers as root: it attests,
takes the owner's claim, unlocks the owner's LUKS2 volume and hands the machine over to the owner's
own OS. It runs in the stage-0 image on bare-metal Intel TDX and AMD SEV-SNP and on Google Cloud
SEV-SNP and TDX. [docs/owner-vm.md](../../docs/owner-vm.md) describes stage 0 and
[docs/owner-vm-protocol.md](../../docs/owner-vm-protocol.md) its protocol.

The `owner-vm-stage0` role copies `chutes_owner_vm_stage0/` to `/opt/chutes-owner-vm-stage0`, with
the `chutes_vm_guest` and `chutes_agent` code it reuses, and runs it from the virtualenv
`/opt/chutes-guest/venv`:

| Unit | Command |
|---|---|
| `owner-vm-boot-gate.service` (bare metal) | `python -m chutes_owner_vm_stage0.service boot-gate`: the launch claims, before networking |
| `owner-vm-stage0.service` | `python -m chutes_owner_vm_stage0.service serve`: the listeners (8443, 8444), the claim, the unlock and the handover |
| `owner-vm-handover-run.service` | `python -m chutes_owner_vm_stage0.handover`: carries `/run` into the owner root at the soft-reboot |

## Test

From the repository root, after `make venv` (`make test` runs them with the rest of the suite):

```bash
PYTHONPATH=src/chutes-vm-guest:src/chutes-owner-vm-stage0:src/chutes-attest:src/chutes-key-vault:tests/unit:. \
  poetry run pytest -q tests/owner_vm_stage0
```

PolyForm Shield 1.0.0 (the repository's `LICENSE`).
