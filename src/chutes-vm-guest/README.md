# chutes-vm-guest

The measured owner integration of the bring-your-own-VM (BYOVM) images: CPU images on bare-metal
Intel TDX and AMD SEV-SNP, GPU owner VMs on Intel TDX. It verifies the signed launch claims before
networking, registers the VM with attested evidence, opens and mounts its encrypted disks, serves the
attestation (8443) and provisioning (8444) listeners, starts the owner's application and sends the
heartbeat. [docs/cpu-byovm.md](../../docs/cpu-byovm.md) describes the image.

The `chutes-vm-guest` role copies `chutes_vm_guest/` to `/opt/chutes-vm-guest` and runs it from the
virtualenv `/opt/chutes-guest/venv`:

| Unit | Command |
|---|---|
| `chutes-vm-boot-gate.service` | `python -m chutes_vm_guest.service boot-gate`: the launch claims, before networking |
| `chutes-vm-guest.service` | `python -m chutes_vm_guest.service serve`: registration, mounts, listeners, heartbeat |
| `chutes-vm-app.service`, `chutes-vm-ssh.service` | Started by the service: the application as `chutes-vm-app` (UID 1000) and, when the image enables SSH, the sshd that admits only that account |

## Test

From the repository root, after `make venv` (`make test` runs them with the rest of the suite):

```bash
PYTHONPATH=src/chutes-vm-guest:src/chutes-owner-vm-stage0:src/chutes-attest:src/chutes-key-vault:tests/unit:. \
  poetry run pytest -q tests/unit/test_vm_*.py
```

PolyForm Shield 1.0.0 (the repository's `LICENSE`).
