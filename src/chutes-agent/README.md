# chutes-agent

The agent inside the managed Chutes confidential guests (Intel TDX and AMD SEV-SNP) that this
repository builds: the CPU and storage guests and the GPU guest. At boot it attests the
guest to the Chutes validator and registers it; it then holds a control channel over which the
validator sends deploy and stop commands, runs each placed workload (a placement: a chute or a
job) as a Podman container, and re-attests on a fixed interval. On a storage guest it only registers and
re-attests.

The BYOVM images carry the package too, with `chutes-agent.service` masked: their guest service
(`src/chutes-vm-guest`) imports its registration, network-policy and GPU modules.

A Model A guest (a Google Cloud Confidential VM) registers with the one-use enrollment voucher in
its instance metadata; a Model B guest (started by the host launcher on an L0 host) registers with
its one-use launch reservation; a GPU guest registers through the GPU registrar
(`gpu_registrar.py`).

## What it checks

- The validator's API and control-socket origins, its ss58 address and its registry are read from
  the measured image (`/etc/chutes-agent/agent.env`, `/etc/chutes-agent/managed-control-url`). The
  agent refuses to start without them; the host's config volume and the instance metadata cannot
  replace them.
- TLS to the validator is pinned to the CA the build bakes (`/etc/chutes-agent/validator-ca.crt`).
  The control channel's authentication signs the socket origin and the SHA-256 of the TLS peer's
  public key, so a TLS-terminating relay cannot reuse it.
- Before anything is pulled, every deploy's launch token must verify (ES256) against the
  validator launch public key the build bakes, and the deploy body must match the signed claims.
  The image is pulled by the signed digest and verified with cosign against the baked key
  (`/etc/chutes-agent/cosign.pub`) before it runs.
- The workload never holds the guest's attested key. The agent issues it a leaf certificate
  signed by that key; inbound requests reach the workload only through the measured ingress gate,
  which serves TLS with a second leaf the workload does not hold.
- A workload runs as user 1000 with every capability dropped (a GPU workload keeps `IPC_LOCK`),
  unless the signed launch of a CPU job asks for root inside a user namespace of its own.
- A decided rejection of a runtime attestation, or no successful one within the interval plus the
  outage grace, retires the placement and ends the agent with exit code 78; the unit then powers
  the guest off.

The agent produces evidence; it does not verify its own guest. A verifier, such as the Chutes
validator or `src/chutes-attest`, checks the evidence against the measurements it expects.

## Install

The guest images copy `chutes_agent/` to `/opt/chutes-agent` and run it from the virtualenv
`/opt/chutes-guest/venv` with `PYTHONPATH=/opt/chutes-agent` (`ansible/guest/roles/chutes-agent`). The
build refuses to run without the validator launch public key and the cosign public key, and a
non-debug build without the validator TLS CA.

| Unit | Command |
|---|---|
| `chutes-agent.service` | `python -m chutes_agent.service` |
| `chutes-ingress-gate@<id>.service` (one per placement, started and stopped by the agent) | `python -m chutes_agent.ingress_gate` |
| GPU guest: `chutes-gpu-mode-gate.service`, `chutes-gpu-device-cdi.service`, `chutes-gpu-attestation-ready.service`, `chutes-gpu-online-registration.service` | `python -m chutes_agent.gpu_boot_gate`, `chutes_agent.gpu_devices`, `chutes_agent.gpu_attestation_gate`, `chutes_agent.gpu_registrar` |

For development, the repository root's `poetry install` (`make venv`) installs the package.

## Test

The tests are in the repository's `tests/` directory. From the repository root:

```bash
make test
PYTHONPATH=src/chutes-vm-guest:src/chutes-owner-vm-stage0:src/chutes-attest:src/chutes-key-vault:tests/unit:. \
  poetry run pytest -q tests/unit/test_workload_masks.py    # one module's tests
```

## Layout

| Module | What it is |
|---|---|
| `service.py` | The entry point: registration, the re-attestation watchdog and the control channel |
| `registration.py`, `identity.py`, `measured_validator.py`, `config.py` | Attestation and registration, server identity, the measured validator identity, settings |
| `channel.py` | The agent-initiated control channel and its channel-bound authentication |
| `runner.py`, `podman_errors.py` | Deploy and stop: launch-token checks, the pinned pull, cosign verification, the container lifecycle, the teardown proof; Podman error text with credentials and terminal controls withheld |
| `workload_credentials.py`, `workload_identity.py`, `workload_masks.py`, `runtime_resources.py` | The workload's leaf certificates, its user and capabilities, device-path masks, cgroup and quota limits |
| `egress.py`, `native_network.py`, `ingress_gate.py`, `ingress_policy.py`, `endpoint_isolation.py` | The placement relay and network policy, the ingress gate, job ports on the owner overlay (the owner's WireGuard tunnel into the guest), isolated endpoints |
| `wg_peers.py` | Fencing and flushing the owner overlay's WireGuard peers at placement and stop |
| `member_volume.py`, `volume_keys.py`, `volume_unlock.py`, `vault_release.py` | Persistent container volumes: the LUKS2 open, owner-held keys and the SSH unlock prompt, key-service releases |
| `registry_proxy.py`, `registry_contract.py`, `image_keys.py`, `encrypted_pull.py` | The local registry signing proxy, encrypted images and their owner keys |
| `custody_recipient.py`, `mounts.py` | Attested release of workload secrets by the custody authority (the key-custody service the workload's owner names in a policy the owner signs), private mounts |
| `runtime_statement.py`, `owner_evidence.py`, `native_logs.py`, `native_telemetry.py`, `lifecycle.py` | The signed runtime statement, owner GPU evidence, log shipping, metrics, the same-boot operation journal |
| `gpu_boot_gate.py`, `gpu_devices.py`, `gpu_attestation_gate.py`, `gpu_registrar.py`, `gpu_registration_v2.py`, `gpu_cc_state.py`, `gpu_claims.py`, `gpu_workload_claims.py` | GPU guests: the boot gate, device and fabric checks with CDI, the local pre-service quote binding, registration, the confidential-computing state, the signed claim models |

## Licence

PolyForm Shield 1.0.0 (the repository's `LICENSE`).
