# chutes-guest-services

The attestation service that runs inside Chutes confidential guests (Intel TDX and AMD SEV-SNP),
`chutes_guest_services.services.attestation`, and its evidence providers. It produces the guest's
hardware evidence: TDX quotes and SEV-SNP reports through the kernel's configfs-tsm interface (a
TDX guest without it falls back to Intel's vsock QGS helper), the TDX CCEL event log, the Google
Cloud vTPM quote and event log on Google Cloud SEV-SNP images, and on GPU guests the NVIDIA GPU
evidence of `nvevidence/` and the GPU device list.

The modules it shares with the other guest packages are in `src/chutes-guest-common`. The ChuteFS
storage node, which runs in the storage guest and uses this package's quote providers, is
`src/chutes-storage-node`.

## Guarantees

- Every quote and report carries `report_data = slot || sha256(DER SubjectPublicKeyInfo of the
  serving certificate)`, which binds the evidence to that TLS identity. The vTPM quote's
  qualifying data is `sha256(slot || that hash)`.
- The network-reachable quote routes (`/tdx/quote`, `/snp/report`, `/vtpm/quote`) put
  `sha256(public-quote tag || nonce)` in the slot, never caller-chosen bytes. Nonces are 32 bytes,
  given as 64 lowercase hex characters.
- The guest-local routes answer only on a GPU image's Unix socket; on CPU images and on any
  network listener they answer 404. They are `/attest` and `/nvtrust/evidence`, which bind the
  caller's raw nonce (in the quote's slot and in the GPU reports), and `/devices`, the GPU list.

The service produces evidence; it does not verify it. A verifier, such as the Chutes validator or
`src/chutes-attest`, checks the evidence against the measurements it expects.

## Install

The guest images copy the package directories `chutes_guest_services` and `chutes_guest_common`
under `/opt/chutes-guest/src`, expose them to the virtualenv `/opt/chutes-guest/venv`, whose
dependencies `src/poetry.lock` pins
(`ansible/guest/roles/guest-services/tasks/install-guest-services.yml`), and run:

| Unit | Command |
|---|---|
| `attestation-service.service` | `python -m chutes_guest_services.services.attestation`, on `/run/attestation-service/attestation.sock` |

On managed CPU guests, nginx serves `/health` and the image's public quote routes from the socket
over TLS 1.3 on port 8443.

For development, `make venv` at the repository root installs this package with every dependency the
root `poetry.lock` pins. The package's own `pyproject.toml` does not list every module it imports
(the GPU owner-evidence route imports `chutes_agent`), so it is not installed on its own.

## Use

Inside a TDX guest, as root:

```bash
curl --unix-socket /run/attestation-service/attestation.sock \
  "http://localhost/tdx/quote?nonce=$(openssl rand -hex 32)"
```

## Test

The tests are in the repository's `tests/` directory; `make test` at the repository root runs
them.

## Layout

| Path | What it is |
|---|---|
| `chutes_guest_services/services/attestation.py` | The attestation service and its routes |
| `chutes_guest_services/providers/` | Evidence providers: configfs-tsm (TDX, SEV-SNP), the vsock QGS fallback, NVIDIA, GPU devices |
| `chutes_guest_services/benchmark.py` | The CPU benchmark CPU-only guests report with their evidence |

## Licence

PolyForm Shield 1.0.0 (the repository's `LICENSE`).
