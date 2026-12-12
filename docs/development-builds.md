# Development builds

Development builds carry a development identity, diagnostics or a checkpoint; their provenance and
records stay development. The [build guide](building-images.md) describes release builds.

## Development identities and overlays

The committed inventories are the publishable posture: they bake the validator identity they commit
and every diagnostic is off (`gpu_debug_console: false`, `gpu_guest_serial_journal: false`). A
development build never edits an inventory. It passes its own identity, diagnostics and trust inputs
from outside the checkout and records `dev_identity: true`; the repository holds no development
overlay and no development key:

```bash
# GPU guest with a development identity and diagnostics; $INPUTS holds the build's out-of-tree files
# (the class kernel lock's reproduced bzImage and both CPython archives)
PYTHONDONTWRITEBYTECODE=1 python3 guest-tools/scripts/gpu-artifact-workflow.py build \
  --validator-ca "$TRUST/validator-ca.crt" \
  --launch-public-key "$TRUST/validator-launch.pub" --launch-key-epoch 1 \
  --cosign-public-key "$TRUST/chute-image-cosign.pub" \
  --build-inputs "$SOURCE/gpu-1.14.0.resolved-build-inputs.json" \
  --source-manifest "$SOURCE/gpu-1.14.0.source-manifest.json" \
  --kernel-bzimage "$INPUTS/kernel/vmlinuz-7.0.0-30-generic" \
  --python-archive "$INPUTS/cpython-3.13.tar.gz" \
  --nvevidence-python-archive "$INPUTS/cpython-3.12.4.tar.gz" \
  --extra-vars-file /path/to/gpu-dev-overlay.yml

# CPU-family guest with a development identity
PYTHONDONTWRITEBYTECODE=1 NO_CACHE=true ansible-playbook -i inventory.cpu.yml playbooks/cpu-tee-vm.yml \
  -e @/path/to/cpu-dev-overlay.yml -e chutes_validator_ca_src="$TRUST/validator-ca.crt" \
  -e chutes_cosign_pubkey_src="$TRUST/chute-image-cosign.pub" ...
```

- `--extra-vars-file` (repeatable) is passed as `-e @<file>` after the workflow's own `-e` values.
  Its digest is bound into the build binding, so an overlay build has its own measurement, never
  reuses a checkpoint prepared under another overlay, and gets no release provenance.
- The workflow refuses, before Ansible runs, an overlay that sets one of its own arguments, derived
  digests or bound paths (`PIPELINE_ARGUMENT_KEYS`, `DERIVED_DIGEST_KEYS`, `BOUND_PATH_KEYS`,
  `OWNER_COMPOSITION_KEYS` in `gpu-artifact-workflow.py`).
- No extra-var may hold a Jinja template (`{{`, `{%`, `{#`, `#jinja2:`). The first play of every
  guest playbook refuses one, as does the workflow, so a value cannot resolve differently in a later
  play.
- Agents take the validator origins from the measured identity only
  (`CHUTES_MEASURED_VALIDATOR_API_URL` / `_SOCKET_URL`); the guest ignores `CHUTES_API_URL` and
  `CHUTES_SOCKET_URL` on the config volume.

A CPU build signs its provenance in-run only with `-e cpu_pipeline_phase=sign-in-run
-e provenance_cosign_key_src=<key>`; the first play refuses any phase other than that and
`prepare`. `COSIGN_PASSWORD` must be in the environment when the key is password-protected (read it
with `IFS= read -r COSIGN_PASSWORD < file; export COSIGN_PASSWORD`, never on a command line).
`cpu-artifact-workflow.py finalize --allow-development` signs the prepared provenance of a matched
development reproduction (`build_identity.dev_identity: true`); that provenance stays development.

## Checkpoint builds

`-e build_checkpoint=dev` (GPU: `gpu-artifact-workflow.py build --dev-build-checkpoint
--dev-record-key <key>`) saves the build guest's disk after the common-setup and pinned-runtime
plays to a root-only store (`build_checkpoint_store`, default `/cache/checkpoints`). The key covers
every input those plays read (`build-checkpoint.py`). A later build with the same key resumes from
it and writes a signed `<V>.dev-build-record.json` instead of provenance. The checkpoint is admitted
only for a development identity with `NO_CACHE=true`, in-run signing (GCP:
`gcp_dev_sign_in_run=true`; bare metal: `cpu_pipeline_phase=sign-in-run`) and a set `apt_mirror`.
It is refused for owner and SEV-SNP GPU builds and for runs that select tags, start at a task or
limit hosts.

## GPU diagnostics

`gpu_debug_console: true` appends one trailing `console=ttyS0,115200n8` token to the measured
platform sidecar and declares it in the measured artifact source (`diagnostics.debug_console`); the
in-guest mode gate accepts the token only when declared. `gpu_guest_serial_journal: true` forwards
the guest journal to the host serial log. Release provenance (v4/v5) refuses an image with either,
and only the static qualification describes one. Neither reuses `debug_build`, which the GPU
contract refuses.
