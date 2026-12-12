# Guest image recipes

The Ansible playbooks, inventories and roles that build every Chutes confidential guest image
(Intel TDX and AMD SEV-SNP): the CPU and storage guests, the GPU guest, the owner-VM stage 0 and
the bring-your-own-VM images. Each build boots a transient build VM, installs the image's
software, seals the root as a read-only dm-verity volume and predicts the image's launch
measurements offline.

The build guide, [docs/building-images.md](../../docs/building-images.md), gives the build commands,
build-host requirements, trust inputs, inventories, outputs and measurement workflows; how a release
is reproduced is in [docs/reproducible-releases.md](../../docs/reproducible-releases.md). The
[repository README](../../README.md#layout) lays out this directory with the rest of the repository.

## Test

From the repository root, `make verify` runs `ansible-playbook --syntax-check` of the CPU, GPU
and stage-0 playbooks with their inventories (and the submodule check and shellcheck);
`make test` runs the unit, host and stage-0 tests, many of which read these playbooks and roles.

## Roles

The roles, grouped by what they do:

- Build VM and sealing: `run-vm`, `build-checkpoint` (development builds only), `cleanup-build-vm`,
  `cleanup-orchestration`, `finalize-vm-image`, `deterministic-seal`, `dm-verity`,
  `rtmr3-measure` (TDX only).
- Base system and hardening: `common`, `security`, `lock-accounts`, `disable-console`,
  `remove-ssh`.
- Runtime: `guest-services` (the attestation service and its locked Python runtime),
  `attestation-service`, `chutes-agent`, `chutes-provision` (owner access), `chutes-ingress-policy`,
  `chutes-config-volume`, `private-mounts`, `storage-node`, `vtpm-quoter` (Google Cloud vTPM
  quotes), `cosign` (the pinned cosign release the chute image signature checks run).
- GPU: `gpu`, `gpu-artifact`.
- Owner VMs: `owner-vm-stage0`, `owner-vm-seed`, `chutes-vm-guest`.

`cpu-tee-vm.yml` also builds the sandbox class (`sandbox_node`, false by default;
`tools/sandbox-image/build.sh` runs the build) with the `sandbox-node` role and the
`inventory.sandbox-*.yml` inventories, and its own release label (`sandbox_release` in
`vars/cpu-release.yml`). The packages come from `external/chutes-sandbox-runtime`, whose
`docs/sandbox-class.md` describes the class.

## Licence

See [LICENSE](../../LICENSE) and [NOTICE](../../NOTICE) at the repository root.
