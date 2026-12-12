# Building and testing

The development environment, the tests and the checks. Image builds are in
[docs/building-images.md](docs/building-images.md).

## Requirements

- Linux x86_64 with Python 3.12, git and Poetry 2.4.
- A checkout with its submodules: `git clone --recursive https://github.com/chutesai/chutes-vm-images.git`,
  or `git submodule update --init` in an existing clone ([README](README.md#external-repositories)).
- For the build checks: ansible-core with the `community.general` and `ansible.posix` collections, and
  shellcheck.
- For image builds: the build host described in
  [docs/building-images.md](docs/building-images.md#build-host): KVM, libvirt and QEMU, libguestfs,
  and for GPU and firmware work the container tooling named there. Image builds do not run in CI.

## Test

```bash
make venv     # poetry install into .venv
make test     # tests/unit, tests/host, tests/owner_vm_stage0, then tests/tooling (no skip allowed)
```

These host tools are required: a test that needs one fails without it.

| Tool | Tests |
|---|---|
| a C compiler (`CC`, else `gcc` or `cc`) | the SEV-SNP platform-guard core and the checked-firmware recipe |
| `cosign` (or `COSIGN_TEST_BINARY`) | the builder-key, build-record, kernel-build, platform-table and checked-firmware recipe tests |
| `systemd-analyze` | the unit files the images install |
| systemd's environment generator (`/usr/lib/systemd/user-environment-generators/30-systemd-environment-d-generator`) | the runtime environment files |
| netplan's backend writer (`/usr/libexec/netplan/configure`, or `generate` on netplan before 1.0) | the config-volume and owner network configuration |
| `openssl`, `pigz` | the vTPM quote retry, the Google Compute Engine export |

CI installs cosign v2.6.3 with `scripts/install-cosign.sh`, which checks the release binary's
sha256.

Most other tool-dependent tests skip with the reason when a tool or privilege is missing, and fail
instead when the run sets their variable:

| Variable | What the tests then require |
|---|---|
| `CHUTES_REQUIRE_TOOLING=1` | `ansible-playbook` (or `ANSIBLE_PLAYBOOK`), `systemctl`, `systemd-analyze`, `apt-get`, `dpkg-deb` |
| `CHUTES_REQUIRE_BUILD_TESTS=1` | root, a loop device (`/dev/loop-control`, `losetup`), `mke2fs`, `debugfs`, `e2fsck`, `dumpe2fs`, `mksquashfs`, `unsquashfs`, `qemu-img`, `tar`, `gzip`, `pigz`, `zstd`, `cmp`, `nproc`, `blkdiscard`, `perl`, `ansible-playbook`, `docker` with a reachable daemon, and in `CHUTES_TEST_SECOND_FS_DIR` a directory on another filesystem (a tmpfs) that allows device nodes |
| `CHUTES_REQUIRE_NETNS_TESTS=1` | `unshare`, `nsenter`, `nft`, `ip` and `sysctl`, with unprivileged user, network, mount and PID namespaces |
| `CHUTES_REQUIRE_PROVISION_TESTS=1` | the provisioning service's Python dependencies, for the WireGuard peer tests |
| `CHUTES_TEST_CRYPTSETUP_BIN`, `CHUTES_TEST_CRYPTSETUP_PRIVILEGED=1` | cryptsetup 2.8 or newer at that path, and for the privileged tests root, `losetup` and `dmsetup` |
| `CHUTES_SDK_ROOT` | a checkout of the vms SDK (chutesai/chutes-vm-sdk), for the stage-0 wire test against its client |

`CHUTES_TEST_TDX_MEASURE_BINARY` names a prebuilt `tdx-measure` for the concurrent ACPI-dump test,
which otherwise builds one with Docker.

The tests that need root (loop devices, dm-crypt, the build's file copies) skip without it unless
`CHUTES_REQUIRE_BUILD_TESTS=1` or `CHUTES_TEST_CRYPTSETUP_PRIVILEGED=1` asks for them.

These skip without their prerequisite whatever the variables say:

- the sealed-fstab tests without `gawk` or `mawk`;
- `test_provision_token_replay.py` and `test_provision_host_keys.py` without the provisioning
  service's Python dependencies;
- the stage-0 Ansible tests (`test_ovm_play1.py`, `test_ovm_seed.py`, `test_ovm_image_hygiene.py`)
  without `ansible-playbook`;
- the stage-0 tests that need `mkfs.ext4` and `dumpe2fs` from e2fsprogs 1.47 or newer, `unshare`
  with unprivileged user namespaces, `gofmt`, or a system CA bundle;
- the provisioning test that runs `nft` in a user and network namespace, where that is unavailable.

The GPU evidence tool has its own suite, which `make test` does not run:

```bash
cd nvevidence && poetry install && poetry run pytest tests/unit
```

## Verify

```bash
make verify ANSIBLE_PLAYBOOK=/path/to/ansible-playbook SHELLCHECK=/path/to/shellcheck
```

`make verify` checks `git submodule status` (every submodule checked out at the commit this
repository records, with no local change), then runs `ansible-playbook --syntax-check` over the CPU,
GPU and owner-VM stage-0 playbooks with every inventory each builds, and `bash -n` and shellcheck
over the build scripts. The targets also run on their own: `make submodules`, `make ansible-syntax`,
`make shellcheck`. `make clean` removes `.venv` and `out`.

## Python dependencies

Two Poetry locks:

- `src/pyproject.toml` and `src/poetry.lock`: the guest virtualenv `/opt/chutes-guest/venv`. Every
  image class copies these two files and installs the lock's hash-pinned set. They list the
  third-party packages the in-guest packages import, and only those.
- The root `pyproject.toml` and `poetry.lock`: the development environment (`make venv`), the
  in-guest packages with the dependencies their own `pyproject.toml` files declare, plus the test
  and lint tools. No image copies them.

A runtime dependency goes into `src/pyproject.toml` and into the declaring package's
`pyproject.toml`; then run `poetry lock` at the root and `poetry -C src lock`. `make test` checks
that `src/poetry.lock` matches `src/pyproject.toml`, and `tests/unit/test_guest_venv_lock.py` that
both locks pin the same versions and files, that the root lock's main group is the guest lock, and
that the guest lock's direct dependencies are the modules the in-guest packages import.

## Build an image

[docs/building-images.md](docs/building-images.md) gives every image class's command, inputs and
outputs, the owner-VM stage 0 and the BYOVM images included; development builds are in
[docs/development-builds.md](docs/development-builds.md), and the build identity each build records in
[docs/measurements.md](docs/measurements.md#build-identity).

## Reproduce a release

See [README "Reproduce an image"](README.md#reproduce-an-image) and
[docs/reproducible-releases.md](docs/reproducible-releases.md).

## External repositories

The boot chain, the TDX predictor, the verifier, the key service and the sandbox runtime are
submodules under `external/` ([README](README.md#external-repositories)); the commit each submodule
records is the pin, and committed symlinks give the build its paths into them. To move a pin, check
the new commit out in the submodule and commit the submodule path:

```bash
git -C external/chutes-tdx-measure fetch origin
git -C external/chutes-tdx-measure checkout <commit>
git add external/chutes-tdx-measure
```

The firmware, kernel and predictor outputs keep their own sha256 pins (the `firmware/*.sha256` files,
the kernel and build-input locks, the predictor's records), so a new submodule commit that changes
those outputs fails their checks until they are re-declared.
