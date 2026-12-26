# make venv     the development virtual environment (.venv) from pyproject.toml and poetry.lock
# make test     the guest virtualenv's lock check (src/poetry.lock matches src/pyproject.toml), the
#               unit, host and stage-0 tests, and the tooling tests (no skip allowed there)
# make verify   the submodule check (git submodule status: every submodule under external/ checked
#               out at the commit this repository records, without local changes),
#               ansible-playbook --syntax-check of the CPU, GPU and stage-0 playbooks with their
#               inventories, and shellcheck of the build scripts
SHELL := /bin/bash -e -o pipefail
POETRY ?= poetry
PYTHON ?= python3
OUT ?= out
SHELLCHECK ?= shellcheck
ANSIBLE_PLAYBOOK ?= ansible-playbook
PYTEST ?= $(POETRY) run pytest
# The in-guest packages Poetry does not install (the root pyproject names chutes-guest-services,
# chutes-guest-common, chutes-agent and chutes-provision), the ones linked from the submodules, and the
# shared test helpers.
TEST_PYTHONPATH := src/chutes-vm-guest:src/chutes-owner-vm-stage0:src/chutes-storage-node
TEST_PYTHONPATH := $(TEST_PYTHONPATH):src/chutes-attest:src/chutes-key-vault
TEST_PYTHONPATH := $(TEST_PYTHONPATH):tests/unit:.

# The inventories each guest playbook builds (owner-vm-stage0.yml: its four backends).
GUEST_CPU_INVENTORIES := cpu storage tdx-gcp snp snp-gcp storage-snp cpu-vms storage-vms \
	tdx-gcp-vms snp-vms snp-gcp-vms storage-snp-vms snp-turin-vms storage-snp-turin-vms snp-siena-vms \
	storage-snp-siena-vms sandbox-tdx-gcp sandbox-snp-gcp sandbox-tdx-gcp-vms sandbox-snp-gcp-vms \
	sandbox-openshell-tdx-gcp-vms
GUEST_GPU_INVENTORIES := tdx-vms-gpu snp-vms-gpu
GUEST_STAGE0_INVENTORIES := cpu snp snp-gcp tdx-gcp
SHELL_SCRIPTS := $(wildcard guest-tools/scripts/*.sh) host-tools/scripts/export-gce-image.sh \
	tools/sandbox-image/build.sh ansible/guest/roles/sandbox-node/files/runc-exec \
	ansible/guest/roles/sandbox-node/files/runsc-exec ansible/guest/roles/run-vm/files/install-only-kernel.sh

.PHONY: venv test verify submodules ansible-syntax shellcheck clean

venv: .venv/.installed

.venv/.installed: pyproject.toml poetry.lock
	$(POETRY) install --no-interaction
	touch $@

test: venv
	$(POETRY) -C src check --lock
	mkdir -p $(OUT)
	PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$(TEST_PYTHONPATH) $(PYTEST) -q -p no:cacheprovider \
		tests/unit tests/host tests/owner_vm_stage0
	PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$(TEST_PYTHONPATH) $(PYTEST) -q -p no:cacheprovider \
		tests/tooling --junitxml=$(OUT)/tooling.xml
	$(PYTHON) scripts/no_skips.py $(OUT)/tooling.xml

verify: submodules ansible-syntax shellcheck

# git submodule status prefixes a submodule that is not initialised with "-", one checked out at
# another commit with "+" and one with merge conflicts with "U"; git status names one with local
# changes or untracked files.
submodules:
	@status="$$(git submodule status --recursive)"; \
	test -n "$$status" || { echo "no submodules: clone with --recursive" >&2; exit 1; }; \
	bad="$$(printf '%s\n' "$$status" | grep -v '^ ' || true)"; \
	test -z "$$bad" || { printf 'submodules not at their recorded commits (git submodule update --init --recursive):\n%s\n' "$$bad" >&2; exit 1; }; \
	changed="$$(git status --porcelain --ignore-submodules=none -- external)"; \
	test -z "$$changed" || { printf 'submodules with local changes:\n%s\n' "$$changed" >&2; exit 1; }; \
	printf '%s\n' "$$status"

ansible-syntax:
	@cd ansible/guest && for inv in $(GUEST_CPU_INVENTORIES); do \
		$(ANSIBLE_PLAYBOOK) -i inventory.$$inv.yml playbooks/cpu-tee-vm.yml --syntax-check || exit 1; \
	done
	@cd ansible/guest && for inv in $(GUEST_GPU_INVENTORIES); do \
		$(ANSIBLE_PLAYBOOK) -i inventory.$$inv.yml playbooks/gpu-tee-vm.yml --syntax-check || exit 1; \
	done
	@cd ansible/guest && for inv in $(GUEST_STAGE0_INVENTORIES); do \
		$(ANSIBLE_PLAYBOOK) -i inventory.$$inv.yml playbooks/owner-vm-stage0.yml --syntax-check || exit 1; \
	done

shellcheck:
	@for f in $(SHELL_SCRIPTS); do bash -n "$$f" || exit 1; done
	$(SHELLCHECK) -x $(SHELL_SCRIPTS)

clean:
	rm -rf -- ./.venv ./$(OUT)
