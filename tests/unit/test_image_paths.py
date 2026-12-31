"""CI's version gate covers exactly the paths that reach a guest image (scripts/image_paths.py)."""

import importlib.util
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _gate():
    spec = importlib.util.spec_from_file_location("image_paths", ROOT / "scripts/image_paths.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gate = _gate()


@pytest.mark.parametrize(
    "path",
    [
        "ansible/guest/VERSION",
        "ansible/guest/inventory.cpu-vms.yml",
        "ansible/guest/roles/attestation-service/files/service-init/setup-tls-certs.sh",
        "ansible/guest/vars/cpu-release.yml",
        "src/pyproject.toml",
        "src/poetry.lock",
        "src/chutes-agent/chutes_agent/registration.py",
        "src/chutes-guest-common/chutes_guest_common/runtime_statement.py",
        "src/chutes-storage-node/chutes_storage_node/store.py",
        "src/chutes-sandbox",
        "src/chutes-sandbox-common",
        "nvevidence/chutes_nvevidence/cli.py",
        "nvevidence/poetry.lock",
        "guest-tools/build-inputs/cpu-1.22.10.json",
        "guest-tools/site-trust/ca.crt",
        "guest-tools/sbx-site-trust/sbx-ca.crt",
        "guest-tools/snp-platform-tables.26.04.json",
        "guest-tools/scripts/tdx-ccel.py",
        "guest-tools/scripts/poetry-lock-requirements.py",
        "firmware",
        "guest-tools/kernel",
        "guest-tools/tdx-measure",
        "external/chutes-guest-boot",
        "external/chutes-tdx-measure",
        "external/chutes-sandbox-runtime",
        "host-tools/scripts/chutes/guest/qemu.py",
    ],
)
def test_paths_that_reach_an_image_need_a_version_bump(path):
    assert gate.reaches_image(path)


@pytest.mark.parametrize(
    "path",
    [
        "ansible/guest/README.md",
        "src/chutes-agent/README.md",
        "src/chutes-agent/pyproject.toml",
        "src/chutes-guest-common/VERSION",
        "src/chutes-attest/chutes_attest",
        "src/chutes-key-vault/chutes_key_vault",
        "nvevidence/README.md",
        "nvevidence/tests/unit/test_fabric.py",
        "pyproject.toml",
        "poetry.lock",
        "external/chutes-attest",
        "external/chutes-key-vault",
        "host-tools/scripts/chutes/host/setup.py",
        "host-tools/scripts/export-gce-image.sh",
        "guest-tools/scripts/guest-image-provenance.py",
        "guest-tools/README.md",
        "docs/building-images.md",
        "README.md",
        "tests/unit/test_image_paths.py",
        ".github/workflows/ci.yml",
        "scripts/image_paths.py",
    ],
)
def test_paths_that_do_not_reach_an_image_need_none(path):
    assert not gate.reaches_image(path)


def test_every_source_a_role_copies_into_the_image_is_gated():
    """Each repository source the recipe copies into an image by path is a gated path."""
    referenced = set()
    for task_file in (ROOT / "ansible/guest").rglob("*.yml"):
        text = task_file.read_text()
        for match in re.finditer(r"playbook_dir }}/\.\./\.\./\.\./([A-Za-z0-9_./-]+)", text):
            referenced.add(match.group(1).rstrip("/"))
    copied = {
        path
        for path in referenced
        if path.startswith(
            ("src/", "nvevidence/", "guest-tools/site-trust/", "guest-tools/sbx-site-trust/")
        )
    } | {
        "guest-tools/scripts/tdx-ccel.py",
        "guest-tools/scripts/poetry-lock-requirements.py",
        "guest-tools/scripts/reconstruct-rootfs.py",
        "guest-tools/scripts/normalize-shadow-dates.py",
    }
    assert {"src/poetry.lock", "src/chutes-agent/chutes_agent"} <= copied
    for path in sorted(copied):
        assert gate.reaches_image(path) or gate.reaches_image(path + "/x.py"), path


def test_ci_runs_the_gate_script():
    workflow = (ROOT / ".github/workflows/ci.yml").read_text()
    assert 'image="$(python3 scripts/image_paths.py <<< "$changed")"' in workflow
    assert "grep -E '^(ansible/guest/" not in workflow
