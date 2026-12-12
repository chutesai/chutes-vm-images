"""No GPU image carries the guest-internal attestation address.

A dummy ``attest0`` interface carrying ``10.43.50.50/32`` with an nginx ``location /server/`` would
proxy the whole attestation socket API, and the base table's 8443 accept matches the port only, so
such a "guest-only" address would answer from the untrusted NIC.
"""

import json
from pathlib import Path

import pytest
import yaml

_REPO = Path(__file__).resolve().parents[2]
_ROLE = _REPO / "ansible/guest/roles/attestation-service"
_STANDALONE_TASK = _ROLE / "tasks/deploy-standalone-attestation-proxy.yml"
_MANIFESTS = sorted(
    (_REPO / "ansible/guest/roles/rtmr3-measure/files").glob("tdx-measure-gpu*.json")
)
_NEEDLES = ("10.43.50.50", "attest0", "location /server/")


def _standalone_files():
    files = [_STANDALONE_TASK]
    for directory in ("files/standalone-proxy", "files/sev-snp"):
        files.extend(
            sorted(path for path in (_ROLE / directory).iterdir() if path.is_file())
        )
    return files


@pytest.mark.parametrize("path", _standalone_files(), ids=lambda path: path.name)
def test_the_standalone_path_names_no_guest_internal_address(path):
    text = path.read_text(encoding="utf-8")
    for needle in _NEEDLES:
        assert needle not in text, f"{path.relative_to(_REPO)} carries {needle!r}"


@pytest.mark.parametrize("manifest", _MANIFESTS, ids=lambda path: path.name)
def test_no_gpu_measured_list_names_the_dummy_interface(manifest):
    text = manifest.read_text(encoding="utf-8")
    assert "attest0" not in text
    assert "/etc/systemd/network/10-chutes-attest0" not in text


def test_the_standalone_task_installs_only_the_owner_listener_and_the_ordering_dropin():
    tasks = yaml.safe_load(_STANDALONE_TASK.read_text(encoding="utf-8"))
    copies = {task["name"]: task for task in tasks if "ansible.builtin.copy" in task}
    assert sorted(task["ansible.builtin.copy"]["dest"] for task in copies.values()) == [
        "/etc/nginx/conf.d/chutes-owner-evidence.conf",
        "/etc/systemd/system/nginx.service.d/10-chutes-attestation-proxy.conf",
    ]
    owner = copies[
        "Install bounded independent owner evidence endpoint on the same boot TLS key"
    ]
    assert owner["when"] == "attestation_owner_access | default(false)"
    validate = next(task for task in tasks if task["name"].startswith("Validate"))
    assert (
        "/etc/nginx/conf.d/chutes-owner-evidence.conf"
        in validate["ansible.builtin.shell"]
    )
    assert validate["when"] == "attestation_owner_access | default(false)"


def test_the_platform_list_keeps_measuring_nginx():
    manifest = json.loads(
        (
            _REPO
            / "ansible/guest/roles/rtmr3-measure/files/tdx-measure-gpu-platform.json"
        ).read_text()
    )
    assert "/etc/nginx/conf.d" in manifest["shared"]
    assert "/etc/systemd/system/nginx.service.d" in manifest["shared"]
    assert not any(
        path.startswith("/etc/systemd/network/") for path in manifest["shared"]
    )


def test_the_runner_names_no_guest_internal_device_route():
    runner = (_REPO / "src/chutes-agent/chutes_agent/runner.py").read_text()
    assert "/server/devices" not in runner
    assert "/server/attest" not in runner
