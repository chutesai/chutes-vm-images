"""Native owner access works with the measured service's restrictive umask."""

import os
from pathlib import Path

import pytest
from chutes_vm_guest.service import create_owner_store, require_application_sandbox
from chutes_guest_common.owner_key_store import write_owner_store_key


def test_owner_ssh_key_is_readable_but_not_writable_under_service_umask(tmp_path):
    root = tmp_path / "owner"
    mask = os.umask(0o077)
    try:
        create_owner_store(root, "placement")
        write_owner_store_key("ssh-ed25519 test-key", str(root), "placement")
    finally:
        os.umask(mask)
    assert root.stat().st_mode & 0o777 == 0o755
    assert (root / "placement").stat().st_mode & 0o777 == 0o755
    key = root / "placement/authorized_keys"
    assert key.stat().st_mode & 0o777 == 0o644
    assert key.read_text() == "ssh-ed25519 test-key\n"
    with pytest.raises(FileExistsError):
        create_owner_store(root, "placement")
    assert key.read_text() == "ssh-ed25519 test-key\n"


def test_owner_store_refuses_symlink_root(tmp_path):
    target = tmp_path / "private"
    target.mkdir(mode=0o700)
    root = tmp_path / "owner"
    root.symlink_to(target, target_is_directory=True)
    with pytest.raises(OSError):
        create_owner_store(root, "placement")
    assert target.stat().st_mode & 0o777 == 0o700
    assert not (target / "placement").exists()


@pytest.mark.parametrize("placement", ["..", ".", "../elsewhere", "/absolute"])
def test_owner_store_rejects_escaped_placement(tmp_path, placement):
    with pytest.raises(ValueError):
        create_owner_store(tmp_path / "owner", placement)


def test_ready_guard_accepts_the_measured_named_application_unit():
    template = (
        Path(__file__).resolve().parents[2]
        / "ansible/guest/roles/chutes-vm-guest/templates/chutes-vm-app.service.j2"
    ).read_text()
    properties = "\n".join(
        line
        for line in template.splitlines()
        if line.startswith(("User=", "NoNewPrivileges=", "CapabilityBoundingSet="))
    )
    require_application_sandbox(properties.encode())


@pytest.mark.parametrize(
    "change",
    [
        {"User": "root"},
        {"User": "1000"},
        {"NoNewPrivileges": "no"},
        {"CapabilityBoundingSet": "cap_sys_admin"},
    ],
)
def test_ready_guard_rejects_wrong_account_or_privileges(change):
    properties = {
        "User": "chutes-vm-app",
        "NoNewPrivileges": "yes",
        "CapabilityBoundingSet": "",
        **change,
    }
    with pytest.raises(RuntimeError, match="credential/resource separation"):
        require_application_sandbox(
            "\n".join(f"{key}={value}" for key, value in properties.items()).encode()
        )
