"""chutes-provision reports the SSH host-key fingerprints the owner pins from /provision/status.

With nothing placed the service reads the guest's own keys (``/etc/ssh``, the owner SSH listener
on :22); once a workload is placed with SSH it reads only that placement's bridge directory
(``<bridge root>/<placed config_id>``, the job sshd on :2202), never the guest's keys.
"""

import base64
import hashlib
import sys
from pathlib import Path

import pytest

_PROVISION_SRC = Path(__file__).resolve().parents[2] / "src" / "chutes-provision"
if str(_PROVISION_SRC) not in sys.path:
    sys.path.insert(0, str(_PROVISION_SRC))

service = pytest.importorskip("chutes_provision.service")
serialization = pytest.importorskip("cryptography.hazmat.primitives.serialization")
ed25519 = pytest.importorskip("cryptography.hazmat.primitives.asymmetric.ed25519")

PLACEMENT = "placement-a"


def _blob_b64() -> str:
    """The base64 blob of a fresh OpenSSH ed25519 public key (the reader loads each key)."""
    line = (
        ed25519.Ed25519PrivateKey.generate()
        .public_key()
        .public_bytes(
            serialization.Encoding.OpenSSH, serialization.PublicFormat.OpenSSH
        )
    )
    return line.decode().split()[1]


def _write_hostkey(directory: Path, name: str, blob_b64: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / name).write_text(f"ssh-ed25519 {blob_b64} root@tee\n")


def _blobs(keys):
    return {key["public_key"].split()[1] for key in keys}


def test_reports_the_guest_keys_idle_and_only_the_placement_keys_once_placed(tmp_path):
    guest = tmp_path / "etc_ssh"
    bridge_root = tmp_path / "jobssh"
    guest_blob, placement_blob = _blob_b64(), _blob_b64()
    _write_hostkey(guest, "ssh_host_ed25519_key.pub", guest_blob)
    _write_hostkey(bridge_root / PLACEMENT, "ssh_host_ed25519_key.pub", placement_blob)

    idle = service._ssh_host_key_fingerprints(
        guest_root=str(guest), bridge_root=str(bridge_root)
    )
    assert _blobs(idle) == {guest_blob}  # /etc/ssh (:22 owner sshd)
    placed = service._ssh_host_key_fingerprints(
        PLACEMENT,
        ssh_enabled=True,
        guest_root=str(guest),
        bridge_root=str(bridge_root),
    )
    assert _blobs(placed) == {placement_blob}  # the placement's job sshd (:2202)
    for key in idle + placed:
        assert key["type"] == "ssh-ed25519"
        assert key["fingerprint"].startswith("SHA256:")


def test_a_placement_never_reports_the_guest_keys(tmp_path):
    """The same key in the guest's directory and the placement's is reported once, from the
    placement; a placement without its own key reports none of the guest's."""
    guest = tmp_path / "etc_ssh"
    bridge_root = tmp_path / "jobssh"
    blob = _blob_b64()
    _write_hostkey(guest, "ssh_host_ed25519_key.pub", blob)
    _write_hostkey(guest, "ssh_host_ecdsa_key.pub", _blob_b64())
    _write_hostkey(bridge_root / PLACEMENT, "ssh_host_ed25519_key.pub", blob)
    (bridge_root / "placement-b").mkdir()

    keys = service._ssh_host_key_fingerprints(
        PLACEMENT,
        ssh_enabled=True,
        guest_root=str(guest),
        bridge_root=str(bridge_root),
    )
    assert [key["public_key"].split()[1] for key in keys] == [blob]
    assert (
        service._ssh_host_key_fingerprints(
            "placement-b",
            ssh_enabled=True,
            guest_root=str(guest),
            bridge_root=str(bridge_root),
        )
        == []
    )


def test_fingerprint_matches_sha256_of_blob(tmp_path):
    etc_ssh = tmp_path / "etc_ssh"
    blob = _blob_b64()
    _write_hostkey(etc_ssh, "ssh_host_ed25519_key.pub", blob)
    keys = service._ssh_host_key_fingerprints(guest_root=str(etc_ssh))
    assert len(keys) == 1
    expected = (
        base64.b64encode(hashlib.sha256(base64.b64decode(blob)).digest())
        .decode()
        .rstrip("=")
    )
    assert keys[0]["fingerprint"] == f"SHA256:{expected}"
    assert keys[0]["public_key"] == f"ssh-ed25519 {blob}"
