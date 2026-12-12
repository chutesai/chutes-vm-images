"""A helper file alone cannot enable the VM's measured private-mount capability."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from chutes_vm_guest.private_mounts import VmPrivateMounts


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [None, False, 0, 1, "true"])
async def test_vm_private_mount_rejects_missing_or_nonboolean_optin_before_authority(
    value,
):
    measured = {} if value is None else {"private_mounts_enabled": value}
    service = SimpleNamespace(measured=measured, api=AsyncMock())
    mounts = VmPrivateMounts(service)
    mounts.sessions = {"cached": object()}
    with pytest.raises(RuntimeError, match="disabled by measured policy"):
        await mounts.prepare({"name": "cached"})
    service.api.assert_not_awaited()


@pytest.mark.asyncio
async def test_vm_private_mount_enabled_policy_uses_existing_generation_bound_issuer():
    service = SimpleNamespace(
        measured={"private_mounts_enabled": True},
        claims={"vm_workload_id": "fixture", "vm_launch_generation": 7},
        verified={"mounts": []},
        api=AsyncMock(
            return_value={
                "vm_id": "fixture",
                "launch_generation": 7,
                "mount_sessions": [],
            }
        ),
    )
    mounts = VmPrivateMounts(service)
    assert await mounts._sessions() == {}
    service.api.assert_awaited_once_with("/storage/vm/fixture/mount-sessions", {})
    service.api.reset_mock()
    service.api.return_value["launch_generation"] = 8
    mounts.sessions = None
    with pytest.raises(RuntimeError, match="another generation"):
        await mounts._sessions()


# The BYOVM guest requests the mount-only capability naming its own attested
# key after the key releases, checks the admitted writer and writes the exact header value
# (0600) before the refresh, which stays immediately before the helper start.

POLICY = "a" * 64
VOLUME = "11111111-1111-4111-8111-111111111111"
FILESYSTEM = "22222222-2222-4222-8222-222222222222"
SESSION = "33333333-3333-4333-8333-333333333333"
METADATA_SPKI = "b" * 64


def _session():
    return {
        "mount_session_id": SESSION,
        "filesystem_id": FILESYSTEM,
        "volume_id": VOLUME,
        "custody_policy_id": POLICY,
        "name": "data",
        "path": "/mnt/data",
        "mode": "rw",
        "content_key_epoch": 1,
        "writer_generation": 3,
        "metadata_endpoint": "https://10.0.0.9:8443",
        "metadata_cert_pubkey_hash": METADATA_SPKI,
        "metadata_cert_pem": "-----BEGIN CERTIFICATE-----\nx\n-----END CERTIFICATE-----\n",
        "session_token": "s" * 32,
        "access_expires_at": "2026-09-29T00:00:00Z",
        "refresh_token": "r" * 32,
        "refresh_expires_at": "2026-09-29T00:00:00Z",
        "key_release": {
            "custody": {"policy_id": POLICY, "policy_generation": 1, "authority": {}},
            "read_key_epochs": [1],
        },
    }


def _vm_world(monkeypatch, tmp_path, *, writer_identity=METADATA_SPKI):
    import time
    import uuid

    from chutes_vm_guest import private_mounts
    from cryptography.hazmat.primitives.asymmetric import ec, ed25519
    from chutes_guest_common.custody_crypto import key_id, sign_document

    calls, stdin = [], []
    authority = ed25519.Ed25519PrivateKey.generate()
    guest_key = ec.generate_private_key(ec.SECP256R1())
    world = SimpleNamespace(
        calls=calls,
        stdin=stdin,
        writer_identity=writer_identity,
        refuse=False,
        guest_spki=key_id(guest_key),
    )

    def capability(spki, mounts):
        now = int(time.time())
        entries = [
            {
                **entry,
                "writer_generation": 3,
                "writer_kind": "metadata_td",
                "writer_identity_sha256": world.writer_identity,
            }
            for entry in mounts
        ]
        return sign_document(
            {
                "schema": "chutes.custody-requester-capability",
                "version": 1,
                "capability_id": str(uuid.uuid4()),
                "policy_id": POLICY,
                "policy_generation": 1,
                "custody_epoch": 1,
                "recipient_kind": "byovm_guest",
                "requester_spki_sha256": spki,
                "operations": ["mount"],
                "read_subjects": [],
                "mounts": entries,
                "claims_sha256": "c" * 64,
                "commitment_sha256": "d" * 64,
                "issued_at": now,
                "expires_at": now + 3600,
            },
            authority,
        )

    class Recipient:
        key = guest_key

        async def release(self, claims, *, subject_kind, subject_id, key_epoch):
            calls.append(("release", subject_id, key_epoch))
            return b"k" * 32

        async def request_capability(
            self, claims, *, requester_spki_sha256, operations, mounts=()
        ):
            calls.append(("capability", requester_spki_sha256, tuple(operations)))
            if world.refuse:
                raise RuntimeError("custody_attestation_rejected")
            return {"mount": capability(requester_spki_sha256, list(mounts))}

    async def recipient(_self, _session):
        return Recipient()

    monkeypatch.setattr(private_mounts.VmPrivateMounts, "_recipient", recipient)
    monkeypatch.setattr(
        private_mounts.VmPrivateMounts, "_identity", lambda _self, _session: {}
    )
    helper = tmp_path / "chutes-mount"
    helper.write_text("")
    monkeypatch.setattr(private_mounts, "HELPER", str(helper))

    class Process:
        returncode = None

        def __init__(self, ready):
            self.stdin = SimpleNamespace(
                write=stdin.append, drain=self._drain, close=lambda: None
            )

        @staticmethod
        async def _drain():
            return None

    async def create_subprocess_exec(*args, **_kwargs):
        calls.append(("exec",))
        from pathlib import Path

        ready = Path(args[args.index("--ready-file") + 1])
        ready.write_text("{}")
        return Process(ready)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", create_subprocess_exec)
    monkeypatch.setattr(private_mounts.os.path, "ismount", lambda _path: True)
    cert, key, ca = tmp_path / "cert.pem", tmp_path / "key.pem", tmp_path / "ca.pem"
    for path in (cert, key, ca):
        path.write_text("pem")

    async def api(path, body):
        if path.endswith("/mount-sessions"):
            return {
                "vm_id": "vm-1",
                "launch_generation": 7,
                "mount_sessions": [_session()],
            }
        calls.append(("refresh", path))
        return _session()

    service = SimpleNamespace(
        measured={
            "private_mounts_enabled": True,
            "ssh_enabled": False,
            "managed_control_url": "https://control.example",
            "api_ca_path": str(ca),
        },
        claims={
            "vm_workload_id": "vm-1",
            "vm_launch_generation": 7,
            "allowed_custody_policy_ids": [POLICY],
        },
        verified={
            "mounts": [
                {
                    "kind": "chutefs",
                    "name": "data",
                    "volume_id": VOLUME,
                    "mount_point": "/mnt/data",
                    "mode": "rw",
                    "custody_policy_id": POLICY,
                    "required": True,
                }
            ]
        },
        config=SimpleNamespace(cert_path=str(cert), key_path=str(key)),
        api=api,
    )
    mounts = private_mounts.VmPrivateMounts(service)
    mounts.directory = tmp_path / "private-mounts"
    world.mounts = mounts
    return world


@pytest.mark.asyncio
async def test_byovm_capability_and_admitted_writer_check_precede_the_refresh_and_helper(
    monkeypatch, tmp_path
):
    import json
    import os
    import stat

    from chutes_guest_common.custody_crypto import (
        decode_mount_authorization,
        unsigned_document,
    )

    world = _vm_world(monkeypatch, tmp_path)
    assert await world.mounts.prepare({"name": "data", "mount_point": "/mnt/data"})
    kinds = [call[0] for call in world.calls]
    assert kinds == ["release", "capability", "refresh", "exec"]
    # The capability names the guest's own attested key (the certificate chutes-mount presents).
    assert world.calls[1] == ("capability", world.guest_spki, ("mount",))
    path = world.mounts.directory / "data.authorization"
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    value = path.read_text()
    assert "\n" not in value
    kind, signed = decode_mount_authorization(value)
    document = unsigned_document(signed)
    assert kind == "capability" and document["operations"] == ["mount"]
    assert document["mounts"][0]["writer_identity_sha256"] == METADATA_SPKI
    [secret] = world.stdin
    assert json.loads(secret)["mount_authorization_file"] == str(path)


@pytest.mark.asyncio
async def test_byovm_writer_mismatch_starts_no_helper(monkeypatch, tmp_path):
    world = _vm_world(monkeypatch, tmp_path, writer_identity="f" * 64)
    with pytest.raises(RuntimeError, match="admitted writer"):
        await world.mounts.prepare({"name": "data", "mount_point": "/mnt/data"})
    assert [call[0] for call in world.calls] == ["release", "capability"]
    assert not (world.mounts.directory / "data.authorization").exists()
    assert world.stdin == []


@pytest.mark.asyncio
async def test_byovm_renewal_rewrites_the_authorization_at_half_ttl(
    monkeypatch, tmp_path
):
    world = _vm_world(monkeypatch, tmp_path)
    assert await world.mounts.prepare({"name": "data", "mount_point": "/mnt/data"})
    path = world.mounts.directory / "data.authorization"
    first = path.read_text()
    issued_at, expires_at = world.mounts.capabilities["data"]
    await world.mounts.renew(now=issued_at + 10)
    assert path.read_text() == first  # before TTL/2 nothing is requested
    await world.mounts.renew(now=issued_at + (expires_at - issued_at) / 2)
    renewed = path.read_text()
    assert renewed != first
    world.refuse = True
    await world.mounts.renew(now=expires_at)
    assert path.read_text() == renewed  # a refused renewal keeps the held document
    assert [call[0] for call in world.calls].count("capability") == 3


def test_byovm_admitted_writer_check_selects_the_entry_of_the_session_mode():
    """A BYOVM guest may declare one volume twice (read-only and read-write);
    the admitted-writer check reads the entry of the session's own (volume, mode)."""
    import time
    import uuid

    from chutes_vm_guest.private_mounts import admitted_writer
    from cryptography.hazmat.primitives.asymmetric import ed25519
    from chutes_guest_common.custody_crypto import sign_document
    from chutes_guest_common.private_mounts import MountSessionV1

    authority = ed25519.Ed25519PrivateKey.generate()

    def document(*modes):
        now = int(time.time())
        return sign_document(
            {
                "schema": "chutes.custody-requester-capability",
                "version": 1,
                "capability_id": str(uuid.uuid4()),
                "policy_id": POLICY,
                "policy_generation": 1,
                "custody_epoch": 1,
                "recipient_kind": "byovm_guest",
                "requester_spki_sha256": "e" * 64,
                "operations": ["mount"],
                "read_subjects": [],
                "mounts": [
                    {
                        "volume_id": VOLUME,
                        "filesystem_id": FILESYSTEM,
                        "mode": mode,
                        "writer_generation": 3,
                        "writer_kind": "metadata_td",
                        "writer_identity_sha256": METADATA_SPKI,
                    }
                    for mode in modes
                ],
                "claims_sha256": "c" * 64,
                "commitment_sha256": "d" * 64,
                "issued_at": now,
                "expires_at": now + 3600,
            },
            authority,
        )

    read_only = MountSessionV1.model_validate({**_session(), "mode": "ro"})
    read_write = MountSessionV1.model_validate(_session())
    both = document("ro", "rw")
    admitted_writer(read_only, both)
    admitted_writer(read_write, both)
    with pytest.raises(RuntimeError, match="admitted writer"):
        admitted_writer(read_only, document("rw"))


def test_byovm_admitted_writer_check_refuses_an_entry_naming_another_filesystem():
    """The BYOVM admitted-writer check compares the entry's
    ``filesystem_id`` with the session's. The session's (volume, mode) entry naming the session's
    filesystem is admitted; the same entry naming another filesystem, every writer field
    unchanged, is refused before any helper could start."""
    import time
    import uuid

    from chutes_vm_guest.private_mounts import admitted_writer
    from cryptography.hazmat.primitives.asymmetric import ed25519
    from chutes_guest_common.custody_crypto import sign_document
    from chutes_guest_common.private_mounts import MountSessionV1

    authority = ed25519.Ed25519PrivateKey.generate()

    def document(filesystem_id):
        now = int(time.time())
        return sign_document(
            {
                "schema": "chutes.custody-requester-capability",
                "version": 1,
                "capability_id": str(uuid.uuid4()),
                "policy_id": POLICY,
                "policy_generation": 1,
                "custody_epoch": 1,
                "recipient_kind": "byovm_guest",
                "requester_spki_sha256": "e" * 64,
                "operations": ["mount"],
                "read_subjects": [],
                "mounts": [
                    {
                        "volume_id": VOLUME,
                        "filesystem_id": filesystem_id,
                        "mode": "rw",
                        "writer_generation": 3,
                        "writer_kind": "metadata_td",
                        "writer_identity_sha256": METADATA_SPKI,
                    }
                ],
                "claims_sha256": "c" * 64,
                "commitment_sha256": "d" * 64,
                "issued_at": now,
                "expires_at": now + 3600,
            },
            authority,
        )

    session = MountSessionV1.model_validate(_session())
    admitted_writer(session, document(FILESYSTEM))
    with pytest.raises(RuntimeError, match="admitted writer"):
        admitted_writer(session, document("44444444-4444-4444-8444-444444444444"))
