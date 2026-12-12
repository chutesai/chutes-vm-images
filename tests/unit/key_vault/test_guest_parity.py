"""The guest's own release check (chutes_agent.vault_release) opens what the service answers
and refuses what the service's reference client refuses: the two sides agree on the wire."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest
from chutes_key_vault import approval as approval_mod
from chutes_key_vault import client, crypto
from chutes_key_vault import evidence as evidence_mod
from chutes_key_vault.policy import ReleaseService
from cryptography.hazmat.primitives.asymmetric import ed25519, x25519

_AGENT = str(Path(__file__).resolve().parents[3] / "src" / "chutes-agent")
if _AGENT not in sys.path:
    sys.path.append(_AGENT)

vault_release = pytest.importorskip("chutes_agent.vault_release")

OWNER = "user-1"
VOLUME = "vol-1"


@pytest.fixture
def answer(
    keys,
    launch_key,
    store,
    publisher,
    helpers,
    approval_key,
    approval_store,
    monkeypatch,
):
    from chutes_guest_common.custody_crypto import canonical_sha256

    store.offer(
        helpers.envelope(
            publisher,
            [
                helpers.catalog_entry(
                    helpers.tdx_manifest(helpers.measurements(1)),
                    ed25519.Ed25519PrivateKey.generate(),
                )
            ],
        )
    )
    service = ReleaseService(
        keys=keys,
        launch_key=launch_key.public_key(),
        catalog=store,
        container_projects=frozenset({"123"}),
        store=approval_store,
    )

    async def fake_verify(evidence, **kwargs):
        return evidence_mod.Admission(entry="e", tee_type="tdx", detail="ok")

    monkeypatch.setattr(evidence_mod, "verify", fake_verify)
    blob = service.wrap(
        {
            "volume_id": VOLUME,
            "owner_id": OWNER,
            "approval_key": helpers.approval_b64(approval_key),
        }
    )["blob"]
    line = helpers.ssh_line()
    approval = helpers.signed_approval(approval_key, VOLUME, OWNER, ssh_keys=(line,))
    service.approve({"blob": blob, "approval": approval})
    recipient = x25519.X25519PrivateKey.generate()
    key_hash = approval_mod.ssh_key_sha256(line)
    # The guest asks for a version 2 context: the validator adds the volume's approval key.
    context = dict(
        helpers.open_context(
            VOLUME, recipient.public_key().public_bytes_raw(), ssh_key_sha256=key_hash
        ),
        version=2,
        approval_key=helpers.approval_b64(approval_key),
    )
    body = {
        "blob": blob,
        "nonce": "0" * 64,
        "context": context,
        "evidence": {"tee_type": "tdx", "quote": "q"},
        "release_claim": helpers.release_claim(launch_key, context, OWNER),
        "approval": approval,
    }
    released = asyncio.run(service.release(body))
    arguments = dict(
        recipient_private_key=recipient,
        vault_public_b64url=keys.public_b64url,
        context_sha256=canonical_sha256(context),
        volume_id=VOLUME,
        image_digest=helpers.IMAGE,
        ssh_key_sha256=key_hash,
        approval_key=helpers.approval_b64(approval_key),
    )
    return released, arguments, crypto.unwrap(keys, blob).volume_key, key_hash


def test_the_guest_opens_the_services_release(answer):
    released, arguments, volume_key, key_hash = answer
    guest = vault_release.open_release(released, **arguments)
    reference = client.open_release(released, **arguments)
    assert bytes(guest.key) == reference.volume_key == volume_key
    assert guest.approval_sha256 == reference.approval_sha256
    assert guest.ssh_pins == reference.ssh_key_pins == [key_hash]
    assert guest.approval_key == reference.approval_key == arguments["approval_key"]


@pytest.mark.parametrize(
    "change",
    [
        {"image_digest": "sha256:" + "9" * 64},
        {"ssh_key_sha256": "ef" * 32},
        {"context_sha256": "0" * 64},
        {"volume_id": "vol-2"},
        {"vault_public_b64url": crypto.derive(b"\x05" * 32).public_b64url},
        {"recipient_private_key": x25519.X25519PrivateKey.generate()},
        {"approval_key": crypto.derive(b"\x06" * 32).public_b64url},
    ],
)
def test_both_sides_refuse_the_same_changes(answer, change):
    released, arguments, _, _ = answer
    arguments = dict(arguments, **change)
    with pytest.raises(vault_release.ReleaseRejected):
        vault_release.open_release(released, **arguments)
    with pytest.raises(client.ReleaseRejected):
        client.open_release(released, **arguments)
