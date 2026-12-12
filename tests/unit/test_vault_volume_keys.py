"""Chutes-managed container volume keys on the guest: the signed ``member_volume`` vault shape, the
key service's release (accepted only when the pinned service key signs it for this open and its
approval), the open, the owner store's SSH pin, the approval wait and the runner's vault inputs.
"""

from __future__ import annotations

import ast
import asyncio
import base64
import hashlib
import importlib.util
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from chutes_agent import member_volume as mv
from chutes_agent import vault_release
from chutes_agent import volume_keys as vk
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519, x25519
from chutes_guest_common import owner_key_store
from chutes_guest_common import volume_keys as handoff
from chutes_guest_common.custody_crypto import canonical_sha256, seal_envelope, sign_document
from chutes_guest_common.wg_peer_state import PeerState, empty_state, placement_volume_custody
from test_member_volume_agent import (  # noqa: F401 - fixtures
    CLAIM_PROFILE,
    SERVER_ID,
    SPKI,
    STORAGE_UUID,
    _claim_context,
    _quote,
    claim_guest,
    guest,
    owner,
)

ROOT = Path(__file__).resolve().parents[2]
ROLE = ROOT / "ansible" / "guest" / "roles" / "chutes-agent"
CONFIG_ID = "config-1"
SERVICE = ed25519.Ed25519PrivateKey.from_private_bytes(bytes(range(32)))
SERVICE_RAW = SERVICE.public_key().public_bytes(
    serialization.Encoding.Raw, serialization.PublicFormat.Raw
)
SERVICE_PUB = base64.urlsafe_b64encode(SERVICE_RAW).rstrip(b"=").decode()
SERVICE_KID = hashlib.sha256(SERVICE_RAW).hexdigest()[:16]
OTHER = ed25519.Ed25519PrivateKey.from_private_bytes(bytes(range(1, 33)))
# The volume's approval key (the owner's), which the validator puts in a version 2 open context.
APPROVAL_KEY = (
    base64.urlsafe_b64encode(
        ed25519.Ed25519PrivateKey.from_private_bytes(bytes(range(64, 96)))
        .public_key()
        .public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    )
    .rstrip(b"=")
    .decode()
)
OTHER_APPROVAL_KEY = SERVICE_PUB
VOLUME_KEY = bytes(range(100, 132))
IMAGE = "sha256:" + "a" * 64
OTHER_IMAGE = "sha256:" + "b" * 64
SSH_A = (
    "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
)
SSH_B = (
    "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBB"
)
SSH_C = (
    "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAICCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCC"
)


def _sha(line: str) -> str:
    return hashlib.sha256(line.encode()).hexdigest()


def _approval(images=(IMAGE,), ssh_keys=(SSH_A,), sequence=3, volume_id=STORAGE_UUID):
    """An owner's signed approval (the guest never checks the owner's signature: the service did,
    under the approval key sealed into the volume, and signs the document's hash)."""
    return {
        "document": {
            "schema": "chutes-volume-approval/v1",
            "volume_id": volume_id,
            "owner_id": "user-1",
            "sequence": sequence,
            "images": sorted(images),
            "ssh_keys": sorted(ssh_keys),
            "issued_at": 1_795_000_000,
        },
        "signature": "b3duZXItc2lnbmF0dXJl",
    }


def _approval_sha256(approval) -> str:
    return canonical_sha256(approval["document"])


# The custody a vault open attests (``MemberVolume.custody_record``): the pinned service key's
# ``kid``, the approval's hash and sequence and the volume's approval key, from the verified release.
VAULT_RECORD = {
    "storage_uuid": STORAGE_UUID,
    "custody": "chutes_vault",
    "initialized": True,
    "kid": SERVICE_KID,
    "approval_sha256": _approval_sha256(_approval()),
    "approval_sequence": 3,
    "approval_key": APPROVAL_KEY,
    "key_check": None,
    "initialized_this_boot": True,
    "key_source": None,
}


def _release(
    context, *, approval=None, signer=SERVICE, signed=None, key=VOLUME_KEY, **envelope
):
    """The key service's answer, the release ``policy.py`` signs."""
    approval = approval or _approval()
    recipient = x25519.X25519PublicKey.from_public_bytes(
        base64.urlsafe_b64decode(context["recipient_key"] + "=")
    )
    sealed = seal_envelope(
        key,
        recipient,
        policy_id=envelope.get("policy_id", vault_release.POLICY_ID),
        policy_generation=1,
        subject_kind=envelope.get("subject_kind", "volume_key"),
        subject_id=envelope.get("subject_id", context["storage_uuid"]),
        key_epoch=1,
        envelope_kind="release",
    ).model_dump(mode="json")
    document = {
        "envelope_sha256": canonical_sha256(sealed),
        "context_sha256": canonical_sha256(context),
        "volume_id": context["storage_uuid"],
        "kid": SERVICE_KID,
        "approval_sha256": _approval_sha256(approval),
        "approval_key": context.get("approval_key"),
    }
    document.update(signed or {})
    document = {k: v for k, v in document.items() if v is not None}
    return {
        "envelope": sealed,
        "signature": sign_document(document, signer).model_dump(mode="json"),
        "approval": approval,
    }


def _vault_context(**asserted):
    recipient, public = vault_release.new_recipient()
    context = {
        **_claim_context("uninitialized"),
        "version": 2,
        "recipient_key": public,
        "image_digest": IMAGE,
        "ssh_key_sha256": _sha(SSH_A),
        "approval_key": APPROVAL_KEY,
    }
    context.update(asserted)
    return recipient, context


def _open(release, recipient, context, **changes):
    arguments = {
        "recipient_private_key": recipient,
        "vault_public_b64url": SERVICE_PUB,
        "context_sha256": canonical_sha256(context),
        "volume_id": STORAGE_UUID,
        "image_digest": context["image_digest"],
        "ssh_key_sha256": context["ssh_key_sha256"],
        "approval_key": context["approval_key"],
    }
    arguments.update(changes)
    return vault_release.open_release(release, **arguments)


# ------------------------------------------------------------------------- the signed claim


def _payload(member):
    return {
        "storage_mode": "member_volume",
        "member_volume": member,
        "default_volume_id": None,
        "storage_session_exchange_allowed": False,
    }


def _vault_member(**changes):
    member = {
        "storage_uuid": STORAGE_UUID,
        "profile_id": CLAIM_PROFILE,
        "size_gb": 10,
        "target": "/data",
        "custody": "chutes_vault",
    }
    member.update(changes)
    return {k: v for k, v in member.items() if v is not ...}


def test_the_vault_shape_is_signed_exactly():
    _mode, signed = mv.signed_storage(_payload(_vault_member()))
    assert signed == {
        "storage_uuid": STORAGE_UUID,
        "profile_id": CLAIM_PROFILE,
        "size_gb": 10,
        "target": "/data",
        "custody": "chutes_vault",
    }
    # The owner shape's field set with a null check names the same volume.
    _mode, same = mv.signed_storage(_payload(_vault_member(key_check=None)))
    assert same == signed
    for bad in (
        _vault_member(key_check="a" * 64),
        _vault_member(custody="owner"),
        _vault_member(custody="chutes_escrow"),
        _vault_member(size_gb=0),
    ):
        with pytest.raises((RuntimeError, ValueError)):
            mv.signed_storage(_payload(bad))


# ------------------------------------------------------------------------- the release


def test_a_signed_release_opens_only_for_this_open_and_approval():
    recipient, context = _vault_context()
    approval = _approval(images=(IMAGE, OTHER_IMAGE), ssh_keys=(SSH_A, SSH_B))
    opened = _open(_release(context, approval=approval), recipient, context)
    assert bytes(opened.key) == VOLUME_KEY
    assert opened.approval_sha256 == _approval_sha256(approval)
    # The signed kid is the pinned service key's and the signed approval key the volume's (the
    # guest attests both as the volume's custody).
    assert opened.kid == SERVICE_KID == vault_release.service_kid(SERVICE_PUB)
    assert opened.approval_key == APPROVAL_KEY
    assert opened.ssh_pins == sorted([_sha(SSH_A), _sha(SSH_B)])
    passphrase = vault_release.passphrase(opened.key)
    assert bytes(passphrase) == b"ccv1:" + base64.urlsafe_b64encode(VOLUME_KEY).rstrip(
        b"="
    )
    opened.zero()
    assert not any(opened.key)
    # The service's own answer names the admitting entry; a relay passing it on is accepted.
    release = _release(context)
    release["entry"] = "vms-gtdx8-pd1"
    assert bytes(_open(release, recipient, context).key) == VOLUME_KEY
    # No owner key installed: the approval's keys are not consulted.
    recipient, context = _vault_context(ssh_key_sha256=None)
    opened = _open(
        _release(context, approval=_approval(ssh_keys=())), recipient, context
    )
    assert bytes(opened.key) == VOLUME_KEY and opened.ssh_pins == []


@pytest.mark.parametrize(
    "case",
    [
        "another signer",
        "the four-field document",
        "another context",
        "another volume",
        "another kid",
        "another approval",
        "an edited approval",
        "an image not approved",
        "an SSH key not approved",
        "another recipient",
        "another subject",
        "another policy",
        "another subject kind",
        "a short key",
        "an extra field",
        "no approval",
        "an approval of another volume",
        "a malformed approval",
        "a malformed pinned key",
        "another approval key",
        "no approval key (a version 1 release)",
        "a malformed approval key",
    ],
)
def test_a_release_that_is_not_this_opens_is_rejected(case):
    recipient, context = _vault_context()
    approval = _approval()
    changes = {}
    if case == "another signer":
        release = _release(context, signer=OTHER)
    elif case == "the four-field document":
        release = _release(context, signed={"approval_sha256": None})
    elif case == "another context":
        release = _release(context, signed={"context_sha256": "0" * 64})
    elif case == "another volume":
        release = _release(context, signed={"volume_id": "other"})
    elif case == "another kid":
        release = _release(context, signed={"kid": "0" * 16})
    elif case == "another approval":
        release = _release(context, signed={"approval_sha256": "0" * 64})
    elif case == "an edited approval":
        release = _release(context, approval=approval)
        release["approval"] = _approval(images=(IMAGE, OTHER_IMAGE))
    elif case == "an image not approved":
        release = _release(context, approval=_approval(images=(OTHER_IMAGE,)))
    elif case == "an SSH key not approved":
        release = _release(context, approval=_approval(ssh_keys=(SSH_B,)))
    elif case == "another recipient":
        release = _release(context)
        recipient, _public = vault_release.new_recipient()
    elif case == "another subject":
        release = _release(context, subject_id="other")
    elif case == "another policy":
        release = _release(context, policy_id="0" * 64)
    elif case == "another subject kind":
        release = _release(context, subject_kind="secret_dek")
    elif case == "a short key":
        release = _release(context, key=bytes(16))
    elif case == "an extra field":
        release = {**_release(context), "passphrase": "ccv1:x"}
    elif case == "no approval":
        release = _release(context)
        release["approval"] = None
    elif case == "an approval of another volume":
        release = _release(context, approval=_approval(volume_id="other"))
    elif case == "a malformed approval":
        bad = _approval()
        bad["document"]["sequence"] = True
        release = _release(context, approval=bad)
    elif case == "another approval key":
        release = _release(context, signed={"approval_key": OTHER_APPROVAL_KEY})
    elif case == "no approval key (a version 1 release)":
        release = _release(context, signed={"approval_key": None})
    elif case == "a malformed approval key":
        release = _release(context)
        changes["approval_key"] = APPROVAL_KEY[:-1]
    else:
        release = _release(context)
        changes["vault_public_b64url"] = SERVICE_PUB[:-1]
    with pytest.raises(vault_release.ReleaseRejected):
        _open(release, recipient, context, **changes)


@pytest.mark.parametrize(
    "document",
    [
        {"schema": "chutes-volume-approval/v2"},
        {"sequence": 0},
        {"sequence": 2**31},
        {"images": []},
        {"images": ["sha256:" + "A" * 64]},
        {"images": [IMAGE, IMAGE]},
        {"images": ["sha256:%064x" % n for n in range(33)]},
        {"ssh_keys": [SSH_A, SSH_A]},
        {"ssh_keys": [SSH_A + "\nssh-ed25519 X"]},
        {"ssh_keys": [""]},
        {"issued_at": "now"},
        {"owner_id": ""},
        {"extra": 1},
    ],
)
def test_a_malformed_approval_document_is_rejected(document):
    approval = _approval()
    approval["document"].update(document)
    with pytest.raises(vault_release.ReleaseRejected):
        vault_release.checked_approval(approval, STORAGE_UUID)
    good = _approval()
    assert vault_release.checked_approval(good, STORAGE_UUID) == (
        good["document"],
        _approval_sha256(good),
    )
    with pytest.raises(vault_release.ReleaseRejected):
        vault_release.checked_approval({**good, "extra": 1}, STORAGE_UUID)


def _load_vault_module(name: str):
    path = ROOT / "src" / "chutes-key-vault" / "chutes_key_vault" / f"{name}.py"
    module_name = f"_kv_{name}_parity"
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        del sys.modules[module_name]
    return module


def test_the_guest_reads_the_wire_the_key_service_writes():
    """Parity with ``src/chutes-key-vault``: the release's policy id, subject kind and epoch
    (``policy.py``), and the kid and passphrase of ``crypto.py``."""
    tree = ast.parse(
        (ROOT / "src/chutes-key-vault/chutes_key_vault/policy.py").read_text("utf-8")
    )
    constants = {
        target.id: node.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name)
    }
    assert ast.literal_eval(constants["SUBJECT_KIND"]) == vault_release.SUBJECT_KIND
    assert ast.literal_eval(constants["KEY_EPOCH"]) == vault_release.KEY_EPOCH
    assert ast.unparse(constants["POLICY_ID"]) == (
        "hashlib.sha256(b'chutes-key-vault/v1').hexdigest()"
    )
    crypto = _load_vault_module("crypto")
    keys = crypto.derive(bytes(range(32)))
    assert vault_release.service_kid(keys.public_b64url) == keys.kid
    assert (
        vault_release.service_public_key(keys.public_b64url).public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw
        )
        == keys.public_raw
    )
    assert bytes(vault_release.passphrase(bytearray(VOLUME_KEY))).decode() == (
        crypto.passphrase(VOLUME_KEY)
    )


# ------------------------------------------------------------------------- the open


class _VaultApi:
    """The validator relaying the key service: the nonce copies the asserted fields into the
    context and, for a version 2 nonce, the volume's approval key; the key route answers the lease
    and the service's release. ``waits`` answers wait codes first (``[(route, code), ...]``)."""

    def __init__(self, *, approval=None, waits=(), tamper=None, release=None):
        self.base = _claim_context("uninitialized")
        self.approval = approval or _approval()
        self.waits = list(waits)
        self.tamper = tamper or {}
        self.release = release
        self.calls = []
        self.context = None

    def routes(self):
        return [route for route, _body in self.calls]

    def _wait(self, route):
        if self.waits and self.waits[0][0] == route:
            _route, code = self.waits.pop(0)
            return 409, {"detail": {"detail": "not approved", "code": code}}
        return None

    async def nonce(self, body):
        self.calls.append(("nonce", body))
        waited = self._wait("nonce")
        if waited:
            return waited
        context = {**self.base, "observation": body["observation"]}
        for name in mv.VAULT_CONTEXT_FIELDS:
            context[name] = body[name]
        if body.get("context_version") == 2:
            context.update(version=2, approval_key=APPROVAL_KEY)
        context.update(self.tamper)
        context = {k: v for k, v in context.items() if v is not ...}
        self.context = context
        return 200, {
            "nonce": "ab" * 32,
            "context": context,
            "context_sha256": canonical_sha256(context),
        }

    async def key(self, body):
        self.calls.append(("key", body))
        waited = self._wait("key")
        if waited:
            return waited
        release = (
            self.release(self.context)
            if self.release
            else _release(self.context, approval=self.approval)
        )
        return 200, {
            "lease_id": "lease-1",
            "mode": "initialize",
            "confirmed_generation": 0,
            "pinned_identity": None,
            "custody": "chutes_vault",
            "release": release,
        }

    async def confirm(self, body):
        self.calls.append(("confirm", body))
        return 200, {"state": "ready"}

    async def refusal(self, body):
        self.calls.append(("refusal", body))
        return 200, {"held": True}


def _vault_volume(*, installed=None, refuse_pin=False, **fields):
    record = {"pins": [], "waits": []}
    installed = [_sha(SSH_A)] if installed is None else installed

    async def installed_ssh_key():
        return installed[0] if len(installed) == 1 else installed.pop(0)

    async def pin_access(pins, policy_id):
        record["pins"].append((pins, policy_id))
        if refuse_pin:
            raise owner_key_store.OwnerAccessNotPinned("not approved")
        return installed[0]

    async def approval_wait(volume, code, asserted):
        record["waits"].append((code, asserted))

    arguments = dict(
        storage_uuid=STORAGE_UUID,
        profile_id=CLAIM_PROFILE,
        config_id=CONFIG_ID,
        server_id=SERVER_ID,
        spki_sha256=SPKI,
        geometry={"size_gb": 50, "target": "/data"},
        custody="chutes_vault",
        vault_key=SERVICE_PUB,
        image_digest=IMAGE,
        installed_ssh_key=installed_ssh_key,
        pin_access=pin_access,
        approval_wait=approval_wait,
    )
    arguments.update(fields)
    return mv.MemberVolume(**arguments), record


def _secrets(state):
    return [secret for _verb, secret, _buffer in state["secrets"]]


@pytest.mark.asyncio
async def test_a_vault_volume_opens_with_the_service_release_after_pinning_ssh(
    claim_guest,  # noqa: F811
):
    api = _VaultApi(approval=_approval(ssh_keys=(SSH_A, SSH_B)))
    volume, record = _vault_volume()
    await volume.open(api, _quote)
    assert api.routes() == ["nonce", "key", "confirm"]
    nonce = api.calls[0][1]
    assert set(nonce) == {
        "config_id",
        "storage_uuid",
        "observation",
        "recipient_key",
        "image_digest",
        "ssh_key_sha256",
        "context_version",
    }
    assert nonce["image_digest"] == IMAGE and nonce["ssh_key_sha256"] == _sha(SSH_A)
    assert nonce["context_version"] == 2
    assert len(base64.urlsafe_b64decode(nonce["recipient_key"] + "=")) == 32
    # The SSH access is pinned to the approved keys under the approval's hash before cryptsetup.
    assert record["pins"] == [
        (sorted([_sha(SSH_A), _sha(SSH_B)]), _approval_sha256(api.approval))
    ]
    expected = b"ccv1:" + base64.urlsafe_b64encode(VOLUME_KEY).rstrip(b"=")
    assert _secrets(claim_guest) and all(s == expected for s in _secrets(claim_guest))
    assert all(not any(buffer) for _v, _s, buffer in claim_guest["secrets"])
    assert volume.lease_id == "lease-1" and volume.approval_sequence == 3
    assert volume._recipient is None
    confirm = api.calls[-1][1]
    assert confirm["generation"] == 1 and "key_check" not in confirm
    # A blank vault volume formats with the service's key; its attested custody names the
    # service key and the approval the release carried.
    assert ("cryptsetup", "luksFormat") in [
        tuple(argv[:2]) for argv in claim_guest["commands"]
    ]
    assert volume.custody_record() == {
        **VAULT_RECORD,
        "approval_sha256": _approval_sha256(api.approval),
    }
    await volume.close()


@pytest.mark.asyncio
async def test_wait_codes_retry_with_a_fresh_nonce_key_and_quote(
    claim_guest,  # noqa: F811
):
    api = _VaultApi(
        waits=[("nonce", "approval_missing"), ("key", "image_not_approved")]
    )
    volume, record = _vault_volume()
    await volume.open(api, _quote)
    assert api.routes() == ["nonce", "nonce", "key", "nonce", "key", "confirm"]
    assert [code for code, _asserted in record["waits"]] == [
        "approval_missing",
        "image_not_approved",
    ]
    assert all(
        asserted["image_digest"] == IMAGE and asserted["ssh_key_sha256"] == _sha(SSH_A)
        for _code, asserted in record["waits"]
    )
    recipients = [
        body["recipient_key"] for route, body in api.calls if route == "nonce"
    ]
    assert len(set(recipients)) == 3
    await volume.close()


@pytest.mark.asyncio
async def test_each_attempt_asserts_the_key_installed_now(claim_guest):  # noqa: F811
    api = _VaultApi(waits=[("nonce", "ssh_key_not_approved")])
    volume, _record = _vault_volume(installed=[_sha(SSH_C), _sha(SSH_A)])
    await volume.open(api, _quote)
    asserted = [body["ssh_key_sha256"] for route, body in api.calls if route == "nonce"]
    assert asserted == [_sha(SSH_C), _sha(SSH_A)]
    await volume.close()


@pytest.mark.asyncio
async def test_a_wait_that_ends_opens_nothing(claim_guest):  # noqa: F811
    async def stopped(volume, code, asserted):
        raise vk.VolumeKeyFailure(vk.VOLUME_APPROVAL_TIMEOUT, "not approved")

    api = _VaultApi(waits=[("key", "approval_not_current")])
    volume, _record = _vault_volume(approval_wait=stopped)
    with pytest.raises(vk.VolumeKeyFailure):
        await volume.open(api, _quote)
    assert api.routes() == ["nonce", "key"] and claim_guest["secrets"] == []
    assert volume.device is None and not volume.mapped


@pytest.mark.asyncio
async def test_an_unapproved_installed_key_refuses_before_cryptsetup(
    claim_guest,  # noqa: F811
):
    api = _VaultApi()
    volume, record = _vault_volume(refuse_pin=True)
    with pytest.raises(mv.MemberVolumeRefusal) as refused:
        await volume.open(api, _quote)
    assert refused.value.code == "member_volume_access_not_approved"
    assert api.routes() == ["nonce", "key", "refusal"]
    assert api.calls[-1][1] == {
        "lease_id": "lease-1",
        "storage_uuid": STORAGE_UUID,
        "code": "member_volume_access_not_approved",
    }
    assert claim_guest["secrets"] == [] and len(record["pins"]) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "release",
    [
        lambda context: _release(context, signer=OTHER),
        lambda context: _release(context, approval=_approval(images=(OTHER_IMAGE,))),
        lambda context: _release(context, signed={"approval_sha256": None}),
        lambda context: _release(context, signed={"approval_key": OTHER_APPROVAL_KEY}),
    ],
)
async def test_a_release_the_pinned_key_did_not_sign_for_this_opens_nothing(
    claim_guest, release  # noqa: F811
):
    api = _VaultApi(release=release)
    volume, record = _vault_volume()
    with pytest.raises(RuntimeError, match="release refused"):
        await volume.open(api, _quote)
    assert claim_guest["secrets"] == [] and record["pins"] == []
    assert api.routes() == ["nonce", "key"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tamper",
    [
        {"recipient_key": vault_release.new_recipient()[1]},
        {"image_digest": OTHER_IMAGE},
        {"ssh_key_sha256": None},
        {"ssh_key_sha256": _sha(SSH_B)},
        {"recipient_key": ...},
        {"approval_key": ...},
        {"approval_key": None},
        {"approval_key": "short"},
        {"version": 1},
        {"version": 1, "approval_key": ...},
    ],
)
async def test_a_context_without_the_asserted_fields_gets_no_quote(
    claim_guest, tamper  # noqa: F811
):
    api = _VaultApi(tamper=tamper)
    volume, _record = _vault_volume()
    with pytest.raises(RuntimeError):
        await volume.open(api, _quote)
    assert api.routes() == ["nonce"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fields",
    [
        {"vault_key": None},
        {"vault_key": "short"},
        {"image_digest": None},
        {"image_digest": "latest"},
        {"pin_access": None},
        {"geometry": None},
    ],
)
async def test_a_vault_open_without_its_measured_inputs_touches_nothing(
    claim_guest, fields  # noqa: F811
):
    api = _VaultApi()
    volume, _record = _vault_volume(**fields)
    with pytest.raises(RuntimeError):
        await volume.open(api, _quote)
    assert api.calls == []


@pytest.mark.asyncio
async def test_a_wait_code_is_not_a_wait_for_other_custodies(claim_guest):  # noqa: F811
    from test_member_volume_agent import _Api, header_region

    # A formatted (interrupted) escrow volume reaches the key route; a blank one never does.
    claim_guest["disk"].write_bytes(header_region())
    api = _Api(
        _claim_context("uninitialized"),
        answers={"key": (409, {"detail": {"code": "image_not_approved"}})},
    )
    volume, record = _vault_volume(custody=None)
    with pytest.raises(RuntimeError, match="key refused"):
        await volume.open(api, _quote)
    assert record["waits"] == []


def test_the_access_not_approved_code_is_a_refusal_code():
    assert "member_volume_access_not_approved" in mv.REFUSAL_CODES
    mv.MemberVolumeRefusal("member_volume_access_not_approved")


# ------------------------------------------------------------------------- the owner store


def _store(tmp_path):
    root = tmp_path / "owner"
    (root / CONFIG_ID).mkdir(parents=True)
    (root / CONFIG_ID / "authorized_keys").write_bytes(b"")
    return str(root), str(tmp_path / "peer" / "state.json")


def test_the_installed_key_hash_and_the_approved_keys_pin(tmp_path):
    root, peer = _store(tmp_path)
    assert (
        owner_key_store.installed_owner_key_sha256(
            root, CONFIG_ID, peer_state_path=peer
        )
        is None
    )
    owner_key_store.write_owner_store_key(SSH_A, root, CONFIG_ID, seed=True)
    assert owner_key_store.installed_owner_key_sha256(root, CONFIG_ID) == _sha(SSH_A)
    assert owner_key_store.installed_owner_key_sha256(
        root, CONFIG_ID, peer_state_path=peer
    ) == _sha(SSH_A)
    with pytest.raises(ValueError):
        owner_key_store.installed_owner_key_sha256(root, "../x")
    # An approval without the installed key refuses and records nothing.
    with pytest.raises(owner_key_store.OwnerAccessNotPinned):
        owner_key_store.pin_owner_access(
            root, CONFIG_ID, [_sha(SSH_B)], policy_id="1" * 64, peer_state_path=peer
        )
    assert not (Path(root) / CONFIG_ID / owner_key_store.ACCESS_PINS_FILE).exists()
    # The approval naming A and B pins them: B may replace A, C never.
    assert owner_key_store.pin_owner_access(
        root,
        CONFIG_ID,
        [_sha(SSH_A), _sha(SSH_B)],
        policy_id="2" * 64,
        peer_state_path=peer,
    ) == _sha(SSH_A)
    with pytest.raises(PermissionError):
        owner_key_store.write_owner_store_key(SSH_C, root, CONFIG_ID)
    owner_key_store.write_owner_store_key(SSH_B, root, CONFIG_ID)
    assert owner_key_store.installed_owner_key_sha256(root, CONFIG_ID) == _sha(SSH_B)


def test_an_approval_with_no_ssh_keys_admits_no_key_ever(tmp_path):
    root, peer = _store(tmp_path)
    assert (
        owner_key_store.pin_owner_access(
            root, CONFIG_ID, [], policy_id="3" * 64, peer_state_path=peer
        )
        is None
    )
    for line in (SSH_A, SSH_B):
        with pytest.raises(PermissionError):
            owner_key_store.write_owner_store_key(line, root, CONFIG_ID)


# ------------------------------------------------------------------------- the approval wait


class _Clock:
    def __init__(self):
        self.now = 1_000_000.0

    def __call__(self):
        return self.now


def _waits(tmp_path, clock=None):
    root = tmp_path / "volume-keys"
    root.mkdir(mode=0o700, exist_ok=True)
    os.chmod(root, 0o700)
    store = handoff.VolumeKeyStore(root, require_private=False)
    return vk.VolumeKeyWaits(
        store, clock=clock or _Clock(), poll_seconds=0.01, approval_retry_seconds=0.01
    )


@pytest.mark.asyncio
async def test_the_approval_wait_heartbeat_timeout_and_stop(tmp_path):
    clock = _Clock()
    waits = _waits(tmp_path, clock)
    common = dict(image_digest=IMAGE, ssh_key_sha256=None, timeout_seconds=1800)
    await waits.await_approval(CONFIG_ID, STORAGE_UUID, "approval_missing", **common)
    (entry,) = waits.heartbeat()
    assert entry == {
        "config_id": CONFIG_ID,
        "storage_uuid": STORAGE_UUID,
        "state": "awaiting_approval",
        "since": "1970-01-12T13:46:40Z",
        "deadline": "1970-01-12T14:16:40Z",
        "ssh": False,
        "approval_code": "approval_missing",
        "image_digest": IMAGE,
        "ssh_key_sha256": None,
    }
    # Not a key wait: neither the SSH prompt nor the client's key finds it.
    assert waits.current(CONFIG_ID) is None
    # Later codes keep the deadline; a live wait outlives the finished-entry retention.
    clock.now += 600
    await waits.await_approval(
        CONFIG_ID,
        STORAGE_UUID,
        "ssh_key_not_approved",
        **{**common, "ssh_key_sha256": "c" * 64},
    )
    (entry,) = waits.heartbeat()
    assert entry["approval_code"] == "ssh_key_not_approved"
    assert entry["ssh_key_sha256"] == "c" * 64
    assert entry["deadline"] == "1970-01-12T14:16:40Z"
    clock.now += 1200
    with pytest.raises(vk.VolumeKeyFailure) as raised:
        await waits.await_approval(
            CONFIG_ID, STORAGE_UUID, "image_not_approved", **common
        )
    assert raised.value.ack_fields == {"failure_reason": "volume_approval_timeout"}
    assert waits.heartbeat()[0]["state"] == "timeout"
    waits.approval_ended(CONFIG_ID)
    assert waits.heartbeat()[0]["state"] == "timeout"
    clock.now += 301
    assert waits.heartbeat() == []
    # A stop ends the wait.
    waits.approval_retry_seconds = 5.0
    task = asyncio.ensure_future(
        waits.await_approval(CONFIG_ID, STORAGE_UUID, "approval_missing", **common)
    )
    await asyncio.sleep(0.02)
    waits.abort(CONFIG_ID)
    with pytest.raises(RuntimeError, match="ended"):
        await asyncio.wait_for(task, 2)
    assert waits.heartbeat() == []


@pytest.mark.asyncio
async def test_an_approved_open_is_applied_and_a_failed_one_leaves(tmp_path):
    waits = _waits(tmp_path)
    common = dict(image_digest=IMAGE, ssh_key_sha256=None, timeout_seconds=60)
    await waits.await_approval(CONFIG_ID, STORAGE_UUID, "approval_missing", **common)
    waits.approved(CONFIG_ID)
    (entry,) = waits.heartbeat()
    assert entry["state"] == "applied" and entry["approval_code"] is None
    await waits.await_approval(CONFIG_ID, STORAGE_UUID, "approval_missing", **common)
    assert waits.heartbeat()[0]["state"] == "awaiting_approval"
    waits.approval_ended(CONFIG_ID)
    assert waits.heartbeat() == []
    # An open that never waited leaves no entry either way.
    waits.approved(CONFIG_ID)
    waits.approval_ended(CONFIG_ID)
    assert waits.heartbeat() == []


# ------------------------------------------------------------------------- the runner


@pytest.mark.asyncio
async def test_the_runner_opens_a_vault_volume_with_its_measured_inputs(
    tmp_path, monkeypatch
):
    from chutes_agent import runner as runner_mod

    root, peer = _store(tmp_path)
    owner_key_store.write_owner_store_key(SSH_A, root, CONFIG_ID, seed=True)
    # The placement's peer map, as the agent's fence stamped it.
    PeerState(peer).save(
        {
            **empty_state(),
            "placed_at": 1_795_000_000,
            "placed_config_id": CONFIG_ID,
            "interface_ready": True,
        }
    )
    runner = object.__new__(runner_mod.ChuteRunner)
    runner.config = SimpleNamespace(
        cert_path=str(tmp_path / "cert"),
        volume_key_wait_seconds=60,
        owner_store_root=root,
        wg_peer_state_path=peer,
        key_vault_key=SERVICE_PUB,
    )
    runner.server_id = SERVER_ID
    runner._member_volumes = {}
    runner._volume_keys = _waits(tmp_path)
    monkeypatch.setattr(
        "chutes_guest_services.providers.base.compute_cert_pubkey_hash", lambda path: SPKI
    )
    seen = {}

    class _Fake:
        def __init__(self, **fields):
            self.fields = fields
            self.storage_uuid = fields["storage_uuid"]

        async def open(self, api, quote):
            fields = self.fields
            seen["installed"] = await fields["installed_ssh_key"]()
            await fields["approval_wait"](
                self,
                "image_not_approved",
                {
                    "image_digest": fields["image_digest"],
                    "ssh_key_sha256": seen["installed"],
                },
            )
            seen["beat"] = runner._vkey_waits().heartbeat()
            seen["pinned"] = await fields["pin_access"]([_sha(SSH_A)], "4" * 64)

        def custody_record(self):
            return dict(VAULT_RECORD)

    monkeypatch.setattr(mv, "MemberVolume", _Fake)
    launch = {
        "storage_mode": "member_volume",
        "member_volume": {
            "storage_uuid": STORAGE_UUID,
            "profile_id": CLAIM_PROFILE,
            "size_gb": 10,
            "target": "/data",
            "custody": "chutes_vault",
        },
        "container_root": False,
    }
    volume = await runner._open_member_volume(
        CONFIG_ID, launch, image_ref="host/repo@" + IMAGE
    )
    fields = volume.fields
    assert fields["custody"] == "chutes_vault" and fields["key_wait"] is None
    assert fields["vault_key"] == SERVICE_PUB and fields["image_digest"] == IMAGE
    assert seen["installed"] == _sha(SSH_A) and seen["pinned"] == _sha(SSH_A)
    (entry,) = seen["beat"]
    assert entry["state"] == "awaiting_approval" and entry["image_digest"] == IMAGE
    assert entry["approval_code"] == "image_not_approved"
    assert runner._vkey_waits().heartbeat()[0]["state"] == "applied"
    assert runner._member_volumes[CONFIG_ID] is volume
    # The custody the guest attests is in the placement's peer map (chutes-provision serves it).
    assert placement_volume_custody(PeerState(peer).load()) == VAULT_RECORD
    # The pin narrowed the store: no other key may be written into the placement now.
    with pytest.raises(PermissionError):
        owner_key_store.write_owner_store_key(SSH_B, root, CONFIG_ID)


@pytest.mark.asyncio
async def test_the_runner_drops_a_live_approval_wait_when_the_open_fails(
    tmp_path, monkeypatch
):
    from chutes_agent import runner as runner_mod

    root, peer = _store(tmp_path)
    runner = object.__new__(runner_mod.ChuteRunner)
    runner.config = SimpleNamespace(
        cert_path=str(tmp_path / "cert"),
        volume_key_wait_seconds=60,
        owner_store_root=root,
        wg_peer_state_path=peer,
        key_vault_key=None,
    )
    runner.server_id = SERVER_ID
    runner._member_volumes = {}
    runner._volume_keys = _waits(tmp_path)
    monkeypatch.setattr(
        "chutes_guest_services.providers.base.compute_cert_pubkey_hash", lambda path: SPKI
    )

    class _Fake:
        def __init__(self, **fields):
            self.fields = fields
            self.storage_uuid = fields["storage_uuid"]

        async def open(self, api, quote):
            assert self.fields["vault_key"] is None
            await self.fields["approval_wait"](
                self,
                "approval_missing",
                {"image_digest": IMAGE, "ssh_key_sha256": None},
            )
            raise RuntimeError("refused")

    monkeypatch.setattr(mv, "MemberVolume", _Fake)
    launch = {
        "storage_mode": "member_volume",
        "member_volume": _vault_member(),
        "container_root": False,
    }
    with pytest.raises(RuntimeError, match="refused"):
        await runner._open_member_volume(CONFIG_ID, launch, image_ref="r@" + IMAGE)
    assert runner._vkey_waits().heartbeat() == [] and runner._member_volumes == {}


# ------------------------------------------------------------------------- the measured key


def test_the_key_service_key_is_measured_config(monkeypatch):
    from chutes_agent.config import AgentConfig

    monkeypatch.delenv("CHUTES_KEY_VAULT_KEY", raising=False)
    assert AgentConfig(_env_file=None).key_vault_key is None
    monkeypatch.setenv("CHUTES_KEY_VAULT_KEY", "")
    assert AgentConfig(_env_file=None).key_vault_key is None
    monkeypatch.setenv("CHUTES_KEY_VAULT_KEY", SERVICE_PUB)
    assert AgentConfig(_env_file=None).key_vault_key == SERVICE_PUB
    for bad in (SERVICE_PUB[:-1], SERVICE_PUB + "=", "!" * 43):
        monkeypatch.setenv("CHUTES_KEY_VAULT_KEY", bad)
        with pytest.raises(ValueError):
            AgentConfig(_env_file=None)


def test_the_role_bakes_the_key_only_when_set_and_the_host_cannot():
    defaults = yaml.safe_load((ROLE / "defaults" / "main.yml").read_text("utf-8"))
    assert defaults["chutes_key_vault_key"] == ""
    tasks = yaml.safe_load((ROLE / "tasks" / "main.yml").read_text("utf-8"))
    (bake,) = [
        task
        for task in tasks
        if task.get("ansible.builtin.lineinfile", {}).get("regexp")
        == "^CHUTES_KEY_VAULT_KEY="
    ]
    assert bake["ansible.builtin.lineinfile"]["path"] == "/etc/chutes-agent/agent.env"
    assert bake["ansible.builtin.lineinfile"]["line"] == (
        "CHUTES_KEY_VAULT_KEY={{ chutes_key_vault_key }}"
    )
    assert bake["when"] == "chutes_key_vault_key | default('') | length > 0"
    (check,) = [
        task
        for task in tasks
        if "chutes_key_vault_key is match('^[A-Za-z0-9_-]{43}$')"
        in task.get("ansible.builtin.assert", {}).get("that", [])
    ]
    assert check["when"] == bake["when"]
    assert tasks.index(check) < tasks.index(bake)
    env_lines = (ROLE / "files" / "agent.env").read_text("utf-8").splitlines()
    assert not any(line.startswith("CHUTES_KEY_VAULT_KEY=") for line in env_lines)
    allowlist = (
        ROOT / "ansible/guest/roles/chutes-config-volume/files/apply-config-volume.sh"
    ).read_text("utf-8")
    assert "CHUTES_KEY_VAULT_KEY" not in allowlist
