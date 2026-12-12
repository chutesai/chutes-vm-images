"""The claim token: verified, never consumed, bound to the audience, the VM and H(set)."""

import pytest
from chutes_owner_vm_stage0 import token as tok
from cryptography.hazmat.primitives.asymmetric import ec

from .conftest import SERVER_ID, VM_ID, Issuer

KEY_SET = "ab" * 32


def verify(issuer, value, **expected):
    expected.setdefault("audience", SERVER_ID)
    return tok.verify(value, issuer.keys, **expected)


def test_a_bare_metal_token_with_kid_verifies(issuer):
    value = issuer.token(key_set_sha256=KEY_SET)
    payload = verify(issuer, value, vm_id=VM_ID, claim_key_set_sha256=KEY_SET)
    assert payload["vm_id"] == VM_ID


def test_a_gcp_token_without_kid_and_a_numeric_aud_verifies(issuer):
    value = issuer.token(aud=7351234567890, kid=False, key_set_sha256=KEY_SET)
    payload = verify(issuer, value, audience="7351234567890")
    assert payload["claim_key_set_sha256"] == KEY_SET


def test_a_token_is_not_consumed(issuer):
    value = issuer.token(key_set_sha256=KEY_SET)
    for _ in range(3):
        verify(issuer, value)


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        ({}, {"audience": "vm-other"}),
        ({}, {"vm_id": "00000000-0000-4000-8000-000000000000"}),
        ({}, {"claim_key_set_sha256": "cd" * 32}),
        ({"lifetime": 601}, {}),
        ({"lifetime": 0}, {}),
        ({"header_changes": {"typ": "JWT"}}, {}),
        ({"header_changes": {"alg": "none"}}, {}),
        ({"header_changes": {"x5u": "https://evil"}}, {}),
        ({"header_changes": {"kid": "ef" * 32}}, {}),
        ({"payload_changes": {"purpose": "chutes-owner-vm/v1/other"}}, {}),
        ({"payload_changes": {"iss": "someone"}}, {}),
        ({"payload_changes": {"extra": 1}}, {}),
        ({"payload_changes": {"vm_id": "not-a-uuid"}}, {}),
        ({"payload_changes": {"claim_key_set_sha256": "AB"}}, {}),
        ({"key": ec.generate_private_key(ec.SECP256R1())}, {}),
    ],
)
def test_a_token_that_does_not_admit_is_refused(issuer, kwargs, expected):
    value = issuer.token(key_set_sha256=KEY_SET, **kwargs)
    with pytest.raises(tok.TokenInvalid):
        verify(issuer, value, **expected)


def test_a_token_of_another_issuer_is_refused(issuer):
    other = Issuer()
    with pytest.raises(tok.TokenInvalid):
        verify(issuer, other.token(key_set_sha256=KEY_SET, kid=False))


def test_expiry_is_advisory(issuer):
    """The guest clock is never trusted: an old token still admits (lifetime bound only)."""
    value = issuer.token(
        key_set_sha256=KEY_SET, payload_changes={"iat": 1000, "exp": 1600}
    )
    verify(issuer, value)


def test_bearer_parsing():
    assert tok.bearer("Bearer a.b.c") == "a.b.c"
    for bad in ("", "Basic a.b.c", "Bearer ", "Bearer  a.b.c"):
        with pytest.raises(tok.TokenInvalid):
            tok.bearer(bad)
    with pytest.raises(tok.TokenInvalid):
        tok.verify("a.b", {}, audience="x")


def test_the_baked_keys_load_by_spki(tmp_path, issuer):
    (tmp_path / "0.pub").write_bytes(issuer.pem())
    (tmp_path / "ignored.txt").write_text("x")
    keys = tok.load_keys(tmp_path)
    assert list(keys) == [issuer.kid]
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError):
        tok.load_keys(empty)
