"""The validator's launch key also signs the GCP TDX identity token (typ
``chutes-model-a-identity+jwt``). The measured agent's launch verifier and the in-TEE provisioning
service refuse it although its signature verifies under their key; chutes-attest's identity
verifier refuses the other two kinds.
"""

import json
import time
from pathlib import Path

import jwt
import pytest
from chutes_agent import workload_credentials as wc
from chutes_provision import token as provision_token
from cryptography.hazmat.primitives import serialization

FIXTURE = json.loads(
    (
        Path(__file__).resolve().parents[1] / "fixtures" / "model_a_identity_v1.json"
    ).read_text(encoding="ascii")
)
LAUNCH = FIXTURE["keys"]["launch"]
MATCH = FIXTURE["vectors"]["match"]


def _public_key_path(tmp_path) -> str:
    path = tmp_path / "validator-launch.pub"
    path.write_text(LAUNCH["public_key_pem"], encoding="ascii")
    return str(path)


def _launch_private_key():
    return serialization.load_pem_private_key(
        LAUNCH["private_key_pem"].encode("ascii"), password=None
    )


def test_launch_verifier_refuses_the_identity_token(tmp_path):
    """The real identity token: its signature is the launch key's, its typ is not a launch's."""
    with pytest.raises(
        wc.CredentialIssuanceError, match="type is not chutes-launch\\+jwt"
    ):
        wc.verify_launch_jwt(MATCH["token"], _public_key_path(tmp_path))


def test_launch_verifier_refuses_identity_claims_under_a_launch_typ(tmp_path):
    """The fixture's ``launch_typ`` negative: identity claims signed by the launch key under the
    launch typ are refused by purpose (no ``exp`` either)."""
    token = FIXTURE["negatives"]["launch_typ"]["token"]
    with pytest.raises(wc.CredentialIssuanceError, match="purpose is not launch"):
        wc.verify_launch_jwt(token, _public_key_path(tmp_path))


def test_launch_verifier_refuses_identity_claims_with_an_expiry(tmp_path):
    """Even with the launch header and a future expiry, purpose and audience are the identity
    token's: refused before any claim is trusted."""
    claims = {**MATCH["claims"], "exp": int(time.time()) + 600}
    token = jwt.encode(
        claims,
        _launch_private_key(),
        algorithm="ES256",
        headers={"typ": wc.LAUNCH_JWT_TYP},
    )
    with pytest.raises(wc.CredentialIssuanceError, match="purpose is not launch"):
        wc.verify_launch_jwt(token, _public_key_path(tmp_path))
    claims["purpose"] = wc.LAUNCH_JWT_PURPOSE
    token = jwt.encode(
        claims,
        _launch_private_key(),
        algorithm="ES256",
        headers={"typ": wc.LAUNCH_JWT_TYP},
    )
    with pytest.raises(
        wc.CredentialIssuanceError, match="audience is not chutes-launch"
    ):
        wc.verify_launch_jwt(token, _public_key_path(tmp_path))


def test_provision_verifier_refuses_the_identity_token():
    """The identity token carries no ``exp`` or ``jti``: refused by the required claims."""
    with pytest.raises(provision_token.TokenError, match="invalid provisioning token"):
        provision_token.verify_provision_token(
            MATCH["token"],
            LAUNCH["public_key_pem"],
            MATCH["claims"]["server_id"],
            consume=False,
        )


def test_provision_verifier_refuses_identity_claims_with_exp_and_jti():
    """With ``exp`` and ``jti`` added under the launch key, the identity audience refuses it (a
    provision token names none), and without the audience the purpose still does."""
    now = int(time.time())
    claims = {**MATCH["claims"], "iat": now, "exp": now + 600, "jti": "identity-jti"}
    token = jwt.encode(claims, _launch_private_key(), algorithm="ES256")
    with pytest.raises(provision_token.TokenError, match="Invalid audience"):
        provision_token.verify_provision_token(
            token,
            LAUNCH["public_key_pem"],
            MATCH["claims"]["server_id"],
            consume=False,
        )
    del claims["aud"]
    token = jwt.encode(claims, _launch_private_key(), algorithm="ES256")
    with pytest.raises(provision_token.TokenError, match="purpose != 'provision'"):
        provision_token.verify_provision_token(
            token,
            LAUNCH["public_key_pem"],
            MATCH["claims"]["server_id"],
            consume=False,
        )
