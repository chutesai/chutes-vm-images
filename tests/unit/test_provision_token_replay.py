"""Provision tokens are single-use (jti-bound) for the boot.

chutes-provision records consumed jti values for the rest of the boot (a persisted tmpfs registry,
never pruned) and refuses a consumed token and a token without a jti.
"""

import sys
import time
from pathlib import Path

import pytest

_PROVISION_SRC = Path(__file__).resolve().parents[2] / "src" / "chutes-provision"
if str(_PROVISION_SRC) not in sys.path:
    sys.path.insert(0, str(_PROVISION_SRC))

jwt = pytest.importorskip("jwt")
token_mod = pytest.importorskip("chutes_provision.token")
ec = pytest.importorskip("cryptography.hazmat.primitives.asymmetric.ec")
serialization = pytest.importorskip("cryptography.hazmat.primitives.serialization")

SERVER_ID = "chute-abc123"


@pytest.fixture
def keypair():
    private_key = ec.generate_private_key(ec.SECP256R1())
    private_pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    public_pem = private_key.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    return private_pem, public_pem.decode()


@pytest.fixture(autouse=True)
def registry(tmp_path):
    """A fresh per-boot consumed-jti registry for every test."""
    yield token_mod.ConsumedJtiRegistry(tmp_path / "consumed-jtis.json")


def _mint(
    private_pem, *, jti="jti-1", server_id=SERVER_ID, ttl=1800, purpose="provision"
):
    now = int(time.time())
    payload = {
        "iss": "chutes",
        "iat": now,
        "exp": now + ttl,
        "purpose": purpose,
        "server_id": server_id,
        "scope": "workload_owner",
        "config_id": "placed-workload",
    }
    if jti is not None:
        payload["jti"] = jti
    return jwt.encode(payload, private_pem, algorithm="ES256")


def test_valid_token_verifies_once(keypair, registry):
    private_pem, public_pem = keypair
    token = _mint(private_pem)
    claims = token_mod.verify_provision_token(
        token, public_pem, SERVER_ID, registry=registry
    )
    assert claims["server_id"] == SERVER_ID
    assert claims["jti"] == "jti-1"


def test_replay_of_consumed_token_rejected(keypair, registry):
    private_pem, public_pem = keypair
    token = _mint(private_pem)
    token_mod.verify_provision_token(token, public_pem, SERVER_ID, registry=registry)
    with pytest.raises(token_mod.TokenError, match="already used"):
        token_mod.verify_provision_token(
            token, public_pem, SERVER_ID, registry=registry
        )


def test_token_without_jti_rejected(keypair):
    """A token without a jti has no single-use marker, so it fails closed."""
    private_pem, public_pem = keypair
    token = _mint(private_pem, jti=None)
    with pytest.raises(token_mod.TokenError, match="jti"):
        token_mod.verify_provision_token(token, public_pem, SERVER_ID)


def test_distinct_jtis_are_independent(keypair, registry):
    private_pem, public_pem = keypair
    token_mod.verify_provision_token(
        _mint(private_pem, jti="a"), public_pem, SERVER_ID, registry=registry
    )
    token_mod.verify_provision_token(
        _mint(private_pem, jti="b"), public_pem, SERVER_ID, registry=registry
    )


def test_consumed_registry_never_prunes_within_a_boot(keypair, registry):
    """An entry whose token expired long ago stays in the registry: pruning by the host-settable
    wall clock would let a stepped clock revive a consumed token."""
    private_pem, public_pem = keypair
    registry.record("stale", time.time() - 3600)  # expired well past leeway
    token_mod.verify_provision_token(
        _mint(private_pem), public_pem, SERVER_ID, registry=registry
    )
    assert registry.contains("stale") and registry.contains("jti-1")


def test_a_clock_stepped_forward_and_back_cannot_revive_a_consumed_token(
    keypair, registry, monkeypatch
):
    """Consume A; consume B while the wall clock reads A.exp + 3600 (PyJWT checks iat/exp against
    datetime.now, so B is valid); restore the clock; replay A -> refused.
    """
    private_pem, public_pem = keypair
    token_a = _mint(private_pem, jti="token-a")
    claims_a = token_mod.verify_provision_token(
        token_a, public_pem, SERVER_ID, registry=registry
    )
    token_b = _mint(private_pem, jti="token-b")
    real_time = time.time
    monkeypatch.setattr(time, "time", lambda: claims_a["exp"] + 3600)
    token_mod.verify_provision_token(token_b, public_pem, SERVER_ID, registry=registry)
    monkeypatch.setattr(time, "time", real_time)
    with pytest.raises(token_mod.TokenError, match="already used"):
        token_mod.verify_provision_token(
            token_a, public_pem, SERVER_ID, registry=registry
        )


def test_wrong_server_id_still_rejected(keypair):
    private_pem, public_pem = keypair
    token = _mint(private_pem, server_id="other-server")
    with pytest.raises(token_mod.TokenError, match="not bound"):
        token_mod.verify_provision_token(token, public_pem, SERVER_ID)


def test_consume_false_does_not_enforce_single_use(keypair, registry):
    """/wg/peer is idempotent + re-callable: consume=False verifies signature/binding/expiry but must
    not touch the single-use registry, so the same token works even after /provision consumed it and
    across owner reconnects (otherwise the WireGuard tunnel could never come up)."""
    private_pem, public_pem = keypair
    token = _mint(private_pem)
    # /provision consumes it (single-use) ...
    token_mod.verify_provision_token(token, public_pem, SERVER_ID, registry=registry)
    # ... but /wg/peer (consume=False) still accepts the very same token, repeatedly.
    claims = token_mod.verify_provision_token(
        token, public_pem, SERVER_ID, consume=False
    )
    assert claims["jti"] == "jti-1"
    token_mod.verify_provision_token(token, public_pem, SERVER_ID, consume=False)


def test_consume_false_does_not_record_jti(keypair, registry):
    """A consume=False verify must not poison the registry: a later consume=True still succeeds."""
    private_pem, public_pem = keypair
    token = _mint(private_pem)
    token_mod.verify_provision_token(token, public_pem, SERVER_ID, consume=False)
    assert not registry.contains("jti-1")
    token_mod.verify_provision_token(
        token, public_pem, SERVER_ID, registry=registry
    )  # now consumes


def test_consume_false_still_enforces_binding(keypair):
    """consume=False relaxes only the single-use check; authZ (server binding) still applies."""
    private_pem, public_pem = keypair
    token = _mint(private_pem, server_id="other-server")
    with pytest.raises(token_mod.TokenError, match="not bound"):
        token_mod.verify_provision_token(token, public_pem, SERVER_ID, consume=False)
