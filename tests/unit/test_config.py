"""chutes-guest-common's AuthConfig settings class (``chutes_guest_services.config`` holds only the
attestation service's settings)."""

from chutes_guest_common.config import AuthConfig


def test_auth_config_parses_one_allowed_validator(monkeypatch):
    """chutes-guest-common's AuthConfig, which ``chutes_guest_common.auth.authorize`` builds per
    request, reads ALLOWED_VALIDATORS."""
    monkeypatch.setenv("ALLOWED_VALIDATORS", "abcd1234")
    config = AuthConfig()

    assert config.allowed_validators == ["abcd1234"]


def test_auth_config_parses_a_comma_separated_validator_list(monkeypatch):
    monkeypatch.setenv("ALLOWED_VALIDATORS", "abcd1234,efgh6789")
    assert AuthConfig().allowed_validators == ["abcd1234", "efgh6789"]

    monkeypatch.setenv("ALLOWED_VALIDATORS", " abcd1234 , efgh6789 ,")
    assert AuthConfig().allowed_validators == ["abcd1234", "efgh6789"]
