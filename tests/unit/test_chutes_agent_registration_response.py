"""The agent validates the platform identity the Chutes validator returns in the CPU registration
response: a release-bound guest requires ``release_id`` and ``image_sha256`` and refuses an absent
or differing value; any other guest compares only the values present on both sides.
"""

from types import SimpleNamespace

import pytest
from chutes_agent.registration import (
    CpuRegistrationResponse,
    _validate_cpu_registration_response,
)

SERVER_ID = "td-server"
OWNER = "owner-hotkey"
IMAGE_SHA256 = "e" * 64
RELEASE_ID = "release-1"


def _payload(**extra):
    payload = {
        "server_id": SERVER_ID,
        "owner_hotkey": OWNER,
        "measurement_version": "1.14.0-tdx-4vcpu",
        "measurement_name": "profile",
        "measurement_config_fingerprint": "a" * 64,
        "trust_set_fingerprint": "b" * 64,
        "revocation_status": {"intel_tcb": "UpToDate"},
        "benchmark_score": 1.0,
        "verified_at": "2026-09-26T12:00:00+00:00",
        "status": "registered",
        "luks_quote_nonce": None,
    }
    payload.update(extra)
    return payload


def _config(**extra):
    values = dict(
        storage_role=False,
        launch_profile_id="profile",
        running_image_version="1.14.0",
        running_release_id=None,
        running_image_sha256=None,
    )
    values.update(extra)
    return SimpleNamespace(**values)


def _validate(payload, config):
    return _validate_cpu_registration_response(payload, config, SERVER_ID, OWNER)


RELEASE_BOUND = dict(running_release_id=RELEASE_ID, running_image_sha256=IMAGE_SHA256)


def test_release_bound_guest_accepts_the_matching_identity():
    result = _validate(
        _payload(image_sha256=IMAGE_SHA256, release_id=RELEASE_ID),
        _config(**RELEASE_BOUND),
    )
    assert (result["image_sha256"], result["release_id"]) == (IMAGE_SHA256, RELEASE_ID)


@pytest.mark.parametrize(
    "extra",
    [
        {"image_sha256": "f" * 64, "release_id": RELEASE_ID},
        {"image_sha256": IMAGE_SHA256, "release_id": "other"},
    ],
)
def test_host_authored_running_identity_that_differs_from_the_response_is_refused(
    extra,
):
    """A running identity in the response that differs from the configured one is refused."""
    with pytest.raises(RuntimeError, match="changed the running image identity"):
        _validate(_payload(**extra), _config(**RELEASE_BOUND))


@pytest.mark.parametrize(
    "extra",
    [{}, {"image_sha256": IMAGE_SHA256}, {"release_id": RELEASE_ID}],
)
def test_release_bound_guest_refuses_a_response_without_the_identity(extra):
    """A release-bound agent never registers against a response without its identity."""
    with pytest.raises(RuntimeError, match="lacks the running image identity"):
        _validate(_payload(**extra), _config(**RELEASE_BOUND))


def test_reusable_td_shape_accepts_the_fields_with_no_local_values():
    result = _validate(
        _payload(image_sha256=IMAGE_SHA256, release_id=RELEASE_ID),
        _config(launch_profile_id=None, running_image_version=None),
    )
    assert result["release_id"] == RELEASE_ID


def test_byovm_shape_without_fields_is_accepted_and_a_present_digest_is_compared():
    byovm = _config(running_image_sha256=IMAGE_SHA256)
    result = _validate(_payload(), byovm)
    assert result["image_sha256"] is None and result["release_id"] is None
    assert (
        _validate(_payload(image_sha256=IMAGE_SHA256), byovm)["image_sha256"]
        == IMAGE_SHA256
    )
    with pytest.raises(RuntimeError, match="changed the running image identity"):
        _validate(_payload(image_sha256="f" * 64), byovm)


def test_config_without_running_attributes_is_accepted():
    """A SimpleNamespace config without CHUTES_RUNNING_* attributes."""
    bare = SimpleNamespace(storage_role=False)
    assert _validate(_payload(), bare)["release_id"] is None


@pytest.mark.parametrize(
    "extra",
    [
        {"image_sha256": "E" * 64},
        {"image_sha256": "e" * 63},
        {"release_id": ""},
        {"release_id": "r" * 129},
        {"unknown": 1},
    ],
)
def test_response_model_validates_the_fields_and_forbids_unknown_keys(extra):
    with pytest.raises(ValueError):
        CpuRegistrationResponse.model_validate(_payload(**extra))
