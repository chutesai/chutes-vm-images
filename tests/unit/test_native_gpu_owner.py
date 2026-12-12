import copy
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from chutes_provision.service import _assert_gpu_owner_binding
from chutes_guest_common.wg_peer_state import empty_state, placement_rejection, valid_placement_binding


def binding(attested_identity):
    return {"server_id": "gpu-a", "config_id": "config-a", "lease_id": "lease-a",
            "lease_generation": 3, "host_boot_generation": 9, "process_incarnation": "process-a",
            "cert_spki_sha256": attested_identity.spki_sha256}


def test_gpu_owner_requires_exact_current_certificate_and_placement(attested_identity):
    current = binding(attested_identity)
    config = SimpleNamespace(server_id="gpu-a", tls_cert_path=str(attested_identity.cert_path))
    claims = {"scope": "workload_owner", "placement_binding": current}
    state = {"placement_binding": current}
    _assert_gpu_owner_binding(claims, state, config)
    for name, value in {"server_id": "gpu-b", "config_id": "config-b", "lease_id": "lease-b",
                        "lease_generation": 2, "host_boot_generation": 8,
                        "process_incarnation": "old-process", "cert_spki_sha256": "f" * 64}.items():
        with pytest.raises(HTTPException):
            _assert_gpu_owner_binding({**claims, "placement_binding": {**current, name: value}}, state, config)
    stale = {**current, "cert_spki_sha256": "f" * 64}
    with pytest.raises(HTTPException):
        _assert_gpu_owner_binding({**claims, "placement_binding": stale}, {"placement_binding": stale}, config)
    with pytest.raises(HTTPException):
        _assert_gpu_owner_binding({**claims, "scope": "guest_ops"}, state, config)


def test_shared_fence_rejects_missing_binding_and_malformed_generations(attested_identity):
    current = binding(attested_identity)
    state = {**empty_state(), "interface_ready": True, "placed_at": 100,
             "placed_config_id": "config-a", "placement_binding": current}
    claims = {"iat": 101, "scope": "workload_owner", "config_id": "config-a", "placement_binding": current}
    assert placement_rejection(claims, state, 60) is None
    assert placement_rejection({**claims, "placement_binding": None}, state, 60)
    for change in ({"lease_generation": True}, {"host_boot_generation": 0}, {"extra": "authority"}):
        assert not valid_placement_binding({**current, **change})
