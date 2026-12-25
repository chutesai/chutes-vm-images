"""The per-workload launch claims' optional prod_compat object (``GpuProdCompatClaimsV1``)."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from pathlib import Path

import pytest
from chutes_agent.gpu_workload_claims import (
    canonical_workload_gpu_claim_bytes,
    parse_exact_workload_gpu_claims,
)

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures/gpu_workload_launch_claims_v1.json"
MODEL = {"repo_id": "org/model-a", "revision": "0" * 40, "manifest_sha256": "1" * 64}
OTHER = {"repo_id": "org/model-b", "revision": "2" * 40, "manifest_sha256": "3" * 64}
PROD_COMPAT = {
    "schema": "chutes.gpu-prod-compat-claims.v1",
    "version": 1,
    "prod_validator_ss58": "5" + "A" * 47,
    "prod_miner_ss58": "5" + "B" * 47,
    "models": [MODEL, OTHER],
    "code_sha256": hashlib.sha256(b"chute module").hexdigest(),
    "build_manifest_sha256": hashlib.sha256(b"build manifest").hexdigest(),
}


def _claims(**changes):
    claims = deepcopy(json.loads(FIXTURE.read_text(encoding="ascii"))["claims"])
    for name in ("job_id", "job_method"):
        claims["workload_identity"].pop(name, None)
    claims["workload_identity"]["job_ports"] = []
    document = {**deepcopy(PROD_COMPAT), **changes}
    claims["prod_compat"] = {key: value for key, value in document.items() if value is not ...}
    return claims


def test_the_object_is_optional_and_part_of_the_signed_bytes():
    plain = _claims()
    del plain["prod_compat"]
    without = parse_exact_workload_gpu_claims(plain)
    assert without.prod_compat is None
    parsed = parse_exact_workload_gpu_claims(_claims())
    dump = parsed.model_dump(mode="json", exclude_none=True, by_alias=True)
    assert dump["prod_compat"] == PROD_COMPAT
    assert canonical_workload_gpu_claim_bytes(parsed) != canonical_workload_gpu_claim_bytes(without)


@pytest.mark.parametrize(
    "changes",
    [
        {"version": 2},
        {"extra": 1},
        {"models": ...},
        {"models": []},
        {"models": [MODEL, MODEL]},
        {"models": [OTHER, MODEL]},
        {"models": [{**MODEL, "revision": "main"}]},
        {"code_sha256": ...},
        {"build_manifest_sha256": "ab"},
        {"prod_miner_ss58": PROD_COMPAT["prod_validator_ss58"]},
    ],
)
def test_a_malformed_object_is_refused(changes):
    with pytest.raises(ValueError):
        parse_exact_workload_gpu_claims(_claims(**changes))


def test_a_job_carries_no_prod_compat_object():
    claims = _claims()
    claims["workload_identity"]["job_id"] = "job-1"
    with pytest.raises(ValueError, match="never a job"):
        parse_exact_workload_gpu_claims(claims)
