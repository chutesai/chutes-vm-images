"""Guest-enforced isolation of a vms.chutes.ai isolated endpoint's job.

An isolated endpoint serves named caller accounts; its owner reaches neither the callers' data nor
the job. The validator-signed launch of such a job carries, in its managed block::

    "endpoint_isolation": {"mode": "isolated", "callers": ["<uuid>", ...]}

(1 to 64 distinct canonical user ids, sorted; absent, never ``null``, for any other launch). The
agent refuses the deploy before any pull unless the signed launch is locked down (a CPU job with
restricted egress and no job ports, SSH, container root, ``isolated_netuid``, volumes or private
mounts), and from the fence until the placement ends allows no owner access, logs, outputs, volumes
or egress. The runtime statement states ``workload.endpoint_isolation`` once the relay is sealed.
"""

from __future__ import annotations

import json
from typing import Optional

from chutes_guest_common.runtime_statement import (
    ENDPOINT_ISOLATION_ENFORCED,
    MAX_ENDPOINT_CALLERS,
    endpoint_callers_sha256,
)

ENDPOINT_ISOLATION_CLAIM = "endpoint_isolation"
ISOLATED = "isolated"
# The fixed error text an isolated endpoint's job completion carries in place of any reported one
# (the validator stores the same text).
ISOLATED_ERROR_DETAIL = "The application exited."
COMPLETION_STATES = frozenset({"complete", "error", "cancelled"})
# The body the relay sends for the job's final ``PUT /jobs/{id}`` (the validator reads none).
FINAL_UPDATE_BODY = b'{"status":"done"}'
REFUSED = "workload credential issuance refused: an isolated endpoint launch must be locked down"


def signed_endpoint_isolation(
    payload: dict, data: dict, *, compute_type
) -> Optional[dict]:
    """The signed launch's endpoint isolation as ``{mode, callers, callers_sha256}``, or None. A
    present claim must be exact and the launch locked down; a body copy must equal it. Raises
    ``RuntimeError`` naming every unmet restriction before any pull.
    """
    missing = object()
    value = payload.get(ENDPOINT_ISOLATION_CLAIM, missing)
    if value is missing:
        if ENDPOINT_ISOLATION_CLAIM in data:
            raise RuntimeError(
                "workload credential issuance refused: deploy body differs from the signed launch: "
                "endpoint_isolation"
            )
        return None
    if (
        not isinstance(value, dict)
        or set(value) != {"mode", "callers"}
        or value["mode"] != ISOLATED
        or not isinstance(value["callers"], list)
        or not 1 <= len(value["callers"]) <= MAX_ENDPOINT_CALLERS
    ):
        raise RuntimeError(
            "workload credential issuance refused: the signed endpoint_isolation claim is malformed"
        )
    try:
        callers_sha256 = endpoint_callers_sha256(value["callers"])
    except ValueError as exc:
        raise RuntimeError(
            f"workload credential issuance refused: the signed endpoint callers are invalid: {exc}"
        ) from None
    if ENDPOINT_ISOLATION_CLAIM in data and data[ENDPOINT_ISOLATION_CLAIM] != value:
        raise RuntimeError(
            "workload credential issuance refused: deploy body differs from the signed launch: "
            "endpoint_isolation"
        )
    unmet = unmet_restrictions(payload, data, compute_type=compute_type)
    if unmet:
        raise RuntimeError(f"{REFUSED}: " + ", ".join(unmet))
    return {
        "mode": ISOLATED,
        "callers": list(value["callers"]),
        "callers_sha256": callers_sha256,
    }


def unmet_restrictions(payload: dict, data: dict, *, compute_type) -> list[str]:
    """The restrictions the signed launch (and the deploy body's mounts) does not meet, sorted."""
    policy = payload.get("egress_policy")
    job_id = payload.get("job_id")
    checks = {
        "cpu": compute_type == "cpu",
        "job": isinstance(job_id, str) and bool(job_id),
        "egress": isinstance(policy, dict)
        and policy.get("allow_external_egress") is False
        and policy.get("workload_class") == "job"
        and payload.get("egress") is False,
        "job_ports": payload.get("job_ports") == [],
        "ssh": payload.get("ssh_enabled", False) is False
        and payload.get("owner_ssh_public_key") is None,
        "container_root": payload.get("container_root", False) is False,
        "subnet_isolation": payload.get("isolated_netuid") is None,
        "volumes": payload.get("storage_mode") == "chutefs_default"
        and payload.get("member_volume") is None
        and payload.get("default_volume_id") is None
        and payload.get("storage_session_exchange_allowed") is False
        and payload.get("permissions", []) == [],
        "mounts": not payload.get("mount_declarations") and not data.get("mounts"),
    }
    return sorted(name for name, ok in checks.items() if not ok)


def isolated(launch) -> bool:
    """Whether a verified launch (``ChuteRunner._verified_launch_identity``) is an isolated
    endpoint's."""
    return isinstance(launch, dict) and launch.get(ENDPOINT_ISOLATION_CLAIM) is not None


# --- the relay -------------------------------------------------------------------------------------


def relay_refusal(path: str, *, config_id: str, job_id) -> Optional[str]:
    """Why the placement relay refuses a request to ``path`` for an isolated endpoint, else None.

    Refused: the runtime's log route, the job's output upload, the default-volume and
    private-mount storage routes. The relay's other fixed operations stay (the launch claim and
    activation, the job's completion, model and peer discovery)."""
    if path == f"/instances/launch_config/{config_id}/logs":
        return "an isolated endpoint ships no logs"
    if job_id and path == f"/jobs/{job_id}/upload":
        return "an isolated endpoint uploads no outputs"
    if path.startswith("/storage/default-volume") or path.startswith(
        "/storage/mounts/"
    ):
        return "an isolated endpoint has no volume"
    return None


def peer_refusal(method: str, path: str) -> Optional[str]:
    """Why the relay refuses a storage-peer operation for an isolated endpoint, else None: an
    object write or read. Without a volume the job holds no grant, so an object read reads
    nothing and its workload-chosen body could only carry data to the peer. The chute's
    declared-model fetches (model ensure and file) stay."""
    if (method, path) == ("POST", "/storage/object/put"):
        return "an isolated endpoint writes no storage objects"
    if (method, path) == ("POST", "/storage/object/get"):
        return "an isolated endpoint has no volume to read"
    return None


def completion_body(raw: bytes) -> bytes:
    """An isolated endpoint's job completion (``POST /jobs/{id}``) as the relay forwards it: its
    status, a result of null or exactly ``{"exit_code": 0..255}``, the fixed error text in place
    of any reported one, and no output names. ``ValueError`` for a body that is not a completion
    object."""
    body = json.loads(raw)
    if not isinstance(body, dict):
        raise ValueError("a job completion is a JSON object")
    status = body.get("status", "error")
    if not isinstance(status, str) or status not in COMPLETION_STATES:
        raise ValueError("unknown job completion status")
    result = body.get("result")
    if not (
        isinstance(result, dict)
        and set(result) == {"exit_code"}
        and type(result["exit_code"]) is int
        and 0 <= result["exit_code"] <= 255
    ):
        result = None
    detail = None if body.get("detail") is None else ISOLATED_ERROR_DETAIL
    return json.dumps(
        {"status": status, "result": result, "detail": detail, "output_filenames": []},
        separators=(",", ":"),
        sort_keys=True,
    ).encode()


# --- the runtime statement -------------------------------------------------------------------------


def statement_field(launch, relay, collector, network=None) -> dict:
    """``{"endpoint_isolation": {...}}`` for an isolated endpoint whose relay is sealed, else ``{}``.
    The placement's enforcement must match the launch (else ``ValueError``); ``no_egress`` is stated
    only when ``network``, the verified installed table, lets the workload open no connection."""
    if not isolated(launch):
        if getattr(relay, "endpoint_isolated", False):
            raise ValueError("the placement relay is isolated for a launch that is not")
        return {}
    isolation = launch[ENDPOINT_ISOLATION_CLAIM]
    if (
        getattr(relay, "endpoint_isolated", False) is not True
        or getattr(relay, "forward_logging", True) is not False
        or collector is None
        or collector.state.get("stopped") is not True
    ):
        raise ValueError("isolated endpoint enforcement does not match its launch")
    if getattr(relay, "state", None) != "sealed":
        return {}
    if not isinstance(network, dict) or network.get("policy_verified") is not True:
        raise ValueError("an isolated endpoint's installed network table is unverified")
    enforced = [
        restriction
        for restriction in ENDPOINT_ISOLATION_ENFORCED
        if restriction != "no_egress" or network.get("external_egress") is False
    ]
    return {
        ENDPOINT_ISOLATION_CLAIM: {
            "mode": ISOLATED,
            "callers_sha256": endpoint_callers_sha256(isolation["callers"]),
            "enforced": enforced,
        }
    }
