"""The agent's chutes-runtime-events/v1 records (``chutes_guest_common.runtime_event_log``).

On an image with the capability the agent extends, each before the step takes effect:
``agent-ready`` at every start (before registration), ``placement`` when it accepts a signed launch
(under the peer-map lock, before any key wait, pull or volume), ``key-release`` when an image or
volume key arrives (before it is used), ``model`` when the files of a declared model passed their
manifest check (before the workload starts) and ``teardown`` when the placement ends. A failed extension
fails the step: no registration, no placement, no key used. On any other image every function here
is a no-op.
"""

from __future__ import annotations

import asyncio
import hashlib
from typing import Optional

from chutes_guest_common import runtime_event_log as log
from chutes_guest_common import runtime_events as rt
from loguru import logger


def register_name(tee_type: Optional[str], *, model_b: bool) -> str:
    """RTMR3 on TDX; on SEV-SNP PCR15 for a Google Cloud (Model-A) guest, report-data on bare
    metal (Model-B)."""
    if tee_type not in ("tdx", "sev-snp"):
        raise log.RegisterError(f"runtime events need a TDX or SEV-SNP guest, not {tee_type!r}")
    return rt.platform_register(tee_type, "bare-metal" if model_b else "gcp")


async def start(config, server_id: str, *, model_b: bool, store_factory=None) -> Optional[log.Store]:
    """Initialize this boot's log (first start) and extend ``agent-ready``; None without the
    capability. Raises when the register refuses (the agent then never registers)."""
    if not await asyncio.to_thread(log.capability):
        return log.activate(None)
    from chutes_guest_services.providers.base import (
        compute_cert_pubkey_hash,
        detect_tee_type,
    )

    name = register_name(detect_tee_type(), model_b=model_b)
    store = (store_factory or log.Store)(name)
    await asyncio.to_thread(store.initialize)
    body = {
        "boot_id": await asyncio.to_thread(log.boot_id),
        "server_id": server_id,
        "agent_spki_sha256": await asyncio.to_thread(
            compute_cert_pubkey_hash, config.cert_path
        ),
    }
    await asyncio.to_thread(store.extend, rt.AGENT_READY, body)
    logger.info(f"runtime events: agent-ready extended into {name}")
    return log.activate(store)


def placement_body(launch: dict, server_id: str) -> dict:
    """The ``placement`` event of a verified launch (``ChuteRunner._verified_launch_identity``)."""
    encryption = launch.get("image_encryption")
    endpoint = launch.get("endpoint_isolation")
    member = launch.get("member_volume")
    volumes = []
    if member is not None:
        volumes.append(
            {"kind": "member", "id": member["storage_uuid"], "custody": member.get("custody")}
        )
    for mount in launch.get("mount_declarations") or []:
        volumes.append(
            {
                "kind": "mount",
                "id": mount["volume_id"],
                "custody": "policy:" + mount["custody_policy_id"],
            }
        )
    volumes.sort(key=lambda item: (item["kind"], item["id"]))
    return {
        "config_id": launch["config_id"],
        "server_id": server_id,
        "owner": launch["user_id"],
        "job_id": launch.get("job_id"),
        "chute_id": launch["chute_id"],
        "container_repository": launch["container_repository"],
        "container_manifest_digest": launch["container_manifest_digest"],
        "code_sha256": launch.get("code_sha256"),
        "launch_token_sha256": launch["launch_token_sha256"],
        "enrollment_generation": launch.get("enrollment_generation"),
        "placement_generation": launch.get("placement_generation"),
        "storage_mode": launch.get("storage_mode") or "chutefs_default",
        "isolation": {
            "isolated_netuid": launch.get("isolated_netuid"),
            "container_root": launch.get("container_root") is True,
            "endpoint_callers_sha256": (
                endpoint.get("callers_sha256") if isinstance(endpoint, dict) else None
            ),
            "ssh_enabled": launch.get("ssh_enabled") is True,
        },
        "image_key": (
            {
                "config_digest": encryption["config_digest"],
                "recipient_spki_sha256": encryption["recipient_spki_sha256"],
            }
            if encryption is not None
            else None
        ),
        "volumes": volumes,
    }


def record_placement(launch: dict, server_id: str, store: Optional[log.Store] = None) -> None:
    """Synchronous (the fence's preflight thread): refuse when this boot's log already refuses
    (an operator guest login, another open placement), then extend ``placement``. A redelivered
    deploy of the open placement (same config and placement generation) records nothing new."""
    store = store if store is not None else log.current()
    if store is None:
        return
    try:
        state = store.state()
    except rt.RuntimeEventsRefused as refused:
        raise RuntimeError(f"runtime events refuse a placement: {refused.code}") from None
    body = placement_body(launch, server_id)
    if state.current is not None:
        # A redelivery of the recorded placement: the same launch (its token may be re-signed).
        if _without_token(state.current) == _without_token(body):
            return
        raise RuntimeError("runtime events refuse a placement: placement_not_closed")
    if state.interrupted is not None:
        raise RuntimeError("runtime events refuse a placement: placement_not_closed")
    store.extend(rt.PLACEMENT, body)


def _without_token(body: dict) -> dict:
    return {key: value for key, value in body.items() if key != "launch_token_sha256"}


async def record_key_release(
    config_id: str, kind: str, volume_id: Optional[str], path: str, store=None
) -> None:
    await log.extend(
        rt.KEY_RELEASE,
        {"config_id": config_id, "kind": kind, "volume_id": volume_id, "path": path},
        store,
    )


async def record_model(config_id: str, model: dict, store=None) -> None:
    """Extend ``model`` for a model of the open placement whose files were checked against
    their manifest digest (``model_check.check_and_record``), before the workload starts."""
    await log.extend(
        rt.MODEL,
        {
            "config_id": config_id,
            "repo_id": model["repo_id"],
            "revision": model["revision"],
            "manifest_sha256": model["manifest_sha256"],
        },
        store,
    )


async def record_teardown(config_id: str, reason: str, store=None) -> None:
    """Best effort: a teardown that is not recorded leaves the placement open in the log, and
    the next placement then refuses (``record_placement``)."""
    store = store if store is not None else log.current()
    if store is None:
        return
    try:
        await asyncio.to_thread(store.close_placement, config_id, reason)
    except Exception as exc:  # noqa: BLE001
        logger.error(
            f"runtime events: the teardown of {config_id} was not recorded: {type(exc).__name__}"
        )


async def open_placement_body(store=None) -> Optional[dict]:
    """The log's open or interrupted placement (None without one or without a store)."""
    store = store if store is not None else log.current()
    if store is None:
        return None
    try:
        return await asyncio.to_thread(log.open_placement, store)
    except Exception as exc:  # noqa: BLE001
        logger.error(f"runtime events: the log is unreadable: {type(exc).__name__}")
        return None


async def retire_open_placement(store=None) -> None:
    """After an agent restart has stopped the interrupted placement: close any placement the log
    still holds open (reason ``restart``)."""
    store = store if store is not None else log.current()
    if store is None:
        return
    try:
        body = await asyncio.to_thread(log.open_placement, store)
    except Exception as exc:  # noqa: BLE001
        logger.error(f"runtime events: the log is unreadable: {type(exc).__name__}")
        return
    if body is not None:
        await record_teardown(body["config_id"], "restart", store)


def statement_log(document: Optional[dict]) -> Optional[dict]:
    """The log a runtime statement carries (every register, report-data included)."""
    return document


def request_log(document: Optional[dict], store=None) -> Optional[dict]:
    """The log a validator request carries: only with a hardware register (the validator cannot
    bind a report-data log)."""
    store = store if store is not None else log.current()
    return document if document is not None and log.has_register(store) else None


def ssh_key_sha256(key: Optional[str]) -> Optional[str]:
    if not key:
        return None
    return hashlib.sha256(key.strip().encode("utf-8")).hexdigest()
