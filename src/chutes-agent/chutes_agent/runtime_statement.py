"""Agent-private runtime evidence from verified placement state, never container claims.

The platform release identity (``release_id``, ``image_sha256``) of a Model-B statement comes
only from the verified GPU claims or the validator's validated registration response, never from
host-written configuration."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import json
import os
import re
import time
from collections import OrderedDict
from datetime import datetime, timedelta, timezone
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from chutes_guest_common.runtime_statement import (
    canonical,
    cert_identity,
    sign_bytes,
    verify_bytes,
    statement_report_data_nonce,
    nvidia_statement_nonce,
    validate_runtime_evidence,
)

NONCES = OrderedDict()
ADMISSION = asyncio.Semaphore(2)

# How long a statement is valid, from before its evidence is collected.
STATEMENT_SECONDS = 120
# With GPUs: NVIDIA's driver sets up one GPU session at a time, and the evidence waits in the same
# line. Eight H200 took 12 to 16 s, and up to 62 s while programs opened them. So the statement is
# valid longer, and a request behind another one waits this long before it is told to ask again: with
# the 110 s of its own collection it still ends within the 190 s that the validator waits.
GPU_STATEMENT_SECONDS = 240
GPU_TURN_SECONDS = 60
# The limit of one collection.
COLLECT_SECONDS = 110
# GPU dev-diagnostic sources (GPU images only).
ARTIFACT_SOURCE_PATH = Path("/etc/chutes-gpu/artifact-source.json")
SERIAL_JOURNAL_DROPIN = Path(
    "/etc/systemd/journald.conf.d/99-zz-chutes-dev-serial-journal.conf"
)
PROC_CMDLINE = Path("/proc/cmdline")


def capture_launch_binding(relay, path, request_body, response_body, *, method="PUT"):
    """Observe the relayed launch-config claim; retain public facts only.

    A POST 200 retains the claim facts (the claimed leaf must be the container leaf W); the PUT 200
    binds ``{instance_id, e2e_pubkey, process_incarnation}`` from them. ``method`` selects the phase
    (default PUT); any other method captures nothing, and a repeat with other facts raises.
    """
    config_id = relay.identity["config_id"]
    if path != f"/instances/launch_config/{config_id}/tee":
        return
    if method == "POST":
        # Phase 1: the POST claim; its answer (the symmetric key) is never read.
        request = json.loads(request_body)
        container_leaf = getattr(relay, "container_leaf_cert", None)
        if not container_leaf:
            raise ValueError("placement relay has no container leaf")
        certificate, spki, _ = cert_identity(container_leaf)
        _, supplied, _ = cert_identity(request["tls_cert"])
        if supplied != spki:
            raise ValueError(
                "claimed serving key differs from the agent-issued container leaf"
            )
        e2e = request.get("e2e_pubkey")
        if e2e is not None:
            if not isinstance(e2e, str) or not 1 <= len(e2e) <= 8192:
                raise ValueError("invalid claimed E2E public key")
            verify_bytes(
                certificate.public_key(),
                bytes.fromhex(request["e2e_pubkey_sig"]),
                f"{e2e}:{config_id}".encode(),
            )
        facts = {
            "config_id": config_id,
            "e2e_pubkey": e2e,
            "process_incarnation": request.get("native_process_incarnation"),
        }
        previous = getattr(relay, "pending_claim", None)
        if previous is not None and previous != facts:
            raise ValueError("placement claim identity changed")
        relay.pending_claim = facts
        return
    if method != "PUT":
        return
    # Phase 2: the PUT claim; facts come only from the verified POST of this placement.
    response = json.loads(response_body)
    instance_id = response.get("instance_id") if isinstance(response, dict) else None
    if not isinstance(instance_id, str) or not re.fullmatch(
        r"[A-Za-z0-9_.-]{1,128}", instance_id
    ):
        raise ValueError("invalid claimed instance identity")
    facts = getattr(relay, "pending_claim", None)
    if not facts or facts.get("config_id") != config_id:
        raise ValueError("claim binding without verified claim facts")
    binding = {
        "instance_id": instance_id,
        "e2e_pubkey": facts["e2e_pubkey"],
        "process_incarnation": facts["process_incarnation"],
    }
    previous = getattr(relay, "runtime_binding", None)
    if previous is not None and previous != binding:
        raise ValueError("placement claim identity changed")
    relay.runtime_binding = binding


def platform_identity(runner, tee_type):
    config = runner.config
    registration = getattr(runner, "registration_identity", {})
    if config.model_a_enrolled:
        saved = json.loads(
            Path("/run/chutes-agent/model-a-registration.json").read_text()
        )
        if (
            saved.get("server_id") != runner.server_id
            or saved.get("enrollment_generation") != config.enrollment_generation
            or saved.get("attested_spki_sha256")
            != cert_identity(Path(config.cert_path).read_bytes())[1]
        ):
            raise ValueError("saved enrollment identity changed")
        platform = saved.get("runtime_platform")
        if not platform:
            raise ValueError("enrollment has no immutable release identity")
        return {**platform, "tee_type": tee_type}
    claims = runner._gpu_claims or {}
    release_id = claims.get("release_id") or registration.get("release_id")
    image_sha256 = claims.get("image_sha256") or registration.get("image_sha256")
    if not release_id or not image_sha256:
        # No host-asserted fallback: without a verified source no statement is signed.
        raise ValueError(
            "runtime statement has no verified release identity "
            "(GPU claims or the validated registration response)"
        )
    return {
        "tee_type": tee_type,
        "provider": "bare-metal",
        "deployment_model": "model-b",
        "release_id": release_id,
        "release_target_sha256": claims.get("release_target_sha256")
        or config.release_target_sha256,
        "measurement_name": claims.get("measurement_name")
        or registration.get("measurement_name")
        or config.launch_profile_id
        or config.gpu_profile_id,
        "image_sha256": image_sha256,
        "image_version": claims.get("image_version")
        or config.running_image_version
        or registration.get("measurement_version"),
        "profile_id": claims.get("shape_id")
        or config.launch_profile_id
        or config.gpu_profile_id
        or registration.get("measurement_name"),
    }


def _gpu_diagnostic_flags(cmdline: str) -> list[str]:
    """The two GPU dev diagnostics, on GPU images only: each is reported when the measured record
    declares it or the guest observes it. An invalid record raises rather than sign a clean
    statement. CPU images report none (a GCP command line may carry ``console=`` defaults).
    """

    if not os.path.lexists(ARTIFACT_SOURCE_PATH):
        return []
    from chutes_agent.gpu_boot_gate import DEBUG_CONSOLE_TOKEN, _load_source_manifest

    declared = _load_source_manifest(ARTIFACT_SOURCE_PATH)["diagnostics"]
    flags = []
    if declared["debug_console"] or DEBUG_CONSOLE_TOKEN in cmdline.split():
        flags.append("CHUTES_GPU_DEBUG_CONSOLE")
    if declared["serial_journal"] or os.path.lexists(SERIAL_JOURNAL_DROPIN):
        flags.append("CHUTES_GPU_GUEST_SERIAL_JOURNAL")
    return flags


def dev_flags(config):
    flags = []
    if config.send_client_cert_header:
        flags.append("CHUTES_SEND_CLIENT_CERT_HEADER")
    cmdline = PROC_CMDLINE.read_text()
    flags.extend(_gpu_diagnostic_flags(cmdline))
    for name in ("chutes_debug", "chutes_diag", "init=/bin/sh", "systemd.debug_shell"):
        if name in cmdline:
            flags.append(name)
    return sorted(flags)


def _has_gpus(runner) -> bool:
    return bool(getattr(runner, "_gpu_claims", None))


def _valid_until(runner, issued) -> str:
    seconds = GPU_STATEMENT_SECONDS if _has_gpus(runner) else STATEMENT_SECONDS
    return (issued + timedelta(seconds=seconds)).isoformat()


@contextlib.asynccontextmanager
async def _turn(runner, nonce):
    """The lifecycle lock for one collection. With GPUs the wait for it is bounded, and the runner
    knows that a collection holds it, so its heartbeat goes out without the lock."""
    lock = runner._lifecycle_lock
    if not _has_gpus(runner):
        async with lock:
            yield
        return
    try:
        await asyncio.wait_for(lock.acquire(), GPU_TURN_SECONDS)
    except asyncio.TimeoutError:
        # Nothing was collected for this nonce: the same request may come again.
        NONCES.pop(nonce, None)
        raise ValueError("EVIDENCE_BUSY") from None
    runner._collecting_evidence = True
    try:
        yield
    finally:
        runner._collecting_evidence = False
        lock.release()


async def _collect_bounded(runner, nonce, config_id):
    """One collection within its limit. With GPUs the owner's direct questions are answered by another
    process, and a collection waits for that one's proof. When the limit ends it there, it says so
    as a collection does that never got its turn: the same request may come again."""
    limit = asyncio.timeout(COLLECT_SECONDS)
    try:
        async with limit:
            return await _collect_locked(runner, nonce, config_id)
    except TimeoutError:
        if not (limit.expired() and _has_gpus(runner)):
            raise
        NONCES.pop(nonce, None)
        raise ValueError("EVIDENCE_BUSY") from None


async def collect_runtime_evidence(runner, nonce, config_id=None):
    if not isinstance(nonce, str) or not re.fullmatch(r"[0-9a-f]{64}", nonce):
        raise ValueError("NONCE_INVALID")
    now_mono = time.monotonic()
    for old in list(NONCES):
        if NONCES[old] <= now_mono:
            del NONCES[old]
    if nonce in NONCES:
        raise ValueError("NONCE_REPLAYED")
    if len(NONCES) >= 1024 or ADMISSION.locked():
        raise ValueError("EVIDENCE_BUSY")
    NONCES[nonce] = now_mono + 300
    async with ADMISSION:
        # A placement awaiting its image key has no container, and its deploy holds the lifecycle
        # lock; its statement comes from the signed launch alone, without that lock.
        waits = getattr(runner, "_image_keys", None)
        awaiting = waits.awaiting_launch(config_id) if waits is not None else None
        if awaiting is not None and not getattr(runner, "_containers", None):
            async with asyncio.timeout(COLLECT_SECONDS):
                return await _collect_awaiting(runner, nonce, awaiting)
        async with _turn(runner, nonce):
            return await _collect_bounded(runner, nonce, config_id)


# The statement of a placement awaiting its image key names no workload process (its container
# does not exist yet) and no instance (the validator creates one at the claim, after the pull).
AWAITING_WORKLOAD_PROCESS = "awaiting-image-key"


def _image_encryption(launch, key_state):
    """``workload.image_encryption`` of a launch that names one (else absent, never null)."""
    encryption = launch.get("image_encryption")
    if encryption is None:
        return {}
    return {
        "image_encryption": {
            "scheme": encryption["scheme"],
            "config_digest": encryption["config_digest"],
            "recipient_spki_sha256": encryption["recipient_spki_sha256"],
            "key_state": key_state,
        }
    }


async def _collect_awaiting(runner, nonce, launch):
    """The statement of a placement awaiting its owner's image key, from the signed launch alone.
    With no container yet, ``workload.instance_id`` is the ``config_id``, the serving certificate is
    the agent's own (``posture.serving_key_is_agent_key``) and ``keys.e2e_pubkey`` is null.
    """
    from chutes_guest_services.providers.base import detect_tee_type

    config = runner.config
    cert_pem = await asyncio.to_thread(Path(config.cert_path).read_bytes)
    _agent_cert, agent_spki, agent_digest = cert_identity(cert_pem)
    tee = detect_tee_type()
    if tee not in {"tdx", "sev-snp"}:
        raise ValueError("unsupported runtime TEE")
    claims = runner._gpu_claims or {}
    config_id = launch["config_id"]
    isolated_netuid = launch.get("isolated_netuid")
    container_root = launch.get("container_root") is True
    issued = datetime.now(timezone.utc)
    statement = {
        "schema": "chutes.runtime-statement.v1",
        "version": 1,
        "issued_at": issued.isoformat(),
        "expires_at": _valid_until(runner, issued),
        "caller_nonce": nonce,
        "platform": platform_identity(runner, tee),
        "workload": {
            "kind": "job" if launch["job_id"] else "chute",
            "config_id": config_id,
            "instance_id": config_id,
            "chute_id": launch["chute_id"],
            "job_id": launch["job_id"],
            "owner": launch["user_id"],
            "container_manifest_digest": launch["container_manifest_digest"],
            "descriptor_closure_sha256": claims.get("descriptor_closure_sha256"),
            "code_sha256": launch["code_sha256"],
            "validator_ss58": launch["validator_ss58"],
            "container_repository": launch["container_repository"],
            **(
                {"isolated_netuid": isolated_netuid}
                if isolated_netuid is not None
                else {}
            ),
            **({"container_root": True} if container_root else {}),
            **_image_encryption(launch, "awaiting"),
        },
        "generation": {
            "workload_process_incarnation": AWAITING_WORKLOAD_PROCESS,
            "boot_generation": claims.get("host_boot_generation")
            or config.boot_generation
            or config.enrollment_generation,
            "enrollment_generation": config.enrollment_generation,
            "placement_generation": launch.get("placement_generation"),
            "process_incarnation": claims.get("process_incarnation")
            or config.process_incarnation,
            "attestation_id": None,
            "lease_id": claims.get("lease_id"),
            "lease_generation": claims.get("lease_generation"),
            "launch_reservation_id": config.reservation_id,
        },
        "keys": {
            "agent_spki_sha256": agent_spki,
            "serving_spki_sha256": agent_spki,
            "serving_certificate_sha256": agent_digest,
            "e2e_pubkey": None,
        },
        "gpu": None,
        "posture": {
            "debug_attribute": None,
            "dev_flags": dev_flags(config),
            "serving_key_is_agent_key": True,
            "statement_key_exported_to_workload": False,
        },
    }
    return await _signed_bundle(
        runner,
        statement,
        nonce,
        claims=claims,
        cert_pem=cert_pem,
        serving_cert_pem=cert_pem,
        instance_id=config_id,
    )


async def _collect_locked(runner, nonce, config_id):
    from chutes_guest_services.providers.base import detect_tee_type
    from chutes_agent.runner import _run

    if len(runner._containers) != 1:
        raise ValueError("current placement is not singular")
    current = next(iter(runner._containers))
    if config_id is not None and config_id != current:
        raise ValueError("requested placement is no longer running")
    relay = runner._egress.get(current)
    launch = getattr(runner, "_statement_launches", {}).get(current)
    bound = getattr(relay, "runtime_binding", None)
    if relay is None or launch is None or bound is None or relay.state == "closed":
        raise ValueError("current placement has no verified claim binding")
    rc, output, _ = await _run([runner.podman, "inspect", runner._containers[current]])
    inspected = json.loads(output) if rc == 0 else []
    if len(inspected) != 1 or inspected[0].get("State", {}).get("Running") is not True:
        raise ValueError("current container inspection does not prove running state")
    config = runner.config
    cert_pem = await asyncio.to_thread(Path(config.cert_path).read_bytes)
    _agent_cert, agent_spki, _ = cert_identity(cert_pem)
    _leaf, serving_spki, serving_digest = cert_identity(relay.cert)
    tee = detect_tee_type()
    if tee not in {"tdx", "sev-snp"}:
        raise ValueError("unsupported runtime TEE")
    claims = runner._gpu_claims or {}
    # The signed launch's isolation, stated only when set.
    isolated_netuid = launch.get("isolated_netuid")
    # Root inside the container, stated only as ``true`` and only when the signed launch
    # asked for it and the agent applied it (absent otherwise: locked-down bytes are unchanged).
    container_root = launch.get("container_root") is True
    # An isolated endpoint's facts, stated only once its relay is sealed.
    from chutes_agent import endpoint_isolation

    network = (
        await relay.observe()
        if endpoint_isolation.isolated(launch) and relay.state == "sealed"
        else None
    )
    endpoint = endpoint_isolation.statement_field(
        launch, relay, getattr(runner, "_native_logs", {}).get(current), network
    )
    issued = datetime.now(timezone.utc)
    statement = {
        "schema": "chutes.runtime-statement.v1",
        "version": 1,
        "issued_at": issued.isoformat(),
        "expires_at": _valid_until(runner, issued),
        "caller_nonce": nonce,
        "platform": platform_identity(runner, tee),
        "workload": {
            "kind": "job" if launch["job_id"] else "chute",
            "config_id": current,
            "instance_id": bound["instance_id"],
            "chute_id": launch["chute_id"],
            "job_id": launch["job_id"],
            "owner": launch["user_id"],
            "container_manifest_digest": launch["container_manifest_digest"],
            "descriptor_closure_sha256": claims.get("descriptor_closure_sha256"),
            # Signed launch facts the agent enforced before pull/run: the delivered source
            # hash, the validator identity and the image repository of the dispatch claims.
            "code_sha256": launch["code_sha256"],
            "validator_ss58": launch["validator_ss58"],
            "container_repository": launch["container_repository"],
            **(
                {"isolated_netuid": isolated_netuid}
                if isolated_netuid is not None
                else {}
            ),
            **({"container_root": True} if container_root else {}),
            # Only for an encrypted image, whose decrypted ID was checked against the signed config
            # digest before the container ran.
            **_image_encryption(launch, "applied"),
            **endpoint,
        },
        "generation": {
            "workload_process_incarnation": bound["process_incarnation"],
            "boot_generation": claims.get("host_boot_generation")
            or config.boot_generation
            or config.enrollment_generation,
            "enrollment_generation": config.enrollment_generation,
            "placement_generation": launch.get("placement_generation"),
            "process_incarnation": claims.get("process_incarnation")
            or config.process_incarnation
            or bound["process_incarnation"],
            "attestation_id": None,
            "lease_id": claims.get("lease_id"),
            "lease_generation": claims.get("lease_generation"),
            "launch_reservation_id": config.reservation_id,
        },
        "keys": {
            "agent_spki_sha256": agent_spki,
            "serving_spki_sha256": serving_spki,
            "serving_certificate_sha256": serving_digest,
            "e2e_pubkey": bound["e2e_pubkey"],
        },
        "gpu": None,
        "posture": {
            "debug_attribute": None,
            "dev_flags": dev_flags(config),
            "serving_key_is_agent_key": serving_spki == agent_spki,
            "statement_key_exported_to_workload": False,
        },
    }
    # How the placement's owner-held volume key arrived (absent without one).
    volume = getattr(runner, "_member_volumes", {}).get(current)
    member_volume_key = volume.member_volume_key() if volume is not None else None
    if member_volume_key is not None:
        statement["member_volume_key"] = member_volume_key
    return await _signed_bundle(
        runner,
        statement,
        nonce,
        claims=claims,
        cert_pem=cert_pem,
        serving_cert_pem=relay.cert,
        instance_id=bound["instance_id"],
    )


async def _signed_bundle(
    runner, statement, nonce, *, claims, cert_pem, serving_cert_pem, instance_id
):
    """GPU evidence (on a GPU placement), the quote over the statement's tagged slot, the
    agent's signature and the validated evidence bundle."""
    from chutes_guest_common.runtime_event_log import frozen_log

    # Runtime events: the statement carries the log, which replays exactly to the register in the
    # quotes taken under the same hold. Nothing inside takes the peer-map lock (no GPU image
    # records runtime events, so collect_gpu never runs under this hold).
    async with frozen_log() as runtime_events:
        if runtime_events is not None and claims:
            raise ValueError("a GPU placement records no runtime events")
        if runtime_events is not None:
            statement["runtime_events"] = runtime_events
        return await _signed_bundle_frozen(
            runner,
            statement,
            nonce,
            claims=claims,
            cert_pem=cert_pem,
            serving_cert_pem=serving_cert_pem,
            instance_id=instance_id,
        )


async def _signed_bundle_frozen(
    runner, statement, nonce, *, claims, cert_pem, serving_cert_pem, instance_id
):
    from chutes_agent.owner_evidence import _collect as collect_gpu
    from chutes_agent.registration import _maybe_vtpm_quote
    from chutes_guest_services.providers.base import get_quote_provider

    config = runner.config
    tee = statement["platform"]["tee_type"]
    nvidia = []
    # Every bundle carries the switch list (as the collector served it) and a GPU statement its digest.
    nvswitch = []
    if claims:
        gpu_nonce = nvidia_statement_nonce(statement)
        # Reuse exact assignment + current peer-state checks; owner evidence derives its
        # device nonce from the requested nonce and the same attested agent SPKI.
        gpu = await collect_gpu(gpu_nonce)
        nvidia = gpu["evidence"]
        nvswitch = gpu["nvswitch_evidence"]
        statement["gpu"] = {
            "gpu_uuids": sorted(claims["gpu_uuids"]),
            "assigned_device_certificate_sha256s": sorted(
                hashlib.sha256(
                    base64.b64decode(item["certificate"], validate=True)
                ).hexdigest()
                for item in nvidia
            ),
            "nvidia_nonce": gpu_nonce,
            "nvidia_evidence_sha256": hashlib.sha256(canonical(nvidia)).hexdigest(),
            "nvswitch_evidence_sha256": hashlib.sha256(canonical(nvswitch)).hexdigest(),
        }
    statement["binding"] = {
        "report_data_nonce": statement_report_data_nonce(statement),
        "report_data_protocol": "runtime-statement",
    }
    quote_nonce = statement["binding"]["report_data_nonce"]
    provider = get_quote_provider(tee)
    raw_quote = await provider.get_quote(quote_nonce, cert_path=config.cert_path)
    chain = getattr(provider, "last_cert_chain", None)
    vtpm = await _maybe_vtpm_quote(tee, quote_nonce, config.cert_path)
    event_log = None
    if tee == "tdx" and statement["platform"]["provider"] == "bare-metal":

        def read_log():
            with open("/sys/firmware/acpi/tables/data/CCEL", "rb") as stream:
                data = stream.read(768 * 1024 + 1)
            if len(data) > 768 * 1024:
                raise ValueError("event log exceeds evidence limit")
            return data

        event_log = await asyncio.to_thread(read_log)

    def sign():
        key = serialization.load_pem_private_key(
            Path(config.key_path).read_bytes(), password=None
        )
        return base64.b64encode(sign_bytes(key, canonical(statement))).decode("ascii")

    bundle = {
        "schema": "chutes.instance-evidence.v2",
        "version": 2,
        "instance_id": instance_id,
        "tee_type": tee,
        "provider": statement["platform"]["provider"],
        "deployment_model": statement["platform"]["deployment_model"],
        "quote": base64.b64encode(raw_quote).decode(),
        "snp_cert_chain": base64.b64encode(chain).decode() if chain else None,
        "vtpm_quote": vtpm,
        "nvidia_evidence": nvidia,
        "nvswitch_evidence": nvswitch,
        "event_log": base64.b64encode(event_log).decode() if event_log else None,
        "event_log_sha256": hashlib.sha256(event_log).hexdigest()
        if event_log
        else None,
        "statement": statement,
        "statement_signature": await asyncio.to_thread(sign),
        "agent_certificate": cert_pem.decode(),
        "serving_certificate": serving_cert_pem.decode(),
        "receipt_id": None,
        "measurement_name": statement["platform"]["measurement_name"],
        "relay": "direct",
    }
    return validate_runtime_evidence(bundle, nonce).model_dump(
        mode="json", by_alias=True
    )
