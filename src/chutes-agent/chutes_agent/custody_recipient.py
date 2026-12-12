"""Workload secret release after signed launch/image validation, before Podman start.

The secrets come from the custody authority: the key-custody service the workload's owner names,
with its CA pin and signing keys, in a custody policy the owner signs
(``chutes_guest_common.custody_contracts``).
The signed launch's ``custody`` block locates it; it releases a secret only to an attested guest the
policy admits.
"""
import asyncio
import base64
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shutil
import time

from chutes_agent.workload_identity import WorkloadIdentity
from cryptography import x509
from cryptography.hazmat.primitives import serialization
from loguru import logger
from chutes_guest_common.custody_contracts import CustodyRecipientClaimsInputV1
from chutes_guest_common.custody_recipient import AttestedCustodyRecipient
from chutes_guest_common.owner_key_store import owner_access_pin
from chutes_guest_common.private_tmpfs import is_private_tmpfs

# Released secrets live on the agent's private guest-memory tmpfs, never on
# the host-backed scratch disk (whose per-sector tags give no freshness inside a boot).
STATE_ROOT = Path("/run/chutes-agent")
ROOT = STATE_ROOT / "secrets"
# Per-placement requester capabilities (signed by the custody authority, not secret), bind-mounted
# read-only as a DIRECTORY at /run/chutes/custody so renewals stay visible through the mount.
CAPABILITY_ROOT = Path("/run/chutes-custody")
CAPABILITY_MOUNT = "/run/chutes/custody"
# The custody authority's default capability TTL paces a retry when no capability is held; a
# failed renewal of a still-valid capability retries every minute.
CAPABILITY_DEFAULT_TTL_SECONDS = 3600
CAPABILITY_RETRY_SECONDS = 60
ID = re.compile(r"[A-Za-z0-9_.-]{1,128}")
NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,127}")


def access_plane(launch):
    """The signed access plane a release describes. ``owner_connect`` is the runner's owner-connect
    bridge condition (signed job ports or ``ssh_enabled``) on every guest, so a custody policy must
    opt in either way.
    """
    ssh_enabled = bool(launch.get("ssh_enabled"))
    return {"ssh_enabled": ssh_enabled, "owner_connect": bool(launch.get("job_ports")) or ssh_enabled}


def workload_access_pin(runner, launch, image_digest):
    """The owner access key pin of this placement, under the shared peer-state lock."""
    return owner_access_pin(kind="workload_agent", image_digest=image_digest, code_sha256=launch.get("code_sha256"),
                            root=runner.config.owner_store_root, config_id=launch["config_id"],
                            peer_state_path=runner.config.wg_peer_state_path)


def directory(config_id):
    if not isinstance(config_id, str) or not ID.fullmatch(config_id) or config_id in {".", ".."}:
        raise ValueError("invalid secret placement")
    return ROOT / config_id


def remove(config_id):
    path = directory(config_id)
    if path.is_symlink():
        path.unlink()
    elif path.exists():
        shutil.rmtree(path)


def write_secrets(config_id, values, owner=(1000, 1000)):
    """Write the released secrets 0600 in a 0700 directory, both owned by ``owner``: the
    container's user (1000) or, for a container-root placement, its root
    (``WorkloadIdentity.owner``)."""
    directory(config_id)
    ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    root = os.open(ROOT, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.mkdir(config_id, 0o700, dir_fd=root)
        fd = os.open(config_id, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=root)
        try:
            for name, value in values.items():
                if not NAME.fullmatch(name) or not 1 <= len(value) <= 65536 or b"\x00" in value:
                    raise ValueError("invalid released secret")
                value.decode("utf-8")
                out = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=fd)
                with os.fdopen(out, "wb") as stream:
                    stream.write(value)
                    stream.flush()
                    os.fchown(stream.fileno(), *owner)
            os.fchown(fd, *owner)
        finally:
            os.close(fd)
    finally:
        os.close(root)


def workload_claims(runner, launch, image_digest, *, filesystem_id=None):
    """The workload recipient's base claims (validated against the input view)."""
    registration = runner.registration_identity
    claims = {"config_id": launch["config_id"], "user_id": launch["user_id"],
        "chute_id": launch.get("chute_id"), "job_id": launch.get("job_id"),
        "container_manifest_digest": image_digest, "server_id": runner.server_id,
        "code_sha256": launch["code_sha256"],
        "recipient_kind": "workload_agent", "issued_at": int(time.time()),
        "measurement_name": registration["measurement_name"],
        "measurement_version": registration["measurement_version"],
        "config_fingerprint": registration["measurement_config_fingerprint"],
        "trust_set_fingerprint": registration["trust_set_fingerprint"], **access_plane(launch)}
    if filesystem_id is not None:
        claims["filesystem_id"] = filesystem_id
    binding = launch.get("placement_binding") or {}
    if binding:
        claims.update(lease_id=binding["lease_id"], lease_generation=binding["lease_generation"])
    CustodyRecipientClaimsInputV1.model_validate(claims)
    return claims


def model_a_identity_for(runner, tee):
    """The validator-signed Model-A identity token of a GCP TDX enrollment, or None. The agent only
    carries it; the custody authority verifies it."""
    if tee != "tdx" or not getattr(runner.config, "model_a_enrolled", False):
        return None
    from chutes_agent.registration import read_model_a_identity_token

    return read_model_a_identity_token()


async def workload_recipient(runner, launch, image_digest, descriptor):
    """An attested recipient with the guest's boot identity for one custody descriptor."""
    from chutes_guest_services.providers.base import detect_tee_type, get_quote_provider
    from chutes_agent.registration import _maybe_vtpm_quote
    tee = detect_tee_type()
    model_a_identity = await asyncio.to_thread(model_a_identity_for, runner, tee)

    async def quote(nonce):
        provider = get_quote_provider(tee)
        raw = await provider.get_quote(nonce, cert_path=runner.config.cert_path)
        chain = getattr(provider, "last_cert_chain", None)
        evidence = {"tee_type": tee, "quote": base64.b64encode(raw).decode(),
                    "snp_cert_chain": base64.b64encode(chain).decode() if chain else None,
                    "vtpm_quote": await _maybe_vtpm_quote(tee, nonce, runner.config.cert_path)}
        if model_a_identity is not None:
            evidence["model_a_identity"] = model_a_identity
        return evidence

    cert = await asyncio.to_thread(Path(runner.config.cert_path).read_bytes)
    private = await asyncio.to_thread(Path(runner.config.key_path).read_bytes)
    key = serialization.load_pem_private_key(private, password=None)
    return AttestedCustodyRecipient(descriptor["authority"], descriptor["policy_id"], descriptor["policy_generation"],
        cert_pem=cert, private_key=key, quote=quote, access_pin=workload_access_pin(runner, launch, image_digest))


@dataclass(frozen=True)
class CustodyPreparation:
    """``prepare``'s result: the podman arguments (strings) and the verified policy's
    ``support_log_access`` (None without a custody context; the validator decides then)."""

    args: list
    support_log_access: bool | None = None


def log_shipping(runner):
    """Per placement, whether the native log collector may ship (kept until it is built)."""
    if getattr(runner, "_custody_log_shipping", None) is None:
        runner._custody_log_shipping = {}
    return runner._custody_log_shipping


async def prepare(runner, launch, image_digest):
    context = launch.get("custody")
    if context is None:
        return CustodyPreparation(args=[])
    if not runner.config.custody_recipient_enabled:
        raise RuntimeError("measured custody recipient is disabled")
    if not is_private_tmpfs(STATE_ROOT):
        raise RuntimeError("custody secret root is not the private tmpfs")
    if context.get("code_sha256") != launch.get("code_sha256"):
        raise RuntimeError("custody source identity differs from signed launch")
    # A re-check: the runner already compared the pulled digest with the signed launch digest.
    if image_digest != launch.get("container_manifest_digest"):
        raise RuntimeError("custody image differs from signed launch")
    claims = workload_claims(runner, launch, image_digest)
    recipient = await workload_recipient(runner, launch, image_digest, context)
    values = {}
    records = context["secrets"]
    if len(records) > 128 or sorted(item["secret_id"] for item in records) != sorted(context["sealed_secret_ids"]):
        raise RuntimeError("invalid sealed secret selection")
    for record in records:
        name = record["name"]
        if not NAME.fullmatch(name) or name in values:
            raise RuntimeError("invalid sealed secret name")
        values[name] = await recipient.release(claims, subject_kind="secret_dek",
            subject_id=record["secret_id"], key_epoch=record["key_epoch"])
    # The verified customer-signed policy decides platform log shipping; a launch that
    # released no secret still loads (and verifies) it.
    policy = recipient.client.policy
    if policy is None:
        policy = await recipient.client.load_policy()
        if policy.policy_generation != context["policy_generation"] or policy.owner_id != launch["user_id"]:
            raise RuntimeError("custody policy changed; relaunch required")
    path = directory(launch["config_id"])
    try:
        owner = WorkloadIdentity.for_launch(launch).owner()
        await asyncio.to_thread(write_secrets, launch["config_id"], values, owner)
    except BaseException:
        await asyncio.to_thread(remove, launch["config_id"])
        raise
    finally:
        values.clear()
    return CustodyPreparation(
        args=["-v", f"{path}:/run/chutes/secrets:ro", "-e", "CHUTES_SEALED_SECRETS_DIR=/run/chutes/secrets"],
        support_log_access=bool(policy.support_log_access))


# --- the in-guest requester capability directory -------------------------------------


def capability_directory(config_id):
    if not isinstance(config_id, str) or not ID.fullmatch(config_id) or config_id in {".", ".."}:
        raise ValueError("invalid capability placement")
    return CAPABILITY_ROOT / config_id


def capability_mount_args(config_id):
    """Create (root-owned 0755) and bind-mount the placement's capability DIRECTORY read-only,
    even while it is still empty: a single-file bind would pin the file's inode."""
    path = capability_directory(config_id)
    CAPABILITY_ROOT.mkdir(mode=0o755, parents=True, exist_ok=True)
    if CAPABILITY_ROOT.is_symlink() or path.is_symlink():
        raise RuntimeError("custody capability directory is not trusted")
    path.mkdir(mode=0o755, exist_ok=True)
    os.chmod(path, 0o755)
    return ["-v", f"{path}:{CAPABILITY_MOUNT}:ro"]


def capability_file(config_id, policy_id):
    if not re.fullmatch(r"[0-9a-f]{64}", policy_id or ""):
        raise ValueError("invalid capability policy id")
    return capability_directory(config_id) / f"requester-capability.{policy_id}.json"


def write_capability(config_id, policy_id, signed):
    """Write-temp + os.replace inside the directory (visible through the directory mount); 0644:
    an authority-signed capability is not secret and holds no key material."""
    target = capability_file(config_id, policy_id)
    directory = os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        temporary = f".{target.name}.tmp"
        try:
            os.unlink(temporary, dir_fd=directory)
        except FileNotFoundError:
            pass
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644, dir_fd=directory)
        with os.fdopen(fd, "wb") as stream:
            stream.write(json.dumps(signed, sort_keys=True, separators=(",", ":")).encode())
            stream.flush()
            os.fchmod(stream.fileno(), 0o644)
            os.fsync(stream.fileno())
        os.replace(temporary, target.name, src_dir_fd=directory, dst_dir_fd=directory)
    finally:
        os.close(directory)


def remove_capability(config_id, policy_id):
    try:
        capability_file(config_id, policy_id).unlink()
    except FileNotFoundError:
        pass


def remove_capabilities(config_id):
    path = capability_directory(config_id)
    if path.is_symlink():
        path.unlink()
    elif path.exists():
        shutil.rmtree(path)


def read_subjects_available(policy, *, kind, image_digest, code_sha256):
    """The local pre-check: a recipient of this kind whose static selector parts match
    lists read subjects. The authority may still refuse (it evaluates measurement pins)."""
    for recipient in policy.recipients:
        selector = recipient.selectors
        if (recipient.kind == kind and recipient.read_subjects
                and (not selector.image_digests or image_digest in selector.image_digests)
                and (kind != "workload_agent" or code_sha256 in selector.code_sha256s)):
            return True
    return False


def certificate_spki(pem):
    from chutes_guest_common.custody_crypto import key_id
    return key_id(x509.load_pem_x509_certificate(pem if isinstance(pem, bytes) else pem.encode()).public_key())


async def request_read_capability(runner, launch, leaf_spki, descriptor):
    """One object_get-only capability for ``descriptor``'s policy, written to the directory.
    Returns its (issued_at, expires_at), None when there is nothing to read, or False when refused
    or failed; a refusal is not fatal (no file, and the SDK readers fail closed).
    """
    from chutes_guest_common.custody_crypto import unsigned_document
    image_digest = launch["container_manifest_digest"]
    try:
        recipient = await workload_recipient(runner, launch, image_digest, descriptor)
        policy = await recipient.client.load_policy()
        if not read_subjects_available(policy, kind="workload_agent", image_digest=image_digest,
                                       code_sha256=launch.get("code_sha256")):
            return None
        granted = await recipient.request_capability(
            workload_claims(runner, launch, image_digest), requester_spki_sha256=leaf_spki,
            operations=["object_get"])
        document = granted["object_get"]
        await asyncio.to_thread(write_capability, launch["config_id"], descriptor["policy_id"],
                                document.model_dump(mode="json"))
    except Exception as exc:  # noqa: BLE001 - refusal or outage is non-fatal for the launch
        logger.warning(f"custody read capability unavailable for {launch['config_id']}: {type(exc).__name__}")
        return False
    value = unsigned_document(document)
    return value["issued_at"], value["expires_at"]


async def _renew_read_capability(runner, launch, leaf_spki, descriptor, window):
    """Re-request at TTL/2 and replace the file (write-temp + os.replace). A renewal that fails
    while the capability is still valid is retried every 60 s; one that reaches its expiry
    unrenewed has its file removed (the SDK readers fail closed) and, like a capability refused
    at launch, is re-requested at TTL/2 (the last known TTL, else the authority default)."""
    ttl = CAPABILITY_DEFAULT_TTL_SECONDS if not window else window[1] - window[0]
    retry = False
    while True:
        if not window:
            delay = ttl / 2
        elif retry:
            delay = CAPABILITY_RETRY_SECONDS
        else:
            delay = window[0] + ttl / 2 - time.time()
        await asyncio.sleep(max(1.0, delay))
        renewed = await request_read_capability(runner, launch, leaf_spki, descriptor)
        retry = not renewed
        if renewed:
            window, ttl = renewed, renewed[1] - renewed[0]
        elif window and time.time() >= window[1]:
            await asyncio.to_thread(remove_capability, launch["config_id"], descriptor["policy_id"])
            window = None


def _renewals(runner):
    if getattr(runner, "_custody_renewals", None) is None:
        runner._custody_renewals = {}
    return runner._custody_renewals


async def prepare_requester_capability(runner, launch, leaf_spki):
    """After leaf issuance, before podman start: the capability directory mount (custody context or
    private mounts) and, when the verified policy lists read subjects for this recipient, an
    object_get capability naming the delegated leaf, renewed at TTL/2 until the placement ends."""
    context = launch.get("custody")
    if context is None and not launch.get("mount_declarations"):
        return []
    args = await asyncio.to_thread(capability_mount_args, launch["config_id"])
    if context is not None:
        window = await request_read_capability(runner, launch, leaf_spki, context)
        if window is not None:
            # Granted or refused: the renewal task owns this policy's file (and retries a refusal).
            task = asyncio.create_task(_renew_read_capability(runner, launch, leaf_spki, context, window))
            _renewals(runner)[launch["config_id"]] = task
    return args


async def retire_requester_capability(runner, config_id):
    """Cancel the placement's renewal and remove its capability directory."""
    task = _renewals(runner).pop(config_id, None)
    if task is not None:
        task.cancel()
        try:
            await task
        except (asyncio.CancelledError, Exception):  # noqa: BLE001 - teardown continues
            pass
    await asyncio.to_thread(remove_capabilities, config_id)
