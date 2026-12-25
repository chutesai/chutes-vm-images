"""Chute container runner for managed TEE guests.

Handles the deploy_chute, stop_instance, seal_egress and collect_runtime_evidence commands the
validator sends over the control channel. A chute runs as a podman container inside the attested
guest with the command and environment it gets on a miner's Kubernetes node (``chutes run <ref>
--port 8000 ...``, CHUTES_LAUNCH_JWT, CHUTES_EXTERNAL_HOST, CHUTES_PORT_*), so it registers itself
through the launch-config flow. Pulls go through the local registry proxy (``registry_proxy``) and
are verified with the baked cosign key.

A GPU guest binds exactly one signed workload: V1 reservation claims and per-workload lease claims
each have their own binding documents and refuse the other's.

A per-workload GPU guest whose signed boot claims grant prod-compat (``chutes_agent.prod_compat``)
runs an official chute for prod chutes-api instead: the external compat surface from boot, a deploy
carrying the signed prod dispatch, the chute's vms build from the measured vms registry under the
measured vms cosign key, the prod launch JWT, and the prod-compat network (``prod_compat_net``) in place of the ingress gate.
"""

import asyncio
import base64
import contextlib
import hashlib
import json
import os
import pwd
import re
import shutil
import stat
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional

from chutes_agent import (
    encrypted_pull,
    endpoint_isolation,
    ingress_policy,
    member_volume,
    model_check,
    prod_compat,
    wg_peers,
    workload_credentials,
    workload_identity,
)
from chutes_agent.config import AgentConfig
from chutes_agent.gpu_claims import parse_exact_signed_gpu_claims
from chutes_agent.gpu_workload_claims import (
    SIGNED_WORKLOAD_CLAIMS_SCHEMA,
    WORKLOAD_CLAIMS_SCHEMA,
    parse_exact_signed_workload_gpu_claims,
)
from chutes_agent.identity import _gcp_metadata
from chutes_agent.image_keys import ImageKeyWaits, signed_image_encryption
from chutes_agent.volume_keys import VolumeKeyWaits
from chutes_agent.podman_errors import failure as podman_failure
from chutes_agent.registry_proxy import RegistrySigningProxy, SyntheticManifest
from cryptography import x509
from loguru import logger
from chutes_guest_common.image_keys import ROOT as IMAGE_KEY_ROOT
from chutes_guest_common.image_keys import ImageKeyStore
from chutes_guest_common.volume_keys import ROOT as VOLUME_KEY_ROOT
from chutes_guest_common.volume_keys import VolumeKeyStore
from substrateinterface import Keypair

WORKLOAD_BINDING_SCHEMA = "chutes.gpu-workload-binding"
WORKLOAD_BINDING_VERSION_V1 = 1
WORKLOAD_BINDING_VERSION_V2 = 2
DEVICE_READINESS_SCHEMA = "chutes.gpu-device-readiness"
DEVICE_READINESS_VERSION = 3
_SHA256_HEX = re.compile(r"[0-9a-f]{64}")
# The heartbeat waits for a lifecycle operation (a deploy, a stop) in slices of this many seconds,
# so a key wait the operation registers meanwhile is reported at once (``running_status``).
STATUS_LOCK_SLICE_SECONDS = 1.0
# How long a heartbeat waits behind the collection of GPU evidence before it goes out without the
# inventory. The validator takes a guest without a heartbeat for offline after 120 s.
STATUS_EVIDENCE_SECONDS = 5.0

# Managed-image ledger entries: an image ID, or the exact pinned reference (OCI grammar) recorded
# before ``podman pull`` until its ID is inspected, so an interrupted pull stays recorded.
_MANAGED_IMAGE_ID = re.compile(r"(?:sha256:)?[a-f0-9]{64}")
_REFERENCE_DOMAIN_COMPONENT = r"(?:[A-Za-z0-9]|[A-Za-z0-9][A-Za-z0-9-]*[A-Za-z0-9])"
_REFERENCE_PATH_COMPONENT = r"[a-z0-9]+(?:(?:[._]|__|-+)[a-z0-9]+)*"
_PINNED_IMAGE_REFERENCE = re.compile(
    rf"(?:{_REFERENCE_DOMAIN_COMPONENT}(?:\.{_REFERENCE_DOMAIN_COMPONENT})*(?::[0-9]+)?/)?"
    rf"{_REFERENCE_PATH_COMPONENT}(?:/{_REFERENCE_PATH_COMPONENT})*@sha256:[a-f0-9]{{64}}"
)
_REFERENCE_NAME_MAX = 255


def _is_managed_image_entry(entry) -> bool:
    """True for a valid managed-image ledger entry: an image ID or an exact pinned reference."""
    if not isinstance(entry, str):
        return False
    if _MANAGED_IMAGE_ID.fullmatch(entry):
        return True
    name, separator, _digest = entry.rpartition("@")
    return (
        bool(separator)
        and len(name) <= _REFERENCE_NAME_MAX
        and _PINNED_IMAGE_REFERENCE.fullmatch(entry) is not None
    )


def _load_managed_image_ledger(path: Path) -> list:
    """The managed-image ledger at ``path`` (``[]`` when absent). Raises when it is not a list of
    valid entries: an invalid ledger proves nothing and takes no new custody."""
    if not path.exists():
        return []
    known = json.loads(path.read_text())
    if not isinstance(known, list) or not all(
        _is_managed_image_entry(item) for item in known
    ):
        raise RuntimeError("Managed image custody ledger is invalid")
    return known


def _pinned_reference_is_absent(entry: str, rc: int, stderr: str) -> bool:
    """True when ``podman image rm`` of a pinned reference exited 1 with "image not known"
    (podman-rmi(1)): its pull never stored it. Exit 1 alone also covers an unknown layer, and an
    image ID is never read as absent."""
    return (
        rc == 1
        and "image not known" in stderr
        and not _MANAGED_IMAGE_ID.fullmatch(entry)
    )


def _is_workload_claims(claims: Optional[dict]) -> bool:
    """Lineage dispatch: per-workload claims select the lease-keyed binding chain."""

    return isinstance(claims, dict) and claims.get("schema") == WORKLOAD_CLAIMS_SCHEMA


async def _run(
    cmd: list, env: Optional[dict] = None, input_bytes: Optional[bytes] = None
) -> tuple:
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdin=asyncio.subprocess.PIPE if input_bytes is not None else None,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=env,
    )
    out, err = await proc.communicate(input=input_bytes)
    return proc.returncode, out.decode(errors="replace"), err.decode(errors="replace")


async def _pull_to_completion(pull_cmd: list) -> tuple:
    """``_run(pull_cmd)``, awaited until podman exits even when the deploy is cancelled.

    asyncio does not stop a child whose ``communicate()`` is cancelled, and a pull that outlived the
    lock could store an image after a stop's GC dropped its reference; the cancellation is re-raised
    once the pull has ended."""
    pull = asyncio.ensure_future(_run(pull_cmd))
    cancelled = False
    while not pull.done():
        try:
            await asyncio.wait({pull})
        except asyncio.CancelledError:
            cancelled = True
    if cancelled:
        if not pull.cancelled():
            pull.exception()  # retrieved; the cancellation is what propagates
        raise asyncio.CancelledError()
    return pull.result()


def _clear_image_copy_staging(directory: str) -> None:
    """Remove the ``container_images_*`` staging a pull killed with the agent left in Podman's
    image-copy directory; raise while any remains. Call only while no pull runs; never follows
    symlinks."""
    for path in (os.path.dirname(directory), directory):
        if os.path.islink(path):
            raise RuntimeError(f"image-copy staging path {path} is a symlink")

    def staged():
        return [e for e in os.scandir(directory) if e.name.startswith("container_images_")]

    try:
        entries = staged()
    except FileNotFoundError:
        return
    for entry in entries:
        if entry.is_dir(follow_symlinks=False):
            shutil.rmtree(entry.path)
        else:
            os.unlink(entry.path)
    remaining = staged()
    if remaining:
        raise RuntimeError(f"{len(remaining)} image-copy staging entries remain")


async def _thread_to_completion(func, *args):
    """``asyncio.to_thread(func, *args)``, awaited until the thread returns even when cancelled, so
    the thread never runs beside the next lifecycle-lock holder."""
    work = asyncio.ensure_future(asyncio.to_thread(func, *args))
    cancelled = False
    while not work.done():
        try:
            await asyncio.wait({work})
        except asyncio.CancelledError:
            cancelled = True
    if cancelled:
        if not work.cancelled():
            work.exception()  # retrieved; the cancellation is what propagates
        raise asyncio.CancelledError()
    return work.result()


# A deploy/stop command's config_id names the container, the owner-connect SSH directory and the
# per-workload cache directory; it must be a single path component.
_CONFIG_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")


def _scratch_is_mounted(path: str) -> bool:
    """True when ``path`` is a mountpoint (the dm-crypt scratch chutes-scratch.service opened)."""
    return os.path.ismount(path)


# Guest<->container bridge for owner-connect jobs: one dir per chute container, bind-mounted into
# the container as /run/chutes-jobssh (the harness sshd's key dir and the owner-secrets drop).
JOBSSH_BRIDGE_ROOT = "/run/chutes-jobssh"

# What a miner's pod sets for NCCL, so an official chute's ranks (all in this one container) meet
# over the lo interface and look for no adapter. NCCL_DEBUG=INFO names the transport between each GPU
# pair in the chute's log. The pod's NCCL_P2P_DISABLE=1 is left out: the GPUs of a placement with more
# than one always share NVLink.
PROD_COMPAT_NCCL_ENV = {
    "NCCL_SOCKET_IFNAME": "lo",
    "NCCL_SOCKET_FAMILY": "AF_INET",
    "NCCL_IB_DISABLE": "1",
    "NCCL_DEBUG": "INFO",
}


def _owner_authorized_keys(ssh_user: str) -> Optional[Path]:
    """The guest login user's authorized_keys, or None. Its presence means someone held guest root
    on this boot, which refuses placements until a reboot."""
    try:
        home = pwd.getpwnam(ssh_user).pw_dir
    except KeyError:
        return None
    path = Path(home) / ".ssh" / "authorized_keys"
    return path if path.is_file() else None


def provisioned_boot_reason(sentinel_path: str, ssh_user: str) -> Optional[str]:
    """Why this boot must not take a placement, or None. A provisioned guest login account (`:22`,
    NOPASSWD sudo) granted root that only a reboot retires; the agent never reboots the guest."""
    if os.path.lexists(sentinel_path):
        return f"provision sentinel {sentinel_path} present"
    if _owner_authorized_keys(ssh_user) is not None:
        return f"guest login account {ssh_user!r} has an authorized_keys"
    return None


PROVISIONED_BOOT_MESSAGE = (
    "guest login account was provisioned this boot; reboot before placement"
)


def _ensure_owner_store(root: str, config_id: str) -> str:
    """Create or keep ``<root>/<config_id>/authorized_keys`` (root-owned, dir 0755, file 0644) and
    return its path. chutes-provision writes the key in place, so the read-only bind mount keeps the
    inode; anything at that name that is not a plain regular file is replaced."""
    Path(root).mkdir(mode=0o755, parents=True, exist_ok=True)
    os.chmod(root, 0o755)
    store = os.path.join(root, config_id)
    if os.path.islink(store) or (os.path.lexists(store) and not os.path.isdir(store)):
        os.unlink(store)
    os.makedirs(store, mode=0o755, exist_ok=True)
    os.chmod(store, 0o755)
    path = os.path.join(store, "authorized_keys")
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        info = None
    if info is not None and not (stat.S_ISREG(info.st_mode) and info.st_nlink == 1):
        os.unlink(path)
        info = None
    if info is None:
        fd = os.open(
            path,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
            0o644,
        )
        os.close(fd)
    os.chmod(path, 0o644)
    return path


def _fresh_bridge_dir(path: str) -> None:
    """(Re)create the per-container bridge dir empty, without following symlinks.

    It is bind-mounted read-write into the workload, so nothing a previous container left survives.
    Mode 1777: the unprivileged chute user can write, and sticky keeps root's host keys in place."""
    if os.path.islink(path):
        os.unlink(path)
    elif os.path.isdir(path):
        shutil.rmtree(path)
    elif os.path.lexists(path):
        os.unlink(path)
    os.makedirs(path, exist_ok=False)
    os.chmod(
        path, 0o1777
    )  # nosec B103 - the container's non-root chute user must write here


def _remove_stale_bridge_dirs(root: str, keep: set[str]) -> list[str]:
    """Remove every bridge dir under ``root`` except ``keep``, so a workload that ended without
    ``stop`` leaves no owner secrets or host keys for chutes-provision to serve."""
    removed: list[str] = []
    try:
        entries = list(os.scandir(root))
    except FileNotFoundError:
        return removed
    for entry in entries:
        if (
            entry.name in keep
            or entry.is_symlink()
            or not entry.is_dir(follow_symlinks=False)
        ):
            continue
        shutil.rmtree(entry.path, ignore_errors=True)
        removed.append(entry.name)
    return removed


def _image_repository(image: str) -> str:
    """The lower-cased repository of an image reference, without ``@digest`` or ``:tag``. A ``:``
    whose remainder contains ``/`` is a registry port (``host:5000/org/img``), not a tag."""
    name = image.split("@", 1)[0]
    head, separator, tail = name.rpartition(":")
    if separator and "/" not in tail:
        name = head
    return name.lower()


class ChuteRunner:
    # True while the collection of GPU evidence holds the lifecycle lock (runtime_statement).
    _collecting_evidence = False

    def __init__(
        self,
        config: AgentConfig,
        keypair: Optional[Keypair],
        server_id: str,
        *,
        owner_hotkey: Optional[str] = None,
    ):
        self.config = config
        self.keypair = keypair
        self.server_id = server_id
        self.owner_hotkey = owner_hotkey or (
            keypair.ss58_address if keypair is not None else None
        )
        self.podman = shutil.which("podman") or "podman"
        self._containers: Dict[str, str] = {}  # config_id -> container name
        self._statement_launches = {}
        self._private_mounts = {}
        # The open member volume of a placement (config_id -> MemberVolume).
        self._member_volumes = {}
        self._deploy_lock = asyncio.Lock()
        self._lifecycle_lock = self._deploy_lock
        self._egress = {}
        self._runtime = {}
        self._native_logs = {}
        self._native_telemetry = {}
        # Placements awaiting an owner's image key (hand-off tmpfs shared with chutes-provision).
        self._image_keys = self._new_image_key_waits(config)
        # Placements awaiting an owner's volume key, and their SSH unlock listeners.
        self._volume_keys = self._new_volume_key_waits(config)
        self._volume_unlocks = {}
        self._lifecycle = None
        if config.enrollment_generation is not None:
            from chutes_agent.lifecycle import LifecycleJournal
            self._lifecycle = LifecycleJournal("/run/chutes-agent/lifecycle.json", config.enrollment_generation)
        self._gpu_claims: Optional[dict] = None
        self._gpu_cdi_devices: list[str] = []
        self._gpu_bound_config_id: Optional[str] = None
        # Prod-compat: the boot's grant (None when not granted), its boot surface and each
        # placement's compat listeners.
        self._prod_compat: Optional[prod_compat.ProdCompatGrant] = None
        self._prod_compat_boot: Optional[dict] = None
        self._prod_compat_sites: dict = {}
        self._model_views: dict = {}
        if self.config.compute_type == "gpu":
            self._load_gpu_runtime_binding()
            self._prod_compat = self._resolve_prod_compat()
        # Remove key env-files a crash left behind; sweep_delegations() reconciles the records later.
        self._sweep_delegations(running_config_ids=None)

    @staticmethod
    def _new_image_key_waits(config) -> ImageKeyWaits:
        return ImageKeyWaits(
            ImageKeyStore(getattr(config, "image_key_root", None) or IMAGE_KEY_ROOT)
        )

    def _key_waits(self) -> ImageKeyWaits:
        """The image-key waits (private images), created on first use for a runner
        built without ``__init__``."""
        waits = getattr(self, "_image_keys", None)
        if waits is None:
            waits = self._image_keys = self._new_image_key_waits(
                getattr(self, "config", None)
            )
        return waits

    @staticmethod
    def _new_volume_key_waits(config) -> VolumeKeyWaits:
        return VolumeKeyWaits(
            VolumeKeyStore(getattr(config, "volume_key_root", None) or VOLUME_KEY_ROOT)
        )

    def _vkey_waits(self) -> VolumeKeyWaits:
        """The volume-key waits (owner-held keys), created on first use for a runner built
        without ``__init__``."""
        waits = getattr(self, "_volume_keys", None)
        if waits is None:
            waits = self._volume_keys = self._new_volume_key_waits(getattr(self, "config", None))
        return waits

    def _volume_key_wait_seconds(self) -> int:
        """The measured volume-key wait (``CHUTES_VOLUME_KEY_WAIT_SECONDS``, 60..7200)."""
        from chutes_agent.volume_keys import (
            WAIT_SECONDS_DEFAULT,
            WAIT_SECONDS_MAX,
            WAIT_SECONDS_MIN,
        )

        value = getattr(self.config, "volume_key_wait_seconds", WAIT_SECONDS_DEFAULT)
        if type(value) is not int or not WAIT_SECONDS_MIN <= value <= WAIT_SECONDS_MAX:
            raise RuntimeError("the measured volume key wait is out of its bounds")
        return value

    async def _end_volume_unlock(self, config_id: str) -> None:
        """Stop a placement's SSH unlock listener and sessions and remove its files."""
        from chutes_agent import volume_unlock

        unlocks = getattr(self, "_volume_unlocks", None) or {}
        listener = unlocks.pop(config_id, None)
        if listener is not None:
            try:
                await listener.end()
            except Exception as exc:  # noqa: BLE001
                logger.error(f"the SSH unlock sessions of {config_id} did not end: {exc}")
        if isinstance(config_id, str) and _CONFIG_ID_PATTERN.fullmatch(config_id):
            await asyncio.to_thread(volume_unlock.remove, config_id)

    async def _start_volume_unlock(self, config_id: str, launch: dict, image_ref: str, wait):
        """Serve the SSH unlock prompt on the overlay ``:2202`` while ``wait`` lasts; returns the closer
        the wait awaits when it ends."""
        from chutes_agent import volume_unlock
        from chutes_agent.volume_keys import PromptServer

        bridge = os.path.join(JOBSSH_BRIDGE_ROOT, config_id)
        base = await asyncio.to_thread(volume_unlock.prepare, config_id, bridge)
        prompt = PromptServer(self._vkey_waits(), wait, base / "sock" / "socket")
        await prompt.start()
        listener = volume_unlock.UnlockListener(
            podman=self.podman,
            image_ref=image_ref,
            base=base,
            authorized_keys=self._owner_store_path(config_id),
            config_id=config_id,
            host=self.config.ingress_overlay_ip,
        )
        try:
            await listener.start()
        except BaseException:
            await prompt.close()
            raise
        self._volume_unlocks[config_id] = listener

        async def closer():
            await listener.close()
            await prompt.close()

        return closer

    def _sweep_delegations(self, running_config_ids: Optional[list[str]]) -> None:
        try:
            report = workload_credentials.sweep_delegations(
                self.config.workload_delegation_dir, running_config_ids
            )
        except OSError as exc:
            logger.warning(f"workload delegation sweep failed: {exc}")
            return
        if report.removed_env_files or report.retired_records:
            logger.warning(
                "swept stale workload delegations: "
                f"env_files={list(report.removed_env_files)} "
                f"retired={list(report.retired_records)}"
            )

    async def sweep_delegations(self) -> None:
        """Retire delegation records whose container is not running (agent restart hygiene)."""

        try:
            running = (await self.running_status())["containers"]
        except (
            Exception
        ) as exc:  # noqa: BLE001 - inventory unknown: keep records, drop env files
            logger.warning(
                f"workload delegation sweep has no container inventory: {exc}"
            )
            running = None
        self._sweep_delegations(running)

    async def sweep_ingress_gates(self) -> None:
        """Stop every placement ingress gate and remove its credentials (agent start).

        A restarted agent has lost each gate's relay; a failure raises before the control channel opens.
        """
        from chutes_agent import ingress_gate

        rc, _out, err = await _run(
            ["systemctl", "stop", ingress_gate.GATE_UNIT_TEMPLATE.format("*")]
        )
        if rc != 0:
            raise RuntimeError(f"ingress gate sweep failed: {err.strip()[:200]}")
        removed = await asyncio.to_thread(ingress_gate.sweep_gate_credentials)
        if removed:
            logger.warning(f"swept stale ingress gate credentials: {removed}")

    async def retire_interrupted_placement(self) -> None:
        """Before connecting after a restart: stop every ingress gate, empty the key hand-offs and stop
        the interrupted placement."""
        await self.sweep_ingress_gates()
        try:
            await self._key_waits().sweep()
        except (OSError, RuntimeError) as exc:
            logger.error(f"could not sweep the image key hand-off: {type(exc).__name__}")
        try:
            await self._vkey_waits().sweep()
        except (OSError, RuntimeError) as exc:
            logger.error(f"could not sweep the volume key hand-off: {type(exc).__name__}")
        if self._lifecycle is not None and self._lifecycle.state.get("active"):
            try:
                await self.stop(dict(self._lifecycle.state["active"]))
            except Exception as exc:
                # The journal keeps the active placement so the validator can retry this teardown.
                logger.error(f"Interrupted placement teardown remains pending: {exc}")
        # Close a member volume a lost agent left open; one that stays open shows in the inventory.
        try:
            await member_volume.close_abandoned()
        except Exception as exc:  # noqa: BLE001
            logger.error(f"An abandoned member volume remains open: {exc}")
        else:
            await self._clear_volume_custody(None)
        # Runtime events: close the interrupted placement in the log once its container is gone
        # (a stop that failed leaves it open, and no new placement opens beside it).
        from chutes_agent import runtime_events_agent

        open_body = await runtime_events_agent.open_placement_body()
        if open_body is not None:
            rc, _, _ = await _run(
                [self.podman, "container", "exists", f"chute-{open_body['config_id']}"]
            )
            if rc == 1:
                await runtime_events_agent.retire_open_placement()

    def _verified_launch_identity(self, data: dict) -> dict:
        """Verify the launch token and require the deploy body to match it; raise before any pull.

        The token is the only trusted source of ``user_id``, ``chute_id``, ``job_id`` and the eight
        dispatch claims (``_signed_dispatch``). The returned dict holds the signed values, which every
        later step reads instead of the body.
        """

        key_path = self.config.resolved_launch_public_key_path()
        if not key_path:
            raise RuntimeError(
                "workload credential issuance refused: no measured validator launch public key "
                "is baked into this image"
            )
        token = data.get("token")
        try:
            payload = workload_credentials.verify_launch_jwt(token, key_path)
        except workload_credentials.CredentialIssuanceError as exc:
            raise RuntimeError(f"workload credential issuance refused: {exc}") from exc
        problems: set[str] = set()
        if payload.get("sub") != data.get("config_id"):
            problems.add("sub")
        if payload.get("server_id") != self.server_id or data.get("server_id") != self.server_id:
            problems.add("server_id")
        chute_id = payload.get("chute_id")
        if not isinstance(chute_id, str) or not chute_id:
            problems.add("chute_id")
        elif "chute_id" in data and data.get("chute_id") != chute_id:
            problems.add("chute_id")
        user_id = payload.get("user_id")
        if not isinstance(user_id, str) or not user_id:
            problems.add("user_id")
        job_id = payload.get("job_id")
        if job_id is not None and (not isinstance(job_id, str) or not job_id):
            problems.add("job_id")
        if self.config.compute_type == "gpu" and data.get("job_id") != job_id:
            problems.add("job_id")
        if problems:
            raise RuntimeError(
                "workload credential issuance refused: launch token does not match this deploy: "
                + ", ".join(sorted(problems))
            )
        for field in ("enrollment_generation", "placement_generation"):
            if payload.get(field) != data.get(field):
                raise RuntimeError(f"Signed launch does not match {field}")
        from chutes_guest_common.native_runtime import validate_runtime_policy
        if not isinstance(payload.get("runtime_policy_sha256"), str) or not re.fullmatch(r"[a-f0-9]{64}", payload["runtime_policy_sha256"]):
            raise RuntimeError("Native launch is missing its signed runtime policy digest")
        runtime_policy = validate_runtime_policy(payload.get("runtime_policy"), payload.get("runtime_policy_sha256"))
        if payload.get("custody_context") != data.get("custody"):
            raise RuntimeError("custody descriptor differs from signed launch")
        if not isinstance(data.get("operation_id"), str) or not data["operation_id"]:
            raise RuntimeError("Native placement requires its durable operation identity")
        isolated_netuid = self._signed_isolation(payload)
        container_root = self._signed_container_root(payload, data)
        dispatch = self._signed_dispatch(payload, data)
        self._require_process_limit(runtime_policy, dispatch)
        endpoint = endpoint_isolation.signed_endpoint_isolation(
            payload, data, compute_type=self.config.compute_type
        )
        if endpoint is not None:
            dispatch[endpoint_isolation.ENDPOINT_ISOLATION_CLAIM] = endpoint
        # The signed storage mode is required on a CPU agent; a GPU agent ignores
        # it (the validator signs member mode only for a CPU launch).
        if self.config.compute_type == "gpu":
            storage_mode, member = "chutefs_default", None
        else:
            storage_mode, member = member_volume.signed_storage(payload)
        # The chute's declared models (a GPU chute's), checked before the container starts.
        try:
            models = model_check.signed_models(payload)
        except model_check.ModelCheckRefused as exc:
            raise RuntimeError(f"workload credential issuance refused: {exc}") from None
        return {
            **dispatch,
            "config_id": payload["sub"],
            "server_id": self.server_id,
            "enrollment_generation": payload.get("enrollment_generation"),
            "placement_generation": payload.get("placement_generation"),
            "operation_id": data["operation_id"],
            "runtime_policy": runtime_policy,
            "runtime_policy_sha256": payload.get("runtime_policy_sha256"),
            "placement_binding": self._gpu_owner_binding(data["config_id"]),
            "egress_policy": payload.get("egress_policy"),
            "custody": payload.get("custody_context"),
            "code_sha256": payload.get("code_sha256"),
            "container_manifest_digest": payload.get("container_manifest_digest"),
            "ssh_enabled": payload.get("ssh_enabled", False),
            "owner_ssh_public_key": payload.get("owner_ssh_public_key"),
            "user_id": user_id,
            "chute_id": chute_id,
            "job_id": job_id,
            "launch_token_sha256": hashlib.sha256(token.encode("utf-8")).hexdigest(),
            "isolated_netuid": isolated_netuid,
            "container_root": container_root,
            "storage_mode": storage_mode,
            "member_volume": member,
            "models": models,
        }

    @staticmethod
    def _signed_isolation(payload: dict):
        """The signed ``isolated_netuid``: None when absent, else an int 1..65535 on a launch whose
        signed egress is fully restricted; anything else raises before any pull."""
        value = payload.get(workload_credentials.ISOLATED_NETUID_CLAIM)
        if value is None:
            return None
        policy = payload.get("egress_policy")
        if (
            type(value) is not int
            or not 1 <= value <= 65535
            or not isinstance(policy, dict)
            or policy.get("allow_external_egress") is not False
            or payload.get("egress") is not False
        ):
            raise RuntimeError(
                "workload credential issuance refused: an isolated launch must be well-formed "
                "and restricted"
            )
        return value

    def _signed_container_root(self, payload: dict, data: dict) -> bool:
        """The signed ``container_root`` claim (absent: False; a body copy must equal it). True is accepted
        only for a customer's signed job, on an image that is what the compute type says, and never in a
        guest booted for an official chute or on an official launch. Raises before any pull."""
        name = workload_identity.CONTAINER_ROOT_CLAIM
        value = payload.get(name, False)
        if type(value) is not bool:
            raise RuntimeError(
                "workload credential issuance refused: the signed container_root claim must be "
                "a boolean"
            )
        if name in data and data[name] is not value:
            raise RuntimeError(
                "workload credential issuance refused: deploy body differs from the signed launch: "
                "container_root"
            )
        if value and (
            self._prod_compat_grant() is not None
            or payload.get(prod_compat.PROD_COMPAT_CLAIM) not in (None, False)
        ):
            raise RuntimeError(
                "workload credential issuance refused: an official chute never runs as the "
                "container's root"
            )
        if value:
            try:
                workload_identity.require_measured_compute_type(self.config.compute_type)
            except RuntimeError as exc:
                raise RuntimeError(f"workload credential issuance refused: {exc}") from None
        job_id = payload.get("job_id")
        if value and (not isinstance(job_id, str) or not job_id):
            raise RuntimeError(
                "workload credential issuance refused: container root requires a signed job"
            )
        return value

    def _signed_dispatch(self, payload: dict, data: dict) -> dict:
        """Validate the eight signed dispatch claims and require the deploy body, and any baked validator
        identity, to match them. Returns the signed values (plus ``image_encryption`` when present);
        raises before any pull."""
        malformed: list[str] = []
        validator_ss58 = payload.get("validator_ss58")
        if not isinstance(validator_ss58, str) or not validator_ss58:
            malformed.append("validator_ss58")
        registry = payload.get("registry")
        if not isinstance(registry, str) or not registry:
            malformed.append("registry")
        registry_insecure = payload.get("registry_insecure")
        if not isinstance(registry_insecure, bool):
            malformed.append("registry_insecure")
        repository = payload.get("container_repository")
        if (
            not isinstance(repository, str)
            or not repository
            or repository != repository.lower()
        ):
            malformed.append("container_repository")
        digest = payload.get("container_manifest_digest")
        if not isinstance(
            digest, str
        ) or not workload_credentials.MANIFEST_DIGEST_PATTERN.fullmatch(digest):
            malformed.append("container_manifest_digest")
        ref_str = payload.get("ref_str")
        if not isinstance(ref_str, str) or not re.fullmatch(
            workload_credentials.REF_STR_PATTERN, ref_str
        ):
            malformed.append("ref_str")
        ports = payload.get("ports")
        if (
            not isinstance(ports, dict)
            or not {"primary", "logging"} <= set(ports)
            or not set(ports) <= {"primary", "logging", "attestation"}
            or any(
                type(value) is not int or not 1 <= value <= 65535
                for value in ports.values()
            )
        ):
            malformed.append("ports")
        job_ports = payload.get("job_ports")
        if not isinstance(job_ports, list) or any(
            not isinstance(entry, dict)
            or set(entry) != {"port", "proto"}
            or type(entry["port"]) is not int
            or not isinstance(entry["proto"], str)
            for entry in job_ports
        ):
            malformed.append("job_ports")
        if malformed:
            raise RuntimeError(
                "workload credential issuance refused: launch token dispatch claims are missing "
                "or malformed: " + ", ".join(malformed)
            )
        missing = object()
        mismatches: list[str] = []
        if data.get("validator", missing) != validator_ss58:
            mismatches.append("validator_ss58")
        if data.get("registry", missing) != registry:
            mismatches.append("registry")
        body_insecure = data.get("registry_insecure", missing)
        if (
            not isinstance(body_insecure, bool)
            or body_insecure is not registry_insecure
        ):
            mismatches.append("registry_insecure")
        image = data.get("image", missing)
        if not isinstance(image, str) or _image_repository(image) != repository:
            mismatches.append("container_repository")
        if data.get("image_digest", missing) != digest:
            mismatches.append("container_manifest_digest")
        if data.get("ref_str", missing) != ref_str:
            mismatches.append("ref_str")
        if data.get("ports", missing) != ports:
            mismatches.append("ports")
        if data.get("job_ports", missing) != job_ports:
            mismatches.append("job_ports")
        if data.get("tee", missing) is not True:
            mismatches.append("tee")
        if mismatches:
            raise RuntimeError(
                "workload credential issuance refused: deploy body differs from the signed launch: "
                + ", ".join(mismatches)
            )
        # Prod-compat (a granted boot and a signed prod dispatch, or neither): the signed validator
        # is the granted prod validator instead of the baked vms one; the registry is the measured
        # vms registry, and the signed code hash and models are the boot claims'.
        try:
            compat = prod_compat.signed_prod_dispatch(
                payload,
                data,
                self._prod_compat_grant(),
                measured_registry=getattr(self.config, "validator_registry", None) or "",
            )
        except prod_compat.ProdCompatError as exc:
            raise RuntimeError(f"workload credential issuance refused: {exc}") from None
        if compat is not None:
            return {
                "validator_ss58": validator_ss58,
                "registry": registry,
                "registry_insecure": registry_insecure,
                "container_repository": repository,
                "container_manifest_digest": digest,
                "ref_str": ref_str,
                "ports": dict(ports),
                "job_ports": [dict(entry) for entry in job_ports],
                **compat,
            }
        baked_ss58 = getattr(self.config, "validator_ss58", None)
        if baked_ss58 and baked_ss58 != validator_ss58:
            raise RuntimeError(
                "workload credential issuance refused: signed validator_ss58 differs from the "
                "measured validator identity"
            )
        baked_registry = getattr(self.config, "validator_registry", None)
        if baked_registry and baked_registry != registry:
            raise RuntimeError(
                "workload credential issuance refused: signed registry differs from the measured "
                "validator registry"
            )
        encryption = signed_image_encryption(payload, data)
        signed = {
            "validator_ss58": validator_ss58,
            "registry": registry,
            "registry_insecure": registry_insecure,
            "container_repository": repository,
            "container_manifest_digest": digest,
            "ref_str": ref_str,
            "ports": dict(ports),
            "job_ports": [dict(entry) for entry in job_ports],
        }
        if encryption is not None:
            signed["image_encryption"] = encryption
        return signed

    def _image_key_wait_seconds(self) -> int:
        """The measured key wait (``CHUTES_IMAGE_KEY_WAIT_SECONDS``, 60..7200, default 1800)."""
        from chutes_agent.image_keys import (
            WAIT_SECONDS_DEFAULT,
            WAIT_SECONDS_MAX,
            WAIT_SECONDS_MIN,
        )

        value = getattr(self.config, "image_key_wait_seconds", WAIT_SECONDS_DEFAULT)
        if type(value) is not int or not WAIT_SECONDS_MIN <= value <= WAIT_SECONDS_MAX:
            raise RuntimeError("the measured image key wait is out of its bounds")
        return value

    def _gpu_owner_binding(self, config_id):
        if not _is_workload_claims(self._gpu_claims):
            return None
        from chutes_guest_services.providers.base import compute_cert_pubkey_hash
        claims = self._gpu_claims
        return {"server_id": self.server_id, "config_id": config_id,
                "lease_id": claims["lease_id"], "lease_generation": claims["lease_generation"],
                "host_boot_generation": claims["host_boot_generation"],
                "process_incarnation": claims["process_incarnation"],
                "cert_spki_sha256": compute_cert_pubkey_hash(self.config.cert_path)}

    @staticmethod
    def _require_process_limit(runtime_policy: dict, dispatch: dict) -> None:
        """The kernel's own maximum of processes is an official chute's only."""
        from chutes_guest_common.native_runtime import PIDS_LIMIT

        if runtime_policy["runtime"]["pids_limit"] != PIDS_LIMIT and not dispatch.get(
            prod_compat.PROD_COMPAT_CLAIM
        ):
            raise RuntimeError("only an official chute's launch raises the process limit")

    # --- prod-compat (``chutes_agent.prod_compat``) ------------------------------------------

    PROD_COMPAT_ROOT = Path("/run/chutes-agent/prod-compat")

    def _resolve_prod_compat(self) -> Optional["prod_compat.ProdCompatGrant"]:
        """The boot's prod-compat grant from the verified per-workload claims; a TD whose signed
        claims ask for prod-compat that this image does not admit refuses to start."""

        if not _is_workload_claims(self._gpu_claims):
            return None
        try:
            return prod_compat.resolve_prod_compat(
                self._gpu_claims, self.config.prod_compat_validator_ss58s
            )
        except prod_compat.ProdCompatError as exc:
            raise RuntimeError(f"prod-compat boot refused: {exc}") from None

    def _prod_compat_grant(self) -> Optional["prod_compat.ProdCompatGrant"]:
        return getattr(self, "_prod_compat", None)

    def _prod_compat_root(self) -> Path:
        return Path(getattr(self, "prod_compat_root", None) or self.PROD_COMPAT_ROOT)

    async def start_prod_compat(self) -> bool:
        """At boot, before the control channel: the compat identity, the boot NAT table and the
        external surface prod registers the TD through. False (nothing started) unless granted."""

        grant = self._prod_compat_grant()
        if grant is None:
            return False
        if getattr(self, "_prod_compat_boot", None) is not None:
            return True
        from chutes_guest_services.providers.base import compute_cert_pubkey_hash

        from chutes_agent import prod_compat_net

        claims = self._gpu_claims
        ports = self.config.external_ports or {}
        reserved = {compute_cert_pubkey_hash(self.config.cert_path)}
        identity, paths = await asyncio.to_thread(
            prod_compat.load_or_generate_identity,
            self._prod_compat_root() / "identity",
            reserved_spki_sha256s=reserved,
        )
        switches = claims.get("expected_guest_nvswitch_slots") or []
        settings = prod_compat.CompatSettings(
            identity=identity,
            allowed_validator_ss58=grant.prod_validator_ss58,
            assigned_gpu_uuids=tuple(claims["gpu_uuids"]),
            reserved_spki_sha256s=frozenset(reserved),
            evidence_name=self.server_id,
            external_host=self.config.external_host or "",
            attestation_port=ports.get("attestation"),
            nvswitch_count=len(switches),
        )
        service = prod_compat.CompatService(
            settings,
            prod_compat.default_backends(
                settings,
                paths,
                multi_gpu_mode="protected-pcie" if switches else "none",
            ),
        )
        await prod_compat_net.install_boot_nat(_run)
        try:
            external = await prod_compat.start_site(
                prod_compat.build_external_app(grant, service),
                "0.0.0.0",
                prod_compat_net.EXTERNAL_SURFACE_PORT,
                prod_compat.server_ssl_context(paths),
            )
        except BaseException:
            await prod_compat_net.remove_boot_nat(_run)
            raise
        self._prod_compat_boot = {"service": service, "paths": paths, "external": external}
        logger.info(
            f"prod-compat external surface serving on {prod_compat_net.EXTERNAL_SURFACE_PORT} "
            f"(compat spki={identity.spki_sha256[:16]}...)"
        )
        return True

    async def stop_prod_compat(self) -> None:
        boot = getattr(self, "_prod_compat_boot", None)
        if boot is None:
            return
        from chutes_agent import prod_compat_net

        self._prod_compat_boot = None
        try:
            await boot["external"].cleanup()
        finally:
            await prod_compat_net.remove_boot_nat(_run)

    def _require_prod_compat_boot(self) -> dict:
        boot = getattr(self, "_prod_compat_boot", None)
        if boot is None:
            raise RuntimeError("the prod-compat surface did not start on this boot")
        return boot

    def _views(self) -> dict:
        """config_id -> the placement's loaded model images (``model_images.ModelView``)."""
        views = getattr(self, "_model_views", None)
        if views is None:
            views = self._model_views = {}
        return views

    def _declared_models(self, launch: dict) -> list:
        """The models this placement must load and check: a prod-compat placement's are the boot
        claims' (the signed dispatch had to repeat them exactly), a native launch's its signed
        ``models`` claim (empty: none declared)."""
        if launch.get(prod_compat.PROD_COMPAT_CLAIM):
            grant = self._prod_compat_grant()
            if grant is None:
                raise RuntimeError("prod-compat is not granted on this boot")
            return grant.models_list()
        return list(launch.get("models") or [])

    async def _load_models(self, config_id: str, launch: dict):
        """Before ``podman create``: load (or fill, then load) every declared model as a dm-verity
        model image, mount it read-only and check it (``model_images.load_models``), each under a
        capability from the lease kind's validator route (prod-compat: ``/storage/prod_chute``;
        native: ``/storage/gpu_lease``). None when the launch declares no model; any failure raises
        before the container exists."""
        models = self._declared_models(launch)
        if not models:
            return None
        from chutes_agent import model_images

        claims = self._gpu_claims
        if not _is_workload_claims(claims):
            raise RuntimeError("a launch that declares models runs only on a GPU workload TD")
        resource = self._runtime.get(config_id)
        if resource is None:
            raise RuntimeError("the placement's runtime resources are not prepared")
        # The lease is the signed boot claims' (the launch token names none; the deploy body's
        # lease id was checked against the claims); the route is the lease kind's own.
        source = model_images.CapabilitySource(
            model_images.ValidatorClient.from_config(self.config),
            claims["lease_id"],
            path=(
                model_images.PROD_CAPABILITY_PATH
                if launch.get(prod_compat.PROD_COMPAT_CLAIM)
                else model_images.GPU_LEASE_CAPABILITY_PATH
            ),
        )
        root = await asyncio.to_thread(resource.model_scratch)
        try:
            view = await model_images.load_models(
                config_id=config_id,
                models=models,
                root=root,
                run=_run,
                source=source,
                max_bytes=int(resource.policy["scratch"]["cache_bytes"]),
            )
        except model_images.ModelImageError as exc:
            raise RuntimeError(f"model load refused: {exc}") from None
        except model_check.ModelCheckRefused as exc:
            raise RuntimeError(f"model check refused: {exc}") from None
        self._views()[config_id] = view
        await asyncio.to_thread(
            view.prepare_cache, resource.root / "cache", resource.workload_identity.owner()
        )
        return view

    async def _teardown_models(self, config_id: str, resource=None) -> bool:
        """Unmount, close and detach the placement's model images (also one a lost agent left);
        never raises."""
        view = self._views().pop(config_id, None)
        complete = True
        try:
            if view is not None:
                complete = await view.teardown()
            if resource is not None:
                from chutes_agent import model_images

                complete &= await model_images.teardown_abandoned(
                    resource.root / "models", _run
                )
        except Exception as exc:  # noqa: BLE001
            logger.error(f"model images of {config_id} did not tear down: {type(exc).__name__}")
            return False
        if not complete:
            logger.error(f"model images of {config_id} remain attached")
        return complete

    def _workload_model_env(self, config_id: str, launch: dict) -> dict:
        """The chute's code hash (signed) and, with models loaded, their manifests and offline
        Hugging Face; never a Hugging Face token."""
        env = {}
        code_sha256 = launch.get("code_sha256")
        if isinstance(code_sha256, str) and re.fullmatch(r"[0-9a-f]{64}", code_sha256):
            env["CHUTES_CODE_SHA256"] = code_sha256
        elif launch.get(prod_compat.PROD_COMPAT_CLAIM):
            raise RuntimeError("a prod-compat launch signs its code_sha256")
        view = self._views().get(config_id)
        if view is not None:
            env.update(view.env())
        elif self._declared_models(launch):
            raise RuntimeError("the declared models were not loaded and checked")
        return env

    async def _start_prod_compat_placement(
        self, config_id: str, launch: dict, relay, *, measured_cert_pem: bytes,
        workload_cert_pem: bytes,
    ) -> None:
        """Bind the placement and start its workload surface and egress relay; any failure stops
        what started and raises."""

        from chutes_agent import prod_compat_net

        boot = self._require_prod_compat_boot()
        service = boot["service"]
        reserved = frozenset(
            prod_compat.spki_sha256(x509.load_pem_x509_certificate(pem))
            for pem in (measured_cert_pem, workload_cert_pem)
        )
        service.bind_placement(
            prod_compat.Placement(
                deployment_id=launch[prod_compat.PROD_LAUNCH_CONFIG_ID_CLAIM],
                container_address=relay.container_address,
                reserved_spki_sha256s=reserved,
            )
        )
        sites: dict = {}
        self._prod_compat_sites[config_id] = sites
        try:
            sites["workload"] = await prod_compat.start_site(
                prod_compat.build_workload_app(launch, service),
                "0.0.0.0",
                prod_compat_net.WORKLOAD_SURFACE_PORT,
                prod_compat.server_ssl_context(boot["paths"]),
            )
            egress = prod_compat_net.EgressRelay(
                self.config.prod_compat_egress_hosts, relay.container_address
            )
            await egress.start("0.0.0.0", prod_compat_net.EGRESS_RELAY_PORT)
            sites["egress"] = egress
        except BaseException:
            await self._stop_prod_compat_placement(config_id)
            raise

    async def _stop_prod_compat_placement(self, config_id: str) -> None:
        """Best effort, never raises: stop the placement's compat listeners and unbind it."""

        sites = getattr(self, "_prod_compat_sites", {}).pop(config_id, None) or {}
        for name in ("egress", "workload"):
            site = sites.get(name)
            if site is None:
                continue
            try:
                await (site.close() if name == "egress" else site.cleanup())
            except Exception as exc:  # noqa: BLE001
                logger.error(f"prod-compat {name} listener of {config_id} did not stop: {exc}")
        boot = getattr(self, "_prod_compat_boot", None)
        if boot is not None:
            boot["service"].unbind_placement()

    def _issue_workload_credential(
        self,
        config_id: str,
        launch: dict,
        *,
        container_repository: str,
        container_manifest_digest: str,
    ) -> tuple[bytes, bytes, Path, bytes, bytes]:
        """Mint the placement's leaf pair from the boot key: W for the container (its key passes through a
        0600 env-file) and G for the relay and ingress gate (its key never enters the container).

        Returns (W cert PEM, issuer PEM, W key env-file, G cert PEM, G key PEM).
        """

        try:
            with open(self.config.cert_path, "rb") as cert_fp:
                issuer_cert_pem = cert_fp.read()
            with open(self.config.key_path, "rb") as key_fp:
                issuer_key_pem = key_fp.read()
        except OSError as exc:
            raise RuntimeError(
                "workload credential issuance refused: attested cert/key unreadable "
                f"({self.config.cert_path}, {self.config.key_path}): {exc}"
            ) from exc
        try:
            issuer_certificate = x509.load_pem_x509_certificate(issuer_cert_pem)
        except ValueError as exc:
            raise RuntimeError(
                "workload credential issuance refused: attested certificate is not PEM"
            ) from exc
        issuer_spki = workload_credentials.spki_sha256(issuer_certificate)
        lease_id = None
        lease_generation = None
        if self._gpu_claims is not None and _is_workload_claims(self._gpu_claims):
            lease_id = self._gpu_claims["lease_id"]
            lease_generation = int(self._gpu_claims["lease_generation"])
        # Model-B CPU guests bind their launch reservation's process incarnation, which the validator
        # derives too; GPU per-workload guests bind the lease lineage instead.
        process_incarnation = (
            self.config.process_incarnation
            if self.config.compute_type != "gpu"
            else None
        )
        directory = self.config.workload_delegation_dir
        now = datetime.now(timezone.utc)
        try:
            serial, _measured_serial = workload_credentials.next_delegation_pair(
                directory, issuer_spki
            )
            claims = workload_credentials.parse_claims_document(
                {
                    "config_id": config_id,
                    "chute_id": launch["chute_id"],
                    "user_id": launch["user_id"],
                    "job_id": launch["job_id"],
                    "server_id": self.server_id,
                    "container_repository": container_repository,
                    "container_manifest_digest": container_manifest_digest,
                    "launch_token_sha256": launch["launch_token_sha256"],
                    "issuer_spki_sha256": issuer_spki,
                    "delegation_serial": serial,
                    "lease_id": lease_id,
                    "lease_generation": lease_generation,
                    "process_incarnation": process_incarnation,
                    "issued_at": workload_credentials.rfc3339_utc(now),
                }
            )
            credential, measured = workload_credentials.issue_measured_pair(
                issuer_cert_pem=issuer_cert_pem,
                issuer_key_pem=issuer_key_pem,
                claims=claims,
                now=now,
            )
            workload_credentials.record_delegation(
                directory,
                config_id,
                serial=serial,
                spki_sha256=credential.spki_sha256,
                claims_sha256=credential.claims_sha256,
                issued_at=claims.issued_at,
            )
            key_env_file = workload_credentials.write_key_env_file(
                directory, config_id, credential.key_pem
            )
        except (workload_credentials.CredentialIssuanceError, OSError) as exc:
            raise RuntimeError(f"workload credential issuance refused: {exc}") from exc
        finally:
            del issuer_key_pem
        logger.info(
            f"issued the measured leaf pair for {config_id}: container serial={serial} "
            f"spki={credential.spki_sha256[:16]}..., measured serial={serial + 1} "
            f"spki={measured.spki_sha256[:16]}..."
        )
        return (
            credential.cert_pem,
            credential.issuer_pem,
            key_env_file,
            measured.cert_pem,
            measured.key_pem,
        )

    def _load_gpu_runtime_binding(self) -> None:
        # The signed envelope's schema selects the lineage; any other schema fails closed.
        try:
            document = json.loads(
                Path(self.config.gpu_verified_state_path).read_text("ascii")
            )
            workload = (
                isinstance(document, dict)
                and document.get("schema") == SIGNED_WORKLOAD_CLAIMS_SCHEMA
            )
            envelope = (
                parse_exact_signed_workload_gpu_claims(document)
                if workload
                else parse_exact_signed_gpu_claims(document)
            )
            readiness = json.loads(
                Path(self.config.gpu_device_readiness_path).read_text("ascii")
            )
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            raise RuntimeError(
                "GPU platform runner requires verified reservation and CDI readiness"
            ) from exc
        claims = envelope.claims.model_dump(
            mode="json", exclude_none=True, by_alias=True
        )
        if claims["management_mode"] != "platform" or not isinstance(readiness, dict):
            raise RuntimeError(
                "GPU platform runner state differs from the signed assigned-only reservation"
            )
        common_readiness_keys = {
            "schema",
            "version",
            "gpu_bdfs",
            "gpu_uuids",
            "qualified_cdi_devices",
            "topology_fingerprint",
            "boot_nonce_sha256",
        }
        if workload:
            expected_readiness_keys = common_readiness_keys | {
                "lease_id",
                "lease_generation",
            }
            readiness_lineage_matches = (
                readiness.get("lease_id") == claims["lease_id"]
                and readiness.get("lease_generation") == claims["lease_generation"]
            )
        else:
            expected_readiness_keys = common_readiness_keys | {"reservation_id"}
            readiness_lineage_matches = (
                readiness.get("reservation_id") == claims["reservation_id"]
            )
        boot_nonce_digest = readiness.get("boot_nonce_sha256")
        qualified = readiness.get("qualified_cdi_devices")
        expected_qualified = [f"nvidia.com/gpu={uuid}" for uuid in claims["gpu_uuids"]]
        if (
            set(readiness) != expected_readiness_keys
            or readiness.get("schema") != DEVICE_READINESS_SCHEMA
            or type(readiness.get("version")) is not int
            or readiness.get("version") != DEVICE_READINESS_VERSION
            or not isinstance(boot_nonce_digest, str)
            or _SHA256_HEX.fullmatch(boot_nonce_digest) is None
            or not readiness_lineage_matches
            or readiness.get("gpu_bdfs") != claims["gpu_bdfs"]
            or readiness.get("gpu_uuids") != claims["gpu_uuids"]
            or readiness.get("topology_fingerprint") != claims["topology_fingerprint"]
            or qualified != expected_qualified
            or any(name.endswith("=all") for name in expected_qualified)
        ):
            raise RuntimeError(
                "GPU platform runner state differs from the signed assigned-only reservation"
            )
        self._gpu_claims = claims
        self._gpu_cdi_devices = expected_qualified
        binding_path = Path(self.config.gpu_workload_binding_path)
        if binding_path.exists():
            try:
                binding = json.loads(binding_path.read_text("ascii"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise RuntimeError("GPU workload binding is unreadable") from exc
            if workload:
                binding_lineage_matches = (
                    isinstance(binding, dict)
                    and set(binding)
                    == {
                        "schema",
                        "version",
                        "config_id",
                        "lease_id",
                        "lease_generation",
                    }
                    and binding.get("version") == WORKLOAD_BINDING_VERSION_V2
                    and binding.get("lease_id") == claims["lease_id"]
                    and binding.get("lease_generation") == claims["lease_generation"]
                )
            else:
                binding_lineage_matches = (
                    isinstance(binding, dict)
                    and set(binding)
                    == {"schema", "version", "config_id", "reservation_id"}
                    and binding.get("version") == WORKLOAD_BINDING_VERSION_V1
                    and binding.get("reservation_id") == claims["reservation_id"]
                )
            if (
                not binding_lineage_matches
                or binding.get("schema") != WORKLOAD_BINDING_SCHEMA
                or not isinstance(binding.get("config_id"), str)
                or not binding["config_id"]
            ):
                raise RuntimeError("GPU workload binding is not canonical")
            self._gpu_bound_config_id = binding["config_id"]

    def _validate_gpu_deploy(self, data: dict) -> None:
        claims = self._gpu_claims
        if claims is None:
            return
        workload = _is_workload_claims(claims)
        # Per-workload claims nest the workload identity; a deploy naming the other lineage's keys fails.
        identity = claims.get("workload_identity", {}) if workload else claims
        if workload:
            lineage_matches = (
                data.get("lease_id") == claims.get("lease_id")
                and data.get("lease_generation") == claims.get("lease_generation")
                and data.get("reservation_id") is None
                and data.get("gpu_launch_reservation_id") is None
            )
        else:
            lineage_matches = (
                data.get("reservation_id") == claims.get("reservation_id")
                and data.get("gpu_launch_reservation_id")
                == claims.get("reservation_id")
                and data.get("lease_id") is None
                and data.get("lease_generation") is None
            )
        config_id = data.get("config_id")
        image = data.get("image")
        pinned = data.get("image_digest")
        if (
            not isinstance(config_id, str)
            or not config_id
            or (
                self._gpu_bound_config_id is not None
                and self._gpu_bound_config_id != config_id
            )
            or data.get("chute_id") != identity.get("chute_id")
            or data.get("job_id") != identity.get("job_id")
            or data.get("server_id") != claims.get("server_id")
            or not lineage_matches
            or not isinstance(image, str)
            or not isinstance(pinned, str)
            or pinned != identity.get("container_manifest_digest")
            or not data.get("tee")
            or data.get("env_type") in {"graval", "non-tee"}
        ):
            raise RuntimeError(
                "GPU platform deploy differs from its sole signed workload binding"
            )
        repository = image.split("@", 1)[0].rsplit(":", 1)[0].lower()
        if not workload:
            # V1 claims pin a registry-relative repository; workload claims pin the exact one.
            first = repository.split("/")[0]
            if "/" in repository and ("." in first or ":" in first):
                repository = repository.split("/", 1)[1]
        if repository != identity.get("container_repository"):
            raise RuntimeError(
                "GPU platform container repository differs from signed claims"
            )

    def _persist_gpu_binding(self, config_id: str) -> None:
        if self._gpu_claims is None:
            return
        if _is_workload_claims(self._gpu_claims):
            binding = {
                "schema": WORKLOAD_BINDING_SCHEMA,
                "version": WORKLOAD_BINDING_VERSION_V2,
                "config_id": config_id,
                "lease_id": self._gpu_claims["lease_id"],
                "lease_generation": self._gpu_claims["lease_generation"],
            }
        else:
            binding = {
                "schema": WORKLOAD_BINDING_SCHEMA,
                "version": WORKLOAD_BINDING_VERSION_V1,
                "config_id": config_id,
                "reservation_id": self._gpu_claims["reservation_id"],
            }
        path = Path(self.config.gpu_workload_binding_path)
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        descriptor, temporary = tempfile.mkstemp(prefix=".workload.", dir=path.parent)
        try:
            os.fchmod(descriptor, 0o600)
            with os.fdopen(descriptor, "w", encoding="ascii") as handle:
                json.dump(
                    binding,
                    handle,
                    ensure_ascii=True,
                    allow_nan=False,
                    separators=(",", ":"),
                    sort_keys=True,
                )
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        finally:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass
        self._gpu_bound_config_id = config_id

    def _gpu_podman_device_args(self) -> list[str]:
        arguments: list[str] = []
        for qualified_device in self._gpu_cdi_devices:
            if not qualified_device.startswith(
                "nvidia.com/gpu=GPU-"
            ) or qualified_device.endswith("=all"):
                raise RuntimeError(
                    "GPU platform runner received a non-assigned CDI device"
                )
            arguments.extend(["--device", qualified_device])
        return arguments

    def _full_image_ref(self, image: str, registry: Optional[str] = None) -> str:
        """Prepend the registry host (validator-delivered, else agent-configured) unless the image
        reference already includes one."""
        first = image.split("/")[0]
        if "/" in image and ("." in first or ":" in first):
            return image
        host = (registry or self.config.registry or "").strip().rstrip("/")
        return f"{host}/{image}" if host else image

    async def _ensure_login(self, registry: Optional[str] = None) -> None:
        host = (registry or self.config.registry or "").strip().rstrip("/")
        if host and self.config.registry_user and self.config.registry_token:
            rc, _out, err = await _run(
                [
                    self.podman,
                    "login",
                    host,
                    "-u",
                    self.config.registry_user,
                    "--password-stdin",
                ],
                input_bytes=self.config.registry_token.encode(),
            )
            if rc != 0:
                raise RuntimeError(f"podman login failed: {err.strip()}")

    async def _resolve_digest(self, ref: str) -> str:
        """The just-pulled image's digest-pinned reference, so verification and run use the same bytes."""
        rc, out, err = await _run(
            [
                self.podman,
                "image",
                "inspect",
                "--format",
                "{{index .RepoDigests 0}}",
                ref,
            ]
        )
        digest_ref = out.strip()
        if rc != 0 or "@sha256:" not in digest_ref:
            raise RuntimeError(
                f"could not resolve image digest for {ref}: {(err or out).strip()}"
            )
        return digest_ref

    async def _cosign_verify(self, ref: str, insecure: bool = False) -> None:
        """Verify the image signature with the baked cosign key; any failure aborts the deploy.
        ``insecure`` passes --allow-insecure-registry (the localhost proxy, or an insecure registry)."""
        if not self.config.cosign_pubkey_path:
            raise RuntimeError(
                "cosign public key not configured; refusing to run an unverified chute image"
            )
        cosign = shutil.which("cosign")
        if not cosign:
            raise RuntimeError(
                "cosign is required for image verification but is not installed"
            )
        args = [
            cosign,
            "verify",
            "--key",
            self.config.cosign_pubkey_path,
            "--insecure-ignore-tlog=true",
        ]
        if insecure:
            args.append("--allow-insecure-registry")
        args.append(ref)
        rc, _out, err = await _run(args)
        if rc != 0:
            raise RuntimeError(f"cosign verification failed for {ref}: {err.strip()}")

    def _chute_cache_dir(self, config_id: str) -> str:
        """The per-workload cache directory on the encrypted scratch. Raises, creating nothing, unless the
        scratch is mounted and holds the cache root, so model weights never land on the root overlay."""
        if not isinstance(config_id, str) or not _CONFIG_ID_PATTERN.fullmatch(
            config_id
        ):
            raise RuntimeError("deploy config_id must be a single path component")
        scratch = self.config.chute_scratch_mount_path
        cache_root = self.config.chute_cache_root
        if not _scratch_is_mounted(scratch):
            raise RuntimeError(
                f"refusing to deploy: the encrypted chute scratch is not mounted at {scratch} "
                "(chutes-scratch.service must open it before a chute can cache models)"
            )
        scratch_real = os.path.realpath(scratch)
        root_real = os.path.realpath(cache_root)
        if os.path.commonpath([scratch_real, root_real]) != scratch_real:
            raise RuntimeError(
                f"refusing to deploy: chute cache root {cache_root} is outside the encrypted "
                f"scratch {scratch}"
            )
        return os.path.join(root_real, config_id)

    def _discard_chute_cache(self, config_id: str) -> None:
        """Remove the per-workload cache after teardown; a missing directory is not an error."""
        if not isinstance(config_id, str) or not _CONFIG_ID_PATTERN.fullmatch(
            config_id
        ):
            return
        cache_dir = os.path.join(
            os.path.realpath(self.config.chute_cache_root), config_id
        )
        shutil.rmtree(cache_dir, ignore_errors=True)

    async def _external_host(self) -> str:
        # Only a verified Model-A enrollment reads its external IP from GCE metadata; every other guest
        # advertises CHUTES_EXTERNAL_HOST.
        if getattr(self.config, "model_a_enrolled", False):
            ip = _gcp_metadata(
                "instance/network-interfaces/0/access-configs/0/external-ip"
            )
            if ip:
                return ip
        return self.config.external_host or ""

    async def deploy(self, data: dict) -> dict:
        async with self._deploy_lock:
            self._verified_launch_identity(data)
            if self._lifecycle is not None:
                live = await self._running_status_locked()
                if any(value != f"chute-{data['config_id']}" for value in live["all_containers"]):
                    raise RuntimeError("Another runtime workload remains on this guest")
                started = self._lifecycle.begin(data)
                if not started and data["config_id"] in live["containers"]:
                    return await self._deployment_ack(data["config_id"])
            self._validate_gpu_deploy(data)
            container = f"chute-{data['config_id']}"
            if (
                self._gpu_claims is not None
                and self._gpu_bound_config_id == data["config_id"]
            ):
                rc, out, _err = await _run(
                    [
                        self.podman,
                        "inspect",
                        "--format",
                        "{{.State.Running}}",
                        container,
                    ]
                )
                if rc == 0 and out.strip().lower() == "true":
                    self._containers[data["config_id"]] = container
                    return await self._deployment_ack(data["config_id"])
            if self._gpu_claims is not None:
                self._persist_gpu_binding(data["config_id"])
            return await self._deploy_one(data)

    async def _deploy_one(self, data: dict) -> dict:
        config_id = data["config_id"]
        # No encrypted scratch, no deploy.
        self._chute_cache_dir(config_id)
        # Verify the launch token before anything else happens for this placement.
        launch = self._verified_launch_identity(data)
        from chutes_agent.runtime_resources import RuntimeResources
        await self._garbage_collect_managed_images()
        resource = RuntimeResources(launch, self.config.chute_scratch_mount_path)
        self._runtime[config_id] = resource
        await asyncio.to_thread(resource.prepare)
        # Validate the signed job ports, then require the live base ingress policy and the overlay
        # address before fencing; any failure raises and the validator fails the launch.
        job_ports = ingress_policy.normalize_job_ports(
            launch["job_ports"], ingress_policy.reserved_ports(launch)
        )
        # A previous workload's bridge and owner-store dirs never outlive it.
        keep = {config_id, *self._containers}
        stale = _remove_stale_bridge_dirs(JOBSSH_BRIDGE_ROOT, keep)
        stale += _remove_stale_bridge_dirs(self.config.owner_store_root, keep)
        if stale:
            logger.info(
                f"removed stale owner/bridge dir(s): {', '.join(sorted(stale))}"
            )
        await ingress_policy.verify_base_policy()
        await ingress_policy.verify_overlay_address(
            iface=self.config.wg_iface, overlay_ip=self.config.ingress_overlay_ip
        )

        def preflight() -> None:
            # Under the peer-map lock, before the stamp: a /provision ordered before this is refused
            # (tainted boot); one ordered after finds the owner store already created.
            self._refuse_provisioned_boot()
            # Runtime events: the placement enters the runtime register before any key wait, pull
            # or volume (chutes-provision's guest-ops event takes the same lock order).
            from chutes_agent import runtime_events_agent

            runtime_events_agent.record_placement(launch, getattr(self, "server_id", None))
            self._initialize_owner_store(config_id, launch)

        try:
            # Inside the try, so any failure after the fence stamped the map is rolled back.
            await wg_peers.fence_placement(
                self.config.wg_peer_state_path,
                self.config.wg_iface,
                config_id,
                preflight=preflight,
                placement_generation=launch.get("placement_generation"),
                enrollment_generation=launch.get("enrollment_generation"),
                ssh_enabled=launch.get("ssh_enabled", False),
                placement_binding=launch.get("placement_binding"),
                # An isolated endpoint: chutes-provision refuses every token route for it.
                isolated=endpoint_isolation.isolated(launch),
            )
            await ingress_policy.apply_workload_rules(
                job_ports, state_path=self.config.ingress_workload_state_path
            )
            return await self._deploy_fenced(data, job_ports, launch)
        except Exception:
            # Leave no stamp, workload rules or bridge dir for a workload that never ran.
            await self._abandon_placement(config_id, launch)
            raise

    def _refuse_provisioned_boot(self) -> None:
        """Raise RuntimeError when the guest login account was provisioned on this boot; the validator
        then fails the launch config."""
        reason = provisioned_boot_reason(
            self.config.provision_sentinel_path, self.config.owner_ssh_user
        )
        if reason is not None:
            logger.error(
                f"refusing placement on {self.server_id}: {PROVISIONED_BOOT_MESSAGE} ({reason})"
            )
            raise RuntimeError(PROVISIONED_BOOT_MESSAGE)

    def _owner_store_path(self, config_id: str) -> str:
        return os.path.join(self.config.owner_store_root, config_id, "authorized_keys")

    def _initialize_owner_store(self, config_id: str, launch: dict) -> None:
        """Seed signed SSH authority while the caller holds placement lifecycle custody."""
        _ensure_owner_store(self.config.owner_store_root, config_id)
        owner_key = launch.get("owner_ssh_public_key")
        if owner_key:
            from chutes_guest_common.owner_key_store import write_owner_store_key
            write_owner_store_key(owner_key, self.config.owner_store_root, config_id, seed=True)

    async def _abandon_placement(self, config_id: str, launch: dict) -> None:
        """Best effort, never raises: undo what a failed deploy left after the fence, clearing the stamp
        only for this launch's signed generations."""
        await self._end_volume_unlock(config_id)
        await self._stop_prod_compat_placement(config_id)
        rc, _, _ = await _run([self.podman, "container", "exists", f"chute-{config_id}"])
        if rc != 1:
            # A failed launch can still have created/running processes. Retain its fence until stop.
            return
        await self._teardown_models(config_id, getattr(self, "_runtime", {}).get(config_id))
        from chutes_agent import runtime_events_agent

        await runtime_events_agent.record_teardown(config_id, "abandon")
        from chutes_agent.custody_recipient import remove as remove_custody
        from chutes_agent.custody_recipient import retire_requester_capability
        # Best effort each: a failed removal never skips the peer flush and cleanup below.
        try:
            await asyncio.to_thread(remove_custody, config_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                f"could not remove custody secrets after failed deploy: {type(exc).__name__}"
            )
        try:
            await retire_requester_capability(self, config_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                f"could not retire custody capabilities after failed deploy: {type(exc).__name__}"
            )
        try:
            await wg_peers.flush_all(
                self.config.wg_iface,
                self.config.wg_peer_state_path,
                clear_placement=True,
                expected_config_id=config_id,
                expected_generation=launch.get("placement_generation"),
                expected_enrollment_generation=launch.get("enrollment_generation"),
                expected_binding=self._gpu_owner_binding(config_id),
            )
        except Exception as exc:  # noqa: BLE001
            # The fence stays until stop, which flushes with the same identity.
            logger.error(
                f"could not release the placement fence of {config_id} after a failed deploy; "
                f"it stays until stop: {type(exc).__name__}: {exc}"
            )
            return
        try:
            await ingress_policy.clear_workload_rules(
                state_path=self.config.ingress_workload_state_path
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                f"could not clear workload ingress rules after failed deploy: {exc}"
            )
        if isinstance(config_id, str) and _CONFIG_ID_PATTERN.fullmatch(config_id):
            shutil.rmtree(
                os.path.join(JOBSSH_BRIDGE_ROOT, config_id), ignore_errors=True
            )
            shutil.rmtree(
                os.path.join(self.config.owner_store_root, config_id),
                ignore_errors=True,
            )

    async def _deploy_fenced(self, data: dict, job_ports, launch) -> dict:
        config_id = data["config_id"]
        if launch.get("storage_mode") == member_volume.MEMBER_MODE and (
            launch.get("mount_declarations") or data.get("mounts")
        ):
            # Private mounts need a ChuteFS session, which a member launch never has.
            raise RuntimeError("A member-volume launch takes no private mounts")
        # Registry, repository and digest are the signed values; every pull names ``@pinned``.
        registry = launch["registry"]
        registry_insecure = launch["registry_insecure"]
        pinned = launch["container_manifest_digest"]
        image_repository = launch["container_repository"]
        first = image_repository.split("/")[0]
        already_qualified = "/" in image_repository and ("." in first or ":" in first)
        compat = bool(launch.get(prod_compat.PROD_COMPAT_CLAIM))
        if compat and (job_ports or launch.get("ssh_enabled")):
            raise RuntimeError("a prod-compat placement has no job ports and no owner access")

        # The Chutes registry needs signed /v2/ requests that podman and cosign cannot add, so its
        # pulls go through the localhost proxy. Insecure or already-qualified references pull directly
        # (the proxy would re-serialize the manifest to another digest). Encrypted images pull only
        # through the proxy, after the owner's key has arrived.
        encryption = launch.get("image_encryption")
        key_path = None
        if encryption is not None:
            if not registry or already_qualified or registry_insecure:
                raise RuntimeError(
                    "an encrypted image is pulled only through the agent's verifying registry "
                    "proxy (an authenticated, registry-relative signed repository)"
                )
            key_path = await self._key_waits().wait(
                config_id, launch, self._image_key_wait_seconds()
            )
            from chutes_agent import runtime_events_agent

            try:
                # Runtime events: the arrived key enters the register before the pull uses it.
                await runtime_events_agent.record_key_release(
                    config_id, "image-key", None, "owner-post"
                )
            except BaseException:
                await self._key_waits().release(config_id)
                self._key_waits().rejected(config_id)
                raise
        proxy: Optional[RegistrySigningProxy] = None
        try:
            # A prod-compat image is the chute's vms build: pulled exactly like a vms-native image.
            if registry and not already_qualified and not registry_insecure:
                if self.keypair is None and not pinned:
                    raise RuntimeError(
                        "Model-B registry session requires an exact manifest digest"
                    )
                proxy = await RegistrySigningProxy(
                    self.keypair,
                    registry,
                    insecure=registry_insecure,
                    config=self.config if self.keypair is None else None,
                    server_id=self.server_id if self.keypair is None else None,
                    repository=image_repository if self.keypair is None else None,
                    manifest_digest=pinned if self.keypair is None else None,
                    config_id=config_id,
                    **(
                        {
                            "synthetic_manifest": SyntheticManifest(
                                repository=image_repository,
                                tag=encrypted_pull.synthetic_tag(pinned),
                                pinned=pinned,
                                config_digest=encryption["config_digest"],
                            )
                        }
                        if encryption is not None
                        else {}
                    ),
                ).start()
                ref = f"{proxy.host}/{image_repository}@{pinned}"
                if encryption is None:
                    pull_cmd = [self.podman, "pull", "--tls-verify=false", ref]
                else:
                    pull_cmd = encrypted_pull.pull_command(
                        self.podman, proxy.host, image_repository, pinned, key_path
                    )
                cosign_insecure = True
            else:
                await self._ensure_login(registry)
                ref = self._full_image_ref(f"{image_repository}@{pinned}", registry)
                pull_cmd = [self.podman, "pull"]
                if registry_insecure:
                    pull_cmd.append("--tls-verify=false")
                pull_cmd.append(ref)
                cosign_insecure = registry_insecure

            # Until its ID is known the image is held in custody by this reference.
            if not _is_managed_image_entry(ref):
                raise RuntimeError(
                    "image reference cannot be held in managed-image custody"
                )
            # Record the reference before pulling, so a failed or interrupted pull is still collected.
            await self._record_pinned_reference(ref)
            try:
                rc, _out, err = await _pull_to_completion(pull_cmd)
            finally:
                if encryption is not None:
                    # The key leaves the hand-off tmpfs as soon as the pull has ended.
                    await self._key_waits().release(config_id)
            if rc != 0:
                if encryption is not None:
                    raise encrypted_pull.pull_failure(ref, rc, err)
                raise RuntimeError(f"podman pull {ref} failed: {err.strip()}")
            # Record the image before any later check can fail, so the stop's GC and residue proof cover it.
            await self._record_managed_image(ref)
            if encryption is None:
                digest_ref = await self._resolve_digest(ref)
            else:
                digest_ref = await encrypted_pull.verify_decrypted_image(
                    _run,
                    self.podman,
                    pull_cmd[-1],
                    ref,
                    encryption["config_digest"],
                )
            # Exact match against the signed pin; a substring check would accept a prefix.
            if digest_ref.rsplit("@", 1)[-1] != pinned:
                raise RuntimeError(
                    f"pulled digest {digest_ref} does not match validator-pinned {pinned} "
                    "(the signed launch digest)"
                )
            await self._cosign_verify(digest_ref, insecure=cosign_insecure)
        except BaseException:
            if encryption is not None:
                self._key_waits().rejected(config_id)
            raise
        finally:
            if proxy is not None:
                await proxy.stop()
        if encryption is not None:
            await self._key_waits().applied(config_id)
        # Every declared model, loaded from its dm-verity image and checked, before the container
        # exists (prod-compat always; a native GPU launch that declares models). A later failure
        # tears the images down with the placement (``_abandon_placement``, or ``stop`` once a
        # container exists).
        model_view = await self._load_models(config_id, launch)

        # The signed chute ports are the ingress gate's listeners; none is published to the container.
        ports = launch["ports"]
        primary = int(ports["primary"])
        logging_port = int(ports["logging"])
        attestation = ports.get("attestation")
        # Under the host's DNAT (Model B) the advertised ports differ from the gate's internal ports.
        ext_ports = data.get("external_ports") or {}
        adv_primary = int(ext_ports.get("primary", primary))
        adv_logging = int(ext_ports.get("logging", logging_port))
        adv_attestation = ext_ports.get("attestation", attestation)
        external_host = await self._external_host()
        container = f"chute-{config_id}"

        # The chute derives deployment_id from $HOSTNAME as "chute-{id}-{suffix}"; the "-0" suffix
        # makes it equal config_id (for prod-compat, the signed prod launch config id, which prod
        # then verifies through /service/chute-service-<id>/verify).
        hostname = (
            f"chute-{launch[prod_compat.PROD_LAUNCH_CONFIG_ID_CLAIM]}-0"
            if compat
            else f"{container}-0"
        )
        cmd = [
            self.podman,
            "--cgroup-manager=cgroupfs",
            "create",
            # Replace a stopped container a failed earlier attempt left under this name.
            "--replace",
            "--name",
            container,
            "--hostname",
            hostname,
            "--restart",
            "no",
            # Keep image VOLUMEs in the writable layer, not an anonymous volume that outlives the tenant.
            "--image-volume=ignore",
        ]
        if not compat:
            # catatonit is process 1, passes signals on and ends with the chute's exit code. It
            # collects processes that lost their parent; without it `service nginx restart` waits for
            # one that ended long ago. An official chute keeps the process tree production knows.
            cmd += ["--init"]
        identity = workload_identity.WorkloadIdentity.for_launch(launch)
        cmd += identity.podman_args(self.config.compute_type, official=compat)
        cmd += self._runtime[config_id].container_args()
        if model_view is not None:
            # Each checked model read-only over /cache, after the /cache bind itself.
            cmd += model_view.bind_args()
        from chutes_agent.mounts import PlacementMounts
        manager = PlacementMounts(self, launch, _run)
        if (data.get("mounts") or []) != (launch.get("mount_declarations") or []):
            raise RuntimeError("Private mounts differ from signed launch metadata")
        self._private_mounts[config_id] = manager
        cmd += await manager.prepare_roots()

        from chutes_agent.custody_recipient import log_shipping, prepare as prepare_custody
        prepared = await prepare_custody(self, launch, digest_ref.rsplit("@", 1)[-1])
        cmd += prepared.args
        # A verified custody policy that denies platform log access holds in the guest.
        log_shipping(self)[config_id] = prepared.support_log_access is not False
        cmd += self._gpu_podman_device_args()

        # The container never gets the boot key. It gets leaf W; leaf G, which the validator pins,
        # stays with the relay and the ingress gate. W's key passes through a 0600 --env-file, never -e.
        api_url = (
            self.config.prod_compat_api_url if compat else (self.config.api_url or "")
        ).strip().rstrip("/")
        if not api_url:
            raise RuntimeError(
                "CHUTES_API_URL is required before launching a managed TEE chute container."
            )
        if not compat and not self.owner_hotkey:
            raise RuntimeError("registered owner hotkey is unavailable")
        # The member volume opens before any leaf is issued.
        member = await self._open_member_volume(config_id, launch, image_ref=digest_ref)
        if member is not None:
            cmd += member.container_args()
        try:
            (
                workload_cert_pem,
                issuer_cert_pem,
                key_env_file,
                measured_cert_pem,
                measured_key_pem,
            ) = self._issue_workload_credential(
                config_id,
                launch,
                container_repository=image_repository,
                container_manifest_digest=digest_ref.rsplit("@", 1)[-1],
            )
        except BaseException:
            await self._close_member_volume(config_id)
            raise
        try:
            from chutes_agent.egress import PlacementEgress
            relay = PlacementEgress(
                launch,
                self.config,
                _run,
                cert_pem=measured_cert_pem,
                key_pem=measured_key_pem,
                issuer_pem=issuer_cert_pem,
                container_leaf_cert=workload_cert_pem,
            )
            del measured_key_pem
            relay.mount_bootstrap = manager.install if manager.declarations else None
            self._egress[config_id] = relay
            await relay.start()
            cmd += relay.container_args()
            if compat:
                # No ingress gate: the placement table passes 8000/8001 to the container, which
                # checks prod's signatures itself; the compat listeners serve the SDK.
                await self._start_prod_compat_placement(
                    config_id,
                    launch,
                    relay,
                    measured_cert_pem=measured_cert_pem,
                    workload_cert_pem=workload_cert_pem,
                )
            else:
                await relay.start_gate(
                    ports=ports,
                    validator_ss58=getattr(self.config, "validator_ss58", None)
                    or launch["validator_ss58"],
                    miner_ss58=self.owner_hotkey,
                )
            from chutes_agent.custody_recipient import certificate_spki, prepare_requester_capability
            cmd += await prepare_requester_capability(
                self, launch, certificate_spki(measured_cert_pem)
            )
            await self._run_workload_container(
                data,
                launch=launch,
                config_id=config_id,
                container=container,
                cmd=cmd,
                api_url=api_url,
                external_host=external_host,
                adv_primary=adv_primary,
                adv_logging=adv_logging,
                adv_attestation=adv_attestation,
                digest_ref=digest_ref,
                workload_cert_pem=workload_cert_pem,
                issuer_cert_pem=issuer_cert_pem,
                key_env_file=key_env_file,
                job_ports=job_ports,
            )
        except BaseException:
            # The container is not running: retire the delegation and its key env-file.
            if compat:
                await self._stop_prod_compat_placement(config_id)
            workload_credentials.retire_delegation(
                self.config.workload_delegation_dir, config_id
            )
            from chutes_agent.custody_recipient import retire_requester_capability
            await retire_requester_capability(self, config_id)
            await self._close_member_volume(config_id)
            raise
        finally:
            # podman has read the env-file by now (or failed); no private key stays on disk.
            try:
                key_env_file.unlink()
            except FileNotFoundError:
                pass
        self._containers[config_id] = container
        self._statement_launches[config_id] = {
            **launch, "container_manifest_digest": digest_ref.rsplit("@", 1)[-1]
        }
        resource = self._runtime[config_id]
        from chutes_agent.native_telemetry import NativeTelemetry
        telemetry = NativeTelemetry(resource, self._native_logs[config_id], relay,
                                    self.config, _run, self.podman, container)
        self._native_telemetry[config_id] = telemetry
        telemetry.start()
        logger.success(f"Deployed chute {data.get('chute_id')} as {container}")
        return await self._deployment_ack(config_id)

    async def _open_member_volume(self, config_id: str, launch: dict, image_ref=None):
        """Open and confirm the signed member volume (None for any other launch). An
        owner-held container volume waits for its owner's key first (``volume_keys``)."""
        member = launch.get("member_volume")
        if launch.get("storage_mode") != member_volume.MEMBER_MODE:
            return None
        from chutes_guest_services.providers.base import compute_cert_pubkey_hash

        owner = member.get("custody") == member_volume.OWNER_CUSTODY
        vault = member.get("custody") == member_volume.VAULT_CUSTODY

        async def key_wait(volume, key_check):
            ssh = bool(
                launch.get("owner_ssh_public_key")
                and launch.get("ssh_enabled")
                and image_ref
                and ingress_policy.enforced(self.config)
            )

            async def on_open(wait):
                if not ssh:
                    return None
                try:
                    return await self._start_volume_unlock(config_id, launch, image_ref, wait)
                except Exception as exc:  # noqa: BLE001 - the client unlock still works
                    logger.error(
                        f"placement {config_id}: the SSH unlock prompt did not start: "
                        f"{type(exc).__name__}: {exc}"
                    )
                    wait.ssh = False
                    return None

            waits = self._vkey_waits()
            key, check = await waits.wait(
                config_id,
                volume.storage_uuid,
                volume.storage_uuid,
                key_check,
                self._volume_key_wait_seconds(),
                ssh=ssh,
                on_open=on_open,
            )
            # How the owner's key arrived, for the attested custody record and the statement.
            volume.key_delivery = {"owner-prompt": "prompt", "owner-post": "posted"}.get(
                waits.key_path(config_id) or "owner-post"
            )
            from chutes_agent import runtime_events_agent

            # Runtime events: the owner's key enters the register before the volume opens.
            await runtime_events_agent.record_key_release(
                config_id,
                "volume-key",
                volume.storage_uuid,
                waits.key_path(config_id) or "owner-post",
            )
            return key, check

        async def on_release(path):
            from chutes_agent import runtime_events_agent

            # Runtime events: a validator- or key-service-released key enters the register before
            # the volume opens.
            await runtime_events_agent.record_key_release(
                config_id, "volume-key", member["storage_uuid"], path
            )

        volume = member_volume.MemberVolume(
            storage_uuid=member["storage_uuid"],
            profile_id=member["profile_id"],
            config_id=config_id,
            server_id=self.server_id,
            spki_sha256=compute_cert_pubkey_hash(self.config.cert_path),
            idmap=launch["container_root"],
            # A claim-sized profile's signed size and mount target.
            geometry=(
                {"size_gb": member["size_gb"], "target": member["target"]}
                if "size_gb" in member
                else None
            ),
            custody=member.get("custody"),
            key_check=member.get("key_check"),
            key_wait=key_wait if owner else None,
            on_release=on_release,
            **(self._vault_open_fields(config_id, image_ref) if vault else {}),
        )

        async def quote(nonce, context_sha256):
            return await member_volume.luks_quote(self.config, nonce, context_sha256)

        try:
            await volume.open(
                member_volume.MemberVolumeApi(self.config, self.server_id), quote
            )
            await self._record_volume_custody(config_id, launch, volume)
        except BaseException as exc:
            if vault:
                self._vkey_waits().approval_ended(config_id)
            if owner:
                code = getattr(exc, "code", None) or type(exc).__name__
                self._vkey_waits().opened(
                    config_id,
                    False,
                    f"The volume did not open ({code}). Start it again.",
                    refusal=str(code)[:64],
                )
            raise
        if owner:
            self._vkey_waits().opened(
                config_id, True, "The volume is open; your container is starting."
            )
        if vault:
            self._vkey_waits().approved(config_id)
        self._member_volumes[config_id] = volume
        return volume

    async def _record_volume_custody(
        self, config_id: str, launch: dict, volume
    ) -> None:
        """Record the confirmed volume's custody in the placement's peer map, where chutes-provision
        serves it to the owner. A failed write closes the volume and fails the deploy."""
        try:
            await wg_peers.record_volume_custody(
                self.config.wg_peer_state_path,
                config_id,
                launch.get("placement_generation"),
                volume.custody_record(),
            )
        except BaseException:
            # A volume that stays open fails the stop's residue proof.
            try:
                await volume.close()
            except Exception as exc:  # noqa: BLE001
                logger.error(f"member volume of {config_id} did not close: {exc}")
            raise

    async def _clear_volume_custody(self, config_id: Optional[str]) -> None:
        """Best effort: drop the volume custody record (only ``config_id``'s when given) once
        the volume is closed. A cleared placement drops it too (``wg_peers.flush_all``).
        """
        from chutes_guest_common.wg_peer_state import PeerStateError

        path = getattr(getattr(self, "config", None), "wg_peer_state_path", None)
        if not path or not os.path.lexists(path):
            # No map, no record (and nothing to create here).
            return
        try:
            await wg_peers.clear_volume_custody(path, config_id)
        except PeerStateError:
            # A map that cannot be read serves no status, and so no record.
            return
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                f"could not clear the member volume custody record: {type(exc).__name__}"
            )

    def _vault_open_fields(self, config_id: str, image_ref) -> dict:
        """Open inputs for a Chutes-managed volume: the key service key, the image digest, the installed
        owner key's hash, the SSH access pin (under the peer-state lock) and the approval wait."""
        from chutes_guest_common.owner_key_store import (
            installed_owner_key_sha256,
            pin_owner_access,
        )

        root = self.config.owner_store_root
        peer_state_path = self.config.wg_peer_state_path

        async def installed_ssh_key():
            return await asyncio.to_thread(
                installed_owner_key_sha256,
                root,
                config_id,
                peer_state_path=peer_state_path,
            )

        async def pin_access(pins, policy_id):
            return await asyncio.to_thread(
                pin_owner_access,
                root,
                config_id,
                pins,
                policy_id=policy_id,
                peer_state_path=peer_state_path,
            )

        async def approval_wait(volume, code, asserted):
            await self._vkey_waits().await_approval(
                config_id,
                volume.storage_uuid,
                code,
                image_digest=asserted.get("image_digest"),
                ssh_key_sha256=asserted.get("ssh_key_sha256"),
                timeout_seconds=self._volume_key_wait_seconds(),
            )

        return {
            "vault_key": getattr(self.config, "key_vault_key", None),
            "image_digest": (image_ref or "").rsplit("@", 1)[-1] or None,
            "installed_ssh_key": installed_ssh_key,
            "pin_access": pin_access,
            "approval_wait": approval_wait,
        }

    async def _close_member_volume(self, config_id: str) -> None:
        """Best effort: a volume that stays open fails the stop's residue proof and is reported
        in the inventory."""
        volume = self._member_volumes.get(config_id)
        if volume is None:
            return
        try:
            await volume.close()
            del self._member_volumes[config_id]
        except Exception as exc:  # noqa: BLE001
            logger.error(f"member volume of {config_id} did not close: {exc}")
            return
        await self._clear_volume_custody(config_id)

    async def _deployment_ack(self, config_id):
        """Duplicate success requires the same fresh enforcement as first deployment."""
        resource = self._runtime.get(config_id)
        relay = self._egress.get(config_id)
        if resource is None or relay is None:
            raise RuntimeError("Agent restart lost placement enforcement; teardown required")
        launch = self._statement_launches.get(config_id) or {}
        volume = self._member_volumes.get(config_id)
        if launch.get("storage_mode") == member_volume.MEMBER_MODE and volume is None:
            raise RuntimeError(
                "Agent restart lost the member volume; teardown required"
            )
        installed = await asyncio.to_thread(resource.verify)
        network = await relay.observe()
        if not installed["policy_verified"] or not network["policy_verified"]:
            raise RuntimeError("Installed native policy changed during container startup")
        container = f"chute-{config_id}"
        ack = {
            "status": "deployed",
            "detail": container,
            "container": container,
            **resource.identity,
            "native_runtime_version": "native-runtime-v1",
            "policy_sha256": resource.policy_sha256,
            "policy_verified": True,
            "egress_policy_sha256": network["egress_policy_sha256"],
            "egress_policy_verified": True,
        }
        if volume is not None:
            # The confirmed lease, identity, generation and quota.
            ack["member_volume"] = volume.evidence()
        return ack

    async def _run_workload_container(
        self,
        data: dict,
        *,
        launch: dict,
        config_id: str,
        container: str,
        cmd: list,
        api_url: str,
        external_host: str,
        adv_primary: int,
        adv_logging: int,
        adv_attestation,
        digest_ref: str,
        workload_cert_pem: bytes,
        issuer_cert_pem: bytes,
        key_env_file: Path,
        job_ports,
    ) -> None:
        """Build the chute environment, then create and start the container; raise on any failure.
        ``launch`` is the verified launch: argv uses its signed values, never the body's."""
        if launch.get(prod_compat.PROD_COMPAT_CLAIM):
            return await self._run_prod_compat_container(
                data,
                launch=launch,
                config_id=config_id,
                container=container,
                cmd=cmd,
                api_url=api_url,
                external_host=external_host,
                adv_primary=adv_primary,
                adv_logging=adv_logging,
                digest_ref=digest_ref,
                key_env_file=key_env_file,
            )
        tee_cert_b64 = base64.b64encode(workload_cert_pem).decode()
        tee_issuer_b64 = base64.b64encode(issuer_cert_pem).decode()
        env_pairs = {
            # CHUTES_LAUNCH_JWT and CHUTES_TEE_TLS_KEY arrive through --env-file below, never on argv.
            # Never inject a user API key, durable volume id or storage credential.
            "CHUTES_API_URL": api_url,
            "CHUTES_EXTERNAL_HOST": external_host,
            "CHUTES_PORT_PRIMARY": str(adv_primary),
            "CHUTES_PORT_LOGGING": str(adv_logging),
            "CHUTES_EXECUTION_CONTEXT": "REMOTE",
            "CHUTES_TEE_TLS_CERT": tee_cert_b64,
            "CHUTES_TEE_TLS_ISSUER_CERT": tee_issuer_b64,
            "VLLM_DISABLE_TELEMETRY": "1",
            "HF_HOME": "/cache",
            "CIVITAI_HOME": "/cache/civitai",
            "HF_XET_FIXED_DOWNLOAD_CONCURRENCY": "16",
            "TOKIO_WORKER_THREADS": "8",
        }
        if self._gpu_cdi_devices:
            # The chutes SDK reads the assigned GPUs from this variable; without it the validator rejects
            # the platform claim.
            env_pairs["CHUTES_NVIDIA_DEVICES"] = ",".join(
                device.split("=", 1)[1] for device in self._gpu_cdi_devices
            )
        # The measured validator CA, so the chute's own validator channel trusts only it.
        if self.config.ca_path:
            try:
                with open(self.config.ca_path, "rb") as ca_fp:
                    env_pairs["CHUTES_API_CA_B64"] = base64.b64encode(
                        ca_fp.read()
                    ).decode()
            except OSError as exc:
                raise RuntimeError(
                    f"could not read the pinned validator CA ({self.config.ca_path}) for the "
                    f"chute's validator channel: {exc}"
                )
        if adv_attestation:
            env_pairs["CHUTES_PORT_ATTESTATION"] = str(int(adv_attestation))
        # The signed code hash and, with declared models, their manifests and offline Hugging Face.
        env_pairs.update(self._workload_model_env(config_id, launch))
        # Publish each job port on the owner overlay address only, and advertise it as
        # CHUTES_PORT_<PROTO>_<port> so the validator can match it to the declared ports.
        cmd += ingress_policy.publish_args(job_ports, self.config.ingress_overlay_ip)
        env_pairs.update(ingress_policy.env_pairs(job_ports))
        if job_ports or launch.get("ssh_enabled"):
            # Owner-connect bridge: the harness sshd's host keys and the owner-secrets/ that
            # chutes-provision delivers.
            jobssh_dir = os.path.join(JOBSSH_BRIDGE_ROOT, config_id)
            _fresh_bridge_dir(jobssh_dir)
            cmd += ["-v", f"{jobssh_dir}:/run/chutes-jobssh"]
            env_pairs["CHUTES_SSH_AUTHORIZED_KEYS_MANAGED"] = "1"
            # The owner's key as a read-only file mount; rotation rewrites the same inode.
            cmd += [
                "-v",
                f"{self._owner_store_path(config_id)}:/run/chutes-jobssh/authorized_keys:ro",
            ]
        for key, value in env_pairs.items():
            cmd += ["-e", f"{key}={value}"]
        # Both credentials pass through 0600 env-files, never -e.
        launch_env_file = workload_credentials.write_launch_env_file(
            str(key_env_file.parent), config_id, data["token"]
        )
        try:
            cmd += ["--env-file", str(key_env_file), "--env-file", str(launch_env_file)]
            cmd += [
                digest_ref,
                "chutes",
                "run",
                launch["ref_str"],
                "--port",
                "8000",
                "--miner-ss58",
                self.owner_hotkey,
                "--validator-ss58",
                launch["validator_ss58"],
            ]
            rc, _out, err = await _run(cmd)
            if rc != 0:
                raise podman_failure(
                    "create",
                    rc,
                    err,
                    launch_token=data["token"],
                    key_env_file=key_env_file,
                )
            resource = self._runtime[config_id]
            rc, output, _ = await _run([self.podman, "inspect", container])
            if rc != 0:
                raise RuntimeError("Created container cannot be inspected")
            rows = json.loads(output)
            if not isinstance(rows, list) or len(rows) != 1:
                raise RuntimeError("Created container inspection is ambiguous")
            await asyncio.to_thread(resource.bind_writable_layer, rows[0])
            from chutes_agent.custody_recipient import log_shipping
            from chutes_agent.native_logs import NativeLogCollector

            shipping_allowed = log_shipping(self).pop(config_id, True)
            if launch.get("image_encryption") is not None:
                # An encrypted image's output never leaves the guest; the in-container ring stays.
                shipping_allowed = False
            if endpoint_isolation.isolated(launch):
                # Nor does an isolated endpoint's.
                shipping_allowed = False
            collector = NativeLogCollector(
                resource,
                self.config,
                shipping_allowed=shipping_allowed,
            )
            self._native_logs[config_id] = collector
            collector.start()
            # Assigned GPUs come through CDI, whose hooks run as the container's root.
            with (
                workload_identity.WorkloadIdentity.for_launch(launch).cdi_hook_access(rows[0])
                if self._gpu_cdi_devices
                else contextlib.nullcontext()
            ):
                rc, _out, err = await _run([self.podman, "start", container])
            if rc != 0:
                raise podman_failure(
                    "start",
                    rc,
                    err,
                    launch_token=data["token"],
                    key_env_file=key_env_file,
                )
        finally:
            # podman read the file at create; the token never outlives this call on disk.
            launch_env_file.unlink(missing_ok=True)

    async def _run_prod_compat_container(
        self,
        data: dict,
        *,
        launch: dict,
        config_id: str,
        container: str,
        cmd: list,
        api_url: str,
        external_host: str,
        adv_primary: int,
        adv_logging: int,
        digest_ref: str,
        key_env_file: Path,
    ) -> None:
        """The official chute as a miner's pod runs it: prod's API origin, the advertised host and
        ports, the prod launch JWT (re-checked against its signed digest) through a 0600 env-file,
        ``CHUTES_PROD_COMPAT=1`` (the chute's production launch protocol) and ``chutes run <ref>
        --port 8000 --miner-ss58 <miner> --validator-ss58 <prod>``, the miner being the one the
        signed boot claims name. No vms leaf, vms CA or relay socket enters it, and its output is
        never shipped to vms."""

        grant = self._prod_compat_grant()
        if grant is None:
            raise RuntimeError("prod-compat is not granted on this boot")
        jwt = prod_compat.require_prod_launch_jwt(
            data.get(prod_compat.PROD_LAUNCH_JWT_FIELD),
            launch.get(prod_compat.PROD_LAUNCH_JWT_SHA256_CLAIM),
        )
        env_pairs = {
            "CHUTES_API_URL": api_url,
            "CHUTES_EXTERNAL_HOST": external_host,
            "CHUTES_PORT_PRIMARY": str(adv_primary),
            "CHUTES_PORT_LOGGING": str(adv_logging),
            "CHUTES_EXECUTION_CONTEXT": "REMOTE",
            # The chute's production launch protocol: the container claims, attests and serves against
            # prod as a prod instance.
            "CHUTES_PROD_COMPAT": "1",
            "VLLM_DISABLE_TELEMETRY": "1",
            "HF_HOME": "/cache",
            "CIVITAI_HOME": "/cache/civitai",
            "HF_XET_FIXED_DOWNLOAD_CONCURRENCY": "16",
            "TOKIO_WORKER_THREADS": "8",
            **PROD_COMPAT_NCCL_ENV,
        }
        if self._gpu_cdi_devices:
            env_pairs["CHUTES_NVIDIA_DEVICES"] = ",".join(
                device.split("=", 1)[1] for device in self._gpu_cdi_devices
            )
        # The signed code hash, the checked models' manifests and offline Hugging Face: the chute
        # reads its models only from the read-only binds and has no Hugging Face token or egress.
        env_pairs.update(self._workload_model_env(config_id, launch))
        for key, value in env_pairs.items():
            cmd += ["-e", f"{key}={value}"]
        launch_env_file = workload_credentials.write_launch_env_file(
            str(key_env_file.parent), config_id, jwt
        )
        try:
            cmd += ["--env-file", str(launch_env_file)]
            cmd += [
                digest_ref,
                "chutes",
                "run",
                launch["ref_str"],
                "--port",
                "8000",
                "--miner-ss58",
                grant.prod_miner_ss58,
                "--validator-ss58",
                launch["validator_ss58"],
            ]
            rc, _out, err = await _run(cmd)
            if rc != 0:
                raise podman_failure(
                    "create", rc, err, launch_token=jwt, key_env_file=key_env_file
                )
            resource = self._runtime[config_id]
            rc, output, _ = await _run([self.podman, "inspect", container])
            if rc != 0:
                raise RuntimeError("Created container cannot be inspected")
            rows = json.loads(output)
            if not isinstance(rows, list) or len(rows) != 1:
                raise RuntimeError("Created container inspection is ambiguous")
            await asyncio.to_thread(resource.bind_writable_layer, rows[0])
            # The models were checked and the container exists: prod may now read the placement.
            self._state_prod_compat_placement(config_id, launch, grant, digest_ref)
            from chutes_agent.custody_recipient import log_shipping
            from chutes_agent.native_logs import NativeLogCollector

            log_shipping(self).pop(config_id, None)
            # The chute's output stays in the guest. Its own log server, on the logging port, gives
            # it to prod.
            collector = NativeLogCollector(resource, self.config, shipping_allowed=False)
            self._native_logs[config_id] = collector
            collector.start()
            rc, _out, err = await _run([self.podman, "start", container])
            if rc != 0:
                raise podman_failure(
                    "start", rc, err, launch_token=jwt, key_env_file=key_env_file
                )
        finally:
            launch_env_file.unlink(missing_ok=True)

    def _state_prod_compat_placement(
        self, config_id: str, launch: dict, grant, digest_ref: str
    ) -> None:
        """The placement statement's facts, all from the verified placement: the signed prod launch
        config, chute, image digest, code hash and models, and the boot claims' build."""
        if config_id not in self._views():
            raise RuntimeError("the placement's models were not checked")
        boot = self._require_prod_compat_boot()
        boot["service"].state_placement(
            prod_compat.PlacementFacts(
                deployment_id=launch[prod_compat.PROD_LAUNCH_CONFIG_ID_CLAIM],
                chute_id=launch["chute_id"],
                image_digest=digest_ref.rsplit("@", 1)[-1],
                code_sha256=launch["code_sha256"],
                build_manifest_sha256=grant.build_manifest_sha256,
                models=tuple(dict(model) for model in launch["models"]),
            )
        )

    async def _record_pinned_reference(self, reference):
        """Durably add ``reference`` to the managed-image ledger before its pull (idempotent) and return
        the ledger path and entries. Raises when the ledger is invalid or cannot be written."""
        from chutes_agent.runtime_resources import native_runtime_state_root, save_json

        # The managed-image ledger is control state on guest-memory tmpfs.
        path = native_runtime_state_root(create=True) / "images.json"
        known = set(_load_managed_image_ledger(path))
        if reference not in known:
            known.add(reference)
            await asyncio.to_thread(save_json, path, sorted(known))
        return path, known

    async def _record_managed_image(self, image):
        """Replace the pinned reference ``image`` in the ledger with its inspected image ID. Raises, leaving
        the reference recorded, when no ID can be read."""
        from chutes_agent.runtime_resources import save_json

        path, known = await self._record_pinned_reference(image)
        rc, out, _ = await _run(
            [self.podman, "image", "inspect", "--format", "{{.Id}}", image]
        )
        identifier = out.strip()
        if rc != 0 or not _MANAGED_IMAGE_ID.fullmatch(identifier):
            raise RuntimeError("Managed image identity cannot be recorded")
        await asyncio.to_thread(
            save_json, path, sorted((known - {image}) | {identifier})
        )

    async def _garbage_collect_managed_images(self):
        """Remove every ledger entry no container uses; call under the placement lock.

        An entry whose removal fails stays, except a pinned reference podman reports as "image not known":
        no pull runs under this lock, so nothing is stored under it. Pull staging is cleared first."""
        from chutes_agent.runtime_resources import (
            image_copy_directory,
            native_runtime_state_root,
            save_json,
        )
        await _thread_to_completion(
            _clear_image_copy_staging,
            str(image_copy_directory(self.config.chute_scratch_mount_path)),
        )
        path = native_runtime_state_root() / "images.json"
        if not path.exists():
            return
        known = _load_managed_image_ledger(path)
        rc, output, _ = await _run([self.podman, "ps", "-a", "--format", "json"])
        if rc != 0:
            raise RuntimeError("Image cleanup requires complete container inventory")
        containers = json.loads(output)
        retained = []
        for identifier in known:
            if any(str(item.get("ImageID", "")).removeprefix("sha256:") == identifier.removeprefix("sha256:") for item in containers):
                retained.append(identifier)
                continue
            rc, _, err = await _run([self.podman, "image", "rm", identifier])
            if rc != 0 and not _pinned_reference_is_absent(identifier, rc, err):
                retained.append(identifier)
        await asyncio.to_thread(save_json, path, retained)

    async def stop(self, data: dict) -> dict:
        # A deploy awaiting its image key holds the lifecycle lock: wake it first so it fails
        # (and unwinds its placement) instead of holding this stop until its deadline.
        self._key_waits().abort(data.get("config_id"))
        self._vkey_waits().abort(data.get("config_id"))
        async with self._lifecycle_lock:
            return await self._stop_locked(data)

    async def shutdown(self) -> None:
        """SIGTERM follows the validator's drain and retires the exact retained placement.

        Failure preserves the journal and quota manifest for next-boot recovery;
        no successful teardown acknowledgment is fabricated during shutdown.
        """
        self._key_waits().abort()
        self._vkey_waits().abort()
        async with self._lifecycle_lock:
            active = self._lifecycle.state.get("active") if self._lifecycle is not None else None
            if active is not None:
                try:
                    await asyncio.wait_for(self._stop_locked(dict(active)), timeout=90)
                except Exception as exc:
                    logger.error(f"Guest shutdown retained unresolved placement custody: {type(exc).__name__}")
            for telemetry in tuple(self._native_telemetry.values()):
                await telemetry.close()
            for collector in tuple(self._native_logs.values()):
                await collector.close()
            try:
                await self.stop_prod_compat()
            except Exception as exc:  # noqa: BLE001 - shutdown continues
                logger.error(f"prod-compat surface did not stop: {type(exc).__name__}")

    async def _stop_locked(self, data: dict) -> dict:
        config_id = data.get("config_id")
        if not isinstance(config_id, str) or not _CONFIG_ID_PATTERN.fullmatch(config_id):
            raise RuntimeError("Stop requires an exact valid config_id")
        if data.get("server_id") != self.server_id:
            raise RuntimeError("Stop belongs to another server")
        if self._lifecycle is not None:
            requested = self._lifecycle.identity(data)
            active = self._lifecycle.state["active"]
            if active is not None and active != requested:
                return {**requested, "status": "stale", "detail": "A different placement owns this guest"}
        container = self._containers.get(config_id, f"chute-{config_id}")
        exists, _, error = await _run([self.podman, "container", "exists", container])
        if exists not in (0, 1):
            raise RuntimeError(f"Cannot establish container presence: {error[:200]}")
        telemetry = self._native_telemetry.get(config_id)
        if telemetry is not None:
            # From here the container ends because the agent stops it, not on its own.
            telemetry.stopping = True
        if exists == 0:
            await _run([self.podman, "stop", "-t", "30", container])
            await _run([self.podman, "rm", "-f", "--volumes", container])
        exists, _, error = await _run([self.podman, "container", "exists", container])
        if exists != 1:
            raise RuntimeError(f"Container removal is not proven: {error[:200]}")
        # One left open (ours or a lost agent's) fails the residue proof.
        if config_id in self._member_volumes:
            await self._close_member_volume(config_id)
        elif member_volume.member_mappings():
            try:
                await member_volume.close_abandoned()
            except Exception as exc:  # noqa: BLE001
                logger.error(f"An abandoned member volume remains open: {exc}")
        telemetry = self._native_telemetry.pop(config_id, None)
        if telemetry is not None:
            await telemetry.close()
        collector = self._native_logs.pop(config_id, None)
        if collector is not None:
            await collector.close()
        manager = self._private_mounts.get(config_id)
        if manager is not None:
            await manager.stop()
            del self._private_mounts[config_id]
        else:
            from chutes_agent.mounts import cleanup_abandoned as cleanup_abandoned_mounts
            await cleanup_abandoned_mounts(data, self.config.chute_scratch_mount_path, _run)
        resource = self._runtime.get(config_id)
        if resource is None:
            from chutes_agent.runtime_resources import RuntimeResources, native_runtime_state_root
            identity = self._lifecycle.identity(data) if self._lifecycle is not None else data
            key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
            manifest = native_runtime_state_root() / key / "identity.json"
            if manifest.exists():
                saved = json.loads(manifest.read_text())
                if saved["identity"] != identity:
                    raise RuntimeError("Interrupted resource custody identity changed")
                resource = RuntimeResources({**identity, "runtime_policy": saved["policy"],
                    "runtime_policy_sha256": saved["policy_sha256"],
                    "placement_binding": saved.get("placement_binding")}, self.config.chute_scratch_mount_path)
        if resource is not None:
            await asyncio.to_thread(resource.cleanup_cgroup)
            # The container is gone: unmount, close and detach its model images first.
            if not await self._teardown_models(config_id, resource):
                raise RuntimeError("the placement's model images remain attached")
            await asyncio.to_thread(shutil.rmtree, resource.root)
            await asyncio.to_thread(shutil.rmtree, resource.state_root, True)
            self._runtime.pop(config_id, None)
        # The prod-compat listeners go with the container, before its network.
        await self._stop_prod_compat_placement(config_id)
        relay = self._egress.get(config_id)
        if relay is not None:
            await relay.close(container_absent=True)
            del self._egress[config_id]
        else:
            from chutes_agent.egress import cleanup_abandoned
            await cleanup_abandoned(data, _run)
        from chutes_agent import runtime_events_agent

        await runtime_events_agent.record_teardown(config_id, "stop")
        if self._lifecycle is not None:
            last_stop = self._lifecycle.state.get("last_stop")
            if last_stop and all(last_stop.get(key) == value for key, value in self._lifecycle.identity(data).items()):
                # A replayed stop returns the recorded proof; a recorded False is re-proven and healed.
                if (
                    last_stop.get("security_cleanup_complete") is not True
                    and await self._prove_no_residue()
                ):
                    last_stop = self._lifecycle.record_cleanup_proof(data)
                return {**last_stop, "container_absent": True, "detail": container}
        if ingress_policy.enforced(self.config):
            await wg_peers.flush_all(self.config.wg_iface, self.config.wg_peer_state_path,
                clear_placement=True, expected_config_id=config_id,
                expected_generation=data.get("placement_generation"),
                expected_enrollment_generation=data.get("enrollment_generation"),
                expected_binding=self._gpu_owner_binding(config_id))
            await ingress_policy.clear_workload_rules(state_path=self.config.ingress_workload_state_path)
        self._containers.pop(config_id, None)
        self._statement_launches.pop(config_id, None)
        await self._key_waits().end(config_id)
        await self._vkey_waits().end(config_id)
        await self._end_volume_unlock(config_id)
        from chutes_agent.custody_recipient import remove as remove_custody
        from chutes_agent.custody_recipient import retire_requester_capability
        await asyncio.to_thread(remove_custody, config_id)
        await retire_requester_capability(self, config_id)
        # Drop the cache now rather than leave it for the next deploy on this guest.
        try:
            await asyncio.to_thread(shutil.rmtree, os.path.join(os.path.realpath(self.config.chute_cache_root), config_id))
        except FileNotFoundError:
            pass
        # The validator retires the leaf itself; this removes the local record.
        workload_credentials.retire_delegation(
            self.config.workload_delegation_dir, config_id
        )
        # A later workload on this guest must not inherit this owner's keys or secrets.
        if isinstance(config_id, str) and _CONFIG_ID_PATTERN.fullmatch(config_id):
            for directory in (JOBSSH_BRIDGE_ROOT, self.config.owner_store_root):
                try:
                    await asyncio.to_thread(shutil.rmtree, os.path.join(directory, config_id))
                except FileNotFoundError:
                    pass
        # security_cleanup_complete is proven, never asserted: an unproven step reports False and the
        # validator quarantines the placement.
        cleanup_proven = await self._prove_no_residue()
        logger.info(f"Stopped chute container {container}")
        if self._lifecycle is not None:
            stopped = self._lifecycle.stopped(
                data, security_cleanup_complete=cleanup_proven
            )
            return {**stopped, "container_absent": True, "detail": container}
        return {
            "status": "stopped",
            "container_absent": True,
            "security_cleanup_complete": cleanup_proven,
            "detail": container,
        }

    async def _prove_no_residue(self) -> bool:
        """True when no member volume, anonymous volume or managed image remains; call under the
        placement lock. Removes volumes and runs the image GC first. Never raises: an error is not proven."""
        try:
            if not member_volume.no_volume_open():
                # An open member volume is residue.
                logger.error("stop residue unproven: a member volume remains open")
                return False
            listed = await self._list_volumes()
            if listed is None:
                logger.error("stop residue unproven: podman volume ls failed")
                return False
            for name in listed:
                await _run([self.podman, "volume", "rm", "--force", name])
            remaining = await self._list_volumes()
            if remaining is None or remaining:
                logger.error(
                    f"stop residue unproven: {len(remaining or [])} podman volume(s) remain"
                )
                return False
            from chutes_agent import model_images

            if model_images.open_devices():
                logger.error("stop residue unproven: a model image's verity device remains open")
                return False
            await self._garbage_collect_managed_images()
            from chutes_agent.runtime_resources import native_runtime_state_root

            ledger = native_runtime_state_root() / "images.json"
            if ledger.exists():
                retained = json.loads(ledger.read_text())
                if retained:
                    unresolved = sum(
                        1
                        for entry in retained
                        if not _MANAGED_IMAGE_ID.fullmatch(entry)
                    )
                    logger.error(
                        f"stop residue unproven: {len(retained)} managed image(s) remain "
                        f"({unresolved} recorded by an unresolved pinned reference)"
                    )
                    return False
            return True
        except Exception as exc:  # noqa: BLE001
            logger.error(f"stop residue unproven: {type(exc).__name__}: {exc}")
            return False

    async def _list_volumes(self):
        rc, output, _ = await _run([self.podman, "volume", "ls", "--quiet"])
        if rc != 0:
            return None
        return [line.strip() for line in output.splitlines() if line.strip()]

    async def seal_egress(self, data):
        async with self._lifecycle_lock:
            relay = self._egress.get(data.get("config_id"))
            resource = self._runtime.get(data.get("config_id"))
            if relay is None or resource is None:
                raise RuntimeError("Placement relay is unavailable; teardown and relaunch required")
            if (data.get("native_runtime_version") != "native-runtime-v1"
                    or data.get("runtime_policy_sha256") != resource.policy_sha256):
                raise RuntimeError("Activation sealing names another runtime policy")
            manager = self._private_mounts.get(data.get("config_id"))
            if manager is not None and manager.declarations and (manager.ready is None or any(p.returncode is not None for p in manager.processes.values())):
                raise RuntimeError("Required private mounts are not ready at activation")
            installed = await asyncio.to_thread(resource.verify)
            if not installed["policy_verified"]:
                raise RuntimeError("Runtime policy is not installed at activation sealing")
            result = await relay.seal(data)
            return {**result, "native_runtime_version": "native-runtime-v1",
                    "runtime_policy_sha256": resource.policy_sha256,
                    "runtime_policy_verified": True}

    def _key_wait_status(self) -> dict:
        """The heartbeat's key waits: ``image_keys`` and ``volume_keys``, each only when
        non-empty."""
        waits = {}
        keys = self._key_waits().heartbeat()
        if keys:
            waits["image_keys"] = keys
        volume_keys = self._vkey_waits().heartbeat()
        if volume_keys:
            waits["volume_keys"] = volume_keys
        return waits

    async def running_status(self) -> dict:
        """Heartbeat status: the running inventory plus ``image_keys``/``volume_keys`` when non-empty.

        A deploy waiting for a key holds the lifecycle lock, and the owner can send the key only after a
        heartbeat reported the wait. So while a wait exists and the lock is held only the waits are sent,
        and the lock is polled in slices so a wait registered mid-deploy is reported at once.

        The collection of GPU evidence holds the lock too, for up to 110 s. Behind it the heartbeat goes
        out empty after ``STATUS_EVIDENCE_SECONDS``: a sign of life that says nothing about containers.
        Behind a deploy it waits, as ever: the validator takes a guest that is pulling an image for
        offline, and the stop of such a guest counts on it."""
        lock = self._lifecycle_lock
        patience = time.monotonic() + STATUS_EVIDENCE_SECONDS
        while True:
            waits = self._key_wait_status()
            if waits and lock.locked():
                return waits
            if self._collecting_evidence and time.monotonic() >= patience:
                return {}
            try:
                await asyncio.wait_for(lock.acquire(), STATUS_LOCK_SLICE_SECONDS)
            except asyncio.TimeoutError:
                continue
            try:
                status = await self._running_status_locked()
            finally:
                lock.release()
            status.update(self._key_wait_status())
            return status

    async def _running_status_locked(self) -> dict:
        """Config_ids of running chute containers, read from podman so they survive agent restarts."""
        rc, out, err = await _run(
            [self.podman, "ps", "--filter", "name=chute-", "--format", "{{.Names}}"]
        )
        if rc != 0:
            # An empty inventory from a podman failure would make the validator purge every instance;
            # raising sends a bare-liveness heartbeat instead.
            raise RuntimeError(f"podman ps failed (rc={rc}): {err.strip()[:200]}")
        containers = [
            name.removeprefix("chute-")
            for name in (n.strip() for n in out.split())
            if name.startswith("chute-")
        ]
        all_rc, all_out, all_error = await _run([self.podman, "ps", "-a", "--format", "{{.Names}}"])
        if all_rc != 0:
            raise RuntimeError(f"Complete container inventory is unavailable: {all_error[:200]}")
        all_containers = all_out.split()
        result = {"containers": containers, "all_containers": all_containers,
            "native_egress_version": "native-egress-v2"}
        try:
            # From the live mappings; omitted (unknown, never empty) when unreadable.
            result["member_volumes"] = await asyncio.to_thread(member_volume.inventory)
        except OSError as exc:
            logger.error(f"member volume inventory is unavailable: {exc}")
        try:
            from chutes_agent.runtime_resources import observed_native_resources
            if not Path("/etc/chutes-agent/workload-seccomp.json").is_file():
                raise RuntimeError("Measured native runtime security policy is absent")
            result["native_resources"] = await asyncio.to_thread(
                observed_native_resources, self.config.chute_scratch_mount_path)
            result["native_runtime_version"] = "native-runtime-v1"
        except (OSError, RuntimeError, ValueError):
            # Unknown capability cannot admit a placement; bare lifecycle remains available.
            result["native_resources"] = None
            result["native_runtime_version"] = None
        if self._lifecycle is not None:
            from chutes_guest_services.providers.base import compute_cert_pubkey_hash
            result.update({"inventory_complete": True,
                "enrollment_generation": self.config.enrollment_generation,
                "attested_spki_sha256": compute_cert_pubkey_hash(self.config.cert_path),
                "lifecycle_revision": self._lifecycle.state["revision"],
                "last_stop": self._lifecycle.state.get("last_stop"),
                "relay_lost": bool(self._lifecycle.state.get("active") and
                    self._lifecycle.state["active"]["config_id"] not in self._egress)})
        return result


def build_command_handler(runner: ChuteRunner):
    """Return an async (command, data) -> {status, detail} handler over the given ChuteRunner
    (the service shares the same runner with the heartbeat status provider)."""

    async def handler(command: str, data: dict) -> dict:
        if command == "deploy_chute":
            return await runner.deploy(data)
        if command == "stop_instance":
            return await runner.stop(data)
        if command == "seal_egress":
            return await runner.seal_egress(data)
        if command == "collect_runtime_evidence":
            from chutes_agent.runtime_statement import collect_runtime_evidence
            result = await collect_runtime_evidence(runner, data.get("nonce"), data.get("config_id"))
            return {"status": "ok", "evidence_result": result}
        return {"status": "unknown_command", "detail": command}

    return handler
