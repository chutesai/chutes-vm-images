"""chutes-provision service.

A small HTTPS API served with the guest's attestation TLS key (the key the owner pinned with
chutes-attest), so the host cannot intercept it. Each request carries a validator-signed ES256
token bound to this guest. Everything written lives on guest-memory tmpfs and is cleared on reboot.

- Idle guest: a boot-bound ``guest_ops`` token writes the guest login account (``:22``, sudo) under
  the per-boot one-shot sentinel; the boot then stays in maintenance until reset and re-enrollment.
  An image without the account (``PROVISION_GUEST_LOGIN`` not true) refuses every ``guest_ops``
  token on every token route: 403 ``GUEST_LOGIN_ABSENT`` on an idle boot; a placed or isolated
  boot refuses it earlier (401 for its scope, 403 for the isolated endpoint).
  On an image with runtime events (``chutes_guest_common.runtime_event_log``) the ``guest-ops``
  event enters the runtime register first, under the peer-map lock and before any key or secret is
  written; when the register refuses it nothing is written (503).
- Placed workload: the key goes into the agent-created per-placement owner store (the job sshd's
  read-only ``authorized_keys``); the guest account, secrets dir and global sentinel are untouched.
- SSH-only gateway peers (``overlay: "ssh"`` tokens, capability ``gateway-peer/v1``): reach only
  ``/provision/status`` and ``/wg/peer``; the address sits in the ingress table's ``ssh_only_peers``
  set (job sshd, TCP 2202 only) and the peer is reclaimed once ``exp`` passes.
- Isolated endpoints: every token route answers 403 (``ISOLATED_ENDPOINT_REFUSED``); the tokenless
  status and ``POST /image-key`` stay open.
- Member volume custody (capabilities ``volume-custody/v1`` and ``volume-custody/v2``, native
  service only): the tokened status adds ``member_volume``, the custody the measured agent recorded
  for the placement's volume, and ``member_volume_approval_key``, the approval key the key service's
  signed release named for a Chutes-managed volume (null otherwise).
"""

import asyncio
import base64
import contextlib
import hashlib
import json
import os
import pwd
import re
import socket
import stat
import subprocess  # nosec B404 - fixed-argv `wg set` to add the owner's WireGuard peer (root)
import time
import urllib.request
from pathlib import Path
from typing import Optional

import uvicorn
from chutes_provision.config import ProvisionConfig
from chutes_provision.token import (
    _LEEWAY_SECONDS,
    OVERLAY_SSH,
    ConsumedJtiRegistry,
    TokenError,
    TokenRegistryError,
    verify_provision_token,
)
from cryptography import x509
from cryptography.exceptions import UnsupportedAlgorithm
from cryptography.hazmat.primitives import serialization
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from loguru import logger
from pydantic import BaseModel, Field, field_validator
from chutes_guest_common import image_keys as image_key_handoff
from chutes_guest_common import volume_keys as volume_key_handoff
from chutes_guest_common.asgi_limits import RequestBodyLimit
from chutes_guest_common.owner_key_store import write_owner_store_key
from chutes_guest_common.wg_peer_state import (
    VOLUME_CUSTODY_V1_FIELDS,
    VOLUME_KEY_CUSTODY_FIELDS,
    PeerConflict,
    PeerState,
    PeerStateError,
    PoolExhausted,
    allocate,
    drop_peers,
    expired_idle_peers,
    parse_wg_allowed_ips,
    parse_wg_latest_handshakes,
    placement_isolated,
    placement_rejection,
    placement_volume_custody,
    ssh_only,
    valid_placement_binding,
)

# Owner secrets published by the workload: at most this many files of at most this many bytes.
OWNER_SECRET_MAX_BYTES = 4096
OWNER_SECRET_MAX_FILES = 32

# POST /image-key: at most 4 KiB per body and 2 requests/s per source; 10 refused keys from one
# source for one launch within 10 minutes answer 429 to that source. No per-launch lockout: it
# would let anyone who knows a config_id lock the owner out.
IMAGE_KEY_BODY_LIMIT_BYTES = 4096
IMAGE_KEY_SOURCE_RATE = 2
IMAGE_KEY_SOURCE_WINDOW_SECONDS = 1.0
IMAGE_KEY_FAILURES_PER_SOURCE_LAUNCH = 10
IMAGE_KEY_FAILURE_WINDOW_SECONDS = 600.0
IMAGE_KEY_TRACKED_SOURCES = 4096
IMAGE_KEY_TRACKED_FAILURE_KEYS = 4096
_IMAGE_KEY_STATUS = {
    image_key_handoff.ACCEPTED: 202,
    image_key_handoff.NO_AWAITING_LAUNCH: 404,
    image_key_handoff.KEY_APPLIED: 409,
    image_key_handoff.KEY_INVALID: 422,
    image_key_handoff.KEY_MISMATCH: 422,
}

# Owner-held container volume keys: POST /volume-key, under /image-key's limits.
_VOLUME_KEY_STATUS = {
    volume_key_handoff.ACCEPTED: 202,
    volume_key_handoff.NO_AWAITING_LAUNCH: 404,
    volume_key_handoff.KEY_APPLIED: 409,
    volume_key_handoff.KEY_UNSET: 409,
    volume_key_handoff.KEY_INVALID: 422,
    volume_key_handoff.KEY_MISMATCH: 422,
}


class ImageKeyLimits:
    """The in-memory rate limits of POST /image-key (bounded; a service restart resets them).
    ``clock`` is monotonic seconds (``app.state.image_key_limits.clock`` in tests)."""

    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self._sources: dict[str, list[float]] = {}
        self._failures: dict[tuple[str, str], list[float]] = {}

    @staticmethod
    def _bounded(table: dict, key, limit: int) -> list[float]:
        if key not in table and len(table) >= limit:
            table.pop(next(iter(table)))
        return table.setdefault(key, [])

    def allow_source(self, source: str, now: float) -> bool:
        times = self._bounded(self._sources, source, IMAGE_KEY_TRACKED_SOURCES)
        times[:] = [t for t in times if now - t < IMAGE_KEY_SOURCE_WINDOW_SECONDS]
        if len(times) >= IMAGE_KEY_SOURCE_RATE:
            return False
        times.append(now)
        return True

    def source_locked(self, source: str, config_id: str, now: float) -> bool:
        """10 refused keys from ``source`` for ``config_id`` in 10 minutes: that source waits."""
        times = self._failures.get((source, config_id))
        if not times:
            return False
        times[:] = [t for t in times if now - t < IMAGE_KEY_FAILURE_WINDOW_SECONDS]
        return len(times) >= IMAGE_KEY_FAILURES_PER_SOURCE_LAUNCH

    def failed(self, source: str, config_id: str, now: float) -> None:
        self._bounded(
            self._failures, (source, config_id), IMAGE_KEY_TRACKED_FAILURE_KEYS
        ).append(now)


def _image_key_request(body: bytes):
    """``(config_id, private_key_pem)`` of an exact ``{"config_id": str, "private_key_pem":
    str}`` JSON object, else None (the request is never echoed)."""
    try:
        document = json.loads(body)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    if (
        not isinstance(document, dict)
        or set(document) != {"config_id", "private_key_pem"}
        or not isinstance(document["config_id"], str)
        or not isinstance(document["private_key_pem"], str)
    ):
        return None
    return document["config_id"], document["private_key_pem"]

class ProvisionRequest(BaseModel):
    ssh_authorized_key: Optional[str] = Field(default=None)
    secrets: dict[str, str] = Field(default_factory=dict)

    @field_validator("ssh_authorized_key")
    @classmethod
    def _validate_key(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        if len(value.encode("utf-8")) > 16384 or "\n" in value or "\r" in value or "\x00" in value:
            raise ValueError("ssh_authorized_key must be a single line")
        parts = value.strip().split()
        if len(parts) < 2:
            raise ValueError("ssh_authorized_key is not a recognized OpenSSH public key")
        canonical = " ".join(parts[:2])
        try:
            serialization.load_ssh_public_key(canonical.encode("ascii"))
        except (ValueError, UnicodeError, UnsupportedAlgorithm) as exc:
            raise ValueError("ssh_authorized_key is not a supported OpenSSH public key") from exc
        return canonical

    @field_validator("secrets")
    @classmethod
    def _validate_secrets(cls, value: dict[str, str]) -> dict[str, str]:
        for name in value:
            if not valid_provision_secret_name(name):
                raise ValueError(f"invalid secret name: {name!r}")
        return value


def valid_provision_secret_name(name: object) -> bool:
    """No path traversal, hidden files or separators: secrets are plain files named by the
    caller."""
    return (
        isinstance(name, str)
        and bool(name)
        and name not in (".", "..")
        and "/" not in name
        and not name.startswith(".")
        and "\x00" not in name
    )


def valid_owner_secret_name(name: object) -> bool:
    """The provisioning rule plus no backslash, for names the workload chose and the owner reads
    back (the SDK's publish_owner_secret applies the same rule)."""
    return valid_provision_secret_name(name) and "\\" not in name


# The bridge dir names are the validator-assigned config_ids (chutes_agent.runner pattern).
_CONFIG_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")

# The /provision/status capability of a guest that offers SSH-only gateway peers.
CAPABILITY_GATEWAY_PEER = "gateway-peer/v1"
# The /provision/status capability of a guest whose tokened status carries ``member_volume``.
CAPABILITY_VOLUME_CUSTODY = "volume-custody/v1"
# ... and ``member_volume_approval_key``.
CAPABILITY_VOLUME_APPROVAL_KEY = "volume-custody/v2"
# ... and ``member_volume_key``: how an owner-held volume's key arrived (also in /volume-key's 409).
CAPABILITY_VOLUME_KEY_FACTS = "volume-custody/v3"


def member_volume_key(record: Optional[dict]) -> Optional[dict]:
    """``{storage_uuid, key_check, initialized_this_boot, key_source}`` of an ``owner`` custody
    record (the check the owner's key matched, whether this boot formatted the volume, and
    ``prompt`` or ``posted``); None without a record or for another custody."""
    if record is None or record.get("custody") != "owner":
        return None
    return {
        "storage_uuid": record["storage_uuid"],
        **{name: record[name] for name in VOLUME_KEY_CUSTODY_FIELDS},
    }
# The measured ingress table's set of SSH-only gateway peer addresses (base.nft.j2).
SSH_ONLY_SET = ("inet", "chutes_ingress", "ssh_only_peers")
SSH_OVERLAY_REFUSED = (
    "an SSH-only gateway token cannot provision keys or read owner secrets"
)
# An isolated endpoint's placement honours no provisioning token.
ISOLATED_ENDPOINT_REFUSED = "this placement is an isolated endpoint: it admits no owner access"
GUEST_LOGIN_ABSENT = "this guest has no guest login account: it admits no guest-ops token"


class WgPeerRequest(BaseModel):
    """Owner's WireGuard client public key to add as a peer on the in-TEE endpoint."""

    client_pubkey: str

    @field_validator("client_pubkey")
    @classmethod
    def _validate_pubkey(cls, value: str) -> str:
        value = value.strip()
        try:
            raw = base64.b64decode(value, validate=True)
        except Exception as exc:  # noqa: BLE001
            raise ValueError("client_pubkey must be base64") from exc
        if len(raw) != 32:
            raise ValueError("client_pubkey must be a 32-byte WireGuard public key")
        return value


def _wg_server_pubkey(config: ProvisionConfig) -> Optional[str]:
    """The in-TEE WireGuard endpoint's public key (written to tmpfs by chutes-wireguard.service)."""
    try:
        pub = Path(config.wg_pubkey_path).read_text().strip()
    except OSError:
        return None
    return pub or None


def _wg_info(config: ProvisionConfig) -> Optional[dict]:
    """Public WireGuard endpoint info to publish over the attested channel (None if WG is down)."""
    if not config.wg_enabled:
        return None
    pub = _wg_server_pubkey(config)
    if not pub:
        return None
    return {
        "server_pubkey": pub,
        "listen_port": config.wg_listen_port,
        "overlay_server_ip": config.wg_overlay_server_ip,
        "overlay_cidr": config.wg_overlay_cidr,
    }


def _wg_set_peer(config: ProvisionConfig, client_pubkey: str, client_ip: str) -> None:
    """Add (or update) the owner's WireGuard peer on the in-TEE interface (root)."""
    subprocess.run(  # nosec B603 B607 - fixed argv, values validated upstream
        [
            "wg",
            "set",
            config.wg_iface,
            "peer",
            client_pubkey,
            "allowed-ips",
            f"{client_ip}/32",
        ],
        check=True,
        capture_output=True,
        text=True,
    )


def _wg_remove_peer(config: ProvisionConfig, client_pubkey: str) -> None:
    """Remove a peer from the in-TEE interface (reclaim of an expired, idle owner peer)."""
    subprocess.run(  # nosec B603 B607 - fixed argv
        ["wg", "set", config.wg_iface, "peer", client_pubkey, "remove"],
        check=True,
        capture_output=True,
        text=True,
    )


def _nft_ssh_only_add(client_ip: str) -> None:
    """Add an SSH-only gateway peer's overlay address to ``ssh_only_peers`` (an existing element
    is no error)."""
    family, table, name = SSH_ONLY_SET
    # A fixed argv; the address comes from the allocator.
    subprocess.run(  # nosec B603 B607
        ["nft", "add", "element", family, table, name, "{", client_ip, "}"],
        check=True,
        capture_output=True,
        text=True,
    )


def _nft_ssh_only_remove(client_ip: str) -> None:
    """Remove an address from ``ssh_only_peers``. Idempotent: the add and the delete are one nft
    transaction, so an address already gone is no error."""
    family, table, name = SSH_ONLY_SET
    element = ["element", family, table, name, "{", client_ip, "}"]
    # A fixed argv; the address comes from the peer map.
    subprocess.run(  # nosec B603 B607
        ["nft", "add", *element, ";", "delete", *element],
        check=True,
        capture_output=True,
        text=True,
    )


def _stderr(exc: Exception) -> str:
    return ((getattr(exc, "stderr", None) or str(exc)) or "").strip()[:200]


def _wg_show(config: ProvisionConfig, subcommand: str) -> str:
    """``wg show <iface> <subcommand>`` (allowed-ips / latest-handshakes / peers) as text."""
    result = subprocess.run(  # nosec B603 B607 - fixed argv
        ["wg", "show", config.wg_iface, subcommand],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout


def _bearer(authorization: str) -> str:
    return (
        authorization[len("Bearer ") :]
        if authorization.startswith("Bearer ")
        else authorization
    )


def _placed_config_id(state: dict) -> Optional[str]:
    """The placed workload's config_id from the shared peer map, or None on an idle guest: the
    only bridge dir chutes-provision touches."""
    config_id = state.get("placed_config_id")
    if isinstance(config_id, str) and _CONFIG_ID_PATTERN.fullmatch(config_id):
        return config_id
    return None


def _open_dir_nofollow(name: str, dir_fd: Optional[int]) -> int:
    return os.open(
        name,
        os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
        dir_fd=dir_fd,
    )


def _read_owner_secrets(root: str, placed_config_id: Optional[str]) -> dict[str, str]:
    """Owner secrets the placed workload dropped under <root>/<placed_config_id>/owner-secrets/.

    The bridge dir is container-writable, so each component is opened O_NOFOLLOW relative to its
    parent descriptor and each entry is judged by fstat (regular, single link, size) before it is
    read. Over OWNER_SECRET_MAX_FILES files or OWNER_SECRET_MAX_BYTES per file is a 422.
    """
    secrets: dict[str, str] = {}
    if placed_config_id is None:
        return secrets
    try:
        root_fd = _open_dir_nofollow(root, None)
    except OSError:
        return secrets
    try:
        try:
            bridge_fd = _open_dir_nofollow(placed_config_id, root_fd)
        except OSError:
            return secrets
        try:
            try:
                drop_fd = _open_dir_nofollow("owner-secrets", bridge_fd)
            except OSError:
                return secrets
            try:
                names = sorted(os.listdir(drop_fd))
                for name in names:
                    if not valid_owner_secret_name(name) or name in secrets:
                        continue
                    try:
                        fd = os.open(
                            name,
                            os.O_RDONLY
                            | os.O_NOFOLLOW
                            | os.O_NOCTTY
                            | os.O_NONBLOCK
                            | os.O_CLOEXEC,
                            dir_fd=drop_fd,
                        )
                    except OSError:
                        continue
                    try:
                        info = os.fstat(fd)
                        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                            continue
                        if len(secrets) >= OWNER_SECRET_MAX_FILES:
                            raise HTTPException(
                                status_code=422, detail="owner secret too large"
                            )
                        if info.st_size > OWNER_SECRET_MAX_BYTES:
                            raise HTTPException(
                                status_code=422, detail="owner secret too large"
                            )
                        try:
                            data = os.read(fd, OWNER_SECRET_MAX_BYTES + 1)
                        except OSError:
                            continue
                    finally:
                        os.close(fd)
                    if len(data) > OWNER_SECRET_MAX_BYTES:
                        raise HTTPException(
                            status_code=422, detail="owner secret too large"
                        )
                    secrets[name] = data.decode("utf-8", errors="replace")
            finally:
                os.close(drop_fd)
        finally:
            os.close(bridge_fd)
    finally:
        os.close(root_fd)
    return secrets


def _resolve_server_id(config: ProvisionConfig) -> str:
    """This instance's stable id, resolved as the agent does (CHUTES_SERVER_ID, GCP instance id,
    hostname) so a token bound to the agent's server_id matches here."""
    if config.workload_only:
        document = json.loads(_read_regular_file("/run/chutes-gpu/registration.json", 65536))
        if document.get("state") != "completed" or not isinstance(document.get("server_id"), str):
            raise ValueError("GPU owner access requires completed authenticated registration")
        return document["server_id"]
    if config.server_id:
        return config.server_id
    try:
        request = urllib.request.Request(
            "http://metadata.google.internal/computeMetadata/v1/instance/id",
            headers={"Metadata-Flavor": "Google"},
        )
        with urllib.request.urlopen(
            request, timeout=2
        ) as response:  # nosec B310 - fixed internal URL
            instance_id = response.read().decode().strip()
        if instance_id:
            return f"gcp-{instance_id}"
    except Exception:  # nosec B110  # noqa: BLE001 - best-effort metadata fallback
        pass
    return socket.gethostname()


def _write_authorized_key(ssh_user: str, pubkey: str) -> str:
    pw = pwd.getpwnam(ssh_user)
    ssh_dir = Path(pw.pw_dir) / ".ssh"
    ssh_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    authorized = ssh_dir / "authorized_keys"
    # One-shot bootstrap: set (not append) so a re-provision replaces rather than accumulates keys.
    authorized.write_text(pubkey + "\n")
    os.chmod(authorized, 0o600)
    os.chmod(ssh_dir, 0o700)
    os.chown(ssh_dir, pw.pw_uid, pw.pw_gid)
    os.chown(authorized, pw.pw_uid, pw.pw_gid)
    return str(authorized)


def _write_owner_store_key(pubkey: str, root: str, placed_config_id: str) -> str:
    """Write the placed owner's key in place into <root>/<placed_config_id>/authorized_keys (the
    file is bind-mounted into the container, so its inode is kept). A missing store is an OSError
    (500): the agent creates it before the placement stamp is visible.
    """
    return write_owner_store_key(pubkey, root, placed_config_id)


def _owner_store_provisioned(root: str, placed_config_id: Optional[str]) -> bool:
    """The per-placement one-shot marker (set by _write_owner_store_key)."""
    if placed_config_id is None:
        return False
    return os.path.lexists(os.path.join(root, placed_config_id, ".provisioned"))


def _write_sentinel(path: str) -> None:
    """Mark a completed (one-shot) provision; a module function so tests can observe it."""
    Path(path).write_text(f"provisioned at {int(time.time())}\n")


def _write_secrets(secrets_dir: str, secrets: dict[str, str]) -> list[str]:
    base = Path(secrets_dir)
    base.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(base, 0o700)
    written: list[str] = []
    for name, value in secrets.items():
        path = base / name
        path.write_text(value)
        os.chmod(path, 0o600)
        written.append(name)
    return written


def _ssh_host_key_fingerprints(
    placed_config_id: Optional[str] = None,
    *,
    ssh_enabled: bool = False,
    bridge_root: str = "/run/chutes-jobssh",
    guest_root: str = "/etc/ssh",
) -> list[dict]:
    """Read at most three bounded regular public-key files from the current placement only.

    The caller holds the placement lock in a worker. No glob/listdir, symlink following or
    blocking FIFO reads: the bridge dirs are workload-owned and this service runs as root.
    """
    if placed_config_id is not None and (
        not ssh_enabled or not _CONFIG_ID_PATTERN.fullmatch(placed_config_id)
    ):
        return []
    keys: list[dict] = []
    root_fd = directory_fd = None
    try:
        root_fd = _open_dir_nofollow(bridge_root if placed_config_id else guest_root, None)
        directory_fd = _open_dir_nofollow(placed_config_id, root_fd) if placed_config_id else root_fd
        for kind in ("rsa", "ecdsa", "ed25519"):
            try:
                fd = os.open(
                    f"ssh_host_{kind}_key.pub",
                    os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC,
                    dir_fd=directory_fd,
                )
                try:
                    info = os.fstat(fd)
                    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > 16384:
                        continue
                    raw = os.read(fd, 16385)
                finally:
                    os.close(fd)
                if len(raw) > 16384:
                    continue
                parts = raw.decode("ascii").strip().split()
                if len(parts) < 2:
                    continue
                canonical = " ".join(parts[:2])
                serialization.load_ssh_public_key(canonical.encode("ascii"))
                blob = base64.b64decode(parts[1], validate=True)
                digest = base64.b64encode(hashlib.sha256(blob).digest()).decode().rstrip("=")
                keys.append({"type": parts[0], "fingerprint": f"SHA256:{digest}", "public_key": canonical})
            except (OSError, ValueError, UnicodeError, UnsupportedAlgorithm):
                continue
    except OSError:
        return []
    finally:
        if directory_fd is not None and directory_fd != root_fd:
            os.close(directory_fd)
        if root_fd is not None:
            os.close(root_fd)
    return keys


def _read_regular_file(path: str, limit: int) -> bytes:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > limit:
            raise ValueError("invalid local identity file")
        value = os.read(fd, limit + 1)
        if len(value) > limit:
            raise ValueError("local identity file exceeds its limit")
        return value
    finally:
        os.close(fd)


def _assert_guest_ops_binding(claims: dict, config: ProvisionConfig) -> None:
    """A ``guest_ops`` token must be bound to this registered boot: the saved enrollment's
    generation and this boot's attested SPKI."""
    try:
        registration = json.loads(_read_regular_file("/run/chutes-agent/model-a-registration.json", 4096))
        cert = x509.load_pem_x509_certificate(_read_regular_file(config.tls_cert_path, 65536))
        spki = cert.public_key().public_bytes(serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)
        digest = hashlib.sha256(spki).hexdigest()
        if (
            registration.get("server_id") != config.server_id
            or registration.get("enrollment_generation") != claims.get("enrollment_generation")
            or registration.get("attested_spki_sha256") != digest
            or claims.get("cert_spki_sha256") != digest
        ):
            raise ValueError("guest-ops enrollment or boot key changed")
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        raise HTTPException(status_code=401, detail="guest-ops token does not match this registered boot") from exc


def _assert_gpu_owner_binding(claims: dict, state: dict, config: ProvisionConfig) -> None:
    binding = state.get("placement_binding")
    if (claims.get("scope") != "workload_owner" or not valid_placement_binding(binding)
            or not valid_placement_binding(claims.get("placement_binding"))
            or claims.get("placement_binding") != binding):
        raise HTTPException(401, "managed GPU guest permits only current workload-owner access")
    try:
        cert = x509.load_pem_x509_certificate(_read_regular_file(config.tls_cert_path, 65536))
        spki = cert.public_key().public_bytes(serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)
        if binding["server_id"] != config.server_id or binding["cert_spki_sha256"] != hashlib.sha256(spki).hexdigest():
            raise ValueError("GPU placement certificate changed")
    except (OSError, ValueError, TypeError) as exc:
        raise HTTPException(401, "GPU owner authority does not match the current attested certificate") from exc


def build_app(
    config: ProvisionConfig,
    validator_pubkey_pem: str,
    *,
    image_keys: bool = False,
    volume_custody: bool = False,
) -> FastAPI:
    """The provisioning app. ``image_keys`` adds the tokenless ``POST /image-key`` and
    ``/volume-key``; ``volume_custody`` adds ``member_volume`` and ``volume-custody/v1`` to the
    status. Only the native service (``run``) sets them, never the BYOVM guest service."""
    server_id = config.server_id
    if not server_id:
        raise ValueError("provision service requires a resolved server identity")

    @contextlib.asynccontextmanager
    async def lifespan(_app):
        # The periodic reclaim runs for the life of the server (every embedding of this app).
        task = asyncio.create_task(_reclaim_loop()) if config.wg_enabled else None
        try:
            yield
        finally:
            if task is not None:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task

    app = FastAPI(
        title="chutes-provision",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )

    @app.exception_handler(PeerStateError)
    async def peer_state_unavailable(_request, _exc):
        return JSONResponse(status_code=503, content={"detail": "WireGuard placement authority is unavailable"})

    # Never echo an invalid request: FastAPI's default 422 repeats the input, so a peer that never
    # reads would make the service hold about three times what it sent until the send deadline.
    @app.exception_handler(RequestValidationError)
    async def invalid_request(_request, _exc):
        return JSONResponse(status_code=422, content={"detail": "invalid request"})

    # WireGuard peer -> overlay-IP map shared with chutes-agent (wg_peer_state). `wg set` mutates
    # the interface, so the lock is held across load -> wg -> save.
    peer_state = PeerState(config.wg_peer_state_path)
    wg_lock = asyncio.Lock()
    # Consumed token jtis for this boot, on the peer map's tmpfs so a service restart still refuses
    # them; used only inside _provision_locked.
    jti_registry = ConsumedJtiRegistry(config.consumed_jti_path)

    def _fence(claims: dict, state: dict) -> None:
        """Refuse a token the placement fence rejects on ``state``
        (``wg_peer_state.placement_rejection``); an isolated placement refuses every token first
        (403). Callers hold the peer-map lock.
        """
        if placement_isolated(state):
            raise HTTPException(status_code=403, detail=ISOLATED_ENDPOINT_REFUSED)
        reason = placement_rejection(claims, state, _LEEWAY_SECONDS)
        if reason is not None:
            raise HTTPException(status_code=401, detail=reason)
        if config.workload_only:
            _assert_gpu_owner_binding(claims, state, config)
        if claims.get("scope") == "guest_ops":
            if not config.guest_login:
                raise HTTPException(status_code=403, detail=GUEST_LOGIN_ABSENT)
            _assert_guest_ops_binding(claims, config)

    def _claims(
        token: str,
        consume: bool,
        registry: Optional[ConsumedJtiRegistry] = None,
        *,
        ssh_overlay: bool = False,
    ) -> dict:
        """Token checks without the map; with ``consume`` also the single-use jti (an unusable
        registry is a 503). An SSH-only token is a 403 unless ``ssh_overlay`` admits it."""
        try:
            claims = verify_provision_token(
                token,
                validator_pubkey_pem,
                server_id,
                consume=consume,
                registry=registry,
            )
        except TokenRegistryError as exc:
            logger.error(f"provisioning replay registry unavailable: {exc}")
            raise HTTPException(
                status_code=503,
                detail="provisioning replay registry is unavailable",
            )
        except TokenError as exc:
            raise HTTPException(status_code=401, detail=str(exc))
        if claims.get("overlay") is not None and not ssh_overlay:
            raise HTTPException(status_code=403, detail=SSH_OVERLAY_REFUSED)
        return claims

    async def _verify(token: str, consume: bool, *, ssh_overlay: bool = False) -> dict:
        """Token checks, then the fence on the current map, loaded under the lock in a worker
        thread (the agent holds that lock across its ``wg`` calls). Endpoints that mutate re-run the
        fence in their own locked section. ``ssh_overlay`` as in ``_claims``."""
        claims = _claims(token, consume, ssh_overlay=ssh_overlay)

        def check_current() -> None:
            with peer_state.lock():
                _fence(claims, peer_state.load())

        await asyncio.to_thread(check_current)
        return claims

    def _remove_peer_locked(
        state: dict, pubkey: str, live: Optional[set] = None
    ) -> bool:
        """Under the file lock: remove ``pubkey`` from wg, then its ``ssh_only_peers`` address,
        then from ``state`` (the caller saves). A failed step keeps the entry and its address for
        the next reclaim; returns whether it was dropped."""
        entry = state["peers"][pubkey]
        try:
            _wg_remove_peer(config, pubkey)
        except (subprocess.CalledProcessError, OSError) as exc:
            logger.warning(f"removal of WireGuard peer failed: {_stderr(exc)}")
            return False
        if ssh_only(entry):
            try:
                _nft_ssh_only_remove(entry["ip"])
            except (subprocess.CalledProcessError, OSError) as exc:
                logger.warning(
                    f"removal of an SSH-only peer address failed: {_stderr(exc)}"
                )
                return False
        if live is not None:
            live.discard(entry["ip"])
        drop_peers(state, [pubkey])
        return True

    def _reclaim_locked(
        state: dict,
        handshakes: dict[str, int],
        now: int,
        *,
        keep: Optional[str] = None,
        live: Optional[set] = None,
    ) -> bool:
        """Under the file lock: remove every reclaimable peer (``expired_idle_peers``) but ``keep``.
        True when the map changed (the caller saves)."""
        changed = False
        for pubkey in expired_idle_peers(
            state, handshakes, now, config.wg_peer_idle_reclaim_seconds
        ):
            if pubkey != keep and _remove_peer_locked(state, pubkey, live):
                changed = True
        return changed

    def _add_peer_locked(client_pubkey: str, claims: dict) -> str:
        """Under the file lock: fence, reclaim, allocate, `wg set`, save. One lock hold, so the
        agent's fence (stamp, then flush) never misses a peer added by a pre-placement token.

        An SSH-only peer's address enters ``ssh_only_peers`` before `wg set`, so it never sends
        unrestricted; if the set cannot be written, a new peer is not added and a re-presented one
        is removed.
        """
        overlay = claims.get("overlay")
        with peer_state.lock():
            state = peer_state.load()
            _fence(claims, state)
            if overlay == OVERLAY_SSH and state.get("ssh_enabled") is not True:
                # A job placed without SSH has no job sshd (its 2202, if any, is an application
                # port).
                raise HTTPException(
                    status_code=409,
                    detail="an SSH-only gateway peer needs a job placed with SSH",
                )
            now = int(time.time())
            try:
                live = parse_wg_allowed_ips(_wg_show(config, "allowed-ips"))
                handshakes = parse_wg_latest_handshakes(
                    _wg_show(config, "latest-handshakes")
                )
            except (subprocess.CalledProcessError, OSError) as exc:
                raise HTTPException(
                    status_code=503,
                    detail="WireGuard endpoint not available on this instance",
                ) from exc
            if _reclaim_locked(state, handshakes, now, keep=client_pubkey, live=live):
                peer_state.save(state)
            previous = dict(state["peers"].get(client_pubkey) or {}) or None
            try:
                client_ip = allocate(
                    state,
                    client_pubkey,
                    str(claims["jti"]),
                    int(claims["exp"]),
                    config.wg_overlay_cidr,
                    config.wg_overlay_server_ip,
                    live,
                    now,
                    overlay=overlay,
                )
            except PeerConflict as exc:
                raise HTTPException(status_code=409, detail=str(exc))
            except PoolExhausted:
                raise HTTPException(
                    status_code=503, detail="overlay address pool exhausted"
                )
            if overlay == OVERLAY_SSH:
                try:
                    _nft_ssh_only_add(client_ip)
                except (subprocess.CalledProcessError, OSError) as exc:
                    logger.error(
                        f"could not restrict an SSH-only gateway peer: {_stderr(exc)}"
                    )
                    if previous is not None:
                        state["peers"][client_pubkey] = previous
                        _remove_peer_locked(state, client_pubkey)
                        peer_state.save(state)
                    raise HTTPException(
                        status_code=503,
                        detail="the SSH-only gateway peer could not be restricted",
                    ) from exc
            try:
                _wg_set_peer(config, client_pubkey, client_ip)
            except subprocess.CalledProcessError as exc:
                if overlay == OVERLAY_SSH and previous is None:
                    with contextlib.suppress(subprocess.CalledProcessError, OSError):
                        _nft_ssh_only_remove(client_ip)
                raise HTTPException(
                    status_code=500,
                    detail=f"failed to add WireGuard peer: {(exc.stderr or '').strip()}",
                )
            try:
                peer_state.save(state)
            except (PeerStateError, ValueError, OSError):
                # A peer the map does not hold would escape every reclaim, so a new peer leaves
                # WireGuard and the set again; a re-presented one keeps its saved entry.
                if previous is None:
                    try:
                        _wg_remove_peer(config, client_pubkey)
                        if overlay == OVERLAY_SSH:
                            _nft_ssh_only_remove(client_ip)
                    except (subprocess.CalledProcessError, OSError) as exc:
                        logger.error(
                            "a WireGuard peer whose map save failed could not be removed: "
                            f"{_stderr(exc)}"
                        )
                raise
            return client_ip

    def _reclaim_pass() -> int:
        """One periodic reclaim pass under the peer-map lock (the caller holds ``wg_lock``); returns
        the number of peers removed (0 while the interface is not ready or unreadable)."""
        with peer_state.lock():
            state = peer_state.load()
            if state.get("interface_ready") is not True or not state["peers"]:
                return 0
            try:
                handshakes = parse_wg_latest_handshakes(
                    _wg_show(config, "latest-handshakes")
                )
            except (subprocess.CalledProcessError, OSError) as exc:
                logger.warning(
                    f"periodic WireGuard peer reclaim skipped: {_stderr(exc)}"
                )
                return 0
            before = len(state["peers"])
            if not _reclaim_locked(state, handshakes, int(time.time())):
                return 0
            peer_state.save(state)
            return before - len(state["peers"])

    async def reclaim_wg_peers() -> int:
        """One periodic reclaim pass under ``wg_lock`` and the peer-map lock."""
        async with wg_lock:
            return await asyncio.to_thread(_reclaim_pass)

    async def _reclaim_loop() -> None:
        while True:
            await asyncio.sleep(config.wg_peer_reclaim_interval_seconds)
            try:
                removed = await reclaim_wg_peers()
            except Exception as exc:  # noqa: BLE001 - the loop outlives any one pass
                logger.warning(
                    f"periodic WireGuard peer reclaim failed: {type(exc).__name__}"
                )
                continue
            if removed:
                logger.info(f"reclaimed {removed} expired WireGuard peer(s)")

    app.state.reclaim_wg_peers = reclaim_wg_peers

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok"}

    def _provisioned(state: dict) -> bool:
        """`provisioned` as the SDK reads it (skip /provision when true): the per-placement
        marker for a placed workload, the per-boot sentinel otherwise."""
        placed = _placed_config_id(state)
        if placed is not None:
            return _owner_store_provisioned(config.owner_store_root, placed)
        return Path(config.sentinel_path).exists()

    def _host_keys(state: dict) -> list[dict]:
        if config.workload_only and _placed_config_id(state) is None:
            return []
        return _ssh_host_key_fingerprints(
            _placed_config_id(state),
            ssh_enabled=state.get("ssh_enabled") is True,
            bridge_root=config.owner_secrets_root,
        )

    def _capabilities() -> list[str]:
        """``gateway-peer/v1``: SSH-only gateway peers are admitted. ``volume-custody/v1``: the
        tokened status carries ``member_volume``; ``volume-custody/v2``: and
        ``member_volume_approval_key``; ``volume-custody/v3``: and ``member_volume_key``, which a
        ``/volume-key`` 409 (``volume_key_applied``) carries too."""
        capabilities = []
        if config.wg_enabled and config.gateway_peer_enabled:
            capabilities.append(CAPABILITY_GATEWAY_PEER)
        if volume_custody:
            capabilities += [
                CAPABILITY_VOLUME_CUSTODY,
                CAPABILITY_VOLUME_APPROVAL_KEY,
                CAPABILITY_VOLUME_KEY_FACTS,
            ]
        return capabilities

    def _status_public(state: dict) -> dict:
        """The tokenless status: public fields only. Full host keys, because the SDK pins them
        into a temporary known_hosts (a fingerprint cannot be pinned there)."""
        return {
            "provisioned": _provisioned(state),
            "allow_reprovision": config.allow_reprovision,
            "server_id": server_id,
            "ssh_host_keys": _host_keys(state),
            "wireguard": _wg_info(config),
            "capabilities": _capabilities(),
        }

    def _status_placement(state: dict) -> dict:
        """The placement identifiers, only for a verified, fenced token. With ``volume_custody``
        also ``member_volume`` (``wg_peer_state.placement_volume_custody`` without the approval
        key, the record a ``volume-custody/v1`` client reads), ``member_volume_approval_key`` and
        ``member_volume_key`` (``member_volume_key()``: an owner-held volume only), each null without
        a record."""
        placement = {
            "placed_config_id": _placed_config_id(state),
            "placement_generation": state.get("placed_generation"),
            "enrollment_generation": state.get("placed_enrollment_generation"),
            "placement_binding": state.get("placement_binding"),
        }
        if volume_custody:
            record = placement_volume_custody(state)
            placement["member_volume"] = (
                None
                if record is None
                else {name: record[name] for name in VOLUME_CUSTODY_V1_FIELDS}
            )
            placement["member_volume_approval_key"] = (
                None if record is None else record["approval_key"]
            )
            placement["member_volume_key"] = member_volume_key(record)
        return placement

    def _applied_volume_key() -> Optional[dict]:
        """The placement's ``member_volume_key`` (None without an owner record or an unreadable map)."""
        try:
            with peer_state.lock():
                return member_volume_key(placement_volume_custody(peer_state.load()))
        except PeerStateError:
            return None

    def _status_public_locked() -> dict:
        with peer_state.lock():
            state = peer_state.load()
            if state.get("interface_ready") is not True:
                raise PeerStateError("WireGuard interface is not ready")
            return _status_public(state)

    def _status_locked(claims: dict) -> dict:
        """Full status for a verified token, fenced in the same lock hold as the read, so the
        identifiers are those of the token's placement (None on an idle map for guest_ops)."""
        with peer_state.lock():
            state = peer_state.load()
            if state.get("interface_ready") is not True:
                raise PeerStateError("WireGuard interface is not ready")
            _fence(claims, state)
            return {**_status_public(state), **_status_placement(state)}

    @app.get("/provision/status")
    async def status(authorization: str = Header(default="")) -> dict:
        """Tokenless: the public fields. With a bearer token (``consume=False``, fenced): also the
        placement identifiers."""
        if not authorization:
            return await asyncio.to_thread(_status_public_locked)
        claims = await _verify(_bearer(authorization), consume=False, ssh_overlay=True)
        return await asyncio.to_thread(_status_locked, claims)

    @app.get("/provision/owner-secrets")
    async def owner_secrets(authorization: str = Header(default="")) -> dict:
        """Secrets the placed workload published for its owner (e.g. the notebook token), from its
        bridge dir only. Re-readable with a fenced token (``consume=False``).
        """
        claims = await _verify(_bearer(authorization), consume=False)

        def _read() -> dict[str, str]:
            with peer_state.lock():
                state = peer_state.load()
                _fence(claims, state)
                return _read_owner_secrets(
                    config.owner_secrets_root, _placed_config_id(state)
                )

        return {"server_id": server_id, "secrets": await asyncio.to_thread(_read)}

    @app.post("/wg/peer")
    async def wg_peer(
        req: WgPeerRequest, authorization: str = Header(default="")
    ) -> dict:
        # consume=False: /wg/peer is idempotent per client key and follows /provision, which
        # consumed the token. One peer per token jti (409 otherwise).
        claims = await _verify(_bearer(authorization), consume=False, ssh_overlay=True)
        overlay = claims.get("overlay")
        if overlay is not None and CAPABILITY_GATEWAY_PEER not in _capabilities():
            raise HTTPException(
                status_code=403, detail="this guest offers no SSH-only gateway peer"
            )
        info = _wg_info(config)
        if not info:
            raise HTTPException(
                status_code=503,
                detail="WireGuard endpoint not available on this instance",
            )
        async with wg_lock:
            client_ip = await asyncio.to_thread(
                _add_peer_locked, req.client_pubkey, claims
            )
        logger.success(
            f"Added WireGuard peer for {server_id}: overlay_ip={client_ip}"
            + (f" overlay={overlay}" if overlay else "")
        )
        answer = {**info, "overlay_client_ip": client_ip}
        if overlay is not None:
            answer["overlay"] = overlay
        return answer

    def _record_guest_ops(claims: dict, req: "ProvisionRequest") -> None:
        """Runtime events: extend ``guest-ops`` before the guest login gets a key or a secret.
        Without the capability nothing is recorded; with it, a missing log or a refusing register
        refuses the request (503) and nothing is written."""
        from chutes_guest_common import runtime_event_log
        from chutes_guest_common import runtime_events as rt

        try:
            if not runtime_event_log.capability():
                return
            store = runtime_event_log.existing()
            key = (req.ssh_authorized_key or "").strip()
            store.extend(
                rt.GUEST_OPS,
                {
                    "boot_id": runtime_event_log.boot_id(),
                    "server_id": server_id,
                    "enrollment_generation": claims.get("enrollment_generation"),
                    "jti_sha256": hashlib.sha256(str(claims["jti"]).encode("utf-8")).hexdigest(),
                    "ssh_key_sha256": (
                        hashlib.sha256(key.encode("utf-8")).hexdigest() if key else None
                    ),
                    "secrets": bool(req.secrets),
                },
            )
        except Exception as exc:  # noqa: BLE001 - no event, no write
            logger.error(f"guest access refused: the runtime register did not take it ({type(exc).__name__})")
            raise HTTPException(
                status_code=503,
                detail="guest access refused: the runtime register did not record it",
            ) from None

    def _provision_locked(
        token: str, claims: dict, req: ProvisionRequest, result: dict, *, memory_only: bool = False
    ) -> dict:
        """One critical section under the shared peer-map flock, in a worker thread: fence,
        one-shot check, single-use jti (burnt only after both pass), every write and the sentinel.
        The agent's placement fence takes the same lock, so a placement is ordered entirely before
        or after this request. The flock is per open file description: nothing here may take it
        again.
        """
        with peer_state.lock():
            state = peer_state.load()
            _fence(claims, state)
            placed = _placed_config_id(state)
            guest_login = placed is None and claims.get("scope") == "guest_ops"
            if memory_only and (not config.workload_only or not placed or state.get("placement_binding", {}).get("schema") not in {"chutes.vm-placement.v1", "chutes.vm-placement.v2"}):
                raise HTTPException(403, "Memory key provisioning requires the current VM placement")
            if config.workload_only and (guest_login or placed is None or req.secrets):
                raise HTTPException(403, "managed GPU guest has no guest-administration interface")
            if placed is not None and not guest_login and req.secrets:
                raise HTTPException(
                    status_code=400,
                    detail="guest secrets are not available for a placed workload",
                )
            if placed is not None and not guest_login:
                already = _owner_store_provisioned(config.owner_store_root, placed)
            else:
                already = Path(config.sentinel_path).exists()
            if already and not config.allow_reprovision:
                raise HTTPException(
                    status_code=409,
                    detail="instance already provisioned (one-shot); reboot for a fresh instance",
                )
            _claims(token, consume=True, registry=jti_registry)
            result["reprovision"] = already
            if guest_login:
                _record_guest_ops(claims, req)
            try:
                if req.ssh_authorized_key and placed is not None:
                    # The placed workload's job sshd (:2202, read-only mount of the store).
                    result["authorized_keys"] = _write_owner_store_key(
                        req.ssh_authorized_key, config.owner_store_root, placed
                    )
                if req.ssh_authorized_key and guest_login:
                    # Guest login account (:22 + sudo): an idle boot's guest_ops token only.
                    result["authorized_keys"] = _write_authorized_key(
                        config.ssh_user, req.ssh_authorized_key
                    )
                if req.secrets:
                    result["secrets"] = _write_secrets(config.secrets_dir, req.secrets)
            except KeyError:
                raise HTTPException(
                    status_code=500,
                    detail=f"ssh user {config.ssh_user!r} does not exist",
                )
            except OSError as exc:
                raise HTTPException(
                    status_code=500, detail=f"provisioning write failed: {exc}"
                )
            if guest_login:
                _write_sentinel(config.sentinel_path)
            if memory_only and not req.ssh_authorized_key:
                _write_sentinel(str(Path(config.owner_store_root) / placed / ".provisioned"))
            result["placed_config_id"] = placed
            result["placement_generation"] = state.get("placed_generation")
            result["enrollment_generation"] = state.get("placed_enrollment_generation")
            result["placement_binding"] = state.get("placement_binding")
            result["ssh_host_keys"] = _host_keys(state)
            return result

    @app.post("/provision")
    async def provision(
        req: ProvisionRequest, authorization: str = Header(default="")
    ) -> dict:
        token = _bearer(authorization)
        # Outside the lock: token and request shape only; the rest runs in _provision_locked.
        claims = _claims(token, consume=False)
        if not req.ssh_authorized_key and not req.secrets:
            raise HTTPException(
                status_code=400,
                detail="nothing to provision (ssh_authorized_key and/or secrets)",
            )
        result: dict = {"status": "provisioned"}
        result = await asyncio.to_thread(_provision_locked, token, claims, req, result)
        logger.success(
            f"Provisioned instance {server_id}: "
            f"ssh_key={'yes' if req.ssh_authorized_key else 'no'} secrets={len(req.secrets)}"
        )
        return result

    async def provision_vm_keys(req: ProvisionRequest, authorization: str) -> dict:
        # An internal measured-service entrypoint, never an empty public provision request.
        token = _bearer(authorization)
        claims = _claims(token, consume=False)
        return await asyncio.to_thread(_provision_locked, token, claims, req,
                                      {"status": "provisioned"}, memory_only=True)

    app.state.provision_vm_keys = provision_vm_keys

    if image_keys:
        key_store = image_key_handoff.ImageKeyStore(config.image_key_root)
        key_limits = ImageKeyLimits()
        app.state.image_key_limits = key_limits

        @app.post("/image-key")
        async def image_key(request: Request) -> JSONResponse:
            """An owner's image key for a launch awaiting it: tokenless, accepted (202) only for an
            unencrypted key whose SPKI sha256 equals the launch's signed ``recipient_spki_sha256``
            (``image_keys.offer_key``). The key and body are never logged or echoed."""
            now = key_limits.clock()
            source = request.client.host if request.client is not None else ""
            if not key_limits.allow_source(source, now):
                return JSONResponse(status_code=429, content={"detail": "rate_limited"})
            body = await request.body()
            if len(body) > IMAGE_KEY_BODY_LIMIT_BYTES:
                return JSONResponse(
                    status_code=413, content={"detail": image_key_handoff.KEY_INVALID}
                )
            parsed = _image_key_request(body)
            del body
            if parsed is None:
                return JSONResponse(
                    status_code=422, content={"detail": image_key_handoff.KEY_INVALID}
                )
            config_id, private_key_pem = parsed
            if key_limits.source_locked(source, config_id, now):
                return JSONResponse(status_code=429, content={"detail": "rate_limited"})
            outcome = await asyncio.to_thread(
                image_key_handoff.offer_key,
                key_store,
                config_id,
                private_key_pem,
                now=time.time(),
            )
            del private_key_pem, parsed
            if outcome in (image_key_handoff.KEY_INVALID, image_key_handoff.KEY_MISMATCH):
                key_limits.failed(source, config_id, now)
            if outcome != image_key_handoff.NO_AWAITING_LAUNCH:
                # Only a config_id that names an awaiting launch reaches here (pattern-checked).
                logger.info(f"image key for {config_id}: {outcome}")
            if outcome == image_key_handoff.ACCEPTED:
                return JSONResponse(status_code=202, content={"status": outcome})
            return JSONResponse(
                status_code=_IMAGE_KEY_STATUS[outcome], content={"detail": outcome}
            )

        volume_store = volume_key_handoff.VolumeKeyStore(config.volume_key_root)
        volume_limits = ImageKeyLimits()
        app.state.volume_key_limits = volume_limits

        @app.post("/volume-key")
        async def volume_key(request: Request) -> JSONResponse:
            """An owner's key for a container volume a placement awaits: ``{config_id,
            storage_uuid, key}`` (base64url, 32 bytes). Tokenless; 202 when the key matches the
            signed ``key_check``, 404 when nothing awaits, 409 once applied or before a key check
            exists, 422 malformed or wrong, 429 rate-limited. The key is never logged or echoed."""
            now = volume_limits.clock()
            source = request.client.host if request.client is not None else ""
            if not volume_limits.allow_source(source, now):
                return JSONResponse(status_code=429, content={"detail": "rate_limited"})
            body = await request.body()
            parsed = volume_key_handoff.parse_request(body)
            del body
            if parsed is None:
                return JSONResponse(
                    status_code=422, content={"detail": volume_key_handoff.KEY_INVALID}
                )
            config_id, storage_uuid, key = parsed
            if volume_limits.source_locked(source, config_id, now):
                return JSONResponse(status_code=429, content={"detail": "rate_limited"})
            outcome = await asyncio.to_thread(
                volume_key_handoff.offer_key,
                volume_store,
                config_id,
                storage_uuid,
                key,
                now=time.time(),
            )
            del key, parsed
            if outcome in (volume_key_handoff.KEY_INVALID, volume_key_handoff.KEY_MISMATCH):
                volume_limits.failed(source, config_id, now)
            if outcome != volume_key_handoff.NO_AWAITING_LAUNCH:
                logger.info(f"volume key for {config_id}: {outcome}")
            if outcome == volume_key_handoff.ACCEPTED:
                return JSONResponse(status_code=202, content={"status": outcome})
            content = {"detail": outcome}
            if outcome == volume_key_handoff.KEY_APPLIED and volume_custody:
                # The applied key's custody facts (null while the agent is still applying it).
                content["member_volume_key"] = await asyncio.to_thread(_applied_volume_key)
            return JSONResponse(status_code=_VOLUME_KEY_STATUS[outcome], content=content)

    # Every embedding refuses a request body above 256 KiB with 413 before routing (chunked
    # included).
    app.add_middleware(RequestBodyLimit, maximum=PROVISION_BODY_LIMIT_BYTES)
    return app


# No limit_concurrency: uvicorn counts a connection before its first request, so a cap would let
# request-less connections make every route answer 503 to the owner.
PROVISION_BODY_LIMIT_BYTES = 262144
PROVISION_KEEPALIVE_SECONDS = 5

# Secrets and the sentinel live on guest-memory tmpfs: the host-backed scratch disk's sector tags
# give no freshness within a boot, so the host could replay a pre-provision state.
PROVISION_STATE_ROOT = Path("/run/chutes-provision")
PROVISION_STATE_TMPFS_BYTES = 16 * 1024 * 1024


def _mount_provision_state_tmpfs() -> None:
    from chutes_guest_common.private_tmpfs import ensure_private_tmpfs

    ensure_private_tmpfs(PROVISION_STATE_ROOT, PROVISION_STATE_TMPFS_BYTES)


def run() -> None:
    _mount_provision_state_tmpfs()
    config = ProvisionConfig()
    config.server_id = _resolve_server_id(config)
    pubkey_path = Path(config.validator_pubkey_path)
    if not pubkey_path.is_file():
        raise SystemExit(
            f"validator public key not found at {pubkey_path}; it must be baked + measured into the image"
        )
    validator_pubkey_pem = pubkey_path.read_text()
    logger.info(
        f"chutes-provision starting: server_id={config.server_id} "
        f"bind={config.bind_address}:{config.port} reprovision={config.allow_reprovision}"
    )
    app = build_app(config, validator_pubkey_pem, image_keys=True, volume_custody=True)
    uvicorn.run(
        app,
        host=config.bind_address,
        port=config.port,
        ssl_certfile=config.tls_cert_path,
        ssl_keyfile=config.tls_key_path,
        log_level="info",
        timeout_keep_alive=PROVISION_KEEPALIVE_SECONDS,
    )


if __name__ == "__main__":
    run()
