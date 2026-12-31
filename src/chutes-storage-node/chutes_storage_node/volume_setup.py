"""Open the storage guest's persistent, attestation-keyed LUKS data volume (unit
chutes-storage-data-setup, after chutes-agent registers).

The validator releases the passphrase (POST /luks/attest) only after re-verifying a fresh TDX quote
or SEV-SNP report against the pinned storage-guest measurement; the quote binds the tagged LUKS
report_data slot (the nonce chutes-agent wrote to /run/chutes/luks-quote-nonce) and the attested
serving certificate. The guest keeps the passphrase in memory only. The disk with virtio serial
``chutes-cache`` is opened (formatted only while the validator holds no promoted key for it) and
mounted at data_dir; the run then confirms the generation.

The volume is LUKS2 with per-sector integrity (``STORAGE_INTEGRITY_POLICY``); object payloads are
sealed separately. The header is read once into guest memory, validated against ``luks_policy``
and opened with ``--header`` on that copy; its digest is reported at attest and at confirm.

A first format wipes the whole volume and can outlive the confirm capability, so the run re-attests
the same lease under a fresh nonce after a format and on a 401/403 at confirm
(``CHUTEFS_LUKS_CONFIRM_REFRESH_ATTEMPTS``).
"""

import asyncio
import base64
import json
import os
import re
import shutil
import ssl
import subprocess  # nosec B404 - fixed-argv cryptsetup/mount, no shell
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from urllib.parse import quote as urlquote

import httpx
from loguru import logger
from chutes_guest_common import luks_policy, report_data_tags
from chutes_guest_common.luks_policy import STORAGE_INTEGRITY_POLICY, HeaderCopy

from chutes_guest_services.exceptions import AttestationException
from chutes_guest_services.providers.base import detect_tee_type, get_quote_provider
from chutes_storage_node.config import StorageNodeConfig
from chutes_storage_node.store import MODEL_IMAGE_STAGING, MODEL_IMAGES_DIRNAME

DEVICE = "/dev/disk/by-id/virtio-chutes-cache"
MAPPER_NAME = "chutefs-data"
VOLUME_NAME = "chutefs-data"  # the volume name the validator's /luks routes accept
NONCE_FILE = "/run/chutes/luks-quote-nonce"
# The validator's quote nonce is secrets.token_hex(32); anything else is a partial write.
_NONCE_PATTERN = re.compile(r"[0-9a-f]{64}")
NONCE_WAIT_SECONDS = 180
NONCE_POLL_SECONDS = 2
CONFIRM_RETRY_DELAY_SECONDS = 10
REFUSAL_POST_TIMEOUT_SECONDS = 10
# The fixed codes a setup run reports to /luks/refusal once it holds a lease.
REFUSAL_REASONS = frozenset(
    {
        "generation_stale",
        "generation_future",
        "generation_fork",
        "generation_unreadable",
        "header_removed",
        "header_changed_after_attest",
        "lease_changed",
        "format_failed",
        "open_failed",
        "active_table",
        "filesystem_failed",
        "mount_failed",
        "confirm_failed",
        "checkpoint_header_changed",
        "checkpoint_generation_mismatch",
        "other",
    }
)


def _run(argv, **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(argv, capture_output=True, text=True, **kwargs)  # nosec B603


def _is_luks(device: str) -> bool:
    return _run(["cryptsetup", "isLuks", device]).returncode == 0


def _invalidate_nonce() -> None:
    """Remove the consumed single-use luks_quote_nonce so a retry waits for a fresh one."""
    try:
        os.unlink(NONCE_FILE)
    except OSError:
        pass


def _cert_bound_headers(config: StorageNodeConfig, headers: dict) -> dict:
    """Attach the attested certificate as a header when ``CHUTES_SEND_CLIENT_CERT_HEADER`` is set.

    The image's measured ``agent.env`` sets it to false, so the mTLS handshake proves possession;
    a development build sets it for a validator front that terminates server TLS only.
    """
    result = dict(headers)
    if config.send_client_cert_header:
        with open(config.cert_path) as fp:
            result["X-Client-Cert"] = urlquote(fp.read())
    return result


def _luks_open(device: str, key: str, copy: HeaderCopy) -> bool:
    """Open the data device with the validated in-memory header; never re-parse the host copy."""
    p = subprocess.run(  # nosec B603 B607 - fixed cryptsetup argv
        luks_policy.open_argv(device, MAPPER_NAME, copy, batch_mode=True),
        input=key.encode(),
        capture_output=True,
        pass_fds=(copy.memfd,),
    )
    return p.returncode == 0


def _luks_format(device: str, key: str) -> bool:
    """Format with the integrity policy: tag wipe on (every sector written), journal kept."""
    fmt = subprocess.run(  # nosec B603 B607 - fixed cryptsetup argv
        luks_policy.format_argv(device, STORAGE_INTEGRITY_POLICY),
        input=key.encode(),
        capture_output=True,
    )
    if fmt.returncode != 0:
        logger.error(f"luksFormat failed: {fmt.stderr.decode()[:200]}")
        return False
    return True


def _make_filesystem() -> bool:
    mk = _run(["mkfs.ext4", "-q", "-F", f"/dev/mapper/{MAPPER_NAME}"])
    if mk.returncode != 0:
        logger.error(f"mkfs.ext4 failed: {mk.stderr[:200]}")
        return False
    return True


def _mount(data_dir: str) -> bool:
    os.makedirs(data_dir, exist_ok=True)
    return (
        _run(
            [
                "mount",
                "-o",
                "nosuid,nodev,errors=remount-ro",
                f"/dev/mapper/{MAPPER_NAME}",
                data_dir,
            ]
        ).returncode
        == 0
    )


def _is_mounted(data_dir: str) -> bool:
    return _run(["mountpoint", "-q", data_dir]).returncode == 0


def _mapper_exists() -> bool:
    return os.path.exists(f"/dev/mapper/{MAPPER_NAME}")


def _unmount(data_dir: str) -> bool:
    result = _run(["umount", data_dir])
    if result.returncode != 0:
        logger.error(f"Failed to unmount {data_dir}: {result.stderr[:200]}")
        return False
    return True


def _luks_close() -> bool:
    result = _run(["cryptsetup", "luksClose", MAPPER_NAME])
    if result.returncode != 0:
        logger.error(
            f"Failed to close /dev/mapper/{MAPPER_NAME}: {result.stderr[:200]}"
        )
        return False
    return True


@dataclass(frozen=True)
class LuksGenerationLease:
    current_key: Optional[str]
    next_key: str
    confirm_nonce: str
    generation: int
    confirmed_generation: int
    lease_reused: bool


def _validator_ssl_context(config: StorageNodeConfig) -> ssl.SSLContext:
    """Build one TLS context that both verifies the validator (the pinned CA, else the system trust
    store; verification is never off) and presents the guest certificate."""
    context = ssl.create_default_context(cafile=config.ca_path or None)
    context.load_cert_chain(certfile=config.cert_path, keyfile=config.key_path)
    return context


def _device_observation(device):
    result = _run(["blockdev", "--getsize64", device])
    if result.returncode != 0:
        raise RuntimeError("storage device size could not be observed")
    with open(device, "rb", buffering=0) as stream:
        head = stream.read(1048576)
    return {
        "is_luks": _is_luks(device),
        "size_bytes": int(result.stdout.strip()),
        "head_zero": len(head) == 1048576 and head == bytes(1048576),
    }


def _read_header_region(device: str) -> bytes:
    """One read of the policy-sized header region from the host device into guest memory."""
    with open(device, "rb", buffering=0) as stream:
        fd = stream.fileno()
        return luks_policy.read_header_region(
            lambda length, offset: os.pread(fd, length, offset),
            STORAGE_INTEGRITY_POLICY,
        )


def _inspect_header(device: str) -> HeaderCopy:
    """Read the header once, dump the in-memory copy and validate it against the fixed policy.

    Raises ``LuksPolicyError`` (reason code in ``.code``) or ``RuntimeError``; the copy is closed
    on failure and returned validated (``copy.facts`` set) on success.
    """
    copy = HeaderCopy.from_region(_read_header_region(device), STORAGE_INTEGRITY_POLICY)
    try:
        dumped = _run(luks_policy.dump_argv(copy), pass_fds=(copy.memfd,))
        if dumped.returncode != 0:
            raise RuntimeError(
                "ChuteFS LUKS header metadata could not be dumped from the copy"
            )
        copy.validate(json.loads(dumped.stdout))
    except Exception:
        copy.close()
        raise
    return copy


def _reprobe_header(device: str, copy: HeaderCopy) -> bool:
    """Cheap post-lease check that the device still carries the header the guest attested."""
    if not _is_luks(device):
        return False
    with open(device, "rb", buffering=0) as stream:
        head = os.pread(stream.fileno(), 4096, 0)
    return head == copy.region[:4096]


def _assert_active(copy: HeaderCopy) -> None:
    """Require the live mappings to match the validated copy before mkfs/mount: the dm-crypt
    mapping on its private dm-integrity device, then that device's table."""
    status = _run(luks_policy.status_argv(MAPPER_NAME, copy), pass_fds=(copy.memfd,))
    if status.returncode != 0:
        raise RuntimeError("ChuteFS LUKS mapping status is unavailable")
    crypt_table = _run(luks_policy.crypt_table_argv(MAPPER_NAME))
    if crypt_table.returncode != 0:
        raise RuntimeError("ChuteFS dm-crypt table is unavailable")
    luks_policy.assert_status(
        status.stdout,
        STORAGE_INTEGRITY_POLICY,
        DEVICE,
        copy.facts,
        crypt_table=crypt_table.stdout,
    )
    table = _run(luks_policy.integrity_table_argv(MAPPER_NAME))
    if table.returncode != 0:
        raise RuntimeError("ChuteFS dm-integrity table is unavailable")
    luks_policy.assert_integrity_status(
        table.stdout, STORAGE_INTEGRITY_POLICY, DEVICE, copy.facts
    )


def _attest_for_key(
    config: StorageNodeConfig,
    nonce: str,
    observation: dict,
    identity: Optional[dict] = None,
) -> LuksGenerationLease:
    """Call POST /servers/{server_id}/luks/attest for the chutefs-data passphrase.

    ``observation`` is the pre-request device observation and ``identity`` the header copy's
    identity block (present exactly when the device is LUKS). The response carries one
    validator-allocated generation and its confirmed floor; ``current`` is None while a first-format
    passphrase awaits promotion.
    """
    tee_type = detect_tee_type() or "tdx"
    provider = get_quote_provider(tee_type)
    # report_data[0:32] is the tagged LUKS slot sha256(chutes-report-data/luks-v1\0 ||
    # luks_quote_nonce); the validator refuses the untagged derivation.
    quote = asyncio.run(
        provider.get_quote(
            nonce, cert_path=config.cert_path, tag=report_data_tags.tag("luks")
        )
    )
    cert_chain = getattr(provider, "last_cert_chain", None)
    body = {
        "quote": base64.b64encode(quote).decode(),
        "tee_type": tee_type,
        "volumes": [VOLUME_NAME],
        "device_observation": observation,
    }
    if identity is not None:
        body["volume_identity"] = {VOLUME_NAME: identity}
    if cert_chain:
        body["snp_cert_chain"] = base64.b64encode(cert_chain).decode()
    headers = _cert_bound_headers(
        config,
        {
            "X-Quote-Nonce": nonce,
        },
    )

    with httpx.Client(
        base_url=config.api_base(),
        verify=_validator_ssl_context(config),
        timeout=60.0,
    ) as client:
        resp = client.post(
            f"/servers/{config.server_id}/luks/attest",
            json=body,
            headers=headers,
        )
        resp.raise_for_status()
        data = resp.json()
        forbidden_key_fields = {"key", "k3s_encryption_key"}.intersection(data)
        if forbidden_key_fields:
            raise RuntimeError(
                "Storage LUKS response violated its scoped capability by returning "
                f"{sorted(forbidden_key_fields)}."
            )
        volumes = data.get("volumes")
        if not isinstance(volumes, dict) or set(volumes) != {VOLUME_NAME}:
            raise RuntimeError(
                f"Storage LUKS response must contain exactly the {VOLUME_NAME!r} volume."
            )
        vol = volumes[VOLUME_NAME]
        if not isinstance(vol, dict):
            raise RuntimeError("Storage LUKS volume entry must be an object.")
        current = vol.get("current")
        next_key = vol.get("next")
        confirm_nonce = data.get("confirm_nonce")
        generation = vol.get("generation")
        confirmed_generation = vol.get("confirmed_generation")
        lease_reused = vol.get("lease_reused")
        if current is not None and not isinstance(current, str):
            raise RuntimeError("Storage LUKS current passphrase has an invalid type.")
        if not isinstance(next_key, str) or not next_key:
            raise RuntimeError("Storage LUKS response is missing the next passphrase.")
        if not isinstance(confirm_nonce, str) or not confirm_nonce:
            raise RuntimeError("Storage LUKS response is missing the confirm nonce.")
        if (
            not isinstance(generation, int)
            or isinstance(generation, bool)
            or generation < 1
        ):
            raise RuntimeError(
                "Storage LUKS response has an invalid issued generation."
            )
        if (
            not isinstance(confirmed_generation, int)
            or isinstance(confirmed_generation, bool)
            or confirmed_generation < 0
        ):
            raise RuntimeError(
                "Storage LUKS response has an invalid confirmed generation."
            )
        if generation != confirmed_generation + 1:
            raise RuntimeError(
                "Storage LUKS issued generation does not exactly follow the confirmed generation."
            )
        if not isinstance(lease_reused, bool):
            raise RuntimeError(
                "Storage LUKS response has an invalid lease_reused flag."
            )
        return LuksGenerationLease(
            current_key=current,
            next_key=next_key,
            confirm_nonce=confirm_nonce,
            generation=generation,
            confirmed_generation=confirmed_generation,
            lease_reused=lease_reused,
        )


def _confirm(
    config: StorageNodeConfig,
    confirm_nonce: str,
    rotated: bool,
    generation: int,
    identity: Optional[dict] = None,
    *,
    disk_generation: Optional[int] = None,
    luks_integrity: Optional[str] = None,
    accepted_results: frozenset = frozenset(
        {"promoted", "confirmed", "already_confirmed"}
    ),
) -> None:
    """POST /luks/confirm: the generation, the header copy's identity block, the generation read
    from the volume before this run wrote and the integrity shape (all required; a missing value
    raises before any request). ``accepted_results`` narrows the acknowledged outcomes. HTTP errors
    raise ``httpx.HTTPStatusError``, a malformed or unacknowledged 2xx body ``RuntimeError``.
    """
    if identity is None:
        raise RuntimeError(
            "Storage LUKS confirm has no in-memory header identity to report."
        )
    if (
        not isinstance(disk_generation, int)
        or isinstance(disk_generation, bool)
        or disk_generation < 0
    ):
        raise RuntimeError("Storage LUKS confirm has no valid disk generation.")
    if luks_integrity != "hmac-sha256":
        raise RuntimeError("Storage LUKS confirm has no valid integrity shape.")
    headers = _cert_bound_headers(
        config,
        {
            "X-Confirm-Nonce": confirm_nonce,
        },
    )
    body = {
        "volumes": {
            VOLUME_NAME: {
                "rotated": rotated,
                "generation": generation,
                **identity,
                "disk_generation": disk_generation,
                "luks_integrity": luks_integrity,
            }
        }
    }
    with httpx.Client(
        base_url=config.api_base(),
        verify=_validator_ssl_context(config),
        timeout=30.0,
    ) as client:
        resp = client.post(
            f"/servers/{config.server_id}/luks/confirm",
            json=body,
            headers=headers,
        )
        resp.raise_for_status()
        data = resp.json()
        volume_result = (data.get("volumes") or {}).get(VOLUME_NAME)
        if data.get("status") != "confirmed" or not isinstance(volume_result, dict):
            raise RuntimeError("Storage LUKS confirm response is malformed.")
        if volume_result.get("result") not in accepted_results:
            raise RuntimeError(
                "Storage LUKS confirm did not acknowledge the generation."
            )
        if volume_result.get("generation") != generation:
            raise RuntimeError(
                "Storage LUKS confirm acknowledged a different generation."
            )


# The volume's validator-issued generation, accepted only on an exact confirmed/leased transition.
# It fences volume opens only, not writes after the mount is ready (the tracker hashes cover those).
GENERATION_FILE = ".chutefs-epoch"
INCARNATION_FILE = ".chutefs-incarnation"


def load_storage_incarnation(data_dir: str) -> str:
    """Read and validate the durable identity stored inside the encrypted filesystem."""
    path = os.path.join(data_dir, INCARNATION_FILE)
    try:
        raw = Path(path).read_text().strip()
        canonical = str(uuid.UUID(raw))
    except (OSError, ValueError, AttributeError) as exc:
        raise RuntimeError(
            f"Failed to read a valid ChuteFS storage incarnation from {path}: {exc}"
        ) from exc
    if raw != canonical:
        raise RuntimeError(
            f"ChuteFS storage incarnation in {path} is not canonical: {raw!r}"
        )
    return canonical


def _ensure_storage_incarnation(data_dir: str) -> str:
    """Create the encrypted-volume incarnation once, with durable atomic persistence."""
    path = os.path.join(data_dir, INCARNATION_FILE)
    if os.path.exists(path):
        return load_storage_incarnation(data_dir)
    incarnation = str(uuid.uuid4())
    tmp = path + ".tmp"
    # A crash may leave only the temporary file. Rewriting it is safe: no incarnation became
    # authoritative until the atomic rename, and this oneshot is the sole writer.
    with open(tmp, "w") as fp:
        fp.write(incarnation)
        fp.flush()
        os.fsync(fp.fileno())
    os.replace(tmp, path)
    dir_fd = os.open(data_dir, os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)
    return incarnation


def _read_disk_generation(data_dir: str) -> int:
    path = os.path.join(data_dir, GENERATION_FILE)
    if not os.path.exists(path):
        return 0
    try:
        with open(path) as fp:
            generation = int(fp.read().strip())
    except (OSError, ValueError) as exc:
        raise RuntimeError(
            f"Failed to read a valid ChuteFS disk generation from {path}: {exc}"
        ) from exc
    if generation < 0:
        raise RuntimeError(f"ChuteFS disk generation cannot be negative: {generation}")
    return generation


def _write_disk_generation(data_dir: str, generation: int) -> None:
    """Atomically persist the issued generation inside the encrypted volume, then fsync."""
    path = os.path.join(data_dir, GENERATION_FILE)
    tmp = path + ".tmp"
    with open(tmp, "w") as fp:
        fp.write(str(generation))
        fp.flush()
        os.fsync(fp.fileno())
    os.replace(tmp, path)
    dir_fd = os.open(data_dir, os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def _validate_disk_generation(disk_generation: int, lease: LuksGenerationLease) -> None:
    if disk_generation == lease.confirmed_generation:
        return
    if lease.lease_reused and disk_generation == lease.generation:
        return
    raise RuntimeError(
        f"ChuteFS disk generation {disk_generation} is not the exact confirmed generation "
        f"{lease.confirmed_generation}, nor an authorized retry of issued generation "
        f"{lease.generation}. Refusing stale, future, or same-generation fork state."
    )


def classify_disk_generation(
    disk_generation: int, lease: LuksGenerationLease
) -> Optional[str]:
    """The refusal code for a disk generation the lease does not authorize, else ``None``.

    Classified from values, never from an error message: below the confirmed floor is a stale
    volume (a restore), the issued generation without a reissued lease is a fork, anything above
    the issued generation is from the future.
    """
    if disk_generation == lease.confirmed_generation:
        return None
    if lease.lease_reused and disk_generation == lease.generation:
        return None
    if disk_generation < lease.confirmed_generation:
        return "generation_stale"
    if disk_generation == lease.generation:
        return "generation_fork"
    return "generation_future"


class _SetupRefused(RuntimeError):
    """A classified end of a setup run after a key was leased (fixed ``reason`` code)."""

    def __init__(
        self, reason: str, message: str, *, disk_generation: Optional[int] = None
    ):
        if reason not in REFUSAL_REASONS:
            raise ValueError(f"unknown refusal reason {reason!r}")
        super().__init__(message)
        self.reason = reason
        self.disk_generation = disk_generation


def _report_refusal(
    config: StorageNodeConfig,
    confirm_nonce: str,
    reason: str,
    generation: int,
    disk_generation: Optional[int] = None,
) -> bool:
    """POST /servers/{id}/luks/refusal best-effort under a confirm capability; never raises.

    Fixed codes and numbers only. A 401/403 is logged, not refreshed (the unit's retry re-attests).
    Returns whether it was recorded.
    """
    if reason not in REFUSAL_REASONS:
        reason = "other"
    entry: dict = {"reason": reason, "generation": generation}
    if (
        isinstance(disk_generation, int)
        and not isinstance(disk_generation, bool)
        and disk_generation >= 0
    ):
        entry["disk_generation"] = disk_generation
    try:
        headers = _cert_bound_headers(config, {"X-Confirm-Nonce": confirm_nonce})
        with httpx.Client(
            base_url=config.api_base(),
            verify=_validator_ssl_context(config),
            timeout=REFUSAL_POST_TIMEOUT_SECONDS,
        ) as client:
            response = client.post(
                f"/servers/{config.server_id}/luks/refusal",
                json={"volumes": {VOLUME_NAME: entry}},
                headers=headers,
            )
            response.raise_for_status()
    except Exception as exc:  # noqa: BLE001 - reporting never masks the setup outcome
        logger.warning(f"ChuteFS refusal report ({reason}) was not recorded: {exc}")
        return False
    logger.warning(f"ChuteFS refusal reported to the validator: {reason}")
    return True


def _read_nonce_file() -> Optional[str]:
    try:
        with open(NONCE_FILE) as fp:
            return fp.read().strip()
    except OSError:
        return None


def _wait_for_nonce(refused: set) -> Optional[str]:
    """Wait up to 180 s for a usable quote nonce: 64 lowercase hex, never one in ``refused``.

    The agent writes the file non-atomically, so an empty or partial read is polled again and
    never consumed. The run's initial wait passes an empty set; a refresh passes every nonce the
    run sent and whatever the file held before the refresh deleted it.
    """
    deadline = time.monotonic() + NONCE_WAIT_SECONDS
    while True:
        value = _read_nonce_file()
        if (
            value is not None
            and _NONCE_PATTERN.fullmatch(value)
            and value not in refused
        ):
            return value
        if time.monotonic() > deadline:
            return None
        time.sleep(NONCE_POLL_SECONDS)


def _status_code(exc: BaseException) -> Optional[int]:
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code
    return None


class _SetupRun:
    """The post-attest state of one setup run: the held lease, its capability and the budget."""

    def __init__(
        self,
        config: StorageNodeConfig,
        lease: LuksGenerationLease,
        refused_nonces: set,
    ):
        self.config = config
        self.held = lease
        self.refused_nonces = refused_nonces
        self.refreshes_left = config.luks_confirm_refresh_attempts
        self.copy: Optional[HeaderCopy] = None
        self.opened_key: Optional[str] = None
        self.sent_confirm = False

    def _identity(self) -> dict:
        return luks_policy.identity(self.copy.facts)

    def refresh(self) -> LuksGenerationLease:
        """Re-attest under a fresh quote nonce; every attempt counts against the budget."""
        while self.refreshes_left > 0:
            self.refreshes_left -= 1
            stale = _read_nonce_file()
            if stale:
                # Never reuse a value present before this deletion (a periodic re-attestation's
                # nonce, or a consumed one a failed unlink left).
                self.refused_nonces.add(stale)
            _invalidate_nonce()
            nonce = _wait_for_nonce(self.refused_nonces)
            if nonce is None:
                logger.warning(
                    f"No fresh quote nonce within {NONCE_WAIT_SECONDS}s for the ChuteFS "
                    "confirm-capability refresh."
                )
                continue
            # Re-observe the device right before the re-attest: this run formatted or opened a
            # LUKS header, so anything else is a removed header.
            observation = _device_observation(DEVICE)
            if not observation.get("is_luks"):
                raise _SetupRefused(
                    "header_removed",
                    "The ChuteFS data device no longer carries a LUKS header at refresh.",
                )
            self.refused_nonces.add(nonce)
            try:
                return _attest_for_key(
                    self.config, nonce, observation, self._identity()
                )
            except (httpx.TransportError, AttestationException) as exc:
                logger.warning(f"ChuteFS confirm-capability refresh failed: {exc}")
                continue
            except httpx.HTTPStatusError as exc:
                status = _status_code(exc)
                if status in (401, 403) or status >= 500:
                    logger.warning(
                        f"ChuteFS confirm-capability refresh answered {status}."
                    )
                    continue
                raise _SetupRefused(
                    "confirm_failed",
                    f"ChuteFS confirm-capability refresh was refused ({status}).",
                ) from exc
            except Exception as exc:  # noqa: BLE001 - response checks and anything else
                raise _SetupRefused(
                    "confirm_failed",
                    f"ChuteFS confirm-capability refresh failed: {exc}",
                ) from exc
        raise _SetupRefused(
            "confirm_failed",
            "ChuteFS confirm-capability refresh budget "
            f"({self.config.luks_confirm_refresh_attempts}) is exhausted.",
        )

    def require_same_lease(self, refreshed: LuksGenerationLease) -> None:
        held = self.held
        if (
            refreshed.generation,
            refreshed.confirmed_generation,
            refreshed.next_key,
            refreshed.current_key,
        ) != (
            held.generation,
            held.confirmed_generation,
            held.next_key,
            held.current_key,
        ) or refreshed.lease_reused is not True:
            raise _SetupRefused(
                "lease_changed",
                "The refreshed ChuteFS lease is not the lease this run holds.",
            )
        self.held = refreshed

    def committed_while_lost(self, refreshed: LuksGenerationLease) -> bool:
        """A refresh proves the held confirm committed while both its responses were lost."""
        return (
            self.sent_confirm
            and refreshed.confirmed_generation == self.held.generation
            and refreshed.current_key == self.opened_key
        )

    def confirm_until_ready(self, rotated: bool, disk_generation: int) -> None:
        """Confirm the held lease; refresh on 401/403, retry a lost/5xx response once."""
        retried = False
        while True:
            self.sent_confirm = True
            try:
                _confirm(
                    self.config,
                    self.held.confirm_nonce,
                    rotated,
                    generation=self.held.generation,
                    identity=self._identity(),
                    disk_generation=disk_generation,
                    luks_integrity=luks_policy.integrity_wire_value(self.copy.facts),
                )
                return
            except (httpx.HTTPStatusError, httpx.TransportError) as exc:
                status = _status_code(exc)
                if status is not None and status not in (401, 403) and status < 500:
                    raise _SetupRefused(
                        "confirm_failed", f"ChuteFS confirm was refused ({status})."
                    ) from exc
                if status not in (401, 403) and not retried:
                    # A lost response or a 5xx: the exact same confirm under the same capability
                    # (a replay of a committed confirm is idempotent at the validator).
                    retried = True
                    logger.warning(f"ChuteFS confirm failed ({exc}); retrying once.")
                    time.sleep(CONFIRM_RETRY_DELAY_SECONDS)
                    continue
            except (
                Exception
            ) as exc:  # noqa: BLE001 - malformed/unacknowledged body, 409, ...
                raise _SetupRefused(
                    "confirm_failed", f"ChuteFS confirm failed: {exc}"
                ) from exc
            refreshed = self.refresh()
            retried = False
            if self.committed_while_lost(refreshed):
                # The held confirm committed but both responses were lost and the refresh allocated
                # the next lease: adopt it, so no ready run leaves an unresolved lease.
                self.held = refreshed
                try:
                    disk = _read_disk_generation(self.config.data_dir)
                except Exception as exc:  # noqa: BLE001
                    raise _SetupRefused(
                        "generation_unreadable", f"ChuteFS marker unreadable: {exc}"
                    ) from exc
                reason = classify_disk_generation(disk, refreshed)
                if reason is not None:
                    raise _SetupRefused(
                        reason,
                        f"ChuteFS disk generation {disk} does not match the adopted lease.",
                        disk_generation=disk,
                    )
                _write_disk_generation(self.config.data_dir, refreshed.generation)
                rotated = False
                disk_generation = disk
                logger.warning(
                    "ChuteFS confirm committed while its responses were lost; adopting "
                    f"generation {refreshed.generation} in this run."
                )
            else:
                self.require_same_lease(refreshed)


def run() -> int:
    # BaseSettings supplies the required aliased field from CHUTES_SERVER_ID at runtime.
    config = StorageNodeConfig()  # type: ignore[call-arg]
    if not os.path.exists(DEVICE):
        logger.error(
            f"ChuteFS data device {DEVICE} not present (the host agent did not attach it)."
        )
        return 1
    # chutes-agent self-registers asynchronously; wait for it to write the luks_quote_nonce.
    nonce = _wait_for_nonce(set())
    if nonce is None:
        logger.error(
            f"{NONCE_FILE} not written within {NONCE_WAIT_SECONDS}s -- chutes-agent did not "
            "register."
        )
        return 1

    # Read and validate the header copy before any request: a policy failure consumes no nonce and
    # the unit retries.
    copy: Optional[HeaderCopy] = None
    try:
        observation = _device_observation(DEVICE)
        if observation["is_luks"]:
            copy = _inspect_header(DEVICE)
    except luks_policy.LuksPolicyError as exc:
        logger.error(
            f"ChuteFS data device header violates the LUKS policy ({exc.code}); "
            "refusing to request a key for it."
        )
        return 1
    except Exception as exc:  # noqa: BLE001
        logger.error(f"ChuteFS data device could not be observed: {exc}")
        return 1
    identity = luks_policy.identity(copy.facts) if copy is not None else None

    sent_nonces = {nonce}
    try:
        lease = _attest_for_key(config, nonce, observation, identity)
    except Exception as exc:  # noqa: BLE001
        logger.error(f"ChuteFS /luks/attest failed: {exc}")
        # /luks/attest consumes the quote nonce. Delete it after every consuming attempt so the
        # systemd retry waits for a fresh, registration-bound capability.
        _invalidate_nonce()
        if copy is not None:
            copy.close()
        return 1

    # Keep the consumed nonce file while this run holds the confirm capability (the agent re-mints
    # only when it is absent); the finally block deletes it.
    setup = _SetupRun(config, lease, sent_nonces)
    mapper_opened = False
    mounted = False
    ready = False
    # The refusal code of the stage in progress (a generic failure is classified by it) and the
    # generation read from the volume once known; posted to /luks/refusal on failure.
    stage = "other"
    disk_generation: Optional[int] = None
    try:
        # Never tear down resources this invocation did not create. A pre-existing mapper/mount is
        # ambiguous and therefore fails closed; every failure below cleans up only owned resources.
        if _mapper_exists():
            raise RuntimeError(
                f"/dev/mapper/{MAPPER_NAME} already exists before this setup attempt."
            )
        if _is_mounted(config.data_dir):
            raise RuntimeError(
                f"{config.data_dir} is already mounted before this setup attempt."
            )

        if lease.current_key:
            # A non-LUKS device is legitimate only while the validator has no promoted current key.
            # Otherwise a host removed the LUKS header from a populated volume.
            if copy is None:
                raise _SetupRefused(
                    "header_removed",
                    "ChuteFS data device is not LUKS but the validator holds a current "
                    f"passphrase for {VOLUME_NAME}; refusing destructive reformat.",
                )
            # The header opened is the retained, attested copy; the device must still carry it.
            stage = "header_changed_after_attest"
            if not _reprobe_header(DEVICE, copy):
                raise _SetupRefused(
                    "header_changed_after_attest",
                    "header_changed_after_attest: the ChuteFS data device no longer carries the "
                    "LUKS header attested for this key release.",
                )
            open_key = lease.current_key
            confirm_rotated = False
            needs_filesystem = False
            setup.copy = copy
        else:
            # No promoted key: format with the pending key, also over a header that appeared
            # between the probe and the lease (never unlocked with a validator-retained key).
            if copy is not None:
                copy.close()
                copy = None
            logger.info(
                "ChuteFS data device has no promoted current key -- formatting with the "
                "pending passphrase (integrity tag wipe of the whole volume)."
            )
            stage = "format_failed"
            if not _luks_format(DEVICE, lease.next_key):
                raise _SetupRefused(
                    "format_failed", "Failed to format the ChuteFS LUKS data volume."
                )
            # The freshly written header is re-read once; that copy is the identity of record.
            copy = _inspect_header(DEVICE)
            setup.copy = copy
            open_key = lease.next_key
            confirm_rotated = True
            needs_filesystem = True
            # The wipe may have outlived the attest's capability: re-attest the same lease once.
            setup.require_same_lease(setup.refresh())
        setup.opened_key = open_key
        stage = "open_failed"
        if not _luks_open(DEVICE, open_key, copy):
            raise _SetupRefused(
                "open_failed",
                "Failed to open the ChuteFS LUKS data volume with its validator-retained key.",
            )
        mapper_opened = True
        stage = "active_table"
        _assert_active(copy)
        if needs_filesystem:
            stage = "filesystem_failed"
            if not _make_filesystem():
                raise _SetupRefused(
                    "filesystem_failed",
                    "Failed to create the ChuteFS filesystem after LUKS format.",
                )
            logger.success("Formatted + opened a new ChuteFS persistent data volume.")
        else:
            logger.success("Opened existing ChuteFS persistent data volume.")

        stage = "mount_failed"
        if not _mount(config.data_dir):
            # A mount command can fail after attaching the filesystem. It was absent before this
            # attempt, so detect that partial success and include it in owned-resource cleanup.
            mounted = _is_mounted(config.data_dir)
            raise _SetupRefused(
                "mount_failed",
                f"Failed to mount /dev/mapper/{MAPPER_NAME} at {config.data_dir}.",
            )
        mounted = True

        stage = "generation_unreadable"
        disk_generation = _read_disk_generation(config.data_dir)
        reason = classify_disk_generation(disk_generation, setup.held)
        if reason is not None:
            raise _SetupRefused(
                reason,
                f"ChuteFS disk generation {disk_generation} is not the exact confirmed "
                f"generation {setup.held.confirmed_generation}, nor an authorized retry of "
                f"issued generation {setup.held.generation}.",
                disk_generation=disk_generation,
            )
        stage = "other"
        # A full volume takes no write. What a cut-off upload of a model image left is worth nothing and
        # goes first; the service, which clears it otherwise, starts only after this run.
        shutil.rmtree(
            os.path.join(config.models_dir, MODEL_IMAGES_DIRNAME, MODEL_IMAGE_STAGING),
            ignore_errors=True,
        )
        storage_incarnation = _ensure_storage_incarnation(config.data_dir)
        # Write the validator-issued generation, never a locally selected disk_generation+1.
        # Rewriting the same value on a lease retry is intentional and fsyncs it before confirm.
        _write_disk_generation(config.data_dir, setup.held.generation)

        # Confirmation is the readiness boundary; it reports the generation read before the write
        # above.
        stage = "confirm_failed"
        setup.confirm_until_ready(confirm_rotated, disk_generation)

        ready = True
        logger.success(
            f"ChuteFS persistent data volume ready at {config.data_dir} "
            f"(generation {setup.held.generation} durably confirmed, "
            f"incarnation {storage_incarnation})."
        )
        return 0
    except (
        Exception
    ) as exc:  # noqa: BLE001 - every setup fault must share fail-closed cleanup
        logger.error(f"ChuteFS persistent data volume setup failed: {exc}")
        # A failure after key release is reported (best effort, fixed code) under the
        # newest confirm capability this run holds, before cleanup releases the nonce file.
        if isinstance(exc, _SetupRefused):
            reason = exc.reason
            if exc.disk_generation is not None:
                disk_generation = exc.disk_generation
        else:
            reason = stage
        _report_refusal(
            config,
            setup.held.confirm_nonce,
            reason,
            setup.held.generation,
            disk_generation,
        )
        return 1
    finally:
        try:
            if not ready:
                if mounted:
                    _unmount(config.data_dir)
                if mapper_opened:
                    _luks_close()
            if copy is not None:
                copy.close()
        finally:
            _invalidate_nonce()


if __name__ == "__main__":
    sys.exit(run())
