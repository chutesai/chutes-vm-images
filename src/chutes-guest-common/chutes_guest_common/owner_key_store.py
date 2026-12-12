"""In-place writes to the guest-owned, per-placement SSH authorization inode.

Callers hold the shared placement lock. The store is created by the measured runner and mounted
read-only into the workload; replacing its authorized_keys inode would leave that mount stale.

Each custody release pins the installed owner key per policy (``pin_owner_access``).
"""

import asyncio
import hashlib
import json
import os
import re
import stat

MAX_KEY_BYTES = 16384
ACCESS_PINS_FILE = "custody-access-pins.json"
MAX_ACCESS_PINS_BYTES = 1024 * 1024
MAX_ACCESS_PINS = 4096
# The launch policy and one policy per private mount (at most 16 declarations) fit with room.
MAX_ACCESS_POLICIES = 64
ACCESS_PINS_VERSION = 2
_CONFIG_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\Z")
_DIGEST = re.compile(r"[0-9a-f]{64}\Z")
_DIRECTORY = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC


class OwnerAccessNotPinned(RuntimeError):
    """The installed owner key is not approved by the custody policy (no release is requested)."""


def owner_access_key_sha256(line: str) -> str:
    """The key hash: SHA-256 of the exact stored authorized_keys line without its newline."""
    return hashlib.sha256(line.encode("utf-8")).hexdigest()


def owner_access_pins(policy, *, kind, image_digest, code_sha256=None):
    """The union of ``owner_bindings["owner_access_key_sha256"]`` (scalar or list) over the
    verified policy's recipients of this kind whose static selector parts the recipient can
    evaluate itself match (image digests -- an empty list matches any image, the authority's
    rule -- and, for ``workload_agent``, the delivered code hash)."""
    pins = set()
    for recipient in policy.recipients:
        selector = recipient.selectors
        if recipient.kind != kind:
            continue
        if selector.image_digests and image_digest not in selector.image_digests:
            continue
        if kind == "workload_agent" and code_sha256 not in selector.code_sha256s:
            continue
        value = recipient.owner_bindings.get("owner_access_key_sha256")
        pins.update(value if isinstance(value, list) else [value] if value else [])
    return sorted(pins)


def _read_regular(name, dir_fd, maximum):
    fd = os.open(
        name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, dir_fd=dir_fd
    )
    try:
        info = os.fstat(fd)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_nlink != 1
            or info.st_size > maximum
        ):
            raise OSError(
                f"owner-store {name} must be a bounded single-link regular file"
            )
        raw = os.read(fd, maximum + 1)
        if len(raw) > maximum:
            raise OSError(f"owner-store {name} exceeds its bound")
        return raw
    finally:
        os.close(fd)


def _valid_pins(pins):
    return (
        isinstance(pins, list)
        and len(pins) <= MAX_ACCESS_PINS
        and all(isinstance(pin, str) and _DIGEST.fullmatch(pin) for pin in pins)
    )


def _read_access_record(store_fd):
    """The per-policy pin sets ``{policy_id: frozenset}``, or None when the placement has never
    released under a policy."""
    try:
        raw = _read_regular(ACCESS_PINS_FILE, store_fd, MAX_ACCESS_PINS_BYTES)
    except FileNotFoundError:
        return None
    try:
        document = json.loads(raw)
        policies = document["policies"]
        if (
            set(document) != {"version", "policies"}
            or type(document["version"]) is not int
            or document["version"] != ACCESS_PINS_VERSION
            or not isinstance(policies, dict)
            or not 1 <= len(policies) <= MAX_ACCESS_POLICIES
            or not all(
                isinstance(policy_id, str)
                and _DIGEST.fullmatch(policy_id)
                and _valid_pins(pins)
                for policy_id, pins in policies.items()
            )
        ):
            raise ValueError("malformed")
    except (ValueError, KeyError, TypeError) as exc:
        # Fail closed: an unreadable pin record pins nothing.
        raise PermissionError("custody access pin record is malformed") from exc
    return {policy_id: frozenset(pins) for policy_id, pins in policies.items()}


def _admitted(record):
    """The keys every recorded policy pins (the intersection), or None without a record."""
    if record is None:
        return None
    return frozenset.intersection(*record.values())


def _read_access_pins(store_fd):
    """The admitted key hashes: those EVERY policy that proved in the placement pins, or None
    when the placement has never released under a policy."""
    return _admitted(_read_access_record(store_fd))


def _installed_key_sha256(store_fd):
    raw = _read_regular("authorized_keys", store_fd, MAX_KEY_BYTES)
    if not raw:
        return None
    line = raw[:-1] if raw.endswith(b"\n") else raw
    if not line or b"\n" in line or b"\r" in line:
        raise OSError("owner-store authorized_keys must hold exactly one key line")
    return hashlib.sha256(line).hexdigest()


def installed_owner_key_sha256(
    root: str, config_id: str, *, peer_state_path=None
) -> str | None:
    """The hash of the owner key installed in ``<root>/<config_id>/authorized_keys`` (the line
    without its newline), or None. With ``peer_state_path`` it is read under the placement lock, so
    a write in progress is never read half done. Blocking.
    """
    if not _CONFIG_ID.fullmatch(config_id):
        raise ValueError("invalid owner-store placement identity")

    def read():
        root_fd = os.open(root, _DIRECTORY)
        try:
            store_fd = os.open(config_id, _DIRECTORY, dir_fd=root_fd)
            try:
                return _installed_key_sha256(store_fd)
            finally:
                os.close(store_fd)
        finally:
            os.close(root_fd)

    if peer_state_path is None:
        return read()
    from chutes_guest_common.wg_peer_state import PeerState

    with PeerState(peer_state_path).lock():
        return read()


def _write_access_pins(store_fd, record):
    payload = json.dumps(
        {
            "version": ACCESS_PINS_VERSION,
            "policies": {
                policy_id: sorted(pins) for policy_id, pins in sorted(record.items())
            },
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    temporary = "." + ACCESS_PINS_FILE + ".tmp"
    try:
        os.unlink(temporary, dir_fd=store_fd)
    except FileNotFoundError:
        pass
    fd = os.open(
        temporary,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
        0o600,
        dir_fd=store_fd,
    )
    try:
        pending = memoryview(payload)
        while pending:
            written = os.write(fd, pending)
            if written <= 0:
                raise OSError("custody access pin write made no progress")
            pending = pending[written:]
        os.fchmod(fd, 0o600)
        os.fsync(fd)
    finally:
        os.close(fd)
    os.rename(temporary, ACCESS_PINS_FILE, src_dir_fd=store_fd, dst_dir_fd=store_fd)
    os.fsync(store_fd)


def pin_owner_access(
    root: str, config_id: str, pins, *, policy_id: str, peer_state_path
) -> str | None:
    """The release-time critical section: under the placement peer-state lock, hash the key
    actually installed, refuse when the proving policy or any policy that already proved in this
    placement does not pin it, and record the policy's pin set in ``custody-access-pins.json``.
    Returns the installed hash (None: no key).

    The record only narrows: a policy's set is intersected with its earlier one and no policy is
    dropped, so a later proof (even a validator-selected launch policy) cannot admit a key an
    earlier policy does not pin. A refused proof records nothing. Blocking (it takes the
    non-reentrant flock): async callers use ``asyncio.to_thread``.
    """
    from chutes_guest_common.wg_peer_state import PeerState

    if not _CONFIG_ID.fullmatch(config_id):
        raise ValueError("invalid owner-store placement identity")
    if not isinstance(policy_id, str) or not _DIGEST.fullmatch(policy_id):
        raise ValueError("invalid custody policy id")
    pins = sorted(set(pins))
    if not _valid_pins(pins):
        raise ValueError("invalid custody access pins")
    with PeerState(peer_state_path).lock():
        root_fd = os.open(root, _DIRECTORY)
        try:
            store_fd = os.open(config_id, _DIRECTORY, dir_fd=root_fd)
            try:
                record = dict(_read_access_record(store_fd) or {})
                entry = frozenset(pins)
                if policy_id in record:
                    entry &= record[policy_id]
                record[policy_id] = entry
                if len(record) > MAX_ACCESS_POLICIES:
                    raise OwnerAccessNotPinned(
                        "too many custody policies pin this placement's owner access"
                    )
                installed = _installed_key_sha256(store_fd)
                if installed is not None and installed not in _admitted(record):
                    raise OwnerAccessNotPinned(
                        "owner access key is not pinned by the custody policy"
                    )
                _write_access_pins(store_fd, record)
                return installed
            finally:
                os.close(store_fd)
        finally:
            os.close(root_fd)


def owner_access_pin(
    *, kind, image_digest, code_sha256, root, config_id, peer_state_path
):
    """The recipient hook: given the verified policy, pin the owner access key (never on the loop)."""

    async def pin(policy):
        approved = owner_access_pins(
            policy, kind=kind, image_digest=image_digest, code_sha256=code_sha256
        )
        return await asyncio.to_thread(
            pin_owner_access,
            root,
            config_id,
            approved,
            policy_id=policy.policy_id,
            peer_state_path=peer_state_path,
        )

    return pin


def write_owner_store_key(
    pubkey: str, root: str, config_id: str, *, seed: bool = False
) -> str:
    if not _CONFIG_ID.fullmatch(config_id):
        raise ValueError("invalid owner-store placement identity")
    payload = (pubkey + "\n").encode("utf-8")
    if not pubkey or len(payload) > MAX_KEY_BYTES or "\n" in pubkey or "\r" in pubkey:
        raise ValueError("invalid owner-store public key")
    root_fd = os.open(root, _DIRECTORY)
    try:
        store_fd = os.open(config_id, _DIRECTORY, dir_fd=root_fd)
        try:
            # Once pinned, only a key every proving policy pins (or a replay of the identical
            # installed bytes) may be written.
            pinned = _read_access_pins(store_fd)
            fd = os.open(
                "authorized_keys",
                os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC,
                dir_fd=store_fd,
            )
            try:
                info = os.fstat(fd)
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    raise OSError(
                        "owner-store authorized_keys must be a single-link regular file"
                    )
                if pinned is not None and owner_access_key_sha256(pubkey) not in pinned:
                    if not (seed and os.pread(fd, MAX_KEY_BYTES + 1, 0) == payload):
                        raise PermissionError(
                            "custody policy pins the owner access key"
                        )
                if seed:
                    existing = os.read(fd, MAX_KEY_BYTES + 1)
                    try:
                        os.stat(".provisioned", dir_fd=store_fd, follow_symlinks=False)
                        provisioned = True
                    except FileNotFoundError:
                        provisioned = False
                    if existing or provisioned:
                        if existing != payload:
                            raise ValueError(
                                "initial SSH key conflicts with the placement's existing key"
                            )
                        # A crash after writing the key but before the marker must complete the
                        # one-shot state on replay. Rewriting identical bytes keeps the inode.
                os.ftruncate(fd, 0)
                os.lseek(fd, 0, os.SEEK_SET)
                pending = memoryview(payload)
                while pending:
                    written = os.write(fd, pending)
                    if written <= 0:
                        raise OSError("owner-store key write made no progress")
                    pending = pending[written:]
                os.fchmod(fd, 0o644)
                os.fsync(fd)
            finally:
                os.close(fd)
            marker = os.open(
                ".provisioned",
                os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC,
                0o644,
                dir_fd=store_fd,
            )
            try:
                info = os.fstat(marker)
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    raise OSError(
                        "owner-store marker must be a single-link regular file"
                    )
                os.fsync(marker)
            finally:
                os.close(marker)
            os.fsync(store_fd)
        finally:
            os.close(store_fd)
    finally:
        os.close(root_fd)
    return os.path.join(root, config_id, "authorized_keys")
