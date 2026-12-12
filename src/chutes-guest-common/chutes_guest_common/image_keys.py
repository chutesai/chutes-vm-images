"""Owner image keys of encrypted container images, shared by chutes-provision and chutes-agent.

A launch of an encrypted image (``ocicrypt-jwe/v1``) carries the signed ``image_encryption`` claim,
whose ``recipient_spki_sha256`` names the owner's key. Before the pull the agent waits for the
owner's client to send the private key to ``POST /image-key`` on chutes-provision.

The services hand the key over through ``/run/chutes-image-keys``, a private guest-memory tmpfs no
container mounts (``0700 root``). Files, all ``0600 root``:

* ``<config_id>.wait``: written by the agent while a launch awaits its key: the signed recipient
  digest, the state (``awaiting``, ``applying``, ``applied``) and the deadline.
* ``<config_id>.pem``: written by chutes-provision, the accepted key as unencrypted PKCS#8. The
  agent passes it to ``podman pull --decryption-key`` and deletes it after the pull.

Every read-modify-write cycle holds ``fcntl.flock`` on ``.lock``; paths are opened ``O_NOFOLLOW``
and judged by ``fstat``. Nothing here logs.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import re
import stat
from pathlib import Path
from typing import Iterator, Optional

from chutes_guest_common.private_tmpfs import MOUNTINFO, is_private_tmpfs

ROOT = Path("/run/chutes-image-keys")
SCHEME = "ocicrypt-jwe/v1"
WAIT_SCHEMA = "chutes.image-key-wait.v1"
# The request body of POST /image-key, and so the PEM text, is at most 4 KiB:
# an RSA-4096 key's PEM is about 3.3 KB.
MAX_KEY_BYTES = 4096
MAX_WAIT_BYTES = 4096
CONFIG_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
HEX64 = re.compile(r"[0-9a-f]{64}")
DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
STATE_AWAITING = "awaiting"
STATE_APPLYING = "applying"
STATE_APPLIED = "applied"
STATES = frozenset({STATE_AWAITING, STATE_APPLYING, STATE_APPLIED})

# The outcomes of ``offer_key`` (chutes-provision's answer codes).
ACCEPTED = "accepted"
NO_AWAITING_LAUNCH = "no_awaiting_launch"
KEY_APPLIED = "image_key_applied"
KEY_INVALID = "image_key_invalid"
KEY_MISMATCH = "image_key_mismatch"

_PEM_LABELS = frozenset({"PRIVATE KEY", "RSA PRIVATE KEY", "EC PRIVATE KEY"})
_PEM_BLOCK = re.compile(
    r"\A\s*-----BEGIN ([A-Z ]+)-----\r?\n([A-Za-z0-9+/=\r\n]+)-----END \1-----\s*\Z"
)


class ImageKeyInvalid(ValueError):
    """The offered key is not an allowed unencrypted private key (never carries key bytes)."""


def _pem_bytes(private_key_pem) -> bytes:
    """The offered PEM's bytes: ASCII text of one unencrypted PKCS#8 (``PRIVATE KEY``) or
    traditional (``RSA PRIVATE KEY``, ``EC PRIVATE KEY``) block, at most ``MAX_KEY_BYTES``.
    """
    if isinstance(private_key_pem, str):
        try:
            data = private_key_pem.encode("ascii")
        except UnicodeEncodeError:
            raise ImageKeyInvalid("the image key is not ASCII PEM") from None
    elif isinstance(private_key_pem, (bytes, bytearray)):
        data = bytes(private_key_pem)
    else:
        raise ImageKeyInvalid("the image key is not PEM text")
    if not data or len(data) > MAX_KEY_BYTES:
        raise ImageKeyInvalid("the image key is empty or too large")
    try:
        text = data.decode("ascii")
    except UnicodeDecodeError:
        raise ImageKeyInvalid("the image key is not ASCII PEM") from None
    block = _PEM_BLOCK.fullmatch(text)
    if block is None or block.group(1) not in _PEM_LABELS:
        raise ImageKeyInvalid(
            "the image key must be one unencrypted PKCS#8, RSA or EC private key PEM block"
        )
    return data


def image_key_candidate(private_key_pem) -> tuple[str, bytes]:
    """``(recipient_spki_sha256, pem bytes)`` of an offered key, cheaply: parsed with RSA key
    validation skipped, then its type checked (RSA 3072-4096 bits or EC P-256/P-384, the types
    ocicrypt's JWE wrap uses). Nothing slow runs on a key that is not the signed recipient's.
    Raises ``ImageKeyInvalid`` (never quoting the input).
    """
    from cryptography.exceptions import UnsupportedAlgorithm
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ec, rsa

    data = _pem_bytes(private_key_pem)
    try:
        key = serialization.load_pem_private_key(
            data, password=None, unsafe_skip_rsa_key_validation=True
        )
    except (ValueError, TypeError, UnsupportedAlgorithm):
        # TypeError: an encrypted key (no password given); ValueError: malformed.
        raise ImageKeyInvalid(
            "the image key does not parse as an unencrypted private key"
        ) from None
    if isinstance(key, rsa.RSAPrivateKey):
        if not 3072 <= key.key_size <= 4096:
            raise ImageKeyInvalid("an RSA image key must be 3072 to 4096 bits")
    elif isinstance(key, ec.EllipticCurvePrivateKey):
        if not isinstance(key.curve, (ec.SECP256R1, ec.SECP384R1)):
            raise ImageKeyInvalid("an EC image key must be P-256 or P-384")
    else:
        raise ImageKeyInvalid("the image key must be an RSA or EC key")
    spki = key.public_key().public_bytes(
        serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo
    )
    return hashlib.sha256(spki).hexdigest(), data


def validated_canonical(data: bytes) -> bytes:
    """For a key whose SPKI already matched: the full parse, RSA key
    validation included, and the canonical unencrypted PKCS#8 PEM (exactly the key, nothing else
    from the request). Raises ``ImageKeyInvalid``."""
    from cryptography.exceptions import UnsupportedAlgorithm
    from cryptography.hazmat.primitives import serialization

    try:
        key = serialization.load_pem_private_key(data, password=None)
    except (ValueError, TypeError, UnsupportedAlgorithm):
        raise ImageKeyInvalid("the image key is not a valid private key") from None
    return key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )


def image_key_identity(private_key_pem) -> tuple[str, bytes]:
    """``(recipient_spki_sha256, canonical PKCS#8 PEM)`` of an allowed image private key: the cheap
    checks, then the full validation. (``offer_key`` runs the two apart, comparing the digest with
    the signed recipient between them.)"""
    spki, data = image_key_candidate(private_key_pem)
    return spki, validated_canonical(data)


def _valid_wait(document, config_id: str) -> bool:
    return (
        isinstance(document, dict)
        and set(document)
        == {"schema", "config_id", "recipient_spki_sha256", "state", "deadline"}
        and document["schema"] == WAIT_SCHEMA
        and document["config_id"] == config_id
        and isinstance(document["recipient_spki_sha256"], str)
        and HEX64.fullmatch(document["recipient_spki_sha256"]) is not None
        and document["state"] in STATES
        and type(document["deadline"]) is int
        and document["deadline"] > 0
    )


class ImageKeyStore:
    """The hand-off directory (see the module docstring). ``require_private`` (the default)
    makes every operation refuse a root that is not the private tmpfs mount, root-owned (the
    caller's own uid) and closed to group and others; tests pass ``False`` and a temporary
    directory."""

    def __init__(
        self,
        root=ROOT,
        *,
        require_private: bool = True,
        mountinfo: str = MOUNTINFO,
    ):
        self.root = Path(root)
        self.require_private = require_private
        self.mountinfo = mountinfo

    # --- the directory -----------------------------------------------------------------------

    def available(self) -> bool:
        """Whether the hand-off directory is usable: the private tmpfs (when required), a real
        directory owned by this process's uid, mode closed to group and others."""
        try:
            info = os.lstat(self.root)
        except OSError:
            return False
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid():
            return False
        if info.st_mode & 0o077:
            return False
        if self.require_private and not is_private_tmpfs(
            self.root, mountinfo=self.mountinfo
        ):
            return False
        return True

    def _require(self) -> None:
        if not self.available():
            raise RuntimeError(
                f"the image key hand-off directory {self.root} is not the private tmpfs"
            )

    @contextlib.contextmanager
    def lock(self) -> Iterator[None]:
        """Exclusive flock on ``<root>/.lock`` for one read-modify-write cycle (not re-entrant)."""
        self._require()
        fd = os.open(
            self.root / ".lock",
            os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC,
            0o600,
        )
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            os.close(fd)

    def _path(self, config_id: str, suffix: str) -> Path:
        if not isinstance(config_id, str) or not CONFIG_ID_PATTERN.fullmatch(config_id):
            raise ValueError("config_id must be a single path component")
        return self.root / f"{config_id}.{suffix}"

    def key_path(self, config_id: str) -> Path:
        return self._path(config_id, "pem")

    @staticmethod
    def _read_bounded(path: Path, limit: int) -> Optional[bytes]:
        try:
            fd = os.open(
                path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
            )
        except FileNotFoundError:
            return None
        try:
            info = os.fstat(fd)
            if (
                not stat.S_ISREG(info.st_mode)
                or info.st_nlink != 1
                or info.st_uid != os.geteuid()
                or info.st_mode & 0o077
                or info.st_size > limit
            ):
                raise RuntimeError(f"{path.name} is not a private regular file")
            data = os.read(fd, limit + 1)
        finally:
            os.close(fd)
        if len(data) > limit:
            raise RuntimeError(f"{path.name} exceeds its size limit")
        return data

    def _write_atomic(self, path: Path, data: bytes) -> None:
        temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temporary)
        fd = os.open(
            temporary,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
            0o600,
        )
        try:
            os.fchmod(fd, 0o600)
            view = memoryview(data)
            while view:
                written = os.write(fd, view)
                view = view[written:]
        finally:
            os.close(fd)
        try:
            os.replace(temporary, path)
        except BaseException:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(temporary)
            raise

    @staticmethod
    def _unlink(path: Path) -> None:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(path)

    # --- records (callers hold ``lock()``) ----------------------------------------------------

    def read_wait(self, config_id: str) -> Optional[dict]:
        raw = self._read_bounded(self._path(config_id, "wait"), MAX_WAIT_BYTES)
        if raw is None:
            return None
        try:
            document = json.loads(raw.decode("ascii"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None
        return document if _valid_wait(document, config_id) else None

    def write_wait(self, config_id: str, document: dict) -> None:
        if not _valid_wait(document, config_id):
            raise ValueError("invalid image key wait record")
        self._write_atomic(
            self._path(config_id, "wait"),
            json.dumps(document, sort_keys=True, separators=(",", ":")).encode("ascii"),
        )

    def discard_locked(self, config_id: str) -> None:
        """Remove every file of ``config_id``: the wait record, the key, and a temporary that
        either service's interrupted write left (``.<config_id>.<suffix>.<pid>.tmp``).
        """
        for suffix in ("pem", "wait"):
            path = self._path(config_id, suffix)
            self._unlink(path)
            prefix = f".{path.name}."
            for entry in os.scandir(self.root):
                if (
                    entry.name.startswith(prefix)
                    and entry.name.endswith(".tmp")
                    and not entry.is_dir(follow_symlinks=False)
                ):
                    self._unlink(Path(entry.path))

    # --- the agent's operations ---------------------------------------------------------------

    def open_wait(
        self, config_id: str, recipient_spki_sha256: str, deadline: int
    ) -> None:
        """Start awaiting ``config_id``'s key: drop whatever an earlier attempt left, then
        write the ``awaiting`` record that chutes-provision checks."""
        with self.lock():
            self.discard_locked(config_id)
            self.write_wait(
                config_id,
                {
                    "schema": WAIT_SCHEMA,
                    "config_id": config_id,
                    "recipient_spki_sha256": recipient_spki_sha256,
                    "state": STATE_AWAITING,
                    "deadline": int(deadline),
                },
            )

    def take_key(self, config_id: str, recipient_spki_sha256: str) -> Optional[Path]:
        """The accepted key's path once chutes-provision wrote one, else ``None``.

        The key is re-checked (cheap parse) against the agent's own signed recipient digest, never
        the record's; a key that fails is deleted and the launch keeps awaiting. On success the
        record moves to ``applying`` and no further key is accepted."""
        with self.lock():
            record = self.read_wait(config_id)
            if record is None or record["state"] != STATE_AWAITING:
                raise RuntimeError(
                    "the image key wait record is missing or not awaiting"
                )
            path = self.key_path(config_id)
            try:
                data = self._read_bounded(path, MAX_KEY_BYTES * 2)
            except RuntimeError:
                self._unlink(path)
                return None
            if data is None:
                return None
            try:
                spki, _data = image_key_candidate(data)
            except ImageKeyInvalid:
                spki = None
            finally:
                del data
            if spki != recipient_spki_sha256:
                self._unlink(path)
                return None
            self.write_wait(config_id, {**record, "state": STATE_APPLYING})
            return path

    def release_key(self, config_id: str) -> None:
        """Delete the key file (the decrypting pull ended); the record stays ``applying``."""
        with self.lock():
            self._unlink(self.key_path(config_id))

    def mark_applied(self, config_id: str) -> None:
        with self.lock():
            record = self.read_wait(config_id)
            self._unlink(self.key_path(config_id))
            if record is not None:
                self.write_wait(config_id, {**record, "state": STATE_APPLIED})

    def discard(self, config_id: str) -> None:
        with self.lock():
            self.discard_locked(config_id)

    def sweep(self) -> list[str]:
        """Remove every hand-off file (agent start: no launch of an earlier process awaits)."""
        removed = []
        with self.lock():
            for entry in os.scandir(self.root):
                if entry.name == ".lock":
                    continue
                if entry.is_dir(follow_symlinks=False):
                    continue
                self._unlink(Path(entry.path))
                removed.append(entry.name)
        return sorted(removed)


def _wait_outcome(record, now: float) -> Optional[str]:
    """``None`` while ``record`` awaits a key before its deadline, else the answer code."""
    if record is None or record["deadline"] <= now:
        return NO_AWAITING_LAUNCH
    if record["state"] != STATE_AWAITING:
        return KEY_APPLIED
    return None


def offer_key(store: ImageKeyStore, config_id, private_key_pem, *, now: float) -> str:
    """chutes-provision's decision on one offered key.

    ``no_awaiting_launch`` for an unknown or malformed ``config_id``, an unusable hand-off
    directory, or a launch whose wait ended; ``image_key_applied`` once the agent took a key;
    ``image_key_invalid`` / ``image_key_mismatch`` for a key that is not allowed or whose SPKI
    digest differs from the signed recipient; ``accepted`` once the canonical key is written
    (an identical key offered again before the agent took it is accepted without a rewrite).

    Parsing and full validation (only of a matching key) run outside the lock, so no offered key
    can hold it; the lock covers only the record re-check and the write."""
    if not isinstance(config_id, str) or not CONFIG_ID_PATTERN.fullmatch(config_id):
        return NO_AWAITING_LAUNCH
    if not store.available():
        return NO_AWAITING_LAUNCH
    record = store.read_wait(config_id)
    outcome = _wait_outcome(record, now)
    if outcome is not None:
        return outcome
    try:
        spki, data = image_key_candidate(private_key_pem)
    except ImageKeyInvalid:
        return KEY_INVALID
    if spki != record["recipient_spki_sha256"]:
        return KEY_MISMATCH
    try:
        canonical = validated_canonical(data)
    except ImageKeyInvalid:
        return KEY_INVALID
    finally:
        del data
    with store.lock():
        current = store.read_wait(config_id)
        outcome = _wait_outcome(current, now)
        if outcome is not None:
            return outcome
        if current["recipient_spki_sha256"] != spki:
            # A new wait for another recipient replaced the record meanwhile.
            return KEY_MISMATCH
        path = store.key_path(config_id)
        if not os.path.lexists(path):
            store._write_atomic(path, canonical)
    del canonical
    return ACCEPTED
