"""The signed ``image_encryption`` launch claim and the wait for an owner's image key.

A launch of an encrypted image carries, in the validator-signed launch JWT::

    "image_encryption": {"scheme": "ocicrypt-jwe/v1", "config_digest": "sha256:<64 hex>",
                         "recipient_spki_sha256": "<64 hex>"}

absent for a plain image, never ``null``. Before any pull the agent registers the placement as
awaiting its key and waits up to the measured ``CHUTES_IMAGE_KEY_WAIT_SECONDS``; on timeout the
deploy fails with ``image_key_timeout``, nothing pulled.

Heartbeat entries (``image_keys``, present only when non-empty)::

    {"config_id": str, "state": "awaiting" | "applied" | "timeout",
     "since": RFC 3339 UTC, "deadline": RFC 3339 UTC}

``applied`` means the key was taken into the decrypting pull. An ``applied`` or ``timeout`` entry is
reported for ``FINISHED_RETENTION_SECONDS``; a pull whose checks refuse the image drops it.
"""

from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from loguru import logger
from chutes_guest_common.image_keys import SCHEME, ImageKeyStore

IMAGE_ENCRYPTION_CLAIM = "image_encryption"
IMAGE_ENCRYPTION_KEYS = frozenset({"scheme", "config_digest", "recipient_spki_sha256"})
WAIT_SECONDS_DEFAULT = 1800
WAIT_SECONDS_MIN = 60
WAIT_SECONDS_MAX = 7200
FINISHED_RETENTION_SECONDS = 300
POLL_SECONDS = 0.5
# The failure reasons a deploy ack carries.
IMAGE_KEY_TIMEOUT = "image_key_timeout"
IMAGE_KEY_REJECTED = "image_key_rejected"
_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
_HEX64 = re.compile(r"[0-9a-f]{64}")


class ImageKeyFailure(RuntimeError):
    """A deploy that failed on its image key. ``ack_fields`` reach the deploy's error ack
    (``channel.AgentChannel._execute_command``) beside the detail text, which starts with the
    code too."""

    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.ack_fields = {"failure_reason": code}


def signed_image_encryption(payload: dict, data: dict) -> Optional[dict]:
    """The signed launch's exact ``image_encryption`` claim, or None for a plain image. Any other
    value raises ``RuntimeError`` before any pull; a body copy must equal it."""
    missing = object()
    value = payload.get(IMAGE_ENCRYPTION_CLAIM, missing)
    if value is missing:
        if IMAGE_ENCRYPTION_CLAIM in data:
            raise RuntimeError(
                "workload credential issuance refused: deploy body differs from the signed launch: "
                "image_encryption"
            )
        return None
    if (
        not isinstance(value, dict)
        or set(value) != IMAGE_ENCRYPTION_KEYS
        or value.get("scheme") != SCHEME
        or not isinstance(value.get("config_digest"), str)
        or _DIGEST.fullmatch(value["config_digest"]) is None
        or not isinstance(value.get("recipient_spki_sha256"), str)
        or _HEX64.fullmatch(value["recipient_spki_sha256"]) is None
    ):
        raise RuntimeError(
            "workload credential issuance refused: the signed image_encryption claim is "
            "malformed or names an unknown scheme"
        )
    if IMAGE_ENCRYPTION_CLAIM in data and data[IMAGE_ENCRYPTION_CLAIM] != value:
        raise RuntimeError(
            "workload credential issuance refused: deploy body differs from the signed launch: "
            "image_encryption"
        )
    return {
        "scheme": value["scheme"],
        "config_digest": value["config_digest"],
        "recipient_spki_sha256": value["recipient_spki_sha256"],
    }


def _rfc3339(moment: float) -> str:
    return datetime.fromtimestamp(int(moment), timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )


@dataclass
class _Wait:
    launch: dict
    recipient: str
    state: str
    since: float
    deadline: float
    abort: asyncio.Event = field(default_factory=asyncio.Event)


class ImageKeyWaits:
    """The agent's image-key waits, keyed by config_id (one placement waits at a time; the
    deploy holds the lifecycle lock while it waits)."""

    def __init__(
        self,
        store: ImageKeyStore,
        *,
        clock: Callable[[], float] = time.time,
        poll_seconds: float = POLL_SECONDS,
    ):
        self.store = store
        self.clock = clock
        self.poll_seconds = poll_seconds
        self._waits: dict[str, _Wait] = {}

    # --- what the heartbeat and the statement read (never blocks) -----------------------------

    def heartbeat(self) -> list[dict]:
        now = self.clock()
        for config_id, wait in list(self._waits.items()):
            if (
                wait.state != "awaiting"
                and now - wait.since > FINISHED_RETENTION_SECONDS
            ):
                del self._waits[config_id]
        return [
            {
                "config_id": config_id,
                "state": wait.state,
                "since": _rfc3339(wait.since),
                "deadline": _rfc3339(wait.deadline),
            }
            for config_id, wait in sorted(self._waits.items())
        ]

    def awaiting_launch(self, config_id: Optional[str]) -> Optional[dict]:
        """The verified launch of a placement awaiting its key now (``config_id`` None: the only
        one), else None. The statement's awaiting form is built from it."""
        now = self.clock()
        awaiting = {
            key: wait
            for key, wait in self._waits.items()
            if wait.state == "awaiting" and now < wait.deadline
        }
        if config_id is None:
            if len(awaiting) != 1:
                return None
            return dict(next(iter(awaiting.values())).launch)
        wait = awaiting.get(config_id)
        return dict(wait.launch) if wait is not None else None

    # --- the deploy's side -------------------------------------------------------------------

    async def wait(self, config_id: str, launch: dict, timeout_seconds: int) -> Path:
        """Await ``config_id``'s accepted key; return the key file's path (the agent's tmpfs).

        Raises ``ImageKeyFailure(image_key_timeout)`` when none arrived in ``timeout_seconds``
        and ``RuntimeError`` when the launch is stopped meanwhile or the hand-off directory is
        unusable; in each case every hand-off file of the launch is deleted first."""
        encryption = launch["image_encryption"]
        recipient = encryption["recipient_spki_sha256"]
        now = self.clock()
        wait = _Wait(
            launch=dict(launch),
            recipient=recipient,
            state="awaiting",
            since=now,
            deadline=now + timeout_seconds,
        )
        for other in [
            key for key, value in self._waits.items() if value.state != "awaiting"
        ]:
            del self._waits[other]
        self._waits[config_id] = wait
        try:
            await asyncio.to_thread(
                self.store.open_wait, config_id, recipient, int(wait.deadline)
            )
            logger.info(
                f"placement {config_id} awaits its owner's image key until "
                f"{_rfc3339(wait.deadline)}"
            )
            while True:
                path = await asyncio.to_thread(
                    self.store.take_key, config_id, recipient
                )
                if path is not None:
                    wait.state = "applied"
                    wait.since = self.clock()
                    logger.info(f"placement {config_id} took its accepted image key")
                    return path
                remaining = wait.deadline - self.clock()
                if remaining <= 0:
                    break
                try:
                    await asyncio.wait_for(
                        wait.abort.wait(), timeout=min(self.poll_seconds, remaining)
                    )
                except TimeoutError:
                    continue
                raise RuntimeError("the launch ended while it awaited its image key")
        except BaseException:
            self._waits.pop(config_id, None)
            self._discard_now(config_id)
            raise
        wait.state = "timeout"
        wait.since = self.clock()
        self._discard_now(config_id)
        logger.warning(
            f"placement {config_id} received no image key in {timeout_seconds} s"
        )
        raise ImageKeyFailure(
            IMAGE_KEY_TIMEOUT,
            f"no image key was accepted within {timeout_seconds} s; nothing was pulled",
        )

    def _discard_now(self, config_id: str) -> None:
        """Synchronous on purpose: it also runs while a cancellation unwinds."""
        try:
            self.store.discard(config_id)
        except (OSError, RuntimeError, ValueError) as exc:
            logger.error(
                f"could not remove the image key hand-off of {config_id}: {type(exc).__name__}"
            )

    async def release(self, config_id: str) -> None:
        """The decrypting pull ended: delete the key file (``finally`` of the pull)."""
        try:
            await asyncio.to_thread(self.store.release_key, config_id)
        except (OSError, RuntimeError, ValueError) as exc:
            # The tmpfs is root-only and the launch's end deletes it again.
            logger.error(
                f"could not delete the image key of {config_id}: {type(exc).__name__}"
            )

    async def applied(self, config_id: str) -> None:
        """The decrypted image passed every check: the hand-off record says ``applied`` (the
        key channel was already closed when the key was taken, so a failure here only logs).
        """
        try:
            await asyncio.to_thread(self.store.mark_applied, config_id)
        except (OSError, RuntimeError, ValueError) as exc:
            logger.error(
                f"could not record the applied image key of {config_id}: {type(exc).__name__}"
            )

    def rejected(self, config_id: str) -> None:
        """The decrypting pull or its checks refused the image: drop the entry and the files."""
        self._waits.pop(config_id, None)
        self._discard_now(config_id)

    def abort(self, config_id: Optional[str] = None) -> None:
        """Wake a waiting deploy so it fails now (a stop of ``config_id``; None: every wait)."""
        for key, wait in self._waits.items():
            if config_id is None or key == config_id:
                wait.abort.set()

    async def end(self, config_id: str) -> None:
        """The launch ended: drop its entry and delete every hand-off file it has. An image
        without the hand-off tmpfs (or a config_id no file can be named after) has none.
        """
        self._waits.pop(config_id, None)
        try:
            if not await asyncio.to_thread(self.store.available):
                return
            await asyncio.to_thread(self.store.discard, config_id)
        except ValueError:
            return
        except (OSError, RuntimeError) as exc:
            logger.error(
                f"could not remove the image key hand-off of {config_id}: {type(exc).__name__}"
            )

    async def sweep(self) -> None:
        """Agent start: no launch of an earlier agent process awaits a key."""
        if not await asyncio.to_thread(self.store.available):
            return
        removed = await asyncio.to_thread(self.store.sweep)
        if removed:
            logger.warning(f"removed {len(removed)} stale image key hand-off file(s)")
