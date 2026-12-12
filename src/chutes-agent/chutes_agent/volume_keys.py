"""The wait for an owner-held container volume key.

A container volume with signed ``custody: "owner"`` waits, before cryptsetup and ``podman create``,
up to the measured ``CHUTES_VOLUME_KEY_WAIT_SECONDS`` for the owner's 32-byte key ``K``
(``chutes_guest_common.owner_phrase``); on timeout the deploy fails with ``volume_key_timeout``. The
key arrives through chutes-provision's ``POST /volume-key`` (checked against ``key_check``) or the
SSH unlock prompt (``PromptServer``, ``volume_unlock``), the only way in for a new volume.

Heartbeat entries (``volume_keys``, present only when non-empty)::

    {"config_id", "storage_uuid", "state": "awaiting" | "applied" | "timeout",
     "since": RFC 3339 UTC, "deadline": RFC 3339 UTC, "ssh": bool}

A ``chutes_vault`` volume waits for the owner's approval instead, retrying the open every 15 s until
the same wait runs out (``volume_approval_timeout``)::

    {"config_id", "storage_uuid", "state": "awaiting_approval" | "applied" | "timeout",
     "since", "deadline", "ssh": false, "approval_code", "image_digest", "ssh_key_sha256"}

Wrong phrases never end the wait: after 10 ``phrase_wrong`` in one wait, each further attempt waits
30 s first.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from loguru import logger
from chutes_guest_common import owner_phrase
from chutes_guest_common.volume_keys import (
    STATE_APPLIED,
    STATE_APPLYING,
    VolumeKeyStore,
    key_matches,
)

WAIT_SECONDS_DEFAULT = 1800
WAIT_SECONDS_MIN = 60
WAIT_SECONDS_MAX = 7200
FINISHED_RETENTION_SECONDS = 300
POLL_SECONDS = 0.5
VOLUME_KEY_TIMEOUT = "volume_key_timeout"
VOLUME_APPROVAL_TIMEOUT = "volume_approval_timeout"
APPROVAL_RETRY_SECONDS = 15.0
STATE_AWAITING = "awaiting"
STATE_AWAITING_APPROVAL = "awaiting_approval"
# A wait in one of these states is live: it stays in the heartbeat until it ends.
ACTIVE_STATES = frozenset({STATE_AWAITING, STATE_AWAITING_APPROVAL})
KIND_OWNER = "owner"
KIND_VAULT = "vault"
WRONG_BEFORE_DELAY = 10
WRONG_DELAY_SECONDS = 30.0
SESSION_ATTEMPTS = 5
MAX_LINE_BYTES = 4096


def confirm_positions(count: int = 3) -> list:
    """``count`` distinct 1-based word positions, ascending, for the write-it-down check."""
    import secrets

    return sorted(
        secrets.SystemRandom().sample(range(1, owner_phrase.WORD_COUNT + 1), count)
    )


class VolumeKeyFailure(RuntimeError):
    """A deploy that failed waiting for its volume key; ``ack_fields`` reach the error ack."""

    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.ack_fields = {"failure_reason": code}


def _rfc3339(moment: float) -> str:
    return datetime.fromtimestamp(int(moment), timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )


@dataclass
class _Wait:
    config_id: str
    storage_uuid: str
    name: str
    key_check: Optional[str]
    ssh: bool
    state: str
    since: float
    deadline: float
    key: "asyncio.Future[tuple[bytes, str]]"
    abort: asyncio.Event = field(default_factory=asyncio.Event)
    wrong: int = 0
    busy: bool = False
    lines: list = field(default_factory=list)
    finished: asyncio.Event = field(default_factory=asyncio.Event)
    ok: Optional[bool] = None
    refusal: Optional[str] = None
    # ``vault``: a Chutes-managed volume's wait for its owner's approval.
    kind: str = KIND_OWNER
    approval_code: Optional[str] = None
    image_digest: Optional[str] = None
    ssh_key_sha256: Optional[str] = None
    # How the key arrived (runtime events): ``owner-post`` or ``owner-prompt``.
    path: Optional[str] = None

    @property
    def label(self) -> str:
        return owner_phrase.volume_label(self.storage_uuid)


class VolumeKeyWaits:
    """The agent's volume-key waits, keyed by config_id (one placement waits at a time: the
    deploy holds the lifecycle lock while it waits)."""

    def __init__(
        self,
        store: VolumeKeyStore,
        *,
        clock: Callable[[], float] = time.time,
        poll_seconds: float = POLL_SECONDS,
        sleep=asyncio.sleep,
        approval_retry_seconds: float = APPROVAL_RETRY_SECONDS,
    ):
        self.store = store
        self.clock = clock
        self.poll_seconds = poll_seconds
        self.sleep = sleep
        self.approval_retry_seconds = approval_retry_seconds
        self._waits: dict[str, _Wait] = {}

    # --- what the heartbeat reads (never blocks) ----------------------------------------------

    def heartbeat(self) -> list[dict]:
        now = self.clock()
        for config_id, wait in list(self._waits.items()):
            if (
                wait.state not in ACTIVE_STATES
                and now - wait.since > FINISHED_RETENTION_SECONDS
            ):
                del self._waits[config_id]
        return [_entry(wait) for _config_id, wait in sorted(self._waits.items())]

    def current(self, config_id: Optional[str] = None) -> Optional[_Wait]:
        """The wait awaiting its key now (``config_id`` None: the only one)."""
        now = self.clock()
        awaiting = [
            wait
            for wait in self._waits.values()
            if wait.state == "awaiting" and now < wait.deadline and not wait.key.done()
        ]
        if config_id is not None:
            awaiting = [wait for wait in awaiting if wait.config_id == config_id]
        return awaiting[0] if len(awaiting) == 1 else None

    # --- the deploy's side -------------------------------------------------------------------

    async def wait(
        self,
        config_id: str,
        storage_uuid: str,
        name: str,
        key_check: Optional[str],
        timeout_seconds: int,
        *,
        ssh: bool = False,
        on_open: Optional[Callable] = None,
    ) -> tuple[bytes, str]:
        """Await the volume's key as ``(K, key_check)``. ``on_open(wait)`` runs once the wait is
        registered and its result is awaited as a closer at the end. Raises
        ``VolumeKeyFailure(volume_key_timeout)``, or ``RuntimeError`` when the launch stops."""
        now = self.clock()
        loop = asyncio.get_running_loop()
        wait = _Wait(
            config_id=config_id,
            storage_uuid=storage_uuid,
            name=name,
            key_check=key_check,
            ssh=ssh,
            state="awaiting",
            since=now,
            deadline=now + timeout_seconds,
            key=loop.create_future(),
        )
        self._drop_finished()
        self._waits[config_id] = wait
        closer = None
        try:
            await asyncio.to_thread(
                self.store.open_wait,
                config_id,
                storage_uuid,
                key_check,
                int(wait.deadline),
            )
            if on_open is not None:
                closer = await on_open(wait)
            logger.info(
                f"placement {config_id} awaits its owner's volume key until "
                f"{_rfc3339(wait.deadline)}"
            )
            while True:
                if wait.key.done():
                    key, check = wait.key.result()
                    wait.path = "owner-prompt"
                    await asyncio.to_thread(self.store.mark, config_id, STATE_APPLYING)
                    break
                taken = await asyncio.to_thread(self.store.take_key, config_id)
                if taken is not None:
                    key, check = taken, key_check
                    wait.path = "owner-post"
                    if not wait.key.done():
                        wait.key.set_result((key, check))
                    break
                remaining = wait.deadline - self.clock()
                if remaining <= 0:
                    wait.state = "timeout"
                    wait.since = self.clock()
                    self._discard_now(config_id)
                    logger.warning(
                        f"placement {config_id} received no volume key in {timeout_seconds} s"
                    )
                    raise VolumeKeyFailure(
                        VOLUME_KEY_TIMEOUT,
                        f"the volume was not unlocked within {timeout_seconds} s; nothing was "
                        "mounted",
                    )
                try:
                    await asyncio.wait_for(
                        wait.abort.wait(), timeout=min(self.poll_seconds, remaining)
                    )
                except TimeoutError:
                    continue
                raise RuntimeError("the launch ended while it awaited its volume key")
        except VolumeKeyFailure:
            raise
        except BaseException:
            self._waits.pop(config_id, None)
            self._discard_now(config_id)
            wait.finished.set()
            raise
        finally:
            if closer is not None:
                try:
                    await closer()
                except Exception as exc:  # noqa: BLE001 - the deploy goes on
                    logger.error(
                        f"the SSH unlock listener did not close: {type(exc).__name__}"
                    )
        wait.state = "applied"
        wait.since = self.clock()
        logger.info(f"placement {config_id} took its owner's volume key")
        return key, check

    def key_path(self, config_id: str) -> Optional[str]:
        """How the placement's key arrived (``owner-post`` or ``owner-prompt``), or None."""
        wait = self._waits.get(config_id)
        return wait.path if wait is not None else None

    def opened(
        self, config_id: str, ok: bool, line: str, refusal: Optional[str] = None
    ) -> None:
        """The volume opened (``ok``) or refused after the key was taken: the prompt's last
        progress line (and the refusal's code), and the hand-off record ``applied`` or gone.
        """
        wait = self._waits.get(config_id)
        if wait is not None:
            wait.lines.append(line)
            wait.ok = ok
            wait.refusal = None if ok else (refusal or "refused")
            wait.finished.set()
            if not ok:
                self._waits.pop(config_id, None)
        if ok:
            try:
                self.store.mark(config_id, STATE_APPLIED)
            except (OSError, RuntimeError, ValueError) as exc:
                logger.error(
                    f"could not record the applied volume key: {type(exc).__name__}"
                )
        else:
            self._discard_now(config_id)

    def _discard_now(self, config_id: str) -> None:
        try:
            self.store.discard(config_id)
        except (OSError, RuntimeError, ValueError) as exc:
            logger.error(
                f"could not remove the volume key hand-off of {config_id}: {type(exc).__name__}"
            )

    def _drop_finished(self) -> None:
        for other in [
            key
            for key, value in self._waits.items()
            if value.state not in ACTIVE_STATES
        ]:
            del self._waits[other]

    # --- a Chutes-managed volume's wait for its owner's approval ------------------------------

    async def await_approval(
        self,
        config_id: str,
        storage_uuid: str,
        code: str,
        *,
        image_digest: Optional[str],
        ssh_key_sha256: Optional[str],
        timeout_seconds: int,
        retry_seconds: Optional[float] = None,
    ) -> None:
        """Record one wait code of a vault open (the first starts the wait), sleep ``retry_seconds``
        and return so the open retries. Raises ``VolumeKeyFailure(volume_approval_timeout)`` after
        the deadline, or ``RuntimeError`` when the launch stops."""
        now = self.clock()
        wait = self._waits.get(config_id)
        if (
            wait is None
            or wait.kind != KIND_VAULT
            or wait.state != STATE_AWAITING_APPROVAL
            or wait.storage_uuid != storage_uuid
        ):
            self._drop_finished()
            wait = _Wait(
                config_id=config_id,
                storage_uuid=storage_uuid,
                name=storage_uuid,
                key_check=None,
                ssh=False,
                state=STATE_AWAITING_APPROVAL,
                since=now,
                deadline=now + timeout_seconds,
                key=asyncio.get_running_loop().create_future(),
                kind=KIND_VAULT,
            )
            self._waits[config_id] = wait
            logger.info(
                f"placement {config_id} awaits its owner's approval for its volume until "
                f"{_rfc3339(wait.deadline)} ({code})"
            )
        wait.approval_code = code
        wait.image_digest = image_digest
        wait.ssh_key_sha256 = ssh_key_sha256
        if retry_seconds is None:
            retry_seconds = self.approval_retry_seconds
        remaining = wait.deadline - now
        if remaining <= 0:
            wait.state = "timeout"
            wait.since = now
            logger.warning(
                f"placement {config_id}: its volume was not approved in {timeout_seconds} s "
                f"({code})"
            )
            raise VolumeKeyFailure(
                VOLUME_APPROVAL_TIMEOUT,
                f"the volume was not approved for this container within {timeout_seconds} s; "
                "nothing was mounted",
            )
        try:
            await asyncio.wait_for(
                wait.abort.wait(), timeout=min(retry_seconds, remaining)
            )
        except TimeoutError:
            return
        self._waits.pop(config_id, None)
        raise RuntimeError("the launch ended while it awaited its volume approval")

    def approved(self, config_id: str) -> None:
        """The vault volume opened: a wait it had is ``applied`` (kept for the retention)."""
        wait = self._waits.get(config_id)
        if wait is not None and wait.kind == KIND_VAULT:
            wait.state = "applied"
            wait.approval_code = None
            wait.since = self.clock()

    def approval_ended(self, config_id: str) -> None:
        """The vault open failed for another reason than the timeout: its live wait goes."""
        wait = self._waits.get(config_id)
        if (
            wait is not None
            and wait.kind == KIND_VAULT
            and wait.state == STATE_AWAITING_APPROVAL
        ):
            del self._waits[config_id]

    def abort(self, config_id: Optional[str] = None) -> None:
        for key, wait in self._waits.items():
            if config_id is None or key == config_id:
                wait.abort.set()

    async def end(self, config_id: str) -> None:
        self._waits.pop(config_id, None)
        try:
            if not await asyncio.to_thread(self.store.available):
                return
            await asyncio.to_thread(self.store.discard, config_id)
        except ValueError:
            return
        except (OSError, RuntimeError) as exc:
            logger.error(
                f"could not remove the volume key hand-off of {config_id}: {type(exc).__name__}"
            )

    async def sweep(self) -> None:
        if not await asyncio.to_thread(self.store.available):
            return
        removed = await asyncio.to_thread(self.store.sweep)
        if removed:
            logger.warning(f"removed {len(removed)} stale volume key hand-off file(s)")

    # --- the SSH prompt's decisions -------------------------------------------------------------

    async def offer_phrase(self, wait: _Wait, phrase) -> dict:
        """One typed phrase: ``ok`` (the key goes to the deploy), ``phrase_invalid`` (no disk
        attempt), ``phrase_wrong`` (its check differs). A phrase for a new volume (no check yet)
        is refused: that volume's key is the phrase the prompt generates."""
        try:
            entropy = owner_phrase.parse(phrase)
        except owner_phrase.PhraseInvalid as exc:
            return {"result": "phrase_invalid", "detail": exc.detail}
        if wait.key_check is None or wait.key.done():
            return {"result": "phrase_wrong"}
        if wait.wrong >= WRONG_BEFORE_DELAY:
            await self.sleep(WRONG_DELAY_SECONDS)
        key = bytes(owner_phrase.derive_key(entropy, wait.label))
        del entropy
        if not key_matches(wait.label, key, wait.key_check):
            wait.wrong += 1
            return {"result": "phrase_wrong"}
        if not wait.key.done():
            wait.key.set_result((key, wait.key_check))
        return {"result": "ok"}

    def adopt_generated(self, wait: _Wait, entropy: bytes) -> dict:
        """A new volume's generated phrase, confirmed by its owner: its key and check go to the
        deploy (the first confirm pins the check at the validator)."""
        if wait.key_check is not None or wait.key.done():
            return {"result": "too_many_attempts"}
        key = bytes(owner_phrase.derive_key(entropy, wait.label))
        wait.key.set_result((key, owner_phrase.key_check(key, wait.label)))
        return {"result": "ok"}


def _entry(wait: _Wait) -> dict:
    entry = {
        "config_id": wait.config_id,
        "storage_uuid": wait.storage_uuid,
        "state": wait.state,
        "since": _rfc3339(wait.since),
        "deadline": _rfc3339(wait.deadline),
        "ssh": wait.ssh,
    }
    if wait.kind == KIND_VAULT:
        entry.update(
            approval_code=wait.approval_code,
            image_digest=wait.image_digest,
            ssh_key_sha256=wait.ssh_key_sha256,
        )
    return entry


class PromptServer:
    """``owner_unlock_prompt``'s guest side for one waiting placement, on a unix socket."""

    def __init__(self, waits: VolumeKeyWaits, wait: _Wait, path: Path):
        self.waits = waits
        self.wait = wait
        self.path = Path(path)
        self._server: Optional[asyncio.AbstractServer] = None

    async def start(self) -> None:
        import os

        if self.path.exists() or self.path.is_symlink():
            self.path.unlink()
        self._server = await asyncio.start_unix_server(
            self._session, path=str(self.path), limit=MAX_LINE_BYTES
        )
        os.chmod(self.path, 0o600)

    async def close(self) -> None:
        if self._server is not None:
            self._server.close()
            self._server = None
        try:
            self.path.unlink()
        except FileNotFoundError:
            pass

    def _state(self) -> str:
        wait = self.wait
        if wait.key.done() or wait.state != "awaiting":
            return "done"
        if wait.busy:
            return "busy"
        return "new" if wait.key_check is None else "locked"

    async def _session(self, reader, writer) -> None:
        wait = self.wait
        generated: Optional[tuple[bytes, list, list]] = None
        attempts = 0
        holding = False

        async def send(message: dict) -> None:
            writer.write(
                (json.dumps(message, separators=(",", ":")) + "\n").encode("utf-8")
            )
            await writer.drain()

        try:
            while True:
                try:
                    line = await reader.readline()
                except (ValueError, asyncio.LimitOverrunError):
                    return
                if not line:
                    return
                try:
                    message = json.loads(line)
                except (UnicodeDecodeError, json.JSONDecodeError):
                    return
                op = message.get("op") if isinstance(message, dict) else None
                if op == "hello":
                    state = self._state()
                    if state in ("new", "locked"):
                        wait.busy = holding = True
                    await send({"state": state, "object": "volume", "name": wait.name})
                elif op == "generate" and holding and wait.key_check is None:
                    entropy, words = owner_phrase.generate()
                    positions = confirm_positions()
                    generated = (entropy, words, positions)
                    await send({"words": words, "confirm": positions})
                elif op == "confirm" and holding and generated is not None:
                    attempts += 1
                    typed = message.get("words")
                    if attempts > SESSION_ATTEMPTS:
                        await send({"result": "too_many_attempts"})
                    elif isinstance(typed, list) and owner_phrase.matches(
                        generated[1], generated[2], typed
                    ):
                        await send(self.waits.adopt_generated(wait, generated[0]))
                        generated = None
                    else:
                        await send({"result": "confirm_mismatch"})
                elif op == "unlock" and holding and wait.key_check is not None:
                    attempts += 1
                    if attempts > SESSION_ATTEMPTS:
                        await send({"result": "too_many_attempts"})
                    else:
                        await send(
                            await self.waits.offer_phrase(wait, message.get("phrase"))
                        )
                elif op == "progress":
                    # The session that unlocked, or another one following it (``busy``): the
                    # key first (or the wait's end), then the open's outcome.
                    if not wait.key.done():
                        ended = asyncio.ensure_future(wait.finished.wait())
                        remaining = max(1.0, wait.deadline - self.waits.clock())
                        await asyncio.wait(
                            {wait.key, ended},
                            timeout=remaining,
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        ended.cancel()
                    if not wait.key.done():
                        await send(
                            {
                                "done": True,
                                "ok": False,
                                "refusal": wait.refusal or "volume_key_timeout",
                            }
                        )
                        return
                    await send({"line": "Opening the volume…"})
                    try:
                        await asyncio.wait_for(wait.finished.wait(), timeout=900)
                    except TimeoutError:
                        pass
                    for text in wait.lines:
                        await send({"line": text})
                    answer = {"done": True, "ok": wait.ok is True}
                    if wait.ok is not True:
                        answer["refusal"] = wait.refusal or "refused"
                    await send(answer)
                    return
                else:
                    return
        except (ConnectionError, OSError):
            return
        finally:
            if holding:
                wait.busy = False
            try:
                writer.close()
            except Exception:  # noqa: BLE001
                pass
