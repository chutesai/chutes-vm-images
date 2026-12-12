"""The guest side of chutes-runtime-events/v1: extend the runtime register, keep and serve the log.

Only an image built with the capability file ``/etc/chutes-runtime-events.json`` (measured, exactly
``{"protocol": "chutes-runtime-events/v1"}``) records events; on any other image ``capability()`` is
False and nothing here runs. The protocol, the event bodies and the verifier rules are
``runtime_events`` (byte-identical in chutes-attest and the validator).

**Who extends.** The agent (root) extends ``agent-ready`` at each start, then ``placement``,
``key-release`` and ``teardown``; chutes-provision (root) extends ``guest-ops`` before it writes a
guest-login key or secret. Each extension happens before the step it records takes effect, and a
failed extension refuses the step.

**The state** lives in ``/run/chutes-runtime-events`` (tmpfs, 0755 root): ``log.json`` (0644) is the
served document ``{schema, register, algorithm, baseline, events}``, replaced atomically;
``pending.json`` (0600) holds the one event being extended; ``lock`` (0600) is the exclusive
``flock`` every writer and every evidence reader takes. The agent creates the state at its first
start in the boot (``initialize``): the baseline is the register's value then (TDX: after
rtmr3-extend.service; GCP SEV-SNP PCR15 must be zero; bare-metal SEV-SNP has no register and no
baseline). A verifier never takes the baseline from the log: it uses the release's pin.

**Crash safety.** An extension writes ``pending.json``, extends the register, appends the event to
the log, then removes the pending file. Under the lock, a pending file found later is kept when the
register shows it was extended and dropped when the register shows it was not; any other register
value is a ``RegisterError`` and every later extension and snapshot refuses (the guest then serves no
evidence that verifies, which is the safe outcome).

**Snapshots.** Evidence that carries the log (the runtime statement, registration, re-attestation,
the member-volume key request) is taken under the lock (``frozen``), so the served log replays
exactly to the register in the quote. The public ``/runtime-events/event-log`` route reads
``log.json`` without the lock; a direct verifier matches a prefix of it to the quote.
"""

from __future__ import annotations

import asyncio
import contextlib
import fcntl
import json
import os
import struct
import time
from pathlib import Path
from typing import Optional

from chutes_guest_common import runtime_events as rt

CAPABILITY_PATH = Path("/etc/chutes-runtime-events.json")
STATE_DIR = Path("/run/chutes-runtime-events")
LOG_NAME = "log.json"
PENDING_NAME = "pending.json"
LOCK_NAME = "lock"
BOOT_ID_PATH = Path("/proc/sys/kernel/random/boot_id")
LOCK_TIMEOUT_SECONDS = 120.0
LOCK_POLL_SECONDS = 0.05

RTMR3_PATH = Path("/sys/class/misc/tdx_guest/measurements/rtmr3:sha384")
RTMR_EXTENDER = "/usr/local/bin/tdx-rtmr-extend"
TPM_DEVICE = "/dev/tpmrm0"
PCR15_SYSFS = Path("/sys/class/tpm/tpm0/pcr-sha256/15")
PCR_INDEX = 15
TPM_ST_NO_SESSIONS = 0x8001
TPM_ST_SESSIONS = 0x8002
TPM_CC_PCR_EXTEND = 0x00000182
TPM_CC_PCR_READ = 0x0000017E
TPM_RS_PW = 0x40000009
TPM_ALG_SHA256 = 0x000B


class RegisterError(RuntimeError):
    """The register or the log could not be read or extended, or they disagree."""


def capability(path: Optional[Path] = None) -> bool:
    """True when this image records runtime events. A present file of any other content raises."""
    path = CAPABILITY_PATH if path is None else path
    if not os.path.lexists(path):
        return False
    try:
        document = json.loads(Path(path).read_text(encoding="ascii"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise RegisterError("the measured runtime events capability is unreadable") from exc
    if document != {"protocol": rt.PROTOCOL}:
        raise RegisterError("the measured runtime events capability names another protocol")
    return True


def boot_id(path: Optional[Path] = None) -> str:
    return Path(BOOT_ID_PATH if path is None else path).read_text(encoding="ascii").strip()


# --- registers ------------------------------------------------------------------------------------


class TdxRtmr3:
    """TDX RTMR3 through tsm-mr: read ``rtmr3:sha384``, extend with the measured
    ``tdx-rtmr-extend`` (the rtmr3-measure role's)."""

    name = "rtmr3"
    size = 48

    def __init__(self, *, path: Path = RTMR3_PATH, extender: str = RTMR_EXTENDER, run=None):
        self.path = Path(path)
        self.extender = extender
        self._run = run

    def read(self) -> bytes:
        try:
            value = self.path.read_bytes()
        except OSError as exc:
            raise RegisterError("RTMR3 is unreadable") from exc
        if len(value) != self.size:
            raise RegisterError("RTMR3 is not 48 bytes")
        return value

    def extend(self, digest: bytes) -> None:
        if len(digest) != self.size:
            raise RegisterError("an RTMR3 extension is 48 bytes")
        import subprocess  # nosec B404 - the measured extender, fixed argv

        run = self._run or subprocess.run
        try:
            run(
                [self.extender, "--index", "3", "--data", bytes(digest).hex()],
                check=True,
                capture_output=True,
                timeout=30,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise RegisterError("RTMR3 extension failed") from exc


def tpm_transact(device: str, command: bytes) -> bytes:
    """One raw TPM2 command on the resource-managed device; the whole response, or RegisterError."""
    try:
        fd = os.open(device, os.O_RDWR | os.O_CLOEXEC)
    except OSError as exc:
        raise RegisterError("the vTPM device is unavailable") from exc
    try:
        os.write(fd, command)
        response = os.read(fd, 4096)
    except OSError as exc:
        raise RegisterError("the vTPM command failed") from exc
    finally:
        os.close(fd)
    if len(response) < 10:
        raise RegisterError("the vTPM response is short")
    _tag, size, code = struct.unpack(">HII", response[:10])
    if size != len(response) or code != 0:
        raise RegisterError(f"the vTPM answered 0x{code:08x}")
    return response


class VtpmPcr15:
    """The GCE vTPM's PCR15 (sha256 bank): read from sysfs (or TPM2_PCR_Read), extend with a raw
    TPM2_PCR_Extend on the resource-managed device. Stage 0 uses the same register on owner VMs;
    a managed image runs no stage 0, and the labels differ."""

    name = "pcr15"
    size = 32

    def __init__(self, *, device: str = TPM_DEVICE, sysfs: Optional[Path] = PCR15_SYSFS):
        self.device = device
        self.sysfs = Path(sysfs) if sysfs is not None else None

    @staticmethod
    def extend_command(digest: bytes) -> bytes:
        auth = struct.pack(">IHBH", TPM_RS_PW, 0, 0, 0)
        body = (
            struct.pack(">I", PCR_INDEX)
            + struct.pack(">I", len(auth))
            + auth
            + struct.pack(">IH", 1, TPM_ALG_SHA256)
            + bytes(digest)
        )
        return struct.pack(">HII", TPM_ST_SESSIONS, 10 + len(body), TPM_CC_PCR_EXTEND) + body

    @staticmethod
    def read_command() -> bytes:
        select = bytearray(3)
        select[PCR_INDEX // 8] |= 1 << (PCR_INDEX % 8)
        body = struct.pack(">IHB", 1, TPM_ALG_SHA256, 3) + bytes(select)
        return struct.pack(">HII", TPM_ST_NO_SESSIONS, 10 + len(body), TPM_CC_PCR_READ) + body

    @staticmethod
    def parse_read(response: bytes) -> bytes:
        try:
            offset = 10 + 4
            (count,) = struct.unpack_from(">I", response, offset)
            offset += 4
            if count != 1:
                raise RegisterError("the vTPM read another selection")
            _alg, select_size = struct.unpack_from(">HB", response, offset)
            offset += 3 + select_size
            (digests,) = struct.unpack_from(">I", response, offset)
            offset += 4
            if digests != 1:
                raise RegisterError("the vTPM returned no PCR15 value")
            (size,) = struct.unpack_from(">H", response, offset)
            offset += 2
        except struct.error as exc:
            raise RegisterError("the vTPM read answer is malformed") from exc
        value = response[offset : offset + size]
        if size != 32 or len(value) != 32:
            raise RegisterError("the PCR15 value is not 32 bytes")
        return bytes(value)

    def read(self) -> bytes:
        if self.sysfs is not None and self.sysfs.exists():
            try:
                value = bytes.fromhex(self.sysfs.read_text(encoding="ascii").strip())
            except (OSError, ValueError, UnicodeDecodeError) as exc:
                raise RegisterError("PCR15 is unreadable") from exc
            if len(value) != self.size:
                raise RegisterError("PCR15 is not 32 bytes")
            return value
        return self.parse_read(tpm_transact(self.device, self.read_command()))

    def extend(self, digest: bytes) -> None:
        if len(digest) != self.size:
            raise RegisterError("a PCR15 extension is 32 bytes")
        tpm_transact(self.device, self.extend_command(digest))


def register_for(name: str):
    """The backend of a register name; None for ``report-data`` (no hardware register)."""
    if name == "rtmr3":
        return TdxRtmr3()
    if name == "pcr15":
        return VtpmPcr15()
    if name == "report-data":
        return None
    raise RegisterError(f"unknown runtime register {name!r}")


# --- the store ------------------------------------------------------------------------------------


def _write_atomic(path: Path, data: bytes, mode: int) -> None:
    temporary = path.with_name(path.name + ".tmp")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW | os.O_CLOEXEC, mode)
    try:
        os.write(fd, data)
        os.fchmod(fd, mode)
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(temporary, path)


class Store:
    """The runtime event log of this boot: one register, one log, one lock."""

    def __init__(
        self,
        register_name: str,
        *,
        backend=None,
        state_dir: Optional[Path] = None,
        lock_timeout: float = LOCK_TIMEOUT_SECONDS,
    ):
        if register_name not in rt.REGISTERS:
            raise RegisterError(f"unknown runtime register {register_name!r}")
        self.register_name = register_name
        self.algorithm = rt.REGISTERS[register_name][0]
        self.backend = backend if backend is not None else register_for(register_name)
        self.state_dir = Path(STATE_DIR if state_dir is None else state_dir)
        self.lock_timeout = lock_timeout

    # paths
    @property
    def log_path(self) -> Path:
        return self.state_dir / LOG_NAME

    @property
    def pending_path(self) -> Path:
        return self.state_dir / PENDING_NAME

    @property
    def lock_path(self) -> Path:
        return self.state_dir / LOCK_NAME

    # locking: a fresh open file description per hold, so two holders in one process exclude each
    # other like two processes; polled, so an awaiting holder can be cancelled without a stray lock.
    def _open_lock(self) -> int:
        self.state_dir.mkdir(mode=0o755, parents=True, exist_ok=True)
        return os.open(self.lock_path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)

    @contextlib.contextmanager
    def _locked(self):
        fd = self._open_lock()
        try:
            deadline = time.monotonic() + self.lock_timeout
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise RegisterError("the runtime event log stayed locked") from None
                    time.sleep(LOCK_POLL_SECONDS)
            yield
        finally:
            os.close(fd)

    @contextlib.asynccontextmanager
    async def _alocked(self):
        fd = self._open_lock()
        try:
            deadline = time.monotonic() + self.lock_timeout
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise RegisterError("the runtime event log stayed locked") from None
                    await asyncio.sleep(LOCK_POLL_SECONDS)
            yield
        finally:
            os.close(fd)

    # the log
    def _read_document(self) -> Optional[dict]:
        try:
            raw = self.log_path.read_bytes()
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise RegisterError("the runtime event log is unreadable") from exc
        try:
            document = json.loads(raw)
        except ValueError as exc:
            raise RegisterError("the runtime event log is not JSON") from exc
        if (
            not isinstance(document, dict)
            or set(document) != rt.LOG_KEYS
            or document["schema"] != rt.LOG_SCHEMA
            or document["register"] != self.register_name
        ):
            raise RegisterError("the runtime event log is not this register's")
        return document

    def _write_document(self, document: dict) -> None:
        _write_atomic(self.log_path, rt.canonical(document), 0o644)

    def _value(self, document: dict, extra: Optional[bytes] = None) -> Optional[bytes]:
        if self.backend is None:
            return None
        digests = [bytes.fromhex(item["digest"]) for item in document["events"]]
        if extra is not None:
            digests.append(extra)
        return rt.replay(bytes.fromhex(document["baseline"]), digests, self.algorithm)

    def _reconcile(self, document: dict) -> dict:
        """Settle a pending event from an interrupted extension; then the register must replay."""
        if os.path.lexists(self.pending_path):
            try:
                pending = json.loads(self.pending_path.read_bytes())
                digest = bytes.fromhex(pending["digest"])
            except (OSError, ValueError, KeyError, TypeError) as exc:
                raise RegisterError("the pending runtime event is unreadable") from exc
            current = self.backend.read() if self.backend is not None else None
            if self.backend is not None and current == self._value(document, digest):
                document["events"].append(pending)
                self._write_document(document)
            elif self.backend is not None and current != self._value(document):
                raise RegisterError("the runtime register does not replay to its log")
            self.pending_path.unlink()
        if self.backend is not None and self.backend.read() != self._value(document):
            raise RegisterError("the runtime register does not replay to its log")
        return document

    def _load(self) -> dict:
        document = self._read_document()
        if document is None:
            raise RegisterError("the runtime event log was not initialized this boot")
        return self._reconcile(document)

    # public
    def initialize(self) -> None:
        """At the agent's first start in this boot: record the register's baseline and an empty
        log; a later start (same boot) keeps the existing log."""
        with self._locked():
            if self._read_document() is not None:
                self._load()
                return
            baseline = None
            if self.backend is not None:
                value = self.backend.read()
                if self.register_name == "pcr15" and value != bytes(32):
                    raise RegisterError("PCR15 is not zero at the agent's first start")
                baseline = value.hex()
            self._write_document(rt.build_document(self.register_name, baseline, []))

    def extend(self, label: str, body: dict) -> None:
        """Extend one event and append it to the log, under the lock."""
        rt.validate_body(label, body)
        with self._locked():
            self._extend_locked(self._load(), label, body)

    def _extend_locked(self, document: dict, label: str, body: dict) -> None:
        raw = rt.canonical(body)
        digest = rt.event_digest(label, raw, self.algorithm)
        entry = rt.build_document(self.register_name, None, [(label, raw, digest)])["events"][0]
        grown = {**document, "events": [*document["events"], entry]}
        if len(grown["events"]) > rt.MAX_EVENTS or len(rt.canonical(grown)) > rt.MAX_LOG_BYTES:
            raise RegisterError("the runtime event log is full for this boot")
        _write_atomic(self.pending_path, rt.canonical(entry), 0o600)
        if self.backend is not None:
            self.backend.extend(digest)
        self._write_document(grown)
        self.pending_path.unlink()
        if self.backend is not None and self.backend.read() != self._value(grown):
            raise RegisterError("the runtime register did not take the event")

    def document(self) -> dict:
        with self._locked():
            return self._load()

    @contextlib.asynccontextmanager
    async def frozen(self):
        """Hold the lock and yield the log: no event is extended until the caller's quote is
        taken, so the log replays exactly to the quoted register."""
        async with self._alocked():
            yield await asyncio.to_thread(self._load)

    def state(self) -> rt.State:
        """The rules over this boot's own log (the guest refuses what a verifier would)."""
        document = self.document()
        events = rt.parse_log(
            document, register=self.register_name, baseline=document["baseline"]
        )
        return rt.evaluate(events)

    def close_placement(self, config_id: str, reason: str) -> bool:
        """Extend ``teardown`` (with the placement's recorded generation) when ``config_id`` is
        the log's open or interrupted placement; False otherwise."""
        with self._locked():
            document = self._load()
            events = rt.parse_log(
                document, register=self.register_name, baseline=document["baseline"]
            )
            open_body = _open_placement(events)
            if open_body is None or open_body["config_id"] != config_id:
                return False
            body = {
                "config_id": config_id,
                "placement_generation": open_body["placement_generation"],
                "reason": reason,
            }
            rt.validate_body(rt.TEARDOWN, body)
            self._extend_locked(document, rt.TEARDOWN, body)
            return True


def _open_placement(events) -> Optional[dict]:
    current = None
    for event in events:
        if event.label == rt.PLACEMENT:
            current = event.body
        elif event.label == rt.TEARDOWN:
            current = None
    return current


def open_placement(store: Store) -> Optional[dict]:
    """The log's open placement body, or None (grammar not checked)."""
    document = store.document()
    events = rt.parse_log(document, register=store.register_name, baseline=document["baseline"])
    return _open_placement(events)


def existing(state_dir: Optional[Path] = None, *, backend=None) -> Store:
    """The store the agent initialized this boot (chutes-provision, readers); RegisterError when
    there is none."""
    state_dir = Path(STATE_DIR if state_dir is None else state_dir)
    path = state_dir / LOG_NAME
    try:
        document = json.loads(path.read_bytes())
        name = document["register"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise RegisterError("no runtime event log exists this boot") from exc
    return Store(name, backend=backend, state_dir=state_dir)


# --- the process's store (the agent) ---------------------------------------------------------------

_ACTIVE: Optional[Store] = None


def activate(store: Optional[Store]) -> Optional[Store]:
    global _ACTIVE
    _ACTIVE = store
    return store


def current() -> Optional[Store]:
    return _ACTIVE


@contextlib.asynccontextmanager
async def frozen_log(store: Optional[Store] = None):
    """The active store's ``frozen`` log, or None on an image without runtime events."""
    store = store if store is not None else _ACTIVE
    if store is None:
        yield None
        return
    async with store.frozen() as document:
        yield document


async def extend(label: str, body: dict, store: Optional[Store] = None) -> None:
    """Extend on the active store (a thread: the lock and the register block); no-op without one."""
    store = store if store is not None else _ACTIVE
    if store is None:
        return
    await asyncio.to_thread(store.extend, label, body)


def has_register(store: Optional[Store]) -> bool:
    return store is not None and store.backend is not None


