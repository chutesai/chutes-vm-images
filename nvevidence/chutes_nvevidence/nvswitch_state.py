"""Guest-local NSCQ NVSwitch state reader and the NSCQ lock.

Run as ``python -m chutes_nvevidence.nvswitch_state --expected-count m`` (installed as
``/usr/local/bin/chutes-nvswitch-state``). It prints exactly one line::

    {"nvswitches": [{"tnvl_status": <int>, "uuid": "<uuid>"}, ...], "schema": "chutes.nvswitch-state", "version": 1}

with the RAW NSCQ TNVL enum of every switch (``UNKNOWN -1, DISABLED 0, ENABLED 1, FAILURE 2,
LOCKED 3``), sorted by uuid, and never judges the values: every consumer admits
``tnvl_status == 3`` (``NSCQ_DEVICE_TNVL_MODE_LOCKED``) only. The reader is built on the pinned
SDK's ``NSCQHandler`` session and trusts nothing the SDK wrappers discard: before EVERY call it
resets the handler's class-level ``return_code`` and clears its class-level ``tnvl_status`` map
(a callback that never fires would otherwise leave a stale answer), calls the session's
``path_observe`` itself so the session return code is kept, and requires the session code AND the
callback's code to equal ``NSCQ_RC_SUCCESS`` (0) -- a positive warning (e.g.
``NSCQ_RC_WARNING_RDT_INIT_FAILURE``), a negative error and ``None`` all refuse. Every status must
be an ``int`` (the handler's ``"NOT PRESENT"`` default refuses), the uuids distinct and exactly
``--expected-count``. The SDK's bit helpers ``is_switch_tnvl_mode``/``is_switch_lock_mode`` are
never used: they test bits of an enum, so ``UNKNOWN`` would read as TNVL and locked. Any refusal
exits 1 with no line on stdout.

``nscq_lock()`` is the ONE guest-local exclusive lock of NSCQ users: the reader holds it for its
whole run and the evidence collector around its switch round only, so the guest agent's periodic
GPU state check and a fabric collection never use NSCQ concurrently. Acquisition blocks; the
caller's own subprocess timeout bounds it (a timeout fails closed).
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
import sys
from pathlib import Path
from typing import Any, Iterator, Optional

NSCQ_LOCK_PATH = Path("/run/lock/chutes-nvevidence-nscq.lock")
# Held for every evidence collection, whatever process runs it (taken before the NSCQ lock).
EVIDENCE_LOCK_PATH = Path("/run/lock/chutes-nvevidence.lock")
NVSWITCH_STATE_SCHEMA = "chutes.nvswitch-state"
NVSWITCH_STATE_VERSION = 1
NSCQ_RC_SUCCESS = 0
NSCQ_DEVICE_TNVL_MODE_LOCKED = 3
MAX_NVSWITCHES = 64


class NvSwitchStateError(RuntimeError):
    """The NSCQ state could not be read exactly (the reader prints nothing and exits 1)."""


@contextlib.contextmanager
def nscq_lock(path: Optional[Path] = None) -> Iterator[None]:
    """Hold the guest-local exclusive NSCQ lock (``flock`` on a root-owned run file)."""

    descriptor = os.open(
        path if path is not None else NSCQ_LOCK_PATH, os.O_RDONLY | os.O_CREAT, 0o644
    )
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        os.close(descriptor)


@contextlib.contextmanager
def evidence_lock(path: Optional[Path] = None) -> Iterator[None]:
    """Hold the guest-wide exclusive evidence-collection lock (``flock`` on a run file)."""

    descriptor = os.open(
        path if path is not None else EVIDENCE_LOCK_PATH, os.O_RDONLY | os.O_CREAT, 0o644
    )
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        os.close(descriptor)


def _return_code(value: Any) -> Optional[int]:
    """An NSCQ return code as an int (a ctypes ``nscq_rc_t`` or an int), else ``None``."""

    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    inner = getattr(value, "value", None)
    if isinstance(inner, int) and not isinstance(inner, bool):
        return inner
    return None


def read_nvswitch_state(expected_count: int) -> dict[str, Any]:
    """The raw TNVL status of exactly ``expected_count`` switches (raises on any deviation)."""

    if (
        not isinstance(expected_count, int)
        or isinstance(expected_count, bool)
        or not 1 <= expected_count <= MAX_NVSWITCHES
    ):
        raise NvSwitchStateError(
            f"expected NVSwitch count must be in 1..{MAX_NVSWITCHES}"
        )
    from nv_attestation_sdk.verifiers.nv_switch_verifier.nscq import NSCQHandler

    handler = NSCQHandler()

    def observe(path: bytes, callback) -> None:
        NSCQHandler.return_code = None
        session_code = _return_code(handler.nscq_session.path_observe(path, callback))
        callback_code = _return_code(NSCQHandler.return_code)
        if session_code != NSCQ_RC_SUCCESS or callback_code != NSCQ_RC_SUCCESS:
            raise NvSwitchStateError(
                f"NSCQ path {path!r} returned session code {session_code!r} "
                f"and callback code {callback_code!r}"
            )

    NSCQHandler.uuid = []
    observe(NSCQHandler.UUID_PATH, NSCQHandler._device_uuid_callback)
    uuids = list(NSCQHandler.uuid)
    if (
        len(uuids) != expected_count
        or len(set(uuids)) != len(uuids)
        or any(not isinstance(uuid, str) or not uuid for uuid in uuids)
    ):
        raise NvSwitchStateError(
            f"NSCQ reported {len(uuids)} switch uuid(s); expected {expected_count} distinct"
        )
    nvswitches = []
    for uuid in sorted(uuids):
        NSCQHandler.tnvl_status.clear()
        observe(
            handler._build_path(uuid) + NSCQHandler.TNVL_STATUS_PATH,
            NSCQHandler._device_tnvl_status_callback,
        )
        # A plain lookup never inserts the class-level defaultdict's "NOT PRESENT".
        status = dict(NSCQHandler.tnvl_status).get(uuid)
        if type(status) is not int:
            raise NvSwitchStateError(
                f"NSCQ TNVL status of {uuid} is not an integer: {status!r}"
            )
        nvswitches.append({"uuid": uuid, "tnvl_status": status})
    return {
        "schema": NVSWITCH_STATE_SCHEMA,
        "version": NVSWITCH_STATE_VERSION,
        "nvswitches": nvswitches,
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="chutes-nvswitch-state",
        description="Print the raw NSCQ TNVL status of every passed-through NVSwitch.",
    )
    parser.add_argument("--expected-count", type=int, required=True)
    args = parser.parse_args(argv)
    # Descriptor-level stdout discipline: any library write during the NSCQ run lands on
    # stderr; stdout carries exactly the one document line (or nothing).
    sys.stdout.flush()
    saved_stdout = os.dup(1)
    document = None
    try:
        os.dup2(2, 1)
        with contextlib.redirect_stdout(sys.stderr):
            with nscq_lock():
                document = read_nvswitch_state(args.expected_count)
    except (Exception, SystemExit) as exc:  # noqa: BLE001 - every failure is a refusal
        print(f"NVSwitch state refused: {exc!r}", file=sys.stderr)
        document = None
    finally:
        sys.stdout.flush()
        os.dup2(saved_stdout, 1)
        os.close(saved_stdout)
    if document is None:
        return 1
    sys.stdout.write(json.dumps(document, sort_keys=True, separators=(",", ":")) + "\n")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
