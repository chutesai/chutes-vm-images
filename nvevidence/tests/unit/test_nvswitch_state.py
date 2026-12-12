"""The NSCQ state reader prints raw TNVL statuses only after every return code is 0.

Statuses -1, 0, 1, 2 and 3 are printed raw and the shared consumer rule admits only 3; a callback
return code 1 (``NSCQ_RC_WARNING_RDT_INIT_FAILURE``) or -7, a session code other than 0, a callback
that never fires (``return_code`` left ``None``; a stale code of the previous call is never
reused), a ``"NOT PRESENT"`` status, a missing uuid and a duplicate uuid are exit 1 with no line;
the reader never calls the SDK's bit helpers and holds the NSCQ lock for its whole run.
"""

from __future__ import annotations

import ast
import fcntl
import json
from pathlib import Path

import pytest

from chutes_nvevidence import nvswitch_state

UUIDS = ["SWX-0001", "SWX-0002", "SWX-0003", "SWX-0004"]
TNVL = b"/config/pcie_mode"
UUID_PATH = b"/{nvswitch}/id/uuid"


def _uuid_callbacks(uuids, rc=0):
    def fire(handler):
        for uuid in uuids:
            handler.uuid.append(uuid)
            handler.return_code = rc

    return [fire]


def _status_callback(uuid, status, rc=0):
    def fire(handler):
        handler.tnvl_status[uuid] = status
        handler.return_code = rc

    return [fire]


def _script(stub_nscq, statuses, *, uuids=None, overrides=None):
    uuids = UUIDS if uuids is None else uuids
    script = {UUID_PATH: {"callbacks": _uuid_callbacks(uuids)}}
    for uuid, status in zip(sorted(set(uuids)), statuses):
        script[b"/" + uuid.encode() + TNVL] = {
            "callbacks": _status_callback(uuid, status)
        }
    script.update(overrides or {})
    stub_nscq.script = script


def _main(capfd, count=4):
    code = nvswitch_state.main(["--expected-count", str(count)])
    out, _err = capfd.readouterr()
    return code, out


@pytest.mark.parametrize("statuses", [[3, 3, 3, 3], [3, -1, 0, 2], [1, 1, 1, 1]])
def test_raw_statuses_are_printed_unjudged_in_one_line(stub_nscq, capfd, statuses):
    _script(stub_nscq, statuses)
    code, out = _main(capfd)
    assert code == 0
    lines = [line for line in out.splitlines() if line.strip()]
    assert len(lines) == 1
    assert json.loads(lines[0]) == {
        "schema": "chutes.nvswitch-state",
        "version": 1,
        "nvswitches": [
            {"uuid": uuid, "tnvl_status": status}
            for uuid, status in zip(UUIDS, statuses)
        ],
    }


def test_only_locked_is_the_admitted_value():
    assert nvswitch_state.NSCQ_DEVICE_TNVL_MODE_LOCKED == 3


@pytest.mark.parametrize(
    "overrides",
    [
        # callback warning (NSCQ_RC_WARNING_RDT_INIT_FAILURE) and a negative error
        {b"/SWX-0002" + TNVL: {"callbacks": _status_callback("SWX-0002", 3, rc=1)}},
        {b"/SWX-0002" + TNVL: {"callbacks": _status_callback("SWX-0002", 3, rc=-7)}},
        # the session code of one call is a warning
        {
            b"/SWX-0003"
            + TNVL: {"callbacks": _status_callback("SWX-0003", 3), "session_rc": 1}
        },
        # a callback that never fires: return_code stays None (never the stale 0)
        {b"/SWX-0004" + TNVL: {"callbacks": []}},
        # the uuid enumeration itself warns
        {UUID_PATH: {"callbacks": _uuid_callbacks(UUIDS, rc=1)}},
    ],
    ids=[
        "callback-warning",
        "callback-error",
        "session-warning",
        "silent-callback",
        "uuid-warning",
    ],
)
def test_any_nonzero_or_missing_return_code_refuses(stub_nscq, capfd, overrides):
    _script(stub_nscq, [3, 3, 3, 3], overrides=overrides)
    code, out = _main(capfd)
    assert code == 1
    assert out == ""


def test_a_status_callback_that_fires_for_another_switch_leaves_not_present(
    stub_nscq, capfd
):
    _script(
        stub_nscq,
        [3, 3, 3, 3],
        overrides={b"/SWX-0001" + TNVL: {"callbacks": _status_callback("SWX-0002", 3)}},
    )
    code, out = _main(capfd)
    assert (code, out) == (1, "")


@pytest.mark.parametrize(
    ("uuids", "statuses"),
    [
        (UUIDS[:3], [3, 3, 3]),
        (UUIDS + ["SWX-0005"], [3, 3, 3, 3, 3]),
        (["SWX-0001", "SWX-0001", "SWX-0002", "SWX-0003"], [3, 3, 3]),
    ],
    ids=["missing", "extra", "duplicate"],
)
def test_the_switch_count_must_be_exact_and_distinct(stub_nscq, capfd, uuids, statuses):
    _script(stub_nscq, statuses, uuids=uuids)
    code, out = _main(capfd)
    assert (code, out) == (1, "")


@pytest.mark.parametrize("status", ["NOT PRESENT", None, True, 3.0])
def test_a_non_integer_status_refuses(stub_nscq, capfd, status):
    _script(stub_nscq, [3, 3, status, 3])
    code, out = _main(capfd)
    assert (code, out) == (1, "")


def test_a_negative_session_error_raising_inside_nscq_refuses(stub_nscq, capfd):
    def boom(_handler):
        raise RuntimeError("NSCQError(-7)")

    _script(stub_nscq, [3, 3, 3, 3], overrides={UUID_PATH: {"callbacks": [boom]}})
    code, out = _main(capfd)
    assert (code, out) == (1, "")


def test_the_reader_holds_the_nscq_lock_for_its_whole_run(stub_nscq, capfd, tmp_path):
    held = []

    def probe(handler):
        # While the reader runs, a second exclusive non-blocking flock must fail.
        import os

        descriptor = os.open(tmp_path / "nscq.lock", os.O_RDONLY)
        try:
            with pytest.raises(BlockingIOError):
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            held.append(True)
        finally:
            os.close(descriptor)
        for uuid in UUIDS:
            handler.uuid.append(uuid)
            handler.return_code = 0

    _script(stub_nscq, [3, 3, 3, 3], overrides={UUID_PATH: {"callbacks": [probe]}})
    code, _out = _main(capfd)
    assert code == 0 and held == [True]


def test_the_reader_never_uses_the_sdk_bit_helpers():
    source = Path(nvswitch_state.__file__).read_text(encoding="utf-8")
    names = {
        node.attr
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Attribute)
    }
    assert not names & {"is_switch_tnvl_mode", "is_switch_lock_mode"}
    assert (
        "get_switch_tnvl_status" not in names
    )  # the SDK wrapper drops the session code


@pytest.mark.parametrize("count", [0, 65])
def test_the_expected_count_is_bounded(stub_nscq, capfd, count):
    _script(stub_nscq, [3, 3, 3, 3])
    code, out = _main(capfd, count)
    assert (code, out) == (1, "")
