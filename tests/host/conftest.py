import os
import sys

import pytest

# chutes.guest is not an installed package: the tests import it from host-tools/scripts/.
_HOST_SCRIPTS = os.path.join(
    os.path.dirname(__file__), os.pardir, os.pardir, "host-tools", "scripts"
)
if os.path.abspath(_HOST_SCRIPTS) not in sys.path:
    sys.path.insert(0, os.path.abspath(_HOST_SCRIPTS))


@pytest.fixture(autouse=True)
def started_as_launched(monkeypatch):
    """The launch tests replace the start itself, so the host has neither the TAP nor the process that the
    launch looks at afterwards. ``test_guest_isolation.py`` covers both, the refusals included.
    """
    from chutes.guest import __main__ as guest_main

    monkeypatch.setattr(guest_main, "require_free_tap", lambda tap: None)
    monkeypatch.setattr(guest_main, "require_unused_user", lambda guest_cid: None)
    monkeypatch.setattr(guest_main, "tap_is_plain", lambda tap: True)
    monkeypatch.setattr(guest_main, "read_pid", lambda pidfile: 1)
    monkeypatch.setattr(guest_main, "unconfined_thread", lambda *_, **__: None)
    monkeypatch.setattr(guest_main, "missing_limits", lambda pid, limits: None)
    monkeypatch.setattr(guest_main, "record_check", lambda *_: None)
    monkeypatch.setattr(guest_main, "limit_locked_memory", lambda argv: None)
