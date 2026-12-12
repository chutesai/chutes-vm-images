"""The suite-wide guard (``conftest._no_fence_poweroff``) keeps every case of a module that loads
``chutes_agent.service`` from powering off the machine or ending pytest through the agent's fence
backstop: a fired backstop leaves with ``_hard_exit(78)`` (``os._exit``), so the guard replaces
the exit as well as the power-off request.
"""

import threading

from chutes_agent import service


def test_the_suite_guard_replaces_the_exit_and_the_power_off():
    # The real functions' code objects are named after them; the guard's replacements are not.
    assert service._hard_exit.__code__.co_name != "_hard_exit"
    assert service._request_poweroff.__code__.co_name != "_request_poweroff"
    assert service._hard_exit(78) is None  # returns: the process is still here


def test_a_backstop_armed_in_a_case_is_tracked_and_its_exit_is_the_guards():
    backstop = service._FenceBackstop()
    assert "_no_fence_poweroff" in service._FenceBackstop.arm.__qualname__
    backstop.arm("suite-guard probe")
    try:
        assert backstop.armed
        timer = backstop._timer
        assert isinstance(timer, threading.Timer) and timer.daemon
        # The exit and the power-off request the timer captured at arming are the guard's.
        _reason, exit_process, request_poweroff = timer.args
        assert exit_process.__code__.co_name != "_hard_exit"
        assert request_poweroff.__code__.co_name != "_request_poweroff"
    finally:
        backstop.disarm()
