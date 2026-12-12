"""The build-tool test gate, shared by the tests that need real build tools.

Tool-dependent tests (e2fsprogs, qemu-img, pigz, root, a loop device, a second filesystem) skip by
default and fail instead on a missing prerequisite once ``CHUTES_REQUIRE_BUILD_TESTS=1`` is set.
Only a run with the variable set and no skips exercises them (as root, with a tmpfs named in
``CHUTES_TEST_SECOND_FS_DIR``). Host tests import this module with ``tests/unit`` on ``sys.path``.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import NoReturn

import pytest

REQUIRE_VARIABLE = "CHUTES_REQUIRE_BUILD_TESTS"
SECOND_FS_VARIABLE = "CHUTES_TEST_SECOND_FS_DIR"
LOOP_CONTROL = "/dev/loop-control"


def required() -> bool:
    """True when the run asked for the build-tool tests (exactly ``CHUTES_REQUIRE_BUILD_TESTS=1``)."""
    return os.environ.get(REQUIRE_VARIABLE) == "1"


def unavailable(reason: str) -> NoReturn:
    """Skip, or fail when the gate is set: a missing prerequisite is never a pass."""
    if required():
        pytest.fail(f"{reason} ({REQUIRE_VARIABLE}=1 requires it)")
    pytest.skip(reason)


def require_tools(*tools: str) -> None:
    missing = [tool for tool in tools if shutil.which(tool) is None]
    if missing:
        unavailable("/".join(missing) + " unavailable")


def require_root() -> None:
    if os.geteuid() != 0:
        unavailable("root required")


def require_loop_device() -> None:
    require_root()
    require_tools("losetup")
    if not os.path.exists(LOOP_CONTROL):
        unavailable(f"no {LOOP_CONTROL}")


def _device(path: str | Path) -> int:
    return os.stat(path).st_dev


@contextlib.contextmanager
def second_filesystem(reference: str | Path) -> Iterator[Path]:
    """A fresh directory on another filesystem than ``reference``'s (``st_dev`` differs).

    The root comes from ``CHUTES_TEST_SECOND_FS_DIR``; the directory is removed on exit.
    """
    root = os.environ.get(SECOND_FS_VARIABLE, "")
    if not root:
        unavailable(f"{SECOND_FS_VARIABLE} is not set")
    if not os.path.isdir(root):
        unavailable(f"{SECOND_FS_VARIABLE}={root} is not a directory")
    if _device(root) == _device(reference):
        unavailable(f"{root} and {reference} are on one filesystem")
    path = Path(tempfile.mkdtemp(prefix="build-gate-", dir=root))
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)
