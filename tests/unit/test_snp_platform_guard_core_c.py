"""The shipped decision code of the checking firmware over the transcript vectors.

The portable C99 core ``ChutesPlatformTableGuardCore.c`` (from patch 0004) is compiled with the
host's C compiler and driven through ``ctypes`` by ``firmware/platform_guard_vectors.py``, the
driver the recipe's build container runs; it agrees with the Python model on every case. A missing
compiler fails the test.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PATCH = ROOT / "firmware/patches/amd-sev-checked/0004-snp-acpi-transcript-check.patch"
VECTORS = ROOT / "tests/fixtures/snp_platform_transcript_vectors_v1.json"
CORE_DIR = "OvmfPkg/Library/ChutesPlatformTableGuardLib/"


def _driver():
    spec = importlib.util.spec_from_file_location(
        "platform_guard_vectors", ROOT / "firmware" / "platform_guard_vectors.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def compiler() -> str:
    """The C compiler: CC, then gcc/cc on PATH (fail, never skip)."""

    for candidate in (
        os.environ.get("CC"),
        shutil.which("gcc"),
        shutil.which("cc"),
    ):
        if candidate and Path(candidate).exists():
            return candidate
    raise AssertionError(
        "the platform guard core test needs a C compiler (set CC); it fails rather than skips"
    )


def new_file(path: str) -> bytes:
    """A file patch 0004 creates, exactly as the applier would write it."""

    lines = PATCH.read_bytes().split(b"\n")
    index = lines.index(b"+++ b/" + path.encode())
    assert lines[index - 1] == b"--- /dev/null"
    assert lines[index + 1].startswith(b"@@ -0,0 +1,")
    body = []
    for line in lines[index + 2 :]:
        if not line.startswith(b"+"):
            break
        body.append(line[1:] + b"\n")
    return b"".join(body)


def test_the_shipped_core_agrees_with_every_vector(tmp_path):
    for name in ("ChutesPlatformTableGuardCore.c", "ChutesPlatformTableGuardCore.h"):
        (tmp_path / name).write_bytes(new_file(CORE_DIR + name))
    problems = _driver().run(
        compiler(), tmp_path / "ChutesPlatformTableGuardCore.c", VECTORS
    )
    assert problems == []


def test_the_core_needs_no_edk2_or_libc_header():
    core = new_file(CORE_DIR + "ChutesPlatformTableGuardCore.c").decode()
    header = new_file(CORE_DIR + "ChutesPlatformTableGuardCore.h").decode()
    includes = [
        line.strip()
        for line in (core + header).splitlines()
        if line.startswith("#include")
    ]
    assert includes == ['#include "ChutesPlatformTableGuardCore.h"']
    # No library call a freestanding edk2 build would have to provide.
    for call in ("memset", "memcpy", "strlen", "strcmp", "malloc", "printf"):
        assert f"{call} (" not in core and f"{call}(" not in core, call


def test_a_missing_compiler_fails_never_skips(tmp_path, capsys):
    (tmp_path / "core.c").write_bytes(
        new_file(CORE_DIR + "ChutesPlatformTableGuardCore.c")
    )
    code = _driver().main(
        [
            "--cc",
            str(tmp_path / "no-compiler"),
            "--core",
            str(tmp_path / "core.c"),
            "--vectors",
            str(VECTORS),
        ]
    )
    assert code == 2
    assert "is not usable" in capsys.readouterr().err
