#!/usr/bin/env python3
"""Fail closed unless a GPU build's DKMS made no signing key and signed no module.

    verify-dkms-unsigned.py --kernel RELEASE [--root DIR]

The gpu role runs this in the build guest after the NVIDIA DKMS build, whose drop-in sets
``try_sign_modules="false"`` so dkms makes no per-build Secure Boot key. It exits 1 when a DKMS or
shim signing key or certificate exists (checked by name, never opened), when RELEASE has no
DKMS-built module or one is not a regular file, or when any module ends with the module signature
magic. Exit 2 is a usage error.
"""

from __future__ import annotations

import argparse
import gzip
import lzma
import os
import re
import stat
import subprocess  # nosec B404
import sys
import zlib
from collections.abc import Iterator
from pathlib import Path

MAGIC = b"~Module signature appended~\n"
KERNEL_RELEASE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+~-]*")
KEY_FILES = ("var/lib/dkms/mok.key", "var/lib/dkms/mok.pub")
SHIM_MOK_DIR = "var/lib/shim-signed/mok"
CHUNK = 1 << 20


class Refused(Exception):
    """The check fails: the build's DKMS signing state is not the expected unsigned one."""


def key_material(root: Path) -> list[str]:
    """Signing key or certificate paths that exist (lstat only; nothing is opened or read)."""
    found = [f"/{rel}" for rel in KEY_FILES if os.path.lexists(root / rel)]
    mok = root / SHIM_MOK_DIR
    if os.path.lexists(mok):
        if mok.is_symlink() or not mok.is_dir():
            found.append(f"/{SHIM_MOK_DIR} (not a directory)")
        else:
            found.extend(f"/{SHIM_MOK_DIR}/{name}" for name in sorted(os.listdir(mok)))
    return found


def modules(root: Path, kernel: str) -> tuple[list[Path], list[Path]]:
    """The DKMS-built module files for ``kernel``: installed, and in the DKMS tree."""
    installed = sorted((root / "lib/modules" / kernel / "updates/dkms").glob("*.ko*"))
    tree = sorted((root / "var/lib/dkms").glob(f"*/*/{kernel}/*/module/*.ko*"))
    return installed, tree


def _chunks_of(path: Path) -> Iterator[bytes]:
    name = path.name
    if name.endswith(".ko"):
        with path.open("rb") as handle:
            yield from iter(lambda: handle.read(CHUNK), b"")
    elif name.endswith(".ko.gz"):
        with gzip.open(path, "rb") as handle:
            yield from iter(lambda: handle.read(CHUNK), b"")
    elif name.endswith(".ko.xz"):
        with lzma.open(path, "rb") as handle:
            yield from iter(lambda: handle.read(CHUNK), b"")
    elif name.endswith(".ko.zst"):
        with subprocess.Popen(  # nosec B603 B607 (fixed argv, no shell)
            ["zstd", "-dcq", "--", str(path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        ) as proc:
            assert proc.stdout is not None  # nosec B101
            yield from iter(lambda: proc.stdout.read(CHUNK), b"")
            error = proc.stderr.read() if proc.stderr is not None else b""
            if proc.wait() != 0:
                raise Refused(
                    f"zstd -dc failed: {' '.join(error.decode(errors='replace').split())}"
                )
    else:
        raise Refused("not a .ko, .ko.zst, .ko.xz or .ko.gz module")


def signed(path: Path) -> bool:
    """True when the module's decompressed bytes end with the module signature magic."""
    tail = b""
    try:
        for chunk in _chunks_of(path):
            tail = (tail + chunk)[-len(MAGIC) :]
    except (OSError, EOFError, lzma.LZMAError, zlib.error) as exc:
        raise Refused(f"cannot be read or decompressed: {exc}") from exc
    return tail == MAGIC


def check(root: Path, kernel: str) -> str:
    """The summary line of a passing check; raises Refused with every finding otherwise."""
    findings = [
        f"DKMS or shim signing key material exists: {path}"
        for path in key_material(root)
    ]
    installed, tree = modules(root, kernel)
    if not installed:
        findings.append(
            f"no DKMS-built module installed in /lib/modules/{kernel}/updates/dkms"
        )
    if not tree:
        findings.append(
            f"no DKMS-built module for {kernel} in the DKMS tree /var/lib/dkms"
        )
    for path in installed + tree:
        shown = "/" + path.relative_to(root).as_posix()
        if not stat.S_ISREG(os.lstat(path).st_mode):
            findings.append(f"{shown}: not a regular file")
            continue
        try:
            if signed(path):
                findings.append(f"{shown}: carries a module signature")
        except Refused as exc:
            findings.append(f"{shown}: {exc}")
    if findings:
        raise Refused("\n".join(findings))
    return (
        f"OK: {len(installed)} installed and {len(tree)} DKMS-tree module files for {kernel} carry no "
        "module signature; no DKMS or shim signing key material"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--kernel",
        required=True,
        help="the kernel release the DKMS modules were built for",
    )
    parser.add_argument(
        "--root", default="/", help="the root of the tree to check (default /)"
    )
    args = parser.parse_args(argv)
    if not KERNEL_RELEASE.fullmatch(args.kernel):
        parser.error(f"--kernel {args.kernel!r} is not a kernel release")
    root = Path(args.root)
    if not root.is_dir():
        parser.error(f"--root {args.root!r} is not a directory")
    try:
        print(check(root, args.kernel))
    except Refused as exc:
        for line in str(exc).splitlines():
            print(f"ERROR: {line}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
