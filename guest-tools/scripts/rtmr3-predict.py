#!/usr/bin/env python3
"""rtmr3-predict.py - Predict RTMR3 for a dm-verity image offline (no boot, no libguestfs).

Replays the boot-time extend chain of ansible/guest/roles/rtmr3-measure/files/rtmr3-extend-runtime
over a mounted root filesystem directory (the dm-verity role mounts the data partition read-only)
and the image's verity root hash (exactly one 64-hex SHA-256 value).

Usage:
    rtmr3-predict.py <rootfs-dir> <verity-root-hash-hex> [--management-mode platform|miner]

Output: RTMR3 (uppercase hex) on stdout; per-file detail and a summary on stderr.
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

_CONF_RELATIVE = "etc/tdx-measure.conf"
_VERITY_ROOT_HASH = re.compile(r"[0-9a-fA-F]{64}")
_GPU_MANIFEST_RELATIVE = "etc/chutes-gpu/rtmr3-paths.json"


def _collect_entries(
    rootfs: Path,
    cfg_paths: list[str],
    *,
    strict: bool = False,
) -> list[tuple[str, Path]]:
    """Return (root_relative_path, real_path) for every regular file to measure, as the boot script
    selects them: directories expanded to their regular files, symlinks skipped, sorted by
    root-relative path so the extend order matches the live system.
    """
    entries: list[tuple[str, Path]] = []
    for cfg_path in cfg_paths:
        target = rootfs / cfg_path.lstrip("/")
        if target.is_symlink():
            if strict:
                raise ValueError(f"GPU measured path is a symlink: {cfg_path}")
            continue
        if target.is_dir():
            before = len(entries)
            for found in target.rglob("*"):
                if found.is_file() and not found.is_symlink():
                    rel = "/" + str(found.relative_to(rootfs))
                    entries.append((rel, found))
            if strict and len(entries) == before:
                raise ValueError(
                    f"GPU measured directory has no regular files: {cfg_path}"
                )
        elif target.is_file():
            entries.append((cfg_path, target))
        elif strict:
            raise ValueError(f"required GPU measured path is missing: {cfg_path}")
    return sorted(dict(entries).items(), key=lambda item: item[0])


def _configured_paths(
    rootfs: Path, management_mode: str | None
) -> tuple[list[str], bool]:
    gpu_manifest = rootfs / _GPU_MANIFEST_RELATIVE
    if gpu_manifest.is_file():
        try:
            document = json.loads(gpu_manifest.read_text(encoding="ascii"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("GPU RTMR3 path manifest is invalid") from exc
        if (
            not isinstance(document, dict)
            or document.get("schema") != "chutes.gpu-rtmr3-path-manifest"
        ):
            raise ValueError("GPU RTMR3 path manifest fields are not canonical")
        if document.get("version") == 1:
            if set(document) != {"schema", "version", "shared", "platform", "miner"}:
                raise ValueError("GPU RTMR3 path manifest fields are not canonical")
            if management_mode not in {"platform", "miner"}:
                raise ValueError(
                    "GPU RTMR3 prediction requires --management-mode=platform|miner"
                )
        elif document.get("version") == 2:
            # No miner list: a miner prediction is refused rather than silently empty.
            if set(document) != {"schema", "version", "shared", "platform"}:
                raise ValueError("GPU RTMR3 path manifest fields are not canonical")
            if management_mode != "platform":
                raise ValueError(
                    "platform-only GPU RTMR3 path manifest admits only "
                    "--management-mode=platform"
                )
        else:
            raise ValueError("GPU RTMR3 path manifest fields are not canonical")
        paths = [*document["shared"], *document[management_mode]]
        if not all(
            isinstance(item, str) and item.startswith("/") for item in paths
        ) or len(paths) != len(set(paths)):
            raise ValueError("GPU RTMR3 path manifest has invalid or duplicate paths")
        return paths, True

    conf = rootfs / _CONF_RELATIVE
    if not conf.is_file():
        raise FileNotFoundError(
            f"{conf} not found: the rootfs was not built with the rtmr3-measure role, which "
            "writes it"
        )

    cfg_paths: list[str] = []
    for line in conf.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            cfg_paths.append(line)
    if not cfg_paths:
        raise ValueError(f"no measured paths configured in {conf}")
    return cfg_paths, False


def _verity_root_hash(value: str) -> str:
    """The runtime extender's grammar (``rtmr3-extend-runtime`` ``verity_roothash``): exactly one
    SHA-256 root hash of 64 hex digits, bound in lower case."""
    if not isinstance(value, str) or not _VERITY_ROOT_HASH.fullmatch(value):
        raise ValueError(
            "a dm-verity root hash of exactly 64 hex digits is required "
            "(the runtime extender binds exactly one verity.roothash)"
        )
    return value.lower()


def predict_rtmr3(
    rootfs: Path,
    root_hash: str,
    management_mode: str | None = None,
) -> str:
    """RTMR3 as the runtime extender computes it at boot:

        rtmr3 = 0x00 * 48
        for each measured regular file F, in root-relative path order:
            rtmr3 = SHA384(rtmr3 || SHA384(F.contents))
        rtmr3 = SHA384(rtmr3 || SHA384(ascii(lower(verity_root_hash))))

    Each file digest is extended as its 48 raw bytes, as `tdx-rtmr-extend --data <hex>` does.
    """
    root_hash = _verity_root_hash(root_hash)
    cfg_paths, strict = _configured_paths(rootfs, management_mode)

    entries = _collect_entries(rootfs, cfg_paths, strict=strict)
    if not entries:
        raise ValueError("no files found to measure -- check tdx-measure.conf paths")

    print(f"  measuring {len(entries)} files:", file=sys.stderr)
    rtmr3 = bytes(48)
    for rel, real in entries:
        file_hash = hashlib.sha384(real.read_bytes()).digest()
        rtmr3 = hashlib.sha384(rtmr3 + file_hash).digest()
        print(f"  {file_hash.hex()}  {rel}", file=sys.stderr)

    binding = hashlib.sha384(root_hash.encode("ascii")).digest()
    rtmr3 = hashlib.sha384(rtmr3 + binding).digest()
    print(f"  (verity root-hash binding) {root_hash}", file=sys.stderr)

    value = rtmr3.hex().upper()
    print(f"\nRTMR3: {value}", file=sys.stderr)
    return value


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rootfs", type=Path)
    parser.add_argument("verity_root_hash")
    parser.add_argument("--management-mode", choices=["platform", "miner"])
    args = parser.parse_args(argv[1:])
    rootfs = args.rootfs.resolve()
    if not rootfs.is_dir():
        print(f"ERROR: rootfs directory not found: {rootfs}", file=sys.stderr)
        return 1
    try:
        print(
            predict_rtmr3(
                rootfs,
                args.verity_root_hash,
                management_mode=args.management_mode,
            )
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
