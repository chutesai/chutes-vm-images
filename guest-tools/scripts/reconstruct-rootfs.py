#!/usr/bin/env python3
"""Normalize a stopped filesystem tree and reconstruct deterministic ext4/squashfs.

Never modifies the source. Pseudo-filesystem mountpoint contents must be named with
--exclude-contents. Host ctime cannot be set with utime; ext4 inode times are normalized
in the image with debugfs, and squashfs gets fixed timestamps during creation.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import heapq
import json
import math
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

VERSION = "1"
MOUNT_CONTENTS = ("dev", "proc", "sys", "run", "tmp", "mnt", "media")
# Processes, not threads: ~140k mostly small files serialize on the GIL. Only the copy and hash run in
# parallel; every other staging step stays serial and in path order.
STAGE_WORKERS = 8
# Build-guest runtime state the seal scrub (roles/dm-verity) removes; a survivor would not reproduce.
# Directories the packages create: kept, but never with a non-directory entry.
RUNTIME_STATE_DIRECTORIES = (
    "var/lib/chrony",  # chrony's NTS cookie/key dumps and drift file
    "var/cache/fontconfig",  # fc-cache output records the font directories' build mtimes
    "var/log/sysstat",  # sysstat's daily files are named by the build's UTC day
    "var/lib/logrotate",  # logrotate.timer's dated state
    "var/backups",  # dpkg-db-backup.timer's backups
    "var/lib/update-manager",  # meta-release caches fetched from changelogs.ubuntu.com
    "var/lib/ubuntu-release-upgrader",  # the release-upgrade check's result stamp
)
# Trees a daemon or build tool creates at run time: refused at or under the path. A DynamicUser
# service (fwupd-refresh) keeps its cache under var/cache/private; Go keeps dated telemetry under
# root/.config/go when the SEV-SNP class builds the vTPM quoter.
RUNTIME_STATE_TREES = (
    "var/cache/fwupd",
    "var/cache/fwupdmgr",
    "var/cache/private/fwupdmgr",
    "root/.config/go",
    # fwupd's state (LVFS metadata, pending.db, the client key a refresh leaves).
    "var/lib/fwupd",
)
# Single files fetched or derived from live servers, or left by a timer that fired, during
# the build.
RUNTIME_STATE_FILES = frozenset(
    {
        "var/cache/snapd/sections",  # the snap store's sections
        "var/lib/ubuntu-advantage/status.json",  # the contract server's availability
        "var/lib/update-notifier/updates-available",  # counts from the ESM indices
        # motd-news's fetched message.
        "var/cache/motd-news",
        # apt.systemd.daily (the apt-daily and apt-daily-upgrade timers): its lock and the
        # periodic stamps it touches; update-success-stamp is written by every apt update.
        "var/lib/apt/daily_lock",
        "var/lib/apt/periodic/autoclean-stamp",
        "var/lib/apt/periodic/backup-archive-stamp",
        "var/lib/apt/periodic/clean-stamp",
        "var/lib/apt/periodic/download-upgradeable-stamp",
        "var/lib/apt/periodic/update-stamp",
        "var/lib/apt/periodic/upgrade-stamp",
    }
)
# The scrubs and these rules name the state by path, so every directory above a named
# location must be a real directory: a link there would carry the state past both under
# another name.
RUNTIME_STATE_PARENTS = frozenset(
    parent.as_posix()
    for location in (
        *RUNTIME_STATE_DIRECTORIES,
        *RUNTIME_STATE_TREES,
        *RUNTIME_STATE_FILES,
    )
    for parent in PurePosixPath(location).parents
    if parent.as_posix() != "."
)
# Refused only with --refuse-package-archives (the dm-verity seal, whose scrub empties it): any
# non-directory at or under it, or at a directory above it.
PACKAGE_ARCHIVES = "var/cache/apt/archives"
PACKAGE_ARCHIVES_PARENTS = frozenset(
    parent.as_posix()
    for parent in PurePosixPath(PACKAGE_ARCHIVES).parents
    if parent.as_posix() != "."
)
# apt's source package cache carries every configured source's index state; refused by the same switch.
APT_SOURCE_CACHE = "var/cache/apt/srcpkgcache.bin"


def _package_archive(relative: str, info: os.stat_result) -> bool:
    if relative == APT_SOURCE_CACHE:
        return True
    if stat.S_ISDIR(info.st_mode):
        return False
    return (
        relative == PACKAGE_ARCHIVES
        or relative.startswith(PACKAGE_ARCHIVES + "/")
        or relative in PACKAGE_ARCHIVES_PARENTS
    )


def _runtime_state(relative: str, info: os.stat_result) -> bool:
    if relative in RUNTIME_STATE_FILES:
        return True
    if any(
        relative == tree or relative.startswith(tree + "/")
        for tree in RUNTIME_STATE_TREES
    ):
        return True
    if stat.S_ISDIR(info.st_mode):
        return False
    # A non-directory (a link included) at or under a kept directory, or above any named
    # location.
    return relative in RUNTIME_STATE_PARENTS or any(
        relative == directory or relative.startswith(directory + "/")
        for directory in RUNTIME_STATE_DIRECTORIES
    )


# --self-check builds twice and publishes only byte-identical output. --min-pass-separation S starts
# pass 2 at least S s after pass 1 started and requires the ends at least --min-end-gap G apart
# (default S - 5), so a minute-granular clock leak differs between passes. S = 0 checks neither.
SELF_CHECK_DIFFER = "two reconstructions differ; output is unpublishable"
SELF_CHECK_TOO_CLOSE = "self-check passes too close in time"
END_GAP_SLACK_SECONDS = 5
COMPARE_CHUNK_BYTES = 16 * 1024 * 1024
# --pin-lifetime-writes: s_kbytes_written follows e2fsprogs' cache evictions, not the content, so a
# final debugfs session sets it to 1 kB (read back and checked).
LIFETIME_WRITES_PIN = "set_super_value kbytes_written 1"
SUPERBLOCK_OFFSET = 1024
KBYTES_WRITTEN_OFFSET = 0x178  # struct ext2_super_block.s_kbytes_written (__le64)


class NonDeterministicTree(ValueError):
    """A source tree contains state that must not become a release input."""


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def same_bytes(first: Path, second: Path) -> bool:
    """Byte-for-byte equality of two files, read in 16 MiB chunks."""
    if first.stat().st_size != second.stat().st_size:
        return False
    with first.open("rb") as left, second.open("rb") as right:
        while True:
            chunk = left.read(COMPARE_CHUNK_BYTES)
            if chunk != right.read(COMPARE_CHUNK_BYTES):
                return False
            if not chunk:
                return True


def _utc(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%S.%fZ"
    )


def _stderr(line: str) -> None:
    print(line, file=sys.stderr, flush=True)


def end_gap_minimum(min_separation: float, min_end_gap: float | None) -> float:
    """The end-gap minimum in force: ``min_end_gap`` when given, otherwise S - 5.

    Refuses an invalid S, and a ``min_end_gap`` without S > 0 or outside 0 <= G <= S.
    """
    if not math.isfinite(min_separation) or min_separation < 0:
        raise ValueError("--min-pass-separation must be a non-negative number")
    if min_end_gap is None:
        return min_separation - END_GAP_SLACK_SECONDS
    if not min_separation > 0:
        raise ValueError("--min-end-gap requires --min-pass-separation > 0")
    if not math.isfinite(min_end_gap) or not 0 <= min_end_gap <= min_separation:
        raise ValueError(
            "--min-end-gap must be a finite number from 0 to --min-pass-separation"
        )
    return min_end_gap


def self_checked_build(
    build,
    first: Path,
    second: Path,
    *,
    min_separation: float = 0,
    min_end_gap: float | None = None,
    clock=time.time,
    sleep=time.sleep,
    log=_stderr,
) -> None:
    """Build ``first`` and then ``second`` serially and refuse unless they are byte-identical.

    With ``min_separation`` S > 0 the passes are spaced and must end ``end_gap_minimum`` apart;
    their times and gaps are logged.
    """
    minimum = end_gap_minimum(min_separation, min_end_gap)
    first_start = clock()
    build(first)
    first_end = clock()
    if min_separation > 0:
        floor = first_start + min_separation
        now = clock()
        while now < floor:
            sleep(floor - now)
            now = clock()
    second_start = clock()
    build(second)
    second_end = clock()
    if min_separation > 0:
        start_gap = second_start - first_start
        end_gap = second_end - first_end
        for number, start, end in (
            (1, first_start, first_end),
            (2, second_start, second_end),
        ):
            log(
                f"reconstruct-rootfs: self-check pass {number} start {_utc(start)} "
                f"end {_utc(end)} ({end - start:.3f} s)"
            )
        log(
            f"reconstruct-rootfs: self-check floor wait {max(0.0, second_start - first_end):.3f} s; "
            f"start-to-start gap {start_gap:.3f} s (floor {min_separation:g} s); "
            f"end-to-end gap {end_gap:.3f} s (minimum {minimum:g} s)"
        )
        if end_gap < minimum:
            raise ValueError(
                f"{SELF_CHECK_TOO_CLOSE}: the passes ended {end_gap:.3f} s apart, "
                f"below {minimum:g} s; output is unpublishable"
            )
    if not same_bytes(first, second):
        raise ValueError(SELF_CHECK_DIFFER)


def publish(path: Path, data: bytes) -> None:
    """Atomically replace ``path`` with ``data`` through a temporary file in its own directory.

    The temporary file is created like ``Path.write_bytes`` (mode 0666 minus the umask).
    """
    temporary = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
        os.replace(temporary, path)
    except BaseException:
        if os.path.lexists(temporary):
            os.unlink(temporary)
        raise


def canonical(value: dict) -> bytes:
    return (
        json.dumps(
            value,
            ensure_ascii=True,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("ascii")
        + b"\n"
    )


def stable_uuid(namespace: str, purpose: str) -> str:
    return str(
        uuid.uuid5(uuid.NAMESPACE_URL, f"chutes-rootfs-v1:{namespace}:{purpose}")
    )


def _refuse(
    relative: str, info: os.stat_result, *, refuse_package_archives: bool = False
) -> None:
    path = PurePosixPath(relative)
    regular = stat.S_ISREG(info.st_mode)
    nonempty = regular and info.st_size > 0
    if (
        path.suffix in {".pyc", ".pyo"}
        or "__pycache__" in path.parts
        or relative.startswith("root/.cache/")
        or relative == "root/.cache"
        or path.name in {"random-seed", ".random-seed"}
        or relative.startswith(("etc/ssh/ssh_host_", "var/lib/ssh/ssh_host_"))
        or (
            nonempty
            and (
                relative in {"etc/machine-id", "var/lib/dbus/machine-id"}
                or relative.startswith("var/log/")
                or relative.startswith("var/lib/systemd/coredump/")
            )
        )
        or (relative.startswith("var/log/journal/") and not stat.S_ISDIR(info.st_mode))
        or _runtime_state(relative, info)
        or (refuse_package_archives and _package_archive(relative, info))
    ):
        raise NonDeterministicTree(f"non-deterministic release input: /{relative}")


def entries(
    source: Path, excludes: tuple[str, ...], *, refuse_package_archives: bool = False
) -> list[tuple[str, Path, os.stat_result]]:
    source = source.resolve(strict=True)
    result = [(".", source, source.lstat())]
    root_device = source.stat().st_dev
    for directory, dirs, files in os.walk(source, followlinks=False):
        dirs.sort()
        files.sort()
        relative_dir = Path(directory).relative_to(source).as_posix()
        if relative_dir in excludes:
            dirs[:] = []
            continue
        for name in sorted(dirs + files):
            path = Path(directory) / name
            relative = path.relative_to(source).as_posix()
            info = path.lstat()
            # A nested mount is refused unless the caller excludes it.
            if info.st_dev != root_device and relative not in excludes:
                raise NonDeterministicTree(f"unexcluded nested filesystem: /{relative}")
            _refuse(relative, info, refuse_package_archives=refuse_package_archives)
            result.append((relative, path, info))
    return sorted(result, key=lambda entry: entry[0])


def _copy_regular(
    path: Path, destination: Path, info: os.stat_result, relative: str
) -> str:
    """Hash a regular source file, copy its bytes into ``destination`` and refuse unless the source is
    unchanged since the walk (inode, size, mtime, ctime) and the copy holds the hashed bytes; return
    the source's sha256."""
    digest = sha256(path)
    shutil.copyfile(path, destination)
    after = path.stat(follow_symlinks=False)
    if (after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns) != (
        info.st_ino,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
    ) or sha256(destination) != digest:
        raise NonDeterministicTree(f"source changed during staging: /{relative}")
    return digest


def _set_attributes(
    path: Path, destination: Path, info: os.stat_result, item: dict
) -> None:
    """Owner, then mode (not on a symlink), then the source's xattrs, in that order: a chown clears a
    file's capability xattr and its set-id bits, so it comes first."""
    os.chown(destination, info.st_uid, info.st_gid, follow_symlinks=False)
    if not stat.S_ISLNK(info.st_mode):
        os.chmod(destination, item["mode"])
    for key in sorted(os.listxattr(path, follow_symlinks=False)):
        value = os.getxattr(path, key, follow_symlinks=False)
        item["xattrs"][key] = base64.b64encode(value).decode("ascii")
        os.setxattr(destination, key, value, follow_symlinks=False)


def _in_order(function, items: list, workers: int, sizes: list[int]) -> list[str]:
    """``function`` (returning a str) over ``items`` in up to ``workers`` forked processes; the results in
    the items' order.

    Results cross a pipe as JSON (no pickled code), so this works when run as a script and when
    imported. The failure with the lowest item index is raised, the one a serial run would raise first.
    """
    if workers <= 1 or len(items) <= 1:
        return [function(item) for item in items]
    workers = min(workers, len(items))
    heap = [(0, worker) for worker in range(workers)]
    shares: list[list[int]] = [[] for _ in range(workers)]
    for index in sorted(range(len(items)), key=lambda i: (-sizes[i], i)):
        load, worker = heapq.heappop(heap)
        shares[worker].append(index)
        heapq.heappush(heap, (load + sizes[index] + 65536, worker))
    children = []
    for share in shares:
        share.sort()
        read_end, write_end = os.pipe()
        pid = os.fork()
        # The child leaves by os._exit, so its coverage is not collected.
        if pid == 0:  # pragma: no cover
            status = 1
            try:
                os.close(read_end)
                out: list = []
                for index in share:
                    try:
                        out.append([index, function(items[index]), None])
                    except NonDeterministicTree as error:
                        out.append([index, None, ["tree", str(error)]])
                        break
                    except OSError as error:
                        name = error.filename
                        name = None if name is None else os.fsdecode(name)
                        failure = ["os", error.errno, error.strerror, name]
                        out.append([index, None, failure])
                        break
                    # Reported to the parent, which raises it: never swallowed.
                    except BaseException as error:  # noqa: B036
                        out.append([index, None, ["other", repr(error)]])
                        break
                with os.fdopen(write_end, "wb") as handle:
                    handle.write(json.dumps(out).encode("ascii"))
                status = 0
            finally:
                os._exit(status)
        os.close(write_end)
        children.append((pid, read_end))
    results: list = [None] * len(items)
    failures = []
    lost = 0
    for pid, read_end in children:
        with os.fdopen(read_end, "rb") as handle:
            data = handle.read()
        _, status = os.waitpid(pid, 0)
        if status != 0 or not data:
            lost += 1
            continue
        for index, value, failure in json.loads(data):
            if failure is None:
                results[index] = value
            else:
                failures.append((index, failure))
    if failures:
        _index, failure = min(failures, key=lambda pair: pair[0])
        if failure[0] == "tree":
            raise NonDeterministicTree(failure[1])
        if failure[0] == "os":
            raise OSError(failure[1], failure[2], failure[3])
        raise RuntimeError(f"a staging worker failed: {failure[1]}")
    if lost or any(value is None for value in results):
        raise RuntimeError("a staging worker exited without all of its results")
    return results


def stage_tree(
    source: Path,
    stage: Path,
    epoch: int,
    excludes: tuple[str, ...] = (),
    *,
    refuse_package_archives: bool = False,
    workers: int = STAGE_WORKERS,
) -> dict:
    """Stage ``source`` into ``stage`` and return its manifest (entries in path order).

    Every entry is created serially in path order, because a tmpfs lists a directory in creation order
    and the image is built from these directories; only the regular files' bytes are copied in parallel.
    """
    if workers < 1:
        raise ValueError("workers must be at least 1")
    source = source.resolve(strict=True)
    stage = stage.resolve()
    inside_excluded = source in stage.parents and any(
        stage == source / name or source / name in stage.parents for name in excludes
    )
    if (
        stage == source
        or (source in stage.parents and not inside_excluded)
        or stage in source.parents
    ):
        raise ValueError(
            "staging tree must be outside the source or inside an excluded directory"
        )
    if stage.exists():
        raise ValueError("staging destination must not already exist")
    if epoch < 0:
        raise ValueError("epoch must be non-negative")
    rows = entries(source, excludes, refuse_package_archives=refuse_package_archives)
    stage.mkdir(mode=0o700)
    manifest = []
    hardlinks = {}
    # (manifest item, source, destination, lstat, relative path, a later link of a staged file)
    regular = []
    for relative, path, info in rows:
        destination = stage if relative == "." else stage / relative
        mode = stat.S_IMODE(info.st_mode)
        item = {
            "path": relative,
            "mode": mode,
            "uid": info.st_uid,
            "gid": info.st_gid,
            "mtime": epoch,
            "atime": epoch,
            "ctime": epoch,
            "xattrs": {},
        }
        if stat.S_ISDIR(info.st_mode):
            if relative != ".":
                destination.mkdir(mode=0o700)
            item["type"] = "directory"
        elif stat.S_ISLNK(info.st_mode):
            item.update(type="symlink", target=os.readlink(path))
            destination.symlink_to(item["target"])
        elif stat.S_ISREG(info.st_mode):
            item.update(type="file", sha256="", size=info.st_size)
            identity = (info.st_dev, info.st_ino)
            if info.st_nlink > 1 and identity in hardlinks:
                first = hardlinks[identity]
                os.link(stage / first, destination)
                item["hardlink"] = first
            else:
                # Created empty in path order, as shutil.copyfile would; the copy fills this inode.
                os.close(
                    os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
                )
                hardlinks[identity] = relative
            regular.append(
                (item, path, destination, info, relative, "hardlink" in item)
            )
            manifest.append(item)
            continue
        elif stat.S_ISCHR(info.st_mode) or stat.S_ISBLK(info.st_mode):
            item.update(
                type="char" if stat.S_ISCHR(info.st_mode) else "block",
                major=os.major(info.st_rdev),
                minor=os.minor(info.st_rdev),
            )
            os.mknod(destination, info.st_mode, info.st_rdev)
        elif stat.S_ISFIFO(info.st_mode):
            item["type"] = "fifo"
            os.mkfifo(destination, mode)
        else:
            raise NonDeterministicTree(f"live socket or unsupported inode: /{relative}")
        _set_attributes(path, destination, info, item)
        manifest.append(item)

    def copy(entry) -> str:
        _item, path, destination, info, relative, linked = entry
        # A later link of a staged file shares that file's inode: only its source is hashed.
        return (
            sha256(path) if linked else _copy_regular(path, destination, info, relative)
        )

    sizes = [entry[3].st_size for entry in regular]
    for entry, digest in zip(regular, _in_order(copy, regular, workers, sizes)):
        item, path, destination, info, _relative, _linked = entry
        item["sha256"] = digest
        _set_attributes(path, destination, info, item)
    # Children change directory mtimes; timestamps are set only after copying.
    for item in reversed(manifest):
        destination = stage if item["path"] == "." else stage / item["path"]
        os.utime(destination, (epoch, epoch), follow_symlinks=False)
    return {
        "schema": "chutes.rootfs-manifest.v1",
        "version": 1,
        "reconstructor_version": VERSION,
        "epoch": epoch,
        "excluded_contents": sorted(excludes),
        "entries": manifest,
    }


def ext4_command(
    stage: Path,
    output: Path,
    *,
    epoch: int,
    namespace: str,
    size_bytes: int,
    label: str,
    fs_uuid: str | None = None,
) -> list[str]:
    if size_bytes < 16 * 1024 * 1024 or size_bytes % 512:
        raise ValueError("ext4 partition size must be >=16 MiB and divisible by 512")
    return [
        "mke2fs",
        "-q",
        "-t",
        "ext4",
        "-b",
        "4096",
        "-I",
        "256",
        "-i",
        "16384",
        "-m",
        "0",
        "-U",
        fs_uuid or stable_uuid(namespace, "filesystem"),
        "-L",
        label,
        "-O",
        "extent,64bit,metadata_csum,dir_index,^orphan_file",
        "-E",
        f"hash_seed={stable_uuid(namespace, 'hash-seed')},"
        "lazy_itable_init=0,lazy_journal_init=0,"
        f"root_owner={stage.stat().st_uid}:{stage.stat().st_gid}",
        "-d",
        str(stage),
        str(output),
        str(size_bytes // 4096),
    ]


def ext4_environment(epoch: int) -> dict:
    """The environment of every e2fsprogs command of an ext4 reconstruction."""
    return dict(
        os.environ,
        SOURCE_DATE_EPOCH=str(epoch),
        E2FSPROGS_FAKE_TIME=str(epoch),
        TZ="UTC",
        LC_ALL="C",
    )


def lifetime_writes_kib(image: Path) -> int:
    """The primary superblock's s_kbytes_written of an ext4 image."""
    with image.open("rb") as handle:
        handle.seek(SUPERBLOCK_OFFSET + KBYTES_WRITTEN_OFFSET)
        return int.from_bytes(handle.read(8), "little")


def pin_lifetime_writes(image: Path, environment: dict) -> None:
    """Set the lifetime-writes counter to 1 kB in one final debugfs session; refuse otherwise."""
    result = subprocess.run(
        ["debugfs", "-w", "-R", LIFETIME_WRITES_PIN, str(image)],
        check=True,
        env=environment,
        capture_output=True,
        text=True,
    )
    if any(
        word in result.stderr.lower()
        for word in ("not found", "invalid", "error", "usage:")
    ):
        raise ValueError(f"ext4 lifetime-writes pin failed: {result.stderr.strip()}")
    if lifetime_writes_kib(image) != 1:
        raise ValueError("ext4 lifetime-writes pin failed: the counter is not 1 kB")


def build_ext4(
    stage: Path,
    output: Path,
    manifest: dict,
    *,
    namespace: str,
    size_bytes: int,
    label: str,
    fs_uuid: str | None = None,
    pin_writes: bool = False,
) -> None:
    epoch = manifest["epoch"]
    environment = ext4_environment(epoch)
    # Avoid host mke2fs.conf defaults, lazy initialization and journal entropy.
    with tempfile.TemporaryDirectory(
        prefix="rootfs-mkfs-", dir=output.parent
    ) as scratch:
        config = Path(scratch) / "mke2fs.conf"
        config.write_text(
            "[defaults]\nbase_features = sparse_super,large_file,filetype,resize_inode,dir_index,ext_attr\n"
            "default_mntopts = acl,user_xattr\nenable_periodic_fsck = 0\n[fs_types]\next4 = {\n"
            " features = has_journal,extent,huge_file,flex_bg,metadata_csum,64bit,dir_nlink,extra_isize\n}\n",
            encoding="ascii",
        )
        environment["MKE2FS_CONFIG"] = str(config)
        subprocess.run(
            ext4_command(
                stage,
                output,
                epoch=epoch,
                namespace=namespace,
                size_bytes=size_bytes,
                label=label,
                fs_uuid=fs_uuid,
            ),
            check=True,
            env=environment,
        )
        commands = [
            f"set_super_value mkfs_time {epoch}",
            f"set_super_value wtime {epoch}",
            f"set_super_value lastcheck {epoch}",
        ]
        # libss/debugfs keeps backslashes literal inside double quotes, including
        # systemd's on-disk \x2d names. Quotes and controls remain rejected so a
        # pathname cannot change the batch command's argument/line boundaries.
        for item in manifest["entries"]:
            relative = item["path"]
            if any(ord(c) < 32 for c in relative) or '"' in relative:
                raise ValueError("ext4 normalization refuses control/quote paths")
            name = "/" if relative == "." else "/" + relative
            for field in ("atime", "ctime", "mtime", "crtime"):
                commands.append(f'set_inode_field "{name}" {field} {epoch}')
        # lost+found and the root inode are generated by mke2fs itself.
        for field in ("atime", "ctime", "mtime", "crtime"):
            commands.append(f"set_inode_field /lost+found {field} {epoch}")
        batch = Path(scratch) / "timestamps.debugfs"
        batch.write_text("\n".join(commands) + "\n", encoding="utf-8")
        result = subprocess.run(
            ["debugfs", "-w", "-f", str(batch), str(output)],
            check=True,
            env=environment,
            capture_output=True,
            text=True,
        )
        if any(
            word in result.stderr.lower()
            for word in ("not found", "invalid", "error", "usage:")
        ):
            raise ValueError(
                f"ext4 timestamp normalization failed: {result.stderr.strip()}"
            )
        if pin_writes:
            pin_lifetime_writes(output, environment)
        # A GPT partition can end mid ext4 block; zero-fill the whole partition so no old trailing
        # bytes survive.
        filesystem_size = size_bytes // 4096 * 4096
        if output.stat().st_size != filesystem_size:
            raise ValueError("reconstructed ext4 has an unexpected size")
        with output.open("r+b") as image:
            image.truncate(size_bytes)


def squashfs_processors() -> int:
    """The mksquashfs thread count: every processor of the host.

    squashfs-tools >= 4.4 writes the same image whatever the thread count (its reproducible default),
    and each image is still built twice and compared (--self-check)."""
    return os.cpu_count() or 1


def build_squashfs(
    stage: Path, output: Path, manifest: dict, *, processors: int | None = None
) -> None:
    epoch = str(manifest["epoch"])
    threads = squashfs_processors() if processors is None else processors
    if threads < 1:
        raise ValueError("mksquashfs needs at least one processor")
    environment = dict(os.environ, LC_ALL="C", TZ="UTC")
    # mksquashfs rejects SOURCE_DATE_EPOCH together with explicit time flags; drop it for this child only.
    environment.pop("SOURCE_DATE_EPOCH", None)
    # Preserve ACLs and capabilities; ordering is independent of source inode order.
    subprocess.run(
        [
            "mksquashfs",
            str(stage),
            str(output),
            "-noappend",
            "-comp",
            "zstd",
            "-processors",
            str(threads),
            "-mkfs-time",
            epoch,
            "-all-time",
            epoch,
            "-root-time",
            epoch,
            "-no-recovery",
            "-no-progress",
            "-xattrs",
        ],
        check=True,
        env=environment,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--stage", type=Path)
    parser.add_argument("--epoch", type=int, required=True)
    parser.add_argument("--uuid-namespace", default="")
    parser.add_argument("--filesystem-uuid")
    parser.add_argument("--size-bytes", type=int)
    parser.add_argument("--label", default="chutes-root")
    parser.add_argument("--format", choices=("ext4", "squashfs"), default="ext4")
    parser.add_argument("--exclude-contents", action="append", default=[])
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument(
        "--refuse-package-archives",
        action="store_true",
        help="Refuse any non-directory at or under var/cache/apt/archives, and "
        "var/cache/apt/srcpkgcache.bin (the dm-verity seal). Not recorded in the manifest.",
    )
    parser.add_argument(
        "--min-pass-separation",
        type=float,
        default=0,
        help="The self-check's start-to-start floor in seconds (default 0).",
    )
    parser.add_argument(
        "--min-end-gap",
        type=float,
        help="The self-check's end-gap minimum in seconds (0 <= G <= the floor, which must be > 0; "
        "default: the floor - 5).",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        help="Scratch directory for the stage and both passes (default: the manifest's directory); "
        "it must be on the output's filesystem.",
    )
    parser.add_argument(
        "--pin-lifetime-writes",
        action="store_true",
        help="Pin the ext4 lifetime-writes counter (s_kbytes_written) to 1 kB.",
    )
    args = parser.parse_args()
    for relative in args.exclude_contents:
        if relative.startswith("/") or ".." in PurePosixPath(relative).parts:
            raise ValueError("exclusions must be normalized relative directories")
    if not math.isfinite(args.min_pass_separation) or args.min_pass_separation < 0:
        raise ValueError("--min-pass-separation must be a non-negative number")
    if args.min_pass_separation > 0 and not args.self_check:
        raise ValueError("--min-pass-separation requires --self-check")
    end_gap_minimum(args.min_pass_separation, args.min_end_gap)
    if args.pin_lifetime_writes and (args.format != "ext4" or not args.output):
        raise ValueError("--pin-lifetime-writes requires an ext4 --output")
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.work_dir is not None:
        if args.work_dir.is_symlink() or not args.work_dir.is_dir():
            raise ValueError("--work-dir must be an existing directory")
        if (
            args.output
            and args.output.parent.stat().st_dev != args.work_dir.stat().st_dev
        ):
            raise ValueError(
                "--output must be on the --work-dir filesystem (it is renamed out of the scratch)"
            )
    with tempfile.TemporaryDirectory(
        prefix="rootfs-reconstruct-",
        dir=args.manifest.parent if args.work_dir is None else args.work_dir,
    ) as scratch:
        stage = args.stage or Path(scratch) / "tree"
        manifest = stage_tree(
            args.source,
            stage,
            args.epoch,
            tuple(args.exclude_contents),
            refuse_package_archives=args.refuse_package_archives,
        )
        if args.output:
            if args.output.exists():
                raise ValueError("output already exists; refusing to replace artifact")
            if args.format == "ext4" and (
                not args.uuid_namespace or not args.size_bytes
            ):
                raise ValueError("ext4 requires --uuid-namespace and --size-bytes")
            first = Path(scratch) / "first.image"

            def build(path):
                if args.format == "ext4":
                    build_ext4(
                        stage,
                        path,
                        manifest,
                        namespace=args.uuid_namespace,
                        size_bytes=args.size_bytes,
                        label=args.label,
                        fs_uuid=args.filesystem_uuid,
                        pin_writes=args.pin_lifetime_writes,
                    )
                else:
                    build_squashfs(stage, path, manifest)

            if args.self_check:
                self_checked_build(
                    build,
                    first,
                    Path(scratch) / "second.image",
                    min_separation=args.min_pass_separation,
                    min_end_gap=args.min_end_gap,
                )
            else:
                build(first)
            os.replace(first, args.output)
        publish(args.manifest, canonical(manifest))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except NonDeterministicTree as error:
        print(str(error), file=__import__("sys").stderr)
        raise SystemExit(3)
