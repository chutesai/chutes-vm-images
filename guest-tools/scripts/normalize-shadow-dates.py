#!/usr/bin/env python3
"""Normalize the password-change dates of a stopped root's etc/shadow and etc/shadow-.

Field 3 (lastchg) records the day an entry last changed, so it would carry the build day into the
sealed root. Every positive field 3 becomes ``epoch // 86400``; an empty or zero field 3 keeps its
bytes, and no other field is rewritten.

A normalized date must never expire a password or an account, so a non-empty field 5 below 99999 or
a non-empty field 8 other than ``1`` (systemd-sysusers' locked-account marker) is refused before
either file is written. Paths are opened without following links and a hard-linked or non-regular
file is refused, so no build-host file can be written. Password fields are never printed.
"""

from __future__ import annotations

import argparse
import os
import secrets
import stat
import sys
from datetime import datetime, timezone

SECONDS_PER_DAY = 86400
NEVER_EXPIRES_DAYS = 99999
LOCKED_ACCOUNT_EXPIRY = b"1"
FIELDS = 9
FILES = ("shadow", "shadow-")
REQUIRED = "shadow"


class ShadowRefused(ValueError):
    """A shadow file the normalization must not rewrite."""


def _account(fields: list[bytes]) -> str:
    return fields[0].decode("utf-8", "replace")


def normalize_content(content: bytes, day: int, label: str) -> tuple[bytes, int, int]:
    """Return ``(new content, dates set, dates kept)`` for one shadow file, or raise ShadowRefused."""
    if not content:
        raise ShadowRefused(f"{label}: no entries")
    lines = content.split(b"\n")
    trailing_newline = lines[-1] == b""
    if trailing_newline:
        lines.pop()
    target = str(day).encode("ascii")
    out, changed, kept = [], 0, 0
    for number, line in enumerate(lines, start=1):
        fields = line.split(b":")
        if len(fields) != FIELDS:
            raise ShadowRefused(
                f"{label} line {number}: {len(fields)} colon-separated fields, not {FIELDS}"
            )
        account = _account(fields)
        lastchg, maximum, expiry = fields[2], fields[4], fields[7]
        if maximum:
            if not maximum.isdigit():
                raise ShadowRefused(
                    f"{label}: account {account}: field 5 (maximum age) is not a number"
                )
            if int(maximum) < NEVER_EXPIRES_DAYS:
                raise ShadowRefused(
                    f"{label}: account {account}: field 5 (maximum age) {int(maximum)} is below "
                    f"{NEVER_EXPIRES_DAYS}; a normalized change date could expire the password"
                )
        if expiry and expiry != LOCKED_ACCOUNT_EXPIRY:
            raise ShadowRefused(
                f"{label}: account {account}: field 8 (account expiry) "
                f"{expiry.decode('utf-8', 'replace')!r} is neither empty nor 1 (the locked-account marker)"
            )
        # 0, 00, 000, ... all mean "change at next login" to libc: kept as written.
        if lastchg == b"" or (lastchg.isdigit() and int(lastchg) == 0):
            kept += 1
        elif lastchg.isdigit():
            fields[2] = target
            changed += 1
        else:
            raise ShadowRefused(
                f"{label}: account {account}: field 3 (last change) is not a day number"
            )
        out.append(b":".join(fields))
    return b"\n".join(out) + (b"\n" if trailing_newline else b""), changed, kept


def _open_etc(root: str) -> int:
    root_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        return os.open(
            "etc",
            os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
            dir_fd=root_fd,
        )
    except OSError as error:
        raise ShadowRefused(f"etc is not a directory below {root} (or a link): {error}")
    finally:
        os.close(root_fd)


def _read(etc_fd: int, name: str) -> tuple[bytes, os.stat_result, dict] | None:
    """Content, stat and extended attributes of etc/<name>, or None when it is absent."""
    try:
        st = os.stat(name, dir_fd=etc_fd, follow_symlinks=False)
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(st.st_mode):
        raise ShadowRefused(
            f"etc/{name} is not a regular file (a link or another type)"
        )
    if st.st_nlink != 1:
        raise ShadowRefused(
            f"etc/{name} has {st.st_nlink} hard links; replacing it would split them"
        )
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=etc_fd)
    try:
        opened = os.fstat(fd)
        if (opened.st_dev, opened.st_ino) != (st.st_dev, st.st_ino):
            raise ShadowRefused(f"etc/{name} changed while it was opened")
        chunks = []
        while chunk := os.read(fd, 1 << 20):
            chunks.append(chunk)
        return b"".join(chunks), opened, _xattrs(fd)
    finally:
        os.close(fd)


def _xattrs(fd: int) -> dict[str, bytes]:
    return {name: os.getxattr(fd, name) for name in os.listxattr(fd)}


def _replace(
    etc_fd: int,
    name: str,
    content: bytes,
    original: os.stat_result,
    attributes: dict[str, bytes],
) -> None:
    """Write ``content`` to etc/<name> through a temporary file with the original's metadata."""
    temporary = f".{name}.normalize-{secrets.token_hex(8)}"
    fd = os.open(
        temporary,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
        0o600,
        dir_fd=etc_fd,
    )
    try:
        try:
            view = memoryview(content)
            while view:
                view = view[os.write(fd, view) :]
            os.fchown(fd, original.st_uid, original.st_gid)
            for attribute, value in attributes.items():
                os.setxattr(fd, attribute, value)
            os.fchmod(fd, stat.S_IMODE(original.st_mode))
            os.fsync(fd)
            written = os.fstat(fd)
            if (
                written.st_uid,
                written.st_gid,
                stat.S_IMODE(written.st_mode),
            ) != (original.st_uid, original.st_gid, stat.S_IMODE(original.st_mode)):
                raise ShadowRefused(
                    f"etc/{name}: the replacement did not keep owner and mode"
                )
            if _xattrs(fd) != attributes:
                raise ShadowRefused(
                    f"etc/{name}: the replacement did not keep the extended attributes"
                )
        finally:
            os.close(fd)
        os.replace(temporary, name, src_dir_fd=etc_fd, dst_dir_fd=etc_fd)
    except BaseException:
        try:
            os.unlink(temporary, dir_fd=etc_fd)
        except FileNotFoundError:
            pass
        raise
    os.fsync(etc_fd)


def normalize(root: str, epoch: int, log=print) -> None:
    day = epoch // SECONDS_PER_DAY
    if day < 1:
        raise ShadowRefused(
            f"--epoch {epoch} gives day {day}; 0 would force a password change"
        )
    date = datetime.fromtimestamp(day * SECONDS_PER_DAY, timezone.utc).date()
    etc_fd = _open_etc(root)
    try:
        plans = []
        for name in FILES:
            found = _read(etc_fd, name)
            if found is None:
                if name == REQUIRED:
                    raise ShadowRefused(f"etc/{name} is missing below {root}")
                log(f"normalize-shadow-dates: etc/{name}: absent")
                continue
            content, original, attributes = found
            new, changed, kept = normalize_content(content, day, f"etc/{name}")
            plans.append((name, content, new, original, attributes, changed, kept))
        # Every file was checked before either is written.
        for name, content, new, original, attributes, changed, kept in plans:
            entries = changed + kept
            if new == content:
                state = "unchanged"
            else:
                _replace(etc_fd, name, new, original, attributes)
                state = "rewritten"
            log(
                f"normalize-shadow-dates: etc/{name}: {entries} entries, {changed} change "
                f"dates at day {day} ({date}), {kept} empty or 0 kept; {state}"
            )
    finally:
        os.close(etc_fd)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--root", required=True, help="the stopped root tree (holds etc/shadow)"
    )
    parser.add_argument(
        "--epoch",
        required=True,
        type=int,
        help="seconds since 1970-01-01 UTC; field 3 becomes epoch // 86400",
    )
    args = parser.parse_args(argv)
    try:
        normalize(args.root, args.epoch)
    except ShadowRefused as error:
        print(f"normalize-shadow-dates: REFUSED: {error}", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
