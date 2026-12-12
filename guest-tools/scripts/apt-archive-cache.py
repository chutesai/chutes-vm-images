#!/usr/bin/env python3
"""The optional build-host package cache of the guest image builds.

apt installs a same-size ``.deb`` already in its archive directory without checking its hash
(apt 3.2.0), so a cached file reaches apt only when its SHA256 is the one the target's signed index
lists for the Package, Version and Architecture its own control data names. ``dpkg-deb`` runs only on
a file whose SHA256 the index lists, and a file's name is never trusted.

Subcommands: ``pack`` (build host: the cache as one tar), ``seed`` (target, before the first install),
``check`` (target, after the last install: a JSON manifest of the files that pass), ``store`` (build
host: copy those files into the cache). The cache is not a recorded build input: the seal empties
``var/cache/apt/archives`` and refuses anything left under it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import subprocess
import sys
import tarfile
import tempfile
from collections import Counter
from pathlib import Path
from typing import NamedTuple

ARCHIVES = Path("/var/cache/apt/archives")
APT_GET = (
    "apt-get",
    # No on-disk package cache, so a check writes nothing into the root it reads.
    "-o",
    "Dir::Cache::pkgcache=",
    "-o",
    "Dir::Cache::srcpkgcache=",
)
APT_HELPER = "/usr/lib/apt/apt-helper"
CHUNK = 1024 * 1024
SHA256_HEX = re.compile(r"\A[0-9a-f]{64}\Z")
MANIFEST_SCHEMA = "chutes.apt-archive-check"
INDEX_FIELDS = ("package", "version", "architecture", "size", "sha256", "filename")


class Candidate(NamedTuple):
    path: Path
    sha256: str
    size: int


class IndexEntry(NamedTuple):
    package: str
    version: str
    architecture: str
    size: int
    filename: str


def plain_deb_name(name: str) -> bool:
    """A top-level archive name: no directory part, not hidden, ending in .deb."""
    return (
        bool(name)
        and name.endswith(".deb")
        and not name.startswith(".")
        and "/" not in name
        and "\0" not in name
        and all(32 < ord(character) < 127 for character in name)
    )


def _quote(value: str, bad: str) -> str:
    # apt's QuoteString (apt-pkg/contrib/strutl.cc): the listed characters, '%', controls,
    # the space and every non-ASCII byte become %xx (lower-case hex).
    quoted = []
    for byte in value.encode("utf-8"):
        character = chr(byte)
        if character in bad or byte == 0x25 or byte <= 0x20 or byte >= 0x7F:
            quoted.append(f"%{byte:02x}")
        else:
            quoted.append(character)
    return "".join(quoted)


def archive_name(package: str, version: str, architecture: str, extension: str) -> str:
    """The name apt stores (and looks up) a downloaded archive under (pkgAcqArchive, apt 3.2.0), for
    example vim-tiny_2%3a9.1.2141-1ubuntu4.9_amd64.deb."""
    return (
        f"{_quote(package, '_:')}_{_quote(version, '_:')}"
        f"_{_quote(architecture, '_:.')}.{extension}"
    )


def _hash_copy(source, destination=None) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    while True:
        chunk = source.read(CHUNK)
        if not chunk:
            return digest.hexdigest(), size
        digest.update(chunk)
        size += len(chunk)
        if destination is not None:
            destination.write(chunk)


def _hash_file(path: Path) -> tuple[str, int]:
    with path.open("rb") as handle:
        return _hash_copy(handle)


def index_files() -> list[str]:
    """The Packages files of every trusted source (``apt-get indextargets``), as apt stores them; apt
    wrote them only after checking them against the signed InRelease."""
    result = subprocess.run(
        [
            *APT_GET,
            "indextargets",
            "--format",
            "$(FILENAME)",
            "Created-By: Packages",
            "Trusted: yes",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return [line for line in result.stdout.splitlines() if line.strip()]


def _paragraphs(stream):
    fields: dict[str, str] = {}
    for raw in stream:
        line = raw.decode("utf-8", "surrogateescape").rstrip("\r\n")
        if not line.strip():
            if fields:
                yield fields
            fields = {}
            continue
        if line[0] in " \t":
            continue  # a continuation line; no field read here spans lines
        key, separator, value = line.partition(":")
        if separator and key.lower() in INDEX_FIELDS:
            fields[key.lower()] = value.strip()
    if fields:
        yield fields


def index_entries(wanted: set[str]) -> dict[str, list[IndexEntry]]:
    """Index entries by SHA256, for the given SHA256 values only."""
    entries: dict[str, list[IndexEntry]] = {}
    if not wanted:
        return entries
    for path in index_files():
        process = subprocess.Popen(
            [APT_HELPER, "cat-file", path], stdout=subprocess.PIPE
        )
        try:
            for fields in _paragraphs(process.stdout):
                digest = fields.get("sha256", "").lower()
                if digest not in wanted or not set(INDEX_FIELDS) <= set(fields):
                    continue
                if not fields["size"].isdigit():
                    continue
                entries.setdefault(digest, []).append(
                    IndexEntry(
                        fields["package"],
                        fields["version"],
                        fields["architecture"],
                        int(fields["size"]),
                        fields["filename"],
                    )
                )
        finally:
            process.stdout.close()
            status = process.wait()
        if status != 0:
            raise RuntimeError(f"apt-helper cat-file {path} exited {status}")
    return entries


def control_fields(path: Path) -> tuple[str, str, str] | None:
    """Package, Version and Architecture from the archive's own control data."""
    result = subprocess.run(
        ["dpkg-deb", "--field", str(path), "Package", "Version", "Architecture"],
        capture_output=True,
        text=True,
        errors="surrogateescape",
        check=False,
    )
    if result.returncode != 0:
        return None
    fields: dict[str, str] = {}
    for line in result.stdout.splitlines():
        key, separator, value = line.partition(":")
        if not separator or key in fields:
            return None
        fields[key] = value.strip()
    if set(fields) != {"Package", "Version", "Architecture"}:
        return None
    return fields["Package"], fields["Version"], fields["Architecture"]


def verify(candidates: list[Candidate]) -> list[tuple[Candidate, str | None, str]]:
    """Each candidate with the archive name it may be kept under (None: delete it)."""
    entries = index_entries({candidate.sha256 for candidate in candidates})
    decisions = []
    for candidate in candidates:
        listed = entries.get(candidate.sha256, [])
        if not listed:
            decisions.append((candidate, None, "sha256 not in the signed index"))
            continue
        fields = control_fields(candidate.path)
        matches = [
            entry
            for entry in listed
            if (entry.package, entry.version, entry.architecture) == fields
            and entry.size == candidate.size
        ]
        extensions = {entry.filename.rpartition(".")[2] for entry in matches}
        if fields is None or not matches or extensions != {"deb"}:
            decisions.append(
                (candidate, None, "not the index entry of its package and version")
            )
            continue
        name = archive_name(*fields, "deb")
        if not plain_deb_name(name):
            decisions.append((candidate, None, "no plain archive name"))
            continue
        decisions.append((candidate, name, "kept"))
    return decisions


def _require_directory(path: Path, what: str) -> None:
    try:
        info = path.lstat()
    except FileNotFoundError:
        info = None
    if info is None or not stat.S_ISDIR(info.st_mode):
        raise SystemExit(f"{what} is not a directory: {path}")


def cmd_pack(cache: Path, output: Path) -> int:
    """The cache's top-level regular *.deb files (never a link) as one tar."""
    if not cache.is_absolute():
        raise SystemExit(f"the package cache must be an absolute path: {cache}")
    _require_directory(cache, "the package cache")
    names = sorted(
        entry.name
        for entry in os.scandir(cache)
        if plain_deb_name(entry.name) and entry.is_file(follow_symlinks=False)
    )
    packed = total = 0
    with tarfile.open(output, "w", format=tarfile.PAX_FORMAT) as tar:
        for name in names:
            try:
                descriptor = os.open(
                    cache / name, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC
                )
            except (FileNotFoundError, OSError):
                continue  # replaced or removed since the listing
            with os.fdopen(descriptor, "rb") as handle:
                info = os.fstat(handle.fileno())
                if not stat.S_ISREG(info.st_mode):
                    continue
                member = tarfile.TarInfo(name)
                member.size = info.st_size
                member.mode = 0o644
                member.mtime = 0
                tar.addfile(member, handle)
            packed += 1
            total += info.st_size
    print(f"apt-archive-cache pack: {packed} cached archives, {total} bytes")
    return 0


def cmd_seed(tar_path: Path, archives: Path) -> int:
    """Seed the archive directory with the verified members of a packed cache, under apt's archive
    names; every other member is deleted."""
    _require_directory(archives, "the apt archive directory")
    temporaries: list[Path] = []
    rejected = Counter()
    kept: set[str] = set()
    members = 0
    try:
        candidates = []
        with tarfile.open(tar_path, "r:") as tar:
            for member in tar:
                members += 1
                if not member.isreg() or not plain_deb_name(member.name):
                    rejected["not a regular .deb member"] += 1
                    continue
                descriptor, temporary = tempfile.mkstemp(
                    dir=archives, prefix=".chutes-seed-"
                )
                temporaries.append(Path(temporary))
                source = tar.extractfile(member)
                with os.fdopen(descriptor, "wb") as destination, source:
                    digest, size = _hash_copy(source, destination)
                candidates.append(Candidate(Path(temporary), digest, size))
        for candidate, name, reason in verify(candidates):
            if name is None:
                candidate.path.unlink()
                rejected[reason] += 1
            else:
                candidate.path.chmod(0o644)
                os.replace(candidate.path, archives / name)
                kept.add(name)
    finally:
        for temporary in temporaries:
            temporary.unlink(missing_ok=True)
        tar_path.unlink(missing_ok=True)
    deleted = sum(rejected.values())
    detail = "; ".join(
        f"{reason}: {count}" for reason, count in sorted(rejected.items())
    )
    print(
        f"apt-archive-cache seed: {members} cached archives, kept {len(kept)}, "
        f"deleted {deleted}" + (f" ({detail})" if detail else "")
    )
    return 0


def cmd_check(archives: Path, output: str) -> int:
    """The archive files that pass the check, as a JSON manifest (reads only)."""
    _require_directory(archives, "the apt archive directory")
    candidates = []
    for entry in sorted(os.scandir(archives), key=lambda item: item.name):
        if plain_deb_name(entry.name) and entry.is_file(follow_symlinks=False):
            digest, size = _hash_file(Path(entry.path))
            candidates.append(Candidate(Path(entry.path), digest, size))
    files = []
    skipped = Counter()
    for candidate, name, reason in verify(candidates):
        if name is None:
            skipped[reason] += 1
        else:
            files.append(
                {
                    "source": candidate.path.name,
                    "name": name,
                    "sha256": candidate.sha256,
                    "size": candidate.size,
                }
            )
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "version": 1,
        "checked": len(candidates),
        "skipped": dict(sorted(skipped.items())),
        "files": files,
    }
    text = json.dumps(manifest, sort_keys=True, indent=1) + "\n"
    if output == "-":
        sys.stdout.write(text)
    else:
        Path(output).write_text(text, encoding="ascii")
    print(
        f"apt-archive-cache check: {len(candidates)} archives, {len(files)} pass, "
        f"{sum(skipped.values())} skipped",
        file=sys.stderr,
    )
    return 0


def _manifest_files(manifest: dict) -> list[dict]:
    if (
        not isinstance(manifest, dict)
        or manifest.get("schema") != MANIFEST_SCHEMA
        or manifest.get("version") != 1
        or not isinstance(manifest.get("files"), list)
    ):
        raise SystemExit("not a chutes.apt-archive-check v1 manifest")
    files = []
    for item in manifest["files"]:
        if (
            not isinstance(item, dict)
            or set(item) != {"source", "name", "sha256", "size"}
            or not isinstance(item["source"], str)
            or not isinstance(item["name"], str)
            or not plain_deb_name(item["source"])
            or not plain_deb_name(item["name"])
            or not isinstance(item["sha256"], str)
            or not SHA256_HEX.match(item["sha256"])
            or type(item["size"]) is not int
            or item["size"] < 0
        ):
            raise SystemExit(f"malformed manifest entry: {item!r}")
        files.append(item)
    return files


def cmd_store(source_dir: Path, manifest_path: str, cache: Path) -> int:
    """Copy the checked files into the cache, one at a time, each by an atomic rename."""
    if not cache.is_absolute():
        raise SystemExit(f"the package cache must be an absolute path: {cache}")
    _require_directory(cache, "the package cache")
    if manifest_path == "-":
        manifest = json.load(sys.stdin)
    else:
        manifest = json.loads(Path(manifest_path).read_text(encoding="ascii"))
    files = _manifest_files(manifest)
    counts = Counter()
    for item in files:
        destination = cache / item["name"]
        try:
            descriptor = os.open(
                source_dir / item["source"], os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC
            )
        except OSError:
            counts["refused"] += 1
            continue
        with os.fdopen(descriptor, "rb") as source:
            info = os.fstat(source.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size != item["size"]:
                counts["refused"] += 1
                continue
            try:
                present = destination.lstat()
            except FileNotFoundError:
                present = None
            if (
                present is not None
                and stat.S_ISREG(present.st_mode)
                and present.st_size == item["size"]
                and _hash_file(destination) == (item["sha256"], item["size"])
            ):
                counts["already cached"] += 1
                continue
            descriptor, temporary = tempfile.mkstemp(dir=cache, prefix=".chutes-store-")
            try:
                with os.fdopen(descriptor, "wb") as copy:
                    copied = _hash_copy(source, copy)
                if copied != (item["sha256"], item["size"]):
                    counts["refused"] += 1
                    continue
                os.chmod(temporary, 0o644)
                os.replace(temporary, destination)
                counts["stored"] += 1
            finally:
                Path(temporary).unlink(missing_ok=True)
    skipped = manifest.get("skipped") or {}
    print(
        f"apt-archive-cache store: {manifest.get('checked')} archives checked, "
        f"{len(files)} pass, {sum(skipped.values())} skipped; stored {counts['stored']}, "
        f"already cached {counts['already cached']}, refused {counts['refused']}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    pack = commands.add_parser("pack")
    pack.add_argument("--cache", type=Path, required=True)
    pack.add_argument("--output", type=Path, required=True)
    seed = commands.add_parser("seed")
    seed.add_argument("--tar", type=Path, required=True)
    seed.add_argument("--archives", type=Path, default=ARCHIVES)
    check = commands.add_parser("check")
    check.add_argument("--archives", type=Path, default=ARCHIVES)
    check.add_argument("--output", default="-")
    store = commands.add_parser("store")
    store.add_argument("--from", dest="source", type=Path, required=True)
    store.add_argument("--manifest", required=True)
    store.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "pack":
        return cmd_pack(args.cache, args.output)
    if args.command == "seed":
        return cmd_seed(args.tar, args.archives)
    if args.command == "check":
        return cmd_check(args.archives, args.output)
    return cmd_store(args.source, args.manifest, args.cache)


if __name__ == "__main__":
    raise SystemExit(main())
