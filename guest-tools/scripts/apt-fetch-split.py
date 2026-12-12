#!/usr/bin/env python3
"""The build-time apt fetch URL, kept out of the sealed image (``apt_fetch_base_url``).

With ``apt_fetch_base_url`` set, the build fetches the pinned ``apt_mirror`` snapshot through that URL
(a mirror or cache of the snapshot). apt still verifies every index against the snapshot's signed
InRelease, and every InRelease fetched through the URL must equal the bytes pinned in
``guest-tools/build-inputs/apt-snapshot-inrelease.json``, since a signature does not name the
snapshot. The sealed sources name only the canonical URL and no record names the fetch URL.

Subcommands: ``validate``, ``verify-fetch``, ``lists``, ``restore`` (rewrite a stopped root's sources
back to the canonical URL and empty apt's lists and caches), ``check`` (refuse any trace of the fetch
host before the seal) and ``pin`` (record the InRelease pins). A refusal exits 1 with one
``apt fetch split:`` line on stderr.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import sys
import urllib.parse
import urllib.request
from pathlib import Path

# The pinned snapshot every guest inventory names (apt_mirror).
CANONICAL_RE = re.compile(
    r"https://snapshot\.ubuntu\.com(/ubuntu/([0-9]{8}T[0-9]{6}Z))"
)
# The canonical mode of check (every build): the URL run-vm and the common role write for any apt_mirror.
CANONICAL_ANY_RE = re.compile(r"https?://[^\s\"'\\]+")
# A plain http(s) URL: a dotted host name or IPv4 address, an optional port and plain path segments. No user
# information, query, fragment, whitespace, bracket, quote, backslash, '=' or character apt quotes in list file
# names (_ ~ + %), so no apt option or deb822 field can ride in it and its InRelease list file names are known.
LABEL = r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
FETCH_RE = re.compile(
    rf"(https?)://({LABEL}(?:\.{LABEL})+)(?::([0-9]{{1,5}}))?((?:/[A-Za-z0-9.-]+)+)"
)
# The suites a 26.04 guest build reads: the cloud image's ubuntu.sources (resolute, -updates, -backports;
# -security) and the owner-VM seed's mmdebstrap (resolute, -updates, -security).
SUITES = ("resolute", "resolute-updates", "resolute-backports", "resolute-security")
# The InRelease pins of every snapshot a fetch URL may serve (pin's output, committed).
PINS_PATH = (
    Path(__file__).resolve().parent.parent
    / "build-inputs"
    / "apt-snapshot-inrelease.json"
)
PINS_SCHEMA = "chutes.apt-snapshot-inrelease"
SHA256_RE = re.compile(r"[0-9a-f]{64}")
TIMESTAMP_RE = re.compile(r"[0-9]{8}T[0-9]{6}Z")
FETCH_TIMEOUT = 120
# roles/common/tasks/mirror.yml's regexp (re.MULTILINE, as Ansible's replace compiles it; run-vm's sed is its
# POSIX form), so the restore rewrites exactly the spans the common role wrote.
SOURCE_URL_RE = re.compile(r"https?://[^\s]+/ubuntu(?:/[0-9TZ]+)?", re.MULTILINE)
ANY_URL_RE = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://\S+")
# A source that skips or weakens apt's signature checks: a deb822 field or a one-line [option].
INSECURE_SOURCE_RE = re.compile(
    r"^\s*(trusted|allow-insecure|allow-weak|allow-downgrade-to-insecure)\s*:"
    r"|\b(trusted|allow-insecure|allow-weak|allow-downgrade-to-insecure)\s*=",
    re.IGNORECASE,
)
# apt configuration that accepts unsigned or weakly signed indexes or packages.
INSECURE_APT_CONF_RE = re.compile(
    r"AllowInsecureRepositories|AllowDowngradeToInsecureRepositories|AllowWeakRepositories"
    r"|AllowUnauthenticated",
    re.IGNORECASE,
)
UBUNTU_SOURCES = "etc/apt/sources.list.d/ubuntu.sources"
LEGACY_SOURCES = "etc/apt/sources.list"
SOURCES_DIR = "etc/apt/sources.list.d"
APT_CONF = "etc/apt/apt.conf"
APT_CONF_DIR = "etc/apt/apt.conf.d"
APT_LISTS = "var/lib/apt/lists"
APT_BINARY_CACHES = ("var/cache/apt/pkgcache.bin", "var/cache/apt/srcpkgcache.bin")
# AppStream (apt.conf.d/50appstream) links each DEP-11 list file here under the list file's name, which carries
# the source's host; the restore renames a fetch build's links to the names a canonical build seals.
APPSTREAM_PARENT = "var/lib/swcatalog"
APPSTREAM_LINKS = "var/lib/swcatalog/yaml"
SCAN_CHUNK = 1 << 20
SCAN_REPORT_LIMIT = 20


class SplitError(ValueError):
    """A fetch configuration or a root the split refuses."""


def load_pins(path: Path | None = None) -> dict[str, dict[str, str]]:
    """The committed InRelease pins: {snapshot timestamp: {suite: sha256}}, every entry exactly SUITES."""
    path = Path(path or PINS_PATH)
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise SplitError(f"the InRelease pins {path}: {error}") from error
    if (
        not isinstance(document, dict)
        or set(document) != {"schema", "version", "snapshots"}
        or document["schema"] != PINS_SCHEMA
        or document["version"] != 1
        or not isinstance(document["snapshots"], dict)
    ):
        raise SplitError(
            f"the InRelease pins {path} are not {PINS_SCHEMA} v1 (schema, version, snapshots)"
        )
    pins = {}
    for timestamp, entry in document["snapshots"].items():
        digests = entry.get("inrelease_sha256") if isinstance(entry, dict) else None
        if (
            not TIMESTAMP_RE.fullmatch(timestamp)
            or not isinstance(entry, dict)
            or set(entry) != {"inrelease_sha256"}
            or not isinstance(digests, dict)
            or sorted(digests) != sorted(SUITES)
            or not all(
                isinstance(value, str) and SHA256_RE.fullmatch(value)
                for value in digests.values()
            )
        ):
            raise SplitError(
                f"the InRelease pins {path}: snapshot {timestamp!r} is not "
                f"{{inrelease_sha256: {{{', '.join(SUITES)}: sha256}}}}"
            )
        pins[timestamp] = dict(digests)
    return pins


def snapshot_pins(canonical: str, path: Path | None = None) -> dict[str, str]:
    """{suite: sha256} of the canonical snapshot's InRelease files; refuse a snapshot without pins."""
    match = CANONICAL_RE.fullmatch(canonical or "")
    if match is None:
        raise SplitError(
            f"the canonical apt snapshot {canonical!r} is not https://snapshot.ubuntu.com/ubuntu/<YYYYMMDDTHHMMSSZ> "
            "(apt_fetch_base_url needs a pinned apt_mirror)"
        )
    timestamp = match.group(2)
    pins = load_pins(path)
    if timestamp not in pins:
        raise SplitError(
            f"no InRelease pins for snapshot {timestamp} in {Path(path or PINS_PATH)}: a fetch URL is accepted "
            f"only for a pinned snapshot (record them with: apt-fetch-split.py pin --canonical {canonical})"
        )
    return pins[timestamp]


def validate(canonical: str, fetch: str, pins_path: Path | None = None) -> str:
    """Return the fetch URL's host; refuse anything but a plain URL of a pinned snapshot on another host."""
    snapshot_pins(canonical, pins_path)
    snapshot_path = CANONICAL_RE.fullmatch(canonical).group(1)
    fetched = FETCH_RE.fullmatch(fetch or "")
    if fetched is None:
        raise SplitError(
            f"apt_fetch_base_url {fetch!r} is not a plain http(s)://HOST[:PORT]/PATH URL (a dotted host, no user "
            "information, query, fragment, whitespace, apt option or field)"
        )
    host, port, path = fetched.group(2), fetched.group(3), fetched.group(4)
    if port is not None and not 0 < int(port) < 65536:
        raise SplitError(f"apt_fetch_base_url {fetch!r} names port {port}")
    if any(segment in (".", "..") for segment in path.split("/")):
        raise SplitError(f"apt_fetch_base_url {fetch!r} has a . or .. path segment")
    if not path.endswith(snapshot_path):
        raise SplitError(
            f"apt_fetch_base_url {fetch!r} is not the pinned snapshot: its path must end with {snapshot_path}"
        )
    if host.lower() in canonical.lower():
        raise SplitError(
            f"apt_fetch_base_url {fetch!r}: its host {host!r} occurs in the canonical URL {canonical}, so the "
            "sealed root could not be checked for it (leave apt_fetch_base_url empty to fetch the snapshot itself)"
        )
    return host


def list_name(base: str, suite: str) -> str:
    """apt's /var/lib/apt/lists file name of a suite's InRelease under base (URItoFileName: no scheme, '/' as
    '_'; FETCH_RE and CANONICAL_RE admit no character apt quotes)."""
    parsed = urllib.parse.urlsplit(f"{base}/dists/{suite}/InRelease")
    return (parsed.netloc + parsed.path).replace("/", "_")


def _list_prefix(base: str) -> str:
    return list_name(base, SUITES[0]).rsplit("_dists_", 1)[0] + "_"


def release_digests(lists_dir: Path) -> dict[str, str]:
    """{name: sha256} of apt's *Release* list files (InRelease, Release, Release.gpg) in lists_dir."""
    if not os.path.isdir(lists_dir) or os.path.islink(lists_dir):
        return {}
    digests = {}
    for entry in os.scandir(lists_dir):
        if "Release" in entry.name and entry.is_file(follow_symlinks=False):
            with open(entry.path, "rb") as handle:
                digests[entry.name] = hashlib.file_digest(handle, "sha256").hexdigest()
    return digests


DIGEST_LINE_RE = re.compile(r"([0-9a-f]{64})  ([^\s/]+)")


def parse_digest_lines(text: str) -> dict[str, str]:
    """{name: sha256} from sha256sum-format lines (``<sha256>  <name>``); refuse any other line or a name twice.

    ``lists`` reads these on stdin because a JSON object would not survive Ansible's templating of ``stdin``."""
    digests: dict[str, str] = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        match = DIGEST_LINE_RE.fullmatch(line)
        if match is None or match.group(2) in digests:
            raise SplitError(
                f"stdin line {line!r} is not one '<sha256>  <list file name>'"
            )
        digests[match.group(2)] = match.group(1)
    return digests


def check_lists(
    digests: dict[str, str], canonical: str, fetch: str, pins: dict[str, str]
) -> int:
    """Refuse unless every *Release* list file of the fetch URL (or the canonical) is a pinned suite's InRelease
    with the pinned digest, at least one of the fetch URL; return how many were checked.
    """
    expected = {
        list_name(base, suite): (suite, digest)
        for base in (fetch, canonical)
        for suite, digest in pins.items()
    }
    prefixes = (_list_prefix(fetch), _list_prefix(canonical))
    errors = []
    checked = 0
    for name, digest in sorted(digests.items()):
        if not name.startswith(prefixes):
            continue  # another source (NVIDIA's CUDA list on a GPU build)
        if name not in expected:
            errors.append(f"{name} is not a pinned suite's InRelease")
            continue
        suite, want = expected[name]
        if digest != want:
            errors.append(
                f"{name} has sha256 {digest}, the pinned {suite} InRelease {want}"
            )
        checked += 1
    if not any(name.startswith(prefixes[0]) for name in digests):
        errors.append(f"no InRelease of {fetch} in the apt lists")
    if errors:
        raise SplitError(
            "the apt lists are not the pinned snapshot's: " + "; ".join(errors)
        )
    return checked


def _fetch(url: str, opener=None) -> bytes:
    opener = opener or urllib.request.build_opener()
    try:
        with opener.open(url, timeout=FETCH_TIMEOUT) as response:
            if getattr(response, "status", 200) != 200:
                raise SplitError(f"{url}: HTTP {response.status}")
            return response.read()
    except OSError as error:
        raise SplitError(f"{url}: {error}") from error


def verify_fetch(
    canonical: str, fetch: str, pins_path: Path | None = None, opener=None, log=print
) -> None:
    """Fetch every pinned suite's InRelease through the fetch URL; refuse unless each is the pinned bytes."""
    validate(canonical, fetch, pins_path)
    pins = snapshot_pins(canonical, pins_path)
    errors = []
    for suite in SUITES:
        url = f"{fetch}/dists/{suite}/InRelease"
        try:
            got = hashlib.sha256(_fetch(url, opener)).hexdigest()
        except SplitError as error:
            errors.append(str(error))
            continue
        if got != pins[suite]:
            errors.append(
                f"{url} has sha256 {got}, the pinned {suite} InRelease {pins[suite]}"
            )
            continue
        log(f"apt fetch split: {url} is the pinned {suite} InRelease ({got})")
    if errors:
        raise SplitError(
            "the fetch URL does not serve the pinned snapshot: " + "; ".join(errors)
        )


def pin_entry(canonical: str, opener=None) -> dict:
    """The pin entry of a snapshot: each suite's InRelease fetched from the canonical URL over TLS."""
    if CANONICAL_RE.fullmatch(canonical or "") is None:
        raise SplitError(f"{canonical!r} is not a snapshot.ubuntu.com snapshot URL")
    return {
        "inrelease_sha256": {
            suite: hashlib.sha256(
                _fetch(f"{canonical}/dists/{suite}/InRelease", opener)
            ).hexdigest()
            for suite in SUITES
        }
    }


def _insecure_lines(text: str) -> list[str]:
    return [
        line.strip()
        for line in text.splitlines()
        if not line.lstrip().startswith("#") and INSECURE_SOURCE_RE.search(line)
    ]


def restore_text(text: str, canonical: str, fetch: str) -> tuple[str, int]:
    """The sources text with every URL the common role wrote (the fetch URL or the canonical) as the canonical,
    and the number of URLs that were the fetch URL."""
    insecure = _insecure_lines(text)
    if insecure:
        raise SplitError(f"an apt source skips signature checks: {insecure}")
    fetched = 0

    def canonical_of(match: re.Match) -> str:
        nonlocal fetched
        if match.group(0) not in (fetch, canonical):
            raise SplitError(
                f"an apt source names {match.group(0)}: only {fetch} (the build-time fetch URL) or {canonical} "
                "is rewritten"
            )
        fetched += match.group(0) == fetch
        return canonical

    return SOURCE_URL_RE.sub(canonical_of, text), fetched


def _regular(path: Path, label: str) -> None:
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise SplitError(f"{label} is not a regular file")


def _rewrite(path: Path, data: bytes) -> None:
    # In place: the inode keeps its owner, mode and attributes, and no temporary or backup file ever appears
    # beside it in sources.list.d.
    descriptor = os.open(path, os.O_WRONLY | os.O_TRUNC | os.O_NOFOLLOW)
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def _real_directory(path: Path, label: str) -> bool:
    """True for a real directory, False when absent; refuse anything else (a link above or at it included)."""
    if not os.path.lexists(path):
        return False
    if not stat.S_ISDIR(path.lstat().st_mode):
        raise SplitError(f"{label} is not a directory")
    return True


def _root(root: Path) -> Path:
    if root.is_symlink() or not root.is_dir():
        raise SplitError(f"{root} is not a root directory")
    for directory in (
        "etc",
        "etc/apt",
        SOURCES_DIR,
        "var",
        "var/lib",
        "var/lib/apt",
        "var/cache",
        "var/cache/apt",
    ):
        if os.path.lexists(root / directory) and not stat.S_ISDIR(
            (root / directory).lstat().st_mode
        ):
            raise SplitError(f"/{directory} is not a directory")
    return root


def appstream_renames(
    root: Path, canonical: str, fetch: str
) -> list[tuple[str, str, int, int]] | None:
    """AppStream's links of the fetch URL's DEP-11 list files, as (name, canonical name, uid, gid), or None
    without the directory. Refuse an entry of the fetch URL's list prefix that is not exactly AppStream's link to
    its own list file, or whose canonical name is taken; nothing changes here."""
    for relative in (APPSTREAM_PARENT, APPSTREAM_LINKS):
        if not _real_directory(root / relative, f"/{relative}"):
            return None
    directory = root / APPSTREAM_LINKS
    fetch_prefix, canonical_prefix = _list_prefix(fetch), _list_prefix(canonical)
    renames = []
    for entry in sorted(os.scandir(directory), key=lambda item: item.name):
        if not entry.name.startswith(fetch_prefix):
            continue
        target = f"/{APT_LISTS}/{entry.name}"
        if not entry.is_symlink() or os.readlink(entry.path) != target:
            raise SplitError(
                f"/{APPSTREAM_LINKS}/{entry.name} is not AppStream's link to {target}"
            )
        name = canonical_prefix + entry.name[len(fetch_prefix) :]
        if os.path.lexists(directory / name):
            raise SplitError(
                f"/{APPSTREAM_LINKS}/{name} exists beside the fetch URL's {entry.name}"
            )
        info = entry.stat(follow_symlinks=False)
        renames.append((entry.name, name, info.st_uid, info.st_gid))
    return renames


def restore(
    root: Path, canonical: str, fetch: str, pins_path: Path | None = None, log=print
) -> None:
    """After the build's last apt operation: check the lists as ``lists`` does, rewrite the stopped root's
    sources to the canonical URL in place, rename AppStream's links to the canonical list names, then empty
    the lists and delete apt's binary caches (their names and contents carry the fetch host)."""
    validate(canonical, fetch, pins_path)
    root = _root(root)
    sources = root / UBUNTU_SOURCES
    if not os.path.lexists(sources):
        raise SplitError(f"/{UBUNTU_SOURCES} is missing")
    # The lists of the build's last apt update (the chroot's), before anything changes.
    lists = root / APT_LISTS
    checked = check_lists(
        release_digests(lists), canonical, fetch, snapshot_pins(canonical, pins_path)
    )
    log(
        f"apt fetch split: /{APT_LISTS} holds the pinned snapshot's InRelease ({checked} checked)"
    )
    # Every AppStream link is checked before anything changes, too.
    renames = appstream_renames(root, canonical, fetch)
    for relative in (UBUNTU_SOURCES, LEGACY_SOURCES):
        path = root / relative
        if not os.path.lexists(path):
            continue
        _regular(path, f"/{relative}")
        before = path.read_bytes()
        text, fetched = restore_text(before.decode("utf-8"), canonical, fetch)
        after = text.encode("utf-8")
        if after != before:
            _rewrite(path, after)
        log(
            f"apt fetch split: /{relative}: {fetched} fetch URL(s) rewritten to {canonical}"
        )
    if renames is not None:
        directory = root / APPSTREAM_LINKS
        for old, new, uid, gid in renames:
            os.symlink(f"/{APT_LISTS}/{new}", directory / new)
            os.lchown(directory / new, uid, gid)
            os.unlink(directory / old)
        log(
            f"apt fetch split: /{APPSTREAM_LINKS}: {len(renames)} AppStream link(s) renamed to "
            f"{_list_prefix(canonical)}*"
        )
    if _real_directory(lists, f"/{APT_LISTS}"):
        removed = 0
        for entry in sorted(os.scandir(lists), key=lambda item: item.name):
            if entry.is_dir(follow_symlinks=False):
                shutil.rmtree(entry.path)
            else:
                os.unlink(entry.path)
            removed += 1
        log(f"apt fetch split: /{APT_LISTS} emptied ({removed} entries)")
    for relative in APT_BINARY_CACHES:
        path = root / relative
        if os.path.lexists(path):
            if stat.S_ISDIR(path.lstat().st_mode):
                raise SplitError(f"/{relative} is a directory")
            path.unlink()
            log(f"apt fetch split: /{relative} removed")


def _contains(path: str, needles: tuple[bytes, ...]) -> bool:
    keep = max(len(needle) for needle in needles) - 1
    tail = b""
    with open(path, "rb") as handle:
        while chunk := handle.read(SCAN_CHUNK):
            window = tail + chunk
            if any(needle in window for needle in needles):
                return True
            tail = window[-keep:] if keep else b""
    return False


def scan(root: Path, host: str) -> list[str]:
    """Every path on root's filesystem whose name, link target or content contains host (sorted)."""
    needles = tuple(
        dict.fromkeys(value.encode("ascii") for value in (host, host.lower()))
    )
    device = root.lstat().st_dev
    found: list[str] = []
    stack = [str(root)]
    while stack:
        directory = stack.pop()
        with os.scandir(directory) as entries:
            for entry in entries:
                relative = "/" + os.path.relpath(entry.path, root)
                info = entry.stat(follow_symlinks=False)
                if any(needle in os.fsencode(entry.name) for needle in needles):
                    found.append(f"{relative} (name)")
                if stat.S_ISLNK(info.st_mode):
                    if any(
                        needle in os.fsencode(os.readlink(entry.path))
                        for needle in needles
                    ):
                        found.append(f"{relative} (link target)")
                elif info.st_dev != device:
                    continue  # another filesystem mounted here (a bind for the chroot, /boot): not this root
                elif stat.S_ISDIR(info.st_mode):
                    stack.append(entry.path)
                elif stat.S_ISREG(info.st_mode) and _contains(entry.path, needles):
                    found.append(f"{relative} (content)")
    return sorted(found)


def _conf_lines(data: bytes) -> list[str]:
    return [
        line.strip()
        for line in data.decode("utf-8", "replace").splitlines()
        if line.strip() and not line.strip().startswith(("//", "#"))
    ]


def _sources_errors(root: Path, relative: str, canonical: str) -> list[str]:
    """ubuntu.sources (required) or sources.list (optional): only the canonical URL, no insecure option."""
    path = root / relative
    if not os.path.lexists(path):
        return [f"/{relative} is missing"] if relative == UBUNTU_SOURCES else []
    if not stat.S_ISREG(path.lstat().st_mode):
        return [f"/{relative} is not a regular file"]
    text = path.read_bytes().decode("utf-8", "replace")
    errors = []
    insecure = _insecure_lines(text)
    if insecure:
        errors.append(f"/{relative} skips signature checks: {insecure}")
    urls = [
        url
        for line in text.splitlines()
        if not line.lstrip().startswith("#")
        for url in ANY_URL_RE.findall(line)
    ]
    wrong = sorted({url for url in urls if url not in (canonical, canonical + "/")})
    if wrong:
        errors.append(f"/{relative} names {wrong}, not only {canonical}")
    if relative == UBUNTU_SOURCES:
        uris = [line for line in text.splitlines() if line.startswith("URIs:")]
        if not uris or not urls:
            errors.append(f"/{relative} has no URIs line naming {canonical}")
    return errors


def check_canonical(root: Path, canonical: str, log=print) -> None:
    """Every build: the sealed ubuntu.sources and sources.list name only the canonical URL."""
    if CANONICAL_ANY_RE.fullmatch(canonical or "") is None:
        raise SplitError(f"the canonical apt URL {canonical!r} is not an http(s) URL")
    root = _root(root)
    errors = _sources_errors(root, UBUNTU_SOURCES, canonical) + _sources_errors(
        root, LEGACY_SOURCES, canonical
    )
    if errors:
        raise SplitError("; ".join(errors))
    log(
        f"apt fetch split: the sealed /{UBUNTU_SOURCES} and /{LEGACY_SOURCES} name only {canonical}"
    )


def check(
    root: Path,
    canonical: str,
    fetch: str | None = None,
    allow_sources: tuple[str, ...] = (),
    pins_path: Path | None = None,
    log=print,
) -> None:
    """Just before the reconstruction. Every build: the sources name only the canonical URL. With a fetch
    URL also: sources.list.d holds ubuntu.sources and allowed sources only, no insecure source, apt.conf
    setting or proxy, the lists are empty, the binary caches gone, and nothing on the root names the host."""
    if not fetch:
        if allow_sources:
            raise SplitError("--allow-source applies only with --fetch")
        check_canonical(root, canonical, log=log)
        return
    host = validate(canonical, fetch, pins_path)
    root = _root(root)
    errors: list[str] = []
    allowed = {"ubuntu.sources", *allow_sources}
    for name in allow_sources:
        if (
            "/" in name
            or name in ("", ".", "..")
            or not name.endswith((".list", ".sources"))
        ):
            raise SplitError(
                f"--allow-source {name!r} is not a sources.list.d file name"
            )
    sources_dir = root / SOURCES_DIR
    present = (
        sorted(os.listdir(sources_dir))
        if _real_directory(sources_dir, f"/{SOURCES_DIR}")
        else []
    )
    if "ubuntu.sources" not in present or not set(present) <= allowed:
        errors.append(
            f"/{SOURCES_DIR} holds {present}: only ubuntu.sources"
            + (f" and {sorted(allow_sources)}" if allow_sources else "")
            + " (no backup, partial or other source)"
        )
    for relative in (UBUNTU_SOURCES, LEGACY_SOURCES):
        if relative != UBUNTU_SOURCES or "ubuntu.sources" in present:
            errors += _sources_errors(root, relative, canonical)
    for name in sorted((allowed - {"ubuntu.sources"}) & set(present)):
        path = root / SOURCES_DIR / name
        if not stat.S_ISREG(path.lstat().st_mode):
            errors.append(f"/{SOURCES_DIR}/{name} is not a regular file")
            continue
        insecure = _insecure_lines(path.read_bytes().decode("utf-8", "replace"))
        if insecure:
            errors.append(f"/{SOURCES_DIR}/{name} skips signature checks: {insecure}")
    conf_dir = root / APT_CONF_DIR
    conf_files = []
    if _real_directory(conf_dir, f"/{APT_CONF_DIR}"):
        for name in sorted(os.listdir(conf_dir)):
            path = conf_dir / name
            if "proxy" in name.lower():
                errors.append(f"/{APT_CONF_DIR}/{name}: a proxy configuration file")
            if not stat.S_ISREG(path.lstat().st_mode):
                errors.append(f"/{APT_CONF_DIR}/{name} is not a regular file")
                continue
            conf_files.append(path)
    if os.path.lexists(root / APT_CONF):
        if stat.S_ISREG((root / APT_CONF).lstat().st_mode):
            conf_files.append(root / APT_CONF)
        else:
            errors.append(f"/{APT_CONF} is not a regular file")
    for path in conf_files:
        lines = _conf_lines(path.read_bytes())
        relative = "/" + path.relative_to(root).as_posix()
        proxied = [line for line in lines if "proxy" in line.lower()]
        if proxied:
            errors.append(f"{relative} sets an apt proxy: {proxied}")
        insecure = [line for line in lines if INSECURE_APT_CONF_RE.search(line)]
        if insecure:
            errors.append(f"{relative} weakens apt's signature checks: {insecure}")
    lists = root / APT_LISTS
    if _real_directory(lists, f"/{APT_LISTS}") and os.listdir(lists):
        errors.append(
            f"/{APT_LISTS} is not empty: {sorted(os.listdir(lists))[:SCAN_REPORT_LIMIT]}"
        )
    for relative in APT_BINARY_CACHES:
        if os.path.lexists(root / relative):
            errors.append(f"/{relative} is present")
    leaks = scan(root, host)
    if leaks:
        errors.append(
            f"the build-time fetch host {host} is in the sealed root: {leaks[:SCAN_REPORT_LIMIT]}"
            + (
                f" and {len(leaks) - SCAN_REPORT_LIMIT} more"
                if len(leaks) > SCAN_REPORT_LIMIT
                else ""
            )
        )
    if errors:
        raise SplitError("; ".join(errors))
    log(
        f"apt fetch split: the sealed root names only {canonical}; /{SOURCES_DIR} holds {present}; no proxy or "
        f"insecure apt setting; apt lists and caches empty; no name, link or file on it contains {host}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("validate", "verify-fetch", "lists", "restore", "check", "pin"):
        p = sub.add_parser(command)
        if command in ("restore", "check"):
            p.add_argument("--root", type=Path, required=True)
        p.add_argument("--canonical", required=True)
        if command != "pin":
            p.add_argument("--fetch", required=command != "check", default="")
            p.add_argument("--pins", type=Path)
        if command == "check":
            p.add_argument("--allow-source", action="append", default=[])
    args = parser.parse_args(argv)
    try:
        if args.command == "validate":
            print(validate(args.canonical, args.fetch, args.pins))
        elif args.command == "verify-fetch":
            verify_fetch(args.canonical, args.fetch, args.pins)
        elif args.command == "lists":
            validate(args.canonical, args.fetch, args.pins)
            digests = parse_digest_lines(sys.stdin.read())
            checked = check_lists(
                digests,
                args.canonical,
                args.fetch,
                snapshot_pins(args.canonical, args.pins),
            )
            print(
                f"apt fetch split: the apt lists hold the pinned snapshot's InRelease ({checked} checked)"
            )
        elif args.command == "restore":
            restore(args.root, args.canonical, args.fetch, args.pins)
        elif args.command == "check":
            check(
                args.root,
                args.canonical,
                args.fetch,
                tuple(args.allow_source),
                args.pins,
            )
        else:
            print(json.dumps(pin_entry(args.canonical), indent=2, sort_keys=True))
    except (SplitError, OSError, ValueError) as error:
        print(f"apt fetch split: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
