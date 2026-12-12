#!/usr/bin/env python3
"""owner-vm-stage0-reproducible --root <root>: drop the stage-0 root's per-build files.

- ``/etc/nvme/hostid`` and ``/etc/nvme/hostnqn`` (random values nvme-cli's postinst generates; stage 0 is
  no NVMe-oF host) are removed.
- xml-core's root catalog (``/etc/xml/catalog``, ``catalog.old`` and ``/var/lib/xml-core/catalog``),
  which update-xmlcatalog writes in Perl hash order, is rewritten with its entry lines sorted, as
  ``update-xmlcatalog --sort`` writes it; header and footer stay byte for byte.

Prints one line per changed file. Unexpected content (a link or non-regular file, non-UTF-8 text, a
catalog without xml-core's header and footer, an entry of another shape) stops the build.
"""

from __future__ import annotations

import argparse
import os
import re
import stat
import sys
from pathlib import Path

NVME_HOST_FILES = ("etc/nvme/hostid", "etc/nvme/hostnqn")
# update-xmlcatalog --root writes these: the XML root catalog (and its .old backup) and the catalog data.
XML_CATALOGS = ("etc/xml/catalog", "etc/xml/catalog.old")
CATALOG_DATA = ("var/lib/xml-core/catalog",)
XML_CORE_HEADER = "usr/share/xml-core/catalog.header"
XML_CORE_FOOTER = "usr/share/xml-core/catalog.footer"
# A root-catalog entry: update-xmlcatalog's key "<delegateType> <type>[Id]StartString=\"ID\"" and its entry
# "catalog=\"file:///etc/xml/<package>.xml\"" (update-xmlcatalog, the --root branch).
_KEY = r'(?:delegatePublic publicIdStartString|delegateSystem systemIdStartString|delegateURI uriStartString)="[^"\n]*"'
_ENTRY = r'catalog="file:///etc/xml/[^"/\n]+\.xml"'
XML_ENTRY = re.compile(rf"<{_KEY} {_ENTRY}/>")
DATA_ENTRY = re.compile(rf"<{_KEY}><{_ENTRY}>")


class NotReproducible(RuntimeError):
    pass


def _regular(path: Path) -> bool:
    """True for a regular file, False when absent; anything else stops the build."""
    try:
        mode = os.lstat(path).st_mode
    except FileNotFoundError:
        return False
    if not stat.S_ISREG(mode):
        raise NotReproducible(f"{path} is not a regular file")
    return True


def _lines(data: bytes, name: str) -> list[str]:
    """The file's lines (each ended by a newline in the file), or a refusal."""
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise NotReproducible(f"{name} is not UTF-8 text") from None
    if not text:
        return []
    if not text.endswith("\n"):
        raise NotReproducible(f"{name} does not end with a newline")
    return text[:-1].split("\n")


def _sorted_entries(
    entries: list[str], pattern: re.Pattern, name: str, first: int, kind: str
) -> list[str]:
    for number, line in enumerate(entries, start=first):
        if pattern.fullmatch(line) is None:
            raise NotReproducible(
                f"{name}: line {number} is not an xml-core {kind} entry: {line[:160]!r}"
            )
    if len(set(entries)) != len(entries):
        raise NotReproducible(f"{name} repeats an entry")
    return sorted(entries)


def normalized_catalog_data(data: bytes, name: str) -> bytes:
    """``/var/lib/xml-core/catalog`` with its entry lines sorted (update-xmlcatalog --sort's bytes)."""
    lines = _lines(data, name)
    entries = _sorted_entries(lines, DATA_ENTRY, name, 1, "catalog-data")
    return "".join(line + "\n" for line in entries).encode("utf-8")


def normalized_xml_catalog(
    data: bytes, name: str, header: bytes, footer: bytes
) -> bytes:
    """An XML root catalog with its entry lines sorted, xml-core's header and footer byte for byte."""
    lines = _lines(data, name)
    head, foot = _lines(header, "xml-core's catalog.header"), _lines(
        footer, "xml-core's catalog.footer"
    )
    if not head or not foot:
        raise NotReproducible("xml-core's catalog header or footer is empty")
    if lines[: len(head)] != head:
        raise NotReproducible(f"{name} does not start with xml-core's catalog header")
    if len(lines) < len(head) + len(foot) or lines[len(lines) - len(foot) :] != foot:
        raise NotReproducible(f"{name} does not end with xml-core's catalog footer")
    body = lines[len(head) : len(lines) - len(foot)]
    entries = _sorted_entries(body, XML_ENTRY, name, len(head) + 1, "root-catalog")
    return "".join(line + "\n" for line in head + entries + foot).encode("utf-8")


def _rewrite(path: Path, data: bytes) -> None:
    mode = stat.S_IMODE(os.lstat(path).st_mode)
    temporary = path.with_name(f".{path.name}.reproducible")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, mode)
    try:
        os.write(fd, data)
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(temporary, path)


def run(root: Path) -> list[str]:
    changed = []
    for relative in NVME_HOST_FILES:
        path = root / relative
        if _regular(path):
            path.unlink()
            changed.append(f"removed /{relative}")
    targets: list[tuple[str, object]] = [(relative, None) for relative in XML_CATALOGS]
    targets += [(relative, "data") for relative in CATALOG_DATA]
    for relative, kind in targets:
        path = root / relative
        if not _regular(path):
            continue
        data = path.read_bytes()
        if kind == "data":
            normalized = normalized_catalog_data(data, f"/{relative}")
        else:
            header_path, footer_path = root / XML_CORE_HEADER, root / XML_CORE_FOOTER
            if not _regular(header_path) or not _regular(footer_path):
                raise NotReproducible(
                    f"/{relative} exists but xml-core's /{XML_CORE_HEADER} or /{XML_CORE_FOOTER} does not"
                )
            normalized = normalized_xml_catalog(
                data, f"/{relative}", header_path.read_bytes(), footer_path.read_bytes()
            )
        if normalized != data:
            _rewrite(path, normalized)
            changed.append(f"normalized /{relative}")
    return changed


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="owner-vm-stage0-reproducible")
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        for line in run(args.root):
            print(line)
    except (NotReproducible, OSError) as exc:
        print(f"owner-vm-stage0-reproducible: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
