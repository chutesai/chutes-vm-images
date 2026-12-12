#!/usr/bin/env python3
"""Build-time allowlist assertion for the owner-VM stage-0 image.

Run as the last step inside the build guest; fails the build (exit 1, one line per violation) unless:

- every enabled unit file is on the policy's allowlist;
- every unit that can start before the claim (the closure of default.target with socket, timer, path,
  D-Bus and udev activation) is on the allowlist or the base set, or is masked or absent; a D-Bus
  service that runs a program outside systemd is refused;
- no start-set socket listens beyond a local socket or loopback, and systemd-resolved has LLMNR and
  MulticastDNS off; ``--listeners`` checks a captured ``ss -lntupH`` against tcp 8443, 8444 and udp 51820;
- every required mask is a ``/dev/null`` link under ``/etc/systemd/system``;
- every absent unit has no unit file, nothing matches ``absent_unit_patterns``, and no unit runs
  ``blkdeactivate``;
- no ``/etc/sudoers*`` entry or ``authorized_keys`` file exists;
- no private key exists in ``secret_scan_dirs``; a pinned virtualenv is instead checked to be exactly
  its lock's install (distributions, RECORD files and digests, named extra files);
- every setuid file is on the base allowlist;
- the kernel module tree carries the Docker set the owner OS binds and stage 0's own;
- the ACPI power button powers stage 0 off (logind present, the udev tag, ``HandlePowerKey=poweroff``);
- the required stage-0 files exist.

Usage: owner-vm-stage0-allowlist.py --policy POLICY.json [--root /] [--enabled-file FILE]
[--units-file FILE] [--disable-unlisted | --mask-unlisted]
       owner-vm-stage0-allowlist.py --policy POLICY.json --listeners SS_OUTPUT [--rescue]
(``--enabled-file`` and ``--units-file`` replace the build guest's systemd for tests and offline checks;
``--mask-unlisted`` masks every start-set unit outside the allowlist and the base set.)
"""

from __future__ import annotations

import argparse
import base64
import csv
import fnmatch
import hashlib
import io
import json
import os
import re
import stat
import subprocess  # nosec B404 - fixed systemctl argv
import sys
from pathlib import Path

# The PEM/OpenSSH armour of a private key, assembled at run time: this tool's own file (staged into
# the image it checks) never carries a marker.
_DASHES = b"-" * 5
PRIVATE_KEY_MARKERS = tuple(
    _DASHES + b"BEGIN " + kind + b"PRIVATE KEY" + _DASHES
    for kind in (b"", b"RSA ", b"EC ", b"OPENSSH ", b"ENCRYPTED ", b"DSA ")
)
SCAN_LIMIT = 1 << 20


def enabled_units_from_systemctl() -> list:
    output = (
        subprocess.run(  # nosec B603 B607 - fixed systemctl argv in the build guest
            [
                "systemctl",
                "list-unit-files",
                "--state=enabled",
                "--no-legend",
                "--no-pager",
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    )
    return [line.split()[0] for line in output.splitlines() if line.strip()]


def allowed(unit: str, policy: dict) -> bool:
    return unit in policy["enabled_allowlist"] or any(
        fnmatch.fnmatchcase(unit, pattern)
        for pattern in policy.get("enabled_patterns", [])
    )


def allowed_to_start(unit: str, policy: dict) -> bool:
    """A unit that may start before the claim: the enabled allowlist, or the base set."""
    return allowed(unit, policy) or any(
        fnmatch.fnmatchcase(unit, pattern)
        for pattern in policy.get("start_patterns", [])
    )


# --- the start set ----------------------------------------------------------------------------------

UNIT_SUFFIXES = (
    ".service",
    ".socket",
    ".target",
    ".device",
    ".mount",
    ".automount",
    ".swap",
    ".path",
    ".timer",
    ".slice",
    ".scope",
)
TRIGGERING = (".socket", ".timer", ".path")
SHOW_PROPERTIES = ("Id", "LoadState", "FragmentPath", "Triggers", "Listen")
LOCAL_LISTEN_TYPES = (
    "Netlink",
    "FIFO",
    "Special",
    "MessageQueue",
    "USBFunction",
)
_WANTS = re.compile(r"ENV\{SYSTEMD_WANTS\}\s*\+?=\s*\"([^\"]*)\"")


def unit_name(token: str) -> bool:
    return token.endswith(UNIT_SUFFIXES) and "/" not in token


class Systemd:
    """The build guest's systemd: its dependency graph and unit properties (fixed systemctl argv)."""

    def __init__(self, run=subprocess.run):
        self.run = run

    def _systemctl(self, *argv: str, check: bool = True):
        return self.run(  # nosec B603 B607 - fixed systemctl argv in the build guest
            ["systemctl", *argv], check=check, capture_output=True, text=True
        )

    def dependencies(self, unit: str) -> list:
        """``unit`` and every unit it pulls in (Requires, Wants, BindsTo, Requisite, ConsistsOf),
        transitively; a unit systemd cannot list (absent) is itself only."""
        answer = self._systemctl(
            "list-dependencies",
            "--all",
            "--plain",
            "--no-legend",
            "--no-pager",
            unit,
            check=False,
        )
        if answer.returncode != 0:
            return [unit]
        output = answer.stdout
        return [
            token
            for token in (
                line.split()[-1] for line in output.splitlines() if line.split()
            )
            if unit_name(token)
        ]

    def show(self, units: list) -> dict:
        output = self._systemctl(
            "show",
            "--no-pager",
            "--property=" + ",".join(SHOW_PROPERTIES),
            "--",
            *units,
        ).stdout
        blocks, current = [], {}
        for line in output.splitlines() + [""]:
            if not line.strip():
                if current:
                    blocks.append(current)
                    current = {}
                continue
            key, _, value = line.partition("=")
            if key == "Listen":
                current.setdefault("Listen", []).append(value)
            elif key == "Triggers":
                current["Triggers"] = value.split()
            else:
                current[key] = value
        if len(blocks) != len(units):
            raise RuntimeError("systemctl show answered another number of units")
        return dict(zip(units, blocks))


class OfflineSystemd:
    """``--units-file``: the same answers from a document (tests and offline checks)."""

    def __init__(self, document: dict):
        self.document = document

    def dependencies(self, unit: str) -> list:
        return [unit, *self.document["dependencies"].get(unit, [])]

    def show(self, units: list) -> dict:
        return {
            unit: self.document["units"].get(
                unit, {"Id": unit, "LoadState": "not-found"}
            )
            for unit in units
        }


def _instance(name: str) -> str:
    """A udev-wanted unit with a udev substitution in its instance (``foo@$env{X}.service``) as one
    instance of its template, so systemd answers for the template's state."""
    if "@" in name and any(mark in name for mark in ("$", "%")):
        prefix, _, rest = name.partition("@")
        return f"{prefix}@udev{rest[rest.rfind('.'):]}"
    return name


def udev_wanted_units(root: Path) -> list:
    found = set()
    for directory in ("usr/lib/udev/rules.d", "lib/udev/rules.d", "etc/udev/rules.d"):
        base = root / directory
        if not base.is_dir() or (directory == "lib/udev/rules.d" and base.is_symlink()):
            continue
        for path in sorted(base.glob("*.rules")):
            for match in _WANTS.finditer(
                path.read_text(encoding="utf-8", errors="replace")
            ):
                found.update(_instance(name) for name in match.group(1).split() if name)
    return sorted(found)


def dbus_activation(root: Path) -> tuple:
    """The units D-Bus activates (``SystemdService=``) and the services it would run outside systemd."""
    units, outside = set(), []
    for directory in (
        "usr/share/dbus-1/system-services",
        "usr/local/share/dbus-1/system-services",
        "usr/lib/dbus-1/system-services",
    ):
        base = root / directory
        if not base.is_dir():
            continue
        for path in sorted(base.glob("*.service")):
            fields = {}
            for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                key, sep, value = line.strip().partition("=")
                if sep:
                    fields[key.strip()] = value.strip()
            if fields.get("SystemdService"):
                units.add(fields["SystemdService"])
            elif fields.get("Exec", "").split()[:1] not in (
                ["/bin/false"],
                ["/usr/bin/false"],
            ):
                outside.append(
                    f"D-Bus activates a program outside systemd: {fields.get('Name', path.name)} "
                    f"({fields.get('Exec', '')})"
                )
    return sorted(units), outside


def start_set(systemd, roots: list) -> dict:
    """``{unit: (properties, origin)}``: every unit the roots pull in, through the dependency graph and
    through what each socket, timer and path in the set triggers."""
    found: dict = {}
    pending = [(root, origin) for root, origin in roots]
    while pending:
        batch: dict = {}
        for root, origin in pending:
            for unit in systemd.dependencies(root):
                if unit not in found and unit not in batch:
                    batch[unit] = origin
        pending = []
        if not batch:
            break
        for unit, properties in systemd.show(list(batch)).items():
            found[unit] = (properties, batch[unit])
            if properties.get("LoadState") == "loaded" and unit.endswith(TRIGGERING):
                for triggered in properties.get("Triggers", []):
                    if triggered not in found:
                        pending.append((triggered, f"triggered by {unit}"))
    return found


def startable(properties: dict) -> bool:
    """Loaded from the image (masked, missing or broken units never start; ``/run`` units are the
    build guest's runtime units, not the image's)."""
    return properties.get("LoadState") == "loaded" and not properties.get(
        "FragmentPath", ""
    ).startswith("/run/")


def _network_listen(listen: str) -> bool:
    address, _, kind = listen.rpartition(" (")
    if kind.rstrip(")") in LOCAL_LISTEN_TYPES or address.startswith(("/", "@")):
        return False
    host = address.rsplit(":", 1)[0] if ":" in address else ""
    return not (host.startswith("127.") or host in ("[::1]", "::1"))


def start_set_violations(root: Path, policy: dict, systemd) -> tuple:
    """The start-set and listener-configuration violations, and the units deny-by-default masks."""
    dbus_units, violations = dbus_activation(root)
    roots = [("default.target", "default.target")]
    roots += [(unit, "udev SYSTEMD_WANTS") for unit in udev_wanted_units(root)]
    roots += [(unit, "D-Bus activation") for unit in dbus_units]
    unlisted = []
    for unit, (properties, origin) in sorted(start_set(systemd, roots).items()):
        if not startable(properties):
            continue
        name = properties.get("Id") or unit
        if not allowed_to_start(name, policy):
            unlisted.append(name)
            violations.append(
                f"unit can start before the claim and is not on the stage-0 allowlist: {name} ({origin})"
            )
        if name.endswith(".socket"):
            for listen in properties.get("Listen", []):
                if _network_listen(listen):
                    violations.append(
                        f"socket unit listens on the network before the claim: {name} {listen}"
                    )
    return violations, sorted(set(unlisted))


RESOLVED_OFF = ("no", "false", "0", "off")


def resolved_violations(root: Path) -> list:
    """systemd-resolved: LLMNR and MulticastDNS off, no stub listener beyond its loopback one."""
    settings: dict = {}
    mains = [root / "etc/systemd/resolved.conf", root / "usr/lib/systemd/resolved.conf"]
    main = next((path for path in mains if path.is_file()), None)
    dropins: dict = {}
    for directory in (
        "usr/lib/systemd/resolved.conf.d",
        "usr/local/lib/systemd/resolved.conf.d",
        "etc/systemd/resolved.conf.d",
    ):
        for path in sorted((root / directory).glob("*.conf")):
            dropins[path.name] = path
    for path in ([main] if main else []) + [dropins[name] for name in sorted(dropins)]:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            key, sep, value = line.strip().partition("=")
            if sep and not key.startswith(("#", ";")):
                if key.strip() == "DNSStubListenerExtra" and value.strip():
                    settings.setdefault("DNSStubListenerExtra", []).append(
                        value.strip()
                    )
                elif key.strip() == "DNSStubListenerExtra":
                    settings["DNSStubListenerExtra"] = []
                else:
                    settings[key.strip()] = value.strip()
    violations = []
    for key in ("LLMNR", "MulticastDNS"):
        if settings.get(key, "").lower() not in RESOLVED_OFF:
            violations.append(f"listener: systemd-resolved does not set {key}=no")
    for extra in settings.get("DNSStubListenerExtra", []):
        violations.append(
            f"listener: systemd-resolved has an extra stub listener {extra}"
        )
    return violations


def listener_violations(ss_output: str, policy: dict, *, rescue: bool = False) -> list:
    """A captured ``ss -lntupH``: every listener off loopback is stage 0's (tcp 8443, 8444), the
    kernel WireGuard port (udp 51820) or systemd-networkd's DHCP client socket; in rescue also the
    stage-0 sshd on 10.66.0.1:22."""
    rules = policy["listeners"]
    violations = []
    for line in ss_output.splitlines():
        fields = line.split()
        if len(fields) < 5 or fields[0] not in ("tcp", "udp"):
            continue
        netid, local = fields[0], fields[4]
        process = " ".join(fields[6:])
        host, _, port_text = local.rpartition(":")
        host = host.split("%", 1)[0]
        if host.startswith("127.") or host in ("[::1]", "::1"):
            continue
        port = int(port_text) if port_text.isdigit() else -1
        if port in rules[netid]:
            continue
        if (
            netid == "udp"
            and port in rules["dhcp_client_udp"]
            and "systemd-network" in process
        ):
            continue
        if rescue and netid == "tcp" and port == 22 and host == "10.66.0.1":
            continue
        violations.append(
            f"listener not on the stage-0 allowlist: {netid} {local} {process}".rstrip()
        )
    return violations


def masked(root: Path, unit: str) -> bool:
    for directory in ("etc/systemd/system", "usr/lib/systemd/system"):
        path = root / directory / unit
        if path.is_symlink() and os.readlink(path) == "/dev/null":
            return True
    return False


def unit_present(root: Path, unit: str) -> bool:
    for directory in (
        "etc/systemd/system",
        "usr/lib/systemd/system",
        "lib/systemd/system",
        "usr/local/lib/systemd/system",
    ):
        path = root / directory / unit
        if path.is_symlink() and os.readlink(path) == "/dev/null":
            continue
        if path.exists() or path.is_symlink():
            return True
    return False


UNIT_DIRECTORIES = (
    "etc/systemd/system",
    "usr/lib/systemd/system",
    "lib/systemd/system",
    "usr/local/lib/systemd/system",
)


def units_matching(root: Path, patterns) -> list:
    """Unit files (or links to one; a ``/dev/null`` mask is no unit) anywhere under the unit
    directories, ``.wants``/``.requires`` included, whose name matches one of ``patterns``.
    """
    found = set()
    for directory in UNIT_DIRECTORIES:
        top = root / directory
        if not top.is_dir() or top.is_symlink():
            continue
        for current, directories, files in os.walk(top, followlinks=False):
            for name in files + [
                d for d in directories if (Path(current) / d).is_symlink()
            ]:
                path = Path(current) / name
                if path.is_symlink() and os.readlink(path) == "/dev/null":
                    continue
                if any(fnmatch.fnmatchcase(name, pattern) for pattern in patterns):
                    found.add("/" + path.relative_to(root).as_posix())
    return sorted(found)


# The program no unit may run: blkdeactivate (it ships with dmsetup, which stage 0 keeps). Matched
# anywhere in a joined Exec*= value between non-word characters (shell forms, quotes, prefixes, paths);
# escapes, ${VAR} indirection and wrapper scripts are left to the image's behavioural check.
_EXEC_SETTING = re.compile(r"Exec[A-Za-z]*\s*=(.*)", re.DOTALL)
BLOCK_DEACTIVATING = re.compile(r"(?<![A-Za-z0-9_.-])blkdeactivate(?![A-Za-z0-9_.-])")
_COMMENTS = ("#", ";")


def unit_logical_lines(text: str) -> list:
    """A unit file's lines as systemd reads them (systemd.syntax(7), conf-parser's ``config_parse``): a
    line whose first non-blank character is ``#`` or ``;`` is a comment and is skipped, also between
    continued lines (the setting continues after it); a line ending in an unescaped backslash (an odd run
    of trailing backslashes) continues on the next line, that backslash replaced by a space. A backslash
    followed by a space, or an escaped one (``\\\\``), is no continuation."""
    lines: list = []
    pending = None
    for raw in text.splitlines():
        if raw.lstrip().startswith(_COMMENTS):
            continue
        if (len(raw) - len(raw.rstrip("\\"))) % 2:
            pending = (pending or "") + raw[:-1] + " "
            continue
        lines.append((pending or "") + raw)
        pending = None
    if pending is not None:
        lines.append(pending)
    return lines


def unit_exec_values(text: str) -> list:
    """The value of every ``Exec*=`` setting of a unit or drop-in, continuations joined."""
    values = []
    for line in unit_logical_lines(text):
        match = _EXEC_SETTING.fullmatch(line.strip())
        if match is not None:
            values.append(match.group(1))
    return values


def runs_block_deactivation(text: str) -> bool:
    return any(BLOCK_DEACTIVATING.search(value) for value in unit_exec_values(text))


def units_running(root: Path) -> list:
    """Regular unit files and drop-ins anywhere under the unit directories whose ``Exec*=`` runs
    ``blkdeactivate`` (links are not followed: the file a link names is checked where it lives).
    """
    found = set()
    for directory in UNIT_DIRECTORIES:
        top = root / directory
        if not top.is_dir() or top.is_symlink():
            continue
        for current, _directories, files in os.walk(top, followlinks=False):
            for name in files:
                path = Path(current) / name
                info = os.lstat(path)
                if not stat.S_ISREG(info.st_mode) or info.st_size > SCAN_LIMIT:
                    continue
                if runs_block_deactivation(
                    path.read_text(encoding="utf-8", errors="replace")
                ):
                    found.add("/" + path.relative_to(root).as_posix())
    return sorted(found)


def walk_files(root: Path, top: str):
    """Regular files under ``root/top`` on the root's filesystem, never following symlinks."""
    start = root / top
    if not start.is_dir() or start.is_symlink():
        return
    device = os.lstat(root).st_dev
    for current, directories, files in os.walk(start, followlinks=False):
        directories[:] = [
            d
            for d in directories
            if os.lstat(os.path.join(current, d)).st_dev == device
        ]
        for name in files:
            path = Path(current) / name
            info = os.lstat(path)
            if stat.S_ISREG(info.st_mode):
                yield path, info


def setuid_files(root: Path) -> list:
    found = []
    for top in ("usr", "bin", "sbin", "opt", "etc", "var", "root", "home", "lib"):
        for path, info in walk_files(root, top):
            if info.st_mode & stat.S_ISUID:
                found.append("/" + path.relative_to(root).as_posix())
    return sorted(set(found))


def private_keys(root: Path, tops, skip=()) -> list:
    """Files under ``tops`` carrying a private-key marker; ``skip`` (relative directories: the pinned
    virtualenvs, checked against their lock instead) is not scanned."""
    found = []
    skipped = tuple(root / directory for directory in skip)
    for top in tops:
        for path, info in walk_files(root, top):
            if any(path == base or base in path.parents for base in skipped):
                continue
            if info.st_size > SCAN_LIMIT:
                continue
            try:
                head = path.read_bytes()
            except OSError:
                continue
            if any(marker in head for marker in PRIVATE_KEY_MARKERS):
                found.append("/" + path.relative_to(root).as_posix())
    return found


# --- the pinned virtualenv (the guest venv) -----------------------------------------------------------

# The files the venv module writes (3.13 adds .gitignore); not from any wheel, so they are scanned for
# key markers like every other operational location.
VENV_SKELETON = frozenset(
    {
        ".gitignore",
        "pyvenv.cfg",
        "bin/activate",
        "bin/activate.csh",
        "bin/activate.fish",
        "bin/Activate.ps1",
    }
)
# Links the venv module creates: the interpreter names and lib64 -> lib.
VENV_LINKS = ("bin/python", "bin/python3", "bin/python3.", "lib64")


def canonical_name(name: str) -> str:
    """A distribution name as PEP 503 normalises it."""
    return re.sub(r"[-_.]+", "-", name).lower()


def lock_distributions(text: str) -> dict:
    """``{canonical name: (version, conditional)}`` of a rendered ``pip --require-hashes`` lock
    (``name==version[; marker]``). A conditional entry (an environment marker, e.g. ``sys_platform ==
    "win32"``) may be absent; installed, it must be the locked version."""
    pinned = {}
    for line in text.splitlines():
        match = re.match(
            r"^([A-Za-z0-9][A-Za-z0-9._-]*)==([^\s;\\]+)\s*(;)?", line.strip()
        )
        if match:
            pinned[canonical_name(match.group(1))] = (
                match.group(2),
                match.group(3) is not None,
            )
    return pinned


def _metadata(dist_info: Path) -> tuple:
    name = version = None
    for line in (
        (dist_info / "METADATA")
        .read_text(encoding="utf-8", errors="replace")
        .splitlines()
    ):
        if not line.strip():
            break
        key, _, value = line.partition(":")
        if key == "Name":
            name = value.strip()
        elif key == "Version":
            version = value.strip()
    return name, version


def _record_digest(path: Path) -> str:
    digest = hashlib.sha256(path.read_bytes()).digest()
    return "sha256=" + base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def _venv_link(relative: str) -> bool:
    return relative == "lib64" or (
        relative.startswith(VENV_LINKS[:3]) and "/" not in relative[4:]
    )


def pinned_venv_violations(root: Path, spec: dict) -> list:
    """The venv at ``spec["path"]`` is exactly the install of the lock at ``spec["lock"]``: the same
    distributions at the same versions (plus ``bootstrap`` ones, the venv's own pip), every file named
    by a RECORD (sha256 matching where RECORD gives one), a venv skeleton file or link, or one of
    ``site_files`` with its sha256; nothing else."""
    venv = root / spec["path"]
    label = "/" + spec["path"]
    if not venv.is_dir() or venv.is_symlink():
        return [f"pinned venv {label} is absent"]
    lock_path = root / spec["lock"]
    if not lock_path.is_file():
        return [f"pinned venv {label}: its lock /{spec['lock']} is absent"]
    pinned = lock_distributions(lock_path.read_text(encoding="utf-8"))
    sites = sorted(venv.glob("lib/python3.*/site-packages"))
    if len(sites) != 1:
        return [f"pinned venv {label} has no single site-packages"]
    site = sites[0]
    violations = []
    installed = {}
    covered = set()
    for dist_info in sorted(site.glob("*.dist-info")):
        name, version = _metadata(dist_info)
        if name is None or version is None:
            violations.append(
                f"pinned venv {label}: {dist_info.name} names no distribution"
            )
            continue
        installed[canonical_name(name)] = version
        record = dist_info / "RECORD"
        if not record.is_file():
            violations.append(f"pinned venv {label}: {dist_info.name} has no RECORD")
            continue
        for row in csv.reader(io.StringIO(record.read_text(encoding="utf-8"))):
            if not row or not row[0]:
                continue
            path = Path(os.path.normpath(site / row[0]))
            if venv not in path.parents:
                violations.append(
                    f"pinned venv {label}: {dist_info.name}/RECORD names a path outside it: {row[0]}"
                )
                continue
            covered.add(path)
            expected = row[1] if len(row) > 1 else ""
            if not expected:
                continue
            if not path.is_file() or path.is_symlink():
                violations.append(
                    f"pinned venv {label}: {path.relative_to(root).as_posix()} is listed but absent"
                )
            elif _record_digest(path) != expected:
                violations.append(
                    f"pinned venv {label}: /{path.relative_to(root).as_posix()} differs from its RECORD"
                )
    bootstrap = {canonical_name(name) for name in spec.get("bootstrap", [])}
    for name, (version, conditional) in sorted(pinned.items()):
        if conditional and name not in installed:
            continue
        if installed.get(name) != version:
            violations.append(
                f"pinned venv {label}: {name}=={version} of the lock is not installed"
                + (f" (found {installed[name]})" if name in installed else "")
            )
    for name in sorted(set(installed) - set(pinned) - bootstrap):
        violations.append(
            f"pinned venv {label}: {name} {installed[name]} is not in the lock"
        )
    site_files = {
        (site / relative): digest
        for relative, digest in spec.get("site_files", {}).items()
    }
    for current, directories, files in os.walk(venv, followlinks=False):
        for name in sorted(
            files + [d for d in directories if os.path.islink(os.path.join(current, d))]
        ):
            path = Path(current) / name
            relative = path.relative_to(venv).as_posix()
            if path in covered:
                continue
            if path.is_symlink() and _venv_link(relative):
                continue
            if relative in VENV_SKELETON and path.is_file() and not path.is_symlink():
                if any(marker in path.read_bytes() for marker in PRIVATE_KEY_MARKERS):
                    violations.append(
                        f"private key in the image root: /{path.relative_to(root).as_posix()}"
                    )
                continue
            if path in site_files and path.is_file() and not path.is_symlink():
                if hashlib.sha256(path.read_bytes()).hexdigest() != site_files[path]:
                    violations.append(
                        f"pinned venv {label}: /{path.relative_to(root).as_posix()} is not the expected file"
                    )
                continue
            violations.append(
                f"pinned venv {label}: /{path.relative_to(root).as_posix()} is not part of the locked install"
            )
    return violations


def sudoers_entries(root: Path) -> list:
    etc = root / "etc"
    if not etc.is_dir():
        return []
    return sorted("/etc/" + path.name for path in etc.glob("sudoers*"))


def authorized_keys_files(root: Path) -> list:
    found = []
    for top in ("root", "home", "etc", "var", "opt"):
        for path, _info in walk_files(root, top):
            if path.name in ("authorized_keys", "authorized_keys2"):
                found.append("/" + path.relative_to(root).as_posix())
    return found


def module_names(root: Path, release: str) -> set:
    names = set()
    base = root / "usr/lib/modules" / release
    for index in ("modules.dep", "modules.builtin"):
        path = base / index
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            entry = line.split(":", 1)[0].strip()
            if not entry:
                continue
            name = entry.rsplit("/", 1)[-1]
            for suffix in (".ko.zst", ".ko.xz", ".ko.gz", ".ko"):
                if name.endswith(suffix):
                    name = name[: -len(suffix)]
                    break
            names.add(name.replace("-", "_"))
    return names


def power_key_violations(root: Path, units) -> list:
    """The ACPI power button reaches ``poweroff`` through logind (its default HandlePowerKey)."""
    violations = []
    for unit in units:
        if masked(root, unit) or not unit_present(root, unit):
            violations.append(f"power key: {unit} is masked or absent")
    if not any(
        (root / directory / "70-power-switch.rules").is_file()
        for directory in ("usr/lib/udev/rules.d", "lib/udev/rules.d")
    ):
        violations.append("power key: the power-switch udev rule is absent")
    configs = []
    for directory in ("etc/systemd", "usr/lib/systemd", "usr/local/lib/systemd"):
        base = root / directory
        configs.append(base / "logind.conf")
        configs.extend(sorted((base / "logind.conf.d").glob("*.conf")))
    for path in configs:
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            key, _, value = line.strip().partition("=")
            if key.strip() == "HandlePowerKey" and value.strip() != "poweroff":
                violations.append(
                    f"power key: {path.relative_to(root)} sets HandlePowerKey={value.strip()}"
                )
    return violations


def check(root: Path, policy: dict, enabled: list, systemd=None) -> list:
    violations = []
    if systemd is not None:
        violations.extend(start_set_violations(root, policy, systemd)[0])
    violations.extend(resolved_violations(root))
    for unit in sorted(set(enabled)):
        if not allowed(unit, policy):
            violations.append(f"enabled unit not on the stage-0 allowlist: {unit}")
    for unit in policy.get("required_enabled", []):
        if unit not in enabled:
            violations.append(f"required unit is not enabled: {unit}")
    for unit in policy["required_masked"]:
        if not masked(root, unit):
            violations.append(f"unit is not masked: {unit}")
    for unit in policy["absent_units"]:
        if unit_present(root, unit):
            violations.append(f"unit must be absent: {unit}")
    for path in sorted(
        set(units_matching(root, policy["absent_unit_patterns"]))
        | set(units_running(root))
    ):
        violations.append(f"block-deactivating unit in the image: {path}")
    for path in sudoers_entries(root):
        violations.append(f"sudoers entry in the image: {path}")
    for path in authorized_keys_files(root):
        violations.append(f"authorized_keys file in the image: {path}")
    venvs = policy.get("pinned_venvs", [])
    for spec in venvs:
        violations.extend(pinned_venv_violations(root, spec))
    for path in private_keys(
        root, policy["secret_scan_dirs"], skip=[spec["path"] for spec in venvs]
    ):
        violations.append(f"private key in the image root: {path}")
    for path in setuid_files(root):
        if path not in policy["setuid_allowlist"]:
            violations.append(f"setuid file not on the base allowlist: {path}")
    modules = module_names(root, policy["kernel_release"])
    for module in policy["kernel_modules"]:
        if module.replace("-", "_") not in modules:
            violations.append(
                f"kernel module missing from {policy['kernel_release']}: {module}"
            )
    violations.extend(power_key_violations(root, policy.get("power_key_units", [])))
    for path in policy["required_files"]:
        if not (root / path.lstrip("/")).is_file():
            violations.append(f"required stage-0 file missing: {path}")
    return violations


def mask_unlisted(root: Path, policy: dict, systemd, run=subprocess.run) -> list:
    """Deny by default: mask every start-set unit the allowlist and the base set do not name (a template
    instance by its template), then reload so the assertion sees the masks (build guest only).
    """
    _violations, unlisted = start_set_violations(root, policy, systemd)
    masked_units = sorted(
        {
            (f"{u.partition('@')[0]}@{u[u.rfind('.'):]}" if "@" in u else u)
            for u in unlisted
        }
    )
    for unit in masked_units:
        run(
            ["systemctl", "mask", "--no-reload", unit],
            check=True,
            capture_output=True,
        )
    if masked_units:
        run(["systemctl", "daemon-reload"], check=True, capture_output=True)
    return masked_units


def disable_unlisted(policy: dict, enabled: list, run=subprocess.run) -> list:
    """Deny by default: disable every enabled unit the allowlist does not name (build guest only)."""
    disabled = [unit for unit in sorted(set(enabled)) if not allowed(unit, policy)]
    for unit in disabled:
        run(
            ["systemctl", "disable", "--no-reload", unit],
            check=True,
            capture_output=True,
        )
    return disabled


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path("/"))
    parser.add_argument("--enabled-file", type=Path)
    parser.add_argument("--units-file", type=Path)
    parser.add_argument("--listeners", type=Path)
    parser.add_argument("--rescue", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--disable-unlisted", action="store_true")
    mode.add_argument("--mask-unlisted", action="store_true")
    args = parser.parse_args(argv)
    policy = json.loads(args.policy.read_text(encoding="utf-8"))
    if args.listeners is not None:
        violations = listener_violations(
            args.listeners.read_text(encoding="utf-8"), policy, rescue=args.rescue
        )
        for line in violations:
            print(f"owner-vm-stage0 allowlist: {line}", file=sys.stderr)
        return 1 if violations else 0
    systemd = (
        OfflineSystemd(json.loads(args.units_file.read_text(encoding="utf-8")))
        if args.units_file is not None
        else (Systemd() if args.enabled_file is None else None)
    )
    if args.mask_unlisted:
        if systemd is None:
            parser.error(
                "--mask-unlisted needs the build guest's systemd or --units-file"
            )
        for unit in mask_unlisted(args.root, policy, systemd):
            print(f"owner-vm-stage0 allowlist: masked {unit}")
        return 0
    if args.enabled_file is not None:
        enabled = [
            line.strip()
            for line in args.enabled_file.read_text().splitlines()
            if line.strip()
        ]
    else:
        enabled = enabled_units_from_systemctl()
    if args.disable_unlisted:
        for unit in disable_unlisted(policy, enabled):
            print(f"owner-vm-stage0 allowlist: disabled {unit}")
        return 0
    violations = check(args.root, policy, enabled, systemd)
    for line in violations:
        print(f"owner-vm-stage0 allowlist: {line}", file=sys.stderr)
    if violations:
        return 1
    print(f"owner-vm-stage0 allowlist: {len(enabled)} enabled units, all allowed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
