"""The TDX ACPI dump image builds only QEMU source whose bytes it has checked.

The QEMU source it fetches by version builds the tables of the predicted RTMR0, and a version names
a publication, not its bytes, so the image pins the three source package files of every version by
sha256 and checks them before ``dpkg-source -x``. The two ``RUN`` steps run under ``sh`` with stub
fetch and unpack tools.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
MEASURE = ROOT / "guest-tools/tdx-measure"
DOCKERFILE = MEASURE / "Dockerfile.qemu-acpi-dump"
ACPI_RS = MEASURE / "src/acpi.rs"
GUEST = ROOT / "host-tools/scripts/chutes/guest"
PREDICTOR = ROOT / "guest-tools/scripts/tdx-predict-measurements.py"
ROW_RE = re.compile(r"'(ppa|main) (\S+) ([0-9a-f]{64}) (\S+)'")
VERSION = "1:10.2.1+ds-1ubuntu4"
PPA_VERSION = "1:9.2.1+ds-1ubuntu4+tdx2.0~ppa2"
# Instruction-text digests (the lines docker build runs, comment lines dropped) of the Dockerfile
# with its unpinned fetch, and of the same text without its two pci-testdev surrogate steps, which
# the pci-bar-stub step replaces.
UNPINNED_INSTRUCTIONS_SHA256 = (
    "d55905de08d61504ecf13b4265f6f1ce1ebc044bacb4fdc2a366b23ca0186188"
)
UNPINNED_WITHOUT_SURROGATES_SHA256 = (
    "f0b68be93fe3eb8d2f27a4371e347f7b9d39b1bf6b4127ee8ad57efb5bf1f9aa"
)
STAND_IN_STEP = (
    "COPY pci-bar-stub.c /pci-bar-stub.c\n"
    "RUN if [ \"$(awk -F. '{ print $1 * 1000 + $2 }' /qemu-source/VERSION)\" -ge 10001 ]; then \\\n"
    "        install -m 0644 -o qemu-user -g qemu-user /pci-bar-stub.c "
    "/qemu-source/hw/misc/pci-bar-stub.c && \\\n"
    "        printf \"\\nsystem_ss.add(files('pci-bar-stub.c'))\\n\" >> "
    "/qemu-source/hw/misc/meson.build; \\\n"
    "    fi\n"
)
UNPINNED_FETCH = (
    'RUN if [ "$QEMU_SOURCE" = "ppa" ]; then \\\n'
    "        pull-ppa-source --ppa ppa:kobuk-team/tdx-release qemu ${QEMU_VERSION}; \\\n"
    '    elif [ "$QEMU_SOURCE" = "main" ]; then \\\n'
    "        pull-lp-source qemu ${QEMU_VERSION}; \\\n"
)

sys.path.insert(0, str(ROOT / "host-tools/scripts"))
from chutes.guest import tdx_profiles  # noqa: E402


def _run_steps() -> list[str]:
    """Every ``RUN`` instruction as the command ``docker build`` hands ``sh -c``."""
    text = DOCKERFILE.read_text(encoding="utf-8")
    return [
        match.group(1).replace("\\\n", "")
        for match in re.finditer(r"^RUN ((?:.*\\\n)*.*)$", text, re.M)
    ]


def _pins_step() -> str:
    (step,) = [step for step in _run_steps() if step.rstrip().endswith("> source-pins")]
    return step


def _fetch_step() -> str:
    (step,) = [step for step in _run_steps() if "pull-lp-source" in step]
    return step


def _rows() -> dict[tuple[str, str], dict[str, str]]:
    """``{(mode, package version): {file: sha256}}`` of the committed pins."""
    rows: dict[tuple[str, str], dict[str, str]] = {}
    for mode, version, digest, name in ROW_RE.findall(_pins_step()):
        files = rows.setdefault((mode, version), {})
        assert name not in files, (mode, version, name)
        files[name] = digest
    return rows


def _default_packages() -> dict[str, tuple[str, str]]:
    """``{distribution: (mode, default package version)}`` of ``acpi.rs``'s ``qemu_pkg_for``."""
    source = ACPI_RS.read_text(encoding="utf-8")
    start = source.index("fn qemu_pkg_for<'a>(")
    body = source[start : source.index("\n}\n", start)]
    return {
        distribution: (mode, version)
        for distribution, mode, version in re.findall(
            r'"(ubuntu:[0-9.]+)" => \(\s*"(ppa|main)",\s*"([^"]+)",', body
        )
    }


# --- the committed pins ------------------------------------------------------------------------


def test_every_pinned_version_names_its_three_source_package_files():
    rows = _rows()
    assert rows
    for (_mode, version), files in rows.items():
        package = "qemu_" + version.split(":", 1)[-1]
        upstream = package.rsplit("-", 1)[0]
        assert sorted(files) == sorted(
            [f"{package}.dsc", f"{package}.debian.tar.xz", f"{upstream}.orig.tar.xz"]
        ), version
    # The pins are the only rows of the step, and nothing else writes the pin file.
    assert len(ROW_RE.findall(_pins_step())) == 3 * len(rows)
    assert DOCKERFILE.read_text(encoding="utf-8").count("> source-pins") == 1


def test_every_version_the_tool_and_the_launch_contracts_build_is_pinned():
    defaults = _default_packages()
    assert set(defaults) == {
        "ubuntu:24.04",
        "ubuntu:25.04",
        "ubuntu:25.10",
        "ubuntu:26.04",
    }
    wanted = set(defaults.values())
    # tdx-predict-measurements.py hands --create-acpi-tables each contract's release and QEMU
    # package version, or the source package it dumps that version from; the mode is the one
    # acpi.rs gives that release.
    (table,) = re.findall(
        r"^DUMP_SOURCE_PACKAGES = (\{.*?^\})", PREDICTOR.read_text(), re.M | re.S
    )
    sources = ast.literal_eval(table)
    for release in tdx_profiles.HOST_RELEASE_CONTRACT_PATHS:
        contract = tdx_profiles.load_tdx_launch_contract_for_release(release)
        version = contract.qemu_package_version
        wanted.add((defaults[f"ubuntu:{release}"][0], sources.get(version, version)))
    gpu = json.loads((GUEST / "gpu-tdx-launch-profiles.json").read_text())
    for profile in gpu["profiles"]:
        qemu = profile["qemu"]
        wanted.add((defaults[qemu["distribution"]][0], qemu["package_version"]))
    assert ("main", VERSION) in wanted and ("ppa", PPA_VERSION) in wanted
    assert sorted(wanted - set(_rows())) == []


def test_the_dockerfile_differs_from_its_unpinned_form_only_in_the_fetch_and_the_stand_in():
    # The hook, the configure line and the build are the unpinned form's: with the unpinned fetch
    # put back and the stand-in step taken out, the instruction text hashes to
    # UNPINNED_WITHOUT_SURROGATES_SHA256.
    text = DOCKERFILE.read_text(encoding="utf-8")
    note = (
        '# "ppa" and "main" build a QEMU_VERSION whose source package files are pinned below, or '
        "any other\n# QEMU_VERSION given with QEMU_DSC_SHA256, the sha256 of its .dsc file.\n"
    )
    assert text.count(note) == 1
    assert text.count("ARG QEMU_DSC_SHA256=\n") == 1
    assert text.count(STAND_IN_STEP) == 1
    assert "pci-testdev" not in text
    start = text.index("# The three Launchpad source package files")
    end = text.index('    elif [ "$QEMU_SOURCE" = "url" ]; then \\\n')
    unpinned = (
        (text[:start] + UNPINNED_FETCH + text[end:])
        .replace(note, "")
        .replace("ARG QEMU_DSC_SHA256=\n", "")
        .replace(STAND_IN_STEP, "")
    )
    instructions = "".join(
        line + "\n"
        for line in unpinned.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    )
    assert (
        hashlib.sha256(instructions.encode("utf-8")).hexdigest()
        == UNPINNED_WITHOUT_SURROGATES_SHA256
    )


def test_the_fetch_never_unpacks_before_the_check():
    step = _fetch_step()
    # Neither fetch tool unpacks: the only unpack is dpkg-source on the checked .dsc.
    assert re.findall(r"pull-(?:ppa|lp)-source (\S+)", step) == ["--download-only"] * 2
    download = step.index("pull-lp-source --download-only")
    check = step.index("sha256sum --check --strict SHA256SUMS")
    unpack = step.index("dpkg-source -x")
    assert download < check < unpack
    assert step.count("dpkg-source") == 1
    # The tarball mode keeps its own check.
    assert 'echo "${QEMU_SHA256}  /qemu-src.tar" | sha256sum -c -' in step


# --- the two steps, run as docker build runs them ----------------------------------------------

_FETCH_STUB = """#!/bin/sh
printf '%s %s\\n' "$(basename "$0")" "$*" >> "$STUB_LOG"
cp "$STUB_ARCHIVE"/* .
"""
_UNPACK_STUB = """#!/bin/sh
printf 'dpkg-source %s\\n' "$*" >> "$STUB_LOG"
"""


def _files(mode: str, version: str) -> dict[str, bytes]:
    """Stand-in bytes for the three files of a pinned version (never the real 40 MB ones)."""
    return {name: f"{mode} {name}\n".encode() for name in _rows()[(mode, version)]}


def _pins_for(mode: str, version: str, files: dict[str, bytes]) -> str:
    """The pins step with the rows of one version re-pointed at ``files``' digests."""
    step = _pins_step()
    for name, digest in _rows()[(mode, version)].items():
        old = f"'{mode} {version} {digest} {name}'"
        assert step.count(old) == 1
        new = f"'{mode} {version} {hashlib.sha256(files[name]).hexdigest()} {name}'"
        step = step.replace(old, new)
    return step


def _build(
    tmp_path: Path,
    mode: str,
    version: str,
    pins: str,
    served: dict[str, bytes],
    dsc_sha256: str = "",
):
    """Run the pins step and the fetch step in an empty directory; Launchpad serves ``served``."""
    work, archive, tools = (tmp_path / name for name in ("work", "archive", "bin"))
    for directory in (work, archive, tools):
        directory.mkdir()
    for name, payload in served.items():
        (archive / name).write_bytes(payload)
    for tool, body in (
        ("pull-lp-source", _FETCH_STUB),
        ("pull-ppa-source", _FETCH_STUB),
        ("dpkg-source", _UNPACK_STUB),
    ):
        (tools / tool).write_text(body)
        (tools / tool).chmod(0o755)
    log = tmp_path / "calls.log"
    log.write_text("")
    environment = {
        "PATH": f"{tools}{os.pathsep}{os.environ['PATH']}",
        "QEMU_SOURCE": mode,
        "QEMU_VERSION": version,
        "QEMU_DSC_SHA256": dsc_sha256,
        "STUB_LOG": str(log),
        "STUB_ARCHIVE": str(archive),
    }
    result = None
    for step in (pins, _fetch_step()):
        result = subprocess.run(
            ["sh", "-c", step],
            cwd=work,
            env=environment,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if result.returncode != 0:
            break
    return result, log.read_text().splitlines()


@pytest.mark.parametrize(
    "mode,version,fetch",
    [
        ("main", VERSION, f"pull-lp-source --download-only qemu {VERSION}"),
        (
            "ppa",
            PPA_VERSION,
            "pull-ppa-source --download-only --ppa ppa:kobuk-team/tdx-release qemu "
            + PPA_VERSION,
        ),
    ],
)
def test_matching_files_are_checked_and_then_unpacked(tmp_path, mode, version, fetch):
    files = _files(mode, version)
    result, calls = _build(
        tmp_path, mode, version, _pins_for(mode, version, files), files
    )
    assert result.returncode == 0, result.stderr
    (dsc,) = [name for name in files if name.endswith(".dsc")]
    assert calls == [fetch, f"dpkg-source -x {dsc}"]
    assert all(f"{name}: OK" in result.stdout for name in files)


@pytest.mark.parametrize("changed", [".dsc", ".orig.tar.xz", ".debian.tar.xz", None])
def test_a_file_that_differs_from_its_pin_is_never_unpacked(tmp_path, changed):
    files = _files("main", VERSION)
    pins = _pins_for("main", VERSION, files)
    served = dict(files)
    (name,) = [name for name in files if name.endswith(changed or ".dsc")]
    if changed is None:
        del served[name]  # the fetch delivered two files of three
    else:
        served[name] += b"\0"
    result, calls = _build(tmp_path, "main", VERSION, pins, served)
    assert result.returncode != 0
    assert calls == [f"pull-lp-source --download-only qemu {VERSION}"]
    assert f"{name}: FAILED" in result.stdout


def test_the_committed_pins_refuse_other_bytes_under_a_pinned_name(tmp_path):
    # The Dockerfile as committed: stand-in files carry the pinned names, not the pinned bytes.
    result, calls = _build(
        tmp_path, "main", VERSION, _pins_step(), _files("main", VERSION)
    )
    assert result.returncode != 0
    assert calls == [f"pull-lp-source --download-only qemu {VERSION}"]


@pytest.mark.parametrize(
    "mode,version",
    [
        ("main", "1:10.2.1+ds-1ubuntu5"),  # an explicit version nobody pinned
        ("main", ""),  # the archive's current pick
        ("ppa", VERSION),  # a pinned version of the other mode
        ("main", PPA_VERSION),
    ],
)
def test_a_version_without_pins_fetches_nothing(tmp_path, mode, version):
    result, calls = _build(tmp_path, mode, version, _pins_step(), {"stray": b"x"})
    assert result.returncode != 0
    assert calls == []
    assert f"QEMU_SOURCE={mode} has no source pins for QEMU_VERSION={version}" in (
        result.stdout
    )


# --- a version without pins, given the sha256 of its .dsc (QEMU_DSC_SHA256) --------------------

UNPINNED_VERSION = "1:10.2.1+ds-1ubuntu3.1"
UNPINNED_DSC = "qemu_10.2.1+ds-1ubuntu3.1.dsc"


def _unpinned_files() -> dict[str, bytes]:
    """A .dsc whose Checksums-Sha256 lists the two other files, and those two files."""
    listed = {
        "qemu_10.2.1+ds.orig.tar.xz": b"orig\n",
        "qemu_10.2.1+ds-1ubuntu3.1.debian.tar.xz": b"debian\n",
    }
    dsc = [
        "Format: 3.0 (quilt)",
        "Source: qemu",
        f"Version: {UNPINNED_VERSION}",
        "Checksums-Sha256:",
        *(
            f" {hashlib.sha256(payload).hexdigest()} {len(payload)} {name}"
            for name, payload in listed.items()
        ),
        "Files:",
        *(f" {'0' * 32} {len(payload)} {name}" for name, payload in listed.items()),
    ]
    return {UNPINNED_DSC: ("\n".join(dsc) + "\n").encode(), **listed}


def test_a_dsc_digest_checks_the_dsc_and_the_files_it_lists_before_unpacking(tmp_path):
    files = _unpinned_files()
    digest = hashlib.sha256(files[UNPINNED_DSC]).hexdigest()
    result, calls = _build(
        tmp_path, "main", UNPINNED_VERSION, _pins_step(), files, dsc_sha256=digest
    )
    assert result.returncode == 0, result.stderr
    assert calls == [
        f"pull-lp-source --download-only qemu {UNPINNED_VERSION}",
        f"dpkg-source -x {UNPINNED_DSC}",
    ]
    assert all(f"{name}: OK" in result.stdout for name in files)


@pytest.mark.parametrize("changed", [".dsc", ".orig.tar.xz", ".debian.tar.xz"])
def test_a_dsc_digest_refuses_other_bytes_before_unpacking(tmp_path, changed):
    files = _unpinned_files()
    digest = hashlib.sha256(files[UNPINNED_DSC]).hexdigest()
    (name,) = [name for name in files if name.endswith(changed)]
    files[name] += b"\0"
    result, calls = _build(
        tmp_path, "main", UNPINNED_VERSION, _pins_step(), files, dsc_sha256=digest
    )
    assert result.returncode != 0
    assert calls == [f"pull-lp-source --download-only qemu {UNPINNED_VERSION}"]
    assert f"{name}: FAILED" in result.stdout
