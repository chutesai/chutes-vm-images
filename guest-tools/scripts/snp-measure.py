#!/usr/bin/env python3
"""snp-measure.py - compute the expected AMD SEV-SNP launch measurement for a size class, offline.

Wraps `sev-snp-measure`: the launch measurement is the SHA-384 digest over OVMF and the per-vCPU
VMSA (and, under direct-kernel boot with kernel-hashes, the kernel, initrd and command line carrying
the dm-verity root hash). It is deterministic for fixed inputs, so a size-class matrix can be
precomputed offline and pinned.

Usage:
  snp-measure.py --ovmf OVMF.amdsev.fd --vcpus 4 --vcpu-type EPYC-v4
  snp-measure.py --ovmf OVMF.amdsev.fd --vcpus 4 8 16 --vcpu-type EPYC-v4   # size-class matrix
  snp-measure.py --ovmf OVMF.amdsev.fd --vcpus 4 --kernel vmlinuz --initrd initrd.img \
      --append "root=/dev/vda1 verity.roothash=<hex> ..."                   # verity-bound
  snp-measure.py tool-lock --tool /venv/bin/sev-snp-measure --wheel-sha256 <hex>   # record the lock

The tool lock (``chutes.snp-measure-tool-lock.v1``) pins the executable (``binary_sha256``), its
version and, for a pip console script, the installed distribution (``distribution_sha256``, over the
files RECORD lists). ``tool-lock`` prints the lock of an installed tool.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import shutil
import subprocess  # nosec B404 - invokes the trusted sev-snp-measure tool with fixed args
import sys

_MEASUREMENT_HEX_LEN = 96  # 48 bytes (SHA-384) as hex
TOOL_LOCK_SCHEMA = "chutes.snp-measure-tool-lock.v1"
TOOL_DISTRIBUTION = "sev-snp-measure"
_LOCK_KEYS = {"schema", "version", "tool_version", "wheel_sha256", "binary_sha256"}
DISTRIBUTION_KEY = "distribution_sha256"
# What the installer writes into the dist-info directory: not the wheel's files.
_INSTALLER_FILES = ("INSTALLER", "REQUESTED", "RECORD", "direct_url.json")
_PYTHON_RE = re.compile(r"(python|pypy)[0-9.]*")
# The second line of the launcher form for an interpreter path too long or too odd for a #! line:
# /bin/sh re-executes the script under the quoted interpreter.
_SH_EXEC = "'''exec' "
RERECORD = (
    "re-record the lock on a reviewed install with `snp-measure.py tool-lock --tool "
    "<sev-snp-measure> --wheel-sha256 <sha256 of the installed wheel>` and commit its output"
)
# Run by the launcher's interpreter: each file of the distribution's RECORD with the sha256 RECORD
# holds for it and the sha256 of the installed bytes (null when there is none).
_RECORD_PROBE = """
import base64, hashlib, importlib.metadata, json, sys
dist = importlib.metadata.distribution(sys.argv[1])
if dist.files is None:
    sys.exit("the distribution has no RECORD")
rows = []
for item in dist.files:
    recorded = actual = None
    if item.hash is not None and item.hash.mode == "sha256":
        value = item.hash.value
        recorded = base64.urlsafe_b64decode(value + "=" * (-len(value) % 4)).hex()
    try:
        with open(str(item.locate()), "rb") as handle:
            actual = hashlib.sha256(handle.read()).hexdigest()
    except OSError:
        pass
    rows.append([item.as_posix(), recorded, actual])
print(json.dumps({"version": dist.version, "files": rows}))
"""


def _launcher_interpreter(binary: Path) -> list[str] | None:
    """The interpreter command of a Python console script, read from its ``#!`` line; ``None`` for
    any other executable (its own bytes are then the tool)."""

    with binary.open("rb") as handle:
        head = handle.read(4096)
    if not head.startswith(b"#!"):
        return None
    lines = head.decode("utf-8", errors="replace").splitlines()
    try:
        command = shlex.split(lines[0][2:])
        if len(lines) > 1 and lines[1].startswith(_SH_EXEC):
            command = shlex.split(lines[1][len(_SH_EXEC) :])[:1]
    except ValueError:
        return None
    if not any(_PYTHON_RE.fullmatch(os.path.basename(token)) for token in command):
        return None
    return command


def tool_distribution_sha256(binary: Path) -> str | None:
    """The digest of the installed ``sev-snp-measure`` distribution a console script runs; ``None``
    when ``binary`` is not a Python console script.

    pip's launcher has the same bytes for every package version, so it does not identify the code.
    The digest is the sha256 of the canonical JSON ``{"files": [[path, sha256], ...], "name",
    "version"}`` over the files RECORD lists (each installed digest must equal RECORD's), without the
    launcher, bytecode and the installer's dist-info files (``_INSTALLER_FILES``), so it does not
    depend on the venv path. The launcher's ``#!`` interpreter reports the files.
    """

    command = _launcher_interpreter(binary)
    if command is None:
        return None
    # The launcher runs with its own directory first on the import path; so does the probe.
    probe = subprocess.run(  # nosec B603 - the launcher's own interpreter, fixed code
        [*command, "-c", _RECORD_PROBE, TOOL_DISTRIBUTION],
        cwd=binary.parent,
        capture_output=True,
        text=True,
    )
    if probe.returncode != 0:
        reason = (probe.stderr.strip().splitlines() or ["no output"])[-1]
        raise RuntimeError(
            f"{binary} is a Python console script, but its interpreter reports no installed "
            f"{TOOL_DISTRIBUTION} distribution with a RECORD ({reason}); the tool lock cannot "
            "cover the code it runs"
        )
    report = json.loads(probe.stdout)
    files = []
    for path, recorded, actual in report["files"]:
        pure = PurePosixPath(path)
        if (
            pure.is_absolute()
            or ".." in pure.parts
            or pure.suffix == ".pyc"
            or (
                len(pure.parts) == 2
                and pure.parts[0].endswith(".dist-info")
                and pure.name in _INSTALLER_FILES
            )
        ):
            continue
        if recorded is None or actual != recorded:
            raise RuntimeError(
                f"installed {TOOL_DISTRIBUTION} file {path} is not the one its distribution's "
                "RECORD lists (changed after installation, missing, or without a sha256 "
                "there); reinstall the pinned wheel"
            )
        files.append([path, actual])
    if not files:
        raise RuntimeError(f"the installed {TOOL_DISTRIBUTION} RECORD lists no file")
    canonical = json.dumps(
        {
            "name": TOOL_DISTRIBUTION,
            "version": report["version"],
            "files": sorted(files),
        },
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    )
    return hashlib.sha256(canonical.encode("ascii")).hexdigest()


def _file_sha256(path: str) -> str:
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def compute_measurement(
    *,
    ovmf: str,
    vcpus: int,
    vcpu_type: str,
    vmm_type: str = "QEMU",
    kernel: str | None = None,
    initrd: str | None = None,
    append: str | None = None,
    tool: str | None = None,
    tool_lock: str | None = None,
) -> str:
    """Return the uppercased 96-hex SEV-SNP launch measurement for the given size class."""
    binary = shutil.which(tool or "sev-snp-measure")
    if not binary:
        raise RuntimeError(
            "sev-snp-measure not found on PATH; install it (pip install sev-snp-measure) "
            "or pass --tool /path/to/sev-snp-measure"
        )
    lock_path = (
        Path(tool_lock)
        if tool_lock
        else Path(__file__).resolve().parents[1]
        / "requirements/sev-snp-measure.lock.json"
    )
    lock = json.loads(lock_path.read_bytes())
    if (
        set(lock) - {DISTRIBUTION_KEY} != _LOCK_KEYS
        or lock["schema"] != TOOL_LOCK_SCHEMA
        or lock["version"] != 1
    ):
        raise RuntimeError(
            "sev-snp-measure exact wheel/version lock is not declared; qualification required"
        )
    if any(
        re.fullmatch(r"[0-9a-f]{64}", str(lock[key])) is None
        for key in ("wheel_sha256", "binary_sha256", DISTRIBUTION_KEY)
        if key in lock
    ):
        raise RuntimeError("SNP tool lock digests are invalid")
    if _file_sha256(binary) != lock["binary_sha256"]:
        raise RuntimeError("sev-snp-measure executable differs from pinned tool")
    # A pip launcher does not identify the package version: the lock must also match its distribution.
    distribution = tool_distribution_sha256(Path(binary))
    pinned = lock.get(DISTRIBUTION_KEY)
    if distribution != pinned:
        if distribution is None:
            problem = (
                f"the SNP tool lock pins a distribution, but {binary} is not a Python console "
                "script"
            )
        elif pinned is None:
            problem = (
                f"the SNP tool lock pins only the launcher {binary}, not the installed "
                f"{TOOL_DISTRIBUTION} distribution it runs ({DISTRIBUTION_KEY} {distribution})"
            )
        else:
            problem = (
                f"the installed {TOOL_DISTRIBUTION} distribution differs from the pinned tool "
                f"(installed {distribution}, lock {pinned}): reinstall the pinned wheel, or for "
                "a reviewed change of tool"
            )
        raise RuntimeError(f"{problem}; {RERECORD}")
    actual_version = subprocess.check_output([binary, "--version"], text=True).strip()
    if actual_version != lock["tool_version"]:
        raise RuntimeError("sev-snp-measure version differs from pinned tool")
    cmd = [
        binary,
        "--mode",
        "snp",
        "--vcpus",
        str(vcpus),
        "--vcpu-type",
        vcpu_type,
        "--vmm-type",
        vmm_type,
        "--ovmf",
        ovmf,
        "--output-format",
        "hex",
    ]
    if kernel:
        # kernel-hashes folds the kernel, initrd and command line (with the verity root hash) into
        # the measurement.
        cmd += ["--kernel", kernel]
        if initrd:
            cmd += ["--initrd", initrd]
        if append is not None:
            cmd += ["--append", append]
    proc = subprocess.run(
        cmd, capture_output=True, text=True
    )  # nosec B603 - fixed argv, no shell
    if proc.returncode != 0:
        raise RuntimeError(
            f"sev-snp-measure failed: {(proc.stderr or proc.stdout).strip()}"
        )
    measurement = proc.stdout.strip().upper()
    if len(measurement) != _MEASUREMENT_HEX_LEN or any(
        c not in "0123456789ABCDEF" for c in measurement
    ):
        raise RuntimeError(f"unexpected measurement output: {measurement!r}")
    return measurement


def tool_lock_main(argv: list[str]) -> int:
    """``snp-measure.py tool-lock``: print the lock of an installed tool (canonical JSON) for review."""

    parser = argparse.ArgumentParser(
        prog="snp-measure.py tool-lock",
        description="Print the tool lock of an installed sev-snp-measure, for review.",
    )
    parser.add_argument(
        "--tool", help="Explicit path to sev-snp-measure (else taken from PATH)."
    )
    parser.add_argument(
        "--wheel-sha256",
        required=True,
        help="sha256 of the wheel the tool was installed from (recorded, not checked here).",
    )
    args = parser.parse_args(argv)
    try:
        binary = shutil.which(args.tool or "sev-snp-measure")
        if not binary:
            raise RuntimeError("sev-snp-measure not found; pass --tool")
        if re.fullmatch(r"[0-9a-f]{64}", args.wheel_sha256) is None:
            raise RuntimeError("--wheel-sha256 is not a lowercase sha256")
        lock = {
            "schema": TOOL_LOCK_SCHEMA,
            "version": 1,
            "tool_version": subprocess.check_output(  # nosec B603 - fixed argv, no shell
                [binary, "--version"], text=True
            ).strip(),
            "wheel_sha256": args.wheel_sha256,
            "binary_sha256": _file_sha256(binary),
        }
        distribution = tool_distribution_sha256(Path(binary))
        if distribution is not None:
            lock[DISTRIBUTION_KEY] = distribution
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(lock, separators=(",", ":"), sort_keys=True))
    return 0


def main(argv: list[str]) -> int:
    if argv[1:2] == ["tool-lock"]:
        return tool_lock_main(argv[2:])
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--ovmf", required=True, help="Path to OVMF.amdsev.fd (the SNP firmware)."
    )
    parser.add_argument(
        "--vcpus",
        type=int,
        nargs="+",
        required=True,
        help="vCPU count(s) -- one or a matrix.",
    )
    parser.add_argument(
        "--vcpu-type",
        default="EPYC-v4",
        help="QEMU CPU model of the launch (sev-snp-measure --vcpu-type); EPYC-v4 is QEMU's "
        "EPYC model, version 4.",
    )
    parser.add_argument("--vmm-type", default="QEMU")
    parser.add_argument(
        "--kernel",
        help="Direct-kernel-boot kernel (folds verity cmdline into measurement).",
    )
    parser.add_argument("--initrd")
    parser.add_argument("--append")
    parser.add_argument("--tool-lock", help="Reviewed exact tool/wheel lock")
    parser.add_argument(
        "--tool", help="Explicit path to sev-snp-measure (else taken from PATH)."
    )
    args = parser.parse_args(argv[1:])

    try:
        for vcpus in args.vcpus:
            measurement = compute_measurement(
                ovmf=args.ovmf,
                vcpus=vcpus,
                vcpu_type=args.vcpu_type,
                vmm_type=args.vmm_type,
                kernel=args.kernel,
                initrd=args.initrd,
                append=args.append,
                tool=args.tool,
                tool_lock=args.tool_lock,
            )
            prefix = f"vcpus={vcpus}\t" if len(args.vcpus) > 1 else ""
            print(f"{prefix}{measurement}")
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
