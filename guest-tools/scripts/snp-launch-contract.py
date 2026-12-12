#!/usr/bin/env python3
"""Emit the exact launch inputs behind a bare-metal SNP measurement matrix.

``--role gpu`` pins the SEV-SNP GPU firmware ``OVMF.amdsev.1g.fd`` and launch policy 0x30000;
every other role uses ``OVMF.amdsev.fd``. The contract binds the measurement-tool lock the
prediction ran under and the host launcher's launch facts: ``expected_vmpl`` 0 and
``id_key_digest`` null (managed launches pass no ID block).

A managed build passes ``--platform-tables`` (from ``snp-platform-tables.py``; the CPU role also
``--platform-tables-role``): the contract then carries ``platform_tables`` from the declared
transcripts and refuses a command line or firmware that is not the role's. An owner (BYOVM) build
passes none.
"""

import argparse
import importlib.util
import json
import re
from pathlib import Path
from reproduction_contract import atomic_write, canonical_bytes, sha256_file

# The SEV-SNP GPU guest's signed launch policy (the host launcher's PLATFORM_SNP_POLICY).
GPU_LAUNCH_POLICY = 0x30000
TOOL_LOCK_SCHEMA = "chutes.snp-measure-tool-lock.v1"
# The host launcher's launch facts.
MANAGED_EXPECTED_VMPL = 0
MANAGED_ID_KEY_DIGEST = None
# The value of a firmware/*.sha256 pin until the release build step declares the firmware's digest.
FIRMWARE_PIN_NOT_DECLARED = "not-declared"
SCRIPTS = Path(__file__).resolve().parent


def _module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / filename)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def platform_tables_object(
    *,
    platform_tables: Path,
    role: str,
    firmware_sha: str,
    cmdline: Path,
    root: Path | None = None,
    gpu_document: Path | None = None,
    builder_keys: dict | None = None,
) -> dict:
    """The launch contract's ``platform_tables`` from the declared platform-table document: the
    role's transcripts and token, bound to the measured command line (which must carry exactly
    that token) and the firmware digest (which must be the document's pin for the role).
    ``root`` and ``gpu_document`` (the guard's context) default to this repository and the
    SEV-SNP GPU document it installs; with ``builder_keys`` (a builder registry) the document's
    two build records must also name registered keys and verify under them."""

    tables = _module("_snp_platform_tables", "snp-platform-tables.py")
    context = {}
    if root is not None:
        context["root"] = root
    if gpu_document is not None:
        context["gpu_document"] = gpu_document
    document, transcripts, token = tables.declared_section(
        platform_tables, role, builder_keys=builder_keys, **context
    )
    variant = "gpu" if role == "gpu" else "cpu"
    if document["firmware"][variant] != firmware_sha:
        raise ValueError(
            "the SNP firmware digest is not the declared transcripts' firmware pin "
            f"({variant}): the transcripts were predicted for other firmware"
        )
    text = cmdline.read_text(encoding="ascii")
    if not text.endswith("\n") or "\n" in text[:-1]:
        raise ValueError("the measured cmdline sidecar must be exactly one line")
    line = text[:-1]
    named = [
        item
        for item in line.split(" ")
        if item == tables.TOKEN_KEY[:-1] or item.startswith(tables.TOKEN_KEY)
    ]
    if named != [token]:
        raise ValueError(
            f"the measured cmdline does not carry the {role} role's platform-table token"
        )
    return {
        "enforcement": tables.ENFORCEMENT,
        "firmware_sha256": firmware_sha,
        "cmdline": line,
        "transcripts": sorted(
            (dict(item) for item in transcripts), key=lambda item: item["id"]
        ),
        "token": token,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ovmf", "kernel", "initrd", "cmdline", "tool-lock", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--vcpu-type", required=True)
    parser.add_argument("--vmm-type", required=True)
    parser.add_argument("--policy", type=int, required=True)
    parser.add_argument("--role", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--platform-tables", type=Path)
    parser.add_argument("--platform-tables-role", choices=("chute", "storage"))
    parser.add_argument(
        "--builder-keys",
        type=Path,
        help="The builder registry the platform-table records verify under (default: "
        "CHUTES_RELEASE_BUILDER_KEYS; without either, only the in-tree checks run).",
    )
    args = parser.parse_args()
    if args.platform_tables is None and args.platform_tables_role is not None:
        raise ValueError("--platform-tables-role needs --platform-tables")
    if args.platform_tables is None and args.builder_keys is not None:
        raise ValueError("--builder-keys needs --platform-tables")
    if args.platform_tables is not None and (args.role == "gpu") == (
        args.platform_tables_role is not None
    ):
        raise ValueError(
            "--platform-tables needs --platform-tables-role chute|storage for the CPU role "
            "and none for the GPU role"
        )
    if args.policy < 0 or args.policy & (1 << 19):
        raise ValueError("SNP launch policy must be nonnegative with DEBUG disabled")
    if args.role == "gpu" and args.policy != GPU_LAUNCH_POLICY:
        raise ValueError("the SEV-SNP GPU launch policy is 0x30000")
    lock = json.loads(args.tool_lock.read_bytes())
    # distribution_sha256 is checked where the tool runs (snp-measure.py); the contract omits it.
    if (
        set(lock) - {"distribution_sha256"}
        != {
            "schema",
            "version",
            "tool_version",
            "wheel_sha256",
            "binary_sha256",
        }
        or lock["schema"] != TOOL_LOCK_SCHEMA
        or lock["version"] != 1
        or not isinstance(lock["tool_version"], str)
        or not lock["tool_version"]
        or any(
            not isinstance(lock[key], str)
            or not re.fullmatch(r"[0-9a-f]{64}", lock[key])
            for key in ("wheel_sha256", "binary_sha256", "distribution_sha256")
            if key in lock
        )
    ):
        raise ValueError("SNP exact tool lock is not declared")
    firmware = "OVMF.amdsev.1g.fd" if args.role == "gpu" else "OVMF.amdsev.fd"
    pin = Path(__file__).resolve().parents[2] / f"firmware/{firmware}.sha256"
    expected = pin.read_text(encoding="ascii").strip()
    if expected == FIRMWARE_PIN_NOT_DECLARED:
        raise ValueError(
            f"SNP firmware pin firmware/{firmware}.sha256 is not-declared: {firmware} is "
            "declared only by the release build step; no launch contract is written"
        )
    firmware_sha = sha256_file(args.ovmf)
    if firmware_sha != expected:
        raise ValueError("SNP firmware does not match committed expected digest")
    document = {
        "firmware_sha256": firmware_sha,
        "vcpu_type": args.vcpu_type,
        "vmm_type": args.vmm_type,
        "policy": args.policy,
        "kernel_sha256": sha256_file(args.kernel),
        "initrd_sha256": sha256_file(args.initrd),
        "cmdline_sha256": sha256_file(args.cmdline),
        "tool": {
            "name": "sev-snp-measure",
            "version": lock["tool_version"],
            "wheel_sha256": lock["wheel_sha256"],
            "binary_sha256": lock["binary_sha256"],
        },
        "expected_vmpl": MANAGED_EXPECTED_VMPL,
        "id_key_digest": MANAGED_ID_KEY_DIGEST,
    }
    if args.platform_tables is not None:
        from reproduction_contract import builder_keys_path, load_builder_keys

        registry_path = builder_keys_path(args.builder_keys)
        document["platform_tables"] = platform_tables_object(
            platform_tables=args.platform_tables,
            role="gpu" if args.role == "gpu" else args.platform_tables_role,
            firmware_sha=firmware_sha,
            cmdline=args.cmdline,
            builder_keys=load_builder_keys(registry_path) if registry_path else None,
        )
        _module(
            "_guest_image_provenance", "guest-image-provenance.py"
        ).validate_snp_launch_contract(document)
    atomic_write(args.output, canonical_bytes(document))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
