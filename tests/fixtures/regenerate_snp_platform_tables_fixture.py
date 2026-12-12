#!/usr/bin/env python3
"""Producer of ``tests/fixtures/snp_platform_tables_v1.json``.

A managed bare-metal SEV-SNP launch contract (CPU provenance v2, GPU provenance v5) carries the
optional ``platform_tables`` object ``{enforcement, firmware_sha256, cmdline, transcripts, token}``.
The fixture holds a CPU v2 (the 16 profiles of the SEV-SNP launch contract) and a GPU v5 (two flat
shapes) contract with the object, built from synthetic values (digests of fixed ASCII strings), and
the malformed variants each verifier refuses. Run from the repository root:

    python tests/fixtures/regenerate_snp_platform_tables_fixture.py [--check]

With ``--check`` it verifies the fixture and writes nothing.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

FIXTURES = Path(__file__).resolve().parent
FIXTURE_NAME = "snp_platform_tables_v1.json"
SCHEMA = "chutes.snp-platform-tables-fixture.v1"
ENFORCEMENT = "ovmf-fwcfg-transcript-v1"
TOKEN_KEY = "chutes.platform_tables="
HARDENING = ("panic=1", "systemd.import_credentials=no", "systemd.ssh_auto=no")
ROOTHASH = "cd" * 32
# The SEV-SNP launch contract's 16 profiles (the TDX matrix).
PROFILES = [(vcpus, gib) for vcpus in (1, 2, 4, 8) for gib in (8, 16, 32, 64)]
GPU_SHAPES = [
    ("rtxpro6000-snp-8gpu-1gpu-flat", 14, 114688),
    ("rtxpro6000-snp-8gpu-2gpu-flat", 28, 229376),
]


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def sha384_text(text: str) -> str:
    return hashlib.sha384(text.encode("ascii")).hexdigest()


def render_token(transcripts: list[dict[str, Any]]) -> str:
    return TOKEN_KEY + ",".join(sorted({item["sha384"] for item in transcripts}))


def cpu_transcripts() -> list[dict[str, Any]]:
    # The launch digest's tables move with the vCPU class only: one member per class.
    transcripts = [
        {
            "id": f"{vcpus}vcpu-{gib}g",
            "vcpus": vcpus,
            "memory_mib": gib * 1024,
            "sha384": sha384_text(f"synthetic chute transcript {vcpus}vcpu"),
        }
        for vcpus, gib in PROFILES
    ]
    return sorted(transcripts, key=lambda item: item["id"])


def gpu_transcripts() -> list[dict[str, Any]]:
    transcripts = [
        {
            "id": shape_id,
            "vcpus": vcpus,
            "memory_mib": memory_mib,
            "sha384": sha384_text(f"synthetic GPU transcript {shape_id}"),
        }
        for shape_id, vcpus, memory_mib in GPU_SHAPES
    ]
    return sorted(transcripts, key=lambda item: item["id"])


def base_line(*tail: str) -> str:
    return " ".join(
        [
            "root=/dev/mapper/verity-root",
            f"verity.roothash={ROOTHASH}",
            "fastboot",
            *HARDENING,
            "ro",
            *tail,
        ]
    )


def contract(
    *, firmware: str, policy: int, cmdline: str, transcripts: list[dict[str, Any]]
) -> dict[str, Any]:
    document = {
        "firmware_sha256": firmware,
        "vcpu_type": "EPYC-v4",
        "vmm_type": "QEMU",
        "policy": policy,
        "kernel_sha256": sha256_text("synthetic kernel"),
        "initrd_sha256": sha256_text("synthetic initrd"),
        "cmdline_sha256": sha256_text(cmdline + "\n"),
        "tool": {
            "name": "sev-snp-measure",
            "version": "0.0.11",
            "wheel_sha256": sha256_text("synthetic sev-snp-measure wheel"),
            "binary_sha256": sha256_text("synthetic sev-snp-measure executable"),
        },
        "expected_vmpl": 0,
        "id_key_digest": None,
    }
    document["platform_tables"] = {
        "enforcement": ENFORCEMENT,
        "firmware_sha256": firmware,
        "cmdline": cmdline,
        "transcripts": transcripts,
        "token": render_token(transcripts),
    }
    return document


def cpu_contract() -> dict[str, Any]:
    transcripts = cpu_transcripts()
    cmdline = base_line(
        "lockdown=integrity", "module.sig_enforce=1", render_token(transcripts)
    )
    return contract(
        firmware=sha256_text("synthetic OVMF.amdsev.fd"),
        policy=0x30000,
        cmdline=cmdline,
        transcripts=transcripts,
    )


def gpu_contract() -> dict[str, Any]:
    transcripts = gpu_transcripts()
    cmdline = base_line(
        "management_mode=platform", "efi=noruntime", render_token(transcripts)
    )
    return contract(
        firmware=sha256_text("synthetic OVMF.amdsev.1g.fd"),
        policy=0x30000,
        cmdline=cmdline,
        transcripts=transcripts,
    )


def _with_cmdline(document: dict[str, Any], cmdline: str) -> dict[str, Any]:
    """``document`` whose measured command line is ``cmdline`` (its digest recomputed)."""

    document["platform_tables"]["cmdline"] = cmdline
    document["cmdline_sha256"] = sha256_text(cmdline + "\n")
    return document


def malformed(bases: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    def variant(name: str, base: str, change) -> dict[str, Any]:
        document = copy.deepcopy(bases[base])
        change(document)
        return {"name": name, "base": base, "contract": document}

    def tables(document: dict[str, Any]) -> dict[str, Any]:
        return document["platform_tables"]

    def drop_member(document: dict[str, Any]) -> None:
        # A token naming one member fewer, consistently written into the command line.
        old = tables(document)["token"]
        members = old[len(TOKEN_KEY) :].split(",")[:-1]
        new = TOKEN_KEY + ",".join(members)
        tables(document)["token"] = new
        _with_cmdline(document, tables(document)["cmdline"].replace(old, new))

    def without_token(document: dict[str, Any]) -> None:
        old = tables(document)["token"]
        _with_cmdline(document, tables(document)["cmdline"].replace(" " + old, ""))

    def two_tokens(document: dict[str, Any]) -> None:
        old = tables(document)["token"]
        _with_cmdline(document, tables(document)["cmdline"] + " " + old)

    def too_long(document: dict[str, Any]) -> None:
        filler = " ".join(f"x{index:03d}=" + "y" * 60 for index in range(32))
        _with_cmdline(document, tables(document)["cmdline"] + " " + filler)

    def duplicate_id(document: dict[str, Any]) -> None:
        tables(document)["transcripts"].insert(
            1, copy.deepcopy(tables(document)["transcripts"][0])
        )

    return [
        variant("extra-key", "cpu-v2-chute", lambda d: tables(d).update(extra=1)),
        variant("missing-key", "gpu-v5", lambda d: tables(d).pop("transcripts")),
        variant(
            "wrong-enforcement",
            "cpu-v2-chute",
            lambda d: tables(d).update(enforcement="ovmf-fwcfg-transcript-v2"),
        ),
        variant(
            "firmware-differs",
            "gpu-v5",
            lambda d: tables(d).update(firmware_sha256="0" * 64),
        ),
        variant(
            "unsorted-transcripts",
            "cpu-v2-chute",
            lambda d: tables(d)["transcripts"].reverse(),
        ),
        variant("duplicate-transcript-id", "gpu-v5", duplicate_id),
        variant(
            "uppercase-member",
            "gpu-v5",
            lambda d: tables(d)["transcripts"][0].update(
                sha384=tables(d)["transcripts"][0]["sha384"].upper()
            ),
        ),
        variant(
            "cmdline-digest-differs",
            "cpu-v2-chute",
            lambda d: tables(d).update(
                cmdline=tables(d)["cmdline"].replace(ROOTHASH, "ef" * 32)
            ),
        ),
        variant("token-does-not-render", "cpu-v2-chute", drop_member),
        variant("cmdline-without-token", "gpu-v5", without_token),
        variant("cmdline-with-two-tokens", "cpu-v2-chute", two_tokens),
        variant("cmdline-over-2033-bytes", "gpu-v5", too_long),
    ]


def build() -> dict[str, Any]:
    bases = {"cpu-v2-chute": cpu_contract(), "gpu-v5": gpu_contract()}
    return {
        "schema": SCHEMA,
        "version": 1,
        "contracts": bases,
        "malformed": malformed(bases),
    }


def render(document: dict[str, Any]) -> bytes:
    return (json.dumps(document, indent=1, sort_keys=True) + "\n").encode("ascii")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    payload = render(build())
    path = FIXTURES / FIXTURE_NAME
    if args.check:
        if not path.is_file() or path.read_bytes() != payload:
            print(f"MISMATCH {path}")
            return 1
    else:
        path.write_bytes(payload)
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
