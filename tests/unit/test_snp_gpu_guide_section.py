"""The GPU guide's SEV-SNP GPU section.

``docs/tee-gpu-vm-guide.md`` carries exactly one SEV-SNP GPU section, after the GPU-verification
section, and links ``docs/verify-access-config.md`` (pinned byte for byte) instead of carrying it.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GUIDE = ROOT / "docs" / "tee-gpu-vm-guide.md"
HEADING = "## SEV-SNP GPU placements"
ACCESS_SECTION_HEADING = "## Access configuration verification"
# Sha256 of the access-configuration document, which the GPU guide links instead of carrying it.
ACCESS_DOC = ROOT / "docs" / "verify-access-config.md"
ACCESS_DOC_SHA256 = "2f5d61285017319f09198645d3995133eb7026e7b205ce7a98c0c4b4d7fb40de"


def _section() -> str:
    text = GUIDE.read_text(encoding="utf-8")
    start = text.index(f"\n{HEADING}\n")
    rest = text[start + 1 :]
    following = re.search(r"\n## ", rest[len(HEADING) :])
    return rest if following is None else rest[: len(HEADING) + following.start()]


def _flat(text: str) -> str:
    return " ".join(text.split())


def test_the_guide_carries_exactly_one_snp_gpu_section_after_the_guarded_text():
    text = GUIDE.read_text(encoding="utf-8")
    assert text.count(HEADING) == 1
    assert len(re.findall(r"^## .*SEV-SNP.*$", text, flags=re.MULTILINE)) == 1
    assert ACCESS_SECTION_HEADING not in text
    assert hashlib.sha256(ACCESS_DOC.read_bytes()).hexdigest() == ACCESS_DOC_SHA256
    # The GPU-verification section precedes the SEV-SNP section.
    snp = text.index(f"\n{HEADING}\n")
    assert text.index("\n## GPU verification\n") < snp


def test_the_section_states_the_admission_topology_firmware_and_residual():
    section = _flat(_section())
    # none-only admission (RTX PRO 6000 SPT); the fabric modes are refused on SEV-SNP.
    assert "mode `none` only" in section
    assert "single-GPU passthrough mode `none` (SPT)" in section
    assert "RTX PRO 6000 Blackwell Server Edition" in section
    assert "`rtxpro6000-snp-8gpu`" in section
    assert "The profile is `inactive` in the committed contract." in section
    assert "Protected PCIe (HGX H200) and NVLink-encrypted `nvle`" in section
    assert "refused on SEV-SNP" in section
    # The flat guest topology.
    assert "`0000:01:00.0` … `0000:0<n>:00.0`" in section
    assert "`-<n>gpu-flat`" in section and "no guest NUMA nodes" in section
    # The firmware: the checking build's `reproduced: true` and its builders' signed records; no
    # vendored record and no empty anchor.
    assert "`OVMF.amdsev.1g.fd`" in section and "`reproduced: true`" in section
    assert (
        "the `gpu` variant of the `amd-sev-checked` firmware built from source"
        in section
    )
    assert "each signed by its builder's key" in section
    assert "`reproduced: false`" not in section
    assert "one of the two checked firmware digests" in section
    assert "The anchor is empty" not in section
    # The unmeasured platform tables as the user sees them: no token, the served flag, the row.
    assert "the firmware admits only the predicted ACPI tables" in section
    assert "no SEV-SNP GPU release carries a token" in section
    assert "SNP_UNMEASURED_PLATFORM_TABLES_ACCEPTED" not in section
    assert "`platform_tables_measured: false`" in section
    assert "`platform_tables` row as SKIPPED" in section
