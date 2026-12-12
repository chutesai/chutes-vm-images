"""The in-guest validity windows are documented as advisory.

Every window a guest judges with its host-controlled wall clock carries the advisory marker comment
directly above the check, and ``docs/guest-time-and-freshness.md`` records what each window protects,
what does not depend on it, where freshness is actually decided and the SEV-SNP caveat.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MARKER = (
    "Advisory window: the validator's nonce, one-use and lease state is the freshness authority "
    "(docs/guest-time-and-freshness.md)."
)
# (file, a line the marker must sit directly above)
MARKED_CHECKS = {
    "src/chutes-agent/chutes_agent/gpu_boot_gate.py": (
        "timestamp = now or datetime.now(timezone.utc)"
    ),
    "src/chutes-agent/chutes_agent/workload_credentials.py": (
        "if float(expires) <= datetime.now(timezone.utc).timestamp():"
    ),
    "src/chutes-provision/chutes_provision/token.py": "claims = jwt.decode(",
    "src/chutes-vm-guest/chutes_vm_guest/claims.py": (
        'issued=datetime.fromisoformat(claims["issued_at"]'
    ),
}
DOC = ROOT / "docs/guest-time-and-freshness.md"
SECTIONS = (
    "## Advisory windows",
    "## Clock-independent controls",
    "## Authoritative freshness sources",
    "## SEV-SNP without Secure TSC",
    "## Revocation",
)


def _comment_block_above(lines: list[str], index: int) -> str:
    """The contiguous comment lines directly above ``lines[index]``, joined into one string."""
    block = []
    cursor = index - 1
    while cursor >= 0 and lines[cursor].strip().startswith("#"):
        block.insert(0, lines[cursor].strip().lstrip("#").strip())
        cursor -= 1
    return " ".join(block)


def test_every_advisory_window_carries_the_marker_directly_above_its_check():
    for relative, check in MARKED_CHECKS.items():
        lines = (ROOT / relative).read_text(encoding="utf-8").splitlines()
        positions = [
            i for i, line in enumerate(lines) if line.strip().startswith(check)
        ]
        assert len(positions) == 1, (relative, check)
        assert _comment_block_above(lines, positions[0]) == MARKER, relative


def test_the_marker_appears_once_per_file():
    for relative in MARKED_CHECKS:
        text = " ".join(
            line.strip().lstrip("#").strip()
            for line in (ROOT / relative).read_text(encoding="utf-8").splitlines()
        )
        assert text.count("Advisory window") == 1, relative


def test_the_guest_time_document_has_its_sections_and_names_the_windows():
    text = DOC.read_text(encoding="utf-8")
    positions = [text.index(heading) for heading in SECTIONS]
    assert positions == sorted(positions)
    flat = re.sub(r"\s+", " ", text)
    # The GPU, config, BYOVM and provisioning windows and the placement fence.
    for name in (
        "verify_boot",
        "gpu_boot_gate.py",
        "parse_exact_signed_vm_claims",
        "verify_launch_jwt",
        "verify_provision_token",
        "placed_at",
    ):
        assert name in flat, name
    # The persisted provisioning registry, never pruned by the clock.
    assert "/run/chutes-wg/consumed-jtis.json" in flat
    assert "survives a service restart, not a reboot" in flat
    # The authority lives in validator state and the monotonic fence; SNP is advisory.
    assert (
        "its bound on the age of a guest's last successful runtime attestation" in flat
    )
    assert "TDX-module TSC" in flat and "Secure TSC" in flat
    # Emergency revocation is a tombstone, never a deletion.
    assert "revoked_measurements" in flat and "Never remove a tombstone" in flat
    # Verifiers refuse `retired` once served; the validator serves it.
    assert (
        "the validator serves that status with the instance evidence it relays to chutes-attest "
        "(`--evidence-url`) and in its public release read."
        in flat
    )
    assert "makes every verifier refuse it" not in flat


def test_the_readme_links_the_document():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "(docs/guest-time-and-freshness.md)" in readme
