"""The sandbox fixtures and the measured configuration carry no project id, project number, zonal
FQDN or operator path, and the
fixtures' platform-endpoints document is their neutral one (no non-public stack's name or
address; a measured document has the same shape).

A non-public stack's identifiers are never written here (that would publish them): the project id and
number are matched by the sha256 of every token of every scanned file; zonal FQDNs and operator
paths by their form, and the stack's other values (its addresses, names and paths) by the
sha256 of every substring of their lengths (``HASHED_VALUES``). A second project's id and number
are matched too (chutes-api's scan holds the same two), over every guest inventory and the
changelogs. The stack's names (``HASHED_NAMES``) are matched the same way over every sandbox path,
the site inventories and their tests included. A name inside a certificate's DER is not text: the
publication scan's decoded-certificate check reads the trust files' subjects, SANs and name
constraints. Function-based tests.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

import pytest
from chutes_sandbox_common import sandbox_session as ss

REPO = Path(__file__).resolve().parents[3]
FIXTURES = REPO / "tests" / "fixtures"
# (length, sha256) of the ids and numbers of two non-public projects (chutes-api's
# tests/sandbox_fakes/publishable.py holds the same two).
FORBIDDEN_TOKENS = frozenset(
    {
        (21, "a01d13abe04b577a395d8bc8eb9d775c0c7729045064ea2265606cd057824871"),
        (12, "b92950235784d767b0ec9fdd7543aabc409a03cb25cc00995d788dfae10bc8a1"),
        (18, "b2546b67366a962e7acdb86efbdeb19d978e861f69c6540ef6afd9ef548bbe13"),
        (11, "8f13bb48670d7a913f0a8bb450913c8374ab7470dfb368bdf618fcfba8c75dfe"),
    }
)
# GCE zonal DNS: INSTANCE.ZONE.c.PROJECT.internal (a zone such as ``us-central1-a``).
# Labels are bounded (DNS: at most 63 characters), so a long run never backtracks quadratically.
ZONAL_FQDN = re.compile(
    r"[a-z0-9-]{1,63}\.[a-z]{1,20}-[a-z]{1,20}[0-9]{1,3}-[a-z]"
    r"\.c\.[a-z][a-z0-9-]{0,61}[a-z0-9]\.internal"
)
# A bracketed letter keeps the form out of this file's own text (the publication scan reads it).
OPERATOR_PATH = re.compile(r"/home/[A-Za-z_][A-Za-z0-9_.-]*|\.secret[s]/")
WORDS = re.compile(r"[A-Za-z0-9-]+")
# The fixtures' platform-endpoints document's canonical sha256 (sandbox_egress_plan_v1.json and
# sandbox_start_v1.json carry the same document).
PLATFORM_ENDPOINTS_SHA256 = (
    "511eb23ec97b5a371c48e0540d2d89c6b4cc896e3fe89037668b5d0041cb3025"
)


def scanned_files() -> list[Path]:
    """The sandbox fixtures (generators, vectors, corpus, H copy), the measured
    configuration (the sandbox-node role, the guest inventories and the measured guest code) and
    the changelogs.
    """
    files = [
        *FIXTURES.glob("sandbox_*"),
        FIXTURES / "generate_sandbox_fixtures.py",
        *(FIXTURES / "sandbox_runner_v1").rglob("*"),
        *(FIXTURES / "sandbox_runner_v3").rglob("*"),
        *(FIXTURES / "h_compat").rglob("*"),
        *(REPO / "ansible/guest/roles/sandbox-node").rglob("*"),
        *(REPO / "ansible/guest").glob("inventory.*"),
        *(REPO / "guest-tools/sbx-site-trust").rglob("*"),
        *(REPO / "tools/sandbox-image").rglob("*"),
        *(REPO / "changelogs").rglob("*"),
    ]
    for package in (
        "chutes-sandbox",
        "chutes-sandboxd",
        "chutes-sandbox-egress",
        "chutes-sandbox-common",
        "chutes-sandbox-member",
    ):
        files += [
            path
            for path in (REPO / "src" / package).rglob("*")
            if "__pycache__" not in path.parts
        ]
    return sorted({path for path in files if path.is_file()})


def candidates(text: str, lengths: set) -> set:
    """Every run of hyphen-joined alphanumeric pieces (and every alphanumeric piece, digit runs
    included) whose length is one of ``lengths``."""
    found = set()
    for word in set(WORDS.findall(text)):
        pieces = word.split("-")
        for start in range(len(pieces)):
            size = -1
            for end in range(start, len(pieces)):
                size += len(pieces[end]) + 1
                if size in lengths:
                    found.add("-".join(pieces[start : end + 1]))
                if size > max(lengths):
                    break
        for piece in pieces:
            for run in re.findall(r"[0-9]+", piece) + [piece]:
                if len(run) in lengths:
                    found.add(run)
    return found


# (length, sha256) of a non-public stack's names, which no sandbox path holds as a substring:
# its resource prefix, its host path and an internal name.
HASHED_NAMES = frozenset(
    {
        (7, "e49b80d8c174f10ec425937e7e06b1e5d294c2727e803725c3a88e3b15b91eeb"),
        (8, "c4395b1d437335cf0865a64a6cabe384c55a500189ee39c77c46fe05740489b6"),
        (6, "d368bab365058e8dc3970966bbc44f57643a07b6b12fa27a60ff3df8c40e068a"),
    }
)
# (length, sha256) of a non-public stack's values a fixture or the build kit must not hold, as
# substrings: its names, its mirror endpoint and address prefix, and its region (the site
# inventories measure the site's addresses).
HASHED_VALUES = HASHED_NAMES | frozenset(
    {
        (15, "9dfc4434a1f370ddac54bf9d7b2f8eda347232dbc33188334bb129a1ea057643"),
        (6, "e5a99a4594271b493abbb2dde8617924c4c32c7221e2eb59d79c7c40334e2597"),
        (11, "49a433c0192b378bf836adab060aed86c3c4838d68a4c576daaed5f31d7d16fe"),
    }
)


def hashed_values(text: str, values=HASHED_VALUES) -> list[str]:
    """The sha256 prefixes of ``values`` that occur in ``text`` as substrings."""
    digests = {digest for _length, digest in values}
    found = set()
    for length in {length for length, _ in values}:
        parts = {
            text[start : start + length] for start in range(len(text) - length + 1)
        }
        for part in parts:
            digest = hashlib.sha256(part.encode()).hexdigest()
            if digest in digests:
                found.add(digest[:12])
    return sorted(found)


# Every sandbox path of this repository, as globs from its root (a directory counts with every file
# under it): the sandbox fixtures and their generators, the sandbox tests, the sandbox inventories,
# the sandbox-node role, the trust files, the build kit and the sandbox packages.
SANDBOX_PATHS = (
    "tests/fixtures/*sandbox*",
    "tests/fixtures/*openshell*",
    "tests/fixtures/*gvisor*",
    "tests/fixtures/h_compat",
    "tests/unit/sandbox",
    "tests/host/*sandbox*",
    "tests/host/*gvisor*",
    "ansible/guest/inventory.sandbox-*",
    "ansible/guest/roles/sandbox-node",
    "guest-tools/sbx-site-trust",
    "tools/sandbox-image",
    "src/chutes-sandbox*",
)


def sandbox_files() -> list[Path]:
    files = []
    for pattern in SANDBOX_PATHS:
        for match in REPO.glob(pattern):
            files += [match] if match.is_file() else list(match.rglob("*"))
    return sorted(
        {path for path in files if path.is_file() and "__pycache__" not in path.parts}
    )


def findings(text: str, forbidden=FORBIDDEN_TOKENS) -> list[str]:
    found = [match.group(0) for match in ZONAL_FQDN.finditer(text)]
    found += [match.group(0) for match in OPERATOR_PATH.finditer(text)]
    digests = {digest for _length, digest in forbidden}
    for token in sorted(candidates(text, {length for length, _ in forbidden})):
        digest = hashlib.sha256(token.encode()).hexdigest()
        if digest in digests:
            found.append(f"token sha256 {digest[:12]}")
    return found


def test_the_scan_covers_the_fixtures_and_the_measured_configuration():
    names = {path.relative_to(REPO).as_posix() for path in scanned_files()}
    for expected in (
        "tests/fixtures/sandbox_start_v1.json",
        "tests/fixtures/sandbox_session_v1.json",
        "tests/fixtures/sandbox_egress_plan_v1.json",
        "tests/fixtures/sandbox_start_v2_runner.json",
        "tests/fixtures/generate_sandbox_fixtures.py",
        "tests/fixtures/sandbox_runner_v1/intake_lines.jsonl",
        "ansible/guest/roles/sandbox-node/files/sandbox_measured_config.py",
        "ansible/guest/roles/sandbox-node/defaults/main.yml",
        "ansible/guest/inventory.sandbox-tdx-gcp.yml",
        "ansible/guest/inventory.sandbox-snp-gcp.yml",
        "ansible/guest/inventory.sandbox-tdx-gcp-vms.yml",
        "ansible/guest/inventory.sandbox-snp-gcp-vms.yml",
        "ansible/guest/inventory.tdx-gcp.yml",
        "src/chutes-sandbox/chutes_sandbox/launch.py",
        "tools/sandbox-image/build.sh",
    ):
        assert expected in names, expected
    assert len(names) > 100


def test_the_hashed_values_are_found_as_substrings():
    value = "synthetic" "-stack-prefix"
    values = {(len(value), hashlib.sha256(value.encode()).hexdigest())}
    assert hashed_values(f"x{value}y", values) == [
        hashlib.sha256(value.encode()).hexdigest()[:12]
    ]
    assert hashed_values("synthetic-stack-prefi", values) == []


def test_the_scan_finds_each_kind_of_identifier():
    synthetic = "synthetic-project-123456"
    digest = hashlib.sha256(synthetic.encode()).hexdigest()
    zonal = "vm.us-east1-b.c.another-project" ".internal"
    home = "/" "home/someone"
    secrets = "." "secrets/"
    text = f"{zonal} {home}/work keys in ~/{secrets}x and gs://bucket-{synthetic}"
    found = findings(text, forbidden={(len(synthetic), digest)})
    assert zonal in found
    assert home in found and secrets in found
    assert f"token sha256 {digest[:12]}" in found
    # The neutral names the fixtures use are not identifiers of any project.
    assert (
        findings("sandbox-api.example sandbox-api.zone-a.c.example-project.internal")
        == []
    )


@pytest.mark.parametrize(
    "path", scanned_files(), ids=lambda path: path.relative_to(REPO).as_posix()
)
def test_no_project_identifier_or_operator_path_is_published(path):
    text = path.read_bytes().decode("utf-8", "replace")
    assert findings(text) == [], path


def test_the_platform_endpoints_document_is_the_fixtures_neutral_one():
    vectors = json.loads((FIXTURES / "sandbox_egress_plan_v1.json").read_text("ascii"))
    document = vectors["platform_endpoints"]
    assert ss.canonical_sha256(document) == PLATFORM_ENDPOINTS_SHA256
    assert vectors["platform_endpoints_sha256"] == PLATFORM_ENDPOINTS_SHA256
    start = json.loads((FIXTURES / "sandbox_start_v1.json").read_text("ascii"))
    assert start["platform_endpoints"] == document


def test_the_fixtures_use_the_neutral_stack_values():
    start = json.loads((FIXTURES / "sandbox_start_v1.json").read_text("ascii"))
    assert start["mirror"]["endpoint"] == "198.51.100.10:5002"
    runner = json.loads((FIXTURES / "sandbox_start_v2_runner.json").read_text("ascii"))
    assert runner["api_endpoint_file"]["document"] == {
        "address": "198.51.100.10",
        "port": 9443,
    }
    for name in ("sandbox_start_v1.json", "sandbox_session_v1.json"):
        assert not hashed_values((FIXTURES / name).read_text("ascii")), name


def test_the_sandbox_paths_cover_every_sandbox_file():
    names = {path.relative_to(REPO).as_posix() for path in sandbox_files()}
    for expected in (
        "tests/fixtures/sandbox_start_v1.json",
        "tests/fixtures/generate_sandbox_fixtures.py",
        "tests/fixtures/sandbox_runner_v1/intake_lines.jsonl",
        "tests/unit/sandbox/test_site_build.py",
        "tests/unit/sandbox/test_member_ledger.py",
        "ansible/guest/inventory.sandbox-tdx-gcp-vms.yml",
        "ansible/guest/inventory.sandbox-snp-gcp-vms.yml",
        "ansible/guest/inventory.sandbox-openshell-tdx-gcp-vms.yml",
        "ansible/guest/roles/sandbox-node/defaults/main.yml",
        "guest-tools/sbx-site-trust/sbx-ca.crt",
        "tools/sandbox-image/build.sh",
        "src/chutes-sandbox-common/chutes_sandbox_common/sandbox_session.py",
    ):
        assert expected in names, expected
    assert set(scanned_files()) - set(sandbox_files()) == {
        path
        for path in scanned_files()
        if path.parent == REPO / "ansible/guest"
        and not path.name.startswith("inventory.sandbox-")
    }
    assert HASHED_NAMES < HASHED_VALUES


@pytest.mark.parametrize(
    "path", sandbox_files(), ids=lambda path: path.relative_to(REPO).as_posix()
)
def test_no_sandbox_path_holds_a_stack_name(path):
    """No sandbox file holds one of the stack's names, the site inventories, their tests and the
    trust files' text included (the decoded certificates are the publication scan's)."""
    text = path.read_bytes().decode("utf-8", "replace")
    assert hashed_values(text, HASHED_NAMES) == [], path


# tools/sandbox-image/build.sh: the parameterized build kit (no stack value) ---------------------

BUILD = REPO / "tools" / "sandbox-image" / "build.sh"


def _build(*arguments, cwd=None):
    return subprocess.run(
        ["bash", str(BUILD), *arguments],
        capture_output=True,
        text=True,
        cwd=cwd or "/",
        env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"},
    )


def _checkout(tmp_path: Path) -> Path:
    source = tmp_path / "chutes-vm-images"
    (source / "ansible" / "guest").mkdir(parents=True)
    (source / "ansible" / "guest" / "inventory.sandbox-tdx-gcp.yml").write_text(
        "all: {}\n"
    )
    git = [
        "git",
        "-C",
        str(source),
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@example.invalid",
    ]
    for step in (["init", "-q"], ["add", "-A"], ["commit", "-q", "-m", "x"]):
        subprocess.run(git + step, check=True, capture_output=True)
    return source


def _inputs(tmp_path: Path) -> list[str]:
    for name in ("identity.yml", "endpoints.yml", "python.tar.gz", "firmware.json"):
        (tmp_path / name).write_text("x\n")
    (tmp_path / "ref").write_text("reference-build-1\n")
    return [
        "--overlay",
        str(tmp_path / "identity.yml"),
        "--overlay",
        str(tmp_path / "endpoints.yml"),
        "--extra-var",
        "identity_dir=/srv/identity",
        "--python-archive",
        str(tmp_path / "python.tar.gz"),
        "--firmware-index",
        str(tmp_path / "firmware.json"),
        "--reference-build",
        str(tmp_path / "ref"),
    ]


def test_the_build_kit_is_an_executable_shell_script_holding_no_stack_value():
    assert os.access(BUILD, os.X_OK)
    assert subprocess.run(["bash", "-n", str(BUILD)]).returncode == 0
    text = BUILD.read_text("utf-8")
    assert findings(text) == []
    # Nothing of the non-public stack an earlier kit named: its address, resource prefix or region.
    assert not hashed_values(text)


def test_the_build_kit_refuses_missing_arguments(tmp_path):
    assert _build().returncode == 2
    source = _checkout(tmp_path)
    complete = [
        "--tee",
        "tdx",
        "--source",
        str(source),
        "--out",
        str(tmp_path / "out"),
        *_inputs(tmp_path),
    ]
    for index in range(0, len(complete), 2):
        if complete[index] in ("--overlay", "--extra-var"):
            continue
        partial = complete[:index] + complete[index + 2 :]
        assert _build(*partial, "--dry-run").returncode == 2, complete[index]
    without_overlays = [
        value
        for position, value in enumerate(complete)
        if not (value == "--overlay" or complete[position - 1] == "--overlay")
    ]
    assert _build(*without_overlays, "--dry-run").returncode == 2
    assert _build(*complete, "--extra-var", "not a pair", "--dry-run").returncode == 2


def test_the_build_kit_passes_the_overlays_in_order_and_the_inputs(tmp_path):
    source = _checkout(tmp_path)
    result = _build(
        "--tee",
        "tdx",
        "--source",
        str(source),
        "--out",
        str(tmp_path / "out"),
        *_inputs(tmp_path),
        "--dry-run",
    )
    assert result.returncode == 0, result.stderr
    argv = result.stdout.splitlines()
    assert argv[:5] == [
        "timeout",
        "--signal=TERM",
        "--kill-after=10m",
        "5h",
        "ansible-playbook",
    ]
    assert argv[5:8] == [
        "-i",
        "inventory.sandbox-tdx-gcp.yml",
        "playbooks/cpu-tee-vm.yml",
    ]
    variables = [argv[i + 1] for i, value in enumerate(argv) if value == "-e"]
    assert variables == [
        "auto_approve=true",
        f"@{tmp_path / 'identity.yml'}",
        f"@{tmp_path / 'endpoints.yml'}",
        "identity_dir=/srv/identity",
        f"guest_python_archive_src={tmp_path / 'python.tar.gz'}",
        f"gce_firmware_index_path={tmp_path / 'firmware.json'}",
        "gcp_reference_build=reference-build-1",
        '{"gcp_prediction_rows": ["4=c3-standard-4", "8=c3-standard-8:pd1"]}',
    ]


def test_the_build_kit_refuses_a_dirty_checkout_or_an_existing_output(tmp_path):
    source = _checkout(tmp_path)
    arguments = [
        "--tee",
        "tdx",
        "--source",
        str(source),
        *_inputs(tmp_path),
        "--dry-run",
    ]
    (tmp_path / "out").mkdir()
    assert _build("--out", str(tmp_path / "out"), *arguments).returncode == 1
    (source / "stray").write_text("x\n")
    assert _build("--out", str(tmp_path / "new"), *arguments).returncode == 1
