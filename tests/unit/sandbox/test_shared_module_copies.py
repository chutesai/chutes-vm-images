"""The copy rule: every byte copy of a shared module has an equality test that fails, never
skips, when its root is set and the copy differs or is missing.

Rows are ``landed`` once the consumer has taken the copy, and ``pending`` until then. A ``landed``
row is strict. A ``pending`` row is still run: it fails when its copy has become byte-identical, so
the row must be flipped to ``landed`` (and from then on held to equality); a missing or
not-yet-synchronised copy is reported as pending, never skipped. Roots: ``CHUTES_API_ROOT``, else
the validator checkout under ``CHUTES_CROSS_REPO_ROOT`` or beside this checkout; and
``CHUTES_SANDBOXES_ROOT``, the sandbox client's checkout, whose rows run only when it is set.
"""

from __future__ import annotations

import configparser
import os
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
COMMON = "src/chutes-sandbox-common/chutes_sandbox_common"
# (owner file, consumer repository, copy path in the consumer, status)
COPIES = (
    # The module: session and record v2, the evaluator and the release envelope.
    (f"{COMMON}/sandbox_session.py", "api", "api/sandbox/session.py", "landed"),
    (
        f"{COMMON}/sandbox_session.py",
        "sandboxes",
        "runners/chutes_sandboxes_runner/sandbox_session.py",
        "landed",
    ),
    # The client package's copy for ``chutes_sandboxes.evidence`` and
    # ``verify``, registered in the client's own copy tool (four copies with the owner).
    (
        f"{COMMON}/sandbox_session.py",
        "sandboxes",
        "src/chutes_sandboxes/sandbox_session.py",
        "landed",
    ),
    (
        f"{COMMON}/sandbox_egress_plan.py",
        "api",
        "api/sandbox/egress_plan.py",
        "landed",
    ),
    (
        f"{COMMON}/sandbox_egress_plan.py",
        "sandboxes",
        "src/chutes_sandboxes/egress_plan.py",
        "landed",
    ),
    # The OpenShell policy compiler, the fence and hosted-policy-v1, one module for
    # the TD, the API, the client, the runner and the verifier. The client's copy sits beside its
    # egress plan copy (the module imports it as ``egress_plan`` there) under its own name, apart
    # from the client's earlier compiler.
    (
        f"{COMMON}/openshell_policy.py",
        "api",
        "api/sandbox/openshell_policy.py",
        "landed",
    ),
    (
        f"{COMMON}/openshell_policy.py",
        "sandboxes",
        "src/chutes_sandboxes/shared_openshell_policy.py",
        "landed",
    ),
)
# The fixture copies: chutes-api copies the v2 vectors and the release envelope; the sandbox
# client copies the intake lines; both copy the shared compiler vectors. A directory row holds
# every file of the owner directory, byte for byte.
RUNNER = "tests/fixtures/sandbox_runner_v1"
FIXTURE_COPIES = (
    (
        "tests/fixtures/sandbox_start_v2_runner.json",
        "api",
        "tests/vectors/sandbox/sandbox_start_v2_runner.json",
        "landed",
    ),
    (
        "tests/fixtures/sandbox_session_v2_runner.json",
        "api",
        "tests/vectors/sandbox/sandbox_session_v2_runner.json",
        "landed",
    ),
    (
        f"{RUNNER}/release_envelope.json",
        "api",
        "tests/vectors/sandbox_runner/release_envelope.json",
        "landed",
    ),
    (
        f"{RUNNER}/intake_lines.jsonl",
        "sandboxes",
        "tests/fixtures/shared/sandbox_runner_v1/intake_lines.jsonl",
        "landed",
    ),
    # The shared compiler vectors (generate_openshell_compiler_vectors.py), which
    # every copy of openshell_policy.py is run against.
    (
        "tests/fixtures/sandbox_openshell_compiler_v1.json",
        "api",
        "tests/vectors/sandbox/sandbox_openshell_compiler_v1.json",
        "landed",
    ),
    (
        "tests/fixtures/sandbox_openshell_compiler_v1.json",
        "sandboxes",
        "tests/fixtures/shared/sandbox_openshell_compiler_v1.json",
        "landed",
    ),
)


# The consumer checkouts: the variable that names one, and its directory name under
# CHUTES_CROSS_REPO_ROOT or beside this checkout (None: the variable alone names it).
CONSUMERS = {
    "api": ("CHUTES_API_ROOT", "chutes-api"),
    "sandboxes": ("CHUTES_SANDBOXES_ROOT", None),
}


def _root(repository: str) -> Path:
    variable, name = CONSUMERS[repository]
    configured = os.environ.get(variable)
    if configured:
        root = Path(configured).expanduser().resolve()
        assert root.is_dir(), f"{variable} does not name a directory: {root}"
        return root
    if name is None:
        pytest.skip(f"{variable} is not set")
    workspace = os.environ.get("CHUTES_CROSS_REPO_ROOT")
    if workspace:
        root = Path(workspace).expanduser().resolve() / name
        assert root.is_dir(), f"CHUTES_CROSS_REPO_ROOT is set but {root} is missing"
        return root
    sibling = REPO.parent / name
    if sibling.is_dir():
        return sibling
    pytest.skip(f"{name} is not configured ({variable})")


def _check(status: str, expected: bytes, copy: Path, equal) -> None:
    present = copy.is_file()
    if status == "landed":
        assert present, f"{copy} is missing"
        assert equal(copy.read_bytes(), expected), f"{copy} differs from its owner"
        return
    assert status == "pending", status
    if present and equal(copy.read_bytes(), expected):
        pytest.fail(f"{copy} now equals its owner: mark the row 'landed'")


@pytest.mark.parametrize(
    "owner,repository,copy,status", COPIES, ids=lambda value: str(value)
)
def test_byte_copies(owner, repository, copy, status):
    source = REPO / owner
    assert source.is_file(), owner
    root = _root(repository)
    _check(status, source.read_bytes(), root / copy, lambda left, right: left == right)


def test_every_copy_row_is_landed_or_pending():
    assert {row[3] for row in COPIES} <= {"landed", "pending"}
    owners = {row[0] for row in COPIES}
    assert owners == {
        f"{COMMON}/sandbox_session.py",
        f"{COMMON}/sandbox_egress_plan.py",
        f"{COMMON}/openshell_policy.py",
    }


def _flake8_line_limit() -> int:
    config = configparser.ConfigParser()
    assert config.read(REPO / ".flake8"), ".flake8 is missing"
    return config.getint("flake8", "max-line-length")


@pytest.mark.parametrize("owner", sorted({row[0] for row in COPIES}))
def test_each_copied_module_fits_the_flake8_line_limit(owner):
    """Every line of a byte-copied module's owner fits the repository's flake8 limit (``.flake8``
    ``max-line-length``; CI's lint runs flake8 over the src packages). A re-wrap after its copies
    land changes every copy's bytes and the client wheel's hash, so the owner is held to the limit
    before it is copied."""
    limit = _flake8_line_limit()
    lines = (REPO / owner).read_text("utf-8").splitlines()
    long = [number for number, line in enumerate(lines, 1) if len(line) > limit]
    assert long == [], f"{owner}: lines over {limit} characters: {long}"


def _tree(path: Path) -> dict:
    return {
        item.relative_to(path).as_posix(): item.read_bytes()
        for item in sorted(path.rglob("*"))
        if item.is_file()
    }


@pytest.mark.parametrize(
    "owner,repository,copy,status", FIXTURE_COPIES, ids=lambda value: str(value)
)
def test_fixture_copies(owner, repository, copy, status):
    source = REPO / owner
    root = _root(repository)
    if source.is_dir():
        expected = _tree(source)
        assert expected, owner
        target = root / copy
        present = target.is_dir()
        actual = _tree(target) if present else {}
        if status == "landed":
            assert present, f"{target} is missing"
            assert actual == expected, f"{target} differs from {owner}"
        elif present and actual == expected:
            pytest.fail(f"{target} now equals its owner: mark the row 'landed'")
        return
    assert source.is_file(), owner
    _check(status, source.read_bytes(), root / copy, lambda left, right: left == right)


def test_every_fixture_copy_row_names_a_d0_file():
    assert {row[3] for row in FIXTURE_COPIES} <= {"landed", "pending"}
    for owner, repository, _, _ in FIXTURE_COPIES:
        assert (REPO / owner).exists(), owner
        assert repository in ("api", "sandboxes")
