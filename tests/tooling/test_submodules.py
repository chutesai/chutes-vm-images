"""The submodules under external/, the committed links into them, and how the build identity, the
GPU source index and the build record treat a checkout with submodules."""

from __future__ import annotations

import importlib.util
import os
import posixpath
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "guest-tools" / "scripts"
SUBMODULES = {
    "external/chutes-attest": "https://github.com/chutesai/chutes-attest.git",
    "external/chutes-guest-boot": "https://github.com/chutesai/chutes-guest-boot.git",
    "external/chutes-key-vault": "https://github.com/chutesai/chutes-key-vault.git",
    "external/chutes-sandbox-runtime": "https://github.com/chutesai/chutes-sandbox-runtime.git",
    "external/chutes-tdx-measure": "https://github.com/chutesai/chutes-tdx-measure.git",
}
# Each committed link and the path it reaches, relative to the repository root.
LINKS = {
    "firmware": "external/chutes-guest-boot/firmware",
    "guest-tools/kernel": "external/chutes-guest-boot/guest-tools/kernel",
    "guest-tools/build-inputs/kernel-7.0.0-30.30.json": (
        "external/chutes-guest-boot/guest-tools/build-inputs/kernel-7.0.0-30.30.json"
    ),
    "guest-tools/build-inputs/kernel-7.0.0-56.56.json": (
        "external/chutes-guest-boot/guest-tools/build-inputs/kernel-7.0.0-56.56.json"
    ),
    "guest-tools/build-inputs/kernel-hwe-7.0.0-28.28.json": (
        "external/chutes-guest-boot/guest-tools/build-inputs/kernel-hwe-7.0.0-28.28.json"
    ),
    "guest-tools/tdx-measure": "external/chutes-tdx-measure/platform-predictor",
    "src/chutes-attest/LICENSE": "external/chutes-attest/LICENSE",
    "src/chutes-attest/NOTICE": "external/chutes-attest/NOTICE",
    "src/chutes-attest/README.md": "external/chutes-attest/README.md",
    "src/chutes-attest/chutes_attest": "external/chutes-attest/chutes_attest",
    "src/chutes-attest/pyproject.toml": "external/chutes-attest/pyproject.toml",
    "src/chutes-key-vault/chutes_key_vault": (
        "external/chutes-key-vault/src/chutes-key-vault/chutes_key_vault"
    ),
    "tests/fixtures/key-vault-guest-common": (
        "external/chutes-key-vault/src/chutes-guest-common/chutes_guest_common"
    ),
}
# The sandbox runtime's package roots, its fixtures and the test helpers the sandbox tests kept here
# import, each a link to the same path in external/chutes-sandbox-runtime.
SANDBOX_RUNTIME_LINKS = (
    "src/chutes-sandbox",
    "src/chutes-sandbox-common",
    "src/chutes-sandbox-egress",
    "src/chutes-sandbox-member",
    "src/chutes-sandboxd",
    "tests/fixtures/generate_openshell_compiler_vectors.py",
    "tests/fixtures/generate_sandbox_fixtures.py",
    "tests/fixtures/generate_sandbox_gpu_spt_vectors.py",
    "tests/fixtures/gvisor",
    "tests/fixtures/h_compat",
    "tests/fixtures/openshell_release_v0_1_10",
    "tests/fixtures/sandbox_egress_plan_v1.json",
    "tests/fixtures/sandbox_gpu_spt_v1.json",
    "tests/fixtures/sandbox_gvisor_vectors.py",
    "tests/fixtures/sandbox_member_v1.json",
    "tests/fixtures/sandbox_openshell_compiler_v1.json",
    "tests/fixtures/sandbox_pin_set_v1.json",
    "tests/fixtures/sandbox_pin_set_v1.pins.yaml",
    "tests/fixtures/sandbox_pin_set_v2.capture.sev-snp.json",
    "tests/fixtures/sandbox_pin_set_v2.json",
    "tests/fixtures/sandbox_pin_set_v2.pins.yaml",
    "tests/fixtures/sandbox_pin_set_v2.provenance.sev-snp.json",
    "tests/fixtures/sandbox_pin_set_v2.provenance.tdx.json",
    "tests/fixtures/sandbox_podman_create_v1.json",
    "tests/fixtures/sandbox_run_spec_vectors_v1.json",
    "tests/fixtures/sandbox_runner_corpus.py",
    "tests/fixtures/sandbox_runner_goldens.py",
    "tests/fixtures/sandbox_runner_scenarios.py",
    "tests/fixtures/sandbox_runner_v1",
    "tests/fixtures/sandbox_runner_v3",
    "tests/fixtures/sandbox_session_v1.json",
    "tests/fixtures/sandbox_session_v2_runner.json",
    "tests/fixtures/sandbox_session_v3.json",
    "tests/fixtures/sandbox_session_v4.json",
    "tests/fixtures/sandbox_start_v1.json",
    "tests/fixtures/sandbox_start_v2_runner.json",
    "tests/fixtures/sandbox_start_v3.json",
    "tests/fixtures/sandbox_start_v4.json",
    "tests/fixtures/sandbox_start_v4_vectors.py",
    "tests/fixtures/sandbox_v3_vectors.py",
    "tests/fixtures/sandbox_v4_vectors.py",
    "tests/fixtures/sandbox_v5_vectors.py",
    "tests/unit/sandbox/__init__.py",
    "tests/unit/sandbox/conftest.py",
    "tests/unit/sandbox/egress/__init__.py",
    "tests/unit/sandbox/fakes.py",
    "tests/unit/sandbox/sandboxd/__init__.py",
    "tests/unit/sandbox/sandboxd/harness.py",
    "tests/unit/sandbox/sandboxd/test_gvisor_files.py",
    "tests/unit/sandbox/sandboxd/test_gvisor_proctree.py",
    "tests/unit/sandbox/test_start.py",
)
LINKS.update({path: f"external/chutes-sandbox-runtime/{path}" for path in SANDBOX_RUNTIME_LINKS})


def _module(name: str, filename: str):
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / filename)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


identity = _module("cpu_build_identity", "cpu-build-identity.py")
build_record = _module("build_record", "build-record.py")
source_index = _module("git_source_index", "git_source_index.py")


def _environment(home: Path | None = None) -> dict[str, str]:
    environment = {
        name: value for name, value in os.environ.items() if not name.startswith("GIT_")
    }
    environment.update(
        {
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_AUTHOR_NAME": "test",
            "GIT_AUTHOR_EMAIL": "test@example.test",
            "GIT_COMMITTER_NAME": "test",
            "GIT_COMMITTER_EMAIL": "test@example.test",
        }
    )
    if home is not None:
        environment["HOME"] = str(home)
    return environment


def _git(cwd: Path, *arguments: str) -> str:
    result = subprocess.run(
        ["git", "-c", "protocol.file.allow=always", "-c", "init.defaultBranch=main", *arguments],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
        env=_environment(),
    )
    return result.stdout.strip()


def _head_entries(mode: str) -> dict[str, str]:
    """``path -> object`` of HEAD's entries with ``mode``."""

    listing = subprocess.run(
        ["git", "-C", str(ROOT), "ls-tree", "-r", "-z", "--full-tree", "HEAD"],
        check=True,
        capture_output=True,
    ).stdout
    entries = {}
    for record in listing.split(b"\0"):
        if record:
            meta, path = record.split(b"\t", 1)
            entry_mode, _kind, object_id = meta.decode().split(" ")
            if entry_mode == mode:
                entries[path.decode()] = object_id
    return entries


# --- this repository ---------------------------------------------------------------------------


def test_gitmodules_names_the_submodule_repositories():
    listing = subprocess.run(
        ["git", "config", "--file", str(ROOT / ".gitmodules"), "--list"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    expected = set()
    for path, url in SUBMODULES.items():
        expected |= {f"submodule.{path}.path={path}", f"submodule.{path}.url={url}"}
    assert set(listing) == expected


def test_head_records_exactly_those_submodules():
    assert set(_head_entries("160000")) == set(SUBMODULES)


def test_every_submodule_is_checked_out_at_its_recorded_commit():
    for path, commit in _head_entries("160000").items():
        head = subprocess.run(
            ["git", "-C", str(ROOT / path), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        assert head == commit, path


def test_every_link_is_relative_and_reaches_a_tracked_path_of_its_submodule():
    links = _head_entries("120000")
    assert set(links) == set(LINKS)
    for path, blob in links.items():
        target = subprocess.run(
            ["git", "-C", str(ROOT), "cat-file", "blob", blob],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        assert not target.startswith("/"), path
        reached = posixpath.normpath(posixpath.join(posixpath.dirname(path), target))
        assert reached == LINKS[path]
        (submodule,) = [name for name in SUBMODULES if reached.startswith(name + "/")]
        inside = reached[len(submodule) + 1 :]
        tracked = subprocess.run(
            ["git", "-C", str(ROOT / submodule), "ls-files", "--", inside],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        assert tracked, path
        assert (ROOT / path).exists(), path


def test_the_source_index_names_the_linked_files_at_their_link_paths():
    files = {
        item.path: item
        for item in source_index.tracked_source_files(ROOT, require_repository_root=True)
    }
    assert "firmware/OVMF.inteltdx.fd" in files
    assert "guest-tools/tdx-measure/Cargo.lock" in files
    assert "src/chutes-attest/chutes_attest/__init__.py" in files
    assert "guest-tools/build-inputs/kernel-7.0.0-30.30.json" in files
    assert not any(path.startswith("external/") for path in files)
    firmware = files["firmware/OVMF.inteltdx.fd"]
    assert (
        firmware.payload
        == (ROOT / "external/chutes-guest-boot/firmware/OVMF.inteltdx.fd").read_bytes()
    )


def test_the_tree_scans_reach_the_linked_trees():
    # Path.rglob does not descend into a directory link; the source scans of the tests use
    # tree_files.rglob_following_links, which does.
    sys.path.insert(0, str(ROOT / "tests" / "unit"))
    try:
        from tree_files import rglob_following_links
    finally:
        sys.path.remove(str(ROOT / "tests" / "unit"))
    package = ROOT / "src/chutes-attest/chutes_attest/__init__.py"
    assert package not in set((ROOT / "src").rglob("*.py"))
    assert package in rglob_following_links(ROOT / "src", "*.py")
    assert ROOT / "guest-tools/tdx-measure/Cargo.toml" in rglob_following_links(ROOT / "guest-tools")


# --- a scratch superproject --------------------------------------------------------------------


@pytest.fixture
def superproject(tmp_path):
    """A repository with one submodule (``external/up``, whose ``.gitignore`` ignores
    ``/target/``) and a committed link ``link`` to its ``a.txt``."""

    upstream = tmp_path / "upstream"
    upstream.mkdir()
    _git(upstream, "init", "-q")
    (upstream / "a.txt").write_text("alpha\n")
    (upstream / ".gitignore").write_text("/target/\n")
    _git(upstream, "add", "-A")
    _git(upstream, "commit", "-q", "-m", "one")
    top = tmp_path / "top"
    top.mkdir()
    _git(top, "init", "-q")
    (top / "README").write_text("top\n")
    _git(top, "submodule", "add", "-q", str(upstream), "external/up")
    os.symlink("external/up/a.txt", top / "link")
    _git(top, "add", "-A")
    _git(top, "commit", "-q", "-m", "top")
    return top, upstream


def _new_upstream_commit(upstream: Path) -> str:
    (upstream / "a.txt").write_text("beta\n")
    _git(upstream, "commit", "-q", "-am", "two")
    return _git(upstream, "rev-parse", "HEAD")


def test_a_checkout_with_its_submodule_at_the_recorded_commit_is_clean(superproject):
    top, _upstream = superproject
    assert identity.submodule_findings(top) == []
    assert identity.tree_findings(top, top / "guest-tools" / "image") == []


def test_an_ignored_file_in_a_submodule_keeps_the_tree_clean(superproject):
    top, _upstream = superproject
    (top / "external/up/target").mkdir()
    (top / "external/up/target/tool").write_text("built\n")
    assert identity.tree_findings(top, top / "guest-tools" / "image") == []


def test_an_ignored_file_in_a_copied_tree_of_a_submodule_is_named(superproject, monkeypatch):
    # The sandbox packages: an image role copies a tree of a submodule, named here directly or by a
    # committed link into it.
    top, _upstream = superproject
    (top / "external/up/target").mkdir()
    os.symlink("external/up/target", top / "copied")
    _git(top, "add", "copied")
    _git(top, "commit", "-q", "-m", "copied")
    monkeypatch.setattr(identity, "COPIED_SOURCE_TREES", ("copied", "external/up/target"))
    assert identity.ignored_copied_files(top, []) == []
    (top / "external/up/target/tool").write_text("built\n")
    assert identity.ignored_copied_files(top, []) == [
        "an ignored file under copied/ (copied/tool)",
        "an ignored file under external/up/target/ (external/up/target/tool)",
    ]


def test_an_uninitialised_submodule_is_not_clean(superproject):
    top, _upstream = superproject
    _git(top, "submodule", "deinit", "-q", "-f", "external/up")
    findings = identity.tree_findings(top, top / "guest-tools" / "image")
    assert findings == [
        "the submodule external/up is not checked out (git submodule update --init --recursive)"
    ]


def test_a_submodule_at_another_commit_is_not_clean(superproject):
    top, upstream = superproject
    recorded = _git(top, "rev-parse", "HEAD:external/up")
    other = _new_upstream_commit(upstream)
    _git(top / "external/up", "fetch", "-q", "origin")
    _git(top / "external/up", "checkout", "-q", other)
    assert identity.submodule_findings(top) == [
        f"the submodule external/up is at {other}, not at the commit HEAD records ({recorded})"
    ]


def test_a_modified_or_untracked_file_in_a_submodule_is_not_clean(superproject):
    top, _upstream = superproject
    (top / "external/up/a.txt").write_text("changed\n")
    assert identity.submodule_findings(top) == [
        "the submodule external/up: a modified tracked file"
    ]
    _git(top / "external/up", "checkout", "-q", "--", "a.txt")
    (top / "external/up/extra.txt").write_text("extra\n")
    assert identity.submodule_findings(top) == ["the submodule external/up: an untracked file"]


def test_untrusted_git_state_in_a_submodule_is_not_clean(superproject):
    top, _upstream = superproject
    _git(top / "external/up", "config", "core.ignoreStat", "true")
    assert identity.submodule_findings(top) == [
        "the submodule external/up: local git settings core.ignorestat"
    ]


def test_the_source_index_reads_a_link_into_a_submodule_from_the_submodule(superproject):
    top, _upstream = superproject
    files = {
        item.path: item.payload
        for item in source_index.tracked_source_files(top, require_repository_root=True)
    }
    assert files == {
        ".gitmodules": (top / ".gitmodules").read_bytes(),
        "README": b"top\n",
        "link": b"alpha\n",
    }


def test_the_source_index_refuses_an_uninitialised_submodule(superproject):
    top, _upstream = superproject
    _git(top, "submodule", "deinit", "-q", "-f", "external/up")
    with pytest.raises(ValueError, match="external/up is not checked out at its recorded commit"):
        source_index.tracked_source_files(top, require_repository_root=True)


def test_the_source_index_refuses_a_link_that_reaches_no_submodule(superproject):
    top, _upstream = superproject
    os.symlink("README", top / "other")
    _git(top, "add", "other")
    with pytest.raises(ValueError, match="contains a symlink: other"):
        source_index.tracked_source_files(top, require_repository_root=True)


def test_the_source_index_refuses_a_link_that_differs_from_its_commit(superproject):
    top, _upstream = superproject
    (top / "link").unlink()
    os.symlink("external/up/.gitignore", top / "link")
    with pytest.raises(ValueError, match="link differs from its commit"):
        source_index.tracked_source_files(top, require_repository_root=True)


def test_the_predictor_commit_follows_a_new_pin_of_its_submodule(tmp_path):
    upstream = tmp_path / "upstream"
    (upstream / "platform-predictor").mkdir(parents=True)
    _git(upstream, "init", "-q")
    (upstream / "platform-predictor/Cargo.toml").write_text("[package]\n")
    _git(upstream, "add", "-A")
    _git(upstream, "commit", "-q", "-m", "one")
    top = tmp_path / "top"
    (top / "guest-tools/scripts").mkdir(parents=True)
    _git(top, "init", "-q")
    (top / "guest-tools/scripts/build-tdx-measure.sh").write_text("#!/bin/sh\n")
    _git(top, "submodule", "add", "-q", str(upstream), "external/chutes-tdx-measure")
    os.symlink(
        "../external/chutes-tdx-measure/platform-predictor", top / "guest-tools/tdx-measure"
    )
    _git(top, "add", "-A")
    _git(top, "commit", "-q", "-m", "top")
    (top / "README").write_text("later\n")
    _git(top, "add", "README")
    _git(top, "commit", "-q", "-m", "unrelated")
    first = _git(top, "rev-parse", "HEAD~1")
    assert build_record.tdx_measure_commit(top) == first
    other = _new_upstream_commit_in(upstream, "platform-predictor/Cargo.toml")
    _git(top / "external/chutes-tdx-measure", "fetch", "-q", "origin")
    _git(top / "external/chutes-tdx-measure", "checkout", "-q", other)
    _git(top, "add", "external/chutes-tdx-measure")
    _git(top, "commit", "-q", "-m", "pin")
    assert build_record.tdx_measure_commit(top) == _git(top, "rev-parse", "HEAD")


def _new_upstream_commit_in(upstream: Path, relative: str) -> str:
    (upstream / relative).write_text("[package]\nname = 'changed'\n")
    _git(upstream, "commit", "-q", "-am", "two")
    return _git(upstream, "rev-parse", "HEAD")
