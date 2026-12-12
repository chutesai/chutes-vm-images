#!/usr/bin/env python3
"""Record the build identity of a managed CPU-family guest image.

The first play of cpu-tee-vm.yml runs this on the build host for every managed build and writes
``<base>.build-identity.json`` (``chutes.cpu-build-identity`` v1), which guest-image-provenance.py
embeds as the provenance's ``build_identity``: the source commit and ``tree_clean``, the digest of the
committed CPU build-input lock, the baked trust anchors and ``dev_identity``.
docs/measurements.md#build-identity states the ``tree_clean`` and ``dev_identity`` rules.

``owner-vm-stage0`` records ``chutes.owner-vm-stage0-build-identity`` v1 under the same source rules,
with stage 0's anchors and a ``development`` or ``production`` channel.

**The GPU pipeline's git gate** (``cpu-build-identity.py ignored-copied-files --repository-root DIR``,
which a GPU build runs by hand before its source stage, ``docs/building-images.md#stages``) prints,
one per line, the git-ignored files ``tree_clean`` counts under the source trees the image roles copy
(``ignored_copied_files``) and exits 1 when there is any. It writes nothing.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import subprocess  # nosec B404 - fixed git argv, never a shell
import sys
import tempfile
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]
from cryptography.exceptions import UnsupportedAlgorithm
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec

SCHEMA = "chutes.cpu-build-identity"
VERSION = 1
STAGE0_SCHEMA = "chutes.owner-vm-stage0-build-identity"
STAGE0_COMMAND = "owner-vm-stage0"
IGNORED_COMMAND = "ignored-copied-files"
STAGE0_RELEASE_RE = re.compile(r"s0-[0-9A-Za-z][0-9A-Za-z.-]{0,62}")
# development (development keys and validator) or production (the site's builds with its keys).
STAGE0_CHANNELS = ("development", "production")
REPOSITORY = "chutes-vm-images"
LOCK_SCHEMA = "chutes.cpu-build-inputs"
# The only place a build's inventory may live, and a directory whose ignored files count
# against ``tree_clean``.
ANSIBLE_GUEST = "ansible/guest"
PLAYBOOK_DIRECTORY = "ansible/guest/playbooks"
# The committed CPU build-input locks (``cpu-<source_identity>.json``) and the build's own output
# directory, the only one excluded from ``tree_clean``'s untracked and ignored listings.
LOCK_DIRECTORY = "guest-tools/build-inputs"
OUTPUT_DIRECTORY = "out"
# Source trees image roles copy by directory: a git-ignored file there lands in the image, so it
# counts against ``tree_clean``. A role that copies another tree adds it here. The sandbox packages
# are committed links into external/chutes-sandbox-runtime, whose trees the sandbox-node role
# copies; ignored_copied_files lists them in that submodule.
COPIED_SOURCE_TREES = (
    ANSIBLE_GUEST,
    "nvevidence/chutes_nvevidence",
    "src/chutes-agent/chutes_agent",
    "src/chutes-owner-vm-stage0/chutes_owner_vm_stage0",
    "src/chutes-provision/chutes_provision",
    "src/chutes-sandbox/chutes_sandbox",
    "src/chutes-sandbox-common/chutes_sandbox_common",
    "src/chutes-sandbox-egress/chutes_sandbox_egress",
    "src/chutes-sandbox-member/chutes_sandbox_member",
    "src/chutes-sandboxd/chutes_sandboxd",
    "src/chutes-storage-node/chutes_storage_node",
    "src/chutes-vm-guest/chutes_vm_guest",
    "src/chutes-guest-services",
    "src/chutes-guest-common",
)
# How many ignored files one finding names before it counts the rest.
NAMED_IGNORED_FILES = 8
# Ansible writes bytecode beside each plugin it loads and Python prefers it to the source when time and
# size match, so builds run with PYTHONDONTWRITEBYTECODE=1 and the finding says so.
PLUGIN_BYTECODE = "_plugins/__pycache__/"
PLUGIN_BYTECODE_REMEDY = (
    "Ansible writes bytecode beside the plugins it loads: remove it and start the build with "
    "PYTHONDONTWRITEBYTECODE=1"
)
SOURCE_IDENTITY_RE = re.compile(r"[0-9A-Za-z][0-9A-Za-z.+-]*")
ROLE_DEFAULTS = "ansible/guest/roles/chutes-agent/defaults/main.yml"
# The effective values ``dev_identity`` compares with the committed inventory (not ``validator_base_url``).
IDENTITY_KEYS = ("validator", "validator_socket_url", "validator_registry")
HEADER_KEY = "chutes_send_client_cert_header"
# The grammar the chutes-agent role asserts before it bakes each value
# (roles/chutes-agent/tasks/main.yml) and chutes_agent.measured_validator applies at start.
MANAGED_CONTROL_URL_RE = re.compile(r"https://[A-Za-z0-9.-]+(?::[0-9]+)?")
VALIDATOR_SS58_RE = re.compile(r"5[1-9A-HJ-NP-Za-km-z]{47}")
VALIDATOR_SOCKET_URL_RE = re.compile(r"wss://[A-Za-z0-9.-]+(?::[0-9]+)?")
VALIDATOR_REGISTRY_RE = re.compile(r"[A-Za-z0-9.-]+(?::[0-9]+)?")
COMMIT_RE = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
# The dev-anchor deny list and the owner-VM stage 0's production anchor check (managed builds read
# the deny list too), beside this tool.
STAGE0_ANCHORS_MODULE = "owner_vm_stage0_anchors.py"
# Only the committed .gitignore files apply: an untracked one makes the tree dirty and a modified one is
# a modified tracked file. A builder's global or .git/info/exclude patterns never hide a file.
_COMMITTED_EXCLUDES = "--exclude-per-directory=.gitignore"
_MISSING = object()
# git runs with no inherited GIT_* variable, no system or global configuration and replace refs ignored;
# the settings below turn off fsmonitor, hooks, untracked cache, split index and line-ending conversion.
# safe.directory=* because global configuration (a builder's own entry) is off.
_GIT_ENVIRONMENT = {
    "GIT_NO_REPLACE_OBJECTS": "1",
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_TERMINAL_PROMPT": "0",
}
_GIT_SETTINGS = (
    "-c",
    "core.fsmonitor=false",
    "-c",
    "core.hooksPath=/dev/null",
    "-c",
    "core.untrackedCache=false",
    "-c",
    "core.splitIndex=false",
    "-c",
    "core.autocrlf=false",
    "-c",
    "safe.directory=*",
)
# Repository state that substitutes objects or history, or changes what status and ls-files report: the
# tree is then not clean. Paths are in the common git directory.
_UNTRUSTED_GIT_FILES = (
    "objects/info/alternates",
    "objects/info/http-alternates",
    "info/grafts",
    "shallow",
    "info/attributes",
)
_UNTRUSTED_GIT_CONFIG = re.compile(
    r"(core\.(attributesfile|excludesfile|ignorestat|trustctime|checkstat|sparsecheckout"
    r"|sparsecheckoutcone|worktree)|include\..*|includeif\..*|filter\..*|index\..*"
    r"|extensions\.worktreeconfig|diff\.ignoresubmodules|submodule\..*\.ignore)",
    re.IGNORECASE,
)


def canonical_bytes(document: dict[str, Any]) -> bytes:
    return (
        json.dumps(
            document,
            ensure_ascii=True,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("ascii")
        + b"\n"
    )


def ansible_bool(value: Any) -> bool:
    """Ansible's ``bool`` filter: ``yes``/``on``/``1``/``true`` (any case) and 1 are true."""

    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.lower() in {"yes", "on", "1", "true"}
    return value == 1


def _git_environment() -> dict[str, str]:
    environment = {
        name: value for name, value in os.environ.items() if not name.startswith("GIT_")
    }
    environment.update(_GIT_ENVIRONMENT)
    return environment


def _git(repository: Path, *arguments: str) -> bytes:
    result = subprocess.run(  # nosec B603 B607 - fixed argv
        [
            "git",
            "--no-optional-locks",
            *_GIT_SETTINGS,
            "-C",
            str(repository),
            *arguments,
        ],
        check=False,
        capture_output=True,
        timeout=120,
        env=_git_environment(),
    )
    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        raise ValueError(f"git {arguments[0]} failed in {repository}: {detail}")
    return result.stdout


def repository_root(path: Path) -> Path:
    root = path.resolve()
    top = Path(_git(root, "rev-parse", "--show-toplevel").decode().strip()).resolve()
    if top != root:
        raise ValueError(f"{path} is not the top level of its git repository ({top})")
    return root


def source_commit(repository: Path) -> str:
    commit = _git(repository, "rev-parse", "--verify", "HEAD").decode().strip()
    if not COMMIT_RE.fullmatch(commit):
        raise ValueError(f"git HEAD is not a full commit id: {commit!r}")
    return commit


def _relative_inside(path: Path, repository: Path) -> str | None:
    resolved = path.resolve()
    if resolved == repository or not resolved.is_relative_to(repository):
        return None
    return resolved.relative_to(repository).as_posix()


def require_playbook_checkout(repository: Path, playbook_dir: Path) -> None:
    """``repository`` is the checkout whose playbook runs the build: an extra-var can re-point
    ``repo_root``, but not Ansible's ``playbook_dir``."""

    expected = (repository / PLAYBOOK_DIRECTORY).resolve()
    if playbook_dir.resolve() != expected:
        raise ValueError(
            f"the build's playbook directory {playbook_dir} is not {expected}: the build identity "
            "judges the checkout whose playbook runs the build"
        )


def _output_exclusion(repository: Path, build_output_dir: Path) -> list[str]:
    """The pathspec excluding the build's own outputs: only ``out/`` or a directory under it. An
    output directory elsewhere in the checkout excludes nothing (an extra-var pointing it at a source
    directory must not hide that directory's untracked files)."""

    output = _relative_inside(build_output_dir, repository)
    if output is None or not (
        output == OUTPUT_DIRECTORY or output.startswith(OUTPUT_DIRECTORY + "/")
    ):
        return []
    return [f":(exclude){output}"]


def _flagged_entries(repository: Path) -> list[bytes]:
    """Tracked entries ``git status`` does not compare with the work tree: assume-unchanged (a
    lowercase ``git ls-files -v`` tag) and skip-worktree (``S``)."""

    return [
        entry
        for entry in _git(repository, "ls-files", "-v", "-z").split(b"\0")
        if entry and (entry[:1].islower() or entry[:1] == b"S")
    ]


def untrusted_git_state(repository: Path, *, submodule: bool = False) -> list[str]:
    """Git state that substitutes objects or history or changes what status and ls-files report, by
    name. A ``submodule``'s own ``core.worktree`` (git sets it to the submodule's work tree) is expected.
    """

    common = Path(
        _git(repository, "rev-parse", "--path-format=absolute", "--git-common-dir")
        .decode()
        .strip()
    )
    findings = [
        f".git/{name}"
        for name in _UNTRUSTED_GIT_FILES
        if (common / name).exists()
        and (name != "info/attributes" or (common / name).read_bytes().strip())
    ]
    if _git(repository, "for-each-ref", "--format=%(refname)", "refs/replace/").strip():
        findings.append("replace refs (refs/replace/)")
    if _git(repository, "rev-parse", "--is-shallow-repository").strip() != b"false":
        findings.append("a shallow history")
    settings = sorted(
        {
            name
            for name in _git(repository, "config", "--local", "--list", "--name-only")
            .decode("utf-8", errors="replace")
            .splitlines()
            if _UNTRUSTED_GIT_CONFIG.fullmatch(name)
        }
    )
    if submodule and "core.worktree" in settings:
        git_dir = Path(
            _git(repository, "rev-parse", "--path-format=absolute", "--git-dir")
            .decode()
            .strip()
        )
        values = (
            _git(repository, "config", "--local", "--get-all", "core.worktree")
            .decode("utf-8", errors="replace")
            .splitlines()
        )
        if len(values) == 1 and (git_dir / values[0]).resolve() == repository.resolve():
            settings.remove("core.worktree")
    if settings:
        findings.append("local git settings " + ", ".join(settings))
    return findings


def head_gitlinks(repository: Path) -> list[tuple[str, str]]:
    """``(path, commit)`` of every submodule ``HEAD`` records (its gitlink entries)."""

    links = []
    for record in _git(repository, "ls-tree", "-r", "-z", "--full-tree", "HEAD").split(
        b"\0"
    ):
        if not record:
            continue
        meta, path = record.split(b"\t", 1)
        mode, _kind, object_id = meta.decode("ascii").split(" ")
        if mode == "160000":
            links.append((path.decode("utf-8", errors="replace"), object_id))
    return links


def _work_tree_findings(repository: Path, excluded: list[str]) -> list[str]:
    """A modified tracked file (also one flagged assume-unchanged or skip-worktree), an untracked
    ``.gitignore`` anywhere (it could hide untracked files) and an untracked file outside
    ``excluded``, by the committed ``.gitignore`` rules."""

    findings = []
    if _git(
        repository, "status", "--porcelain=v1", "--untracked-files=no", "-z", "--", "."
    ):
        findings.append("a modified tracked file")
    if _flagged_entries(repository):
        findings.append("a tracked file flagged assume-unchanged or skip-worktree")
    # No exclude option: every untracked .gitignore, also one that ignores itself or sits in an ignored
    # directory.
    if _git(
        repository,
        "ls-files",
        "--others",
        "-z",
        "--",
        ":(glob)**/.gitignore",
        *excluded,
    ):
        findings.append("an untracked .gitignore")
    if _git(
        repository,
        "ls-files",
        "--others",
        _COMMITTED_EXCLUDES,
        "-z",
        "--",
        ".",
        *excluded,
    ):
        findings.append("an untracked file")
    return findings


def submodule_findings(repository: Path, prefix: str = "") -> list[str]:
    """Why a submodule ``HEAD`` records is not clean (``[]`` when every one is), recursively: not
    checked out, not at the recorded commit, or a finding in its own work tree or git state."""

    findings = []
    for path, commit in head_gitlinks(repository):
        name = prefix + path
        work = repository / path
        top = None
        if work.is_dir() and not work.is_symlink():
            try:
                top = Path(
                    _git(work, "rev-parse", "--show-toplevel").decode().strip()
                ).resolve()
            except ValueError:
                top = None
        if top != work.resolve():
            findings.append(
                f"the submodule {name} is not checked out (git submodule update --init --recursive)"
            )
            continue
        try:
            head = _git(work, "rev-parse", "--verify", "HEAD").decode().strip()
        except ValueError:
            head = "no commit"
        if head != commit:
            findings.append(
                f"the submodule {name} is at {head}, not at the commit HEAD records ({commit})"
            )
        inner = untrusted_git_state(work, submodule=True) + _work_tree_findings(work, [])
        findings.extend(f"the submodule {name}: {finding}" for finding in inner)
        findings.extend(submodule_findings(work, prefix=name + "/"))
    return findings


def _printable_paths(listing: bytes) -> list[str]:
    return [
        "".join(
            character if character.isprintable() else "?"
            for character in entry.decode("utf-8", errors="replace")
        )
        for entry in listing.split(b"\0")
        if entry
    ]


def _submodule_location(repository: Path, tree: str, gitlinks: list[str]) -> tuple[str, str] | None:
    """``(submodule, path inside it)`` when ``tree``, followed through committed links, lies in a
    submodule ``HEAD`` records; ``None`` otherwise."""

    try:
        reached = (repository / tree).resolve().relative_to(repository.resolve()).as_posix()
    except ValueError:
        return None
    for path in gitlinks:
        if reached.startswith(path + "/"):
            return path, reached[len(path) + 1 :]
    return None


def ignored_copied_files(repository: Path, excluded: list[str]) -> list[str]:
    """One finding per tree of ``COPIED_SOURCE_TREES`` holding a file the committed ``.gitignore``
    rules ignore, naming the files; ``excluded`` is the build's own output directory. A tree in a
    submodule (also through a committed link) is listed in that submodule, by its committed
    ``.gitignore`` rules, and its files are named under the tree's path here."""

    gitlinks = [path for path, _commit in head_gitlinks(repository)]
    located = {
        tree: _submodule_location(repository, tree, gitlinks) for tree in COPIED_SOURCE_TREES
    }
    own = [tree for tree, location in located.items() if location is None]
    ignored = _printable_paths(
        _git(
            repository,
            "ls-files",
            "--others",
            "--ignored",
            _COMMITTED_EXCLUDES,
            "-z",
            "--",
            *own,
            *excluded,
        )
    )
    for tree, location in located.items():
        if location is None:
            continue
        submodule, inside = location
        # One not checked out holds nothing to copy; submodule_findings names it.
        if not (repository / submodule / ".git").exists():
            continue
        listing = _git(
            repository / submodule,
            "ls-files",
            "--others",
            "--ignored",
            _COMMITTED_EXCLUDES,
            "-z",
            "--",
            inside,
        )
        ignored.extend(
            tree + path[len(inside) :]
            for path in _printable_paths(listing)
            if path.startswith(inside + "/")
        )
    findings = []
    for tree in COPIED_SOURCE_TREES:
        inside = [path for path in ignored if path.startswith(tree + "/")]
        if not inside:
            continue
        named = ", ".join(inside[:NAMED_IGNORED_FILES])
        if len(inside) > NAMED_IGNORED_FILES:
            named += f", and {len(inside) - NAMED_IGNORED_FILES} more"
        if tree == ANSIBLE_GUEST and any(PLUGIN_BYTECODE in path for path in inside):
            named += f"; {PLUGIN_BYTECODE_REMEDY}"
        findings.append(f"an ignored file under {tree}/ ({named})")
    return findings


def tree_findings(repository: Path, build_output_dir: Path) -> list[str]:
    """Why the tree is not clean (``[]`` when it is)."""

    findings = untrusted_git_state(repository)
    excluded = _output_exclusion(repository, build_output_dir)
    findings.extend(_work_tree_findings(repository, excluded))
    findings.extend(ignored_copied_files(repository, excluded))
    findings.extend(submodule_findings(repository))
    return findings


def tree_clean(repository: Path, build_output_dir: Path) -> bool:
    """No finding of ``tree_findings``."""

    return not tree_findings(repository, build_output_dir)


def committed_lock(repository: Path, lock_path: Path) -> bytes:
    """The bytes of the committed CPU build-input lock: ``lock_path`` must be this repository's
    ``guest-tools/build-inputs/cpu-<source_identity>.json`` with exactly ``HEAD``'s bytes (so also no
    change ``git status`` cannot see)."""

    payload = _read_input(str(lock_path), "the CPU build-input lock")
    try:
        lock = json.loads(payload)
    except ValueError as exc:
        raise ValueError(f"{lock_path} is not a {LOCK_SCHEMA} v1 lock") from exc
    if (
        not isinstance(lock, dict)
        or lock.get("schema") != LOCK_SCHEMA
        or lock.get("version") != 1
    ):
        raise ValueError(f"{lock_path} is not a {LOCK_SCHEMA} v1 lock")
    identity = lock.get("source_identity")
    if not isinstance(identity, str) or not SOURCE_IDENTITY_RE.fullmatch(identity):
        raise ValueError(f"{lock_path} names no valid source_identity")
    relative = f"{LOCK_DIRECTORY}/cpu-{identity}.json"
    if lock_path.resolve() != (repository / relative).resolve():
        raise ValueError(
            f"the CPU build-input lock {lock_path} is not this repository's committed {relative}"
        )
    try:
        committed = _git(repository, "cat-file", "blob", f"HEAD:{relative}")
    except ValueError as exc:
        raise ValueError(
            f"the CPU build-input lock {relative} is not committed at HEAD"
        ) from exc
    if payload != committed:
        raise ValueError(f"the CPU build-input lock {relative} differs from HEAD's")
    return payload


def committed_inventory_vars(repository: Path, inventory: Path) -> dict[str, Any]:
    """The run's inventory ``all.vars``, read from disk because extra-vars shadow Ansible's variables,
    when it is a tracked, unmodified file under ``ansible/guest/``; ``{}`` (no committed identity) when
    it is untracked, ignored or modified. An inventory anywhere else is refused."""

    resolved = inventory.resolve()
    if not resolved.is_relative_to((repository / ANSIBLE_GUEST).resolve()):
        raise ValueError(
            f"the build inventory {inventory} is outside {repository / ANSIBLE_GUEST}: only "
            "an ansible/guest inventory of this repository defines a build's validator identity"
        )
    if not resolved.is_file():
        raise ValueError(f"the build inventory {inventory} is not a file")
    relative = resolved.relative_to(repository).as_posix()
    tracked = _git(repository, "ls-files", "-z", "--", relative)
    changed = _git(
        repository,
        "status",
        "--porcelain=v1",
        "--untracked-files=all",
        "--ignored=matching",
        "-z",
        "--",
        relative,
    )
    if tracked != relative.encode() + b"\0" or changed:
        return {}
    document = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    group = document.get("all") if isinstance(document, dict) else None
    variables = group.get("vars", {}) if isinstance(group, dict) else None
    if not isinstance(variables, dict):
        raise ValueError(f"{inventory}: not a YAML inventory with an all.vars mapping")
    return variables


def role_defaults(repository: Path) -> dict[str, Any]:
    document = yaml.safe_load((repository / ROLE_DEFAULTS).read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError(f"{ROLE_DEFAULTS} is not a YAML mapping")
    return document


def dev_identity(
    effective: dict[str, Any], committed: dict[str, Any], defaults: dict[str, Any]
) -> bool:
    """True when any effective identity value differs from the committed inventory's, or from the
    role default for a key it does not set (the ``IDENTITY_KEYS`` have none, so a missing one differs)."""

    for key in IDENTITY_KEYS:
        reference = committed.get(key, defaults.get(key, _MISSING))
        if not isinstance(reference, str) or reference != effective[key]:
            return True
    header = committed.get(HEADER_KEY, defaults.get(HEADER_KEY, _MISSING))
    if header is _MISSING:
        return True
    return ansible_bool(header) != ansible_bool(effective[HEADER_KEY])


def _read_input(value: str, label: str) -> bytes:
    if not value:
        raise ValueError(f"{label} is required and was not supplied")
    path = Path(value)
    if not path.is_file():
        raise ValueError(f"{label} must name an existing file: {value}")
    return path.read_bytes()


def launch_key_identity(value: str) -> tuple[str, str]:
    """(sha256 of the P-256 SubjectPublicKeyInfo DER, sha256 of the PEM file)."""

    payload = _read_input(value, "the validator launch public key")
    key = serialization.load_pem_public_key(payload)
    if not isinstance(key, ec.EllipticCurvePublicKey) or not isinstance(
        key.curve, ec.SECP256R1
    ):
        raise ValueError("the validator launch public key must be P-256")
    spki = key.public_bytes(
        serialization.Encoding.DER,
        serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    return hashlib.sha256(spki).hexdigest(), hashlib.sha256(payload).hexdigest()


def public_key_id(payload: bytes) -> str | None:
    """sha256 of a PEM public key's SubjectPublicKeyInfo DER (any key type); ``None`` when the bytes
    are not a PEM public key. A re-encoded copy of a key keeps its id."""

    try:
        key = serialization.load_pem_public_key(payload)
    except (ValueError, TypeError, UnsupportedAlgorithm):
        return None
    return hashlib.sha256(
        key.public_bytes(
            serialization.Encoding.DER,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    ).hexdigest()


def _require(value: str, pattern: re.Pattern[str], label: str) -> str:
    if not pattern.fullmatch(value):
        raise ValueError(
            f"{label} does not match the chutes-agent role grammar: {value!r}"
        )
    return value


def managed_dev_anchors(
    repository: Path,
    anchors: dict[str, Any],
    *,
    validator_ca_pem: bytes | None,
    cosign_public_key_pem: bytes,
    send_client_cert_header: bool,
) -> list[str]:
    """The baked anchors ``HEAD``'s dev-anchor deny list names (a differing working copy is already a
    dirty tree). A missing deny list is a hit, since it cannot clear an anchor; a malformed one refuses.
    """

    check = _stage0_anchors_module()
    payload = head_file(repository, check.DENY_LIST_PATH)
    if payload is None:
        return [f"no committed dev-anchor deny list ({check.DENY_LIST_PATH})"]
    return check.managed_dev_anchor_hits(
        anchors,
        check.load_deny_list(payload),
        validator_ca_pem=validator_ca_pem,
        cosign_public_key_id=public_key_id(cosign_public_key_pem),
        send_client_cert_header=send_client_cert_header,
    )


def build_identity(
    *,
    repository: Path,
    playbook_dir: Path,
    build_output_dir: Path,
    build_inputs_lock: Path,
    inventory: Path,
    launch_public_key: str,
    validator_ca: str,
    cosign_public_key: str,
    managed_control_url: str,
    validator: str,
    validator_socket_url: str,
    validator_registry: str,
    send_client_cert_header: bool,
) -> dict[str, Any]:
    """The ``chutes.cpu-build-identity`` v1 document; ``validator_ca`` empty = CA-less build."""

    root = repository_root(repository)
    require_playbook_checkout(root, playbook_dir)
    lock_payload = committed_lock(root, build_inputs_lock)
    launch_key_id, launch_key_sha256 = launch_key_identity(launch_public_key)
    effective = {
        "validator": _require(validator, VALIDATOR_SS58_RE, "validator"),
        "validator_socket_url": _require(
            validator_socket_url, VALIDATOR_SOCKET_URL_RE, "validator_socket_url"
        ),
        "validator_registry": _require(
            validator_registry, VALIDATOR_REGISTRY_RE, "validator_registry"
        ),
        HEADER_KEY: send_client_cert_header,
    }
    commit = source_commit(root)
    findings = tree_findings(root, build_output_dir)
    clean = not findings
    validator_ca_pem = (
        _read_input(validator_ca, "the validator CA") if validator_ca else None
    )
    cosign_public_key_pem = _read_input(cosign_public_key, "the cosign public key")
    anchors = {
        "launch_public_key_id": launch_key_id,
        "launch_public_key_sha256": launch_key_sha256,
        "validator_ca_sha256": (
            hashlib.sha256(validator_ca_pem).hexdigest()
            if validator_ca_pem is not None
            else None
        ),
        "cosign_public_key_sha256": hashlib.sha256(cosign_public_key_pem).hexdigest(),
        "managed_control_url": _require(
            managed_control_url,
            MANAGED_CONTROL_URL_RE,
            "chutes_managed_control_url",
        ),
        "validator_ss58": effective["validator"],
        "validator_socket_url": effective["validator_socket_url"],
        "validator_registry": effective["validator_registry"],
    }
    reasons = []
    if dev_identity(
        effective, committed_inventory_vars(root, inventory), role_defaults(root)
    ):
        reasons.append("the validator identity differs from the committed inventory")
    hits = managed_dev_anchors(
        root,
        anchors,
        validator_ca_pem=validator_ca_pem,
        cosign_public_key_pem=cosign_public_key_pem,
        send_client_cert_header=send_client_cert_header,
    )
    if hits:
        reasons.append("dev anchors: " + ", ".join(hits))
    if not clean:
        reasons.append("the source tree is not clean: " + ", ".join(findings))
    if reasons:
        print(f"dev_identity true: {'; '.join(reasons)}", file=sys.stderr)
    return {
        "schema": SCHEMA,
        "version": VERSION,
        "source": {
            "repository": REPOSITORY,
            "commit": commit,
            "tree_clean": clean,
        },
        "build_inputs_sha256": hashlib.sha256(lock_payload).hexdigest(),
        "trust_anchors": anchors,
        "dev_identity": bool(reasons),
    }


def _optional_digest(value: str, label: str) -> str | None:
    return hashlib.sha256(_read_input(value, label)).hexdigest() if value else None


def head_file(repository: Path, relative: str) -> bytes | None:
    """``relative``'s bytes at ``HEAD`` (``None`` when ``HEAD`` has no such file)."""

    try:
        return _git(repository, "cat-file", "blob", f"HEAD:{relative}")
    except ValueError:
        return None


def committed_file(repository: Path, relative: str) -> bytes | None:
    """``head_file``, and the working copy must hold exactly those bytes."""

    committed = head_file(repository, relative)
    if committed is None:
        return None
    path = repository / relative
    if not path.is_file() or path.read_bytes() != committed:
        raise ValueError(f"{relative} differs from HEAD's")
    return committed


def _stage0_anchors_module() -> Any:
    path = Path(__file__).resolve().with_name(STAGE0_ANCHORS_MODULE)
    spec = importlib.util.spec_from_file_location("owner_vm_stage0_anchors", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load the stage-0 production anchor check {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def require_stage0_production_anchors(
    repository: Path,
    anchors: dict[str, Any],
    backend: str,
    api_ca_pem: bytes | None,
) -> None:
    """A production stage 0 bakes no dev anchor and exactly the committed reference's anchors
    for its backend (``owner_vm_stage0_anchors.require_production_anchors``, over ``HEAD``'s files).
    """

    check = _stage0_anchors_module()
    check.require_production_anchors(
        anchors,
        backend,
        reference=committed_file(repository, check.REFERENCE_PATH),
        deny_list=committed_file(repository, check.DENY_LIST_PATH),
        api_ca_pem=api_ca_pem,
    )


def stage0_build_identity(
    *,
    repository: Path,
    playbook_dir: Path,
    build_output_dir: Path,
    build_inputs_lock: Path,
    release: str,
    backend: str,
    tee_type: str,
    channel: str,
    claim_token_keys: list[str],
    launch_public_key: str,
    api_ca: str,
    managed_control_url: str,
) -> dict[str, Any]:
    """The ``chutes.owner-vm-stage0-build-identity`` v1 document. Stage 0 bakes no CA for the store it
    fetches the owner's image from: the image's digests and AEAD carry its integrity, not the channel."""

    if not STAGE0_RELEASE_RE.fullmatch(release):
        raise ValueError(f"the stage-0 release is not s0-...: {release!r}")
    if backend not in ("bare-metal", "gcp") or tee_type not in ("tdx", "sev-snp"):
        raise ValueError(f"unknown stage-0 backend or TEE: {backend!r}, {tee_type!r}")
    if channel not in STAGE0_CHANNELS:
        raise ValueError(
            f"the stage-0 channel is development or production: {channel!r}"
        )
    root = repository_root(repository)
    require_playbook_checkout(root, playbook_dir)
    lock_payload = committed_lock(root, build_inputs_lock)
    if not claim_token_keys:
        raise ValueError("stage 0 bakes at least one claim-token key")
    keys = []
    for path in claim_token_keys:
        key_id, key_sha256 = launch_key_identity(path)
        keys.append({"key_id": key_id, "sha256": key_sha256})
    keys.sort(key=lambda key: key["key_id"])
    if len({key["key_id"] for key in keys}) != len(keys):
        raise ValueError("a claim-token key is named twice")
    if backend == "bare-metal":
        launch_key_id, launch_key_sha256 = launch_key_identity(launch_public_key)
        api_ca_sha256 = _optional_digest(api_ca, "the managed-control API CA")
        if api_ca_sha256 is None:
            raise ValueError("a bare-metal stage 0 bakes the managed-control API CA")
        control_url = _require(
            managed_control_url, MANAGED_CONTROL_URL_RE, "chutes_managed_control_url"
        )
    else:
        if launch_public_key or api_ca or managed_control_url:
            raise ValueError(
                "a GCP stage 0 bakes no launch key, API CA or managed-control URL"
            )
        launch_key_id = launch_key_sha256 = api_ca_sha256 = control_url = None
    findings = tree_findings(root, build_output_dir)
    clean = not findings
    if channel == "production" and not clean:
        raise ValueError(
            "a production stage 0 is built from a clean tree: "
            + ", ".join(findings)
        )
    anchors = {
        "claim_token_keys": keys,
        "launch_public_key_id": launch_key_id,
        "launch_public_key_sha256": launch_key_sha256,
        "api_ca_sha256": api_ca_sha256,
        "managed_control_url": control_url,
    }
    if channel == "production":
        require_stage0_production_anchors(
            root,
            anchors,
            backend,
            (
                _read_input(api_ca, "the managed-control API CA")
                if backend == "bare-metal"
                else None
            ),
        )
    return {
        "schema": STAGE0_SCHEMA,
        "version": VERSION,
        "source": {
            "repository": REPOSITORY,
            "commit": source_commit(root),
            "tree_clean": clean,
        },
        "build_inputs_sha256": hashlib.sha256(lock_payload).hexdigest(),
        "stage0": {
            "release": release,
            "backend": backend,
            "tee_type": tee_type,
            "channel": channel,
        },
        "trust_anchors": anchors,
        "dev_identity": channel == "development",
    }


def stage0_main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="cpu-build-identity.py owner-vm-stage0",
        description="Record the build identity of an owner-VM stage-0 image.",
    )
    parser.add_argument("--repository-root", required=True, type=Path)
    parser.add_argument("--playbook-dir", required=True, type=Path)
    parser.add_argument("--build-output-dir", required=True, type=Path)
    parser.add_argument("--build-inputs-lock", required=True, type=Path)
    parser.add_argument("--release", required=True)
    parser.add_argument("--backend", required=True)
    parser.add_argument("--tee-type", required=True)
    parser.add_argument("--channel", required=True)
    parser.add_argument("--claim-token-key", action="append", default=[])
    parser.add_argument(
        "--launch-public-key", required=True, help="bare metal; empty on GCP"
    )
    parser.add_argument("--api-ca", required=True, help="bare metal; empty on GCP")
    parser.add_argument(
        "--managed-control-url", required=True, help="bare metal; empty on GCP"
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    document = stage0_build_identity(
        repository=args.repository_root,
        playbook_dir=args.playbook_dir,
        build_output_dir=args.build_output_dir,
        build_inputs_lock=args.build_inputs_lock,
        release=args.release,
        backend=args.backend,
        tee_type=args.tee_type,
        channel=args.channel,
        claim_token_keys=args.claim_token_key,
        launch_public_key=args.launch_public_key,
        api_ca=args.api_ca,
        managed_control_url=args.managed_control_url,
    )
    write_atomic(args.output, canonical_bytes(document))
    print(args.output)
    return 0


def ignored_main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog=f"cpu-build-identity.py {IGNORED_COMMAND}",
        description="List the git-ignored files under the source trees the image roles copy.",
    )
    parser.add_argument("--repository-root", required=True, type=Path)
    args = parser.parse_args(argv)
    findings = ignored_copied_files(repository_root(args.repository_root), [])
    for finding in findings:
        print(finding)
    return 1 if findings else 0


def write_atomic(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as outfile:
            outfile.write(payload)
            outfile.flush()
            os.fsync(outfile.fileno())
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def _bool_argument(value: str) -> bool:
    if value not in {"true", "false"}:
        raise argparse.ArgumentTypeError("expected true or false")
    return value == "true"


def main(argv: list[str] | None = None) -> int:
    arguments = sys.argv[1:] if argv is None else list(argv)
    if arguments[:1] == [STAGE0_COMMAND]:
        return stage0_main(arguments[1:])
    if arguments[:1] == [IGNORED_COMMAND]:
        return ignored_main(arguments[1:])
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repository-root", required=True, type=Path)
    parser.add_argument(
        "--playbook-dir",
        required=True,
        type=Path,
        help="Ansible's playbook_dir: the repository root must contain it as ansible/guest/playbooks",
    )
    parser.add_argument("--build-output-dir", required=True, type=Path)
    parser.add_argument("--build-inputs-lock", required=True, type=Path)
    parser.add_argument("--inventory", required=True, type=Path)
    parser.add_argument("--launch-public-key", required=True)
    parser.add_argument(
        "--validator-ca",
        required=True,
        help="the CA the role bakes, or an empty string for a CA-less debug build",
    )
    parser.add_argument("--cosign-public-key", required=True)
    parser.add_argument("--managed-control-url", required=True)
    parser.add_argument("--validator-ss58", required=True)
    parser.add_argument("--validator-socket-url", required=True)
    parser.add_argument("--validator-registry", required=True)
    parser.add_argument("--send-client-cert-header", required=True, type=_bool_argument)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(arguments)
    document = build_identity(
        repository=args.repository_root,
        playbook_dir=args.playbook_dir,
        build_output_dir=args.build_output_dir,
        build_inputs_lock=args.build_inputs_lock,
        inventory=args.inventory,
        launch_public_key=args.launch_public_key,
        validator_ca=args.validator_ca,
        cosign_public_key=args.cosign_public_key,
        managed_control_url=args.managed_control_url,
        validator=args.validator_ss58,
        validator_socket_url=args.validator_socket_url,
        validator_registry=args.validator_registry,
        send_client_cert_header=args.send_client_cert_header,
    )
    write_atomic(args.output, canonical_bytes(document))
    print(args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
