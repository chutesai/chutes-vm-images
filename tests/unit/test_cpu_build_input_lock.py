"""The committed CPU build-input lock.

``guest-tools/build-inputs/cpu-<ansible/guest/VERSION>.json`` names every out-of-tree privileged
input of a managed CPU image; the CPU playbook asserts its grammar in its first play and each
consuming role refuses a ``not-declared`` entry. The Ansible expressions are evaluated with jinja2
and test-local shims.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

import pytest
import yaml
from jinja2 import Environment, StrictUndefined

ROOT = Path(__file__).resolve().parents[2]
GUEST = ROOT / "ansible/guest"
VERSION = (GUEST / "VERSION").read_text().strip()
LOCK = ROOT / f"guest-tools/build-inputs/cpu-{VERSION}.json"
# Another source identity, never the current one.
OTHER_VERSION = "{}.{}.0".format(
    *(int(part) + (i == 1) for i, part in enumerate(VERSION.split(".")[:2]))
)
NAMES = [
    "chutes-mount",
    "cpython-3.13-archive",
    "go-toolchain-linux-amd64",
    # The CPU line's kernel build lock.
    "guest-kernel-build-lock",
]
GO_URL = "https://go.dev/dl/go1.24.5.linux-amd64.tar.gz"
# The two entries the GCP builds take, declared: the CPython archive the CPU build consumes
# (byte-equal to the python-build-standalone 20260901 release asset its SHA256SUMS lists) and
# go.dev's published digest of go1.24.5. Every other out-of-tree entry is undeclared.
CPYTHON_SHA256 = "8a689a077337bea6d1c4bc0b7df1d52fcaa28f5f67e50df8bf417c1e3f9d8874"
CPYTHON_URL = (
    "https://github.com/astral-sh/python-build-standalone/releases/download/20260901/"
    "cpython-3.13.15%2B20260901-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz"
)
GO_SHA256 = "10ad9e86233e74c0f6590fe5426895de6bf388964210eac34a6d83f38918ecdc"
KERNEL_LOCK = ROOT / "guest-tools/build-inputs/kernel-7.0.0-56.56.json"
SANDBOX_KERNEL_LOCK = "kernel-7.0.0-30.30.json"
KERNEL_LOCK_URL = "source-built:guest-tools/build-inputs/kernel-7.0.0-56.56.json"


def _ansible_bool(value):
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"yes", "on", "1", "true"}


class _NoLookup(Exception):
    pass


def _environment(*, lookups_allowed: bool = True) -> Environment:
    environment = Environment(undefined=StrictUndefined)

    def lookup(kind, path):
        if not lookups_allowed:
            raise _NoLookup(path)
        assert kind == "ansible.builtin.file"
        return Path(path).read_text().rstrip("\n")

    environment.globals["lookup"] = lookup
    environment.filters["from_json"] = json.loads
    environment.filters["from_yaml"] = yaml.safe_load
    environment.filters["bool"] = _ansible_bool
    environment.filters["realpath"] = os.path.realpath
    environment.filters["items2dict"] = (
        lambda items, key_name="key", value_name="value": {
            item[key_name]: item[value_name] for item in items
        }
    )
    environment.tests["match"] = (
        lambda value, pattern: re.match(pattern, str(value)) is not None
    )
    environment.tests["search"] = (
        lambda value, pattern: re.search(pattern, str(value)) is not None
    )
    return environment


def _evaluate(expression: str, **variables):
    return _environment().compile_expression(expression)(**variables)


def _render(template: str, *, lookups_allowed: bool = True, **variables) -> str:
    return (
        _environment(lookups_allowed=lookups_allowed)
        .from_string(template)
        .render(**variables)
    )


def _template_value(template: str, **variables):
    """The native value of a single-expression template (Ansible keeps a dict a dict)."""

    body = re.fullmatch(r"\s*\{\{(.*)\}\}\s*", template, re.S)
    assert body is not None, template
    return _environment().compile_expression(body.group(1))(**variables)


def _flatten(tasks):
    for task in tasks:
        yield task
        for key in ("block", "rescue", "always"):
            if key in task:
                yield from _flatten(task[key])


def _tasks(path: str) -> list[dict]:
    return list(_flatten(yaml.safe_load((GUEST / path).read_text())))


def _task(path: str, name: str) -> dict:
    return next(task for task in _tasks(path) if task.get("name", "").startswith(name))


def _plays() -> list[dict]:
    return yaml.safe_load((GUEST / "playbooks/cpu-tee-vm.yml").read_text())


def _kernel_lock_inputs_sha256(path: Path) -> str:
    """The kernel lock's canonical digest without ``status``, ``expected_sha256`` and ``records``."""

    import sys

    scripts = str(ROOT / "guest-tools/scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    import reproduction_contract

    return reproduction_contract.artifact_inputs_sha256(json.loads(path.read_bytes()))


def _declared_lock(tmp_path: Path, **digests: str) -> Path:
    lock = json.loads(LOCK.read_bytes())
    for entry in lock["inputs"]:
        if entry["name"] in digests:
            entry["sha256"] = digests[entry["name"]]
    path = tmp_path / LOCK.name
    path.write_text(json.dumps(lock, sort_keys=True, separators=(",", ":")) + "\n")
    return path


def test_lock_grammar_and_names():
    payload = LOCK.read_bytes()
    lock = json.loads(payload)
    assert payload == (
        json.dumps(
            lock,
            ensure_ascii=True,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        + "\n"
    ).encode("ascii")
    assert lock["schema"] == "chutes.cpu-build-inputs"
    assert lock["version"] == 1
    assert lock["source_identity"] == VERSION
    assert [entry["name"] for entry in lock["inputs"]] == NAMES
    entries = {entry["name"]: entry for entry in lock["inputs"]}
    # The kernel-lock entry is the CPU line's guest-kernel lock's canonical digest without
    # status, expected_sha256 and records (its records' inputs_sha256), so declaring the kernel
    # lock moves none of this lock's bytes.
    kernel = entries.pop("guest-kernel-build-lock")
    assert kernel == {
        "name": "guest-kernel-build-lock",
        "sha256": _kernel_lock_inputs_sha256(KERNEL_LOCK),
        "url": KERNEL_LOCK_URL,
    }
    # The CPython archive of the CPU build and the Go digest from go.dev's published JSON are
    # pinned exactly; the other out-of-tree entry (the private-mounts helper) is undeclared.
    assert entries.pop("cpython-3.13-archive") == {
        "name": "cpython-3.13-archive",
        "sha256": CPYTHON_SHA256,
        "url": CPYTHON_URL,
    }
    assert entries.pop("go-toolchain-linux-amd64") == {
        "name": "go-toolchain-linux-amd64",
        "sha256": GO_SHA256,
        "url": GO_URL,
    }
    assert sorted(entries) == ["chutes-mount"]
    for entry in entries.values():
        assert set(entry) == {"name", "url", "sha256"}
        assert entry["sha256"] == "not-declared", entry
    urls = {name: entry["url"] for name, entry in entries.items()}
    assert set(urls.values()) == {"not-declared"}

    # The first play loads the lock and asserts its grammar before any VM work.
    first = _plays()[0]
    names = [task["name"] for task in first["tasks"]]
    load = names.index("Load the committed CPU build-input lock")
    grammar = names.index(
        "Require the CPU build-input lock grammar (chutes.cpu-build-inputs v1)"
    )
    assert load < grammar < names.index("Confirm intended build before starting VM")
    release = yaml.safe_load((GUEST / "vars/cpu-release.yml").read_text())
    # The lock path names the lock of ansible/guest/VERSION, read through the playbook directory.
    playbooks = str(GUEST / "playbooks")
    assert _render(release["cpu_build_inputs_lock_path"], playbook_dir=playbooks) == (
        playbooks + "/../../../guest-tools/build-inputs/" + LOCK.name
    )
    # Its kernel entry is the lock guest_kernel_lock_path names; the sandbox class's own lock names
    # the kernel lock of that class.
    shared = yaml.safe_load((GUEST / "playbooks/group_vars/all.yml").read_text())
    packages = shared["native_kernel_packages"]
    for sandbox, kernel_lock in ((False, KERNEL_LOCK.name), (True, SANDBOX_KERNEL_LOCK)):
        assert _render(
            release["guest_kernel_lock_path"],
            playbook_dir=playbooks,
            sandbox_node=sandbox,
            native_kernel_packages=packages,
        ) == (playbooks + "/../../../guest-tools/build-inputs/" + kernel_lock)
    sandbox_lock = json.loads(
        LOCK.with_name(f"cpu-{release['sandbox_release']}.json").read_bytes()
    )
    assert (
        f"source-built:guest-tools/build-inputs/{SANDBOX_KERNEL_LOCK}"
        in {entry["url"] for entry in sandbox_lock["inputs"]}
    )
    that = first["tasks"][grammar]["ansible.builtin.assert"]["that"]
    good = {"cpu_build_inputs": lock, "cpu_build_inputs_lock_path": str(LOCK)}
    assert all(_evaluate(expression, **good) for expression in that)
    for mutate in (
        lambda value: value.update(schema="other"),
        lambda value: value.update(version=2),
        lambda value: value.update(source_identity=OTHER_VERSION),
        lambda value: value["inputs"].pop(),
        lambda value: value["inputs"].reverse(),
        lambda value: value["inputs"][0].update(sha256="A" * 64),
        lambda value: value["inputs"][0].update(sha256="undeclared"),
        lambda value: value["inputs"][1].update(url="http://example.invalid/x"),
    ):
        broken = json.loads(LOCK.read_bytes())
        mutate(broken)
        variables = {
            "cpu_build_inputs": broken,
            "cpu_build_inputs_lock_path": str(LOCK),
        }
        assert not all(_evaluate(expression, **variables) for expression in that)


def test_the_first_play_binds_repo_root_and_the_lock_to_the_playbook_checkout(tmp_path):
    """An extra-var can re-point ``repo_root`` (the build's tooling) and
    ``cpu_build_inputs_lock_path`` (every role's lock comparison), never Ansible's magic
    ``playbook_dir``; before any VM work the first play requires both to be the playbook's own
    checkout and its committed lock for ``ansible/guest/VERSION`` (a path bound only by its file
    name would admit ``/elsewhere/cpu-1.14.0.json``)."""

    first = _plays()[0]
    names = [task["name"] for task in first["tasks"]]
    binding = names.index(
        "Require this checkout's tooling and its committed CPU build-input lock"
    )
    assert binding < names.index("Load the committed CPU build-input lock")
    task = first["tasks"][binding]
    assert "when" not in task
    that = task["ansible.builtin.assert"]["that"]
    playbooks = GUEST / "playbooks"
    good = {
        "playbook_dir": str(playbooks),
        "repo_root": str(playbooks) + "/../../..",
        "cpu_build_inputs_lock_path": str(playbooks)
        + "/../../../guest-tools/build-inputs/"
        + LOCK.name,
    }
    assert json.loads(LOCK.read_bytes())["source_identity"] == VERSION
    assert all(_evaluate(expression, **good) for expression in that)
    assert all(
        _evaluate(expression, **dict(good, repo_root=str(ROOT))) for expression in that
    )
    elsewhere = tmp_path / LOCK.name
    elsewhere.write_bytes(LOCK.read_bytes())
    other_version = ROOT / f"guest-tools/build-inputs/cpu-{OTHER_VERSION}.json"
    clone = tmp_path / "chutes-vm-images"
    for variables in (
        dict(good, cpu_build_inputs_lock_path=str(elsewhere)),
        dict(good, cpu_build_inputs_lock_path=str(other_version)),
        dict(good, repo_root=str(clone)),
        dict(good, repo_root=str(ROOT / "ansible")),
    ):
        assert not all(
            _evaluate(expression, **variables) for expression in that
        ), variables


def _resolve(task: dict, fact: str, **variables) -> str:
    template = task["ansible.builtin.set_fact"][fact]
    allowed = not _ansible_bool(variables.get("chutes_byovm", False))
    return _render(template, lookups_allowed=allowed, **variables).strip()


def test_managed_roles_verify_against_the_lock_not_operator_digests(tmp_path):
    lock = _declared_lock(
        tmp_path,
        **{
            "cpython-3.13-archive": "1" * 64,
            "chutes-mount": "2" * 64,
        },
    )
    # CPython: the lock decides for a managed build even when an operator passes the digest
    # variable (these tasks live in install-guest-runtime.yml).
    python = _task(
        "roles/guest-services/tasks/install-guest-runtime.yml",
        "Resolve the CPython archive's expected digest",
    )
    assert python["when"] == "ubuntu_major | int >= 26"
    assert (
        _resolve(
            python,
            "guest_python_expected_sha256",
            chutes_byovm=False,
            guest_python_archive_sha256="f" * 64,
            cpu_build_inputs_lock_path=str(lock),
        )
        == "1" * 64
    )
    check = _task(
        "roles/guest-services/tasks/install-guest-runtime.yml", "Check the Python archive digest"
    )
    assert check["ansible.builtin.assert"]["that"] == [
        "guest_python_archive.stat.checksum == guest_python_expected_sha256"
    ]
    # chutes-mount (private-mounts, managed CPU builds).
    mount = _task(
        "roles/private-mounts/tasks/main.yml",
        "Resolve the mount helper's expected digest",
    )
    assert (
        _resolve(
            mount,
            "private_mount_expected_sha256",
            chutes_byovm=False,
            private_mount_binary_sha256="f" * 64,
            cpu_build_inputs_lock_path=str(lock),
        )
        == "2" * 64
    )
    reject = _task(
        "roles/private-mounts/tasks/main.yml", "Reject a changed mount helper artifact"
    )
    assert "private_mount_expected_sha256" in reject["ansible.builtin.assert"]["that"]


def test_a_not_declared_entry_refuses_with_the_lock_path(tmp_path):
    committed = str(LOCK)
    python = _task(
        "roles/guest-services/tasks/install-guest-runtime.yml",
        "Resolve the CPython archive's expected digest",
    )
    require = _task(
        "roles/guest-services/tasks/install-guest-runtime.yml",
        "Require the locked runtime's compatible Python",
    )
    # The committed lock declares the CPython archive, so its refusal is shown
    # on a synthetic lock written by the module's helper with that entry still `not-declared`.
    (tmp_path / "undeclared").mkdir()
    undeclared = str(
        _declared_lock(
            tmp_path / "undeclared", **{"cpython-3.13-archive": "not-declared"}
        )
    )
    expected = _resolve(
        python,
        "guest_python_expected_sha256",
        chutes_byovm=False,
        cpu_build_inputs_lock_path=undeclared,
    )
    assert expected == "not-declared"
    variables = {
        "guest_python_archive_src": "/secure/cpython.tar.gz",
        "guest_python_expected_sha256": expected,
        "chutes_byovm": False,
        "cpu_build_inputs_lock_path": undeclared,
    }
    assert not all(
        _evaluate(expression, **variables)
        for expression in require["ansible.builtin.assert"]["that"]
    )
    message = _render(require["ansible.builtin.assert"]["fail_msg"], **variables)
    assert undeclared in message and "not-declared" in message
    # The committed lock resolves the declared archive digest, which the requirement admits.
    declared_digest = _resolve(
        python,
        "guest_python_expected_sha256",
        chutes_byovm=False,
        cpu_build_inputs_lock_path=committed,
    )
    assert declared_digest == CPYTHON_SHA256
    assert all(
        _evaluate(
            expression,
            **dict(
                variables,
                guest_python_expected_sha256=declared_digest,
                cpu_build_inputs_lock_path=committed,
            ),
        )
        for expression in require["ansible.builtin.assert"]["that"]
    )
    mount = _task(
        "roles/private-mounts/tasks/main.yml", "Require a declared mount-helper digest"
    )
    message = _render(
        mount["ansible.builtin.assert"]["fail_msg"],
        chutes_byovm=False,
        cpu_build_inputs_lock_path=committed,
    )
    assert committed in message and "chutes-mount (not-declared)" in message
    # A declared lock passes the same checks.
    declared = _declared_lock(tmp_path, **{"cpython-3.13-archive": "a" * 64})
    assert (
        _resolve(
            python,
            "guest_python_expected_sha256",
            chutes_byovm=False,
            cpu_build_inputs_lock_path=str(declared),
        )
        == "a" * 64
    )


def test_vtpm_quoter_pins_the_go_toolchain(tmp_path):
    role = (GUEST / "roles/vtpm-quoter/tasks/main.yml").read_text()
    tasks = yaml.safe_load(role)
    install = tasks[0]
    assert (
        install["name"] == "Install pinned Go toolchain (for building the vTPM quoter)"
    )
    names = [task["name"] for task in install["block"]]
    assert names.index(
        "Refuse an undeclared Go toolchain lock entry before the fetch"
    ) < names.index("Download Go {{ vtpm_go_version }}")
    download = install["block"][names.index("Download Go {{ vtpm_go_version }}")]
    assert download["ansible.builtin.get_url"]["url"] == "{{ vtpm_go_lock_entry.url }}"
    assert (
        download["ansible.builtin.get_url"]["checksum"]
        == "sha256:{{ vtpm_go_lock_entry.sha256 }}"
    )
    build = next(
        task for task in tasks if task["name"] == "Build the static vTPM quoter binary"
    )
    environment = build["environment"]
    assert environment["GOTOOLCHAIN"] == "local"
    assert environment["GOFLAGS"] == "-mod=readonly"
    assert environment["CGO_ENABLED"] == "0"
    assert "GOTOOLCHAIN: auto" not in role
    assert (
        "https://go.dev/dl/go{{ vtpm_go_version }}"
        not in role.split("vtpm_go_lock_entry")[0]
    )

    # The GCP SEV-SNP play refuses an undeclared entry before the role runs.
    play = next(
        play for play in _plays() if play["name"].startswith("Install GCE vTPM quoter")
    )
    assert play["vars"]["vtpm_go_version"] == "1.24.5"
    gate, include = play["tasks"][0], play["tasks"][1]
    assert (
        gate["name"]
        == "Require the declared Go toolchain lock entry for the vTPM quoter"
    )
    assert include["ansible.builtin.include_role"]["name"] == "vtpm-quoter"
    assert gate["when"] == include["when"]
    entry_template = gate["vars"]["vtpm_go_lock_entry"]

    def gate_passes(lock_path: Path) -> bool:
        entry = _template_value(
            entry_template, cpu_build_inputs_lock_path=str(lock_path)
        )
        assert isinstance(entry, dict) and entry["name"] == "go-toolchain-linux-amd64"
        return all(
            _evaluate(expression, vtpm_go_lock_entry=entry, vtpm_go_version="1.24.5")
            for expression in gate["ansible.builtin.assert"]["that"]
        )

    # The committed lock declares the Go entry and passes; the undeclared case
    # is a synthetic lock from the module's helper with that entry still `not-declared`.
    assert gate_passes(LOCK) is True
    (tmp_path / "undeclared").mkdir()
    undeclared = _declared_lock(
        tmp_path / "undeclared", **{"go-toolchain-linux-amd64": "not-declared"}
    )
    assert gate_passes(undeclared) is False
    digest = hashlib.sha256(b"synthetic go tarball").hexdigest()
    assert (
        gate_passes(_declared_lock(tmp_path, **{"go-toolchain-linux-amd64": digest}))
        is True
    )
    wrong = json.loads(LOCK.read_bytes())
    for entry in wrong["inputs"]:
        if entry["name"] == "go-toolchain-linux-amd64":
            entry.update(
                sha256=digest, url="https://go.dev/dl/go1.25.0.linux-amd64.tar.gz"
            )
    wrong_path = tmp_path / "wrong.json"
    wrong_path.write_text(json.dumps(wrong))
    assert gate_passes(wrong_path) is False


@pytest.mark.parametrize(
    ("path", "task_name", "fact", "owner_variable"),
    [
        (
            "roles/guest-services/tasks/install-guest-runtime.yml",
            "Resolve the CPython archive's expected digest",
            "guest_python_expected_sha256",
            "guest_python_archive_sha256",
        ),
        (
            "roles/private-mounts/tasks/main.yml",
            "Resolve the mount helper's expected digest",
            "private_mount_expected_sha256",
            "private_mount_binary_sha256",
        ),
    ],
)
def test_owner_builds_keep_their_supplied_digests(
    path, task_name, fact, owner_variable
):
    """A CPU owner build (and, for the mount helper, a GPU owner build) keeps its owner-supplied
    digest and never reads the CPU lock (GPU owner builds load none)."""

    task = _task(path, task_name)
    owner_digest = "e" * 64
    assert (
        _resolve(task, fact, chutes_byovm=True, **{owner_variable: owner_digest})
        == owner_digest
    )
    # The owner branch does not even need the lock path to exist.
    assert (
        _resolve(task, fact, chutes_byovm="true", **{owner_variable: owner_digest})
        == owner_digest
    )
