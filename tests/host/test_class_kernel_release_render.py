"""The class kernel release, rendered by Ansible itself: both selectors
(``guest_kernel_release_of_class``, ``dmv_kernel_release``) are the 26.04 native release for every
class but the sandbox one, whose images boot the packaged kernel vars/cpu-release.yml pins for them
(``sandbox_kernel``), rendered by ``ansible-playbook`` (``ANSIBLE_PLAYBOOK`` or PATH; without it the
render test skips, ``CHUTES_REQUIRE_TOOLING``).
"""

from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
GUEST = ROOT / "ansible/guest"
SYSTEM_TASKS = GUEST / "roles/common/tasks/system.yml"
DM_VERITY_TASKS = GUEST / "roles/dm-verity/tasks/main.yml"
REPLACEMENT_TASK = "Replace the managed guest kernel with the locked bzImage"
PROVIDER_TASK = "Determine TEE provider for boot/measurement handling"
SHARED = yaml.safe_load((GUEST / "playbooks/group_vars/all.yml").read_text())
CPU_RELEASE = yaml.safe_load((GUEST / "vars/cpu-release.yml").read_text())
KERNEL_LOCK = json.loads(
    (ROOT / "guest-tools/build-inputs/kernel-7.0.0-30.30.json").read_text()
)
# Every class but the sandbox one takes the 7.0.0-30.30 lock's line. A GPU class reads the shared defaults and its
# inventory; a CPU class adds vars/cpu-release.yml (every cpu-tee-vm.yml play loads it); the owner
# GPU composition is gpu-byovm.yml's over the TDX GPU inventory.
CLASSES = {
    "gpu-tdx": ("inventory.tdx-vms-gpu.yml", False, False),
    "gpu-snp": ("inventory.snp-vms-gpu.yml", False, False),
    "gpu-owner": ("inventory.tdx-vms-gpu.yml", False, True),
    "cpu-tdx": ("inventory.cpu.yml", True, False),
    "cpu-snp": ("inventory.snp.yml", True, False),
    "cpu-storage": ("inventory.storage.yml", True, False),
    "cpu-storage-snp": ("inventory.storage-snp.yml", True, False),
    "cpu-gcp-tdx": ("inventory.tdx-gcp.yml", True, False),
    "cpu-gcp-snp": ("inventory.snp-gcp.yml", True, False),
    "sandbox-tdx": ("inventory.sandbox-tdx-gcp.yml", True, False),
    "sandbox-snp": ("inventory.sandbox-snp-gcp.yml", True, False),
    "sandbox-tdx-site": ("inventory.sandbox-tdx-gcp-vms.yml", True, False),
    "sandbox-snp-site": ("inventory.sandbox-snp-gcp-vms.yml", True, False),
    "sandbox-openshell-site": (
        "inventory.sandbox-openshell-tdx-gcp-vms.yml",
        True,
        False,
    ),
}
EXPECTED_RELEASE = "7.0.0-30-generic"
SANDBOX_KERNEL = CPU_RELEASE["sandbox_kernel"]
SOURCES = ("guest_kernel_release_of_class", "dmv_kernel_release")


def _class_variables(kind: str) -> dict:
    inventory, cpu_vars, owner = CLASSES[kind]
    variables = dict(SHARED)
    variables.update(yaml.safe_load((GUEST / inventory).read_text())["all"]["vars"])
    if cpu_vars:
        variables.update(CPU_RELEASE)
    if owner:
        variables["chutes_byovm"] = True
    return variables


def _flatten(tasks):
    for task in tasks:
        yield task
        for field in ("block", "rescue", "always"):
            yield from _flatten(task.get(field, []))


def _named(path: Path, name: str) -> dict:
    (task,) = [
        task
        for task in _flatten(yaml.safe_load(path.read_text()))
        if task.get("name") == name
    ]
    return task


def _expressions() -> dict[str, str]:
    """Each expression exactly as YAML yields it from its task file."""

    return {
        "guest_kernel_release_of_class": _named(SYSTEM_TASKS, REPLACEMENT_TASK)["vars"][
            "guest_kernel_release_of_class"
        ],
        "dmv_kernel_release": _named(DM_VERITY_TASKS, PROVIDER_TASK)[
            "ansible.builtin.set_fact"
        ]["dmv_kernel_release"],
    }


def _ansible_playbook() -> list[str]:
    """ansible-playbook as an argv prefix: ``ANSIBLE_PLAYBOOK=<path or command>`` or PATH."""

    override = os.environ.get("ANSIBLE_PLAYBOOK", "").split()
    if override:
        return override
    found = shutil.which("ansible-playbook")
    if found:
        return [found]
    reason = (
        "ansible-playbook is not on PATH and ANSIBLE_PLAYBOOK=<path> is unset; "
        "the class kernel release was not rendered by Ansible"
    )
    if os.environ.get("CHUTES_REQUIRE_TOOLING"):
        pytest.fail(
            f"{reason} (CHUTES_REQUIRE_TOOLING is set: a missing tool is a failure)"
        )
    pytest.skip(reason)


def _play(source: str, expression: str, kind: str, out: Path) -> dict:
    """One play per (expression, class): the expression in the construct its file uses (the
    replacement block's task vars, the dm-verity role's set_fact), then its value written as
    JSON by the controller's Python."""

    variables = _class_variables(kind)
    write = {
        "name": "Write the rendered release",
        "ansible.builtin.copy": {
            "dest": str(out),
            "content": "{{ {'release': " + source + "} | to_json }}",
            "mode": "0600",
        },
    }
    if source == "guest_kernel_release_of_class":
        tasks = [dict(write, vars={source: expression})]
    else:
        tasks = [{"ansible.builtin.set_fact": {source: expression}}, write]
    return {
        "name": f"{source} {kind}",
        "hosts": "localhost",
        "connection": "local",
        "gather_facts": False,
        "vars": {
            "ansible_python_interpreter": "{{ ansible_playbook_python }}",
            "cpu_only": variables["cpu_only"],
            "ubuntu_major": variables["ubuntu_major"],
            "chutes_byovm": variables.get("chutes_byovm", False),
            "sandbox_node": variables.get("sandbox_node", False),
            "sandbox_kernel": SANDBOX_KERNEL,
            "guest_native_kernel_release": variables["guest_native_kernel_release"],
        },
        "tasks": tasks,
    }


@pytest.fixture(scope="module")
def rendered(tmp_path_factory) -> dict[tuple[str, str], str]:
    """Every (expression, class) rendered by one ``ansible-playbook`` run."""

    ansible = _ansible_playbook()
    work = tmp_path_factory.mktemp("ansible-render")
    expressions = _expressions()
    plays = [
        _play(source, expressions[source], kind, work / f"{source}.{kind}.json")
        for source in SOURCES
        for kind in CLASSES
    ]
    playbook = work / "render.yml"
    playbook.write_text(yaml.safe_dump(plays, sort_keys=False))
    # The playbook carries each expression byte for byte as the task file yields it.
    reloaded = yaml.safe_load(playbook.read_text())
    assert reloaded == copy.deepcopy(plays)
    (work / "ansible.cfg").write_text("[defaults]\n")
    result = subprocess.run(
        [*ansible, "-i", "localhost,", str(playbook)],
        cwd=work,
        env={
            **os.environ,
            "ANSIBLE_CONFIG": str(work / "ansible.cfg"),
            "ANSIBLE_LOCAL_TEMP": str(work / "local-tmp"),
            "ANSIBLE_REMOTE_TEMP": str(work / "remote-tmp"),
            "ANSIBLE_NOCOLOR": "1",
        },
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return {
        (source, kind): json.loads((work / f"{source}.{kind}.json").read_text())[
            "release"
        ]
        for source in SOURCES
        for kind in CLASSES
    }


@pytest.mark.parametrize("kind", sorted(CLASSES))
@pytest.mark.parametrize("source", SOURCES)
def test_ansible_renders_the_class_kernel_release(rendered, source, kind):
    assert rendered[(source, kind)] == (
        SANDBOX_KERNEL["release"] if kind.startswith("sandbox-") else EXPECTED_RELEASE
    )


def test_every_class_release_is_the_native_locks_line(rendered):
    """The pinned native version (``7.0.0-30.30``) renders the line its kernel lock declares, which
    the replacement's assert and the export's lock check compare it with, for every class but the
    sandbox one: its images are GCP images, which neither replace the packaged kernel nor compare it
    with the lock.
    """

    assert SHARED["guest_native_kernel_version"] == "7.0.0-30.30"
    for field, value in (("version", "7.0.0-30.30"), ("release", EXPECTED_RELEASE)):
        assert CPU_RELEASE[f"guest_native_kernel_{field}"] == (
            "{{ sandbox_kernel." + field + " if (sandbox_node | default(false) | bool)"
            f" else '{value}' }}}}"
        )
    assert KERNEL_LOCK["line"] == EXPECTED_RELEASE
    for source in SOURCES:
        for kind, (inventory, _, _) in CLASSES.items():
            if kind.startswith("sandbox-"):
                variables = yaml.safe_load((GUEST / inventory).read_text())["all"][
                    "vars"
                ]
                assert variables["provider"] == "gcp", kind
                assert variables["sandbox_node"] is True, kind
                continue
            assert rendered[(source, kind)] == KERNEL_LOCK["line"], (source, kind)


@pytest.mark.parametrize("source", SOURCES)
def test_neither_selector_holds_an_hwe_derivation(source):
    """Both selectors are the native release alone, with no ``regex_replace`` and no
    ``guest_hwe_kernel_version``; the render test above checks the result for every class.
    """

    expression = _expressions()[source]
    assert "regex_replace" not in expression
    assert "guest_hwe_kernel_version" not in expression
    assert expression.strip() == "{{ guest_native_kernel_release }}"
