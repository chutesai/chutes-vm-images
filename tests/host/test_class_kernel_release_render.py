"""The class kernel release, rendered by Ansible itself: both selectors
(``guest_kernel_release_of_class``, ``dmv_kernel_release``) are the class's 26.04 native release: the
shared pin's (``native_kernel_packages``), and for the sandbox images the one vars/cpu-release.yml pins
(``sandbox_kernel``). Rendered by ``ansible-playbook`` (``ANSIBLE_PLAYBOOK`` or PATH; without it the
render test skips, ``CHUTES_REQUIRE_TOOLING``).
"""

from __future__ import annotations

import copy
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml
from jinja2 import Environment

ROOT = Path(__file__).resolve().parents[2]
GUEST = ROOT / "ansible/guest"
SYSTEM_TASKS = GUEST / "roles/common/tasks/system.yml"
DM_VERITY_TASKS = GUEST / "roles/dm-verity/tasks/main.yml"
REPLACEMENT_TASK = "Replace the managed guest kernel with the locked bzImage"
PROVIDER_TASK = "Determine TEE provider for boot/measurement handling"
SHARED = yaml.safe_load((GUEST / "playbooks/group_vars/all.yml").read_text())
CPU_RELEASE = yaml.safe_load((GUEST / "vars/cpu-release.yml").read_text())
KERNEL_LOCK_LINES = {
    version: json.loads(
        (ROOT / f"guest-tools/build-inputs/kernel-{version}.json").read_text()
    )["line"]
    for version in ("7.0.0-30.30", "7.0.0-56.56")
}
# A GPU class reads the shared defaults and its inventory; a CPU class adds vars/cpu-release.yml
# (every cpu-tee-vm.yml play loads it); the owner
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
    "cpu-owner": ("inventory.cpu.yml", True, True),
    "cpu-owner-snp": ("inventory.snp.yml", True, True),
    "gcp-tdx-site": ("inventory.tdx-gcp-vms.yml", True, False),
    "gcp-snp-site": ("inventory.snp-gcp-vms.yml", True, False),
    "stage0-gcp-tdx": ("inventory.tdx-gcp.yml", True, True),
    "stage0-gcp-snp": ("inventory.snp-gcp.yml", True, True),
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
PINNED_KERNEL = SHARED["native_kernel_packages"]
# The apt snapshot of every image (test_cpu_2604_guest.py checks the inventories').
APT_SNAPSHOT = "https://snapshot.ubuntu.com/ubuntu/20260901T000000Z"
SANDBOX_KERNEL = CPU_RELEASE["sandbox_kernel"]
# Every image takes the packages playbooks/group_vars/all.yml pins, the sandbox class those of its own pin.
EXPECTED_VERSIONS = {
    kind: (SANDBOX_KERNEL if kind.startswith("sandbox-") else PINNED_KERNEL)["version"]
    for kind in CLASSES
}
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
            "content": "{{ {'release': "
            + source
            + ", 'version': guest_native_kernel_version} | to_json }}",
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
            "native_kernel_packages": variables["native_kernel_packages"],
            "sandbox_node": variables.get("sandbox_node", False),
            "sandbox_kernel": SANDBOX_KERNEL,
            "guest_native_kernel_release": variables["guest_native_kernel_release"],
            "guest_native_kernel_version": variables["guest_native_kernel_version"],
            **({"provider": variables["provider"]} if "provider" in variables else {}),
        },
        "tasks": tasks,
    }


@pytest.fixture(scope="module")
def rendered(tmp_path_factory) -> dict[tuple[str, str], dict]:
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
        (source, kind): json.loads((work / f"{source}.{kind}.json").read_text())
        for source in SOURCES
        for kind in CLASSES
    }


@pytest.mark.parametrize("kind", sorted(CLASSES))
@pytest.mark.parametrize("source", SOURCES)
def test_ansible_renders_the_class_kernel_release(rendered, source, kind):
    """The class's version, and the release its kernel lock declares as its line, which the
    replacement's assert and the export's lock check compare it with."""

    version = EXPECTED_VERSIONS[kind]
    assert rendered[(source, kind)] == {
        "release": KERNEL_LOCK_LINES[version],
        "version": version,
    }


def test_the_pinned_kernel_is_one_release_installed_before_the_native_install():
    """Every pinned package is of the one version, pinned by digest under one signed snapshot; the block
    installs them together, checks the kernel file and runs for the classes that take the version."""

    version, release = PINNED_KERNEL["version"], PINNED_KERNEL["release"]
    base = release.removesuffix("-generic")
    assert version.startswith(base + ".")
    assert re.fullmatch(
        r"https://snapshot\.ubuntu\.com/ubuntu/[0-9]{8}T000000Z/pool/main/l",
        PINNED_KERNEL["package_base_url"],
    )
    names = {Path(package["path"]).name for package in PINNED_KERNEL["packages"]}
    assert names == {
        f"linux-{name}-{release}_{version}_amd64.deb"
        for name in (
            "image",
            "modules",
            "headers",
            "main-modules-zfs",
            "main-modules-v4l2loopback",
        )
    } | {f"linux-headers-{base}_{version}_all.deb"}
    digests = [
        PINNED_KERNEL["vmlinuz_sha256"],
        *(package["sha256"] for package in PINNED_KERNEL["packages"]),
    ]
    assert all(re.fullmatch("[0-9a-f]{64}", digest) for digest in digests)
    assert len(set(digests)) == len(digests) == len(names) + 1
    # One list for every class, and none of it from the images' apt snapshot.
    assert "native_kernel_packages" not in CPU_RELEASE
    assert KERNEL_LOCK_LINES[version] == release
    assert not PINNED_KERNEL["package_base_url"].startswith(APT_SNAPSHOT)

    tasks = yaml.safe_load(SYSTEM_TASKS.read_text())
    order = [task.get("name") for task in tasks]
    block = _named(
        SYSTEM_TASKS, "Install the pinned native kernel packages the apt snapshot lacks"
    )
    assert order.index(block["name"]) + 1 == order.index(
        "Install the pinned native guest kernel and headers"
    )
    condition = Environment().compile_expression(block["when"])
    for wanted, runs in ((version, True), ("7.0.0-30.30", False)):
        assert (
            condition(
                native_kernel_packages=PINNED_KERNEL, guest_native_kernel_version=wanted
            )
            is runs
        )
    assert condition(guest_native_kernel_version=version) is False
    # The sandbox class has the same version, but from run-vm: neither step of the shared pin is for it.
    last = _named(
        GUEST / "roles/dm-verity/tasks/main.yml",
        "Remove the apt snapshot's kernel from an image that boots a newer one",
    )
    others = [
        Environment().compile_expression(item) for item in last["when"][:2]
    ]
    for own, runs in (({}, True), (SANDBOX_KERNEL, False)):
        values = dict(
            native_kernel_packages=PINNED_KERNEL,
            guest_native_kernel_version=version,
            guest_packaged_kernel=own,
        )
        assert condition(**values) is runs
        assert all(item(**values) for item in others) is runs
    download = _named(SYSTEM_TASKS, "Download the kernel packages")
    assert (
        download["ansible.builtin.get_url"]["checksum"] == "sha256:{{ item.sha256 }}"
    )
    check = _named(SYSTEM_TASKS, "Require the declared kernel")
    assert (
        "native_kernel_installed.stat.checksum == native_kernel_packages.vmlinuz_sha256"
        in check["ansible.builtin.assert"]["that"]
    )


@pytest.mark.parametrize("source", SOURCES)
def test_neither_selector_holds_an_hwe_derivation(source):
    """Both selectors are the native release alone, with no ``regex_replace`` and no
    ``guest_hwe_kernel_version``; the render test above checks the result for every class.
    """

    expression = _expressions()[source]
    assert "regex_replace" not in expression
    assert "guest_hwe_kernel_version" not in expression
    assert expression.strip() == "{{ guest_native_kernel_release }}"
