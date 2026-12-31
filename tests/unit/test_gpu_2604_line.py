"""The GPU guest's Ubuntu 26.04 line (platform, owner and SEV-SNP GPU).

The GPU classes take the CPU line's locked 26.04 inputs (snapshot, cloud image, native kernel and its
lock, Podman, the CPython 3.13 archive) and NVIDIA's ubuntu2604 closure, whose every deb -- dkms and
libxnvctrl0 included -- is an exact, digest-checked lock entry; NVIDIA evidence runs on its own
pinned CPython 3.12.4 runtime. These tests pin the locks and the roles to each other, the CPython
lookups to the class's verified lock (never a variable an extra-var or overlay re-points), the
playbooks' class gates, and the build's out-of-tree file arguments. Ansible is not needed:
the expressions are evaluated with jinja2 and test-local shims for Ansible's ``lookup``,
``from_json``, ``bool`` and ``match``.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import runpy
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from jinja2 import Environment, StrictUndefined

ROOT = Path(__file__).resolve().parents[2]
# The CPU build-input lock is keyed on ansible/guest/VERSION (cpu-tee-vm.yml's assert).
CPU_LOCK_NAME = f"cpu-{(ROOT / 'ansible/guest/VERSION').read_text().strip()}.json"
GUEST = ROOT / "ansible/guest"
BUILD_INPUTS = ROOT / "guest-tools/build-inputs"
GPU_LOCK = BUILD_INPUTS / "gpu-1.15.0.json"
SNP_LOCK = BUILD_INPUTS / "gpu-snp-1.15.0.json"
CPU_LOCK = BUILD_INPUTS / CPU_LOCK_NAME
NVIDIA_2604 = (
    "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2604/x86_64"
)
CPYTHON_313_SHA256 = "8a689a077337bea6d1c4bc0b7df1d52fcaa28f5f67e50df8bf417c1e3f9d8874"
CPYTHON_312 = {
    "name": "cpython-3.12-archive",
    "sha256": "ca076aee4329f53f988346eb0521ad2a2cf7f723b6296088d03b98d8f22f5420",
    "url": "https://github.com/astral-sh/python-build-standalone/releases/download/20240726/"
    "cpython-3.12.4%2B20240726-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz",
}
# The ubuntu2604 cuda-keyring deb that carries the pinned repository key
# 14BAFBC7562AD710CA04E69905FBB6DA60DF8A40.
CUDA_KEYRING_2604_SHA256 = (
    "f7f474b5f6a4adf987aa587920df00e713285958ef6a913dda1945a544a3099e"
)


def _ansible_bool(value):
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"yes", "on", "1", "true"}


def _environment() -> Environment:
    environment = Environment(undefined=StrictUndefined)

    def lookup(kind, path):
        assert kind == "ansible.builtin.file"
        return Path(path).read_text().rstrip("\n")

    environment.globals["lookup"] = lookup
    environment.filters["from_json"] = json.loads
    environment.filters["bool"] = _ansible_bool
    environment.tests["match"] = (
        lambda value, pattern: re.match(pattern, str(value)) is not None
    )
    return environment


def _render(template: str, **variables) -> str:
    return _environment().from_string(template).render(**variables).strip()


def _evaluate(expression: str, **variables) -> bool:
    return bool(_environment().compile_expression(expression)(**variables))


def _flatten(tasks):
    for task in tasks:
        yield task
        for key in ("block", "rescue", "always"):
            yield from _flatten(task.get(key, []))


def _task(path: str, name: str) -> dict:
    (task,) = [
        task
        for task in _flatten(yaml.safe_load((GUEST / path).read_text()))
        if task.get("name") == name
    ]
    return task


def _lock(path: Path) -> dict:
    return {item["name"]: item for item in json.loads(path.read_bytes())["inputs"]}


def _copy_lock(tmp_path: Path, source: Path, name: str, **changes) -> Path:
    document = json.loads(source.read_bytes())
    document["inputs"] = [
        dict(item, **changes.get(item["name"], {}))
        for item in document["inputs"]
        if changes.get(item["name"]) is not None or item["name"] not in changes
    ]
    path = tmp_path / name
    path.write_text(json.dumps(document, sort_keys=True, separators=(",", ":")) + "\n")
    return path


# --- the locks ------------------------------------------------------------------------------------


@pytest.mark.parametrize("path", [GPU_LOCK, SNP_LOCK])
def test_the_gpu_locks_are_canonical_and_name_the_26_04_line(path):
    payload = path.read_bytes()
    document = json.loads(payload)
    assert payload == (
        json.dumps(
            document,
            ensure_ascii=True,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        + "\n"
    ).encode("ascii")
    assert (
        document["apt_snapshot"]
        == "https://snapshot.ubuntu.com/ubuntu/20260901T000000Z"
    )
    entries = _lock(path)
    cpu = _lock(CPU_LOCK)
    shared = yaml.safe_load((GUEST / "playbooks/group_vars/all.yml").read_text())
    kernel = Path(shared["guest_kernel_lock_path"]).name
    assert kernel == f"kernel-{shared['guest_native_kernel_version']}.json"
    assert entries["guest-kernel-build-lock"]["url"] == (
        f"source-built:guest-tools/build-inputs/{kernel}"
    )
    # The CPU line's locked inputs, entry for entry.
    assert entries["cpython-3.13-archive"] == cpu["cpython-3.13-archive"]
    assert entries["cpython-3.13-archive"]["sha256"] == CPYTHON_313_SHA256
    assert entries["cpython-3.12-archive"] == CPYTHON_312
    release = yaml.safe_load((GUEST / "vars/cpu-release.yml").read_text())
    assert entries["ubuntu-cloud-image"] == {
        "name": "ubuntu-cloud-image",
        "sha256": release["ubuntu_base_image_sha256"],
        "url": release["ubuntu_base_image_url"],
    }
    assert entries["podman-package"] == {
        "name": "podman-package",
        "sha256": release["podman_amd64_deb_sha256"],
        "url": f"{release['podman_package_base_url']}/podman_"
        f"{release['podman_package_version']}_amd64.deb",
    }
    assert entries["cuda-keyring"] == {
        "name": "cuda-keyring",
        "sha256": CUDA_KEYRING_2604_SHA256,
        "url": f"{NVIDIA_2604}/cuda-keyring_1.1-1_all.deb",
    }
    # Every NVIDIA deb the class locks comes from NVIDIA's 26.04 repository.
    nvidia = [
        item
        for item in entries.values()
        if "developer.download.nvidia.com" in item["url"]
    ]
    assert len(nvidia) == 30
    assert all(item["url"].startswith(f"{NVIDIA_2604}/") for item in nvidia)


def test_the_two_locks_name_the_same_inputs():
    """Neither image installs a quote library: both quote through configfs-tsm."""
    assert _lock(GPU_LOCK) == _lock(SNP_LOCK)
    assert not [name for name in _lock(GPU_LOCK) if "attest" in name]
    tasks = (GUEST / "roles/attestation-service/tasks/main.yml").read_text()
    assert "quote-generator" not in tasks


# --- the gpu role against the live lock -------------------------------------------------------------


def _convergence() -> dict:
    return _task("roles/gpu/tasks/device-setup.yml", "NVIDIA Package Convergence")


def test_every_nvidia_closure_deb_the_role_installs_is_the_live_locks_entry():
    """One URL base per OS, every digest the lock's, dkms and libxnvctrl0 pinned exactly."""

    entries = _lock(GPU_LOCK)
    variables = _convergence()["vars"]
    closure = (
        variables["nvidia_locked_packages"]
        + variables["nvidia_support_locked_packages"]
    )
    assert len(closure) == 25
    for item in closure:
        locked = entries[f"nvidia-driver-{item['name']}"]
        assert locked["url"] == f"{NVIDIA_2604}/{item['filename']}"
        assert locked["sha256"] == item["sha256"]
        # The repository has 32-bit packages too, under the same names and versions.
        assert item["filename"].endswith(("_amd64.deb", "_all.deb"))
    names = {item["name"] for item in closure}
    assert {"dkms", "libxnvctrl0"} <= names
    # The download URLs name NVIDIA's repository root through
    # gpu_nvidia_repo_base_url. Rendered with the role's committed default, which is pinned here to
    # NVIDIA's exact URL, every URL below is still exactly its lock entry's.
    base = yaml.safe_load((GUEST / "roles/gpu/defaults/main.yml").read_text())[
        "gpu_nvidia_repo_base_url"
    ]
    assert base == "https://developer.download.nvidia.com/compute/cuda/repos"
    assert f"{base}/ubuntu2604/x86_64" == NVIDIA_2604
    download = _task(
        "roles/gpu/tasks/device-setup.yml",
        "Download exact NVIDIA driver package closure",
    )["ansible.builtin.get_url"]
    assert download["checksum"] == "sha256:{{ item.sha256 }}"
    rendered = _render(
        download["url"],
        ubuntu_major="26",
        ubuntu_minor="04",
        item=closure[0],
        gpu_nvidia_repo_base_url=base,
    )
    assert rendered == f"{NVIDIA_2604}/{closure[0]['filename']}"
    keyring = _task("roles/gpu/tasks/device-setup.yml", "Download keyring")[
        "ansible.builtin.get_url"
    ]
    assert keyring["checksum"] == f"sha256:{entries['cuda-keyring']['sha256']}"
    assert (
        _render(
            keyring["url"],
            ubuntu_major="26",
            ubuntu_minor="04",
            gpu_nvidia_repo_base_url=base,
        )
        == entries["cuda-keyring"]["url"]
    )
    toolkit = _task(
        "roles/gpu/tasks/device-setup.yml",
        "Download exact NVIDIA Container Toolkit packages",
    )
    for item in toolkit["loop"]:
        url = _render(
            toolkit["ansible.builtin.get_url"]["url"],
            ubuntu_major="26",
            ubuntu_minor="04",
            item=item,
            nvidia_container_toolkit_version="1.19.1-1",
            gpu_nvidia_repo_base_url=base,
        )
        assert url == entries[item["name"]]["url"]
        assert item["sha256"] == entries[item["name"]]["sha256"]
    # The closure's apt-get transaction installs exactly the downloaded debs.
    install = _task(
        "roles/gpu/tasks/device-setup.yml",
        "Install exact NVIDIA driver package closure",
    )
    assert "(nvidia_locked_packages + nvidia_support_locked_packages)" in (
        install["ansible.builtin.command"]["argv"]
    )


def test_the_shared_package_list_names_the_26_04_packages_literally():
    """Every class is 26.04, so the common role's package list names ``docker-compose-v2``
    literally: no ``docker-compose`` and no name templated on the Ubuntu release."""

    install = _task("roles/common/tasks/system.yml", "Install Ubuntu-specific packages")
    names = install["ansible.builtin.apt"]["name"]
    assert "docker-compose-v2" in names
    assert "docker-compose" not in names
    assert not [name for name in names if "{{" in name or "ubuntu_major" in name]


def test_dkms_and_libxnvctrl0_are_pinned_verified_and_never_installed_unversioned():
    defaults = yaml.safe_load((GUEST / "roles/gpu/defaults/main.yml").read_text())
    support = {
        item["name"]: item["version"]
        for item in defaults["gpu_required_driver_support_packages"]
    }
    assert support["dkms"] == "1:3.4.3-1ubuntu1"
    assert support["libxnvctrl0"] == "595.112.13-1ubuntu1"
    variables = _convergence()["vars"]
    filenames = {
        item["name"]: item["filename"]
        for item in variables["nvidia_support_locked_packages"]
    }
    assert filenames["dkms"] == "dkms_3.4.3-1ubuntu1_all.deb"
    assert filenames["libxnvctrl0"] == "libxnvctrl0_595.112.13-1ubuntu1_amd64.deb"
    # The prerequisite task names only the class kernel's headers; no task of the role names dkms or
    # libxnvctrl0 in an apt package list.
    prerequisites = _task(
        "roles/gpu/tasks/device-setup.yml",
        "Install DKMS prerequisites (kernel headers for module compilation)",
    )
    assert prerequisites["ansible.builtin.apt"]["name"] == [
        "linux-headers-{{ guest_native_kernel_release }}"
    ]
    for task in _flatten(
        yaml.safe_load((GUEST / "roles/gpu/tasks/device-setup.yml").read_text())
    ):
        names = (task.get("ansible.builtin.apt") or {}).get("name") or []
        names = [names] if isinstance(names, str) else names
        assert not {"dkms", "libxnvctrl0"} & {str(name).split("=")[0] for name in names}
    # The preference pin, the matrix check and the post-cleanup check all cover the support list.
    pin = _task(
        "roles/gpu/tasks/device-setup.yml",
        "Pin all NVIDIA/libnvidia packages to {{ nvidia_pkg_version }}",
    )
    assert (
        "{% for package in gpu_required_driver_support_packages %}"
        in pin["ansible.builtin.copy"]["content"]
    )
    verify = yaml.safe_load(
        (GUEST / "roles/gpu/tasks/verify-package-matrix.yml").read_text()
    )
    assert any(
        task.get("loop") == "{{ gpu_required_driver_support_packages }}"
        for task in verify
    )


@pytest.mark.parametrize(
    ("installed", "removed", "ok"),
    [
        # The base image's kernel beside the class's, with the metapackages that name its headers.
        (
            "7.0.0-30 7.0.0-30-generic 7.0.0-56 7.0.0-56-generic generic virtual",
            "7.0.0-30 7.0.0-30-generic",
            True,
        ),
        ("7.0.0-56 7.0.0-56-generic", "", True),
        # apt would take something else along.
        ("7.0.0-30 7.0.0-56 7.0.0-56-generic", "7.0.0-30", False),
    ],
)
def test_the_driver_is_built_for_the_class_kernel_alone(
    tmp_path, installed, removed, ok
):
    """DKMS builds for every kernel that has headers, and the build guest runs the base image's."""
    task = _task(
        "roles/gpu/tasks/device-setup.yml",
        "Purge the headers of every kernel but the class's",
    )
    script = task["ansible.builtin.shell"].replace(
        "{{ guest_native_kernel_release | quote }}", "7.0.0-56-generic"
    )
    assert "{{" not in script
    listing = "".join(
        f"installed linux-headers-{name}\n" for name in installed.split()
    )
    extra = "" if ok else "Purg docker.io [1]\n"
    (tmp_path / "dpkg-query").write_text(f"#!/bin/sh\nprintf '%s' '{listing}'\n")
    (tmp_path / "apt-get").write_text(
        "#!/bin/sh\n"
        f'echo "$*" >> {tmp_path}/apt.log\n'
        'if [ "$1" = -s ]; then shift 2; for p in "$@"; do echo "Purg $p [1]"; done\n'
        f"printf '%s' 'Purg linux-virtual [1]\n{extra}'; fi\n"
    )
    for name in ("dpkg-query", "apt-get"):
        (tmp_path / name).chmod(0o755)
    result = subprocess.run(
        ["/bin/bash", "-c", script],
        env={"PATH": f"{tmp_path}:/usr/bin:/bin"},
        capture_output=True,
        text=True,
    )
    assert (result.returncode == 0) is ok, result.stderr
    names = " ".join(f"linux-headers-{name}" for name in removed.split())
    log = tmp_path / "apt.log"
    calls = log.read_text().splitlines() if log.exists() else []
    expected = [f"-s purge {names}", f"-y purge {names}"] if names else []
    assert calls == (expected if ok else expected[:1])

    check = _task(
        "roles/gpu/tasks/device-setup.yml",
        "Require the driver installed for the class's kernel and no other",
    )["ansible.builtin.assert"]["that"]
    environment = _environment()
    environment.filters["regex_escape"] = re.escape
    line = "nvidia/595.112.13, {}, x86_64: installed"
    for lines, accepted in (
        ([line.format("7.0.0-56-generic")], True),
        ([line.format("7.0.0-30-generic")], False),
        ([line.format("7.0.0-30-generic"), line.format("7.0.0-56-generic")], False),
        (["nvidia/595.112.13: added"], False),
        ([line.format("7.0.0-56-generic").replace("installed", "built")], False),
    ):
        assert (
            all(
                environment.compile_expression(item)(
                    dkms_verify={"stdout_lines": lines},
                    guest_native_kernel_release="7.0.0-56-generic",
                )
                for item in check
            )
            is accepted
        ), lines


def test_the_podman_default_is_the_locked_26_04_package():
    defaults = yaml.safe_load(
        (GUEST / "roles/chutes-agent/defaults/main.yml").read_text()
    )
    entry = _lock(GPU_LOCK)["podman-package"]
    assert entry["url"] == (
        f"{defaults['podman_package_base_url']}/podman_{defaults['podman_package_version']}_amd64.deb"
    )
    assert entry["sha256"] == defaults["podman_amd64_deb_sha256"]


# --- the CPython lookups -----------------------------------------------------------------


def _python_resolve() -> dict:
    return _task(
        "roles/guest-services/tasks/install-guest-runtime.yml",
        "Resolve the CPython archive's expected digest on Ubuntu 26.04",
    )


def _python_require() -> dict:
    return _task(
        "roles/guest-services/tasks/install-guest-runtime.yml",
        "Require the locked runtime's compatible Python archive on Ubuntu 26.04",
    )


def test_the_cpython_313_lookup_reads_only_the_class_lock(tmp_path):
    template = _python_resolve()["ansible.builtin.set_fact"][
        "guest_python_expected_sha256"
    ]
    cpu = _copy_lock(
        tmp_path,
        CPU_LOCK,
        CPU_LOCK_NAME,
        **{"cpython-3.13-archive": {"sha256": "1" * 64}},
    )
    gpu = _copy_lock(
        tmp_path,
        GPU_LOCK,
        "gpu-1.15.0.json",
        **{"cpython-3.13-archive": {"sha256": "2" * 64}},
    )
    base = {"chutes_byovm": False, "guest_python_archive_sha256": "f" * 64}
    # A CPU build (gpu_artifact undefined or false) reads the CPU lock; the GPU path is not consulted.
    assert _render(template, **base, cpu_build_inputs_lock_path=str(cpu)) == "1" * 64
    assert (
        _render(
            template, **base, gpu_artifact=False, cpu_build_inputs_lock_path=str(cpu)
        )
        == "1" * 64
    )
    # A GPU build reads gpu_build_inputs_manifest_src, never the CPU lock path or the operator digest.
    assert (
        _render(
            template,
            **base,
            gpu_artifact=True,
            gpu_build_inputs_manifest_src=str(gpu),
            cpu_build_inputs_lock_path=str(cpu),
        )
        == "2" * 64
    )
    # The committed GPU lock declares the CPU line's archive.
    assert (
        _render(
            template,
            **base,
            gpu_artifact=True,
            gpu_build_inputs_manifest_src=str(GPU_LOCK),
        )
        == CPYTHON_313_SHA256
    )
    # An owner build (``chutes_byovm``: the CPU or GPU bring-your-own-VM image) keeps its
    # owner-supplied digest.
    assert (
        _render(template, chutes_byovm=True, guest_python_archive_sha256="e" * 64)
        == "e" * 64
    )


def test_a_class_lock_without_the_cpython_entry_refuses(tmp_path):
    template = _python_resolve()["ansible.builtin.set_fact"][
        "guest_python_expected_sha256"
    ]
    that = _python_require()["ansible.builtin.assert"]["that"]
    for source, gpu_artifact in ((GPU_LOCK, True), (CPU_LOCK, False)):
        absent = _copy_lock(
            tmp_path, source, f"absent-{source.name}", **{"cpython-3.13-archive": None}
        )
        undeclared = _copy_lock(
            tmp_path,
            source,
            f"undeclared-{source.name}",
            **{"cpython-3.13-archive": {"sha256": "not-declared"}},
        )
        for lock in (absent, undeclared):
            variables = {
                "chutes_byovm": False,
                "gpu_artifact": gpu_artifact,
                "gpu_build_inputs_manifest_src": str(lock),
                "cpu_build_inputs_lock_path": str(lock),
            }
            expected = _render(template, **variables)
            assert expected in {"not-declared"}
            assert not all(
                _evaluate(
                    item,
                    guest_python_archive_src="/archive.tar.gz",
                    guest_python_expected_sha256=expected,
                )
                for item in that
            )


def _nvevidence(name: str) -> dict:
    return _task("roles/guest-services/tasks/install-nvevidence-cli.yml", name)


def test_the_nvevidence_cpython_312_lookup_reads_only_the_gpu_class_lock(tmp_path):
    template = _nvevidence(
        "Resolve the NVIDIA evidence CPython archive's expected digest"
    )["ansible.builtin.set_fact"]["nvevidence_python_expected_sha256"]
    assert "cpu_build_inputs_lock_path" not in template
    assert (
        _render(
            template, chutes_byovm=False, gpu_build_inputs_manifest_src=str(GPU_LOCK)
        )
        == CPYTHON_312["sha256"]
    )
    assert (
        _render(
            template, chutes_byovm=False, gpu_build_inputs_manifest_src=str(SNP_LOCK)
        )
        == CPYTHON_312["sha256"]
    )
    changed = _copy_lock(
        tmp_path, GPU_LOCK, "gpu.json", **{"cpython-3.12-archive": {"sha256": "3" * 64}}
    )
    assert (
        _render(
            template,
            chutes_byovm=False,
            gpu_build_inputs_manifest_src=str(changed),
            nvevidence_python_archive_sha256="f" * 64,
        )
        == "3" * 64
    )
    assert (
        _render(template, chutes_byovm=True, nvevidence_python_archive_sha256="e" * 64)
        == "e" * 64
    )
    require = _nvevidence(
        "Require the NVIDIA evidence runtime's pinned CPython 3.12 archive"
    )
    that = require["ansible.builtin.assert"]["that"]
    good = {
        "nvevidence_python_archive_src": "/py312.tar.gz",
        "nvevidence_python_expected_sha256": "3" * 64,
    }
    assert all(_evaluate(item, **good) for item in that)
    absent = _copy_lock(
        tmp_path, GPU_LOCK, "absent.json", **{"cpython-3.12-archive": None}
    )
    missing = _render(
        template, chutes_byovm=False, gpu_build_inputs_manifest_src=str(absent)
    )
    for broken in (
        dict(good, nvevidence_python_archive_src=""),
        dict(good, nvevidence_python_expected_sha256=missing),
        dict(good, nvevidence_python_expected_sha256="not-declared"),
    ):
        assert not all(_evaluate(item, **broken) for item in that), broken


def test_the_nvevidence_venv_runs_on_the_pinned_312_runtime_and_a_wrong_archive_refuses():
    tasks = list(
        _flatten(
            yaml.safe_load(
                (GUEST / "roles/guest-services/tasks/install-nvevidence-cli.yml").read_text()
            )
        )
    )
    names = [task.get("name") for task in tasks]
    order = [
        names.index(name)
        for name in (
            "Resolve the NVIDIA evidence CPython archive's expected digest",
            "Require the NVIDIA evidence runtime's pinned CPython 3.12 archive",
            "Copy the pinned NVIDIA evidence Python archive",
            "Verify the NVIDIA evidence Python archive before extraction",
            "Check the NVIDIA evidence Python archive digest",
            "Extract the NVIDIA evidence Python runtime into the measured root",
            "Check the installed NVIDIA evidence runtime version",
            "Create the isolated NVIDIA evidence virtualenv",
            "Validate NVIDIA evidence imports from locked dependencies",
        )
    ]
    assert order == sorted(order)
    check = _nvevidence("Check the NVIDIA evidence Python archive digest")[
        "ansible.builtin.assert"
    ]["that"]
    assert check == [
        "nvevidence_python_archive.stat.checksum == nvevidence_python_expected_sha256"
    ]
    assert _evaluate(
        check[0],
        nvevidence_python_archive={"stat": {"checksum": "3" * 64}},
        nvevidence_python_expected_sha256="3" * 64,
    )
    assert not _evaluate(
        check[0],
        nvevidence_python_archive={"stat": {"checksum": "4" * 64}},
        nvevidence_python_expected_sha256="3" * 64,
    )
    stat = _nvevidence("Verify the NVIDIA evidence Python archive before extraction")[
        "ansible.builtin.stat"
    ]
    assert stat["checksum_algorithm"] == "sha256"
    extract = _nvevidence(
        "Extract the NVIDIA evidence Python runtime into the measured root"
    )["ansible.builtin.unarchive"]
    assert extract["dest"] == "/opt/chutes-nvevidence/python"
    assert extract["extra_opts"] == ["--strip-components=1"]
    version = _nvevidence("Check the installed NVIDIA evidence runtime version")[
        "ansible.builtin.command"
    ]["argv"]
    assert version == [
        "/opt/chutes-nvevidence/python/bin/python3.12",
        "-c",
        "import sys; assert sys.version_info[:3] == (3, 12, 4)",
    ]
    venv = _nvevidence("Create the isolated NVIDIA evidence virtualenv")[
        "ansible.builtin.command"
    ]
    assert venv["argv"] == [
        "/opt/chutes-nvevidence/python/bin/python3.12",
        "-m",
        "venv",
        "/opt/chutes-nvevidence/venv",
    ]
    text = (GUEST / "roles/guest-services/tasks/install-nvevidence-cli.yml").read_text()
    assert "/opt/chutes-guest/venv/bin/python" not in text


# --- the playbooks' class gates ---------------------------------------------------------------------


def test_the_cpu_play_refuses_gpu_artifact_and_the_gpu_play_requires_it():
    cpu = yaml.safe_load((GUEST / "playbooks/cpu-tee-vm.yml").read_text())[0]
    names = [task["name"] for task in cpu["tasks"]]
    index = names.index("Refuse the GPU artifact flag on a CPU build")
    assert index < names.index("Load the committed CPU build-input lock")
    task = cpu["tasks"][index]
    assert "when" not in task
    (expression,) = task["ansible.builtin.assert"]["that"]
    assert _evaluate(expression) is True
    assert _evaluate(expression, gpu_artifact=False) is True
    for value in (True, "true", "yes"):
        assert _evaluate(expression, gpu_artifact=value) is False
    assert "always" in cpu["tags"]
    gpu = yaml.safe_load((GUEST / "playbooks/gpu-tee-vm.yml").read_text())[0]
    gate = gpu["tasks"][0]["ansible.builtin.assert"]["that"]
    assert gate[0] == "gpu_artifact | default(false) | bool"
    evidence = next(
        task
        for task in gpu["tasks"]
        if task["name"] == "Require the remaining GPU build and signing evidence"
    )["ansible.builtin.assert"]["that"]
    assert "ubuntu_major == '26'" in evidence and "ubuntu_minor == '04'" in evidence


@pytest.mark.parametrize(
    ("base", "resolved", "ok"),
    [
        (GPU_LOCK, GPU_LOCK, True),
        (SNP_LOCK, SNP_LOCK, True),
        (GPU_LOCK, CPU_LOCK, False),
        (SNP_LOCK, CPU_LOCK, False),
    ],
)
def test_play_ones_byte_check_refuses_another_classs_lock(base, resolved, ok):
    """GPU play 1 checks the resolved manifest byte-for-byte against the committed class lock, so a
    manifest equal to the CPU lock fails before any VM work.
    """

    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "guest-tools/scripts/gpu-resolved-build-inputs.py"),
            "--base",
            str(base),
            "--resolved",
            str(resolved),
        ],
        capture_output=True,
        text=True,
    )
    assert (result.returncode == 0) is ok, result.stderr


# --- The build's out-of-tree files ---------------------------------------------------------


def _workflow():
    spec = importlib.util.spec_from_file_location(
        "gpu_2604_line_artifact_workflow",
        ROOT / "guest-tools/scripts/gpu-artifact-workflow.py",
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def build(tmp_path, monkeypatch):
    workflow = _workflow()
    files = {}
    for name in (
        "ca.crt",
        "launch.pub",
        "cosign.pub",
        "inputs.json",
        "source.json",
        "vmlinuz",
        "python313.tar.gz",
        "python312.tar.gz",
    ):
        files[name] = tmp_path / name
        files[name].write_text(json.dumps({"launch_public_key_id": "a" * 64}))
    commands = []
    monkeypatch.setattr(workflow, "_run", lambda argv, cwd=None: commands.append(argv))
    monkeypatch.setattr(workflow, "_verify_pipeline_source_manifest", lambda args: None)
    monkeypatch.setattr(workflow, "_reject_stale_gpu_checkpoints", lambda *a, **k: None)

    def args(**changes):
        values = {
            "validator_ca": files["ca.crt"],
            "launch_public_key": files["launch.pub"],
            "launch_key_epoch": 1,
            "cosign_public_key": files["cosign.pub"],
            "build_inputs": files["inputs.json"],
            "source_manifest": files["source.json"],
            "extra_vars_files": [],
            "kernel_bzimage": files["vmlinuz"],
            "python_archive": files["python313.tar.gz"],
            "nvevidence_python_archive": files["python312.tar.gz"],
        }
        values.update(changes)
        return argparse.Namespace(**{k: v for k, v in values.items() if v is not ...})

    return workflow, files, commands, args


def test_the_build_files_reach_ansible_as_pipeline_variables(build):
    workflow, files, commands, args = build
    workflow.build_stage(args())
    argv = commands[-1]
    for variable, name in (
        ("guest_kernel_bzimage_src", "vmlinuz"),
        ("guest_python_archive_src", "python313.tar.gz"),
        ("nvevidence_python_archive_src", "python312.tar.gz"),
    ):
        index = argv.index(f"{variable}={files[name].resolve()}")
        assert argv[index - 1] == "-e"
        assert variable in workflow.PIPELINE_ARGUMENT_KEYS


def test_the_build_passes_the_gpu_line_version_the_playbook_asserts(build):
    """group_vars/all.yml reads the CPU line's VERSION, so the workflow passes the version
    gpu-tee-vm.yml asserts as a pipeline variable: a build without overlays runs and its binding
    names no overlay."""
    workflow, _files, commands, args = build
    asserted = [
        condition
        for play in yaml.safe_load((GUEST / "playbooks/gpu-tee-vm.yml").read_text())
        for task in play.get("tasks") or []
        for condition in (task.get("ansible.builtin.assert") or {}).get("that") or []
        if isinstance(condition, str) and "vm_version" in condition
    ]
    assert asserted == [f"(vm_version | string) == '{workflow.CURRENT_GPU_VERSION}'"]
    workflow.build_stage(args())
    argv = commands[-1]
    index = argv.index(f"vm_version={workflow.CURRENT_GPU_VERSION}")
    assert argv[index - 1] == "-e"
    assert "vm_version" in workflow.PIPELINE_ARGUMENT_KEYS
    assert not [item for item in argv if item.startswith("@")]
    (source,) = [item for item in argv if item.startswith("gpu_build_binding_src=")]
    binding = json.loads(Path(source.split("=", 1)[1]).read_text())
    assert set(binding) == {
        "schema",
        "version",
        "source_manifest_sha256",
        "build_inputs_sha256",
    }


def test_every_check_of_the_release_label_takes_the_current_one():
    """The locks carry the label the workflow builds under; the source and lock tools and the guest's
    measured boot gate accept it."""
    from chutes_agent import gpu_boot_gate

    scripts = ROOT / "guest-tools/scripts"
    label = _workflow().CURRENT_GPU_VERSION
    patterns = [gpu_boot_gate._RELEASE_VERSION_RE] + [
        runpy.run_path(str(scripts / name))["SOURCE_IDENTITY_RE"]
        for name in (
            "gpu-artifact-source.py",
            "gpu-resolved-build-inputs.py",
            "gpu-source-manifest.py",
        )
    ]
    for path in (GPU_LOCK, SNP_LOCK):
        assert json.loads(path.read_bytes())["source_identity"] == label
        assert path.name.endswith(f"-{label}.json")
    for pattern in patterns:
        for accepted in (label, "1.14.0", "1.14.0+vms1", "10.0.3+a.b-c"):
            assert pattern.fullmatch(accepted), (pattern.pattern, accepted)
        for refused in (
            "1.14",
            "1.14.0+",
            "1.15.0 ",
            "1.14.0+vms/14",
            "1.14.0+.a",
            "1.14.0-vms14",
            "1.14.0+a+b",
        ):
            assert not pattern.fullmatch(refused), (pattern.pattern, refused)


def test_an_overlay_that_sets_the_gpu_line_version_is_refused(build, tmp_path):
    workflow, _files, commands, args = build
    overlay = tmp_path / "version.yml"
    overlay.write_text(yaml.safe_dump({"vm_version": "1.14.0"}))
    with pytest.raises(ValueError, match="sets pipeline arguments"):
        workflow.build_stage(args(extra_vars_files=[overlay]))
    assert commands == []


@pytest.mark.parametrize(
    "attribute", ["kernel_bzimage", "python_archive", "nvevidence_python_archive"]
)
@pytest.mark.parametrize("problem", ["missing", "absent", "directory", "symlink"])
def test_a_missing_or_irregular_build_file_refuses_before_ansible(
    build, tmp_path, attribute, problem
):
    workflow, files, commands, args = build
    value = {
        "missing": ...,
        "absent": tmp_path / "no-such-file",
        "directory": tmp_path,
        "symlink": tmp_path / "link",
    }[problem]
    if problem == "symlink":
        value.symlink_to(files["vmlinuz"])
    option = "--" + attribute.replace("_", "-")
    with pytest.raises(ValueError, match=re.escape(option)):
        workflow.build_stage(args(**{attribute: value}))
    assert commands == []


def test_the_docs_build_examples_carry_the_required_build_files():
    """Every ``gpu-artifact-workflow.py build`` example of docs/building-images.md and
    docs/development-builds.md carries the required arguments (a managed build also the bzImage, an
    ``--owner-vm`` build none) and the source stage's 1.14.0 file names, so a copied example runs."""

    readme = (ROOT / "docs/building-images.md").read_text()
    development = (ROOT / "docs/development-builds.md").read_text()
    examples = [
        command
        for text in (readme, development)
        for block in re.findall(r"```bash\n(.*?)```", text, re.S)
        for command in block.split("\n\n")
        if "gpu-artifact-workflow.py build" in command
    ]
    examples += re.findall(
        r"3\. \*\*build\*\*: `(gpu-artifact-workflow\.py build[^`]*)`", readme
    )
    assert len(examples) == 3
    for example in examples:
        for option in (
            "--build-inputs",
            "--source-manifest",
            "--python-archive",
            "--nvevidence-python-archive",
        ):
            assert option in example, (option, example)
        assert ("--kernel-bzimage" in example) is ("--owner-vm" not in example), example
        assert "gpu-1.15.0.resolved-build-inputs.json" in example, example
        assert "gpu-1.15.0.source-manifest.json" in example, example


def test_an_owner_build_refuses_the_bzimage_and_keeps_the_archive_kernel(
    build, tmp_path
):
    workflow, files, commands, args = build
    application = tmp_path / "app"
    application.mkdir()
    entrypoint = application / "run"
    entrypoint.write_bytes(b"#!/bin/sh\nexit 0\n")
    entrypoint.chmod(0o555)
    owner = {
        "owner_vm": True,
        "application_dir": application,
        "application_entrypoint": "/opt/application/run",
    }
    with pytest.raises(ValueError, match="--kernel-bzimage is for managed builds"):
        workflow.build_stage(args(**owner))
    assert commands == []
    workflow.build_stage(args(kernel_bzimage=..., **owner))
    argv = commands[-1]
    assert argv[3] == "playbooks/gpu-byovm.yml"
    assert not any(item.startswith("guest_kernel_bzimage_src=") for item in argv)
    assert f"guest_python_archive_src={files['python313.tar.gz'].resolve()}" in argv
    assert (
        f"nvevidence_python_archive_src={files['python312.tar.gz'].resolve()}" in argv
    )


@pytest.mark.parametrize(
    "key",
    [
        "gpu_build_inputs_manifest_src",
        "guest_kernel_bzimage_src",
        "guest_python_archive_src",
        "nvevidence_python_archive_src",
    ],
)
def test_an_overlay_that_re_points_a_lock_or_build_file_is_refused(
    build, tmp_path, key
):
    workflow, _files, commands, args = build
    overlay = tmp_path / f"{key}.yml"
    overlay.write_text(yaml.safe_dump({"validator": "5dev", key: "/elsewhere"}))
    with pytest.raises(ValueError, match="sets pipeline arguments"):
        workflow.build_stage(args(extra_vars_files=[overlay]))
    assert commands == []


@pytest.mark.parametrize(
    "key",
    [
        "guest_python_expected_sha256",
        "guest_python_archive",
        "nvevidence_python_expected_sha256",
        "nvevidence_python_archive",
    ],
)
def test_an_overlay_that_replaces_a_digest_checks_value_is_refused(
    build, tmp_path, key
):
    """An overlay of a value a CPython archive digest check derives itself
    (an extra-var outranks the set_fact and the register) is refused before Ansible runs.
    """
    workflow, _files, commands, args = build
    overlay = tmp_path / f"{key}.yml"
    overlay.write_text(yaml.safe_dump({"validator": "5dev", key: "0" * 64}))
    with pytest.raises(ValueError, match="digest checks derive themselves"):
        workflow.build_stage(args(extra_vars_files=[overlay]))
    assert commands == []


def test_the_cpu_checkpoint_key_binds_the_gpu_class_lock_by_name_and_content():
    """The CPython lookup the pinned-runtime play runs before the checkpoint cut names
    gpu_build_inputs_manifest_src, so the checkpoint key binds its value and its file's content
    (unset on a CPU build); both lookup task files pass it as a keyed file."""

    spec = importlib.util.spec_from_file_location(
        "gpu_2604_line_build_checkpoint", ROOT / "guest-tools/scripts/build-checkpoint.py"
    )
    tool = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(tool)
    assert "gpu_build_inputs_manifest_src" in tool.KEYED_VARIABLES
    assert (
        tool.KEYED_FILES["gpu_build_inputs_manifest"] == "gpu_build_inputs_manifest_src"
    )
    assert "guest_hwe_kernel_version" in tool.KEYED_VARIABLES
    for name in ("lookup.yml", "guest-scope.yml"):
        text = (GUEST / "roles/build-checkpoint/tasks" / name).read_text()
        assert (
            "gpu_build_inputs_manifest={{ gpu_build_inputs_manifest_src | default('') }}"
            in text
        ), name
