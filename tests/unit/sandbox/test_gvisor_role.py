"""The sandbox-node role's gVisor runtime: the pin table against the shared module, the
exec-identity wrapper's behaviour, containers.conf, the sandboxd units' rlimits and the tasks'
wiring. Function-based tests.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml
from chutes_sandbox_common import sandbox_session as ss

REPO = Path(__file__).resolve().parents[3]
ROLE = REPO / "ansible/guest/roles/sandbox-node"
FILES = ROLE / "files"


def _defaults() -> dict:
    return yaml.safe_load((ROLE / "defaults/main.yml").read_text("utf-8"))


def _tasks(name: str) -> list:
    return yaml.safe_load((ROLE / "tasks" / name).read_text("utf-8"))


def test_the_pin_table_names_exactly_the_shared_modules_binaries():
    defaults = _defaults()
    pins = defaults["sandbox_gvisor_binaries"]
    assert [pin["name"] for pin in pins] == list(ss.GVISOR_BINARIES)
    assert all(len(pin["sha256"]) == 64 for pin in pins)
    assert not any("fd-parking" in pin["name"] for pin in pins)
    assert defaults["sandbox_gvisor_release"] == "release-20261116.0"
    assert defaults["sandbox_gvisor_url"].endswith(
        "/release/20261116.0/x86_64/gvisor.tar.bz2"
    )
    tarball = defaults["sandbox_gvisor_tarball"]
    assert len(tarball["sha256"]) == 64 and len(tarball["sha512"]) == 128
    # The qualified installed files (results/gvisor-files.sha256): runsc and the gofer's Sentry
    by_name = {pin["name"]: pin["sha256"] for pin in pins}
    assert by_name["runsc"].startswith("946f34ba")
    assert by_name["gvisor-bin/gvisor_sentry"].startswith("7a0d5889")


def test_the_role_paths_are_the_shared_modules():
    defaults = _defaults()
    assert defaults["sandbox_gvisor_exec_wrapper"] == ss.GVISOR_EXEC_WRAPPER_PATH
    assert defaults["sandbox_gvisor_files_helper"] == ss.GVISOR_FILES_HELPER_PATH
    assert defaults["sandbox_gvisor_bin_dir"] + "/runsc" == ss.GVISOR_RUNSC_PATH


def test_the_role_installs_gvisor_on_the_standard_image_only():
    tasks = _tasks("main.yml")
    (include,) = [t for t in tasks if t.get("name") == "Install the gVisor runtime"]
    assert include["ansible.builtin.include_tasks"] == "gvisor.yml"
    assert include["when"] == "not (sandbox_openshell | default(false) | bool)"
    names = [t.get("name") for t in tasks]
    # after the packages, the measured configuration and containers.conf
    assert names.index("Install the gVisor runtime") > names.index(
        "Install the constant container files, the client certificate and the table"
    )


def test_every_image_carries_the_measured_busybox_before_its_runtime():
    """The measured busybox (busybox.yml) is the runc workload init's shell on every image this
    role builds, the OpenShell variant's included (its grader runs that init after the grade
    handoff), and the gVisor slots' files helper: main.yml includes it with no condition, before
    the gVisor runtime and the variant, and gvisor.yml no longer installs it."""
    tasks = _tasks("main.yml")
    names = [t.get("name") for t in tasks]
    busybox = tasks[
        names.index("Install the measured busybox, the workload init's shell")
    ]
    assert busybox["ansible.builtin.include_tasks"] == "busybox.yml"
    assert "when" not in busybox
    assert names.index("Install the measured busybox, the workload init's shell") < min(
        names.index("Install the gVisor runtime"),
        names.index("Install the OpenShell variant"),
    )
    gvisor = [task["name"] for task in _tasks("gvisor.yml")]
    assert not any("busybox" in name for name in gvisor)
    (directory,) = [
        task
        for task in _tasks("busybox.yml")
        if task["name"] == "Create the files helper's directory"
    ]
    assert directory["ansible.builtin.file"]["path"] == (
        "{{ sandbox_gvisor_files_helper | dirname }}"
    )


def test_the_gvisor_tasks_check_every_file_and_leave_nothing_on_run():
    tasks = _tasks("gvisor.yml")
    names = [task["name"] for task in tasks]
    download = tasks[
        names.index(
            "Download the pinned gVisor release, checked against its published sha512"
        )
    ]
    assert download["ansible.builtin.get_url"]["checksum"] == (
        "sha512:{{ sandbox_gvisor_tarball.sha512 }}"
    )
    install = tasks[
        names.index(
            "Install runsc and its pinned sidecars (each checked against its pin; fd-parking never)"
        )
    ]
    argv = install["ansible.builtin.command"]["argv"]
    assert argv[:3] == ["/usr/bin/python3", "-I", "-B"]
    assert "--sha256" in argv and "--sha512" in argv and "--pins" in argv
    refuse = tasks[
        names.index(
            "Refuse an image with one (the full-root helper is never installed)"
        )
    ]
    assert refuse["ansible.builtin.assert"]["that"] == [
        "sandbox_gvisor_forbidden.matched == 0"
    ]
    probe = tasks[
        names.index(
            "Measure the seccomp podman writes for that profile (a create-only probe on /run)"
        )
    ]
    assert probe["ansible.builtin.command"]["argv"][:4] == [
        "unshare",
        "--mount",
        "--propagation",
        "private",
    ]
    assert names[-1] == "Remove the gVisor staging directory from the build VM's /run"
    assert tasks[-1]["ansible.builtin.file"]["state"] == "absent"
    wrapper = tasks[
        names.index("Install the exec-identity wrapper podman runs as runtime runsc")
    ]
    assert wrapper["ansible.builtin.copy"]["mode"] == "0755"
    assert wrapper["ansible.builtin.copy"]["src"] == "runsc-exec"


@pytest.mark.parametrize(
    "unit", ["chutes-sandboxd@.service", "chutes-sandboxd-warm@.service"]
)
def test_sandboxds_units_lift_the_rlimits_a_gvisor_slot_inherits(unit):
    text = (FILES / unit).read_text("utf-8")
    lines = [line.strip() for line in text.splitlines()]
    assert "LimitNOFILE=1048576" in lines
    assert "LimitNPROC=infinity" in lines
    assert "LimitCORE=0" in lines
    assert "crun" not in text


def test_containers_conf_registers_the_wrapper_as_runsc():
    import tomllib

    document = tomllib.loads((FILES / "containers.conf").read_text("utf-8"))
    # runc is registered as its own exec-identity wrapper beside it (test_runc_exec_wrapper.py)
    assert document["engine"]["runtimes"] == {
        "runsc": [ss.GVISOR_EXEC_WRAPPER_PATH],
        "runc": ["/usr/local/libexec/chutes-sandbox/runc-exec"],
    }


def _wrapper(tmp_path) -> tuple[Path, Path]:
    """The wrapper with its runsc replaced by a recorder (``$0`` and one argument per line)."""
    recorder = tmp_path / "runsc"
    log = tmp_path / "argv.log"
    recorder.write_text(f'#!/bin/sh\nprintf "%s\\n" "$@" > {log}\n')
    recorder.chmod(0o755)
    wrapper = tmp_path / "runsc-exec"
    text = (FILES / "runsc-exec").read_text("utf-8")
    assert text.count("exec /usr/local/bin/runsc ") == 1
    wrapper.write_text(text.replace("exec /usr/local/bin/runsc ", f"exec {recorder} "))
    wrapper.chmod(0o755)
    return wrapper, log


def _run(wrapper: Path, log: Path, *argv: str) -> list[str]:
    bash = shutil.which("bash")
    assert bash
    subprocess.run([bash, str(wrapper), *argv], check=True, timeout=30, env={})
    return log.read_text().splitlines()


@pytest.mark.parametrize("form", ["joined", "split"])
def test_the_wrapper_adds_the_internal_pid_file_to_conmons_exec(tmp_path, form):
    wrapper, log = _wrapper(tmp_path)
    pid = "/var/lib/containers/sbx/x/overlay-containers/c/userdata/s/exec_pid"
    pid_args = [f"--pid-file={pid}"] if form == "joined" else ["--pid-file", pid]
    argv = [
        "--root=/var/run/runsc",
        "--platform=systrap",
        "--network=host",
        "--oci-seccomp",
        "--overlay2=none",
        "exec",
        *pid_args,
        "--process",
        "/x/exec-process-1",
        "--detach",
        "cid",
    ]
    assert _run(wrapper, log, *argv) == [
        *argv[:6],
        f"--internal-pid-file={pid}.internal",
        *argv[6:],
    ]


@pytest.mark.parametrize(
    "argv",
    [
        [
            "--root=/var/run/runsc",
            "create",
            "--bundle",
            "/b",
            "--pid-file",
            "/p",
            "cid",
        ],
        ["--root=/var/run/runsc", "start", "cid"],
        ["--root=/var/run/runsc", "exec", "--process", "/x", "cid"],
        ["exec", "--internal-pid-file=/q", "--pid-file", "/p", "cid"],
        ["--root=/var/run/runsc", "kill", "--pid=3", "cid", "KILL"],
        ["--version"],
    ],
)
def test_the_wrapper_passes_every_other_call_through_unchanged(tmp_path, argv):
    wrapper, log = _wrapper(tmp_path)
    assert _run(wrapper, log, *argv) == argv


def test_the_wrapper_is_root_executable_text_without_logging():
    path = FILES / "runsc-exec"
    text = path.read_text("utf-8")
    assert text.startswith("#!/bin/bash\n")
    for word in ("tee ", ">>", "logger", "/var/tmp", "echo "):
        assert word not in text.split("set -u", 1)[1]
    assert os.access(path, os.R_OK)


def test_the_files_helper_is_the_pinned_busybox_static_checked_before_its_copy():
    """The copier's busybox is the image's pinned busybox-static (the version qualification found in
    the image built from the apt snapshot); the build installs exactly that version and refuses a
    helper source the package does not ship, before the copy. The image re-check runs the copier on
    the image."""
    defaults = _defaults()
    assert defaults["sandbox_gvisor_busybox_package"] == "busybox-static"
    assert defaults["sandbox_gvisor_busybox_version"] == "1:1.37.0-7ubuntu1"
    assert defaults["sandbox_gvisor_files_helper_source"] == "/usr/bin/busybox"
    assert defaults["sandbox_gvisor_files_helper"] == ss.GVISOR_FILES_HELPER_PATH
    tasks = _tasks("busybox.yml")
    names = [task["name"] for task in tasks]
    install = names.index(
        "Install the pinned busybox-static, the files helper's source"
    )
    check = names.index("Refuse a busybox that is not the pinned busybox-static's")
    copy = names.index(
        "Copy the image's static busybox as the init's shell and the gVisor slots' files helper"
    )
    assert install < check < copy
    assert tasks[install]["ansible.builtin.apt"] == {
        "name": "{{ sandbox_gvisor_busybox_package }}={{ sandbox_gvisor_busybox_version }}",
        "state": "present",
    }
    version = next(
        task
        for task in tasks
        if task.get("register") == "sandbox_gvisor_busybox_installed"
    )
    assert version["ansible.builtin.command"]["argv"] == [
        "dpkg-query",
        "-W",
        "-f=${Version}",
        "{{ sandbox_gvisor_busybox_package }}",
    ]
    that = " ".join(tasks[check]["ansible.builtin.assert"]["that"])
    assert (
        "sandbox_gvisor_busybox_installed.stdout == sandbox_gvisor_busybox_version"
        in that
    )
    assert "sandbox_gvisor_busybox_files.stdout_lines" in that
    assert tasks[copy]["ansible.builtin.copy"]["src"] == (
        "{{ sandbox_gvisor_files_helper_source }}"
    )


@pytest.mark.parametrize(
    "unit", ["chutes-sandboxd@.service", "chutes-sandboxd-warm@.service"]
)
def test_sandboxds_units_memory_max_is_computed_from_the_codes_constants(unit):
    """sandboxd's MemoryMax is the bound its constants give (its podman and helpers run in the
    sandbox's cgroup, not its unit's): the store (1 GiB charged, its outputs on the unit's tmpfs and
    its records charged at their memory cost), every upload's one buffer with its read chunk and
    feed write, the JSON bodies' budget, the measured process and a margin. Computed here from the
    same constants, not pinned, and checked against the unit's line."""
    from chutes_sandboxd import memory
    from chutes_sandboxd.app import (
        JSON_MEMORY_BYTES,
        MAX_BODY_BYTES,
        MAX_IN_FLIGHT,
        UPLOAD_READ_CHUNK,
    )
    from chutes_sandboxd.podman import FEED_WRITE_BYTES
    from chutes_sandboxd.store import STORE_LIMIT_BYTES

    bound = (
        STORE_LIMIT_BYTES
        + MAX_IN_FLIGHT * (MAX_BODY_BYTES + UPLOAD_READ_CHUNK + FEED_WRITE_BYTES)
        + JSON_MEMORY_BYTES
        + memory.SANDBOXD_BASELINE_BYTES
        + memory.MEMORY_MARGIN_BYTES
    )
    assert bound == memory.MEMORY_MAX_BYTES
    mib = -(-bound // 1024**2)
    lines = (FILES / unit).read_text("utf-8").splitlines()
    (limit,) = [line for line in lines if line.startswith("MemoryMax=")]
    assert limit == f"MemoryMax={mib}M" == "MemoryMax=" + memory.memory_max_setting()


def test_the_role_refuses_anything_but_the_helper_in_its_directory():
    """The helper's directory is bound at /.chutes-sandbox in every gVisor slot, so the build
    refuses it unless it holds the helper alone."""
    tasks = _tasks("busybox.yml")
    names = [task["name"] for task in tasks]
    copy = names.index(
        "Copy the image's static busybox as the init's shell and the gVisor slots' files helper"
    )
    listing = names.index("List the files helper's directory")
    check = names.index("Refuse anything but the helper in its directory")
    assert copy < listing < check
    assert tasks[listing]["ansible.builtin.find"]["hidden"] is True
    assert tasks[listing]["ansible.builtin.find"]["file_type"] == "any"
    (that,) = tasks[check]["ansible.builtin.assert"]["that"]
    assert "== [sandbox_gvisor_files_helper]" in that
