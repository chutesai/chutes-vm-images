"""Every CPU class and every GPU composition grows its root by 12G.

The sealed CPU root holds about 5.5 GiB, and every seal step moves the whole root partition,
so ``cpu-tee-vm.yml`` grows the base cloud image by ``base_img_resize: "12G"``
(``ansible/guest/vars/cpu-release.yml``). run-vm's default, which ``gpu-tee-vm.yml`` (and so
``gpu-byovm.yml``) takes, is the same ``12G``. The
dm-verity role fails a build whose root has less than 2 GiB free after its last install, naming
the growth variable and both ways to raise it (``-e`` on a CPU build; an ``--extra-vars-file``
overlay on a GPU owner build, which ``gpu-artifact-workflow.py build --owner-vm`` accepts).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import shlex
import stat
import subprocess
from pathlib import Path

import yaml
from jinja2 import Environment, StrictUndefined

ROOT = Path(__file__).resolve().parents[2]
GUEST = ROOT / "ansible/guest"
DM_VERITY_TASKS = GUEST / "roles/dm-verity/tasks/main.yml"

MEASURE = "Measure the build guest root filesystem after its last install"
PARSE = "Parse the build guest root filesystem space"
RECORD = "Record the build guest root filesystem space in the build log"
REQUIRE = "Require 2 GiB free in the build guest root filesystem"
CHECK = (MEASURE, PARSE, RECORD, REQUIRE)
CHROOT_INSTALL = "Install verity + overlayroot packages in the chroot"
SCRUB = "Scrub nondeterministic build residue before sealing the root"
RECONSTRUCT = "Reconstruct the final root before sealing"
FORMAT = "veritysetup format the root partition -> hash tree + root hash"
TWO_GIB = 2 * 1024**3


def _plays(name):
    return yaml.safe_load((GUEST / "playbooks" / name).read_text())


def _dm_verity_body():
    outer = yaml.safe_load(DM_VERITY_TASKS.read_text())[0]
    (body,) = [
        task
        for task in outer["block"]
        if task["name"] == "dm-verity body (always detaches the loop + removes the raw)"
    ]
    return body["block"]


def _task(body, name):
    (task,) = [task for task in body if task["name"] == name]
    return task


def _sets_growth(node):
    if isinstance(node, dict):
        return "base_img_resize" in node or any(
            _sets_growth(value) for value in node.values()
        )
    if isinstance(node, list):
        return any(_sets_growth(value) for value in node)
    return False


def test_cpu_classes_and_the_gpu_grow_the_base_image_by_12g():
    release = yaml.safe_load((GUEST / "vars/cpu-release.yml").read_text())
    assert release["base_img_resize"] == "12G"
    defaults = yaml.safe_load((GUEST / "roles/run-vm/defaults/main.yml").read_text())
    # run-vm's default, which every GPU composition takes, is the CPU classes' exact 12G.
    assert defaults["base_img_resize"] == "12G"
    # run-vm grows the image by the variable, and only there.
    run_vm = (GUEST / "roles/run-vm/tasks/main.yml").read_text()
    assert 'qemu-img resize "{{ base_img_path }}" +{{ base_img_resize }}' in run_vm
    assert run_vm.count("base_img_resize") == 1

    # The CPU playbook's run-vm play (like every CPU play) loads the CPU release vars, whose
    # vars_files precedence is above every inventory and group variable.
    cpu = _plays("cpu-tee-vm.yml")
    run_vm_plays = [
        play
        for play in cpu
        if any(
            task.get("ansible.builtin.include_role", {}).get("name") == "run-vm"
            for task in play.get("tasks", [])
        )
    ]
    assert len(run_vm_plays) == 1 and run_vm_plays[0]["hosts"] == "host"
    for play in cpu:
        assert "../vars/cpu-release.yml" in play["vars_files"]
        assert not _sets_growth(play.get("vars", {}))
    # Every CPU class builds through that playbook; the owner wrapper adds no growth of its own.
    byovm = _plays("cpu-byovm.yml")
    assert [entry["ansible.builtin.import_playbook"] for entry in byovm] == [
        "cpu-tee-vm.yml"
    ]
    assert not _sets_growth(byovm)

    # The GPU playbook never loads the CPU vars and sets no growth, so run-vm's 12G default holds.
    gpu = _plays("gpu-tee-vm.yml")
    assert any(
        task.get("ansible.builtin.include_role", {}).get("name") == "run-vm"
        for play in gpu
        for task in play.get("tasks", [])
    )
    for play in gpu:
        assert "../vars/cpu-release.yml" not in play.get("vars_files", [])
        assert not _sets_growth(play)
    assert not _sets_growth(_plays("gpu-byovm.yml"))

    # No inventory, group variable or overlay sets the growth: the CPU release vars and the
    # run-vm default are its only two values.
    setters = sorted(
        path.relative_to(GUEST).as_posix()
        for path in GUEST.rglob("*.yml")
        if re.search(r"^\s*base_img_resize\s*:", path.read_text(), re.MULTILINE)
    )
    assert setters == ["roles/run-vm/defaults/main.yml", "vars/cpu-release.yml"]
    inventories = sorted(GUEST.glob("inventory.*.yml"))
    assert {path.name for path in inventories} >= {
        "inventory.cpu.yml",
        "inventory.storage.yml",
        "inventory.snp.yml",
        "inventory.storage-snp.yml",
        "inventory.tdx-gcp.yml",
        "inventory.snp-gcp.yml",
        "inventory.tdx-vms-gpu.yml",
        "inventory.snp-vms-gpu.yml",
    }


def test_free_space_check_runs_after_the_last_install_and_before_the_seal():
    body = _dm_verity_body()
    names = [task["name"] for task in body]
    positions = [names.index(name) for name in CHECK]
    assert positions == list(range(positions[0], positions[0] + len(CHECK)))
    assert names.index(CHROOT_INSTALL) < positions[0]
    assert positions[-1] < names.index(SCRUB) < names.index(RECONSTRUCT)
    assert names.index(RECONSTRUCT) < names.index(FORMAT)
    # Nothing after the check installs a package into the root.
    for task in body[positions[-1] + 1 :]:
        assert not {"ansible.builtin.apt", "ansible.builtin.package", "apt"} & set(task)
        text = yaml.safe_dump(task)
        assert not re.search(r"\bapt(-get)?\s+(-\S+\s+)*install\b", text), task["name"]
    # The check runs unconditionally inside the dm-verity body, on every sealed image.
    for name in CHECK:
        task = _task(body, name)
        assert not {"when", "ignore_errors", "failed_when"} & set(task), name
    # The dm-verity play runs on the build host after every build guest play of the CPU
    # playbook (the guest's installs), so the chroot's install is the last one before it.
    cpu = _plays("cpu-tee-vm.yml")
    sealing = [
        index
        for index, play in enumerate(cpu)
        if play["name"] == "Convert root to read-only dm-verity + encrypted scratch"
    ]
    assert sealing and cpu[sealing[0]]["hosts"] == "host"
    assert max(i for i, play in enumerate(cpu) if play["hosts"] == "vm") < sealing[0]


def test_free_space_check_fails_below_2_gib_and_names_the_growth_variable():
    body = _dm_verity_body()
    require = _task(body, REQUIRE)["ansible.builtin.assert"]
    assert require["that"] == ["(verity_root_free_bytes | int) >= 2147483648"]
    assert 2147483648 == TWO_GIB
    environment = Environment(undefined=StrictUndefined)
    (condition,) = require["that"]
    for free, passes in (
        (str(TWO_GIB - 1), False),
        (str(TWO_GIB), True),
        (str(TWO_GIB + 4096), True),
        ("0", False),
    ):
        rendered = environment.from_string("{{ " + condition + " }}").render(
            verity_root_free_bytes=free
        )
        assert rendered == str(passes), free
    message = " ".join(require["fail_msg"].split())
    assert "base_img_resize" in message
    assert "less than 2 GiB" in message
    assert "-e base_img_resize=SIZE" in message
    assert "ansible/guest/vars/cpu-release.yml" in message
    # A GPU owner build runs from overlays only, so the message names that form too.
    assert (
        "a GPU owner build through gpu-artifact-workflow.py build --owner-vm sets "
        "base_img_resize: SIZE in its --extra-vars-file overlay" in message
    )
    assert set(require) == {"that", "fail_msg"}

    record = " ".join(_task(body, RECORD)["ansible.builtin.debug"]["msg"].split())
    for needle in (
        "size {{ verity_root_size_bytes }} bytes",
        "used {{ verity_root_used_bytes }} bytes",
        "free {{ verity_root_free_bytes }} bytes",
        "grown by base_img_resize ({{ base_img_resize | default('the run-vm default') }})",
    ):
        assert needle in record
    parse = _task(body, PARSE)["ansible.builtin.set_fact"]
    for field in ("size", "used", "free"):
        expression = parse[f"verity_root_{field}_bytes"]
        assert f"regex_search('{field}=([0-9]+)'" in expression
        assert expression.endswith("| first }}")


def _measurement_script(mount, device):
    task = _task(_dm_verity_body(), MEASURE)
    shell = task["ansible.builtin.shell"]
    assert set(shell) == {"cmd", "executable"}
    assert shell["executable"] == "/bin/bash"
    assert task["changed_when"] is False
    assert task["register"] == "_vroot_space"
    environment = Environment(undefined=StrictUndefined)
    environment.filters["quote"] = shlex.quote
    return environment.from_string(shell["cmd"]).render(
        verity_root_mount=str(mount), verity_root=device
    )


def _fake_tools(tmp_path, *, mounted, df_lines, df_status=0):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    calls = tmp_path / "calls"
    tools = {
        "mountpoint": f'echo "mountpoint $*" >> {shlex.quote(str(calls))}\n'
        f"exit {0 if mounted else 1}\n",
        "df": f'echo "df $*" >> {shlex.quote(str(calls))}\n'
        + "".join(f"echo {shlex.quote(line)}\n" for line in df_lines)
        + f"exit {df_status}\n",
    }
    for name, body in tools.items():
        path = bin_dir / name
        path.write_text("#!/bin/bash\n" + body)
        path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return bin_dir, calls


def _run(script, bin_dir):
    return subprocess.run(
        ["bash", "-c", script],
        env={**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}"},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


DF_HEADER = "Filesystem 1B-blocks Used Avail"


def test_free_space_measurement_reports_the_root_partition(tmp_path):
    mount = tmp_path / "verity root"
    script = _measurement_script(mount, "/dev/loop7p1")
    bin_dir, calls = _fake_tools(
        tmp_path,
        mounted=True,
        df_lines=[DF_HEADER, "/dev/loop7p1 15837691904 7516192768 7516192768"],
    )
    completed = _run(script, bin_dir)
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout == "size=15837691904 used=7516192768 free=7516192768\n"
    assert calls.read_text().splitlines() == [
        f"mountpoint -q -- {mount}",
        f"df --block-size=1 --output=source,size,used,avail -- {mount}",
    ]
    # The set_fact expressions read the three fields back from that line.
    for field, value in (
        ("size", "15837691904"),
        ("used", "7516192768"),
        ("free", "7516192768"),
    ):
        assert re.search(f"{field}=([0-9]+)", completed.stdout).group(1) == value


def test_free_space_measurement_refuses_another_filesystem(tmp_path):
    script = _measurement_script(tmp_path / "root", "/dev/loop7p1")
    bin_dir, _ = _fake_tools(
        tmp_path,
        mounted=True,
        df_lines=[DF_HEADER, "/dev/sda1 1099511627776 1073741824 1098437885952"],
    )
    completed = _run(script, bin_dir)
    assert completed.returncode != 0
    assert "not the build guest root partition" in completed.stderr
    assert "size=" not in completed.stdout


def test_free_space_measurement_refuses_an_unmounted_root(tmp_path):
    script = _measurement_script(tmp_path / "root", "/dev/loop7p1")
    bin_dir, calls = _fake_tools(
        tmp_path,
        mounted=False,
        df_lines=[DF_HEADER, "/dev/loop7p1 15837691904 7516192768 7516192768"],
    )
    completed = _run(script, bin_dir)
    assert completed.returncode != 0
    assert "is not mounted" in completed.stderr
    assert not any(line.startswith("df ") for line in calls.read_text().splitlines())


def test_free_space_measurement_fails_when_df_fails(tmp_path):
    script = _measurement_script(tmp_path / "root", "/dev/loop7p1")
    bin_dir, _ = _fake_tools(tmp_path, mounted=True, df_lines=[], df_status=1)
    completed = _run(script, bin_dir)
    assert completed.returncode != 0
    assert "size=" not in completed.stdout


def _gpu_artifact_workflow():
    spec = importlib.util.spec_from_file_location(
        "growth_gpu_artifact_workflow",
        ROOT / "guest-tools/scripts/gpu-artifact-workflow.py",
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_a_gpu_owner_build_raises_its_growth_through_its_overlay(tmp_path, monkeypatch):
    """The documented owner override: ``gpu-artifact-workflow.py build
    --owner-vm`` takes only overlays, and one that sets ``base_img_resize`` reaches
    ``ansible-playbook`` as an extra-vars file (above run-vm's role default in Ansible's
    precedence). The workflow passes no growth of its own and refuses no growth key."""

    workflow = _gpu_artifact_workflow()
    for refused in (
        workflow.PIPELINE_ARGUMENT_KEYS,
        workflow.DERIVED_DIGEST_KEYS,
        workflow.OWNER_COMPOSITION_KEYS,
    ):
        assert "base_img_resize" not in refused
    files = {}
    for name in (
        "ca.crt",
        "launch.pub",
        "cosign.pub",
        "inputs.json",
        "source.json",
        "python313.tar.gz",
        "python312.tar.gz",
    ):
        files[name] = tmp_path / name
        files[name].write_text(json.dumps({"launch_public_key_id": "a" * 64}))
    application = tmp_path / "app"
    application.mkdir()
    (application / "run").write_bytes(b"#!/bin/sh\nexit 0\n")
    (application / "run").chmod(0o555)
    overlay = tmp_path / "owner-build.yml"
    overlay.write_text(
        yaml.safe_dump(
            {
                "base_img_resize": "40G",
                "guest_python_archive_sha256": "8" * 64,
                "nvevidence_python_archive_sha256": "c" * 64,
            }
        )
    )
    commands = []
    monkeypatch.setattr(workflow, "_run", lambda argv, cwd=None: commands.append(argv))
    monkeypatch.setattr(workflow, "_verify_pipeline_source_manifest", lambda args: None)
    monkeypatch.setattr(
        workflow, "_reject_stale_gpu_checkpoints", lambda *args, **kwargs: None
    )
    workflow.build_stage(
        argparse.Namespace(
            validator_ca=files["ca.crt"],
            launch_public_key=files["launch.pub"],
            launch_key_epoch=1,
            cosign_public_key=files["cosign.pub"],
            build_inputs=files["inputs.json"],
            source_manifest=files["source.json"],
            extra_vars_files=[overlay],
            kernel_bzimage=None,
            python_archive=files["python313.tar.gz"],
            nvevidence_python_archive=files["python312.tar.gz"],
            owner_vm=True,
            application_dir=application,
            application_entrypoint="/opt/application/run",
        )
    )
    (argv,) = commands
    assert argv[3] == "playbooks/gpu-byovm.yml"
    assert argv.count(f"@{overlay.resolve()}") == 1
    assert argv[argv.index(f"@{overlay.resolve()}") - 1] == "-e"
    # None of the workflow's own -e values names the growth: the overlay's value is the build's.
    assert not [item for item in argv if "base_img_resize" in item]
