"""The TDX owner lifecycle Requires= the runtime RTMR3 extension.

The ``rtmr3-measure`` role adds the ``Requires=`` edge as drop-ins on owner images with the runtime
extender only, never in the unit files: a static ``Requires=`` would break SEV-SNP owner boots
(no RTMRs). ``systemd-analyze verify`` of the rendered drop-ins is mandatory, never skipped.
"""

import shutil
import subprocess
from pathlib import Path

import jinja2
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
ROLE = ROOT / "ansible/guest/roles/rtmr3-measure"
TASKS = ROLE / "tasks/main.yml"
REQUIRE_CONF = ROLE / "files/rtmr3-require.conf"
CPU_CONF = ROLE / "files/tdx-measure-cpu.conf"
GUEST_FILES = ROOT / "ansible/guest/roles/chutes-vm-guest/files"
PLAYBOOKS = ROOT / "ansible/guest/playbooks"
OWNER_UNITS = ["chutes-vm-boot-gate", "chutes-vm-guest"]
MANAGED_LOOP = [
    "attestation-service",
    "chutes-agent",
    "chutes-gpu-mode-gate",
    "chutes-gpu-device-cdi",
    "chutes-gpu-attestation-ready",
]
WHEN = (
    "(rtmr3_runtime_service | default(false) | bool) and "
    "(chutes_byovm | default(false) | bool)"
)
DEST = "/etc/systemd/system/{{ item }}.service.d/30-require-rtmr3.conf"
DIR_TASK = "Create RTMR3 dependency drop-in directories for the owner lifecycle"
COPY_TASK = "Require RTMR3 extension before the owner lifecycle"


def _tasks():
    return {task["name"]: task for task in yaml.safe_load(TASKS.read_text())}


def _play_role_task(playbook, role):
    """The include_role task (with its play) that runs ``role`` in ``playbook``."""
    for play in yaml.safe_load((PLAYBOOKS / playbook).read_text()):
        for task in play.get("tasks", []):
            include = task.get("ansible.builtin.include_role", {})
            if include.get("name") == role:
                return play, task
    raise AssertionError(f"{playbook} runs no {role} role")


def _when_holds(expression, **variables):
    """Evaluate an Ansible ``when`` string (Jinja2 with Ansible's ``bool`` filter)."""
    environment = jinja2.Environment(undefined=jinja2.StrictUndefined)
    environment.filters["bool"] = lambda value: (
        value
        if isinstance(value, bool)
        else str(value).strip().lower() in {"1", "true", "yes", "on"}
    )
    return environment.from_string("{{ (" + expression + ") }}").render(
        **variables
    ) == str(True)


def test_owner_lifecycle_requires_rtmr3_only_on_tdx_byovm():
    tasks = _tasks()
    directories, dropins = tasks[DIR_TASK], tasks[COPY_TASK]
    assert directories["loop"] == dropins["loop"] == OWNER_UNITS
    assert directories["when"] == dropins["when"] == WHEN
    assert directories["ansible.builtin.file"] == {
        "path": "/etc/systemd/system/{{ item }}.service.d",
        "state": "directory",
        "owner": "root",
        "group": "root",
        "mode": "0755",
    }
    assert dropins["ansible.builtin.copy"] == {
        "src": "rtmr3-require.conf",
        "dest": DEST,
        "owner": "root",
        "group": "root",
        "mode": "0644",
    }
    # The managed task keeps its five-unit loop; the drop-in bytes.
    managed = tasks["Require RTMR3 extension before quote and agent services"]
    assert managed["loop"] == MANAGED_LOOP
    assert managed["when"] == "rtmr3_runtime_service | default(false)"
    assert REQUIRE_CONF.read_text() == (
        "[Unit]\nRequires=rtmr3-extend.service\nAfter=rtmr3-extend.service\n"
    )
    # The owner tasks run after the extender unit and before it is enabled.
    order = [task["name"] for task in yaml.safe_load(TASKS.read_text())]
    assert (
        order.index("Install runtime RTMR3 extension service")
        < order.index(DIR_TASK)
        < order.index(COPY_TASK)
        < order.index("Enable runtime RTMR3 extension service")
    )
    # The unit files themselves never carry the edge (it would fail SNP owner boots).
    for unit in OWNER_UNITS:
        text = (GUEST_FILES / f"{unit}.service").read_text()
        assert "Requires=rtmr3-extend" not in text
    # Both paths are in the CPU RTMR3 measured list.
    listed = {
        line.strip()
        for line in CPU_CONF.read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    assert {DEST.replace("{{ item }}", unit) for unit in OWNER_UNITS} <= listed


def test_plays_route_tdx_owner_builds_through_the_tasks_and_skip_snp():
    # CPU: cpu-byovm.yml -> cpu-tee-vm.yml with chutes_byovm, a runtime extender forced by
    # force_dm_verity, and the rtmr3-measure play skipped on every SEV-SNP spelling.
    cpu_byovm = yaml.safe_load((PLAYBOOKS / "cpu-byovm.yml").read_text())[0]
    assert cpu_byovm["ansible.builtin.import_playbook"] == "cpu-tee-vm.yml"
    assert cpu_byovm["vars"]["chutes_byovm"] is True
    assert cpu_byovm["vars"]["debug_build"] is False
    assert cpu_byovm["vars"]["force_dm_verity"] is True
    _play, task = _play_role_task("cpu-tee-vm.yml", "rtmr3-measure")
    assert task["when"] == (
        "(tee_type | default('tdx')) not in ['sev-snp', 'snp', 'amd-snp']"
    )
    runtime = task["vars"]["rtmr3_runtime_service"]
    assert "force_dm_verity" in runtime and "debug_build" in runtime
    # The chutes-vm-guest role runs before rtmr3-measure in the CPU pipeline.
    cpu_tee = (PLAYBOOKS / "cpu-tee-vm.yml").read_text()
    assert cpu_tee.index("name: chutes-vm-guest") < cpu_tee.index("name: rtmr3-measure")
    # GPU owner artifact: gpu-byovm.yml -> gpu-tee-vm.yml with chutes_byovm; its
    # rtmr3-measure play always installs the runtime extender.
    gpu_byovm = yaml.safe_load((PLAYBOOKS / "gpu-byovm.yml").read_text())[0]
    assert gpu_byovm["ansible.builtin.import_playbook"] == "gpu-tee-vm.yml"
    assert gpu_byovm["vars"]["chutes_byovm"] is True
    _play, task = _play_role_task("gpu-tee-vm.yml", "rtmr3-measure")
    assert task["vars"]["rtmr3_runtime_service"] is True
    gpu_tee = (PLAYBOOKS / "gpu-tee-vm.yml").read_text()
    assert gpu_tee.index("name: chutes-vm-guest") < gpu_tee.index("name: rtmr3-measure")


@pytest.mark.parametrize(
    "variables,expected",
    [
        ({"rtmr3_runtime_service": True, "chutes_byovm": True}, True),  # TDX owner
        ({"rtmr3_runtime_service": "True", "chutes_byovm": "true"}, True),
        ({"rtmr3_runtime_service": True, "chutes_byovm": False}, False),  # managed
        ({"rtmr3_runtime_service": True}, False),  # managed (unset)
        ({"rtmr3_runtime_service": False, "chutes_byovm": True}, False),
        ({"chutes_byovm": True}, False),
    ],
)
def test_when_conjunction_selects_only_tdx_owner_images(variables, expected):
    assert _when_holds(WHEN, **variables) is expected


def _render_owner_dropins(root, variables):
    """Apply the two tasks offline: their dest template per loop item, remapped under root."""
    tasks = _tasks()
    rendered = []
    for name in (DIR_TASK, COPY_TASK):
        task = tasks[name]
        if not _when_holds(task["when"], **variables):
            continue
        for item in task["loop"]:
            if name == DIR_TASK:
                path = task["ansible.builtin.file"]["path"]
                assert path.count("{{ item }}") == 1
                (root / path.replace("{{ item }}", item).lstrip("/")).mkdir(
                    parents=True, exist_ok=True
                )
            else:
                dest = task["ansible.builtin.copy"]["dest"]
                assert dest.count("{{ item }}") == 1 and dest.count("{{") == 1
                target = root / dest.replace("{{ item }}", item).lstrip("/")
                shutil.copyfile(
                    ROLE / "files" / task["ansible.builtin.copy"]["src"], target
                )
                rendered.append(target)
    return rendered


def test_offline_render_places_one_dropin_per_owner_unit_and_none_on_managed(tmp_path):
    owner_root = tmp_path / "owner"
    rendered = _render_owner_dropins(
        owner_root, {"rtmr3_runtime_service": True, "chutes_byovm": True}
    )
    unit_dir = owner_root / "etc/systemd/system"
    assert sorted(path.relative_to(unit_dir).as_posix() for path in rendered) == [
        f"{unit}.service.d/30-require-rtmr3.conf" for unit in OWNER_UNITS
    ]
    for path in rendered:
        lines = path.read_text().splitlines()
        assert lines == [
            "[Unit]",
            "Requires=rtmr3-extend.service",
            "After=rtmr3-extend.service",
        ]
    managed_root = tmp_path / "managed"
    assert (
        _render_owner_dropins(
            managed_root, {"rtmr3_runtime_service": True, "chutes_byovm": False}
        )
        == []
    )
    assert not managed_root.exists()


def _install(source, destination, mode=0o644):
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
    destination.chmod(mode)


def test_systemd_verifies_the_owner_units_with_the_rendered_dropins(tmp_path):
    systemd_analyze = shutil.which("systemd-analyze")
    assert (
        systemd_analyze is not None
    ), "systemd-analyze is mandatory for unit verification"
    root = tmp_path / "root"
    unit_dir = root / "etc/systemd/system"
    for unit in OWNER_UNITS:
        _install(GUEST_FILES / f"{unit}.service", unit_dir / f"{unit}.service")
    _install(ROLE / "files/rtmr3-extend.service", unit_dir / "rtmr3-extend.service")
    rendered = _render_owner_dropins(
        root, {"rtmr3_runtime_service": True, "chutes_byovm": True}
    )
    assert len(rendered) == 2
    # Harness units for everything the owner units and the extender name.
    for target in (
        "sysinit.target",
        "basic.target",
        "shutdown.target",
        "local-fs.target",
        "network-pre.target",
        "network-online.target",
        "network.target",
        "multi-user.target",
        "poweroff.target",
        "chutes-gpu-platform.target",
        "chutes-gpu-miner.target",
    ):
        (unit_dir / target).write_text(f"[Unit]\nDescription=Harness {target}\n")
    for service in (
        "systemd-networkd.service",
        "systemd-modules-load.service",
        "chutes-wireguard.service",
        "chutes-config-volume.service",
        "attestation-service-init.service",
        "attestation-service.service",
        "chutes-agent.service",
        "chutes-gpu-mode-gate.service",
        "chutes-gpu-device-cdi.service",
    ):
        (unit_dir / service).write_text(
            f"[Unit]\nDescription=Harness {service}\n"
            "[Service]\nType=oneshot\nExecStart=/bin/true\n"
        )
    # Executable stubs for every Exec* path.
    for binary in ("/bin/sh", "/bin/true", "/usr/sbin/modprobe"):
        source = Path(binary)
        destination = root / binary.lstrip("/")
        destination.parent.mkdir(parents=True, exist_ok=True)
        if source.exists():
            shutil.copy2(source.resolve(), destination)
        else:  # pragma: no cover - a stub keeps the harness independent of the host
            destination.write_text("#!/bin/sh\nexit 0\n")
            destination.chmod(0o755)
    for stub in ("opt/chutes-guest/venv/bin/python", "usr/local/sbin/rtmr3-extend-runtime"):
        path = root / stub
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#!/bin/sh\nexit 0\n")
        path.chmod(0o755)
    command = [
        systemd_analyze,
        f"--root={root}",
        "verify",
        "chutes-vm-boot-gate.service",
        "chutes-vm-guest.service",
    ]
    result = subprocess.run(
        command, capture_output=True, text=True, check=False, timeout=60
    )
    assert result.returncode == 0, result.stdout + result.stderr
    # systemd's own parser loads the drop-in's Requires= edge: with the extender unit gone
    # both owner units fail to build their start job (an After= alone would still verify).
    (unit_dir / "rtmr3-extend.service").unlink()
    missing = subprocess.run(
        command, capture_output=True, text=True, check=False, timeout=60
    )
    assert missing.returncode != 0
    output = missing.stdout + missing.stderr
    for unit in OWNER_UNITS:
        assert f"{unit}.service" in output
    assert "rtmr3-extend.service" in output
    # The verified tree carries the edge in the drop-ins, never in the unit files.
    for unit in OWNER_UNITS:
        dropin = unit_dir / f"{unit}.service.d/30-require-rtmr3.conf"
        assert "Requires=rtmr3-extend.service" in dropin.read_text()
        assert "Requires=rtmr3-extend" not in (unit_dir / f"{unit}.service").read_text()
