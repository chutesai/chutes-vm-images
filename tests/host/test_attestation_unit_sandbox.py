"""The root attestation service keeps only the sandbox relaxations it needs: ``20-user-facing.conf``
relaxes ``10-security.conf`` only for root, quote generation and the GPU collector, and managed CPU
images add ``21-cpu-front.conf``. ``systemd-analyze verify`` of each set is mandatory, never skipped.
"""

import shutil
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
ROLE = ROOT / "ansible/guest/roles/attestation-service"
USER_FACING = ROLE / "files/attestation-service-user-facing.conf"
CPU_FRONT = ROLE / "files/attestation-service-cpu-front.conf"
FRONT_TASK = ROLE / "tasks/deploy-cpu-attestation-front.yml"
INSTALL_TASK = ROLE / "tasks/install-attestation-service.yml"
MANAGED_CPU_WHEN = "(attestation_user_facing | default(false)) and not (chutes_byovm | default(false) | bool)"

USER_FACING_DIRECTIVES = [
    ("User", "root"),
    ("Group", "root"),
    ("PrivateUsers", "false"),
    ("ProtectKernelTunables", "false"),
    ("ProtectKernelModules", "false"),
    ("ProtectClock", "false"),
    ("MemoryDenyWriteExecute", "false"),
    ("ProtectHome", "false"),
    ("ProtectSystem", "full"),
    ("ProtectKernelLogs", "true"),
    ("ProtectControlGroups", "true"),
    ("RestrictNamespaces", "true"),
    ("LockPersonality", "true"),
    ("RestrictRealtime", "true"),
    ("RestrictSUIDSGID", "true"),
    ("SystemCallArchitectures", "native"),
    ("SystemCallFilter", ""),
    (
        "SystemCallFilter",
        "~@raw-io @debug @reboot @swap @obsolete @cpu-emulation @mount",
    ),
    ("ReadWritePaths", ""),
]
KEPT_RELAXATIONS = (
    "PrivateUsers",
    "ProtectKernelTunables",
    "ProtectKernelModules",
    "ProtectClock",
    "MemoryDenyWriteExecute",
    "ProtectHome",
)
CPU_FRONT_DIRECTIVES = [
    ("ProtectKernelModules", "true"),
    ("SystemCallFilter", "~@module"),
    ("ProtectKernelTunables", "true"),
    ("ReadWritePaths", "/sys/kernel/config"),
    (
        "CapabilityBoundingSet",
        "~CAP_SYS_MODULE CAP_SYS_BOOT CAP_SYS_RAWIO CAP_SYS_PTRACE CAP_SYS_TIME CAP_MKNOD",
    ),
]


def _directives(path: Path) -> list[tuple[str, str]]:
    lines = [line.strip() for line in path.read_text().splitlines()]
    body = [line for line in lines if line and not line.startswith("#")]
    assert body[0] == "[Service]"
    assert sum(line.startswith("[") for line in body) == 1
    return [tuple(line.split("=", 1)) for line in body[1:]]


def test_the_shared_dropin_keeps_root_and_only_the_reasoned_relaxations():
    assert _directives(USER_FACING) == USER_FACING_DIRECTIVES
    lines = USER_FACING.read_text().splitlines()
    for key in KEPT_RELAXATIONS:
        index = lines.index(f"{key}=false")
        assert lines[index - 1].startswith("# "), f"{key} carries no reason comment"
    keys = [key for key, _value in USER_FACING_DIRECTIVES]
    # The base ReadOnlyPaths are kept; no capability line; @module not denied here
    # (GPU images keep module loading for NVML).
    assert "ReadOnlyPaths" not in keys
    assert not any(key.startswith("Capability") for key in keys)
    assert all("@module" not in value for _key, value in USER_FACING_DIRECTIVES)
    # The empty assignment resets the base allow-list exactly once, before the deny line.
    filters = [
        value for key, value in USER_FACING_DIRECTIVES if key == "SystemCallFilter"
    ]
    assert filters[0] == "" and filters[1].startswith("~")
    # The resource bounds of 10-security.conf are never reset here.
    for bound in (
        "NoNewPrivileges",
        "MemoryMax",
        "CPUQuota",
        "TasksMax",
        "RestrictAddressFamilies",
    ):
        assert bound not in keys


def test_the_managed_cpu_dropin_narrows_modules_tunables_and_capabilities():
    assert _directives(CPU_FRONT) == CPU_FRONT_DIRECTIVES


def test_only_the_managed_cpu_front_installs_21_cpu_front():
    tasks = yaml.safe_load(FRONT_TASK.read_text())
    copies = [
        task["ansible.builtin.copy"]
        for task in tasks
        if "ansible.builtin.copy" in task
        and task["ansible.builtin.copy"]["src"] == "attestation-service-cpu-front.conf"
    ]
    assert copies == [
        {
            "src": "attestation-service-cpu-front.conf",
            "dest": "/etc/systemd/system/attestation-service.service.d/21-cpu-front.conf",
            "owner": "root",
            "group": "root",
            "mode": "0644",
        }
    ]
    main = yaml.safe_load((ROLE / "tasks/main.yml").read_text())
    (include,) = [
        task
        for task in main
        if task.get("ansible.builtin.include_tasks")
        == "deploy-cpu-attestation-front.yml"
    ]
    assert include["when"] == MANAGED_CPU_WHEN
    installers = []
    for path in (ROOT / "ansible/guest").rglob("*.yml"):
        text = path.read_text(errors="replace")
        if "21-cpu-front.conf" in text or "attestation-service-cpu-front.conf" in text:
            installers.append(path.relative_to(ROOT).as_posix())
    assert installers == [
        "ansible/guest/roles/attestation-service/tasks/deploy-cpu-attestation-front.yml"
    ]
    # 20-user-facing.conf applies to every CPU and GPU image.
    install = {task["name"]: task for task in yaml.safe_load(INSTALL_TASK.read_text())}
    relax = install[
        "Relax attestation hardening for quote generation (root, configfs-tsm)"
    ]
    assert relax["when"] == (
        "(attestation_user_facing | default(false)) or (attestation_owner_access | default(false))"
    )


def _gpu_owner_dropin() -> str:
    install = {task["name"]: task for task in yaml.safe_load(INSTALL_TASK.read_text())}
    copy = install["Load the measured native GPU owner evidence collector"][
        "ansible.builtin.copy"
    ]
    assert (
        copy["dest"]
        == "/etc/systemd/system/attestation-service.service.d/25-gpu-owner.conf"
    )
    return copy["content"]


def _verify(tmp_path: Path, dropins: dict[str, str]) -> subprocess.CompletedProcess:
    systemd_analyze = shutil.which("systemd-analyze")
    assert (
        systemd_analyze is not None
    ), "systemd-analyze is mandatory for unit verification"
    root = tmp_path / "root"
    unit_dir = root / "etc/systemd/system"
    unit_dir.mkdir(parents=True)
    shutil.copyfile(
        ROLE / "files/attestation-service.service",
        unit_dir / "attestation-service.service",
    )
    dropin_dir = unit_dir / "attestation-service.service.d"
    dropin_dir.mkdir()
    for name, text in dropins.items():
        (dropin_dir / name).write_text(text)
    for target in (
        "sysinit.target",
        "basic.target",
        "shutdown.target",
        "network-online.target",
        "network.target",
        "multi-user.target",
    ):
        (unit_dir / target).write_text(f"[Unit]\nDescription=Harness {target}\n")
    (unit_dir / "attestation-service-init.service").write_text(
        "[Unit]\nDescription=Harness init\n[Service]\nType=oneshot\nExecStart=/bin/true\n"
    )
    for stub in ("opt/chutes-guest/venv/bin/python", "bin/true"):
        path = root / stub
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#!/bin/sh\nexit 0\n")
        path.chmod(0o755)
    (root / "etc/attestation-service").mkdir(parents=True)
    (root / "etc/attestation-service/attestation-service.env").write_text(
        "UDS_PATH=/run/x.sock\n"
    )
    return subprocess.run(
        [systemd_analyze, f"--root={root}", "verify", "attestation-service.service"],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )


def _assert_clean(result: subprocess.CompletedProcess) -> None:
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    for marker in (
        "Unknown key",
        "Failed to parse",
        "Unknown system call",
        "Invalid",
        "ignoring",
    ):
        assert marker not in output, output


def test_systemd_verifies_the_cpu_set(tmp_path):
    result = _verify(
        tmp_path,
        {
            "10-security.conf": (ROLE / "files/attestation-service.conf").read_text(),
            "20-user-facing.conf": USER_FACING.read_text(),
            "21-cpu-front.conf": CPU_FRONT.read_text(),
        },
    )
    _assert_clean(result)


def test_systemd_verifies_the_gpu_set(tmp_path):
    result = _verify(
        tmp_path,
        {
            "10-security.conf": (ROLE / "files/attestation-service.conf").read_text(),
            "20-user-facing.conf": USER_FACING.read_text(),
            "25-gpu-owner.conf": _gpu_owner_dropin(),
        },
    )
    _assert_clean(result)


def test_systemd_rejects_a_misspelled_directive(tmp_path):
    """The harness is sensitive: a typo in a drop-in is reported, never silently accepted."""
    result = _verify(
        tmp_path,
        {
            "10-security.conf": (ROLE / "files/attestation-service.conf").read_text(),
            "20-user-facing.conf": USER_FACING.read_text().replace(
                "ProtectKernelLogs=true", "ProtectKernelLog=true"
            ),
        },
    )
    output = result.stdout + result.stderr
    assert "ProtectKernelLog" in output and (
        "Unknown key" in output or "unknown" in output.lower()
    )
