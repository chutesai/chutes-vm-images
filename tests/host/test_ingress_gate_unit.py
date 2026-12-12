"""The measured ingress gate's unit and slice, their installation and measurement.

``systemd-analyze`` is a mandatory prerequisite: without it the unit verification fails.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
ROLE = REPO / "ansible/guest/roles/chutes-agent"
UNIT = ROLE / "files/chutes-ingress-gate@.service"
SLICE = ROLE / "files/chutes-ingress.slice"
MANIFESTS = REPO / "ansible/guest/roles/rtmr3-measure/files"
INSTANCE = "chutes-ingress-gate@0123abcd5.service"

EXPECTED_UNIT = [
    ("Unit", "Description=Chutes measured ingress gate for placement %i"),
    ("Service", "Type=notify"),
    ("Service", "NotifyAccess=main"),
    ("Service", "DynamicUser=yes"),
    ("Service", "LoadCredential=gate.key:/run/chutes-ingress-gate/%i/gate.key"),
    ("Service", "LoadCredential=gate.crt:/run/chutes-ingress-gate/%i/gate.crt"),
    ("Service", "LoadCredential=gate.json:/run/chutes-ingress-gate/%i/gate.json"),
    (
        "Service",
        'Environment="PATH=/opt/chutes-guest/venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"',
    ),
    ("Service", 'Environment="VIRTUAL_ENV=/opt/chutes-guest/venv"'),
    ("Service", 'Environment="PYTHONPATH=/opt/chutes-agent"'),
    ("Service", 'Environment="PYTHONDONTWRITEBYTECODE=1"'),
    ("Service", "ExecStart=/opt/chutes-guest/venv/bin/python -m chutes_agent.ingress_gate"),
    ("Service", "NoNewPrivileges=yes"),
    ("Service", "CapabilityBoundingSet="),
    ("Service", "AmbientCapabilities="),
    ("Service", "PrivateTmp=yes"),
    ("Service", "PrivateDevices=yes"),
    ("Service", "ProtectSystem=strict"),
    ("Service", "ProtectHome=yes"),
    ("Service", "ProtectKernelTunables=yes"),
    ("Service", "ProtectKernelModules=yes"),
    ("Service", "ProtectKernelLogs=yes"),
    ("Service", "ProtectControlGroups=yes"),
    ("Service", "ProtectClock=yes"),
    ("Service", "RestrictAddressFamilies=AF_INET AF_UNIX"),
    ("Service", "RestrictNamespaces=yes"),
    ("Service", "LockPersonality=yes"),
    ("Service", "RestrictRealtime=yes"),
    ("Service", "RestrictSUIDSGID=yes"),
    ("Service", "SystemCallArchitectures=native"),
    ("Service", "SystemCallFilter=@system-service"),
    ("Service", "UMask=0077"),
    ("Service", "Slice=chutes-ingress.slice"),
    ("Service", "Restart=no"),
    ("Service", "TimeoutStartSec=15"),
    ("Service", "LimitNOFILE=16384"),
    ("Service", "StandardOutput=journal"),
    ("Service", "StandardError=journal"),
    ("Service", "SyslogIdentifier=chutes-ingress-gate"),
]
EXPECTED_SLICE = [
    ("Unit", "Description=Measured Chutes ingress gates (one per placement)"),
    ("Slice", "MemoryMax=1G"),
]


def _directives(path: Path) -> list[tuple[str, str]]:
    section, out = None, []
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1]
            continue
        out.append((section, line))
    return out


def _verify(tmp_path: Path, unit_text: str) -> subprocess.CompletedProcess:
    systemd_analyze = shutil.which("systemd-analyze")
    assert (
        systemd_analyze is not None
    ), "systemd-analyze is mandatory for unit verification"
    root = tmp_path / "root"
    unit_dir = root / "etc/systemd/system"
    unit_dir.mkdir(parents=True)
    (unit_dir / "chutes-ingress-gate@.service").write_text(unit_text)
    shutil.copyfile(SLICE, unit_dir / "chutes-ingress.slice")
    for target in (
        "sysinit.target",
        "basic.target",
        "shutdown.target",
        "network.target",
        "multi-user.target",
    ):
        (unit_dir / target).write_text(f"[Unit]\nDescription=Harness {target}\n")
    python = root / "opt/chutes-guest/venv/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text("#!/bin/sh\nexit 0\n")
    python.chmod(0o755)
    return subprocess.run(
        [systemd_analyze, f"--root={root}", "verify", INSTANCE],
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


def test_gate_unit_directives_and_verify(tmp_path):
    assert _directives(UNIT) == EXPECTED_UNIT
    assert _directives(SLICE) == EXPECTED_SLICE
    assert not any(
        line.startswith("AllowedCPUs") for _section, line in _directives(SLICE)
    )
    _assert_clean(_verify(tmp_path, UNIT.read_text()))
    tasks = yaml.safe_load((ROLE / "tasks/main.yml").read_text())
    installs = [
        task
        for task in tasks
        if isinstance(task.get("ansible.builtin.copy"), dict)
        and task.get("loop") == ["chutes-ingress-gate@.service", "chutes-ingress.slice"]
    ]
    assert len(installs) == 1
    copy = installs[0]["ansible.builtin.copy"]
    assert copy["dest"] == "/etc/systemd/system/{{ item }}" and copy["mode"] == "0644"
    for task in tasks:
        text = json.dumps(task)
        if "chutes-ingress-gate" in text or "chutes-ingress.slice" in text:
            for module in (
                "ansible.builtin.systemd",
                "ansible.builtin.service",
                "systemd",
            ):
                assert module not in task, task  # never enabled or started by the role
    checks = [
        task["ansible.builtin.command"]["cmd"]
        for task in tasks
        if task.get("name") == "Validate chutes-agent imports against the guest venv"
    ]
    assert len(checks) == 1
    for module in ("chutes_agent.ingress_gate", "bittensor_wallet"):
        assert module in checks[0], module
    platform = json.loads((MANIFESTS / "tdx-measure-gpu-platform.json").read_text())["platform"]
    assert "/etc/systemd/system/chutes-ingress-gate@.service" in platform
    assert "/etc/systemd/system/chutes-ingress.slice" in platform


def test_systemd_rejects_a_misspelled_gate_directive(tmp_path):
    """The harness is sensitive: a typo in the unit is reported, never silently accepted."""

    result = _verify(
        tmp_path,
        UNIT.read_text().replace("ProtectKernelLogs=yes", "ProtectKernelLog=yes"),
    )
    assert "Unknown key" in result.stdout + result.stderr or result.returncode != 0
