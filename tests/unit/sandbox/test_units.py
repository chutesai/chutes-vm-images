"""The sandbox units and sockets, their properties, and the import checks run with exactly each
unit's environment."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[3]
ROLE = REPO / "ansible" / "guest" / "roles" / "sandbox-node"
FILES = ROLE / "files"
DEFAULTS = yaml.safe_load((ROLE / "defaults" / "main.yml").read_text("utf-8"))


def parse_unit(path: Path) -> dict[str, list[tuple[str, str]]]:
    sections: dict[str, list[tuple[str, str]]] = {}
    current = None
    for raw in path.read_text("utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            current = line[1:-1]
            sections.setdefault(current, [])
            continue
        key, _, value = line.partition("=")
        sections[current].append((key.strip(), value.strip()))
    return sections


def values(unit, section, key) -> list[str]:
    return [value for name, value in unit[section] if name == key]


def one(unit, section, key) -> str:
    (value,) = values(unit, section, key)
    return value


def environment(unit) -> dict[str, str]:
    env = {}
    for value in values(unit, "Service", "Environment"):
        value = value.strip('"')
        name, _, setting = value.partition("=")
        env[name] = setting.strip('"')
    return env


SANDBOXD = parse_unit(FILES / "chutes-sandboxd@.service")
EGRESS = parse_unit(FILES / "chutes-sandbox-egress@.service")
SOCKET = parse_unit(FILES / "chutes-sandbox-egress@.socket")
SLICE = parse_unit(FILES / "chutes-sandbox-egress.slice")
RELAY = parse_unit(FILES / "chutes-sandbox-relay@.socket")
MEMBER = parse_unit(FILES / "chutes-sandbox-member.service")


def test_sandboxd_unit_properties():
    service = "Service"
    assert one(SANDBOXD, service, "User") == "root"
    assert one(SANDBOXD, service, "Type") == "notify"
    assert one(SANDBOXD, service, "Slice") == "chutes-control.slice"
    assert one(SANDBOXD, service, "ExecStart") == (
        "/opt/chutes-guest/venv/bin/python -m chutes_sandboxd %i"
    )
    # the whole of configfs (so configfs-tsm): a tsm-only mask breaks podman start; the TEE guest
    # devices and the TDX RTMR directory, "-" for the TEE that lacks them; the SEV-SNP guest
    # device's sysfs directory, as TDX's; each TPM's sysfs device directory, through its
    # class symlink
    assert one(SANDBOXD, service, "InaccessiblePaths").split() == [
        "/run/chutes-agent",
        "/etc/attestation-service/certs",
        "/sys/kernel/config",
        "-/dev/sev-guest",
        "-/dev/tdx_guest",
        "-/dev/tpm0",
        "-/dev/tpmrm0",
        "-/sys/class/misc/tdx_guest",
        "-/sys/class/misc/sev-guest",
        "-/sys/class/tpm/tpm0",
        "-/sys/class/tpmrm/tpmrm0",
    ]
    # podman and crun run in sandboxd's mount namespace: no minimal /dev (spec section 4.2)
    assert values(SANDBOXD, service, "PrivateDevices") == []
    for key, value in (
        ("ProtectHome", "yes"),
        ("PrivateTmp", "yes"),
        ("LimitCORE", "0"),
        ("Restart", "no"),
        ("TimeoutStopSec", "10s"),
        ("RuntimeDirectory", "chutes-sandboxd/%i"),
        ("RuntimeDirectoryMode", "0700"),
    ):
        assert one(SANDBOXD, service, key) == value, key
    credentials = {
        value.split(":", 1)[0]: value.split(":", 1)[1]
        for value in values(SANDBOXD, service, "LoadCredential")
    }
    from chutes_sandbox.launch import CREDENTIALS

    assert tuple(credentials) == CREDENTIALS
    assert "issuer.crt" in credentials  # the public boot certificate
    for name, source in credentials.items():
        assert source == f"/run/chutes-sandbox/%i/creds/{name}"
    assert environment(SANDBOXD) == {
        "PYTHONPATH": "/opt/chutes-sandbox",
        "PYTHONDONTWRITEBYTECODE": "1",
    }


def test_egress_unit_properties():
    service = "Service"
    assert one(EGRESS, service, "ExecStart") == (
        "/opt/chutes-guest/venv/bin/python -m chutes_sandbox_egress %i"
    )
    assert one(EGRESS, service, "DynamicUser") == "yes"
    assert one(EGRESS, service, "SupplementaryGroups") == "chutes-sbx-egress"
    assert one(EGRESS, service, "CapabilityBoundingSet") == ""
    assert one(EGRESS, service, "AmbientCapabilities") == ""
    assert one(EGRESS, service, "RestrictAddressFamilies") == "AF_INET AF_INET6 AF_UNIX"
    assert one(EGRESS, service, "ProtectSystem") == "strict"
    assert one(EGRESS, service, "InaccessiblePaths").split() == [
        "/etc/attestation-service/certs",
        "/sys/kernel/config",
        "-/sys/class/misc/tdx_guest",
        "-/sys/class/misc/sev-guest",
        "-/sys/class/tpm/tpm0",
        "-/sys/class/tpmrm/tpmrm0",
    ]
    assert one(EGRESS, service, "PrivateDevices") == "yes"  # no TEE device
    assert one(EGRESS, service, "LimitCORE") == "0"
    assert one(EGRESS, service, "Restart") == "on-failure"
    # readiness waits for the sandboxd link
    assert one(EGRESS, service, "Type") == "notify"
    assert one(EGRESS, service, "NotifyAccess") == "main"
    assert one(EGRESS, service, "TimeoutStartSec") == "30"
    assert one(EGRESS, service, "Slice") == "chutes-sandbox-egress.slice"
    assert "NetworkNamespacePath" not in dict(
        EGRESS[service]
    )  # the process stays in the root ns
    assert environment(EGRESS) == {
        "PYTHONPATH": "/opt/chutes-sandbox",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    assert one(SLICE, "Slice", "MemoryMax") == "384M"


def test_the_socket_unit_binds_the_reserved_endpoints_in_the_sandbox_namespace():
    assert one(SOCKET, "Socket", "NetworkNamespacePath") == "/run/netns/sbx-%i"
    assert values(SOCKET, "Socket", "ListenDatagram") == ["127.0.0.53:53"]
    assert values(SOCKET, "Socket", "ListenStream") == [
        "127.0.0.53:53",
        "127.0.0.1:15001",
    ]


def test_never_the_tdx_attest_group_an_sshd_unit_a_generator_or_a_run_chutes_mount():
    for path in FILES.iterdir():
        text = path.read_text("utf-8") if path.is_file() else ""
        assert "tdx-attest" not in text, path.name
        assert not path.name.startswith("sshd-")
        assert "generator" not in path.name
    for unit in (SANDBOXD, EGRESS, SOCKET):
        for section in unit.values():
            for key, value in section:
                if key in ("BindPaths", "BindReadOnlyPaths", "TemporaryFileSystem"):
                    raise AssertionError(f"{key}={value}")
    assert not (FILES / "chutes-sandboxd@.service").read_text().count("[Install]")
    assert not (FILES / "chutes-sandbox-egress@.service").read_text().count("[Install]")


def test_the_boot_key_path_is_never_a_credential_and_is_hidden():
    for path in FILES.iterdir():
        if path.suffix in (".service", ".socket", ".conf"):
            text = path.read_text("utf-8")
            for line in text.splitlines():
                if line.startswith("LoadCredential") or line.startswith("Environment"):
                    assert "attestation-service/certs" not in line, (path.name, line)
    assert "/etc/attestation-service/certs" in one(
        SANDBOXD, "Service", "InaccessiblePaths"
    )


def test_the_units_hide_what_the_sandboxd_self_check_checks():
    """Every path sandboxd's self-check refuses to see is in its unit's InaccessiblePaths=, the TEE
    paths "-"-prefixed; the egress unit hides the TDX directory and, through PrivateDevices=, every
    device. Each TPM's sysfs class entry the self-check judges with its node is
    masked in both units. So is the SEV-SNP guest device's misc-class sysfs entry,
    as TDX's tdx_guest directory is."""
    from chutes_sandbox_common import sandbox_session as ss
    from chutes_sandboxd import config

    sysfs = [
        directory for directory, _entry, _what in config.DEVICE_SYSFS_PATHS.values()
    ]
    assert config.SEV_GUEST_SYSFS_PATH == "/sys/class/misc/sev-guest" in sysfs
    masked = one(SANDBOXD, "Service", "InaccessiblePaths").split()
    for path in (*ss.ISOLATION_DEVICE_PATHS, config.TDX_MEASUREMENTS_PATH, *sysfs):
        assert f"-{path}" in masked, path
    assert str(config.BOOT_KEY_PATH.parent) in masked
    assert str(config.TSM_PATH.parent) in masked
    egress = one(EGRESS, "Service", "InaccessiblePaths").split()
    for path in (config.TDX_MEASUREMENTS_PATH, *sysfs):
        assert f"-{path}" in egress, path
    assert str(config.TSM_PATH.parent) in egress
    assert one(EGRESS, "Service", "PrivateDevices") == "yes"
    # Every TPM node the record names has its sysfs entry, and only TPM nodes do; the SEV-SNP
    # guest node's entry covers its sysfs directory too, TDX's is the tdx_measurements key.
    assert set(config.TPM_SYSFS_PATHS) == {
        path for path in ss.ISOLATION_DEVICE_PATHS if "/tpm" in path
    }
    assert set(config.DEVICE_SYSFS_PATHS) == set(config.TPM_SYSFS_PATHS) | {
        "/dev/sev-guest"
    }
    # No class directory itself is masked: a TPM's device directory has its own paths under
    # /sys/devices and /sys/bus, so the mask is on the device directory (through the symlink).
    for unit in (masked, egress):
        assert not {"/sys/class/tpm", "-/sys/class/tpm", "-/sys/class/tpmrm"} & set(
            unit
        )


def test_rtmr3_and_boot_gate_drop_ins_come_from_those_roles_files():
    """Both units require the boot hardening gate on every build, and RTMR3 on TDX only
    (SEV-SNP has no RTMRs; tests/unit/sandbox/test_snp_image.py renders both TEEs).
    """
    tasks = {
        task["name"]: task
        for task in yaml.safe_load((ROLE / "tasks" / "main.yml").read_text("utf-8"))
    }
    # memberd too: it signs the member ledger, so it starts only on a hardened boot, as sandboxd
    # does; a prepared slot's sandboxd (chutes-sandboxd-warm@) takes the same gates.
    units = [
        "chutes-sandboxd@",
        "chutes-sandboxd-warm@",
        "chutes-sandbox-egress@",
        "chutes-sandbox-member",
    ]
    gate = tasks["Require the boot hardening gate before the sandbox units"]
    assert gate["ansible.builtin.copy"]["src"] == (
        "{{ role_path }}/../security/files/30-require-boot-hardening.conf"
    )
    assert gate["ansible.builtin.copy"]["dest"] == (
        "/etc/systemd/system/{{ item }}.service.d/30-require-boot-hardening.conf"
    )
    assert gate["loop"] == units and "when" not in gate
    rtmr3 = tasks["Require RTMR3 before the sandbox units (TDX only)"]
    assert rtmr3["ansible.builtin.copy"]["src"] == (
        "{{ role_path }}/../rtmr3-measure/files/rtmr3-require.conf"
    )
    assert rtmr3["ansible.builtin.copy"]["dest"] == (
        "/etc/systemd/system/{{ item }}.service.d/30-require-rtmr3.conf"
    )
    assert rtmr3["loop"] == units and rtmr3["when"] == "tee_type == 'tdx'"


def _tree(tmp_path: Path) -> Path:
    """The role's source-to-destination table laid out under a temporary ``/opt``."""
    opt = tmp_path / "opt"
    install = opt / "chutes-sandbox"
    install.mkdir(parents=True)
    for item in DEFAULTS["sandbox_node_packages"]:
        (install / item["dest"]).symlink_to(REPO / "src" / item["src"])
    (opt / "chutes-agent").mkdir()
    (opt / "chutes-agent" / "chutes_agent").symlink_to(
        REPO / "src/chutes-agent/chutes_agent"
    )
    return opt


def _check(opt: Path, env: dict[str, str], code: str, extra_path: list[str] = ()):
    mapped = {
        key: value.replace("/opt/", f"{opt}/") if key == "PYTHONPATH" else value
        for key, value in env.items()
    }
    if extra_path:
        mapped["PYTHONPATH"] = os.pathsep.join(
            [p for p in [mapped.get("PYTHONPATH", "")] if p] + list(extra_path)
        )
    return subprocess.run(
        [sys.executable, "-B", "-c", code],
        env=mapped,
        cwd="/",
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize(
    ("unit", "code"),
    [
        (SANDBOXD, DEFAULTS["sandbox_import_check_sandboxd"]),
        (EGRESS, DEFAULTS["sandbox_import_check_egress"]),
        (MEMBER, DEFAULTS["sandbox_import_check_member"]),
    ],
    ids=["sandboxd", "egress", "memberd"],
)
def test_each_unit_imports_with_exactly_its_environment(tmp_path, unit, code):
    opt = _tree(tmp_path)
    result = _check(opt, environment(unit), code)
    assert result.returncode == 0, result.stderr[-2000:]
    without = {k: v for k, v in environment(unit).items() if k != "PYTHONPATH"}
    negative = _check(opt, without, code)
    assert negative.returncode != 0 and "ModuleNotFoundError" in negative.stderr


UPLOAD_HELPER_CHECK = """
import io, json, os, subprocess, tarfile
from chutes_sandboxd import operations, upload
buffer = io.BytesIO()
with tarfile.open(fileobj=buffer, mode="w") as tar:
    info = tarfile.TarInfo("a.txt")
    info.size = 1
    tar.addfile(info, io.BytesIO(b"a"))
fd = operations.memfd_create("chutes-sandbox-upload")
roots = operations._module_roots()
argv = upload.helper_command(roots, fd, 1 << 20, 16)
done = subprocess.run(argv, input=buffer.getvalue(), pass_fds=(fd,), capture_output=True,
                      env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"}, cwd="/")
print(json.dumps({"roots": roots, "rc": done.returncode, "out": done.stdout.decode(),
                  "plain": os.pread(fd, 1 << 20, 0) == buffer.getvalue()}))
"""


def test_the_upload_helper_starts_from_the_installed_tree(tmp_path):
    """sandboxd, in its unit's environment, starts the upload helper as an isolated interpreter (-I:
    no PYTHONPATH) whose path is the install root it derives itself."""
    import json

    opt = _tree(tmp_path)
    result = _check(opt, environment(SANDBOXD), UPLOAD_HELPER_CHECK)
    assert result.returncode == 0, result.stderr[-2000:]
    seen = json.loads(result.stdout.strip().splitlines()[-1])
    assert seen["roots"] == [str(opt / "chutes-sandbox")]
    assert seen["rc"] == 0 and json.loads(seen["out"])["result"] == "ok", seen
    assert seen["plain"] is True


def test_systemd_analyze_verify(tmp_path):
    analyze = shutil.which("systemd-analyze")
    if analyze is None:
        pytest.skip("not run: systemd-analyze is absent")
    version = subprocess.run(
        [analyze, "--version"], capture_output=True, text=True
    ).stdout
    match = re.search(r"systemd (\d+)", version)
    if not match or int(match.group(1)) < 253:
        pytest.skip(f"not run: systemd {match.group(1) if match else '?'} < 253")
    root = tmp_path / "root"
    units = root / "etc/systemd/system"
    units.mkdir(parents=True)
    host_units = Path("/usr/lib/systemd/system")
    if not (host_units / "sysinit.target").exists():
        pytest.skip("not run: the host has no systemd unit tree to verify against")
    shutil.copytree(host_units, root / "usr/lib/systemd/system", symlinks=True)
    for name in (
        "chutes-sandboxd@.service",
        "chutes-sandboxd-warm@.service",
        "chutes-sandbox-egress@.service",
        "chutes-sandbox-egress@.socket",
        "chutes-sandbox-relay@.socket",
        "chutes-sandbox-egress.slice",
        "chutes-sandbox-member.service",
    ):
        shutil.copy(FILES / name, units / name)
    (units / "chutes-control.slice").write_text("[Slice]\n")
    # role runner's runtime drop-in, as launch writes it
    from chutes_sandbox import launch
    from chutes_sandbox.host import Host

    dropin = root / "run/systemd/system" / "chutes-sandboxd@x.service.d"
    dropin.mkdir(parents=True)
    (dropin / launch.RUNNER_DROPIN).write_text(launch.runner_dropin_text(Host(), "x"))
    python = root / "opt/chutes-guest/venv/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text("#!/bin/sh\n")
    python.chmod(0o755)
    result = subprocess.run(
        [
            analyze,
            "verify",
            f"--root={root}",
            "chutes-sandboxd@x.service",
            "chutes-sandboxd-warm@slot-3-0.service",
            "chutes-sandbox-egress@x.service",
            "chutes-sandbox-egress@slot-3-0.service",
            "chutes-sandbox-egress@x.socket",
            "chutes-sandbox-relay@x.socket",
            "chutes-sandbox-egress.slice",
            "chutes-sandbox-member.service",
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0 and not result.stderr.strip(), result.stderr


def test_the_podman_override_drops_the_default_sysctls():
    """Containers-common's default ping_group_range sysctl makes podman start fail in the sandbox
    netns; the wrapper's override file removes it."""
    from chutes_sandboxd.podman import CONTAINERS_CONF, PODMAN_ENV

    text = (FILES / "containers.conf").read_text("utf-8")
    body = [
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.startswith("#")
    ]
    # And the gVisor runtime's entry (the exec-identity wrapper, under the name runsc); and
    # runc's exec-identity wrapper, under the name runc.
    assert body == [
        "[containers]",
        "default_sysctls = []",
        "[engine.runtimes]",
        'runsc = ["/usr/local/libexec/chutes-sandbox/runsc-exec"]',
        'runc = ["/usr/local/libexec/chutes-sandbox/runc-exec"]',
    ]
    assert PODMAN_ENV["CONTAINERS_CONF_OVERRIDE"] == CONTAINERS_CONF
    assert CONTAINERS_CONF == "/etc/chutes-sandbox/containers.conf"
    tasks = (FILES.parent / "tasks" / "main.yml").read_text("utf-8")
    assert "- {src: containers.conf, dest: containers.conf}" in tasks


KEPT_PROTOCOL_MODULES = (
    "inet_diag",
    "netlink_diag",
    "nfnetlink",
    "raw_diag",
    "tcp_diag",
    "udp_diag",
    "unix_diag",
)


def _refused_modules():
    text = (FILES / "chutes-sandbox-protocols.conf").read_text("utf-8")
    lines = [line for line in text.splitlines() if line and not line.startswith("#")]
    modules = [line.split()[1] for line in lines[::2]]
    assert lines == [
        line
        for module in modules
        for line in (f"install {module} /bin/false", f"blacklist {module}")
    ]
    return modules


def _protocol_tasks():
    tasks = yaml.safe_load((ROLE / "tasks" / "main.yml").read_text("utf-8"))
    names = [task["name"] for task in tasks]
    index = names.index("Refuse the protocol modules a sandbox does not offer")
    return tasks[index], tasks[index + 1]


def test_the_sandbox_class_refuses_the_protocol_modules_it_does_not_offer():
    """A sandbox-only modprobe drop-in refuses each module in the form the vsock drop-in of the security
    role has (``install`` for a load by name, ``blacklist`` for a load by alias)."""
    refused = _refused_modules()
    assert refused == sorted(set(refused))
    assert {"8021q", "garp", "mrp", "l2tp_ip", "l2tp_ip6", "sctp", "smc", "vsock_diag"} <= set(refused)
    assert not set(refused) & set(KEPT_PROTOCOL_MODULES)
    vsock = (ROLE.parent / "security/files/chutes-no-vsock.conf").read_text("utf-8")
    assert "install vsock /bin/false\nblacklist vsock\n" in vsock
    install, check = _protocol_tasks()
    assert install["ansible.builtin.copy"] == {
        "src": "chutes-sandbox-protocols.conf",
        "dest": "/etc/modprobe.d/chutes-sandbox-protocols.conf",
        "owner": "root",
        "group": "root",
        "mode": "0644",
    }
    assert check["name"] == "Check that a socket call loads only the kept protocol modules"
    assert "when" not in install and "when" not in check
    assert f'kept=" {" ".join(KEPT_PROTOCOL_MODULES)} "' in check["ansible.builtin.shell"]["cmd"]


ALIASES = {
    "net-pf-2-proto-132": "sctp",
    "net-pf-10-proto-115-type-2": "l2tp_ip6",
    "net-pf-16-proto-16-family-batadv": "batman_adv",
    "net-pf-16-proto-4-type-1": "unix_diag",
}


@pytest.mark.parametrize(
    "aliases,unrefused,by_alias,message",
    [
        (ALIASES, (), (), None),
        (ALIASES, ("sctp",), (), "sctp is not refused"),
        (ALIASES, (), ("batman_adv",), "net-pf-16-proto-16-family-batadv loads batman_adv"),
        ({**ALIASES, "net-pf-2-proto-99": "newproto"}, ("newproto",), (), "newproto is not refused"),
        (ALIASES, ("8021q",), (), "8021q is not refused"),
        ({"net-pf-40": "vsock"}, (), (), "no protocol alias"),
    ],
)
def test_the_protocol_check_follows_modules_alias(tmp_path, aliases, unrefused, by_alias, message):
    """The role's check over a made-up modules.alias, with a stand-in modprobe that answers --show-depends
    as kmod does: ``install /bin/false`` for a refused name, nothing for a blacklisted alias."""
    _, check = _protocol_tasks()
    release = tmp_path / os.uname().release
    release.mkdir()
    (release / "modules.alias").write_text(
        "# Aliases\n" + "".join(f"alias {name} {module}\n" for name, module in aliases.items())
    )
    cases = [f'{module}) echo "insmod /m/{module}.ko.zst" ;;' for module in unrefused]
    cases += [
        f'{name}) echo "insmod /m/{module.replace("_", "-")}.ko.zst" ;;'
        for name, module in aliases.items()
        if module in by_alias
    ]
    modprobe = tmp_path / "modprobe"
    modprobe.write_text(
        '#!/bin/sh\ncase "$3" in\n' + "\n".join(cases) + '\nnet-pf-*) ;;\n*) echo "install /bin/false" ;;\nesac\n'
    )
    modprobe.chmod(0o755)
    command = check["ansible.builtin.shell"]["cmd"]
    assert command.count("/usr/lib/modules/") == 1
    result = subprocess.run(
        ["/bin/bash", "-c", command.replace("/usr/lib/modules/", f"{tmp_path}/")],
        env={"PATH": f"{tmp_path}:/usr/bin:/bin"},
        capture_output=True,
        text=True,
    )
    assert (result.returncode == 0) is (message is None), result.stderr
    assert message is None or message in result.stderr


def test_the_sandbox_class_disables_unprivileged_user_namespaces():
    """A sandbox-only sysctl drop-in sets kernel.unprivileged_userns_clone=0; no other role sets the
    key (the module-attestation collector only reads /proc/sys/kernel/unprivileged_userns_clone)."""
    text = (FILES / "60-chutes-sandbox-userns.conf").read_text("utf-8")
    body = [
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    assert body == ["kernel.unprivileged_userns_clone = 0"]
    tasks = yaml.safe_load((ROLE / "tasks" / "main.yml").read_text("utf-8"))
    installs = [
        task["ansible.builtin.copy"]
        for task in tasks
        if (task.get("ansible.builtin.copy") or {}).get("src")
        == "60-chutes-sandbox-userns.conf"
    ]
    assert installs == [
        {
            "src": "60-chutes-sandbox-userns.conf",
            "dest": "/etc/sysctl.d/60-chutes-sandbox-userns.conf",
            "owner": "root",
            "group": "root",
            "mode": "0644",
        }
    ]
    # Every install is unconditional except the two TEE-specific ones, which depend on the TEE
    # alone, and the relay ingress's unit, on the image that sets its member network.
    assert {
        task["name"]: task["when"]
        for task in tasks
        if "ansible.builtin.copy" in task and "when" in task
    } == {
        "Require RTMR3 before the sandbox units (TDX only)": "tee_type == 'tdx'",
        "Load sev-guest at boot (SEV-SNP only)": "tee_type == 'sev-snp'",
        "Install the relay ingress unit and the agent's requirement on it": (
            "sandbox_relay_ingress_from != ''"
        ),
    }
    others = [
        path
        for path in (REPO / "ansible").rglob("*")
        if path.is_file()
        and ROLE not in path.parents
        and "kernel.unprivileged_userns_clone" in path.read_text("utf-8", "replace")
    ]
    assert others == []


def test_the_sandbox_class_sets_its_ptrace_scope():
    """The sandbox class's own drop-in sets the scope a named security profile's session signs."""
    from chutes_sandbox_common import sandbox_session as ss

    name = "61-chutes-sandbox-ptrace.conf"
    body = [
        line.strip()
        for line in (FILES / name).read_text("utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    assert body == [f"kernel.yama.ptrace_scope = {ss.POSTURE_PTRACE_SCOPE}"]
    tasks = yaml.safe_load((ROLE / "tasks" / "main.yml").read_text("utf-8"))
    installs = [
        task
        for task in tasks
        if (task.get("ansible.builtin.copy") or {}).get("src") == name
    ]
    assert len(installs) == 1 and "when" not in installs[0]
    assert installs[0]["ansible.builtin.copy"] == {
        "src": name,
        "dest": f"/etc/sysctl.d/{name}",
        "owner": "root",
        "group": "root",
        "mode": "0644",
    }
    # Ubuntu's own drop-in sorts before it, so this one's value is the one in force.
    assert name > "10-ptrace.conf"


def test_the_build_checks_each_security_profiles_seccomp_file(tmp_path):
    """The recipe's files, derived from the pinned runtime profile, are the ones the runtime names,
    and the role's check fails when one is not."""
    from chutes_sandbox.container import profile_file_problems
    from chutes_sandbox.host import PROFILE_SECCOMP_FILES, HostPaths

    recipe = REPO / "ansible/guest/roles/chutes-agent/files/prepare-workload-seccomp.py"
    source = REPO / "tests/fixtures/containers_common_seccomp/seccomp.json"
    for name, options in {
        "workload-seccomp.json": [],
        "workload-seccomp-root.json": ["--root"],
        "workload-seccomp-traceme.json": ["--traceme"],
    }.items():
        subprocess.run(
            [sys.executable, "-B", recipe, *options, source, tmp_path / name],
            check=True,
        )
    assert {"workload-seccomp.json", *PROFILE_SECCOMP_FILES.values()} == {
        path.name for path in tmp_path.iterdir()
    }
    paths = HostPaths(
        seccomp=tmp_path / "workload-seccomp.json", seccomp_profiles=tmp_path
    )
    assert profile_file_problems(paths) == []
    with (tmp_path / "workload-seccomp-root.json").open("a") as file:
        file.write("\n")
    assert [p.split(":")[0] for p in profile_file_problems(paths)] == ["chroot-v1"]
    # The role builds the third file itself, from the same pinned source, before the check runs over
    # the image's own files; both unconditionally.
    tasks = yaml.safe_load((ROLE / "tasks" / "main.yml").read_text("utf-8"))
    (build,) = [
        task
        for task in tasks
        if "--traceme" in (task.get("ansible.builtin.command") or {}).get("argv", [])
    ]
    assert build["ansible.builtin.command"]["argv"] == [
        "/usr/bin/python3",
        "/etc/chutes-agent/prepare-workload-seccomp.py",
        "--traceme",
        "--source-sha256",
        hashlib.sha256(source.read_bytes()).hexdigest(),
        "/usr/share/containers/seccomp.json",
        "/etc/chutes-agent/workload-seccomp-traceme.json",
    ]
    assert "when" not in build
    (task,) = [
        task
        for task in tasks
        if "{{ sandbox_profile_check }}"
        in (task.get("ansible.builtin.command") or {}).get("argv", [])
    ]
    assert "when" not in task and "failed_when" not in task
    assert tasks.index(build) < tasks.index(task)
    code = DEFAULTS["sandbox_profile_check"]
    assert (
        "profile_file_problems(HostPaths())" in code and "assert not problems" in code
    )


# The relay socket unit and the runner's release-key drop-in --------------------------------------


def test_the_relay_socket_listens_on_the_relay_port_in_the_sandbox_namespace():
    assert set(RELAY) == {"Unit", "Socket"}
    assert one(RELAY, "Socket", "NetworkNamespacePath") == "/run/netns/sbx-%i"
    assert values(RELAY, "Socket", "ListenStream") == ["127.0.0.1:15002"]
    assert values(RELAY, "Socket", "ListenDatagram") == []
    assert one(RELAY, "Socket", "Service") == "chutes-sandbox-egress@%i.service"
    assert values(RELAY, "Socket", "Accept") == []
    assert "[Install]" not in (FILES / "chutes-sandbox-relay@.socket").read_text()


def test_no_shared_unit_names_the_relay_or_the_release_key():
    """Every role's units are the same files; only the agent's runner path adds the relay
    socket and R, so no shared unit may require either (a missing source is fatal)."""
    for path in (
        FILES / "chutes-sandboxd@.service",
        FILES / "chutes-sandbox-egress@.service",
        FILES / "chutes-sandbox-egress@.socket",
    ):
        text = path.read_text("utf-8")
        assert "relay" not in text, path.name
        assert "release" not in text, path.name
        assert "15002" not in text, path.name


def test_the_role_installs_the_relay_socket_unit():
    from chutes_sandbox import network

    tasks = yaml.safe_load((ROLE / "tasks" / "main.yml").read_text("utf-8"))
    install = next(
        t for t in tasks if t["name"].startswith("Install the sandbox units")
    )
    assert {
        "src": "chutes-sandbox-relay@.socket",
        "dest": "/etc/systemd/system/chutes-sandbox-relay@.socket",
    } in install["loop"]
    tables = next(
        t for t in tasks if t["name"].startswith("Install the sandbox namespace table")
    )
    assert tables["loop"] == [
        network.TABLE_FILE,
        network.RUNNER_TABLE_FILE,
        network.UNANSWERED_TABLE_FILE,
    ]


def test_the_runner_dropin_loads_r_from_the_staging_directory():
    from chutes_sandbox import launch
    from chutes_sandbox.host import Host

    host = Host()
    sandbox_id = "6a1b2c3d-4e5f-4a6b-8c7d-8e9f0a1b2c3d"
    assert launch.runner_dropin_dir(host, sandbox_id) == Path(
        f"/run/systemd/system/chutes-sandboxd@{sandbox_id}.service.d"
    )
    assert launch.runner_dropin_text(host, sandbox_id) == (
        "[Service]\n"
        f"LoadCredential=release.key:/run/chutes-sandbox/{sandbox_id}/creds/release.key\n"
    )
    assert launch.egress_units(sandbox_id, "runner") == (
        f"chutes-sandbox-egress@{sandbox_id}.socket",
        f"chutes-sandbox-relay@{sandbox_id}.socket",
        f"chutes-sandbox-egress@{sandbox_id}.service",
    )
    for role in ("console", "agent", "grader"):
        assert launch.egress_units(sandbox_id, role) == (
            f"chutes-sandbox-egress@{sandbox_id}.socket",
            f"chutes-sandbox-egress@{sandbox_id}.service",
        )


# memberd's unit and KSM off ------------------------------------------------------------------------


def test_the_memberd_unit_is_sandboxds_with_its_own_credentials():
    """Python, as sandboxd, under chutes-control.slice, with sandboxd's InaccessiblePaths= line
    and LoadCredential= for L, its serving key and leaf, the boot certificate, the member session
    and its signature; not enabled (the agent's claim starts it)."""
    from chutes_sandbox import launch
    from chutes_sandbox_member import config as member_config

    service = "Service"
    assert one(MEMBER, service, "Type") == "notify"
    assert one(MEMBER, service, "NotifyAccess") == "main"
    assert one(MEMBER, service, "User") == "root"
    assert one(MEMBER, service, "Slice") == "chutes-control.slice"
    assert one(MEMBER, service, "ExecStart") == (
        "/opt/chutes-guest/venv/bin/python -m chutes_sandbox_member"
    )
    assert one(MEMBER, service, "InaccessiblePaths") == one(
        SANDBOXD, service, "InaccessiblePaths"
    )
    assert values(MEMBER, service, "PrivateDevices") == []
    for key, value in (
        ("ProtectHome", "yes"),
        ("PrivateTmp", "yes"),
        ("LimitCORE", "0"),
        ("Restart", "no"),
        ("TimeoutStopSec", "10s"),
        ("RuntimeDirectory", "chutes-sandbox-member"),
        ("RuntimeDirectoryMode", "0700"),
    ):
        assert one(MEMBER, service, key) == value, key
    credentials = {
        value.split(":", 1)[0]: value.split(":", 1)[1]
        for value in values(MEMBER, service, "LoadCredential")
    }
    assert tuple(credentials) == launch.MEMBER_CREDENTIALS
    assert tuple(credentials) == member_config.CREDENTIAL_NAMES
    for name, source in credentials.items():
        assert source == f"/run/chutes-sandbox/member/creds/{name}"
        assert "attestation-service" not in source
    assert environment(MEMBER) == {
        "PYTHONPATH": "/opt/chutes-sandbox",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    assert "[Install]" not in (FILES / "chutes-sandbox-member.service").read_text()
    assert launch.MEMBER_UNIT == "chutes-sandbox-member.service"


def test_memberds_failure_powers_the_member_off():
    """The member ledger lives only in memberd, which never restarts: its unit failing after
    the claim (a crash, or the OOM killer in chutes-control.slice) powers the VM off, so no slot
    keeps starting or closing against a lost ledger. A clean stop is not a failure, and nothing
    powers off on success."""
    assert one(MEMBER, "Unit", "FailureAction") == "poweroff"
    assert values(MEMBER, "Unit", "SuccessAction") == []
    assert values(MEMBER, "Unit", "OnFailure") == []
    assert one(MEMBER, "Service", "Restart") == "no"


def test_the_role_installs_memberd_its_package_and_ksm_off():
    tasks = yaml.safe_load((ROLE / "tasks" / "main.yml").read_text("utf-8"))
    install = next(
        t for t in tasks if t["name"].startswith("Install the sandbox units")
    )
    assert {
        "src": "chutes-sandbox-member.service",
        "dest": "/etc/systemd/system/chutes-sandbox-member.service",
    } in install["loop"]
    assert {
        "src": "chutes-sandbox-ksm.tmpfiles.conf",
        "dest": "/etc/tmpfiles.d/chutes-sandbox-ksm.conf",
    } in install["loop"]
    body = [
        line
        for line in (FILES / "chutes-sandbox-ksm.tmpfiles.conf")
        .read_text()
        .splitlines()
        if line and not line.startswith("#")
    ]
    assert body == ["w /sys/kernel/mm/ksm/run - - - - 0"]
    assert {
        "src": "chutes-sandbox-member/chutes_sandbox_member",
        "dest": "chutes_sandbox_member",
    } in DEFAULTS["sandbox_node_packages"]
    checks = [
        t for t in tasks if t["name"] == "Import check, memberd's unit environment"
    ]
    assert len(checks) == 1
    assert (
        "{{ sandbox_import_check_member }}"
        in checks[0]["ansible.builtin.command"]["argv"]
    )
    assert "chutes_sandbox.member" in DEFAULTS["sandbox_import_check_agent"]
    # memberd's app mounts the warm start relay, from the agent package on its path
    assert "chutes_sandbox.slot_relay" in DEFAULTS["sandbox_import_check_member"]


def test_no_other_unit_than_memberd_loads_the_ledger_key():
    for path in FILES.iterdir():
        if path.is_file() and path.name != "chutes-sandbox-member.service":
            assert "ledger.key" not in path.read_text("utf-8", "replace"), path.name


# A prepared slot's sandboxd, chutes-sandboxd-warm@<slot token> ---------

WARM = parse_unit(FILES / "chutes-sandboxd-warm@.service")


def test_the_warm_unit_is_the_sandboxd_unit_without_its_credentials():
    """Identical to chutes-sandboxd@.service except that the seven credentials arrive over the
    slot's handoff socket instead of LoadCredential=, and sandboxd runs with --warm."""
    assert values(WARM, "Service", "LoadCredential") == []
    assert one(WARM, "Service", "ExecStart") == (
        "/opt/chutes-guest/venv/bin/python -m chutes_sandboxd --warm %i"
    )

    def without(unit, keys):
        return {
            section: [(key, value) for key, value in items if key not in keys]
            for section, items in unit.items()
        }

    differing = {"LoadCredential", "ExecStart", "Description"}
    assert without(WARM, differing) == without(SANDBOXD, differing)
    assert one(WARM, "Service", "InaccessiblePaths") == one(
        SANDBOXD, "Service", "InaccessiblePaths"
    )
    assert "[Install]" not in (FILES / "chutes-sandboxd-warm@.service").read_text()


def test_the_egress_service_orders_after_either_sandboxd_of_its_key():
    after = one(EGRESS, "Unit", "After").split()
    assert after == [
        "chutes-sandbox-egress@%i.socket",
        "chutes-sandboxd@%i.service",
        "chutes-sandboxd-warm@%i.service",
    ]


def test_the_role_installs_the_warm_unit_and_its_drop_in_directory():
    tasks = yaml.safe_load((ROLE / "tasks" / "main.yml").read_text("utf-8"))
    install = next(
        t for t in tasks if t["name"].startswith("Install the sandbox units")
    )
    assert {
        "src": "chutes-sandboxd-warm@.service",
        "dest": "/etc/systemd/system/chutes-sandboxd-warm@.service",
    } in install["loop"]
    directories = next(
        t
        for t in tasks
        if t["name"] == "Create the sandbox install and configuration directories"
    )
    assert "/etc/systemd/system/chutes-sandboxd-warm@.service.d" in directories["loop"]
    for module in ("handoff", "objects", "peers"):
        assert f"chutes_sandboxd.{module}" in DEFAULTS["sandbox_import_check_sandboxd"]
    for module in ("warm", "slot_relay"):
        assert f"chutes_sandbox.{module}" in DEFAULTS["sandbox_import_check_agent"]
