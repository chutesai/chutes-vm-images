"""The build-time allowlist assertion: enabled units, the start set (every unit that can start
before the claim) and the listener configuration, masks, absent units, sudoers, authorized_keys,
private keys, setuid files, the Docker module set, the stage-0 files; the ``ss`` listener check."""

import importlib.util
import json
import os
from pathlib import Path

import pytest

from .conftest import REPO_ROOT

SCRIPT = (
    REPO_ROOT / "ansible/guest/roles/owner-vm-stage0/files/owner-vm-stage0-allowlist.py"
)


def load():
    spec = importlib.util.spec_from_file_location("owner_vm_stage0_allowlist", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


allowlist = load()

POLICY = {
    "enabled_allowlist": [
        "owner-vm-stage0.service",
        "owner-vm-handover-run.service",
        "chutes-boot-hardening-gate.service",
        "systemd-timesyncd.service",
        "owner-vm-boot-gate.service",
        "rtmr3-extend.service",
    ],
    "enabled_patterns": ["systemd-networkd*", "systemd-resolved*"],
    "start_patterns": [
        "*.target",
        "*.slice",
        "*.mount",
        "*.device",
        "systemd-*",
        "dbus.service",
        "dbus.socket",
        "modprobe@*.service",
    ],
    "listeners": {"tcp": [8443, 8444], "udp": [51820], "dhcp_client_udp": [68, 546]},
    "required_enabled": ["owner-vm-stage0.service", "owner-vm-handover-run.service"],
    "required_masked": [
        "ssh.service",
        "ssh.socket",
        "getty@.service",
        "apparmor.service",
    ],
    "absent_units": [
        "chutes-agent.service",
        "chutes-provision.service",
        "attestation-service.service",
    ],
    "absent_unit_patterns": [
        "blk-availability.service",
        "lvm2-*",
        "mdmonitor*",
        "multipathd*",
        "iscsid*",
    ],
    "setuid_allowlist": ["/usr/bin/su", "/usr/lib/openssh/ssh-keysign"],
    "kernel_release": "7.0.0-30-generic",
    "kernel_modules": ["br_netfilter", "dm_integrity", "wireguard"],
    "secret_scan_dirs": ["etc", "opt", "root"],
    "power_key_units": ["systemd-logind.service", "dbus.socket"],
    "required_files": [
        "/etc/chutes-owner-vm/stage0.json",
        "/usr/share/chutes-owner-vm/seed.ext4",
    ],
}
ENABLED = [
    "owner-vm-stage0.service",
    "owner-vm-handover-run.service",
    "systemd-networkd.service",
    "systemd-networkd.socket",
    "systemd-resolved.service",
    "systemd-timesyncd.service",
]


def clean_root(tmp_path):
    root = tmp_path / "root"
    for directory in (
        "etc/systemd/system",
        "usr/lib/systemd/system",
        "usr/bin",
        "usr/lib/openssh",
        "etc/chutes-owner-vm",
        "usr/share/chutes-owner-vm",
        "opt",
        "root",
        "usr/lib/modules/7.0.0-30-generic",
    ):
        (root / directory).mkdir(parents=True, exist_ok=True)
    for unit in POLICY["required_masked"]:
        os.symlink("/dev/null", root / "etc/systemd/system" / unit)
    for path in ("usr/bin/su", "usr/lib/openssh/ssh-keysign"):
        (root / path).write_text("")
        os.chmod(root / path, 0o4755)
    (root / "usr/lib/modules/7.0.0-30-generic/modules.dep").write_text(
        "kernel/net/bridge/br_netfilter.ko.zst: kernel/net/bridge/bridge.ko.zst\n"
        "kernel/drivers/md/dm-integrity.ko.zst:\n"
    )
    (root / "usr/lib/modules/7.0.0-30-generic/modules.builtin").write_text(
        "kernel/drivers/net/wireguard/wireguard.ko\n"
    )
    for unit in ("systemd-logind.service", "dbus.socket"):
        (root / "usr/lib/systemd/system" / unit).write_text("[Unit]\n")
    (root / "usr/lib/udev/rules.d").mkdir(parents=True)
    (root / "usr/lib/udev/rules.d/70-power-switch.rules").write_text(
        'TAG+="power-switch"\n'
    )
    (root / "etc/systemd/logind.conf").write_text("[Login]\n#HandlePowerKey=poweroff\n")
    (root / "etc/systemd/resolved.conf.d").mkdir(parents=True)
    (root / "etc/systemd/resolved.conf").write_text("[Resolve]\n#LLMNR=yes\n")
    (root / "etc/systemd/resolved.conf.d/50-owner-vm-stage0.conf").write_text(
        "[Resolve]\nLLMNR=no\nMulticastDNS=no\n"
    )
    (root / "etc/chutes-owner-vm/stage0.json").write_text("{}")
    (root / "usr/share/chutes-owner-vm/seed.ext4").write_bytes(b"seed")
    return root


def test_a_clean_stage0_root_passes(tmp_path):
    assert allowlist.check(clean_root(tmp_path), POLICY, ENABLED) == []


def test_an_extra_enabled_unit_fails(tmp_path):
    violations = allowlist.check(
        clean_root(tmp_path), POLICY, ENABLED + ["cron.service", "ssh.socket"]
    )
    assert "enabled unit not on the stage-0 allowlist: cron.service" in violations
    assert "enabled unit not on the stage-0 allowlist: ssh.socket" in violations


def test_a_missing_required_unit_fails(tmp_path):
    violations = allowlist.check(clean_root(tmp_path), POLICY, ENABLED[2:])
    assert "required unit is not enabled: owner-vm-stage0.service" in violations


def test_an_unmasked_console_or_sshd_fails(tmp_path):
    root = clean_root(tmp_path)
    (root / "etc/systemd/system/getty@.service").unlink()
    (root / "etc/systemd/system/ssh.socket").unlink()
    (root / "etc/systemd/system/ssh.socket").write_text("[Socket]\n")
    violations = allowlist.check(root, POLICY, ENABLED)
    assert "unit is not masked: getty@.service" in violations
    assert "unit is not masked: ssh.socket" in violations


def test_a_present_agent_unit_fails(tmp_path):
    root = clean_root(tmp_path)
    (root / "usr/lib/systemd/system/chutes-agent.service").write_text("[Unit]\n")
    assert "unit must be absent: chutes-agent.service" in allowlist.check(
        root, POLICY, ENABLED
    )


@pytest.mark.parametrize(
    "relative",
    [
        "usr/lib/systemd/system/blk-availability.service",
        "lib/systemd/system/lvm2-monitor.service",
        "usr/lib/systemd/system/lvm2-lvmpolld.socket",
        "etc/systemd/system/mdmonitor.service",
        "usr/lib/systemd/system/mdmonitor-oneshot.timer",
        "usr/local/lib/systemd/system/multipathd.service",
        "etc/systemd/system/sysinit.target.wants/iscsid.socket",
    ],
)
def test_a_block_deactivating_unit_fails(tmp_path, relative):
    """data-volumes/v1: no unit that deactivates block devices in the
    soft-reboot transaction may exist anywhere in the unit directories, as a file or a link.
    """
    root = clean_root(tmp_path)
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    if "wants" in relative:
        path.symlink_to("/usr/lib/systemd/system/iscsid.socket")
    else:
        path.write_text("[Unit]\n")
    assert allowlist.check(root, POLICY, ENABLED) == [
        f"block-deactivating unit in the image: /{relative}"
    ]


def test_a_masked_or_unrelated_block_unit_name_passes(tmp_path):
    """A /dev/null mask is no unit; a drop-in directory or a name the patterns do not match is not
    refused (the patterns are names; the behaviour is checked on the built image).
    """
    root = clean_root(tmp_path)
    os.symlink("/dev/null", root / "etc/systemd/system/blk-availability.service")
    (root / "etc/systemd/system/lvm2-monitor.service.d").mkdir()
    (root / "usr/lib/systemd/system/systemd-udevd.service").write_text("[Unit]\n")
    assert allowlist.check(root, POLICY, ENABLED) == []


@pytest.mark.parametrize(
    "relative, text",
    [
        (
            "usr/lib/systemd/system/disk-cleanup.service",
            "[Service]\nType=oneshot\nExecStop=-/usr/sbin/blkdeactivate -u -l wholevg -m disablequeueing\n",
        ),
        (
            "etc/systemd/system/systemd-udevd.service.d/50-x.conf",
            "[Service]\nExecStopPost=/sbin/blkdeactivate\n",
        ),
        ("lib/systemd/system/a.service", "[Service]\nExecStart=blkdeactivate\n"),
        (
            "etc/systemd/system/b.service",
            '[Service]\nExecStop=/bin/sh -c "sync; blkdeactivate -u"\n',
        ),
        (
            "usr/local/lib/systemd/system/c.service",
            "[Service]\nExecStop=/usr/bin/true ; \\\n    @/sbin/blkdeactivate x\n",
        ),
        (
            "etc/systemd/system/multi-user.target.wants/d.service",
            "[Service]\n  ExecStopPre = +/usr/sbin/blkdeactivate\n",
        ),
        ("etc/systemd/system/g.service", "[Service]\nExecStop=-@blkdeactivate\n"),
    ],
    ids=[
        "unit",
        "drop-in",
        "bare-name",
        "through-a-shell",
        "continued-line",
        "spaced",
        "prefixed-bare-name",
    ],
)
def test_a_unit_of_any_name_that_runs_blkdeactivate_fails(tmp_path, relative, text):
    """blkdeactivate ships with dmsetup, which stage 0 keeps; a unit or drop-in of any
    name whose Exec*= runs it fails the build, as the named units do."""
    root = clean_root(tmp_path)
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    assert allowlist.check(root, POLICY, ENABLED) == [
        f"block-deactivating unit in the image: /{relative}"
    ]


def test_blkdeactivate_outside_an_exec_setting_or_as_another_program_passes(tmp_path):
    root = clean_root(tmp_path)
    units = root / "usr/lib/systemd/system"
    (units / "e.service").write_text(
        "[Unit]\nDescription=never runs blkdeactivate\n"
        "# ExecStop=/sbin/blkdeactivate\n"
        "[Service]\nExecStart=/usr/bin/blkdeactivate-not /blkdeactivate.d\n"
        "Environment=PROGRAM=blkdeactivate\n"
    )
    (units / "f.service").symlink_to("/sbin/blkdeactivate")  # a link is no unit text
    assert allowlist.check(root, POLICY, ENABLED) == []
    assert allowlist.unit_exec_values(
        "ExecStart=-/a/b x;y\nExecStop=@/c/blkdeactivate z\nExecStopPost=+!w\n"
    ) == ["-/a/b x;y", "@/c/blkdeactivate z", "+!w"]


@pytest.mark.parametrize(
    "value",
    [
        "/bin/sh -c 'sync&&blkdeactivate'",
        "/bin/sh -c 'true|blkdeactivate'",
        "/bin/sh -c 'false||blkdeactivate -u'",
        "/bin/sh -c '(blkdeactivate)'",
        "/bin/sh -c 'x=$(blkdeactivate)'",
        "/bin/sh -c '`blkdeactivate`'",
        "/bin/sh -c 'blkdeactivate&'",
        "/bin/sh -c 'sync;blkdeactivate'",
        "/bin/bash -c '{ blkdeactivate; }'",
        '"blkdeactivate"',
        "'blkdeactivate' -u",
        '/bin/sh -c "blkdeactivate -u"',
        "-@blkdeactivate",
        "/usr/sbin/blkdeactivate",
        "env A=1 blkdeactivate",
    ],
)
def test_every_shell_form_of_blkdeactivate_is_caught(value):
    """The name is matched in the joined Exec*= value wherever no file-name character
    borders it: shell metacharacters without spaces, quotes (a bare quoted name), prefixes,
    paths."""
    assert allowlist.runs_block_deactivation(f"[Service]\nExecStop={value}\n")


@pytest.mark.parametrize(
    "value",
    [
        "/usr/bin/blkdeactivate-not",
        "/opt/blkdeactivate.d/run",
        "/usr/bin/xblkdeactivate",
        "/usr/bin/blkdeactivate2",
        "/usr/bin/my_blkdeactivate",
    ],
)
def test_a_longer_name_is_no_blkdeactivate(value):
    assert not allowlist.runs_block_deactivation(f"[Service]\nExecStart={value}\n")


@pytest.mark.parametrize(
    "text, runs",
    [
        # systemd skips a comment between continued lines and the setting continues after it
        # (systemd 259's systemd-analyze verify): the command is part of ExecStop=
        ("[Service]\nExecStop=\\\n# a comment\n/nonexistent/blkdeactivate -u\n", True),
        (
            "[Service]\nExecStop=/bin/true \\\n  ; another comment\n  blkdeactivate\n",
            True,
        ),
        ("[Service]\nExecStop=/bin/true \\\n# x \\\n  ; y\n  blkdeactivate\n", True),
        # a comment is never part of the value, continued or not
        ("[Service]\nExecStop=/bin/true \\\n# blkdeactivate\n  -u\n", False),
        # no continuation: a backslash then a space, an escaped backslash, a blank line
        ("[Service]\nExecStop=/bin/true \\ \nblkdeactivate\n", False),
        ("[Service]\nExecStop=/bin/true \\\\\nblkdeactivate\n", False),
        ("[Service]\nExecStop=/bin/true \\\n\nblkdeactivate\n", False),
        # an odd run of backslashes continues
        ("[Service]\nExecStop=/bin/echo \\\\\\\nblkdeactivate\n", True),
    ],
    ids=[
        "comment-inside",
        "semicolon-comment",
        "comment-ending-in-a-backslash",
        "commented-name",
        "backslash-space",
        "escaped-backslash",
        "blank-line",
        "three-backslashes",
    ],
)
def test_continuations_are_joined_as_systemd_joins_them(text, runs):
    assert allowlist.runs_block_deactivation(text) is runs


def test_every_exec_setting_of_a_unit_is_searched():
    text = (
        "[Service]\nExecStartPre=/bin/true\nExecStart=/usr/bin/sleep infinity\n"
        "ExecReload=/bin/kill -HUP $MAINPID\nExecStopPost=/usr/sbin/blkdeactivate -u\n"
    )
    assert allowlist.runs_block_deactivation(text)
    assert len(allowlist.unit_exec_values(text)) == 4


def test_no_unit_or_drop_in_of_the_image_roles_is_flagged():
    """The no-false-positive property on the units the guest roles install: none runs blkdeactivate,
    and the scan is not vacuous (the role's own units carry Exec*= settings)."""
    roles = REPO_ROOT / "ansible/guest/roles"
    suffixes = (".service", ".socket", ".mount", ".timer", ".swap", ".path", ".conf")
    scanned = with_exec = 0
    for path in sorted(roles.rglob("*")):
        name = path.name[: -len(".j2")] if path.name.endswith(".j2") else path.name
        if not path.is_file() or not name.endswith(suffixes):
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        scanned += 1
        with_exec += bool(allowlist.unit_exec_values(text))
        assert not allowlist.runs_block_deactivation(text), path
    stage0 = roles / "owner-vm-stage0/files"
    assert allowlist.unit_exec_values((stage0 / "owner-vm-stage0.service").read_text())
    assert scanned > 20 and with_exec > 10


def test_the_named_trap_unit_that_also_runs_blkdeactivate_is_reported_once(tmp_path):
    root = clean_root(tmp_path)
    (root / "usr/lib/systemd/system/blk-availability.service").write_text(
        "[Service]\nExecStop=/usr/sbin/blkdeactivate -u -l wholevg\n"
    )
    assert allowlist.check(root, POLICY, ENABLED) == [
        "block-deactivating unit in the image: /usr/lib/systemd/system/blk-availability.service"
    ]


def test_the_role_refuses_every_block_deactivating_unit_by_name():
    import yaml

    role = REPO_ROOT / "ansible/guest/roles/owner-vm-stage0"
    defaults = yaml.safe_load((role / "defaults/main.yml").read_text())
    assert (
        defaults["owner_vm_stage0_absent_unit_patterns"]
        == POLICY["absent_unit_patterns"]
    )
    for package in ("lvm2", "mdadm", "multipath-tools", "open-iscsi"):
        assert package in defaults["owner_vm_stage0_purge"]
    tasks = (role / "tasks/main.yml").read_text()
    assert 'absent_unit_patterns: "{{ owner_vm_stage0_absent_unit_patterns }}"' in tasks


def test_sudoers_authorized_keys_and_private_keys_fail(tmp_path):
    root = clean_root(tmp_path)
    (root / "etc/sudoers").write_text("root ALL=(ALL) ALL\n")
    (root / "root/.ssh").mkdir()
    (root / "root/.ssh/authorized_keys").write_text("ssh-ed25519 AAAA\n")
    (root / "opt/key.pem").write_bytes(b"-----BEGIN PRIVATE KEY-----\nMII\n")
    (root / "etc/ssh").mkdir()
    (root / "etc/ssh/ssh_host_ed25519_key").write_bytes(
        b"-----BEGIN OPENSSH PRIVATE KEY-----\n"
    )
    violations = allowlist.check(root, POLICY, ENABLED)
    assert "sudoers entry in the image: /etc/sudoers" in violations
    assert "authorized_keys file in the image: /root/.ssh/authorized_keys" in violations
    assert "private key in the image root: /opt/key.pem" in violations
    assert "private key in the image root: /etc/ssh/ssh_host_ed25519_key" in violations


def test_an_unlisted_setuid_file_fails(tmp_path):
    root = clean_root(tmp_path)
    (root / "usr/bin/pkexec").write_text("")
    os.chmod(root / "usr/bin/pkexec", 0o4755)
    assert "setuid file not on the base allowlist: /usr/bin/pkexec" in allowlist.check(
        root, POLICY, ENABLED
    )


def test_a_missing_docker_module_or_stage0_file_fails(tmp_path):
    root = clean_root(tmp_path)
    (root / "usr/lib/modules/7.0.0-30-generic/modules.dep").write_text("")
    (root / "usr/share/chutes-owner-vm/seed.ext4").unlink()
    violations = allowlist.check(root, POLICY, ENABLED)
    assert "kernel module missing from 7.0.0-30-generic: br_netfilter" in violations
    assert "kernel module missing from 7.0.0-30-generic: dm_integrity" in violations
    assert (
        "required stage-0 file missing: /usr/share/chutes-owner-vm/seed.ext4"
        in violations
    )


def test_the_cli_exit_codes_and_deny_by_default(tmp_path, capsys):
    root = clean_root(tmp_path)
    policy = tmp_path / "policy.json"
    policy.write_text(json.dumps(POLICY))
    enabled = tmp_path / "enabled"
    enabled.write_text("\n".join(ENABLED) + "\n")
    assert (
        allowlist.main(
            [
                "--policy",
                str(policy),
                "--root",
                str(root),
                "--enabled-file",
                str(enabled),
            ]
        )
        == 0
    )
    enabled.write_text("\n".join(ENABLED + ["apport.service"]) + "\n")
    assert (
        allowlist.main(
            [
                "--policy",
                str(policy),
                "--root",
                str(root),
                "--enabled-file",
                str(enabled),
            ]
        )
        == 1
    )
    calls = []
    disabled = allowlist.disable_unlisted(
        POLICY,
        ENABLED + ["apport.service", "cron.service"],
        run=lambda argv, **kw: calls.append(argv),
    )
    assert disabled == ["apport.service", "cron.service"]
    assert calls == [
        ["systemctl", "disable", "--no-reload", "apport.service"],
        ["systemctl", "disable", "--no-reload", "cron.service"],
    ]


@pytest.mark.parametrize(
    "unit", ["systemd-networkd-wait-online.service", "systemd-resolved-varlink.socket"]
)
def test_the_network_patterns_admit_networkd_and_resolved_units(unit):
    assert allowlist.allowed(unit, POLICY)


def test_the_power_key_must_power_off(tmp_path):
    """The host agent's graceful Stop is the ACPI power button: logind (its default poweroff)."""
    root = clean_root(tmp_path)
    assert allowlist.check(root, POLICY, ENABLED) == []
    os.symlink("/dev/null", root / "etc/systemd/system/systemd-logind.service")
    (root / "etc/systemd/logind.conf.d").mkdir()
    (root / "etc/systemd/logind.conf.d/90-x.conf").write_text(
        "[Login]\nHandlePowerKey=ignore\n"
    )
    (root / "usr/lib/udev/rules.d/70-power-switch.rules").unlink()
    violations = allowlist.check(root, POLICY, ENABLED)
    assert "power key: systemd-logind.service is masked or absent" in violations
    assert (
        "power key: etc/systemd/logind.conf.d/90-x.conf sets HandlePowerKey=ignore"
        in violations
    )
    assert "power key: the power-switch udev rule is absent" in violations


# --- the start set and the listener configuration ---------------------------------------------------


def unit(name, state="loaded", fragment=None, triggers=(), listen=()):
    return {
        "Id": name,
        "LoadState": state,
        "FragmentPath": fragment or f"/usr/lib/systemd/system/{name}",
        "Triggers": list(triggers),
        "Listen": list(listen),
    }


def inventory():
    """A build guest's systemd as ``--units-file`` describes it: default.target's closure with a static
    plymouth unit pulled in by a .wants directory, a masked getty, a runtime (/run) unit, a socket that
    triggers an unlisted service and one listening on the network, a D-Bus-activated and a udev-wanted
    unit."""
    units = {
        name: unit(name)
        for name in (
            "default.target",
            "multi-user.target",
            "sysinit.target",
            "sockets.target",
            "owner-vm-stage0.service",
            "run-chutes\\x2dvm.mount",
            "systemd-journald.service",
            "dbus.service",
            "modprobe@drm.service",
            "plymouth-start.service",
            "uuidd.service",
            "fwupd.service",
            "systemd-hostnamed.service",
        )
    }
    units["getty@tty1.service"] = unit("getty@tty1.service", state="masked")
    units["builder-ssh.service"] = unit(
        "builder-ssh.service", fragment="/run/systemd/transient/builder-ssh.service"
    )
    units["dbus.socket"] = unit(
        "dbus.socket",
        triggers=["dbus.service"],
        listen=["/run/dbus/system_bus_socket (Stream)"],
    )
    units["systemd-journald.socket"] = unit(
        "systemd-journald.socket",
        triggers=["systemd-journald.service"],
        listen=["/run/systemd/journal/socket (Datagram)", "audit 1 (Netlink)"],
    )
    units["uuidd.socket"] = unit(
        "uuidd.socket",
        triggers=["uuidd.service"],
        listen=["/run/uuidd/request (Stream)"],
    )
    units["systemd-netlisten.socket"] = unit(
        "systemd-netlisten.socket",
        listen=["127.0.0.53:53 (Datagram)", "0.0.0.0:5355 (Stream)"],
    )
    units["dbus-org.freedesktop.hostname1.service"] = unit("systemd-hostnamed.service")
    units["lvm2-pvscan@udev.service"] = unit("lvm2-pvscan@udev.service")
    return {
        "dependencies": {
            "default.target": [
                "multi-user.target",
                "sysinit.target",
                "sockets.target",
                "owner-vm-stage0.service",
                "run-chutes\\x2dvm.mount",
                "systemd-journald.service",
                "modprobe@drm.service",
                "plymouth-start.service",
                "getty@tty1.service",
                "builder-ssh.service",
                "dbus.socket",
                "systemd-journald.socket",
                "uuidd.socket",
                "systemd-netlisten.socket",
            ],
        },
        "units": units,
    }


def dbus_and_udev(root):
    services = root / "usr/share/dbus-1/system-services"
    services.mkdir(parents=True)
    (services / "org.freedesktop.hostname1.service").write_text(
        "[D-BUS Service]\nName=org.freedesktop.hostname1\nExec=/bin/false\n"
        "User=root\nSystemdService=dbus-org.freedesktop.hostname1.service\n"
    )
    (services / "org.freedesktop.fwupd.service").write_text(
        "[D-BUS Service]\nName=org.freedesktop.fwupd\nExec=/usr/libexec/fwupd/fwupd\n"
        "SystemdService=fwupd.service\n"
    )
    (services / "org.freedesktop.systemd1.service").write_text(
        "[D-BUS Service]\nName=org.freedesktop.systemd1\nExec=/bin/false\nUser=root\n"
    )
    (services / "com.example.Helper.service").write_text(
        "[D-BUS Service]\nName=com.example.Helper\nExec=/usr/libexec/helper --system\n"
    )
    (root / "usr/lib/udev/rules.d/69-lvm.rules").write_text(
        'ACTION=="add", ENV{SYSTEMD_WANTS}+="lvm2-pvscan@$major:$minor.service"\n'
    )


def test_every_unit_that_can_start_before_the_claim_is_on_the_allowlist(tmp_path):
    root = clean_root(tmp_path)
    dbus_and_udev(root)
    systemd = allowlist.OfflineSystemd(inventory())
    violations, unlisted = allowlist.start_set_violations(root, POLICY, systemd)
    assert unlisted == [
        "fwupd.service",
        "lvm2-pvscan@udev.service",
        "plymouth-start.service",
        "uuidd.service",
        "uuidd.socket",
    ]
    for line in (
        # a static unit a .wants directory pulls into default.target (not "enabled")
        "unit can start before the claim and is not on the stage-0 allowlist: "
        "plymouth-start.service (default.target)",
        "unit can start before the claim and is not on the stage-0 allowlist: "
        "uuidd.socket (default.target)",
        # socket activation
        "unit can start before the claim and is not on the stage-0 allowlist: "
        "uuidd.service (triggered by uuidd.socket)",
        # D-Bus activation and udev
        "unit can start before the claim and is not on the stage-0 allowlist: "
        "fwupd.service (D-Bus activation)",
        "unit can start before the claim and is not on the stage-0 allowlist: "
        "lvm2-pvscan@udev.service (udev SYSTEMD_WANTS)",
        "D-Bus activates a program outside systemd: com.example.Helper "
        "(/usr/libexec/helper --system)",
        # a socket on the network (resolved's loopback stub is fine)
        "socket unit listens on the network before the claim: "
        "systemd-netlisten.socket 0.0.0.0:5355 (Stream)",
    ):
        assert line in violations, line
    # Masked units, runtime (/run) units of the build guest, the D-Bus alias of a systemd unit, the
    # base set and the allowlist pass.
    joined = "\n".join(violations)
    for name in (
        "getty@tty1.service",
        "builder-ssh.service",
        "systemd-hostnamed.service",
        "dbus-org.freedesktop.hostname1.service",
        "modprobe@drm.service",
        "owner-vm-stage0.service",
        "127.0.0.53",
        "/run/dbus/system_bus_socket",
        "org.freedesktop.systemd1",
    ):
        assert name not in joined, name
    # check() carries the start set when it has the build guest's systemd.
    assert set(violations) <= set(allowlist.check(root, POLICY, ENABLED, systemd))


def test_deny_by_default_masks_the_unlisted_start_set(tmp_path):
    root = clean_root(tmp_path)
    dbus_and_udev(root)
    calls = []
    masked = allowlist.mask_unlisted(
        root,
        POLICY,
        allowlist.OfflineSystemd(inventory()),
        run=lambda argv, **kw: calls.append(argv),
    )
    assert masked == [
        "fwupd.service",
        "lvm2-pvscan@.service",
        "plymouth-start.service",
        "uuidd.service",
        "uuidd.socket",
    ]
    assert calls == [["systemctl", "mask", "--no-reload", unit] for unit in masked] + [
        ["systemctl", "daemon-reload"]
    ]
    # Once masked, only what masking cannot fix remains (a listener, a D-Bus program).
    document = inventory()
    for name in (
        "fwupd.service",
        "plymouth-start.service",
        "uuidd.service",
        "uuidd.socket",
    ):
        document["units"][name]["LoadState"] = "masked"
    document["units"]["lvm2-pvscan@udev.service"]["LoadState"] = "masked"
    violations, unlisted = allowlist.start_set_violations(
        root, POLICY, allowlist.OfflineSystemd(document)
    )
    assert unlisted == []
    assert len(violations) == 2


def test_the_build_guests_systemd_is_read_with_fixed_argv():
    answers = {
        "list-dependencies": (
            0,
            "default.target\n  \u25cf multi-user.target\n    owner-vm-stage0.service\n"
            "  sockets.target\n",
        ),
        "show": (
            0,
            "Id=dbus.socket\nLoadState=loaded\nFragmentPath=/usr/lib/systemd/system/dbus.socket\n"
            "Triggers=dbus.service\nListen=/run/dbus/system_bus_socket (Stream)\n\n"
            "Id=systemd-hostnamed.service\nLoadState=loaded\nFragmentPath=/x\nTriggers=\n",
        ),
    }
    calls = []

    class Answer:
        def __init__(self, code, out):
            self.returncode, self.stdout = code, out

    def run(argv, **kwargs):
        calls.append((argv, kwargs["check"]))
        if argv[1] == "list-dependencies" and argv[-1] == "absent.service":
            return Answer(1, "")
        return Answer(*answers[argv[1]])

    systemd = allowlist.Systemd(run=run)
    assert systemd.dependencies("default.target") == [
        "default.target",
        "multi-user.target",
        "owner-vm-stage0.service",
        "sockets.target",
    ]
    assert systemd.dependencies("absent.service") == ["absent.service"]
    shown = systemd.show(["dbus.socket", "dbus-org.freedesktop.hostname1.service"])
    assert shown["dbus.socket"]["Listen"] == ["/run/dbus/system_bus_socket (Stream)"]
    assert shown["dbus.socket"]["Triggers"] == ["dbus.service"]
    assert shown["dbus-org.freedesktop.hostname1.service"]["Id"] == (
        "systemd-hostnamed.service"
    )
    assert calls[0][0] == [
        "systemctl",
        "list-dependencies",
        "--all",
        "--plain",
        "--no-legend",
        "--no-pager",
        "default.target",
    ]
    assert calls[-1][0][:4] == [
        "systemctl",
        "show",
        "--no-pager",
        "--property=Id,LoadState,FragmentPath,Triggers,Listen",
    ]
    with pytest.raises(RuntimeError, match="another number of units"):
        systemd.show(["a.service", "b.service", "c.service"])


def test_resolved_must_stay_off_the_network(tmp_path):
    root = clean_root(tmp_path)
    assert allowlist.resolved_violations(root) == []
    (root / "etc/systemd/resolved.conf.d/50-owner-vm-stage0.conf").unlink()
    violations = allowlist.resolved_violations(root)
    assert "listener: systemd-resolved does not set LLMNR=no" in violations
    assert "listener: systemd-resolved does not set MulticastDNS=no" in violations
    (root / "etc/systemd/resolved.conf.d/50-owner-vm-stage0.conf").write_text(
        "[Resolve]\nLLMNR=no\nMulticastDNS=no\n"
    )
    (root / "usr/lib/systemd/resolved.conf.d").mkdir(parents=True)
    # A later drop-in wins, wherever it lives; an extra stub listener is a listener.
    (root / "usr/lib/systemd/resolved.conf.d/90-vendor.conf").write_text(
        "[Resolve]\nMulticastDNS=yes\nDNSStubListenerExtra=0.0.0.0:53\n"
    )
    violations = allowlist.resolved_violations(root)
    assert violations == [
        "listener: systemd-resolved does not set MulticastDNS=no",
        "listener: systemd-resolved has an extra stub listener 0.0.0.0:53",
    ]
    assert "listener: systemd-resolved does not set MulticastDNS=no" in allowlist.check(
        root, POLICY, ENABLED
    )


SS = """\
tcp   LISTEN 0 4096 0.0.0.0:8443 0.0.0.0:* users:(("python3",pid=611,fd=7))
tcp   LISTEN 0 4096 0.0.0.0:8444 0.0.0.0:* users:(("python3",pid=611,fd=8))
udp   UNCONN 0 0    0.0.0.0:51820 0.0.0.0:*
udp   UNCONN 0 0    [::]:51820 [::]:*
udp   UNCONN 0 0    127.0.0.53%lo:53 0.0.0.0:* users:(("systemd-resolve",pid=401,fd=14))
tcp   LISTEN 0 4096 127.0.0.54:53 0.0.0.0:* users:(("systemd-resolve",pid=401,fd=19))
udp   UNCONN 0 0    10.128.0.5%ens4:68 0.0.0.0:* users:(("systemd-network",pid=388,fd=21))
"""


def test_the_listener_capture_admits_only_the_stage0_listeners(tmp_path, capsys):
    assert allowlist.listener_violations(SS, POLICY) == []
    extra = SS + (
        'tcp LISTEN 0 128 0.0.0.0:22 0.0.0.0:* users:(("sshd",pid=9,fd=3))\n'
        'udp UNCONN 0 0 0.0.0.0:68 0.0.0.0:* users:(("dhclient",pid=9,fd=3))\n'
        'tcp LISTEN 0 128 10.66.0.1:22 0.0.0.0:* users:(("sshd",pid=10,fd=3))\n'
        "tcp LISTEN 0 128 [::]:5355 [::]:*\n"
    )
    violations = allowlist.listener_violations(extra, POLICY)
    assert [line.split()[7] for line in violations] == [
        "0.0.0.0:22",
        "0.0.0.0:68",
        "10.66.0.1:22",
        "[::]:5355",
    ]
    # In rescue, the stage-0 sshd on the overlay address only.
    assert [
        line.split()[7]
        for line in allowlist.listener_violations(extra, POLICY, rescue=True)
    ] == ["0.0.0.0:22", "0.0.0.0:68", "[::]:5355"]
    policy = tmp_path / "policy.json"
    policy.write_text(json.dumps(POLICY))
    capture = tmp_path / "ss.txt"
    capture.write_text(SS)
    assert allowlist.main(["--policy", str(policy), "--listeners", str(capture)]) == 0
    capture.write_text(extra)
    assert allowlist.main(["--policy", str(policy), "--listeners", str(capture)]) == 1


def test_the_cli_reads_the_start_set_offline_and_masks_only_with_systemd(
    tmp_path, capsys
):
    root = clean_root(tmp_path)
    policy = tmp_path / "policy.json"
    policy.write_text(json.dumps(POLICY))
    enabled = tmp_path / "enabled"
    enabled.write_text("\n".join(ENABLED) + "\n")
    units = tmp_path / "units.json"
    units.write_text(json.dumps(inventory()))
    argv = [
        "--policy",
        str(policy),
        "--root",
        str(root),
        "--enabled-file",
        str(enabled),
    ]
    assert (
        allowlist.main(argv) == 0
    )  # offline without a start set: the file checks only
    assert allowlist.main(argv + ["--units-file", str(units)]) == 1
    assert "plymouth-start.service (default.target)" in capsys.readouterr().err
    clean = inventory()
    for name in ("plymouth-start.service", "uuidd.service", "uuidd.socket"):
        clean["units"][name]["LoadState"] = "masked"
    clean["units"]["systemd-netlisten.socket"]["Listen"] = ["127.0.0.53:53 (Datagram)"]
    units.write_text(json.dumps(clean))
    assert allowlist.main(argv + ["--units-file", str(units)]) == 0
    with pytest.raises(SystemExit):
        allowlist.main(argv + ["--mask-unlisted"])
    with pytest.raises(SystemExit):
        allowlist.main(argv + ["--mask-unlisted", "--disable-unlisted"])


# --- private keys and the pinned venv ----------------------------------------------------------------

DASHES = "-" * 5


def pem(kind=""):
    """A private-key armour line, assembled so this test file carries no marker either."""
    return f"{DASHES}BEGIN {kind}PRIVATE KEY{DASHES}\nMIIB\n".encode()


def test_the_tool_never_matches_its_own_bytes_and_finds_every_key_kind(tmp_path):
    source = SCRIPT.read_bytes()
    assert not any(marker in source for marker in allowlist.PRIVATE_KEY_MARKERS)
    root = clean_root(tmp_path)
    (root / "usr/local/sbin").mkdir(parents=True)
    (root / "usr/local/sbin/owner-vm-stage0-allowlist").write_bytes(source)
    assert allowlist.private_keys(root, ["usr/local", "etc", "opt"]) == []
    for kind in ("", "RSA ", "EC ", "OPENSSH ", "ENCRYPTED ", "DSA "):
        (root / "etc/key").write_bytes(pem(kind))
        assert allowlist.private_keys(root, ["etc"]) == ["/etc/key"], kind


def _record_line(path, data):
    import base64
    import hashlib

    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=")
    return f"{path},sha256={digest.decode()},{len(data)}"


def pinned_venv(root):
    """An /opt/chutes-guest/venv as pip --require-hashes installs it from its rendered lock: two locked
    distributions shipping PEM vectors, the bootstrap pip, the venv skeleton and links, the guest-services
    role's .pth and a conditional (win32) lock entry pip skips."""
    import hashlib

    venv = root / "opt/chutes-guest/venv"
    site = venv / "lib/python3.13/site-packages"
    site.mkdir(parents=True)
    (venv / "bin").mkdir()
    (venv / "pyvenv.cfg").write_text("home = /opt/chutes-guest/python/bin\n")
    (venv / ".gitignore").write_text("# Created by venv\n*\n")
    (venv / "bin/activate").write_text("VIRTUAL_ENV=/opt/chutes-guest/venv\n")
    for name in ("python", "python3", "python3.13"):
        os.symlink("/opt/chutes-guest/python/bin/python3", venv / "bin" / name)
    os.symlink("lib", venv / "lib64")
    dists = {
        ("ecdsa", "0.19.1"): {
            "ecdsa/__init__.py": b"x = 1\n",
            "ecdsa/test_keys.py": b"VECTOR = b'" + pem("EC ") + b"'\n",
            "../../../bin/ecdsa-tool": b"#!/opt/chutes-guest/venv/bin/python\n",
        },
        ("cryptography", "46.0.3"): {
            "cryptography/hazmat/primitives/serialization/ssh.py": b"_SK = b'"
            + pem("OPENSSH ")
            + b"'\n",
        },
        ("pip", "25.2"): {"pip/__init__.py": b"__version__ = '25.2'\n"},
    }
    for (name, version), files in dists.items():
        info = site / f"{name}-{version}.dist-info"
        info.mkdir()
        metadata = f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n\nbody\n"
        (info / "METADATA").write_text(metadata)
        rows = [_record_line(f"{info.name}/METADATA", metadata.encode())]
        for relative, data in files.items():
            path = Path(os.path.normpath(site / relative))
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            rows.append(_record_line(relative, data))
            if relative.endswith(".py"):
                cache = path.parent / "__pycache__" / (path.stem + ".cpython-313.pyc")
                cache.parent.mkdir(exist_ok=True)
                cache.write_bytes(b"\x0d\x0d" + data)
                rows.append(f"{os.path.relpath(cache, site)},,")
        rows.append(f"{info.name}/RECORD,,")
        (info / "RECORD").write_text("\n".join(rows) + "\n")
    pth = b"/opt/chutes-guest/src/chutes-guest-services\n/opt/chutes-guest/src/chutes-guest-common\n"
    (site / "chutes-guest-local-source.pth").write_bytes(pth)
    (root / "opt/chutes-guest/requirements-main.lock").write_text(
        "cryptography==46.0.3 \\\n    --hash=sha256:aa\n\n"
        "ecdsa==0.19.1 \\\n    --hash=sha256:bb\n\n"
        'win32-setctime==1.2.0; sys_platform == "win32" \\\n    --hash=sha256:cc\n'
    )
    return {
        "path": "opt/chutes-guest/venv",
        "lock": "opt/chutes-guest/requirements-main.lock",
        "bootstrap": ["pip"],
        "site_files": {"chutes-guest-local-source.pth": hashlib.sha256(pth).hexdigest()},
    }


def test_the_pinned_venv_is_checked_against_its_lock_not_scanned(tmp_path):
    root = clean_root(tmp_path)
    spec = pinned_venv(root)
    policy = dict(POLICY, pinned_venvs=[spec], secret_scan_dirs=["etc", "opt", "root"])
    assert allowlist.pinned_venv_violations(root, spec) == []
    # The libraries' PEM vectors are not reported: the venv is the lock's install.
    assert allowlist.check(root, policy, ENABLED) == []
    # Unscanned only inside the venv: a key anywhere else under /opt is found.
    (root / "opt/chutes-guest/leaked.pem").write_bytes(pem())
    assert "private key in the image root: /opt/chutes-guest/leaked.pem" in allowlist.check(
        root, policy, ENABLED
    )


@pytest.mark.parametrize(
    "plant",
    [
        "lib/python3.13/site-packages/operational.pem",
        "lib/python3.13/site-packages/ecdsa/planted_key.py",
        "lib/python3.13/site-packages/ecdsa/__pycache__/planted.cpython-313.pyc",
        "lib/python3.13/site-packages/ecdsa-0.19.1.dist-info/key",
        "bin/ssh_host_ed25519_key",
        "include/site/key",
        "id_rsa",
    ],
)
def test_a_key_planted_anywhere_in_the_venv_is_found(tmp_path, plant):
    root = clean_root(tmp_path)
    spec = pinned_venv(root)
    path = root / spec["path"] / plant
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pem())
    assert allowlist.pinned_venv_violations(root, spec) == [
        f"pinned venv /opt/chutes-guest/venv: /opt/chutes-guest/venv/{plant} is not part of the locked install"
    ]


def test_the_venv_must_be_exactly_the_locked_install(tmp_path):
    import shutil

    root = clean_root(tmp_path)
    spec = pinned_venv(root)
    venv = root / spec["path"]
    site = venv / "lib/python3.13/site-packages"
    # A listed file whose bytes changed (a key appended to a library file).
    (site / "ecdsa/__init__.py").write_bytes(b"x = 1\n" + pem())
    # A skeleton file carrying a key.
    (venv / "bin/activate").write_bytes(b"VIRTUAL_ENV=/x\n" + pem("RSA "))
    # The .pth is not the guest-services role's.
    (site / "chutes-guest-local-source.pth").write_text("/tmp/elsewhere\n")
    # A distribution outside the lock (its RECORD reaching out of the venv), and a locked one missing.
    extra = site / "requests-2.0.dist-info"
    extra.mkdir()
    (extra / "METADATA").write_text("Name: requests\nVersion: 2.0\n\n")
    (extra / "RECORD").write_text(
        "requests-2.0.dist-info/METADATA,,\n../../../../../etc/evil,,\n"
    )
    shutil.rmtree(site / "cryptography-46.0.3.dist-info")
    violations = allowlist.pinned_venv_violations(root, spec)
    prefix = "pinned venv /opt/chutes-guest/venv: "
    for line in (
        prefix + "/opt/chutes-guest/venv/lib/python3.13/site-packages/ecdsa/__init__.py "
        "differs from its RECORD",
        "private key in the image root: /opt/chutes-guest/venv/bin/activate",
        prefix + "/opt/chutes-guest/venv/lib/python3.13/site-packages/"
        "chutes-guest-local-source.pth is not the expected file",
        prefix + "requests 2.0 is not in the lock",
        prefix + "cryptography==46.0.3 of the lock is not installed",
        prefix + "requests-2.0.dist-info/RECORD names a path outside it: "
        "../../../../../etc/evil",
        # the uncovered library file of the removed distribution
        prefix + "/opt/chutes-guest/venv/lib/python3.13/site-packages/cryptography/"
        "hazmat/primitives/serialization/ssh.py is not part of the locked install",
    ):
        assert line in violations, line
    assert allowlist.pinned_venv_violations(root, dict(spec, path="opt/absent")) == [
        "pinned venv /opt/absent is absent"
    ]


def test_every_sudoers_entry_is_refused(tmp_path):
    root = clean_root(tmp_path)
    (root / "etc/sudoers.d").mkdir()
    assert "sudoers entry in the image: /etc/sudoers.d" in allowlist.check(
        root, POLICY, ENABLED
    )
    (root / "etc/sudoers.dist").write_text("")
    assert allowlist.sudoers_entries(root) == ["/etc/sudoers.d", "/etc/sudoers.dist"]


def test_the_lock_reader_reads_names_versions_and_markers():
    assert allowlist.lock_distributions(
        "Foo_Bar==1.0 \\\n    --hash=sha256:aa\n"
        'cffi==2.0.0; platform_python_implementation != "PyPy" \\\n'
        "# a comment\n"
    ) == {"foo-bar": ("1.0", False), "cffi": ("2.0.0", True)}
