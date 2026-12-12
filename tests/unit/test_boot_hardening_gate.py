"""The measured boot-hardening gate script, executed with ``--root <tmp>``.

The script runs without ``INVOCATION_ID`` in its environment, so a test runner that is itself a
systemd service does not turn every ``--root`` case into a refusal.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
GATE = REPO_ROOT / "ansible/guest/roles/security/files/chutes-boot-hardening-gate"
HARDENING = "panic=1 systemd.import_credentials=no systemd.ssh_auto=no"
CLEAN_CMDLINE = (
    "BOOT_IMAGE=/vmlinuz-7.0.0-30-generic root=/dev/mapper/verity-root "
    f"verity.roothash={'a' * 64} fastboot {HARDENING} ro\n"
)


HARDENED_SYSCTLS = {"kexec_load_disabled": "1\n", "unprivileged_bpf_disabled": "1\n"}
# The link and file protections, at their strictest.
HARDENED_FS_SYSCTLS = {
    "protected_symlinks": "1\n",
    "protected_hardlinks": "1\n",
    "protected_regular": "2\n",
    "protected_fifos": "2\n",
}

# Ubuntu 26.04's openssh-server ships sshd-keygen.service and
# enables it into ssh.socket.wants/ and the ssh/sshd/sshd@ .service.wants/, so every boot lists it
# (a stock 26.04 TDX guest lists "sshd-keygen.service loaded inactive dead"). The gate accepts it
# only as packaged: systemctl show must report exactly these properties (D-Bus order).
PACKAGED_LISTING = (
    "sshd-keygen.service    loaded inactive dead      "
    "Generate sshd host keys on first boot\n"
)
PACKAGED_SHOW = (
    "Id=sshd-keygen.service\n"
    "FragmentPath=/usr/lib/systemd/system/sshd-keygen.service\n"
    "SourcePath=\n"
    "DropInPaths=\n"
    "Transient=no\n"
)
SHOW_CALL = (
    "show --property=Id,FragmentPath,DropInPaths,Transient,SourcePath -- "
    "sshd-keygen.service"
)


def _fixture(
    tmp_path: Path,
    *,
    cmdline: str = CLEAN_CMDLINE,
    systemctl_lists: str = "",
    systemctl_show: str = PACKAGED_SHOW,
    systemctl_show_rc: int = 0,
    sysctls: dict | None = None,
    fs_sysctls: dict | None = None,
    lockdown: str | None = None,
    sig_enforce: str | None = None,
) -> tuple[Path, Path]:
    sysctls = HARDENED_SYSCTLS if sysctls is None else sysctls
    fs_sysctls = HARDENED_FS_SYSCTLS if fs_sysctls is None else fs_sysctls
    root = tmp_path / "root"
    (root / "proc").mkdir(parents=True)
    (root / "proc/cmdline").write_text(cmdline)
    for name in ("@system", "@initrd", "@encrypted"):
        (root / "run/credentials" / name).mkdir(parents=True)
    generators = root / "etc/systemd/system-generators"
    generators.mkdir(parents=True)
    for name in ("systemd-debug-generator", "systemd-ssh-generator"):
        (generators / name).symlink_to("/dev/null")
    for name in ("generator", "generator.early", "generator.late"):
        (root / "run/systemd" / name).mkdir(parents=True)
    # The kernel hardening sysctls systemd-sysctl applied before the gate.
    (root / "proc/sys/kernel").mkdir(parents=True)
    for name, value in sysctls.items():
        if value is not None:
            (root / "proc/sys/kernel" / name).write_text(value)
    (root / "proc/sys/fs").mkdir(parents=True)
    for name, value in fs_sysctls.items():
        if value is not None:
            (root / "proc/sys/fs" / name).write_text(value)
    # The kernel's lockdown and module-signature state (absent unless given).
    if lockdown is not None:
        (root / "sys/kernel/security").mkdir(parents=True)
        (root / "sys/kernel/security/lockdown").write_text(lockdown)
    if sig_enforce is not None:
        (root / "sys/module/module/parameters").mkdir(parents=True)
        (root / "sys/module/module/parameters/sig_enforce").write_text(sig_enforce)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    # The stub answers `list-units` with the listing and `show` with the show output and exit
    # status; any other call is unexpected and fails the run.
    (tmp_path / "list-units.out").write_text(systemctl_lists)
    (tmp_path / "show.out").write_text(systemctl_show)
    stub = bin_dir / "systemctl"
    stub.write_text(
        "#!/bin/sh\n"
        f'echo "$@" >> "{tmp_path}/systemctl.log"\n'
        'case "$1" in\n'
        f'    list-units) cat "{tmp_path}/list-units.out"; exit 0 ;;\n'
        f'    show) cat "{tmp_path}/show.out"; exit {systemctl_show_rc} ;;\n'
        "esac\n"
        'echo "unexpected systemctl call: $*" >&2\n'
        "exit 3\n"
    )
    stub.chmod(0o755)
    return root, bin_dir


def _run(root: Path, bin_dir: Path, *, invocation_id: str | None = None, args=None):
    env = {"PATH": f"{bin_dir}:/usr/bin:/bin", "LC_ALL": "C"}
    assert "INVOCATION_ID" not in env
    if invocation_id is not None:
        env["INVOCATION_ID"] = invocation_id
    argv = ["bash", str(GATE)] + (["--root", str(root)] if args is None else args)
    return subprocess.run(argv, capture_output=True, text=True, env=env)


def test_gate_script_is_executable_bash_without_environment_override():
    text = GATE.read_text()
    assert text.startswith("#!/bin/bash\n")
    assert "set -euo pipefail" in text
    code = "\n".join(
        line for line in text.splitlines() if not line.lstrip().startswith("#")
    )
    assert "--root" in code and "INVOCATION_ID" in code
    assert "CHUTES_" not in code  # no ambient environment override
    assert (
        'EXPECTED_TOKENS=("panic=1" "systemd.import_credentials=no" "systemd.ssh_auto=no")'
        in code
    )
    assert 'GENERATORS=("systemd-debug-generator" "systemd-ssh-generator")' in code


def test_gate_passes_on_a_clean_tree(tmp_path):
    root, bin_dir = _fixture(tmp_path)
    result = _run(root, bin_dir)
    assert result.returncode == 0, result.stderr
    assert "ok (credentials empty" in result.stdout
    assert (
        tmp_path / "systemctl.log"
    ).read_text().strip() == "list-units --all --plain --no-legend sshd-*"


@pytest.mark.parametrize("directory", ["@system", "@initrd", "@encrypted"])
def test_gate_fails_on_a_non_empty_credential_directory(tmp_path, directory):
    root, bin_dir = _fixture(tmp_path)
    (root / "run/credentials" / directory / "hostile.credential").write_text("x")
    result = _run(root, bin_dir)
    assert result.returncode == 1
    assert (
        f"credential directory is not empty: /run/credentials/{directory}"
        in result.stderr
    )


def _mutations():
    return {
        "missing panic": CLEAN_CMDLINE.replace(" panic=1", ""),
        "missing import_credentials": CLEAN_CMDLINE.replace(
            " systemd.import_credentials=no", ""
        ),
        "missing ssh_auto": CLEAN_CMDLINE.replace(" systemd.ssh_auto=no", ""),
        "duplicate panic": CLEAN_CMDLINE.replace(" panic=1", " panic=1 panic=1"),
        "duplicate import_credentials": CLEAN_CMDLINE.replace(
            " systemd.import_credentials=no",
            " systemd.import_credentials=no systemd.import_credentials=no",
        ),
        "duplicate ssh_auto": CLEAN_CMDLINE.replace(
            " systemd.ssh_auto=no", " systemd.ssh_auto=no systemd.ssh_auto=no"
        ),
        # Re-valued: the kernel takes the last value, so a trailing panic=0 wins.
        "panic=1 ... panic=0": CLEAN_CMDLINE.replace(" ro\n", " ro panic=0\n"),
        "import_credentials=no ... =yes": CLEAN_CMDLINE.replace(
            " ro\n", " ro systemd.import_credentials=yes\n"
        ),
        "ssh_auto=yes": CLEAN_CMDLINE.replace(
            " systemd.ssh_auto=no", " systemd.ssh_auto=yes"
        ),
        "panic=0": CLEAN_CMDLINE.replace(" panic=1", " panic=0"),
        "import_credentials=yes": CLEAN_CMDLINE.replace(
            " systemd.import_credentials=no", " systemd.import_credentials=yes"
        ),
        "empty cmdline": "\n",
    }


@pytest.mark.parametrize("name", list(_mutations()))
def test_gate_fails_when_a_hardening_key_is_missing_repeated_or_revalued(
    tmp_path, name
):
    cmdline = _mutations()[name]
    assert cmdline != CLEAN_CMDLINE
    root, bin_dir = _fixture(tmp_path, cmdline=cmdline)
    result = _run(root, bin_dir)
    assert result.returncode == 1, result.stderr
    assert "kernel command line must carry" in result.stderr


def test_gate_accepts_the_tokens_in_any_position_but_exactly_once(tmp_path):
    # The gate counts keys; it does not pin their order.
    cmdline = (
        "systemd.ssh_auto=no BOOT_IMAGE=/vmlinuz root=/dev/mapper/verity-root panic=1 "
        f"verity.roothash={'a' * 64} ro systemd.import_credentials=no\n"
    )
    root, bin_dir = _fixture(tmp_path, cmdline=cmdline)
    assert _run(root, bin_dir).returncode == 0


@pytest.mark.parametrize(
    "generator", ["systemd-debug-generator", "systemd-ssh-generator"]
)
def test_gate_fails_when_a_generator_is_not_masked(tmp_path, generator):
    root, bin_dir = _fixture(tmp_path)
    path = root / "etc/systemd/system-generators" / generator
    path.unlink()
    path.write_text("#!/bin/sh\n")  # a regular file instead of the /dev/null link
    result = _run(root, bin_dir)
    assert result.returncode == 1
    assert f"{generator} is not masked" in result.stderr
    path.unlink()
    result = _run(root, bin_dir)  # absent entirely: also unmasked
    assert result.returncode == 1
    path.symlink_to("/usr/lib/systemd/system-generators/" + generator)
    result = _run(root, bin_dir)  # a symlink elsewhere: also unmasked
    assert result.returncode == 1


@pytest.mark.parametrize(
    ("directory", "unit"),
    [
        ("generator", "sshd-vsock.socket"),
        ("generator", "sshd-unix-local.socket"),
        ("generator.early", "sshd-vsock.socket"),
        ("generator.late", "sshd-generated.service"),
    ],
)
def test_gate_fails_on_a_generator_produced_sshd_unit(tmp_path, directory, unit):
    root, bin_dir = _fixture(tmp_path)
    (root / "run/systemd" / directory / unit).write_text("[Socket]\n")
    result = _run(root, bin_dir)
    assert result.returncode == 1
    assert (
        f"generator-produced sshd unit exists: /run/systemd/{directory}/{unit}"
        in result.stderr
    )


def test_gate_fails_when_systemctl_lists_an_sshd_unit_or_cannot_audit(tmp_path):
    root, bin_dir = _fixture(
        tmp_path, systemctl_lists="sshd-vsock.socket loaded active listening\n"
    )
    result = _run(root, bin_dir)
    assert result.returncode == 1
    assert "sshd-* units are loaded: sshd-vsock.socket" in result.stderr
    # A failing systemctl is a failed audit, not a pass.
    (bin_dir / "systemctl").write_text("#!/bin/sh\necho broken >&2\nexit 1\n")
    result = _run(root, bin_dir)
    assert result.returncode == 1
    assert "cannot audit the unit set" in result.stderr


# --- The packaged sshd-keygen.service, and nothing else -----


def _systemctl_calls(tmp_path: Path) -> list[str]:
    return (tmp_path / "systemctl.log").read_text().splitlines()


@pytest.mark.parametrize(
    "show",
    [PACKAGED_SHOW, PACKAGED_SHOW.replace("SourcePath=\n", "")],
    ids=["source-path-empty", "source-path-absent"],
)
def test_gate_accepts_the_packaged_sshd_keygen_service(tmp_path, show):
    root, bin_dir = _fixture(
        tmp_path, systemctl_lists=PACKAGED_LISTING, systemctl_show=show
    )
    result = _run(root, bin_dir)
    assert result.returncode == 0, result.stderr
    assert "but the packaged sshd-keygen.service" in result.stdout
    # One show call, for the one accepted candidate, after the listing.
    assert _systemctl_calls(tmp_path) == [
        "list-units --all --plain --no-legend sshd-*",
        SHOW_CALL,
    ]


@pytest.mark.parametrize(
    "fragment",
    [
        "/run/systemd/system/sshd-keygen.service",
        "/run/systemd/transient/sshd-keygen.service",
        "/run/systemd/generator/sshd-keygen.service",
        "/etc/systemd/system/sshd-keygen.service",
        "/usr/local/lib/systemd/system/sshd-keygen.service",
        "/lib/systemd/system/sshd-keygen.service",
        "",
    ],
    ids=[
        "run-system",
        "run-transient",
        "run-generator",
        "etc",
        "usr-local",
        "lib-alias",
        "empty",
    ],
)
def test_gate_fails_on_sshd_keygen_from_any_other_fragment(tmp_path, fragment):
    show = PACKAGED_SHOW.replace(
        "FragmentPath=/usr/lib/systemd/system/sshd-keygen.service",
        f"FragmentPath={fragment}",
    )
    root, bin_dir = _fixture(
        tmp_path, systemctl_lists=PACKAGED_LISTING, systemctl_show=show
    )
    result = _run(root, bin_dir)
    assert result.returncode == 1, result.stderr
    assert (
        f"sshd-keygen.service is not the packaged unit (FragmentPath={fragment}, "
        "expected /usr/lib/systemd/system/sshd-keygen.service)"
    ) in result.stderr
    assert "1 finding(s)" in result.stderr


@pytest.mark.parametrize(
    "dropins",
    [
        "/etc/systemd/system/sshd-keygen.service.d/override.conf",
        "/run/systemd/system/sshd-keygen.service.d/50-host.conf",
        "/run/systemd/system/service.d/10-every-service.conf",
        "/usr/lib/systemd/system/sshd-.service.d/x.conf "
        "/etc/systemd/system/sshd-keygen.service.d/y.conf",
    ],
    ids=["etc", "run", "top-level-service-d", "two"],
)
def test_gate_fails_on_sshd_keygen_with_any_drop_in(tmp_path, dropins):
    show = PACKAGED_SHOW.replace("DropInPaths=\n", f"DropInPaths={dropins}\n")
    root, bin_dir = _fixture(
        tmp_path, systemctl_lists=PACKAGED_LISTING, systemctl_show=show
    )
    result = _run(root, bin_dir)
    assert result.returncode == 1, result.stderr
    assert f"sshd-keygen.service carries drop-ins (DropInPaths={dropins})" in (
        result.stderr
    )


@pytest.mark.parametrize("transient", ["yes", "", "No", "0"])
def test_gate_fails_on_a_transient_sshd_keygen(tmp_path, transient):
    show = PACKAGED_SHOW.replace("Transient=no\n", f"Transient={transient}\n")
    root, bin_dir = _fixture(
        tmp_path, systemctl_lists=PACKAGED_LISTING, systemctl_show=show
    )
    result = _run(root, bin_dir)
    assert result.returncode == 1, result.stderr
    assert (
        f"sshd-keygen.service is not the packaged unit (Transient={transient})"
        in result.stderr
    )


@pytest.mark.parametrize(
    "source_path", ["/etc/fstab", "/run/systemd/generator/sshd-keygen.service"]
)
def test_gate_fails_on_a_generated_sshd_keygen(tmp_path, source_path):
    show = PACKAGED_SHOW.replace("SourcePath=\n", f"SourcePath={source_path}\n")
    root, bin_dir = _fixture(
        tmp_path, systemctl_lists=PACKAGED_LISTING, systemctl_show=show
    )
    result = _run(root, bin_dir)
    assert result.returncode == 1, result.stderr
    assert f"sshd-keygen.service is generated (SourcePath={source_path})" in (
        result.stderr
    )


def test_gate_fails_closed_when_systemctl_show_fails(tmp_path):
    root, bin_dir = _fixture(
        tmp_path,
        systemctl_lists=PACKAGED_LISTING,
        systemctl_show="Failed to connect to bus\n",
        systemctl_show_rc=1,
    )
    result = _run(root, bin_dir)
    assert result.returncode == 1, result.stderr
    assert (
        "cannot audit sshd-keygen.service (systemctl show failed: Failed to connect to bus"
        in result.stderr
    )
    assert _systemctl_calls(tmp_path)[-1] == SHOW_CALL


@pytest.mark.parametrize(
    ("show", "message"),
    [
        ("", "systemctl show reports no Id"),
        ("\n\n", "systemctl show reports no Id"),
        (
            PACKAGED_SHOW.replace("DropInPaths=\n", ""),
            "systemctl show reports no DropInPaths",
        ),
        (
            PACKAGED_SHOW.replace("Transient=no\n", ""),
            "systemctl show reports no Transient",
        ),
        (
            PACKAGED_SHOW.replace(
                "FragmentPath=/usr/lib/systemd/system/sshd-keygen.service\n", ""
            ),
            "systemctl show reports no FragmentPath",
        ),
        (
            PACKAGED_SHOW + "not a property line\n",
            "unparseable systemctl show line: not a property line",
        ),
        (
            PACKAGED_SHOW
            + "DropInPaths=/run/systemd/system/sshd-keygen.service.d/x.conf\n",
            "systemctl show repeats DropInPaths",
        ),
        (
            PACKAGED_SHOW + "ExecStart=/usr/sbin/sshd -D\n",
            "unexpected systemctl show property: ExecStart",
        ),
        (
            PACKAGED_SHOW.replace("Id=sshd-keygen.service", "Id=sshd-vsock.socket"),
            "sshd-keygen.service is not the packaged unit (Id=sshd-vsock.socket)",
        ),
    ],
    ids=[
        "empty",
        "blank-lines",
        "no-drop-in-paths",
        "no-transient",
        "no-fragment",
        "unparseable-line",
        "repeated-property",
        "unexpected-property",
        "other-id",
    ],
)
def test_gate_fails_closed_on_an_unparseable_systemctl_show(tmp_path, show, message):
    root, bin_dir = _fixture(
        tmp_path, systemctl_lists=PACKAGED_LISTING, systemctl_show=show
    )
    result = _run(root, bin_dir)
    assert result.returncode == 1, result.stderr
    assert message in result.stderr


@pytest.mark.parametrize(
    "other",
    [
        "sshd-vsock.socket loaded active listening OpenSSH Server Socket (AF_VSOCK)",
        "sshd-unix-local.socket loaded active listening OpenSSH Server Socket (AF_UNIX Local)",
        "sshd-keygen@x.service loaded inactive dead Generate sshd host keys",
        "sshd-keygen.socket loaded inactive dead keygen socket",
        "● sshd-keygen.service loaded failed failed Generate sshd host keys on first boot",
    ],
    ids=["vsock", "unix-local", "keygen-instance", "keygen-socket", "bullet-prefixed"],
)
@pytest.mark.parametrize("order", ["after", "before"])
def test_gate_still_fails_on_any_other_sshd_unit_beside_sshd_keygen(
    tmp_path, other, order
):
    listing = (
        PACKAGED_LISTING + other + "\n"
        if order == "after"
        else other + "\n" + PACKAGED_LISTING
    )
    root, bin_dir = _fixture(tmp_path, systemctl_lists=listing)
    result = _run(root, bin_dir)
    assert result.returncode == 1, result.stderr
    assert f"sshd-* units are loaded: {other}" in result.stderr
    # The packaged unit beside it is audited and passes: the other unit is the one finding.
    assert "1 finding(s)" in result.stderr
    assert SHOW_CALL in _systemctl_calls(tmp_path)


def test_gate_fails_when_the_listing_repeats_sshd_keygen(tmp_path):
    root, bin_dir = _fixture(
        tmp_path, systemctl_lists=PACKAGED_LISTING + PACKAGED_LISTING
    )
    result = _run(root, bin_dir)
    assert result.returncode == 1, result.stderr
    assert "systemctl list-units lists sshd-keygen.service 2 times" in result.stderr


@pytest.mark.parametrize(
    "directory", ["generator", "generator.early", "generator.late"]
)
@pytest.mark.parametrize("listed", [True, False], ids=["listed", "not-listed"])
def test_gate_still_fails_on_a_generated_sshd_keygen_file(tmp_path, directory, listed):
    root, bin_dir = _fixture(
        tmp_path, systemctl_lists=PACKAGED_LISTING if listed else ""
    )
    (root / "run/systemd" / directory / "sshd-keygen.service").write_text("[Service]\n")
    result = _run(root, bin_dir)
    assert result.returncode == 1, result.stderr
    assert (
        f"generator-produced sshd unit exists: /run/systemd/{directory}/sshd-keygen.service"
        in result.stderr
    )
    assert "1 finding(s)" in result.stderr


def test_gate_refuses_the_root_option_under_systemd_and_bad_arguments(tmp_path):
    root, bin_dir = _fixture(tmp_path)
    assert _run(root, bin_dir).returncode == 0
    result = _run(root, bin_dir, invocation_id="x")
    assert result.returncode == 2
    assert "refused under systemd" in result.stderr
    assert (
        not (tmp_path / "systemctl.log").exists()
        or "list-units" in (tmp_path / "systemctl.log").read_text()
    )
    for argv in (
        ["--root"],
        ["--root", str(root), "extra"],
        ["--chroot", str(root)],
        ["--root", str(root / "missing")],
    ):
        result = _run(root, bin_dir, args=argv)
        assert result.returncode == 2, argv


def test_gate_reports_every_finding_not_only_the_first(tmp_path):
    root, bin_dir = _fixture(tmp_path, cmdline=CLEAN_CMDLINE.replace(" panic=1", ""))
    (root / "run/credentials/@system/x").write_text("x")
    (root / "run/systemd/generator/sshd-vsock.socket").write_text("")
    result = _run(root, bin_dir)
    assert result.returncode == 1
    assert "3 finding(s)" in result.stderr
    assert (
        os.environ.get("INVOCATION_ID") is None or True
    )  # the harness may run under systemd


# --- The kernel hardening sysctls -------------------------------------


@pytest.mark.parametrize(
    "name,value",
    [
        ("kexec_load_disabled", "0\n"),
        ("kexec_load_disabled", "2\n"),
        ("kexec_load_disabled", None),
        ("kexec_load_disabled", ""),
        ("unprivileged_bpf_disabled", "0\n"),
        ("unprivileged_bpf_disabled", "2\n"),
        ("unprivileged_bpf_disabled", None),
    ],
    ids=[
        "kexec-0",
        "kexec-2",
        "kexec-missing",
        "kexec-empty",
        "bpf-0",
        "bpf-2",
        "bpf-missing",
    ],
)
def test_gate_fails_unless_both_kernel_hardening_sysctls_read_1(tmp_path, name, value):
    root, bin_dir = _fixture(tmp_path, sysctls={**HARDENED_SYSCTLS, name: value})
    result = _run(root, bin_dir)
    assert result.returncode == 1, result.stderr
    assert f"kernel.{name} must read 1" in result.stderr
    assert "1 finding(s)" in result.stderr


def test_gate_passes_with_both_kernel_hardening_sysctls_set(tmp_path):
    root, bin_dir = _fixture(tmp_path)
    result = _run(root, bin_dir)
    assert result.returncode == 0, result.stderr
    assert "kernel sysctls set" in result.stdout


# --- the link and file protections -----------------------------------------------------------


@pytest.mark.parametrize(
    "name,value",
    [
        (name, value)
        for name, expected in HARDENED_FS_SYSCTLS.items()
        for value in ("0\n", None, "") + (("1\n",) if expected == "2\n" else ("2\n",))
    ],
)
def test_gate_fails_unless_each_link_and_file_protection_reads_its_value(
    tmp_path, name, value
):
    root, bin_dir = _fixture(tmp_path, fs_sysctls={**HARDENED_FS_SYSCTLS, name: value})
    result = _run(root, bin_dir)
    assert result.returncode == 1, result.stderr
    expected = HARDENED_FS_SYSCTLS[name].strip()
    assert f"fs.{name} must read {expected}" in result.stderr
    assert "1 finding(s)" in result.stderr


def test_gate_reports_every_missing_link_and_file_protection(tmp_path):
    root, bin_dir = _fixture(
        tmp_path, fs_sysctls=dict.fromkeys(HARDENED_FS_SYSCTLS, None)
    )
    result = _run(root, bin_dir)
    assert result.returncode == 1
    for name in HARDENED_FS_SYSCTLS:
        assert f"fs.{name} must read" in result.stderr, name
    assert "4 finding(s)" in result.stderr


# --- The managed kernel tokens and their enforcement ------------------

PAIR = "lockdown=integrity module.sig_enforce=1"
MANAGED_CMDLINE = CLEAN_CMDLINE.replace(" ro\n", f" ro {PAIR}\n")
# An owner-image (bring-your-own-VM) command line: the hardening tokens and no management_mode.
OWNER_CMDLINE = (
    f"root=/dev/mapper/verity-root verity.roothash={'b' * 64} fastboot {HARDENING} ro\n"
)
INTEGRITY = "none [integrity] confidentiality\n"


@pytest.mark.parametrize(
    "cmdline,lockdown,sig_enforce",
    [
        (MANAGED_CMDLINE, INTEGRITY, "Y\n"),
        (MANAGED_CMDLINE, "none integrity [confidentiality]\n", "Y\n"),
        # GPU images and owner images built without the switch carry neither key.
        (CLEAN_CMDLINE, "[none] integrity confidentiality\n", "N\n"),
        (CLEAN_CMDLINE, None, None),
        # An owner image built with chutes_owner_kernel_lockdown=true, and the same without it.
        (OWNER_CMDLINE.replace(" ro\n", f" ro {PAIR}\n"), INTEGRITY, "Y\n"),
        (OWNER_CMDLINE, None, None),
        # The grub rewrite's order (the pair before ro) is accepted too: keys are counted.
        (
            CLEAN_CMDLINE.replace(" ro\n", "").replace("\n", f" {PAIR} ro\n"),
            INTEGRITY,
            "Y\n",
        ),
    ],
    ids=[
        "managed-integrity",
        "managed-confidentiality",
        "gpu-no-keys",
        "gpu-no-keys-no-files",
        "owner-opted-in",
        "owner-default",
        "grub-order",
    ],
)
def test_gate_accepts_the_managed_tokens_only_where_they_are_enforced(
    tmp_path, cmdline, lockdown, sig_enforce
):
    root, bin_dir = _fixture(
        tmp_path, cmdline=cmdline, lockdown=lockdown, sig_enforce=sig_enforce
    )
    result = _run(root, bin_dir)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "cmdline,lockdown,sig_enforce,message",
    [
        (
            MANAGED_CMDLINE,
            "[none] integrity confidentiality\n",
            "Y\n",
            "lockdown is not in force",
        ),
        (MANAGED_CMDLINE, None, "Y\n", "lockdown is not in force"),
        (MANAGED_CMDLINE, INTEGRITY, "N\n", "module signatures are not enforced"),
        (MANAGED_CMDLINE, INTEGRITY, None, "module signatures are not enforced"),
        (
            MANAGED_CMDLINE.replace("lockdown=integrity", "lockdown=none"),
            INTEGRITY,
            "Y\n",
            "may carry lockdown= only as lockdown=integrity, once",
        ),
        (
            MANAGED_CMDLINE.replace(" ro ", " lockdown=integrity ro "),
            INTEGRITY,
            "Y\n",
            "may carry lockdown= only as lockdown=integrity, once",
        ),
        (
            MANAGED_CMDLINE.replace("\n", " module.sig_enforce=1\n"),
            INTEGRITY,
            "Y\n",
            "may carry module.sig_enforce= only as module.sig_enforce=1, once",
        ),
        (
            MANAGED_CMDLINE.replace("\n", " module.sig_enforce=0\n"),
            INTEGRITY,
            "Y\n",
            "may carry module.sig_enforce= only as module.sig_enforce=1, once",
        ),
    ],
    ids=[
        "lockdown-none",
        "lockdown-file-missing",
        "sig-enforce-N",
        "sig-enforce-file-missing",
        "lockdown-revalued",
        "lockdown-repeated",
        "sig-enforce-repeated",
        "sig-enforce-revalued",
    ],
)
def test_gate_fails_on_a_managed_token_that_is_not_exact_or_not_enforced(
    tmp_path, cmdline, lockdown, sig_enforce, message
):
    root, bin_dir = _fixture(
        tmp_path, cmdline=cmdline, lockdown=lockdown, sig_enforce=sig_enforce
    )
    result = _run(root, bin_dir)
    assert result.returncode == 1, result.stderr
    assert message in result.stderr


def test_gate_carries_the_managed_kernel_tokens_array():
    code = "\n".join(
        line
        for line in GATE.read_text().splitlines()
        if not line.lstrip().startswith("#")
    )
    assert 'MANAGED_KERNEL_TOKENS=("lockdown=integrity" "module.sig_enforce=1")' in code
    assert '"$ROOT/sys/kernel/security/lockdown"' in code
    assert '"$ROOT/sys/module/module/parameters/sig_enforce"' in code
