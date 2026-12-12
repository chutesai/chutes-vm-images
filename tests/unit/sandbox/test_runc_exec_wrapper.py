"""The sandbox-node role's runc exec-identity wrapper, ``files/runc-exec``, registered in
containers.conf as the runtime ``runc``.

For conmon's ``exec --pid-file <session>/exec_pid`` of a call that carries an exec token
(``--chutes-exec=<token>``, from sandboxd's ``--runtime-flag=chutes-exec=<token>``), it writes the
token to ``exec_pid.token`` and runs runc without the flag; every call without a token passes through
unchanged; a malformed or repeated token, or one on an exec without that pid file, refuses the call
(exit 125, runc never runs). The role installs it on every image it builds (the OpenShell variant
included), and its paths are sandboxd's. Function-based tests.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest
import yaml
from chutes_sandbox_common import sandbox_session as ss
from chutes_sandboxd import oci_runtime

REPO = Path(__file__).resolve().parents[3]
ROLE = REPO / "ansible/guest/roles/sandbox-node"
FILES = ROLE / "files"
TOKEN = "0123456789abcdef0123456789abcdef"


def _wrapper(tmp_path) -> tuple[Path, Path]:
    """The wrapper with its runc replaced by a recorder (one argument per line)."""
    recorder = tmp_path / "runc"
    log = tmp_path / "argv.log"
    recorder.write_text(f'#!/bin/sh\nprintf "%s\\n" "$@" > {log}\n')
    recorder.chmod(0o755)
    wrapper = tmp_path / "runc-exec"
    text = (FILES / "runc-exec").read_text("utf-8")
    assert text.count("runc=/usr/bin/runc\n") == 1
    wrapper.write_text(text.replace("runc=/usr/bin/runc\n", f"runc={recorder}\n"))
    wrapper.chmod(0o755)
    return wrapper, log


def _run(wrapper: Path, *argv: str) -> subprocess.CompletedProcess:
    bash = shutil.which("bash")
    assert bash
    return subprocess.run(
        [bash, str(wrapper), *argv], capture_output=True, timeout=30, env={}
    )


def _conmon_exec(pid_args: list[str], token_args: list[str]) -> list[str]:
    """The runtime argv conmon runs for a podman exec (podman 5.7.0, conmon 2.1.13: the runtime
    args, ``--log-format=json --log <oci-log>``, then the subcommand)."""
    return [
        *token_args,
        "--log-format=json",
        "--log",
        "/s/userdata/sess/oci-log",
        "exec",
        *pid_args,
        "--process",
        "/s/userdata/sess/exec-process-1",
        "--detach",
        "cid",
    ]


@pytest.mark.parametrize("form", ["split", "joined"])
def test_a_bound_exec_records_its_token_beside_runcs_pid_file(tmp_path, form):
    wrapper, log = _wrapper(tmp_path)
    session = tmp_path / "sess"
    session.mkdir()
    pid = str(session / "exec_pid")
    pid_args = ["--pid-file", pid] if form == "split" else [f"--pid-file={pid}"]
    result = _run(wrapper, *_conmon_exec(pid_args, [f"--chutes-exec={TOKEN}"]))
    assert result.returncode == 0, result.stderr
    assert (session / "exec_pid.token").read_bytes() == TOKEN.encode()
    assert log.read_text().splitlines() == _conmon_exec(pid_args, [])
    assert not (session / "exec_pid").exists()  # runc writes it, never the wrapper


@pytest.mark.parametrize(
    "argv",
    [
        ["--log-format=json", "create", "--bundle", "/b", "--pid-file", "/p", "cid"],
        ["start", "cid"],
        ["kill", "cid", "9"],
        ["delete", "--force", "cid"],
        _conmon_exec(["--pid-file", "/s/userdata/sess/exec_pid"], []),
        ["--version"],
        ["features"],
    ],
)
def test_every_call_without_a_token_passes_through_unchanged(tmp_path, argv):
    wrapper, log = _wrapper(tmp_path)
    result = _run(wrapper, *argv)
    assert result.returncode == 0, result.stderr
    assert log.read_text().splitlines() == argv
    assert not list(tmp_path.rglob("*.token"))


def test_a_token_on_another_call_is_dropped_and_nothing_written(tmp_path):
    wrapper, log = _wrapper(tmp_path)
    argv = ["--log-format=json", "--log", "/o", "kill", "cid", "9"]
    result = _run(wrapper, f"--chutes-exec={TOKEN}", *argv)
    assert result.returncode == 0, result.stderr
    assert log.read_text().splitlines() == argv
    assert not list(tmp_path.rglob("*.token"))


def test_a_log_path_named_like_a_subcommand_is_not_the_subcommand(tmp_path):
    wrapper, log = _wrapper(tmp_path)
    argv = ["--log", "exec", "kill", "cid", "9"]
    result = _run(wrapper, f"--chutes-exec={TOKEN}", *argv)
    assert result.returncode == 0, result.stderr
    assert (
        log.read_text().splitlines() == argv
    )  # the call is kill, not exec: token dropped
    assert not list(tmp_path.rglob("*.token"))


def test_a_root_directory_before_exec_is_a_flag_value_not_the_subcommand(tmp_path):
    """``--root <dir>`` (a valued global flag) before the subcommand."""
    wrapper, log = _wrapper(tmp_path)
    session = tmp_path / "sess"
    session.mkdir()
    pid = str(session / "exec_pid")
    argv = ["--root", "/run/runc", *_conmon_exec(["--pid-file", pid], [])]
    result = _run(wrapper, f"--chutes-exec={TOKEN}", *argv)
    assert result.returncode == 0, result.stderr
    assert (session / "exec_pid.token").read_bytes() == TOKEN.encode()
    assert log.read_text().splitlines() == argv


@pytest.mark.parametrize(
    "argv",
    [
        # an unknown valued global flag hides the subcommand
        ["--some-new-flag", "value", "exec", "--pid-file", "{pid}", "cid"],
        # a value the wrapper cannot place
        ["/run/runc", "exec", "--pid-file", "{pid}", "cid"],
        # The allow-list alone (no pid file at all)
        ["--some-new-flag", "value", "kill", "cid", "9"],
        # an exec session's pid file on another subcommand
        ["kill", "--pid-file", "{pid}", "cid", "9"],
        ["run", "--pid-file={pid}", "cid"],
    ],
)
def test_a_token_call_whose_exec_cannot_be_identified_is_refused(tmp_path, argv):
    """With a token, the wrapper fails closed when the runc subcommand is not one of runc's, or an
    exec session's pid file comes on another subcommand; runc never runs.
    """
    wrapper, log = _wrapper(tmp_path)
    session = tmp_path / "sess"
    session.mkdir()
    pid = str(session / "exec_pid")
    argv = [argument.replace("{pid}", pid) for argument in argv]
    result = _run(wrapper, f"--chutes-exec={TOKEN}", *argv)
    assert result.returncode == 125 and b"refused" in result.stderr
    assert not log.exists() and not (session / "exec_pid.token").exists()
    # without a token the same call passes through unchanged (not sandboxd's)
    assert _run(wrapper, *argv).returncode == 0
    assert log.read_text().splitlines() == argv


@pytest.mark.parametrize(
    "token_args",
    [
        ["--chutes-exec="],
        ["--chutes-exec=0123"],
        [f"--chutes-exec={TOKEN.upper()}"],
        [f"--chutes-exec={TOKEN}0"],
        [f"--chutes-exec={TOKEN}", f"--chutes-exec={TOKEN}"],
        [f"--chutes-exec={TOKEN} x"],
    ],
)
def test_a_malformed_or_repeated_token_refuses_the_call(tmp_path, token_args):
    wrapper, log = _wrapper(tmp_path)
    session = tmp_path / "sess"
    session.mkdir()
    result = _run(
        wrapper, *_conmon_exec(["--pid-file", str(session / "exec_pid")], token_args)
    )
    assert result.returncode == 125 and b"refused" in result.stderr
    assert not log.exists() and not (session / "exec_pid.token").exists()


@pytest.mark.parametrize(
    "pid_args",
    [
        [],
        ["--pid-file"],
        ["--pid-file", "/x/pidfile"],
        ["--pid-file=/x/exec_pid.other"],
    ],
)
def test_a_bound_exec_without_the_exec_pid_file_is_refused(tmp_path, pid_args):
    wrapper, log = _wrapper(tmp_path)
    result = _run(wrapper, *_conmon_exec(pid_args, [f"--chutes-exec={TOKEN}"]))
    assert result.returncode == 125 and b"refused" in result.stderr
    assert not log.exists()


def test_an_existing_record_or_one_that_cannot_be_written_refuses_the_exec(tmp_path):
    wrapper, log = _wrapper(tmp_path)
    session = tmp_path / "sess"
    session.mkdir()
    (session / "exec_pid.token").write_text("x")
    argv = _conmon_exec(
        ["--pid-file", str(session / "exec_pid")], [f"--chutes-exec={TOKEN}"]
    )
    result = _run(wrapper, *argv)
    assert result.returncode == 125 and not log.exists()
    assert (session / "exec_pid.token").read_text() == "x"  # never overwritten
    (session / "exec_pid.token").unlink()
    os.symlink(tmp_path / "target", session / "exec_pid.token")  # a dangling link
    assert _run(wrapper, *argv).returncode == 125 and not log.exists()
    assert not (tmp_path / "target").exists()
    missing = _conmon_exec(
        ["--pid-file", str(tmp_path / "gone" / "exec_pid")], [f"--chutes-exec={TOKEN}"]
    )
    assert _run(wrapper, *missing).returncode == 125 and not log.exists()


def test_the_wrapper_is_bash_text_that_reads_no_environment_and_logs_nothing():
    text = (FILES / "runc-exec").read_text("utf-8")
    assert text.startswith("#!/bin/bash\n")
    body = text.split("set -u", 1)[1]
    for word in (
        "tee ",
        ">>",
        "logger",
        "/var/tmp",
        "echo ",
        "$HOME",
        "${HOME",
        "env ",
    ):
        assert word not in body
    # the only file it writes is the token record, created new (noclobber)
    assert body.count('> "$pid_file.token"') == 1 and "set -o noclobber" in body
    assert f"runc={oci_runtime.RUNC_PATH}\n" in body


# the role --------------------------------------------------------------------------------------------


def test_containers_conf_registers_both_wrappers():
    document = tomllib.loads((FILES / "containers.conf").read_text("utf-8"))
    assert document["engine"]["runtimes"] == {
        "runsc": [ss.GVISOR_EXEC_WRAPPER_PATH],
        "runc": [oci_runtime.RUNC_EXEC_WRAPPER_PATH],
    }
    assert "runtime" not in document["engine"]  # runc stays the default runtime


def test_the_role_installs_the_wrapper_on_every_image_before_anything_runs_a_container():
    defaults = yaml.safe_load((ROLE / "defaults/main.yml").read_text("utf-8"))
    assert defaults["sandbox_runc_exec_wrapper"] == oci_runtime.RUNC_EXEC_WRAPPER_PATH
    tasks = yaml.safe_load((ROLE / "tasks/main.yml").read_text("utf-8"))
    names = [task.get("name") for task in tasks]
    install = names.index(
        "Install the runc exec-identity wrapper podman runs as runtime runc"
    )
    task = tasks[install]
    assert task["ansible.builtin.copy"] == {
        "src": "runc-exec",
        "dest": "{{ sandbox_runc_exec_wrapper }}",
        "owner": "root",
        "group": "root",
        "mode": "0755",
    }
    assert (
        "when" not in task
    )  # every image: the OpenShell variant's grader runs on runc too
    directory = tasks[names.index("Create the runc exec-identity wrapper's directory")]
    assert (
        directory["ansible.builtin.file"]["path"]
        == "{{ sandbox_runc_exec_wrapper | dirname }}"
    )
    conf = names.index(
        "Install the constant container files, the client certificate and the table"
    )
    assert conf < install < names.index("Install the gVisor runtime")
    assert install < names.index("Install the OpenShell variant")
    assert install < names.index(
        "Measure the image's lower-layer mode with its own podman"
    )
