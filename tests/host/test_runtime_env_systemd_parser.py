"""The unit tests' port of systemd's ``parse_env_file_internal()`` agrees with real systemd.

The real parser runs read-only through the user environment generator
(``30-systemd-environment-d-generator``) over ``$XDG_CONFIG_HOME/environment.d``. That path also
expands ``$`` references and ignores empty values; no probe value has either. A missing generator
fails the test.
"""

import os
import subprocess

import pytest
from chutes_guest_common import config_volume as cv
from test_runtime_env_systemd_grammar import systemd_environment_file

_GENERATOR = (
    "/usr/lib/systemd/user-environment-generators/30-systemd-environment-d-generator"
)

_PROBES = [
    # A single-quoted span across lines, and its double-quoted twin.
    "PROBE_A='v1\nPROBE_B=x\nPROBE_C=srv'\n",
    'PROBE_A="v1\nPROBE_B=x\nPROBE_C=srv"\n',
    # Backslashes: an escaped character, a JSON \\u escape, a trailing continuation, a doubled one.
    'PROBE_D={"h\\u006fst": "x"}\n',
    "PROBE_E=a\\\nPROBE_F=b\n",
    "PROBE_G=a\\\\b\n",
    "PROBE_H=\\'x\n",
    # Quotes after the first character, JSON, shell and comment characters stay literal.
    'PROBE_I=a"b\nPROBE_J=srv\'\nPROBE_K={"host": "a.example", "port": 1}\n',
    "PROBE_L=x # not a comment\n# comment\n;also\nPROBE_M=a=b=c\n",
    "PROBE_N=`id`;x|y&z\n",
    # Quoted spans and what follows them.
    'PROBE_O="q"z\n',
    "PROBE_P='a'b'c'\n",
    'PROBE_Q="a\\"b\\\\c\\x"\n',
    "PROBE_R='a\\b'\n",
    "PROBE_S='open",
    'PROBE_T="a\\\nb"\n',
    # Whitespace, carriage return, tab, a missing final newline, an escaped comment line.
    "  PROBE_U  =  v  \n",
    "PROBE_V=x\rPROBE_W=y\n",
    "PROBE_X=a\tb\n",
    "PROBE_Y=last-without-newline",
    "# c \\\nPROBE_Z=after-an-escaped-comment\n",
]


def _decode(stdout: str) -> dict:
    """Undo shell_maybe_quote(): a value needing quotes is printed in double quotes with
    backslash escapes (C escapes for control characters)."""

    simple = {
        "a": "\a",
        "b": "\b",
        "f": "\f",
        "n": "\n",
        "r": "\r",
        "t": "\t",
        "v": "\v",
    }
    environment = {}
    for line in stdout.split("\n"):
        if not line:
            continue
        key, _, value = line.partition("=")
        if len(value) >= 2 and value[0] == value[-1] == '"':
            body, out, index = value[1:-1], [], 0
            while index < len(body):
                character = body[index]
                if character != "\\":
                    out.append(character)
                    index += 1
                elif body[index + 1] in simple:
                    out.append(simple[body[index + 1]])
                    index += 2
                elif body[index + 1] in "01234567":
                    out.append(chr(int(body[index + 1 : index + 4], 8)))
                    index += 4
                else:
                    out.append(body[index + 1])
                    index += 2
            value = "".join(out)
        environment[key] = value
    return environment


def _real_systemd(tmp_path, text: str, prefix: str) -> dict:
    if not os.access(_GENERATOR, os.X_OK):
        pytest.fail(
            f"systemd's environment generator is a mandatory prerequisite of this test: {_GENERATOR}"
        )
    directory = tmp_path / "xdg/environment.d"
    directory.mkdir(parents=True, exist_ok=True)
    for stale in directory.iterdir():
        stale.unlink()
    (directory / "10-probe.conf").write_text(text)
    proc = subprocess.run(
        [_GENERATOR],
        env={
            "HOME": str(tmp_path),
            "XDG_CONFIG_HOME": str(tmp_path / "xdg"),
            "PATH": "/usr/bin:/bin",
        },
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    return {k: v for k, v in _decode(proc.stdout).items() if k.startswith(prefix)}


@pytest.mark.parametrize(
    "probe", _PROBES, ids=[f"probe-{n}" for n in range(len(_PROBES))]
)
def test_the_port_parses_like_real_systemd(tmp_path, probe):
    port = {
        k: v
        for k, v in systemd_environment_file(probe).items()
        if k.startswith("PROBE_")
    }
    assert port == _real_systemd(tmp_path, probe, "PROBE_")


def test_the_parsers_output_reads_back_unchanged_through_real_systemd(tmp_path):
    """A multi-entry runtime.env written by the parser, through the real systemd parser."""

    values = {
        "chutes-server-id": "srv'",
        "chutes-compute-type": "gpu",
        "chutes-management-mode": "platform",
        "chutes-launch-reservation": "res-1",
        "chutes-tee-endpoints": '{"host": "203.0.113.7", "attest_port": 31003, '
        '"provision_port": 31004, "ssh_port": 2202, "wg_port": 31006}',
        "chutes-gpu-container-repository": "registry.example/a b#c;d",
        "chutes-gpu-signed-claims-envelope-b64": "eyJhIjoxfQ==" * 8,
    }
    volume = tmp_path / "volume"
    volume.mkdir()
    entries = []
    for name, value in values.items():
        (volume / name).write_text(value)
        entries.append((name, name.upper().replace("-", "_")))
    written = cv.runtime_env(volume, entries)
    expected = {name.upper().replace("-", "_"): value for name, value in values.items()}
    assert _real_systemd(tmp_path, written, "CHUTES_") == expected
    assert systemd_environment_file(written) == expected
