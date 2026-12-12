"""runtime.env reads back through systemd exactly as it was validated.

``apply-config-volume.sh`` writes the validated values as ``VAR=value`` lines that systemd's
``EnvironmentFile=`` parser reads, not a line splitter (a backslash escapes, a leading quote opens a
span across lines; systemd.exec(5)), so every value the parser admits must round-trip.
``systemd_environment_file`` is a line-for-line port of systemd's ``parse_env_file_internal()``
(``src/basic/env-file.c``).
"""

import json
import string
import subprocess
from pathlib import Path

import pytest
from chutes_guest_common import config_volume as cv

_TREE = Path(__file__).resolve().parents[2]
_SCRIPT = (
    _TREE / "ansible/guest/roles/chutes-config-volume/files/apply-config-volume.sh"
)

_NEWLINE = "\n\r"
_WHITESPACE = " \t\n\r"
_COMMENTS = "#;"
_SHELL_NEED_ESCAPE = '"\\`$'


def systemd_environment_file(text: str) -> dict:
    """Port of systemd's EnvironmentFile= parse (env-file.c ``parse_env_file_internal`` with the
    ``load_env_file_push`` callback; later assignments of a key replace earlier ones).
    """

    pairs = []
    key: list = []
    value = None
    last_key_whitespace = None
    last_value_whitespace = None
    state = "PRE_KEY"

    def push():
        nonlocal key, value
        name = "".join(key)
        if last_key_whitespace is not None:
            name = name[:last_key_whitespace]
        pairs.append((name, "".join(value) if value is not None else ""))
        key, value = [], None

    def append(character):
        nonlocal value
        if value is None:
            value = []
        value.append(character)

    for character in text:
        if state == "PRE_KEY":
            if character in _COMMENTS:
                state = "COMMENT"
            elif character not in _WHITESPACE:
                state = "KEY"
                last_key_whitespace = None
                key.append(character)
        elif state == "KEY":
            if character in _NEWLINE:
                state = "PRE_KEY"
                key = []
            elif character == "=":
                state = "PRE_VALUE"
                last_value_whitespace = None
            else:
                if character not in _WHITESPACE:
                    last_key_whitespace = None
                elif last_key_whitespace is None:
                    last_key_whitespace = len(key)
                key.append(character)
        elif state == "PRE_VALUE":
            if character in _NEWLINE:
                state = "PRE_KEY"
                push()
            elif character == "'":
                state = "SINGLE_QUOTE_VALUE"
            elif character == '"':
                state = "DOUBLE_QUOTE_VALUE"
            elif character == "\\":
                state = "VALUE_ESCAPE"
            elif character not in _WHITESPACE:
                state = "VALUE"
                append(character)
        elif state == "VALUE":
            if character in _NEWLINE:
                state = "PRE_KEY"
                if last_value_whitespace is not None:
                    del value[last_value_whitespace:]
                push()
            elif character == "\\":
                state = "VALUE_ESCAPE"
                last_value_whitespace = None
            else:
                if character not in _WHITESPACE:
                    last_value_whitespace = None
                elif last_value_whitespace is None:
                    last_value_whitespace = len(value)
                append(character)
        elif state == "VALUE_ESCAPE":
            state = "VALUE"
            if character not in _NEWLINE:
                append(character)
            elif value is None:
                value = []
        elif state == "SINGLE_QUOTE_VALUE":
            if character == "'":
                state = "PRE_VALUE"
            else:
                append(character)
        elif state == "DOUBLE_QUOTE_VALUE":
            if character == '"':
                state = "PRE_VALUE"
            elif character == "\\":
                state = "DOUBLE_QUOTE_VALUE_ESCAPE"
            else:
                append(character)
        elif state == "DOUBLE_QUOTE_VALUE_ESCAPE":
            state = "DOUBLE_QUOTE_VALUE"
            if character in _SHELL_NEED_ESCAPE:
                append(character)
            elif character != "\n":
                append("\\")
                append(character)
            elif value is None:
                value = []
        elif state == "COMMENT":
            if character == "\\":
                state = "COMMENT_ESCAPE"
            elif character in _NEWLINE:
                state = "PRE_KEY"
        elif state == "COMMENT_ESCAPE":
            state = "PRE_KEY" if character in _NEWLINE else "COMMENT"
    if state in (
        "PRE_VALUE",
        "VALUE",
        "VALUE_ESCAPE",
        "SINGLE_QUOTE_VALUE",
        "DOUBLE_QUOTE_VALUE",
        "DOUBLE_QUOTE_VALUE_ESCAPE",
    ):
        if state == "VALUE" and last_value_whitespace is not None:
            del value[last_value_whitespace:]
        push()
    return dict(pairs)


def _line_view(text: str) -> dict:
    """What a line-by-line reader (the script's GPU presence ``grep``s) sees."""

    return dict(line.split("=", 1) for line in text.splitlines())


def _runtime(tmp_path, values):
    entries = []
    for name, value in values.items():
        (tmp_path / name).write_bytes(
            value if isinstance(value, bytes) else value.encode()
        )
        entries.append((name, name.upper().replace("-", "_")))
    return cv.runtime_env(tmp_path, entries)


# --- the hazard: what systemd makes of such lines written verbatim -------------------


def test_a_leading_quote_swallows_the_following_lines():
    written = (
        "CHUTES_COMPUTE_TYPE=gpu\n"
        "CHUTES_LAUNCH_RESERVATION='r1\n"
        "CHUTES_MANAGEMENT_MODE=platform\n"
        "CHUTES_SERVER_ID=srv'\n"
    )
    assert systemd_environment_file(written) == {
        "CHUTES_COMPUTE_TYPE": "gpu",
        "CHUTES_LAUNCH_RESERVATION": "r1\nCHUTES_MANAGEMENT_MODE=platform\nCHUTES_SERVER_ID=srv",
    }
    # ... while the line view (the GPU presence checks) finds every key.
    assert set(_line_view(written)) == {
        "CHUTES_COMPUTE_TYPE",
        "CHUTES_LAUNCH_RESERVATION",
        "CHUTES_MANAGEMENT_MODE",
        "CHUTES_SERVER_ID",
    }


def test_backslashes_are_escapes_and_a_trailing_one_joins_lines():
    endpoints = (
        '{"h\\u006fst": "203.0.113.7", "attest_port": 31003, "provision_port": 31004, '
        '"ssh_port": 2202, "wg_port": 31006}'
    )
    written = f"CHUTES_TEE_ENDPOINTS={endpoints}\nCHUTES_SERVER_ID=a\\\nCHUTES_X=b\n"
    parsed = systemd_environment_file(written)
    assert json.loads(endpoints)["host"] == "203.0.113.7"
    assert set(json.loads(parsed["CHUTES_TEE_ENDPOINTS"])) == {
        "hu006fst",
        "attest_port",
        "provision_port",
        "ssh_port",
        "wg_port",
    }
    assert parsed["CHUTES_SERVER_ID"] == "aCHUTES_X=b"
    assert "CHUTES_X" not in parsed


# --- such values are refused ---------------------------------------------------------------

_SYSTEMD_HOSTILE = {
    "leading-single-quote": {"chutes-launch-reservation": "'r1"},
    "leading-double-quote": {"chutes-launch-reservation": '"r1'},
    "only-a-quote": {"chutes-server-id": "'"},
    "interior-backslash": {"chutes-server-id": "a\\b"},
    "trailing-backslash": {"chutes-server-id": "srv\\"},
    "escaped-quote": {"chutes-server-id": "\\'x"},
    "json-unicode-escape": {
        "chutes-tee-endpoints": '{"h\\u006fst": "203.0.113.7", "attest_port": 31003, '
        '"provision_port": 31004, "ssh_port": 2202, "wg_port": 31006}'
    },
}


@pytest.mark.parametrize(
    "values", list(_SYSTEMD_HOSTILE.values()), ids=list(_SYSTEMD_HOSTILE)
)
def test_values_systemd_would_read_differently_are_refused(tmp_path, values):
    with pytest.raises(cv.ConfigVolumeError, match="EnvironmentFile") as refused:
        _runtime(tmp_path, values)
    assert refused.value.entry == next(iter(values))


@pytest.mark.parametrize(
    "value",
    ["srv'", 'a"b', '{"host": "a.example"}', "a'b'c", "x;y#z", "a=b", "$HOME", "`id`"],
    ids=[
        "trailing-quote",
        "interior-double-quote",
        "json-object",
        "interior-quotes",
        "comment-characters",
        "equals-sign",
        "dollar",
        "backtick",
    ],
)
def test_quotes_after_the_first_character_and_shell_characters_round_trip(
    tmp_path, value
):
    written = _runtime(tmp_path, {"chutes-server-id": value})
    assert systemd_environment_file(written) == {"CHUTES_SERVER_ID": value}


def test_every_admitted_single_character_value_round_trips(tmp_path):
    """Exhaustive over printable ASCII at the start, middle and end of a value: the parser refuses
    exactly a backslash anywhere, a leading quote and edge spaces; everything it admits reads back
    unchanged through systemd and through the line view."""

    refused = set()
    for character in string.printable:
        if not 0x20 <= ord(character) <= 0x7E:
            continue
        for template in ("{c}", "a{c}", "{c}a", "a{c}b"):
            value = template.format(c=character)
            entry = tmp_path / "chutes-server-id"
            entry.write_text(value)
            try:
                written = cv.runtime_env(
                    tmp_path, [("chutes-server-id", "CHUTES_SERVER_ID")]
                )
            except cv.ConfigVolumeError:
                refused.add(value)
                continue
            assert systemd_environment_file(written) == {
                "CHUTES_SERVER_ID": value
            }, value
            assert _line_view(written) == {"CHUTES_SERVER_ID": value}, value
    assert refused == {
        " ",
        "a ",
        " a",
        "\\",
        "a\\",
        "\\a",
        "a\\b",
        "'",
        "'a",
        '"',
        '"a',
    }


# The host launcher's honest multi-entry sets: a tap CPU guest with its reachability keys, and a
# GPU guest with base64 envelopes, lists and a repository.
_HONEST_SETS = {
    "cpu-tap": {
        "chutes-server-id": "9f0c6b3c-2f4c-4b8e-9d55-0a6f3c1e7b21",
        "chutes-compute-type": "cpu",
        "chutes-external-host": "203.0.113.7",
        "chutes-external-ports": "primary=31000,logging=31001,attestation=31002,storage=31007",
        "chutes-tee-endpoints": json.dumps(
            {
                "host": "203.0.113.7",
                "attest_port": 31003,
                "provision_port": 31004,
                "ssh_port": 2202,
                "wg_port": 31006,
            }
        ),
        "chutes-launch-reservation": "eyJhbGciOiJFUzI1NiJ9.eyJhIjoxfQ.c2lnbmF0dXJl",
        "chutes-reservation-id": "5d1f6c1e-3a49-4f2e-a7f1-0c9e8f7a6b5d",
        "chutes-reservation-sha256": "ab" * 32,
        "chutes-process-incarnation": "0123456789abcdef0123456789abcdef",
        "chutes-running-image-version": "1.14.0",
    },
    "gpu-platform": {
        "chutes-server-id": "srv-1",
        "chutes-compute-type": "gpu",
        "chutes-management-mode": "platform",
        "chutes-launch-reservation": "r1",
        "chutes-assigned-gpu-bdfs": "0000:17:00.0,0000:3d:00.0",
        "chutes-gpu-signed-claims-envelope-b64": "eyJhIjoxfQ==" * 64,
        "chutes-gpu-container-repository": "registry.example/chutes/model",
        "chutes-miner-hourly-cost": "1.25",
        "chutes-gpu-machine-type": "pc-q35-10.1",
    },
}


@pytest.mark.parametrize("values", list(_HONEST_SETS.values()), ids=list(_HONEST_SETS))
def test_honest_multi_entry_sets_read_back_identically(tmp_path, values):
    written = _runtime(tmp_path, values)
    expected = {name.upper().replace("-", "_"): value for name, value in values.items()}
    assert systemd_environment_file(written) == expected
    assert _line_view(written) == expected


def _gpu_presence_block() -> str:
    script = _SCRIPT.read_text()
    start = script.index('if [ -f "$GPU_ARTIFACT" ]; then\n    for required in')
    end = script.index("\nfi\n", start) + len("\nfi\n")
    return script[start:end]


@pytest.mark.parametrize(
    "drop,expected_ok",
    [(None, True), ("chutes-management-mode", False), ("chutes-server-id", False)],
    ids=["complete", "no-management-mode", "no-server-id"],
)
def test_the_gpu_presence_checks_see_what_systemd_sees(tmp_path, drop, expected_ok):
    """The script's GPU fail-closed block, run on the parser's own output, decides exactly as the
    environment systemd parses from that file would (the GPU branch keys on a fixed marker path, so
    the block is run on its own with the marker and the file in tmp_path)."""

    values = dict(_HONEST_SETS["gpu-platform"])
    if drop is not None:
        values.pop(drop)
    volume = tmp_path / "volume"
    volume.mkdir()
    written = _runtime(volume, values)
    runtime_env = tmp_path / "runtime.env"
    runtime_env.write_text(written)
    marker = tmp_path / "artifact-source.json"
    marker.write_text("{}")
    proc = subprocess.run(
        [
            "bash",
            "-c",
            'set -eu\nlog() { echo "config-volume: $*" >&2; }\n'
            f'GPU_ARTIFACT="{marker}"\nRT="{runtime_env}"\n' + _gpu_presence_block(),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    parsed = systemd_environment_file(written)
    systemd_ok = (
        all(
            parsed.get(key)
            for key in (
                "CHUTES_SERVER_ID",
                "CHUTES_LAUNCH_RESERVATION",
                "CHUTES_COMPUTE_TYPE",
                "CHUTES_MANAGEMENT_MODE",
            )
        )
        and parsed["CHUTES_COMPUTE_TYPE"] == "gpu"
        and parsed["CHUTES_MANAGEMENT_MODE"] in {"platform", "miner"}
    )
    assert (proc.returncode == 0) is expected_ok is systemd_ok, proc.stderr
