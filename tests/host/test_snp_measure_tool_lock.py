"""The SNP measure tool lock covers the code that computes the measurement.

pip's ``sev-snp-measure`` launcher has the same bytes for every version, so a console-script lock
also carries ``distribution_sha256`` (the installed distribution's version and files, checked
against its RECORD); a launcher-only lock is refused. The tests use a fake distribution in a venv.
"""

import base64
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / "guest-tools/scripts"
WHEEL_SHA256 = "a" * 64
MEASUREMENT = "AB" * 48
RERECORD = "snp-measure.py tool-lock --tool"

# pip's console script for sevsnpmeasure.cli:main, after its "#!<venv>/bin/python3" line.
ENTRY_POINT_BODY = (
    "# -*- coding: utf-8 -*-\n"
    "import re\n"
    "import sys\n"
    "from sevsnpmeasure.cli import main\n"
    "if __name__ == '__main__':\n"
    "    sys.argv[0] = re.sub(r'(-script\\.pyw|\\.exe)?$', '', sys.argv[0])\n"
    "    sys.exit(main())\n"
)
CLI = (
    "import sys\n"
    "def main():\n"
    "    if sys.argv[1:] == ['--version']:\n"
    "        print('sev-snp-measure 0.0.13')\n"
    "    else:\n"
    f"        print('{MEASUREMENT.lower()}')\n"
    "    return 0\n"
)


def _load():
    spec = importlib.util.spec_from_file_location(
        "snp_measure_tool_lock", SCRIPTS / "snp-measure.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


snp_measure = _load()


def _record_hash(payload: bytes) -> str:
    digest = hashlib.sha256(payload).digest()
    return "sha256=" + base64.urlsafe_b64encode(digest).rstrip(b"=").decode()


def _site(venv: Path) -> Path:
    (site,) = venv.glob("lib/python*/site-packages")
    return site


def _write_distribution(venv: Path, *, version="0.0.13", code=CLI, extra_rows=()):
    """The files a wheel install leaves: the package, its dist-info and a RECORD naming each file
    with its sha256, the launcher and a bytecode file (no hash) included."""

    site = _site(venv)
    for stale in site.glob("sev_snp_measure-*.dist-info"):
        for path in stale.iterdir():
            path.unlink()
        stale.rmdir()
    package = site / "sevsnpmeasure"
    package.mkdir(exist_ok=True)
    info = site / f"sev_snp_measure-{version}.dist-info"
    info.mkdir()
    files = {
        "sevsnpmeasure/__init__.py": b"",
        "sevsnpmeasure/cli.py": code.encode(),
        f"{info.name}/METADATA": (
            f"Metadata-Version: 2.1\nName: sev-snp-measure\nVersion: {version}\n"
        ).encode(),
        f"{info.name}/INSTALLER": b"pip\n",
    }
    rows = []
    for relative, payload in files.items():
        (site / relative).write_bytes(payload)
        rows.append(f"{relative},{_record_hash(payload)},{len(payload)}")
    launcher = venv / "bin/sev-snp-measure"
    rows.append(
        f"../../../bin/sev-snp-measure,{_record_hash(launcher.read_bytes())},"
        f"{launcher.stat().st_size}"
    )
    rows.append("sevsnpmeasure/__pycache__/cli.cpython-312.pyc,,")
    rows.append(f"{info.name}/RECORD,,")
    rows.extend(extra_rows)
    (info / "RECORD").write_text("".join(row + "\n" for row in rows))


def _install(tmp_path: Path, name="venv", *, shebang=None, **distribution) -> Path:
    """A venv without pip holding the fake distribution; returns its launcher."""

    venv = tmp_path / name
    subprocess.run(
        [sys.executable, "-m", "venv", "--without-pip", str(venv)], check=True
    )
    launcher = venv / "bin/sev-snp-measure"
    launcher.write_text((shebang or f"#!{venv}/bin/python3\n") + ENTRY_POINT_BODY)
    launcher.chmod(0o755)
    _write_distribution(venv, **distribution)
    return launcher


def _recorded_lock(launcher: Path, capsys) -> dict:
    assert (
        snp_measure.main(
            [
                "snp-measure.py",
                "tool-lock",
                "--tool",
                str(launcher),
                "--wheel-sha256",
                WHEEL_SHA256,
            ]
        )
        == 0
    )
    output = capsys.readouterr().out
    lock = json.loads(output)
    # Canonical JSON, the form of the committed locks.
    assert output == json.dumps(lock, separators=(",", ":"), sort_keys=True) + "\n"
    return lock


def _launcher_only_lock(launcher: Path) -> dict:
    """A launcher-only lock: the executable's digest and its version line."""
    return {
        "schema": "chutes.snp-measure-tool-lock.v1",
        "version": 1,
        "tool_version": "sev-snp-measure 0.0.13",
        "wheel_sha256": WHEEL_SHA256,
        "binary_sha256": hashlib.sha256(launcher.read_bytes()).hexdigest(),
    }


def _measure(tmp_path: Path, launcher: Path, lock: dict) -> str:
    path = tmp_path / "tool-lock.json"
    path.write_text(json.dumps(lock))
    return snp_measure.compute_measurement(
        ovmf="fixture",
        vcpus=1,
        vcpu_type="EPYC-v4",
        tool=str(launcher),
        tool_lock=str(path),
    )


def test_a_recorded_lock_names_the_installed_distribution_and_measures(
    tmp_path, capsys
):
    launcher = _install(tmp_path)
    lock = _recorded_lock(launcher, capsys)
    assert lock == {
        **_launcher_only_lock(launcher),
        "distribution_sha256": snp_measure.tool_distribution_sha256(launcher),
    }
    assert _measure(tmp_path, launcher, lock) == MEASUREMENT


@pytest.mark.parametrize(
    "other",
    [
        # Another build of the package: other code under the same version string.
        {"code": CLI + "PATCHED = True\n"},
        # Another version of the package whose --version line was left as it was.
        {"version": "0.0.14"},
    ],
    ids=["other-code", "other-version"],
)
def test_the_same_launcher_over_another_package_is_refused(tmp_path, capsys, other):
    """The launcher's bytes and the version line do not change, the installed package does. The
    lock value must differ, and the refusal says how to re-record."""

    launcher = _install(tmp_path)
    lock = _recorded_lock(launcher, capsys)
    before = launcher.read_bytes()
    _write_distribution(launcher.parents[1], **other)
    assert launcher.read_bytes() == before
    assert _launcher_only_lock(launcher)["binary_sha256"] == lock["binary_sha256"]
    with pytest.raises(RuntimeError) as refused:
        _measure(tmp_path, launcher, lock)
    message = str(refused.value)
    assert "distribution differs from the pinned tool" in message
    assert lock["distribution_sha256"] in message and RERECORD in message
    assert _recorded_lock(launcher, capsys)["distribution_sha256"] != (
        lock["distribution_sha256"]
    )


def test_a_launcher_only_lock_is_refused_with_the_way_to_re_record_it(tmp_path, capsys):
    """A launcher-only lock for a console script holds no distribution digest: it fails, naming
    the value and the command, and never passes on the launcher alone."""

    launcher = _install(tmp_path)
    with pytest.raises(RuntimeError) as refused:
        _measure(tmp_path, launcher, _launcher_only_lock(launcher))
    message = str(refused.value)
    assert "pins only the launcher" in message and RERECORD in message
    assert snp_measure.tool_distribution_sha256(launcher) in message
    assert (
        snp_measure.main(
            [
                "snp-measure.py",
                "--ovmf",
                "fixture",
                "--vcpus",
                "1",
                "--tool",
                str(launcher),
                "--tool-lock",
                str(tmp_path / "tool-lock.json"),
            ]
        )
        == 1
    )
    assert RERECORD in capsys.readouterr().err


def test_a_file_changed_after_installation_is_refused_and_never_recorded(
    tmp_path, capsys
):
    launcher = _install(tmp_path)
    lock = _recorded_lock(launcher, capsys)
    cli = _site(launcher.parents[1]) / "sevsnpmeasure/cli.py"
    cli.write_text(CLI + "EDITED = True\n")
    with pytest.raises(
        RuntimeError, match=r"sevsnpmeasure/cli\.py is not the one its distribution"
    ):
        _measure(tmp_path, launcher, lock)
    assert (
        snp_measure.main(
            [
                "snp-measure.py",
                "tool-lock",
                "--tool",
                str(launcher),
                "--wheel-sha256",
                WHEEL_SHA256,
            ]
        )
        == 1
    )
    captured = capsys.readouterr()
    assert captured.out == "" and "reinstall the pinned wheel" in captured.err


def test_the_digest_is_the_wheels_files_wherever_they_are_installed(tmp_path):
    first = _install(tmp_path, "first")
    second = _install(tmp_path, "second")
    assert first.read_bytes() != second.read_bytes()  # the #! line names the venv
    digest = snp_measure.tool_distribution_sha256(first)
    assert digest == snp_measure.tool_distribution_sha256(second)
    # The definition: version and each wheel file with the sha256 of its installed bytes; the
    # launcher, bytecode and the installer's own dist-info files are not part of it.
    files = {
        "sevsnpmeasure/__init__.py": b"",
        "sevsnpmeasure/cli.py": CLI.encode(),
        "sev_snp_measure-0.0.13.dist-info/METADATA": (
            b"Metadata-Version: 2.1\nName: sev-snp-measure\nVersion: 0.0.13\n"
        ),
    }
    canonical = json.dumps(
        {
            "name": "sev-snp-measure",
            "version": "0.0.13",
            "files": sorted(
                [path, hashlib.sha256(payload).hexdigest()]
                for path, payload in files.items()
            ),
        },
        separators=(",", ":"),
        sort_keys=True,
    )
    assert digest == hashlib.sha256(canonical.encode()).hexdigest()
    info = _site(second.parents[1]) / "sev_snp_measure-0.0.13.dist-info"
    (info / "INSTALLER").write_text("uv\n")
    (info / "direct_url.json").write_text("{}\n")
    with (info / "RECORD").open("a") as record:
        record.write(
            f"{info.name}/direct_url.json,{_record_hash(b'{}' + bytes([10]))},3\n"
        )
    assert snp_measure.tool_distribution_sha256(second) == digest


def test_the_launcher_form_for_a_long_interpreter_path_is_read(tmp_path, capsys):
    plain = _install(tmp_path, "plain")
    venv = tmp_path / "wrapped"
    wrapped = _install(
        tmp_path,
        "wrapped",
        shebang=f"#!/bin/sh\n'''exec' \"{venv}/bin/python3\" \"$0\" \"$@\"\n' '''\n",
    )
    lock = _recorded_lock(wrapped, capsys)
    assert lock["distribution_sha256"] == snp_measure.tool_distribution_sha256(plain)
    assert _measure(tmp_path, wrapped, lock) == MEASUREMENT


def test_a_console_script_without_its_distribution_is_refused(tmp_path):
    launcher = _install(tmp_path)
    info = _site(launcher.parents[1]) / "sev_snp_measure-0.0.13.dist-info"
    for path in info.iterdir():
        path.unlink()
    info.rmdir()
    with pytest.raises(RuntimeError, match="reports no installed sev-snp-measure"):
        _measure(tmp_path, launcher, _launcher_only_lock(launcher))


def test_an_executable_that_is_no_console_script_is_pinned_by_its_own_bytes(tmp_path):
    tool = tmp_path / "sev-snp-measure"
    tool.write_text(
        "#!/bin/bash\n"
        'if [ "$1" = --version ]; then echo "sev-snp-measure 0.0.13"; exit 0; fi\n'
        f"echo {MEASUREMENT.lower()}\n"
    )
    tool.chmod(0o755)
    assert snp_measure.tool_distribution_sha256(tool) is None
    lock = _launcher_only_lock(tool)
    assert _measure(tmp_path, tool, lock) == MEASUREMENT
    with pytest.raises(RuntimeError, match="is not a Python console script"):
        _measure(tmp_path, tool, {**lock, "distribution_sha256": "b" * 64})
    with pytest.raises(RuntimeError, match="digests are invalid"):
        _measure(tmp_path, tool, {**lock, "distribution_sha256": "not-declared"})


def test_the_launch_contract_takes_a_lock_with_the_distribution_digest(tmp_path):
    """snp-launch-contract.py reads the same lock: the distribution key is accepted, held to its form, and
    the contract's signed tool block is unchanged."""

    for name in ("vmlinuz", "initrd", "cmdline"):
        (tmp_path / name).write_text(f"{name}\n")
    lock = {
        "schema": "chutes.snp-measure-tool-lock.v1",
        "version": 1,
        "tool_version": "0.0.13",
        "wheel_sha256": "1" * 64,
        "binary_sha256": "2" * 64,
        "distribution_sha256": "3" * 64,
    }

    def run(document):
        path = tmp_path / "lock.json"
        path.write_text(json.dumps(document))
        output = tmp_path / "contract.json"
        output.unlink(missing_ok=True)
        arguments = {
            "--ovmf": REPO / "firmware/OVMF.amdsev.1g.fd",
            "--kernel": tmp_path / "vmlinuz",
            "--initrd": tmp_path / "initrd",
            "--cmdline": tmp_path / "cmdline",
            "--tool-lock": path,
            "--vcpu-type": "EPYC-v4",
            "--vmm-type": "QEMU",
            "--policy": 0x30000,
            "--role": "gpu",
            "--output": output,
        }
        result = subprocess.run(
            [
                sys.executable,
                str(SCRIPTS / "snp-launch-contract.py"),
                *(str(item) for pair in arguments.items() for item in pair),
            ],
            capture_output=True,
            text=True,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        )
        return result, output

    result, output = run(lock)
    assert result.returncode == 0, result.stderr
    assert json.loads(output.read_bytes())["tool"] == {
        "name": "sev-snp-measure",
        "version": "0.0.13",
        "wheel_sha256": "1" * 64,
        "binary_sha256": "2" * 64,
    }
    for bad in (
        {**lock, "distribution_sha256": "not-declared"},
        {**lock, "distribution_sha256": 3},
        {**lock, "other": "3" * 64},
    ):
        refused, output = run(bad)
        assert refused.returncode != 0
        assert "SNP exact tool lock is not declared" in refused.stderr
        assert not output.exists()
