"""The CPU SEV-SNP firmware pin (the ``cpu`` variant of the ``amd-sev-checked`` recipe) is declared
by the build step; every reader refuses an undeclared pin by name before its digest comparison,
and the declared pin is verified against the committed file in place.
"""

from __future__ import annotations

import dataclasses
import hashlib
import inspect
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from chutes.host import setup as host_setup
from chutes.host.profiles import OvmfFirmware, Ubuntu2604SnpProfile
from jinja2 import Environment, StrictUndefined

ROOT = Path(__file__).resolve().parents[2]
FIRMWARE = ROOT / "firmware"
SCRIPTS = ROOT / "guest-tools/scripts"
PLAYBOOK = ROOT / "ansible/guest/playbooks/cpu-tee-vm.yml"
NOT_DECLARED = "not-declared"
CPU_PIN_REFUSAL = r"firmware/OVMF\.amdsev\.fd\.sha256 is not-declared"
# The two checked variants the build step declared.
CPU_FIRMWARE_SHA256 = "5ad8f261368a1f85110e2ce67d56b2a03962963c7c10d23dcabc8cd05a7aca55"
GPU_FIRMWARE_SHA256 = "9788c5933fdc7d9881ab13f66d7ee8aa1a1f0773ea1003553fd62971e6cfbc60"
PLAYBOOK_TASK = "Verify SNP firmware digest against the shared committed pin"


def _forbidden(*args, **kwargs):
    raise AssertionError("an undeclared pin refuses before any command runs")


def _undeclared_firmware_dir(tmp_path: Path) -> Path:
    """A synthetic firmware/ whose CPU pin is ``not-declared`` beside the committed GPU pin."""

    firmware = tmp_path / "firmware"
    firmware.mkdir(parents=True)
    (firmware / "OVMF.amdsev.fd.sha256").write_text(NOT_DECLARED + "\n")
    (firmware / "OVMF.amdsev.1g.fd.sha256").write_bytes(
        (FIRMWARE / "OVMF.amdsev.1g.fd.sha256").read_bytes()
    )
    return firmware


def test_the_committed_cpu_pin_is_declared_and_the_firmware_tracked():
    # The build step declared the pin from two equal build records and committed the checked
    # cpu variant at the launcher's path: a tracked file equal to its pin.
    pin = (FIRMWARE / "OVMF.amdsev.fd.sha256").read_text()
    assert pin == CPU_FIRMWARE_SHA256 + "\n"
    data = (FIRMWARE / "OVMF.amdsev.fd").read_bytes()
    assert len(data) == 4194304
    assert hashlib.sha256(data).hexdigest() == CPU_FIRMWARE_SHA256
    lock = json.loads(
        (FIRMWARE / "reproduction-lock.amdsev-checked-cpu.json").read_bytes()
    )
    assert lock["status"] == "declared"
    assert lock["expected_sha256"] == CPU_FIRMWARE_SHA256
    # Tracked by the repository that holds firmware/ (this one, or the chutes-guest-boot
    # submodule firmware/ links into).
    firmware = (FIRMWARE / "OVMF.amdsev.fd").resolve()
    holder = Path(
        subprocess.run(
            ["git", "-C", str(firmware.parent), "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    ).resolve()
    relative = firmware.relative_to(holder).as_posix()
    tracked = subprocess.run(
        ["git", "-C", str(holder), "ls-files", relative],
        capture_output=True,
        text=True,
    )
    assert tracked.stdout == f"{relative}\n"
    ignored = subprocess.run(
        ["git", "-C", str(holder), "check-ignore", "-q", relative],
        check=False,
    )
    assert ignored.returncode == 1


def test_host_setup_refuses_the_undeclared_pin_by_name(monkeypatch):
    monkeypatch.setattr(host_setup, "_run", _forbidden)
    monkeypatch.setattr(host_setup.subprocess, "run", _forbidden)
    with pytest.raises(RuntimeError, match=CPU_PIN_REFUSAL):
        host_setup._install_ovmf_amdsev(OvmfFirmware(fd_sha256=NOT_DECLARED))
    # The committed, declared pin verifies the committed firmware in place (nothing runs).
    assert host_setup._install_ovmf_amdsev(Ubuntu2604SnpProfile().ovmf) == str(
        FIRMWARE / "OVMF.amdsev.fd"
    )


def test_the_gpu_l0_pin_reader_refuses_the_undeclared_pin_by_name(
    tmp_path, monkeypatch
):
    # The committed pins: both declared.
    assert host_setup._pinned_firmware_digest("OVMF.amdsev.fd") == CPU_FIRMWARE_SHA256
    assert (
        host_setup._pinned_firmware_digest("OVMF.amdsev.1g.fd") == GPU_FIRMWARE_SHA256
    )
    firmware = _undeclared_firmware_dir(tmp_path)
    monkeypatch.setattr(host_setup, "_snp_firmware_dir", lambda: str(firmware))
    with pytest.raises(RuntimeError, match=CPU_PIN_REFUSAL):
        host_setup._pinned_firmware_digest("OVMF.amdsev.fd")
    # The declared GPU pin reads.
    assert (
        host_setup._pinned_firmware_digest("OVMF.amdsev.1g.fd") == GPU_FIRMWARE_SHA256
    )


def _launch_contract(
    tmp_path: Path, ovmf: Path, *, script: Path = SCRIPTS / "snp-launch-contract.py"
) -> tuple[subprocess.CompletedProcess, Path]:
    for name in ("vmlinuz", "initrd", "cmdline"):
        (tmp_path / name).write_text(f"{name}\n")
    lock = tmp_path / "lock.json"
    lock.write_text(
        json.dumps(
            {
                "schema": "chutes.snp-measure-tool-lock.v1",
                "version": 1,
                "tool_version": "0.0.11",
                "wheel_sha256": "a" * 64,
                "binary_sha256": "b" * 64,
            }
        )
    )
    output = tmp_path / "contract.json"
    argv = [
        sys.executable,
        str(script),
        "--ovmf",
        str(ovmf),
    ]
    for name, value in (
        ("--kernel", tmp_path / "vmlinuz"),
        ("--initrd", tmp_path / "initrd"),
        ("--cmdline", tmp_path / "cmdline"),
        ("--tool-lock", lock),
        ("--vcpu-type", "EPYC-v4"),
        ("--vmm-type", "QEMU"),
        ("--policy", "196608"),
        ("--output", output),
    ):
        argv += [name, str(value)]
    result = subprocess.run(
        argv,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )
    return result, output


def test_the_launch_contract_refuses_the_undeclared_pin_by_name(tmp_path):
    firmware = tmp_path / "OVMF.amdsev.fd"
    firmware.write_bytes(b"any firmware bytes")
    # The script reads the pin of its own tree: a synthetic tree carries byte copies of the
    # script and its import beside a not-declared CPU pin.
    tree = tmp_path / "tree"
    _undeclared_firmware_dir(tree)
    scripts = tree / "guest-tools/scripts"
    scripts.mkdir(parents=True)
    for name in ("snp-launch-contract.py", "reproduction_contract.py"):
        (scripts / name).write_bytes((SCRIPTS / name).read_bytes())
    refused_dir = tmp_path / "refused"
    refused_dir.mkdir()
    result, output = _launch_contract(
        refused_dir, firmware, script=scripts / "snp-launch-contract.py"
    )
    assert result.returncode != 0
    assert re.search(CPU_PIN_REFUSAL, result.stderr), result.stderr
    # Named before the digest comparison; no contract is written.
    assert "does not match committed expected digest" not in result.stderr
    assert not output.exists()
    # The committed tree's declared pin: other bytes refuse by digest, the committed checked
    # firmware gets its contract.
    differs_dir = tmp_path / "differs"
    differs_dir.mkdir()
    differs, differs_output = _launch_contract(differs_dir, firmware)
    assert differs.returncode != 0
    assert "does not match committed expected digest" in differs.stderr
    assert not differs_output.exists()
    committed_dir = tmp_path / "committed"
    committed_dir.mkdir()
    written, written_output = _launch_contract(
        committed_dir, FIRMWARE / "OVMF.amdsev.fd"
    )
    assert written.returncode == 0, written.stderr
    contract = json.loads(written_output.read_bytes())
    assert contract["firmware_sha256"] == CPU_FIRMWARE_SHA256


def _playbook_task(name: str) -> dict:
    for play in yaml.safe_load(PLAYBOOK.read_text()):
        for task in play.get("tasks", []):
            if task.get("name") == name:
                return task
    raise AssertionError(f"no playbook task {name!r}")


def _render_check(repo_root: Path, snp_ovmf_path: Path) -> str:
    environment = Environment(undefined=StrictUndefined)
    environment.filters["quote"] = lambda value: shlex.quote(str(value))
    environment.globals["lookup"] = lambda kind, path: (
        Path(path).read_text() if kind == "file" else _forbidden()
    )
    shell = _playbook_task(PLAYBOOK_TASK)["ansible.builtin.shell"]
    return environment.from_string(shell).render(
        repo_root=str(repo_root), snp_ovmf_path=str(snp_ovmf_path)
    )


def _run_check(script: str) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True)


def test_the_playbook_check_refuses_the_undeclared_pin_by_name(tmp_path):
    firmware = tmp_path / "OVMF.amdsev.fd"
    firmware.write_bytes(b"any firmware bytes")
    undeclared = tmp_path / "undeclared"
    _undeclared_firmware_dir(undeclared)
    refused = _run_check(_render_check(undeclared, firmware))
    assert refused.returncode == 1
    assert re.search(CPU_PIN_REFUSAL, refused.stderr), refused.stderr
    assert "SNP firmware digest differs" not in refused.stderr
    # The committed tree's declared pin admits the committed checked firmware only.
    assert _run_check(_render_check(ROOT, FIRMWARE / "OVMF.amdsev.fd")).returncode == 0
    other = _run_check(_render_check(ROOT, firmware))
    assert other.returncode == 1 and "SNP firmware digest differs" in other.stderr
    # With a declared pin the same file passes or differs by digest.
    synthetic = tmp_path / "repo"
    (synthetic / "firmware").mkdir(parents=True)
    pin = synthetic / "firmware/OVMF.amdsev.fd.sha256"
    pin.write_text(hashlib.sha256(firmware.read_bytes()).hexdigest() + "\n")
    assert _run_check(_render_check(synthetic, firmware)).returncode == 0
    pin.write_text("0" * 64 + "\n")
    differs = _run_check(_render_check(synthetic, firmware))
    assert differs.returncode == 1 and "SNP firmware digest differs" in differs.stderr


def test_the_profile_stays_lazy_and_names_the_committed_firmware():
    ovmf = Ubuntu2604SnpProfile().ovmf  # refuses nothing on access
    # The pin as read: declared by the build step.
    assert ovmf == OvmfFirmware(
        fd_sha256=CPU_FIRMWARE_SHA256, filename="OVMF.amdsev.fd"
    )
    assert ovmf.fd_sha256 == (FIRMWARE / "OVMF.amdsev.fd.sha256").read_text().strip()
    # The firmware's placement names no deb URL or package member.
    assert {field.name for field in dataclasses.fields(OvmfFirmware)} == {
        "fd_sha256",
        "filename",
    }
    installer = inspect.getsource(host_setup._install_ovmf_amdsev)
    for fetch in ("curl", "dpkg-deb", "http://", "https://", ".deb", "copy"):
        assert fetch not in installer, fetch


def test_a_declared_pin_is_verified_in_place(tmp_path, monkeypatch):
    firmware_dir = tmp_path / "firmware"
    firmware_dir.mkdir()
    committed = firmware_dir / "OVMF.amdsev.fd"
    committed.write_bytes(b"the checked cpu variant")
    digest = hashlib.sha256(committed.read_bytes()).hexdigest()
    monkeypatch.setattr(host_setup, "_snp_firmware_dir", lambda: str(firmware_dir))
    monkeypatch.setattr(host_setup, "_run", _forbidden)
    monkeypatch.setattr(host_setup.subprocess, "run", _forbidden)
    # Source and destination are one path: verified in place, nothing written beside it.
    assert host_setup._install_ovmf_amdsev(OvmfFirmware(fd_sha256=digest)) == str(
        committed
    )
    assert sorted(path.name for path in firmware_dir.iterdir()) == ["OVMF.amdsev.fd"]
    with pytest.raises(RuntimeError, match="sha256 mismatch"):
        host_setup._install_ovmf_amdsev(OvmfFirmware(fd_sha256="0" * 64))
    with pytest.raises(RuntimeError, match="is not a sha256 digest"):
        host_setup._install_ovmf_amdsev(OvmfFirmware(fd_sha256="a2f54fb2"))
    committed.unlink()
    with pytest.raises(RuntimeError, match="is missing"):
        host_setup._install_ovmf_amdsev(OvmfFirmware(fd_sha256=digest))


# --- the firmware-input record grammar ------------------------

SOURCE_BUILT_KEYS = {
    "schema",
    "version",
    "filename",
    "sha256",
    "source",
    "edk2_tag",
    "edk2_commit",
    "dsc",
    "edk2_dir",
    "deviations",
    "build_flags",
    "patches",
    "build_container_digest",
    "toolchain_lock",
    "platform_table_guard",
    "reproduction",
    "reproduced",
}


def source_built_record(record: object) -> dict:
    """The grammar of a source-built ``chutes.firmware-input.v1`` record."""

    if not isinstance(record, dict) or set(record) != SOURCE_BUILT_KEYS:
        raise ValueError("a source-built firmware record has exactly the source-built keys")
    if (
        record["schema"] != "chutes.firmware-input.v1"
        or record["version"] != 1
        or record["source"] != "source-built"
        or record["platform_table_guard"] != "ovmf-fwcfg-transcript-v1"
    ):
        raise ValueError("not a source-built checking-firmware record")
    if not isinstance(record["patches"], list) or any(
        set(entry) != {"path", "sha256"} for entry in record["patches"]
    ):
        raise ValueError("patches must be [{path, sha256}]")
    declared = re.fullmatch(r"[0-9a-f]{64}", str(record["sha256"])) is not None
    if not declared and record["sha256"] != NOT_DECLARED:
        raise ValueError("sha256 is a digest or not-declared")
    reproduction = record["reproduction"]
    if record["reproduced"] is True:
        if (
            not declared
            or not isinstance(reproduction, list)
            or len(reproduction) != 2
            or len({item.get("builder_public_key_sha256") for item in reproduction})
            != 2
            or {item.get("output_sha256") for item in reproduction}
            != {record["sha256"]}
        ):
            raise ValueError(
                "reproduced: true needs two build records of distinct builders whose "
                "output is the declared digest"
            )
    elif record["reproduced"] is not False:
        raise ValueError("reproduced is a boolean")
    return record


def test_the_record_grammar_admits_the_source_built_keys():
    # The committed records are the build step's declared form: both checked variants, each with
    # its digest, the declared lock's two build records and reproduced: true.
    for filename, variant, pin in (
        ("OVMF.amdsev.fd", "cpu", CPU_FIRMWARE_SHA256),
        ("OVMF.amdsev.1g.fd", "gpu", GPU_FIRMWARE_SHA256),
    ):
        record = json.loads((FIRMWARE / f"{filename}.provenance.json").read_bytes())
        assert source_built_record(record) is record
        lock = json.loads(
            (FIRMWARE / f"reproduction-lock.amdsev-checked-{variant}.json").read_bytes()
        )
        assert record["filename"] == filename
        assert record["sha256"] == pin == lock["expected_sha256"]
        assert record["reproduced"] is True
        assert record["reproduction"] == lock["records"]
        assert record["build_container_digest"] == lock["container_image"]
        # The toolchain lock's path and canonical digest (the build records' artifact_inputs_sha256).
        assert record["toolchain_lock"] == {
            "path": f"firmware/reproduction-lock.amdsev-checked-{variant}.json",
            "sha256": lock["records"][0]["inputs_sha256"],
        }
        assert {item["inputs_sha256"] for item in lock["records"]} == {
            record["toolchain_lock"]["sha256"]
        }
    committed = json.loads((FIRMWARE / "OVMF.amdsev.fd.provenance.json").read_bytes())
    # The undeclared form is admissible (reproduced: false, every value only the build step
    # knows recorded as not-declared).
    undeclared = dict(
        committed,
        sha256=NOT_DECLARED,
        build_container_digest=NOT_DECLARED,
        toolchain_lock=NOT_DECLARED,
        reproduction=NOT_DECLARED,
        reproduced=False,
    )
    assert source_built_record(undeclared) is undeclared
    committed = undeclared
    # The build step's declared form: the digest, the two build records, reproduced: true.
    digest = "d" * 64
    records = [
        {
            "artifact": "firmware",
            "variant": "cpu",
            "inputs_sha256": "e" * 64,
            "output_sha256": digest,
            "builder_public_key_sha256": key,
            "signature": "sig",
        }
        for key in ("1" * 64, "2" * 64)
    ]
    declared = dict(committed, sha256=digest, reproduction=records, reproduced=True)
    assert source_built_record(declared) is declared
    for broken in (
        dict(declared, reproduction=records[:1]),
        dict(declared, reproduction=[records[0], records[0]]),
        dict(declared, reproduction=NOT_DECLARED),
        dict(declared, sha256=NOT_DECLARED),
        dict(
            declared,
            reproduction=[records[0], dict(records[1], output_sha256="f" * 64)],
        ),
        dict(committed, platform_table_guard="none"),
        dict(committed, source="distribution-package"),
        {**committed, "distribution_package": {}},
    ):
        with pytest.raises(ValueError):
            source_built_record(broken)


def test_the_gpu_firmware_bytes_equal_their_pin():
    data = (FIRMWARE / "OVMF.amdsev.1g.fd").read_bytes()
    pin = (FIRMWARE / "OVMF.amdsev.1g.fd.sha256").read_text().strip()
    assert hashlib.sha256(data).hexdigest() == pin == GPU_FIRMWARE_SHA256
