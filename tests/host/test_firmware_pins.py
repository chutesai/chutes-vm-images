import hashlib
import json
import os
import re
import subprocess
from pathlib import Path
import pytest
from chutes.guest.tdx_profiles import load_tdx_launch_contract, require_firmware_digest
from chutes.host.profiles import Ubuntu2604SnpProfile

REPO = Path(__file__).resolve().parents[2]
# The edk2 source the committed TDVF was rebuilt from byte for byte (firmware/tdvf-rebuild/).
TDVF_EDK2_TAG = "edk2-stable202605"
TDVF_EDK2_COMMIT = "b03a21a63e3bd001f52c527e5a57feddb53a690b"


def test_committed_firmware_matches_expected_contract():
    pin = (REPO / "firmware/OVMF.inteltdx.fd.sha256").read_text().strip()
    assert (
        hashlib.sha256((REPO / "firmware/OVMF.inteltdx.fd").read_bytes()).hexdigest()
        == pin
    )
    assert load_tdx_launch_contract().firmware["sha256"] == pin
    assert (
        require_firmware_digest(
            load_tdx_launch_contract(), REPO / "firmware/OVMF.inteltdx.fd"
        )
        == pin
    )
    source = json.loads(
        (REPO / "firmware/OVMF.inteltdx.fd.provenance.json").read_bytes()
    )
    assert source["reproduced"] is False
    assert source["edk2_commit"] == TDVF_EDK2_COMMIT


def test_the_tdvf_record_declares_its_edk2_source_and_the_rebuild_script_pins_it():
    """The TDVF's firmware-input record names the edk2 tag and commit. The record has no field for
    the toolchain or the build command (the rebuild script pins them), the TDX firmware has no
    build lock (toolchain_lock not-declared), and one unsigned rebuild is not reproduced: true.
    """
    raw = (REPO / "firmware/OVMF.inteltdx.fd.provenance.json").read_bytes()
    record = json.loads(raw)
    assert raw == (
        json.dumps(
            record,
            sort_keys=True,
            ensure_ascii=True,
            allow_nan=False,
            separators=(",", ":"),
        )
        + "\n"
    ).encode("ascii")
    pin = (REPO / "firmware/OVMF.inteltdx.fd.sha256").read_text().strip()
    assert record == {
        "build_container_digest": "not-declared",
        "edk2_commit": TDVF_EDK2_COMMIT,
        "edk2_tag": TDVF_EDK2_TAG,
        "filename": "OVMF.inteltdx.fd",
        "reproduced": False,
        "schema": "chutes.firmware-input.v1",
        "sha256": pin,
        "toolchain_lock": "not-declared",
        "version": 1,
    }
    script = REPO / "firmware/tdvf-rebuild/rebuild-ovmf-inteltdx.sh"
    pins = dict(
        re.findall(
            r"^(EXPECTED_SHA256|EDK2_TAG|EDK2_COMMIT)=(\S+)$",
            script.read_text(),
            re.MULTILINE,
        )
    )
    assert pins == {
        "EXPECTED_SHA256": pin,
        "EDK2_TAG": TDVF_EDK2_TAG,
        "EDK2_COMMIT": TDVF_EDK2_COMMIT,
    }
    assert os.access(script, os.X_OK)
    subprocess.run(["bash", "-n", str(script)], check=True)
    # The launch contract names the same bytes and tag; its own commit field is part of its
    # canonical digest, which every TDX prediction records, so it changes only with a release.
    firmware = load_tdx_launch_contract().firmware
    assert firmware["sha256"] == pin and firmware["edk2_tag"] == TDVF_EDK2_TAG
    assert firmware["edk2_commit"] in ("not-declared", TDVF_EDK2_COMMIT)


def test_mismatched_firmware_refused(tmp_path):
    file = tmp_path / "OVMF.fd"
    file.write_bytes(b"wrong firmware")
    with pytest.raises(ValueError, match="firmware bytes differ"):
        require_firmware_digest(load_tdx_launch_contract(), file)


def test_snp_firmware_shared_pin():
    # The profile returns the CPU pin as read (lazy): the source-built checking firmware's pin
    # the build step declared; the playbook reads the same pin.
    assert (
        Ubuntu2604SnpProfile().ovmf.fd_sha256
        == (REPO / "firmware/OVMF.amdsev.fd.sha256").read_text().strip()
        == "5ad8f261368a1f85110e2ce67d56b2a03962963c7c10d23dcabc8cd05a7aca55"
    )
    assert (
        "firmware/OVMF.amdsev.fd.sha256"
        in (REPO / "ansible/guest/playbooks/cpu-tee-vm.yml").read_text()
    )


def test_snp_gpu_firmware_pin_is_the_committed_1g_build():
    """The SEV-SNP GPU firmware has its own pin beside the CPU SNP pin; its bytes are the
    checked ``gpu`` variant."""
    data = (REPO / "firmware/OVMF.amdsev.1g.fd").read_bytes()
    pin = (REPO / "firmware/OVMF.amdsev.1g.fd.sha256").read_text().strip()
    assert len(data) == 4194304
    assert hashlib.sha256(data).hexdigest() == pin
    assert pin == "9788c5933fdc7d9881ab13f66d7ee8aa1a1f0773ea1003553fd62971e6cfbc60"
    # The CPU pin is the checked cpu variant the build step declared.
    cpu_pin = (REPO / "firmware/OVMF.amdsev.fd.sha256").read_text().strip()
    assert cpu_pin == "5ad8f261368a1f85110e2ce67d56b2a03962963c7c10d23dcabc8cd05a7aca55"
    assert pin != cpu_pin
    source = json.loads(
        (REPO / "firmware/OVMF.amdsev.1g.fd.provenance.json").read_bytes()
    )
    assert source["sha256"] == pin and source["reproduced"] is True
    assert source["source"] == "source-built"


def test_snp_measure_resolves_path_before_checking_exact_binary(tmp_path, monkeypatch):
    import importlib.util
    from types import SimpleNamespace

    spec = importlib.util.spec_from_file_location(
        "snp_measure_lock_fixture", REPO / "guest-tools/scripts/snp-measure.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    tool = tmp_path / "sev-snp-measure"
    tool.write_bytes(b"fixture executable")
    tool.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    lock = tmp_path / "tool-lock.json"
    lock.write_text(
        json.dumps(
            {
                "schema": "chutes.snp-measure-tool-lock.v1",
                "version": 1,
                "tool_version": "fixture-version",
                "wheel_sha256": "f" * 64,
                "binary_sha256": hashlib.sha256(tool.read_bytes()).hexdigest(),
            }
        )
    )
    commands = []
    monkeypatch.setattr(
        module.subprocess, "check_output", lambda *a, **kw: "fixture-version\n"
    )

    def run(argv, **kwargs):
        commands.append(argv)
        return SimpleNamespace(returncode=0, stdout="A" * 96, stderr="")

    monkeypatch.setattr(module.subprocess, "run", run)
    assert (
        module.compute_measurement(
            ovmf="fixture",
            vcpus=1,
            vcpu_type="EPYC-v4",
            tool="sev-snp-measure",
            tool_lock=str(lock),
        )
        == "A" * 96
    )
    assert commands[0][0] == str(tool)
